"""
Phase 3 math: (Preconditioned) PCGrad for two objectives, utility u and privacy p.

Plain PCGrad (Yu et al. 2020; verify citation): if g_p . g_u < 0 the objectives conflict, so remove from each
gradient its component along the other:
    g_p' = g_p - (g_p.g_u / |g_u|^2) g_u        g_u' = g_u - (g_u.g_p / |g_p|^2) g_p
and step along g_p' + g_u'. The projected g_p' no longer lowers utility to first order (g_p'.g_u = 0).

Preconditioned version: the optimiser (Adam) does not move along g, it moves along P g with P = diag(1/(sqrt(v)+eps)).
First-order change of u along a step d is g_u.d, so conflict must be judged in the metric the step actually uses:
    <a, b>_P = a^T P b ,   project with  a' = a - (<a,b>_P / <b,b>_P) b   when <a,b>_P < 0.
Then (P g_p').g_u = 0 : the *actual* Adam step for privacy does not (first order) hurt utility. With P = I it is PCGrad.

Usage:
    g_u, g_p = flat_grad(loss_u, params), flat_grad(loss_p, params)
    g, info = pcgrad_combine(g_u, g_p, precond=P)      # P: None, or tensor like g_u (diagonal)
    assign_flat_grad(params, g); optimizer.step()
`ConflictLog` counts how often the two gradients conflict (report this: it measures the tradeoff directly).
"""
import torch


def flat_grad(loss, params, retain_graph=True):
    gs = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)])


def assign_flat_grad(params, flat):
    i = 0
    for p in params:
        n = p.numel()
        p.grad = flat[i:i + n].view_as(p).clone()
        i += n


def adam_precond(optimizer, params, eps=1e-8):
    """Diagonal P = 1/(sqrt(v_hat)+eps) from Adam's second-moment state; None before the first step."""
    parts = []
    for p in params:
        st = optimizer.state.get(p, {})
        if "exp_avg_sq" not in st:
            return None
        v = st["exp_avg_sq"]
        parts.append((1.0 / (v.sqrt() + eps)).reshape(-1))
    return torch.cat(parts)


def pcgrad_combine(g_u, g_p, precond=None, project_utility=True):
    P = torch.ones_like(g_u) if precond is None else precond
    ip = lambda a, b: (a * P * b).sum()
    d = ip(g_p, g_u)
    conflict = bool(d < 0)
    gp, gu = g_p, g_u
    if conflict:
        gp = g_p - d / ip(g_u, g_u).clamp_min(1e-30) * g_u
        if project_utility:
            gu = g_u - d / ip(g_p, g_p).clamp_min(1e-30) * g_p
    cos = (g_p @ g_u) / (g_p.norm() * g_u.norm()).clamp_min(1e-30)
    return gp + gu, {"conflict": conflict, "cos": float(cos), "inner_P": float(d)}


class ConflictLog:
    def __init__(self):
        self.n = self.k = 0
        self.cos = []

    def add(self, info):
        self.n += 1
        self.k += int(info["conflict"])
        self.cos.append(info["cos"])

    def summary(self):
        return {"steps": self.n, "conflict_rate": self.k / max(self.n, 1),
                "mean_cos": sum(self.cos) / max(len(self.cos), 1)}
