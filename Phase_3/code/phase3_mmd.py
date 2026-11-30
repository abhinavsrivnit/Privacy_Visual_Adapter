"""
Phase 3b: attacker-free privacy loss. The adapter is trained so that the CLASS-CONDITIONAL DISTRIBUTIONS of its
output are equal, measured by the maximum mean discrepancy (MMD) instead of by a learned Hacker.

Why: with a characteristic kernel, MMD(P0, P1) = 0 only if P0 = P1 (Gretton et al., 2012). Equal distributions mean
EVERY attacker, linear or not, is at chance. LEACE only equalises the first moment, which is why a nonlinear reader
still succeeds (diagnose_leace_nonlinear.py). The privacy loss here has no attacker to fool, so there is no minimax.

    L_priv = sum_attr MMD^2( P(z | attr = 0), P(z | attr = 1) ),   z = whiten(PCA_r(mean over tokens of V'))
    L_util = CE(race head(V')) + mu * relative distortion           (same proxy utility as phase3_train.py)
    combined with  sum | pcgrad_p  (pcgrad.py)

The kernel acts on the top-r whitened principal components of the token-averaged features, because the attribute
signal sits in low-variance directions that a plain RBF kernel on 1,024 raw dimensions would not see (the same reason
LEACE whitens). Bandwidths are the median heuristic times {1/4, 1/2, 1, 2, 4}.

Usage:
    python phase3_mmd.py --smoke
    python phase3_mmd.py --run_name phase3_mmd --combine sum pcgrad_p
    python attack_checkpoint.py --run_name phase3_mmd --adapter pcgrad_p --seeds 0 --no_large     # strong attack
"""
import argparse
import json
import os
import sys
import time
from itertools import chain
from types import SimpleNamespace

_d = os.path.dirname(os.path.abspath(__file__))
while _d != os.path.dirname(_d) and not os.path.isfile(os.path.join(_d, "config.py")):
    _d = os.path.dirname(_d)
CODE_ROOT = _d
for _p in (CODE_ROOT, os.path.join(CODE_ROOT, "Phase_1"), os.path.join(CODE_ROOT, "Phase_2"),
           os.path.join(CODE_ROOT, "Phase_3"), os.path.join(CODE_ROOT, "Phase_3", "code"),
           os.path.dirname(os.path.abspath(__file__))):
    sys.path.insert(0, _p)


import numpy as np
import torch
import torch.nn.functional as F

import config as C
from adapter import AdversarialVisualAdapter, build_init
from pcgrad import ConflictLog, adam_precond, assign_flat_grad, flat_grad, pcgrad_combine
from probe import AttentionPoolProbe, auroc, mean_pool, predict, train_probe

sys.path.append( '/content/drive/MyDrive/ISI_Intern_2026/code')

from Phase_2.ph2_experiments import fidelity, set_grad, stream

#from ph2_experiments.py import fidelity, set_grad, stream

SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)


def fit_whitener(pooled, r, eps=1e-6):
    """Top-r PCA of token-averaged features, scaled to unit variance. Returns a function z -> (n, r)."""
    X = torch.as_tensor(pooled, dtype=torch.float64)
    mu = X.mean(0)
    evals, evecs = torch.linalg.eigh(torch.cov((X - mu).T))
    idx = torch.argsort(evals, descending=True)[:r]
    V = (evecs[:, idx] / (evals[idx] + eps).sqrt()).float()
    mu = mu.float()
    return lambda z: (z - mu.to(z.device)) @ V.to(z.device)


def mmd2_unbiased(x, y, scales=SCALES):
    """Unbiased MMD^2 with a mixture of RBF kernels (bandwidth = median squared distance x scale)."""
    n, m = len(x), len(y)
    z = torch.cat([x, y])
    d2 = torch.cdist(z, z).pow(2)
    base = d2.detach()[d2.detach() > 0].median().clamp_min(1e-8)
    K = sum(torch.exp(-d2 / (2 * base * s)) for s in scales)
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    off = lambda A: (A.sum() - A.diagonal().sum()) / (len(A) * (len(A) - 1))
    return off(Kxx) + off(Kyy) - 2 * Kxy.mean()


def privacy_loss(z, labels, attrs):
    terms = []
    for a in attrs:
        y = labels[a]
        x0, x1 = z[y == 0], z[y == 1]
        if len(x0) >= 2 and len(x1) >= 2:
            terms.append(mmd2_unbiased(x0, x1))
    return sum(terms) if terms else z.sum() * 0.0


def train_mmd(adapter, whiten, mm, labels, privacy_attrs, util_attr, n_classes, idx, args, device, combine, tag):
    adapter.to(device).train()
    d = mm.shape[-1]
    util_head = AttentionPoolProbe(d, n_classes[util_attr]).to(device)
    opt_u = torch.optim.Adam(util_head.parameters(), lr=args.lr_head)
    eraser_p = [p for n, p in adapter.named_parameters() if n.startswith("eraser.")]
    other_p = [p for n, p in adapter.named_parameters() if not n.startswith("eraser.")]
    groups = [{"params": other_p, "lr": args.lr_adapter}]
    if eraser_p and args.lr_eraser > 0:
        groups.append({"params": eraser_p, "lr": args.lr_eraser})
    else:
        for p in eraser_p:
            p.requires_grad_(False)
    opt_a = torch.optim.Adam(groups)
    params = list(chain(*[g["params"] for g in groups]))
    data = stream(mm, labels, idx, args.bs, args.seed)
    log = ConflictLog()
    for step in range(1, args.steps + 1):
        util_head.train()
        for _ in range(args.head_steps):  # the utility head follows the adapter (it is not an adversary)
            xb, yb = next(data)
            xb = xb.to(device)
            with torch.no_grad():
                va = adapter(xb)
            loss_c = F.cross_entropy(util_head(va), yb[util_attr].to(device))
            opt_u.zero_grad(); loss_c.backward(); opt_u.step()
        xb, yb = next(data)
        xb = xb.to(device)
        util_head.eval(); set_grad(util_head, False)
        va = adapter(xb)
        priv = privacy_loss(whiten(va.mean(1)), {a: yb[a].to(device) for a in privacy_attrs}, privacy_attrs)
        dist = ((va - xb) ** 2).sum() / (xb ** 2).sum()
        util = F.cross_entropy(util_head(va), yb[util_attr].to(device))
        loss_u = util + args.mu * dist
        g_p, g_u = flat_grad(args.lam * priv, params), flat_grad(loss_u, params)
        if combine == "sum":
            g, info = g_p + g_u, {"conflict": bool(g_p @ g_u < 0),
                                  "cos": float((g_p @ g_u) / (g_p.norm() * g_u.norm()).clamp_min(1e-30))}
        else:
            g, info = pcgrad_combine(g_u, g_p, precond=adam_precond(opt_a, params))
        log.add(info)
        assign_flat_grad(params, g)
        opt_a.step()
        set_grad(util_head, True)
        if step == 1 or step % args.log_every == 0:
            print(f"  [{tag}] step {step:4d} | MMD^2 {priv.item():+.4f} | utility CE {util.item():.3f} | "
                  f"distortion {dist.item():.3f} | conflict so far {log.summary()['conflict_rate']:.2f}")
    adapter.eval()
    return log.summary()


@torch.no_grad()
def val_mmd(adapter, whiten, mm, labels, attrs, idx, device, bs=64, n=1500):
    zs = []
    idx = np.sort(np.asarray(idx)[:n])
    for s in range(0, len(idx), bs):
        x = torch.from_numpy(mm[idx[s:s + bs]].astype(np.float32)).to(device)
        v = adapter(x) if adapter is not None else x
        zs.append(whiten(v.mean(1)))
    z = torch.cat(zs)
    return {a: float(mmd2_unbiased(z[torch.as_tensor(labels[a][idx] == 0, device=device)],
                                   z[torch.as_tensor(labels[a][idx] == 1, device=device)])) for a in attrs}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature_set", default=C.FEATURE_SET)
    ap.add_argument("--run_name", default="phase3_mmd")
    ap.add_argument("--attrs", nargs="+", default=["gender", "age"])
    ap.add_argument("--util_attr", default="race")
    ap.add_argument("--combine", nargs="+", default=["sum", "pcgrad_p"], choices=["sum", "pcgrad_p"])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--init", default="lda", choices=["lda", "random"])
    ap.add_argument("--hidden_ratio", type=int, default=8)
    ap.add_argument("--project_output", action="store_true")
    ap.add_argument("--r", type=int, default=128, help="whitened principal components used by the kernel")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--head_steps", type=int, default=3)
    ap.add_argument("--bs", type=int, default=128, help="larger batches make MMD less noisy")
    ap.add_argument("--lr_adapter", type=float, default=1e-3)
    ap.add_argument("--lr_eraser", type=float, default=0.0)
    ap.add_argument("--lr_head", type=float, default=3e-4)
    ap.add_argument("--lam", type=float, default=10.0, help="weight of the MMD term (MMD values are small)")
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--fresh_epochs", type=int, default=8)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args(argv)
    if args.smoke:
        args.subset, args.steps, args.fresh_epochs, args.log_every, args.bs = 600, 30, 2, 10, 64

    t0 = time.time()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat_dir = C.copy_feats_to_local(args.feature_set)
    out_dir, ckpt_dir = C.results_dir(args.run_name), C.checkpoint_dir(args.run_name)
    os.makedirs(out_dir, exist_ok=True); os.makedirs(ckpt_dir, exist_ok=True)
    mm_tr = np.load(os.path.join(feat_dir, "train_feats.npy"), mmap_mode="r")
    mm_va = np.load(os.path.join(feat_dir, "val_feats.npy"), mmap_mode="r")
    ltr, lva = np.load(os.path.join(feat_dir, "train_labels.npz")), np.load(os.path.join(feat_dir, "val_labels.npz"))
    names = list(dict.fromkeys([*args.attrs, args.util_attr]))
    lab_tr, lab_va = {a: ltr[a] for a in names}, {a: lva[a] for a in names}
    n_classes = {a: int(max(lab_tr[a].max(), lab_va[a].max()) + 1) for a in names}
    d = mm_tr.shape[-1]
    perm = np.random.default_rng(args.seed).permutation(len(mm_tr))
    if args.subset:
        perm = perm[:args.subset]
    n_dev = int(len(perm) * 0.1)
    dev_idx, tr_idx = perm[:n_dev], perm[n_dev:]
    val_idx = np.arange(min(len(mm_va), args.subset) if args.subset else len(mm_va))

    n_stats = min(2000, len(mm_tr))
    pooled = mean_pool(mm_tr[:n_stats])
    whiten = fit_whitener(pooled, min(args.r, n_stats - 1, d))
    ws0, n_data = build_init(pooled, {a: lab_tr[a][:n_stats] for a in args.attrs}, {}, args.k,
                             method="lda" if args.init == "lda" else "random", seed=args.seed)
    hidden = d // args.hidden_ratio
    fresh = SimpleNamespace(lr=3e-4, wd=1e-2, epochs=args.fresh_epochs, patience=3, bs=128, seed=args.seed)
    print(f"device {device} | train {len(tr_idx)} val {len(val_idx)} | k={args.k} ({n_data} data directions) | kernel on {min(args.r, n_stats - 1, d)} whitened PCs")

    def evaluate(name, ad, extra=None):
        tf = (lambda x, m=ad: m(x)) if ad is not None else None
        out = {"setting": name, **fidelity(ad, mm_va, val_idx, device), **(extra or {})}
        out["val_mmd2"] = val_mmd(ad, whiten, mm_va, lab_va, args.attrs, val_idx, device)
        for a in [*args.attrs, args.util_attr]:
            model = train_probe(mm_tr, lab_tr[a], tr_idx, dev_idx, n_classes[a], fresh, device, tf)
            out[a] = auroc(lab_va[a][val_idx], predict(model, mm_va, lab_va[a], val_idx, 128, device, tf))
            print(f"  {name}: fresh attacker on {a}: AUROC {out[a]:.3f}")
        return out

    rows = [evaluate("raw", None)]
    for mode in args.combine:
        print(f"\n=== MMD training with '{mode}' ===")
        torch.manual_seed(args.seed)
        ad = AdversarialVisualAdapter(d, args.k, hidden, init=ws0, project_output=args.project_output)
        summ = train_mmd(ad, whiten, mm_tr, lab_tr, args.attrs, args.util_attr, n_classes, tr_idx, args, device, mode, mode)
        torch.save(ad.state_dict(), os.path.join(ckpt_dir, f"{mode}.pt"))
        rows.append(evaluate(mode, ad.to(device).eval(), {"conflict_rate": summ["conflict_rate"]}))

    cols = [*args.attrs, args.util_attr]
    head = ["setting"] + [f"{a} AUROC" for a in cols] + ["val MMD^2 (" + ", ".join(args.attrs) + ")", "rel. error", "conflict"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        mmd = ", ".join(f"{r['val_mmd2'][a]:+.4f}" for a in args.attrs)
        lines.append("| " + " | ".join([r["setting"]] + [f"{r[a]:.3f}" for a in cols] + [mmd, f"{r['rel_error']:.3f}",
                                                                                         f"{r['conflict_rate']:.2f}" if "conflict_rate" in r else "-"]) + " |")
    table = "\n".join(lines)
    print("\n=========== PHASE 3b: MMD privacy loss (quick fresh attacker; val) ===========\n" + table)
    open(os.path.join(out_dir, "phase3_mmd_results.md"), "w").write(table + "\n")
    payload = {"args": {**vars(args), "init": args.init}, "rows": rows}
    json.dump(payload, open(os.path.join(out_dir, "phase3_mmd_results.json"), "w"), indent=2)
    json.dump(payload, open(os.path.join(out_dir, "phase2_results.json"), "w"), indent=2)  # lets attack_checkpoint.py load the adapter
    print(f"saved -> {out_dir} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
