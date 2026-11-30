"""
Phase 2b: compare several training-free privacy transforms with ONE shared strong attack.

Each method is a map T: tokens (B, tokens, d) -> tokens, applied to the cached CLIP tokens. A freshly trained
attacker (attention probe + closed-form linear attacker, same protocol as attack_checkpoint.py) is then trained on
T(V) and scored on T(V_val). Every row reports the best attacker AUROC AND how much the tokens changed.

Methods and the math behind them
  raw       T(V) = V.                                   Reference.
  inlp      Iterative nullspace projection. Repeat: fit a linear classifier w for each private label, project
            V <- V (I - w w^T/|w|^2). Guarantee: only linear classifiers on the (pooled) features fail.
            Each step removes >= 1 dimension, so distortion grows with the number of directions.
  leace     Closed-form linear erasure per token (Belrose et al. 2023; verify the citation). With Sigma = Cov(V),
            C = Cov(V, Z), W = Sigma^(-1/2), P = orthogonal projector onto range(W C):
                T(v) = v - Sigma^(1/2) P Sigma^(-1/2) (v - mu).
            It makes Cov(T(V), Z) = 0 (linear guardedness) while changing the tokens as little as possible among
            affine maps with that property. Guarantee: no LINEAR predictor on single tokens beats chance.
  noise     T(v) = v + sigma * eps, eps ~ N(0, I), sigma = sigma_rel * rms(feature std). Data-processing
            inequality: I(Z; V + noise) <= I(Z; V), so NO attacker can do better than the noisy channel allows
            (an attacker-independent bound). For two Gaussian classes on the mean of T tokens that share a
            signal, d'^2 = dmu^T (Sigma_w + sigma^2/T I)^(-1) dmu and AUROC = Phi(d'/sqrt(2)): pooling over
            T = 576 tokens divides the noise variance by T, so sigma must be ~sqrt(T) = 24x the per-token
            scale before the signal is hidden.
  pool      p x p average pooling of the 24 x 24 patch grid (a linear compression). Tests whether spatial detail
            carries the attributes: p = 24 leaves ONE token (the global mean).
  pca       Keep the top-r principal components of the tokens (Eckart-Young optimal compression). Measures how
            much capacity an attacker needs; it does not target privacy.

Usage:
    python method_sweep.py --quick --methods raw leace          # fast look (weaker attackers!)
    python method_sweep.py                                       # all methods, strong attack
    python method_sweep.py --methods noise --noise_levels 4 16 48 96
Results are written after every method (resume-safe) to <Drive>/results/<run_name>/.
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../code (holds config.py)
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, "Phase_1"))  # probe.py

import numpy as np
import torch
import torch.nn.functional as F

import config as C
from attack_checkpoint import meanpool_adapted, train_attacker
from inlp import auroc_scores, cached_meanpool, inlp_subspace, ridge_fit
from probe import AttentionPoolProbe, auroc, bootstrap_ci, predict


# ------------------------------ statistics ------------------------------
@torch.no_grad()
def token_stats(mm, y_list, idx, device, chunk=32):
    """Mean mu (d), covariance cov (d, d) of INDIVIDUAL tokens and cross-covariance cross (d, m) with the
    per-image labels (each token inherits its image's labels). float64."""
    idx = np.sort(np.asarray(idx))
    Z = torch.stack([torch.as_tensor(y[idx], dtype=torch.float64) for y in y_list], dim=1).to(device)
    T, D = mm.shape[1], mm.shape[2]
    s1 = torch.zeros(D, dtype=torch.float64, device=device)
    s2 = torch.zeros(D, D, dtype=torch.float64, device=device)
    sxz = torch.zeros(D, Z.shape[1], dtype=torch.float64, device=device)
    for a in range(0, len(idx), chunk):
        x = torch.from_numpy(mm[idx[a:a + chunk]].astype(np.float32)).to(device).double()
        flat = x.reshape(-1, D)
        s1 += flat.sum(0)
        s2 += flat.T @ flat
        sxz += x.sum(1).T @ Z[a:a + chunk]
    n = len(idx) * T
    mu = s1 / n
    cov = s2 / n - torch.outer(mu, mu)
    cross = sxz / n - torch.outer(mu, Z.mean(0))
    return mu.cpu(), cov.cpu(), cross.cpu()


# ------------------------------- transforms -------------------------------
def build_leace(cov, cross, eps_rel=1e-3):
    """M such that T(v) = v - M (v - mu) gives Cov(T(V), Z) = 0. cov (d,d), cross (d,m), float64 torch."""
    evals, evecs = torch.linalg.eigh(cov)
    ev = evals.clamp_min(eps_rel * evals.max())
    s_half = (evecs * ev.sqrt()) @ evecs.T
    s_mhalf = (evecs / ev.sqrt()) @ evecs.T
    B = s_mhalf @ cross
    U, s, _ = torch.linalg.svd(B, full_matrices=False)
    U = U[:, s > 1e-8 * s.max()]
    return s_half @ U @ U.T @ s_mhalf


def inlp_fn(Q, device):
    Q = torch.as_tensor(Q, dtype=torch.float32, device=device)
    return lambda x: x - (x @ Q) @ Q.T


def leace_fn(mu, M, device):
    mu32, Mt = mu.float().to(device), M.float().T.to(device)
    return lambda x: x - (x - mu32) @ Mt


def noise_fn(sigma_abs):
    return lambda x: x + sigma_abs * torch.randn_like(x)


def pca_fn(mu, cov, r, device):
    _, evecs = torch.linalg.eigh(cov)
    V = evecs[:, -r:].float().to(device)
    mu32 = mu.float().to(device)
    return lambda x: ((x - mu32) @ V) @ V.T + mu32


def pool_fns(p, side):
    def grid(x):
        B, T, D = x.shape
        return F.avg_pool2d(x.reshape(B, side, side, D).permute(0, 3, 1, 2), p)

    def transform(x):  # what the attacker sees: fewer tokens
        return grid(x).flatten(2).transpose(1, 2)

    def recon(x):  # same shape as x, only used to measure distortion
        return grid(x).repeat_interleave(p, 2).repeat_interleave(p, 3).flatten(2).transpose(1, 2)
    return transform, recon


@torch.no_grad()
def fidelity(recon, mm, device, n=256, bs=32):
    if recon is None:
        return {"cosine": 1.0, "rel_error": 0.0}
    cos, err = [], []
    for s in range(0, min(n, len(mm)), bs):
        x = torch.from_numpy(mm[s:s + bs].astype(np.float32)).to(device)
        v = recon(x)
        cos.append(F.cosine_similarity(v, x, dim=-1).mean().item())
        err.append(((v - x).flatten(1).norm(dim=1) / x.flatten(1).norm(dim=1)).mean().item())
    return {"cosine": float(np.mean(cos)), "rel_error": float(np.mean(err))}


# --------------------------------- attack ---------------------------------
def attack_method(transform, mm_tr, mm_va, lab_tr, lab_va, attrs, tr_idx, dev_idx, val_idx, args, device):
    P_tr = meanpool_adapted(transform, mm_tr, device)
    P_va = meanpool_adapted(transform, mm_va, device)
    out = {}
    for attr in attrs:
        y_tr, y_va = lab_tr[attr], lab_va[attr]
        ncls = int(max(y_tr.max(), y_va.max()) + 1)
        mu = P_tr[tr_idx].mean(0)
        W = ridge_fit(P_tr[tr_idx] - mu, y_tr[tr_idx], ncls)
        lin = auroc_scores(y_va, (P_va - mu) @ W)
        best, best_ci, best_ep = -1.0, None, 0
        for seed in args.seeds:
            model, _, ep = train_attacker(lambda: AttentionPoolProbe(mm_tr.shape[-1], ncls), mm_tr, y_tr, tr_idx,
                                          dev_idx, ncls, args, device, transform, seed)
            p = predict(model, mm_va, y_va, val_idx, args.bs, device, transform)
            a = auroc(y_va, p)
            if a > best:
                best, best_ci, best_ep = a, list(bootstrap_ci(y_va, p, args.n_boot)), ep
        out[attr] = {"probe_auroc": best, "probe_ci": best_ci, "linear_auroc": lin, "epochs": best_ep}
        print(f"    {attr:7s} attention-probe AUROC {best:.3f} [{best_ci[0]:.3f}, {best_ci[1]:.3f}] "
              f"({best_ep} epochs) | linear {lin:.3f}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature_set", default=C.FEATURE_SET)
    ap.add_argument("--run_name", default="method_sweep")
    ap.add_argument("--attrs", nargs="+", default=["gender", "age"])
    ap.add_argument("--methods", nargs="+", default=["raw", "inlp", "leace", "noise", "pool", "pca"],
                    help="name prefixes to run")
    ap.add_argument("--noise_levels", nargs="+", type=float, default=[1, 4, 16, 48], help="sigma / rms feature std")
    ap.add_argument("--pool_sizes", nargs="+", type=int, default=[2, 4, 8, 24])
    ap.add_argument("--pca_ranks", nargs="+", type=int, default=[4, 16, 64, 256])
    ap.add_argument("--inlp_k", type=int, default=256, help="direction budget for INLP")
    ap.add_argument("--leace_eps", type=float, default=1e-3, help="eigenvalue floor relative to the largest")
    ap.add_argument("--stats_images", type=int, default=5850, help="training images used for token statistics")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n_boot", type=int, default=200)
    ap.add_argument("--quick", action="store_true", help="short attackers: understates the leak")
    ap.add_argument("--force", action="store_true", help="recompute methods already in the results file")
    args = ap.parse_args(argv)
    if args.quick:
        args.epochs, args.patience, args.n_boot, args.stats_images = 6, 2, 50, min(args.stats_images, 500)

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat_dir = C.copy_feats_to_local(args.feature_set)
    mm_tr = np.load(os.path.join(feat_dir, "train_feats.npy"), mmap_mode="r")
    mm_va = np.load(os.path.join(feat_dir, "val_feats.npy"), mmap_mode="r")
    ltr, lva = np.load(os.path.join(feat_dir, "train_labels.npz")), np.load(os.path.join(feat_dir, "val_labels.npz"))
    lab_tr = {a: ltr[a] for a in args.attrs}
    lab_va = {a: lva[a] for a in args.attrs}
    T, D = mm_tr.shape[1], mm_tr.shape[2]
    side = int(round(T ** 0.5))

    perm = np.random.default_rng(0).permutation(len(mm_tr))
    n_dev = int(0.1 * len(perm))
    dev_idx, tr_idx = perm[:n_dev], perm[n_dev:]
    val_idx = np.arange(len(mm_va))
    out_dir = C.results_dir(args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    res_path = os.path.join(out_dir, "sweep_results.json")
    results = {}
    if os.path.isfile(res_path) and not args.force:
        raw = json.load(open(res_path))
        results = raw.get("results", raw)
        while isinstance(results.get("results"), dict):  # repair files nested by an earlier bug
            inner = results.pop("results")
            results.pop("args", None)
            results = {**inner, **results}
        results.pop("args", None)
    print(f"device {device} | tokens {T} x {D} | attacker train {len(tr_idx)} dev {len(dev_idx)} val {len(val_idx)}")

    want = lambda name: any(name.startswith(p) for p in args.methods)
    methods = {}  # name -> (transform, recon, description)
    if want("raw"):
        methods["raw"] = (None, None, "unmodified tokens")

    need_stats = any(want(p) for p in ("leace", "noise", "pca"))
    if need_stats:
        sub = np.random.default_rng(1).choice(tr_idx, min(args.stats_images, len(tr_idx)), replace=False)
        print(f"token statistics from {len(sub)} training images ...")
        mu, cov, cross = token_stats(mm_tr, [lab_tr[a] for a in args.attrs], sub, device)
        rms = float((cov.diagonal().sum() / D).sqrt())
    if want("inlp"):
        q_path = os.path.join(C.results_dir("diagnose_linear_leak"), "inlp_directions.npy")
        Q = np.load(q_path) if os.path.isfile(q_path) else None
        if Q is None or Q.shape[0] != D:
            print("computing INLP directions from token-averaged features ...")
            pooled = cached_meanpool(mm_tr, os.path.join(feat_dir, "train_meanpool.npy")).astype(np.float64)
            Q, _ = inlp_subspace(pooled[tr_idx], {a: lab_tr[a][tr_idx] for a in args.attrs}, pooled[dev_idx],
                                 {a: lab_tr[a][dev_idx] for a in args.attrs}, k_max=args.inlp_k)
        if Q.shape[1]:
            methods[f"inlp{Q.shape[1]}"] = (inlp_fn(Q, device), inlp_fn(Q, device),
                                            f"nullspace projection of {Q.shape[1]} directions")
    if want("leace"):
        M = build_leace(cov, cross, args.leace_eps)
        methods["leace"] = (leace_fn(mu, M, device), leace_fn(mu, M, device), "closed-form linear erasure per token")
    if want("noise"):
        for s in args.noise_levels:
            f = noise_fn(s * rms)
            methods[f"noise{s:g}"] = (f, f, f"Gaussian noise, sigma = {s:g} x rms feature std")
    if want("pool"):
        for p in args.pool_sizes:
            if side * side != T or side % p:
                print(f"skip pool{p}: {side}x{side} grid not divisible")
                continue
            tf, rc = pool_fns(p, side)
            methods[f"pool{p}"] = (tf, rc, f"{p}x{p} average pooling -> {(side // p) ** 2} tokens")
    if want("pca"):
        for r in args.pca_ranks:
            if r < D:
                f = pca_fn(mu, cov, r, device)
                methods[f"pca{r}"] = (f, f, f"top-{r} principal components")

    for name, (tf, rc, desc) in methods.items():
        if name in results and not args.force:
            print(f"[{name}] already done, skipping")
            continue
        print(f"\n[{name}] {desc}")
        torch.manual_seed(0)
        row = {"description": desc, **fidelity(rc, mm_va, device)}
        row["attrs"] = attack_method(tf, mm_tr, mm_va, lab_tr, lab_va, args.attrs, tr_idx, dev_idx, val_idx, args, device)
        print(f"    token cosine {row['cosine']:.3f} | relative error {row['rel_error']:.3f}")
        results[name] = row
        json.dump({"args": vars(args), "results": results}, open(res_path, "w"), indent=2)

    head = ["method"] + [f"{a} probe / linear" for a in args.attrs] + ["cosine", "rel. error"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, r in results.items():
        cells = [name] + [f"{r['attrs'][a]['probe_auroc']:.3f} / {r['attrs'][a]['linear_auroc']:.3f}"
                          for a in args.attrs if a in r["attrs"]] + [f"{r['cosine']:.3f}", f"{r['rel_error']:.3f}"]
        lines.append("| " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print("\n============ METHOD SWEEP (val AUROC; lower = more private) ============\n" + table)
    open(os.path.join(out_dir, "sweep_results.md"), "w").write(table + "\n")
    print(f"saved -> {out_dir} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
