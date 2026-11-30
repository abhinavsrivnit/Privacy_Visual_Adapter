"""
Diagnostic: how much LINEAR leak is left after erasing a k-dimensional subspace?

For each starting-subspace method (lda, inlp, random) and each k, erase the subspace from the
token-averaged features and fit a fresh closed-form linear classifier (ridge) on the erased training
features, then score it on the validation set. Also reports how much of the token energy is removed.

How to read it
    linear AUROC stays high after erasing  -> the chosen directions miss the linear leak (bad directions)
    linear AUROC ~0.5 but the attention probe of phase2_experiments.py still reads the tokens
                                           -> the remaining leak is non-linear / token-specific
Averaging commutes with a linear projection, so erasing then averaging equals averaging then erasing.
CPU only, no torch needed (a few minutes at most).

Usage:
    python diagnose_linear_leak.py
    python diagnose_linear_leak.py --ks 8 32 64 128 256 --attrs gender age race
"""
import argparse
import json
import os

import numpy as np

import sys
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../code (config.py)
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, "Phase_1"))                   # probe.py

import config as C
from inlp import auroc_scores, cached_meanpool, inlp_subspace, ridge_fit
from subspace_utils import build_subspace, class_mean_directions, interleave


def linear_auroc(Xtr, ytr, Xva, yva, n_classes, ridge=1e-2):
    mu = Xtr.mean(0)
    W = ridge_fit(Xtr - mu, ytr, n_classes, ridge)
    return auroc_scores(yva, (Xva - mu) @ W)


def erase(X, Q):
    return X - (X @ Q) @ Q.T if Q.shape[1] else X


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature_set", default=C.FEATURE_SET)
    ap.add_argument("--run_name", default="diagnose_linear_leak")
    ap.add_argument("--attrs", nargs="+", default=["gender", "age"])
    ap.add_argument("--ks", nargs="+", type=int, default=[8, 32, 64, 128, 256])
    ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--inlp_stop", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args(argv)

    feat_dir = C.copy_feats_to_local(args.feature_set)
    out_dir = C.results_dir(args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    mm_tr = np.load(os.path.join(feat_dir, "train_feats.npy"), mmap_mode="r")
    mm_va = np.load(os.path.join(feat_dir, "val_feats.npy"), mmap_mode="r")
    Xtr = cached_meanpool(mm_tr, os.path.join(feat_dir, "train_meanpool.npy")).astype(np.float64)
    Xva = cached_meanpool(mm_va, os.path.join(feat_dir, "val_meanpool.npy")).astype(np.float64)
    ltr, lva = np.load(os.path.join(feat_dir, "train_labels.npz")), np.load(os.path.join(feat_dir, "val_labels.npz"))
    ytr = {a: ltr[a] for a in args.attrs}
    yva = {a: lva[a] for a in args.attrs}
    ncls = {a: int(max(ytr[a].max(), yva[a].max()) + 1) for a in args.attrs}
    d = Xtr.shape[1]

    perm = np.random.default_rng(args.seed).permutation(len(Xtr))
    n_dev = int(0.1 * len(perm))
    dev_i, fit_i = perm[:n_dev], perm[n_dev:]
    energy_total = float((Xtr ** 2).sum())

    rows = [{"method": "none", "k": 0, "n_data_dirs": 0, "energy_removed": 0.0,
             **{a: linear_auroc(Xtr, ytr[a], Xva, yva[a], ncls[a], args.ridge) for a in args.attrs}}]

    kmax = max(args.ks)
    Q_inlp, hist = inlp_subspace(Xtr[fit_i], {a: ytr[a][fit_i] for a in args.attrs},
                                 Xtr[dev_i], {a: ytr[a][dev_i] for a in args.attrs},
                                 k_max=kmax, ridge=args.ridge, stop_auroc=args.inlp_stop)
    print(f"INLP found {Q_inlp.shape[1]} directions (budget {kmax})")
    lda_blocks = [interleave([class_mean_directions(Xtr, ytr[a]) for a in args.attrs])]

    for k in args.ks:
        subspaces = {
            "lda": build_subspace(lda_blocks, k, d, seed=args.seed),
            "inlp": build_subspace([Q_inlp[:, :k]] if Q_inlp.shape[1] else [], k, d, seed=args.seed),
            "random": build_subspace([], k, d, seed=args.seed),
        }
        for name, (Q, n_data) in subspaces.items():
            Q = Q.astype(np.float64)
            Etr, Eva = erase(Xtr, Q), erase(Xva, Q)
            row = {"method": name, "k": k, "n_data_dirs": int(n_data),
                   "energy_removed": 1 - float((Etr ** 2).sum()) / energy_total}
            for a in args.attrs:
                row[a] = linear_auroc(Etr, ytr[a], Eva, yva[a], ncls[a], args.ridge)
            rows.append(row)
            print(f"  {name:6s} k={k:4d} ({n_data} from data) | energy removed {row['energy_removed']:.3f} | "
                  + " | ".join(f"{a} {row[a]:.3f}" for a in args.attrs))

    head = ["method", "k", "dirs from data", "energy removed"] + [f"{a} linear AUROC" for a in args.attrs]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append(f"| {r['method']} | {r['k']} | {r['n_data_dirs']} | {r['energy_removed']:.3f} | "
                     + " | ".join(f"{r[a]:.3f}" for a in args.attrs) + " |")
    table = "\n".join(lines)
    print("\n=========== LINEAR LEAK AFTER ERASING (val set, token-averaged features) ===========\n" + table)
    with open(os.path.join(out_dir, "linear_leak.md"), "w") as f:
        f.write(table + "\n")
    with open(os.path.join(out_dir, "linear_leak.json"), "w") as f:
        json.dump({"args": vars(args), "inlp_history": hist, "rows": rows}, f, indent=2)
    np.save(os.path.join(out_dir, "inlp_directions.npy"), Q_inlp)
    print("saved ->", out_dir)


if __name__ == "__main__":
    main()
