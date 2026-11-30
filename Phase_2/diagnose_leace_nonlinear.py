"""
Phase 2c diagnostic: WHERE does the leak that survives LEACE live?

LEACE makes Cov(token, label) = 0, so a linear predictor on the mean-pooled tokens is at chance (you saw 0.508),
yet the attention probe still gets 0.994. This script feeds the same LEACE-erased tokens to attackers of growing
nonlinearity, on raw tokens and on LEACE tokens, to localise the surviving information:

  A  linear on mean-pooled tokens          (what LEACE guarantees against)
  B  MLP on mean-pooled tokens             (nonlinear in the first moment)
  C  MLP on [mean, std over tokens]        (adds second-order spread across the 576 tokens)
  D  linear on mean of LayerNorm(tokens)   (the probe's first layer is a per-token LayerNorm = nonlinear rescale)
  E  MLP on mean of LayerNorm(tokens)

Reading: if B stays ~0.5 but C or D/E jump, the leak is second-order / hidden by per-token rescaling; if B is
already high, the information is nonlinearly encoded in the token mean itself.

Usage:  python diagnose_leace_nonlinear.py          (a few minutes on GPU)
"""
import argparse
import json
import os
import sys

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, "Phase_1"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from inlp import auroc_scores, ridge_fit
from method_sweep import build_leace, leace_fn, token_stats


@torch.no_grad()
def feature_sets(mm, transform, device, bs=64):
    mean, std, lnmean = [], [], []
    for s in range(0, len(mm), bs):
        x = torch.from_numpy(mm[s:s + bs].astype(np.float32)).to(device)
        if transform is not None:
            x = transform(x)
        mean.append(x.mean(1).cpu())
        std.append(x.std(1).cpu())
        lnmean.append(F.layer_norm(x, x.shape[-1:]).mean(1).cpu())
    return {"mean": torch.cat(mean), "meanstd": torch.cat([torch.cat(mean), torch.cat(std)], 1),
            "lnmean": torch.cat(lnmean)}


def fit_mlp(Xtr, ytr, Xdev, ydev, Xva, yva, ncls, device, epochs=200, patience=15, seed=0):
    torch.manual_seed(seed)
    m, s = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xdev, Xva = [((a - m) / s).to(device) for a in (Xtr, Xdev, Xva)]
    ytr_t, ydev_t = torch.as_tensor(ytr).long().to(device), torch.as_tensor(ydev).long().to(device)
    net = nn.Sequential(nn.Dropout(0.1), nn.Linear(Xtr.shape[1], 512), nn.GELU(), nn.Dropout(0.2),
                        nn.Linear(512, 256), nn.GELU(), nn.Linear(256, ncls)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), device=device)
        for a in range(0, len(perm), 128):
            i = perm[a:a + 128]
            opt.zero_grad()
            F.cross_entropy(net(Xtr[i]), ytr_t[i]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            dev_auc = auroc_scores(ydev, torch.softmax(net(Xdev), -1).cpu().numpy())
        if dev_auc > best + 1e-4:
            best, bad = dev_auc, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return auroc_scores(yva, torch.softmax(net(Xva), -1).cpu().numpy())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature_set", default=C.FEATURE_SET)
    ap.add_argument("--run_name", default="diagnose_leace")
    ap.add_argument("--attrs", nargs="+", default=["gender", "age"])
    ap.add_argument("--stats_images", type=int, default=5850)
    ap.add_argument("--leace_eps", type=float, default=1e-3)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--epochs", type=int, default=200)
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = C.copy_feats_to_local(args.feature_set)
    mm_tr, mm_va = (np.load(os.path.join(d, f"{s}_feats.npy"), mmap_mode="r") for s in ("train", "val"))
    ltr, lva = np.load(os.path.join(d, "train_labels.npz")), np.load(os.path.join(d, "val_labels.npz"))
    lab_tr, lab_va = {a: ltr[a] for a in args.attrs}, {a: lva[a] for a in args.attrs}
    perm = np.random.default_rng(0).permutation(len(mm_tr))
    n_dev = int(0.1 * len(perm))
    dev_idx, tr_idx = np.sort(perm[:n_dev]), np.sort(perm[n_dev:])

    sub = np.random.default_rng(1).choice(tr_idx, min(args.stats_images, len(tr_idx)), replace=False)
    mu, cov, cross = token_stats(mm_tr, [lab_tr[a] for a in args.attrs], sub, device)
    leace = leace_fn(mu, build_leace(cov, cross, args.leace_eps), device)

    rows = {}
    for name, tf in (("raw", None), ("leace", leace)):
        print(f"\n[{name}] extracting pooled feature sets ...")
        Ftr, Fva = feature_sets(mm_tr, tf, device), feature_sets(mm_va, tf, device)
        rows[name] = {}
        for attr in args.attrs:
            ytr, yva = lab_tr[attr], lab_va[attr]
            ncls = int(max(ytr.max(), yva.max()) + 1)
            r = {}
            X, Xv = Ftr["mean"].double().numpy(), Fva["mean"].double().numpy()
            mu_x = X[tr_idx].mean(0)
            W = ridge_fit(X[tr_idx] - mu_x, ytr[tr_idx], ncls)
            r["A linear(mean)"] = auroc_scores(yva, (Xv - mu_x) @ W)
            X2, X2v = Ftr["lnmean"].double().numpy(), Fva["lnmean"].double().numpy()
            mu2 = X2[tr_idx].mean(0)
            W2 = ridge_fit(X2[tr_idx] - mu2, ytr[tr_idx], ncls)
            r["D linear(LN-mean)"] = auroc_scores(yva, (X2v - mu2) @ W2)
            for label, key in (("B MLP(mean)", "mean"), ("C MLP(mean,std)", "meanstd"), ("E MLP(LN-mean)", "lnmean")):
                r[label] = max(fit_mlp(Ftr[key][tr_idx], ytr[tr_idx], Ftr[key][dev_idx], ytr[dev_idx], Fva[key], yva,
                                       ncls, device, args.epochs, seed=s) for s in args.seeds)
            rows[name][attr] = r
            print(f"  {attr}: " + " | ".join(f"{k} {v:.3f}" for k, v in r.items()))

    cols = list(next(iter(rows["raw"].values())).keys())
    lines = ["| tokens | attribute | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for name in rows:
        for attr in args.attrs:
            lines.append(f"| {name} | {attr} | " + " | ".join(f"{rows[name][attr][c]:.3f}" for c in cols) + " |")
    table = "\n".join(lines)
    print("\n============ LEACE NONLINEAR DIAGNOSTIC (val AUROC) ============\n" + table)
    out = C.results_dir(args.run_name)
    os.makedirs(out, exist_ok=True)
    json.dump({"args": vars(args), "rows": rows}, open(os.path.join(out, "diagnose_leace.json"), "w"), indent=2)
    open(os.path.join(out, "diagnose_leace.md"), "w").write(table + "\n")
    print("saved ->", out)


if __name__ == "__main__":
    main()
