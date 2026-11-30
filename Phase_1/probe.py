"""
Phase 1, Steps B and C: train the "Hacker" probe on cached visual tokens and measure the leak.

The AttentionPoolProbe class is reused in later phases (privacy loss, fresh-Hacker test).

Paths: read from config.py (MyDrive/ISI_Intern_2026/code/config.py) when it can be imported.
With config available, no path arguments are needed: features are copied from Drive to the local
disk if the local copy is missing or incomplete, and results go to  <Drive>/results/<run_name>/.  Without config, pass both paths.

Usage (terminal / notebook cell):
    python probe.py --feature_set fairface_pool1 --run_name phase1_gender_age_race
    python probe.py --feat_dir /content/feats --out_dir /content/probe_out   # explicit paths
From a notebook cell you can also call:  main(["--epochs", "3", "--n_boot", "100"])
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:  # project paths; add MyDrive/ISI_Intern_2026/code to sys.path first (see config.py)
    import config as C
except ImportError:
    C = None


# ----------------------------- model -----------------------------
class AttentionPoolProbe(nn.Module):
    """Learned-query attention pooling -> MLP -> class logits."""

    def __init__(self, d_in, n_classes, d_model=256, n_queries=4, n_heads=4,
                 hidden=512, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.proj = nn.Linear(d_in, d_model)
        self.queries = nn.Parameter(torch.randn(n_queries, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.LayerNorm(n_queries * d_model),
            nn.Linear(n_queries * d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, v):  # v: (B, tokens, d_in)
        x = self.proj(self.norm(v))
        q = self.queries.unsqueeze(0).expand(x.size(0), -1, -1)
        pooled, _ = self.attn(q, x, x)  # (B, n_queries, d_model)
        return self.mlp(pooled.flatten(1))


# ----------------------------- data ------------------------------
def batches(mm, y, idx, bs, shuffle, rng):
    idx = np.array(idx)
    if shuffle:
        rng.shuffle(idx)
    for s in range(0, len(idx), bs):
        b = np.sort(idx[s:s + bs])
        yield torch.from_numpy(mm[b].astype(np.float32)), torch.from_numpy(y[b]).long()


def mean_pool(mm, chunk=512):
    out = []
    for s in range(0, len(mm), chunk):
        out.append(mm[s:s + chunk].astype(np.float32).mean(axis=1))
    return np.concatenate(out)


# ---------------------------- metrics ----------------------------
def auroc(y, probs):
    """Binary AUROC, or macro one-vs-rest AUROC for >2 classes."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.shape[1] == 2:
        return roc_auc_score(y, probs[:, 1])
    probs = probs / probs.sum(axis=1, keepdims=True)
    return roc_auc_score(y, probs, multi_class="ovr", average="macro",
                         labels=list(range(probs.shape[1])))


def bootstrap_ci(y, probs, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        try:
            vals.append(auroc(y[i], probs[i]))
        except ValueError:  # a resample missing a class
            continue
    return tuple(np.percentile(vals, [2.5, 97.5]))


@torch.no_grad()
def predict(model, mm, y, idx, bs, device, transform=None):
    model.eval()
    probs = []
    for xb, _ in batches(mm, y, idx, bs, False, None):
        xb = xb.to(device)
        if transform is not None:  # e.g. a frozen adapter (Phase 2/4)
            xb = transform(xb)
        probs.append(torch.softmax(model(xb), dim=-1).cpu().numpy())
    # batches() sorts indices within each batch; idx is already sorted, so order is preserved
    return np.concatenate(probs)


# ---------------------------- training ---------------------------
def train_probe(mm_tr, y_tr, tr_idx, dev_idx, n_classes, args, device, transform=None):
    rng = np.random.default_rng(args.seed)
    model = AttentionPoolProbe(mm_tr.shape[-1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    lossf = nn.CrossEntropyLoss()
    best, best_state, bad = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        for xb, yb in batches(mm_tr, y_tr, tr_idx, args.bs, True, rng):
            opt.zero_grad()
            xb = xb.to(device)
            if transform is not None:  # frozen transform: no gradients through it
                with torch.no_grad():
                    xb = transform(xb)
            loss = lossf(model(xb), yb.to(device))
            loss.backward()
            opt.step()
        dev_auc = auroc(y_tr[np.sort(dev_idx)],
                        predict(model, mm_tr, y_tr, np.sort(dev_idx), args.bs, device, transform))
        print(f"  epoch {epoch + 1:02d} | last loss {loss.item():.3f} | dev AUROC {dev_auc:.4f}")
        if dev_auc > best + 1e-4:
            best, bad = dev_auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", default=None,
                    help="default: config.feats_local(feature_set), copied from Drive if missing")
    ap.add_argument("--out_dir", default=None,
                    help="default: config.results_dir(run_name)")
    ap.add_argument("--feature_set", default=C.FEATURE_SET if C else None)
    ap.add_argument("--run_name", default="phase1_gender_age_race")
    ap.add_argument("--attrs", nargs="+", default=["gender", "age", "race"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--dev_frac", type=float, default=0.1,
                    help="fraction of TRAIN held out for early stopping (val stays untouched)")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=C.SEED if C else 0)
    args = ap.parse_args(argv)

    if args.feat_dir is None or args.out_dir is None:
        if C is None or not args.feature_set:
            ap.error("config.py not importable: pass --feat_dir and --out_dir "
                     "(or add its folder to sys.path)")
    if args.feat_dir is None:  # no-op if the local copy is complete; else copies from Drive
        args.feat_dir = C.copy_feats_to_local(args.feature_set)
    if args.out_dir is None:
        args.out_dir = C.results_dir(args.run_name)
    print("features:", args.feat_dir, "| results:", args.out_dir)
    for fn in ("train_feats.npy", "val_feats.npy", "train_labels.npz", "val_labels.npz"):
        if not os.path.isfile(os.path.join(args.feat_dir, fn)):
            ap.error(f"{fn} not found in {args.feat_dir}: run extract_features.py first")

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    mm_tr = np.load(os.path.join(args.feat_dir, "train_feats.npy"), mmap_mode="r")
    mm_va = np.load(os.path.join(args.feat_dir, "val_feats.npy"), mmap_mode="r")
    lab_tr = np.load(os.path.join(args.feat_dir, "train_labels.npz"))
    lab_va = np.load(os.path.join(args.feat_dir, "val_labels.npz"))
    print(f"train {mm_tr.shape} | val {mm_va.shape} | device {device}")

    # early-stopping split taken from train only
    perm = np.random.default_rng(args.seed).permutation(len(mm_tr))
    n_dev = int(len(perm) * args.dev_frac)
    dev_idx, tr_idx = perm[:n_dev], perm[n_dev:]

    print("computing mean-pooled tokens for the linear baseline ...")
    mp_tr, mp_va = mean_pool(mm_tr), mean_pool(mm_va)
    val_idx = np.arange(len(mm_va))

    results = {}
    for attr in args.attrs:
        y_tr, y_va = lab_tr[attr], lab_va[attr]
        n_classes = int(max(y_tr.max(), y_va.max()) + 1)
        print(f"\n=== {attr} ({n_classes} classes) ===")

        model = train_probe(mm_tr, y_tr, tr_idx, dev_idx, n_classes, args, device)
        torch.save(model.state_dict(), os.path.join(args.out_dir, f"probe_{attr}.pt"))
        p = predict(model, mm_va, y_va, val_idx, args.bs, device)
        auc, (lo, hi) = auroc(y_va, p), bootstrap_ci(y_va, p, args.n_boot)

        lin = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        lin.fit(mp_tr[tr_idx], y_tr[tr_idx])
        p_lin = lin.predict_proba(mp_va)
        auc_lin = auroc(y_va, p_lin)

        majority_acc = float(np.bincount(y_va).max() / len(y_va))
        results[attr] = {
            "probe_auroc": auc, "probe_ci95": [lo, hi],
            "probe_acc": float((p.argmax(1) == y_va).mean()),
            "linear_meanpool_auroc": auc_lin,
            "majority_auroc": 0.5, "majority_acc": majority_acc,
        }

    print("\n==================== LEAK TABLE (raw tokens, val set) ====================")
    print(f"{'attribute':<10}{'probe AUROC [95% CI]':<30}{'linear AUROC':<14}{'majority AUROC'}")
    for a, r in results.items():
        ci = f"{r['probe_auroc']:.3f} [{r['probe_ci95'][0]:.3f}, {r['probe_ci95'][1]:.3f}]"
        print(f"{a:<10}{ci:<30}{r['linear_meanpool_auroc']:<14.3f}{r['majority_auroc']:.3f}")
    with open(os.path.join(args.out_dir, "leak_table.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("saved ->", args.out_dir)


if __name__ == "__main__":
    main()
