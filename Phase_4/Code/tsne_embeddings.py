"""
Phase 4B: t-SNE of mean-pooled tokens, raw vs privacy-transformed, coloured by gender and by age group.

t-SNE pictures are easy to over-read, so every panel also reports NUMBERS computed in the full 1024-d space
(not in 2-D): 5-fold kNN accuracy and the silhouette of the attribute classes (silhouette near 0 = no clusters).

Panels: raw | leace | noise (sigma_rel) | trained adapter (optional, from a Phase 3 / Phase 2 run).
Usage:
    python tsne_embeddings.py
    python tsne_embeddings.py --adapter_run phase3 --adapter pcgrad_p --noise 48 --n 1500
Output: <Drive>/results/tsne/tsne_<attr>.png, tsne_metrics.md, tsne_metrics.json
"""
import argparse
import json
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
while CODE_ROOT != os.path.dirname(CODE_ROOT) and not os.path.isfile(os.path.join(CODE_ROOT, "config.py")):
    CODE_ROOT = os.path.dirname(CODE_ROOT)
for p in (CODE_ROOT, os.path.join(CODE_ROOT, "Phase_1"), os.path.join(CODE_ROOT, "Phase_2"),
          os.path.join(CODE_ROOT, "Phase_3"), os.path.join(CODE_ROOT, "Phase_3", "code"),
          os.path.dirname(os.path.abspath(__file__))):  # works from any Phase_N folder under code/
    sys.path.insert(0, p)

import numpy as np
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

import config as C
from method_sweep import build_leace, leace_fn, noise_fn, token_stats

NAMES = {"gender": ["female", "male"], "age": ["under 30", "30+"]}


@torch.no_grad()
def pooled(mm, idx, transform, device, bs=64):
    out = []
    for s in range(0, len(idx), bs):
        x = torch.from_numpy(mm[np.sort(idx[s:s + bs])].astype(np.float32)).to(device)
        if transform is not None:
            x = transform(x)
        out.append(x.mean(1).cpu())
    return torch.cat(out).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature_set", default=C.FEATURE_SET)
    ap.add_argument("--attrs", nargs="+", default=["gender", "age"])
    ap.add_argument("--n", type=int, default=1500, help="validation images to embed")
    ap.add_argument("--noise", type=float, default=48.0, help="sigma / rms feature std (0 = skip)")
    ap.add_argument("--adapter_run", default=None, help="run holding a trained adapter, e.g. phase3")
    ap.add_argument("--adapter", default="pcgrad_p")
    ap.add_argument("--stats_images", type=int, default=5850)
    ap.add_argument("--perplexity", type=float, default=30)
    ap.add_argument("--run_name", default="tsne")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = C.copy_feats_to_local(args.feature_set)
    mm_tr, mm_va = (np.load(os.path.join(d, f"{s}_feats.npy"), mmap_mode="r") for s in ("train", "val"))
    ltr, lva = np.load(os.path.join(d, "train_labels.npz")), np.load(os.path.join(d, "val_labels.npz"))
    lab_tr, lab_va = {a: ltr[a] for a in args.attrs}, {a: lva[a] for a in args.attrs}
    D = mm_tr.shape[-1]
    idx = np.sort(np.random.default_rng(args.seed).choice(len(mm_va), min(args.n, len(mm_va)), replace=False))

    sub = np.sort(np.random.default_rng(1).choice(len(mm_tr), min(args.stats_images, len(mm_tr)), replace=False))
    mu, cov, cross = token_stats(mm_tr, [lab_tr[a] for a in args.attrs], sub, device)
    transforms = {"raw": None, "LEACE": leace_fn(mu, build_leace(cov, cross), device)}
    if args.noise > 0:
        rms = float((cov.diagonal().sum() / D).sqrt())
        torch.manual_seed(args.seed)
        transforms[f"noise x{args.noise:g}"] = noise_fn(args.noise * rms)
    if args.adapter_run:
        from attack_checkpoint import load_adapter
        ad, _ = load_adapter(args.adapter_run, args.adapter, D, device)
        transforms[f"adapter ({args.adapter})"] = lambda x, m=ad: m(x)

    feats = {k: pooled(mm_va, idx, tf, device) for k, tf in transforms.items()}
    out = C.results_dir(args.run_name)
    os.makedirs(out, exist_ok=True)
    emb = {}
    for k, X in feats.items():
        Z = StandardScaler().fit_transform(X)
        emb[k] = TSNE(2, perplexity=min(args.perplexity, (len(Z) - 1) / 3), init="pca", random_state=args.seed).fit_transform(Z)
        print(f"t-SNE done: {k}")

    metrics = {}
    for a in args.attrs:
        y = lab_va[a][idx]
        metrics[a] = {}
        fig, axes = plt.subplots(1, len(feats), figsize=(4.2 * len(feats), 4.2), squeeze=False)
        for ax, (k, E) in zip(axes[0], emb.items()):
            Z = StandardScaler().fit_transform(feats[k])
            knn = float(cross_val_score(KNeighborsClassifier(15), Z, y, cv=5).mean())
            sil = float(silhouette_score(Z, y))
            metrics[a][k] = {"knn_acc": knn, "silhouette": sil}
            for c, col in zip(np.unique(y), ("#d95f02", "#1b9e77")):
                m = y == c
                ax.scatter(E[m, 0], E[m, 1], s=6, alpha=0.6, c=col, label=NAMES.get(a, [str(c)] * 9)[int(c)])
            ax.set_title(f"{k}\nkNN acc {knn:.2f} | silhouette {sil:.3f}", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
        axes[0][0].legend(markerscale=3, loc="best", fontsize=8)
        fig.suptitle(f"t-SNE of mean-pooled tokens, coloured by {a}", y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"tsne_{a}.png"), dpi=160, bbox_inches="tight")
        plt.close(fig)

    lines = ["| attribute | tokens | kNN accuracy | silhouette |", "|---|---|---|---|"]
    for a in args.attrs:
        for k, m in metrics[a].items():
            lines.append(f"| {a} | {k} | {m['knn_acc']:.3f} | {m['silhouette']:.3f} |")
    table = "\n".join(lines)
    print("\n" + table)
    open(os.path.join(out, "tsne_metrics.md"), "w").write(table + "\n")
    json.dump({"args": vars(args), "metrics": metrics}, open(os.path.join(out, "tsne_metrics.json"), "w"), indent=2)
    print("saved ->", out)


if __name__ == "__main__":
    main()
