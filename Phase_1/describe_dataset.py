"""
Describe the raw FairFace data for the research report.

Writes, to <Drive>/results/dataset_description/ (or --out_dir):
    dataset_description.md   all tables as Markdown, ready to copy into the report
    *.csv                    the same tables as CSV (split sizes, label counts, balance,
                             crosstabs, associations, image statistics, analysis-subset composition)
    fig_label_distributions.png, fig_composition.png   (+ fig_sample_grid.png with --sample_grid)

What is described:
    - split sizes and the label distribution of age (9 groups), gender and race (7 groups)
    - class balance (majority share, imbalance ratio, normalized entropy)
    - how the labels relate to each other (crosstabs and Cramer's V), which matters for
      privacy experiments because correlated attributes can leak each other
    - image properties from a random sample (size, mode, mean/std colour, brightness)
    - the composition of the subset actually used in the experiments (from the cached features)

Data comes from the same cached copy that extract_features.py uses (local disk -> Drive -> download).

Usage:
    python describe_dataset.py
    python describe_dataset.py --n_img 2000 --sample_grid
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import ClassLabel, Image as HFImage
from scipy.stats import chi2_contingency

from extract_features import YOUNG_BINS, column_as_strings, get_fairface

try:
    import config as C
except ImportError:
    C = None


# --------------------------- tables ---------------------------
def label_order(ds, col):
    f = ds.features[col]
    return list(f.names) if isinstance(f, ClassLabel) else sorted(set(column_as_strings(ds, col)))


def labels_df(ds):
    df = pd.DataFrame({c: column_as_strings(ds, c) for c in ("age", "gender", "race")})
    df["gender"] = df["gender"].str.title()
    df["age_group"] = np.where(df["age"].isin(YOUNG_BINS), "under 30", "30+")
    return df


def counts_table(dfs, orders):
    rows = []
    for split, df in dfs.items():
        for attr in ("age", "gender", "race"):
            vc = df[attr].value_counts().reindex(orders[attr]).fillna(0).astype(int)
            for label, n in vc.items():
                rows.append(dict(split=split, attribute=attr, label=label, count=n,
                                 percent=round(100 * n / len(df), 2)))
    return pd.DataFrame(rows)


def balance_table(counts):
    rows = []
    for (split, attr), g in counts.groupby(["split", "attribute"], sort=False):
        p = g["count"].to_numpy() / g["count"].sum()
        nz = p[p > 0]
        rows.append(dict(split=split, attribute=attr, n_classes=len(g),
                         majority_share_pct=round(100 * p.max(), 2),
                         imbalance_ratio=round(g["count"].max() / max(g["count"].min(), 1), 2),
                         normalized_entropy=round(float(-(nz * np.log(nz)).sum() / np.log(len(g))), 4)))
    return pd.DataFrame(rows)


PAIRS = [("race", "gender"), ("race", "age_group"), ("gender", "age_group")]


def crosstab_table(dfs):
    rows = []
    for split, df in dfs.items():
        for a, b in PAIRS:
            ct = pd.crosstab(df[a], df[b])
            for ra in ct.index:
                for cb in ct.columns:
                    rows.append(dict(split=split, pair=f"{a} x {b}", row=ra, col=cb,
                                     count=int(ct.loc[ra, cb]),
                                     row_percent=round(100 * ct.loc[ra, cb] / ct.loc[ra].sum(), 2)))
    return pd.DataFrame(rows)


def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    chi2 = chi2_contingency(ct, correction=False)[0]
    return float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))


def association_table(dfs):
    return pd.DataFrame([dict(split=s, pair=f"{a} x {b}", cramers_v=round(cramers_v(df[a], df[b]), 4))
                         for s, df in dfs.items() for a, b in PAIRS])


def image_stats(ds, n, seed):
    col = next(k for k, v in ds.features.items() if isinstance(v, HFImage))
    idx = np.random.default_rng(seed).choice(len(ds), min(n, len(ds)), replace=False)
    w, h, modes, means, stds = [], [], [], [], []
    for i in idx:
        im = ds[int(i)][col]
        w.append(im.width); h.append(im.height); modes.append(im.mode)
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        means.append(arr.mean(axis=(0, 1))); stds.append(arr.std(axis=(0, 1)))
    means, stds = np.array(means), np.array(stds)
    bright = means.mean(axis=1)
    return {
        "images_sampled": len(idx),
        "width_min/mean/max": f"{min(w)} / {np.mean(w):.0f} / {max(w)}",
        "height_min/mean/max": f"{min(h)} / {np.mean(h):.0f} / {max(h)}",
        "distinct_sizes": len(set(zip(w, h))),
        "color_modes": ", ".join(f"{m} ({modes.count(m)})" for m in sorted(set(modes))),
        "mean_RGB (0-1)": ", ".join(f"{x:.3f}" for x in means.mean(axis=0)),
        "avg_per_image_std_RGB": ", ".join(f"{x:.3f}" for x in stds.mean(axis=0)),
        "brightness_mean +/- sd": f"{bright.mean():.3f} +/- {bright.std():.3f}",
    }


def subset_table(feat_dir):
    """Composition of the subset actually used (needs extracted features)."""
    meta_p = os.path.join(feat_dir, "meta.json")
    if not os.path.isfile(meta_p):
        return None
    meta = json.load(open(meta_p))
    rows = []
    for split in ("train", "val"):
        lab = np.load(os.path.join(feat_dir, f"{split}_labels.npz"))
        shape = np.load(os.path.join(feat_dir, f"{split}_feats.npy"), mmap_mode="r").shape
        n = len(lab["gender"])
        rows.append(dict(split=split, images=n, feature_shape=str(tuple(shape[1:])),
                         male_pct=round(100 * lab["gender"].mean(), 2),
                         age_30plus_pct=round(100 * lab["age"].mean(), 2),
                         **{f"race_{r}_pct": round(100 * (lab["race"] == i).mean(), 2)
                            for i, r in enumerate(meta["race_names"])}))
    return pd.DataFrame(rows)


def md_table(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


# --------------------------- figures ---------------------------
def plot_label_distributions(counts, orders, path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, attr in zip(axes, ("age", "gender", "race")):
        pv = counts[counts.attribute == attr].pivot(index="label", columns="split", values="percent")
        pv.loc[orders[attr]].plot.bar(ax=ax, rot=40)
        ax.set_title(f"{attr}: share of images (%)"); ax.set_xlabel("")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_composition(df, orders, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, col in zip(axes, ("gender", "age_group")):
        ct = (pd.crosstab(df.race, df[col], normalize="index") * 100).loc[orders["race"]]
        ct.plot.bar(stacked=True, ax=ax, rot=40)
        ax.set_title(f"train: {col} share within each race (%)"); ax.set_xlabel("")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_sample_grid(ds, race_s, race_order, path, per_race=5, seed=0):
    col = next(k for k, v in ds.features.items() if isinstance(v, HFImage))
    rng = np.random.default_rng(seed)
    race_s = np.array(race_s)
    fig, axes = plt.subplots(len(race_order), per_race, figsize=(per_race * 1.8, len(race_order) * 1.9))
    for r, race in enumerate(race_order):
        pick = rng.choice(np.where(race_s == race)[0], per_race, replace=False)
        for c, i in enumerate(pick):
            axes[r, c].imshow(ds[int(i)][col]); axes[r, c].axis("off")
        axes[r, 0].set_title(race, fontsize=8, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ----------------------------- main -----------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=None, help="default: <Drive>/results/dataset_description")
    ap.add_argument("--feature_set", default=C.FEATURE_SET if C else None,
                    help="used only for the analysis-subset table")
    ap.add_argument("--n_img", type=int, default=1000, help="images per split for image statistics")
    ap.add_argument("--sample_grid", action="store_true",
                    help="also save a grid of example faces per race (off by default: sensitive labels)")
    ap.add_argument("--seed", type=int, default=C.SEED if C else 0)
    args = ap.parse_args(argv)
    if args.out_dir is None:
        if C is None:
            ap.error("config.py not importable: pass --out_dir")
        args.out_dir = C.results_dir("dataset_description")
    os.makedirs(args.out_dir, exist_ok=True)

    raw, src = get_fairface()
    print("FairFace from:", src)
    splits = {"train": raw["train"], "val": raw["validation" if "validation" in raw else "val"]}
    dfs = {k: labels_df(v) for k, v in splits.items()}
    orders = {"age": label_order(splits["train"], "age"),
              "gender": sorted(dfs["train"]["gender"].unique()),
              "race": sorted(dfs["train"]["race"].unique())}

    sizes = pd.DataFrame([dict(split=k, n_images=len(v)) for k, v in splits.items()])
    counts = counts_table(dfs, orders)
    balance = balance_table(counts)
    cross = crosstab_table(dfs)
    assoc = association_table(dfs)
    print("sampling image statistics ...")
    img = pd.DataFrame([dict(split=k, **image_stats(v, args.n_img, args.seed)) for k, v in splits.items()])
    subset = subset_table(C.feats_local(args.feature_set)) if (C and args.feature_set) else None
    if subset is None and C and args.feature_set and os.path.isdir(C.feats_drive(args.feature_set)):
        subset = subset_table(C.feats_drive(args.feature_set))

    tables = {"split_sizes": sizes, "label_counts": counts, "class_balance": balance,
              "crosstabs": cross, "label_associations": assoc, "image_statistics": img}
    if subset is not None:
        tables["analysis_subset"] = subset
    for name, t in tables.items():
        t.to_csv(os.path.join(args.out_dir, f"{name}.csv"), index=False)

    plot_label_distributions(counts, orders, os.path.join(args.out_dir, "fig_label_distributions.png"))
    plot_composition(dfs["train"], orders, os.path.join(args.out_dir, "fig_composition.png"))
    if args.sample_grid:
        plot_sample_grid(splits["train"], dfs["train"]["race"].tolist(), orders["race"],
                         os.path.join(args.out_dir, "fig_sample_grid.png"), seed=args.seed)

    md = ["# FairFace raw-data description", "",
          "Source: Hugging Face `HuggingFaceM4/FairFace`, padding 0.25 (CC BY 4.0). "
          f"Age is binarized as under 30 (bins 0-2 to 20-29) vs 30+ for the privacy experiments.", "",
          "## Split sizes", md_table(sizes), "",
          "## Label counts", md_table(counts), "",
          "## Class balance", md_table(balance), "",
          "## Label associations (Cramer's V; 0 = independent, 1 = fully dependent)", md_table(assoc), "",
          "## Crosstabs (train only, row percent)",
          md_table(cross[cross.split == "train"].drop(columns="split")), "",
          f"## Image statistics (random sample of up to {args.n_img} images per split)",
          md_table(img.set_index("split").T.reset_index().rename(columns={"index": "statistic"})), ""]
    if subset is not None:
        md += ["## Analysis subset (used in the experiments)", md_table(subset), ""]
    with open(os.path.join(args.out_dir, "dataset_description.md"), "w") as f:
        f.write("\n".join(md))
    print("saved ->", args.out_dir)
    print(md_table(sizes)); print(md_table(balance)); print(md_table(assoc))


if __name__ == "__main__":
    main()
