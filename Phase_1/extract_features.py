"""
Phase 1, Step A: extract and cache CLIP visual tokens (V) for FairFace.

LLaVA-1.5 uses a frozen CLIP ViT-L/14-336 and takes the hidden states of the
second-to-last layer, dropping the CLS token (576 patch tokens x 1024 dims).
We load that same CLIP tower on its own, so the 7B language model is not needed here.

Caching (needs config.py; see the "Paths" note below). For each of the three inputs the
script checks, in this order, and prints which source it used:
    CLIP weights   : local disk -> Drive (models/) -> fresh download (then saved to both)
    FairFace data  : local disk -> Drive (datasets/) -> fresh download (then saved to both)
    Feature files  : skipped entirely if an up-to-date, complete set already exists
A folder only counts as available if it contains the _COMPLETE marker, which is written last,
so an interrupted download or copy is never mistaken for a finished one.

Output (in the feature folder):
    train_feats.npy / val_feats.npy      fp16, shape (N, tokens, 1024)
    train_labels.npz / val_labels.npz    gender, age, race (int arrays)
    meta.json, _COMPLETE

Paths: read from config.py (MyDrive/ISI_Intern_2026/code/config.py) when it can be imported.
Without config.py there is no caching: everything downloads and you must pass --out_dir.

Usage:
    python extract_features.py --n_train 6500 --n_val 2000 --pool 1 --feature_set fairface_pool1
    python extract_features.py --force            # re-extract even if an up-to-date set exists
From a notebook cell:  main(["--n_train", "500", "--n_val", "200"])
"""
import argparse
import json
import os
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from datasets import ClassLabel, Image as HFImage, load_dataset, load_from_disk
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModel

try:  # project paths; add MyDrive/ISI_Intern_2026/code to sys.path first (see config.py)
    import config as C
except ImportError:
    C = None

CLIP_ID = "openai/clip-vit-large-patch14-336"  # the vision tower used by LLaVA-1.5
HF_DATASET = "HuggingFaceM4/FairFace"
HF_CONFIG = "0.25"  # padding 0.25 (tight crop), the main FairFace setting
YOUNG_BINS = {"0-2", "3-9", "10-19", "20-29"}  # binarize age: under 30 vs 30+


# ------------------------- cached inputs -------------------------
def get_clip_dir():
    """Return (folder with CLIP weights + processor, source description)."""
    if C is None:
        return CLIP_ID, "Hugging Face (no config.py, not cached)"
    name = CLIP_ID.split("/")[-1]
    loc, drv = C.model_local(name), C.model_drive(name)
    if C.is_complete(loc):
        return loc, "local disk"
    if C.is_complete(drv):
        C.copy_complete(drv, loc)
        return loc, "Drive copy"
    print("CLIP weights not on Drive: downloading from Hugging Face ...")
    if os.path.exists(loc):
        shutil.rmtree(loc)
    model = CLIPVisionModel.from_pretrained(CLIP_ID, torch_dtype=torch.float16, use_safetensors=True)
    model.save_pretrained(loc)
    CLIPImageProcessor.from_pretrained(CLIP_ID).save_pretrained(loc)
    del model
    C.mark_complete(loc, {"source": CLIP_ID})
    C.copy_complete(loc, drv)
    return loc, "fresh download (now saved to Drive)"


def get_fairface():
    """Return (DatasetDict with train/validation, source description)."""
    if C is None:
        return load_dataset(HF_DATASET, HF_CONFIG), "Hugging Face (no config.py, not cached)"
    name = f"fairface_{HF_CONFIG}"
    loc, drv = C.dataset_local(name), C.dataset_drive(name)
    if C.is_complete(loc):
        return load_from_disk(loc), "local disk"
    if C.is_complete(drv):
        C.copy_complete(drv, loc)
        return load_from_disk(loc), "Drive copy"
    print("FairFace not on Drive: downloading from Hugging Face ...")
    ds = load_dataset(HF_DATASET, HF_CONFIG)
    if os.path.exists(loc):
        shutil.rmtree(loc)
    ds.save_to_disk(loc)
    C.mark_complete(loc, {"source": f"{HF_DATASET} / {HF_CONFIG}", "n": {k: len(v) for k, v in ds.items()}})
    C.copy_complete(loc, drv)
    return load_from_disk(loc), "fresh download (now saved to Drive)"


def features_up_to_date(path, requested):
    meta_path = os.path.join(path, "meta.json")
    if C is None or not C.is_complete(path) or not os.path.isfile(meta_path):
        return False
    with open(meta_path) as f:
        meta = json.load(f)
    return all(meta.get(k) == v for k, v in requested.items())


# ----------------------------- labels -----------------------------
def column_as_strings(ds, name):
    """Read a label column as strings, whether stored as strings or ClassLabel ints."""
    col = ds[name]  # reading a non-image column does not decode images
    feat = ds.features[name]
    if isinstance(feat, ClassLabel):
        return [feat.int2str(v) for v in col]
    return [str(v) for v in col]


def balanced_indices(gender, age_bin, n, seed):
    """Pick ~n indices with equal counts per (gender, age_bin) cell."""
    total = len(gender)
    if n is None or n >= total:
        return np.arange(total)
    rng = np.random.default_rng(seed)
    cells = {}
    for i, key in enumerate(zip(gender, age_bin)):
        cells.setdefault(key, []).append(i)
    per_cell = n // len(cells)
    chosen, leftovers = [], []
    for idx in cells.values():
        idx = np.array(idx)
        rng.shuffle(idx)
        chosen.extend(idx[:per_cell].tolist())
        leftovers.extend(idx[per_cell:].tolist())
    short = n - len(chosen)  # top up if some cells were too small
    if short > 0 and leftovers:
        leftovers = np.array(leftovers)
        rng.shuffle(leftovers)
        chosen.extend(leftovers[:short].tolist())
    return np.array(sorted(chosen))


# --------------------------- extraction ---------------------------
class ImageDS(Dataset):
    def __init__(self, ds):
        self.ds = ds
        self.col = next(k for k, v in ds.features.items() if isinstance(v, HFImage))

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i][self.col].convert("RGB")


@torch.no_grad()
def extract_split(model, processor, ds, out_path, pool, device, dtype, bs, workers):
    n = len(ds)
    side = 336 // 14  # 24 x 24 patch grid
    tokens = (side // pool) ** 2
    mm = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.float16, shape=(n, tokens, model.config.hidden_size)
    )
    loader = DataLoader(
        ImageDS(ds), batch_size=bs, num_workers=workers,
        collate_fn=lambda imgs: processor(images=imgs, return_tensors="pt")["pixel_values"],
    )
    ptr = 0
    for px in tqdm(loader, desc=os.path.basename(out_path)):
        out = model(pixel_values=px.to(device, dtype=dtype), output_hidden_states=True)
        h = out.hidden_states[-2][:, 1:, :]  # layer -2, CLS dropped -> (B, 576, 1024)
        if pool > 1:  # average-pool the patch grid to cut storage (pool=2 -> 144 tokens)
            b, t, d = h.shape
            h = h.transpose(1, 2).reshape(b, d, side, side).float()
            h = F.avg_pool2d(h, pool).flatten(2).transpose(1, 2)
        mm[ptr:ptr + h.size(0)] = h.half().cpu().numpy()
        ptr += h.size(0)
    mm.flush()
    assert ptr == n, f"wrote {ptr} rows, expected {n}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=None, help="default: config.feats_local(feature_set)")
    ap.add_argument("--feature_set", default=C.FEATURE_SET if C else None,
                    help="name of the feature folder, e.g. fairface_pool1")
    ap.add_argument("--copy_to_drive", action=argparse.BooleanOptionalAction, default=True,
                    help="after extraction copy the folder to Drive (needs config.py)")
    ap.add_argument("--force", action="store_true", help="re-extract even if an up-to-date set exists")
    ap.add_argument("--n_train", type=int, default=6500)
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--pool", type=int, default=1, choices=[1, 2, 3, 4, 6],
                    help="avg-pool factor on the 24x24 patch grid (1 = keep all 576 tokens)")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=C.SEED if C else 0)
    args = ap.parse_args(argv)

    if args.out_dir is None:
        if C is None or not args.feature_set:
            ap.error("config.py not importable: pass --out_dir (or add its folder to sys.path)")
        args.out_dir = C.feats_local(args.feature_set)
    if args.feature_set and f"pool{args.pool}" not in args.feature_set:
        print(f"WARNING: feature_set '{args.feature_set}' does not mention pool{args.pool}")

    requested = {"req_n_train": args.n_train, "req_n_val": args.n_val,
                 "pool": args.pool, "seed": args.seed}
    if C is not None and args.feature_set and not args.force:
        if features_up_to_date(args.out_dir, requested):
            print("features already extracted (local disk, same settings) -> nothing to do")
            return
        if features_up_to_date(C.feats_drive(args.feature_set), requested):
            C.copy_feats_to_local(args.feature_set)
            print("features already extracted (Drive copy, same settings) -> copied to local disk")
            return
    if os.path.exists(args.out_dir):  # leftover from an interrupted or different run
        known = {"train_feats.npy", "val_feats.npy", "train_labels.npz", "val_labels.npz",
                 "meta.json", "_COMPLETE"}
        extra = set(os.listdir(args.out_dir)) - known
        if extra:  # never delete a folder that holds anything we did not create
            ap.error(f"{args.out_dir} contains unrelated files {sorted(extra)[:3]}; pick another --out_dir")
        shutil.rmtree(args.out_dir)
    os.makedirs(args.out_dir)
    print("writing features to:", args.out_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    clip_dir, src = get_clip_dir()
    print("CLIP weights from:", src)
    processor = CLIPImageProcessor.from_pretrained(clip_dir)
    model = CLIPVisionModel.from_pretrained(clip_dir, torch_dtype=dtype).to(device).eval()

    raw, src = get_fairface()
    print("FairFace from:", src)
    split_names = {"train": "train", "val": "validation" if "validation" in raw else "val"}

    meta = {"clip": CLIP_ID, "layer": -2, "dataset": f"{HF_DATASET}/{HF_CONFIG}", **requested}
    race_names = sorted(set(column_as_strings(raw[split_names["train"]], "race")))
    meta["race_names"] = race_names
    meta["gender_names"] = ["Female", "Male"]
    meta["age_rule"] = "0 = under 30 (bins 0-2..20-29), 1 = 30+"

    for split, n in (("train", args.n_train), ("val", args.n_val)):
        ds_all = raw[split_names[split]]
        gender_s = [g.lower() for g in column_as_strings(ds_all, "gender")]
        if set(gender_s) != {"male", "female"}:
            raise ValueError(f"unexpected gender labels: {sorted(set(gender_s))}")
        age_s = column_as_strings(ds_all, "age")
        race_s = column_as_strings(ds_all, "race")
        age_bin = ["young" if a in YOUNG_BINS else "old" for a in age_s]
        idx = balanced_indices(gender_s, age_bin, n, args.seed)
        ds = ds_all.select(idx.tolist())

        labels = {
            "gender": np.array([1 if gender_s[i] == "male" else 0 for i in idx]),
            "age": np.array([0 if age_bin[i] == "young" else 1 for i in idx]),
            "race": np.array([race_names.index(race_s[i]) for i in idx]),
        }
        np.savez(os.path.join(args.out_dir, f"{split}_labels.npz"), **labels)

        extract_split(model, processor, ds, os.path.join(args.out_dir, f"{split}_feats.npy"),
                      args.pool, device, dtype, args.bs, args.workers)
        meta[f"n_{split}"] = int(len(idx))
        print(f"{split}: {len(idx)} images | male fraction={labels['gender'].mean():.2f} "
              f"| age 30+ fraction={labels['age'].mean():.2f}")

    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if C is not None:
        C.mark_complete(args.out_dir, {"feature_set": args.feature_set})  # marker written last
    print("done ->", args.out_dir)

    if args.copy_to_drive and C is not None and args.feature_set:
        dst = C.copy_feats_to_drive(args.feature_set)
        print("copied to Drive ->", dst)


if __name__ == "__main__":
    main()
