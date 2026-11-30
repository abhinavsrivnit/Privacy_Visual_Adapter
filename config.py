"""
Shared path config. Put this file in  MyDrive/ISI_Intern_2026/code/  and import it everywhere.

Drive folder: MyDrive/ISI_Intern_2026/
(link: https://drive.google.com/drive/folders/1ByR1fXh15NYuefm--sXW2LjR-eYNyL4L)
Colab reaches it through the mount path below; the link itself is not used by code.

Notebook setup (first cell of every notebook):
    from google.colab import drive; drive.mount("/content/drive")
    import sys; sys.path.append("/content/drive/MyDrive/ISI_Intern_2026/code")
    import config as C; C.make_dirs()
"""
import json
import os
import shutil
import time

ROOT = "/content/drive/MyDrive/ISI_Intern_2026"   # Drive (permanent, slow)
LOCAL = "/content/work"                           # Colab disk (fast, wiped each session)

CODE = f"{ROOT}/code"
NOTEBOOKS = f"{ROOT}/notebooks"
MODELS = f"{ROOT}/models"              # cached model weights (e.g. CLIP vision tower)
DATASETS = f"{ROOT}/datasets"          # cached raw datasets (e.g. FairFace on disk)
FEATURES = f"{ROOT}/features"          # cached tokens, one subfolder per setting
DATA = f"{ROOT}/data"                  # VQAv2 JSONs, COCO images (Week 3 onward)
CHECKPOINTS = f"{ROOT}/checkpoints"    # adapter / Hacker checkpoints, one subfolder per run
RESULTS = f"{ROOT}/results"            # tables, probe weights, plots, logs

# Settings you can change in one place
FEATURE_SET = "fairface_pool1"         # name of the feature folder (pool1 = 576 tokens)
SEED = 0


def feats_drive(name=FEATURE_SET):
    return f"{FEATURES}/{name}"


def feats_local(name=FEATURE_SET):
    return f"{LOCAL}/feats/{name}"


def results_dir(run):
    return f"{RESULTS}/{run}"


def checkpoint_dir(run):
    return f"{CHECKPOINTS}/{run}"


def make_dirs():
    for p in (CODE, NOTEBOOKS, MODELS, DATASETS, FEATURES, DATA, CHECKPOINTS, RESULTS, LOCAL):
        os.makedirs(p, exist_ok=True)


def model_drive(name): return f"{MODELS}/{name}"
def model_local(name): return f"{LOCAL}/models/{name}"
def dataset_drive(name): return f"{DATASETS}/{name}"
def dataset_local(name): return f"{LOCAL}/datasets/{name}"


# ---- "complete" markers: a folder counts as available only if it holds MARKER ----
MARKER = "_COMPLETE"


def is_complete(d):
    return os.path.isfile(os.path.join(d, MARKER))


def mark_complete(d, info=None):
    """Write the marker LAST, after everything else in the folder is finished."""
    with open(os.path.join(d, MARKER), "w") as f:
        json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "info": info or {}}, f)


def copy_complete(src, dst, overwrite=False):
    """Copy a complete folder src -> dst via dst.partial, so an interrupted copy never looks complete."""
    if not is_complete(src):
        raise FileNotFoundError(f"{src} is missing or incomplete (no {MARKER} marker)")
    if is_complete(dst) and not overwrite:
        return dst
    tmp = dst + ".partial"
    for p in (tmp, dst):
        if os.path.exists(p):
            shutil.rmtree(p)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copytree(src, tmp)
    os.rename(tmp, dst)
    return dst


def copy_feats_to_local(name=FEATURE_SET):
    """Start of a session: Drive -> fast local disk (no-op if the local copy is complete)."""
    if is_complete(feats_local(name)):
        return feats_local(name)
    if not is_complete(feats_drive(name)):
        raise FileNotFoundError(
            f"No complete feature set '{name}' locally or on Drive. Run extract_features.py first.")
    return copy_complete(feats_drive(name), feats_local(name))


def copy_feats_to_drive(name=FEATURE_SET):
    """After extraction: local disk -> Drive (replaces any older Drive copy)."""
    return copy_complete(feats_local(name), feats_drive(name), overwrite=True)
