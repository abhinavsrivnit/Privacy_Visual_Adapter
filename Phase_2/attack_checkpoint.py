"""
Strong fresh-attacker test of a SAVED adapter (the Phase 4A "ultimate privacy test" tool).

Loads an adapter checkpoint written by phase2_experiments.py, freezes it, and trains NEW attackers from
scratch on its output. Nothing is retrained, so it is cheap. Attackers (per attribute, per seed):
    base    the Phase 1 attention probe (same architecture the adapter was trained against)
    large   a bigger attention probe (width 512, 8 queries, 1024 hidden units)
    linear  closed-form ridge classifier on token-averaged adapted tokens
The reported leak is the BEST validation AUROC over all attackers and seeds, because a privacy claim is only
as strong as the strongest attacker you tried. Even that is a lower bound on the true leak.

Where things come from (all read automatically):
    checkpoint   <Drive>/checkpoints/<run_name>/<adapter>.pt
    k, hidden    <Drive>/results/<run_name>/phase2_results.json  (args saved by phase2_experiments.py)
    features     the cached feature set (copied from Drive to local disk if needed)
Attackers train on the whole cached training subset (minus a 10% dev slice used for early stopping) and are
scored on the whole validation subset. This is a larger training set than the 1,800 images used in Phase 2.

Usage:
    python attack_checkpoint.py --run_name phase2_lda4_Ext1 --quick              # fast look
    python attack_checkpoint.py --run_name phase2_lda4_Ext1                      # default strength
    python attack_checkpoint.py --run_name phase2_lda3_Ext1 --adapter naive_residual_trained
    python attack_checkpoint.py --raw                                            # reference: raw tokens
"""
import argparse
import json
import os
import sys
import time

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../code (holds config.py)
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, "Phase_1"))  # probe.py

import numpy as np
import torch
import torch.nn as nn

import config as C
from adapter import AdversarialVisualAdapter, NaiveResidualAdapter
from inlp import auroc_scores, ridge_fit
from probe import AttentionPoolProbe, auroc, batches, bootstrap_ci, predict


def load_adapter(run_name, name, d, device):
    """Rebuild the adapter architecture from the run's saved args and load its weights."""
    res_path = os.path.join(C.results_dir(run_name), "phase2_results.json")
    ckpt = os.path.join(C.checkpoint_dir(run_name), f"{name}.pt")
    for p in (res_path, ckpt):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{p} not found (check --run_name / --adapter)")
    a = json.load(open(res_path))["args"]
    hidden = d // a["hidden_ratio"]
    if name.startswith("naive"):
        model = NaiveResidualAdapter(d, hidden)
    else:
        model = AdversarialVisualAdapter(d, a["k"], hidden, project_output=a.get("project_output", False))
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    print(f"loaded {name} from run '{run_name}' (k={a['k']}, hidden={hidden}, seed={a['seed']}, init={a['init']})")
    return model.to(device).eval(), a


@torch.no_grad()
def meanpool_adapted(adapter, mm, device, bs=64):
    out = []
    for s in range(0, len(mm), bs):
        x = torch.from_numpy(mm[s:s + bs].astype(np.float32)).to(device)
        if adapter is not None:
            x = adapter(x)
        out.append(x.mean(dim=1).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def train_attacker(make_model, mm, y, tr_idx, dev_idx, n_classes, args, device, transform, seed):
    """Train one attention-style attacker with early stopping on dev AUROC; return the best model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    lossf = nn.CrossEntropyLoss()
    dev_sorted = np.sort(dev_idx)
    best, best_state, bad = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        for xb, yb in batches(mm, y, tr_idx, args.bs, True, rng):
            xb = xb.to(device)
            if transform is not None:
                with torch.no_grad():
                    xb = transform(xb)
            opt.zero_grad()
            lossf(model(xb), yb.to(device)).backward()
            opt.step()
        dev_auc = auroc(y[dev_sorted], predict(model, mm, y, dev_sorted, args.bs, device, transform))
        if dev_auc > best + 1e-4:
            best, bad = dev_auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return model, best, epoch + 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default=None, help="phase2 run holding the checkpoint (not needed with --raw)")
    ap.add_argument("--adapter", default="eraser_trained",
                    help="checkpoint name: eraser_trained, eraser_init_only, naive_residual_trained, or a Phase 3 mode (sum, pcgrad, pcgrad_p)")
    ap.add_argument("--raw", action="store_true", help="attack the unmodified tokens (reference row)")
    ap.add_argument("--feature_set", default=C.FEATURE_SET)
    ap.add_argument("--attrs", nargs="+", default=["gender", "age"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--no_large", action="store_true", help="skip the large attention probe")
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--quick", action="store_true", help="one seed, 10 epochs, no large probe (fast look)")
    ap.add_argument("--out_name", default=None, help="results folder name (default: attack_<run>_<adapter>)")
    args = ap.parse_args(argv)
    if not args.raw and not args.run_name:
        ap.error("pass --run_name (or --raw)")
    if args.quick:
        args.seeds, args.epochs, args.patience, args.no_large, args.n_boot = [0], 10, 3, True, 200

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat_dir = C.copy_feats_to_local(args.feature_set)
    mm_tr = np.load(os.path.join(feat_dir, "train_feats.npy"), mmap_mode="r")
    mm_va = np.load(os.path.join(feat_dir, "val_feats.npy"), mmap_mode="r")
    lab_tr = np.load(os.path.join(feat_dir, "train_labels.npz"))
    lab_va = np.load(os.path.join(feat_dir, "val_labels.npz"))
    d = mm_tr.shape[-1]

    if args.raw:
        adapter, tag, a_args = None, "raw", {}
    else:
        adapter, a_args = load_adapter(args.run_name, args.adapter, d, device)
        tag = f"{args.run_name}/{args.adapter}"
    transform = (lambda x, m=adapter: m(x)) if adapter is not None else None
    out_dir = C.results_dir(args.out_name or ("attack_raw" if args.raw else f"attack_{args.run_name}_{args.adapter}"))
    os.makedirs(out_dir, exist_ok=True)

    perm = np.random.default_rng(0).permutation(len(mm_tr))
    n_dev = int(0.1 * len(perm))
    dev_idx, tr_idx = perm[:n_dev], perm[n_dev:]
    val_idx = np.arange(len(mm_va))
    print(f"device {device} | attacker train {len(tr_idx)} dev {len(dev_idx)} val {len(val_idx)} | target: {tag}")

    # fidelity of the adapter on validation tokens
    fid = {"cosine": 1.0, "rel_error": 0.0}
    if adapter is not None:
        cos, err = [], []
        with torch.no_grad():
            for s in range(0, min(500, len(mm_va)), 32):
                x = torch.from_numpy(mm_va[s:s + 32].astype(np.float32)).to(device)
                v = adapter(x)
                cos.append(torch.nn.functional.cosine_similarity(v, x, dim=-1).mean().item())
                err.append(((v - x).flatten(1).norm(dim=1) / x.flatten(1).norm(dim=1)).mean().item())
        fid = {"cosine": float(np.mean(cos)), "rel_error": float(np.mean(err))}

    # mean-pooled adapted tokens for the linear attacker
    P_tr = meanpool_adapted(adapter, mm_tr, device)
    P_va = meanpool_adapted(adapter, mm_va, device)

    rows = []
    for attr in args.attrs:
        y_tr, y_va = lab_tr[attr], lab_va[attr]
        ncls = int(max(y_tr.max(), y_va.max()) + 1)
        print(f"\n=== {attr} ===")
        results = []  # (attacker name, seed, val AUROC, CI)

        # linear attacker (deterministic)
        mu = P_tr[tr_idx].mean(0)
        Wl = ridge_fit(P_tr[tr_idx] - mu, y_tr[tr_idx], ncls)
        S = (P_va - mu) @ Wl
        p = np.exp(S - S.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        results.append(("linear", "-", auroc_scores(y_va, S), bootstrap_ci(y_va, p, args.n_boot)))
        print(f"  linear   AUROC {results[-1][2]:.3f}")

        makers = {"base": lambda: AttentionPoolProbe(d, ncls)}
        if not args.no_large:
            makers["large"] = lambda: AttentionPoolProbe(d, ncls, d_model=512, n_queries=8, n_heads=8, hidden=1024)
        for name, make in makers.items():
            for seed in args.seeds:
                model, dev_auc, ep = train_attacker(make, mm_tr, y_tr, tr_idx, dev_idx, ncls, args, device, transform, seed)
                p = predict(model, mm_va, y_va, val_idx, args.bs, device, transform)
                auc, ci = auroc(y_va, p), bootstrap_ci(y_va, p, args.n_boot)
                results.append((name, seed, auc, ci))
                print(f"  {name:6s} seed {seed} | {ep:2d} epochs | dev {dev_auc:.3f} | val AUROC {auc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
        best = max(results, key=lambda r: r[2])
        rows.append({"attribute": attr, "best_auroc": best[2], "best_ci": list(best[3]), "best_attacker": f"{best[0]} (seed {best[1]})",
                     "all": [{"attacker": r[0], "seed": r[1], "auroc": r[2], "ci": list(r[3])} for r in results], **fid})

    lines = ["| attribute | best attacker AUROC [95% CI] | best attacker | token cosine | rel. error |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['attribute']} | {r['best_auroc']:.3f} [{r['best_ci'][0]:.3f}, {r['best_ci'][1]:.3f}] | "
                     f"{r['best_attacker']} | {r['cosine']:.3f} | {r['rel_error']:.3f} |")
    table = "\n".join(lines)
    print(f"\n============ STRONG-ATTACK RESULT: {tag} (val set) ============\n{table}")
    with open(os.path.join(out_dir, "attack_result.md"), "w") as f:
        f.write(f"target: {tag}\n\n{table}\n")
    with open(os.path.join(out_dir, "attack_result.json"), "w") as f:
        json.dump({"target": tag, "adapter_args": a_args, "args": vars(args), "rows": rows}, f, indent=2)
    print(f"saved -> {out_dir} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
