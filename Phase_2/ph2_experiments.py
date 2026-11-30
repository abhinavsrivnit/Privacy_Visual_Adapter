"""
Phase 2 experiments: why a simple residual adapter is not enough, and what the eraser alone does.

Everything runs on the cached CLIP features (no language model, no VQAv2), so it is cheap.
Because there is no utility loss yet, the adapters are trained with a PRIVACY-ONLY objective plus a
distortion penalty that stops them from simply destroying the tokens:

    adapter step : minimize  sum_attr KL(Hacker prediction || uniform)  +  mu * ||V' - V||^2 / ||V||^2
    Hacker step  : minimize  cross-entropy on the adapted tokens (adapter frozen)

Four settings are then attacked by a FRESH Hacker trained from scratch on the frozen adapter's output:
    raw                      the unmodified tokens (re-measured with the same protocol)
    eraser_init_only         AdversarialVisualAdapter, starting subspace only, no training
    naive_residual_trained   V' = V + Adapter(V), trained as above
    eraser_trained           AdversarialVisualAdapter, trained as above

This is a sanity check of the Phase 2 design, NOT a final result: with no utility loss a low AUROC can
simply mean "the tokens were wrecked". The cosine / relative-error columns show how much changed.
Real results need Phase 3 (utility loss + PCGrad) and the Phase 4 evaluation.

Usage:
    python phase2_experiments.py --smoke                # 2-3 minutes, checks the pipeline
    python phase2_experiments.py                        # full run, k=64
    python phase2_experiments.py --k 8 --run_name phase2_k8
"""
import argparse
import json
import math
import os
import time
from itertools import chain
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import sys
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../code (config.py)
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, "Phase_1"))                   # probe.py


import config as C
from adapter import AdversarialVisualAdapter, NaiveResidualAdapter, build_init
from inlp import cached_meanpool, inlp_subspace
from subspace_utils import build_subspace
from probe import AttentionPoolProbe, auroc, batches, bootstrap_ci, mean_pool, predict, train_probe


def uniform_kl(logits):
    """KL(p || uniform) = log(C) - entropy(p), averaged over the batch. Zero when p is uniform."""
    logp = F.log_softmax(logits, dim=-1)
    return (logp.exp() * logp).sum(-1).mean() + math.log(logits.size(-1))


def set_grad(module, flag):
    for p in module.parameters():
        p.requires_grad_(flag)


def stream(mm, labels, idx, bs, seed):
    assert len(idx) >= bs, f"need at least {bs} training images, got {len(idx)}"
    rng = np.random.default_rng(seed)
    while True:
        order = np.array(idx)
        rng.shuffle(order)
        for s in range(0, len(order) - bs + 1, bs):
            b = np.sort(order[s:s + bs])
            yield (torch.from_numpy(mm[b].astype(np.float32)),
                   {a: torch.from_numpy(y[b]).long() for a, y in labels.items()})


def new_hackers(attrs, n_classes, d, device, lr):
    hackers = {a: AttentionPoolProbe(d, n_classes[a]).to(device) for a in attrs}
    opt = torch.optim.Adam(chain(*[h.parameters() for h in hackers.values()]), lr=lr)
    return hackers, opt


def train_privacy_only(adapter, mm, labels, attrs, n_classes, idx, args, device, tag):
    adapter.to(device).train()
    d = mm.shape[-1]
    hackers, opt_h = new_hackers(attrs, n_classes, d, device, args.lr_hacker)
    eraser_params = [p for n, p in adapter.named_parameters() if n.startswith("eraser.")]
    other_params = [p for n, p in adapter.named_parameters() if not n.startswith("eraser.")]
    groups = [{"params": other_params, "lr": args.lr_adapter}]
    if eraser_params:  # the naive adapter has none
        groups.append({"params": eraser_params, "lr": args.lr_eraser})
    opt_a = torch.optim.Adam(groups)
    data = stream(mm, labels, idx, args.bs, args.seed)
    for step in range(1, args.steps + 1):
        for h in hackers.values():
            h.train()
        for _ in range(args.hacker_steps):  # Hacker learns to read the adapted tokens
            xb, yb = next(data)
            xb = xb.to(device)
            with torch.no_grad():
                va = adapter(xb)
            loss_h = sum(F.cross_entropy(hackers[a](va), yb[a].to(device)) for a in attrs)
            opt_h.zero_grad()
            loss_h.backward()
            opt_h.step()
        xb, _ = next(data)  # adapter tries to make the Hacker uncertain
        xb = xb.to(device)
        for h in hackers.values():
            h.eval()
            set_grad(h, False)
        va = adapter(xb)
        priv = sum(uniform_kl(hackers[a](va)) for a in attrs)
        dist = ((va - xb) ** 2).sum() / (xb ** 2).sum()
        loss = priv + args.mu * dist
        opt_a.zero_grad()
        loss.backward()
        opt_a.step()
        for h in hackers.values():
            set_grad(h, True)
        if args.reset_every and step % args.reset_every == 0 and step < args.steps:
            hackers, opt_h = new_hackers(attrs, n_classes, d, device, args.lr_hacker)
        if step == 1 or step % args.log_every == 0:
            print(f"  [{tag}] step {step:4d} | privacy KL {priv.item():.3f} | distortion {dist.item():.3f}")
    adapter.eval()
    return hackers


@torch.no_grad()
def fidelity(adapter, mm, idx, device, n=500, bs=32):
    """How much the adapter changes the tokens: mean token cosine and mean relative L2 error."""
    if adapter is None:
        return {"cosine": 1.0, "rel_error": 0.0}
    cos, err = [], []
    for xb, _ in batches(mm, np.zeros(len(mm), dtype=np.int64), np.array(idx)[:n], bs, False, None):
        xb = xb.to(device)
        va = adapter(xb)
        cos.append(F.cosine_similarity(va, xb, dim=-1).mean().item())
        err.append(((va - xb).flatten(1).norm(dim=1) / xb.flatten(1).norm(dim=1)).mean().item())
    return {"cosine": float(np.mean(cos)), "rel_error": float(np.mean(err))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature_set", default=C.FEATURE_SET)
    ap.add_argument("--probe_run", default="phase1_full", help="results folder holding probe_<attr>.pt")
    ap.add_argument("--run_name", default="phase2_sanity")
    ap.add_argument("--attrs", nargs="+", default=["gender", "age"])
    ap.add_argument("--k", type=int, default=64, help="rank of the erased subspace")
    ap.add_argument("--init", default="mixed", choices=["inlp", "mixed", "lda", "probe", "random"])
    ap.add_argument("--hidden_ratio", type=int, default=8, help="bottleneck width = d / ratio")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--hacker_steps", type=int, default=3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr_adapter", type=float, default=1e-3)
    ap.add_argument("--lr_eraser", type=float, default=1e-4, help="learning rate for the subspace Ws (0 = frozen)")
    ap.add_argument("--inlp_ridge", type=float, default=1e-2)
    ap.add_argument("--inlp_stop", type=float, default=0.55, help="INLP: stop an attribute below this dev AUROC")
    ap.add_argument("--lr_hacker", type=float, default=3e-4)
    ap.add_argument("--mu", type=float, default=1.0, help="weight of the distortion penalty")
    ap.add_argument("--reset_every", type=int, default=0, help="re-create the Hackers every N steps (0 = never)")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--fresh_epochs", type=int, default=15)
    ap.add_argument("--fresh_patience", type=int, default=3)
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--subset", type=int, default=0, help="use only the first N train images (0 = all)")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args(argv)
    if args.smoke:
        args.subset, args.steps, args.fresh_epochs, args.n_boot, args.log_every = 600, 40, 2, 50, 20

    t0 = time.time()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat_dir = C.copy_feats_to_local(args.feature_set)
    probe_dir = C.results_dir(args.probe_run)
    out_dir, ckpt_dir = C.results_dir(args.run_name), C.checkpoint_dir(args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    mm_tr = np.load(os.path.join(feat_dir, "train_feats.npy"), mmap_mode="r")
    mm_va = np.load(os.path.join(feat_dir, "val_feats.npy"), mmap_mode="r")
    lab_tr = {a: np.load(os.path.join(feat_dir, "train_labels.npz"))[a] for a in args.attrs}
    lab_va = {a: np.load(os.path.join(feat_dir, "val_labels.npz"))[a] for a in args.attrs}
    n_classes = {a: int(max(lab_tr[a].max(), lab_va[a].max()) + 1) for a in args.attrs}
    d = mm_tr.shape[-1]

    perm = np.random.default_rng(args.seed).permutation(len(mm_tr))
    if args.subset:
        perm = perm[:args.subset]
    n_dev = int(len(perm) * 0.1)
    dev_idx, tr_idx = perm[:n_dev], perm[n_dev:]
    val_idx = np.arange(min(len(mm_va), args.subset) if args.subset else len(mm_va))
    print(f"device {device} | train {len(tr_idx)} dev {len(dev_idx)} val {len(val_idx)} | attrs {args.attrs}")

    # ---- starting subspace ----
    probe_paths = {a: os.path.join(probe_dir, f"probe_{a}.pt") for a in args.attrs}
    if args.init == "inlp":
        pooled_all = cached_meanpool(mm_tr, os.path.join(feat_dir, "train_meanpool.npy"))
        Q, hist = inlp_subspace(pooled_all[tr_idx], {a: lab_tr[a][tr_idx] for a in args.attrs},
                                pooled_all[dev_idx], {a: lab_tr[a][dev_idx] for a in args.attrs},
                                k_max=args.k, ridge=args.inlp_ridge, stop_auroc=args.inlp_stop)
        ws0, n_data = build_subspace([Q], args.k, d, seed=args.seed) if Q.shape[1] else build_subspace([], args.k, d, seed=args.seed)
        print(f"INLP found {Q.shape[1]} directions; last dev AUROCs: "
              + ", ".join(f"{h['attribute']}={h['dev_auroc']:.3f}" for h in hist[-len(args.attrs):]))
    else:
        n_stats = min(2000, len(mm_tr))
        pooled = mean_pool(mm_tr[:n_stats])
        if args.init in ("probe", "mixed"):
            missing = [p for p in probe_paths.values() if not os.path.isfile(p)]
            if missing:
                raise FileNotFoundError(f"missing trained probes {missing}: run probe.py (Phase 1) first")
        ws0, n_data = build_init(pooled, {a: lab_tr[a][:n_stats] for a in args.attrs}, probe_paths,
                                 args.k, method=args.init, seed=args.seed)
    print(f"initial subspace: k={args.k}, {n_data} directions from data ({args.init}), rest random")

    hidden = d // args.hidden_ratio
    eraser_init = AdversarialVisualAdapter(d, args.k, hidden, init=ws0).to(device).eval()
    naive = NaiveResidualAdapter(d, hidden)
    eraser = AdversarialVisualAdapter(d, args.k, hidden, init=ws0)

    train_hackers = {}
    for name, ad in (("naive_residual_trained", naive), ("eraser_trained", eraser)):
        print(f"\ntraining {name} (privacy-only) ...")
        train_hackers[name] = train_privacy_only(ad, mm_tr, lab_tr, args.attrs, n_classes, tr_idx, args, device, name)
        torch.save(ad.state_dict(), os.path.join(ckpt_dir, f"{name}.pt"))
    torch.save(eraser_init.state_dict(), os.path.join(ckpt_dir, "eraser_init_only.pt"))

    # ---- attack every setting with a FRESH Hacker ----
    fresh = SimpleNamespace(lr=3e-4, wd=1e-2, epochs=args.fresh_epochs, patience=args.fresh_patience,
                            bs=128, seed=args.seed)
    settings = [("raw", None), ("eraser_init_only", eraser_init),
                ("naive_residual_trained", naive.to(device).eval()), ("eraser_trained", eraser.to(device).eval())]
    rows = []
    for name, ad in settings:
        transform = (lambda x, m=ad: m(x)) if ad is not None else None
        fid = fidelity(ad, mm_va, val_idx, device)
        for a in args.attrs:
            print(f"\nfresh Hacker on '{name}' / {a} ...")
            model = train_probe(mm_tr, lab_tr[a], tr_idx, dev_idx, n_classes[a], fresh, device, transform)
            p = predict(model, mm_va, lab_va[a], val_idx, 128, device, transform)
            y = lab_va[a][val_idx]
            auc, (lo, hi) = auroc(y, p), bootstrap_ci(y, p, args.n_boot)
            row = {"setting": name, "attribute": a, "fresh_auroc": auc, "ci_lo": lo, "ci_hi": hi, **fid}
            if name in train_hackers:  # the Hacker the adapter was trained against
                h = train_hackers[name][a]
                row["training_hacker_auroc"] = auroc(y, predict(h, mm_va, lab_va[a], val_idx, 128, device, transform))
            rows.append(row)
            print(f"  fresh-Hacker AUROC {auc:.3f} [{lo:.3f}, {hi:.3f}]")

    # ---- report ----
    lines = ["| setting | attribute | fresh-Hacker AUROC [95% CI] | training-Hacker AUROC | token cosine | rel. error |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        th = f"{r['training_hacker_auroc']:.3f}" if "training_hacker_auroc" in r else "-"
        lines.append(f"| {r['setting']} | {r['attribute']} | {r['fresh_auroc']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
                     f"| {th} | {r['cosine']:.3f} | {r['rel_error']:.3f} |")
    table = "\n".join(lines)
    print("\n================ PHASE 2 SANITY TABLE (val set) ================\n" + table)
    with open(os.path.join(out_dir, "phase2_results.md"), "w") as f:
        f.write(table + "\n")
    with open(os.path.join(out_dir, "phase2_results.json"), "w") as f:
        json.dump({"args": vars(args), "initial_subspace_data_dirs": n_data, "rows": rows}, f, indent=2)
    print(f"\nsaved -> {out_dir}  (checkpoints -> {ckpt_dir}) | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
