"""
Phase 3: cat-and-mouse training of the Privacy Visual Adapter with TWO objectives and a gradient combiner.

  privacy objective  L_p = sum_attr KL(Hacker(V') || uniform)        (adapter tries to make the Hackers unsure)
  utility objective  L_u = CE(utility head(V'))  [+ mu * relative distortion]

The Hackers (gender, age) and the utility head (race) are trained on the adapted tokens between adapter steps.
The adapter then steps along a combination of g_p = grad L_p and g_u = grad L_u:

  sum        g = lam * g_p + g_u                       (the usual weighted sum)
  pcgrad     g = PCGrad(g_u, lam * g_p)                (remove the conflicting components)
  pcgrad_p   same, but conflicts judged in Adam's metric P = diag(1/(sqrt(v)+eps))  (preconditioned PCGrad)

UTILITY PROXY. There is no language model in this loop: utility = keep race predictable (race is a stand-in for
"everything else the VLM needs") and keep the tokens close to the originals. Real VQA utility is measured
separately (inference-only LLaVA check). State this clearly in the report.

Usage (from Colab):
    python phase3_train.py --smoke
    python phase3_train.py --init lda --k 8 --combine sum pcgrad pcgrad_p --run_name phase3_k8
Then attack every trained adapter with the strong attack (names = the combine modes):
    python attack_checkpoint.py --run_name phase3_k8 --adapter pcgrad --seeds 0 --no_large
"""
import argparse
import json
import math
import os
import sys
import time
from itertools import chain
from types import SimpleNamespace

_d = os.path.dirname(os.path.abspath(__file__))
while _d != os.path.dirname(_d) and not os.path.isfile(os.path.join(_d, "config.py")):
    _d = os.path.dirname(_d)
CODE_ROOT = _d  # the folder holding config.py
for _p in (CODE_ROOT, os.path.join(CODE_ROOT, "Phase_1"), os.path.join(CODE_ROOT, "Phase_2"),
           os.path.dirname(os.path.abspath(__file__))):
    sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F

import config as C
from adapter import AdversarialVisualAdapter, NaiveResidualAdapter, build_init
from inlp import cached_meanpool, inlp_subspace
from pcgrad import ConflictLog, adam_precond, assign_flat_grad, flat_grad, pcgrad_combine
#from phase2_experiments import fidelity, new_hackers, set_grad, stream, uniform_kl
from ph2_experiments import fidelity, new_hackers, set_grad, stream, uniform_kl
from probe import AttentionPoolProbe, auroc, bootstrap_ci, mean_pool, predict, train_probe
from subspace_utils import build_subspace


def train_phase3(adapter, mm, labels, privacy_attrs, util_attr, n_classes, idx, args, device, combine, tag):
    adapter.to(device).train()
    d = mm.shape[-1]
    hackers, opt_h = new_hackers(privacy_attrs, n_classes, d, device, args.lr_hacker)
    util_head = AttentionPoolProbe(d, n_classes[util_attr]).to(device)
    opt_u = torch.optim.Adam(util_head.parameters(), lr=args.lr_hacker)
    eraser_p = [p for n, p in adapter.named_parameters() if n.startswith("eraser.")]
    other_p = [p for n, p in adapter.named_parameters() if not n.startswith("eraser.")]
    groups = [{"params": other_p, "lr": args.lr_adapter}]
    if eraser_p and args.lr_eraser > 0:
        groups.append({"params": eraser_p, "lr": args.lr_eraser})
    else:
        for p in eraser_p:
            p.requires_grad_(False)
    opt_a = torch.optim.Adam(groups)
    params = list(chain(*[g["params"] for g in groups]))
    all_labels = {**labels}
    data = stream(mm, all_labels, idx, args.bs, args.seed)
    log = ConflictLog()
    for step in range(1, args.steps + 1):
        for h in hackers.values():
            h.train()
        util_head.train()
        for _ in range(args.hacker_steps):  # Hackers and utility head read the adapted tokens
            xb, yb = next(data)
            xb = xb.to(device)
            with torch.no_grad():
                va = adapter(xb)
            loss_h = sum(F.cross_entropy(hackers[a](va), yb[a].to(device)) for a in privacy_attrs)
            opt_h.zero_grad(); loss_h.backward(); opt_h.step()
            loss_c = F.cross_entropy(util_head(va), yb[util_attr].to(device))
            opt_u.zero_grad(); loss_c.backward(); opt_u.step()
        xb, yb = next(data)
        xb = xb.to(device)
        for m in (*hackers.values(), util_head):
            m.eval(); set_grad(m, False)
        va = adapter(xb)
        priv = sum(uniform_kl(hackers[a](va)) for a in privacy_attrs)
        dist = ((va - xb) ** 2).sum() / (xb ** 2).sum()
        util = F.cross_entropy(util_head(va), yb[util_attr].to(device))
        loss_u = (util if args.utility in ("race", "both") else 0.0 * util) + \
                 (args.mu * dist if args.utility in ("fidelity", "both") else 0.0 * dist)
        loss_p = args.lam * priv
        g_p, g_u = flat_grad(loss_p, params), flat_grad(loss_u, params)
        if combine == "sum":
            g, info = g_p + g_u, {"conflict": bool(g_p @ g_u < 0),
                                  "cos": float((g_p @ g_u) / (g_p.norm() * g_u.norm()).clamp_min(1e-30))}
        elif combine == "pcgrad":
            g, info = pcgrad_combine(g_u, g_p)
        else:  # pcgrad_p
            g, info = pcgrad_combine(g_u, g_p, precond=adam_precond(opt_a, params))
        log.add(info)
        assign_flat_grad(params, g)
        opt_a.step()
        for m in (*hackers.values(), util_head):
            set_grad(m, True)
        if args.reset_every and step % args.reset_every == 0 and step < args.steps:
            hackers, opt_h = new_hackers(privacy_attrs, n_classes, d, device, args.lr_hacker)
        if step == 1 or step % args.log_every == 0:
            print(f"  [{tag}] step {step:4d} | privacy KL {priv.item():.3f} | utility CE {util.item():.3f} | "
                  f"distortion {dist.item():.3f} | conflict rate so far {log.summary()['conflict_rate']:.2f}")
    adapter.eval()
    return log.summary()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature_set", default=C.FEATURE_SET)
    ap.add_argument("--run_name", default="phase3")
    ap.add_argument("--attrs", nargs="+", default=["gender", "age"], help="privacy attributes")
    ap.add_argument("--util_attr", default="race", help="utility proxy attribute to keep")
    ap.add_argument("--utility", default="both", choices=["race", "fidelity", "both"])
    ap.add_argument("--combine", nargs="+", default=["sum", "pcgrad", "pcgrad_p"],
                    choices=["sum", "pcgrad", "pcgrad_p"])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--init", default="lda", choices=["lda", "inlp", "random"])
    ap.add_argument("--hidden_ratio", type=int, default=8)
    ap.add_argument("--project_output", action="store_true", help="erase again after the bottleneck")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--hacker_steps", type=int, default=5)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr_adapter", type=float, default=1e-3)
    ap.add_argument("--lr_eraser", type=float, default=0.0, help="0 freezes the subspace")
    ap.add_argument("--lr_hacker", type=float, default=3e-4)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the privacy objective")
    ap.add_argument("--mu", type=float, default=1.0, help="weight of the distortion penalty")
    ap.add_argument("--reset_every", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--fresh_epochs", type=int, default=8, help="quick fresh attacker; use attack_checkpoint.py for the strong one")
    ap.add_argument("--n_boot", type=int, default=200)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args(argv)
    if args.smoke:
        args.subset, args.steps, args.fresh_epochs, args.n_boot, args.log_every = 600, 30, 2, 30, 10

    t0 = time.time()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat_dir = C.copy_feats_to_local(args.feature_set)
    out_dir, ckpt_dir = C.results_dir(args.run_name), C.checkpoint_dir(args.run_name)
    os.makedirs(out_dir, exist_ok=True); os.makedirs(ckpt_dir, exist_ok=True)

    mm_tr = np.load(os.path.join(feat_dir, "train_feats.npy"), mmap_mode="r")
    mm_va = np.load(os.path.join(feat_dir, "val_feats.npy"), mmap_mode="r")
    ltr, lva = np.load(os.path.join(feat_dir, "train_labels.npz")), np.load(os.path.join(feat_dir, "val_labels.npz"))
    names = list(dict.fromkeys([*args.attrs, args.util_attr]))
    lab_tr, lab_va = {a: ltr[a] for a in names}, {a: lva[a] for a in names}
    n_classes = {a: int(max(lab_tr[a].max(), lab_va[a].max()) + 1) for a in names}
    d = mm_tr.shape[-1]
    perm = np.random.default_rng(args.seed).permutation(len(mm_tr))
    if args.subset:
        perm = perm[:args.subset]
    n_dev = int(len(perm) * 0.1)
    dev_idx, tr_idx = perm[:n_dev], perm[n_dev:]
    val_idx = np.arange(min(len(mm_va), args.subset) if args.subset else len(mm_va))
    print(f"device {device} | train {len(tr_idx)} dev {len(dev_idx)} val {len(val_idx)} | privacy {args.attrs} | utility {args.util_attr}")

    if args.init == "inlp":
        pooled_all = cached_meanpool(mm_tr, os.path.join(feat_dir, "train_meanpool.npy"))
        Q, _ = inlp_subspace(pooled_all[tr_idx], {a: lab_tr[a][tr_idx] for a in args.attrs}, pooled_all[dev_idx],
                             {a: lab_tr[a][dev_idx] for a in args.attrs}, k_max=args.k)
        ws0, n_data = build_subspace([Q] if Q.shape[1] else [], args.k, d, seed=args.seed)
    else:
        n_stats = min(2000, len(mm_tr))
        pooled = mean_pool(mm_tr[:n_stats])
        ws0, n_data = build_init(pooled, {a: lab_tr[a][:n_stats] for a in args.attrs}, {}, args.k,
                                 method="lda" if args.init == "lda" else "random", seed=args.seed)
    print(f"initial subspace: k={args.k}, {n_data} data directions ({args.init})")
    hidden = d // args.hidden_ratio

    fresh = SimpleNamespace(lr=3e-4, wd=1e-2, epochs=args.fresh_epochs, patience=3, bs=128, seed=args.seed)

    def evaluate(name, ad, extra=None):
        tf = (lambda x, m=ad: m(x)) if ad is not None else None
        fid = fidelity(ad, mm_va, val_idx, device)
        out = {"setting": name, **fid, **(extra or {})}
        for a in [*args.attrs, args.util_attr]:
            model = train_probe(mm_tr, lab_tr[a], tr_idx, dev_idx, n_classes[a], fresh, device, tf)
            p = predict(model, mm_va, lab_va[a], val_idx, 128, device, tf)
            y = lab_va[a][val_idx]
            out[a] = auroc(y, p)
            print(f"  {name}: fresh attacker on {a}: AUROC {out[a]:.3f}")
        return out

    rows = [evaluate("raw", None)]
    for mode in args.combine:
        print(f"\n=== training with '{mode}' ===")
        torch.manual_seed(args.seed)
        ad = AdversarialVisualAdapter(d, args.k, hidden, init=ws0, project_output=args.project_output)
        summ = train_phase3(ad, mm_tr, lab_tr, args.attrs, args.util_attr, n_classes, tr_idx, args, device, mode, mode)
        torch.save(ad.state_dict(), os.path.join(ckpt_dir, f"{mode}.pt"))
        rows.append(evaluate(mode, ad.to(device).eval(), {"conflict_rate": summ["conflict_rate"], "mean_cos": summ["mean_cos"]}))

    cols = [*args.attrs, args.util_attr]
    head = ["setting"] + [f"{a} AUROC" + (" (utility)" if a == args.util_attr else "") for a in cols] + \
           ["cosine", "rel. error", "conflict rate"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cr = f"{r['conflict_rate']:.2f}" if "conflict_rate" in r else "-"
        lines.append("| " + " | ".join([r["setting"]] + [f"{r[a]:.3f}" for a in cols] +
                                      [f"{r['cosine']:.3f}", f"{r['rel_error']:.3f}", cr]) + " |")
    table = "\n".join(lines)
    print("\n=========== PHASE 3 (quick fresh attacker; val) ===========\n" + table)
    open(os.path.join(out_dir, "phase3_results.md"), "w").write(table + "\n")
    # phase2_results.json: lets attack_checkpoint.py rebuild the adapter architecture from this run
    json.dump({"args": {**vars(args), "init": args.init}, "rows": rows}, open(os.path.join(out_dir, "phase3_results.json"), "w"), indent=2)
    json.dump({"args": {**vars(args), "init": args.init}, "rows": rows}, open(os.path.join(out_dir, "phase2_results.json"), "w"), indent=2)
    print(f"saved -> {out_dir} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
