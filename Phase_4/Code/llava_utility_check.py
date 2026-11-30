"""
Phase 4: does the privacy transform break the VLM's answers? Inference-only LLaVA-1.5-7B on VQAv2.

How it works. LLaVA-1.5 sends the CLIP ViT-L/14-336 tokens (second-to-last layer, CLS dropped: 576 x 1024) through
a small projector into the language model. Those are exactly the cached tokens the whole project studies. A forward
pre-hook on the projector applies the privacy transform T to them, so the model sees T(V) instead of V. Nothing is
trained. For each transform we measure VQAv2 accuracy on two groups of validation questions:
  general     questions with no wording about people's gender or age        (utility we must keep)
  attribute   questions that ask about man/woman/boy/girl/old/young/...      (answers SHOULD get worse if the
                                                                              transform really hides the attribute)
Reading: a useful privacy transform keeps `general` near raw and drops `attribute`. If both drop together, the
transform simply breaks the model.

Settings (--settings): raw | leace | noise<k> (sigma = k x the measured feature std) | adapter
  leace and the adapter are fitted on FairFace faces and applied to COCO scenes: state this limitation.
Accuracy is the simplified VQA metric min(#annotators giving the answer / 3, 1) after light normalisation.

Setup (Colab, GPU): !pip install -q bitsandbytes accelerate datasets
Usage:
    python llava_utility_check.py --n_general 20 --n_attr 20 --settings raw leace        # smoke test
    python llava_utility_check.py                                                         # full: 300 + 200 questions, 5 settings
    python llava_utility_check.py --adapter_run phase3 --adapter pcgrad_p --load_4bit     # on a T4 (16 GB)
Resume-safe: predictions are saved after every setting to <Drive>/results/llava_utility/.
"""
import argparse
import json
import os
import re
import sys
import time

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
while CODE_ROOT != os.path.dirname(CODE_ROOT) and not os.path.isfile(os.path.join(CODE_ROOT, "config.py")):
    CODE_ROOT = os.path.dirname(CODE_ROOT)
for p in (CODE_ROOT, os.path.join(CODE_ROOT, "Phase_1"), os.path.join(CODE_ROOT, "Phase_2"),
          os.path.dirname(os.path.abspath(__file__))):
    sys.path.insert(0, p)

import numpy as np
import torch

import config as C

ATTR_WORDS = re.compile(r"\b(man|men|woman|women|boy|boys|girl|girls|male|female|gender|old|young|elderly|child|"
                        r"children|kid|kids|lady|ladies|gentleman|age|baby)\b")
NUMS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
        "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
PROMPT_SUFFIX = "\nAnswer the question using a single word or phrase."


# ------------------------------ questions & scoring ------------------------------
def is_attr_question(q):
    return bool(ATTR_WORDS.search(q.lower()))


def normalise(a):
    a = a.lower().strip().rstrip(".")
    a = re.sub(r"[^\w\s]", "", a)
    words = [NUMS.get(w, w) for w in a.split() if w not in ("a", "an", "the")]
    return " ".join(words)


def vqa_score(pred, answers):
    p = normalise(pred)
    return min(sum(normalise(a) == p for a in answers) / 3.0, 1.0)


def select_questions(n_general, n_attr, scan, seed):
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/VQAv2", split="validation", streaming=True).shuffle(seed=seed, buffer_size=2000)
    gen, att = [], []
    for i, row in enumerate(ds):
        if i >= scan or (len(gen) >= n_general and len(att) >= n_attr):
            break
        group = "attribute" if is_attr_question(row["question"]) else "general"
        bucket, cap = (att, n_attr) if group == "attribute" else (gen, n_general)
        if len(bucket) < cap:
            bucket.append({"qid": str(row["question_id"]), "question": row["question"], "group": group,
                           "answers": [a["answer"] for a in row["answers"]], "image": row["image"].convert("RGB")})
    print(f"selected {len(gen)} general and {len(att)} attribute questions (scanned {i} rows)")
    return gen + att


def summarize(preds_by_setting, questions, n_boot=1000, seed=0):
    """Accuracy per setting and group with bootstrap CIs, plus the paired difference to raw."""
    rng = np.random.default_rng(seed)
    out = {}
    scores = {s: {q["qid"]: vqa_score(preds[q["qid"]], q["answers"]) for q in questions if q["qid"] in preds}
              for s, preds in preds_by_setting.items()}
    for s, sc in scores.items():
        out[s] = {}
        for g in ("general", "attribute"):
            ids = [q["qid"] for q in questions if q["group"] == g and q["qid"] in sc]
            if not ids:
                continue
            v = np.array([sc[i] for i in ids])
            boots = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
            row = {"n": len(v), "acc": float(v.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
            if "raw" in scores and s != "raw":
                ids2 = [i for i in ids if i in scores["raw"]]
                d = np.array([sc[i] - scores["raw"][i] for i in ids2])
                bd = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
                row["diff_vs_raw"] = float(d.mean())
                row["diff_ci"] = [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]
            out[s][g] = row
    return out


# ------------------------------------ hook ------------------------------------
def make_hook(state):
    """Forward pre-hook for LLaVA's projector: applies state['tf'] to the (B, 576, 1024) CLIP tokens."""
    def hook(module, args):
        x = args[0]
        if x.dim() != 3 or x.shape[1] != 576 or x.shape[2] != 1024:
            raise RuntimeError(f"unexpected projector input {tuple(x.shape)}; expected (B, 576, 1024)")
        xf = x.float()
        if state.get("record"):  # per-dimension token statistics, for scaling the noise to COCO tokens
            flat = xf.reshape(-1, xf.shape[-1])
            state["n"] = state.get("n", 0) + flat.shape[0]
            state["s1"] = state.get("s1", 0) + flat.sum(0)
            state["s2"] = state.get("s2", 0) + (flat ** 2).sum(0)
        tf = state.get("tf")
        if tf is None:
            return None
        return (tf(xf).to(x.dtype),) + tuple(args[1:])
    return hook


def feature_rms(state):
    mean = state["s1"] / state["n"]
    var = state["s2"] / state["n"] - mean ** 2
    return float(var.mean().sqrt())


# ------------------------------------- main -------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    ap.add_argument("--settings", nargs="+", default=["raw", "leace", "noise16", "noise48", "adapter"])
    ap.add_argument("--n_general", type=int, default=300)
    ap.add_argument("--n_attr", type=int, default=200)
    ap.add_argument("--scan", type=int, default=20000, help="max dataset rows to scan while selecting questions")
    ap.add_argument("--adapter_run", default="phase3")
    ap.add_argument("--adapter", default="pcgrad_p")
    ap.add_argument("--feature_set", default=C.FEATURE_SET)
    ap.add_argument("--stats_images", type=int, default=5850)
    ap.add_argument("--load_4bit", action="store_true", help="use on a 16 GB GPU")
    ap.add_argument("--max_new_tokens", type=int, default=8)
    ap.add_argument("--run_name", default="llava_utility")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if "raw" in args.settings:
        args.settings = ["raw"] + [s for s in args.settings if s != "raw"]  # raw first: calibrates the noise scale

    from transformers import AutoProcessor, LlavaForConditionalGeneration
    t0 = time.time()
    device = "cuda"
    out = C.results_dir(args.run_name)
    os.makedirs(out, exist_ok=True)
    pred_path = os.path.join(out, "predictions.json")
    preds = json.load(open(pred_path)) if os.path.isfile(pred_path) else {}

    questions = select_questions(args.n_general, args.n_attr, args.scan, args.seed)
    json.dump([{k: v for k, v in q.items() if k != "image"} for q in questions], open(os.path.join(out, "questions.json"), "w"))

    # ---- transforms (statistics from the cached FairFace tokens) ----
    from method_sweep import build_leace, leace_fn, noise_fn, token_stats
    need_stats = any(s == "leace" for s in args.settings)
    if need_stats:
        d = C.copy_feats_to_local(args.feature_set)
        mm = np.load(os.path.join(d, "train_feats.npy"), mmap_mode="r")
        lab = np.load(os.path.join(d, "train_labels.npz"))
        sub = np.sort(np.random.default_rng(1).choice(len(mm), min(args.stats_images, len(mm)), replace=False))
        mu, cov, cross = token_stats(mm, [lab["gender"], lab["age"]], sub, device)
        leace = leace_fn(mu, build_leace(cov, cross), device)

    print(f"loading {args.model} ...")
    kw = dict(torch_dtype=torch.float16, low_cpu_mem_usage=True)
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head"])
        kw["device_map"] = {"": 0}
    model = LlavaForConditionalGeneration.from_pretrained(args.model, **kw)
    if not args.load_4bit:
        model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model)
    proj = getattr(model, "multi_modal_projector", None) or model.model.multi_modal_projector
    state = {"tf": None, "record": False}
    proj.register_forward_pre_hook(make_hook(state))

    def transform_for(name):
        if name == "raw":
            return None
        if name == "leace":
            return leace
        if name == "adapter":
            from attack_checkpoint import load_adapter
            ad, _ = load_adapter(args.adapter_run, args.adapter, 1024, device)
            return lambda x, m=ad: m(x)
        if name.startswith("noise"):
            if "rms" not in state:
                raise RuntimeError("run 'raw' first (it measures the token scale for the noise)")
            return noise_fn(float(name[5:]) * state["rms"])
        raise ValueError(f"unknown setting {name}")

    @torch.inference_mode()
    def answer(q):
        conv = [{"role": "user", "content": [{"type": "text", "text": q["question"] + PROMPT_SUFFIX}, {"type": "image"}]}]
        prompt = processor.apply_chat_template(conv, add_generation_prompt=True)
        inp = processor(images=q["image"], text=prompt, return_tensors="pt").to(device, torch.float16)
        gen = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False)
        return processor.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    for name in args.settings:
        done = preds.get(name, {})
        todo = [q for q in questions if q["qid"] not in done]
        if not todo:
            print(f"[{name}] already complete")
            if name == "raw" and "rms" not in state:
                state["rms"] = json.load(open(os.path.join(out, "feature_rms.json")))["rms"]
            continue
        print(f"\n[{name}] answering {len(todo)} questions ...")
        torch.manual_seed(args.seed)
        state["tf"] = transform_for(name)
        state["record"] = name == "raw"
        for i, q in enumerate(todo, 1):
            done[q["qid"]] = answer(q)
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}  (last: {q['question']!r} -> {done[q['qid']]!r})")
        if name == "raw":
            state["rms"] = feature_rms(state)
            json.dump({"rms": state["rms"]}, open(os.path.join(out, "feature_rms.json"), "w"))
            print(f"  measured token std (rms over dims) on these images: {state['rms']:.3f}")
        state["record"] = False
        preds[name] = done
        json.dump(preds, open(pred_path, "w"))

    res = summarize(preds, questions)
    lines = ["| setting | general acc [95% CI] | change vs raw | attribute acc [95% CI] | change vs raw |", "|---|---|---|---|---|"]
    for s, r in res.items():
        cell = lambda g: (f"{r[g]['acc']:.3f} [{r[g]['ci'][0]:.3f}, {r[g]['ci'][1]:.3f}]" if g in r else "-",
                          (f"{r[g]['diff_vs_raw']:+.3f} [{r[g]['diff_ci'][0]:+.3f}, {r[g]['diff_ci'][1]:+.3f}]"
                           if g in r and "diff_vs_raw" in r[g] else "-"))
        lines.append(f"| {s} | {cell('general')[0]} | {cell('general')[1]} | {cell('attribute')[0]} | {cell('attribute')[1]} |")
    table = "\n".join(lines)
    print("\n=========== LLaVA VQAv2 UTILITY (simplified VQA accuracy) ===========\n" + table)
    open(os.path.join(out, "llava_utility.md"), "w").write(table + "\n")
    json.dump({"args": vars(args), "results": res}, open(os.path.join(out, "llava_utility.json"), "w"), indent=2)
    print(f"saved -> {out} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
