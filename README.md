# Privacy in VLM Visual Tokens

Can a small adapter scrub private attributes (gender, age) out of the visual tokens a vision-language model sees, without breaking the model's answers?

That was the question behind this project. We worked with LLaVA-1.5 and its CLIP ViT-L/14-336 encoder, measured how much demographic information leaks from the visual tokens, built a "Privacy Visual Adapter" to remove it, and compared it against a range of other erasure methods.

**Short version of what we found:** the leak is real and very strong, and none of the methods we tried removed it without also wrecking the tokens. We think that is a useful result in itself, and the code is set up so you can reproduce every number below.

---

## What's in here

The work is split into four phases, each with its own folder.

| Phase | What it does |
|---|---|
| 1. Prove the leak | Extract CLIP tokens for FairFace once, train an attention-pooling probe (the "Hacker"), measure AUROC |
| 2. Build the adapter | Subspace eraser + nonlinear bottleneck, naive residual baseline, a strong-attack protocol, and a sweep of training-free methods (INLP, LEACE, noise, pooling, PCA) |
| 3. Cat-and-mouse training | Train the adapter against the Hacker with a privacy loss and a utility loss, combined with a plain sum, PCGrad or preconditioned PCGrad; plus an attacker-free MMD variant |
| 4. Evaluate | t-SNE plots with kNN/silhouette scores, and a real utility check with frozen LLaVA-1.5-7B on VQAv2 |

The adapter itself is

```
V_e = V (I - Ws Wsᵀ)                      # subspace eraser
V'  = V_e + GELU(V_e W_down) W_up         # bottleneck reads the *erased* tokens
```

The bottleneck deliberately takes `V_e` and not `V`. If it read the raw tokens, private information could just flow around the eraser.

## Repository layout

```
code/
  config.py                     # all paths and shared settings live here
  Phase_1/
    extract_features.py         # FairFace -> cached CLIP tokens + labels
    probe.py                    # AttentionPoolProbe (the Hacker), training, AUROC + bootstrap CI
    describe_dataset.py         # dataset tables and figures for the report
  Phase_2/
    adapter.py                  # AdversarialVisualAdapter, NaiveResidualAdapter
    subspace_utils.py           # starting subspace from LDA / probe directions
    test_adapter.py             # unit tests (adapter, subspace, INLP)
    phase2_experiments.py       # privacy-only training: naive vs eraser
    inlp.py                     # INLP + closed-form ridge attacker
    diagnose_linear_leak.py     # does erasing k directions kill the linear leak?
    attack_checkpoint.py        # the strong attack, used for every final number
    method_sweep.py             # LEACE, INLP, noise, pooling, PCA under one attack
    diagnose_leace_nonlinear.py # why LEACE stops linear attackers but not the probe
  Phase_3/code/
    pcgrad.py                   # (preconditioned) PCGrad on flat gradients
    test_pcgrad.py              # unit tests for the gradient surgery
    phase3_train.py             # two-objective training, three gradient combiners
    phase3_mmd.py               # attacker-free MMD privacy loss
  Phase_4/Code/
    tsne_embeddings.py          # t-SNE + kNN accuracy + silhouette
    llava_utility_check.py      # LLaVA-1.5-7B on VQAv2 with the transform hooked in
```

Features, checkpoints and results are written to `features/`, `checkpoints/` and `results/` next to `code/`, so they don't get mixed up with the scripts.

## Setup

Everything was developed and run on Google Colab (T4 for most of it, A100 for some of the longer attack runs). It should run anywhere with a CUDA GPU.

```bash
pip install torch transformers datasets scikit-learn numpy matplotlib tqdm pytest
pip install bitsandbytes accelerate   # only needed for the LLaVA check in 4-bit
```

Before running anything, open `code/config.py` and point `ROOT` at wherever you want data and results to live. On Colab the first cell of each notebook looks like this:

```python
from google.colab import drive; drive.mount("/content/drive")
import sys; sys.path.append("/content/drive/MyDrive/ISI_Intern_2026/code")
import config as C; C.make_dirs()
```

`config.py` also copies cached features from Drive to Colab's local disk at the start of a session. Reading 10 GB straight from Drive is painfully slow, so this matters.

## Data

- **FairFace** (`HuggingFaceM4/FairFace`, 0.25-padding crops) for the private labels. We use the official train and validation splits only.
- **VQAv2 validation** (`lmms-lab/VQAv2`) for the utility check in Phase 4.

Both download automatically through Hugging Face `datasets` the first time you run the scripts, and are cached afterwards.

**Sampling.** From the official train split we draw 6,500 images, balanced across gender × age (1,625 per cell). From the official validation split we draw 2,000, balanced the same way (500 per cell). The training images are split again 90/10 into 5,850 for fitting and 650 for early stopping. The 2,000 validation images are only used to report final scores.

**Labels.** Gender is female 0 / male 1. Age is binarised to under 30 (0) vs 30+ (1). Race keeps its 7 classes and is used as the utility proxy in Phase 3.

**Preprocessing.** Images go through the standard `CLIPImageProcessor` (336 px, CLIP normalisation). We take the second-to-last layer of the vision tower and drop the CLS token, which gives the same 576 × 1024 tokens LLaVA-1.5 passes to its language model. These are stored in fp16, about 1.2 MB per image. We didn't do any extra cleaning beyond FairFace's own curation.

## Running it

Paths below are relative to `code/`. Each main script has a `--smoke` or `--quick` flag, and we'd recommend running that first.

**Phase 1**
```bash
python Phase_1/extract_features.py --workers 4
python Phase_1/probe.py --run_name phase1_full
python Phase_1/describe_dataset.py
```

**Phase 2**
```bash
python Phase_2/test_adapter.py
python Phase_2/phase2_experiments.py --smoke --run_name phase2_smoke
python Phase_2/phase2_experiments.py --init lda --k 2 --subset 2000 --steps 200 \
       --fresh_epochs 8 --lr_eraser 0 --run_name phase2_lda3

python Phase_2/attack_checkpoint.py --raw
python Phase_2/attack_checkpoint.py --run_name phase2_lda3
python Phase_2/attack_checkpoint.py --run_name phase2_lda3 --adapter naive_residual_trained

python Phase_2/method_sweep.py
python Phase_2/diagnose_leace_nonlinear.py
```

**Phase 3**
```bash
python -m pytest Phase_3/code/test_pcgrad.py
python Phase_3/code/phase3_train.py --smoke
python Phase_3/code/phase3_train.py --init lda --k 8 --combine sum pcgrad pcgrad_p --run_name phase3
python Phase_3/code/phase3_mmd.py --run_name phase3_mmd

python Phase_2/attack_checkpoint.py --run_name phase3 --adapter pcgrad_p
```

**Phase 4**
```bash
python Phase_4/Code/tsne_embeddings.py --adapter_run phase3 --adapter pcgrad_p
python Phase_4/Code/llava_utility_check.py --n_general 20 --n_attr 20 --settings raw leace --load_4bit   # smoke
python Phase_4/Code/llava_utility_check.py --load_4bit
```

Drop `--load_4bit` if you have a GPU with 24 GB or more. Results land in `results/<run_name>/` as both `.json` and `.md`, and most scripts write after every step, so a Colab disconnect doesn't cost you the whole run.

## A note on how we measure privacy

Early on, our adapters looked partly private. A fresh Hacker trained for 8 epochs on 1,800 images scored around 0.94 on gender after the adapter, down from 0.99. When we trained the attackers properly (all 5,850 images, up to 25 epochs, two architectures plus a linear attacker, several seeds) that drop disappeared.

So every privacy number in this repo comes from `attack_checkpoint.py`, which reports the **best** validation AUROC over all of those attackers, with a 95% bootstrap interval. It is still only a lower bound on the true leak. We also report token cosine similarity and relative error next to every privacy number, because a low AUROC can just mean the tokens were destroyed.

## Results

Raw CLIP tokens leak a lot: the attention probe gets **0.994** AUROC on gender and **0.938** on age (race: 0.953).

| Method | Gender AUROC | Age AUROC | Token rel. error | LLaVA general acc. | LLaVA attribute acc. |
|---|---|---|---|---|---|
| Raw tokens | 0.994 | 0.938 | 0 | 0.779 | 0.787 |
| Naive residual adapter | 0.992 | 0.927 | – | – | – |
| Privacy adapter, preconditioned PCGrad | 0.993 | 0.928 | 0.55 | 0.784 | 0.730 |
| MMD adapter | 0.992 | 0.935 | 0.30 | 0.792 | 0.785 |
| LEACE | 0.994 | – | ~0.07 | 0.787 | 0.780 |
| Gaussian noise, 48× | 0.82 | 0.75 | very large | 0.002 | 0.000 |

The LLaVA columns use the simplified VQA accuracy on 300 general and 200 attribute questions (questions that mention man, woman, boy, girl, old, young and similar). Cells marked "–" weren't measured in the final runs.

A few things worth pointing out:

- **LEACE only fools linear attackers.** It drives a linear probe to 0.508, but a small MLP on the token mean still gets 0.991. The leak is a nonlinear function of the *average* token, which also explains why pooling all 576 tokens down to one changes nothing (still 0.994).
- **PCGrad didn't change the privacy outcome.** The privacy and utility gradients conflicted in 81–85% of steps, but all three combiners ended at the same attacker score. The preconditioned version did give the lowest distortion (0.55 vs 0.59 and 0.63).
- **MMD did exactly what it was asked and still didn't help.** MMD² between the classes dropped from 0.041 to 0.003 for gender, yet the strong attacker didn't move.
- **Noise works only when it breaks the model.** It is the one method with an attacker-independent guarantee, but by the time the probe drops, LLaVA can't answer anything.
- **One small positive signal.** The PCGrad-trained adapter left general VQA accuracy roughly unchanged and lowered accuracy on attribute questions by 0.057–0.088 across three seeds. The attributes are still readable by a trained attacker, though, so we'd call this "selective", not "private".

The t-SNE plots in `results/tsne/` should be read with care. The silhouette score is near 0 even for raw tokens, so every panel looks mixed. The kNN accuracies next to them are more informative.

## Limitations

- The Phase 3 utility loss is a proxy (keep race predictable, keep tokens close to the originals), not actual question answering. Real utility is only measured afterwards.
- One dataset (FairFace) and one encoder (CLIP ViT-L/14-336). LEACE and the adapters were fitted on face crops and applied to COCO scenes in the LLaVA check.
- Attackers give lower bounds. Most rows use one or two attacker seeds.
- The VQA metric is the simplified version, and the question sample is modest, so differences under a couple of points shouldn't be over-read.

## If you want to take this further

Things we'd try next, roughly in order: train the adapter against an ensemble of restarted or unrolled attackers instead of a single one; apply a distribution-matching loss at the token level rather than on the mean; and use images of people in scenes with utility questions about those people, so the adapter can't learn the shortcut "if it looks like a face, wipe it".

## References

- Liu et al., *Improved Baselines with Visual Instruction Tuning* (LLaVA-1.5), 2023.
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021.
- Kärkkäinen and Joo, *FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age*, WACV 2021.
- Goyal et al., *Making the V in VQA Matter* (VQAv2), CVPR 2017.
- Belrose et al., *LEACE: Perfect Linear Concept Erasure in Closed Form*, NeurIPS 2023.
- Ravfogel et al., *Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection*, ACL 2020.
- Yu et al., *Gradient Surgery for Multi-Task Learning* (PCGrad), NeurIPS 2020.
- Gretton et al., *A Kernel Two-Sample Test* (MMD), JMLR 2012.
- Elazar and Goldberg, *Adversarial Removal of Demographic Attributes from Text Data*, EMNLP 2018.

## Acknowledgements

This work was done as part of a 2026 research internship. FairFace and VQAv2 are used under their respective licences; please check those before reusing the data.
