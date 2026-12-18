# Bigram-indexed per-layer embeddings in MiniPLE (Track A)

Team: M1 (coordinator), M2 (Lorenzo Saracini), M3, M4. Report draft v0.9.5, 2026-12-10.

## Question and claim

**Track:** A, lower loss at the same token budget.

**Starting condition:** random initialization, no pretrained weights and no imported n-gram tables, inherited training tokens 0. Every run trains for exactly **2,999,910,400 predicted tokens** (18,310 updates × 163,840 tokens).

**Question.** At an identical parameter count (146,496,016) and an identical token budget, does indexing half of MiniPLE's per-layer embedding (PLE) channels by a hashed **bigram** (previous token, current token), instead of by the current token alone, lower the frozen full-vocabulary validation cross-entropy (CE)?

**Hypothesis.** In the reference model the static PLE vector of a position depends only on the current token. A learned vector for the (previous, current) pair, given to every layer at zero extra parameters, should make short multi-token units available from the first layer on. This should lower validation CE at equal tokens.

**Pre-registered success rule** (fixed on 2026-12-02, before any full run):

- Metric: mean full-vocabulary next-token CE in nats per token on the first 128 × 2048 = 262,144 targets of `val_l2.bin`, measured with `scripts/evaluate_loss.py` (BF16, batch 20) on the final checkpoint.
- CE(control): our own re-score of the **supplied** v1.1.0 control checkpoint on each of our RTX 3090 instances. It is 3.0082439556717873 on all four Step 4 instances and on the control_s1338 instance, identical to the supplied value.
- δ = max(2 × |CE(P0) − CE(P1)|, 0.005 nats). P0 and P1 are control pilots with seeds 1337 and 1338 (CE 3.412861 and 3.411292, difference 0.001569), so the floor applies: **δ = 0.005 nats**.
- Primary comparison: candidate seed 1337 vs the control. Success if CE(candidate) ≤ CE(control) − δ = 3.0032439557; inconclusive if |Δ| < δ; rejection if CE(candidate) ≥ CE(control) + δ.
- A second candidate seed (1338) is supporting evidence only. "Robust" would require both seeds to pass.

**Result.**

| Run | Bigram channels per layer | Seed | Final CE (nats per token) | Δ vs control re-score |
|---|---:|---:|---:|---:|
| Control (supplied, not trained by us) | 0 of 64 | 1337 | 3.0082439557 | 0 |
| cand_s1337 (primary) | 32 of 64 | 1337 | 3.0041858107 | −0.004058 |
| cand_s1338 | 32 of 64 | 1338 | 3.0047365800 | −0.003507 |
| ablation_s1337 | 64 of 64 | 1337 | 3.0072511807 | −0.000993 |

**Strongest supported conclusion.** |Δ(cand_s1337)| = 0.004058 < δ = 0.005, so by the pre-registered rule the primary result is **INCONCLUSIVE: no effect detectable at this budget.** **The pre-registered success threshold was not met:** the candidate needed CE ≤ 3.0032439557 and reached 3.0041858107. The second seed lands in the same range (−0.003507). The "robust" label does not apply. The ablation is within δ of the control, which the pre-registered table reads as "no detectable benefit at this budget". We claim neither an improvement nor a rejection. An exploratory second control seed, run after these results, differs from the supplied control by 0.002627 nats, which is comparable to the candidate Deltas (see Results and Interpretation).

All numbers are development-set results on the public validation file, with one supplied control seed (plus the exploratory control_s1338, run after the results) and one candidate seed pair. The historical v1.0.2 reference (3.0081611946225166, trained on different data slices) is given for context only.

## Method

### The modification: bigram-indexed PLE

MiniPLE gives every layer ℓ its own 64-dimensional PLE vector per position. In the reference model this vector is

`ple[t, ℓ] = (static[t, ℓ] + contextual[t, ℓ]) / √2`,

- `static` is a lookup in `ple_embedding = Embedding(32768, 18 × 64)`, indexed by the current token x[t];
- `contextual` is `ple_context_proj` applied to the normalized token embedding of x[t].

Both terms depend on x[t] only. A gated `PLEInjection` adds the vector to the residual stream of each layer.

The team patch adds one config field, `ple_bigram_dim` (b). In every layer:

- the first 64 − b static channels keep the current-token lookup;
- the last b channels come from a second table, `ple_bigram_embedding = Embedding(32768, 18 × b)`, indexed by a hashed bigram row.

The contextual projection is unchanged. The bigram row of position t (V = 32,768) is computed as follows:

- `prev[t] = x[t−1]` for t ≥ 1, and `prev[0] = V`, a reserved "no previous token" value distinct from every token id;
- `bigram_id = prev[t] × (V + 1) + x[t]`;
- `row = ((bigram_id × 2654435761) mod 2³²) >> 17` ∈ [0, 32768).

The last step is a Knuth multiplicative hash that keeps the top 15 of 32 bits and is exact in int64. The row depends only on (x[t−1], x[t]), so the model stays causal. Reference vector, checked by a CPU test: x = [1, 2, 3, 32767, 0, 5, 5] gives rows [19847, 19391, 18531, 6120, 20708, 2954, 28466].

| Configuration | `ple_bigram_dim` | Static PLE channels per layer (current-token / bigram) |
|---|---:|---|
| Control (supplied) | 0 | 64 / 0 |
| Candidate (seeds 1337, 1338) | 32 | 32 / 32 |
| Ablation (dose–response) | 64 | 0 / 64 |

**Why it might work.** Many next-token predictions depend on short units ("New York", "in order to", subword continuations). In the reference model, attention must assemble this local context. The first two layers are global attention layers without positional encoding (NoPE, attention pattern `GGLLLGLLLGLLLGLLLG`), so "which token is immediately before me" is not directly available there. A bigram-indexed vector supplies it in every layer, which could free attention capacity.

The cost is hash compression: up to (V + 1) × V ≈ 1.07 × 10⁹ possible pairs share 32,768 rows, so frequent bigrams collide. The experiment tests whether a benefit survives this. The ablation (0/64) tests whether bigram rows can replace current-token rows altogether.

### Baseline and controlled variables

The **control is the instructor-supplied v1.1.0 baseline** (`baselines/3b/`), trained by the instructor and **not a run we performed**. It is the unchanged v1.0.2 source, seed 1337, 2,999,910,400 tokens, on an RTX 3090 (driver 580.105.08). Its checkpoint SHA256 is `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a`.

Parity was checked in two ways:

- **Code parity:** with `ple_bigram_dim = 0` the team code gives bit-identical logits and the same `state_dict` keys as v1.0.2 under the same seed (Step 1 check).
- **Evaluator parity:** our re-score of the supplied checkpoint equals the supplied CE to all printed digits on all five of our RTX 3090 instances (four in Step 4, one for control_s1338).

Held fixed in every run:

- the reconstructed training bytes (6/6 files equal to `baselines/3b/data.sha256`), the data order and the source mixture;
- the tokenizer, context 2048, and the effective batch of 20 × 2048 × 4 = 163,840 tokens per update;
- the learning-rate schedule and all optimizer hyperparameters, and the sampled-softmax schedule;
- BF16, FlashAttention, Liger and `torch.compile` settings;
- the evaluation grid, the GPU type (RTX 3090) and the pinned software stack (Python 3.12.3, torch 2.8.0+cu128, flash_attn 2.8.3.post1).

The only changes are the row index of half (candidate) or all (ablation) of the static PLE channels, and the seed (1338) of the second candidate and of the exploratory control_s1338. The control was trained on a different physical 3090 than our runs. We did not retrain it.

### Parameter inventory

| Item | Control | Candidate (32/32) | Ablation (0/64) |
|---|---:|---:|---:|
| Current-token PLE table | 32,768 × 1,152 = 37,748,736 | 32,768 × 576 = 18,874,368 | 0 |
| Bigram PLE table | 0 | 32,768 × 576 = 18,874,368 | 32,768 × 1,152 = 37,748,736 |
| PLE tables total | 37,748,736 | 37,748,736 | 37,748,736 |
| **Total = trainable = deployed** | **146,496,016** | **146,496,016** | **146,496,016** |

- **Active per token:** identical in all configurations. Each token reads 18 × 64 = 1,152 static PLE values; all other modules are dense and unchanged.
- **Auxiliary heads or losses:** none. The output head is tied to the token embedding and counted once.
- **Optimizer groups:** both PLE tables are in the AdamW group, like the original table. For cand_s1338, `train.py` logged 87,736,320 Muon and 58,759,696 AdamW parameters.
- **Model:** 18 layers, d_model 640, d_ff 3,072, 8 query heads and 2 KV heads of size 64, local window 256, vocabulary 32,768, ple_dim 64.
- **Size band:** all counts are inside the course band of 131,846,415–161,145,617.

### Lineage

- **Source:** `spindro/miniple-challenge` v1.0.2, commit `ab78ea34b49edc000e8dc05128857ce6b036c721`.
- **Supplied control:** release v1.1.0, commit `9d61d150b88e394cb5d67ce49965136ca7e7f387`, trained from the same source commit.
- **Team code:** v1.0.2 plus `team_code_step1.patch` (SHA256 `abf6a593475bfdfc9ed384f23b14b84066f9dba83eb087f670d37d689b34da5f`), selected in Step 1.
- **Tokenizer:** the frozen `baselines/validation/tokenizer.json` (SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`).
- **Data:** reconstructed with the supplied `prepare_data.py` from `openbmb/Ultra-FineWeb` (L2, revision `02c85641e3d19a854be2e09139c25adaa9518063`) and `openbmb/Ultra-FineWeb-L3` (revision `bc3b1ba986fcaef6871b9790a413b16267c2de0f`, QA-Synthetic and Multi-Style-Synthetic configs), then frozen.
- **Checkpoints:** none inherited. All four team runs (including control_s1338) start from random initialization.

### Training objective

- **Objective:** ordinary next-token cross-entropy.
- **Training approximation:** the base code's shared-negative sampled softmax (adapted from modded-nanogpt PR #360). Its candidate count is P = 10,240 from update 0, 14,336 from update 10,437, and the full 32,768-token vocabulary from update 12,817, the start of the decay, to the end. Because sampled-softmax training loss is a different quantity from validation CE, it is never compared with it.
- **Validation:** always uses the full vocabulary. It includes no auxiliary terms.

### Token accounting

- **Budget:** each run consumes exactly 18,310 × 163,840 = **2,999,910,400** next-token targets. In the packed format there is one target per input position.
- **Tokens read per file** (from the trainer's start event):

  | File | Tokens |
  |---|---:|
  | `stage1_l2.bin` | 1,499,955,200 |
  | `decay_l2.bin` | 899,973,120 |
  | `decay_l3_qa.bin` | 299,991,040 |
  | `decay_l3_style.bin` | 299,991,040 |
  | **Total** | **2,999,910,400** |

- **Replay:** none. None of the three Step 4 runs, nor control_s1338, was interrupted or resumed, so replayed tokens = 0. No data is repeated by design.
- **Pilots:** pilot runs (399,769,600 tokens each, separate `pilot_400m` corpus) are reported separately and never used as evidence.

### Schedule

All runs use the unmodified warmup–stable–decay schedule of the base code:

- **Warmup:** 62 updates (10,158,080 tokens).
- **Stable phase:** peak learning rate until update 12,817 (2,099,937,280 tokens).
- **Decay:** linear decay to 0 over the last 5,493 updates (899,973,120 tokens).
- **Mixture:**
  - pure L2 until update 9,155 (1,499,955,200 tokens);
  - then 75 / 12.5 / 12.5 % L2 / QA / style until the decay;
  - then 50 / 25 / 25 % in the decay.
- **Optimizers:**
  - Muon (peak 8e-4, momentum 0.95, 5 Newton–Schulz steps, weight decay 0.1) for hidden matrices;
  - AdamW (peak 6e-4, β = 0.9 / 0.95, no weight decay) for embeddings, PLE tables and norms;
  - gradient clipping 1.0.

### Evaluation protocol

- **Primary metric:**
  - **Data:** the first 128 × 2048 = 262,144 targets of the frozen `baselines/validation/val_l2.bin` (SHA256 `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`).
  - **Scoring:** mean full-vocabulary next-token CE in nats per token, computed with `scripts/evaluate_loss.py`, BF16, batch 20, on the final checkpoint at exactly 2,999,910,400 tokens.
  - **Control:** the supplied checkpoint is re-scored with the same command on each of our instances before training.
- **Validation curve:** the trainer validates on the same 128 sequences every 250 updates (40,960,000 tokens) plus the final checkpoint, which gives 74 points per run. The supplied control's `metrics.jsonl` gives the control curve.
- **Benchmarks:** the full zero-shot suite with `scripts/evaluate.py`, **without `--limit`**. Headline metrics are HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc` and ARC-Challenge `acc_norm`, with raw and normalized accuracy both reported. The control was re-scored with our harness and reproduced the supplied scores.
- **Step 5 analyses (evaluation only, no training):**
  - **Tools:** the shared `step5_tools.py` (SHA256 `23a62f21fbd9a3816168a71282df8316f8494f8ae157dbe28c3bba658886015c`).
  - **Per-token CE files:** consistency limit 0.002 nats against the official CE.
  - **Bigram counts:** taken on the first 100,000,000 tokens of a training file, never validation.
  - **Frequency bins and collision groups:** 95% bootstrap intervals over the 128 validation sequences (2,000 resamples, seed 1234).
  - **Knock-out:** the static bigram PLE channels are zeroed.
- **Scope:** all results are development-set results on the public validation file. No held-out test set has been provided.

### Borrowed techniques and code

- **Hashed n-gram input embeddings:**
  - Huang et al., 2025, *Over-Tokenized Transformer: Vocabulary is Generally Worth Scaling*, ICML 2025, arXiv:2501.16975.
  - Roy et al., 2022, *N-Grammer: Augmenting Transformers with Latent n-grams*, arXiv:2207.06366.
- **Hashed bigram embedding table in a speedrun model:** KellerJordan/modded-nanogpt, record "Bigram Hash Embedding" (PR #201, 2026-01-19), commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71`.
- **Original PLE design:** the "Gemma-4-inspired" `PLEInjection` in the course's `model.py`.
- **Base-code components we did not change:**
  - the shared-negative sampled softmax (modded-nanogpt PR #360);
  - the Muon/AdamW optimizer;
  - FlashAttention and the Liger cross-entropy kernel.
- **Course materials:** MiniPLE challenge v1.0.2 (README, `docs/PROTOCOL.md`, `docs/TRACKS.md`, `docs/CODE_GUIDE.md`) and v1.1.0 (`baselines/3b/`).

## Reproduction

All runs in this report can be rebuilt from public sources, two small team files and the commands below. The control was **supplied by the instructor** (MiniPLE v1.1.0, `baselines/3b/final_l3_mix.pt`, SHA256 `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a`); we did not train it, we only re-scored it.

### Source revision and team patch

| Item | Value |
|---|---|
| Training source | `spindro/miniple-challenge` release **v1.0.2**, commit `ab78ea34b49edc000e8dc05128857ce6b036c721` |
| Supplied control | release **v1.1.0**, commit `9d61d150b88e394cb5d67ce49965136ca7e7f387` (trained from the v1.0.2 source) |
| Team patch | `team_code_step1.patch`, SHA256 `abf6a593475bfdfc9ed384f23b14b84066f9dba83eb087f670d37d689b34da5f`, applied with `git apply` to a clean v1.0.2 clone |
| Patched files (SHA256, LF line endings) | `model.py` `16482846…0454`, `train.py` `3dfe542a…e7666`, `attention_sinks.py` `53fbc80c…d95d`, `muon.py` `1e97ad21…57d8`, `sampled_softmax.py` `9035028c…b11e`, `scripts/train.sh` `b172b9c4…525b`, `inference.py` `3c92d0df…60d8`; new file `tests/test_bigram_ple.py` |
| New option | `train.py --ple-bigram-dim N` (number of bigram-indexed PLE channels per layer, 0 = unchanged v1.0.2 model); `scripts/train.sh` forwards it from `PLE_BIGRAM_DIM` and the seed from `SEED` (defaults 0 and 1337) |
| Step 4 driver script | `vast_step4.sh` v1, SHA256 `324484ce1a82d09f3bc7e1692bd3c75da0860ce079f258cf72e0e6710b7c4027` (used for cand_s1337 and ablation_s1337); v2, SHA256 `f62c5c9c0087dbdba1ad6cf2c5a17e71f69d43190c84a9ba32d9eba59ae32b27` (used for cand_s1338; it only adds the `python3.12-dev` package); v3, SHA256 `d2b14b65a2fc1e9de0d29e861f5bf2a4fd95260c42c12bb30040d3f0f335f19c` (used for the exploratory control_s1338; it only adds `RUN=control_s1338`, ple_bigram_dim 0, seed 1338; the Step 6 extra email called it "v2"). All three versions check the 7 file hashes above before setup and before training, and stop on any mismatch. |
| Step 5 analysis | `step5_tools.py`, SHA256 `23a62f21fbd9a3816168a71282df8316f8494f8ae157dbe28c3bba658886015c`; launcher `modal_miniple.py` v6, SHA256 `2c321220aee98a9dcbf3c3d70906700b253e6f8f313275f91015d9bb3719d434` |

The script only wraps the official repository commands (`scripts/install.sh`, `prepare_data.py`, `scripts/train.sh`, `scripts/evaluate_loss.py`, `scripts/evaluate.py`). It changes no training setting.

### Setup

On a rented RTX 3090 (Ubuntu 24.04, CUDA 12.8 image, at least 100 GB disk), with `vast_step4.sh` and `team_code_step1.patch` in `~`:

```bash
RUN=<run> bash ~/vast_step4.sh setup
```

`<run>` is `cand_s1337`, `cand_s1338` or `ablation_s1337`, or `control_s1338` for the exploratory second control seed (script v3). This step:

```bash
git clone --branch v1.1.0 https://github.com/spindro/miniple-challenge.git ~/ref110
git clone --branch v1.0.2 https://github.com/spindro/miniple-challenge.git ~/miniple-team
cd ~/miniple-team && git apply ~/team_code_step1.patch
bash scripts/install.sh                      # pinned stack, .venv
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
.venv/bin/python -m unittest discover -s tests
```

### Data rebuild and check

```bash
RUN=<run> bash ~/vast_step4.sh data
# = .venv/bin/python -u prepare_data.py --out-dir data/ultrafineweb_3b
#   CUDA_VISIBLE_DEVICES="" .venv/bin/python -u train.py --data-dir data/ultrafineweb_3b --validate-data-only
#   (cd data/ultrafineweb_3b && sha256sum --check ~/ref110/baselines/3b/data.sha256)
```

Sources: `openbmb/Ultra-FineWeb` revision `02c85641e3d19a854be2e09139c25adaa9518063` and `openbmb/Ultra-FineWeb-L3` revision `bc3b1ba986fcaef6871b9790a413b16267c2de0f` (`prepare_data.py` defaults). On every Step 4 instance and on the control_s1338 instance, **6/6 files matched the supplied control's `baselines/3b/data.sha256`**:

| File | SHA256 |
|---|---|
| `stage1_l2.bin` | `9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454` |
| `decay_l2.bin` | `138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007` |
| `decay_l3_qa.bin` | `1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c` |
| `decay_l3_style.bin` | `4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de` |
| `tokenizer.json` | `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` |
| `val_l2.bin` (frozen validation) | `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` |

The trainer's data fingerprint (SHA256 of our `metadata.json`) was `b100676eaaeae47827a1aaf8b84f7625606bed9595c9300ff9bff04dee93923d` in all three Step 4 runs and in control_s1338. The supplied control's `metrics.jsonl` records a different fingerprint (`4a82930e7bf492ed…`): the fingerprint hashes the whole `metadata.json`, not only the token files, so byte parity of the six files above is the check we rely on. The same corpus had already been rebuilt independently on Modal CPU by three members in Step 2, with identical hashes.

### Control re-score

```bash
RUN=<run> bash ~/vast_step4.sh rescore
# = (cd ~/ref110 && python3 scripts/download_checkpoints.py --checkpoint 3b \
#                && python3 scripts/verify_artifacts.py --checkpoints 3b)
#   CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate_loss.py \
#     --checkpoint ~/ref110/baselines/3b/final_l3_mix.pt --data-dir baselines/validation \
#     --batch-size 20 --dtype bf16 --out ~/step4_out/control_rescore.json
```

### Training

```bash
RUN=<run> bash ~/vast_step4.sh train      # starts tmux session "train"
# = GPU_ID=0 OUT_DIR=runs/<run> DATA_DIR=data/ultrafineweb_3b \
#   PLE_BIGRAM_DIM=<dim> SEED=<seed> bash scripts/train.sh
```

| Run | `PLE_BIGRAM_DIM` | PLE channels per layer (unigram / bigram) | `SEED` |
|---|---:|---|---:|
| cand_s1337 | 32 | 32 / 32 | 1337 |
| cand_s1338 | 32 | 32 / 32 | 1338 |
| ablation_s1337 | 64 | 0 / 64 | 1337 |
| control (supplied) | 0 | 64 / 0 | 1337 |
| control_s1338 (exploratory, trained by us) | 0 | 64 / 0 | 1338 |

`scripts/train.sh` fixes every other argument: `--micro-batch 20 --grad-accum 4 --seq-len 2048` (163,840 tokens per update), `--lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000`, `--stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000`, `--attn flash --loss-backend liger --dtype bf16`, `--sampled-softmax pr360 --full-softmax-at-decay`, `--compile --compile-mode max-autotune-no-cudagraphs`, `--eval-interval 250 --eval-sequences 128 --save-interval 1000`. All our runs (the three pre-registered runs and control_s1338) did 18,310 updates = 2,999,910,400 tokens.

**Resume** (not needed in any run: no resume, 0 replayed updates):

```bash
RUN=<run> bash ~/vast_step4.sh resume
# = ... bash scripts/train.sh --resume runs/<run>/latest.pt
```

### Evaluation

```bash
RUN=<run> bash ~/vast_step4.sh eval
# = CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate_loss.py --checkpoint runs/<run>/final_l3_mix.pt \
#     --data-dir baselines/validation --batch-size 20 --dtype bf16 --out ~/step4_out/<run>_validation.json
RUN=<run> bash ~/vast_step4.sh bench
# = .venv/bin/python -m pip install -r requirements-eval.txt
#   CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate.py --checkpoint runs/<run>/final_l3_mix.pt \
#     --data-dir baselines/validation --batch-size 8 --out ~/step4_out/<run>_benchmarks.json
RUN=<run> bash ~/vast_step4.sh collect    # ~/step4_<run>.tar.gz + SHA256s
```

`scripts/evaluate.py` ran without `--limit` (full HellaSwag, PIQA, ARC-Easy and ARC-Challenge sets, zero-shot, 0 truncated requests), with `lm_eval` at commit `d6de81643928d653435c431bae19945d41d32520` and dataset revisions `Rowan/hellaswag` `218ec52e…`, `baber/piqa` `142f6d73…`, `allenai/ai2_arc` `210d026f…`. For the control, the same `bench` step was run on the supplied checkpoint (M4).

### Step 5 analyses (evaluation only, Modal)

With `step5_tools.py` in the root of the patched clone and `MINIPLE_CODE` pointing to that clone:

```bash
python -m modal volume put miniple-vol final_l3_mix.pt /ckpt/<run>.pt
python -m modal run --detach modal_miniple.py --task step5_gpu --tool pertoken --ckpt control
python -m modal run --detach modal_miniple.py --task step5_gpu --tool pertoken --ckpt <run>
python -m modal run --detach modal_miniple.py --task step5_gpu --tool knockout --ckpt <run>
python -m modal run --detach modal_miniple.py --task step5_cpu --tool bigrams
python -m modal run modal_miniple.py --task step5_cpu --tool bins --ckpt <run>
python -m modal run modal_miniple.py --task step5_cpu --tool collide --ckpt cand_s1337,cand_s1338,ablation_s1337
python -m modal volume get miniple-vol /step5/ .
```

The GPU tasks ran on an NVIDIA A10 (driver 620.70.06, torch 2.8.0+cu128, BF16). Every task re-checks the SHA256 of the five team-code files and of `step5_tools.py` before running. The bigram counts use the first 100,000,000 tokens of the pilot corpus `pilot_400m/stage1_l2.bin` (SHA256 `3319641f6ea954bdd7e2bff3866c346c814de5d75f615694b4338d5e543dfa17`), never validation data. The bootstrap uses 2,000 resamples over the 128 validation sequences, seed 1234.

### Inference and loading

The final checkpoints are full `.pt` files written by `train.py`; the model config (including `ple_bigram_dim`) is stored inside, so no extra flag is needed to load them. Score any of them with `scripts/evaluate_loss.py` and `scripts/evaluate.py` as above. The cached-generation path (`inference.KVGenerator`, used by `scripts/generate.py`) **refuses bigram models** (`ple_bigram_dim > 0`) with a clear error, because it passes only the new token and does not carry the previous one. This is deliberate and covered by a test. For the supplied control (`ple_bigram_dim = 0`):

```bash
.venv/bin/python scripts/generate.py --checkpoint <control.pt> --data-dir baselines/validation --prompt "The capital of France is"
```

### Environment

All runs used the stack pinned by `scripts/install.sh`: Python 3.12.3, torch 2.8.0+cu128, triton 3.4.0, flash_attn 2.8.3.post1, liger_kernel 0.8.4, numpy 2.5.5, tokenizers 0.23.3, datasets 5.0.1. The pip freeze of training and evaluation was identical on all four Step 4 instances (`step4_out/env/` in each tarball); the control_s1338 instance differs only in `idna` (3.21 instead of 3.20) in the training freeze, and in `idna`, `narwhals` (2.31.0 instead of 2.30.0) and `regex` (2026.12.8 instead of 2026.12.2) in the evaluation freeze.

| Run | Who | GPU (UUID) | Driver | Image | Vast offer |
|---|---|---|---|---|---|
| cand_s1337 | M3 | RTX 3090 `GPU-209b48d3-e580-5791-5ce6-6c09996ed43c` | 595.91.07 | `nvidia/cuda:12.8.2-devel-ubuntu24.04` (+ `python3.12-dev`) | UAE, 20 CPU cores, 32 GB RAM, 130 GB disk, $0.225/h, reliability 99.70% |
| cand_s1338 | M1 | RTX 3090 `GPU-12c2b38b-51e9-2b52-6234-b6b64b36b355` | 595.99.02 | `nvidia/cuda:12.8.2-devel-ubuntu24.04` | Romania, 36 CPU cores, 62 GB RAM, 130 GB disk, $0.250/h, reliability 99.69% |
| ablation_s1337 | M2 | RTX 3090 `GPU-f68a99e2-f5a9-7e2b-5b0e-636cb8d133d4` | 615.71.09 (CUDA 13.4 driver API) | `vastai/base-image:cuda-12.8.1-cudnn-devel-ubuntu24.04-py314-2026-11-20` | France, 12 CPU cores (Ryzen 5 5600), 100 GB disk, $0.243/h, reliability 98.28% |
| control re-score + benchmarks | M4 | RTX 3090 | see M4's Step 4 report | | |
| control_s1338 (exploratory) | M3 | RTX 3090 `GPU-2dcbb628-5157-a979-cb26-1cf76368b4e9` | 595.91.07 | `nvidia/cuda:12.8.2-devel-ubuntu24.04` | Thailand, $0.237/h, GPU power limit 200 W |
| control training (supplied) | instructor | RTX 3090 | 580.105.08 | | |

The ablation instance deviates from the requested image and from the 99% reliability floor (availability); the run finished in one go and the coordinator accepted both deviations. All runs use on-demand (not interruptible) instances.

### Seeds

Model initialization and data order: seed 1337 (cand_s1337, ablation_s1337, supplied control) or 1338 (cand_s1338, control_s1338), through `SEED`. Data preparation: `prepare_data.py` defaults (seed 1337, L2 shuffle seed 1338). Bootstrap: seed 1234.

### Correctness checks and their outputs

| # | Check | How | Output |
|---|---|---|---|
| 1 | Parameter inventory | `tests/test_bigram_ple.py::test_1` | 146,496,016 total = trainable for dims 0, 32 and 64; both PLE tables in the AdamW group. The ablation's `train.log` prints `trainable parameters: 146,496,016`. |
| 2 | No-op equivalence | `test_2` | `ple_bigram_dim = 0` gives bit-identical logits and the same `state_dict` keys as the v1.0.2 model under the same seed |
| 3 | Causality | `test_3` | changing tokens after position t leaves logits at positions ≤ t unchanged (FP32, SDPA, both bigram settings) |
| 4 | Index function and reference vector | `test_4` | rows in [0, 32768); position 0 uses the reserved value V; x = [1, 2, 3, 32767, 0, 5, 5] → rows [19847, 19391, 18531, 6120, 20708, 2954, 28466] |
| 5 | Evaluator path and checkpoint round trip | `test_5` | `evaluate_loss.py` equals a direct next-token CE on a tiny CPU checkpoint; `ple_bigram_dim` survives save/load |
| – | Cached generation refuses bigram models | `test_cached_generation_refuses_bigram_models` | passes |
| – | Full CPU suite | `python -m unittest discover -s tests` | all OK in the `setup` step of the Step 4 instances (35 tests on M2's instance); re-run by M2 on CPU (torch 2.8.0+cpu) on 2026-12-08: 35 OK, 6/6 bigram tests OK |
| 6 | Control re-score parity | `rescore` on each RTX 3090 | **3.0082439556717873 on all four instances** (M1, M2, M3, M4), and again on the control_s1338 instance: difference **+0.000000 nats** from the supplied value (limit 0.001) |
| 7 | Data parity | `sha256sum --check baselines/3b/data.sha256` | 6/6 OK on every instance |
| 8 | Team-code integrity | hash check in `vast_step4.sh` and in every Modal task | 7/7 OK before setup and before training; 5/5 + `step5_tools.py` OK in every Step 5 task |
| 9 | Per-token consistency | `pertoken`: mean per-token CE vs `official_ce_same_run`, STOP if \|difference\| ≥ 0.002 | `"consistent": true` for all four models. Differences: control −0.000291, cand_s1337 −0.000279, cand_s1338 −0.000272, ablation_s1337 −0.000198 nats. The control per-token file is byte-identical for the three members who computed it (npy `91efcad4…cc7c`, mean 3.0079007149). |
| 10 | Independent bigram cross-check | `bigrams` run separately by the coordinator and by M2 | identical `content_sha256` `dbfbd5be4fc79ad997745596f589c6a5304e45fa9e107b9c5eccb66cd67d1af4` |
| 11 | Knock-out baseline | `knockout`: CE with nothing zeroed | equals `official_ce_same_run` of the matching per-token file exactly (ablation 3.0072023794054985; cand_s1337 likewise) |
| 12 | Checkpoint identity | `checkpoint_sha256` recomputed inside each Step 5 task | equal to the Step 4 report value for every run |

Modal A10 vs RTX 3090: per-token CE on the Modal A10 differs from the 3090 value by less than 0.0003 nats (control: 3.0081915 vs 3.0082440); all Step 4 numbers in the Results section are 3090 numbers.

### Final checkpoints and artifact locations

| Run | `final_l3_mix.pt` SHA256 | Size (bytes) | Kept by |
|---|---|---:|---|
| control (supplied) | `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a` | 1,407,273,863 | MiniPLE v1.1.0 GitHub release (`scripts/download_checkpoints.py --checkpoint 3b`) |
| cand_s1337 | `9ebaa3cd5216506bf7c6eb1d6923ba2b25fa7953e45aa6fe999b5f27d6438a14` | 1,407,275,039 | M3's PC; copy on M3's Modal volume |
| cand_s1338 | `81e4b8fd1a0fa233f45590891a4a6dbef8977a2f6e9070e30cceb9bb2a27fcee` | 1,407,275,039 | M1's PC; copy on M1's Modal volume (`/ckpt/cand_s1338.pt`) |
| ablation_s1337 | `79fb15d68a028ebe2a7e94178d74177c07ccdb0c386ead6352366abb24898319` | 1,407,273,735 | M2's PC; copy on M2's Modal volume (`/ckpt/ablation_s1337.pt`) |
| control_s1338 (exploratory) | `3a74ec8c8d944721e0306422768ca21c92878fadd8daeb8afa90e46bf42f3f95` | 1,407,273,735 | M3's PC |

**[OPEN, to be filled before submission: the shared upload location of the final checkpoints.]** The Step 4 tarballs (`step4_<run>.tar.gz`: `metrics.jsonl`, `train.log`, control re-score, evaluation and benchmark JSON, environment) are attached to each member's Step 4 email with their SHA256 (ablation: `eba9f0247b052cf431c962bb06298c595295fe8d9993d40e4f247a0c83a84bed`). The Step 5 JSON and `.npy` files are in `step5_results/` with `SHA256SUMS.txt`.

## Results

All numbers are **development-set results** on the public validation file (frozen `baselines/validation/val_l2.bin`, first 128 × 2048 = 262,144 targets, SHA256 `cd9b0e5c…81a8`). CE is the mean full-vocabulary next-token cross-entropy in **nats per token**, measured with `scripts/evaluate_loss.py` (BF16, batch 20) on the final checkpoint at exactly 2,999,910,400 tokens. There is one supplied control seed (plus the exploratory control_s1338) and one candidate seed pair.

The control is **supplied**: the instructor trained it (v1.1.0 `baselines/3b/`, source v1.0.2, checkpoint SHA256 `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a`). We did not train it. Its supplied CE is 3.0082439556717873. Our own re-score of the supplied checkpoint gave the same value, 3.0082439556717873, on all five of our RTX 3090 instances (four in Step 4, one for control_s1338) (difference 0.000000).

### Main results table

Two targets appear in this table, and we always say which one. The **course target** is the supplied control CE, 3.0082439557 (the `target_ce` of the course's `result.json`). The **pre-registered success threshold** is CE(control) − δ = 3.0082439557 − 0.005 = **3.0032439557 nats**, where CE(control) is our re-score on the same instance as each run.

| Configuration | Total / trainable params | Consumed tokens | Final CE (nats/token) | Below the course target? | Pre-registered success (CE ≤ 3.0032439557)? | Time to target | GPU-hours | Peak VRAM |
|---|---:|---:|---:|---|---|---:|---:|---:|
| Control (`ple_bigram_dim` 0, unigram/bigram 64/0), seed 1337, **supplied** | 146,496,016 / 146,496,016 | 2,999,910,400 | 3.0082439557 (supplied; our re-score identical) | — (reference) | — | — | 10.6 (supplied: 38,089 s, instructor RTX 3090; not ours) | not reported in the supplied files |
| Candidate (32/32), seed 1337 (primary) | 146,496,016 / 146,496,016 | 2,999,910,400 | 3.0041858107 | yes | no | n/a (fixed budget, Track A) | 10.8 | 19.25 GiB |
| Candidate (32/32), seed 1338 | 146,496,016 / 146,496,016 | 2,999,910,400 | 3.0047365800 | yes | no | n/a (fixed budget, Track A) | 10.2 | 19.25 GiB |
| Ablation (0/64), seed 1337 | 146,496,016 / 146,496,016 | 2,999,910,400 | 3.0072511807 | yes | no | n/a (fixed budget, Track A) | 11.1 | 19.25 GiB |

- Our three runs each trained on one rented Vast RTX 3090, with no resume, no replayed updates and no non-finite loss (18,310 updates each).
- GPU-hours are training wall time.
- Peak VRAM is the trainer's logged peak.
- Course-target crossing at the scheduled validations (`step4_validation_curves.csv`): all three runs first fall below 3.0082439557 at step 18,250 (2,990,080,000 tokens); the preceding validation, step 18,000 (2,949,120,000 tokens), is above it. cand_s1337: 3.008598 → 3.004402; cand_s1338: 3.009192 → 3.005058; ablation_s1337: 3.011549 → 3.007380.
- No run meets the pre-registered success threshold.

### Delta against the control (pre-registered primary comparison)

Δ = CE(run) − CE(control re-score on the same instance), in nats per token. Negative means lower CE than the control. δ = 0.005 nats, fixed on 2026-12-02 before any full run.

| Run | Final CE | Control re-score (same instance) | Δ | \|Δ\| vs δ | Rule outcome |
|---|---:|---:|---:|---|---|
| cand_s1337 (primary) | 3.0041858107 | 3.0082439557 | −0.004058 | < 0.005 | **INCONCLUSIVE**: "no effect detectable at this budget" |
| cand_s1338 (supporting) | 3.0047365800 | 3.0082439557 | −0.003507 | < 0.005 | supporting evidence only |
| ablation_s1337 | 3.0072511807 | 3.0082439557 | −0.000993 | < 0.005 | ablation table: "no detectable benefit at this budget" |

- **Pre-registered success threshold:** not met.
- **"Robust" label:** does not apply, because it is defined only for a success.
- **Seed spread of the candidate:** \|3.0041858107 − 3.0047365800\| = 0.000551 nats.

**Along the training curve (secondary evidence).** We have 74 scheduled validations, each on the same 128 sequences. The values come from `step4_validation_curves.csv`; the control curve is from the supplied `metrics.jsonl`.

| Run | Validations below the control | Mean Δ over the decay phase (tokens ≥ 2.1B, 23 validations) |
|---|---:|---:|
| cand_s1337 | 68 / 74 | −0.0052 |
| cand_s1338 | 67 / 74 | −0.0051 |
| ablation_s1337 | 62 / 74 | −0.0025 |

Validations of one run are strongly correlated, so they are not independent evidence. **Figure 1** shows CE against training tokens for the control and the three runs. **Figure 2** shows Δ against training tokens, with the ±δ band and the stage boundaries (data mix at 1.5B tokens, decay at 2.1B tokens).

### Exploratory: a second control seed (decided after Step 4)

After the Step 4 results we trained one more control, `control_s1338` (`ple_bigram_dim` 0, seed 1338), with the same code, data and schedule, to estimate the control's own seed spread at the full budget. It is **exploratory**: it was decided after seeing the results and **does not change the pre-registered verdict**. The quantity and its three possible descriptions were fixed before the run.

| Run | Final CE | Δ vs supplied control (seed 1337) | Δ vs control_s1338 | Δ vs mean of the two controls (3.0069304518) |
|---|---:|---:|---:|---:|
| control_s1338 (ours, exploratory) | 3.0056169480 | −0.002627 | 0 | −0.001314 |
| cand_s1337 | 3.0041858107 | −0.004058 | −0.001431 | −0.002745 |
| cand_s1338 | 3.0047365800 | −0.003507 | −0.000880 | −0.002194 |
| ablation_s1337 | 3.0072511807 | −0.000993 | +0.001634 | +0.000321 |

- **Control seed spread:** s_ctrl = |3.0056169480 − 3.0082439557| = **0.002627 nats per token**. By the description fixed before the run (0.002 ≤ s_ctrl < 0.004): **"the candidate Deltas are comparable to the control seed spread"**. One extra seed gives a single estimate of the spread, not its distribution.
- **Run:** M3, one Vast RTX 3090 (GPU power limit 200 W), 2,999,910,400 tokens, no resume, 17.61 h of training, peak 19.24 GiB, USD 4.92; data 6/6 equal to `baselines/3b/data.sha256`; the supplied control re-scored to 3.0082439556717873 (+0.000000) on the same instance.
- **Benchmarks** (same harness, no `--limit`; difference and z vs the supplied control): HellaSwag acc_norm 33.00 ± 0.47 (+0.40, z +0.6); PIQA acc 65.07 ± 1.11 (+0.22, z +0.1); ARC-Easy acc 54.84 ± 1.02 (+0.21, z +0.1); ARC-Challenge acc_norm 25.85 ± 1.28 (−0.51, z −0.3).
- It is not in Figures 1, 2 and 5, which show the pre-registered runs only.

### Zero-shot benchmarks (Table 3)

We measured the full sets (no `--limit`) with `scripts/evaluate.py`, zero-shot, and our harness. The table gives the headline metric in points ± stderr. In brackets: the difference from the control and z = difference / combined stderr, rounded once from unrounded values. The control row is our harness re-score of the supplied checkpoint, and it equals the supplied scores.

| Task (n) | Metric | Control (supplied ckpt) | cand_s1337 | cand_s1338 | ablation_s1337 |
|---|---|---|---|---|---|
| HellaSwag (10,042) | acc_norm | 32.60 ± 0.47 | 33.00 ± 0.47 (+0.40, z +0.6) | 32.77 ± 0.47 (+0.17, z +0.3) | 32.80 ± 0.47 (+0.20, z +0.3) |
| PIQA (1,838) | acc | 64.85 ± 1.11 | 63.66 ± 1.12 (−1.20, z −0.8) | 64.25 ± 1.12 (−0.60, z −0.4) | 64.42 ± 1.12 (−0.44, z −0.3) |
| ARC-Easy (2,376) | acc | 54.63 ± 1.02 | 53.62 ± 1.02 (−1.01, z −0.7) | 52.15 ± 1.03 (−2.48, z −1.7) | 53.11 ± 1.02 (−1.52, z −1.0) |
| ARC-Challenge (1,172) | acc_norm | 26.37 ± 1.29 | 26.45 ± 1.29 (+0.09, z +0.0) | 25.26 ± 1.27 (−1.11, z −0.6) | 24.23 ± 1.25 (−2.13, z −1.2) |

The table below shows raw and normalized accuracy for every task (acc / acc_norm, points):

| Task | Control (supplied ckpt) | cand_s1337 | cand_s1338 | ablation_s1337 |
|---|---|---|---|---|
| HellaSwag | 29.47 / 32.60 | 29.84 / 33.00 | 29.72 / 32.77 | 29.78 / 32.80 |
| PIQA | 64.85 / 62.84 | 63.66 / 62.73 | 64.25 / 63.71 | 64.42 / 63.06 |
| ARC-Easy | 54.63 / 47.60 | 53.62 / 45.58 | 52.15 / 46.25 | 53.11 / 46.97 |
| ARC-Challenge | 21.42 / 26.37 | 22.44 / 26.45 | 23.29 / 25.26 | 22.10 / 24.23 |

The largest \|z\| in the headline table is 1.7. The full benchmark outputs are in each run's Step 4 tarball (`<run>_benchmarks.json`).

### Step 5 analyses (evaluation only, no training)

These analyses use the same validation file and positions as above.
- **Per-token CE:** we recomputed it on a Modal A10 with `step5_tools.py` (SHA256 `23a62f21…015c`). Every per-token file passed its consistency check against the official CE recomputed in the same run ("consistent": true, limit 0.002).
- **Control per-token mean:** 3.0079007149, identical for the three members who computed it.
- **Bootstrap intervals:** 95% intervals over the 128 validation sequences (2,000 resamples, seed 1234).
- **Training-frequency counts:** taken from the first 100,000,000 tokens of the pilot corpus `stage1_l2.bin` (SHA256 `3319641f…dfa17`), never from validation data.

**(a) Δ per training-frequency bin of the input bigram.** This measures the mean per-token Δ (run − control, nats per token) at validation positions grouped by how often their input bigram (x[i−1], x[i]) occurs in the training sample (**Figure 5**).

| Bin (training count) | Positions | Control CE in bin | cand_s1337 | cand_s1338 | ablation_s1337 |
|---|---:|---:|---|---|---|
| [0,1) unseen | 17,242 | 2.8187 | +0.0105 [−0.0020, +0.0229] | +0.0069 [−0.0060, +0.0201] | +0.0111 [+0.0001, +0.0223] |
| [1,10) | 29,843 | 2.7709 | −0.0033 [−0.0122, +0.0049] | −0.0066 [−0.0151, +0.0024] | −0.0028 [−0.0109, +0.0052] |
| [10,100) | 59,652 | 2.8186 | −0.0070 [−0.0128, −0.0010] | −0.0045 [−0.0116, +0.0025] | −0.0043 [−0.0102, +0.0019] |
| [100,1000) | 75,570 | 2.9219 | −0.0049 [−0.0102, +0.0003] | −0.0054 [−0.0113, +0.0005] | −0.0014 [−0.0069, +0.0040] |
| [1000,10000) | 48,379 | 3.1464 | −0.0029 [−0.0089, +0.0032] | +0.0042 [−0.0018, +0.0100] | +0.0013 [−0.0048, +0.0072] |
| [10000,100000) | 23,615 | 3.4750 | −0.0081 [−0.0169, +0.0005] | −0.0098 [−0.0194, −0.0003] | +0.0003 [−0.0089, +0.0090] |
| [100000,inf) | 7,715 | 4.3137 | −0.0017 [−0.0170, +0.0143] | −0.0138 [−0.0312, +0.0048] | −0.0073 [−0.0239, +0.0097] |
| **overall, all 262,144 positions** | 262,144 | | −0.0040 [−0.0071, −0.0011] | −0.0034 [−0.0071, +0.0000] | −0.0009 [−0.0040, +0.0022] |

The seven bins cover 262,016 positions; the 128 first positions of the sequences have no previous token. Unseen bigrams make up 0.0658 of the binned validation positions. Full-precision values are in `bins_<run>.json`.

**(b) Hash collisions.** This measures, for the N most frequent training bigrams, the share whose hash row is shared with another top-N bigram. Each share is compared with the expectation for a uniform hash. The training sample contains 9,863,287 distinct bigrams, hashed into 32,768 rows (`bigrams.json`, content SHA256 `dbfbd5be…1af4`, reproduced independently by two members).

| Top-N bigrams | Share in a shared row | Expected for a uniform hash | Rows used | Share of training tokens covered |
|---|---:|---:|---:|---:|
| 1,000 | 0.0340 | 0.0300 | 983 | 0.1608 |
| 10,000 | 0.2493 | 0.2630 | 8,702 | 0.3180 |
| 32,768 | 0.6269 | 0.6321 | 20,955 | 0.4297 |

The next table measures the mean per-token Δ (run − control, nats per token) at validation positions whose input bigram is a top-N bigram, split by whether its row is shared (`collide.json`):

| Top-N | Group | Positions | cand_s1337 | cand_s1338 | ablation_s1337 |
|---|---|---:|---|---|---|
| 1,000 | colliding | 1,077 | −0.0282 [−0.0683, +0.0107] | −0.0232 [−0.0663, +0.0157] | +0.0004 [−0.0364, +0.0387] |
| 1,000 | not colliding | 41,424 | −0.0077 [−0.0140, −0.0007] | −0.0088 [−0.0163, −0.0013] | −0.0029 [−0.0105, +0.0040] |
| 10,000 | colliding | 20,602 | −0.0006 [−0.0088, +0.0082] | −0.0057 [−0.0146, +0.0042] | +0.0030 [−0.0070, +0.0134] |
| 10,000 | not colliding | 63,718 | −0.0052 [−0.0109, +0.0003] | −0.0006 [−0.0062, +0.0050] | −0.0004 [−0.0055, +0.0049] |
| 32,768 | colliding | 69,697 | +0.0004 [−0.0045, +0.0052] | −0.0037 [−0.0093, +0.0017] | +0.0017 [−0.0039, +0.0069] |
| 32,768 | not colliding | 43,942 | −0.0104 [−0.0165, −0.0041] | −0.0020 [−0.0079, +0.0043] | −0.0031 [−0.0089, +0.0028] |

**(c) Knock-out of the static bigram PLE channels.** This measures the validation CE increase when the static bigram PLE lookup (the `ple_bigram_embedding` columns) is set to zero at evaluation time, first in all layers and then in each layer alone. The contextual PLE projection and all weights are unchanged (**Figure 6**). "none" reproduces `official_ce_same_run` of the matching per-token file exactly: 3.0041378662 for cand_s1337 and 3.0072023794 for ablation_s1337. Both values were measured on the Modal A10. Layer types come from `attention_pattern` GGLLLGLLLGLLLGLLLG (G = global, L = local).

| Layers zeroed | Type | cand_s1337 CE | cand_s1337 increase | ablation_s1337 CE | ablation_s1337 increase |
|---|---|---:|---:|---:|---:|
| none | – | 3.004138 | 0 | 3.007202 | 0 |
| all | – | 3.026387 | +0.022249 | 3.041997 | +0.034794 |
| 0 | G | 3.005116 | +0.000978 | 3.008707 | +0.001504 |
| 1 | G | 3.004900 | +0.000762 | 3.008281 | +0.001079 |
| 2 | L | 3.004559 | +0.000421 | 3.007833 | +0.000630 |
| 3 | L | 3.004545 | +0.000407 | 3.007830 | +0.000627 |
| 4 | L | 3.004430 | +0.000292 | 3.007667 | +0.000465 |
| 5 | G | 3.004408 | +0.000270 | 3.007460 | +0.000258 |
| 6 | L | 3.004409 | +0.000271 | 3.007560 | +0.000358 |
| 7 | L | 3.004289 | +0.000151 | 3.007494 | +0.000292 |
| 8 | L | 3.004348 | +0.000210 | 3.007554 | +0.000352 |
| 9 | G | 3.004425 | +0.000288 | 3.007705 | +0.000503 |
| 10 | L | 3.004470 | +0.000332 | 3.007722 | +0.000520 |
| 11 | L | 3.004410 | +0.000272 | 3.007698 | +0.000496 |
| 12 | L | 3.004530 | +0.000392 | 3.007871 | +0.000669 |
| 13 | G | 3.004660 | +0.000522 | 3.008038 | +0.000836 |
| 14 | L | 3.004642 | +0.000504 | 3.007905 | +0.000703 |
| 15 | L | 3.004767 | +0.000629 | 3.007969 | +0.000766 |
| 16 | L | 3.004867 | +0.000729 | 3.008294 | +0.001091 |
| 17 | G | 3.004645 | +0.000508 | 3.007996 | +0.000793 |

The single-layer increases have these minimum and maximum values:
- **cand_s1337:** minimum +0.000151 (layer 7, L), maximum +0.000978 (layer 0, G).
- **ablation_s1337:** minimum +0.000258 (layer 5, G), maximum +0.001504 (layer 0, G).

The knock-out is a diagnostic of the trained checkpoints, not a reported model. Its "none" CE (A10) differs slightly from the Step 4 CE (RTX 3090) of the same checkpoint: 3.0041378662 vs 3.0041858107 for cand_s1337. Increases are therefore always taken within the same run.

## Interpretation

**What the primary comparison establishes.** Δ(cand_s1337) = −0.004058 nats per token is smaller in magnitude than δ = 0.005, so the pre-registered verdict is "no effect detectable at this budget". The second seed (−0.003507) does not change this, because a robust label would need both seeds at or below −0.005.

**What the ablation establishes.** The dose–response is not monotone:

| Bigram channels | Δ |
|---|---|
| 0 / 64 (control) | 0 |
| 32 / 64 | −0.004058 (seed 1337) and −0.003507 (seed 1338) |
| 64 / 64 | −0.000993 |

With one seed per point, this supports only a weak statement: bigram rows did not replace current-token rows at this budget. Bigram-only PLE is the run closest to the control.

The knock-out shows that the trained models use the bigram channels:

- Zeroing them raises CE by +0.0222 (cand_s1337) and +0.0348 (ablation), several times the candidate's Δ.
- Reliance is not benefit. The network was trained with these inputs, so removing them is a distribution shift, not an estimate of what a model trained without them would lose.
- The all-layer increase is about 2.8 times the sum of the 18 single-layer increases (0.0222 vs 0.0079; ablation 0.0348 vs 0.0119; sums computed from the knock-out JSON files), so the information is spread redundantly across layers. No single layer costs more than +0.0015 (layer 0, global).

**Effect size against variability.** Three sources of variability matter:

1. **Candidate seeds:** the two differ by 0.000551, small next to Δ.
2. **Control seed:** the pre-registered design had only the supplied control, and the only estimate of its seed spread was the pilot pair, 0.001569 at 0.4B tokens. The exploratory second control seed, decided after the Step 4 results (Results, "Exploratory: a second control seed"), gives s_ctrl = |3.0056169480 − 3.0082439557| = 0.002627 nats per token at the full budget. By the description fixed before that run, **the candidate Deltas are comparable to the control seed spread.** Against the mean of the two controls, the candidates are at −0.0027 and −0.0022 and the ablation at +0.0003. One extra seed gives a single estimate of the spread, not its distribution.
3. **The 128 validation sequences:** the bootstrap interval of the overall Δ excludes zero for cand_s1337 ([−0.0071, −0.0011]), touches zero for cand_s1338 ([−0.0071, +0.0000]) and covers zero for the ablation.

These intervals resample sequences, not training runs. Calling them "significant" would ignore training-seed variability, which the second control seed shows to be of the same order as Δ.

The curves show a consistent small offset (candidates below the control at 68/74 and 67/74 points, decay-phase mean about −0.005). The 74 points use the same sequences along one trajectory, so they are strongly correlated and do not add up to independent evidence.

The design itself limits what could be confirmed. The pilot term of δ was 2 × 0.001569 = 0.0031, so the 0.005 floor set δ. The floor guards against a single pilot pair underestimating the full-budget noise; it was not derived from an expected effect size, and no power calculation was done. The experiment could therefore only confirm a gain larger than about 0.005 nats per token.

**Alternative explanations.**

| Possible cause | What we know |
|---|---|
| Data, batch geometry, precision and kernels | Identical (6/6 data hashes, the same stack). |
| Measurement | The control re-score matches the supplied value exactly on all our instances; per-token recomputations agree with the official CE within 0.0003. |
| Parameter budget | Prior hashed n-gram embeddings (Huang et al., 2025; Roy et al., 2022; the modded-nanogpt bigram hash table) add a new table on top of the model and report gains. We held the count fixed at 146,496,016, so our bigram rows replace half of the current-token PLE rows, and any gain must outweigh the lost current-token capacity. We did not replicate those setups (different models, data and budgets), so our result does not contradict them: it tests a stricter, parameter-neutral variant. |
| Tuning budget | Not neutral: every hyperparameter was tuned for the unmodified model, and the bigram table inherits the original PLE table's AdamW rate with no weight decay. A better-tuned candidate might differ; we did not test this. |
| Machine | Each run, and the supplied control, used a different RTX 3090 (drivers 580.105.08 to 615.71.09), with `torch.compile` autotuning; this is part of the seed and run-to-run spread above. |

**Representative failure cases.**

- **Unseen bigrams.** Bigrams absent from the count sample are the one bin where all three runs are worse than the control: +0.0105, +0.0069 and +0.0111; the ablation's interval excludes zero. An untrained bigram still hashes to a row trained for other pairs, so the model receives an unrelated vector; the ablation has no current-token fallback.
  - Caveat 1: counts come from 100M tokens of the pilot corpus (same source and preparation), about 3.3% of the training budget, so "unseen" means "rare".
  - Caveat 2: across 7 bins × 3 runs, some intervals excluding zero are expected by chance.
- **Collisions.** Top-N bigrams share rows as often as a uniform hash predicts (0.6269 vs 0.6321 for the top 32,768). The colliding vs non-colliding contrast does not replicate across seeds: −0.0104 vs +0.0004 for non-colliding vs colliding in cand_s1337, −0.0020 vs −0.0037 in cand_s1338. Collisions as the limiting factor are not established.
- **Benchmarks.** No difference exceeds noise (largest |z| = 1.7).

**Bottom line.** The bigram channels are used, but their net value at this budget, if any, is no larger than the seed-to-seed variation of the control: one extra control seed moved CE by 0.0026, against candidate Deltas of 0.0035 to 0.0041. Several full-budget seeds of both arms would be needed to separate the two.

## Cost and limitations

### Compute and cost of every attempted run

All numbers below come from the experiment ledger (proposal v0.2.3), the members' Step 3 and Step 4 reports, and the Step 4 and Step 5 summary emails. GPU-hours are training hours as logged; "about" marks values reported as approximate. Modal work ran entirely on the free monthly credit (billed USD 0); Vast.ai was prepaid and paid.

| Step | Run / item | Who | Hardware | GPU-hours | Cost (USD) | Notes |
|---|---|---|---|---:|---:|---|
| 3 | P0 pilot, control, seed 1337 | M1 | Modal A10 | 2.0 | about 2.38 | 1 resume, 150 updates replayed |
| 3 | P1 pilot, control, seed 1338 | M2 | Modal A10 | 1.9 | about 2.24 | no resume |
| 3 | P2 pilot, candidate 32/32 | M3 | Modal A10 | 1.9 | 2.21 | no resume |
| 3 | P3 pilot, ablation 0/64 | M4 | Modal A10 | 1.9 | 2.29 | no resume |
| 4 | cand_s1337 (primary) | M3 | Vast RTX 3090 | 10.8 | 3.60 | no resume |
| 4 | cand_s1338 (seed check) | M1 | Vast RTX 3090 | 10.2 | 3.61 | no resume |
| 4 | ablation_s1337 | M2 | Vast RTX 3090 | 11.1 | 5.20 | no resume; offer reliability 98.28%; instance idle about 8.3 h after training, before eval |
| 4 | control re-score + full benchmarks (no training) | M4 | Vast RTX 3090 | not metered (instance rented about 2.3 h) | 0.62 | |
| 4 | **Step 4 total** | | Vast RTX 3090 | **32.1** | **13.03** | training GPU-hours |
| 5 | per-token CE, knock-outs, bigram counts and bins | all | Modal A10 / CPU | not metered | about 0.33 | 0.017 + about 0.15 (coordinator tests) + 0.066 + 0.100 + 0 |
| 6 | control_s1338, exploratory extra control seed | M3 | Vast RTX 3090 | 17.6 | 4.92 | no resume; GPU power limit 200 W |
| – | control training (supplied v1.1.0) | instructor | RTX 3090 | 10.6 | – | supplied, not run or paid by us |

Totals of the runs we performed: 7.7 GPU-hours on Modal A10 (four pilots) and 49.7 training GPU-hours on RTX 3090 (three pre-registered full runs, 32.1, plus the exploratory control_s1338, 17.6), that is 57.4 GPU-hours, plus setup, data preparation and evaluation time that was not metered separately. Paid cost: USD 17.95 on Vast.ai (13.03 for Step 4 + 4.92 for control_s1338). Modal (free credit): about USD 9.12 for the four pilots (2.38 + 2.24 + 2.21 + 2.29) and about USD 0.33 for Step 5. Part of the Vast cost paid for idle time: the ablation instance sat idle for about 8.3 h after training and before evaluation, and M4's control instance for about 1.3 h before `collect`.

**Preprocessing.** The training corpus was rebuilt on Modal CPUs in Step 2 by four members (three full 3B corpora and four pilot corpora, all byte-identical) and again on every Step 4 instance (6/6 files equal to `baselines/3b/data.sha256`). Its cost is inside each member's small Modal total and each Vast total; it was not metered separately. M4's whole Modal usage for Steps 0–2, including two `gpu_check` runs, was USD 0.65 of credit. There is no teacher model and no inherited pretraining: every run starts from random initialization (inherited training tokens: 0).

**Interruptions and replay.**
- P0 was cancelled once (the local client went to standby) and resumed from its last checkpoint: 150 updates, that is 24,576,000 tokens, were replayed. The reported pilot CE is at step 2,440, 399,769,600 consumed tokens.
- No Step 4 training run was interrupted: each consumed exactly 2,999,910,400 tokens (18,310 updates).
- Step 2 data jobs: M1's full-corpus job was stopped twice (2026-11-25 and 2026-11-29) and not relaunched, as the rules allow; M3's first attempt stopped when the terminal was closed. These jobs produced no data that was used.
- Failed launches caused by the launcher bug ("Function has 2 dependencies but container got 3 object ids"; present before Modal launcher v3, fixed in v3) and one failed `gpu_check` of an early Step 1 test (M4: a test bug, fixed) are listed in the members' reports.

**Exploratory extra run (decided after Step 4).** A second control seed (`control_s1338`, ple_bigram_dim 0, seed 1338) was run by M3 on 2026-12-08/09 with the same code, data and schedule (Vast RTX 3090, USD 0.237/h, GPU power limit 200 W). It consumed 2,999,910,400 tokens with no resume; training took 17.61 h (median 49,853 tokens/s, against 81,538 on M3's Step 4 instance) and cost USD 4.92. Final CE 3.0056169480 nats per token; the supplied control re-scored to 3.0082439556717873 (+0.000000) on the same instance. A 31-second "instance offline" notice during training caused no restart. It is exploratory and does not change the pre-registered verdict.

### Omitted or limited checks

- No held-out test set: every number is a **development-set** result on the public `val_l2.bin` (first 128 × 2,048 = 262,144 targets).
- The control was **supplied** (v1.1.0, checkpoint SHA256 `c548e59d…905a`), not trained by us. We verified parity, not its training: its re-score on all five of our RTX 3090 instances (four in Step 4, one for control_s1338) is 3.0082439556717873, identical to the supplied value, and our harness reproduces its supplied benchmark scores.
- Time to target was not measured. Track A is a fixed-budget comparison; wall-clock time to target was not a pre-registered endpoint.
- Benchmarks were run once, zero-shot, on the final checkpoints only.

### Scope and limitations of the claims

1. **Control seed spread.** The pre-registered comparison uses one control (the supplied seed 1337). The exploratory second control seed gives s_ctrl = |3.0056169480 − 3.0082439557| = 0.002627 nats per token at the full budget (the pilot estimate was 0.001569 at 0.4B tokens). By the description fixed before that run (0.002 ≤ s_ctrl < 0.004), the candidate Deltas are comparable to the control seed spread. One extra seed gives a single estimate of the spread, not its distribution.
2. **One candidate seed pair.** The candidate seed spread at full budget is |3.004186 − 3.004737| = 0.000551 nats (two values, not a distribution).
3. **Pre-registered verdict.** Δ(cand_s1337) = −0.004058 nats per token, smaller than δ = 0.005 in size, so the primary result is **inconclusive** ("no effect detectable at this budget"). The "robust" label does not apply. All three runs are below the supplied control CE (the course target, 3.0082439557), but none meets the pre-registered rule CE ≤ CE(control) − δ = 3.0032439557.
4. **Correlated validations.** The 74 scheduled validations reuse the same 128 sequences and follow one training trajectory per run, so "below the control at 68 of 74 validations" is not 74 independent observations.
5. **Bootstrap intervals cover evaluation sampling only.** The Step 5 intervals resample the 128 validation sequences; they do not include training-seed variability.
6. **Bigram statistics come from a sample.** Frequencies and collisions are counted on the first 100,000,000 tokens of the pilot corpus `stage1_l2.bin` (9,863,287 distinct bigrams). A bigram "unseen" in this sample (6.58% of the validation positions) may occur elsewhere in the 3B-token training stream.
7. **Many subgroup comparisons.** The frequency bins (7 per run) and collision groups (6 per run) are exploratory. With 21 bin intervals at 95%, about one may exclude zero by chance.
8. **Hardware and nondeterminism.** Each run used a different rented RTX 3090 (and the control the instructor's), with `torch.compile` autotuning; run-to-run nondeterminism on identical seeds was not measured.

### One next experiment

The largest uncertainty is the **seed-to-seed spread at the full budget**: the one extra control seed moved the CE by 0.002627, comparable to the candidate Deltas, but a single pair cannot show the distribution. The next experiment is therefore more full-budget seeds of both arms (for example three controls and three candidates), so that the difference between arms can be compared with a measured spread rather than with one pair.

## Artifact index and references

All hashes are SHA256. "Team zip" means the Step 6 shared bundle `MiniPLE_step6_files.zip` (SHA256 `2648e4d9910da5383d9cf4f1dec17614d18aab1579d5022c7410c47c68b5a8e7`), which has its own `SHA256SUMS.txt`.

### Code and configuration

| Artifact | SHA256 | Location |
|---|---|---|
| Source release v1.0.2 | commit `ab78ea34b49edc000e8dc05128857ce6b036c721` | github.com/spindro/miniple-challenge |
| Supplied control release v1.1.0 | commit `9d61d150b88e394cb5d67ce49965136ca7e7f387` | same repository |
| Team patch `team_code_step1.patch` (= M1's Step 1 patch) | `abf6a593475bfdfc9ed384f23b14b84066f9dba83eb087f670d37d689b34da5f` | team email, Step 3 |
| Patched `model.py` | `16482846c838318be4c94a2dbe02121bc108479d1cd94309ac088e58b7400454` | v1.0.2 + patch |
| Patched `train.py` | `3dfe542abc72bdaf25489bc8b41371cb1a9c50ca9df2ddd5a08331de16b7e666` | v1.0.2 + patch |
| Patched `scripts/train.sh` | `b172b9c487628e15b076e2bdee3d70f1afa36c00ca068c75dc5645993758525b` | v1.0.2 + patch |
| Patched `inference.py` | `3c92d0df30ffbd71b110c0e939154e242f38eacb228cef8ee2aa92e1599860d8` | v1.0.2 + patch |
| Unchanged `attention_sinks.py` | `53fbc80c7a58d4a5777211abd736ed64be8ab0826abe17e93db44fa440c9d95d` | v1.0.2 |
| Unchanged `muon.py` | `1e97ad21b7f2473c1d753e683c027f2f452baf9820fb54d7681c643bf16e57d8` | v1.0.2 |
| Unchanged `sampled_softmax.py` | `9035028cd44ac39a2a94bcbec9f278f4c354b4725d4271033d250c3c086cb11e` | v1.0.2 |
| Modal launcher v5 (Step 3 pilots) | `7740af16d74a897acbaf1b5a1cb9411b6cfe6434adc386d352b30ff06d6ddc9c` | team email, Step 3 |
| Modal launcher v6 (Step 5) | `2c321220aee98a9dcbf3c3d70906700b253e6f8f313275f91015d9bb3719d434` | team email, Step 5 |
| `step5_tools.py` | `23a62f21fbd9a3816168a71282df8316f8494f8ae157dbe28c3bba658886015c` | team email, Step 5 |
| `vast_step4.sh` (Step 4) | `f62c5c9c0087dbdba1ad6cf2c5a17e71f69d43190c84a9ba32d9eba59ae32b27` | team email, Step 4 (M3 used v1 + manual `python3.12-dev`) |
| `vast_step4.sh` v3 with `control_s1338` | `d2b14b65a2fc1e9de0d29e861f5bf2a4fd95260c42c12bb30040d3f0f335f19c` | team email, Step 6 extra |
| Figure script `make_figures.py` | `820f2914aa635476e5c0ee235a6bb24021e48000795168a93fbc926c0038d497` | `step6_M4_figures.zip` |
| Proposal and ledger v0.2.3 | `ae83e3b28179c376360e7cf5e3c716ccecd6d2c3b8040860273a90a55218b0dd` | team zip |

### Data and evaluation inputs

| Artifact | SHA256 |
|---|---|
| Tokenizer `tokenizer.json` (frozen) | `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` |
| Validation `val_l2.bin` (frozen) | `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` |
| `stage1_l2.bin` (3B corpus) | `9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454` |
| `decay_l2.bin` | `138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007` |
| `decay_l3_qa.bin` | `1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c` |
| `decay_l3_style.bin` | `4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de` |
| `metadata.json` (3B corpus) | `ebaaf8dd3cceda671ac4641e030d2e99d12b481753e10fef10fd454dc05d028e` |
| Pilot corpus `pilot_400m`: `stage1_l2.bin`, `decay_l2.bin`, `decay_l3_qa.bin`, `decay_l3_style.bin`, `metadata.json` | `3319641f…dfa17`, `60c27a7a…4108c`, `07afd5b2…db0d`, `06b799c0…bab1`, `137c4e47…870e` |

The four 3B training streams equal the instructor's canonical manifest `baselines/3b/data.sha256` (v1.1.0) on every Step 4 instance. Sources: `openbmb/Ultra-FineWeb` (L2) at revision `02c85641e3d19a854be2e09139c25adaa9518063`; `openbmb/Ultra-FineWeb-L3` at revision `bc3b1ba986fcaef6871b9790a413b16267c2de0f`.

### Checkpoints (kept by their owners; not attached)

| Run | Final checkpoint SHA256 | Kept by |
|---|---|---|
| control (supplied v1.1.0, `baselines/3b/final_l3_mix.pt`) | `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a` | downloaded with `scripts/download_checkpoints.py --checkpoint 3b` |
| cand_s1337 | `9ebaa3cd5216506bf7c6eb1d6923ba2b25fa7953e45aa6fe999b5f27d6438a14` | M3; copy in M3's Modal volume `/ckpt/cand_s1337.pt` |
| cand_s1338 | `81e4b8fd1a0fa233f45590891a4a6dbef8977a2f6e9070e30cceb9bb2a27fcee` | M1; copy in M1's Modal volume `/ckpt/cand_s1338.pt` |
| ablation_s1337 | `79fb15d68a028ebe2a7e94178d74177c07ccdb0c386ead6352366abb24898319` | M2; copy in M2's Modal volume `/ckpt/ablation_s1337.pt` |
| control_s1338 (exploratory) | `3a74ec8c8d944721e0306422768ca21c92878fadd8daeb8afa90e46bf42f3f95` | M3's PC (1,407,273,735 bytes) |

Loading: `MiniPLEConfig.from_checkpoint(ckpt["model_config"])` on the patched code; `ple_bigram_dim` is stored in each checkpoint's `model_config`.

### Logs and results

| Artifact | SHA256 | Location |
|---|---|---|
| `metrics/control_supplied_v1.1.0.metrics.jsonl` | `f8950b3b17f5935892a2d73b8133a34c7f9a1b95b31179149ac577611173a768` | team zip |
| `metrics/cand_s1337.metrics.jsonl` | `2556afb5e96ca8f6abc08cc4e525354c8fd7efa0f2f275efecb6449d501069c1` | team zip |
| `metrics/cand_s1338.metrics.jsonl` | `bb8e6ac7abc1401d3b11d9f37d6dff8dd60c9bb7698a8e62a284040b4e43b9c5` | team zip |
| `metrics/ablation_s1337.metrics.jsonl` | `14506bff2f07364f49e3910d9c040614a559f2a447490b59a01935c9d8b27971` | team zip |
| `step4/step4_validation_curves.csv` | `d0d3c9c865c2c15ad59a9435648fa52a8bf1ed1c2163692537f80e90881a1c3b` | team zip |
| `step4/step4_benchmarks.csv` | `18783405ce68640f31671a16abd155674e60ae2c5315a7fb3b74896dffd0bcdb` | team zip |
| `step4_control.tar.gz` (control re-score, benchmarks, environment) | `8612520310a4016d927cd6238dc2d8012c509bed389c8d17c93149feb2babcac` | M4 Step 4 report |
| `step4_control_s1338.tar.gz` (exploratory control seed: logs, metrics, eval, benchmarks, environment) | `bbef86908f5fde27bb8b1fb27aa08dad68c97001d220815c7b029ffcbeffad17` | M3 Step 6 extra report |
| Step 4 tarballs of cand_s1337, cand_s1338, ablation_s1337 (train.log, metrics, eval, benchmarks, environment) | in each member's Step 4 report | M3, M1, M2 Step 4 reports |
| Pilot logs (`metrics.jsonl`, `train.log`) of P0–P3 | in each member's Step 3 report (P3: `1efa24f2…23ff`, `f4ea9886…b969`) | Step 3 reports |
| `step5_results/pertoken_control.json` / `.npy` | `5ad6c604…6203` / `91efcad4…5cc7c` | team zip / Step 5 emails |
| `step5_results/pertoken_cand_s1337.json` / `.npy` | `b8b2859c…af4b` / `17356197…5018` | team zip / Step 5 emails |
| `step5_results/pertoken_cand_s1338.json` / `.npy` | `113b913a…91e3` / `2884e573…9497` | team zip / Step 5 emails |
| `step5_results/pertoken_ablation_s1337.json` / `.npy` | `47964278…b616` / `a00a0170…2cf4` | team zip / Step 5 emails |
| `step5_results/bigrams.json` (content_sha256 `dbfbd5be…d1af4`) | `19189f24e04007065f3fccc01210d00fecf782ecc42872af52c6dfba68ac7b4b` | team zip |
| `step5_results/bins_cand_s1337.json` | `c89da188b68997cd64aae6cc65a55ae01429375ec8151d6f4ae1d4ba677dedea` | team zip |
| `step5_results/bins_cand_s1338.json` | `906a1c41234d5adf23e31203c29871081f9eda827d376ce270c7cf0da072330b` | team zip |
| `step5_results/bins_ablation_s1337.json` | `6eec76d1f7b5eb8889f1b6438d37fb21d97f9c5248e469e58524f8472ff05811` | team zip |
| `step5_results/collide.json` | `2b4d5823e67265dc73b3a38e205fd704d0faa436055027e03ba17c5da7444f96` | team zip |
| `step5_results/knockout_cand_s1337.json` | `01958932f501f994969f81bd73e13871e5d6dcda71e3d3ac931b9ae08ac11563` | team zip |
| `step5_results/knockout_ablation_s1337.json` | `620093acff0bbda3a60689967d4c6ba1862858d23c6824d7f2596886e63d218b` | team zip |

### Figures and tables (`step6_M4_figures.zip`, SHA256 `30349e285739f4bed24c9da7a2ac99bb52b9b669207b7cb6e02fe268f99459e2`)

| Item | PNG SHA256 | Content |
|---|---|---|
| Figure 1 | `ee5af35a…bd314` | validation CE vs training tokens, four models |
| Figure 2 | `78319286…92b6` | Δ vs control with the ±δ band and stage boundaries |
| Table 3 | `428ab18d…eccb` | zero-shot benchmarks with stderr, difference and z |
| Table 4 | `f7a4dec3…067f` | compute cost |
| Figure 5 | `de95480d…3c26` | Δ per bigram-frequency bin with 95% bootstrap intervals |
| Figure 6 | `d85b8a70…5efc` | knock-out CE increase per layer |
| Figure 7 | `8c6a2a4f…c9ab` | training objective vs tokens by softmax candidate count (diagnostic only) |

Every file in the zip (PNG, PDF, CSV, MD and the plotted data) is listed with its full SHA256 in the zip's `SHA256SUMS.txt`. PDF hashes change on every regeneration (embedded creation date); the plotted values do not.

### References

- MiniPLE challenge handout, v1.0.2 (commit `ab78ea34…`) and v1.1.0 (commit `9d61d150…`): `README.md`, `docs/PROTOCOL.md`, `docs/TRACKS.md`, `docs/CODE_GUIDE.md`.
- Huang et al., 2025, *Over-Tokenized Transformer: Vocabulary is Generally Worth Scaling*, ICML 2025, arXiv:2501.16975 (hashed n-gram input embeddings).
- Roy et al., 2022, *N-Grammer: Augmenting Transformers with Latent n-grams*, arXiv:2207.06366.
- KellerJordan/modded-nanogpt, hashed bigram embedding table (record "Bigram Hash Embedding", PR #201, 2026-01-19), commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71`.
- Original PLE design: the "Gemma-4-inspired" `PLEInjection` in `model.py` (v1.0.2).
- Knuth multiplicative hashing (constant 2654435761) for the bigram row index.
