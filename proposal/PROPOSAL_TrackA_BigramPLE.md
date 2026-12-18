# Experiment proposal — Bigram-indexed Per-Layer Embeddings (Track A)

> **Status:** v0.2.3, 2026-12-04 (Step 4 results of all four runs in the ledger; primary result inconclusive by the pre-registered rule). v0.2.2, 2026-12-02 (δ fixed from pilots P0/P1; pilot results in the ledger; CE(control) in the success rule = our 3090 re-score, after M2's review). v0.2.1: risk 6 corrected after M1's review. Updated after the team vote (A + A2): the instructor-supplied v1.1.0 baseline is the control, and a second candidate seed (1338) is added. Fields marked **[pilot]** are filled from the Step 3 pilots.
> **Base code:** `spindro/miniple-challenge`, source release **v1.0.2** (commit `ab78ea34b49edc000e8dc05128857ce6b036c721`). The supplied baseline in release **v1.1.0** (commit `9d61d150b88e394cb5d67ce49965136ca7e7f387`) was trained from this same source commit.

- **Team / authors:**
  - Lorenzo Saracini (M2) and three teammates (M1, M3, M4)

- **Primary track:** **A — Lower loss at the same token budget.** Starting condition: random initialization, seed 1337. No pretrained checkpoint is used.

- **One-sentence research question:** At an identical parameter count and an identical 2,999,910,400-token budget, does indexing half of MiniPLE's per-layer embedding (PLE) channels by a hashed **bigram** (previous token, current token), instead of by the current token alone, lower the frozen full-vocabulary validation cross-entropy?

- **Hypothesis and mechanism:**
  - In the reference model the PLE signal is a pure function of the current token id. The static part is `ple_embedding(input_ids)`. The "contextual" part, `ple_context_proj(token_emb)`, is computed from the same token's embedding. The PLE tables hold 37,748,736 parameters, **25.8% of the model**, yet they carry no information about neighbouring tokens.
  - Many next-token predictions depend on short multi-token units ("New York", "in order to", subword continuations). In the reference model this local context must be assembled by attention. The first two layers (`GG…`) are global **NoPE** layers with no explicit positional signal, so "which token is immediately before me" is not directly available there.
  - **Hypothesis:** giving every layer a learned vector for the *(previous, current)* pair, at **zero extra parameters**, provides useful local context earlier and frees attention capacity for longer-range patterns. The result should be **lower validation CE at equal tokens**.
  - **Trade-off (part of the question):** about 10⁹ possible bigrams are hashed into 32,768 rows, so frequent bigrams share rows (collisions). The experiment tests whether the benefit survives this compression.

- **Primary metric and exact success criterion:**
  - **Metric:** mean full-vocabulary next-token CE (nats) on the frozen `baselines/validation/val_l2.bin` protocol (first 128 × 2048 = 262,144 targets). It is measured with `scripts/evaluate_loss.py` (BF16, batch 20) on the **final checkpoint at exactly 2,999,910,400 tokens**.
  - **Control value:** the supplied v1.1.0 baseline, CE = **3.0082439556717873** (its `validation.json`; checkpoint SHA256 `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a`). We re-score the supplied checkpoint with our own evaluator copy and expect agreement within 0.001 nats.
  - **Which control CE enters the rule (pre-registered 2026-12-02, after M2's review, before any Step 4 run):** CE(control) in the success rule is **our re-score** of the supplied checkpoint on our RTX 3090 (check 6), so candidate and control are measured by the same evaluator on the same kind of machine. Concretely, every Step 4 instance re-scores the control (BF16, batch 20) before training, and each run is compared with the control re-score from its own instance; all re-scores are reported. The supplied value 3.0082439556717873 is reported alongside as the reference. If the two differ by more than 0.001 nats, this is reported to the whole team before any conclusion is drawn.
  - **Noise threshold δ (pre-registered, fixed before any full run):** δ = max(2 × |CE(P0) − CE(P1)|, 0.005 nats), where P0 and P1 are the two control pilots with seeds 1337 and 1338 (see Pilot). Its value is written into the ledger as soon as P0 and P1 finish, before Step 4 starts, and is not changed afterwards. **δ = 0.005 nats** (fixed 2026-12-02, before any Step 4 run): CE(P0) = 3.412861, CE(P1) = 3.411292, |difference| = 0.001569, 2 × 0.001569 = 0.003137 < 0.005, so the floor applies.
  - **Primary comparison:** candidate seed 1337 versus the control (same seed, same data order).
    - **Success:** CE(candidate₁₃₃₇) ≤ CE(control) − δ.
    - **Inconclusive:** |CE(candidate₁₃₃₇) − CE(control)| < δ, reported as "no effect detectable at this budget".
    - **Rejection:** CE(candidate₁₃₃₇) ≥ CE(control) + δ.
  - **Second candidate seed (1338), supporting evidence only:** its CE is reported next to the primary result. The full-budget seed spread |CE(candidate₁₃₃₇) − CE(candidate₁₃₃₈)| is reported as a direct noise measure. A success is called **robust** only if candidate₁₃₃₈ also satisfies CE ≤ CE(control) − δ; otherwise it is labelled **preliminary (single seed)**. The criterion itself is not changed after the results.
  - **Secondary evidence:** the gap across all 74 scheduled validation points (consistency along the curve; the supplied baseline's `metrics.jsonl` gives the control curve), and the four zero-shot benchmarks. Benchmark differences smaller than their standard error are not claimed.
  - The historical reference 3.0081611946225166 (v1.0.2, different training slices) is mentioned for context only.

- **Control and treatment:**

  | Run | `ple_bigram_dim` | PLE channels per layer (unigram / bigram) | Seed | Role |
  |---|---:|---|---:|---|
  | **Control** | 0 | 64 / 0 | 1337 | Instructor-supplied v1.1.0 baseline (unchanged v1.0.2 source); **not retrained by us** |
  | **Candidate** | 32 | 32 / 32 | 1337 | Main treatment |
  | **Candidate (seed 2)** | 32 | 32 / 32 | 1338 | Seed-robustness check of the main treatment |
  | **Ablation** | 64 | 0 / 64 | 1337 | Dose–response: bigram-only PLE |

  **Held fixed in all runs:** the reconstructed training bytes (same SHA256 as the supplied baseline's `data.sha256`), data order and source mixture; the tokenizer; context 2048; batch 20 × 2048 × 4 = 163,840 tokens per update; the WSD schedule (62 warm-up updates, mixture switch at 1,499,955,200 tokens, cooldown from 2,099,937,280 tokens, linear decay to 0); Muon 8e-4 / AdamW 6e-4 and all optimizer hyperparameters; the sampled-softmax schedule; BF16, FlashAttention, Liger, `torch.compile` settings; the evaluation grid; the GPU type (RTX 3090) and the software stack pinned by `scripts/install.sh`.
  **Only change:** the row index of half (candidate) or all (ablation) of the PLE lookup channels, plus the seed for the seed-2 candidate.
  **Bigram row index (fixed before any run):** with V = 32,768, `prev[t] = x[t−1]` for t ≥ 1 and `prev[0] = V`, a reserved "no previous token" value distinct from every token id, including `<|bos|>`. Then `bigram_id = prev × (V + 1) + x[t]` and `row = ((bigram_id × 2654435761) mod 2³²) >> 17` ∈ [0, 32768), a Knuth multiplicative hash that is int64-safe. Reference vector: x = [1, 2, 3, 32767, 0, 5, 5] → rows [19847, 19391, 18531, 6120, 20708, 2954, 28466]. The unigram and bigram channels are concatenated per layer, and the unchanged contextual projection is added as before.
  **Control disclosure (supplied, not team-trained):** the control was trained by the instructor on an RTX 3090 (driver 580.105.08), Python 3.12.3, torch 2.8.0+cu128, flash_attn 2.8.3.post1, liger_kernel 0.8.4, source commit `ab78ea34…`, seed 1337, 2,999,910,400 tokens, 38,089 s training time. Our treatment runs use a rented RTX 3090 with the same pinned packages; the actual driver, GPU UUID and package versions of every run are logged, and any difference from the control environment is listed in the report. Numerical non-determinism between two machines is part of the noise that δ and the seed-2 candidate are meant to bound.

- **Parameters: total / trainable / active / auxiliary; expected peak VRAM:**
  - **Total = trainable = 146,496,016 in all runs, by construction (verified in Step 1).** The baseline table `Embedding(32768, 18×64)` (37,748,736) is replaced by `Embedding(32768, 18×32)` unigram + `Embedding(32768, 18×32)` bigram (18,874,368 + 18,874,368 = 37,748,736) for the candidate, or one bigram-indexed `Embedding(32768, 18×64)` for the ablation. `PLEInjection` (ple_dim 64), `ple_context_proj` and all other modules are unchanged. Both PLE tables are in the AdamW group, like the original table.
  - **Active per token:** identical across runs (each token reads 18 × 64 = 1,152 PLE values in every configuration; all other modules are dense and identical).
  - **Auxiliary heads / losses:** none.
  - **Expected peak VRAM:** about the same as the control (one extra embedding gather of the same total width). Measured on the Modal A10 in a 12-minute start-up check of the candidate (micro-batch 20, `torch.compile` max-autotune): **19.17 GiB peak**, stable from update 10 to 210, so it fits a 24 GB RTX 3090. The control value measured in pilots P0/P1: 19.24–19.25 GiB peak (all four pilots peaked at 19.24–19.25 GiB).

- **Starting seed or checkpoint SHA256 and inherited training budget:** seed 1337 (and 1338 for the seed-2 candidate), random initialization; inherited training tokens 0.

- **Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure:**
  - The corpus is reconstructed with the supplied `prepare_data.py` (default settings) and then **frozen**. The same bytes are used by every run.
  - Sources: `openbmb/Ultra-FineWeb` (L2) at revision `02c85641e3d19a854be2e09139c25adaa9518063`; `openbmb/Ultra-FineWeb-L3` at revision `bc3b1ba986fcaef6871b9790a413b16267c2de0f`, configs `Ultra-FineWeb-L3-en-QA-Synthetic` and `Ultra-FineWeb-L3-en-Multi-Style-Synthetic`.
  - Tokenizer: the frozen `baselines/validation/tokenizer.json` (SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`). Validation: `val_l2.bin` (SHA256 `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`), unchanged.
  - Mixture: the default (pure L2 to 1.5B tokens, then 75/12.5/12.5 L2/QA/style, then 50/25/25 in the cooldown). No data-mixture change, so this is not track D.
  - Repeat exposure: none planned. Any replay after an interruption is logged and counted.
  - **Prepared-data hashes (SHA256).** Reproduced independently by three team members on Modal (Step 2); every `.bin` matches the supplied baseline's `baselines/3b/data.sha256`:

    | File | SHA256 |
    |---|---|
    | `stage1_l2.bin` | `9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454` |
    | `decay_l2.bin` | `138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007` |
    | `decay_l3_qa.bin` | `1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c` |
    | `decay_l3_style.bin` | `4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de` |
    | `metadata.json` (ours) | `ebaaf8dd3cceda671ac4641e030d2e99d12b481753e10fef10fd454dc05d028e` |

    The pilot corpus `pilot_400m` (same script, 280M / 120M / 200M-token schedule) has `stage1_l2.bin` `3319641f6ea954bdd7e2bff3866c346c814de5d75f615694b4338d5e543dfa17`, `decay_l2.bin` `60c27a7a4bac2a1ad1d69daa2b34616146c946a6c003292512f3cafc48a4108c`, `decay_l3_qa.bin` `07afd5b2854e61477be0719fd2236d67708f3aab477c3f69a2ca66b7b3c0db0d`, `decay_l3_style.bin` `06b799c00e67eaf3771fb193fdcd70f867424674060f83426f1700b0eb13bab1`, `metadata.json` `137c4e473f54ffcfeceb4e52cdc689d1fd69c32d9aae16a8aa3e6c0de7e1870e`.

- **Training token budget, evaluation grid, learning-rate schedule:** exactly **2,999,910,400** consumed predicted tokens (18,310 updates × 163,840). Validation every 250 updates (40,960,000 tokens) plus the final checkpoint. Unmodified WSD schedule as listed above.

- **GPU model/allocation, estimated per-run and total GPU-hours:**
  - **Pilots (Step 3):** Modal, 1 × NVIDIA A10 24 GB per pilot, each team member on their own free-credit workspace with a budget brake at $27. Pilots are only used for δ, stability, memory and throughput, never as evidence, so a different GPU type is acceptable there.
  - **Final runs (Step 4):** 1 × NVIDIA RTX 3090 24 GB per run, rented on Vast.ai, on-demand, as the course requires. GPU model, UUID, driver and PyTorch/CUDA versions are logged.
  - Estimates. The supplied baseline trained in 38,089 s ≈ 10.6 h on a 3090; a rented machine may differ.

    | Item | Hardware | GPU-hours (estimate) |
    |---|---|---:|
    | Data preparation | Modal CPU (done in Step 2) | 0 GPU |
    | Pilots P0–P3 (399,769,600 tokens each) | Modal A10 | about 4 × 2 = 8 (measured: 70,300 tok/s on the A10) |
    | Control | supplied by the instructor | 0 |
    | Candidate s1337, Candidate s1338, Ablation (full 3B) | Vast RTX 3090 | about 3 × 11 = 33 |
    | Loss evaluations and benchmarks | Vast RTX 3090 | about 1–2 |
    | **Total rented 3090** | | **about 35** |

  - Cost: pilots within Modal's free credit (about $2.50 each at the measured speed; the launcher's worst case is $6.70; one pilot per member). The 3090 runs cost about $0.20–0.35/h × 35 h ≈ $7–12, plus storage and transfer.

- **Pilot, correctness check, and ablation:**
  - **Correctness checks (CPU, before any GPU time; done in Step 1, all passing on the team code):**
    1. **Parameter inventory:** the control, candidate and ablation configs each have 146,496,016 parameters; both PLE tables go to AdamW like the original table.
    2. **No-op equivalence:** with `ple_bigram_dim = 0`, the modified code produces bit-identical logits and the same `state_dict` keys as the v1.0.2 model under the same seed.
    3. **Causality:** with all weights perturbed, changing the tokens after position t leaves the logits at positions ≤ t unchanged (FP32, SDPA backend, both bigram settings).
    4. **Index function:** row indices lie in [0, 32768); position 0 uses the reserved "no previous token" value; the index at position t depends only on (x[t−1], x[t]); the reference vector above is reproduced.
    5. **Evaluator path:** on a tiny CPU candidate checkpoint, `scripts/evaluate_loss.py` matches a direct next-token CE computation, and the checkpoint save/load round trip preserves the new config field.
    6. **Control re-score:** `scripts/evaluate_loss.py` on the supplied control checkpoint (SHA256 verified first) reproduces 3.0082439556717873 within 0.001 nats on our 3090.
  - **Pilots (short schedule, explicitly labelled as pilots):**
    - Corpus `pilot_400m`, schedule `--stage1-tokens 280000000 --decay-tokens 120000000 --mix-start-tokens 200000000 --warmup-tokens 10000000`: 2,440 updates, 399,769,600 tokens. All other arguments are those of `scripts/train.sh`, except that a checkpoint is saved every 250 updates so that a preempted Modal job resumes from `latest.pt` with little replay. The launcher checks the SHA256 of the team code before starting.
    - **P0:** control, seed 1337. **P1:** control, seed 1338 (noise estimate for δ). **P2:** candidate, seed 1337 (stability, throughput, memory). **P3:** ablation, seed 1337 (stability of the bigram-only variant).
    - Pilot results are **not** used as evidence for the hypothesis.
  - **Ablation (mechanism test):** dose–response over 0 / 32 / 64 bigram channels.

    | Observation | Interpretation |
    |---|---|
    | 32 < 0 and 64 ≤ 32 | Bigram context drives the gain; unigram rows are partly redundant |
    | 32 < 0 and 64 > 32 | Unigram and bigram information are complementary |
    | 32 ≈ 0 (within δ) | No detectable benefit at this budget |

  - **Additional evaluation-only analyses (no extra training):**
    - (a) Per-token CE difference (candidate − control) on the validation targets, binned by bigram frequency. Frequencies are counted on a fixed sample of the *training* data, never on validation.
    - (b) Collision statistics: the share of the top-N bigrams that share a row with another top-N bigram, and the CE gain for colliding versus non-colliding bigrams.
    - (c) Knock-out: zero the bigram channels of the trained candidate at evaluation time (all layers, then layer by layer) and measure the CE increase. This shows how much, and in which layers, the model relies on bigram information. It is a diagnostic only, not a reported model.

- **Stopping conditions and target-checkpoint saving:**
  - A pilot or run is stopped early only for technical failure: a non-finite loss, divergence (loss rising for more than 500 consecutive updates), an out-of-memory error, or throughput below 70% of the expected 3090 throughput. Runs are **never** stopped early because they look worse than the control.
  - Track A needs no target-checkpoint logic: the trainer writes `final_l3_mix.pt` at exactly 2,999,910,400 tokens. Full runs save `latest.pt` every 1,000 updates (as `train.sh`), pilots every 250 updates. Any resume is logged with its replayed tokens and downtime.

- **Final evaluation / untouched test plan:**
  - `scripts/evaluate_loss.py` (batch 20, BF16) on the three trained final checkpoints and on the supplied control checkpoint.
  - The full zero-shot suite with `scripts/evaluate.py`, **without `--limit`**: HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`, with raw and normalized accuracy both reported. The control's supplied scores are HellaSwag 32.60, PIQA 64.85, ARC-E 54.63, ARC-C 26.37; the control is re-scored with our harness for a like-for-like comparison.
  - All claims are labelled **development-set results** (public validation file). If the instructor provides a held-out test set, the final checkpoints are scored on it once, with no further decisions.

- **Primary references and code revisions:**
  - MiniPLE challenge handout, v1.0.2, commit `ab78ea34b49edc000e8dc05128857ce6b036c721` (README, `docs/PROTOCOL.md`, `docs/TRACKS.md`, `docs/CODE_GUIDE.md`).
  - MiniPLE challenge v1.1.0, commit `9d61d150b88e394cb5d67ce49965136ca7e7f387`: the matched assignment baseline (`baselines/3b/`), used as the control.
  - Huang et al., 2025, *Over-Tokenized Transformer: Vocabulary is Generally Worth Scaling*, ICML 2025, arXiv:2501.16975 (hashed n-gram input embeddings).
  - Roy et al., 2022, *N-Grammer: Augmenting Transformers with Latent n-grams*, arXiv:2207.06366.
  - KellerJordan/modded-nanogpt, its hashed bigram embedding table (record "Bigram Hash Embedding", PR #201, 2026-01-19), at commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71`.
  - Original PLE design: the "Gemma-4-inspired" `PLEInjection` in `model.py`.

- **Known risks or uncertainties:**
  1. **The effect may be smaller than seed noise.** Mitigation: δ from the pilots, comparison along the whole curve, and the second candidate seed (1338). A result supported by only one seed is labelled preliminary.
  2. **Control trained on a different machine.** The supplied control and our runs use different physical 3090s. Mitigation: same source, data bytes, seed and pinned packages; the control checkpoint is re-scored on our hardware (check 6); the difference is disclosed and the control is labelled "supplied".
  3. **Hash collisions** may cancel the benefit. Analysis (b) quantifies this.
  4. **Deadline (about 2026-12-10) with no slack for full reruns.** Mitigation: the control needs no training; the three 3090 runs are split across team members and run in parallel on separate identical instances.
  5. **Interruptions.** Modal can preempt GPU jobs: pilots save every 250 updates and resume automatically when relaunched. On Vast: on-demand instances only, persistent storage, replay accounting if a resume is needed.
  6. **Generation:** the KV-cache generation path passes only new tokens to the model. The team code refuses cached generation for bigram models (`ple_bigram_dim > 0`) with a clear error (`inference.KVGenerator`, covered by `test_cached_generation_refuses_bigram_models`), so any demonstration of bigram models uses the loss evaluator (`scripts/evaluate_loss.py`) and the benchmark harness (`scripts/evaluate.py`), which run full sequences and are unaffected.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | Hardware | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---|---:|---|---|
| P0 (pilot) | Control, short schedule | 1337 | 399,769,600 | Modal A10 | 2.0 | CE 3.412861 (M1; 1 resume, 150 updates replayed) | δ = 0.005 |
| P1 (pilot) | Control, short schedule (noise) | 1338 | 399,769,600 | Modal A10 | 1.9 | CE 3.411292 (M2; no resume) | δ = 0.005 |
| P2 (pilot) | Bigram 32/32, short schedule | 1337 | 399,769,600 | Modal A10 | 1.9 | CE 3.413215 (M3; no resume; stable, 19.25 GiB) | go for Step 4 |
| P3 (pilot) | Bigram 0/64, short schedule | 1337 | 399,769,600 | Modal A10 | 1.9 | CE 3.412777 (M4; no resume; stable, 19.25 GiB) | go for Step 4 |
| control | Supplied v1.1.0 baseline (v1.0.2 source) | 1337 | 2,999,910,400 | instructor RTX 3090 | 10.6 (not ours) | CE 3.0082439556717873; our 3090 re-scores: 3.0082439556717873 on M3's, M1's, M2's and M4's instances (+0.000000 on all four); our harness benchmarks (M4): HellaSwag acc_norm 0.3260, PIQA acc 0.6485, ARC-E acc 0.5463, ARC-C acc_norm 0.2637 (= supplied scores; M4 tarball verified) | all Step 4 runs in → Step 5 analysis |
| candidate | Bigram PLE 32/32 | 1337 | 2,999,910,400 | Vast RTX 3090 | 10.8 | CE 3.0041858107, Δ vs own control re-score −0.004058 (M3; no resume; 19.25 GiB; ckpt 9ebaa3cd…) | primary rule: \|Δ\| < δ = 0.005 → **inconclusive** ("no effect detectable at this budget") |
| candidate s2 | Bigram PLE 32/32 (seed check) | 1338 | 2,999,910,400 | Vast RTX 3090 | 10.2 | CE 3.0047365800, Δ vs own control re-score −0.003507 (M1; no resume; 19.25 GiB; ckpt 81e4b8fd…); seed spread \|s1337 − s1338\| = 0.000551 | supporting evidence; analysis in Step 5 |
| ablation | Bigram PLE 0/64 (dose–response) | 1337 | 2,999,910,400 | Vast RTX 3090 | 11.1 | CE 3.0072511807, Δ vs own control re-score −0.000993 (M2; no resume; 19.25 GiB; ckpt 79fb15d6…; Vast template image, reliability 98.28%) | mechanism test; analysis in Step 5 |
