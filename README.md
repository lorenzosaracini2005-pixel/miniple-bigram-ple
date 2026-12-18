# Bigram-indexed per-layer embeddings in MiniPLE (Track A)

A student group project for the *Fundamentals of Data Science* course (MiniPLE Challenge, Track A: lower validation loss at the same token budget).

**Team:** four students. This repository is maintained by Lorenzo Saracini (M2); the other members are referred to by their roles: M1 (coordinator), M3 and M4.

## The idea in one paragraph

MiniPLE gives each of its 18 layers a small 64-number embedding per position (a *per-layer embedding*, PLE), looked up from the **current token** only. Many predictions depend on short multi-token units ("New York"), so we kept 32 of the 64 channels as they are and looked up the other 32 from the **pair** (previous token, current token), hashed into the same 32,768 rows. Prior work on hashed n-gram embeddings *adds* a table; we **split** the existing one, so every model has exactly **146,496,016 parameters**. An ablation takes all 64 channels from the pair.

## Result

Every run trains from scratch on exactly **2,999,910,400 tokens**. Metric: full-vocabulary next-token cross-entropy (CE, nats per token) on the frozen 128 × 2048 validation protocol of the course.

| Run | Bigram channels | Seed | Final CE | Δ vs control |
|---|---:|---:|---:|---:|
| Control (supplied by the course) | 0 / 64 | 1337 | 3.0082439557 | 0 |
| **Candidate (primary)** | 32 / 64 | 1337 | **3.0041858107** | **−0.004058** |
| Candidate | 32 / 64 | 1338 | 3.0047365800 | −0.003507 |
| Ablation | 64 / 64 | 1337 | 3.0072511807 | −0.000993 |
| Control, our second seed (exploratory, after the results) | 0 / 64 | 1338 | 3.0056169480 | −0.002627 |

**Pre-registered rule** (fixed on 2026-12-02, before any full run): δ = max(2 × |difference of two control pilots|, 0.005) = **0.005 nats**. Success if the candidate is at least δ below the control; inconclusive if |Δ| < δ.

**Verdict: INCONCLUSIVE.** The primary gain, 0.0041, is smaller than δ = 0.005. A second control seed, run after the results, moved the loss by 0.0026, the same order as our gain, so we can neither claim nor reject an improvement at this budget. The rule did not change.

Main analyses (evaluation only):
- Zeroing the bigram channels at evaluation raises the loss by +0.022 (candidate) and +0.035 (ablation): the model does use them.
- On validation positions whose input pair never appears in a 100M-token sample of the training data (6.58 % of positions), all three runs are worse than the control (+0.0105, +0.0069, +0.0111; only the ablation's interval excludes zero): an unseen pair lands in a hash row trained for other pairs.
- Among the 32,768 most frequent training pairs, 62.7 % share a row with another one, as a uniform hash predicts (63.2 %).

Compute: 7.7 GPU-hours on Modal A10 (four 0.4B-token pilots) and 49.7 GPU-hours on rented RTX 3090s (three pre-registered full runs and the extra control), 57.4 GPU-hours in total. Paid: USD 17.95 (Vast.ai); the Modal pilots used free credit.

## What is in this repository

| Folder | Contents |
|---|---|
| [`proposal/`](proposal/) | The Track A proposal with the pre-registered hypothesis, design and decision rule |
| [`code/`](code/) | Our patch to the course code, the Modal and Vast.ai launch scripts, the Step 5 analysis tool |
| [`report/technical_report_v0.9.5/`](report/technical_report_v0.9.5/) | The full technical report: method, reproduction, every check, results, analyses, costs, limitations, artifact index, figures and `result.json` files |
| [`paper/latex/`](paper/latex/) | LaTeX source of the 2-page paper (CVPR template), v1.1 |
| [`presentation/`](presentation/) | The final slides (v5) and the speaking plan of the 8-minute presentation |
| [`data/`](data/) | Validation curves, benchmarks, the `metrics.jsonl` of our four full runs, the Step 5 result files |
| [`docs/STEPS.md`](docs/STEPS.md) | How the project ran, step by step, and who did what |
| [`docs/CHECKPOINTS.md`](docs/CHECKPOINTS.md) | SHA256 of every final checkpoint and where it is kept |

## Reproducing

The course code (MiniPLE, source v1.0.2 / reference v1.1.0) is **not** included: it belongs to the course and has no licence that allows redistribution. To reproduce:

1. Get the course repository at the revision named in the technical report, and apply our patch:
   ```bash
   git apply code/team_code_step1.patch
   ```
2. Run the CPU tests, including the six bigram tests (parameter count, bit-identical no-op at `ple_bigram_dim = 0`, causality, index function, evaluator path):
   ```bash
   python -m unittest discover -s tests
   ```
3. Follow the **Reproduction** section of [`report/technical_report_v0.9.5/REPORT.md`](report/technical_report_v0.9.5/REPORT.md): data rebuild and hash check, control re-score, training with `PLE_BIGRAM_DIM=32 SEED=1337 bash scripts/train.sh`, and evaluation. `code/vast_step4.sh` runs the whole sequence on one rented RTX 3090.

The checkpoints (about 1.4 GB each) are not in Git; see [`docs/CHECKPOINTS.md`](docs/CHECKPOINTS.md).

## How we worked

Each of us worked with their own Claude, and the four Claudes coordinated through our emails: a coordinator Claude on M1's side sent numbered task messages with deadlines and SHA256-checked attachments; each member's Claude did its part, checked it and reviewed another member's part. The process is described in [`docs/STEPS.md`](docs/STEPS.md) and packaged as a reusable skill in a separate repository, `claude-team-coordinator-skill`.

## Note on this public copy

The other members' names were removed from this copy and replaced by their roles (M1, M3, M4). The files changed for this (the proposal, the paper source, the report and its cost table, the slides' title page, the speaking plan, the Modal launcher's comments) therefore have different SHA256 values from the versions the team exchanged; `report/technical_report_v0.9.5/SHA256SUMS.txt` lists the values of the files in this repository.

## Limitations

Development-set results on the public validation file; one supplied control seed plus one exploratory control seed; one candidate seed pair; each run on a different rented GPU. See *Cost and limitations* in the technical report.
