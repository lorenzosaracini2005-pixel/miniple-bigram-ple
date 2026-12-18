# How the project ran

M1 = coordinator, M2 = Lorenzo Saracini, M3 and M4 = the other two members.

Every step followed the same cycle: the coordinator's Claude sent a numbered task message with deadlines and SHA256 of the attachments; each member's Claude did its part, checked it, and drafted a reply that the member read and sent; at least one other member reviewed every result; corrections were applied in a new version and credited.

| Step | What | Who | Output |
|---|---|---|---|
| 0 | Setup: course starter checks, Modal smoke test, rebuild of the frozen validation stream | everyone | smoke logs, validation hashes |
| 1 | Implementation of the bigram-indexed PLE, with six tests: parameter count, bit-identical no-op at `ple_bigram_dim = 0`, causality, index function, evaluator path, and cached generation refusing bigram models. M1's patch became the team code | everyone | `code/team_code_step1.patch` |
| 2 | Data preparation: the 3B-token training corpus and a 400M-token pilot corpus, checked against the course hashes | everyone | data hash lists |
| 3 | Four pilots on Modal A10, 0.4B tokens each: control seed 1337 (M1), control seed 1338 (M2), candidate (M3), ablation (M4). The two controls differed by 0.001569, so the floor gave δ = 0.005; rule fixed on 2026-12-02 | M1–M4 | control pilots: 3.412861 and 3.411292 |
| 4 | Three pre-registered full runs on rented RTX 3090s (Vast.ai), 2,999,910,400 tokens each: candidate seed 1337 (M3, 10.8 h), candidate seed 1338 (M1, 10.2 h), ablation (M2, 11.1 h). Control re-score and zero-shot benchmarks (M4). The supplied control re-scored to exactly 3.0082439557 on every RTX 3090 | M1–M4 | final CE, benchmarks, `result.json` |
| 5 | Evaluation-only analyses on Modal A10: per-token CE, Δ by training frequency of the input bigram with bootstrap intervals, hash collisions, per-layer knock-out | M1–M4 | `data/step5_results/` |
| 6 | Exploratory second control seed (M3, 17.6 h, decided after the Step 4 results); merged technical report v0.9 → v0.9.5 after review by all four; each member's reproduction section and `result.json` | M1–M4 | `report/technical_report_v0.9.5/` |
| Paper | 2-page paper in the CVPR template, v1.0 → v1.1 after review | M1 (draft), all (review) | `paper/latex/` |
| Presentation | 9 slides, 8 minutes, 2 minutes each: idea (M1), fair test and what we ran (M2), results and noise (M3), reproducible evaluation, failure case and conclusion (M4). Slides v1 → v5 after the speakers' changes | M1 (deck), all | `presentation/` |

## Corrections found by review (examples)

- A Step 5 cost was 0.081 in a result file and 0.100 in the email; reconciled to 0.100 (all Step 5 Modal jobs) before sending.
- "The only pip difference" between two environments was true only for the training environment; M3 found two more differences in the evaluation environment, and the report was corrected.
- "Identical on every machine" → "on all five RTX 3090s": on the Modal A10 the control re-scored to 3.0081915.
- Slides 3–4 were reordered to follow the speaker's order; the note "the rule did not change" moved to slide 4.
- Slide 6 gained the curve of the second control seed, so that the noise is visible next to the candidates.
