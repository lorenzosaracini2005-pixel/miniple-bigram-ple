| Step | Item | Member | Hardware | GPU-hours | Cost | Note |
|---|---|---|---|---|---|---|
| 3 | P0 pilot, control, seed 1337 | M1 | Modal A10 | 2.0 | $2.38 | about; 1 resume (150 updates replayed) |
| 3 | P1 pilot, control, seed 1338 | M2 | Modal A10 | 1.9 | $2.24 | about |
| 3 | P2 pilot, candidate 32/32 | M3 | Modal A10 | 1.9 | $2.21 |  |
| 3 | P3 pilot, ablation 0/64 | M4 | Modal A10 | 1.9 | $2.29 |  |
| 4 | cand_s1337 (primary run) | M3 | Vast RTX 3090 | 10.8 | $3.60 | training GPU-hours |
| 4 | cand_s1338 (seed check) | M1 | Vast RTX 3090 | 10.2 | $3.61 | training GPU-hours |
| 4 | ablation_s1337 | M2 | Vast RTX 3090 | 11.1 | $5.20 | training GPU-hours |
| 4 | control re-score + benchmarks | M4 | Vast RTX 3090 | - | $0.62 | no training |
| 4 | Step 4 total (Vast) |  |  | 32.1 | $13.03 | training GPU-hours |
| 5 | per-token CE, knock-outs, bigram counts | all | Modal A10 / CPU | - | $0.33 | about: 0.017 + 0.15 (coordinator tests) + 0.066 + 0.100 + 0 |
| 6 | control_s1338 (exploratory extra control seed) | M3 | Vast RTX 3090 | 17.6 | $4.92 | 200 W power limit; training GPU-hours |
| - | control training (supplied v1.1.0) | instructor | RTX 3090 | 10.6 | - | not paid by the team |

'-' = not reported. Pilot GPU-hours from the proposal ledger v0.2.3, pilot costs from the members' Step 3 reports; Step 4 from the Step 4 summary (2026-12-04); Step 5 from the Step 5 summary (2026-12-07). All Modal work ran on the free monthly credit (billed $0); Vast was paid.
