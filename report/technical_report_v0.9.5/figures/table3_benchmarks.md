| Task (n) | Metric | control | cand_s1337 | cand_s1338 | ablation_s1337 |
|---|---|---|---|---|---|
| HellaSwag (10,042) | acc_norm | 32.60 ± 0.47 | 33.00 ± 0.47 (+0.40, z +0.6) | 32.77 ± 0.47 (+0.17, z +0.3) | 32.80 ± 0.47 (+0.20, z +0.3) |
| PIQA (1,838) | acc | 64.85 ± 1.11 | 63.66 ± 1.12 (-1.20, z -0.8) | 64.25 ± 1.12 (-0.60, z -0.4) | 64.42 ± 1.12 (-0.44, z -0.3) |
| ARC-Easy (2,376) | acc | 54.63 ± 1.02 | 53.62 ± 1.02 (-1.01, z -0.7) | 52.15 ± 1.03 (-2.48, z -1.7) | 53.11 ± 1.02 (-1.52, z -1.0) |
| ARC-Challenge (1,172) | acc_norm | 26.37 ± 1.29 | 26.45 ± 1.29 (+0.09, z +0.0) | 25.26 ± 1.27 (-1.11, z -0.6) | 24.23 ± 1.25 (-2.13, z -1.2) |

Zero-shot, full sets (no --limit), headline metric in points ± stderr; in brackets: difference from the control and z = difference / combined stderr.
