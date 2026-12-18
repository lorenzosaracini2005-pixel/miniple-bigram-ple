# Final checkpoints

The checkpoints (`final_l3_mix.pt`, about 1.4 GB each) are too large for Git and are kept by their owners. The course's Google Form collects them for grading.

| Run | SHA256 | Size (bytes) | Kept by |
|---|---|---:|---|
| control (supplied v1.1.0) | `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a` | 1,407,273,863 | course release: `scripts/download_checkpoints.py --checkpoint 3b` |
| cand_s1337 (primary) | `9ebaa3cd5216506bf7c6eb1d6923ba2b25fa7953e45aa6fe999b5f27d6438a14` | 1,407,275,039 | M3 |
| cand_s1338 | `81e4b8fd1a0fa233f45590891a4a6dbef8977a2f6e9070e30cceb9bb2a27fcee` | 1,407,275,039 | M1 |
| ablation_s1337 | `79fb15d68a028ebe2a7e94178d74177c07ccdb0c386ead6352366abb24898319` | 1,407,273,735 | M2 |
| control_s1338 (exploratory) | `3a74ec8c8d944721e0306422768ca21c92878fadd8daeb8afa90e46bf42f3f95` | 1,407,273,735 | M3 |

To share them publicly later, attach them to a GitHub Release or a Hugging Face model repository, not to Git history.

Loading: on the patched course code, `MiniPLEConfig.from_checkpoint(ckpt["model_config"])`; `ple_bigram_dim` is stored in each checkpoint's `model_config`. Only load checkpoints whose SHA256 matches this table.
