# MAPS interim evaluation: MorphoFlow step 32,000

- Checkpoint: `D:\2222\morphoflow_latest_step32000_eval_20261215\checkpoint_step32000.pt`
- Checkpoint step: 32,000 / 232,100 updates (6.89 epoch-equivalents); SHA-256: `b8c5240de9d4c6a814ffe0a732ae884190f57fab294c860ba4493b7194f9ec7a`.
- Training config: MIST-HER2 `mist_her2_spatial_dab.json`, seed 1234, FP32, TF32 disabled, full-path PPO enabled.
- Cohort: all 1,000 official MAPS/MIST test pairs, native 1024×1024. This test cohort was evaluated in earlier project runs; this is an interim diagnostic, not an independent confirmation or a final epoch-50 result. The strict `--maps-protocol` completion gate was intentionally not used because this checkpoint is not epoch 50.
- Inference: policy enabled, per-pair seed derived by the evaluator, evaluation code from commit `31afc51`.

| Metric | Result |
|---|---:|
| SSIM | 0.191472 |
| PSNR (dB) | 13.961117 |
| FID (2048-D) | 120.717618 |
| Rave | 0.566593 |
| Rc | 0.891275 |
| Rp (direct Fiji) | 0.241912 |
| Tissue white fraction | 0.000103 |

Integrity checks passed: 1,000 PNG predictions, 1,000 per-image rows, and 1,000 rows plus `1000` completion markers for each direct Fiji CSV. Fiji launcher exit codes were both 1, but the evaluator accepted the measurement runs only after the expected row counts and completion markers were present.

Predictions remain at `D:\2222\morphoflow_latest_step32000_eval_20261215\results\predictions`. The checkpoint and images are not stored in this Git artifact; only metrics and provenance are archived.
