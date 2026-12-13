# MAPS evaluation: final 50-epoch checkpoint

## Tested checkpoint and training completion

- Final checkpoint step: **232,100 / 232,100**, stage `rl`; the training log records `stop_reason=target_reached`.
- Checkpoint SHA-256: `96c7a8ad6467cd0cf26343c6dd8c59f79008b9fba484235637a5375f253b77cc`.
- Training commit: `194f05f0d9dab91045bced99485c4376d48e2551`, branch `fix/flow-dab-weight-0125-20261209`.
- MIST-HER2 train set: 4,642 pairs/epoch; 50 epochs. Config: seed 1234, batch 1, FP32, joint Flow+PPO, `flow_dab_spatial_weight=0.125`, `policy_dab_spatial_weight=0.25`.

## Final-checkpoint evaluation

The final checkpoint passed the MAPS protocol gate. All 1,000 official MIST-HER2 test pairs were evaluated at native 1024×1024 using seed 1234, 2048-dimensional FID and direct Fiji IntDen for Rave.

| Metric | Final step 232,100 | Step 228,000 | Change |
|---|---:|---:|---:|
| SSIM ↑ | 0.187456 | 0.190413 | −0.002957 |
| PSNR ↑ | 14.221728 | 14.161743 | +0.059985 |
| FID ↓ | 61.903427 | 61.477041 | +0.426386 |
| Rave ↑ | 0.778110 | 0.767718 | +0.010392 |

Final Rave components are **Rc 0.869532** and **Rp 0.686688**. Relative to step 228,000, Rc rose by 0.033888 and Rp fell by 0.013104. The tissue white fraction rose from 0.000178 (0.0178%) to 0.000775 (0.0775%). Results are mixed: final Rave and PSNR improved slightly, while SSIM fell slightly, FID worsened slightly, and tissue white fraction increased. This is not a uniform quality improvement.

## Integrity and limits

- Generated **1,000 unique RGB PNGs**, 1024×1024; every prediction hash matches its provenance record. Per-image metrics cover all 1,000 pairs.
- Direct Fiji returned code 1 for both batches, but both completion markers equal 1,000 and both tables passed checks for 1,000 unique names, 1024×1024 geometry, 8-bit depth and finite IntDen. The return codes are retained in `summary.json` and logs.
- The official test cohort has been evaluated repeatedly during development. Treat these metrics as diagnostic, not as a blind final estimate.
- This archive contains the checkpoint hash/configuration, logs, provenance, metrics and Fiji tables; it does not contain checkpoint weights or prediction PNGs.

Local predictions: `D:\2222\morphoflow_step232100_maps_eval_20261213\results\predictions` (1,000 PNGs).

## Complete training logs and post-hoc artifact analysis

The initial raw training stream is archived as [`training_initial.stdout.log`](training_initial.stdout.log); it covers step 0 through the step-126,000 resume point. The resumed stream is [`training_progress.log`](training_progress.log), which was SHA-256 verified byte-identical to the resumed stdout log and reaches step 232,100. Both stderr files are retained and empty. The exact launch JSON and resume metadata remain [`training_launch_manifest.json`](training_launch_manifest.json) and [`training_resume.json`](training_resume.json); [`training_config.json`](training_config.json) preserves the config file whose hash matches the launch record, and [`checkpoint_config.json`](checkpoint_config.json) preserves the resolved checkpoint configuration.

For easier review, [`training_epoch_summary.csv`](training_epoch_summary.csv) aggregates logged snapshots by epoch. Recreate it from this directory with `python summarize_training_logs.py`. The post-hoc explanation of weak DAB, coarse membrane supervision, alignment-confidence readings and the exploratory stripe-frequency check is in [`TRAINING_LOG_ANALYSIS.md`](TRAINING_LOG_ANALYSIS.md). The row-frequency check can be rerun with [`row_spectrum_diagnostic.py`](row_spectrum_diagnostic.py) against the local MIST-HER2 images and predictions; its measured result and sampled pair IDs are recorded in [`row_spectrum_diagnostic.json`](row_spectrum_diagnostic.json). The check is exploratory and is not a validated pathology metric.

This archive still excludes checkpoint weights and prediction PNGs.
