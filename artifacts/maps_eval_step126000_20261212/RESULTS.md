# MAPS evaluation: MorphoFlow checkpoint near epoch 27

## Checkpoint

- Saved update: 126,000; 4,642 training pairs per epoch gives 27.14 epoch-equivalents. This is the nearest retained checkpoint to epoch 27; the exact epoch-27 boundary (125,334 updates) was not saved.
- SHA-256: `ad9853a38de015468215f5edf084af9fa0d0ff227ce1538da4904ffdb4610ec8`
- Training source: `194f05f0d9dab91045bced99485c4376d48e2551`, branch `fix/flow-dab-weight-0125-20261209`.
- MIST-HER2 official training cohort (4,642 pairs), seed 1234, batch 1, FP32, joint Flow+PPO training. The checkpoint configuration uses `flow_dab_spatial_weight=0.125` and `policy_dab_spatial_weight=0.25`.

## Evaluation protocol and results

Evaluated all 1,000 official MIST-HER2 test pairs at native 1024×1024 using the same MAPS evaluator source as the prior step-94,000 evaluation. Per-image noise seed is derived from the pair ID. Metrics: SSIM, PSNR, 2048-dimensional FID, and direct Fiji Rave, where Rave is the mean of Rc and Rp.

| Metric | Step 126,000 (~27.14 epochs) | Step 94,000 (~20.25 epochs) | Change |
|---|---:|---:|---:|
| SSIM ↑ | 0.160598 | 0.192575 | -0.031977 |
| PSNR ↑ | 13.366172 | 14.073763 | -0.707591 |
| FID ↓ | 78.799040 | 69.513874 | +9.285166 |
| Rave ↑ | 0.779915 | 0.669362 | +0.110553 |

Step 126,000 Rave components: Rc 0.891392, Rp 0.668437. Tissue white fraction: 0.000965 (1,000 evaluable pairs). The changes are mixed: Rave improves while SSIM and PSNR fall and FID rises. This checkpoint is not uniformly better by these metrics.

## Integrity and caveats

- Generated 1,000 unique RGB PNG predictions at 1024×1024 with names matching the source filenames. The prediction provenance file records each pair and input/output hashes.
- The archived Fiji tables have blank separator lines removed; all 1,000 measurement rows and values are retained. Direct Fiji returned codes 0 for the reference batch and 1 for the generated batch. Both completion markers say 1,000; both Fiji tables contain exactly 1,000 unique matching cases, all 1024×1024, 8-bit, with finite IntDen. The generated batch exit code 1 is retained in the summary and logs despite the validated complete table.
- This same official test cohort has been evaluated repeatedly during model development. Treat these numbers as checkpoint diagnostics, not a blind final test estimate. The strict final-checkpoint admission flag was not used because this is an interim checkpoint; the evaluator and official 1,000-pair cohort match the prior interim comparison.
- Full prediction images remain on the local D: drive; this archive contains metrics, logs, input/output provenance and Fiji measurements, but not weights or image files.

Local predictions: `D:\2222\morphoflow_step126000_27p14epoch_maps_eval_20261212\results\predictions`
