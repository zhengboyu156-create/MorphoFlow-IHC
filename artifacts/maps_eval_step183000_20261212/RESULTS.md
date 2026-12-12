# MAPS-style evaluation: step 183,000

## Tested checkpoint

- Checkpoint step: **183,000**, training log epoch label 40; 4,642 training pairs per epoch gives **39.42 epoch-equivalents**.
- Checkpoint SHA-256: `740e0ff6e02e880458925584b1ab6c6ec8687636557a1cd1f4556b70a3ee86d7`.
- Training commit: `194f05f0d9dab91045bced99485c4376d48e2551`, branch `fix/flow-dab-weight-0125-20261209`.
- Configuration: MIST-HER2, seed 1234, batch 1, FP32, joint Flow+PPO; `flow_dab_spatial_weight=0.125`, `policy_dab_spatial_weight=0.25`.
- The training process continued during evaluation and had saved **step 185,000 (epoch 40/50)** by completion. The evaluated snapshot remains step 183,000.

## Evaluation results

All 1,000 official MIST-HER2 test pairs were evaluated at native 1024×1024 using the same evaluator source, per-pair seed scheme and direct Fiji workflow as the step-171,000 report. Fiji Rave is `(Rc + Rp) / 2` from Fiji IntDen measurements.

| Metric | Step 183,000 (~39.42 epochs) | Step 171,000 (~36.84 epochs) | Change |
|---|---:|---:|---:|
| SSIM ↑ | 0.188455 | 0.199517 | −0.011062 |
| PSNR ↑ | 14.200918 | 14.403998 | −0.203080 |
| FID ↓ | 94.281466 | 79.928096 | +14.353370 |
| Rave ↑ | 0.769921 | 0.742851 | +0.027070 |

Rave components at step 183,000 are **Rc 0.904497** and **Rp 0.635345**. Relative to step 171,000, Rc rose by 0.068092 and Rp fell by 0.013952. The tissue white fraction was 0.000395 (0.0395%), compared with 0.000688 (0.0688%). The metrics are mixed: Rave and Rc improved, while SSIM/PSNR fell, FID worsened, and Rp declined slightly. This does not establish an overall image-quality improvement.

## Training log status at evaluation completion

The trainer remained active at step 185,000, about 79.7% of the 232,100-step 50-epoch schedule. Based on 59,000 resumed steps over approximately 18 hours 51 minutes, the rough remaining time is about 15 hours if throughput stays similar. A separate MAPS baseline evaluation process was also active, so throughput may vary.

No skipped generator or critic updates, non-finite gradients, alignment fallbacks, or FP64 clipping recoveries were recorded in the latest training logs. However, the latest `dab_alignment_confidence_mean` was 0.00344 and `dab_alignment_confident_fraction` was 0.0. The code uses this confidence to downweight fine pixel correspondence; therefore, fine paired-pixel supervision is effectively suppressed, while coarse regional amount/texture supervision remains active. This is a supervision diagnostic, not a numerical training crash. The latest action-minus-zero reward was +0.00797 for that training batch; it is not an independent efficacy result.

## Integrity and limits

- Generated **1,000 unique RGB PNGs** at 1024×1024; per-image metrics and prediction provenance each cover all 1,000 pairs. Prediction names match the evaluation manifest.
- Direct Fiji reference and generated tables each contain 1,000 unique matching names, 1024×1024 geometry, 8-bit depth and finite IntDen values; both completion markers equal 1,000. Fiji returned code 0 for reference and code 1 for generated after the generated table passed all completeness and geometry checks. The codes are retained in `summary.json`.
- FID uses 2048 Inception dimensions. Fiji calibration is recorded as uncalibrated OD.
- The same official test cohort has been used for repeated checkpoint diagnostics. These results are **not a blind final estimate** and must not be treated as a held-out model-selection result.
- Prediction images and model weights remain local and are not in this archive.

Local predictions: `D:\2222\morphoflow_step183000_maps_eval_20261212\results\predictions` (1,000 PNGs).
