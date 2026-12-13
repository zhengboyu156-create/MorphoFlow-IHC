# MAPS-style evaluation: step 228,000

## Tested checkpoint

- Checkpoint step: **228,000**; SHA-256 `1bfa622fc10f00cfb2cabb23f2248ec53cc743252329c3c02569311bcb80fec8`.
- MIST-HER2 training set: 4,642 pairs per epoch. Step 227,458 is the 49-epoch boundary; step 228,000 is 542 updates into epoch 50 (**49.12 epoch-equivalents, 49 full epochs completed**).
- Training commit: `194f05f0d9dab91045bced99485c4376d48e2551`, branch `fix/flow-dab-weight-0125-20261209`.
- Config: seed 1234, batch 1, FP32, joint Flow+PPO; `flow_dab_spatial_weight=0.125`, `policy_dab_spatial_weight=0.25`.
- This is not the final 50-epoch checkpoint. Training continued during evaluation and had reached step 229,000 afterward, with 3,100 updates left to the 232,100 target.

## Evaluation

All 1,000 official MIST-HER2 test pairs were evaluated at native 1024×1024 with the same evaluator, per-pair seed scheme and direct Fiji workflow as the step-183,000 screen. Rave is `(Rc + Rp) / 2` from direct Fiji IntDen measurements.

| Metric | Step 228,000 (~49.12 epochs) | Step 183,000 (~39.42 epochs) | Change |
|---|---:|---:|---:|
| SSIM ↑ | 0.190413 | 0.188455 | +0.001958 |
| PSNR ↑ | 14.161743 | 14.200918 | −0.039175 |
| FID ↓ | 61.477041 | 94.281466 | −32.804425 |
| Rave ↑ | 0.767718 | 0.769921 | −0.002203 |

At step 228,000, Rc is **0.835644** and Rp is **0.699792**. Compared with step 183,000, Rc fell by 0.068853 while Rp rose by 0.064447. Tissue white fraction is 0.000178 (0.0178%), down from 0.000395 (0.0395%). FID improved substantially and SSIM rose slightly; PSNR and Rave slipped slightly. The metrics are mixed, so this does not establish a uniform quality gain.

## Training status after the evaluation

The trainer remained active at step 229,000, with log epoch 50 and learning-rate factor 0.0909. The latest log showed no skipped generator/critic updates or non-finite gradients. PPO signal fraction was 1.0 and the latest action-minus-zero reward was +0.01198 for that batch. The alignment confidence mean was 0.00408 and the fraction at or above 0.5 was 0.0; fine pixel correspondence is therefore heavily downweighted while coarse regional amount/texture supervision remains active. These are training diagnostics, not independent quality evidence.

At the observed recent pace, the remaining 3,100 updates were estimated at about one hour; actual time can vary.

## Integrity and limits

- Generated **1,000 unique RGB PNGs** at 1024×1024. Per-image metrics and prediction provenance cover all 1,000 pairs; prediction hashes match the provenance records.
- Direct Fiji reference and generated tables each contain 1,000 unique names, 1024×1024 geometry, 8-bit depth and finite IntDen values. Both completion markers equal 1,000. Fiji returned code 0 for reference and code 1 for generated after the generated table passed completeness checks; both codes remain recorded in `summary.json`.
- FID uses 2048 Inception dimensions; Fiji calibration is uncalibrated OD.
- The same official test cohort has been evaluated repeatedly during development. Treat this as a diagnostic checkpoint comparison, not a blind final estimate.
- Prediction images and model weights remain local and are not included in this archive.

Local predictions: `D:\2222\morphoflow_step228000_maps_eval_20261213\results\predictions` (1,000 PNGs).
