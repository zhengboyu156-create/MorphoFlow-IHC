# Training log and checkpoint audit through step 155,500

Audit snapshot: 2026-12-17 10:01 China Standard Time. The live training process was still running at step 155,500 (about epoch 33.5 of 50). The most recent full MAPS evaluation included here uses the step 151,500 checkpoint. Logs, configuration, metric tables and provenance are included. Model weights and prediction images are excluded.

## Findings

- **No numerical crash in the audited logs.** The process was alive at the snapshot. Generator and critic update skips and non-finite gradient counters remained zero in logged records. The latest logged PPO signal fraction was 1.0.
- **PPO KL has large excursions.** In the resumed log from step 81,500 through 155,500, 11 logged points exceeded 0.05, three exceeded 0.1, and the maximum was 0.312 at step 138,000. At steps 136,000 and 109,000 it reached 0.231 and 0.106. No KL rollback is recorded. The current implementation intentionally removed hard rollback, so these are not skipped updates, but they are policy-stability warnings worth checking against image quality and action magnitude.
- **Pixel correspondence confidence remains effectively absent.** `dab_alignment_confident_fraction` was 0.0 at every logged point in the run. Mean alignment confidence stayed low, around 0.008–0.044 in the resumed segment. This does not turn off all DAB supervision because regional mass and texture terms remain, but high-confidence pixel-aligned supervision is not being engaged.
- **PPO's sampled reward advantage changes sign.** In the resumed log, `mean_minus_zero_reward` ranged from -0.078 to 0.172 and was -0.049 at step 155,500. This is a per-training-batch diagnostic, not a held-out effect estimate. It does show the policy does not beat zero action consistently on every sampled batch.
- **Loss scalars fluctuate.** Flow loss ranged from 0.003 to 0.636 and NCE loss from 0.042 to 1.907 in the resumed log. The sampled records do not show skipped generator steps or non-finite gradients, so the spikes alone do not establish divergence. Review with per-epoch curves and image outputs.
- **Latest full-cohort metric change is mixed.** Step 151,500 on 1,000 pairs reports SSIM 0.1901, PSNR 14.1297, FID 90.7779 and Fiji Rave 0.7192. Compared with step 108,000 (SSIM 0.2160, PSNR 14.3726, FID 80.1622, Rave 0.6216), Rave rises while SSIM/PSNR fall and FID worsens. This indicates a metric trade-off, not uniform improvement.

## MAPS evaluation integrity

The step 151,500 evaluation has 1,000 predictions, 1,000 per-image rows and 1,000 rows in each Fiji measurement table. Both completion markers report 1,000. Fiji returned code 1 for the generated-image batch, but the script's completion and row-integrity checks passed. Full summary, per-image CSV, Fiji CSVs and prediction provenance are archived below.

## Interpretation

The training run is operational, but the logs reveal policy-KL excursions, persistently low pixel-alignment confidence and variable policy-vs-zero rewards. The step 151,500 MAPS result is mixed across metrics. These findings do not prove that the model is unusable or that training has diverged. They do mean that “all modules are effective” is not supported by training logs alone. Inspect image quality and monitor whether the KL excursions or metric trade-off continue in later checkpoints.

## Reproducibility

- Run directory: `D:\\2222\\formal_mist_her2_spatial_dab_sensitivity_seed1234_from_scratch_20261216`
- Effective configuration SHA-256: `2a2395810da6fc657af0eb6defe7910891ebc5a17444536aff642fce74526d9c`
- Evaluated checkpoint: step 151,500, SHA-256 `65d89cd60fe778010479ef46b005d0d5f5f8dac80298889db0a407823d3552bb`
- Training manifest SHA-256: `bba26774d5047b08607e592c7bd01055106174475e1ba7c82d76c67277098ff0`
- Cache manifest SHA-256: `bd667a845ddf15071815c6f31a042d190abc353ecf2c14f5cfc5f6d8c6695571`
- Evaluation: fixed official MIST-HER2 1,000-pair cohort, FP32 without TF32, seed 1234, policy enabled.
