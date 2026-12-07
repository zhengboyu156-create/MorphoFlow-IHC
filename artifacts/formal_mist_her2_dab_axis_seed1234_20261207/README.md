# MorphoFlow-IHC final DAB-axis run: MIST HER2

## Final evaluation

- Status: completed 50/50 epochs; checkpoint step 232100.
- Cohort: 1000 official MIST HER2 test pairs at native 1024x1024. MAPS protocol: `maps-mist-her2-v1`.
- Training: seed 1234, FP32, batch 1, 4642 training pairs, 40 constant + 10 linear-decay epochs.
- Checkpoint SHA-256: `2a2f976ec8cd048eabffff815f02d3343abb5092208ae060dabc4bfd27b228ce`. The checkpoint file itself is intentionally not included.
- Training config SHA-256: `ee41d3b63a87c01dcd78d38e05ba5b6a9164c81b000ae74d7655ed47b9de5437`.

| Metric | Result |
|---|---:|
| SSIM | 0.168800 |
| PSNR | 13.420165 |
| FID | 105.122571 |
| Fiji Rave | 0.416299 |
| Fiji Rc | 0.907213 |
| Fiji Rp | -0.074615 |

Fiji launcher returned exit code 1 for both batches, but the evaluator accepted both completion markers and validated 1,000 unique rows per side, all 1024x1024 and 8-bit. The return codes remain recorded in `results/summary.json`; they are not hidden.

## Contents

- `results/summary.json`: full metrics, protocol and runtime provenance.
- `results/per_image_metrics.csv`: per-case results for all 1,000 pairs.
- `results/prediction_provenance.json`: pair, input and generated-image hashes.
- `results/fiji/`: direct Fiji IntDen tables, completion markers and logs.
- `selected_predictions/`: 50 generated PNGs only; original prediction stems are preserved. No reference images are included.
- `training/config/`: training config.
- `training/logs/`: raw stdout/stderr from both training segments.
- `training/training_curves_epoch_means.csv` and `.png`: final 50-epoch curves regenerated from the raw logs.
- `training/run_manifest_initial_snapshot.json`: historical launch/resume manifest. Its running fields are stale; `training/run_metadata_final.json` is authoritative for completion.

## Selection of the 50 images

The 1,000 cases were sorted by per-image SSIM and divided into five equal quintiles. Ten cases were selected from each quintile by deterministic SHA-256 ranking (`seed_tag` in `selected_predictions/selection_method.json`). This shows a spread of outcomes rather than only the best-looking images. The CSV beside the PNGs maps each generated image to its pair ID, metrics and SHA-256.

## Reproducibility

`SHA256SUMS.txt` covers every file in this artifact directory except itself.
