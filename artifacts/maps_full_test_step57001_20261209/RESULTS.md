# Full-test FID and image review — 2026-12-09

## Result

FID on all **1,000 native 1024×1024 official test pairs** is **128.3699** using the 2048-dimensional FID implementation. This is the full-set result for the frozen step-57,001 checkpoint (about 12.28/50 epochs), not the 50-epoch final result. The MAPS final-checkpoint guard was not enabled.

The broader visual review still shows uneven staining. In 12 fixed random examples, some strongly positive reference membranes are weak or absent in predictions, while some weak-stain references have brown speckling in predictions. The predictions also retain a pale pink/lilac cast in several examples. The stain-style issue is therefore **not resolved** at this checkpoint.

## MAPS and stain diagnostics

| Metric | Result |
|---|---:|
| SSIM | 0.15826 |
| PSNR | 12.93870 |
| FID, 2048-D, n=1,000 | 128.36988 |
| Direct Fiji Rave | 0.49625 |
| Rave Rc / Rp | 0.81364 / 0.17887 |
| DAB mean signed error (prediction − reference) | +0.00328 |
| DAB global mean absolute error | 0.23016 |
| DAB histogram Wasserstein | 0.24260 |
| DAB 4×4 block mean MAE | 0.26035 |
| Tissue white fraction | 0.00105% |

The near-zero signed DAB mean does not show that staining is spatially correct: the absolute and block errors remain much larger, consistent with over-stained and under-stained examples offsetting each other. The 128-pair FID from the earlier diagnostic was sample-sensitive; this report uses all 1,000 pairs.

## Integrity and provenance

- Predictions: 1,000; per-image metric rows: 1,000.
- Direct Fiji: 1,000 reference rows and 1,000 generated rows; complete markers present; filename stems match predictions; all rows are 1024×1024 and 8-bit. Fiji returned exit code 1 for each side despite valid complete tables.
- Frozen checkpoint: step 57,001, approximately 12.279 epochs; SHA-256 8b76ee28aaf2eda73cf8daf17f5f4f61ae977162061862cfddf438834be182ce.
- Inference: FP32, TF32 disabled, seed 1234, deterministic per-pair SHA-256 noise.
- Training remains incomplete; this intermediate evaluation must not be reported as the final 50-epoch result.

The accompanying contact sheet shows 12 fixed random reference/prediction pairs. Full predictions, source images, per-image rows and model weights remain on the local D: drive and are not included in this Git artifact.
