# Mid-run stain-style check — 2026-12-08

## Conclusion

The stain-style issue is **still present** in the tested checkpoint. In three illustrative image comparisons, the generated images retain a pale beige cast and visible blue/purple outlines; the brown DAB signal is weak or missing where it appears in the paired IHC reference. Some tissue structure follows the H&E input, but the overall IHC palette and contrast do not yet match the target. See [the visual comparison](visual_check.png).

This is an interim check of step 16,001 (about 3.45 epochs of 50), not a final training result. It does not establish whether continued training will fix the issue.

## Quantitative result

| Measure | Result |
|---|---:|
| SSIM | 0.18599 |
| PSNR | 13.5947 |
| FID, 2048-D | 177.4892 (highly unstable at n=128) |
| Direct Fiji Rave | 0.54449 |
| Rave Rc / Rp | 0.93557 / 0.15341 |
| DAB mean signed error, prediction minus reference | −0.18946 |
| DAB global mean absolute error | 0.21635 |
| DAB histogram Wasserstein distance | 0.21560 |
| 4×4 DAB block mean MAE | 0.22472 |
| Tissue white fraction | 1.81% |

The negative DAB signed error means the predicted tissue has lower mean DAB optical density than the reference. That agrees with the pale appearance. Rc is high while Rp is low, so the aggregate Rave should not be read as a strong stain-style match.

## Run and integrity

- 128 native 1024×1024 pairs from the official test cohort were evaluated with FP32 inference and deterministic per-pair noise. The fixed final MAPS completion guard was not enabled because this is a mid-run checkpoint.
- Checkpoint: step 16,001; SHA-256 5f46a8a1587f307d9430eecfdf455fd6f8e0d812242715200fb75f51ebab1c37.
- Training config SHA-256: 9dbdc9ba0cd72a112d3940bbdb715c1ed0ccbc68823d54fa9597ea01ee9880f8.
- Direct Fiji produced 128 reference and 128 generated rows, with complete markers; names matched by stem and every row was 1024×1024, 8-bit. Both Fiji processes returned code 1 despite valid complete outputs; this is recorded as an execution caveat.
- The 2048-dimensional FID from 128 images is too sample-sensitive for a firm quality conclusion. SSIM, PSNR and paired stain measures are also affected by serial-section alignment. The visual palette mismatch is nevertheless directly visible in the examples.

## Provenance

metrics.json records aggregate metrics, checkpoint/config hashes, environment, selected-stem digest, Fiji integrity checks and inference-code hash. Full predictions, source images, raw per-image rows and model weights remain in the local D: run directory and are not included in this artifact.
