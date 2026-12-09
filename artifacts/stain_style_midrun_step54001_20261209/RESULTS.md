# Mid-run stain-style recheck — 2026-12-09

## Conclusion

**The stain-style issue is not fixed at 11.63 epochs.** On the same 128 image pairs, the later predictions look more desaturated and gray/purple than the 3.45-epoch predictions; brown DAB remains weak. The paired visual comparison is included as style_progress_comparison.png.

This is an intermediate check, not the 50-epoch result. The later checkpoint did not improve the stain-style diagnostics, so the training run should not be described as having solved the problem.

## Same-cohort comparison

| Measure | 3.45 epochs (step 16,001) | 11.63 epochs (step 54,001) | Direction |
|---|---:|---:|---|
| SSIM | 0.18599 | 0.17242 | worse |
| PSNR | 13.5947 | 13.4650 | worse |
| FID, 2048-D | 177.4892 | 208.8050 | worse; unstable at n=128 |
| Direct Fiji Rave | 0.54449 | 0.54750 | +0.003, small |
| Rave Rc / Rp | 0.93557 / 0.15341 | 0.91708 / 0.17792 | mixed |
| DAB mean signed error (pred − reference) | −0.18946 | −0.19986 | further under-expression |
| DAB global mean absolute error | 0.21635 | 0.22787 | worse |
| DAB histogram Wasserstein | 0.21560 | 0.22858 | worse |
| Tissue white fraction | 1.81% | 0.00025% | lower, but not a brown-stain recovery |

The slight Rave increase does not overturn the visual and paired DAB evidence. The reduced pure-white fraction only shows fewer pixels hit the white boundary; the later output is still not acquiring the target brown stain style.

## Run integrity and limits

- Both checkpoints were evaluated on exactly the same 128 native 1024×1024 pairs, with FP32 inference and deterministic per-pair noise. Their matched-stem digest is identical.
- The 2048-dimensional FID estimate is unstable at n=128. SSIM/PSNR and paired measures can also be affected by serial-section misregistration; the direct visual palette mismatch is visible in the included examples.
- Fiji reference and generated tables each contain 128 rows with complete markers. Filename stems match predictions; all rows are 1024×1024 and 8-bit. Both Fiji processes returned code 1 despite valid complete outputs.
- At the latest status check, training was still active and had saved step 54,501 (about 11.74 epochs). The evaluated checkpoint is step 54,001 (about 11.63 epochs). The full 50-epoch run has not completed.
- This diagnostic did not enable the final MAPS protocol guard. It is not a final official test report.

## Provenance

metrics.json records both checkpoint hashes, the shared sample digest, aggregate metrics, Fiji checks and inference metadata. Model weights, raw image pairs and per-image rows remain local and are not included here.
