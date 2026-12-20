# Interim official MIST-HER2 evaluation at epoch 22

Checkpoint step: 102,124 (exactly 22 epochs × 4,642 training pairs). SHA-256: `a1889e3e6629ae274c6e12084d767dd762a704dd89ab202ba19ff041f5b8ef8f`.
Cohort: official MIST-HER2 test split, 1,000 pairs, native 1024×1024. This is an interim checkpoint and is not the epoch-50 final result.

- SSIM: 0.1824130263
- PSNR: 13.7940127858
- FID: 108.2895090940
- Fiji Rave: 0.7514436304 (Rc 0.9086486125, Rp 0.5942386484)

Fiji's generated-side invocation returned exit code 1. Both generated and reference tables nevertheless have 1,000 unique rows, expected 1024×1024 8-bit geometry, and valid completion markers. This is recorded as an execution warning.

Compared with the same 1,000-pair step-76,000 evaluation, Rave increased from 0.6635 to 0.7514, while FID rose from 85.7959 to 108.2895. SSIM and PSNR also decreased. This is a mixed trade-off, not a general quality improvement. The epoch-22 test split was used for evaluation only and should not be used to retune this formal run.
