# Interim official MIST-HER2 evaluation at epoch 27

Checkpoint step: 125,334 (exactly 27 epochs × 4,642 training pairs). SHA-256: `af14e21ae90b5b8531ebd6842aeaf5e9ae2dfe0e881d040cd3db0c5d20a4f2`.
Cohort: official MIST-HER2 test split, 1,000 native 1024×1024 pairs. This is an interim checkpoint, not the epoch-50 result.

- SSIM: 0.1911569919
- PSNR: 14.2858367981
- FID: 78.7763773343
- Fiji Rave: 0.7518165606 (Rc 0.8913394478, Rp 0.6122936734)
- Mean signed global DAB error: -0.1538689245 (under-expression remains)

Against the same test-set evaluation at step 102,124 (epoch 22), FID decreased from 108.2895 to 78.7764 and Rave remained about 0.7514 to 0.7518. SSIM/PSNR increased. Mean signed global DAB error moved from -0.2113 to -0.1539, indicating less average under-expression, though it remains negative.

All 1,000 prediction, per-image and generated/reference Fiji rows passed coverage. Both Fiji completion markers contain 1000 and both tables report native 1024×1024 8-bit images. Generated-side Fiji returned exit code 1 despite the valid complete table. This is retained as an execution warning.
