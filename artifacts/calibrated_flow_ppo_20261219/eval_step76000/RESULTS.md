# Interim official MIST-HER2 evaluation at checkpoint step 76,000

This is an interim checkpoint evaluation during the new 50-epoch run. The checkpoint is not the completed epoch-50 MAPS checkpoint, so this is not a final formal MAPS result.

- Checkpoint step: 76,000, about 16.37 epoch-equivalent.
- Checkpoint SHA-256: `0f56ad33eb6f0648714b824a197cf7c452a7adc41205fb100ce315100b46633f`.
- Cohort: official MIST-HER2 test split, 1,000 paired 1024×1024 images. No pairs excluded.
- Inference: FP32, TF32 off, per-pair deterministic noise seed, policy enabled.
- SSIM: 0.2013849673.
- PSNR: 14.6633784883.
- FID: 85.7958739346 (2048 dimensions).
- Fiji Rave: 0.6634652565 (Rc 0.8645565985, Rp 0.4623739144).

Integrity checks found 1,000 unique generated predictions, 1,000 per-image metric rows, and 1,000 rows on each Fiji measurement table. Both Fiji `.done` markers contain 1000. Generated and reference tables both report 1024×1024, 8-bit images. Fiji's generated-image invocation returned exit code 1, while both measurement tables and completion markers passed the evaluation script's completeness checks. The exit code anomaly is retained in provenance and should be disclosed.

No direct same-run previous-checkpoint comparison was performed. These values should not be interpreted as improvement over a different configuration or as final image-quality evidence.
