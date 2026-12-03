# Frozen screening rules

Source: reuse the engineering limits frozen in `artifacts/joint_maps_screen_20261202/screening_rules.md` at commit `f143e895eee39fc52d61b902d4c9d39869c03b8b`. These are screening values, not clinical thresholds.

## Primary mechanism comparison

For each seed separately, compare Full-path counterfactual vs guarded `counterfactual_time` at policy-on inference, on the same frozen 123-pair development split. Pass only if all are met:

- Rave delta >= +0.010.
- Rc delta >= -0.010 and Rp delta >= -0.010.
- SSIM delta >= -0.005.
- PSNR delta >= -0.20 dB.
- FID delta <= +2.0.
- Reference-tissue white fraction delta <= +0.010.
- H&E edge cosine delta >= -0.005.

Both seeds must pass; do not pool seeds to hide a failed seed. No checkpoint selection or threshold adjustment on this split.

## Separate controls

- Policy-off Full-path vs policy-off guarded-time measures whether training credit assignment changed the generator.
- Same-checkpoint policy-on vs policy-off measures inference-time policy contribution and must not be substituted for the training-arm comparison.
- Report regional DAB support/amount metrics and time/memory as secondary diagnostics; do not invent a pass threshold after seeing outcomes.

Official test images are excluded. Report all seed-level results, even on failure.
