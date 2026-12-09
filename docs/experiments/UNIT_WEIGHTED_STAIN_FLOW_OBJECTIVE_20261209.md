# Unit top-level stain-flow objective with conservative local DAB weighting

The `mist_her2_spatial_dab.json` profile uses one integrated flow loss,
followed by PatchNCE and PatchGAN as the other two generator objectives:

```text
L_flow = L_phase-regional-OD-CFM + L_pixel-OD-CFM + 0.125 * L_local-DAB
L_generator = L_flow + L_PatchNCE + L_adversarial
```

The three top-level generator coefficients are 1. Within `L_flow`, the
phase-regional OD-CFM and pixel OD-CFM coefficients are each 1, while the
confidence-weighted local DAB endpoint term uses 0.125. This returns the local
DAB multiplier to the value used by the earlier two-group CPU short run; it is
a conservative scale choice based on the only recorded raw local-DAB values,
not a claim that this coefficient is optimal or image quality has improved.
The CFM region and pixel terms are projected into OD space; the local DAB term
uses the paired target and texture fallback produced by the spatial matcher.
`flow_dab_mass_weight` remains zero. PPO remains a separate policy objective;
its `policy_dab_spatial_weight=0.25` belongs to the PPO reward distance, not the
generator loss.

Relative to the immediately preceding unit-sum candidate, this changes only
`flow_dab_spatial_weight` from 1.0 to 0.125. The earlier short run observed raw
local-DAB losses of about 0.409 and 0.417 with multiplier 0.125, so the weighted
scalar term was about 0.051 and 0.052 on those two batches. Those measurements
were CPU smoke values under the earlier CFM blend, not post-change GPU or
quality evidence. The current spatial-DAB candidate checkpoint has a different
exact config and PPO objective; start a fresh 100-group preflight from
initialization rather than resuming any older checkpoint.

Equal top-level coefficients do not imply equal numerical or gradient
contributions. The earlier two-group CPU pilot recorded raw local-DAB error
around 0.409. The selected 0.125 multiplier makes the local term about 0.051
for that raw value; the current unit-sum CFM has not yet been measured on the
same batch, so the internal flow-term balance remains uncalibrated.

## Verification

- The unit-sum CFM formula remains unchanged; the selected profile now uses
  top-level generator coefficients of 1 and local-DAB coefficient 0.125.
- The 126-test CPU result belongs to the preceding unit-weight revision. Run
  the exact checks and final-config CUDA throughput preflight in
  `LOCAL_CODEX_SPATIAL_DAB_WEIGHT_PREFLIGHT_20261209.md` before formal training.
- This document makes no image-quality claim. No FID, Rave, or other
  output-quality evaluation is part of this coefficient adjustment.
