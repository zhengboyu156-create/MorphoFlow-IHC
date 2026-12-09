# Unit-weighted stain-flow objective

The `mist_her2_spatial_dab.json` profile now uses one integrated flow loss,
followed by PatchNCE and PatchGAN as the other two generator objectives:

```text
L_flow = L_phase-regional-OD-CFM + L_pixel-OD-CFM + L_local-DAB
L_generator = L_flow + L_PatchNCE + L_adversarial
```

Every coefficient in these sums is 1. The CFM region and pixel terms are
projected into OD space; the local DAB term uses the confidence-weighted paired
target and texture fallback already implemented by the spatial DAB matcher.
`flow_dab_mass_weight` remains zero. PPO remains a separate policy objective;
its `policy_dab_spatial_weight=0.25` belongs to the PPO reward distance, not the
generator loss.

This changes the training objective from the previous 0.875/0.125 CFM blend
and 0.125 local-DAB multiplier. Checkpoints created with the previous config
will fail the existing exact-config resume check, which prevents silently
continuing optimizer state under a different objective. Start a new training
run to use this formula.

Unit coefficients do not imply equal numerical or gradient contributions. The
earlier two-group CPU pilot recorded raw local-DAB error around 0.409; changing
its multiplier from 0.125 to 1.0 makes that scalar contribution eight times
larger if the raw error is similar. This is the requested unit-weight formula,
but its effect on final images remains unmeasured.

## Verification

- Tests assert the unit-sum CFM formula and that the selected profile uses unit
  generator coefficients.
- Full repository test suite: 126 passed; this includes a two-group CPU joint
  training, checkpoint reload, and inference smoke on the selected profile.
- `compileall` and `git diff --check`: passed.
- The runtime used CPU PyTorch; no post-change CUDA smoke was possible here.
- This document makes no image-quality claim. Per the requested scope, no FID,
  Rave, or other output-quality evaluation is part of this code change.
