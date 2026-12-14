# Fixed H/DAB projection risk review (2026-12-14)

## Finding

The combined profile `mist_her2_formal_spatial_dab_palette.json` passed a four-update FP32 path check. That check did not assess color fidelity. The configuration enables `stain_palette_constraint`, which projects IHC targets, the critic reference, initialization and generated states into a fixed H/DAB cone and removes the residual OD coordinate.

An earlier direct audit of this same projection/decoder and MIST-HER2 references measured a mean CIELAB `a*` increase of **6.24** after projecting 128 reference tiles. In the associated 1,000-pair step-57,001 evaluation, generated tissue had mean `a*` shift **+6.10**, and 965/1,000 pairs shifted by more than +2. The audit attributed the main red cast to the fixed-basis projection. See the [source diagnostic](https://github.com/zhengboyu156-create/MorphoFlow-IHC/blob/60565522332cf9f2c7435be1234ef34535a22b82/artifacts/maps_full_test_step57001_20261209/RESULTS.md).

The new palette-plus-spatial profile differs from `mist_her2_spatial_dab.json` in exactly one field: `stain_palette_constraint` is `true` instead of `false`. It keeps the same spatial CFM objective and DAB weights. Therefore enabling that projection reintroduces a measured color-shift path; the engineering smoke does not mitigate it.

## Safer profile for the next run

Use `configs/mist_her2_spatial_dab.json` with `stain_palette_constraint=false` when avoiding this known deterministic red-shift mechanism is the priority. It preserves the 16 px phase-regional CFM and spatial DAB weights (`0.125` generator, `0.25` PPO). The new `scripts/validate_formal_spatial_dab_config.py` checks those settings and explicitly reports quality as unverified. The palette-enabled config and its validator remain unchanged for reproducibility.

Disabling projection removes the measured fixed-basis color shift path. It does **not** prove that generated colors, global style, FID or Rave will improve; the network can still learn color bias from other parts of the objective. No loss terms, coefficients, model weights or training code were changed by this risk correction.

For RTX 5070 Ti runtime, the controlled GPU benchmark supports `--workers 4 --retain-flow-activations 2` as a short-run throughput/memory choice. The second-pass implementation improved matched GPU throughput by less than 1% and showed CUDA numerical drift versus repeat baseline; use the pre-second-pass implementation at `5e6295b` when minimizing unneeded implementation changes.

## Validation

The profile guard is a configuration check, not an image-quality gate. The current workspace can run tests and static checks; it has no CUDA device or full MIST training cache. Do not interpret the validator or the earlier four-step palette smoke as proof of image-quality efficacy.
