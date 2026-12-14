# No-palette spatial-DAB preflight status (2026-12-14)

## Result

The static and CPU code checks passed on risk-fix commit `b53fc48588bc17f2cb2742595f1beb337e75154c`. The requested CUDA short preflight was **not run** because the RTX 5070 Ti was occupied by another active inference task (about 13.2 GiB allocated at the time of inspection). No training was started.

This is not a GPU training-path pass and not an image-quality result. Formal training is not cleared by this report.

## Exact candidate

- Config: `configs/mist_her2_spatial_dab.json`
- SHA-256: `635438cd2305ebb9fc68098b7e9800be7f0c066d3695ebf64ec7e24e9afa1248`
- `stain_palette_constraint=false`
- `flow_objective=phase_regional_od_expression`
- `flow_dab_spatial_weight=0.125`
- `policy_dab_spatial_weight=0.25`
- `flow_region=16`
- The configuration validator accepted the exact profile and reported `quality_status=unverified`.

Disabling fixed H/DAB projection avoids the measured deterministic projection-induced red-shift path. It does not constrain the residual stain coordinate, so out-of-palette color drift remains possible. No-palette is a risk reduction for one known mechanism, not proof of color fidelity.

## Checks run

- `python -m pytest -q`: **159 passed**.
  - Initial run: 156 passed, 3 failed because this sparse worktree omitted the tracked `datasets/MIST_HER2/manifest.csv`.
  - Restored the exact Git-tracked manifest from this commit and reran; all 159 passed.
- `python -m compileall -q morphoflow_ihc scripts`: passed.
- `git diff --check`: passed.
- `scripts/validate_formal_spatial_dab_config.py configs/mist_her2_spatial_dab.json`: passed; quality marked unverified.
- Palette spatial-DAB and stain-palette validators: passed and explicitly report the known projection risk.

## GPU check deferred

At inspection the RTX 5070 Ti reported approximately 13.2/16.3 GiB allocated and 25% utilization. A separate active inference process was still present. To avoid resource contention, no CUDA training or inference was started for this candidate. The recommended launch settings remain `--workers 4 --retain-flow-activations 2`; their measured speed/memory evidence comes from the prior matched benchmark, not this config's preflight.

When the GPU is free, run a fresh short FP32 `--maps-protocol` preflight using this exact config and a new output directory. Check finite losses, checkpoint config/hash and optimizer states, then native 1024 inference. This verifies execution only; image quality still requires a separate fixed-set comparison with SSIM, PSNR, FID and direct Fiji Rave.

