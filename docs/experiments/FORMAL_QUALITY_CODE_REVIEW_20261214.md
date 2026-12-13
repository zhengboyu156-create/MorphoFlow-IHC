# Formal-training quality code review (2026-12-14)

## Conclusion

The reviewed implementation has no reproducible image-generation code defect in the tested paths. The full repository suite passes. This does **not** establish that the generated images will have good color, texture, or FID/Rave scores.

Formal launch is blocked on selecting one exact, internally consistent training profile. The two profiles most likely to be confused have materially different color constraints and CFM objectives; they are not interchangeable.

## Reviewed source and checks

- Branch: `perf/retain-flow-activations-20261213`; commit at review: `a1e5fccbc60580b945ee4c3178dd4e8133331463`.
- Checked the CFM bridge and four-step solver path, spatial DAB target reuse, PatchNCE/PatchGAN inputs, Full-path PPO actions and reward, checkpoint resume/config binding, paired crop preparation, full-image inference, and retained-activation lifecycle.
- `python -m pytest -q`: **152 passed**. The first run had 3 failures because the isolated worktree omitted the tracked manifest under sparse checkout. Restoring that exact Git-tracked manifest made the complete suite pass; no image files were restored or changed.
- `python -m compileall -q morphoflow_ihc scripts`: passed.
- `git diff --check`: passed.
- `scripts/validate_formal_stain_config.py configs/mist_her2_formal_ppo1_stain_palette.json`: passed.
- No formal training, full MIST inference, FID, or Fiji evaluation was run during this review.

## Configuration mismatch that affects image color

`configs/mist_her2_spatial_dab.json` is the profile used by the activation-speed benchmark. It sets `stain_palette_constraint=false`, `flow_objective=phase_regional_od_expression`, `flow_dab_spatial_weight=0.125`, and `policy_dab_spatial_weight=0.25`. With palette projection off, the residual stain coordinate is not projected away; RGB decoding still clips optical density, but that is not a hue constraint. This leaves a known route for out-of-palette color drift.

`configs/mist_her2_formal_ppo1_stain_palette.json` is the documented formal stain-style profile and passes the explicit validator. It enables H/DAB palette projection and uses `phase_regional_od_detail`, while both spatial-DAB weights are zero. It therefore does not include the spatial-DAB objective from the speed-benchmark profile.

Do not describe the spatial-DAB profile as the validated stain-palette formal profile. Enabling palette projection in the spatial-DAB profile would change source, target, critic-reference, and render behavior; it needs its own resolved config hash and exact-profile GPU smoke before launch. The prior palette pilot supports palette projection as a color-drift control, but does not establish the efficacy of a combined palette-plus-spatial-DAB run.

## Code-path findings

- Training auxiliary losses use the same four-step source-to-endpoint generation path as inference; the CFM bridge is used only for supervised velocity loss. No target-containing bridge state was found feeding PatchNCE or PatchGAN.
- The critic uses GroupNorm, so its train/eval pass does not have BatchNorm running-statistic divergence. Generator adversarial gradients still flow through the frozen critic.
- Paired H&E/IHC transforms use the same crop coordinates and shared horizontal flip; inference evaluates the native image path and saves RGB8 after finite/shape checks.
- Retained activations are scoped to one update and restored by a context manager. The feature changes recomputation/storage behavior, not the loss or inference path. The measured speed result used the spatial-DAB profile, so it is not a picture-quality result and is not an exact-profile GPU preflight for the palette formal config.
- Spatial registration remains a soft local match, not cell-level registration. Prior candidate logs showed very low matching confidence on real paired crops; the code keeps coarse local supervision in that case. This limits the strength of fine membrane-detail claims but is not a crash or numerical bug.

## Release decision

Code regression and static checks pass. Do not start a formal run from `mist_her2_spatial_dab.json` under the claim that color-drift risk has been removed. The documented stain-palette formal profile is the current color-constrained recipe; if the spatial-DAB objective is also required, first create and validate a separately named combined profile, then run its exact FP32 GPU smoke and inspect its checkpoint-embedded config. Neither route guarantees final image quality without held-out evaluation.
