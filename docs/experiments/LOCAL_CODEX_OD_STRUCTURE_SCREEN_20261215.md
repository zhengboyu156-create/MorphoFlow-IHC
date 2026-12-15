# OD structure candidate

The candidate changes the shared local DAB distance to compare linear OD
and its first and second spatial derivatives. It uses a robust distance on
the combined residual. Flow and PPO use this same distance. The existing
generator losses and outer weights stay the same. The previous centered
profile still uses `log_relative`.

The derivatives can detect some differences between bands, isolated peaks
and reference structures. They do not identify a cell membrane on their own.
Low registration confidence and serial-section differences still limit the
interpretation of pixel-level comparisons.

## Local checks

Run `python -m pytest -q`, `python -m compileall -q morphoflow_ihc scripts tests`
and `git diff --check` in the candidate checkout. Verify that
`configs/mist_her2_spatial_dab_structure.json` selects `od_structure` and the
centered profile still selects `log_relative`.

For a GPU screen, use the commands in `LOCAL_CODEX_CENTERED_DAB_SCREEN_20261215.md`
with two changes to the training commands. Set the first configuration to
`configs/mist_her2_spatial_dab_centered.json` and the second to
`configs/mist_her2_spatial_dab_structure.json`. Use a new output directory.
Keep the same frozen pilot training cache, development split, seed, group
budget and inference noise for both runs. The evaluation commands in that
document use the matching checkpoint names `legacy.pt` and `centered.pt`.
They refer to the first and second arms respectively in this screen.

Report FID, Fiji Rave, Rc and Rp, and inspect matched images for brown depth,
membrane continuity, speckles and horizontal bands. Record the cohort size,
checkpoint and config hashes. Small sample FID is unstable. A single seed
screen does not establish a lasting improvement. Keep official test images
out of model selection. Do not resume the ongoing formal run with this
changed objective or start a full run automatically.
