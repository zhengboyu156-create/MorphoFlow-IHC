# Local DAB structure pilot

## Scope

The existing local DAB objective can lose fine structure when alignment confidence is low. The opt-in `od_ridge` objective keeps the pooled DAB target sharp, gives bounded additional weight to narrow positive features and tolerates a small local displacement. It uses the existing spatial DAB term for Flow and PPO. No additional generator loss or flow-network forward is introduced.

The new profile `configs/mist_her2_spatial_dab_ridge_pilot.json` differs from `mist_her2_spatial_dab_sensitivity_stable.json` only in the spatial DAB metric. The stable profile already contains the prior KL and alignment changes. Older profiles retain their existing behavior. The new profile does not change a running job or establish compatibility with an old checkpoint.

## Objective

Let P and T be the predicted and aligned target DAB maps after stride-2 pooling, divided by the configured marker scale. Let E=P-T. A robust pointwise term uses E and its horizontal and vertical forward differences, with energy E²+dx(E)²+dy(E)² and penalty sqrt(1+energy)-1. A second term compares each value with the other map's 3×3 local minimum and maximum, penalizing values outside that range in both directions. The distance combines these terms with weights 0.25 and 0.75. The existing balanced pixel weights are multiplied by a bounded factor from the target's 3×3 morphological top-hat and renormalized. Background weights remain positive.

This is a local intensity and structure proxy. It is not a cell membrane segmentation or an immunohistochemistry score. It can emphasize non-membrane brown structures and tolerate small misplaced staining. Pooling limits the finest visible detail. Registration and source ambiguity remain limitations. No clinical or image-quality improvement has been established.

## Checks

- CPU regression suite: 237 passed. Compilation and diff checks passed.
- Tests cover identity, missing and spurious stain, small shifts, bounded weights, profile isolation, finite gradients and a joint CPU Flow/PPO update.
- On four real training-pair 512-pixel crops, one-thread CPU isolated local-loss forward/backward timing averaged approximately 21.6 ms for the linear objective and 8.5 ms for the ridge objective. Target preparation averaged approximately 66.0 and 57.7 ms respectively, measured once per crop. Loss timings used warmup and four timed iterations per crop. These are small, noisy CPU measurements with different objectives, not end-to-end GPU speed or quality results.
- Target extrema are cached for reuse by Flow and PPO. The policy rollout count is unchanged.

No GPU run, FID/Rave evaluation or trained-model comparison was performed for this candidate. Before a long run, use the project's usual CUDA smoke and checkpoint checks on the new profile. Quality still needs actual generated-image evaluation, especially paired membrane localization and false-positive staining. Do not infer equivalent training outcomes from the isolated timing.
