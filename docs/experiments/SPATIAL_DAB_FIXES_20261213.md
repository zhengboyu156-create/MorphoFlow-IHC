# Spatial DAB and stripe fixes

## Candidate changes

The `mist_her2_spatial_dab.json` candidate now uses a dense, translation-
equivariant PPO observation and action field. Policy actions are defined at
pixel resolution, then passed through a reflected 5x5 binomial filter before
they correct the flow velocity. This removes the policy's region-sized action
lattice while keeping sampled corrections spatially smooth. The policy's
H&E morphology context is also kept at pixel resolution for this mode; its
latent Gaussian actions are still the quantities scored by PPO.

The PPO DAB amount reward uses overlapping half-window averages with valid-area
normalization at image borders. The Flow Matching objective keeps its existing
four-phase 16 px OD supervision; changing that objective's phase grouping is
outside this patch.

The local DAB distance compares a confidence-adaptive blurred DAB map and its
horizontal and vertical Sobel responses. Registration confidence blends a
sharper and a more tolerant target; it does not mask the local supervision.
The same structural distance contributes to the PPO spatial reward. The
generator still has three top-level objectives, and the spatial term remains
inside the existing flow objective.

The Flow Matching residual receives a bounded per-image DAB expression weight:

```text
w(x) = normalize_image(sqrt(1 + DAB_target(x) / marker_scale), max=4)
r_OD(x) = stain_basis @ (v_pred(x) - v_target(x))
L_CFM = phase_regional_MSE(sqrt(w) * r_OD) + mean((sqrt(w) * r_OD)^2)
```

This increases the CFM gradient share of strongly positive areas while keeping
one CFM objective and a positive weight on weakly stained tissue.

The stripe probe now checks 2, 4, 8, 16, 32, and 64 px periods and reports
edge energy separately. Its replay wrapper forwards `state` and `dt` to the
current velocity-correction API.

## Checkpoint compatibility

`policy_field_mode` is serialized in the effective config. Older checkpoints
that lack the field load as `regional`, preserving their original
region-pooled observation semantics. The candidate profile sets
`dense_smoothed`; exact-config resume checks therefore reject checkpoints
trained with the older policy observation. Start the candidate from a fresh
joint-training initialization, or add a deliberate policy warm-start path
before attempting to reuse an older policy optimizer state.

## Verification

- Full regression suite: 136 passed.
- Compilation and `git diff --check`: passed.
- Synthetic structure tests distinguish equal-mass ring, stripe, and speckle
  maps; stronger target DAB receives more CFM gradient than weak target DAB.
- Synthetic dense-policy tests verify pixel-resolved translation equivariance
  and show that smoothing suppresses alternating pixel actions by more than
  90% in neighboring-pixel variation.
- Stripe probes detect 32 px and 64 px patterns and edge-localized signals.
- No CUDA device is available in this environment. These tests verify code
  behavior and synthetic mechanisms, not improvement on MIST-HER2 images,
  FID, Fiji Rave, or training throughput. Run a short fresh candidate GPU
  preflight before using the changed policy field in formal training.
