# Spatial DAB credit implementation note

This records code-level changes made after the DAB target-reuse preflight. It
does not report image-quality improvement or authorize a scientific claim.

## Changes

- Alignment confidence now uses best correlation, the gap to the second-best
  offset, and the softmax probability assigned to offsets on the configured
  search boundary. Low confidence reduces pixel correspondence continuously;
  local amount/texture supervision and the training sample remain active.
- Configuration validation now rejects crop/tile geometries that leave fewer
  than eight pooled pixels after the displacement border.
- Full-path regional-mass PPO now builds an additive spatial distance map from
  the existing full and leave-one-step-out endpoints. Its action-grid mean
  matches the scalar reward difference. PPO uses elementwise Normal log
  probabilities and per-cell clipped ratios rather than one joint action-map
  ratio.
- Full-path checkpoints now record the policy-update objective version.
  Resuming a checkpoint made with the former scalar PPO objective is rejected
  before optimizer state is restored.
- The per-cell advantage is a local credit approximation. It is not a strict
  action-cell causal effect because U-Net features and policy actions interact
  across space. No extra generator loss or velocity-field rollout was added.

## Verification

- Full test suite: 124 passed.
- `compileall` and `git diff --check`: passed.
- Synthetic tests cover weak/ambiguous matches, a known displacement at the
  search boundary, local DAB error localization, exact preservation of the
  scalar reward as the mean spatial advantage, irregular image-edge pooling,
  unchanged ten velocity calls for four-step leave-one-out collection, PPO loss
  scale across action-grid sizes, and rejection of a legacy Full-path checkpoint
  with a different PPO objective.
- Tests ran with CPU PyTorch. This environment has no CUDA device, so the
  modified code did not receive a post-change GPU smoke here. The earlier
  RTX 5070 Ti smoke was on the parent implementation revision.
- No FID, Rave, or other image-quality evaluation was run in this code
  preflight.
