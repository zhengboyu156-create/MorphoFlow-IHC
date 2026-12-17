# Policy and alignment stability follow-up

Based on the audit at 5c047ad. The original run and its checkpoints are unchanged.

## Findings and limits

The full-path PPO update previously logged analytic joint Gaussian KL after
each Adam step and accepted finite updates regardless of size. PPO clipping
alone does not bound that KL. The new opt-in profile backtracks along the
proposed parameter displacement until mean joint KL on the sampled rollout
observations is at most 0.05. This is a starting trust-region setting, not a
validated optimum. It does not bound unseen observations or individual KLs.
The accepted Adam moments are retained; a failed search restores both parameters
and optimizer state. Logs include proposed KL and the applied step scale.

The old alignment confidence compared the best offset with its immediate
neighbor. Broad correlation peaks can therefore appear ambiguous. The new
mode compares against offsets outside a two-pooled-pixel neighborhood.
Repeated distant peaks remain competitors. The confidence also scales motion
in linear mode, where a tiny nonzero confidence previously canceled in the
weighted displacement average and could permit a full shift.
The score remains limited by cross-stain similarity. A larger score is not
evidence of correct registration. Actual correspondence accuracy requires
independent landmarks or known displacement tests on representative data.

The profile is derived from the logged effective configuration in the audit.
The original profiles retain their historical behavior. CPU regression tests
cover synthetic shifts, ambiguous peaks, weak-motion suppression, bounded
PPO updates, and checkpoint migration. GPU performance and image quality have
not been verified for this change. The FID/Rave trade-off and the policy's
benefit cannot be resolved from training logs alone.

## Verification performed

The CPU test suite passed 231 tests with PyTorch 2.7.1. Compilation and
`git diff --check` passed. New tests exercise full-path PPO backtracking,
optimizer restoration on nonfinite proposals, broad and repeated correlation
peaks, synthetic known shifts, weak-confidence motion, and checkpoint
migration. No CUDA device, original checkpoint, or training image cache was
available in this verification environment. The cache audit below remains
for the local machine.

## Local cache check

From the repository root, use the training cache used by the run. This reads
16 deterministic training crops and prints descriptive statistics. It does
not train, overwrite checkpoints, or require the official test images.

```powershell
python -m scripts.audit_alignment_confidence --cache "D:\\PATH_TO_CACHE" --config configs/mist_her2_spatial_dab_sensitivity_stable.json --count 16 --device cpu
```

Compare similarity, margin, confidence and boundary mass for both modes.
If similarity remains low, do not interpret a higher confidence as verified
alignment. The original training data are needed for this check.

## Optional checkpoint migration

Stop the existing process safely at a completed checkpoint before resuming.
Keep the original checkpoint and output directory. The migration command
requires a new destination, checks that only the two stability settings
change, resets PPO optimizer moments, preserves Flow and critic optimizer
states, and writes a SHA-256 sidecar. It does not modify the source.

```powershell
python -m scripts.migrate_policy_stability_checkpoint --source "D:\\PATH_TO_ORIGINAL.pt" --destination "D:\\PATH_TO_NEW\\migrated.pt" --config configs/mist_her2_spatial_dab_sensitivity_stable.json
```

The migration changes the training method from that checkpoint onward.
For a continuation, use the same cache, seed, precision and schedule as the
original run. Use a new output path. For the audited MAPS run the command
shape is shown below. Replace the cache and output paths with local paths.

```powershell
python -m morphoflow_ihc train-joint --cache "D:\\PATH_TO_CACHE" --config configs/mist_her2_spatial_dab_sensitivity_stable.json --resume "D:\\PATH_TO_NEW\\migrated.pt" --output "D:\\PATH_TO_NEW\\joint.pt" --maps-protocol --epochs 50 --seed 1234 --batch 1 --amp fp32 --workers 4 --retain-flow-activations 3 --no-time-limit
```

If migration rejects the source configuration, inspect the difference before
proceeding. Do not edit the original checkpoint. The previous run cannot
retroactively benefit from these changes. Preserve both runs' provenance.
