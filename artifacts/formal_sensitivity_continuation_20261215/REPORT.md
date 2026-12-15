# Formal continuation on the sensitivity-control-variate code

On 2026-12-15, the original exact-counterfactual run was paused at the latest saved checkpoint, step 72,000. The formal run then resumed on code commit `2fc78e41a4aa783239f608285cb90c52a3874e27` using uniform counterfactual sampling with the frozen-flow control-variate estimator and a 25% exact-correction probability.

The formal model, losses, data, training schedule, and optimizer states were retained. The estimator change alters PPO counterfactual computation, so this is a method transition at step 72,000; results after the transition must be identified as using the new estimator. It is not evidence that the new estimator improves image quality.

## Transition and preflight evidence

- Source checkpoint: step 72,000, SHA-256 `4de262238a23794d7f0b45727158f5d0b6340f3d212fa8e77c9e215846ab1fb5`.
- A metadata-only checkpoint migration added the estimator settings required by the new configuration. Recursive comparison confirmed model, policy, and optimizer tensor states were unchanged. Migrated checkpoint SHA-256: `0986f5ca9b50b87c8cca5f0dfb160c00558ad21eb2e173d62a21d4ed4ea6057a`.
- A one-update CUDA preflight on the real MIST cache completed at step 72,001. It accepted two PPO optimizer passes, had no KL rollback or gradient-safety events, and exercised the sensitivity estimator. The sampled update also selected the exact-correction branch, so this single update is a path check, not an estimator-accuracy study.
- The full training continuation started from step 72,001 with target 232,100 groups, 50 epochs, 10 decay epochs, batch 1, seed 1234, FP32, TF32 disabled, workers 4, and `retain_flow_activations=3`.
- Effective config SHA-256: `2a2395810da6fc657af0eb6defe7910891ebc5a17444536aff642fce74526d9c`.

The candidate branch initially lacked the tracked MIST manifest because of sparse checkout. The manifest was restored and its SHA-256 matched the official tracked blob before preflight; that was why the earlier candidate smoke stopped before training.

## Current run

The active run writes to `D:\2222\formal_mist_her2_spatial_dab_sensitivity_seed1234_20261215`. Its live stdout log is `train_sensitivity.stdout.log`; stderr was empty at launch. `run_transition.json` records the checkpoint and configuration hashes. No model weights or prediction images are included in this Git artifact.
