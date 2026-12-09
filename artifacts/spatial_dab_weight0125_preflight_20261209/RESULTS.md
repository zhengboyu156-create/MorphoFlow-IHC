# Spatial DAB weight 0.125 preflight

## Outcome

The engineering preflight passed. This confirms the checked code and locked
profile completed a short FP32 CUDA run and produced a reloadable checkpoint.
It does not establish image-quality gains or that `flow_dab_spatial_weight=0.125`
is optimal. No FID, Fiji Rave, or other image-quality evaluation was run, and no
formal 50-epoch training was started.

## Locked profile and provenance

- Candidate code commit: `194f05f0d9dab91045bced99485c4376d48e2551`
- Effective configuration SHA-256: `384002b355db597c9f0388178f9f04900abb3ecdb3f1093bef7c6f7a0069b97e`
- Flow local-DAB weight: `0.125`
- PPO regional-DAB reward weight: `0.25`
- PatchNCE, adversarial, phase-regional OD-CFM, and pixel OD-CFM weights: `1.0`
- Flow DAB mass weight: `0.0`
- Training cache: 4,642 official training pairs; cache index SHA-256:
  `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`
- Cache manifest SHA-256: `bd667a845ddf15071815c6f31a042d190abc353ecf2c14f5cfc5f6d8c6695571`
- Training-manifest content SHA-256 recorded in the run: `bba26774d5047b08607e592c7bd01055106174475e1ba7c82d76c67277098ff0`
- Runtime: NVIDIA GeForce RTX 5070 Ti, CUDA 12.8, PyTorch `2.7.1+cu128`
- Fresh initialization, seed 1234, batch 1, 512-pixel crops, FP32, no resume

## Checks

| Check | Result |
| --- | --- |
| Full regression suite | 127 passed |
| Python compilation | Passed |
| `git diff --check` | Passed |
| CUDA short preflight | 100 batch updates completed; exit code 0 |
| Logged losses | 5 reported loss records; all finite |
| Generator / critic skipped updates | 0 / 0 |
| Non-finite generator / critic gradients | 0 / 0 |
| CUDA errors / stderr | None; stderr was empty |
| Final checkpoint | Reloaded at step 100, stage `rl`, PPO objective |
| Optimizer states | Flow 235, critic 13, policy 6 state entries; all restored |

The regression suite expects the official manifest at its standard local path.
The checked-out worktree did not contain it, so the byte-identical manifest
whose SHA-256 matches the training cache was copied temporarily for testing and
removed afterward. No image files from the official test split were read or
evaluated.

## Throughput and PPO diagnostics

- Short run wall time: 158.603 seconds.
- Epoch-equivalent progress: `100 / 4,642 = 0.021542` epoch.
- From the timestamped 25-to-100 update interval: 100.717 seconds, or 1.3429
  seconds per batch update, including the checkpoint saves in that interval.
- Linear 50-epoch projection at that rate: approximately 86.58 hours. This is
  a rough single-run estimate; the short interval is sensitive to checkpoint
  I/O and is not a performance guarantee.
- PPO diagnostics at completion: signal-bearing update fraction 1.0, mean
  absolute leave-one-out advantage `0.0006323`, mean reported KL `0.00000489`,
  200 accepted optimizer passes, and 0 KL rollbacks. These short-run values are
  execution diagnostics only and do not demonstrate policy efficacy.

## Checkpoint integrity

- Step: `100`; stage: `rl`; loaded with the project checkpoint loader.
- Verified configuration: flow DAB spatial weight `0.125`, policy DAB spatial
  reward weight `0.25`, PatchNCE `1.0`, adversarial `1.0`.
- Checkpoint SHA-256: `8e1601e99e5c8a1a56198d619cdbee39e7b4540416ba4372b1d3279a39baddc2`
- The checkpoint remains local and is not included in this Git branch.
