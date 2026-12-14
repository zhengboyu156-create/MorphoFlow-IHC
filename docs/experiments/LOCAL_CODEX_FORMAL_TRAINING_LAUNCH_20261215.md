# Local Codex task: launch the formal no-palette spatial-DAB candidate (2026-12-15)

## User request

The user wants the formal MIST-HER2 run started as soon as safely possible. They understand that the five-step smoke and the current partial one-seed screen do **not** establish image-quality or PPO efficacy. Do not describe this launch as an efficacy pass. The user is authorizing the formal candidate run to proceed while the efficacy screen remains incomplete.

## Locked run target

Use the current no-palette spatial-DAB profile:

- Config: `configs/mist_her2_spatial_dab.json`
- Required config SHA-256: `635438cd2305ebb9fc68098b7e9800be7f0c066d3695ebf64ec7e24e9afa1248`
- `stain_palette_constraint=false`
- Official MIST-HER2 training cache only: 4,642 trainA/trainB pairs; verify the cache index and training manifest against the recorded hashes before launch.
- MAPS training schedule: `--maps-protocol`, 50 epochs total (40 constant-LR + 10 decay), FP32, TF32 disabled, batch 1, seed 1234.
- Use a new, unique run directory under the existing local run root. Preserve checkpoints, optimizer states, stdout/stderr, and a machine-readable run manifest locally. Do not upload model weights or generated images to Git.

The validated engineering path used an RTX 5070 Ti, FP32/no-TF32, `--workers 4 --retain-flow-activations 2`, and native 1024×1024 inference. Recheck the actual GPU, free disk, active processes, and available memory on the target host before launch.

## Handle the in-progress screen safely

The user previously reported that a one-seed efficacy screen was at about 0.32 cache passes. Inspect the actual process, command line, current checkpoint, code commit, config hash, cache hash, seed, and scheduler state first.

- Do not launch a second simultaneous training process on the same GPU.
- If the running job is the exact locked configuration and already carries the intended 50-epoch schedule, continue it from its latest complete, verified checkpoint and record that it began as the screening run.
- If it is capped at one pass, uses another schedule, or its provenance cannot be verified, let it save at a complete update boundary and stop it cleanly; start the 50-epoch formal candidate from fresh initialization in the new run directory. Do not resume the five-step smoke checkpoint.
- Never silently change model code, config, data, precision, seed, optimizer, or schedule mid-run. If the locked config/hash does not match, stop before launch and record the mismatch.

Expected command shape (resolve the verified local cache and output paths; do not guess paths):

```powershell
python -m morphoflow_ihc train-joint --maps-protocol --cache "<verified 4642-pair cache>" --config configs/mist_her2_spatial_dab.json --device cuda --output "<new-run-root>\formal.pt" --seed 1234 --batch 1 --workers 4 --retain-flow-activations 2
```

First confirm the CLI options against the current checkout. The exact `--maps-protocol` path must log FP32, TF32=false, the 50-epoch schedule, the expected official-train cache, and the no-palette config before expensive training proceeds.

## Monitoring and evaluation

- Record start time, git commit and worktree state, effective config/hash, manifest/cache hashes, GPU/runtime versions, process ID, exact command, total target updates, and fresh output path.
- Keep periodic complete checkpoints and append-only progress logs. Report completed groups/epoch-equivalents and a realistic ETA from observed throughput. Do not infer quality from training-batch reward or policy-on/off differences.
- Stop safely at a complete update boundary on nonfinite values, repeated skipped updates, config/cache mismatch, checkpoint corruption, or resource exhaustion. Preserve the last valid checkpoint and document the cause.
- After the final checkpoint is frozen, run the locked native 1024×1024 MIST evaluation and Fiji/FID pipeline, with policy-on, same-checkpoint policy-off, and the predeclared matched zero-action comparison where available. Report Rave/Rc/Rp, FID diagnostics, DAB distribution/amount errors, white saturation, stripes, output coverage, and paired uncertainty.
- The official MIST test set has prior project exposure and is not an untouched confirmation cohort. Label its evaluation exploratory and do not use it to tune the checkpoint, thresholds, or configuration. Do not claim patient-independent or external generalization.
- Distinguish in the final report: training completed; engineering checks; image-quality evaluation; PPO-specific effect. A full 50-epoch run alone does not prove that PPO improves image quality.

## Completion record

After launch, commit a text-only run record to this branch with the exact source commit, command, run-manifest/config/cache hashes, starting checkpoint (if resumed), PID/status, progress snapshots, checkpoint hashes, interruptions, and current ETA. After completion, add the final evaluation summary and limitations. Keep all large weights and images local.
