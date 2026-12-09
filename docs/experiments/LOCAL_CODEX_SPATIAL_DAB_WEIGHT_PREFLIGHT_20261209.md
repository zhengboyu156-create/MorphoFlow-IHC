# Local GPU preflight: conservative local-DAB weight

## Purpose and frozen change

Run a short engineering and throughput preflight for the current candidate
before any 50-epoch run. The selected profile changes only
`flow_dab_spatial_weight` from `1.0` to `0.125`. The existing phase-regional
OD-CFM, pixel OD-CFM, PatchNCE, adversarial, PPO, model, optimizer, crop,
precision, and epoch settings remain unchanged. The 0.125 value returns to the
weight used in the earlier two-group CPU smoke, where raw local-DAB errors were
0.409 and 0.417. That short smoke does not establish coefficient efficacy.

The generator objective is:

```text
L_G = (L_phase-regional-OD-CFM + L_pixel-OD-CFM
       + 0.125 * L_local-DAB)
      + 1.0 * L_PatchNCE + 1.0 * L_adversarial
```

Do not change other coefficients or code during this preflight. Do not resume
an older checkpoint; the config and full-path PPO update objective differ.

## Local Codex instructions

1. Fetch and check out the branch containing this document. Record the output
   of `git rev-parse HEAD`; confirm the worktree is clean and the profile contains
   `flow_dab_spatial_weight: 0.125`, `nce_weight: 1.0`, and
   `adversarial_weight: 1.0`.
2. Confirm CUDA is available on the target GPU and identify its model. Use the
   existing official MIST-HER2 training cache only. Verify it has 4,642 train
   pairs and the bundled manifest hash. Do not read or evaluate official test
   images for this preflight.
3. Run the complete regression suite, compilation check, and whitespace check:

   ```powershell
   python -m pytest -q
   python -m compileall -q morphoflow_ihc scripts tests
   git diff --check
   ```

4. Run 100 groups from fresh initialization with the exact final profile. Keep
   FP32, batch 1, 512 px crops, seed 1234, and the formal data cache. Use a new,
   empty output directory; do not use `--resume`.

   ```powershell
   $Run = 'D:\2222\spatial_dab_weight0125_preflight_20261209'
   $Cache = 'D:\2222\formal_mist_her2_ppo1_seed1234\cache'
   if (Test-Path $Run) { throw "Choose a new empty run directory: $Run" }
   New-Item -ItemType Directory -Force -Path $Run | Out-Null
   $Started = Get-Date
   python -m morphoflow_ihc train-joint `
     --maps-protocol `
     --cache $Cache `
     --config configs/mist_her2_spatial_dab.json `
     --output "$Run\preflight.pt" `
     --device cuda --epochs 50 --groups 100 --batch 1 `
     --seed 1234 --amp fp32 --no-time-limit --save-every 25 2>&1 |
     ForEach-Object { "$(Get-Date -Format o) $_" } |
     Tee-Object -FilePath "$Run\train.log"
   if ($LASTEXITCODE -ne 0) { throw "Preflight exited with code $LASTEXITCODE" }
   $Finished = Get-Date
   "elapsed_seconds=$([math]::Round(($Finished-$Started).TotalSeconds, 3))"
   ```

   If the cache is at another path, substitute its actual path and record it
   privately; do not upload machine-specific paths. The 25-group checkpoint
   interval gives timestamped progress for groups 25, 50, 75, and 100. Estimate
   steady throughput from the 25-to-100 interval, noting that checkpoint I/O
   is included. The formal run starts fresh, so estimate its duration as
   `232100 * seconds_per_group / 3600`; do not count the preflight groups as
   part of formal training.

5. Accept the preflight only if all 100 groups complete, all logged losses are
   finite, generator and critic updates are not skipped, the final checkpoint
   loads at step 100 with the expected config and optimizer states, and there
   are no CUDA or stderr errors. Record PPO signal diagnostics without using
   their short-run values to claim efficacy. If a check fails, stop; do not
   start the formal run.
6. This is a runtime and execution check only. Do not calculate FID, Fiji Rave,
   or other output-quality metrics in this preflight. It does not establish
   that 0.125 is optimal or that the method improves image quality.

## Git result upload

After the preflight, create a results branch from the checked-out candidate
branch, for example `run/spatial-dab-weight0125-preflight-20261209`. Add a
sanitized report and machine-readable summary under
`artifacts/spatial_dab_weight0125_preflight_20261209/`, including:

- code commit and effective-config SHA-256;
- test, compile, and diff-check outcomes;
- GPU model, CUDA/PyTorch versions, cache pair count and manifest hash;
- groups completed, timestamped interval durations, seconds per group, and
  projected ETA;
- loss finiteness, skipped-update counts, checkpoint step/config/optimizer
  verification, and checkpoint SHA-256.

Do not add model checkpoints, images, raw data, or identifying file paths to
Git. Re-run `git diff --check`, commit only the report/summary, push without
force, and verify the remote branch head equals the pushed commit. Include the
resulting commit SHA in the handoff. No formal 50-epoch training is part of
this preflight.
