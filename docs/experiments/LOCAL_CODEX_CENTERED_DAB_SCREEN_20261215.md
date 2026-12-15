# Centered DAB candidate: local screen

This candidate changes the existing flow objective and the shared spatial DAB
distance. It keeps the three generator objectives and their outer weights. The
original `mist_her2_spatial_dab.json` still selects the historical formulas.
Use a new run directory; do not resume the active formal run with the new
configuration. No image-quality improvement has been established by the CPU
tests.

## Check the checkout

Use the branch containing this document and record `git rev-parse HEAD` and
`git status --short --branch`. In the CUDA environment run:

```powershell
python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Regression failed' }
python -m compileall -q morphoflow_ihc scripts tests
if ($LASTEXITCODE -ne 0) { throw 'Compilation failed' }
git diff --check
if ($LASTEXITCODE -ne 0) { throw 'Diff check failed' }
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'CUDA unavailable' }
```

Verify the candidate config has `flow_objective` set to
`phase_regional_od_centered_expression` and `spatial_dab_metric` set to
`log_relative`. The legacy profile must still use the historical objective.

## Matched exploratory screen

Use an existing frozen pilot train cache and its matching development cache
and split. `scripts.evaluate_maps` checks the checkpoint's training cache hash
against the split; the full official training cache will not match a pilot
split. Verify the split and cache hashes before starting. Do not use the
official test images for selection. Stop other GPU training first or use a
different GPU. Replace the paths below with local paths. Use separate output
directories and identical seed, budget, precision and data order for both arms.

```powershell
$Train = 'D:\2222\REPLACE_pilot_train_cache'
$Dev = 'D:\2222\REPLACE_pilot_dev_cache'
$Split = 'D:\2222\REPLACE_pilot_split.json'
$Fiji = 'D:\Fiji\Fiji\fiji-windows-x64.exe'
$Run = 'D:\2222\centered_dab_screen_20261215'
if (Test-Path -LiteralPath $Run) { throw 'Use a fresh output directory' }
New-Item -ItemType Directory -Path $Run -ErrorAction Stop | Out-Null
$Expected = (Get-Content -LiteralPath $Split -Raw | ConvertFrom-Json).pilot_train_cache_index_sha256
$Actual = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $Train 'index.json')).Hash.ToLowerInvariant()
if (-not $Expected -or $Actual -ne $Expected.ToLowerInvariant()) { throw 'Pilot cache and split do not match' }

python -m morphoflow_ihc train-joint --cache $Train `
  --config configs/mist_her2_spatial_dab.json --output "$Run\legacy.pt" `
  --epochs 50 --groups 1000 --batch 1 --seed 1234 --amp fp32 `
  --device cuda --workers 4 --retain-flow-activations 3 --no-time-limit
if ($LASTEXITCODE -ne 0) { throw 'Legacy screen failed' }
python -m morphoflow_ihc train-joint --cache $Train `
  --config configs/mist_her2_spatial_dab_centered.json --output "$Run\centered.pt" `
  --epochs 50 --groups 1000 --batch 1 --seed 1234 --amp fp32 `
  --device cuda --workers 4 --retain-flow-activations 3 --no-time-limit
if ($LASTEXITCODE -ne 0) { throw 'Centered screen failed' }

foreach ($Arm in @('legacy', 'centered')) {
  python -m scripts.evaluate_maps --dev-cache $Dev --split $Split `
    --checkpoint "$Run\$Arm.pt" --device cuda --seed 1234 `
    --fiji $Fiji --fiji-work-root "D:\2222\fiji_work\$Arm" `
    --output "$Run\eval_$Arm"
  if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $Arm" }
}
```

The same input and inference noise are used for each arm. A comparison using
the *same unmodified checkpoint* cannot measure a training-loss change; the
two matched training runs are necessary. Inspect FID (lower), Fiji Rave
(higher), Rc/Rp, DAB depth and membrane detail on the same examples. Check
for extra brown in negative tissue and for stripes. FID on a small cohort is
unstable; report cohort size and do not infer a reliable gain from a tiny
change. If the existing pilot split is unavailable or mismatched, stop rather
than substitute the official test set.

This is a single-seed, short-run screen of the combined candidate, not proof
of full-training efficacy or of the individual components. Do not launch a
50-epoch run automatically. Preserve summaries, pair hashes, configs and
logs locally; upload only a de-identified report and metrics. If results are
inconclusive, report that explicitly before deciding whether a longer matched
screen is justified.
