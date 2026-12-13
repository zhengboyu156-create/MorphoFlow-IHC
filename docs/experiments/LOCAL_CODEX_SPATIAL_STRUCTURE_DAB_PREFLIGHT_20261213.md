# Local Codex instructions: spatial DAB and stripe preflight

## Purpose and limits

Run this before any new long training job. It verifies the current code, the
new candidate settings, one CUDA training path, and checkpoint restoration. It
does not verify FID/Rave efficacy or prove that stripes are reduced. Do not
start the formal 50-epoch run as part of this preflight.

The candidate configuration changes these behaviors:

- `antialias_filter="binomial3"` adds a fixed separable low-pass before the
  existing 2x2 downsampling average. Old checkpoints whose config lacks this
  field still use the old box filter.
- `dab_alignment_max_shift=16` expands the local paired-image search range
  from 4 to 16 RGB pixels using coarse-to-fine correlation.
- `phase_regional_od_expression` keeps the regional CFM term unweighted and
  applies expression weights only to squared pixel-detail errors.
- `policy_field_mode="regional"` keeps the existing regional policy tensor
  size; the candidate does not use dense per-pixel PPO actions.

Use the exact branch checked out by the user. Record `git rev-parse HEAD`;
the code under test must include the changes described above and the worktree
must be clean. Do not edit code or config during this preflight.

## Stage 1: environment and static checks

Use the existing MIST-HER2 training cache from the prior run. Do not rebuild
the cache or use official test images for the 100-group smoke run.

Run from the repository root in PowerShell:

```powershell
git status --short --branch
git rev-parse HEAD
python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.get_device_name(0))"
python -m compileall -q morphoflow_ihc scripts tests
if ($LASTEXITCODE -ne 0) { throw "Compilation check failed" }
python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Regression suite failed" }
git diff --check
if ($LASTEXITCODE -ne 0) { throw "Git diff check failed" }
python -c "from morphoflow_ihc.config import read_config; c=read_config('configs/mist_her2_spatial_dab.json'); assert c.antialias_resampling and c.antialias_filter == 'binomial3'; assert c.dab_alignment_max_shift == 16; assert c.flow_objective == 'phase_regional_od_expression'; assert c.policy_field_mode == 'regional'; print('candidate config OK')"
```

Stop and report a failure if CUDA, dependencies, tests, config assertions, or
static checks fail. Do not silently change the config to make a check pass.

The regression suite must exercise these specific behaviors (they are covered
by the named tests in this branch):

- `tests/test_pipeline.py`: binomial anti-aliasing suppresses stride-two
  aliasing while preserving constants; phase-regional CFM detects zero-mean
  horizontal, vertical, and crossed stripe patterns.
- `tests/test_od_detail_cfm.py`: the OD expression objective gives stronger
  gradient credit to strong DAB regions without changing the regional term.
- `tests/test_spatial_dab.py`: equal-mass/equal-variance membrane, stripe, and
  speckle patterns receive distinct spatial errors; small alignment errors are
  softened without turning detail supervision off; blank/ambiguous alignment
  confidence stays soft; moving DAB to the wrong location lowers reward and
  produces finite, correctly directed gradients.
- `tests/test_joint_local_verification.py`: the stripe diagnostic detects
  horizontal/vertical axes, periods 32 and 64, and edge-localized artifacts.

`python -m pytest -q` runs these with the rest of the suite. If a named test is
missing or fails, stop; do not treat a passing smoke training run as a
substitute for the missing mechanism check.

## Stage 2: 100-group CUDA smoke run

Find the existing training cache path from the previous run record. Confirm
that its index belongs to the expected MIST-HER2 training cache. Use a new,
empty output directory and fresh initialization; do not pass `--resume`.

```powershell
$Cache = 'D:\2222\REPLACE_WITH_EXISTING_TRAIN_CACHE'
$Run = 'D:\2222\morphoflow_spatial_structure_preflight_20261213'
if (-not (Test-Path (Join-Path $Cache 'index.json'))) { throw "Training cache index missing: $Cache" }
if (Test-Path $Run) { throw "Choose a new empty run directory: $Run" }
New-Item -ItemType Directory -Force -Path $Run | Out-Null
Get-FileHash configs/mist_her2_spatial_dab.json -Algorithm SHA256 |
  Out-File (Join-Path $Run 'config_sha256.txt')
$Started = Get-Date
python -m morphoflow_ihc train-joint `
  --maps-protocol `
  --cache $Cache `
  --config configs/mist_her2_spatial_dab.json `
  --output (Join-Path $Run 'preflight.pt') `
  --device cuda --epochs 50 --groups 100 --batch 1 `
  --seed 1234 --amp fp32 --no-time-limit --save-every 25 2>&1 |
  Tee-Object -FilePath (Join-Path $Run 'train.log')
if ($LASTEXITCODE -ne 0) { throw "CUDA smoke run failed" }
$Finished = Get-Date
"elapsed_seconds=$([math]::Round(($Finished-$Started).TotalSeconds, 3))" |
  Out-File (Join-Path $Run 'elapsed.txt')
```

While the smoke run executes, record the GPU model, peak observed memory, and
groups completed at each checkpoint interval. Inspect every JSON training
record for finite `flow_loss`, `nce_loss`, `critic_loss`, `adversarial_loss`,
and PPO diagnostics. Require exactly 100 completed groups, no skipped
generator or critic updates, no non-finite gradients/losses, and no CUDA or
stderr errors. Alignment confidence may remain low on serial-section crops;
do not impose an arbitrary confidence threshold or skip those crops.

## Stage 3: checkpoint restore

Open the final checkpoint using the project loader and verify the step,
effective config, policy, and all joint optimizer states. Run this after the
smoke command completes:

```powershell
$Checkpoint = Join-Path $Run 'preflight.pt'
python -c "from morphoflow_ihc.engine import open_checkpoint; m,p,s=open_checkpoint(r'$Checkpoint','cuda'); assert s['step']==100; assert p is not None; assert s['config']['antialias_filter']=='binomial3'; assert s['config']['dab_alignment_max_shift']==16; assert 'optimizer' in s and 'critic_optimizer' in s and 'flow_optimizer' in s; print('checkpoint restore OK; step',s['step'])"
if ($LASTEXITCODE -ne 0) { throw "Checkpoint restore failed" }
Get-FileHash $Checkpoint -Algorithm SHA256 |
  Out-File (Join-Path $Run 'checkpoint_sha256.txt')
```

The smoke run validates execution only. Do not calculate or interpret FID/Rave
from a 100-group checkpoint as evidence of image-quality efficacy.

For the 100-group run, the operational pass criteria are: exactly 100 groups
completed; finite losses and gradients; zero skipped generator/critic updates;
no traceback or CUDA error; and successful checkpoint restore with the
candidate settings and joint optimizer states intact. PPO signal or alignment
confidence need not exceed an arbitrary cutoff: record the values and flag
degenerate/non-finite diagnostics, but do not drop difficult or low-confidence
examples.

## Image-quality efficacy is a separate gate

If the purpose is to claim that this method improves the output, a sufficiently
trained checkpoint from this candidate must be evaluated on the same frozen
development pairs with the same inference seed, FID backend, and Fiji Rave
procedure as its reference checkpoint. Use the repository evaluator and
existing frozen development cache/split; do not use a new hand-picked image
subset. Compare only the requested primary metrics: **FID lower is better and
Rave higher is better**. Record Rc/Rp as Rave components and the FID sample
count/backend. The evaluator also writes SSIM/PSNR for compatibility; do not
use them as this project's decision criteria.

The before/after comparison must use the same image pairs, marker, checkpoint
training budget, inference seed, and metric implementations. Report paired
per-image Rave deltas where available; do not infer a reliable FID gain from a
small cohort or compare numbers produced by different FID backends. Use an
already frozen acceptance threshold if one exists. If no threshold was frozen,
report the measured deltas without claiming that the candidate passed an
efficacy gate.

Do not run this image-quality stage on the 100-group smoke checkpoint. If no
sufficiently trained candidate checkpoint exists, write `FID/Rave: not run`
and keep efficacy unverified. A code smoke pass alone is not grounds to claim
the image problems are fixed.

## Git result report

After completing the engineering preflight, create a results branch from the
candidate branch and upload only a sanitized report under
`artifacts/spatial_structure_dab_preflight_20261213/`. Include:

- branch/commit, clean-worktree status, Python/PyTorch/CUDA/GPU versions;
- pytest, compile, whitespace, and candidate-config check results;
- training-cache index hash, config hash, completed groups, elapsed time, and
  peak observed GPU memory;
- finite-loss and skipped-update counts, PPO/alignment diagnostics, checkpoint
  step/config/optimizer restore result, and checkpoint SHA-256;
- FID and Rave status and values, or explicitly `not run` with the reason.

Do not upload checkpoints, generated images, raw image identifiers, or local
machine paths. Run `git diff --check` before committing and verify the remote
branch head after pushing. Stop after the preflight; do not launch the formal
50-epoch job automatically.
