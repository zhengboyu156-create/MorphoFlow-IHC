# 本地 Codex 执行单 · 空间 DAB 配准修复复验

在 `fix/spatial-structure-dab-20261213` 上复验提交 `3df7338` 及后续文档更新。上次 [失败记录](https://github.com/zhengboyu156-create/MorphoFlow-IHC/blob/2536d5b9f62d592cecc4550ba50b00cd938fd927/artifacts/spatial_structure_dab_preflight_20261213/RESULTS.md) 对应旧版 `b60ac28`。请保留原报告和旧权重。这次只做工程预检，完成后停止。

## 1. 获取代码并检查环境

在原仓库用 PowerShell 执行。已有对应提交的干净工作区可直接从版本核验开始。沿用本地配好 CUDA 的 Python 环境。

```powershell
git fetch origin fix/spatial-structure-dab-20261213
if ($LASTEXITCODE -ne 0) { throw "Fetch failed" }
$Worktree = Join-Path (Split-Path -Parent (Get-Location).Path) ("morphoflow-recheck-" + (Get-Date -Format yyyyMMdd-HHmmss))
git worktree add --detach $Worktree FETCH_HEAD
if ($LASTEXITCODE -ne 0) { throw "Worktree setup failed" }
Set-Location -LiteralPath $Worktree
```

从仓库根目录运行。MAPS 测试和训练都使用 `datasets/MIST_HER2/manifest.csv`。若隔离工作区缺清单，先从该提交恢复缺失的清单文件，或沿用与训练缓存记录相符的原始清单。无需复制或读取官方测试图。

```powershell
git status --short --branch
git rev-parse HEAD
git merge-base --is-ancestor 3df7338c975d148ee904f16527815e71c1e7cd8c HEAD
if ($LASTEXITCODE -ne 0) { throw "Missing alignment repair" }
python -c "import sys, torch; print(sys.version, torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw "CUDA unavailable" }
python -c "from pathlib import Path; from morphoflow_ihc.config import read_config; c=read_config(Path('configs/mist_her2_spatial_dab.json')); assert c.antialias_resampling and c.antialias_filter == 'binomial3'; assert c.dab_alignment_max_shift == 16 and c.dab_alignment_tile_size == 128; assert c.flow_objective == 'phase_regional_od_expression' and c.policy_field_mode == 'regional'; assert c.flow_dab_spatial_weight == 0.125 and c.policy_dab_spatial_weight == 0.25; print('candidate config OK')"
if ($LASTEXITCODE -ne 0) { throw "Candidate config check failed" }
python -m compileall -q morphoflow_ihc scripts tests
if ($LASTEXITCODE -ne 0) { throw "Compilation failed" }
git diff --check
if ($LASTEXITCODE -ne 0) { throw "Whitespace check failed" }
python -m pytest -q --tb=short
if ($LASTEXITCODE -ne 0) { throw "Regression suite failed" }
```

全套回归应覆盖以下行为。若仍失败，保留用例名和堆栈，修复后从第 1 节复验。无需改动 2 px 容差或缩小候选搜索半径。

- 原来的 12 px 用例应恢复 `(x,y)=(-10,12)`，并给正确位置更小的 DAB 误差。
- `tests/test_spatial_dab.py` 会在 CPU 和可用的 CUDA 上分别扫过 `[-16,16]²` 内的 1,089 个整数位移。实际搜索在 289 个间隔 2 px 的候选点上进行。另有重叠窗口、平坦纹理和最小可用窗口测试。
- `tests/test_dab_mass_reward.py` 用 64 px 的空间 DAB 夹具覆盖完整 16 px 搜索、训练、保存和推理。实际训练仍裁 512 px。
- 同时保留抗混叠、表达加权、环状膜与条纹/颗粒辨别、PPO 定位、32/64 px 条纹和边界诊断测试。

## 2. 从头运行 100 组 CUDA 更新

从原训练启动记录定位现有 4,642 对训练缓存，将下方 `$Cache` 替换为实际目录。复用此前缓存，记录 `index.json` 的 SHA-256。上次记录为 `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`。如有差异先核对缓存来源。只用训练集，不传 `--resume` 或 `--zero-action`。

`--epochs 50` 保持 MAPS 的学习率日程，`--groups 100` 限定实际更新数。保留这两个参数。使用项目已有的记录工具，`--device cuda` 放在分隔符前。运行目录设在仓库外。

```powershell
$Cache = 'D:\2222\REPLACE_WITH_EXISTING_TRAIN_CACHE'
$Run = Join-Path 'D:\2222' ("morphoflow-alignment-recheck-" + (Get-Date -Format yyyyMMdd-HHmmss))
if (-not (Test-Path -LiteralPath (Join-Path $Cache 'index.json'))) { throw "Training cache index missing" }
if (Test-Path -LiteralPath $Run) { throw "Choose a fresh run directory" }
New-Item -ItemType Directory -Path $Run -ErrorAction Stop | Out-Null
Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $Cache 'index.json')
python -m scripts.verify_joint_local profile --device cuda --report (Join-Path $Run 'train.json') -- train-joint `
  --maps-protocol --cache $Cache --config configs/mist_her2_spatial_dab.json `
  --output (Join-Path $Run 'preflight.pt') --epochs 50 --groups 100 --batch 1 `
  --seed 1234 --amp fp32 --no-time-limit --save-every 25
if ($LASTEXITCODE -ne 0) { throw "CUDA smoke failed. Inspect train.log and train.json" }
```

`train.json` 保存运行信息、缓存和权重哈希、耗时与峰值显存。`train.log` 中正常的分项记录在第 1、25、50、75、100 组。中间保存会滚动覆盖同一文件。全程跳步看累计字段，排查所有 `gradient_safety` 事件、非有限值、CUDA 错误和写盘错误。不能将 5 条分项记录写成 100 次逐步损失检查。

## 3. 核对日志并恢复三个优化器

在同一个 PowerShell 窗口执行，读取第 100 组权重。核验配置、训练来源、更新数、张量尺寸及 Adam 状态。此步无需额外训练。

```powershell
@'
from pathlib import Path
import json, math, sys
import torch
from morphoflow_ihc.config import read_config
from morphoflow_ihc.data import sha256
from morphoflow_ihc.engine import open_checkpoint, flow_optimizers, restore_critic_optimizer

run = Path(sys.argv[1])
report = json.loads((run / "train.json").read_text(encoding="utf-8"))
lines = (run / "train.log").read_text(encoding="utf-8").splitlines()
records = [json.loads(line) for line in lines if line.startswith("{")]
updates = [r for r in records if "flow_loss" in r]
assert report["status"] == "completed" and not report["dirty"]
assert records[0]["groups"] == 0 and records[0]["target"] == 100
assert records[-1]["groups"] == 100 and records[-1]["stop_reason"] == "target_reached"
assert [r["groups"] for r in updates] == [1, 25, 50, 75, 100]
assert records[-1]["ppo_cumulative"]["groups_observed"] == 100
safety = updates[-1]["gradient_safety_cumulative"]
assert safety["critic_updates_skipped"] == safety["generator_updates_skipped"] == 0
for r in updates:
    for field in ("flow_loss", "flow_local_dab_loss", "policy_loss", "nce_loss",
                  "critic_loss", "adversarial_loss", "dab_alignment_confidence_mean",
                  "dab_alignment_boundary_mass_mean", "mean_action_dab_spatial_error"):
        assert math.isfinite(r[field]), (r["groups"], field)
    assert r["critic_nonfinite_gradients"] == r["generator_nonfinite_gradients"] == 0

checkpoint = run / "preflight.pt"
assert sha256(checkpoint) == report["saved_checkpoint_sha256"]
model, policy, state = open_checkpoint(checkpoint, "cuda")
assert state["step"] == 100 and policy is not None
assert model.cfg == read_config(Path("configs/mist_her2_spatial_dab.json"))
assert state["run"]["cache_index_sha256"] == report["cache_index_sha256"]
assert state["run"]["train_pairs"] == 4642 and state["run"]["tf32"] is False
flow, critic = flow_optimizers(model)
actor = torch.optim.AdamW(policy.parameters(), lr=model.cfg.rl_lr, weight_decay=0.0)
flow.load_state_dict(state["flow_optimizer"])
restored = restore_critic_optimizer(critic, state)
assert restored
actor.load_state_dict(state["optimizer"])
for name, opt in (("flow", flow), ("critic", critic), ("policy", actor)):
    assert opt.state, name
    for param, values in opt.state.items():
        for key in ("exp_avg", "exp_avg_sq"):
            assert values[key].shape == param.shape and torch.isfinite(values[key]).all(), (name, key)
    print(name, "state entries", len(opt.state))
print("checkpoint OK", state["step"], report["saved_checkpoint_sha256"])
'@ | python - "$Run"
if ($LASTEXITCODE -ne 0) { throw "Log or checkpoint verification failed" }
```

## 4. 上传结果并结束

在复验提交上新建结果分支，例如 `run/spatial-dab-alignment-recheck-20261213`，将去标识报告写入 `artifacts/spatial_dab_alignment_recheck_20261213/RESULTS.md` 和 `summary.json`。记录以下内容。

- 实测提交、工作区状态、Python、PyTorch、CUDA、显卡、配置与缓存哈希、测试统计和失败原因。
- 完成组数、退出原因、耗时、峰值已分配和保留显存、跳步与非有限梯度、PPO 更新次数、局部 DAB 误差、配准置信度和搜索边界概率。记录低置信度的真实数值，保留所有样本。
- checkpoint 步数、哈希、配置和优化器恢复结果。报告有无 CUDA、日志或文件写入异常。
- 工程预检要求测试通过、到达 100 组、已记录的损失有限、无非有限梯度和生成器/判别器跳步、权重可恢复。失败时注明未执行的后续步骤。

仅提交去标识报告，原始日志含本机路径。权重、图片、原始标识和私有路径留在本地。提交前检查 `git diff --cached --check`，推送后核对远端 SHA。

本轮将 FID/Rave 标为未评估。100 组无法证明实际条纹、膜定位或画质改善。后续画质评估再使用匹配训练预算、固定样本、相同推理种子与指标实现，按 FID 降低和 Fiji Rave 升高判断。使用 `--dev-cache` 时，开发划分必须对应 checkpoint 的训练缓存哈希。此处结束，不自动启动 50 轮训练。
