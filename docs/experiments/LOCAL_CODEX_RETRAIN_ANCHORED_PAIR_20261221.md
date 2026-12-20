# 本地 Codex 任务 · MorphoFlow-IHC 从头重训

用户已要求重新训练。请在本地 RTX 5070 Ti 上实际启动一次完整 50 轮训练，核实首批更新后报告，随后让进程持续运行。保留旧实验、日志与权重。

## 锁定版本与改动

- 仓库 `zhengboyu156-create/MorphoFlow-IHC`，分支 `feat/constrained-local-depth-ppo-20261220`。拉取该分支，在独立工作树检出代码提交 `356ad17e4d6e18a8f401c5658d388dd9d63bbcb2`。若工作树缺少 `datasets/MIST_HER2/manifest.csv`，从同一提交恢复该跟踪文件。不要覆盖本地修改。
- 使用 `configs/mist_her2_local_depth_balanced_pilot.json`。相对 `mist_her2_local_depth_ppo_pilot.json` 只改两处。第一处为 `auxiliary_gradient_mode=cfm_anchor`，在共享 U-Net 上先清除反向分量，再限制额外梯度范数。生成器仍为 Flow（CFM + 空间 DAB）、PatchNCE、对抗项，启用的显式系数均为 1，互斥全局 DAB 量项关闭。
- 第二处为 `policy_counterfactual_sampling=paired_last`，精确对照末步和一个早期步骤，按入选概率校正。冲突时尝试共同下降方向。保留局部 DAB 深度改善、质量代理不劣于采样时和四步最大联合 KL 不超过 0.05 的约束。策略仍仅控制 DAB，沿用颜色与结构奖励设置。
- [CPU 预检](ANCHORED_PAIR_PREFLIGHT_20261221.md) 有 334 项通过和两步断点恢复。四个裁块上的接受率仅反映该小样本的机制检查，不能作为画质收益或 CUDA 吞吐证明。

## 执行

1. 检查现有训练进程、命令、GPU 占用和剩余磁盘空间。如果此次新任务已启动，不要重复创建。若仍有旧版 MorphoFlow 训练占卡，先核实身份并在安全保存点保留可读 checkpoint，再正常停止被替换的旧实验。不得终止其他任务或删除旧目录。若无法安全交接，报告具体原因。
2. 沿用本机已验证的 CUDA Python 环境和 MIST-HER2 官方 4,642 对训练缓存。从之前的正式启动记录定位缓存，核对缓存索引和 manifest，禁止使用 4 对烟测缓存。运行 `python -m pytest -q tests/test_anchored_pair.py` 并检查 CUDA 可用。保留 MAPS 校验，50 轮采用 40 轮恒定学习率和 10 轮衰减，FP32、关闭 TF32、batch 1、seed 1234、512 px 裁块。
3. 在该工作树根目录使用下列 PowerShell 命令。将环境变量 `MORPHOFLOW_MIST_CACHE` 设为已核实的缓存目录。输出目录必须全新，若已有同名目录先核对是否已启动，保留原有内容。本次从随机初始化开始，禁止加载旧模型或优化器，不设置 `--groups`、`--resume`、`--zero-action`。沿用 workers 4 和保留 2 次激活。首次正式更新同时检查 CUDA 链路，无需另做一轮训练。

```powershell
$ErrorActionPreference = 'Stop'
$Cache = $env:MORPHOFLOW_MIST_CACHE
if (!$Cache -or !(Test-Path -LiteralPath (Join-Path $Cache 'index.json') -PathType Leaf)) { throw 'Check the verified training cache' }
$Run = 'D:\2222\formal_her2_anchored_pair_seed1234_20261221'
if (Test-Path -LiteralPath $Run) { throw 'Inspect existing run before launching' }
$Python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
& $Python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'CUDA unavailable' }
New-Item -ItemType Directory -Path $Run -ErrorAction Stop | Out-Null
$TrainArgs = '-u -m morphoflow_ihc train-joint --config configs/mist_her2_local_depth_balanced_pilot.json --cache "{0}" --output "{1}\latest.pt" --device cuda --amp fp32 --maps-protocol --batch 1 --workers 4 --seed 1234 --epochs 50 --no-time-limit --save-every 500 --retain-flow-activations 2' -f (Get-Item -LiteralPath $Cache).FullName.TrimEnd('\'), $Run
$TrainArgs | Set-Content -LiteralPath "$Run\args.txt"
git rev-parse HEAD | Set-Content -LiteralPath "$Run\commit.txt"
$Process = Start-Process -FilePath $Python -WorkingDirectory (Get-Location).Path -ArgumentList $TrainArgs -RedirectStandardOutput "$Run\train.jsonl" -RedirectStandardError "$Run\stderr.log" -PassThru
$Process.Id | Set-Content -LiteralPath "$Run\pid.txt"
```

## 启动验收与回报

- 检查 `train.jsonl` 的 `event=start`。起始 groups 为 0，target 为 232100，train_pairs 为 4642，tf32 为 false，full_path_ppo_update 为 `paired_last_constrained_v1`，effective_config_sha256 为 `3905ec4a5777cabc5e99ccf9fadc0739c13a49c3c6a8696231c264ff397b9111`。保留缓存哈希及实际环境记录。
- 确认进程仍在运行且出现 groups=1 的更新记录。检查 loss、梯度和 KL 有限，生成器和判别器无跳步，查看 stderr。报告 PID、GPU、当前步、运行目录、版本、首批梯度范数和策略接受次数。仅出现 PID 或 start 事件时不能宣称首批成功。单批策略跳过允许发生，不放宽质量约束。
- 后续核验首个周期保存点 step 500 可读。仅允许同一次新实验意外中断后从其核验通过的 checkpoint 恢复，保留既有日志。不要把任何旧实验当成该任务的恢复点。记录真实吞吐、累计策略接受、异号优势、改向、KL 回退和梯度异常。达到 step 232100 且记录 target_reached 后再报告完成。权重和图像保留在本机。
