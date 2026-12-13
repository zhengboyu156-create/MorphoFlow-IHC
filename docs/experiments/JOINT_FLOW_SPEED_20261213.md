# 联合训练提速与本地 GPU 核验

适用于 `configs/mist_her2_spatial_dab.json`，基线为 [bbb1c96](https://github.com/zhengboyu156-create/MorphoFlow-IHC/commit/bbb1c9653410f3cdd9e4e3ef7c77e7087062c387)。这次只改计算和存储方式。四步 Euler、完整反事实 PPO、DAB 目标、PatchNCE、PatchGAN、梯度对齐与裁剪、随机种子、精度和 40+10 轮日程均保留。配置文件和 checkpoint 格式不变。

## 本地 Codex 直接执行

在已配好 PyTorch CUDA 的仓库根目录打开 PowerShell。沿用上次 100 组预检用的 4,642 对官方训练缓存。用现有启动记录找到该目录并设为 `$Cache`，核对 `index.json`。上次记录的 SHA-256 为 `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`。只读训练缓存，无需原预检权重、Fiji 或测试图。

```powershell
git fetch origin perf/retain-flow-activations-20261213
if ($LASTEXITCODE -ne 0) { throw "Fetch failed" }
$Work = Join-Path 'D:\2222' ("morphoflow-speed-code-" + (Get-Date -Format yyyyMMdd-HHmmss))
git worktree add --detach $Work FETCH_HEAD
if ($LASTEXITCODE -ne 0) { throw "Worktree failed" }
Set-Location -LiteralPath $Work
git rev-parse HEAD
git cat-file -e "bbb1c9653410f3cdd9e4e3ef7c77e7087062c387^{commit}"
if ($LASTEXITCODE -ne 0) { throw "Fetch the baseline commit first" }
Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $Cache 'index.json')
$Run = Join-Path 'D:\2222' ("morphoflow-speed-run-" + (Get-Date -Format yyyyMMdd-HHmmss))
python -m scripts.benchmark_joint_speed --cache "$Cache" --output "$Run" --maps-protocol --device cuda --retain-flow-activations 2 --steps 8
if ($LASTEXITCODE -ne 0) { throw "Inspect the console, logs and summary in $Run" }
```

脚本自动从 Git 取出基线代码，依次启动基线、候选、基线重复对照三个独立进程。每个进程从同一种子执行 11 次更新，前 2 次预热，中间 8 次计时，末次做额外诊断与保存。基线重复对照用来估计同一 GPU 上逐位差异的自然波动。计时前后同步 CUDA，排除预热和末次写盘。脚本只在新目录写测速产物，不覆盖旧权重，不启动 50 轮训练。

查看 `summary.json` 和三份日志，报告以下信息。

- `baseline.seconds_per_update`、`candidate.seconds_per_update`、`speedup` 与 `time_saved_percent`。倍率大于 1 表示当前卡在这次测量中更快。也记录 `baseline_repeat.seconds_per_update`，用于观察计时波动。折算总时长时，秒数乘 232,100 再除以 3,600，另计保存和诊断开销。
- `peak_allocated_bytes`、`peak_reserved_bytes` 各除以 1,073,741,824 即 GiB。本机 16 GB RTX 5070 Ti 的实测建议从 2 开始：峰值保留显存约 9.07 GiB。保留 3 次稍快，但峰值保留约 11.61 GiB；只在实测余量充足时选择。若显存紧张可降为 1，4 是当前四步配置的上限。
- `logged_update_comparison` 和 checkpoint 差异同时报告 A/B 与 A/A 的逐位相等状态及差异数量。checkpoint 检查覆盖模型、策略和三个优化器，并核验张量形状、类型及有限值。GPU 上逐位不等不会单独让测速脚本返回失败；脚本仍会将漂移标成未判定，必须连同基线重复对照审阅。A/A 一次重复只能估计波动，不能证明算法等价。脚本仍会因训练未完成、设置或缓存不匹配、安全事件、非有限值、checkpoint 元数据不一致或候选工作区脏而失败。
- 把 A/B 与 A/A 的漂移量级并列报告；相近只说明本次观察与 GPU 重复运行波动相符，不证明数学或长程等价，也不等于画质等价。16 GB RTX 5070 Ti 可从 `--retain-flow-activations 2` 开始；若选择 3，接受额外显存成本并确认余量。已有同配置正式权重仍可通过 `--resume` 续训。该参数只在本次进程生效，每次启动都要显式传入。省略或设为 0 恢复原有激活重算方式，通用的重复计算清理仍会生效。

## 为什么能少算

设监督桥接损失为 C，终点 DAB 项为 E，辅助项之和为 A。原版需要两套梯度，分别为 ∇(C+E) 和 ∇(C+E+A)。两者中的 ∇C 完全相同，桥接路径与生成轨迹只共享参数。开启加速时，在 FP32 无缩放、梯度对齐有效的条件下，先独立求 ∇C 并释放桥接计算图，再在对齐前把它加回两套梯度。保留的激活只供本组反向使用，不跨组复用。混合精度的梯度路径保持原方案。

当前 512×512 配置下，普通训练组、batch 1 的 U-Net 调用次数如下。含重算的次数按进入 U-Net 计，PyTorch 的非重入重算可能在最后一层前停止。诊断组另有 8 次无梯度调用。

| 保留次数 | PPO 无梯度 | 桥接及生成前向 | 反向触发重算 | 合计 | U-Net 反向次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 10 | 5 | 10 | 25 | 10 |
| 1 | 10 | 5 | 6 | 21 | 9 |
| 2 | 10 | 5 | 4 | 19 | 9 |
| 3 | 10 | 5 | 2 | 17 | 9 |
| 4 | 10 | 5 | 0 | 15 | 9 |

同时复用完整策略轨迹的误差网格和表达加权图，细尺度支持率计算跳过未使用的含量分数。固定滤波核和小型染色常量按设备与类型缓存，不缓存样本。梯度投影依旧用 FP64，减少逐参数类型转换。调用次数降幅不能直接换算成训练耗时降幅。

## 本轮已完成的验证

运行环境为 PyTorch 2.7.1 CPU。仓库配置未改，`mist_her2_spatial_dab.json` 的 LF 版本 SHA-256 为 `8004e9b64729fe041c99d983fb191c4faf0ee62e916950a16db548f13e3bb03b`，转为 CRLF 后为 `635438cd2305ebb9fc68098b7e9800be7f0c066d3695ebf64ec7e24e9afa1248`，对应此前 Windows 预检记录。

- CPU 全套回归 151 项通过。原版在这里收集 145 项，另一个位移扫描用例只在 CUDA 可用时收集。新增 6 项覆盖两次梯度对齐输入、重算次数、无终点项、推理后反传和优化器差异检测。64 px 单测强制启用原生重算路径，分别检查保留 1、3、4 次时的两套梯度、更新、优化器和随机状态，容差为零。
- 从 4 对真实训练图的小缓存取样，原尺寸训练裁块 512×512、FP32、batch 1、seed 1234、4 个 CPU 线程，保留 1 次。这里没有使用要求 4,642 对的 MAPS 模式。用 U-Net 入口钩子测到首组无梯度调用仍为 18 次，带梯度调用由 15 降到 11。包含额外诊断的单组耗时 74.31 → 71.99 秒，进程峰值 RSS 约 4.49 → 6.87 GiB。早期仅保留激活、未拆出桥接梯度的版本耗时 82.88 秒。单组时间受 CPU 调度影响，不能代表稳定吞吐。
- 首组和使用旧版首组权重续跑的第 2 组，每组完整日志的 53 个字段一致。首组对应 `bbb1c96`，第 2 组对照复用 `3df7338` 的历史结果，两提交之间只有文档差异。新旧 checkpoint 文件逐字节一致，SHA-256 分别为 `b17df43441e815fc4c68943a197e0c3ab8e58ca0418171664b1ebab01ae21483` 和 `70c58fcab1aa3be486ce603142c684894f3b976aa05afe5f98aea9d65a99bda1`。
- 新旧代码分别读取对应的第 2 组权重，对同一张训练集 H&E、同一噪声、开启策略做 1024×1024 推理。两张图的 RGB 像素与导出 DAB 数组均无差异。PNG 的 SHA-256 为 `47c8d61d46b815153afcc1be444af23bc170ffb19301d70ee570d2a68c155824`。
- 另用 96 px 裁块、16 px 策略区域、32 px 奖励区域、2 个 CPU 线程验证测速脚本。两次运行每版本各 8 次更新，计时 5 次更新，分别从 2.595 降至 2.064 秒/更新、从 2.090 降至 1.883 秒/更新。每次 1,016 个状态张量全部一致。该小尺寸不会触发原生 512 px 的激活重算，不能按这个比例推算 GPU 收益。

目标 GPU 上保留 2/3 次激活的短程速度、显存和 A/A 数值对照见[复验结果](https://github.com/zhengboyu156-create/MorphoFlow-IHC/tree/run/retain-flow-activation-speed-recheck-20261213)。未使用官方测试图，未启动 50 轮训练，未评估 FID 或 Fiji Rave。短程更新一致或 A/A 漂移相近都不能保证完整训练的指标相同。
