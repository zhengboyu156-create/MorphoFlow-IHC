# 本地 Codex 执行单：PPO 信号与短训效应分离

> **已被后续实现取代。** 本文按硬可行性门控、奖励差阈值跳过和 KL 回滚描述旧代码，不适用于 `soft PPO` 更新。请改用 [`LOCAL_CODEX_SOFT_PPO_VALIDATION_20261203.md`](LOCAL_CODEX_SOFT_PPO_VALIDATION_20261203.md)；本文只保留旧方案的审计背景。

## 任务目的

请在本地 MorphoFlow-IHC 工作树核验并执行本单，回答两个分开的问题：

1. 当前 1,000 组是否因只覆盖约 0.29 遍训练集而过早，导致生成器整体噪声偏大？
2. 在相同的一遍训练预算下，PPO 是否真的帮助联合生成器；Full-path 信用分配是否优于 guarded `counterfactual_time`？

这不是正式训练授权。**不得启动 MAPS 50 轮正式训练，不得用官方测试集选模型或调参。** 这次 Full-path 两种子 1,000 组筛选已失败，现有结果不能支持继续长训。最新失败报告见 [Full-path pilot](https://github.com/zhengboyu156-create/MorphoFlow-IHC/blob/run/full-path-counterfactual-validation-20261203/artifacts/full_path_counterfactual_validation_20261203/RESULTS.md)。

本单要求只改进 PPO 过程统计，不改 PPO 奖励、动作幅度、裁白门控或 MAPS 阈值。若本地检查发现算法 bug，先单独记录证据、加回归测试并修复；不要为让候选过门槛而调参。

## 本分支预期改动

- `morphoflow_ihc/engine.py`：`train-joint` 输出从本次进程开始累计的 PPO signal、有效组数、接受更新次数、KL 回滚、可行性门控拒绝率及 Full-path 优势摘要。
- `morphoflow_ihc/trajectory.py`：把 KL 超限回滚次数与接受更新分开记录。
- `tests/test_policy_training_diagnostics.py`：验证累计统计的批次加权、zero-action 空统计和非法值检查。
- 本地Codex应先检查这些改动是否与实际代码一致；不一致则更新本文或实现，不能照抄旧字段名。

累计值的 `scope` 是 `since_process_start`。从 checkpoint 恢复训练时它从零重新计数，必须把 resumed portion 与此前日志分开，不得误报成整段训练累计值。

## 1. 环境与代码测试

先核对分支、提交、工作树和本地文件，不覆盖已有改动。记录 Python、PyTorch、CUDA、GPU、Fiji、FID 与图像依赖版本。若没有兼容的 CUDA/PyTorch、训练 cache 或 Fiji，明确停止受影响的阶段，不用 CPU 结果代替 GPU 结论。

运行：

```bash
git status --short --branch
git rev-parse HEAD
python --version
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA device')"
python -m compileall -q morphoflow_ihc scripts tests
python -m pytest -q tests/test_policy_training_diagnostics.py tests/test_pipeline.py tests/test_maps_evaluation.py
python -m pytest -q
git diff --check
```

检查每个有 PPO 的 `train-joint` 日志都包含 `ppo_cumulative`，其 groups 计数与实际跑过的 batch 数相符；zero-action 臂应明确显示零个 PPO 观测组，而不是被误记为“PPO 全部无信号”。对累计统计至少做一次 3–5 组的 CPU 单测/小型 smoke，并检查中断/恢复的统计范围标注。

## 2. 固定一遍训练的三臂、两种子对照

### 数据与预算

- 复用 Full-path pilot 的同一 3,424 对训练 cache；`--groups 3424 --batch 1` 正好是一遍 cache。
- 复用已有 123 对、16 个保留来源前缀的开发集和相同预处理/评估协议，以便与 1,000 组结果看趋势。此开发集已被多次查看，只作探索诊断，不能当确认性测试。
- 核实训练 cache 的来源前缀与开发集完全不重叠，并记录 cache/split SHA-256。来源前缀不是已核实患者身份。
- 两种子 `1234`、`5678`，FP32，相同 pair 顺序、初始 seed、训练预算、初始化和采样设置。

### 实验臂

每个 seed 从头运行以下三臂：

1. `zero_action`：用 guarded 配置，额外加 `--zero-action`。Flow/critic 训练照常，PPO 不训练，policy 不引导 Flow 辅助轨迹。
2. `guarded_time`：`configs/mist_her2_counterfactual_gamut_guard.json`。
3. `full_path`：`configs/mist_her2_full_path_counterfactual.json`。

开始训练前，脚本检查 guarded 与 full-path JSON 除 `policy_trajectory_mode` 外逐字段相同；不相同则停下修正。输出目录全新且按 seed/arm 区分。示例命令：

```bash
python -m morphoflow_ihc train-joint --cache "$TRAIN_CACHE" \
  --config configs/mist_her2_counterfactual_gamut_guard.json \
  --groups 3424 --epochs 50 --batch 1 --seed 1234 --amp fp32 --no-time-limit \
  --output "$RUN/zero_action_seed1234.pt" --zero-action

python -m morphoflow_ihc train-joint --cache "$TRAIN_CACHE" \
  --config configs/mist_her2_counterfactual_gamut_guard.json \
  --groups 3424 --epochs 50 --batch 1 --seed 1234 --amp fp32 --no-time-limit \
  --output "$RUN/guarded_time_seed1234.pt"

python -m morphoflow_ihc train-joint --cache "$TRAIN_CACHE" \
  --config configs/mist_her2_full_path_counterfactual.json \
  --groups 3424 --epochs 50 --batch 1 --seed 1234 --amp fp32 --no-time-limit \
  --output "$RUN/full_path_seed1234.pt"
```

按同样参数跑 seed `5678`。保留每个 JSON 日志行及 checkpoint SHA-256。汇报 PPO 累计有效组比例、mean informative fraction、接受优化 pass、KL 回滚、可行性拒绝率和 LOO advantage；zero-action arm 的 PPO 统计应是 not applicable/zero observation groups。记录耗时与 GPU 峰值显存，不能用抽样显存读数冒充 peak。

若 guarded 和 full-path 仍大多数组 `signal_fraction=0`、门控拒绝接近 1.0，停止继续增加 Full-path 预算；报告这是当前奖励/门控组合下学习信号不足，不要自动放宽保护门槛。

## 3. 同一开发集的指标评估

六个 checkpoint 用同一个冻结开发集、固定推理 seed 和 `scripts.evaluate_maps.py` 评估。guarded 与 full-path 各做策略 on/off；zero-action 只做一次，因为 checkpoint 的 `run.zero_action` 会让 evaluator 禁用策略。产出 SSIM、PSNR、FID、Fiji Rave、Rc/Rp、组织内裁白、H&E edge cosine、逐图 CSV、FID 权重哈希和 Fiji 覆盖核验。

示例评估命令；每个 output 和 Fiji work 路径都要按 arm/seed 改成独立新目录：

```bash
python -m scripts.evaluate_maps --dev-cache "$DEV_CACHE" --split "$DEV_SPLIT_JSON" \
  --checkpoint "$RUN/guarded_time_seed1234.pt" --device cuda \
  --fiji "$FIJI_LAUNCHER" --fiji-work-root "$RUN/fiji/guarded1234_on" \
  --output "$RUN/eval/guarded1234_on"

python -m scripts.evaluate_maps --dev-cache "$DEV_CACHE" --split "$DEV_SPLIT_JSON" \
  --checkpoint "$RUN/guarded_time_seed1234.pt" --device cuda --disable-policy \
  --fiji "$FIJI_LAUNCHER" --fiji-work-root "$RUN/fiji/guarded1234_off" \
  --output "$RUN/eval/guarded1234_off"
```

对 full-path 重复 on/off；zero-action checkpoint 按普通命令评估一次，其 `run.zero_action` 会让 evaluator 关闭 policy。

对比需分开解释：

- **训练期 PPO 是否改善生成器：**PPO 臂的 `--disable-policy` 结果对 zero-action checkpoint。两边推理都不启用策略，主要差异是训练期间是否更新/应用过 PPO。
- **推理期策略均值是否有贡献：**同一 PPO checkpoint 的 policy-on 对 policy-off。
- **Full-path 信用分配是否优于现有机制：**Full-path 对 guarded `counterfactual_time`，分别比较 policy-off 和 policy-on。

同一 checkpoint on/off 只测推理期策略均值的直接贡献，不可替代训练期对照。对每个预注册的 PPO-on/off 与训练臂 pairwise contrast，沿用以下工程筛选边界，逐种子判定，不能平均种子掩盖失败：

- Rave 增益至少 `+0.010`。
- Rc、Rp 各自不得下降超过 `0.010`；SSIM 不得下降超过 `0.005`。
- PSNR 不得下降超过 `0.20 dB`；FID 不得增加超过 `2.0`。
- 组织内裁白不得增加超过 `0.010`（绝对比例，即 1 个百分点）；H&E edge cosine 不得下降超过 `0.005`。

在看本轮指标前，把上述每个比较的方向、分母、逐 seed 通过规则写入新结果目录的 `screening_rules.md`。这些是工程筛选阈值，不是临床阈值。SSIM/PSNR/FID/Rave 的具体计算完全沿用仓库 evaluator，不临时替换实现。

若单遍训练后图像仍噪，但 PPO 与 zero-action 差异不稳定，结论应为“单遍仍不足以判断最终收敛；PPO 效果未证实”，不能据此放行长训。若只有 full-path 的训练信号仍被门控压到近零，且没有指标收益，应停止 full-path 机制。只有两种子均通过冻结筛选，才提出后续更长的来源级确认实验；本单本身不批准 50 轮正式训练或官方测试。

## 4. 结果归档

创建 `artifacts/ppo_zero_guarded_fullpath_onepass_<YYYYMMDD>/`，至少包含：

- `RESULTS.md`、`screening_rules.md`、机器可读 `summary.json`。
- 六臂训练日志、十次评估的汇总/逐图指标、Fiji 完成标记与行数核验。
- seed、代码 commit、config/cache/split/checkpoint/FID 权重/Fiji launcher/macro 哈希。
- 训练组数、PPO 累计统计、耗时、GPU 型号/显存和测试命令结果。
- 明确列出失败、缺项与最大局限；不上传权重、图像、逐例身份或患者可识别信息。

请最后向用户分别回答：整体质量是否随一遍训练改善；训练期 PPO 相对 zero-action 是否有一致收益；同权重推理期策略是否另有收益；Full-path 是否仍被门控/低信号卡住；是否达到下一阶段门槛。没有过门槛就明确建议不进入正式训练。
