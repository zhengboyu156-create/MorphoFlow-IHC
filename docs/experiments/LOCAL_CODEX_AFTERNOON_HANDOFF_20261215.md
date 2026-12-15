# 2026-12-15 下午代码改动与本地 Codex 交接

## 交付位置

本次三轮修改按顺序进入同一条提交链。最新代码位于 `feat/flow-sensitivity-control-variate-20261215`，代码提交 `535901a79f27e2def87526c8f06db446a24f84e9`。后两轮包含前一轮的代码。

| 轮次 | 提交 | 主要内容 |
| --- | --- | --- |
| 1 | [c3a04a6](https://github.com/zhengboyu156-create/MorphoFlow-IHC/commit/c3a04a62f286db9ee280cb58d9045e60580d5bd2) | DAB 导数卷积融合与辅助梯度投影开销优化 |
| 2 | [24066e6](https://github.com/zhengboyu156-create/MorphoFlow-IHC/commit/24066e64b6444b00212ee6f131d32d87039a8eab) | 均匀及成本自适应反事实时间步采样，重要性加权 |
| 3 | [535901a](https://github.com/zhengboyu156-create/MorphoFlow-IHC/commit/535901a79f27e2def87526c8f06db446a24f84e9) | 单位 Jacobian 近似与随机精确校正 PPO 代理目标 |

## 文件清单

### 算法代码

- `morphoflow_ihc/spatial_dab.py` 合并局部结构距离的五个导数卷积，跳过未使用的目标导数。
- `morphoflow_ihc/engine.py` 优化辅助梯度投影与同步检查，保存和恢复自适应采样历史。
- `morphoflow_ihc/config.py` 增加采样、敏感度及校正概率配置，默认维持原始精确全步行为。
- `morphoflow_ihc/trajectory.py` 实现时间步抽样、重要性权重、敏感度近似和随机精确代理损失校正。

### 配置

- `configs/mist_her2_spatial_dab_state_detail_uniform_cf.json` 均匀单步精确反事实。
- `configs/mist_her2_spatial_dab_state_detail_cost_adaptive_cf.json` 成本与历史动作梯度代理自适应采样。
- `configs/mist_her2_spatial_dab_state_detail_sensitivity_cf.json` 均匀采样加敏感度近似，精确校正概率为 0.25。

### 测试与测速

- `tests/test_joint_performance_equivalence.py` 算子值与梯度对照。
- `tests/test_counterfactual_sampling.py` 采样、重要性权重、梯度期望和历史恢复。
- `tests/test_flow_sensitivity.py` 近似、精确校正、裁剪代理梯度和联合更新。
- `scripts/benchmark_joint_kernels.py` 局部算子 CPU/CUDA 测速。
- `scripts/benchmark_counterfactual_sampling.py` 全步与采样 PPO 采集测速。
- `scripts/benchmark_flow_sensitivity.py` 全步、单步与敏感度采集测速和优势近似误差检查，支持已有联合 checkpoint。

### 设计说明

- `docs/experiments/JOINT_KERNEL_PERFORMANCE_20261215.md`
- `docs/experiments/COUNTERFACTUAL_BUDGET_SAMPLING_20261215.md`
- `docs/experiments/FLOW_SENSITIVITY_CONTROL_VARIATE_20261215.md`

## 请本地 Codex 执行

1. 在独立 worktree 获取上述分支。保持当前正式训练进程及目录不变。核对提交、环境和配置。先运行全套 pytest、编译检查及差异检查。
2. 依次运行以下 GPU 测速。使用相同设备、精度和 GPU 负载，记录实际时间。优先使用已训练的兼容联合 checkpoint 检查近似误差。
3. 如 GPU 可用且没有并发正式训练，用相同种子、缓存、batch、FP32、激活保留参数，在独立输出目录测短程完整联合更新耗时与峰值显存。比较全步精确、均匀精确和敏感度配置。记录运行命令与配置哈希。
4. 回传报告、日志摘要、环境与提交哈希到独立结果分支。采集测速使用合成输入，完整训练质量仍需实际数据评估。不要自动启动 50 轮正式训练或覆盖已有 checkpoint。

```powershell
git fetch origin feat/flow-sensitivity-control-variate-20261215
git worktree add --detach ../MorphoFlow-afternoon-20261215 FETCH_HEAD
Set-Location ../MorphoFlow-afternoon-20261215
$env:PYTHONPATH = "."
python -m pytest -q
python -m compileall -q morphoflow_ihc scripts
git diff --check
python scripts/benchmark_joint_kernels.py --device cuda --iterations 20
python scripts/benchmark_flow_sensitivity.py --config configs/mist_her2_spatial_dab_state_detail_sensitivity_cf.json --device cuda --warmup 2 --iterations 10
```

如有兼容的联合权重，可给最后一条命令增加 `--checkpoint <实际路径>`。请确认 GPU 空闲后执行测速。

## 证据边界

本对话环境 CPU 全套 212 项测试通过，数值与梯度检查、CPU 合成测速和断点恢复检查通过。没有 CUDA 整步测速和长期 FID、Rave 结果。四步轨迹理论上全步精确为 15 次逻辑速度场前向，均匀精确平均 10.5 次，敏感度候选在 q=0.25 时平均 9.375 次。额外解码和奖励开销未计入次数。

敏感度近似采用单位 Jacobian，精确校正作用于裁剪后的 PPO 代理目标。固定参数与轨迹时的期望性质不保证实际 Adam 更新或最终画质一致。现有训练不会自动切换到新候选。
