# PPO 反事实预算采样

基于提交 c3a04a62f286db9ee280cb58d9045e60580d5bd2。原来的全步反事实模式仍为默认值。新配置是独立候选，训练目标和数据配置沿用 state_detail 配置。

## 实现

- `all` 保留所有时间步的零动作反事实。
- `uniform` 每批均匀抽取一个时间步，只重算该步之后的轨迹。
- `cost_adaptive` 使用历史动作均值梯度代理的平方均值 EMA 和计算成本代理分配概率。成本代理为完整轨迹步数、后缀步数与一个终点计算单位之和。均匀混合项保证各步概率大于零。
- 所选步的 PPO 代理损失乘以 `1 / (K * p_t)`。在固定轨迹、固定策略参数和历史概率条件下，未经过梯度裁剪的单次代理目标及其梯度的期望与全步平均相同。梯度裁剪、Adam、多轮更新及训练轨迹会改变实际优化过程。
- 自适应历史随策略 checkpoint 保存和恢复。代理量忽略策略网络的参数 Jacobian，不能视为真实参数梯度范数或实测 GPU 成本。
- 仅支持 `full_path_counterfactual` 和 `regional_mass`。其他奖励模式使用全时间步联合归一化，暂不采样。

这是一种带计算成本的重要性采样方案。实现没有使用最优传输求解器，也没有证明其为最优传输方案。

## 计算量

四步时全步 PPO 使用 10 次逻辑速度场前向。均匀抽样的期望为 5.5 次。加上生成器侧 5 次，逻辑前向数从 15 降到平均 10.5。实际时间受反向传播、终点奖励、设备利用率和其他开销影响。

## 本地检查

在仓库根目录运行以下 PowerShell 命令。

```powershell
$env:PYTHONPATH = "."
python -m pytest -q tests/test_counterfactual_sampling.py
python scripts/benchmark_counterfactual_sampling.py --config configs/mist_her2_spatial_dab_state_detail_uniform_cf.json --device cuda --warmup 2 --iterations 10
```

脚本使用合成输入和相同的随机初始化权重，只测 PPO 采集时间，不测完整联合更新或 FID/Rave。测试时避免与正式训练同时占用同一 GPU。

候选配置为 `configs/mist_her2_spatial_dab_state_detail_uniform_cf.json` 和 `configs/mist_her2_spatial_dab_state_detail_cost_adaptive_cf.json`。先比较相同缓存、种子、FP32、batch 和激活保留设置下的短程联合更新耗时与显存。训练配置不同的 checkpoint 不能直接作为同一配置续训。用独立输出路径保存候选实验。

## 已完成的检查

CPU 全套回归 201 项通过。测试覆盖选中步与全步反事实一致、前向次数、概率与重要性权重、PPO 代理损失和梯度的期望、历史状态断点恢复。合成小尺寸 CPU 测速脚本已运行。当前环境无 CUDA，尚无 GPU 全步耗时或 FID/Rave 结论。
