# 流敏感度近似与 PPO 精确校正

基于提交 24066e64b6444b00212ee6f131d32d87039a8eab。默认行为仍为精确反事实。候选配置使用均匀时间步采样和 `frozen_flow_cv`。

## 近似

令完整轨迹终点为 $z_K$，所选时间步策略动作带来的 Euler 增量为

$$
d_t=\Delta t\,[v_{\mathrm{guided}}(z_t,t,a_t)-v_{\mathrm{base}}(z_t,t)].
$$

精确反事实需要移除该动作并重新计算后续速度和策略动作。近似终点使用

$$
\hat z_K=z_K-d_t.
$$

它把后续状态传播的 Jacobian 近似为单位阵。后续速度场和策略对状态的变化没有被显式计算，因此近似可能有偏。图像解码、DAB 奖励和质量权重仍按原有公式计算。最后一步没有后缀，直接走精确路径。该方法没有计算真实 Jacobian 或伴随梯度。

## 随机校正

设所选时间步的近似 PPO 代理损失为 $\ell_a$，精确损失为 $\ell_e$，独立校正抽样为 $B\sim\mathrm{Bernoulli}(q)$。使用

$$
\hat\ell=\ell_a+\frac{B}{q}(\ell_e-\ell_a).
$$

再乘时间步重要性权重 $1/(Kp_t)$。代码分别计算两套优势、质量权重和 PPO 裁剪代理，再校正代理损失。未抽中精确校正时不会计算后缀。取 $q=1$ 直接使用原精确路径。

在固定轨迹、参数及采样概率下，校正后的代理目标与梯度在期望上等于精确目标。多轮 PPO 更新、梯度裁剪和 Adam 的实际参数更新不具备相同保证。近似误差大或 $q$ 很小时，估计方差可能显著增加。

## 计算量

四步轨迹、均匀时间步采样、$q=0.25$ 时，理想逻辑速度场调用数为

- 全步精确模式 15 次
- 均匀单步精确模式平均 10.5 次
- 敏感度校正模式平均 $9+1.5q=9.375$ 次

此计数包含生成器侧 5 次前向，不包含额外的图像解码、奖励计算、反向传播和优化器开销。实际训练时间可能没有同比改善。

## 本地检查

在仓库根目录运行 PowerShell 命令

```powershell
$env:PYTHONPATH = "."
python -m pytest -q tests/test_flow_sensitivity.py
python scripts/benchmark_flow_sensitivity.py --config configs/mist_her2_spatial_dab_state_detail_sensitivity_cf.json --device cuda --warmup 2 --iterations 10
```

可以附加 `--checkpoint D:\\path\\to\\joint.pt` 使用已训练的联合权重。脚本使用合成输入，只测采集耗时和优势近似误差。使用真实权重时请确认其配置属于区域含量奖励的全路径 PPO。脚本不会修改权重。

候选配置为 `configs/mist_her2_spatial_dab_state_detail_sensitivity_cf.json`。正式训练前应在独立输出路径测量完整联合更新耗时、显存、近似误差及梯度波动。长期 FID、Rave 和膜定位效果需要实际训练评估。

## 已完成检查

CPU 数值测试覆盖选中步的前向调用次数、精确分支与原结果一致、无校正分支不运行后缀、裁剪区间外的损失与梯度期望、联合更新有限性。合成 CPU 测速脚本已运行。当前环境没有 CUDA，未验证 GPU 全步吞吐或图像质量。
