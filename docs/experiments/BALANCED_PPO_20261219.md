# HER2 区域表达 PPO 候选

针对 step 54,500 观察到的强染偏淡和部分弱染过染，新增可选的参考表达加权。原配置保持原有行为。新配置从完整轮廓候选出发，启用 `policy_mass_balance=1` 和 `policy_underestimate_weight=1.5`。

## 距离和信用

在每个区域设预测浓度为 p，参考浓度为 q，标记尺度为 s，面积为 a。原区域误差为 (p-q)^2/(p+q+s)。候选用 q/(q+s) 的平方表示高表达程度，用其补数的平方表示低表达程度。分别按参考面积均值加 0.05 归一化，混合后再次按面积归一化。权重由参考决定。对 p<q 的误差乘 1.5。区域误差按面积平均并除以 s，原有局部轮廓距离仍以 0.25 加入奖励距离。奖励仍为 1/(1+D)。

空间信用图使用同一误差与权重，保持其像素和等于标量区域距离。PPO 的时间采样、敏感度校正和 KL 回溯保留。系数是待验证的候选值，可能增加假阳性风险，需同时关注低表达误染。此修改不会直接校准 RGB 色基或保证膜连通性。

## 验证范围

6 项新增测试通过，含标量与空间信用一致性、空阳性区域、欠染梯度和小尺寸联合 PPO 更新。另运行现有相关测试。4 个训练裁块的合成 0.6/1.0/1.4 倍浓度探针中，欠染梯度均为负，过染为正，精确参考为零。结果见 [CPU 探针](../../artifacts/balanced_ppo_preflight_20261219/cpu_probes.json)。这些是公式检查，尚无新模型的 FID、Rave 或真实膜染质量证据。

## 本地预检

使用独立输出目录和原训练缓存。已有 checkpoint 的配置与新候选不同，默认续训校验会拒绝；如需迁移须显式设计并记录策略与优化器迁移，避免混淆实验。

```powershell
python -m scripts.check_balanced_ppo_reward --cache "D:\PATH_TO_CACHE" --config configs/mist_her2_contour_balanced_ppo_pilot.json --count 16
python -m morphoflow_ihc train-joint --device cuda --cache "D:\PATH_TO_CACHE" --config configs/mist_her2_contour_balanced_ppo_pilot.json --output "D:\NEW_BALANCED_PPO_PREFLIGHT\joint.pt" --maps-protocol --epochs 50 --groups 100 --seed 1234 --batch 1 --amp fp32 --workers 4 --retain-flow-activations 2 --save-every 20 --no-time-limit
```

正式效果需检查固定开发集上的 FID、Rave/Rp、强弱表达分组偏差和膜纹理。已使用的官方测试集仅适合作探索性分析。
