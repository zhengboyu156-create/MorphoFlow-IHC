# MIST HER2 联合 Flow + PPO 候选实验方案

**当前状态为预实验，正式训练暂缓。** 联合训练从随机初始化开始。放行需要预先锁定的真实留出集消融结果，以及目标 GPU 在 512 裁块训练和 1024 整图推理上的峰值显存记录。 [真实 MIST 短程对照](../../artifacts/preflight_joint_quality_20261130/RESULTS.md)记录当前证据。

## 候选设置

| 项目 | 候选值 |
|---|---|
| 官方数据 | MIST HER2 官方 train 4,642 对；官方 test 1,000 对 |
| 训练缓存 | 仅使用官方 train 4,642 对；准备时核对原图字节数和 SHA-256 |
| 训练输入 | 配对共享坐标随机裁块 512×512，batch 1 |
| 正式评测 | 官方 test 原生 1024×1024 整图 |
| seed / 精度 | 1234 / `auto`（日志记录实际 BF16 或 FP32） |
| 联合训练 | 50 epochs；每个 minibatch 都执行一次 Flow/critic 更新和一次 PPO 更新尝试 |
| 学习率 | 前 40 epochs 恒定，后 10 epochs 线性衰减 |
| Flow 路径 | 4 步 Euler；策略动作在零基第 2 步 |
| 生成器目标 | 染色空间的 64 px 相位分组 CFM + 0.1 边缘 PatchNCE + 0.1 对抗项 |
| 重采样 | U-Net 抗混叠下采样、双线性上采样 |
| PPO | 每状态 4 候选；128 px 四相位区域奖励；`min_reward_spread=1e-5` |
| PPO 速度上限 | `velocity_limit=1.0`，由 `configs/mist_her2_quality.json` 固定 |

每个 minibatch 先用当前生成器采集策略轨迹并尝试更新 PPO，再用更新后的策略生成 PatchNCE 和判别器使用的图像。CFM 直接监督基础速度。奖励差不足时，生成器仍继续更新。

## 匹配预实验

用官方训练集内预先冻结的训练子集和按来源前缀隔离的留出子集。Git LFS 下载的原图应与官方 manifest 的字节数和 SHA-256 一致。保持缓存、随机种子、精度、学习率计划和更新步数一致。以下以同一个画质配置的联合 PPO 和零修正训练臂为例。

```bash
python -m morphoflow_ihc prepare \
  --manifest pilot_manifest.csv --config configs/mist_her2_quality.json --output data/cache_joint_pilot

python -m morphoflow_ihc train-joint \
  --cache data/cache_joint_pilot --config configs/mist_her2_quality.json \
  --output runs/joint_pilot/ppo.pt --device auto --seed 1234 --batch 1 --amp auto \
  --epochs 50 --groups 8 --no-time-limit

python -m morphoflow_ihc train-joint \
  --cache data/cache_joint_pilot --config configs/mist_her2_quality.json \
  --output runs/joint_pilot/zero.pt --device auto --seed 1234 --batch 1 --amp auto \
  --epochs 50 --groups 8 --no-time-limit --zero-action
```

八组更新用于链路检查和小样本筛查。按现有[效能预实验协议](PREFORMAL_EFFICACY_GUIDE_20261128.md)锁定训练预算、留出集合和指标后，逐项比较相位 CFM、抗混叠、染色空间和边缘 PatchNCE。联合 PPO 的评估需同时包含同 checkpoint 策略开关和零修正训练臂，分别测量推理修正和整个训练过程的影响。区域 DAB 指标可反映覆盖与含量，HER2 膜定位需有独立的位置标注或定位指标。

使用 `--hours` 时，进程在当前更新结束后保存并打印 `stop_reason=time_limit`。通过 `--resume` 恢复时，保持缓存、seed、batch、精度、配置、epoch 计划和零修正开关一致。

## 短程推理检查

对同一个留出 H&E，用同一 checkpoint 和 seed 生成两份结果。第二次加 `--disable-policy` 并使用不同输出路径。结合配对 IHC，用 `evaluate` 查看 32 px 和 128 px 的 DAB 覆盖比例和区域平均含量误差，同时查看输出是否有规则条纹。

```bash
python -m morphoflow_ihc infer --checkpoint runs/joint_pilot/ppo.pt --image heldout_HE.png --marker HER2 --seed 1234 --device auto --output policy.png --maps policy.npz
python -m morphoflow_ihc infer --checkpoint runs/joint_pilot/ppo.pt --image heldout_HE.png --marker HER2 --seed 1234 --device auto --disable-policy --output zero.png --maps zero.npz
python -m morphoflow_ihc evaluate --prediction policy.npz --reference heldout_IHC.png --marker HER2 --config configs/mist_her2_quality.json
python -m morphoflow_ihc evaluate --prediction zero.npz --reference heldout_IHC.png --marker HER2 --config configs/mist_her2_quality.json
```

## 运行中与结束后记录

保存代码 commit、工作区状态、锁定配置 SHA-256、官方 manifest/cache index SHA-256、GPU/驱动/PyTorch/CUDA、实际 AMP 精度、总优化组数、Flow/PPO 日志、峰值显存与训练用时。除候选奖励差、有效组比例及 PPO 接受数外，日志还记录同一批次上策略均值动作相对零修正的 128 px 奖励和 32 px 覆盖得分变化。训练批次的得分用于诊断，留出图的策略开关结果用于评估。保留 checkpoint SHA-256。

联合方案通过预实验并完成正式训练后，冻结 checkpoint，再按预先锁定协议在官方 1,000 对 test 上运行一次 1024×1024 全图评测。以连续区域 support MAE 和 DAB 量误差为主要区域指标；同时报告输出裁剪/饱和与预定示例。官方 test 不参与阈值、参数或 checkpoint 选择。患者级独立性不能由文件名前缀证明。

## 联合入口合成图验证

早期验证在 PyTorch 2.8 CPU/FP32 上使用两对合成训练图和一对合成留出图。正式画质配置、512 裁块、batch 1，按 50 轮计划运行 3 个 minibatch。35 项自动化测试通过，其中包含限时保存续训、均值动作诊断和全局注意力分块的数值检查。

| 检查 | 实测 |
|---|---|
| 横纵周期条纹，周期 2、4、8 px | 普通区域 CFM 均为 0；相位分组 CFM 分别为 0.25、1.25、5.25，梯度非零 |
| Flow、PatchNCE、生成器对抗损失 | 分别为 0.0209–0.0227、4.389–4.749、0.676–0.697，均有限 |
| PPO 候选奖励差 | 3 组均超过 `1e-5` 门槛，范围 `1.25e-4`–`3.33e-4`；接受 6 次更新 |
| PPO 均值动作对比零修正 | 训练批次的 128 px 奖励增加 `2.38e-7`–`5.96e-7`，提升很小 |
| 局部 DAB 位置变化 | 人工把一块 DAB 平移 18 px，128 px 覆盖误差为 0，32 px 为 0.0248 |
| 限时保存及续训 | checkpoint 步数为 2 → 2 → 3；到期保存前后权重、优化器状态完全一致，续训后均有更新 |
| 注意力分块 | 4,101 token 的 FP32 注意力输出与原实现最大绝对差为 `4.47e-8` |
| 1024 整图留出推理 | 策略开关两次均生成正确尺寸的 PNG 和有限 DAB 图。CPU 峰值进程内存约 2.0 GiB |
| 同 checkpoint 的策略开关差异 | 32 px 和 128 px 覆盖 MAE 都相同，分别为 0.28307 和 0.22862；292 / 1,048,576 个像素发生变化，最大只差 1 个 RGB 灰阶 |

这些数值使用合成配对图，只用于确认链路、梯度方向和数值量级。CUDA 峰值显存与真实组织图上的画质仍待测量。

## 结论边界

此前 pilot 的正向方向属于探索性结果，不能作为联合训练有效性的确认性证据。正式 test 未评估前不报告最终效能结论。联合训练代码本身也不保证奖励与病理阳性细胞逐个对应；现有 supervision 是配对图像上的区域 DAB 支持/量代理。
