# MIST HER2 正式训练锁定单：联合 Flow + PPO

本文件更新为联合训练方案。此前的 40 轮 Flow + 10 轮 PPO 两阶段命令仅保留为历史记录；正式运行使用下方 `train-joint` 命令，从随机初始化启动，不能从旧 Flow/PPO checkpoint 续训。

## 锁定设置

| 项目 | 正式值 |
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

## 启动命令

从仓库根目录执行。输出路径必须是全新的，避免覆盖旧两阶段实验：

```bash
python -m morphoflow_ihc prepare \
  --manifest datasets/MIST_HER2/manifest.csv \
  --config configs/mist_her2_quality.json \
  --output data/cache_mist_her2_joint_ppo1

python -m morphoflow_ihc train-joint \
  --cache data/cache_mist_her2_joint_ppo1 \
  --config configs/mist_her2_quality.json \
  --output runs/formal_mist_her2_joint_ppo1_seed1234/joint.pt \
  --device cuda --seed 1234 --batch 1 --amp auto \
  --epochs 50 --no-time-limit
```

准备缓存时确认有 4,642 个训练 pair、官方 test 图像不在 cache entries 中。训练从初始化开始；不要把 Flow-only 或旧的分阶段 PPO checkpoint 作为 `--resume`。恢复联合训练时，必须保持相同缓存、seed、batch、精度、配置和 epoch 计划。短程运行可用 `--groups N` 做诊断，但该输出不是正式 checkpoint，正式训练应使用新的输出目录完整运行。

已核验的格式 4 RGB 缓存可以复用。使用 `--hours` 时，进程在当前更新结束后保存并打印 `stop_reason=time_limit`，可通过 `--resume` 继续。

## 短程推理检查

对同一个留出 H&E，用同一 checkpoint 和 seed 生成两份结果。第二次加 `--disable-policy` 并使用不同输出路径。结合配对 IHC，用 `evaluate` 查看 32 px 和 128 px 的 DAB 覆盖误差，同时查看输出是否有规则条纹。

```bash
python -m morphoflow_ihc infer --checkpoint runs/formal_mist_her2_joint_ppo1_seed1234/joint.pt --image heldout_HE.png --marker HER2 --seed 1234 --device cuda --output policy.png --maps policy.npz
python -m morphoflow_ihc infer --checkpoint runs/formal_mist_her2_joint_ppo1_seed1234/joint.pt --image heldout_HE.png --marker HER2 --seed 1234 --device cuda --disable-policy --output zero.png --maps zero.npz
python -m morphoflow_ihc evaluate --prediction policy.npz --reference heldout_IHC.png --marker HER2 --config configs/mist_her2_quality.json
python -m morphoflow_ihc evaluate --prediction zero.npz --reference heldout_IHC.png --marker HER2 --config configs/mist_her2_quality.json
```

## 运行中与结束后记录

保存代码 commit、工作区状态、锁定配置 SHA-256、官方 manifest/cache index SHA-256、GPU/驱动/PyTorch/CUDA、实际 AMP 精度、总优化组数、Flow/PPO 日志、峰值显存与训练用时。除候选奖励差、有效组比例及 PPO 接受数外，日志还记录同一批次上策略均值动作相对零修正的 128 px 奖励和 32 px 覆盖得分变化。训练批次的得分用于诊断，留出图的策略开关结果用于评估。保留 checkpoint SHA-256。

训练完成并冻结 checkpoint 后，按预先锁定协议在官方 1,000 对 test 上运行一次 1024×1024 全图评测。以连续区域 support MAE 和 DAB 量误差为主要区域指标；同时报告输出裁剪/饱和与预定示例。官方 test 不参与阈值、参数或 checkpoint 选择。患者级独立性不能由文件名前缀证明。

## 联合入口短程验证

在 PyTorch 2.8 CPU/FP32 上使用两对合成训练图和一对合成留出图。正式画质配置、512 裁块、batch 1，按 50 轮计划运行 3 个 minibatch。35 项自动化测试通过，其中包含限时保存续训、均值动作诊断和全局注意力分块的数值检查。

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
