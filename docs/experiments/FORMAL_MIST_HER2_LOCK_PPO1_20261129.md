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
| 生成器目标 | 区域 CFM + 0.1 PatchNCE + 0.1 对抗项 |
| PPO | 每状态 4 候选；128 px 四相位区域奖励；`min_reward_spread=1e-5` |
| PPO 速度上限 | `velocity_limit=1.0`，由 `configs/mist_her2_formal_ppo1.json` 固定 |

联合训练中，每个 minibatch 先用当前生成器采集策略轨迹并更新 PPO；然后用更新后的策略控制同一 minibatch 的 CFM/PatchNCE/GAN 生成器更新。奖励差低于既有门槛时只跳过该 minibatch 的 PPO 更新，生成器更新仍会执行。这里没有新增生成器损失项，也没有改动已有损失系数。

## 启动命令

从仓库根目录执行。输出路径必须是全新的，避免覆盖旧两阶段实验：

```bash
python -m morphoflow_ihc prepare \
  --manifest datasets/MIST_HER2/manifest.csv \
  --config configs/mist_her2_formal_ppo1.json \
  --output data/cache_mist_her2_joint_ppo1

python -m morphoflow_ihc train-joint \
  --cache data/cache_mist_her2_joint_ppo1 \
  --config configs/mist_her2_formal_ppo1.json \
  --output runs/formal_mist_her2_joint_ppo1_seed1234/joint.pt \
  --device cuda --seed 1234 --batch 1 --amp auto \
  --epochs 50 --no-time-limit
```

准备缓存时确认有 4,642 个训练 pair、官方 test 图像不在 cache entries 中。训练从初始化开始；不要把 Flow-only 或旧的分阶段 PPO checkpoint 作为 `--resume`。恢复联合训练时，必须保持相同缓存、seed、batch、精度、配置和 epoch 计划。短程运行可用 `--groups N` 做诊断，但该输出不是正式 checkpoint，正式训练应使用新的输出目录完整运行。

## 运行中与结束后记录

保存代码 commit、工作区状态、锁定配置 SHA-256、官方 manifest/cache index SHA-256、GPU/驱动/PyTorch/CUDA、实际 AMP 精度、总优化组数、每 epoch 的 Flow/PPO 日志（包括 reward spread、signal fraction、accepted/KL）、峰值显存与 wall-clock。保留 checkpoint SHA-256；图像和权重不上传 Git。

训练完成并冻结 checkpoint 后，按预先锁定协议在官方 1,000 对 test 上运行一次 1024×1024 全图评测。以连续区域 support MAE 和 DAB 量误差为主要区域指标；同时报告输出裁剪/饱和与预定示例。官方 test 不参与阈值、参数或 checkpoint 选择。患者级独立性不能由文件名前缀证明。

## 结论边界

此前 pilot 的正向方向属于探索性结果，不能作为联合训练有效性的确认性证据。正式 test 未评估前不报告最终效能结论。联合训练代码本身也不保证奖励与病理阳性细胞逐个对应；现有 supervision 是配对图像上的区域 DAB 支持/量代理。
