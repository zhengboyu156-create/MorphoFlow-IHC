# MorphoFlow-IHC 染色修订的本地验证

试验配置为 [mist_her2_spatial_dab.json](../../configs/mist_her2_spatial_dab.json)。以 step 57,001 所用的固定色域版为基线。本次预检用独立输出目录。现有运行的 checkpoint 继续用原配置读写，新配置需要从头训练。

## 代码改动

1. 以完整的光密度色基编码真实 IHC。解码保留原有 RGB 光密度上下界，允许保留第三个颜色分量。CFM 目标及 PatchGAN 的真图来自原始真实 IHC。旧配置仍可用固定 H/DAB 投影。颜色往返检查只验证真实颜色可以被表达。
2. 在现有 CFM 中用局部终点 DAB 误差取代可选的全图终点质量项。CFM 原有的 16 px 分相位 OD 与像素细节监督仍参与训练。局部项复用 PatchNCE 和 PatchGAN 已经使用的四步生成终点。权重 `flow_dab_spatial_weight=0.125` 是候选初值。
3. 将相同的局部误差加到 PPO 主奖励的分母。完整轨迹和每条反事实轨迹共用一个已对齐的参考。主奖励为 `1 / (1 + 区域 DAB 距离 + 0.25 × 局部 DAB 误差)`。DAB 单轴策略在原有动作网格上运行，全轨迹归因保持原定义。局部监督增加池化和张量运算，U-Net 调用次数和生成器三项目标保持原有结构。

局部误差在 2 px 网格上计算。用去除局部均值的 H&E 和参考 IHC 苏木素结构，比较水平和垂直各不超过 4 px 的平移。每个裁块只估计一个位移，所有候选共用有效内部区域。高和低参考 DAB 的连续权重分别归一化，再平均 Huber 误差。零系数少染的分支保留非负 DAB 的正向读数，在 CFM 反向允许把过低的系数往有效范围内推。位移模型针对小平移，组织变形和切片间缺失仍可能影响局部目标。

## 已核验的实现行为

- CPU PyTorch 2.7.1 全套 114 项测试通过。新增回归核对局部目标的梯度方向、零 DAB 分支、已知小平移、同量错位的奖励排序，以及联合训练保存和重载。
- 对 Git 提交 `6056552` 的 12 张原生 `trainB` IHC 做颜色往返。按路径排序，从前 12 个来源各取第一张训练图，核对 Git LFS SHA-256。参考组织掩膜为最大 OD ≥ 0.1，在固定 4 px 网格取 Lab。旧解码组织内每图平均 `a*` 偏差的均值为 **+6.24**，新解码为 **0.00**。新解码在转换回 8 位后，与原始输入逐像素相同。这是颜色往返结果，未使用生成模型权重。
- 上述来源的前 4 对真实训练图完成 CPU FP32 联合烟测。128 px 裁块、batch 1、seed 1234，共 4 组，训练命令用时约 24 秒。损失和局部 DAB 诊断均有限，PPO 完成 8 次优化，生成器和判别器均无跳过更新。重载该 checkpoint 后，约 45 秒生成一张原生 1024×1024 RGB PNG。

## 本地 GPU 链路检查

从 GitHub 拉取本分支。运行 `python -m pytest -q`，再用本机已有的官方训练缓存执行四组 FP32 CUDA 更新。按本地路径设置 `TRAIN_CACHE`、`RUN` 和 `TRAIN_HE`，使用新的输出目录。训练图只来自 `trainA/trainB`。

```bash
python -m morphoflow_ihc train-joint --maps-protocol \
  --config configs/mist_her2_spatial_dab.json --cache "$TRAIN_CACHE" \
  --device cuda --amp fp32 --batch 1 --seed 1234 --epochs 50 \
  --groups 4 --save-every 1 --no-time-limit --output "$RUN/joint.pt"

python -m morphoflow_ihc infer --checkpoint "$RUN/joint.pt" \
  --image "$TRAIN_HE" --marker HER2 --device cuda --seed 1234 \
  --output "$RUN/train_smoke.png"
```

检查日志中的有效配置，确认 `stain_palette_constraint=false`、两个空间 DAB 权重和实际保存组数。核对所有损失有限、checkpoint 可以加载、原生尺寸推理正常。PPO 日志同时有 `mean_action_dab_spatial_error` 与 `zero_action_dab_spatial_error`，这两个训练诊断便于排查动作是否改变局部误差。记录短跑用时和显存峰值。

## 效果检查

在以前已经冻结的开发清单上做一次短预算验证。训练与评估使用与该清单匹配的 pilot 缓存。把训练命令的 `--maps-protocol` 去掉，保持 `--epochs 50` 的学习率日程，用固定的 `--groups` 控制预算。评估使用 `scripts.evaluate_maps` 的 `--dev-cache` 与 `--split`，同一批原生图、固定的推理噪声、相同 FID 特征权重和实际 Fiji。同预算、同样本的旧版结果可作为参考。

主要看 FID 下降、Fiji Rave 上升。同时记录 Rave 的 Rp、按真实 Fiji IntDen 固定强弱组后的预测差、组织内 Lab `a*` 色差、DAB 区域误差和裁白。四组烟测证明训练和推理可以运行。实际染色改善需要开发图结果支持。膜定位需要对应的膜级参考，区域 DAB 误差用于排查染色错位。
