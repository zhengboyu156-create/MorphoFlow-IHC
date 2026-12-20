# 等系数生成器与双步反事实 PPO 的 CPU 预检

基线为 `61dad9f` 的 [等系数配置](../../configs/mist_her2_local_depth_ppo_pilot.json)。[本次候选](../../configs/mist_her2_local_depth_balanced_pilot.json) 只切换了 `auxiliary_gradient_mode=cfm_anchor` 和 `policy_counterfactual_sampling=paired_last`。旧配置和已有训练结果保留。使用新输出路径从头运行，旧配置的 checkpoint 不应接续新实验。

## 限制空间 DAB 对 CFM 的干扰

标量记录仍为 $L_G=(L_{CFM}+L_{spatial})+L_{NCE}+L_{adv}$。启用项的显式系数都是 1，互斥的全局终点 DAB 量项仍关闭。以下操作会改变有效梯度比例，实际使用的共享梯度与直接对总和求导有别。

令 $c,d,a$ 分别为共享 U-Net 上 CFM、空间 DAB、PatchNCE 与对抗项之和的梯度。用 $P(v,u)$ 去掉与 $u$ 反向的分量，用 $H(v,b)$ 将范数限制到 $b$。零方向或零预算时对应操作返回原向量。

$$
P(v,u)=v-\min(0,\langle v,u\rangle/\|u\|^2)u,\quad
H(v,b)=v\min(1,b/\|v\|).
$$

零向量经限幅仍为零。先处理 DAB，再依次处理辅助梯度。

$$
s=H(P(d,c),\|c\|),\quad
a'=P(P(a,c),s),\quad
g=c+H(s+a',\|c\|).
$$

当 $c=0$ 时，最后一次限幅改用 $\|s\|$。其余情况下，$s$ 与 $c$ 内积非负，第二次投影只可能增加非负倍的 $s$，所以 $\langle c,g-c\rangle\ge0$ 且 $\|g-c\|\le\|c\|$。这两条性质针对全局裁剪和 AdamW 之前的共享梯度，允许浮点舍入。它们不保证实际参数位移、单项损失或图像质量单调改善。若 DAB 完全与 CFM 反向，DAB 分量可以被消除。

## 保留深度、质量与 KL 验收条件

旧版单样本单步只有一个概率比，深度优势和质量优势异号时无法同时满足约束。新版保留四步完整轨迹，每次精确评估末步和一个较早步骤。前三步的抽取概率为 $(1/6,1/6,2/3)$，即均匀抽前三步与固定抽倒数第二步的等概率混合。期望后缀重算次数为 $3/6+2/6+2/3=1.5$。与单步均匀抽样相同，PPO 平均使用 5.5 次速度网络前向。多一次终点渲染和评分，还要计算质量梯度与投影，未测试 GPU 整步速度或显存。

令 $l_i$ 为每步原有 clipped PPO 损失，早期步骤 $i$ 的抽取概率为 $p_i$。两个目标分别使用 $(l_i/p_i+l_4)/4$。固定轨迹与参数时，取期望等于四步平均，梯度同理。校正不能保证方差更低，也不意味着 Adam 和筛选后的更新无偏。

若 Adam 提出的参数位移没有同时满足深度下降和质量不升的一阶条件，则尝试两个单位损失梯度之和的反方向，保留原位移长度。仍需实算并通过三项检查。

- 抽取步骤的校正后深度代理损失比本次提案前更低。
- 同一组的质量代理损失不高于采集轨迹时的值。
- 全四步已采样观测的最大联合 KL 不超过 0.05。

回溯失败时恢复参数与优化器状态，允许跳过不可行更新。质量约束作用于汇总代理量，不保证各颜色、纹理分量或未见样本分别改善。

## 实测

CPU FP32，seed 1234，PyTorch 2.7.1，训练缓存 4 对。全套 334 项测试通过。未运行正式训练、CUDA、FID、Fiji 或官方测试集评估。

[固定裁块枚举记录](../../artifacts/anchored_pair_preflight_20261221/comparison.json) 使用 4 个训练裁块的 128×128 中心区域。相同随机初始化，每图固定一条探索轨迹，枚举旧版 4 种与新版 3 种可能抽样，每种从相同策略和空 Adam 状态起步，按抽样概率加权后跨图平均。各组合并非独立样本。此对照隔离策略更新机制，未让生成器随策略训练。

| 量 | 均匀单步 | 双步 |
| --- | ---: | ---: |
| 至少接受一次更新的概率 | 68.75% | 100% |
| 平均接受次数，最多两次 | 1.375 | 2 |
| 用全部四步复核深度代理损失下降的概率 | 68.75% | 100% |
| 用全部四步复核质量代理损失上升的概率 | 0% | 0% |
| 同噪声均值动作回放的平均深度奖励变化 | +4.73e-7 | +5.49e-7 |
| 同噪声均值动作回放的平均质量奖励变化 | +1.15e-7 | +1.53e-7 |

双步 12 种图像与抽样组合共触发 6 次提案改向。回放奖励变化接近 FP32 精度，不能据此认定实际染色变好。四个裁块的 CFM、原始空间 DAB、最终保留的空间 DAB 梯度范数中位数分别为 3.676、39.983、2.964。保留量已计入最终联合限幅。

[512×512 联合更新记录](../../artifacts/anchored_pair_preflight_20261221/smoke.json) 使用 batch 1。第 1 步保存，重新加载后执行第 2 步。两步各接受两次策略更新，第二步遇到一个异号优势对。最大 KL 为 3.48e-6，生成器和判别器均无跳步。最终 checkpoint 中检查的 1016 个张量均有限，策略、生成器、判别器优化器步数分别为 4、2、2。未上传图像或权重。

## 复现命令

使用相同训练缓存和空输出目录。下列命令只运行两次外层更新。

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pytest -q
python -m scripts.check_anchored_pair --cache "$CACHE" --count 4 > comparison.json
args=(--config configs/mist_her2_local_depth_balanced_pilot.json --cache "$CACHE"
      --device cpu --amp fp32 --seed 1234 --batch 1 --workers 0 --epochs 50
      --no-time-limit --save-every 1 --output balanced-pilot.pt --retain-flow-activations 0)
python -m morphoflow_ihc train-joint "${args[@]}" --groups 1
python -m morphoflow_ihc train-joint "${args[@]}" --groups 2 --resume balanced-pilot.pt
```
