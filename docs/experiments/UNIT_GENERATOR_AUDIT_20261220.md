# HER2 生成器等系数检查

本次基于 `244f61d`，只更新[局部深度候选配置](../../configs/mist_her2_local_depth_ppo_pilot.json)。已完成的实验仍以当时保存的配置为准。请用独立输出路径从头初始化。旧 checkpoint 可用于原配置推理，不能直接以新配置续训。

## 目标函数和更新

$$
L_G = (L_{\rm regional\ OD}+L_{\rm centered\ detail}+L_{\rm spatial\ DAB})+L_{\rm PatchNCE}+L_{\rm adv}.
$$

| 分量 | 旧系数 | 当前系数 |
| --- | ---: | ---: |
| 区域 OD 和中心化染色细节组成的 CFM | 各 1 | 各 1 |
| 空间 DAB | 0.01791469 | 1 |
| PatchNCE | 0.84694107 | 1 |
| 非饱和对抗损失 | 0.07404323 | 1 |

日志中 `flow_loss = flow_bridge_loss + flow_local_dab_loss`，`generator_loss = flow_loss + nce_loss + adversarial_loss`。生成器保留 Flow、PatchNCE、对抗三组，展开如上。内部归一化、区域样本权重和多尺度平均仍保留。全局终点 DAB 分支与空间 DAB 互斥，继续关闭。PPO、判别器和学习率系数均未改动。

## 对公式实现的检查

1. 裁白处的梯度处理按符号决定是否允许梯度通过，通常不满足可加性。例如在下界之外，传入梯度 +2 会被截断为 0，传入 -1 会保留为 -1。先合并时 +1 也被截断为 0。因此总梯度减 Flow 梯度可能漏掉辅助信号。新配置使用 `auxiliary_gradient_mode=independent`，分别反传 Flow 和合并的 PatchNCE 与对抗项，在共享 U-Net 上再投影合并。复用原有两次反向传播，不增加 U-Net 前向。投影约束的是裁剪与 AdamW 更新之前的梯度。方向性裁剪本身仍使用代理梯度。
2. 旧的多尺度深度误差对全窗、半窗和四分之一窗等权。现在每层按有效面积归一化，再跨尺度平均。对规则网格、同一层的归一化权重，角窗为内窗的四分之一。全图层仍只占一个尺度。测试同时核对稠密图和标量误差的值及梯度。
3. 旧策略深度用对齐后的参考 DAB，覆盖率用未对齐的参考。新配置 `od_contour_area` 让二者都在共同的 2 倍池化坐标里比较，参考和预测先池化再计算软覆盖率，窗口物理尺寸保持不变。代价是小于池化格的细小结构会被平均。参考颜色和裁白仍基于原始 RGB。配准置信度没有被人为调高。
4. PatchNCE 使用负无穷屏蔽同一位置的重复负样本。旧值 -10 在高温度下仍会占据分母。当前温度 0.07 下预计影响很小。新测试和直接对真实键做交叉熵的公式对照。

## 验证结果和限制

- CPU 完整测试 314 项通过，编译与差异检查通过。64 px 缩小网络验证了不同激活保留设置下的梯度与更新一致性。
- 在 4 对训练缓存的 512 px 裁块上，将对齐后的 DAB 乘以 0.4、1、1.6，空间 DAB 误差对倍率的导数分别全部为负、零、正。同总量展平后的误差为 0.0627 至 0.3598。平均配准置信度约 0.0113 至 0.0305。此处测量的是合成扰动。
- 梯度测量使用当前配置，先用种子 1234 初始化一次模型和策略。依序取缓存前四项，用 1234 加索引作为取样和前向种子。对每个 512 px 裁块取中心 128 px，用 `scripts.calibrate_generator_gradients.measure` 单独求各项对共享 U-Net 的梯度范数。没有运行系数回写。

| 裁块 | CFM | 空间 DAB | PatchNCE | 对抗 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 2.3011 | 42.2173 | 4.8139 | 0.8840 |
| 1 | 3.3450 | 31.7506 | 3.2800 | 0.3162 |
| 2 | 4.4525 | 37.8326 | 1.6914 | 0.3465 |
| 3 | 4.0074 | 42.1327 | 2.9615 | 0.3020 |
| 中位数 | 3.6762 | 39.9827 | 3.1208 | 0.3313 |

空间 DAB 和 CFM 的中位数之比约 10.9。该结果来自随机初始化、小样本、投影和梯度裁剪前的独立测量。空间 DAB 可能主导早期 Flow 梯度。现有投影只约束辅助项相对 Flow 的影响，不会自动平衡 Flow 内部。保持全 1 系数，没有添加补偿权重。

### 重现训练集梯度测量

在项目根目录运行，设置环境变量 CACHE 指向训练缓存。使用的 4 对训练缓存 index.json SHA-256 为 `ff89de88a7fdbe78ce0995613a18a22a6bf3c753cf93afe40fd3d152eb4383e0`。其他缓存上的数值会不同。

```python
import os
import json,torch,statistics
from pathlib import Path
from morphoflow_ihc.config import read_config
from morphoflow_ihc.model import StainFlow, VelocityPolicy
from morphoflow_ihc.data import IHCCrops
from scripts.calibrate_generator_gradients import measure
from scripts.check_dab_ridge_mass import check
cache=Path(os.environ["CACHE"])
path=Path("configs/mist_her2_local_depth_ppo_pilot.json")
cfg=read_config(path)
result=check(cache,path)
print('perturbations', [(round(r['confidence'],4), *(round(r[k]['scale_gradient'],4) for k in ['under','exact','over']),round(r['flat_equal_mass_loss'],4)) for r in result['rows']],flush=True)
torch.manual_seed(1234)
model=StainFlow(cfg).eval().requires_grad_(False)
model.net.requires_grad_(True)
policy=VelocityPolicy(cfg).eval().requires_grad_(False)
ds=IHCCrops(cache,cfg)
rows=[]
for i in range(4):
    m,ref,he=ds[(i,1234+i)]
    torch.manual_seed(1234+i)
    norms=measure(model,policy,he[None,:,192:320,192:320],ref[None,:,192:320,192:320],torch.tensor([m]))
    rows.append(norms)
    print(i,norms,flush=True)
print('medians',{k:statistics.median(r[k] for r in rows) for k in rows[0]})
```

### 联合更新与断点恢复

使用上述真实训练缓存，CPU FP32，512×512，batch 1，seed 1234，workers 0。第一个尝试设置 `--retain-flow-activations 1`，进程在首个 checkpoint 写出前被系统终止（退出码 137），原因未确认。关闭激活保留后从头跑 1 批，从第 1 步恢复至第 2 步。候选配置与第 2 步 checkpoint 配置一致，模型、策略和三套优化器张量均为有限值。两批的生成器及判别器均未跳步，未触发梯度对齐回退。

| 批次 | CFM | 空间 DAB | PatchNCE | 对抗 | 生成器总损失 | PPO 接受次数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.380948 | 1.401622 | 2.045862 | 1.191385 | 5.019817 | 2 |
| 2 | 0.305110 | 0.717371 | 1.767824 | 0.635515 | 3.425820 | 0 |

以未舍入的日志值核对，两批总损失均与四项直接相加一致（相对容差 1e-6）。PPO 第二批因深度与质量方向冲突跳过。单样本单步只有一个概率比，硬约束可能使大量冲突样本不参与学习。当前保留了这个限制。策略均值与零动作的奖励差分别约 5.96e-7 和 6.56e-7，不能说明策略改善了生成结果。未评估 GPU 训练、FID、Rave 或膜染色质量，未启动正式训练。
