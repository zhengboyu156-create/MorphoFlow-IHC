# MAPS HER2 epoch 10 vs Flow Matching step 34,000

## 结论

两份权重都在同一批 MIST-HER2 `valA/valB` 1,000 对图像上评估，原生尺寸为 1024×1024。验证文件名集合 SHA-256 均为 `a47a9ac7f92f668788afc9110d85c67cff02df068181f6e43b8e57446d5e11f5`；此前已核实两套数据根目录下对应图像逐文件哈希一致。两组 Fiji 测量均覆盖 1,000 张，使用同一个宏（SHA-256 `5cd5510c16ec466e95c97f19517ca1d9cf1e144c8f45b6da633ffd5194808464`）。

| 指标 | MAPS-GAN epoch 10 | Flow Matching step 34,000 | 较优结果 |
|---|---:|---:|---|
| SSIM ↑ | 0.1760 | **0.1965** | Flow Matching |
| PSNR ↑ | **13.6126** | 12.9736 | MAPS |
| FID ↓ | **72.8922** | 88.8402 | MAPS |
| Fiji Rave ↑ | **0.6311** | 0.5800 | MAPS |

MAPS 的 Rave 由 `Rc=0.8869`、`Rp=0.3753` 得到；Flow Matching 的 Rave 由 `Rc=0.8858`、`Rp=0.2742` 得到，均按 `(Rc + Rp) / 2` 计算。两者 Rc 接近，差异主要来自 Rp。这里的 Fiji Rave 用同一 Fiji 宏对真实与生成 IHC 的 H-DAB IntDen 配对计算，与此前 MAPS epoch-50 截图中的旧 `R_ave_proxy≈0.853` 不是同一种计算，不能直接横向比较。

## 权重与评估溯源

- MAPS：MAPS-GAN Original V3，position-off，seed 1234，epoch-10 生成器 `10_net_G.pth`。SHA-256：`17575b562131ca3fb51e4826d7b9f5ab22f76cbc8de57d692f98ddb69be52ca6`。测试为原生 1024×1024、A→B、无裁切翻转、eval 模式。评估源码来自 `D:\xuniranse\MAPS-V3\BCI_MAPS_CGA_UNIFORM_BES1_1_0_CDM2_REL1_0P5_0P5_40PLUS10_SEED1234_20261127\source`；与本次运行启动证书核对后，144/146 个文件一致，差异仅在启动/预检脚本。
- Flow Matching：Full-path PPO，DAB-only 策略；Flow 局部 DAB 权重 `0.125`、PPO 区域 DAB 权重 `0.25`，seed 1234。快照 step 34,000 的 SHA-256：`9a6a05738c64e0c89dcb60b6fef3b83f05559e39261030c164af6ae278288dcd`。训练集为 4,642 对，每轮 4,642 个训练步；因此 step 34,000 相当于约 **7.32 个 epoch**（训练日志标为 epoch 8），不是精确保存的第 7 轮权重。评估使用已保留且哈希匹配的快照；训练中的 `formal.pt` 是会持续更新的文件。
- SSIM/PSNR：逐图计算后取算术平均；FID：1,000 张生成图对 1,000 张真实 IHC，InceptionV3 2048 维特征。
- Fiji：真实与生成 IHC 的 IntDen 按文件名配对；Rp 为两组 IntDen 的 Pearson 相关。MAPS 的 Rc 为逐图生成 IHC 与 H&E 的灰度 Pearson 相关后取平均；Flow 使用相同定义。Rave 为 Rc 与 Rp 的算术平均。

## 解读与限制

这不是单一总分：MAPS 在 FID、PSNR、Fiji Rave 上占优，Flow Matching 在 SSIM 上占优。每种方法各比较一个 seed/checkpoint；这是指定权重的描述性对照，不代表多随机种子统计结论。两权重训练方法与训练步数不同，指标不能归因于某一个单独模块。

MAPS 指标明细、两侧 Fiji CSV、Flow 原评估 summary/per-image CSV、权重快照清单、配置/启动溯源、推理日志及 Fiji 宏一并归档；没有上传模型权重、数据图像或预测图像。
