# MIST HER2 的 MAPS 对比实验协议

对齐 MAPS-GAN 原版 V3（`38074ab`）的 MIST HER2 对比协议。统一数据、训练几何、轮数和评测口径，模型、优化器和损失沿用各方法自己的实现。这里保留 MorphoFlow 的联合 Flow/PPO 和原损失权重。MAPS 对比主表用 FID 与 Fiji Rave，本项目同时报告 SSIM 和 PSNR。 [MAPS 对比协议](https://github.com/zhengboyu156-create/MAPS-GAN-CGA-BES-CDM/blob/main/docs/experiments/BCI_MIST_HER2_BASELINE_PROTOCOL.md) · [MAPS 原版启动参数](https://github.com/zhengboyu156-create/MAPS-GAN-CGA-BES-CDM/blob/38074ab423a69401a4f4aa8885b01d6250b1a054/scripts/start_her2_fastcut_i3_i4.py)

> **当前 MorphoFlow 正式重训配置（2026-12-08）：** `configs/mist_her2_formal_ppo1_stain_palette.json`。旧 `mist_her2_formal_ppo1.json` 是已封存的 all-channel 运行配置。启动前先运行 `python scripts/validate_formal_stain_config.py configs/mist_her2_formal_ppo1_stain_palette.json`；重训须从头开始，不可从旧 checkpoint 恢复。

## 固定训练和测试设置

| 项目 | MorphoFlow 对比配置 |
|---|---|
| 训练 | 官方 `trainA/trainB` 4,642 对。原生 1024 图上同步随机裁 512×512，同步随机水平翻转 |
| 日程 | batch 1，seed 1234，FP32、关闭 TF32。前 40 轮固定学习率，后 10 轮线性衰减，评估第 50 轮 checkpoint，共 232,100 次生成器更新 |
| 测试 | 官方 `valA/valB` 1,000 对。固定名单，逐张原生 1024×1024 整图推理，保存与输入同 stem 的 RGB PNG，无裁剪、缩放或翻转 |
| 可追溯性 | 保存训练清单、权重、预测和评估后端哈希。正式评估校验第 50 轮训练元数据。测试图 stem 名单哈希与 MAPS Fiji 复测报告一致 |

```powershell
$MistRoot = "datasets/MIST_HER2"  # 或含相同清单及 trainA/trainB/valA/valB 的路径
$Cfg = "configs/mist_her2_formal_ppo1_stain_palette.json"
$Cache = "cache/mist_her2_maps"
$Run = "runs/mist_her2_maps"
python -m morphoflow_ihc prepare --manifest "$MistRoot/manifest.csv" --config "$Cfg" --output "$Cache"
python -m morphoflow_ihc train-joint --maps-protocol --cache "$Cache" --config "$Cfg" --device cuda --output "$Run/joint.pt"
```

训练命令默认跑到第 50 轮。预检可在独立输出路径加 `--groups 1`，只检查首步能否执行。
> 当前正式染色风格重训请使用 `configs/mist_her2_formal_ppo1_stain_palette.json`，并先通过 `scripts/validate_formal_stain_config.py`。旧的 `mist_her2_formal_ppo1.json` 对应已封存的 all-channel 运行，不要用于本次重训。该协议命令通过 `--maps-protocol` 使用 FP32 并关闭 TF32；2026-12-04 的短预检使用 BF16，只验证了配置和链路，未验证正式精度下的长程数值稳定性。不要把 BF16 预检 checkpoint 用于正式评估。
相同配置继续同一次运行时加 `--resume` 并指向该运行权重。正式测试入口会拒绝预检、旧 BF16 和未完成第 50 轮的权重。

对自定义 `train-joint` 或 `train-rl` 的多样本批次，`--groups` 须结束在当前轮内的完整批次或轮末。以每轮 5 对、batch 2 为例，可在第 2、4、5、7 组停止。旧权重如停在批内，请从更早的批次边界权重续跑。

## 指标与口径

| 指标 | 计算 |
|---|---|
| SSIM ↑ | 原生 1024×1024 RGB 预测与配对 IHC，8-bit 像素值域 0–255，逐图计算后等权平均 |
| PSNR ↑ | 同一配对、值域和逐图平均规则，单位 dB |
| FID ↓ | 预测与同一批真实 IHC 的 `pytorch-fid 0.3.0` InceptionV3 2,048 维特征，记录权重 SHA-256 |
| Rave ↑ | `(Rc + Rp) / 2`。Rc 是生成 IHC 灰度与输入 H&E 灰度逐图 Pearson 相关的均值。Rp 是生成 IHC 与配对 IHC 跨图的 Fiji H-DAB `Colour_2` 全图 8-bit、`Uncalibrated OD` 校准后的 IntDen 的 Pearson 相关。测量不限阈值 |

与 StainNFT 的多维染色评估思路对照，本实现另外在每张图上报告 DAB 全局含量误差、固定范围 DAB 光密度直方图 Wasserstein 距离，以及 4×4、8×8、16×16 网格的块均值误差、表达量加权误差和阳性比例误差。这些指标只进入逐图 CSV 和 `summary.json` 的 `stain_distribution_metrics`，不参与反向传播、不作为 PPO 奖励、不改变 MAPS 主表四指标或模型选择阈值，也不属于 MorphoFlow 的方法贡献。这里只借用评估维度作比较，**不是 StainNFT 奖励或方法的复刻**：DAB 从 RGB 用当前配置的 H/DAB 光密度分解得到；组织掩膜取参考 IHC 的 `max(OD) >= tissue_od`；直方图 EMD 用 256 bins 和固定 OD 浓度范围 `[0, 4]`；网格在图像上等分，只统计包含参考组织的块；表达量加权块误差按 `w = 1 + reference_block_mean / HER2_threshold` 加权；所有逐图汇总均为病例等权平均。

**适用范围：**这些是配对图像的染色分布诊断。网格池化会降低对小位移的敏感度，但不能消除配准误差。当前 MIST 配对数据没有已审核的 HER2 膜像素标注，因此不报告 HER2 膜定位 Dice/IoU；颜色阈值分割的 DAB mask IoU 也不应被解释为膜定位。UNI2 特征分数需要固定、可追溯的编码器权重和预处理，本仓库当前没有该依赖与权重，因此未伪造该指标。要复现 StainNFT 的全部评分，应先补入该评估后端和权重哈希，并在确认性测试上预注册使用方式。

对经过确认的同物理切片像素配准数据，单图 `evaluate --same-section` 另报告阈值 DAB 阳性掩膜 IoU/Dice；默认评估不计算这两个像素指标。它们描述 DAB 阳性像素重叠，仍不等价于病理医师标注的肿瘤细胞膜定位。

区域 DAB MAE、白端饱和和条纹可用于诊断。Rave 依赖全图相关，HER2 膜定位仍需独立标注。FID 应在相同病例数、依赖和 Inception 权重下比较。历史官方评测使用按病例派生的噪声种子，开发评估沿用联合预实验的共享推理种子。两套口径在输出中注明。 [pytorch-fid](https://github.com/mseitzer/pytorch-fid) · [Fiji Colour Deconvolution](https://imagej.net/plugins/colour-deconvolution)

此前 MorphoFlow 的 Fiji 宏测的是未做 OD 校准的灰度 IntDen。此前的 Rp 和 Rave 需用校准版重算后才能与 MAPS 比较。 [MAPS Fiji 复测](https://github.com/zhengboyu156-create/MAPS-GAN-CGA-BES-CDM/blob/87d36890b8524fac9c05058ba938fafc30c4a548/docs/experiments/FIJI_RAVE_MIST_BCI_20261107/README.md)

## 在本机先跑冻结开发集

在已经跑过联合预实验的环境执行。开发集评估会核对 checkpoint 的训练缓存哈希与冻结划分。Torch 与 torchvision 要匹配。RTX 5070 Ti 预实验使用 Torch 2.7.1 + CUDA 12.8，对应的 torchvision 可用 0.22.1 + cu128。MAPS 复测使用 Fiji 2.18.1-SNAPSHOT 和 Colour Deconvolution 3.0.3。便于 Fiji 访问的临时路径使用 ASCII 且无逗号。

```powershell
$Py = (Resolve-Path .venv/Scripts/python.exe).Path
& $Py -m pip install torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
& $Py -m pip install --no-deps -e .
& $Py -m pip install opencv-python-headless scikit-image 'scipy<1.18' pytorch-fid==0.3.0

$Root = 'D:\2222\runs\joint_verify_20261130'
$Split = "$Root\split"
$Point = "$Root\seed-1234\groups-1000"
$Fiji = 'D:\Fiji\Fiji\fiji-windows-x64.exe'
$FijiWork = 'D:\2222\fiji_work'
& $Py -m scripts.evaluate_maps --dev-cache "$Split\pilot_dev_cache" --split "$Split\pilot_split.json" --checkpoint "$Point\quality.pt" --device cuda --seed 1234 --fiji $Fiji --fiji-work-root $FijiWork --output "$Point\maps_quality"
```

在单独目录跑 `quality.pt --disable-policy`、`zero.pt` 和 `rgb.pt`，固定缓存、病例和 seed。种子 5678 同样跑全套。若 FID 或 Fiji 阶段中断，且目录里已有完整的 `prediction_provenance.json`，用相同参数加 `--reuse-predictions` 重试。工具核对权重、策略开关、输入、预测哈希和病例后才复用。安装约束中 SciPy <1.18 是 `pytorch-fid 0.3.0` 对 `sqrtm(disp=...)` 的兼容要求。首次运行获取并核验官方 FID Inception 权重。

回传 `summary.json` 和去标识的 `per_image_metrics.csv`。保留 Fiji 日志、工作树状态、配置、各训练段输入及输出 checkpoint 哈希。若 RGB 1,000 组从标记为 `dirty` 的 500 组续训，需交代早期改动或复跑干净基线。

## 正式测试

```powershell
python -m scripts.evaluate_maps --maps-protocol --official-root "$MistRoot" --checkpoint "$Run/joint.pt" --device cuda --fiji "$Fiji" --fiji-work-root "$FijiWork" --output "$Run/official_maps"
```

配置和 checkpoint 锁定后运行。正式对比使用完整的 1,000 对，并披露曾用于条纹调试的一个官方样例。若另做排除该样例的敏感性分析，去掉 `--maps-protocol` 并加 `--exclude-pairs $Excluded`，排除清单为 `["来源前缀/文件名.jpg"]`。输出保留实际名单哈希和排除记录，分别报告这两套结果。官方划分只提供图像级隔离。

## 来源隔离验证

官方 MIST 测试的 60 个来源前缀均出现在官方训练中。用独立运行评估未参与训练的来源时，从两侧共有的前缀中冻结一组。训练缓存剔除这些前缀下的全部官方训练对，测试只取其官方测试对。先把用于条纹调试或配置选择的来源通过可重复的 `--exclude-prefix` 排除出候选留出来源。

```powershell
$SourceRun = "runs/mist_maps_source_holdout"
$SourceSplit = "$SourceRun/source_split.json"
$SourceCache = "cache/mist_maps_source_holdout"
python -m morphoflow_ihc maps-source-split --heldout-prefixes 16 --seed 20261202 --output "$SourceSplit"
python -m morphoflow_ihc prepare --manifest "$MistRoot/manifest.csv" --config "$Cfg" --maps-source-split "$SourceSplit" --output "$SourceCache"
python -m morphoflow_ihc train-joint --maps-protocol --maps-source-split "$SourceSplit" --cache "$SourceCache" --config "$Cfg" --device cuda --output "$SourceRun/joint.pt"
python -m scripts.evaluate_maps --maps-protocol --maps-source-split "$SourceSplit" --official-root "$MistRoot" --checkpoint "$SourceRun/joint.pt" --device cuda --fiji "$Fiji" --fiji-work-root "$FijiWork" --output "$SourceRun/metrics"
```

划分哈希绑定缓存、权重和评估。按来源隔离的得分与完整 1,000 对 MAPS 得分分开报告。若要在来源隔离集合上比较 MAPS-GAN 和 MorphoFlow，两者都从同一训练划分重新训练。来源前缀的患者对应仍待核实。

## 染色裁剪梯度预实验

`train-joint --stain-inward-gradient` 在染色空间模型中启用候选反向规则。前向仍使用物理范围裁剪。光密度超界时，候选规则允许指向有效范围的梯度，并屏蔽继续向外的梯度。该规则作用于原有渲染路径，生成器损失仍为 CFM、PatchNCE 和 PatchGAN。使用同一开发划分从头训练开关两臂，并报告四指标和参考组织裁白比例。确认收益前，该开关默认关闭。

CPU 集成对照使用 seed 1234、同一 8 对训练缓存、每臂 4 次更新及 3 对来源分离的原生开发图。开启后，参考组织裁白比例从 47.912% 降到 47.782%，三对图均下降，Rave 从 0.5019 降到 0.4838。SSIM 和 PSNR 几乎不变，三对图的 FID 协方差奇异。这次短跑用于验证路径和发现可能的指标权衡，尚未支持把候选开关纳入正式配置。

## PPO 推理裁白保护预实验

同权重 PPO 复验中，两个种子的 123 对图均出现新增组织内裁白，超出冻结护栏。`infer` 和 `scripts.evaluate_maps` 提供候选开关 `--protect-policy-white`。推理复用 PPO 动作前的轨迹，用相同输入和噪声分别生成有动作、零动作的两个结果。在最终 RGB PNG 像素上，如果策略使任一通道从低于 255 变为 255，就将该像素的三个通道一并回退到零动作结果。这个判断覆盖全图，推理只需要原有 H&E 和 checkpoint。候选输出仍需检查染色、边缘和四项 MAPS 指标，开关默认关闭。 [123 对复验记录](https://github.com/zhengboyu156-create/MorphoFlow-IHC/blob/2777a9bf46dd1143acdf1171be05b40bb13dbfb8/artifacts/joint_policy_recheck_20261202/RESULTS.md)

用复验的相同开发划分、种子和权重，分别跑开策略、`--disable-policy`、`--protect-policy-white` 三个条件，各写入独立目录。逐图 CSV 和汇总都记录参考 IHC 组织内的任一 RGB 通道白饱和比例。延用已有四指标门槛和裁白护栏。旧 123 对可用于诊断，确认性复验留给新的开发样本。Fiji 的 `.csv.done` 完成标记会与测量表一起归档。
