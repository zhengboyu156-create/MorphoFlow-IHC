# MIST HER2 的 SSIM、PSNR、FID 和 Rave 评估

统一入口为 `python -m scripts.evaluate_maps`。先用冻结开发集比较联合模型与 RGB 基线、同权重关闭 PPO、零修正训练臂。现有 128 对联合预实验只记录了区域诊断。旧分阶段 PPO checkpoint 的历史四项分数有独立溯源。 [联合开发报告](../../artifacts/joint_local_verification_20261201/RESULTS.md) · [历史 MAPS 报告](../../artifacts/formal_mist_her2_ppo1_seed1234/MAPS_PROTOCOL_REPORT_20261130.md)

## 指标与口径

| 指标 | 计算 |
|---|---|
| SSIM ↑ | 原生 1024×1024 RGB 预测与配对 IHC，8-bit 像素值域 0–255，逐图计算后等权平均 |
| PSNR ↑ | 同一配对、值域和逐图平均规则，单位 dB |
| FID ↓ | 预测与同一批真实 IHC 的 `pytorch-fid 0.3.0` InceptionV3 2,048 维特征，记录权重 SHA-256 |
| Rave ↑ | `(Rc + Rp) / 2`。Rc 是生成 IHC 灰度与输入 H&E 灰度逐图 Pearson 相关的均值。Rp 是生成 IHC 与配对 IHC 跨图的 Fiji H-DAB `Colour_2` 全图 8-bit IntDen 的 Pearson 相关 |

区域 DAB MAE、白端饱和和条纹可用于诊断。Rave 依赖全图相关，HER2 膜定位仍需独立标注。FID 应在相同病例数、依赖和 Inception 权重下比较。历史官方评测使用按病例派生的噪声种子，开发评估沿用联合预实验的共享推理种子。两套口径在输出中注明。 [pytorch-fid](https://github.com/mseitzer/pytorch-fid) · [Fiji Colour Deconvolution](https://imagej.net/plugins/colour-deconvolution)

## 在本机先跑冻结开发集

在已经跑过联合预实验的环境执行。Torch 与 torchvision 要匹配。RTX 5070 Ti 预实验使用 Torch 2.7.1 + CUDA 12.8，对应的 torchvision 可用 0.22.1 + cu128。使用历史评估同一个 Fiji 安装和可运行 `Colour Deconvolution` 的插件。便于 Fiji 访问的临时路径使用 ASCII 且无逗号。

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

在配置、对照、阈值和 checkpoint 锁定后，对照同样的命令将开发参数替换为 `--official-root $MistRoot`。工具只读仓库指定的官方 test 配对并验证源图 SHA-256。已用于条纹调试的官方病例要披露。如果预定分析排除它，传 `--exclude-pairs $Excluded`，文件是本机保管的 `["来源前缀/文件名.jpg"]`。固定所有模型使用同一病例集合，回传实际纳入数及排除说明。正式 50 轮运行仍由效能验证决定。
