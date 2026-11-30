# MorphoFlow-IHC 联合训练本地验证任务单

交给有权读取本机实验目录的 Codex。先定位历史证据和可用 GPU，再执行配对消融。每项记录实测值、输入与权重哈希及适用范围。缺少原件、标注或硬件的项目记为阻塞。正式 50 轮训练继续暂缓。

## 先找本机资料

1. 从[旧正式运行记录](../../artifacts/formal_mist_her2_ppo1_seed1234/RUN_STATUS.md)及同目录的 `run_manifest.json` 查找 RTX 5070 Ti、`D:\2222` 的实际数据、缓存、权重和生成目录。同时查本机的项目 Codex 会话、旧启动命令和结果目录。旧结果包含分阶段训练的 Flow、PPO 多个版本，按运行记录、配置和 SHA-256 认定来源。
2. 对用户最初指出有横竖条纹的案例，找原始 H&E、原始生成 PNG、对应 checkpoint、代码提交、命令、seed、MPP、策略开关、依赖版本和是否拼块。保留原件。对应关系确立后再做旧图归因。
3. 找已有的 HER2 阳性细胞膜像素掩膜、可判定肿瘤 ROI 和审核记录。参考 IHC 一侧的掩膜需有经过审核的配准依据，才能映射到原生 H&E 坐标。记录独立标注来源、病例对应和配准误差。MIST 的配对图和图级问答可以作背景资料，膜像素评估使用逐病例独立掩膜。 [MIST](https://github.com/lifangda01/AdaptiveSupervisedPatchNCE) · [ImmunoInstruction](https://huggingface.co/datasets/Sikang/ImmunoInstruction)
4. 本机保留文件路径、权重、图像、掩膜和原始命令。Git 回传经检查的去标识结果、必要的差异和哈希。资料定位与 GPU 检查可以并行。

## 建立固定开发划分

以下是 Windows PowerShell 示例。按本机查得的位置设置实验目录和源缓存。二者需要在支持硬链接的同一卷上。

```powershell
git fetch origin
$OldLfs = $env:GIT_LFS_SKIP_SMUDGE
$env:GIT_LFS_SKIP_SMUDGE = '1'
git worktree add --detach D:\2222\worktrees\MorphoFlow-IHC-joint-verify origin/fix/joint-local-verification-20261130
$WorktreeCode = $LASTEXITCODE
$env:GIT_LFS_SKIP_SMUDGE = $OldLfs
if ($WorktreeCode -ne 0) { throw 'Could not create verification worktree' }
Set-Location D:\2222\worktrees\MorphoFlow-IHC-joint-verify
git submodule update --init third_party/torchcfm third_party/torchdiffeq
python -m venv .venv
$Py = (Resolve-Path .venv/Scripts/python.exe).Path
& $Py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
& $Py -m pip install numpy Pillow scipy POT pytest
& $Py -m pip install --no-deps -e third_party/torchcfm -e third_party/torchdiffeq -e .
& $Py -m pytest -q

$Root = 'D:\2222\runs\joint_verify_20261130'
$OfficialCache = 'D:\2222\data\替换为经核验的格式4缓存'
$Split = "$Root\split"
$Configs = "$Root\configs"
& $Py scripts/build_multisource_pilot.py --source-cache $OfficialCache --output $Split --seed 20261130 --dev-pairs 128 --dev-prefixes 16 --exclude-dev-split artifacts/ppo_candidate_diagnostic_20261129/pilot_split.json --exclude-dev-split artifacts/preflight_efficacy_20261128/pilot_split.json --exclude-dev-split artifacts/preflight_joint_quality_20261130/measurements.json
& $Py scripts/verify_joint_local.py configs --output $Configs
```

源缓存应是经项目 `prepare` 核验的 4,642 对官方训练缓存。开发集取 16 个来源前缀的 128 对，各开发前缀全部从训练缓存排除。先前用于选择或观察的开发对也从新开发样本排除。冻结 `pilot_split.json` 和两个缓存索引。若能获取真实患者对应，先核查病例隔离。只有文件名前缀时，按来源前缀报告描述性区间。官方 1,000 对测试队列留到配置和权重锁定之后。

## 目标 GPU

从冻结的开发清单选一对 1024×1024 H&E/IHC，记录编号与哈希。将 `$DevHE` 设为这对原始 H&E 的本机路径。用真实 512 裁块、同一 seed 和缓存跑八组 AUTO 和 FP32 检查。每次 `profile` 启动独立 Python 进程，显存单位为字节。脚本在 CUDA 同步后记录分配和保留峰值，并把训练日志写入报告同目录。

```powershell
$DevHE = '替换为冻结开发集中的原始 H&E 路径'
$ErrorActionPreference = 'Stop'
foreach ($amp in @('auto', 'fp32')) {
  & $Py scripts/verify_joint_local.py profile --device cuda --report "$Root\gpu\train-$amp.json" -- train-joint --cache "$Split\pilot_train_cache" --config "$Configs\quality.json" --output "$Root\gpu\smoke-$amp.pt" --epochs 50 --groups 8 --save-every 1 --batch 1 --seed 1234 --amp $amp --no-time-limit
  if ($LASTEXITCODE -ne 0) { throw "CUDA training $amp failed" }
}
foreach ($mode in @('on', 'off')) {
  $PolicyFlag = @()
  if ($mode -eq 'off') { $PolicyFlag = @('--disable-policy') }
  & $Py scripts/verify_joint_local.py profile --device cuda --expected-size 1024 --report "$Root\gpu\infer-$mode.json" -- infer --checkpoint "$Root\gpu\smoke-auto.pt" --image $DevHE --output "$Root\gpu\$mode.png" --maps "$Root\gpu\$mode.npz" --marker HER2 --seed 1234 @PolicyFlag
  if ($LASTEXITCODE -ne 0) { throw "CUDA inference $mode failed" }
}
```

核对 GPU 型号、驱动、PyTorch、实际精度、完成组数、损失、溢出、显存余量与输出 DAB 的有限性。说明是否有并发 GPU 进程以及任何 OOM。AUTO 根据 GPU 能力使用 BF16 或 FP32。推理固定 FP32。旧 GPU 日志用于定位环境，当前版本以新记录为准。

## 同条件效能消融

在看开发结果前锁定预算、主要指标、最小有意义差异和允许的副作用。首轮保留 250、500、1000 组。先跑 seed 1234，再将示例内训练 seed 设为 5678，复验全部臂。同 seed 的各臂匹配缓存、初始化、裁块顺序、batch、精度和学习率。前五臂逐项增加相位 CFM、抗混叠重采样、染色空间和边缘 PatchNCE。零修正臂与完整画质臂使用同一配置。

```powershell
$Seed = 1234
$Arms = @('rgb', 'phase', 'antialias', 'stain', 'quality', 'zero')
$Budgets = @(250, 500, 1000)
foreach ($arm in $Arms) {
  $Cfg = if ($arm -eq 'zero') { 'quality' } else { $arm }
  $Control = @()
  if ($arm -eq 'zero') { $Control = @('--zero-action') }
  $Previous = @()
  foreach ($groups in $Budgets) {
    $Point = "$Root\seed-$Seed\groups-$groups"
    $Checkpoint = "$Point\$arm.pt"
    & $Py scripts/verify_joint_local.py profile --device cuda --report "$Point\$arm.json" -- train-joint --cache "$Split\pilot_train_cache" --config "$Configs\$Cfg.json" --output $Checkpoint --epochs 50 --groups $groups --save-every 100 --batch 1 --seed $Seed --amp auto --no-time-limit @Control @Previous
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $arm at $groups" }
    $Previous = @('--resume', $Checkpoint)
  }
}
foreach ($groups in $Budgets) {
  $Point = "$Root\seed-$Seed\groups-$groups"
  & $Py scripts/verify_joint_local.py evaluate --device cuda --checkpoints $Point --configs $Configs --dev-cache "$Split\pilot_dev_cache" --split "$Split\pilot_split.json" --groups $groups --training-seed $Seed --inference-seed 1234 --output "$Point\evaluation"
  if ($LASTEXITCODE -ne 0) { throw "Evaluation failed at $groups" }
}
```

结果包含原生 1024 图的 32/128 px 区域 DAB 覆盖、含量误差、条纹、颜色、结构与饱和度。PPO 同时报同权重开关和零修正训练臂两组配对差值。优先读预定指标，比较跨预算与 seed 的方向、量级和副作用。千组节点用于初筛。曲线未稳定时，继续所有匹配臂至事先约定的更长预算，达到稳定条件后才报告收敛效能。

## 历史条纹

找齐原设置后，用原 GPU、依赖、checkpoint 和命令先复现。原版本与当前不同的先在历史提交独立工作树复现。以下变量由本机 Codex 填写，兼容当前入口的情况可直接跑探针。

```powershell
& $Py scripts/verify_joint_local.py replay --device cuda --checkpoint $OldCheckpoint --image $OldHE --historical-png $OldIHC --seed $OldSeed --output "$Root\stripes\replay"
```

旧命令明确关闭策略或自定义 MPP 时加入 `--disable-policy` 或 `--mpp`。同权重同 seed，使用不同输出目录加入 `--antialias-intervention`，再做策略关闭对照。探针记录每步原始状态、基础速度、存在时的 PPO 修正，以及最终状态和渲染输出中的相位幅度。比较保存原图、基础复现和干预。原图与基础复现存在差异时先解释来源。仅对对应关系与干预记录均可信的病例判断历史条纹出自哪个阶段。

## HER2 膜定位

在冻结开发对中选取独立标注病例。在同一原生 H&E 网格准备阳性膜掩膜和可判定肿瘤 ROI 二值 PNG。拿到标注后、看生成结果前固定纳入条件与容忍像素半径。以下为标签文件字段示意，掩膜路径相对标签文件所在目录。

```json
{
  "coordinate_space": "native-he",
  "annotation_source": "本机审核记录及独立标注来源",
  "tolerance_px": 2,
  "cases": {
    "来源前缀/病例图.jpg": {
      "he_pixels_sha256": "开发缓存 he_file 内 rgb 数组按 HWC uint8 连续字节计算的 SHA-256",
      "membrane": "masks/positive_membrane.png",
      "roi": "masks/evaluable_tumor_roi.png"
    }
  }
}
```

用同一评估命令加 `--labels $Labels`，并写入新的输出目录。报告容忍距离下的膜 precision、recall 和精确 Dice、病例与来源数、配准误差及失败例。评估覆盖已标注且有阳性膜的 ROI。完整临床分级和阴性病例特异性需要对应标注设计。

## 回传与放行

| 项目 | 回传证据 |
|---|---|
| GPU | 四份 profile JSON 和日志，明确实际精度、显存峰值与运行稳定性 |
| 画质与 PPO | 划分、配置、权重哈希，各预算及 seed 的逐样本结果和配对区间 |
| 旧条纹 | 原图和权重哈希、历史环境和参数、复现结果、逐步轨迹及干预 |
| 膜定位 | 独立标注与配准来源、病例清单、容忍半径、ROI 评分与失败例 |

仅将取得可重复收益、达到预定副作用界限的模块纳入正式候选。实际未测的项保持待验证。验证完成后再决定是否锁定正式训练方案。
