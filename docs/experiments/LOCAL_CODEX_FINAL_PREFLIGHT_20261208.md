# 本地 Codex 执行单：MorphoFlow-IHC 正式训练前最终预检

适用代码基线：`fix/morphology-anchored-flow-20261207`，提交 `d58dac693687bee44fddf3f9b5e5af1d5db2caa2` 及经审计的后续提交。

## 任务目标与结论边界

在启动官方 50 轮训练前，确认候选终点 DAB 公式确实启用、实现梯度与训练/推理路径一致、训练过程稳定，并在未参与训练的开发图上同时改善 **FID（越低越好）**和 **Fiji Rave（越高越好）**，且不再出现强弱表达反向、明显裁白或条纹退化。

这份执行单只安排一个必要的单因素对照：相同代码、数据、种子、训练组数、推理噪声及评估集，只比较 `flow_dab_mass_weight=0.5` 与 `0.0`。第一种子未通过即停止；只有通过才跑第二种子。没有大规模消融或参数搜索。

**预检不能保证“最后胜利”。** 它能排除已知实现错误和高风险候选，提供是否值得投入 50 轮的证据；不能保证正式训练收敛、跨机构泛化或临床有效。测试集不得用于调参、挑 checkpoint 或补救失败结果。

## 当前已知风险，必须在预检中关闭

截至本执行单编写时：

- 候选配置将 `flow_dab_mass_weight` 设为 `0.0`；照该配置训练不会验证终点 DAB 公式。
- 终点 DAB 项在代码中并入 CFM，不是第四项生成器损失。生成器仍应只有 CFM、PatchNCE、PatchGAN 三项。
- 上次开启该项的短跑只有 11 对开发图、单种子、144 组；强弱组生成 IntDen 差仍为负，组织内裁白为 3.08%，FID 比关闭该项高约 6.55。2048 维 FID 在该样本量下不适合作为放行证据。
- 以前的开发评估已触及不少来源前缀。执行前必须盘点已有报告中的 pair ID 和来源前缀，防止把重复看过的数据包装成新的确认集。`source_prefix` 不是已核验的患者 ID。

因此，第一步是数据暴露审计；如果无法找到足够的、此前未用于看图/挑配置的官方训练来源前缀，必须把结果标记为“只能探索”，不能因此降低门槛或转用官方测试集。

## 冻结的候选方法与对照

候选基于 `configs/mist_her2_stain_palette_flow.json` 派生一份不可覆盖的运行配置：

| 配置 | `flow_dab_mass_weight` | 其他字段 |
|---|---:|---|
| 参考控制 | `0.0` | 原样保留 |
| 候选 | `0.5` | 与控制逐字段完全相同 |

`.5` 是复现上一轮终点公式试验的权重，不代表已经证明最优。除它以外，不改奖励、动作范围、CFM 分区、优化器、损失系数、数据增强、推理步数或后处理。候选与控制都从头开始，不能拿不同阶段、不同配置或旧 checkpoint 拼成对照。

冻结的生成器目标为：

\[
L_G = (L_{phase}+\lambda_D L_{endpoint})+\lambda_N L_{PatchNCE}+\lambda_A L_{adv},
\quad \lambda_D\in\{0,0.5\}.
\]

终点项使用与正式推理相同的四步生成终点，并由 PatchNCE/PatchGAN 已使用的生成样本复用；不新增 U-Net 前向，不增加生成器损失项。PPO 的 `full_path_counterfactual` 和 `regional_mass` 奖励保持配置不变；这次比较只回答终点 CFM 项是否有增益，不单独证明 PPO 的必要性。

## 第 0 阶段：审计并冻结，不训练

本地 Codex 先检查并归档：

1. `git status`、分支、提交、依赖锁定、Python/PyTorch/CUDA/GPU/Fiji 版本。代码树必须干净；不要覆盖已有 checkpoint、报告或用户改动。
2. 官方训练缓存应为完整的 **4,642 对**，核对 manifest、每个 H&E/IHC 文件哈希、几何尺寸、配对关系和缓存设置。只允许 `official_train` 数据进入训练或预检开发集。**不得读取、推理或查看 `valA/valB` 的 1,000 对官方测试集。**
3. 汇总先前所有试验用过的 pair ID、图像、来源前缀和配置选择记录。优先从此前未接触的来源前缀建立本次开发集；使用至少 **2,049 对**图像并覆盖至少 **20 个**来源前缀。2,049 是 2,048 维特征协方差可达到满秩的代数下限，并不代表 FID 已无抽样偏差。若未暴露来源或训练图不够，照实报告并判为证据不足，不把 11/123/1,000 对 FID 作为确认依据。
4. 训练集和开发集按来源前缀完全隔离，评估器再校验 pair ID、缓存索引哈希和 split 哈希。可复用 `scripts/build_multisource_pilot.py`，但必须先核实其输入只含 4,642 对 `official_train`，并排除以前用于选择方法的样本/来源。该脚本目前支持按来源前缀留出，但没有显式排除既往暴露前缀的参数；若需要排除，先添加显式 deny-list 参数及测试，再冻结 split。固定清单后不再因结果不理想换 split。
5. 固定 Fiji 版本、宏、`pytorch-fid` 版本、Inception 权重哈希、输入尺寸与评估器 commit。Fiji 退出码、完成标记、行数、尺寸、位深或逐图配对任一不一致，评估不通过；不得只凭部分 CSV 判定成功。
6. 将控制/候选配置、split、评估代码和本节后的门槛哈希写入运行目录的 `screening_rules.md`，之后才可生成任何候选结果。

如果没有可核验的训练缓存、CUDA/GPU、Fiji 或 FID 后端，停止相应效能阶段并标记为阻塞；CPU smoke 不能替代目标 GPU 训练结论。

## 第 1 阶段：公式、奖励与梯度链路

在真实训练前，对当前代码与现有测试做审查/验证。必要时先修 bug 并增加回归测试，然后重新运行完整测试。逐项确认：

- 运行时解析出的候选配置为 `flow_space="stain"` 且 DAB 权重为 `0.5`；控制为 `0.0`，运行日志、checkpoint 和评估 provenance 均记录配置哈希。
- `model.losses` 的生成器目标仍返回 CFM、PatchNCE 与生成样本；PatchGAN 只作为已有对抗项。公式开关不引入第四项、不重复生成终点、不额外调用 U-Net。
- 公式的合成测试覆盖：生成 DAB 等于配对目标时附加项为零；预测 DAB 低于/高于目标时梯度方向分别推动其接近目标；H 通道不被该项直接驱动；零 DAB、强 DAB、边界浓度及 AMP/FP32 下损失和梯度有限。用有限差分核对自动微分方向。
- 梯度从四步渲染终点经过编码/解码路径回到速度网络，未被 `detach`、裁剪、采样或 `no_grad` 意外截断。控制配置的计算图与候选一致，只有终点标量项不同。
- `regional_mass` 奖励对合成的偏低/偏高 DAB 量有正确单调方向；组织外额外 DAB 会受罚；奖励各分量、优势、策略动作和更新统计有限。不得通过降低信号门槛、扩大动作上限或调奖励来制造“通过”。
- 训练日志逐项记录 CFM/endpoint、PatchNCE、critic、adversarial、PPO 奖励分量与梯度范数。CFM 主梯度须保持有限且非零；辅助梯度对齐逻辑确实作用于共享 U-Net 参数。只有损失值变小不算通过。

输出单测/静态检查命令、结果、修复提交及代码位置。未覆盖的公式性质必须补测试，不可用文字推断通过。

## 第 2 阶段：一次匹配的 GPU 预实验

### 数据、种子与训练预算

- 使用第 0 阶段冻结的来源隔离训练/开发清单。同一种子内，候选和控制使用完全相同的训练 pair 顺序、裁块/增强随机种子、512×512 裁块、batch 1、FP32、50 轮正式学习率时间表和相同推理 seed。
- 先跑 seed `1234` 的候选/控制成对实验；每臂最多训练 **5 遍 pilot-train cache**，使用相同 `groups=5*len(pilot_train_cache)`、50 轮正式学习率时间表，两侧从头训练、独立新目录。候选先做 3 组真实 GPU 运行检查；日志/梯度/输出正常后继续同一运行。第 1 遍只作早停筛查，不作为最终通过结论；若 FID 明显恶化、Rave 下降、表达排序仍反向或白饱和严重，停止该 seed，避免再耗 4 遍。
- seed 1234 的 5 遍匹配结果满足全部放行条件后，才用 seed `5678` 重复同一对实验。seed 5678 也必须完成相同训练预算并独立通过。任何一个 seed 失败即停止；不准将两种子平均以掩盖单种子失败。
- 预检训练仍不是 50 轮训练，也不得宣称正式效果已确认。续训时恢复模型、Flow/PPO/critic 优化器及 AMP scaler；确认样本顺序由已消费组数和 seed 确定。该 checkpoint 格式没有保存通用 RNG 状态，禁止声称已恢复未保存的 RNG 状态。续训配置、seed、缓存与调度必须与首段一致。

建议命令结构（变量须替换为本地已核验的绝对路径；候选/控制 JSON 只允许质量项权重不同）：

```bash
python -m pytest -q
python -m compileall -q morphoflow_ihc scripts tests
git diff --check

python -m scripts.build_multisource_pilot \
  --source-cache "$SOURCE_CACHE" --output "$PILOT_ROOT" \
  --dev-pairs 2049 --dev-prefixes 32 --seed 20261208

python -m morphoflow_ihc train-joint --cache "$PILOT_ROOT/pilot_train_cache" \
  --config "$CONTROL_CONFIG" --device cuda --amp fp32 --batch 1 --seed 1234 \
  --groups "$PILOT_ONE_PASS" --epochs 50 --no-time-limit \
  --output "$RUN/seed1234/control_epoch1/joint.pt"

python -m morphoflow_ihc train-joint --cache "$PILOT_ROOT/pilot_train_cache" \
  --config "$CANDIDATE_CONFIG" --device cuda --amp fp32 --batch 1 --seed 1234 \
  --groups "$PILOT_ONE_PASS" --epochs 50 --no-time-limit \
  --output "$RUN/seed1234/candidate_epoch1/joint.pt"

python -m morphoflow_ihc train-joint --cache "$PILOT_ROOT/pilot_train_cache" \
  --config "$CONTROL_CONFIG" --device cuda --amp fp32 --batch 1 --seed 1234 \
  --groups "$PILOT_FIVE_PASSES" --epochs 50 --no-time-limit \
  --resume "$RUN/seed1234/control_epoch1/joint.pt" \
  --output "$RUN/seed1234/control_epoch5/joint.pt"

python -m morphoflow_ihc train-joint --cache "$PILOT_ROOT/pilot_train_cache" \
  --config "$CANDIDATE_CONFIG" --device cuda --amp fp32 --batch 1 --seed 1234 \
  --groups "$PILOT_FIVE_PASSES" --epochs 50 --no-time-limit \
  --resume "$RUN/seed1234/candidate_epoch1/joint.pt" \
  --output "$RUN/seed1234/candidate_epoch5/joint.pt"
```

若本地脚本还不能排除既往暴露的来源前缀，先补参数和测试，再运行缓存拆分；不能把 `--exclude-dev-split` 的 pair-ID 排除误当成来源前缀隔离。

`PILOT_ONE_PASS=len(pilot_train_cache)`，`PILOT_FIVE_PASSES=5*len(pilot_train_cache)`，且都必须满足批次边界。上面命令仅示范参数关系。实际开始前，Codex 必须检查 `groups` 与缓存长度、checkpoint 元数据和当前 CLI 一致；不可机械照抄旧命令。每步记录 GPU 型号、峰值显存、速度、完成组数和退出原因。正式协议的 50 轮命令只能在本执行单全部过门槛后另行启动。

### 固定评估

每个 seed 的候选与控制都在同一冻结开发集、原生 1024×1024 尺寸、相同噪声和正式部署策略下运行 `scripts.evaluate_maps`。评估前确认开发集 pair ID 与训练缓存、所有已暴露样本及官方测试集完全不重叠。记录 FID、Rave/Rc/Rp、逐图 Fiji IntDen、强弱组差、DAB 分布诊断、组织内裁白和条纹能量。

FID 使用仓库固定的 2048 维 Inception 定义和同一权重。若 `sqrtm`/协方差警告、非有限值、Fiji 测量不完整、样本数不足或开发来源太少，FID/Rave 结果标记无效/探索性，**不算通过**。对每次 bootstrap 按来源前缀成簇重采样，并在重采样特征上重新计算 FID；Rave 的病例配对差也按相同来源簇重采样。说明 source prefix 不能代替患者 ID。SSIM/PSNR只保留在原始报告（若评估器输出），不作为这次放行判据。

## 冻结的正式训练前放行门槛

在第一次评估前写入并哈希以下规则。所有条件都必须在 seed 1234 和 5678 分别通过：

| 类别 | 放行条件 |
|---|---|
| 主要质量 | 候选相对同种子控制：FID 至少降低 2.0；Rave 至少提高 0.010。两个种子方向一致，来源前缀 bootstrap 的 FID 差 95% 区间上界 `<0`、Rave 差区间下界 `>0`。这些是工程筛选界限，不是临床阈值。 |
| Rave 分量 | `Rc`、`Rp` 均不得比控制下降超过 0.010；不能只靠 Rc 补偿负的 Rp。 |
| 表达顺序 | 按参考 Fiji IntDen 预先定义强、弱四分位，候选生成结果的强组 IntDen 中位数必须高于弱组；`Rp` 必须为正。强弱组反向即失败。分组规则先冻结，不能看图后改。 |
| 颜色/空白护栏 | 组织内白饱和比例相对控制增加不得超过 1 个百分点；DAB 色彩/分布诊断不允许出现明显恶化。 |
| 纹理护栏 | 条纹能量及邻接亮度差不得比控制增加超过 10%；固定失败例中不得出现系统性横/纵纹或大片彩色噪点。 |
| 训练稳定 | 全程无 NaN/Inf；关键梯度有限；无意外跳过/回滚或错误恢复；GPU 峰值低于设备可用显存的 90%，无 OOM；第 1 至第 5 遍候选的 FID 不得恶化超过 2.0，Rave 不得下降超过 0.010，表达组顺序继续为正。 |
| 可复现性 | 数据/配置/代码/评估器/FID 权重/Fiji 宏/每个 checkpoint/输出预测都有 SHA-256；逐图计数与 Fiji 完成标记完全一致；同一命令能加载最终 checkpoint 并生成原生尺寸 PNG。 |

“两种子都过”只能支持进入下一阶段，不等于最终 50 轮必然通过。任一主指标区间跨零、候选/控制任一侧无效、结果随来源方向反转，均标记“未通过/证据不足”，不得靠平均、删病例或放宽阈值改成通过。

## 失败后怎样修改，避免重复浪费

失败时按证据定位到公式尺度/梯度、表达奖励、数据/指标实现或训练稳定性；一次只修改有证据指向的代码点，并为该 bug/性质增加回归测试。不要自动扫描权重、seed、checkpoint 或阈值，也不要把失败候选直接送入正式训练。

如果根据本次开发集的结果改了公式或参数，本开发集就已参与选择；改后的候选必须在**另一组此前未接触且来源前缀独立的训练集留出图**上重新确认。若本地数据没有足够独立来源，就明确写“无法完成确认性预检”，正式训练保持不放行；不得重复使用同一开发集直到偶然通过。

## 结果归档与交付

建立新目录 `artifacts/final_preflight_20261208/`，至少提交：

- `RESULTS.md`：先给工程链路、公式测试、效能、稳定性四个独立结论；逐项说明通过/失败/阻塞。
- `screening_rules.md`：运行前冻结的比较、指标口径、阈值、cohort/split 与哈希。
- `summary.json` 和去标识逐图 `paired_metrics.csv`；Fiji 日志/覆盖核验；不含可识别 pair ID 的公开版本。
- 候选/控制 JSON、训练日志、梯度诊断、checkpoint 与预测哈希、数据划分哈希、代码提交、GPU/软件环境及真实训练耗时。
- `COMMANDS.md`：本地 Codex 实际运行的完整命令与返回码。仅上传文档、日志、指标和去标识摘要；不上传权重、输入/生成图、患者身份或原始清单。

最后只给出以下三种结论之一：

1. **通过预检，可启动正式 50 轮**：所有冻结条件均通过，说明该结论只代表正式训练值得启动，不承诺胜利。
2. **不通过，先改实现**：列出失败的指标/代码位置和下一项最小修复。
3. **证据不足，暂不放行**：例如没有未接触的来源级开发集、FID 数值无效、Fiji 不完整或 GPU 条件不符。不得把“命令能跑”写成“方法有效”。

## 本次预检的最大局限

公开数据的来源前缀未被证实为患者 ID，且部分训练来源已在早期筛查中看过；即便找到剩余的未接触前缀，预实验也不能代替患者级独立验证或最终冻结的官方测试。若暴露审计显示没有未接触来源，本执行单必须如实给出“证据不足”，不能承诺跨来源胜利。
