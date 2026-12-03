# 本地 Codex 执行单：Full-path leave-one-step-out 候选验证

> **任务性质：**代码审查、修复、预实验和验证报告。不是正式训练授权。不得启动 MAPS 50 轮正式训练，也不得使用 MAPS 官方测试集作开发决策。

## 给本地 Codex 的任务

请在当前 MorphoFlow-IHC 工作树中完成本文全部步骤。先核对当前分支和未提交改动，不要覆盖用户或其他 Codex 已有改动。发现代码缺陷就先修复、补测试，再从受影响测试开始重跑，最后跑完整测试套件。只有代码测试通过后，才进行 GPU 诊断和预实验。不要把“脚本成功运行”或“PPO 更新被接受”当作图像质量有效的证据。

本轮候选的目标是检验：**在完整的策略引导流轨迹中，某一时间步动作的终点贡献是否取决于其他时间步动作；若存在这种交互，逐步留一反事实信用分配是否优于现有随机单步反事实。** 不主张“RL 与流匹配结合”或“逐步信用分配”本身为新方法。若诊断不支持交互假设，停止该候选的训练验证并报告，不要为得到正结果临时修改奖励或阈值。

## 当前代码入口

- 候选实现：`morphoflow_ihc/trajectory.py` 中的 `sample_full_path_counterfactual` 与 `_full_path_counterfactual_policy_update`
- 新模式配置：`configs/mist_her2_full_path_counterfactual.json`
- 配对时间步开关诊断：`scripts/diagnose_policy_step_interactions.py`
- 当前对照配置：`configs/mist_her2_counterfactual_gamut_guard.json`
- MAPS 协议仍只允许 `single_step`。不得为本实验绕过 `maps_protocol.py` 的协议校验。

候选应与 `counterfactual_gamut_guard` 配置只有 `policy_trajectory_mode` 不同。先用脚本确认这一点；若不一致，查清差异并修复配置，未解决前不得开跑。

## 1. 环境与工作树核对

记录以下信息到结果报告：Git 分支、HEAD、工作树差异、Python、PyTorch、CUDA、GPU 型号与显存、Fiji 版本及插件、评估依赖版本。确认工作树中本任务的实现、测试、配置和文档都在；不要丢弃无关改动。

```bash
git status --short --branch
git rev-parse HEAD
python --version
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA device')"
```

运行环境应满足仓库 `pyproject.toml` 要求。若 CUDA 不可用或 PyTorch/CUDA 版本不兼容，停止 GPU 部分；不要用 CPU 烟测替代 GPU 预实验，也不要声称已经验证候选有效。

## 2. 代码检查与测试

先读新增逻辑及其调用链，重点核验：

1. 完整轨迹采样的每步 `action` 与 `old_log_prob` 配对正确，PPO 更新用的 observation 正是该动作采样时的状态。
2. 第 `k` 个反事实共享原轨迹前缀和每步高斯探索噪声；第 `k` 步动作置零；后缀在反事实状态上重新计算策略均值。
3. 终点优势为 `R(full) - R(without k)`；裁白/细尺度支持门控只按既有规则执行，没有偷偷加入新奖励项或生成器损失。
4. 零策略、全策略的时间步掩码分别与既有零动作、策略均值推理一致；策略禁用时结果可重复。
5. 新模式不能进入 MAPS v1；旧配置、旧 checkpoint 和 `single_step` 路径保持兼容。
6. 对 `batch > 1`、`ode_steps` 非默认值、非有限奖励、全部优势被门控为零的行为做检查。

至少运行：

```bash
python -m compileall -q morphoflow_ihc scripts tests
python -m pytest -q tests/test_pipeline.py tests/test_maps_evaluation.py
python -m pytest -q
git diff --check
```

若测试失败，先定位并修复，记录失败原因与修复，不要跳过或删除失败测试。若本地 Codex 环境没有 `torch`、`pytest` 或可用 CUDA，明确报告阻塞点，不得把静态编译写成模型测试通过。

## 3. 固定 checkpoint 的全掩码交互诊断

使用一个已训练的时间条件策略 checkpoint 和冻结开发 split。优先使用与训练来源前缀互斥的开发来源；确认 pair IDs 与 cache 匹配，并记录来源前缀重叠审计。不得使用官方测试图，也不得把此前被定性查看过的官方样例计作未接触数据。

诊断脚本对每张图固定 H&E crop、crop seed 和初始噪声，枚举全部 `2^K` 个时间步开关掩码。运行完整冻结 split：

```bash
python scripts/diagnose_policy_step_interactions.py \
  --checkpoint "$TIME_POLICY_CHECKPOINT" \
  --cache "$DEV_CACHE" \
  --split "$PILOT_SPLIT_JSON" \
  --output "$RUN_DIR/step_interactions" \
  --device cuda \
  --seed 20261203
```

检查 `summary.json` 与 `per_pair_step_masks.csv`：checkpoint/cache/split 哈希、图像数、来源前缀数、每个掩码、全开/全关效应、各单步效应和交互残差都必须完整。核对同一输入噪声下重复运行是否确定；若有数值波动，先测出重复性噪声底，再定义并记录“有实际意义的交互”阈值。不得查看候选训练的 SSIM/PSNR/FID/Rave 后再设这个阈值。

若全策略交互残差与重复性噪声相当、跨来源方向不稳定，或者开关诊断不支持时间步交互假设：**停止 Full-path 候选训练**，只报告诊断结果和放弃理由。诊断脚本测的是训练区域奖励、细尺度支持和组织内裁白；它自身不证明图像质量改善。

## 4. 两种子机制对照预实验

只有第 2 节测试全部通过且第 3 节诊断支持继续时才开跑。使用同一个冻结训练 cache、同一个来源互斥开发集、相同初始化种子、pair 顺序、batch、精度和 1,000 组预算。候选与 `counterfactual_gamut_guard` 必须逐字段相同，唯一区别是轨迹信用分配模式。

每种子训练两个主比较臂：

- `counterfactual_gamut_guard`：当前 guarded `counterfactual_time` 机制。
- `full_path_counterfactual`：本次留一时间步反事实机制。

至少运行 seed `1234` 和 `5678`。示例：

```bash
python -m morphoflow_ihc train-joint \
  --cache "$TRAIN_CACHE" \
  --config configs/mist_her2_counterfactual_gamut_guard.json \
  --groups 1000 --epochs 50 --batch 1 --seed 1234 \
  --amp fp32 --no-time-limit --output "$RUN_DIR/guarded_time_seed1234.pt"

python -m morphoflow_ihc train-joint \
  --cache "$TRAIN_CACHE" \
  --config configs/mist_her2_full_path_counterfactual.json \
  --groups 1000 --epochs 50 --batch 1 --seed 1234 \
  --amp fp32 --no-time-limit --output "$RUN_DIR/full_path_seed1234.pt"
```

对 seed `5678` 重复以上两臂。若需要 zero-action 或 single-step PPO，只作为背景对照；它们与主比较的训练策略/配置不同，不能用来单独归因留一时间步信用分配的效果。

训练期间检查并保留：实际完成组数、PPO signal fraction、被安全门控拒绝比例、接受/回滚更新数、NaN/Inf、学习率、耗时、GPU 峰值显存、checkpoint 哈希。若 1,000 组未完成、配置/数据哈希不匹配、出现非有限值或 Fiji/评测依赖未就绪，不要进入模型选择结论。

## 5. 配对质量评估和策略开关评估

四个 checkpoint 在**同一批冻结、来源互斥的开发图**上评估。每个 checkpoint 都跑策略开启与同权重 `--disable-policy` 两种推理；固定 crop/noise seed，输出目录彼此独立。示例：

```bash
python -m scripts.evaluate_maps \
  --dev-cache "$DEV_CACHE" --split "$PILOT_SPLIT_JSON" \
  --checkpoint "$CHECKPOINT" --device cuda \
  --fiji "$FIJI_LAUNCHER" --fiji-work-root "$RUN_DIR/fiji_work" \
  --output "$RUN_DIR/eval_policy_on"

python -m scripts.evaluate_maps \
  --dev-cache "$DEV_CACHE" --split "$PILOT_SPLIT_JSON" \
  --checkpoint "$CHECKPOINT" --device cuda --disable-policy \
  --fiji "$FIJI_LAUNCHER" --fiji-work-root "$RUN_DIR/fiji_work" \
  --output "$RUN_DIR/eval_policy_off"
```

采用仓库 `scripts/evaluate_maps.py` 的既定口径：SSIM↑、PSNR↑、FID↓、Fiji Rave↑；同时报告逐图 CSV、Rc/Rp、裁白比例及已实现的 DAB 全局/直方图/多尺度诊断。检查预测/参考配对、FID 权重 SHA、Fiji 完成标记和行数；Fiji 进程返回码异常时先解释并确认完整性，不能只因 CSV 存在就判定成功。至少抽检可视化结果，检查条纹、发白、色调偏移和组织结构。

策略开启/关闭是同一 checkpoint 的推理因果对照，回答“部署时这份策略均值是否带来收益”；它不等价于“训练期 PPO 是否帮助了生成器”。两类结论分开报告。

指标阈值必须在查看本轮候选评估结果前冻结。先从仓库已有 MAPS/策略筛选规则及其来源提交核实具体门槛；若门槛找不到或定义冲突，停止候选筛选，先把门槛、比较方向、逐种子通过规则和多重比较处理写进 `screening_rules.md`，再开始评估。不得按本轮结果放宽门槛或挑 checkpoint。

## 6. 判定规则

- 任何代码测试失败：不训练，先修复并重跑。
- 固定 checkpoint 诊断不支持时间步交互：停止候选训练，不以视觉例图挑理由继续。
- 任一主指标未达到冻结门槛，任一种子出现方向反转，或裁白/结构护栏失败：不晋级正式训练。保留阴性结果，不在同一开发集上继续调参后再宣称确认有效。
- 只有两种子均通过冻结门槛、策略均值对同权重策略关闭有一致收益、资源开销可接受，才建议另开来源级确认实验。此结果仍不是临床有效性或跨机构泛化证明。
- 本轮不得用官方测试集调参、选模型或解读失败原因；也不得把有限来源开发集结果写成跨来源/通用结论。

## 7. 交付物

在新目录 `artifacts/full_path_counterfactual_validation_<YYYYMMDD>/` 产出：

1. `RESULTS.md`：方法、数据来源/划分、实验臂、冻结门槛、逐种子结论、失败项、最大局限和是否建议进入下一阶段。
2. 机器可读 `summary.json`、逐图配对指标 CSV、训练日志、评测日志、Fiji 覆盖核验、所有 split/cache/config/checkpoint/代码哈希。
3. GPU 型号、CUDA/PyTorch/依赖/Fiji 版本、训练和推理耗时、峰值显存。
4. 若修复代码，列出改动文件、原因、新增测试与测试结果；保留预实验 checkpoint 在本机，不上传图像、checkpoint 或患者可识别资料。

最终给用户一段简明结论：哪些测试真正跑过，哪些没有；每种子四项指标和裁白结果；策略开关同权重结果；显存/耗时；门槛是否全过；是否满足进入下一阶段的条件。不要只报告平均数或只报告 PPO 更新成功。
