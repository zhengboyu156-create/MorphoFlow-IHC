# Epoch 50, step 232100: 指标与损失系数审阅

## 评测来源

- 权重：epoch 50 checkpoint，step 232100
- checkpoint SHA-256：`7af8ae73efe2427de19ffbf10779959d9acef5a60d981c00a85fddaec065fa01`
- 数据：MIST-HER2 官方测试集 1,000 对，1024×1024，seed 1234
- 设备/精度：RTX 5070 Ti，FP32，TF32 关闭
- Fiji：参考和生成两侧各 1,000 行且都有完成标记；Fiji 两次进程返回码都是 1，作为执行告警记录，完整性核验通过。

## 指标

| checkpoint | SSIM ↑ | PSNR ↑ | FID ↓ | Fiji Rave ↑ | Rc | Rp |
|---|---:|---:|---:|---:|---:|---:|
| step 224500 | 0.1799 | 13.6013 | 66.8614 | 0.7398 | 0.8396 | 0.6400 |
| step 232100 | 0.1646 | 12.9244 | 70.5308 | 0.7497 | 0.8280 | 0.6714 |
| 232100 相对 224500 | -0.0153 | -0.6768 | +3.6695 | +0.0099 | -0.0117 | +0.0314 |

两次都用相同官方 1,000 对、seed、推理程序和 Fiji 流程。结果是混合变化：Rave/Rp 小幅提高，FID、SSIM、PSNR 变差。不能据此断言单一损失造成变化，也不能用官方测试集继续选择权重。

## 实际生效的系数

```text
L_G = L_Flow + 1.0 * L_PatchNCE + 1.0 * L_adv
L_Flow = L_CFM/bridge + 1.0 * L_DAB,spatial
```

该 epoch 50 checkpoint 的训练日志记录：`flow_dab_spatial_weight=1.0`、`flow_dab_mass_weight=0.0`、`nce_weight=1.0`、`adversarial_weight=1.0`。日志来自新增全局 DAB mass loss 支持之前的运行；**新增的全局 tissue DAB mass loss 没有参与这次训练**。所以这次权重不能验证用户后来要求加入的 mass loss。

PPO 的系数是 `policy_color_style_weight=6.3012`、`policy_dab_spatial_weight=0.2048`。它们作用于不同定义和尺度的奖励分量，不能只按数值大小判定 6.3 过大或 0.205 过小。

## 曲线和训练稳定性

曲线汇总 466 个训练日志点，覆盖 step 1–232100；粗线为 11 个日志点移动均值（约 1.2 epoch），细线为原始点。

![Epoch 50 loss curves](../../artifacts/epoch50_eval_step232100_20261224/loss_curves_epoch50.png)

- `L_DAB,spatial` 原始标量均值约 1.041，`L_CFM/bridge` 约 0.0124；Flow 的标量值主要来自局部 DAB 项。两个项单位/尺度不同，且梯度对齐与投影启用，因此不能仅凭这个比值把 DAB 系数从 1 调低。
- 日志中 CFM 梯度范数中位数约 0.221，空间 DAB 原始范数中位数约 21.06，投影后保留的空间梯度范数中位数约 0.050。投影显著改变了局部项的有效梯度，但这不证明画质最优。
- Flow/总生成器曲线有持续波动和尖峰，没有形成平滑单调下降；PatchGAN 生成器对抗项和 critic 损失大多保持在约 0.7 附近。随机裁块下单步损失不应要求单调下降，但这些曲线也不能证明纹理已经收敛。
- 全程汇总：生成器/critic 非有限梯度和跳步均为 0，KL 回滚为 0，surrogate 拒绝 2 次。数值链路没有明显崩溃信号。

## 判断

最明确的问题是**运行配置与新损失意图不一致**：用户要求新增 DAB mass loss 暂定权重 1，但训练日志中的旧配置将 `flow_dab_mass_weight` 设为 0，且该进程没有新 `flow_dab_global_weight` 字段。这次 50 epoch 训练实际未使用新加的全局 tissue DAB mass loss。

其余 `1/1/1` 也不意味着三项贡献相等。训练标量显示局部 DAB 项占 Flow loss 大头，梯度对齐又显著压缩它的有效梯度；仅凭系数和标量曲线无法判断应把哪项改成多少。当前结果没有支持“这些系数已合理/已最优”的证据。应先确认新的全局 DAB 项确实进入训练配置和日志，再用独立开发集验证，避免在官方测试集上追系数。

## 文件

- `summary.json`：MAPS 指标、模型/数据溯源
- `per_image_metrics.csv`：逐例指标
- `generated_fiji.csv`、`reference_fiji.csv`：直接 Fiji 测量
- `prediction_provenance.json`：预测来源
- `loss_curve_data.csv`：作图源数据
- `logs/*.jsonl`：三段训练日志，覆盖完整 50 epoch
- `logs/effective_config_from_start_record.json`：训练启动时记录的有效配置
- `plot_loss_curves.py`：图表复现脚本

未上传模型权重或 1,000 张全量预测图。
