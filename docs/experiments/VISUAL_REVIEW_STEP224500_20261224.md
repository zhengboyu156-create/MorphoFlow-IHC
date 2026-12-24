# step 224500 图像对照与评测审阅

- 评测权重：joint PPO checkpoint，step 224500
- Checkpoint SHA-256：`7139981260b329ade3d005ec982e4c2ee0347d911f53b6bc2e2f06eb191905f8`
- 数据：MIST-HER2 官方测试集 1,000 对；原生 1024×1024；seed 1234
- 推理：FP32、TF32 关闭；逐对固定噪声种子
- 训练协议：4,642 对/epoch、50 epoch、Flow/PPO 联合训练、完整轨迹策略
- 训练配置 SHA-256：`3905ec4a5777cabc5e99ccf9fadc0739c13a49c3c6a8696231c264ff397b9111`
- 训练 manifest SHA-256：`bba26774d5047b08607e592c7bd01055106174475e1ba7c82d76c67277098ff0`
- 评测 manifest SHA-256：`bd667a845ddf15071815c6f31a042d190abc353ecf2c14f5cfc5f6d8c6695571`

## 汇总指标

| SSIM ↑ | PSNR ↑ | FID ↓ | Fiji Rave ↑ | Rc | Rp |
|---:|---:|---:|---:|---:|---:|
| 0.1799 | 13.6013 | 66.8614 | 0.7398 | 0.8396 | 0.6400 |

Fiji 参考与生成结果各核对到 1,000 行，并有完整标记。summary 记录 Fiji 调用返回码为 0 和 1；返回码 1 是执行告警，覆盖检查仍通过。

## 配对图像检查

检查 24 对样本：误差低端、高端、接近零的样本，以及 seed 1234 固定抽样。该集合用于展示不同表现，不是按比例抽样，不能据此估计全测试集异常比例。

![配对对照 1](../../artifacts/visual_audit_step224500_20261224/visual_review/comparison_1.jpg)

![配对对照 2](../../artifacts/visual_audit_step224500_20261224/visual_review/comparison_2.jpg)

![配对对照 3](../../artifacts/visual_audit_step224500_20261224/visual_review/comparison_3.jpg)

![配对对照 4](../../artifacts/visual_audit_step224500_20261224/visual_review/comparison_4.jpg)

### 观察到的问题

- **欠染和过染同时存在。** 例如 `25M2102060_7_24` 的参考 IHC 有明显棕色膜染，生成图明显偏淡；`10M2102916_36_11` 和 `10M2102916_38_19` 的参考较淡，生成图却出现大范围深棕色。
- **膜纹理偏粗、染色边界变宽。** 部分生成图把局部染色扩展成较大的实色或颗粒区域，参考图中较细的膜轮廓在生成图里显得模糊、断续或被填满。
- **逐图强度波动明显。** Fiji IntDen 的生成/参考比值中位数为 1.10，10% 与 90% 分位数分别为 0.43、3.18；比值受参考 IntDen 接近零影响，需与图像和 DAB 误差一起解读。
- **高 Rave 与局部问题并存。** Rave 是集合级染色分布相关指标，不直接保证每个细胞膜的阳性强度、宽度与连续性，因此 0.7398 不能排除上述图像问题。

H&E 与 IHC 是配对切片，局部细胞不保证像素级一一对应。上述观察关注整体强弱、组织区域和纹理外观，不将局部错位直接判为模型错误。

## 与新增 DAB mass loss 的关系

本次评测使用的训练配置中 `flow_dab_mass_weight=0.0`。因此 step 224500 权重不包含后来新增的 tissue-normalized DAB mass loss，不能用本次结果判断该新增损失是否改善图像。

## 可复核文件

- `artifacts/visual_audit_step224500_20261224/summary.json`：总指标、权重/数据哈希、软件环境
- `per_image_metrics.csv`：逐图 SSIM/PSNR、DAB 指标与 Fiji IntDen
- `prediction_provenance.json`：预测文件及推理来源记录
- `generated_fiji.csv`、`reference_fiji.csv`：实际 Fiji 测量表；各 1,000 条记录
- `logs/training_resume_after_cache_repair.jsonl`：训练过程日志
- `logs/training_args.txt`、`logs/training_config.json`：运行参数与生效配置
- `selected_cases.csv`：拼图中 24 对样本及对应数值

未将模型权重或全部 1,000 张预测图纳入仓库。


