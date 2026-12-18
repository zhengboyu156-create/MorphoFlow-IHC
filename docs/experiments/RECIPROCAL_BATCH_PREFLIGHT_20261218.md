# 双向配准合批预检

候选配置 `configs/mist_her2_contour_batched_pilot.json` 保留原始双向位移搜索、轮廓距离、深度损失与 PPO 更新。仅将两个方向的相关性计算合并到同一次分组卷积调用，每个方向仍使用独立模板和搜索图。默认关闭 `dab_alignment_batch_directions`，原配置继续使用原路径。合批可能增加峰值显存，CUDA 卷积算法选择也可能带来浮点差异。

## CPU 验证

264 项测试通过，编译与差异检查通过。新增测试覆盖批量相关性、配准目标、损失和梯度。四个训练裁块上，单线程 CPU 的目标与梯度在本次测试中一致。目标准备的逐块中位耗时见机器可读结果。合批收益很小，第四块略慢。结果不代表 GPU 总训练速度。没有开展新一轮正式训练或图像质量评估。

## GPU 验证

保留原配置作为基准。在空闲 GPU 上分别使用原配置与合批候选，各运行 100 次联合更新，记录同步后的耗时、峰值显存、损失和跳步。固定种子及输入。特别检查双向位移和置信度，避免浮点差异在模糊峰附近改变结果。使用独立输出目录。

```powershell
python -m morphoflow_ihc train-joint --device cuda --cache "D:\PATH_TO_CACHE" --config configs/mist_her2_contour_batched_pilot.json --output "D:\NEW_BATCHED_PREFLIGHT\joint.pt" --maps-protocol --epochs 50 --groups 100 --seed 1234 --batch 1 --amp fp32 --workers 4 --retain-flow-activations 2 --save-every 20 --no-time-limit
```

基准命令使用原配置 `configs/mist_her2_contour_pilot.json` 和另一个输出目录。GPU 耗时及最终图像质量仍需实测。
