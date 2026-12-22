# Decoder 文本输出、LM Head 与生成解码

> **关注问题**：decoder 输出侧与文本生成：LM head/输出头方向与标定、logit 校准/温度/岭回归、cloze 标定、文本生成/重建/answer、decoder 隐状态压缩与输出健康；与 decoder-source 同时挂接。
> **相关方向**：[读出、线性探针与检索/语义测量](readout-probe.md)、[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[归一化、中心化与尺度/温度](normalization-scaling.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **17** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-20 | [C769](../../../experiments/2026-12-20_c769-train-cap-long-horizon-initpatch-freshstream/README.md) | C769 训练期硬 cap 1.95 + init patch + fresh stream 长程（CG-C 检验） | `semantic_fail`：G0/G1 centering/improvement/G6/G2/G3/G4/G5 全 PASS（`msg/h .365656/.361177`、own CE `5.1043/5.4711` 比 C753 低 `−.0654/−.1198`）；仅 G1 NI vs C753 FAIL（val top1 `.68066<.6821`、`pr_txt 43.233<43.7`；eval 仅 `pr_txt 47.536<48.9`） | [读出/探针][]、[Decoder 源消费][]、[数据/评测][] |
| 2026-12-20 | [C767](../../../experiments/2026-12-20_c767-resume-stream-offset-control/README.md) | C767 续训数据流偏移对照（C753 step1800→2100 无 cap + fresh stream skip 2400） | `stream_offset_removes_ce_drift`（G0/G4 PASS）：fresh stream 移除 C757 CE drift（own CE 低于 C753）；G5 无 cap FAIL；G1 NI 仅 text PR FAIL | [Decoder 源消费][]、[读出/探针][]、[数据/评测][] |
| 2026-12-20 | [C760](../../../experiments/2026-12-20_c760-ce-drift-attribution/README.md) | C760 C753→C757 natural96 CE drift 归因（只读模块替换+温度校准） | 预注册 `representation_side_drift`（G0 PASS）：decoder blocks 替换恢复 100/96%、head 23/33%、温度校准仅恢复 20.2% | [Decoder 源消费][]、[读出/探针][]、[数据/评测][] |
| 2026-12-17 | [C635](../../../experiments/2026-12-17_c635-protected-head-freeze-pre-cross-attn/README.md) | C635 pre-decoder source… | 状态：COMPLETED | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-17 | [C605](../../../experiments/2026-12-17_c605-natural-head-lr/README.md) | C605 自然 caption：decoder 源残差 + 输出头参数组学习率倍率（C603 续） | 状态：COMPLETED | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-17 | [C603](../../../experiments/2026-12-17_c603-natural-source-skip/README.md) | C603 自然 caption 训练：decoder hidden 源残差直通 h_out = h +… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-17 | [C602](../../../experiments/2026-12-17_c602-natural-skip-sim/README.md) | C602 只读模拟：自然 caption 上 decoder hidden + reader Z… | 状态：COMPLETED（westb4090/L0729，raw/skip_sim.json… | [Decoder 源消费][] |
| 2026-12-17 | [C601](../../../experiments/2026-12-17_c601-natural-head-probe/README.md) | C601 自然 caption 只读探针：hidden 源差异衰减到 .0056，闭式词表头也不改善源依赖 | 状态：COMPLETED（westb4090/L0728，raw/probe.json，已释放租约） | [读出/探针][] |
| 2026-12-17 | [C599](../../../experiments/2026-12-17_c599-cloze-head-rawridge/README.md) | C599 输出头标定的原空间中心化岭回归（C598 续）：去掉逐维标准化的 1/sd 放大 | 状态：COMPLETED | [归一化/尺度][]、[读出/探针][] |
| 2026-12-17 | [C598](../../../experiments/2026-12-17_c598-cloze-head-holdtemp/README.md) | C598 输出头标定的真留出温度校准（C597 续）：在不交 train 留出集联合选 λ 与 τ | 状态：COMPLETED | [归一化/尺度][]、[读出/探针][] |
| 2026-12-17 | [C597](../../../experiments/2026-12-17_c597-cloze-head-augcal/README.md) | C597 输出头标定的增强分布匹配（C596 续）：标定/重标定包含水平翻转副本 | 状态：COMPLETED | [读出/探针][] |
| 2026-12-17 | [C596](../../../experiments/2026-12-17_c596-cloze-head-cv/README.md) | C596 输出头标定的真留出岭正则选择（C595 续）：取消温度、按留出 CE 选 λ | 状态：COMPLETED | [归一化/尺度][]、[损失目标][]、[读出/探针][] |
| 2026-12-17 | [C595](../../../experiments/2026-12-17_c595-cloze-head-temp/README.md) | C595 文本输出头标定的温度校准（C594 续）：控制 logit 尺度并检验训练健康 | 状态：COMPLETED | [归一化/尺度][]、[读出/探针][] |
| 2026-12-17 | [C594](../../../experiments/2026-12-17_c594-cloze-head-recalibrated/README.md) | C594 周期性文本输出头重标定（C593b 续）：跟踪 decoder hidden 漂移… | 状态：COMPLETED | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-17 | [C593](../../../experiments/2026-12-17_c593-cloze-head-calibrated/README.md) | C593 文本输出头监督帧标定（C589 固定词表 cloze）：把 decoder hidden… | 状态：COMPLETED（C593 首轮 freeze 名单漏… | [语义对齐][]、[Decoder 源消费][]、[读出/探针][] |
| 2026-12-17 | [C592](../../../experiments/2026-12-17_c592-cloze-stage-probe/README.md) | C592 固定词表 cloze 分级线性探针：源类别信息在输出头处断崖 | 状态：COMPLETED（westb4090/L0719… | [读出/探针][] |
| 2026-12-16 | [C571](../../../experiments/2026-12-16_c571-source-answer-ce-100/README.md) | C571 源条件答案 CE：全词表 own/donor 命中提高，但 2→3 回退、控制尾部与梯度代价未过门 | 状态：COMPLETED /… | [Decoder 源消费][]、[训练/优化][] |

[语义对齐]: alignment-coordinate.md
[Decoder 源消费]: decoder-source.md
[反塌缩/几何]: anticollapse-geometry.md
[归一化/尺度]: normalization-scaling.md
[记忆/矩]: memory-moments.md
[损失目标]: loss-objective.md
[读出/探针]: readout-probe.md
[Encoder/主干]: encoder-trunk-pooling.md
[多模态接入]: multimodal-access-routing.md
[Gauge/故障]: gauge-fault-isolation.md
[数据/评测]: data-eval-protocol.md
[训练/优化]: training-optimizer.md
[区域 Grounding]: region-grounding.md
