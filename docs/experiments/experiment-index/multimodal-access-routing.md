# 多模态接入、路由、槽位与对应性

> **关注问题**：多模态扩展与生命周期：动态模态接入/退役/注册表、缺失模态、slot/自适应槽位/事件读出、路由 R0–R3、new-modality 对应性门 G1–G5（对应 ≠ 帧）与共享/私有分解、多视图/跨视图共享坐标。
> **相关方向**：[读出、线性探针与检索/语义测量](readout-probe.md)、[语义对齐、坐标帧与跨模态对应](alignment-coordinate.md)、[数据、评测与实验协议审计](data-eval-protocol.md)、[训练、优化器、调度与恢复](training-optimizer.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **17** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-27 | [E026](../../../experiments/2026-12-27_e026-spt-onlinestats-gpu-from0-s100/README.md) | [E] E026 SPT OnlineStats 目标接口 GPU from-zero 100 步三臂 screen（base/target/legacy） | `screen_descriptive_completed`：G0 全 PASS；target valid 全程 1、soft_mod 0.996→0.914、soft_head 6 key；target vs base/legacy 训练 loss/recon 部分更低但 detail497 grounded acc/span 与 donor agreement 回退；单 seed/100 步描述性、默认关 | [损失目标][] |
| 2026-12-17 | [C634](../../../experiments/2026-12-17_c634-c568-modality-heads/README.md) | [E] C634：C568 冻结共享 W → 模态独立 W_image/W_text（self 目标） | — | — |
| 2026-12-16 | [2026-12-16_g5-readout-transfer-v118](../../../experiments/2026-12-16_g5-readout-transfer-v118/README.md) | [P] G5/v118：拟合读出的跨 ckpt 可移植性——失配几乎全在均值 | — | [读出/探针][]、[训练/优化][] |
| 2026-12-16 | [2026-12-16_g5-drift-geometry-v119](../../../experiments/2026-12-16_g5-drift-geometry-v119/README.md) | [P] G5/v119：跨 ckpt 漂移的几何——不是"只是平移" | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-16 | [2026-12-16_g4-promotion-cost-v107](../../../experiments/2026-12-16_g4-promotion-cost-v107/README.md) | [P] G4/v107：提升的读出迁移代价——陈旧读出、共享读出与重拟合 | — | [记忆/矩][]、[读出/探针][] |
| 2026-12-16 | [2026-12-16_g4-multi-candidate-v105](../../../experiments/2026-12-16_g4-multi-candidate-v105/README.md) | [P] G4/v105：多候选接入的显著性折算（Šidák）与功效代价 | — | [数据/评测][] |
| 2026-12-16 | [2026-12-16_g4-linear-promotion-v112](../../../experiments/2026-12-16_g4-linear-promotion-v112/README.md) | [P] G4/v112：线性映射能读到对应，但不是共享帧 | — | [语义对齐][] |
| 2026-12-16 | [2026-12-16_g4-correspondence-specificity-v110](../../../experiments/2026-12-16_g4-correspondence-specificity-v110/README.md) | [P] G4/v110：对应门的拒绝侧特异性——在真值 region–phrase 已知负例上复核 | — | [区域 Grounding][] |
| 2026-12-16 | [2026-12-16_g4-correspondence-power-v104](../../../experiments/2026-12-16_g4-correspondence-power-v104/README.md) | [P] G4/v104：对应型证据的功效曲线——min_pairs 从设计值变成标定值 | — | [读出/探针][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g4-correspondence-gate-v103](../../../experiments/2026-12-16_g4-correspondence-gate-v103/README.md) | [D] G4/v103：语义新模态的对应型接入证据——置换零标定 + 协议实现 | — | [读出/探针][]、[数据/评测][] |
| 2026-12-16 | [2026-12-16_g3-unknown-frame-reject-v132](../../../experiments/2026-12-16_g3-unknown-frame-reject-v132/README.md) | [P] G3/v132：帧库外的帧能否被拒识 | — | [语义对齐][] |
| 2026-12-16 | [2026-12-16_g3-two-stage-frame-gate-v125](../../../experiments/2026-12-16_g3-two-stage-frame-gate-v125/README.md) | [P] G3/v125：帧识别的二段验证——「路由后是否归位」压低内容故障误判 | — | [语义对齐][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g3-protocol-mismatch-v133](../../../experiments/2026-12-16_g3-protocol-mismatch-v133/README.md) | [P] G3/v133：声明帧正确但预处理协议不同——闭集验证只识破一半 | — | [数据/评测][] |
| 2026-12-16 | [2026-12-16_g3-frame-identification-v124](../../../experiments/2026-12-16_g3-frame-identification-v124/README.md) | [P] G3/v124：逐行帧识别与读出路由——有帧库时无标签定位「这一行来自另一帧」 | — | [语义对齐][]、[读出/探针][] |
| 2026-12-16 | [2026-12-16_g3-both-retrieval-directions-v131](../../../experiments/2026-12-16_g3-both-retrieval-directions-v131/README.md) | [P] G3/v131：路由收益是否方向对称——i2t 与 t2i 双口径 | — | [读出/探针][]、[数据/评测][] |
| 2026-12-16 | [2026-12-16_g2-real-feature-probe-v90](../../../experiments/2026-12-16_g2-real-feature-probe-v90/README.md) | [P] G2/v90：真实 checkpoint 图文特征上的帧估计——生产门直接拒绝（DEV §2.2.124.5） | — | [读出/探针][]、[训练/优化][] |
| 2026-12-16 | [2026-12-16_g2-real-cca-probe-v91](../../../experiments/2026-12-16_g2-real-cca-probe-v91/README.md) | [P] G2/v91：CCA / 岭桥共享子空间里也没有可认证的正交帧（真实特征，只读） | — | [语义对齐][]、[反塌缩/几何][]、[读出/探针][]、[Gauge/故障][] |

[语义对齐]: alignment-coordinate.md
[Decoder 源消费]: decoder-source.md
[反塌缩/几何]: anticollapse-geometry.md
[归一化/尺度]: normalization-scaling.md
[记忆/矩]: memory-moments.md
[损失目标]: loss-objective.md
[读出/探针]: readout-probe.md
[Encoder/主干]: encoder-trunk-pooling.md
[Gauge/故障]: gauge-fault-isolation.md
[Decoder 输出]: decoder-output-head.md
[数据/评测]: data-eval-protocol.md
[训练/优化]: training-optimizer.md
[区域 Grounding]: region-grounding.md
