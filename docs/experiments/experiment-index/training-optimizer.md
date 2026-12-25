# 训练、优化器、调度与恢复

> **关注问题**：训练过程与工程：优化器（AdamW/8bit/fp32）、学习率/分组 lr/schedule、梯度累积/裁剪/梯度归因、seed 方差与跨批波动、检查点/保存恢复/续训、dtype/性能/显存/吞吐、训练稳定性与实验运维。
> **相关方向**：[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[数据、评测与实验协议审计](data-eval-protocol.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **13** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-19 | [C688](../../../experiments/2026-12-18_c688-dense-patch-pooled-skip/README.md) | [E] C688 S1 pooled dense-token skip-readout（raw dense，seeds 42/43，2-epoch/1 policy epoch） | 完成；主机制门 FAIL（obs zero −1.39%/+3.59%、pred 1/1；VQ health PASS）；零初始化最终 Linear + 1 policy epoch 学习不足；不进入 400-epoch；详见 README | [Encoder/主干](./encoder-trunk-pooling.md)、[读出/探针](./readout-probe.md) |
| 2026-12-18 | [C686](../../../experiments/2026-12-18_c686-dense-patch-prefit-vq/README.md) | [E] C686 dense patch prefit-VQ + 2 policy epochs（paired seeds 42/43） | 完成；short-gate 机制门 PASS（两 seed train/test ≤650、obs zero +522.72%/+125.86%、VQ health 16/16、256/256 combos）；seed42 test−train +26.08% 过拟合边界；coverage 独立报告不宣称；详见 README | [Encoder/主干](./encoder-trunk-pooling.md)、[读出/探针](./readout-probe.md) |
| 2026-12-17 | [C649](../../../experiments/2026-12-17_c649-transformer-qk-norm-seed-variance/README.md) | [E] C649 transformer × QK 归一化：两 seed 方差裁决（未复现 C645） | 裁决：不支持 QK 归一化提升 transformer（也不支持它会稳定地拖差，CI 都跨 0） | [反塌缩/几何][]、[归一化/尺度][]、[Encoder/主干][] |
| 2026-12-17 | [C645](../../../experiments/2026-12-17_c645-transformer-qk-norm-lr-schedule/README.md) | [E] C645 transformer × QK 归一化（三格） | — | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-17 | [C639](../../../experiments/2026-12-17_c639-c638-ema-natural-multiseed/README.md) | [E] C639 EMA 共训 PR 守卫：自然 caption、seed42/43 配对验证 | 状态：COMPLETED | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-17 | [C613](../../../experiments/2026-12-17_c613-natural-crosstn-lr/README.md) | [E] C613 自然 caption：cross-attn 专属 lr×25（C612 欠训练检验） | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-17 | [C605](../../../experiments/2026-12-17_c605-natural-head-lr/README.md) | [E] C605 自然 caption：decoder 源残差 + 输出头参数组学习率倍率（C603 续） | 状态：COMPLETED | [Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-16 | [2026-12-16_g5-readout-transfer-v118](../../../experiments/2026-12-16_g5-readout-transfer-v118/README.md) | [P] G5/v118：拟合读出的跨 ckpt 可移植性——失配几乎全在均值 | — | [读出/探针][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g5-drift-geometry-v119](../../../experiments/2026-12-16_g5-drift-geometry-v119/README.md) | [P] G5/v119：跨 ckpt 漂移的几何——不是"只是平移" | — | [反塌缩/几何][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g2-real-feature-probe-v90](../../../experiments/2026-12-16_g2-real-feature-probe-v90/README.md) | [P] G2/v90：真实 checkpoint 图文特征上的帧估计——生产门直接拒绝（DEV §2.2.124.5） | — | [读出/探针][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_e6-precore-preflight](../../../experiments/2026-12-16_e6-precore-preflight/README.md) | [A] E6 pre-core 只读预检：旋转等变性与线性补偿可达性 | — | [Encoder/主干][]、[数据/评测][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v49](../../../experiments/2026-12-16_dynamics-gauge-toy-v49/README.md) | [P] G4/v49：同一备用反复尝试时的预算语义（DEV §2.2.124.2） | — | [Gauge/故障][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v48](../../../experiments/2026-12-16_dynamics-gauge-toy-v48/README.md) | [P] G4/v48：切换门禁的生命周期预算（DEV §2.2.124.2） | — | [Gauge/故障][] |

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
[动力学/Flow]: dynamics-flow-action.md
[Decoder 输出]: decoder-output-head.md
[数据/评测]: data-eval-protocol.md
[区域 Grounding]: region-grounding.md
