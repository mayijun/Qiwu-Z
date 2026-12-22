# 记忆系统、M̄ 与矩统计

> **关注问题**：记忆系统与统计矩：M̄（W/B、Chan/EMA、二阶/高阶矩、FIFO/窗口统计、token/序列矩）、记忆库/参考锚点/版本化记忆、陈旧性与统计可估计边界；memory-bank 匹配与统计摘要实验。
> **相关方向**：[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[读出、线性探针与检索/语义测量](readout-probe.md)、[Encoder、主干与池化/序列结构](encoder-trunk-pooling.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **8** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-17 | [C639](../../../experiments/2026-12-17_c639-c638-ema-natural-multiseed/README.md) | C639 EMA 共训 PR 守卫：自然 caption、seed42/43 配对验证 | 状态：COMPLETED | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-17 | [C630](../../../experiments/2026-12-17_c630-c625-cotrain-adaptive-fifo/README.md) | C630 共训 PR 守卫：充分统计量 FIFO 与 EMA 有效样本 | 状态：6 个 200 步臂全部 COMPLETE | [反塌缩/几何][] |
| 2026-12-17 | [C609](../../../experiments/2026-12-17_c609-cloze-mean-pr/README.md) | C609 全 encoder 共训 + 窗口总协方差 PR 守卫 + 图像序列均值 FIFO PR… | 状态：COMPLETED | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-17 | [C608](../../../experiments/2026-12-17_c608-cloze-window-total-pr/README.md) | C608 全 encoder 共训 + 跨样本 FIFO 窗口总协方差 PR 守卫（C607 续） | 状态：COMPLETED | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-16 | [2026-12-16_g4-promotion-cost-v107](../../../experiments/2026-12-16_g4-promotion-cost-v107/README.md) | G4/v107：提升的读出迁移代价——陈旧读出、共享读出与重拟合 | — | [读出/探针][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-four-readout-sides-v129](../../../experiments/2026-12-16_g3-four-readout-sides-v129/README.md) | G3/v129：双侧漂移的帧识别——四读出判「哪一侧陈旧」 | — | [读出/探针][] |
| 2026-12-16 | [C561](../../../experiments/2026-12-16_c561-shared-head-nce-100/README.md) | C561 共享适配器 + 队列 InfoNCE：100 步未建立跨模态身份，G1/G2/G4 失败 | 裁决：不延长、不扫 τ/权重/步数 | [损失目标][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-16 | [C553](../../../experiments/2026-12-16_c553-queue-nce-100/README.md) | C553 队列 InfoNCE + 共享适配器（§2.2.170）：单臂 × 100 步 | 状态：已预注册、脚本就绪、排在 C552 之后 | [损失目标][]、[Encoder/主干][] |

[语义对齐]: alignment-coordinate.md
[Decoder 源消费]: decoder-source.md
[反塌缩/几何]: anticollapse-geometry.md
[归一化/尺度]: normalization-scaling.md
[损失目标]: loss-objective.md
[读出/探针]: readout-probe.md
[Encoder/主干]: encoder-trunk-pooling.md
[多模态接入]: multimodal-access-routing.md
[Gauge/故障]: gauge-fault-isolation.md
[Decoder 输出]: decoder-output-head.md
[数据/评测]: data-eval-protocol.md
[训练/优化]: training-optimizer.md
