# 记忆系统、M̄ 与矩统计

> **关注问题**：记忆系统与统计矩：M̄（W/B、Chan/EMA、二阶/高阶矩、FIFO/窗口统计、token/序列矩）、记忆库/参考锚点/版本化记忆、陈旧性与统计可估计边界；memory-bank 匹配与统计摘要实验。
> **相关方向**：[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[读出、线性探针与检索/语义测量](readout-probe.md)、[Encoder、主干与池化/序列结构](encoder-trunk-pooling.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **59** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-17 | [C639](../../../experiments/2026-12-17_c639-c638-ema-natural-multiseed/README.md) | C639 EMA 共训 PR 守卫：自然 caption、seed42/43 配对验证 | 状态：COMPLETED | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-17 | `2026-12-17_c638-c638-ema-natural-multiseed` | — | — | [训练/优化][] |
| 2026-12-17 | [C630](../../../experiments/2026-12-17_c630-c625-cotrain-adaptive-fifo/README.md) | C630 共训 PR 守卫：充分统计量 FIFO 与 EMA 有效样本 | 状态：6 个 200 步臂全部 COMPLETE | [反塌缩/几何][] |
| 2026-12-17 | `2026-12-17_c629-c625-cotrain-adaptive-fifo` | — | — | [反塌缩/几何][] |
| 2026-12-17 | [C609](../../../experiments/2026-12-17_c609-cloze-mean-pr/README.md) | C609 全 encoder 共训 + 窗口总协方差 PR 守卫 + 图像序列均值 FIFO PR… | 状态：COMPLETED | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-17 | [C608](../../../experiments/2026-12-17_c608-cloze-window-total-pr/README.md) | C608 全 encoder 共训 + 跨样本 FIFO 窗口总协方差 PR 守卫（C607 续） | 状态：COMPLETED | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-16 | [2026-12-16_image-gauge-ema-warmup-300](../../../experiments/2026-12-16_image-gauge-ema-warmup-300/README.md) | EMA 谱守卫 warmup 校正版 300 步（gauge_ema_norm300） | 状态：已完成 · G2/G5/G6 PASS，G1/G3/G4 FAIL（阴性） | [反塌缩/几何][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g4-promotion-cost-v107](../../../experiments/2026-12-16_g4-promotion-cost-v107/README.md) | G4/v107：提升的读出迁移代价——陈旧读出、共享读出与重拟合 | — | [读出/探针][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-four-readout-sides-v129](../../../experiments/2026-12-16_g3-four-readout-sides-v129/README.md) | G3/v129：双侧漂移的帧识别——四读出判「哪一侧陈旧」 | — | [读出/探针][] |
| 2026-12-16 | [C561](../../../experiments/2026-12-16_c561-shared-head-nce-100/README.md) | C561 共享适配器 + 队列 InfoNCE：100 步未建立跨模态身份，G1/G2/G4 失败 | 裁决：不延长、不扫 τ/权重/步数 | [损失目标][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-16 | [C553](../../../experiments/2026-12-16_c553-queue-nce-100/README.md) | C553 队列 InfoNCE + 共享适配器（§2.2.170）：单臂 × 100 步 | 状态：已预注册、脚本就绪、排在 C552 之后 | [损失目标][]、[Encoder/主干][] |
| 2026-12-15 | [2026-12-15_image-gauge-ema-guard-300](../../../experiments/2026-12-15_image-gauge-ema-guard-300/README.md) | EMA 谱守卫 300 步：把「窗口样本谱」换成「跨 step EMA 谱」 | 状态：已完成 · G1/G2/G3 FAIL、G4/G5/G6 PASS（阴性… | [反塌缩/几何][]、[Gauge/故障][] |
| 2026-12-15 | [C500](../../../experiments/2026-12-15_c500-sng-image-bank/README.md) | C500 SNG image-path frozen bank | 状态：Gate 0 未完成 | — |
| 2026-12-15 | `2026-12-15_c499-sng-image-bank` | — | — | — |
| 2026-12-14 | [C398](../../../experiments/2026-12-14_c398-variance-guarded-relational/README.md) | C398 带方差守卫的二阶目标：z-scored distance correlation 预注册 | — | [反塌缩/几何][] |
| 2026-12-14 | [C394](../../../experiments/2026-12-14_c394-memory-bank-relational/README.md) | C394 几何审计：reader 确实卡在有效秩/带宽；PR 尾部不稳健；二阶目标预注册 | — | [Decoder 源消费][]、[反塌缩/几何][]、[数据/评测][] |
| 2026-12-14 | [C366](../../../experiments/2026-12-14_c366-concept-set-readout/README.md) | C366 概念集合读出：词宽度真实存在（颜色 κ 38 vs 物体 66），但逐词协方差不改善读出（CPU… | 结论先行：宽度是真的（颜色类 κ≈38，物体类 κ≈66，词级 bootstrap CI 排除… | [反塌缩/几何][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-class-gram/README.md) | C364 类均值 Gram 记忆目标：把二阶语义结构变成可优化的目标（预注册，基座改为 300 步） | — | [语义对齐][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-14 | [C361](../../../experiments/2026-12-14_c361-bridge-memory-staleness/README.md) | C361 桥的矩记忆对陈旧失明：post-hoc 443 行无标签校准 6.59×，ckpt 内在线累积 R… | 结论先行：不可用，但同一 ckpt 的模型本身够用 | [反塌缩/几何][]、[读出/探针][]、[训练/优化][] |
| 2026-12-14 | [C351](../../../experiments/2026-12-14_c351-readout-bank/README.md) | C351 配对记忆读出头：机制成立、几何零代价，但 100 步在线 FIFO 因覆盖与陈旧未过门 | — | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-14 | [C349](../../../experiments/2026-12-14_c349-token-fifo-covariance/README.md) | C349 跨图 token FIFO + 非对角相关惩罚：把软反塌缩升级为秩证书（条件性预注册，未跑） | — | [反塌缩/几何][] |
| 2026-12-14 | [C339](../../../experiments/2026-12-14_c339-mop-token-readout/README.md) | C339 MoP vs 单共享 P：混合组候选上的分组投影记忆 | 结论：图像 token 有组内词身份，但 P 是组特定线性轴 | [读出/探针][] |
| 2026-12-14 | [C331](../../../experiments/2026-12-14_c331-ema-logit-bias/README.md) | C331 跨 step EMA 类均值 logit 偏置：100 步——去偏消除类吞并，但 C315 的… | — | [语义对齐][]、[Decoder 输出][] |
| 2026-12-14 | [C323](../../../experiments/2026-12-14_c323-residual-queue-infonce/README.md) | C323 残差队列 InfoNCE：100 步阴性——类内方差被压掉 3–4.5×，instance… | — | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[读出/探针][] |
| 2026-12-13 | [2026-12-13_teacher-interface-audit](../../../experiments/2026-12-13_teacher-interface-audit/README.md) | 教师 bank 样本级接口审计：train-center 85/84 是当前唯一稳定对齐，content 仅… | 裁决：教师 bank key 是当前唯一稳定的样本级对齐接口：训练清单中心（v2）在 103… | [语义对齐][]、[数据/评测][] |
| 2026-12-13 | `2026-12-13_teacher-bank-artifact` | — | — | — |
| 2026-12-13 | [C275](../../../experiments/2026-12-13_c275-valid-pair-nuisance-null/README.md) | C275 valid 配对 ridge 的长度层内 null：长度不能解释信号，大记忆仍不足 | 裁决：长度层内配对零模型被显著超过 | [读出/探针][]、[数据/评测][] |
| 2026-12-13 | [C271](../../../experiments/2026-12-13_c271-valid-embed-memory-bridge-budget/README.md) | C271 valid 小记忆 early-embed 桥预算：i2t 几乎无增益，不实现 FIFO ridge | 裁决：不满足在线桥预注册门禁 | [读出/探针][]、[训练/优化][] |
| 2026-12-13 | [C264](../../../experiments/2026-12-13_c264-paired-memory-ridge-bridge/README.md) | C264 配对记忆 ridge bridge：final-only 因果预算门禁未通过，未接入训练 | 裁决：停止 final-only 训练接线 | [读出/探针][]、[多模态接入][]、[训练/优化][] |
| 2026-12-13 | [C261](../../../experiments/2026-12-13_c261-text-decoder-clean-z-fit/README.md) | C261 decoder-only clean-Z SFT：400 行有限拟合、不迁移；16 行重复记忆恶化… | 裁决：400 行主实验只让 fit64 all-valid CE 降 0.327 nats（未达… | [Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-13 | [C200](../../../experiments/2026-12-13_c200-p0-head-curve/README.md) | C200 P0 冻结 bank 头的数据/步数曲线（100 → 200） | 结论（收窄）：P0 bank 读出在 1600 次配对采样处达到 holdout… | [数据/评测][]、[训练/优化][] |
| 2026-12-12 | [C236](../../../experiments/2026-12-12_c236-bank-key-content-readout/README.md) | C236 强教师 bank key × 内容 token 读出：100 步仍在地板 | 裁决：否定“只要 key 足够强、query 换成内容 token 注意力读出，100… | [语义对齐][]、[读出/探针][] |
| 2026-12-12 | [C232](../../../experiments/2026-12-12_c232-moment-bank-readout/README.md) | C232 同队列双读出：矩 Bank 不能替代真实 InfoNCE 负键 | 裁决：主门禁失败，停止“纯 $(n,\mu,\Sigma)$ 矩 Bank 替代… | [反塌缩/几何][]、[损失目标][]、[读出/探针][] |
| 2026-12-12 | [C222](../../../experiments/2026-12-12_c222-image-adam-update-dose/README.md) | C222 固定矩 Adam 剂量：原始梯度差被二阶矩显著吸收，不支持直接放大图像损失 | 结论：不支持仅凭 C219/C221 的原始梯度 L2 小就放大图像 recon/cross | [反塌缩/几何][]、[损失目标][]、[训练/优化][] |
| 2026-12-12 | [C208](../../../experiments/2026-12-12_c208-default-infonce-bank/README.md) | C208 默认学生 Z InfoNCE + FIFO bank：配置启用与 100 步验证 | 裁决：实现/运行通过 | [损失目标][]、[Gauge/故障][] |
| 2026-12-12 | [C198](../../../experiments/2026-12-12_c198-frozen-key/README.md) | C198 冻结教师线性 key 映射（P0 bank → 内容 query） | 裁决（内容侧）：不扩到 200/300/400 步，不扫权重/队列/温度，不转默认 | — |
| 2026-12-11 | [C197](../../../experiments/2026-12-11_c197-conditional-memory-ab/README.md) | C197 条件记忆与反事实对齐短程 A/B | — | [语义对齐][] |
| 2026-12-10 | [2026-12-10_p1-sample-contrast](../../../experiments/2026-12-10_p1-sample-contrast/README.md) | P1 样本级对比头与 B=1 队列反塌缩：300 步远程对照（2026-12-10） | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-10 | [C193](../../../experiments/2026-12-10_c193-modality-scope/README.md) | C193：混合配对 batch 的按模态更新掩码与 EMA 冻结 | — | [多模态接入][] |
| 2026-12-10 | [C152](../../../experiments/2026-12-10_c152-uncentered-spectral/README.md) | C152：非中心化二阶矩谱的常数点逃逸边界 | 裁决：不实现训练项、不跑远程实验、不改变默认谱势 | [反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-09 | [C130](../../../experiments/2026-12-09_c130-sequence-fifo-ab/README.md) | C130：序列均值跨 step FIFO 的百步同配方 A/B | — | — |
| 2026-12-09 | [C127](../../../experiments/2026-12-09_c127-sequence-fifo/README.md) | C127：跨 step 序列均值精确行 FIFO 的实现与 GPU 预检 | — | — |
| 2026-12-09 | [C121](../../../experiments/2026-12-09_c121-autocast-stat-audit/README.md) | C121：C119 之后的二阶/Gram 统计 autocast 审计与精度修复 | — | [损失目标][]、[数据/评测][] |
| 2026-12-09 | [C119](../../../experiments/2026-12-09_c119-mbar-psd/README.md) | C119：M̄ 二阶矩的 autocast 精度缺陷与修复 | — | [反塌缩/几何][] |
| 2026-12-09 | [C116](../../../experiments/2026-12-09_c116-mbar-diagnostics/README.md) | C116：M̄ 最终窗口口径、EMA 滞后与 W/G/B 只读审计 | — | [数据/评测][] |
| 2026-12-09 | [C114](../../../experiments/2026-12-09_c114-mbar-ab/README.md) | C114：\(\bar M\) window 历史合并的 on/off 百步 A/B | — | — |
| 2026-12-09 | [C107](../../../experiments/2026-12-09_c107-moment-reset/README.md) | C107：Adam 历史动量冲突定位与一次性清零反事实 | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-08 | [C94](../../../experiments/2026-12-08_c94-pooled-cross-moment/README.md) | C94：pooled 配对联合矩的置换零分布、长度残差与 half-split 泛化 | — | [反塌缩/几何][]、[Encoder/主干][]、[数据/评测][] |
| 2026-12-08 | [C93](../../../experiments/2026-12-08_c93-joint-moments/README.md) | C93：联合模态向量与 \(C_{IT}\) 独立矩工具 | — | [反塌缩/几何][] |
| 2026-12-08 | [C80](../../../experiments/2026-12-08_c80-stat-predictability/README.md) | C80 方案 A 只读预检：低维二阶摘要可拟合但 held-out 泛化弱，长度先验解释主要文本收益 | 裁决：不建议据此进入方案 A 的端到端训练 | — |
| 2026-12-08 | `2026-12-08_c80-stat-mask-predict` | — | — | — |
| 2026-12-08 | `2026-12-08_c79-stat-mask-predict` | — | — | — |
| 2026-12-08 | [C54](../../../experiments/2026-12-08_c54-crossmodal-ridge/README.md) | C54 跨模态 pooled Z 线性 ridge：训练行可记忆，held-out 配对不泛化 | 裁决：不继续扫 λ，不据此提出新的跨模态对齐损失 | [语义对齐][]、[读出/探针][]、[Encoder/主干][]、[多模态接入][] |
| 2026-12-07 | [C29](../../../experiments/2026-12-07_c29-reader-fixed4/README.md) | C29 固定 4 对 reader/decoder 拟合：能记忆但不迁移 | 裁决：通路可以记忆 4 对，但没有 held-out 配对泛化 | [Decoder 源消费][] |
| 2026-12-06 | [2026-12-06_recon0-frontend-mechanism](../../../experiments/2026-12-06_recon0-frontend-mechanism/README.md) | Recon=0 前端机制消融：recon 不是集中的必要驱动 | — | [损失目标][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_nocrossrec-frontend-mechanism](../../../experiments/2026-12-06_nocrossrec-frontend-mechanism/README.md) | Recon=0 + Cross=0：前端集中仍存在 | — | [损失目标][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_jepa-only-mechanism](../../../experiments/2026-12-06_jepa-only-mechanism/README.md) | JEPA-only、C7-only 与 Gram=0：能量—秩分叉及 SSM 扫描归因 | — | [反塌缩/几何][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-05 | `2026-12-05_mbar-wg-b1g4-g8` | — | — | [多模态接入][] |
| 2026-12-05 | [2026-12-05_mbar-position-q](../../../experiments/2026-12-05_mbar-position-q/README.md) | M̄ 序列 W/G 与内容位置 q 诊断：短程验证报告 | — | [Encoder/主干][] |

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
