# 归一化、中心化与尺度/温度

> **关注问题**：归一化与尺度：LayerNorm / scalar RMS / RMSNorm、QK norm、token/序列中心化与 position centered、标准化/温度/logit scaling、q-adapter 归一与 scale/normalize 结构。
> **相关方向**：[Encoder、主干与池化/序列结构](encoder-trunk-pooling.md)、[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[读出、线性探针与检索/语义测量](readout-probe.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **54** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-17 | `2026-12-17_c654-cosine-linear-gain` | — | — | [Decoder 源消费][] |
| 2026-12-17 | [C653](../../../experiments/2026-12-17_c653-linear-source-gain/README.md) | C653 固定线性 cross-attn 残差增益 g=ρ（无饱和）300 步 seed42 | 状态：COMPLETED（2026-12-17 21:03） | [Decoder 源消费][] |
| 2026-12-17 | [C652](../../../experiments/2026-12-17_c652-cosine-source-attention/README.md) | C652 cross-attn 余弦归一化 Q/K（logits∈[-1,1]）300 步 seed42 | 状态：COMPLETED（2026-12-17 20:04） | [Decoder 源消费][] |
| 2026-12-17 | [C649](../../../experiments/2026-12-17_c649-transformer-qk-norm-seed-variance/README.md) | C649 transformer × QK 归一化：两 seed 方差裁决（未复现 C645） | 裁决：不支持 QK 归一化提升 transformer（也不支持它会稳定地拖差，CI 都跨 0） | [反塌缩/几何][]、[Encoder/主干][]、[训练/优化][] |
| 2026-12-17 | `2026-12-17_c648-transformer-qk-norm-seed-variance` | — | — | [Encoder/主干][]、[训练/优化][] |
| 2026-12-17 | [C647](../../../experiments/2026-12-17_c647-cross-attn-softcap/README.md) | C647 cross-attn message 软饱和上界（ρ=1/√depth，soft）300 步… | 状态：COMPLETED（2026-12-17 17:12） | [Decoder 源消费][] |
| 2026-12-17 | [C646](../../../experiments/2026-12-17_c646-cross-attn-msg-cap/README.md) | C646 cross-attn message RMS 上界（ρ=1/√depth）300 步… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-17 | [C645](../../../experiments/2026-12-17_c645-transformer-qk-norm-lr-schedule/README.md) | C645 transformer × QK 归一化（三格） | — | [Encoder/主干][]、[训练/优化][] |
| 2026-12-17 | `2026-12-17_c644-transformer-qk-norm-lr-schedule` | — | — | [Encoder/主干][]、[训练/优化][] |
| 2026-12-17 | [C637](../../../experiments/2026-12-17_c637-core-norm-2x2-position/README.md) | C637 core × norm 2×2 与只读位置/顺序诊断 | 状态：四格完成 + 行为/位置探针完成 | [Encoder/主干][] |
| 2026-12-17 | `2026-12-17_c636-core-norm-2x2-position` | — | — | [Encoder/主干][] |
| 2026-12-17 | [C624](../../../experiments/2026-12-17_c624-core-norm-ab-wraw-m4/README.md) | C624 core/norm A/B——当前 W_raw+protect+M4 配方保留 hybrid +… | 状态：COMPLETED | [语义对齐][]、[Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-17 | `2026-12-17_c623-core-norm-ab-wraw-m4` | — | — | [语义对齐][]、[Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-17 | [C599](../../../experiments/2026-12-17_c599-cloze-head-rawridge/README.md) | C599 输出头标定的原空间中心化岭回归（C598 续）：去掉逐维标准化的 1/sd 放大 | 状态：COMPLETED | [读出/探针][]、[Decoder 输出][] |
| 2026-12-17 | [C598](../../../experiments/2026-12-17_c598-cloze-head-holdtemp/README.md) | C598 输出头标定的真留出温度校准（C597 续）：在不交 train 留出集联合选 λ 与 τ | 状态：COMPLETED | [读出/探针][]、[Decoder 输出][] |
| 2026-12-17 | [C596](../../../experiments/2026-12-17_c596-cloze-head-cv/README.md) | C596 输出头标定的真留出岭正则选择（C595 续）：取消温度、按留出 CE 选 λ | 状态：COMPLETED | [损失目标][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-17 | [C595](../../../experiments/2026-12-17_c595-cloze-head-temp/README.md) | C595 文本输出头标定的温度校准（C594 续）：控制 logit 尺度并检验训练健康 | 状态：COMPLETED | [读出/探针][]、[Decoder 输出][] |
| 2026-12-16 | [2026-12-16_g3-triage-operating-characteristic-v123](../../../experiments/2026-12-16_g3-triage-operating-characteristic-v123/README.md) | G3/v123：分诊统计的工作特性——收缩/插值混淆、尺度无关归位比与功效边界 | — | — |
| 2026-12-16 | [2026-12-16_g2-scale-floor-v102](../../../experiments/2026-12-16_g2-scale-floor-v102/README.md) | G2/v102：正交帧残差的尺度下界，以及"为什么被拒"的原因诊断 | — | [反塌缩/几何][] |
| 2026-12-15 | [2026-12-15_zid-frame-audit](../../../experiments/2026-12-15_zid-frame-audit/README.md) | zid200 帧审计与力分解：identity 读出既没有定帧，也没有可辨识换帧；瓶颈是共模饱和 | 状态：完成 | [反塌缩/几何][]、[读出/探针][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_frame-trunk-100](../../../experiments/2026-12-15_frame-trunk-100/README.md) | 帧在共享主干输入端：attention core + 标量 RMSNorm（DEV §2.2.119… | 状态：已完成（六臂，全部 EXIT=0）：B（attention-only +… | [语义对齐][]、[Encoder/主干][] |
| 2026-12-15 | [2026-12-15_centered-cfd-100](../../../experiments/2026-12-15_centered-cfd-100/README.md) | P1b：中心化闭式适配器蒸馏（ccfd，200 步） | 状态：200 步完成、EXIT=0 | [损失目标][]、[Encoder/主干][] |
| 2026-12-15 | [C403](../../../experiments/2026-12-15_c403-centered-pooled-target/README.md) | C403 池化目标去中心：把共模从优化问题里拿掉 | 状态：100 步完成并释放主机 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-14 | [C375](../../../experiments/2026-12-14_c375-centered-feature/README.md) | C375 去中心特征蒸馏：消除秩 1 捷径（待跑） | 状态：已跑（westb4090，exit 0，租约 L0081 已释放） | [损失目标][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364b-centered-source-captioning/README.md) | C364b 去 bag 的源视图训练臂：opt-in 已实现、默认关闭、未启动（D6 给出去 bag… | 状态：implemented_default_off | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-14 | [C358](../../../experiments/2026-12-14_c358-intercept-only/README.md) | C358 只做截距（中心化）的消融臂：把 C354 的"截距 vs 旋转"分开 | 裁决：截距修正单独就能让零样本读出（centered 口径）从 ~0.5–0.7× 抬到… | [损失目标][] |
| 2026-12-14 | [C354](../../../experiments/2026-12-14_c354-orthogonal-bridge/README.md) | C354 读出接口中心化 + 无标签正交桥：同一冻结锚的图像零样本读数 1.93× → 11.80× | — | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-14 | [C352](../../../experiments/2026-12-14_c352-centered-token-readout/README.md) | C352 token 读出分解 + 源通道分解：准确率活在每图 bag 码，逐 token 项可拟合但源盲… | — | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-14 | [C348](../../../experiments/2026-12-14_c348-frozen-source-rehearsal/README.md) | C348 冻结源 32 样本重复 SFT：解码器能读冻结源（CE gap +0.77 nat）… | 状态：已跑（nma1a800，exit 0） | [Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-14 | [C342](../../../experiments/2026-12-14_c342-vocab-scaling-token/README.md) | C342 — 138 词 token 读出的词表放大检验 | 状态：P 拟合 + 100 步周期 refit 完成（2026-12-14） | [读出/探针][] |
| 2026-12-14 | [C335](../../../experiments/2026-12-14_c335-data-scaling-token-readout/README.md) | C335 数据放大：44 词 / 1936 条随机候选任务，检验 train-fit→test 转化 | 裁决：G0c/G1/G2/G3 全过（G2 用无偏 test） | [读出/探针][]、[数据/评测][] |
| 2026-12-14 | [C313](../../../experiments/2026-12-14_c313-cec-gate0ppp/README.md) | C313 CEC Gate 0‴：公共模态只占三分之一，中心化残差仍未过 | 裁决：Gate 0‴ 未通过 | [反塌缩/几何][] |
| 2026-12-13 | [C280](../../../experiments/2026-12-13_c280-residual-surprise-p0h/README.md) | C280 p0h 残差惊喜诊断：上下文可约性稳定，异常尺度不稳定 | 裁决：可约性在两切片复现，但留出白化异常不稳定 | — |
| 2026-12-13 | [C277](../../../experiments/2026-12-13_c277-valid-instance-subspace-gradient/README.md) | C277：valid 实例高秩方向的梯度、参数组尺度与裁剪归因 | 裁决：证据不足以上调任何损失、改默认 mask/结构或直接实施分组裁剪 | [训练/优化][] |
| 2026-12-13 | [C269](../../../experiments/2026-12-13_c269-head-sft-crossmodal-transfer/README.md) | C269 head-only SFT 跨模态迁移：语言结果逐值复现，raw/centered/ridge… | 裁决：跨模态没有迁移 | [读出/探针][]、[多模态接入][]、[Decoder 输出][] |
| 2026-12-13 | [C265](../../../experiments/2026-12-13_c265-raw-core-skip-geometry/README.md) | C265 core-skip 原始几何：只有重拟合 ridge 改善，raw/centered direct… | 裁决：γ=0→2 时，test512 raw direct 仅 1–2 个 top1… | [Decoder 源消费][]、[反塌缩/几何][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C240](../../../experiments/2026-12-13_c240-predictor-output-pair-geometry/README.md) | C240 predictor 输出配对几何：共模强、中心化低秩，不支持直接再加 pooled InfoNCE | 裁决：不支持直接在这些 pooled predictor 输出上再增加普通 InfoNCE | [反塌缩/几何][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-12 | [2026-12-12_validator-confusion](../../../experiments/2026-12-12_validator-confusion/README.md) | 验证器伪配对审计：高精度覆盖不足，双向一致性与多正例上界均低 | — | [数据/评测][] |
| 2026-12-12 | [C221](../../../experiments/2026-12-12_c221-image-mse-gradient-dose/README.md) | C221 图像 MSE 梯度剂量与路径尺度：不是单纯像素平均，也不是 core 单点截断 | 裁决：原始梯度不均衡存在，且沿 decoder backbone/reader/core 持续缩小 | [Encoder/主干][]、[训练/优化][] |
| 2026-12-10 | [C179](../../../experiments/2026-12-10_c179-reader-components/README.md) | C179：分离 reader 的 source message 与 q 残差尺度 | — | [Decoder 源消费][] |
| 2026-12-10 | [C178](../../../experiments/2026-12-10_c178-reader-scale/README.md) | C178：固定 query、隔离 reader 输出尺度的 CE 反事实 | — | [Decoder 源消费][] |
| 2026-12-10 | [C168](../../../experiments/2026-12-10_c168-ce-normalization/README.md) | C168：空目标微批的 CE 归一化边界 | — | — |
| 2026-12-10 | [C152](../../../experiments/2026-12-10_c152-uncentered-spectral/README.md) | C152：非中心化二阶矩谱的常数点逃逸边界 | 裁决：不实现训练项、不跑远程实验、不改变默认谱势 | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-09 | [C120](../../../experiments/2026-12-09_c120-image-recon-norm-source-audit-v2/README.md) | C120：图像重建归约、固定 RGB 标准化与源交换梯度审计 | 裁决：工程实现和有限梯度等价已验证 | [Decoder 源消费][]、[损失目标][]、[数据/评测][]、[训练/优化][] |
| 2026-12-08 | [C78](../../../experiments/2026-12-08_c78-frontend-anchor/README.md) | C78 frontend 归一化锚残差：早期骤降未被阻止，文本几何部分改善但配对未通过 | — | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-07 | [C16](../../../experiments/2026-12-07_c16-frontend-center/README.md) | C16 frontend norm 居中 anchor：低能量相对秩保留，但最终 Z 与配对失败 | 裁决：不转默认、不扫权、不追加图像臂 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-07 | [C15](../../../experiments/2026-12-07_c15-centered-anchor/README.md) | C15 居中 anchor 余弦：文本局部几何部分改善，但未达秩/配对门槛 | 裁决：文本 PR/rank99 与 mask 响应有部分改善，但 rank99=4、图像… | [反塌缩/几何][] |
| 2026-12-06 | [2026-12-06_trace-norm-spectrum](../../../experiments/2026-12-06_trace-norm-spectrum/README.md) | 迹归一化谱势：梯度尺度、谱形状与配对边界 | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-06 | [2026-12-06_centered-cross-pred](../../../experiments/2026-12-06_centered-cross-pred/README.md) | 序列内中心化 cross-prediction：双 seed 短训与预训练检索参照 | — | [损失目标][]、[读出/探针][] |
| 2026-12-06 | [2026-12-06_centered-anchor-feasibility](../../../experiments/2026-12-06_centered-anchor-feasibility/README.md) | C7 居中冻结锚几何保持：数学门禁与可行性报告 | 结论：有限代数与表示空间方向导数的 Lean 门禁已通过 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-06 | [2026-12-06_centered-anchor-audit](../../../experiments/2026-12-06_centered-anchor-audit/README.md) | C7 只读逐序列锚审计 | 结论：在本次 64 个样本（32 held-out + 32 train… | [数据/评测][] |
| 2026-12-06 | [C7](../../../experiments/2026-12-06_c7-rank-targets/README.md) | C7 + 尺度匹配 rank-adaptive 谱：先测 \(r,T_{a,r},\alpha\)，再定… | — | [反塌缩/几何][] |
| 2026-12-06 | [C12](../../../experiments/2026-12-06_c12-token-center/README.md) | C12 SSM 预归一化共模插值：λ0.25 未通过联合验收，不继续扫 λ | 裁决：图像相对秩有部分改善，但绝对能量/死亡维度、文本 rank99 与检索未达标 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-06 | [C11](../../../experiments/2026-12-06_c11-mid-cos/README.md) | C11 中间 frontend block5 余弦锚：训练稳定，但最终秩与配对未改善 | — | [Encoder/主干][]、[训练/优化][] |

[语义对齐]: alignment-coordinate.md
[Decoder 源消费]: decoder-source.md
[反塌缩/几何]: anticollapse-geometry.md
[记忆/矩]: memory-moments.md
[损失目标]: loss-objective.md
[读出/探针]: readout-probe.md
[Encoder/主干]: encoder-trunk-pooling.md
[多模态接入]: multimodal-access-routing.md
[Gauge/故障]: gauge-fault-isolation.md
[Decoder 输出]: decoder-output-head.md
[数据/评测]: data-eval-protocol.md
[训练/优化]: training-optimizer.md
