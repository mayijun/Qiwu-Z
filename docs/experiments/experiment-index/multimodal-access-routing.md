# 多模态接入、路由、槽位与对应性

> **关注问题**：多模态扩展与生命周期：动态模态接入/退役/注册表、缺失模态、slot/自适应槽位/事件读出、路由 R0–R3、new-modality 对应性门 G1–G5（对应 ≠ 帧）与共享/私有分解、多视图/跨视图共享坐标。
> **相关方向**：[读出、线性探针与检索/语义测量](readout-probe.md)、[语义对齐、坐标帧与跨模态对应](alignment-coordinate.md)、[数据、评测与实验协议审计](data-eval-protocol.md)、[训练、优化器、调度与恢复](training-optimizer.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **44** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-17 | `2026-12-17_retire-westc4090` | — | — | — |
| 2026-12-17 | [C634](../../../experiments/2026-12-17_c634-c568-modality-heads/README.md) | C634：C568 冻结共享 W → 模态独立 W_image/W_text（self 目标） | — | — |
| 2026-12-17 | `2026-12-17_c633-c568-modality-heads` | — | — | — |
| 2026-12-16 | `2026-12-16_retire-weste4080` | — | — | — |
| 2026-12-16 | [2026-12-16_g5-readout-transfer-v118](../../../experiments/2026-12-16_g5-readout-transfer-v118/README.md) | G5/v118：拟合读出的跨 ckpt 可移植性——失配几乎全在均值 | — | [读出/探针][]、[训练/优化][] |
| 2026-12-16 | [2026-12-16_g5-drift-geometry-v119](../../../experiments/2026-12-16_g5-drift-geometry-v119/README.md) | G5/v119：跨 ckpt 漂移的几何——不是"只是平移" | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-16 | [2026-12-16_g4-promotion-cost-v107](../../../experiments/2026-12-16_g4-promotion-cost-v107/README.md) | G4/v107：提升的读出迁移代价——陈旧读出、共享读出与重拟合 | — | [记忆/矩][]、[读出/探针][] |
| 2026-12-16 | [2026-12-16_g4-multi-candidate-v105](../../../experiments/2026-12-16_g4-multi-candidate-v105/README.md) | G4/v105：多候选接入的显著性折算（Šidák）与功效代价 | — | [数据/评测][] |
| 2026-12-16 | [2026-12-16_g4-linear-promotion-v112](../../../experiments/2026-12-16_g4-linear-promotion-v112/README.md) | G4/v112：线性映射能读到对应，但不是共享帧 | — | [语义对齐][] |
| 2026-12-16 | [2026-12-16_g4-correspondence-specificity-v110](../../../experiments/2026-12-16_g4-correspondence-specificity-v110/README.md) | G4/v110：对应门的拒绝侧特异性——在真值 region–phrase 已知负例上复核 | — | [区域 Grounding][] |
| 2026-12-16 | [2026-12-16_g4-correspondence-power-v104](../../../experiments/2026-12-16_g4-correspondence-power-v104/README.md) | G4/v104：对应型证据的功效曲线——min_pairs 从设计值变成标定值 | — | [读出/探针][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g4-correspondence-gate-v103](../../../experiments/2026-12-16_g4-correspondence-gate-v103/README.md) | G4/v103：语义新模态的对应型接入证据——置换零标定 + 协议实现 | — | [读出/探针][]、[数据/评测][] |
| 2026-12-16 | [2026-12-16_g3-unknown-frame-reject-v132](../../../experiments/2026-12-16_g3-unknown-frame-reject-v132/README.md) | G3/v132：帧库外的帧能否被拒识 | — | [语义对齐][] |
| 2026-12-16 | [2026-12-16_g3-two-stage-frame-gate-v125](../../../experiments/2026-12-16_g3-two-stage-frame-gate-v125/README.md) | G3/v125：帧识别的二段验证——「路由后是否归位」压低内容故障误判 | — | [语义对齐][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g3-protocol-mismatch-v133](../../../experiments/2026-12-16_g3-protocol-mismatch-v133/README.md) | G3/v133：声明帧正确但预处理协议不同——闭集验证只识破一半 | — | [数据/评测][] |
| 2026-12-16 | [2026-12-16_g3-frame-identification-v124](../../../experiments/2026-12-16_g3-frame-identification-v124/README.md) | G3/v124：逐行帧识别与读出路由——有帧库时无标签定位「这一行来自另一帧」 | — | [语义对齐][]、[读出/探针][] |
| 2026-12-16 | [2026-12-16_g3-both-retrieval-directions-v131](../../../experiments/2026-12-16_g3-both-retrieval-directions-v131/README.md) | G3/v131：路由收益是否方向对称——i2t 与 t2i 双口径 | — | [读出/探针][]、[数据/评测][] |
| 2026-12-16 | [2026-12-16_g2-real-feature-probe-v90](../../../experiments/2026-12-16_g2-real-feature-probe-v90/README.md) | G2/v90：真实 checkpoint 图文特征上的帧估计——生产门直接拒绝（DEV §2.2.124.5） | — | [读出/探针][]、[训练/优化][] |
| 2026-12-16 | [2026-12-16_g2-real-cca-probe-v91](../../../experiments/2026-12-16_g2-real-cca-probe-v91/README.md) | G2/v91：CCA / 岭桥共享子空间里也没有可认证的正交帧（真实特征，只读） | — | [语义对齐][]、[反塌缩/几何][]、[读出/探针][]、[Gauge/故障][] |
| 2026-12-15 | [C482](../../../experiments/2026-12-15_c482-history-route-audit/README.md) | C482：历史实验路线复核台账 | 结论：值得做一次保存权重的官方 eval + source CE，不值得直接延长… | [数据/评测][] |
| 2026-12-15 | `2026-12-15_c481-history-route-audit` | — | — | [数据/评测][] |
| 2026-12-15 | [C404](../../../experiments/2026-12-15_c404-discriminative-pool/README.md) | C404 池化目标的判别式改造 + 语义槽位读出 | 状态（2026-12-15 08:55 更新）： | [读出/探针][]、[Encoder/主干][] |
| 2026-12-14 | `2026-12-14_token-correspondence-p0h-s400` | — | — | — |
| 2026-12-14 | [2026-12-14_modality-gap-rotation](../../../experiments/2026-12-14_modality-gap-rotation/README.md) | 模态间隙是全局正交旋转（只读诊断） | 结论：z_img ≈ R·z_txt + 小内容残差，R 正交 | [反塌缩/几何][] |
| 2026-12-14 | [2026-12-14_cross-modal-mean-target](../../../experiments/2026-12-14_cross-modal-mean-target/README.md) | 跨模态均值目标：把图像 token 均值对齐到冻结文本塔的语义均值（预注册，待跑） | 状态：原 query 版设计已撤回（2026-12-14 17:15），不得按原定义运行 | [语义对齐][] |
| 2026-12-14 | [C397](../../../experiments/2026-12-14_c397-reader-extra-slots/README.md) | C397 reader 带宽/接口：top-k、extra slots 与 slot 专用输出投影预检均为阴性 | 结论：固定锐化只改变支撑，不提高有效秩，且降低 RSA | [Decoder 源消费][] |
| 2026-12-13 | [2026-12-13_text-source-audit](../../../experiments/2026-12-13_text-source-audit/README.md) | 文本源只读审计：caption 前缀/长度不是共享身份缺失的主因，C252 训练不获支持 | 裁决：caption 前缀/模板与长度都不是共享身份缺失的主因 | [语义对齐][]、[Decoder 源消费][]、[读出/探针][]、[数据/评测][] |
| 2026-12-13 | [C300](../../../experiments/2026-12-13_c300-crossmodal-generation-probe/README.md) | C300 跨模态生成判据（DEV §3.19）只读探针：p0h_s400 上 Δ 不可测 | — | [读出/探针][] |
| 2026-12-13 | [C269](../../../experiments/2026-12-13_c269-head-sft-crossmodal-transfer/README.md) | C269 head-only SFT 跨模态迁移：语言结果逐值复现，raw/centered/ridge… | 裁决：跨模态没有迁移 | [归一化/尺度][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-13 | [C264](../../../experiments/2026-12-13_c264-paired-memory-ridge-bridge/README.md) | C264 配对记忆 ridge bridge：final-only 因果预算门禁未通过，未接入训练 | 裁决：停止 final-only 训练接线 | [记忆/矩][]、[读出/探针][]、[训练/优化][] |
| 2026-12-13 | [C262](../../../experiments/2026-12-13_c262-asv-representation-information-gate/README.md) | C262 ASV-D 表示信息门：概念可读，小样本配对弱，完整 token 未稳定优于 pooled | 裁决：未达到“完整 token 相对 pooled 有可复现增量”的预注册标准 | [读出/探针][]、[Encoder/主干][]、[Decoder 输出][] |
| 2026-12-13 | [C256](../../../experiments/2026-12-13_c256-asv-masked-view-minimal/README.md) | C256 ASV-D 最小 masked-view 验证器：可训练、无跨模态迁移 | 裁决：机制激活且未造成 NaN/OOM，但没有显示 raw/centered 跨模态、教师… | [Decoder 输出][] |
| 2026-12-13 | [C250](../../../experiments/2026-12-13_c250-shared-slot/README.md) | C250 共享槽读出 100 步：槽空间 dual 0/2、槽塌缩，raw/居中均未改善 | 裁决：槽空间 eval holdout dual 仅 0/2（门禁 ≥20/103）… | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-13 | [C249](../../../experiments/2026-12-13_c249-representation-ceiling/README.md) | C249 表示上限诊断：token 子空间与非线性 pooled 读出都显示“共享身份”缺失 | 裁决：两个独立诊断给出同一结论：当前内容表示几乎没有跨模态共享身份 | [语义对齐][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-12 | `2026-12-12_p0_crossmodal_cca` | — | — | [语义对齐][] |
| 2026-12-12 | [C202](../../../experiments/2026-12-12_c202-image-text-source-sensitivity/README.md) | C202：对称 image→text token 路由的文本源敏感性预检 | — | [Decoder 源消费][] |
| 2026-12-10 | [C193](../../../experiments/2026-12-10_c193-modality-scope/README.md) | C193：混合配对 batch 的按模态更新掩码与 EMA 冻结 | — | [记忆/矩][] |
| 2026-12-09 | [C118](../../../experiments/2026-12-09_c118-core-route-audit-window/README.md) | C118：shared-core I2T/T2I 窗口梯度路由审计 | 裁决：未达到干预标准，不实施 alternate/project，保持路由 off | [Encoder/主干][]、[数据/评测][]、[训练/优化][] |
| 2026-12-08 | [C76](../../../experiments/2026-12-08_c76-c70-modality-dropout/README.md) | C76 C70 目标内容 dropout：ctx/alternate 100 步对照，跨窗口配对未改善 | 裁决：不转默认，C70 保留 DEV | — |
| 2026-12-08 | [C66](../../../experiments/2026-12-08_c66-q-spiking-adapter/README.md) | C66 CrossModalReader Q 支路 LIF/GELU 适配器：实现、Lean/CPU 门禁与… | 状态：默认 none | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-08 | [C54](../../../experiments/2026-12-08_c54-crossmodal-ridge/README.md) | C54 跨模态 pooled Z 线性 ridge：训练行可记忆，held-out 配对不泛化 | 裁决：不继续扫 λ，不据此提出新的跨模态对齐损失 | [语义对齐][]、[记忆/矩][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-08 | [C49](../../../experiments/2026-12-08_c49-cross-pred-route/README.md) | C49 cross-prediction reader 路由修复：消除目标/源角色互换，配对仍未恢复 | 裁决：保留正确路由，不把旧 cross_pred 曲线当作正确实现的证据 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-06 | [2026-12-06_update-response](../../../experiments/2026-12-06_update-response/README.md) | 文本 JEPA 反转定位与新模态 lr 对照：更新响应、路径和梯度诊断 | — | [损失目标][]、[训练/优化][] |
| 2026-12-05 | `2026-12-05_mbar-wg-b1g4-g8` | — | — | [记忆/矩][] |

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
