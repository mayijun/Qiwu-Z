# 区域—短语 Grounding 与区域源选择性

> **关注问题**：区域/短语级对应与定位：phrase→region/box/crop 候选、跨图区域-短语检索、区域 mask/crop/oracle 干预、区域源必要性与区域擦除归因、recolor/区域查询门禁与 grounding 体检。
> **相关方向**：[数据、评测与实验协议审计](data-eval-protocol.md)、[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[读出、线性探针与检索/语义测量](readout-probe.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **42** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [2026-12-16_g4-correspondence-specificity-v110](../../../experiments/2026-12-16_g4-correspondence-specificity-v110/README.md) | G4/v110：对应门的拒绝侧特异性——在真值 region–phrase 已知负例上复核 | — | [多模态接入](multimodal-access-routing.md) |
| 2026-12-16 | [2026-12-16_g2-region-phrase-pair-v100](../../../experiments/2026-12-16_g2-region-phrase-pair-v100/README.md) | G2/v100：真值区域–短语配对上仍然没有实例对应（真实特征，只读） | — | [语义对齐](alignment-coordinate.md) |
| 2026-12-16 | [C184](../../../experiments/2026-12-16_c184-phrase-region-candidates/README.md) | §2.2.184 G0：指称安全的 phrase→region 候选辨识性（只读，预注册） | 状态：标注侧预注册完成；视觉/文本侧只读探针已在固定 ckpt 上跑完 val/test，按预注册判据不通过（G0 阴性），停止本方向。未训练、未改生产代码。 | — |
| 2026-12-15 | [2026-12-15_sam-region-p0](../../../experiments/2026-12-15_sam-region-p0/README.md) | SAM 数据侧 region 掩码 P0（只读几何对照） | 状态：探索性只读，未训练、未改默认配置、未产生新能力 | [反塌缩/几何](anticollapse-geometry.md)、[数据/评测](data-eval-protocol.md) |
| 2026-12-15 | [C521](../../../experiments/2026-12-15_c521-region-erasure-gate/README.md) | C521：区域擦除式归因判据的只读闸门 | 状态：GATE_INVALID_READOUT（两条读数都测不了这个判据；见 §4） | [Decoder 源消费](decoder-source.md) |
| 2026-12-15 | `2026-12-15_c520-region-erasure-gate` | c520 region erasure gate | — | [Decoder 源消费](decoder-source.md) |
| 2026-12-15 | [C498](../../../experiments/2026-12-15_c498-region-text-leakage-audit/README.md) | C498：C446/C452 答案词复制审计——直接泄漏仅 6/68，不能解释区域阴性 | 结论：可直接复制的目标答案 token 只出现在 6/68 个角色（6 对、5 张图），不是普遍现象；没有证据表明它解释了 C446 的无 own-region 优势。 C452 已 mask 全部字母/数字 subword，仍保持 own/other 阴性，因此区域结论的主要边界不是“答案词仍留在原句”。 | [数据/评测](data-eval-protocol.md) |
| 2026-12-15 | `2026-12-15_c497-region-text-leakage-audit` | c497 region text leakage audit | — | [数据/评测](data-eval-protocol.md) |
| 2026-12-15 | `2026-12-15_c496-recolor-matched-query-gate` | c496 recolor matched query gate | — | — |
| 2026-12-15 | `2026-12-15_c495-recolor-matched-query-gate` | c495 recolor matched query gate | — | — |
| 2026-12-15 | [C452](../../../experiments/2026-12-15_c452-contrast-only-region-source/README.md) | C452：全词汇 mask 后的区域源必要复核——仍无正确区域优势 | 状态：只读完成；G1/G2 未通过，不实现区域 ranking loss。 | [Decoder 源消费](decoder-source.md)、[损失目标](loss-objective.md) |
| 2026-12-15 | `2026-12-15_c451-contrast-only-region-source` | c451 contrast only region source | — | [Decoder 源消费](decoder-source.md)、[损失目标](loss-objective.md) |
| 2026-12-15 | [C450](../../../experiments/2026-12-15_c450-region-text-prior-audit/README.md) | C450：C192 区域候选的纯文本充分性审计（待可用离线 LM） | 状态：仅预留与方法设计；未产生模型评分，不可裁决文本先验。 | [Decoder 输出](decoder-output-head.md)、[数据/评测](data-eval-protocol.md) |
| 2026-12-15 | `2026-12-15_c449-region-text-prior-audit` | c449 region text prior audit | — | [数据/评测](data-eval-protocol.md) |
| 2026-12-15 | [C446](../../../experiments/2026-12-15_c446-region-source-necessity/README.md) | C446：C192 区域源必要预检——教师 crop 可解，学生未显示稳定区域特异性 | 状态：只读完成；G1/G2 未通过，不实现/不训练区域 ranking loss。 | [Decoder 源消费](decoder-source.md) |
| 2026-12-15 | `2026-12-15_c445-region-source-necessity` | c445 region source necessity | — | [Decoder 源消费](decoder-source.md) |
| 2026-12-14 | [2026-12-14_cone-text-frame-100](../../../experiments/2026-12-14_cone-text-frame-100/README.md) | 语义锥（文本帧）100 步：把「文本对应 Z 的一个区域」写成 hinge | 状态：2026-12-15 02:25 专用中心修复版 cone_fixedmean_s100 已完成并裁决：未产生跨帧/词方向收益，且 EMA 中心被证实严重滞后，训练内 S0 是共模伪信号。 EXIT=0、step100；P0=invalid_s0_centering_mismatch，P1 fail（identity .0640 vs… | [语义对齐](alignment-coordinate.md)、[反塌缩/几何](anticollapse-geometry.md) |
| 2026-12-13 | [C257](../../../experiments/2026-12-13_c257-vg-relation-grounding/README.md) | C257 VG 关系 grounding：Phase 0 数据映射通过，冻结关系可读性失败，不进入训练 | 裁决：停止 A（关系验证损失/QA 训练）。VG 原生数据规模、谓词覆盖与集中度达标；但 p0h 冻结 Z 上的真/腐蚀 object 二选一 val 仅 47.5%（chance 50%），image-only 44.5%，geometry 49.0%。高频谓词分类的 100% 完全由 predicate 文本自身贡献，图… | [读出/探针](readout-probe.md)、[数据/评测](data-eval-protocol.md) |
| 2026-12-13 | [C253](../../../experiments/2026-12-13_c253-region-phrase-margin/README.md) | C253 区域–短语同图 margin：100 步只有 ~0.001 的 margin 位移，无 top1/身份/内容收益 | 裁决：不转默认、不延长、不扫权重/margin/K/步数。 同图 margin 在两个窗口有统计可辨的正位移（约 +0.001 cosine），但 top1 没有提升、C192 identity advantage 反而下降、content pooled 仍随机、source 使用略弱；训练 hinge 也没有下降趋势。按实际意义判为阴性/微弱。 | [语义对齐](alignment-coordinate.md)、[损失目标](loss-objective.md)、[读出/探针](readout-probe.md) |
| 2026-12-10 | [C187](../../../experiments/2026-12-10_c187-query-region-g0c/README.md) | C187 G0c：query×region 2×2 交互与上下文增益审计 | — | [数据/评测](data-eval-protocol.md) |
| 2026-12-10 | [C185](../../../experiments/2026-12-10_c185-region-utility-g0b/README.md) | C185 G0b：区域 CE 效用的噪声、query 条件性与 train-only 可学习性 | — | — |
| 2026-12-10 | [C175](../../../experiments/2026-12-10_c175-query-region-g0-v2/README.md) | C175 G0：query→同图区域选择与 score–CE 耦合门禁 | — | [动力学/Flow](dynamics-flow-action.md) |
| 2026-12-10 | `2026-12-10_c174-query-region-g0` | c174 query region g0 | — | — |
| 2026-12-10 | [C170](../../../experiments/2026-12-10_c170-source-protocol/README.md) | C170：区域干预排名混杂与全候选 source-mean 复验 | *裁决：不将 source-mean 转为默认，不扫描池化方式/权重，也不据此提出新的 region/pooling/contrastive 损失。skip32 context 的 paired CI 虽刚不跨 0，但： | [Decoder 源消费](decoder-source.md)、[数据/评测](data-eval-protocol.md) |
| 2026-12-10 | [C166](../../../experiments/2026-12-10_c166-native-student-region-info/README.md) | C166：native SigLIP 区域特征与学生区域 Z 的信息通路分诊 | — | — |
| 2026-12-10 | [C159](../../../experiments/2026-12-10_c159-grounding-nuisance/README.md) | C159：Z 接地充分性、无关细节反事实与源使用分诊 | — | [Decoder 源消费](decoder-source.md)、[数据/评测](data-eval-protocol.md) |
| 2026-12-10 | [C157](../../../experiments/2026-12-10_c157-phrase-masked-box-oracle/README.md) | C157：phrase-only-mask 的 phrase–box oracle | — | — |
| 2026-12-10 | [C156](../../../experiments/2026-12-10_c156-phrase-crop-oracle/README.md) | C156：phrase 原图 crop 正对照 | 裁决：GT crop 相对同尺寸随机 crop / 错框 crop 没有跨窗口一致的特异 CE 或排名收益；不实现 region 选择/对齐训练，不扫参、不延长。 | — |
| 2026-12-10 | [C154](../../../experiments/2026-12-10_c154-phrase-box-oracle/README.md) | C154：phrase–box source intervention oracle | — | [Decoder 源消费](decoder-source.md) |
| 2026-12-08 | [C92](../../../experiments/2026-12-08_c92-region-target-jepa/README.md) | C92：occurrence/chain 区域目标 JEPA 百步验收 | — | [损失目标](loss-objective.md) |
| 2026-12-08 | [C90](../../../experiments/2026-12-08_c90-cross-seed-stability/README.md) | C90：同 query 跨 seed 稳定性——绝对排名可相关，phrase 身份增益不稳定 | 结论：“哪些 query 的绝对排名较高”有跨 seed 相关性，但“真实 phrase 相对 donor 的额外增益”在 seed42/43 间几乎不相关。 合并正效应不是单张图像造成，但不能据此宣称学到了稳定、可迁移的 phrase→region 身份对应。 | [读出/探针](readout-probe.md)、[训练/优化](training-optimizer.md) |
| 2026-12-08 | [C88](../../../experiments/2026-12-08_c88-seed43-region/README.md) | C88：独立 seed43 复现 C66-LIF 的小池 AB region 信号——主层通过，全 phrase 未一致通过 | 结论：预注册 AB 主层在 seed43 单 run 达到有限复现门槛：合并 top1/MRR CI 均高于0，3/3 窗口方向一致。 但全 phrase target-exact 的合并 CI 跨0，宽 people×首词层也跨0；因此只能称“AB 子总体、小候选池的独立 seed 有限复现”，不能称所有 phrase 或完整 groun… | — |
| 2026-12-08 | [C86](../../../experiments/2026-12-08_c86-c85-balanced-region-rep/README.md) | C86 第二变体、第三窗口与 target/other 联合平衡：小候选池中出现有限复现 | — | — |
| 2026-12-08 | [C84](../../../experiments/2026-12-08_c84-balanced-region/README.md) | C84 平衡跨图区域—短语评价与第二窗口：学生出现有限 exact 排序信号，尚非稳定身份对应 | 结论：主同层 phrase 置换对照下，学生 exact 合并 top1/MRR 差值为 +6.90 pp / +0.0406，图像簇95% CI 均为正；但分窗口 CI 均跨0，跨图 donor 粗层不稳，连续首词位置与 other-span 混杂仍在。只能称有限、候选池依赖的排序信号，不能宣称稳定定位、完全的 phrase 身份选择性或训练收益。 | [读出/探针](readout-probe.md) |
| 2026-12-08 | [C82](../../../experiments/2026-12-08_c82-cross-image-region/README.md) | C82 跨图区域—短语链级检索：学生无身份优势，native 仅有有限弱信号 | 裁决：不实现区域—短语训练目标。 学生 ridge 没有超过 phrase 置换或几何/随机基线；native 教师显示有限的身份优势，但绝对 top1 仅约 8.8%，不能称为可用定位器、跨模态对应或学生可学习性的证明。 | [读出/探针](readout-probe.md) |
| 2026-12-08 | [C65](../../../experiments/2026-12-08_c65-region-matched-pairs/README.md) | C65 A/B 协变量匹配：类型、长度、句首位置与框面积只能部分解释文本弱效应 | 裁决：不实现新训练目标，不启动独立 seed 训练，不扩大 B，不继续扫描匹配卡钳/权重。 类型、词数和面积的共同支撑匹配会降低部分文本效应并使若干区间跨 0，但句首位置及“另一短语”的结构不对称无法在保留足够样本的同时消除。因此不能宣称文本弱正效应已被四个协变量完全解释，也不能把宽松匹配后的正值当作 phrase 身份选择性。 | — |
| 2026-12-08 | [C62](../../../experiments/2026-12-08_c62-multibox-subgroups/README.md) | C62 多框富集、1/2/4 框与 phrase 分层：仍无正向选择性，CE 指标对图像干预不敏感 | 裁决：不启动独立 seed 长训练，不转默认，不扫框数/权重，不实现 mask 一致性损失。 扩大样本后 phrase×box 交互稳定为负，且随框数增加而减弱；文本弱正效应主要集中于句首 people/2 词短语，存在位置与类型混淆。CE 在三种 query 协议下对图像干预均无有效响应，不能作为本轮选择性证据。 | — |
| 2026-12-08 | [C61](../../../experiments/2026-12-08_c61-cross-mask/README.md) | C61 高秩 checkpoint 的 phrase×box 双交叉与文本 span 遮挡：未发现稳定选择性 | 裁决：未复现稳定的 phrase 选择性，不进入“框内/文本 span mask 一致性”训练。 35 个不同图像对的 phrase×box 余弦交互均值≈+0.00097，bootstrap 95% CI 跨 0，正向样本约 51%；图像和文本主效应也未在 A/B、rank 和两个窗口间形成一致模式。 | [训练/优化](training-optimizer.md) |
| 2026-12-08 | [C60](../../../experiments/2026-12-08_c60-region-repro-reader/README.md) | C60 C49 复现、region 第二窗口与 reader/query 梯度诊断 | 结论： | [Decoder 源消费](decoder-source.md)、[训练/优化](training-optimizer.md) |
| 2026-12-08 | [C60](../../../experiments/2026-12-08_c60-region-mask/README.md) | C60 框内随机 mask 干预：局部排名变化不具备 phrase 选择性 | 裁决：不提出“框内 mask→原 phrase”的端到端训练目标，不进入数学/Lean 实现门禁。 目标框遮挡确实改变区域表示和同图排名，但正确 phrase 与同图错误 phrase 的变化几乎相同，未显示文本对应的选择性视觉内容使用。 | — |
| 2026-12-08 | [C59](../../../experiments/2026-12-08_c59-region-phrase/README.md) | C59 区域—短语细粒度对齐第一阶段：数据可行，学生线性对应未通过 | 裁决：暂不实现区域—短语辅助损失，不进入多正例端到端训练，不扩大 B。 数据和映射可用，但当前学生 Z 的 held-out 排名与随机多正例期望、框几何先验及同图 phrase 置换同档，未证明利用了正确文本身份。native 教师有较弱正信号，但不足以推出学生可学习或可泛化。 | [语义对齐](alignment-coordinate.md)、[数据/评测](data-eval-protocol.md) |
| 2026-12-06 | [2026-12-06_teacher-grounding-health](../../../experiments/2026-12-06_teacher-grounding-health/README.md) | SigLIP-2 稠密教师体检：token→region 分布近均匀，遮挡不支持定位伪标签 | — | [损失目标](loss-objective.md)、[数据/评测](data-eval-protocol.md) |
