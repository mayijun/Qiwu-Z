# 区域—短语 Grounding 与区域源选择性

> **关注问题**：区域/短语级对应与定位：phrase→region/box/crop 候选、跨图区域-短语检索、区域 mask/crop/oracle 干预、区域源必要性与区域擦除归因、recolor/区域查询门禁与 grounding 体检。
> **相关方向**：[数据、评测与实验协议审计](data-eval-protocol.md)、[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[读出、线性探针与检索/语义测量](readout-probe.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **54** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-19 | [C744](../../../experiments/2026-12-19_c744-z-transform-amplitude-simplified/README.md) | C744 C740 简化指令集对照（5 训练指令：identity + 4 亮度幅度） | 裁决：`base_gates_fail`（G5/G6/G7 PASS；G6 方向共享 `.931`/`.835` 修复；PSCO G1/G2 PASS；Flow G1 端点 `.9817×` 与 G2 cond Δ `.00091` FAIL；region member `.9276`、中心等变 `2.39e-7`） | [动力学/Flow][] |
| 2026-12-19 | [C740](../../../experiments/2026-12-19_c740-z-transform-amplitude-calibration/README.md) | C740 相对区域头幅度校准与方向学习（8 指令含幅度对） | 裁决：`base_gates_fail`（幅度序 G5 PASS、方向语义 G7 PASS；Flow 条件使用 G2 FAIL、同向方向共享 G6 FAIL；alpha 校准比 `4.58`/`2.41` vs 目标 `2.70`/`2.26`） | [动力学/Flow][] |
| 2026-12-19 | [C738](../../../experiments/2026-12-19_c738-z-transform-determinism-recheck/README.md) | C738 相对区域头 + text 条件 + 条件隔离 both 确定性来源复核 | 裁决：`determinism_reproduced_pass`；`full` 两次完整 300 步指标/末步 loss 差 `0.0`，固定 seed42 region member `.9203`、中心等变 `2.48e-7`；定位数据增强/初始化 RNG 来源 | [动力学/Flow][] |
| 2026-12-19 | [C736](../../../experiments/2026-12-19_c736-z-transform-relative-both-multiseed/README.md) | C736 相对区域头 + text 条件 + 条件隔离 both seed43/44 复现 | 裁决：`relative_both_multiseed_pass`；两 seed region member `.851`/`.883`、中心等变 `3.09e-7`/`4.51e-7`；seed42 重复不稳定边界保留 | [动力学/Flow][] |
| 2026-12-19 | [C734](../../../experiments/2026-12-19_c734-z-transform-relative-both-integration/README.md) | C734 相对区域头 + text 条件 + 条件隔离 both 集成 | 裁决：最终 `relative_both_pass`（PSCO/Flow 端点 `.822×`/`.892×`、region member `.9171`、中心等变 `2.66e-7`），但重复运行在 Flow cond 门槛两侧波动（不稳定） | [动力学/Flow][] |
| 2026-12-19 | [C732](../../../experiments/2026-12-19_c732-z-transform-relative-region-head/README.md) | C732 相对区域头 PSCO pilot（abs vs rel） | 裁决：`relative_psco_pass`；rel 端点 `.784×`、cond Δ `.01189`、var `.798×`、region member `.9204`、中心等变 `0.0` | [动力学/Flow][] |
| 2026-12-19 | [C729](../../../experiments/2026-12-19_c729-z-transform-text-cond-isolation-multiseed/README.md) | C729 text 条件 + 条件隔离 seed43/44 多 seed 复现 | 裁决：`text_both_sep_multiseed_pass`；seen region member `.855`/`.894`，两 seed 端点/条件/var 过门；heldout 仅报告 | [动力学/Flow][] |
| 2026-12-19 | [C727](../../../experiments/2026-12-19_c727-z-transform-text-cond-isolation/README.md) | C727 text 条件 + 条件编码隔离 both 集成 | 裁决：`text_both_sep_pass`；seen region member `.905`、两分支端点/条件/var 过门；heldout 仅报告 | [动力学/Flow][] |
| 2026-12-19 | [C725](../../../experiments/2026-12-19_c725-z-transform-cond-isolation-multiseed/README.md) | C725 条件编码隔离 seed43/44 多 seed 复现 | 裁决：`both_sep_multiseed_pass`；两 seed 端点/条件/var 均过门，region member `.893`/`.883` | [动力学/Flow][] |
| 2026-12-19 | [C723](../../../experiments/2026-12-19_c723-z-transform-cond-isolation/README.md) | C723 条件编码隔离：both 臂 PSCO/Flow 独立条件编码器 | 裁决：`both_sep_pass`；PSCO/Flow 端点均过门、cond-swap 正向、var 健康、region member `.891` | [动力学/Flow][] |
| 2026-12-19 | [C721](../../../experiments/2026-12-19_c721-z-transform-heldout-command/README.md) | C721 文本条件 PSCO/Flow：seen 6 指令 + heldout warmer/cooler 区域/条件诊断 | 裁决：`text_seen_pass`；seen 两臂 G0–G3 PASS、region member `.911`/`.912`；heldout cond-swap Δ 为负，零样本条件迁移不成立 | [动力学/Flow][] |
| 2026-12-19 | [C709](../../../experiments/2026-12-19_c709-z-transform-v2/README.md) | C709 P1/P2 条件 PSCO/Flow v2 原型（区域 member/width/interval + 条件交换） | 裁决：`partial_pass:psco,flow`；区域指标健康但 both 臂 Flow 端点 G1 FAIL；不转默认 | [动力学/Flow][] |
| 2026-12-16 | [2026-12-16_g4-correspondence-specificity-v110](../../../experiments/2026-12-16_g4-correspondence-specificity-v110/README.md) | G4/v110：对应门的拒绝侧特异性——在真值 region–phrase 已知负例上复核 | — | [多模态接入][] |
| 2026-12-16 | [2026-12-16_g2-region-phrase-pair-v100](../../../experiments/2026-12-16_g2-region-phrase-pair-v100/README.md) | G2/v100：真值区域–短语配对上仍然没有实例对应（真实特征，只读） | — | [语义对齐][] |
| 2026-12-16 | [C184](../../../experiments/2026-12-16_c184-phrase-region-candidates/README.md) | §2.2.184 G0：指称安全的 phrase→region 候选辨识性（只读，预注册） | 状态：标注侧预注册完成 | — |
| 2026-12-15 | [2026-12-15_sam-region-p0](../../../experiments/2026-12-15_sam-region-p0/README.md) | SAM 数据侧 region 掩码 P0（只读几何对照） | 状态：探索性只读，未训练、未改默认配置、未产生新能力 | [反塌缩/几何][]、[数据/评测][] |
| 2026-12-15 | [C521](../../../experiments/2026-12-15_c521-region-erasure-gate/README.md) | C521：区域擦除式归因判据的只读闸门 | 状态：GATE_INVALID_READOUT（两条读数都测不了这个判据；见 §4） | [Decoder 源消费][] |
| 2026-12-15 | `2026-12-15_c520-region-erasure-gate` | — | — | [Decoder 源消费][] |
| 2026-12-15 | [C498](../../../experiments/2026-12-15_c498-region-text-leakage-audit/README.md) | C498：C446/C452 答案词复制审计——直接泄漏仅 6/68，不能解释区域阴性 | 结论：可直接复制的目标答案 token 只出现在 6/68 个角色（6 对、5 张图），不是普遍现象 | [数据/评测][] |
| 2026-12-15 | `2026-12-15_c497-region-text-leakage-audit` | — | — | [数据/评测][] |
| 2026-12-15 | `2026-12-15_c496-recolor-matched-query-gate` | — | — | — |
| 2026-12-15 | `2026-12-15_c495-recolor-matched-query-gate` | — | — | — |
| 2026-12-15 | [C452](../../../experiments/2026-12-15_c452-contrast-only-region-source/README.md) | C452：全词汇 mask 后的区域源必要复核——仍无正确区域优势 | 状态：只读完成 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-15 | `2026-12-15_c451-contrast-only-region-source` | — | — | [Decoder 源消费][]、[损失目标][] |
| 2026-12-15 | [C450](../../../experiments/2026-12-15_c450-region-text-prior-audit/README.md) | C450：C192 区域候选的纯文本充分性审计（待可用离线 LM） | 状态：仅预留与方法设计 | [Decoder 输出][]、[数据/评测][] |
| 2026-12-15 | `2026-12-15_c449-region-text-prior-audit` | — | — | [数据/评测][] |
| 2026-12-15 | [C446](../../../experiments/2026-12-15_c446-region-source-necessity/README.md) | C446：C192 区域源必要预检——教师 crop 可解，学生未显示稳定区域特异性 | 状态：只读完成 | [Decoder 源消费][] |
| 2026-12-15 | `2026-12-15_c445-region-source-necessity` | — | — | [Decoder 源消费][] |
| 2026-12-14 | [2026-12-14_cone-text-frame-100](../../../experiments/2026-12-14_cone-text-frame-100/README.md) | 语义锥（文本帧）100 步：把「文本对应 Z 的一个区域」写成 hinge | 状态：2026-12-15 02:25 专用中心修复版 cone_fixedmean_s100… | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-13 | [C257](../../../experiments/2026-12-13_c257-vg-relation-grounding/README.md) | C257 VG 关系 grounding：Phase 0 数据映射通过，冻结关系可读性失败，不进入训练 | 裁决：停止 A（关系验证损失/QA 训练） | [读出/探针][]、[数据/评测][] |
| 2026-12-13 | [C253](../../../experiments/2026-12-13_c253-region-phrase-margin/README.md) | C253 区域–短语同图 margin：100 步只有 ~0.001 的 margin 位移，无… | 裁决：不转默认、不延长、不扫权重/margin/K/步数 | [语义对齐][]、[损失目标][]、[读出/探针][] |
| 2026-12-10 | [C187](../../../experiments/2026-12-10_c187-query-region-g0c/README.md) | C187 G0c：query×region 2×2 交互与上下文增益审计 | — | [数据/评测][] |
| 2026-12-10 | [C185](../../../experiments/2026-12-10_c185-region-utility-g0b/README.md) | C185 G0b：区域 CE 效用的噪声、query 条件性与 train-only 可学习性 | — | — |
| 2026-12-10 | [C175](../../../experiments/2026-12-10_c175-query-region-g0-v2/README.md) | C175 G0：query→同图区域选择与 score–CE 耦合门禁 | — | [动力学/Flow][] |
| 2026-12-10 | `2026-12-10_c174-query-region-g0` | — | — | — |
| 2026-12-10 | [C170](../../../experiments/2026-12-10_c170-source-protocol/README.md) | C170：区域干预排名混杂与全候选 source-mean 复验 | 裁决：不将 source-mean 转为默认，不扫描池化方式/权重，也不据此提出新的… | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-10 | [C166](../../../experiments/2026-12-10_c166-native-student-region-info/README.md) | C166：native SigLIP 区域特征与学生区域 Z 的信息通路分诊 | — | — |
| 2026-12-10 | [C159](../../../experiments/2026-12-10_c159-grounding-nuisance/README.md) | C159：Z 接地充分性、无关细节反事实与源使用分诊 | — | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-10 | [C157](../../../experiments/2026-12-10_c157-phrase-masked-box-oracle/README.md) | C157：phrase-only-mask 的 phrase–box oracle | — | — |
| 2026-12-10 | [C156](../../../experiments/2026-12-10_c156-phrase-crop-oracle/README.md) | C156：phrase 原图 crop 正对照 | 裁决：GT crop 相对同尺寸随机 crop / 错框 crop 没有跨窗口一致的特异 CE… | — |
| 2026-12-10 | [C154](../../../experiments/2026-12-10_c154-phrase-box-oracle/README.md) | C154：phrase–box source intervention oracle | — | [Decoder 源消费][] |
| 2026-12-08 | [C92](../../../experiments/2026-12-08_c92-region-target-jepa/README.md) | C92：occurrence/chain 区域目标 JEPA 百步验收 | — | [损失目标][] |
| 2026-12-08 | [C90](../../../experiments/2026-12-08_c90-cross-seed-stability/README.md) | C90：同 query 跨 seed 稳定性——绝对排名可相关，phrase 身份增益不稳定 | 结论：“哪些 query 的绝对排名较高”有跨 seed 相关性，但“真实 phrase 相对… | [读出/探针][]、[训练/优化][] |
| 2026-12-08 | [C88](../../../experiments/2026-12-08_c88-seed43-region/README.md) | C88：独立 seed43 复现 C66-LIF 的小池 AB region 信号——主层通过，全… | 结论：预注册 AB 主层在 seed43 单 run 达到有限复现门槛：合并 top1/MRR… | — |
| 2026-12-08 | [C86](../../../experiments/2026-12-08_c86-c85-balanced-region-rep/README.md) | C86 第二变体、第三窗口与 target/other 联合平衡：小候选池中出现有限复现 | — | — |
| 2026-12-08 | [C84](../../../experiments/2026-12-08_c84-balanced-region/README.md) | C84 平衡跨图区域—短语评价与第二窗口：学生出现有限 exact 排序信号，尚非稳定身份对应 | 结论：主同层 phrase 置换对照下，学生 exact 合并 top1/MRR 差值为… | [读出/探针][] |
| 2026-12-08 | [C82](../../../experiments/2026-12-08_c82-cross-image-region/README.md) | C82 跨图区域—短语链级检索：学生无身份优势，native 仅有有限弱信号 | 裁决：不实现区域—短语训练目标 | [读出/探针][] |
| 2026-12-08 | [C65](../../../experiments/2026-12-08_c65-region-matched-pairs/README.md) | C65 A/B 协变量匹配：类型、长度、句首位置与框面积只能部分解释文本弱效应 | 裁决：不实现新训练目标，不启动独立 seed 训练，不扩大 B，不继续扫描匹配卡钳/权重 | — |
| 2026-12-08 | [C62](../../../experiments/2026-12-08_c62-multibox-subgroups/README.md) | C62 多框富集、1/2/4 框与 phrase 分层：仍无正向选择性，CE 指标对图像干预不敏感 | 裁决：不启动独立 seed 长训练，不转默认，不扫框数/权重，不实现 mask 一致性损失 | — |
| 2026-12-08 | [C61](../../../experiments/2026-12-08_c61-cross-mask/README.md) | C61 高秩 checkpoint 的 phrase×box 双交叉与文本 span 遮挡：未发现稳定选择性 | 裁决：未复现稳定的 phrase 选择性，不进入“框内/文本 span mask 一致性”训练 | [训练/优化][] |
| 2026-12-08 | [C60](../../../experiments/2026-12-08_c60-region-repro-reader/README.md) | C60 C49 复现、region 第二窗口与 reader/query 梯度诊断 | 结论： | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-08 | [C60](../../../experiments/2026-12-08_c60-region-mask/README.md) | C60 框内随机 mask 干预：局部排名变化不具备 phrase 选择性 | 裁决：不提出“框内 mask→原 phrase”的端到端训练目标，不进入数学/Lean 实现门禁 | — |
| 2026-12-08 | [C59](../../../experiments/2026-12-08_c59-region-phrase/README.md) | C59 区域—短语细粒度对齐第一阶段：数据可行，学生线性对应未通过 | 裁决：暂不实现区域—短语辅助损失，不进入多正例端到端训练，不扩大 B | [语义对齐][]、[数据/评测][] |
| 2026-12-06 | [2026-12-06_teacher-grounding-health](../../../experiments/2026-12-06_teacher-grounding-health/README.md) | SigLIP-2 稠密教师体检：token→region 分布近均匀，遮挡不支持定位伪标签 | — | [损失目标][]、[数据/评测][] |

[语义对齐]: alignment-coordinate.md
[Decoder 源消费]: decoder-source.md
[反塌缩/几何]: anticollapse-geometry.md
[损失目标]: loss-objective.md
[读出/探针]: readout-probe.md
[多模态接入]: multimodal-access-routing.md
[动力学/Flow]: dynamics-flow-action.md
[Decoder 输出]: decoder-output-head.md
[数据/评测]: data-eval-protocol.md
[训练/优化]: training-optimizer.md
