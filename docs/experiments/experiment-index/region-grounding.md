# 区域—短语 Grounding 与区域源选择性

> **关注问题**：区域/短语级对应与定位：phrase→region/box/crop 候选、跨图区域-短语检索、区域 mask/crop/oracle 干预、区域源必要性与区域擦除归因、recolor/区域查询门禁与 grounding 体检。
> **相关方向**：[数据、评测与实验协议审计](data-eval-protocol.md)、[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[读出、线性探针与检索/语义测量](readout-probe.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **12** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-19 | [C738](../../../experiments/2026-12-19_c738-z-transform-determinism-recheck/README.md) | C738 相对区域头 + text 条件 + 条件隔离 both 确定性来源复核 | 裁决：`determinism_reproduced_pass`；`full` 两次完整 300 步指标/末步 loss 差 `0.0`，固定 seed42 region member `.9203`、中心等变 `2.48e-7`；定位数据增强/初始化 RNG 来源 | [动力学/Flow][] |
| 2026-12-19 | [C736](../../../experiments/2026-12-19_c736-z-transform-relative-both-multiseed/README.md) | C736 相对区域头 + text 条件 + 条件隔离 both seed43/44 复现 | 裁决：`relative_both_multiseed_pass`；两 seed region member `.851`/`.883`、中心等变 `3.09e-7`/`4.51e-7`；seed42 重复不稳定边界保留 | [动力学/Flow][] |
| 2026-12-19 | [C734](../../../experiments/2026-12-19_c734-z-transform-relative-both-integration/README.md) | C734 相对区域头 + text 条件 + 条件隔离 both 集成 | 裁决：最终 `relative_both_pass`（PSCO/Flow 端点 `.822×`/`.892×`、region member `.9171`、中心等变 `2.66e-7`），但重复运行在 Flow cond 门槛两侧波动（不稳定） | [动力学/Flow][] |
| 2026-12-19 | [C732](../../../experiments/2026-12-19_c732-z-transform-relative-region-head/README.md) | C732 相对区域头 PSCO pilot（abs vs rel） | 裁决：`relative_psco_pass`；rel 端点 `.784×`、cond Δ `.01189`、var `.798×`、region member `.9204`、中心等变 `0.0` | [动力学/Flow][] |
| 2026-12-19 | [C729](../../../experiments/2026-12-19_c729-z-transform-text-cond-isolation-multiseed/README.md) | C729 text 条件 + 条件隔离 seed43/44 多 seed 复现 | 裁决：`text_both_sep_multiseed_pass`；seen region member `.855`/`.894`，两 seed 端点/条件/var 过门；heldout 仅报告 | [动力学/Flow][] |
| 2026-12-19 | [C727](../../../experiments/2026-12-19_c727-z-transform-text-cond-isolation/README.md) | C727 text 条件 + 条件编码隔离 both 集成 | 裁决：`text_both_sep_pass`；seen region member `.905`、两分支端点/条件/var 过门；heldout 仅报告 | [动力学/Flow][] |
| 2026-12-19 | [C725](../../../experiments/2026-12-19_c725-z-transform-cond-isolation-multiseed/README.md) | C725 条件编码隔离 seed43/44 多 seed 复现 | 裁决：`both_sep_multiseed_pass`；两 seed 端点/条件/var 均过门，region member `.893`/`.883` | [动力学/Flow][] |
| 2026-12-19 | [C723](../../../experiments/2026-12-19_c723-z-transform-cond-isolation/README.md) | C723 条件编码隔离：both 臂 PSCO/Flow 独立条件编码器 | 裁决：`both_sep_pass`；PSCO/Flow 端点均过门、cond-swap 正向、var 健康、region member `.891` | [动力学/Flow][] |
| 2026-12-19 | [C721](../../../experiments/2026-12-19_c721-z-transform-heldout-command/README.md) | C721 文本条件 PSCO/Flow：seen 6 指令 + heldout warmer/cooler 区域/条件诊断 | 裁决：`text_seen_pass`；seen 两臂 G0–G3 PASS、region member `.911`/`.912`；heldout cond-swap Δ 为负，零样本条件迁移不成立 | [动力学/Flow][] |
| 2026-12-16 | [2026-12-16_g4-correspondence-specificity-v110](../../../experiments/2026-12-16_g4-correspondence-specificity-v110/README.md) | G4/v110：对应门的拒绝侧特异性——在真值 region–phrase 已知负例上复核 | — | [多模态接入][] |
| 2026-12-16 | [2026-12-16_g2-region-phrase-pair-v100](../../../experiments/2026-12-16_g2-region-phrase-pair-v100/README.md) | G2/v100：真值区域–短语配对上仍然没有实例对应（真实特征，只读） | — | [语义对齐][] |
| 2026-12-16 | [C184](../../../experiments/2026-12-16_c184-phrase-region-candidates/README.md) | §2.2.184 G0：指称安全的 phrase→region 候选辨识性（只读，预注册） | 状态：标注侧预注册完成 | — |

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
