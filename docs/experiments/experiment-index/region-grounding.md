# 区域—短语 Grounding 与区域源选择性

> **关注问题**：区域/短语级对应与定位：phrase→region/box/crop 候选、跨图区域-短语检索、区域 mask/crop/oracle 干预、区域源必要性与区域擦除归因、recolor/区域查询门禁与 grounding 体检。
> **相关方向**：[数据、评测与实验协议审计](data-eval-protocol.md)、[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[读出、线性探针与检索/语义测量](readout-probe.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **16** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-31 | [A832](../../../experiments/2026-12-31_a832-icml25-alignment-emergence-audit/README.md) | [A] ICML'25 对齐涌现论文启发的 E008 s6500 冻结特征跨模态对齐结构只读审计（detail957/gpt/c1–c4；CKA+Procrustes+CCA + 共享上下文 vs target 分解 + 逐 record 对齐–能力相关） | **A 完成**：verdict `alignment_decomposition_supported`（detail957 CKA mean_vs_full .3666 > null .0532，proc .3530 > null .0091；ΔCKA ctx−tgt +.1177、ΔProc +.1318；GPT/c1/c2/c3/c4 同向复现；GPT grounded_binding_not_positive；R3 ρ c1 −.051/c2 +.025/c3 −.204/c4 −.200/gpt −.167；不训练/不改默认） | [语义对齐][]、[读出/探针][]、[数据/评测][] |
| 2026-12-31 | [E099](../../../experiments/2026-12-31_e099-d015-lever1-gra-grounded-region-attn-supervision-s100/README.md) | [E] D015 GRA 100 步配对 screen（λ_reg 0 vs 0.1；GPT-P 区域注意力监督；E008 s6500→s6600） | **E FAIL/停止**：`screen_fail_content_or_guards`（G0/G1 PASS：region_mass +0.079；G2 `sd_masked_z_donor_resid` −0.0077、G3 donor lower −0.124 FAIL；D011 `content_mechanism_not_supported`）；不扫参/不重试/不默认化 | [损失目标][]、[数据/评测][] |
| 2026-12-31 | [D015](../../../experiments/2026-12-31_d015-lever1-gra-grounded-region-attn-supervision-protocol/README.md) | [D] lever-1 GRA（Grounded Region Attention Supervision）数学推导 §2.2.343 + Lean GRA-1..7 + 独立训练预注册协议（不改默认/未实现/未开 E） | 完成：Lean `GroundedRegionAttention.lean` build 通过（仅标准公理）；`prereg_v2` 校验通过（`z_path` / 主端点 `sd_masked_z_donor_resid` / 守卫 `sd_ce_own`+`sd_ce_delta_donor_full` / λ_reg 0 vs 0.1）；下一步需用户批准后实现 opt-in + CPU 测试 + 独立 E | [数据/评测][]、[损失目标][] |
| 2026-12-31 | [A830](../../../experiments/2026-12-31_a830-lever1-grounded-phrase-region-readiness-audit/README.md) | [A] lever-1 GPT-P grounded 短语 token 区域可读性/前置门只读审计（D011 v2 端点 + held-out 条件可预测性 ΔR²(region) 含错图同区域对照） | **A 完成**：verdict `grounded_region_predictable`（ΔR²(region)=+0.00123 5/5 split 正、错图同区域 +0.00238；R1 主端点 +0.00042 跨 0 null；效应小；不训练/不改默认） | [数据/评测][]、[读出/探针][] |
| 2026-12-31 | [D013](../../../experiments/2026-12-31_d013-lever1-grounded-phrase-task-protocol/README.md) | [D] lever-1 grounded phrase-token（GPT-P）任务构造协议 + 原语（Flickr30k Entities 短语框→patch 子集/目标 token 绑定；不训练/不改默认） | 完成：离线自测 OK、单测 3/3 OK、SigLIP tokenizer 8 条 smoke 通过；下一步 A 类只读门（R1 D011 v2 端点 + R2 ΔR²(region)） | [数据/评测][]、[读出/探针][] |
| 2026-12-19 | [C738](../../../experiments/2026-12-19_c738-z-transform-determinism-recheck/README.md) | [E] C738 相对区域头 + text 条件 + 条件隔离 both 确定性来源复核 | 裁决：`determinism_reproduced_pass`；`full` 两次完整 300 步指标/末步 loss 差 `0.0`，固定 seed42 region member `.9203`、中心等变 `2.48e-7`；定位数据增强/初始化 RNG 来源 | [动力学/Flow][] |
| 2026-12-19 | [C736](../../../experiments/2026-12-19_c736-z-transform-relative-both-multiseed/README.md) | [E] C736 相对区域头 + text 条件 + 条件隔离 both seed43/44 复现 | 裁决：`relative_both_multiseed_pass`；两 seed region member `.851`/`.883`、中心等变 `3.09e-7`/`4.51e-7`；seed42 重复不稳定边界保留 | [动力学/Flow][] |
| 2026-12-19 | [C734](../../../experiments/2026-12-19_c734-z-transform-relative-both-integration/README.md) | [E] C734 相对区域头 + text 条件 + 条件隔离 both 集成 | 裁决：最终 `relative_both_pass`（PSCO/Flow 端点 `.822×`/`.892×`、region member `.9171`、中心等变 `2.66e-7`），但重复运行在 Flow cond 门槛两侧波动（不稳定） | [动力学/Flow][] |
| 2026-12-19 | [C732](../../../experiments/2026-12-19_c732-z-transform-relative-region-head/README.md) | [E] C732 相对区域头 PSCO pilot（abs vs rel） | 裁决：`relative_psco_pass`；rel 端点 `.784×`、cond Δ `.01189`、var `.798×`、region member `.9204`、中心等变 `0.0` | [动力学/Flow][] |
| 2026-12-19 | [C729](../../../experiments/2026-12-19_c729-z-transform-text-cond-isolation-multiseed/README.md) | [E] C729 text 条件 + 条件隔离 seed43/44 多 seed 复现 | 裁决：`text_both_sep_multiseed_pass`；seen region member `.855`/`.894`，两 seed 端点/条件/var 过门；heldout 仅报告 | [动力学/Flow][] |
| 2026-12-19 | [C727](../../../experiments/2026-12-19_c727-z-transform-text-cond-isolation/README.md) | [E] C727 text 条件 + 条件编码隔离 both 集成 | 裁决：`text_both_sep_pass`；seen region member `.905`、两分支端点/条件/var 过门；heldout 仅报告 | [动力学/Flow][] |
| 2026-12-19 | [C725](../../../experiments/2026-12-19_c725-z-transform-cond-isolation-multiseed/README.md) | [E] C725 条件编码隔离 seed43/44 多 seed 复现 | 裁决：`both_sep_multiseed_pass`；两 seed 端点/条件/var 均过门，region member `.893`/`.883` | [动力学/Flow][] |
| 2026-12-19 | [C723](../../../experiments/2026-12-19_c723-z-transform-cond-isolation/README.md) | [E] C723 条件编码隔离：both 臂 PSCO/Flow 独立条件编码器 | 裁决：`both_sep_pass`；PSCO/Flow 端点均过门、cond-swap 正向、var 健康、region member `.891` | [动力学/Flow][] |
| 2026-12-19 | [C721](../../../experiments/2026-12-19_c721-z-transform-heldout-command/README.md) | [E] C721 文本条件 PSCO/Flow：seen 6 指令 + heldout warmer/cooler 区域/条件诊断 | 裁决：`text_seen_pass`；seen 两臂 G0–G3 PASS、region member `.911`/`.912`；heldout cond-swap Δ 为负，零样本条件迁移不成立 | [动力学/Flow][] |
| 2026-12-16 | [2026-12-16_g4-correspondence-specificity-v110](../../../experiments/2026-12-16_g4-correspondence-specificity-v110/README.md) | [P] G4/v110：对应门的拒绝侧特异性——在真值 region–phrase 已知负例上复核 | — | [多模态接入][] |
| 2026-12-16 | [2026-12-16_g2-region-phrase-pair-v100](../../../experiments/2026-12-16_g2-region-phrase-pair-v100/README.md) | [P] G2/v100：真值区域–短语配对上仍然没有实例对应（真实特征，只读） | — | [语义对齐][] |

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
