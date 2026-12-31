# 动力学、Flow/Score、动作与轨迹

> **关注问题**：动力学与生成轨迹：Flow/score/DSM、flow-stage、动作条件、IDM/FDM/O2LaF、逆动力学、轨迹预算/rollout/闭环、PSCO 算子、自反馈修正与生成轨迹。
> **相关方向**：[训练、优化器、调度与恢复](training-optimizer.md)、[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[数据、评测与实验协议审计](data-eval-protocol.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **14** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-30 | [E066](../../../experiments/2026-12-30_e066-ou-head-convergence-diag/README.md) | [D] E066 冻结 z* 特征上 OU 头收敛性 2-fold 诊断 | 充分训练后 P_ou/P_resid 均显著差于静态 posdim（gain −.372/−.132、−.056/−.036，CI<0）且过拟合；E064 非欠训练，停止 OU/低秩扩展、默认关闭 | [损失目标][]、[反塌缩/几何][]、[Decoder 输出][] |
| 2026-12-30 | [E065](../../../experiments/2026-12-30_e065-ou-baseline-diag/README.md) | [D] E065 E064 OU 头 NLL vs 参数无关方差基线只读诊断 | 模型显著差于 scalar/pos/dim/posdim（−.024~−.028 NLL，CI<0）；E064 增益仅尺度/静态校准；停止对角 OU/低秩协方差扩展 | [损失目标][]、[反塌缩/几何][]、[Decoder 输出][] |
| 2026-12-29 | [E064](../../../experiments/2026-12-29_e064-spt-ou-fiber-e058-s200/README.md) | [E] E064 SPT 闭式 OU 平稳对角高斯纤维头 screen | `screen_pass_spt_ou_fiber_optin`（不默认化）：G0/G1/G2/G3 全过；闭式采样、预测 NLL loss .030→−.755、chi2 1.029/1.039；`nll_gain_unit` .783/.781 但 oracle 能量诊断 −.063/−.060（增益主要是方差校准） | [损失目标][]、[反塌缩/几何][]、[Decoder 输出][] |
| 2026-12-29 | [E061](../../../experiments/2026-12-29_e061-spt-fiber-decoder-e058-s200/README.md) | [E] E061 SPT fiber decoder rectified flow screen | `screen_fail_decoder_effect`：G0/G1/G3 过、G2 FAIL；CFM −4.1%/−6.1%，decoder improvement d497 −14.9/−161.1、d957 −14.6/−163.8（CI<0，cos≈0）；G3 非劣过 | [损失目标][]、[反塌缩/几何][]、[Decoder 输出][] |
| 2026-12-19 | [C738](../../../experiments/2026-12-19_c738-z-transform-determinism-recheck/README.md) | [E] C738 相对区域头 + text 条件 + 条件隔离 both 确定性来源复核 | 裁决：`determinism_reproduced_pass`（`full` 两次完整运行逐位一致；固定 seed42 PSCO `.824×`、Flow `.886×`、Flow cond Δ `.01285`；定位数据增强全局 random 与模块初始化 RNG 两个来源） | [区域 Grounding][] |
| 2026-12-19 | [C736](../../../experiments/2026-12-19_c736-z-transform-relative-both-multiseed/README.md) | [E] C736 相对区域头 + text 条件 + 条件隔离 both seed43/44 复现 | 裁决：`relative_both_multiseed_pass`（两 seed G0–G4 全 PASS；Flow cond Δ `.02142`/`.02286`；seed42 重复不稳定边界保留） | [区域 Grounding][] |
| 2026-12-19 | [C732](../../../experiments/2026-12-19_c732-z-transform-relative-region-head/README.md) | [E] C732 相对区域头 PSCO pilot（abs vs rel） | 裁决：`relative_psco_pass`（rel G0–G4 全 PASS；中心等变误差 `1.78e-7` vs abs `.298`） | [区域 Grounding][] |
| 2026-12-19 | [C729](../../../experiments/2026-12-19_c729-z-transform-text-cond-isolation-multiseed/README.md) | [E] C729 text 条件 + 条件隔离 seed43/44 多 seed 复现 | 裁决：`text_both_sep_multiseed_pass`（两 seed seen G0–G3 全 PASS；heldout 零样本仍失败） | [区域 Grounding][] |
| 2026-12-19 | [C727](../../../experiments/2026-12-19_c727-z-transform-text-cond-isolation/README.md) | [E] C727 text 条件 + 条件编码隔离 both 集成 | 裁决：`text_both_sep_pass`（seen 两分支 G0–G3 PASS；PSCO `.829×`、Flow `.886×`；heldout cond Δ<0） | [区域 Grounding][] |
| 2026-12-19 | [C725](../../../experiments/2026-12-19_c725-z-transform-cond-isolation-multiseed/README.md) | [E] C725 条件编码隔离 seed43/44 多 seed 复现 | 裁决：`both_sep_multiseed_pass`（两 seed G0–G3 全 PASS；PSCO `.846×`/`.862×`、Flow `.888×`/`.912×`） | [区域 Grounding][] |
| 2026-12-19 | [C723](../../../experiments/2026-12-19_c723-z-transform-cond-isolation/README.md) | [E] C723 条件编码隔离：both 臂 PSCO/Flow 独立条件编码器 | 裁决：`both_sep_pass`（PSCO `.827×`、Flow `.892×`、Flow cond-swap Δ `.00824` 达单 flow 臂 92%；G0–G3 全 PASS） | [区域 Grounding][] |
| 2026-12-19 | [C721](../../../experiments/2026-12-19_c721-z-transform-heldout-command/README.md) | [E] C721 文本条件 PSCO/Flow：seen 6 指令过门 + heldout warmer/cooler 零样本诊断 | 裁决：`text_seen_pass`（两臂 seen G0–G3 PASS；heldout 端点 MSE 比值 `.853×`/`.911×` 但 cond-swap Δ 为负，零样本条件迁移不成立） | [区域 Grounding][] |
| 2026-12-19 | [C709](../../../experiments/2026-12-19_c709-z-transform-v2/README.md) | [E] C709 P1/P2 条件 PSCO/Flow v2 原型（冻结 encoder + 合成光度变换指令） | 裁决：`partial_pass:psco,flow`（PSCO v2 / Flow v2 单臂 G0–G3 PASS；both 臂 PSCO 端点过门、Flow 端点 `.980×` 未过 G1）；不扫参、不转默认 | [区域 Grounding][] |
| 2026-12-16 | [2026-12-16_transition-idm-fdm-pilot](../../../experiments/2026-12-16_transition-idm-fdm-pilot/README.md) | [E] O2LaF 式转移 IDM–FDM pilot：预注册与 CPU 预检 | 状态：已完成 0.3B/p0h、PushT、B=1/g=4、q/no_q 各 100 步 | — |

[Decoder 源消费]: decoder-source.md
[反塌缩/几何]: anticollapse-geometry.md
[损失目标]: loss-objective.md
[读出/探针]: readout-probe.md
[Gauge/故障]: gauge-fault-isolation.md
[数据/评测]: data-eval-protocol.md
[训练/优化]: training-optimizer.md
[区域 Grounding]: region-grounding.md
[Decoder 输出]: decoder-output-head.md
