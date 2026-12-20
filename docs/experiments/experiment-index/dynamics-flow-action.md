# 动力学、Flow/Score、动作与轨迹

> **关注问题**：动力学与生成轨迹：Flow/score/DSM、flow-stage、动作条件、IDM/FDM/O2LaF、逆动力学、轨迹预算/rollout/闭环、PSCO 算子、自反馈修正与生成轨迹。
> **相关方向**：[训练、优化器、调度与恢复](training-optimizer.md)、[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[数据、评测与实验协议审计](data-eval-protocol.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **31** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-19 | [C744](../../../experiments/2026-12-19_c744-z-transform-amplitude-simplified/README.md) | C744 C740 简化指令集对照（5 训练指令：identity + 4 亮度幅度） | 裁决：`base_gates_fail`（G5/G6/G7 全 PASS：方向共享修复 `.931`/`.835`、alpha 比 `4.36`/`2.59`；PSCO G1/G2 PASS；Flow G1 端点 `.9817×` 与 G2 cond Δ `.00091` FAIL） | [区域 Grounding][] |
| 2026-12-19 | [C740](../../../experiments/2026-12-19_c740-z-transform-amplitude-calibration/README.md) | C740 相对区域头幅度校准与方向学习（8 指令含幅度对） | 裁决：`base_gates_fail`（幅度序 G5 PASS：alpha 比 `4.58`/`2.41`；方向语义 G7 PASS；Flow 条件使用 G2 FAIL：cond Δ `.00133` < `.00811`；同向方向共享 G6 FAIL：brighten `.754 < .80`） | [区域 Grounding][] |
| 2026-12-19 | [C738](../../../experiments/2026-12-19_c738-z-transform-determinism-recheck/README.md) | C738 相对区域头 + text 条件 + 条件隔离 both 确定性来源复核 | 裁决：`determinism_reproduced_pass`（`full` 两次完整运行逐位一致；固定 seed42 PSCO `.824×`、Flow `.886×`、Flow cond Δ `.01285`；定位数据增强全局 random 与模块初始化 RNG 两个来源） | [区域 Grounding][] |
| 2026-12-19 | [C736](../../../experiments/2026-12-19_c736-z-transform-relative-both-multiseed/README.md) | C736 相对区域头 + text 条件 + 条件隔离 both seed43/44 复现 | 裁决：`relative_both_multiseed_pass`（两 seed G0–G4 全 PASS；Flow cond Δ `.02142`/`.02286`；seed42 重复不稳定边界保留） | [区域 Grounding][] |
| 2026-12-19 | [C734](../../../experiments/2026-12-19_c734-z-transform-relative-both-integration/README.md) | C734 相对区域头 + text 条件 + 条件隔离 both 集成 | 裁决：最终 `relative_both_pass`，但第一次重复运行 `relative_both_fail`（Flow cond Δ `.00716` vs `.01380`），单 seed 不稳定 | [区域 Grounding][] |
| 2026-12-19 | [C732](../../../experiments/2026-12-19_c732-z-transform-relative-region-head/README.md) | C732 相对区域头 PSCO pilot（abs vs rel） | 裁决：`relative_psco_pass`（rel G0–G4 全 PASS；中心等变误差 `1.78e-7` vs abs `.298`） | [区域 Grounding][] |
| 2026-12-19 | [C729](../../../experiments/2026-12-19_c729-z-transform-text-cond-isolation-multiseed/README.md) | C729 text 条件 + 条件隔离 seed43/44 多 seed 复现 | 裁决：`text_both_sep_multiseed_pass`（两 seed seen G0–G3 全 PASS；heldout 零样本仍失败） | [区域 Grounding][] |
| 2026-12-19 | [C727](../../../experiments/2026-12-19_c727-z-transform-text-cond-isolation/README.md) | C727 text 条件 + 条件编码隔离 both 集成 | 裁决：`text_both_sep_pass`（seen 两分支 G0–G3 PASS；PSCO `.829×`、Flow `.886×`；heldout cond Δ<0） | [区域 Grounding][] |
| 2026-12-19 | [C725](../../../experiments/2026-12-19_c725-z-transform-cond-isolation-multiseed/README.md) | C725 条件编码隔离 seed43/44 多 seed 复现 | 裁决：`both_sep_multiseed_pass`（两 seed G0–G3 全 PASS；PSCO `.846×`/`.862×`、Flow `.888×`/`.912×`） | [区域 Grounding][] |
| 2026-12-19 | [C723](../../../experiments/2026-12-19_c723-z-transform-cond-isolation/README.md) | C723 条件编码隔离：both 臂 PSCO/Flow 独立条件编码器 | 裁决：`both_sep_pass`（PSCO `.827×`、Flow `.892×`、Flow cond-swap Δ `.00824` 达单 flow 臂 92%；G0–G3 全 PASS） | [区域 Grounding][] |
| 2026-12-19 | [C721](../../../experiments/2026-12-19_c721-z-transform-heldout-command/README.md) | C721 文本条件 PSCO/Flow：seen 6 指令过门 + heldout warmer/cooler 零样本诊断 | 裁决：`text_seen_pass`（两臂 seen G0–G3 PASS；heldout 端点 MSE 比值 `.853×`/`.911×` 但 cond-swap Δ 为负，零样本条件迁移不成立） | [区域 Grounding][] |
| 2026-12-19 | [C709](../../../experiments/2026-12-19_c709-z-transform-v2/README.md) | C709 P1/P2 条件 PSCO/Flow v2 原型（冻结 encoder + 合成光度变换指令） | 裁决：`partial_pass:psco,flow`（PSCO v2 / Flow v2 单臂 G0–G3 PASS；both 臂 PSCO 端点过门、Flow 端点 `.980×` 未过 G1）；不扫参、不转默认 | [区域 Grounding][] |
| 2026-12-16 | [2026-12-16_transition-idm-fdm-pilot](../../../experiments/2026-12-16_transition-idm-fdm-pilot/README.md) | O2LaF 式转移 IDM–FDM pilot：预注册与 CPU 预检 | 状态：已完成 0.3B/p0h、PushT、B=1/g=4、q/no_q 各 100 步 | — |
| 2026-12-16 | [C581](../../../experiments/2026-12-16_c581-flow-stage-precheck-c579/README.md) | C581 S1/S2 轨迹预算 · 现有 Flow 阶段 200 步最短预检 | — | [训练/优化][] |
| 2026-12-16 | `2026-12-16_c580-flow-stage-precheck-c579` | — | — | — |
| 2026-12-16 | [C579](../../../experiments/2026-12-16_c579-trajectory-source-gate-v7/README.md) | C579 S1/S2 轨迹预算 · V7 来源门禁与条件一致性 | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-16 | `2026-12-16_c578-trajectory-source-gate-v7` | — | — | [Decoder 源消费][] |
| 2026-12-16 | [C575](../../../experiments/2026-12-16_c575-trajectory-budget-geometry/README.md) | C575 轨迹预算与“黎曼优势”证伪：深度收敛，但 CE/几何选择无确认收益 | 裁决：在这个 Flow 训练来源未证实的 velocity 基线上，数值截断随步数下降… | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-16 | `2026-12-16_c574-trajectory-budget-geometry` | — | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-16 | [C556](../../../experiments/2026-12-16_c556-dz-inverse-dynamics-ab/README.md) | C556 Δz 逆动力学 A/B：完成，机制门未通过（仅限本短训配方） | 当前状态：三臂各 100 optimizer steps 已完成 | — |
| 2026-12-16 | `2026-12-16_c555-dz-inverse-dynamics-ab` | — | — | — |
| 2026-12-15 | [2026-12-15_dz-interface-feasibility](../../../experiments/2026-12-15_dz-interface-feasibility/README.md) | Δz 作为语义/动作接口的可行性：PushT 冻结表征只读探针 | 结论：Δz 不是通用 JEPA/视觉编码器天然具备的语义接口 | [读出/探针][] |
| 2026-12-13 | [C312](../../../experiments/2026-12-13_c312-frsd-gate0pp/README.md) | C312 FRSD Gate 0″：条件流候选有展布，但没有可放大的源倾斜 | 裁决：Gate 0″ 未通过 | — |
| 2026-12-10 | [C175](../../../experiments/2026-12-10_c175-query-region-g0-v2/README.md) | C175 G0：query→同图区域选择与 score–CE 耦合门禁 | — | [区域 Grounding][] |
| 2026-12-10 | [C165](../../../experiments/2026-12-10_c165-image-flow-validation/README.md) | C165：图像 flow 速度学习与随机采样验证 | 结论：停止在 FID/属性生成/完整联合训练之前 | — |
| 2026-12-10 | [C161](../../../experiments/2026-12-10_c161-image-flow/README.md) | C161：局部接地路径实验设计 + 图像随机 flow 首实现与 B=1 验证 | — | — |
| 2026-12-10 | [C151](../../../experiments/2026-12-10_c151-score-valid-mask/README.md) | C151：score/DSM 的 target-valid 协议（默认关闭） | 状态：实现、CPU/A800 预检、百步训练与固定探针评估完成 | [数据/评测][] |
| 2026-12-09 | `2026-12-09_c107-optimizer-update-trajectory` | — | — | [训练/优化][] |
| 2026-12-08 | [C50](../../../experiments/2026-12-08_c50-loss-attribution/README.md) | C50 损失归因与 PAC 目标门控审计：只修报表和文本锚定特例，不改变默认训练轨迹 | 裁决：保留修正 | [损失目标][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g3-no-psivar/README.md) | G2/G3：PR 梯度检查与关闭 psi 方差项消融——仍未恢复序列内有效秩 | 结论：PR 梯度存在但较弱 | [反塌缩/几何][]、[损失目标][]、[训练/优化][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g1-gradient/README.md) | G1 逐损失梯度归因：C7-N 并非无梯度，主要反向目标是 psi 方差项 | — | [反塌缩/几何][]、[损失目标][]、[训练/优化][] |

[Decoder 源消费]: decoder-source.md
[反塌缩/几何]: anticollapse-geometry.md
[损失目标]: loss-objective.md
[读出/探针]: readout-probe.md
[Gauge/故障]: gauge-fault-isolation.md
[数据/评测]: data-eval-protocol.md
[训练/优化]: training-optimizer.md
[区域 Grounding]: region-grounding.md
