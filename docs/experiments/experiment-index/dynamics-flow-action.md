# 动力学、Flow/Score、动作与轨迹

> **关注问题**：动力学与生成轨迹：Flow/score/DSM、flow-stage、动作条件、IDM/FDM/O2LaF、逆动力学、轨迹预算/rollout/闭环、PSCO 算子、自反馈修正与生成轨迹。
> **相关方向**：[训练、优化器、调度与恢复](training-optimizer.md)、[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[数据、评测与实验协议审计](data-eval-protocol.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **19** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [2026-12-16_transition-idm-fdm-pilot](../../../experiments/2026-12-16_transition-idm-fdm-pilot/README.md) | O2LaF 式转移 IDM–FDM pilot：预注册与 CPU 预检 | 状态：已完成 0.3B/p0h、PushT、B=1/g=4、q/no_q 各 100 步；G1/G2/G3 均未通过，按预注册停止该短训配方，不延长、不扫参。 | — |
| 2026-12-16 | [C581](../../../experiments/2026-12-16_c581-flow-stage-precheck-c579/README.md) | C581 S1/S2 轨迹预算 · 现有 Flow 阶段 200 步最短预检 | — | [训练/优化](training-optimizer.md) |
| 2026-12-16 | `2026-12-16_c580-flow-stage-precheck-c579` | c580 flow stage precheck c579 | — | — |
| 2026-12-16 | [C579](../../../experiments/2026-12-16_c579-trajectory-source-gate-v7/README.md) | C579 S1/S2 轨迹预算 · V7 来源门禁与条件一致性 | — | [Decoder 源消费](decoder-source.md)、[训练/优化](training-optimizer.md) |
| 2026-12-16 | `2026-12-16_c578-trajectory-source-gate-v7` | c578 trajectory source gate v7 | — | [Decoder 源消费](decoder-source.md) |
| 2026-12-16 | [C575](../../../experiments/2026-12-16_c575-trajectory-budget-geometry/README.md) | C575 轨迹预算与“黎曼优势”证伪：深度收敛，但 CE/几何选择无确认收益 | 裁决：在这个 Flow 训练来源未证实的 velocity 基线上，数值截断随步数下降，但没有可确认的 CE 改善；常数 head 度量没有显示选择优势；候选池相对 reader 的 good 覆盖率为 0。不能据此裁决训练后的 S1/S2 或“黎曼优势”。第二轮先执行 V7 来源/条件门禁与 V8 reader 锚定，再在非零覆盖率候选池上比较验证器… | [反塌缩/几何](anticollapse-geometry.md)、[训练/优化](training-optimizer.md) |
| 2026-12-16 | `2026-12-16_c574-trajectory-budget-geometry` | c574 trajectory budget geometry | — | [反塌缩/几何](anticollapse-geometry.md)、[训练/优化](training-optimizer.md) |
| 2026-12-16 | [C556](../../../experiments/2026-12-16_c556-dz-inverse-dynamics-ab/README.md) | C556 Δz 逆动力学 A/B：完成，机制门未通过（仅限本短训配方） | 当前状态：三臂各 100 optimizer steps 已完成；validation 主判据与 q 反事实均未通过。test 与训练对复评同向。不延长、不扫权重/尺度/核方法。 | — |
| 2026-12-16 | `2026-12-16_c555-dz-inverse-dynamics-ab` | c555 dz inverse dynamics ab | — | — |
| 2026-12-15 | [2026-12-15_dz-interface-feasibility](../../../experiments/2026-12-15_dz-interface-feasibility/README.md) | Δz 作为语义/动作接口的可行性：PushT 冻结表征只读探针 | 结论：Δz 不是通用 JEPA/视觉编码器天然具备的语义接口。 官方 INTACT 的 H/projector/shared-core 特征均显示显著 Δ 增量；p0h 与冻结 SigLIP 视觉塔没有显著增量。该差异与动作/逆动力学训练塑造一致，但本实验不能作因果归因。 | [读出/探针](readout-probe.md) |
| 2026-12-13 | [C312](../../../experiments/2026-12-13_c312-frsd-gate0pp/README.md) | C312 FRSD Gate 0″：条件流候选有展布，但没有可放大的源倾斜 | *裁决：Gate 0″ 未通过。候选展布和臂内选择都很大（spread 2.1–2.3 nats、选择增益 1.2 nats），说明失败不是零展布；但配对 best-gap 在 w1 跨 0、在 w2 显著为负（置换源的 best 更低 0.118 nats），即条件流在候选层面没有正的源倾斜，w2 甚至反向。null gap 与 best g… | — |
| 2026-12-10 | [C175](../../../experiments/2026-12-10_c175-query-region-g0-v2/README.md) | C175 G0：query→同图区域选择与 score–CE 耦合门禁 | — | [区域 Grounding](region-grounding.md) |
| 2026-12-10 | [C165](../../../experiments/2026-12-10_c165-image-flow-validation/README.md) | C165：图像 flow 速度学习与随机采样验证 | 结论：停止在 FID/属性生成/完整联合训练之前；当前100步冻结主干 adapter 未显示有用的条件生成能力。默认 image_flow_weight=0 不变，不延长、不扫参、不转默认。 | — |
| 2026-12-10 | [C161](../../../experiments/2026-12-10_c161-image-flow/README.md) | C161：局部接地路径实验设计 + 图像随机 flow 首实现与 B=1 验证 | — | — |
| 2026-12-10 | [C151](../../../experiments/2026-12-10_c151-score-valid-mask/README.md) | C151：score/DSM 的 target-valid 协议（默认关闭） | 状态：实现、CPU/A800 预检、百步训练与固定探针评估完成；不转默认、不扫参、不延长。 | [数据/评测](data-eval-protocol.md) |
| 2026-12-09 | `2026-12-09_c107-optimizer-update-trajectory` | c107 optimizer update trajectory | — | [训练/优化](training-optimizer.md) |
| 2026-12-08 | [C50](../../../experiments/2026-12-08_c50-loss-attribution/README.md) | C50 损失归因与 PAC 目标门控审计：只修报表和文本锚定特例，不改变默认训练轨迹 | 裁决：保留修正。不据此声称配对、反塌缩、收敛或单卡性能改善。 默认 anchor_modality=image 的历史 total/梯度不因本次映射修复改变；CF 的重复门控只影响 detached 归因表，不影响 total/梯度。 | [损失目标](loss-objective.md)、[Gauge/故障](gauge-fault-isolation.md)、[数据/评测](data-eval-protocol.md) |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g3-no-psivar/README.md) | G2/G3：PR 梯度检查与关闭 psi 方差项消融——仍未恢复序列内有效秩 | 结论：PR 梯度存在但较弱；关闭与 C7-N 反向的 psi_var/h_var 后，方向集中仍未改善。停止继续叠加 C7-N/psi 消融，转向直接谱形/弱方向目标。 | [反塌缩/几何](anticollapse-geometry.md)、[损失目标](loss-objective.md)、[训练/优化](training-optimizer.md) |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g1-gradient/README.md) | G1 逐损失梯度归因：C7-N 并非无梯度，主要反向目标是 psi 方差项 | — | [反塌缩/几何](anticollapse-geometry.md)、[损失目标](loss-objective.md)、[训练/优化](training-optimizer.md) |
