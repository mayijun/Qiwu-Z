# 数据、评测与实验协议审计

> **关注问题**：数据与评测纪律：数据集/配对（Flickr/COCO/OCR）、eval 窗口/去重/泄漏审计、多 caption 假负例、teacher mask 协议、显著性/bootstrap/置换检验、仪器 tap 错配、manifest/读取容量与测量口径。
> **相关方向**：[读出、线性探针与检索/语义测量](readout-probe.md)、[训练、优化器、调度与恢复](training-optimizer.md)、[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[反塌缩、表示几何与谱健康](anticollapse-geometry.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **157** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-21 | [C821](../../../experiments/2026-12-21_c821-cgmce-m-token-scale-calibration/README.md) | C821 CG-MCE-M 独立 token 尺度校准（val1000 [768,1000) 与 C780 val512 零重叠） | `calibration_ready`：τ_T=0.5、α=0、w=0.02；232 图/1160 caption/4499 目标位置，路径+basename 重叠 0；本地 B=1/g=1 验证 pass | [损失目标][]、[归一化/尺度][] |
| 2026-12-22 | [C817](../../../experiments/2026-12-21_c817-context-conditional-fiber-probe/README.md) | C817 上下文条件 fiber 离线探针（Stage B 权威裁决全负；CG-MCE Stage B2 pending） | `context_conditional_fiber_all_negative`：G_C0/G_C1/G_C5/G_C6 PASS（C=.09446、L/L0=.4098、read R²≈.29、G-C6 保守覆盖 2864/2880=.99444）；CG-RC 败 G_C3（η_q=.247>.20）/G_C4（KRR/ridge/RFF 符号冲突），CG-FCL-C 另败 G_C2（残差移除 KL .221>.05）；Holm p_holm≈.001 显著但不替代硬门；R13 冻结保守分母 2880 | [损失目标][]、[读出/探针][] |
| 2026-12-21 | [C813](../../../experiments/2026-12-21_c813-pg-fiber-joint-probe/README.md) | C813 图像簇 bootstrap、Holm 校正、泄漏比、10 折残差/秩与共同模注入稳健性审计 | `pg_fiber_all_candidates_negative`：1929 pairs×5 seeds、512 图×5 seeds；统计信号不等于完整门通过；停止同构造重跑 | [损失目标][]、[读出/探针][] |
| 2026-12-20 | [C769b](../../../experiments/2026-12-20_c769b-semantic-fail-decomposition/README.md) | C769b C769 semantic_fail 只读分解（fresh-stream text PR vs cap val top1） | `decomposition_confirmed`：G0/G1/G2 全 PASS；text PR 下降为 fresh-stream 共享（C769 `43.233/47.536` ≈ C767 `43.249/47.66`，C753 `46.697/51.87`）；val top1 下降 cap/step 特定（`.68066` vs `.7080/.7021`，eval `.6460≥.6401`）；教师对齐改善；不改变 C769 裁决/CG-C | [读出/探针][]、[语义对齐][] |
| 2026-12-20 | [C769](../../../experiments/2026-12-20_c769-train-cap-long-horizon-initpatch-freshstream/README.md) | C769 训练期硬 cap 1.95 + init patch + fresh stream 长程（CG-C 检验） | `semantic_fail`：G0/G1 centering/improvement/G6/G2/G3/G4/G5 全 PASS（`msg/h .365656/.361177`、own CE `5.1043/5.4711`、source ΔCE `.4622/.3697`）；仅 G1 NI vs C753 FAIL（val top1 `.68066<.6821`、`pr_txt 43.233<43.7`；eval 仅 `pr_txt 47.536<48.9`）；fresh-stream text PR 缺口仍在 | [读出/探针][]、[Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-20 | [C767](../../../experiments/2026-12-20_c767-resume-stream-offset-control/README.md) | C767 续训数据流偏移对照（C753 step1800→2100 无 cap + fresh stream skip 2400） | `stream_offset_removes_ce_drift`（G0/G4 PASS）：own CE `5.1164/5.4698` 低于 C753 `5.1697/5.5908`，C757 drift 移除；G5 无 cap FAIL；G1 NI 仅 text PR FAIL | [Decoder 源消费][]、[Decoder 输出][]、[读出/探针][] |
| 2026-12-20 | [C760](../../../experiments/2026-12-20_c760-ce-drift-attribution/README.md) | C760 C753→C757 natural96 CE drift 归因（只读模块替换+温度校准） | 预注册 `representation_side_drift`（G0 PASS）：decoder blocks 替换恢复 100/96%、温度校准仅恢复 20.2%；实质 decoder-block readout 漂移 | [Decoder 源消费][]、[Decoder 输出][]、[读出/探针][] |
| 2026-12-20 | [C762](../../../experiments/2026-12-20_c762-inference-cap-deploy-consistency/README.md) | C762 推断硬 cap 生产路径部署一致性+三 seed 安全 | `deploy_ready_inference_override`（G0/G1/G2 PASS）：C753 等价 `max_abs_diff=0.0`；C747–C749 三 seed 安全；仅显式 opt-in 推断 override | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-20 | [C759](../../../experiments/2026-12-20_c759-train-cap-long-horizon/README.md) | C759 长步训练 cap 1.95 机械失败 | `mechanical_fail`：resume 继承 C749 cfg cap=0，CLI cap 被忽略；实际无 cap 复现 C753（G5 `.459` FAIL）；非训练 cap 结果 | [损失目标][]、[Decoder 源消费][] |
| 2026-12-20 | [C768](../../../experiments/2026-12-20_c768-capability-gate-audit/README.md) | C768 第一阶段能力门重定与归档审计 | `capability_gate_not_yet_satisfied_for_defaultization`：CG-A native Z 检索 PASS、CG-B decoder 可消费性 PASS、独立流 overlap=0 PASS；CG-C 训练期长步 G5+G4+G1 未满足、CG-D COCO 缺、CG-E 多 seed 未满足 | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C766](../../../experiments/2026-12-20_c766-resume-stream-restart-audit/README.md) | C766 续训数据流重启只读审计 | `resume_stream_restart_confound_confirmed`：续训不恢复数据流游标；C753 stage1/stage2 与 C757 同 manifest/seed 重启，6000 micro-samples 唯一位置 2400（unique `.40`）；CE drift 混杂数据重复 | [Decoder 源消费][] |
| 2026-12-20 | [C758](../../../experiments/2026-12-20_c758-inference-cap-c753/README.md) | C758 C753 step1800 权重推断硬 cap 1.95 | `inference_cap_health_restored_semantic_preserved_pass`：全门 PASS；G5 `.374`、语义同 C753、G4 own CE `5.167/5.585`、source ΔCE `.460/.404` | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C757](../../../experiments/2026-12-20_c757-no-cap-continuation-control/README.md) | C757 C753→step2100 无 cap 续训对照 | `continuation_only_ce_drift`：G0/G1/G6/G2/G3 PASS；G4 natural own CE `5.275/5.765` 与 C755/C756 几乎一致 → CE 代价来自续训本身非 cap；G5 如预期 `.526` FAIL | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C756](../../../experiments/2026-12-20_c756-soft-msg-cap-s2100/README.md) | C756 C753→step2100 保序软饱和消息 cap（rho=1.95 soft） | `soft_cap_health_fail`：G5 恢复 `.304`、语义非劣（val `.6963`/eval `.6475`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.107/+.161`（与 C755 硬 cap 近似）；source ΔCE `.551/.489` | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C755](../../../experiments/2026-12-20_c755-relative-msg-cap-s2100/README.md) | C755 C753→step2100 相对消息 cap（rho=1.95 hard） | `relative_cap_health_fail`：G5 恢复 `.374`、语义非劣（val `.6973`/eval `.6470`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.104/+.156`；source ΔCE 升至 `.570/.510` | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C754](../../../experiments/2026-12-20_c754-g5-msg-scale-counterfactual/README.md) | C754 C753 ckpt 推断时 cross-attn 消息尺度反事实（只读） | `msg_scale_benign_at_040`：s=.87 `msg/h .4605→.4007`，own/natural CE 略降、`Δno-cross` +6.9%；s=0 natural CE +.12；66.4% >.40；不改 C753 裁决 | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-20 | [C753](../../../experiments/2026-12-20_c753-semantic-long-horizon-train28k/README.md) | C753 长步 horizon（train28k 不重叠） | `semantic_long_horizon_health_fail`：G0/G1/G6/G2–G4 PASS，G5 仅 `msg/h .461>.40` FAIL；val512 centered `.6387→.7021`、eval1024 `.5635→.6401`，对 g cos `.909/.958`/`.916/.961`，source ΔCE `.529/.467`；29k/val1k 重叠审计修正 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C713](../../../experiments/2026-12-19_c713-sap-defaultization-patch/README.md) | C713 SAP 三开关默认化与 patch-policy 兼容验证 | COMPLETED — `defaultization_ready`；CPU 19 passed；GPU 默认配置 300 步 G0–G5 PASS、loss late absΔ=.0197≤.05；1b/更大数据未验证 | [Decoder 源消费][]、[语义对齐][] |
| 2026-12-19 | [C711](../../../experiments/2026-12-19_c711-sap-heldout-fullgate-protocol/README.md) | C711 SAP step600 三 seed 独立 held-out 全门 | COMPLETED（只读）— `heldout_step600_fullgate_pass`；独立 val1k+val512 dhash；补齐 G2/G3；gap natural96 CE +.28–.40、source ΔCE -.005–-.012 | [Decoder 源消费][]、[语义对齐][]、[读出/探针][] |
| 2026-12-16 | [2026-12-16_qwen35-08b-content-audit](../../../experiments/2026-12-16_qwen35-08b-content-audit/README.md) | Qwen3.5-0.8B 内容几何与“重复记录”只读审计 | — | [反塌缩/几何][] |
| 2026-12-16 | [2026-12-16_g4-multi-candidate-v105](../../../experiments/2026-12-16_g4-multi-candidate-v105/README.md) | G4/v105：多候选接入的显著性折算（Šidák）与功效代价 | — | [多模态接入][] |
| 2026-12-16 | [2026-12-16_g4-correspondence-gate-v103](../../../experiments/2026-12-16_g4-correspondence-gate-v103/README.md) | G4/v103：语义新模态的对应型接入证据——置换零标定 + 协议实现 | — | [读出/探针][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-protocol-mismatch-v133](../../../experiments/2026-12-16_g3-protocol-mismatch-v133/README.md) | G3/v133：声明帧正确但预处理协议不同——闭集验证只识破一半 | — | [多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-both-retrieval-directions-v131](../../../experiments/2026-12-16_g3-both-retrieval-directions-v131/README.md) | G3/v131：路由收益是否方向对称——i2t 与 t2i 双口径 | — | [读出/探针][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g2-tap-frame-v101](../../../experiments/2026-12-16_g2-tap-frame-v101/README.md) | G2/v101：有对应、但没有帧——同一个估计器在四个读出位置上都说"没有正交帧"（真实特征，只读） | — | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-16 | [2026-12-16_e6-precore-preflight](../../../experiments/2026-12-16_e6-precore-preflight/README.md) | E6 pre-core 只读预检：旋转等变性与线性补偿可达性 | — | [Encoder/主干][]、[训练/优化][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v57](../../../experiments/2026-12-16_dynamics-gauge-toy-v57/README.md) | G4/v57：短漂移对分块监控不可见，门控以数据饥饿换安全（DEV §2.2.124.2 /… | — | [Gauge/故障][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v33](../../../experiments/2026-12-16_dynamics-gauge-toy-v33/README.md) | G4/v33：DKW 分位校准——相关故障下可用的认证口径（DEV §2.2.124.2） | — | [Gauge/故障][] |
| 2026-12-16 | [C577](../../../experiments/2026-12-16_c577-topic-hardneg-margin/README.md) | C577：同主题难负例的细粒度局部次序 | 状态：已完成（2026-12-16 20:20）：阴性，主机制与联合门禁失败，停止本 hinge… | [损失目标][] |
| 2026-12-16 | [C563](../../../experiments/2026-12-16_c563-cca-multitap-frame/README.md) | C563 多 tap CCA 共享帧：不做训练，把"对齐在 Z 里"做成闭式可部署 | 状态：已完成（2026-12-16 13:3x，离线） | [语义对齐][] |
| 2026-12-16 | [C562](../../../experiments/2026-12-16_c562-unmasked-pooled-tap-100/README.md) | C562 未掩码池化 tap（§2.2.172）：机制前提无效，clean-vs-clean 重复臂 | 状态：已完成并核验（EXIT=0、100 步；2026-12-16 13:28 生成确定性汇总） | [Encoder/主干][] |
| 2026-12-16 | [C562](../../../experiments/2026-12-16_c562-direct-count-source/README.md) | C562 计数任务上的源 token 直连 decoder：固定权重反事实与顺序/主干审计 | 裁决：G0 ✓ | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-16 | [C560](../../../experiments/2026-12-16_c560-pooled-tap-consistency-100/README.md) | C560 pooled tap 一致性（100 步双臂）：先修仪器，再判机制 | 状态：已预注册、脚本就绪、待跑（2026-12-16 11:3x） | [Encoder/主干][] |
| 2026-12-15 | [2026-12-15_zreadout-identity](../../../experiments/2026-12-15_zreadout-identity/README.md) | zid200：让判别项看见评测 Z（§2.2.137；G1 弱正向，G2 不完整，未确认机制） | — | [读出/探针][] |
| 2026-12-15 | [2026-12-15_zid-frame-audit](../../../experiments/2026-12-15_zid-frame-audit/README.md) | zid200 帧审计与力分解：identity 读出既没有定帧，也没有可辨识换帧；瓶颈是共模饱和 | 状态：完成 | [反塌缩/几何][]、[归一化/尺度][]、[读出/探针][]、[Gauge/故障][] |
| 2026-12-15 | [2026-12-15_three-view-frame-audit](../../../experiments/2026-12-15_three-view-frame-audit/README.md) | 三视图定帧审计：图像–caption 配对边的噪声与可支撑子空间 | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_sam-region-p0](../../../experiments/2026-12-15_sam-region-p0/README.md) | SAM 数据侧 region 掩码 P0（只读几何对照） | 状态：探索性只读，未训练、未改默认配置、未产生新能力 | [反塌缩/几何][]、[区域 Grounding][] |
| 2026-12-15 | [2026-12-15_rmm-geometry-audit](../../../experiments/2026-12-15_rmm-geometry-audit/README.md) | RMM / 数据支撑几何对 JEPA 的可迁移性审计 | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-15 | [2026-12-15_gauge-fixed-readout-audit](../../../experiments/2026-12-15_gauge-fixed-readout-audit/README.md) | 规范（gauge）修正后的臂重读：池化级词目标的 raw 增益是 gauge，不是内容 | 状态：完成 | [读出/探针][]、[Encoder/主干][]、[Gauge/故障][] |
| 2026-12-15 | [2026-12-15_e5-token-source-necessity](../../../experiments/2026-12-15_e5-token-source-necessity/README.md) | E5：token 级源必要性审计 → 条件式 token 监督 | 状态：预注册写定 | [Decoder 源消费][] |
| 2026-12-15 | [2026-12-15_e3-frozen-consumer](../../../experiments/2026-12-15_e3-frozen-consumer/README.md) | E3：冻结生成消费者（最小仪器） | 状态：E3 正式 512 行 + E3b 深度对照均完成：主臂 G0 通过、G1 失败 | [Decoder 源消费][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v32](../../../experiments/2026-12-15_dynamics-gauge-toy-v32/README.md) | G4/v32：把校准出的 f_max 接进 v30 闭环——相关故障下哪种口径还成立（DEV… | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v26](../../../experiments/2026-12-15_dynamics-gauge-toy-v26/README.md) | G3/v26：多头部分掩码泄漏与 3 层隔离地板（DEV §2.2.124） | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v25](../../../experiments/2026-12-15_dynamics-gauge-toy-v25/README.md) | G3/v25：深层 attention 的故障泄漏、门控放置与 sensitivity 估计器（DEV… | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v20](../../../experiments/2026-12-15_dynamics-gauge-toy-v20/README.md) | 动力学定帧 v20：树深、数据预算与噪声（DEV §2.2.141 / G2 扩展） | — | [Gauge/故障][]、[训练/优化][] |
| 2026-12-15 | [2026-12-15_common-mode-notch-audit](../../../experiments/2026-12-15_common-mode-notch-audit/README.md) | 共模分解与均值方向陷波：只读审计 | — | [反塌缩/几何][] |
| 2026-12-15 | [C536](../../../experiments/2026-12-15_c536-text-nomask-100/README.md) | C536 文本塔 valid-mask 协议把共享秩从 8 压到 2（只读审计），以及 p0h 下的… | 状态：审计完成 | — |
| 2026-12-15 | [C515](../../../experiments/2026-12-15_c515-synthetic-trainpy-preflight/README.md) | C515：生产 train.py 合成数据 2 步预检（CPU 不可行，待 GPU） | 状态：COMPLETED_PASS_GPU（2026-12-15 14:52，修正两处启动器缺陷后） | [训练/优化][] |
| 2026-12-15 | [C511](../../../experiments/2026-12-15_c511-synthetic-source-ce-preflight/README.md) | C511 / S27：合成 K 因子 query 前提核验与 Lean 下界（无训练） | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-15 | [C509](../../../experiments/2026-12-15_c509-synthetic-minimal-ce-preflight/README.md) | C509：合成最小 JEPA/recon/I→T CE 的两步接线预检 | 状态：修正版两步预检 PREFLIGHT_PASS（p0h CPU） | [损失目标][]、[训练/优化][] |
| 2026-12-15 | [C503](../../../experiments/2026-12-15_c503-ocr-lowercase-v1/README.md) | C503 OCR 小写化短训（C405 单变量 follow-up） | 状态：训练与双域探针已完成 | — |
| 2026-12-15 | [C498](../../../experiments/2026-12-15_c498-region-text-leakage-audit/README.md) | C498：C446/C452 答案词复制审计——直接泄漏仅 6/68，不能解释区域阴性 | 结论：可直接复制的目标答案 token 只出现在 6/68 个角色（6 对、5 张图），不是普遍现象 | [区域 Grounding][] |
| 2026-12-15 | [C494](../../../experiments/2026-12-15_c494-top1-direction-audit/README.md) | C494：C472 top1 响应方向的语义与跨图一致性审计 | 结论仅限于“没有观察到明显的关键词类别方向聚类” | — |
| 2026-12-15 | [C484](../../../experiments/2026-12-15_c484-ocr-dedup-v1/README.md) | C484 OCR 去重短训（C405 单变量 follow-up） | 状态：未开跑 | — |
| 2026-12-15 | [C482](../../../experiments/2026-12-15_c482-history-route-audit/README.md) | C482：历史实验路线复核台账 | 结论：值得做一次保存权重的官方 eval + source CE，不值得直接延长… | [多模态接入][] |
| 2026-12-15 | [C474](../../../experiments/2026-12-15_c474-color-counterfactual-source-gate/README.md) | C474：相同全 mask query 的红/蓝互补目标对——数据可识别性与 source-use 门 | 状态：128 对有效评分完成 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-15 | [C470](../../../experiments/2026-12-15_c470-hard-negative-reaudit/README.md) | C470：历史路线复核后的难候选审计——code 有信号，原生 Z 仍无直接对应 | — | [损失目标][] |
| 2026-12-15 | [C462](../../../experiments/2026-12-15_c462-ocr-teacher-feasibility/README.md) | C462 OCR 教师信号可行性闸门 | 状态：已完成 256 图教师闸门 | — |
| 2026-12-15 | [C458](../../../experiments/2026-12-15_c458-multipositive-geometry/README.md) | C458：同 scene 多 caption 的集合几何与假负例前提审计（只读，未训练） | 裁决：当前 p0h 直接 Z 的多 caption 训练提案否定停止 | [反塌缩/几何][] |
| 2026-12-15 | [C454](../../../experiments/2026-12-15_c454-flickr-only-control/README.md) | C454 Flickr-only control for C405 OCR pairing | 状态：已完成 2 步预检、100 步训练与 Flickr 双窗口探针 | — |
| 2026-12-15 | [C450](../../../experiments/2026-12-15_c450-region-text-prior-audit/README.md) | C450：C192 区域候选的纯文本充分性审计（待可用离线 LM） | 状态：仅预留与方法设计 | [Decoder 输出][]、[区域 Grounding][] |
| 2026-12-15 | [C438](../../../experiments/2026-12-15_c438-ridge-pool2048-400/README.md) | C438：2048 行 ridge 读出 400 步——检索随数据量改善，但健康与绝对精度仍未达标 | 状态：完成 | [读出/探针][]、[Encoder/主干][] |
| 2026-12-15 | [C429](../../../experiments/2026-12-15_c429-text-layer-readout-audit/README.md) | C429 文本/图像分层 ridge 审计：初版缓存混用，p0h 结论已更正 | 状态：初版 raw/layer_ridge.json 的 p0h 解释作废 | [读出/探针][]、[训练/优化][] |
| 2026-12-14 | [2026-12-14_safe-exit-nma1a800](../../../experiments/2026-12-14_safe-exit-nma1a800/README.md) | A800（nma1a800）安全退出归档 — 2026-12-14 | — | [训练/优化][] |
| 2026-12-14 | [C417](../../../experiments/2026-12-14_c417-train4096-teacher-readout/README.md) | C417 新信息源剂量：train4096 配对拟合 → 独立 eval/test512 | — | [读出/探针][] |
| 2026-12-14 | [C415](../../../experiments/2026-12-14_c415-multicaption-scene-readout/README.md) | C415 新信息源：多 caption 场景均值读出 | 状态：只读完成 | [读出/探针][] |
| 2026-12-14 | [C409](../../../experiments/2026-12-14_c409-teacher-cca-topk-audit/README.md) | C409 教师 CCA top-k 共享子空间审计：top1 是真实配对轴，但不足以支撑身份目标 | 状态：只读完成 | [语义对齐][]、[读出/探针][] |
| 2026-12-14 | [C407](../../../experiments/2026-12-14_c407-minimal-pair-block/README.md) | C407 目标侧最小编辑反事实：id/数据门修复与 δ 先验差分预检 | 状态：未训练、未改默认 | [损失目标][] |
| 2026-12-14 | [C405](../../../experiments/2026-12-14_c405-ocr-pair-v1/README.md) | C405 OCR 作为配对文本：第一版数据通路 pilot | 状态：第一版已完成：数据适配、真实 OCR 流、2 步预检、100 步 B=1/g=4… | — |
| 2026-12-14 | [C403](../../../experiments/2026-12-14_c403-reliability-cka-audit/README.md) | C403 重复观测 CKA 可靠性审计：单 caption 显著低估，去共模后绝对对齐仍弱 | 裁决：测量层面部分 reopen | [语义对齐][]、[反塌缩/几何][]、[Gauge/故障][] |
| 2026-12-14 | [C394](../../../experiments/2026-12-14_c394-memory-bank-relational/README.md) | C394 几何审计：reader 确实卡在有效秩/带宽；PR 尾部不稳健；二阶目标预注册 | — | [Decoder 源消费][]、[反塌缩/几何][]、[记忆/矩][] |
| 2026-12-14 | [C386](../../../experiments/2026-12-14_c386-word-width-300/README.md) | C386 逐词角宽度 300 步剂量审计：w=0.10 收窄确认，w=0.03 不确定 | 状态：完成 | [Encoder/主干][] |
| 2026-12-14 | [C384](../../../experiments/2026-12-14_c384-multicaption-set-oracle/README.md) | C384 同图多 caption 集合 oracle：不优于随机异图参考，未产生配对特异收益 | 状态：完成 | — |
| 2026-12-14 | [C376](../../../experiments/2026-12-14_c376-hard-anchor-unit-audit/README.md) | C376 审计：C370–C373 把硬锚 ε 用满了，“投影几乎没动/只用 0.6%”是单位误读 | — | — |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-westc-env-smoke/README.md) | C364 — westc4090 新实例环境验证 + 0.3b 短程冒烟 | — | [训练/优化][] |
| 2026-12-14 | [C340](../../../experiments/2026-12-14_c340-semantic-ceiling-audit/README.md) | C340 语义对齐到底缺什么：微平均＝先验加权，恒等坐标零迁移、无标签映射后 9× 机会 | — | [语义对齐][] |
| 2026-12-14 | [C335](../../../experiments/2026-12-14_c335-data-scaling-token-readout/README.md) | C335 数据放大：44 词 / 1936 条随机候选任务，检验 train-fit→test 转化 | 裁决：G0c/G1/G2/G3 全过（G2 用无偏 test） | [归一化/尺度][]、[读出/探针][] |
| 2026-12-14 | [C322](../../../experiments/2026-12-14_c322-instance-residual-audit/README.md) | C322 Instance 残差审计：去掉词类均值后 instance 检索不升——残差不是被共模掩盖的… | — | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-14 | [C314](../../../experiments/2026-12-14_c314-source-specific-info/README.md) | C314 源 Z 可分特异信息审计 | — | [Decoder 源消费][] |
| 2026-12-13 | [2026-12-13_text-source-audit](../../../experiments/2026-12-13_text-source-audit/README.md) | 文本源只读审计：caption 前缀/长度不是共享身份缺失的主因，C252 训练不获支持 | 裁决：caption 前缀/模板与长度都不是共享身份缺失的主因 | [语义对齐][]、[Decoder 源消费][]、[读出/探针][]、[多模态接入][] |
| 2026-12-13 | [2026-12-13_teacher-interface-audit](../../../experiments/2026-12-13_teacher-interface-audit/README.md) | 教师 bank 样本级接口审计：train-center 85/84 是当前唯一稳定对齐，content 仅… | 裁决：教师 bank key 是当前唯一稳定的样本级对齐接口：训练清单中心（v2）在 103… | [语义对齐][]、[记忆/矩][] |
| 2026-12-13 | [C314](../../../experiments/2026-12-13_c314-cloze-g05-ab/README.md) | C314 判别性 cloze 修正协议：G0.5 冻结 reader 可学性 | 裁决：按预注册，主门失败、诊断门成立 → reader/interface 瓶颈 | [Decoder 源消费][] |
| 2026-12-13 | [C311](../../../experiments/2026-12-13_c311-westb4090-env-smoke/README.md) | C311 — westb4090 新实例环境验证 + BF16 + 0.3b 短程冒烟 | — | [训练/优化][] |
| 2026-12-13 | [C289](../../../experiments/2026-12-13_c289-source-candidate-ranking/README.md) | C289 16 候选 source-CE 排序：图像源接近/低于置换机会，clean-text 正对照明显更好 | 裁决：没有观察到正确图像 source 的候选选择能力 | [Decoder 源消费][]、[反塌缩/几何][]、[损失目标][] |
| 2026-12-13 | [C288](../../../experiments/2026-12-13_c288-query-context-decomposition/README.md) | C280c 查询/可见角色分解与文本上下文置换 | — | — |
| 2026-12-13 | [C284](../../../experiments/2026-12-13_c284-residual-context-shuffle/README.md) | C284 文本上下文行内置换：顺序/搭配贡献一部分可约性，但不是全部 | 裁决：原句顺序/局部搭配解释了一部分文本残差下降，但不是全部 | — |
| 2026-12-13 | [C283](../../../experiments/2026-12-13_c283-sadl-common-gradient-p0h/README.md) | C283：p0h 共同方向梯度与 head 投影核空间只读审计 | — | [训练/优化][] |
| 2026-12-13 | [C275](../../../experiments/2026-12-13_c275-valid-pair-nuisance-null/README.md) | C275 valid 配对 ridge 的长度层内 null：长度不能解释信号，大记忆仍不足 | 裁决：长度层内配对零模型被显著超过 | [记忆/矩][]、[读出/探针][] |
| 2026-12-13 | [C258](../../../experiments/2026-12-13_c258-multipositive-semantic-retrieval/README.md) | C258 多正例语义检索：raw student 未超过置换 null，教师显著有效 | 裁决：“唯一配对 top1 太严格，掩盖了语义近邻”不能解释 raw Z 的失败 | [读出/探针][] |
| 2026-12-13 | [C257](../../../experiments/2026-12-13_c257-vg-relation-grounding/README.md) | C257 VG 关系 grounding：Phase 0 数据映射通过，冻结关系可读性失败，不进入训练 | 裁决：停止 A（关系验证损失/QA 训练） | [读出/探针][]、[区域 Grounding][] |
| 2026-12-13 | [C257](../../../experiments/2026-12-13_c257-train4096-ridge-fit-generalization/README.md) | C257 train4096 ridge 拟合/泛化与概念审计：可预测的是教师方差，不是配对实例坐标 | 裁决：不是“训练集完全拟合不了”，也不是严重过拟合 | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-13 | [C255](../../../experiments/2026-12-13_c255-multicaption-text-image-audit/README.md) | C255 多 caption 文本→图像审计：五句预测集成未过门禁，均值训练不迁移到单句 | 裁决：主对照 cap0 → 五句预测均值只有 9→10/103 | — |
| 2026-12-13 | [C248](../../../experiments/2026-12-13_c248-predictor-readout-audit/README.md) | C248 predictor/source 教师可读性审计：跨目标回归弱，但同目标 dual 与… | 裁决：必须区分两种“对齐” | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-13 | [C200](../../../experiments/2026-12-13_c200-p0-head-curve/README.md) | C200 P0 冻结 bank 头的数据/步数曲线（100 → 200） | 结论（收窄）：P0 bank 读出在 1600 次配对采样处达到 holdout… | [记忆/矩][]、[训练/优化][] |
| 2026-12-12 | [2026-12-12_validator-confusion](../../../experiments/2026-12-12_validator-confusion/README.md) | 验证器伪配对审计：高精度覆盖不足，双向一致性与多正例上界均低 | — | [归一化/尺度][] |
| 2026-12-12 | [2026-12-12_head-load-audit](../../../experiments/2026-12-12_head-load-audit/README.md) | 样本级投影头加载 bug 审计（2026-12-12） | — | — |
| 2026-12-12 | [C233](../../../experiments/2026-12-12_c233-dual-multicaption-agreement/README.md) | C233 五句均值目标下的双预测：语义自预测改善，共同配对仍弱 | 裁决：否定“C230 双预测只有 3–6% 主要是单句措辞噪声”的解释 | [语义对齐][]、[Gauge/故障][] |
| 2026-12-12 | [C231](../../../experiments/2026-12-12_c231-image-pred-multicaption-semantics/README.md) | C231 图像 ridge 的跨措辞语义：同图任一 caption 显著高于机械 null，但全库实例检索仍弱 | 裁决：支持“线性可提取的图像内容含有跨措辞语义成分”，否定“20–25% 首句 top1 完全只是… | [读出/探针][] |
| 2026-12-12 | [C228](../../../experiments/2026-12-12_c228-native-teacher-mask-audit/README.md) | C228 原生 SigLIP 文本 mask 审计：强教师揭示图像→文本可读性被低估 | 裁决：C224 使用的 teacher_text 是传入 pad-valid attention… | [读出/探针][] |
| 2026-12-12 | [C227](../../../experiments/2026-12-12_c227-source-query-pair-quality/README.md) | C227：source 样本特异性、query 占位与数据对应质量联合审计 | 裁决：没有发现大规模图文错配、train–eval 图像泄漏或 other donor 同图/同… | [Decoder 源消费][] |
| 2026-12-12 | [C220](../../../experiments/2026-12-12_c220-image-query-path-token-bottleneck/README.md) | C220：图像 query 实际通路与 token 瓶颈审计 | — | — |
| 2026-12-12 | [C215](../../../experiments/2026-12-12_c215-instance-subspace-d0/README.md) | C215 / D0：实例子空间与共模遮蔽审计——H1′ 未获支持 | 裁决：H1′“共模稳定遮蔽实例方向”未通过 | [反塌缩/几何][] |
| 2026-12-12 | [C211](../../../experiments/2026-12-12_c211-core-semantic-gain/README.md) | C211 shared core 语义增益只读审计：静态 core、final LN 与线性读出都不是主因 | 裁决：H2（后置 LayerNorm 压缩）与 C1（线性读出失效）被否定 | [读出/探针][]、[Encoder/主干][] |
| 2026-12-12 | [C207](../../../experiments/2026-12-12_c207-eval-group-leakage/README.md) | C207 固定评测重复、多 caption 与词义可解码性审计 | 裁决：主 512 holdout 未受同图跨切分重复污染 | [读出/探针][] |
| 2026-12-10 | [C192](../../../experiments/2026-12-10_c192-opposite-dataset/README.md) | C192：最小对立难负例数据集构建 | 裁决理由：data/opposite_region_v1/review/decisions_*.j… | — |
| 2026-12-10 | [C190](../../../experiments/2026-12-10_c190-c188-hard-negative-replication/README.md) | C190：独立 test 复现 correct−shuffle 与核验对立 hard negatives | — | [损失目标][] |
| 2026-12-10 | [C187](../../../experiments/2026-12-10_c187-query-region-g0c/README.md) | C187 G0c：query×region 2×2 交互与上下文增益审计 | — | [区域 Grounding][] |
| 2026-12-10 | [C182](../../../experiments/2026-12-10_c182-window-protocol-audit/README.md) | C182：C176–C180 窗口探针的生产口径核对 | — | [读出/探针][] |
| 2026-12-10 | [C172](../../../experiments/2026-12-10_c172-skip-between/README.md) | C172：跳过非诊断 Cb 计算的性能审计（实施后撤回） | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-10 | [C171](../../../experiments/2026-12-10_c171-uniform-source-oracle/README.md) | C171：统一 source 协议下的 native/学生/答案正对照 | — | [Decoder 源消费][] |
| 2026-12-10 | [C170](../../../experiments/2026-12-10_c170-source-protocol/README.md) | C170：区域干预排名混杂与全候选 source-mean 复验 | 裁决：不将 source-mean 转为默认，不扫描池化方式/权重，也不据此提出新的… | [Decoder 源消费][]、[区域 Grounding][] |
| 2026-12-10 | [C167](../../../experiments/2026-12-10_c167-mask-empty-audit/README.md) | C167：B=1 文本 mask 空目标审计与整 step 计数 | 结论：空 CE 微批不是罕见异常，尤其在短文本中约 11% | — |
| 2026-12-10 | [C159](../../../experiments/2026-12-10_c159-grounding-nuisance/README.md) | C159：Z 接地充分性、无关细节反事实与源使用分诊 | — | [Decoder 源消费][]、[区域 Grounding][] |
| 2026-12-10 | [C151](../../../experiments/2026-12-10_c151-score-valid-mask/README.md) | C151：score/DSM 的 target-valid 协议（默认关闭） | 状态：实现、CPU/A800 预检、百步训练与固定探针评估完成 | [动力学/Flow][] |
| 2026-12-10 | [C150](../../../experiments/2026-12-10_c150-copy-profile/README.md) | C150：消除 Hillis–Steele 扫描中的 clone + 原地切片拷贝 | — | — |
| 2026-12-10 | [C148](../../../experiments/2026-12-10_c148-w1-packing-audit/README.md) | C148：W1 变长 / 有效位置与 packing 边界审计 | — | — |
| 2026-12-10 | [C140](../../../experiments/2026-12-10_c140-spatial-permutation/README.md) | C140：正确图像的 patch 空间置换——CE/rank 只读反事实 | — | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-09 | [C95](../../../experiments/2026-12-09_c95-direction-grad16/README.md) | C95：16 个 B=1 微批的 I2T/T2I 梯度方向与分量审计 | — | [训练/优化][] |
| 2026-12-09 | [C136](../../../experiments/2026-12-09_c136-flickr-pairing-audit/README.md) | C136：普通 Flickr30k parquet 图文同源性全量元数据审计 | — | — |
| 2026-12-09 | [C135](../../../experiments/2026-12-09_c135-sequence-within-v/README.md) | C135：序列内 W/V 谱口径与 within-PR 梯度预检 | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-09 | [C133](../../../experiments/2026-12-09_c133-token-source/README.md) | C133：逐 token 跨模态源敏感性的位置分层与 fp32 精度审计 | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-09 | [C132](../../../experiments/2026-12-09_c132-pooled-confounds/README.md) | C132：pooled 序列均值的长度与低维共模混杂审计 | — | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-09 | [C122](../../../experiments/2026-12-09_c122-cross-step-adam/README.md) | C122：同谱系跨 step 的 Adam 方向持续性审计 | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-09 | [C121](../../../experiments/2026-12-09_c121-autocast-stat-audit/README.md) | C121：C119 之后的二阶/Gram 统计 autocast 审计与精度修复 | — | [记忆/矩][]、[损失目标][] |
| 2026-12-09 | [C120](../../../experiments/2026-12-09_c120-image-recon-norm-source-audit-v2/README.md) | C120：图像重建归约、固定 RGB 标准化与源交换梯度审计 | 裁决：工程实现和有限梯度等价已验证 | [Decoder 源消费][]、[归一化/尺度][]、[损失目标][]、[训练/优化][] |
| 2026-12-09 | [C118](../../../experiments/2026-12-09_c118-subspace-audit/README.md) | C118：固定随机子空间谱势的可估计性审计 | — | [反塌缩/几何][] |
| 2026-12-09 | [C118](../../../experiments/2026-12-09_c118-core-route-audit-window/README.md) | C118：shared-core I2T/T2I 窗口梯度路由审计 | 裁决：未达到干预标准，不实施 alternate/project，保持路由 off | [Encoder/主干][]、[多模态接入][]、[训练/优化][] |
| 2026-12-09 | [C116](../../../experiments/2026-12-09_c116-mbar-diagnostics/README.md) | C116：M̄ 最终窗口口径、EMA 滞后与 W/G/B 只读审计 | — | [记忆/矩][] |
| 2026-12-09 | [C113](../../../experiments/2026-12-09_c113-checkpoint-step-audit/README.md) | C113：同 run 不同 step checkpoint 审计与“负系数同向化”边界 | — | [训练/优化][] |
| 2026-12-09 | [C105](../../../experiments/2026-12-09_c105-random-caption/README.md) | C105：训练时随机选择同图 caption 的百步实验 | — | — |
| 2026-12-09 | [C104](../../../experiments/2026-12-09_c104-multicaption/README.md) | C104：Flickr30k 同图多 caption 检索审计 | — | [读出/探针][] |
| 2026-12-09 | [C102](../../../experiments/2026-12-09_c102-fixed-pair-fit/README.md) | C102：固定16对 CE 优化诊断（不是泛化实验） | — | — |
| 2026-12-09 | [C101](../../../experiments/2026-12-09_c101-data-pairing/README.md) | C101：训练图文配对与原生 SigLIP 读出审计 | — | [读出/探针][] |
| 2026-12-08 | [2026-12-08_p0-direction-conflict](../../../experiments/2026-12-08_p0-direction-conflict/README.md) | P0 跨模态方向梯度审计（LIF 复验 + mask 补充）：共享 core 无稳定方向冲突 | 裁决：两臂均为 AGD_NOT_PRIORITIZED | [Encoder/主干][]、[训练/优化][] |
| 2026-12-08 | [C94](../../../experiments/2026-12-08_c94-pooled-cross-moment/README.md) | C94：pooled 配对联合矩的置换零分布、长度残差与 half-split 泛化 | — | [反塌缩/几何][]、[记忆/矩][]、[Encoder/主干][] |
| 2026-12-08 | [C91](../../../experiments/2026-12-08_c91-spatial-source/README.md) | C91：图像 patch 空间置换——all 候选无一致 margin 效应，LIF own-context… | 结论：all-permuted 的8个 margin 配对 CI 全部跨0，未建立跨… | [Decoder 源消费][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-08 | [C85](../../../experiments/2026-12-08_c85-strict-b1-g1/README.md) | C85：真实 Flickr 数据 B=1/g=1 严格单样本更新——有限性通过，配对未改善 | 结论：100 步前向、反向、裁剪、优化器、EMA 与 checkpoint 保存/探针加载均有限完成 | — |
| 2026-12-08 | [C73](../../../experiments/2026-12-08_c73-spectral-gradient/README.md) | C73 谱势/escape/higher 梯度审计：文本 head 梯度可达，方向并非一致对抗重建 | 结论：不能声称谱势梯度为零，也不能声称三项反塌缩损失一致对抗重建 | [反塌缩/几何][]、[损失目标][]、[Decoder 输出][]、[训练/优化][] |
| 2026-12-08 | [C72](../../../experiments/2026-12-08_c72-direction-grad/README.md) | C72 B=1 双向跨模态梯度审计：共享 core 未见强抵消或 >10× 失衡 | 裁决：按探针预注册工程规则，结果为 AGD_NOT_PRIORITIZED | [Encoder/主干][]、[训练/优化][] |
| 2026-12-08 | [C71](../../../experiments/2026-12-08_c71-train-fit/README.md) | C71 Flickr train-fit 与原生教师对照：强数据信号存在，学生 train 域 CE 仍随机 | 结论：同一 Flickr train 流上的强 no-mask 原生教师检索达 31–32/32… | — |
| 2026-12-08 | [C69](../../../experiments/2026-12-08_c69-decoder-fp32/README.md) | C69 文本 decoder bf16→fp32 精度审计：小候选排序对微小 CE 差高度敏感 | 裁决：后续不得把 32 候选 top1 的 1–2 个样本变化或平均排名的几名差异当作稳定机制效应 | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-08 | [C59](../../../experiments/2026-12-08_c59-region-phrase/README.md) | C59 区域—短语细粒度对齐第一阶段：数据可行，学生线性对应未通过 | 裁决：暂不实现区域—短语辅助损失，不进入多正例端到端训练，不扩大 B | [语义对齐][]、[区域 Grounding][] |
| 2026-12-08 | [C55](../../../experiments/2026-12-08_c55-native-text-readout/README.md) | C55 原生 SigLIP 文本读出协议：32/32 可复现，但依赖固定长度、无 mask 的末位路径 | 结论：此前“32/32 原生参照”不是虚构，但也不是 pad/位置无关的句向量结果 | [读出/探针][] |
| 2026-12-08 | [C50](../../../experiments/2026-12-08_c50-loss-attribution/README.md) | C50 损失归因与 PAC 目标门控审计：只修报表和文本锚定特例，不改变默认训练轨迹 | 裁决：保留修正 | [损失目标][]、[Gauge/故障][]、[动力学/Flow][] |
| 2026-12-07 | [2026-12-07_native-pair-data-audit](../../../experiments/2026-12-07_native-pair-data-audit/README.md) | 原生 SigLIP 配对数据与 pad-mask 口径审计 | 结论：没有发现 eval 图文样本错配 | — |
| 2026-12-07 | [C47](../../../experiments/2026-12-07_c47-decoder-valid/README.md) | C47 decoder valid 协议审计与 100 步对照（训练进行中，结果待补） | 当前状态：100 步训练与双协议探针完成 | [Decoder 源消费][] |
| 2026-12-07 | [C39](../../../experiments/2026-12-07_c39-flickr-only/README.md) | C39 Flickr-only 训练对照：COCO 混合域不是主要解释 | 裁决：不转默认、不继续数据域扫参 | — |
| 2026-12-07 | [C38](../../../experiments/2026-12-07_c38-train-data-audit/README.md) | C38 训练域与 COCO 同图多 caption 审计 | — | — |
| 2026-12-07 | [C31](../../../experiments/2026-12-07_c31-text-tower-mask/README.md) | C31 冻结 SigLIP 文本塔 mask 反事实：小幅 CE 变化，未恢复配对 | — | [损失目标][] |
| 2026-12-07 | [C30](../../../experiments/2026-12-07_c30-negative-audit/README.md) | C30 32 候选负例审计：未发现精确/近重复图文 | 结论：前 32 条 Flickr30k-val 中没有发现精确/近重复 caption… | — |
| 2026-12-06 | [2026-12-06_teacher-grounding-health](../../../experiments/2026-12-06_teacher-grounding-health/README.md) | SigLIP-2 稠密教师体检：token→region 分布近均匀，遮挡不支持定位伪标签 | — | [损失目标][]、[区域 Grounding][] |
| 2026-12-06 | [2026-12-06_frontend-reader-audit](../../../experiments/2026-12-06_frontend-reader-audit/README.md) | Reader 更新、数据配对与 SigLIP-2 前端审计 | 结论： | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_fixed-pair-memorization](../../../experiments/2026-12-06_fixed-pair-memorization/README.md) | 固定 4 对重复训练：四种配置都未建立样本级对应 | 裁决：四臂都没有在重复 100 步的 4 对上得到可靠 4/4 对应，held-out… | — |
| 2026-12-06 | [2026-12-06_centered-anchor-audit](../../../experiments/2026-12-06_centered-anchor-audit/README.md) | C7 只读逐序列锚审计 | 结论：在本次 64 个样本（32 held-out + 32 train… | [归一化/尺度][] |
| 2026-12-06 | [C10](../../../experiments/2026-12-06_c10-preflight/README.md) | C10 弱方向地板：精确秩 1 梯度边界与 E1 GPU 预检否决 | — | [训练/优化][] |
| 2026-12-05 | [2026-12-05_paired-hsic](../../../experiments/2026-12-05_paired-hsic/README.md) | 配对 HSIC 短程实验：高/低权重与置换检验 | — | [语义对齐][]、[损失目标][] |
| 2026-12-05 | [2026-12-05_flickr-paired-data](../../../experiments/2026-12-05_flickr-paired-data/README.md) | Flickr/COCO 配对数据消融与读取容量诊断 | 结论：在纯 Flickr 配对 eval 上，换图对 CE 的平均影响仍只有约… | [损失目标][] |

[语义对齐]: alignment-coordinate.md
[Decoder 源消费]: decoder-source.md
[反塌缩/几何]: anticollapse-geometry.md
[归一化/尺度]: normalization-scaling.md
[记忆/矩]: memory-moments.md
[损失目标]: loss-objective.md
[读出/探针]: readout-probe.md
[Encoder/主干]: encoder-trunk-pooling.md
[多模态接入]: multimodal-access-routing.md
[Gauge/故障]: gauge-fault-isolation.md
[动力学/Flow]: dynamics-flow-action.md
[Decoder 输出]: decoder-output-head.md
[训练/优化]: training-optimizer.md
[区域 Grounding]: region-grounding.md
