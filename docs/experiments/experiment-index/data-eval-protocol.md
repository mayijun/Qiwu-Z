# 数据、评测与实验协议审计

> **关注问题**：数据与评测纪律：数据集/配对（Flickr/COCO/OCR）、eval 窗口/去重/泄漏审计、多 caption 假负例、teacher mask 协议、显著性/bootstrap/置换检验、仪器 tap 错配、manifest/读取容量与测量口径。
> **相关方向**：[读出、线性探针与检索/语义测量](readout-probe.md)、[训练、优化器、调度与恢复](training-optimizer.md)、[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[反塌缩、表示几何与谱健康](anticollapse-geometry.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **35** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-25 | [E008](../../../experiments/2026-12-25_e008-new-branch-spt-from0-s100/README.md) | [E] E008 新分支 from-0 基线 s100：新默认架构 + chat/content-mask 协议 + canonical chat 资产 | s100 PASS：协议冻结/审计全过，semantic/control 掩码沿用；chat 诊断 sd CE 6.360、qc CE 1.405/top1 .848、A text CE 6.068；续训 s200 | [源消费](decoder-source.md)、[主干](encoder-trunk-pooling.md) |
| 2026-12-25 | [C986](../../../experiments/2026-12-25_c986-content-masked-from0-s2000/README.md) | [E] C986 content-masked + chat_template/caption concat 从 0 训练 2000 步（canonical chat 评测资产） | done/健康 PASS：semantic 51/control 13、nonfinite 0、audit pass；chat 主口径 sd CE 5.419、A text CE 3.341/top1 .431；旧协议回归属失配不作判据；source usage 仍弱 | [源消费](decoder-source.md)[] |
| 2026-12-24 | [C963](../../../experiments/2026-12-24_c963-sbpt-stage0-pair-audit/README.md) | [A] SBPT Stage 0 配对训练数据供给审计（只读；detail-mask 与 all-mask 协议） | detail-mask 自然流 usable groups=0；all-mask 下 groups 1,639 / 唯一行 28,983 / 最大行不重叠 135,513 对；唯一图像 1,876 不足以单独覆盖 0.3B，需混合自然流与行级隔离 | [损失目标][] |
| 2026-12-24 | [C973](../../../experiments/2026-12-24_c973-cloze-protocol-s100/README.md) | [E] C973 Cloze-TC 训练-评测查询协议一致性 100 步双臂（all-mask 训练 vs cloze query） | `stop_record`：sd CE −.2978 [−.3460,−.2555]、top1 +.0181、A 守卫过；own−query_only −.1090、primary −.0300（协同特异性门 FAIL）；不扩步/不改默认 | [Decoder 源消费][] |
| 2026-12-24 | [C957](../../../experiments/2026-12-24_c957-source-faithfulness-v2-evaluator/README.md) | [D] C957 source-faithfulness/v2 evaluator 实现 + self-test | `v2_implemented`：v1 字段保留；cluster bootstrap（variant/token-pair）、design effect/MDE80、subtype 分层与平衡加权入 summary；SHA `b817b373…e3a7`、self-test 20/20；C952 回填与 C956 审计一致；不改模型/默认 | [Decoder 源消费][] |
| 2026-12-24 | [C956](../../../experiments/2026-12-24_c956-source-faithfulness-stage0-audit/README.md) | [A] C956 source-faithfulness/v1 Stage 0 只读审计（聚类方差/MDE/分层/matched-swap 功效） | `stage0_audit`：detail497 全 497 source_decidable 为 singleton allowed/contra；cluster deff 3.95、CI [.360,.931]、MDE80 .408；100 步 Δ MDE .10–.13 不可判显著；matched-swap MDE .198、CI 跨 0，降为诊断；不改契约/默认 | [Decoder 源消费][] |
| 2026-12-22 | [C855](../../../experiments/2026-12-22_c855-cdnrd-stage1-probe/README.md) | [P] §2.2.281 CD-NRD 独立冻结探针数据协议：新切片 rows[24512,25024)、嵌套 mask 前缀与非嵌套偏移、OOF ridge/bootstrap | `probe_pass_cdnrd_stage1`：G0–G3 61/61 PASS；512×5 与 8 个本地 pack 路径交集 0、meta/资产/正交校验过；嵌套单调与非嵌套 delta 过；未改门/估计器/脚本；未实现不改默认 | [损失目标][]、[读出/探针][] |
| 2026-12-21 | [C821](../../../experiments/2026-12-21_c821-cgmce-m-token-scale-calibration/README.md) | [P] C821 CG-MCE-M 独立 token 尺度校准（val1000 [768,1000) 与 C780 val512 零重叠） | `calibration_ready`：τ_T=0.5、α=0、w=0.02；232 图/1160 caption/4499 目标位置，路径+basename 重叠 0；本地 B=1/g=1 验证 pass | [损失目标][]、[归一化/尺度][] |
| 2026-12-22 | [C817](../../../experiments/2026-12-21_c817-context-conditional-fiber-probe/README.md) | [P] C817 上下文条件 fiber 离线探针（Stage B 全负；CG-MCE Stage B2 pending） | `context_conditional_fiber_all_negative`：G_C0/G_C1/G_C5/G_C6 PASS；CG-RC 败 G_C3/G_C4，CG-FCL-C 败 G_C2；Holm p≈.001；R13 冻结保守分母 2880 | [损失目标][]、[读出/探针][] |
| 2026-12-21 | [C813](../../../experiments/2026-12-21_c813-pg-fiber-joint-probe/README.md) | [P] C813 图像簇 bootstrap、Holm 校正、泄漏比、10 折残差/秩与共同模注入稳健性审计 | `pg_fiber_all_candidates_negative`：1929 pairs×5 seeds、512 图×5 seeds；统计信号不等于完整门通过；停止同构造重跑 | [损失目标][]、[读出/探针][] |
| 2026-12-20 | [C769b](../../../experiments/2026-12-20_c769b-semantic-fail-decomposition/README.md) | [A] C769b C769 semantic_fail 只读分解（fresh-stream text PR vs cap val top1） | `decomposition_confirmed`：G0–G2 全 PASS；text PR 下降为 fresh-stream 共享，val top1 下降 cap/step 特定（eval `.6460≥.6401`）；不改 C769 裁决 | [读出/探针][]、[语义对齐][] |
| 2026-12-20 | [C769](../../../experiments/2026-12-20_c769-train-cap-long-horizon-initpatch-freshstream/README.md) | [E] C769 训练期硬 cap 1.95 + init patch + fresh stream 长程（CG-C 检验） | `semantic_fail`：G0/G1/G2/G3/G4/G5 PASS，仅 G1 NI vs C753 FAIL（val top1 `.68066<.6821`、`pr_txt 43.233<43.7`；eval `pr_txt 47.536<48.9`）；fresh-stream text PR 缺口仍在 | [读出/探针][]、[Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-20 | [C767](../../../experiments/2026-12-20_c767-resume-stream-offset-control/README.md) | [E] C767 续训数据流偏移对照（C753 step1800→2100 无 cap + fresh stream skip 2400） | `stream_offset_removes_ce_drift`（G0/G4 PASS）：own CE `5.1164/5.4698` 低于 C753 `5.1697/5.5908`，C757 drift 移除；G5 无 cap FAIL；G1 NI 仅 text PR FAIL | [Decoder 源消费][]、[Decoder 输出][]、[读出/探针][] |
| 2026-12-20 | [C760](../../../experiments/2026-12-20_c760-ce-drift-attribution/README.md) | [A] C760 C753→C757 natural96 CE drift 归因（只读模块替换+温度校准） | 预注册 `representation_side_drift`（G0 PASS）：decoder blocks 替换恢复 100/96%、温度校准仅恢复 20.2%；实质 decoder-block readout 漂移 | [Decoder 源消费][]、[Decoder 输出][]、[读出/探针][] |
| 2026-12-20 | [C762](../../../experiments/2026-12-20_c762-inference-cap-deploy-consistency/README.md) | [P] C762 推断硬 cap 生产路径部署一致性+三 seed 安全 | `deploy_ready_inference_override`（G0/G1/G2 PASS）：C753 等价 `max_abs_diff=0.0`；C747–C749 三 seed 安全；仅显式 opt-in 推断 override | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-20 | [C759](../../../experiments/2026-12-20_c759-train-cap-long-horizon/README.md) | [E] C759 长步训练 cap 1.95 机械失败 | `mechanical_fail`：resume 继承 C749 cfg cap=0，CLI cap 被忽略；实际无 cap 复现 C753（G5 `.459` FAIL）；非训练 cap 结果 | [损失目标][]、[Decoder 源消费][] |
| 2026-12-20 | [C768](../../../experiments/2026-12-20_c768-capability-gate-audit/README.md) | [A] C768 第一阶段能力门重定与归档审计 | `capability_gate_not_yet_satisfied_for_defaultization`：CG-A native Z 检索 PASS、CG-B decoder 可消费性 PASS、独立流 overlap=0 PASS；CG-C 训练期长步 G5+G4+G1 未满足、CG-D COCO 缺、CG-E 多 seed 未满足 | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C766](../../../experiments/2026-12-20_c766-resume-stream-restart-audit/README.md) | [A] C766 续训数据流重启只读审计 | `resume_stream_restart_confound_confirmed`：续训不恢复数据流游标；C753 stage1/stage2 与 C757 同 manifest/seed 重启，6000 micro-samples 唯一位置 2400（unique `.40`）；CE drift 混杂数据重复 | [Decoder 源消费][] |
| 2026-12-20 | [C758](../../../experiments/2026-12-20_c758-inference-cap-c753/README.md) | [P] C758 C753 step1800 权重推断硬 cap 1.95 | `inference_cap_health_restored_semantic_preserved_pass`：全门 PASS；G5 `.374`、语义同 C753、G4 own CE `5.167/5.585`、source ΔCE `.460/.404` | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C757](../../../experiments/2026-12-20_c757-no-cap-continuation-control/README.md) | [E] C757 C753→step2100 无 cap 续训对照 | `continuation_only_ce_drift`：G0/G1/G6/G2/G3 PASS；G4 natural own CE `5.275/5.765` 与 C755/C756 几乎一致 → CE 代价来自续训本身非 cap；G5 如预期 `.526` FAIL | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C756](../../../experiments/2026-12-20_c756-soft-msg-cap-s2100/README.md) | [E] C756 C753→step2100 保序软饱和消息 cap（rho=1.95 soft） | `soft_cap_health_fail`：G5 恢复 `.304`、语义非劣（val `.6963`/eval `.6475`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.107/+.161`（与 C755 硬 cap 近似）；source ΔCE `.551/.489` | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C755](../../../experiments/2026-12-20_c755-relative-msg-cap-s2100/README.md) | [E] C755 C753→step2100 相对消息 cap（rho=1.95 hard） | `relative_cap_health_fail`：G5 恢复 `.374`、语义非劣（val `.6973`/eval `.6470`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.104/+.156`；source ΔCE 升至 `.570/.510` | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C754](../../../experiments/2026-12-20_c754-g5-msg-scale-counterfactual/README.md) | [P] C754 C753 ckpt 推断时 cross-attn 消息尺度反事实（只读） | `msg_scale_benign_at_040`：s=.87 `msg/h .4605→.4007`，own/natural CE 略降、`Δno-cross` +6.9%；s=0 natural CE +.12；66.4% >.40；不改 C753 裁决 | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-20 | [C753](../../../experiments/2026-12-20_c753-semantic-long-horizon-train28k/README.md) | [E] C753 长步 horizon（train28k 不重叠） | `semantic_long_horizon_health_fail`：G0/G1/G6/G2–G4 PASS，G5 仅 `msg/h .461>.40` FAIL；val512 centered `.6387→.7021`、eval1024 `.5635→.6401`，对 g cos `.909/.958`/`.916/.961`，source ΔCE `.529/.467`；29k/val1k 重叠审计修正 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C713](../../../experiments/2026-12-19_c713-sap-defaultization-patch/README.md) | [D] C713 SAP 三开关默认化与 patch-policy 兼容验证 | COMPLETED — `defaultization_ready`；CPU 19 passed；GPU 默认配置 300 步 G0–G5 PASS、loss late absΔ=.0197≤.05；1b/更大数据未验证 | [Decoder 源消费][]、[语义对齐][] |
| 2026-12-19 | [C711](../../../experiments/2026-12-19_c711-sap-heldout-fullgate-protocol/README.md) | [P] C711 SAP step600 三 seed 独立 held-out 全门 | COMPLETED（只读）— `heldout_step600_fullgate_pass`；独立 val1k+val512 dhash；补齐 G2/G3；gap natural96 CE +.28–.40、source ΔCE -.005–-.012 | [Decoder 源消费][]、[语义对齐][]、[读出/探针][] |
| 2026-12-16 | [2026-12-16_qwen35-08b-content-audit](../../../experiments/2026-12-16_qwen35-08b-content-audit/README.md) | [A] Qwen3.5-0.8B 内容几何与“重复记录”只读审计 | — | [反塌缩/几何][] |
| 2026-12-16 | [2026-12-16_g4-multi-candidate-v105](../../../experiments/2026-12-16_g4-multi-candidate-v105/README.md) | [P] G4/v105：多候选接入的显著性折算（Šidák）与功效代价 | — | [多模态接入][] |
| 2026-12-16 | [2026-12-16_g4-correspondence-gate-v103](../../../experiments/2026-12-16_g4-correspondence-gate-v103/README.md) | [D] G4/v103：语义新模态的对应型接入证据——置换零标定 + 协议实现 | — | [读出/探针][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-protocol-mismatch-v133](../../../experiments/2026-12-16_g3-protocol-mismatch-v133/README.md) | [P] G3/v133：声明帧正确但预处理协议不同——闭集验证只识破一半 | — | [多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-both-retrieval-directions-v131](../../../experiments/2026-12-16_g3-both-retrieval-directions-v131/README.md) | [P] G3/v131：路由收益是否方向对称——i2t 与 t2i 双口径 | — | [读出/探针][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g2-tap-frame-v101](../../../experiments/2026-12-16_g2-tap-frame-v101/README.md) | [P] G2/v101：有对应、但没有帧——同一个估计器在四个读出位置上都说"没有正交帧"（真实特征，只读） | — | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-16 | [2026-12-16_e6-precore-preflight](../../../experiments/2026-12-16_e6-precore-preflight/README.md) | [A] E6 pre-core 只读预检：旋转等变性与线性补偿可达性 | — | [Encoder/主干][]、[训练/优化][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v57](../../../experiments/2026-12-16_dynamics-gauge-toy-v57/README.md) | [P] G4/v57：短漂移对分块监控不可见，门控以数据饥饿换安全（DEV §2.2.124.2 /… | — | [Gauge/故障][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v33](../../../experiments/2026-12-16_dynamics-gauge-toy-v33/README.md) | [P] G4/v33：DKW 分位校准——相关故障下可用的认证口径（DEV §2.2.124.2） | — | [Gauge/故障][] |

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
