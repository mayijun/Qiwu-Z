# 动力学定帧（Gauge）、故障隔离与可靠性门控

> **关注问题**：动力学/多模态定帧与动态故障可靠性：gauge/规范帧、数据支持图与树/森林、故障隔离与静默损坏、一致性/可靠性证书、参考多数票与阈值、门控/掩码决策、反馈闭环、fail-closed 与代价不对称阈值、退役重定帧。
> **相关方向**：[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[数据、评测与实验协议审计](data-eval-protocol.md)、[读出、线性探针与检索/语义测量](readout-probe.md)、[Encoder、主干与池化/序列结构](encoder-trunk-pooling.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **51** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [2026-12-16_g4-correspondence-power-v104](../../../experiments/2026-12-16_g4-correspondence-power-v104/README.md) | [P] G4/v104：对应型证据的功效曲线——min_pairs 从设计值变成标定值 | — | [读出/探针][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-two-stage-frame-gate-v125](../../../experiments/2026-12-16_g3-two-stage-frame-gate-v125/README.md) | [P] G3/v125：帧识别的二段验证——「路由后是否归位」压低内容故障误判 | — | [语义对齐][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-three-regime-gate-v127](../../../experiments/2026-12-16_g3-three-regime-gate-v127/README.md) | [P] G3/v127：三档门控——批级 flag 率识别全局帧故障，二段只用于混合批 | — | — |
| 2026-12-16 | [2026-12-16_g3-shared-correction-triage-v122](../../../experiments/2026-12-16_g3-shared-correction-triage-v122/README.md) | [P] G3/v122：帧故障的分诊——「一次全局仿射校正能否解释坏行」 | — | — |
| 2026-12-16 | [2026-12-16_g3-real-small-drift-v130](../../../experiments/2026-12-16_g3-real-small-drift-v130/README.md) | [P] G3/v130：真实小漂移对上的门控——c541 A/B 两臂 | — | — |
| 2026-12-16 | [2026-12-16_g3-real-mask-calibration-v120](../../../experiments/2026-12-16_g3-real-mask-calibration-v120/README.md) | [P] G3/v120：真实特征上的行级残差门控——检出、代价与阈值标定 | 结论在真实特征上的第一次复核 | [读出/探针][] |
| 2026-12-16 | [2026-12-16_g3-frame-fault-gate-v121](../../../experiments/2026-12-16_g3-frame-fault-gate-v121/README.md) | [P] G3/v121：真实特征上的帧故障行门控——检出、代价、分诊与补救 | — | [语义对齐][] |
| 2026-12-16 | [2026-12-16_g2-token-pair-probe-v93](../../../experiments/2026-12-16_g2-token-pair-probe-v93/README.md) | [P] G2/v93：token 级配对也认证不了帧，但揭示了"线性信号在、帧不在"（真实特征，只读） | — | [读出/探针][] |
| 2026-12-16 | [2026-12-16_g2-real-cca-probe-v91](../../../experiments/2026-12-16_g2-real-cca-probe-v91/README.md) | [P] G2/v91：CCA / 岭桥共享子空间里也没有可认证的正交帧（真实特征，只读） | — | [语义对齐][]、[反塌缩/几何][]、[读出/探针][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v87](../../../experiments/2026-12-16_dynamics-gauge-toy-v87/README.md) | [P] G4/v87：适配器的两类参数化——自由线性 vs 正交 Procrustes（DEV §2.2.124.5） | — | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v86](../../../experiments/2026-12-16_dynamics-gauge-toy-v86/README.md) | [P] G2/v86：适配器路由只认证正交帧；非正交关系靠残差门拒绝，白化后恢复（DEV §2.2.124.5） | — | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v81](../../../experiments/2026-12-16_dynamics-gauge-toy-v81/README.md) | [P] G4/v81：退役/接入更新共享主干时，旧模态丢的是“帧”还是“信息”？（DEV §2.2.124.5） | — | [Encoder/主干][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v74](../../../experiments/2026-12-16_dynamics-gauge-toy-v74/README.md) | [P] G2/v74：谱越陡，$\kappa$ 指数越高（幂律谱 $\approx0.75$，几何谱 $0.59$… | — | [反塌缩/几何][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v70](../../../experiments/2026-12-16_dynamics-gauge-toy-v70/README.md) | [P] G2/v70：$\kappa$ 指数由“病态方向数”决定——单方向病态几乎不放大（DEV §2.2.141） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v69](../../../experiments/2026-12-16_dynamics-gauge-toy-v69/README.md) | [P] G2/v69：各向异性让帧误差亚线性增长（$\kappa^{0.59}$），线性 $\kappa$… | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v68](../../../experiments/2026-12-16_dynamics-gauge-toy-v68/README.md) | [P] G2/v68：Procrustes 帧误差按 $\sigma d/\sqrt n$ 标度… | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v67](../../../experiments/2026-12-16_dynamics-gauge-toy-v67/README.md) | [P] G2/v67：定位能力由环结构决定——多故障交集必失效，最小命中集才能解码（DEV §2.2.141） | — | [Encoder/主干][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v66](../../../experiments/2026-12-16_dynamics-gauge-toy-v66/README.md) | [P] G2/v66：树不可检、单环不可定位、冗余环才定位（DEV §2.2.141） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v65](../../../experiments/2026-12-16_dynamics-gauge-toy-v65/README.md) | [P] G2/v65：残差不能证认定帧——秩亏时 Procrustes 解在补集上任意（DEV §2.2.141） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v64](../../../experiments/2026-12-16_dynamics-gauge-toy-v64/README.md) | [P] G4/v64：序贯重看的 optional stopping——要么没保证，要么把恢复通道压死（DEV… | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v63](../../../experiments/2026-12-16_dynamics-gauge-toy-v63/README.md) | [P] G4/v63：多备用选择的选择偏差——挑最小的 $\hat\sigma$ 必须做多重比较修正（DEV… | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v62](../../../experiments/2026-12-16_dynamics-gauge-toy-v62/README.md) | [P] G4/v62：恢复通道接成生产策略后，渐进探针的启动代价（DEV §2.2.124.2） | — | [读出/探针][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v61](../../../experiments/2026-12-16_dynamics-gauge-toy-v61/README.md) | [P] G4/v61：恢复通道的两笔成本——漂移率标定是 K 次探针，证书重签才是 N* 票（DEV… | — | [读出/探针][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v60](../../../experiments/2026-12-16_dynamics-gauge-toy-v60/README.md) | [P] G4/v60：证书过期的备用仍可接管——决策量是漂移后验，不是证书有效期（DEV §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v59](../../../experiments/2026-12-16_dynamics-gauge-toy-v59/README.md) | [P] G4/v59：重校准按样本量计费，$N^*$ ≫ 生命周期内可用帧 ⇒ 备用池只减不增（DEV… | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v58](../../../experiments/2026-12-16_dynamics-gauge-toy-v58/README.md) | [P] G4/v58：生命周期期望误差 = 偏置地板 + $p_{\rm dead}\times$ 漂移地板（DEV… | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v57](../../../experiments/2026-12-16_dynamics-gauge-toy-v57/README.md) | [P] G4/v57：短漂移对分块监控不可见，门控以数据饥饿换安全（DEV §2.2.124.2 /… | — | [数据/评测][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v56](../../../experiments/2026-12-16_dynamics-gauge-toy-v56/README.md) | [P] G4/v56：真实特征上"帧自监控"只看得见 ≥20° 漂移，小漂移必须靠投票证书（DEV §2.2.155… | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v55](../../../experiments/2026-12-16_dynamics-gauge-toy-v55/README.md) | [P] G4/v55：残差对正交漂移恒不变，真实特征上正交帧估计不可用（DEV §2.2.155 /… | — | [反塌缩/几何][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v54](../../../experiments/2026-12-16_dynamics-gauge-toy-v54/README.md) | [P] G4/v54：混合故障下 ProcResid 有盲区，稳健 Procrustes 反而更差（DEV… | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v53](../../../experiments/2026-12-16_dynamics-gauge-toy-v53/README.md) | [P] G4/v53：错帧期能"修帧"而不是丢掉——但只对帧错位成立（DEV §2.2.155 /… | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v52](../../../experiments/2026-12-16_dynamics-gauge-toy-v52/README.md) | [P] G4/v52：漂移窗口污染流式帧，认证门控把偏差压成"延迟×占比"（DEV §2.2.155 /… | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v51](../../../experiments/2026-12-16_dynamics-gauge-toy-v51/README.md) | [P] 门控闭环 v51：失去备用 vs 误切共享失效源（DEV §2.2.124.3 / §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v50](../../../experiments/2026-12-16_dynamics-gauge-toy-v50/README.md) | [P] G4/v50：吸收态判定在闭环里的备用耗尽（DEV §2.2.124.2） | 结论变成可检查的元数据： | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v49](../../../experiments/2026-12-16_dynamics-gauge-toy-v49/README.md) | [P] G4/v49：同一备用反复尝试时的预算语义（DEV §2.2.124.2） | — | [训练/优化][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v48](../../../experiments/2026-12-16_dynamics-gauge-toy-v48/README.md) | [P] G4/v48：切换门禁的生命周期预算（DEV §2.2.124.2） | — | [训练/优化][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v47](../../../experiments/2026-12-16_dynamics-gauge-toy-v47/README.md) | [P] §2.2.124：选择性扫描下的精确退役与热接入污染（v47） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v46](../../../experiments/2026-12-16_dynamics-gauge-toy-v46/README.md) | [P] §2.2.124：共享对角 SSM 的退役残差与精确隔离（v46） | 状态在所有模态之间共享 | [Encoder/主干][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v45](../../../experiments/2026-12-16_dynamics-gauge-toy-v45/README.md) | [P] G3/v45：多模态同时故障下 κ 决策的可分解性（DEV §2.2.124） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v44](../../../experiments/2026-12-16_dynamics-gauge-toy-v44/README.md) | [P] G3/v44：per-edge 路由下的掩码决策——κ 规则要逐组做（DEV §2.2.124） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v43](../../../experiments/2026-12-16_dynamics-gauge-toy-v43/README.md) | [P] G3/v43：组级掩码的代价、端点支配与 per-task κ（DEV §2.2.124） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v42](../../../experiments/2026-12-16_dynamics-gauge-toy-v42/README.md) | [P] G3/v42：多层 GQA 的掩码粒度与放置——整组 × 每层（DEV §2.2.124） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v41](../../../experiments/2026-12-16_dynamics-gauge-toy-v41/README.md) | [P] G4/v41：热备切换门禁——条件化联合失效的 SPRT（DEV §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v40](../../../experiments/2026-12-16_dynamics-gauge-toy-v40/README.md) | [P] G4/v40：主备联合失效监控——独立性的 anytime-valid 检验（DEV §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v39](../../../experiments/2026-12-16_dynamics-gauge-toy-v39/README.md) | [P] G4/v39：standby 替换——预校准证书与独立性前提（DEV §2.2.124.2、§2.2.141） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v38](../../../experiments/2026-12-16_dynamics-gauge-toy-v38/README.md) | [P] G4/v38：重开失败 → 退役——恢复决策与证书失效（DEV §2.2.124.2、§2.2.141） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v37](../../../experiments/2026-12-16_dynamics-gauge-toy-v37/README.md) | [P] G3/v37：GQA/MQA 下的掩码粒度——kv 组是最小安全粒度（DEV §2.2.124） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v36](../../../experiments/2026-12-16_dynamics-gauge-toy-v36/README.md) | [P] G4/v36：证书生命周期——失效 → 重校准 → 留出验证 → 重开（DEV §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v35](../../../experiments/2026-12-16_dynamics-gauge-toy-v35/README.md) | [P] G4/v35：anytime-valid 漂移检测——e-process vs 分块检验（DEV… | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v34](../../../experiments/2026-12-16_dynamics-gauge-toy-v34/README.md) | [P] G4/v34：分位校准的失效检测——漂移下证书必须自己作废（DEV §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v33](../../../experiments/2026-12-16_dynamics-gauge-toy-v33/README.md) | [P] G4/v33：DKW 分位校准——相关故障下可用的认证口径（DEV §2.2.124.2） | — | [数据/评测][] |

[语义对齐]: alignment-coordinate.md
[Decoder 源消费]: decoder-source.md
[反塌缩/几何]: anticollapse-geometry.md
[归一化/尺度]: normalization-scaling.md
[记忆/矩]: memory-moments.md
[损失目标]: loss-objective.md
[读出/探针]: readout-probe.md
[Encoder/主干]: encoder-trunk-pooling.md
[多模态接入]: multimodal-access-routing.md
[动力学/Flow]: dynamics-flow-action.md
[Decoder 输出]: decoder-output-head.md
[数据/评测]: data-eval-protocol.md
[训练/优化]: training-optimizer.md
