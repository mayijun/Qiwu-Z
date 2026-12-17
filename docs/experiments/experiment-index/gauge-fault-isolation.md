# 动力学定帧（Gauge）、故障隔离与可靠性门控

> **关注问题**：动力学/多模态定帧与动态故障可靠性：gauge/规范帧、数据支持图与树/森林、故障隔离与静默损坏、一致性/可靠性证书、参考多数票与阈值、门控/掩码决策、反馈闭环、fail-closed 与代价不对称阈值、退役重定帧。
> **相关方向**：[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[数据、评测与实验协议审计](data-eval-protocol.md)、[读出、线性探针与检索/语义测量](readout-probe.md)、[Encoder、主干与池化/序列结构](encoder-trunk-pooling.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **113** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-16 | [2026-12-16_image-gauge-ema-warmup-300](../../../experiments/2026-12-16_image-gauge-ema-warmup-300/README.md) | EMA 谱守卫 warmup 校正版 300 步（gauge_ema_norm300） | 状态：已完成 · G2/G5/G6 PASS，G1/G3/G4 FAIL（阴性）；按 prereg 停止 EMA 路线（当前 G=1 梯度支撑），回退固定帧 + r=10 窗口守卫 | [反塌缩/几何](anticollapse-geometry.md)、[记忆/矩](memory-moments.md) |
| 2026-12-16 | [2026-12-16_g4-correspondence-power-v104](../../../experiments/2026-12-16_g4-correspondence-power-v104/README.md) | G4/v104：对应型证据的功效曲线——min_pairs 从设计值变成标定值 | — | [读出/探针](readout-probe.md)、[多模态接入](multimodal-access-routing.md) |
| 2026-12-16 | [2026-12-16_g3-two-stage-frame-gate-v125](../../../experiments/2026-12-16_g3-two-stage-frame-gate-v125/README.md) | G3/v125：帧识别的二段验证——「路由后是否归位」压低内容故障误判 | — | [语义对齐](alignment-coordinate.md)、[多模态接入](multimodal-access-routing.md) |
| 2026-12-16 | [2026-12-16_g3-three-regime-gate-v127](../../../experiments/2026-12-16_g3-three-regime-gate-v127/README.md) | G3/v127：三档门控——批级 flag 率识别全局帧故障，二段只用于混合批 | — | — |
| 2026-12-16 | [2026-12-16_g3-shared-correction-triage-v122](../../../experiments/2026-12-16_g3-shared-correction-triage-v122/README.md) | G3/v122：帧故障的分诊——「一次全局仿射校正能否解释坏行」 | — | — |
| 2026-12-16 | [2026-12-16_g3-real-small-drift-v130](../../../experiments/2026-12-16_g3-real-small-drift-v130/README.md) | G3/v130：真实小漂移对上的门控——c541 A/B 两臂 | — | — |
| 2026-12-16 | [2026-12-16_g3-real-mask-calibration-v120](../../../experiments/2026-12-16_g3-real-mask-calibration-v120/README.md) | G3/v120：真实特征上的行级残差门控——检出、代价与阈值标定 | 结论在真实特征上的第一次复核。 | [读出/探针](readout-probe.md) |
| 2026-12-16 | [2026-12-16_g3-frame-fault-gate-v121](../../../experiments/2026-12-16_g3-frame-fault-gate-v121/README.md) | G3/v121：真实特征上的帧故障行门控——检出、代价、分诊与补救 | — | [语义对齐](alignment-coordinate.md) |
| 2026-12-16 | [2026-12-16_g2-token-pair-probe-v93](../../../experiments/2026-12-16_g2-token-pair-probe-v93/README.md) | G2/v93：token 级配对也认证不了帧，但揭示了"线性信号在、帧不在"（真实特征，只读） | — | [读出/探针](readout-probe.md) |
| 2026-12-16 | [2026-12-16_g2-real-cca-probe-v91](../../../experiments/2026-12-16_g2-real-cca-probe-v91/README.md) | G2/v91：CCA / 岭桥共享子空间里也没有可认证的正交帧（真实特征，只读） | — | [语义对齐](alignment-coordinate.md)、[反塌缩/几何](anticollapse-geometry.md)、[读出/探针](readout-probe.md)、[多模态接入](multimodal-access-routing.md) |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v87](../../../experiments/2026-12-16_dynamics-gauge-toy-v87/README.md) | G4/v87：适配器的两类参数化——自由线性 vs 正交 Procrustes（DEV §2.2.124.5） | — | [反塌缩/几何](anticollapse-geometry.md)、[Encoder/主干](encoder-trunk-pooling.md) |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v86](../../../experiments/2026-12-16_dynamics-gauge-toy-v86/README.md) | G2/v86：适配器路由只认证正交帧；非正交关系靠残差门拒绝，白化后恢复（DEV §2.2.124.5） | — | [反塌缩/几何](anticollapse-geometry.md)、[Encoder/主干](encoder-trunk-pooling.md) |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v81](../../../experiments/2026-12-16_dynamics-gauge-toy-v81/README.md) | G4/v81：退役/接入更新共享主干时，旧模态丢的是“帧”还是“信息”？（DEV §2.2.124.5） | — | [Encoder/主干](encoder-trunk-pooling.md) |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v74](../../../experiments/2026-12-16_dynamics-gauge-toy-v74/README.md) | G2/v74：谱越陡，$\kappa$ 指数越高（幂律谱 $\approx0.75$，几何谱 $0.59$，单方向 $0.02$）（DEV §2.2.141） | — | [反塌缩/几何](anticollapse-geometry.md) |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v70](../../../experiments/2026-12-16_dynamics-gauge-toy-v70/README.md) | G2/v70：$\kappa$ 指数由“病态方向数”决定——单方向病态几乎不放大（DEV §2.2.141） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v69](../../../experiments/2026-12-16_dynamics-gauge-toy-v69/README.md) | G2/v69：各向异性让帧误差亚线性增长（$\kappa^{0.59}$），线性 $\kappa$ 界偏保守（DEV §2.2.141） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v68](../../../experiments/2026-12-16_dynamics-gauge-toy-v68/README.md) | G2/v68：Procrustes 帧误差按 $\sigma d/\sqrt n$ 标度，残差不能当误差代理（DEV §2.2.141） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v67](../../../experiments/2026-12-16_dynamics-gauge-toy-v67/README.md) | G2/v67：定位能力由环结构决定——多故障交集必失效，最小命中集才能解码（DEV §2.2.141） | — | [Encoder/主干](encoder-trunk-pooling.md) |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v66](../../../experiments/2026-12-16_dynamics-gauge-toy-v66/README.md) | G2/v66：树不可检、单环不可定位、冗余环才定位（DEV §2.2.141） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v65](../../../experiments/2026-12-16_dynamics-gauge-toy-v65/README.md) | G2/v65：残差不能证认定帧——秩亏时 Procrustes 解在补集上任意（DEV §2.2.141） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v64](../../../experiments/2026-12-16_dynamics-gauge-toy-v64/README.md) | G4/v64：序贯重看的 optional stopping——要么没保证，要么把恢复通道压死（DEV §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v63](../../../experiments/2026-12-16_dynamics-gauge-toy-v63/README.md) | G4/v63：多备用选择的选择偏差——挑最小的 $\hat\sigma$ 必须做多重比较修正（DEV §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v62](../../../experiments/2026-12-16_dynamics-gauge-toy-v62/README.md) | G4/v62：恢复通道接成生产策略后，渐进探针的启动代价（DEV §2.2.124.2） | — | [读出/探针](readout-probe.md) |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v61](../../../experiments/2026-12-16_dynamics-gauge-toy-v61/README.md) | G4/v61：恢复通道的两笔成本——漂移率标定是 K 次探针，证书重签才是 N* 票（DEV §2.2.124.2） | — | [读出/探针](readout-probe.md) |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v60](../../../experiments/2026-12-16_dynamics-gauge-toy-v60/README.md) | G4/v60：证书过期的备用仍可接管——决策量是漂移后验，不是证书有效期（DEV §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v59](../../../experiments/2026-12-16_dynamics-gauge-toy-v59/README.md) | G4/v59：重校准按样本量计费，$N^*$ ≫ 生命周期内可用帧 ⇒ 备用池只减不增（DEV §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v58](../../../experiments/2026-12-16_dynamics-gauge-toy-v58/README.md) | G4/v58：生命周期期望误差 = 偏置地板 + $p_{\rm dead}\times$ 漂移地板（DEV §2.2.124.2/.3） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v57](../../../experiments/2026-12-16_dynamics-gauge-toy-v57/README.md) | G4/v57：短漂移对分块监控不可见，门控以数据饥饿换安全（DEV §2.2.124.2 / §2.2.155） | — | [数据/评测](data-eval-protocol.md) |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v56](../../../experiments/2026-12-16_dynamics-gauge-toy-v56/README.md) | G4/v56：真实特征上"帧自监控"只看得见 ≥20° 漂移，小漂移必须靠投票证书（DEV §2.2.155 / §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v55](../../../experiments/2026-12-16_dynamics-gauge-toy-v55/README.md) | G4/v55：残差对正交漂移恒不变，真实特征上正交帧估计不可用（DEV §2.2.155 / §2.2.124.2） | — | [反塌缩/几何](anticollapse-geometry.md) |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v54](../../../experiments/2026-12-16_dynamics-gauge-toy-v54/README.md) | G4/v54：混合故障下 ProcResid 有盲区，稳健 Procrustes 反而更差（DEV §2.2.155 / §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v53](../../../experiments/2026-12-16_dynamics-gauge-toy-v53/README.md) | G4/v53：错帧期能"修帧"而不是丢掉——但只对帧错位成立（DEV §2.2.155 / §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v52](../../../experiments/2026-12-16_dynamics-gauge-toy-v52/README.md) | G4/v52：漂移窗口污染流式帧，认证门控把偏差压成"延迟×占比"（DEV §2.2.155 / §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v51](../../../experiments/2026-12-16_dynamics-gauge-toy-v51/README.md) | 门控闭环 v51：失去备用 vs 误切共享失效源（DEV §2.2.124.3 / §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v50](../../../experiments/2026-12-16_dynamics-gauge-toy-v50/README.md) | G4/v50：吸收态判定在闭环里的备用耗尽（DEV §2.2.124.2） | 结论变成可检查的元数据： | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v49](../../../experiments/2026-12-16_dynamics-gauge-toy-v49/README.md) | G4/v49：同一备用反复尝试时的预算语义（DEV §2.2.124.2） | — | [训练/优化](training-optimizer.md) |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v48](../../../experiments/2026-12-16_dynamics-gauge-toy-v48/README.md) | G4/v48：切换门禁的生命周期预算（DEV §2.2.124.2） | — | [训练/优化](training-optimizer.md) |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v47](../../../experiments/2026-12-16_dynamics-gauge-toy-v47/README.md) | §2.2.124：选择性扫描下的精确退役与热接入污染（v47） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v46](../../../experiments/2026-12-16_dynamics-gauge-toy-v46/README.md) | §2.2.124：共享对角 SSM 的退役残差与精确隔离（v46） | 状态在所有模态之间共享。退役一个模态最直接的做法是"停止写它"。本实验把 | [Encoder/主干](encoder-trunk-pooling.md) |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v45](../../../experiments/2026-12-16_dynamics-gauge-toy-v45/README.md) | G3/v45：多模态同时故障下 κ 决策的可分解性（DEV §2.2.124） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v44](../../../experiments/2026-12-16_dynamics-gauge-toy-v44/README.md) | G3/v44：per-edge 路由下的掩码决策——κ 规则要逐组做（DEV §2.2.124） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v43](../../../experiments/2026-12-16_dynamics-gauge-toy-v43/README.md) | G3/v43：组级掩码的代价、端点支配与 per-task κ（DEV §2.2.124） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v42](../../../experiments/2026-12-16_dynamics-gauge-toy-v42/README.md) | G3/v42：多层 GQA 的掩码粒度与放置——整组 × 每层（DEV §2.2.124） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v41](../../../experiments/2026-12-16_dynamics-gauge-toy-v41/README.md) | G4/v41：热备切换门禁——条件化联合失效的 SPRT（DEV §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v40](../../../experiments/2026-12-16_dynamics-gauge-toy-v40/README.md) | G4/v40：主备联合失效监控——独立性的 anytime-valid 检验（DEV §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v39](../../../experiments/2026-12-16_dynamics-gauge-toy-v39/README.md) | G4/v39：standby 替换——预校准证书与独立性前提（DEV §2.2.124.2、§2.2.141） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v38](../../../experiments/2026-12-16_dynamics-gauge-toy-v38/README.md) | G4/v38：重开失败 → 退役——恢复决策与证书失效（DEV §2.2.124.2、§2.2.141） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v37](../../../experiments/2026-12-16_dynamics-gauge-toy-v37/README.md) | G3/v37：GQA/MQA 下的掩码粒度——kv 组是最小安全粒度（DEV §2.2.124） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v36](../../../experiments/2026-12-16_dynamics-gauge-toy-v36/README.md) | G4/v36：证书生命周期——失效 → 重校准 → 留出验证 → 重开（DEV §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v35](../../../experiments/2026-12-16_dynamics-gauge-toy-v35/README.md) | G4/v35：anytime-valid 漂移检测——e-process vs 分块检验（DEV §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v34](../../../experiments/2026-12-16_dynamics-gauge-toy-v34/README.md) | G4/v34：分位校准的失效检测——漂移下证书必须自己作废（DEV §2.2.124.2） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v33](../../../experiments/2026-12-16_dynamics-gauge-toy-v33/README.md) | G4/v33：DKW 分位校准——相关故障下可用的认证口径（DEV §2.2.124.2） | — | [数据/评测](data-eval-protocol.md) |
| 2026-12-16 | [C555](../../../experiments/2026-12-16_c555-semantic-anchor-block/README.md) | C555 语义锚定块（§2.2.171）：把定帧做成结构，读出侧单变量 | 状态：已完成（离线读数，2026-12-16 10:4x） | [读出/探针](readout-probe.md)、[Encoder/主干](encoder-trunk-pooling.md) |
| 2026-12-15 | [2026-12-15_zid-frame-audit](../../../experiments/2026-12-15_zid-frame-audit/README.md) | zid200 帧审计与力分解：identity 读出既没有定帧，也没有可辨识换帧；瓶颈是共模饱和 | 状态：完成。三条结论： | [反塌缩/几何](anticollapse-geometry.md)、[归一化/尺度](normalization-scaling.md)、[读出/探针](readout-probe.md)、[数据/评测](data-eval-protocol.md) |
| 2026-12-15 | [2026-12-15_three-view-frame-audit](../../../experiments/2026-12-15_three-view-frame-audit/README.md) | 三视图定帧审计：图像–caption 配对边的噪声与可支撑子空间 | — | [数据/评测](data-eval-protocol.md) |
| 2026-12-15 | [2026-12-15_image-gauge-track-300](../../../experiments/2026-12-15_image-gauge-track-300/README.md) | 图像侧规范固定 + 帧跟踪 300 步：把「一次性换基」变成「稳定坐标」 | 状态：排队等主机（gauge_track300；固定帧臂已完成，见上游） | — |
| 2026-12-15 | [2026-12-15_image-gauge-refctrl-100](../../../experiments/2026-12-15_image-gauge-refctrl-100/README.md) | 图像侧 gauge 帧的双基线分解（只读，无训练） | — | — |
| 2026-12-15 | [2026-12-15_image-gauge-guard-300](../../../experiments/2026-12-15_image-gauge-guard-300/README.md) | 固定帧 + binding population 守卫 300 步 | 状态：已排队（跟踪臂 T1–T5 全 FAIL ⇒ 按决定规则回退固定帧） | [反塌缩/几何](anticollapse-geometry.md) |
| 2026-12-15 | [2026-12-15_image-gauge-fix-100](../../../experiments/2026-12-15_image-gauge-fix-100/README.md) | 图像侧规范固定（gauge fix）300 步：把 Z 的坐标换到文本帧 | 状态：300 步臂已完成（G1 大幅 PASS、锚 G2 点估计 PASS、G3/G4 部分 FAIL），见 §5；跟踪臂待跑 | — |
| 2026-12-15 | [2026-12-15_image-gauge-ema-guard-300](../../../experiments/2026-12-15_image-gauge-ema-guard-300/README.md) | EMA 谱守卫 300 步：把「窗口样本谱」换成「跨 step EMA 谱」 | 状态：已完成 · G1/G2/G3 FAIL、G4/G5/G6 PASS（阴性，但发现冷启动归一化缺陷，不能据此否定 EMA 概念）；prereg 字面裁决为回退 r=10，是否修正后重跑待决策 | [反塌缩/几何](anticollapse-geometry.md)、[记忆/矩](memory-moments.md) |
| 2026-12-15 | [2026-12-15_gauge-fixed-readout-audit](../../../experiments/2026-12-15_gauge-fixed-readout-audit/README.md) | 规范（gauge）修正后的臂重读：池化级词目标的 raw 增益是 gauge，不是内容 | 状态：完成。结论：cone_text（原始坐标）的臂间差异主要是规范移动；帧修正后（cone_cca_256） | [读出/探针](readout-probe.md)、[Encoder/主干](encoder-trunk-pooling.md)、[数据/评测](data-eval-protocol.md) |
| 2026-12-15 | [2026-12-15_gauge-buffer-p0](../../../experiments/2026-12-15_gauge-buffer-p0/README.md) | P0：ckpt 级规范缓冲与帧修正读数（只读，零训练） | 状态：完成。工具已落地：dev/common/gauge.py、dev/cross_frame_split_probe.py | [训练/优化](training-optimizer.md) |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v9](../../../experiments/2026-12-15_dynamics-gauge-toy-v9/README.md) | 动力学定帧 v9：共识不能替代可信参考（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v8](../../../experiments/2026-12-15_dynamics-gauge-toy-v8/README.md) | 动力学定帧 v8：多步/跨模态残差抬升小故障检测（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v7](../../../experiments/2026-12-15_dynamics-gauge-toy-v7/README.md) | 动力学定帧 v7：观测噪声下的可靠性门控 ROC（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v6](../../../experiments/2026-12-15_dynamics-gauge-toy-v6/README.md) | 动力学定帧 v6：用动力学残差做可靠性门控（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v5](../../../experiments/2026-12-15_dynamics-gauge-toy-v5/README.md) | 动力学定帧 v5：共享主干是故障传播路径（DEV §2.2.124） | — | [Encoder/主干](encoder-trunk-pooling.md) |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v4](../../../experiments/2026-12-15_dynamics-gauge-toy-v4/README.md) | 动力学定帧 v4：故障隔离与共享统计污染（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v32](../../../experiments/2026-12-15_dynamics-gauge-toy-v32/README.md) | G4/v32：把校准出的 f_max 接进 v30 闭环——相关故障下哪种口径还成立（DEV §2.2.124.2） | — | [数据/评测](data-eval-protocol.md) |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v31](../../../experiments/2026-12-15_dynamics-gauge-toy-v31/README.md) | G4/v31：认证多数需要多少校准与多少参考？（DEV §2.2.124.2） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v30](../../../experiments/2026-12-15_dynamics-gauge-toy-v30/README.md) | G4/v30：参考认证 → 多数决策 → 反馈门控 → 闭环的端到端组合（DEV §2.2.124.2–.3） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v3](../../../experiments/2026-12-15_dynamics-gauge-toy-v3/README.md) | 动力学定帧 v3：部分重合只在共享子空间定帧（DEV §2.2.123/§2.2.141） | 状态 $s=(s_1,s_2,p)\in\mathbb R^3$：共享 2D + 私有 1D。 | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v29](../../../experiments/2026-12-15_dynamics-gauge-toy-v29/README.md) | G3/v29：内容故障与帧故障在深层 attention 中的增长（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v28](../../../experiments/2026-12-15_dynamics-gauge-toy-v28/README.md) | 门控闭环 v28：非等距帧误差、带噪偏置与稳健门控（DEV §2.2.124.3） | — | [反塌缩/几何](anticollapse-geometry.md) |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v27](../../../experiments/2026-12-15_dynamics-gauge-toy-v27/README.md) | 门控闭环 v27：失帧塌缩、偏置稳态与每步判据（DEV §2.2.124.3） | — | [反塌缩/几何](anticollapse-geometry.md) |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v26](../../../experiments/2026-12-15_dynamics-gauge-toy-v26/README.md) | G3/v26：多头部分掩码泄漏与 3 层隔离地板（DEV §2.2.124） | — | [数据/评测](data-eval-protocol.md) |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v25](../../../experiments/2026-12-15_dynamics-gauge-toy-v25/README.md) | G3/v25：深层 attention 的故障泄漏、门控放置与 sensitivity 估计器（DEV §2.2.124） | — | [数据/评测](data-eval-protocol.md) |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v24](../../../experiments/2026-12-15_dynamics-gauge-toy-v24/README.md) | G3/v24：impact 阈值剂量（κ×prior）在 10°/45°/180° 的联合表现（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v23](../../../experiments/2026-12-15_dynamics-gauge-toy-v23/README.md) | G3/v23：impact-aware 门控——敏感度 × 残差（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v22](../../../experiments/2026-12-15_dynamics-gauge-toy-v22/README.md) | G3/v22：小故障（10°）下端到端门控是否仍然值得？（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v21](../../../experiments/2026-12-15_dynamics-gauge-toy-v21/README.md) | G3/v21：残差可靠性分数 + attention 门控的端到端整合（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v20](../../../experiments/2026-12-15_dynamics-gauge-toy-v20/README.md) | 动力学定帧 v20：树深、数据预算与噪声（DEV §2.2.141 / G2 扩展） | — | [数据/评测](data-eval-protocol.md)、[训练/优化](training-optimizer.md) |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v2](../../../experiments/2026-12-15_dynamics-gauge-toy-v2/README.md) | 动力学定帧 v2：三模态、噪声、多步 rollout、非线性 F（DEV §2.2.123） | 状态 $s\in\mathbb R^2$；线性部分 $A=0.9R(12.5^\circ)$、$B=I$（2D 动作，$(A,B)$ 可控）。 | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v19](../../../experiments/2026-12-15_dynamics-gauge-toy-v19/README.md) | 动力学定帧 v19：三模态 partial overlap + 树/森林（DEV §2.2.141 / G2） | 状态 = 共享 2D + 私有 1D； | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v18](../../../experiments/2026-12-15_dynamics-gauge-toy-v18/README.md) | 动力学定帧 v18：无标签阈值（Otsu / clean 分位数）vs 有监督代价最优（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v17](../../../experiments/2026-12-15_dynamics-gauge-toy-v17/README.md) | 动力学定帧 v17：分布漂移下的门控阈值重校准（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v16](../../../experiments/2026-12-15_dynamics-gauge-toy-v16/README.md) | 动力学定帧 v16：门控阈值的 held-out 校准（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v15](../../../experiments/2026-12-15_dynamics-gauge-toy-v15/README.md) | 动力学定帧 v15：残差 ROC × 门控代价 → 最优阈值（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v14](../../../experiments/2026-12-15_dynamics-gauge-toy-v14/README.md) | 动力学定帧 v14：把可靠性分数接进 attention 门控（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v13](../../../experiments/2026-12-15_dynamics-gauge-toy-v13/README.md) | 动力学定帧 v13：共享 attention 主干的 route isolation 与补偿代价（DEV §2.2.124） | — | [Encoder/主干](encoder-trunk-pooling.md) |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v12](../../../experiments/2026-12-15_dynamics-gauge-toy-v12/README.md) | 动力学定帧 v12：参考失效相关性下的多数投票（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v11](../../../experiments/2026-12-15_dynamics-gauge-toy-v11/README.md) | 动力学定帧 v11：第三参考、多数投票与共模失效（DEV §2.2.124） | — | [反塌缩/几何](anticollapse-geometry.md) |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v10](../../../experiments/2026-12-15_dynamics-gauge-toy-v10/README.md) | 动力学定帧 v10：双参考、二对二僵局与参考漂移（DEV §2.2.124） | — | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy](../../../experiments/2026-12-15_dynamics-gauge-toy/README.md) | 动力学定帧的最小 CPU 验证（DEV §2.2.123） | 状态 $s\in\mathbb R^2$，真实动力学 $s'=As+Ba$；模态 1 观测 $z_1=s$，模态 2 观测 $z_2=R_0s$，$R_0=R(40^\circ)$。 | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-module](../../../experiments/2026-12-15_dynamics-gauge-module/README.md) | G1：ActionConditionedTransition 参考实现与冒烟（DEV §2.2.123） | — | [训练/优化](training-optimizer.md) |
| 2026-12-15 | [C533](../../../experiments/2026-12-15_c533-content-word-head-v3-power/README.md) | C533 内容词辅助头 900 步功效补足：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 796 < 800 的密度子门，差 4 行 / 0.5%）——机制读数首次同时出现"G1 的 top-1 与 AP 双双高于置换上界、但 CI 下限仍未过多数类"和"G2 两窗 δ 点估计首次转正、但 CI 仍含 0"，按预注册仍不判机制 | [Decoder 源消费](decoder-source.md)、[损失目标](loss-objective.md)、[读出/探针](readout-probe.md)、[Decoder 输出](decoder-output-head.md) |
| 2026-12-15 | `2026-12-15_c532-content-word-head-v3-power` | c532 content word head v3 power | — | [Decoder 源消费](decoder-source.md) |
| 2026-12-15 | [C466](../../../experiments/2026-12-15_c466-caption-consensus-target/README.md) | C466：caption 共识中心性是共模信号，不是图像实例选择信号（只读） | 裁决：停止 reliability/consensus-weighted caption 训练方向。 两个学生窗口的“中心性→own-image cos”关联都显著为正，长度调整后仍正；但图像→scene MRR 相对统一均值的变化为 −.0027～+.0012（w1）和 −.0002～+.0006（w2），CI 全跨 0，远低于预注册 +.01… | [反塌缩/几何](anticollapse-geometry.md) |
| 2026-12-15 | `2026-12-15_c465-caption-consensus-target` | c465 caption consensus target | — | — |
| 2026-12-15 | [C444](../../../experiments/2026-12-15_c444-raw-z-frame-transfer/README.md) | C444：raw-Z 固定帧迁移与 sharedPCA256 教师语义确认 | 状态：原始 confirmation216 已完成：P1/P2 通过（教师 sharedPCA256 颜色 .580，类别轴 p=.0375/精确 .0417）；C444-E 为另一 split 的不确定复核；没有学生训练 | — |
| 2026-12-14 | [2026-12-14_m3-teacher-readout-ceiling](../../../experiments/2026-12-14_m3-teacher-readout-ceiling/README.md) | 教师读出上限：共用教师适配器为何不能定帧（只读诊断，无训练、无 GPU） | — | [读出/探针](readout-probe.md)、[Encoder/主干](encoder-trunk-pooling.md) |
| 2026-12-14 | [2026-12-14_gauge-synthetic-probe](../../../experiments/2026-12-14_gauge-synthetic-probe/README.md) | 定帧机制的合成探针：为什么 InfoNCE 不行、居中的强配对对齐才行 | — | [损失目标](loss-objective.md)、[读出/探针](readout-probe.md) |
| 2026-12-14 | [2026-12-14_gauge-shared-head-100](../../../experiments/2026-12-14_gauge-shared-head-100/README.md) | 定帧对照：共用线性对比头 vs 逐模态线性对比头（100 步，预注册，排队） | 状态：已预注册、排队（与 C393 串联在同一 westb4090 租约上，C393 成功后立即跑） | [损失目标](loss-objective.md) |
| 2026-12-14 | [2026-12-14_gauge-instance-ceiling](../../../experiments/2026-12-14_gauge-instance-ceiling/README.md) | 定帧的实例级天花板：正交 R 把词级 AP 拿走 92%，但实例 top1 仍 ≤0.68% | — | [反塌缩/几何](anticollapse-geometry.md) |
| 2026-12-14 | [2026-12-14_cpd-shared-teacher-frame-100](../../../experiments/2026-12-14_cpd-shared-teacher-frame-100/README.md) | 共用教师帧（CPD shared）：把两模态拉进同一坐标的语义版定帧（预注册，排队） | 状态：已预注册、排队（westb 由 GAUGE1/C393 链占用后接入；不抢他人租约） | [损失目标](loss-objective.md) |
| 2026-12-14 | [C403](../../../experiments/2026-12-14_c403-reliability-cka-audit/README.md) | C403 重复观测 CKA 可靠性审计：单 caption 显著低估，去共模后绝对对齐仍弱 | 裁决：测量层面部分 reopen；不推翻 C249 的检索/ridge/decoder 结论，不提出新训练损失 | [语义对齐](alignment-coordinate.md)、[反塌缩/几何](anticollapse-geometry.md)、[数据/评测](data-eval-protocol.md) |
| 2026-12-14 | `2026-12-14_c402-reliability-cka-audit` | c402 reliability cka audit | — | [数据/评测](data-eval-protocol.md) |
| 2026-12-14 | [C379](../../../experiments/2026-12-14_c379-shape-certificate/README.md) | C379 词宽度证书（预注册 + opt-in 实现）：用逐词 κ 上限约束对齐形状，未训练 | 状态：Lean 已过 + opt-in 实现 + CPU 冒烟通过；无训练、无默认变更 | [语义对齐](alignment-coordinate.md)、[Encoder/主干](encoder-trunk-pooling.md) |
| 2026-12-12 | [C233](../../../experiments/2026-12-12_c233-dual-multicaption-agreement/README.md) | C233 五句均值目标下的双预测：语义自预测改善，共同配对仍弱 | 裁决：否定“C230 双预测只有 3–6% 主要是单句措辞噪声”的解释。图像 self→mean 明显改善，但 image↔text 双预测 top1/MRR 没有稳定提升；预测余弦上升也未转化为唯一配对。不应仅凭 C231 的均值 ridge 线索启动多句训练损失。 | [语义对齐](alignment-coordinate.md)、[数据/评测](data-eval-protocol.md) |
| 2026-12-12 | [C214](../../../experiments/2026-12-12_c214-scratch-default-anticollapse/README.md) | C214 从零恢复默认反塌缩包：部分幅度改善，秩与身份未恢复 | 状态：训练/事件/cfg/探针完成；未达到预注册健康成功条件，不扩步、不扫权重、不转默认。 | [反塌缩/几何](anticollapse-geometry.md)、[读出/探针](readout-probe.md) |
| 2026-12-12 | [C208](../../../experiments/2026-12-12_c208-default-infonce-bank/README.md) | C208 默认学生 Z InfoNCE + FIFO bank：配置启用与 100 步验证 | 裁决：实现/运行通过；对齐效果未通过。 损失与 bank 正常激活，但两窗口 pooled 直接检索接近随机，all-mask CE/source 没有稳定改善，token 无 dead。不扩到 200/300 步、不扫权重/队列/温度。默认值按用户决定保留，但不得表述为“已证明有效的对齐机制”。 | [记忆/矩](memory-moments.md)、[损失目标](loss-objective.md) |
| 2026-12-09 | [C139](../../../experiments/2026-12-09_c139-spectral-pac-ungate/README.md) | C139：token_spectral 与 PAC 模态门控解耦的百步 A/B | — | [反塌缩/几何](anticollapse-geometry.md)、[损失目标](loss-objective.md) |
| 2026-12-08 | [C50](../../../experiments/2026-12-08_c50-loss-attribution/README.md) | C50 损失归因与 PAC 目标门控审计：只修报表和文本锚定特例，不改变默认训练轨迹 | 裁决：保留修正。不据此声称配对、反塌缩、收敛或单卡性能改善。 默认 anchor_modality=image 的历史 total/梯度不因本次映射修复改变；CF 的重复门控只影响 detached 归因表，不影响 total/梯度。 | [损失目标](loss-objective.md)、[动力学/Flow](dynamics-flow-action.md)、[数据/评测](data-eval-protocol.md) |
