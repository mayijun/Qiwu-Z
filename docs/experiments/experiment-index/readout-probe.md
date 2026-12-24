# 读出、线性探针与检索/语义测量

> **关注问题**：表示如何读出与测量：线性/岭回归/非线性探针、readout/head-only、检索（i2t/t2i/MRR/top1/候选 CE）、语义/属性/词义/颜色探针、CCA/身份可读性、探针协议与指标审计。
> **相关方向**：[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[Encoder、主干与池化/序列结构](encoder-trunk-pooling.md)、[语义对齐、坐标帧与跨模态对应](alignment-coordinate.md)、[数据、评测与实验协议审计](data-eval-protocol.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **85** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-22 | [C857](../../../experiments/2026-12-22_c857-cdnrd-stage2-optin-smoke/README.md) | §2.2.281 CD-NRD 阶段 2 opt-in 实现 + CPU 269 passed + GPU 1-step smoke（条件 dropout/donor swap/风险 EMA） | `smoke PASS 35/35`：默认 weight=0 旧路径不变；条件 `[j,empty,o,o]`、swap `2/2/0`、risk/donor/rta `4/4/4`、loss 3.54417、738 梯度张量有限、peak 6277 MB；初始 W_o=0 致 g_o=iota=0 非效果；远程清理/L0937 释放 | [损失目标](loss-objective.md) |
| 2026-12-22 | [C855](../../../experiments/2026-12-22_c855-cdnrd-stage1-probe/README.md) | §2.2.281 CD-NRD 条件投影 OOF ridge 探针（o/m/j、嵌套 l25/l50/l75、bootstrap 500） | `probe_pass_cdnrd_stage1`：G0–G3 61/61 PASS；l50 rho_m `.279/.142`、rho_j `.321/.214`、g_o `.238/.184`；交互 iota image `-.2168`/text `-.1119` 显著负；未实现/不改默认 | [损失目标](loss-objective.md)、[数据/评测](data-eval-protocol.md) |
| 2026-12-21 | [C813](../../../experiments/2026-12-21_c813-pg-fiber-joint-probe/README.md) | C813 冻结特征 PG-fiber 联合探针：KRR-q、CCA 残差、JS/FCL/DO 候选、图像簇 bootstrap 与 M1–M6 门 | `pg_fiber_all_candidates_negative`：margin 信号存在但泄漏/残差/稳健性门失败；仅 PG-DO M5 Frobenius 绑定通过 | [损失目标][]、[数据/评测][] |
| 2026-12-20 | [C769b](../../../experiments/2026-12-20_c769b-semantic-fail-decomposition/README.md) | C769b C769 semantic_fail 只读分解（fresh-stream text PR vs cap val top1） | `decomposition_confirmed`：G0–G2 全 PASS；text PR 下降为 fresh-stream 共享，val top1 下降 cap/step 特定（eval `.6460≥.6401`）；教师对齐改善 | [语义对齐][]、[数据/评测][] |
| 2026-12-20 | [C769](../../../experiments/2026-12-20_c769-train-cap-long-horizon-initpatch-freshstream/README.md) | C769 训练期硬 cap 1.95 + init patch + fresh stream 长程（CG-C 检验） | `semantic_fail`：G0/G1/G2/G3/G4/G5 PASS，仅 G1 NI vs C753 FAIL（val top1 `.68066<.6821`、`pr_txt 43.233<43.7`；eval `pr_txt 47.536<48.9`）；CG-C 未满足 | [Decoder 源消费][]、[数据/评测][]、[反塌缩/几何][] |
| 2026-12-20 | [C767](../../../experiments/2026-12-20_c767-resume-stream-offset-control/README.md) | C767 续训数据流偏移对照（C753 step1800→2100 无 cap + fresh stream skip 2400） | `stream_offset_removes_ce_drift`（G0/G4 PASS）：fresh stream 移除 C757 CE drift（own CE 低于 C753）；G5 无 cap FAIL；G1 NI 仅 text PR FAIL | [Decoder 源消费][]、[Decoder 输出][]、[数据/评测][] |
| 2026-12-20 | [C760](../../../experiments/2026-12-20_c760-ce-drift-attribution/README.md) | C760 C753→C757 natural96 CE drift 归因（只读模块替换+温度校准） | 预注册 `representation_side_drift`（G0 PASS）：decoder blocks 替换恢复 100/96%、温度校准仅恢复 20.2%；实质 decoder-block readout 漂移 | [Decoder 源消费][]、[Decoder 输出][]、[数据/评测][] |
| 2026-12-20 | [C761](../../../experiments/2026-12-20_c761-b1-estimability-boundary/README.md) | C761 B=1 反塌缩可估计性边界本地只读诊断（冻结 C749 val512 text_z） | `boundary_confirmed_local`：G0–G6 全 PASS；逐样本秩 `≤L−1<d`、`full_gauss` 均值 `1.1071` vs 地板 `0.9258`、`L_r` 均值 `2.5693`、一阶差分 `0.0`（float64 二次项相对误差 `8.2e-8`）、MMD² 原点严格极小、EMA `max_lag .6774≤2.0` | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-20 | [C758](../../../experiments/2026-12-20_c758-inference-cap-c753/README.md) | C758 C753 step1800 权重推断硬 cap 1.95 | `inference_cap_health_restored_semantic_preserved_pass`：全门 PASS；G5 `.374`、语义同 C753、G4 own CE `5.167/5.585`、source ΔCE `.460/.404` | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C757](../../../experiments/2026-12-20_c757-no-cap-continuation-control/README.md) | C757 C753→step2100 无 cap 续训对照 | `continuation_only_ce_drift`：G0/G1/G6/G2/G3 PASS；G4 natural own CE `5.275/5.765` 与 C755/C756 几乎一致 → CE 代价来自续训本身非 cap；G5 如预期 `.526` FAIL | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C756](../../../experiments/2026-12-20_c756-soft-msg-cap-s2100/README.md) | C756 C753→step2100 保序软饱和消息 cap（rho=1.95 soft） | `soft_cap_health_fail`：G5 恢复 `.304`、语义非劣（val `.6963`/eval `.6475`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.107/+.161`（与 C755 硬 cap 近似）；source ΔCE `.551/.489` | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C755](../../../experiments/2026-12-20_c755-relative-msg-cap-s2100/README.md) | C755 C753→step2100 相对消息 cap（rho=1.95 hard） | `relative_cap_health_fail`：G5 恢复 `.374`、语义非劣（val `.6973`/eval `.6470`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.104/+.156`；source ΔCE 升至 `.570/.510` | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C754](../../../experiments/2026-12-20_c754-g5-msg-scale-counterfactual/README.md) | C754 C753 ckpt 推断时 cross-attn 消息尺度反事实（只读） | `msg_scale_benign_at_040`：s=.87 `msg/h .4605→.4007`，own/natural CE 略降、`Δno-cross` +6.9%；s=0 natural CE +.12；66.4% >.40；不改 C753 裁决 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-20 | [C753](../../../experiments/2026-12-20_c753-semantic-long-horizon-train28k/README.md) | C753 长步 horizon（train28k 不重叠） | `semantic_long_horizon_health_fail`：G0/G1/G6/G2–G4 PASS，G5 仅 `msg/h .461>.40` FAIL；val512 centered `.6387→.7021`、eval1024 `.5635→.6401`，对 g cos `.909/.958`/`.916/.961`，source ΔCE `.529/.467`；29k/val1k 重叠审计修正 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-20 | [C752](../../../experiments/2026-12-20_c752-zout-buffer-trajectory-diagnostic/README.md) | C752 z_output_center buffer 轨迹仪表化诊断（C749 step600 续训 50 步记录 m_t/μ_t） | COMPLETED（仪表化诊断，无模型门）— 预注册 `noise_dominated`/`no_predictor_gain`；事后慢方向：残余沿 u 在 ~5–10 步衰减（fast transient），非慢漂移；mode probe 排除 train/eval/bf16 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C750](../../../experiments/2026-12-19_c750-zmean-residual-decomposition/README.md) | C750 eval 残余均值只读分解（C749 step600 seed44；`r_eval=A+B+C`） | COMPLETED（只读，无门）— `lag_dominant`：image val512 `proj_C .916`、‖C‖ 1.466、‖A‖ .636、‖B‖ .039；text `proj_C .991`、‖C‖ 1.680；有序/打乱与 flip 非主项；‖C‖≈3.0–3.1× EMA 预测 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C751](../../../experiments/2026-12-19_c751-dynamic-prototype-frozen/README.md) | C751 无固定 K 动态原型辅助目标（C747 冻结特征，严格不重叠 fit 986/eval 512，3 seeds×300） | `dynamic_proto_collapse_fail`（G0/G2 PASS、G1 FAIL：dead `.4849`、max share `.1094`、entropy `.7521`、m_final `51.3`；continuous raw `.1898` vs dynamic `.1823`） | [反塌缩/几何][]、[损失目标][] |
| 2026-12-19 | [C745](../../../experiments/2026-12-19_c745-native-z-readonly-diagnostic/README.md) | C745 原生 Z 语义/反塌缩只读诊断（共模、分层、保护帧/后验帧、教师上限） | COMPLETED（只读，无门）— c626/p0h/bridge 共模承载 raw 余弦且内容项 .000–.002；C696 centered_pure .138–.142、centered−raw +.2334/+.2505；W_raw(frontend) .56/.76 vs 原生近 chance；native centered .498/.586 低于教师 JL-LN .675/.724；train 均值迁移 val512 .5820≈.5859 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C742](../../../experiments/2026-12-19_c742-prototype-auxiliary-smallbatch/README.md) | C742 B=1 跨 step 队列 Sinkhorn 均衡 prototype 辅助目标（冻结 c626 特征 + 投影头，3 seeds×300） | 裁决：`prototype_balanced_collapse_fail`（G0/G2/G3 PASS、G1 FAIL：dead `.9661`、entropy `.2099`、max share `.5938`；naive 复现 `.9102/.1540`；Sinkhorn 列和均衡但目标推平后学生 argmax usage 仍塌） | [反塌缩/几何][]、[损失目标][] |
| 2026-12-19 | [C711](../../../experiments/2026-12-19_c711-sap-heldout-fullgate-protocol/README.md) | C711 SAP step600 三 seed 独立 held-out 全门评测与 native/后验帧分离 | 状态：COMPLETED（只读）—— `heldout_step600_fullgate_pass`；native Z 独立过 H1，后验教师帧（g_jl_ln/hybrid）单列不参与门；ICB 双向 matched `1.375–1.455`、pooled centered PR/d `.128–.145`、mean-dominance `.045–.047` | [Decoder 源消费][]、[语义对齐][]、[反塌缩/几何][]、[数据/评测][] |
| 2026-12-19 | [C701](../../../experiments/2026-12-19_c701-c687-residual-msa-decompose/README.md) | C701 C687 残差几何差距分解只读诊断 | 完成；flattened `.5693`、per-token `.254`（非局部化）；JEPA 对角敏感度 `1.04–1.32×` DINO；差距为分布式各向异性；详见 README | [反塌缩/几何](./anticollapse-geometry.md)、[Encoder/主干](./encoder-trunk-pooling.md) |
| 2026-12-19 | [C694](../../../experiments/2026-12-19_c694-c693-qk-aware-path-split/README.md) | C694 C693 qk-aware decoder path split（cosine coverage + raw msg/gate） | 状态：COMPLETED（只读诊断）—— `probe_artifact_high_coverage`：实际 cosine keys `238.87/256`、熵 `.9873`；msg/h `.5192`、raw msg/h `2.5438`、Δno_cross_attn `−.2881` | [Decoder 源消费](./decoder-source.md) |
| 2026-12-19 | [C692](../../../experiments/2026-12-19_c692-decoder-message-anatomy/README.md) | C692 C683/C684 decoder message anatomy & pathway split（256 eval 样本只读） | 状态：COMPLETED（只读诊断）—— `c640_like_high_msg_low_cover` + `message_growth`：C684 msg/h `.9926`、熵 `.0541`、有效 key `1.62`、Δno_cross_attn `−.7940`；C683 `.5816`/`.3099`/`8.46`/`−.2962` | [Decoder 源消费](./decoder-source.md) |
| 2026-12-19 | [C691](../../../experiments/2026-12-18_c691-source-message-scale-diag/README.md) | C691 C684 decoder cross-attn message-scale 只读诊断（α∈{0,.25,.5,.75,1}） | 状态：COMPLETED（只读诊断）—— `message_gain_cause`：α 1→0 own CE `6.5192→5.7245`、ΔCE std `1.4805→.0359`、top1 `.1133→.1416`；α=0 源效应消失且 own CE 低于 C683 | [Decoder 源消费](./decoder-source.md) |
| 2026-12-19 | [C690](../../../experiments/2026-12-18_c690-source-calibration-diag/README.md) | C690 C683/C684 decoder source calibration & train/eval 只读诊断（6×512 probes） | 状态：COMPLETED（只读诊断）—— `global_calibration_drift` + `window_robust` 支持；`train_eval_overfit_gap` 不可检验（manifest eval 前 512 = train 前 512 内容） | [Decoder 源消费](./decoder-source.md) |
| 2026-12-19 | [C688](../../../experiments/2026-12-18_c688-dense-patch-pooled-skip/README.md) | C688 S1 pooled dense-token skip-readout（raw dense，seeds 42/43）obs/VQ 探针 | 完成；主机制门 FAIL（obs zero −1.39%/+3.59%、pred 1/1、total 859/795 与 854/822；VQ health PASS）；零初始化 + 1 policy epoch 不足；详见 README | [Encoder/主干](./encoder-trunk-pooling.md)、[训练/优化](./training-optimizer.md) |
| 2026-12-18 | [C687](../../../experiments/2026-12-18_c687-c685-residual-msa/README.md) | C687 冻结 dense-patch 残差 MSA spectral-ratio 只读诊断 | 完成；residual vs DINOv2 `.5694` vs null `.2291`（diff `+.3403`）；raw≈residual；共模近状态不变、残差空间才是几何载体；详见 README | [反塌缩/几何](./anticollapse-geometry.md)、[Encoder/主干](./encoder-trunk-pooling.md) |
| 2026-12-18 | [C686](../../../experiments/2026-12-18_c686-dense-patch-prefit-vq/README.md) | C686 dense patch prefit-VQ + 2 policy epochs（paired seeds 42/43）obs 条件化与 VQ 健康探针 | 完成；short-gate 机制门 PASS（obs zero +522.72%/+125.86%、pred argmax used 16/13 与 9/6、target VQ 16/16、256/256 combos）；coverage 独立报告；详见 README | [Encoder/主干](./encoder-trunk-pooling.md)、[训练/优化](./training-optimizer.md) |
| 2026-12-18 | [C685](../../../experiments/2026-12-18_c685-dense-patch-ckpt-diag/README.md) | C685 dense patch final-ckpt 只读诊断：VQ code usage / loss gap / obs 条件化探针 | 完成（只读）；VQ 健康、无过拟合；residual seed42 完成 obs 相变（+129.55%）、seed43 中间（+46.08%）、其余≈0%；详见 README | [Encoder/主干](./encoder-trunk-pooling.md)、[训练/优化](./training-optimizer.md) |
| 2026-12-18 | [C682](../../../experiments/2026-12-18_c682-p5-dino-vs-z-probe/README.md) | C682 P5：官方 DINOv2 ViT-S/14 patch token 与冻结 JEPA dense Z 同协议线性空间/动作探针对照 | 完成；判定 `linear_parity`（均差 <0.05）；详见 README | [Encoder/主干](./encoder-trunk-pooling.md) |
| 2026-12-18 | [C674](../../../experiments/2026-12-18_c674-p0-dense-spatial-probe/README.md) | C674 P0：逐层 dense 空间信息只读诊断（Push-T × 本架构 Z，5 taps，线性状态探针… | 完成（只读） | [Encoder/主干][]、[反塌缩/几何][] |
| 2026-12-17 | [C651](../../../experiments/2026-12-17_c651-sync-readout-rotation/README.md) | C651：W_raw 保护读出与坐标同步旋转（ridge/CCA × sync_readout） | 裁决：按预注册 no_effect——“C632 崩坏不是同步缺失单独导致” | [语义对齐][] |
| 2026-12-17 | [C627](../../../experiments/2026-12-17_c627-protected-head-freeze-seed43/README.md) | C627 冻结保护 head 行 seed43 复现——G4 原始语义检索与 G6 种子不变性精确复现；G3… | 状态：COMPLETED | [语义对齐][] |
| 2026-12-17 | [C623](../../../experiments/2026-12-17_c623-protected-head-freeze/README.md) | C623 冻结保护 head 行/bias——G0–G5 全 PASS（保护坐标 raw 语义检索… | 状态：COMPLETED | [语义对齐][] |
| 2026-12-17 | [C617](../../../experiments/2026-12-17_c617-natural-crosstn-seed43/README.md) | C617 C616 固定 gate 配方 seed43 复现（128 主样本源探针） | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-17 | [C601](../../../experiments/2026-12-17_c601-natural-head-probe/README.md) | C601 自然 caption 只读探针：hidden 源差异衰减到 .0056，闭式词表头也不改善源依赖 | 状态：COMPLETED（westb4090/L0728，raw/probe.json，已释放租约） | [Decoder 输出][] |
| 2026-12-17 | [C599](../../../experiments/2026-12-17_c599-cloze-head-rawridge/README.md) | C599 输出头标定的原空间中心化岭回归（C598 续）：去掉逐维标准化的 1/sd 放大 | 状态：COMPLETED | [归一化/尺度][]、[Decoder 输出][] |
| 2026-12-17 | [C598](../../../experiments/2026-12-17_c598-cloze-head-holdtemp/README.md) | C598 输出头标定的真留出温度校准（C597 续）：在不交 train 留出集联合选 λ 与 τ | 状态：COMPLETED | [归一化/尺度][]、[Decoder 输出][] |
| 2026-12-17 | [C597](../../../experiments/2026-12-17_c597-cloze-head-augcal/README.md) | C597 输出头标定的增强分布匹配（C596 续）：标定/重标定包含水平翻转副本 | 状态：COMPLETED | [Decoder 输出][] |
| 2026-12-17 | [C596](../../../experiments/2026-12-17_c596-cloze-head-cv/README.md) | C596 输出头标定的真留出岭正则选择（C595 续）：取消温度、按留出 CE 选 λ | 状态：COMPLETED | [归一化/尺度][]、[损失目标][]、[Decoder 输出][] |
| 2026-12-17 | [C595](../../../experiments/2026-12-17_c595-cloze-head-temp/README.md) | C595 文本输出头标定的温度校准（C594 续）：控制 logit 尺度并检验训练健康 | 状态：COMPLETED | [归一化/尺度][]、[Decoder 输出][] |
| 2026-12-17 | [C594](../../../experiments/2026-12-17_c594-cloze-head-recalibrated/README.md) | C594 周期性文本输出头重标定（C593b 续）：跟踪 decoder hidden 漂移… | 状态：COMPLETED | [Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-17 | [C593](../../../experiments/2026-12-17_c593-cloze-head-calibrated/README.md) | C593 文本输出头监督帧标定（C589 固定词表 cloze）：把 decoder hidden… | 状态：COMPLETED（C593 首轮 freeze 名单漏… | [语义对齐][]、[Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-17 | [C592](../../../experiments/2026-12-17_c592-cloze-stage-probe/README.md) | C592 固定词表 cloze 分级线性探针：源类别信息在输出头处断崖 | 状态：COMPLETED（westb4090/L0719… | [Decoder 输出][] |
| 2026-12-17 | [C591](../../../experiments/2026-12-17_c591-cloze-source-residual-train/README.md) | C591 可训练源条件 logit 残差（C590 对照：ridge_frozen →… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-16 | [2026-12-16_z-readability-toy](../../../experiments/2026-12-16_z-readability-toy/README.md) | 合成 toy：瓶颈之后"内容还能不能线性读出"，取决于目标里有没有可读性 | 状态：完成（探索性，单 seed；seed 1 复算因本机负载过高未完成，不作为证据） | — |
| 2026-12-16 | [2026-12-16_g5-readout-transfer-v118](../../../experiments/2026-12-16_g5-readout-transfer-v118/README.md) | G5/v118：拟合读出的跨 ckpt 可移植性——失配几乎全在均值 | — | [多模态接入][]、[训练/优化][] |
| 2026-12-16 | [2026-12-16_g4-promotion-cost-v107](../../../experiments/2026-12-16_g4-promotion-cost-v107/README.md) | G4/v107：提升的读出迁移代价——陈旧读出、共享读出与重拟合 | — | [记忆/矩][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g4-correspondence-power-v104](../../../experiments/2026-12-16_g4-correspondence-power-v104/README.md) | G4/v104：对应型证据的功效曲线——min_pairs 从设计值变成标定值 | — | [多模态接入][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g4-correspondence-gate-v103](../../../experiments/2026-12-16_g4-correspondence-gate-v103/README.md) | G4/v103：语义新模态的对应型接入证据——置换零标定 + 协议实现 | — | [多模态接入][]、[数据/评测][] |
| 2026-12-16 | [2026-12-16_g3-self-calibrated-tau-v126](../../../experiments/2026-12-16_g3-self-calibrated-tau-v126/README.md) | G3/v126：二段阈值能否自校准——批次内双峰 vs 供体标定分位 | — | — |
| 2026-12-16 | [2026-12-16_g3-real-mask-calibration-v120](../../../experiments/2026-12-16_g3-real-mask-calibration-v120/README.md) | G3/v120：真实特征上的行级残差门控——检出、代价与阈值标定 | 结论在真实特征上的第一次复核 | [Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g3-frame-identification-v124](../../../experiments/2026-12-16_g3-frame-identification-v124/README.md) | G3/v124：逐行帧识别与读出路由——有帧库时无标签定位「这一行来自另一帧」 | — | [语义对齐][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g3-four-readout-sides-v129](../../../experiments/2026-12-16_g3-four-readout-sides-v129/README.md) | G3/v129：双侧漂移的帧识别——四读出判「哪一侧陈旧」 | — | [记忆/矩][] |
| 2026-12-16 | [2026-12-16_g3-drift-axis-calibration-v128](../../../experiments/2026-12-16_g3-drift-axis-calibration-v128/README.md) | G3/v128：θ_high 随漂移幅度的标定曲线（特征插值轴） | — | — |
| 2026-12-16 | [2026-12-16_g3-both-retrieval-directions-v131](../../../experiments/2026-12-16_g3-both-retrieval-directions-v131/README.md) | G3/v131：路由收益是否方向对称——i2t 与 t2i 双口径 | — | [多模态接入][]、[数据/评测][] |
| 2026-12-16 | [2026-12-16_g2-token-pair-probe-v93](../../../experiments/2026-12-16_g2-token-pair-probe-v93/README.md) | G2/v93：token 级配对也认证不了帧，但揭示了"线性信号在、帧不在"（真实特征，只读） | — | [Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g2-tap-frame-v101](../../../experiments/2026-12-16_g2-tap-frame-v101/README.md) | G2/v101：有对应、但没有帧——同一个估计器在四个读出位置上都说"没有正交帧"（真实特征，只读） | — | [语义对齐][]、[反塌缩/几何][]、[数据/评测][] |
| 2026-12-16 | [2026-12-16_g2-real-feature-probe-v90](../../../experiments/2026-12-16_g2-real-feature-probe-v90/README.md) | G2/v90：真实 checkpoint 图文特征上的帧估计——生产门直接拒绝（DEV §2.2.124.5） | — | [多模态接入][]、[训练/优化][] |
| 2026-12-16 | [2026-12-16_g2-real-cca-probe-v91](../../../experiments/2026-12-16_g2-real-cca-probe-v91/README.md) | G2/v91：CCA / 岭桥共享子空间里也没有可认证的正交帧（真实特征，只读） | — | [语义对齐][]、[反塌缩/几何][]、[多模态接入][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g2-layer-probe-v92](../../../experiments/2026-12-16_g2-layer-probe-v92/README.md) | G2/v92：换表示层救不回线性对应——瓶颈是配对内容而非空间（真实特征，只读） | — | — |
| 2026-12-16 | [2026-12-16_frame-calibration-cost](../../../experiments/2026-12-16_frame-calibration-cost/README.md) | 跨模态线性帧的标定成本与稳定性：帧是函数，不是坐标系 | 状态：主链已结算（探索性，单 seed、100–300 步；部分臂有 §6 预注册） | [语义对齐][] |
| 2026-12-16 | [2026-12-16_e2-content-gate-table](../../../experiments/2026-12-16_e2-content-gate-table/README.md) | E2：内容门禁表（内容类型 × 可泛化读数 × null × 同模态天花板） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v62](../../../experiments/2026-12-16_dynamics-gauge-toy-v62/README.md) | G4/v62：恢复通道接成生产策略后，渐进探针的启动代价（DEV §2.2.124.2） | — | [Gauge/故障][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v61](../../../experiments/2026-12-16_dynamics-gauge-toy-v61/README.md) | G4/v61：恢复通道的两笔成本——漂移率标定是 K 次探针，证书重签才是 N* 票（DEV… | — | [Gauge/故障][] |
| 2026-12-16 | [C588](../../../experiments/2026-12-16_c588-source-swap-margin-c585/README.md) | C588 保护帧 Z + append + source-swap margin：强源身份信号下… | 状态：COMPLETED | [Decoder 源消费][]、[损失目标][] |
| 2026-12-16 | [C586](../../../experiments/2026-12-16_c586-decoder-source-gate-c585/README.md) | C586 decoder 源消费门（C585 保护帧 Z 上）：100 步复现 + 只读… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-16 | [C585](../../../experiments/2026-12-16_c585-supervised-content-coordinate-16k-100/README.md) | C585 监督内容坐标保护（16k 标定）：同一线性帧 + protect，标定行数 4096→16384 | 状态：COMPLETED（100 步，EXIT=0，2026-12-16 23:23 导出） | [语义对齐][] |
| 2026-12-16 | [C573](../../../experiments/2026-12-16_c573-snc-count-v2/README.md) | C573 SNC 计数 v2：增量双 seed 复现（+.71 / +1.19 nat，246 目标… | 状态：机制增量成立、不可转默认 | [Decoder 源消费][] |
| 2026-12-16 | [C561](../../../experiments/2026-12-16_c561-shared-head-nce-100/README.md) | C561 共享适配器 + 队列 InfoNCE：100 步未建立跨模态身份，G1/G2/G4 失败 | 裁决：不延长、不扫 τ/权重/步数 | [记忆/矩][]、[损失目标][]、[Encoder/主干][] |

[语义对齐]: alignment-coordinate.md
[Decoder 源消费]: decoder-source.md
[反塌缩/几何]: anticollapse-geometry.md
[归一化/尺度]: normalization-scaling.md
[记忆/矩]: memory-moments.md
[损失目标]: loss-objective.md
[Encoder/主干]: encoder-trunk-pooling.md
[多模态接入]: multimodal-access-routing.md
[Gauge/故障]: gauge-fault-isolation.md
[动力学/Flow]: dynamics-flow-action.md
[Decoder 输出]: decoder-output-head.md
[数据/评测]: data-eval-protocol.md
[训练/优化]: training-optimizer.md
[区域 Grounding]: region-grounding.md
