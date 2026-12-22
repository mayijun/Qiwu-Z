# 读出、线性探针与检索/语义测量

> **关注问题**：表示如何读出与测量：线性/岭回归/非线性探针、readout/head-only、检索（i2t/t2i/MRR/top1/候选 CE）、语义/属性/词义/颜色探针、CCA/身份可读性、探针协议与指标审计。
> **相关方向**：[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[Encoder、主干与池化/序列结构](encoder-trunk-pooling.md)、[语义对齐、坐标帧与跨模态对应](alignment-coordinate.md)、[数据、评测与实验协议审计](data-eval-protocol.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **235** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-21 | [C812](../../../experiments/2026-12-21_c812-joint-gate-wcrta-longhorizon/README.md) | C812 四臂长程联合门：多 split R² 地板、edited-token 私有 CE、shared 非劣、decoder/source 与反塌缩全套探针 | 联合门 FAIL：G1 绝对 8/8 过（R²_mu val `.8338–.8354`/eval `.9157–.9161`，配对也过）、G2 四臂绝对过（s43 配对 roll 仅进 cap 裁决）、G3 全过；G4 图像 `pr_img` 绝对门两 cap-on 臂失败；G5 cap-on `.359–.365<.40` | [反塌缩/几何][]、[Decoder 源消费][]、[损失目标][] |
| 2026-12-21 | [C819](../../../experiments/2026-12-21_c819-c812-predictable-residual-attribution/README.md) | C819 C812 两臂可预测-残差子空间归因（cross-fitted KRR μ/r、PR/effrank/trace） | 冻结 `mixed_partial_attribution`；8/8 可预测分量保留（PR `.88–.95×`、trace `1.10–1.26×`、R²(μ) `.8338/.9157`），残差 trace `.54–.57×`、private trace `.31–.46×`；edited-token/decoder PASS；G4 全空间门误伤残差收缩 | [反塌缩/几何][]、[损失目标][] |
| 2026-12-21 | [C813](../../../experiments/2026-12-21_c813-pg-fiber-joint-probe/README.md) | C813 冻结特征 PG-fiber 联合探针：KRR-q、CCA 残差、JS/FCL/DO 候选、图像簇 bootstrap 与 M1–M6 门 | `pg_fiber_all_candidates_negative`：margin 信号存在但泄漏/残差/稳健性门失败；仅 PG-DO M5 Frobenius 绑定通过 | [损失目标][]、[数据/评测][] |
| 2026-12-20 | [C769b](../../../experiments/2026-12-20_c769b-semantic-fail-decomposition/README.md) | C769b C769 semantic_fail 只读分解（fresh-stream text PR vs cap val top1） | `decomposition_confirmed`：G0/G1/G2 全 PASS；text PR 下降为 fresh-stream 共享（C769 `43.233/47.536` ≈ C767 `43.249/47.66`，C753 `46.697/51.87`）；val top1 下降 cap/step 特定（`.68066` vs `.7080/.7021`，eval `.6460≥.6401`）；样本级 val 净 `−15/−7`、eval 净 `+8/+4`；教师对齐改善 | [语义对齐][]、[数据/评测][] |
| 2026-12-20 | [C769](../../../experiments/2026-12-20_c769-train-cap-long-horizon-initpatch-freshstream/README.md) | C769 训练期硬 cap 1.95 + init patch + fresh stream 长程（CG-C 检验） | `semantic_fail`：G0/G1 centering/improvement/G6/G2/G3/G4/G5 全 PASS（`msg/h .365656/.361177`、own CE `5.1043/5.4711`、source ΔCE `.4622/.3697`）；仅 G1 NI vs C753 FAIL（val top1 `.68066<.6821`、`pr_txt 43.233<43.7`；eval 仅 `pr_txt 47.536<48.9`） | [Decoder 源消费][]、[数据/评测][]、[反塌缩/几何][] |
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
| 2026-12-18 | [C684](../../../experiments/2026-12-18_c684-sap-rta-only-stopgrad-300/README.md) | C684 SAP + RTA-only + stop-grad 300 | `source_health_fail`（G0–G3 PASS、G4 FAIL；raw/centered `.375/.477`/`.613/.664`；source512 CI 跨 0） | [语义对齐](./alignment-coordinate.md)、[反塌缩/几何](./anticollapse-geometry.md)、[Encoder/主干](./encoder-trunk-pooling.md)、[Decoder 源消费](./decoder-source.md) |
| 2026-12-18 | [C687](../../../experiments/2026-12-18_c687-c685-residual-msa/README.md) | C687 冻结 dense-patch 残差 MSA spectral-ratio 只读诊断 | 完成；residual vs DINOv2 `.5694` vs null `.2291`（diff `+.3403`）；raw≈residual；共模近状态不变、残差空间才是几何载体；详见 README | [反塌缩/几何](./anticollapse-geometry.md)、[Encoder/主干](./encoder-trunk-pooling.md) |
| 2026-12-18 | [C686](../../../experiments/2026-12-18_c686-dense-patch-prefit-vq/README.md) | C686 dense patch prefit-VQ + 2 policy epochs（paired seeds 42/43）obs 条件化与 VQ 健康探针 | 完成；short-gate 机制门 PASS（obs zero +522.72%/+125.86%、pred argmax used 16/13 与 9/6、target VQ 16/16、256/256 combos）；coverage 独立报告；详见 README | [Encoder/主干](./encoder-trunk-pooling.md)、[训练/优化](./training-optimizer.md) |
| 2026-12-18 | [C685](../../../experiments/2026-12-18_c685-dense-patch-ckpt-diag/README.md) | C685 dense patch final-ckpt 只读诊断：VQ code usage / loss gap / obs 条件化探针 | 完成（只读）；VQ 健康、无过拟合；residual seed42 完成 obs 相变（+129.55%）、seed43 中间（+46.08%）、其余≈0%；详见 README | [Encoder/主干](./encoder-trunk-pooling.md)、[训练/优化](./training-optimizer.md) |
| 2026-12-18 | [C682](../../../experiments/2026-12-18_c682-p5-dino-vs-z-probe/README.md) | C682 P5：官方 DINOv2 ViT-S/14 patch token 与冻结 JEPA dense Z 同协议线性空间/动作探针对照 | 完成；判定 `linear_parity`（均差 <0.05）；详见 README | [Encoder/主干](./encoder-trunk-pooling.md) |
| 2026-12-18 | [C674](../../../experiments/2026-12-18_c674-p0-dense-spatial-probe/README.md) | C674 P0：逐层 dense 空间信息只读诊断（Push-T × 本架构 Z，5 taps，线性状态探针… | 完成（只读） | [Encoder/主干][]、[反塌缩/几何][] |
| 2026-12-17 | [C651](../../../experiments/2026-12-17_c651-sync-readout-rotation/README.md) | C651：W_raw 保护读出与坐标同步旋转（ridge/CCA × sync_readout） | 裁决：按预注册 no_effect——“C632 崩坏不是同步缺失单独导致” | [语义对齐][] |
| 2026-12-17 | [C627](../../../experiments/2026-12-17_c627-protected-head-freeze-seed43/README.md) | C627 冻结保护 head 行 seed43 复现——G4 原始语义检索与 G6 种子不变性精确复现；G3… | 状态：COMPLETED | [语义对齐][] |
| 2026-12-17 | [C623](../../../experiments/2026-12-17_c623-protected-head-freeze/README.md) | C623 冻结保护 head 行/bias——G0–G5 全 PASS（保护坐标 raw 语义检索… | 状态：COMPLETED | [语义对齐][] |
| 2026-12-17 | [C617](../../../experiments/2026-12-17_c617-natural-crosstn-seed43/README.md) | C617 C616 固定 gate 配方 seed43 复现（128 主样本源探针） | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-17 | [C610](../../../experiments/2026-12-17_c610-cloze-mean-pr-200/README.md) | C610 C609 配方 200 步单 epoch 尝试（未达 200 步；暴露重标定依赖） | 状态：INCOMPLETE / INVALID（G0 FAIL：WARN only 188… | [反塌缩/几何][] |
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
| 2026-12-16 | [C567](../../../experiments/2026-12-16_c567-canonical-distill-100/README.md) | C567 规范坐标蒸馏（CCD）：把 16k 行标定出的共享坐标蒸馏进 z（预注册 + 可行性已测） | — | [语义对齐][]、[损失目标][] |
| 2026-12-16 | [C561](../../../experiments/2026-12-16_c561-shared-head-nce-100/README.md) | C561 共享适配器 + 队列 InfoNCE：100 步未建立跨模态身份，G1/G2/G4 失败 | 裁决：不延长、不扫 τ/权重/步数 | [记忆/矩][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-16 | [C555](../../../experiments/2026-12-16_c555-semantic-anchor-block/README.md) | C555 语义锚定块（§2.2.171）：把定帧做成结构，读出侧单变量 | 状态：已完成（离线读数，2026-12-16 10:4x） | [Encoder/主干][]、[Gauge/故障][] |
| 2026-12-15 | [2026-12-15_zreadout-identity](../../../experiments/2026-12-15_zreadout-identity/README.md) | zid200：让判别项看见评测 Z（§2.2.137；G1 弱正向，G2 不完整，未确认机制） | — | [数据/评测][] |
| 2026-12-15 | [2026-12-15_zid-frame-audit](../../../experiments/2026-12-15_zid-frame-audit/README.md) | zid200 帧审计与力分解：identity 读出既没有定帧，也没有可辨识换帧；瓶颈是共模饱和 | 状态：完成 | [反塌缩/几何][]、[归一化/尺度][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_gauge-fixed-readout-audit](../../../experiments/2026-12-15_gauge-fixed-readout-audit/README.md) | 规范（gauge）修正后的臂重读：池化级词目标的 raw 增益是 gauge，不是内容 | 状态：完成 | [Encoder/主干][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_frozen-readout-metric-toy](../../../experiments/2026-12-15_frozen-readout-metric-toy/README.md) | 冻结共享度量读出：速率谱、度量陷波与子空间限制（2026-12-15） | — | [反塌缩/几何][] |
| 2026-12-15 | [2026-12-15_dz-interface-feasibility](../../../experiments/2026-12-15_dz-interface-feasibility/README.md) | Δz 作为语义/动作接口的可行性：PushT 冻结表征只读探针 | 结论：Δz 不是通用 JEPA/视觉编码器天然具备的语义接口 | [动力学/Flow][] |
| 2026-12-15 | [2026-12-15_dose400-recipe-guard](../../../experiments/2026-12-15_dose400-recipe-guard/README.md) | 400 步剂量：唯一同时改善 identity 与锚的配方能否继续收益 | 状态：已完成 400 步与固定探针：D1 identity 平台，D2/D3 通过 | [反塌缩/几何][] |
| 2026-12-15 | [C533](../../../experiments/2026-12-15_c533-content-word-head-v3-power/README.md) | C533 内容词辅助头 900 步功效补足：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 796 < 800 的密度子门，差 4 行 /… | [Decoder 源消费][]、[损失目标][]、[Gauge/故障][]、[Decoder 输出][] |
| 2026-12-15 | [C529](../../../experiments/2026-12-15_c529-count-source-gate/README.md) | C529：计数源门（T-C）+ 无 decoder 的 reader 带宽探针（只读） | 状态：形式裁决 NO_POWER（L1 未过冻结门槛），但得到三条比裁决更有信息量的事实，其中… | [Decoder 源消费][] |
| 2026-12-15 | [C528](../../../experiments/2026-12-15_c528-content-word-head-v2/README.md) | C528 内容词辅助头 300 步预算扩展：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 290 < 300 的密度子门） | [Decoder 源消费][]、[损失目标][]、[Decoder 输出][]、[训练/优化][] |
| 2026-12-15 | [C525](../../../experiments/2026-12-15_c525-content-word-head/README.md) | C525 内容词辅助头 100 步 A/B：G1/G2 只读探针裁决 | 状态：否决（预注册 negative 分支） | [Decoder 源消费][]、[损失目标][]、[Decoder 输出][] |
| 2026-12-15 | [C517](../../../experiments/2026-12-15_c517-synthetic-attribute-source-gate/README.md) | C517：合成属性源门（T-S，只读） | 状态：TASK_PRIOR_TOO_STRONG | [Decoder 源消费][] |
| 2026-12-15 | [C507](../../../experiments/2026-12-15_c507-synthetic-student-readout/README.md) | C507：p0h 学生在受控合成因子上的 pooled-Z 可读性门（只读） | 状态：COMPLETED_VALID_RUN = INCONCLUSIVE（2026-12-15… | [Encoder/主干][] |
| 2026-12-15 | [C505](../../../experiments/2026-12-15_c505-source-necessary-content-gate/README.md) | C505：p0h_s400 图像源必要性门（只读） | 状态：SOURCE_USE_PARTIAL，但不支持“正确视觉内容被选择” | [Decoder 源消费][] |
| 2026-12-15 | [C502](../../../experiments/2026-12-15_c502-synthetic-siglip-teacher-gate/README.md) | C502：受控合成因子的 SigLIP2 教师可读性门（只读） | 状态：GO_STUDENT_PREFLIGHT | — |
| 2026-12-15 | [C490](../../../experiments/2026-12-15_c490-c464-decoder-bridge-feasibility/README.md) | C490：decoder own/other/zero 管线可行性——16 行区间跨 0，不构成源特异性 | — | [Decoder 源消费][] |
| 2026-12-15 | [C472](../../../experiments/2026-12-15_c472-input-cdc-gate0/README.md) | C472 输入响应 CDC Gate 0：执行配置、运行手册与结果 | 状态：正式 32 图已完成 | [语义对齐][] |
| 2026-12-15 | [C468](../../../experiments/2026-12-15_c468-multicap-ridge-denoise/README.md) | C468：多 caption 均值的 ridge 降噪检验——增益不稳定，未过预注册门（只读） | 裁决：mean 降噪臂停止，不进入训练机制 | — |
| 2026-12-15 | [C456](../../../experiments/2026-12-15_c456-c436-stage1-train4096-ridge/README.md) | C456 / C417b：stage1 专属 train4096 ridge 对照 | 状态：完成 | — |
| 2026-12-15 | [C448](../../../experiments/2026-12-15_c448-freeze-proj-head-only/README.md) | C448：冻结 projection 的 head-only 100 步判别——prehead… | 状态：有效 100 步已完成（PREFLIGHT_EXIT=0、ARM EXIT=0） | [Encoder/主干][] |
| 2026-12-15 | [C440](../../../experiments/2026-12-15_c440-rdet-pool2048-400/README.md) | C440：2048 行 ridge + pool-detach 400 步——编码器健康恢复，但直接 Z… | 状态：完成，EXIT=0 | [语义对齐][]、[Encoder/主干][] |
| 2026-12-15 | [C438](../../../experiments/2026-12-15_c438-ridge-pool2048-400/README.md) | C438：2048 行 ridge 读出 400 步——检索随数据量改善，但健康与绝对精度仍未达标 | 状态：完成 | [Encoder/主干][]、[数据/评测][] |
| 2026-12-15 | [C436](../../../experiments/2026-12-15_c436-ridge-independent-test/README.md) | C436：ridge400 独立行复现——实例迁移通过，反塌缩/语义/decoder 迁移未通过 | 状态：完成 | [Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-15 | [C434](../../../experiments/2026-12-15_c434-text-token-color-readout/README.md) | C434 文本 token 读出与颜色语义：跨模型预检，非 C404 同模型裁决 | 状态：只读完成 | — |
| 2026-12-15 | [C429](../../../experiments/2026-12-15_c429-text-layer-readout-audit/README.md) | C429 文本/图像分层 ridge 审计：初版缓存混用，p0h 结论已更正 | 状态：初版 raw/layer_ridge.json 的 p0h 解释作废 | [数据/评测][]、[训练/优化][] |
| 2026-12-15 | [C425](../../../experiments/2026-12-15_c425-shared-ridge-frame/README.md) | C425 独立双侧 ridge 与共享斜率：C404 的检索增益是不是共同标架？ | 状态：完成（只读，无训练） | [语义对齐][] |
| 2026-12-15 | [C404](../../../experiments/2026-12-15_c404-discriminative-pool/README.md) | C404 池化目标的判别式改造 + 语义槽位读出 | 状态（2026-12-15 08:55 更新）： | [Encoder/主干][]、[多模态接入][] |
| 2026-12-14 | [2026-12-14_source-necessity-quotient](../../../experiments/2026-12-14_source-necessity-quotient/README.md) | G1 源必要性基线：实例身份被语义子空间遮蔽，商空间里训练增益 5.5× | 结论据此收紧为：锚项比 init 略好（−0.035 nat，CI 排除 0），主目标破坏… | [Decoder 源消费][] |
| 2026-12-14 | [2026-12-14_m3-teacher-readout-ceiling](../../../experiments/2026-12-14_m3-teacher-readout-ceiling/README.md) | 教师读出上限：共用教师适配器为何不能定帧（只读诊断，无训练、无 GPU） | — | [Encoder/主干][]、[Gauge/故障][] |
| 2026-12-14 | [2026-12-14_gauge-synthetic-probe](../../../experiments/2026-12-14_gauge-synthetic-probe/README.md) | 定帧机制的合成探针：为什么 InfoNCE 不行、居中的强配对对齐才行 | — | [损失目标][]、[Gauge/故障][] |
| 2026-12-14 | [2026-12-14_frozen-readout-after-decoupled-geometry](../../../experiments/2026-12-14_frozen-readout-after-decoupled-geometry/README.md) | 解耦几何后的“新鲜冻结读出”验证：Z 本身是否变得更可读（预注册，待跑） | 状态：已预注册并排队 | [反塌缩/几何][] |
| 2026-12-14 | [2026-12-14_concept-cone-zeroshot](../../../experiments/2026-12-14_concept-cone-zeroshot/README.md) | 集合值词锥（零拟合）：文本词方向本身能不能读出图像里的这个词 | 状态：只读测量完成 | [语义对齐][] |
| 2026-12-14 | [C417](../../../experiments/2026-12-14_c417-train4096-teacher-readout/README.md) | C417 新信息源剂量：train4096 配对拟合 → 独立 eval/test512 | — | [数据/评测][] |
| 2026-12-14 | [C415](../../../experiments/2026-12-14_c415-multicaption-scene-readout/README.md) | C415 新信息源：多 caption 场景均值读出 | 状态：只读完成 | [数据/评测][] |
| 2026-12-14 | [C413](../../../experiments/2026-12-14_c413-instance-metric-reaudit/README.md) | C413 实例识别 CE 的共同码本复核：撤回“主目标专门压掉实例身份”的强结论 | — | — |
| 2026-12-14 | [C411](../../../experiments/2026-12-14_c411-teacher-fullspace-student-readout/README.md) | C411 教师全空间/PCA/随机投影的学生配对读出验证 | — | — |
| 2026-12-14 | [C409](../../../experiments/2026-12-14_c409-teacher-cca-topk-audit/README.md) | C409 教师 CCA top-k 共享子空间审计：top1 是真实配对轴，但不足以支撑身份目标 | 状态：只读完成 | [语义对齐][]、[数据/评测][] |
| 2026-12-14 | [C400](../../../experiments/2026-12-14_c400-instance-collapse-attribution/README.md) | C400 实例身份塌缩归因：关掉哪一项主损失能保住 init 的实例方向 | 状态：100 步五臂 + 300 步 no_cross 已完成 | [反塌缩/几何][]、[损失目标][] |
| 2026-12-14 | [C392](../../../experiments/2026-12-14_c392-calibrated-concept-anchor/README.md) | C392 校准复合概念锚：V0 自读提升，但原锚迁移显著失败（SELF_READOUT_ONLY） | 裁决：SELF_READOUT_ONLY，停止该锚线，不延长、不扫 λ/权重 | [语义对齐][] |
| 2026-12-14 | [C391](../../../experiments/2026-12-14_c391-caption-crossmean-guard/README.md) | C391 完整 caption 跨模态均值 + 防塌缩守卫（400 步完成；检索/任务门失败） | 状态：400 步 EXIT=0、ckpt/argv 已验证 | [反塌缩/几何][] |
| 2026-12-14 | [C390](../../../experiments/2026-12-14_c390-lexicon-coverage-transfer/README.md) | C390 扩大词覆盖能否解决语义迁移：双侧各自可读，文本词方向仍不迁移到图像（只读） | 状态：完成 | — |
| 2026-12-14 | [C388](../../../experiments/2026-12-14_c388-bilateral-concept-anchor/README.md) | C388 双侧词锚假设：训练前发现 text_weight 是无效梯度开关，未开跑 | 状态：BLOCKED_BEFORE_TRAINING / 无 GPU 占用、无新… | [语义对齐][]、[训练/优化][] |
| 2026-12-14 | [C383](../../../experiments/2026-12-14_c383-source-z-optimization-probe/README.md) | C383 source-Z 优化 oracle：能降低 CE，但不形成稳定身份间隔（p0h，8 行） | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-14 | [C380](../../../experiments/2026-12-14_c380-semantic-to-decoder-transfer/README.md) | C380 词级语义到 decoder/instance 的迁移：词 AP 复现，源身份仍为零（100 步） | 状态：100 步 control/pooled 完成，word/source/ridge 探针完成 | [Decoder 源消费][] |
| 2026-12-14 | [C377](../../../experiments/2026-12-14_c377-token-set-class-ce/README.md) | C377 token-LSE 词类 CE：相对 pooled 无显著增量；语义目标相对 control… | 状态：100 步四臂完成 | [语义对齐][]、[Encoder/主干][] |
| 2026-12-14 | [C376](../../../experiments/2026-12-14_c376-calibrated-feature-weight/README.md) | C376 标定权重的去中心特征蒸馏：weight=200（待跑） | 状态：已跑（westb4090，exit 0，租约 L0085 已释放） | [损失目标][] |
| 2026-12-14 | [C374](../../../experiments/2026-12-14_c374-fixed-readout-features/README.md) | C374 固定正交读出特征蒸馏：给 Z 一条不可被吸收的稠密梯度（待跑） | 状态：已跑（westb4090，两臂 exit 0，租约 L0077 已释放） | [反塌缩/几何][]、[损失目标][]、[训练/优化][] |
| 2026-12-14 | [C371](../../../experiments/2026-12-14_c371-projector-only-hard-anchor/README.md) | C371 只训图像投影 + 硬锚：读出任务几乎不给图像侧梯度（已跑） | 状态：已跑（westb4090，exit 0） | [训练/优化][] |
| 2026-12-14 | [C366](../../../experiments/2026-12-14_c366-concept-set-readout/README.md) | C366 概念集合读出：词宽度真实存在（颜色 κ 38 vs 物体 66），但逐词协方差不改善读出（CPU… | 结论先行：宽度是真的（颜色类 κ≈38，物体类 κ≈66，词级 bootstrap CI 排除… | [反塌缩/几何][]、[记忆/矩][]、[Encoder/主干][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-pooled-band/README.md) | C364 池化谱带：PR 目标达成（.040→.078）… | 状态：已跑（westb4090，exit 0） | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-14 | [C363](../../../experiments/2026-12-14_c363-spectral-floor/README.md) | C363 谱带地板：用构造性 PR 下界换语义读出的几何安全（已实现 + 单测，预注册未跑） | 状态：两臂已跑（nma1a800，exit 0） | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-14 | [C361](../../../experiments/2026-12-14_c361-bridge-memory-staleness/README.md) | C361 桥的矩记忆对陈旧失明：post-hoc 443 行无标签校准 6.59×，ckpt 内在线累积 R… | 结论先行：不可用，但同一 ckpt 的模型本身够用 | [反塌缩/几何][]、[记忆/矩][]、[训练/优化][] |
| 2026-12-14 | [C354](../../../experiments/2026-12-14_c354-orthogonal-bridge/README.md) | C354 读出接口中心化 + 无标签正交桥：同一冻结锚的图像零样本读数 1.93× → 11.80× | — | [语义对齐][]、[反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-14 | [C352](../../../experiments/2026-12-14_c352-centered-token-readout/README.md) | C352 token 读出分解 + 源通道分解：准确率活在每图 bag 码，逐 token 项可拟合但源盲… | — | [Decoder 源消费][]、[归一化/尺度][] |
| 2026-12-14 | [C351](../../../experiments/2026-12-14_c351-readout-bank/README.md) | C351 配对记忆读出头：机制成立、几何零代价，但 100 步在线 FIFO 因覆盖与陈旧未过门 | — | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-14 | [C350](../../../experiments/2026-12-14_c350-query-conditioned-readout/README.md) | C350 查询条件化 token 读出：位置无关读出的词袋下限已被证明，下一步只能逐位置（预注册，未实现） | 裁决：G0 失败 → GPU 臂不启动，不扫 Q/λ/K、不延长 | — |
| 2026-12-14 | [C350](../../../experiments/2026-12-14_c350-frozen-source-full/README.md) | C350 冻结源全训练读出：校准蒸馏 + 冻结源首次同时给出 val CE<ln16、+0.56 nat… | 状态：四条 100 步臂已跑（nma1a800，exit 0） | [Decoder 源消费][]、[损失目标][] |
| 2026-12-14 | [C344](../../../experiments/2026-12-14_c344-source-word-readout/README.md) | C344 源词读出加性 logits 路径：已实现、默认关闭、CPU 冒烟通过，预检待主机 | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-14 | [C343](../../../experiments/2026-12-14_c343-readout-distill/README.md) | C343 读出教师蒸馏：own CE 首次跌破 ln16（2.69–2.72），但 token 秩塌到… | 结论：信息与线性读出都在，缺的是每样本的稠密信号 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-14 | [C342](../../../experiments/2026-12-14_c342-vocab-scaling-token/README.md) | C342 — 138 词 token 读出的词表放大检验 | 状态：P 拟合 + 100 步周期 refit 完成（2026-12-14） | [归一化/尺度][] |
| 2026-12-14 | [C342](../../../experiments/2026-12-14_c342-pfit138-rerun/README.md) | 为什么周期性重拟合没有持续收益（pfit138 / refit 100 步复跑分析） | 结论： | [语义对齐][] |
| 2026-12-14 | [C339](../../../experiments/2026-12-14_c339-mop-token-readout/README.md) | C339 MoP vs 单共享 P：混合组候选上的分组投影记忆 | 结论：图像 token 有组内词身份，但 P 是组特定线性轴 | [记忆/矩][] |
| 2026-12-14 | [C336](../../../experiments/2026-12-14_c336-token-readout-multigroup/README.md) | C336 多词表共享 token 读出：单一 P 可覆盖 object/vehicle/animal | — | — |
| 2026-12-14 | [C335](../../../experiments/2026-12-14_c335-data-scaling-token-readout/README.md) | C335 数据放大：44 词 / 1936 条随机候选任务，检验 train-fit→test 转化 | 裁决：G0c/G1/G2/G3 全过（G2 用无偏 test） | [归一化/尺度][]、[数据/评测][] |
| 2026-12-14 | [C334](../../../experiments/2026-12-14_c334-token-readout-transfer/README.md) | C334 跨词表 token 读出迁移：P 是共享映射还是 object 专用探针？ | — | — |
| 2026-12-14 | [C333](../../../experiments/2026-12-14_c333-combined-cloze-readout/README.md) | C333 reader + token 组合读出：只读判断两条接口是否互补 | 裁决：主门失败 | [Decoder 源消费][] |
| 2026-12-14 | [C324](../../../experiments/2026-12-14_c324-residual-vicreg/README.md) | C324 残差 VICReg：100 步阴性——反塌缩完全恢复、词级完全保持，但 instance 检索零变化 | — | [反塌缩/几何][] |
| 2026-12-14 | [C323](../../../experiments/2026-12-14_c323-residual-queue-infonce/README.md) | C323 残差队列 InfoNCE：100 步阴性——类内方差被压掉 3–4.5×，instance… | — | [语义对齐][]、[反塌缩/几何][]、[记忆/矩][]、[损失目标][] |
| 2026-12-14 | [C322](../../../experiments/2026-12-14_c322-instance-residual-audit/README.md) | C322 Instance 残差审计：去掉词类均值后 instance 检索不升——残差不是被共模掩盖的… | — | [语义对齐][]、[反塌缩/几何][]、[数据/评测][] |
| 2026-12-14 | [C316](../../../experiments/2026-12-14_c316-tsmr-gate0pppp/README.md) | C316 TSMR Gate 0⁗：词级信号稳定，全局匹配仍接近机会 | — | — |
| 2026-12-14 | [C315](../../../experiments/2026-12-14_c315-source-info-nonlinear/README.md) | C315 源 Z 的非线性 / 注意力探针 | — | [Decoder 源消费][] |
| 2026-12-13 | [2026-12-13_text-source-audit](../../../experiments/2026-12-13_text-source-audit/README.md) | 文本源只读审计：caption 前缀/长度不是共享身份缺失的主因，C252 训练不获支持 | 裁决：caption 前缀/模板与长度都不是共享身份缺失的主因 | [语义对齐][]、[Decoder 源消费][]、[多模态接入][]、[数据/评测][] |
| 2026-12-13 | [C316](../../../experiments/2026-12-13_c316-reader-frozen-head-cloze/README.md) | C316 reader-only frozen-head cloze：冻结读出下训练 reader | 裁决：失败 | [Decoder 源消费][] |
| 2026-12-13 | [C313](../../../experiments/2026-12-13_c313-frozen-text-anchor-concept/README.md) | C313 文本锚定概念分类器：Gate 0 与 100 步 A/B 均阴性（训练 CE… | — | — |
| 2026-12-13 | [C310](../../../experiments/2026-12-13_c310-scrg-gate0-v2/README.md) | C310 SCRG Gate 0（判据 v2）：线性残差仍未过，秩覆盖通过 | 裁决：Gate 0（v2）仍未通过，第 4 步不启动 | — |
| 2026-12-13 | [C309](../../../experiments/2026-12-13_c309-scrg-gate0/README.md) | C309 SCRG Gate 0：秩覆盖通过，线性残差与梯度预算未通过 | — | [训练/优化][] |
| 2026-12-13 | [C307](../../../experiments/2026-12-13_c307-ssm-readout-sweep/README.md) | C307：SSM 读出 α / Dγ 初始化 / 读出 LR 六臂窄扫参 | 裁决：六臂均未通过 direct retrieval / source 配对迁移验收，不转默认… | [Encoder/主干][]、[训练/优化][] |
| 2026-12-13 | [C304](../../../experiments/2026-12-13_c304-roundtrip-idempotence-probe/README.md) | C304 往返幂等残差探针（math/dev.md §3.20.7 第 3 步） | — | — |
| 2026-12-13 | [C302](../../../experiments/2026-12-13_c302-masked-query-reader-token-readout/README.md) | C302 masked-query token 读出：query 仅有有限先验，own-image… | 裁决：reader 没有在 query 之上增加可读出的目标 token 身份 | [Decoder 源消费][] |
| 2026-12-13 | [C301](../../../experiments/2026-12-13_c301-pooled-whitening-direct-retrieval-v2/README.md) | C301 pooled Z 固定白化/去共模：无稳定直接检索收益 | 裁决：未显示稳定收益，不继续扫描 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-13 | [C300](../../../experiments/2026-12-13_c300-crossmodal-generation-probe/README.md) | C300 跨模态生成判据（DEV §3.19）只读探针：p0h_s400 上 Δ 不可测 | — | [多模态接入][] |
| 2026-12-13 | [C299](../../../experiments/2026-12-13_c299-reader-decoder-token-use/README.md) | C299：clean-text 可读性与 masked-query reader/decoder 使用的逐… | 裁决：在 C294 odd-content 可连接的高频 open-class 目标上… | [Decoder 源消费][] |
| 2026-12-13 | [C297](../../../experiments/2026-12-13_c297-head-identity-retention/README.md) | C297：head 是否主动丢弃跨模态成对身份（预注册只读检验） | — | — |
| 2026-12-13 | [C294](../../../experiments/2026-12-13_c294-text-nonlinear-token-strata/README.md) | C294 token 分层：head 的 open-class 身份可被 MLP 部分恢复，final 不稳定 | 裁决：预注册的 open-class 子集 material-rescue 描述成立于 head | — |
| 2026-12-13 | [C293](../../../experiments/2026-12-13_c293-text-head-nonlinear-recoverability/README.md) | C293 文本 token 身份的非线性 MLP 可恢复性 | 裁决：严格 nonlinear-rescue 门槛未通过 | [Decoder 输出][] |
| 2026-12-13 | [C288](../../../experiments/2026-12-13_c288-ssm-readout100/README.md) | C288：SSM C/D/RMS 读出头 100 步单变量 A/B | 裁决：未通过机制与迁移验收 | [Encoder/主干][] |
| 2026-12-13 | [C286](../../../experiments/2026-12-13_c286-crosscaption-layer-transfer-v2/README.md) | C286 cap0 拟合的跨 caption ridge：有迁移，但窗口/句子/长度混杂下不稳定 | 裁决：mixed / inconclusive | — |
| 2026-12-13 | [C282](../../../experiments/2026-12-13_c282-ssm-readout/README.md) | C282：逐层梯度诊断与 SSM C/D/RMS 读出头 | 结论：至少在该 checkpoint/样本/损失上，早期与深层均有非零梯度，不支持把“早期有特征… | [Encoder/主干][]、[训练/优化][] |
| 2026-12-13 | [C276](../../../experiments/2026-12-13_c276-frontend-paired-contrast100/README.md) | C276 pre-core head / final pooled InfoNCE：训练共模上升，双窗口… | 裁决：未显示稳定跨模态收益，不转默认、不扫权重/温度/步数、不延长到 200/400 | [反塌缩/几何][]、[损失目标][]、[Encoder/主干][]、[训练/优化][] |
| 2026-12-13 | [C275](../../../experiments/2026-12-13_c275-valid-pair-nuisance-null/README.md) | C275 valid 配对 ridge 的长度层内 null：长度不能解释信号，大记忆仍不足 | 裁决：长度层内配对零模型被显著超过 | [记忆/矩][]、[数据/评测][] |
| 2026-12-13 | [C274](../../../experiments/2026-12-13_c274-text-pad-counterfactual-ridge/README.md) | C274 文本 pad 位置反事实：no-mask 的强跨模态 ridge 主要来自递增 pad 位置 | 裁决：no-mask 的强配对读出主要是 pad/物理位置协议效应，不能作为语义信息或训练方案证据 | — |
| 2026-12-13 | [C273](../../../experiments/2026-12-13_c273-paired-ridge-rank-curve/README.md) | C273 配对 ridge 的 SVD 秩曲线：语义低秩、唯一实例排序较高秩 | — | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-13 | [C271](../../../experiments/2026-12-13_c271-valid-embed-memory-bridge-budget/README.md) | C271 valid 小记忆 early-embed 桥预算：i2t 几乎无增益，不实现 FIFO ridge | 裁决：不满足在线桥预注册门禁 | [记忆/矩][]、[训练/优化][] |
| 2026-12-13 | [C270](../../../experiments/2026-12-13_c270-layer-paired-information-decomposition/README.md) | C270 逐层配对信息分解：主要可恢复损失在 frontend→head，core 对源/目标作用不对称 | 裁决：在当前线性可读、pooled、no-mask 协议下… | [损失目标][]、[Encoder/主干][] |
| 2026-12-13 | [C269](../../../experiments/2026-12-13_c269-head-sft-crossmodal-transfer/README.md) | C269 head-only SFT 跨模态迁移：语言结果逐值复现，raw/centered/ridge… | 裁决：跨模态没有迁移 | [归一化/尺度][]、[多模态接入][]、[Decoder 输出][] |
| 2026-12-13 | [C268](../../../experiments/2026-12-13_c268-head-only-decoder-control/README.md) | C268 head-only decoder-only 对照：复现大部分泛化，C267 的 head… | 裁决：decoder 对 head-only 输入分布的适应解释了 C267 的大部分 CE 改善 | [Decoder 源消费][] |
| 2026-12-13 | [C267](../../../experiments/2026-12-13_c267-text-head-only-sft/README.md) | C267 head-only 文本 SFT：held-out CE 稳定下降，绝对内容恢复仍不完整 | 裁决：相对泛化门禁通过：fit64 CE −0.780，train-holdout/eval 均约… | [Decoder 输出][] |
| 2026-12-13 | [C266](../../../experiments/2026-12-13_c266-text-head-decoder-sft/README.md) | C266 文本 head+decoder SFT：穿冻结 core 后 held-out 恶化… | 裁决：主路径（head→冻结 core→decoder）未过任何泛化门禁：eval… | [Decoder 源消费][]、[Encoder/主干][]、[Decoder 输出][] |
| 2026-12-13 | [C265](../../../experiments/2026-12-13_c265-raw-core-skip-geometry/README.md) | C265 core-skip 原始几何：只有重拟合 ridge 改善，raw/centered direct… | 裁决：γ=0→2 时，test512 raw direct 仅 1–2 个 top1… | [Decoder 源消费][]、[反塌缩/几何][]、[归一化/尺度][]、[Encoder/主干][] |
| 2026-12-13 | [C264](../../../experiments/2026-12-13_c264-paired-memory-ridge-bridge/README.md) | C264 配对记忆 ridge bridge：final-only 因果预算门禁未通过，未接入训练 | 裁决：停止 final-only 训练接线 | [记忆/矩][]、[多模态接入][]、[训练/优化][] |
| 2026-12-13 | [C263](../../../experiments/2026-12-13_c263-text-token-prototype-readout/README.md) | C263 final text Z 的 token 原型读出：fit 可记、held-out 不优于高频多数类 | 裁决：held-out 上没有超过同 eligible 子集的多数类基线 | — |
| 2026-12-13 | [C262](../../../experiments/2026-12-13_c262-asv-representation-information-gate/README.md) | C262 ASV-D 表示信息门：概念可读，小样本配对弱，完整 token 未稳定优于 pooled | 裁决：未达到“完整 token 相对 pooled 有可复现增量”的预注册标准 | [Encoder/主干][]、[多模态接入][]、[Decoder 输出][] |
| 2026-12-13 | [C259](../../../experiments/2026-12-13_c259-direct-student-pair-ridge/README.md) | C259 直接学生配对 ridge：早期层存在可泛化配对结构，head/core 后减弱 | — | [Encoder/主干][] |
| 2026-12-13 | [C258](../../../experiments/2026-12-13_c258-multipositive-semantic-retrieval/README.md) | C258 多正例语义检索：raw student 未超过置换 null，教师显著有效 | 裁决：“唯一配对 top1 太严格，掩盖了语义近邻”不能解释 raw Z 的失败 | [数据/评测][] |
| 2026-12-13 | [C257](../../../experiments/2026-12-13_c257-vg-relation-grounding/README.md) | C257 VG 关系 grounding：Phase 0 数据映射通过，冻结关系可读性失败，不进入训练 | 裁决：停止 A（关系验证损失/QA 训练） | [数据/评测][]、[区域 Grounding][] |
| 2026-12-13 | [C257](../../../experiments/2026-12-13_c257-train4096-ridge-fit-generalization/README.md) | C257 train4096 ridge 拟合/泛化与概念审计：可预测的是教师方差，不是配对实例坐标 | 裁决：不是“训练集完全拟合不了”，也不是严重过拟合 | [语义对齐][]、[反塌缩/几何][]、[数据/评测][] |
| 2026-12-13 | [C253](../../../experiments/2026-12-13_c253-region-phrase-margin/README.md) | C253 区域–短语同图 margin：100 步只有 ~0.001 的 margin 位移，无… | 裁决：不转默认、不延长、不扫权重/margin/K/步数 | [语义对齐][]、[损失目标][]、[区域 Grounding][] |
| 2026-12-13 | [C250](../../../experiments/2026-12-13_c250-shared-slot/README.md) | C250 共享槽读出 100 步：槽空间 dual 0/2、槽塌缩，raw/居中均未改善 | 裁决：槽空间 eval holdout dual 仅 0/2（门禁 ≥20/103）… | [反塌缩/几何][]、[多模态接入][] |
| 2026-12-13 | [C249](../../../experiments/2026-12-13_c249-representation-ceiling/README.md) | C249 表示上限诊断：token 子空间与非线性 pooled 读出都显示“共享身份”缺失 | 裁决：两个独立诊断给出同一结论：当前内容表示几乎没有跨模态共享身份 | [语义对齐][]、[Encoder/主干][]、[多模态接入][] |
| 2026-12-13 | [C248](../../../experiments/2026-12-13_c248-predictor-readout-audit/README.md) | C248 predictor/source 教师可读性审计：跨目标回归弱，但同目标 dual 与… | 裁决：必须区分两种“对齐” | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-13 | [C247](../../../experiments/2026-12-13_c247-frozen-g16-200/README.md) | C247 冻结读出 200 步 / g=16：读出 45/103 未达 50，raw direct 首次到… | 裁决：3200 配对把 eval-mean 读出从 C245 的 38 推到 45/103… | — |
| 2026-12-13 | [C245](../../../experiments/2026-12-13_c245-frozen-g16/README.md) | C245 冻结读出 + g=16：1600 配对把读出从 20 拉回 38/103，仍不足且 raw… | 裁决：把每步唯一配对数从 4 提到 16（400→1600 配对）后，eval-mean 读出… | — |
| 2026-12-13 | [C244](../../../experiments/2026-12-13_c244-frozen-readout/README.md) | C244 冻结教师键读出：起点 56/103，100 步后降到 20/103——400 配对预算过拟合 | 裁决：冻结读出把 key 对齐起点从 C243 的 c≈0.1 提到… | [训练/优化][] |
| 2026-12-13 | [C243](../../../experiments/2026-12-13_c243-pair-teacher-key/README.md) | C243 配对教师键余弦：损失稳定但过慢，key 读出小幅上升、内容 direct 不动 | 裁决：配对余弦机制稳定运行，但 100 步只把 pair 损失从约 1.0 降到… | [语义对齐][]、[损失目标][] |
| 2026-12-13 | [C239](../../../experiments/2026-12-13_c239-asym-i2t-identity100/README.md) | C239 i2t identity query 100 步：去掉可学习头仍未通过 content 门禁 | 裁决：主门禁失败 | — |
| 2026-12-12 | [2026-12-12_semantic-alignment](../../../experiments/2026-12-12_semantic-alignment/README.md) | 样本级语义对齐只读探针（2026-12-12） | — | [语义对齐][] |
| 2026-12-12 | [C236](../../../experiments/2026-12-12_c236-bank-key-content-readout/README.md) | C236 强教师 bank key × 内容 token 读出：100 步仍在地板 | 裁决：否定“只要 key 足够强、query 换成内容 token 注意力读出，100… | [语义对齐][]、[记忆/矩][] |
| 2026-12-12 | [C232](../../../experiments/2026-12-12_c232-moment-bank-readout/README.md) | C232 同队列双读出：矩 Bank 不能替代真实 InfoNCE 负键 | 裁决：主门禁失败，停止“纯 $(n,\mu,\Sigma)$ 矩 Bank 替代… | [反塌缩/几何][]、[记忆/矩][]、[损失目标][] |
| 2026-12-12 | [C231](../../../experiments/2026-12-12_c231-image-pred-multicaption-semantics/README.md) | C231 图像 ridge 的跨措辞语义：同图任一 caption 显著高于机械 null，但全库实例检索仍弱 | 裁决：支持“线性可提取的图像内容含有跨措辞语义成分”，否定“20–25% 首句 top1 完全只是… | [数据/评测][] |
| 2026-12-12 | [C228](../../../experiments/2026-12-12_c228-native-teacher-mask-audit/README.md) | C228 原生 SigLIP 文本 mask 审计：强教师揭示图像→文本可读性被低估 | 裁决：C224 使用的 teacher_text 是传入 pad-valid attention… | [数据/评测][] |
| 2026-12-12 | [C224](../../../experiments/2026-12-12_c224-reader-source-information/README.md) | C224 source/query/reader 可读性与源跟随：跨模态信号弱，reader 并非忽略… | 裁决：同模态信息高度可读，跨模态配对信息弱 | [Decoder 源消费][] |
| 2026-12-12 | [C214](../../../experiments/2026-12-12_c214-scratch-default-anticollapse/README.md) | C214 从零恢复默认反塌缩包：部分幅度改善，秩与身份未恢复 | 状态：训练/事件/cfg/探针完成 | [反塌缩/几何][]、[Gauge/故障][] |
| 2026-12-12 | [C211](../../../experiments/2026-12-12_c211-core-semantic-gain/README.md) | C211 shared core 语义增益只读审计：静态 core、final LN 与线性读出都不是主因 | 裁决：H2（后置 LayerNorm 压缩）与 C1（线性读出失效）被否定 | [Encoder/主干][]、[数据/评测][] |
| 2026-12-12 | [C210](../../../experiments/2026-12-12_c210-z-width512-warmstart/README.md) | C210 Z 宽度 256→512：热启动单变量探针 | 状态：训练、固定探针、事件与报告归档已完成 | [Encoder/主干][] |
| 2026-12-12 | [C207](../../../experiments/2026-12-12_c207-eval-group-leakage/README.md) | C207 固定评测重复、多 caption 与词义可解码性审计 | 裁决：主 512 holdout 未受同图跨切分重复污染 | [数据/评测][] |
| 2026-12-12 | [C206](../../../experiments/2026-12-12_c206-head-core-identity-compression/README.md) | C206 内容 Z 的 head/core 压缩定位：学习的 head 残差不是主因 | 裁决：否定“学习的 text head 残差或 image head 病态是主要压缩源” | [Encoder/主干][] |
| 2026-12-12 | [C205](../../../experiments/2026-12-12_c205-pooled-crossattn-readout/README.md) | C205 pooled → 样本条件 cross-attention 只读读出实验 | 裁决：否定 | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-12 | [C204](../../../experiments/2026-12-12_c204-token-information-ceiling/README.md) | C204 非线性与 token 级信息上限探针 | 裁决：存在少量可非线性解码的跨模态配对信息，但稀薄 | — |
| 2026-12-12 | [C201](../../../experiments/2026-12-12_c201-information-ceiling-probe/README.md) | C201 内容 Z 的非线性可解码性、外部复核与硬负例对照 | 裁决：否定“final 内容 Z 已具备可用的直接跨模态实例对齐” | — |
| 2026-12-12 | [C199](../../../experiments/2026-12-12_c199-token-readout/README.md) | C199 冻结 token 上的可训练读出（§2.2.39） | 裁决：不扩步、不扫 pooling 结构/权重/队列，不转默认 | — |
| 2026-12-11 | [2026-12-11_p0-frozen-baseline](../../../experiments/2026-12-11_p0-frozen-baseline/README.md) | P0 冻结 SigLIP 双塔检索基线（2026-12-11） | 结论：同预算下，冻结教师的 32 候选检索上限约为 native 的 6–8/32 | — |
| 2026-12-11 | [C195](../../../experiments/2026-12-11_c195-text-head-compression/README.md) | C195 文本 head 宽度接口几何：只读探针与 100 步对照（2026-12-11） | — | [反塌缩/几何][]、[Encoder/主干][]、[Decoder 输出][] |
| 2026-12-10 | [C189](../../../experiments/2026-12-10_c189-text-layer-oracle/README.md) | C189：文本答案信息的逐层恢复 oracle | — | [Encoder/主干][] |
| 2026-12-10 | [C184](../../../experiments/2026-12-10_c184-target-logit-readout/README.md) | C184：目标 logit 分解与 decoder 逐层 readout | — | [Decoder 源消费][] |
| 2026-12-10 | [C182](../../../experiments/2026-12-10_c182-window-protocol-audit/README.md) | C182：C176–C180 窗口探针的生产口径核对 | — | [数据/评测][] |
| 2026-12-10 | [C181](../../../experiments/2026-12-10_c181-decoder-use/README.md) | C181：reader 增量使用、源身份选择性与 decoder 文本 Z 对照 | — | [Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-10 | [C143](../../../experiments/2026-12-10_c143-attention-position/README.md) | C143：重排/平均目标位置的 attention 输出——候选 CE 反事实 | — | [损失目标][] |
| 2026-12-10 | [C141](../../../experiments/2026-12-10_c141-reader-source-identity/README.md) | C141：reader pooled 消息的源身份与 query×source 交互——只读探针 | — | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-09 | [C138](../../../experiments/2026-12-09_c138-teacher-ce/README.md) | C138：教师语义相似度能否解释学生 CE 候选排序 | — | [损失目标][] |
| 2026-12-09 | [C115](../../../experiments/2026-12-09_c115-source-identity/README.md) | C115：固定集 CE 下降中的源身份与参数路径分解 | — | [Decoder 源消费][] |
| 2026-12-09 | [C104](../../../experiments/2026-12-09_c104-multicaption/README.md) | C104：Flickr30k 同图多 caption 检索审计 | — | [数据/评测][] |
| 2026-12-09 | [C101](../../../experiments/2026-12-09_c101-data-pairing/README.md) | C101：训练图文配对与原生 SigLIP 读出审计 | — | [数据/评测][] |
| 2026-12-08 | [C90](../../../experiments/2026-12-08_c90-cross-seed-stability/README.md) | C90：同 query 跨 seed 稳定性——绝对排名可相关，phrase 身份增益不稳定 | 结论：“哪些 query 的绝对排名较高”有跨 seed 相关性，但“真实 phrase 相对… | [训练/优化][]、[区域 Grounding][] |
| 2026-12-08 | [C89](../../../experiments/2026-12-08_c89-c87-context-invariance-synonym/README.md) | C89 全 other-span 上下文不变性与同义/异述控制：非劣未通过，新窗口身份效应未复现 | 结论：两 arm 均未通过预注册的“上下文非劣 + mask 后身份保持”标准 | — |
| 2026-12-08 | [C84](../../../experiments/2026-12-08_c84-balanced-region/README.md) | C84 平衡跨图区域—短语评价与第二窗口：学生出现有限 exact 排序信号，尚非稳定身份对应 | 结论：主同层 phrase 置换对照下，学生 exact 合并 top1/MRR 差值为… | [区域 Grounding][] |
| 2026-12-08 | [C82](../../../experiments/2026-12-08_c82-cross-image-region/README.md) | C82 跨图区域—短语链级检索：学生无身份优势，native 仅有有限弱信号 | 裁决：不实现区域—短语训练目标 | [区域 Grounding][] |
| 2026-12-08 | [C74](../../../experiments/2026-12-08_c74-native-layer-readout/README.md) | C74 学生逐层→强 native 教师线性读出：可拟合但泛化弱，经 head/core 后配对排序衰减 | 裁决：不据此再做普通 pooled 教师方向蒸馏或扫 ridge | [Encoder/主干][] |
| 2026-12-08 | [C57](../../../experiments/2026-12-08_c57b-online-only/README.md) | C57b online-only 文本塔 no-mask：线性可读性仍在，直接配对与 source 方向未改善 | 裁决：不转默认、不扫 mask 变体/权重/λ/长度、不延长，本轮不再新增组合臂 | [Decoder 源消费][] |
| 2026-12-08 | [C57](../../../experiments/2026-12-08_c57-native-text-nomask/README.md) | C57a 原生文本塔师生同变：直接配对仍弱，ridge 改善不能单独归因于学生 mask | 裁决：C57a 不转默认、不扫 mask 变体/权重/长度、不延长 | — |
| 2026-12-08 | [C55](../../../experiments/2026-12-08_c55-native-text-readout/README.md) | C55 原生 SigLIP 文本读出协议：32/32 可复现，但依赖固定长度、无 mask 的末位路径 | 结论：此前“32/32 原生参照”不是虚构，但也不是 pad/位置无关的句向量结果 | [数据/评测][] |
| 2026-12-08 | [C54](../../../experiments/2026-12-08_c54-crossmodal-ridge/README.md) | C54 跨模态 pooled Z 线性 ridge：训练行可记忆，held-out 配对不泛化 | 裁决：不继续扫 λ，不据此提出新的跨模态对齐损失 | [语义对齐][]、[记忆/矩][]、[Encoder/主干][]、[多模态接入][] |
| 2026-12-08 | [C48](../../../experiments/2026-12-08_c48-relation-readout-perf/README.md) | C48 教师关系分布读出预检与单卡性能诊断：关系 KL 未显示泛化收益，compile 路径失败 | 裁决：不实现历史教师队列关系 KL，不跑 100 步训练，不扫温度/队列长度 | [训练/优化][] |
| 2026-12-07 | [C46](../../../experiments/2026-12-07_c46-native-token/README.md) | C46 逐 token 原生 hidden 蒸馏：训练方向拟合下降，held-out 可读性与配对均未改善 | 裁决：不转默认、不扫权重/层/λ、不延长、不扩大 B | [损失目标][] |
| 2026-12-07 | [C45](../../../experiments/2026-12-07_c45-ce-calibration/README.md) | C45 CE 校准、直接文本可读性与逐 token ridge：未发现被难度偏置掩盖的强配对 | 裁决：不把弱 CE 间隔归因于 caption 难度加性偏置，不据此新增校准损失或继续… | — |
| 2026-12-07 | [C42](../../../experiments/2026-12-07_c42-native-pool/README.md) | C42 原生 pooler 逐对余弦保持：教师方向可拟合，但未恢复配对/检索 | 裁决：不转默认、不扫权重/eps、不延长、不扩大 B | [Encoder/主干][] |
| 2026-12-07 | [C34](../../../experiments/2026-12-07_c34-native-ridge/README.md) | C34 JEPA pooled Z→原生 SigLIP 教师 ridge：高读出余弦，不恢复配对 | 裁决：不进入 pooled ridge/蒸馏扫参 | [损失目标][]、[Encoder/主干][] |
| 2026-12-07 | [C27](../../../experiments/2026-12-07_c27-allmask-cf/README.md) | C27 全 mask query + other-source CE margin：single-other… | 裁决：不转默认、不扫权重/margin、不延长、不扩大 B | [Decoder 源消费][]、[损失目标][] |
| 2026-12-07 | [C25](../../../experiments/2026-12-07_c25-zero-util/README.md) | C25 zero-attention source utility：候选 CE 间隔小正… | 裁决：不转默认、不扫权重/margin、不延长 | [Decoder 源消费][] |
| 2026-12-07 | [C24](../../../experiments/2026-12-07_c24-token-set/README.md) | C24 token-set 检索：高秩 Z 上未发现 pooled 均值掩盖的稳定局部对应 | 裁决：不实现 Chamfer/top-k 训练损失，不扫 k/温度/中心方式，不扩大 B | [Encoder/主干][] |
| 2026-12-06 | [2026-12-06_teacher-predictability](../../../experiments/2026-12-06_teacher-predictability/README.md) | Student pooled Z → SigLIP 教师：线性可预测性与配对排序探针 | — | [Encoder/主干][] |
| 2026-12-06 | [2026-12-06_centered-cross-pred](../../../experiments/2026-12-06_centered-cross-pred/README.md) | 序列内中心化 cross-prediction：双 seed 短训与预训练检索参照 | — | [归一化/尺度][]、[损失目标][] |
| 2026-12-06 | [C14](../../../experiments/2026-12-06_c14-context-reconstruction/README.md) | C14 masked-context 重建：训练 CE/MSE 下降，但文本几乎不使用可见上下文… | 裁决：不转默认、不扫权重、不延长同一配方 | [反塌缩/几何][]、[损失目标][]、[Decoder 输出][] |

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
