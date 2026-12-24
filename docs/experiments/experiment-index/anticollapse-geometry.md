# 反塌缩、表示几何与谱健康

> **关注问题**：反塌缩与表示几何：PR/参与比、谱势/能量、有效秩/rank、尾塌/共模/方差/高阶/健康、token 几何与 dead dims、各类 PR 守卫（token/window/between-mean/FIFO）与几何门禁诊断。
> **相关方向**：[Encoder、主干与池化/序列结构](encoder-trunk-pooling.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[训练、优化器、调度与恢复](training-optimizer.md)、[读出、线性探针与检索/语义测量](readout-probe.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **62** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-20 | [C794](../../../experiments/2026-12-20_c794-b1-psi-gate-multisplit/README.md) | C794 B=1 Ψ_gate 三 split seed 本地复验 | `psi_gate_multisplit_pass`：3/3 seeds G0–G4 全 PASS；escape `.959/.983/.972`、effrank/r `+.105/+.106/+.102`、trace `.980/.983/.998` | [读出/探针][]、[记忆/矩][] |
| 2026-12-20 | [C788](../../../experiments/2026-12-20_c788-b1-trace-anchored-gated-soft-rank-cpu-gate/README.md) | C788 B=1 Ψ_gate CPU 机制门（迹锚定门控软秩势） | `cpu_validation_pass`：G0 PASS；λ_tr=3、λ_gate=.0274 匹配 T=1.0365；两臂 G1–G4 全 PASS（Ψ_gate escape .959、effrank/r +.105、trace .980） | [读出/探针][]、[记忆/矩][] |
| 2026-12-20 | [C787](../../../experiments/2026-12-20_c787-b1-dshape-vs-phi-matched-gradient-gate/README.md) | C787 B=1 D_shape vs Φ 等加权形状梯度范数机制门 | `no_dshape_advantage_at_matched_norm`：G0 PASS；T=1.0365、λ_Φ=7.08/λ_D=.56；两臂 trace ratio .233/.208 FAIL G2；D_shape 另 FAIL G1 escape .151<.25；G3/G4 PASS | [读出/探针][]、[记忆/矩][] |
| 2026-12-20 | [C769](../../../experiments/2026-12-20_c769-train-cap-long-horizon-initpatch-freshstream/README.md) | C769 训练期硬 cap 1.95 + init patch + fresh stream 长程（CG-C 检验） | `semantic_fail`：G0/G1/G2/G3/G4/G5 PASS，仅 G1 NI vs C753 FAIL（val top1 `.68066<.6821`、`pr_txt 43.233<43.7`；eval `pr_txt 47.536<48.9`）；CG-C 未满足 | [读出/探针][]、[Decoder 源消费][]、[数据/评测][] |
| 2026-12-20 | [C774](../../../experiments/2026-12-20_c774-b1-anchored-pr-cross-ckpt/README.md) | C774 B=1 迹锚定形状势跨 checkpoint/跨步数复验（5 个冻结 ckpt） | `anchored_shape_cross_ckpt_partial`：3/5 ckpt G0–G4 全 PASS；G2 5/5 PASS（增益 `+.13759/+.11275/+.11666/+.13598/+.14378`、trace ratio `.9527/.9739/.9506/.9835/.9759`）；C753/C767 仅 G3 FAIL（identity EMA rel err `.7235/.7018>.70` 本身超门）；不调阈值 | [读出/探针][]、[记忆/矩][] |
| 2026-12-20 | [C773](../../../experiments/2026-12-20_c773-b1-anchored-pr-multisplit/README.md) | C773 B=1 迹锚定参与率形状势 Ψ 的三 split seed 稳健性复验 | `anchored_shape_multiseed_pass`：3/3 split seeds G0–G4 全 PASS；`effrank/r` 增益 `+0.116655/+0.110222/+0.110041`、trace ratio `.95055/.98013/.95791`、Φ ratio `.85968/.86775/.86834`、retrieval top1 `.859375/.851563/.835938` 均过门；仅机制门不转生产 | [读出/探针][]、[记忆/矩][] |
| 2026-12-20 | [C772](../../../experiments/2026-12-20_c772-b1-anchored-participation-ratio-shape-gate/README.md) | C772 B=1 迹锚定参与率形状势 Ψ=r²(Φ+(S/S_ref−1)²) 机制门（冻结特征适配器） | `mechanism_gate_pass_local`：G0–G4 全 PASS；`effrank/r .16867→.28533`（`+0.11666`）、Φ ratio `.85968`、L_r ratio `.47930`、trace ratio `.95055`（预注册 `[0.75,1.25]`）、retrieval top1 不变；仅机制门不转生产 | [读出/探针][]、[记忆/矩][] |
| 2026-12-20 | [C771](../../../experiments/2026-12-20_c771-b1-participation-ratio-shape-gate-scaled/README.md) | C771 B=1 秩亏量缩放 Φ 的预声明两臂（rΦ 与 r²Φ；冻结特征适配器） | `mechanism_gate_pass_local`（仅 arm r²）：arm r G2 FAIL `+0.009591`；arm r² G0–G4 PASS、`effrank/r .16867→.40362`（`+0.234951`）、Φ ratio `.71738`，但 adapted trace `12.6605→3.1001`、sm total loss 末值 `5.0299` 非健康，仅机制证据不转生产 | [读出/探针][]、[记忆/矩][] |
| 2026-12-20 | [C770](../../../experiments/2026-12-20_c770-b1-participation-ratio-shape-gate/README.md) | C770 B=1 参与率形状势 Φ=1−PR/r 本地 CPU 机制门（C765 对照） | `mechanism_gate_fail_or_mechanical_fail`：G0/G1/G3/G4 PASS、G2 FAIL（`effrank/r .16867→.16929`、`+0.000615<+0.02`，Φ ratio `.99926`）；诊断：未加权 `‖∇Φ‖=0.1298` vs `‖∇L_r‖=7.3554`（56.7×）、加权 shape `0.00260` vs memory `0.02922` | [读出/探针][]、[记忆/矩][] |
| 2026-12-20 | [C761](../../../experiments/2026-12-20_c761-b1-estimability-boundary/README.md) | C761 B=1 反塌缩可估计性边界本地只读诊断（冻结 C749 val512 text_z） | `boundary_confirmed_local`：G0–G6 全 PASS；逐样本秩 `≤L−1<d`、`full_gauss` 均值 `1.1071` vs 地板 `0.9258`、`L_r` 均值 `2.5693`、一阶差分 `0.0`（float64 二次项相对误差 `8.2e-8`）、MMD² 原点严格极小、EMA `max_lag .6774≤2.0` | [读出/探针][]、[记忆/矩][] |
| 2026-12-20 | [C765](../../../experiments/2026-12-20_c765-b1-mechanism-gate-stable/README.md) | C765 B=1 逃逸—成形—记忆机制门稳定化复跑（C764 优化器尺度修正；冻结特征适配器） | `mechanism_gate_fail_or_mechanical_fail`：G0/G1/G3/G4 PASS（escape 方差比 `.827`、EMA rel err `.616`、retrieval 不变、B=1 累积差 0）；G2 FAIL 仅 effrank `+0.0097 < +0.02`（`L_r` ratio `.7395≤.95`） | [读出/探针][]、[记忆/矩][] |
| 2026-12-20 | [C764](../../../experiments/2026-12-20_c764-b1-mechanism-gate/README.md) | C764 B=1 逃逸—成形—记忆机制门（冻结 C749 特征残差适配器；Adam lr=1e-2） | `mechanism_gate_fail_or_mechanical_fail`：G0/G1 PASS（collapse 点 shape 梯度 0、escape grad `15.8`、方差比 `1.032`）；G2/G3/G4 FAIL（稠密 A 上 Adam 首步范数跳变 2.56、`\|A\|` 漂到 ~16、loss `0.53→15.09`） | [读出/探针][]、[记忆/矩][] |
| 2026-12-20 | [C758](../../../experiments/2026-12-20_c758-inference-cap-c753/README.md) | C758 C753 step1800 权重推断硬 cap 1.95 | `inference_cap_health_restored_semantic_preserved_pass`：全门 PASS；G5 `.374`、语义同 C753、G4 own CE `5.167/5.585`、source ΔCE `.460/.404` | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C757](../../../experiments/2026-12-20_c757-no-cap-continuation-control/README.md) | C757 C753→step2100 无 cap 续训对照 | `continuation_only_ce_drift`：G0/G1/G6/G2/G3 PASS；G4 natural own CE `5.275/5.765` 与 C755/C756 几乎一致 → CE 代价来自续训本身非 cap；G5 如预期 `.526` FAIL | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C756](../../../experiments/2026-12-20_c756-soft-msg-cap-s2100/README.md) | C756 C753→step2100 保序软饱和消息 cap（rho=1.95 soft） | `soft_cap_health_fail`：G5 恢复 `.304`、语义非劣（val `.6963`/eval `.6475`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.107/+.161`（与 C755 硬 cap 近似）；source ΔCE `.551/.489` | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C755](../../../experiments/2026-12-20_c755-relative-msg-cap-s2100/README.md) | C755 C753→step2100 相对消息 cap（rho=1.95 hard） | `relative_cap_health_fail`：G5 恢复 `.374`、语义非劣（val `.6973`/eval `.6470`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.104/+.156`；source ΔCE 升至 `.570/.510` | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-20 | [C753](../../../experiments/2026-12-20_c753-semantic-long-horizon-train28k/README.md) | C753 长步 horizon（train28k 不重叠） | `semantic_long_horizon_health_fail`：G0/G1/G6/G2–G4 PASS，G5 仅 `msg/h .461>.40` FAIL；val512 centered `.6387→.7021`、eval1024 `.5635→.6401`，对 g cos `.909/.958`/`.916/.961`，source ΔCE `.529/.467`；29k/val1k 重叠审计修正 | [语义对齐][]、[读出/探针][] |
| 2026-12-20 | [C752](../../../experiments/2026-12-20_c752-zout-buffer-trajectory-diagnostic/README.md) | C752 z_output_center buffer 轨迹仪表化诊断（C749 step600 续训 50 步记录 m_t/μ_t） | COMPLETED（仪表化诊断，无模型门）— 预注册 `noise_dominated`/`no_predictor_gain`；事后慢方向：残余沿 u 在 ~5–10 步衰减（fast transient），非慢漂移；mode probe 排除 train/eval/bf16 | [语义对齐][]、[读出/探针][] |
| 2026-12-19 | [C750](../../../experiments/2026-12-19_c750-zmean-residual-decomposition/README.md) | C750 eval 残余均值只读分解（C749 step600 seed44；`r_eval=A+B+C`） | COMPLETED（只读，无门）— `lag_dominant`：image val512 `proj_C .916`、‖C‖ 1.466、‖A‖ .636、‖B‖ .039；text `proj_C .991`、‖C‖ 1.680；有序/打乱与 flip 非主项；‖C‖≈3.0–3.1× EMA 预测 | [语义对齐][]、[读出/探针][] |
| 2026-12-19 | [C749](../../../experiments/2026-12-19_c749-semantic-mean-centering-s600-seed44/README.md) | C749 C746 配方 seed44 step300→600 长步复现（三 seed 补齐） | `seed44_long_horizon_semantic_mean_centering_pass`（G0–G6 PASS）：val512 mean energy fraction `.0244/.0215`、mean_norm `1.448/1.590`、mean/centered `.158/.148`、raw `.5938/.6523`；source/ICB/geometry/path split PASS | [语义对齐][]、[损失目标][] |
| 2026-12-19 | [C751](../../../experiments/2026-12-19_c751-dynamic-prototype-frozen/README.md) | C751 无固定 K 动态原型辅助目标（C747 冻结特征，严格不重叠 fit 986/eval 512，3 seeds×300） | `dynamic_proto_collapse_fail`（G0/G2 PASS、G1 FAIL：dead `.4849`、max share `.1094`、entropy `.7521`、m_final `51.3`；continuous raw `.1898` vs dynamic `.1823`） | [损失目标][]、[读出/探针][] |
| 2026-12-19 | [C748](../../../experiments/2026-12-19_c748-semantic-mean-centering-s600-seed43/README.md) | C748 C746 配方 seed43 step300→600 长步复现 | `seed43_long_horizon_semantic_mean_centering_pass`（G0–G6 PASS）：val512 mean energy fraction `.0352/.0237`、mean_norm `1.758/1.653`、mean/centered `.191/.156`、raw `.5957/.6738`；source/ICB/geometry/path split PASS | [语义对齐][]、[损失目标][] |
| 2026-12-19 | [C747](../../../experiments/2026-12-19_c747-semantic-mean-centering-s600/README.md) | C747 C746 step300→600 长步续训（resume，schedule_steps=300） | `long_horizon_semantic_mean_centering_pass`（G0–G6 PASS）：val512 mean energy fraction `.0294/.0201`、mean_norm `1.591/1.528`、mean/centered `.174/.143`、raw `.6074/.6543`；source/ICB/geometry/path split PASS | [语义对齐][]、[损失目标][] |
| 2026-12-19 | [C746](../../../experiments/2026-12-19_c746-semantic-mean-centering/README.md) | C746 semantic-pool 因果 running-mean 去共模（C696+`z_output_center=1`，300 步） | 字面 `centering_mechanism_fail`（G6 ratio 方向写反 erratum）；G0–G5 PASS：val512 mean energy fraction `.665/.540→.0439/.0366`、raw `.2988/.4062→.5410/.5879`、source/ICB/geometry PASS；意图方向 G6 通过 | [语义对齐][]、[损失目标][] |
| 2026-12-19 | [C745](../../../experiments/2026-12-19_c745-native-z-readonly-diagnostic/README.md) | C745 原生 Z 语义/反塌缩只读诊断（共模、分层、保护帧/后验帧、教师上限） | COMPLETED（只读，无门）— c626/p0h/bridge 共模承载 raw 余弦且内容项 .000–.002；C696 centered_pure .138–.142、centered−raw +.2334/+.2505；W_raw(frontend) .56/.76 vs 原生近 chance；native centered .498/.586 低于教师 JL-LN .675/.724；train 均值迁移 val512 .5820≈.5859 | [语义对齐][]、[读出/探针][] |
| 2026-12-19 | [C742](../../../experiments/2026-12-19_c742-prototype-auxiliary-smallbatch/README.md) | C742 B=1 跨 step 队列 Sinkhorn 均衡 prototype 辅助目标（冻结 c626 特征 + 投影头，3 seeds×300） | 裁决：`prototype_balanced_collapse_fail`（G0/G2/G3 PASS、G1 FAIL：dead `.9661`、entropy `.2099`、max share `.5938`；naive 复现 `.9102/.1540`；Sinkhorn 列和均衡但目标推平后学生 argmax usage 仍塌） | [损失目标][]、[读出/探针][] |
| 2026-12-19 | [C701](../../../experiments/2026-12-19_c701-c687-residual-msa-decompose/README.md) | C701 C687 残差几何差距分解只读诊断 | 完成；flattened `.5693`、per-token `.254` 非局部化；JEPA 对角敏感度 `1.04–1.32×` DINO；差距为分布式各向异性；详见 README | [读出/探针](./readout-probe.md)、[Encoder/主干](./encoder-trunk-pooling.md) |
| 2026-12-18 | [C687](../../../experiments/2026-12-18_c687-c685-residual-msa/README.md) | C687 冻结 dense-patch 残差 MSA spectral-ratio 只读诊断 | 完成；residual vs DINOv2 `.5694` vs null `.2291`（diff `+.3403`，100% 正）；共模近状态不变；raw≈residual；详见 README | [读出/探针](./readout-probe.md)、[Encoder/主干](./encoder-trunk-pooling.md) |
| 2026-12-18 | [C676](../../../experiments/2026-12-18_c676-sap-semantic-pool/README.md) | C676 SAP 语义注意力池化均值通道（冻结 SigLIP2 hidden 单查询无 value-proj… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C664](../../../experiments/2026-12-18_c664-common-mode-origin/README.md) | C664 共模成因只读诊断（每样本均值近常数、中心化与源消费反事实） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C662](../../../experiments/2026-12-18_c662-icb-scale-diagnosis/README.md) | C662 C661 ICB 尺度/中心化只读诊断（global-mean 主导、CE 塌缩捷径、梯度量级） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C661](../../../experiments/2026-12-18_c661-contemporary-donor-icb/README.md) | C661 当代 donor provenance 修复的 ICB 100 步（几何 G3 复验） | 状态：COMPLETED | [语义对齐][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C660](../../../experiments/2026-12-18_c660-icb-gap-diagnosis/README.md) | C660 C659 ICB gap 只读诊断（fresh/stale donor、TB 全步、数据协议） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C659](../../../experiments/2026-12-18_c659-head-restored-icb/README.md) | C659 恢复 p0h 兼容文本头 rank16 + 守卫 + ICB 100 步（几何复验） | 状态：COMPLETED | [语义对齐][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C658](../../../experiments/2026-12-18_c658-collapse-decomposition/README.md) | C658 C657 protection-off 塌缩分层分解（frontend/head/core… | 状态：COMPLETED（只读诊断） | [语义对齐][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-17 | [C657](../../../experiments/2026-12-17_c657-icb-protection-off/README.md) | C657 关闭坐标保护 + between-mean FIFO/token PR 守卫 + ICB 100 步 | 状态：COMPLETED | [语义对齐][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-17 | [C649](../../../experiments/2026-12-17_c649-transformer-qk-norm-seed-variance/README.md) | C649 transformer × QK 归一化：两 seed 方差裁决（未复现 C645） | 裁决：不支持 QK 归一化提升 transformer（也不支持它会稳定地拖差，CI 都跨 0） | [归一化/尺度][]、[Encoder/主干][]、[训练/优化][] |
| 2026-12-17 | [C639](../../../experiments/2026-12-17_c639-c638-ema-natural-multiseed/README.md) | C639 EMA 共训 PR 守卫：自然 caption、seed42/43 配对验证 | 状态：COMPLETED | [记忆/矩][]、[训练/优化][] |
| 2026-12-17 | [C630](../../../experiments/2026-12-17_c630-c625-cotrain-adaptive-fifo/README.md) | C630 共训 PR 守卫：充分统计量 FIFO 与 EMA 有效样本 | 状态：6 个 200 步臂全部 COMPLETE | [记忆/矩][] |
| 2026-12-17 | [C622](../../../experiments/2026-12-17_c622-wraw-200step/README.md) | C622 固定 curriculum 200 步剂量检验——源消费 G1 512 显著增强（+.0399）… | 状态：COMPLETED | [语义对齐][]、[Decoder 源消费][]、[损失目标][] |
| 2026-12-17 | [C611](../../../experiments/2026-12-17_c611-cloze-mean-pr-200b/README.md) | C611 C609 配方真 200 步 + pre/post-refit 双测（C610 修正） | 状态：COMPLETED | — |
| 2026-12-17 | [C609](../../../experiments/2026-12-17_c609-cloze-mean-pr/README.md) | C609 全 encoder 共训 + 窗口总协方差 PR 守卫 + 图像序列均值 FIFO PR… | 状态：COMPLETED | [记忆/矩][]、[Encoder/主干][] |
| 2026-12-17 | [C608](../../../experiments/2026-12-17_c608-cloze-window-total-pr/README.md) | C608 全 encoder 共训 + 跨样本 FIFO 窗口总协方差 PR 守卫（C607 续） | 状态：COMPLETED | [记忆/矩][]、[Encoder/主干][] |
| 2026-12-17 | [C607](../../../experiments/2026-12-17_c607-cloze-fullencoder-prguard/README.md) | C607 全 encoder 共训 + token 最小参与比铰链保护（C606 续） | 状态：COMPLETED | [Encoder/主干][] |
| 2026-12-17 | [C606](../../../experiments/2026-12-17_c606-cloze-unfreeze-prguard/README.md) | C606 shared_online 共训 + token 最小参与比铰链保护（C600 续） | 状态：COMPLETED | — |
| 2026-12-17 | [C600](../../../experiments/2026-12-17_c600-cloze-unfreeze-shared/README.md) | C600 共享主干共训测试（C599 续）：只解冻 shared_online 的稳定性与反塌缩 | 状态：COMPLETED | [Encoder/主干][] |
| 2026-12-16 | [2026-12-16_qwen35-08b-content-audit](../../../experiments/2026-12-16_qwen35-08b-content-audit/README.md) | Qwen3.5-0.8B 内容几何与“重复记录”只读审计 | — | [数据/评测][] |
| 2026-12-16 | [2026-12-16_g5-drift-geometry-v119](../../../experiments/2026-12-16_g5-drift-geometry-v119/README.md) | G5/v119：跨 ckpt 漂移的几何——不是"只是平移" | — | [多模态接入][]、[训练/优化][] |
| 2026-12-16 | [2026-12-16_g2-vicreg-subspace-v98](../../../experiments/2026-12-16_g2-vicreg-subspace-v98/README.md) | G2/v98：VICReg 修好塌缩，但共享空间仍过不了帧门（真实 token 特征，只读） | — | — |
| 2026-12-16 | [2026-12-16_g2-tap-frame-v101](../../../experiments/2026-12-16_g2-tap-frame-v101/README.md) | G2/v101：有对应、但没有帧——同一个估计器在四个读出位置上都说"没有正交帧"（真实特征，只读） | — | [语义对齐][]、[读出/探针][]、[数据/评测][] |
| 2026-12-16 | [2026-12-16_g2-scale-floor-v102](../../../experiments/2026-12-16_g2-scale-floor-v102/README.md) | G2/v102：正交帧残差的尺度下界，以及"为什么被拒"的原因诊断 | — | [归一化/尺度][] |
| 2026-12-16 | [2026-12-16_g2-real-cca-probe-v91](../../../experiments/2026-12-16_g2-real-cca-probe-v91/README.md) | G2/v91：CCA / 岭桥共享子空间里也没有可认证的正交帧（真实特征，只读） | — | [语义对齐][]、[读出/探针][]、[多模态接入][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_g2-mlp-subspace-v97](../../../experiments/2026-12-16_g2-mlp-subspace-v97/README.md) | G2/v97：容量不是瓶颈——MLP 只比线性好 2%，朴素共享编码器会塌缩（真实 token 特征，只读） | — | — |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v87](../../../experiments/2026-12-16_dynamics-gauge-toy-v87/README.md) | G4/v87：适配器的两类参数化——自由线性 vs 正交 Procrustes（DEV §2.2.124.5） | — | [Encoder/主干][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v86](../../../experiments/2026-12-16_dynamics-gauge-toy-v86/README.md) | G2/v86：适配器路由只认证正交帧；非正交关系靠残差门拒绝，白化后恢复（DEV §2.2.124.5） | — | [Encoder/主干][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v74](../../../experiments/2026-12-16_dynamics-gauge-toy-v74/README.md) | G2/v74：谱越陡，$\kappa$ 指数越高（幂律谱 $\approx0.75$，几何谱 $0.59$… | — | [Gauge/故障][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v55](../../../experiments/2026-12-16_dynamics-gauge-toy-v55/README.md) | G4/v55：残差对正交漂移恒不变，真实特征上正交帧估计不可用（DEV §2.2.155 /… | — | [Gauge/故障][] |
| 2026-12-16 | [C575](../../../experiments/2026-12-16_c575-trajectory-budget-geometry/README.md) | C575 轨迹预算与“黎曼优势”证伪：深度收敛，但 CE/几何选择无确认收益 | 裁决：在这个 Flow 训练来源未证实的 velocity 基线上，数值截断随步数下降… | [动力学/Flow][]、[训练/优化][] |
| 2026-12-16 | [C558](../../../experiments/2026-12-16_c558-text-pr-guard-200/README.md) | C558 文本侧池化 PR 守卫（200 步）：反塌缩单变量臂（standby） | 状态：已预注册、脚本就绪 | [Encoder/主干][] |
| 2026-12-16 | [C557](../../../experiments/2026-12-16_c557-text-mask-ratio-200/README.md) | C557 文本侧掩码剂量（200 步）：反塌缩单变量臂 | 状态：已预注册、脚本就绪、待空机 | — |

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
[数据/评测]: data-eval-protocol.md
[训练/优化]: training-optimizer.md
[区域 Grounding]: region-grounding.md
