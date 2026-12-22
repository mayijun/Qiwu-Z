# 反塌缩、表示几何与谱健康

> **关注问题**：反塌缩与表示几何：PR/参与比、谱势/能量、有效秩/rank、尾塌/共模/方差/高阶/健康、token 几何与 dead dims、各类 PR 守卫（token/window/between-mean/FIFO）与几何门禁诊断。
> **相关方向**：[Encoder、主干与池化/序列结构](encoder-trunk-pooling.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[训练、优化器、调度与恢复](training-optimizer.md)、[读出、线性探针与检索/语义测量](readout-probe.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **206** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-21 | [C812](../../../experiments/2026-12-21_c812-joint-gate-wcrta-longhorizon/README.md) | C812 WC-RTA+cap 四臂长程联合门（seed44/43 × cap1.95/0，C749 s600→s1800，fresh stream） | 联合门 `c812_joint_gate_fail`：两 cap-on 臂 G4 图像有效秩绝对门失败（四臂 `pr_img` 21.9–22.9<25、/C749 `.54–.57<.80`），文本秩/trace 与 G0/G1/G2 绝对/G3/G5 全过；cap 裁决 `cap_seed_mixed_or_inconclusive`；C819 μ/r 归因示主要为不可预测残差收缩，不改裁决 | [读出/探针][]、[Decoder 源消费][]、[损失目标][] |
| 2026-12-21 | [C819](../../../experiments/2026-12-21_c819-c812-predictable-residual-attribution/README.md) | C819 C812 两臂 μ/r 子空间归因：残差收缩、可预测分量保留 | 冻结 `mixed_partial_attribution`（S 因 trace fraction 分母稀释未触发）；证据 residual shrink + predictable preserved：8/8 preserved、0 collapse，残差 trace `.54–.57×`、private trace `.31–.46×`；G4 两臂仅 img PR 同步 FAIL；不改门 | [读出/探针][]、[损失目标][] |
| 2026-12-20 | [C794](../../../experiments/2026-12-20_c794-b1-psi-gate-multisplit/README.md) | C794 B=1 Ψ_gate 三 split seed 本地复验 | `psi_gate_multisplit_pass`：3/3 seeds G0–G4 全 PASS；escape `.959/.983/.972`、effrank/r `+.105/+.106/+.102`、trace `.980/.983/.998` | [读出/探针][]、[记忆/矩][] |
| 2026-12-20 | [C788](../../../experiments/2026-12-20_c788-b1-trace-anchored-gated-soft-rank-cpu-gate/README.md) | C788 B=1 Ψ_gate CPU 机制门（迹锚定门控软秩势） | `cpu_validation_pass`：G0 PASS；λ_tr=3、λ_gate=.0274 匹配 T=1.0365；两臂 G1–G4 全 PASS（Ψ_gate escape .959、effrank/r +.105、trace .980） | [读出/探针][]、[记忆/矩][] |
| 2026-12-20 | [C787](../../../experiments/2026-12-20_c787-b1-dshape-vs-phi-matched-gradient-gate/README.md) | C787 B=1 D_shape vs Φ 等加权形状梯度范数机制门 | `no_dshape_advantage_at_matched_norm`：G0 PASS；T=1.0365、λ_Φ=7.08/λ_D=.56；两臂 trace ratio .233/.208 FAIL G2；D_shape 另 FAIL G1 escape .151<.25；G3/G4 PASS | [读出/探针][]、[记忆/矩][] |
| 2026-12-20 | [C769](../../../experiments/2026-12-20_c769-train-cap-long-horizon-initpatch-freshstream/README.md) | C769 训练期硬 cap 1.95 + init patch + fresh stream 长程（CG-C 检验） | `semantic_fail`：G0/G1 centering/improvement/G6/G2/G3/G4/G5 全 PASS（`msg/h .365656/.361177`、own CE `5.1043/5.4711` 比 C753 低 `−.0654/−.1198`）；仅 G1 NI vs C753 FAIL（val top1 `.68066<.6821`、`pr_txt 43.233<43.7`；eval 仅 `pr_txt 47.536<48.9`）；CG-C 仍未满足 | [读出/探针][]、[Decoder 源消费][]、[数据/评测][] |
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
| 2026-12-18 | [C684](../../../experiments/2026-12-18_c684-sap-rta-only-stopgrad-300/README.md) | C684 SAP + RTA-only + stop-grad 300 步 | COMPLETED — `source_health_fail`（G0–G3 PASS、G4 FAIL；centered trace `74.7/91.3`、PR/d `.113/.101`；source512 CI 跨 0） | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[读出/探针][]、[Decoder 源消费][] |
| 2026-12-18 | [C687](../../../experiments/2026-12-18_c687-c685-residual-msa/README.md) | C687 冻结 dense-patch 残差 MSA spectral-ratio 只读诊断 | 完成；residual vs DINOv2 `.5694` vs null `.2291`（diff `+.3403`，100% 正）；共模近状态不变；raw≈residual；详见 README | [读出/探针](./readout-probe.md)、[Encoder/主干](./encoder-trunk-pooling.md) |
| 2026-12-18 | [C676](../../../experiments/2026-12-18_c676-sap-semantic-pool/README.md) | C676 SAP 语义注意力池化均值通道（冻结 SigLIP2 hidden 单查询无 value-proj… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C675](../../../experiments/2026-12-18_c675-raw-teacher-anchor/README.md) | C675 Raw token-mean teacher-anchor regression（RTA）+ M4… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C669](../../../experiments/2026-12-18_c669-fast-zcenter/README.md) | C669 B1-fast μ：Z 输出端结构性因果 running-mean W=50 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C665](../../../experiments/2026-12-18_c665-z-output-center/README.md) | C665 Z 输出结构性因果 running-mean 去共模 B1 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C664](../../../experiments/2026-12-18_c664-common-mode-origin/README.md) | C664 共模成因只读诊断（每样本均值近常数、中心化与源消费反事实） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C663](../../../experiments/2026-12-18_c663-centered-icb/README.md) | C663 C661 当代 donor + 因果 running-mean 中心化 ICB 双臂 100… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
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
| 2026-12-17 | [C610](../../../experiments/2026-12-17_c610-cloze-mean-pr-200/README.md) | C610 C609 配方 200 步单 epoch 尝试（未达 200 步；暴露重标定依赖） | 状态：INCOMPLETE / INVALID（G0 FAIL：WARN only 188… | [读出/探针][] |
| 2026-12-17 | [C609](../../../experiments/2026-12-17_c609-cloze-mean-pr/README.md) | C609 全 encoder 共训 + 窗口总协方差 PR 守卫 + 图像序列均值 FIFO PR… | 状态：COMPLETED | [记忆/矩][]、[Encoder/主干][] |
| 2026-12-17 | [C608](../../../experiments/2026-12-17_c608-cloze-window-total-pr/README.md) | C608 全 encoder 共训 + 跨样本 FIFO 窗口总协方差 PR 守卫（C607 续） | 状态：COMPLETED | [记忆/矩][]、[Encoder/主干][] |
| 2026-12-17 | [C607](../../../experiments/2026-12-17_c607-cloze-fullencoder-prguard/README.md) | C607 全 encoder 共训 + token 最小参与比铰链保护（C606 续） | 状态：COMPLETED | [Encoder/主干][] |
| 2026-12-17 | [C606](../../../experiments/2026-12-17_c606-cloze-unfreeze-prguard/README.md) | C606 shared_online 共训 + token 最小参与比铰链保护（C600 续） | 状态：COMPLETED | — |
| 2026-12-17 | [C600](../../../experiments/2026-12-17_c600-cloze-unfreeze-shared/README.md) | C600 共享主干共训测试（C599 续）：只解冻 shared_online 的稳定性与反塌缩 | 状态：COMPLETED | [Encoder/主干][] |
| 2026-12-16 | [2026-12-16_qwen35-08b-content-audit](../../../experiments/2026-12-16_qwen35-08b-content-audit/README.md) | Qwen3.5-0.8B 内容几何与“重复记录”只读审计 | — | [数据/评测][] |
| 2026-12-16 | [2026-12-16_image-gauge-ema-warmup-300](../../../experiments/2026-12-16_image-gauge-ema-warmup-300/README.md) | EMA 谱守卫 warmup 校正版 300 步（gauge_ema_norm300） | 状态：已完成 · G2/G5/G6 PASS，G1/G3/G4 FAIL（阴性） | [记忆/矩][]、[Gauge/故障][] |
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
| 2026-12-15 | [2026-12-15_zid-frame-audit](../../../experiments/2026-12-15_zid-frame-audit/README.md) | zid200 帧审计与力分解：identity 读出既没有定帧，也没有可辨识换帧；瓶颈是共模饱和 | 状态：完成 | [归一化/尺度][]、[读出/探针][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_wpa-guard-300](../../../experiments/2026-12-15_wpa-guard-300/README.md) | WPA + 图像 PR 守卫 300 步：留出词检验 | 状态：待运行（排在 cone+guard 之后） | — |
| 2026-12-15 | [2026-12-15_sam-region-p0](../../../experiments/2026-12-15_sam-region-p0/README.md) | SAM 数据侧 region 掩码 P0（只读几何对照） | 状态：探索性只读，未训练、未改默认配置、未产生新能力 | [数据/评测][]、[区域 Grounding][] |
| 2026-12-15 | [2026-12-15_rmm-geometry-audit](../../../experiments/2026-12-15_rmm-geometry-audit/README.md) | RMM / 数据支撑几何对 JEPA 的可迁移性审计 | — | [损失目标][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_recipe-pr-guard-300](../../../experiments/2026-12-15_recipe-pr-guard-300/README.md) | 配方级图像 PR 守卫 300 步：配方增益是否依赖秩收缩 | 状态：运行中（ctrl300_prg20 于 05:26:23 启动；ctrl300_prg50… | — |
| 2026-12-15 | [2026-12-15_image-gauge-guard-300](../../../experiments/2026-12-15_image-gauge-guard-300/README.md) | 固定帧 + binding population 守卫 300 步 | 状态：已排队（跟踪臂 T1–T5 全 FAIL ⇒ 按决定规则回退固定帧） | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_image-gauge-ema-guard-300](../../../experiments/2026-12-15_image-gauge-ema-guard-300/README.md) | EMA 谱守卫 300 步：把「窗口样本谱」换成「跨 step EMA 谱」 | 状态：已完成 · G1/G2/G3 FAIL、G4/G5/G6 PASS（阴性… | [记忆/矩][]、[Gauge/故障][] |
| 2026-12-15 | [2026-12-15_frozen-readout-metric-toy](../../../experiments/2026-12-15_frozen-readout-metric-toy/README.md) | 冻结共享度量读出：速率谱、度量陷波与子空间限制（2026-12-15） | — | [读出/探针][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v28](../../../experiments/2026-12-15_dynamics-gauge-toy-v28/README.md) | 门控闭环 v28：非等距帧误差、带噪偏置与稳健门控（DEV §2.2.124.3） | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v27](../../../experiments/2026-12-15_dynamics-gauge-toy-v27/README.md) | 门控闭环 v27：失帧塌缩、偏置稳态与每步判据（DEV §2.2.124.3） | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v11](../../../experiments/2026-12-15_dynamics-gauge-toy-v11/README.md) | 动力学定帧 v11：第三参考、多数投票与共模失效（DEV §2.2.124） | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dose400-recipe-guard](../../../experiments/2026-12-15_dose400-recipe-guard/README.md) | 400 步剂量：唯一同时改善 identity 与锚的配方能否继续收益 | 状态：已完成 400 步与固定探针：D1 identity 平台，D2/D3 通过 | [读出/探针][] |
| 2026-12-15 | [2026-12-15_cone-guard-300](../../../experiments/2026-12-15_cone-guard-300/README.md) | 锥 + 图像 PR 守卫 300 步 | 状态：待运行（等 ctrl300_prg50 结束、主机空闲） | [语义对齐][] |
| 2026-12-15 | [2026-12-15_cone-anchor-complement-300](../../../experiments/2026-12-15_cone-anchor-complement-300/README.md) | 锚正交补锥 300 步：把对齐力与冻结锚隔离 | 状态：已完成（A2/A3 fail，池化级对齐关闭），见 §5 | [语义对齐][] |
| 2026-12-15 | [2026-12-15_common-mode-notch-audit](../../../experiments/2026-12-15_common-mode-notch-audit/README.md) | 共模分解与均值方向陷波：只读审计 | — | [数据/评测][] |
| 2026-12-15 | [C488](../../../experiments/2026-12-15_c488-c464-ckpt-official-transfer/README.md) | C488：C464 同配方恢复 run——官方 eval512 几何弱迁移通过，reader/decoder… | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-15 | [C466](../../../experiments/2026-12-15_c466-caption-consensus-target/README.md) | C466：caption 共识中心性是共模信号，不是图像实例选择信号（只读） | 裁决：停止 reliability/consensus-weighted caption 训练方向 | [Gauge/故障][] |
| 2026-12-15 | [C458](../../../experiments/2026-12-15_c458-multipositive-geometry/README.md) | C458：同 scene 多 caption 的集合几何与假负例前提审计（只读，未训练） | 裁决：当前 p0h 直接 Z 的多 caption 训练提案否定停止 | [数据/评测][] |
| 2026-12-15 | [C436](../../../experiments/2026-12-15_c436-ridge-independent-test/README.md) | C436：ridge400 独立行复现——实例迁移通过，反塌缩/语义/decoder 迁移未通过 | 状态：完成 | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-15 | [C403](../../../experiments/2026-12-15_c403-centered-pooled-target/README.md) | C403 池化目标去中心：把共模从优化问题里拿掉 | 状态：100 步完成并释放主机 | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-14 | [2026-12-14_word35-replication-decoupled-geometry](../../../experiments/2026-12-14_word35-replication-decoupled-geometry/README.md) | 35 词复验：把已过门禁的解耦几何配方搬到 35 词 cloze（预注册，待跑） | 状态：已预注册并排队（watcher /tmp/c37xg_watch.sh… | — |
| 2026-12-14 | [2026-12-14_pooled-aux-cotrained-reader](../../../experiments/2026-12-14_pooled-aux-cotrained-reader/README.md) | 弱语义池化辅助 + 共同训练 reader：在“已过门禁”的几何骨架上加语义（预注册，待跑） | 状态：已预注册 | [Decoder 源消费][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-14 | [2026-12-14_modality-gap-rotation](../../../experiments/2026-12-14_modality-gap-rotation/README.md) | 模态间隙是全局正交旋转（只读诊断） | 结论：z_img ≈ R·z_txt + 小内容残差，R 正交 | [多模态接入][] |
| 2026-12-14 | [2026-12-14_gauge-instance-ceiling](../../../experiments/2026-12-14_gauge-instance-ceiling/README.md) | 定帧的实例级天花板：正交 R 把词级 AP 拿走 92%，但实例 top1 仍 ≤0.68% | — | [Gauge/故障][] |
| 2026-12-14 | [2026-12-14_frozen-readout-after-decoupled-geometry](../../../experiments/2026-12-14_frozen-readout-after-decoupled-geometry/README.md) | 解耦几何后的“新鲜冻结读出”验证：Z 本身是否变得更可读（预注册，待跑） | 状态：已预注册并排队 | [读出/探针][] |
| 2026-12-14 | [2026-12-14_cone-text-frame-100](../../../experiments/2026-12-14_cone-text-frame-100/README.md) | 语义锥（文本帧）100 步：把「文本对应 Z 的一个区域」写成 hinge | 状态：2026-12-15 02:25 专用中心修复版 cone_fixedmean_s100… | [语义对齐][]、[区域 Grounding][] |
| 2026-12-14 | [C403](../../../experiments/2026-12-14_c403-reliability-cka-audit/README.md) | C403 重复观测 CKA 可靠性审计：单 caption 显著低估，去共模后绝对对齐仍弱 | 裁决：测量层面部分 reopen | [语义对齐][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-14 | [C402](../../../experiments/2026-12-14_c402-geometry-plus-task/README.md) | C402 几何锚 + 源必要残差任务（联合训练） | 状态：100 步 own/donor 完成，G1 源必要失败，G3 几何保持通过、G4 检索保持失败 | — |
| 2026-12-14 | [C401](../../../experiments/2026-12-14_c401-two-sided-geometry/README.md) | C401 双侧冻结教师几何：token + pooled 等距蒸馏 | 状态：有效 100 步完成（A8 no-mask pooled 修正）：G1/G3/G5 通过… | [损失目标][]、[Encoder/主干][] |
| 2026-12-14 | [C400](../../../experiments/2026-12-14_c400-instance-collapse-attribution/README.md) | C400 实例身份塌缩归因：关掉哪一项主损失能保住 init 的实例方向 | 状态：100 步五臂 + 300 步 no_cross 已完成 | [损失目标][]、[读出/探针][] |
| 2026-12-14 | [C398](../../../experiments/2026-12-14_c398-variance-guarded-relational/README.md) | C398 带方差守卫的二阶目标：z-scored distance correlation 预注册 | — | [记忆/矩][] |
| 2026-12-14 | [C396](../../../experiments/2026-12-14_c396-paired-ref-mean/README.md) | C396 固定参考的配对 caption 均值：让“只拟合共模”不再是最优（400 步完成… | 状态：有效 400 步已完成（2026-12-14 13:13Z，EXIT=0… | [语义对齐][] |
| 2026-12-14 | [C394](../../../experiments/2026-12-14_c394-memory-bank-relational/README.md) | C394 几何审计：reader 确实卡在有效秩/带宽；PR 尾部不稳健；二阶目标预注册 | — | [Decoder 源消费][]、[记忆/矩][]、[数据/评测][] |
| 2026-12-14 | [C391](../../../experiments/2026-12-14_c391-caption-crossmean-guard/README.md) | C391 完整 caption 跨模态均值 + 防塌缩守卫（400 步完成；检索/任务门失败） | 状态：400 步 EXIT=0、ckpt/argv 已验证 | [读出/探针][] |
| 2026-12-14 | [C389](../../../experiments/2026-12-14_c389-geometry-pool17-paired400/README.md) | C389 geometry-only vs pool17：保存 ckpt 的 400… | 状态：已预注册并完成启动前准备 | [Encoder/主干][]、[训练/优化][] |
| 2026-12-14 | [C379](../../../experiments/2026-12-14_c379-alternating-geometry-semantics/README.md) | C379 几何/语义交替冻结：G 相位推秩、S 相位重建读数（待跑） | 状态：驱动与预注册就绪 | [损失目标][] |
| 2026-12-14 | [C377](../../../experiments/2026-12-14_c377-geometry-plus-cotrained-reader/README.md) | C377 稠密几何骨架 + 任务项对 Z 阻断梯度（已完成，准确率门未过） | 状态：主臂与去蒸馏副臂均完成 | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-14 | [C374](../../../experiments/2026-12-14_c374-fixed-readout-features/README.md) | C374 固定正交读出特征蒸馏：给 Z 一条不可被吸收的稠密梯度（待跑） | 状态：已跑（westb4090，两臂 exit 0，租约 L0077 已释放） | [损失目标][]、[读出/探针][]、[训练/优化][] |
| 2026-12-14 | [C370](../../../experiments/2026-12-14_c370-hard-anchor-frontend/README.md) | C370 硬 token 锚 + 图像前端投影解冻：几何保住了，但图像侧几乎不动（已跑） | 状态：已跑（westb4090，exit 0） | [Encoder/主干][] |
| 2026-12-14 | [C367](../../../experiments/2026-12-14_c367-weight-share-400/README.md) | C367 权重份额 0.03 的 400 步延伸：一阶在 300 步见顶（400 步回落）… | 裁决（按 §3 判据矩阵）："G1 下降"分支 ⇒ 一阶读数在 300 步见顶，400 步回落… | [损失目标][] |
| 2026-12-14 | [C366](../../../experiments/2026-12-14_c366-weight-share-300/README.md) | C366 权重份额 0.03 的 300 步延伸：一阶继续上升、几何完全恢复（已跑，EXIT=0） | 裁决：300 步全面优于 100/200 步（一阶 +49%、几何无代价、容量上升、步时不升）⇒… | [损失目标][] |
| 2026-12-14 | [C366](../../../experiments/2026-12-14_c366-concept-set-readout/README.md) | C366 概念集合读出：词宽度真实存在（颜色 κ 38 vs 物体 66），但逐词协方差不改善读出（CPU… | 结论先行：宽度是真的（颜色类 κ≈38，物体类 κ≈66，词级 bootstrap CI 排除… | [记忆/矩][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-pooled-band/README.md) | C364 池化谱带：PR 目标达成（.040→.078）… | 状态：已跑（westb4090，exit 0） | [读出/探针][]、[Encoder/主干][] |
| 2026-12-14 | [C363](../../../experiments/2026-12-14_c363-spectral-floor/README.md) | C363 谱带地板：用构造性 PR 下界换语义读出的几何安全（已实现 + 单测，预注册未跑） | 状态：两臂已跑（nma1a800，exit 0） | [语义对齐][]、[读出/探针][] |
| 2026-12-14 | [C362](../../../experiments/2026-12-14_c362-anticollapse-attribution/README.md) | C362 反塌缩归因（自我更正）：PR/d 下跌是"尾部先塌"（尾 0.27× vs 头 0.65×）… | — | [损失目标][] |
| 2026-12-14 | [C361](../../../experiments/2026-12-14_c361-bridge-memory-staleness/README.md) | C361 桥的矩记忆对陈旧失明：post-hoc 443 行无标签校准 6.59×，ckpt 内在线累积 R… | 结论先行：不可用，但同一 ckpt 的模型本身够用 | [记忆/矩][]、[读出/探针][]、[训练/优化][] |
| 2026-12-14 | [C360](../../../experiments/2026-12-14_c360-soft-anchor-frontend/README.md) | C360 软 token 锚 + 图像前端投影解冻：25 步内秩塌缩，软锚不能保几何（已跑，阴性） | 状态：三条臂已跑（westb4090，exit 0） | [Encoder/主干][] |
| 2026-12-14 | [C354](../../../experiments/2026-12-14_c354-orthogonal-bridge/README.md) | C354 读出接口中心化 + 无标签正交桥：同一冻结锚的图像零样本读数 1.93× → 11.80× | — | [语义对齐][]、[归一化/尺度][]、[读出/探针][] |
| 2026-12-14 | [C351](../../../experiments/2026-12-14_c351-readout-bank/README.md) | C351 配对记忆读出头：机制成立、几何零代价，但 100 步在线 FIFO 因覆盖与陈旧未过门 | — | [记忆/矩][]、[读出/探针][] |
| 2026-12-14 | [C349](../../../experiments/2026-12-14_c349-token-fifo-covariance/README.md) | C349 跨图 token FIFO + 非对角相关惩罚：把软反塌缩升级为秩证书（条件性预注册，未跑） | — | [记忆/矩][] |
| 2026-12-14 | [C347](../../../experiments/2026-12-14_c347-token-variance-floor/README.md) | C347 token 方差下界：软下界减速但不阻止秩塌缩，且压掉源信号（100 步已跑） | 状态：已跑（nma1a800，exit 0） | — |
| 2026-12-14 | [C341](../../../experiments/2026-12-14_c341-whitened-cross-spectrum/README.md) | C341 白化跨模态谱目标：机制级 toy 阴性，缓跑（不占主机时段） | 状态：implemented（opt-in、默认关闭、11 项单测、CPU 冒烟通过）→… | — |
| 2026-12-14 | [C329](../../../experiments/2026-12-14_c329-balanced-frozen-anchor/README.md) | C329 冻结文本锚 + 平衡候选：100 步阴性——任务未学会，但平衡候选保住了 token 谱 | — | [语义对齐][] |
| 2026-12-14 | [C325](../../../experiments/2026-12-14_c325-source-swap-margin/README.md) | C325 源交换重建 margin（qres=0）100 步双臂：阴性；qres=0 让 attention… | — | [Decoder 源消费][]、[损失目标][] |
| 2026-12-14 | [C324](../../../experiments/2026-12-14_c324-residual-vicreg/README.md) | C324 残差 VICReg：100 步阴性——反塌缩完全恢复、词级完全保持，但 instance 检索零变化 | — | [读出/探针][] |
| 2026-12-14 | [C323](../../../experiments/2026-12-14_c323-residual-queue-infonce/README.md) | C323 残差队列 InfoNCE：100 步阴性——类内方差被压掉 3–4.5×，instance… | — | [语义对齐][]、[记忆/矩][]、[损失目标][]、[读出/探针][] |
| 2026-12-14 | [C322](../../../experiments/2026-12-14_c322-instance-residual-audit/README.md) | C322 Instance 残差审计：去掉词类均值后 instance 检索不升——残差不是被共模掩盖的… | — | [语义对齐][]、[读出/探针][]、[数据/评测][] |
| 2026-12-14 | [C313](../../../experiments/2026-12-14_c313-cec-gate0ppp/README.md) | C313 CEC Gate 0‴：公共模态只占三分之一，中心化残差仍未过 | 裁决：Gate 0‴ 未通过 | [归一化/尺度][] |
| 2026-12-13 | [C311](../../../experiments/2026-12-13_c311-vscg-gate0prime/README.md) | C311 VSCG Gate 0′：rank-8 加性残差族没有源特异方向 | 裁决：Gate 0′ 未通过 | — |
| 2026-12-13 | [C308](../../../experiments/2026-12-13_c308-reader-position-message-geometry/README.md) | C308：逐目标位置 reader 消息几何——换图主要产生序列共同偏移 | 裁决：两窗均支持“z_other−z_own 主要是序列共同偏移”的描述：共同能量占… | [Decoder 源消费][] |
| 2026-12-13 | [C301](../../../experiments/2026-12-13_c301-pooled-whitening-direct-retrieval-v2/README.md) | C301 pooled Z 固定白化/去共模：无稳定直接检索收益 | 裁决：未显示稳定收益，不继续扫描 | [读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C289](../../../experiments/2026-12-13_c289-source-candidate-ranking/README.md) | C289 16 候选 source-CE 排序：图像源接近/低于置换机会，clean-text 正对照明显更好 | 裁决：没有观察到正确图像 source 的候选选择能力 | [Decoder 源消费][]、[损失目标][]、[数据/评测][] |
| 2026-12-13 | [C287](../../../experiments/2026-12-13_c287-synthetic-semantic-capacity/README.md) | C287 合成因子能力 sanity check：source 条件使用可增强，raw/共享 pooled… | 裁决：能力混合 / 不支持直接宣布对齐成功 | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-13 | [C278](../../../experiments/2026-12-13_c278-pair-gradient-influence/README.md) | C278 配对梯度影响：去共模排序复现梯度大小，对齐排序受长度驱动 | 裁决：不支持“按去共模梯度大小记忆错题”的强版本 | [语义对齐][]、[训练/优化][] |
| 2026-12-13 | [C276](../../../experiments/2026-12-13_c276-frontend-paired-contrast100/README.md) | C276 pre-core head / final pooled InfoNCE：训练共模上升，双窗口… | 裁决：未显示稳定跨模态收益，不转默认、不扫权重/温度/步数、不延长到 200/400 | [损失目标][]、[读出/探针][]、[Encoder/主干][]、[训练/优化][] |
| 2026-12-13 | [C273](../../../experiments/2026-12-13_c273-paired-ridge-rank-curve/README.md) | C273 配对 ridge 的 SVD 秩曲线：语义低秩、唯一实例排序较高秩 | — | [语义对齐][]、[读出/探针][] |
| 2026-12-13 | [C265](../../../experiments/2026-12-13_c265-raw-core-skip-geometry/README.md) | C265 core-skip 原始几何：只有重拟合 ridge 改善，raw/centered direct… | 裁决：γ=0→2 时，test512 raw direct 仅 1–2 个 top1… | [Decoder 源消费][]、[归一化/尺度][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C257](../../../experiments/2026-12-13_c257-train4096-ridge-fit-generalization/README.md) | C257 train4096 ridge 拟合/泛化与概念审计：可预测的是教师方差，不是配对实例坐标 | 裁决：不是“训练集完全拟合不了”，也不是严重过拟合 | [语义对齐][]、[读出/探针][]、[数据/评测][] |
| 2026-12-13 | [C252](../../../experiments/2026-12-13_c252-caption-prefix-trim-length/README.md) | C252 首 caption deterministic trim：短前缀可复现部分 text PR 下降… | 裁决：证据不足，不能把 C234 的随机 caption 效应单独归因于长度 | — |
| 2026-12-13 | [C250](../../../experiments/2026-12-13_c250-shared-slot/README.md) | C250 共享槽读出 100 步：槽空间 dual 0/2、槽塌缩，raw/居中均未改善 | 裁决：槽空间 eval holdout dual 仅 0/2（门禁 ≥20/103）… | [读出/探针][]、[多模态接入][] |
| 2026-12-13 | [C242](../../../experiments/2026-12-13_c242-teacher-key-hard-neg/README.md) | C242 教师相似度硬负例：损失更低、内容几何不动，门禁失败 | 裁决：硬负例机制有效激活（loss 低于 uniform 子集下界、队列/选择正常）… | [语义对齐][]、[损失目标][] |
| 2026-12-13 | [C240](../../../experiments/2026-12-13_c240-predictor-output-pair-geometry/README.md) | C240 predictor 输出配对几何：共模强、中心化低秩，不支持直接再加 pooled InfoNCE | 裁决：不支持直接在这些 pooled predictor 输出上再增加普通 InfoNCE | [归一化/尺度][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-12 | [C234](../../../experiments/2026-12-12_c234-goodview-single-factor-ablation/README.md) | C234 good-view 单变量消融：text PR 下降主要来自随机 caption，而非… | 裁决：目标单独消融基本恢复 control | [损失目标][] |
| 2026-12-12 | [C232](../../../experiments/2026-12-12_c232-moment-bank-readout/README.md) | C232 同队列双读出：矩 Bank 不能替代真实 InfoNCE 负键 | 裁决：主门禁失败，停止“纯 $(n,\mu,\Sigma)$ 矩 Bank 替代… | [记忆/矩][]、[损失目标][]、[读出/探针][] |
| 2026-12-12 | [C230](../../../experiments/2026-12-12_c230-dual-teacher-prediction-geometry/README.md) | C230 双预测到同一教师空间：坐标校准不足以建立共同配对方向 | 裁决：image 与 text 各自都能预测真实教师，但把两侧预测放到同一教师坐标后… | [语义对齐][] |
| 2026-12-12 | [C222](../../../experiments/2026-12-12_c222-image-adam-update-dose/README.md) | C222 固定矩 Adam 剂量：原始梯度差被二阶矩显著吸收，不支持直接放大图像损失 | 结论：不支持仅凭 C219/C221 的原始梯度 L2 小就放大图像 recon/cross | [记忆/矩][]、[损失目标][]、[训练/优化][] |
| 2026-12-12 | [C218](../../../experiments/2026-12-12_c218-scratch-no-z-lr-drop/README.md) | C218 从零保持 shared lr：未改善反塌缩，语义证据不一致 | 裁决：健康成功条件未达到 | [训练/优化][] |
| 2026-12-12 | [C215](../../../experiments/2026-12-12_c215-instance-subspace-d0/README.md) | C215 / D0：实例子空间与共模遮蔽审计——H1′ 未获支持 | 裁决：H1′“共模稳定遮蔽实例方向”未通过 | [数据/评测][] |
| 2026-12-12 | [C214](../../../experiments/2026-12-12_c214-scratch-default-anticollapse/README.md) | C214 从零恢复默认反塌缩包：部分幅度改善，秩与身份未恢复 | 状态：训练/事件/cfg/探针完成 | [读出/探针][]、[Gauge/故障][] |
| 2026-12-12 | [C203](../../../experiments/2026-12-12_c203-pooled-common-mode-geometry/README.md) | C203 pooled 共模几何：去均值 / 去 PC / 白化 / CSLS 的零训练对照 | 裁决：否定“通用去共模/白化足以恢复跨模态配对检索” | [语义对齐][]、[Encoder/主干][] |
| 2026-12-11 | [C195](../../../experiments/2026-12-11_c195-text-head-compression/README.md) | C195 文本 head 宽度接口几何：只读探针与 100 步对照（2026-12-11） | — | [读出/探针][]、[Encoder/主干][]、[Decoder 输出][] |
| 2026-12-10 | [2026-12-10_p1-sample-contrast](../../../experiments/2026-12-10_p1-sample-contrast/README.md) | P1 样本级对比头与 B=1 队列反塌缩：300 步远程对照（2026-12-10） | — | [记忆/矩][]、[损失目标][] |
| 2026-12-10 | [C192](../../../experiments/2026-12-10_c192-joint-window/README.md) | C192：前缀谱→最终 window 的一阶差分回放 | 状态：机制可执行，但未显示稳定对齐/反塌缩收益 | — |
| 2026-12-10 | [C191](../../../experiments/2026-12-10_c191-rank-qpath/README.md) | C191：谱干预的 attention-Q 与 q 残差通路隔离 | — | — |
| 2026-12-10 | [C186](../../../experiments/2026-12-10_c186-rank-causal/README.md) | C186：文本 q 谱形的因果隔离实验 | — | — |
| 2026-12-10 | [C180](../../../experiments/2026-12-10_c180-joint-window/README.md) | C180：全窗口联合最终谱目标的共享参数梯度 | — | [训练/优化][] |
| 2026-12-10 | [C177](../../../experiments/2026-12-10_c177-param-window/README.md) | C177：前缀/最终窗口谱损失的编码器参数梯度 | — | [损失目标][]、[训练/优化][] |
| 2026-12-10 | [C176](../../../experiments/2026-12-10_c176-prefix-window/README.md) | C176：B=1/g=4 的前缀窗口与最终窗口谱梯度差异 | — | [训练/优化][] |
| 2026-12-10 | [C162](../../../experiments/2026-12-10_c162-adam-update/README.md) | C162：PR/CE 的 Adam 预处理更新反事实 | — | [训练/优化][] |
| 2026-12-10 | [C160](../../../experiments/2026-12-10_c160-gradient-conflict/README.md) | C160：PR 与文本/跨模态 CE 的同批梯度几何 | — | [训练/优化][] |
| 2026-12-10 | [C158](../../../experiments/2026-12-10_c158-optimizer-dose-control/README.md) | C158：PR / CE / zero-decay 等步数优化器对照 | — | [训练/优化][] |
| 2026-12-10 | [C155](../../../experiments/2026-12-10_c155-within-pr-reachability-final/README.md) | C155：固定小集合 PR-only 可达性正对照 | — | — |
| 2026-12-10 | [C153](../../../experiments/2026-12-10_c153-gradient-row-space/README.md) | C153：谱梯度的当前残差行空间可达性 | — | [训练/优化][] |
| 2026-12-10 | [C152](../../../experiments/2026-12-10_c152-uncentered-spectral/README.md) | C152：非中心化二阶矩谱的常数点逃逸边界 | 裁决：不实现训练项、不跑远程实验、不改变默认谱势 | [归一化/尺度][]、[记忆/矩][] |
| 2026-12-10 | [C149](../../../experiments/2026-12-10_c149-clamped-spectral-zero-sets/README.md) | C149：生产 clamp 谱势的精确零集与数学表述更正 | — | — |
| 2026-12-10 | [C140](../../../experiments/2026-12-10_c140-spatial-permutation/README.md) | C140：正确图像的 patch 空间置换——CE/rank 只读反事实 | — | [Encoder/主干][]、[数据/评测][] |
| 2026-12-09 | [C139](../../../experiments/2026-12-09_c139-spectral-pac-ungate/README.md) | C139：token_spectral 与 PAC 模态门控解耦的百步 A/B | — | [损失目标][]、[Gauge/故障][] |
| 2026-12-09 | [C135](../../../experiments/2026-12-09_c135-sequence-within-v/README.md) | C135：序列内 W/V 谱口径与 within-PR 梯度预检 | — | [数据/评测][]、[训练/优化][] |
| 2026-12-09 | [C134](../../../experiments/2026-12-09_c134-token-within-spectrum/README.md) | C134：序列内 W 的固定目标 PR + 能量百步训练臂 | — | — |
| 2026-12-09 | [C132](../../../experiments/2026-12-09_c132-pooled-confounds/README.md) | C132：pooled 序列均值的长度与低维共模混杂审计 | — | [Encoder/主干][]、[数据/评测][] |
| 2026-12-09 | [C122](../../../experiments/2026-12-09_c122-cross-step-adam/README.md) | C122：同谱系跨 step 的 Adam 方向持续性审计 | — | [数据/评测][]、[训练/优化][] |
| 2026-12-09 | [C119](../../../experiments/2026-12-09_c119-mbar-psd/README.md) | C119：M̄ 二阶矩的 autocast 精度缺陷与修复 | — | [记忆/矩][] |
| 2026-12-09 | [C118](../../../experiments/2026-12-09_c118-subspace-audit/README.md) | C118：固定随机子空间谱势的可估计性审计 | — | [数据/评测][] |
| 2026-12-09 | [C111](../../../experiments/2026-12-09_c111-multisource-ranking/README.md) | C111：同 step 多源 logistic CE ranking 百步实验 | — | [Decoder 源消费][]、[损失目标][] |
| 2026-12-09 | [C107](../../../experiments/2026-12-09_c107-moment-reset/README.md) | C107：Adam 历史动量冲突定位与一次性清零反事实 | — | [记忆/矩][]、[训练/优化][] |
| 2026-12-09 | [C103](../../../experiments/2026-12-09_c103-pooled-mean-pr/README.md) | C103：等权序列均值 PR 谱势百步实验 | — | [Encoder/主干][] |
| 2026-12-08 | [C94](../../../experiments/2026-12-08_c94-pooled-cross-moment/README.md) | C94：pooled 配对联合矩的置换零分布、长度残差与 half-split 泛化 | — | [记忆/矩][]、[Encoder/主干][]、[数据/评测][] |
| 2026-12-08 | [C93](../../../experiments/2026-12-08_c93-joint-moments/README.md) | C93：联合模态向量与 \(C_{IT}\) 独立矩工具 | — | [记忆/矩][] |
| 2026-12-08 | [C78](../../../experiments/2026-12-08_c78-frontend-anchor/README.md) | C78 frontend 归一化锚残差：早期骤降未被阻止，文本几何部分改善但配对未通过 | — | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-08 | [C73](../../../experiments/2026-12-08_c73-spectral-gradient/README.md) | C73 谱势/escape/higher 梯度审计：文本 head 梯度可达，方向并非一致对抗重建 | 结论：不能声称谱势梯度为零，也不能声称三项反塌缩损失一致对抗重建 | [损失目标][]、[Decoder 输出][]、[数据/评测][]、[训练/优化][] |
| 2026-12-08 | [C67](../../../experiments/2026-12-08_c67-lr1-textfront/README.md) | C67 解冻文本 frontend + new 组 lr=1：几何有限改善，配对与稳定性未通过 | 裁决：不转默认、不扫 lr、不继续拆组延长 | [Encoder/主干][]、[训练/优化][] |
| 2026-12-08 | [C64](../../../experiments/2026-12-08_c64-token-frontend-distill/README.md) | C64 C63 + 逐 token native hidden 保持：早期能量骤降未被阻止… | 裁决：不转默认、不扫 token/NP 权重、不延长 | [损失目标][]、[Encoder/主干][] |
| 2026-12-07 | [2026-12-07_separate-core-ablation](../../../experiments/2026-12-07_separate-core-ablation/README.md) | 独立模态 core：未恢复配对，step100 出现任务/谱瞬态 | — | [Encoder/主干][] |
| 2026-12-07 | [2026-12-07_dual-siglip-frontend](../../../experiments/2026-12-07_dual-siglip-frontend/README.md) | 双侧冻结 SigLIP 前端：训练拟合改善，但配对与有效秩仍未恢复 | — | [Encoder/主干][]、[训练/优化][] |
| 2026-12-07 | [C17](../../../experiments/2026-12-07_c17-whitened-anchor/README.md) | C17 anchor 特征方向白化残差：直接通道未恢复文本秩或跨模态间隔 | 裁决：不转默认、不扫权、不追加图像臂 | — |
| 2026-12-07 | [C16](../../../experiments/2026-12-07_c16-frontend-center/README.md) | C16 frontend norm 居中 anchor：低能量相对秩保留，但最终 Z 与配对失败 | 裁决：不转默认、不扫权、不追加图像臂 | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-07 | [C15](../../../experiments/2026-12-07_c15-centered-anchor/README.md) | C15 居中 anchor 余弦：文本局部几何部分改善，但未达秩/配对门槛 | 裁决：文本 PR/rank99 与 mask 响应有部分改善，但 rank99=4、图像… | [归一化/尺度][] |
| 2026-12-06 | [2026-12-06_within-sequence](../../../experiments/2026-12-06_within-sequence/README.md) | 序列内 rank-adaptive 谱 token_within_weight=0.3：30 步对照 | — | — |
| 2026-12-06 | [2026-12-06_trace-norm-spectrum](../../../experiments/2026-12-06_trace-norm-spectrum/README.md) | 迹归一化谱势：梯度尺度、谱形状与配对边界 | — | [归一化/尺度][]、[训练/优化][] |
| 2026-12-06 | [2026-12-06_min-pr-hinge](../../../experiments/2026-12-06_min-pr-hinge/README.md) | 最小参与比铰链 mpr：相对秩上升但绝对能量崩塌（A1 否决） | — | — |
| 2026-12-06 | [2026-12-06_lower-spectral](../../../experiments/2026-12-06_lower-spectral/README.md) | 单边低谱势 lower：30 步短程对照（未通过） | — | — |
| 2026-12-06 | [2026-12-06_jepa-only-mechanism](../../../experiments/2026-12-06_jepa-only-mechanism/README.md) | JEPA-only、C7-only 与 Gram=0：能量—秩分叉及 SSM 扫描归因 | — | [记忆/矩][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_grad-attribution](../../../experiments/2026-12-06_grad-attribution/README.md) | 逐损失梯度归因：B=1/g=4 谱势尖峰的放大位置 | — | [损失目标][]、[训练/优化][] |
| 2026-12-06 | [2026-12-06_frontend-information-loss](../../../experiments/2026-12-06_frontend-information-loss/README.md) | 前端信息保留定位：attention→首个 SSM→head/core 的逐层谱证据 | — | [损失目标][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_correlation-spectrum](../../../experiments/2026-12-06_correlation-spectrum/README.md) | 活跃维相关谱：逐维去相关的短程实验 | — | — |
| 2026-12-06 | [2026-12-06_centered-anchor-feasibility](../../../experiments/2026-12-06_centered-anchor-feasibility/README.md) | C7 居中冻结锚几何保持：数学门禁与可行性报告 | 结论：有限代数与表示空间方向导数的 Lean 门禁已通过 | [语义对齐][]、[归一化/尺度][] |
| 2026-12-06 | [C9](../../../experiments/2026-12-06_c9-e1-spectral/README.md) | C9-E1：在 C7-N 能量恢复背景上增加 top-r 锚谱插值（预注册） | 状态：COMPLETED / 未通过联合验收，不转默认 | — |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g3-no-psivar/README.md) | G2/G3：PR 梯度检查与关闭 psi 方差项消融——仍未恢复序列内有效秩 | 结论：PR 梯度存在但较弱 | [损失目标][]、[动力学/Flow][]、[训练/优化][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g1-gradient/README.md) | G1 逐损失梯度归因：C7-N 并非无梯度，主要反向目标是 psi 方差项 | — | [损失目标][]、[动力学/Flow][]、[训练/优化][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-e1-c7n/README.md) | C8-E1：C7-N 单因子 30 步——局部能量恢复，但秩集中与能量尖峰未通过 | 状态：E1 已完成 | — |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-e0-control/README.md) | C8-E0 同开关对照：C7-N 提高图像能量，但进一步集中方向；两臂均未通过联合验收 | — | — |
| 2026-12-06 | [C7](../../../experiments/2026-12-06_c7-rank-targets/README.md) | C7 + 尺度匹配 rank-adaptive 谱：先测 \(r,T_{a,r},\alpha\)，再定… | — | [归一化/尺度][] |
| 2026-12-06 | [C14](../../../experiments/2026-12-06_c14-context-reconstruction/README.md) | C14 masked-context 重建：训练 CE/MSE 下降，但文本几乎不使用可见上下文… | 裁决：不转默认、不扫权重、不延长同一配方 | [损失目标][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-06 | [C12](../../../experiments/2026-12-06_c12-token-center/README.md) | C12 SSM 预归一化共模插值：λ0.25 未通过联合验收，不继续扫 λ | 裁决：图像相对秩有部分改善，但绝对能量/死亡维度、文本 rank99 与检索未达标 | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_b1-spectral-spikes](../../../experiments/2026-12-06_b1-spectral-spikes/README.md) | B=1/g=4 谱势/高阶尖峰归因（进行中） | — | — |
| 2026-12-06 | [2026-12-06_amplifier-ablation](../../../experiments/2026-12-06_amplifier-ablation/README.md) | 单因子放大器消融：只关 higher 或只关 gauss | — | [损失目标][] |
| 2026-12-05 | [2026-12-05_position-spectral](../../../experiments/2026-12-05_position-spectral/README.md) | 内容位置 pooled 谱实验：0.3B / B=1,g=4 / 100 步 | — | [Encoder/主干][] |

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
