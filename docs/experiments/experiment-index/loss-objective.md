# 损失目标、蒸馏与训练目标设计

> **关注问题**：训练目标与损失设计：JEPA/重建/cross-pred/CE/margin/对比/InfoNCE/HSIC/蒸馏/辅助损失、损失权重/课程/PAC/正则项/多目标调度与目标形式诊断。
> **相关方向**：[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[训练、优化器、调度与恢复](training-optimizer.md)、[读出、线性探针与检索/语义测量](readout-probe.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **182** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-21 | [C821](../../../experiments/2026-12-21_c821-cgmce-m-token-scale-calibration/README.md) | C821 CG-MCE-M 独立 token 尺度校准（val1000 [768,1000) 只读冻结 ckpt） | `calibration_ready`：τ_T=0.5、α=0、w=0.02（`H_frac=.134/.239`、`D_sh=.984/.954`、`r=.544/.398`）；本地 B=1/g=1 结构验证 pass；默认仍关、无训练 | [数据/评测][]、[归一化/尺度][] |
| 2026-12-22 | [C817](../../../experiments/2026-12-21_c817-context-conditional-fiber-probe/README.md) | C817 上下文条件 fiber 三候选离线探针（Stage B 全负；CG-MCE Stage B2 pending） | `context_conditional_fiber_all_negative`：Holm 显著（p_holm≈.001）但硬门失败——CG-RC G_C3/G_C4、CG-FCL-C G_C2/G_C3/G_C4；同一冻结包/ψ/估计量下停止修补换参重跑；CG-FCL-C/CG-RC 在线本就不可表达，CG-MCE 仅离线 token 门待 Stage B2（C821/C822 不替代）；不改生产代码/默认 | [读出/探针][]、[数据/评测][] |
| 2026-12-21 | [C812](../../../experiments/2026-12-21_c812-joint-gate-wcrta-longhorizon/README.md) | C812 WC-RTA shared-only `soft32_rho2` 固定配方 × cap1.95/0 hard × seed44/43 长程配对联合门 | 联合门 FAIL（两 cap-on 臂 G4 图像 PR 绝对门）；G1/G2 绝对/G3/G5 与 decoder/source 全过；cap 裁决 `cap_seed_mixed_or_inconclusive`：cap-off 两臂图像秩同步收缩、s43 cap-off 另越 `msg/h`/G2 roll 界；不产生 cap 必需性结论、不改默认（WC-RTA 仍 opt-in） | [读出/探针][]、[反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-21 | [C813](../../../experiments/2026-12-21_c813-pg-fiber-joint-probe/README.md) | C813 C749/C753 冻结特征上的 PG-JS/PG-FCL/PG-DO fiber 联合/分布目标全折探针 | `pg_fiber_all_candidates_negative`：P0+P1 簇 bootstrap 信号与 Holm 显著，但泄漏削减、残差中立、M4/M5 稳健性与小样本门未全过；停止同数据/同构造目标调参 | [读出/探针][]、[数据/评测][] |
| 2026-12-20 | [C769](../../../experiments/2026-12-20_c769-train-cap-long-horizon-initpatch-freshstream/README.md) | C769 训练期硬 cap 1.95 + init patch + fresh stream 长程（CG-C 检验） | `semantic_fail`：G0/G1 centering/improvement/G6/G2/G3/G4/G5 全 PASS（`msg/h .365656/.361177`、own CE `5.1043/5.4711` 比 C753 低 `−.0654/−.1198`）；仅 G1 NI vs C753 FAIL（val top1 `.68066<.6821`、`pr_txt 43.233<43.7`；eval 仅 `pr_txt 47.536<48.9`）；CG-C 仍未满足 | [读出/探针][]、[Decoder 源消费][]、[数据/评测][] |
| 2026-12-20 | [C759](../../../experiments/2026-12-20_c759-train-cap-long-horizon/README.md) | C759 长步训练 cap 1.95 机械失败 | `mechanical_fail`：resume 继承 C749 cfg cap=0，CLI cap 被忽略；实际无 cap 复现 C753（G5 `.459` FAIL）；非训练 cap 结果 | [损失目标][]、[Decoder 源消费][]、[数据/评测][] |
| 2026-12-20 | [C758](../../../experiments/2026-12-20_c758-inference-cap-c753/README.md) | C758 C753 step1800 权重推断硬 cap 1.95 | `inference_cap_health_restored_semantic_preserved_pass`：全门 PASS；G5 `.374`、语义同 C753、G4 own CE `5.167/5.585`、source ΔCE `.460/.404` | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-20 | [C757](../../../experiments/2026-12-20_c757-no-cap-continuation-control/README.md) | C757 C753→step2100 无 cap 续训对照 | `continuation_only_ce_drift`：G0/G1/G6/G2/G3 PASS；G4 natural own CE `5.275/5.765` 与 C755/C756 几乎一致 → CE 代价来自续训本身非 cap；G5 如预期 `.526` FAIL | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-20 | [C756](../../../experiments/2026-12-20_c756-soft-msg-cap-s2100/README.md) | C756 C753→step2100 保序软饱和消息 cap（rho=1.95 soft） | `soft_cap_health_fail`：G5 恢复 `.304`、语义非劣（val `.6963`/eval `.6475`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.107/+.161`（与 C755 硬 cap 近似）；source ΔCE `.551/.489` | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-20 | [C755](../../../experiments/2026-12-20_c755-relative-msg-cap-s2100/README.md) | C755 C753→step2100 相对消息 cap（rho=1.95 hard） | `relative_cap_health_fail`：G5 恢复 `.374`、语义非劣（val `.6973`/eval `.6470`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.104/+.156`；source ΔCE 升至 `.570/.510` | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-20 | [C754](../../../experiments/2026-12-20_c754-g5-msg-scale-counterfactual/README.md) | C754 C753 ckpt 推断时 cross-attn 消息尺度反事实（只读） | `msg_scale_benign_at_040`：s=.87 `msg/h .4605→.4007`，own/natural CE 略降、`Δno-cross` +6.9%；s=0 natural CE +.12；66.4% >.40；不改 C753 裁决 | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-20 | [C753](../../../experiments/2026-12-20_c753-semantic-long-horizon-train28k/README.md) | C753 长步 horizon（train28k 不重叠） | `semantic_long_horizon_health_fail`：G0/G1/G6/G2–G4 PASS，G5 仅 `msg/h .461>.40` FAIL；val512 centered `.6387→.7021`、eval1024 `.5635→.6401`，对 g cos `.909/.958`/`.916/.961`，source ΔCE `.529/.467`；29k/val1k 重叠审计修正 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C749](../../../experiments/2026-12-19_c749-semantic-mean-centering-s600-seed44/README.md) | C749 C746 配方 seed44 step300→600 长步复现（三 seed 补齐） | `seed44_long_horizon_semantic_mean_centering_pass`（G0–G6 PASS）：eval256 raw mean `.6895`、val512 raw `.5938/.6523`、mean/centered `.158/.148`；seed42 一致性容差内 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C751](../../../experiments/2026-12-19_c751-dynamic-prototype-frozen/README.md) | C751 无固定 K 动态原型辅助目标（C747 冻结特征，严格不重叠 fit 986/eval 512，3 seeds×300） | `dynamic_proto_collapse_fail`（G0/G2 PASS、G1 FAIL：dead `.4849`、max share `.1094`、entropy `.7521`、m_final `51.3`；continuous raw `.1898` vs dynamic `.1823`） | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C748](../../../experiments/2026-12-19_c748-semantic-mean-centering-s600-seed43/README.md) | C748 C746 配方 seed43 step300→600 长步复现 | `seed43_long_horizon_semantic_mean_centering_pass`（G0–G6 PASS）：eval256 raw `.7031/.7305`、val512 raw `.5957/.6738`、mean/centered `.191/.156`；seed42 一致性容差内 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C747](../../../experiments/2026-12-19_c747-semantic-mean-centering-s600/README.md) | C747 C746 step300→600 长步续训（resume，schedule_steps=300） | `long_horizon_semantic_mean_centering_pass`（G0–G6 PASS）：eval256 raw `.7070/.7578`、val512 raw `.6074/.6543`、mean/centered `.174/.143`；corrected G6 preflight 通过 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C746](../../../experiments/2026-12-19_c746-semantic-mean-centering/README.md) | C746 semantic-pool 因果 running-mean 去共模（C696+`z_output_center=1`，300 步） | 字面 `centering_mechanism_fail`（G6 ratio 方向写反 erratum）；G0–G5 PASS：raw eval256 `.6328/.7031`、val512 `.5410/.5879`；意图方向 G6 通过；RTA raw_teacher cos `.915/.885` | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C742](../../../experiments/2026-12-19_c742-prototype-auxiliary-smallbatch/README.md) | C742 B=1 跨 step 队列 Sinkhorn 均衡 prototype 辅助目标（冻结 c626 特征 + 投影头，3 seeds×300） | 裁决：`prototype_balanced_collapse_fail`（G0/G2/G3 PASS、G1 FAIL：dead `.9661`、entropy `.2099`、max share `.5938`；naive 复现 `.9102/.1540`；Sinkhorn 列和均衡但目标推平后学生 argmax usage 仍塌） | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-18 | [C676](../../../experiments/2026-12-18_c676-sap-semantic-pool/README.md) | C676 SAP 语义注意力池化均值通道 + RTA raw-mean 教师回归 + M4… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C675](../../../experiments/2026-12-18_c675-raw-teacher-anchor/README.md) | C675 Raw token-mean teacher-anchor regression（RTA）+ M4… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C669](../../../experiments/2026-12-18_c669-fast-zcenter/README.md) | C669 B1-fast μ：Z 输出端结构性因果 running-mean W=50 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C665](../../../experiments/2026-12-18_c665-z-output-center/README.md) | C665 Z 输出结构性因果 running-mean 去共模 B1 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C664](../../../experiments/2026-12-18_c664-common-mode-origin/README.md) | C664 共模成因只读诊断（每样本均值近常数、中心化与源消费反事实） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C663](../../../experiments/2026-12-18_c663-centered-icb/README.md) | C663 C661 当代 donor + 因果 running-mean 中心化 ICB 双臂 100… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C662](../../../experiments/2026-12-18_c662-icb-scale-diagnosis/README.md) | C662 C661 ICB 尺度/中心化只读诊断（global-mean 主导、CE 塌缩捷径、梯度量级） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C661](../../../experiments/2026-12-18_c661-contemporary-donor-icb/README.md) | C661 当代 donor provenance 修复的 ICB 100 步（ICBDonorBank… | 状态：COMPLETED | [语义对齐][]、[反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-18 | [C660](../../../experiments/2026-12-18_c660-icb-gap-diagnosis/README.md) | C660 ICB train/eval gap 只读诊断（fresh/stale donor、TB 全步） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-18 | [C659](../../../experiments/2026-12-18_c659-head-restored-icb/README.md) | C659 恢复 p0h 兼容文本头 rank16 +… | 状态：COMPLETED | [语义对齐][]、[反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-18 | [C658](../../../experiments/2026-12-18_c658-collapse-decomposition/README.md) | C658 C657 protection-off 塌缩分解（text/image×层几何与 head 谱… | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-17 | [C657](../../../experiments/2026-12-17_c657-icb-protection-off/README.md) | C657 关闭坐标保护 + ICB（固定 tau=.07/w=1/bank64/seed123… | 状态：COMPLETED（2026-12-18 01:15） | [语义对齐][]、[反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-17 | [C640](../../../experiments/2026-12-17_c640-protected-head-freeze-300/README.md) | C640 冻结保护 head 行 + 固定 curriculum 300… | 状态：COMPLETED | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-17 | [C629](../../../experiments/2026-12-17_c629-protected-head-freeze-200-seed43/README.md) | C629 冻结保护 head 行 + 固定 curriculum 200 步 seed43——G0–G6 全… | 状态：COMPLETED | [语义对齐][] |
| 2026-12-17 | [C628](../../../experiments/2026-12-17_c628-protected-head-freeze-200/README.md) | C628 冻结保护 head 行 + 固定 curriculum 200 步——G0–G6 全… | 状态：COMPLETED | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-17 | [C626](../../../experiments/2026-12-17_c626-c568-cross-objective/README.md) | C626：C568 冻结共享 CCA 头 self→cross 目标单变量实验 | — | [语义对齐][] |
| 2026-12-17 | [C622](../../../experiments/2026-12-17_c622-wraw-200step/README.md) | C622 固定 curriculum 200 步剂量检验——源消费 G1 512 显著增强（+.0399）… | 状态：COMPLETED | [语义对齐][]、[Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-17 | [C604](../../../experiments/2026-12-17_c604-natural-skip-margin/README.md) | C604 自然 caption：decoder 源残差 + source-swap margin（C603… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-17 | [C596](../../../experiments/2026-12-17_c596-cloze-head-cv/README.md) | C596 输出头标定的真留出岭正则选择（C595 续）：取消温度、按留出 CE 选 λ | 状态：COMPLETED | [归一化/尺度][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-16 | [2026-12-16_qwen-token-content-distill](../../../experiments/2026-12-16_qwen-token-content-distill/README.md) | Qwen token 级内容目标蒸馏：方案与预注册草案（未实现、未训练） | 状态：数学方案与 Lean 四引理已完成（lake build 18890 jobs） | — |
| 2026-12-16 | [C588](../../../experiments/2026-12-16_c588-source-swap-margin-c585/README.md) | C588 保护帧 Z + append + source-swap margin：强源身份信号下… | 状态：COMPLETED | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-16 | [C577](../../../experiments/2026-12-16_c577-topic-hardneg-margin/README.md) | C577：同主题难负例的细粒度局部次序 | 状态：已完成（2026-12-16 20:20）：阴性，主机制与联合门禁失败，停止本 hinge… | [数据/评测][] |
| 2026-12-16 | [C567](../../../experiments/2026-12-16_c567-snc-count-decoder-100/README.md) | C567 计数 SNC：逐行 margin 修复与训练前预检（未开 0.3B 臂） | 状态：重复预留，不运行 | [Decoder 源消费][] |
| 2026-12-16 | [C567](../../../experiments/2026-12-16_c567-canonical-distill-100/README.md) | C567 规范坐标蒸馏（CCD）：把 16k 行标定出的共享坐标蒸馏进 z（预注册 + 可行性已测） | — | [语义对齐][]、[读出/探针][] |
| 2026-12-16 | [C565](../../../experiments/2026-12-16_c565-frame-lambda-anchor/README.md) | C565 帧的正则化、教师锚定与 Z 的秩：.35 → .43 / .60，瓶颈是 256 维 | 状态：离线部分已完成 | [语义对齐][] |
| 2026-12-16 | [C564](../../../experiments/2026-12-16_c564-pooler-distill-100/README.md) | C564 教师注意力池化蒸馏：用逐 token 稠密目标修"池化 −40%" | 状态：已实现、待跑（2026-12-16 14:0x） | [Encoder/主干][] |
| 2026-12-16 | [C561](../../../experiments/2026-12-16_c561-shared-head-nce-100/README.md) | C561 共享适配器 + 队列 InfoNCE：100 步未建立跨模态身份，G1/G2/G4 失败 | 裁决：不延长、不扫 τ/权重/步数 | [记忆/矩][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-16 | [C553](../../../experiments/2026-12-16_c553-queue-nce-100/README.md) | C553 队列 InfoNCE + 共享适配器（§2.2.170）：单臂 × 100 步 | 状态：已预注册、脚本就绪、排在 C552 之后 | [记忆/矩][]、[Encoder/主干][] |
| 2026-12-16 | [C551](../../../experiments/2026-12-16_c551-joint-paired-weight-100/README.md) | C551 联合 Gram + 配对项加权（§2.2.167）：单臂 × 100 步 | 状态：已预注册、脚本就绪、排在 C550 之后 | — |
| 2026-12-16 | [C550](../../../experiments/2026-12-16_c550-joint-gram-100/README.md) | C550 联合 Gram 关系度量（§2.2.164）：单臂 × 100 步 | 状态：已预注册、脚本就绪、队列中 | — |
| 2026-12-16 | [C546](../../../experiments/2026-12-16_c546-relational-metric-100/README.md) | C546 关系度量蒸馏（§2.2.159）：两点剂量臂 × 100 步 | 状态：已预注册、脚本就绪、队列中（2026-12-16 05:50 起；单臂 B_rm50… | — |
| 2026-12-15 | [2026-12-15_teacher-shared-distill](../../../experiments/2026-12-15_teacher-shared-distill/README.md) | 教师共享子空间的非对称蒸馏（SSD）：Gate 0 + 预注册 | 状态：首个有效 treatment ssd_fixed200d1 已完成并裁决为“平”：G0… | [语义对齐][] |
| 2026-12-15 | [2026-12-15_rmm-geometry-audit](../../../experiments/2026-12-15_rmm-geometry-audit/README.md) | RMM / 数据支撑几何对 JEPA 的可迁移性审计 | — | [反塌缩/几何][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_mean-gradient-projection](../../../experiments/2026-12-15_mean-gradient-projection/README.md) | 损失项 / 梯度的均值方向投影：插桩与首轮 smoke | — | [Encoder/主干][]、[训练/优化][] |
| 2026-12-15 | [2026-12-15_closed-form-distill-100](../../../experiments/2026-12-15_closed-form-distill-100/README.md) | CFD：闭式适配器蒸馏 200 步（DEV §2.2.119 (9k)） | 状态：200 步完成，EXIT=0 | [Encoder/主干][] |
| 2026-12-15 | [2026-12-15_centered-cfd-100](../../../experiments/2026-12-15_centered-cfd-100/README.md) | P1b：中心化闭式适配器蒸馏（ccfd，200 步） | 状态：200 步完成、EXIT=0 | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-15 | [C534](../../../experiments/2026-12-15_c534-snc-loss-smoke/README.md) | C534：SNC 损失实现与 CPU 冒烟（opt-in，默认关闭） | 状态：实现完成、冒烟通过、未训练 | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-15 | [C533](../../../experiments/2026-12-15_c533-content-word-head-v3-power/README.md) | C533 内容词辅助头 900 步功效补足：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 796 < 800 的密度子门，差 4 行 /… | [Decoder 源消费][]、[读出/探针][]、[Gauge/故障][]、[Decoder 输出][] |
| 2026-12-15 | [C528](../../../experiments/2026-12-15_c528-content-word-head-v2/README.md) | C528 内容词辅助头 300 步预算扩展：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 290 < 300 的密度子门） | [Decoder 源消费][]、[读出/探针][]、[Decoder 输出][]、[训练/优化][] |
| 2026-12-15 | [C525](../../../experiments/2026-12-15_c525-content-word-head/README.md) | C525 内容词辅助头 100 步 A/B：G1/G2 只读探针裁决 | 状态：否决（预注册 negative 分支） | [Decoder 源消费][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-15 | [C509](../../../experiments/2026-12-15_c509-synthetic-minimal-ce-preflight/README.md) | C509：合成最小 JEPA/recon/I→T CE 的两步接线预检 | 状态：修正版两步预检 PREFLIGHT_PASS（p0h CPU） | [数据/评测][]、[训练/优化][] |
| 2026-12-15 | [C486](../../../experiments/2026-12-15_c486-c464-frozen-center-hardneg/README.md) | C486：C464 direct-Z 的难候选与跨窗口冻结中心复核（只读，完成） | — | — |
| 2026-12-15 | [C480](../../../experiments/2026-12-15_c480-crossce-source-vjp-anchor/README.md) | C480：cross-CE 源 token VJP 对冻结锚空间的一阶耦合 | 状态：完成（p0h，两窗口 32/31 有效行）… | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-15 | [C478](../../../experiments/2026-12-15_c478-native-z-paired-baseline/README.md) | C478：只让配对 InfoNCE 作用，并未把原生 Z 配对写得更好 | — | [语义对齐][] |
| 2026-12-15 | [C474](../../../experiments/2026-12-15_c474-color-counterfactual-source-gate/README.md) | C474：相同全 mask query 的红/蓝互补目标对——数据可识别性与 source-use 门 | 状态：128 对有效评分完成 | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-15 | [C470](../../../experiments/2026-12-15_c470-hard-negative-reaudit/README.md) | C470：历史路线复核后的难候选审计——code 有信号，原生 Z 仍无直接对应 | — | [数据/评测][] |
| 2026-12-15 | [C452](../../../experiments/2026-12-15_c452-contrast-only-region-source/README.md) | C452：全词汇 mask 后的区域源必要复核——仍无正确区域优势 | 状态：只读完成 | [Decoder 源消费][]、[区域 Grounding][] |
| 2026-12-15 | [C423](../../../experiments/2026-12-15_c423-source-token-structure/README.md) | C423 源 token 的均值、残差与顺序：p0h 两窗口只读消融 | 状态：完成 | [Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-14 | [2026-12-14_pooled-aux-cotrained-reader](../../../experiments/2026-12-14_pooled-aux-cotrained-reader/README.md) | 弱语义池化辅助 + 共同训练 reader：在“已过门禁”的几何骨架上加语义（预注册，待跑） | 状态：已预注册 | [Decoder 源消费][]、[反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-14 | [2026-12-14_gauge-synthetic-probe](../../../experiments/2026-12-14_gauge-synthetic-probe/README.md) | 定帧机制的合成探针：为什么 InfoNCE 不行、居中的强配对对齐才行 | — | [读出/探针][]、[Gauge/故障][] |
| 2026-12-14 | [2026-12-14_gauge-shared-head-100](../../../experiments/2026-12-14_gauge-shared-head-100/README.md) | 定帧对照：共用线性对比头 vs 逐模态线性对比头（100 步，预注册，排队） | 状态：已预注册、排队（与 C393 串联在同一 westb4090 租约上，C393 成功后立即跑） | [Gauge/故障][] |
| 2026-12-14 | [2026-12-14_cpd-shared-teacher-frame-100](../../../experiments/2026-12-14_cpd-shared-teacher-frame-100/README.md) | 共用教师帧（CPD shared）：把两模态拉进同一坐标的语义版定帧（预注册，排队） | 状态：已预注册、排队（westb 由 GAUGE1/C393 链占用后接入；不抢他人租约） | [Gauge/故障][] |
| 2026-12-14 | [C407](../../../experiments/2026-12-14_c407-minimal-pair-block/README.md) | C407 目标侧最小编辑反事实：id/数据门修复与 δ 先验差分预检 | 状态：未训练、未改默认 | [数据/评测][] |
| 2026-12-14 | [C401](../../../experiments/2026-12-14_c401-two-sided-geometry/README.md) | C401 双侧冻结教师几何：token + pooled 等距蒸馏 | 状态：有效 100 步完成（A8 no-mask pooled 修正）：G1/G3/G5 通过… | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-14 | [C400](../../../experiments/2026-12-14_c400-instance-collapse-attribution/README.md) | C400 实例身份塌缩归因：关掉哪一项主损失能保住 init 的实例方向 | 状态：100 步五臂 + 300 步 no_cross 已完成 | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-14 | [C393](../../../experiments/2026-12-14_c393-bilateral-anchor-ce-300/README.md) | C393 对称双侧锚 CE：让文本 CE 也塑形文本塔（预注册，等待主机） | 状态：300 步完成（seed43，EXIT=0） | [语义对齐][] |
| 2026-12-14 | [C382](../../../experiments/2026-12-14_c382-t2i-source-sensitivity/README.md) | C382 T→I 图像重建的文本源敏感性：p0h 几乎为零（只读） | 状态：p0h 初始化基线完成 | [Decoder 源消费][] |
| 2026-12-14 | [C379](../../../experiments/2026-12-14_c379-alternating-geometry-semantics/README.md) | C379 几何/语义交替冻结：G 相位推秩、S 相位重建读数（待跑） | 状态：驱动与预注册就绪 | [反塌缩/几何][] |
| 2026-12-14 | [C376](../../../experiments/2026-12-14_c376-calibrated-feature-weight/README.md) | C376 标定权重的去中心特征蒸馏：weight=200（待跑） | 状态：已跑（westb4090，exit 0，租约 L0085 已释放） | [读出/探针][] |
| 2026-12-14 | [C375](../../../experiments/2026-12-14_c375-centered-feature/README.md) | C375 去中心特征蒸馏：消除秩 1 捷径（待跑） | 状态：已跑（westb4090，exit 0，租约 L0081 已释放） | [归一化/尺度][] |
| 2026-12-14 | [C374](../../../experiments/2026-12-14_c374-fixed-readout-features/README.md) | C374 固定正交读出特征蒸馏：给 Z 一条不可被吸收的稠密梯度（待跑） | 状态：已跑（westb4090，两臂 exit 0，租约 L0077 已释放） | [反塌缩/几何][]、[读出/探针][]、[训练/优化][] |
| 2026-12-14 | [C373](../../../experiments/2026-12-14_c373-recon-projector-only/README.md) | C373 重建 + 全解码器冻结 + 只训投影：冻结解码器后梯度也消失（已跑，阴性） | 状态：已跑（westb4090，exit 0） | [训练/优化][] |
| 2026-12-14 | [C372](../../../experiments/2026-12-14_c372-recon-image-side/README.md) | C372 稠密像素重建 + 硬锚：梯度变强但被 image_decoder 吸收（已跑） | 状态：已跑（nma1a800，exit 0） | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-14 | [C367](../../../experiments/2026-12-14_c367-weight-share-400/README.md) | C367 权重份额 0.03 的 400 步延伸：一阶在 300 步见顶（400 步回落）… | 裁决（按 §3 判据矩阵）："G1 下降"分支 ⇒ 一阶读数在 300 步见顶，400 步回落… | [反塌缩/几何][] |
| 2026-12-14 | [C366](../../../experiments/2026-12-14_c366-weight-share-300/README.md) | C366 权重份额 0.03 的 300 步延伸：一阶继续上升、几何完全恢复（已跑，EXIT=0） | 裁决：300 步全面优于 100/200 步（一阶 +49%、几何无代价、容量上升、步时不升）⇒… | [反塌缩/几何][] |
| 2026-12-14 | [C365](../../../experiments/2026-12-14_c365-weight-share-200/README.md) | C365 权重份额 0.03 的 200 步延伸：稳定性与读数是否继续上升（已跑：200 步 + 同抽样… | 裁决：200 步优于 100 步（一阶 +32%、几何更好、容量不降），按步数纪律可进入 300 步 | — |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-class-gram/README.md) | C364 类均值 Gram 记忆目标：把二阶语义结构变成可优化的目标（预注册，基座改为 300 步） | — | [语义对齐][]、[记忆/矩][]、[Encoder/主干][] |
| 2026-12-14 | [C362](../../../experiments/2026-12-14_c362-anticollapse-attribution/README.md) | C362 反塌缩归因（自我更正）：PR/d 下跌是"尾部先塌"（尾 0.27× vs 头 0.65×）… | — | [反塌缩/几何][] |
| 2026-12-14 | [C358](../../../experiments/2026-12-14_c358-intercept-only/README.md) | C358 只做截距（中心化）的消融臂：把 C354 的"截距 vs 旋转"分开 | 裁决：截距修正单独就能让零样本读出（centered 口径）从 ~0.5–0.7× 抬到… | [归一化/尺度][] |
| 2026-12-14 | [C357](../../../experiments/2026-12-14_c357-frozen-distill-35word/README.md) | C357 35 词固定物体词表：教师 .656，但学生只到 .115/+5.2pp（未过门；已跑） | 状态：已跑（nma1a800，exit 0） | — |
| 2026-12-14 | [C356](../../../experiments/2026-12-14_c356-frozen-distill-seeds/README.md) | C356 400 步操作点的 seed 分布：seed7/13 均过选择门（3/3 seeds，已跑） | 状态：两臂已跑（nma1a800，exit 0） | — |
| 2026-12-14 | [C355](../../../experiments/2026-12-14_c355-frozen-distill-400-seed7/README.md) | C355 步数/种子稳健性：400 步 seed42 过门，300 步 seed7 只到 +8.3pp（已跑） | 状态：两臂已跑（nma1a800，exit 0） | [训练/优化][] |
| 2026-12-14 | [C353](../../../experiments/2026-12-14_c353-frozen-distill-300/README.md) | C353 冻结源 + 校准蒸馏 300 步：首次通过选择门（val own .219，gap +14.1pp… | 状态：已跑（nma1a800，exit 0） | — |
| 2026-12-14 | [C352](../../../experiments/2026-12-14_c352-frozen-distill-200/README.md) | C352 冻结源 + 校准蒸馏的 200 步增量：val own .151、gap +8.9pp、CI 排除… | 状态：已跑（nma1a800，exit 0） | — |
| 2026-12-14 | [C350](../../../experiments/2026-12-14_c350-frozen-source-full/README.md) | C350 冻结源全训练读出：校准蒸馏 + 冻结源首次同时给出 val CE<ln16、+0.56 nat… | 状态：四条 100 步臂已跑（nma1a800，exit 0） | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-14 | [C343](../../../experiments/2026-12-14_c343-readout-distill/README.md) | C343 读出教师蒸馏：own CE 首次跌破 ln16（2.69–2.72），但 token 秩塌到… | 结论：信息与线性读出都在，缺的是每样本的稠密信号 | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-14 | [C326](../../../experiments/2026-12-14_c326-local-context-cloze-phase0/README.md) | C326 local-context cloze Phase 0：用固定局部 query… | — | — |
| 2026-12-14 | [C325](../../../experiments/2026-12-14_c325-source-swap-margin/README.md) | C325 源交换重建 margin（qres=0）100 步双臂：阴性；qres=0 让 attention… | — | [Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-14 | [C323](../../../experiments/2026-12-14_c323-residual-queue-infonce/README.md) | C323 残差队列 InfoNCE：100 步阴性——类内方差被压掉 3–4.5×，instance… | — | [语义对齐][]、[反塌缩/几何][]、[记忆/矩][]、[读出/探针][] |
| 2026-12-13 | [C312](../../../experiments/2026-12-13_c312-cloze-phase0/README.md) | C312 判别性 cloze Phase 0：教师可解性强，但上下文门与覆盖门互斥 | 裁决：按预注册，G0 的 go 条件不成立，且已触发 stop 条件 | — |
| 2026-12-13 | [C303](../../../experiments/2026-12-13_c303-urgc-source-gate-b-arm/README.md) | C303 URGC T0+T1 短训：B=1 训练可行，但图像源依赖门在两个窗口都未打开 | 裁决：训练健康成立、调度按设计执行（生成项 100 步恒为 0），但源依赖门在 step 400… | [Decoder 源消费][] |
| 2026-12-13 | [C298](../../../experiments/2026-12-13_c298-donor-margin-gradient-conflict/README.md) | C298 donor-margin 复核：live image-Z 纠正 C295 假象… | 裁决：C295 的 after source 结论因陈旧 image-Z 缓存失效 | [语义对齐][]、[Decoder 源消费][]、[训练/优化][] |
| 2026-12-13 | [C295](../../../experiments/2026-12-13_c295-synthetic-minimal-donor-margin/README.md) | C295 合成单因子 donor margin：after 评价缓存失效，结论由 C298… | 状态：原 after source 结果作废 | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-13 | [C289](../../../experiments/2026-12-13_c289-source-candidate-ranking/README.md) | C289 16 候选 source-CE 排序：图像源接近/低于置换机会，clean-text 正对照明显更好 | 裁决：没有观察到正确图像 source 的候选选择能力 | [Decoder 源消费][]、[反塌缩/几何][]、[数据/评测][] |
| 2026-12-13 | [C282](../../../experiments/2026-12-13_c282-c66-text-supply-seed/README.md) | C282：C66 文本 excitation 供给缺口的跨 step / 第二 seed 复核 | 裁决：在本报告限定的 q_escape、四序列窗口和 eval32 口径下，跨 step 与跨… | [Encoder/主干][] |
| 2026-12-13 | [C276](../../../experiments/2026-12-13_c276-frontend-paired-contrast100/README.md) | C276 pre-core head / final pooled InfoNCE：训练共模上升，双窗口… | 裁决：未显示稳定跨模态收益，不转默认、不扫权重/温度/步数、不延长到 200/400 | [反塌缩/几何][]、[读出/探针][]、[Encoder/主干][]、[训练/优化][] |
| 2026-12-13 | [C272](../../../experiments/2026-12-13_c272-valid-layer-information-decomposition/README.md) | C272 valid 逐层信息分解：C270 的 connector 结论依赖 mask/模态，core… | — | [Encoder/主干][] |
| 2026-12-13 | [C270](../../../experiments/2026-12-13_c270-layer-paired-information-decomposition/README.md) | C270 逐层配对信息分解：主要可恢复损失在 frontend→head，core 对源/目标作用不对称 | 裁决：在当前线性可读、pooled、no-mask 协议下… | [读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C253](../../../experiments/2026-12-13_c253-region-phrase-margin/README.md) | C253 区域–短语同图 margin：100 步只有 ~0.001 的 margin 位移，无… | 裁决：不转默认、不延长、不扫权重/margin/K/步数 | [语义对齐][]、[读出/探针][]、[区域 Grounding][] |
| 2026-12-13 | [C246](../../../experiments/2026-12-13_c246-cross-pred-residual/README.md) | C246 cross-pred pooled 残差：目标激活但没有改善 direct，400 配对下… | 裁决：残差项在 step 3 正常激活，但训练残差从 0.798（step50）反弹到… | [Encoder/主干][] |
| 2026-12-13 | [C243](../../../experiments/2026-12-13_c243-pair-teacher-key/README.md) | C243 配对教师键余弦：损失稳定但过慢，key 读出小幅上升、内容 direct 不动 | 裁决：配对余弦机制稳定运行，但 100 步只把 pair 损失从约 1.0 降到… | [语义对齐][]、[读出/探针][] |
| 2026-12-13 | [C242](../../../experiments/2026-12-13_c242-teacher-key-hard-neg/README.md) | C242 教师相似度硬负例：损失更低、内容几何不动，门禁失败 | 裁决：硬负例机制有效激活（loss 低于 uniform 子集下界、队列/选择正常）… | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-13 | [C240](../../../experiments/2026-12-13_c240-predictor-output-pair-geometry/README.md) | C240 predictor 输出配对几何：共模强、中心化低秩，不支持直接再加 pooled InfoNCE | 裁决：不支持直接在这些 pooled predictor 输出上再增加普通 InfoNCE | [反塌缩/几何][]、[归一化/尺度][]、[Encoder/主干][] |
| 2026-12-12 | [2026-12-12_r0-bits-ledger](../../../experiments/2026-12-12_r0-bits-ledger/README.md) | R0：条件文本 NLL bits 账本 | — | — |
| 2026-12-12 | [C238](../../../experiments/2026-12-12_c238-asym-i2t-200/README.md) | C238 非对称 i2t 的 200 步延伸：head 信号未继续增长，content 指标不动，门禁失败 | 裁决：i2t-only 的头空间信号没有从 100 步的 4/103 继续增长（200 步为… | [Decoder 输出][] |
| 2026-12-12 | [C234](../../../experiments/2026-12-12_c234-goodview-single-factor-ablation/README.md) | C234 good-view 单变量消融：text PR 下降主要来自随机 caption，而非… | 裁决：目标单独消融基本恢复 control | [反塌缩/几何][] |
| 2026-12-12 | [C232](../../../experiments/2026-12-12_c232-moment-bank-readout/README.md) | C232 同队列双读出：矩 Bank 不能替代真实 InfoNCE 负键 | 裁决：主门禁失败，停止“纯 $(n,\mu,\Sigma)$ 矩 Bank 替代… | [反塌缩/几何][]、[记忆/矩][]、[读出/探针][] |
| 2026-12-12 | [C229](../../../experiments/2026-12-12_c229-p0h-cpd-nomask100/README.md) | C229 p0h 强 no-mask 教师 × CPD 100 步：独立 Z 无增益，不转默认 | 裁决：两臂 100 步后的独立 ridge 几乎相同，CPD 未给共享 Z 带来可迁移增益 | — |
| 2026-12-12 | [C226](../../../experiments/2026-12-12_c226-decoder-donor-token-contrast/README.md) | C226 decoder 同位 donor-token logit：未发现稳定的 donor 词汇移动 | 裁决：other source 没有把相同位置的 decoder logits 稳定推向… | [Decoder 源消费][] |
| 2026-12-12 | [C222](../../../experiments/2026-12-12_c222-image-adam-update-dose/README.md) | C222 固定矩 Adam 剂量：原始梯度差被二阶矩显著吸收，不支持直接放大图像损失 | 结论：不支持仅凭 C219/C221 的原始梯度 L2 小就放大图像 recon/cross | [反塌缩/几何][]、[记忆/矩][]、[训练/优化][] |
| 2026-12-12 | [C209](../../../experiments/2026-12-12_c209-caption-bow-objective/README.md) | C209 共享 caption 内容 token 袋辅助目标：100 步 A/B 未通过（含证据拼接更正） | 裁决：不通过，不扩步、不扫权重、不转默认 | — |
| 2026-12-12 | [C208](../../../experiments/2026-12-12_c208-default-infonce-bank/README.md) | C208 默认学生 Z InfoNCE + FIFO bank：配置启用与 100 步验证 | 裁决：实现/运行通过 | [记忆/矩][]、[Gauge/故障][] |
| 2026-12-10 | [2026-12-10_tga-teacher-gram](../../../experiments/2026-12-10_tga-teacher-gram/README.md) | 教师锚定跨模态对齐诊断与 TGA/CPD 100 步负结果（2026-12-10） | 结论：问题不是“Z 没有身份”，而是身份按模态分居 | [语义对齐][] |
| 2026-12-10 | [2026-12-10_p1-sample-contrast](../../../experiments/2026-12-10_p1-sample-contrast/README.md) | P1 样本级对比头与 B=1 队列反塌缩：300 步远程对照（2026-12-10） | — | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-10 | [C190](../../../experiments/2026-12-10_c190-c188-hard-negative-replication/README.md) | C190：独立 test 复现 correct−shuffle 与核验对立 hard negatives | — | [数据/评测][] |
| 2026-12-10 | [C177](../../../experiments/2026-12-10_c177-param-window/README.md) | C177：前缀/最终窗口谱损失的编码器参数梯度 | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-10 | [C163](../../../experiments/2026-12-10_c163-crossce-reach/README.md) | C163：固定 8 对跨模态 CE 可达性与源依赖 | — | — |
| 2026-12-10 | [C143](../../../experiments/2026-12-10_c143-attention-position/README.md) | C143：重排/平均目标位置的 attention 输出——候选 CE 反事实 | — | [读出/探针][] |
| 2026-12-09 | [C96](../../../experiments/2026-12-09_c96-cross-txt-weight/README.md) | C96：文本 cross-CE 独立权重百步验收 | — | — |
| 2026-12-09 | [C139](../../../experiments/2026-12-09_c139-spectral-pac-ungate/README.md) | C139：token_spectral 与 PAC 模态门控解耦的百步 A/B | — | [反塌缩/几何][]、[Gauge/故障][] |
| 2026-12-09 | [C138](../../../experiments/2026-12-09_c138-teacher-ce/README.md) | C138：教师语义相似度能否解释学生 CE 候选排序 | — | [读出/探针][] |
| 2026-12-09 | [C123](../../../experiments/2026-12-09_c123-adam-component/README.md) | C123：reader 的 Adam 方向逐损失线性分解 | — | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-09 | [C121](../../../experiments/2026-12-09_c121-autocast-stat-audit/README.md) | C121：C119 之后的二阶/Gram 统计 autocast 审计与精度修复 | — | [记忆/矩][]、[数据/评测][] |
| 2026-12-09 | [C120](../../../experiments/2026-12-09_c120-image-recon-norm-source-audit-v2/README.md) | C120：图像重建归约、固定 RGB 标准化与源交换梯度审计 | 裁决：工程实现和有限梯度等价已验证 | [Decoder 源消费][]、[归一化/尺度][]、[数据/评测][]、[训练/优化][] |
| 2026-12-09 | [C112](../../../experiments/2026-12-09_c112-full-path-loss-attribution/README.md) | C112：全可训练参数路径的活跃损失归因 | — | — |
| 2026-12-09 | [C111](../../../experiments/2026-12-09_c111-multisource-ranking/README.md) | C111：同 step 多源 logistic CE ranking 百步实验 | — | [Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-09 | [C110](../../../experiments/2026-12-09_c110-train-loss-path-stability/README.md) | C110：train 窗口损失路径稳定性 | — | [训练/优化][] |
| 2026-12-09 | [C109](../../../experiments/2026-12-09_c109-loss-path-attribution/README.md) | C109：活跃损失项 × 参数路径归因 | — | — |
| 2026-12-09 | [C100](../../../experiments/2026-12-09_c100-target-logit-margin/README.md) | C100：目标 logit 差 other-source margin 百步实验 | — | [Decoder 源消费][] |
| 2026-12-08 | [C92](../../../experiments/2026-12-08_c92-region-target-jepa/README.md) | C92：occurrence/chain 区域目标 JEPA 百步验收 | — | [区域 Grounding][] |
| 2026-12-08 | [C91](../../../experiments/2026-12-08_c91-spatial-source/README.md) | C91：图像 patch 空间置换——all 候选无一致 margin 效应，LIF own-context… | 结论：all-permuted 的8个 margin 配对 CI 全部跨0，未建立跨… | [Decoder 源消费][]、[Encoder/主干][]、[数据/评测][] |
| 2026-12-08 | [C83](../../../experiments/2026-12-08_c83-c75-j1b-rng-paired-final/README.md) | C83 / C75-J1b：严格同 RNG 的 ctx+Y_hit cosine vs L1 | 裁决：J1b 未通过 | — |
| 2026-12-08 | [C77](../../../experiments/2026-12-08_c77-c75-j1a-cross-pred-l1/README.md) | C75-J1a cross-prediction masked L1：训练误差下降，但跨窗口配对未改善 | 裁决：不转默认、不扫 L1 权重/mask ratio/ε、不改用平滑 L1/Huber/MSE… | — |
| 2026-12-08 | [C73](../../../experiments/2026-12-08_c73-spectral-gradient/README.md) | C73 谱势/escape/higher 梯度审计：文本 head 梯度可达，方向并非一致对抗重建 | 结论：不能声称谱势梯度为零，也不能声称三项反塌缩损失一致对抗重建 | [反塌缩/几何][]、[Decoder 输出][]、[数据/评测][]、[训练/优化][] |
| 2026-12-08 | [C64](../../../experiments/2026-12-08_c64-token-frontend-distill/README.md) | C64 C63 + 逐 token native hidden 保持：早期能量骤降未被阻止… | 裁决：不转默认、不扫 token/NP 权重、不延长 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-08 | [C52](../../../experiments/2026-12-08_c52-content-only-ce/README.md) | C52 非特殊内容词-only dense CE：未恢复内容词或样本级配对 | 裁决：不转默认、不扫 special 列表/目标比例/权重、不延长、不扩大 B | [Decoder 源消费][] |
| 2026-12-08 | [C51](../../../experiments/2026-12-08_c51-dense-ce/README.md) | C51 高秩全 mask + dense cross-CE：训练稳定，但候选配对与一般源效用均未改善 | 裁决：不转默认、不扫权重/目标子集/层、不延长、不扩大 B | [训练/优化][] |
| 2026-12-08 | [C50](../../../experiments/2026-12-08_c50-loss-attribution/README.md) | C50 损失归因与 PAC 目标门控审计：只修报表和文本锚定特例，不改变默认训练轨迹 | 裁决：保留修正 | [Gauge/故障][]、[动力学/Flow][]、[数据/评测][] |
| 2026-12-08 | [C49](../../../experiments/2026-12-08_c49-cross-pred-route/README.md) | C49 cross-prediction reader 路由修复：消除目标/源角色互换，配对仍未恢复 | 裁决：保留正确路由，不把旧 cross_pred 曲线当作正确实现的证据 | [Decoder 源消费][]、[多模态接入][] |
| 2026-12-07 | [2026-12-07_pac-off-ablation](../../../experiments/2026-12-07_pac-off-ablation/README.md) | PAC 包关闭：损失权重与优化器调度同时改变，配对/秩仍未恢复 | — | [训练/优化][] |
| 2026-12-07 | [2026-12-07_gram0-anchor-ablation](../../../experiments/2026-12-07_gram0-anchor-ablation/README.md) | Gram=0（保留 C7-N）100 步消融：未解除集中或配对失败 | — | — |
| 2026-12-07 | [C46](../../../experiments/2026-12-07_c46-native-token/README.md) | C46 逐 token 原生 hidden 蒸馏：训练方向拟合下降，held-out 可读性与配对均未改善 | 裁决：不转默认、不扫权重/层/λ、不延长、不扩大 B | [读出/探针][] |
| 2026-12-07 | [C43](../../../experiments/2026-12-07_c43-mean-residual/README.md) | C43 历史均值残差蒸馏：教师残差信号增强，学生拟合有限且未恢复配对 | 裁决：不转默认、不扫 α/λ/eps、不延长、不扩大 B | — |
| 2026-12-07 | [C35](../../../experiments/2026-12-07_c35-gradient-reach/README.md) | C35 cross/recon/JEPA 梯度可达性：cross 非零且量级可比… | 结论：cross 梯度可达，全可训练参数范数与 recon/JEPA 同量级 | [训练/优化][] |
| 2026-12-07 | [C34](../../../experiments/2026-12-07_c34-native-ridge/README.md) | C34 JEPA pooled Z→原生 SigLIP 教师 ridge：高读出余弦，不恢复配对 | 裁决：不进入 pooled ridge/蒸馏扫参 | [读出/探针][]、[Encoder/主干][] |
| 2026-12-07 | [C33](../../../experiments/2026-12-07_c33-train-window-ce/README.md) | C33 train-split 32 候选 CE：分布内弱正间隔，top1 仍低 | — | — |
| 2026-12-07 | [C31](../../../experiments/2026-12-07_c31-text-tower-mask/README.md) | C31 冻结 SigLIP 文本塔 mask 反事实：小幅 CE 变化，未恢复配对 | — | [数据/评测][] |
| 2026-12-07 | [C27](../../../experiments/2026-12-07_c27-allmask-cf/README.md) | C27 全 mask query + other-source CE margin：single-other… | 裁决：不转默认、不扫权重/margin、不延长、不扩大 B | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-07 | [C26](../../../experiments/2026-12-07_c26-allmask-zero-util/README.md) | C26 全 mask query：zero utility 增强一般图像源使用，但未建立正确配对 | 裁决：不转默认、不扫权重/margin、不延长 | [Decoder 源消费][] |
| 2026-12-07 | [C22](../../../experiments/2026-12-07_c22-alternating/README.md) | C22 短程交替优化：未形成稳定样本级对应，单次窗口符号对 mask 随机性敏感 | 裁决：不延长、不扫阶段长度/lr、不转默认 schedule | — |
| 2026-12-07 | [C21](../../../experiments/2026-12-07_c21-cf-siglip-frozen/README.md) | C21 高秩 SigLIP 冻结 + own/other CE margin：首窗口弱正，第二窗口未复现 | 裁决：不转默认、不扫权重/margin、不追加 full-detach 对照 | [Decoder 源消费][] |
| 2026-12-07 | [C19](../../../experiments/2026-12-07_c19-pc-frozen-both/README.md) | C19 高秩双臂冻结 + 对称 pooled 对比：共同余弦升高，正确配对仍不突出 | 裁决：不转默认、不扫温度/权重、不延长、不扩大 B，停止该 pooled 对比路径 | [Encoder/主干][] |
| 2026-12-06 | [2026-12-06_update-response](../../../experiments/2026-12-06_update-response/README.md) | 文本 JEPA 反转定位与新模态 lr 对照：更新响应、路径和梯度诊断 | — | [多模态接入][]、[训练/优化][] |
| 2026-12-06 | [2026-12-06_teacher-grounding-health](../../../experiments/2026-12-06_teacher-grounding-health/README.md) | SigLIP-2 稠密教师体检：token→region 分布近均匀，遮挡不支持定位伪标签 | — | [数据/评测][]、[区域 Grounding][] |
| 2026-12-06 | [2026-12-06_recon0-frontend-mechanism](../../../experiments/2026-12-06_recon0-frontend-mechanism/README.md) | Recon=0 前端机制消融：recon 不是集中的必要驱动 | — | [记忆/矩][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_query-context](../../../experiments/2026-12-06_query-context/README.md) | Query 可见上下文对照：target-mask vs 全 mask | — | — |
| 2026-12-06 | [2026-12-06_paired-contrast](../../../experiments/2026-12-06_paired-contrast/README.md) | 配对 masked-mean 对称对比：0.3B / B=1,g=4 / 100 步 | — | — |
| 2026-12-06 | [2026-12-06_nocrossrec-frontend-mechanism](../../../experiments/2026-12-06_nocrossrec-frontend-mechanism/README.md) | Recon=0 + Cross=0：前端集中仍存在 | — | [记忆/矩][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_lr-schedule](../../../experiments/2026-12-06_lr-schedule/README.md) | PAC shared 学习率消融：pac_z_lr_scale=1.0 | — | [训练/优化][] |
| 2026-12-06 | [2026-12-06_jepa-only-mechanism](../../../experiments/2026-12-06_jepa-only-mechanism/README.md) | JEPA-only、C7-only 与 Gram=0：能量—秩分叉及 SSM 扫描归因 | — | [反塌缩/几何][]、[记忆/矩][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_gradient-balance](../../../experiments/2026-12-06_gradient-balance/README.md) | 损失梯度平衡与 recon 降权：100/200 步诊断 | — | [训练/优化][] |
| 2026-12-06 | [2026-12-06_grad-attribution](../../../experiments/2026-12-06_grad-attribution/README.md) | 逐损失梯度归因：B=1/g=4 谱势尖峰的放大位置 | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-06 | [2026-12-06_frontend-information-loss](../../../experiments/2026-12-06_frontend-information-loss/README.md) | 前端信息保留定位：attention→首个 SSM→head/core 的逐层谱证据 | — | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-06 | [2026-12-06_centered-cross-pred](../../../experiments/2026-12-06_centered-cross-pred/README.md) | 序列内中心化 cross-prediction：双 seed 短训与预训练检索参照 | — | [归一化/尺度][]、[读出/探针][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g3-no-psivar/README.md) | G2/G3：PR 梯度检查与关闭 psi 方差项消融——仍未恢复序列内有效秩 | 结论：PR 梯度存在但较弱 | [反塌缩/几何][]、[动力学/Flow][]、[训练/优化][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g1-gradient/README.md) | G1 逐损失梯度归因：C7-N 并非无梯度，主要反向目标是 psi 方差项 | — | [反塌缩/几何][]、[动力学/Flow][]、[训练/优化][] |
| 2026-12-06 | [C14](../../../experiments/2026-12-06_c14-context-reconstruction/README.md) | C14 masked-context 重建：训练 CE/MSE 下降，但文本几乎不使用可见上下文… | 裁决：不转默认、不扫权重、不延长同一配方 | [反塌缩/几何][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-06 | [C13](../../../experiments/2026-12-06_c13-direct-context/README.md) | C13 context→target 直接余弦：损失下降，但 mask 不敏感性与配对未改善 | 裁决：不转默认、不扫更大权重、不延长同一配方 | — |
| 2026-12-06 | [2026-12-06_amplifier-ablation](../../../experiments/2026-12-06_amplifier-ablation/README.md) | 单因子放大器消融：只关 higher 或只关 gauss | — | [反塌缩/几何][] |
| 2026-12-05 | [2026-12-05_paired-hsic](../../../experiments/2026-12-05_paired-hsic/README.md) | 配对 HSIC 短程实验：高/低权重与置换检验 | — | [语义对齐][]、[数据/评测][] |
| 2026-12-05 | [2026-12-05_flickr-paired-data](../../../experiments/2026-12-05_flickr-paired-data/README.md) | Flickr/COCO 配对数据消融与读取容量诊断 | 结论：在纯 Flickr 配对 eval 上，换图对 CE 的平均影响仍只有约… | [数据/评测][] |
| 2026-12-05 | [2026-12-05_dense-cross-ce](../../../experiments/2026-12-05_dense-cross-ce/README.md) | 修复非零 pad + dense 跨模态 CE：0.3B / B=1,g=4 / 100 步对照 | — | — |
| 2026-12-05 | [2026-12-05_cross-text-allmask](../../../experiments/2026-12-05_cross-text-allmask/README.md) | 跨模态 query 去捷径：CE / cross_pred 全 mask 短程对照 | — | [Decoder 源消费][] |
| 2026-12-05 | [2026-12-05_counterfactual-source](../../../experiments/2026-12-05_counterfactual-source/README.md) | Other-source 反事实 CE 排序：stop-grad 与完整差分对照 | — | [Decoder 源消费][]、[训练/优化][] |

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
