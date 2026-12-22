# 损失目标、蒸馏与训练目标设计

> **关注问题**：训练目标与损失设计：JEPA/重建/cross-pred/CE/margin/对比/InfoNCE/HSIC/蒸馏/辅助损失、损失权重/课程/PAC/正则项/多目标调度与目标形式诊断。
> **相关方向**：[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[训练、优化器、调度与恢复](training-optimizer.md)、[读出、线性探针与检索/语义测量](readout-probe.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **55** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-22 | [C854](../../../experiments/2026-12-22_c854-eobdc-100-pilot/README.md) | §2.2.280 E-OBDC 100 步两臂 pilot（TGC-RTA 对照 vs E-OBDC 等权欧氏 MSE，无 α/λ） | `pilot_fail_stop_100`：G0/G1/G2 PASS、G3 FAIL 停 100；训练 E-OBDC part `.6266→.1208`（last10 .1335 vs ctrl .3077）、private 占 part 23.9→12.5%；G2 val raw mean `.4395→.3965`、centered `.4531→.4160` 语义恢复；G3 shared `.11676→.12209`（+4.56% 变差；image +11.34% 超 1.05x、text -1.75%），private 相对 -84.66% 但绝对 rel_zero image 2.70/text 1.54/mean 2.12 未过零基线；不扩 200/seed、不调参、默认关闭 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C853](../../../experiments/2026-12-22_c853-eobdc-optin-smoke/README.md) | §2.2.280 E-OBDC opt-in 实现 + CPU 105 passed + B=1 GPU 1-step smoke（无 α/λ 等权欧氏 MSE） | `smoke_pass_eobdc_optin`：27/27 checks；loss `5.0179`、audit 私有份额 `31.13%`、欧氏目标差 0、Z 梯度余弦 `-6.1e-10/+7.0e-9`、grad norm `29.77` 有限；默认 trace/关闭、无 ckpt | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C852](../../../experiments/2026-12-22_c852-obdc-100-pilot/README.md) | §2.2.279 OBDC 100 步两臂 pilot（TGC-RTA 对照 vs OBDC 替换） | `pilot_fail_stop_100`：G0/G1 PASS；G2 语义 FAIL（raw mean `.4395→.0977`、centered `.4629→.1074`）；G3 shared fixed loss `.6110→.8455`（+38.4% 变差）FAIL；private 占 part 82.8%→74.8%、仍约 ctrl 11.6×；不扩 200/seed/不调参 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C851](../../../experiments/2026-12-22_c851-obdc-optin-smoke/README.md) | §2.2.279 OBDC opt-in 实现 + B=1 GPU smoke（固定正交坐标分块双通道损失接入） | `smoke_pass_obdc_optin` 24/24 PASS；CPU 104 passed；loss `21.6495`、OBDC `17.2451`、Z 梯度 ~正交、参数梯度余弦 `1.66e-4`；默认 `raw_teacher_obdc_weight=0` | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C850](../../../experiments/2026-12-22_c850-obdc-stage1-probe/README.md) | §2.2.279 OBDC 固定正交坐标分块双通道目标独立冻结探针（P_s/P_p，全 d 覆盖） | `probe_pass_obdc_stage1`：G0–G4 75/75 PASS；shared .6234/rel .8363、z* .6285、private retention .461/.744、OOF full .758/.505（full−shared +.147/+.134）；未实现不改默认 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C848](../../../experiments/2026-12-22_c848-bltca-optin-smoke/README.md) | §2.2.278 BL-TCA 双通道目标 opt-in 实现与 B=1 smoke | `smoke_pass`：固定 basis/算子非持久、共享 Q_k^T 初始化/私有零初始化读出头、私有均值 buffer、默认 weight=0；CPU 99 passed/11 subtests；GPU action all PASS | [读出/探针][] |
| 2026-12-22 | [C849](../../../experiments/2026-12-22_c849-bltca-100-pilot/README.md) | §2.2.278 BL-TCA 100 步两臂 pilot（替换 TGC-RTA） | `pilot_fail_stop_100`：训练 loss -73.6% 但 G2/G3 FAIL；共享 Z 梯度耦合 + 去掉全 d 锚致语义/几何退化；按预注册停止 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C848](../../../experiments/2026-12-22_c848-bltca-optin-smoke/README.md) | §2.2.278 BL-TCA 双通道目标 opt-in 实现与 B=1 smoke | `smoke_pass`：固定 basis/算子非持久、共享 Q_k^T 初始化/私有零初始化读出头、私有均值 buffer、默认 weight=0；CPU 99 passed/11 subtests；GPU action all PASS | [读出/探针][] |
| 2026-12-22 | [C849](../../../experiments/2026-12-22_c849-bltca-100-pilot/README.md) | §2.2.278 BL-TCA 100 步两臂 pilot（替换 TGC-RTA） | `pilot_fail_stop_100`：训练 loss -73.6% 但 G2/G3 FAIL；共享 Z 梯度耦合 + 去掉全 d 锚致语义/几何退化；按预注册停止 | [语义对齐][]、[读出/探针][] |
| 2026-12-22 | [C847](../../../experiments/2026-12-22_c847-bltca-shared-anchor-probe/README.md) | §2.2.278 BL-TCA 有界残差泄漏公共子空间锚+私有通道冻结探针 | `probe_pass_bltca_anchor`：G0–G3 PASS；语义 .537（相对 .809）、泄漏 .359、交叉项 .209/.147、nl 增益保留 .167/.122；未实现不改默认 | [语义对齐][] |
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
| 2026-12-18 | [C664](../../../experiments/2026-12-18_c664-common-mode-origin/README.md) | C664 共模成因只读诊断（每样本均值近常数、中心化与源消费反事实） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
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
