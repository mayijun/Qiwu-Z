# 损失目标、蒸馏与训练目标设计

> **关注问题**：训练目标与损失设计：JEPA/重建/cross-pred/CE/margin/对比/InfoNCE/HSIC/蒸馏/辅助损失、损失权重/课程/PAC/正则项/多目标调度与目标形式诊断。
> **相关方向**：[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[训练、优化器、调度与恢复](training-optimizer.md)、[读出、线性探针与检索/语义测量](readout-probe.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **43** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-27 | [E023](../../../experiments/2026-12-27_e023-pgsa-nrs-component-ablation-s100/README.md) | [E] E023 PGSA-NRS 组件消融短配对 screen（E008 s6500→s6600，5 arms） | `ablation_completed_with_regression`：G0/G1 全 PASS；full/align_only/noise_only G2 PASS（sd CE −.010/−.009/−.002，primary +.002/+.003/+.0002），ungated G2 FAIL 6 项（sd CE +.137、primary −.218、own−q −.339、cos_img/txt 大降）；门控不可移除；单 seed/100 步，不改默认 | [语义对齐][] |
| 2026-12-27 | [E020](../../../experiments/2026-12-26_e020-pgsa-nrs-from0-long/README.md) | [E] E020 PGSA-NRS from-zero 长训 s100→s4900（v2 门禁 11 stage PASS；对比 E008 s4900） | `long_run_completed_with_regression`：全 stage G0/G1/G2 PASS；s4900 vs E008：A text CE −.123、sd CE −.210、primary +.016、qc CE −.020、cos 持平，但 `own−q` −.216（q_lo +.214，超 0.05 容差）、own top1 .018→.006；保持 DEV opt-in 默认关 | [语义对齐][] |
| 2026-12-26 | [E017](../../../experiments/2026-12-26_e017-pgsa-nrs-kish-pilot/README.md) | [E] E017 PGSA-NRS GPU pilot（Kish+df 门控、相对退火、归一化噪声；E008 s5700→s5800 配对 100 步） | `pilot_pass_mechanism_and_noninferior`：G0/G1/G2 全 PASS；`g_ema=.036` 不饱和、`η .02→1`、noise share `.076`、shrink loss `.0057`；cos_img −.001、sd_ce +.001、primary +.005；仅单 seed/100 步 pilot，停 DEV opt-in | [语义对齐][] |
| 2026-12-26 | [E015](../../../experiments/2026-12-26_e015-pgsa-nrs-pilot/README.md) | [E] E015 PGSA-NRS GPU pilot（E008 s5700→s5800 配对 100 步） | `pilot_fail_stop`：G0/G1 结构门通过，G2 非劣门失败（teacher cos_img −.368、sd_ce +.262、primary −.162、token_spectral 5.78→2.09）；η=1 未退火 + 门控饱和 + shrink 过强，停 DEV | [语义对齐][] |
| 2026-12-26 | [A802](../../../experiments/2026-12-26_a802-text-multires-predictability-census/README.md) | [A] A802 文本多分辨率可预测性普查（token→word→span→caption，条件 o/m/j，OOF ridge + 图像打乱 null） | 三包 g_o token `.08–.13`→caption `.15–.22`；E008 token `.004–.024`/caption `.161`，池化行内残差≈0；细条件(区域+位置bin)行内残差非零（full `.109–.114`/null `.073`，单句 `.289–.303`/null `.185`），区域8 +`.004–.015`；不改默认 | [读出/探针][]、[语义对齐][] |
| 2026-12-24 | [C964](../../../experiments/2026-12-24_c964-sbpt-stage1-pair-manifest/README.md) | [E] C964 SBPT opt-in 短测（100+300 步，源平衡配对训练分布） | `success=false`：300 步回退到 base（sd CE 3.759→3.995、top1 .213→.151），certificate 0/512；Stage 1A 100 步过门但按预注册保留 DEV、不改默认 | [数据/评测][] |
| 2026-12-22 | [C835](../../../experiments/2026-12-22_c835-tgc-scaffold-ablation-100/README.md) | [E] C835 TGC-RTA 结构支架最小化 100 步（去 SAP / 去 stop-grad 两臂） | G2_100 FAIL：native raw .008/.008、source delta .0013、mean energy .87/.93；sap_nosg raw .008/.008、source delta .0024、energy .43/.46；停在 100 步 | [数据/评测][] |
| 2026-12-22 | [C834](../../../experiments/2026-12-22_c834-seed44-tgc-continuous-replication/README.md) | [E] C834 seed44 连续数据流复核：TGC-RTA 100→200→300 步 G2+G3 | seed44 G2/G3 PASS，G0/G1 PASS：natural96 own CE 5.828/5.818、source delta +.0727/+.0622、dead_dims=0；支持 C833 连续流结论 | [数据/评测][] |
| 2026-12-22 | [C833](../../../experiments/2026-12-22_c833-c832-stream-continuous-replication/README.md) | [E] C833 C832 连续数据流纠正复现：补 `--resume-data-skip` 后 TGC-RTA 100→200→300 步 | G2 PASS（A1：R@1 .4143/.4264、own−other +.0207/.0230、source delta +.0219、dead_dims=0），G0/G1 PASS；C832 因重复数据流作废 | [数据/评测][] |
| 2026-12-22 | [C855](../../../experiments/2026-12-22_c855-cdnrd-stage1-probe/README.md) | [P] §2.2.281 CD-NRD 条件 dropout 嵌套残差分解独立冻结探针（rows[24512,25024) 512×5，嵌套 mask l25/l50/l75 + 非嵌套 l50b） | `probe_pass_cdnrd_stage1`：G0–G3 61/61 PASS；l50 嵌套恒等误差 .0006–.0062、iota 恒等 0；rho 单调 span image .0816/text .1492；iota image -.2168/text -.1119（显著负=冗余）；C841/C850 一致性通过；未实现不改默认 | [读出/探针][]、[数据/评测][] |
| 2026-12-22 | [C857](../../../experiments/2026-12-22_c857-cdnrd-stage2-optin-smoke/README.md) | [D] §2.2.281 CD-NRD 阶段 2 opt-in 实现 + CPU 269 passed + GPU 1-step smoke（条件 dropout/donor swap/风险 EMA） | `smoke PASS 35/35`：默认 weight=0 旧路径不变；条件 `[j,empty,o,o]`、swap `2/2/0`、risk/donor/rta `4/4/4`、loss 3.54417、738 梯度张量有限、grad_norm 5.702、peak 6277 MB；初始 W_o=0 致 g_o=iota=0 非效果；远程清理/L0937 释放 | [读出/探针][] |
| 2026-12-21 | [C821](../../../experiments/2026-12-21_c821-cgmce-m-token-scale-calibration/README.md) | [P] C821 CG-MCE-M 独立 token 尺度校准（val1000 [768,1000) 只读冻结 ckpt） | `calibration_ready`：τ_T=0.5、α=0、w=0.02（`H_frac=.134/.239`、`D_sh=.984/.954`、`r=.544/.398`）；本地 B=1/g=1 结构验证 pass；默认仍关、无训练 | [数据/评测][]、[归一化/尺度][] |
| 2026-12-22 | [C817](../../../experiments/2026-12-21_c817-context-conditional-fiber-probe/README.md) | [P] C817 上下文条件 fiber 三候选离线探针（Stage B 全负；CG-MCE Stage B2 pending） | `context_conditional_fiber_all_negative`：Holm 显著（p_holm≈.001）但硬门失败——CG-RC G_C3/G_C4、CG-FCL-C G_C2/G_C3/G_C4；同一冻结包/ψ/估计量下停止修补换参重跑；CG-FCL-C/CG-RC 在线本就不可表达，CG-MCE 仅离线 token 门待 Stage B2（C821/C822 不替代）；不改生产代码/默认 | [读出/探针][]、[数据/评测][] |
| 2026-12-21 | [C813](../../../experiments/2026-12-21_c813-pg-fiber-joint-probe/README.md) | [P] C813 C749/C753 冻结特征上的 PG-JS/PG-FCL/PG-DO fiber 联合/分布目标全折探针 | `pg_fiber_all_candidates_negative`：P0+P1 簇 bootstrap 信号与 Holm 显著，但泄漏削减、残差中立、M4/M5 稳健性与小样本门未全过；停止同数据/同构造目标调参 | [读出/探针][]、[数据/评测][] |
| 2026-12-20 | [C769](../../../experiments/2026-12-20_c769-train-cap-long-horizon-initpatch-freshstream/README.md) | [E] C769 训练期硬 cap 1.95 + init patch + fresh stream 长程（CG-C 检验） | `semantic_fail`：G0/G1/G2/G3/G4/G5 PASS，仅 G1 NI vs C753 FAIL（val top1 `.68066<.6821`、`pr_txt 43.233<43.7`；eval `pr_txt 47.536<48.9`）；CG-C 未满足 | [读出/探针][]、[Decoder 源消费][]、[数据/评测][] |
| 2026-12-20 | [C759](../../../experiments/2026-12-20_c759-train-cap-long-horizon/README.md) | [E] C759 长步训练 cap 1.95 机械失败 | `mechanical_fail`：resume 继承 C749 cfg cap=0，CLI cap 被忽略；实际无 cap 复现 C753（G5 `.459` FAIL）；非训练 cap 结果 | [损失目标][]、[Decoder 源消费][]、[数据/评测][] |
| 2026-12-20 | [C758](../../../experiments/2026-12-20_c758-inference-cap-c753/README.md) | [P] C758 C753 step1800 权重推断硬 cap 1.95 | `inference_cap_health_restored_semantic_preserved_pass`：全门 PASS；G5 `.374`、语义同 C753、G4 own CE `5.167/5.585`、source ΔCE `.460/.404` | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-20 | [C757](../../../experiments/2026-12-20_c757-no-cap-continuation-control/README.md) | [E] C757 C753→step2100 无 cap 续训对照 | `continuation_only_ce_drift`：G0/G1/G6/G2/G3 PASS；G4 natural own CE `5.275/5.765` 与 C755/C756 几乎一致 → CE 代价来自续训本身非 cap；G5 如预期 `.526` FAIL | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-20 | [C756](../../../experiments/2026-12-20_c756-soft-msg-cap-s2100/README.md) | [E] C756 C753→step2100 保序软饱和消息 cap（rho=1.95 soft） | `soft_cap_health_fail`：G5 恢复 `.304`、语义非劣（val `.6963`/eval `.6475`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.107/+.161`（与 C755 硬 cap 近似）；source ΔCE `.551/.489` | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-20 | [C755](../../../experiments/2026-12-20_c755-relative-msg-cap-s2100/README.md) | [E] C755 C753→step2100 相对消息 cap（rho=1.95 hard） | `relative_cap_health_fail`：G5 恢复 `.374`、语义非劣（val `.6973`/eval `.6470`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.104/+.156`；source ΔCE 升至 `.570/.510` | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-20 | [C754](../../../experiments/2026-12-20_c754-g5-msg-scale-counterfactual/README.md) | [P] C754 C753 ckpt 推断时 cross-attn 消息尺度反事实（只读） | `msg_scale_benign_at_040`：s=.87 `msg/h .4605→.4007`，own/natural CE 略降、`Δno-cross` +6.9%；s=0 natural CE +.12；66.4% >.40；不改 C753 裁决 | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-20 | [C753](../../../experiments/2026-12-20_c753-semantic-long-horizon-train28k/README.md) | [E] C753 长步 horizon（train28k 不重叠） | `semantic_long_horizon_health_fail`：G0/G1/G6/G2–G4 PASS，G5 仅 `msg/h .461>.40` FAIL；val512 centered `.6387→.7021`、eval1024 `.5635→.6401`，对 g cos `.909/.958`/`.916/.961`，source ΔCE `.529/.467`；29k/val1k 重叠审计修正 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C749](../../../experiments/2026-12-19_c749-semantic-mean-centering-s600-seed44/README.md) | [E] C749 C746 配方 seed44 step300→600 长步复现（三 seed 补齐） | `seed44_long_horizon_semantic_mean_centering_pass`（G0–G6 PASS）：eval256 raw mean `.6895`、val512 raw `.5938/.6523`、mean/centered `.158/.148`；seed42 一致性容差内 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C751](../../../experiments/2026-12-19_c751-dynamic-prototype-frozen/README.md) | [E] C751 无固定 K 动态原型辅助目标（C747 冻结特征，严格不重叠 fit 986/eval 512，3 seeds×300） | `dynamic_proto_collapse_fail`（G0/G2 PASS、G1 FAIL：dead `.4849`、max share `.1094`、entropy `.7521`、m_final `51.3`；continuous raw `.1898` vs dynamic `.1823`） | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C748](../../../experiments/2026-12-19_c748-semantic-mean-centering-s600-seed43/README.md) | [E] C748 C746 配方 seed43 step300→600 长步复现 | `seed43_long_horizon_semantic_mean_centering_pass`（G0–G6 PASS）：eval256 raw `.7031/.7305`、val512 raw `.5957/.6738`、mean/centered `.191/.156`；seed42 一致性容差内 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C747](../../../experiments/2026-12-19_c747-semantic-mean-centering-s600/README.md) | [E] C747 C746 step300→600 长步续训（resume，schedule_steps=300） | `long_horizon_semantic_mean_centering_pass`（G0–G6 PASS）：eval256 raw `.7070/.7578`、val512 raw `.6074/.6543`、mean/centered `.174/.143`；corrected G6 preflight 通过 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C746](../../../experiments/2026-12-19_c746-semantic-mean-centering/README.md) | [E] C746 semantic-pool 因果 running-mean 去共模（C696+`z_output_center=1`，300 步） | 字面 `centering_mechanism_fail`（G6 ratio 方向写反 erratum）；G0–G5 PASS：raw eval256 `.6328/.7031`、val512 `.5410/.5879`；意图方向 G6 通过；RTA raw_teacher cos `.915/.885` | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-19 | [C742](../../../experiments/2026-12-19_c742-prototype-auxiliary-smallbatch/README.md) | [E] C742 B=1 跨 step 队列 Sinkhorn 均衡 prototype 辅助目标（冻结 c626 特征 + 投影头，3 seeds×300） | 裁决：`prototype_balanced_collapse_fail`（G0/G2/G3 PASS、G1 FAIL：dead `.9661`、entropy `.2099`、max share `.5938`；naive 复现 `.9102/.1540`；Sinkhorn 列和均衡但目标推平后学生 argmax usage 仍塌） | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-18 | [C676](../../../experiments/2026-12-18_c676-sap-semantic-pool/README.md) | [E] C676 SAP 语义注意力池化均值通道 + RTA raw-mean 教师回归 + M4… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C664](../../../experiments/2026-12-18_c664-common-mode-origin/README.md) | [A] C664 共模成因只读诊断（每样本均值近常数、中心化与源消费反事实） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C662](../../../experiments/2026-12-18_c662-icb-scale-diagnosis/README.md) | [A] C662 C661 ICB 尺度/中心化只读诊断（global-mean 主导、CE 塌缩捷径、梯度量级） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C661](../../../experiments/2026-12-18_c661-contemporary-donor-icb/README.md) | [E] C661 当代 donor provenance 修复的 ICB 100 步（ICBDonorBank… | 状态：COMPLETED | [语义对齐][]、[反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-18 | [C660](../../../experiments/2026-12-18_c660-icb-gap-diagnosis/README.md) | [A] C660 ICB train/eval gap 只读诊断（fresh/stale donor、TB 全步） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-18 | [C659](../../../experiments/2026-12-18_c659-head-restored-icb/README.md) | [E] C659 恢复 p0h 兼容文本头 rank16 +… | 状态：COMPLETED | [语义对齐][]、[反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-18 | [C658](../../../experiments/2026-12-18_c658-collapse-decomposition/README.md) | [A] C658 C657 protection-off 塌缩分解（text/image×层几何与 head 谱… | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-17 | [C657](../../../experiments/2026-12-17_c657-icb-protection-off/README.md) | [E] C657 关闭坐标保护 + ICB（固定 tau=.07/w=1/bank64/seed123… | 状态：COMPLETED（2026-12-18 01:15） | [语义对齐][]、[反塌缩/几何][]、[Decoder 源消费][] |
| 2026-12-17 | [C640](../../../experiments/2026-12-17_c640-protected-head-freeze-300/README.md) | [E] C640 冻结保护 head 行 + 固定 curriculum 300… | 状态：COMPLETED | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-17 | [C629](../../../experiments/2026-12-17_c629-protected-head-freeze-200-seed43/README.md) | [E] C629 冻结保护 head 行 + 固定 curriculum 200 步 seed43——G0–G6 全… | 状态：COMPLETED | [语义对齐][] |
| 2026-12-17 | [C628](../../../experiments/2026-12-17_c628-protected-head-freeze-200/README.md) | [E] C628 冻结保护 head 行 + 固定 curriculum 200 步——G0–G6 全… | 状态：COMPLETED | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-17 | [C626](../../../experiments/2026-12-17_c626-c568-cross-objective/README.md) | [E] C626：C568 冻结共享 CCA 头 self→cross 目标单变量实验 | — | [语义对齐][] |
| 2026-12-17 | [C622](../../../experiments/2026-12-17_c622-wraw-200step/README.md) | [E] C622 固定 curriculum 200 步剂量检验——源消费 G1 512 显著增强（+.0399）… | 状态：COMPLETED | [语义对齐][]、[Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-17 | [C604](../../../experiments/2026-12-17_c604-natural-skip-margin/README.md) | [E] C604 自然 caption：decoder 源残差 + source-swap margin（C603… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-16 | [2026-12-16_qwen-token-content-distill](../../../experiments/2026-12-16_qwen-token-content-distill/README.md) | [D] Qwen token 级内容目标蒸馏：方案与预注册草案（未实现、未训练） | 状态：数学方案与 Lean 四引理已完成（lake build 18890 jobs） | — |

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
