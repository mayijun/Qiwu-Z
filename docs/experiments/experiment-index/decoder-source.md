# Decoder 源消费、reader 与源条件通路

> **关注问题**：decoder/reader 是否真正消费源内容：own/other/zero/donor 反事实、source-necessary/SNC、源残差与 skip、cross-attention（M4/M4b）、gate/cap/softcap/余弦覆盖/线性增益、reader 汇聚与源通路定位。
> **相关方向**：[读出、线性探针与检索/语义测量](readout-probe.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[训练、优化器、调度与恢复](training-optimizer.md)、[数据、评测与实验协议审计](data-eval-protocol.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **212** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-21 | [C812](../../../experiments/2026-12-21_c812-joint-gate-wcrta-longhorizon/README.md) | C812 四臂长程联合门：decoder/source/shared geometry/private 检索与 `msg/h` 健康 | 两 cap-on 臂 G4 decoder/source/shared/private 子项全过（source `Δother−own` `.39–.48` CI 正、shared ratio `.992–1.000`），G5 cap-on `.36/.36<.40`；仅 cap-off `wcap0_s43` val256 `msg/h=.4050` 越 `<=.40` 界；联合门失败点是图像 PR 绝对门而非源消费 | [读出/探针][]、[反塌缩/几何][]、[损失目标][] |
| 2026-12-20 | [C769](../../../experiments/2026-12-20_c769-train-cap-long-horizon-initpatch-freshstream/README.md) | C769 训练期硬 cap 1.95 + init patch + fresh stream 长程（CG-C 检验） | `semantic_fail`：G0/G1 centering/improvement/G6/G2/G3/G4/G5 全 PASS（`msg/h .365656/.361177`、own CE `5.1043/5.4711`、source ΔCE `.4622/.3697`）；仅 G1 NI vs C753 FAIL（val top1 `.68066<.6821`、`pr_txt 43.233<43.7`；eval 仅 `pr_txt 47.536<48.9`）；训练期 cap 修复 G5/G4，text PR 缺口来自 fresh stream | [读出/探针][]、[数据/评测][]、[反塌缩/几何][] |
| 2026-12-20 | [C767](../../../experiments/2026-12-20_c767-resume-stream-offset-control/README.md) | C767 续训数据流偏移对照（C753 step1800→2100 无 cap + fresh stream skip 2400） | `stream_offset_removes_ce_drift`（G0/G4 PASS）：fresh stream 移除 C757 CE drift（own CE 低于 C753）；G5 无 cap FAIL；G1 NI 仅 text PR FAIL | [Decoder 输出][]、[读出/探针][]、[数据/评测][] |
| 2026-12-20 | [C760](../../../experiments/2026-12-20_c760-ce-drift-attribution/README.md) | C760 C753→C757 natural96 CE drift 归因（只读模块替换+温度校准） | 预注册 `representation_side_drift`（G0 PASS）：swap A 恢复 93/104% 但 swap B 只转移 27/15% drift（残余 `.028/.025` 超 ±.02，提示 encoder/decoder 交互）；细粒度 decoder blocks 替换恢复 100/96%、head 23/33%、pos/crossattn≈0；温度校准仅恢复 20.2% | [Decoder 输出][]、[读出/探针][]、[数据/评测][] |
| 2026-12-20 | [C762](../../../experiments/2026-12-20_c762-inference-cap-deploy-consistency/README.md) | C762 推断硬 cap 生产路径部署一致性+三 seed 安全 | `deploy_ready_inference_override`（G0/G1/G2 PASS）：C753 生产路径 vs C758 `max_abs_diff=0.0`；C747–C749 msg/h 全降、语义/natural/source 不劣；默认仍 `0.0/hard`，仅显式 opt-in 推断 override | [数据/评测][]、[读出/探针][] |
| 2026-12-20 | [C759](../../../experiments/2026-12-20_c759-train-cap-long-horizon/README.md) | C759 长步训练 cap 1.95 机械失败 | `mechanical_fail`：resume 继承 C749 cfg cap=0，CLI cap 被忽略；实际无 cap 复现 C753（G5 `.459` FAIL）；非训练 cap 结果 | [损失目标][]、[Decoder 源消费][]、[数据/评测][] |
| 2026-12-20 | [C766](../../../experiments/2026-12-20_c766-resume-stream-restart-audit/README.md) | C766 续训数据流重启只读审计 | `resume_stream_restart_confound_confirmed`：续训不恢复数据流游标；C753 stage1/stage2 与 C757 同 manifest/seed 重启，6000 micro-samples 唯一位置 2400（unique `.40`）；CE drift 混杂数据重复 | [数据/评测][] |
| 2026-12-20 | [C758](../../../experiments/2026-12-20_c758-inference-cap-c753/README.md) | C758 C753 step1800 权重推断硬 cap 1.95 | `inference_cap_health_restored_semantic_preserved_pass`：全门 PASS；G5 `.374`、语义同 C753、G4 own CE `5.167/5.585`、source ΔCE `.460/.404` | [损失目标][]、[读出/探针][] |
| 2026-12-20 | [C757](../../../experiments/2026-12-20_c757-no-cap-continuation-control/README.md) | C757 C753→step2100 无 cap 续训对照 | `continuation_only_ce_drift`：G0/G1/G6/G2/G3 PASS；G4 natural own CE `5.275/5.765` 与 C755/C756 几乎一致 → CE 代价来自续训本身非 cap；G5 如预期 `.526` FAIL | [损失目标][]、[读出/探针][] |
| 2026-12-20 | [C756](../../../experiments/2026-12-20_c756-soft-msg-cap-s2100/README.md) | C756 C753→step2100 保序软饱和消息 cap（rho=1.95 soft） | `soft_cap_health_fail`：G5 恢复 `.304`、语义非劣（val `.6963`/eval `.6475`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.107/+.161`（与 C755 硬 cap 近似）；source ΔCE `.551/.489` | [损失目标][]、[读出/探针][] |
| 2026-12-20 | [C755](../../../experiments/2026-12-20_c755-relative-msg-cap-s2100/README.md) | C755 C753→step2100 相对消息 cap（rho=1.95 hard） | `relative_cap_health_fail`：G5 恢复 `.374`、语义非劣（val `.6973`/eval `.6470`）、G0/G1/G6/G2/G3 PASS；仅 G4 FAIL natural own CE `+.104/+.156`；source ΔCE 升至 `.570/.510` | [损失目标][]、[读出/探针][] |
| 2026-12-20 | [C754](../../../experiments/2026-12-20_c754-g5-msg-scale-counterfactual/README.md) | C754 C753 ckpt 推断时 cross-attn 消息尺度反事实（只读） | `msg_scale_benign_at_040`：s=.87 `msg/h .4605→.4007`，own/natural CE 略降、`Δno-cross` +6.9%；s=0 natural CE +.12；66.4% >.40；不改 C753 裁决 | [读出/探针][]、[损失目标][] |
| 2026-12-19 | [C713](../../../experiments/2026-12-19_c713-sap-defaultization-patch/README.md) | C713 SAP 三开关默认化与 patch-policy | COMPLETED — `defaultization_ready`；新默认 cosine/ρ/bound_out_unit=True；旧 ckpt/0.3b_real 兼容；CPU 19 passed；GPU 300 步 cfg_equal、late absΔ=.0197、G0–G5 PASS | [数据/评测][]、[语义对齐][] |
| 2026-12-19 | [C711](../../../experiments/2026-12-19_c711-sap-heldout-fullgate-protocol/README.md) | C711 SAP step600 三 seed 独立 held-out 全门 | COMPLETED（只读）— `heldout_step600_fullgate_pass`；H0–H4 全 PASS；source512 ΔCE +.1183/+.1111/+.1025、natural96 CE 5.886/5.915/5.857、msg/h .2898/.3181/.2846、native centered .7227–.7461/.7422–.7969 | [语义对齐][]、[反塌缩/几何][]、[读出/探针][]、[数据/评测][] |
| 2026-12-19 | [C707](../../../experiments/2026-12-19_c707-sap-bound-out-unit-s600-seed44/README.md) | C707 C698 seed44 step300→step600 长步续训 | 状态：COMPLETED —— `long_horizon_seed44_pass`（G0–G5 全 PASS；source512 ΔCE `+.1071` CI `[+.0889,+.1262]` std `.221`、natural96 CE/top1 `5.578/.1674`；msg/h `.2881`、Δno_cross `+.0307`、Δcross `+.1101`、keys `250.97`、熵 `.9964`） | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C703](../../../experiments/2026-12-19_c703-sap-bound-out-unit-s600-seed43/README.md) | C703 C697 seed43 step300→step600 长步续训 | 状态：COMPLETED —— `long_horizon_seed43_pass`（G0–G5 全 PASS；source512 ΔCE `+.1197` CI `[+.0994,+.1408]` std `.247`、natural96 CE/top1 `5.515/.1911`；msg/h `.3078`、Δno_cross `+.0805`、Δcross `+.1334`、keys `248.08`、熵 `.9943`） | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C702](../../../experiments/2026-12-19_c702-c700-heldout-val-eval/README.md) | C702 C700 step600 检查点 held-out flickr val1k 只读评测 | 状态：COMPLETED（只读诊断）—— `heldout_step600_pass`（H0–H3 全 PASS；source512 ΔCE `+.1183` CI `[+.0994,+.1385]` std `.227`、natural96 CE/top1 `5.886/.1647`；msg/h `.2898`、keys `249.16`、熵 `.9951`、Δno_cross `+.0619`、Δcross `+.1447`） | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C700](../../../experiments/2026-12-19_c700-sap-bound-out-unit-s600/README.md) | C700 C696 step300→step600 续训 | COMPLETED — `long_horizon_pass`（G0–G5 PASS；source512 ΔCE `+.1299` CI `[+.1089,+.1499]`、natural96 CE/top1 `5.551/.1881`；msg/h `.2975`、keys `249.06`、熵 `.9950`） | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C699](../../../experiments/2026-12-19_c699-heldout-val-eval/README.md) | C699 held-out val1k 只读评测（C696–C698） | COMPLETED — `heldout_replication_pass`（H0–H3 PASS；source512 ΔCE `+.0454/+.0414/+.0448` CI 均正、natural96 CE/top1 `5.859/5.889/5.887`；msg/h `.1544/.1575/.1637`、keys `249.0/246.5/252.7`） | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C698](../../../experiments/2026-12-19_c698-sap-bound-out-unit-seed44/README.md) | C698 seed44 复制（SAP + 余弦 Q/K + g=ρ + unit-Frobenius out_proj） | COMPLETED — `unit_projection_seed44_win`（G0–G5 PASS；ΔCE `+.0405` CI 正、natural96 CE/top1 `5.628/.1708`；msg/h `.1693`、keys `252.73`、熵 `.9977`） | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C697](../../../experiments/2026-12-19_c697-sap-bound-out-unit-seed43/README.md) | C697 seed43 复制（SAP + 余弦 Q/K + g=ρ + unit-Frobenius out_proj） | COMPLETED — `unit_projection_seed43_win`（G0–G5 PASS；ΔCE `+.0473` CI 正、natural96 CE/top1 `5.529/.1930`；msg/h `.1538`、keys `246.67`、熵 `.9933`） | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C696](../../../experiments/2026-12-19_c696-sap-bound-out-unit/README.md) | C696 SAP + 余弦 Q/K + 固定 g=ρ + unit-Frobenius out_proj 投影 | COMPLETED — `unit_projection_win`（G0–G5 PASS；ΔCE `+.0559` CI 正、natural96 CE/top1 `5.563/.1876`；msg/h `.1574`、keys `249.07`、熵 `.9950`） | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C695](../../../experiments/2026-12-19_c695-sap-bounded-out-proj/README.md) | C695 SAP + 余弦 Q/K + 固定线性增益 g=ρ + 固定范数 out_proj 投影（K=out_std·d） | 状态：COMPLETED —— `source_health_fail`（G0–G3 PASS、G4/G5 FAIL；natural96 CE/top1 `7.556/.1418`；msg/h `1.6154`、raw msg/h `7.9146`、Δno_cross_attn `−1.6947`；Frobenius K 不约束谱增益） | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C694](../../../experiments/2026-12-19_c694-c693-qk-aware-path-split/README.md) | C694 C693 qk-aware decoder path split（cosine coverage + raw msg/gate） | 状态：COMPLETED（只读诊断）—— `probe_artifact_high_coverage`：实际 cosine keys `238.87/256`、熵 `.9873`；msg/h `.5192`、raw msg/h `2.5438`、Δno_cross_attn `−.2881` | [读出/探针][] |
| 2026-12-19 | [C693](../../../experiments/2026-12-19_c693-sap-cosine-linear-gain/README.md) | C693 SAP stop-grad 300 + decoder cross-attn 余弦 Q/K + 固定线性增益 g=ρ（seed42） | 状态：COMPLETED —— `mechanism_fail`（G0–G4 PASS、G5 FAIL；source512 ΔCE `+.0900` CI 正、natural96 CE/top1 `5.861/.1628`；msg/h `.5192`、Δno_cross_attn `−.2881`；覆盖读数探针 caveat 待 C694） | [语义对齐][]、[反塌缩/几何][]、[读出/探针][] |
| 2026-12-19 | [C692](../../../experiments/2026-12-19_c692-decoder-message-anatomy/README.md) | C692 C683/C684 decoder message anatomy & pathway split（256 eval 样本只读） | 状态：COMPLETED（只读诊断）—— `c640_like_high_msg_low_cover` + `message_growth`：C684 msg/h `.9926`、熵 `.0541`、有效 key `1.62`、Δno_cross_attn `−.7940`；C683 `.5816`/`.3099`/`8.46`/`−.2962` | [读出/探针][] |
| 2026-12-19 | [C691](../../../experiments/2026-12-18_c691-source-message-scale-diag/README.md) | C691 C684 decoder cross-attn message-scale 只读诊断（α∈{0,.25,.5,.75,1}） | 状态：COMPLETED（只读诊断）—— `message_gain_cause`：α 1→0 own CE `6.5192→5.7245`、ΔCE std `1.4805→.0359`、top1 `.1133→.1416`、单调 Spearman 1.0；α=0 源效应消失且 own CE 低于 C683 | [读出/探针][] |
| 2026-12-19 | [C690](../../../experiments/2026-12-18_c690-source-calibration-diag/README.md) | C690 C683/C684 decoder source calibration & train/eval 只读诊断（6×512 probes） | 状态：COMPLETED（只读诊断）—— `global_calibration_drift` + `window_robust` 支持；`train_eval_overfit_gap` 不可检验（manifest eval 前 512 = train 前 512 内容） | [读出/探针][] |
| 2026-12-18 | [C684](../../../experiments/2026-12-18_c684-sap-rta-only-stopgrad-300/README.md) | C684 SAP + RTA-only + stop-grad 300 步（seed42；G4 source health 边界） | 状态：COMPLETED —— `source_health_fail`（G0/G1/G2/G3 PASS、G4 FAIL；source512 ΔCE `+.116` CI `[-.0094,.2484]`、natural96 CE/top1 `6.461/.1225`；不扫参，转只读 source/message 诊断） | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[读出/探针][]、[Decoder 源消费][] |
| 2026-12-18 | [C676](../../../experiments/2026-12-18_c676-sap-semantic-pool/README.md) | C676 SAP 语义注意力池化均值通道 + C675 RTA + M4 gate=1.0 单臂 100… | 状态：COMPLETED —— `semantic_fail`（G4 FAIL 之一） | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C675](../../../experiments/2026-12-18_c675-raw-teacher-anchor/README.md) | C675 Raw token-mean teacher-anchor regression（RTA）+ M4… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C669](../../../experiments/2026-12-18_c669-fast-zcenter/README.md) | C669 B1-fast μ：Z 输出端结构性因果 running-mean W=50 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C665](../../../experiments/2026-12-18_c665-z-output-center/README.md) | C665 Z 输出结构性因果 running-mean 去共模 B1 双臂 100… | 状态：COMPLETED —— `semantic_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C664](../../../experiments/2026-12-18_c664-common-mode-origin/README.md) | C664 共模成因只读诊断（每样本均值近常数、中心化与源消费反事实） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C663](../../../experiments/2026-12-18_c663-centered-icb/README.md) | C663 C661 当代 donor + 因果 running-mean 中心化 ICB 双臂 100… | 状态：COMPLETED —— `negative_or_mechanical_fail` | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C662](../../../experiments/2026-12-18_c662-icb-scale-diagnosis/README.md) | C662 C661 ICB 尺度/中心化只读诊断（global-mean 主导、CE 塌缩捷径、梯度量级） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C661](../../../experiments/2026-12-18_c661-contemporary-donor-icb/README.md) | C661 当代 donor provenance 修复的 ICB 100 步（G4 decoder… | 状态：COMPLETED | [语义对齐][]、[反塌缩/几何][]、[损失目标][] |
| 2026-12-18 | [C660](../../../experiments/2026-12-18_c660-icb-gap-diagnosis/README.md) | C660 C659 ICB gap 只读诊断（fresh/stale donor、数据协议） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][] |
| 2026-12-18 | [C659](../../../experiments/2026-12-18_c659-head-restored-icb/README.md) | C659 恢复 p0h 兼容文本头 rank16 + ICB 100 步（G4 decoder… | 状态：COMPLETED | [语义对齐][]、[反塌缩/几何][]、[损失目标][] |
| 2026-12-18 | [C658](../../../experiments/2026-12-18_c658-collapse-decomposition/README.md) | C658 C657 protection-off 塌缩分解（诊断） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][] |
| 2026-12-17 | [C657](../../../experiments/2026-12-17_c657-icb-protection-off/README.md) | C657 关闭坐标保护 + ICB 100 步（G4 decoder 源消费/输出健康探针） | 状态：COMPLETED | [语义对齐][]、[反塌缩/几何][]、[损失目标][] |
| 2026-12-17 | [C655](../../../experiments/2026-12-17_c655-bounded-linear-gain/README.md) | C655 C654 + 有界线性残差（V RMSNorm + out_proj 单位 Frobenius +… | 状态：COMPLETED（2026-12-17 22:52） | [归一化/尺度][] |
| 2026-12-17 | [C654](../../../experiments/2026-12-17_c654-cosine-linear-gain/README.md) | C654 余弦 Q/K + 固定线性残差增益 g=ρ（300 步 seed42） | 状态：COMPLETED（2026-12-17 21:54） | [归一化/尺度][] |
| 2026-12-17 | [C653](../../../experiments/2026-12-17_c653-linear-source-gain/README.md) | C653 固定线性 cross-attn 残差增益 g=ρ（无饱和）300 步 seed42 | 状态：COMPLETED（2026-12-17 21:03） | [归一化/尺度][] |
| 2026-12-17 | [C652](../../../experiments/2026-12-17_c652-cosine-source-attention/README.md) | C652 cross-attn 余弦归一化 Q/K（logits∈[-1,1]）300 步 seed42 | 状态：COMPLETED（2026-12-17 20:04） | [归一化/尺度][] |
| 2026-12-17 | [C647](../../../experiments/2026-12-17_c647-cross-attn-softcap/README.md) | C647 cross-attn message 软饱和上界（ρ=1/√depth，soft）300 步… | 状态：COMPLETED（2026-12-17 17:12） | [归一化/尺度][] |
| 2026-12-17 | [C646](../../../experiments/2026-12-17_c646-cross-attn-msg-cap/README.md) | C646 cross-attn message RMS 上界（ρ=1/√depth）300 步… | 状态：COMPLETED | [归一化/尺度][] |
| 2026-12-17 | [C640](../../../experiments/2026-12-17_c640-protected-head-freeze-300/README.md) | C640 冻结保护 head 行 + 固定 curriculum 300… | 状态：COMPLETED | [语义对齐][]、[损失目标][] |
| 2026-12-17 | [C635](../../../experiments/2026-12-17_c635-protected-head-freeze-pre-cross-attn/README.md) | C635 pre-decoder source… | 状态：COMPLETED | [语义对齐][]、[Decoder 输出][] |
| 2026-12-17 | [C628](../../../experiments/2026-12-17_c628-protected-head-freeze-200/README.md) | C628 冻结保护 head 行 + 固定 curriculum 200 步——G0–G6 全… | 状态：COMPLETED | [语义对齐][]、[损失目标][] |
| 2026-12-17 | [C624](../../../experiments/2026-12-17_c624-core-norm-ab-wraw-m4/README.md) | C624 core/norm A/B——当前 W_raw+protect+M4 配方保留 hybrid +… | 状态：COMPLETED | [语义对齐][]、[归一化/尺度][]、[Encoder/主干][] |
| 2026-12-17 | [C622](../../../experiments/2026-12-17_c622-wraw-200step/README.md) | C622 固定 curriculum 200 步剂量检验——源消费 G1 512 显著增强（+.0399）… | 状态：COMPLETED | [语义对齐][]、[反塌缩/几何][]、[损失目标][] |
| 2026-12-17 | [C621](../../../experiments/2026-12-17_c621-coordinate-frame-seed43/README.md) | C621 坐标保持 W_raw 帧 seed43 复现——语义对齐 G4 复现，源消费 G1 256 样本… | 状态：COMPLETED | [语义对齐][] |
| 2026-12-17 | [C620](../../../experiments/2026-12-17_c620-coordinate-frame-alignment/README.md) | C620 坐标保持 W_raw 内容坐标帧——G0–G4 全 PASS（首次跨模态语义对齐 +… | 状态：COMPLETED | [语义对齐][] |
| 2026-12-17 | [C618](../../../experiments/2026-12-17_c618-natural-crosstn-seed44-256/README.md) | C618 C616 固定-gate 配方 seed44 + n=256 主样本（G0–G3 全 PASS） | 状态：COMPLETED | — |
| 2026-12-17 | [C617](../../../experiments/2026-12-17_c617-natural-crosstn-seed43/README.md) | C617 C616 固定 gate 配方 seed43 复现（128 主样本源探针） | 状态：COMPLETED | [读出/探针][] |
| 2026-12-17 | [C616](../../../experiments/2026-12-17_c616-natural-crosstn-fixedgate/README.md) | C616 自然 caption：M4 cross-attn 固定 unit gate=1.0（C614 变体） | 状态：COMPLETED | — |
| 2026-12-17 | [C615](../../../experiments/2026-12-17_c615-natural-crosstn-noskip-200/README.md) | C615 C614 配方 200 步稳定性续接（自然 caption M4 cross-attn 无… | 状态：COMPLETED | — |
| 2026-12-17 | [C614](../../../experiments/2026-12-17_c614-natural-crosstn-noskip/README.md) | C614 自然 caption：M4 decoder source cross-attention（无… | 状态：COMPLETED | — |
| 2026-12-17 | [C613](../../../experiments/2026-12-17_c613-natural-crosstn-lr/README.md) | C613 自然 caption：cross-attn 专属 lr×25（C612 欠训练检验） | 状态：COMPLETED | [训练/优化][] |
| 2026-12-17 | [C612](../../../experiments/2026-12-17_c612-natural-crosstn/README.md) | C612 自然 caption：decoder 源 cross-attention 残差（M4 opt-in… | 状态：COMPLETED | — |
| 2026-12-17 | [C605](../../../experiments/2026-12-17_c605-natural-head-lr/README.md) | C605 自然 caption：decoder 源残差 + 输出头参数组学习率倍率（C603 续） | 状态：COMPLETED | [Decoder 输出][]、[训练/优化][] |
| 2026-12-17 | [C604](../../../experiments/2026-12-17_c604-natural-skip-margin/README.md) | C604 自然 caption：decoder 源残差 + source-swap margin（C603… | 状态：COMPLETED | [损失目标][] |
| 2026-12-17 | [C603](../../../experiments/2026-12-17_c603-natural-source-skip/README.md) | C603 自然 caption 训练：decoder hidden 源残差直通 h_out = h +… | 状态：COMPLETED | [Decoder 输出][] |
| 2026-12-17 | [C602](../../../experiments/2026-12-17_c602-natural-skip-sim/README.md) | C602 只读模拟：自然 caption 上 decoder hidden + reader Z… | 状态：COMPLETED（westb4090/L0729，raw/skip_sim.json… | [Decoder 输出][] |
| 2026-12-17 | [C594](../../../experiments/2026-12-17_c594-cloze-head-recalibrated/README.md) | C594 周期性文本输出头重标定（C593b 续）：跟踪 decoder hidden 漂移… | 状态：COMPLETED | [读出/探针][]、[Decoder 输出][] |
| 2026-12-17 | [C593](../../../experiments/2026-12-17_c593-cloze-head-calibrated/README.md) | C593 文本输出头监督帧标定（C589 固定词表 cloze）：把 decoder hidden… | 状态：COMPLETED（C593 首轮 freeze 名单漏… | [语义对齐][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-17 | [C591](../../../experiments/2026-12-17_c591-cloze-source-residual-train/README.md) | C591 可训练源条件 logit 残差（C590 对照：ridge_frozen →… | 状态：COMPLETED | [读出/探针][] |
| 2026-12-17 | [C590](../../../experiments/2026-12-17_c590-cloze-source-residual/README.md) | C590 源条件闭式 logit 残差（C589 固定词表 cloze）：首次跨过 decoder 源消费地板 | 状态：COMPLETED | — |
| 2026-12-17 | [C589](../../../experiments/2026-12-17_c589-fixed-cloze-protected-z/README.md) | C589 固定词表 source-necessary cloze × 保护帧 Z（decoder… | 状态：COMPLETED | — |
| 2026-12-16 | [C588](../../../experiments/2026-12-16_c588-source-swap-margin-c585/README.md) | C588 保护帧 Z + append + source-swap margin：强源身份信号下… | 状态：COMPLETED | [损失目标][]、[读出/探针][] |
| 2026-12-16 | [C587](../../../experiments/2026-12-16_c587-source-access-append-c585/README.md) | C587 保护帧 Z + decoder 直接 source 条件访问（append）：decoder… | 状态：COMPLETED | — |
| 2026-12-16 | [C586](../../../experiments/2026-12-16_c586-decoder-source-gate-c585/README.md) | C586 decoder 源消费门（C585 保护帧 Z 上）：100 步复现 + 只读… | 状态：COMPLETED | [读出/探针][] |
| 2026-12-16 | [C583](../../../experiments/2026-12-16_c583-text-decoder-scope-ab/README.md) | C583 text_decoder-only scope：冻结 reader/encoder 后 C571… | 状态：COMPLETED / NEGATIVE / CLOSED | [Encoder/主干][]、[Decoder 输出][]、[训练/优化][] |
| 2026-12-16 | [C579](../../../experiments/2026-12-16_c579-trajectory-source-gate-v7/README.md) | C579 S1/S2 轨迹预算 · V7 来源门禁与条件一致性 | — | [动力学/Flow][]、[训练/优化][] |
| 2026-12-16 | [C573](../../../experiments/2026-12-16_c573-snc-count-v2/README.md) | C573 SNC 计数 v2：增量双 seed 复现（+.71 / +1.19 nat，246 目标… | 状态：机制增量成立、不可转默认 | [读出/探针][] |
| 2026-12-16 | [C571](../../../experiments/2026-12-16_c571-source-answer-ce-100/README.md) | C571 源条件答案 CE：全词表 own/donor 命中提高，但 2→3 回退、控制尾部与梯度代价未过门 | 状态：COMPLETED /… | [Decoder 输出][]、[训练/优化][] |
| 2026-12-16 | [C569](../../../experiments/2026-12-16_c569-snc-text-scope-ab-100/README.md) | C569：冻结图像/shared 后，SNC 增强源×词选择性；全词表 argmax 改善但 count3… | 状态：MECHANISM_STRONG / PARTIAL_SOURCE_FOLLOWING /… | — |
| 2026-12-16 | [C567](../../../experiments/2026-12-16_c567-snc-count-decoder-100/README.md) | C567 计数 SNC：逐行 margin 修复与训练前预检（未开 0.3B 臂） | 状态：重复预留，不运行 | [损失目标][] |
| 2026-12-16 | [C566](../../../experiments/2026-12-16_c566-pooled-frontend-skip-100/README.md) | C566 池化全宽 skip：把前端已有的对齐结构上保住（预注册，未实现） | 状态：已跑并否决（2026-12-16 16:2x） | [语义对齐][]、[Encoder/主干][] |
| 2026-12-16 | [C562](../../../experiments/2026-12-16_c562-direct-count-source/README.md) | C562 计数任务上的源 token 直连 decoder：固定权重反事实与顺序/主干审计 | 裁决：G0 ✓ | [Encoder/主干][]、[数据/评测][] |
| 2026-12-16 | [C554](../../../experiments/2026-12-16_c554-reader-bypass/README.md) | C554 reader 尾部旁路 100 步 A/B：δ 大幅收窄但 G1 未过、β 近零（未被吸收为 0） | 状态：未过预注册 G1（negative 分支） | [Encoder/主干][] |
| 2026-12-15 | [2026-12-15_e5-token-source-necessity](../../../experiments/2026-12-15_e5-token-source-necessity/README.md) | E5：token 级源必要性审计 → 条件式 token 监督 | 状态：预注册写定 | [数据/评测][] |
| 2026-12-15 | [2026-12-15_e3-frozen-consumer](../../../experiments/2026-12-15_e3-frozen-consumer/README.md) | E3：冻结生成消费者（最小仪器） | 状态：E3 正式 512 行 + E3b 深度对照均完成：主臂 G0 通过、G1 失败 | [数据/评测][] |
| 2026-12-15 | [C535](../../../experiments/2026-12-15_c535-snc-count-ab/README.md) | C535 SNC 计数任务 A/B：机制显著，但 G3/G2 不过、主门符号写错，不能判… | 状态：证据不足 / 不可转默认 | — |
| 2026-12-15 | [C534](../../../experiments/2026-12-15_c534-snc-loss-smoke/README.md) | C534：SNC 损失实现与 CPU 冒烟（opt-in，默认关闭） | 状态：实现完成、冒烟通过、未训练 | [损失目标][]、[训练/优化][] |
| 2026-12-15 | [C533](../../../experiments/2026-12-15_c533-content-word-head-v3-power/README.md) | C533 内容词辅助头 900 步功效补足：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 796 < 800 的密度子门，差 4 行 /… | [损失目标][]、[读出/探针][]、[Gauge/故障][]、[Decoder 输出][] |
| 2026-12-15 | [C529](../../../experiments/2026-12-15_c529-count-source-gate/README.md) | C529：计数源门（T-C）+ 无 decoder 的 reader 带宽探针（只读） | 状态：形式裁决 NO_POWER（L1 未过冻结门槛），但得到三条比裁决更有信息量的事实，其中… | [读出/探针][] |
| 2026-12-15 | [C528](../../../experiments/2026-12-15_c528-content-word-head-v2/README.md) | C528 内容词辅助头 300 步预算扩展：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 290 < 300 的密度子门） | [损失目标][]、[读出/探针][]、[Decoder 输出][]、[训练/优化][] |
| 2026-12-15 | [C525](../../../experiments/2026-12-15_c525-content-word-head/README.md) | C525 内容词辅助头 100 步 A/B：G1/G2 只读探针裁决 | 状态：否决（预注册 negative 分支） | [损失目标][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-15 | [C523](../../../experiments/2026-12-15_c523-sccv-source-verification/README.md) | C523：SCCV —— 让 CE 无法靠位置先验满足的同 caption 反事实验证（设计 + 预注册… | — | — |
| 2026-12-15 | [C521](../../../experiments/2026-12-15_c521-region-erasure-gate/README.md) | C521：区域擦除式归因判据的只读闸门 | 状态：GATE_INVALID_READOUT（两条读数都测不了这个判据；见 §4） | [区域 Grounding][] |
| 2026-12-15 | [C519](../../../experiments/2026-12-15_c519-synthetic-ce-source-conditioning/README.md) | C519：合成 top-down cross-text CE 是否创造 decoder 源条件化（CE-on… | 裁决（冻结）：ZERO_ONLY_STOP | — |
| 2026-12-15 | [C517](../../../experiments/2026-12-15_c517-synthetic-attribute-source-gate/README.md) | C517：合成属性源门（T-S，只读） | 状态：TASK_PRIOR_TOO_STRONG | [读出/探针][] |
| 2026-12-15 | [C513](../../../experiments/2026-12-15_c513-synthetic-decoder-source-ce/README.md) | C513：合成因子上的 decoder source-CE 基线（p0h，只读） | 状态：BASELINE_FLAT_ON_PAIRING | — |
| 2026-12-15 | [C511](../../../experiments/2026-12-15_c511-synthetic-source-ce-preflight/README.md) | C511 / S27：合成 K 因子 query 前提核验与 Lean 下界（无训练） | — | [数据/评测][]、[训练/优化][] |
| 2026-12-15 | [C505](../../../experiments/2026-12-15_c505-source-necessary-content-gate/README.md) | C505：p0h_s400 图像源必要性门（只读） | 状态：SOURCE_USE_PARTIAL，但不支持“正确视觉内容被选择” | [读出/探针][] |
| 2026-12-15 | [C490](../../../experiments/2026-12-15_c490-c464-decoder-bridge-feasibility/README.md) | C490：decoder own/other/zero 管线可行性——16 行区间跨 0，不构成源特异性 | — | [读出/探针][] |
| 2026-12-15 | [C488](../../../experiments/2026-12-15_c488-c464-ckpt-official-transfer/README.md) | C488：C464 同配方恢复 run——官方 eval512 几何弱迁移通过，reader/decoder… | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-15 | [C480](../../../experiments/2026-12-15_c480-crossce-source-vjp-anchor/README.md) | C480：cross-CE 源 token VJP 对冻结锚空间的一阶耦合 | 状态：完成（p0h，两窗口 32/31 有效行）… | [语义对齐][]、[损失目标][] |
| 2026-12-15 | [C474](../../../experiments/2026-12-15_c474-color-counterfactual-source-gate/README.md) | C474：相同全 mask query 的红/蓝互补目标对——数据可识别性与 source-use 门 | 状态：128 对有效评分完成 | [损失目标][]、[数据/评测][] |
| 2026-12-15 | [C452](../../../experiments/2026-12-15_c452-contrast-only-region-source/README.md) | C452：全词汇 mask 后的区域源必要复核——仍无正确区域优势 | 状态：只读完成 | [损失目标][]、[区域 Grounding][] |
| 2026-12-15 | [C446](../../../experiments/2026-12-15_c446-region-source-necessity/README.md) | C446：C192 区域源必要预检——教师 crop 可解，学生未显示稳定区域特异性 | 状态：只读完成 | [区域 Grounding][] |
| 2026-12-15 | [C436](../../../experiments/2026-12-15_c436-ridge-independent-test/README.md) | C436：ridge400 独立行复现——实例迁移通过，反塌缩/语义/decoder 迁移未通过 | 状态：完成 | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-15 | [C423](../../../experiments/2026-12-15_c423-source-token-structure/README.md) | C423 源 token 的均值、残差与顺序：p0h 两窗口只读消融 | 状态：完成 | [损失目标][]、[Encoder/主干][] |
| 2026-12-15 | [C421](../../../experiments/2026-12-15_c421-source-frame-calibration/README.md) | C421 源 token 坐标校准：pooled 帧修正能否改变 decoder 源特异性 | 状态：正式远程 GPU CE 未完成 | [语义对齐][]、[Encoder/主干][] |
| 2026-12-14 | [2026-12-14_source-necessity-quotient](../../../experiments/2026-12-14_source-necessity-quotient/README.md) | G1 源必要性基线：实例身份被语义子空间遮蔽，商空间里训练增益 5.5× | 结论据此收紧为：锚项比 init 略好（−0.035 nat，CI 排除 0），主目标破坏… | [读出/探针][] |
| 2026-12-14 | [2026-12-14_pooled-aux-cotrained-reader](../../../experiments/2026-12-14_pooled-aux-cotrained-reader/README.md) | 弱语义池化辅助 + 共同训练 reader：在“已过门禁”的几何骨架上加语义（预注册，待跑） | 状态：已预注册 | [反塌缩/几何][]、[损失目标][]、[Encoder/主干][] |
| 2026-12-14 | [C397](../../../experiments/2026-12-14_c397-reader-extra-slots/README.md) | C397 reader 带宽/接口：top-k、extra slots 与 slot 专用输出投影预检均为阴性 | 结论：固定锐化只改变支撑，不提高有效秩，且降低 RSA | [多模态接入][] |
| 2026-12-14 | [C394](../../../experiments/2026-12-14_c394-memory-bank-relational/README.md) | C394 几何审计：reader 确实卡在有效秩/带宽；PR 尾部不稳健；二阶目标预注册 | — | [反塌缩/几何][]、[记忆/矩][]、[数据/评测][] |
| 2026-12-14 | [C385](../../../experiments/2026-12-14_c385-discriminative-target-z-oracle/README.md) | C385 内容/稀有词目标能否提高 top-down 特异性：梯度共享下降，donor gap 仍近零 | 状态：完成 | [训练/优化][] |
| 2026-12-14 | [C383](../../../experiments/2026-12-14_c383-source-z-optimization-probe/README.md) | C383 source-Z 优化 oracle：能降低 CE，但不形成稳定身份间隔（p0h，8 行） | — | [读出/探针][]、[训练/优化][] |
| 2026-12-14 | [C382](../../../experiments/2026-12-14_c382-t2i-source-sensitivity/README.md) | C382 T→I 图像重建的文本源敏感性：p0h 几乎为零（只读） | 状态：p0h 初始化基线完成 | [损失目标][] |
| 2026-12-14 | [C380](../../../experiments/2026-12-14_c380-semantic-to-decoder-transfer/README.md) | C380 词级语义到 decoder/instance 的迁移：词 AP 复现，源身份仍为零（100 步） | 状态：100 步 control/pooled 完成，word/source/ridge 探针完成 | [读出/探针][] |
| 2026-12-14 | [C377](../../../experiments/2026-12-14_c377-geometry-plus-cotrained-reader/README.md) | C377 稠密几何骨架 + 任务项对 Z 阻断梯度（已完成，准确率门未过） | 状态：主臂与去蒸馏副臂均完成 | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-14 | [C372](../../../experiments/2026-12-14_c372-recon-image-side/README.md) | C372 稠密像素重建 + 硬锚：梯度变强但被 image_decoder 吸收（已跑） | 状态：已跑（nma1a800，exit 0） | [损失目标][]、[训练/优化][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364b-centered-source-captioning/README.md) | C364b 去 bag 的源视图训练臂：opt-in 已实现、默认关闭、未启动（D6 给出去 bag… | 状态：implemented_default_off | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-14 | [C352](../../../experiments/2026-12-14_c352-centered-token-readout/README.md) | C352 token 读出分解 + 源通道分解：准确率活在每图 bag 码，逐 token 项可拟合但源盲… | — | [归一化/尺度][]、[读出/探针][] |
| 2026-12-14 | [C350](../../../experiments/2026-12-14_c350-frozen-source-full/README.md) | C350 冻结源全训练读出：校准蒸馏 + 冻结源首次同时给出 val CE<ln16、+0.56 nat… | 状态：四条 100 步臂已跑（nma1a800，exit 0） | [损失目标][]、[读出/探针][] |
| 2026-12-14 | [C348](../../../experiments/2026-12-14_c348-frozen-source-rehearsal/README.md) | C348 冻结源 32 样本重复 SFT：解码器能读冻结源（CE gap +0.77 nat）… | 状态：已跑（nma1a800，exit 0） | [归一化/尺度][]、[Decoder 输出][] |
| 2026-12-14 | [C344](../../../experiments/2026-12-14_c344-source-word-readout/README.md) | C344 源词读出加性 logits 路径：已实现、默认关闭、CPU 冒烟通过，预检待主机 | — | [读出/探针][]、[训练/优化][] |
| 2026-12-14 | [C343](../../../experiments/2026-12-14_c343-readout-distill/README.md) | C343 读出教师蒸馏：own CE 首次跌破 ln16（2.69–2.72），但 token 秩塌到… | 结论：信息与线性读出都在，缺的是每样本的稠密信号 | [损失目标][]、[读出/探针][] |
| 2026-12-14 | [C337](../../../experiments/2026-12-14_c337-cloze-direct-access/README.md) | C337 source-necessary cloze + 源 token 直连 decoder：100… | 结论：即使把源 token 直接放进 decoder、且任务在数学上只有"用源"才能低于 ln16… | — |
| 2026-12-14 | [C333](../../../experiments/2026-12-14_c333-combined-cloze-readout/README.md) | C333 reader + token 组合读出：只读判断两条接口是否互补 | 裁决：主门失败 | [读出/探针][] |
| 2026-12-14 | [C332](../../../experiments/2026-12-14_c332-source-direct-access/README.md) | C332 源 token 直连 decoder：100 步后 own CE −0.74 nat，但… | — | — |
| 2026-12-14 | [C330](../../../experiments/2026-12-14_c330-token-cloze-encoder/README.md) | C330 token-level per-position selector：绕开 reader 的… | 裁决：G1a（after own ≥ max(0.25,… | [Encoder/主干][] |
| 2026-12-14 | [C328](../../../experiments/2026-12-14_c328-fixed-vocab-cloze-phase0/README.md) | C328 固定词表 + 常数 query：把 source 变成样本间唯一变量 | 裁决：Phase 0 GO | — |
| 2026-12-14 | [C327](../../../experiments/2026-12-14_c327-local-context-cloze-g1/README.md) | C327 local-context cloze G1：100/400 步双失败，source… | — | — |
| 2026-12-14 | [C325](../../../experiments/2026-12-14_c325-source-swap-margin/README.md) | C325 源交换重建 margin（qres=0）100 步双臂：阴性；qres=0 让 attention… | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-14 | [C325](../../../experiments/2026-12-14_c325-source-specificity-diagnostic/README.md) | C325 G0 只读诊断：跨模态 decoder 对源几乎不变——瓶颈在 reader 的源汇聚，不在… | 结论修正：源不变性不只是"256-token 平均稀释"，而是 reader 输出的 Z… | — |
| 2026-12-14 | [C315](../../../experiments/2026-12-14_c315-source-info-nonlinear/README.md) | C315 源 Z 的非线性 / 注意力探针 | — | [读出/探针][] |
| 2026-12-14 | [C314](../../../experiments/2026-12-14_c314-source-specific-info/README.md) | C314 源 Z 可分特异信息审计 | — | [数据/评测][] |
| 2026-12-13 | [2026-12-13_text-source-audit](../../../experiments/2026-12-13_text-source-audit/README.md) | 文本源只读审计：caption 前缀/长度不是共享身份缺失的主因，C252 训练不获支持 | 裁决：caption 前缀/模板与长度都不是共享身份缺失的主因 | [语义对齐][]、[读出/探针][]、[多模态接入][]、[数据/评测][] |
| 2026-12-13 | [C316](../../../experiments/2026-12-13_c316-reader-frozen-head-cloze/README.md) | C316 reader-only frozen-head cloze：冻结读出下训练 reader | 裁决：失败 | [读出/探针][] |
| 2026-12-13 | [C314](../../../experiments/2026-12-13_c314-cloze-g05-ab/README.md) | C314 判别性 cloze 修正协议：G0.5 冻结 reader 可学性 | 裁决：按预注册，主门失败、诊断门成立 → reader/interface 瓶颈 | [数据/评测][] |
| 2026-12-13 | [C308](../../../experiments/2026-12-13_c308-reader-position-message-geometry/README.md) | C308：逐目标位置 reader 消息几何——换图主要产生序列共同偏移 | 裁决：两窗均支持“z_other−z_own 主要是序列共同偏移”的描述：共同能量占… | [反塌缩/几何][] |
| 2026-12-13 | [C306](../../../experiments/2026-12-13_c306-c302-predictor-samepoint100/README.md) | C306 C302 同点 predictor 条件生成 100 步：未显示稳定 source/配对收益 | 裁决：证据不足，不转默认，不据此延长或扫参 | — |
| 2026-12-13 | [C305](../../../experiments/2026-12-13_c305-reader-clean-text-source-oracle/README.md) | C305 reader clean-text-source oracle：远程实例切换，原始结果未回收… | — | — |
| 2026-12-13 | [C303](../../../experiments/2026-12-13_c303-urgc-source-gate-b-arm/README.md) | C303 URGC T0+T1 短训：B=1 训练可行，但图像源依赖门在两个窗口都未打开 | 裁决：训练健康成立、调度按设计执行（生成项 100 步恒为 0），但源依赖门在 step 400… | [损失目标][] |
| 2026-12-13 | [C302](../../../experiments/2026-12-13_c302-masked-query-reader-token-readout/README.md) | C302 masked-query token 读出：query 仅有有限先验，own-image… | 裁决：reader 没有在 query 之上增加可读出的目标 token 身份 | [读出/探针][] |
| 2026-12-13 | [C299](../../../experiments/2026-12-13_c299-reader-decoder-token-use/README.md) | C299：clean-text 可读性与 masked-query reader/decoder 使用的逐… | 裁决：在 C294 odd-content 可连接的高频 open-class 目标上… | [读出/探针][] |
| 2026-12-13 | [C298](../../../experiments/2026-12-13_c298-donor-margin-gradient-conflict/README.md) | C298 donor-margin 复核：live image-Z 纠正 C295 假象… | 裁决：C295 的 after source 结论因陈旧 image-Z 缓存失效 | [语义对齐][]、[损失目标][]、[训练/优化][] |
| 2026-12-13 | [C296](../../../experiments/2026-12-13_c296-context-specificity/README.md) | C296 文本上下文特异性与 decoder 使用分解 | 状态：已完成两个正式窗口的六臂对照 | — |
| 2026-12-13 | [C295](../../../experiments/2026-12-13_c295-synthetic-minimal-donor-margin/README.md) | C295 合成单因子 donor margin：after 评价缓存失效，结论由 C298… | 状态：原 after source 结果作废 | [损失目标][]、[训练/优化][] |
| 2026-12-13 | [C291](../../../experiments/2026-12-13_c291-full-text-decoder-freeze100/README.md) | C291 完整 text-decoder 冻结：优化剂量下降，但 source 收益跨窗反转、raw Z… | 裁决：机制按设计成立，研究假设未通过稳定复现 | — |
| 2026-12-13 | [C290](../../../experiments/2026-12-13_c290-reader-delta-intervention/README.md) | C290 reader 输出差分放大与同范数随机方向干预 | 裁决：general perturbation / 证据不足 | — |
| 2026-12-13 | [C289](../../../experiments/2026-12-13_c289-source-candidate-ranking/README.md) | C289 16 候选 source-CE 排序：图像源接近/低于置换机会，clean-text 正对照明显更好 | 裁决：没有观察到正确图像 source 的候选选择能力 | [反塌缩/几何][]、[损失目标][]、[数据/评测][] |
| 2026-12-13 | [C287](../../../experiments/2026-12-13_c287-synthetic-semantic-capacity/README.md) | C287 合成因子能力 sanity check：source 条件使用可增强，raw/共享 pooled… | 裁决：能力混合 / 不支持直接宣布对齐成功 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-13 | [C285](../../../experiments/2026-12-13_c285-failure-layer-token-reader-adam/README.md) | C285：失败层的三项只读定位——token 保持、reader 源消息、Adam 更新 | 结论：失败不是“final 文本 Z 完全没有 token 信息”，也不是“bank 梯度主导实际… | [训练/优化][] |
| 2026-12-13 | [C281](../../../experiments/2026-12-13_c281-learnability-prediction-counterfactual/README.md) | C281 可纠正性与预测级反事实：梯度残差预测局部优化响应，不预测语义/source 价值 | 裁决：C278 的去共模残差梯度稳定预测同一配对随后 3 次局部更新的损失下降（ρ=.64/.77… | [训练/优化][] |
| 2026-12-13 | [C268](../../../experiments/2026-12-13_c268-head-only-decoder-control/README.md) | C268 head-only decoder-only 对照：复现大部分泛化，C267 的 head… | 裁决：decoder 对 head-only 输入分布的适应解释了 C267 的大部分 CE 改善 | [读出/探针][] |
| 2026-12-13 | [C266](../../../experiments/2026-12-13_c266-text-head-decoder-sft/README.md) | C266 文本 head+decoder SFT：穿冻结 core 后 held-out 恶化… | 裁决：主路径（head→冻结 core→decoder）未过任何泛化门禁：eval… | [读出/探针][]、[Encoder/主干][]、[Decoder 输出][] |
| 2026-12-13 | [C265](../../../experiments/2026-12-13_c265-raw-core-skip-geometry/README.md) | C265 core-skip 原始几何：只有重拟合 ridge 改善，raw/centered direct… | 裁决：γ=0→2 时，test512 raw direct 仅 1–2 个 top1… | [反塌缩/几何][]、[归一化/尺度][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C261](../../../experiments/2026-12-13_c261-text-decoder-clean-z-fit/README.md) | C261 decoder-only clean-Z SFT：400 行有限拟合、不迁移；16 行重复记忆恶化… | 裁决：400 行主实验只让 fit64 all-valid CE 降 0.327 nats（未达… | [记忆/矩][]、[Decoder 输出][] |
| 2026-12-13 | [C260](../../../experiments/2026-12-13_c260-text-source-mean-baseline/README.md) | C260 文本条件生成的源先验与 decoder 可达性：正确图像源不优于训练均值 | 裁决：own 图像源相对 train512 全局/逐位置均值源没有任务特异优势 | — |
| 2026-12-13 | [C254](../../../experiments/2026-12-13_c254-teacher-g-source-counterfactual/README.md) | C254 教师 g-source 反事实：无配对特异增益，追加 g 甚至轻微恶化 CE | 裁决：主指标 CE(content+other-g) − CE(content+own-g) =… | — |
| 2026-12-13 | [C248](../../../experiments/2026-12-13_c248-predictor-readout-audit/README.md) | C248 predictor/source 教师可读性审计：跨目标回归弱，但同目标 dual 与… | 裁决：必须区分两种“对齐” | [读出/探针][]、[数据/评测][] |
| 2026-12-12 | [C237](../../../experiments/2026-12-12_c237-dual-prediction-error-decomposition/README.md) | C237 双预测误差分解：单侧误差足以破坏配对，decoder 有序列级响应但缺 token 定向移动 | 裁决：不能把低双预测 top1 直接等同于联合几何完全缺失 | — |
| 2026-12-12 | [C227](../../../experiments/2026-12-12_c227-source-query-pair-quality/README.md) | C227：source 样本特异性、query 占位与数据对应质量联合审计 | 裁决：没有发现大规模图文错配、train–eval 图像泄漏或 other donor 同图/同… | [数据/评测][] |
| 2026-12-12 | [C226](../../../experiments/2026-12-12_c226-decoder-donor-token-contrast/README.md) | C226 decoder 同位 donor-token logit：未发现稳定的 donor 词汇移动 | 裁决：other source 没有把相同位置的 decoder logits 稳定推向… | [损失目标][] |
| 2026-12-12 | [C225](../../../experiments/2026-12-12_c225-decoder-source-information-link/README.md) | C225 图像 source 到真实文本 decoder：other 对正确目标 CE/logit… | 裁决：other−own CE 平均 +0.000177 nats，95% paired CI… | — |
| 2026-12-12 | [C224](../../../experiments/2026-12-12_c224-reader-source-information/README.md) | C224 source/query/reader 可读性与源跟随：跨模态信号弱，reader 并非忽略… | 裁决：同模态信息高度可读，跨模态配对信息弱 | [读出/探针][] |
| 2026-12-12 | [C223](../../../experiments/2026-12-12_c223-p0h-image-source-mean-baseline/README.md) | C223 图像跨模态源敏感性与均值基线：p0h 图像 MSE 未超过训练平均图 | 裁决：p0h 在两个窗口的图像 MSE 都略差于训练 512 行像素均值基线 | — |
| 2026-12-12 | [C212](../../../experiments/2026-12-12_c212-source-teacher-strata/README.md) | C212 source-CE 的教师可辨识性分层：未复现，停止训练化 | 裁决：否定“教师越能辨识的样本，学生正确图像源的 CE 优势越大”这一当前配方假设 | — |
| 2026-12-12 | [C205](../../../experiments/2026-12-12_c205-pooled-crossattn-readout/README.md) | C205 pooled → 样本条件 cross-attention 只读读出实验 | 裁决：否定 | [读出/探针][]、[Encoder/主干][] |
| 2026-12-12 | [C202](../../../experiments/2026-12-12_c202-image-text-source-sensitivity/README.md) | C202：对称 image→text token 路由的文本源敏感性预检 | — | [多模态接入][] |
| 2026-12-10 | [C184](../../../experiments/2026-12-10_c184-target-logit-readout/README.md) | C184：目标 logit 分解与 decoder 逐层 readout | — | [读出/探针][] |
| 2026-12-10 | [C181](../../../experiments/2026-12-10_c181-decoder-use/README.md) | C181：reader 增量使用、源身份选择性与 decoder 文本 Z 对照 | — | [读出/探针][]、[Decoder 输出][] |
| 2026-12-10 | [C179](../../../experiments/2026-12-10_c179-reader-components/README.md) | C179：分离 reader 的 source message 与 q 残差尺度 | — | [归一化/尺度][] |
| 2026-12-10 | [C178](../../../experiments/2026-12-10_c178-reader-scale/README.md) | C178：固定 query、隔离 reader 输出尺度的 CE 反事实 | — | [归一化/尺度][] |
| 2026-12-10 | [C172](../../../experiments/2026-12-10_c172-skip-between/README.md) | C172：跳过非诊断 Cb 计算的性能审计（实施后撤回） | — | [数据/评测][]、[训练/优化][] |
| 2026-12-10 | [C171](../../../experiments/2026-12-10_c171-uniform-source-oracle/README.md) | C171：统一 source 协议下的 native/学生/答案正对照 | — | [数据/评测][] |
| 2026-12-10 | [C170](../../../experiments/2026-12-10_c170-source-protocol/README.md) | C170：区域干预排名混杂与全候选 source-mean 复验 | 裁决：不将 source-mean 转为默认，不扫描池化方式/权重，也不据此提出新的… | [数据/评测][]、[区域 Grounding][] |
| 2026-12-10 | [C169](../../../experiments/2026-12-10_c169-pre-post-ln/README.md) | C169：关系核心与 reader 的 Pre-LN / Post-LN 对照 | — | — |
| 2026-12-10 | [C165](../../../experiments/2026-12-10_c165-decoder-reach/README.md) | C165（decoder-reach）：额外训练 text decoder 的固定 8 对对照 | — | — |
| 2026-12-10 | [C164](../../../experiments/2026-12-10_c164-reader-reach/README.md) | C164：额外训练 reader 的固定 8 对跨模态 CE 对照 | — | — |
| 2026-12-10 | [C159](../../../experiments/2026-12-10_c159-grounding-nuisance/README.md) | C159：Z 接地充分性、无关细节反事实与源使用分诊 | — | [数据/评测][]、[区域 Grounding][] |
| 2026-12-10 | [C154](../../../experiments/2026-12-10_c154-phrase-box-oracle/README.md) | C154：phrase–box source intervention oracle | — | [区域 Grounding][] |
| 2026-12-10 | [C144](../../../experiments/2026-12-10_c144-reader-qk-vout/README.md) | C144：reader Q/K 与 V/out 的固定16对可优化性分诊 | 结论： | — |
| 2026-12-10 | [C142](../../../experiments/2026-12-10_c142-attention-conditions/README.md) | C142：reader attention 的 query 条件性与 own/non-own 差异——只读诊断 | — | — |
| 2026-12-10 | [C141](../../../experiments/2026-12-10_c141-reader-source-identity/README.md) | C141：reader pooled 消息的源身份与 query×source 交互——只读探针 | — | [读出/探针][]、[Encoder/主干][] |
| 2026-12-09 | [C97](../../../experiments/2026-12-09_c97-source-gradient/README.md) | C97：own/other/zero 源交换的 CE 梯度敏感性 | — | [训练/优化][] |
| 2026-12-09 | [C133](../../../experiments/2026-12-09_c133-token-source/README.md) | C133：逐 token 跨模态源敏感性的位置分层与 fp32 精度审计 | — | [数据/评测][]、[训练/优化][] |
| 2026-12-09 | [C123](../../../experiments/2026-12-09_c123-adam-component/README.md) | C123：reader 的 Adam 方向逐损失线性分解 | — | [损失目标][]、[训练/优化][] |
| 2026-12-09 | [C120](../../../experiments/2026-12-09_c120-image-recon-norm-source-audit-v2/README.md) | C120：图像重建归约、固定 RGB 标准化与源交换梯度审计 | 裁决：工程实现和有限梯度等价已验证 | [归一化/尺度][]、[损失目标][]、[数据/评测][]、[训练/优化][] |
| 2026-12-09 | [C117](../../../experiments/2026-12-09_c117-decoder-grad-block/README.md) | C117：跨模态文本 CE 的 decoder 参数梯度阻断 | — | [训练/优化][] |
| 2026-12-09 | [C115](../../../experiments/2026-12-09_c115-source-identity/README.md) | C115：固定集 CE 下降中的源身份与参数路径分解 | — | [读出/探针][] |
| 2026-12-09 | [C111](../../../experiments/2026-12-09_c111-multisource-ranking/README.md) | C111：同 step 多源 logistic CE ranking 百步实验 | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-09 | [C100](../../../experiments/2026-12-09_c100-target-logit-margin/README.md) | C100：目标 logit 差 other-source margin 百步实验 | — | [损失目标][] |
| 2026-12-08 | [C91](../../../experiments/2026-12-08_c91-spatial-source/README.md) | C91：图像 patch 空间置换——all 候选无一致 margin 效应，LIF own-context… | 结论：all-permuted 的8个 margin 配对 CI 全部跨0，未建立跨… | [损失目标][]、[Encoder/主干][]、[数据/评测][] |
| 2026-12-08 | [C81](../../../experiments/2026-12-08_c81-offdiag-crosscov/README.md) | C81：LIF 文本 offdiag 新窗口复验与 reader-aligned \(C_{IT}\) 预测 | 裁决： | [语义对齐][] |
| 2026-12-08 | [C69](../../../experiments/2026-12-08_c69-decoder-fp32/README.md) | C69 文本 decoder bf16→fp32 精度审计：小候选排序对微小 CE 差高度敏感 | 裁决：后续不得把 32 候选 top1 的 1–2 个样本变化或平均排名的几名差异当作稳定机制效应 | [数据/评测][]、[训练/优化][] |
| 2026-12-08 | [C68](../../../experiments/2026-12-08_c68-reader-q-skip/README.md) | C68 Reader q 残差反事实：移除 q 捷径损害 CE，配对方向跨 checkpoint 不稳定 | 裁决：不实施 q=0、不训练 q 门控、不扫描 g | [训练/优化][] |
| 2026-12-08 | [C66](../../../experiments/2026-12-08_c66-q-spiking-adapter/README.md) | C66 CrossModalReader Q 支路 LIF/GELU 适配器：实现、Lean/CPU 门禁与… | 状态：默认 none | [Encoder/主干][]、[多模态接入][] |
| 2026-12-08 | [C60](../../../experiments/2026-12-08_c60-region-repro-reader/README.md) | C60 C49 复现、region 第二窗口与 reader/query 梯度诊断 | 结论： | [训练/优化][]、[区域 Grounding][] |
| 2026-12-08 | [C57](../../../experiments/2026-12-08_c57b-online-only/README.md) | C57b online-only 文本塔 no-mask：线性可读性仍在，直接配对与 source 方向未改善 | 裁决：不转默认、不扫 mask 变体/权重/λ/长度、不延长，本轮不再新增组合臂 | [读出/探针][] |
| 2026-12-08 | [C52](../../../experiments/2026-12-08_c52-content-only-ce/README.md) | C52 非特殊内容词-only dense CE：未恢复内容词或样本级配对 | 裁决：不转默认、不扫 special 列表/目标比例/权重、不延长、不扩大 B | [损失目标][] |
| 2026-12-08 | [C49](../../../experiments/2026-12-08_c49-cross-pred-route/README.md) | C49 cross-prediction reader 路由修复：消除目标/源角色互换，配对仍未恢复 | 裁决：保留正确路由，不把旧 cross_pred 曲线当作正确实现的证据 | [损失目标][]、[多模态接入][] |
| 2026-12-07 | [C47](../../../experiments/2026-12-07_c47-decoder-valid/README.md) | C47 decoder valid 协议审计与 100 步对照（训练进行中，结果待补） | 当前状态：100 步训练与双协议探针完成 | [数据/评测][] |
| 2026-12-07 | [C44](../../../experiments/2026-12-07_c44-source-path-gain/README.md) | C44 reader 源通路增益与文本 oracle：不是简单的 attention 幅度过弱 | 裁决：不实施 attention/residual 增益，不新增 pooled 或 oracle… | — |
| 2026-12-07 | [C37](../../../experiments/2026-12-07_c37-token-ce-delta/README.md) | C37 逐目标 token 的 other−own CE：词频/内容词分层无跨窗口稳定信号 | 结论：没有发现可支持加权 CE 的稳定分层 | — |
| 2026-12-07 | [C32](../../../experiments/2026-12-07_c32-reader-isolation/README.md) | C32 reader-only 隔离训练：一般源效用增强，候选配对仍未恢复 | 裁决：不转默认、不延长、不扫 lr/权重 | [训练/优化][] |
| 2026-12-07 | [C29](../../../experiments/2026-12-07_c29-reader-fixed4/README.md) | C29 固定 4 对 reader/decoder 拟合：能记忆但不迁移 | 裁决：通路可以记忆 4 对，但没有 held-out 配对泛化 | [记忆/矩][] |
| 2026-12-07 | [C28](../../../experiments/2026-12-07_c28-relation-field/README.md) | C28 低秩乘性关系 reader：弱正间隔未转化为正确选择，不转默认 | 裁决：不转默认、不扫 K/r/η/lr、不延长、不扩大 B | — |
| 2026-12-07 | [C27](../../../experiments/2026-12-07_c27-allmask-cf/README.md) | C27 全 mask query + other-source CE margin：single-other… | 裁决：不转默认、不扫权重/margin、不延长、不扩大 B | [损失目标][]、[读出/探针][] |
| 2026-12-07 | [C26](../../../experiments/2026-12-07_c26-allmask-zero-util/README.md) | C26 全 mask query：zero utility 增强一般图像源使用，但未建立正确配对 | 裁决：不转默认、不扫权重/margin、不延长 | [损失目标][] |
| 2026-12-07 | [C25](../../../experiments/2026-12-07_c25-zero-util/README.md) | C25 zero-attention source utility：候选 CE 间隔小正… | 裁决：不转默认、不扫权重/margin、不延长 | [读出/探针][] |
| 2026-12-07 | [C21](../../../experiments/2026-12-07_c21-cf-siglip-frozen/README.md) | C21 高秩 SigLIP 冻结 + own/other CE margin：首窗口弱正，第二窗口未复现 | 裁决：不转默认、不扫权重/margin、不追加 full-detach 对照 | [损失目标][] |
| 2026-12-06 | [2026-12-06_frontend-reader-audit](../../../experiments/2026-12-06_frontend-reader-audit/README.md) | Reader 更新、数据配对与 SigLIP-2 前端审计 | 结论： | [Encoder/主干][]、[数据/评测][] |
| 2026-12-05 | [2026-12-05_source-path-diagnosis](../../../experiments/2026-12-05_source-path-diagnosis/README.md) | Source-path 诊断：Z/V、注意力、reader 与 logits 的样本差异 | — | — |
| 2026-12-05 | [2026-12-05_cross-text-allmask](../../../experiments/2026-12-05_cross-text-allmask/README.md) | 跨模态 query 去捷径：CE / cross_pred 全 mask 短程对照 | — | [损失目标][] |
| 2026-12-05 | [2026-12-05_counterfactual-source](../../../experiments/2026-12-05_counterfactual-source/README.md) | Other-source 反事实 CE 排序：stop-grad 与完整差分对照 | — | [损失目标][]、[训练/优化][] |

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
