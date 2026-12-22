# Decoder 源消费、reader 与源条件通路

> **关注问题**：decoder/reader 是否真正消费源内容：own/other/zero/donor 反事实、source-necessary/SNC、源残差与 skip、cross-attention（M4/M4b）、gate/cap/softcap/余弦覆盖/线性增益、reader 汇聚与源通路定位。
> **相关方向**：[读出、线性探针与检索/语义测量](readout-probe.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[训练、优化器、调度与恢复](training-optimizer.md)、[数据、评测与实验协议审计](data-eval-protocol.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **73** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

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
| 2026-12-19 | [C694](../../../experiments/2026-12-19_c694-c693-qk-aware-path-split/README.md) | C694 C693 qk-aware decoder path split（cosine coverage + raw msg/gate） | 状态：COMPLETED（只读诊断）—— `probe_artifact_high_coverage`：实际 cosine keys `238.87/256`、熵 `.9873`；msg/h `.5192`、raw msg/h `2.5438`、Δno_cross_attn `−.2881` | [读出/探针][] |
| 2026-12-19 | [C692](../../../experiments/2026-12-19_c692-decoder-message-anatomy/README.md) | C692 C683/C684 decoder message anatomy & pathway split（256 eval 样本只读） | 状态：COMPLETED（只读诊断）—— `c640_like_high_msg_low_cover` + `message_growth`：C684 msg/h `.9926`、熵 `.0541`、有效 key `1.62`、Δno_cross_attn `−.7940`；C683 `.5816`/`.3099`/`8.46`/`−.2962` | [读出/探针][] |
| 2026-12-19 | [C691](../../../experiments/2026-12-18_c691-source-message-scale-diag/README.md) | C691 C684 decoder cross-attn message-scale 只读诊断（α∈{0,.25,.5,.75,1}） | 状态：COMPLETED（只读诊断）—— `message_gain_cause`：α 1→0 own CE `6.5192→5.7245`、ΔCE std `1.4805→.0359`、top1 `.1133→.1416`、单调 Spearman 1.0；α=0 源效应消失且 own CE 低于 C683 | [读出/探针][] |
| 2026-12-19 | [C690](../../../experiments/2026-12-18_c690-source-calibration-diag/README.md) | C690 C683/C684 decoder source calibration & train/eval 只读诊断（6×512 probes） | 状态：COMPLETED（只读诊断）—— `global_calibration_drift` + `window_robust` 支持；`train_eval_overfit_gap` 不可检验（manifest eval 前 512 = train 前 512 内容） | [读出/探针][] |
| 2026-12-18 | [C676](../../../experiments/2026-12-18_c676-sap-semantic-pool/README.md) | C676 SAP 语义注意力池化均值通道 + C675 RTA + M4 gate=1.0 单臂 100… | 状态：COMPLETED —— `semantic_fail`（G4 FAIL 之一） | [语义对齐][]、[反塌缩/几何][]、[Encoder/主干][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C664](../../../experiments/2026-12-18_c664-common-mode-origin/README.md) | C664 共模成因只读诊断（每样本均值近常数、中心化与源消费反事实） | 状态：COMPLETED（只读诊断） | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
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
| 2026-12-16 | [C579](../../../experiments/2026-12-16_c579-trajectory-source-gate-v7/README.md) | C579 S1/S2 轨迹预算 · V7 来源门禁与条件一致性 | — | [动力学/Flow][]、[训练/优化][] |
| 2026-12-16 | [C573](../../../experiments/2026-12-16_c573-snc-count-v2/README.md) | C573 SNC 计数 v2：增量双 seed 复现（+.71 / +1.19 nat，246 目标… | 状态：机制增量成立、不可转默认 | [读出/探针][] |
| 2026-12-16 | [C571](../../../experiments/2026-12-16_c571-source-answer-ce-100/README.md) | C571 源条件答案 CE：全词表 own/donor 命中提高，但 2→3 回退、控制尾部与梯度代价未过门 | 状态：COMPLETED /… | [Decoder 输出][]、[训练/优化][] |
| 2026-12-16 | [C569](../../../experiments/2026-12-16_c569-snc-text-scope-ab-100/README.md) | C569：冻结图像/shared 后，SNC 增强源×词选择性；全词表 argmax 改善但 count3… | 状态：MECHANISM_STRONG / PARTIAL_SOURCE_FOLLOWING /… | — |
| 2026-12-16 | [C567](../../../experiments/2026-12-16_c567-snc-count-decoder-100/README.md) | C567 计数 SNC：逐行 margin 修复与训练前预检（未开 0.3B 臂） | 状态：重复预留，不运行 | [损失目标][] |
| 2026-12-16 | [C566](../../../experiments/2026-12-16_c566-pooled-frontend-skip-100/README.md) | C566 池化全宽 skip：把前端已有的对齐结构上保住（预注册，未实现） | 状态：已跑并否决（2026-12-16 16:2x） | [语义对齐][]、[Encoder/主干][] |
| 2026-12-16 | [C562](../../../experiments/2026-12-16_c562-direct-count-source/README.md) | C562 计数任务上的源 token 直连 decoder：固定权重反事实与顺序/主干审计 | 裁决：G0 ✓ | [Encoder/主干][]、[数据/评测][] |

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
