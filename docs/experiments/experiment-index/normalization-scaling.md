# 归一化、中心化与尺度/温度

> **关注问题**：归一化与尺度：LayerNorm / scalar RMS / RMSNorm、QK norm、token/序列中心化与 position centered、标准化/温度/logit scaling、q-adapter 归一与 scale/normalize 结构。
> **相关方向**：[Encoder、主干与池化/序列结构](encoder-trunk-pooling.md)、[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[读出、线性探针与检索/语义测量](readout-probe.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **13** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-24 | [C970](../../../experiments/2026-12-24_c970-rms-perdim-audit-300/README.md) | [E] C970 `core_norm_kind=rms` 逐维 γ 300 步训练+审计 | `audit_target_unmet`：训练/ckpt 健康（300 步 2381s、nonfinite=0、audit pass），但 γ hook 仅命中 anchor norm（13 个全 1.0）、`pre_norm_token_stats` norm_count=0，未达成逐维 γ 审计目标；评测与 C962 同臂漂移 0.05–0.08 不构成新证据；默认 `layernorm` 不变 | [数据/评测][] |
| 2026-12-24 | [C959](../../../experiments/2026-12-24_c959-rms-vs-layernorm-s300/README.md) | [E] C959 `layernorm` vs `scalar_rms` 300 步双臂（当前 `0.3b_stream`，双臂重建 shared core） | `no_significant_difference`：主指标 RMS−LN Δ +.01584 [−.00445,+.03539]；RMS donor support/own CE/agreement 更好、LN exact top1/图像 MSE 更好；默认 `layernorm` 不变 | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-21 | [C821](../../../experiments/2026-12-21_c821-cgmce-m-token-scale-calibration/README.md) | [P] C821 CG-MCE-M 教师温度/权重尺度独立校准（真实词表 V=256000 冻结 ckpt） | `calibration_ready`：τ_T=0.5、α=0、w=0.02（`w_hat=.0192`；C753 `w=.03` 比值 1.5）；主选 `H_frac=.134`、`D_sh=.984`、`r=.544`；不改默认 | [损失目标][]、[数据/评测][] |
| 2026-12-17 | [C653](../../../experiments/2026-12-17_c653-linear-source-gain/README.md) | [E] C653 固定线性 cross-attn 残差增益 g=ρ（无饱和）300 步 seed42 | 状态：COMPLETED（2026-12-17 21:03） | [Decoder 源消费][] |
| 2026-12-17 | [C652](../../../experiments/2026-12-17_c652-cosine-source-attention/README.md) | [E] C652 cross-attn 余弦归一化 Q/K（logits∈[-1,1]）300 步 seed42 | 状态：COMPLETED（2026-12-17 20:04） | [Decoder 源消费][] |
| 2026-12-17 | [C649](../../../experiments/2026-12-17_c649-transformer-qk-norm-seed-variance/README.md) | [E] C649 transformer × QK 归一化：两 seed 方差裁决（未复现 C645） | 裁决：不支持 QK 归一化提升 transformer（也不支持它会稳定地拖差，CI 都跨 0） | [反塌缩/几何][]、[Encoder/主干][]、[训练/优化][] |
| 2026-12-17 | [C647](../../../experiments/2026-12-17_c647-cross-attn-softcap/README.md) | [E] C647 cross-attn message 软饱和上界（ρ=1/√depth，soft）300 步… | 状态：COMPLETED（2026-12-17 17:12） | [Decoder 源消费][] |
| 2026-12-17 | [C646](../../../experiments/2026-12-17_c646-cross-attn-msg-cap/README.md) | [E] C646 cross-attn message RMS 上界（ρ=1/√depth）300 步… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-17 | [C645](../../../experiments/2026-12-17_c645-transformer-qk-norm-lr-schedule/README.md) | [E] C645 transformer × QK 归一化（三格） | — | [Encoder/主干][]、[训练/优化][] |
| 2026-12-17 | [C637](../../../experiments/2026-12-17_c637-core-norm-2x2-position/README.md) | [E] C637 core × norm 2×2 与只读位置/顺序诊断 | 状态：四格完成 + 行为/位置探针完成 | [Encoder/主干][] |
| 2026-12-17 | [C624](../../../experiments/2026-12-17_c624-core-norm-ab-wraw-m4/README.md) | [E] C624 core/norm A/B——当前 W_raw+protect+M4 配方保留 hybrid +… | 状态：COMPLETED | [语义对齐][]、[Decoder 源消费][]、[Encoder/主干][] |
| 2026-12-16 | [2026-12-16_g3-triage-operating-characteristic-v123](../../../experiments/2026-12-16_g3-triage-operating-characteristic-v123/README.md) | [P] G3/v123：分诊统计的工作特性——收缩/插值混淆、尺度无关归位比与功效边界 | — | — |
| 2026-12-16 | [2026-12-16_g2-scale-floor-v102](../../../experiments/2026-12-16_g2-scale-floor-v102/README.md) | [P] G2/v102：正交帧残差的尺度下界，以及"为什么被拒"的原因诊断 | — | [反塌缩/几何][] |

[语义对齐]: alignment-coordinate.md
[Decoder 源消费]: decoder-source.md
[反塌缩/几何]: anticollapse-geometry.md
[记忆/矩]: memory-moments.md
[损失目标]: loss-objective.md
[读出/探针]: readout-probe.md
[Encoder/主干]: encoder-trunk-pooling.md
[多模态接入]: multimodal-access-routing.md
[Gauge/故障]: gauge-fault-isolation.md
[Decoder 输出]: decoder-output-head.md
[数据/评测]: data-eval-protocol.md
[训练/优化]: training-optimizer.md
