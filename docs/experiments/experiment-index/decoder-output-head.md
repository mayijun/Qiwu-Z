# Decoder 文本输出、LM Head 与生成解码

> **关注问题**：decoder 输出侧与文本生成：LM head/输出头方向与标定、logit 校准/温度/岭回归、cloze 标定、文本生成/重建/answer、decoder 隐状态压缩与输出健康；与 decoder-source 同时挂接。
> **相关方向**：[读出、线性探针与检索/语义测量](readout-probe.md)、[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[归一化、中心化与尺度/温度](normalization-scaling.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **17** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-28 | [E041](../../../experiments/2026-12-28_e041-grounded-text-comp-aligned-single-caption-s200/README.md) | [E] E041 grounded text completion 对齐单 caption 确认性实验（E036 B s6600→s6800，200 步，A0 vs B） | `confirm_pass_with_guard_fail_no_default`（不默认化）：grounded own CE 5.599→5.455、`donor−own` .214→.375、`prefix_gain_grounded` −.024→+.187、grid s6700/s6800 同向、health/代码漂移全过；I2T CM-NP `P1_dspec_ce` 1.056→.879（Δ −.177）guard 失败 | [数据/评测][]、[Decoder 源消费][] |
| 2026-12-28 | [A815](../../../experiments/2026-12-28_a815-grounded-gi-donor-specificity-audit/README.md) | [A] A815 grounded 数据 `G_I` / donor-image 特异性只读审计 | `go_gi_present`：词法 `suffix_only` +0.4585/+0.3510、SigLIP2 `margin_suffix` +1.0747/+1.0200、JEPA B s6600 grounded `donor−own` +0.2119/+0.2694；可进入 E041 预注册（不训练/不改默认）；detail957 detail token 81.6% 在 prefix（ratio 0.33 suffix 33.6%） | [数据/评测][] |
| 2026-12-28 | [E040](../../../experiments/2026-12-28_e040-text-comp-aligned-single-caption-s300-grid/README.md) | [E] 对齐单 caption 的文本补全确认性扩展（E036 s6600→s6800，300 步总程，A0 vs B，P013 v2） | `confirm_pass_prefix_helpful_grid_consistent`：s6800 own CE A0−B +4.561、top1 .0066→.1801；gap −2.635→+0.256（gap 差 +2.890）；四点 grid 一致；baseline 方向一致；guards/health 全过；B 端点稳定、A0 端点波动；不默认化 | [数据/评测][] |
| 2026-12-28 | [E036](../../../experiments/2026-12-28_e036-text-comp-aligned-single-caption-s100/README.md) | [E] 对齐单 caption 训练的文本补全 screen（100 步，A0 vs B，P013 v2） | `screen_pass_prefix_helpful`：单 caption 训练下 prefix 条件化迁移到 detail957（own CE A0−B +3.672、top1 .0084→.1570；gap −2.913→+0.272，gap 差 +3.185；grid 一致；guards/health 全过；T2I 源使用仍弱） | [数据/评测][] |
| 2026-12-28 | [A812](../../../experiments/2026-12-28_a812-prefix-conditioning-and-checkpoint-grid-diagnostic/README.md) | [A] A812 只读诊断：前缀条件化输入一致性 + checkpoint grid 复核 | 只读审计：B 在训练分布 concat 上学会 prefix（gap +0.44、sweep 单调改善），detail957 单 caption 仍前缀有害（gap −1.55、sweep 单调恶化）⇒ 分布迁移失败；P013 漏传 `semantic_mask`；checkpoint grid 单点波动大 | [数据/评测][] |
| 2026-12-28 | [E034](../../../experiments/2026-12-28_e034-text-comp-prefix-suffix-s300/README.md) | [E] E034 文本补全任务（prefix→suffix）300 步对比（E008 s6500→6800） | `screen_pass_proceed_to_extend`：P013 957 own CE 配对 A0−B +2.2663 [+2.1719,+2.3573]、top1 .0075→.0277、no_prefix +1.7474、prior_all +0.9524；no_prefix 诊断 `prefix_still_harmful`；图像 mse_self .05474→.05401；不默认化 | [损失目标][]、[数据/评测][] |
| 2026-12-28 | [E030](../../../experiments/2026-12-28_e030-text-comp-prefix-suffix-s500/README.md) | [E] E030 文本补全任务（prefix→suffix）500 步扩展（E008 s6500→7000） | `screen_pass_proceed_to_extend`：P013 957 own CE 配对 A0−B +0.9110 [+0.8379,+0.9809]、top1 .0063→.0221、no_prefix +2.8317、prior_all +1.9484；图像 mse_self .05114 不变；不默认化，进入 900 步 E031 | [损失目标][]、[数据/评测][] |
| 2026-12-28 | [E029](../../../experiments/2026-12-28_e029-text-comp-prefix-suffix-s100/README.md) | [E] E029 文本补全任务（prefix→suffix）100 步 screen（E008 s6500→6600） | `screen_pass_proceed_to_extend`：P013 957 own CE 配对 A0−B +0.4931 [+0.4516,+0.5347]、top1 .0067→.0092、no_prefix +0.8857、prior_all +0.4415；图像 mse_self .0501→.0498；不默认化，进入 500 步扩展 | [损失目标][]、[数据/评测][] |
| 2026-12-28 | [P013](../../../experiments/2026-12-28_p013-text-image-generation-endpoints-e008-s6500/README.md) | [P] P013 E008 s6500 四能力生成端点基线（文本 prefix→suffix 补全 + 图像全 mask 先验） | 只读：文本 own CE 9.47/top1 .010 vs donor 9.88 vs no_prefix 8.45/.030（前缀有害，donor 更差 +0.42）；图像 prior MSE .0807 vs mean_image .0754 vs self .0511（先验弱于均值图） | [数据/评测][]、[读出/探针][] |
| 2026-12-20 | [C769](../../../experiments/2026-12-20_c769-train-cap-long-horizon-initpatch-freshstream/README.md) | [E] C769 训练期硬 cap 1.95 + init patch + fresh stream 长程（CG-C 检验） | `semantic_fail`：G0/G1/G2/G3/G4/G5 PASS，仅 G1 NI vs C753 FAIL（val top1 `.68066<.6821`、`pr_txt 43.233<43.7`；eval `pr_txt 47.536<48.9`）；CG-C 未满足 | [读出/探针][]、[Decoder 源消费][]、[数据/评测][] |
| 2026-12-20 | [C767](../../../experiments/2026-12-20_c767-resume-stream-offset-control/README.md) | [E] C767 续训数据流偏移对照（C753 step1800→2100 无 cap + fresh stream skip 2400） | `stream_offset_removes_ce_drift`（G0/G4 PASS）：fresh stream 移除 C757 CE drift（own CE 低于 C753）；G5 无 cap FAIL；G1 NI 仅 text PR FAIL | [Decoder 源消费][]、[读出/探针][]、[数据/评测][] |
| 2026-12-20 | [C760](../../../experiments/2026-12-20_c760-ce-drift-attribution/README.md) | [A] C760 C753→C757 natural96 CE drift 归因（只读模块替换+温度校准） | 预注册 `representation_side_drift`（G0 PASS）：decoder blocks 替换恢复 100/96%、head 23/33%、温度校准仅恢复 20.2% | [Decoder 源消费][]、[读出/探针][]、[数据/评测][] |
| 2026-12-17 | [C635](../../../experiments/2026-12-17_c635-protected-head-freeze-pre-cross-attn/README.md) | [E] C635 pre-decoder source… | 状态：COMPLETED | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-17 | [C605](../../../experiments/2026-12-17_c605-natural-head-lr/README.md) | [E] C605 自然 caption：decoder 源残差 + 输出头参数组学习率倍率（C603 续） | 状态：COMPLETED | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-17 | [C603](../../../experiments/2026-12-17_c603-natural-source-skip/README.md) | [E] C603 自然 caption 训练：decoder hidden 源残差直通 h_out = h +… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-17 | [C602](../../../experiments/2026-12-17_c602-natural-skip-sim/README.md) | [A] C602 只读模拟：自然 caption 上 decoder hidden + reader Z… | 状态：COMPLETED（westb4090/L0729，raw/skip_sim.json… | [Decoder 源消费][] |
| 2026-12-17 | [C601](../../../experiments/2026-12-17_c601-natural-head-probe/README.md) | [P] C601 自然 caption 只读探针：hidden 源差异衰减到 .0056，闭式词表头也不改善源依赖 | 状态：COMPLETED（westb4090/L0728，raw/probe.json，已释放租约） | [读出/探针][] |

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
[数据/评测]: data-eval-protocol.md
[训练/优化]: training-optimizer.md
[区域 Grounding]: region-grounding.md
