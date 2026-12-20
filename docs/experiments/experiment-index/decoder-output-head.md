# Decoder 文本输出、LM Head 与生成解码

> **关注问题**：decoder 输出侧与文本生成：LM head/输出头方向与标定、logit 校准/温度/岭回归、cloze 标定、文本生成/重建/answer、decoder 隐状态压缩与输出健康；与 decoder-source 同时挂接。
> **相关方向**：[读出、线性探针与检索/语义测量](readout-probe.md)、[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[归一化、中心化与尺度/温度](normalization-scaling.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **42** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-20 | [C769](../../../experiments/2026-12-20_c769-train-cap-long-horizon-initpatch-freshstream/README.md) | C769 训练期硬 cap 1.95 + init patch + fresh stream 长程（CG-C 检验） | `semantic_fail`：G0/G1 centering/improvement/G6/G2/G3/G4/G5 全 PASS（`msg/h .365656/.361177`、own CE `5.1043/5.4711` 比 C753 低 `−.0654/−.1198`）；仅 G1 NI vs C753 FAIL（val top1 `.68066<.6821`、`pr_txt 43.233<43.7`；eval 仅 `pr_txt 47.536<48.9`） | [读出/探针][]、[decoder 源][]、[数据/评估][] |
| 2026-12-20 | [C767](../../../experiments/2026-12-20_c767-resume-stream-offset-control/README.md) | C767 续训数据流偏移对照（C753 step1800→2100 无 cap + fresh stream skip 2400） | `stream_offset_removes_ce_drift`（G0/G4 PASS）：fresh stream 移除 C757 CE drift（own CE 低于 C753）；G5 无 cap FAIL；G1 NI 仅 text PR FAIL | [Decoder 源消费][]、[读出/探针][]、[数据/评测协议][] |
| 2026-12-20 | [C760](../../../experiments/2026-12-20_c760-ce-drift-attribution/README.md) | C760 C753→C757 natural96 CE drift 归因（只读模块替换+温度校准） | 预注册 `representation_side_drift`（G0 PASS）：decoder blocks 替换恢复 100/96%、head 23/33%、温度校准仅恢复 20.2% | [Decoder 源消费][]、[读出/探针][]、[数据/评测协议][] |
| 2026-12-17 | [C635](../../../experiments/2026-12-17_c635-protected-head-freeze-pre-cross-attn/README.md) | C635 pre-decoder source… | 状态：COMPLETED | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-17 | [C605](../../../experiments/2026-12-17_c605-natural-head-lr/README.md) | C605 自然 caption：decoder 源残差 + 输出头参数组学习率倍率（C603 续） | 状态：COMPLETED | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-17 | [C603](../../../experiments/2026-12-17_c603-natural-source-skip/README.md) | C603 自然 caption 训练：decoder hidden 源残差直通 h_out = h +… | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-17 | [C602](../../../experiments/2026-12-17_c602-natural-skip-sim/README.md) | C602 只读模拟：自然 caption 上 decoder hidden + reader Z… | 状态：COMPLETED（westb4090/L0729，raw/skip_sim.json… | [Decoder 源消费][] |
| 2026-12-17 | [C601](../../../experiments/2026-12-17_c601-natural-head-probe/README.md) | C601 自然 caption 只读探针：hidden 源差异衰减到 .0056，闭式词表头也不改善源依赖 | 状态：COMPLETED（westb4090/L0728，raw/probe.json，已释放租约） | [读出/探针][] |
| 2026-12-17 | [C599](../../../experiments/2026-12-17_c599-cloze-head-rawridge/README.md) | C599 输出头标定的原空间中心化岭回归（C598 续）：去掉逐维标准化的 1/sd 放大 | 状态：COMPLETED | [归一化/尺度][]、[读出/探针][] |
| 2026-12-17 | [C598](../../../experiments/2026-12-17_c598-cloze-head-holdtemp/README.md) | C598 输出头标定的真留出温度校准（C597 续）：在不交 train 留出集联合选 λ 与 τ | 状态：COMPLETED | [归一化/尺度][]、[读出/探针][] |
| 2026-12-17 | [C597](../../../experiments/2026-12-17_c597-cloze-head-augcal/README.md) | C597 输出头标定的增强分布匹配（C596 续）：标定/重标定包含水平翻转副本 | 状态：COMPLETED | [读出/探针][] |
| 2026-12-17 | [C596](../../../experiments/2026-12-17_c596-cloze-head-cv/README.md) | C596 输出头标定的真留出岭正则选择（C595 续）：取消温度、按留出 CE 选 λ | 状态：COMPLETED | [归一化/尺度][]、[损失目标][]、[读出/探针][] |
| 2026-12-17 | [C595](../../../experiments/2026-12-17_c595-cloze-head-temp/README.md) | C595 文本输出头标定的温度校准（C594 续）：控制 logit 尺度并检验训练健康 | 状态：COMPLETED | [归一化/尺度][]、[读出/探针][] |
| 2026-12-17 | [C594](../../../experiments/2026-12-17_c594-cloze-head-recalibrated/README.md) | C594 周期性文本输出头重标定（C593b 续）：跟踪 decoder hidden 漂移… | 状态：COMPLETED | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-17 | [C593](../../../experiments/2026-12-17_c593-cloze-head-calibrated/README.md) | C593 文本输出头监督帧标定（C589 固定词表 cloze）：把 decoder hidden… | 状态：COMPLETED（C593 首轮 freeze 名单漏… | [语义对齐][]、[Decoder 源消费][]、[读出/探针][] |
| 2026-12-17 | [C592](../../../experiments/2026-12-17_c592-cloze-stage-probe/README.md) | C592 固定词表 cloze 分级线性探针：源类别信息在输出头处断崖 | 状态：COMPLETED（westb4090/L0719… | [读出/探针][] |
| 2026-12-16 | [C583](../../../experiments/2026-12-16_c583-text-decoder-scope-ab/README.md) | C583 text_decoder-only scope：冻结 reader/encoder 后 C571… | 状态：COMPLETED / NEGATIVE / CLOSED | [Decoder 源消费][]、[Encoder/主干][]、[训练/优化][] |
| 2026-12-16 | [C571](../../../experiments/2026-12-16_c571-source-answer-ce-100/README.md) | C571 源条件答案 CE：全词表 own/donor 命中提高，但 2→3 回退、控制尾部与梯度代价未过门 | 状态：COMPLETED /… | [Decoder 源消费][]、[训练/优化][] |
| 2026-12-15 | [C533](../../../experiments/2026-12-15_c533-content-word-head-v3-power/README.md) | C533 内容词辅助头 900 步功效补足：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 796 < 800 的密度子门，差 4 行 /… | [Decoder 源消费][]、[损失目标][]、[读出/探针][]、[Gauge/故障][] |
| 2026-12-15 | [C531](../../../experiments/2026-12-15_c531-itm-b1-100/README.md) | C531：Z-only 图文匹配判别头（ITM）100 步单臂 | — | — |
| 2026-12-15 | [C528](../../../experiments/2026-12-15_c528-content-word-head-v2/README.md) | C528 内容词辅助头 300 步预算扩展：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 290 < 300 的密度子门） | [Decoder 源消费][]、[损失目标][]、[读出/探针][]、[训练/优化][] |
| 2026-12-15 | [C525](../../../experiments/2026-12-15_c525-content-word-head/README.md) | C525 内容词辅助头 100 步 A/B：G1/G2 只读探针裁决 | 状态：否决（预注册 negative 分支） | [Decoder 源消费][]、[损失目标][]、[读出/探针][] |
| 2026-12-15 | [C450](../../../experiments/2026-12-15_c450-region-text-prior-audit/README.md) | C450：C192 区域候选的纯文本充分性审计（待可用离线 LM） | 状态：仅预留与方法设计 | [数据/评测][]、[区域 Grounding][] |
| 2026-12-14 | [C399](../../../experiments/2026-12-14_c399-frozen-feat-t2i/README.md) | C399 冻结语义场的文本→图像特征生成（臂 A） | 状态：A/B 双臂 100 步完成：均无源使用 | [语义对齐][] |
| 2026-12-14 | [C348](../../../experiments/2026-12-14_c348-frozen-source-rehearsal/README.md) | C348 冻结源 32 样本重复 SFT：解码器能读冻结源（CE gap +0.77 nat）… | 状态：已跑（nma1a800，exit 0） | [Decoder 源消费][]、[归一化/尺度][] |
| 2026-12-14 | [C331](../../../experiments/2026-12-14_c331-ema-logit-bias/README.md) | C331 跨 step EMA 类均值 logit 偏置：100 步——去偏消除类吞并，但 C315 的… | — | [语义对齐][]、[记忆/矩][] |
| 2026-12-14 | [C319](../../../experiments/2026-12-14_c319-reference-logit-anchoring/README.md) | C319 参考类均值 logit 锚定：200 步阴性——训练期偏置没有阻止 class-mean 漂移 | — | [语义对齐][] |
| 2026-12-14 | [C317](../../../experiments/2026-12-14_c317-class-balanced-frozen-anchor/README.md) | C317 有界类平衡冻结锚：200 步阴性——漂移不是类先验，而是类均值 logit 偏置 | — | [语义对齐][] |
| 2026-12-13 | [C293](../../../experiments/2026-12-13_c293-text-head-nonlinear-recoverability/README.md) | C293 文本 token 身份的非线性 MLP 可恢复性 | 裁决：严格 nonlinear-rescue 门槛未通过 | [读出/探针][] |
| 2026-12-13 | [C269](../../../experiments/2026-12-13_c269-head-sft-crossmodal-transfer/README.md) | C269 head-only SFT 跨模态迁移：语言结果逐值复现，raw/centered/ridge… | 裁决：跨模态没有迁移 | [归一化/尺度][]、[读出/探针][]、[多模态接入][] |
| 2026-12-13 | [C267](../../../experiments/2026-12-13_c267-text-head-only-sft/README.md) | C267 head-only 文本 SFT：held-out CE 稳定下降，绝对内容恢复仍不完整 | 裁决：相对泛化门禁通过：fit64 CE −0.780，train-holdout/eval 均约… | [读出/探针][] |
| 2026-12-13 | [C266](../../../experiments/2026-12-13_c266-text-head-decoder-sft/README.md) | C266 文本 head+decoder SFT：穿冻结 core 后 held-out 恶化… | 裁决：主路径（head→冻结 core→decoder）未过任何泛化门禁：eval… | [Decoder 源消费][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C262](../../../experiments/2026-12-13_c262-asv-representation-information-gate/README.md) | C262 ASV-D 表示信息门：概念可读，小样本配对弱，完整 token 未稳定优于 pooled | 裁决：未达到“完整 token 相对 pooled 有可复现增量”的预注册标准 | [读出/探针][]、[Encoder/主干][]、[多模态接入][] |
| 2026-12-13 | [C261](../../../experiments/2026-12-13_c261-text-decoder-clean-z-fit/README.md) | C261 decoder-only clean-Z SFT：400 行有限拟合、不迁移；16 行重复记忆恶化… | 裁决：400 行主实验只让 fit64 all-valid CE 降 0.327 nats（未达… | [Decoder 源消费][]、[记忆/矩][] |
| 2026-12-13 | [C256](../../../experiments/2026-12-13_c256-asv-masked-view-minimal/README.md) | C256 ASV-D 最小 masked-view 验证器：可训练、无跨模态迁移 | 裁决：机制激活且未造成 NaN/OOM，但没有显示 raw/centered 跨模态、教师… | [多模态接入][] |
| 2026-12-12 | [C238](../../../experiments/2026-12-12_c238-asym-i2t-200/README.md) | C238 非对称 i2t 的 200 步延伸：head 信号未继续增长，content 指标不动，门禁失败 | 裁决：i2t-only 的头空间信号没有从 100 步的 4/103 继续增长（200 步为… | [损失目标][] |
| 2026-12-11 | [C196](../../../experiments/2026-12-11_c196-polar-head-train/README.md) | C196 polar 文本 head：冻结与逐步回拉（2026-12-11） | — | [Encoder/主干][] |
| 2026-12-11 | [C195](../../../experiments/2026-12-11_c195-text-head-compression/README.md) | C195 文本 head 宽度接口几何：只读探针与 100 步对照（2026-12-11） | — | [反塌缩/几何][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-10 | [C181](../../../experiments/2026-12-10_c181-decoder-use/README.md) | C181：reader 增量使用、源身份选择性与 decoder 文本 Z 对照 | — | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-10 | [C174](../../../experiments/2026-12-10_c174-text-answer-oracle/README.md) | C174：逐 token 干净答案序列 oracle | — | — |
| 2026-12-08 | [C73](../../../experiments/2026-12-08_c73-spectral-gradient/README.md) | C73 谱势/escape/higher 梯度审计：文本 head 梯度可达，方向并非一致对抗重建 | 结论：不能声称谱势梯度为零，也不能声称三项反塌缩损失一致对抗重建 | [反塌缩/几何][]、[损失目标][]、[数据/评测][]、[训练/优化][] |
| 2026-12-06 | [C14](../../../experiments/2026-12-06_c14-context-reconstruction/README.md) | C14 masked-context 重建：训练 CE/MSE 下降，但文本几乎不使用可见上下文… | 裁决：不转默认、不扫权重、不延长同一配方 | [反塌缩/几何][]、[损失目标][]、[读出/探针][] |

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
