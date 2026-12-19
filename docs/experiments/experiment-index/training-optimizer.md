# 训练、优化器、调度与恢复

> **关注问题**：训练过程与工程：优化器（AdamW/8bit/fp32）、学习率/分组 lr/schedule、梯度累积/裁剪/梯度归因、seed 方差与跨批波动、检查点/保存恢复/续训、dtype/性能/显存/吞吐、训练稳定性与实验运维。
> **相关方向**：[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[Decoder 源消费、reader 与源条件通路](decoder-source.md)、[数据、评测与实验协议审计](data-eval-protocol.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **148** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-19 | [C688](../../../experiments/2026-12-18_c688-dense-patch-pooled-skip/README.md) | C688 S1 pooled dense-token skip-readout（raw dense，seeds 42/43，2-epoch/1 policy epoch） | 完成；主机制门 FAIL（obs zero −1.39%/+3.59%、pred 1/1；VQ health PASS）；零初始化最终 Linear + 1 policy epoch 学习不足；不进入 400-epoch；详见 README | [Encoder/主干](./encoder-trunk-pooling.md)、[读出/探针](./readout-probe.md) |
| 2026-12-18 | [C686](../../../experiments/2026-12-18_c686-dense-patch-prefit-vq/README.md) | C686 dense patch prefit-VQ + 2 policy epochs（paired seeds 42/43） | 完成；short-gate 机制门 PASS（两 seed train/test ≤650、obs zero +522.72%/+125.86%、VQ health 16/16、256/256 combos）；seed42 test−train +26.08% 过拟合边界；coverage 独立报告不宣称；详见 README | [Encoder/主干](./encoder-trunk-pooling.md)、[读出/探针](./readout-probe.md) |
| 2026-12-17 | [C649](../../../experiments/2026-12-17_c649-transformer-qk-norm-seed-variance/README.md) | C649 transformer × QK 归一化：两 seed 方差裁决（未复现 C645） | 裁决：不支持 QK 归一化提升 transformer（也不支持它会稳定地拖差，CI 都跨 0） | [反塌缩/几何][]、[归一化/尺度][]、[Encoder/主干][] |
| 2026-12-17 | `2026-12-17_c648-transformer-qk-norm-seed-variance` | — | — | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-17 | [C645](../../../experiments/2026-12-17_c645-transformer-qk-norm-lr-schedule/README.md) | C645 transformer × QK 归一化（三格） | — | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-17 | `2026-12-17_c644-transformer-qk-norm-lr-schedule` | — | — | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-17 | [C639](../../../experiments/2026-12-17_c639-c638-ema-natural-multiseed/README.md) | C639 EMA 共训 PR 守卫：自然 caption、seed42/43 配对验证 | 状态：COMPLETED | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-17 | `2026-12-17_c638-c638-ema-natural-multiseed` | — | — | [记忆/矩][] |
| 2026-12-17 | [C613](../../../experiments/2026-12-17_c613-natural-crosstn-lr/README.md) | C613 自然 caption：cross-attn 专属 lr×25（C612 欠训练检验） | 状态：COMPLETED | [Decoder 源消费][] |
| 2026-12-17 | [C605](../../../experiments/2026-12-17_c605-natural-head-lr/README.md) | C605 自然 caption：decoder 源残差 + 输出头参数组学习率倍率（C603 续） | 状态：COMPLETED | [Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-16 | [2026-12-16_g5-readout-transfer-v118](../../../experiments/2026-12-16_g5-readout-transfer-v118/README.md) | G5/v118：拟合读出的跨 ckpt 可移植性——失配几乎全在均值 | — | [读出/探针][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g5-drift-geometry-v119](../../../experiments/2026-12-16_g5-drift-geometry-v119/README.md) | G5/v119：跨 ckpt 漂移的几何——不是"只是平移" | — | [反塌缩/几何][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_g2-real-feature-probe-v90](../../../experiments/2026-12-16_g2-real-feature-probe-v90/README.md) | G2/v90：真实 checkpoint 图文特征上的帧估计——生产门直接拒绝（DEV §2.2.124.5） | — | [读出/探针][]、[多模态接入][] |
| 2026-12-16 | [2026-12-16_e6-precore-preflight](../../../experiments/2026-12-16_e6-precore-preflight/README.md) | E6 pre-core 只读预检：旋转等变性与线性补偿可达性 | — | [Encoder/主干][]、[数据/评测][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v49](../../../experiments/2026-12-16_dynamics-gauge-toy-v49/README.md) | G4/v49：同一备用反复尝试时的预算语义（DEV §2.2.124.2） | — | [Gauge/故障][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v48](../../../experiments/2026-12-16_dynamics-gauge-toy-v48/README.md) | G4/v48：切换门禁的生命周期预算（DEV §2.2.124.2） | — | [Gauge/故障][] |
| 2026-12-16 | [C583](../../../experiments/2026-12-16_c583-text-decoder-scope-ab/README.md) | C583 text_decoder-only scope：冻结 reader/encoder 后 C571… | 状态：COMPLETED / NEGATIVE / CLOSED | [Decoder 源消费][]、[Encoder/主干][]、[Decoder 输出][] |
| 2026-12-16 | [C581](../../../experiments/2026-12-16_c581-flow-stage-precheck-c579/README.md) | C581 S1/S2 轨迹预算 · 现有 Flow 阶段 200 步最短预检 | — | [动力学/Flow][] |
| 2026-12-16 | [C579](../../../experiments/2026-12-16_c579-trajectory-source-gate-v7/README.md) | C579 S1/S2 轨迹预算 · V7 来源门禁与条件一致性 | — | [Decoder 源消费][]、[动力学/Flow][] |
| 2026-12-16 | [C575](../../../experiments/2026-12-16_c575-trajectory-budget-geometry/README.md) | C575 轨迹预算与“黎曼优势”证伪：深度收敛，但 CE/几何选择无确认收益 | 裁决：在这个 Flow 训练来源未证实的 velocity 基线上，数值截断随步数下降… | [反塌缩/几何][]、[动力学/Flow][] |
| 2026-12-16 | `2026-12-16_c574-trajectory-budget-geometry` | — | — | [反塌缩/几何][]、[动力学/Flow][] |
| 2026-12-16 | [C571](../../../experiments/2026-12-16_c571-source-answer-ce-100/README.md) | C571 源条件答案 CE：全词表 own/donor 命中提高，但 2→3 回退、控制尾部与梯度代价未过门 | 状态：COMPLETED /… | [Decoder 源消费][]、[Decoder 输出][] |
| 2026-12-16 | [C559](../../../experiments/2026-12-16_c559-batch4-passes-100/README.md) | C559 四倍过样本（B=4 / g=4，100 步）：检验"passes 假说" | 状态：已预注册、脚本就绪、暂停排队（2026-12-16 11:2x：program-status… | — |
| 2026-12-15 | `2026-12-15_weste5090-drain` | — | — | [数据/评测][] |
| 2026-12-15 | [2026-12-15_mean-gradient-projection](../../../experiments/2026-12-15_mean-gradient-projection/README.md) | 损失项 / 梯度的均值方向投影：插桩与首轮 smoke | — | [损失目标][]、[Encoder/主干][] |
| 2026-12-15 | [2026-12-15_gauge-buffer-p0](../../../experiments/2026-12-15_gauge-buffer-p0/README.md) | P0：ckpt 级规范缓冲与帧修正读数（只读，零训练） | 状态：完成 | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v20](../../../experiments/2026-12-15_dynamics-gauge-toy-v20/README.md) | 动力学定帧 v20：树深、数据预算与噪声（DEV §2.2.141 / G2 扩展） | — | [Gauge/故障][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-module](../../../experiments/2026-12-15_dynamics-gauge-module/README.md) | G1：ActionConditionedTransition 参考实现与冒烟（DEV §2.2.123） | — | [Gauge/故障][] |
| 2026-12-15 | [C534](../../../experiments/2026-12-15_c534-snc-loss-smoke/README.md) | C534：SNC 损失实现与 CPU 冒烟（opt-in，默认关闭） | 状态：实现完成、冒烟通过、未训练 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-15 | [C528](../../../experiments/2026-12-15_c528-content-word-head-v2/README.md) | C528 内容词辅助头 300 步预算扩展：G1/G2 只读探针裁决 | 状态：预注册 underpowered（有效行 290 < 300 的密度子门） | [Decoder 源消费][]、[损失目标][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-15 | [C515](../../../experiments/2026-12-15_c515-synthetic-trainpy-preflight/README.md) | C515：生产 train.py 合成数据 2 步预检（CPU 不可行，待 GPU） | 状态：COMPLETED_PASS_GPU（2026-12-15 14:52，修正两处启动器缺陷后） | [数据/评测][] |
| 2026-12-15 | `2026-12-15_c514-synthetic-trainpy-preflight` | — | — | [数据/评测][] |
| 2026-12-15 | [C511](../../../experiments/2026-12-15_c511-synthetic-source-ce-preflight/README.md) | C511 / S27：合成 K 因子 query 前提核验与 Lean 下界（无训练） | — | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-15 | `2026-12-15_c510-synthetic-source-ce-preflight` | — | — | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-15 | [C509](../../../experiments/2026-12-15_c509-synthetic-minimal-ce-preflight/README.md) | C509：合成最小 JEPA/recon/I→T CE 的两步接线预检 | 状态：修正版两步预检 PREFLIGHT_PASS（p0h CPU） | [损失目标][]、[数据/评测][] |
| 2026-12-15 | `2026-12-15_c508-synthetic-minimal-ce-preflight` | — | — | [数据/评测][] |
| 2026-12-15 | [C488](../../../experiments/2026-12-15_c488-c464-ckpt-official-transfer/README.md) | C488：C464 同配方恢复 run——官方 eval512 几何弱迁移通过，reader/decoder… | — | [Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-15 | `2026-12-15_c487-c464-ckpt-official-transfer` | — | — | — |
| 2026-12-15 | [C464](../../../experiments/2026-12-15_c464-sched1200-holdout-confirm/README.md) | C464：sched1200 最强 direct-Z 的 holdout216 独立行确认 | 状态：有效 1200 步完成（EXIT=0） | — |
| 2026-12-15 | `2026-12-15_c463-sched1200-holdout-confirm` | — | — | — |
| 2026-12-15 | `2026-12-15_c460-proj-lr-equal-base` | — | — | — |
| 2026-12-15 | `2026-12-15_c459-proj-lr-equal-base` | — | — | — |
| 2026-12-15 | [C429](../../../experiments/2026-12-15_c429-text-layer-readout-audit/README.md) | C429 文本/图像分层 ridge 审计：初版缓存混用，p0h 结论已更正 | 状态：初版 raw/layer_ridge.json 的 p0h 解释作废 | [读出/探针][]、[数据/评测][] |
| 2026-12-14 | [2026-12-14_safe-exit-nma1a800](../../../experiments/2026-12-14_safe-exit-nma1a800/README.md) | A800（nma1a800）安全退出归档 — 2026-12-14 | — | [数据/评测][] |
| 2026-12-14 | [C389](../../../experiments/2026-12-14_c389-geometry-pool17-paired400/README.md) | C389 geometry-only vs pool17：保存 ckpt 的 400… | 状态：已预注册并完成启动前准备 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-14 | [C388](../../../experiments/2026-12-14_c388-bilateral-concept-anchor/README.md) | C388 双侧词锚假设：训练前发现 text_weight 是无效梯度开关，未开跑 | 状态：BLOCKED_BEFORE_TRAINING / 无 GPU 占用、无新… | [语义对齐][]、[读出/探针][] |
| 2026-12-14 | [C385](../../../experiments/2026-12-14_c385-discriminative-target-z-oracle/README.md) | C385 内容/稀有词目标能否提高 top-down 特异性：梯度共享下降，donor gap 仍近零 | 状态：完成 | [Decoder 源消费][] |
| 2026-12-14 | [C383](../../../experiments/2026-12-14_c383-source-z-optimization-probe/README.md) | C383 source-Z 优化 oracle：能降低 CE，但不形成稳定身份间隔（p0h，8 行） | — | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-14 | [C381](../../../experiments/2026-12-14_c381-pooled-dose-response/README.md) | C381 pooled 文本锚 CE 的步数剂量响应（预注册，已完成） | 状态：已完成（G1/G2/G5 过；G3 的 maxshare 子门失败，但集中类是语义正确的… | [Encoder/主干][] |
| 2026-12-14 | [C377](../../../experiments/2026-12-14_c377-geometry-plus-cotrained-reader/README.md) | C377 稠密几何骨架 + 任务项对 Z 阻断梯度（已完成，准确率门未过） | 状态：主臂与去蒸馏副臂均完成 | [Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-14 | [C374](../../../experiments/2026-12-14_c374-fixed-readout-features/README.md) | C374 固定正交读出特征蒸馏：给 Z 一条不可被吸收的稠密梯度（待跑） | 状态：已跑（westb4090，两臂 exit 0，租约 L0077 已释放） | [反塌缩/几何][]、[损失目标][]、[读出/探针][] |
| 2026-12-14 | [C373](../../../experiments/2026-12-14_c373-recon-projector-only/README.md) | C373 重建 + 全解码器冻结 + 只训投影：冻结解码器后梯度也消失（已跑，阴性） | 状态：已跑（westb4090，exit 0） | [损失目标][] |
| 2026-12-14 | [C372](../../../experiments/2026-12-14_c372-recon-image-side/README.md) | C372 稠密像素重建 + 硬锚：梯度变强但被 image_decoder 吸收（已跑） | 状态：已跑（nma1a800，exit 0） | [Decoder 源消费][]、[损失目标][] |
| 2026-12-14 | [C371](../../../experiments/2026-12-14_c371-projector-only-hard-anchor/README.md) | C371 只训图像投影 + 硬锚：读出任务几乎不给图像侧梯度（已跑） | 状态：已跑（westb4090，exit 0） | [读出/探针][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-westc-env-smoke/README.md) | C364 — westc4090 新实例环境验证 + 0.3b 短程冒烟 | — | [数据/评测][] |
| 2026-12-14 | [C361](../../../experiments/2026-12-14_c361-bridge-memory-staleness/README.md) | C361 桥的矩记忆对陈旧失明：post-hoc 443 行无标签校准 6.59×，ckpt 内在线累积 R… | 结论先行：不可用，但同一 ckpt 的模型本身够用 | [反塌缩/几何][]、[记忆/矩][]、[读出/探针][] |
| 2026-12-14 | [C359](../../../experiments/2026-12-14_c359-weight-matched/README.md) | C359（slug c359-weight-matched）权重份额复跑：把 shared_concept… | 裁决（按 §3 判据矩阵）："G1 过且 PR/d ≥0.75× 或 s1 ≤.20" ⇒… | — |
| 2026-12-14 | [C359](../../../experiments/2026-12-14_c359-frozen-35word-800/README.md) | C359 35 词 @800 步：词表放大的短板是步数，val .240/+17.2pp 过门（已跑） | 状态：已跑（westb4090，exit 0） | — |
| 2026-12-14 | `2026-12-14_c356-frozen-distill-multi-seed` | — | — | [损失目标][] |
| 2026-12-14 | [C355](../../../experiments/2026-12-14_c355-frozen-distill-400-seed7/README.md) | C355 步数/种子稳健性：400 步 seed42 过门，300 步 seed7 只到 +8.3pp（已跑） | 状态：两臂已跑（nma1a800，exit 0） | [损失目标][] |
| 2026-12-14 | [C344](../../../experiments/2026-12-14_c344-source-word-readout/README.md) | C344 源词读出加性 logits 路径：已实现、默认关闭、CPU 冒烟通过，预检待主机 | — | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-14 | `2026-12-14_a800-drain` | — | — | [数据/评测][] |
| 2026-12-13 | [2026-12-13_train-step-profile](../../../experiments/2026-12-13_train-step-profile/README.md) | p0h B=1 训练步性能剖面：diagnostics 约 +13.7%，CPU/launch bound | 裁决：B=1 fwd+bwd 中位 688 ms（无 diagnostics）/ 782… | — |
| 2026-12-13 | [C311](../../../experiments/2026-12-13_c311-westb4090-env-smoke/README.md) | C311 — westb4090 新实例环境验证 + BF16 + 0.3b 短程冒烟 | — | [数据/评测][] |
| 2026-12-13 | [C309](../../../experiments/2026-12-13_c309-scrg-gate0/README.md) | C309 SCRG Gate 0：秩覆盖通过，线性残差与梯度预算未通过 | — | [读出/探针][] |
| 2026-12-13 | [C307](../../../experiments/2026-12-13_c307-ssm-readout-sweep/README.md) | C307：SSM 读出 α / Dγ 初始化 / 读出 LR 六臂窄扫参 | 裁决：六臂均未通过 direct retrieval / source 配对迁移验收，不转默认… | [读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | `2026-12-13_c300-replay-priority-replication` | — | — | — |
| 2026-12-13 | [C298](../../../experiments/2026-12-13_c298-donor-margin-gradient-conflict/README.md) | C298 donor-margin 复核：live image-Z 纠正 C295 假象… | 裁决：C295 的 after source 结论因陈旧 image-Z 缓存失效 | [语义对齐][]、[Decoder 源消费][]、[损失目标][] |
| 2026-12-13 | [C295](../../../experiments/2026-12-13_c295-synthetic-minimal-donor-margin/README.md) | C295 合成单因子 donor margin：after 评价缓存失效，结论由 C298… | 状态：原 after source 结果作废 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-13 | [C292](../../../experiments/2026-12-13_c292-replay-priority-ab/README.md) | C292 优先级回放 A/B：无放回 priority 无显著优势，有放回 high-frequency… | 裁决：预注册的无放回 high 对 random 没有显著 val/alignment 优势 | — |
| 2026-12-13 | [C285](../../../experiments/2026-12-13_c285-failure-layer-token-reader-adam/README.md) | C285：失败层的三项只读定位——token 保持、reader 源消息、Adam 更新 | 结论：失败不是“final 文本 Z 完全没有 token 信息”，也不是“bank 梯度主导实际… | [Decoder 源消费][] |
| 2026-12-13 | [C283](../../../experiments/2026-12-13_c283-sadl-common-gradient-p0h/README.md) | C283：p0h 共同方向梯度与 head 投影核空间只读审计 | — | [数据/评测][] |
| 2026-12-13 | [C282](../../../experiments/2026-12-13_c282-ssm-readout/README.md) | C282：逐层梯度诊断与 SSM C/D/RMS 读出头 | 结论：至少在该 checkpoint/样本/损失上，早期与深层均有非零梯度，不支持把“早期有特征… | [读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C281](../../../experiments/2026-12-13_c281-learnability-prediction-counterfactual/README.md) | C281 可纠正性与预测级反事实：梯度残差预测局部优化响应，不预测语义/source 价值 | 裁决：C278 的去共模残差梯度稳定预测同一配对随后 3 次局部更新的损失下降（ρ=.64/.77… | [Decoder 源消费][] |
| 2026-12-13 | [C278](../../../experiments/2026-12-13_c278-pair-gradient-influence/README.md) | C278 配对梯度影响：去共模排序复现梯度大小，对齐排序受长度驱动 | 裁决：不支持“按去共模梯度大小记忆错题”的强版本 | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-13 | [C277](../../../experiments/2026-12-13_c277-valid-instance-subspace-gradient/README.md) | C277：valid 实例高秩方向的梯度、参数组尺度与裁剪归因 | 裁决：证据不足以上调任何损失、改默认 mask/结构或直接实施分组裁剪 | [归一化/尺度][] |
| 2026-12-13 | [C276](../../../experiments/2026-12-13_c276-frontend-paired-contrast100/README.md) | C276 pre-core head / final pooled InfoNCE：训练共模上升，双窗口… | 裁决：未显示稳定跨模态收益，不转默认、不扫权重/温度/步数、不延长到 200/400 | [反塌缩/几何][]、[损失目标][]、[读出/探针][]、[Encoder/主干][] |
| 2026-12-13 | [C271](../../../experiments/2026-12-13_c271-valid-embed-memory-bridge-budget/README.md) | C271 valid 小记忆 early-embed 桥预算：i2t 几乎无增益，不实现 FIFO ridge | 裁决：不满足在线桥预注册门禁 | [记忆/矩][]、[读出/探针][] |
| 2026-12-13 | [C264](../../../experiments/2026-12-13_c264-paired-memory-ridge-bridge/README.md) | C264 配对记忆 ridge bridge：final-only 因果预算门禁未通过，未接入训练 | 裁决：停止 final-only 训练接线 | [记忆/矩][]、[读出/探针][]、[多模态接入][] |
| 2026-12-13 | [C244](../../../experiments/2026-12-13_c244-frozen-readout/README.md) | C244 冻结教师键读出：起点 56/103，100 步后降到 20/103——400 配对预算过拟合 | 裁决：冻结读出把 key 对齐起点从 C243 的 c≈0.1 提到… | [读出/探针][] |
| 2026-12-13 | [C241](../../../experiments/2026-12-13_c241-teacher-key-gradient-dose/README.md) | C241 teacher-key 起点梯度剂量：raw core 梯度占绝对主导、跨样本方向不一致 | 裁决：在 p0h 起点、40 条真实样本构成的临时 FIFO、8 个测量样本上… | [语义对齐][]、[Encoder/主干][] |
| 2026-12-13 | [C200](../../../experiments/2026-12-13_c200-p0-head-curve/README.md) | C200 P0 冻结 bank 头的数据/步数曲线（100 → 200） | 结论（收窄）：P0 bank 读出在 1600 次配对采样处达到 holdout… | [记忆/矩][]、[数据/评测][] |
| 2026-12-12 | [C222](../../../experiments/2026-12-12_c222-image-adam-update-dose/README.md) | C222 固定矩 Adam 剂量：原始梯度差被二阶矩显著吸收，不支持直接放大图像损失 | 结论：不支持仅凭 C219/C221 的原始梯度 L2 小就放大图像 recon/cross | [反塌缩/几何][]、[记忆/矩][]、[损失目标][] |
| 2026-12-12 | [C221](../../../experiments/2026-12-12_c221-image-mse-gradient-dose/README.md) | C221 图像 MSE 梯度剂量与路径尺度：不是单纯像素平均，也不是 core 单点截断 | 裁决：原始梯度不均衡存在，且沿 decoder backbone/reader/core 持续缩小 | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-12 | [C219](../../../experiments/2026-12-12_c219-core-gradient-drift-d1b/README.md) | C219 / D1：shared-core 梯度与历史参数漂移小规模定位 | — | [Encoder/主干][] |
| 2026-12-12 | [C218](../../../experiments/2026-12-12_c218-scratch-no-z-lr-drop/README.md) | C218 从零保持 shared lr：未改善反塌缩，语义证据不一致 | 裁决：健康成功条件未达到 | [反塌缩/几何][] |
| 2026-12-12 | `2026-12-12_c217-core-gradient-drift-d1` | — | — | [Encoder/主干][] |
| 2026-12-12 | [C213](../../../experiments/2026-12-12_c213-z-width-from-scratch-equal-budget/README.md) | C213 从零初始化、等预算的 Z 宽度对照（256 vs 512） | 状态：s100 与追加的 s300 均完成 | [Encoder/主干][] |
| 2026-12-10 | [C188](../../../experiments/2026-12-10_c188-vision-reuse-perf/README.md) | C188：B=1 视觉位置插值缓存与干净 ViT 前向共享性能核查 | — | — |
| 2026-12-10 | [C183](../../../experiments/2026-12-10_c183-strict-g1/README.md) | C183：严格 B=1、grad_accum=1 的 100 步训练验证 | — | — |
| 2026-12-10 | [C180](../../../experiments/2026-12-10_c180-joint-window/README.md) | C180：全窗口联合最终谱目标的共享参数梯度 | — | [反塌缩/几何][] |
| 2026-12-10 | [C177](../../../experiments/2026-12-10_c177-param-window/README.md) | C177：前缀/最终窗口谱损失的编码器参数梯度 | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-10 | [C176](../../../experiments/2026-12-10_c176-prefix-window/README.md) | C176：B=1/g=4 的前缀窗口与最终窗口谱梯度差异 | — | [反塌缩/几何][] |
| 2026-12-10 | [C172](../../../experiments/2026-12-10_c172-skip-between/README.md) | C172：跳过非诊断 Cb 计算的性能审计（实施后撤回） | — | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-10 | [C162](../../../experiments/2026-12-10_c162-adam-update/README.md) | C162：PR/CE 的 Adam 预处理更新反事实 | — | [反塌缩/几何][] |
| 2026-12-10 | [C160](../../../experiments/2026-12-10_c160-gradient-conflict/README.md) | C160：PR 与文本/跨模态 CE 的同批梯度几何 | — | [反塌缩/几何][] |
| 2026-12-10 | [C158](../../../experiments/2026-12-10_c158-optimizer-dose-control/README.md) | C158：PR / CE / zero-decay 等步数优化器对照 | — | [反塌缩/几何][] |
| 2026-12-10 | [C153](../../../experiments/2026-12-10_c153-gradient-row-space/README.md) | C153：谱梯度的当前残差行空间可达性 | — | [反塌缩/几何][] |
| 2026-12-10 | [C147](../../../experiments/2026-12-10_c147-step-profile/README.md) | C147：GC=0 单 microbatch 前反向 profile 与诊断成本拆分 | — | — |
| 2026-12-09 | [C99](../../../experiments/2026-12-09_c99-logit-direction/README.md) | C99：CE 差梯度是否沿正确目标 logit 方向 | — | — |
| 2026-12-09 | [C98](../../../experiments/2026-12-09_c98-accumulated-gradient/README.md) | C98：B=1/g=4 累积后的源交换梯度 | — | — |
| 2026-12-09 | [C97](../../../experiments/2026-12-09_c97-source-gradient/README.md) | C97：own/other/zero 源交换的 CE 梯度敏感性 | — | [Decoder 源消费][] |
| 2026-12-09 | [C95](../../../experiments/2026-12-09_c95-direction-grad16/README.md) | C95：16 个 B=1 微批的 I2T/T2I 梯度方向与分量审计 | — | [数据/评测][] |
| 2026-12-09 | [C137](../../../experiments/2026-12-09_c137-grad-checkpoint-perf/README.md) | C137：0.3B/B=1/g=4 梯度检查点开销与 eigh 批量/后端基准 | — | — |
| 2026-12-09 | [C135](../../../experiments/2026-12-09_c135-sequence-within-v/README.md) | C135：序列内 W/V 谱口径与 within-PR 梯度预检 | — | [反塌缩/几何][]、[数据/评测][] |
| 2026-12-09 | [C133](../../../experiments/2026-12-09_c133-token-source/README.md) | C133：逐 token 跨模态源敏感性的位置分层与 fp32 精度审计 | — | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-09 | [C131](../../../experiments/2026-12-09_c131-scalar-log-batch/README.md) | C131：训练标量日志批量取回与单卡开销剖析 | — | — |
| 2026-12-09 | [C125](../../../experiments/2026-12-09_c125-zero-old-m/README.md) | C125：零旧动量反事实的构造性同向与停止裁决 | — | — |
| 2026-12-09 | [C123](../../../experiments/2026-12-09_c123-adam-component/README.md) | C123：reader 的 Adam 方向逐损失线性分解 | — | [Decoder 源消费][]、[损失目标][] |
| 2026-12-09 | [C122](../../../experiments/2026-12-09_c122-cross-step-adam/README.md) | C122：同谱系跨 step 的 Adam 方向持续性审计 | — | [反塌缩/几何][]、[数据/评测][] |
| 2026-12-09 | [C120](../../../experiments/2026-12-09_c120-image-recon-norm-source-audit-v2/README.md) | C120：图像重建归约、固定 RGB 标准化与源交换梯度审计 | 裁决：工程实现和有限梯度等价已验证 | [Decoder 源消费][]、[归一化/尺度][]、[损失目标][]、[数据/评测][] |
| 2026-12-09 | [C118](../../../experiments/2026-12-09_c118-core-route-audit-window/README.md) | C118：shared-core I2T/T2I 窗口梯度路由审计 | 裁决：未达到干预标准，不实施 alternate/project，保持路由 off | [Encoder/主干][]、[多模态接入][]、[数据/评测][] |
| 2026-12-09 | [C117](../../../experiments/2026-12-09_c117-decoder-grad-block/README.md) | C117：跨模态文本 CE 的 decoder 参数梯度阻断 | — | [Decoder 源消费][] |
| 2026-12-09 | `2026-12-09_c113-checkpoint-step-audit-c113` | — | — | [数据/评测][] |
| 2026-12-09 | [C113](../../../experiments/2026-12-09_c113-checkpoint-step-audit/README.md) | C113：同 run 不同 step checkpoint 审计与“负系数同向化”边界 | — | [数据/评测][] |
| 2026-12-09 | [C110](../../../experiments/2026-12-09_c110-train-loss-path-stability/README.md) | C110：train 窗口损失路径稳定性 | — | [损失目标][] |
| 2026-12-09 | [C108](../../../experiments/2026-12-09_c108-optimizer-update-windows/README.md) | C108：同 step 多窗口实际 Adam 更新复核 | — | — |
| 2026-12-09 | `2026-12-09_c107-optimizer-update-trajectory` | — | — | [动力学/Flow][] |
| 2026-12-09 | [C107](../../../experiments/2026-12-09_c107-moment-reset/README.md) | C107：Adam 历史动量冲突定位与一次性清零反事实 | — | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-09 | [C106](../../../experiments/2026-12-09_c106-optimizer-update/README.md) | C106：实际 Adam 更新与 8-bit/fp32 反事实预检 | — | — |
| 2026-12-08 | [2026-12-08_p0-direction-conflict](../../../experiments/2026-12-08_p0-direction-conflict/README.md) | P0 跨模态方向梯度审计（LIF 复验 + mask 补充）：共享 core 无稳定方向冲突 | 裁决：两臂均为 AGD_NOT_PRIORITIZED | [Encoder/主干][]、[数据/评测][] |
| 2026-12-08 | [C90](../../../experiments/2026-12-08_c90-cross-seed-stability/README.md) | C90：同 query 跨 seed 稳定性——绝对排名可相关，phrase 身份增益不稳定 | 结论：“哪些 query 的绝对排名较高”有跨 seed 相关性，但“真实 phrase 相对… | [读出/探针][]、[区域 Grounding][] |
| 2026-12-08 | [C87](../../../experiments/2026-12-08_c87-checkpoint-perf/README.md) | C87：0.3B / B=1/g=1 关闭梯度检查点的 20 步性能预检 | — | — |
| 2026-12-08 | [C73](../../../experiments/2026-12-08_c73-spectral-gradient/README.md) | C73 谱势/escape/higher 梯度审计：文本 head 梯度可达，方向并非一致对抗重建 | 结论：不能声称谱势梯度为零，也不能声称三项反塌缩损失一致对抗重建 | [反塌缩/几何][]、[损失目标][]、[Decoder 输出][]、[数据/评测][] |
| 2026-12-08 | [C72](../../../experiments/2026-12-08_c72-direction-grad/README.md) | C72 B=1 双向跨模态梯度审计：共享 core 未见强抵消或 >10× 失衡 | 裁决：按探针预注册工程规则，结果为 AGD_NOT_PRIORITIZED | [Encoder/主干][]、[数据/评测][] |
| 2026-12-08 | [C69](../../../experiments/2026-12-08_c69-decoder-fp32/README.md) | C69 文本 decoder bf16→fp32 精度审计：小候选排序对微小 CE 差高度敏感 | 裁决：后续不得把 32 候选 top1 的 1–2 个样本变化或平均排名的几名差异当作稳定机制效应 | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-08 | [C68](../../../experiments/2026-12-08_c68-reader-q-skip/README.md) | C68 Reader q 残差反事实：移除 q 捷径损害 CE，配对方向跨 checkpoint 不稳定 | 裁决：不实施 q=0、不训练 q 门控、不扫描 g | [Decoder 源消费][] |
| 2026-12-08 | [C67](../../../experiments/2026-12-08_c67-lr1-textfront/README.md) | C67 解冻文本 frontend + new 组 lr=1：几何有限改善，配对与稳定性未通过 | 裁决：不转默认、不扫 lr、不继续拆组延长 | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-08 | [C61](../../../experiments/2026-12-08_c61-cross-mask/README.md) | C61 高秩 checkpoint 的 phrase×box 双交叉与文本 span 遮挡：未发现稳定选择性 | 裁决：未复现稳定的 phrase 选择性，不进入“框内/文本 span mask 一致性”训练 | [区域 Grounding][] |
| 2026-12-08 | [C60](../../../experiments/2026-12-08_c60-region-repro-reader/README.md) | C60 C49 复现、region 第二窗口与 reader/query 梯度诊断 | 结论： | [Decoder 源消费][]、[区域 Grounding][] |
| 2026-12-08 | [C56](../../../experiments/2026-12-08_c56-native-last-teacher/README.md) | C56 no-mask 固定末位文本教师：训练方向可拟合，held-out 配对仍未恢复 | 裁决：不转默认、不扫权重/λ/读出位置、不延长、不扩大 B | — |
| 2026-12-08 | [C51](../../../experiments/2026-12-08_c51-dense-ce/README.md) | C51 高秩全 mask + dense cross-CE：训练稳定，但候选配对与一般源效用均未改善 | 裁决：不转默认、不扫权重/目标子集/层、不延长、不扩大 B | [损失目标][] |
| 2026-12-08 | [C48](../../../experiments/2026-12-08_c48-relation-readout-perf/README.md) | C48 教师关系分布读出预检与单卡性能诊断：关系 KL 未显示泛化收益，compile 路径失败 | 裁决：不实现历史教师队列关系 KL，不跑 100 步训练，不扫温度/队列长度 | [读出/探针][] |
| 2026-12-07 | [2026-12-07_pac-off-ablation](../../../experiments/2026-12-07_pac-off-ablation/README.md) | PAC 包关闭：损失权重与优化器调度同时改变，配对/秩仍未恢复 | — | [损失目标][] |
| 2026-12-07 | [2026-12-07_dual-siglip-frontend](../../../experiments/2026-12-07_dual-siglip-frontend/README.md) | 双侧冻结 SigLIP 前端：训练拟合改善，但配对与有效秩仍未恢复 | — | [反塌缩/几何][]、[Encoder/主干][] |
| 2026-12-07 | [C36](../../../experiments/2026-12-07_c36-resume300/README.md) | C36 C27 续训至 step300：一般源依赖继续增强，配对仍未恢复 | 裁决：不再延长、不扫参、不转默认 | — |
| 2026-12-07 | [C35](../../../experiments/2026-12-07_c35-gradient-reach/README.md) | C35 cross/recon/JEPA 梯度可达性：cross 非零且量级可比… | 结论：cross 梯度可达，全可训练参数范数与 recon/JEPA 同量级 | [损失目标][] |
| 2026-12-07 | [C32](../../../experiments/2026-12-07_c32-reader-isolation/README.md) | C32 reader-only 隔离训练：一般源效用增强，候选配对仍未恢复 | 裁决：不转默认、不延长、不扫 lr/权重 | [Decoder 源消费][] |
| 2026-12-06 | [2026-12-06_update-response](../../../experiments/2026-12-06_update-response/README.md) | 文本 JEPA 反转定位与新模态 lr 对照：更新响应、路径和梯度诊断 | — | [损失目标][]、[多模态接入][] |
| 2026-12-06 | [2026-12-06_trace-norm-spectrum](../../../experiments/2026-12-06_trace-norm-spectrum/README.md) | 迹归一化谱势：梯度尺度、谱形状与配对边界 | — | [反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-06 | [2026-12-06_optimizer-update](../../../experiments/2026-12-06_optimizer-update/README.md) | 实际 optimizer 更新诊断：梯度范数不等于更新量 | — | — |
| 2026-12-06 | [2026-12-06_lr-schedule](../../../experiments/2026-12-06_lr-schedule/README.md) | PAC shared 学习率消融：pac_z_lr_scale=1.0 | — | [损失目标][] |
| 2026-12-06 | [2026-12-06_gradient-balance](../../../experiments/2026-12-06_gradient-balance/README.md) | 损失梯度平衡与 recon 降权：100/200 步诊断 | — | [损失目标][] |
| 2026-12-06 | [2026-12-06_grad-attribution](../../../experiments/2026-12-06_grad-attribution/README.md) | 逐损失梯度归因：B=1/g=4 谱势尖峰的放大位置 | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g3-no-psivar/README.md) | G2/G3：PR 梯度检查与关闭 psi 方差项消融——仍未恢复序列内有效秩 | 结论：PR 梯度存在但较弱 | [反塌缩/几何][]、[损失目标][]、[动力学/Flow][] |
| 2026-12-06 | `2026-12-06_c8-g2-pr-gradient` | — | — | [反塌缩/几何][] |
| 2026-12-06 | [C8](../../../experiments/2026-12-06_c8-g1-gradient/README.md) | G1 逐损失梯度归因：C7-N 并非无梯度，主要反向目标是 psi 方差项 | — | [反塌缩/几何][]、[损失目标][]、[动力学/Flow][] |
| 2026-12-06 | [C11](../../../experiments/2026-12-06_c11-mid-cos/README.md) | C11 中间 frontend block5 余弦锚：训练稳定，但最终秩与配对未改善 | — | [归一化/尺度][]、[Encoder/主干][] |
| 2026-12-06 | [C10](../../../experiments/2026-12-06_c10-preflight/README.md) | C10 弱方向地板：精确秩 1 梯度边界与 E1 GPU 预检否决 | — | [数据/评测][] |
| 2026-12-05 | [2026-12-05_counterfactual-source](../../../experiments/2026-12-05_counterfactual-source/README.md) | Other-source 反事实 CE 排序：stop-grad 与完整差分对照 | — | [Decoder 源消费][]、[损失目标][] |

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
[区域 Grounding]: region-grounding.md
