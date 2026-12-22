# Encoder、主干与池化/序列结构

> **关注问题**：编码器与主干结构：frontend/SigLIP 塔、core/trunk（hybrid/transformer/mamba/SSM）、attention、pooling/mean-last-max、token/patch、层/宽度/位置、adapter/bypass、层供给与架构组件消融。
> **相关方向**：[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[读出、线性探针与检索/语义测量](readout-probe.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[训练、优化器、调度与恢复](training-optimizer.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **44** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-19 | [C701](../../../experiments/2026-12-19_c701-c687-residual-msa-decompose/README.md) | C701 C687 残差内在几何差距分解只读诊断（per-token / 状态因子 / 谱） | 完成（只读）；flattened 复现 `.5693`；per-token `.254` 非局部化；JEPA 对角敏感度 `1.04–1.32×` DINO；极端方向 block_angle+agent_y / agent_x+block_x；2D 最差 agent_x\|block_x `.729`；差距为分布式各向异性；详见 README | [读出/探针](./readout-probe.md)、[反塌缩/几何](./anticollapse-geometry.md) |
| 2026-12-19 | [C688](../../../experiments/2026-12-18_c688-dense-patch-pooled-skip/README.md) | C688 S1 pooled dense-token skip-readout（raw dense，seeds 42/43，2-epoch） | 完成；主机制门 FAIL（total 859/794、854/822；obs zero −1.39%/+3.59%；pred 1/1；VQ health PASS）；零初始化 + 1 policy epoch 不足；不进入 400-epoch；详见 README | [读出/探针](./readout-probe.md)、[训练/优化](./training-optimizer.md) |
| 2026-12-18 | [C687](../../../experiments/2026-12-18_c687-c685-residual-msa/README.md) | C687 C685 冻结 dense-patch 残差空间 MSA spectral-ratio 只读诊断 | 完成（只读）；`intrinsic_above_null`：residual vs DINOv2 residual `.5694` vs null `.2291`（diff `+.3403`）；共模近状态不变、残差空间才是几何载体；详见 README | [读出/探针](./readout-probe.md)、[反塌缩/几何](./anticollapse-geometry.md) |
| 2026-12-18 | [C686](../../../experiments/2026-12-18_c686-dense-patch-prefit-vq/README.md) | C686 dense patch prefit-VQ + 2 policy epochs（paired seeds 42/43） | 完成；short-gate 机制门 PASS（两 seed train/test ≤650、obs zero +522.72%/+125.86%、VQ health 16/16、256/256 combos）；coverage 独立报告不宣称；详见 README | [读出/探针](./readout-probe.md)、[训练/优化](./training-optimizer.md) |
| 2026-12-18 | [C685](../../../experiments/2026-12-18_c685-dense-patch-ckpt-diag/README.md) | C685 dense patch final-ckpt 只读诊断：VQ code usage / loss gap / obs 条件化（seed42 完成相变、seed43 中间、其余先验解） | 完成（只读）；关闭 §2.2.232 诊断项；瓶颈为 1 个有效 policy epoch/右删失；详见 README | [读出/探针](./readout-probe.md)、[训练/优化](./training-optimizer.md) |
| 2026-12-18 | [C682](../../../experiments/2026-12-18_c682-p5-dino-vs-z-probe/README.md) | C682 P5：官方 DINOv2 ViT-S/14 patch token 与冻结 JEPA dense Z 同协议线性空间/动作探针对照 | 完成；判定 `linear_parity`（均差 <0.05）；详见 README | [读出/探针](./readout-probe.md) |
| 2026-12-18 | [C681](../../../experiments/2026-12-18_c681-p4-official-dino-calibration/README.md) | C681 P4：官方 DINOv2 ViT-S/14 dense patch 2-epoch 短 gate 校准基线 | 完成；判定 `H2_short_gate_indistinguishable`；详见 README | [数据/评测](./data-eval-protocol.md)、[读出/探针](./readout-probe.md) |
| 2026-12-18 | [C680](../../../experiments/2026-12-18_c680-p3-residual-replication/README.md) | C680 P3：residual_only 短 gate 优势 seed43 配对复现（dense vs residual_only） | 完成；复现失败 1/3，按预注册不进入更长预算；详见 README | [训练/优化](./training-optimizer.md)、[数据/评测](./data-eval-protocol.md) |
| 2026-12-18 | [C679](../../../experiments/2026-12-18_c679-p2-dual-disassembly/README.md) | C679 P2：均值—残差双通道干预拆臂（2×2 factorial + token 顺序/读出位置）短 gate | 完成；预注册 falsifier 仅 residual_only 3/3 正信号，待 seed43 复现；详见 README | [训练/优化](./training-optimizer.md)、[数据/评测](./data-eval-protocol.md) |
| 2026-12-18 | [C677](../../../experiments/2026-12-18_c677-p1-mean-residual-dual/README.md) | C677 P1：均值—残差双通道 dense token 接入官方 Push-T VQ-BeT（单臂… | 完成（rc=0，elapsed 1685s） | [训练/优化][]、[数据/评测][] |
| 2026-12-18 | [C676](../../../experiments/2026-12-18_c676-sap-semantic-pool/README.md) | C676 SAP 语义注意力池化均值通道（冻结 SigLIP2 hidden 单查询无 value-proj… | 状态：COMPLETED | [语义对齐][]、[反塌缩/几何][]、[损失目标][]、[Decoder 源消费][] |
| 2026-12-18 | [C674](../../../experiments/2026-12-18_c674-p0-dense-spatial-probe/README.md) | C674 P0：逐层 dense 空间信息只读诊断（Push-T × 本架构 Z，5 taps，线性状态探针… | 完成（rc=0，elapsed 689s，只读不改模型） | [读出/探针][]、[反塌缩/几何][] |
| 2026-12-18 | [C672](../../../experiments/2026-12-18_c672-patch-policy-pusht-repro/README.md) | C672 Patch Policy 官方 Push-T 配方兼容性 gate：冻结 dense Z… | 裁决：`compatibility_smoke_pass_short_followup` | [训练/优化][]、[数据/评测][] |
| 2026-12-17 | [C649](../../../experiments/2026-12-17_c649-transformer-qk-norm-seed-variance/README.md) | C649 transformer × QK 归一化：两 seed 方差裁决（未复现 C645） | 裁决：不支持 QK 归一化提升 transformer（也不支持它会稳定地拖差，CI 都跨 0） | [反塌缩/几何][]、[归一化/尺度][]、[训练/优化][] |
| 2026-12-17 | [C645](../../../experiments/2026-12-17_c645-transformer-qk-norm-lr-schedule/README.md) | C645 transformer × QK 归一化（三格） | — | [归一化/尺度][]、[训练/优化][] |
| 2026-12-17 | [C637](../../../experiments/2026-12-17_c637-core-norm-2x2-position/README.md) | C637 core × norm 2×2 与只读位置/顺序诊断 | 状态：四格完成 + 行为/位置探针完成 | [归一化/尺度][] |
| 2026-12-17 | [C624](../../../experiments/2026-12-17_c624-core-norm-ab-wraw-m4/README.md) | C624 core/norm A/B——当前 W_raw+protect+M4 配方保留 hybrid +… | 状态：COMPLETED | [语义对齐][]、[Decoder 源消费][]、[归一化/尺度][] |
| 2026-12-17 | [C609](../../../experiments/2026-12-17_c609-cloze-mean-pr/README.md) | C609 全 encoder 共训 + 窗口总协方差 PR 守卫 + 图像序列均值 FIFO PR… | 状态：COMPLETED | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-17 | [C608](../../../experiments/2026-12-17_c608-cloze-window-total-pr/README.md) | C608 全 encoder 共训 + 跨样本 FIFO 窗口总协方差 PR 守卫（C607 续） | 状态：COMPLETED | [反塌缩/几何][]、[记忆/矩][] |
| 2026-12-17 | [C607](../../../experiments/2026-12-17_c607-cloze-fullencoder-prguard/README.md) | C607 全 encoder 共训 + token 最小参与比铰链保护（C606 续） | 状态：COMPLETED | [反塌缩/几何][] |
| 2026-12-17 | [C600](../../../experiments/2026-12-17_c600-cloze-unfreeze-shared/README.md) | C600 共享主干共训测试（C599 续）：只解冻 shared_online 的稳定性与反塌缩 | 状态：COMPLETED | [反塌缩/几何][] |
| 2026-12-16 | [2026-12-16_e6-precore-preflight](../../../experiments/2026-12-16_e6-precore-preflight/README.md) | E6 pre-core 只读预检：旋转等变性与线性补偿可达性 | — | [数据/评测][]、[训练/优化][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v87](../../../experiments/2026-12-16_dynamics-gauge-toy-v87/README.md) | G4/v87：适配器的两类参数化——自由线性 vs 正交 Procrustes（DEV §2.2.124.5） | — | [反塌缩/几何][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v86](../../../experiments/2026-12-16_dynamics-gauge-toy-v86/README.md) | G2/v86：适配器路由只认证正交帧；非正交关系靠残差门拒绝，白化后恢复（DEV §2.2.124.5） | — | [反塌缩/几何][]、[Gauge/故障][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v81](../../../experiments/2026-12-16_dynamics-gauge-toy-v81/README.md) | G4/v81：退役/接入更新共享主干时，旧模态丢的是“帧”还是“信息”？（DEV §2.2.124.5） | — | [Gauge/故障][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v67](../../../experiments/2026-12-16_dynamics-gauge-toy-v67/README.md) | G2/v67：定位能力由环结构决定——多故障交集必失效，最小命中集才能解码（DEV §2.2.141） | — | [Gauge/故障][] |
| 2026-12-16 | [2026-12-16_dynamics-gauge-toy-v46](../../../experiments/2026-12-16_dynamics-gauge-toy-v46/README.md) | §2.2.124：共享对角 SSM 的退役残差与精确隔离（v46） | 状态在所有模态之间共享 | [Gauge/故障][] |
| 2026-12-16 | [C584](../../../experiments/2026-12-16_c584-supervised-content-coordinate-100/README.md) | C584 监督内容坐标保护：前端均值→教师帧的线性帧 + head 行空间 + pooled_protect | 状态：脚本与离线标定已完成，等待主机运行 | [语义对齐][] |
| 2026-12-16 | [C566](../../../experiments/2026-12-16_c566-pooled-frontend-skip-100/README.md) | C566 池化全宽 skip：把前端已有的对齐结构上保住（预注册，未实现） | 状态：已跑并否决（2026-12-16 16:2x） | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-16 | [C564](../../../experiments/2026-12-16_c564-pooler-distill-100/README.md) | C564 教师注意力池化蒸馏：用逐 token 稠密目标修"池化 −40%" | 状态：已实现、待跑（2026-12-16 14:0x） | [损失目标][] |
| 2026-12-16 | [C562](../../../experiments/2026-12-16_c562-unmasked-pooled-tap-100/README.md) | C562 未掩码池化 tap（§2.2.172）：机制前提无效，clean-vs-clean 重复臂 | 状态：已完成并核验（EXIT=0、100 步；2026-12-16 13:28 生成确定性汇总） | [数据/评测][] |
| 2026-12-16 | [C562](../../../experiments/2026-12-16_c562-direct-count-source/README.md) | C562 计数任务上的源 token 直连 decoder：固定权重反事实与顺序/主干审计 | 裁决：G0 ✓ | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-16 | [C561](../../../experiments/2026-12-16_c561-shared-head-nce-100/README.md) | C561 共享适配器 + 队列 InfoNCE：100 步未建立跨模态身份，G1/G2/G4 失败 | 裁决：不延长、不扫 τ/权重/步数 | [记忆/矩][]、[损失目标][]、[读出/探针][] |
| 2026-12-16 | [C560](../../../experiments/2026-12-16_c560-pooled-tap-consistency-100/README.md) | C560 pooled tap 一致性（100 步双臂）：先修仪器，再判机制 | 状态：已预注册、脚本就绪、待跑（2026-12-16 11:3x） | [数据/评测][] |
| 2026-12-16 | [C558](../../../experiments/2026-12-16_c558-text-pr-guard-200/README.md) | C558 文本侧池化 PR 守卫（200 步）：反塌缩单变量臂（standby） | 状态：已预注册、脚本就绪 | [反塌缩/几何][] |
| 2026-12-16 | [C555](../../../experiments/2026-12-16_c555-semantic-anchor-block/README.md) | C555 语义锚定块（§2.2.171）：把定帧做成结构，读出侧单变量 | 状态：已完成（离线读数，2026-12-16 10:4x） | [读出/探针][]、[Gauge/故障][] |
| 2026-12-16 | [C553](../../../experiments/2026-12-16_c553-queue-nce-100/README.md) | C553 队列 InfoNCE + 共享适配器（§2.2.170）：单臂 × 100 步 | 状态：已预注册、脚本就绪、排在 C552 之后 | [记忆/矩][]、[损失目标][] |
| 2026-12-16 | [C552](../../../experiments/2026-12-16_c552-shared-adapter-100/README.md) | C552 共享学习式适配器（§2.2.169）：单臂 × 100 步 | 状态：已预注册、脚本就绪、与 C550/C551 一起排队 | — |
| 2026-12-16 | [C549](../../../experiments/2026-12-16_c549-closed-form-cap4096-200/README.md) | C549 闭式 adapter 的样本量臂（capacity 4096，200 步） | 状态：已预注册，仅在 C547 的 G0（含 G3 机制生效）通过后启动 | — |
| 2026-12-16 | [C547](../../../experiments/2026-12-16_c547-closed-form-adapter-100/README.md) | C547 闭式 adapter（§2.2.16-c42 / 9k 已有能力）：单变量 100 步 | — | — |
| 2026-12-16 | [C544](../../../experiments/2026-12-16_c544-np-pool-pressure-100/README.md) | C544 池化对齐压力 0.05 → 0.5（单变量，100 步） | 状态：已预注册、队列中（2026-12-16 04:20 起每 20 s… | [语义对齐][] |
| 2026-12-16 | [C543](../../../experiments/2026-12-16_c543-frontend-unfrozen-100/README.md) | C543：前端解冻 100 步（§6y.22 预注册门） | — | — |
| 2026-12-16 | [C541](../../../experiments/2026-12-16_c541-stream-frame-100/README.md) | C541 流式最小二乘 pooled 帧（§2.2.155）：100 步 A/B | 状态：已实现、CPU 冒烟通过、排队等主机 | [语义对齐][] |
| 2026-12-16 | [C540](../../../experiments/2026-12-16_c540-pooled-frame-100/README.md) | C540 学习式 pooled 帧（§2.2.154）：100 步 A/B | 状态：关闭（未开跑）——§2.2.155 P1 判定该终点不可达，预算转 C541（流式最小二乘帧） | [语义对齐][] |

[语义对齐]: alignment-coordinate.md
[Decoder 源消费]: decoder-source.md
[反塌缩/几何]: anticollapse-geometry.md
[归一化/尺度]: normalization-scaling.md
[记忆/矩]: memory-moments.md
[损失目标]: loss-objective.md
[读出/探针]: readout-probe.md
[多模态接入]: multimodal-access-routing.md
[Gauge/故障]: gauge-fault-isolation.md
[Decoder 输出]: decoder-output-head.md
[数据/评测]: data-eval-protocol.md
[训练/优化]: training-optimizer.md
