# Encoder、主干与池化/序列结构

> **关注问题**：编码器与主干结构：frontend/SigLIP 塔、core/trunk（hybrid/transformer/mamba/SSM）、attention、pooling/mean-last-max、token/patch、层/宽度/位置、adapter/bypass、层供给与架构组件消融。
> **相关方向**：[反塌缩、表示几何与谱健康](anticollapse-geometry.md)、[读出、线性探针与检索/语义测量](readout-probe.md)、[损失目标、蒸馏与训练目标设计](loss-objective.md)、[训练、优化器、调度与恢复](training-optimizer.md)
> 返回 [方向索引](README.md) · [实验文档索引](../../../Experiments.md)
> 共 **167** 个实验（多标签：同一实验可同时出现在多个方向页；按日期倒序；完整协议/读数以各实验 `README.md` 与 `raw/` 为准）。

| 日期 | 实验 | 标题/简报 | 状态/裁决 | 其他方向 |
|---|---|---|---|---|
| 2026-12-19 | [C701](../../../experiments/2026-12-19_c701-c687-residual-msa-decompose/README.md) | C701 C687 残差内在几何差距分解只读诊断（per-token / 状态因子 / 谱） | 完成（只读）；flattened 复现 `.5693`；per-token `.254` 非局部化；JEPA 对角敏感度 `1.04–1.32×` DINO；极端方向 block_angle+agent_y / agent_x+block_x；2D 最差 agent_x\|block_x `.729`；差距为分布式各向异性；详见 README | [读出/探针](./readout-probe.md)、[反塌缩/几何](./anticollapse-geometry.md) |
| 2026-12-19 | [C688](../../../experiments/2026-12-18_c688-dense-patch-pooled-skip/README.md) | C688 S1 pooled dense-token skip-readout（raw dense，seeds 42/43，2-epoch） | 完成；主机制门 FAIL（total 859/794、854/822；obs zero −1.39%/+3.59%；pred 1/1；VQ health PASS）；零初始化 + 1 policy epoch 不足；不进入 400-epoch；详见 README | [读出/探针](./readout-probe.md)、[训练/优化](./training-optimizer.md) |
| 2026-12-18 | [C684](../../../experiments/2026-12-18_c684-sap-rta-only-stopgrad-300/README.md) | C684 SAP + RTA-only + stop-grad 300 步 | COMPLETED — `source_health_fail`（G0–G3 PASS、G4 FAIL；raw `.375/.477`、centered `.613/.664`；PR/d `.113/.101`） | [语义对齐](./alignment-coordinate.md)、[反塌缩/几何](./anticollapse-geometry.md)、[读出/探针](./readout-probe.md)、[Decoder 源消费](./decoder-source.md) |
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
| 2026-12-17 | `2026-12-17_c648-transformer-qk-norm-seed-variance` | — | — | [归一化/尺度][]、[训练/优化][] |
| 2026-12-17 | [C645](../../../experiments/2026-12-17_c645-transformer-qk-norm-lr-schedule/README.md) | C645 transformer × QK 归一化（三格） | — | [归一化/尺度][]、[训练/优化][] |
| 2026-12-17 | `2026-12-17_c644-transformer-qk-norm-lr-schedule` | — | — | [归一化/尺度][]、[训练/优化][] |
| 2026-12-17 | [C637](../../../experiments/2026-12-17_c637-core-norm-2x2-position/README.md) | C637 core × norm 2×2 与只读位置/顺序诊断 | 状态：四格完成 + 行为/位置探针完成 | [归一化/尺度][] |
| 2026-12-17 | `2026-12-17_c636-core-norm-2x2-position` | — | — | [归一化/尺度][] |
| 2026-12-17 | [C624](../../../experiments/2026-12-17_c624-core-norm-ab-wraw-m4/README.md) | C624 core/norm A/B——当前 W_raw+protect+M4 配方保留 hybrid +… | 状态：COMPLETED | [语义对齐][]、[Decoder 源消费][]、[归一化/尺度][] |
| 2026-12-17 | `2026-12-17_c623-core-norm-ab-wraw-m4` | — | — | [语义对齐][]、[Decoder 源消费][]、[归一化/尺度][] |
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
| 2026-12-16 | [C583](../../../experiments/2026-12-16_c583-text-decoder-scope-ab/README.md) | C583 text_decoder-only scope：冻结 reader/encoder 后 C571… | 状态：COMPLETED / NEGATIVE / CLOSED | [Decoder 源消费][]、[Decoder 输出][]、[训练/优化][] |
| 2026-12-16 | [C566](../../../experiments/2026-12-16_c566-pooled-frontend-skip-100/README.md) | C566 池化全宽 skip：把前端已有的对齐结构上保住（预注册，未实现） | 状态：已跑并否决（2026-12-16 16:2x） | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-16 | [C564](../../../experiments/2026-12-16_c564-pooler-distill-100/README.md) | C564 教师注意力池化蒸馏：用逐 token 稠密目标修"池化 −40%" | 状态：已实现、待跑（2026-12-16 14:0x） | [损失目标][] |
| 2026-12-16 | `2026-12-16_c564-pooled-unmasked-nce` | — | — | [损失目标][] |
| 2026-12-16 | `2026-12-16_c563-pooled-unmasked-nce` | — | — | [损失目标][] |
| 2026-12-16 | [C562](../../../experiments/2026-12-16_c562-unmasked-pooled-tap-100/README.md) | C562 未掩码池化 tap（§2.2.172）：机制前提无效，clean-vs-clean 重复臂 | 状态：已完成并核验（EXIT=0、100 步；2026-12-16 13:28 生成确定性汇总） | [数据/评测][] |
| 2026-12-16 | [C562](../../../experiments/2026-12-16_c562-direct-count-source/README.md) | C562 计数任务上的源 token 直连 decoder：固定权重反事实与顺序/主干审计 | 裁决：G0 ✓ | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-16 | [C561](../../../experiments/2026-12-16_c561-shared-head-nce-100/README.md) | C561 共享适配器 + 队列 InfoNCE：100 步未建立跨模态身份，G1/G2/G4 失败 | 裁决：不延长、不扫 τ/权重/步数 | [记忆/矩][]、[损失目标][]、[读出/探针][] |
| 2026-12-16 | [C560](../../../experiments/2026-12-16_c560-pooled-tap-consistency-100/README.md) | C560 pooled tap 一致性（100 步双臂）：先修仪器，再判机制 | 状态：已预注册、脚本就绪、待跑（2026-12-16 11:3x） | [数据/评测][] |
| 2026-12-16 | [C558](../../../experiments/2026-12-16_c558-text-pr-guard-200/README.md) | C558 文本侧池化 PR 守卫（200 步）：反塌缩单变量臂（standby） | 状态：已预注册、脚本就绪 | [反塌缩/几何][] |
| 2026-12-16 | [C555](../../../experiments/2026-12-16_c555-semantic-anchor-block/README.md) | C555 语义锚定块（§2.2.171）：把定帧做成结构，读出侧单变量 | 状态：已完成（离线读数，2026-12-16 10:4x） | [读出/探针][]、[Gauge/故障][] |
| 2026-12-16 | [C554](../../../experiments/2026-12-16_c554-reader-bypass/README.md) | C554 reader 尾部旁路 100 步 A/B：δ 大幅收窄但 G1 未过、β 近零（未被吸收为 0） | 状态：未过预注册 G1（negative 分支） | [Decoder 源消费][] |
| 2026-12-16 | `2026-12-16_c553-reader-bypass` | — | — | [Decoder 源消费][] |
| 2026-12-16 | [C553](../../../experiments/2026-12-16_c553-queue-nce-100/README.md) | C553 队列 InfoNCE + 共享适配器（§2.2.170）：单臂 × 100 步 | 状态：已预注册、脚本就绪、排在 C552 之后 | [记忆/矩][]、[损失目标][] |
| 2026-12-16 | [C552](../../../experiments/2026-12-16_c552-shared-adapter-100/README.md) | C552 共享学习式适配器（§2.2.169）：单臂 × 100 步 | 状态：已预注册、脚本就绪、与 C550/C551 一起排队 | — |
| 2026-12-16 | [C549](../../../experiments/2026-12-16_c549-closed-form-cap4096-200/README.md) | C549 闭式 adapter 的样本量臂（capacity 4096，200 步） | 状态：已预注册，仅在 C547 的 G0（含 G3 机制生效）通过后启动 | — |
| 2026-12-16 | [C547](../../../experiments/2026-12-16_c547-closed-form-adapter-100/README.md) | C547 闭式 adapter（§2.2.16-c42 / 9k 已有能力）：单变量 100 步 | — | — |
| 2026-12-16 | [C544](../../../experiments/2026-12-16_c544-np-pool-pressure-100/README.md) | C544 池化对齐压力 0.05 → 0.5（单变量，100 步） | 状态：已预注册、队列中（2026-12-16 04:20 起每 20 s… | [语义对齐][] |
| 2026-12-16 | [C543](../../../experiments/2026-12-16_c543-frontend-unfrozen-100/README.md) | C543：前端解冻 100 步（§6y.22 预注册门） | — | — |
| 2026-12-16 | [C541](../../../experiments/2026-12-16_c541-stream-frame-100/README.md) | C541 流式最小二乘 pooled 帧（§2.2.155）：100 步 A/B | 状态：已实现、CPU 冒烟通过、排队等主机 | [语义对齐][] |
| 2026-12-16 | [C540](../../../experiments/2026-12-16_c540-pooled-frame-100/README.md) | C540 学习式 pooled 帧（§2.2.154）：100 步 A/B | 状态：关闭（未开跑）——§2.2.155 P1 判定该终点不可达，预算转 C541（流式最小二乘帧） | [语义对齐][] |
| 2026-12-15 | [2026-12-15_mean-gradient-projection](../../../experiments/2026-12-15_mean-gradient-projection/README.md) | 损失项 / 梯度的均值方向投影：插桩与首轮 smoke | — | [损失目标][]、[训练/优化][] |
| 2026-12-15 | [2026-12-15_gauge-fixed-readout-audit](../../../experiments/2026-12-15_gauge-fixed-readout-audit/README.md) | 规范（gauge）修正后的臂重读：池化级词目标的 raw 增益是 gauge，不是内容 | 状态：完成 | [读出/探针][]、[Gauge/故障][]、[数据/评测][] |
| 2026-12-15 | [2026-12-15_frame-trunk-100](../../../experiments/2026-12-15_frame-trunk-100/README.md) | 帧在共享主干输入端：attention core + 标量 RMSNorm（DEV §2.2.119… | 状态：已完成（六臂，全部 EXIT=0）：B（attention-only +… | [语义对齐][]、[归一化/尺度][] |
| 2026-12-15 | [2026-12-15_e4-zb13-text-capacity](../../../experiments/2026-12-15_e4-zb13-text-capacity/README.md) | E4：文本侧容量（SSD §8.13 联合臂）——塔旁路 + 池化侧共享目标 | 状态：两臂均完成（zb_ctrl13 22:24、zb_ssd13 22:48… | — |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v5](../../../experiments/2026-12-15_dynamics-gauge-toy-v5/README.md) | 动力学定帧 v5：共享主干是故障传播路径（DEV §2.2.124） | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_dynamics-gauge-toy-v13](../../../experiments/2026-12-15_dynamics-gauge-toy-v13/README.md) | 动力学定帧 v13：共享 attention 主干的 route isolation 与补偿代价（DEV… | — | [Gauge/故障][] |
| 2026-12-15 | [2026-12-15_closed-form-distill-100](../../../experiments/2026-12-15_closed-form-distill-100/README.md) | CFD：闭式适配器蒸馏 200 步（DEV §2.2.119 (9k)） | 状态：200 步完成，EXIT=0 | [损失目标][] |
| 2026-12-15 | [2026-12-15_centered-cfd-100](../../../experiments/2026-12-15_centered-cfd-100/README.md) | P1b：中心化闭式适配器蒸馏（ccfd，200 步） | 状态：200 步完成、EXIT=0 | [归一化/尺度][]、[损失目标][] |
| 2026-12-15 | [C507](../../../experiments/2026-12-15_c507-synthetic-student-readout/README.md) | C507：p0h 学生在受控合成因子上的 pooled-Z 可读性门（只读） | 状态：COMPLETED_VALID_RUN = INCONCLUSIVE（2026-12-15… | [读出/探针][] |
| 2026-12-15 | `2026-12-15_c476-core-unfreeze-fresh-confirm` | — | — | — |
| 2026-12-15 | `2026-12-15_c475-core-unfreeze-fresh-confirm` | — | — | — |
| 2026-12-15 | [C448](../../../experiments/2026-12-15_c448-freeze-proj-head-only/README.md) | C448：冻结 projection 的 head-only 100 步判别——prehead… | 状态：有效 100 步已完成（PREFLIGHT_EXIT=0、ARM EXIT=0） | [读出/探针][] |
| 2026-12-15 | `2026-12-15_c441-dc-residual-shared-z` | — | — | — |
| 2026-12-15 | [C440](../../../experiments/2026-12-15_c440-rdet-pool2048-400/README.md) | C440：2048 行 ridge + pool-detach 400 步——编码器健康恢复，但直接 Z… | 状态：完成，EXIT=0 | [语义对齐][]、[读出/探针][] |
| 2026-12-15 | `2026-12-15_c439-rdet-pool2048-400` | — | — | — |
| 2026-12-15 | [C438](../../../experiments/2026-12-15_c438-ridge-pool2048-400/README.md) | C438：2048 行 ridge 读出 400 步——检索随数据量改善，但健康与绝对精度仍未达标 | 状态：完成 | [读出/探针][]、[数据/评测][] |
| 2026-12-15 | `2026-12-15_c437-ridge-pool2048-400` | — | — | [读出/探针][] |
| 2026-12-15 | [C432](../../../experiments/2026-12-15_c432-cone-a1-same-host-control/README.md) | C432：cone α=1/t15 的同主机 w=0 对照 | 状态：100 步对照与双口径探针完成 | [语义对齐][] |
| 2026-12-15 | [C431](../../../experiments/2026-12-15_c431-frontend-z-bypass/README.md) | C431：frontend→Z 零初始化残差 bypass——健康部分改善，直接 Z 对齐未恢复 | 状态：真实 0.3B 双臂 100 步完成，EXIT=0 | [语义对齐][] |
| 2026-12-15 | `2026-12-15_c430-frontend-z-bypass` | — | — | — |
| 2026-12-15 | [C427](../../../experiments/2026-12-15_c427-paired-teacher-target/README.md) | C427 共同配对教师目标：闭式检验不支持再换 pooled 回归目标 | 状态：完成，NO_GO | [语义对齐][] |
| 2026-12-15 | [C423](../../../experiments/2026-12-15_c423-source-token-structure/README.md) | C423 源 token 的均值、残差与顺序：p0h 两窗口只读消融 | 状态：完成 | [Decoder 源消费][]、[损失目标][] |
| 2026-12-15 | `2026-12-15_c422-source-token-structure` | — | — | [Decoder 源消费][] |
| 2026-12-15 | [C421](../../../experiments/2026-12-15_c421-source-frame-calibration/README.md) | C421 源 token 坐标校准：pooled 帧修正能否改变 decoder 源特异性 | 状态：正式远程 GPU CE 未完成 | [语义对齐][]、[Decoder 源消费][] |
| 2026-12-15 | [C419](../../../experiments/2026-12-15_c419-c404-core-unfreeze-nce100/README.md) | C419：C404 core-unfreeze 诊断预留（未训练、已被优先级修正取代） | 当前状态：DEFERRED_NOT_RUN | — |
| 2026-12-15 | [C418](../../../experiments/2026-12-15_c418-c404-core-unfreeze-nce100/README.md) | C418：C431 同配方下解冻共享 core 的 100 步判别 | 状态：有效 100 步已完成（EXIT=0） | — |
| 2026-12-15 | [C404](../../../experiments/2026-12-15_c404-discriminative-pool/README.md) | C404 池化目标的判别式改造 + 语义槽位读出 | 状态（2026-12-15 08:55 更新）： | [读出/探针][]、[多模态接入][] |
| 2026-12-15 | [C403](../../../experiments/2026-12-15_c403-centered-pooled-target/README.md) | C403 池化目标去中心：把共模从优化问题里拿掉 | 状态：100 步完成并释放主机 | [反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-14 | [2026-12-14_pooled-aux-cotrained-reader](../../../experiments/2026-12-14_pooled-aux-cotrained-reader/README.md) | 弱语义池化辅助 + 共同训练 reader：在“已过门禁”的几何骨架上加语义（预注册，待跑） | 状态：已预注册 | [Decoder 源消费][]、[反塌缩/几何][]、[损失目标][] |
| 2026-12-14 | [2026-12-14_m3-teacher-readout-ceiling](../../../experiments/2026-12-14_m3-teacher-readout-ceiling/README.md) | 教师读出上限：共用教师适配器为何不能定帧（只读诊断，无训练、无 GPU） | — | [读出/探针][]、[Gauge/故障][] |
| 2026-12-14 | [C401](../../../experiments/2026-12-14_c401-two-sided-geometry/README.md) | C401 双侧冻结教师几何：token + pooled 等距蒸馏 | 状态：有效 100 步完成（A8 no-mask pooled 修正）：G1/G3/G5 通过… | [反塌缩/几何][]、[损失目标][] |
| 2026-12-14 | [C389](../../../experiments/2026-12-14_c389-geometry-pool17-paired400/README.md) | C389 geometry-only vs pool17：保存 ckpt 的 400… | 状态：已预注册并完成启动前准备 | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-14 | [C387](../../../experiments/2026-12-14_c387-pooled-seed43-300/README.md) | C387 第二 seed 复现：pooled 文本锚 CE 的 300 步 AP 增益（seed43） | 状态：已完成（接口效应复现；R1/R2/R3/R5 通过，R4 仅部分通过）：pooled@300… | — |
| 2026-12-14 | [C386](../../../experiments/2026-12-14_c386-word-width-300/README.md) | C386 逐词角宽度 300 步剂量审计：w=0.10 收窄确认，w=0.03 不确定 | 状态：完成 | [数据/评测][] |
| 2026-12-14 | [C381](../../../experiments/2026-12-14_c381-pooled-dose-response/README.md) | C381 pooled 文本锚 CE 的步数剂量响应（预注册，已完成） | 状态：已完成（G1/G2/G5 过；G3 的 maxshare 子门失败，但集中类是语义正确的… | [训练/优化][] |
| 2026-12-14 | [C379](../../../experiments/2026-12-14_c379-shape-certificate/README.md) | C379 词宽度证书（预注册 + opt-in 实现）：用逐词 κ 上限约束对齐形状，未训练 | 状态：Lean 已过 + opt-in 实现 + CPU 冒烟通过 | [语义对齐][]、[Gauge/故障][] |
| 2026-12-14 | [C378](../../../experiments/2026-12-14_c378-set-mil/README.md) | C378 集合值文本锚 MIL：每图 token 去均值 vs 原始余弦 vs pooled CE | 状态：已完成（阴性，不采纳） | — |
| 2026-12-14 | [C378](../../../experiments/2026-12-14_c378-semantic-pooled-plus-structure/README.md) | C378 语义池化 + 去中心结构：让"语义"和"秩"各由一个目标承担（已预注册，随 C377 同窗口自动跑） | 状态：两次同 seed 正式执行完成 | — |
| 2026-12-14 | [C377](../../../experiments/2026-12-14_c377-token-set-class-ce/README.md) | C377 token-LSE 词类 CE：相对 pooled 无显著增量；语义目标相对 control… | 状态：100 步四臂完成 | [语义对齐][]、[读出/探针][] |
| 2026-12-14 | [C370](../../../experiments/2026-12-14_c370-hard-anchor-frontend/README.md) | C370 硬 token 锚 + 图像前端投影解冻：几何保住了，但图像侧几乎不动（已跑） | 状态：已跑（westb4090，exit 0） | [反塌缩/几何][] |
| 2026-12-14 | [C366](../../../experiments/2026-12-14_c366-concept-set-readout/README.md) | C366 概念集合读出：词宽度真实存在（颜色 κ 38 vs 物体 66），但逐词协方差不改善读出（CPU… | 结论先行：宽度是真的（颜色类 κ≈38，物体类 κ≈66，词级 bootstrap CI 排除… | [反塌缩/几何][]、[记忆/矩][]、[读出/探针][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364b-centered-source-captioning/README.md) | C364b 去 bag 的源视图训练臂：opt-in 已实现、默认关闭、未启动（D6 给出去 bag… | 状态：implemented_default_off | [Decoder 源消费][]、[归一化/尺度][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-pooled-band/README.md) | C364 池化谱带：PR 目标达成（.040→.078）… | 状态：已跑（westb4090，exit 0） | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-14 | [C364](../../../experiments/2026-12-14_c364-class-gram/README.md) | C364 类均值 Gram 记忆目标：把二阶语义结构变成可优化的目标（预注册，基座改为 300 步） | — | [语义对齐][]、[记忆/矩][]、[损失目标][] |
| 2026-12-14 | [C360](../../../experiments/2026-12-14_c360-soft-anchor-frontend/README.md) | C360 软 token 锚 + 图像前端投影解冻：25 步内秩塌缩，软锚不能保几何（已跑，阴性） | 状态：三条臂已跑（westb4090，exit 0） | [反塌缩/几何][] |
| 2026-12-14 | [C338](../../../experiments/2026-12-14_c338-periodic-proj-refit/README.md) | C338 周期重拟合 P：交替最小化能否把 encoder 漂移转成无偏 test 提升 | 裁决：“训练提升 held-out 词级对齐”目前是 suggestive，不是 proven | — |
| 2026-12-14 | [C330](../../../experiments/2026-12-14_c330-token-cloze-encoder/README.md) | C330 token-level per-position selector：绕开 reader 的… | 裁决：G1a（after own ≥ max(0.25,… | [Decoder 源消费][] |
| 2026-12-13 | [C307](../../../experiments/2026-12-13_c307-ssm-readout-sweep/README.md) | C307：SSM 读出 α / Dγ 初始化 / 读出 LR 六臂窄扫参 | 裁决：六臂均未通过 direct retrieval / source 配对迁移验收，不转默认… | [读出/探针][]、[训练/优化][] |
| 2026-12-13 | [C301](../../../experiments/2026-12-13_c301-pooled-whitening-direct-retrieval-v2/README.md) | C301 pooled Z 固定白化/去共模：无稳定直接检索收益 | 裁决：未显示稳定收益，不继续扫描 | [反塌缩/几何][]、[读出/探针][] |
| 2026-12-13 | [C288](../../../experiments/2026-12-13_c288-ssm-readout100/README.md) | C288：SSM C/D/RMS 读出头 100 步单变量 A/B | 裁决：未通过机制与迁移验收 | [读出/探针][] |
| 2026-12-13 | [C287](../../../experiments/2026-12-13_c287-synthetic-semantic-capacity/README.md) | C287 合成因子能力 sanity check：source 条件使用可增强，raw/共享 pooled… | 裁决：能力混合 / 不支持直接宣布对齐成功 | [Decoder 源消费][]、[反塌缩/几何][] |
| 2026-12-13 | [C282](../../../experiments/2026-12-13_c282-ssm-readout/README.md) | C282：逐层梯度诊断与 SSM C/D/RMS 读出头 | 结论：至少在该 checkpoint/样本/损失上，早期与深层均有非零梯度，不支持把“早期有特征… | [读出/探针][]、[训练/优化][] |
| 2026-12-13 | [C282](../../../experiments/2026-12-13_c282-c66-text-supply-seed/README.md) | C282：C66 文本 excitation 供给缺口的跨 step / 第二 seed 复核 | 裁决：在本报告限定的 q_escape、四序列窗口和 eval32 口径下，跨 step 与跨… | [损失目标][] |
| 2026-12-13 | [C276](../../../experiments/2026-12-13_c276-frontend-paired-contrast100/README.md) | C276 pre-core head / final pooled InfoNCE：训练共模上升，双窗口… | 裁决：未显示稳定跨模态收益，不转默认、不扫权重/温度/步数、不延长到 200/400 | [反塌缩/几何][]、[损失目标][]、[读出/探针][]、[训练/优化][] |
| 2026-12-13 | [C272](../../../experiments/2026-12-13_c272-valid-layer-information-decomposition/README.md) | C272 valid 逐层信息分解：C270 的 connector 结论依赖 mask/模态，core… | — | [损失目标][] |
| 2026-12-13 | [C270](../../../experiments/2026-12-13_c270-layer-paired-information-decomposition/README.md) | C270 逐层配对信息分解：主要可恢复损失在 frontend→head，core 对源/目标作用不对称 | 裁决：在当前线性可读、pooled、no-mask 协议下… | [损失目标][]、[读出/探针][] |
| 2026-12-13 | [C266](../../../experiments/2026-12-13_c266-text-head-decoder-sft/README.md) | C266 文本 head+decoder SFT：穿冻结 core 后 held-out 恶化… | 裁决：主路径（head→冻结 core→decoder）未过任何泛化门禁：eval… | [Decoder 源消费][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-13 | [C265](../../../experiments/2026-12-13_c265-raw-core-skip-geometry/README.md) | C265 core-skip 原始几何：只有重拟合 ridge 改善，raw/centered direct… | 裁决：γ=0→2 时，test512 raw direct 仅 1–2 个 top1… | [Decoder 源消费][]、[反塌缩/几何][]、[归一化/尺度][]、[读出/探针][] |
| 2026-12-13 | [C262](../../../experiments/2026-12-13_c262-asv-representation-information-gate/README.md) | C262 ASV-D 表示信息门：概念可读，小样本配对弱，完整 token 未稳定优于 pooled | 裁决：未达到“完整 token 相对 pooled 有可复现增量”的预注册标准 | [读出/探针][]、[多模态接入][]、[Decoder 输出][] |
| 2026-12-13 | [C259](../../../experiments/2026-12-13_c259-direct-student-pair-ridge/README.md) | C259 直接学生配对 ridge：早期层存在可泛化配对结构，head/core 后减弱 | — | [读出/探针][] |
| 2026-12-13 | [C249](../../../experiments/2026-12-13_c249-representation-ceiling/README.md) | C249 表示上限诊断：token 子空间与非线性 pooled 读出都显示“共享身份”缺失 | 裁决：两个独立诊断给出同一结论：当前内容表示几乎没有跨模态共享身份 | [语义对齐][]、[读出/探针][]、[多模态接入][] |
| 2026-12-13 | [C246](../../../experiments/2026-12-13_c246-cross-pred-residual/README.md) | C246 cross-pred pooled 残差：目标激活但没有改善 direct，400 配对下… | 裁决：残差项在 step 3 正常激活，但训练残差从 0.798（step50）反弹到… | [损失目标][] |
| 2026-12-13 | [C241](../../../experiments/2026-12-13_c241-teacher-key-gradient-dose/README.md) | C241 teacher-key 起点梯度剂量：raw core 梯度占绝对主导、跨样本方向不一致 | 裁决：在 p0h 起点、40 条真实样本构成的临时 FIFO、8 个测量样本上… | [语义对齐][]、[训练/优化][] |
| 2026-12-13 | [C240](../../../experiments/2026-12-13_c240-predictor-output-pair-geometry/README.md) | C240 predictor 输出配对几何：共模强、中心化低秩，不支持直接再加 pooled InfoNCE | 裁决：不支持直接在这些 pooled predictor 输出上再增加普通 InfoNCE | [反塌缩/几何][]、[归一化/尺度][]、[损失目标][] |
| 2026-12-12 | [C221](../../../experiments/2026-12-12_c221-image-mse-gradient-dose/README.md) | C221 图像 MSE 梯度剂量与路径尺度：不是单纯像素平均，也不是 core 单点截断 | 裁决：原始梯度不均衡存在，且沿 decoder backbone/reader/core 持续缩小 | [归一化/尺度][]、[训练/优化][] |
| 2026-12-12 | [C219](../../../experiments/2026-12-12_c219-core-gradient-drift-d1b/README.md) | C219 / D1：shared-core 梯度与历史参数漂移小规模定位 | — | [训练/优化][] |
| 2026-12-12 | `2026-12-12_c217-core-gradient-drift-d1` | — | — | [训练/优化][] |
| 2026-12-12 | [C213](../../../experiments/2026-12-12_c213-z-width-from-scratch-equal-budget/README.md) | C213 从零初始化、等预算的 Z 宽度对照（256 vs 512） | 状态：s100 与追加的 s300 均完成 | [训练/优化][] |
| 2026-12-12 | [C211](../../../experiments/2026-12-12_c211-core-semantic-gain/README.md) | C211 shared core 语义增益只读审计：静态 core、final LN 与线性读出都不是主因 | 裁决：H2（后置 LayerNorm 压缩）与 C1（线性读出失效）被否定 | [读出/探针][]、[数据/评测][] |
| 2026-12-12 | [C210](../../../experiments/2026-12-12_c210-z-width512-warmstart/README.md) | C210 Z 宽度 256→512：热启动单变量探针 | 状态：训练、固定探针、事件与报告归档已完成 | [读出/探针][] |
| 2026-12-12 | [C206](../../../experiments/2026-12-12_c206-head-core-identity-compression/README.md) | C206 内容 Z 的 head/core 压缩定位：学习的 head 残差不是主因 | 裁决：否定“学习的 text head 残差或 image head 病态是主要压缩源” | [读出/探针][] |
| 2026-12-12 | [C205](../../../experiments/2026-12-12_c205-pooled-crossattn-readout/README.md) | C205 pooled → 样本条件 cross-attention 只读读出实验 | 裁决：否定 | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-12 | [C203](../../../experiments/2026-12-12_c203-pooled-common-mode-geometry/README.md) | C203 pooled 共模几何：去均值 / 去 PC / 白化 / CSLS 的零训练对照 | 裁决：否定“通用去共模/白化足以恢复跨模态配对检索” | [语义对齐][]、[反塌缩/几何][] |
| 2026-12-11 | [2026-12-11_teacher-projection](../../../experiments/2026-12-11_teacher-projection/README.md) | 教师 pooler 投影方案基准（2026-12-11） | — | — |
| 2026-12-11 | [C196](../../../experiments/2026-12-11_c196-polar-head-train/README.md) | C196 polar 文本 head：冻结与逐步回拉（2026-12-11） | — | [Decoder 输出][] |
| 2026-12-11 | [C195](../../../experiments/2026-12-11_c195-text-head-compression/README.md) | C195 文本 head 宽度接口几何：只读探针与 100 步对照（2026-12-11） | — | [反塌缩/几何][]、[读出/探针][]、[Decoder 输出][] |
| 2026-12-11 | `2026-12-11-layer-supply-audit` | — | — | [数据/评测][] |
| 2026-12-11 | `2026-12-11-e21-crossview-layers` | — | — | — |
| 2026-12-10 | [C189](../../../experiments/2026-12-10_c189-text-layer-oracle/README.md) | C189：文本答案信息的逐层恢复 oracle | — | [读出/探针][] |
| 2026-12-10 | [C141](../../../experiments/2026-12-10_c141-reader-source-identity/README.md) | C141：reader pooled 消息的源身份与 query×source 交互——只读探针 | — | [Decoder 源消费][]、[读出/探针][] |
| 2026-12-10 | [C140](../../../experiments/2026-12-10_c140-spatial-permutation/README.md) | C140：正确图像的 patch 空间置换——CE/rank 只读反事实 | — | [反塌缩/几何][]、[数据/评测][] |
| 2026-12-09 | [C132](../../../experiments/2026-12-09_c132-pooled-confounds/README.md) | C132：pooled 序列均值的长度与低维共模混杂审计 | — | [反塌缩/几何][]、[数据/评测][] |
| 2026-12-09 | [C118](../../../experiments/2026-12-09_c118-core-route-audit-window/README.md) | C118：shared-core I2T/T2I 窗口梯度路由审计 | 裁决：未达到干预标准，不实施 alternate/project，保持路由 off | [多模态接入][]、[数据/评测][]、[训练/优化][] |
| 2026-12-09 | [C103](../../../experiments/2026-12-09_c103-pooled-mean-pr/README.md) | C103：等权序列均值 PR 谱势百步实验 | — | [反塌缩/几何][] |
| 2026-12-08 | [2026-12-08_p0-direction-conflict](../../../experiments/2026-12-08_p0-direction-conflict/README.md) | P0 跨模态方向梯度审计（LIF 复验 + mask 补充）：共享 core 无稳定方向冲突 | 裁决：两臂均为 AGD_NOT_PRIORITIZED | [数据/评测][]、[训练/优化][] |
| 2026-12-08 | [C94](../../../experiments/2026-12-08_c94-pooled-cross-moment/README.md) | C94：pooled 配对联合矩的置换零分布、长度残差与 half-split 泛化 | — | [反塌缩/几何][]、[记忆/矩][]、[数据/评测][] |
| 2026-12-08 | [C91](../../../experiments/2026-12-08_c91-spatial-source/README.md) | C91：图像 patch 空间置换——all 候选无一致 margin 效应，LIF own-context… | 结论：all-permuted 的8个 margin 配对 CI 全部跨0，未建立跨… | [Decoder 源消费][]、[损失目标][]、[数据/评测][] |
| 2026-12-08 | [C78](../../../experiments/2026-12-08_c78-frontend-anchor/README.md) | C78 frontend 归一化锚残差：早期骤降未被阻止，文本几何部分改善但配对未通过 | — | [反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-08 | [C74](../../../experiments/2026-12-08_c74-native-layer-readout/README.md) | C74 学生逐层→强 native 教师线性读出：可拟合但泛化弱，经 head/core 后配对排序衰减 | 裁决：不据此再做普通 pooled 教师方向蒸馏或扫 ridge | [读出/探针][] |
| 2026-12-08 | [C72](../../../experiments/2026-12-08_c72-direction-grad/README.md) | C72 B=1 双向跨模态梯度审计：共享 core 未见强抵消或 >10× 失衡 | 裁决：按探针预注册工程规则，结果为 AGD_NOT_PRIORITIZED | [数据/评测][]、[训练/优化][] |
| 2026-12-08 | [C67](../../../experiments/2026-12-08_c67-lr1-textfront/README.md) | C67 解冻文本 frontend + new 组 lr=1：几何有限改善，配对与稳定性未通过 | 裁决：不转默认、不扫 lr、不继续拆组延长 | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-08 | [C66](../../../experiments/2026-12-08_c66-q-spiking-adapter/README.md) | C66 CrossModalReader Q 支路 LIF/GELU 适配器：实现、Lean/CPU 门禁与… | 状态：默认 none | [Decoder 源消费][]、[多模态接入][] |
| 2026-12-08 | [C64](../../../experiments/2026-12-08_c64-token-frontend-distill/README.md) | C64 C63 + 逐 token native hidden 保持：早期能量骤降未被阻止… | 裁决：不转默认、不扫 token/NP 权重、不延长 | [反塌缩/几何][]、[损失目标][] |
| 2026-12-08 | [C63](../../../experiments/2026-12-08_c63-textfront-unfreeze/README.md) | C63 完整解冻文本 frontend：文本 query/表示重新集中，配对未恢复 | 裁决：不转默认、不扫学习率/解冻层/权重、不延长、不扩大 B | — |
| 2026-12-08 | [C54](../../../experiments/2026-12-08_c54-crossmodal-ridge/README.md) | C54 跨模态 pooled Z 线性 ridge：训练行可记忆，held-out 配对不泛化 | 裁决：不继续扫 λ，不据此提出新的跨模态对齐损失 | [语义对齐][]、[记忆/矩][]、[读出/探针][]、[多模态接入][] |
| 2026-12-08 | [C53](../../../experiments/2026-12-08_c53-native-connector/README.md) | C53 仅解冻 SigLIP 原生连接器：参数确实更新，但文本秩下降且配对未改善 | 裁决：不转默认、不扫连接器 lr/层/权重、不延长 | — |
| 2026-12-07 | [2026-12-07_text-information-path](../../../experiments/2026-12-07_text-information-path/README.md) | 文本信息通路分阶段诊断：冻结塔有响应，压缩发生在 projection 之后 | — | — |
| 2026-12-07 | [2026-12-07_separate-core-ablation](../../../experiments/2026-12-07_separate-core-ablation/README.md) | 独立模态 core：未恢复配对，step100 出现任务/谱瞬态 | — | [反塌缩/几何][] |
| 2026-12-07 | [2026-12-07_dual-siglip-frontend](../../../experiments/2026-12-07_dual-siglip-frontend/README.md) | 双侧冻结 SigLIP 前端：训练拟合改善，但配对与有效秩仍未恢复 | — | [反塌缩/几何][]、[训练/优化][] |
| 2026-12-07 | [C42](../../../experiments/2026-12-07_c42-native-pool/README.md) | C42 原生 pooler 逐对余弦保持：教师方向可拟合，但未恢复配对/检索 | 裁决：不转默认、不扫权重/eps、不延长、不扩大 B | [读出/探针][] |
| 2026-12-07 | [C41](../../../experiments/2026-12-07_c41-native-pooling/README.md) | C41 原生 SigLIP pooling 模式分离：强配对信号依赖双端原生 pooler | 裁决：只有视觉 vpool 与文本 tpool 同时使用时才出现稳定的候选配对信号 | — |
| 2026-12-07 | [C34](../../../experiments/2026-12-07_c34-native-ridge/README.md) | C34 JEPA pooled Z→原生 SigLIP 教师 ridge：高读出余弦，不恢复配对 | 裁决：不进入 pooled ridge/蒸馏扫参 | [损失目标][]、[读出/探针][] |
| 2026-12-07 | [C24](../../../experiments/2026-12-07_c24-token-set/README.md) | C24 token-set 检索：高秩 Z 上未发现 pooled 均值掩盖的稳定局部对应 | 裁决：不实现 Chamfer/top-k 训练损失，不扫 k/温度/中心方式，不扩大 B | [读出/探针][] |
| 2026-12-07 | [C20](../../../experiments/2026-12-07_c20-siglip-frozen/README.md) | C20 冻结 SigLIP 图像前端：图像高秩进一步提高，配对仍未建立 | 裁决：不转默认、不扫权、不延长 | — |
| 2026-12-07 | [C19](../../../experiments/2026-12-07_c19-pc-frozen-both/README.md) | C19 高秩双臂冻结 + 对称 pooled 对比：共同余弦升高，正确配对仍不突出 | 裁决：不转默认、不扫温度/权重、不延长、不扩大 B，停止该 pooled 对比路径 | [损失目标][] |
| 2026-12-07 | [C18](../../../experiments/2026-12-07_c18-frozen-frontend/README.md) | C18 冻结文本前端：文本秩显著恢复，但图像与样本配对未恢复 | 裁决：文本抗塌缩部分显著改善，保留该默认关闭开关供后续定位 | — |
| 2026-12-07 | [C16](../../../experiments/2026-12-07_c16-frontend-center/README.md) | C16 frontend norm 居中 anchor：低能量相对秩保留，但最终 Z 与配对失败 | 裁决：不转默认、不扫权、不追加图像臂 | [反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-06 | [2026-12-06_teacher-predictability](../../../experiments/2026-12-06_teacher-predictability/README.md) | Student pooled Z → SigLIP 教师：线性可预测性与配对排序探针 | — | [读出/探针][] |
| 2026-12-06 | [2026-12-06_siglip-text-frontend](../../../experiments/2026-12-06_siglip-text-frontend/README.md) | SigLIP 文本前端三臂对照：词表、预训练塔与小 batch 对齐 | 结论：没有建立样本级跨模态对齐收益，也没有看到文本反塌缩改善 | [语义对齐][] |
| 2026-12-06 | [2026-12-06_recon0-frontend-mechanism](../../../experiments/2026-12-06_recon0-frontend-mechanism/README.md) | Recon=0 前端机制消融：recon 不是集中的必要驱动 | — | [记忆/矩][]、[损失目标][] |
| 2026-12-06 | [2026-12-06_nocrossrec-frontend-mechanism](../../../experiments/2026-12-06_nocrossrec-frontend-mechanism/README.md) | Recon=0 + Cross=0：前端集中仍存在 | — | [记忆/矩][]、[损失目标][] |
| 2026-12-06 | [2026-12-06_llada-wte-init](../../../experiments/2026-12-06_llada-wte-init/README.md) | LLaDA wte 低秩初始化：同形状迁移实验 | — | — |
| 2026-12-06 | [2026-12-06_jepa-only-mechanism](../../../experiments/2026-12-06_jepa-only-mechanism/README.md) | JEPA-only、C7-only 与 Gram=0：能量—秩分叉及 SSM 扫描归因 | — | [反塌缩/几何][]、[记忆/矩][]、[损失目标][] |
| 2026-12-06 | [2026-12-06_frontend-reader-audit](../../../experiments/2026-12-06_frontend-reader-audit/README.md) | Reader 更新、数据配对与 SigLIP-2 前端审计 | 结论： | [Decoder 源消费][]、[数据/评测][] |
| 2026-12-06 | [2026-12-06_frontend-information-loss](../../../experiments/2026-12-06_frontend-information-loss/README.md) | 前端信息保留定位：attention→首个 SSM→head/core 的逐层谱证据 | — | [反塌缩/几何][]、[损失目标][] |
| 2026-12-06 | [C12](../../../experiments/2026-12-06_c12-token-center/README.md) | C12 SSM 预归一化共模插值：λ0.25 未通过联合验收，不继续扫 λ | 裁决：图像相对秩有部分改善，但绝对能量/死亡维度、文本 rank99 与检索未达标 | [反塌缩/几何][]、[归一化/尺度][] |
| 2026-12-06 | [C11](../../../experiments/2026-12-06_c11-mid-cos/README.md) | C11 中间 frontend block5 余弦锚：训练稳定，但最终秩与配对未改善 | — | [归一化/尺度][]、[训练/优化][] |
| 2026-12-05 | [2026-12-05_position-spectral](../../../experiments/2026-12-05_position-spectral/README.md) | 内容位置 pooled 谱实验：0.3B / B=1,g=4 / 100 步 | — | [反塌缩/几何][] |
| 2026-12-05 | [2026-12-05_mbar-position-q](../../../experiments/2026-12-05_mbar-position-q/README.md) | M̄ 序列 W/G 与内容位置 q 诊断：短程验证报告 | — | [记忆/矩][] |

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
