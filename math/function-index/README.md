# 数学功能分类索引

> 本目录按**功能 / 机制**为 `math/` 的 § 章节建立检索入口：先按问题选择功能页，再用 § 链接进入原文核对公式、前提与边界。
> **对应关系**：每个功能页顶部同时标注它对应的 `lean-math` 功能目录（按功能/组件组织）与 `docs/experiments/experiment-index/` 研究方向和 `math.md` 的 § 路由；Lean 文件列由章节正文、`active.md#sec-1.0` 与 `lean-math/README.md` 的引用提取，只是定位入口，不代表全部证明或实现。
> **状态**：`现行` = `math/active.md`（当前执行路径/现行诊断）；`DEV` = `math/dev.md`（候选、未启用、待证/待实验）；`归档` = `math/archive.md`（已否定/禁止/被替代，不得作为实现依据）；`混合` 表示父节含跨分册子节。
> **使用**：按问题进入功能页；按原 § 编号精确定位用 [全量章节路由（分片入口）](../section-index.md)（正文在 `math/section-index/*.md`）；默认修改模型前先读 [现行数学契约](../current-contract.md)。
> **维护**：新增/迁移 § 章节后在对应功能页补一行摘要；跨功能章节在各相关页挂接（多标签）；Lean 目录或文件变化时同步更新功能页顶部与行内 Lean 列；索引只放定位摘要，不复制完整推导。
> 返回 [math.md](../../math.md) · [Lean 形式化说明](../../lean-math/README.md) · [实验方向索引](../../docs/experiments/experiment-index/README.md)

当前覆盖：§ 章节 797 条；已纳入功能页 689 条（其余为容器/纯程序性小节或跨页引用）；功能页 18 个。快照：2026-12-24。

| 功能方向（条目数） | 关注问题 / 检索关键词 | lean-math 对应 | 实验方向（experiment-index） |
|---|---|---|---|
| [**信息论、率失真与可辨识性**（32）](infotheory.md) | 信息论根基与信息边界 · 熵、互信息、DPI、率失真、有损性、信息瓶颈、CCA、ridge、GCCA、多视图 | [`InfoTheory/`](../../lean-math/LeanMath/InfoTheory) | [data-eval-protocol](../../docs/experiments/experiment-index/data-eval-protocol.md) · [alignment-coordinate](../../docs/experiments/experiment-index/alignment-coordinate.md) |
| [**二阶反塌缩与逃逸损失**（16）](anticollapse-second-order.md) | 二阶矩反塌缩与有限样本几何 · psi_var、escape、hinge、方差、协方差、有限样本、初始化退化、B″ | [`SecondOrder/`](../../lean-math/LeanMath/AntiCollapse/SecondOrder) | [anticollapse-geometry](../../docs/experiments/experiment-index/anticollapse-geometry.md) · [memory-moments](../../docs/experiments/experiment-index/memory-moments.md) |
| [**记忆系统、M̄ 与矩统计**（54）](memory-moments.md) | 持续记忆与统计矩 · M̄、M-bar、W/B、Chan、EMA、FIFO、窗口、记忆、Bank | [`SecondOrder/`](../../lean-math/LeanMath/AntiCollapse/SecondOrder) | [memory-moments](../../docs/experiments/experiment-index/memory-moments.md) · [anticollapse-geometry](../../docs/experiments/experiment-index/anticollapse-geometry.md) |
| [**谱势反塌缩与谱健康**（26）](anticollapse-spectral.md) | 谱势族与谱几何 · 谱势、PR、参与比、GSP、特征值、迹归一化、单边、PR hinge、谱带、尾部 | [`Spectral/`](../../lean-math/LeanMath/AntiCollapse/Spectral) | [anticollapse-geometry](../../docs/experiments/experiment-index/anticollapse-geometry.md) |
| [**核方法与全分布反塌缩**（23）](anticollapse-kernel.md) | 从二阶到全分布 · 核、kernel、MMD、核均值、核Gram、全分布、score_anchor | [`Kernel/`](../../lean-math/LeanMath/AntiCollapse/Kernel) | [anticollapse-geometry](../../docs/experiments/experiment-index/anticollapse-geometry.md) |
| [**读出塌缩、初始化退化与逃逸**（7）](anticollapse-readout.md) | 读出侧塌缩与修复 · 读出塌缩、attn_pool、mean-pool、共模、低秩、逃逸损失、有效秩 | [`ReadoutCollapse/`](../../lean-math/LeanMath/AntiCollapse/ReadoutCollapse) | [anticollapse-geometry](../../docs/experiments/experiment-index/anticollapse-geometry.md) · [readout-probe](../../docs/experiments/experiment-index/readout-probe.md) |
| [**时间维反塌缩与 slow-feature collapse**（10）](anticollapse-temporal.md) | 时间维条件信息塌缩 · slow-feature、时间退化、time repulsion、时间维 | [`Temporal/`](../../lean-math/LeanMath/AntiCollapse/Temporal) | [anticollapse-geometry](../../docs/experiments/experiment-index/anticollapse-geometry.md) · [dynamics-flow-action](../../docs/experiments/experiment-index/dynamics-flow-action.md) |
| [**编码器、前端、主干与池化**（32）](encoder-trunk-pooling.md) | 编码结构 · encoder、前端、frontend、trunk、主干、backbone | [`Encoder/`](../../lean-math/LeanMath/Encoder) | [encoder-trunk-pooling](../../docs/experiments/experiment-index/encoder-trunk-pooling.md) · [normalization-scaling](../../docs/experiments/experiment-index/normalization-scaling.md) · [multimodal-access-routing](../../docs/experiments/experiment-index/multimodal-access-routing.md) |
| [**多模态接入、路由、槽位与共享/私有**（17）](multimodal-access-routing.md) | 多模态扩展与接入 · 多模态、接入、路由、槽位、slot、共享/私有、shared/private | [`Encoder/`](../../lean-math/LeanMath/Encoder) · [`SharedZAlgebra.lean`](../../lean-math/LeanMath/Reasoning/SharedZAlgebra.lean) | [multimodal-access-routing](../../docs/experiments/experiment-index/multimodal-access-routing.md) · [gauge-fault-isolation](../../docs/experiments/experiment-index/gauge-fault-isolation.md) · [encoder-trunk-pooling](../../docs/experiments/experiment-index/encoder-trunk-pooling.md) |
| [**语义对齐、坐标帧与源接口**（95）](alignment-coordinate.md) | 跨模态对齐与坐标帧 · 对齐、alignment、坐标帧、frame、W_raw、CCA | [`InfoTheory/`](../../lean-math/LeanMath/InfoTheory) · [`Encoder/`](../../lean-math/LeanMath/Encoder) | [alignment-coordinate](../../docs/experiments/experiment-index/alignment-coordinate.md) · [gauge-fault-isolation](../../docs/experiments/experiment-index/gauge-fault-isolation.md) · [decoder-source](../../docs/experiments/experiment-index/decoder-source.md) |
| [**规范帧、故障隔离与可靠性门控**（39）](gauge-fault-isolation.md) | 动力学定帧与动态可靠性 · gauge、定帧、规范、故障隔离、静默损坏、缺失、退役、注册表、支持图 | [`Encoder/`](../../lean-math/LeanMath/Encoder) · [`InfoTheory/`](../../lean-math/LeanMath/InfoTheory) | [gauge-fault-isolation](../../docs/experiments/experiment-index/gauge-fault-isolation.md) · [multimodal-access-routing](../../docs/experiments/experiment-index/multimodal-access-routing.md) · [alignment-coordinate](../../docs/experiments/experiment-index/alignment-coordinate.md) |
| [**读出、探针、检索与文本输出头**（73）](readout-probe.md) | 表示如何读出与测量 · 读出、readout、探针、probe、线性、ridge、CKA、检索 | [`Readout/`](../../lean-math/LeanMath/Readout) · [`Encoder/`](../../lean-math/LeanMath/Encoder) · [`Decoder/`](../../lean-math/LeanMath/Decoder) | [readout-probe](../../docs/experiments/experiment-index/readout-probe.md) · [decoder-output-head](../../docs/experiments/experiment-index/decoder-output-head.md) |
| [**损失目标、跨模态 CE、对比与蒸馏**（43）](loss-objective.md) | 训练目标与损失形式 · 损失、loss、JEPA、cross-pred、cross_pred、CE | [`Encoder/`](../../lean-math/LeanMath/Encoder) · [`InfoTheory/`](../../lean-math/LeanMath/InfoTheory) | [loss-objective](../../docs/experiments/experiment-index/loss-objective.md) · [training-optimizer](../../docs/experiments/experiment-index/training-optimizer.md) |
| [**损失与跨模态诊断（§2.2.16 C 系列及证据）**（94）](loss-diagnostics.md) | 损失与跨模态诊断/证据 · C编号、C1–C193、诊断、CE差、source swap、own-donor | [`Encoder/`](../../lean-math/LeanMath/Encoder) · [`InfoTheory/`](../../lean-math/LeanMath/InfoTheory) · [`Decoder/`](../../lean-math/LeanMath/Decoder) | [loss-objective](../../docs/experiments/experiment-index/loss-objective.md) · [decoder-source](../../docs/experiments/experiment-index/decoder-source.md) · [data-eval-protocol](../../docs/experiments/experiment-index/data-eval-protocol.md) |
| [**Decoder、源消费、Flow Matching 与生成**（51）](decoder-flow.md) | 解码与生成 · decoder、解码、生成、generation、Flow | [`Decoder/`](../../lean-math/LeanMath/Decoder) · [`InfoTheory/`](../../lean-math/LeanMath/InfoTheory) | [decoder-source](../../docs/experiments/experiment-index/decoder-source.md) · [decoder-output-head](../../docs/experiments/experiment-index/decoder-output-head.md) · [dynamics-flow-action](../../docs/experiments/experiment-index/dynamics-flow-action.md) |
| [**推理、算子谱系、时间轴与反馈**（73）](reasoning-operator.md) | 阶段二推理与算子 · 推理、reasoning、算子、operator、PSCO、并行扫描 | [`Reasoning/`](../../lean-math/LeanMath/Reasoning) | [dynamics-flow-action](../../docs/experiments/experiment-index/dynamics-flow-action.md) · [training-optimizer](../../docs/experiments/experiment-index/training-optimizer.md) · [gauge-fault-isolation](../../docs/experiments/experiment-index/gauge-fault-isolation.md) |
| [**训练课程、优化器、数据与评测协议**（26）](training-protocol.md) | 训练过程与协议 · stream 课程（trunk）、curriculum opt-in、URGC、EMA schedule、P0 | [`Reasoning/`](../../lean-math/LeanMath/Reasoning) · [`Encoder/`](../../lean-math/LeanMath/Encoder) · [`InfoTheory/`](../../lean-math/LeanMath/InfoTheory) | [training-optimizer](../../docs/experiments/experiment-index/training-optimizer.md) · [data-eval-protocol](../../docs/experiments/experiment-index/data-eval-protocol.md) · [loss-objective](../../docs/experiments/experiment-index/loss-objective.md) |
| [**区域—短语 Grounding 与区域源选择性**（20）](region-grounding.md) | 区域/短语级对应 · 区域、region、phrase、grounding、box、crop、同图 | [`Decoder/`](../../lean-math/LeanMath/Decoder) · [`Encoder/`](../../lean-math/LeanMath/Encoder) | [region-grounding](../../docs/experiments/experiment-index/region-grounding.md) · [alignment-coordinate](../../docs/experiments/experiment-index/alignment-coordinate.md) · [readout-probe](../../docs/experiments/experiment-index/readout-probe.md) |

## 功能页与 lean-math 目录对照

| lean-math 目录 | 主要对应功能页 |
|---|---|
| [`LeanMath/InfoTheory/`](../../lean-math/LeanMath/InfoTheory) | 信息论理论基础见 [infotheory.md](infotheory.md)；frame/gauge/CCA/ridge/源/读出/DecoderSource 相关证明按主题分见 [alignment-coordinate.md](alignment-coordinate.md)、[gauge-fault-isolation.md](gauge-fault-isolation.md)、[readout-probe.md](readout-probe.md)、[decoder-flow.md](decoder-flow.md) |
| [`LeanMath/AntiCollapse/SecondOrder/`](../../lean-math/LeanMath/AntiCollapse/SecondOrder) | [anticollapse-second-order.md](anticollapse-second-order.md)、[memory-moments.md](memory-moments.md) |
| [`LeanMath/AntiCollapse/Spectral/`](../../lean-math/LeanMath/AntiCollapse/Spectral) | [anticollapse-spectral.md](anticollapse-spectral.md) |
| [`LeanMath/AntiCollapse/Kernel/`](../../lean-math/LeanMath/AntiCollapse/Kernel) | [anticollapse-kernel.md](anticollapse-kernel.md) |
| [`LeanMath/AntiCollapse/ReadoutCollapse/`](../../lean-math/LeanMath/AntiCollapse/ReadoutCollapse) | [anticollapse-readout.md](anticollapse-readout.md) |
| [`LeanMath/AntiCollapse/Temporal/`](../../lean-math/LeanMath/AntiCollapse/Temporal) | [anticollapse-temporal.md](anticollapse-temporal.md) |
| [`LeanMath/Encoder/`](../../lean-math/LeanMath/Encoder) | 编码/主干/池化 [encoder-trunk-pooling.md](encoder-trunk-pooling.md)；多模态/槽位 [multimodal-access-routing.md](multimodal-access-routing.md)；对齐/帧/头/坐标 [alignment-coordinate.md](alignment-coordinate.md)；损失/读出/区域/训练诊断按主题分见对应页 |
| [`LeanMath/Reasoning/`](../../lean-math/LeanMath/Reasoning) | [reasoning-operator.md](reasoning-operator.md)；课程/训练协议见 [training-protocol.md](training-protocol.md)；共享Z代数见 [multimodal-access-routing.md](multimodal-access-routing.md) |
| [`LeanMath/Decoder/`](../../lean-math/LeanMath/Decoder) | [decoder-flow.md](decoder-flow.md)；读出/语义区域分别见 [readout-probe.md](readout-probe.md)、[region-grounding.md](region-grounding.md) |
| [`LeanMath/Readout/`](../../lean-math/LeanMath/Readout) | [readout-probe.md](readout-probe.md) |

## 公共入口

| 内容 | 入口 |
|---|---|
| 符号表与源码映射（§0） | [active.md §0](../active.md#sec-0) |
| Lean 形式化对照（§1.0） | [active.md §1.0](../active.md#sec-1.0) · [lean-math/README.md](../../lean-math/README.md) |
| 总体架构与四阶段流水线（§1） | [dev.md §1](../dev.md#sec-1) |
| 现行数学契约（修改默认入口） | [current-contract.md](../current-contract.md) |
| 全量 § 编号路由（分片入口） | [section-index.md](../section-index.md) |
