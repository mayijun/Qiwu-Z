# 规范帧、故障隔离与可靠性门控

> **关注问题**：动力学定帧与动态可靠性：gauge 自由度、数据支持图/接入与提升、故障隔离（缺失/静默损坏/退役）、一致性/可靠性证书、参考多数、门控/掩码决策、逐行帧识别、fail-closed 与退役重定帧。
> **lean-math 对应**：[`LeanMath/Encoder/`](../../lean-math/LeanMath/Encoder) · [`LeanMath/InfoTheory/`](../../lean-math/LeanMath/InfoTheory)
> **相关实验方向**：[Gauge、故障隔离与可靠性门控](../../docs/experiments/experiment-index/gauge-fault-isolation.md) · [多模态接入、路由、槽位与对应性](../../docs/experiments/experiment-index/multimodal-access-routing.md) · [语义对齐、坐标帧与跨模态对应](../../docs/experiments/experiment-index/alignment-coordinate.md)
> **相关功能页**：[语义对齐、坐标帧与源接口](alignment-coordinate.md) · [多模态接入、路由、槽位与共享/私有](multimodal-access-routing.md) · [信息论、率失真与可辨识性](infotheory.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **40** 条（现行 1 / DEV 2 / 归档 37 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.119](../archive.md#sec-2.2.119) | 模态帧的规范自由度：现有损失为何不能把两模态拉进同一坐标 | 归档 | [GaugeFreedom.lean](../../lean-math/LeanMath/Encoder/GaugeFreedom.lean) |
| [§2.2.228](../dev.md#sec-2.2.228) | 当前损失的对称性与不可辨识性：共模平移、逐模态正交/尺度、RTA 均值—中心化分解与 raw cos witness（只读理论边界） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.123](../archive.md#sec-2.2.123) | 动力学定帧：冻结共享动力学作为无配对参考 | 归档 | [DynamicsGauge.lean](../../lean-math/LeanMath/Encoder/DynamicsGauge.lean) |
| [§2.2.123.1](../archive.md#sec-2.2.123.1) | 一致性损失：零集、rollout、塌缩排除与掩码边界 | 归档 | [DynamicsLoss.lean](../../lean-math/LeanMath/Encoder/DynamicsLoss.lean) |
| [§2.2.252](../dev.md#sec-2.2.252) | 条件化初始调制与逐步递归：零条件恒等、gauge 等变、候选塌缩与条件梯度边界 | DEV·Lean 已过 | [ConditionedDynamics.lean](../../lean-math/LeanMath/Encoder/ConditionedDynamics.lean) |
| [§3.27](../active.md#sec-3.27) | 外部训练动力学参考（arXiv:2510.06954）对 gauge/目标方向边界的评估：对齐目标由数据条件可预测性 $\mu_{t\mid i}$ 定义，凝聚方向不是规范目标；不改默认/门禁 | 现行 | — |
| [§2.2.124](../archive.md#sec-2.2.124) | 故障隔离与动态输入输出：隔离可证、补偿有界 | 归档 | — |
| [§2.2.124.1](../archive.md#sec-fault-evidence-summary) | v1–v136 证据汇总与实现门禁 | 归档 | — |
| [§2.2.124.2](../archive.md#sec-2.2.124.2) | 参考注册表、多数阈值与 fail-closed | 归档 | [DegradedTakeover.lean](../../lean-math/LeanMath/InfoTheory/DegradedTakeover.lean) · [ReferenceMajority.lean](../../lean-math/LeanMath/InfoTheory/ReferenceMajority.lean) · [SelectionRisk.lean](../../lean-math/LeanMath/InfoTheory/SelectionRisk.lean) |
| [§2.2.124.3](../archive.md#sec-2.2.124.3) | 门控闭环：偏置稳态、每步判据与失帧塌缩 | 归档 | [ClosedLoopGate.lean](../../lean-math/LeanMath/Encoder/ClosedLoopGate.lean) |
| [§2.2.124.4](../archive.md#sec-2.2.124.4) | 组级掩码决策：κ 阈值、端点支配与整组×每层不变量 | 归档 | [MaskCost.lean](../../lean-math/LeanMath/InfoTheory/MaskCost.lean) |
| [§2.2.124.5](../archive.md#sec-2.2.124.5) | 退役/接入的重定帧：旧模态丢的是帧而不是信息 | 归档 | — |
| [§2.2.124.6](../archive.md#sec-2.2.124.6) | 行级残差门控在真实特征上：检出、代价与阈值标定 | 归档 | — |
| [§2.2.124.7](../archive.md#sec-2.2.124.7) | 帧故障的行级门控：检出、分诊与补救阶梯 | 归档 | — |
| [§2.2.124.8](../archive.md#sec-2.2.124.8) | 帧故障的分诊：一次全局仿射校正能否解释坏行 | 归档 | — |
| [§2.2.124.9](../archive.md#sec-2.2.124.9) | 分诊统计的工作特性：收缩/插值混淆、归位比与功效边界 | 归档 | — |
| [§2.2.124.10](../archive.md#sec-2.2.124.10) | 有帧库时的逐行帧识别与读出路由 | 归档 | — |
| [§2.2.124.11](../archive.md#sec-2.2.124.11) | 帧识别的二段验证：路由后是否归位 | 归档 | — |
| [§2.2.124.12](../archive.md#sec-2.2.124.12) | 二段阈值的无标签自校准：批次内 GMM-2 近似复现真值最优点 | 归档 | — |
| [§2.2.124.13](../archive.md#sec-2.2.124.13) | 三档门控：批级 flag 率识别全局帧故障，二段只用于混合批 | 归档 | — |
| [§2.2.124.14](../archive.md#sec-2.2.124.14) | θ_high 的漂移标定：半程漂移处触发，盲区本身无害 | 归档 | — |
| [§2.2.124.15](../archive.md#sec-2.2.124.15) | 双侧漂移的帧识别：四读出判「哪一侧陈旧」 | 归档 | — |
| [§2.2.124.16](../archive.md#sec-2.2.124.16) | 真实小漂移对上的门控：不误触发、代价有限，但 $f_1$ 不只由残差决定 | 归档 | — |
| [§2.2.124.17](../archive.md#sec-2.2.124.17) | 路由收益的方向对称性：i2t 与 t2i | 归档 | — |
| [§2.2.124.18](../archive.md#sec-2.2.124.18) | 帧库外的帧：argmin 静默误判，拒识只到一半 | 归档 | — |
| [§2.2.124.19](../archive.md#sec-2.2.124.19) | 声明帧正确但预处理协议不同：代价同级、闭集验证只识破一半 | 归档 | — |
| [§2.2.124.20](../archive.md#sec-2.2.124.20) | 协议落地：声明式身份的三元组与 fail-closed 路由 | 归档 | — |
| [§2.2.124.21](../archive.md#sec-2.2.124.21) | 生产侧声明：导出 meta 的 frame_id / preprocessing_id / taps（实现，v135；未改前向） | 归档 | — |
| [§2.2.124.22](../archive.md#sec-2.2.124.22) | `auto` 协议不再留空：能从模型读出就记录，读不出写 `unrecorded`（实现，v136） | 归档 | — |
| [§2.2.125](../archive.md#sec-2.2.125) | 源必要生成与交替定帧：实例身份的信息论判据 | 归档 | — |
| [§2.2.141](../archive.md#sec-multimodal-gauge) | 多模态规范：数据支持图、树/森林与学习拓扑 | 归档 | [FrameNonIdentifiability.lean](../../lean-math/LeanMath/InfoTheory/FrameNonIdentifiability.lean) · [GaugeCycle.lean](../../lean-math/LeanMath/InfoTheory/GaugeCycle.lean) |
| [§2.2.141.1](../archive.md#sec-2.2.141.1) | 尺度不匹配强制出的帧残差下界 | 归档 | [ScaleFrameFloor.lean](../../lean-math/LeanMath/InfoTheory/ScaleFrameFloor.lean) |
| [§2.2.141.2](../archive.md#sec-2.2.141.2) | 语义新模态的对应型接入证据 | 归档 | — |
| [§2.2.141.3](../archive.md#sec-2.2.141.3) | 从对应到帧：语义节点的提升路径 | 归档 | — |
| [§2.2.141.4](../archive.md#sec-2.2.141.4) | 生命周期组合契约：接入 → 提升 → 切换 → 退役 | 归档 | — |
| [§2.2.141.5](../archive.md#sec-2.2.141.5) | 读出作用域必须可执行：`private_until_frame` 不是标签 | 归档 | — |
| [§2.2.141.6](../archive.md#sec-2.2.141.6) | 提升证据：线性映射能读到对应，但不是共享帧 | 归档 | — |
| [§2.2.141.7](../archive.md#sec-2.2.141.7) | 证据重签：证书必须绑定节点版本 | 归档 | — |
| [§2.2.141.8](../archive.md#sec-2.2.141.8) | 批量计划的顺序预演：单个合法 ≠ 连在一起合法 | 归档 | — |
| [§2.2.141.9](../archive.md#sec-2.2.141.9) | 读出的跨 ckpt 可移植性：失配几乎全在均值 | 归档 | — |
