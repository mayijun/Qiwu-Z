# 推理、算子谱系、时间轴与反馈

> **关注问题**：阶段二推理与算子：共享性/硬对齐、描述推理/观测器、PSCO 并行扫描与选择性扫描、重建=预测/算子谱系、Looped Z-Reasoner、时间分层/隐式时间/ZHierarchy、离散算子、液态时间常数/时变 PSCO/闭环 Lipshitz、动作条件 Z-Core、O2LaF/IDM-FDM、反馈修正。
> **lean-math 对应**：[`LeanMath/Reasoning/`](../../lean-math/LeanMath/Reasoning)
> **相关实验方向**：[动力学、Flow/Score、动作与轨迹](../../docs/experiments/experiment-index/dynamics-flow-action.md) · [训练、优化器、调度与恢复](../../docs/experiments/experiment-index/training-optimizer.md) · [Gauge、故障隔离与可靠性门控](../../docs/experiments/experiment-index/gauge-fault-isolation.md)
> **相关功能页**：[编码器、前端、主干与池化](encoder-trunk-pooling.md) · [训练课程、优化器、数据与评测协议](training-protocol.md) · [Decoder、源消费、Flow Matching 与生成](decoder-flow.md) · [时间维反塌缩与 slow-feature collapse](anticollapse-temporal.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **77** 条（现行 4 / DEV 68 / 归档 2 / 混合 3）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.138](../dev.md#sec-2.2.138) | Δz 逆动力学接口：共同平移消去、常数输出点仍可有端点梯度、状态依赖动作矩阵零空间使 Δ 单独不可辨识；B=1 需样本内合法帧对，禁止跨 episode/microbatch 拼接… | DEV | [LatentDeltaInterface.lean](../../lean-math/LeanMath/Encoder/LatentDeltaInterface.lean) |
| [§2.2.177](../dev.md#sec-2.2.177) | O2LaF 式转移 IDM–FDM：连续 q、前向曝光控制、C-use/C-gain/A-read 分离 | DEV | [TransitionExposure.lean](../../lean-math/LeanMath/Encoder/TransitionExposure.lean) |
| [§2.2.237](../dev.md#sec-2.2.237) | 区域不动点框架：文本区域投影/能量与固定点集、严格收缩单点负结果、中性方向示例、投影收缩与条件 PSCO、条件 Flow 端点区域；Lean `RegionConditionedTransport` | DEV | [RegionConditionedTransport.lean](../../lean-math/LeanMath/Reasoning/RegionConditionedTransport.lean) |
| [§4.1.14](../dev.md#sec-4.1.14) | 无噪 Z 状态路径输运（SPT）与 PSCO 校准：路径/掩码/区域终点边界、loop 深度 K 与步长 Δ、SSM 扫描边界；Lean T1–T41；opt-in 已接入默认关，C974 100+200 步 stop_record_200 | DEV | [ZStatePathTransport.lean](../../lean-math/LeanMath/Reasoning/ZStatePathTransport.lean) · [ZStatePathTransportAdvanced.lean](../../lean-math/LeanMath/Reasoning/ZStatePathTransportAdvanced.lean) |
| [§4.1.15](../dev.md#sec-4.1.15) | 源条件 AdaLN：decoder 每 block pre-LN 有界仿射调制 + 源 masked mean 摘要；零初始化恒等、有界、K 层复合界；opt-in 默认关，C977 100 步 screen stop_record | DEV | [SourceAdaLN.lean](../../lean-math/LeanMath/Reasoning/SourceAdaLN.lean) |
| [§4.1.16](../dev.md#sec-4.1.16) | 多层逐块 token-level 源条件重读（MLSR）：decoder 每 block 独立零初始化源 cross-attn 残差、固定内 gate ρ、外层门 `0.5·tanh` 有界、原 final SCA 保留；Lean T1–T4/S1–S2；主树 opt-in/CPU 测试通过、2026-12-25 默认开，C984 未运行 | DEV | [SourceReRead.lean](../../lean-math/LeanMath/Reasoning/SourceReRead.lean) |
| [§4.1.17](../dev.md#sec-4.1.17) | SPT 自动 z0 凸组合门控（Auto-z0 Blend）：逐样本 α=σ(MLP(pooled)) 凸组合 query/reader，初值 α=0.5、无 batch 统计；Lean T1–T8；C985 100 步 screen stop_record，opt-in 默认关 | DEV | [SptAutoZ0.lean](../../lean-math/LeanMath/Reasoning/SptAutoZ0.lean) |
| [§2.2.310](../dev.md#sec-2.2.310) | PGSA-NRS IV：分辨率改为内生有效度量 $\mathbf G_\theta=\Lambda_\theta^{-1}$（谱界/迹归一/学习目标）；静态候选仅诊断；G-正交/门控/decoder 拉回 + Lean D1–D10；学习头未实现、不改默认 | DEV | [PredictabilityGatedSpotAlignmentMetric.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGatedSpotAlignmentMetric.lean) |
| [§2.2.311](../dev.md#sec-2.2.311) | PGSA-NRS→SPT 接口：角色涌现、`OnlineStats`、连续软调制、五项损失竞争、可注入 $\mathbf G_\theta$ 精度算子、相对噪声；$\mathbf G_\theta=I$ 退化/fail-closed；旧 GateBundle/三路 router 仅 opt-in 消融、不预分角色、不要求 MoE；目标接口/损失定义与 Lean S1–S8 已补、代码已 opt-in 实现（旧三路仅消融） | DEV | [PgsaNrsSptInterface.lean](../../lean-math/LeanMath/Reasoning/PgsaNrsSptInterface.lean) |
| [§2.2.238](../dev.md#sec-2.2.238) | Z 轨迹方向、输入角色与闭环修正：任务角色四轴、前向 rollout/中间反馈、条件满足零位移与方向不可辨识；Lean `TrajectoryDirection` | DEV | [TrajectoryDirection.lean](../../lean-math/LeanMath/Reasoning/TrajectoryDirection.lean) |
| [§2.2.252](../dev.md#sec-2.2.252) | 条件化初始调制与逐步递归：全局条件调制初始 Z、逐步条件递归、零条件恒等、gauge 等变与候选塌缩边界 | DEV | [ConditionedDynamics.lean](../../lean-math/LeanMath/Encoder/ConditionedDynamics.lean) |
| [§2.2.253](../dev.md#sec-2.2.253) | 条件 Flow 线性插值泄漏：目标速度由 `(z_t,t,z1)` 确定、条件冗余；C763 只读诊断 C744/C740 条件对比轨迹与 heldout OOD 边界 | DEV | [RegionConditionedTransport.lean](../../lean-math/LeanMath/Reasoning/RegionConditionedTransport.lean) |
| [§2.2.239](../dev.md#sec-2.2.239) | 相对条件：相对位移区域 \(R(c;Z_1)=Z_1+D(c)\)、幅度下限与零位移特例、相对投影/平移等变、相对 Flow 端点、方向互斥判据与对称/绝对/状态依赖边界；Lean `RelativeRegion` | DEV | [RelativeRegion.lean](../../lean-math/LeanMath/Reasoning/RelativeRegion.lean) |
| [§2.2.240](../dev.md#sec-2.2.240) | 条件 Z 漂移场：反对称平衡、stop-grad 损失恒等、有限样本同多重集零场/两点塌缩反例、满秩核与场矩阵可辨识充分条件、队列 staleness、与 PSCO/Flow 的算子谱系关系；Lean `DriftingField` | DEV | [DriftingField.lean](../../lean-math/LeanMath/Reasoning/DriftingField.lean) |
| [§2.2.241](../dev.md#sec-2.2.241) | 连续条件参数 Z 变换：平滑光度变换、条件 PSCO/Flow transport、seen 插值 vs heldout 外推不可辨识边界、条件交换使用≠正确、可见+masked λ 与 B=1 小批量边界；Lean `ContinuousConditionTransport`；C741 预注册未运行 | DEV | [ContinuousConditionTransport.lean](../../lean-math/LeanMath/Reasoning/ContinuousConditionTransport.lean) |
| [§2.2.242](../dev.md#sec-2.2.242) | 训练期原型辅助目标在 B=1 下的塌缩与可估计性：均匀/one-hot 塌缩驻点、EMA 中心不足、批内中心化/边际退化、结构防塌缩必要条件；Lean `PrototypeObjective`；C742 预注册未运行 | DEV | [PrototypeObjective.lean](../../lean-math/LeanMath/Encoder/PrototypeObjective.lean) |
| [§3.5](../dev.md#sec-3.5) | 描述与推理：隐含模式 $h$（plan P5） | DEV | — |
| [§3.6](../dev.md#sec-3.6) | 预测-校正闭环观测器（plan P8） | DEV | [StreamingFeedback.lean](../../lean-math/LeanMath/Reasoning/StreamingFeedback.lean) |
| [§3.7](../active.md#sec-3.7) | 文字的时间性与情态：表征空间的可容纳边界 | 混合 | [FixedPoint.lean](../../lean-math/LeanMath/Reasoning/FixedPoint.lean) |
| [§3.7.1](../dev.md#sec-3.7.1) | 与 Loop Transformer / DEQ 的关系（参考） | DEV | [Contractive.lean](../../lean-math/LeanMath/Reasoning/Contractive.lean) · [SpectralSandwich.lean](../../lean-math/LeanMath/Reasoning/SpectralSandwich.lean) |
| [§3.7.2](../dev.md#sec-3.7.2) | 可解释最短流的算法族 | DEV | — |
| [§3.7.3](../active.md#sec-3.7.3) | 并行扫描收缩算子（PSCO）：算子迭代的 GPU 加速（备选） | 现行 | [AcBufferH.lean](../../lean-math/LeanMath/AntiCollapse/ReadoutCollapse/AcBufferH.lean) · [Affine.lean](../../lean-math/LeanMath/Reasoning/Affine.lean) · [SpectralSandwich.lean](../../lean-math/LeanMath/Reasoning/SpectralSandwich.lean) |
| [§3.7.4](../active.md#sec-3.7.4) | 选择性扫描（mamba_ssm）后端的谱夹层契约：连续 SSM → ZOH 离散化 | 现行 | [SelectiveScanSpectral.lean](../../lean-math/LeanMath/Reasoning/SelectiveScanSpectral.lean) |
| [§3.8](../active.md#sec-3.8) | 重建作为预测的特例：统一预测框架 | 现行 | — |
| [§3.9](../active.md#sec-3.9) | 算子谱系：重建到生成的统一 | 现行 | [Semigroup.lean](../../lean-math/LeanMath/Reasoning/Semigroup.lean) |
| [§3.10](../dev.md#sec-3.10) | 替代结构：Looped Z-Reasoner——把「Z 内 N 步算子复合 / 解码流」折叠为权重共享的不动点回环 | DEV | [LoopedZReasoner.lean](../../lean-math/LeanMath/Reasoning/LoopedZReasoner.lean) |
| [§3.10.2](../dev.md#sec-3.10.2) | 线性化骨架与收敛（DEQ 极限） | DEV | — |
| [§3.10.3](../dev.md#sec-3.10.3) | 收益与代价：参数 / 算力 / 串行深度 / 显存 / 表达力 / 优化 | DEV | — |
| [§3.10.4](../dev.md#sec-3.10.4) | 主要代价：梯度衰减、收缩约束与状态依赖非自治性 | DEV | — |
| [§3.10.5](../dev.md#sec-3.10.5) | 表达力包含的精细版：回环 $=$ 各步取自 $\operatorname{im}\Psi$ 的前馈 | DEV | — |
| [§3.10.7](../dev.md#sec-3.10.7) | Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理） | DEV | — |
| [§3.11](../dev.md#sec-3.11) | 时间分层与慢/快谱分离（借鉴 H-JEPA） | DEV | [TemporalHierarchy.lean](../../lean-math/LeanMath/Reasoning/TemporalHierarchy.lean) |
| [§3.11.1](../dev.md#sec-3.11.1) | Q1：可预测性判据的数学地位——收缩谱上的慢/快分离 | DEV | — |
| [§3.11.2](../dev.md#sec-3.11.2) | Q2：框架是否已隐含时间分层——关联扫描的跨步前缀 | DEV | — |
| [§3.11.3](../dev.md#sec-3.11.3) | 更优方案：谱时间分层（Spectral Timescale Hierarchy, STH） | DEV | — |
| [§3.11.4](../dev.md#sec-3.11.4) | 更深入的推导：不动点的跨步不变性 | DEV | — |
| [§3.11.5](../dev.md#sec-3.11.5) | 最优 stride 的闭式与速率-分辨率权衡 | DEV | — |
| [§3.12](../dev.md#sec-3.12) | Z 空间的隐式时间轴（序列输入注入，非时间分层方案） | DEV | — |
| [§3.12.1](../dev.md#sec-3.12.1) | 负结果：自治收缩只给「深度」，不给「时间」 | DEV | — |
| [§3.12.2](../dev.md#sec-3.12.2) | 机制：序列输入注入（把「固定输入」推广为「逐帧输入」） | DEV | — |
| [§3.12.3](../dev.md#sec-3.12.3) | 机制性质（GPU 友善 + 反塌缩） | DEV | — |
| [§3.12.4](../dev.md#sec-3.12.4) | 对本框架的意义与边界 | DEV | — |
| [§3.13](../dev.md#sec-3.13) | 融合方案：单 Z 骨架上的「慢特征保护 + 快特征自反馈」（§3.11 × §3.12 取舍） | DEV | [TimeRepulsion.lean](../../lean-math/LeanMath/AntiCollapse/Temporal/TimeRepulsion.lean) |
| [§3.13.1](../dev.md#sec-3.13.1) | 语义约定：慢 = 时间不变，快 = 时间相关 | DEV | — |
| [§3.13.2](../dev.md#sec-3.13.2) | 机制一：慢特征保护（谱正则，抬升长程记忆下界） | DEV | — |
| [§3.13.3](../dev.md#sec-3.13.3) | 机制二：快特征门控自反馈（修正短期、放过长期） | DEV | — |
| [§3.13.4](../dev.md#sec-3.13.4) | 融合的正确性（对照框架契约） | DEV | — |
| [§3.14](../dev.md#sec-3.14) | ZHierarchy：全 Z 逐维软门控（机制二的推广） | DEV | [TemporalHierarchy.lean](../../lean-math/LeanMath/Reasoning/TemporalHierarchy.lean) |
| [§3.14.1](../dev.md#sec-3.14.1) | 数学形式：对角门控 diag(p) | DEV | — |
| [§3.14.3](../dev.md#sec-3.14.3) | 逐维性质 | DEV | — |
| [§3.14.6](../dev.md#sec-3.14.6) | 与现行架构其它数学原理的冲突检查 | DEV | — |
| [§3.15](../dev.md#sec-3.15) | 离散算子：Z 空间的算子支持离散变换吗 | 混合 | [DiscreteOperator.lean](../../lean-math/LeanMath/Reasoning/DiscreteOperator.lean) |
| [§3.15.1](../dev.md#sec-3.15.1) | 先消歧：「离散算子」是三种不同的东西 | DEV | — |
| [§3.15.2](../archive.md#sec-3.15.2) | Kind 1 = 量化，被硬约束精确禁止 | 归档 | — |
| [§3.15.3](../dev.md#sec-3.15.3) | Kind 2 = 模式开关：离散在控制，连续在值 | DEV | — |
| [§3.15.4](../dev.md#sec-3.15.4) | Kind 3 = 软离散松弛：安全上匝道 | DEV | — |
| [§3.16](../dev.md#sec-3.16) | 液态时间常数：把 LNN 连续时间动力学注入 Z 隐式时间轴的瞬态段 | 混合 | [LiquidTransient.lean](../../lean-math/LeanMath/Reasoning/LiquidTransient.lean) |
| [§3.16.1](../dev.md#sec-3.16.1) | 动机与问题 | DEV | — |
| [§3.16.2](../dev.md#sec-3.16.2) | 连续 → 离散桥接：离散化自动落在 $(0,1)$ | DEV | — |
| [§3.16.3](../dev.md#sec-3.16.3) | 变系数递推闭式（推广 §3.12） | DEV | — |
| [§3.16.4](../dev.md#sec-3.16.4) | 逐点上界 ⇒ 前缀积 → 0（收敛方向 ✅） | DEV | — |
| [§3.16.5](../dev.md#sec-3.16.5) | 逐点下界 ⇒ 单步单射（反塌缩方向 ✅） | DEV | — |
| [§3.16.7](../dev.md#sec-3.16.7) | 非线性 Lipschitz 界（残差 MLP 情形） | DEV | — |
| [§3.16.8](../dev.md#sec-3.16.8) | 混合架构良定：液态瞬态段 ∘ 恒定 $M$ 渐近段仍收缩 | DEV | — |
| [§3.16.10-X](../archive.md#sec-3.16.10-excluded) | 已排除方向：状态依赖扫描 / CfC 主干 / 连续时间提速 | 归档 | — |
| [§3.16.11](../dev.md#sec-3.16.11) | 观测时间条件化的时变 PSCO：段拼接、初值遗忘、扰动/移动不动点跟踪与无共同不动点 | DEV | [TimeVaryingPSCO.lean](../../lean-math/LeanMath/Reasoning/TimeVaryingPSCO.lean) |
| [§3.16.12](../dev.md#sec-3.16.12) | 一般向量/矩阵时变 PSCO 与无限输入轨迹：有序乘积、共同度量和收敛条件 | DEV | [TimeVaryingPSCO.lean](../../lean-math/LeanMath/Reasoning/TimeVaryingPSCO.lean) |
| [§3.16.13](../dev.md#sec-3.16.13) | decoder–encoder 自反馈闭环：初步小增益、外部现实误差与时延框架 | DEV | [TimeVaryingPSCO.lean](../../lean-math/LeanMath/Reasoning/TimeVaryingPSCO.lean) |
| [§3.16.14](../dev.md#sec-3.16.14) | JSR、共同 \(S\) 度量与一般向量移动目标：从逐点稳定到切换族稳定 | DEV | [TimeVaryingPSCO.lean](../../lean-math/LeanMath/Reasoning/TimeVaryingPSCO.lean) |
| [§3.16.15](../dev.md#sec-3.16.15) | 真实网络 Lipschitz 标定：逐层上界、局部经验估计与 C0/C1/C2 验证协议 | DEV | — |
| [§3.16.16](../dev.md#sec-3.16.16) | 随机、时滞闭环与现实误差：条件二阶矩、历史增广、delay-independent 界与三项分解 | DEV | [TimeVaryingPSCO.lean](../../lean-math/LeanMath/Reasoning/TimeVaryingPSCO.lean) |
| [§3.17](../dev.md#sec-3.17) | 动作条件 Z-Core 与内外反馈：固定动作不动点/误差/敏感性、有限 horizon、动作复合、切换与扰动有界、外部校正、Lipschitz 解码和离散 margin… | DEV | [ActionFeedbackCore.lean](../../lean-math/LeanMath/Reasoning/ActionFeedbackCore.lean) |
| [§3.17.1](../dev.md#sec-3.17.1) | 连续/离散动作接口、职责与固定条件前提 | DEV | — |
| [§3.17.2](../dev.md#sec-3.17.2) | 唯一不动点、几何误差、动作敏感性、dwell-time 与有限时域 witness | DEV | — |
| [§3.17.3](../dev.md#sec-3.17.3) | 动作序列复合、切换与有界外部扰动 | DEV | — |
| [§3.17.4](../dev.md#sec-3.17.4) | 内部重编码自反馈与真实观测/独立验证器硬反馈的分离 | DEV | — |
| [§3.17.5](../dev.md#sec-3.17.5) | Lipschitz 解码误差与离散决策 margin | DEV | — |
| [§3.17.6](../dev.md#sec-3.17.6) | 小 batch、轨迹显存、恢复、三档与机器人验收边界 | DEV | — |
| [§5](../dev.md#sec-5) | 阶段四 · 自反馈修正：闭环校正 | DEV | [PullbackGeometry.lean](../../lean-math/LeanMath/Decoder/PullbackGeometry.lean) · [StreamingFeedback.lean](../../lean-math/LeanMath/Reasoning/StreamingFeedback.lean) |
