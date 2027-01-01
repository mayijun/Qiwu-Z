# 信息论、率失真与可辨识性

> **关注问题**：信息论根基与信息边界：熵/MI/DP I/率失真/有损性、纤维几何、信息瓶颈、CCA/ridge/多视图与时间统计、信息论不可辨识与协议一致性。
> **lean-math 对应**：[`LeanMath/InfoTheory/`](../../lean-math/LeanMath/InfoTheory)
> **相关实验方向**：[数据、评测与实验协议审计](../../docs/experiments/experiment-index/data-eval-protocol.md) · [语义对齐、坐标帧与跨模态对应](../../docs/experiments/experiment-index/alignment-coordinate.md)
> **相关功能页**：[语义对齐、坐标帧与源接口](alignment-coordinate.md) · [谱势反塌缩与谱健康](anticollapse-spectral.md) · [记忆系统、M̄ 与矩统计](memory-moments.md) · [Decoder、源消费、Flow Matching 与生成](decoder-flow.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **41** 条（现行 0 / DEV 22 / 归档 18 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.1](../dev.md#sec-2.1) | 世界状态与统一潜空间假设 | DEV | [MaskedJepaLoss.lean](../../lean-math/LeanMath/Encoder/MaskedJepaLoss.lean) |
| [§2.1.1](../dev.md#sec-2.1.1) | 潜空间的非欧性质与路径存在性 | DEV | — |
| [§2.2.204](../dev.md#sec-2.2.204) | 多视图 CCA/GCCA：SUMCOR 与共同表示最小二乘 | DEV | [MultiViewCCA.lean](../../lean-math/LeanMath/InfoTheory/MultiViewCCA.lean) |
| [§2.2.205](../dev.md#sec-2.2.205) | 多模态 Ridge：逐模态分解、拼接耦合、缺失观测与时间分量边界 | DEV | [MultimodalRidge.lean](../../lean-math/LeanMath/InfoTheory/MultimodalRidge.lean) · [TemporalJointRidge.lean](../../lean-math/LeanMath/InfoTheory/TemporalJointRidge.lean) · [TimeWeightedRidge.lean](../../lean-math/LeanMath/InfoTheory/TimeWeightedRidge.lean) |
| [§2.2.206](../dev.md#sec-2.2.206) | 时间分量进入 CCA：增广、去时间、独立视图与错位 | DEV | [TimeCCA.lean](../../lean-math/LeanMath/InfoTheory/TimeCCA.lean) · [TimePreprocess.lean](../../lean-math/LeanMath/InfoTheory/TimePreprocess.lean) |
| [§2.2.208](../dev.md#sec-2.2.208) | 投影范数 Ridge GCCA 与时间预处理补证 | DEV | [RidgeGCCA.lean](../../lean-math/LeanMath/InfoTheory/RidgeGCCA.lean) |
| [§2.2.235](../dev.md#sec-2.2.235) | 固定范数 out_proj 投影：不 RMSNorm V 的线性 message 预算 | DEV | [BoundedProjectionSource.lean](../../lean-math/LeanMath/InfoTheory/BoundedProjectionSource.lean) |
| [§2.2.236](../dev.md#sec-2.2.236) | unit-Frobenius out_proj 投影（不 RMSNorm V） | DEV | [BoundedProjectionSource.lean](../../lean-math/LeanMath/InfoTheory/BoundedProjectionSource.lean) |
| [§2.3](../dev.md#sec-2.3) | 纤维几何与数据处理不等式（验证有损性） | DEV | — |
| [§2.4](../dev.md#sec-2.4) | 率失真地板与模态不对称 | DEV | — |
| [§2.5](../dev.md#sec-2.5) | 确定性信息瓶颈——为什么是"摘要"而非随机丢弃 | DEV | — |
| [§2.6](../archive.md#sec-2.6) | 不可压缩内容的生成元化压缩 | 归档 | [AttentionPooling.lean](../../lean-math/LeanMath/AntiCollapse/ReadoutCollapse/AttentionPooling.lean) · [RhoCompress.lean](../../lean-math/LeanMath/Encoder/RhoCompress.lean) |
| [§2.6.1](../archive.md#sec-2.6.1) | 推理路径关闭 $\rho$ 压缩：训练—推理解耦与 batch 无关性 | 归档 | [InferenceCompress.lean](../../lean-math/LeanMath/Encoder/InferenceCompress.lean) |
| [§2.7](../dev.md#sec-2.7) | 视觉通道 $R_I$ 与马赛克同构（plan P2） | DEV | — |
| [§2.8](../dev.md#sec-2.8) | 规模不变性：信息论结论跨规模的统一性验证与数值取舍 | DEV | — |
| [§2.11](../archive.md#sec-2.11) | 跨模态训练速率对齐：编码器侧的统计同空间改造（方向 A / B / C 与统一方案 D） | 归档 | [ModalityAlignment.lean](../../lean-math/LeanMath/Encoder/ModalityAlignment.lean) |
| [§2.11.0](../archive.md#sec-2.11.0) | 统一诊断：沿流水线的"统计空间错配" | 归档 | — |
| [§2.11.1](../archive.md#sec-2.11.1) | 方向 A：模态前端可逆仿射标定 + 序列级方差谱匹配 | 归档 | — |
| [§2.11.2](../archive.md#sec-2.11.2) | 方向 B：$Z$ 序列级健康信号调制 ρ 阈值（澄清：ρ 只在 token 层有损，$Z$ 从不丢弃） | 归档 | — |
| [§2.11.3](../archive.md#sec-2.11.3) | 方向 C：per-modality 自适应 $\lambda$（共享 $\lambda$ 的代数障碍） | 归档 | — |
| [§2.11.4](../archive.md#sec-2.11.4) | 统一方案 D：以共享摘要 $\hat W$ 为中心的"统计同空间"编码器 | 归档 | — |
| [§2.11.5](../archive.md#sec-2.11.5) | 三档伸缩、GPU 友善与契约核对 | 归档 | — |
| [§2.11.6](../archive.md#sec-2.11.6) | Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理） | 归档 | — |
| [§3.3](../archive.md#sec-3.3) | 互补压缩与多模态 codec（plan P7） | 归档 | — |
| [§8.2](../archive.md#sec-8.2) | 信息论根基：共同原因 $W$ 与条件独立 | 归档 | — |
| [§8.3](../archive.md#sec-8.3) | 冗余 vs 互补：PID 分解与「机器人先验」 | 归档 | — |
| [§8.4](../archive.md#sec-8.4) | 跨模态 $\rho$ 的单调占优（可行性定理） | 归档 | — |
| [§8.5](../archive.md#sec-8.5) | 关键难点 1：决策可跨模态，存储/前端不可简单合并 | 归档 | — |
| [§8.6](../archive.md#sec-8.6) | 关键难点 2：跨模态 $\rho$ 的「模态饥饿」——新的塌缩模式 | 归档 | — |
| [§8.7](../archive.md#sec-8.7) | 规模缩减到底省在哪 | 归档 | — |
| [§8.8](../archive.md#sec-8.8) | 前提核对（对照 math.md 既有契约） | 归档 | — |
| [§2.2.281](../dev.md#sec-2.2.281) | 条件 dropout 嵌套残差分解与在线可预测性场 CD-NRD：嵌套投影、残差/增量能量、链式分解与交互项、条件 dropout 无偏测量；§9 Lean 清单 | DEV（阶段 1/2 PASS；默认关） | [PredictabilityDecomposedTarget.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityDecomposedTarget.lean)（§2.2.281 共 13 条主定理） |
| [§2.2.305](../dev.md#sec-2.2.305) | 训练-评测查询协议错位的条件风险分解（Cloze-TC）：仅源 p(y\|z) 与全条件 p(y\|q,z) 的评测风险差=I(Y;Q\|Z)≥0，条件独立为零，2×2×2 见证 gap=log2；Lean P1–P4；opt-in 开关已用、未默认 | DEV | [ProtocolConditionalGap.lean](../../lean-math/LeanMath/InfoTheory/ProtocolConditionalGap.lean) |
| [§2.2.306](../dev.md#sec-2.2.306) | 分辨率索引与条件集合分解（RICD）：粗条件—细目标绝对增益不变、归一化比例随目标方差缩小非降、粗化残差不可见；任意有限条件链望远镜/正交/能量分解；非嵌套二维反例；行均值 vs 行内残差边界（A802）；未实现/未预注册/不改默认 | DEV | [ResolutionIndexedPredictability.lean](../../lean-math/LeanMath/InfoTheory/ResolutionIndexedPredictability.lean)（R0–R5、C1–C5 共 11 条主定理） |
| [§2.2.307](../dev.md#sec-2.2.307) | 可预测性门控光斑对齐与噪声参考软收缩（PGSA-NRS）：门控/退火有界单调；门控对齐按共享/私有/不可预测分量加权、私有与不可预测扰动中立；噪声参考软收缩保语义、能量下降、λ<1 单射、I-P 盲删私有反例；三通道梯度正交；Wiener 噪声份额与 MSE 对偶；L2 anchor readout 余弦不变；未实现/未预注册/不改默认 | DEV | [PredictabilityGatedSpotAlignment.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGatedSpotAlignment.lean)（35 条） |
| [§2.2.308](../dev.md#sec-2.2.308) | PGSA-NRS II：门控 Lipschitz/误差界与对齐损失敏感度；T 与 Q 重叠的语义损伤界；完整语义—残差能量分解与 λ 边界；同 T 渐缩复合有效强度与 n 次迭代非坍缩；双方向正交软收缩与配对视图语义差偏差；未实现/未预注册/不改默认 | DEV | [PredictabilityGatedSpotAlignmentRefinements.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGatedSpotAlignmentRefinements.lean)（25 条 + 1 私有辅助） |
| [§2.2.309](../dev.md#sec-2.2.309) | PGSA-NRS III：EMA 权重/Kish 有效样本量；岭自由度上界与自由度校正 R² 保守门控、held-out 双门取小；归一化噪声份额与权重上界；相对起点退火与 resume 饱和反例；回应 E015 pilot_fail_stop；未实现/未预注册/不改默认 | DEV | [PredictabilityGatedSpotAlignmentScaleCorrections.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGatedSpotAlignmentScaleCorrections.lean)（32 条 + 1 私有辅助） |
| [§2.2.310](../dev.md#sec-2.2.310) | PGSA-NRS IV：分辨率改为内生有效度量 $\mathbf G_\theta=\Lambda_\theta^{-1}$（谱界/迹归一/学习目标）；静态候选仅诊断；G-正交/门控/decoder 拉回 + Lean D1–D10；学习头未实现、不改默认 | DEV | [PredictabilityGatedSpotAlignmentMetric.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGatedSpotAlignmentMetric.lean) |
| [§2.2.311](../dev.md#sec-2.2.311) | PGSA-NRS→SPT 接口：角色涌现、`OnlineStats`、连续软调制、五项损失竞争、可注入 $\mathbf G_\theta$ 精度算子、相对噪声；$\mathbf G_\theta=I$ 退化/fail-closed；旧 GateBundle/三路 router 仅 opt-in 消融、不预分角色、不要求 MoE；目标接口/损失定义与 Lean S1–S8 已补、代码已 opt-in 实现（旧三路仅消融） | DEV | [PgsaNrsSptInterface.lean](../../lean-math/LeanMath/Reasoning/PgsaNrsSptInterface.lean) |
| [§2.2.312](../dev.md#sec-2.2.312) | 可预测性分层训练目标（PSO-Loss v1）：冻结熵增益三层权重 $a=p_{\mathrm{cross}}$、$b=(1-p_{\mathrm{cross}})p_{\mathrm{same}}$、$r=(1-p_{\mathrm{cross}})(1-p_{\mathrm{same}})$；共享跨模态 CE 按 $a$ 加权、自重建 $Z$ 梯度按 $1-r$ 掩码、残差只训 decoder 先验；条件受控源使用主门（CM/CV×prompt、own−donor/own−q、$R^2(\mu)$、MDE/守卫）；Lean L1–L10；未实现/未预注册/不改默认 | DEV | [PredictabilityStratifiedObjective.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityStratifiedObjective.lean) |
| [§2.2.313](../dev.md#sec-2.2.313) | 任务组成与四能力支持（DEV 分析）：恒等任务下 SPT 步 0 唯一最优、混合比例 ρ 下最优步 ρΔ、任务上下文门控必要性（L-A/L-B/L-C）；四能力任务支持的必要条件；只读审计 A809；Lean `TaskCompositionSpt.lean`；不改默认/未预注册 | DEV | [TaskCompositionSpt.lean](../../lean-math/LeanMath/Reasoning/TaskCompositionSpt.lean) |
| [§2.2.314](../dev.md#sec-2.2.314) | 文本补全任务（prefix→suffix）加权混合：恒等+补全最优残差步 w·d/(1+w)、最小风险 w·rmin+w·d²/(1+w)、门控增益与权重单调性（L-D1–L-D5）；P013 端点依据；opt-in 默认关闭；E029/E030 screen 通过；Lean `TaskCompositionSpt.lean` | DEV | [TaskCompositionSpt.lean](../../lean-math/LeanMath/Reasoning/TaskCompositionSpt.lean) |
| [§2.2.315](../dev.md#sec-2.2.315) | 图像接地文本补全（grounded prefix→suffix）：条件信息分解 G_I=I(S;I\|P)、G_P=I(S;P\|I)、G_T=I(S;P)；G_I=0 iff 图像不改变后缀条件分布（期望 KL 判据）；条件 CE 地板与忽略图像退化（donor−own=0）；共享 reader 加权风险配方差/最优步/权重单调/零接地干扰；已实现 opt-in 默认关闭（CPU 测试通过）、未预注册、不改默认；Lean `GroundedTextCompletion.lean` | DEV | [GroundedTextCompletion.lean](../../lean-math/LeanMath/InfoTheory/GroundedTextCompletion.lean) |
| [§2.2.316](../dev.md#sec-2.2.316) | 四能力任务组成、显式任务上下文与部分对齐：加权方差分解/门控增益（L-E1–E5）、partial alignment mask 与两点噪声 point-MSE 双倍方差（L-F1–F7）、SPT 步长 sigmoid 饱和斜率界（L-G1）；Lean `FourTaskComposition.lean` 15 条；只读 A816；不改默认、未预注册 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.317](../dev.md#sec-2.2.317) | 图像 masked-region 补全（I2I）：masked 风险与不可约细节方差 rmin；与 self-recon 加权混合最优步 u*=wc/(ws+wc)d、最小风险 rmin·wc + ws·wc/(ws+wc)·d²（Lean I1/I1b）；opt-in 默认关闭、未预注册训练 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.318](../dev.md#sec-2.2.318) | 提示词上下文混合（prompt choices + prompt drop）：两上下文加权二次风险分解 s*=(1-w)a+wb、混合风险 w(1-w)(a-b)²、drop 风险 (1-w)²(a-b)²（Lean H1–H1d）；仅数据层 manifest、默认关闭 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.345](../dev.md#sec-2.2.345) | 绝对可预测能量目标与容量约束最细可行分辨率选择（RICD-RS）：粗条件平局、细条件 $g$ 随细化单调且差=目标增量能量、非嵌套绝对能量反转见证、容量可行集向上闭与最细可行最优、$\arg\max g$ + 粗化 tie-break；只读 census 协议 D017；未实现/未预注册/不改默认 | DEV | [ResolutionAbsoluteEnergySelection.lean](../../lean-math/LeanMath/InfoTheory/ResolutionAbsoluteEnergySelection.lean)（RAS 命题族 14 条核心定理/引理） |
| [§2.2.348](../dev.md#sec-2.2.348) | UGC 统一能力—守卫估计量：$(ΔC_k,ΔD_{k,b},ΔΓ_k)$、$R=H-I+\bar K$、平行趋势/读出上界/功效与容忍带四态、几何 Pareto、同时预算、CE 不标识 I/K̄；未实现；Lean 已证 UGC-1..10 | DEV | `CapabilityGuardCertificate.lean` |
