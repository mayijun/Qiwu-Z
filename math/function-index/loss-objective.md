# 损失目标、跨模态 CE、对比与蒸馏

> **关注问题**：训练目标与损失形式：JEPA 余弦/L1/L2、cross-prediction、跨模态 CE（sparse/dense/分层归一化）、样本/教师对比（InfoNCE/P1/硬负例/多正例）、蒸馏/锚定、辅助目标、good-view/generation training signal、损失权重与组装边界。
> **lean-math 对应**：[`LeanMath/Encoder/`](../../lean-math/LeanMath/Encoder) · [`LeanMath/InfoTheory/`](../../lean-math/LeanMath/InfoTheory)
> **相关实验方向**：[损失目标、蒸馏与训练目标设计](../../docs/experiments/experiment-index/loss-objective.md) · [训练、优化器、调度与恢复](../../docs/experiments/experiment-index/training-optimizer.md)
> **相关功能页**：[损失与跨模态诊断（§2.2.16 C 系列及证据）](loss-diagnostics.md) · [Decoder、源消费、Flow Matching 与生成](decoder-flow.md) · [训练课程、优化器、数据与评测协议](training-protocol.md) · [语义对齐、坐标帧与源接口](alignment-coordinate.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **64** 条（现行 4 / DEV 52 / 归档 7 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.2](../active.md#sec-2.2.2) | 预测目标与余弦损失 | 现行 | — |
| [§2.2.6](../dev.md#sec-2.2.6) | 潜预测损失的备选度量（含 GPU 友好性） | DEV | — |
| [§2.2.18](../active.md#sec-2.2.18) | 样本级对比头与 B=1 FIFO 队列反塌缩（P1）：InfoNCE 默认/SigLIP 可选、队列负样本、样本级无偏方差/相关、当前 step 窗口防历史掩盖、`N>=d+1`… | 现行 | [PairedContrastive.lean](../../lean-math/LeanMath/Encoder/PairedContrastive.lean) · [SampleSigLIP.lean](../../lean-math/LeanMath/Encoder/SampleSigLIP.lean) |
| [§2.2.24](../active.md#sec-2.2.24) | JEPA LN 后 L1/L2 目标：逐 token 无仿射 LayerNorm 后 L1/L2，target detach，B=1 有定义 | 现行 | — |
| [§2.2.294](../dev.md#sec-2.2.294) | 逐 token 置信度加权 JEPA（opt-in）：可选置信度头 `w(1−cos)−λ log w`；Lean 29 条（非负/零集/单调/闭式最优/负反馈）；C883 学习头 100 步 FAIL 关闭，uncertainty_feedback 未验证 | DEV（学习头关闭） | [UncertaintyWeightedJepa.lean](../../lean-math/LeanMath/InfoTheory/UncertaintyWeightedJepa.lean) |
| [§2.2.32](../archive.md#sec-2.2.32) | 跨模态全局预测：掩码内容池化 → 共享 predictor → 配对模态干净教师 g；无泄漏、B=1；精确命中继承对齐 | 归档 | — |
| [§2.2.36](../archive.md#sec-2.2.36) | 教师键控的样本级对比：冻结教师 \(g\) 作队列 key、掩码内容池化作 query，中心化 + SigLIP/InfoNCE；不改主干 | 归档 | — |
| [§2.2.41](../active.md#sec-2.2.41) | 共享 caption 内容 token 袋辅助预测：干净文本多热目标、图文 pooled Z 共享线性头与全词表 BCE；B=1 可算 | 现行 | [CaptionBagObjective.lean](../../lean-math/LeanMath/Reasoning/CaptionBagObjective.lean) |
| [§2.2.43](../dev.md#sec-2.2.43) | 低预算概念袋校准：软标签 BCE、正权重不改变零梯度条件、边际 logit 驻点、缺词持续正梯度、共享头权重坐标梯度、停梯度内容零导数 | DEV | [CaptionBagCalibration.lean](../../lean-math/LeanMath/Reasoning/CaptionBagCalibration.lean) |
| [§2.2.44](../dev.md#sec-2.2.44) | 外部验证器与伪配对闭环：正例只降类内自由度、负例排除塌缩、坐标只能由绝对锚固定；V1/V2/V3 有限代数命题 | DEV | [ValidatorPairing.lean](../../lean-math/LeanMath/Reasoning/ValidatorPairing.lean) |
| [§2.2.46](../archive.md#sec-2.2.46) | 非对称教师键控对比：`both` 的半权重分解、零集严格松弛、单方向保留同尺度 \(0.5L_{i2t}\)；信息不对称假设与不可声称边界 | 归档 | — |
| [§2.2.47](../archive.md#sec-2.2.47) | 教师相似度硬负例：子集损失 ≤ 全集（优化下界）、同规模 top-k 最硬性、硬/易 witness、假负例 \(\tau\) 门控与队列边界 | 归档 | — |
| [§2.2.48](../archive.md#sec-2.2.48) | 配对教师键余弦对齐：非负/零集、单方向误差到距离、中心化单位查询空间的余弦迁移下界（键配对余弦减两侧误差，非 raw Z/direct 检索）、中心化键常数塌缩非最优… | 归档 | — |
| [§2.2.50](../archive.md#sec-2.2.50) | 跨模态 pooled 残差：FIFO target 均值去共模、偏移不变性、中心化常数预测非零损失；C240 弱样本特异信号 +0.027/+0.013 | 归档 | — |
| [§2.2.72](../dev.md#sec-2.2.72) | K=3 共观测预测对的 token→source→target→实例分层归一化、缺失模态与累积口径 | DEV | [MultiModalPairNormalization.lean](../../lean-math/LeanMath/Encoder/MultiModalPairNormalization.lean) |
| [§2.2.83](../dev.md#sec-2.2.83) | Caption 多词监督：软目标、梯度均值与目标熵 | DEV | [MultiPositiveConcept.lean](../../lean-math/LeanMath/Encoder/MultiPositiveConcept.lean) |
| [§2.2.134](../archive.md#sec-2.2.134) | 多正例集合 InfoNCE：共模不可降、集合梯度与假负例前提 | 归档 | [MultiPositiveInfoNCE.lean](../../lean-math/LeanMath/Encoder/MultiPositiveInfoNCE.lean) |
| [§2.2.170](../dev.md#sec-2.2.170) | 队列 InfoNCE：逐样本对齐目标 | DEV | — |
| [§3.18](../dev.md#sec-3.18) | 多 caption + 图像 crop 的 good-view 目标：nuisance 不变性、同视图零约束、正权重采样同零集、与反塌缩零集正交；实现默认关闭 | DEV·默认关闭 | [GoodView.lean](../../lean-math/LeanMath/Encoder/GoodView.lean) |
| [§3.19](../dev.md#sec-3.19) | 跨模态生成作为训练信号：先验分解 `L=H-I+KL`、配对−置换差即互信息证书、目标侧条件方差地板、多采样方差自由、反事实项排除退化解；未实现 | DEV | [CrossModalGeneration.lean](../../lean-math/LeanMath/Decoder/CrossModalGeneration.lean) |
| [§3.19.7](../dev.md#sec-3.19.7) | 冻结稠密目标生成（臂 A）：源无关地板、子空间地板（复用 `FixedReadoutDistill`）、等距传递、源必要性差；C399 own 100 步阴性（文本 Z 塌缩、Δ≈0） | DEV | [FrozenFeatureTarget.lean](../../lean-math/LeanMath/Decoder/FrozenFeatureTarget.lean) |
| [§3.19.8](../dev.md#sec-3.19.8) | 双侧冻结教师几何：token+pooled 等距蒸馏、池化扰动界与两候选排序稳定… | DEV | [SemanticRegion.lean](../../lean-math/LeanMath/Decoder/SemanticRegion.lean) · [SemanticSlotRank.lean](../../lean-math/LeanMath/Decoder/SemanticSlotRank.lean) |
| [§3.19.8.3](../dev.md#sec-3.19.8.3) | 读数 ceiling：G3/G4 使用教师同读出，区分 pooled 头、mean-token 与学生固定 W 的可达性 | DEV | — |
| [§3.19.8.4](../dev.md#sec-3.19.8.4) | DC/AC 分解：token 项对样本均值的径向分量、末位槽位折中、权重与教师侧可达性 | DEV | — |
| [§3.19.8.5](../dev.md#sec-3.19.8.5) | pooled 目标共模/实例尺度与去中心条件数；C403 非对称教师均值减法不是对称中心化，H4 强前提未被单独验证 | DEV | — |
| [§3.19.8.6](../archive.md#sec-3.19.8.6) | 行均值读出的可辨识性与秩上界、语义槽位候选；`SemanticSlotRank` 只覆盖所证矩阵/投影命题 | 归档 | — |
| [§3.19.8.7](../archive.md#sec-3.19.8.7) | 读出层级：固定 W、训练行最小二乘、样本相关读出；S5 的 n≤d 插值零残差不是 held-out 上界；正规方程/右逆已 Lean | 归档 | — |
| [§3.19.8.8](../archive.md#sec-3.19.8.8) | 对称中心化实现边界：逐坐标 EMA 与标量广播 bug；受污染轮次的中心/塌缩结论不得外推 | 归档 | — |
| [§3.19.8.10](../dev.md#sec-3.19.8.10) | B=1 EMA 原型代理：S10 逐样本链式因子；β=0 不满足 S8 零和；旧“同类梯度同向同尺度”已撤回 | DEV | — |
| [§3.19.8.11](../dev.md#sec-3.19.8.11) | 属性约束的闭式读出校准：增广最小二乘 S12/S13、类方向估计噪声与不可兼得边界；Lean 未形式化 | DEV | — |
| [§3.19.8.12](../dev.md#sec-3.19.8.12) | 事后线性读出为何整体无效（S17 Fisher 比在可逆线性变换下不变）、均值读出的集合盲区（S18）、监督路径的属性能达性上界（S19：\(I(Y;z)\le I(Y;T)\)… | DEV | — |
| [§3.19.8.13](../dev.md#sec-3.19.8.13) | 分模态 ridge 教师 code 可迁移不等于共同 Z 对齐：直接 Z / 教师 code / 共享读出消融三层口径… | DEV | — |
| [§3.19.8.16](../dev.md#sec-3.19.8.16) | 共享读出最小二乘几何 S21：联合目标正规方程/样本列空间残差与分模态最小误差≤共享误差；撤回“A_i≠A_t/输出列空间不同即共同帧不存在”的过强推论 | DEV | [SharedReadoutLeastSquares.lean](../../lean-math/LeanMath/Encoder/SharedReadoutLeastSquares.lean) |
| [§3.19.8.17](../dev.md#sec-3.19.8.17) | 码空间跨模态 InfoNCE 与滞后键 S22：学生自身历史码作负样本、B=1 精确 K+1 分类；切向梯度、全塌缩驻点/等 logit 最大、滞后键非退化条件 | DEV | — |
| [§3.19.8.18](../dev.md#sec-3.19.8.18) | 两段式 token 权重课程 S23：切换改变梯度场/无单一 Lyapunov；C404/C464 切点400/1200步 direct-Z holdout216 centere… | DEV | — |
| [§3.19.8.19](../dev.md#sec-3.19.8.19) | 组值语义 S24：文本对应一组 Z 而非单点、集合质心与逐实例配对的区别；颜色/多原型候选及可辨识性边界 | DEV | — |
|  [§3.19.8.20](../archive.md#sec-3.19.8.20)  |  DC 成对中点残差：逐 token 同向量平移的前向 AC 不变、理想中点与“中点相同≠原 Z 相同”；p0h/C436 holdout 有真实配对依赖的弱事后增益…  |  归档  |  [DCMidpointResidual.lean](../../lean-math/LeanMath/Encoder/DCMidpointResidual.lean)  |
| [§3.19.8.21](../dev.md#sec-3.19.8.21) | 互补颜色目标对：相同全 mask query 下的无源 CE 下界与正确颜色 margin 抵消 | DEV | [ColorCounterfactualSource.lean](../../lean-math/LeanMath/Encoder/ColorCounterfactualSource.lean) |
| [§3.19.8.22](../dev.md#sec-3.19.8.22) | 受控 K 因子同 query 生成门 S27：颜色6/形状4/位置3、72 组合 mask query 唯一… | DEV | [SyntheticFactorCE.lean](../../lean-math/LeanMath/Encoder/SyntheticFactorCE.lean) |
| [§3.19.9](../dev.md#sec-3.19.9) | 位置均值场捷径与源必要性残差任务：无源地板 = 残差能量、同一模型 eval 内 own/donor 反事实 Δ、与几何锚联合训练的 G1–G5 | DEV | — |
| [§3.19.10](../dev.md#sec-3.19.10) | frontend→Z 零初始化线性残差旁路：P1 零值等价、P2 梯度通路、P3 秩边界… | DEV | — |
| [§2.2.242](../dev.md#sec-2.2.242) | 训练期原型辅助目标在 B=1 下的塌缩与可估计性：均匀/one-hot 塌缩驻点、EMA 中心不足、批内中心化/边际退化、结构防塌缩必要条件；Lean `PrototypeObjective`；C742 预注册未运行 | DEV | [PrototypeObjective.lean](../../lean-math/LeanMath/Encoder/PrototypeObjective.lean) |
| [§2.2.244](../dev.md#sec-2.2.244) | 无固定 K 的动态原型集：分位数新奇度出生、对偶价格 margin 校正、one-hot 非驻点、近重复合并误差界；Lean `PrototypeObjective`；CPU 冒烟 | DEV | [PrototypeObjective.lean](../../lean-math/LeanMath/Encoder/PrototypeObjective.lean) |
| [§2.2.286](../dev.md#sec-2.2.286) | RTA-SP-CDNRD：RTA 主锚 + CD-NRD 辅助 `λ w_S ℓ_S`、分层条件调度、stop-grad 变体 A；Lean 8 条；C868 100 步 PASS、C873 200 步仅 G3 shared FAIL 停止 | DEV（C873 停；默认关） | [PredictabilityDecomposedTarget.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityDecomposedTarget.lean)（8 条） |
| [§2.2.306](../dev.md#sec-2.2.306) | 分辨率索引与条件集合分解（RICD）：粗条件—细目标绝对增益不变、归一化比例随方差缩小非降、粗化残差不可见；任意有限条件链能量分解；非嵌套反例；行均值 vs 行内残差边界；Lean 11 条；未实现/未预注册/不改默认 | DEV | [ResolutionIndexedPredictability.lean](../../lean-math/LeanMath/InfoTheory/ResolutionIndexedPredictability.lean)（R0–R5、C1–C5） |
| [§2.2.307](../dev.md#sec-2.2.307) | 可预测性门控光斑对齐与噪声参考软收缩（PGSA-NRS）：门控/退火单调有界；门控对齐按共享/私有/不可预测分量加权且私有/不可预测扰动中立；噪声参考软收缩保语义/非坍缩/I-P 盲删反例；三通道梯度正交；Wiener 噪声份额与 MSE 对偶；L2 anchor readout 余弦不变；Lean 35 条；未实现/未预注册/不改默认 | DEV | [PredictabilityGatedSpotAlignment.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGatedSpotAlignment.lean)（35 条） |
| [§2.2.308](../dev.md#sec-2.2.308) | PGSA-NRS II：门控 Lipschitz/误差界与对齐损失敏感度；T 与 Q 重叠的语义损伤界；完整语义—残差能量分解与 λ 边界；同 T 渐缩复合有效强度与 n 次迭代非坍缩；双方向正交软收缩与配对视图语义差偏差；Lean 25 条 + 1 私有辅助；未实现/未预注册/不改默认 | DEV | [PredictabilityGatedSpotAlignmentRefinements.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGatedSpotAlignmentRefinements.lean)（25 条 + 1 私有辅助） |
| [§2.2.309](../dev.md#sec-2.2.309) | PGSA-NRS III：EMA 权重/Kish 有效样本量；岭自由度上界与自由度校正 R² 保守门控、held-out 双门取小；归一化噪声份额与权重上界；相对起点退火与 resume 饱和反例；回应 E015 pilot_fail_stop；Lean 32 条 + 1 私有辅助；未实现/未预注册/不改默认 | DEV | [PredictabilityGatedSpotAlignmentScaleCorrections.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGatedSpotAlignmentScaleCorrections.lean)（32 条 + 1 私有辅助） |
| [§2.2.310](../dev.md#sec-2.2.310) | PGSA-NRS IV：分辨率改为内生有效度量 $\mathbf G_\theta=\Lambda_\theta^{-1}$（谱界/迹归一/学习目标）；静态候选仅诊断；G-正交/门控/decoder 拉回 + Lean D1–D10；学习头未实现、不改默认 | DEV | [PredictabilityGatedSpotAlignmentMetric.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGatedSpotAlignmentMetric.lean) |
| [§2.2.311](../dev.md#sec-2.2.311) | PGSA-NRS→SPT 接口：角色涌现、`OnlineStats`、连续软调制、五项损失竞争、可注入 $\mathbf G_\theta$ 精度算子、相对噪声；$\mathbf G_\theta=I$ 退化/fail-closed；旧 GateBundle/三路 router 仅 opt-in 消融、不预分角色、不要求 MoE；目标接口/损失定义与 Lean S1–S8 已补、代码已 opt-in 实现（旧三路仅消融） | DEV | [PgsaNrsSptInterface.lean](../../lean-math/LeanMath/Reasoning/PgsaNrsSptInterface.lean) |
| [§2.2.312](../dev.md#sec-2.2.312) | 可预测性分层训练目标（PSO-Loss v1）：冻结熵增益三层权重 a/b/r；共享跨模态 CE 逐 token 加权、自重建 Z 梯度按 $p=1-r$ 掩码、残差只训 decoder 先验；条件受控源使用主门（CM/CV×prompt、own−donor/own−q、$R^2(\mu)$、MDE/守卫）；Lean L1–L10；未实现/未预注册/不改默认 | DEV | [PredictabilityStratifiedObjective.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityStratifiedObjective.lean) |
| [§2.2.313](../dev.md#sec-2.2.313) | 任务组成与四能力支持（DEV 分析）：恒等任务 SPT 步 0、混合比例最优步 ρΔ、门控必要性（L-A/L-B/L-C）；四能力任务组成必要条件（I2T/T2I/文本生成/图像生成）；只读审计 A809；Lean `TaskCompositionSpt.lean`；不改默认 | DEV | [TaskCompositionSpt.lean](../../lean-math/LeanMath/Reasoning/TaskCompositionSpt.lean) |
| [§2.2.314](../dev.md#sec-2.2.314) | 文本补全任务（prefix→suffix）加权混合：CE 只在 suffix 位计，加权风险配方差/最优步 w·d/(1+w)/门控增益（L-D1–L-D5）；opt-in `text_comp_weight`（默认 0）；E029/E030 screen 通过；P013 文本端点依据 | DEV | [TaskCompositionSpt.lean](../../lean-math/LeanMath/Reasoning/TaskCompositionSpt.lean) |
| [§2.2.315](../dev.md#sec-2.2.315) | 图像接地文本补全（grounded prefix→suffix，已实现 opt-in `grounded_text_comp_weight` 默认 0、`grounded_text_comp_ratio` 默认 0.5）：复用 `txt_from_img` reader；G1 条件信息分解/期望 KL 源必要性；G2 条件 CE 地板与忽略图像退化；G3 共享 reader 加权风险与 I2T 干扰；CPU 测试 7 passed；未预注册/不改默认 | DEV | [GroundedTextCompletion.lean](../../lean-math/LeanMath/InfoTheory/GroundedTextCompletion.lean) |
| [§2.2.316](../dev.md#sec-2.2.316) | 四能力任务组成与目标边界：显式任务上下文（prompt/instruction 槽）门控增益=加权方差（L-E1–E5）；partial alignment mask 只约束可预测/共享位、不可预测坐标 point MSE 新样本风险 2σ² vs 条件均值 σ²（L-F1–F7）；SPT 步长 sigmoid 饱和界（L-G1）；Lean `FourTaskComposition.lean` 15 条；只读 A816；不改默认 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.317](../dev.md#sec-2.2.317) | 图像 masked-region 补全（I2I）目标：masked-region MSE 只依赖 mask 位（L-F1/F2）、未 mask 坐标自由；与 self-recon 加权混合最优步 u*=wc/(ws+wc)d 与最小风险 rmin·wc + ws·wc/(ws+wc)·d²（Lean I1/I1b）；opt-in 默认关闭；未预注册训练 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.318](../dev.md#sec-2.2.318) | 提示词上下文混合（prompt choices + prompt drop）目标：两上下文加权二次风险分解、最优共享步与最小风险 w(1-w)(a-b)²、drop 风险上界（Lean H1–H1d）；仅 manifest 数据配置、默认关闭 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.319](../dev.md#sec-2.2.319) | SPT 步长线性化 + 盒约束软惩罚目标：$\delta=r$、$P_{box}=(s_{min}-r)_+^2+(r-s_{max})_+^2$，线性响应恒 1、盒内 0、盒外严格下降（Lean L-G2a–c）；opt-in 默认关闭 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.320](../dev.md#sec-2.2.320) | T2I SPT 跨模态路径目标（`spt_apply_img_cross` opt-in）：同一 SPT 路径加路径代价+盒惩罚；标量端点风险最优位移 $u^*=d$（Lean L-T2I-1）；默认关闭、未预注册 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.321](../dev.md#sec-2.2.321) | E044 诊断目标：带符号路径代价 + 软盒惩罚的标量极小点可落在负区（Lean L-G3）；需移除/改造路径代价 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.322](../dev.md#sec-2.2.322) | T2I cross-MSE 权重目标：$w_{img} R_{img}+w_{txt} R_{txt}$ 共享最优步随 $w_{img}$ 向 T2I 位移（Lean L-E6）；`cross_img_weight` opt-in 默认 None | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.323](../dev.md#sec-2.2.323) | T2T rewrite 目标：分隔 token 之后目标 CE（不含分隔符）；标量风险最优位移 $u^*=d$（Lean L-T2T-1）；`text_comp_split_token_id` opt-in 默认 -1 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.324](../dev.md#sec-2.2.324) | T2T 混合风险 `w(1-w)(ds-dd)^2` 与最优共享步 `(1-w)ds+w dd`；split 缺省回退 ratio 保证 suffix 非空；opt-in fallback | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.325](../dev.md#sec-2.2.325) | 模态无关统一训练协议（P1+P3）：统一任务代数 + `ModalitySpec`/`TaskSpec`；JEPA/重建/跨模态/补全统一为 `(S,t,ω,q,a,ℓ,w,C,mode)`，任务内 masked mean 加权、z/obs 可加分解；U1–U10 有限代数；未实现/不改默认 | DEV | [UnifiedTaskProtocol.lean](../../lean-math/LeanMath/Reasoning/UnifiedTaskProtocol.lean) |
| [§2.2.326](../dev.md#sec-2.2.326) | rewrite 风险 `(u-y)^2` 对 decoder θ 导数 0、对 encoder u 导数 `2(u-y)`；stop-grad 边界保 decoder 先验 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.327](../dev.md#sec-2.2.327) | 适配器恒等 `z+0*z=z`、参数梯度 `2(z+wz-y)z`、标准损失对 w 导数 0；rewrite 梯度完全隔离 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.328](../dev.md#sec-2.2.328) | 主视图梯度 `2(z-ds)` 不受 rewrite 常数影响；标准损失对 adapter 参数导数 0；双 text_comp 目标集不相交 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
| [§2.2.329](../dev.md#sec-2.2.329) | SPT 无噪语义目标检查 + decoder 侧 fiber rectified flow（base=z* 固定、细节 fiber 从噪声流动、非塌缩惩罚、语义 stop-grad；图像 patch 残差/文本 `W^T(e_y-p_base)` hidden 残差）；Lean `SptDetailResidual.lean`；opt-in 默认关闭 | DEV | [SptDetailResidual.lean](../../lean-math/LeanMath/Reasoning/SptDetailResidual.lean) |
| [§2.2.330](../dev.md#sec-2.2.330) | 无提示词 I2T 辅助风险 `(x-a)^2+λ(x-b)^2`：导数 `2(x-a)+2λ(x-b)`、λ=0 退化 `2(x-a)`、最优解 `x*=(a+λb)/(1+λ)`、辅助非负；Lean L-I2T-NP-1..4 | DEV | [FourTaskComposition.lean](../../lean-math/LeanMath/Reasoning/FourTaskComposition.lean) |
