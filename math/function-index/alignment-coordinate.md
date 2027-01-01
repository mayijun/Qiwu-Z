# 语义对齐、坐标帧与源接口

> **关注问题**：跨模态对齐与坐标帧：教师 Gram/蒸馏、W_raw/CCA/Procrustes/规范帧、head 行空间、池化坐标分配、共用 Z 接口、源内容/必要性、源增益/加性路径、跨模态定帧与读出几何。
> **lean-math 对应**：[`LeanMath/InfoTheory/`](../../lean-math/LeanMath/InfoTheory) · [`LeanMath/Encoder/`](../../lean-math/LeanMath/Encoder)
> **相关实验方向**：[语义对齐、坐标帧与跨模态对应](../../docs/experiments/experiment-index/alignment-coordinate.md) · [Gauge、故障隔离与可靠性门控](../../docs/experiments/experiment-index/gauge-fault-isolation.md) · [Decoder 源消费、reader 与源条件通路](../../docs/experiments/experiment-index/decoder-source.md)
> **相关功能页**：[规范帧、故障隔离与可靠性门控](gauge-fault-isolation.md) · [Decoder、源消费、Flow Matching 与生成](decoder-flow.md) · [读出、探针、检索与文本输出头](readout-probe.md) · [损失目标、跨模态 CE、对比与蒸馏](loss-objective.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **115** 条（现行 10 / DEV 80 / 归档 24 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.17](../active.md#sec-2.2.17) | W3/W3b/W4 共同 Z 接口：解码器非干涉、共享逐位置预测、逐 token PSCO、有效统计与成本边界 | 现行 | [CrossPredictionRouting.lean][cpr] · [SharedZBoundary.lean](../../lean-math/LeanMath/Encoder/SharedZBoundary.lean) |
| [§2.2.17 C49](../active.md#sec-2.2.17-c49) | cross-prediction target query→source reader 路由：图像 img_from_txt、文本 txt_from_img | 现行 | [CrossPredictionRouting.lean][cpr] |
| [§2.2.19](../active.md#sec-2.2.19) | 教师 Gram 锚定跨模态对齐（TGA）：pooled Z 跨模态 Gram 回归冻结 SigLIP2 teacher Gram | 现行 | — |
| [§2.2.20](../active.md#sec-2.2.20) | 逐样本跨模态教师蒸馏（CPD/CPD-C）：无 bias 线性适配器 pooled Z→teacher pooler | 现行 | — |
| [§2.2.21](../active.md#sec-2.2.21) | 冻结教师记忆检索蒸馏（TMRD）：FIFO M=64 历史配对 pooled Z + 冻结 teacher | 现行 | — |
| [§2.2.23](../active.md#sec-2.2.23) | 线性等距前端投影（isoproj）：冻结 W（WᵀW=I）映射 teacher 特征到 hidden_dim | 现行 | — |
| [§2.2.30](../archive.md#sec-2.2.30) | 教师 pooler 全局 token：g=LN(R·t_pooler)；Z_sample=[g; z_content]，g 仅样本级 | 归档 | — |
| [§2.2.42](../archive.md#sec-2.2.42) | 教师可辨识性分层与 source-CE：固定候选集 margin、own/other/zero 码长差 | 归档 | — |
| [§2.2.92](../dev.md#sec-2.2.92) | 语义对齐的度量纪律与"无标签配对映射"证书：微平均＝先验加权、恒等坐标零迁移 | DEV | — |
| [§2.2.108](../dev.md#sec-2.2.108) | 语义对齐的两个独立通道：无标签 instance 容量门禁，与正交不变的二阶 RSA | DEV | — |
| [§2.2.110](../dev.md#sec-2.2.110) | 源通道是实例盲的通用通道：full≈mean、centered 只在被解蔽后有用、换图只值 0.001 nat | DEV | — |
| [§2.2.116](../dev.md#sec-2.2.116) | 逐 token 跨模态对应的测量口径：教师锚定软对应 + 区域弱真值校准 | DEV | — |
| [§2.2.117](../dev.md#sec-2.2.117) | 对称双侧锚 CE：共同边际固定点、逐样本平移规范自由与共享子空间的可测目标 | DEV | — |
|   [§2.2.118](../archive.md#sec-2.2.118)   |   校准复合概念锚：把配对线性接口折回冻结读出   |  归档  |   —   |
| [§2.2.127](../dev.md#sec-2.2.127) | C_xy/相对标架目标：谱不变性、秩上界与小 batch 样本复杂度 | DEV | — |
| [§2.2.132](../archive.md#sec-2.2.132) | 教师共享子空间非对称蒸馏（SSD）：文本分支是共享瓶颈；200 步 G1 未过、本配方停止调参 | 归档 | — |
| [§2.2.136](../dev.md#sec-2.2.136) | RMM/IGM 局部数据几何：模态内保真度可测，跨模态局部对应未通过 null | DEV | — |
| [§2.2.137](../dev.md#sec-2.2.137) | 余弦目标的私有内容代价与读出的零空间：判别项必须落在评测 Z 上 | DEV | [ReadoutAbsorption.lean](../../lean-math/LeanMath/Encoder/ReadoutAbsorption.lean) |
| [§2.2.140](../dev.md#sec-2.2.140) | 配对交叉矩 FIFO、逐 ckpt 帧校准与 Z-only 判别头 | DEV | — |
| [§2.2.140.2](../dev.md#sec-2.2.140.2) | 同 caption 反事实验证（SCCV）：先验不可满足的源使用目标 | DEV | — |
| [§2.2.143](../dev.md#sec-2.2.143) | 源内容增益的接口门禁：整体增益不改排序，加性内容必须先超过偏置差 | DEV | — |
| [§2.2.144](../dev.md#sec-2.2.144) | 加性内容路径：值域上界、β 门槛与"绕过而非修复"的边界 | DEV·默认关闭 | — |
|   [§2.2.150](../archive.md#sec-2.2.150)   |   联合臂：池化侧塔旁路 + 教师共享目标   |  归档  |   —   |
| [§2.2.151](../dev.md#sec-2.2.151) | 线性互协方差秩上限：`effect_rank=1` 的能与不能 | DEV | — |
| [§2.2.152](../dev.md#sec-2.2.152) | 文本塔协议不一致会定向衰减跨模态方向 | DEV | — |
| [§2.2.153](../dev.md#sec-2.2.153) | 跨模态定帧：线性可解码上限、帧不变与 raw cosine 的非不变性 | DEV | — |
| [§2.2.154](../dev.md#sec-2.2.154) | 学习式 pooled 帧：最小二乘最优、严格改进与塌缩次优 | DEV | — |
| [§2.2.156](../archive.md#sec-2.2.156) | 教师锚定流式帧：目标替换、帧分分解与在线 buffer | 归档 | — |
| [§2.2.157](../dev.md#sec-2.2.157) | pooled Z 的锥几何：均值把余弦动态范围压掉 σ²/(a²+σ²) | DEV | — |
| [§2.2.158](../dev.md#sec-2.2.158) | 身份丢失在 head+core，不在 frontend：教师度量逐层归因 | DEV | — |
| [§2.2.159](../dev.md#sec-2.2.159) | 关系度量蒸馏：用教师的相对几何给 Z 装度量 | DEV | — |
| [§2.2.161](../dev.md#sec-2.2.161) | 共同帧的缺口：把"定帧"变成一个可证伪的量 | DEV | — |
| [§2.2.162](../dev.md#sec-2.2.162) | Gram 匹配对准“读出天花板”：归一化 Gram 最优解=教师 top-d 子空间 | DEV | — |
| [§2.2.163](../dev.md#sec-2.2.163) | 池化侧坐标分配：加性旁路是 gauge、只有降秩投影是约束 | DEV | [PooledSubspaceSplit.lean](../../lean-math/LeanMath/InfoTheory/PooledSubspaceSplit.lean) |
| [§2.2.164](../dev.md#sec-2.2.164) | 逐模态 Gram 匹配定不住跨模态块：联合 Gram 的必要性与规范自由度 | DEV | — |
| [§2.2.166](../dev.md#sec-2.2.166) | 关系队列的陈旧偏差：损失误差被行漂移线性控制 | DEV | — |
| [§2.2.167](../dev.md#sec-2.2.167) | 联合 Gram 的权重分配：配对项在均匀平均里只占 \(1/n\) | DEV | — |
| [§2.2.169](../dev.md#sec-2.2.169) | 共享适配器定住 gauge：外部教师目标下"一个 W"迫使两模态同一帧 | DEV | — |
| [§2.2.171](../archive.md#sec-2.2.171) | 语义锚定块：把 gauge 做成结构 | 归档 | — |
| [§2.2.173](../dev.md#sec-2.2.173) | CCA 共享帧：把“对齐”定义为同一坐标 | DEV | [CCAGaugeInvariance.lean](../../lean-math/LeanMath/InfoTheory/CCAGaugeInvariance.lean) |
| [§2.2.174](../dev.md#sec-2.2.174) | 池化蒸馏：用逐 token 稠密目标学“定帧” | DEV | — |
| [§2.2.175](../dev.md#sec-2.2.175) | 岭白化帧 λ、教师锚定与 Z 秩：λ 一阶旋钮，瓶颈 256 维 | DEV | — |
| [§2.2.178](../archive.md#sec-2.2.178) | 池化全宽 skip：把前端已有的对齐结构上保住 | 归档 | [PooledSkipNoLoss.lean](../../lean-math/LeanMath/InfoTheory/PooledSkipNoLoss.lean) |
| [§2.2.179](../archive.md#sec-2.2.179) | 规范坐标蒸馏：把 16k 行标定的共享坐标蒸馏进 z | 归档 | [CanonicalHeadRank.lean][chr] |
| [§2.2.182](../dev.md#sec-2.2.182) | 帧保持的 head 初始化：1024→256 投影把规范子空间保住 | DEV | — |
| [§2.2.185](../dev.md#sec-2.2.185) | 规范坐标目标来源：教师语义空间取代 masked-mean，及 core 各向异性损失 | DEV | — |
| [§2.2.186](../dev.md#sec-2.2.186) | 规范帧作为 \(Z\) 的固定坐标接口：可读充要条件、core 隔离、池化交换与漂移前提 | DEV | [CanonicalHeadRank.lean][chr] |
| [§2.2.199](../dev.md#sec-2.2.199) | 内容坐标帧：QR 只保子空间、W_raw 才保跨模态坐标语义 | DEV | [CoordinateFrameAlignment.lean](../../lean-math/LeanMath/InfoTheory/CoordinateFrameAlignment.lean) |
| [§2.2.200](../dev.md#sec-2.2.200) | 保护内容坐标的训练期不变性：冻结保护 head 行/bias | DEV | [ProtectedHeadFreeze.lean](../../lean-math/LeanMath/InfoTheory/ProtectedHeadFreeze.lean) |
| [§2.2.202](../dev.md#sec-2.2.202) | 自适应坐标帧：绑定均值、在线 ridge/CCA、可学习子空间与对偶软保护 | DEV | [AdaptiveCoordinateFrame.lean](../../lean-math/LeanMath/InfoTheory/AdaptiveCoordinateFrame.lean) |
| [§2.2.207](../dev.md#sec-2.2.207) | 保护读出子空间的更新解耦：梯度投影 + 优化器后仿射回缩 | DEV | [ProtectedSubspaceUpdate.lean](../../lean-math/LeanMath/InfoTheory/ProtectedSubspaceUpdate.lean) |
| [§2.2.210](../dev.md#sec-2.2.210) | W_raw 保护读出与坐标旋转同步：q→qR、C/c 迁移、P 不变条件 | DEV | [CoordinateSyncRotation.lean](../../lean-math/LeanMath/InfoTheory/CoordinateSyncRotation.lean) |
| [§2.2.215](../archive.md#sec-2.2.215) | 实例内容对照绑定 ICB：无坐标帧的实例级 token 内容监督 | 归档 | [InstanceContentBinding.lean][icb] |
| [§2.2.220](../dev.md#sec-2.2.220) | 显式子空间 / 全局 token 拆分（B3，Lean 负结果） | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.219](../dev.md#sec-2.2.219) | 正目标 margin 平方铰链 ICB 目标（D） | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.218](../dev.md#sec-2.2.218) | 全局均值能量势垒损失（B2） | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.217](../dev.md#sec-2.2.217) | Z 输出端结构性因果 running-mean 去共模（B1） | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.221](../dev.md#sec-2.2.221) | Decoder message 源内容线（C，max-pool 内容线与凸组合预算） | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.222](../dev.md#sec-2.2.222) | Z 输出端因果 running-mean 去共模：W 滞后界与 W=50（C669 semantic_fail） | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.223](../dev.md#sec-2.2.223) | Token 级样本特异诊断：能量正交分解、pooled 盲区与层间定位（草案未训练） | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.224](../dev.md#sec-2.2.224) | 样本间内容绑定（ICB）：全局中心化均值—残差双通道（草案未训练） | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.225](../dev.md#sec-2.2.225) | Head/core 输出接口均值—残差因子化与配对内容门禁（草案未训练） | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.226](../dev.md#sec-2.2.226) | Raw token-mean teacher-anchor regression（RTA）：raw mean 回归教师 g；C675 G1–G4 FAIL | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.256](../archive.md#sec-2.2.256) | PSA 可预测子空间对齐（CCA 投影 P_m）；C785 G1 PASS、G2 pr_img FAIL | 归档 | [PredictableSubspaceTarget.lean](../../lean-math/LeanMath/InfoTheory/PredictableSubspaceTarget.lean) |
| [§2.2.227](../dev.md#sec-2.2.227) | 语义注意力池化均值通道 + 均值—残差因子化（SAP）：注意力池化 token 替换旧均值通道 | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.243](../dev.md#sec-2.2.243) | semantic-pool 输出端因果去共模：平移恒等式、RTA 梯度分离、残余均值能量上界 | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.228](../dev.md#sec-2.2.228) | 当前损失对称性与不可辨识性：共模平移、逐模态正交/尺度、RTA 均值—中心化分解 | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.229](../dev.md#sec-2.2.229) | SAP 单查询池化可辨识性边界：线性 head 等价 value projection、秩/非线性/query 约束与端到端分离 | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.230](../dev.md#sec-2.2.230) | 语义通道梯度稀释与污染：1/L、共同模梯度、共同平移不变条件与下一臂候选 | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.231](../dev.md#sec-2.2.231) | C679/C680 数学补充：seed×treatment 不可辨识、线性可读性与优化增益分离、残差投影几何 | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.232](../dev.md#sec-2.2.232) | C679/C680 step-level 重分析：延迟相变、固定 2-epoch 右删失与决策边界 | DEV | [InstanceContentBinding.lean][icb] |
| [§2.2.259](../archive.md#sec-2.2.259) | WC-RTA 教师 CCA 分级加权；C791 PASS，端到端/诊断未默认化 | 归档 | [WeightedCanonicalTarget.lean](../../lean-math/LeanMath/InfoTheory/WeightedCanonicalTarget.lean) |
| [§2.2.260](../dev.md#sec-2.2.260) | 可预测语义目标可辨识性边界：同纤维 pair margin=0；Lean 过；未实现 | DEV | [PredictabilityTarget.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityTarget.lean) |
| [§3.1](../active.md#sec-3.1) | 从共享性假设到硬对齐 | 现行 | — |
| [§3.2](../active.md#sec-3.2) | 编译器/解释器与交叉掩码（plan P6） | 现行 | — |
| [§3.25](../dev.md#sec-3.25) | 源 Z 可分特异信息审计：词 presence AUC 0.60、图像间方差 29.3%，caption MRR 近 null | DEV | — |
| [§3.25.2](../dev.md#sec-3.25.2) | 设计影响：先做能读出词级信号的读出器，不继续换条件编码 | DEV | — |
| [§2.2.261](../dev.md#sec-2.2.261) | 可预测性目标与 pair margin 度量边界：pair margin 非门；改 R²(μ)/edited-token 主门 | DEV | — |
| [§2.2.262](../archive.md#sec-2.2.262) | PG-JS/PG-FCL/PG-DO 大纲；C813 全负，停止调参 | 归档 | P1/P2/P3 脊柱：[PredictabilityGradedJoint.lean][pjg]；PG-FCL 代数：[FiberConditionalLikelihood.lean][fcl] |
| [§2.2.263](../archive.md#sec-2.2.263) | 可预测性权重脊柱有限代数；Lean 9 定理；不证收敛/未实现 | 归档 | [PredictabilityGradedJoint.lean][pjg] |
| [§2.2.264](../archive.md#sec-2.2.264) | PG-FCL fiber 条件蒸馏：KL/CE 非负、K=2 闭式与梯度；Lean 15 定理 | 归档 | [FiberConditionalLikelihood.lean][fcl] |
| [§2.2.265](../archive.md#sec-2.2.265) | 上下文条件化 fiber（CG-RC/CG-FCL-C/CG-MCE）；Lean 10；C817 全负 | 归档 | [ContextConditionalFiber.lean](../../lean-math/LeanMath/InfoTheory/ContextConditionalFiber.lean) |
| [§2.2.266](../dev.md#sec-2.2.266) | CG-MCE-M 嵌套掩码上下文 token 软蒸馏；Lean 过；opt-in 默认关，未授权训练 | DEV | [MaskedTokenConditionalCE.lean](../../lean-math/LeanMath/InfoTheory/MaskedTokenConditionalCE.lean) |
| [§2.2.267](../archive.md#sec-2.2.267) | PGCT 三分量正交分解+连续分级权重；Lean 24 定理；K/H/T 候选；未实现 | 归档 | [PredictabilityDecomposedTarget.lean][pdt]（24 定理；不证估计/泛化/收益） |
| [§2.2.268](../dev.md#sec-2.2.268) | NFM-Z token 均值通道+零和残差；Lean 14；C825 100 步 G0/G1 PASS、G2 FAIL | DEV | [NormalizedMeanResidual.lean](../../lean-math/LeanMath/InfoTheory/NormalizedMeanResidual.lean) |
| [§2.2.269](../archive.md#sec-2.2.269) | QCD-S query/self 读零和残差、source 读完整 m+r；Lean 9；C827/C829 FAIL | 归档 | [CenteredDecoderSourceDecoupling.lean][cdsd] |
| [§2.2.270](../archive.md#sec-2.2.270) | zoc 与 QCD-S 复合边界；Lean 9；C829 200/300 步 G2 FAIL | 归档 | [CenteredDecoderSourceDecoupling.lean][cdsd] |
| [§2.2.271](../dev.md#sec-2.2.271) | TGC-RTA 训练期窗口居中；Lean 4；C833/C834 300 步 G2/G3 PASS；默认启用 | DEV·默认 | [TargetGaugeCentering.lean](../../lean-math/LeanMath/InfoTheory/TargetGaugeCentering.lean) |
| [§2.2.272](../archive.md#sec-2.2.272) | PGCT 候选 K 探针 C836：rest64 与 q_sum 门 FAIL；停止 | 归档 | 复用 §2.2.267 |
| [§2.2.273](../archive.md#sec-2.2.273) | C837 四分量正交分解；Lean 共 27 条；holdout 主门全 PASS；未实现 | 归档 | [PredictabilityDecomposedTarget.lean][pdt] |
| [§2.2.274](../archive.md#sec-2.2.274) | masked-view 同模态上下文与增量增益恒等式；Lean 28 条；C838 独立 train 全门 PASS | 归档 | — |
| [§2.2.275](../archive.md#sec-2.2.275) | PGCT 单目标修正；Lean 44 条；opt-in 默认 weight=0；C842/C844 G2 FAIL 停止 | 归档 | [PredictabilityDecomposedTarget.lean][pdt] |
| [§2.2.276](../archive.md#sec-2.2.276) | PGCT 迹归一化 W̃=dW/tr(W)；C844 G3 PASS、G2 语义 FAIL，尺度假设证伪 | 归档 | [PredictabilityDecomposedTarget.lean][pdt] |
| [§2.2.277](../archive.md#sec-2.2.277) | OOD-PGCT 共享/私有双通道；Lean 7 条共 51；C846 G1 共享语义 .173 FAIL，保留 μ_pr | 归档 | [PredictabilityDecomposedTarget.lean][pdt] |
| [§2.2.278](../archive.md#sec-2.2.278) | BL-TCA 共享锚+私有 μ_pr；C847/C848 PASS；C849 100 步 G2/G3 FAIL 停止 | 归档 | [PredictabilityDecomposedTarget.lean][pdt] |
| [§2.2.279](../archive.md#sec-2.2.279) | OBDC 固定正交分块全 d 覆盖；Lean 共 72；C852 100 步 G2/G3 FAIL 停止 | 归档 | [PredictabilityDecomposedTarget.lean][pdt] |
| [§2.2.282](../archive.md#sec-2.2.282) | BSP-SAP 共享/私有双 query+head；Lean 共 101；C858 100 步 G2/G3 FAIL 停止 | 归档 | [PredictabilityDecomposedTarget.lean][pdt] |
| [§2.2.283](../archive.md#sec-2.2.283) | CAS-BSP 在线 OLS 私有标量；Lean 共 110；C860 100 步 G2/G3/source FAIL 停止 | 归档 | [PredictabilityDecomposedTarget.lean][pdt] |
| [§2.2.284](../archive.md#sec-2.2.284) | DC-BSP detached 校准+raw-space 私有损失；Lean 共 118；C863 G2 raw 差 .07pp FAIL | 归档 | [PredictabilityDecomposedTarget.lean][pdt] |
| <a id="sec-2.2.285"></a>[§2.2.285](../archive.md#sec-2.2.285) | OGC/ZOC+DC-BSP；Lean 共 144；C866 100 步 PASS、C869 200 步 G2/G3 FAIL | 归档 | [PredictabilityDecomposedTarget.lean][pdt]（新增 12 条共 144） |
| [§2.2.280](../archive.md#sec-2.2.280) | E-OBDC 等权欧氏；Lean 共 78；C854 100 步 G2 PASS、G3 shared +4.56% FAIL | 归档 | [PredictabilityDecomposedTarget.lean][pdt] |
| [§2.2.287](../archive.md#sec-2.2.287) | CORE-MS 核心均值语义残差；Lean 11 条；opt-in 默认关；C872 100 步 G2/G3 FAIL | 归档 | [CoreMeanSemanticResidual.lean](../../lean-math/LeanMath/InfoTheory/CoreMeanSemanticResidual.lean) |
| <a id="sec-2.2.288"></a>[§2.2.288](../archive.md#sec-2.2.288) | QLR-SAP query lr 解耦；Lean 5；C874 仅 G2 zeroattn FAIL 停止 | 归档 | [SemanticPoolQueryLR.lean](../../lean-math/LeanMath/Encoder/SemanticPoolQueryLR.lean) |
| <a id="sec-2.2.289"></a>[§2.2.289](../archive.md#sec-2.2.289) | RSRA reader 读零和残差 r、decoder/CE 读全 Z；Lean 9；C876 200 步 zeroattn FAIL | 归档 | [ReaderSourceResidual.lean](../../lean-math/LeanMath/Encoder/ReaderSourceResidual.lean) |
| <a id="sec-2.2.290"></a>[§2.2.290](../archive.md#sec-2.2.290) | DSVR 源值去均值；Lean 9；C878 G2/G3 FAIL | 归档 | [DecoderSourceValueResidual.lean](../../lean-math/LeanMath/Encoder/DecoderSourceValueResidual.lean) |
| <a id="sec-2.2.291"></a>[§2.2.291](../archive.md#sec-2.2.291) | DSKR 源键去均值；Lean 11；C880 G2 own CE FAIL | 归档 | [DecoderSourceKeyResidual.lean](../../lean-math/LeanMath/Encoder/DecoderSourceKeyResidual.lean) |
| <a id="sec-2.2.292"></a>[§2.2.292](../archive.md#sec-2.2.292) | LARM-SCA 逐头 gate 混合完整/残差 K；Lean 17；C881 G2 FAIL | 归档 | [DecoderSourceKeyMix.lean](../../lean-math/LeanMath/Encoder/DecoderSourceKeyMix.lean) |
| <a id="sec-2.2.293"></a>[§2.2.293](../archive.md#sec-2.2.293) | CAG-SM 门控消息幅度残差；Lean 30；C882 G2/G3 FAIL | 归档 | [DecoderSourceCosGate.lean](../../lean-math/LeanMath/Encoder/DecoderSourceCosGate.lean) |
| [§2.2.299](../dev.md#sec-2.2.299) | 几何无关 good-view 通用对齐（GGA）：单射渲染 + 共享 π 旋转唯一极小元 ⇒ 通道只差正交旋转；白化 frame + 配对强制定帧；未实现/未预注册 | DEV | [GeometryAgnosticViewAlignment.lean](../../lean-math/LeanMath/Encoder/GeometryAgnosticViewAlignment.lean) |
| [§2.2.300](../dev.md#sec-2.2.300) | GGA Phase 0：相对位姿/时间规范不变、变长视角置换等变聚合；共享 Z 同状态线性预测器退化为恒等/规范旋转；Lean 12 条；未实现 | DEV | [GeometryConditionedViewFusion.lean](../../lean-math/LeanMath/Encoder/GeometryConditionedViewFusion.lean) |
| [§2.2.307](../dev.md#sec-2.2.307) | 可预测性门控光斑对齐与噪声参考软收缩（PGSA-NRS）：门控/退火单调有界；门控对齐按共享/私有/不可预测分量加权且私有/不可预测扰动中立；噪声参考软收缩保语义/非坍缩/I-P 盲删反例；三通道梯度正交；Wiener 噪声份额与 MSE 对偶；L2 anchor readout 余弦不变；Lean 35 条；未实现/未预注册/不改默认 | DEV | [PredictabilityGatedSpotAlignment.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGatedSpotAlignment.lean)（35 条） |
| [§2.2.308](../dev.md#sec-2.2.308) | PGSA-NRS II：门控 Lipschitz/误差界与对齐损失敏感度；T 与 Q 重叠的语义损伤界；完整语义—残差能量分解与 λ 边界；同 T 渐缩复合有效强度与 n 次迭代非坍缩；双方向正交软收缩与配对视图语义差偏差；Lean 25 条 + 1 私有辅助；未实现/未预注册/不改默认 | DEV | [PredictabilityGatedSpotAlignmentRefinements.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGatedSpotAlignmentRefinements.lean)（25 条 + 1 私有辅助） |
| [§2.2.309](../dev.md#sec-2.2.309) | PGSA-NRS III：EMA 权重/Kish 有效样本量；岭自由度上界与自由度校正 R² 保守门控、held-out 双门取小；归一化噪声份额与权重上界；相对起点退火与 resume 饱和反例；回应 E015 pilot_fail_stop；Lean 32 条 + 1 私有辅助；未实现/未预注册/不改默认 | DEV | [PredictabilityGatedSpotAlignmentScaleCorrections.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGatedSpotAlignmentScaleCorrections.lean)（32 条 + 1 私有辅助） |
| [§2.2.310](../dev.md#sec-2.2.310) | PGSA-NRS IV：分辨率改为内生有效度量 $\mathbf G_\theta=\Lambda_\theta^{-1}$（谱界/迹归一/学习目标）；静态候选仅诊断；G-正交/门控/decoder 拉回 + Lean D1–D10；学习头未实现、不改默认 | DEV | [PredictabilityGatedSpotAlignmentMetric.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGatedSpotAlignmentMetric.lean) |
| [§2.2.311](../dev.md#sec-2.2.311) | PGSA-NRS→SPT 接口：角色涌现、`OnlineStats`、连续软调制、五项损失竞争、可注入 $\mathbf G_\theta$ 精度算子、相对噪声；$\mathbf G_\theta=I$ 退化/fail-closed；旧 GateBundle/三路 router 仅 opt-in 消融、不预分角色、不要求 MoE；目标接口/损失定义与 Lean S1–S8 已补、代码已 opt-in 实现（旧三路仅消融） | DEV | [PgsaNrsSptInterface.lean](../../lean-math/LeanMath/Reasoning/PgsaNrsSptInterface.lean) |
| [§2.2.324](../dev.md#sec-2.2.324) | LN 中心化与激活邻接归一化的宽度、信息代价：`LN=RMSN∘P_d`、中心化投影破坏一般正交帧协变（与标量 gain RMSNorm 协变对照）、有限宽度障碍；Lean 草稿已验证（无占位证明），未实现/未预注册 | DEV | [NormalizationWidthBounds.lean](../../lean-math/scratch/NormalizationWidthBounds.lean) |
| [§2.2.332](../dev.md#sec-2.2.332) | 共享语义读出 style/meta 反事实不变性（SMI）：`q=SemPool(Z_T)` 同图配对对齐、stop-grad/EMA 锚点、正交残差惩罚与正尺度不变、detail 配对排除、无硬子空间/router/mask；Lean `StyleMetaInvariance.lean` L-SMI-1..11；已实现 opt-in 默认 0 + CPU 测试（14 项）+ E063 真实数据 GPU 100 步 screen（G2 主端点 pass、G3 detail/检索守卫 fail，`screen_fail_guards_or_smi_degraded`，不默认化）；几何修复（参考锚点/分离 hinge/SAP 信任域，L-SMI-12..15）已证明未实现/未预注册 | DEV | [StyleMetaInvariance.lean](../../lean-math/LeanMath/Reasoning/StyleMetaInvariance.lean) |
| [§3.27](../active.md#sec-3.27) | 外部训练动力学参考（arXiv:2510.06954）对现行对齐契约的边界影响（评估）：目标仍由数据条件可预测性 $\mu_{t\mid i}$ 定义，实现帧/方向是学习结果；不改默认/门禁 | 现行 | — |
| [§2.2.344](../dev.md#sec-2.2.344) | 论文 arXiv:2510.06954 待推导命题 D-1..D-7：**D-1 代数部分已 Lean 验证**（`SymmetricInitGradient.lean`：固定点 fderiv 不变、反不变方向导数 0、等距下梯度固定/一步 GD 保持 Fix(T)、偶损失原点梯度 0、非恒等固定子空间为真子空间）；D-1(a) 默认主干对称群审计完成（MLP 隐层置换、attention/reader/SourceCrossAttention 头置换、每头 QK/V–out 正交 head-dim 规范 O(h_dim)（含同步符号）、LowRankJLHead O(r) 规范；tiny 全前向核对）；D-1(b) 局部推导+Lean 方向证书/二次反例（§7）与一般 Hessian 交换/反不变块 Lean（§8）与一般 Hessian 交换/反不变块 Lean（§8）与 D-1(c)、D-2 gauge/目标方向、D-3 对齐损失/内容非蕴含、D-4 QK rank collapse 与 Z PR 对象差异、D-5 AdamW 时间尺度分离、D-6 有限样本目标可辨识性、D-7 B=1 随机梯度仍未形式化；未实现/不改默认 | DEV | [SymmetricInitGradient.lean](../../lean-math/LeanMath/InfoTheory/SymmetricInitGradient.lean) |

[pdt]: ../../lean-math/LeanMath/InfoTheory/PredictabilityDecomposedTarget.lean
[icb]: ../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean
[pjg]: ../../lean-math/LeanMath/InfoTheory/PredictabilityGradedJoint.lean
[fcl]: ../../lean-math/LeanMath/InfoTheory/FiberConditionalLikelihood.lean
[cpr]: ../../lean-math/LeanMath/Encoder/CrossPredictionRouting.lean
[cdsd]: ../../lean-math/LeanMath/InfoTheory/CenteredDecoderSourceDecoupling.lean
[chr]: ../../lean-math/LeanMath/InfoTheory/CanonicalHeadRank.lean
