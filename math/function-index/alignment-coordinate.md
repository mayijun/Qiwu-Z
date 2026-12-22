# 语义对齐、坐标帧与源接口

> **关注问题**：跨模态对齐与坐标帧：教师 Gram/蒸馏、W_raw/CCA/Procrustes/规范帧、head 行空间、池化坐标分配、共用 Z 接口、源内容/必要性、源增益/加性路径、跨模态定帧与读出几何。
> **lean-math 对应**：[`LeanMath/InfoTheory/`](../../lean-math/LeanMath/InfoTheory) · [`LeanMath/Encoder/`](../../lean-math/LeanMath/Encoder)
> **相关实验方向**：[语义对齐、坐标帧与跨模态对应](../../docs/experiments/experiment-index/alignment-coordinate.md) · [Gauge、故障隔离与可靠性门控](../../docs/experiments/experiment-index/gauge-fault-isolation.md) · [Decoder 源消费、reader 与源条件通路](../../docs/experiments/experiment-index/decoder-source.md)
> **相关功能页**：[规范帧、故障隔离与可靠性门控](gauge-fault-isolation.md) · [Decoder、源消费、Flow Matching 与生成](decoder-flow.md) · [读出、探针、检索与文本输出头](readout-probe.md) · [损失目标、跨模态 CE、对比与蒸馏](loss-objective.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **65** 条（现行 9 / DEV 55 / 归档 1 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.17](../active.md#sec-2.2.17) | W3/W3b/W4 共同 Z 接口：解码器非干涉、共享逐位置预测、target-query valid、逐 token PSCO、有效统计与成本边界（主要路径已实施… | 现行 | [CrossPredictionRouting.lean](../../lean-math/LeanMath/Encoder/CrossPredictionRouting.lean) · [SharedZBoundary.lean](../../lean-math/LeanMath/Encoder/SharedZBoundary.lean) |
| [§2.2.17 C49](../active.md#sec-2.2.17-c49) | cross-prediction 的 target query→source reader 路由更正：图像走 img_from_txt、文本走 txt_from_img… | 现行 | [CrossPredictionRouting.lean](../../lean-math/LeanMath/Encoder/CrossPredictionRouting.lean) |
| [§2.2.19](../active.md#sec-2.2.19) | 教师 Gram 锚定跨模态对齐（TGA）：当前 rank-local 窗口的学生 pooled Z 跨模态 Gram 回归冻结 SigLIP2 teacher Gram… | 现行 | — |
| [§2.2.20](../active.md#sec-2.2.20) | 逐样本跨模态教师蒸馏（CPD/CPD-C）：无 bias 线性适配器把 pooled Z 映射到配对 teacher pooler；B=1 逐样本… | 现行 | — |
| [§2.2.21](../active.md#sec-2.2.21) | 冻结教师记忆检索蒸馏（TMRD）：FIFO M=64 保存历史配对学生 pooled Z + 冻结 SigLIP2 teacher… | 现行 | — |
| [§2.2.23](../active.md#sec-2.2.23) | 线性等距前端投影（isoproj）：共享冻结 W（WᵀW=I）把 SigLIP teacher 特征等距映射到 hidden_dim，保教师内积/跨模态 Gram | 现行 | — |
| [§2.2.30](../active.md#sec-2.2.30) | 教师 pooler 全局 token：g=LN(R·t_pooler)，R 固定 JL 投影；Z_sample=[g; z_content]，g 只服务样本级对比/探针… | 现行 | — |
| [§2.2.42](../archive.md#sec-2.2.42) | 教师可辨识性分层与 source-CE：固定候选集 margin、own/other/zero 条件码长差；不是 CMI 或语义负例证明 | 归档 | — |
| [§2.2.92](../dev.md#sec-2.2.92) | 语义对齐的度量纪律与"无标签配对映射"证书：微平均＝先验加权、恒等坐标零迁移 | DEV | — |
| [§2.2.108](../dev.md#sec-2.2.108) | 语义对齐的两个独立通道：无标签 instance 容量门禁，与正交不变的二阶 RSA | DEV | — |
| [§2.2.110](../dev.md#sec-2.2.110) | 源通道是实例盲的通用通道：full≈mean、centered 只在被解蔽后有用、换图只值 0.001 nat | DEV | — |
| [§2.2.116](../dev.md#sec-2.2.116) | 逐 token 跨模态对应的测量口径：教师锚定软对应 + 区域弱真值校准 | DEV | — |
| [§2.2.117](../dev.md#sec-2.2.117) | 对称双侧锚 CE：共同边际固定点、逐样本平移规范自由与共享子空间的可测目标 | DEV | — |
| [§2.2.118](../dev.md#sec-2.2.118) | 校准复合概念锚：把配对线性接口折回冻结读出 | DEV | — |
| [§2.2.127](../dev.md#sec-2.2.127) | C_xy/相对标架目标：谱不变性、秩上界与小 batch 样本复杂度 | DEV | — |
| [§2.2.132](../dev.md#sec-2.2.132) | 教师共享子空间的非对称蒸馏（SSD）：文本分支是共享内容的瓶颈；机制已实现，首个有效 200 步 G1 未过、本配方停止调参 | DEV | — |
| [§2.2.136](../dev.md#sec-2.2.136) | RMM/IGM 局部数据几何：模态内保真度可测，跨模态局部对应未通过 null | DEV | — |
| [§2.2.137](../dev.md#sec-2.2.137) | 余弦目标的私有内容代价与读出的零空间：判别项必须落在评测 Z 上 | DEV | [ReadoutAbsorption.lean](../../lean-math/LeanMath/Encoder/ReadoutAbsorption.lean) |
| [§2.2.140](../dev.md#sec-2.2.140) | 配对交叉矩 FIFO、逐 ckpt 帧校准与 Z-only 判别头 | DEV | — |
| [§2.2.140.2](../dev.md#sec-2.2.140.2) | 同 caption 反事实验证（SCCV）：先验不可满足的源使用目标 | DEV | — |
| [§2.2.143](../dev.md#sec-2.2.143) | 源内容增益的接口门禁：整体增益不改排序，加性内容必须先超过偏置差 | DEV | — |
| [§2.2.144](../dev.md#sec-2.2.144) | 加性内容路径：值域上界、β 门槛与"绕过而非修复"的边界 | DEV·默认关闭 | — |
| [§2.2.150](../dev.md#sec-2.2.150) | 联合臂：池化侧塔旁路 + 教师共享目标 | DEV | — |
| [§2.2.151](../dev.md#sec-2.2.151) | 线性互协方差的秩上限：`effect_rank=1` 能说明什么、不能说明什么 | DEV | — |
| [§2.2.152](../dev.md#sec-2.2.152) | 文本塔协议不一致会定向衰减跨模态方向 | DEV | — |
| [§2.2.153](../dev.md#sec-2.2.153) | 跨模态定帧：线性可解码上限、帧不变与 raw cosine 的非不变性 | DEV | — |
| [§2.2.154](../dev.md#sec-2.2.154) | 学习式 pooled 帧：最小二乘最优、严格改进与塌缩次优 | DEV | — |
| [§2.2.156](../dev.md#sec-2.2.156) | 教师锚定流式帧：目标替换、帧分分解与在线 buffer | DEV | — |
| [§2.2.157](../dev.md#sec-2.2.157) | pooled Z 的锥几何：均值把余弦动态范围压掉 σ²/(a²+σ²) | DEV | — |
| [§2.2.158](../dev.md#sec-2.2.158) | 身份在 head+core 里丢，不在 frontend：教师度量下的逐层归因 | DEV | — |
| [§2.2.159](../dev.md#sec-2.2.159) | 关系度量蒸馏：用教师的相对几何给 Z 装度量 | DEV | — |
| [§2.2.161](../dev.md#sec-2.2.161) | 共同帧的缺口：把"定帧"变成一个可证伪的量 | DEV | — |
| [§2.2.162](../dev.md#sec-2.2.162) | 为什么 Gram 匹配对准的是"读出天花板"：归一化 Gram 的最优解 = 教师 top-d 子空间 | DEV | — |
| [§2.2.163](../dev.md#sec-2.2.163) | 池化侧坐标分配：加性旁路是 gauge、只有降秩投影是约束 | DEV | [PooledSubspaceSplit.lean](../../lean-math/LeanMath/InfoTheory/PooledSubspaceSplit.lean) |
| [§2.2.164](../dev.md#sec-2.2.164) | 逐模态 Gram 匹配定不住跨模态块：联合 Gram 的必要性与规范自由度 | DEV | — |
| [§2.2.166](../dev.md#sec-2.2.166) | 关系队列的陈旧偏差：损失误差被行漂移线性控制 | DEV | — |
| [§2.2.167](../dev.md#sec-2.2.167) | 联合 Gram 的权重分配：配对项在均匀平均里只占 \(1/n\) | DEV | — |
| [§2.2.169](../dev.md#sec-2.2.169) | 共享适配器定住 gauge：外部教师目标下"一个 W"迫使两模态同一帧 | DEV | — |
| [§2.2.171](../dev.md#sec-2.2.171) | 语义锚定块：把 gauge 做成结构 | DEV | — |
| [§2.2.173](../dev.md#sec-2.2.173) | CCA 共享帧：把“对齐”定义为同一坐标 | DEV | [CCAGaugeInvariance.lean](../../lean-math/LeanMath/InfoTheory/CCAGaugeInvariance.lean) |
| [§2.2.174](../dev.md#sec-2.2.174) | 池化蒸馏：用逐 token 稠密目标学“定帧” | DEV | — |
| [§2.2.175](../dev.md#sec-2.2.175) | 岭白化帧的 λ、教师锚定与 Z 的秩：λ 是一阶旋钮，瓶颈是 256 维 | DEV | — |
| [§2.2.178](../dev.md#sec-2.2.178) | 池化全宽 skip：把前端已有的对齐结构上保住 | DEV | [PooledSkipNoLoss.lean](../../lean-math/LeanMath/InfoTheory/PooledSkipNoLoss.lean) |
| [§2.2.179](../dev.md#sec-2.2.179) | 规范坐标蒸馏：把 16k 行标定的共享坐标蒸馏进 z | DEV | [CanonicalHeadRank.lean](../../lean-math/LeanMath/InfoTheory/CanonicalHeadRank.lean) |
| [§2.2.182](../dev.md#sec-2.2.182) | 帧保持的 head 初始化：1024→256 投影把规范子空间保住 | DEV | — |
| [§2.2.185](../dev.md#sec-2.2.185) | 规范坐标的目标来源：教师语义空间取代前端 masked-mean，以及 core 的各向异性损失 | DEV | — |
| [§2.2.186](../dev.md#sec-2.2.186) | 规范帧作为 \(Z\) 的固定坐标接口：可读充要条件、core 隔离、池化交换与漂移前提 | DEV | [CanonicalHeadRank.lean](../../lean-math/LeanMath/InfoTheory/CanonicalHeadRank.lean) |
| [§2.2.199](../dev.md#sec-2.2.199) | 内容坐标帧：QR 只保子空间、W_raw 才保跨模态坐标语义 | DEV | [CoordinateFrameAlignment.lean](../../lean-math/LeanMath/InfoTheory/CoordinateFrameAlignment.lean) |
| [§2.2.200](../dev.md#sec-2.2.200) | 保护内容坐标的训练期不变性：冻结保护 head 行/bias | DEV | [ProtectedHeadFreeze.lean](../../lean-math/LeanMath/InfoTheory/ProtectedHeadFreeze.lean) |
| [§2.2.202](../dev.md#sec-2.2.202) | 自适应坐标帧：绑定均值、在线 ridge/CCA、可学习子空间与对偶软保护 | DEV | [AdaptiveCoordinateFrame.lean](../../lean-math/LeanMath/InfoTheory/AdaptiveCoordinateFrame.lean) |
| [§2.2.207](../dev.md#sec-2.2.207) | 保护读出子空间的更新解耦：梯度投影 + 优化器后仿射回缩 | DEV | [ProtectedSubspaceUpdate.lean](../../lean-math/LeanMath/InfoTheory/ProtectedSubspaceUpdate.lean) |
| [§2.2.210](../dev.md#sec-2.2.210) | W_raw 保护读出与坐标旋转同步：q→qR、C/c 迁移、P 不变条件 | DEV | [CoordinateSyncRotation.lean](../../lean-math/LeanMath/InfoTheory/CoordinateSyncRotation.lean) |
| [§2.2.215](../dev.md#sec-2.2.215) | 实例内容对照绑定 ICB：无坐标帧的实例级 token 内容监督 | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.220](../dev.md#sec-2.2.220) | 显式子空间 / 全局 token 拆分（B3，Lean 负结果） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.219](../dev.md#sec-2.2.219) | 正目标 margin 平方铰链 ICB 目标（D） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.218](../dev.md#sec-2.2.218) | 全局均值能量势垒损失（B2） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.217](../dev.md#sec-2.2.217) | Z 输出端结构性因果 running-mean 去共模（B1） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.221](../dev.md#sec-2.2.221) | Decoder message 源内容线（C，max-pool 内容线与凸组合预算） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.222](../dev.md#sec-2.2.222) | Z 输出端结构性因果 running-mean 去共模 W 滞后界与 W=50 双臂（C669 `semantic_fail`） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.223](../dev.md#sec-2.2.223) | Token 级样本特异信息诊断：能量正交分解、pooled 盲区与层间定位（草案，未实现/未训练） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.224](../dev.md#sec-2.2.224) | 样本间内容绑定（ICB）：全局中心化均值—残差双通道公式（草案，未实现/未训练） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.225](../dev.md#sec-2.2.225) | Head/core 输出接口的均值—残差因子化与配对内容门禁（草案，未实现/未训练） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.226](../dev.md#sec-2.2.226) | Raw token-mean teacher-anchor regression（RTA）：直接约束 raw mean 的教师 g 回归（C675 `negative_or_mechanical_fail`：ctrl RTA loss↓但主要拟合教师共模方向、G1–G4 FAIL） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.256](../dev.md#sec-2.2.256) | 可预测子空间对齐（PSA）：把 RTA 目标限制到固定教师 CCA 共享投影 `P_m=Q_mQ_mᵀ`，private 残差不进损失/梯度；C785 端到端 G1 shared PASS、G2 `pr_img` 护栏 FAIL（`.897/.896<.90`），不转默认 | DEV | [PredictableSubspaceTarget.lean](../../lean-math/LeanMath/InfoTheory/PredictableSubspaceTarget.lean) |
| [§2.2.227](../dev.md#sec-2.2.227) | Semantic attention-pooled mean channel + mean–residual factorization（SAP）：冻结塔 hidden 可学习注意力池化语义 token 替换旧样本均值通道（C676 候选） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.243](../dev.md#sec-2.2.243) | semantic-pool 输出端因果去共模：因子化平移恒等式、RTA 梯度分离、残余均值能量占比上界与 C746 候选 | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.228](../dev.md#sec-2.2.228) | 当前损失的对称性与不可辨识性：共模平移、逐模态正交/尺度、RTA 均值—中心化分解与 raw cos witness（只读理论边界） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.229](../dev.md#sec-2.2.229) | SAP 单查询池化的可辨识性边界：线性 head 等价 value projection、秩/非线性/query 约束、本地代理与端到端分离（只读理论边界） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.230](../dev.md#sec-2.2.230) | 语义通道的梯度稀释与污染：1/L、共同模梯度、共同平移不变条件与下一臂候选（只读理论边界） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.231](../dev.md#sec-2.2.231) | C679/C680 后的数学补充：seed×treatment 不可辨识、线性可读性与优化增益的规范分离、残差投影几何（只读理论边界） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.232](../dev.md#sec-2.2.232) | C679/C680 step-level 只读重分析：延迟相变、固定 2-epoch 右删失与决策边界（只读证据） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.259](../dev.md#sec-2.2.259) | 加权典型坐标对齐（WC-RTA）：按教师 CCA 相关性 `ρ`/`ρ²` 分级加权 canonical 目标；C790 readout + C791 教师固定基探针 `teacher_fixed_soft_pass`，C793 端到端 `wc_health_or_mechanical_fail`（shared PASS、geometry guard FAIL），C795 分解 `geometry_shift_to_shared_due_to_private_trace_shrink`，C796 检索 `predictable_private_retrieval_lost`，C797 归一化 `wc_norm_health_or_mechanical_fail`，C798 `private_loss_beyond_linear_cca64_with_nonlinear_predictability`，C799 `naive_nonlinear_targets_insufficient`，C800 `rest64_carries_semantic_margin_with_teacher_gap`，C801 `c797_loses_pair_semantic_margin`，Lean 已过，未转默认 | DEV | [WeightedCanonicalTarget.lean](../../lean-math/LeanMath/InfoTheory/WeightedCanonicalTarget.lean) |
| [§2.2.260](../dev.md#sec-2.2.260) | 可预测语义目标的可辨识性边界：点对点目标只依赖另一模态特征，同纤维 pair margin 为 0；需联合/分布对比目标；C802 `joint_cosine_has_P0_signal_but_layer_nonseparable`；Lean `PredictabilityTarget` 已过；未实现 | DEV | [PredictabilityTarget.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityTarget.lean) |
| [§3.1](../active.md#sec-3.1) | 从共享性假设到硬对齐 | 现行 | — |
| [§3.2](../active.md#sec-3.2) | 编译器/解释器与交叉掩码（plan P6） | 现行 | — |
| [§3.25](../dev.md#sec-3.25) | 源 Z 可分特异信息审计：词 presence AUC 0.60（高于置换零模型）、图像间方差 29.3%，但 caption MRR 接近 null | DEV | — |
| [§3.25.2](../dev.md#sec-3.25.2) | 对设计路线的影响：先做能读出词级信号的读出器，而非继续换条件编码 | DEV | — |
| [§2.2.261](../dev.md#sec-2.2.261) | 可预测性目标与 pair margin 的度量边界：pair margin 衡量同纤维不可预测变化，不是可预测-only Z 的门；需用条件期望/held-out KRR R² 可预测性探针；C799/C801 旧裁决保留但重解释；C803/C804 `predictable_component_preserved`；C805 `c797_predictable_component_robust_preserved`；C806 `c797_predictability_gated_pass`；C807 `c807_predictability_multiseed_pass`；C808 `c797_target_consistent_two_seeds`；C809 `same_modal_edited_signal_robust_across_all_ckpts`（4 ckpt edited-token 基线，pair 编辑位 ΔCE −.105…−.174）；未实现 | DEV | — |
| [§2.2.262](../dev.md#sec-2.2.262) | 可预测性分级 fiber 联合/分布几何目标**推导大纲**：PG-JS/PG-FCL/PG-DO 三候选与 P1–P8 命题链；同图 caption fiber（复用 good_view 通道）替代跨图负例，连续 q 分级替代硬 P0–P3，对残差中立且保持同模态私有；B=1 K=2/窗口/resume 边界；与旧 PC/HSIC/矩 Bank 阴性配方显式区分；Roll-JEPA 仅方法论类比；2026-12-21 C813 全折冻结探针裁决 `pg_fiber_all_candidates_negative`（P0+P1 信号正、Holm p=.001499，但 M1–M6 完整门均未过：M1/M3 全失败加候选特异 M2/M4/M5），同冻结数据/同 fiber 构造停止调参，重启须新条件变量+新数学提案/Lean/预注册，候选专属训练实现不启动；P1/P2/P3 脊柱见 §2.2.263、PG-FCL 有限代数见 §2.2.264 | DEV | P1/P2/P3 脊柱：[PredictabilityGradedJoint.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGradedJoint.lean)；PG-FCL 代数：[FiberConditionalLikelihood.lean](../../lean-math/LeanMath/InfoTheory/FiberConditionalLikelihood.lean)（有限代数证明，非候选目标晋级） |
| [§2.2.263](../dev.md#sec-2.2.263) | 可预测性权重脊柱有限代数：q 线性、单坐标敏感、q=0 分数/损失全局不变（残差中立）、软泄漏一阶界、fiber margin q 加权分解与非零见证；固定帧/对角 q/估计量外/小 batch/匹配点零梯度边界；不证 H-PG1/收敛；未实现 | DEV | [PredictabilityGradedJoint.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGradedJoint.lean) |
| [§2.2.264](../dev.md#sec-2.2.264) | PG-FCL fiber 条件蒸馏：KL/CE 等价与非负、softmax 共同模不可辨识、K=1 平凡须旁路、K=2 闭式软标签 CE 与 `σ(x)−π` 梯度、均匀驻点与内点不饱和；归一化域仅同图 fiber（非跨图负例），不依赖大批量负样本；教师 π 与连续 q 构造/H-PG1/温度/聚合待证；未实现 | DEV | [FiberConditionalLikelihood.lean](../../lean-math/LeanMath/InfoTheory/FiberConditionalLikelihood.lean) |
| [§2.2.265](../dev.md#sec-2.2.265) | 上下文条件化 fiber 几何（Q5 第一路线提案）：条件变量 c=同模态兄弟/mask 上下文，覆盖跨模态共享+同模态私有可预测成分；Stage-0 条件增量 R² 为正（非门）；CG-RC/CG-FCL-C/CG-MCE 三候选与 G-C0…C6 探针设计；P1–P6 候选无关 Lean 脊柱已 build 通过（10 定理：正交残差/平方和分解/KL 非负归约/线性投影不变性/角色非对称与 K=2 平凡/token 加权符号；候选专属命题未做）；**2026-12-22 C817 权威探针 `context_conditional_fiber_all_negative`：CG-RC/CG-FCL-C 败 G-C2/G-C3/G-C4（Holm 显著不替代硬门），同冻结包路线关闭（closed-directions §2.6）；仅 CG-MCE token 级 Stage B2 待独立协议+另一次批准（§2.2.266、C821/C822 不替代）**；未实现生产代码 | DEV | [ContextConditionalFiber.lean](../../lean-math/LeanMath/InfoTheory/ContextConditionalFiber.lean)（仅有限代数脊柱，非候选晋级） |
| [§2.2.266](../dev.md#sec-2.2.266) | CG-MCE-M 同 caption 嵌套掩码上下文条件 token 软分布蒸馏：学生/教师嵌套掩码上下文不对称、EMA 教师分支（复用已有编码目标 + 仅启用时新建 reader/decoder 拷贝）、词表软 CE 的 KL/熵分解与 (1/τ_Z)(p_Z−p_T) 梯度驻点判据、公共模不变性、B=1/g=1 非零梯度条件、软硬梯度差与 G-C5 退化判据、空集旁路与位置聚合、EMA/ckpt 不变量；编辑位分支无 donor 推迟；opt-in 默认关闭，未授权探针/远程训练 | DEV | [MaskedTokenConditionalCE.lean](../../lean-math/LeanMath/InfoTheory/MaskedTokenConditionalCE.lean)（有限代数核心 + M6 正联合条件熵 + M9 Rao-Blackwell + M10 硬锚定备选） |
| [§2.2.267](../dev.md#sec-2.2.267) | PGCT 可预测性分级条件期望目标：三分量正交分解（共享 μ_sh/私有 μ_pr/残差 r）、连续分级权重 q^sh/q^pr/q^r 与白化 PSD 权重、完整损失、残差中立（q=0 精确不变+软泄漏界）、非线性可预测类残差严格下降（rest>64）、同模态上下文增量非负与退化边界；与 full-g RTA/WC-RTA/C799/C813/CG-MCE 对比；估计器候选 K/H/T 与下一阶段本地冻结探针/预注册门；仅总体数学定义+有限 Lean，未实现/未训练 | DEV | [PredictabilityDecomposedTarget.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityDecomposedTarget.lean)（24 定理：嵌套正交投影分解/残差不变/分级损失界/可靠性衰减示意；不证条件期望估计/泛化/收益） |
| [§2.2.268](../dev.md#sec-2.2.268) | NFM-Z 特征维归一化 token 均值通道 + 零和残差分解（原生 tokens、无外部帧/保护/stop-grad/running buffer）：P1 特征均值·尺度·平移不变与范数界，P2 token 均值/残差精确分解，B=1/g=1 与三档边界；C825 100步 G0/G1 PASS、G2 FAIL；仅有限代数 Lean，未预注册新步/非默认 | DEV | [NormalizedMeanResidual.lean](../../lean-math/LeanMath/InfoTheory/NormalizedMeanResidual.lean)（14 定理/引理：中心化正交、归一化方向不变性与 token 均值/残差装配恒等式；不证优化/语义收益/反塌缩/seed/GPU） |
| [§2.2.269](../dev.md#sec-2.2.269) | QCD-S 中心化 decoder 查询路径 + 原始源 Z 通路：encoder mean–residual `z_i=m+r_i`（m 语义均值通道、∑r=0），query/self 输入 `C(z)=r` 对共同平移不变且 query 路径不看 m，source cross-attn 接收原始 `m+r`；P1/P2/P3 有限代数；opt-in 实现 `decoder_query_center_tokens`（默认 False）+ tiny 冒烟；C827 100步 G0/G1 几何 PASS、G2 FAIL/证据不足（自然/源 own CE 变差、ca_msg_over_h 下降；ckpt 级不变性复测缺失）；停 100 步、不转默认。C829 保 zoc 去 stopgrad 100→200→300 递进实测 G2 FAIL（stopgrad 必要，QCD-S 不替代 source 路径隔离） | DEV | [CenteredDecoderSourceDecoupling.lean](../../lean-math/LeanMath/InfoTheory/CenteredDecoderSourceDecoupling.lean)（9 定理/引理：token 平移不变/均值残差装配/query 不变性、zoc gauge 平移与 source 保留；不证共享参数间接梯度、源消费平衡或学习收益） |
| [§2.2.270](../dev.md#sec-2.2.270) | zoc 跨样本平移与 QCD-S 复合：`tokenMean_sub_const`、`queryOutput_sub_const`、`queryOutput_attachMean_gauge` 说明 zoc 只平移均值 m→m-μ、query 路径仍只看残差、source 仍看原始 m-μ+r；C829 实验锚点（100→200→300 完成，G2 FAIL，确认 stop-grad 必要与 source 路径污染）；不证优化/无 zoc/源平衡 | DEV | [CenteredDecoderSourceDecoupling.lean](../../lean-math/LeanMath/InfoTheory/CenteredDecoderSourceDecoupling.lean)（新增 3 条 gauge-shift 定理，共 9 条） |
| [§2.2.271](../dev.md#sec-2.2.271) | TGC-RTA 目标规范中心化：冻结教师目标 `g→g-μ_g`（训练期因果窗口均值，推理无输出 zoc buffer），模型权重学零均值 raw 语义坐标；Lean 4 条目标中心化平移不变/零均值/精确拟合零均值/损失平移不变；C832 G2 FAIL 查明为 resume 漏 skip 重复数据流混淆，C833 seed42 连续流复现 G2 PASS（raw `.660/.695`、centered `.676/.703`、gap `.0117`、natural CE `5.828`、source delta `+.0727`、mean energy `.044/.031`、A1 vs A0 raw mean `+.2422`）；C834 seed44 连续流 G2 PASS（raw `.656/.707`、centered `.676/.727`、natural CE `5.818`、source delta `+.0622`）与 G3 PASS（raw mean +.0039、centered mean +.0117）；2026-12-22 起默认 True（仅 weight>0 生效，旧 ckpt 缺字段迁移 False，生效时与 zoc 互斥，显式 0 回退 full-g）；不证在线均值收敛/优化/反坍缩（由实验证据支持）；C835 100 步去 SAP/stop-grad 两臂 G2_100 FAIL，确认 TGC 不替代结构支架 | DEV → 默认 | [TargetGaugeCentering.lean](../../lean-math/LeanMath/InfoTheory/TargetGaugeCentering.lean)（4 条 theorem/lemma：目标中心化平移不变、均值零、精确拟合均值零、mseToTarget 目标 gauge 不变） |
| [§2.2.272](../dev.md#sec-2.2.272) | PGCT 候选 K 冻结核条件均值估计器探针（C836）：两阶段跨折 RBF-KRR（共享 O + 私有 sibling context C 残差）+ D 折 q 谱；独立 cal256 确认 R²_sh `.0706`、R²_gain `.0724`、R²_tot `.1429`、cross≤`.0233`、sum=1、q_r `.885`；但非线性 rest64 门 FAIL（KRR `.0718` vs linear `.0786`，差 `−.0067<+.01`）与 q_sum 容差 `.99848` 轻微 FAIL；按预注册停止，未实现/未训练/未改默认；边界：rest>64 可预测但未证明非线性超出线性 ridge，sibling context 为离线上界代理非在线 masked context | DEV（未过门） | 无新增 Lean（复用 §2.2.267 `PredictabilityDecomposedTarget.lean` 24 条总体代数；有限样本估计误差/交叉项/q 排序未证） |
| [§2.2.273](../dev.md#sec-2.2.273) | 线性残差化非线性增量分解与 C837 预注册方案：三层嵌套投影 `V_lin⊆W_sh⊆W_joint`，四分量 `μ_lin, μ_nl=Q G−L G, μ_pr=R G−Q G, r=G−R G`；`μ_nl` 定义为线性残差中的非线性共享增量，修正 C836 rest64 归因；Lean 新增 3 条（线性/非线性/残差三分量正交+Pythagoras、`Q(x−Lx)=Qx−Lx`、四分量 Pythagoras；文件共 27 条，build 19022 jobs）；C837 已在独立 holdout（val1000 rows[768,1000) 232 images×5，脚本 SHA 冻结单次，披露 C821 令牌统计接触）完成全门 PASS：5 折 A/B/C/D/E 线性 ridge→非线性 KRR 残差→私有 context 残差→严格归一化 q 谱→eval；`R²_lin .064`、`R²_nl_gain .0350`（rest64 诊断 .0353）、`R²_pr_gain .0304`、`R²_tot .1296`、share `.118/.050/.048/.870`、cross max .0504、sum=1、q_sum err 0、q_r .765；未实现/未改默认；下一步有限样本估计器界+在线 masked context 再 100 步 pilot | DEV（探针 PASS，未实现） | [PredictabilityDecomposedTarget.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityDecomposedTarget.lean)（新增 3 条，共 27 条；跨层 6 对内积未逐一形式化，有限样本估计/非线性优势未证） |
| [§2.2.274](../dev.md#sec-2.2.274) | 在线可用 masked-view 同模态上下文 + 有限样本增量增益恒等式：text 50% token mask / image 50% patch mask 冻结教师池化 `C_m`；四分量沿用 §2.2.273；Lean `incremental_gain_identity`（共 28 条，build 19022 jobs）；C838 独立 train rows[27488,28000) 512 images×5 确认主门 PASS：text_masked `R²_nl_gain .0373`、`R²_pr_gain .0976`（sibling .0530 的 1.84×）、`R²_tot .2422`、cross max .0593、sum=1、q_sum err 0、q_r .876；诊断 image_masked `.0495/.1514/.3331`；未实现在线 forward/估计器/生产代码/默认；下一步 B=1 masked teacher forward 性能显存 + 在线化估计器/有限样本界再预注册 100 步 pilot | DEV（探针 PASS，未实现） | [PredictabilityDecomposedTarget.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityDecomposedTarget.lean)（§2.2.274 新增 `incremental_gain_identity`，共 28 条；mask 方差/条件期望估计一致性/在线头收敛未证） |
| [§2.2.275](../dev.md#sec-2.2.275) | PGCT 单目标修正（原 P2 双目标冲突：同一 z 无法同时拟合 μ_sh/μ_pr；改为单目标 μ_tot 加权 W_pred=W_sh+W_nl+λ_p W_pr）+ 候选 K 两阶段岭算子有限样本边界（留出误差分解、岭法方程残差偏差 ≤λ‖h‖‖w‖；不证留出交叉项为0/估计一致性）+ C839 B=1 在线 masked 教师前向 13.58ms/9.75MB（RTX4090，预算 PASS）；已实现 `model/pgct.py` 固定/在线两阶段岭算子 + `raw_teacher_pgct_stopgrad` 损失开关（默认 weight=0，251 tests）；C841 真实固定算子+独立 C838 留出+RTX4090 B=1 1-step smoke PASS；下一步 100 步 pilot 预注册 | DEV（候选 K fixed/online 已实现，默认 weight=0；未训练） | [PredictabilityDecomposedTarget.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityDecomposedTarget.lean)（新增 6 条，共 34 条，build 19022 jobs；两阶段线性 ridge+RBF-KRR/在线 FIFO 估计一致性/泛化/掩码方差/优化未证） |
