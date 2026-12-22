# 损失与跨模态诊断（§2.2.16 C 系列及证据）

> **关注问题**：损失与跨模态诊断/证据：§2.2.16 的 C 编号微诊断（CE/梯度/源交换/读出/掩码/训练健康）、单差/双差、own-donor 抵消、先验敏感性、source readability、噪声/合成因子 sanity、诊断协议边界。
> **lean-math 对应**：[`LeanMath/Encoder/`](../../lean-math/LeanMath/Encoder) · [`LeanMath/InfoTheory/`](../../lean-math/LeanMath/InfoTheory) · [`LeanMath/Decoder/`](../../lean-math/LeanMath/Decoder)
> **相关实验方向**：[损失目标、蒸馏与训练目标设计](../../docs/experiments/experiment-index/loss-objective.md) · [Decoder 源消费、reader 与源条件通路](../../docs/experiments/experiment-index/decoder-source.md) · [数据、评测与实验协议审计](../../docs/experiments/experiment-index/data-eval-protocol.md)
> **相关功能页**：[损失目标、跨模态 CE、对比与蒸馏](loss-objective.md) · [训练课程、优化器、数据与评测协议](training-protocol.md) · [读出、探针、检索与文本输出头](readout-probe.md) · [区域—短语 Grounding 与区域源选择性](region-grounding.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **92** 条（现行 0 / DEV 88 / 归档 4 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.16](../dev.md#sec-2.2.16) | 非对称共享 Z：共享预测器梯度、跨模态无泄漏读取、dense CE 候选、Flow 条件一致性、端点可解码性、分类边界与预训练文本塔 C4 | DEV | 见子节（41个） |
| [§2.2.16 C5](../dev.md#sec-2.2.16-c5) | 能量—秩解耦与教师稠密 grounding：逐维 escape、最小 PR 铰链、tokenizer 字符区间对齐、软蒸馏、零初始化上下文 reader 偏置及联合验收 | DEV | [MinimumParticipationRatio.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/MinimumParticipationRatio.lean) |
| [§2.2.16 C6](../dev.md#sec-2.2.16-c6) | 逐 token 冻结锚回归：不依赖批离散度的表示级逃逸、有效位均方、常数在线方向导数与参数 Jacobian 边界；anchor30 短程未恢复能量/配对 | DEV | [FrozenTokenAnchor.lean](../../lean-math/LeanMath/Encoder/FrozenTokenAnchor.lean) |
| [§2.2.16 C7](../dev.md#sec-2.2.16-c7) | 居中冻结锚几何保持：序列内去均值、有效位均方、能量恒等式与界、坐标/方向导数、常数在线负方向 witness、锚恒定的常数零集及多序列 token 加权 | DEV | [CenteredFrozenAnchor.lean](../../lean-math/LeanMath/Encoder/CenteredFrozenAnchor.lean) |
| [§2.2.16 C8](../dev.md#sec-2.2.16-c8) | 锚能量归一化 C7 + 绝对能量门控的序列内 PR：合格集合、常数在线 L=1、梯度缩放、当前 microbatch Cw、动态 r、detach 能量门与联合验收 | DEV | [RankDeficiencyMemory.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/RankDeficiencyMemory.lean) · [CenteredAnchorEnergyGate.lean](../../lean-math/LeanMath/Encoder/CenteredAnchorEnergyGate.lean) · [CenteredAnchorSequenceNorm.lean](../../lean-math/LeanMath/Encoder/CenteredAnchorSequenceNorm.lean) |
| [§2.2.16 C9](../dev.md#sec-2.2.16-c9) | 锚谱插值 top-r：β 能量保持、共同 1/d 归一化、锚点残差/PR 恒等式，以及空/单 token/r<2/低能量/r99=1 的正交标记 | DEV | [AnchorSpectralInterpolation.lean](../../lean-math/LeanMath/Encoder/AnchorSpectralInterpolation.lean) |
| [§2.2.16 C10](../dev.md#sec-2.2.16-c10) | 可达子空间单侧弱方向地板：top1 豁免、\(\lambda_{2:r}\ge\alpha\) 零集、零谱导数 −2、N≤2 不激活、固定基二次型梯度 | DEV | [WeakDirectionFloor.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/WeakDirectionFloor.lean) |
| [§2.2.16 C11](../dev.md#sec-2.2.16-c11) | 中间前端 block5 的逐 token 余弦锚：方向保持、mask 均值、空集合、零向量边界与 E1 梯度预检 | DEV | [IntermediateCosineAnchor.lean](../../lean-math/LeanMath/Encoder/IntermediateCosineAnchor.lean) |
| [§2.2.16 C12](../dev.md#sec-2.2.16-c12) | SSM `norm1` 前逐序列 token 共模插值：差分不变、均值缩放、幂等、常数边界、只读谱反事实、JEPA 梯度预检与 λ0.25 训练裁决 | DEV | [SSMTokenCentering.lean](../../lean-math/LeanMath/Encoder/SSMTokenCentering.lean) |
| [§2.2.16 C13](../dev.md#sec-2.2.16-c13) | 被替换位置 context→stopgrad target 直接余弦：active 集合、空旁路、绕过 predictor、mask 敏感性、梯度预检与 100 步裁决 | DEV | [DirectContextTarget.lean](../../lean-math/LeanMath/Encoder/DirectContextTarget.lean) |
| [§2.2.16 C14](../dev.md#sec-2.2.16-c14) | 被替换位置 masked-context 同模态像素/token 重建：干净自重建缺口、active 集合、空旁路、稀疏 CE、泄漏与代价边界 | DEV | [ContextReconstruction.lean](../../lean-math/LeanMath/Encoder/ContextReconstruction.lean) |
| [§2.2.16 C15](../dev.md#sec-2.2.16-c15) | 文本 replaced 位置 context/frozen-anchor Z 的逐序列去均值余弦：共模消除、零居中向量 Torch 距离=1、active 空旁路、预检梯度与训练门禁 | DEV | [CenteredCosineAnchor.lean](../../lean-math/LeanMath/Encoder/CenteredCosineAnchor.lean) · [CenteredFrozenAnchor.lean](../../lean-math/LeanMath/Encoder/CenteredFrozenAnchor.lean) |
| [§2.2.16 C16](../dev.md#sec-2.2.16-c16) | frontend 最终 norm 输出（head 前）的逐序列居中 anchor 余弦：全有效位 active、空集合/能量边界、非零梯度预检、低能量相对秩与下游再压缩 | DEV | [CenteredCosineAnchor.lean](../../lean-math/LeanMath/Encoder/CenteredCosineAnchor.lean) · [CenteredFrozenAnchor.lean](../../lean-math/LeanMath/Encoder/CenteredFrozenAnchor.lean) |
| [§2.2.16 C17](../dev.md#sec-2.2.16-c17) | anchor 特征方向上的白化完整残差：detach 协方差基、ρ 相对特征值门、r_cap、逐方向 nλ 归一化、严格 B=1 无方向旁路、谱梯度行空间限制与训练裁决 | DEV | [WhitenedAnchorProjection.lean](../../lean-math/LeanMath/Encoder/WhitenedAnchorProjection.lean) |
| [§2.2.16 C18](../dev.md#sec-2.2.16-c18) | 冻结在线模态前端的定位性消融：参数不更新≠前端对输入恒定，前端可分≠最终 Z 可分；冻结协议、优化器/EMA/checkpoint 边界、逐层几何与配对门禁 | DEV | [FrozenFrontendAblation.lean](../../lean-math/LeanMath/Encoder/FrozenFrontendAblation.lean) |
| [§2.2.16 C19](../dev.md#sec-2.2.16-c19) | 高秩双臂冻结背景上复用既有对称 pooled PC：小 G 局部窗口、共同余弦上升、秩保持与配对泛化边界 | DEV | — |
| [§2.2.16 C20](../dev.md#sec-2.2.16-c20) | 冻结预训练 SigLIP 图像前端的高秩组合消融：复用既有前端与冻结边界，检验预训练视觉特征在高秩下是否改善 held-out 配对与 reader 源优势 | DEV | — |
| [§2.2.16 C21](../dev.md#sec-2.2.16-c21) | C20 高秩背景上的 detach own/other CE margin：首窗口弱正、skip32 未复现、单负源不一致与 eval seed/skip 边界 | DEV | — |
| [§2.2.16 C22](../dev.md#sec-2.2.16-c22) | reader/decoder 与 head/core 短程交替优化：冻结参数不切断经模块回传、恢复 Adam 历史的选择性更新、同一 replay 窗口与未固定 mask RNG… | DEV | [AlternatingFreeze.lean](../../lean-math/LeanMath/Encoder/AlternatingFreeze.lean) |
| [§2.2.16 C24](../dev.md#sec-2.2.16-c24) | 高秩 Z 的只读 token 集合 top-k/Chamfer 检索：raw、序列内与全局去共模、pooled 零向量边界 | DEV | — |
| [§2.2.16 C25](../dev.md#sec-2.2.16-c25) | own-vs-zero-attention source utility margin：detached 无 attention 基线保留 query 残差/MLP/q_valid… | DEV | [ZeroAttentionUtility.lean](../../lean-math/LeanMath/Encoder/ZeroAttentionUtility.lean) |
| [§2.2.16 C26](../dev.md#sec-2.2.16-c26) | 全 mask query 两臂对照：C25 zero-utility 对 held-out zero−own、other−own、top1/rank99/pooled 的分别影响… | DEV | — |
| [§2.2.16 C27](../dev.md#sec-2.2.16-c27) | 全 mask query 下复用 detached other-source CE margin；other 分支补齐 q_valid/pad_id… | DEV | — |
| [§2.2.16 C28](../dev.md#sec-2.2.16-c28) | 只替换图像→文本 reader 的低秩多通道乘性门控关系场；λ=0 源值门控与 λ=1 完整乘积两臂，含空 source/MLP 边界、非等参数对照和成本口径 | DEV | [RelationField.lean](../../lean-math/LeanMath/Encoder/RelationField.lean) |
| [§2.2.16 C29–C35](../dev.md#sec-2.2.16-c34) | reader 小集合记忆与隔离训练、候选重复审计、文本塔 mask 反事实、train 窗口 CE、原生教师 ridge 与 cross 梯度可达性的联合边界 | DEV | — |
| [§2.2.16 C36](../dev.md#sec-2.2.16-c36) | C27 完整 resume 至 step300 的单次预算对照：保留原 schedule 分母，区分流式游标不可精确恢复与一般 zero 源效用 | DEV | — |
| [§2.2.16 C42](../dev.md#sec-2.2.16-c42) | 原生 SigLIP pooler 的逐样本方向保持：共同 Z masked mean→线性教师坐标、fp32 余弦、B=1 旁路、教师 detach… | DEV | [NativePoolerDistill.lean](../../lean-math/LeanMath/Encoder/NativePoolerDistill.lean) |
| [§2.2.16 C43](../dev.md#sec-2.2.16-c43) | C42 后教师共同分量诊断与历史均值残差蒸馏：上一 step detach EMA 的 Z/投影/教师均值、B=1 非自身中心化、步末提交与 checkpoint 恢复… | DEV | [NativePoolerResidual.lean](../../lean-math/LeanMath/Encoder/NativePoolerResidual.lean) |
| [§2.2.16 C44](../dev.md#sec-2.2.16-c44) | reader pre-LN/post-LN 源增益与干净文本 oracle 反事实，区分消息幅度、LN 尺度和 reader/decoder 样本利用 | DEV | — |
| [§2.2.16 C45](../dev.md#sec-2.2.16-c45) | CE 行/列难度分解与 leave-one-target-row-out source 校准、直接干净文本 decoder 对照、train128→eval 逐 token ridge | DEV | — |
| [§2.2.16 C46](../dev.md#sec-2.2.16-c46) | 同模态逐有效 token 原生 hidden 方向保持：复用 target 干净前向 hook、无 bias 线性读出、模态内有效行均值后两模态等权，B=1 有定义，教师 detach | DEV | [NativeTokenDistill.lean](../../lean-math/LeanMath/Encoder/NativeTokenDistill.lean) |
| [§2.2.16 C47](../dev.md#sec-2.2.16-c47) | 跨模态文本 decoder 的目标 valid 协议：内容位置/pad 隔离与物理绝对位置/no-valid 的训练—探针一致性；own/C1/C25 同开关 | DEV | [DecoderValidProtocol.lean](../../lean-math/LeanMath/Encoder/DecoderValidProtocol.lean) |
| [§2.2.16 C48](../dev.md#sec-2.2.16-c48) | 固定外部教师 memory 的跨模态关系 KL 预检；区分于已排除的 EMA 塌缩队列；含 forward/backward profile 与 torch.compile 失败记录 | DEV | — |
| [§2.2.16 C51](../dev.md#sec-2.2.16-c51) | 高秩冻结前端、全 mask query 下把 cross-CE 从 replaced-active 扩为全部有效位置；与 C49 同配方单变量 100 步复验 | DEV | — |
| [§2.2.16 C52](../dev.md#sec-2.2.16-c52) | dense 全 mask cross-CE 进一步排除 tokenizer special/句界 ID，只过滤跨模态目标，不改自重建/JEPA；ID 由入口写入 cfg | DEV | [CenteredPrediction.lean](../../lean-math/LeanMath/Encoder/CenteredPrediction.lean) · [CounterfactualSourceRanking.lean](../../lean-math/LeanMath/Encoder/CounterfactualSourceRanking.lean) · [DenseCrossModalCE.lean](../../lean-math/LeanMath/Encoder/DenseCrossModalCE.lean) · 等5个 |
| [§2.2.16 C53](../dev.md#sec-2.2.16-c53) | C18/C20 冻结frontend时曾连带冻结随机SigLIP连接器；仅豁免patch_embed.proj，其余冻结与PAC分组不变 | DEV | [FrozenFrontendAblation.lean](../../lean-math/LeanMath/Encoder/FrozenFrontendAblation.lean) |
| [§2.2.16 C54](../dev.md#sec-2.2.16-c54) | C49/C53 pooled Z train128→eval 双向 kernel ridge；明确 λ、训练拟合、1-based 行 rank 与 mapped 行列指标 | DEV | — |
| [§2.2.16 C55](../dev.md#sec-2.2.16-c55) | 原生 SigLIP 文本 right-pad/attention mask/末位 EOS 前提审计；位置、左右 pad、截断、词序/随机内容控制… | DEV | — |
| [§2.2.16 C56](../dev.md#sec-2.2.16-c56) | C42 直接 pooler 文本教师改为固定长度、无 mask 的物理末位+head；JEPA/C43/C46 教师与学生塔 mask 不变，额外一次冻结前向 | DEV | [NativePoolerDistill.lean](../../lean-math/LeanMath/Encoder/NativePoolerDistill.lean) |
| [§2.2.16 C57](../dev.md#sec-2.2.16-c57) | 仅取消 SigLIP 原生文本塔内部 key mask；下游 frontend/core 的 valid、SSM、位置与统计不变；C56 教师切换关闭 | DEV | [EncoderPaddingInvariance.lean](../../lean-math/LeanMath/Encoder/EncoderPaddingInvariance.lean) |
| [§2.2.16 C59–C60](../dev.md#sec-2.2.16-c59) | Flickr Entities region-phrase 映射、同图多正例 ridge/置换/bootstrap；C49 复现第二窗口… | DEV | — |
| [§2.2.16 C61–C62/C65](../dev.md#sec-2.2.16-c65) | Flickr Entities 双 phrase/box 3×3 干预、57 对多框 cap1/2/4、CE 不敏感预检… | DEV | — |
| [§2.2.16 C63–C64/C67](../dev.md#sec-2.2.16-c63) | 完整解冻自建文本 frontend；初始分量 eval-only 恢复；C64 叠加 C46 token 方向保持… | DEV | [FrozenFrontendAblation.lean](../../lean-math/LeanMath/Encoder/FrozenFrontendAblation.lean) |
| [§2.2.16 C66](../dev.md#sec-2.2.16-c66) | `txt_from_img` 的逐位置 Q 支路 LIF/GELU 残差：LN/输入线性/有限步硬 reset 或 GELU/零初始化输出… | DEV | [ReaderSpikingAdapter.lean](../../lean-math/LeanMath/Encoder/ReaderSpikingAdapter.lean) |
| [§2.2.16 C68](../dev.md#sec-2.2.16-c68) | eval-only 缩放 reader 加性 q 残差：x=gq+norm1(h)，Q/K/V attention 不变；C66-GELU 主/第二窗口与 source16… | DEV | — |
| [§2.2.16 C69](../dev.md#sec-2.2.16-c69) | 文本 decoder-only bf16→fp32 同候选审计：CE 微小变化导致候选对重排、单行 rank 变化和少量 top1 改变… | DEV | — |
| [§2.2.16 C70](../dev.md#sec-2.2.16-c70) | 目标内容 dropout 双视图 cross-pred：第二次文本掩码的实际 replaced 目标、ctx/drop 共用目标与 source、B=1/g=4 全局奇偶交替、空… | DEV | [ModalDropoutViews.lean](../../lean-math/LeanMath/Encoder/ModalDropoutViews.lean) |
| [§2.2.16 C71](../dev.md#sec-2.2.16-c71) | Flickr train-distribution CE32 与 native valid/no-mask 对照；gauss 一般秩亏下界及 T≥d 时 d/r−1 强下界 | DEV | [FiniteSampleGeometry.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/FiniteSampleGeometry.lean) |
| [§2.2.16 C72](../dev.md#sec-2.2.16-c72) | B=1 I2T/T2I cross-pred+reconstruction 分步 autograd；shared-core 余弦/范数比、标量对账、M̄ 快照恢复 | DEV | — |
| [§2.2.16 C73](../dev.md#sec-2.2.16-c73) | C66-GELU/4 个 B=1 eval 微批的加权 spectral/escape/higher/recon/cross/JEPA 分组梯度范数与 pairwise cos… | DEV | — |
| [§2.2.16 C74](../dev.md#sec-2.2.16-c74) | native/proj/frontend/head/Z × mean/last 的 train128→eval 教师 ridge… | DEV | — |
| [§2.2.16 C75](../dev.md#sec-2.2.16-c75) | P1 cross-pred masked-L1：区分 `Y_all` 与第二次 cm 实际命中 `Y_hit`… | DEV | [MaskedL1Prediction.lean](../../lean-math/LeanMath/Encoder/MaskedL1Prediction.lean) |
| [§2.2.16 C78](../dev.md#sec-2.2.16-c78) | C8 式锚能量归一化平方残差作用于 frontend.norm；文本/图像独立开关、合格序列与 rank-local 口径；常数在线沿锚切方向导数为 −2，但不创造锚外方向 | DEV | [CenteredAnchorEnergyGate.lean](../../lean-math/LeanMath/Encoder/CenteredAnchorEnergyGate.lean) |
| [§2.2.16 C80](../dev.md#sec-2.2.16-c80) | 固定半正交投影 \(r=8\) 的 vech 协方差统计；context 坐标擦除+mask+均值→预测干净 EMA 统计… | DEV | [MaskedStatPrediction.lean](../../lean-math/LeanMath/Encoder/MaskedStatPrediction.lean) |
| [§2.2.16 C81](../dev.md#sec-2.2.16-c81) | LIF 文本 offdiag 的 skip64/96 新窗口、length/置换/paired bootstrap… | DEV | — |
| [§2.2.16 C82](../dev.md#sec-2.2.16-c82) | 复用 C60 特征的跨图 chain 级 region-phrase 检索：同类型候选、chain 去重、5次 phrase 置换、面积/中心/随机基线与图像簇 bootstrap | DEV | — |
| [§2.2.16 C84](../dev.md#sec-2.2.16-c84) | C66-LIF 两 val 窗口的同类型×词数×首词×面积平衡跨图 chain；层内 chain 去重、同层全排列、跨图 donor 敏感性、面积/中心/解析随机基线、合并图像簇… | DEV | — |
| [§2.2.16 C86](../dev.md#sec-2.2.16-c86) | occurrence 修正；C66-GELU/LIF 同 seed 两变体 × skip0/64/128… | DEV | — |
| [§2.2.16 C88](../dev.md#sec-2.2.16-c88) | C66-LIF seed43/new-init 独立100步复核；复用 C86 occurrence、三窗口、AB 主层、跨图 donor 与七层敏感性；附 pooled/谱健康 | DEV | — |
| [§2.2.16 C89](../dev.md#sec-2.2.16-c89) | 新窗口 skip192/256；全部独立 other spans mask、同层跨图 donor、mask+donor、同链同词数异述与保守同义审核… | DEV | — |
| [§2.2.16 C90](../dev.md#sec-2.2.16-c90) | C86/C88 同107条 AB query、候选和 donor 的跨 seed/变体比较… | DEV | — |
| [§2.2.16 C91](../dev.md#sec-2.2.16-c91) | C66 GELU/LIF 的 clean/all/own patch 空间置换；两窗口 context/allmask CE32、decoder-fp32、配对 CI、候选一致性… | DEV | — |
| [§2.2.16 C92](../dev.md#sec-2.2.16-c92) | 官方 train occurrence/chain 区域 patch 并集、翻转映射、phrase-only source、区域 mask 图像 query、reader+pre… | DEV | [RegionTargetJepa.lean](../../lean-math/LeanMath/Encoder/RegionTargetJepa.lean) |
| [§2.2.16 C96](../dev.md#sec-2.2.16-c96) | C95 梯度审计后，将文本 target cross-CE 权重从共享 `cross_weight` 拆出；`None` 回退旧值… | DEV | — |
| [§2.2.16 C97](../dev.md#sec-2.2.16-c97) | 固定文本 query/目标/mask 的 own/other/zero 未加权 CE 梯度… | DEV | — |
| [§2.2.16 C98](../dev.md#sec-2.2.16-c98) | 同一参数点16个B=1样本组成4个g=4窗口；按micro_loss/g求平均梯度，报告窗口D_rel/R_gen及差/共同向量保留率κ_d/κ_c… | DEV | — |
| [§2.2.16 C99](../dev.md#sec-2.2.16-c99) | 同一16例的 CE 与正确 token 平均 logit 梯度；\(L=A-S\) 拆分，\((-d_L)^\top d_S=(-d_A)^\top d_S+\|d_S\|^2\)… | DEV | — |
| [§2.2.16 C100](../dev.md#sec-2.2.16-c100) | C99 后提出的正确 token 平均 logit 差 margin：\(L=\mathrm{softplus}(m-S_o+S_a)\)，去掉 logsumexp… | DEV·默认关闭 | [TargetLogitMargin.lean](../../lean-math/LeanMath/Encoder/TargetLogitMargin.lean) |
| [§2.2.16 C111](../dev.md#sec-2.2.16-c111) | 同 step 先前 microbatch 的至多 K 个 detached 图像源；同一文本 query/target/CE mask 的块平均 CE… | DEV | [MultiSourceRanking.lean](../../lean-math/LeanMath/Encoder/MultiSourceRanking.lean) |
| [§2.2.16 C115](../dev.md#sec-2.2.16-c115) | C102固定16对矩阵的own/off/all-cell与训练配对分解；own、rotated_other… | DEV | — |
| [§2.2.16 C117](../dev.md#sec-2.2.16-c117) | 主跨模态文本CE对text_decoder全部参数的梯度投影；δ=0旧路径、δ=1经保持requires_grad的临时detached叶子完全阻断… | DEV | [CrossDecoderGradProjection.lean](../../lean-math/LeanMath/Encoder/CrossDecoderGradProjection.lean) |
| [§2.2.16 C126](../dev.md#sec-2.2.16-c126) | 固定 Lorentz 原点切空间 u=Log_O z 的 C=W+B、N-G/G-1 秩界、PR 缩放不变与低能量见证… | DEV | [TangentSpectralFrechet.lean](../../lean-math/LeanMath/Encoder/TangentSpectralFrechet.lean) |
| [§2.2.16 C128](../dev.md#sec-2.2.16-c128) | 一般 \(c>0\) Lorentz 叶面的外角恒等式 \(X(q^2-1)-N^2=c(XY-Z_s^2)\)、切向弦/径向夹角；原点与 \(q=1\) 无定义… | DEV | [LorentzConeTransport.lean](../../lean-math/LeanMath/Encoder/LorentzConeTransport.lean) |
| [§2.2.16 C129](../dev.md#sec-2.2.16-c129) | 双曲 q≥1/q=1⇒相等、距离三角不等式、归一化中点严格平方距离下降；有限加权 Fréchet 至多一个最小点（不证存在）… | DEV | [HyperbolicMeanAndConeOptimality.lean](../../lean-math/LeanMath/Encoder/HyperbolicMeanAndConeOptimality.lean) |
| [§2.2.16 C139](../dev.md#sec-2.2.16-c139) | 仅 `token_spectral` 的 PAC \(p/(1-p)\) 模态门控可替换为等权1/2；Adapt-M5 λ、PAC lr、其他损失、M̄/DDP/resume不变… | DEV | [PacSpectralGate.lean](../../lean-math/LeanMath/Encoder/PacSpectralGate.lean) |
| [§2.2.16 C169](../dev.md#sec-2.2.16-c169) | 仅 d 维关系核心 attention 与两个跨模态 reader 的 Pre/Post-LN 同权重重排；SSM/前端/decoder/Flow reader 不在范围… | DEV | [ResidualNormalization.lean](../../lean-math/LeanMath/Encoder/ResidualNormalization.lean) |
| [§2.2.16 C178](../dev.md#sec-2.2.16-c178) | 固定q/source/目标/decoder，对reader输出做全局/目标/逐位置RMS匹配、完整Pre输出及q×reader交换；Post100用native Post q | DEV | — |
| [§2.2.16 C179](../dev.md#sec-2.2.16-c179) | reader第一次融合分离αq/βh，Q/K/V不变；β匹配Pre norm1(h) RMS（约1.7–2.0），q-ratio α≈1… | DEV | — |
| [§2.2.16 C186](../dev.md#sec-2.2.16-c186) | 独立skip64校准CE目标q的μ/U/Λ；weakboost、top8 flatten、跨核心目标谱、trace match、随机旋转/零空间噪声及逐行能量回配… | DEV | — |
| [§2.2.16 C191](../dev.md#sec-2.2.16-c191) | adapter后q谱top8压缩+逐行能量回配，分别作用于attention-Q、q残差或both；等RMS随机旋转、trace与other-core对照；两窗32×32同权重C66 | DEV | — |
| [§2.2.53](../dev.md#sec-2.2.53) | source/pred 教师可读性：opposite-target 跨模态 bank-key 回归与 same-target 双预测 dual 的协议区分… | DEV | — |
| [§2.2.68](../dev.md#sec-2.2.68) | 合成颜色/形状/位置因子的线性可读性、raw pooled 检索与 source 条件 CE 反事实分离 | DEV | — |
| [§2.2.71](../archive.md#sec-2.2.71) | 合成单因子 donor margin 的 C295 缓存勘误与 C298 live-source 复核 | 归档 | — |
| [§2.2.128](../dev.md#sec-2.2.128) | 目标侧最小编辑反事实：换目标而非换源，以及 gap 证书的边界 | DEV | — |
| [§2.2.129](../dev.md#sec-2.2.129) | own−donor 对比的精确抵消：Δ 只由两个词坐标的源效应决定 | DEV | — |
| [§2.2.139](../dev.md#sec-2.2.139) | 单差 CE 间隔的先验敏感性：生成式门必须带功效对照，先验无关读数用双差或真词 logit 差 Δℓ | DEV | — |
| [§2.2.149](../archive.md#sec-2.2.149) | 源必要内容对比项 SNC：把 C529 的双差测量写成损失 | 归档 | — |
| [§2.2.172](../dev.md#sec-2.2.172) | pooled 侧损失的性能点错配 | DEV | [PooledPerformancePoint.lean](../../lean-math/LeanMath/InfoTheory/PooledPerformancePoint.lean) · [PooledTapMismatch.lean](../../lean-math/LeanMath/InfoTheory/PooledTapMismatch.lean) |
|  [§2.2.180](../archive.md#sec-2.2.180)  |  源条件答案 CE：SNC 二候选零集不约束第三词  |  归档  |  [SourceAnswerCrossEntropy.lean](../../lean-math/LeanMath/Encoder/SourceAnswerCrossEntropy.lean)  |
|  [§2.2.183](../archive.md#sec-2.2.183)  |  教师筛选的跨模态难负例 pairwise hinge：top-32 近邻、教师次序/高重合过滤、逐 query 均值与局部间隔证书  |  归档  |  —  |
| [§2.2.189](../dev.md#sec-2.2.189) | 源类别信息层级线性可读性诊断：reader 保留、decoder 压缩、LM head 失配 | DEV | — |
| [§2.2.193](../dev.md#sec-2.2.193) | 自然 caption 的 hidden 源衰减诊断：闭式词表头不改善源依赖 | DEV | — |
