# 损失与跨模态诊断（§2.2.16 C 系列及证据）

> **关注问题**：§2.2.16 C 编号微诊断（CE/梯度/源交换/读出/掩码）、单差/双差、own-donor 抵消与 source readability。
> **lean-math 对应**：[`LeanMath/Encoder/`](../../lean-math/LeanMath/Encoder) · [`LeanMath/InfoTheory/`](../../lean-math/LeanMath/InfoTheory)
> **相关实验方向**：[损失目标、蒸馏与训练目标](../../docs/experiments/experiment-index/loss-objective.md)
> **相关功能页**：[损失目标](loss-objective.md) · [训练协议](training-protocol.md) · [读出探针](readout-probe.md) · [区域 Grounding](region-grounding.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [章节路由](../section-index.md)
> 共 **92** 条（现行 0 / DEV 88 / 归档 4 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.16](../dev.md#sec-2.2.16) | 非对称共享 Z：共享预测器梯度、跨模态无泄漏读取、dense CE 候选、Flow 条件一致性、端点可解码性、分类边界与预训练文本塔 C4 | DEV | 见子节（41个） |
| [§2.2.16 C5](../dev.md#sec-2.2.16-c5) | 能量—秩解耦与教师稠密 grounding：escape、PR 铰链、字符区间、软蒸馏 | DEV | [MinimumParticipationRatio.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/MinimumParticipationRatio.lean) |
| [§2.2.16 C6](../dev.md#sec-2.2.16-c6) | 逐 token 冻结锚回归：表示级逃逸、有效位均方、常数在线方向导数与 Jacobian 边界 | DEV | [FrozenTokenAnchor.lean](../../lean-math/LeanMath/Encoder/FrozenTokenAnchor.lean) |
| [§2.2.16 C7](../dev.md#sec-2.2.16-c7) | 居中冻结锚几何：去均值、有效位均方、能量恒等式、方向导数、负方向 witness | DEV | [CenteredFrozenAnchor.lean][cfa] |
| [§2.2.16 C8](../dev.md#sec-2.2.16-c8) | 锚能量归一化+门控序列内 PR：在线 L=1、梯缩、Cw、动态 r | DEV | [RankDeficiencyMemory.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/RankDeficiencyMemory.lean) · [CenteredAnchorEnergyGate.lean][caeg] · [CenteredAnchorSequenceNorm.lean](../../lean-math/LeanMath/Encoder/CenteredAnchorSequenceNorm.lean) |
| [§2.2.16 C9](../dev.md#sec-2.2.16-c9) | 锚谱插值 top-r：β 能量保持、1/d 归一化、PR 恒等式与空/单 token/低能量边界 | DEV | [AnchorSpectralInterpolation.lean](../../lean-math/LeanMath/Encoder/AnchorSpectralInterpolation.lean) |
| [§2.2.16 C10](../dev.md#sec-2.2.16-c10) | 单侧弱方向地板：top1 豁免、λ_{2:r}≥α 零集、零谱导数 −2、N≤2 旁路 | DEV | [WeakDirectionFloor.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/WeakDirectionFloor.lean) |
| [§2.2.16 C11](../dev.md#sec-2.2.16-c11) | block5 逐 token 余弦锚：方向保持、mask 均值、空集/零向量边界与 E1 梯度预检 | DEV | [IntermediateCosineAnchor.lean](../../lean-math/LeanMath/Encoder/IntermediateCosineAnchor.lean) |
| [§2.2.16 C12](../dev.md#sec-2.2.16-c12) | SSM norm1 前 token 共模插值：差分不变、均值缩放、幂等、谱反事实与 λ.25 裁决 | DEV | [SSMTokenCentering.lean](../../lean-math/LeanMath/Encoder/SSMTokenCentering.lean) |
| [§2.2.16 C13](../dev.md#sec-2.2.16-c13) | 替换位置 context→stopgrad target 余弦：active/空旁路、绕过 predictor、mask 敏感 | DEV | [DirectContextTarget.lean](../../lean-math/LeanMath/Encoder/DirectContextTarget.lean) |
| [§2.2.16 C14](../dev.md#sec-2.2.16-c14) | replace 位置 masked-context 重建：干净自重建缺口、active、空旁路、稀疏 CE | DEV | [ContextReconstruction.lean](../../lean-math/LeanMath/Encoder/ContextReconstruction.lean) |
| [§2.2.16 C15](../dev.md#sec-2.2.16-c15) | 文本 replaced 位置 Z 去均值余弦：共模消除、零居中距离、空旁路与梯度预检 | DEV | [CenteredCosineAnchor.lean][cca] · [CenteredFrozenAnchor.lean][cfa] |
| [§2.2.16 C16](../dev.md#sec-2.2.16-c16) | frontend norm 输出逐序列居中 anchor 余弦：空集/能量边界、梯度预检与低能量相对秩 | DEV | [CenteredCosineAnchor.lean][cca] · [CenteredFrozenAnchor.lean][cfa] |
| [§2.2.16 C17](../dev.md#sec-2.2.16-c17) | anchor 方向白化残差：detach 协方差基、ρ 门、r_cap、nλ 归一化、B=1 旁路 | DEV | [WhitenedAnchorProjection.lean](../../lean-math/LeanMath/Encoder/WhitenedAnchorProjection.lean) |
| [§2.2.16 C18](../dev.md#sec-2.2.16-c18) | 冻结在线模态前端定位性消融：参数不更新≠输入恒定、前端可分≠Z 可分；EMA/ckpt 门禁 | DEV | [FrozenFrontendAblation.lean][ffa] |
| [§2.2.16 C19](../dev.md#sec-2.2.16-c19) | 高秩双臂冻结背景上复用既有对称 pooled PC：小 G 局部窗口、共同余弦上升、秩保持与配对泛化边界 | DEV | — |
| [§2.2.16 C20](../dev.md#sec-2.2.16-c20) | 冻结预训练 SigLIP 图像前端的高秩组合消融：复用既有前端与冻结边界，检验预训练视觉特征在高秩下是否改善 held-out 配对与 reader 源优势 | DEV | — |
| [§2.2.16 C21](../dev.md#sec-2.2.16-c21) | C20 高秩背景上的 detach own/other CE margin：首窗口弱正、skip32 未复现、单负源不一致与 eval seed/skip 边界 | DEV | — |
| [§2.2.16 C22](../dev.md#sec-2.2.16-c22) | reader/decoder 与 head/core 短程交替：冻结回传、Adam 历史、同 replay 窗与 mask RNG | DEV | [AlternatingFreeze.lean](../../lean-math/LeanMath/Encoder/AlternatingFreeze.lean) |
| [§2.2.16 C24](../dev.md#sec-2.2.16-c24) | 高秩 Z 的只读 token 集合 top-k/Chamfer 检索：raw、序列内与全局去共模、pooled 零向量边界 | DEV | — |
| [§2.2.16 C25](../dev.md#sec-2.2.16-c25) | own-vs-zero-attention margin：detached 基线保 query 残差/MLP | DEV | [ZeroAttentionUtility.lean](../../lean-math/LeanMath/Encoder/ZeroAttentionUtility.lean) |
| [§2.2.16 C26](../dev.md#sec-2.2.16-c26) | 全 mask query 两臂对照：C25 zero-utility 对 held-out zero−own、other−own、top1/rank99/pooled 的分别影响… | DEV | — |
| [§2.2.16 C27](../dev.md#sec-2.2.16-c27) | 全 mask query 下复用 detached other-source CE margin；other 分支补齐 q_valid/pad_id… | DEV | — |
| [§2.2.16 C28](../dev.md#sec-2.2.16-c28) | 图像→文本 reader 低秩关系场；λ=0 源值门控与 λ=1 乘积两臂，含空 source/MLP 边界 | DEV | [RelationField.lean](../../lean-math/LeanMath/Encoder/RelationField.lean) |
| [§2.2.16 C29–C35](../dev.md#sec-2.2.16-c34) | reader 小集合记忆与隔离训练、候选重复审计、文本塔 mask 反事实、train 窗口 CE、原生教师 ridge 与 cross 梯度可达性的联合边界 | DEV | — |
| [§2.2.16 C36](../dev.md#sec-2.2.16-c36) | C27 完整 resume 至 step300 的单次预算对照：保留原 schedule 分母，区分流式游标不可精确恢复与一般 zero 源效用 | DEV | — |
| [§2.2.16 C42](../dev.md#sec-2.2.16-c42) | SigLIP pooler 逐样本方向保持：Z masked mean→线性教师坐标、fp32 余弦、B=1 旁路 | DEV | [NativePoolerDistill.lean][npd] |
| [§2.2.16 C43](../dev.md#sec-2.2.16-c43) | C42 教师共同分量与历史均值残差蒸馏：EMA 均值、B=1 非自身中心化与 ckpt 恢复 | DEV | [NativePoolerResidual.lean](../../lean-math/LeanMath/Encoder/NativePoolerResidual.lean) |
| [§2.2.16 C44](../dev.md#sec-2.2.16-c44) | reader pre-LN/post-LN 源增益与干净文本 oracle 反事实，区分消息幅度、LN 尺度和 reader/decoder 样本利用 | DEV | — |
| [§2.2.16 C45](../dev.md#sec-2.2.16-c45) | CE 行/列难度分解与 leave-one-target-row-out source 校准、直接干净文本 decoder 对照、train128→eval 逐 token ridge | DEV | — |
| [§2.2.16 C46](../dev.md#sec-2.2.16-c46) | 同模态逐有效 token hidden 保持：target 干净 hook、无 bias 线性读出、有效行均值、B=1 | DEV | [NativeTokenDistill.lean](../../lean-math/LeanMath/Encoder/NativeTokenDistill.lean) |
| [§2.2.16 C47](../dev.md#sec-2.2.16-c47) | 文本 decoder valid 协议：内容/pad 隔离与物理绝对位置/no-valid 训练—探针一致性 | DEV | [DecoderValidProtocol.lean](../../lean-math/LeanMath/Encoder/DecoderValidProtocol.lean) |
| [§2.2.16 C48](../dev.md#sec-2.2.16-c48) | 固定外部教师 memory 的跨模态关系 KL 预检；区分于已排除的 EMA 塌缩队列；含 forward/backward profile 与 torch.compile 失败记录 | DEV | — |
| [§2.2.16 C51](../dev.md#sec-2.2.16-c51) | 高秩冻结前端、全 mask query 下把 cross-CE 从 replaced-active 扩为全部有效位置；与 C49 同配方单变量 100 步复验 | DEV | — |
| [§2.2.16 C52](../dev.md#sec-2.2.16-c52) | dense 全 mask cross-CE 排除 special/句界 ID，只过滤跨模态目标 | DEV | [CenteredPrediction.lean](../../lean-math/LeanMath/Encoder/CenteredPrediction.lean) · [CounterfactualSourceRanking.lean](../../lean-math/LeanMath/Encoder/CounterfactualSourceRanking.lean) · [DenseCrossModalCE.lean](../../lean-math/LeanMath/Encoder/DenseCrossModalCE.lean) · 等5个 |
| [§2.2.16 C53](../dev.md#sec-2.2.16-c53) | C18/C20 冻结frontend时曾连带冻结随机SigLIP连接器；仅豁免patch_embed.proj，其余冻结与PAC分组不变 | DEV | [FrozenFrontendAblation.lean][ffa] |
| [§2.2.16 C54](../dev.md#sec-2.2.16-c54) | C49/C53 pooled Z train128→eval 双向 kernel ridge；明确 λ、训练拟合、1-based 行 rank 与 mapped 行列指标 | DEV | — |
| [§2.2.16 C55](../dev.md#sec-2.2.16-c55) | 原生 SigLIP 文本 right-pad/attention mask/末位 EOS 前提审计；位置、左右 pad、截断、词序/随机内容控制… | DEV | — |
| [§2.2.16 C56](../dev.md#sec-2.2.16-c56) | C42 pooler 文本教师改固定长度无 mask 物理末位+head；JEPA/C43/C46 mask 不变 | DEV | [NativePoolerDistill.lean][npd] |
| [§2.2.16 C57](../dev.md#sec-2.2.16-c57) | 仅取消 SigLIP 文本塔内部 key mask；下游 valid/SSM/统计不变；C56 关闭 | DEV | [EncoderPaddingInvariance.lean](../../lean-math/LeanMath/Encoder/EncoderPaddingInvariance.lean) |
| [§2.2.16 C59–C60](../dev.md#sec-2.2.16-c59) | Flickr Entities region-phrase 映射、同图多正例 ridge/置换/bootstrap；C49 复现第二窗口… | DEV | — |
| [§2.2.16 C61–C62/C65](../dev.md#sec-2.2.16-c65) | Flickr Entities 双 phrase/box 3×3 干预、57 对多框 cap1/2/4、CE 不敏感预检… | DEV | — |
| [§2.2.16 C63–C64/C67](../dev.md#sec-2.2.16-c63) | 完整解冻自建文本 frontend；初始分量 eval-only 恢复；C64 叠加 C46 token 方向保持… | DEV | [FrozenFrontendAblation.lean][ffa] |
| [§2.2.16 C66](../dev.md#sec-2.2.16-c66) | `txt_from_img` Q 支路 LIF/GELU 残差：LN/线性/hard reset 或 GELU/零初始化 | DEV | [ReaderSpikingAdapter.lean](../../lean-math/LeanMath/Encoder/ReaderSpikingAdapter.lean) |
| [§2.2.16 C68](../dev.md#sec-2.2.16-c68) | eval-only 缩放 reader 加性 q 残差：x=gq+norm1(h)，Q/K/V attention 不变；C66-GELU 主/第二窗口与 source16… | DEV | — |
| [§2.2.16 C69](../dev.md#sec-2.2.16-c69) | 文本 decoder-only bf16→fp32 同候选审计：CE 微小变化导致候选对重排、单行 rank 变化和少量 top1 改变… | DEV | — |
| [§2.2.16 C70](../dev.md#sec-2.2.16-c70) | 内容 dropout 双视图 cross-pred：replaced 目标、共用 source、B=1/g=4 奇偶 | DEV | [ModalDropoutViews.lean](../../lean-math/LeanMath/Encoder/ModalDropoutViews.lean) |
| [§2.2.16 C71](../dev.md#sec-2.2.16-c71) | Flickr train CE32 vs native valid/no-mask；gauss 秩亏/T≥d 下界 | DEV | [FiniteSampleGeometry.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/FiniteSampleGeometry.lean) |
| [§2.2.16 C72](../dev.md#sec-2.2.16-c72) | B=1 I2T/T2I cross-pred+reconstruction 分步 autograd；shared-core 余弦/范数比、标量对账、M̄ 快照恢复 | DEV | — |
| [§2.2.16 C73](../dev.md#sec-2.2.16-c73) | C66-GELU/4 个 B=1 eval 微批的加权 spectral/escape/higher/recon/cross/JEPA 分组梯度范数与 pairwise cos… | DEV | — |
| [§2.2.16 C74](../dev.md#sec-2.2.16-c74) | native/proj/frontend/head/Z × mean/last 的 train128→eval 教师 ridge… | DEV | — |
| [§2.2.16 C75](../dev.md#sec-2.2.16-c75) | P1 cross-pred masked-L1：区分 `Y_all` 与第二次 cm 实际命中 `Y_hit`… | DEV | [MaskedL1Prediction.lean](../../lean-math/LeanMath/Encoder/MaskedL1Prediction.lean) |
| [§2.2.16 C78](../dev.md#sec-2.2.16-c78) | C8 平方残差作用于 frontend.norm；文本/图像独立开关、rank-local；常数导数 −2 | DEV | [CenteredAnchorEnergyGate.lean][caeg] |
| [§2.2.16 C80](../dev.md#sec-2.2.16-c80) | 固定半正交投影 r=8 的 vech 协方差统计；mask+均值→预测干净 EMA 统计… | DEV | [MaskedStatPrediction.lean](../../lean-math/LeanMath/Encoder/MaskedStatPrediction.lean) |
| [§2.2.16 C81](../dev.md#sec-2.2.16-c81) | LIF 文本 offdiag 的 skip64/96 新窗口、length/置换/paired bootstrap… | DEV | — |
| [§2.2.16 C82](../dev.md#sec-2.2.16-c82) | 复用 C60 特征的跨图 chain 级 region-phrase 检索：同类型候选、chain 去重、5次 phrase 置换、面积/中心/随机基线与图像簇 bootstrap | DEV | — |
| [§2.2.16 C84](../dev.md#sec-2.2.16-c84) | C66-LIF 两 val 窗口的同类型×词数×首词×面积平衡跨图 chain；层内 chain 去重、同层全排列、跨图 donor 敏感性、面积/中心/解析随机基线、合并图像簇… | DEV | — |
| [§2.2.16 C86](../dev.md#sec-2.2.16-c86) | occurrence 修正；C66-GELU/LIF 同 seed 两变体 × skip0/64/128… | DEV | — |
| [§2.2.16 C88](../dev.md#sec-2.2.16-c88) | C66-LIF seed43/new-init 独立100步复核；复用 C86 occurrence、三窗口、AB 主层、跨图 donor 与七层敏感性；附 pooled/谱健康 | DEV | — |
| [§2.2.16 C89](../dev.md#sec-2.2.16-c89) | 新窗口 skip192/256；全部独立 other spans mask、同层跨图 donor、mask+donor、同链同词数异述与保守同义审核… | DEV | — |
| [§2.2.16 C90](../dev.md#sec-2.2.16-c90) | C86/C88 同107条 AB query、候选和 donor 的跨 seed/变体比较… | DEV | — |
| [§2.2.16 C91](../dev.md#sec-2.2.16-c91) | C66 GELU/LIF 的 clean/all/own patch 空间置换；两窗口 context/allmask CE32、decoder-fp32、配对 CI、候选一致性… | DEV | — |
| [§2.2.16 C92](../dev.md#sec-2.2.16-c92) | train occurrence/chain patch 并集、phrase-only source、mask query | DEV | [RegionTargetJepa.lean](../../lean-math/LeanMath/Encoder/RegionTargetJepa.lean) |
| [§2.2.16 C96](../dev.md#sec-2.2.16-c96) | C95 梯度审计后，将文本 target cross-CE 权重从共享 `cross_weight` 拆出；`None` 回退旧值… | DEV | — |
| [§2.2.16 C97](../dev.md#sec-2.2.16-c97) | 固定文本 query/目标/mask 的 own/other/zero 未加权 CE 梯度… | DEV | — |
| [§2.2.16 C98](../dev.md#sec-2.2.16-c98) | 同一参数点16个B=1样本组成4个g=4窗口；按micro_loss/g求平均梯度，报告窗口D_rel/R_gen及差/共同向量保留率κ_d/κ_c… | DEV | — |
| [§2.2.16 C99](../dev.md#sec-2.2.16-c99) | 同一16例的 CE 与正确 token 平均 logit 梯度；\(L=A-S\) 拆分，\((-d_L)^\top d_S=(-d_A)^\top d_S+\|d_S\|^2\)… | DEV | — |
| [§2.2.16 C100](../dev.md#sec-2.2.16-c100) | token 平均 logit 差 margin：L=softplus(m−S_o+S_a)… | DEV·默认关闭 | [TargetLogitMargin.lean](../../lean-math/LeanMath/Encoder/TargetLogitMargin.lean) |
| [§2.2.16 C111](../dev.md#sec-2.2.16-c111) | 先前 microbatch 至多 K 个 detached 图像源；同 query/target/CE mask 块平均 CE | DEV | [MultiSourceRanking.lean](../../lean-math/LeanMath/Encoder/MultiSourceRanking.lean) |
| [§2.2.16 C115](../dev.md#sec-2.2.16-c115) | C102固定16对矩阵的own/off/all-cell与训练配对分解；own、rotated_other… | DEV | — |
| [§2.2.16 C117](../dev.md#sec-2.2.16-c117) | 文本 CE 对 decoder 全参数梯度投影；δ=0 旧路径、δ=1 detached 阻断 | DEV | [CrossDecoderGradProjection.lean](../../lean-math/LeanMath/Encoder/CrossDecoderGradProjection.lean) |
| [§2.2.16 C126](../dev.md#sec-2.2.16-c126) | Lorentz 原点切空间 u=Log_O z：C=W+B、N−G/G−1 秩界、PR 缩放不变与低能量见证 | DEV | [TangentSpectralFrechet.lean](../../lean-math/LeanMath/Encoder/TangentSpectralFrechet.lean) |
| [§2.2.16 C128](../dev.md#sec-2.2.16-c128) | c>0 Lorentz 叶面外角恒等式 X(q²−1)−N²=c(XY−Z_s²)、切向弦/径向夹角；q=1 无定义 | DEV | [LorentzConeTransport.lean](../../lean-math/LeanMath/Encoder/LorentzConeTransport.lean) |
| [§2.2.16 C129](../dev.md#sec-2.2.16-c129) | 双曲 q≥1/q=1⇒相等、中点下降；加权 Fréchet 唯一极小 | DEV | [HyperbolicMeanAndConeOptimality.lean](../../lean-math/LeanMath/Encoder/HyperbolicMeanAndConeOptimality.lean) |
| [§2.2.16 C139](../dev.md#sec-2.2.16-c139) | 仅 token_spectral 的 PAC 门控可替换为等权 1/2；Adapt-M5 λ、lr、M̄/DDP/resume 不变 | DEV | [PacSpectralGate.lean](../../lean-math/LeanMath/Encoder/PacSpectralGate.lean) |
| [§2.2.16 C169](../dev.md#sec-2.2.16-c169) | d 维核心 attention 与双 reader Pre/Post-LN 重排 | DEV | [ResidualNormalization.lean](../../lean-math/LeanMath/Encoder/ResidualNormalization.lean) |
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

[cfa]: ../../lean-math/LeanMath/Encoder/CenteredFrozenAnchor.lean
[caeg]: ../../lean-math/LeanMath/Encoder/CenteredAnchorEnergyGate.lean
[cca]: ../../lean-math/LeanMath/Encoder/CenteredCosineAnchor.lean
[ffa]: ../../lean-math/LeanMath/Encoder/FrozenFrontendAblation.lean
[npd]: ../../lean-math/LeanMath/Encoder/NativePoolerDistill.lean

[cfa]: ../../lean-math/LeanMath/Encoder/CenteredFrozenAnchor.lean
[caeg]: ../../lean-math/LeanMath/Encoder/CenteredAnchorEnergyGate.lean
[cca]: ../../lean-math/LeanMath/Encoder/CenteredCosineAnchor.lean
[ffa]: ../../lean-math/LeanMath/Encoder/FrozenFrontendAblation.lean
[npd]: ../../lean-math/LeanMath/Encoder/NativePoolerDistill.lean
