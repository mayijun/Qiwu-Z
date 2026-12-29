# 编码器、前端、主干与池化

> **关注问题**：编码结构：双编码器与上下文、前端翻译层、维度 d/规模选型、主干家族（hybrid/transformer/mamba）与深度、池化/序列结构、padding/valid、Looped/CARO/关系场候选、时间控制 token。
> **lean-math 对应**：[`LeanMath/Encoder/`](../../lean-math/LeanMath/Encoder)
> **相关实验方向**：[Encoder、主干与池化/序列结构](../../docs/experiments/experiment-index/encoder-trunk-pooling.md) · [归一化、中心化与尺度/温度](../../docs/experiments/experiment-index/normalization-scaling.md) · [多模态接入、路由、槽位与对应性](../../docs/experiments/experiment-index/multimodal-access-routing.md)
> **相关功能页**：[多模态接入、路由、槽位与共享/私有](multimodal-access-routing.md) · [语义对齐、坐标帧与源接口](alignment-coordinate.md) · [损失目标、跨模态 CE、对比与蒸馏](loss-objective.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **34** 条（现行 2 / DEV 31 / 归档 1 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.1](../active.md#sec-2.2.1) | 双编码器与上下文构造 | 现行 | — |
| [§2.2.5](../dev.md#sec-2.2.5) | 编码器主干的候选选型（测试不理想时的备选路径） | DEV | — |
| [§2.2.7](../active.md#sec-2.2.7) | 前端翻译层设计与潜空间维度 $d$ 的跨规模选型 | 现行 | [EmbeddingLowRankInit.lean](../../lean-math/LeanMath/Encoder/EmbeddingLowRankInit.lean) |
| [§2.2.14.22](../dev.md#sec-2.2.14.22) | Encoder pad 不变、变长 cross-attention 与空 source：反例、条件性证明及文本/reader 接口；完整下游仍 DEV | DEV | [EncoderPaddingInvariance.lean](../../lean-math/LeanMath/Encoder/EncoderPaddingInvariance.lean) |
| [§2.2.14.32](../dev.md#sec-2.2.14.32) | C195c SSM 扫描分支残差缩放：\(x+\alpha\,scan+\mathrm{mlp}\)，α=1 旧行为、α=0 去扫描；Lean 证零分支、前缀线性、幅度界；谱夹层不变… | DEV | — |
| [§2.2.63](../dev.md#sec-2.2.63) | no-mask 跨模态 ridge 的 pad 位置反事实：valid/no-mask/padpos0/lastvalid/pad→maskid；有效 ID 与下游 valid 不变 | DEV | — |
| [§2.2.67](../dev.md#sec-2.2.67) | SSM 扫描分支 C/D/RMS 读出、c=2σ 零初始化、旧 ckpt 迁移、初始化/LR 分组与 B=1/GPU 成本边界 | DEV | [SSMReadout.lean](../../lean-math/LeanMath/Encoder/SSMReadout.lean) |
|  [§2.2.142](../archive.md#sec-2.2.142)  |  冻结文本连接器的低秩旁路适配（TCA）  |  归档  |  —  |
| [§2.2.181](../dev.md#sec-2.2.181) | 时间作为可选控制 token：四钟分离、内容/控制隔离、注意力分母效应、时变 PSCO 跟踪界、decoder 时间 query 与效率/兼容门禁 | DEV | [TimeControlToken.lean](../../lean-math/LeanMath/Encoder/TimeControlToken.lean) |
| [§2.9](../dev.md#sec-2.9) | 替代结构：CARO——把「按 ρ 丢/留 → 落入 Z → 在 Z 中对齐并推理」折叠为单一门控结合扫描态 | DEV | [AssociativeMemory.lean](../../lean-math/LeanMath/Encoder/AssociativeMemory.lean) |
| [§2.9.3](../dev.md#sec-2.9.3) | 复杂度对比（追平 / 超越 Transformer 与 Mamba） | DEV | — |
| [§2.9.4](../dev.md#sec-2.9.4) | 长程注意力：维持并超越 | DEV | — |
| [§2.9.6](../dev.md#sec-2.9.6) | Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理） | DEV | — |
| [§2.10](../dev.md#sec-2.10) | 替代结构：Looped Encoder——把「$E$ 主干 $\to$ $Z$」的前馈链折叠为权重共享的内部循环 | DEV | [LoopedEncoder.lean](../../lean-math/LeanMath/Encoder/LoopedEncoder.lean) |
| [§2.10.2](../dev.md#sec-2.10.2) | 线性化骨架与收敛（DEQ 极限） | DEV | — |
| [§2.10.3](../dev.md#sec-2.10.3) | 收益与代价：参数 / 算力 / 串行深度 / 显存 | DEV | — |
| [§2.10.4](../dev.md#sec-2.10.4) | 主要代价：梯度衰减与有效信用分配深度 | DEV | — |
| [§2.10.5](../dev.md#sec-2.10.5) | 表达力包含：回环 = 同深度前馈的权重绑定对角 | DEV | — |
| [§2.10.7](../dev.md#sec-2.10.7) | Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理） | DEV | — |
| [§2.13](../dev.md#sec-2.13) | 主干家族与深度的条件最优性审计：transformer / mamba / hybrid + 层数 depth | DEV | [BackboneArchitecture.lean](../../lean-math/LeanMath/Encoder/BackboneArchitecture.lean) |
| [§2.13.1](../dev.md#sec-2.13.1) | 三类算子的数学刻画 | DEV | — |
| [§2.13.2](../dev.md#sec-2.13.2) | 命题 C：复杂度交叉 | DEV | — |
| [§2.13.3](../dev.md#sec-2.13.3) | 命题 N：无免费午餐——没有家族无条件最优 | DEV | — |
| [§2.13.4](../dev.md#sec-2.13.4) | 命题 B 与深度：局部混合的 reach 展宽下界+ 对当前全局主干的诚实区分 | DEV | — |
| [§2.13.5](../dev.md#sec-2.13.5) | Hybrid 的条件最优性 + 可行性结论 | DEV | — |
| [§2.14](../dev.md#sec-2.14) | 动态关系场：低秩乘性门控关系算子的置换 / mask、幅度与条件收缩、复杂度、Lean 边界和实验否决条件（未接入生产） | DEV | [RelationField.lean](../../lean-math/LeanMath/Encoder/RelationField.lean) |
| [§2.14.2](../dev.md#sec-2.14.2) | 置换、有效位与空集合契约 | DEV | — |
| [§2.14.3](../dev.md#sec-2.14.3) | 幅度界与源扰动界 | DEV | — |
| [§2.14.4](../dev.md#sec-2.14.4) | 阻尼迭代的收缩边界 | DEV | — |
| [§2.14.5](../dev.md#sec-2.14.5) | 非单射与梯度可达性边界 | DEV | — |
| [§2.14.6](../dev.md#sec-2.14.6) | 复杂度、参数与 GPU 路径 | DEV | — |
| [§2.2.243](../dev.md#sec-2.2.243) | semantic-pool 输出端因果去共模：因子化平移恒等式、RTA 梯度分离、残余均值能量占比上界与 C746 候选 | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.297](../dev.md#sec-2.2.297) | 零均值 Token 低秩连接器适配器（MT-LRA）：冻结 connector token 输出逐样本中心化 + 零初始化低秩残差（固定正交基），保留 token 均值；Lean 不变量 + C910 100 步两臂 pilot B1 主门 FAIL/方向关闭；默认仍关闭 | DEV（已关闭，不重试） | [ConnectorTokenAdapter.lean](../../lean-math/LeanMath/Encoder/ConnectorTokenAdapter.lean) |
| [§2.2.302](../dev.md#sec-2.2.302) | 主流逐维 gain RMSNorm（`core_norm_kind="rms"`）：无中心化/无 bias、逐维 γ 校准；正齐次、非中心化、逐维 gain 不保一般正交帧等变（2 维 Lean witness）、B=1 无 batch 统计与秩边界；已实现 opt-in，默认仍 layernorm | DEV | [ScalarFrameTrunk.lean](../../lean-math/LeanMath/Encoder/ScalarFrameTrunk.lean) |
| [§2.2.303](../dev.md#sec-2.2.303) | mHC n=2 双随机残差混合特例：`B(a)` 均值守恒、特征值 `1/2a−1`、乘积封闭、`a=1/2` 差模消除坍缩、max-范数非扩张与 hidden 帧兼容；Lean 6 条；仅推导未实现 | DEV | [ResidualHyperConnection2.lean](../../lean-math/LeanMath/Encoder/ResidualHyperConnection2.lean) |
| [§4.1.20](../dev.md#sec-4.1.20) | 冻结 SigLIP2 文本塔分段编码与长文本条件槽：按 W=64 分段、段内局部位置、投影后 p≥W 正弦全局位置门；前 W 位与单段路径逐位一致；opt-in `text_tower_segment` 默认关 | DEV | [LongTextSegment.lean](../../lean-math/LeanMath/Reasoning/LongTextSegment.lean) |
| [§2.2.324](../dev.md#sec-2.2.324) | LN 中心化与激活邻接归一化（AN/PN）的宽度、信息代价：`LN=RMSN∘P_d`、中心化投影核/正交帧协变边界、有限宽度障碍、Transformer 宽度下限推导；Lean 草稿已验证（无占位证明），未实现/未预注册 | DEV | [NormalizationWidthBounds.lean](../../lean-math/scratch/NormalizationWidthBounds.lean) |
