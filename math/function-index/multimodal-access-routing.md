# 多模态接入、路由、槽位与共享/私有

> **关注问题**：多模态扩展与接入：共享/私有分解、通用 Z-Core、自适应/共享槽位、模态路由与梯度掩蔽、缺失模态、动态接入/退役、槽位专用路径与共享/私有信息计量。
> **lean-math 对应**：[`LeanMath/Encoder/`](../../lean-math/LeanMath/Encoder) · [`LeanMath/Reasoning/SharedZAlgebra.lean`](../../lean-math/LeanMath/Reasoning/SharedZAlgebra.lean)
> **相关实验方向**：[多模态接入、路由、槽位与对应性](../../docs/experiments/experiment-index/multimodal-access-routing.md) · [Gauge、故障隔离与可靠性门控](../../docs/experiments/experiment-index/gauge-fault-isolation.md) · [Encoder、主干与池化/序列结构](../../docs/experiments/experiment-index/encoder-trunk-pooling.md)
> **相关功能页**：[编码器、前端、主干与池化](encoder-trunk-pooling.md) · [规范帧、故障隔离与可靠性门控](gauge-fault-isolation.md) · [语义对齐、坐标帧与源接口](alignment-coordinate.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **19** 条（现行 0 / DEV 19 / 归档 0 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.16 C193](../dev.md#sec-2.2.16-c193) | 混合配对 batch 不切换数据，backward 后按 text/image/joint 选择参数梯度；shared core 仅 joint… | DEV | [ModalityUpdateScope.lean](../../lean-math/LeanMath/Encoder/ModalityUpdateScope.lean) · [SharedZAlgebra.lean](../../lean-math/LeanMath/Reasoning/SharedZAlgebra.lean) |
| [§2.2.55](../dev.md#sec-2.2.55) | ASV-D：`Z_priv`/`Z_shared` 对应私有厚前端与共享主干，可选槽位只是读出；统一 decoder 与 Z 轨迹；条件生成/概念/内容保持验证的任务内建反塌缩… | DEV | [ASVDCore.lean](../../lean-math/LeanMath/Encoder/ASVDCore.lean) |
| [§2.12](../dev.md#sec-2.12) | 共享/私有架构分解的最优性审计：薄接口 + 厚共享主干的推导与边界 | DEV | [SharedPrivateSplit.lean](../../lean-math/LeanMath/Encoder/SharedPrivateSplit.lean) |
| [§2.12.1](../dev.md#sec-2.12.1) | 设定：共享因子 $Y$ 与私有残差 $S_m$ | DEV | — |
| [§2.12.2](../dev.md#sec-2.12.2) | 预测信息分解 | DEV | — |
| [§2.12.4](../dev.md#sec-2.12.4) | 核心命题 D：分解严格支配两个极端 | DEV | — |
| [§2.12.7](../dev.md#sec-2.12.7) | 候选：厚模态接口与统一 Z 上的共享关系核心；默认去池化、任务 / 统计迁移、接口契约与恢复条件 | DEV | — |
| [§2.12.7 P0](../dev.md#sec-2.12.7-p0) | M3/MJEPA 方向梯度审计、C72 GELU 交叉引用、LIF 复验、I2T cp/CE 局部分量与 MJEPA mask 集合核对 | DEV | [EncoderPaddingInvariance.lean](../../lean-math/LeanMath/Encoder/EncoderPaddingInvariance.lean) · [MaskedJepaLoss.lean](../../lean-math/LeanMath/Encoder/MaskedJepaLoss.lean) · [SharedZBoundary.lean](../../lean-math/LeanMath/Encoder/SharedZBoundary.lean) |
| [§2.15](../dev.md#sec-2.15) | 任意模态通用 Z-Core：单一共享 set reader、类型/时间/版本记忆、空源与置换、条件值梯度、非单射、O(K) 模块数与冻结+路由隔离；核心 Lean 已过… | DEV | [UniversalZCore.lean](../../lean-math/LeanMath/Encoder/UniversalZCore.lean) |
| [§2.15.2](../dev.md#sec-2.15.2) | 共享 set reader、Z 唯一内容接口与记忆时间/版本/未来隔离 | DEV | — |
| [§2.15.3](../dev.md#sec-2.15.3) | 可学习值路径、空源零梯度与非单射边界 | DEV | — |
| [§2.15.4](../dev.md#sec-2.15.4) | O(K) 模块增量、P/U 双轨、旧参数冻结与旧路由隔离 | DEV | — |
| [§2.15.5](../dev.md#sec-2.15.5) | B=1、恢复、三档/GPU 成本与替代构造 | DEV | — |
| [§2.15.7](../dev.md#sec-2.15.7) | 数学审查：共同坐标/度量非唯一、Z 信息上限、Bayes 单调性与 softmax 新源稀释、无配对对应不可辨识、单正例假负例、token 级监督；接口可行不等于语义对齐 | DEV | — |
| [§2.15.8](../dev.md#sec-2.15.8) | 路由/Adapter：旧 query 白名单与路由隔离、模态内 softmax + 模态级门控、独立零门控残差、缺失模态协议、冻结/EMA/DDP 验收… | DEV | — |
| [§2.15.9](../dev.md#sec-2.15.9) | 自适应变长槽位：保留完整 token、Mmax 候选 + 每样本 Kb/slot_valid、离散选择边界、Z 重构覆盖与 capacity_cap 回退、P/U 监督、成本与… | DEV | — |
| [§2.2.299](../dev.md#sec-2.2.299) | 通用多相机/可变基线接入：相机观测为同一视觉模态的变长集合，不用离散 eye/camera ID；任意条件索引 C 下两通道只差正交旋转，跨视角配对统一全局规范；未实现/未预注册 | DEV | [GeometryAgnosticViewAlignment.lean](../../lean-math/LeanMath/Encoder/GeometryAgnosticViewAlignment.lean) |
| [§2.2.300](../dev.md#sec-2.2.300) | GGA Phase 0 多相机接入：相对位姿/时间条件规范不变、变长视角集合置换等变；共享 Z 同状态预测器仅退化为规范旋转；评测协议草案；未实现/未预注册 | DEV | [GeometryConditionedViewFusion.lean](../../lean-math/LeanMath/Encoder/GeometryConditionedViewFusion.lean) |
| [§2.2.325](../dev.md#sec-2.2.325) | 模态无关统一训练协议（P1+P3）：未来音频等新模态通过新增 `ModalitySpec` 与 `TaskSpec` 接入，不改引擎；协议层新增任务只增加自身项、不引用新模态的旧任务定义/掩码/损失/权重不变（U10）；仍不保证自动对齐或无配对迁移 | DEV | [UnifiedTaskProtocol.lean](../../lean-math/LeanMath/Reasoning/UnifiedTaskProtocol.lean) |
| [§2.2.340](../dev.md#sec-2.2.340) | txt_from_img reader attention 温度锐化：仅 `CrossModalReader` logits 除以 τ（τ=1 旧 SDPA 逐位不变）；两点 softmax 对比系数单调；opt-in 默认 1.0，无新参数；A826/P022 证据 + E083 已执行 FAIL/停止（G0/G1/G3 PASS、G2 主内容端点 CI 下界略<0；不默认化） | DEV | [ReaderAttnTemp.lean](../../lean-math/LeanMath/Encoder/ReaderAttnTemp.lean) |
| [§2.2.343](../dev.md#sec-2.2.343) | Grounded Region Attention Supervision（GRA）：GPT-P target 短语位置的 `txt_from_img` reader query→source 注意力区域质量监督 `−log Σ_{j∈R_p}a_j`（区域标签 `region_patch_indices` 仅训练 loss 监督、推理不用；无新参数/无 decoder/量化/batch 统计；λ_reg=0 逐位旧路径）；Lean `GroundedRegionAttention.lean` GRA-1..7；A830 证据 ΔR²(region)=+.00123 5/5 split 但固定余弦 attn 未读出；未实现/未训练/未开 E（协议 D015） | DEV | [GroundedRegionAttention.lean](../../lean-math/LeanMath/Reasoning/GroundedRegionAttention.lean) |
| [§2.2.347](../dev.md#sec-2.2.347) | Decoder Grounded Region Readout（DGRA）：在 standard cross-text 路径监督 decoder SourceCrossAttention 的区域 patch 注意力质量 `−log P_p`（`P_p=Σ_{j∈R_p}a_{p,j}`）；源标签仅训练期、无新参数/无 batch 统计/λ=0 旧路径；Lean `DecoderRegionReadout.lean` DGRA-1..3（支持不变性/链式组合）；与 E099 reader GRA 不同层；CPU 11/11；未预注册/未训练 | DEV | [DecoderRegionReadout.lean](../../lean-math/LeanMath/Reasoning/DecoderRegionReadout.lean) |
