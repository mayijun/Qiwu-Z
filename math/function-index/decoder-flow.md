# Decoder、源消费、Flow Matching 与生成

> **关注问题**：解码与生成：decoder 源消费必要条件/源残差/skip/源 cross-attention（M4/M4b/预算变体）、文本/图像 decoder 输出、patch 条件 flow、Flow Matching/OT/Euler/黎曼近似、Looped Z-Flow、system 0/1/2、验证器搜索与条件路径（CEC）、生成轨迹。
> **lean-math 对应**：[`LeanMath/Decoder/`](../../lean-math/LeanMath/Decoder) · [`LeanMath/InfoTheory/`](../../lean-math/LeanMath/InfoTheory)
> **相关实验方向**：[Decoder 源消费、reader 与源条件通路](../../docs/experiments/experiment-index/decoder-source.md) · [Decoder 文本输出、LM Head 与生成解码](../../docs/experiments/experiment-index/decoder-output-head.md) · [动力学、Flow/Score、动作与轨迹](../../docs/experiments/experiment-index/dynamics-flow-action.md)
> **相关功能页**：[语义对齐、坐标帧与源接口](alignment-coordinate.md) · [读出、探针、检索与文本输出头](readout-probe.md) · [区域—短语 Grounding 与区域源选择性](region-grounding.md) · [损失目标、跨模态 CE、对比与蒸馏](loss-objective.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **54** 条（现行 7 / DEV 43 / 归档 3 / 混合 1）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.16 C120](../dev.md#sec-2.2.16-c120) | 图像重建 `pixel_mean` 与 `patch_sum_mean` 的有限输出计数/梯度倍数；固定训练集 RGB 仿射只作用于 decoder 输出和重建目标… | DEV | [ImageReconReduction.lean](../../lean-math/LeanMath/Decoder/ImageReconReduction.lean) |
| [§2.2.60](../dev.md#sec-2.2.60) | 文本条件生成的边际图像源先验、clean-Z decoder-only SFT 与 final token 原型；与 C259 早期层配对结构合并后的信息保持问题 | DEV | — |
| [§2.2.76](../dev.md#sec-2.2.76) | 同一 predictor 节点上的 I→T 条件生成 | DEV | [SamePointGeneration.lean](../../lean-math/LeanMath/Decoder/SamePointGeneration.lean) |
| [§2.2.86](../archive.md#sec-2.2.86) | 源交换重建 margin：让 decoder 必须使用源模态 | 归档 | — |
| [§2.2.90](../archive.md#sec-2.2.90) | 源 token 直连 decoder：汇聚核、逐 token 梯度秩与 C332/C337 | 归档 | — |
| [§2.2.133](../archive.md#sec-2.2.133) | slot 专用 Q/K/V 与 decoder 独立通路：源选择、汇聚核与梯度连通的分界 | 归档 | [SlotKVDecoderPath.lean](../../lean-math/LeanMath/Encoder/SlotKVDecoderPath.lean) |
| [§2.2.165](../dev.md#sec-2.2.165) | reader 尾部旁路：把 attention 消息直接接到 decoder 输入 | DEV | — |
| [§2.2.187](../dev.md#sec-2.2.187) | 解码器源消费的必要条件：同 Z 不可分辨、不同 Z 不保证消费 | DEV | [DecoderSourceUse.lean](../../lean-math/LeanMath/InfoTheory/DecoderSourceUse.lean) |
| [§2.2.188](../dev.md#sec-2.2.188) | 源条件 logit 残差：保护帧闭式读出作为 decoder 的加性源项 | DEV | [SourceLogitResidual.lean](../../lean-math/LeanMath/InfoTheory/SourceLogitResidual.lean) |
| [§2.2.194](../dev.md#sec-2.2.194) | Decoder hidden 源残差直通 `h_out=h+α z_reader` | DEV | [DecoderSourceSkip.lean](../../lean-math/LeanMath/InfoTheory/DecoderSourceSkip.lean) |
| [§2.2.198](../dev.md#sec-2.2.198) | Decoder 源 cross-attention 残差：目标 hidden 直接读取源 Z token | DEV | [DecoderSourceCrossAttn.lean](../../lean-math/LeanMath/InfoTheory/DecoderSourceCrossAttn.lean) |
| [§2.2.203](../dev.md#sec-2.2.203) | Pre-decoder source cross-attention 残差 | DEV | [DecoderSourceCrossAttnPre.lean](../../lean-math/LeanMath/InfoTheory/DecoderSourceCrossAttnPre.lean) |
| [§2.2.209](../dev.md#sec-2.2.209) | Decoder source cross-attention 残差范数硬上界 | DEV | [DecoderSourceCrossAttnCap.lean](../../lean-math/LeanMath/InfoTheory/DecoderSourceCrossAttnCap.lean) |
| [§2.2.211](../dev.md#sec-2.2.211) | Decoder source cross-attention 残差软饱和上界 | DEV | [DecoderSourceCrossAttnSoftCap.lean](../../lean-math/LeanMath/InfoTheory/DecoderSourceCrossAttnSoftCap.lean) |
| [§2.2.212](../dev.md#sec-2.2.212) | Decoder source cross-attention 余弦归一化 Q/K：有界 logit 与注意力覆盖下界 | DEV | [CosineSourceAttention.lean](../../lean-math/LeanMath/InfoTheory/CosineSourceAttention.lean) |
| [§2.2.213](../dev.md#sec-2.2.213) | Decoder source cross-attention 固定线性残差增益 `g=ρ`：保留源差分幅度序 | DEV | [LinearSourceGain.lean](../../lean-math/LeanMath/InfoTheory/LinearSourceGain.lean) |
| [§2.2.214](../dev.md#sec-2.2.214) | 余弦 Q/K 覆盖 × 固定线性残差增益 `g=ρ` 组合 | DEV | [CosineLinearSourceGain.lean](../../lean-math/LeanMath/InfoTheory/CosineLinearSourceGain.lean) |
| [§2.2.216](../dev.md#sec-2.2.216) | 有界线性 cross-attn 残差：RMSNorm(V)+Frobenius 归一化 out_proj 的输出预算 | DEV | [BoundedLinearSource.lean](../../lean-math/LeanMath/InfoTheory/BoundedLinearSource.lean) |
| [§2.2.221](../dev.md#sec-2.2.221) | Decoder message 源内容线：源 token max-pool 内容线与凸组合预算（C） | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§3.21](../dev.md#sec-3.21) | 源条件残差生成：冻结基座 + 正对照标定的残差（基座/残差精确加性分解、线性验证器下基座抵消、Cauchy–Schwarz 预算、正交残差无效、常数残差退化）；未实现 | DEV | [ConditionPathEncoding.lean](../../lean-math/LeanMath/Decoder/ConditionPathEncoding.lean) · [SourceConditionedResidual.lean](../../lean-math/LeanMath/Decoder/SourceConditionedResidual.lean) |
| [§3.22](../dev.md#sec-3.22) | 验证器搜索的条件生成：低秩残差的 best-of-K 蒸馏（soft 权重凸组合、best-of-K 非 one-shot 证书、逐臂 oracle 上界、源置换选择零模型）；未实现 | DEV | [VerifierSearchedGeneration.lean](../../lean-math/LeanMath/Decoder/VerifierSearchedGeneration.lean) |
| [§3.23](../dev.md#sec-3.23) | 非局部生成候选的验证器选择：流拒绝采样蒸馏（零展布⇒零增益、选择增益≤极差、soft 权重指数倾斜、源置换选择零模型）；未实现 | DEV | [SelectionAmplification.lean](../../lean-math/LeanMath/Decoder/SelectionAmplification.lean) |
| [§3.24](../dev.md#sec-3.24) | 条件路径的居中-投影-门控编码（CEC）：冻结均值/尺度/公共主方向，条件只保留特异分量，旁路不扰动 Z 契约；未实现 | DEV | [ConditionPathEncoding.lean](../../lean-math/LeanMath/Decoder/ConditionPathEncoding.lean) |
| [§3.24.1](../dev.md#sec-3.24.1) | 诊断：条件被公共模态占满，问题在条件内容而非读出 | DEV | — |
| [§3.24.2](../dev.md#sec-3.24.2) | 方案：中心化 + 公共子空间投影 + 逐 token 门控 + 旁路编码器；B=1/GPU | DEV | — |
| [§3.24.3](../dev.md#sec-3.24.3) | 命题 C1–C6：信息不变、无免费午餐、正交保能量、公共占比前提、B=1、契约不变 | DEV | — |
| [§4.1](../active.md#sec-4.1) | Flow Matching 潜空间生成 | 混合 | — |
| [§4.1.1](../active.md#sec-4.1.1) | 概率路径与线性（OT）插值 | 现行 | — |
| [§4.1.2](../active.md#sec-4.1.2) | 速度场与回归目标 | 现行 | — |
| [§4.1.3](../active.md#sec-4.1.3) | 时间嵌入 | 现行 | — |
| [§4.1.4](../active.md#sec-4.1.4) | Euler 采样：从噪声积分到潜变量 | 现行 | — |
| [§4.1.5](../dev.md#sec-4.1.5) | 曲率与直线性：CoT 潜流的最短路径 | DEV | — |
| [§4.1.6](../dev.md#sec-4.1.6) | 黎曼流匹配（Riemannian Flow Matching）备选：数学意义与 GPU 友好性 | DEV | — |
| [§4.1.7](../active.md#sec-4.1.7) | 黎曼流匹配的 GPU 友好近似（retraction-based） | 现行 | [Retraction.lean](../../lean-math/LeanMath/Decoder/Retraction.lean) |
| [§4.1.8](../dev.md#sec-4.1.8) | 反向合成（自举）：用模型自身轨迹 + 硬反馈过滤生成训练数据 | DEV | — |
| [§4.1.9](../active.md#sec-4.1.9) | C161 图像输出空间 patch 条件 flow：直线路径、有效元素速度 MSE、共享 decoder 主干与独立 adapter、Euler 采样、B=1 边界 | 现行 | [ImageConditionalFlow.lean](../../lean-math/LeanMath/Decoder/ImageConditionalFlow.lean) |
| [§4.1.10](../dev.md#sec-4.1.10) | 两套几何与步数预算：P1 纤维平坦性（可见商恒零曲率）、P2 容量守恒（NFE×Lipschitz 不可凭空减少）；P1.4′ 收窄适用范围：r=d 时无零长纤维… | DEV | [PullbackGeometry.lean](../../lean-math/LeanMath/Decoder/PullbackGeometry.lean) · [CapacityBudget.lean](../../lean-math/LeanMath/InfoTheory/CapacityBudget.lean) |
| [§4.1.11](../dev.md#sec-4.1.11) | 对齐给出的是商结构，不是度量（P3）：样本 Gram 下曲率不可辨识、纤维一致性判据、集合值文本的率分配；P3.9 备注给出对齐/反塌缩的几何读法（一条度量真信号 + 环境塑形… | DEV | [FiberTolerance.lean](../../lean-math/LeanMath/Decoder/FiberTolerance.lean) · [CapacityBudget.lean](../../lean-math/LeanMath/InfoTheory/CapacityBudget.lean) |
| [§4.1.12](../dev.md#sec-4.1.12) | Looped Z-Flow：速度场深度回环、深度坐标 \(s\) 与 flow 时间 \(t\) 分离、逐步速度监督、不动点误差与 flow 积分误差分解 | DEV | [LoopedFlowDepth.lean](../../lean-math/LeanMath/Decoder/LoopedFlowDepth.lean) |
| [§4.1.13](../dev.md#sec-4.1.13) | system 0/1/2 作为 z 轨迹预算：深度截断、目标偏差、度量排序/约束投影与候选选择不可互相替代；V0–V6 与 C575 首轮… | DEV | [TrajectoryBudget.lean](../../lean-math/LeanMath/Reasoning/TrajectoryBudget.lean) |
| [§4.1.14](../dev.md#sec-4.1.14) | 无噪 Z 状态路径输运（SPT）与 PSCO 校准：路径/掩码/区域终点边界、loop 深度 K 与步长 Δ、SSM 扫描边界；Lean T1–T41；opt-in 已接入默认关，C974 100+200 步 stop_record_200 | DEV | [ZStatePathTransport.lean](../../lean-math/LeanMath/Reasoning/ZStatePathTransport.lean) · [ZStatePathTransportAdvanced.lean](../../lean-math/LeanMath/Reasoning/ZStatePathTransportAdvanced.lean) |
| [§4.1.15](../dev.md#sec-4.1.15) | 源条件 AdaLN：decoder 每 block pre-LN 有界仿射调制 + 源 masked mean 摘要；零初始化恒等、有界、K 层复合界；opt-in 默认关，C977 100 步 screen stop_record | DEV | [SourceAdaLN.lean](../../lean-math/LeanMath/Reasoning/SourceAdaLN.lean) |
| [§4.1.16](../dev.md#sec-4.1.16) | 多层逐块 token-level 源条件重读（MLSR）：decoder 每 block 独立零初始化源 cross-attn 残差 + 外层有界 gate，保留旧 final SCA；Lean T1–T4/S1–S2；主树 opt-in/CPU 测试通过、2026-12-25 默认开，C984 未运行 | DEV | [SourceReRead.lean](../../lean-math/LeanMath/Reasoning/SourceReRead.lean) |
| [§4.1.18](../dev.md#sec-4.1.18) | 内容掩码文本目标：chat_template 下 assistant caption content mask 统一文本 CE/统计/pooling/教师 gather；T1–T4；旧协议 m=v 退化 | DEV | [ContentMasked.lean](../../lean-math/LeanMath/Reasoning/ContentMasked.lean) |
| [§4.1.19](../dev.md#sec-4.1.19) | 编码器条件段与 Z token 槽协议：condition/content/control 三分、模板不变性、条件保持 query 掩码、条件优先截断与响应掩码 CE；T1–T7；opt-in 协议默认关 | DEV | [ConditionSegmentProtocol.lean](../../lean-math/LeanMath/Reasoning/ConditionSegmentProtocol.lean) |
| [§2.2.237](../dev.md#sec-2.2.237) | 区域不动点框架：条件 Flow 从 $Z_1$ 到 $R(c)$ 的路径凸性/精确 Euler 端点，及条件 PSCO 投影与文本区域目标（与 §4.1/§3.7.3 衔接） | DEV | [RegionConditionedTransport.lean](../../lean-math/LeanMath/Reasoning/RegionConditionedTransport.lean) |
| [§2.2.238](../dev.md#sec-2.2.238) | Z 轨迹方向与输入角色：前向时间 rollout、条件变换方向、视频/机器人输入组合与中间反馈修正（与 §2.2.237/§4.1 衔接） | DEV | [TrajectoryDirection.lean](../../lean-math/LeanMath/Reasoning/TrajectoryDirection.lean) |
| [§2.2.239](../dev.md#sec-2.2.239) | 相对条件：相对位移区域 \(R(c;Z_1)=Z_1+D(c)\)、幅度控制/零位移特例、相对投影与相对条件 Flow 端点、方向互斥判据（与 §2.2.237/§2.2.238 衔接） | DEV | [RelativeRegion.lean](../../lean-math/LeanMath/Reasoning/RelativeRegion.lean) |
| [§2.2.240](../dev.md#sec-2.2.240) | 条件 Z 漂移场：正/负样本核均值偏移、反对称平衡、stop-grad 损失恒等、有限样本零场与两点塌缩反例、满秩核/场矩阵可辨识充分条件、队列 staleness 与 C730 Stage A 已跑 fail（G1；与 §2.2.237/§3.9 衔接） | DEV | [DriftingField.lean](../../lean-math/LeanMath/Reasoning/DriftingField.lean) |
| [§2.2.241](../dev.md#sec-2.2.241) | 连续条件参数 Z 变换：平滑光度变换、条件 PSCO/Flow transport、端点改进判据、seen 插值 vs heldout 外推边界、可见+masked λ 与 B=1 小批量边界；Lean `ContinuousConditionTransport`；C741 预注册未运行（与 §2.2.237–§2.2.240/§4.1 衔接） | DEV | [ContinuousConditionTransport.lean](../../lean-math/LeanMath/Reasoning/ContinuousConditionTransport.lean) |
| [§2.2.253](../dev.md#sec-2.2.253) | 条件 Flow 线性插值泄漏：`z_t=(1-t)z1+t z2` 且输入含 `z1` 时 `(z_t-z1)/t=z2-z1` 条件冗余（Lean `RegionConditionedTransport`）；C763 只读诊断 C744/C740 历史与 heldout OOD 边界 | DEV | [RegionConditionedTransport.lean](../../lean-math/LeanMath/Reasoning/RegionConditionedTransport.lean) |
| [§4.2](../active.md#sec-4.2) | 与本模型实现的对齐 | 现行 | — |
| [§4.3](../dev.md#sec-4.3) | GPU 并行实现：离散瓶颈与条件后验 | DEV | — |
| [§4.4](../dev.md#sec-4.4) | 噪声作为熵源：为什么后验采样必须从噪声出发 | DEV | — |
| [§4.5](../dev.md#sec-4.5) | 关系 vs 通路的计算复杂度分离 | DEV | — |
| [§4.6](../dev.md#sec-4.6) | 一致性约束：后验采样不漂出纤维（plan P1） | DEV | — |
| [§2.2.289](../archive.md#sec-2.2.289) | 读者源残差注意力（RSRA，ARCHIVE）：reader 只读零和残差 r、decoder/CE 读全 Z；无新参数；Lean 9；C875 100 步 PASS、C876 200 步 zeroattn 转负 FAIL 归档不重试 | ARCHIVE（关闭；默认关） | [ReaderSourceResidual.lean](../../lean-math/LeanMath/Encoder/ReaderSourceResidual.lean)（9 条） |
| [§2.2.290](../archive.md#sec-2.2.290) | 解码器直连源值残差化（DSVR）：只对 SourceCrossAttention 的 V 投影按有效源 token 去均值（K/权重、reader、CE 源不变）；无新参数/state，默认关；Lean 9 条通过；C878 100 步 `pilot_fail_stop_100` 关闭 | ARCHIVE（C878 关闭；默认关；禁止重试） | [DecoderSourceValueResidual.lean](../../lean-math/LeanMath/Encoder/DecoderSourceValueResidual.lean)（9 条） |
| [§2.2.291](../archive.md#sec-2.2.291) | 解码器直连源键残差化（DSKR）：只对 SourceCrossAttention 的 K 投影按有效源 token 去均值，V/reader/CE 保留完整 Z；要求 cosine qk；无新参数/state，默认关；Lean 11 条；C879 screen 26/26 PASS；C880 100 步 `pilot_fail_stop_100`（G2 own CE +0.03747 超门）关闭 | ARCHIVE（C880 关闭；默认关；禁止重试） | [DecoderSourceKeyResidual.lean](../../lean-math/LeanMath/Encoder/DecoderSourceKeyResidual.lean)（11 条） |
| [§2.2.292](../archive.md#sec-2.2.292) | 可学习逐头凸混合源注意力路由（LARM-SCA，ARCHIVE）：每头 gate 混合完整 K 与去均值残差 K 消息；Lean 17；C881 100 步 own CE +.0948、zeroattn 转负 FAIL 关闭 | ARCHIVE（C881 关闭；默认关） | [DecoderSourceKeyMix.lean](../../lean-math/LeanMath/Encoder/DecoderSourceKeyMix.lean)（17 条） |
| [§2.2.293](../archive.md#sec-2.2.293) | 余弦对齐门控源消息幅度残差（CAG-SM，ARCHIVE）：`g_t=2σ(a cos(h_t,m_t)+b)` 缩放 out_proj 后消息，`a=b=0` 恒等；Lean 30；C882 100 步 G2 own CE +.1194、G3 shared +.31% FAIL 关闭 | ARCHIVE（C882 关闭；默认关） | [DecoderSourceCosGate.lean](../../lean-math/LeanMath/Encoder/DecoderSourceCosGate.lean)（30 条） |
| [§2.2.295](../dev.md#sec-2.2.295) | 算子不确定性下的 decoder source 读出（OUSR，DEV）：op-norm ball Δ≤ρ 下 worst-case 残差、零源边界与 rank-one 径向收缩；条件候选 OUSR-RC；Stage 0 审计后冻结，未实现 | DEV（Stage 0 冻结；未实现） | — |
| [§2.2.296](../archive.md#sec-2.2.296) | 上下文条件化正交源读出帧（CCOSF，DEV）：在 decoder source 消息 `m_t` 后插入逐 token 分块对角正交帧 `m_eff=R(θ_t)m_t`，`θ_k=w_kᵀh_t` 零初始化恒等，仅新增 `r×d` 角度矩阵；保持范数、禁止标量幅度收缩、径向一阶为零，配固定校准批接受/回退；约束符合性表 A1–D6（C1/C3/D1/D5 待做）；未实现/未预注册/未改默认 | 归档 | [DecoderSourceOrthogonalFrame.lean](../../lean-math/LeanMath/Encoder/DecoderSourceOrthogonalFrame.lean)（21 条） |
| [§2.2.329](../dev.md#sec-2.2.329) | SPT 语义目标 + decoder 侧 fiber 细节流（`SptFiberDecoder`）：base 固定 z*，fiber 从高斯噪声 rectified flow 到细节目标并渲染 `base + fiber residual`，不注入共享 Z、不经过无噪点 (z*,0)；非塌缩惩罚/stopgrad/纤维距离诊断；opt-in 默认关闭，未预注册 | DEV | [SptDetailResidual.lean](../../lean-math/LeanMath/Reasoning/SptDetailResidual.lean) |
