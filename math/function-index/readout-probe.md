# 读出、探针、检索与文本输出头

> **关注问题**：表示如何读出与测量：token/word/pooled 读出、线性/岭/非线性探针、检索/候选排序、词身份与内容头、文本输出头标定（温度/岭/CV）、读出蒸馏/锚定/记忆头、CKA/可靠性、slot/extra readout、measurement protocols。
> **lean-math 对应**：[`LeanMath/Readout/`](../../lean-math/LeanMath/Readout) · [`LeanMath/Encoder/`](../../lean-math/LeanMath/Encoder) · [`LeanMath/Decoder/`](../../lean-math/LeanMath/Decoder)
> **相关实验方向**：[读出、线性探针与检索/语义测量](../../docs/experiments/experiment-index/readout-probe.md) · [Decoder 文本输出、LM Head 与生成解码](../../docs/experiments/experiment-index/decoder-output-head.md)
> **相关功能页**：[语义对齐、坐标帧与源接口](alignment-coordinate.md) · [读出塌缩、初始化退化与逃逸](anticollapse-readout.md) · [损失目标、跨模态 CE、对比与蒸馏](loss-objective.md) · [区域—短语 Grounding 与区域源选择性](region-grounding.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **73** 条（现行 5 / DEV 60 / 归档 8 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.14.30](../dev.md#sec-2.2.14.30) | C195 文本 head 宽度接口几何：linear/JL 固定/polar/whiten/JL 残差/grouped/identity 的 PR、行空间、对角标准化与初始化等价… | DEV | — |
| [§2.2.14.31](../dev.md#sec-2.2.14.31) | C195b JL + 低秩残差可训练 head：\(W=P+UV^\top\)、\(V=0,U\) 小随机保证初始化恒等并让 V 先获梯度；Lean 证初始化恒等与 rank≤r… | DEV | — |
| [§2.2.14.33](../dev.md#sec-2.2.14.33) | C196 polar 文本 head 冻结与逐步回拉：回拉保持 \(WW^\top=I\) 但不保能量/PR/行空间；Adam 矩不重置，非 Stiefel 优化… | DEV | — |
| [§2.2.25](../archive.md#sec-2.2.25) | 线性源 reader：`txt_from_img` 改为 masked mean(source)→单层线性→query；源路径只能经均值，排列信息不可辨识 | 归档 | — |
| [§2.2.27](../active.md#sec-2.2.27) | 线性对比头：共享无 bias 线性投影替换 MLP，对比特征只能是 `Wz`；核方向不可见，对齐只发生在商空间 | 现行 | — |
| [§2.2.28](../active.md#sec-2.2.28) | 样本级 attention pooling：共享 query 的 masked softmax 凸组合，替代 token mean；空集为零、无 batch 统计… | 现行 | — |
| [§2.2.29](../archive.md#sec-2.2.29) | token 级教师锚定：固定共享投影 R（行正交×√(D/d)）把教师 token 投到 Z 空间，逐有效 token 余弦；token 匹配 ⇒ pooled/检索几何继承教师… | 归档 | — |
| [§2.2.38](../archive.md#sec-2.2.38) | 冻结教师线性 key 映射：P0 frozen bank 头作固定 key、内容 pooled Z 经线性头作 query；margin–误差门槛 | 归档 | — |
| [§2.2.39](../archive.md#sec-2.2.39) | 冻结 token 上的可训练读出：masked attention pooling + 线性投影作 teacher-key query | 归档 | — |
| [§2.2.40](../active.md#sec-2.2.40) | 样本条件 latent cross-attention：masked mean 经零初始化低秩偏置生成 query；多 query/head 对同源 token 加权，输出仍为 d 维 | 现行 | [ConditionalCrossAttentionPool.lean](../../lean-math/LeanMath/Encoder/ConditionalCrossAttentionPool.lean) |
| [§2.2.49](../archive.md#sec-2.2.49) | 冻结教师键读出：核不变性、读出一致≠raw Z 一致（二维反例）、中心化键常数读出非最优；A 在训练清单 4096 对拟合后冻结 | 归档 | — |
| [§2.2.51](../archive.md#sec-2.2.51) | 教师键 margin 与学习读出精度：余弦扰动界、margin 扰动界、分空间 δ/2 必要条件；原生 g 蒸馏 δ_nat≈0.020（需 ε<0.010… | 归档 | — |
| [§2.2.52](../archive.md#sec-2.2.52) | 共享槽读出：同一组 K 个共享 query 的槽级对称 InfoNCE、FIFO 负例、中心化与方差下限；常数槽损失 log(Q+1)、K 容量边界 | 归档 | — |
| [§2.2.57](../dev.md#sec-2.2.57) | 多 caption 文本→图像集成：caption0 map 不变，比较五句预测均值、逐句、分数集成与均值训练 map；image-level split、配对图像 bootstrap | DEV | — |
| [§2.2.58](../dev.md#sec-2.2.58) | 训练可拟合性、概念解码与多正例语义检索分离：train4096/eval512 ridge centered/raw R²、self/dual、caption BOW、排除自身的… | DEV | — |
| [§2.2.59](../dev.md#sec-2.2.59) | 直接学生配对 ridge 的层间保持：valid/no-mask、raw/centered、完整矩阵/对角/JL/core-skip、跨窗口/test 与多正例语义… | DEV | [PairedRidgeBridge.lean](../../lean-math/LeanMath/Encoder/PairedRidgeBridge.lean) |
| [§2.2.61](../dev.md#sec-2.2.61) | core-skip 原始几何与文本 head-only SFT：ridge-only 改善、穿 core 不迁移、head-only decoder 适应及跨模态零迁移 | DEV | — |
| [§2.2.62](../dev.md#sec-2.2.62) | valid 小记忆 early-embed 完整 ridge 桥预算；mean-only/置换/检索分离；no-mask 仅作不同协议旁证 | DEV | — |
| [§2.2.64](../dev.md#sec-2.2.64) | 配对 ridge 的 SVD 截断秩曲线：唯一实例 top1 与 broad/strict 多正例 AP 对秩的不同需求；映射秩≠Z 宽度/因果 | DEV | — |
| [§2.2.64b](../dev.md#sec-2.2.64b) | valid 配对 ridge 的长度层内置换、train-only 二次长度残差化与前 N 对记忆预算 | DEV | — |
| [§2.2.65](../dev.md#sec-2.2.65) | pooled 配对 InfoNCE 的 final/head 作用点、冻结 frontend 梯度审查、有限 Lean 与 B=1/g=4 边界 | DEV | — |
| [§2.2.65b](../dev.md#sec-2.2.65b) | C273 高秩方向的 total 梯度、样本间方向一致性、UV 乘积规则、参数组尺度、统一全局裁剪与 Adam 反事实边界 | DEV | — |
| [§2.2.65c](../dev.md#sec-2.2.65c) | cap0 train4096 文本→图像 ridge 对同图 caption1–4 的迁移；层/目标分离与长度顺序混杂 | DEV | — |
| [§2.2.65d](../dev.md#sec-2.2.65d) | p0h 共同 token/样本方向梯度、有效 head row/ker(W)、冻结参数与 UV 可达性的区别 | DEV | — |
| [§2.2.65e](../dev.md#sec-2.2.65e) | 文本高频 token 身份的逐层 ridge、位置/复制/置换基线与跨模态缺口 | DEV | — |
| [§2.2.65f](../dev.md#sec-2.2.65f) | 候选图像 source 平均 CE 排名、bf16 并列与 best-of-15 选择偏差 | DEV | — |
| [§2.2.65g](../dev.md#sec-2.2.65g) | 完整 reader 输出的 donor-delta 放大与同 Frobenius 范数随机方向干预 | DEV | — |
| [§2.2.65h](../dev.md#sec-2.2.65h) | 文本 token 身份的 256 隐层 MLP 非线性读出、C285 同分母配对与 label shuffle null | DEV | — |
| [§2.2.65i](../dev.md#sec-2.2.65i) | C285/C293 逐 token 预测精确重放与 surface/频率/位置分层；open-class 贡献 | DEV | — |
| [§2.2.65j](../dev.md#sec-2.2.65j) | 同预算 replay 优先级的阴性边界 | DEV | — |
| [§2.2.65k](../dev.md#sec-2.2.65k) | 固定 query 的文本上下文存在/顺序/unigram/donor 对照与 JEPA、decoder、图像 reader 三层读出 | DEV | — |
| [§2.2.65l](../dev.md#sec-2.2.65l) | C294 clean-text 探针与 C285 masked-query reader/decoder 逐 token 结果连接 | DEV | — |
| [§2.2.65m](../dev.md#sec-2.2.65m) | masked query_z、raw attention h_own 与完整 reader z_own 的独立 fit/val token 身份读出 | DEV | — |
| [§2.2.65n](../dev.md#sec-2.2.65n) | C305 clean-text source oracle 的远程产物未回收 | DEV | — |
| [§2.2.65o](../dev.md#sec-2.2.65o) | reader 源替换差分的序列共同能量与位置内分量 | DEV | — |
| [§2.2.74](../dev.md#sec-2.2.74) | pooled Z 的 center/diag/去 PC/收缩白化与 train-only 选择 | DEV | — |
| [§2.2.77](../dev.md#sec-2.2.77) | 文本 head excitation-only SADL（SADL-TX1）与配对置换不变性 | DEV | — |
| [§2.2.301](../dev.md#sec-2.2.301) | 源忠实性 demand–supply 诊断（SF-DS）：tap 探针 supply 下界与 decoder 实现对比，只读定义草案 | DEV | — |
| [§2.2.78](../dev.md#sec-2.2.78) | 文本 head 行空间可学习的参数化 | DEV | [HeadRowSpace.lean](../../lean-math/LeanMath/Encoder/HeadRowSpace.lean) · [HeadSpectrum.lean](../../lean-math/LeanMath/Encoder/HeadSpectrum.lean) |
| [§2.2.79](../dev.md#sec-2.2.79) | 判别性 cloze：让常数解在任务上失败的上界与梯度 | DEV | [DiscriminativeCloze.lean](../../lean-math/LeanMath/Encoder/DiscriminativeCloze.lean) |
| [§2.2.80](../dev.md#sec-2.2.80) | 文本锚定在线概念分类器：投影对齐、核盲区与塌缩点梯度 | DEV | [FrozenConceptAnchor.lean](../../lean-math/LeanMath/Encoder/FrozenConceptAnchor.lean) |
| [§2.2.81](../dev.md#sec-2.2.81) | 类先验漂移与有界类平衡重加权：常量后验的聚合梯度、固定点与损失下界 | DEV | [ClassPriorDrift.lean](../../lean-math/LeanMath/Encoder/ClassPriorDrift.lean) |
| [§2.2.82](../dev.md#sec-2.2.82) | 参考类均值 logit 锚定：把共模漂移锚到 p0h 参考 | DEV | [ReferenceLogitAnchoring.lean](../../lean-math/LeanMath/Encoder/ReferenceLogitAnchoring.lean) |
| [§2.2.87](../dev.md#sec-2.2.87) | token-level cloze 读出：投影对齐、token softmax 与置换不变 | DEV | — |
| [§2.2.91](../dev.md#sec-2.2.91) | 分组投影记忆（MoP）：按候选组选择 P_g 的 token 读出 | DEV | — |
| [§2.2.94](../dev.md#sec-2.2.94) | 读出教师蒸馏：用已工作的 token 线性读出给弱信号提供稠密监督 | DEV | — |
| [§2.2.95](../dev.md#sec-2.2.95) | 源词读出加性 logits 路径：容量见证、有界性与"生成压力→对齐"的边界 | DEV | — |
| [§2.2.96](../dev.md#sec-2.2.96) | 冻结 token 锚 + 有界残差：读出 Lipschitz、谱夹层与 PR 证书 | DEV | — |
| [§2.2.99](../dev.md#sec-2.2.99) | 共享 logits 的词袋下限：位置无关读出为什么不能做逐位置身份 | DEV | — |
| [§2.2.100](../dev.md#sec-2.2.100) | 读出分层与锚 CE 的表征代价：零样本 < 拟合 token < 拟合 pooled，训练只买先验 | DEV | — |
| [§2.2.101](../dev.md#sec-2.2.101) | 配对记忆读出头：岭回归、容量下界与陈旧化 | DEV | — |
| [§2.2.102](../dev.md#sec-2.2.102) | token 读出的池化项 / 逐 token 项精确分解：共模不变性与两类盲区 | DEV | — |
| [§2.2.103](../dev.md#sec-2.2.103) | 读出缺截距 + 跨模态缺旋转：两个独立机制 | DEV | — |
| [§2.2.104](../dev.md#sec-2.2.104) | 软 token 锚 + 图像前端投影解冻：位移界、读出传播与 C360 候选 | DEV | — |
| [§2.2.112](../archive.md#sec-2.2.112) | 固定正交读出蒸馏：不可被读出吸收的稠密梯度、闭式最优与球内可达降幅 | 归档 | — |
|  [§2.2.113](../archive.md#sec-2.2.113)  |  词宽度证书：κ 的坐标不变性、κ 上界⇔R 上界与形状约束候选  |  归档  |  [ShapeCertificate.lean](../../lean-math/LeanMath/Encoder/ShapeCertificate.lean)  |
| [§2.2.114](../archive.md#sec-2.2.114) | 集合值文本锚 MIL：去均值、logsumexp 界、共模塌缩排除与 C377 类间 CE | 归档 | — |
| [§2.2.121](../dev.md#sec-2.2.121) | reader 带宽/接口：均匀汇聚差模抵消、top-k 锐化与实测阴性 | DEV | [ReaderTopK.lean](../../lean-math/LeanMath/Encoder/ReaderTopK.lean) |
| [§2.2.340](../dev.md#sec-2.2.340) | txt_from_img reader attention 温度锐化：两点消息 `c+(p0−p1)dv`、对比系数 `(r−1)/(r+1)` 随低温单调增；opt-in `cross_txt_attn_temp` 默认 1.0；P022 冻结后验 + E083 已执行 FAIL/停止（G0/G1/G3 PASS、G2 主内容端点 CI 下界略<0；不默认化） | DEV | [ReaderAttnTemp.lean](../../lean-math/LeanMath/Encoder/ReaderAttnTemp.lean) |
| [§2.2.122](../archive.md#sec-2.2.122) | extra readout slots：reader 行数扩容的接口与 G0 边界 | 归档 | [ReaderSlots.lean](../../lean-math/LeanMath/Encoder/ReaderSlots.lean) |
| [§2.2.130](../dev.md#sec-2.2.130) | 重复观测下线性 CKA 的可靠性分解：单观测衰减可测，但不迁移到检索 | DEV | [ReliabilityCKA.lean](../../lean-math/LeanMath/Encoder/ReliabilityCKA.lean) |
| [§2.2.131](../dev.md#sec-2.2.131) | 检索侧的单观测衰减：cosine 的分母膨胀、排序翻转，以及为什么 `CKA*` 不是检索上限 | DEV | [ReliabilityRetrieval.lean](../../lean-math/LeanMath/Encoder/ReliabilityRetrieval.lean) |
| [§2.2.135](../archive.md#sec-2.2.135) | slot 专用低秩输出投影：共享 reader 同映射坍缩的检验 | 归档 | [ReaderSlotProjection.lean](../../lean-math/LeanMath/Encoder/ReaderSlotProjection.lean) |
| [§2.2.145](../dev.md#sec-2.2.145) | 注意力集中度：池化不会放大差分，增益上界是 token 数 | DEV | — |
| [§2.2.148](../archive.md#sec-2.2.148) | 词身份在 reader 输出处丢失，以及内容词辅助头 | 归档 | — |
| [§2.2.160](../dev.md#sec-2.2.160) | 线性 head 的初始化基：教师残差最优 = 秩-k 截断、能量上界与换基不变 | DEV | — |
| [§2.2.176](../dev.md#sec-2.2.176) | 教师 token 级内容目标：字符跨度对齐、凸池化误差与反事实差分 | DEV | [TokenContentDistill.lean](../../lean-math/LeanMath/InfoTheory/TokenContentDistill.lean) |
| [§2.2.190](../dev.md#sec-2.2.190) | 文本输出头监督帧标定：把 decoder hidden 类判别方向对齐到 LM head 候选行 | DEV | [HeadReadoutAlignment.lean](../../lean-math/LeanMath/InfoTheory/HeadReadoutAlignment.lean) |
| [§2.2.191](../dev.md#sec-2.2.191) | 文本输出头标定的温度校准：保持排序同时控制 logit 尺度 | DEV | [HeadReadoutAlignment.lean](../../lean-math/LeanMath/InfoTheory/HeadReadoutAlignment.lean) |
| [§2.2.192](../dev.md#sec-2.2.192) | 输出头标定的岭正则选择与中心化修正 | DEV | [HeadReadoutAlignment.lean](../../lean-math/LeanMath/InfoTheory/HeadReadoutAlignment.lean) |
| [§3.26](../dev.md#sec-3.26) | 逐 token 词槽读出（TSMR）：线性词头下软池化 ≤ 最大 token logit，改用逐 token 词监督 + max/top-k；未实现 | DEV | [AttentionReadoutBound.lean](../../lean-math/LeanMath/Decoder/AttentionReadoutBound.lean) |
| [§3.26.1](../dev.md#sec-3.26.1) | 前置验证：MLP/注意力探针未在两窗同时超过零模型，全局身份未建立 | DEV | — |
| [§3.26.2](../dev.md#sec-3.26.2) | 设计与上界：逐 token adapter、词头、max/top-k、token→文本 Z | DEV | — |
| [§2.2.346](../dev.md#sec-2.2.346) | 参与率塌缩类型学与线性解码读数：标量 OLS $R^2=\langle s,z\rangle^2/(E(s)E(z))$ 的残差恒等式、$0\le R^2\le1$、$R^2=1\iff z=cs$；相同 PR/能量好/坏码 $R^2=1$ vs $0$；仅 PR 无法分；未实现/不改默认 | DEV | [CollapseGeometryTypology.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/CollapseGeometryTypology.lean) |
| [§2.2.343](../dev.md#sec-2.2.343) | Grounded Region Attention Supervision（GRA）：GPT-P target 短语 token 的 reader 注意力区域质量 log-loss `−log P_p`（`P_p=Σ_{j∈R_p}a_{p,j}`）；均匀 logits 基线 `P=card(R)/N`、区域提升 `P'=e^c A/(e^c A+B)`、odds ×`e^c`、消息残差分解 `h−v̄=P r_R+(1−P)r_C`、均匀区域权重=区域均值 `m_box`；空区域/单 target/λ=0 no-op；Lean `GroundedRegionAttention.lean` GRA-1..7；未实现/未训练/未开 E（协议 D015） | DEV | [GroundedRegionAttention.lean](../../lean-math/LeanMath/Reasoning/GroundedRegionAttention.lean) |
| [§2.2.347](../dev.md#sec-2.2.347) | Decoder Grounded Region Readout（DGRA）：decoder SCA 区域注意力质量 `−log P_p`（P 为 target token 对 grounded patch 集合的 softmax 质量）；区域支持不变性：R 外权重 0 ⇒ message 仅依赖 R 上 value；链式凸组合：reader 区域凸组合经 decoder 任意凸池化仍为同区域凸组合；空/单 target 与 λ=0 no-op；Lean `DecoderRegionReadout.lean` DGRA-1..3；CPU 11/11；未预注册/未训练 | DEV | [DecoderRegionReadout.lean](../../lean-math/LeanMath/Reasoning/DecoderRegionReadout.lean) |
| [§2.2.348](../dev.md#sec-2.2.348) | UGC 统一能力—守卫估计量：$ΔC_k$、$ΔD_{k,b}$、$ΔΓ_k$；风险分解/平行趋势/读出上界/四态与非劣性/同时预算/CE 不标识 I/K̄；未实现；Lean 已证 UGC-1..10 | DEV | `CapabilityGuardCertificate.lean` |
