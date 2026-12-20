# 区域—短语 Grounding 与区域源选择性

> **关注问题**：区域/短语级对应：phrase→region/box/crop、同图 region margin、去共模 region、crop 选择算子、区域 mask/crop 干预、区域源选择性、像素锚定属性目标、teacher hard-negative region、grounding 体检。
> **lean-math 对应**：[`LeanMath/Decoder/`](../../lean-math/LeanMath/Decoder) · [`LeanMath/Encoder/`](../../lean-math/LeanMath/Encoder)
> **相关实验方向**：[区域—短语 Grounding 与区域源选择性](../../docs/experiments/experiment-index/region-grounding.md) · [语义对齐、坐标帧与跨模态对应](../../docs/experiments/experiment-index/alignment-coordinate.md) · [读出、线性探针与检索](../../docs/experiments/experiment-index/readout-probe.md)
> **相关功能页**：[语义对齐、坐标帧与源接口](alignment-coordinate.md) · [读出、探针、检索与文本输出头](readout-probe.md) · [Decoder、源消费、Flow Matching 与生成](decoder-flow.md) · [损失与跨模态诊断（§2.2.16 C 系列及证据）](loss-diagnostics.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **19** 条（现行 0 / DEV 18 / 归档 1 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.16 C59–C60](../dev.md#sec-2.2.16-c59) | Flickr Entities region-phrase 映射、同图多正例 ridge/置换/bootstrap；C49 复现第二窗口… | DEV | — |
| [§2.2.16 C61–C62/C65](../dev.md#sec-2.2.16-c65) | Flickr Entities 双 phrase/box 3×3 干预、57 对多框 cap1/2/4、CE 不敏感预检… | DEV | — |
| [§2.2.16 C82](../dev.md#sec-2.2.16-c82) | 复用 C60 特征的跨图 chain 级 region-phrase 检索：同类型候选、chain 去重、5次 phrase 置换、面积/中心/随机基线与图像簇 bootstrap | DEV | — |
| [§2.2.16 C84](../dev.md#sec-2.2.16-c84) | C66-LIF 两 val 窗口的同类型×词数×首词×面积平衡跨图 chain；层内 chain 去重、同层全排列、跨图 donor 敏感性、面积/中心/解析随机基线、合并图像簇… | DEV | — |
| [§2.2.16 C86](../dev.md#sec-2.2.16-c86) | occurrence 修正；C66-GELU/LIF 同 seed 两变体 × skip0/64/128… | DEV | — |
| [§2.2.16 C88](../dev.md#sec-2.2.16-c88) | C66-LIF seed43/new-init 独立100步复核；复用 C86 occurrence、三窗口、AB 主层、跨图 donor 与七层敏感性；附 pooled/谱健康 | DEV | — |
| [§2.2.16 C89](../dev.md#sec-2.2.16-c89) | 新窗口 skip192/256；全部独立 other spans mask、同层跨图 donor、mask+donor、同链同词数异述与保守同义审核… | DEV | — |
| [§2.2.16 C90](../dev.md#sec-2.2.16-c90) | C86/C88 同107条 AB query、候选和 donor 的跨 seed/变体比较… | DEV | — |
| [§2.2.16 C91](../dev.md#sec-2.2.16-c91) | C66 GELU/LIF 的 clean/all/own patch 空间置换；两窗口 context/allmask CE32、decoder-fp32、配对 CI、候选一致性… | DEV | — |
| [§2.2.16 C92](../dev.md#sec-2.2.16-c92) | 官方 train occurrence/chain 区域 patch 并集、翻转映射、phrase-only source、区域 mask 图像 query、reader+pre… | DEV | [RegionTargetJepa.lean](../../lean-math/LeanMath/Encoder/RegionTargetJepa.lean) |
| [§2.2.54](../dev.md#sec-2.2.54) | 区域–短语同图 margin：Flickr Entities 同图 phrase–region 有效对、区域/短语均值、正例-同图负例 hinge… | DEV | [RegionPhraseMargin.lean](../../lean-math/LeanMath/Encoder/RegionPhraseMargin.lean) |
| [§2.2.56](../archive.md#sec-2.2.56) | 去共模 region margin：加性区域共模在分数差中抵消、K=2 每图中心化使分数矩阵 `[[a,-a],[-a,a]]` 并产生纯组序码零损失捷径、正间隔必要条件的 no… | 归档 | [CommonModeRegionMargin.lean](../../lean-math/LeanMath/Encoder/CommonModeRegionMargin.lean) |
| [§2.2.126](../dev.md#sec-2.2.126) | crop 诱导的选择算子：部分等距成立，但等变性在有跨 token 交互前是空约束 | DEV | — |
| [§2.2.184](../dev.md#sec-2.2.184) | 指称安全的局部 phrase–region 候选分布：先排除文本/共现捷径 | DEV | [ReferredRegionContrast.lean](../../lean-math/LeanMath/Encoder/ReferredRegionContrast.lean) |
| [§3.19.8.9](../dev.md#sec-3.19.8.9) | 共享属性帧与区域语义：S7 区域稳定、S8 类内零和不变、S9 行均值 1/n 稀释；Lean `SemanticRegion`；不证明当前 Z 已满足属性区域 | DEV | [SemanticRegion.lean](../../lean-math/LeanMath/Decoder/SemanticRegion.lean) |
| [§3.19.8.15](../dev.md#sec-3.19.8.15) | 像素锚定的 patch 级属性目标（“文本颜色词 → 一组 patch 的 Z 坐标”）：像素色相伪标签定义区域质心 \(\mu_c\)、竞争颜色 softmax… | DEV | [PatchColorObjective.lean](../../lean-math/LeanMath/Encoder/PatchColorObjective.lean) |
| [§2.2.237](../dev.md#sec-2.2.237) | 区域不动点框架：文本区域 $R(c)$ 的投影/能量/固定点集与区域成员目标（标量区间 Lean 核心） | DEV | [RegionConditionedTransport.lean](../../lean-math/LeanMath/Reasoning/RegionConditionedTransport.lean) |
| [§2.2.240](../dev.md#sec-2.2.240) | 条件 Z 漂移场：区域条件分布的正/负样本漂移、反对称平衡、两点塌缩反例、可辨识边界与 C730 区域覆盖/多样性 Stage A 已跑 fail（G1） | DEV | [DriftingField.lean](../../lean-math/LeanMath/Reasoning/DriftingField.lean) |
| [§2.2.241](../dev.md#sec-2.2.241) | 连续条件参数 Z 变换：连续条件区域/PSCO/Flow transport、seen 插值与 heldout 外推区域成员差距、条件交换使用≠正确；Lean `ContinuousConditionTransport`；C741 预注册未运行 | DEV | [ContinuousConditionTransport.lean](../../lean-math/LeanMath/Reasoning/ContinuousConditionTransport.lean) |
