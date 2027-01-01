# 实验方向索引

> 本目录按**研究问题方向**组织 `experiments/` 历史实验，替代原先按日期的目录索引。
> **多标签**：一个实验如果同时涉及多个方向（例如既属于「归一化」又属于「反塌缩」），会同时出现在多个方向页中；每行「其他方向」给出交叉入口。
> **使用**：先按问题进入方向页；每页按日期倒序给出实验、标题/简报、首条状态/裁决与其他方向。按编号/名称查找可直接 `rg -n "C652" docs/experiments/experiment-index/`。
> **归档**：2026-12-16 之前的实验、C600 之前（2026-12-16～17）的编号实验与近期未被现行文档引用的失败/关闭裁决行已移至 [archive/experiment-index-history.md](../archive/experiment-index-history.md)；现行方向页只保留主线/活跃与通过条目。
> **编号与活动标签**：2026-12-25 起按活动类型分前缀、各自从 001 递增：`E` 实验（假设/预注册 + 训练或正式对照 + 裁决）、`A` 只读审计/诊断、`D` 协议/manifest/evaluator/契约实现、`P` 探针/评估运行（含冻结特征机制门、toy/校准探针）；派生评估记作父号子项（如 `E012/s1900`），不占新号。`C###` 旧制编号冻结不改名；现行方向页行标题列均带 `[E]/[A]/[D]/[P]`，可用 `rg '\| \[E\] ' docs/experiments/experiment-index/` 或 `repo_tool.py exp find --activity E` 过滤。
> **活动边界**：只读分析/分解/归因归 `A`；实现与协议/smoke 归 `D`；冻结特征上的机制门、校准与评估运行归 `P`；拿不准时保守归非 `E`。详见 [jepa-experiment-loop SKILL §1](../../../.trae/skills/jepa-experiment-loop/SKILL.md)。
> **边界**：这里只是入口与定位摘要，实际协议、数字与结论以对应 `experiments/<dir>/README.md` 与 `raw/` 为准；无 README 的本地目录不进入方向索引（`python3 scripts/repo_tool.py exp status` 会将其列为 unindexed）。
> **维护**：新实验完成后，按涉及的问题方向在一个或多个方向页追加一行（跨方向则各页都挂），标题列以 `[E]/[A]/[D]/[P]` 开头并同步更新其「其他方向」；「其他方向」使用页内引用式链接（行内 `[方向][]`，页底 `[方向]: xxx.md`），新方向首次出现时需补定义。方向分类由标题/目录关键词辅助 + 人工校正，活动类型由该行对应的实际活动决定；发现误分直接改对应方向页并同步 README 计数。
> 返回 [实验文档索引](../../../Experiments.md)

当前共 356 个去重条目、690 条方向归属（平均 1.94 方向/实验；`scripts/repo_tool.py exp status`，快照 2026-12-31；活动类型去重 **E 170 / A 50 / D 18 / P 118**，逐行 E 345 / A 110 / D 40 / P 195；另有 697 个归档实验 / 1397 条归属见 [archive/experiment-index-history.md](../archive/experiment-index-history.md)；架构不兼容移出记录见 [archive/architecture-incompatible-2026-12-23.md](../archive/architecture-incompatible-2026-12-23.md)）。

| 方向 | 关注问题 | 入口 |
|---|---|---|
| **语义对齐、坐标帧与跨模态对应**（60） | 跨模态共享坐标/语义对齐：W_raw/QR 坐标保护帧、CCA/Procrustes/规范帧、语义锚定块、教师锚点与 frame transfer/标定、共享坐标与跨模态语义/身份对齐。 | [alignment-coordinate.md](alignment-coordinate.md) |
| **Decoder 源消费、reader 与源条件通路**（135） | decoder/reader 是否真正消费源内容：own/other/zero/donor 反事实、source-necessary/SNC、源残差与 skip、cross-attention（M4/M4b）、gate/cap/softc… | [decoder-source.md](decoder-source.md) |
| **反塌缩、表示几何与谱健康**（78） | 反塌缩与表示几何：PR/参与比、谱势/能量、有效秩/rank、尾塌/共模/方差/高阶/健康、token 几何与 dead dims、各类 PR 守卫（token/window/between-mean/FIFO）与几何门禁诊断。 | [anticollapse-geometry.md](anticollapse-geometry.md) |
| **归一化、中心化与尺度/温度**（13） | 归一化与尺度：LayerNorm / scalar RMS / RMSNorm、QK norm、token/序列中心化与 position centered、标准化/温度/logit scaling、q-adapter 归一与 scale… | [normalization-scaling.md](normalization-scaling.md) |
| **记忆系统、M̄ 与矩统计**（6） | 记忆系统与统计矩：M̄（W/B、Chan/EMA、二阶/高阶矩、FIFO/窗口统计、token/序列矩）、记忆库/参考锚点/版本化记忆、陈旧性与统计可估计边界；memory-bank 匹配与统计摘要实验。 | [memory-moments.md](memory-moments.md) |
| **损失目标、蒸馏与训练目标设计**（80） | 训练目标与损失设计：JEPA/重建/cross-pred/CE/margin/对比/InfoNCE/HSIC/蒸馏/辅助损失、损失权重/课程/PAC/正则项/多目标调度与目标形式诊断。 | [loss-objective.md](loss-objective.md) |
| **读出、线性探针与检索/语义测量**（63） | 表示如何读出与测量：线性/岭回归/非线性探针、readout/head-only、检索（i2t/t2i/MRR/top1/候选 CE）、语义/属性/词义/颜色探针、CCA/身份可读性、探针协议与指标审计。 | [readout-probe.md](readout-probe.md) |
| **Encoder、主干与池化/序列结构**（28） | 编码器与主干结构：frontend/SigLIP 塔、core/trunk（hybrid/transformer/mamba/SSM）、attention、pooling/mean-last-max、token/patch、层/宽度/位置… | [encoder-trunk-pooling.md](encoder-trunk-pooling.md) |
| **多模态接入、路由、槽位与对应性**（17） | 多模态扩展与生命周期：动态模态接入/退役/注册表、缺失模态、slot/自适应槽位/事件读出、路由 R0–R3、new-modality 对应性门 G1–G5（对应 ≠ 帧）与共享/私有分解、多视图/跨视图共享坐标。 | [multimodal-access-routing.md](multimodal-access-routing.md) |
| **动力学定帧（Gauge）、故障隔离与可靠性门控**（51） | 动力学/多模态定帧与动态故障可靠性：gauge/规范帧、数据支持图与树/森林、故障隔离与静默损坏、一致性/可靠性证书、参考多数票与阈值、门控/掩码决策、反馈闭环、fail-closed 与代价不对称阈值、退役重定帧。 | [gauge-fault-isolation.md](gauge-fault-isolation.md) |
| **动力学、Flow/Score、动作与轨迹**（11） | 动力学与生成轨迹：Flow/score/DSM、flow-stage、动作条件、IDM/FDM/O2LaF、逆动力学、轨迹预算/rollout/闭环、PSCO 算子、自反馈修正与生成轨迹。 | [dynamics-flow-action.md](dynamics-flow-action.md) |
| **Decoder 文本输出、LM Head 与生成解码**（27） | decoder 输出侧与文本生成：LM head/输出头方向与标定、logit 校准/温度/岭回归、cloze 标定、文本生成/重建/answer、decoder 隐状态压缩与输出健康；与 decoder-source 同时挂接。 | [decoder-output-head.md](decoder-output-head.md) |
| **数据、评测与实验协议审计**（86） | 数据与评测纪律：数据集/配对（Flickr/COCO/OCR）、eval 窗口/去重/泄漏审计、多 caption 假负例、teacher mask 协议、显著性/bootstrap/置换检验、仪器 tap 错配、manifest/读取容… | [data-eval-protocol.md](data-eval-protocol.md) |
| **训练、优化器、调度与恢复**（16） | 训练过程与工程：优化器（AdamW/8bit/fp32）、学习率/分组 lr/schedule、梯度累积/裁剪/梯度归因、seed 方差与跨批波动、检查点/保存恢复/续训、dtype/性能/显存/吞吐、训练稳定性与实验运维。 | [training-optimizer.md](training-optimizer.md) |
| **区域—短语 Grounding 与区域源选择性**（16） | 区域/短语级对应与定位：phrase→region/box/crop 候选、跨图区域-短语检索、区域 mask/crop/oracle 干预、区域源必要性与区域擦除归因、recolor/区域查询门禁与 grounding 体检。 | [region-grounding.md](region-grounding.md) |
