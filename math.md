# 数学文档索引

> 本页只负责导航，不保存推导。**修改模型前默认阅读 [现行数学契约](math/current-contract.md)**；**按功能 / 机制检索先进入 [数学功能分类索引](math/function-index/README.md)**，按原 § 编号定位进入 [全量章节路由（分片入口）](math/section-index.md)。DEV 候选理论与已否定的 archive 理论分开管理，二者都不是当前代码依据。

## 文档入口

| 文件 | 阅读时机 |
|---|---|
| [Architecture.md](Architecture.md) | 先了解目标架构、整体结构与设计原则；实现假设、实验记录与当前状态见 [Experiments.md](Experiments.md) |
| [Experiments.md](Experiments.md) | **实验文档导航**：当前主线状态、高价值发现、已关闭方向/停止清单、实现假设、目录索引与历史分册入口；默认先读 [current-status.md](docs/experiments/current-status.md)，完整协议与原始读数在对应实验目录 |
| [现行数学契约](math/current-contract.md) | **默认入口**：当前公式、损失口径、开关、小 batch 边界、证明限制和文档维护流程 |
| [数学功能分类索引](math/function-index/README.md) | **按功能检索默认入口**：18 个功能页按功能 / 机制索引 § 章节（多标签），每页标注对应 `lean-math` 功能目录与 `experiment-index` 方向，并给出逐条 § 链接与 Lean 证明入口 |
| [现行完整推导](math/active.md) | 修改具体机制时按 § 局部检索；包含仍在执行路径上的详细推导和诊断，不必通读 |
| [DEV 数学分支](math/dev.md) | **仍有使用可能**：候选构造、未启用/暂时移除但未被证伪的方案、开放问题、待证或待实验理论；不是当前实现依据 |
| [archive 数学理论](math/archive.md) | **无继续使用依据或已明确否定**：反例、硬约束禁止、已排除方向、被替代结论及纯历史实现记录 |
| [全量章节路由（分片入口）](math/section-index.md) | 按原 § 编号查找章节及其现行 / DEV / archive 状态；正文在 `math/section-index/*.md` 分片，需要精确定位时再读对应分片 |
| [Lean 形式化说明](lean-math/README.md) | 定理清单、构建方式、证明范围与已知缺口；全量对照见 [§1.0](math/active.md#sec-1.0) |
| [数学契约/假设登记表](math/claims.md) | 现行执行路径上机制的 code ↔ § ↔ Lean ↔ test 四向登记；由 `python scripts/repo_tool.py math check` 校验 |

## 功能分类入口

> 先按问题进入功能页，再由行内 § 链接读原文；每页顶部同时给出对应 Lean 目录与相关实验方向。完整的关注问题、检索关键词与 lean-math 目录对照见 [功能索引 README](math/function-index/README.md)。

| 功能方向 | 入口 |
|---|---|
| 信息论、率失真与可辨识性 | [infotheory.md](math/function-index/infotheory.md) |
| 二阶反塌缩与逃逸损失 | [anticollapse-second-order.md](math/function-index/anticollapse-second-order.md) |
| 记忆系统、M̄ 与矩统计 | [memory-moments.md](math/function-index/memory-moments.md) |
| 谱势反塌缩与谱健康 | [anticollapse-spectral.md](math/function-index/anticollapse-spectral.md) |
| 核方法与全分布反塌缩 | [anticollapse-kernel.md](math/function-index/anticollapse-kernel.md) |
| 读出塌缩、初始化退化与逃逸 | [anticollapse-readout.md](math/function-index/anticollapse-readout.md) |
| 时间维反塌缩与 slow-feature collapse | [anticollapse-temporal.md](math/function-index/anticollapse-temporal.md) |
| 编码器、前端、主干与池化 | [encoder-trunk-pooling.md](math/function-index/encoder-trunk-pooling.md) |
| 多模态接入、路由、槽位与共享/私有 | [multimodal-access-routing.md](math/function-index/multimodal-access-routing.md) |
| 语义对齐、坐标帧与源接口 | [alignment-coordinate.md](math/function-index/alignment-coordinate.md) |
| 规范帧、故障隔离与可靠性门控 | [gauge-fault-isolation.md](math/function-index/gauge-fault-isolation.md) |
| 读出、探针、检索与文本输出头 | [readout-probe.md](math/function-index/readout-probe.md) |
| 损失目标、跨模态 CE、对比与蒸馏 | [loss-objective.md](math/function-index/loss-objective.md) |
| 损失与跨模态诊断（§2.2.16 C 系列及证据） | [loss-diagnostics.md](math/function-index/loss-diagnostics.md) |
| Decoder、源消费、Flow Matching 与生成 | [decoder-flow.md](math/function-index/decoder-flow.md) |
| 推理、算子谱系、时间轴与反馈 | [reasoning-operator.md](math/function-index/reasoning-operator.md) |
| 训练课程、优化器、数据与评测协议 | [training-protocol.md](math/function-index/training-protocol.md) |
| 区域—短语 Grounding 与区域源选择性 | [region-grounding.md](math/function-index/region-grounding.md) |

## 常用直达

| 任务 | 入口 |
|---|---|
| **当前实验方案与停止清单（2026-12-09）** | [停止清单 §2.1](docs/experiments/closed-directions.md#plan-2026-12-09)：先只读复核跨 step 的实际更新，再区分固定集合可优化性与未见流泛化；暂停扫描 C96/C100/C103/C105、直接最大化 \(C_{IT}\) 和重启 pooled 教师蒸馏，不延长、不扩大 B |
| 已停止 / 归档实验方向（2026-12-14 整理） | [archive.md](math/archive.md)：§2.2.25/29/32/33/34/36 与 §2.2.47/48/50/51/52/56/71 等；均因正文自身明确否定、停止或排除而迁入，原位保留 `<a id>` 指针 |
| 与 Architecture.md 不兼容归档（2026-12-23） | [archive.md](math/archive.md)：§2.2.30/38/39/46/49/122/135/171/179/259/267/273–275/277/279–285/296 与 §3.19.8.6–8（固定划分、固定锚/规范坐标、槽位与教师 bank 读出、own-CE 主门口径）；原位保留指针 |
| 符号与源码映射 | [§0](math/active.md#sec-0) |
| Lean 形式化对照 | [§1.0](math/active.md#sec-1.0) · [lean-math/README.md](lean-math/README.md) |
| JEPA / 掩码 / EMA / 独立长度与有效目标归一化 | [§2.2.1](math/active.md#sec-2.2.1)–[§2.2.4](math/active.md#sec-2.2.4)、[§2.2.17](math/active.md#sec-2.2.17) |
| 潜空间维度与前端翻译层 | [§2.2.7](math/active.md#sec-2.2.7) |
| 防塌缩、谱势与小 batch 累积记忆 M̄ | [§2.2.4](math/active.md#sec-2.2.4)、[§2.2.8](math/active.md#sec-2.2.8)、[§2.2.10](math/active.md#sec-2.2.10)、[§2.2.14](math/dev.md#sec-2.2.14) |
| 规范帧 / head 行空间 / core 坐标保护（DEV） | [§2.2.182](math/dev.md#sec-2.2.182)、[§2.2.185](math/dev.md#sec-2.2.185)、[§2.2.186](math/dev.md#sec-2.2.186)、[§2.2.199](math/dev.md#sec-2.2.199)、[§2.2.210](math/dev.md#sec-2.2.210) |
| 解码器源消费与源残差（DEV） | [§2.2.187](math/dev.md#sec-2.2.187)、[§2.2.194](math/dev.md#sec-2.2.194)、[§2.2.198](math/dev.md#sec-2.2.198)、[§2.2.203](math/dev.md#sec-2.2.203) |
| 实例内容对照绑定 ICB（归档） | [§2.2.215](math/archive.md#sec-2.2.215) |
| Flow Matching 潜空间生成 | [§4.1.1](math/active.md#sec-4.1.1)–[§4.1.4](math/active.md#sec-4.1.4)、[§4.2](math/active.md#sec-4.2) |
| 分辨率索引与条件集合分解（DEV） | [§2.2.306](math/dev.md#sec-2.2.306) |
| 绝对可预测能量与容量约束最细可行分辨率选择（RICD-RS，DEV） | [§2.2.345](math/dev.md#sec-2.2.345) |
| 可预测性门控光斑对齐与噪声参考软收缩（DEV） | [§2.2.307](math/dev.md#sec-2.2.307) |
| PGSA-NRS II：估计误差、重叠损伤、渐缩复合与多方向软收缩（DEV） | [§2.2.308](math/dev.md#sec-2.2.308) |
| PGSA-NRS III：小有效样本门控校正、归一化噪声尺度与相对退火起点（DEV） | [§2.2.309](math/dev.md#sec-2.2.309) |
| 外部训练动力学论文（arXiv:2510.06954）对对齐契约的边界与待推导命题 | [§3.27](math/active.md#sec-3.27) · [DEV §2.2.344](math/dev.md#sec-2.2.344) |
| 参与率塌缩类型学（几何塌缩 vs 信息塌缩、PR/线性解码联合判据；arXiv:2511.09290v2 启发，DEV） | [§2.2.346](math/dev.md#sec-2.2.346) |
| 实验主线与当前状态 | [docs/experiments/current-status.md](docs/experiments/current-status.md) · [docs/experiments/closed-directions.md](docs/experiments/closed-directions.md) |

## 细粒度定位

- **按功能 / 机制检索**：进入 [math/function-index/README.md](math/function-index/README.md)，选择功能页后按行内 § 链接进入原文；多标签章节可从相关功能页进入。
- **按原 § 编号定位**：进入 [math/section-index.md](math/section-index.md) 路由页，按前缀打开 `math/section-index/*.md` 对应分片（或用 `repo_tool.py math get <§>` 自动定位）；`§x.y` 是稳定定位符，代码注释与历史讨论均使用它。
- **按 Lean 证明定位**：进入 [lean-math/README.md](lean-math/README.md) 或 [§1.0 Lean 对照](math/active.md#sec-1.0)；功能页的 Lean 列只作定位入口，证明范围以其文件与 [§1.0](math/active.md#sec-1.0) 为准。
- **兼容旧链接**：`math-Lnnn` 锚点保留在 `math/section-index/*.md` 对应分片行中，旧的 `math.md#Lnnn` 链接可按原 § 路由定位到对应行。

## 维护约定

- 已决定实现或仍在当前执行路径上的改进，完整推导写入 `math/active.md`，并同步更新 `math/current-contract.md` 中受影响的公式、默认值或边界。
- 尚未启用的新探索、仍有潜力的备选、待证或待实验方向先写入 `math/dev.md`；通过数学、Lean 与必要的实验门禁并实际启用后，再迁入 `math/active.md`。
- 只有被否定、违反硬约束、明确排除、被替代或仅保留历史价值的内容才迁入 `math/archive.md`。暂时默认关闭不等于无使用潜力，不得仅因此放入 archive。
- 保留原 § 编号，同一推导只在一个主分册维护；父节或子节状态不同可以标为“混合”，但不要重复复制正文。章节迁入 `archive.md` 后，原分册保留 `<a id="sec-x.y">` 指针，不删除旧锚点。
- 新链接直接使用 `math/active.md`、`math/dev.md` 或 `math/archive.md` 的 `#sec-x.y` 锚点；不要再使用易漂移的 `math.md#L行号`。
- 新增或迁移章节后更新 `math/section-index/*.md` 对应前缀分片（入口 [全量章节路由](math/section-index.md)），并在 [功能分类索引](math/function-index/README.md) 对应功能页补一行（跨功能章节按多标签挂到相关页）；常用任务变化时同步更新本页。索引只放定位摘要，不复制完整推导。
