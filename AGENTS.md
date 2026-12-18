<!-- aoci:begin -->
## AOCI 仓库认知

AOCI 为本仓库维护一个稳定、可版本化、可增量更新的仓库级认知层，供模型跨任务复用对系统的理解。

`aoci.txt` 是面向模型的结构化认知索引。它以每个受管理文件、数据库表或其他受管理对象一条独立 Entry 的方式，用符号标签与 F/R/A/S 语义表达对象的核心职责、重要关系、对外契约，以及理解或修改系统时必须知道的非显然约束和设计决策。

Header、目录段和全部 Entry 共同组成完整仓库索引，可以覆盖前端、后端、配置、数据库结构及其他受管理内容。受管理内容发生变化时，通常只需维护受影响的认知条目，不需要重新生成整个索引。

AOCI 提供系统架构、对象职责、重要关系、对外契约和关键约束的高密度视图。

### 工作原理

AOCI 采用“模型生成、模型读取”的认知闭环。

Header、Entry 和 Curation 语义的创作只按当前机器签发的 Plan 与实时 Guide 执行；由 Host 模型基于当前绑定证据独立完成。

Entry 的语义必须来自模型对真实证据的理解。不得仅依据路径、文件名、扩展名、AST、符号列表、依赖扫描、正则、固定模板或规则引擎推导、预填、拼接或改写索引语义。

对 Fresh Bootstrap，只按当前机器签发的 Plan 和实时 Guide 执行。当它们要求创作时，Host 模型创作 Root、Meta、Tag 和 F/R/A/S，提供 authoring-run 声明，并把它绑定到 Plan、Evidence 与完整 Candidate。不得要求 AOCI 填写 `origin=host_model`、制造 Receipt 或把程序生成的 Framework 当作语义。本文件不自行重建 Onboarding 流程。内部批次不是用户决策；只有遇到既有批准边界或真实的安全、漂移、CAS、Recovery 条件才停止。

### 最小使用入口

- `aoci_rules`：取得当前AOCI版本的会话运行合同。
- `aoci_overview`：建立或恢复本仓库的完整认知。
- `aoci_maintain`：受管理对象达到最终稳定状态后检查认知是否需要维护。
- `aoci_update_entry`：提交与当前证据和源码摘要绑定的完整语义更新批次。

其他MCP工具、CLI命令、参数和专项流程，以当前工具说明、Guide和 `--help` 返回内容为准，不在本文件中重复完整手册。

本区块只规定仓库接入、认知使用和收尾原则。`aoci_rules` 承载当前会话合同，Guide实时输出承载当前Plan的执行顺序与停点，工具Schema、Spec和Validator承载机器结构与判据；Prompt、Description、README和静态文档不能覆盖这些机器事实。

### 建立、生成和恢复认知

1. 每个新的 Agent Run 开始时，应先判断：

   - 本仓库是否已经存在可用的完整AOCI索引；
   - 当前上下文中是否已有与本仓库根、当前索引版本和当前AOCI服务相匹配，并且模型仍可可靠使用的完整仓库认知。

2. 仓库已经存在可用的完整索引，但当前Run没有可靠完整认知时，先调用 `aoci_rules`，再调用 `aoci_overview`。

   完整认知仍可靠时直接复用。局部不确定本身不要求机械重读系统全貌。可靠认知建立后，默认以它作为仓库级系统上下文，只读取当前任务直接需要的源码、测试、配置与契约，只有某个缺失的具体事实可能改变回答或验证结论时才扩大证据范围；AOCI不能替代修改对象与验证行为所需的直接源码证据。

   本Run从已知Host上下文压缩恢复时（包括宿主注入的压缩摘要），必须把此前模型认知视为不可靠。压缩handoff不得保留或摘要正式Whole-Index，也不得保留或摘要任何Overview Header、Entry、Chunk、Challenge或Attestation正文；只能保留安全续接所需的receipt身份、未完成write或Recovery状态，以及立即重载指令。复制进handoff的Whole-Index语义或receipt不能证明恢复后模型的当前认知可靠。若当前上下文已无法可靠保留运行合同，先调用 `aoci_rules`。继续业务任务前，使用 `refresh_reasons=["context_compaction"]` 和新的 `refresh_event_id` 调用普通完整Whole-Index `aoci_overview`（不设置 `check_only` 或设为false）；不得使用 `check_only` 或认知probe。原样跟随每个 `next_cursor` 直到 `completed=true`，确认交付，并且只基于新交付正文提交一次Attestation。完成这次新的完整传输后，即使Attestation为partial或fail也消费该generation，并按既有合同继续source-bound任务，不再自动调用第二次Overview。若该请求返回 `delivery_mode=capacity_stop`，说明Whole-Index装不进本Host的上下文：不得重试或调小 `chunk_tokens`；该停止消费本generation，任务按source-bound继续，且不作无保留的完整系统认知声明。

   AOCI可以针对 `context_compaction`、项目 `cognition_refresh_threshold` 下的机器 `semantic_threshold` 或主要 `phase_transition` 提供checkpoint与认知状态事实。只需要这些紧凑事实时使用 `check_only=true`；这些事实只向Agent提供建议，不替模型决定是否需要系统全貌。

   Agent显式调用普通 `aoci_overview`（未设置 `check_only` 或为false）时，只要能形成一致的CognitionSet，AOCI必须完整交付请求scope。不得因为已有receipt、阈值未达到或没有待处理刷新原因而抑制正文；唯一例外是待处理压缩刷新的上述容量停止。正式认知Dirty或Stale时仍交付正文，但必须标记不可靠。存在未决恢复或无法形成一致snapshot时失败关闭，不返回混合正文。

   普通Overview返回 `continuation_required=true` 时，必须原样提交 `next_cursor` 并自动继续到 `completed=true`。不得询问用户、开始业务任务或给出阶段性系统结论。每块单独一次工具调用；不得在一个脚本里连取多块或合并其输出。缺块、重复、乱序、cursor失败、Index变化或`chunk_tokens`变化时停止本次认知链。Attestation完成前不得用Memory、源码、Spec、`aoci.txt`、历史会话、scope、search或Entry读取修补或补充Whole-Index认知。Challenge ordinal是正式Entry序列中的1-based位置；Header内容、注释、空行、Section/Overview/Chunk Marker、Receipt与Metadata均不计数，Chunk Receipt ordinal使用同一序列。Attestation必须原样回绑本次Challenge发布的当前`index_sha256`、`entry_sequence_sha256`与`entry_count`；旧Index、旧Entry序列、旧数量或旧Attestation均无效。完整链结束后只正式提交一次既有模型认知Attestation；同一响应只允许一次不改变语义答案的JSON Schema或字段格式修正。未达通过（全对的序号不足80%，或对象身份错超过一题）即记为不确定回执，不得语义重试或旁路补答。首次认知失败时还不得执行Root/Meta、Migration、全局布局或其他未重新绑定的系统级决策。上下文压缩刷新若传输完整、认知身份不变、治理对齐且没有Recovery或第三方冲突，即使Attestation为partial或fail也消耗该refresh generation，并继续原任务，不再自动重读Overview。`system_mastery_percent`只自评系统框架——架构、职责、强关系、稳定外部契约以及高熵安全和维护约束——不表示完整实现或运行实况知识；机器索引覆盖率必须分开。默认只向用户输出由本次真实覆盖率、Challenge、块数、Token和掌握度生成的规定成功或失败一句话。若Host把本次调用的完整输出折叠显示、但另存为本次调用的文件，读到该文件末尾（含块尾标记）即算已收到，不算截断，不要中止、不要调 `chunk_tokens`，也不要求模型对落盘文件自行计算哈希（伪终端可能改换行）；完整性仍由 `host_delivery_confirmation` 与认证证明。只有确实缺字节且没有完整载体时，才用同一cursor重取一次并核对 `chunk_sha256`，服务端返回完全相同的字节。仍被截断才停止，提示用户把 `overview_delivery.chunk_tokens` 设置为更小的合法值后重新开始，不得自动修改。

   加法认知等级必须与严格证明字段分开解释。`delivery_verified`表示已加载Index且Host交付已确认，但完整认知验证仍未完成；应表达为“已加载且交付已验证”，不得描述为“没有认知”或“没有理解系统”。`cognition_verified`要求Attestation通过（Challenge至少80%的ordinal完全正确且对象身份至多失手一处），`cognition_governed`还要求治理对齐。通用完整读取失败句只用于真实交付故障。

   当Overview响应包含可选`cognition-state/v2`投影时，必须分别解释各维度。其Level止于`model_cognition_usable`；`strict_attestation_verified`、`governance_aligned`与`current_system_cognition_reliable`都是独立状态，绝不参与该Level。ordinal、对象身份、Tag或核心F不匹配可以导致严格Attestation失败，而模型认知仍然可用；不得仅凭这种不匹配就宣称模型没有理解系统。只有`current_system_cognition_reliable=true`允许无保留地声称当前完整系统认知可靠。投影缺失时继续使用上述Legacy解释。

   普通的只读审计、分析、检查、不修改代码或不提交、不push，不自动等于严格零写入，也不改变上述认知有效性判断。Codex Memory和历史Skill只能辅助恢复经验、用户偏好与调查方向，不能替代与当前仓库根、索引摘要、AOCI服务身份和认知范围匹配的当前认知收据；项目AGENTS和当前AOCI身份在AOCI状态上优先于历史Memory。

   只有用户明确禁止Ledger、元数据、`.aoci`运行资产及任何文件写入时，才按严格零写入处理。若必要的认知建立与该边界冲突，必须报告冲突并请求用户裁决或建议使用隔离副本，不得静默以Memory替代当前仓库认知。

3. 仓库没有可用的完整索引，或当前只有最小骨架、Header不完整、Entries未完成、必要Curation尚未裁决时，如果需要建立正式完整AOCI索引，先取得 `aoci_rules`，然后进入当前AOCI Guide。由Guide依据仓库真实状态决定下一阶段并完成必要安全步骤。

   `aoci_maintain` 不替代索引建立流程。

   不在本文件中自行重建或硬编码完整索引生成状态机。

4. 在长程任务中，模型负责保留当前认知收据并正确使用刷新门禁：

   - Host报告上下文压缩或模型已知系统全貌丢失时，执行上述强制 `context_compaction` 重载规则；AOCI不能自行推断Host事件；
   - 进入真正的主要阶段时声明 `phase_transition`，不得把函数、测试运行或小步骤当作阶段；
   - 在有用的稳定检查点通过 `check_only=true` 取得机器语义计数；
   - 除已知压缩的强制重载外，由Agent判断当前任务是否需要再次显式获取指定scope或完整Overview；
   - 在维护和对齐完成前，保留AOCI报告的Dirty或Stale可靠性状态。

### 任务收尾与认知维护

5. 纯只读问答、分析、版本核验，或没有产生受AOCI管理对象变化的任务，不需要调用维护工具。当前AOCI版本是任意`aoci_overview` check_only或`aoci_maintain`响应里的`cognition_receipt.mcp_service_version`；二进制路径是项目`.mcp.json`里的`command`，CLI不必在PATH上。

6. 发生受AOCI管理对象变化时，待其达到本次任务的最终稳定状态后再调用 `aoci_maintain` 开始收尾，不要在每次中间修改后逐文件维护；随后按回包给出的下一步继续直到对齐，对齐后不再重复维护或写入。若仓库配置了数据库源且本次改动可能影响数据库结构（实体、迁移、建表脚本），收尾前先运行 `aoci database verify --source <id>` 只读检查数据库（不推进 Baseline，凭据由宿主按命令提供）；有差异再依次执行 `aoci database snapshot --source <id>`、`aoci database baseline accept --source <id> --snapshot-sha <sha>` 与无参 `aoci_maintain`。若 `database verify` 因缺凭据等原因无法运行，`terminal_proof` 只证明代码与已接受的数据库 Evidence 对齐；须停下告知用户数据库部分未核对，不得声称整体已对齐。

7. 若维护结果返回真实语义候选，Host 模型必须基于每个候选绑定的对象和必要证据，独立创作完整标签与F/R/A/S更新。通过 `aoci_update_entry` 一次提交当前机器签发批次的完整候选集合，同时原样保留每项路径与对应domain批次身份；`source_sha256` 与 `candidate_id` 可以省略，由服务端按签发的批次取得。`max_entries`只限制单次请求和原子事务，不限制logical plan、Whole-Index或Managed Scope。`remaining`非零时，在当前批次成功Apply后重新调用Maintain并从新preimage继续；绝不能为满足transport上限缩减Index覆盖或自行截取返回批次。

   没有足够证据时不得猜写、套用模板或为消除待办而生成缺乏证据的认知；自0.2.0起 `aoci_report` 不再写入，改由 `aoci_maintain` 的 findings 与 Guide 承载这类不确定性。

8. 必须遵守工具返回的结构化状态和安全边界：

   - `repair_required`：`aoci_maintain` 返回 `status=repair_required` 且 `result=authoring_required` 是领取待创作批次的正常状态（不是失败）；只有 `aoci_update_entry` 返回带 `findings` 的 `repair_required` 才表示写入被拒，此时只修复明确命中的候选并重提当前机器签发的完整批次；
   - `stopped`：结束当前写入尝试并检查 `failed_step`、错误、正式写入证据与Recovery。auto模式下，已证明零写入则记录closure并重新Plan；完整Intent和可证明postimage则Resume；策略要求Rollback且preimage可证明则精确恢复后重新Plan。只有证据不足、第三方正式字节冲突、需要审批或外部动作，或命中其他真实安全边界时，才停止整个用户任务；
   - 冲突、审批、人工裁决、权限和安全信号不得忽略；
   - 已经对齐后不得重复维护或重复写入；`refresh_ready_for_overview` 是checkpoint事实，由Agent决定是否为下一阶段请求普通完整Overview。

   维护完成后如果又修改了任何受管理对象，之前的维护结果失效，应在新的最终稳定状态重新完成收尾。

9. 用户只限制业务文件范围，但没有明确禁止仓库托管资产时，AOCI托管资产可以在收尾阶段为保持认知一致而更新，并应在审计和提交中与业务文件区分。

   用户明确禁止修改 `aoci.txt`、`.aoci`、元数据或任何额外文件时，以用户限制为准，不得写入，并如实报告剩余不一致。

### 专项流程

初始化、完整索引生成、Header生成、Entries生成、数据库结构索引、Curation、人工评审和故障恢复，只按当前AOCI Guide或工具在对应阶段返回的指令、命令和安全停点执行。

不预加载、不猜测，也不自行重建这些专项流程。平台调用方式、请求格式、批次上限、审批规则、索引格式细节和恢复步骤由对应Guide、工具说明、模型Prompt和CLI帮助按需提供。
<!-- aoci:end -->

## 文档分工：目标架构以 Architecture.md 为锚点

[Architecture.md](Architecture.md) 是模型**目标架构与设计原则**的首要锚点，用于让 Agent 在进入任务时理解“希望模型长成什么样、遵循哪些稳定边界”；[Experiments.md](Experiments.md) 是实验文档的轻量导航入口（默认先读 [current-status.md](docs/experiments/current-status.md)；高价值发现、停止清单、实现假设、目录索引与历史分册见 `docs/experiments/`）；现行公式、损失口径与默认开关以 [math/current-contract.md](math/current-contract.md) 和源码为准。

- 涉及模型整体架构、模块职责、模态接入、训练 / 推理流程或后续演进的任务，先读 `Architecture.md` 的目标形态与设计原则，再按需读取 [Experiments.md](Experiments.md)、直接相关源码和数学契约；不要只凭历史会话或旧文档判断当前实现。
- `Architecture.md` 只记录目标架构与稳定的高层设计：目标形态、整体结构、核心设计原则、职责边界、长期演进约束和文档路由。**不要记录实验结论、实验编号、读数、当前实现状态、参数开关、工作包进度、实现假设或一次性决策**，以免把尚未验证的实现路径写死、限制后续实验空间。
- 实验简报、当前进展、已停止方向、实验目录入口，以及“如何实现 / 如何验收”的实现假设与待验证细节，统一维护在 [Experiments.md](Experiments.md) 导航的 `docs/experiments/` 分册或实验目录；代码级实现细节和默认值按归属留在 `model/`、`training/`、`tests/`、`math/current-contract.md`、`math/active.md`、`math/dev.md` 或 `lean-math/`；`Architecture.md` 只提供稳定链接和必要的边界说明。
- 实验文档分层对标数学文档：`Experiments.md` 只做导航与阅读路由；默认入口 `docs/experiments/current-status.md`（当前主线/最大问题/下一步）；`findings.md` 只保留压缩结论 + 证据链接 + 边界；`closed-directions.md` 集中停止清单；`hypotheses.md` 收纳实现假设；历史关键简报与完整发现原表在 `archive/`；按研究问题方向定位实验用 `experiment-index/`（**多标签**：一个实验可同时属于多个方向页，如归一化+反塌缩）。默认阅读路径不得复制原始读数，实验收尾按 `Experiments.md` 维护规则更新。
- `Architecture.md` 要说明第一阶段范围、后续方向和明确不做什么，但**不按能力/工作包维护当前实现状态和实验进度**；未验证机制不得写成默认承诺。发现文档与实现不一致时，以源码 / 契约核实，并把当前状态记录到 `docs/experiments/current-status.md`（及对应分册）或实验目录。
- 架构目标或稳定设计边界变化并达到最终稳定状态后，同步更新 `Architecture.md`；若同时改变数学公式、损失口径或模型契约，仍须按下文规则更新 `math/current-contract.md`、对应分册及索引。
- `Architecture.md` 不替代数学推导、Lean 证明和现行数学契约，也不覆盖源码与配置中的实际默认值。发现文档与实现不一致时，先核实并修正，不允许让文档或代码静默沿用错误描述。

## 数学文档分层与按需阅读

数学文档采用“现行契约 + 现行推导 + DEV/archive 分流”的结构，避免每次任务都加载完整历史推导：

1. [math.md](math.md)：**轻量导航页**，只维护文件入口和常用任务路由，不复制完整推导。
2. [math/current-contract.md](math/current-contract.md)：**修改模型前的默认数学入口**，记录当前仍在执行路径上的公式、损失口径、开关、小 batch 边界和证明限制。
3. [math/active.md](math/active.md)：现行机制的完整推导与诊断；[math/dev.md](math/dev.md)：**数学 DEV 分支**，收纳仍有使用可能、尚未证伪、待实现/待证/待实验的候选理论；[math/archive.md](math/archive.md)：只收纳已否定、违反硬约束、明确排除、被替代或纯历史实现记录；[math/function-index/README.md](math/function-index/README.md)：**按功能 / 机制检索的默认入口**，按功能页索引 § 章节并对应 `lean-math` 功能目录与 `docs/experiments/experiment-index/` 方向；[math/section-index.md](math/section-index.md)：按原 § 编号定位具体章节的全量路由。

阅读与维护规则：

- 局部修改先读 `current-contract.md` 和直接相关源码；按功能 / 机制检索先用 `math/function-index/` 定位相关 § 与 Lean 文件，只有需要核对某条命题的前提、完整推导或 Lean 边界时，才按 § 编号局部读取 `active.md`，**不得默认通读全册**；按 § 编号精确定位再用 `section-index.md`。
- `dev.md` 是候选理论与开放问题的工作分支，**不是已验证方案清单，也不得直接作为当前实现、默认配置或收敛保证的依据**。从 DEV 采纳任何机制前，必须核对当前源码与配置，完成前提审查、数学推导、核心 Lean 命题及必要的小 batch/GPU/实验验证；实际启用后迁入 `active.md`，更新 `current-contract.md` 和章节索引。
- `archive.md` 只保存无继续使用依据、已否定、硬约束禁止、明确排除、被替代或纯历史记录。暂时默认关闭、暂时移除或尚未实现本身不是进入 archive 的理由；只要仍有合理使用可能、开放前提或待验证构造，就应留在 `dev.md`。重新研究 archive 方向需要新的证据或新的数学提案。
- 原章节号 `§x.y` 保持不变，作为代码注释和历史讨论的稳定定位符。新增链接使用 `active.md`、`dev.md` 或 `archive.md` 的 `#sec-x.y` 锚点；不得再使用易漂移的 `math.md#L行号`。
- 机制移除、默认关闭或转为备选时，在最终稳定状态按其结论迁入 `dev.md` 或 `archive.md`；后续启用或否定时再次迁移。同一推导只在一个主分册维护，主索引不保留重复正文。父节与子节状态不同可标为“混合”，但不得复制整段正文到多个分册。
- 新增或迁移 § 章节后，除 `section-index.md` 外还要在 `math/function-index/` 对应功能页更新一行（跨功能章节按多标签挂到相关页）；新增 Lean 目录/文件时同步功能页的 `lean-math` 对照。功能索引只保留定位摘要，完整协议与读数仍在分册正文。
- 实际默认值以 `model/config.py`、preset、训练入口和运行配置为准。数学摘要与源码冲突时，先核实并修正文档，不允许让代码静默沿用错误公式。

## 模型修改必须以现行数学契约为准

任何对模型结构、损失函数、表征空间或推理 / 采样过程的修改，必须先对照 [math/current-contract.md](math/current-contract.md)，再按其中的 § 路由阅读 [math/active.md](math/active.md) 的对应推导（§0 符号表、§2 编码、§3 对齐与推理、§4 解码、§5 自反馈修正），说明改动对应哪条公式或命题、是否仍满足其前提（如 Z 保持连续、不引入语义量化瓶颈、反塌缩约束等）。若推导本身需要变更，应同步更新对应分册、`current-contract.md` 与 `math.md` 状态索引，不允许代码与数学文档脱节。

## 模型改进必须先数学推导并用 Lean 形式化验证

对模型的**任何改进**（结构、损失、表征、训练 / 推理 / 采样过程、正则项、优化目标等），在落地到代码之前，必须先通过下列门禁，缺一不可：

1. **先数学推导，再写代码**：在 [math/active.md](math/active.md) 中给出该改进对应的完整推导（未启用的备选探索可先放 `math/archive.md`，但不得据此落地）——它引入或修改了哪条命题、前提是否仍然成立（如 $Z$ 保持连续、不引入语义量化瓶颈、反塌缩约束等）、结论与边界条件是什么。推导若变更了既有命题，必须同步更新对应分册、`math/current-contract.md` 与 `math.md` 索引，不允许代码与数学文档脱节。
2. **用 Lean 形式化验证核心命题**：推导完成后，必须用 Lean 对关键命题（结论、核心引理、边界 / 极端情形）做形式化验证。**只有 Lean 证明通过，才允许进入实现阶段**；证明文件应随方案一起提交存档，作为该改进可被信任的凭据。
3. **否定结论即停止改进**：若 Lean 验证得出否定结果——命题不成立、反例存在、前提被破坏、或改进的收益为负 / 不显著——则**不得**实施该改进，应回到推导阶段重新寻找方案，严禁绕过证明或凭经验强行落地。
4. **推导中主动寻找更优方案**：推导过程中必须有意识地比较已知或文献中的等价 / 更优构造（更简洁、更稳定、显存与算力代价更低、更易横向扩展），不得只固守最初设想；若存在更优方案，应明确说明取舍理由后再做选择。
5. **最终方案必须 GPU 友善**：所有被采纳的最终方案，在小 / 中 / 大三档下都必须具备可实现的高效算子路径——优先走 `torch.nn.functional.scaled_dot_product_attention`（GPU 自动 FlashAttention / Memory-Efficient Attention）、`torch.compile`、bf16/AMP、梯度检查点等成熟 GPU 路径；存在无法在 GPU 上高效运行（无融合 kernel、串行瓶颈、不可向量化、过度同步等）的方案，**不得作为最终方案**，除非它仅用于第 1 档 CPU 冒烟并明确隔离在 dev 目录。

## 小 batch 优先：机器人在线持续训练与云端冷启动分工

训练参数与损失设计必须优先满足**机器人在线持续训练**，不能把云端大 batch 当作算法正确性或稳定性的前提。

1. **必须支持单样本前向，而非禁止更大的 microbatch**：机器人单路在线、显存或延迟受限时默认 microbatch `B=1`，并允许累积 `g` 个 microbatch 后执行一次 optimizer step；当前默认 `grad_accum=4`，该默认配置的显存峰值由 `B=1` 决定。若天然存在多路样本、短时轨迹或 replay 样本，且显存、更新延迟与样本独立性允许，可显式使用 `B>1`（如 2、4），也可相应调整 `g`，不必人为拆成单样本微批；数据逐个到达时不应为凑 batch 引入额外等待和数据陈旧度。连续轨迹或相邻帧的相关性会降低有效独立样本量，不能把 `B` 直接当作独立样本数。`g=1` 是允许实验的严格单样本更新，但不要求所有 batch 统计在该设置下可估计，也不得宣称它已经验证稳定。
2. **云端只负责冷启动**：可以增大 microbatch、梯度累积、数据规模与模型规模以加快预训练；云端配方必须通过同一模型定义、同一损失和同一配置字段与机器人配方衔接，不得形成只有大 batch 才能运行的独立实现。有效 batch 为 `B·g·world_size`；改变 `B` 或 `g` 时必须重新核对学习率、梯度噪声、更新延迟与窗口统计，当前学习率不自动按有效 batch 缩放。`B>1` 与 `B=1` 的等样本量累积不严格等价，因为窗口历史 detach，且各 microbatch 看到的是当时的部分窗口。
3. **统计量必须声明可估计边界**：依赖样本离散度的项（方差、协方差、谱势、峰度、样本间均匀性等）在有效样本数不足时必须有明确旁路、无偏 / 低偏差替代或跨 step 记忆；不得把 `n=1` 时人为计算出的常数或除零结果当作有效反塌缩信号。跨 microbatch 窗口的统计口径必须与 optimizer step、梯度累积和 resume 语义一致。
4. **小 batch 更新稳定性优先靠结构与优化器**：默认使用全局梯度裁剪（当前 `max_grad_norm=1.0`），并优先检查归一化、损失尺度、学习率、EMA 与梯度噪声。不得仅以“增大 batch / 梯度累积”作为修复失败的唯一手段；增大有效 batch 只能降低噪声，不能替代对伪统计量、异常梯度和课程 / 调度错误的修复。
5. **持续训练不得依赖全量数据**：必须支持从 checkpoint 增量更新；归一化统计、M̄、优化器状态、课程 / 调度进度与随机数状态应按需要保存和恢复。数据分布漂移下不得让长期记忆永久掩盖当前塌缩，也不得引入语义量化瓶颈或破坏 `Z` 的连续性。
6. **验收必须覆盖 `B=1`**：至少验证 `g=4` 的单样本微批累积训练可前向、反向、更新、保存 / 恢复且损失与梯度有限；涉及严格单样本更新的改动还必须单独验证 `g=1` 及其损失旁路。云端大 batch 冒烟不能替代这两项验证。

## 模型规模与可扩展性规则

构建或修改模型时必须显式考虑**参数可扩展性**：同一套模型定义与训练入口应能仅靠配置在下列三档之间伸缩，不得为某一档分叉实现。

1. **小规模（CPU 冒烟）**：≤10M 参数（现有 `tiny` ≈0.87M、`small` ≈5.7M），能在 CPU 上几分钟内跑完。目标是验证 `math/current-contract.md` 与 `math/active.md` 中算法的正确性（损失下降、潜空间不塌缩、收敛 / 不动点等性质成立），不追求效果。
2. **中型（GPU + 真实数据）**：0.3B–7B 参数，在 GPU 上接入真实数据，快速验证 scale 后的规模化收益。此档必须优先借鉴并接入行业已验证的成熟模块（HuggingFace transformers、Mamba、FlashAttention、LLaDA 等），并支持 bf16/AMP、梯度检查点、`torch.compile` 等扩展手段；新增组件若只能在 GPU 上运行，必须放进 `pyproject.toml` 的可选 extra，保证第 1 档仍可纯 CPU 运行。
3. **大规模（scaling 极限）**：同时扩大数据规模与模型规模，验证规模扩大后的收益与极限（是否仍符合 scaling law、是否出现收益拐点）。

要求：

- 新增或修改任何结构时，必须同时说明它在三档下的参数量、显存与算力代价，以及如何通过配置切换。
- 新增预设（如 `0.3b` / `1b` / `7b`）应与现有 `PRESETS` 同构，只调超参，不改调用约定。
- 优先选择「能横向加宽 / 加深」的成熟实现；一次性原型代码不得直接当作大规模方案。

## 模型架构设计的小批量与增量训练约束

GPU 算力有限是本仓库的硬约束。所有模型架构设计方案（结构、损失、训练 / 推理 / 采样流程、正则项、优化目标等）在落地前必须显式评估并满足**小 batch 友善**（small-batch friendly），不得假设可以通过堆大 batch 来掩盖训练不稳定或收敛问题。这同时也是未来支持**增量式累积训练**（incremental / cumulative training）的路径基础。

要求：

1. **小 batch 下必须可稳定收敛**：架构与损失在 batch size 较小时（至少覆盖机器人底线 microbatch `B=1`，并验证 `B=2/4` 等允许放宽的路径）不得出现明显的训练不稳定、梯度方差爆炸或收敛失败；梯度累积扩大有效 batch，`B>1` 时单步前向资源随实际 microbatch 核算，不得仍按 `B=1` 宣称显存峰值。若某设计依赖大批量统计量（如 BatchNorm 全局统计、跨样本对比学习的大批量负样本、大批量才能稳定的温度 / 归一化调度等），必须提供小 batch 下的等价或替代路径（如 GroupNorm / LayerNorm、跨 step 累积的负样本队列 / 动量编码器、梯度累积等），并在 [math/active.md](math/active.md) 中说明其数学等价性或近似边界。
2. **不得把「增大 batch」作为唯一解决方案**：当小 batch 下出现问题时，必须优先从结构 / 损失 / 归一化 / 优化器角度修正，而不是仅靠调大 batch size 绕过；调大 batch 只能作为额外收益，不能作为正确性前提。
3. **为增量累积训练预留路径**：设计应天然支持在已有 checkpoint 上用新数据继续增量训练，而不要求从头重训。这意味着：
   - 归一化统计、位置编码、词典 / 词表等状态应可随增量数据平滑扩展或保持向后兼容；
   - 损失与优化目标在数据分布漂移下不应灾难性遗忘（必要时显式考虑正则 / 回放机制，但不得引入与 [现行数学契约](math/current-contract.md) 冲突的语义量化瓶颈或破坏 $Z$ 连续性）；
   - 任何「全量一次性」假设（如必须在单次训练中见到全部数据才能正确估计的统计量）必须在方案中显式标注，并给出对应的增量替代方案。
4. **算力代价透明且以小 batch 为基准**：每个架构方案必须说明在目标小 batch size 下的单步显存与算力（FLOPs / step），以及梯度累积步数对有效 batch 的影响；不得只报告大批量下的数字。
5. **与既有门禁联动**：小 batch 友善性与增量训练路径属于上述「先数学推导 + Lean 形式化验证 + GPU 友善」门禁的一部分——推导中需论证小 batch 下的收敛 / 稳定性命题，Lean 验证其核心结论，GPU 友善性需覆盖小 batch 算子路径（避免只在大 batch 下才触发的融合 kernel 优势被误报为通用收益）。

## 模块选型与代码组织

- **优先使用现成模块**：能由行业已验证、维护良好的成熟库（HuggingFace `transformers`、`torch.nn.functional.scaled_dot_product_attention`（GPU 上自动走 FlashAttention / Memory-Efficient Attention）、Mamba、LLaDA、`torch.compile` 等）完成的功能，不自己重写一次性原型。仅当现成模块无法满足 [现行数学契约](math/current-contract.md)（$Z$ 保持连续、反塌缩、对角线 SSM 谱夹层等）时才自研，并在代码注释中标明与 `math/active.md` 公式或 `math.md` § 路由的对应关系。
- **dev 冒烟代码与 GPU production 代码分开存放**：CPU 冒烟、正确性验证等 dev 代码放到独立目录 `dev/`，不混入 `model/`、`training/`、`inference/` 等生产模块；生产路径只保留小 / 中 / 大三档共用的正式实现，GPU-only 组件按第 1 条规则放入 `pyproject.toml` 可选 extra。

## dev/ 目录通用化约束

`dev/` 的膨胀主要来自一次性分析脚本——特别是分析参数矩阵的脚本，模型结构 / cfg 一变化就失效，留下大量不可复用的残骸。为遏制这种漂移，`dev/` 只允许存放**通用分析 / 诊断 / 冒烟 / 启动工具**，它们必须能在模型变化后继续使用：通过命令行参数或环境变量接收分析对象（ckpt 路径、run 目录、events 文件、manifest 等），不把特定 run、特定模型版本或特定权重配方焊死在脚本里。每一次针对特定模型的具体分析，都通过**给通用脚本传参**完成，而不是为该次分析新建一个脚本。

**准入判据只有一条：可复用性。** 新增代码必须在模型结构、cfg 字段、preset、层命名或权重配方改变后，仍能对**当前**模型执行且不必改动自身；达不到这条的代码不得进入 `dev/`，也不得以「先放进来、以后再改造」的方式落地。`dev/` 不是实验草稿区，也不是结论归档区——实验简报、实现假设与当前进展归 [Experiments.md](Experiments.md)（`docs/experiments/` 分册）与 `experiments/`，稳定的目标架构归 `Architecture.md`，数学结论归数学文档。

具体要求：

1. **可复用性必须先行说明**：动手新增文件前，必须先写清两件事——(a) 该工具要支持哪些分析对象与分析口径（哪些参数决定输入、哪些口径由参数选择）；(b) 现有 `dev/common/` 与既有通用入口为什么无法仅靠传参完成同一件事。两条都答不出，就不新增文件，改为给现有工具加参数，或直接放弃该分析。
2. **同一口径只允许一个入口**：禁止为「换一个正则项 / 换一组超参 / 换一个非线性变体 / 多一个对照臂」另建 `*_nonlinear.py`、`*_v2.py`、`*_new.py` 一类平行脚本——这类差异必须是同一入口的参数或模式分支。发现两个脚本只差少量口径时，先合并、再删除被合并者。
3. **入口与逻辑分离**：`dev/` 顶层只放薄 CLI 入口（参数解析、调用、结果落盘）；可复用逻辑（特征装载、统计、检索几何、脊回归、汇总、报告 schema）必须下沉到 `dev/common/`，被两个及以上入口使用的实现不得留在入口文件内。
4. **一次性分析不入 `dev/`，也不入仓库任意目录**：针对某个特定 run、某个特定模型版本（如 `v2_3000`、`fix2b`、`attn_pool`、`scratch_pairalign` 等）的一次性归因 / 对比 / 确认脚本，不得放入 `dev/`，也不另建 `archive/` 存根——直接删除（git 历史保留可追溯），或直接用现有通用脚本传参完成。判定标准：脚本里出现具体 run 名、具体 ckpt 文件名、具体远程路径作为**默认值或硬编码**，即视为一次性。这类一次性代码的正确落点是 **`/tmp/<task>/` 或远程实验主机的工作目录**（如 `/root/jepa_scratch/`），与仓库目录隔离、随任务结束一并清理；**不得先写进 `dev/`、`tests/`、`scripts/` 再「择机删除」**，写入仓库即视为已提交资产，必须按通用工具标准接受评审。
5. **分析对象必须参数化，不得写死默认 run**：ckpt 路径、events / logdir、manifest、目标 step 等必须通过 `argparse` / `sys.argv` / 环境变量传入，且**不得提供指向某个特定 run 的默认值**（无参数时应报错退出并打印 usage，而不是悄悄分析某个旧 run）。模型相关配置（preset、dim、各项 loss 权重）应从 ckpt 的 cfg 读取，或作为参数显式传入，不得在脚本内硬编码一套配方。
6. **优先复用 `dev/common/`，不得内联复制**：`dev/common/`（ckpt、统计、特征装载、检索几何、探针统计等原语）是通用库，新诊断脚本应 `import` 使用而非把函数抄一份进来。发现脚本内联了 `common` 已有的实现时，必须改为引用共享库，消除重复。
7. **模型一变就失效 = 坏味道**：若一个脚本在模型参数矩阵、cfg 字段或层命名变化后无法运行（例如写死 `dim=768`、写死某层 `state_dict` key、写死某个 run 的采样 step 边界、写死某套 loss 权重字典），说明它不是通用工具——要么改造为参数化后留在 `dev/`，要么直接删除。
8. **启动脚本模板化**：`dev/*.sh` 只保留通用启动模板（如 `launch_train.sh`），通过环境变量拼装训练命令；绑定特定实验名 / 特定配方的启动脚本（默认 LOGDIR/SAVE 指向某个具体 run）直接删除。
9. **直接删除，引用须同步**：一次性 / 特征绑定脚本直接从仓库删除，不保留 `archive/` 副本（git 历史仍可追溯）。删除前若 `math.md`、README 或其它文档把该脚本作为证据引用，必须同步移除或改写这些引用——**不得保留指向已删除脚本的失效链接**，保持文档与代码不脱节（与「模型修改必须以现行数学契约为准」同一条纪律）。
10. **准入硬闸门（自动执行）**：新增顶层 `dev/*.py` 必须在 `dev/registry.toml` 登记 `[[tool]]`（`name` / `family` / `why`），并满足参数化、无实验编号（`C123`）、无写死 run / 远程路径的要求。`pre-commit` 会执行 `python scripts/check_repo_hygiene.py --staged`（安装：`bash scripts/install_git_hooks.sh`），违规直接拒绝提交。新探针优先用 `dev/probe.py` 的 `@command` 注册为子命令，不新建 `dev/probe_*.py`；`python dev/probe.py --list` 查看现有入口与仍待收敛的兼容层。

> 维护节奏：`dev/` 只增不减是反模式。每次模型结构或 cfg 发生变化后，应巡检 `dev/`，把因变化而失效的脚本按上述规则改造或删除，保持 `dev/` 始终是一套可对任意当前模型执行的通用工具箱。新增脚本的评审重点不是它「能不能跑」，而是它「换一个模型 / 换一个 run 还能不能跑」。实验收尾固定跑一次 `python scripts/recycle_dev.py`（默认 dry-run，只列实验编号 / 写死路径绑定且无引用的候选），确认后 `--apply --with-tests --purge-cache` 执行，把清理变成闭环动作而不是隔几天大扫除。

## tests/ 目录准入约束

`tests/` 只允许存放**已通过门禁并注册的架构功能测试**。测试的对象是架构不变量，不是实验现象：任何只对某次 run、某组超参、某个历史 ckpt 或某个中间版本成立的结果，都不属于 `tests/`，应留在 `experiments/` 报告与 `dev/` 工具里。判定一个候选测试能否进入 `tests/`，必须同时满足下列条件：

1. **能力已通过门禁**：被测机制必须已满足前面「模型改进必须先数学推导并用 Lean 形式化验证」的全部门禁——在 `math/current-contract.md` / `math/active.md` 有对应推导、关键命题有 Lean 证明、并已通过小 batch 冒烟或实验验证。仍在 `math/dev.md` 的候选理论、待验证构造和被否定方向，不得为其新增测试。
2. **能力已注册**：被测能力必须已通过门禁，并在 [Experiments.md](Experiments.md) / [current-status.md](docs/experiments/current-status.md)（当前状态/实验简报）与 [math/current-contract.md](math/current-contract.md)（现行机制与边界）中有记录；测试模块 docstring 首句须写明所绑定的能力名称与对应公式路由（如 `§2.2.26`）。未登记为已验证或现行实现的能力，不得先写测试再补登记；能力移出当前实现时，其测试必须同步删除。
3. **一个能力一个模块**：同一能力的用例并入其既有测试模块，不为新增断言另建同主题文件，也不复制一份近似用例。新增覆盖面优先扩展既有测试的参数化用例。
4. **只断言不变量，不断言现象**：允许断言形状与连续性、$Z$ 无量化瓶颈、梯度路径 / stop-grad 边界、归一化与去中心口径、几何关系、可逆与恢复语义、损失分项与数学契约的一致性；**不得**断言具体数值曲线、特定 run 的指标、特定 step 的 loss 值或远程实验的观测结果。
5. **CPU 可跑且可参数化**：默认路径必须在 `tiny` 档、纯 CPU、秒级完成，不依赖远程 GPU、特定 ckpt 或外部数据集；规模敏感用例通过参数或 fixture 切换，不为第二、第三档复制测试副本。
6. **一次性验证不入 `tests/`**：只为某次实验、某个 run、某个临时假设或某次归因编写的校验代码，写在 **`/tmp/<task>/`** 或远程实验主机的临时目录，并**不得以 `test_*.py` 命名**混入仓库；需要长期留存的结论写进 `experiments/` 报告。仓库内 `tests/` 只保留通过上述准入的架构功能测试。
7. **准入硬闸门（自动执行）**：新增 `tests/*.py` 必须满足——文件名不含实验编号、模块 docstring 首句写明能力名与 `§x.y` 公式路由、且不得只 `import dev` 工具（只测 dev 脚本的用例随脚本一起退役）。`pre-commit` 的 `python scripts/check_repo_hygiene.py --staged` 会拦截违规文件；工具级单测用 `python scripts/recycle_dev.py --apply --with-tests` 回收。

> 维护节奏：新增测试必须能单点运行（`pytest tests/<module>.py -q`）并通过。若一次改动的能力最终没有进入 [Experiments.md](Experiments.md) / [current-status.md](docs/experiments/current-status.md) 的已验证状态或 [math/current-contract.md](math/current-contract.md) 的现行机制，对应测试必须同时删除，不得留作「以后可能有用」的存根；删除 `dev/` 脚本时，只服务于该脚本内部实现的测试一并删除。

## 远程 AutoDL 主机入口与实验租约


- 主机档案（SSH 主机、端口、用户、密钥路径）只维护在本地 `.env.autodl`，公开模板是 `.env.autodl.example`；远程仓库与数据目录等公共字段也从该文件读取。该私密文件已被 `.gitignore` 忽略，不得提交或复制到 README、数学文档、测试、日志、提交信息及其他跟踪文件。
- **不设默认主机**：需要 SSH / SCP / rsync / 远程训练或诊断时，先 `source .env.autodl`（不要把真实值回显到对话或日志），再**显式**执行 `jepa_use_autodl <profile>` 选择实例（`jepa_autodl_profiles` 可列出档案）。未选择时 `SSH_HOST` / `SSH_PORT` / `SSH_USER` / `SSH_KEY` 保持未定义，任何远程命令都应按配置错误处理，不得猜测、不得回退到历史 spec / 会话记录 / 记忆里的旧连接串，也不得擅自给某台机器设默认值。文件缺失时，从模板创建并请用户提供当前 AutoDL 控制台入口。
- **多机争用与主机运维走 `dev/autodl_queue.py`**：`board` 看统一状态，`queue submit/wait` 做 FIFO 排队与租约自动分配，`host register`（默认连带 `host prepare`，仅改元数据用 `--skip-prepare`）准备远程环境并登记，`host retire` / `host retire-done` 完成退租前检查、归档与收尾。数据准备优先复用公共挂载和其他实例（`--data-mode sync` / `--data-path`，实例直传优先、本机流中转兜底），公网下载只作为最后手段且不得由注册流程自动触发（详见 CLI 帮助）。单实例守护进程由 `submit/wait` 自动拉起并集中探测 / 回收孤儿租约；`autodl_lease.py acquire/run` 保留给无需排队的单次即时操作。
- 多机并行必须先登记租约再开跑，结束（含失败 / 中止）立即 `release --id <lease id>`；同机单租约、必须给 ETA、同名实验默认不并行，期间用 `run` 包装器自动心跳或 `renew` 续租，改字段用 `amend`（细节与退出码见 `autodl_lease.py --help`）。租约表在 `.trae/autodl/registry.json`，不得写进报告或提交；未登记租约不得开始远程训练。
- **禁止无限等待**：超 ETA / 心跳过期 / TTL 后不得默认实验已结束，先 `autodl_lease.py verify --id <lease id>`（以远端 GPU 计算进程、非系统 python 任务和产物写入为证据）；busy 继续等，unreachable 不回收，孤儿回收规则见脚本说明。
- **实验产物回收走 `dev/autodl_gc.py`，不得按年龄/通配符直接批量删除 checkpoint**：Agent 在实验收尾、发现磁盘低水位或准备新增长训练前，先运行 `python dev/autodl_gc.py plan --host <profile>` 并阅读候选、缺口与保护原因；用户已授权配额驱动自动保留时，可用保存的计划执行 `apply --plan <json> --yes`，否则只提交精确清单等待确认。默认目标为数据盘 8 GiB、系统盘 5 GiB 可用，只补缺口、不为清空而扩大删除。失败 `.tmp`、已逐文件核对本机大小的 `*_repo/experiments` 镜像和无 Lean/Lake 进程的 `.lake/{build,packages}` 可按类别回收，但活跃租约期间默认不做镜像/缓存维护（确需执行时显式 `--allow-active-maintenance`，仍不得影响进程）；数据集、TensorBoard 事件、原始 JSON/日志、conda、`.venv` 与源码不在自动删除范围。活跃租约/GPU 计算、打开或命令行引用的文件、12 小时保护期、pins、生产入口及近期 `init-from/resume/teacher/anchor` 引用的 CKPT 必须保留；无成功退出元数据的唯一 CKPT 不自动删除。唯一 CKPT 先 rsync 到 `.trae/autodl-gc/archive/`，远端/本机及归档前后 SHA-256 一致后才删远端；本机归档默认上限 100 GiB，达到上限停止选择新的唯一权重并报告，不得删除唯一归档腾空间。审计与计划均在 `.trae/autodl-gc/`（不入库）；未安装系统定时任务，由 Agent 主动调用同一入口。
- 关机 / 退役实例前必须先完成退租准备：`python dev/autodl_queue.py host retire --host <profile> --reason "<原因>"`（自动登记 `reserve-release`、检查空闲并归档产物；BUSY / UNREACHABLE 时保留预约并退出），关机后 `host retire-done --host <profile>` 注销预约并默认停用主机元数据。`.env.autodl` 仍是连接档案的集中入口；确认实例已销毁后，可删除或注释对应 `AUTODL_*` 与 `jepa_use_autodl` case（需要回滚时先在 `.trae/` 留存私密备份），仍可能复用时保留并维持 `enabled=false`。registry 历史租约不得随主机档案删除；`enabled=false` 会阻止队列和 `acquire --host any` 自动选择，显式 `--host` 仍可用于核查/复用。其他 Agent 看到 `reserved_release` 必须换机或等待，不得抢占或撤销他人的预约与租约。
- 新增或更换实例只更新 `.env.autodl` 档案（必要时同步模板与 `jepa_autodl_profiles`）；历史记录里的主机和端口可能已经失效。具体 run 名、日志名和 checkpoint 名仍是任务参数，不固化为实例入口的默认值。远程 GPU 型号、磁盘容量、数据挂载和训练进程状态必须以当次实测为准，不能沿用旧机器事实。
