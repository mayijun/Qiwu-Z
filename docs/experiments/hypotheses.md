<a id="arch-implementation-hypotheses"></a>
# 架构实现假设与待验证细节（原 §4，自 Architecture.md 迁移）

> 归档日期：2026-12-17；原 `Experiments.md` §4 内容原样搬迁（含原锚点 `arch-implementation-hypotheses` 及各小节锚点）。

> 本节收纳从 Architecture.md 迁出的“如何实现 / 如何验收”细节。它们只是候选实现假设与方法记录，**未必正确、需要在实验中检验**；Architecture.md 只保留目标形态与高层设计原则，不再把实现细节写成架构约束。相关实验证据与现状见 [current-status.md](current-status.md)、[findings.md](findings.md) 与 [experiment-index/README.md](experiment-index/README.md)。

<a id="alignment-verification-hypotheses"></a>
### 4.1 对齐、表示、可消费性的验收假设

- **三类目标分开验收（候选原则）**：对齐（跨模态语义关系是否有稳定可比较度量）、表示（共享 \(Z\) 是否保留任务内容、几何是否健康、优化是否稳定）、可消费性（decoder 或任务头是否真正使用共享 \(Z\) 的样本级信息）。三者互不蕴含；低损失、方差健康、低秩修复或谱健康不能单独证明对齐；能线性读出或检索不等于下游可消费。
- **语义边界与可预测性分级必检（C782/C783；2026-12-21 边界修正；重大架构问题）**：Z 应承载同模态与跨模态两类可预测/可推理语义；跨模态可预测成分需跨模态对齐，同模态可预测成分进入模态私有成分、不参与跨模态对齐，其余细节由 decoder 先验/随机性补全。可预测性分级：P0 直接可见事实（物体/颜色/数量/动作/空间关系）进共享对齐；P1 背景/时代/情境/社会关系渐变；P2 主观评价/叙事跨模态不可预测；P3 句式/语气/长度/来源语气不是图像语义。C782 meta 混了 P1/P2/P3，不能整体判“不可预测混入”。新/发布 ckpt 验收前须跑 `dev/probe.py semantic_alignment`（P0–P3 最小对 bundle、`ckpt_check.status=pass`），看分层、`margin_diff`、shared/private 投影、`hit`/`hit_drop` 与 neutral 对照，按同/跨模态可预测性 2×2 判断泄漏与遗漏；缺必检类别标 `incomplete`，不得凭单一 retrieval top1 或 `change_cos` 声称 Z 干净。探针输出 `continuous_scores` 与 `uncertainty`（聚类 bootstrap），不输出硬 pass/fail 语义标签。证据：[C783 README](../../experiments/2026-12-20_c783-minimal-pair-counterfactual/README.md)、[C782 README](../../experiments/2026-12-20_c782-controlled-caption-counterfactual/README.md)。
- **单一指标不能替代跨层验证**：对齐既可以由训练目标塑造，也可以由结构、外部语义接口或后处理标定提供，具体路径应由实验决定，不在架构层固定。[current-status.md](current-status.md) 与 [findings.md](findings.md) 记录了当前统一读数下的经验判断（含结构对齐、损失侧机制、tap 口径错配等），它们仍是待验证/可修正的实验结论。
- **语义接口线与表示学习线（候选分工）**：语义接口线提供稳定的跨模态语义度量、检索与记忆接口，服务评估、外部记忆与任务读取，可为只读结构/外部教师读出，不干预生成主路径；表示学习线在连续共享 \(Z\) 上学习内容、关系与动力学，由记忆系统作为训练指南针辅助在线训练。两条线共享连续 \(Z\) 接口与验收纪律，不要求由同一组损失/参数同时完成，也不得互相外推收益。
- **读出与训练解耦（候选实现约束）**：语义检索、教师读出、记忆读出、教师 bank / 样本级评测建议作为独立、只读、可关闭接口；不得进入 JEPA 目标、reader、decoder 或 Flow，也不得绕过 \(Z\)-only 边界。具体候选（语义锚定、教师帧+CSLS、声明式读出路由、坐标保护等）见 [findings.md](findings.md)（尤其 A1/A5）；它们不是架构承诺。
- **口径一致（实验假设）**：训练损失作用的对象与评测读出的对象必须一致（例如 pooled 损失所用 tap 与导出/评测 tap 必须同源），否则阴性与阳性都只在该口径内成立，不能外推。仪器错配的发现与复核实验见 [findings.md](findings.md) 与 [archive/findings-full.md](archive/findings-full.md)。

<a id="multimodal-access-hypotheses"></a>
### 4.2 模态接入、厚接口与记忆系统的实现假设

- **变长接入与训练路径**：新模态需要自己的编码器、变长接口、有效位置协议、共同维度投影，以及与已有 \(Z\) 或任务相连的训练目标；可先冻结已有共享核心训练新接口，再做受限联合微调并混合旧通道数据。
- **对齐资源必须有数据支持**：模态之间没有配对、同步、外部教师、冻结动力学或共同任务时，不能假定自动共享坐标系；没有数据支持的分量应标记为未校准，不能用“接口可运行”或 loss 下降代替语义对齐。细节见 [DEV §2.15](../../math/dev.md#sec-2.15)。
- **新模态接入隔离（候选操作假设）**：旧 query 默认不自动订阅新源；新模态接入或旧模态退役时，旧路径的输入、位置、时间和版本语义保持稳定；缺失、无效、未到时间、版本不匹配与检索为空分别表达，不把缺失当成 pad 内容；共享核心的更新方式（冻结、适配器、受限联合微调）由数据与遗忘代价决定。
- **记忆系统（在线训练指南针）假设**：观察 Z、轨迹与健康统计，维护统计、健康证据、参考锚点与必要历史；把统计与健康状态转化为训练侧方向信号（损失/正则调节、课程、门控建议、参考目标或健康约束），帮助在线训练避开塌缩、共模、漂移与样本不足区域；不直接改写 Z、不是预测—反馈闭环的一环、不向 decoder 提供内容。可选承载语义关系/版本化参考记忆：参考锚点与命名空间可版本化，新增模态不改变旧坐标；有配对/同步/任务反馈时做跨模态校准，无配对流只做模态内学习与接入；不得泄漏到 JEPA 目标或 decoder 旁路。
- **自反馈的两个层级（候选实现解释）**：预测动作重编码后重新进入 \(Z\) 展开是内部闭环；真实执行后的新观测/结果经 encoder 写入 \(Z\) 是外部硬反馈。软自洽或重编码本身不证明现实预测正确或闭环稳定。
- **条件与元数据隔离**：目标位置编号、valid/mask、长度、时间、噪声尺度、采样随机性、方向控制等作为非内容条件输入，不能成为源编码器私有特征或干净答案旁路。

<a id="memory-anticollapse-hypotheses"></a>
### 4.3 记忆统计、反塌缩与健康判定的实现细节

- **记忆内容候选**：各模态/观察点的有限阶统计（均值、协方差、高阶矩、有效计数）；健康证据（能量、方差、有效秩、共模、漂移、塌缩风险、缺失/无效状态）；参考锚点/校准/目标状态；可选训练历史/经验（需明确无偏性、陈旧性与假负例边界）。
- **统计口径（候选）**：按“模态 × 观察点”维护；统计单位可为有效 token 行、序列、事件或样本，必须与目标定义一致并明确有效样本数；支持窗口、跨 step 慢/快 EMA 与可选校准；说明可估计边界、detach 范围与恢复语义。有限样本矩不等于总体分布/时间联合律/跨模态联合语义；跨模态混合边际统计不能替代逐模态健康，也不能恢复跨模态对应。
- **伪健康与旁路**：只更新历史统计而不产生有效梯度、或只有辅助头健康而序列内 Z 塌缩都不允许；有效样本不足、秩亏或统计不可估计时应显式旁路或标 INVALID，不能把人为常数当信号。
- **反塌缩机制分层候选**：token/序列几何与谱约束；方差/escape 推离；边际高阶矩；均匀性/排斥；冻结锚与 Gram 约束；score/DSM；算子正则；记忆系统统计；可选样本级对比/记忆分支（队列是历史 replay，有陈旧与假负例边界）。各自边界见下：小样本秩亏不能当训练失败；逃逸项是放大器不构成塌缩排除证明；高阶矩只覆盖边际；零向量/非有限值/样本不足须标 INVALID；锚不证明语义正确；score/DSM 不排除常数解；算子正则不能压掉需保留信息。
- **健康判定协议**：必须区分 PASS、FAIL、INVALID、SKIP；必需证据缺失/样本不足/零迹/零向量/非有限值/未知状态不能算 PASS；非必需未启用可 SKIP 但显式要求不可跳过；各模态分别判定，不用跨模态平均掩盖单侧失败；单 batch/短窗口结论范围受限，不能把 token 数当独立样本数；损失为零、余弦高或二阶矩健康不能单独证明对齐/信息完整/泛化；反塌缩必须与重建/JEPA/检索/生成等能力同报；评测口径必须一致。

<a id="architecture-mechanism-hypotheses"></a>
### 4.4 目标信息流与模块机制的实现假设

- **长度脱锚实现**：前端把各模态长度、位置与有效位写入共同 \(Z\)；源 token 携带 valid；目标 query 可使用与源不同的长度与位置编号；源 pad 不进入 attention key/value、损失分母、统计或可选 readout；当前实现主要覆盖每行一条序列、定长张量 + 逐样本有效位 + 文本长度变化，packing / 段身份 / 段间隔离 / SSM 段首重置 / 逐段统计仍是待实现项。
- **厚接口与共享核心分配**：模态前端负责信号特有 tokenization、局部结构与位置处理并投影到共同 \(Z\)；共享核心在 \(d\) 维 \(Z\) 上处理通用关系计算；解码器不能读取前端 hidden 或其他非 Z 输出；前端宽度与 Z 维度、核心深度可配置解耦，参数/显存/迁移代价决定厚度分配；独立主干只作为结构问题对照，不预设为默认。
- **去池化**：样本级池化不作为对齐/JEPA/PSCO/Flow/解码的前置压缩；Z 在任务与轨迹中保持 token 级与有效位；若未来证据表明全局 readout 必要，再以显式可关闭分支加入并复核统计口径与小 batch 可估计性。
- **JEPA / 预测与目标**：JEPA 从上下文预测目标模态潜在表示，目标侧 stop-gradient；共享预测器让图文路径梯度共享，但不自动证明正迁移、梯度一致或收敛更快；条件预测不得让干净目标 token 经干净 Z、上下文编码或 skip 泄漏答案；自重建、跨模态条件预测与任务目标分开核算。
- **PSCO 算子（候选实现）**：从每个目标 token 自身状态与有效位推断条件，产生受谱夹层约束的逐维收缩系数、偏移与可选门控；瞬态段少量串行更新并可加非线性残差；渐近段在固定系数下多步仿射递推并关联扫描；谱夹层只保证固定系数线性骨架稳定，不自动推出状态依赖/非线性/反馈耦合系统的全局收敛；中间状态、滚动重规划、DEQ 反向与完整自反馈闭环为后续设计。
- **解码器 / Flow / score（候选实现）**：重建与生成统一为“Z 轨迹 + 同一目标解码器”；解码器只读共同 Z 及同维派生状态；Flow 时间与 DSM 噪声尺度使用独立条件编码；条件 Flow/score 通过共同 Z 源 token K/V 与目标 query cross-attention 注入条件；条件均值回归、数值积分和子空间投影不保证采样端点落在真实可解码流形，端点可解码性与生成质量需单独验证；图像输出空间 patch flow 等是实验分支，不是默认架构承诺。
- **语义读出接口（候选实现）**：语义读出接口只读、可关闭；语义可来自固定结构、外部教师或后处理标定；读出接口的对齐不代表 encoder 自身学会对齐；标定、版本与失效状态由接口合同管理，不得绕过 Z-only 解码边界。
- **记忆系统与统计面**：不是主数据流一级、不压缩/丢弃 token、不直接向 decoder 提供内容；观察编码器输出、关系核心、算子状态与轨迹等观察点；维护可合并统计、健康证据、参考与必要历史，为在线训练提供方向/课程/门控指导。

<a id="training-recovery-scale-hypotheses"></a>
### 4.5 训练组织、恢复与规模实现细节

- **小 batch 与梯度累积**：在线路径默认 B=1；显存/延迟/独立性允许时可使用 B>1；有效 batch 为 B·g·world_size，但连续轨迹/相邻帧会降低有效独立样本量；改变 B/g/world_size 需重新核对学习率、损失尺度、窗口统计与梯度噪声；不能把增大 batch 当修复伪统计量、异常梯度、错误 mask 或课程错误的唯一手段；g=1 可作实验但不宣称所有跨样本统计可估计或训练稳定。
- **调度与课程**：学习率、损失权重、课程、PAC、S1/S2/S3/S4/Flow 等是优化/调度假设，不是收敛定理；S2 曾为兼容标签；动态门控可保证状态机安全但不证明识别真实平稳；旧课程阶段顺序不是收敛必要条件。
- **保存恢复与持续学习**：保存/恢复模型、EMA/目标、冻结锚、优化器、归一化与记忆系统状态（统计、健康证据、参考与必要历史）、课程进度与随机状态；数据流式游标不能由 RNG 精确恢复；旧 checkpoint 只保留代码显式支持的迁移，不承诺旧优化器/RNG/课程/输出逐位复现；跨 step 陈旧记忆与历史统计需处理分布漂移。
- **规模与 GPU 实现**：CPU 冒烟档（小参数、分钟级、纯 CPU 可运行）；GPU 真实数据档（0.3B–7B，成熟 attention/SDPA/bf16/AMP/梯度检查点/`torch.compile`/可选融合扫描内核）；大规模验证档（同时扩大数据与模型，测 throughput/显存/数据瓶颈/收益拐点）；性能优化与对齐/反塌缩变量分开测量。
- **验证原则**：所有能力以 held-out 数据、独立数据流与真实任务指标验收，不能以训练集拟合/单窗口/单一指标代替；验证模型内部健康（有效位、token 几何、能量、梯度、保存恢复）、跨模态可消费性与下游任务；至少覆盖单样本严格/累积更新与保存恢复，云端大 batch 只作冷启动/诊断；数学/Lean/实验门禁与未过门禁保持实验状态，具体细节见实验目录与数学文档。

<a id="multimodal-extension-hypotheses"></a>
### 4.6 多模态扩展、自适应接入与槽位候选细节

- **目标能力候选**：任意模态通过自己的编码器和 Z 投影接入；支持变长 encoder 接入；新模态通过额外 encoder 和 decoder 接入，只需少量训练加 Z 对齐即可融入；每模态有私有部分与共享部分，对应厚接口 + 共享主干；不要求 O(K²) 两两模态结构。
- **接入与路由候选**：query 长度与 source 长度独立，支持每样本不同有效长度与缺失；新增模态不自动改变旧 query 的输入、位置、时间与版本语义；多源读取可按模态内归一化 + 模态级门控避免新源 token 数量稀释旧权重；新增/移除/热备等生命周期先做元数据规划与校验，不默认接入前向。
- **缺失与无配对语义**：缺失、无效、时间未到、版本拒绝、检索为空等状态分别表达；无配对数据流不宣称跨模态对齐，有配对/同步/动作结果/任务数据时才能建立对应；无法校准的分量标记未校准。
- **自适应槽位候选**：若引入自适应槽位/事件读出，完整 token Z 仍服务 JEPA、局部解码与覆盖回退；槽位只作事件读出、检索、记忆接口，不成为唯一信息瓶颈；候选 query 生成槽位、离散保留/top-k/阈值和 slot_valid 分离；需定义覆盖回退、容量上限、B=1 可估计性、训练/推理一致与保存恢复；重构覆盖、任务充分性、语义对齐分别验收。
- **门禁候选**：固定表示信息门、固定小集拟合与未见流泛化、token/序列反塌缩与稳定性、小 batch（B=1/g=1 与 g=4）保存恢复、非图文模态接口验证 G1–G5；未通过前不进入默认模型/训练。详细推导与候选 A/B/C（联合事件部分视图、条件分布/Flow、局部软对应）见 [DEV §2.15](../../math/dev.md#sec-2.15) 与 `adaptive_mutlimodal` 历史版本（已并入后在本文留档）。

<a id="adaptive-multimodal-draft-migrated"></a>
### 4.7 自适应多模态设计草案（自 Architecture.md / adaptive_mutlimodal.md 迁出留档）

> 本节保留此前并入 Architecture.md 的自适应多模态草案细节；它们不是现行架构或实施授权，保持 HOLD，需要在实验中验证后方可恢复实现。完整数学推导见 [DEV §2.15](../../math/dev.md#sec-2.15)。

- **HOLD 原因（2026-12-11）**：同模态身份可读、跨模态配对身份弱；学习目标可拟合但不转化为共享 Z 的可检索身份；教师 token 与最终 pooler 不同层几何；池化可能先丢身份；反塌缩不能只看投影头/pooled 方差；几何健康不等于配对身份；小数据预算下短程阴性不能无限外推。
- **当前“变长”边界（草案创建时）**：
  - 文本有效长度：`ids != pad_id` 生成 `[B,L]` valid；内容位置、self-attention key mask、SSM pad 隔离和损失分母已处理；
  - 图像 token 数：预处理通常统一 resize 到 `image_size`，非每样本任意分辨率；JEPA mask token 仍为 valid；
  - 图文长度解耦：文本长度与图像 patch 数可不同，reader 的 query/source 长度也可不同；
  - 每样本不同图像网格：SigLIP2 `spatial_shapes` 由同一 `gh,gw` 扩展到 batch，尚无通用协议；
  - ragged/packing：尚未完整支持；`position_ids` 不是 `segment_id`，缺少段间 attention 隔离、SSM 段首重置、逐段位置与逐段统计；
  - 样本级池化：`SampleAttentionPool` 主要服务样本级读出/对比，完整 token Z 仍服务 JEPA、reader、decoder；
  - 空 source：`CrossModalReader` 临时允许安全 key 以避免 softmax NaN，随后把整个 reader 输出置零；不是只清零消息并保留 query 残差。
  - 表述边界：“支持变长”仅指定长张量 + 逐样本有效位 + 文本长度变化，不表示已支持任意分辨率、任意 packing 或全模态流式事件。
- **目标形态**：厚模态接口 + 连续 Z + 共享关系/动力学核心 + 模态专用输出；任何模态可通过自己的编码器和 Z 投影接入；query/source 长度独立；缺失/无效/未来/错版记忆显式隔离；不引入 O(K²) 两两 reader；对齐、反塌缩和局部对应可由配对、同步、结果或任务数据训练。架构不自动保证 Z 保留任务信息、无配对可辨识实例对应、attention 选择正确对象、跨模态坐标一致、新增源不干扰旧模态、槽位/重构/高 PR 等价语义对齐、任意模态正迁移。
- **路由候选**：
  - **R0 旧 query 默认不订阅新源**：为每个 query 配置 source 白名单 \(\mathcal A_q\)，\(\widetilde v_{q,j}=v_j\,\mathbf 1[m_j\in\mathcal A_q]\,\operatorname{admit}(p_q,k_j)\)。新增模态时不自动加入旧 query；旧 token 顺序/位置/时间/版本保持；若要旧函数严格不变，还须冻结旧 reader、共享 core、Norm、预测器和 EMA/优化器更新，不能只冻结 encoder。
  - **R1 多源 query 使用模态内归一化与模态级门控**：每模态先独立聚合 \(r_{q,m}=\sum_{j\in\mathcal S_{q,m}}\alpha_{q,m,j}W_{V,m}z_j^m,\ \sum_j\alpha=1\)，再组合 \(r_q=\sum_m\gamma_{q,m}W_{O,m}r_{q,m},\ \gamma\ge0,\sum_m\gamma=1\)，避免新增模态 token 数直接稀释旧模态 softmax。
  - **R2 旧 query 可选独立零门控 Adapter**：\(F_q=F_q^{(0)}+g_\beta A_\phi,\ g_\beta=\gamma_{\max}\tanh\beta,\ \beta=0\) 初始化；仅当 \(A_\phi\ne0\) 且上游损失梯度非零时门控才有学习信号。
  - **R3 缺失模态协议**：分别记录不存在、全 padding、时间未到、版本拒绝和检索为空；新 query 可采用 query-only 或旧模态回退并保留 query 残差；旧 query 保持原空源语义；DDP 冻结必须在梯度归约前。
- **自适应槽位候选**：
  - 完整 token 与槽位双轨保留：`Z tokens [B,Lmax,d]+token_valid`、`candidates [B,Mmax,d]`、`slots [B,Mmax,d]+slot_valid`；每样本有效槽位数 K_b 可不同但不立即引入动态 shape；完整 token Z 继续服务 JEPA、局部解码与覆盖回退；槽位只作事件读出、检索和记忆接口，不成为唯一信息瓶颈。
  - 可学习 query 生成候选：\(\alpha_{r,j}=v_j\exp s_{r,j}/\sum_\ell v_\ell\exp s_{r,\ell}\)，\(c_r=W_O\sum_j\alpha_{r,j}W_Vz_j\)；只有样本级配对时不预设每个槽位对应某个词或区域。
  - 离散保留与训练—推理一致：候选计算与 top-k/阈值选择分离；用注意力质量/使用度/重复度/覆盖残差决定保留；`slot_valid` 排除未保留槽位；训练后期模拟推理 K_b 或 slot dropout；top-k/排序不可微，不能声称离散选择通过梯度学习；B=1 时不用 batch 内槽位方差，可用逐样本覆盖/注意力熵/重构误差/跨 step EMA 并恢复。
  - 覆盖回退与任务充分性：若槽位承担通用 Z 记忆，可从保留槽位重建 token 并相对逐样本 masked-mean 基线计算误差；达 K_max 不达标标 `capacity_cap`，回退完整 token reader 或增大容量；区分重构覆盖、任务充分性（预测 Y 的 held-out 风险）、语义对齐（跨模态可迁移/检索/预测关系）。
- **一般性方案必须先回答的问题**：信息位于哪里；以什么统计单位对齐；B=1 下如何有定义；如何同时防止序列内塌缩；如何避免共模捷径；如何区分记忆与泛化；如何区分几何修复与对齐修复；需要多少配对预算。
- **候选筛选标准**：不依赖图文专属教师；只要求统一接口；P/U 轨边界清楚；小 batch 友善；反塌缩作用于共享内容表示而非仅辅助头；GPU 友善；失败可诊断；成本按实际 token 数报告。
- **不应直接重复的方向**：扫描 Gram/CPD/TMRD/对比/锚点/谱/能量项权重；继续延长已否定的 100 步同族配方或扩大 B；把 pooled 对比头的 VICReg/方差改善当 Z 反塌缩；用随机/固定 JL、白化、低秩头或纯 PR 提升替代身份对齐；重复无配对 k-means 关系签名、CCA/Procrustes 已否定投影；只清 Adam 动量/调 lr/换优化器/改损失符号；无 segment mask 和段首状态重置直接启用 packing；把教师 pooler 确定性接入或只读读出接口说成 encoder 已学会跨模态对齐。
- **恢复修改的门禁（G1–G5）**：G1 数学与 Lean（输入/目标/统计单位/有效样本数/信息前提，非空/空集/mask/梯度零点/反塌缩零集/跨 step 估计/冻结范围核心命题）；G2 固定表示信息门（冻结 checkpoint 从 token/pooled/中间层 Z 读取目标属性或配对身份，比较完整 Z/槽位/均值/已有投影）；G3 固定集优化与未见流泛化（own/all-cell CE、margin、rank、top1、多正例，两窗口/bootstrap/CI，预登记配对预算）；G4 反塌缩与稳定性（token/序列能量、std、PR/rank、dead、target/pred RMS、梯度；排除常数/低秩/单模态主导/序列内共享常数解；B=1/g=1 与 g=4 前向反向裁剪保存恢复；反塌缩项不能被压制数量级）；G5 全模态迁移（至少一个非图文模态，优先动作—结果/时间同步传感器事件；不用图文教师 pooler；新模态只加 encoder/adapter/decoder；旧 query 路由隔离/旧参数冻结；报告 B=1/g=4 显存/步时/缺失/恢复/下游；U 轨不用跨模态 top1 当对齐证据）。
- **当前裁决与候选（2026-12-11/16）**：尚未找到在本仓库通过固定集、held-out、token 反塌缩和 B=1/g=4 验证的一般性方案，保持 HOLD；候选 A（联合事件部分视图预测 + 内容级非塌缩，target 走 stop-gradient/EMA，modality dropout，私有重建路径，innovation 保持项，先固定 checkpoint 做证伪实验）；候选 B（条件分布/Flow 预测 \(p_\psi(Z_1\mid Z_0=t,Z_{\rm src})\) 替代单点配对回归；仓库 `conditional_flow_loss` 与 `VelocityField.cond_reader` 当前按冻结目标潜变量训练、`flow_in_pretrain=False`，接回 encoder 需重定 detach/EMA/目标/权重/resume；先做只读前置门）；候选 C（事件级 + 局部 token 软对应，当前 phrase-box/oracle 与区域 ridge 证据不稳，仅备选）。停止与升级规则：只降 own CE/cos、只提 head 方差或只拟合训练窗口不升级；依赖大 batch 负样本/图文专属教师/固定 token 下标/全量重排不能称通用能力；达预算仍不优于均值/置换基线即停，不扫权重/温度/队列长度/槽位阈值；通过 G1–G5 后才修改 §4.6 的路由/槽位实现并同步文档。

- **冻结文本塔长文本分段编码（2026-12-26，DEV §4.1.20，opt-in 已实现未训练）**：`text_tower_segment=True`（仅 `siglip2_text`）在 `text_len > max_position_embeddings=64` 时按 W 分段，段内局部位置、空段跳过；投影后仅对 p≥W 且 valid 的位置叠加固定正弦全局位置控制信号（0.1 尺度，无新参数），前 64 位塔特征与单段路径逐位一致；`0.3b_stream_text128/256/512` preset 开启分段与条件保持 query。数学与 Lean T1–T7 已过（局部位置界、位置重建、分解唯一、单段同构、段数上界、位置门、掩码恒等），CPU 单测与 fake tower 前缀/梯度测试已过。**未验证假设**：分段塔 + 可训练前端/核心足以支撑长文本条件段（prompt/format/schema/响应）的格式跟随与内容 CE；跨段 tower 上下文不等价于原生长上下文塔；需先做长文本条件反事实诊断，再预注册 GPU screen；默认 `0.3b_stream`（64、分段关）不变。**E018 只读基线（2026-12-26）**：s6500 + 分段塔 + text_len=128/256 在 4 对合成图 × 3 格式上 36 条记录 0 failure；64 位 tool_use 条件+控制+图像 117>64 显式报错、json 尾 token 被裁；128 与 256 读数逐位一致；初始 own CE 10.595 / swap 10.557、ce_advantage −0.038、条件识别率 0.333（随机）、top1/首 token 命中 0，符合未训练格式条件的预期（`experiments/2026-12-26_e018-longtext-format-condition-diag/`）。**E019 100 步 GPU screen（2026-12-26/27，screen_fail_stop_record）**：从 s6500 权重初始化（optimizer/step 归零）在 text_len=128 上做 A/B 配对 100 步；A=E008 原协议@128，B=64 图×8-cell 平衡（plain/json/tool_use × prompt/k∈{1,2,5}）+ 条件保持 + all/partial/single query。G0 通过；B 的格式 own CE 8.343→6.799、ce_advantage +0.192→+0.589（tool_use +1.019）、tool_use 首 token 命中 1/16，但条件识别率仍 .333（随机）、plain 内容 CE 5.489 vs A 5.266 退化，且 detail497 source 守卫 5/8 失败（single_yes own top1 .034 vs .072、donor lp .922 vs 1.175）。裁决按预注册停止，不扩步/不扫参/不改默认；边界：100 步单 seed、8-cell 均匀混合的该配方失败，不证明格式训练方向无效（`experiments/2026-12-26_e019-balanced-format-longtext-s100/`）。**E021 单变量 100 步 GPU screen（2026-12-27，data_balance_fail_stop_record）**：从 s6500 初始化，A0=E008 协议@128、B1=1024 唯一图+6-cell caption 平衡（全 all-mask，保持 0）、B2=B1+条件保持、B3=B2+20% 格式预算；G0 全过，G1 因 B1 的 single_yes top1 .026 vs A0 .072、query_only lp 6.68 vs 7.23 失败；B2 条件保持恢复 single_yes top1 .095；B3 条件识别率 .750、ce_advantage +1.591、tool_use own CE 5.595、首 token 命中 .297，但 plain 内容 CE 5.542 vs B2 5.439（+0.103 微超 0.10）且 single_noprompt 守卫两项回退；谱 3.67–3.83（≈53% A0）未再塌到 E019 的 2.06，grad_norm 3.27–3.47（E019 B 12.5）；按预注册停止，不扩步/不扫参/不改默认（`experiments/2026-12-27_e021-single-variable-data128-s100/`）。**E024 prompt-heavy 修正 100 步 GPU screen（2026-12-27，caption_protocol_fail_stop_record）**：从 s6500 初始化，A0=E008 协议@128、C1=75% prompt caption+条件保持1、C2=C1+12.5%格式、C3=C1+20%格式；G0 全过，C1 9/10 通过且 single_yes top1 .109（A0 .072）、仅 single_noprompt donor lp 1.220 vs A0 1.341（差 .020）失败；C2 条件识别率 .338 且 source 守卫 4 项失败；C3 条件识别率 .807、json/tool_use 首 token 命中 .656/.625、ce_advantage +2.270，但 plain CE +0.119 与 single_yes top1 .028/query_only lp 及 concat own lp 失败；按预注册停止，不扩步/不扫参/不改默认（`experiments/2026-12-27_e024-prompt-heavy-format128-s100/`）。
- **编码器条件段与 Z token 槽协议（2026-12-26，DEV §4.1.19，opt-in 已实现未训练）**：条件段（语义 prompt / format instruction / tool schema / tool result）以 token 级槽位进入共同 Z、由 decoder 读取但不进响应 CE 与跨模态内容对齐；固定模板 control 槽不进语义/条件槽位；条件优先截断；`cross_text_mask_preserve_condition=True` 时跨模态 all-mask/partial query 保留 condition 原 token；配对格式数据（plain/json/tool_use）用于条件反事实。数学与 Lean T1–T7 已过（模板不变性、条件子序列保持、零权重 CE 不变、截断前缀、掩码互斥、只读 Z 必要条件、条件交换 witness），CPU 单测已过（含 B=1 前向反向）。**未验证假设**：decoder 能学会按条件槽切换输出格式并泛化到未见格式；需先做只读条件反事实评测（`dev/probe.py format_condition`）与预注册 GPU screen（条件交换 CE 差、结构 token 命中、内容 CE 不退化、donor/source usage 不重演 E010 可见上下文捷径），通过后再考虑与 SPT gate/steps 联合训练（system0 直答 vs system2 多步）；默认开关不变。

<a id="pre-pilot-screen"></a>
### 4.8 新机制进 GPU pilot 前的 pre-pilot 筛选门（`pre_pilot_screen` 字段规范）

- **定位与阶段顺序**：新机制/新目标在数学推导 + Lean 通过、opt-in 实现 + CPU 不变量测试之后、GPU 1-step smoke / 100 步 pilot 之前，必须先冻结并执行一次 pre-pilot 筛选门。它只做“本地/只读诊断对照冻结阈值”，不占远程 GPU；PASS 是必要非充分条件，不得写成端到端收益，也不替代 Lean、CPU 单测、GPU smoke 或 G0–G3 门。
- **preregistration.json 字段**：GPU 启动前在实验 `preregistration.json` 写入与 `design_lock` 同层的 `pre_pilot_screen`：
```json
"pre_pilot_screen": {
  "path": "experiments/<date>_<slug>/pre_pilot_screen.json",
  "sha256": "<冻结 spec 文件的 sha256>",
  "rule": "screen must PASS before GPU smoke/pilot; fail => screen_fail_stop_no_pilot; incomplete => no GPU"
}
```
`dev/probe.py screen --prereg` 会校验声明的 `sha256` 与 spec 文件一致；缺失、不匹配或未冻结均 fail-closed 判 `incomplete`，不得进 GPU。
- **spec schema（`jepa-pre-pilot-screen/v1`）**：必填 `experiment`、`stage`、`status`（必须 `frozen_before_gpu_run`）、`rollout_policy`（必须声明 `pilot_role`、`mde_basis`、`gray_zone_rule`、`next_step_if_pass`：预先写清 100 步单 seed 只作筛选、MDE/噪声依据、灰区按 FAIL 不原地续跑/加 seed、通过后另立独立 200 步预注册）与 `checks`（非空，至少一个 `required=true`）。每条 check 含 `id`、`category`（`gradient_dilution` / `non_degeneracy` / `static_bound` / `power_gate`，分别对应锚点梯度稀释、处理真实施加与非退化、冻结特征静态可达性/残差边界、门与功效匹配）、`source`（对应 `--metrics NAME=PATH` 的 NAME；缺省且仅一份 metrics 时用该份）、`path`（点号路径，经 dict 键/list 下标）、`op`（`>=`、`>`、`<=`、`<`、`==`、`!=`、`in_range`、`abs_le`、`abs_ge`、`finite`）、`threshold`，可选 `description`、`required`（默认 true）；可选 `decision_rule` 覆盖默认 `pass/fail/incomplete` 的 `pilot_decision` 文案。
- **工具入口**：`.venv/bin/python dev/probe.py screen --prereg <preregistration.json> --metrics diag=<diagnostics.json> [--metrics ...] --output <raw/screen_report.json> [--strict-exit]`（或 `--spec <pre_pilot_screen.json>`；`--self-test` 做合成 PASS/FAIL/INCOMPLETE 自检）。`--strict-exit` 时 PASS/FAIL/INCOMPLETE 返回 0/1/2，默认 advisory 返回 0。报告 schema `pre-pilot-screen-report/v1` 记录 spec/metrics 的 sha256、逐 check 状态与 `pilot_decision`；必需诊断缺失或无有效数值（NaN/非数值）判 `incomplete`/`fail`，绝不判 PASS。
- **记录约定**：screen 报告存实验 `raw/`，结论只写 `screen_pass_proceed_to_smoke_then_pilot` / `screen_fail_stop_no_pilot` / `screen_incomplete_stop_no_pilot`；`screen_fail_stop_no_pilot` 按预注册停止，不占 GPU、不调参重试同一定义。

<a id="p013-v2-protocol"></a>
### 4.9 文本/图像生成端点评测协议 P013 v2 与统一主门（冻结）

- **定位**：`text_comp` / 生成端点 screen 的统一只读协议；实现冻结于 `experiments/2026-12-28_e036-.../scripts/gen_endpoints_v2.py`（SHA `b0aece4f...`），机器可读 spec 见 `experiments/2026-12-28_e040-.../assets/protocol_p013_v2.json`（SHA 记入该实验 prereg/报告）。主口径与 baseline 必须同时报告，不得只用一种。
- **数据与文本端点**：`gen_detail957.jsonl`（SHA `10eb38bc...`，957 条全量）；chat caption 模板；content 位 = `alignment_mask & valid`；seed42、bootstrap2000。content 位前 `floor(n_c/2)` 可见（prefix），后缀 mask；`own` / `donor`(cyclic) / `no_prefix`；`prior_all` 为全 content mask、全 content 位 CE（与 own suffix 非同位置，仅作先验参考）。
- **两套 mask 与指标**：`semantic_mask=content`（content_mask，主口径，与训练 text_comp 一致）与 `semantic_mask=None`（baseline，与 P013 v1 历史可比）；`prefix_usage_gain = CE_no_prefix − CE_own`；`prefix_specificity = CE_donor − CE_own`。图像端点 `mse_self` / `mse_prior` / `mse_mean_image`；训练分布对照 concat 5 captions 128 条（content_mask，描述性）。
- **统一主门（text_comp screen）**：G1 own CE 配对 A0−B mean>0 且 95% CI 下界>0、`top1_B ≥ top1_A0`；G2 `gap_B − gap_A0` mean>0 且 95% CI 下界>0；checkpoint grid 所有点 `own_delta>0` 且 `gap_delta>0`；guards：I2T CM-P/CM-NP `P1_dspec_ce_B ≥ A0−0.15`、support `≥ A0−0.05`；T2I P011 own_mse `≤ A0+0.005`、donor−own `≥ A0−0.0015`；图像 `mse_self_B ≤ A0+0.003`；文本 `ce_prior_all_B ≤ A0+0.5`。`donor−own` 与 `prior_all` 仅作描述性报告，不单独作门；100 步单 seed 只作大效应 screen，默认化需多 seed/stream 复现。
