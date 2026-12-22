# 全量数学章节索引

> 返回 [math.md](../math.md)。**按功能 / 机制检索请先进入 [功能分类索引](function-index/README.md)**，本页只负责按原 § 编号定位全量章节。状态“现行 / DEV / 归档”按章节正文归类；“混合”表示父节下同时有不同状态的子节。点击编号进入对应分册。`math-Lnnn` 是拆分前 `math.md` 第 nnn 行的兼容锚点，旧的 `math.md#Lnnn` 链接可定位到对应路由行。

| 章节 | 主题 | 状态 |
|---|---|---|
| <a id="math-L7"></a><a id="sec-0"></a>[§0](active.md#sec-0) | 符号表与源码映射 | 现行 |
| <a id="math-L45"></a><a id="sec-1.0"></a>[§1.0](active.md#sec-1.0) | Lean 形式化对照（成熟结论，后续思考可略过） | 现行 |
| <a id="math-L201"></a><a id="sec-1"></a>[§1](dev.md#sec-1) | 架构总览：端到端四阶段流水线 | 混合 |
| <a id="math-L353"></a><a id="sec-2"></a>[§2](dev.md#sec-2) | 阶段一 · 编码：输入 → 表征空间 Z | 混合 |
| <a id="math-L355"></a><a id="sec-2.1"></a>[§2.1](dev.md#sec-2.1) | 世界状态与统一潜空间假设 | DEV |
| <a id="math-L402"></a><a id="sec-2.1.1"></a>[§2.1.1](dev.md#sec-2.1.1) | 潜空间的非欧性质与路径存在性 | DEV |
| <a id="math-L430"></a><a id="sec-2.2"></a>[§2.2](dev.md#sec-2.2) | JEPA 表征学习（图像/文本双通道，共享 $Z$） | 混合 |
| <a id="math-L432"></a><a id="sec-2.2.1"></a>[§2.2.1](active.md#sec-2.2.1) | 双编码器与上下文构造 | 现行 |
| <a id="math-L476"></a><a id="sec-2.2.2"></a>[§2.2.2](active.md#sec-2.2.2) | 预测目标与余弦损失 | 现行 |
| <a id="math-L492"></a><a id="sec-2.2.3"></a>[§2.2.3](active.md#sec-2.2.3) | EMA 目标更新 | 现行 |
| <a id="math-L500"></a><a id="sec-2.2.4"></a>[§2.2.4](active.md#sec-2.2.4) | 防塌缩的两道附加约束（源码中的关键设计） | 现行 |
| <a id="math-L540"></a><a id="sec-2.2.5"></a>[§2.2.5](dev.md#sec-2.2.5) | 编码器主干的候选选型（测试不理想时的备选路径） | DEV |
| <a id="math-L555"></a><a id="sec-2.2.6"></a>[§2.2.6](dev.md#sec-2.2.6) | 潜预测损失的备选度量（含 GPU 友好性） | DEV |
| <a id="math-L587"></a><a id="sec-2.2.7"></a>[§2.2.7](active.md#sec-2.2.7) | 前端翻译层设计与潜空间维度 $d$ 的跨规模选型 | 现行 |
| <a id="math-L667"></a><a id="sec-2.2.8"></a>[§2.2.8](active.md#sec-2.2.8) | 防塌缩机制整合（三层总表 + 缺口与改进方向） | 混合 |
| <a id="math-L815"></a><a id="sec-2.2.8.3"></a>[§2.2.8.3](active.md#sec-2.2.8.3) | 反塌缩逃逸损失：onset-gated hinge（G'(0)≠0 + 健康点零贡献） | 现行 |
| <a id="math-L850"></a><a id="sec-2.2.8.1"></a>[§2.2.8.1](active.md#sec-2.2.8.1) | 编码器初始化退化的数学诊断 | 混合 |
| <a id="math-L909"></a><a id="sec-2.2.8.1.1"></a>[§2.2.8.1.1](dev.md#sec-2.2.8.1.1) | B″-2 落地：fix9 单因子证据 + 去 CLS + readout 范数有界化 | DEV |
| <a id="math-L953"></a><a id="sec-2.2.8.1.2"></a>[§2.2.8.1.2](dev.md#sec-2.2.8.1.2) | 从 mean-pool 到注意力池化：读出方差保持 | DEV |
| <a id="math-L986"></a><a id="sec-2.2.8.1.3"></a>[§2.2.8.1.3](dev.md#sec-2.2.8.1.3) | attn_pool 失效的对偶条件：共模低秩读出 | DEV |
| <a id="math-L1015"></a><a id="sec-2.2.8.1.4"></a>[§2.2.8.1.4](dev.md#sec-2.2.8.1.4) | 修复可行性：逃逸损失前移 + token 有效秩正则 | DEV |
| <a id="math-L1066"></a><a id="sec-2.2.8.2"></a>[§2.2.8.2](active.md#sec-2.2.8.2) | `align_gauss` 钉死在 0.9x 的代数根因：梯度量级失衡与低位均衡锁死 | 现行 |
| <a id="math-L1105"></a><a id="sec-2.2.9"></a>[§2.2.9](active.md#sec-2.2.9) | 文献对比：JEPA 家族防塌缩机制与可吸收改进（2026-11 调研） | 现行 |
| <a id="math-L1202"></a><a id="sec-2.2.10"></a>[§2.2.10](active.md#sec-2.2.10) | 一般化：谱势反塌缩族（Spectral Potential Family）—— 把现行反塌缩机制统一为特例 | 现行 |
| <a id="math-L1206"></a><a id="sec-2.2.10.1"></a>[§2.2.10.1](active.md#sec-2.2.10.1) | 统一视角：塌缩 = 经验协方差谱退化 | 现行 |
| <a id="math-L1219"></a><a id="sec-2.2.10.2"></a>[§2.2.10.2](active.md#sec-2.2.10.2) | 一般机制：谱势 $\rho$ | 现行 |
| <a id="math-L1239"></a><a id="sec-2.2.10.3"></a>[§2.2.10.3](active.md#sec-2.2.10.3) | 现行机制是特例 | 现行 |
| <a id="math-L1257"></a><a id="sec-2.2.10.4"></a>[§2.2.10.4](active.md#sec-2.2.10.4) | GPU 友善性 | 现行 |
| <a id="math-L1273"></a><a id="sec-2.2.10.5"></a>[§2.2.10.5](active.md#sec-2.2.10.5) | 与 §2.2.9 改进方向的关系 | 现行 |
| <a id="math-L1282"></a><a id="sec-2.2.10.6"></a>[§2.2.10.6](active.md#sec-2.2.10.6) | 下放到 backbone token Z：小 batch / M̄ 兼容性与逃逸加速（2026-12-03） | 现行 |
| <a id="math-L1306"></a><a id="sec-2.2.10.7"></a>[§2.2.10.7](active.md#sec-2.2.10.7) | 精简：谱势族统一反塌缩能力——等价项删除与架构简化（已实施，2026-12-03） | 现行 |
| <a id="math-L1413"></a><a id="sec-2.2.11"></a>[§2.2.11](dev.md#sec-2.2.11) | 反塌缩机制的分类、可替代性边界与更一般机制：广义谱势族（GSP） | DEV |
| <a id="math-L1419"></a><a id="sec-2.2.11.1"></a>[§2.2.11.1](dev.md#sec-2.2.11.1) | 分类：沿四条正交轴 | DEV |
| <a id="math-L1446"></a><a id="sec-2.2.11.2"></a>[§2.2.11.2](dev.md#sec-2.2.11.2) | 谱势族 $L_\rho=\sum_i\rho(\lambda_i(C))$ 的可替代性边界 | DEV |
| <a id="math-L1472"></a><a id="sec-2.2.11.3"></a>[§2.2.11.3](dev.md#sec-2.2.11.3) | 更一般的机制：广义谱势族（Generalized Spectral Potential, GSP） | DEV |
| <a id="math-L1506"></a><a id="sec-2.2.11.4"></a>[§2.2.11.4](dev.md#sec-2.2.11.4) | GSP 的边界（诚实声明） | DEV |
| <a id="math-L1514"></a><a id="sec-2.2.11.5"></a>[§2.2.11.5](dev.md#sec-2.2.11.5) | GPU 友善性 | DEV |
| <a id="sec-2.2.11.6"></a>[§2.2.11.6](dev.md#sec-2.2.11.6) | 迹归一化谱势：移除整体能量尺度，只约束相对集中 | 混合 |
| <a id="sec-2.2.11.7"></a>[§2.2.11.7](dev.md#sec-2.2.11.7) | 活跃维相关谱：逐维去尺度后的非对角约束 | DEV |
| <a id="sec-2.2.11.8"></a>[§2.2.11.8](dev.md#sec-2.2.11.8) | 单边低谱势：只抬升低特征值，不惩罚高能方向 | DEV |
| <a id="sec-2.2.11.9"></a>[§2.2.11.9](dev.md#sec-2.2.11.9) | 分组残差谱形：within-W / 位置 q 的 PR 铰链与能量覆盖门 | DEV |
| <a id="math-L1518"></a><a id="sec-2.2.12"></a>[§2.2.12](dev.md#sec-2.2.12) | 从二阶谱到全分布：核技巧、核均值嵌入与 MMD | DEV |
| <a id="math-L1524"></a><a id="sec-2.2.12.1"></a>[§2.2.12.1](dev.md#sec-2.2.12.1) | 为什么协方差只到二阶：它是线性特征图的 Gram | DEV |
| <a id="math-L1538"></a><a id="sec-2.2.12.2"></a>[§2.2.12.2](dev.md#sec-2.2.12.2) | 推广到全分布：核技巧与核均值嵌入 | DEV |
| <a id="math-L1556"></a><a id="sec-2.2.12.3"></a>[§2.2.12.3](dev.md#sec-2.2.12.3) | 可计算证人：MMD² | DEV |
| <a id="math-L1568"></a><a id="sec-2.2.12.4"></a>[§2.2.12.4](dev.md#sec-2.2.12.4) | Lean 形式化的核心：二阶不可区分 ⟹ 核可区分（witness） | DEV |
| <a id="math-L1587"></a><a id="sec-2.2.12.5"></a>[§2.2.12.5](dev.md#sec-2.2.12.5) | 诚实边界与与 GSP 的关系 | DEV |
| <a id="math-L1604"></a><a id="sec-2.2.13"></a>[§2.2.13](dev.md#sec-2.2.13) | 从二阶谱到全分布谱：核 Gram 谱势族（Kernel Spectral Potential Family） | DEV |
| <a id="math-L1622"></a><a id="sec-2.2.13.1"></a>[§2.2.13.1](dev.md#sec-2.2.13.1) | 恢复定理（机器验证）：线性核的非零谱与二阶协方差一致 | DEV |
| <a id="math-L1639"></a><a id="sec-2.2.13.2"></a>[§2.2.13.2](dev.md#sec-2.2.13.2) | 核迹区分 witness；“谱势严格更强”仍未证明 | DEV |
| <a id="math-L1676"></a><a id="sec-2.2.13.3"></a>[§2.2.13.3](dev.md#sec-2.2.13.3) | GPU 友善性 | DEV |
| <a id="math-L1684"></a><a id="sec-2.2.13.4"></a>[§2.2.13.4](dev.md#sec-2.2.13.4) | 诚实边界与与 GSP / MMD 的关系 | DEV |
| <a id="math-L1696"></a><a id="sec-2.2.13.5"></a>[§2.2.13.5](dev.md#sec-2.2.13.5) | 核统计与 $\bar M$ 累积记忆的兼容性（S1 可用性推导） | DEV |
| <a id="math-L1722"></a><a id="sec-2.2.13.6"></a>[§2.2.13.6](dev.md#sec-2.2.13.6) | 拉回度量加权的 score 锚（轴 3 推广） | DEV |
| <a id="math-L1726"></a><a id="sec-2.2.13.6.1"></a>[§2.2.13.6.1](dev.md#sec-2.2.13.6.1) | 动机：当前欧氏 score 锚浪费了不可解码方向上的容量 | DEV |
| <a id="math-L1738"></a><a id="sec-2.2.13.6.2"></a>[§2.2.13.6.2](dev.md#sec-2.2.13.6.2) | 定义：拉回度量加权残差 | DEV |
| <a id="math-L1757"></a><a id="sec-2.2.13.6.3"></a>[§2.2.13.6.3](dev.md#sec-2.2.13.6.3) | 语义：只在可解码方向推熵（与 §4.1.7 软投影的关系） | DEV |
| <a id="math-L1775"></a><a id="sec-2.2.13.6.4"></a>[§2.2.13.6.4](dev.md#sec-2.2.13.6.4) | 梯度与不动点保持（$\mathbf{G}$ 必须 stop-grad） | DEV |
| <a id="math-L1794"></a><a id="sec-2.2.13.6.5"></a>[§2.2.13.6.5](dev.md#sec-2.2.13.6.5) | 塌缩排除（带条件：特性而非 bug） | DEV |
| <a id="math-L1809"></a><a id="sec-2.2.13.6.6"></a>[§2.2.13.6.6](dev.md#sec-2.2.13.6.6) | 契约核对（AGENTS.md 门禁逐项） | DEV |
| <a id="math-L1819"></a><a id="sec-2.2.13.6.7"></a>[§2.2.13.6.7](dev.md#sec-2.2.13.6.7) | Lean 门禁（待证，落地前必须全部通过） | DEV |
| <a id="math-L1834"></a><a id="sec-2.2.13.6.8"></a>[§2.2.13.6.8](dev.md#sec-2.2.13.6.8) | 诚实边界 | DEV |
| <a id="math-L1841"></a><a id="sec-2.2.13.7"></a>[§2.2.13.7](dev.md#sec-2.2.13.7) | score_anchor 推广轴总览与待办（backlog 记录，未推导） | DEV |
| <a id="math-L1860"></a><a id="sec-2.2.13.8"></a>[§2.2.13.8](dev.md#sec-2.2.13.8) | 核机制下放到 backbone token $Z$：绕过 $\bar M$ 的 S1 可用性 | DEV |
| <a id="math-L1864"></a><a id="sec-2.2.13.8.1"></a>[§2.2.13.8.1](dev.md#sec-2.2.13.8.1) | 问题重述 | DEV |
| <a id="math-L1870"></a><a id="sec-2.2.13.8.2"></a>[§2.2.13.8.2](dev.md#sec-2.2.13.8.2) | 关键事实：两个空间的样本数 $n$ 不在一个量级 | DEV |
| <a id="math-L1886"></a><a id="sec-2.2.13.8.3"></a>[§2.2.13.8.3](dev.md#sec-2.2.13.8.3) | 绕过路线：不经过 $\bar M$，直接对当前 batch token 算核 Gram | DEV |
| <a id="math-L1899"></a><a id="sec-2.2.13.8.4"></a>[§2.2.13.8.4](dev.md#sec-2.2.13.8.4) | 两种损失形式 | DEV |
| <a id="math-L1919"></a><a id="sec-2.2.13.8.5"></a>[§2.2.13.8.5](dev.md#sec-2.2.13.8.5) | 小 batch / $B=1$ 行为（S1 可用性的核心） | DEV |
| <a id="math-L1932"></a><a id="sec-2.2.13.8.6"></a>[§2.2.13.8.6](dev.md#sec-2.2.13.8.6) | 契约核对（AGENTS.md 门禁逐项） | DEV |
| <a id="math-L1945"></a><a id="sec-2.2.13.8.7"></a>[§2.2.13.8.7](dev.md#sec-2.2.13.8.7) | Lean 门禁（待证，落地前必须全部通过，缺一不可） | DEV |
| <a id="math-L1960"></a><a id="sec-2.2.13.8.8"></a>[§2.2.13.8.8](dev.md#sec-2.2.13.8.8) | 诚实边界 | DEV |
| <a id="math-L1967"></a><a id="sec-2.2.13.8.9"></a>[§2.2.13.8.9](dev.md#sec-2.2.13.8.9) | 与现有机制的关系（避免重复计数） | DEV |
| <a id="math-L1973"></a><a id="sec-2.2.14"></a>[§2.2.14](dev.md#sec-2.2.14) | 小 batch 与增量学习：累积记忆 $\bar M$ 架构审计与方向 | 混合 |
| <a id="math-L1977"></a><a id="sec-2.2.14.0"></a>[§2.2.14.0](active.md#sec-2.2.14.0) | 问题陈述：为什么小 batch 是增量学习的硬约束 | 现行 |
| <a id="math-L1985"></a><a id="sec-2.2.14.1"></a>[§2.2.14.1](active.md#sec-2.2.14.1) | 审计：当前架构中对 batch 大小敏感的结构 | 现行 |
| <a id="math-L2010"></a><a id="sec-2.2.14.2"></a>[§2.2.14.2](active.md#sec-2.2.14.2) | 补充：小 batch 无法独立估计的量清单（模型更新所需的"方向"） | 现行 |
| <a id="math-L2026"></a><a id="sec-2.2.14.3"></a>[§2.2.14.3](active.md#sec-2.2.14.3) | 累积记忆 $\bar M$：设计方向 | 现行 |
| <a id="math-L2119"></a><a id="sec-2.2.14.4"></a>[§2.2.14.4](active.md#sec-2.2.14.4) | 训练-推理分岔：$\bar M$ 只在训练路径激活 | 现行 |
| <a id="math-L2128"></a><a id="sec-2.2.14.5"></a>[§2.2.14.5](dev.md#sec-2.2.14.5) | 模态自适应：per-modality $\bar M_m$ + 门控 | DEV |
| <a id="math-L2138"></a><a id="sec-2.2.14.6"></a>[§2.2.14.6](active.md#sec-2.2.14.6) | Lean 形式化门禁（落地前必须通过，缺一不可） | 现行 |
| <a id="math-L2152"></a><a id="sec-2.2.14.7"></a>[§2.2.14.7](active.md#sec-2.2.14.7) | GPU 友善与三档同构 | 现行 |
| <a id="math-L2159"></a><a id="sec-2.2.14.8"></a>[§2.2.14.8](active.md#sec-2.2.14.8) | 替代训练记忆压缩方向的推理验证（A / C / D） | 现行 |
| <a id="math-L2301"></a><a id="sec-2.2.14.9"></a>[§2.2.14.9](dev.md#sec-2.2.14.9) | 方向引导：$\bar M$ 统计失配与当前梯度可达性边界 | 混合 |
| <a id="math-L2331"></a><a id="sec-2.2.14.10"></a>[§2.2.14.10](dev.md#sec-2.2.14.10) | 记忆容量、遗忘与洪水界（不被海量数据淹没） | DEV |
| <a id="math-L2359"></a><a id="sec-2.2.14.11"></a>[§2.2.14.11](dev.md#sec-2.2.14.11) | 模态自适应门控的记忆反馈闭环（$\bar M\to$ 健康诊断 $\to\lambda_m$） | DEV |
| <a id="math-L2388"></a><a id="sec-2.2.14.12"></a>[§2.2.14.12](dev.md#sec-2.2.14.12) | 落地接入清单（按重构优先级，回答「哪些结构需要重构」） | DEV |
| <a id="math-L2413"></a><a id="sec-2.2.14.13"></a>[§2.2.14.13](dev.md#sec-2.2.14.13) | 新增命题的 Lean 门禁（方向引导 / 容量遗忘 / 自适应门控） | DEV |
| <a id="math-L2426"></a><a id="sec-2.2.14.14"></a>[§2.2.14.14](dev.md#sec-2.2.14.14) | 校准集刷新（Calib-R）：当前块重编码与有限 witness | DEV |
| <a id="math-L2446"></a><a id="sec-2.2.14.15"></a>[§2.2.14.15](archive.md#sec-2.2.14.15) | 双份 M̄ 可行性审计：私有矩 + 跨模态共享矩 | 归档 |
| <a id="math-L2450"></a><a id="sec-2.2.14.15.1"></a>[§2.2.14.15.1](archive.md#sec-2.2.14.15.1) | 形式化设定 | 归档 |
| <a id="math-L2464"></a><a id="sec-2.2.14.15.2"></a>[§2.2.14.15.2](archive.md#sec-2.2.14.15.2) | 命题 S1：私有健康时共享必然健康 ⇒ 共享无增量检测信息 | 归档 |
| <a id="math-L2473"></a><a id="sec-2.2.14.15.3"></a>[§2.2.14.15.3](archive.md#sec-2.2.14.15.3) | 命题 S2：共享能掩盖塌缩 ⇒ 不可作健康判据 / 损失驱动器（核心否定） | 归档 |
| <a id="math-L2482"></a><a id="sec-2.2.14.15.4"></a>[§2.2.14.15.4](archive.md#sec-2.2.14.15.4) | 对四条好处的逐条裁决 | 归档 |
| <a id="math-L2491"></a><a id="sec-2.2.14.15.5"></a>[§2.2.14.15.5](archive.md#sec-2.2.14.15.5) | 与命题 M5 的交互 + 可行性结论 | 归档 |
| <a id="math-L2502"></a><a id="sec-2.2.14.15.6"></a>[§2.2.14.15.6](archive.md#sec-2.2.14.15.6) | Lean 门禁 | 归档 |
| <a id="math-L2511"></a><a id="sec-2.2.14.16"></a>[§2.2.14.16](active.md#sec-2.2.14.16) | 小 batch 鲁棒重构：psi_var 接 M̄ / DINO centering EMA / readout_unif 缓冲 / 默认配置 | 现行 |
| <a id="math-L2515"></a><a id="sec-2.2.14.16.1"></a>[§2.2.14.16.1](active.md#sec-2.2.14.16.1) | 改动 (A)：psi_var 接入 M̄（新增私有 space "psi"） | 现行 |
| <a id="math-L2528"></a><a id="sec-2.2.14.16.2"></a>[§2.2.14.16.2](active.md#sec-2.2.14.16.2) | 改动 (B)：DINO centering 改为「窗口池化均值 → 跨 step EMA」 | 现行 |
| <a id="math-L2544"></a><a id="sec-2.2.14.16.3"></a>[§2.2.14.16.3](active.md#sec-2.2.14.16.3) | 改动 (C)：readout_unif 接入跨 microbatch 缓冲 | 现行 |
| <a id="math-L2555"></a><a id="sec-2.2.14.16.4"></a>[§2.2.14.16.4](active.md#sec-2.2.14.16.4) | 改动 (D)：默认配置切换（激活已验证机制，不新增命题） | 现行 |
| <a id="math-L2561"></a><a id="sec-2.2.14.16.5"></a>[§2.2.14.16.5](active.md#sec-2.2.14.16.5) | Lean 门禁表 | 现行 |
| <a id="sec-2.2.14.17"></a>[§2.2.14.17](dev.md#sec-2.2.14.17) | 多空间 M̄ 的统一：执行接口、精确分解与不可等价替代 | DEV |
| <a id="sec-2.2.14.18"></a>[§2.2.14.18](dev.md#sec-2.2.14.18) | 位置条件 token M̄ 与层级下放：可合并性、秩边界和成本 | 混合 |
| <a id="sec-2.2.14.19"></a>[§2.2.14.19](dev.md#sec-2.2.14.19) | 序列内 Gram 与跨模态互协方差：分组充分统计、合并规则与不可恢复性 | 混合 |
| <a id="sec-2.2.14.20"></a>[§2.2.14.20](dev.md#sec-2.2.14.20) | 持续训练的“指南针”：多目标更新响应记忆，而非旧梯度银行 | DEV |
| <a id="sec-2.2.14.21"></a>[§2.2.14.21](active.md#sec-2.2.14.21) | 有限样本可达子空间、证据有效性与 token 分解（2026-12-04，部分实施） | 混合 |
| <a id="sec-2.2.14.22"></a>[§2.2.14.22](dev.md#sec-2.2.14.22) | Encoder Z 的 pad 不变性：反例、条件性证明与文本编码路径实施 | 混合 |
| <a id="sec-2.2.14.23"></a>[§2.2.14.23](dev.md#sec-2.2.14.23) | OT 时间 t 与 DSM 噪声 σ：对偶边界、条件解耦与最小实现 | 混合 |
| <a id="sec-2.2.14.24"></a>[§2.2.14.24](dev.md#sec-2.2.14.24) | 严格 B=1 的输入特定通道：目标回归、参数雅可比与 score 对称噪声边界 | 混合 |
| <a id="sec-2.2.14.24-n"></a>[§2.2.14.24-N](archive.md#sec-2.2.14.24-n) | -N 否定：noisy score 的对称噪声平均不能保证原点确定逃逸 | 归档 |
| <a id="sec-2.2.14.25"></a>[§2.2.14.25](dev.md#sec-2.2.14.25) | 分组离差与更新响应如何进入小 batch 训练：合并、估计、梯度与目标相容性 | DEV |
| <a id="sec-2.2.14.28"></a>[§2.2.14.28](dev.md#sec-2.2.14.28) | C192：逐块前缀谱到最终 window 的一阶差分回放 | DEV |
| <a id="sec-2.2.14.29"></a>[§2.2.14.29](dev.md#sec-2.2.14.29) | C194：PEIRA 风格跨视图 ridge-SNR 的有限窗口、DDP 与 ridge 边界 | DEV |
| <a id="sec-2.2.14.30"></a>[§2.2.14.30](dev.md#sec-2.2.14.30) | C195：文本 head 宽度接口的几何候选 | DEV |
| <a id="sec-2.2.14.31"></a>[§2.2.14.31](dev.md#sec-2.2.14.31) | C195b：JL + 低秩残差的可训练文本 head | DEV |
| <a id="sec-2.2.14.32"></a>[§2.2.14.32](dev.md#sec-2.2.14.32) | C195c：SSM 扫描分支残差缩放 | DEV |
| <a id="sec-2.2.14.33"></a>[§2.2.14.33](dev.md#sec-2.2.14.33) | C196：polar 文本 head 的冻结与逐步回拉 | DEV |
| <a id="sec-2.2.14.27"></a>[§2.2.14.27](dev.md#sec-2.2.14.27) | 联合模态向量与跨模态二阶矩：配对单位、Chan/EMA 与实现边界 | DEV |
| <a id="sec-2.2.14.26"></a>[§2.2.14.26](dev.md#sec-2.2.14.26) | 秩亏目标、序列等权摘要与新记忆命题包 | DEV |
| <a id="sec-2.2.17-c49"></a>[§2.2.17 C49](active.md#sec-2.2.17-c49) | cross-prediction 的 target query→source reader 路由更正：图像走… | 现行 |
| <a id="sec-2.2.17"></a>[§2.2.17](active.md#sec-2.2.17) | W3/W3b/W4 的共同 Z 接口：结构命题及其解释边界（主要路径已实施） | 混合 |
| <a id="sec-2.2.18"></a>[§2.2.18](active.md#sec-2.2.18) | 样本级对比头与 B=1 队列反塌缩 | 现行 |
| <a id="sec-2.2.19"></a>[§2.2.19](active.md#sec-2.2.19) | 教师锚定的跨模态 Gram 对齐 | 现行 |
| <a id="sec-2.2.20"></a>[§2.2.20](active.md#sec-2.2.20) | 逐样本跨模态教师蒸馏 | 现行 |
| <a id="sec-2.2.21"></a>[§2.2.21](active.md#sec-2.2.21) | 冻结教师记忆检索蒸馏 | 现行 |
| <a id="sec-2.2.22"></a>[§2.2.22](active.md#sec-2.2.22) | EMA target-key 队列对比 | 现行 |
| <a id="sec-2.2.23"></a>[§2.2.23](active.md#sec-2.2.23) | 线性等距前端投影 | 现行 |
| <a id="sec-2.2.24"></a>[§2.2.24](active.md#sec-2.2.24) | JEPA 目标的 LN 后 L1/L2 | 现行 |
| <a id="sec-2.2.25"></a>[§2.2.25](archive.md#sec-2.2.25) | 线性源 reader：均值瓶颈诊断 | 归档 |
| <a id="sec-2.2.26"></a>[§2.2.26](active.md#sec-2.2.26) | target-key 队列上的共模中心化 + VICReg 反塌缩 | 现行 |
| <a id="sec-2.2.27"></a>[§2.2.27](active.md#sec-2.2.27) | 线性对比头 | 现行 |
| <a id="sec-2.2.28"></a>[§2.2.28](active.md#sec-2.2.28) | 样本级 attention-pooled 读出 | 现行 |
| <a id="sec-2.2.29"></a>[§2.2.29](archive.md#sec-2.2.29) | token 级教师锚定 | 归档 |
| <a id="sec-2.2.30"></a>[§2.2.30](active.md#sec-2.2.30) | 教师 pooler 全局 token | 现行 |
| <a id="sec-2.2.31"></a>[§2.2.31](active.md#sec-2.2.31) | 目标编码器 EMA 的 cosine 调度 | 现行 |
| <a id="sec-2.2.32"></a>[§2.2.32](archive.md#sec-2.2.32) | 跨模态全局预测 | 归档 |
| <a id="sec-2.2.33"></a>[§2.2.33](archive.md#sec-2.2.33) | token 居中方差下限 | 归档 |
| <a id="sec-2.2.34"></a>[§2.2.34](archive.md#sec-2.2.34) | predictor 输出队列的 VICReg 反塌缩 | 归档 |
| <a id="sec-2.2.35"></a>[§2.2.35](active.md#sec-2.2.35) | P0 最小 JEPA 阶梯（诊断用阶段门） | 现行 |
| <a id="sec-2.2.36"></a>[§2.2.36](archive.md#sec-2.2.36) | 教师键控的样本级对比 | 归档 |
| <a id="sec-2.2.37"></a>[§2.2.37](active.md#sec-2.2.37) | 条件样本记忆：fresh / hard / stats 三层 | 现行 |
| <a id="sec-2.2.38"></a>[§2.2.38](active.md#sec-2.2.38) | 冻结教师线性 key 映射 | 现行 |
| <a id="sec-2.2.39"></a>[§2.2.39](active.md#sec-2.2.39) | 冻结 token 上的可训练读出 | 现行 |
| <a id="sec-2.2.40"></a>[§2.2.40](active.md#sec-2.2.40) | 样本条件 latent cross-attention 读出 | 现行 |
| <a id="sec-2.2.41"></a>[§2.2.41](active.md#sec-2.2.41) | 共享 caption 内容 token 袋辅助预测 | 现行 |
| <a id="sec-2.2.42"></a>[§2.2.42](archive.md#sec-2.2.42) | C212 教师可辨识性分层不能解释当前 source-CE 近零（2026-12-12，否定停止） | 归档 |
| <a id="sec-2.2.43"></a>[§2.2.43](dev.md#sec-2.2.43) | 低预算概念袋校准的有限代数边界 | DEV |
| <a id="sec-2.2.44"></a>[§2.2.44](dev.md#sec-2.2.44) | 外部验证器与伪配对闭环：正例/负例/绝对锚的有限代数边界 | DEV |
| <a id="sec-2.2.45"></a>[§2.2.45](archive.md#sec-2.2.45) | 累积特征 Bank 替代 InfoNCE 负样本：读出恒等式、矩截断与可证伪边界 | 归档 |
| <a id="sec-2.2.46"></a>[§2.2.46](dev.md#sec-2.2.46) | 非对称教师键控对比：半权重方向选择、零集松弛与信息不对称边界 | DEV |
| <a id="sec-2.2.47"></a>[§2.2.47](archive.md#sec-2.2.47) | 教师相似度硬负例：子集下界、同规模最硬性与假负例门控 | 归档 |
| <a id="sec-2.2.48"></a>[§2.2.48](archive.md#sec-2.2.48) | 配对教师键余弦对齐：直接余弦迁移界、中心化键与 no-mask 文本 key 协议 | 归档 |
| <a id="sec-2.2.49"></a>[§2.2.49](dev.md#sec-2.2.49) | 冻结教师键读出的边界：核不变性、读出一致≠raw Z 一致 | DEV |
| <a id="sec-2.2.50"></a>[§2.2.50](archive.md#sec-2.2.50) | 跨模态 pooled 残差：共模去偏、常数非零损失与 FIFO 边界 | 归档 |
| <a id="sec-2.2.51"></a>[§2.2.51](archive.md#sec-2.2.51) | 教师键 margin 与学习读出精度：原生 g 蒸馏的精度必要条件 | 归档 |
| <a id="sec-2.2.52"></a>[§2.2.52](archive.md#sec-2.2.52) | 共享槽读出：低秩共享码、常数槽损失与容量边界 | 归档 |
| <a id="sec-2.2.53"></a>[§2.2.53](dev.md#sec-2.2.53) | source/pred 教师可读性审计：same-target 与 opposite-target 不可混称 | DEV |
| <a id="sec-2.2.54"></a>[§2.2.54](dev.md#sec-2.2.54) | 区域–短语同图 margin：新对应信息、零集与常数解边界 | DEV |
| <a id="sec-2.2.55"></a>[§2.2.55](dev.md#sec-2.2.55) | ASV-D：共享状态、私有残差、任务内建反塌缩与在线记忆边界 | DEV |
| <a id="sec-2.2.56"></a>[§2.2.56](archive.md#sec-2.2.56) | 去共模 region margin：加性不变性、K=2 顺序码捷径与残差无信号边界 | 归档 |
| <a id="sec-2.2.57"></a>[§2.2.57](dev.md#sec-2.2.57) | 多 caption 文本→图像集成：弱改善、CI 跨零、均值训练不迁移 | DEV |
| <a id="sec-2.2.58"></a>[§2.2.58](dev.md#sec-2.2.58) | 训练可拟合性、概念可解码性与多正例语义检索的分离 | DEV |
| <a id="sec-2.2.59"></a>[§2.2.59](dev.md#sec-2.2.59) | 直接学生配对 ridge：层间保持、no-mask 放大与完整矩阵必要性 | DEV |
| <a id="sec-2.2.60"></a>[§2.2.60](dev.md#sec-2.2.60) | 文本条件生成的边际源先验、decoder-only SFT 与 final token 原型 | DEV |
| <a id="sec-2.2.61"></a>[§2.2.61](dev.md#sec-2.2.61) | core-skip 原始几何与文本 head-only SFT 的迁移边界 | DEV |
| <a id="sec-2.2.62"></a>[§2.2.62](dev.md#sec-2.2.62) | valid 小记忆 early-embed 桥预算 | DEV |
| <a id="sec-2.2.63"></a>[§2.2.63](dev.md#sec-2.2.63) | no-mask 跨模态 ridge 的 pad 位置依赖 | DEV |
| <a id="sec-2.2.64"></a>[§2.2.64](dev.md#sec-2.2.64) | 配对 ridge 的 SVD 截断：语义低秩与实例高秩不可混用 | DEV |
| <a id="sec-2.2.64b"></a>[§2.2.64b](dev.md#sec-2.2.64b) | b valid 配对 ridge 的长度层内零模型与大记忆预算 | DEV |
| <a id="sec-2.2.65"></a>[§2.2.65](dev.md#sec-2.2.65) | shared-core 前 head/final pooled 配对 InfoNCE | DEV |
| <a id="sec-2.2.65b"></a>[§2.2.65b](dev.md#sec-2.2.65b) | b 实例高秩方向的梯度与全局裁剪尺度 | DEV |
| <a id="sec-2.2.65c"></a>[§2.2.65c](dev.md#sec-2.2.65c) | c cap0 拟合的跨 caption 文本→图像 ridge 迁移 | DEV |
| <a id="sec-2.2.65d"></a>[§2.2.65d](dev.md#sec-2.2.65d) | d p0h 共同方向梯度与有效 head 核空间的区分 | DEV |
| <a id="sec-2.2.65e"></a>[§2.2.65e](dev.md#sec-2.2.65e) | e 文本 token 身份的层间可读性与跨模态缺口 | DEV |
| <a id="sec-2.2.65f"></a>[§2.2.65f](dev.md#sec-2.2.65f) | f 16 候选 source CE 排名与 best-of-many 选择偏差 | DEV |
| <a id="sec-2.2.65g"></a>[§2.2.65g](dev.md#sec-2.2.65g) | g reader 输出 donor-delta 放大与同范数随机方向对照 | DEV |
| <a id="sec-2.2.65h"></a>[§2.2.65h](dev.md#sec-2.2.65h) | h 文本 token 身份的有限非线性 MLP 读出 | DEV |
| <a id="sec-2.2.65i"></a>[§2.2.65i](dev.md#sec-2.2.65i) | i token 增益的 surface/频率/位置分层与精确重放 | DEV |
| <a id="sec-2.2.65j"></a>[§2.2.65j](dev.md#sec-2.2.65j) | j 同预算 replay 优先级的阴性边界 | DEV |
| <a id="sec-2.2.65k"></a>[§2.2.65k](dev.md#sec-2.2.65k) | k 固定 query 的文本上下文特异性与三层读出分解 | DEV |
| <a id="sec-2.2.65l"></a>[§2.2.65l](dev.md#sec-2.2.65l) | l clean-text token 可读性与 masked-query reader/decoder 使用的逐 token 连接 | DEV |
| <a id="sec-2.2.65m"></a>[§2.2.65m](dev.md#sec-2.2.65m) | m masked query / raw attention / 最终 reader 输出的目标身份读出 | DEV |
| <a id="sec-2.2.65n"></a>[§2.2.65n](dev.md#sec-2.2.65n) | n C305 clean-text source oracle 的远程证据缺失 | DEV |
| <a id="sec-2.2.65o"></a>[§2.2.65o](dev.md#sec-2.2.65o) | o reader 源替换差分的序列共同能量与位置内分量 | DEV |
| <a id="sec-2.2.66"></a>[§2.2.66](dev.md#sec-2.2.66) | 预测残差的噪声底、上下文可约性与记忆门控 | DEV |
| <a id="sec-2.2.67"></a>[§2.2.67](dev.md#sec-2.2.67) | SSM 分支 C/D/RMS 读出与零初始化门控 | DEV |
| <a id="sec-2.2.68"></a>[§2.2.68](dev.md#sec-2.2.68) | 合成因子能力 sanity check：线性可读、source 条件使用与 raw 共同几何的区分 | DEV |
| <a id="sec-2.2.70"></a>[§2.2.70](dev.md#sec-2.2.70) | 完整 text-decoder 参数冻结与上游输入梯度保留 | DEV |
| <a id="sec-2.2.71"></a>[§2.2.71](archive.md#sec-2.2.71) | 合成单因子 donor margin：C295 after-source 缓存失效，C298 live-source 复核 | 归档 |
| <a id="sec-2.2.72"></a>[§2.2.72](dev.md#sec-2.2.72) | K=3 共观测预测对的分层归一化 | DEV |
| <a id="sec-2.2.74"></a>[§2.2.74](dev.md#sec-2.2.74) | pooled Z 固定白化/去共模不恢复直接检索 | DEV |
| <a id="sec-2.2.76"></a>[§2.2.76](dev.md#sec-2.2.76) | C302：同一 predictor 节点上的 I→T 条件生成 | DEV |
| <a id="sec-2.2.75"></a>[§2.2.75](dev.md#sec-2.2.75) | 统一重建–生成课程（URGC）：任务可见度阶梯、源依赖门与代数边界 | DEV |
| <a id="sec-2.2.77"></a>[§2.2.77](dev.md#sec-2.2.77) | 文本 head excitation-only SADL | DEV |
| <a id="sec-2.2.78"></a>[§2.2.78](dev.md#sec-2.2.78) | 文本 head 行空间可学习的参数化 | DEV |
| <a id="sec-2.2.79"></a>[§2.2.79](dev.md#sec-2.2.79) | 判别性 cloze：让常数解在任务上失败的上界与梯度 | DEV |
| <a id="sec-2.2.80"></a>[§2.2.80](dev.md#sec-2.2.80) | 文本锚定的在线概念分类器：投影对齐、核盲区与塌缩点梯度 | DEV |
| <a id="sec-2.2.81"></a>[§2.2.81](dev.md#sec-2.2.81) | 类先验漂移与类平衡重加权：常量后验的聚合梯度、固定点与损失下界 | DEV |
| <a id="sec-2.2.82"></a>[§2.2.82](dev.md#sec-2.2.82) | 参考类均值 logit 锚定：把共模漂移锚到 p0h 参考 | DEV |
| <a id="sec-2.2.83"></a>[§2.2.83](dev.md#sec-2.2.83) | Caption 多词监督：软目标、梯度均值与目标熵 | DEV |
| <a id="sec-2.2.84"></a>[§2.2.84](dev.md#sec-2.2.84) | Instance 残差审计与 residual queue InfoNCE：残差不是被共模掩盖的 instance 通道 | DEV |
| <a id="sec-2.2.85"></a>[§2.2.85](dev.md#sec-2.2.85) | 残差 VICReg：去负例的类内方差保底与协方差去相关 | DEV |
| <a id="sec-2.2.86"></a>[§2.2.86](archive.md#sec-2.2.86) | 源交换重建 margin：让 decoder 必须使用源模态 | 归档 |
| <a id="sec-2.2.87"></a>[§2.2.87](dev.md#sec-2.2.87) | token-level cloze 读出：投影对齐、token softmax 与置换不变 | DEV |
| <a id="sec-2.2.99"></a>[§2.2.99](dev.md#sec-2.2.99) | 共享 logits 的词袋下限：位置无关读出为什么不能做逐位置身份 | DEV |
| <a id="sec-2.2.100"></a>[§2.2.100](dev.md#sec-2.2.100) | 读出分层与锚 CE 的表征代价：零样本 < 拟合 token < 拟合 pooled，训练只买先验 | DEV |
| <a id="sec-2.2.101"></a>[§2.2.101](dev.md#sec-2.2.101) | 配对记忆读出头：岭回归、容量下界与陈旧化 | DEV |
| <a id="sec-2.2.102"></a>[§2.2.102](dev.md#sec-2.2.102) | token 读出的池化项 / 逐 token 项精确分解：共模不变性与两类盲区 | DEV |
| <a id="sec-2.2.103"></a>[§2.2.103](dev.md#sec-2.2.103) | 读出接口的中心化与无标签正交桥：语义缺口是坐标问题，不是信息问题 | DEV |
| <a id="sec-2.2.95"></a>[§2.2.95](dev.md#sec-2.2.95) | 源词读出加性 logits 路径：容量见证、有界性与"生成压力→对齐"的边界 | DEV |
| <a id="sec-2.2.97"></a>[§2.2.97](dev.md#sec-2.2.97) | token 方差下界：软反塌缩与"允许漂移"的边界 | DEV |
| <a id="sec-2.2.98"></a>[§2.2.98](dev.md#sec-2.2.98) | 跨图 token FIFO 上的方差下界 + 非对角相关惩罚：秩证书、单图不可达与 C349 候选 | DEV |
| <a id="sec-2.2.112"></a>[§2.2.112](archive.md#sec-2.2.112) | 固定正交读出蒸馏：不可被读出吸收的稠密梯度、闭式最优、球内可达降幅与去中心秩 1 捷径 | 归档 |
| <a id="sec-2.2.113"></a>[§2.2.113](archive.md#sec-2.2.113) | 词宽度证书：κ 的坐标不变性、κ 上界⇔R 上界与形状约束候选 | 归档 |
| <a id="sec-2.2.114"></a>[§2.2.114](archive.md#sec-2.2.114) | 集合值文本锚 MIL：每图 token 去均值、logsumexp 界与共模塌缩排除 | 归档 |
| <a id="sec-2.2.104"></a>[§2.2.104](dev.md#sec-2.2.104) | 软 token 锚 + 图像前端投影解冻：位移界、读出传播与 C360 候选 | DEV |
| <a id="sec-2.2.105"></a>[§2.2.105](dev.md#sec-2.2.105) | 桥的矩记忆对陈旧失明：混合代价、证书解耦与"逐 ckpt 重估"协议 | DEV |
| <a id="sec-2.2.106"></a>[§2.2.106](dev.md#sec-2.2.106) | 谱带证书：位移球在增益尺度上是空证书，PR 下界应由条件数给 | DEV |
| <a id="sec-2.2.107"></a>[§2.2.107](dev.md#sec-2.2.107) | 反塌缩的绝对谱：尾部先塌（尾 0.27× vs 头 0.65×），PR/d 不是闸门 | DEV |
| <a id="sec-2.2.108"></a>[§2.2.108](dev.md#sec-2.2.108) | 语义对齐的两个独立通道：无标签 instance 容量门禁，与正交不变的二阶 RSA | DEV |
| <a id="sec-2.2.109"></a>[§2.2.109](archive.md#sec-2.2.109) | 类均值 Gram 记忆目标：EMA 偏差界、低秩捷径不可能性与候选臂 | 归档 |
| <a id="sec-2.2.115"></a>[§2.2.115](active.md#sec-2.2.115) | 谱反塌缩族的标架盲区：正交共轭不变与配对可变（诊断边界） | 现行 |
| <a id="sec-2.2.116"></a>[§2.2.116](dev.md#sec-2.2.116) | 逐 token 跨模态对应的测量口径：教师锚定软对应 + 区域弱真值校准 | DEV |
| <a id="sec-2.2.118"></a>[§2.2.118](archive.md#sec-2.2.118) | 校准复合概念锚：把配对线性接口折回冻结读出 | 归档 |
| <a id="sec-2.2.119"></a>[§2.2.119](archive.md#sec-2.2.119) | 模态帧的规范自由度：现有损失为何不能把两模态拉进同一坐标 | 归档 |
| <a id="sec-2.2.120"></a>[§2.2.120](archive.md#sec-2.2.120) | memory-bank 距离矩阵匹配：二阶关系目标的可证边界 | 归档 |
| <a id="sec-2.2.121"></a>[§2.2.121](dev.md#sec-2.2.121) | reader 带宽/接口：均匀汇聚的差模抵消、top-k 锐化与实测阴性 | DEV |
| <a id="sec-2.2.122"></a>[§2.2.122](dev.md#sec-2.2.122) | extra readout slots：reader 行数扩容的接口与 G0 边界 | DEV |
| <a id="sec-2.2.135"></a>[§2.2.135](dev.md#sec-2.2.135) | slot 专用低秩输出投影：打破共享 reader 的同映射坍缩 | DEV |
| <a id="sec-2.2.136"></a>[§2.2.136](dev.md#sec-2.2.136) | RMM/IGM 的局部数据几何：可测的模态内保真度，不是现成的跨模态配对目标 | DEV |
| <a id="sec-2.2.138"></a>[§2.2.138](dev.md#sec-2.2.138) | Δz 逆动力学接口：共同模态、常数点梯度与状态条件不可辨识性 | DEV |
| <a id="sec-2.2.137"></a>[§2.2.137](dev.md#sec-2.2.137) | 余弦目标的私有内容代价与读出的零空间：判别项必须落在评测 Z 上 | DEV |
| <a id="sec-2.2.139"></a>[§2.2.139](dev.md#sec-2.2.139) | 单差 CE 间隔的先验敏感性：为什么生成式门必须带功效对照，以及训练侧该用双差 | DEV |
| <a id="sec-2.2.140"></a>[§2.2.140](dev.md#sec-2.2.140) | 配对交叉矩 FIFO、逐 ckpt 帧校准与 Z-only 判别头 | DEV |
| <a id="sec-2.2.130"></a>[§2.2.130](dev.md#sec-2.2.130) | 重复观测下线性 CKA 的可靠性分解：单观测衰减可测，但不迁移到检索 | DEV |
| <a id="sec-2.2.131"></a>[§2.2.131](dev.md#sec-2.2.131) | 检索侧的单观测衰减：cosine 的分母膨胀、排序翻转，以及为什么 `CKA*` 不是检索上限 | DEV |
| <a id="sec-2.2.140.2"></a>[§2.2.140.2](dev.md#sec-2.2.140.2) | 同 caption 反事实验证（SCCV）：先验不可满足的源使用目标 | DEV |
| <a id="sec-multimodal-gauge"></a>[§2.2.141](archive.md#sec-multimodal-gauge) | 多模态规范：数据支持图、树/森林与学习拓扑 | 归档 |
| <a id="sec-2.2.141.1"></a>[§2.2.141.1](archive.md#sec-2.2.141.1) | 尺度不匹配强制出的帧残差下界 | 归档 |
| <a id="sec-2.2.141.2"></a>[§2.2.141.2](archive.md#sec-2.2.141.2) | 语义新模态的对应型接入证据 | 归档 |
| <a id="sec-2.2.141.3"></a>[§2.2.141.3](archive.md#sec-2.2.141.3) | 从对应到帧：语义节点的提升路径 | 归档 |
| <a id="sec-2.2.141.4"></a>[§2.2.141.4](archive.md#sec-2.2.141.4) | 生命周期组合契约：接入 → 提升 → 切换 → 退役 | 归档 |
| <a id="sec-2.2.141.5"></a>[§2.2.141.5](archive.md#sec-2.2.141.5) | 读出作用域必须可执行：`private_until_frame` 不是标签 | 归档 |
| <a id="sec-2.2.141.6"></a>[§2.2.141.6](archive.md#sec-2.2.141.6) | 提升证据：线性映射能读到对应，但不是共享帧 | 归档 |
| <a id="sec-2.2.141.7"></a>[§2.2.141.7](archive.md#sec-2.2.141.7) | 证据重签：证书必须绑定**节点版本** | 归档 |
| <a id="sec-2.2.141.8"></a>[§2.2.141.8](archive.md#sec-2.2.141.8) | 批量计划的顺序预演：单个合法 ≠ 连在一起合法 | 归档 |
| <a id="sec-2.2.141.9"></a>[§2.2.141.9](archive.md#sec-2.2.141.9) | 读出的跨 ckpt 可移植性：失配几乎全在均值 | 归档 |
| <a id="sec-text-connector-adapter"></a>[§2.2.142](archive.md#sec-2.2.142) | 冻结文本连接器的低秩旁路适配（TCA）：定义、容量与门禁 | 归档 |
| <a id="sec-2.2.143"></a>[§2.2.143](dev.md#sec-2.2.143) | 源内容增益的接口门禁：整体增益不改排序，加性内容必须先超过偏置差 | DEV |
| <a id="sec-2.2.144"></a>[§2.2.144](dev.md#sec-2.2.144) | 加性内容路径：值域上界、β 门槛与“绕过而非修复”的边界 | DEV |
| <a id="sec-2.2.145"></a>[§2.2.145](dev.md#sec-2.2.145) | 注意力集中度：池化不会放大差分，增益上界是 token 数 | DEV |
| <a id="sec-2.2.123"></a>[§2.2.123](archive.md#sec-2.2.123) | 动力学定帧：冻结共享动力学作为无配对参考 | 归档 |
| <a id="sec-2.2.123.1"></a>[§2.2.123.1](archive.md#sec-2.2.123.1) | 一致性损失：零集、rollout、塌缩排除与掩码边界 | 归档 |
| <a id="sec-2.2.251"></a>[§2.2.251](dev.md#sec-2.2.251) | B=1 反塌缩的可估计性边界与「逃逸—成形—记忆」结构/EMA 机制 | DEV |
| <a id="sec-2.2.252"></a>[§2.2.252](dev.md#sec-2.2.252) | 条件化初始调制与逐步递归：零条件恒等、gauge 等变与候选塌缩边界 | DEV |
| <a id="sec-2.2.253"></a>[§2.2.253](dev.md#sec-2.2.253) | 条件 Flow 线性插值泄漏与查表条件 heldout 不可辨识：`(z_t-z1)/t=z2-z1` 条件冗余；C763 只读诊断 | DEV |
| <a id="sec-2.2.254"></a>[§2.2.254](dev.md#sec-2.2.254) | B=1 形状势尺度解耦：参与率势 `Φ=1−PR/r`、零点集尺度自由、特征值梯度有界 vs `L_r` 零特征值奇异、Robin Hood 平坦化；Lean `ParticipationRatioShape` 已过；未实现 | DEV |
| <a id="sec-2.2.255"></a>[§2.2.255](dev.md#sec-2.2.255) | B=1 秩敏感势 `L_rank=r/effrank−1=Φ/(1−Φ)`：恒等式、尺度不变零点集、梯度放大 `(1−Φ)⁻²=(r/PR)²`、`eps` 正则边界与塌缩射线一阶盲性；Lean `RankSensitivePotential` 已过；C772 本地机制探针 G0–G4 PASS；未实现 | DEV |
| <a id="sec-2.2.256"></a>[§2.2.256](archive.md#sec-2.2.256) | 可预测子空间对齐（PSA）：把 RTA 的教师目标限制到固定教师 CCA 共享投影 `P_m=Q_mQ_mᵀ`；零点集/private 残差不变性/梯度支撑/跨模态误差界/B=1；Lean 已过；C785 端到端 G1 shared PASS、G2 `pr_img` 护栏 FAIL（`.897/.896<.90`），裁决 `psa_health_or_mechanical_fail` | 归档 |
| <a id="sec-2.2.257"></a>[§2.2.257](dev.md#sec-2.2.257) | 软秩势 `D_τ`：Jensen 间隙非负、零点含塌缩、尺度等变/`τ=S/r` 尺度不变、固定 τ 梯度 `≤1/τ`、`τ=S/r` 梯度 `≤r/S`、Robin Hood、迹锚定零点、迹阈值计数与 log-det 预算；Lean `SoftRankPotential` 已过；未实现 | DEV |
| <a id="sec-2.2.258"></a>[§2.2.258](dev.md#sec-2.2.258) | 迹锚定门控软秩势 `V=w(S/S_ref)D_shape/r+λ_tr(S/S_ref−1)²`：smoothstep 门控修复 `S→0` 奇异性（二次包络、梯度有界趋于 0）、唯一零点（等谱+参考迹）、`λ_tr>3log2` 时尺度射线唯一极小在 `S=S_ref`、塌缩非更低陷阱；Lean `TraceAnchoredGatedSoftRank` 已过；未实现 | DEV |
| <a id="sec-2.2.259"></a>[§2.2.259](dev.md#sec-2.2.259) | 加权典型坐标对齐（WC-RTA）：固定教师 CCA 方向 `U_m` 与权重 `w_j=ρ_j^p`，损失 `1/2 Σ_m mean_b ‖(z_m−g_m)U_m‖_w²`；零点逐坐标刻画、private 核不变性、零权重坐标不变性、`w≤1` 范数界、缩放二次性；Lean `WeightedCanonicalTarget` 已过；C791 教师固定基目标探针 `teacher_fixed_soft_pass`；C793 端到端 `wc_health_or_mechanical_fail`（G1 shared PASS、G2 geometry guard FAIL）；C795 几何分解 `geometry_shift_to_shared_due_to_private_trace_shrink`（private trace 收缩主导、shared PR 未塌缩）；C796 检索诊断 `predictable_private_retrieval_lost`；C797 归一化权重端到端 `wc_norm_health_or_mechanical_fail`（shared PASS、private retrieval FAIL）；C798 `private_loss_beyond_linear_cca64_with_nonlinear_predictability`；C799 `naive_nonlinear_targets_insufficient`；C800 `rest64_carries_semantic_margin_with_teacher_gap`；C801 `c797_loses_pair_semantic_margin`；未转默认 | DEV |
| <a id="sec-2.2.260"></a>[§2.2.260](dev.md#sec-2.2.260) | 可预测语义目标的可辨识性边界：点对点目标只依赖另一模态特征，同纤维（同图多 caption）目标相同、pair margin 为 0；目标必须依赖联合/分布对比信息；C802 `joint_cosine_has_P0_signal_but_layer_nonseparable`；Lean `PredictabilityTarget` 已过；未实现 | DEV |
| <a id="sec-2.2.126"></a>[§2.2.126](dev.md#sec-2.2.126) | crop 诱导的选择算子：部分等距成立，但等变性在有跨 token 交互前是空约束 | DEV |
| <a id="sec-2.2.127"></a>[§2.2.127](dev.md#sec-2.2.127) | 交叉协方差/相对标架目标：谱不变性、秩上界与小 batch 样本复杂度 | DEV |
| <a id="sec-2.2.134"></a>[§2.2.134](archive.md#sec-2.2.134) | 多正例集合 InfoNCE：共模不可降、集合梯度与假负例前提 | 归档 |
| <a id="sec-2.2.133"></a>[§2.2.133](archive.md#sec-2.2.133) | slot 专用 K/V 与 decoder 独立通路：源选择、汇聚核与梯度连通的分界 | 归档 |
| <a id="sec-2.2.132"></a>[§2.2.132](archive.md#sec-2.2.132) | 教师共享子空间的非对称蒸馏（SSD）：文本分支是共享内容的瓶颈 | 归档 |
| <a id="sec-2.2.128"></a>[§2.2.128](dev.md#sec-2.2.128) | 目标侧最小编辑反事实：换目标而非换源，以及先验/差分的可分离性 | DEV |
| <a id="sec-2.2.129"></a>[§2.2.129](dev.md#sec-2.2.129) | own−donor 对比的精确抵消：Δ 只由两个词坐标的源效应决定 | DEV |
| <a id="sec-2.2.148"></a>[§2.2.148](archive.md#sec-2.2.148) | 词身份在 reader 输出处丢失，以及内容词辅助头 | 归档 |
| <a id="sec-2.2.150"></a>[§2.2.150](archive.md#sec-2.2.150) | 联合臂：池化侧塔旁路 + 教师共享目标 | 归档 |
| <a id="sec-2.2.151"></a>[§2.2.151](dev.md#sec-2.2.151) | 线性互协方差的秩上限：`effect_rank=1` 能说明什么、不能说明什么 | DEV |
| <a id="sec-2.2.152"></a>[§2.2.152](dev.md#sec-2.2.152) | 文本塔协议不一致会定向衰减跨模态方向 | DEV |
| <a id="sec-2.2.165"></a>[§2.2.165](dev.md#sec-2.2.165) | 联合 Gram 的权重分配：配对项在均匀平均里只占 \(1/n\) | DEV |
| <a id="sec-2.2.156"></a>[§2.2.156](archive.md#sec-2.2.156) | 教师锚定流式帧：目标替换、帧分分解与在线 buffer | 归档 |
| <a id="sec-2.2.153"></a>[§2.2.153](dev.md#sec-2.2.153) | 跨模态定帧：线性可解码上限、帧不变与 raw cosine 的非不变性（诊断/标定，无模型改动） | DEV |
| <a id="sec-2.2.157"></a>[§2.2.157](dev.md#sec-2.2.157) | pooled Z 的锥几何：均值把余弦动态范围压掉 σ²/(a²+σ²) | DEV |
| <a id="sec-2.2.158"></a>[§2.2.158](dev.md#sec-2.2.158) | 身份在 head+core 里丢，不在 frontend：教师度量下的逐层归因 | DEV |
| <a id="sec-2.2.159"></a>[§2.2.159](dev.md#sec-2.2.159) | 关系度量蒸馏：用教师的**相对几何**给 Z 装度量 | DEV |
| <a id="sec-2.2.175"></a>[§2.2.175](dev.md#sec-2.2.175) | 岭白化帧的正则化与教师锚定：λ 是一阶旋钮 | DEV |
| <a id="sec-2.2.180"></a>[§2.2.180](archive.md#sec-2.2.180) | 源条件答案 CE：SNC 二候选零集不约束第三词 | 归档 |
| <a id="sec-2.2.179"></a>[§2.2.179](dev.md#sec-2.2.179) | 规范坐标蒸馏：把 16k 行标定的共享坐标蒸馏进 z | DEV |
| <a id="sec-2.2.178"></a>[§2.2.178](archive.md#sec-2.2.178) | 池化全宽 skip：把"前端已有的对齐"结构上保住 | 归档 |
| <a id="sec-2.2.177"></a>[§2.2.177](dev.md#sec-2.2.177) | O2LaF 式转移 IDM–FDM：信息暴露、条件必要性与动作语义的分离 | DEV |
| <a id="sec-2.2.176"></a>[§2.2.176](dev.md#sec-2.2.176) | 教师 token 级内容目标：字符跨度对齐、凸池化误差与反事实差分 | DEV |
| <a id="sec-2.2.174"></a>[§2.2.174](dev.md#sec-2.2.174) | 池化蒸馏：用**逐 token 稠密**目标学"定帧" | DEV |
| <a id="sec-2.2.173"></a>[§2.2.173](dev.md#sec-2.2.173) | CCA 共享帧：把“对齐”定义为**同一坐标** | DEV |
| <a id="sec-2.2.172"></a>[§2.2.172](dev.md#sec-2.2.172) | pooled 侧损失的性能点错配：抽象风险界与当前代码的 **clean/clean 前提纠错** | DEV |
| <a id="sec-2.2.171"></a>[§2.2.171](dev.md#sec-2.2.171) | 语义锚定块：把 gauge 做成结构 | DEV |
| <a id="sec-2.2.170"></a>[§2.2.170](dev.md#sec-2.2.170) | 队列 InfoNCE：逐样本对齐目标 | DEV |
| <a id="sec-2.2.169"></a>[§2.2.169](dev.md#sec-2.2.169) | 共享适配器定住 gauge：外部教师目标下"一个 W"迫使两模态同一帧 | DEV |
| <a id="sec-2.2.167"></a>[§2.2.167](dev.md#sec-2.2.167) | 联合 Gram 的权重分配：配对项在均匀平均里只占 \(1/n\) | DEV |
| <a id="sec-2.2.164"></a>[§2.2.164](dev.md#sec-2.2.164) | 逐模态 Gram 匹配定不住跨模态块：联合 Gram 的必要性与规范自由度 | DEV |
| <a id="sec-2.2.166"></a>[§2.2.166](dev.md#sec-2.2.166) | 关系队列的陈旧偏差：损失误差被行漂移线性控制 | DEV |
| <a id="sec-2.2.160"></a>[§2.2.160](dev.md#sec-2.2.160) | 线性 head 的初始化基：教师残差最优 = 秩-k 截断、能量上界与换基不变 | DEV |
| <a id="sec-2.2.161"></a>[§2.2.161](dev.md#sec-2.2.161) | 共同帧的缺口：把"定帧"变成一个可证伪的量 | DEV |
| <a id="sec-2.2.162"></a>[§2.2.162](dev.md#sec-2.2.162) | 为什么 Gram 匹配对准的是"读出天花板"：归一化 Gram 的最优解 = 教师 top-\(d\) 子空间 | DEV |
| <a id="sec-2.2.163"></a>[§2.2.163](dev.md#sec-2.2.163) | 池化侧坐标分配：加性旁路是 gauge，只有降秩投影是约束 | DEV |
| <a id="sec-2.2.154"></a>[§2.2.154](dev.md#sec-2.2.154) | 学习式 pooled 帧：最小二乘最优、严格改进与塌缩次优 | DEV |
| <a id="sec-2.2.149"></a>[§2.2.149](archive.md#sec-2.2.149) | 源必要内容对比项（SNC）：把 C529 的双差测量写成损失 | 归档 |
| <a id="sec-2.2.125"></a>[§2.2.125](archive.md#sec-2.2.125) | 源必要生成与交替定帧：实例身份的信息论判据 | 归档 |
| <a id="sec-2.2.124"></a>[§2.2.124](archive.md#sec-2.2.124) | 故障隔离与动态输入输出：隔离可证、补偿有界 | 归档 |
| <a id="sec-2.2.124.1"></a>[§2.2.124.1](archive.md#sec-fault-evidence-summary) | v1–v136 证据汇总与实现门禁 | 归档 |
| <a id="sec-2.2.124.2"></a>[§2.2.124.2](archive.md#sec-2.2.124.2) | 参考注册表、多数阈值与 fail-closed | 归档 |
| <a id="sec-2.2.124.3"></a>[§2.2.124.3](archive.md#sec-2.2.124.3) | 门控闭环：偏置稳态、每步判据与失帧塌缩 | 归档 |
| <a id="sec-2.2.124.4"></a>[§2.2.124.4](archive.md#sec-2.2.124.4) | 组级掩码决策：κ 阈值、端点支配与整组×每层不变量 | 归档 |
| <a id="sec-2.2.124.5"></a>[§2.2.124.5](archive.md#sec-2.2.124.5) | 退役/接入的重定帧：旧模态丢的是帧而不是信息 | 归档 |
| <a id="sec-2.2.124.6"></a>[§2.2.124.6](archive.md#sec-2.2.124.6) | 行级残差门控在真实特征上：检出、代价与阈值标定 | 归档 |
| <a id="sec-2.2.124.7"></a>[§2.2.124.7](archive.md#sec-2.2.124.7) | 帧故障的行级门控：检出、分诊与补救阶梯 | 归档 |
| <a id="sec-2.2.124.8"></a>[§2.2.124.8](archive.md#sec-2.2.124.8) | 帧故障的分诊：一次全局仿射校正能否解释坏行 | 归档 |
| <a id="sec-2.2.124.9"></a>[§2.2.124.9](archive.md#sec-2.2.124.9) | 分诊统计的工作特性：收缩/插值混淆、归位比与功效边界 | 归档 |
| <a id="sec-2.2.124.10"></a>[§2.2.124.10](archive.md#sec-2.2.124.10) | 有帧库时的逐行帧识别与读出路由 | 归档 |
| <a id="sec-2.2.124.11"></a>[§2.2.124.11](archive.md#sec-2.2.124.11) | 帧识别的二段验证：路由后是否归位 | 归档 |
| <a id="sec-2.2.124.12"></a>[§2.2.124.12](archive.md#sec-2.2.124.12) | 二段阈值的无标签自校准：批次内 GMM-2 近似复现真值最优点 | 归档 |
| <a id="sec-2.2.124.13"></a>[§2.2.124.13](archive.md#sec-2.2.124.13) | 三档门控：批级 flag 率识别全局帧故障，二段只用于混合批 | 归档 |
| <a id="sec-2.2.124.14"></a>[§2.2.124.14](archive.md#sec-2.2.124.14) | θ_high 的漂移标定：半程漂移处触发，盲区本身无害 | 归档 |
| <a id="sec-2.2.124.15"></a>[§2.2.124.15](archive.md#sec-2.2.124.15) | 双侧漂移的帧识别：四读出判「哪一侧陈旧」 | 归档 |
| <a id="sec-2.2.124.16"></a>[§2.2.124.16](archive.md#sec-2.2.124.16) | 真实小漂移对上的门控：不误触发、代价有限，但 $f_1$ 不只由残差决定 | 归档 |
| <a id="sec-2.2.124.17"></a>[§2.2.124.17](archive.md#sec-2.2.124.17) | 路由收益的方向对称性：i2t 与 t2i | 归档 |
| <a id="sec-2.2.124.18"></a>[§2.2.124.18](archive.md#sec-2.2.124.18) | 帧库外的帧：argmin 静默误判，拒识只到一半 | 归档 |
| <a id="sec-2.2.124.19"></a>[§2.2.124.19](archive.md#sec-2.2.124.19) | 声明帧正确但预处理协议不同：代价同级、闭集验证只识破一半 | 归档 |
| <a id="sec-2.2.124.20"></a>[§2.2.124.20](archive.md#sec-2.2.124.20) | 协议落地：声明式身份的三元组与 fail-closed 路由 | 归档 |
| <a id="sec-2.2.124.21"></a>[§2.2.124.21](archive.md#sec-2.2.124.21) | 生产侧声明：导出 meta 的 frame_id / preprocessing_id / taps（实现，v135；未改前向） | 归档 |
| <a id="sec-2.2.124.22"></a>[§2.2.124.22](archive.md#sec-2.2.124.22) | `auto` 协议不再留空：能从模型读出就记录，读不出写 `unrecorded`（实现，v136） | 归档 |
| <a id="sec-2.2.117"></a>[§2.2.117](dev.md#sec-2.2.117) | 对称双侧锚 CE：共同帧下的共同边际固定点与共享子空间的可测目标 | DEV |
| <a id="sec-2.2.110"></a>[§2.2.110](dev.md#sec-2.2.110) | 源通道是实例盲的通用通道：full≈mean、centered 只在被解蔽后有用、换图只值 0.001 nat | DEV |
| <a id="sec-2.2.111"></a>[§2.2.111](dev.md#sec-2.2.111) | 池化谱带：迹保持收缩的闭式 PR、目标反解与干预预算 | DEV |
| <a id="sec-2.2.96"></a>[§2.2.96](dev.md#sec-2.2.96) | 冻结 token 锚 + 有界残差：读出 Lipschitz、谱夹层与 PR 证书 | DEV |
| <a id="sec-2.2.93"></a>[§2.2.93](dev.md#sec-2.2.93) | 白化跨模态谱目标：证书的零集、反塌缩与 B=1 跨 step 协方差记忆 | DEV |
| <a id="sec-2.2.94"></a>[§2.2.94](dev.md#sec-2.2.94) | 读出教师蒸馏：用已工作的 token 线性读出给弱信号提供稠密监督 | DEV |
| <a id="sec-2.2.92"></a>[§2.2.92](dev.md#sec-2.2.92) | 语义对齐的度量纪律与"无标签配对映射"证书：微平均＝先验加权、恒等坐标零迁移 | DEV |
| <a id="sec-2.2.91"></a>[§2.2.91](dev.md#sec-2.2.91) | 分组投影记忆（MoP）：按候选组选择 P_g 的 token 读出 | DEV |
| <a id="sec-2.2.90"></a>[§2.2.90](archive.md#sec-2.2.90) | 源 token 直连 decoder：汇聚核、逐 token 梯度秩与 C332/C562 | 归档 |
| <a id="math-L2579"></a><a id="sec-2.2.15"></a>[§2.2.15](dev.md#sec-2.2.15) | 盲区审计：slow-feature collapse 与时间维条件信息塌缩（借鉴 H-JEPA 附录 L / Sobal 2022） | DEV |
| <a id="math-L2583"></a><a id="sec-2.2.15.1"></a>[§2.2.15.1](dev.md#sec-2.2.15.1) | 问题来源：H-JEPA 揭示的 JEPA 固有归纳偏置 | DEV |
| <a id="math-L2592"></a><a id="sec-2.2.15.2"></a>[§2.2.15.2](dev.md#sec-2.2.15.2) | 盲区精确定位：现有体系全部作用在边缘统计 | DEV |
| <a id="math-L2609"></a><a id="sec-2.2.15.3"></a>[§2.2.15.3](dev.md#sec-2.2.15.3) | 可判定代理：时间退化（time degeneracy） | DEV |
| <a id="math-L2619"></a><a id="sec-2.2.15.4"></a>[§2.2.15.4](dev.md#sec-2.2.15.4) | 定理 SFC-1：边缘正则无法区分时间退化 | DEV |
| <a id="math-L2640"></a><a id="sec-2.2.15.5"></a>[§2.2.15.5](dev.md#sec-2.2.15.5) | 定理 SFC-2：time repulsion 是正交于边缘的有效 barrier | DEV |
| <a id="math-L2654"></a><a id="sec-2.2.15.6"></a>[§2.2.15.6](dev.md#sec-2.2.15.6) | 但：纯 time repulsion 不能作「健康 = 0」目标，须用 hinge 下界 | DEV |
| <a id="math-L2668"></a><a id="sec-2.2.15.7"></a>[§2.2.15.7](dev.md#sec-2.2.15.7) | 与慢特征保护（§3.13）的兼容性：正交的两个轴 | DEV |
| <a id="math-L2677"></a><a id="sec-2.2.15.8"></a>[§2.2.15.8](dev.md#sec-2.2.15.8) | 与跨模态对齐的关系：项目已有「广义逆动力学」barrier | DEV |
| <a id="math-L2686"></a><a id="sec-2.2.15.9"></a>[§2.2.15.9](dev.md#sec-2.2.15.9) | 诚实边界 | DEV |
| <a id="math-L2692"></a><a id="sec-2.2.15.10"></a>[§2.2.15.10](dev.md#sec-2.2.15.10) | 落地门禁（按 AGENTS.md 规则 3，缺一不可） | DEV |
| <a id="sec-2.2.16"></a>[§2.2.16](dev.md#sec-2.2.16) | 非对称多模态共享 Z：跨模态读取、条件一致性与解码边界 | 混合 |
| <a id="sec-2.2.16-c48"></a>[§2.2.16 C48](dev.md#sec-2.2.16-c48) | 固定外部教师 memory 的跨模态关系 KL 预检；区分于已排除的 EMA 塌缩队列；含 forward/backward… | DEV |
| <a id="sec-2.2.16-c47"></a>[§2.2.16 C47](dev.md#sec-2.2.16-c47) | 跨模态文本 decoder 的目标 valid 协议：内容位置/pad 隔离与物理绝对位置/no-valid 的训练—探针一致性… | DEV |
| <a id="sec-2.2.16-c46"></a>[§2.2.16 C46](dev.md#sec-2.2.16-c46) | 同模态逐有效 token 原生 hidden 方向保持：复用 target 干净前向 hook、无 bias… | DEV |
| <a id="sec-2.2.16-c66"></a>[§2.2.16 C66](dev.md#sec-2.2.16-c66) | `txt_from_img` 的逐位置 Q 支路 LIF/GELU 残差：LN/输入线性/有限步硬 reset 或 GELU/零初始化输出… | DEV |
| <a id="sec-2.2.16-c59"></a>[§2.2.16 C59–C60](dev.md#sec-2.2.16-c59) | Flickr Entities region-phrase 映射、同图多正例 ridge/置换/bootstrap；C49 复现第二窗口… | DEV |
| <a id="sec-2.2.16-c65"></a>[§2.2.16 C61–C62/C65](dev.md#sec-2.2.16-c65) | Flickr Entities 双 phrase/box 3×3 干预、57 对多框 cap1/2/4、CE 不敏感预检；C65… | DEV |
| <a id="sec-2.2.16-c63"></a>[§2.2.16 C63–C64/C67](dev.md#sec-2.2.16-c63) | 完整解冻自建文本 frontend；初始分量 eval-only 恢复；C64 叠加 C46 token 方向保持；C67 将 new 组… | DEV |
| <a id="sec-2.2.16-c68"></a>[§2.2.16 C68](dev.md#sec-2.2.16-c68) | eval-only 缩放 reader 加性 q 残差：x=gq+norm1(h)，Q/K/V attention 不变；C66-GELU… | DEV |
| <a id="sec-2.2.16-c69"></a>[§2.2.16 C69](dev.md#sec-2.2.16-c69) | 文本 decoder-only bf16→fp32 同候选审计：CE 微小变化导致候选对重排、单行 rank 变化和少量 top1 改变… | DEV |
| <a id="sec-2.2.16-c70"></a>[§2.2.16 C70](dev.md#sec-2.2.16-c70) | 目标内容 dropout 双视图 cross-pred：第二次文本掩码的实际 replaced 目标、ctx/drop 共用目标与… | DEV |
| <a id="sec-2.2.16-c71"></a>[§2.2.16 C71](dev.md#sec-2.2.16-c71) | Flickr train-distribution CE32 与 native valid/no-mask 对照；gauss… | DEV |
| <a id="sec-2.2.16-c72"></a>[§2.2.16 C72](dev.md#sec-2.2.16-c72) | B=1 I2T/T2I cross-pred+reconstruction 分步 autograd；shared-core… | DEV |
| <a id="sec-2.2.16-c73"></a>[§2.2.16 C73](dev.md#sec-2.2.16-c73) | C66-GELU/4 个 B=1 eval 微批的加权 spectral/escape/higher/recon/cross/JEPA… | DEV |
| <a id="sec-2.2.16-c74"></a>[§2.2.16 C74](dev.md#sec-2.2.16-c74) | native/proj/frontend/head/Z × mean/last 的 train128→eval 教师 ridge… | DEV |
| <a id="sec-2.2.16-c75"></a>[§2.2.16 C75](dev.md#sec-2.2.16-c75) | P1 cross-pred masked-L1：区分 `Y_all` 与第二次 cm 实际命中 `Y_hit`，token… | DEV |
| <a id="sec-2.2.16-c91"></a>[§2.2.16 C91](dev.md#sec-2.2.16-c91) | C66 GELU/LIF 的 clean/all/own patch 空间置换；两窗口 context/allmask… | DEV |
| <a id="sec-2.2.16-c90"></a>[§2.2.16 C90](dev.md#sec-2.2.16-c90) | C86/C88 同107条 AB query、候选和 donor 的跨 seed/变体比较；identity 与 ΔMRR 相关、top1… | DEV |
| <a id="sec-2.2.16-c88"></a>[§2.2.16 C88](dev.md#sec-2.2.16-c88) | C66-LIF seed43/new-init 独立100步复核；复用 C86 occurrence、三窗口、AB 主层、跨图 donor… | DEV |
| <a id="sec-2.2.16-c92"></a>[§2.2.16 C92](dev.md#sec-2.2.16-c92) | 官方 train occurrence/chain 区域 patch 并集、翻转映射、phrase-only source、区域 mask… | DEV |
| <a id="sec-2.2.16-c96"></a>[§2.2.16 C96](dev.md#sec-2.2.16-c96) | C95 梯度审计后，将文本 target cross-CE 权重从共享 `cross_weight` 拆出；`None` 回退旧值，图像… | DEV |
| <a id="sec-2.2.16-c97"></a>[§2.2.16 C97](dev.md#sec-2.2.16-c97) | 固定文本 query/目标/mask 的 own/other/zero 未加权 CE 梯度；参数组 \(D_{\rm… | DEV |
| <a id="sec-2.2.16-c98"></a>[§2.2.16 C98](dev.md#sec-2.2.16-c98) | 同一参数点16个B=1样本组成4个g=4窗口；按micro_loss/g求平均梯度… | DEV |
| <a id="sec-2.2.16-c99"></a>[§2.2.16 C99](dev.md#sec-2.2.16-c99) | 同一16例的 CE 与正确 token 平均 logit 梯度；\(L=A-S\) 拆分，\((-d_L)^\top… | DEV |
| <a id="sec-2.2.16-c106"></a>[§2.2.16 C106](dev.md#sec-2.2.16-c106) | 恢复 C66-LIF step100 的参数、M̄ 与 Adam 矩；两个 B=1/g=4 窗口使用相同裁剪梯度，比较原生… | DEV |
| <a id="sec-2.2.16-c108"></a>[§2.2.16 C108](dev.md#sec-2.2.16-c108) | C66-LIF/GELU step100 各4个固定 eval 窗口独立重放 update101；同梯度/反量化矩比较8bit/fp32… | DEV |
| <a id="sec-2.2.16-c109"></a>[§2.2.16 C109](dev.md#sec-2.2.16-c109) | C66-LIF/GELU step100 各4 eval窗口，weighted 损失按 reader… | DEV |
| <a id="sec-2.2.16-c107"></a>[§2.2.16 C107](dev.md#sec-2.2.16-c107) | C66-LIF/GELU 的 train/eval 更新窗口、16连续微批 cross/cross-pred 与历史m方向… | DEV |
| <a id="sec-2.2.16-c110"></a>[§2.2.16 C110](dev.md#sec-2.2.16-c110) | C109同协议仅eval→train，LIF/GELU step100各4窗；reader… | DEV |
| <a id="sec-2.2.16-c112"></a>[§2.2.16 C112](dev.md#sec-2.2.16-c112) | C109/C110之外补全text/image decoder… | DEV |
| <a id="sec-2.2.16-c111"></a>[§2.2.16 C111](dev.md#sec-2.2.16-c111) | 同 step 先前 microbatch 的至多 K 个 detached 图像源；同一文本 query/target/CE mask… | DEV |
| <a id="sec-2.2.16-c129"></a>[§2.2.16 C129](dev.md#sec-2.2.16-c129) | 双曲 q≥1/q=1⇒相等、距离三角不等式、归一化中点严格平方距离下降；有限加权 Fréchet 至多一个最小点（不证存在）；Ganea… | DEV |
| <a id="sec-2.2.16-c128"></a>[§2.2.16 C128](dev.md#sec-2.2.16-c128) | 一般 \(c>0\) Lorentz 叶面的外角恒等式 \(X(q^2-1)-N^2=c(XY-Z_s^2)\)、切向弦/径向夹角；原点与… | DEV |
| <a id="sec-2.2.16-c126"></a>[§2.2.16 C126](dev.md#sec-2.2.16-c126) | 固定 Lorentz 原点切空间 u=Log_O z 的 C=W+B、N-G/G-1 秩界、PR 缩放不变与低能量见证；H²… | DEV |
| <a id="sec-2.2.16-c124"></a>[§2.2.16 C124](dev.md#sec-2.2.16-c124) | 序列均值目标的DESCRIPTIVE_OK/TARGET_VALID与INVALID原因码；固定r需2≤r≤min(d… | DEV |
| <a id="sec-2.2.16-c127"></a>[§2.2.16 C127](dev.md#sec-2.2.16-c127) | C103 adaptive PR 的跨step精确序列行FIFO；按行容量C、当前块K≤C时G≤C、K>C不拆当前块并记overflow… | DEV |
| <a id="sec-2.2.16-c139"></a>[§2.2.16 C139](dev.md#sec-2.2.16-c139) | 仅 `token_spectral` 的 PAC \(p/(1-p)\) 模态门控可替换为等权1/2；Adapt-M5 λ、PAC… | DEV |
| <a id="sec-2.2.16-c168"></a>[§2.2.16 C168](dev.md#sec-2.2.16-c168) | 给定g个微批目标数n_i与非空CE均值ℓ_i：固定1/g的L_F、活跃a个微批均值L_A、全目标token加权L_T… | DEV |
| <a id="sec-2.2.16-c191"></a>[§2.2.16 C191](dev.md#sec-2.2.16-c191) | adapter后q谱top8压缩+逐行能量回配，分别作用于attention-Q、q残差或both… | DEV |
| <a id="sec-2.2.16-c186"></a>[§2.2.16 C186](dev.md#sec-2.2.16-c186) | 独立skip64校准CE目标q的μ/U/Λ；weakboost、top8 flatten、跨核心目标谱、trace… | DEV |
| <a id="sec-2.2.16-c179"></a>[§2.2.16 C179](dev.md#sec-2.2.16-c179) | reader第一次融合分离αq/βh，Q/K/V不变；β匹配Pre norm1(h) RMS（约1.7–2.0），q-ratio α≈1… | DEV |
| <a id="sec-2.2.16-c178"></a>[§2.2.16 C178](dev.md#sec-2.2.16-c178) | 固定q/source/目标/decoder，对reader输出做全局/目标/逐位置RMS匹配、完整Pre输出及q×reader交换… | DEV |
| <a id="sec-2.2.16-c169"></a>[§2.2.16 C169](dev.md#sec-2.2.16-c169) | 仅 d 维关系核心 attention 与两个跨模态 reader 的 Pre/Post-LN 同权重重排… | DEV |
| C170（无新 §编号；[报告](../experiments/2026-12-10_c170-source-protocol/README.md)） | C166 own-only区域/先验替换与完整图other协议不同；零值但有效单token也约0.59 top1… | 只读 |
| <a id="sec-2.2.16-c193"></a>[§2.2.16 C193](dev.md#sec-2.2.16-c193) | 混合配对 batch 不切换数据，backward 后按 text/image/joint 选择参数梯度；shared core 仅… | DEV |
| C189（current-contract §2.3；[报告](../experiments/2026-12-10_c189-text-layer-oracle/README.md)） | phrase-only mask 后在 text tower/proj/frontend/head/Z 输出恢复 clean 当前… | 只读 |
| C188（无新 §编号；[报告](../experiments/2026-12-10_c188-vision-reuse-perf/README.md)） | C66/0.3B/B1/GC0 单次 fwd+bwd；冻结 SigLIP 位置插值缓存6→0次bicubic… | 性能 |
| <a id="sec-19"></a>[§19 C190](dev.md#sec-19) | 官方test复现C187的query×region交互并核验对立hard negatives… | DEV |
| C187（无新 §编号；[报告](../experiments/2026-12-10_c187-query-region-g0c/README.md)） | 同图phrase p/q×最大非重叠框A/B的2×2交互；clean phrase-only Q/K/raw cos与train-only… | 只读 |
| C190（[DEV §19](section-index.md#sec-19)；[报告](../experiments/2026-12-10_c190-c188-hard-negative-replication/README.md)） | 官方test独立复现 \(I_D=I(CE_{\rm shuffle}-CE_{\rm correct})\)… | 只读 |
| C185（无新 §编号；[报告](../experiments/2026-12-10_c185-region-utility-g0b/README.md)） | 区域CE效用repeat噪声、same/cross-image query依赖；train109图/205… | 只读 |
| C175（无新 §编号；[报告](../experiments/2026-12-10_c175-query-region-g0-v2/README.md)） | 同图非重叠框候选、精确多正例 chance、Q/K cos/dot、raw cos、面积/图像中心/patch 数；每框单 Z 均值… | 只读 |
| C166（无新 §编号；[报告](../experiments/2026-12-10_c166-native-student-region-info/README.md)） | C66-LIF 五层 native/proj/frontend/head/Z 区域→phrase 文本Z ridge… | 只读 |
| C167（current-contract §2.3；[报告](../experiments/2026-12-10_c167-mask-empty-audit/README.md)） | B=1随机文本mask空replaced目标：长度L概率(1−ρ)^L；Flickr 512×20实测5.45%，9–16… | 边界 |
| C165-decoder-reach（附 §2.2.11.9；[报告](../experiments/2026-12-10_c165-decoder-reach/README.md)） | C163同协议额外训练text_decoder 82.4M参数、lr6e-4，相对L2≈.137；fit own CE… | 阴性 |
| C164（附 §2.2.11.9；[报告](../experiments/2026-12-10_c164-reader-reach/README.md)） | C163同协议额外联合训练reader 823,360参数、lr2e-4；reader相对L2≈.019，确认更新；fit own… | 阴性 |
| C163（附 §2.2.11.9；[报告](../experiments/2026-12-10_c163-crossce-reach/README.md)） | 固定8对/20步B1/g4，冻结reader/image/decoder，仅text-head/shared-core；fit… | 阴性 |
| C162（附 §2.2.11.9；[报告](../experiments/2026-12-10_c162-adam-update/README.md)） | 4个固定B=1样本的PR/CE独立fp32 Adam更新；恢复step100反量化历史与零矩fresh分开，比较更新余弦、投影和负梯度对齐 | 只读 |
| C160（附 §2.2.11.9；[报告](../experiments/2026-12-10_c160-gradient-conflict/README.md)） | 同8固定B=1样本的PR/recon/cross-CE原始梯度余弦与一维投影；text/shared负余弦多但弱… | 只读 |
| C158（附 §2.2.11.9；[报告](../experiments/2026-12-10_c158-optimizer-dose-control/README.md)） | C155 的 PR、CE与显式零梯度三臂同初始化/数据/步数对照；PR逐值复现，CE匹配初始梯度比剂量，参数位移量级相近… | 诊断 |
| C156（无新 §；[报告](../experiments/2026-12-10_c156-phrase-crop-oracle/README.md)） | C154 的 GT patch-subset 无特异收益后，改做原始图像 GT/同尺寸随机/错框 crop，各保留256视觉token… | 只读 |
| C159（无新 §编号；[报告](../experiments/2026-12-10_c159-grounding-nuisance/README.md)） | H_raw/Z/reader 三层反事实、弱类型属性 AUROC、own-only other/shuffle/donor/zero… | 只读 |
| C153（dev §2.2.14.9；[报告](../experiments/2026-12-10_c153-gradient-row-space/README.md)） | 谱梯度的矩阵秩与逐行残差空间分离；D8 无历史仿射 Gram 留在 S，D9 历史 C 可离开 S；escape 对角权重同理… | 只读 |
| C152（dev §2.2.11.2；[报告](../experiments/2026-12-10_c152-uncentered-spectral/README.md)） | 非中心化 \(Q=C/n+\mu\mu^\top\) 的零集与常数路径：raw Q=I 可伴非零均值和 centered 秩1… | 阴性 |
| C150（active §3.7.3；[报告](../experiments/2026-12-10_c150-copy-profile/README.md)） | torch `associative_scan` 每轮以 cat 替代 clone+原地切片；保留仿射复合/深度/N≤1 clone… | 性能 |
| C149（dev §2.2.11.2 生产 clamp 更正；[报告](../experiments/2026-12-10_c149-clamped-spectral-zero-sets/README.md)） | clamp-logdet 精确零集 \(\prod\max(\lambda_i,\epsilon)=1\)、原 det=0… | 契约 |
| C148（无新 §编号；[报告](../experiments/2026-12-10_c148-w1-packing-audit/README.md)） | 数据/位置/self/cross attention/SSM/pooled/paired/W-G/FIFO/region/flow 的逐… | 边界 |
| C147（无新 §编号；[报告](../experiments/2026-12-10_c147-step-profile/README.md)） | GC=0单B=1 microbatch前反向、diagnostics开关、CUDA event与profiler、M̄快照恢复及峰值显存口径 | 性能 |
| C144（无新 §编号；[报告](../experiments/2026-12-10_c144-reader-qk-vout/README.md)） | 固定16对仅训练reader Q/K(含Q adapter)或V/out… | 诊断 |
| C143（无新 §编号；[报告](../experiments/2026-12-10_c143-attention-position/README.md)） | 仅CE目标位置的attention输出均值/物理顺序循环移位… | 只读 |
| C142（无新 §编号；[报告](../experiments/2026-12-10_c142-attention-conditions/README.md)） | reader逐head有效query/source熵、caption内位置差异、跨caption同源/跨源图相似、同V均匀基线与own/n… | 只读 |
| C141（无新 §编号；[报告](../experiments/2026-12-10_c141-reader-source-identity/README.md)） | reader `_attend` pooled 消息的双向 source/query/residual 能量、跨 query LOO… | 只读 |
| C140（无新 §编号；[报告](../experiments/2026-12-10_c140-spatial-permutation/README.md)） | 仅 own 图16×16 RGB patch 置换、非对角 CE 不变量、bf16/decoder-fp32 配对 rank/CE | 只读 |
| <a id="sec-2.2.16-c118"></a>[§2.2.16 C118](dev.md#sec-2.2.16-c118) | 固定随机QR子空间 \(r=4/8/16\)×3种子；C66两臂64 eval例、两窗、G=4… | DEV |
| <a id="sec-2.2.16-c120"></a>[§2.2.16 C120](dev.md#sec-2.2.16-c120) | 图像重建 `pixel_mean` 与 `patch_sum_mean` 的有限输出计数/梯度倍数；固定训练集 RGB 仿射只作用于… | DEV |
| <a id="sec-2.2.16-c117"></a>[§2.2.16 C117](dev.md#sec-2.2.16-c117) | 主跨模态文本CE对text_decoder全部参数的梯度投影… | DEV |
| <a id="sec-2.2.16-c116"></a>[§2.2.16 C116](dev.md#sec-2.2.16-c116) | 最终 window 在最后一次 observe 后查询；W/B 容量 \(N-G\)/\(G-1\) 截断到 d，EMA 分数计数只报 d… | DEV |
| <a id="sec-2.2.16-c115"></a>[§2.2.16 C115](dev.md#sec-2.2.16-c115) | C102固定16对矩阵的own/off/all-cell与训练配对分解；own、rotated_other… | DEV |
| <a id="sec-2.2.16-c114"></a>[§2.2.16 C114](dev.md#sec-2.2.16-c114) | C66-LIF step100→200、B=1/g=4、单seed；on保留M̄ vs… | DEV |
| <a id="sec-2.2.16-c103"></a>[§2.2.16 C103](dev.md#sec-2.2.16-c103) | 等权 masked sequence mean 的跨样本 PR 铰链；区别于 token 加权 \(C_B\)、全 token… | DEV |
| <a id="sec-2.2.16-c100"></a>[§2.2.16 C100](dev.md#sec-2.2.16-c100) | C99 后提出的正确 token 平均 logit 差 margin：\(L=\mathrm{softplus}(m-S_o+S_a)\)… | DEV |
| <a id="sec-2.2.16-c89"></a>[§2.2.16 C89](dev.md#sec-2.2.16-c89) | 新窗口 skip192/256；全部独立 other spans mask、同层跨图… | DEV |
| <a id="sec-2.2.16-c86"></a>[§2.2.16 C86](dev.md#sec-2.2.16-c86) | occurrence 修正；C66-GELU/LIF 同 seed 两变体 × skip0/64/128；target/other… | DEV |
| <a id="sec-2.2.16-c84"></a>[§2.2.16 C84](dev.md#sec-2.2.16-c84) | C66-LIF 两 val 窗口的同类型×词数×首词×面积平衡跨图 chain；层内 chain 去重、同层全排列、跨图 donor… | DEV |
| <a id="sec-2.2.16-c82"></a>[§2.2.16 C82](dev.md#sec-2.2.16-c82) | 复用 C60 特征的跨图 chain 级 region-phrase 检索：同类型候选、chain 去重、5次 phrase… | DEV |
| <a id="sec-2.2.16-c81"></a>[§2.2.16 C81](dev.md#sec-2.2.16-c81) | LIF 文本 offdiag 的 skip64/96 新窗口、length/置换/paired bootstrap… | DEV |
| <a id="sec-2.2.16-c78"></a>[§2.2.16 C78](dev.md#sec-2.2.16-c78) | C8 式锚能量归一化平方残差作用于 frontend.norm；文本/图像独立开关、合格序列与 rank-local 口径… | DEV |
| <a id="sec-2.2.16-c80"></a>[§2.2.16 C80](dev.md#sec-2.2.16-c80) | 固定半正交投影 \(r=8\) 的 vech 协方差统计；context 坐标擦除+mask+均值→预测干净 EMA 统计；输入… | DEV |
| <a id="sec-2.2.16-c57"></a>[§2.2.16 C57](dev.md#sec-2.2.16-c57) | 仅取消 SigLIP 原生文本塔内部 key mask；下游 frontend/core 的 valid、SSM、位置与统计不变；C56… | DEV |
| <a id="sec-2.2.16-c56"></a>[§2.2.16 C56](dev.md#sec-2.2.16-c56) | C42 直接 pooler 文本教师改为固定长度、无 mask 的物理末位+head；JEPA/C43/C46 教师与学生塔 mask… | DEV |
| <a id="sec-2.2.16-c55"></a>[§2.2.16 C55](dev.md#sec-2.2.16-c55) | 原生 SigLIP 文本 right-pad/attention mask/末位 EOS 前提审计；位置、左右… | DEV |
| <a id="sec-2.2.16-c54"></a>[§2.2.16 C54](dev.md#sec-2.2.16-c54) | C49/C53 pooled Z train128→eval 双向 kernel ridge；明确 λ、训练拟合、1-based 行… | DEV |
| <a id="sec-2.2.16-c53"></a>[§2.2.16 C53](dev.md#sec-2.2.16-c53) | C18/C20 冻结frontend时曾连带冻结随机SigLIP连接器；仅豁免patch_embed.proj，其余冻结与PAC分组不变 | DEV |
| <a id="sec-2.2.16-c52"></a>[§2.2.16 C52](dev.md#sec-2.2.16-c52) | dense 全 mask cross-CE 进一步排除 tokenizer special/句界 ID，只过滤跨模态目标… | DEV |
| <a id="sec-2.2.16-c51"></a>[§2.2.16 C51](dev.md#sec-2.2.16-c51) | 高秩冻结前端、全 mask query 下把 cross-CE 从 replaced-active 扩为全部有效位置；与 C49… | DEV |
| <a id="sec-2.2.16-c45"></a>[§2.2.16 C45](dev.md#sec-2.2.16-c45) | CE 行/列难度分解与 leave-one-target-row-out source 校准、直接干净文本 decoder… | DEV |
| <a id="sec-2.2.16-c44"></a>[§2.2.16 C44](dev.md#sec-2.2.16-c44) | reader pre-LN/post-LN 源增益与干净文本 oracle 反事实，区分消息幅度、LN 尺度和… | DEV |
| <a id="sec-2.2.16-c43"></a>[§2.2.16 C43](dev.md#sec-2.2.16-c43) | C42 后教师共同分量诊断与历史均值残差蒸馏：上一 step detach EMA 的 Z/投影/教师均值、B=1… | DEV |
| <a id="sec-2.2.16-c42"></a>[§2.2.16 C42](dev.md#sec-2.2.16-c42) | 原生 SigLIP pooler 的逐样本方向保持：共同 Z masked mean→线性教师坐标、fp32 余弦、B=1 旁路、教师… | DEV |
| <a id="sec-2.2.16-c36"></a>[§2.2.16 C36](dev.md#sec-2.2.16-c36) | C27 完整 resume 至 step300 的单次预算对照：保留原 schedule 分母，区分流式游标不可精确恢复与一般 zero… | DEV |
| <a id="sec-2.2.16-c34"></a>[§2.2.16 C29–C35](dev.md#sec-2.2.16-c34) | reader 小集合记忆与隔离训练、候选重复审计、文本塔 mask 反事实、train 窗口 CE、原生教师 ridge 与 cross… | DEV |
| <a id="sec-2.2.16-c28"></a>[§2.2.16 C28](dev.md#sec-2.2.16-c28) | 只替换图像→文本 reader 的低秩多通道乘性门控关系场；λ=0 源值门控与 λ=1 完整乘积两臂，含空 source/MLP… | DEV |
| <a id="sec-2.2.16-c27"></a>[§2.2.16 C27](dev.md#sec-2.2.16-c27) | 全 mask query 下复用 detached other-source CE margin；other 分支补齐… | DEV |
| <a id="sec-2.2.16-c26"></a>[§2.2.16 C26](dev.md#sec-2.2.16-c26) | 全 mask query 两臂对照：C25 zero-utility 对 held-out… | DEV |
| <a id="sec-2.2.16-c25"></a>[§2.2.16 C25](dev.md#sec-2.2.16-c25) | own-vs-zero-attention source utility margin：detached 无 attention 基线保留… | DEV |
| <a id="sec-2.2.16-c24"></a>[§2.2.16 C24](dev.md#sec-2.2.16-c24) | 高秩 Z 的只读 token 集合 top-k/Chamfer 检索：raw、序列内与全局去共模、pooled 零向量边界 | DEV |
| <a id="sec-2.2.16-c22"></a>[§2.2.16 C22](dev.md#sec-2.2.16-c22) | reader/decoder 与 head/core 短程交替优化：冻结参数不切断经模块回传、恢复 Adam 历史的选择性更新、同一… | DEV |
| <a id="sec-2.2.16-c21"></a>[§2.2.16 C21](dev.md#sec-2.2.16-c21) | C20 高秩背景上的 detach own/other CE margin：首窗口弱正、skip32 未复现、单负源不一致与 eval… | DEV |
| <a id="sec-2.2.16-c20"></a>[§2.2.16 C20](dev.md#sec-2.2.16-c20) | 冻结预训练 SigLIP 图像前端的高秩组合消融：复用既有前端与冻结边界，检验预训练视觉特征在高秩下是否改善 held-out 配对与… | DEV |
| <a id="sec-2.2.16-c19"></a>[§2.2.16 C19](dev.md#sec-2.2.16-c19) | 高秩双臂冻结背景上复用既有对称 pooled PC：小 G 局部窗口、共同余弦上升、秩保持与配对泛化边界 | DEV |
| <a id="sec-2.2.16-c18"></a>[§2.2.16 C18](dev.md#sec-2.2.16-c18) | 冻结在线模态前端的定位性消融：参数不更新≠前端对输入恒定，前端可分≠最终 Z 可分；冻结协议、优化器/EMA/checkpoint… | DEV |
| <a id="sec-2.2.16-c17"></a>[§2.2.16 C17](dev.md#sec-2.2.16-c17) | anchor 特征方向上的白化完整残差：detach 协方差基、ρ 相对特征值门、r_cap、逐方向 nλ 归一化、严格 B=1… | DEV |
| <a id="sec-2.2.16-c16"></a>[§2.2.16 C16](dev.md#sec-2.2.16-c16) | frontend 最终 norm 输出（head 前）的逐序列居中 anchor 余弦：全有效位… | DEV |
| <a id="sec-2.2.16-c15"></a>[§2.2.16 C15](dev.md#sec-2.2.16-c15) | 文本 replaced 位置 context/frozen-anchor Z 的逐序列去均值余弦：共模消除、零居中向量 Torch… | DEV |
| <a id="sec-2.2.16-c14"></a>[§2.2.16 C14](dev.md#sec-2.2.16-c14) | 被替换位置 masked-context 同模态像素/token 重建：干净自重建缺口、active 集合、空旁路、稀疏… | DEV |
| <a id="sec-2.2.16-c13"></a>[§2.2.16 C13](dev.md#sec-2.2.16-c13) | 被替换位置 context→stopgrad target 直接余弦：active 集合、空旁路、绕过 predictor、mask… | DEV |
| <a id="sec-2.2.16-c12"></a>[§2.2.16 C12](dev.md#sec-2.2.16-c12) | SSM `norm1` 前逐序列 token 共模插值：差分不变、均值缩放、幂等、常数边界、只读谱反事实、JEPA 梯度预检与 λ0.25… | DEV |
| <a id="sec-2.2.16-c11"></a>[§2.2.16 C11](dev.md#sec-2.2.16-c11) | 中间前端 block5 的逐 token 余弦锚：方向保持、mask 均值、空集合、零向量边界与 E1 梯度预检 | DEV |
| <a id="sec-2.2.16-c10"></a>[§2.2.16 C10](dev.md#sec-2.2.16-c10) | 可达子空间单侧弱方向地板：top1 豁免、\(\lambda_{2:r}\ge\alpha\) 零集、零谱导数 −2、N≤2… | DEV |
| <a id="sec-2.2.16-c9"></a>[§2.2.16 C9](dev.md#sec-2.2.16-c9) | 锚谱插值 top-r：β 能量保持、共同 1/d 归一化、锚点残差/PR 恒等式，以及空/单 token/r<2/低能量/r99=1… | DEV |
| <a id="sec-2.2.16-c8"></a>[§2.2.16 C8](dev.md#sec-2.2.16-c8) | 锚能量归一化 C7 + 绝对能量门控的序列内 PR：合格集合、常数在线 L=1、梯度缩放、当前 microbatch Cw、动态… | DEV |
| <a id="sec-2.2.16-c7"></a>[§2.2.16 C7](dev.md#sec-2.2.16-c7) | 居中冻结锚几何保持：序列内去均值、有效位均方、能量恒等式与界、坐标/方向导数、常数在线负方向 witness、锚恒定的常数零集及多序列… | DEV |
| <a id="sec-2.2.16-c6"></a>[§2.2.16 C6](dev.md#sec-2.2.16-c6) | 逐 token 冻结锚回归：不依赖批离散度的表示级逃逸、有效位均方、常数在线方向导数与参数 Jacobian 边界；anchor30… | DEV |
| <a id="sec-2.2.16-c5"></a>[§2.2.16 C5](dev.md#sec-2.2.16-c5) | 能量—秩解耦与教师稠密 grounding：逐维 escape、最小 PR 铰链、tokenizer 字符区间对齐、软蒸馏、零初始化上下文… | DEV |
| <a id="sec-2.2.181"></a>[§2.2.181](dev.md#sec-2.2.181) | 时间作为可选控制 token：四钟分离、内容/控制隔离、注意力路由与 PSCO/decoder 兼容 | DEV |
| <a id="sec-2.2.182"></a>[§2.2.182](dev.md#sec-2.2.182) | 帧保持的 head 初始化：1024→256 的投影把规范子空间保住 | DEV |
| <a id="sec-2.2.183"></a>[§2.2.183](archive.md#sec-2.2.183) | 教师筛选的跨模态难负例 margin：只约束“正例仍被教师偏好”的局部次序 | 归档 |
| <a id="sec-2.2.184"></a>[§2.2.184](dev.md#sec-2.2.184) | 指称安全的局部 phrase–region 候选分布：先排除文本/共现捷径，再决定是否训练 | DEV |
| <a id="sec-2.2.185"></a>[§2.2.185](dev.md#sec-2.2.185) | 规范坐标的**目标来源**：教师语义空间取代前端 masked-mean，以及 core 的各向异性损失 | DEV |
| <a id="sec-2.2.186"></a>[§2.2.186](dev.md#sec-2.2.186) | 规范帧作为 \(Z\) 的固定坐标接口：可读充要条件、core 隔离、池化交换与漂移前提 | DEV |
| <a id="sec-2.2.187"></a>[§2.2.187](dev.md#sec-2.2.187) | 解码器源消费的必要条件：同 Z 不可分辨、不同 Z 不保证消费 | DEV |
| <a id="sec-2.2.188"></a>[§2.2.188](dev.md#sec-2.2.188) | 源条件 logit 残差：保护帧闭式读出作为 decoder 的加性源项 | DEV |
| <a id="sec-2.2.189"></a>[§2.2.189](dev.md#sec-2.2.189) | 源类别信息的层级线性可读性诊断：reader 保留、decoder 压缩、LM head 失配 | DEV |
| <a id="sec-2.2.190"></a>[§2.2.190](dev.md#sec-2.2.190) | 文本输出头监督帧标定：把 decoder hidden 的类判别方向对齐到 LM head 候选行 | DEV |
| <a id="sec-2.2.191"></a>[§2.2.191](dev.md#sec-2.2.191) | 文本输出头标定的温度校准：保持排序同时消除 logit 尺度爆炸 | DEV |
| <a id="sec-2.2.192"></a>[§2.2.192](dev.md#sec-2.2.192) | 输出头标定的岭正则选择：真留出 CV 按 CE 选 λ | DEV |
| <a id="sec-2.2.193"></a>[§2.2.193](dev.md#sec-2.2.193) | 自然 caption 的 hidden 源衰减诊断：闭式词表头不改善源依赖 | DEV |
| <a id="sec-2.2.194"></a>[§2.2.194](dev.md#sec-2.2.194) | Decoder hidden 源残差直通 `h_out = h_decoder + α z_reader` | DEV |
| <a id="sec-2.2.195"></a>[§2.2.195](dev.md#sec-2.2.195) | shared_online 共训的 token 最小参与比铰链保护 | DEV |
| <a id="sec-2.2.196"></a>[§2.2.196](dev.md#sec-2.2.196) | 跨样本 FIFO 窗口总协方差 PR 守卫：within 浓度不蕴含总浓度 | DEV |
| <a id="sec-2.2.197"></a>[§2.2.197](dev.md#sec-2.2.197) | 图像序列均值 FIFO PR 守卫：等长下直接约束 between 分量 | DEV |
| <a id="sec-2.2.198"></a>[§2.2.198](dev.md#sec-2.2.198) | Decoder 源 cross-attention 残差：目标 hidden 直接读取源 Z token | DEV |
| <a id="sec-2.2.199"></a>[§2.2.199](dev.md#sec-2.2.199) | 内容坐标帧：QR 只保子空间、W_raw 才保跨模态坐标语义 | DEV |
| <a id="sec-2.2.200"></a>[§2.2.200](dev.md#sec-2.2.200) | 保护内容坐标的训练期不变性：冻结保护 head 行/bias | DEV |
| <a id="sec-2.2.201"></a>[§2.2.201](dev.md#sec-2.2.201) | 共训 PR 守卫的充分统计量 FIFO 与 EMA 有效样本 | DEV |
| <a id="sec-2.2.202"></a>[§2.2.202](dev.md#sec-2.2.202) | 自适应坐标帧：绑定均值、在线 ridge/CCA、可学习子空间与对偶软保护 | DEV |
| <a id="sec-2.2.203"></a>[§2.2.203](dev.md#sec-2.2.203) | Pre-decoder source cross-attention 残差 | DEV |
| <a id="sec-2.2.204"></a>[§2.2.204](dev.md#sec-2.2.204) | 多视图 CCA 与 GCCA：SUMCOR、共同表示最小二乘及秩/样本边界 | DEV |
| <a id="sec-2.2.205"></a>[§2.2.205](dev.md#sec-2.2.205) | 多模态 Ridge：逐模态分解、拼接耦合与缺失观测边界 | DEV |
| <a id="sec-2.2.206"></a>[§2.2.206](dev.md#sec-2.2.206) | 时间分量进入 CCA：增广、残差化、独立时间视图与错位边界 | DEV |
| <a id="sec-2.2.207"></a>[§2.2.207](dev.md#sec-2.2.207) | 保护读出子空间的更新解耦：投影累积梯度 + 优化器后仿射回缩 | DEV |
| <a id="sec-2.2.208"></a>[§2.2.208](dev.md#sec-2.2.208) | 带投影范数 Ridge 的 GCCA：完整消元、收缩矩阵与时间预处理补证 | DEV |
| <a id="sec-2.2.209"></a>[§2.2.209](dev.md#sec-2.2.209) | Decoder source cross-attention 残差范数上界 | DEV |
| <a id="sec-2.2.210"></a>[§2.2.210](dev.md#sec-2.2.210) | W_raw 保护读出与坐标旋转同步：q→qR、C/c 迁移和投影不变性 | DEV |
| <a id="sec-2.2.211"></a>[§2.2.211](dev.md#sec-2.2.211) | Decoder source cross-attention 软饱和残差 | DEV |
| <a id="sec-2.2.212"></a>[§2.2.212](dev.md#sec-2.2.212) | Decoder source cross-attention 余弦归一化 Q/K：有界 logit 与注意力覆盖下界 | DEV |
| <a id="sec-2.2.213"></a>[§2.2.213](dev.md#sec-2.2.213) | 固定线性 cross-attn 残差增益 `g=ρ`：保留源差分幅度序 | DEV |
| <a id="sec-2.2.214"></a>[§2.2.214](dev.md#sec-2.2.214) | 余弦 Q/K 覆盖 × 固定线性残差增益 `g=ρ` 组合 | DEV |
| <a id="sec-2.2.225"></a>[§2.2.225](dev.md#sec-2.2.225) | Head/core 输出接口的均值—残差因子化与配对内容门禁 | DEV |
| <a id="sec-2.2.226"></a>[§2.2.226](dev.md#sec-2.2.226) | Raw token-mean teacher-anchor regression | DEV |
| <a id="sec-2.2.227"></a>[§2.2.227](dev.md#sec-2.2.227) | Semantic attention-pooled mean channel + mean–residual… | DEV |
| <a id="sec-2.2.228"></a>[§2.2.228](dev.md#sec-2.2.228) | 当前损失的对称性与不可辨识性：共模平移、逐模态正交/尺度与 RTA 均值—中心化分解 | DEV |
| <a id="sec-2.2.229"></a>[§2.2.229](dev.md#sec-2.2.229) | SAP 单查询池化的可辨识性边界：线性 head 等价 value projection、秩/非线性/query 约束 | DEV |
| <a id="sec-2.2.230"></a>[§2.2.230](dev.md#sec-2.2.230) | 语义通道的梯度稀释与污染：1/L、共同模梯度与无稀释条件 | DEV |
| <a id="sec-2.2.231"></a>[§2.2.231](dev.md#sec-2.2.231) | C679/C680 后的数学补充：seed×treatment 不可辨识、线性可读性与优化增益的规范分离、残差投影几何 | DEV |
| <a id="sec-2.2.232"></a>[§2.2.232](dev.md#sec-2.2.232) | C679/C680 step-level 只读重分析：延迟相变与 2-epoch 右删失 | DEV |
| <a id="sec-2.2.233"></a>[§2.2.233](dev.md#sec-2.2.233) | C685 final-ckpt 诊断（VQ code usage / loss gap / obs 条件化）与 prefit-VQ（C686 机制门 PASS）+ pooled skip-readout 候选 | DEV |
| <a id="sec-2.2.234"></a>[§2.2.234](dev.md#sec-2.2.234) | 结构 S1 落地：pooled dense-token skip-readout（raw dense + official 2-epoch paired seeds 42/43，C688 预注册） | DEV |
| <a id="sec-2.2.235"></a>[§2.2.235](dev.md#sec-2.2.235) | 固定范数 out_proj 投影：不 RMSNorm V 的线性 message 预算（C695 候选） | DEV |
| <a id="sec-2.2.236"></a>[§2.2.236](dev.md#sec-2.2.236) | unit-Frobenius out_proj 投影（不 RMSNorm V；C696 候选） | DEV |
| <a id="sec-2.2.237"></a>[§2.2.237](dev.md#sec-2.2.237) | 区域不动点框架：区域化文本目标、条件 PSCO 与条件 Flow 三块补齐（DEV；Lean `RegionConditionedTransport` 已过） | DEV |
| <a id="sec-2.2.238"></a>[§2.2.238](dev.md#sec-2.2.238) | Z 轨迹方向、输入角色与闭环修正：任务角色四轴、前向 rollout/中间反馈、条件满足零位移与方向不可辨识（DEV；Lean `TrajectoryDirection` 已过） | DEV |
| <a id="sec-2.2.239"></a>[§2.2.239](dev.md#sec-2.2.239) | 相对条件：相对位移区域 \(R(c;Z_1)=Z_1+D(c)\)、幅度控制与零位移特例、相对投影/Flow 端点、方向互斥判据（DEV；Lean `RelativeRegion` 已过） | DEV |
| <a id="sec-2.2.240"></a>[§2.2.240](dev.md#sec-2.2.240) | 条件 Z 漂移场：反对称平衡、有限样本零场/两点塌缩反例、满秩核可辨识充分条件、队列 staleness 偏差与 C730 Stage A 已跑 fail（G1；DEV；Lean `DriftingField` 已过） | DEV |
| <a id="sec-2.2.241"></a>[§2.2.241](dev.md#sec-2.2.241) | 连续条件参数 Z 变换：平滑光度变换、条件 PSCO/Flow transport、seen 插值 vs heldout 外推不可辨识边界、条件交换使用≠正确、可见+masked λ 与 B=1 小批量边界、C741 预注册（DEV；Lean `ContinuousConditionTransport` 已过） | DEV |
| <a id="sec-2.2.242"></a>[§2.2.242](dev.md#sec-2.2.242) | 训练期原型辅助目标在 B=1 下的塌缩与可估计性：均匀/one-hot 塌缩驻点、EMA 中心不足、批内中心化/边际退化、结构防塌缩必要条件与 C742 预注册（DEV；Lean `PrototypeObjective` 已过） | DEV |
| <a id="sec-2.2.243"></a>[§2.2.243](dev.md#sec-2.2.243) | semantic-pool 输出端因果去共模：因子化平移恒等式、RTA 梯度分离、残余均值能量占比上界 \(\eta^2/(1+\eta^2)\) 与 C746 候选预注册（DEV；Lean `InstanceContentBinding` §25 已过） | DEV |
| <a id="sec-2.2.244"></a>[§2.2.244](dev.md#sec-2.2.244) | 无固定 K 的动态原型集：分位数新奇度出生、对偶价格边际校正、one-hot 非驻点与合并误差界；Lean `PrototypeObjective` 已补全；CPU 冒烟（DEV） | DEV |
| <a id="sec-2.2.224"></a>[§2.2.224](dev.md#sec-2.2.224) | 样本间内容绑定（ICB）的全局中心化均值—残差双通道公式 | DEV |
| <a id="sec-2.2.220"></a>[§2.2.220](dev.md#sec-2.2.220) | 显式子空间 / 全局 token 拆分 | DEV |
| <a id="sec-2.2.221"></a>[§2.2.221](dev.md#sec-2.2.221) | Decoder message 源内容线：源 token max-pool 内容线与凸组合预算（DEV；Lean `InstanceContentBinding` §13 已过… | DEV |
| <a id="sec-2.2.223"></a>[§2.2.223](dev.md#sec-2.2.223) | Token 级样本特异信息诊断：能量正交分解、pooled 盲区与层间定位 | DEV |
| <a id="sec-2.2.222"></a>[§2.2.222](dev.md#sec-2.2.222) | B1-fast μ：因果 running-mean 的 W 滞后界与 W=50 双臂 | DEV |
| <a id="sec-2.2.219"></a>[§2.2.219](dev.md#sec-2.2.219) | 正目标 margin 平方铰链 ICB 目标（DEV；Lean `InstanceContentBinding` §11 已过；D 已实现；C667 单 icb 臂 100 步… | DEV |
| <a id="sec-2.2.218"></a>[§2.2.218](dev.md#sec-2.2.218) | 全局均值能量势垒损失（DEV；Lean `InstanceContentBinding` §10 已过；B2 已预注册/实现；C666 100 步… | DEV |
| <a id="sec-2.2.217"></a>[§2.2.217](dev.md#sec-2.2.217) | Z 输出端结构性因果 running-mean 去共模 | DEV |
| <a id="sec-2.2.216"></a>[§2.2.216](dev.md#sec-2.2.216) | 有界线性 cross-attn 残差：RMSNorm(V)+Frobenius 归一化 out_proj 的输出预算 | DEV |
| <a id="sec-2.2.215"></a>[§2.2.215](archive.md#sec-2.2.215) | 实例内容对照绑定（ICB）：无坐标帧的实例级 token 内容监督（DEV；Lean `InstanceContentBinding` 已通过；C656 Gate 0 v2… | 归档 |
| <a id="math-L2703"></a><a id="sec-2.3"></a>[§2.3](dev.md#sec-2.3) | 纤维几何与数据处理不等式（验证有损性） | DEV |
| <a id="math-L2750"></a><a id="sec-2.4"></a>[§2.4](dev.md#sec-2.4) | 率失真地板与模态不对称 | DEV |
| <a id="math-L2785"></a><a id="sec-2.5"></a>[§2.5](dev.md#sec-2.5) | 确定性信息瓶颈——为什么是"摘要"而非随机丢弃 | DEV |
| <a id="math-L2810"></a><a id="sec-2.6"></a>[§2.6](archive.md#sec-2.6) | 不可压缩内容的生成元化压缩 | 归档 |
| <a id="math-L2954"></a><a id="sec-2.6.1"></a>[§2.6.1](archive.md#sec-2.6.1) | 推理路径关闭 $\rho$ 压缩：训练—推理解耦与 batch 无关性 | 归档 |
| <a id="math-L3006"></a><a id="sec-2.7"></a>[§2.7](dev.md#sec-2.7) | 视觉通道 $R_I$ 与马赛克同构（plan P2） | DEV |
| <a id="math-L3035"></a><a id="sec-2.8"></a>[§2.8](dev.md#sec-2.8) | 规模不变性：信息论结论跨规模的统一性验证与数值取舍 | DEV |
| <a id="math-L3082"></a><a id="sec-2.9"></a>[§2.9](dev.md#sec-2.9) | 替代结构：CARO——把「按 ρ 丢/留 → 落入 Z → 在 Z 中对齐并推理」折叠为单一门控结合扫描态 | DEV |
| <a id="math-L3088"></a><a id="sec-2.9.1"></a>[§2.9.1](dev.md#sec-2.9.1) | 定义 | DEV |
| <a id="math-L3125"></a><a id="sec-2.9.2"></a>[§2.9.2](dev.md#sec-2.9.2) | 与既有流水线的对应（折叠了什么） | DEV |
| <a id="math-L3135"></a><a id="sec-2.9.3"></a>[§2.9.3](dev.md#sec-2.9.3) | 复杂度对比（追平 / 超越 Transformer 与 Mamba） | DEV |
| <a id="math-L3149"></a><a id="sec-2.9.4"></a>[§2.9.4](dev.md#sec-2.9.4) | 长程注意力：维持并超越 | DEV |
| <a id="math-L3155"></a><a id="sec-2.9.5"></a>[§2.9.5](dev.md#sec-2.9.5) | 契约核对（对照 AGENTS 规则与 math.md 既有前提） | DEV |
| <a id="math-L3163"></a><a id="sec-2.9.6"></a>[§2.9.6](dev.md#sec-2.9.6) | Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理） | DEV |
| <a id="math-L3179"></a><a id="sec-2.10"></a>[§2.10](dev.md#sec-2.10) | 替代结构：Looped Encoder——把「$E$ 主干 $\to$ $Z$」的前馈链折叠为权重共享的内部循环 | DEV |
| <a id="math-L3185"></a><a id="sec-2.10.1"></a>[§2.10.1](dev.md#sec-2.10.1) | 定义 | DEV |
| <a id="math-L3207"></a><a id="sec-2.10.2"></a>[§2.10.2](dev.md#sec-2.10.2) | 线性化骨架与收敛（DEQ 极限） | DEV |
| <a id="math-L3233"></a><a id="sec-2.10.3"></a>[§2.10.3](dev.md#sec-2.10.3) | 收益与代价：参数 / 算力 / 串行深度 / 显存 | DEV |
| <a id="math-L3251"></a><a id="sec-2.10.4"></a>[§2.10.4](dev.md#sec-2.10.4) | 主要代价：梯度衰减与有效信用分配深度 | DEV |
| <a id="math-L3267"></a><a id="sec-2.10.5"></a>[§2.10.5](dev.md#sec-2.10.5) | 表达力包含：回环 = 同深度前馈的权重绑定对角 | DEV |
| <a id="math-L3285"></a><a id="sec-2.10.6"></a>[§2.10.6](dev.md#sec-2.10.6) | 契约核对（对照 AGENTS 规则与 math.md 既有前提） | DEV |
| <a id="math-L3298"></a><a id="sec-2.10.7"></a>[§2.10.7](dev.md#sec-2.10.7) | Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理） | DEV |
| <a id="math-L3320"></a><a id="sec-2.11"></a>[§2.11](archive.md#sec-2.11) | 跨模态训练速率对齐：编码器侧的统计同空间改造（方向 A / B / C 与统一方案 D） | 归档 |
| <a id="math-L3330"></a><a id="sec-2.11.0"></a>[§2.11.0](archive.md#sec-2.11.0) | 统一诊断：沿流水线的"统计空间错配" | 归档 |
| <a id="math-L3355"></a><a id="sec-2.11.1"></a>[§2.11.1](archive.md#sec-2.11.1) | 方向 A：模态前端可逆仿射标定 + 序列级方差谱匹配 | 归档 |
| <a id="math-L3401"></a><a id="sec-2.11.2"></a>[§2.11.2](archive.md#sec-2.11.2) | 方向 B：$Z$ 序列级健康信号调制 ρ 阈值（澄清：ρ 只在 token 层有损，$Z$ 从不丢弃） | 归档 |
| <a id="math-L3431"></a><a id="sec-2.11.3"></a>[§2.11.3](archive.md#sec-2.11.3) | 方向 C：per-modality 自适应 $\lambda$（共享 $\lambda$ 的代数障碍） | 归档 |
| <a id="math-L3467"></a><a id="sec-2.11.4"></a>[§2.11.4](archive.md#sec-2.11.4) | 统一方案 D：以共享摘要 $\hat W$ 为中心的"统计同空间"编码器 | 归档 |
| <a id="math-L3501"></a><a id="sec-2.11.5"></a>[§2.11.5](archive.md#sec-2.11.5) | 三档伸缩、GPU 友善与契约核对 | 归档 |
| <a id="math-L3514"></a><a id="sec-2.11.6"></a>[§2.11.6](archive.md#sec-2.11.6) | Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理） | 归档 |
| <a id="math-L3534"></a><a id="sec-2.11.7"></a>[§2.11.7](archive.md#sec-2.11.7) | 实现落地注记 | 归档 |
| <a id="math-L3556"></a><a id="sec-2.12"></a>[§2.12](dev.md#sec-2.12) | 共享/私有架构分解的最优性审计：薄接口 + 厚共享主干的推导与边界 | DEV |
| <a id="math-L3560"></a><a id="sec-2.12.1"></a>[§2.12.1](dev.md#sec-2.12.1) | 设定：共享因子 $Y$ 与私有残差 $S_m$ | DEV |
| <a id="math-L3569"></a><a id="sec-2.12.2"></a>[§2.12.2](dev.md#sec-2.12.2) | 预测信息分解 | DEV |
| <a id="math-L3577"></a><a id="sec-2.12.3"></a>[§2.12.3](dev.md#sec-2.12.3) | 三种制度（regime） | DEV |
| <a id="math-L3583"></a><a id="sec-2.12.4"></a>[§2.12.4](dev.md#sec-2.12.4) | 核心命题 D：分解严格支配两个极端 | DEV |
| <a id="math-L3606"></a><a id="sec-2.12.5"></a>[§2.12.5](dev.md#sec-2.12.5) | 与当前实现的对照 + 可行性结论 | DEV |
| <a id="math-L3613"></a><a id="sec-2.12.6"></a>[§2.12.6](dev.md#sec-2.12.6) | Lean 门禁表 | DEV |
| <a id="sec-2.12.7"></a>[§2.12.7](dev.md#sec-2.12.7) | 候选：厚模态接口与统一 Z 上的共享关系核心 | DEV |
| <a id="sec-2.12.7-p0"></a>[§2.12.7 P0](dev.md#sec-2.12.7-p0) | M3/MJEPA 方向梯度审计、C72 GELU 交叉引用、LIF 复验、I2T cp/CE 局部分量与 MJEPA mask 集合核对 | DEV |
| <a id="math-L3623"></a><a id="sec-2.13"></a>[§2.13](dev.md#sec-2.13) | 主干家族与深度的条件最优性审计：transformer / mamba / hybrid + 层数 depth | DEV |
| <a id="math-L3627"></a><a id="sec-2.13.1"></a>[§2.13.1](dev.md#sec-2.13.1) | 三类算子的数学刻画 | DEV |
| <a id="math-L3637"></a><a id="sec-2.13.2"></a>[§2.13.2](dev.md#sec-2.13.2) | 命题 C：复杂度交叉 | DEV |
| <a id="math-L3660"></a><a id="sec-2.13.3"></a>[§2.13.3](dev.md#sec-2.13.3) | 命题 N：无免费午餐——没有家族无条件最优 | DEV |
| <a id="math-L3669"></a><a id="sec-2.13.4"></a>[§2.13.4](dev.md#sec-2.13.4) | 命题 B 与深度：局部混合的 reach 展宽下界（Lean 已证）+ 对当前全局主干的诚实区分 | DEV |
| <a id="math-L3686"></a><a id="sec-2.13.5"></a>[§2.13.5](dev.md#sec-2.13.5) | Hybrid 的条件最优性 + 可行性结论 | DEV |
| <a id="math-L3695"></a><a id="sec-2.13.6"></a>[§2.13.6](dev.md#sec-2.13.6) | Lean 门禁表 | DEV |
| <a id="sec-2.14"></a>[§2.14](dev.md#sec-2.14) | 动态关系场：低秩乘性门控关系算子 | DEV |
| <a id="sec-2.14.1"></a>[§2.14.1](dev.md#sec-2.14.1) | 问题、非目标与最小对象 | DEV |
| <a id="sec-2.14.2"></a>[§2.14.2](dev.md#sec-2.14.2) | 置换、有效位与空集合契约 | DEV |
| <a id="sec-2.14.3"></a>[§2.14.3](dev.md#sec-2.14.3) | 幅度界与源扰动界 | DEV |
| <a id="sec-2.14.4"></a>[§2.14.4](dev.md#sec-2.14.4) | 阻尼迭代的收缩边界 | DEV |
| <a id="sec-2.14.5"></a>[§2.14.5](dev.md#sec-2.14.5) | 非单射与梯度可达性边界 | DEV |
| <a id="sec-2.14.6"></a>[§2.14.6](dev.md#sec-2.14.6) | 复杂度、参数与 GPU 路径 | DEV |
| <a id="sec-2.14.7"></a>[§2.14.7](dev.md#sec-2.14.7) | 与更简单构造的比较 | DEV |
| <a id="sec-2.14.8"></a>[§2.14.8](dev.md#sec-2.14.8) | Lean 证据与未形式化部分 | DEV |
| <a id="sec-2.14.9"></a>[§2.14.9](dev.md#sec-2.14.9) | 最小验证与否决条件 | DEV |
| <a id="sec-2.15"></a>[§2.15](dev.md#sec-2.15) | 任意模态的通用 Z-Core：可学习 set reader、版本记忆与 O(K) 扩展 | DEV |
| <a id="sec-2.15.1"></a>[§2.15.1](dev.md#sec-2.15.1) | 问题、对象与非目标 | DEV |
| <a id="sec-2.15.2"></a>[§2.15.2](dev.md#sec-2.15.2) | 单一共享 set reader 与类型化控制 | DEV |
| <a id="sec-2.15.3"></a>[§2.15.3](dev.md#sec-2.15.3) | 可学习性与不可辨识边界 | DEV |
| <a id="sec-2.15.4"></a>[§2.15.4](dev.md#sec-2.15.4) | O(K) 是模块数，不是免除读取算力 | DEV |
| <a id="sec-2.15.5"></a>[§2.15.5](dev.md#sec-2.15.5) | 小 batch、恢复、三档代价与替代构造 | DEV |
| <a id="sec-2.15.6"></a>[§2.15.6](dev.md#sec-2.15.6) | Lean 证据与下一步门禁 | DEV |
| <a id="sec-2.15.7"></a>[§2.15.7](dev.md#sec-2.15.7) | 数学审查：接口可行不等于语义对齐 | DEV |
| <a id="sec-2.15.8"></a>[§2.15.8](dev.md#sec-2.15.8) | 新源不稀释旧通路：路由与零初始化 Adapter 建议 | DEV |
| <a id="sec-2.15.9"></a>[§2.15.9](dev.md#sec-2.15.9) | 自适应变长槽位投影：保留 token、可变有效槽位与覆盖回退 | DEV |
| <a id="math-L3708"></a><a id="sec-3"></a>[§3](dev.md#sec-3) | 文本 head 行空间可学习的参数化 | 混合 |
| <a id="math-L3710"></a><a id="sec-3.1"></a>[§3.1](active.md#sec-3.1) | 从共享性假设到硬对齐 | 现行 |
| <a id="math-L3714"></a><a id="sec-3.2"></a>[§3.2](active.md#sec-3.2) | 编译器/解释器与交叉掩码（plan P6） | 现行 |
| <a id="math-L3758"></a><a id="sec-3.3"></a>[§3.3](archive.md#sec-3.3) | 互补压缩与多模态 codec（plan P7） | 归档 |
| <a id="math-L3780"></a><a id="sec-3.4"></a>[§3.4](active.md#sec-3.4) | 多模态硬对齐的训练策略（PAC） | 现行 |
| <a id="math-L3833"></a><a id="sec-3.4.1"></a>[§3.4.1](archive.md#sec-3.4.1) | 与当前实现的偏离（文档审计） | 归档 |
| <a id="sec-3.4.2-c50"></a>[§3.4.2 C50](active.md#sec-3.4.2-c50) | 损失观测 parts 与实际 loss_contrib 的口径、按目标模态的 PAC 门控、CF 单次门控归因及 ZU 组装 | 现行 |
| <a id="math-L3844"></a><a id="sec-3.4.2"></a>[§3.4.2](active.md#sec-3.4.2) | 平稳性门控的多阶段课程（Stationarity-Gated Curriculum） | 现行 |
| <a id="math-L3931"></a><a id="sec-3.5"></a>[§3.5](dev.md#sec-3.5) | 描述与推理：隐含模式 $h$（plan P5） | DEV |
| <a id="math-L3955"></a><a id="sec-3.6"></a>[§3.6](dev.md#sec-3.6) | 预测-校正闭环观测器（plan P8） | DEV |
| <a id="math-L3992"></a><a id="sec-3.7"></a>[§3.7](active.md#sec-3.7) | 文字的时间性与情态：表征空间的可容纳边界 | 混合 |
| <a id="math-L4086"></a><a id="sec-3.7.1"></a>[§3.7.1](dev.md#sec-3.7.1) | 与 Loop Transformer / DEQ 的关系（参考） | DEV |
| <a id="math-L4135"></a><a id="sec-3.7.2"></a>[§3.7.2](dev.md#sec-3.7.2) | 可解释最短流的算法族 | DEV |
| <a id="math-L4149"></a><a id="sec-3.7.3"></a>[§3.7.3](active.md#sec-3.7.3) | 并行扫描收缩算子（PSCO）：算子迭代的 GPU 加速（备选） | 现行 |
| <a id="math-L4312"></a><a id="sec-3.7.4"></a>[§3.7.4](active.md#sec-3.7.4) | 选择性扫描（mamba_ssm）后端的谱夹层契约：连续 SSM → ZOH 离散化 | 现行 |
| <a id="math-L4361"></a><a id="sec-3.8"></a>[§3.8](active.md#sec-3.8) | 重建作为预测的特例：统一预测框架 | 现行 |
| <a id="math-L4416"></a><a id="sec-3.9"></a>[§3.9](active.md#sec-3.9) | 算子谱系：重建到生成的统一 | 现行 |
| <a id="math-L4462"></a><a id="sec-3.10"></a>[§3.10](dev.md#sec-3.10) | 替代结构：Looped Z-Reasoner——把「Z 内 N 步算子复合 / 解码流」折叠为权重共享的不动点回环 | DEV |
| <a id="math-L4473"></a><a id="sec-3.10.1"></a>[§3.10.1](dev.md#sec-3.10.1) | 定义 | DEV |
| <a id="math-L4506"></a><a id="sec-3.10.2"></a>[§3.10.2](dev.md#sec-3.10.2) | 线性化骨架与收敛（DEQ 极限） | DEV |
| <a id="math-L4518"></a><a id="sec-3.10.3"></a>[§3.10.3](dev.md#sec-3.10.3) | 收益与代价：参数 / 算力 / 串行深度 / 显存 / 表达力 / 优化 | DEV |
| <a id="math-L4539"></a><a id="sec-3.10.4"></a>[§3.10.4](dev.md#sec-3.10.4) | 主要代价：梯度衰减、收缩约束与状态依赖非自治性 | DEV |
| <a id="math-L4565"></a><a id="sec-3.10.5"></a>[§3.10.5](dev.md#sec-3.10.5) | 表达力包含的精细版：回环 $=$ 各步取自 $\operatorname{im}\Psi$ 的前馈 | DEV |
| <a id="math-L4581"></a><a id="sec-3.10.6"></a>[§3.10.6](dev.md#sec-3.10.6) | 契约核对（对照 AGENTS 规则与 math.md 既有前提） | DEV |
| <a id="math-L4594"></a><a id="sec-3.10.7"></a>[§3.10.7](dev.md#sec-3.10.7) | Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理） | DEV |
| <a id="math-L4611"></a><a id="sec-3.11"></a>[§3.11](dev.md#sec-3.11) | 时间分层与慢/快谱分离（借鉴 H-JEPA） | DEV |
| <a id="math-L4615"></a><a id="sec-3.11.1"></a>[§3.11.1](dev.md#sec-3.11.1) | Q1：可预测性判据的数学地位——收缩谱上的慢/快分离 | DEV |
| <a id="math-L4626"></a><a id="sec-3.11.2"></a>[§3.11.2](dev.md#sec-3.11.2) | Q2：框架是否已隐含时间分层——关联扫描的跨步前缀 | DEV |
| <a id="math-L4634"></a><a id="sec-3.11.3"></a>[§3.11.3](dev.md#sec-3.11.3) | 更优方案：谱时间分层（Spectral Timescale Hierarchy, STH） | DEV |
| <a id="math-L4647"></a><a id="sec-3.11.4"></a>[§3.11.4](dev.md#sec-3.11.4) | 更深入的推导：不动点的跨步不变性 | DEV |
| <a id="math-L4667"></a><a id="sec-3.11.5"></a>[§3.11.5](dev.md#sec-3.11.5) | 最优 stride 的闭式与速率-分辨率权衡 | DEV |
| <a id="math-L4702"></a><a id="sec-3.12"></a>[§3.12](dev.md#sec-3.12) | Z 空间的隐式时间轴（序列输入注入，非时间分层方案） | DEV |
| <a id="math-L4706"></a><a id="sec-3.12.1"></a>[§3.12.1](dev.md#sec-3.12.1) | 负结果：自治收缩只给「深度」，不给「时间」 | DEV |
| <a id="math-L4712"></a><a id="sec-3.12.2"></a>[§3.12.2](dev.md#sec-3.12.2) | 机制：序列输入注入（把「固定输入」推广为「逐帧输入」） | DEV |
| <a id="math-L4728"></a><a id="sec-3.12.3"></a>[§3.12.3](dev.md#sec-3.12.3) | 机制性质（GPU 友善 + 反塌缩） | DEV |
| <a id="math-L4734"></a><a id="sec-3.12.4"></a>[§3.12.4](dev.md#sec-3.12.4) | 对本框架的意义与边界 | DEV |
| <a id="math-L4744"></a><a id="sec-3.13"></a>[§3.13](dev.md#sec-3.13) | 融合方案：单 Z 骨架上的「慢特征保护 + 快特征自反馈」（§3.11 × §3.12 取舍） | DEV |
| <a id="math-L4748"></a><a id="sec-3.13.1"></a>[§3.13.1](dev.md#sec-3.13.1) | 语义约定：慢 = 时间不变，快 = 时间相关 | DEV |
| <a id="math-L4755"></a><a id="sec-3.13.2"></a>[§3.13.2](dev.md#sec-3.13.2) | 机制一：慢特征保护（谱正则，抬升长程记忆下界） | DEV |
| <a id="math-L4765"></a><a id="sec-3.13.3"></a>[§3.13.3](dev.md#sec-3.13.3) | 机制二：快特征门控自反馈（修正短期、放过长期） | DEV |
| <a id="math-L4774"></a><a id="sec-3.13.4"></a>[§3.13.4](dev.md#sec-3.13.4) | 融合的正确性（对照框架契约） | DEV |
| <a id="math-L4781"></a><a id="sec-3.13.5"></a>[§3.13.5](dev.md#sec-3.13.5) | 边界（诚实） | DEV |
| <a id="math-L4789"></a><a id="sec-3.14"></a>[§3.14](dev.md#sec-3.14) | ZHierarchy：全 Z 逐维软门控（机制二的推广） | DEV |
| <a id="math-L4793"></a><a id="sec-3.14.1"></a>[§3.14.1](dev.md#sec-3.14.1) | 数学形式：对角门控 diag(p) | DEV |
| <a id="math-L4803"></a><a id="sec-3.14.2"></a>[§3.14.2](dev.md#sec-3.14.2) | GPU 友善 | DEV |
| <a id="math-L4809"></a><a id="sec-3.14.3"></a>[§3.14.3](dev.md#sec-3.14.3) | 逐维性质 | DEV |
| <a id="math-L4814"></a><a id="sec-3.14.4"></a>[§3.14.4](dev.md#sec-3.14.4) | 优缺点 | DEV |
| <a id="math-L4830"></a><a id="sec-3.14.5"></a>[§3.14.5](dev.md#sec-3.14.5) | 边界（诚实） | DEV |
| <a id="math-L4835"></a><a id="sec-3.14.6"></a>[§3.14.6](dev.md#sec-3.14.6) | 与现行架构其它数学原理的冲突检查 | DEV |
| <a id="math-L4857"></a><a id="sec-3.15"></a>[§3.15](dev.md#sec-3.15) | 离散算子：Z 空间的算子支持离散变换吗 | 混合 |
| <a id="math-L4861"></a><a id="sec-3.15.1"></a>[§3.15.1](dev.md#sec-3.15.1) | 先消歧：「离散算子」是三种不同的东西 | DEV |
| <a id="math-L4871"></a><a id="sec-3.15.2"></a>[§3.15.2](archive.md#sec-3.15.2) | Kind 1 = 量化，被硬约束精确禁止 | 归档 |
| <a id="math-L4881"></a><a id="sec-3.15.3"></a>[§3.15.3](dev.md#sec-3.15.3) | Kind 2 = 模式开关：离散在控制，连续在值 | DEV |
| <a id="math-L4905"></a><a id="sec-3.15.4"></a>[§3.15.4](dev.md#sec-3.15.4) | Kind 3 = 软离散松弛：安全上匝道 | DEV |
| <a id="math-L4915"></a><a id="sec-3.15.5"></a>[§3.15.5](archive.md#sec-3.15.5) | 边界（诚实）：硬开关破坏全局收缩 | 归档 |
| <a id="math-L4923"></a><a id="sec-3.15.6"></a>[§3.15.6](dev.md#sec-3.15.6) | 契约核对（对照 AGENTS 规则与 math.md 既有前提） | DEV |
| <a id="math-L4933"></a><a id="sec-3.15.7"></a>[§3.15.7](dev.md#sec-3.15.7) | 结论 | DEV |
| <a id="math-L4946"></a><a id="sec-3.16"></a>[§3.16](dev.md#sec-3.16) | 液态时间常数：把 LNN 连续时间动力学注入 Z 隐式时间轴的瞬态段 | 混合 |
| <a id="math-L4950"></a><a id="sec-3.16.1"></a>[§3.16.1](dev.md#sec-3.16.1) | 动机与问题 | DEV |
| <a id="math-L4966"></a><a id="sec-3.16.2"></a>[§3.16.2](dev.md#sec-3.16.2) | 连续 → 离散桥接：离散化自动落在 $(0,1)$ | DEV |
| <a id="math-L4974"></a><a id="sec-3.16.3"></a>[§3.16.3](dev.md#sec-3.16.3) | 变系数递推闭式（推广 §3.12） | DEV |
| <a id="math-L4988"></a><a id="sec-3.16.4"></a>[§3.16.4](dev.md#sec-3.16.4) | 逐点上界 ⇒ 前缀积 → 0（收敛方向 ✅） | DEV |
| <a id="math-L4998"></a><a id="sec-3.16.5"></a>[§3.16.5](dev.md#sec-3.16.5) | 逐点下界 ⇒ 单步单射（反塌缩方向 ✅） | DEV |
| <a id="math-L5006"></a><a id="sec-3.16.6"></a>[§3.16.6](archive.md#sec-3.16.6) | 诚实边界：状态依赖 $\lambda_t(Z)$ 破坏结合律扫描（死胡同标注） | 归档 |
| <a id="math-L5016"></a><a id="sec-3.16.7"></a>[§3.16.7](dev.md#sec-3.16.7) | 非线性 Lipschitz 界（残差 MLP 情形） | DEV |
| <a id="math-L5033"></a><a id="sec-3.16.8"></a>[§3.16.8](dev.md#sec-3.16.8) | 混合架构良定：液态瞬态段 ∘ 恒定 $M$ 渐近段仍收缩 | DEV |
| <a id="math-L5041"></a><a id="sec-3.16.9"></a>[§3.16.9](dev.md#sec-3.16.9) | 契约核对（对照 AGENTS 规则与 math.md 既有前提） | DEV |
| <a id="math-L5049"></a><a id="sec-3.16.10"></a>[§3.16.10](dev.md#sec-3.16.10) | 结论与可行边界 | DEV |
| <a id="math-L5049-excluded"></a><a id="sec-3.16.10-excluded"></a>[§3.16.10-X](archive.md#sec-3.16.10-excluded) | -X 已排除方向：状态依赖扫描、CfC 主干与连续时间提速 | 归档 |
| <a id="sec-3.16.11"></a>[§3.16.11](dev.md#sec-3.16.11) | 观测时间条件化的时变 PSCO：段拼接、初值遗忘、扰动/移动不动点跟踪与无共同不动点 | DEV |
| <a id="sec-3.16.12"></a>[§3.16.12](dev.md#sec-3.16.12) | 一般向量/矩阵时变 PSCO 与无限输入轨迹：有序乘积、共同度量和收敛条件 | DEV |
| <a id="sec-3.16.13"></a>[§3.16.13](dev.md#sec-3.16.13) | decoder–encoder 自反馈闭环：初步小增益、外部现实误差与时延框架 | DEV |
| <a id="sec-3.16.14"></a>[§3.16.14](dev.md#sec-3.16.14) | JSR、共同 \(S\) 度量与一般向量移动目标：从逐点稳定到切换族稳定 | DEV |
| <a id="sec-3.16.15"></a>[§3.16.15](dev.md#sec-3.16.15) | 真实网络 Lipschitz 标定：严格逐层上界、局部经验估计与 C0 实测 | DEV |
| <a id="sec-3.16.16"></a>[§3.16.16](dev.md#sec-3.16.16) | 随机、时滞闭环与现实误差：条件矩、历史增广和可观测缺口模型 | DEV |
| <a id="sec-3.17"></a>[§3.17](dev.md#sec-3.17) | 动作条件 Z-Core 与内外反馈：有限时域、误差、切换有界性和决策边界 | DEV |
| <a id="sec-3.17.1"></a>[§3.17.1](dev.md#sec-3.17.1) | 动作接口与职责 | DEV |
| <a id="sec-3.17.2"></a>[§3.17.2](dev.md#sec-3.17.2) | 固定条件：唯一不动点、误差与动作敏感性 | DEV |
| <a id="sec-3.17.3"></a>[§3.17.3](dev.md#sec-3.17.3) | 动作序列、切换与外部扰动 | DEV |
| <a id="sec-3.17.4"></a>[§3.17.4](dev.md#sec-3.17.4) | 内部重编码与外部硬反馈必须分开 | DEV |
| <a id="sec-3.17.5"></a>[§3.17.5](dev.md#sec-3.17.5) | 解码误差与离散决策 | DEV |
| <a id="sec-3.17.6"></a>[§3.17.6](dev.md#sec-3.17.6) | 小 batch、GPU、恢复与验证边界 | DEV |
| <a id="sec-3.17.7"></a>[§3.17.7](dev.md#sec-3.17.7) | Lean 证据 | DEV |
| <a id="sec-3.18"></a>[§3.18](dev.md#sec-3.18) | 多 caption + 图像 crop 的 good-view 目标 | DEV |
| <a id="sec-3.19"></a>[§3.19](dev.md#sec-3.19) | 跨模态生成作为训练信号：先验分解、方差自由与反事实排除 | DEV |
| <a id="sec-3.19.1"></a>[§3.19.1](dev.md#sec-3.19.1) | 动机：生成目标的问题不在形式，而在验收指标 | DEV |
| <a id="sec-3.19.2"></a>[§3.19.2](dev.md#sec-3.19.2) | 形式化与命题 | DEV |
| <a id="sec-3.19.3"></a>[§3.19.3](dev.md#sec-3.19.3) | 目标形式与本实现的映射 | DEV |
| <a id="sec-3.19.4"></a>[§3.19.4](dev.md#sec-3.19.4) | 边界（诚实） | DEV |
| <a id="sec-3.19.5"></a>[§3.19.5](dev.md#sec-3.19.5) | Lean 证据 | DEV |
| <a id="sec-3.19.6"></a>[§3.19.6](dev.md#sec-3.19.6) | 验收顺序与停止条件 | DEV |
| <a id="sec-3.19.7"></a>[§3.19.7](dev.md#sec-3.19.7) | 冻结稠密目标的生成：源无关零解被排除、子空间地板与等距传递 | DEV |
| <a id="sec-3.19.8"></a>[§3.19.8](dev.md#sec-3.19.8) | 双侧冻结教师几何：token + pooled 的等距蒸馏 | DEV |
| <a id="sec-3.19.8.3"></a>[§3.19.8.3](dev.md#sec-3.19.8.3) | 读数 ceiling：为什么 G3/G4 的分母必须是教师「同读出」 | DEV |
| <a id="sec-3.19.8.4"></a>[§3.19.8.4](dev.md#sec-3.19.8.4) | DC/AC 分解：token 项对样本均值是径向的 | DEV |
| <a id="sec-3.19.8.5"></a>[§3.19.8.5](dev.md#sec-3.19.8.5) | 池化目标的共模主导与去中心条件数 | DEV |
| <a id="sec-3.19.8.6"></a>[§3.19.8.6](dev.md#sec-3.19.8.6) | 行均值读出的可辨识性与秩上界：为什么需要显式语义槽位 | DEV |
| <a id="sec-3.19.8.7"></a>[§3.19.8.7](dev.md#sec-3.19.8.7) | 读出层级：固定均值 / 可学习线性 / 注意力槽位 | DEV |
| <a id="sec-3.19.8.8"></a>[§3.19.8.8](dev.md#sec-3.19.8.8) | 对称中心化的实现边界：逐坐标均值与标量广播 | DEV |
| <a id="sec-3.19.8.9"></a>[§3.19.8.9](dev.md#sec-3.19.8.9) | 共享属性帧与区域语义：“文本→一组 Z 坐标”的可证形式 | DEV |
| <a id="sec-3.19.8.10"></a>[§3.19.8.10](dev.md#sec-3.19.8.10) | B=1 下的属性项：类均值代理与塌缩风险边界 | DEV |
| <a id="sec-3.19.8.11"></a>[§3.19.8.11](dev.md#sec-3.19.8.11) | 属性约束的闭式读出校准：增广最小二乘与不可兼得界 | DEV |
| <a id="sec-3.19.8.13"></a>[§3.19.8.13](dev.md#sec-3.19.8.13) | 分模态 ridge 可迁移不等于共同 Z 坐标对齐：读出的非交换性与直接检索口径 | DEV |
| <a id="sec-3.19.8.12"></a>[§3.19.8.12](dev.md#sec-3.19.8.12) | 事后线性读出为何整体无效（S17）与均值读出的集合盲区（S18） | DEV |
| <a id="sec-3.19.8.15"></a>[§3.19.8.15](dev.md#sec-3.19.8.15) | 像素锚定的 patch 级属性目标：把“文本→一组 Z 坐标”写成 B=1 可算的形式 | DEV |
| <a id="sec-3.19.8.16"></a>[§3.19.8.16](dev.md#sec-3.19.8.16) | 共享读出的最小二乘几何：可比较的是同一目标函数的残差（S21，2026-12-15 二次更正） | DEV |
| <a id="sec-3.19.8.17"></a>[§3.19.8.17](dev.md#sec-3.19.8.17) | 码空间跨模态 InfoNCE 与滞后键：B=1 下的对齐目标 | DEV |
| <a id="sec-3.19.8.18"></a>[§3.19.8.18](dev.md#sec-3.19.8.18) | 两段式 token 权重课程：它到底改了什么 | DEV |
| <a id="sec-3.19.8.19"></a>[§3.19.8.19](dev.md#sec-3.19.8.19) | 组值语义：文本作为**一组** Z 坐标，及其质心性质 | DEV |
| <a id="sec-3.19.8.20"></a>[§3.19.8.20](archive.md#sec-3.19.8.20) | DC 成对中点残差：AC 不变量、事后配对信号与停止实施 | 归档 |
| <a id="sec-3.19.8.21"></a>[§3.19.8.21](dev.md#sec-3.19.8.21) | 互补颜色目标对：相同全 mask query 下的无源 CE 下界与数据审计 | DEV |
| <a id="sec-3.19.8.22"></a>[§3.19.8.22](dev.md#sec-3.19.8.22) | 受控 K 因子同 query 生成门：无源 CE 下界、多正例语义与可辨识边界 | DEV |
| <a id="sec-3.19.10"></a>[§3.19.10](dev.md#sec-3.19.10) | frontend→Z 零初始化残差旁路 | DEV |
| <a id="sec-3.19.9"></a>[§3.19.9](dev.md#sec-3.19.9) | 位置均值场捷径与源必要性残差任务 | DEV |
| <a id="sec-3.20"></a>[§3.20](dev.md#sec-3.20) | 训练顺序与幂等对齐：重建 / 生成的有序组合 | DEV |
| <a id="sec-3.20.1"></a>[§3.20.1](dev.md#sec-3.20.1) | 问题：两种训练模式如何排序 | DEV |
| <a id="sec-3.20.2"></a>[§3.20.2](dev.md#sec-3.20.2) | 命题 A：对齐是幂等投影，不是往返恒等 | DEV |
| <a id="sec-3.20.3"></a>[§3.20.3](dev.md#sec-3.20.3) | 命题 B：顺序由可辨识性决定 | DEV |
| <a id="sec-3.20.4"></a>[§3.20.4](dev.md#sec-3.20.4) | 三个退化吸引子与对应的护栏 | DEV |
| <a id="sec-3.20.5"></a>[§3.20.5](dev.md#sec-3.20.5) | 与现有开关的映射（不新增机制） | DEV |
| <a id="sec-3.20.6"></a>[§3.20.6](dev.md#sec-3.20.6) | 可检验推论 | DEV |
| <a id="sec-3.20.7"></a>[§3.20.7](dev.md#sec-3.20.7) | 验收顺序与停止条件 | DEV |
| <a id="sec-3.20.8"></a>[§3.20.8](dev.md#sec-3.20.8) | 重建 × 反塌缩为何不构成对齐约束：联合零集与 query 泄漏 | DEV |
| <a id="sec-3.21"></a>[§3.21](dev.md#sec-3.21) | 源条件残差生成：冻结基座 + 正对照标定的残差 | DEV |
| <a id="sec-3.21.1"></a>[§3.21.1](dev.md#sec-3.21.1) | 动机：C300 探针的三个数与一个结构判断 | DEV |
| <a id="sec-3.21.2"></a>[§3.21.2](dev.md#sec-3.21.2) | 形式化与命题 | DEV |
| <a id="sec-3.21.3"></a>[§3.21.3](dev.md#sec-3.21.3) | 目标形式与本实现的映射 | DEV |
| <a id="sec-3.21.4"></a>[§3.21.4](dev.md#sec-3.21.4) | 只读 Gate 0 | DEV |
| <a id="sec-3.21.5"></a>[§3.21.5](dev.md#sec-3.21.5) | 验收顺序与停止条件 | DEV |
| <a id="sec-3.21.6"></a>[§3.21.6](dev.md#sec-3.21.6) | 边界（诚实） | DEV |
| <a id="sec-3.21.7"></a>[§3.21.7](dev.md#sec-3.21.7) | Lean 证据 | DEV |
| <a id="sec-3.21.8"></a>[§3.21.8](dev.md#sec-3.21.8) | Gate 0 实测结果 | DEV |
| <a id="sec-3.22"></a>[§3.22](dev.md#sec-3.22) | 验证器搜索的条件生成：低秩残差的 best-of-K 蒸馏 | DEV |
| <a id="sec-3.22.1"></a>[§3.22.1](dev.md#sec-3.22.1) | 动机：Gate 0 的两个结论 | DEV |
| <a id="sec-3.22.2"></a>[§3.22.2](dev.md#sec-3.22.2) | 形式化与命题 | DEV |
| <a id="sec-3.22.3"></a>[§3.22.3](dev.md#sec-3.22.3) | 目标形式与本实现的映射 | DEV |
| <a id="sec-3.22.4"></a>[§3.22.4](dev.md#sec-3.22.4) | 只读 Gate 0′（oracle 搜索） | DEV |
| <a id="sec-3.22.5"></a>[§3.22.5](dev.md#sec-3.22.5) | Gate 1 短训与验收 | DEV |
| <a id="sec-3.22.6"></a>[§3.22.6](dev.md#sec-3.22.6) | 边界（诚实） | DEV |
| <a id="sec-3.22.7"></a>[§3.22.7](dev.md#sec-3.22.7) | Lean 证据 | DEV |
| <a id="sec-3.22.8"></a>[§3.22.8](dev.md#sec-3.22.8) | Gate 0′ 实测结果 | DEV |
| <a id="sec-3.23"></a>[§3.23](dev.md#sec-3.23) | 非局部生成候选的验证器选择：流拒绝采样蒸馏 | DEV |
| <a id="sec-3.23.1"></a>[§3.23.1](dev.md#sec-3.23.1) | 动机：Gate 0′ 的零候选展布 | DEV |
| <a id="sec-3.23.2"></a>[§3.23.2](dev.md#sec-3.23.2) | 形式化与命题 | DEV |
| <a id="sec-3.23.3"></a>[§3.23.3](dev.md#sec-3.23.3) | 目标形式与本实现的映射 | DEV |
| <a id="sec-3.23.4"></a>[§3.23.4](dev.md#sec-3.23.4) | 只读 Gate 0″ | DEV |
| <a id="sec-3.23.5"></a>[§3.23.5](dev.md#sec-3.23.5) | Gate 1 短训与验收 | DEV |
| <a id="sec-3.23.6"></a>[§3.23.6](dev.md#sec-3.23.6) | 边界（诚实） | DEV |
| <a id="sec-3.23.7"></a>[§3.23.7](dev.md#sec-3.23.7) | Lean 证据 | DEV |
| <a id="sec-3.23.8"></a>[§3.23.8](dev.md#sec-3.23.8) | Gate 0″ 实测结果 | DEV |
| <a id="sec-3.24"></a>[§3.24](dev.md#sec-3.24) | 条件路径的居中-投影-门控编码 | DEV |
| <a id="sec-3.24.1"></a>[§3.24.1](dev.md#sec-3.24.1) | 诊断：条件被公共模态占满 | DEV |
| <a id="sec-3.24.2"></a>[§3.24.2](dev.md#sec-3.24.2) | 方案 | DEV |
| <a id="sec-3.24.3"></a>[§3.24.3](dev.md#sec-3.24.3) | 命题 | DEV |
| <a id="sec-3.24.4"></a>[§3.24.4](dev.md#sec-3.24.4) | 只读 Gate 0‴（中心化线性残差） | DEV |
| <a id="sec-3.24.5"></a>[§3.24.5](dev.md#sec-3.24.5) | Gate 1 短训与验收 | DEV |
| <a id="sec-3.24.6"></a>[§3.24.6](dev.md#sec-3.24.6) | 边界（诚实） | DEV |
| <a id="sec-3.24.7"></a>[§3.24.7](dev.md#sec-3.24.7) | Lean 证据 | DEV |
| <a id="sec-3.24.8"></a>[§3.24.8](dev.md#sec-3.24.8) | Gate 0‴ 实测结果 | DEV |
| <a id="sec-3.25"></a>[§3.25](dev.md#sec-3.25) | 源 Z 可分特异信息审计 | DEV |
| <a id="sec-3.25.1"></a>[§3.25.1](dev.md#sec-3.25.1) | 问题与结果 | DEV |
| <a id="sec-3.25.2"></a>[§3.25.2](dev.md#sec-3.25.2) | 对设计路线的影响 | DEV |
| <a id="sec-3.26"></a>[§3.26](dev.md#sec-3.26) | 逐 token 词槽读出：Token-Slot Max Readout | DEV |
| <a id="sec-3.26.1"></a>[§3.26.1](dev.md#sec-3.26.1) | 前置验证：非线性/注意力探针 | DEV |
| <a id="sec-3.26.2"></a>[§3.26.2](dev.md#sec-3.26.2) | 设计与上界 | DEV |
| <a id="sec-3.26.3"></a>[§3.26.3](dev.md#sec-3.26.3) | 只读 Gate 0⁗ | DEV |
| <a id="sec-3.26.4"></a>[§3.26.4](dev.md#sec-3.26.4) | Gate 1 短训与验收 | DEV |
| <a id="sec-3.26.5"></a>[§3.26.5](dev.md#sec-3.26.5) | 边界 | DEV |
| <a id="sec-3.26.6"></a>[§3.26.6](dev.md#sec-3.26.6) | Lean 证据 | DEV |
| <a id="sec-3.26.7"></a>[§3.26.7](dev.md#sec-3.26.7) | Gate 0⁗ 实测结果 | DEV |
| <a id="math-L5061"></a><a id="sec-4"></a>[§4](dev.md#sec-4) | 阶段三 · 解码：表征空间 → 多模态输出 | 混合 |
| <a id="math-L5065"></a><a id="sec-4.1"></a>[§4.1](active.md#sec-4.1) | Flow Matching 潜空间生成 | 混合 |
| <a id="math-L5069"></a><a id="sec-4.1.1"></a>[§4.1.1](active.md#sec-4.1.1) | 概率路径与线性（OT）插值 | 现行 |
| <a id="math-L5077"></a><a id="sec-4.1.2"></a>[§4.1.2](active.md#sec-4.1.2) | 速度场与回归目标 | 现行 |
| <a id="math-L5089"></a><a id="sec-4.1.3"></a>[§4.1.3](active.md#sec-4.1.3) | 时间嵌入 | 现行 |
| <a id="math-L5097"></a><a id="sec-4.1.4"></a>[§4.1.4](active.md#sec-4.1.4) | Euler 采样：从噪声积分到潜变量 | 现行 |
| <a id="math-L5109"></a><a id="sec-4.1.5"></a>[§4.1.5](dev.md#sec-4.1.5) | 曲率与直线性：CoT 潜流的最短路径 | DEV |
| <a id="math-L5156"></a><a id="sec-4.1.6"></a>[§4.1.6](dev.md#sec-4.1.6) | 黎曼流匹配（Riemannian Flow Matching）备选：数学意义与 GPU 友好性 | DEV |
| <a id="math-L5181"></a><a id="sec-4.1.7"></a>[§4.1.7](active.md#sec-4.1.7) | 黎曼流匹配的 GPU 友好近似（retraction-based） | 现行 |
| <a id="math-L5238"></a><a id="sec-4.1.8"></a>[§4.1.8](dev.md#sec-4.1.8) | 反向合成（自举）：用模型自身轨迹 + 硬反馈过滤生成训练数据 | DEV |
| C165（§4.1.9；[报告](../experiments/2026-12-10_c165-image-flow-validation/README.md)） | 图像 flow 256图 adapter-only 100步 B1/g4；固定 t 两窗评价、噪声/own-other/Euler… | 阴性 |
| <a id="sec-4.1.9"></a>[§4.1.9](active.md#sec-4.1.9) | 图像 patch 条件 flow decoder | 现行 |
| <a id="sec-4.1.10"></a>[§4.1.10](dev.md#sec-4.1.10) | 两套几何与步数预算：P1 纤维平坦性、P2 容量守恒 | DEV |
| <a id="sec-4.1.11"></a>[§4.1.11](dev.md#sec-4.1.11) | 对齐给出的是商结构，不是度量 | DEV |
| <a id="sec-4.1.12"></a>[§4.1.12](dev.md#sec-4.1.12) | Looped Z-Flow：Flow 速度场的深度回环、逐步读出与双时间轴 | DEV |
| <a id="sec-4.1.13"></a>[§4.1.13](dev.md#sec-4.1.13) | system 0/1/2 作为 z 轨迹预算：深度、目标偏差、度量与选择的不可替代分解 | DEV |
| <a id="math-L5265"></a><a id="sec-4.2"></a>[§4.2](active.md#sec-4.2) | 与本模型实现的对齐 | 现行 |
| <a id="math-L5350"></a><a id="sec-4.3"></a>[§4.3](dev.md#sec-4.3) | GPU 并行实现：离散瓶颈与条件后验 | DEV |
| <a id="math-L5432"></a><a id="sec-4.4"></a>[§4.4](dev.md#sec-4.4) | 噪声作为熵源：为什么后验采样必须从噪声出发 | DEV |
| <a id="math-L5472"></a><a id="sec-4.5"></a>[§4.5](dev.md#sec-4.5) | 关系 vs 通路的计算复杂度分离 | DEV |
| <a id="math-L5484"></a><a id="sec-4.6"></a>[§4.6](dev.md#sec-4.6) | 一致性约束：后验采样不漂出纤维（plan P1） | DEV |
| <a id="math-L5498"></a><a id="sec-5"></a>[§5](dev.md#sec-5) | 阶段四 · 自反馈修正：闭环校正 | DEV |
| <a id="math-L5526"></a><a id="sec-6"></a>[§6](dev.md#sec-6) | 落到本模型的可检验推论与实验 | DEV |
| <a id="math-L5539"></a><a id="sec-7"></a>[§7](active.md#sec-7) | 参考文献 | 现行 |
| <a id="math-L5559"></a><a id="sec-8"></a>[§8](archive.md#sec-8) | 附录 · 跨模态 ρ 融合：从「模态内私有丢/留」到「跨模态联合选材」（可行性分析，规划级） | 归档 |
| <a id="math-L5565"></a><a id="sec-8.1"></a>[§8.1](archive.md#sec-8.1) | 问题重述与 §2.6 的既有结论 | 归档 |
| <a id="math-L5582"></a><a id="sec-8.2"></a>[§8.2](archive.md#sec-8.2) | 信息论根基：共同原因 $W$ 与条件独立 | 归档 |
| <a id="math-L5594"></a><a id="sec-8.3"></a>[§8.3](archive.md#sec-8.3) | 冗余 vs 互补：PID 分解与「机器人先验」 | 归档 |
| <a id="math-L5612"></a><a id="sec-8.4"></a>[§8.4](archive.md#sec-8.4) | 跨模态 $\rho$ 的单调占优（可行性定理） | 归档 |
| <a id="math-L5637"></a><a id="sec-8.5"></a>[§8.5](archive.md#sec-8.5) | 关键难点 1：决策可跨模态，存储/前端不可简单合并 | 归档 |
| <a id="math-L5652"></a><a id="sec-8.6"></a>[§8.6](archive.md#sec-8.6) | 关键难点 2：跨模态 $\rho$ 的「模态饥饿」——新的塌缩模式 | 归档 |
| <a id="math-L5670"></a><a id="sec-8.7"></a>[§8.7](archive.md#sec-8.7) | 规模缩减到底省在哪 | 归档 |
| <a id="math-L5682"></a><a id="sec-8.8"></a>[§8.8](archive.md#sec-8.8) | 前提核对（对照 math.md 既有契约） | 归档 |
| <a id="math-L5691"></a><a id="sec-8.9"></a>[§8.9](archive.md#sec-8.9) | 结论与落地判据 | 归档 |
| <a id="sec-2.2.261"></a>[§2.2.261](dev.md#sec-2.2.261) | 可预测性目标与 pair margin 的度量边界：点对点目标同纤维 margin=0 与架构“不可预测语义去除”一致；pair margin 不是可预测-only Z 的有效门；需用条件期望/held-out KRR 可预测性探针；C799/C801 旧裁决保留但需重新解释；C803/C804 `predictable_component_preserved`；C805 `c797_predictable_component_robust_preserved`；C806 `c797_predictability_gated_pass`；C807 `c807_predictability_multiseed_pass`；C808 `c797_target_consistent_two_seeds`；C809 `same_modal_edited_signal_robust_across_all_ckpts`（4 ckpt edited-token 基线，pair 编辑位 ΔCE −.105…−.174）；未实现 | DEV |
| <a id="sec-2.2.262"></a>[§2.2.262](archive.md#sec-2.2.262) | 可预测性分级 fiber 联合/分布几何目标**推导大纲**：三候选 PG-JS（q 加权联合分数回归）/PG-FCL（同图多 caption fiber 内教师条件分布蒸馏，K=2 单 microbatch 非平凡）/PG-DO（q 滤波非线性互依赖算子匹配）；针对 rest>64 非线性可预测成分、§2.2.260 点对点零 margin 边界与旧 PC1/2、HSIC、矩 Bank 阴性；候选专属推导/Lean/训练实现停止；2026-12-21 C813 训练前预注册的全折冻结特征探针（C749/C753、1929 valid pairs×5 seeds、512 图×5 seeds、10 折）裁决 `pg_fiber_all_candidates_negative`、`selected_candidate=null`：三候选 P0+P1 图像簇 bootstrap 信号均为正（Holm `p=.001499`、`M1_holm=true`），但 `passes_applicable_gates=false`（M1/M3 全失败；JS 另倒 M5，FCL 另倒 M4/M5，DO 另倒 M2/M4；泄漏 L：JS .565/.694、FCL .391/.391、DO .423/.423；M6 seed/跨 ckpt 一致性通过但不救回主门）。同一冻结数据与同一 fiber 构造上停止调参/加 seed/换阈值/重跑；重启大方向须引入新条件变量（编辑操作、mask/同模态上下文、未来真实动作数据）并重新数学提案、Lean、全折探针与训练前预注册；Roll-JEPA 仅方法论类比（无动作条件，不移植 rollout）；候选无关 P1/P2/P3 加权脊柱见 §2.2.263（已 Lean），PG-FCL 有限代数见 §2.2.264（已 Lean），均不构成候选目标晋级；本节保留为推导大纲与阴性停止记录 | 归档 |
| <a id="sec-2.2.263"></a>[§2.2.263](archive.md#sec-2.2.263) | 可预测性权重脊柱有限代数：q 加权联合分数对 q 线性、单坐标敏感性、q=0 时分数与平方损失对任意坐标扰动精确不变（残差中立强形式）、软权重一阶泄漏界、fiber margin 的 q 加权分解与非零见证；固定帧/对角权重/估计量在证明外/小 batch/梯度可达性边界；Lean `PredictabilityGradedJoint`（9 定理，`lake build` 过）；仅给定 q 后代数，不证 H-PG1/收敛/泛化，未实现 | 归档 |
| <a id="sec-2.2.264"></a>[§2.2.264](archive.md#sec-2.2.264) | PG-FCL fiber 条件蒸馏有限代数：KL=CE−教师熵且 KL≥0、softmax 正/≤1 与共同模平移不可辨识、K=1 平凡 CE=0（B=1 单 caption 必须旁路）、K=2 软目标闭式 CE=`log(1+e⁻ˣ)+(1−π)x`、梯度=`σ(x)−π`、匹配/均匀驻点、均匀教师梯度符号、内点软标签梯度严格有界不饱和；Lean `FiberConditionalLikelihood`（15 定理，`lake build` 过）；教师 π 与 q 构造/H-PG1/温度/聚合未证，未实现 | 归档 |
| <a id="sec-2.2.265"></a>[§2.2.265](archive.md#sec-2.2.265) | 上下文条件化 fiber 几何 DEV 提案（C813 后 Q5 第一路线，用户选定）：把无条件 p(t\|i) 改为 p(t\|i,c)，c=同模态兄弟 caption/masked 上下文；Stage-0 在 C780 两包测得图像外增量 R²：上下文对图像残差 +.122/.098（单兄弟 +.093/.072）、双向为正、加性核联合 .268/.225，朴素拼接核有尺度陷阱；候选 CG-RC/CG-FCL-C(K=2 平凡)/CG-MCE；P1–P6 候选无关 Lean 脊柱 10 定理已 build 通过；**2026-12-22 C817 权威全折探针裁决 `context_conditional_fiber_all_negative`（CG-RC/CG-FCL-C 未过 G-C2/G-C3/G-C4，Holm p_holm≈.001 不替代硬门；见 closed-directions §2.6），CG-MCE 仅 Stage B2 pending（独立协议+另批，C821/C822 不替代）**；未实现生产代码 | 归档 |
| <a id="sec-2.2.266"></a>[§2.2.266](dev.md#sec-2.2.266) | CG-MCE-M 候选专属推导：同 caption 嵌套掩码上下文条件 token 软分布蒸馏（C817 Stage A 后补齐；仅同 caption mask 分支）：学生掩码 M_S、目标 E⊆M_S、教师掩码 M_T=E（无泄漏且教师多看到 A=M_S\\E 同 caption 上下文）；复用 EMA `text_target`/`image_target` 并新增仅启用时创建的 `txt_from_img_target`/`text_decoder_target` 冻结拷贝；温度 τ_T/τ_Z 词表软 CE；M1 KL=CE−H_T 与非负匹配点、M2 逐 logit 梯度 (1/τ_Z)(p_Z−p_T) 与驻点等价 p_Z=p_T、M3 公共模平移不变、M4 B=1/g=1 定义/非零梯度条件/嵌套掩码初始化视图不对称（对称同视图 EMA 初值梯度为零）、M5 软硬梯度差 (e_y−p_T)/τ_Z 与 G-C5 退化判据、M6 嵌套条件熵仅概念动机、M7 位置聚合/空集旁路/编辑位分支推迟、M8 stop-grad/EMA/ckpt scope 不变量；Lean `MaskedTokenConditionalCE` 有限代数已 build；opt-in 默认关闭实现 + 本地 CPU B=1/g=1 冒烟；未授权权威探针/远程训练/默认开关 | DEV |
| <a id="sec-2.2.267"></a>[§2.2.267](dev.md#sec-2.2.267) | 可预测性分级条件期望目标（PGCT）：跨模态共享/同模态私有增量/不可预测残差三分量正交分解（嵌套条件期望 P⊂Q，塔性质）、连续可预测性分级权重 `q^sh/q^pr/q^r` 与白化 PSD 权重矩阵、完整目标 `Σ_m [W_sh(z−μ_sh)²+λ_p W_pr(z−μ_pr)²]`、残差中立精确零权重+软泄漏界、非线性可预测类残差单调（覆盖 rest>64）、同模态私有增量非负与退化边界（无上下文退 shared-only、全上下文退化 full-g）、与 full-g RTA/WC-RTA/C799/C813/CG-MCE 对比；候选估计器 K（冻结核/RFF 算子）/H（在线条件均值头+EMA）/T（CG-MCE-M 组合）；Lean `PredictabilityDecomposedTarget` 27 定理已 build（19022 jobs；含可靠性衰减有限维示意 + §2.2.273 线性/非线性/私有/残差 3 条）；未实现、未预注册、无默认变更 | DEV |
| <a id="sec-2.2.268"></a>[§2.2.268](dev.md#sec-2.2.268) | NFM-Z 特征维归一化 token 均值通道 + 零和残差分解 DEV 结构提案：原生 tokens \(z_i=N_d(\bar u)+(u_i-\bar u)\)，逐样本特征 LayerNorm 型均值通道（零特征均值/RMS=1；无外部帧/冻结保护/stop-grad/running buffer）；P1 特征均值·正尺度·平移不变与范数界、P2 token 均值/残差精确分解、B=1/g=1 逐样本同算子；Lean `NormalizedMeanResidual` 14 定理/引理已 build（19018 jobs）；C825 100步 G0/G1 PASS、G2 FAIL（raw semantic 近随机、G2停止）；不证优化/语义方向学习/decoder-source 收益/反塌缩/seed/GPU；未预注册新步、无默认变更 | DEV |
| <a id="sec-2.2.269"></a>[§2.2.269](archive.md#sec-2.2.269) | QCD-S 中心化 decoder 查询路径 + 原始源 Z 通路 DEV 结构提案：encoder mean–residual `z_i=m+r_i`（m 语义均值通道、∑r=0），query/self 输入 `C(z)=r` 对共同平移不变且 query 路径不看 m，source cross-attn 仍接收原始 `m+r`；P1 `tokenMean_add_const`/`tokenResidual_add_const`、P2 `tokenMean/tokenResidual_attachMean`、P3 `queryOutput_add_const/attachMean`；Lean 6 定理已 build；边界不证共享参数间接梯度/源消费平衡/pooling学习收益/反塌缩/seed；已 opt-in 实现（默认 False）+ tiny 冒烟；C827 100步 G0/G1 几何 PASS、G2 FAIL/证据不足（centered t2i +0.0156 但 raw 混合、natural/source CE 变差；ckpt 级不变性复测缺失）；停 100 步、无默认变更。C829 保留 zoc 隔离 stopgrad 移除混杂（100→200→300 预注册） | 归档 |
| <a id="sec-2.2.270"></a>[§2.2.270](archive.md#sec-2.2.270) | zoc 跨样本坐标平移与 QCD-S 复合边界：`tokenMean_sub_const`（均值平移 m→m-μ）、`queryOutput_sub_const`（query 路径不变）、`queryOutput_attachMean_gauge`（source 仍看 m-μ）；Lean 新增 3 条（共 9）；C829 保 zoc 去 stopgrad 100→200→300 递进实测 G2 FAIL（raw/centered 语义远低、natural/source CE 恶化；stop-grad 必要，QCD-S 不替代 source 路径隔离）；未转默认 | 归档 |
| <a id="sec-2.2.271"></a>[§2.2.271](dev.md#sec-2.2.271) | TGC-RTA 目标规范中心化：冻结教师目标 `g→g-μ_g`（训练期因果窗口均值，推理无输出 zoc buffer），模型权重学零跨样本均值 raw 语义坐标；Lean `centerTarget_shift_invariant`/`centerTarget_mean_zero`/`exact_fit_mean_zero`/`mseToTarget_shift_invariant` 4 条；边界不证在线均值收敛/拟合精度/反坍缩/source 健康/seed；C832 G2 FAIL 查明为 resume 漏 `--resume-data-skip` 重复数据流混淆（作废），C833 seed42 连续流（skip 0/400/800）G0/G1 PASS、G2 PASS（raw `.660/.695`、centered `.676/.703`、gap `.0117`、natural CE `5.828`、source delta `+.0727`、mean energy `.044/.031`、A1 vs A0 raw mean `+.2422`）；C834 seed44 连续流 G2 PASS（raw `.656/.707`、centered `.676/.727`、gap `.0195`、natural CE `5.818`、source delta `+.0622`）与 G3 seed 稳健性 PASS（raw mean +.0039、centered mean +.0117）；2026-12-22 起 `raw_teacher_mean_target_center` 默认 True（仅 weight>0 生效，旧 ckpt 缺字段迁移 False，生效时与 zoc 互斥，显式 0 回退 full-g）；C835 100 步消融确认 TGC 不替代 SAP 分支/stop-grad（native 与 sap_nosg 均 G2_100 FAIL） | DEV → 默认 |
| <a id="sec-2.2.272"></a>[§2.2.272](archive.md#sec-2.2.272) | PGCT 候选 K 冻结核条件均值估计器探针（C836）：两阶段跨折 RBF-KRR（共享 O + 私有 sibling context C 残差）+ D 折 q 谱；独立 cal256（脚本 SHA 冻结，与 Stage-0 val512 图像交集 0）确认 R²_sh `.0706`、R²_gain `.0724`、R²_tot `.1429`、share `.037/.049/.857`、cross `.017/.017/.023`、sum=1、q_r `.885` 均 PASS；但非线性 rest64 门 FAIL（KRR `.0718` vs linear `.0786`，差 `−.0067<+.01`）与 q_sum 容差 `.99848`（diff `.00152>.001`）FAIL；裁决 `probe_fail_nonlinear_rest64_and_qsum_floor`，按预注册停止，不进在线实现/训练、不重跑/调阈值；边界：rest>64 可预测未证非线性超出线性 ridge，sibling context 仅离线上界代理；复用 §2.2.267 Lean 24 条总体代数，无新增 Lean/生产代码/默认变更 | 归档 |
| <a id="sec-2.2.273"></a>[§2.2.273](dev.md#sec-2.2.273) | 线性残差化非线性增量分解与 C837 预注册方案：三层层嵌套投影 `V_lin(O)⊆W_sh(O)⊆W_joint(O,C)`，四分量 `μ_lin=L G`、`μ_nl=Q G-L G`、`μ_pr=R G-Q G`、`r=G-R G` 正交/Pythagoras；Lean 新增 `linear_nonlinear_residual_orthogonal`、`nonlinear_increment_on_linear_residual`、`linear_nonlinear_private_residual_pythagoras` 3 条（文件共 27 条，build 19022 jobs 通过）；C837 已在独立 holdout（val1000 rows[768,1000) 232 images×5，披露 C821 用过令牌统计；脚本 SHA 冻结单次）全门 PASS：5 折线性 ridge→非线性 KRR 残差→私有 context 残差→严格归一化 q 谱→eval；`R²_nl_gain .0350`（rest64 诊断 .0353）、`R²_pr_gain .0304`、`R²_tot .1296`、share `.118/.050/.048/.870`、cross max .0504、sum=1、q_sum max err 0、q_lin/nl/pr/r `.101/.065/.069/.765`；未实现生产代码/默认；下一步估计器有限样本界+在线 masked context 再 100 步 pilot | DEV（探针 PASS，未实现） |
| <a id="sec-2.2.274"></a>[§2.2.274](dev.md#sec-2.2.274) | 在线可用 masked-view 同模态上下文与有限样本增量增益恒等式：masked text（非 pad token 50% mask 保留≥1）与 masked image（16×16 patch 50% 置 0）冻结教师池化 `C_m`；四分量分解沿用 §2.2.273；Lean 新增 `incremental_gain_identity`（`‖y-a‖²-‖y-a-b‖²=2⟪y-a,b⟫-‖b‖²`，共 28 条，build 19022 jobs）；C838 独立 train rows[27488,28000) 512 images×5（披露学生训练流接触）实现全门 PASS：text_masked `R²_nl_gain .0373`、`R²_pr_gain .0976`（sibling 上界 .0530 的 1.84×）、`R²_tot .2422`、cross max .0593、sum=1、q_sum err 0、q_r .876；诊断 image_masked `R²_nl_gain .0495`、`R²_pr_gain .1514`、`R²_tot .3331`；未实现在线 forward/估计器/生产代码/默认；下一步实测 B=1 masked teacher forward 性能显存 + 在线化估计器与有限样本界再 100 步 pilot | DEV（探针 PASS，未实现） |
| <a id="sec-2.2.275"></a>[§2.2.275](dev.md#sec-2.2.275) | PGCT 单目标修正 + 候选 K 岭算子有限样本边界 + C839 在线 masked 基准：原 P2 双目标冲突（同一 z 拟合 μ_sh/μ_pr 不可同时满足）修正为单目标 `μ_tot=μ_sh+μ_pr` 与 `W_pred=W_sh+W_nl+λ_p W_pr`；Lean 新增 `heldout_error_decomp`/`ridge_normal_residual_identity`/`ridge_normal_residual_bound`/`two_target_weighted_decomp`/`two_target_conflict`/`single_target_soft_leak_bound`，文件共 44 条 build 19022 jobs；C839 B=1 RTX4090 combined masked 教师前向 13.58ms/delta 9.75MB（预算 PASS，bf16 12.47ms）；已实现 `model/pgct.py` fixed/online 算子+stop-grad 损失开关（默认 weight=0，252 tests passed）；C841 真实固定算子+独立 C838 留出+RTX4090 B=1 1-step smoke PASS；C842 预注册 100 步 pilot 失败停止（G3 PGCT 目标 +19.74% PASS，G2 语义 FAIL，G1/G0 PASS）；C844 trace 归一化 100 步 pilot 仍 G2 FAIL（G3 +23.52% PASS，尺度假设证伪）；下一步共享锚/子空间组合目标数学/Lean 后新预注册 | DEV（候选 K fixed/online 已实现，默认 weight=0；未训练） |
| <a id="sec-2.2.276"></a>[§2.2.276](archive.md#sec-2.2.276) | PGCT 度量迹归一化与 C842/C844 诊断：W̃=dW/tr(W)，trace=d，isotropic W=cI→I，零权重/残差中立与 argmin 不变；C843 已实现 opt-in（默认 none）；C844 trace=256、G3 +23.52% 但语义 top1 .051/.039 FAIL→尺度假设证伪并停止；转入共享锚/子空间组合目标新推导 | 归档 |
| <a id="sec-2.2.277"></a>[§2.2.277](dev.md#sec-2.2.277) | 自身可观投影共享—私有双通道目标 OOD-PGCT：\(t_m^{sh}=B_mP_mG_m,\ t_m^{pr}=B_m(Q_m-P_m)G_m\)，独立通道消解 P2 冲突与 P6 衰减；C844 后离线诊断（条件均值 teacher 可学性 `.441/.354` vs teacher g `.742/.712`；W 过滤破坏对齐 `.31/.22`；共同子空间 k=64 残差泄漏 `.43/.48`）；Lean 新增 7 条共 51 条；C846 独立 train[16000,16512) 512×5 探针：G2 PASS（算子非线性/μ_pr 稳定），G1 FAIL（KRR OOF `.192/.155` mean .173 < 门；relative teacher .239），停止当前共享锚实现/训练，μ_pr 候选保留；未实现不改默认 | DEV（C846 G1 FAIL 后待共享锚修订/新预注册） |
| <a id="sec-2.2.278"></a>[§2.2.278](archive.md#sec-2.2.278) | 有界残差泄漏的教师对齐公共子空间双通道目标 BL-TCA：共享锚 \(P_S\tilde g_m\)（固定教师同坐标公共正交投影，\(\Sigma_{\mathrm{sh}}\) vs \(\Sigma_r\) 广义特征按残差泄漏预算 \(\delta_{\max}=.35\) OOF 选秩 \(k^*\)），私有通道保留 \(\mu^{\mathrm{pr}}\)，单位迹双通道归一化损失与非线性保留门；Lean 新增 12 条共 63 条；C838 dev：k=109 centered `.719/.574` mean .646（teacher .746 的 .866）、残差泄漏 .372/.353、nl 增益保留 .180/.129；C847 新独立 rows[22000,22512) 冻结探针 PASS（centered .615/.459 mean .537、相对 .809、泄漏 .359、交叉项 .209/.147、nl 保留 .167/.122）；C848 已 opt-in 实现 + GPU B=1 smoke PASS；C849 100 步 pilot G0/G1 PASS、G2/G3 FAIL 按预注册停止，当前定义不默认化/不扩 200/seed/不调参 | 归档 |
| <a id="sec-2.2.279"></a>[§2.2.279](dev.md#sec-2.2.279) | 基于 C849 通道梯度耦合诊断的固定正交坐标分块双通道 OBDC：冻结 C847 基 \(Q=[Q_s,Q_p]\)（\(k^*=109\)）固定投影 \(P_s,P_p\)，去掉可学习读出头；共享目标 \(P_s\tilde g\)、私有目标 \(P_p\tilde\mu^{\mathrm{pr}}\)，全 d 坐标覆盖与单位迹归一化；Lean 新增 9 条共 72 条（互补投影响量守恒、Z 梯度正交、唯一精确解 \(z^*=P_s\tilde g+P_p\tilde\mu^{\mathrm{pr}}\)、残差省略 \(g-z^*=P_p(g-\mu^{\mathrm{pr}})\)、参数级块保持充分条件与 Z 正交不推参数正交反例）；C850 新独立冻结探针 PASS（rows[24000,24512)，G0–G4 75/75：shared anchor mean .6234/相对 .8363，z* mean .6285/+.0051 vs anchor，private retention .461/.744、OOF full−shared +.147/+.134）；C851 opt-in 实现 + CPU 104 passed + B=1 GPU smoke 24/24 PASS（Z 梯度余弦 ~e-9、参数梯度余弦 1.66e-4、默认关闭）；C852 预注册 100 步两臂 pilot（TGC-RTA ctrl vs OBDC 替换）G0/G1 PASS、G2/G3 FAIL 按预注册停止：val256 raw mean `.4395→.0977`、centered `.4629→.1074`（train256 同步退化），shared fixed loss `.6110→.8455`（变差 +38.4%），private fixed Q_p loss 相对 -76.8% 但绝对仍高于零输出基线且 cos 下降；OBDC part `14.5→3.49`、private 占比 82.8%→74.8%，text 特征范数 8.47→2.82；不扩 200/seed、不调参/换名重试，默认仍关闭 | DEV（C852 FAIL 停止；默认关闭） |
| <a id="sec-2.2.282"></a>[§2.2.282](dev.md#sec-2.2.282) | 分块双查询双头语义池化（BSP-SAP）：基于 C854 E-OBDC G3 失败/私有正交噪声诊断，在冻结塔 token 上把单查询 SAP 拆为参数不相交的共享/私有双 query+head（shared dim109/private dim147，经固定 C841 正交 \(Q_s/Q_p\) 合并），沿用 E-OBDC 同一全 d 目标与等权欧氏 MSE；Lean 新增 7 条（共 101 条，build 19022 jobs）证明块读出、误差 Pythagoras、块保持分支对侧梯度严格为零、两分支参数梯度只等于本块、头参数数恒等；阶段 0–3 完成（opt-in+CPU 266+C856 smoke 35/35+C858 100 步两臂 pilot G0/G1 PASS、G2/G3 FAIL 按预注册停 100；shared 固定目标 PASS/source zeroattn 恢复 `+.084`；private 绝对 rel_zero 2.554 与语义非劣失败；默认关闭/旧路径不变） | DEV（C858 FAIL 停止；默认关闭） |
| <a id="sec-2.2.283"></a>[§2.2.283](dev.md#sec-2.2.283) | 校准幅度收缩（CAS-BSP）：基于 C858 失败只读诊断，在 BSP 上增加每模态持久标量 s∈(0,1] 并在训练中仅用训练目标/原始私有输出的因果窗口统计 (P,C,T) 在线最小二乘校准 s=clip(C/(P+ε),1e-3,1)，warmup 后生效；共享读出不变、同目标/基/算子/等权欧氏损失；Lean 新增 9 条共 110 条（配方/最优 s*=C/P/rel_zero=1-R²/未校准失败 iff P>2C/改善恒等式/块读出不变；build 19022 jobs） | DEV（阶段 0–2 完成：数学/Lean+opt-in+CPU270+C859 smoke 38/38 PASS；**阶段 3 C860 100 步两臂 `pilot_fail_stop_100`**：G1 PASS、G2 语义非劣 -7.03/-5.27pp + source zeroattn 负 FAIL、G3 shared -0.88% FAIL + private 相对 -92.92%/单模态 rel_zero `.972/.989`<1 但 mean `.9805`>≥.95 FAIL，G0 审计容差/buffer 计数缺陷；s≈.02/.013 压低私有梯度、cos `.174/.111`；默认关闭，停 100 不扩 200/seed/不调参；边界：静态 OLS 最优不证在线可学性/泛化/语义/source/反坍缩） |
| <a id="sec-2.2.284"></a>[§2.2.284](dev.md#sec-2.2.284) | 解耦校准私有分支（DC-BSP）：基于 C860 CAS 失败只读诊断，把 detached 标量输出校准（同构 P/C/T EMA、warmup=40、floor=1e-3）与 raw-space OBDC 私有平方损失分离（`z=Q_s y_s+Q_p(s y_p^raw)`，私有损失在 `y_p^raw` 上梯度不含 s）；共享/目标/固定基/等权欧氏不变；Lean 新增 8 条共 118 条证明 raw 零点、径向梯度、校准方向导数因子/s=0 消失、OLS 径向梯度为零、OLS 残差 `T-C²/P`、OLS 输出缩放不变 | DEV（阶段 0–2 完成：数学/Lean 8 条共 118 条 + opt-in 实现/CPU 271 passed + C861 B=1 GPU 1-step smoke 42/42 PASS；阶段 3 新 100 步预注册待做；默认关闭；不证 EMA/泛化/Adam+clip 动力学/语义/source/反坍缩；不重跑/扩步当前 CAS 定义） |
| <a id="sec-2.2.280"></a>[§2.2.280](dev.md#sec-2.2.280) | 等权欧氏 OBDC（E-OBDC）：基于 C852 迹归一化 private/共享单位误差权重比 `14.2986/18.7246` 诊断，保留同一固定正交分块与全 d 目标 \(z^*=P_s\tilde g+P_p\tilde\mu^{\mathrm{pr}}\)（无新超参/无 α/无 λ_p），把损失改为与 TGC-RTA 同量纲的等权欧氏 MSE \(L_E=\frac12\sum_m\|z-z_m^*\|^2/d\)；Lean 新增 6 条（共 78 条，build 19022 jobs）；已 opt-in 实现 + CPU 105 passed + C853 smoke 27/27 PASS；C854 100 步两臂 pilot G0/G1/G2 PASS、G3 FAIL 停止（val256 raw mean `.4395→.3965`、centered `.4531→.4160` 语义恢复；shared `.11676→.12209` 变差 +4.56%/image +11.34%；private 相对 -84.66% 但绝对 rel_zero mean `2.12`>0.95；private 占 part 23.9%→12.5%；默认仍关闭、不扩 200/seed/不调参） | DEV（C854 FAIL 停止；默认关闭） |
| <a id="sec-2.2.281"></a>[§2.2.281](dev.md#sec-2.2.281) | 条件 dropout 嵌套残差分解与在线可预测性场 CD-NRD（DEV 候选推导）：不固定共享/私有子空间，以条件子空间（空/同模态 masked 上下文/另一模态/联合）嵌套条件期望投影 \(P_{\mathcal A}\) 定义残差能量 \(r_{\mathcal A}\) 与增量可预测能量 \(g_{\mathcal B\mid\mathcal A}\)；两条链式分解 \(r_\emptyset=g_o+g_{m\mid o}+r_j=g_m+g_{o\mid m}+r_j\)，交互项 \(\iota=g_{o\mid m}-g_o=g_{m\mid o}-g_m\) 显式报告（总可预测/残差顺序不变，共享/私有归因差 \(\iota\)）；分辨率曲线 \(\rho(\lambda)\) 与半可预测的连续谱定义（无硬阈值；随机非嵌套 mask 仅平均曲线+方差）；条件 dropout 作为无偏测量装置（\(S\perp(X,Y)\)、逐样本、\(B=1\) 相容）与权重分离；自证塌缩玩具反例（自身残差降权存在忽略可学方向的不动点，需探索下限/学习进度/外部探针）；§9 10 项命题已 Lean 形式化（13 条主定理 + 辅助引理，单文件与 `lake build LeanMath` 19022 jobs 通过，无 sorry/admit/新 axiom）；未实现/未改默认/未预注册；阶段 0 完成，阶段 1–3 待做 | DEV（数学+Lean 通过；未实现/未改默认/未预注册；阶段 0 完成，阶段 1–3 待做） |
