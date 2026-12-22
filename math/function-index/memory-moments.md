# 记忆系统、M̄ 与矩统计

> **关注问题**：持续记忆与统计矩：M̄（W/B、Chan/EMA、累积/窗口、二阶/高阶矩）、FIFO/序列均值/位置分解、可估计性边界、记忆协议与陈旧性、矩/记忆 Bank。
> **lean-math 对应**：[`LeanMath/AntiCollapse/SecondOrder/`](../../lean-math/LeanMath/AntiCollapse/SecondOrder)
> **相关实验方向**：[记忆系统、M̄ 与矩统计](../../docs/experiments/experiment-index/memory-moments.md) · [反塌缩、表示几何与谱健康](../../docs/experiments/experiment-index/anticollapse-geometry.md)
> **相关功能页**：[二阶反塌缩与逃逸损失](anticollapse-second-order.md) · [谱势反塌缩与谱健康](anticollapse-spectral.md) · [损失与跨模态诊断（§2.2.16 C 系列及证据）](loss-diagnostics.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **54** 条（现行 15 / DEV 33 / 归档 5 / 混合 1）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.14](../dev.md#sec-2.2.14) | 小 batch 与增量学习：累积记忆 $\bar M$ 架构审计与方向 | 混合 | — |
| [§2.2.14.0](../active.md#sec-2.2.14.0) | 问题陈述：为什么小 batch 是增量学习的硬约束 | 现行 | — |
| [§2.2.14.1](../active.md#sec-2.2.14.1) | 审计：当前架构中对 batch 大小敏感的结构 | 现行 | — |
| [§2.2.14.2](../active.md#sec-2.2.14.2) | 补充：小 batch 无法独立估计的量清单（模型更新所需的"方向"） | 现行 | — |
| [§2.2.14.3](../active.md#sec-2.2.14.3) | 累积记忆 $\bar M$：设计方向；C119–C121 二阶/Gram 的 autocast fp32 执行边界、历史不可追溯与 PSD/秩亏限制 | 现行 | — |
| [§2.2.14.4](../active.md#sec-2.2.14.4) | 训练-推理分岔：$\bar M$ 只在训练路径激活 | 现行 | — |
| [§2.2.14.5](../dev.md#sec-2.2.14.5) | 模态自适应：per-modality $\bar M_m$ + 门控 | DEV | — |
| [§2.2.14.6](../active.md#sec-2.2.14.6) | Lean 形式化门禁（落地前必须通过，缺一不可） | 现行 | — |
| [§2.2.14.8](../active.md#sec-2.2.14.8) | 替代训练记忆压缩方向的推理验证（A / C / D） | 现行 | — |
| [§2.2.14.9](../dev.md#sec-2.2.14.9) | 方向引导：统计失配、样本张成限制、矩阵秩/逐行方向空间与参数可达性边界；C153 增 D8 仿射 Gram 归属、D9 历史 C 离空间反例及三窗实测 | DEV | — |
| [§2.2.14.10](../dev.md#sec-2.2.14.10) | 记忆容量、遗忘与洪水界（不被海量数据淹没） | DEV | — |
| [§2.2.14.11](../dev.md#sec-2.2.14.11) | 模态自适应门控的记忆反馈闭环（$\bar M\to$ 健康诊断 $\to\lambda_m$） | DEV | — |
| [§2.2.14.12](../dev.md#sec-2.2.14.12) | 落地接入清单（按重构优先级，回答「哪些结构需要重构」） | DEV | — |
| [§2.2.14.13](../dev.md#sec-2.2.14.13) | 新增命题的 Lean 门禁（方向引导 / 容量遗忘 / 自适应门控） | DEV | — |
| [§2.2.14.14](../dev.md#sec-2.2.14.14) | 校准集刷新（Calib-R）：当前块重编码、同映射精确合并与有限 witness | DEV | — |
| [§2.2.14.15](../archive.md#sec-2.2.14.15) | 双份 M̄ 可行性审计：私有矩 + 跨模态共享矩 | 归档 | — |
| [§2.2.14.15.2](../archive.md#sec-2.2.14.15.2) | 命题 S1：私有健康时共享必然健康 ⇒ 共享无增量检测信息 | 归档 | — |
| [§2.2.14.15.3](../archive.md#sec-2.2.14.15.3) | 命题 S2：共享能掩盖塌缩 ⇒ 不可作健康判据 / 损失驱动器（核心否定） | 归档 | — |
| [§2.2.14.15.5](../archive.md#sec-2.2.14.15.5) | 与命题 M5 的交互 + 可行性结论 | 归档 | — |
| [§2.2.14.16](../active.md#sec-2.2.14.16) | 小 batch 鲁棒重构：psi_var 接 M̄ / DINO centering EMA / readout_unif 缓冲 / 默认配置 | 现行 | — |
| [§2.2.14.16.1](../active.md#sec-2.2.14.16.1) | 改动 (A)：psi_var 接入 M̄（新增私有 space "psi"） | 现行 | — |
| [§2.2.14.16.2](../active.md#sec-2.2.14.16.2) | 改动 (B)：DINO centering 改为「窗口池化均值 → 跨 step EMA」 | 现行 | — |
| [§2.2.14.16.3](../active.md#sec-2.2.14.16.3) | 改动 (C)：readout_unif 接入跨 microbatch 缓冲 | 现行 | — |
| [§2.2.14.16.4](../active.md#sec-2.2.14.16.4) | 改动 (D)：默认配置切换（激活已验证机制，不新增命题） | 现行 | — |
| [§2.2.14.17](../dev.md#sec-2.2.14.17) | 多空间 M̄ 统一：执行接口、gauss 谱精确分解、var/escape 不可等价替代与 M̄ 均值梯度边界 | DEV | — |
| [§2.2.14.18](../dev.md#sec-2.2.14.18) | 位置条件 token M̄ 与层级下放：位置方差分解、变 \(n_l\)/空块 Chan、token/位置等权、DDP、秩/B=1 边界、pooled \(W/\nu\) 实验谱与成本 | DEV·默认关闭 | — |
| [§2.2.14.19](../dev.md#sec-2.2.14.19) | 序列内 Gram、组间项、配对互协方差/HSIC、窗口对称对比、ESS 与不可反推性 | DEV | [PairedContrastive.lean](../../lean-math/LeanMath/Encoder/PairedContrastive.lean) · [PairedHSIC.lean](../../lean-math/LeanMath/Encoder/PairedHSIC.lean) |
| [§2.2.14.20](../dev.md#sec-2.2.14.20) | 持续训练指南针：多目标更新响应、同探针前后差分、局部梯度内积、支持量/版本与有界反馈 | DEV | — |
| [§2.2.14.21](../active.md#sec-2.2.14.21) | 有限样本可达子空间、四阶联合门控、高阶完整度、健康证据与 token within/between | 现行 | — |
| [§2.2.14.23](../dev.md#sec-2.2.14.23) | OT 时间 t 与 DSM 噪声 σ：对偶边界、条件解耦、sigma_embed 与 checkpoint 迁移 | DEV | [EBReg.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/EBReg.lean) |
| [§2.2.14.24](../dev.md#sec-2.2.14.24) | 严格 B=1：输入目标/参数雅可比、共享编码器时间梯度抵消、score mean 因子与对称噪声边界、变长归一化候选及验证实验方案… | DEV·默认关闭 | — |
| [§2.2.14.24-N](../archive.md#sec-2.2.14.24-n) | 否定：noisy score 的对称噪声平均不能保证原点确定逃逸；不作为主通道实施 | 归档 | — |
| [§2.2.14.25](../dev.md#sec-2.2.14.25) | 分组离差与更新响应：跨块合并、自由度、当前块方向导数/正交性/常数点零梯度、单序列秩界与有限 witness | DEV | — |
| [§2.2.14.26](../dev.md#sec-2.2.14.26) | 秩亏目标与新增记忆结构：rank-adaptive 与 full gauss 的 \(d/r\) 重标定恒等式、完整零集、跨序列 W/B 秩界、序列等权 V=V₂、EMA 分数计… | DEV | — |
| [§2.2.14.27](../dev.md#sec-2.2.14.27) | 联合模态向量与跨模态二阶矩：已配对二维行的 \(C_{IT}\)、非对称 Chan 合并、加权 EMA、空集/单例、历史 detach 与状态往返… | DEV | — |
| [§2.2.14.28](../dev.md#sec-2.2.14.28) | C192 前缀谱→最终 calib⊕window 的一阶差分回放：detached 行系数、\(1/g\) 尺度、单卡 full gauss、不重复 observe、最后零差分跳… | DEV | — |
| [§2.2.14.29](../dev.md#sec-2.2.14.29) | C194 PEIRA 风格 raw ridge-SNR：未中心化配对矩、无 1/2 的 \(\Sigma_{UV}\)、精确窗口相加、n=1 可解但非 CCA 估计、\(\lam… | DEV | — |
| [§2.2.16 C103](../dev.md#sec-2.2.16-c103) | 等权 masked sequence mean 的跨样本 PR 铰链；区别于 token 加权 \(C_B\)、全 token 行谱和按位置谱；B=1/g=4 使用第3/4个前缀… | DEV | — |
| [§2.2.16 C114](../dev.md#sec-2.2.16-c114) | C66-LIF step100→200、B=1/g=4、单seed；on保留M̄ vs 仅`mbar_enabled=False`+合法空bank，其余初始化相同… | DEV | — |
| [§2.2.16 C116](../dev.md#sec-2.2.16-c116) | 最终 window 在最后一次 observe 后查询；W/B 容量 \(N-G\)/\(G-1\) 截断到 d，EMA 分数计数只报 d… | DEV | [RankDeficiencyMemory.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/RankDeficiencyMemory.lean) |
| [§2.2.16 C124](../dev.md#sec-2.2.16-c124) | 序列均值目标的DESCRIPTIVE_OK/TARGET_VALID与INVALID原因码；固定r需2≤r≤min(d,G−1)、r+1≤G；adaptive q… | DEV | [SequenceMeanMemoryContract.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/SequenceMeanMemoryContract.lean) |
| [§2.2.16 C127](../dev.md#sec-2.2.16-c127) | C103 adaptive PR 的跨step精确序列行FIFO；按行容量C、当前块K≤C时G≤C、K>C不拆当前块并记overflow… | DEV | [SequenceMeanFifo.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/SequenceMeanFifo.lean) |
| [§2.2.22](../active.md#sec-2.2.22) | EMA target-key 队列（P1-EMA）：队列 key 用 EMA target pooled Z，online query 经共享头，正 key 为当前配对 target… | 现行 | — |
| [§2.2.37](../active.md#sec-2.2.37) | 条件样本记忆：fresh/hard/stats、cf 反事实源 + source margin + 教师 gate、teacher anchor/audit、hard-pair… | 现行 | — |
|  [§2.2.45](../archive.md#sec-2.2.45)  |  累积特征 Bank 替代 InfoNCE 负样本：query 梯度只依赖负键 softmax 倾斜均值…  |  归档  |  —  |
| [§2.2.66](../dev.md#sec-2.2.66) | 预测残差的条件噪声底、留出白化/低秩校准、上下文可约性、Q/V 角色与文本置换 | DEV | [ResidualSurprise.lean](../../lean-math/LeanMath/Encoder/ResidualSurprise.lean) |
| [§2.2.98](../dev.md#sec-2.2.98) | 跨图 token FIFO 上的方差下界 + 非对角相关惩罚：秩证书、单图不可达与 C349 候选 | DEV | — |
| [§2.2.105](../dev.md#sec-2.2.105) | 桥的矩记忆对陈旧失明：混合代价、证书解耦与"逐 ckpt 重估"协议 | DEV | — |
|  [§2.2.109](../archive.md#sec-2.2.109)  |  类均值 Gram 记忆目标：EMA 偏差界、低秩捷径不可能性与候选臂  |  归档  |  —  |
|  [§2.2.120](../archive.md#sec-2.2.120)  |  memory-bank 距离矩阵匹配：二阶关系目标的可证边界  |  归档  |  [RelationalMatch.lean](../../lean-math/LeanMath/Encoder/RelationalMatch.lean)  |
| [§2.2.197](../dev.md#sec-2.2.197) | 图像序列均值 FIFO PR 守卫：等长下直接约束 between 分量 | DEV | [BetweenMeanGuard.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/BetweenMeanGuard.lean) |
| [§2.2.201](../dev.md#sec-2.2.201) | 共训 PR 守卫的充分统计量 FIFO 与 EMA 有效样本 | DEV | [CoTrainAdaptiveFIFO.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/CoTrainAdaptiveFIFO.lean) |
| [§2.2.240](../dev.md#sec-2.2.240) | 条件 Z 漂移场与队列 staleness：短 FIFO 负样本混合偏差公式、M-bar 白化/全局二阶几何、记忆只作训练侧队列不向 decoder 提供内容；C730 Stage A 已跑 fail，Stage B 未启动 | DEV | [DriftingField.lean](../../lean-math/LeanMath/Reasoning/DriftingField.lean) |
| [§2.2.251](../dev.md#sec-2.2.251) | B=1 反塌缩可估计性边界与跨步记忆：EMA 标量滞后界 `(1-β)^t B + δΣ(1-β)^i`、稳态 ≤δ/β=Wδ；pooled 协方差在 B=1 只能靠带滞后界的窗口/EMA 估计 | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
