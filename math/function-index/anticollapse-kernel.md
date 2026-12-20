# 核方法与全分布反塌缩

> **关注问题**：从二阶到全分布：核技巧、核均值嵌入、MMD、核 Gram 谱势、拉回度量加权 score 锚、核机制下放到 token Z 与 M̄ 兼容性。
> **lean-math 对应**：[`LeanMath/AntiCollapse/Kernel/`](../../lean-math/LeanMath/AntiCollapse/Kernel)
> **相关实验方向**：[反塌缩、表示几何与谱健康](../../docs/experiments/experiment-index/anticollapse-geometry.md)
> **相关功能页**：[谱势反塌缩与谱健康](anticollapse-spectral.md) · [二阶反塌缩与逃逸损失](anticollapse-second-order.md) · [信息论、率失真与可辨识性](infotheory.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **23** 条（现行 0 / DEV 23 / 归档 0 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.12](../dev.md#sec-2.2.12) | 从二阶谱到全分布：核技巧、核均值嵌入与 MMD | DEV | [KernelFullDistribution.lean](../../lean-math/LeanMath/AntiCollapse/Kernel/KernelFullDistribution.lean) |
| [§2.2.12.1](../dev.md#sec-2.2.12.1) | 为什么协方差只到二阶：它是线性特征图的 Gram | DEV | — |
| [§2.2.12.2](../dev.md#sec-2.2.12.2) | 推广到全分布：核技巧与核均值嵌入 | DEV | — |
| [§2.2.12.3](../dev.md#sec-2.2.12.3) | 可计算证人：MMD² | DEV | — |
| [§2.2.12.4](../dev.md#sec-2.2.12.4) | Lean 形式化的核心：二阶不可区分 ⟹ 核可区分（witness） | DEV | — |
| [§2.2.13](../dev.md#sec-2.2.13) | 从二阶谱到全分布谱：核 Gram 谱势族（Kernel Spectral Potential Family） | DEV | [KernelSpectralPotential.lean](../../lean-math/LeanMath/AntiCollapse/Kernel/KernelSpectralPotential.lean) |
| [§2.2.13.1](../dev.md#sec-2.2.13.1) | 恢复定理（机器验证）：线性核的非零谱与二阶协方差一致 | DEV | — |
| [§2.2.13.2](../dev.md#sec-2.2.13.2) | 核迹区分 witness；“谱势严格更强”仍未证明 | DEV | — |
| [§2.2.13.5](../dev.md#sec-2.2.13.5) | 核统计与 $\bar M$ 累积记忆的兼容性（S1 可用性推导） | DEV | — |
| [§2.2.13.6](../dev.md#sec-2.2.13.6) | 拉回度量加权的 score 锚（轴 3 推广） | DEV | — |
| [§2.2.13.6.2](../dev.md#sec-2.2.13.6.2) | 定义：拉回度量加权残差 | DEV | — |
| [§2.2.13.6.3](../dev.md#sec-2.2.13.6.3) | 语义：只在可解码方向推熵（与 §4.1.7 软投影的关系） | DEV | — |
| [§2.2.13.6.4](../dev.md#sec-2.2.13.6.4) | 梯度与不动点保持（$\mathbf{G}$ 必须 stop-grad） | DEV | — |
| [§2.2.13.6.5](../dev.md#sec-2.2.13.6.5) | 塌缩排除（带条件：特性而非 bug） | DEV | — |
| [§2.2.13.7](../dev.md#sec-2.2.13.7) | score_anchor 推广轴总览与待办（backlog 记录，未推导） | DEV | — |
| [§2.2.13.8](../dev.md#sec-2.2.13.8) | 核机制下放到 backbone token $Z$：绕过 $\bar M$ 的 S1 可用性；C145 常数居中 Gram/全零谱 Lean 已过，MMD 非负与高斯目标正值未完成… | DEV | — |
| [§2.2.13.8.2](../dev.md#sec-2.2.13.8.2) | 关键事实：两个空间的样本数 $n$ 不在一个量级 | DEV | — |
| [§2.2.13.8.3](../dev.md#sec-2.2.13.8.3) | 绕过路线：不经过 $\bar M$，直接对当前 batch token 算核 Gram | DEV | — |
| [§2.2.13.8.4](../dev.md#sec-2.2.13.8.4) | 两种损失形式 | DEV | — |
| [§2.2.13.8.5](../dev.md#sec-2.2.13.8.5) | 小 batch / $B=1$ 行为（S1 可用性的核心） | DEV | — |
| [§2.2.13.8.9](../dev.md#sec-2.2.13.8.9) | 与现有机制的关系（避免重复计数） | DEV | — |
| [§2.2.240](../dev.md#sec-2.2.240) | 条件 Z 漂移场：核加权正/负均值偏移的反对称平衡、stop-grad 损失、有限样本同多重集零场/两点塌缩反例、满秩核/场矩阵可辨识充分条件、共同塌缩零场边界与队列 staleness；Lean `DriftingField` | DEV | [DriftingField.lean](../../lean-math/LeanMath/Reasoning/DriftingField.lean) |
| [§2.2.251](../dev.md#sec-2.2.251) | B=1 逐样本 Gaussian-kernel MMD 到中心对称目标在原点取严格极小（奖励塌缩）：闭式与 `cosh z < e^{z²/2}`；与 token 秩边界/EMA 滞后界合成结构机制 | DEV | [KernelFullDistribution.lean](../../lean-math/LeanMath/AntiCollapse/Kernel/KernelFullDistribution.lean) |
