# 时间维反塌缩与 slow-feature collapse

> **关注问题**：时间维条件信息塌缩：slow-feature collapse、time degeneracy、time repulsion、边缘正则盲区、时间 barrier 与慢特征保护兼容边界。
> **lean-math 对应**：[`LeanMath/AntiCollapse/Temporal/`](../../lean-math/LeanMath/AntiCollapse/Temporal)
> **相关实验方向**：[反塌缩、表示几何与谱健康](../../docs/experiments/experiment-index/anticollapse-geometry.md) · [动力学、Flow/Score、动作与轨迹](../../docs/experiments/experiment-index/dynamics-flow-action.md)
> **相关功能页**：[二阶反塌缩与逃逸损失](anticollapse-second-order.md) · [推理、算子谱系、时间轴与反馈](reasoning-operator.md) · [损失与跨模态诊断（§2.2.16 C 系列及证据）](loss-diagnostics.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **10** 条（现行 0 / DEV 10 / 归档 0 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.15](../dev.md#sec-2.2.15) | 盲区审计：slow-feature collapse 与时间维条件信息塌缩（借鉴 H-JEPA 附录 L / Sobal 2022） | DEV | [TimeRepulsion.lean](../../lean-math/LeanMath/AntiCollapse/Temporal/TimeRepulsion.lean) |
| [§2.2.15.1](../dev.md#sec-2.2.15.1) | 问题来源：H-JEPA 揭示的 JEPA 固有归纳偏置 | DEV | — |
| [§2.2.15.2](../dev.md#sec-2.2.15.2) | 盲区精确定位：现有体系全部作用在边缘统计 | DEV | — |
| [§2.2.15.3](../dev.md#sec-2.2.15.3) | 可判定代理：时间退化（time degeneracy） | DEV | — |
| [§2.2.15.4](../dev.md#sec-2.2.15.4) | 定理 SFC-1：边缘正则无法区分时间退化 | DEV | — |
| [§2.2.15.5](../dev.md#sec-2.2.15.5) | 定理 SFC-2：time repulsion 是正交于边缘的有效 barrier | DEV | — |
| [§2.2.15.6](../dev.md#sec-2.2.15.6) | 但：纯 time repulsion 不能作「健康 = 0」目标，须用 hinge 下界 | DEV | — |
| [§2.2.15.7](../dev.md#sec-2.2.15.7) | 与慢特征保护（§3.13）的兼容性：正交的两个轴 | DEV | — |
| [§2.2.15.8](../dev.md#sec-2.2.15.8) | 与跨模态对齐的关系：项目已有「广义逆动力学」barrier | DEV | — |
| [§2.2.15.10](../dev.md#sec-2.2.15.10) | 落地门禁（按 AGENTS.md 规则 3，缺一不可） | DEV | — |
