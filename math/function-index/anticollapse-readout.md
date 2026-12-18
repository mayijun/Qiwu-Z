# 读出塌缩、初始化退化与逃逸

> **关注问题**：读出侧塌缩与修复：mean-pool/attn-pool 方差、共模低秩读出、edead dims、逃逸损失前移、token 有效秩正则、初始化退化与 align_gauss 代数根因。
> **lean-math 对应**：[`LeanMath/AntiCollapse/ReadoutCollapse/`](../../lean-math/LeanMath/AntiCollapse/ReadoutCollapse)
> **相关实验方向**：[反塌缩、表示几何与谱健康](../../docs/experiments/experiment-index/anticollapse-geometry.md) · [读出、线性探针与检索](../../docs/experiments/experiment-index/readout-probe.md)
> **相关功能页**：[二阶反塌缩与逃逸损失](anticollapse-second-order.md) · [读出、探针、检索与文本输出头](readout-probe.md) · [损失与跨模态诊断（§2.2.16 C 系列及证据）](loss-diagnostics.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **7** 条（现行 2 / DEV 4 / 归档 0 / 混合 1）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.8.1](../active.md#sec-2.2.8.1) | 编码器初始化退化的数学诊断 | 混合 | [InitCollapse.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/InitCollapse.lean) |
| [§2.2.8.1.1](../dev.md#sec-2.2.8.1.1) | B″-2 落地：fix9 单因子证据 + 去 CLS + readout 范数有界化 | DEV | — |
| [§2.2.8.1.2](../dev.md#sec-2.2.8.1.2) | 从 mean-pool 到注意力池化：读出方差保持 | DEV | [AttentionPooling.lean](../../lean-math/LeanMath/AntiCollapse/ReadoutCollapse/AttentionPooling.lean) |
| [§2.2.8.1.3](../dev.md#sec-2.2.8.1.3) | attn_pool 失效的对偶条件：共模低秩读出 | DEV | [ReadoutRankCollapse.lean](../../lean-math/LeanMath/AntiCollapse/ReadoutCollapse/ReadoutRankCollapse.lean) |
| [§2.2.8.1.4](../dev.md#sec-2.2.8.1.4) | 修复可行性：逃逸损失前移 + token 有效秩正则 | DEV | [EscapeLossFeasibility.lean](../../lean-math/LeanMath/AntiCollapse/ReadoutCollapse/EscapeLossFeasibility.lean) |
| [§2.2.8.2](../active.md#sec-2.2.8.2) | `align_gauss` 钉死在 0.9x 的代数根因：梯度量级失衡与低位均衡锁死 | 现行 | [LowVarianceEquilibrium.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/LowVarianceEquilibrium.lean) |
| [§2.2.8.3](../active.md#sec-2.2.8.3) | 反塌缩逃逸损失：onset-gated hinge | 现行 | [EscapeLoss.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/EscapeLoss.lean) |
