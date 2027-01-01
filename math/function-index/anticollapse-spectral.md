# 谱势反塌缩与谱健康

> **关注问题**：谱势族与谱几何：谱势统一族、广义谱势 GSP、PR/参与比、迹归一化/单边/分组残差谱、PR 铰链、尾部/标架盲区、池化谱带。
> **lean-math 对应**：[`LeanMath/AntiCollapse/Spectral/`](../../lean-math/LeanMath/AntiCollapse/Spectral)
> **相关实验方向**：[反塌缩、表示几何与谱健康](../../docs/experiments/experiment-index/anticollapse-geometry.md)
> **相关功能页**：[二阶反塌缩与逃逸损失](anticollapse-second-order.md) · [核方法与全分布反塌缩](anticollapse-kernel.md) · [读出塌缩、初始化退化与逃逸](anticollapse-readout.md) · [损失与跨模态诊断（§2.2.16 C 系列及证据）](loss-diagnostics.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **26** 条（现行 7 / DEV 19 / 归档 0 / 混合 0）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.10](../active.md#sec-2.2.10) | 一般化：谱势反塌缩族（Spectral Potential Family）—— 把现行反塌缩机制统一为特例 | 现行 | [SpectralAntiCollapse.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/SpectralAntiCollapse.lean) |
| [§2.2.10.1](../active.md#sec-2.2.10.1) | 统一视角：塌缩 = 经验协方差谱退化 | 现行 | — |
| [§2.2.10.2](../active.md#sec-2.2.10.2) | 一般机制：谱势 $\rho$ | 现行 | — |
| [§2.2.10.3](../active.md#sec-2.2.10.3) | 现行机制是特例 | 现行 | — |
| [§2.2.10.6](../active.md#sec-2.2.10.6) | 下放到 backbone token Z：小 batch / M̄ 兼容性与逃逸加速 | 现行 | — |
| [§2.2.10.7](../active.md#sec-2.2.10.7) | 精简：谱势族统一反塌缩能力——等价项删除与架构简化 | 现行 | — |
| [§2.2.11](../dev.md#sec-2.2.11) | 反塌缩机制的分类、可替代性边界与更一般机制：广义谱势族（GSP） | DEV | [GeneralizedSpectralAntiCollapse.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/GeneralizedSpectralAntiCollapse.lean) |
| [§2.2.11.1](../dev.md#sec-2.2.11.1) | 分类：沿四条正交轴 | DEV | — |
| [§2.2.11.2](../dev.md#sec-2.2.11.2) | 谱势族 $L_\rho=\sum_i\rho(\lambda_i(C))$ 的可替代性边界 | DEV | — |
| [§2.2.11.3](../dev.md#sec-2.2.11.3) | 更一般的机制：广义谱势族（Generalized Spectral Potential, GSP） | DEV | — |
| [§2.2.11.4](../dev.md#sec-2.2.11.4) | GSP 的边界（诚实声明） | DEV | — |
| [§2.2.11.6](../dev.md#sec-2.2.11.6) | 迹归一化谱势：相对能量集中、零迹旁路、梯度尺度与并行幅度约束 | DEV·默认关闭 | [TraceNormalizedSpectral.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/TraceNormalizedSpectral.lean) |
| [§2.2.11.7](../dev.md#sec-2.2.11.7) | 活跃维相关谱：逐维尺度不变、非对角零集、动态活跃集与小 batch 边界 | DEV·默认关闭 | [CorrelationSpectral.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/CorrelationSpectral.lean) |
| [§2.2.11.8](../dev.md#sec-2.2.11.8) | 单边低谱势：零集为所有 λ≥1、不惩罚高能方向；L8 核心代数已证，30 步未改善尖峰/能量/配对，保持默认 gauss | DEV | [LowerSpectralPotential.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/LowerSpectralPotential.lean) |
| [§2.2.11.9](../dev.md#sec-2.2.11.9) | 分组残差谱形：within-W / 位置 q 的固定目标 PR 铰链、可选逐维能量与覆盖门、秩容量、Chan 当前块梯度、一般 rank1/均匀谱零收缩、小 batch/DDP/… | DEV | [GroupedSpectralShape.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/GroupedSpectralShape.lean) |
| [§2.2.16 C103](../dev.md#sec-2.2.16-c103) | 等权 masked sequence mean 的跨样本 PR 铰链；区别于 token 加权 \(C_B\)、全 token 行谱和按位置谱；B=1/g=4 使用第3/4个前缀… | DEV | — |
| [§2.2.16 C118](../dev.md#sec-2.2.16-c118) | 固定随机QR子空间 \(r=4/8/16\)×3种子；C66两臂64 eval例、两窗、G=4… | DEV | — |
| [§2.2.16 C124](../dev.md#sec-2.2.16-c124) | 序列均值目标的DESCRIPTIVE_OK/TARGET_VALID与INVALID原因码；固定r需2≤r≤min(d,G−1)、r+1≤G；adaptive q… | DEV | [SequenceMeanMemoryContract.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/SequenceMeanMemoryContract.lean) |
| [§2.2.93](../dev.md#sec-2.2.93) | 白化跨模态谱目标：证书的零集、反塌缩与 B=1 跨 step 协方差记忆 | DEV | — |
| [§2.2.106](../dev.md#sec-2.2.106) | 谱带证书：位移球在增益尺度上是空证书，PR 下界由条件数给 | DEV | [ShapeCertificate.lean](../../lean-math/LeanMath/Encoder/ShapeCertificate.lean) |
| [§2.2.107](../dev.md#sec-2.2.107) | 反塌缩的绝对谱：尾部先塌（尾 0.27× vs 头 0.65×），PR/d 不是闸门 | DEV | — |
| [§2.2.111](../dev.md#sec-2.2.111) | 池化谱带：迹保持收缩的闭式 PR、目标反解与干预预算 | DEV | — |
| [§2.2.115](../active.md#sec-2.2.115) | 谱反塌缩族的标架盲区：正交共轭不变、零集不变、各向同性更强、配对可变 | 现行 | [FrameBlindness.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/FrameBlindness.lean) |
| [§2.2.195](../dev.md#sec-2.2.195) | shared_online 共训的 token 最小参与比铰链保护 | DEV | — |
| [§2.2.257](../dev.md#sec-2.2.257) | 软秩势 `D_τ=r log(1+S/(rτ))−Σ log(1+λ_i/τ)`：软 log-rank 的 Jensen 间隙；非负/零点含塌缩、尺度等变、固定 τ 与 `τ=S/r` 梯度界、Robin Hood、迹锚定与信息预算；Lean 已过；未实现 | DEV | [SoftRankPotential.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/SoftRankPotential.lean) |
| [§2.2.346](../dev.md#sec-2.2.346) | 参与率塌缩的类型学：PR 是谱形状/尺度不变读数量、非信息量；同 PR 同能量好/坏解码见证（$R^2=1$ vs $0$）使 PR-only 判据不可分；标量 OLS $R^2$ 恒等式与 $R^2=1\iff z=cs$；常值/各向同性噪声（PR=2 但任意线性读数 $R^2=0$）；联合证书 = trace/energy 正 + 线性可解码 + 谱形状；未实现/不改默认 | DEV | [CollapseGeometryTypology.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/CollapseGeometryTypology.lean) |
| [§2.2.258](../dev.md#sec-2.2.258) | 迹锚定门控软秩势 `V=w(S/S_ref)D_shape/r+λ_tr(S/S_ref−1)²`：smoothstep 门控修复 `S→0`（二次包络、梯度有界趋于 0）、唯一零点、`λ_tr>3log2` 时尺度射线唯一极小在 `S=S_ref`、塌缩非更低陷阱；Lean 已过；未实现 | DEV | [TraceAnchoredGatedSoftRank.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/TraceAnchoredGatedSoftRank.lean) |
