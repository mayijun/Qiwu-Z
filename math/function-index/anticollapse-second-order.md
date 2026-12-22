# 二阶反塌缩与逃逸损失

> **关注问题**：二阶矩反塌缩与有限样本几何：psi_var/方差下限、协方差/相关、逃逸 hinge、初始化退化、能量—秩解耦、小 batch 有限样本可达性、反塌缩冗余与文献对照。
> **lean-math 对应**：[`LeanMath/AntiCollapse/SecondOrder/`](../../lean-math/LeanMath/AntiCollapse/SecondOrder)
> **相关实验方向**：[反塌缩、表示几何与谱健康](../../docs/experiments/experiment-index/anticollapse-geometry.md) · [记忆系统、M̄ 与矩统计](../../docs/experiments/experiment-index/memory-moments.md)
> **相关功能页**：[记忆系统、M̄ 与矩统计](memory-moments.md) · [谱势反塌缩与谱健康](anticollapse-spectral.md) · [读出塌缩、初始化退化与逃逸](anticollapse-readout.md) · [损失与跨模态诊断（§2.2.16 C 系列及证据）](loss-diagnostics.md)
> 返回 [功能索引](README.md) · [math.md](../../math.md) · [全量章节路由](../section-index.md) · [现行契约](../current-contract.md)
> 共 **16** 条（现行 3 / DEV 10 / 归档 2 / 混合 1）；状态按 `active.md` / `dev.md` / `archive.md` 分册标注，`混合` 表示父节含跨分册子节。

| 章节 | 功能 / 主题（检索关键词） | 状态 | Lean 证明（lean-math） |
|---|---|---|---|
| [§2.2.4](../active.md#sec-2.2.4) | 防塌缩的两道附加约束（源码中的关键设计） | 现行 | [AntiCollapseRedundancy.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/AntiCollapseRedundancy.lean) · [JEPAAntiCollapse.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/JEPAAntiCollapse.lean) |
| [§2.2.8](../active.md#sec-2.2.8) | 防塌缩机制整合（三层总表 + 缺口与改进方向） | 混合 | [AcBufferH.lean](../../lean-math/LeanMath/AntiCollapse/ReadoutCollapse/AcBufferH.lean) · [AntiCollapseRedundancy.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/AntiCollapseRedundancy.lean) |
| [§2.2.9](../active.md#sec-2.2.9) | 文献对比：JEPA 家族防塌缩机制与可吸收改进 | 现行 | [CovarianceReg.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/CovarianceReg.lean) · [EBReg.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/EBReg.lean) · [IConE.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/IConE.lean) · 等4个 |
| [§2.2.26](../active.md#sec-2.2.26) | P1+P2 完成版：target-key 队列投影均值去共模 + 中心化投影上的 VICReg variance/covariance；队列行 detach、scale=1 | 现行 | — |
| [§2.2.33](../archive.md#sec-2.2.33) | 逐序列 token 居中总能量下限：`v̄=mean_j v_j`，`L=max(0,γ_m−sqrt(v̄+ε))`，只用序列内 token；非尺度不变… | 归档 | — |
| [§2.2.34](../archive.md#sec-2.2.34) | predictor 输出 q 的 FIFO 队列 VICReg：方差 hinge + 相关协方差，排除“q 常数”平凡解；B=1 每步 2 行，32 行后启用 | 归档 | — |
| [§2.2.84](../dev.md#sec-2.2.84) | Instance 残差审计与 residual queue InfoNCE：残差不是被共模掩盖的 instance 通道 | DEV | [ResidualQueueContrastive.lean](../../lean-math/LeanMath/Encoder/ResidualQueueContrastive.lean) |
| [§2.2.85](../dev.md#sec-2.2.85) | 残差 VICReg：去负例的类内方差保底与协方差去相关 | DEV | — |
| [§2.2.97](../dev.md#sec-2.2.97) | token 方差下界：软反塌缩与"允许漂移"的边界 | DEV | — |
| [§2.2.196](../dev.md#sec-2.2.196) | 跨样本 FIFO 窗口总协方差 PR 守卫：within 浓度不蕴含总浓度 | DEV | [WindowTotalCovariance.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/WindowTotalCovariance.lean) |
| [§2.2.242](../dev.md#sec-2.2.242) | 训练期原型辅助目标在 B=1 下的塌缩与可估计性：均匀/one-hot 塌缩驻点、EMA 中心不足、B=1 批内中心化/边际退化、队列均衡/白化等结构防塌缩必要条件；Lean `PrototypeObjective`；C742 预注册未运行 | DEV | [PrototypeObjective.lean](../../lean-math/LeanMath/Encoder/PrototypeObjective.lean) |
| [§2.2.243](../dev.md#sec-2.2.243) | semantic-pool 输出端因果去共模：因子化平移恒等式、RTA 梯度分离、残余均值能量占比上界与 C746 候选 | DEV | [InstanceContentBinding.lean](../../lean-math/LeanMath/Encoder/InstanceContentBinding.lean) |
| [§2.2.244](../dev.md#sec-2.2.244) | 无固定 K 的动态原型集：分位数新奇度出生、对偶价格 margin 校正、one-hot 非驻点、近重复合并误差界；Lean `PrototypeObjective`；CPU 冒烟 | DEV | [PrototypeObjective.lean](../../lean-math/LeanMath/Encoder/PrototypeObjective.lean) |
| [§2.2.251](../dev.md#sec-2.2.251) | B=1 反塌缩可估计性边界：batch 统计退化、逐样本 Gaussian MMD 奖励塌缩、token 块秩 ≤n−1 与 n=d+1 紧框架可达、精确塌缩一阶盲性、EMA 滞后界；逃逸—成形—记忆结构机制提案 | DEV | [FiniteSampleGeometry.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/FiniteSampleGeometry.lean) · [AntiCollapseRedundancy.lean](../../lean-math/LeanMath/AntiCollapse/SecondOrder/AntiCollapseRedundancy.lean) · 等4个 |
| [§2.2.254](../dev.md#sec-2.2.254) | B=1 形状势尺度解耦：参与率势 `Φ=1−PR/r` 零点集尺度自由（任意正尺度紧框架），`L_r` 零点只在尺度 1；`Φ` 特征值梯度有界而 `L_r` 在 `λ_i→0+` 无下界；固定迹 Robin Hood 转移严格增 `PR`；`Φ` 与 effrank 精确对应；P7 迹锚定势 `Ψ=r²(Φ+(S/τ−1)²)` 唯一零点 `λ_i=τ/r`、缩放方向唯一极小 | DEV | [ParticipationRatioShape.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/ParticipationRatioShape.lean) |
| [§2.2.255](../dev.md#sec-2.2.255) | B=1 秩敏感势 `L_rank=rQ/S²−1=r/PR−1=Φ/(1−Φ)`：与 `Φ` 同零点集/尺度不变但梯度放大 `(r/PR)²`；非负、上界 `r−1`、零点集任意正尺度等谱紧框架；`eps` 正则非负/严格正下界/塌缩点 `r−1`/`eps→0+` 还原/塌缩射线一阶导 0；C772 本地探针 G0–G4 PASS；未实现 | DEV | [RankSensitivePotential.lean](../../lean-math/LeanMath/AntiCollapse/Spectral/RankSensitivePotential.lean) |
