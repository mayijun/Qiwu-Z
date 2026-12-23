# 已否定、禁止与纯历史数学理论（archive）

> 本文件只保存**明确否定、违反硬约束、已排除、被替代或仅用于追溯历史实现**的理论。这里的内容原则上不作为可继续开发的候选，也不得作为当前代码契约或收敛保证。
>
> 暂时未启用但仍有使用可能、尚未证伪或仍有开放问题的理论在 [DEV 数学分支](dev.md)。重新研究 archive 中的方向需要新的证据或新的数学提案，不能直接恢复旧结论。返回 [math.md 索引](../math.md)。
>
> **2026-12-14 整理记录**：本批从 active.md 迁入 §2.2.25、§2.2.29、§2.2.32、§2.2.33、§2.2.34、§2.2.36，从 dev.md 迁入 §2.2.47、§2.2.48、§2.2.50、§2.2.51、§2.2.52、§2.2.56、§2.2.71。准入依据均为正文自身明确否定/停止/排除该方向，而不是仅因默认关闭；原文件保留锚点指针。
>
> **2026-12-22 归档整理（语义对齐框架）**：本批从 dev.md 迁入 §2.2.86、§2.2.90、§2.2.112、§2.2.114、§2.2.119（原 dev 主节及 .6/.7/.8）、§2.2.123、§2.2.124、§2.2.125、§2.2.133、§2.2.134、§2.2.141、§2.2.148、§2.2.149、§2.2.156、§2.2.178、§2.2.215、§2.2.256、§2.2.263–§2.2.265、§2.2.269–§2.2.270、§2.2.272、§2.2.276、§2.2.278；准入依据为正文自身明确停止/否定/实测失败、不作部署路径或相关死模块已删除，仅保留历史记录与证据。原文件保留锚点指针。

---

<a id="sec-2.2.14.24-n"></a>
### 2.2.14.24-N 否定：noisy score 的对称噪声平均不能保证原点确定逃逸

> **日期（2026-12-05）**：本结论只否定“在 \(z=0\) 的 delta 塌缩点，对噪声取平均后仍提供非零确定性逃逸梯度”这一用途，不否定噪声扰动本身，也不否定 DSM 训练 score 头。完整条件与现行干净 score 锚的边界见 [DEV §2.2.14.24](dev.md#sec-2.2.14.24)；Lean 反例位于 `SingleSampleAnchors.lean`。

在 \(\delta_0\) 的理想高斯平滑 score 下，\(s^*(y)=-y/\sigma^2\)（\(\sigma>0\)）。noisy anchor 在 \(y=z+\sigma e\) 处评估，并对 score stop-gradient。一维、外层 \(\sigma^2\)、未归一化单坐标版本对编码器输出 \(z\) 的表示导数为

\[
g_z(z,e)=-2(z+\sigma e).
\]

若对 \(N\) 个元素取 mean，则逐坐标表示导数还需除以 \(N\)；共享编码器参数梯度还需左乘 \(J_{z,\theta}^\top\)。这里的 \(g_z\) 不是完整参数梯度。

因此 \(z=0,e\ne0\) 时单次导数非零，但两个等权对称噪声 \(e=1,-1\) 满足

\[
\frac{g(0,1)+g(0,-1)}2=0.
\]

`noisyDeltaAnchor1_gradient_nonzero_of_eps` 与 `noisyDeltaAnchor1_symmetric_mean_deriv_at_zero` 已验证这一“逐噪声非零、对称平均抵消”的分离。非零共同均值 \(\mu\) 时，平均表示梯度的瞬时零点为 \(z=(1+\sigma^2)\mu\)；它不是稳定点、实例区分定理或健康目标。

**裁决：**不得把 noisy score 写成严格 \(B=1\) 下可靠、确定、在期望/平均意义下可排除原点塌缩的主通道，不按该理由实施。该裁决不等价于“任何单次随机扰动或 SGD 噪声都无用”：直接更新 \(z\) 的理想化模型中，零均值随机步仍可增大 \(\mathbb E\|z\|^2\)；真实共享编码器是否受益需单独验证。若未来仍研究随机噪声版本，只能作为辅助扰动，重新推导实际噪声分布、mean 因子、score 近似误差和参数梯度，并由真实实验验证；不能引用上述单次 \(e\ne0\) 结论宣称期望逃逸。输入特定目标回归与真实时间差分目标是仍可验证的不同候选，但共享编码器中的时间梯度可能抵消，不随本否定一并归档。


<!-- 拆分前 math.md 的文首说明，仅作历史背景。 -->

# 多阶段潜空间推理多模态模型：端到端架构与数学基础（含核心命题验证）

> 本文按「端到端四阶段流水线」组织：**阶段一编码（§2）→ 阶段二对齐与推理（§3）→ 阶段三解码（§4）→ 阶段四自反馈修正（§5）**。§2.2（JEPA 表征学习）的公式与当前实现（`model/`、`training/` 各模块）对齐；§4.1 Flow Matching 速度场 $v_\psi$ 的欧氏 OT 基线已实现（[flow.py](file:///home/simon-ma/JEPA/model/flow.py) 的 `VelocityField`），测地整流 / RFM（§4.1.6–4.1.8）仍为规划；§2.1、§2.7、§3 引入的 $W, I, V, Y, \phi, M, \Omega, \Psi, E^I, E^V, E^A, R_I, R_V, R_A, K, e_t$ 是概念量，对应 [`plan`](file:///home/simon-ma/JEPA/.trae/plan_mosaic_text_unified_lossy_channel.md) 的 P1–P8，本脚本暂不实现。

---



<a id="math-L2276"></a>
##### 方向 E（已排除，不进入 Lean）：MoCo 式 target 表征队列

存 target 编码器历史表征的 FIFO 队列用于统计估计。但仓库已把「存原始投影张量」列为项目 9 死路（陈旧掩盖）：target 是 online 的动量副本（慢更新），塌缩时 target 也会塌缩（只是慢），队列迟早填满塌缩样本 ⇒ 统计趋于塌缩态 ⇒ 损失被掩盖为 0。E 与项目 9 同根因，按 AGENTS.md「否定结论即停止」**不实施、不形式化**。留此说明以备未来若引入固定锚 / 外部参考（使队列统计不随模型塌缩）时重新评估。


<a id="math-L2446"></a>
<a id="sec-2.2.14.15"></a>
#### 2.2.14.15 双份 M̄ 可行性审计：私有矩 + 跨模态共享矩（推导 + Lean 验证，否定结论）

> **动机**：在保留每模态私有 $\bar M_m$ 的同时，额外维护一份全模态共享矩 $\bar M_{\text{shared}} = \mathrm{merge}(\bar M_{\text{image}}, \bar M_{\text{text}})$，以期获得（1）小 batch 统计稳定、（2）强制 $Z$ 公共边际、（3）捕获跨模态联合塌缩、（4）新模态迁移。本节只做数学推导与 Lean 可行性验证，**不实现代码**；若 Lean 给出否定结论，按 AGENTS.md 规则 3 停止实施。


<a id="math-L2450"></a>
<a id="sec-2.2.14.15.1"></a>
##### 2.2.14.15.1 形式化设定

共享矩就是把两模态的充分统计量做 Chan 合并，标量（逐维度）核恰好是仓库已有的 [`pooled_var`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/CumulativeMemory.lean#L372-L373)：对维度 $j$，

$$
\sigma^2_{\text{shared}}
= \frac{n_i\,\sigma^2_i + n_t\,\sigma^2_t}{n_i+n_t}
+ \frac{n_i n_t}{(n_i+n_t)^2}\,(\mu_i-\mu_t)^2
= w_i\sigma^2_i + w_t\sigma^2_t + w_i w_t(\mu_i-\mu_t)^2,
\qquad w_m=\frac{n_m}{n_i+n_t}.
$$

末项即全方差公式（law of total variance）的组间项，已由 [`AcBufferH.law_total_variance`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/ReadoutCollapse/AcBufferH.lean#L91-L92) / [`pooled_recovers_between`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/ReadoutCollapse/AcBufferH.lean#L195) 形式化，**不重复证明，直接引用**。健康判据沿用 VICReg 风格：目标 $\tau>0$，模态 $m$ 在维度 $j$ 健康 $\iff \sigma^2_{m,j}\ge\tau$；塌缩 $\iff \exists j,\ \sigma^2_{m,j}<\tau$。


<a id="math-L2464"></a>
<a id="sec-2.2.14.15.2"></a>
##### 2.2.14.15.2 命题 S1：私有健康时共享必然健康 ⇒ 共享无增量检测信息

**命题 S1**（`s1_shared_healthy_if_private_healthy`）：若 $\sigma^2_i\ge\tau$ 且 $\sigma^2_t\ge\tau$，则 $\sigma^2_{\text{shared}}\ge\tau$。

*证明（纯 $\mathbb R$ 代数）*：组间项 $w_i w_t(\mu_i-\mu_t)^2\ge0$，故
$\sigma^2_{\text{shared}}\ge w_i\sigma^2_i+w_t\sigma^2_t\ge w_i\tau+w_t\tau=\tau$。$\blacksquare$

**推论（好处 3 证伪）**：只要 per-modality 健康成立，共享健康自动成立——$\bar M_{\text{shared}}$ 对"塌缩与否"提供的信息**不超出**私有矩。用户期望的"图像和文本互相坍缩到一条线、各自 var 健康但跨模态结构退化"是**联合分布**性质（$\mathbb E[(z_i-\mu_i)(z_t-\mu_t)^\top]$ 或 CCA），不是混合边际矩能表达的。混合边际 $\sigma^2_{\text{shared}}$ 对这种模式**不可见**。


<a id="math-L2473"></a>
<a id="sec-2.2.14.15.3"></a>
##### 2.2.14.15.3 命题 S2：共享能掩盖塌缩 ⇒ 不可作健康判据 / 损失驱动器（核心否定）

**命题 S2**（`s2_shared_masks_collapse`）：存在构型使**两模态完全塌缩**（$\sigma^2_i=\sigma^2_t=0<\tau$），但 $\sigma^2_{\text{shared}}\ge\tau$（共享报告健康）。

*证明（构造性反例）*：取 $\tau>0$，$n_i=n_t=1$，两模态均为常数（$\sigma^2=0$），取 $\mu_i=2\sqrt\tau,\ \mu_t=0$。则
$\sigma^2_{\text{shared}}=0+0+\tfrac12\cdot\tfrac12\cdot(2\sqrt\tau)^2=\tau\ge\tau$。两模态各自塌缩到常数，共享却达标。$\blacksquare$

这是"两个点质量的混合看起来分散"的失败——与上一轮修掉的 **pad 稀释矩估计同一失败族**（同质/异质污染物让矩统计虚假健康）。


<a id="math-L2482"></a>
<a id="sec-2.2.14.15.4"></a>
##### 2.2.14.15.4 对四条好处的逐条裁决

| 好处 | 裁决 | 依据 |
|---|---|---|
| 1. 小 batch 统计稳定 | **部分成立但对象错误**：$\sigma^2_{\text{shared}}$ 估计量方差更低（样本更多）为真，但它估的是**混合分布**，不是任一模态的真实边际——对 per-modality 反塌缩是错误目标。仅当把它当作与损失解耦的只读监测时，"更稳的监测信号"才有意义 | $\text{Var}(\hat\sigma^2)\propto 1/N$（经典统计，未形式化；不影响否定结论） |
| 2. 强制 $Z$ 公共边际 | **证伪**：强制 $\sigma^2_{\text{shared}}\ge\tau$ 不蕴含 $\sigma^2_i,\sigma^2_t\ge\tau$（S2 反例：共享 $=\tau$ 而两者 $=0$）。共享边际正则化不能保证各模态健康，反而能掩盖它 | S2 |
| 3. 捕获跨模态联合塌缩 | **证伪**：S1 表明共享健康被私有健康蕴含，健康区无增量信息；S2 表明塌缩区共享反而误报健康。跨模态联合塌缩需联合统计量（配对样本的跨模态协方差 / CCA），混合边际不可见 | S1 + S2 |
| 4. 增量训练 / 新模态迁移 | **弱成立**：共享银行模态无关，可作新模态初始种子——属工程便利，非数学必要 | 工程判断，非命题 |


<a id="math-L2491"></a>
<a id="sec-2.2.14.15.5"></a>
##### 2.2.14.15.5 与命题 M5 的交互 + 可行性结论

命题 M5（`m5_family_excludes_collapse`，§2.2.14.5）的塌缩排除保证依赖**逃逸损失由 per-modality 私有矩驱动**。把 $\bar M_{\text{shared}}$ 加入后：

- 若 $\bar M_{\text{shared}}$ **驱动新增逃逸损失项**：S2 构型下该项损失 $=0$（共享健康）⇒ 不提供逃逸力 ⇒ **不加强**反塌缩保证；
- 若 $\bar M_{\text{shared}}$ **替换或门控** per-modality 损失 / $\lambda_m$：S2 构型下塌缩被误判健康 ⇒ **破坏** M5 的塌缩排除保证，与 [§8.6](archive.md#sec-8.6) 模态饥饿风险同向。

**可行性结论**：同时维护私有 $\bar M_m$ + 共享 $\bar M_{\text{shared}}$，作为**与损失解耦的只读监测仪**在数学上可行，但：(a) 不提供私有矩之外的塌缩检测信息（S1）；(b) 一旦参与损失或门控就会掩盖塌缩（S2）；(c) 四条好处中 2、3 被证伪，1 仅对错误目标成立，4 为弱工程便利。额外全秩 $C_{[d\times d]}$ 的显存与 DDP 合并复杂度无相应收益支撑。

**按 AGENTS.md 规则 3（否定结论即停止）**：$\bar M_{\text{shared}}$ **不得**作为反塌缩损失驱动器或 $\lambda_m$ 门控信号落地。若确需跨模态联合塌缩监测，正确对象是**配对样本的跨模态协方差** $\Gamma=\mathbb E[(z_i-\mu_i)(z_t-\mu_t)^\top]$（其秩亏/对齐可检出"文本塌到图像流形"，即便边际健康）——这是独立对象，需另开推导 + Lean 门禁，不属于混合边际 $\bar M_{\text{shared}}$，本节不展开。


<a id="math-L2502"></a>
<a id="sec-2.2.14.15.6"></a>
##### 2.2.14.15.6 Lean 门禁

| 命题 | 内容 | 依赖 | Lean 定理 | 状态 |
|---|---|---|---|---|
| **S1**（§2.2.14.15.2） | $\sigma^2_i\ge\tau\land\sigma^2_t\ge\tau\Rightarrow\sigma^2_{\text{shared}}\ge\tau$（共享无增量检测信息） | `pooled_var` 代数 | `SharedMemoryMasking.s1_shared_healthy_if_private_healthy` | ✅ 已证 |
| **S2**（§2.2.14.15.3） | 存在构型：$\sigma^2_i=\sigma^2_t=0<\tau$ 但 $\sigma^2_{\text{shared}}\ge\tau$（共享掩盖塌缩） | `pooled_var` + `Real.sqrt` | `SharedMemoryMasking.s2_shared_masks_collapse` | ✅ 已证 |

Lean 形式化文件：[`AntiCollapse/SecondOrder/SharedMemoryMasking.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/SharedMemoryMasking.lean)（namespace `SharedMemoryMasking`），无 sorry / 无新增公理，`lake build LeanMath.AntiCollapse.SecondOrder.SharedMemoryMasking` 构建通过。


<a id="math-L2810"></a>
<a id="sec-2.6"></a>
### 2.6 不可压缩内容的生成元化压缩

> **【归档状态 · 已移除】** 本节的 rho 压缩、私有 $M$、码率控制与实现记录已归档，仅有历史追溯或重新提案价值。**但“$Z$ 连续、不引入语义量化瓶颈”仍是 [current-contract.md](current-contract.md) §1 的独立硬约束，不随本节归档而失效。**

§2.5 的 DIB 预设"存在 $H(Z\mid Y)$ 可丢"。但当样本是已被人类压到极致的**定理/公理**时，$H(Z\mid Y)\approx 0$——没有无关细节可挤，再套信息瓶颈 $I(X;Z)\le R$ 会把 $I(Z;Y)$ 一起切掉。此时必须换思路：**不可压缩的只是"陈述文本"，不是"内容"**。一个公理的可预测性不在它自身句子里，而在它作为**生成元**产生的轨道里（它推出整个理论）。于是"压缩不可压缩内容"的正确对象不是那个句子，而是"把它识别成生成元"。

**信息论判断。** 把内容拆成"种子" $S$ 与"轨道" $O$（推论）：$H(\text{内容})\approx H(S)+H(O\mid S)$，且轨道可预测 $H(O\mid S)\to 0$（给定种子，推论被决定）。于是压缩 = **存储 $S$、按需生成 $O$**，码率从 $H(\text{内容})$ 降到 $H(S)$。这正是"规律折叠成转移算子"（§3.5）的压缩版：定理 = 算子空间 $\Omega$ 的一个生成元，其轨道由 $\Psi_h$ 重新生成、从不存储。

**两条途径与成熟方案。**

1. **自适应压缩率（成熟）**：按样本熵分配码率，高熵样本不硬压。神经压缩的**熵模型**天然内容自适应——码率 $-\log p(\hat z)$，不可压缩内容熵高、自动获得更多比特。落地件：Ballé et al. 2018（scale hyperprior）、Minnen et al. 2018（autoregressive priors）、Choi et al. 2019（conditional autoencoder 的 per-sample rate $\lambda$）。本框架对应：把码率分配做在 **token 层的丢/留与比特门控**上（见下文「创新编码」），而**不是**对潜空间 $Z$ 追加量化瓶颈——$Z$ 是浓缩后的精华，不再二次有损（见下文「接口契约」）。
2. **填充再压缩 = 生成元识别（半成熟）**：把种子展开成可预测轨道（"填充"），再压缩回种子（"再压缩"）。原型是 **DreamCoder**（Ellis et al. 2021，wake-sleep 库学习：学可复用原语库即生成元）；理论地基是 **MDL / Kolmogorov 复杂度**（最短描述 = 最短生成程序）。本框架对应：§3.7 的显式 CoT（展开）与折叠（压缩）。

**离散 token 场景：变速率压缩的两种形态。** 上文的"变速率压缩"（Ballé 式）原为连续信号设计，搬到 token 数据要区分两种形态：

1. **无损 token 压缩 = 语言模型 + 算术编码**。离散数据的熵模型就是语言模型 $p(x_i\mid x_{<i})$（categorical/softmax），码率 $R=-\sum_i\log p(x_i\mid x_{<i})$ 即每 token 的 NLL；"变速率"自动发生——可预测 token 花少比特、意外 token 花多比特，无需显式 $\lambda$。这是香农"预测=压缩"的离散域原生形态，LLM 训练已在隐式地做；依赖建模从"超先验捕空间依赖"退化为"自回归上下文捕序列依赖"。
2. **有损 token 压缩 = token 层的 $\rho$ 残差压缩，$Z$ 不量化**。token 已是离散、无连续潜变量可量化，故 Ballé 式管线不直接作用于原始 token；有损发生在**输入 token 层**，而非其后的潜空间：

$$x \xrightarrow{\ \text{按 }\rho\text{ 丢/留}\ } \tilde x \xrightarrow{\ E\ } Z\ (\text{精华，连续}) \xrightarrow{\ g\ } \hat x.$$

丢/留与比特由冗余度 $\rho=\|v-Mk\|^2$ 决定（见下文「创新编码」）；token 通道走无损（LM 熵模型），token 层走有损，$Z$ 完整保留。

**接口契约：$Z$ 保持连续，不施加量化瓶颈 $Q$。**（注：本节讨论的语义量化器 FSQ/VQ/RVQ 仅为备选参考，**非强制约束**；主表征路径以连续 $Z$ 为准。）三条理由：

1. **$Z$ 是精华，量化即二次有损**：本节的目标是让 $Z$ 完整承载 $I(Z;Y)$；若再对 $Z$ 施加 FSQ/VQ/RVQ，等于在已压好的精华上再砍一刀，与"有损只发生在 token 层"的定位直接矛盾。
2. **§4 的 Flow 阶段要求连续潜变量**：线性路径 $z_t=(1-t)z_0+tz_1$ 与速度场 $v_\psi$ 的连续回归都要求 $z_1\in\mathbb R^{L\times d}$；$Z$ 一旦离散化，生成退化为离散序列建模，串行深度从 $O(N)$ 恶化到 $O(L)$（§4.3(a)）。
3. **§3 的推理要求连续可微**：状态依赖算子 $\Psi_h$（§3.5）与 CoT 轨迹复合（§3.7）都在连续表征上做；离散瓶颈切断梯度，破坏不动点收敛性质。

编码器 $E$ 取 Transformer 或 Mamba（SSM）均可，**输出都是连续 $Z$**——SSM 里的 "discretization"（ZOH 数值离散化）是微分方程的积分步长处理，不是把输出变成离散符号。若确有存储/传输需求，要区分两类**性质不同的量化**：

1. **语义量化（FSQ / VQ / RVQ）**：把连续 $Z$ 映射到**有限码本索引**，改变表征语义、破坏连续可微，故不作主表征路径上的常设瓶颈，但**保留为备选测试方案**——是否在某处启用、对 loss 与下游的影响如何，需实测观察后再定。两种用法：(i) 作**序列化格式层**（仅落盘/传输时启用，读入后立即反量化回连续 $Z$，要求 $\|\hat Z-Z\|$ 低于阈值）；(ii) 作**实验性瓶颈**（在 §3/§4 某处插入，观察不动点/生成质量的退化幅度，若性价比可接受则保留）。
2. **数值精度量化（FP16 / FP8 / FP4，按需选择）**：只降浮点位宽、**保留 $Z$ 仍是连续实数**，是"运算/传输/存储层面的位宽压缩"而非"语义瓶颈"。位宽越低，$Z$ 的实际比特消耗越小，代价是数值精度与可微稳定性越弱。**可分层混合精度**——编码器层、表征层（$Z$ 与 $\Psi_h$）、解码器层不必统一精度，各自独立选择；判据是"哪层参数容量大、哪层降精度对 loss 的边际影响小（性价比高）"：对容量大且对精度不敏感的层优先降位宽（FP8/FP4），对承载关键语义/长程依赖的层保留高精度（FP16/BF16）。

两者都不改变主契约"$Z$ 全程连续、语义不量化"：语义量化是可测试的**备选方案**（实测证明某处瓶颈的 loss 代价可接受才保留），数值精度量化只降位宽、不改语义、且可按层差异化精度。量化瓶颈 $Q$ 属于实现现状，按本契约应降级为可选的 I/O 组件，主表征路径以连续 $Z$ 为准。

**熵是码率信号，可约损失才是取舍信号。** 前面用 $H(Z\mid Y)$ 表述"丢什么"，但没给出"如何测什么该留"。操作性判据要区分两个角色，**熵≠显著性**：

1. **熵 → 码率分配（rate）**：$H[p]$ 决定给每个 token/潜变量多少比特（变速率压缩），这是 Shannon 的原始用途——低熵少给比特、高熵多给比特；
2. **可约损失 → 取舍/写入判据（salience）**：决定"这块信息值不值得占容量"，用 $\Delta(z)=\mathrm{KL}(p^*\Vert p_{\theta,M})-\mathrm{KL}(p^*\Vert p_{\theta,M\oplus z})$（写入前后、同一验证集上的 loss 差）。

**"测差值、别估熵"是可约损失的操作核心**：$\ell_t=\ell^*_t+r_t$，不可约 $\ell^*_t$ 即条件熵 $H(x_t\mid c)$，可约 $r_t$ 即 KL 散度。但"不可约"是**相对的**——$H(x_t\mid c)=H(x_t\mid c,M)+I(x_t;M\mid c)$，第二项正是表征/记忆能吃掉的部分。这把 §2.1 命题 1 的"有损"从绝对损失修正为"相对当前表征容量的损失"，也把 $I(Z;Y)$ 精确化：**"该留的信息"不是绝对熵，而是"当前表征容量能消掉的那部分可约损失"**。

**可约损失的五种可计算估计。** 核心要求：验证集必须是"未来/他处"的，不能是刚写进去的内容本身：

| 方法 | 公式/做法 | 成本 | 适用 |
|---|---|---|---|
| (1) 重放集差分（金标准） | 维护 buffer $B$，写前后各算一次 loss 差 | $2|B|$ 前向 | 离线/批量 |
| (2) 前视窗口（最便宜） | 写完后在接下来 $W$ 个 token 上算 loss 差 | 无需 buffer | 在线 |
| (3) 双模型差分 | 带/不带记忆两次前向的 loss 差 | (1) 的特例 | 无 buffer 对照 |
| (4) 熵分解上界 | $H_{\text{tot}}-H_{\text{alea}}=\mathrm{MI}$（dropout 采样） | 单前向 | 粗筛 |
| (5) 经验条件熵查表 | 后缀数组统计下一 token 经验分布熵 | 高 | 离线校准 |

其中 (4) 的 $\mathrm{MI}=H[\frac1K\sum_k p_k]-\frac1K\sum_k H[p_k]$ 是"更多数据能消掉多少"的上界，不完全等于"更多容量能消掉多少"。

**比特预算。** 统一单位：$\Delta$ 用 nat，除以 $\ln 2$ 得 bit；理想校准下 $\Delta(\text{bits})\approx I(M;x_{\text{future}}\mid c)$，与目标对齐；每比特收益 = $\Delta/\text{bits}(z)$，按此贪心/背包分配。判据：$\Delta(z)-\lambda\cdot\text{bits}(z)>0$ 才写。

**与本框架的两处对齐**：(1) "测差值"就是 §5 的创新 $e=\hat Z-\tilde Z$ 与 §3.7 的一致性损失 $\mathcal L_{\text{consist}}$ 的同一原理——不可约项抵消后，剩下的差值正是可约/可改进部分；(2) attention sink 反例（低熵但关键）印证"生成元识别"——种子可能低熵，但绝不可因低熵而丢弃；熵只能决定码率、不能决定去留。现成机制（DeltaNet 的 $v-Mk$、Titans 的 surprisal 门控 + momentum/decay）都是"可约损失单步估计 + 预算 + 衰减"的组合，与本节三步方法论同构。

**本文概念与本框架的映射。**

| 本文概念 | 框架已有件 | 对应 |
|---|---|---|
| token 残差 $\rho=\|v-Mk\|^2$ | delta rule 中间量 | 冗余度/可约损失的单步代理 |
| token 层丢/留掩码 | 记忆 $M$ + 掩码 gather | 按 $\rho$ 决定丢留与比特 |
| "测差值" | §5 自反馈、§3.7 $\mathcal L_{\text{consist}}$ | 不可约项抵消的同一原理 |
| 下游 loss 增量 | §5 自反馈闭环 | 失真度量 |
| 生成元/轨道 | 算子空间 $\Omega$、$\Psi_h$ | 存算子、按需生成轨道 |

**创新编码（修正）：token 层残差压缩，$Z$ 是完整精华。** 有损压缩发生在 **token 层**，不是潜空间——$Z$ 是编码器已压好的精华 $I(Z;Y)$，不该再损失；该丢的是 token 层的冗余：

```
token x ──► [写进记忆 M] ──► 残差 ρ = ‖v − Mk‖² ──► 按 ρ 决定丢/留 ──► x̃ ──► E ──► Z(精华，完整)
```

判据是**冗余度 $\rho=\|v-Mk\|^2$**（给定记忆后还重建不了多少），不是注意力——注意力与重要性**反相关**（attention sink、高频虚词注意力高却无内容，实体词注意力低却是关键）。$\rho\approx0$ 说明已被记忆吸收、可丢；$\rho$ 大说明不可预测、必须留。

**先写后压。** token 先写进记忆，再算 $\rho$ 当失真，按 $\rho$ 决定留不留、留几比特：

$$b_t=\mathrm{clamp}\big(a\log\tfrac{1}{p(\rho_t)}+c\,H(x_t\mid\text{rest}),\ b_{\min},b_{\max}\big),\qquad \mathrm{keep}_t=(\rho_t>\epsilon_\rho)\lor\mathrm{is\_sink}(t).$$

（$H_{\text{cond},t}>\epsilon_H$ 不单列：实现取 $H(x_t\mid\text{rest})\approx\rho_t/\mu$（见下文「标定」），与 $\rho_t>\epsilon_\rho$ 单调冗余；真要估计条件熵需逐 token 语言模型的 NLL，与「测差值、别估熵」相冲突，故仅在未来接入逐 token LM 时作为独立判据预留。）

$\rho$ 是 delta rule 的中间量，零额外前向。**压缩率内生自平衡**：$M$ 有空位 → 全吸收 → $\rho\approx0$ → 激进压缩；$M$ 满 → 旧信息被 decay 挤出 → 新 token $\rho$ 上升 → 自动保留更多——压缩器和记忆互为溢出区，稳态自动收敛。

**两个补丁**：(1) sink 保护——位置 0 和开头几个 token 硬编码不丢（softmax 泄洪口）；(2) ε 强制采样——每批保留 2–5% 低 $\rho$ 低熵 token，防"丢弃→学不到→loss 降不下→继续丢"的自我强化退化。**失真度量**用下游 loss 增量 $\Delta L_{\text{downstream}}=\mathbb E[\ell(x|\text{压缩后},M)-\ell(x|\text{原始},M)]$，不用重建 MSE。被丢 token 由解码器从骨架 $Z$ 随机填充——被丢的本来就是冗余，填充不改变大意。

**GPU 并行。** 判据 $\rho_t$ 是逐 token 标量，决策全是逐元素运算、无变长循环：

1. 并行写记忆 + 并行算 $\rho_t=\|v_t-M_{t-1}k_t\|^2$（记忆更新用线性注意力的**并行扫描**，串行深度 $O(\log L)$）；
2. 并行算 $b_t$（逐元素 `clamp`）与 `keep_t`（逐元素布尔掩码）；
3. 并行用 `keep_t` 掩码 gather 得到保留 token $\tilde x$；
4. $\tilde x$ 进编码器 $E$（Transformer 或 Mamba，均可并行）得连续 $Z$。

串行深度 = 记忆扫描 $O(\log L)$ + 决策 $O(1)$ + 编码器 $O(1)$，优于 Flow 的 $O(N)$、远好于自回归 $O(L)$（§4.3(a)）；$\rho$、$b$、`keep` 全 $O(1)$ 逐元素。唯一串行件仍是"编成比特流"的算术编码，本框架训练用可微代理、推理留掩码索引，两者都不碰。

**$b_t$ 与 $\epsilon_\rho$ 的标定（实现）。** 式 665 的两个量在无 next-token LM 的框架里如何取值：

1. **$p(\rho_t)$ 分布 → surprisal 用批内 z-score 代理**。$\log\frac1{p(\rho_t)}$ 需要 $\rho$ 的经验分布，但 $\rho=\|v-Mk\|^2$ 无闭式先验、且绝对量级随初始化 / `head_dim` / `beta` 漂移。操作上用**批内标准化**代理：$\log\frac1{p(\rho)}\approx(\rho-\mu)/\sigma$（$\mu,\sigma$ 为当前 batch 的 $\rho$ 均值/标准差）。它捕获的是"该 token 的 $\rho$ 偏离批内典型值多少"，即相对罕见度；未来可换滑动统计 / 软分位数得到更平稳的分布估计，但初始用批内 z-score 已够（冒烟验证：$b_t$ 落在 clamp 区间内）。
2. **$H(x_t\mid\text{rest})$ → 用 $\rho$ 自身代理**。§2.6 主张"测差值、别估熵"：条件熵 $H(x_t\mid c)$ 等价于 LM 的 NLL，本框架没有逐 token 语言模型，故不直接估计。但 $\rho$ 是单步可约损失代理，且预测误差是条件熵的上界（$\rho\ge H(x_t\mid\text{rest})$ 的代理意义），故取 $H\approx\rho/\mu$（$\rho$ 相对批内背景的倍数），与 surprisal 互补：surprisal 看"离群程度"、$H$ 代理看"绝对预测难度"。
3. **$\epsilon_\rho$ → 相对阈值，绝对阈值不可先验**。$\rho$ 的绝对量级依赖未标定的尺度，直接设固定绝对阈值会在不同 `head_dim`/初始化下失效。改用 $\epsilon_\rho=\mu+z\,\sigma$（$z$ 为相对 z-score）：$z=0$ 即批内均值，约保留半数高 $\rho$ token（冒烟测得 keep≈0.59，含 sink 与 ε 强制采样）。绝对阈值 `rho_eps>0` 仅作为下限兜底。

**中型规模 $z$ 的标定建议**：$z$ 越大越激进（保留越少），越小越保守。初始取 $z=0$（不预判分布偏斜），随后按 `keep` 比例与下游 loss 扫描 $z\in\{-0.5,0,0.5,1.0\}$；目标 keep 落在 30%–70%（配合 sink 保护与 $\epsilon$ 强制采样 2–5% 防自我强化退化）。压缩率内生自平衡（§2.6）：$M$ 满 → $\rho$ 升 → keep 自动升，稳态由 `rho_eps_keep` 与 $\epsilon_H$ 共同锚定。

**码率正则闭环（$R+\lambda D$）。** $b_t$ 不只是诊断量——把它作为码率正则项加进总损失：$\mathcal L_{\text{total}}\leftarrow\mathcal L_{\text{total}}+\lambda_\rho\,\frac1{BL}\sum_t b_t$（`rho_rate_weight`，默认 0 关闭，取在线编码器干净输入的 $b_t$ 均值）。最小化平均码率 $R$ 与重建失真 $D$ 构成经典率失真权衡，梯度经 $b_t\to\rho\to$ 记忆投影 $(k_q,k_v)$ 回传，使记忆学得更会吸收冗余（$\rho\downarrow\Rightarrow b_t\downarrow\Rightarrow$ 更省比特）。与「压缩率内生自平衡」互补：`keep` 门控决定**丢哪些**（salience），码率正则决定**留多少比特**（rate），二者合起来兑现式 665 的完整「可变码率」语义。

**自适应码率控制：$\lambda$ 的拉格朗日对偶上升（让 $\lambda$ 自调到命中 $R^*$）。** 上文把 $\lambda_\rho$ 当作固定超参（默认 0 关闭），这是「手动选一个码率权重」的特例。更原则的做法是把 $\lambda$ 视为率失真约束的拉格朗日对偶乘子，让它在线自收敛到命中目标码率 $R^*$：

$$\min_{x}\ D(x)\quad \text{s.t.}\quad R(x)\le R^*,\qquad \mathcal L(x,\lambda)=D(x)+\lambda\,(R(x)-R^*),\ \lambda\ge 0.$$

这里 $x$ 泛指编码器参数与记忆状态，$D$ 是下游失真、$R=\frac1{BL}\sum_t b_t$ 是平均码率。四条被 Lean 机械化的代数事实（[`lean-math/LeanMath/Encoder/RhoCompress.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/RhoCompress.lean)，`RhoCompress` 命名空间，全部无 `sorry`、无新增公理、纯实内积/代数）保证这条路线自洽：

1. **KKT 充分性**（`kkt_sufficient`）：若 $(x^*,\lambda^*)$ 满足「$x^*$ 极小化 $\mathcal L(\cdot,\lambda^*)$」$\wedge\,\lambda^*\ge0\,\wedge\,R(x^*)\le R^*\,\wedge\,$互补松弛 $\lambda^*(R(x^*)-R^*)=0$，则 $x^*$ 是 $\min\{D:R\le R^*\}$ 的最优解。这是「让 $\lambda$ 自调到命中 $R^*$」合法性的根基——只要内循环在当前 $\lambda$ 下把 $\mathcal L$ 压到最小，外循环把 $\lambda$ 调到让约束取等，最终解就是率失真最优。
2. **对偶超梯度方向正确**（`dual_supergradient`）：若 $x_\lambda$ 极小化 $\mathcal L(\cdot,\lambda)$，则 $(R(x_\lambda)-R^*)$ 是凹对偶 $q(\lambda)=\min_x\mathcal L(x,\lambda)$ 的超梯度：$q(\lambda')\le q(\lambda)+(\lambda'-\lambda)(R(x_\lambda)-R^*)$。因此「$R>R^*\Rightarrow$ 增大 $\lambda$、$R<R^*\Rightarrow$ 减小 $\lambda$」是正确的上升方向。
3. **投影更新的不动点 $=$ KKT 互补松弛**（`update_fixedpoint_implies_cs`）：用投影超梯度上升
   $$\lambda\leftarrow \max\!\big(0,\ \lambda+\eta\,(R(x_\lambda)-R^*)\big),\qquad \eta>0,$$
   则任何不动点 $\lambda^*$ 自动满足 $R(x^*)\le R^*$ 且 $\lambda^*(R(x^*)-R^*)=0$；再由 `kkt_sufficient` 即得最优。迭代收敛到不动点是投影超梯度上升的标准结论（凹对偶 $+$ Lipschitz 超梯度，列为已知标准结果，未在 Lean 中形式化收敛速率）。
4. **鞍点刻画**（`saddle_implies_kkt`、`saddle_implies_primal_optimal`）：$\mathcal L$ 的鞍点恰是约束问题的解——原极小 / 对偶极大同时成立。

单调性根基（梯度方向确实指向「省比特」）由同文件的实现侧定理保证：`keep_antitone_in_z`（$z\uparrow\Rightarrow$ keep 更难满足，$z$ 是有效压缩旋钮）、`b_monotone_in_rho` 与 `meanRate_monotone_in_rho`（$\rho\downarrow\Rightarrow b\downarrow\Rightarrow R\downarrow$，记忆吸收冗余则码率下降）。残差几何侧 `rho_nonneg` / `rho_zero_iff` / `rho_pythagorean`（$\rho=0\Leftrightarrow v$ 被精确重建；预测与残差正交时 $\|v\|^2=\|p\|^2+\rho$）给出 $\rho$ 作为冗余度的语义正当性。

**与本契约的兼容性**：自适应 $\lambda$ 只调整码率正则项的权重（标量 $\lambda_\rho$ 从常数变成在线更新量），**不改动 token 层的丢/留机制（式 665）、不改动 $b_t$ 的标定、不对潜空间 $Z$ 施加任何量化瓶颈**。因此 $Z$ 全程连续、反塌缩约束（§2.1）与 §3/§4 的连续可微要求均不受影响——$\lambda$ 是损失函数上的一维旋钮，不是表征路径上的结构改动。固定 $\lambda$（当前实现，`rho_rate_weight` 默认 0）是该方案 $\lambda$ 取常数的退化情形；将其升级为在线更新只需在 `training/losses.py` 的码率正则处用批内 $R$ 的滑动均值驱动上式，属后续可选实现，本轮仅固化数学契约与形式化验证。

**记忆维度 $D$ 的扩展策略。** 记忆矩阵 $M$ 的 k/v 维度 $D$（=`rho_head_dim`，默认 64）类比 Transformer 的 head_dim：它是**冻结的单头宽度**，不随主干宽度 $d_{\text{hidden}}$ 缩放（中型 0.3b–7b 全程 $D=64$）。$M$ 是 $D\times D$ 方阵、秩 $\le D$，故 $D$ 决定「单头容量」。$D$ 太小只降低压缩率（$M$ 易满 → $\rho$ 上升 → 多保留），不损害正确性；需要扩展的是「总容量」，靠**加 head**（多份独立 $M$，各 $D=64$）而非放大 $D$——放大 $D$ 是 $O(D^2)$ 显存平方增长，加 head 是线性。

**并行路径选择。** 因 $D=64$ 冻结，精度优先路径（矩阵仿射并行扫描，直接矩阵连乘、无求逆，显存 $O(BLD^2)$）在 $D=64$ 下可接受，故为默认实现（`psco.associative_scan_mat`）。显存优先路径（DeltaNet chunked / WY 低秩，$O(BLD)$）仅在 $D$ 需放大时才有必要，现仅记录不实现。

**自推方法论（三步，复用本框架已有件）。**

1. **不可压缩性检测**：读 token 层的条件熵 $H(x_t\mid c)$（等价于 LM 的 NLL）与残差 $\rho_t$，超阈值判为"种子"（定理）而非"描述"，决定走 IB 还是走生成元路线；
2. **存储生成元而非轨道**：种子存入 $\Omega$ 作为生成元，轨道由 $\Psi_h$ 按需生成，码率封顶在 $H(S)$；
3. **自适应码率兜底**：半压缩内容（有冗余但不多）回落到变速率熵模型，纯种子则不再尝试压下去。

一句话：**可压缩内容丢 $H(Z\mid Y)$、留 $I(Z;Y)$（IB）；不可压缩内容本身就是 $I(Z;Y)$ 的种子、丢无可丢，正确操作是识别成生成元、存算子按需生成轨道。有损只发生在 token 层（按 $\rho$ 丢冗余），潜空间 $Z$ 全程连续、不设量化瓶颈。**

**多模态下的私有记忆 M：模态内有损、跨模态统一在 Z。** 当通道多于一个（图像、文本、触觉、控制…）时，记忆 $M$ 的归属决定扩展性。结论是 **$M$ 模态内私有，跨模态统一留给 $Z$**：$\rho=\|v-Mk\|^2$ 判的是「观测冗余」（同一模态内已被记忆吸收的信息），而「语义冗余」（图像和文本说同一件事）应靠 §3.2 的对齐损失在 $Z$ 层挤掉，不该提前到 token 层——不同模态的 token 语义空间不同、不可直接比，共享 $M$ 会容量争抢 + 灾难性遗忘：

```
触觉 x ─► M_触觉(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┐
视觉 x ─► M_视觉(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┼─► Z(跨模态共享潜空间)
文本 x ─► M_文本(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┘
```

这正是 §2.8「薄接口 + 厚共享主干」的实例：物理翻译层与私有 $M$ 是「薄」的（模态特化），主干 $E$ 与潜空间 $Z$ 是「厚」的（全模态共享）。新模态接入 = 薄前端 + 私有 $M$ + 头，纯增量，共享主干与潜空间不动；接入顺序与锚定策略见 §3.4 的 PAC。


<a id="math-L2954"></a>
<a id="sec-2.6.1"></a>
#### 2.6.1 推理路径关闭 $\rho$ 压缩：训练—推理解耦与 batch 无关性

**改动**。把编码器前向的 `rho_active` 默认值从 `True` 改为 `False`（[`model/encoder.py`](file:///home/simon-ma/JEPA/model/encoder.py) `VisionEncoder.forward` L491、`TextEncoder.forward` L571）。效果：
- **推理 / 评估入口**（不显式传 `rho_active`）→ 默认 `False` → `RhoCompressor` 走恒等分支（[L326–330](file:///home/simon-ma/JEPA/model/encoder.py#L326-L330)：返回原始 `x`、`keep` 全 `True`、`rho=b_t=0`），不丢 token、不产生码率信号、不用批内统计。
- **训练路径不受影响**：训练由 curriculum 显式传值（[`training/train.py` L153](file:///home/simon-ma/JEPA/training/train.py#L153) `rho_active = t >= curriculum_rho_start`、[`training/losses.py` L404](file:///home/simon-ma/JEPA/training/losses.py#L404) `gates["rate"] > 0`），S1 关闭、S2+ 开启，行为完全不变。
- 现有 `dev/` 诊断脚本已全部显式传 `rho_active=False`（评估时关），说明实践中推理本就该关；默认 `True` 是历史遗留，导致**任何不显式传参的生产推理入口都会走批内统计压缩**。

这是把前文讨论的「有损压缩路径（推理）与增量记忆 / 学习路径解耦」落到最小第一步：先让推理路径不再做有损压缩。学习路径的累积记忆（M̄）是后续更大改动，本节只固化「推理默认关」的数学契约。


<a id="math-L2963"></a>
##### 命题 E1（训练—推理路径解耦：推理开关不改变训练率失真最优性）

训练损失 $\mathcal{L}$ 的计算图只经过**训练前向**（显式传 `rho_active`，由 curriculum 决定开/关）；推理前向（默认 `rho_active=False`）不参与 $\mathcal{L}$、不反传梯度。把决策空间从训练参数空间 $X$ 扩大为 $X\times I$（$I$ 为推理开关，取 `{off, on}` 或更一般的推理映射参数），失真 $D$ 与码率 $R$ 只投影到 $X$ 分量、不依赖 $I$：

$$D(x,i)=D(x),\qquad R(x,i)=R(x).$$

**结论**：率失真 KKT 充分性（`RhoCompress.kkt_sufficient`）与推理开关 $i$ 无关——若 $(x^*,i_1)$ 满足 KKT，则对任意 $i_2$，$(x^*,i_2)$ 也满足且同为原始最优。因此推理默认关闭不改变训练最优解 $x^*$、不改变命题 B2（阈值调制保 KKT 结构）与 B3（反馈符号一致）在学习路径的适用性。

**证明**（Lean：`InferenceCompress.kkt_invariant_under_inference_switch`，无 `sorry`）。`IsMinimizer` 展开为 $\forall p\in X\times I,\ L(x^*,i_1)\le L(p)$，而 $L(x^*,i_1)=D(x^*)+\lambda(R(x^*)-R^*)=L(x^*,i_2)$，故该条件等价于以 $(x^*,i_2)$ 为极小元；可行性 $R(x^*,i_2)=R(x^*)\le R^*$ 与互补松弛 $\lambda(R(x^*)-R^*)=0$ 同样不依赖 $i_2$；由 `kkt_sufficient` 得 `PrimalOptimal` 在 $(x^*,i_2)$ 成立。$\square$

> 计算图层面的论证（prose，非 Lean）：推理前向在 `torch.no_grad()` / `eval()` 下执行，不构建反传图，$\nabla_\theta\mathcal{L}$ 中不存在经推理映射的项；故梯度、参数更新、收敛性均与推理默认值无关。E1 是这一事实在率失真 KKT 代数上的精确化。


<a id="math-L2993"></a>
##### 命题 E3（关闭推理压缩不破坏 $Z$ 连续契约）

`active=False` 时 `RhoCompressor` 返回恒等 `x`（[L326–330](file:///home/simon-ma/JEPA/model/encoder.py#L326-L330)）。恒等映射连续、非量化 ⟹：
- $Z$ 全程连续（§2.6 接口契约）不受影响，反而比有损路径更简单（无 `torch.where` 分支）。
- 不引入命题 1 的量化瓶颈（无有限码本）。
- 反塌缩约束（命题 9 / P3，§2.2）作用于训练路径的表征，推理路径不参与其计算图（E1）⟹ 不受影响。

> E3 为契约核对（prose），恒等映射的连续性是 mathlib 基本事实，未单独列为 Lean 定理（其代数内容已被 E1 的解耦覆盖）。


<a id="math-L3002"></a>
##### 与增量学习的关系

本节是「小 batch 支持」的必要第一步：推理表征 batch-invariant 是增量式评估与部署的前提。但它**不解决**训练侧的小 batch 统计噪声（VICReg var/cov、IPR、DINO centering 等仍依赖批内统计）——那是学习路径累积记忆 $\bar M$ 的职责（审计、设计方向与 Lean 门禁见 **§2.2.14**）。本节只确保：即使训练侧还在用批内统计，**推理输出不再被批内统计污染**。

<a id="math-L2975"></a>
##### 命题 E2（有损推理引入批内统计依赖 ⇒ 推理必须关闭压缩）

有损推理的 keep 判定依赖**批内**统计（[`encoder.py` L334–335](file:///home/simon-ma/JEPA/model/encoder.py#L334-L335)、[L343](file:///home/simon-ma/JEPA/model/encoder.py#L343)、[L353](file:///home/simon-ma/JEPA/model/encoder.py#L353)）：

$$\mu=\mathrm{mean}_t\rho_t,\quad \sigma=\mathrm{std}_t\rho_t,\quad \epsilon=\mu+z\sigma,\quad \mathrm{keep}_t=(\rho_t>\epsilon).$$

**结论**：同一样本 $\rho_0$ 出现在不同 batch 中时，$\mu,\sigma$ 不同 ⟹ $\epsilon$ 不同 ⟹ keep 决策可翻转 ⟹ 推理输出 $\tilde x$ 依赖 batch 组成。这使推理表征不是 batch-invariant 的——同一输入在不同 batch 里得到不同表征，是小 batch 下推理不稳定的根因之一，也与「增量学习要求小 batch 推理可靠」直接冲突。

**证明**（Lean：`InferenceCompress.lossy_inference_batch_dependent`，构造 witness，无 `sorry`）。取 $z=\tfrac12$、样本冗余度 $\rho_0=3$：
- batch $\mathcal{B}_1=[3,3]$（另一样本同为 3）：$\mu_1=3,\ \sigma_1=0,\ \epsilon_1=3$，$\mathrm{keep}=(3>3)=\text{False}$ → **丢弃**。
- batch $\mathcal{B}_2=[3,0]$（另一样本为 0）：$\mu_2=\tfrac32,\ \sigma_2=\tfrac32,\ \epsilon_2=\tfrac32+\tfrac12\cdot\tfrac32=\tfrac94$，$\mathrm{keep}=(3>\tfrac94)=\text{True}$ → **保留**。

同一样本 $\rho_0=3$ 在 $\mathcal{B}_1$ 被丢、在 $\mathcal{B}_2$ 被留 ⟹ 有损推理输出随 batch 翻转。$\square$

**对照**（Lean：`InferenceCompress.identity_inference_batch_invariant`）：关闭压缩后推理为恒等映射 $\tilde x=x$，输出等于输入、与 $\mu,\sigma$ 无关 ⟹ 任意两个 batch 给出相同表征。即关闭推理压缩**消除**了 E2 构造的 batch 依赖。

> 诚实边界：E2 只证明「存在 batch 使输出翻转」，不量化翻转概率或对下游任务的影响幅度（后者需实验）。witness 用的是总体标准差（除以 $N$），与 `torch.std` 的贝塞尔修正（除以 $N-1$）在 $N\ge2$ 下仅差常数因子，不改变存在性结论（`norm_num` 已验证修正版同样翻转：$\mathcal{B}_2$ 修正 $\sigma=\sqrt{9/2}$，$\epsilon\approx2.56<3$ 仍 keep）。


<a id="math-L3320"></a>
<a id="sec-2.11"></a>
### 2.11 跨模态训练速率对齐：编码器侧的统计同空间改造（方向 A / B / C 与统一方案 D）

> **【归档状态 · 已移除】** 本节及其 .0–.6 已归档：rho、私有 $M$ 与统计调制的实现均已删除，仅有历史追溯或重新提案价值，不是当前候选或实现依据。方向 A/B/C/D 的 `CalibrationLayer`、健康调制、per-modality $\lambda$、摘要对齐及 `calib_*`/`rho_*` 配置与损失项均不存在；若重新研究，需作为新提案重新核对前提、源码、Lean 与验证门禁。

> 本节动机来自远程训练暴露出的两个架构级顽疾（已由前述命题与历史 A/B 排除若干下游补丁路线，见 §2.2.8.1 / §2.2.8.2）：
> 1. **统计特征传不到后面**：模态编码器产生的方差 / 协方差 / 梯度在到达反塌缩观测点前被归一化、池化、ρ 常数替换层层稀释，逃逸梯度量级被对齐拉力锁死（align_gauss 钉死 0.9x 的根因，命题已 Lean 验证）。
> 2. **跨模态训练速率不一致**：图像前端（冻结 SigLIP-2）与文本前端（随机 embedding）起跑信噪比差几个数量级；ρ 的批内相对阈值在两模态不可比；率失真地板不对称（§2.4 文本 $D^\star>0$、图像可近无损）——这些被 PAC 课程（§3.4）事后补救，但没有从架构上让两模态"起跑条件"对齐。
>
> 本节给出三个可机器检验的编码器侧改造方向（A/B/C），并在推导中收敛出一个统一方案 D。所有方向先满足 **§2.1 的两条刚性契约**（命题 1：$Z$ 连续不塌；$Z$ 上不允许瓶颈离散变换），再谈收益。核心命题已 Lean 形式化（§2.11.6 对照表，`lake build` 通过、无 sorry / 无新增公理）。


<a id="math-L3330"></a>
<a id="sec-2.11.0"></a>
#### 2.11.0 统一诊断：沿流水线的"统计空间错配"

把单模态编码器流水线写清楚（与 [encoder.py](file:///home/simon-ma/JEPA/model/encoder.py) 对齐）：对模态 $m\in\mathcal{M}$，

$$
u_m\in\mathbb{R}^{B\times L_m\times H}\;\xrightarrow{\;\rho_m\;}\;\tilde u_m\;\xrightarrow{\;E_{\text{shared}}\;}\;h_m\in\mathbb{R}^{B\times L_m\times H}\;\xrightarrow{\;W_m^{\text{head}}\;}\;z_m\in\mathbb{R}^{B\times L_m\times d}\;\xrightarrow{\;\text{pool}+\ell^2\;}\;\text{readout}_m\in\mathbb{R}^{B\times d}.
$$

其中 $H$ 为 `hidden_dim`、$d$ 为潜空间维度。问题在于 **四个决策各自活在不同的统计空间里，彼此不对话**：

| 决策 | 所在空间 | 观测 / 判据 |
|------|----------|-------------|
| ρ 丢/留 | 记忆投影 $\mathbb{R}^{64}$（`head_dim`） | $\rho_t=\|v-Mk\|^2$ 与批内 $\mu+z\sigma$ 阈值 |
| 共享主干 $E$ | $\mathbb{R}^H$ | 被迫同时适配图像 patch 分布与文本 embedding 分布 |
| 反塌缩 var/cov/gauss | $\mathbb{R}^d$（token 级，$B\!\cdot\!L$ 行） | 逐维方差 / 协方差正则 |
| 对齐 / align_var/gauss | $\mathbb{R}^d$（readout，仅 $B$ 行） | $\ell^2$ 归一化后跨样本统计 |

于是：(i) ρ 判据（64 维）与反塌缩保护（$d$ 维）之间**没有梯度通路**——ρ 可能恰好丢掉反塌缩想保留的跨样本变异方向；(ii) readout 先把 $L$ 维序列压到 $B$ 行，再在小 batch（$B\!=\!2$）下做统计，秩亏 $\le 2\ll d$，这正是 §2.2.8.1 反复踩中的小 batch 伪影根因；(iii) 两模态前端分布差异大，共享主干 $E$ 学不到模态无关的通用变换。

**统一处方**：引入一个**跨模态共享的低维统计摘要 $\hat W$**（§3.4.3 / 附录 §8.5 已提出其用于跨模态门控），让"该保留什么（ρ）""什么是健康（反塌缩）""模态是否对齐（分布匹配）"三个决策都在**同一个 $\hat W$ 坐标空间**里说话。方向 A 把各模态标定进 $\hat W$，方向 B 让 $\hat W$ 调制 ρ，方向 C 让各模态在 $\hat W$ 上有独立的码率预算——三者在 D 中合拢。

> 关于 $\hat W$ 的小 batch 稳健性（关键设计点）：$\hat W$ 必须是**序列级**（沿 $L$ 聚合）而非**批级**（沿 $B$ 聚合）摘要。图像 $L_I\!\approx\!196$、文本 $L_T\!\approx\!64\text{–}128$，远大于 $d$，故单个样本内部的序列协方差即可满秩估计——**即使 $B\!=\!1$ 也稳定**，从根上绕开小 batch 秩亏。批级摘要（readout → $[B,d]$ → 跨 $B$ 统计）在 $B\!=\!2$ 下秩亏 $\le2$，已被历史验证为死路，不得复用。

---


<a id="math-L3355"></a>
<a id="sec-2.11.1"></a>
#### 2.11.1 方向 A：模态前端可逆仿射标定 + 序列级方差谱匹配

**目的**：让两模态进入共享主干 $E$ 前的特征分布（方差谱、信噪比）落在同一量级，解除 $E$ 同时适配两种差异巨大分布的负担，使反塌缩正则在两模态上量级可比。

**构造**。在 ρ 之前、前端输出 $u_m$ 之后，插入一个**模态专属、逐特征可逆仿射标定层**：

$$
\mathcal{C}_m:\; u_m \;\longmapsto\; A_m\, u_m + b_m,\qquad A_m=\mathrm{diag}(a_{m,1},\dots,a_{m,H}),\quad a_{m,j}>0. \tag{2.11-A}
$$

$A_m,b_m$ 为可学习参数（每模态一份，薄接口，符合 §2.8"薄接口 + 厚共享主干"）。之所以选**可逆仿射**而非归一化，见下方命题 (A1)–(A2)。

**标定目标**（A 的训练信号）：让标定后各模态的**序列级方差谱**对齐到共享目标 $\bar\sigma\in\mathbb{R}^H_{>0}$（可设为 1，或设为两模态的几何均值）：

$$
\mathcal{L}_{\text{align-var}}^{(m)}=\sum_{j=1}^{H}\Big(\hat\sigma^{(m)}_j-\bar\sigma_j\Big)^2,
\qquad \hat\sigma^{(m)}_j=\mathrm{std}_{\ell,\text{detach}}\big([\mathcal{C}_m(u_m)]_{\ell,j}\big). \tag{2.11-A2}
$$

$\hat\sigma$ 沿 $L$（序列维 + 必要时跨样本）计算、`detach` 目标以稳定训练。这是一个**二阶统计匹配**，可直接用 Bures–Wasserstein 距离 $d_B$ 度量两模态标定后协方差的接近程度（§2.2.9 / CovarianceReg.lean 已机械化其正定度量性质）。

**命题 A1（保秩 ⇒ 标定本身不塌缩）**。对任意特征矩阵 $X\in\mathbb{R}^{N\times H}$（$N$ 为任意聚合行数，如 $B\!\cdot\!L$）与任意可逆 $A\in\mathbb{R}^{H\times H}$，

$$
\mathrm{rank}(A X)=\mathrm{rank}(X). \tag{2.11-A3}
$$

证明：左乘可逆矩阵是行空间的线性同构，不改变秩（Lean：`rank_preserved_by_invertible_left`）。

> 含义：**可逆仿射标定不可能是塌缩的原因**。塌缩 = 有效秩下降（§2.2.8），而 (2.11-A3) 说标定保持秩。反之，非可逆操作（如除以近零标准差的归一化、mean-pool）会降秩——这正是"统计传不到后面"的机制。选可逆仿射是刻意的：它给模型对齐尺度的自由度，却不授予它丢弃信息的自由度。

**命题 A2（光滑 ⇒ 保 $Z$ 连续契约）**。$\mathcal{C}_m$ 是 $u_m$ 的有理线性函数（$a_{m,j}>0$ 远离 0），故处处连续可微；与 $E,W^{\text{head}}$ 复合后 $z_m$ 仍为输入的连续映射，不引入量化瓶颈，满足命题 1 的 $Z$ 连续性契约（Lean：`calibration_smooth`）。

**命题 A3（方差谱匹配 ⇒ 分布距离压缩）**。设 $\Sigma_m$ 为标定后模态 $m$ 特征的协方差，$\bar\Sigma=\mathrm{diag}(\bar\sigma_j^2)$ 为目标。最小化 $\mathcal{L}_{\text{align-var}}^{(m)}$ 使 $\Sigma_m\to\bar\Sigma$（逐元素），从而两模态标定协方差的 Bures 距离满足

$$
d_B(\Sigma_I,\Sigma_T)\;\le\; d_B(\Sigma_I,\bar\Sigma)+d_B(\Sigma_T,\bar\Sigma)
\;\le\; \|\hat\sigma_I-\bar\sigma\|_2+\|\hat\sigma_T-\bar\sigma\|_2, \tag{2.11-A4}
$$

即方差谱失配被压缩 ⇒ 二阶分布距离被压缩（Lean：`var_mismatch_bures_bound`，三角不等式 + 对角情形 $d_B$ 的闭式）。

> 诚实边界（A）：A3 只保证**二阶**分布距离被压缩；高阶矩 / 全分布形状差异（图像 patch 的空间相关性 vs 文本的离散语义）不在二阶统计里，需方向 D 的更高阶匹配或核 MMD（§2.2.12）进一步处理。可逆仿射也无法改变分布的非高斯性。A 解决的是"起跑尺度对齐"，不是"分布完全一致"。

---


<a id="math-L3401"></a>
<a id="sec-2.11.2"></a>
#### 2.11.2 方向 B：$Z$ 序列级健康信号调制 ρ 阈值（澄清：ρ 只在 token 层有损，$Z$ 从不丢弃）

**先澄清一个表述**（回应讨论中的歧义）：当前架构里 **ρ 的有损压缩只作用在模态输入的 token 层**（$\tilde u_m$，$\mathbb{R}^H$），被 ρ 判为冗余的 token 被替换为常数 `mask_token` 再送进主干；**潜空间 $Z$ 从不被有损丢弃或量化**——这是 §2.6 契约（"$Z$ 是精华，不再二次有损"）和命题 1 的硬约束。方向 B 不是"在 $Z$ 上做丢弃"，而是：**用一个对 $Z$ 的轻量健康预览去调制 ρ 的丢/留阈值**，让"该保留什么"第一次看到"下游需要什么统计"。ρ 仍然只动 input token，$Z$ 仍然连续满秩——契约不变。

**构造**。定义模态 $m$ 的**序列级健康标量**（沿 $L$ 聚合，小 batch 稳健，见 §2.11.0）：

$$
s_m\;=\;\frac{1}{d}\sum_{j=1}^{d}\mathrm{std}_{\ell}\big(z_{m,\ell,j}\big)\;\in\mathbb{R}_{\ge 0}, \tag{2.11-B1}
$$

即 $z_m$ 沿序列维的逐维标准差的均值。$s_m\approx0$ 意味着 token 序列塌缩为跨位置常数——**一个真实且 $B$-稳健的塌缩信号**（$L\gg d$，单样本即满秩可估）。当前反塌缩在 readout（$B$ 行）上看不到这个信号；B 把它显式取出来。

用 $s_m$ **连续调制** ρ 的有效阈值：

$$
\epsilon_{\rho,m}\;=\;\epsilon_{0,m}\;-\;\kappa_m\cdot g(s_m), \qquad g(s)=\max(0,\; s_0-s),\quad \kappa_m>0. \tag{2.11-B2}
$$

$g$ 是连续整流：当 $s_m\ge s_0$（健康）时 $g=0$，阈值不动（不干预）；当 $s_m<s_0$（塌缩）时 $g>0$，**降低阈值** $\Rightarrow$ keep 更易满足（$\rho>\epsilon$ 更易成立）$\Rightarrow$ 保留更多 token $\Rightarrow$ 更多变异进入主干 $\Rightarrow s_m$ 回升。这是一个**自限负反馈环**：塌缩触发少压缩，健康时不干预。

**命题 B1（ρ 仍只在 token 层，$Z$ 契约不变）**。调制只改变标量阈值 $\epsilon_{\rho,m}$；keep 掩码 $k_t=\mathbf{1}[\rho_t>\epsilon_{\rho,m}]$ 的作用对象仍是 trunk 输入 $\tilde u_m$，$Z=W^{\text{head}}E(\tilde u)$ 的计算路径与值域（$\mathbb{R}^{B\times L_m\times d}$ 连续统）不变。故不违反"$Z$ 不二次有损 / 不量化"契约（Lean：`rho_acts_on_input_not_z`——形式化 $Z$ 是 $\tilde u$ 的函数、与丢弃决策在输入侧的事实分离）。

**命题 B2（调制保 keep 单调性与率失真结构）**。对固定 $\rho_t$，keep 关于阈值 $\epsilon$ 单调不增（$\epsilon\uparrow\Rightarrow$ keep 更难），这与原 `keep_antitone_in_z` 同构（阈值 $=\mu+z\sigma$ 是 $z$ 的增函数）；把 $\epsilon$ 换成连续函数 $\epsilon_{\rho,m}(s_m)$ 不破坏该单调性。码率 $R=\frac1{BL}\sum b_t$、失真 $D$ 的代数形式不变，故 §2.6 的 KKT 充分性（RhoCompress.lean `kkt_sufficient`）与投影更新不动点 ⇒ 互补松弛（`update_fixedpoint_implies_cs`）**仍然适用**——调制只是把阈值从常数重参数化为 $s_m$ 的连续函数，不动率失真优化的代数结构（Lean：`modulation_preserves_kkt_structure`）。

**命题 B3（反馈方向正确：塌缩 ⇒ 少压缩）**。$g$ 的符号选择保证：$\partial s_m/\partial(\text{keep率})>0$（保留更多携带变异的 token 提升序列方差）与 $\partial\epsilon/\partial g<0$ 同向，故塌缩（$s_m\downarrow$）经 $g$ 放大 $\Rightarrow \epsilon\downarrow\Rightarrow$ keep 率 $\uparrow$，梯度方向指向"逃逸塌缩"。该符号一致性是反馈不自毁的代数条件（Lean：`feedback_sign_consistent`）。

> 诚实边界（B）：B2 只保证**代数结构**不变（KKT 仍适用），不保证调制后系统的**收敛速率 / 不动点稳定性**——那依赖 $\kappa_m,s_0$ 与训练动力学，属设计断言（类比 RhoCompress 的"问题 13"）。B 也不直接对齐两模态的统计（那是 A），只让压缩决策感知下游健康。$s_m$ 是二阶摘要；若塌缩发生在高阶矩，$s_m$ 看不到，需 D 引入更高阶摘要。

---


<a id="math-L3431"></a>
<a id="sec-2.11.3"></a>
#### 2.11.3 方向 C：per-modality 自适应 $\lambda$（共享 $\lambda$ 的代数障碍）

**目的**：让各模态各自收敛到自己的率失真最优点，不因共享一个码率旋钮 $\lambda$ 互相拖慢（§2.4 已证文本与图像的率失真地板不对称）。

**构造**。把 §2.6 的单 $\lambda$ 推广为**每模态独立的对偶乘子** $\lambda_m$，各模态独立做投影超梯度上升：

$$
\lambda_m\leftarrow\max\big(0,\;\lambda_m+\eta_m\,(R_m-R_m^\star)\big),\qquad m\in\mathcal{M}, \tag{2.11-C1}
$$

其中 $R_m^\star$ 是模态 $m$ 的目标码率（文本受失真地板约束天然更低，图像更高），$R_m$ 为该模态实际平均码率。

**为什么必须 per-modality：共享 $\lambda$ 的代数障碍**。

**命题 C1（单 $\lambda$ 一般无法同时命中两个模态的互补松弛）**。两模态约束问题的 KKT 互补松弛条件为

$$
\lambda\ge0,\quad \lambda\cdot(R_I-R_I^\star)=0,\quad \lambda\cdot(R_T-R_T^\star)=0. \tag{2.11-C2}
$$

若 $\lambda>0$，则要求 $R_I=R_I^\star$ **且** $R_T=R_T^\star$ **同时**成立——两个独立方程、一个未知标量 $\lambda$。当 $R_I(\lambda),R_T(\lambda)$ 作为 $\lambda$ 的函数具有不同截距 / 斜率时，一般无解（Lean：`shared_lambda_generically_infeasible`——构造仿射速率函数 $R_m(\lambda)=\alpha_m-\beta_m\lambda$ 的有限 witness，使两目标无公共解）。若 $\lambda=0$，则两约束均可被违反。故**共享 $\lambda$ 一般不能让两模态同时紧约束**，必有一个模态的码率预算被浪费或透支——这正是跨模态训练速率不一致在优化层的根因。

**命题 C2（可分问题的块对角 KKT）**。多模态率失真问题是**可分的**：

$$
\min_{\{x_m\}}\sum_m D_m(x_m)\quad\text{s.t.}\quad R_m(x_m)\le R_m^\star\;\;(m\in\mathcal{M}), \tag{2.11-C3}
$$

其拉格朗日 $L=\sum_m\big(D_m(x_m)+\lambda_m R_m(x_m)\big)$ 按模态解耦。若每个 $(x_m^\star,\lambda_m^\star)$ 各自满足单模态 KKT（RhoCompress `kkt_sufficient` 逐模态实例化），则 $(x_I^\star,x_T^\star)$ 是 (2.11-C3) 的联合最优解（Lean：`block_diagonal_kkt`）。

**命题 C3（per-modality 投影更新不动点 ⇒ 逐模态互补松弛）**。对每个模态独立应用 `update_fixedpoint_implies_cs`：若 $\lambda_m^\star$ 是 (2.11-C1) 的不动点，则 $\lambda_m^\star\cdot(R_m(x_m^\star)-R_m^\star)=0$。各模态独立命中自身 KKT ⇒ 联合最优（Lean：`per_modality_update_fixedpoint_implies_cs`，由逐模态实例化拼合）。

> 诚实边界（C）：C 解决的是**码率预算的模态间解耦**，不解决"统计特征传不到后面"（那是 A/B）。$R_m^\star$ 的设定仍需人工先验或自动调度（PAC 阶段比例），属设计断言。投影超梯度上升的收敛速率 / 步长 $\eta_m$ / 批内稳定性同 RhoCompress"问题 13"。

---


<a id="math-L3467"></a>
<a id="sec-2.11.4"></a>
#### 2.11.4 统一方案 D：以共享摘要 $\hat W$ 为中心的"统计同空间"编码器

A/B/C 三个方向分别攻击统计空间错配的不同侧面，但单独使用各有盲区（A 不连 ρ 与反塌缩、B 不对齐模态分布、C 不传统计）。把它们围绕 **§2.11.0 的共享摘要 $\hat W$** 合拢，得到统一架构：

$$
\boxed{
\begin{array}{l}
u_m \;\xrightarrow{\;\mathcal{C}_m\;(\text{A:可逆仿射标定})\;}\; \hat u_m
\;\xrightarrow{\;\rho_m\;(\text{阈值 }\epsilon_{\rho,m}\text{ 由 }\hat W\text{ 调制，B})\;}\; \tilde u_m
\;\xrightarrow{\;E_{\text{shared}}\;}\; h_m
\;\xrightarrow{\;W_m^{\text{head}}\;}\; z_m\\[4pt]
\hat W\;=\;\mathrm{summary}\big(\{z_m\}_{m\in\mathcal{M}}\big)\quad\text{（沿 }L\text{ 聚合的序列级统计},\ B\text{-稳健）}\\[2pt]
\hat W\;\longmapsto\;\begin{cases}\text{调制 }\epsilon_{\rho,m}\;(\text{B 反馈：塌缩}\Rightarrow\text{少压缩})\\
\text{反塌缩正则观测点（var/cov/gauss 算在 }\hat W\text{，与 }\rho\text{ 判据同空间）}\\
\text{分布匹配目标（A：两模态在 }\hat W\text{ 的边缘对齐）}\\
\text{per-modality 码率预算（C：}R_m^\star\text{ 基于 }\hat W\text{ 的模态贡献设定）}\end{cases}
\end{array}}
\tag{2.11-D}
$$

**为什么 D 比 A/B/C 单独更好**：

1. **"统计特征传不到后面"被从根上解决**：不再寄希望于统计量自己穿过池化 / 归一化存活，而是把 $\hat W$ **显式路由**为所有决策的公共坐标。ρ 的 keep、反塌缩、分布匹配、码率预算都从 $\hat W$ 读取——决策空间统一，梯度通路闭合。
2. **小 batch 稳健**：$\hat W$ 沿 $L$ 聚合（$L\gg d$），单样本即可满秩估计，绕开 $B\!=\!2$ 秩亏（§2.11.0）。这是 D 相对"在 readout 上堆反塌缩"路线的决定性优势——后者已被历史验证为死路。
3. **训练速率对齐是架构内生的**：A 让起跑尺度对齐、C 让码率预算解耦、B 让压缩感知健康——三管齐下，不再依赖 PAC 课程事后补救（PAC 退化为可选的稳定化手段而非必要条件）。

**$\hat W$ 的具体形态（设计选择，需实验）**：最简为各模态 $z_m$ 的序列级逐维均值 / 标准差拼接 $\hat W_m=[\mu_m;\sigma_m]\in\mathbb{R}^{2d}$，跨模态拼接或交叉注意力得到共享 $\hat W$；更高阶可接入核 MMD 摘要（§2.2.12）以捕获非高斯形状。**先实现二阶版，用 tiny 冒烟验证 $\hat W$ 的确把塌缩信号传到了 ρ**，再考虑高阶。

**实现顺序建议**（依赖关系）：A 是 B/C 的基础（先让输入尺度可比，调制与码率才有意义），故 **A → B → C → 合拢 D**。每步先 Lean 验证核心命题（本节已完成），再 tiny 冒烟，再中型。

> 诚实边界（D）：$\hat W$ 的"摘要是否信息充分"是设计断言——若把 $z_m$ 压得太狠，$\hat W$ 本身可能成为新瓶颈（但它是连续摘要不是量化码本，不违反命题 1，只可能损失信号）；$\hat W$ 引入的额外参数与算力需计入三档伸缩；跨模态 $\hat W$ 的交叉注意力可能引入模态间负迁移（需消融）。这些均需实验验证，Lean 只覆盖代数契约（保连续、保秩、KKT 结构不变）。

---


<a id="math-L3501"></a>
<a id="sec-2.11.5"></a>
#### 2.11.5 三档伸缩、GPU 友善与契约核对

- **三档共用**：$\mathcal{C}_m$（线性，$O(H)$ 参数 / 模态）、$s_m$ 与 $\hat W$（逐元素统计，无新参数）、per-modality $\lambda_m$（标量，无参数）——均为逐元素 / 线性算子，`torch.compile` + bf16 友好，CPU 冒烟档（tiny/small）与大规模档同构，仅靠 config 切换。不引入 GPU-only 依赖，无需放 `pyproject.toml` 可选 extra。
- **GPU 路径**：$s_m$、$\hat W$ 的统计是一次 `mean`/`std`（沿 $L$），完全向量化、无跨样本串行；标定是 broadcast 乘法，融合进现有 LayerNorm 残差路径零额外访存。
- **契约核对**：
  1. $Z$ 保持连续（A2）——✅ 可逆仿射 + 连续调制；
  2. $Z$ 上无瓶颈离散（B1）——✅ ρ 只动 input token，$Z$ 值域不变；
  3. 反塌缩约束连续作用于 $Z$（§2.2.6）——✅ $\hat W$ 是 $Z$ 的连续函数；
  4. 跨模态统一在 $Z$、记忆 $M$ 模态内私有（§2.6 契约）——✅ 方向不改变 $M$ 的模态私有性，只调制其阈值；
  5. 三档参数量可解释（§2.8）——✅ 仅薄接口增量。

---


<a id="math-L3514"></a>
<a id="sec-2.11.6"></a>
#### 2.11.6 Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理）

核心命题在 [`lean-math/LeanMath/Encoder/ModalityAlignment.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/ModalityAlignment.lean) 机械化，纯实线性代数 / 初等分析，不依赖测度论：

| 命题 | 定理 | math.md |
|------|------|---------|
| (A1) 可逆左乘保秩 ⇒ 标定不塌缩 | `ModalityCalibration.rank_preserved_by_invertible_left` | 式 (2.11-A3) |
| (A2) 标定光滑 ⇒ 保 $Z$ 连续 | `ModalityCalibration.calibration_smooth` | (A2) |
| (A3) 方差失配 ⇒ Bures 距离上界 | `ModalityCalibration.var_mismatch_bures_bound` | 式 (2.11-A4) |
| (B1) ρ 作用于 input 而非 $Z$（契约分离） | `RhoThresholdModulation.rho_acts_on_input_not_z` | 命题 B1 |
| (B2) 阈值调制保 keep 单调性与 KKT 结构 | `RhoThresholdModulation.modulation_preserves_kkt_structure` | 命题 B2 |
| (B3) 反馈符号一致（塌缩⇒少压缩） | `RhoThresholdModulation.feedback_sign_consistent` | 命题 B3 |
| (C1) 共享 $\lambda$ 一般无法同时命中两模态紧约束 | `MultiModalRateControl.shared_lambda_generically_infeasible` | 命题 C1 |
| (C2) 可分问题块对角 KKT ⇒ 联合最优 | `MultiModalRateControl.block_diagonal_kkt` | 命题 C2 |
| (C3) per-modality 投影更新不动点 ⇒ 逐模态互补松弛 | `MultiModalRateControl.per_modality_update_fixedpoint_implies_cs` | 命题 C3 |

> 仍未形式化（诚实）：调制后系统的收敛速率与不动点稳定性（B 的动力学）、$\hat W$ 摘要的信息充分性、$R_m^\star$ 的最优设定、高阶分布匹配——均为设计断言，依赖实测，见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md)「发现的问题」。

---

<a id="math-L3534"></a>
<a id="sec-2.11.7"></a>
#### 2.11.7 实现落地注记（历史归档；当前代码已移除）

> **2026-12-04 状态**：以下 A/B/C/D 配置、模块与损失均已从当前代码删除，不能作为现存接口调用。保留此表仅为追溯历史实现及对应数学命题；当前状态以 §2.11 开头的“已移除”声明为准。

当时 A/B/C/D 曾全部落地为默认全关、向后兼容的 config 开关（`model/config.py`），tiny/CPU 冒烟通过。逐项映射：

| 方向 | config 开关（默认值 = 关） | 数学命题 | 代码位置 |
|------|--------------------------|---------|---------|
| A 可逆仿射标定 | `calib_enabled`(False)、`calib_var_weight`(0.0) | A1/A2/A3 | `model/encoder.py` `CalibrationLayer`（softplus 正定对角 A，ρ 前）；`training/losses.py` 方差谱匹配 |
| A 共享目标 $\bar\sigma$ | （取两模态当前谱的**几何均值**、detach） | A3 式 (2.11-A4) | `losses.py` `sbar = sqrt(si·st)`（推导允许「几何均值」分支） |
| B 健康调制阈值 | `rho_health_enabled`(False)、`rho_health_kappa`(0.0)、`rho_health_s0`(0.5) | B1/B2/B3 | `encoder.py` `RhoCompressor.forward`（`eps_rho -= κ·max(0,s0−s)`）；ρ 仍只动 input token |
| B 滞后 EMA 反馈 | `rho_health_ema`(0.1) | 诚实边界（循环依赖） | `jepa.py` 注册 buffer `health_s_img/txt`；`losses.py` 本步 z 算 $s_m$、EMA 回写、下一步读（detach+clone 切断梯度环与版本冲突） |
| C per-modality λ | `rho_rate_weight_i/t`(−1 ⇒ 回退共享) | C1/C2 | `losses.py` 拆 `rate_i/rate_t`、总损失 `lam_i·rate_i + lam_t·rate_t` |
| C 自适应对偶上升 | `rho_rate_adaptive`(False)、`rho_rate_lr`(0.01)、`rho_rate_target_i/t` | C3 | `losses.py` 末尾 `λ ← max(0, λ+η(R−R*))`（buffer `lambda_rate_i/t`，一步滞后） |
| D 共享摘要 $\hat W$ | `summary_align_weight`(0.0) | 2.11-D | `losses.py` 取 $\hat W$ 的 $\sigma$ 分量（沿 $L$ 逐维 std）做跨模态谱对齐；**先实现二阶版**，$\mu$ 分量与 $\hat W\to R_m^\star$ 路由留待后续 |

$B$ 稳健性：$s_m$ 与 $\hat W$ 均沿序列维 $L$ 聚合（`std(dim=1)`），单样本满秩可估，绕开 readout 上 $B\le 2$ 的秩亏死路。三档同构：标定 O(H)、统计无新参数、λ 为标量，`torch.compile`+bf16 友好，无 GPU-only 依赖（§2.11.5）。

> 与推导一致、无偏离：$\bar\sigma$ 选几何均值、B 用滞后 EMA、C 自适应默认关、D 仅二阶——均为 §2.11.1/2.11.2/2.11.4 明确允许的设计选择，未变更任何命题，故 Lean 证明仍全部有效。

**正确性修正（实现 ↔ 命题 C3 前提对齐，无命题变更）**：命题 C3 的投影上升用的 $R_m$ 是**真实**码率。但课程 §3.4.2 的 S1 休眠期（$t<\text{curriculum\_rho\_start}$）`RhoCompressor` 走 `active=False` 分支，返回 $b_t=0$ 占位（`encoder.py`），并非真实码率。若据此更新 $\lambda$，会把 $(0-R_m^\star)<0$ 的假信号灌入对偶上升，使 $\lambda_m$ 在 S1 单调被夹到 $0$，S2 开门后 C 失效（实测：$\lambda_I$ 从 $0.2$ 在 step 20 即被夹到 $0$）。修正：`losses.py` 的 $\lambda$ 更新加门控 `gates["rate"]>0`，仅在 $\rho$ 激活、$R_m$ 为真实码率时上升；S1 冻结 $\lambda_m$ 于初值。这使代码满足命题 C3 的前提（$R_m$ 真实），不改变任何命题或证明，curriculum 旁路（⇒ gate 恒 1）的冒烟仍全绿。


<a id="math-L3758"></a>
<a id="sec-3.3"></a>
### 3.3 互补压缩与多模态 codec（plan P7）

> **【归档状态】** 本节是旧互补 codec 规划，依赖已删除的 rho 压缩与私有 codec，不是当前候选；仅保留历史数学规划，不能作为现行实现或直接恢复依据。

视频 $V$、图片 $I$、文字 $T$ 都是同一世界状态 $W$ 的观测，各自有损，但**互补**：

$$I(V;I,T) > \max\big(I(V;I),\, I(V;T)\big). \tag{19}$$

图片补文字丢的空间，文字补图片丢的时间语义。落到失真上：

$$D(V\mid I,T) < \min\big(D(V\mid I),\, D(V\mid T)\big). \tag{20}$$

**两阶段训练。** 阶段① 模态内学 codec（视频 VAE / MAGVIT，语音 EnCodec / SoundStream 的 RVQ）；阶段② 对齐到 $Z$（复用 §3.2 的交叉掩码 + 双向重建）。关键：语音 RVQ 产出**离散码**，与文字 $g$ 完全同构，同有失真地板 $D^\star$（A2）；视频/图像 VAE 是连续潜空间，与文字不对称（命题 4）。

**对应 §2.7 的通道谱系**：

| 通道 | 类型 | 损失机制 | 失真地板 |
|---|---|---|---|
| 图像/视频（连续 VAE） | 连续→连续 | 分辨率 | 无（可逼近 0） |
| 马赛克 $\phi$ | 连续→连续降采样 | 分辨率 | 无 |
| 语音 RVQ / 文字 $g$ | 连续→离散码本 | 基数 | $D^\star>0$ |

<a id="math-L3833"></a>
<a id="sec-3.4.1"></a>
#### 3.4.1 与当前实现的偏离（文档审计）

> **归档状态**：这是旧共享 hidden 主干 / 旧损失组装的时点审计，不能描述当前 PAC、Flow 或模块状态；当前以 [current-contract.md](current-contract.md) 与源码为准。

上述 PAC 方案写于「各模态独立编码器 + 独立 $Z$ 生产者」的假设下；模型结构经历共享主干 `share_trunk`、$\Psi_h$ 收缩算子融合进 $Z$、Flow 速度场、私有 $\rho$ 压缩等多次修改后，实现已与本节描述显著偏离。逐条记录（带代码引用）：

1. **`pac_anchor_prob` 仅写日志、不门控批次。** [`training/train.py`](file:///home/simon-ma/JEPA/training/train.py) 计算 $p_{\text{anchor}}(t)$ 后只用于 `writer.add_scalar("pac/p_anchor", ...)` 与打印字符串；训练循环每步恒以 `img, txt = batch_fn()` 取两模态同时前向，锚概率从未决定当步训练哪个模态——S0/S1 的「锚先建 $Z$」在实现中是名义的。
2. **全部损失从第 1 步同时激活，无阶段门控。** [`training/losses.py:forward_losses`](file:///home/simon-ma/JEPA/training/losses.py) 把 JEPA、4 项重建、软对齐、方差、码率、交叉掩码、$\Psi$ 算子 5 项（readout/var/stop/consist/gen）、Flow×2 共 13 项加权求和，无按阶段启用；$\Psi$ 改端（`psi_consist`/`psi_gen`）从第 1 步就对着尚未收敛的目标编码器输出 $Z_{\text{tgt}}$ 回归。
3. **Flow 在主预训与独立阶段双重训练。** `flow_enabled` 时主预训 `forward_losses` 计算并累加 `flow`/`flow_cond` 损失（此时目标编码器 EMA 每步更新、仍在漂移），而 [`train.py:train_flow_stage`](file:///home/simon-ma/JEPA/training/train.py) 又在冻结 $E$ 后单独训 $v_\psi$——同一回归目标被训练两次，且主预训段目标非平稳（适定性问题，见下）。
4. **【已移除】** ~~`rho_compress` 是静态开关，「先写后压」非调度跃迁。~~ 压缩子系统已整体删除（见 §2.6），`rho_compress` 配置不复存在，此条不再适用。
5. **共享主干与 PAC 非对称假设冲突。** 中型档默认 `share_trunk=True`（`model/config.py` PRESETS），图文共享同一条产生 $Z$ 的主干；PAC「冻结已有 $Z$ / 锚编码器低 lr 新编码器高 lr」假设锚与新模态各有独立 $Z$ 生产者，共享主干下 $Z$ 的生产者是同一个，只有薄前端接口私有——「冻结 $Z$」在共享主干下退化为「已有薄接口低 lr、新薄接口高 lr」。
6. **检索/评测嵌入头与训练头曾不一致（已修复）。** 检索评测原用 `model.proj`（仅 InfoNCE 路径训练），默认 `byol` 下该头不被训练 → 检索恒随机；现已统一为 `model.embed`（[jepa.py](file:///home/simon-ma/JEPA/model/jepa.py)），byol/dino 用对齐投影器输出 $g_\theta(\texttt{CLS})$，与训练侧反塌缩正则（§2.2.4(c)）共用同一表征，训练与评测口径一致。

<a id="math-L4871"></a>
<a id="sec-3.15.2"></a>
### 3.15.2 Kind 1 = 量化，被硬约束精确禁止

把 $Z$ 打到有限码本的算子正是「$Z$ 内的语义量化瓶颈」。这是 [InfoTheory/Lossy.lean](file:///home/simon-ma/JEPA/lean-math/LeanMath/InfoTheory/Lossy.lean) 鸽笼（命题 1）在「算子作用于 $Z$ 自身」上的推广：

> **定理 A**（`Reasoning/DiscreteOperator.lean` : `finite_image_noninjective_of_infinite`）：若 $Z$ 无限，$f:Z\to Z$ 的像有限（`IsFiniteImage f`，即量化），则 $f$ 必非单射：
> $$\exists z_1\neq z_2,\quad f(z_1)=f(z_2),$$
> 丢失 $H(Z\mid f(Z))$——这正是 AGENTS 禁止的对象。无论写成 `argmax`、VQ 还是最近邻投影，**有限像的算子就是量化算子**。

注意 Kind 1 的「离散」是**值空间**离散（像坍到有限点集）——这是被禁的。下面两种的「离散」是**控制结构**离散（选哪个分支 / 哪条路径），值空间仍是连续的 $Z$。


<a id="math-L4915"></a>
<a id="sec-3.15.5"></a>
### 3.15.5 边界（诚实）：硬开关破坏全局收缩

Kind 2 的硬开关不连续 ⇒ 不可能是 Lipschitz ⇒ 不可能是全局收缩映射 ⇒ **Banach 全局不动点定理不直接适用**：

> **定理 E**（`Reasoning/DiscreteOperator.lean` : `lipschitz_implies_continuous` / `discontinuous_not_lipschitz`）：Lipschitz（含收缩 $K<1$）映射必连续；其逆否——`hardSwitch` 不连续 ⇒ 对任意常数 $K$ 都不是 `LipschitzWith K` ⇒ 不是收缩映射。

因此 §3.7.1 / §3.10 依赖的「全局收缩 ⇒ 唯一全局不动点」对硬开关不成立。但在**胞前向不变、胞完备、分支在胞上收缩**的条件下，`cell_fixedPoint` / `cell_fixedPoint_of_continuous_sel` 已证明胞内**存在**不动点；收缩性通常还可给出唯一性，但当前 theorem 的返回类型只包含存在性，不能写成“Lean 已证唯一”。连续选择子版本要求选择子连续且指标空间 T1，并不直接适用于一般硬开关；开胞（如半开区间的负侧）还需先取闭包或另证完备。这与 §3.9 的算子谱系相容：硬开关扩展了 $\Omega$（$L_3$ 一般算子 $\Psi(\cdot,\omega)$ 的模式选择结构），但不进入 $L_2$ 收缩子族的全局收敛保证；Kind 3 软松弛只证明连续性；是否属于 $L_2$ 收缩子族需对具体权重另行证明。


<a id="math-L5006"></a>
<a id="sec-3.16.6"></a>
### 3.16.6 诚实边界：状态依赖 $\lambda_t(Z)$ 破坏结合律扫描（死胡同标注）

**死胡同**：若 $\lambda_t$ 依赖当前状态 $Z^{(t)}$（液态网络的原始形态 $\tau(h, x)$ 即如此），则 $M_t$ 依赖前步输出。此时：

1. **前缀扫描的「元固定」假设破裂**：PSCO `associative_scan` 要求复合元 $(a, b)$ 与状态无关（仅依赖位置 / 输入），才能并行归约；$M_t = M(Z^{(t)})$ 使每步的算子取决于尚未算出的输出，扫描退化为串行（与朴素展开同深度 $O(T)$），无加速收益。
2. **闭式不再是前缀积形式**：命题 1 的归纳依赖 $M_t$ 对 $t$ 是已知序列；状态依赖时 $M_t$ 是 $Z^{(t)}$ 的函数，闭式坍塌为不可并行化的递推。
3. **收敛 / 反塌缩命题仍成立但不可并行**：命题 2（上界 → 前缀积 → 0）与命题 3（下界 → 单射）对状态依赖系数**逐点**仍成立（证明只用到每步 $\alpha_t$ 的界，不要求其来源），但失去了 PSCO 的 $O(\log T)$ 并行性。

**结论**：只有**输入依赖但状态独立**的 $\lambda_t(x_t)$ 是扫描兼容的安全形态。这与 `psco.py` 现有 `make_contractive_a`（位置 / 输入依赖、状态无关）完全同构，可直接复用。状态依赖液态动力学若要保留，必须局限在**串行瞬态段**（本来就是 $O(T)$ 串行），不能放进渐近段扫描——这正是「只改瞬态段」的代数根因。

<a id="math-L5049-excluded"></a>
<a id="sec-3.16.10-excluded"></a>
#### 3.16.10-X 已排除方向：状态依赖扫描、CfC 主干与连续时间提速

> 这是 §3.16.10 中明确停止 pursue 的部分；可行的限定版液态瞬态段结论仍在 [DEV §3.16.10](dev.md#sec-3.16.10)。以下方向不得作为候选直接恢复，除非提出新的构造性证据。

**已排除的方向（死胡同，不再 pursue）**：

- **液态动力学放进渐近段 PSCO 扫描**：状态依赖 $\lambda_t(Z)$ 破坏扫描结合律与闭式（§3.16.6），退化为串行，无加速；输入依赖虽可扫描但与现有恒定 $a_h$ 渐近段相比无新收益（渐近段本就是 $O(\log T)$）。
- **用 CfC 替换编码器主干**：丧失现有 `transformers` 成熟主干的表达力与 kernel 成熟度，且 CfC 的连续时间求解器在 GPU 上无高效融合路径，违反「GPU 友善 / 三档伸缩」规则。
- **用连续时间优化 PSCO 速度**：PSCO 的 cumprod 路径已是最简并行形式（Hillis-Steele），连续时间 ODE 求解（如欧拉 / RK）反而是串行多步，无速度收益；唯一潜在收益是内容自适应 stride，但需新 Lean 证明 + A/B，当前不做。

---

<a id="math-L5559"></a>
<a id="sec-8"></a>
## 8. 附录 · 跨模态 ρ 融合：从「模态内私有丢/留」到「跨模态联合选材」（可行性分析，规划级）

> **【归档状态】** 整个跨模态 $\rho$ 联合选材规划依赖已删除的 rho、私有 $M$ 与码率控制；其条件信息论/PID 分析仅作历史记录，不是当前候选。重新研究需提出新提案，并重新核对前提与验证门禁。

> **【实现状态 · 未实装 / 基础已移除】** 本附录为规划级可行性分析（本就不改代码）；其依赖的 §2.6 基础压缩子系统已从代码移除，故当前无任何实现可落地。分析保留为归档。

> 本节回应一个具体的扩展设想：在机器人等多模态冗余显著的任务里，§2.6 的 `ρ → 丢/留` 判据能否从「模态内私有」升级为「跨模态联合」，进而把 `ρ → 丢/留 → x̃ → E(共享主干)` 整条链跨模态合并、从多个模态里挑信息掉入 $Z$，从而缩减模型规模。本节只做**数学可行性分析，不改代码**；命题为**分析命题（未形式化）**，区别于 §1.0 的 Lean 已证结论。落地前须过 §8.8 的前提核对与 §8.9 的判据。


<a id="math-L5565"></a>
<a id="sec-8.1"></a>
### 8.1 问题重述与 §2.6 的既有结论

§2.6 末尾给出当前多模态架构（原文图）：

```
触觉 x ─► M_触觉(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┐
视觉 x ─► M_视觉(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┼─► Z(跨模态共享潜空间)
文本 x ─► M_文本(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┘
```

并下了结论：**「$M$ 模态内私有，跨模态统一留给 $Z$」**——$\rho=\|v-Mk\|^2$ 只判「观测冗余」（同一模态内已被记忆吸收的信息），「语义冗余」（图像与文本说同一件事）应靠 §3.2 对齐损失在 $Z$ 层挤掉，不该提前到 token 层，理由是「不同模态的 token 语义空间不同、不可直接比，共享 $M$ 会容量争抢 + 灾难性遗忘」。

本附录讨论的正是这条结论的**反方向**：当跨模态冗余足够强（机器人场景），能否让 $\rho$ 也跨模态判定，从而在 $E$ 之前就把冗余信息跨模态裁掉。先把命题拆成两个可分别判定的子命题：

1. **(决策可跨模态)** $\rho$（及丢/留）能否以「其他模态 + 本模态记忆」为条件做判定？（§8.4 在额外 $(Y,\tilde x)$ 条件独立下只能证非严格条件 MI 不等式；实际裁剪长度/性能占优未证）
2. **(存储/前端可合并)** $M$ 与物理前端 $M_m$ 能否随之合并成一个共享模块？（§8.5 不可简单合并，token 空间不同）


<a id="math-L5582"></a>
<a id="sec-8.2"></a>
### 8.2 信息论根基：共同原因 $W$ 与条件独立

跨模态冗余能被「识破」的前提是存在共同原因。设世界状态 $W$，各模态是其有噪观测：

$$X_m = f_m(W) + \eta_m,\qquad m=1,\dots,K, \tag{50}$$

其中 $\eta_m$ 为模态噪声。由 $W$ 为公共父节点，各模态**给定 $W$ 条件独立**：

$$X_m \perp\!\!\!\perp X_{m'} \mid W,\qquad \forall m\ne m'. \tag{51}$$

(51) 是本节一切结论的地基：它保证「跨模态冗余」有明确的信息论对象——凡是被 $W$ 决定、且被至少两个模态同时携带的那部分信息，就是冗余，可被安全识别并裁剪。


<a id="math-L5594"></a>
<a id="sec-8.3"></a>
### 8.3 冗余 vs 互补：PID 分解与「机器人先验」

跨模态信息并非全是冗余，也非全是互补。用部分信息分解（PID, Williams & Beer 2010，参考文献 15）把总互信息三分：

$$I(X_{1:K}; W) = I_{\cap} + I_{\mathrm{uniq}} + I_{\mathrm{syn}}, \tag{52}$$

- $I_{\cap}$（冗余）：至少两个模态各自携带、可互相替代的公共信息——**跨模态 $\rho$ 可裁的对象**；
- $I_{\mathrm{uniq}}$（独占）：仅一个模态携带的信息——必须保留；
- $I_{\mathrm{syn}}$（协同）：只在「多模态联合」时才显现的信息——必须联合保留。

§3.3 互补压缩（式 19–20）强调的是 $I_{\mathrm{uniq}}+I_{\mathrm{syn}}$ 那部分（图像补文字丢的空间、文字补图像丢的时间语义）；本附录强调的是 $I_{\cap}$ 那部分。**二者不矛盾，是同一分解的两个分量**——互补性驱动「必须多模态」，冗余性驱动「可以跨模态裁剪」。

「机器人先验」的精确表述：设跨模态冗余占比

$$q = \frac{I_{\cap}}{I(X_{1:K}; W)} \in [0,1]. \tag{53}$$

机器人（视觉 / 本体感觉 / 触觉 / 控制指令常同时编码「末端位姿」）$q$ 大；图文 caption（文字补充图像没有的语义标签）$q$ 偏小。**跨模态 $\rho$ 的收益单调随 $q$ 增长**，$q\to1$ 时退化为「只需一个模态即可覆盖 $W$」的极限。


<a id="math-L5612"></a>
<a id="sec-8.4"></a>
### 8.4 跨模态 $\rho$ 的单调占优（可行性定理）

把 §2.6 的「可约损失 / 显著性」判据从模态内推广到跨模态。模态 $m$ 位置 $t$ 的显著性：

$$s^{\mathrm{intra}}_{m,t} = I(x_{m,t}; Y \mid \tilde x_m),\qquad
s^{\mathrm{cross}}_{m,t} = I(x_{m,t}; Y \mid \tilde x_m,\ x_{-m}), \tag{54}$$

其中 $\tilde x_m$ 是本模态已留子集、$x_{-m}$ 是其余模态观测。二者都是 §2.5 式 (14) DIB 目标「在固定容量下最大化 $I(Z;Y)$」的单 token 代理；$s^{\mathrm{intra}}$ 对应 §2.6 的 $\rho=\|v-Mk\|^2$（以本模态记忆 $M$ 为条件），$s^{\mathrm{cross}}$ 以「本模态记忆 + 全部其他模态」为条件。

> **命题 12（跨模态显著性的条件 DPI，分析命题）**：若直接假设 $X=x_{m,t}$ 与 $C=x_{-m}$ 在给定 $(Y,Z=\tilde x_m)$ 后条件独立，则有限字母表条件 DPI 给出
> $$I(x_{m,t}; Y \mid \tilde x_m,\ x_{-m}) \;\le\; I(x_{m,t}; Y \mid \tilde x_m), \tag{55}$$
> 即 $s^{\mathrm{cross}}_{m,t}\le s^{\mathrm{intra}}_{m,t}$。**式 (51) 的 $X_m\perp X_{m'}\mid W$ 本身不蕴含这个 $(Y,\tilde x_m)$ 条件独立**；还需说明 $W,Y,\tilde x_m$ 的决定关系或把该条件独立显式加入命题。故式 (51) 只能作为动机，不能称为式 (55) 的充分已证前提。
> 此外，$I_\cap>0$ 不自动推出严格不等号，更不自动推出可删 token 数或 $L_{\mathrm{kept}}$ 严格下降；这些需要具体阈值、冗余度量和裁剪规则，目前均未形式化。
> *(Lean 状态：`conditional_data_processing_with_context` 直接假设 $I(X;C\mid Y,Z)=0$ 并证得上述不等式。XOR 反例在文件注释中说明条件独立不可省，但未形式化为 witness；连续 MI 未证。)*

**规模缩减的排序推论。** 定义三条管线（保留相同 $I(Z;Y)$）：

- $P_0$（现状，§2.6）：只按 $s^{\mathrm{intra}}$ 丢/留；
- $P_1$（跨模态门控，私有 $M$ 保留）：按 $\min(s^{\mathrm{intra}}, s^{\mathrm{cross}})$ 丢/留；
- $P_2$（全合并共享 $M$）：整链合并。

只有在三类管线采用**同一硬阈值、同一评分估计且每步独立按显著性丢弃**等额外规则下，才可能讨论保留长度的单调关系；“取 $\min(s^\mathrm{intra},s^\mathrm{cross})$”也不自动保证实际丢弃集合包含于 $P_0$，因为阈值、归一化和反馈变化都会影响后续评分。因此式 (56) 只能作为**特定裁剪规则下的设计目标**，不能由条件 DPI 推出。

命题 12 只给条件互信息的非严格不等式，不保证“数学上占优”或 $L_{\mathrm{kept}}$ 严格缩短；$P_1,P_2$ 还引入新的塌缩模式（§8.6），可达到的保留互信息未必不降。


<a id="math-L5637"></a>
<a id="sec-8.5"></a>
### 8.5 关键难点 1：决策可跨模态，存储/前端不可简单合并

命题 12 只证明「$\rho$ 的**条件集**可以跨模态」，不等于「$M$ 和 $M_m$ 可以合并」。§2.6 的 token 空间不可比论据依然成立：不同模态 token 语义空间不同，直接共享 token 级记忆会容量争抢 + 灾难性遗忘。更致命的是一个**循环依赖**：

- 若 $M$ 要跨模态共享，它必须以「共同的语义空间」为 key/value；
- 而这个共同空间正是 $E$ 的产出 $Z$（或 $Z$ 的预览）；
- 于是「在 $E$ 之前用一个共享 $M$ 判冗余」就要求先有一个 mini-$E$ 把各模态投到公共空间——这与「缩减 $E$ 的规模」目标相悖。

因此「跨模态合并」的正确形态是**分而治之**，与 §2.8「薄接口 + 厚共享主干」一致：

- **跨模态门控（可共享、可小）**：一个共享的世界状态摘要 $\hat W$（如对 $Z$ 的浅层预览 / 共享注意力读出），在其上算跨模态冗余 $\rho^{\mathrm{cross}}_{m,t}=\|v_m-\hat W k_m\|^2$；
- **物理前端 $M_m$ 与私有记忆（保持私有、保持薄）**：只在各自 token 空间内做「先写后压」，负责 $\rho^{\mathrm{intra}}_m$。

这同时化解了 §2.6「语义冗余应在 $Z$ 层挤掉」与本附录「语义冗余可提前裁」的表面矛盾：**跨模态冗余确实提前裁了，但裁的判据落在共享语义空间（$\hat W$），而不是在不可比的 token 空间硬比。** §2.6 的「$M$ 私有」是保守基线，本附录的「跨模态门控」是激进扩展，二者在式 (14) 的 DIB 最优处收敛，差别只在把可压缩预算提前到 $E$ 之前兑现了多少。


<a id="math-L5652"></a>
<a id="sec-8.6"></a>
### 8.6 关键难点 2：跨模态 $\rho$ 的「模态饥饿」——新的塌缩模式

§2.6 的 ε 强制采样防的是「token 级自我强化退化」；跨模态 $\rho$ 引入一个**更粗粒度**的新塌缩模式：

- 模态 $m$ 前端的梯度 $\propto \mathbb{E}[\mathrm{keep}_{m,t}]$（被保留 token 比例）；
- 若某模态的信息总被其他模态覆盖（$s^{\mathrm{cross}}_m$ 恒小），跨模态 $\rho$ 会把它整体裁掉 → 前端梯度 $\to0$ → 该模态编码器塌缩；
- 到推理时若覆盖模态被遮挡 / 高噪，已塌缩模态无法兜底 → 出现「单点失效」。

这与 §3.2 命题 6（交叉掩码防模态坍缩）方向**相反**：交叉掩码强迫每个模态去补其他模态的缺失（把坍缩模态拽回非平凡），跨模态 $\rho$ 却奖励裁掉冗余模态（把「暂时冗余」变成「永久塌缩」）。二者必须**并用**而非互替。

**数学判据与防御。** 保持每个模态的保留比例有正下界：

$$\mathbb{E}[\mathrm{keep}_{m,t}] \ge \epsilon_m > 0,\qquad m=1,\dots,K. \tag{57}$$

(57) 是 §2.6 ε 强制采样从「token 层」到「模态层」的推广（§2.6 是 2–5% 低 $\rho$ 保留，(57) 是每模态最低保留比例），并与 §3.4 PAC 的「分层 lr / 锚定 ≠ 冻结」同源：都是给「信息暂时冗余但结构上必需」的通道留一条梯度通路。

**历史落地注记（该实现已随 ρ 子系统移除）**：当时每模态一个 `RhoCompressor` 实例（image/text 各一），(57) 的 $\epsilon_m$ 即该实例的 `rho_eps_keep_modal`；`RhoCompressor._enforce_modal_keep` 在 `keep.mean()<\epsilon_m` 时从 drop 集合随机补足到 $\epsilon_m$。与 token 级 `eps_keep`（drop 内 ε 比例强制保留）的区别：后者是「被丢 token 的 ε 抽样」，前者是「全模态保留比例的硬下界」。默认 `rho_eps_keep_modal=0`（关闭，随 `rho_compress` 一并启用），因跨模态 $\rho$ 压缩（§8）本身尚未实装、当前无模态饥饿触发条件。


<a id="math-L5670"></a>
<a id="sec-8.7"></a>
### 8.7 规模缩减到底省在哪

对照 §2.2.7 的参数量公式与三档规则，把「缩减模型规模」拆成可检验的三项：

| 缩减来源 | 量级 | 依据 | 备注 |
|---|---|---|---|
| 入 $E$ 序列长度 $L_{\mathrm{kept}}$ 下降 | 计算 | attention $O(L^2)$，$L_{\mathrm{kept}}<\sum_m L_m$ | 降低单步 FLOPs，**非参数量** |
| $E$ 可缩小而容量不减 | 参数 | $P_E\approx12\,n\,d_{\mathrm{hidden}}^2$（§2.2.7） | 输入去冗余后，同样 $I(Z;Y)$ 用更小 $d_{\mathrm{hidden}}$/n 即可达 |
| 共享跨模态门控 + 薄前端 | 参数 | §8.5 | 省 $K$ 个私有「冗余编码」的重复开销，**唯一真正合并的部件** |

结论：跨模态 $\rho$ 的**直接**收益是计算量（$L_{\mathrm{kept}}$ 下降）与「等容量下更小 $E$」；「合并 $K$ 个私有 $M$」只对**门控层**成立（§8.5），物理前端不能合并。规模三档的伸缩仍由 §2.2.7 的 $r=d_{\mathrm{hidden}}/d$ 与 $P_E$ 同构控制——跨模态 $\rho$ 不改调用约定，只在 $E$ 前多一道共享门控，纯增量、可配置开关（沿用 §2.6 `rho_compress` 的 warmup 开关思路）。


<a id="math-L5682"></a>
<a id="sec-8.8"></a>
### 8.8 前提核对（对照 math.md 既有契约）

| 契约 | 是否仍满足 | 说明 |
|---|---|---|
| $Z$ 全程连续（§2.6 接口契约） | ✅ | 丢/留发生在 token 层、$E$ 之前，$E$ 输出仍连续 $Z$ |
| 不施加语义量化瓶颈（§2.6） | ✅ | 门控是 token 级布尔掩码，非 $Z$ 量化 |
| 有损只发生在 token 层（§2.6） | ⚠️ 部分修订 | 跨模态 $\rho$ 把「语义冗余」也提前到 token 层裁，§8.5 已论证这不违反 §2.6 本意（判据在共享语义空间） |
| 反塌缩（§2.2.4 / §2.6 ε / §3.2 命题 6） | ⚠️ 历史实现，现已移除 | 式 (57) 的模态饥饿下界曾由 `rho_eps_keep_modal` 实现；当前 ρ 压缩子系统已删除，不再是现存保证 |


<a id="math-L5691"></a>
<a id="sec-8.9"></a>
### 8.9 结论与落地判据

**可行性结论**：在直接满足所需 $(Y,\tilde x_m)$ 条件独立时，条件 DPI 给出式 (55) 的非严格单调不等式；式 (51) 到该前提的桥接、严格收益和“$q$ 足够大即当且仅当缩减”均未证明。因此跨模态 $\rho$ 的规模/计算缩减仍是依赖具体裁剪规则与冗余比例的可行性假设，而非已证单调占优定理。但它引入两个新约束：**门控必须落在共享语义空间（§8.5），并须加每模态反饥饿下界（§8.6 式 57）**。这不是对 §2.6 的否定，而是把「$M$ 私有」的保守结论在冗余显著场景下放宽的**激进扩展**。

**落地判据（可检验）**：

| 判据 | 实验 | 阈值 |
|---|---|---|
| $q$ 是否够大 | 跨模态预测探针：用其余模态预测本模态 token 的互信息估计 $\hat I_{\cap}$ | $\hat q > 0.5$ 才值得上 $P_1$ |
| 冗余是否可被 $\hat W$ 捕捉 | 共享门控 $\hat W$ 下，$s^{\mathrm{cross}}$ 与 $s^{\mathrm{intra}}$ 的差 | 差显著 > 0（否则 $P_1$ 无增益） |
| 是否触发模态饥饿 | 训练中每模态 $\mathbb{E}[\mathrm{keep}_{m,t}]$ 曲线 | 任意模态跌破 $\epsilon_m$ 即回退 $P_0$ |

**落地顺序**：先 $P_1$（跨模态门控 + 私有 $M$）验证 $q$ 与增益，再评估 $P_2$（共享 $M$）——$P_2$ 的循环依赖（§8.5）未解前不要一步到位。三档伸缩：tiny/small 冒烟用 $P_0$ 验证正确性基线，中型 0.3B–7B 接真实多模态数据时评估 $P_1$ 的 $q$ 与计算收益。

<a id="sec-2.2.42"></a>
## C212 教师可辨识性分层不能解释当前 source-CE 近零（2026-12-12，否定停止）

> **状态：纯只读诊断；没有提出新的可训练损失或结构，因此无新增 Lean 命题、默认变更或 checkpoint schema。该训练化假设在确认段未复现，停止按教师 margin 选源/加权。保留此节是为了避免重复同一尝试，不表示所有区域对应或人工审核硬负例路线被否定。**

对固定文本 query、mask、目标集合和 decoder，记正确图像 source 与数据流下一图像 source 的逐 query 平均 NLL 为 \(L_o,L_a\)，令 \(\Delta_o=L_a-L_o\)（换算 bits 时除以 \(\ln2\)）。教师分层变量为原始 SigLIP pooler 的配对 margin
\[
m_i=\cos(t_I^i,t_T^i)-\frac1{N-1}\sum_{j\ne i}\cos(t_I^i,t_T^j).
\]
它只描述教师在该候选集中的可辨识性，**不是 \(I(T;I)\)、严格条件互信息或人工审核的语义负例标签**。zero-attention 反事实只关闭 `txt_from_img._attend` 输出，保留 query 残差、norm、MLP 与可见文本，也不是完整无源模型。

C208 发现段中，使用全部 1024 行的 \(q_{75}=0.03131459\) 时，高 \(m\) 组在 skip0/32 的 \(\Delta_o\) 为 +0.00269/+0.00240 bits/query，区间不跨 0；但两窗口有 240 个重叠 own 行，不是独立复现，且改用发现行自身 \(q_{75}=0.02805732\) 后降为 +0.00098/+0.00063 且区间跨 0。C197 control/memory/gate/token 同域四臂未形成稳定同向结果。

预注册确认使用固定 eval 全局行 600–999 的偶数 own 行与紧随其后的 other，共 200 条；两阈值下，p0h_s400 高组 \(\Delta_o\) 分别约 −0.00050/−0.00057，C66-LIF 约 −0.00196/−0.00185 bits/query，高−低点估计均为负。C66 高组两个区间均低于 0。故不能声称“低条件信息样本掩盖了学生正确源优势”，也不能把高 zero-attention 敏感性改造成样本加权或门控目标。该结论只覆盖当前 checkpoint、Flickr eval、all-mask query、非特殊奇数内容目标和 no-valid decoder；不证明互信息为零、图像完全无用或区域/短语对应、审核硬负例、其他 decoder 协议均无效。固定 uint8 eval 与历史流式图像变换不是逐位同输入，zero 效应不得跨协议直接比较。完整顺序映射、阈值敏感性和区间见 [C212 报告](../experiments/2026-12-12_c212-source-teacher-strata/README.md)。

---

## 2026-12-14 归档整理迁入

> 本批迁入满足 archive 准入：正文自身结论明确否定、停止或排除该方向，而非仅因“默认关闭”。
> 原文件（active.md / dev.md）保留 `<a id>` 指针，旧链接仍可定位；邻近仍有开放前提的候选留在 dev.md。

### 从 active.md 迁入

<a id="sec-2.2.25"></a>
#### 2.2.25 线性源 reader：均值瓶颈诊断（`cross_txt_reader=linear`，默认 attention）

> **状态（2026-12-11）：实现为 opt-in 诊断，默认 `attention`；Lean 已过；100 步 B=1/g=4 未通过。** 此前的损失/目标/前端/去锚实验都保留 `txt_from_img` 的 query→source attention。本节把 `txt_from_img` 换成“source token 掩码均值 → 单层线性 → query 残差”的瓶颈，用来隔离 **reader 侧**是否是跨模态身份无法进入 Z 的原因。它不新增损失、不改变 `img_from_txt`、decoder、共享 core 或 JEPA 目标。

**1. 定义。** 文本 query \(q\in\mathbb R^{B\times L_q\times d}\)，图像 source \(s\in\mathbb R^{B\times N\times d}\)，有效掩码 \(m\in\{0,1\}^{B\times N}\)：
\[
\mu_b=\frac{\sum_{j=1}^{N}m_{bj}s_{bj}}{\max(1,\sum_{j=1}^{N}m_{bj})},\qquad
x_b=q_b+\mathrm{LN}\!\left(W\mu_b+{\bf 1}\right),
\]
其中 \(W\in\mathbb R^{d\times d}\) 为唯一可训练源投影，\(\mathrm{LN}\) 为无仿射 LayerNorm（实现中带默认仿射参数），整行无有效 source 时 \(x_b=0\)，`q_valid=False` 的位置也置零。`source_valid=False` 的位置不进入均值。\(B=1/g=1\) 有定义；没有 batch 统计、队列或跨 step 状态。

**2. 结构性质（Lean `LinearSourceReader.lean`）。**
- **置换不变**：\(\mu\) 对 source token 置换不变，因而 reader 输出对 source 顺序不变。
- **消息只经均值**：若两组 source 的掩码均值相等，则对任意线性 \(W\) 消息相同；存在两个**不同**的 `Fin 2` source（如 \([1,-1]\) 与 \([-1,1]\)）具有相同均值与相同消息。因此线性 reader 原则上无法恢复仅由 token 顺序/排列携带的信息，实验只能检验“均值级”跨模态身份是否足以驱动文本解码。
- **范数界**：\(\|\mu\|\le \frac1N\sum_j\|s_j\|\)；source 幅度只线性进入消息，随后由 LN 定标。该界只覆盖均值，不覆盖完整编码器或梯度稳定性。

**3. 功能类边界。** attention reader 的每条消息是 query 相关的 source 值凸组合，
\[
h(q,s)=\sum_j \alpha_j(q,s)\,v(s_j),
\]
其函数类严格包含“与 query 无关的 source 均值 + 固定线性映射”这一子类；线性 reader 不是 attention reader 的等价重参数化，而是一个**有意收窄的瓶颈**。因此：
- 若跨模态身份缺口来自 reader 可以用 token 级路由“绕开”均值/全局共享结构，线性瓶颈应迫使编码器把可解码身份放进均值 Z，cross 探针应改善；
- 若 cross 探针仍不动，则不能把缺口归因于 reader 路由；应转向共享 core/目标的模态分离或 decoder 侧。

**4. 与探针口径的关系。** `probe_teacher_ridge.py` 的 self/cross 岭回归只读 **pooled Z**，不经过 reader；因此探针是独立于 reader 选择的验收通道。`cross_txt` 训练 loss 通过 `txt_from_img` 重建文本，在线性 reader 下强制“图像均值 Z → 文本 token”通路；它下降本身不证明 Z 对齐，只有探针的 cross R²/top1 与 direct JEPA own−other 才算证据。

**5. 边界与不声称。**
- 只替换 `txt_from_img`，`img_from_txt` 仍是 attention，方向不对称；不能据此声称双向 reader 都受限或都不受限。
- 线性瓶颈会移除文本 decoder 可用的 token 级 source 结构，`cross_txt` loss 可能因表达能力下降而升高，这与 Z 对齐无关；不得用训练 loss 单独判断机制成败。
- 均值池化不区分“同一均值由不同 token 组成”，因此该诊断对依赖空间/词序的跨模态身份偏保守；阴性结果不能否定 token 级对齐方法，阳性结果也不能证明语义泛化。
- 不声称线性 reader 应转默认；默认仍是 `attention`，只有探针与 direct cross 同时改善才考虑后续。

**6. Lean。** `LinearSourceReader.lean` 验证：求和的置换不变、均值置换不变、均值相等 ⇒ 消息相等、均值范数界，以及存在两个不同 source 具有相同消息（非单射边界）。不验证：LayerNorm 仿射参数、\(W\) 的可学习性与优化可达性、attention 对照、梯度稳定性或检索收益。

**7. 实验门禁。** `linearreader` 臂：`--cross-txt-reader linear --cross-txt-q-adapter none`，其余保持 control 配方（0.3B/B=1/g=4/Flickr-only/100 步单 seed）。先跑 1 步确认可前向/反向与 ckpt 恢复，再做 100 步；记录 step1 与 step100 的 self/cross R²/top1、direct JEPA own−other、token 几何与训练 loss 分项。只有 cross 探针或 direct own−other 改善且 self 不退化，才考虑延长或转默认；否则停止该方向，不再叠加同类损失项。

**8. 100 步结果（负）。** 训练轨迹几乎与 control 重合：step100 total 5.00（control 5.04），`cross_txt` 5.41→4.40（control 5.11→4.50），`recon_txt` 5.09→4.83（4.84）。探针 image final self 0.278/90.3%、cross 0.0093/top1 1.9%–4.9%；text final self 0.312/56.3%、cross 0.0076/top1 1.0%–4.9%；direct final G=4 26%/27%、own−other +0.0013；与 control（cross 0.0096/0.0079、direct 25%/27%、own−other +0.0019）无实质差异。结论：当前 attention reader 在该配方下已近似均值读取，reader 函数类不是跨模态身份的逃逸口；`cross_txt` 可由语言先验/位置/均值外观拟合，缺少实例判别压力。该负结果只覆盖单 seed、100 步、该 init/数据/配方；不否定 instance-level 对比目标。

<a id="sec-2.2.29"></a>
#### 2.2.29 token 级教师锚定（固定共享投影；候选，默认关闭）

> **状态（2026-12-11）：已实现、默认 0；100 步实验待跑。** 证据链：300 步 + 教师 attention 读出对照显示（a）共享 query 在 B=1/g=4、1200 样本下仍停在均匀点（熵 0.9999），（b）把教师图像 pooler 的 attention 权重（熵 0.819）直接作用在学生 token 上，cross/top1 与 mean 读出逐项相同。结论：**缺的不是池化选择，而是学生 token 本身已丢失教师 token 几何**；因此需要 token 级教师锚定，而不是继续换读出。

**1. 定义。** 冻结教师 token 为 \(t_j\in\mathbb R^D\)（图像 patch / 文本 token 的 hidden，\(D=768\)），学生共同 \(Z\) token 为 \(z_j\in\mathbb R^d\)（\(d=256\)）。取**固定、共享、不可学习**的投影 \(R\in\mathbb R^{d\times D}\)，其行正交并乘 \(\sqrt{D/d}\)：
\[
R R^\top=\frac{D}{d}I_d,\qquad u_j:=R t_j\in\mathbb R^d .
\]
训练目标为逐有效 token 的余弦（\(m_j\in\{0,1\}\)，\(\mathcal L_T=\frac12(\mathcal L_T^{I}+\mathcal L_T^{T})\)）：
\[
\mathcal L_T^{m}=\frac{\sum_j m_j\left[1-\cos(z_j,u_j)\right]}{\max(\sum_j m_j,1)},\qquad
\cos(z,u)=\frac{\langle z,u\rangle}{\max(\|z\|\|u\|,\varepsilon)} .
\]
教师始终 stop-gradient，\(R\) 是 buffer；\(B=1\) 逐 token 有定义，不使用任何 batch 统计。与 C42/C43 的区别：目标不是 pooled 向量，而是每个 token；与 C46 的区别：投影固定、不可学习，避免适配器吸收样本特异信息。

**2. 命题（代数）。**
- **(P1) 完美 token 匹配 \(\Rightarrow\) pooled 匹配。** 若 \(z_j=R t_j\) 对全部有效 token 成立，则对任意凸权重 \(\alpha_j\ge0,\ \sum_j\alpha_j=1\)：
  \[
  \sum_j\alpha_j z_j=\sum_j\alpha_j R t_j=R\Big(\sum_j\alpha_j t_j\Big).
  \]
  即学生 pooled 读出恰是教师 pooled token 的同一个线性像，池化方式（mean/attention）不再改变结论。Lean：`TeacherTokenAnchor.map_convex_combination` / `pooled_of_token_match`。
- **(P2) 等距保余弦。** 若 \(R\) 在相关子空间上是线性等距（\(\langle Rx,Ry\rangle=\langle x,y\rangle\)），则 pooled 读出的余弦与教师侧完全相同：\(\cos(Rx,Ry)=\cos(x,y)\)。Lean：`cosine_isometry` / `pooled_cosine_isometry`。本实现用行正交 \(RR^\top=\frac{D}{d}I\)，在行空间内等价于缩放等距；对行空间外的分量是正交投影，随机 \(R\) 下由 Johnson–Lindenstrauss 给出近似保距（本仓库不形式化概率集中）。
- **(P3) 反塌缩是构造性的。** 若所有 \(u_j\) 互不相同，则常数学生 token \(z_j\equiv z\) 不可能让每项余弦都为 1；因此该目标天然惩罚 token 塌缩。反之，若教师 token 本身常数（不会在此设置发生），目标无信号。

**3. 边界与不声称。**
- 不证明学生 head 能实现 \(z=R t\)（容量/优化可达性），不证明 100–300 步内损失下降到足以保检索；只给出“若 token 匹配，则 pooled/检索几何继承教师”的充分条件。
- 行正交 \(R\) 只保证行空间内精确保内积；\(768\to256\) 的随机投影对 512 个候选的检索 top1 有可测损失（只读检查：教师原生 512 候选 i2t/t2i 3.7%/3.3%，随机投影 256 维后 1.8%/1.2%，own−other 几乎不变），所以 (P2) 是上界不是保证。
- 逐 token 余弦不约束范数，也不约束 token 顺序之外的位置对应；实现要求学生/教师 token 数严格一致，否则 fail-closed。
- 该目标与 JEPA/recon 存在张力：\(R t\) 是教师坐标，不保证可重建图像；权重过大可能损害重建，需按门禁验收。
- 不声称语义 grounding、教师身份等价或跨模态配对完成；它只把“token 几何”这一必要条件接上。

**4. 实现与门禁。** `teacher_token_anchor_weight`（默认 0）；开启时要求 SigLIP 双塔冻结，并要求 `cfg.dim <= D`。\(R\) 由固定种子 `teacher_token_anchor_seed=20261211` 的 QR 确定性生成并随 state_dict 保存；旧 ckpt 缺该 buffer 时允许缺失。单测覆盖：完美匹配零损失、常数 token 正损失、掩码/空模态、B=1 梯度、形状 fail-closed、buffer 行正交且不训练。首个 100 步臂：control 配方 + `teacher_token_anchor_weight=0.2`，mean 读出，B=1/g=4；验收看 direct cross own−other/top1、head-space holdout 检索与 self/cross R² 是否同时高于 300 步基线（direct own−other +0.0116、head holdout own−other +0.0230、top1 约 1–2%）。若损失下降但检索不动，说明 token 匹配不足以恢复身份，停止该方向并转架构决策。

**5. 100 步否定与 pre-MLP 定位（2026-12-11）。** `ttachor` 臂：token 锚定 loss 从 0.991 降到 0.526（逐 token cos≈0.47），NP 从 0.507 降到 0.285，`jepa` 从 0.124 升到 0.156，训练健康；但探针 mean/teacher 两种读出的 image cross R² 0.0089/0.0083、text 0.0071/0.0063，direct 1.0%、own−other +0.0001/+0.0003，与 control 同水平。只读检查冻结教师 **pre-MLP** 表示（图像 `attention(probe, tokens)` 输出、文本末位/末位有效 hidden）在 512 条 eval 上跨模态检索为 0.39%/0.20%（随机 0.2%）、own−other≈0；最终 pooler 为 3.7%/3.3%。因此 SigLIP2 的跨模态对齐完全在 pooler 的 MLP/线性 head 之后，token/hidden 空间在任何一层都不对齐。**(P1)(P2) 的“若 token 匹配则继承”在代数上成立，但前提“教师 token 已对齐”不成立**；C46/TTA 以及 mean/attention/教师 attention 三种读出在数学上都无法转移身份。该路线不延长、不扫权重。

**6. 变体 (b)：共享教师 pooler 适配器（`native_pool_shared_adapter`，默认关闭）。** 唯一可转移的对象是最终 pooler \(t^I,t^T\)（已跨模态对齐）。令共享线性映射 \(A:\mathbb R^d\to\mathbb R^D\)，目标
\[
\mathcal L_A=\tfrac12\left[(1-\cos(Ap_i,t^I))+(1-\cos(Ap_t,t^T))\right],
\]
其中 \(p_i,p_t\) 是样本读出。若 \(Ap_i=t^I\) 且 \(Ap_t=t^T\)，则 \(\cos(Ap_i,Ap_t)=\cos(t^I,t^T)\)，对齐在 \(A\) 空间精确继承；与 C42 的**分开**适配器不同，共享 \(A\) 不能各自吸收模态。边界：只保证 \(A\) 空间对齐，不保证原 Z 余弦对齐（\(A\) 的核方向不可见）；不保证 \(A\) 可学或 100 步内残差足够小；教师 pooler 自身在 512 候选的 3.7%/3.3% 是上限，103 候选约 14.6%/10.7%。实验 `sharednp`（weight 0.5、mean 读出、无 contrast），验收用探针新增的 `sample_adapter` 空间 holdout 检索，与同一 holdout 的教师 native 对照。

**7. 共享适配器 100 步结果与 margin–误差界（2026-12-11）。** `sharednp`：NP 0.641→0.178（cos≈0.82），jepa 0.124→0.126，拟合明显好于分开适配器；但 A 空间 holdout 检索 i2t/t2i = 0.0%/1.9%、own−other +0.0002（own/other≈0.021），窗口 G=2/4/8/16 全随机；同一 holdout 教师 native 为 14.6%/10.7%、own−other +0.0201。原因由扰动界给出（Lean `TeacherTokenAnchor.inner_perturbation`）：若单位读出与教师特征的误差不超过 \(\varepsilon\)，则跨模态内积逐条目误差 \(\le 2\varepsilon\)；教师 margin 仅约 0.02，保序需要 \(\varepsilon<0.01\)，而 cos 0.82 对应单位误差范数 \(\sqrt{2(1-0.82)}\approx0.6\)。因此“学习一个映射去复现教师对齐”的路线（C42/C43/CPD/TTA/共享 A/对比头）被同一不等式挡住：**误差尺度远大于教师信号尺度**。在冻结 token + 小样本预算下，跨模态对齐只能通过直接接入教师 pooler 输出或显著扩大配对数据实现；这是架构决策，不再增加同族蒸馏损失。

**8. 共享适配器 1600 步结果（6400 次采样，仍否定；2026-12-11）。** `sharednp` 1600 步：NP 0.641→0.137（cos≈0.86），jepa 0.145，能量 0.203/0.047，训练健康；A 空间 holdout 检索 i2t/t2i = **0.0%/0.97%**、own−other +0.0036（own/other cos 0.0346/0.0311），仍为随机。内容 cross R² holdout 0.0141/0.0157、**train 0.0484/0.0456**，self R² 0.314/0.316。即 6400 次采样后适配器只拟合了共模方向；训练集上的 cross R² 上限仍约 5%，说明瓶颈是 pooled 内容的跨模态样本身份，而不是映射容量、过拟合或预算不足。结合 §2.2.30 的 \(g\) 零样本 8.7%/3.9%，当前架构下可靠的样本级对齐只能来自确定性教师 pooler \(g\)，而不是任何从内容 Z 学到的投影。

<a id="sec-2.2.32"></a>
#### 2.2.32 跨模态全局预测（掩码内容 → 配对教师 g；默认关闭）

> **状态（2026-12-11）：已实现、默认 0；100 步实验否定，停止该方向。** §2.2.30 的边界是 \(g\) 不能进入被掩上下文（全图泄漏）；本节让**内容 token 通过无泄漏的预测任务**去学习对齐：输入只用掩码后的内容，目标是配对模态的干净教师 \(g\)。100 步结果显示：predictor 的余弦几乎全部由逐模态共模方向贡献，逐样本可辨识变化只有教师 \(g\) 的约 5%，内容 token 的跨模态几何没有任何移动。

**1. 定义。** 设掩码输入的内容编码为 \(Z^{vis}_m\)（在线编码器，位置掩码 \(M_m\)），干净输入的教师全局 token 为 \(g^I,g^T\)（§2.2.30，stop-gradient）。共享 predictor \(P_\psi:\mathbb R^d\to\mathbb R^d\)（2 层 MLP），
\[
p_m=\mathrm{maskedmean}(Z^{vis}_m),\qquad q_I=P_\psi(p_I),\quad q_T=P_\psi(p_T),
\]
\[
\mathcal L_{GP}=\tfrac12\left[(1-\cos(q_I,g^T))+(1-\cos(q_T,g^I))\right],
\]
只在配对有效行上平均。\(B=1\) 逐样本有定义，无 batch 统计。

**2. 命题。**
- **(P1) 精确命中时继承对齐。** 若 \(q_I=g^T\) 且 \(q_T=g^I\)，则 \(\cos(q_I,q_T)=\cos(g^T,g^I)\)。Lean：`TeacherTokenAnchor.pred_cosine_of_exact`；近似误差由已有的 2ε 扰动界约束。
- **(P2) 无泄漏。** \(p_m\) 只依赖掩码后的输入与掩码位置；\(g\) 是 detach 的干净教师目标。图像侧不会看到被掩 patch 的教师信息，文本侧同理。
- **(P3) 反塌缩是构造性的。** 若内容池化塌缩为常数 \(c\)，则 \(q_m=P_\psi(c)\) 为常数，无法同时匹配逐样本变化的 \(g^T,g^I\)；因此该目标对内容塌缩给出正损失（除非教师 g 本身常数）。
- **(P4) 共享 predictor 的作用。** 同一个 \(P_\psi\) 必须同时把两个模态的可见内容映射到教师空间；若两个模态的 \(p\) 各自可分，共享映射迫使它们落在同一坐标系（与 §2.2.29(b) 相同的共享性论证），但精确性仍受 margin–误差界约束。

**3. 边界与不声称。**
- 训练输入是掩码内容、推理探针输入是干净内容，存在分布偏移；不证明干净池化也会命中 \(g\)。
- 仍受 §2.2.29 的 margin–误差界限制：教师 margin≈0.02，精确继承需要误差<0.01；本目标只提供**稠密、逐样本、无泄漏**的训练信号，不保证 400–1600 配对内达到该精度。
- 只通过均值 \(p_m\) 反传内容 token，不保证逐 token 对齐；不把 \(g\) 接回 core/decoder，不改生成路径。
- 不证明比对比头/蒸馏更好；若 pred 空间检索仍随机，应停止该方向而不是扫权重。

**4. 实现与门禁。** `teacher_global_pred_weight`（默认 0，要求 `teacher_global_token=True`）、`teacher_global_pred_hidden=512`；predictor 随 state_dict 保存，旧 ckpt 允许缺失。单测覆盖精确零损失、错配正损失、空配对旁路、B=1 梯度与模型级 predictor 统计。实验 `globalpred` = `globaltok` + weight 0.5，100 步；验收用探针新增的 `--sample-pooling pred`（干净内容池化 → ckpt predictor）看 holdout 检索是否高于 1%，以及内容 mean 的 cross R² 是否上升。

**5. 100 步结果（2026-12-11，否定）。**
- 训练轨迹：`teacher_global_pred` 0.989→0.210（25）→0.225（50）→0.184（75）→0.178（100），即平均 \(\cos\approx0.82\)；jepa 0.124→0.140，native_pool 0.507→0.386，`sample_contrast` 4.9→5.6（对比头未改善），无 NaN。
- **余弦的共模成分**：对 16 条 eval 样本直接测 predictor，掩码输入下 \(\cos(q_I,g^T)=0.887\)、\(\cos(q_T,g^I)=0.733\)，与训练一致；但 predictor 输出的逐样本标准差仅 0.030/0.043（干净输入 0.042/0.028），而教师 \(g\) 的标准差为 0.640/0.431。即 0.82 的余弦几乎全部来自共享常数方向，逐样本可辨识部分约为教师的 5%。
- **pred 空间检索（干净内容池化 → ckpt predictor）**：holdout 103 候选 direct i2t/t2i 均 1.0%（随机 1.0%），own−other \(+6.5\times10^{-5}\)；ckpt 自带对比头在 pred 输出上也退化到随机（own−other \(3.7\times10^{-5}\)）。predictor 输出不能当作表征使用。
- **内容 token（mean 探针）**：`globalpred` vs `globaltok` vs `control` 的 final cross R² 为 image 0.0077/0.0080/0.0096、text 0.0056/0.0069/0.0079；direct 1.0%/1.0% vs 1.9%/1.0% vs 1.0%/1.0%，own−other 均在 \(1\times10^{-4}\) 量级。三者在单 seed 噪声内一致，内容 token 的跨模态几何没有移动。

**6. 结论与边界。** 本目标确实提供了无泄漏、逐样本、B=1 可用的训练信号，且 P1–P4 的代数命题仍成立；但“余弦高”不等于“保留了样本可辨识信息”：当目标 \(g\) 与 predictor 输出都含强共模分量时，\(\mathcal L_{GP}\) 可以在几乎没有传递身份信息的情况下降到 0.18。因此不以 `teacher_global_pred` 训练损失或余弦作为对齐证据；该机制不转默认、不扫权重。后续任何“学习映射复现教师”的方案，验收必须先扣除共模（逐样本标准差或中心化余弦），再看 holdout 检索。

<a id="sec-2.2.33"></a>
#### 2.2.33 token 居中方差下限（VICReg 式；默认关闭）

> **状态（2026-12-11）：已实现、默认 0；Lean 与单测通过；100/800 步实验否定（weight 0.1 只能减速，不能阻止塌缩），不转默认、不扫权重。** 动机：§2.2.32 的 1600 步 P1 对比实验把序列内 token 的居中能量从 0.21 压到 0.004（JEPA 同时变得平凡），而 Gram 与 cosine 类项在共模主导时对尺度/能量塌缩几乎不敏感。逐维 VICReg hinge 的 100 步 sanity 能量为 0.054，与同配方 `emacenteranti_s100` 的 0.062 在噪声内；但逐维 hinge 有把强维方差搬到弱维、从而降低总能量的激励，因此本节对**总能量**取下限。

**1. 定义。** 对模态 \(m\)、序列 \(s\) 的有效 token \(X_s\in\mathbb R^{N_s\times d}\)（\(N_s\ge2\)），
\[
\bar x_s=\frac1{N_s}\sum_{i\in \mathrm{valid}}x_{s,i},\qquad
r_{s,i}=x_{s,i}-\bar x_s,\qquad
v_{s,j}=\frac1{N_s}\sum_{i\in \mathrm{valid}}r_{s,i,j}^2,\qquad
\bar v_s=\frac1d\sum_{j=1}^d v_{s,j}.
\]
下限损失
\[
\mathcal L_{\mathrm{var}}=\frac1{|\mathcal S|}\sum_{s\in\mathcal S}
\max\!\left(0,\ \gamma_m-\sqrt{\bar v_s+\epsilon}\right),
\]
\(\mathcal S=\{s:N_s\ge2\}\)；\(\mathcal S=\varnothing\) 时返回连接输入的精确零。图像与文本分别计算（默认 \(\gamma_{\text{img}}=0.2\)、\(\gamma_{\text{txt}}=0.1\)，即锚 RMS 的约 42%/40%），再按现有 `mscale` 的模态门控相加。

**2. 命题。**
- **(P1) 非负。** \(\mathcal L_{\mathrm{var}}\ge0\)。
- **(P2) 零集。** \(\epsilon=0\) 时 \(\mathcal L_{\mathrm{var}}=0\iff \forall s,\ \bar v_s\ge\gamma_m^2\)（Lean `hinge_eq_zero_iff` 作用于 \(\bar v_s\)）。
- **(P3) 居中平移不变。** 对每个序列加常数向量 \(c\) 不改变 \(v_{s,j}\)、\(\bar v_s\) 与损失（Lean `cvar_shift`、`cvarMean_shift`）。
- **(P4) 尺度敏感。** \(\bar v(cX)=c^2\bar v(X)\)；当 \(\bar v_s<\gamma_m^2\) 且 \(0<c<1\) 时损失严格增大（Lean `cvar_scale`、`cvarMean_scale`、`hinge_scale_lt`）。这是与 cosine/Gram 的互补点：后者对整体缩放不变，不能单独阻止能量塌缩。
- **(P5) 梯度。** \(\epsilon=0\) 且 \(\bar v_s<\gamma_m^2\) 时，
\[
\frac{\partial \mathcal L}{\partial r_{s,i,j}}
=-\frac{1}{|\mathcal S|\,d\,N_s\sqrt{\bar v_s}}\,r_{s,i,j},
\]
即所有维按同一比例被推离序列均值，不改变维间相对分布；\(\sum_i \partial \mathcal L/\partial r_{s,i,j}=0\)，不破坏居中。
- **(P6) B=1 可估计。** 统计量只用单序列的 \(N_s\) 个 token，不做 batch/DDP 归约；代价 \(O(BLd)\)，与 token 数线性。

**3. 边界与不声称。**
- 总能量下限不是秩/协方差约束：可以保持能量而把所有方差集中到少数维；不保证有效秩、各向同性或语义解耦。
- \(\gamma_m\) 是 Z 空间的 RMS 尺度，必须相对当前编码器输出量级设定；锚能量 image≈0.23、text≈0.06，对应 RMS≈0.48/0.25，默认 0.2/0.1 是保守下限，不是通用常数。
- 有偏方差在 \(N_s\) 小时噪声大（文本约 20 token）；\(N_s=2\) 时 \(\bar v\) 只由一对差值决定。\(N_s<2\) 精确旁路。
- 与 pooled 对比存在张力：对比头只需样本级可分，天然倾向“序列内共享一个常数”；本项只提供反向压力，不保证优化器采用它，也不保证对齐或检索收益。
- 不替代 JEPA 的 LN 目标、Gram 锚或居中锚；不证明收敛、不证明能修复 head-space margin 与 direct 检索的脱节。
- 与 §2.2.32 的教训一致：验收看 direct/holdout 检索与能量轨迹，不看单项损失下降。

**4. 实现与门禁。** 配置 `token_var_weight`（默认 0）、`token_var_gamma_img=0.2`、`token_var_gamma_txt=0.1`、`token_var_eps=1e-6`；CLI 同名四参数。`training.losses.token_variance_floor_loss` 在在线 `img_tokens/txt_tokens` 上逐序列计算；`base/parts/total`、`JEPA_GRAD_TRACE` 与 stats（`token_var_{energy,active_fraction,sequences,tokens}_{img,txt}`）已接入。单测覆盖常数 token 命中下限、能量达标零损失、pad 排除、空/单 token 旁路、平移不变、缩小增大、梯度有限非零且方向展开、参数拒绝、多序列平均。实验臂 `varfloor` = `control` + `--token-var-weight 0.1`；`emafloor` = `emacenteranti` + 同一权重，用于检验它能否阻止 §4y 的能量塌缩。

**5. 100/800 步结果（2026-12-11，weight 0.1 不足）。**
- 100 步：step50 图像能量 0.031 触发下限（`token_var=0.026`、active 0.75），step100 回到 0.059、jepa 0.108；探针 cross R² 0.0106/0.0080、direct 1.0%/1.0%，与 `emacenteranti_s100`（0.062、0.0105/0.0051）在噪声内一致——护栏只短暂介入，不改变端点。
- 800 步：图像能量 0.072→0.048→**0.015**，下限在 700 后持续 active（`token_var` 0.009→0.076），但能量仍跌破 \(\gamma^2=0.04\)；jepa 0.143→0.055→**0.036**（对照 `emacenteranti` 800 步为 0.014，略好但仍近平凡）；对比头 holdout 1.9%/5.8%、direct 1.0%/1.0%。
- 量级：`token_var` 贡献 0.076，而 contrast+anti 约 4.8，小两个量级。下限只能减速，不能阻止塌缩。该权重下不构成可用的反塌缩机制；**不转默认、不扫权重**。若继续 P1，必须先把反塌缩项的量级/形式与对比项匹配纳入推导，或改对比的取数方式（例如不对 pooled 均值施加对比压力），而不是继续调小项权重。

<a id="sec-2.2.34"></a>
#### 2.2.34 predictor 输出队列的 VICReg 反塌缩（默认关闭）

> **状态（2026-12-11）：已实现、默认 0；100 步否定（anti 活跃但 q 仍低方差，pred/direct 随机），不转默认、不扫权重。** 动机：§2.2.32 的 \(\mathcal L_{GP}\) 只有 cosine，q 可以退化为逐样本近似常数而仍与 \(g\) 的共模方向保持高余弦；§2.2.33 的 800 步结果又说明 token 侧弱 hinge 无法对抗强对比。本节把反塌缩放到 **q 的样本级队列**上，直接排除“q 常数”这一平凡解。

**1. 定义。** 取 §2.2.32 的当前输出 \(q_I,q_T\in\mathbb R^{B\times d}\)（配对有效行）。维护 FIFO 队列 \(\mathcal Q\)（容量 \(C\)，存 detached 历史 \(q\)），每一步令 \(R=[\mathcal Q;q_I;q_T]\)（\(N=|\mathcal Q|+2B\)），
\[
\mathcal L_{anti}=\frac1d\sum_{j=1}^d \max\!\left(0,\gamma-\sqrt{\hat v_j+\epsilon}\right)^2
+\lambda_{cov}\frac{1}{d}\sum_{i\ne j}\hat c_{ij}^2,
\]
其中 \(\hat v_j,\hat c_{ij}\) 是 \(R\) 去均值后的无偏方差/协方差（协方差项用逐维尺度归一的相关矩阵，至 \(N\ge d+1\) 才启用）。实现复用 `model.sample_contrast.queue_vicreg(use_scale=False)`；队列复用 `SampleQueue`。

**2. 命题。**
- **(P1) 常数 q 不是零集。** 若 \(q\equiv c\)，则 \(\hat v_j=0\)，方差 hinge 为 \((\gamma-\sqrt\epsilon)^2>0\)（Lean `SampleQueueReg.var_const_zero`、`const_hinge_pos`）。这正是 §2.2.32 缺失的排除项。
- **(P2) 精确解不被排除。** 若 \(q=g\) 且 \(g\) 的逐维样本 std \(\ge\gamma\)，则方差项为 0；\(\gamma=1\) 与 §2.2.30 的 \(\mathrm{LN}(R t_{\text{pooler}})\) 尺度匹配。该条件在有限队列上是近似的，不保证每一维都达标。
- **(P3) B=1 可估计。** 每步只入队 \(2B=2\) 行；\(N\ge\text{min\_count}=32\) 在 16 步后达到，协方差项在 \(N\ge d+1=257\) 行（约 129 步）后启用。统计量来自跨 step 队列，不依赖 batch。
- **(P4) 与 cos 目标的互补性。** cosine 只约束方向、对 q 的逐样本方差没有下界；本项给出方差下界，使“常数 q”不能通过 cos 项。

**3. 边界与不声称。**
- 队列行是历史 replay，分布随训练漂移；`use_scale=False` 避免把 stale 行当作当前 batch 放大。
- 方差/相关项只约束 q 的样本级分布，不保证 q 的每个样本特异方向与 \(g\) 的身份方向一致；也不保证内容 token 对齐。
- \(\gamma\) 必须与 g 的尺度匹配（LN 目标约 1）；\(\lambda_{cov}\) 在 \(N<d+1\) 时强制为 0。
- 队列是运行状态，随 checkpoint 保存；旧 ckpt 允许缺失并从空队列开始；DDP 下 rank-local，不做全局归约。
- 该机制可能把 q 的方差推高到噪声方向而不改善检索；验收仍看 pred/direct holdout 检索与 predictor 输出的逐样本 std，不看单项损失。

**4. 实现与门禁。** 配置 `teacher_global_pred_anti_weight`（默认 0）、`_gamma=1.0`、`_cov=0.04`、`_min_count=32`、`_queue=512`、`_eps=1e-6`；要求 `teacher_global_pred_weight>0`。`model/jepa.py` 创建 `teacher_global_pred_queue`（`SampleQueue`），`training/losses.py` 在 §2.2.32 之后计算并记录 `teacher_global_pred_anti_{n,var,cov,cov_eff}`，入队 detached q。单测覆盖 q 行暴露、常数队列正 hinge、扩散队列零 hinge、低于 min_count 旁路；`gpanti` = `globalpred` + anti 1.0，先 100 步看 predictor 输出 std 与 pred 检索，再按 400/800 步复测。

**5. 100 步结果（2026-12-11，否定）。**
- 训练：anti 在 step16（n≥32）启用，25/50/75/100 为 0.647/3.471/4.186/**4.577**；pred cos 损失 0.196（cos≈0.80），jepa 0.133，图像能量 0.149，无 NaN。
- pred 探针：direct **1.0%/1.0%**、own−other −0.0000；self R² 0.240/0.275、cross 0.0069/0.0058；mean 探针 direct 1.0%/1.0%。
- 直接测 q：干净 std 0.050/0.033、掩码 0.035/0.033（教师 \(g\) 为 0.640/0.431）；\(q_I\cdot q_T\) 为 −0.042/−0.056；q 对跨模态 \(g\) 的余弦仍 0.85/0.72。**anti 损失很大，但评估分布上的 q 仍低方差**；cos 的共模方向继续主导。
- 结论：队列 VICReg 在 weight 1.0 下没有修复 §2.2.32 的常数解，pred/direct 仍随机；不转默认、不扫权重。这否定“在 q 队列上加方差项即可去掉共模”的简单假设。更可能的原因是 pooled 内容本身缺少跨模态共享的逐样本身份，任何映射只能落到共模方向。后续应先验证 pooled 内容中的配对身份是否可线性解码（现有 ridge cross 9.7% 只是单向线索），再设计损失。

<a id="sec-2.2.36"></a>
#### 2.2.36 教师键控的样本级对比（P1 变体，默认关闭）

> **状态（2026-12-11）：数学与 Lean 门禁通过；实现为 opt-in、默认 0；100/400/800/B=4 步均否定（held-out head 检索 0–1%，内容 direct 1.9%，未达 3% 门禁），不转默认、不扫权重。** 这不是新主干结构，而是把 §2.2.30 的确定性教师 \(g\) 从“回归目标”改为“对比 key”，直接优化样本级排序 margin；诊断依据是 §2.2.32/§2.2.34 的共模常数解与 §2.2.35 的阶梯阴性。

**1. 动机。** 已有的样本级对比都用学生自己的 pooled Z 作 key：`sample_contrast`（在线键）、`target_key_contrast`（EMA 学生键）、§2.2.34 的 predictor 队列。它们共同的失败模式是 key 与 query 同源、共模占主导，头空间可分但教师身份检索仍随机；cos-only 目标（§2.2.32）更可以直接用共模把损失压低。冻结教师 \(g=\mathrm{LN}(R\,t_{\text{pooler}})\) 在 103 候选零样本 i2t/t2i = 8.7%/3.9%、own−other 0.0187（§2.2.30），是全项目唯一稳定的样本身份信号。把 \(g\) 用作 key 有三点结构优势：

1. key 固定且来自教师，不存在学生键队列的陈旧编码器或“key 与 query 一起塌缩”问题；
2. SigLIP pairwise / InfoNCE 直接优化正负排序，不要求逐维回归，也不要求 \(\|q\|\approx\|g\|\)；
3. 常数 query 在固定 key 上退化为 1D 打分器；它不能像 cos-only 目标那样靠共模取得低损失（softplus 严格正，见命题 C）。

**2. 定义。** 学生内容池化 \(z^I,z^T\)（默认取**干净输入**的 masked-mean 读出；掩码上下文池化在 §2.2.32 已证明逐样本 std 仅 0.03，不适合作为对比 query；该分支只作样本级读出、不进入 JEPA 目标/decoder，故不构成全图泄漏），共享投影头 \(P\)（无 bias 线性或 MLP），教师 key FIFO \(\mathcal K^T=\{g^T_{n-k}\}\)、\(\mathcal K^I=\{g^I_{n-k}\}\)，query FIFO \(\mathcal Q^I,\mathcal Q^T\) 只用于估计 query 均值。对每条配对样本：

\[
q^I=\mathrm{norm}\big(Pz^I-\mu_q^I\big),\quad q^T=\mathrm{norm}\big(Pz^T-\mu_q^T\big),
\]
\[
k^T=\mathrm{norm}\big(g^T-\mu_k^T\big),\quad k^I=\mathrm{norm}\big(g^I-\mu_k^I\big),
\]
\[
\mathcal L=\tfrac12\big[\mathcal L_{\text{SigLIP}}(q^I,\mathcal K^T\cup\{g^T\})+\mathcal L_{\text{SigLIP}}(q^T,\mathcal K^I\cup\{g^I\})\big],
\]
\[
\mathcal L_{\text{SigLIP}}(q,\mathcal K)=-\frac1N\sum_{i=1}^N\log\sigma\big(y_{ij}(s\,q_i\cdot k_j+b)\big),
\]

其中 \(y_{ij}=+1\) 当且仅当 \(k_j\) 是样本 \(i\) 的配对教师 key。\(\mu_k,\mu_q\) 取队列均值（detach，不含当前行，B=1 无自指）；当前 \(g\) 行与投影 query 行在 optimizer step 末入队。默认 `infonce`（`siglip` 因命题 D 的 1/N 正样本稀释不用于 B=1 + 队列）、\(s=1/0.07\)、\(b=-10\)、队列 256、`min_queue=32`。

**3. 命题与边界。**

- **命题 A（key 中心化是逐 query 偏置）**：对固定 \(q\)，\(\langle q,k-\mu\rangle=\langle q,k\rangle-\langle q,\mu\rangle\)。因此中心化不改变同一 query 下各 key 的排序，但会去掉“共模 key 均值 × query”的逐 query 饱和项；在 \(g_j=\mu+r_j\) 的精确分解下，中心化后的 logit 只依赖残差 \(r_j\)。Lean：`centered_inner`。
- **命题 B（条件性 margin 保持）**：若教师 key 满足 \(\|k_{\text{pos}}\|,\|k_{\text{neg}}\|\le1\)，真实 query 的配对 margin \(\langle u,k_{\text{pos}}\rangle-\langle u,k_{\text{neg}}\rangle\ge m\)，学生 query 满足 \(\|p-u\|\le\varepsilon\)，则 \(2\varepsilon<m\) 时 \(\langle p,k_{\text{pos}}\rangle>\langle p,k_{\text{neg}}\rangle\)。Lean：`margin_preserved`（Cauchy–Schwarz，逐侧误差 \(\varepsilon\)）。**边界**：这是条件性结论，不证明学生能学到该 query；教师 \(g\) 本身在 512 候选只有约 1.8%/1.2%，所以该目标的上限是教师级，不是任意高。
- **命题 C（softplus 严格正）**：任意有限 logit 下 \(\log(1+e^{x})>0\)，故有限参数不存在零损失平凡解；常数 query 只能得到 1D 打分器，不能把损失压到 0。Lean：`softplus_pos`。
- **命题 D（pairwise sigmoid 的 1/N 稀释，实现边界）**：单正样本、\(N-1\) 负样本时，pairwise sigmoid 对正样本的梯度是 \(\sigma(-\text{logit}_{\text{pos}})\)，平均到 \(N\) 个 key 后被 \(1/N\) 稀释；当 \(\text{logit}\approx b=-10\) 时 \(\sigma(10)\approx4.5\times10^{-5}\)，正样本梯度比 InfoNCE 小约 \(N\) 倍。因此 B=1 + 队列的默认应是 `infonce`；`siglip` 只在正负平衡或正样本重加权时使用。100 步 siglip 实测：loss 从约 10 降到 0.037 后不再下降，head 检索 i2t/t2i 0.0–1.9%（随机），正是该常数解。
- **命题 D 的实现边界（balanced siglip）**：把正负项分别取均值再 0.5 加权可去掉 1/N 稀释，但负样本的 `softplus(logit_neg)` 会惩罚“假阳性”，在 key 集拥挤（d 小、queue 大）时可能让常数 query 反而更优。d=16/64/256、128 keys 的合成检查：对齐 query 的损失 0.87/0.51/0.39，常数 query 0.69——只有 d=256 时对齐更优。因此 balanced siglip 只在 d 相对 queue 足够大时可用；B=1 队列建议 bias=0（b=−10 时初始 σ(−10)≈4.5e−5，正样本梯度消失）。
- **队列边界**：key 是冻结教师的输出，不是历史学生状态，因此没有陈旧编码器问题；但队列有限（默认 256）、来自同一数据分布，仍不是当前 batch 的无偏样本。\(\mu_k,\mu_q\) 是队列均值，队列太短（`min_queue`）时精确旁路；教师分布漂移会让中心化均值失配。
- **B=1 边界**：每 microbatch 只有 1 条正样本，负样本全部来自队列；梯度方差高，这是项目要求的最小 batch 路径，不声明稳定收敛。query 行与 key 行分开入队，队列状态随 checkpoint 保存/恢复。
- **池化边界（400 步实测）**：把 query 从 mean 换成可学习 attention pool（熵 0.998–0.9997，10× query lr）后，loss 轨迹与 mean 臂几乎重合，head 检索仍 0–1%、内容 direct 1.9%/1.0%。因此“mean pooling 丢身份”不是唯一瓶颈；可学习池化在该预算下同样学不到选择性。
- **不声称**：该损失不保证内容 Z 一定学到身份；若 pooled 内容本身没有可提取的配对信息，head 无法凭空恢复（§2.2.29 的 5% train/1% holdout 上限）。也不保证不损伤 JEPA/自重建；验收必须同时看 self R²、token 能量与 jepa 轨迹。

**4. 实现。** `teacher_key_contrast_weight/queue/min_queue/temperature/bias/loss/shared/kind/center/energy_weight/energy_gamma`；模型内 `teacher_key_head`、两组教师 key 队列（dim=d）与两组 query 均值队列（dim=proj）；`commit_teacher_key_queue` 在 optimizer step 末提交。`training/losses.py` 只在权重>0 且训练时计算；stats 记录 `valid/n_query/n_key/pos_logit/neg_logit/q_energy/center_norm`。单测覆盖：常数 query 的高损失、队列未满旁路、中心化平移不变、B=1 形状、梯度有限。

**4b. 实验结果（2026-12-11，否定）。** `siglip` 100 步：loss 10→0.037 后不再降，head 检索 all i2t 0.20%、t2i 0%、holdout own−other −0.0020；这是命题 D 的常数解。`infonce` 100 步（clean query、energy floor 0.1）：loss 在 5.32–5.95 间震荡（K≈100–257，log K 附近），q 残差 RMS 0.2–0.28，head 梯度范数 2.2–3.7；400 步（1600 次采样）：loss 5.06–6.12 无趋势；800 步（3200 次采样）：loss 4.58–6.12 仍无趋势，self R² holdout 0.270/0.313、cross 0.016/0.027、direct 1.9%/1.0%、head 检索 0–1%；B=4/g=4、400 步（6400 次采样）：loss 5.60→4.93（仅低于 log 257 0.6 nat），head 检索仍 0–1%、own−other −0.0055、内容 direct 1.9%/1.0%，0.6 nat 是共模不是身份，self R² holdout 0.273/0.316、cross 0.015/0.019、direct 1.9%/1.9%（own−other +0.0157）、head 检索 0–1%（own−other −0.0004），jepa 0.143、无 NaN。合成对照（query 直接含配对身份）300 步可把 loss 从 3.5 降到 1.1，排除实现 bug。结论：瓶颈是内容 pooled 表示缺少跨模态样本身份，而不是 key 质量、聚合口径或映射容量；下一步转 (a) ≥6400 次采样或 (b) 表示接口（教师 g 作为一等 Z 分量 / token 级对应）。

**4c. 内容 bank 对照（linear 100 步，否定）。** 为响应用户方向，另跑一条不使用教师 key 的臂：query/key 都是内容 pooled Z，FIFO 256 负样本，线性共享头 + 队列均值中心化 + InfoNCE。训练 contrast 2.80→1.76（对 400 个已见配对可分），但 head 空间 held-out 检索 0.97%/1.94%、own−other +0.0010，内容 direct 1.0%/1.0%；同时 jepa 0.33、native_pool 0.905，对比与自监督互相干扰。MLP 头 400 步同样失败：head 的 own/other cos 0.947/0.947（退化为近常数），holdout 检索 0.97%/0.97%，内容 direct 1.0%/1.0%、cross 0.010/0.008。说明 B=1 bank 本身不足以让内容 Z 获得可泛化的跨模态身份；该线停止，不再扫权重/头类型。

**4d. 样本级 Z 接口（hybrid，2026-12-11）。** 定义 \(Z_{\text{hy}}=[\mathrm{norm}(g);\,w\,\mathrm{norm}(z_{\text{content}})]\)。103 候选 holdout：\(w=0\) 8.7%/3.9%、\(w=0.5\) 8.7%/2.9%、\(w=1.0\) 6.8%/1.0%；own−other 0.0187/0.0152/0.0099。\(w=0.5\) 保留 g 信号并把内容纳入接口；`model.representation.hybrid_sample_z` 固化该定义。边界：只用于样本级读出/检索，g 与内容都不进入 JEPA 目标/decoder；不声称内容 encoder 对齐。

**4e. balanced siglip + EMA target queue（P1，100 步弱正向）。** 正负项分别平均、bias=0、linear shared 128、queue 256、center、无 anti；contrast 0.62→0.53（常数解 0.69），jepa 0.204、cos 0.896/0.900、var 1.48、无 NaN。head 空间 holdout i2t 2.91%/t2i 0.97%、own−other +0.0018、own/other cos 0.401/0.399（未塌缩）；内容 direct 1.0%/1.0%、cross 0.009/0.012。弱正向、未达 3% 门禁，按协议延长 200 步：contrast 0.508、jepa 0.148、cos 0.926/0.926、var 1.47，head holdout i2t 0.97%/t2i 1.94%、own−other +0.0063、cos 0.270/0.264，内容 direct 1.0%/1.0%；100 步的 2.91% 未复现，回落到随机。balanced siglip 修掉了稀释与塌缩，但检索不随步数增长，否定、不转默认。

> **2026-12-12 审计更正：** 4e 的“head 空间 2.91%/0.97%、0.97%/1.94%”由当时探针的**随机 `sample_contrast` 头**计算（`model/jepa.py` 投影头加载 bug），不能作为头学到/未学到对齐的证据；内容 direct 1.0%/1.0% 与 cross \(R^2\) 0.009/0.012 不受影响，否定仍以内容 direct/门禁为准。修复与影响范围见 [head-load 审计](../experiments/2026-12-12_head-load-audit/README.md)。

**4f. P0 冻结特征 bank（2026-12-13 最终）。** 冻结 SigLIP pooler 特征（768, detach）经 linear shared projection 到 d，queue 256 保存原始特征并按当前头重投影，中心化 + balanced siglip + bias 0；只训头、不回传 encoder。固定 eval 集（512 对，307/102/103）的步数曲线：100 步 holdout **10.68%/8.74%**、margin 0.0916；200 步 14.56%/12.62%、0.1095；300 步 15.53%/16.50%、0.1226；**400 步 20.39%/16.50%、margin 0.1275**（all 512 7.23%/7.23%）。旧 4.85%/0.0783 是探针随机头错误；旧 14.56%/7.77 是另一 eval draw。结论：强特征 + B=1 queue 可学，且随配对预算单调改善；内容 Z direct 仍 1.94%/0.97%，是表示瓶颈；该 projection 的 margin 是 g 的约 6 倍，可作为内容蒸馏目标与样本级接口。

**4g. C241 起点梯度剂量（2026-12-13，只读诊断）。** 对 p0h_s400 临时启用 identity i2t，先用 40 个真实前向填充 FIFO，再测 8 个 B=1 样本：shared/core raw weighted gradient 均值为 40.19，JEPA/recon-text/cross-text 为 .236/.104/.145；teacher-key/JEPA 逐例比值中位 161.65（129.5–258.8）。它与 JEPA/recon-text/cross-text 的平均 cos 仅 −.006/−.002/−.004，不支持“强直接冲突抵消”；跨样本两两 cos 均值 .028，前 4 例平均后范数仍 22.05，说明方向样本特异且不一致。图像去中心能量 \(E=\|r\|^2/d\) 与梯度范数相关 −.934（n=8）。归一化映射的逐行 Jacobian 是 \((I-qq^\top)/\|r\|\)，与小残差放大相容；这只是局部链式法则解释，不是完整网络梯度上界、因果证明或收敛结论。**边界：**该测量在 p0h 起点、临时 40 行 FIFO、单 microbatch core 上成立，不是 C239 s100、g=4 平均、全参数/裁剪后梯度或 8-bit Adam 更新；全局 clip 的共同标量也不等于基础 Adam 方向被单独抑制。故不据此加权重或上 PCGrad，更新级剂量需另行验证。报告见 [C241](../experiments/2026-12-13_c241-teacher-key-gradient-dose/README.md)。

**5. 验收。** 100 步 B=1/g=4、c66 init、`teacher_global_token=1`。主指标：教师 key 空间下新头的 held-out 检索、内容 direct 检索（103 候选）、self R² 与 token 能量。门禁：内容 direct 至少达到基线的 3 倍（约 3%）且 self R² 不下降超过 0.05、能量不塌缩，才允许扩到 400/800 步；否则否定、不扫权重、不转默认。

### 从 dev.md 迁入

<a id="sec-2.2.47"></a>
#### 2.2.47 教师相似度硬负例：子集下界、同规模最硬性与假负例门控（DEV，默认关闭）

**动机。** C236–C239 的教师键控对比使用普通队列负例，头空间略有改善而内容 Z 的独立几何不动；C241 的 p0h 起点、8 例单 microbatch 诊断显示 teacher-key/JEPA raw core 梯度比中位 161.65（129.5–258.8），与基础组近正交、跨样本方向也不一致，但这不是 g=4/Adam/C239 s100 的更新证据，不能单独解释训练失败。C240 显示 pooled predictor 输出以共模为主。一个相容假设是**捷径**：随机负例可能只需区分样本的粗粒度/ nuisance 特征，不要求教师语义的细粒度方向；线性头甚至能吸收这种可分性。硬负例把负例换成教师空间中最相似的样本，检验是否能迫使 query 使用更细的共享语义。本节只给出该目标的有限代数边界，不证明它一定改善对齐；C241 不构成硬负例有效的证据。

**定义。** 固定 query、正键 $k_+$ 与负键集合 $S$，令
$$
a=e^{s q^\top k_+}>0,\qquad b_j=e^{s q^\top k_j}>0,\qquad
L_S=-\log\frac{a}{a+\sum_{j\in S}b_j}. \tag{HN-1}
$$
硬负例子集 $H\subseteq S$ 的损失为
$$
L_H=-\log\frac{a}{a+\sum_{j\in H}b_j}. \tag{HN-2}
$$

**命题 HN-1（子集下界，Lean `subset_negative_loss_le_full`）。** 若 $H\subseteq S$，则
$$
L_H\le L_S. \tag{HN-3}
$$
因此硬负例挖掘优化的是全 softmax 损失的**下界**，不是上界；它不能保证全损失下降。标准动机是“最硬负例主导全 softmax 的梯度”，但这是启发式，不是本节定理。

**命题 HN-2（同规模最硬性，Lean `harder_negative_loss_ge`）。** 对两个非负负分数 $b_{\rm easy}\le b_{\rm hard}$，
$$
L(\{b_{\rm easy}\})\le L(\{b_{\rm hard}\}). \tag{HN-4}
$$
因此固定子集大小时，按教师键相似度选 top-$k$ 的负例使子集损失最大（有限集合的逐项交换论证，正文只证两键情形）。这解释了“硬负例更难”的代数来源，不证明它更接近教师语义。

**Witness（Lean `hard_vs_easy_negative_witness`）。** 取 $a=1,b_{\rm hard}=10,b_{\rm easy}=0.01$，则
$$
-\log\tfrac1{11}>-\log\tfrac{100}{101}, \tag{HN-5}
$$
说明硬/易负例目标可以显著不同；它不证明训练收益。

**假负例门控与实现边界。** 若某负键与正键的教师余弦 $\ge\tau$，它可能是同图其他 caption 或语义等价样本，应从 $H$ 中排除。若可用硬负例少于 $k_{\min}$，回退到均匀队列负例或旁路该 query；这是数据依赖的启发式，不是假负例概率保证。当前实现的 `hard_neg_k>0` 只支持上述 InfoNCE 子集 softmax，并与 `loss_mode=siglip` fail-closed，避免静默把 SigLIP 配置换成另一目标；`hard_neg_k=0` 才保留原 InfoNCE/SigLIP 路径。若某 query 经门控后没有负键，该 query 返回 `valid=False`；`both` 可只保留另一有效方向，单方向则该方向为连接零，不能记成已执行硬负例。队列是有限历史 replay，不是当前分布的独立同分布样本；$B=1$ 有定义，且不引入跨样本 batch 统计。正键始终保留在分母中，常数 query 在选定集合上仍给出 $\log |H|+1$ 的均匀地板，不会因硬负例引入新的零损失退化解。

**不可声称。** 硬负例不保证语义对齐、收敛或优于随机负例；它可能放大标注噪声/假负例；它改变优化目标而非仅改变采样方差；它不替代内容 Z 的表示/信息瓶颈。C242 只在 identity i2t、100 步、400 配对预算上做单变量检验，门禁仍是独立 content direct/ridge ≥3/103；失败则停止该线，不扫 $k/\tau$。

**Lean 证据。** [`Encoder/TeacherKeyContrast.lean`](../lean-math/LeanMath/Encoder/TeacherKeyContrast.lean) 新增 `subset_negative_loss_le_full`、`harder_negative_loss_ge`、`hard_vs_easy_negative_witness`；`lake build LeanMath.Encoder.TeacherKeyContrast` 通过（18251 jobs），无 sorry / 无新增公理。

<a id="sec-2.2.48"></a>
#### 2.2.48 配对教师键余弦对齐：直接余弦迁移界、中心化键与 no-mask 文本 key 协议（DEV，默认关闭）

**动机与实测缺口。** C230 已显示 image/text 内容 Z 各自都能用独立线性映射预测强教师，但两侧预测放到同一教师空间后配对 top1 只有约 3–6/103。C243 的只读复算进一步把缺口拆开（p0h_s400，固定 eval 512 行，seed123 307/102/103）：

- 从内容 Z 到 no-mask 教师 bank key 的**单侧**共享线性读出，holdout self top1 约 21–24/103（独立映射约 22–36/103）；
- 同一读出下 image 预测 × text 预测的**双侧** holdout top1 只有 5/2（共享映射）或 3/5（独立映射）；
- 直接 `image final ↔ text final` 居中 top1 只有 4/3。

因此当前最大问题不是“Z 完全没有教师信息”，而是**两个模态被拉向的样本方向不一致**。§2.2.36 的 InfoNCE 在 100–200 步内始终停在 \(\ln K\) 地板（C236/C239/C242），说明该 softmax 目标在此预算下没有把配对方向学出来；继续加 key 强度/负例/剂量不能替代对**学习信号**的修正。

**定义（配对余弦目标）。** 记图像 query 对齐文本教师 key 的余弦为 \(c_i=q_i^\top k_t\)，文本 query 对齐图像教师 key 的余弦为 \(c_t=q_t^\top k_i\)，两者均为单位向量。定义

$$
a=1-c_i,\qquad b=1-c_t,\qquad
L_{\rm pair}=\tfrac12 a+\tfrac12 b+\lambda_{\rm dual}\,(1-q_i^\top q_t), \tag{PK-1}
$$

其中 \(\lambda_{\rm dual}\ge0\) 默认 0。`direction=both` 且两侧均有效时，代码正是 \(\tfrac12(a+b)\)，没有额外再乘 0.5；`direction=i2t/t2i` 保留对应项的 \(0.5a/0.5b\)。dual 项只在 `both` 追加 \(\lambda_{\rm dual}(1-q_i^\top q_t)\)，**不再乘 0.5**；若 both 只有一侧有效，当前总损失只含该侧半权重，不能解释为完整双向平均。\(L_{\rm pair}\) 不含队列负例 softmax：每个配对样本直接给两个 query 一个梯度；\(\lambda_{\rm dual}\) 项直接惩罚两侧 query 的不一致。默认 `teacher_key_contrast_loss=infonce` 不变；`pair` 只在实验显式开启时生效。

**命题 PK-1（非负与零集，Lean `pairLoss_nonneg` / `pairLoss_eq_zero_iff`）。** 对 \(c_i,c_t\le1\)，

$$
L_{\rm pair}\ \text{的非 dual 部分}\ge0,\qquad
\tfrac12 a+\tfrac12 b=0\iff c_i=c_t=1. \tag{PK-2}
$$

因此零损失要求两个方向同时精确对齐，不能用一个方向换取另一个方向。

**命题 PK-2（对齐误差到距离，Lean `dist_le_sqrt_of_align`）。** 对单位向量 \(q,k\)，若 \(1-q^\top k\le\varepsilon\)，则

$$
\|q-k\|^2=2(1-q^\top k)\le2\varepsilon,\qquad
\|q-k\|\le\sqrt{2\varepsilon}. \tag{PK-3}
$$

**命题 PK-3（投影/中心化查询空间的余弦迁移界，Lean `direct_cos_ge_key_cos_sub`）。** 若
\(1-q_i^\top k_t\le\varepsilon_i\)、\(1-q_t^\top k_i\le\varepsilon_t\)，则

$$
q_i^\top q_t\ \ge\ k_t^\top k_i-\bigl(\sqrt{2\varepsilon_i}+\sqrt{2\varepsilon_t}\bigr). \tag{PK-4}
$$

证明只用三角不等式与单位范数：把 \(q_i^\top q_t-k_t^\top k_i\) 写成
\((q_i-k_t)^\top q_t+k_t^\top(q_t-k_i)\)，再用 PK-3。

**输入空间边界（C243 复核补充）。** 代码中的 \(q_i,q_t,k_i,k_t\) 是内容/教师特征分别减去队列中心后再 \(L_2\) 归一化的向量；identity 只表示 \(P=I\)，不表示没有中心化或归一化。因此 PK-4 的 \(q_i^\top q_t\) 是**该中心化单位查询空间的双侧一致性**，不是原始 masked-mean \(Z\)、未中心化 direct retrieval、ridge 预测或 decoder 使用的余弦。若要把界迁移到 raw \(Z\)，必须另给反变换/扰动与评分协议；当前没有这样的定量结论。`pair_dual` 也只惩罚同一 \(q_i,q_t\) 空间中的 \(1-q_i^\top q_t\)。

**边界（重要）。** PK-4 是**条件性**下界：

1. 它不保证右侧为正。若教师键本身的配对余弦 \(k_t^\top k_i\) 很低，或两侧对齐误差 \(\varepsilon\) 不够小，直接内容一致性仍可以接近零。
2. 若 \(L_{\rm pair}\le\varepsilon\)，由于两项各带 \(1/2\)，只能推出每个方向 \(a,b\le2\varepsilon\)，于是 PK-4 的误差项为 \(4\sqrt{\varepsilon}\)（而不是 \(2\sqrt{\varepsilon}\)）。报告必须按方向分别记录 \(c_i,c_t\)，不能只报总损失。
3. 它不证明优化可达性、held-out 泛化、教师语义正确性或 decoder/grounding 收益；C243 只是 100 步 B=1/g=4 的单变量检验。
4. `pair` 无负例并不自动保证反塌缩；它依赖中心化键与基础 JEPA/重建/反塌缩项。若键集均值估计错误或键分布退化，常数 query 可能重新获得非零平均对齐，故队列中心化与键质量是前提。

**命题 PK-4（中心化键上的常数塌缩非最优，Lean `sum_inner_centered` / `constant_query_mean_alignment_zero`）。** 对有限键集 \(\{k_j\}\)，若 \(\sum_j k_j=0\)，则对任意常数 query \(q\)，

$$
\sum_j q^\top k_j=\Bigl(q^\top\sum_j k_j\Bigr)=0,\qquad
\frac1N\sum_j q^\top k_j=0. \tag{PK-5}
$$

于是常数 query 在每方向上的平均余弦损失为 1，而精确配对 \(q_i=k_t,q_t=k_i\) 的损失为 0；常数解不是配对目标的低损失解。该命题只说明**总体精确中心化**下的代数事实；有限 FIFO 的样本均值有陈旧性与抽样误差，不能把 PK-5 当作训练中必然成立。

**no-mask 文本教师 key（经验协议，不是定理）。** C228 已证明原生 SigLIP 文本塔在固定长度、`attention_mask=None` 时的跨模态检索远强于传入 valid mask 的 pooler：固定 512 行 i2t/t2i 为 86.9%/85.4%，holdout103 为 90.3%/94.2%；valid-mask 仅 3.7%/3.3%（holdout 14.6%/10.7%）。C243 的只读复算用 p0h 的冻结 bank 线性头 \(W\)（256×768）把这组 no-mask 特征投到 bank 空间，并用 train 行重估中心：

| 教师文本协议（同一 \(W\)，train 重估中心） | holdout i2t | holdout t2i |
|---|---:|---:|
| valid-mask | 20/103 | 17/103 |
| no-mask | **84/103** | **85/103** |

因此本实验新增的 `teacher_key_text_nomask` 只把**教师 key 的文本侧**改为固定长度无 mask 的末位 pooler，不覆盖 JEPA/NP 使用的 valid 教师特征，也不改学生文本塔协议。它改变的是目标质量，不是损失函数；上表是教师 bank 的只读测量，不证明学生内容 Z 能学会该 key，也不证明 no-mask 在所有数据/模型上更优。

**与 InfoNCE 的差别。** C236/C239/C242 的 InfoNCE 在 \(\tau=0.07\)、\(K=256\) 下损失始终约 \(\ln K=5.545\)（半权重后约 2.7），训练 100–200 步没有下降趋势；C241 又显示 raw core 梯度约为 JEPA 的 162 倍且跨样本方向不一致。故本实验不再扫 InfoNCE 的 \(k/\tau\)/剂量，而检验**每样本直接余弦**是否能在此预算内降低损失并改善独立读出。`pair` 的失败也不能被解释为“教师 key 完全无效”；必须同时报告教师 key self、双侧一致性、内容 direct 与 no-mask ridge。

**B=1 与队列语义。** \(L_{\rm pair}\) 逐样本定义，不需要当前 batch 的方差/协方差；FIFO 只用于 query/key 中心化与可选的 queue VICReg（若启用），其历史行是 replay、不是当前分布的独立同分布样本。\(B=1\) 有定义；任何跨样本统计量的估计边界仍按 §2.2.18/§2.2.26 处理。不得把 PK-3/PK-5 当作 B=1 训练稳定性或收敛证明。

**Lean 证据。** [`Encoder/PairedKeyAlignment.lean`](../lean-math/LeanMath/Encoder/PairedKeyAlignment.lean) 新增 `pairLoss_nonneg`、`pairLoss_eq_zero_iff`、`one_sub_inner_eq_half_dist_sq`、`dist_le_sqrt_of_align`、`direct_cos_ge_key_cos_sub`、`sum_inner_centered`、`constant_query_mean_alignment_zero`；`lake build LeanMath.Encoder.PairedKeyAlignment` 与全量 `lake build LeanMath` 通过（18560 jobs），无 sorry / 无新增公理。

**实验状态。** C243 预注册：p0h_s400 初始化，B=1/g=4，100 步，Flickr-only；教师 key 固定为 p0h `frozen_bank_head` W，`direction=both`、`kind=identity`、queue256/min32、center1、energy0；三臂：`pair` + valid 文本 key、`pair` + no-mask 文本 key、`pair+dual` + no-mask 文本 key。主门禁为固定 eval 103 holdout 的 content direct i2t 或独立 no-mask ridge i2t \(\ge3/103\)，且教师 key self/双侧一致性有同向改善；若 100 步内 pair 损失不下降或门禁失败，停止该线，不扫 \(\lambda_{\rm dual}\)、不加步数。

**C243 结果（2026-12-13，阴性）。** 三臂均 exit 0、无 NaN；pair 损失 step100 为 0.920（valid）/0.894（no-mask），50 步后缓慢下降但未达预注册 0.85；dual=1 的总损失含额外项，key 读出反而降至 2/103。固定 eval 103 holdout：内容 direct 1/2、居中 4/2、independent ridge 1/4；no-mask 臂的 no-mask teacher-key own cosine 仅 0.147，对应锥界 \(2c^2-1\approx-0.96\)，而 positive direct 需要 \(c>0.707\)。因此 key 读出从约 1/103 升到 7/103 与内容 direct 不动并不矛盾；停止同一损失的温度/权重/步数延长。完整报告见 [C243](../experiments/2026-12-13_c243-pair-teacher-key/README.md)。

<a id="sec-2.2.50"></a>
#### 2.2.50 跨模态 pooled 残差：共模去偏、常数非零损失与 FIFO 边界（DEV，默认关闭）

**动机。** C244/C245 表明冻结教师键读出可以在零训练时达到 image→text 56/103，但 100 步 encoder 训练后 holdout 读出退化到 20–38/103，raw content direct 仍 1/1–2/1；这说明“把内容 Z 拉向教师 key”不是当前最直接杠杆。C240 已显示 cross-pred pooled 输出原始余弦约 0.97–1.00，主要是跨样本共模；中心化后样本特异信号很弱。C245 之后的只读复算（p0h pred_w1 与 p0h content target）显示：

- `pred_i` vs text target 的 raw cosine≈0.36，但居中后 own−other 仅约 +0.027、top1 2/103；
- `pred_t` vs image target 居中 own−other 约 +0.013；
- target text vs image 居中 own−other 约 +0.008。

即 cross-pred 输出确实有**很弱但正**的样本特异信号，但现有 token 级损失被共模主导。C246 因此检验一个最小改动：对 pooled 预测和目标先减去 FIFO 历史均值，再最小化残差余弦。它直接作用于“预测器是否使用源样本”，不新增架构分支，只新增一个样本级 FIFO 记忆。

**定义（pooled 残差目标）。** 设 \(p_m\) 为模态 \(m\) 的 cross-pred pooled 预测，\(t_m\) 为对应 EMA target pooled Z（stop-gradient），\(\mu_m\) 为历史 target pooled Z 的 FIFO 均值（detached）。定义

$$
r^p_m=p_m-\mu_m,\qquad r^t_m=t_m-\mu_m, \tag{PR-1}
$$

$$
L_{\rm pr}=\tfrac12\bigl(1-\cos(r^p_i,r^t_i)\bigr)
+\tfrac12\bigl(1-\cos(r^p_t,r^t_t)\bigr). \tag{PR-2}
$$

只对 \(\|r^t_m\|>\epsilon\) 的行计损失；FIFO 行数不足 `min_rows` 时精确旁路。默认权重 0，旧行为不变。

**命题 PR-1（共模偏移不变，Lean `residual_offset_invariant` / `residual_inner_offset_invariant`）。** 对同一 \(c\),

$$
(p_m+c)-(t_m+c)=p_m-t_m. \tag{PR-3}
$$

因此在 pred/target 使用同一 \(c\)、且有效行集合固定时，FIFO 均值只改变共模，不改变残差；若均值估计正确，目标对全局偏移不敏感。实现还用 \(\|t_m\|>\epsilon\) 筛选行，若共同偏移使某些行跨越该阈值，参与平均的集合会改变；故 PR-1 不覆盖筛选集合、FIFO 更新或跨 batch 汇总的整体平移不变性。

**命题 PR-2（常数预测非零损失，Lean `constant_pred_mean_alignment_zero`）。** 若中心化 target 残差集满足 \(\sum_j r^t_j=0\)，常数预测 \(r^p\) 的平均余弦为 0，损失为 1；精确解 \(r^p=r^t\) 的损失为 0。故常数预测不是该目标的零损失解。该命题只对总体精确中心化成立；FIFO 均值有陈旧性和抽样误差。

**边界。**

1. FIFO 行是历史 replay，不是当前分布的独立同分布样本；均值陈旧时残差目标会偏向旧分布。`min_rows` 与容量需预注册，不扫。
2. \(t_m\) 来自 EMA target，stop-gradient；\(p_m\) 的梯度只经 predictor/reader/source encoder。目标不保证 source 被使用，也不保证 raw Z 对齐。
3. 残差余弦是 pooled 样本级目标，不提供 token/区域对应、语义等价、decoder grounding 或跨域泛化证明；C240 的“共模主导”只说明原始 pooled 余弦不能当对齐证据。
4. B=1 有定义；FIFO 只跨 step 累积，不引入当前 batch 跨样本统计。改变 FIFO 容量/权重会改变有效历史分布，必须单独实验。
5. 训练损失下降不等于样本特异几何改善；C246 必须同时报告 raw/居中 direct、teacher ridge、frozen-bank 和残差 own−other。

**Lean 证据。** [`Encoder/CrossPredResidual.lean`](../lean-math/LeanMath/Encoder/CrossPredResidual.lean) 新增 `residual_offset_invariant`、`residual_inner_offset_invariant`、`constant_pred_mean_alignment_zero`；`lake build LeanMath.Encoder.CrossPredResidual` 通过，无 sorry / 无新增公理。

**实验状态。** C246 预注册：p0h_s400 初始化，B=1/g=4，100 步，Flickr-only；`cross_pred_pool_residual_weight=0.5`、FIFO 256、min_rows 2、eps 1e-6；其余 p0h 基础损失不变。主门禁：raw content direct i2t 或 t2i \(\ge3/103\)，或居中 direct \(\ge6/103\)；同时报告残差 own−other 是否从约 +0.027/+0.013 上升。若残差 own−other 不升或 raw/居中 direct 均失败，停止该线，不扫权重/容量/步数。

**C246 结果（2026-12-13，阴性）。** 3 步 preflight 与正式 100 步均 exit 0、无 NaN；残差项 step3 激活（FIFO 12 行），正式 FIFO 满 256 行。残差损失 0.819/0.798/0.826/**0.903**（25/50/75/100），step50 后反弹；平均残差余弦约 0.18→0.10。固定 eval 103 holdout：raw content direct **1/1**、居中 **2/2**、image final ridge **1/5**、frozen-bank 19/18；p0h 基线为 2/1、3/3、1/5、21/17。门禁全部失败：残差信号未改善、raw/居中 direct 未过。解释：去掉共模后剩余样本特异信号太弱/噪声太大，当前 predictor/reader 在 400 配对预算内无法把它提高到可检索水平。停止 cross-pred 残差的权重/FIFO/步数扫描；当前最强样本级信号仍是零训练冻结读出（p0h image→text 56/103，text→image 0/103），但它是接口结果、不是 raw Z 对齐。完整报告见 [C246](../experiments/2026-12-13_c246-cross-pred-residual/README.md)。

<a id="sec-2.2.51"></a>
#### 2.2.51 教师键 margin 与学习读出精度：原生 g 蒸馏的精度必要条件（DEV，只读边界）

**动机与实测缺口。** C244–C247 反复显示：冻结/学习读出可以把训练队列损失压低，却无法把跨模态共享身份写回 raw content Z；C249 的只读上限进一步显示，RBF 非线性读出能把同模态教师 key 几乎完美恢复（self 98–103/103，\(R^2\) 0.30–0.43），但跨模态教师 key 只有 3–13/103（null 0–2，\(R^2\) 0.007–0.015）。这说明缺失的是**信息本身**，而不是线性/池化/子空间/非线性读出容量。本节补一个**只针对原生教师 g 蒸馏路线**的精度必要条件：原生教师 pooler 的跨模态 margin 很小，任何学习读出/蒸馏映射的逐样本误差必须低于该 margin 的一半，否则即使读出空间可分也保不住原生 g 的配对 margin。**它不是所有读出失败的普遍解释**；bank-key 读出空间的 margin 大得多，其失败由 §2.2.49 的核不变性与 C249 的信息缺失解释。

**定义（两种 margin，不能混用）。**

- **原生教师 margin** \(\delta_{\rm nat}\)：在未投影的 768 维教师 pooler 空间，own−other 余弦差。C245/C247 固定 103 holdout 上 \(\delta_{\rm nat}\approx0.020\)（`teacher_native_cross.own_minus_other`）。这是 C42/C43/§2.2.29(b) 的 g 蒸馏/适配器目标空间的 margin。
- **bank-key 读出 margin** \(\delta_{\rm bank}\)：在冻结线性读出 A 的输出空间（256 维 bank key），eval-mean 中心化后的 own−other 余弦差。p0h/C245/C247 实测约 **0.423 / 0.395 / 0.426**（own cos 0.428/0.400/0.432；`readout_anchor_*`）。这是**读出空间**的 margin，不是 raw Z margin。

**命题 TM-1（余弦扰动界，Lean `abs_inner_sub_le_norm_sub`）。** 对任意 \(x,v,u\),

$$
\bigl|\langle x,u\rangle-\langle v,u\rangle\bigr|
\le \|x-v\|\,\|u\|.
\tag{TM-2}
$$

它只是内积差与 Cauchy–Schwarz 的直接推论；对单位 key \(\|u\|=1\)，读出误差 \(\varepsilon=\|x-v\|\) 直接控制余弦误差。

**命题 TM-2（margin 扰动界，Lean `margin_perturbation_le`）。** 若 \(\|u_{\rm own}\|\le1\)、\(\|u_{\rm neg}\|\le1\)，则

$$
\bigl|\bigl(\langle x,u_{\rm own}\rangle-\langle x,u_{\rm neg}\rangle\bigr)
-\bigl(\langle v,u_{\rm own}\rangle-\langle v,u_{\rm neg}\rangle\bigr)\bigr|
\le 2\|x-v\|.
\tag{TM-3}
$$

即逐样本读出误差 \(\varepsilon\) 最多把 own−other margin 改变 \(2\varepsilon\)。

**推论（分空间的精度必要条件）。** 对目标空间 margin \(\delta\)，任何读出要保住正的原始 margin，至少需要

$$
\varepsilon < \delta/2.
\tag{TM-4}
$$

- **原生 g 蒸馏**：\(\delta_{\rm nat}\approx0.020\)，需要 \(\varepsilon<0.010\)。已有共享教师适配器的 best-case 教师 cos 约 0.86（§2.2.29(b)），对应 \(\|x-v\|=\sqrt{2-2\cdot0.86}\approx0.53\)，比 0.010 高一个数量级以上；线性/MLP/pooler 的误差也在同一量级。**故原生 g 蒸馏路线在精度上不成立**：它必须先把逐样本误差降到约 0.01，而 400–3200 配对预算下没有可达证据。
- **bank-key 读出**：\(\delta_{\rm bank}\approx0.40\)，需要 \(\varepsilon<0.20\)。冻结 A 在同一空间的 own margin 已达 0.42（image→text 56/103），精度不是这里的绑定约束；它仍只有 raw direct 2/1，原因是 §2.2.49 的核不变性（读出一致不推出 raw 一致）与 C249 的 raw cross 信息缺失。**不能把 TM-4 的 \(\delta_{\rm nat}\) 数字套到 bank-key 读出上，也不能用它宣称“所有读出/更好的头都不可能”。**
- **C249 是主证据，本节是原生 g 路线的补充精度论证**；两者不能互相替代。

**边界。**

1. TM-2 是**最坏情形上界**，不是不可能性证明；实际 margin 改变可能更小，\(\delta\) 是有限 eval/单 bank 的估计，随数据/教师/尺度变化。
2. 两个 margin 属于不同空间，不能相减、比较或互相外推；\(\delta_{\rm bank}\) 是 eval-mean 读出空间的 margin，不是 raw Z margin，也不是全分布保证。
3. 对比训练可以在其自身空间放大 margin；但若只是头/读出，raw Z 的 margin 不变（§2.2.49 FR-1），头空间可分不能推出 raw 对齐。C249 显示 raw Z 的 cross 信息缺失，故不能靠头空间 margin 绕过。
4. 该必要条件不证明“更大数据/不同架构永远不可能”；它只说明在当前原生教师 margin 与当前数据规模下，g 蒸馏/适配器必须达到远高于现有拟合精度的逐样本误差。
5. 不证明语义对齐、decoder grounding、跨域泛化或收敛；\(\delta_{\rm nat}\) 与 C245/C247 的 103 holdout 绑定，\(\delta_{\rm bank}\) 与 C244/C245/C247 的同一 A/中心/split 绑定，不能外推到全分布。

**Lean 证据。** [`Encoder/TeacherMarginPrecision.lean`](../lean-math/LeanMath/Encoder/TeacherMarginPrecision.lean) 新增 `abs_inner_sub_le_norm_sub`、`margin_perturbation_le`；`lake build LeanMath.Encoder.TeacherMarginPrecision` 通过（18251 jobs），无 sorry / 无新增公理。

**实验状态（C249，只读诊断）。** 两个独立上限：token 云子空间 overlap 在所有 rank/视图/split 上与样本置换 null 持平或更低（最大正差 +0.0010，test 未复现）；RBF 非线性 pooled 读出 self 98–103/103、cross 3–13/103（null 0–2），且 text frontend cross 13/103 在 core 后降到 head 6、final 4。结论：共享身份不是被线性/池化/子空间隐藏，而是基本不存在；不再新增读出/蒸馏/非线性 pooler/token 子空间损失。下一机制必须“创造”共享信息（教师 g 一等 Z、数据/文本信息源或结构化共享记忆槽），并先过数学+Lean。完整报告见 [C249](../experiments/2026-12-13_c249-representation-ceiling/README.md)。

<a id="sec-2.2.52"></a>
#### 2.2.52 共享槽读出：低秩共享码、常数槽损失与容量边界（DEV，默认关闭）

**动机。** C249 表明当前 pooled/token 表示几乎没有跨模态共享身份；C244–C247 的读出/蒸馏路线也无法把它写回 raw Z。按用户约束，不大幅改架构，但允许修改记忆空间模块的记录方式与对齐/反塌缩能力。共享槽读出是这一约束下的最小结构尝试：让图像/文本使用**同一组 K 个可训练 query** 对各自 token 做 masked attention，得到 \(K\) 个槽；槽级对齐损失只要求这 \(K\) 个共享码对齐，而不是整个 256 维 pooled Z 对齐。它降低的是对齐目标的秩/假设空间，不创造信息；能否在 400–3200 配对预算下学到共享码是实验问题。

**定义（共享槽读出）。** 令 \(Q\in\mathbb R^{K\times d}\) 为**两模态共享**的可训练 query（现有 `SampleCrossAttentionPool` 的 `num_queries=K`）。对模态 \(m\in\{i,t\}\) 的 token 序列 \(T_m\in\mathbb R^{N_m\times d}\) 与有效掩码 \(V_m\)，

$$
S_m=\operatorname{MaskedAttn}(Q,T_m,V_m)\in\mathbb R^{K\times d},
\tag{SL-1}
$$

即每个 query \(q_k\) 对 \(T_m\) 做 masked softmax 加权和（与 `SampleCrossAttentionPool` 的实现一致；可带 mean-conditioned query 偏置，但偏置也由共享模块产生）。槽级对齐目标为对称 InfoNCE：

$$
L_{\rm slot}=\tfrac12\Bigl[-\frac1K\sum_k \log
\frac{\exp(\langle \hat s^i_k,\hat s^t_k\rangle/\tau)}
{\sum_{j\in\{0,\dots,Q\}}\exp(\langle \hat s^i_k,\hat k^t_{k,j}\rangle/\tau)}
+ (i\leftrightarrow t)\Bigr],
\tag{SL-2}
$$

其中 \(\hat\cdot\) 表示按槽内 \(d\) 维中心化后 L2 归一化；正例是当前配对的另一模态槽 \(s^t_k\)，负例是 FIFO 队列中历史样本的同槽行 \(k^t_{k,j}\)。FIFO 行数不足 `min_queue` 时精确旁路；可选方差下限

$$
L_{\rm var}=\frac1K\sum_k \frac1d\sum_\ell
\bigl[1-\operatorname{std}_{j}(s_{k,j,\ell})\bigr]_+^2
\tag{SL-3}
$$

只对队列+当前行的槽统计计算，队列行 detach。默认权重 0；不改变旧 ckpt 行为。

**命题 SL-1（常数槽非零损失，Lean `constant_infonce_eq_log` / `constant_infonce_pos`）。** 若某槽的正例与所有负例 logit 相等（常数槽/完全不可分），softmax 每项为 \(1/(Q+1)\)，该槽 InfoNCE 为 \(\log(Q+1)\)，\(Q+1\ge2\) 时为正。因此常数槽不是零损失解；这与 §2.2.48 的常数查询非最优一致。

**命题 SL-2（方差下限在常数槽为正，Lean `variance_hinge_constant`）。** 常数槽的逐维标准差为 0，\(L_{\rm var}\) 的每个 \([1-0]_+^2=1\)，故方差下限把常数槽与“已对齐”区分开。该命题只覆盖统计量本身；FIFO 均值/标准差的抽样误差与陈旧性仍按 §2.2.50 的边界处理。

**结构约束与不可声称。**

1. **共享 query、无模态专用 query 基**：图像/文本使用同一 \(Q\) 和同一槽下标对齐，模型不能靠模态专用 query 投影吸收对齐；梯度经 attention 回传到两侧 token。但槽输出仍是各自 token 值的线性组合，两个 value 空间不同，因此这不是“共享子空间”的证明，只是对齐假设空间的缩小。
2. **K 是容量上限，不是信息创造**：\(K\) 个槽最多提供 \(Kd\) 维共享码；若 token 本身缺少共享信号（C249），损失不能把噪声变成信息。K 越大容量越大但越接近 pooled 读出；K 越小越强制低秩共享但可能欠拟合。K 与权重必须预注册，不扫。
3. **共模/塌缩**：中心化、InfoNCE 负例与方差下限只降低常数/共模解的吸引力，不保证排除；FIFO 负例是历史 replay，不是当前分布的独立同分布样本；B=1 时当前 batch 没有负例，负例全部来自队列。
4. **不证明 raw Z 对齐**：槽是 attention 读出；即使槽空间对齐，raw content Z 仍可能不对齐（§2.2.49 FR-1）。实验必须同时报告槽空间 holdout 检索与 raw/居中 direct；若槽空间对齐而 raw 不动，只能报接口结果并停止。
5. **不证明语义对齐、decoder/grounding 或跨域泛化**；attention 实现、softmax 的数值行为、优化可达性与收敛均未形式化。

**Lean 证据。** [`Encoder/SharedSlotAlignment.lean`](../lean-math/LeanMath/Encoder/SharedSlotAlignment.lean) 新增 `constant_infonce_eq_log`、`constant_infonce_pos`、`variance_hinge_constant`、`center_constant_zero`；`lake build LeanMath.Encoder.SharedSlotAlignment` 通过（18251 jobs），无 sorry / 无新增公理。只覆盖常数槽的损失代数，不覆盖 softmax attention、优化或对齐收益。

**实验状态（C250，2026-12-13，阴性）。** p0h_s400 初始化，B=1/g=4，100 步，Flickr-only；`sample_pool_kind=crossattn`、K=4、`sample_pool_slot_weight=1.0`、FIFO 256/min32、τ=0.07、center=1、var_weight=0.1；`sample_contrast_weight=0`、`teacher_key_contrast_weight=0` 避免与旧对比项混杂。exit 0、无 NaN/OOM；槽损失 1.935/2.603/2.858/**2.489**（25/50/75/100），未下降；槽空间 eval holdout 103 dual **0/2**（门禁 \(\ge20/103\)），四个槽读出任一相同，槽 PR image/text **2.13/1.43**（PR/d 0.008/0.006，门禁 \(\ge0.5\)）；raw direct **1/1**、居中 **4/1**、ridge 1/6、frozen-bank 19/18，均未过门禁。图像 token PR 17.52→12.82、top1 13.3%→20.8%，文本 17.76→16.97、top1 14.6%→15.1%，无反塌缩但图像更集中。解释：共享槽没有学出共同码，槽塌缩到共模；这与 C249 的信息缺失主解释一致——重排/压缩同一批 token 不能创造共享信息。按预注册停止共享槽线，不扫 K/权重/队列/步数。完整报告见 [C250](../experiments/2026-12-13_c250-shared-slot/README.md)。

**实现更正（不影响 C250 B=1 数值）。** 收尾审计发现 `sample_slot_contrast_loss` 的正例索引曾固定为当前 batch 第 0 行；B=1 时正确，B>1 会把第 n 个 query 错配到第 0 个 key。已改为按 query 行号取同排正例，并加入两行配对 CE 回归；负例统计同步排除全部当前正例。C250 是 B=1 microbatch，故已记录损失与结论不受该修复影响；后续任何 B>1 云端对照必须使用修正版。

<a id="sec-2.2.56"></a>
#### 2.2.56 去共模 region margin：加性不变性、K=2 顺序码捷径与残差无信号边界（DEV，未实现）

**动机。** C253 的同图 phrase–region margin 在 p0h 上 positive≈negative cosine，pair gap≈0；只读梯度/剂量诊断显示 margin 梯度只有基础损失的 0.20–0.33，权重 0.1 下有效剂量 2–3%，且 pair gap 约 0（45–54% 为负）。最直接的修复是“先去共模，再算 margin”：把区域/短语均值减去全局或每图均值，希望正例–负例差从共模中露出来。本节先推导这个机制的可识别性与必要条件，再决定是否值得实现；**C253b 不训练、不改默认**。

**定义。** 对图 \(b\) 的有效 group \(k\)，记原始区域均值 \(r_k\in\mathbb R^d\)、短语均值 \(s_k\in\mathbb R^d\)。全局中心 \(\mu_r,\mu_s\) 由训练清单统计（部署时可用训练清单均值/EMA，不得用 eval 拟合）；每图中心为 \(\bar r_b=\frac1K\sum_k r_k\)、\(\bar s_b=\frac1K\sum_k s_k\)。中心化表示与分数为

$$
\tilde r_k=r_k-\mu_r,\quad \tilde s_k=s_k-\mu_s,
\qquad
\sigma_{kl}=\left\langle \frac{\tilde s_k}{\|\tilde s_k\|},\frac{\tilde r_l}{\|\tilde r_l\|}\right\rangle,
\tag{C253b.1}
$$

每图中心同理（把 \(\mu\) 换成 \(\bar\cdot_b\)）。去共模 margin 为

$$
L_{\rm cm}=\frac1{|\mathcal P|}\sum_{(k,l)\in\mathcal P}
\bigl[\sigma_{kl}-\sigma_{kk}+m\bigr]_+,
\tag{C253b.2}
$$

\(\mathcal P\) 与 C253 相同：只保留区域 patch、短语 token、短语文本都不重叠的同图有序对；空集返回 0 并标 `valid=False`。

**分解。** 写 \(s_k=\mu_s+\alpha_k\)、\(r_k=\mu_r+\beta_k\)，其中 \(\alpha,\beta\) 是相对中心的残差（全局或每图，视中心而定；每图中心满足 \(\sum_k\alpha_k=\sum_k\beta_k=0\)）。原始内积为

$$
\langle s_k,r_l\rangle
=\langle\mu_s,\mu_r\rangle
+\langle\mu_s,\beta_l\rangle
+\langle\alpha_k,\mu_r\rangle
+\langle\alpha_k,\beta_l\rangle.
\tag{C253b.3}
$$

原始 margin 使用的是差 \(\langle s_k,r_k-r_l\rangle\)，其中 \(\langle\mu_s,\mu_r\rangle\) 已经抵消，但**短语共模与区域残差的交叉项** \(\langle\mu_s,\beta_k-\beta_l\rangle\) 仍在；去共模把这一项也去掉，只剩 \(\langle\alpha_k,\beta_k-\beta_l\rangle\)。因此去共模不是“把身份信号从噪声里提出来”，而是**换掉主导项**：如果残差本身不与配对对齐，去掉共模后 gap 会更负，而不是更正。

**命题 CM-1（加性区域共模在分数差中抵消，Lean `scoreDiff_additive_invariant`）。** 对任意区域共模 \(c\)，

$$
\langle s_k,(r_k+c)-(r_l+c)\rangle=\langle s_k,r_k-r_l\rangle.
\tag{C253b.4}
$$

因此“显式减区域均值”对**加性**共模不是必要条件；真正需要处理的是短语共模与区域残差的交叉项，以及非加性的每图共模。该命题只说明代数抵消，不说明残差可学。

**命题 CM-2（K=2 每图中心化的顺序码捷径，Lean `twoGroup_centered_scores` / `twoGroupMargin_eq` / `orderCode_zero_margin`）。** 若 \(K=2\) 且使用每图中心，则 \(\tilde s_2=-\tilde s_1\)、\(\tilde r_2=-\tilde r_1\)，分数矩阵必为

$$
S=\begin{pmatrix}a&-a\\-a&a\end{pmatrix},\qquad
L_{\rm cm}=2\,[m-2a]_+,
\tag{C253b.5}
$$

零损失当且仅当 \(2a\ge m\)。纯组序码 \(s_1=r_1=u\)、\(s_2=r_2=-u\) 给出 \(a=1\)，对任意 \(m\le2\) 零损失，**与图像/短语内容无关**。因此在 K=2（C192 test34 正是二选一）上，每图中心化 + margin 只要求两个 group 的“符号/顺序”一致，不能证明语义绑定；任何实现都必须加入跨图负例或 K≥3 的可识别性约束，否则会学到顺序捷径。

**命题 CM-3（残差无正间隔时 hinge 至少为 m，Lean `noPositiveGap_hinge_ge_m`）。** 若在 held-out 上 \(\sigma_{kk}\le\sigma_{kl}\)（正例不高于某个负例），则该对 hinge \(\ge m\)；若所有对都如此，零集为空。中心化本身会改变表示和 gap（本节的数值分解里反而更负），因此不能假设“去了共模就会变正”；**训练前必须先验证去共模后的 gap 为正**，否则优化只能尝试“创造”一个当前不存在的排序，而不是把已有信号提纯。

**数值分解（C253b，只读；p0h_s400，官方 val，64 条记录/35 张有 ≥2 groups 的图）。** 同一批 clean token Z、同一有效对过滤，直接比较 raw、全局中心、每图中心、仅区域中心、仅短语中心：

| 读出 | top1 | margin | pos cos | neg cos |
|---|---:|---:|---:|---:|
| raw | 0.4777 | −0.0070 | 0.3274 | 0.3344 |
| 全局中心 | 0.4148 | −0.0274 | 0.0030 | 0.0304 |
| 每图中心 | 0.4231 | −0.0591 | −0.0131 | 0.0460 |
| 仅区域中心 | 0.4782 | −0.0272 | 0.0003 | 0.0276 |
| 仅短语中心 | 0.4238 | −0.0169 | 0.0371 | 0.0540 |

能量分解：区域均值 \(\mathbb E\|r\|^2=1.0\)，去全局中心后 **0.159**，去每图中心后 **0.050**；短语均值为 **1.0 → 0.168 → 0.066**。图像每图均值与全局均值余弦 **0.939**，短语 **0.945**，跨图区域均值余弦 **0.881**。因此共模主要是**全局均值方向**（约 84% 区域能量、83% 短语能量），但去得越多，margin 越负：raw −0.007 → 全局 −0.027 → 每图 −0.059。残差不是身份对齐的，去共模只是把“共模主导的近零 gap”换成“残差的反向 gap”。

**结论（no-go）。** 固定去共模（全局或每图）的 region margin 在当前 p0h 表示上**没有正间隔**，且 K=2 每图中心化有顺序码捷径；因此 C253b **不实现、不训练、不扫中心方式/权重**。这不是“去得不够”：全局中心已去掉约 84% 能量仍更负，每图中心去掉约 95% 更负；也不是“加性共模没去干净”：CM-1 证明分数差已抵消加性区域共模。真正缺的是残差里的共享身份，这与 C249 的信息缺失、C253 的诊断一致。

**可行的条件与候选（未实现，需新预注册）。**

1. **诊断门（必要）**：任何去共模/投影变体在训练前，必须在 held-out 上同时满足：中心化后 mean gap > 0（建议 ≥+0.02）、top1 高于 chance 至少 5 pp、且 K≥3 或含跨图负例。当前 p0h 的数值三项都不满足，故停止。
2. **跨图校准 margin（候选，未实现）**：用训练清单/FIFO 的区域 null 行，定义
   \[
   L_{\rm null}=\bigl[\bar\sigma_{\rm null}(s_k)-\sigma_{kk}+m\bigr]_+,
   \tag{C253b.6}
   \]
   其中 \(\bar\sigma_{\rm null}\) 是同一短语对**其他图像**区域均值的平均分数。它对任何 query-independent 加性共模不敏感，且跨图 null 使用随机 group 符号，可削弱 K=2 顺序码；但当前 donor advantage 约 0（val −0.006、C192 +0.0015），同样过不了诊断门。只有先出现正 donor gap，才值得实现；FIFO 的陈旧性/采样偏差按 §2.2.50 边界处理。
3. **学习型去共模投影（不支持）**：线性投影/whitening/CCA 只能重加权已有方向，不能创造 C249 所缺的共享信息；历史 C203/C215 的全局中心/PC 去除也没有可复现收益。除非有新的信息源或非线性证据，否则不进入实现。

**边界。**

1. 数值只覆盖 p0h、官方 val 的 64 条记录/35 图、单次采样与 clean token Z；全局中心是 eval 内参考，部署中心必须来自训练清单/EMA，不能用 eval 拟合。每图中心可部署，但有 K=2 顺序码问题。
2. 去共模后的余弦/检索是**接口/几何**指标，不证明语义 grounding、decoder 使用、跨域泛化或训练收益；C253b 没有训练、没有 ckpt。
3. 不证明所有去共模构造都无效：CM-1/CM-2/CM-3 只覆盖固定中心、K=2 顺序码和正间隔必要条件；跨图校准/学习投影需要各自的新推导与 Lean，不得借用本节结论跳过门禁。
4. 不回收 C253 的原始 100 步结果；C253 仍按“微弱/阴性、不转默认、不扫参”记录。

**Lean 证据。** [`Encoder/CommonModeRegionMargin.lean`](../lean-math/LeanMath/Encoder/CommonModeRegionMargin.lean) 新增 `scoreDiff_additive_invariant`、`twoGroup_centered_scores`、`twoGroupMargin_eq`、`twoGroupMargin_eq_zero_iff`、`orderCode_zero_margin`、`noPositiveGap_hinge_ge_m`；`lake build LeanMath.Encoder.CommonModeRegionMargin` 通过（18251 jobs），无 sorry / 无新增公理。它只覆盖加性抵消、K=2 二组 margin 代数与正间隔必要条件；不覆盖真实编码器、全局/每图中心的数值分解、优化、DDP、反塌缩或训练收益。完整分解 JSON 见 [C253b 诊断](../experiments/2026-12-13_c253-region-phrase-margin/README.md)。

<a id="sec-2.2.71"></a>
#### 2.2.71 合成单因子 donor margin：C295 after-source 缓存失效，C298 live-source 复核（DEV）

**问题与边界。** C289/C291 的真实 donor 未经过语义审核，C295 在已知颜色/形状/位置语法中构造只改一个属性的 donor，检验既有 softplus own−other CE 排序是否能在最小语义差异条件下塑造上游。它不是新损失：`CounterfactualSourceRanking` 的 Lean 只覆盖有限标量非负性与导数；本实验没有新增真实 autograd、Adam、收敛或语义泛化定理。训练用 72 张第一背景图，评价用同 72 因子组合的第二背景图；decoder 全冻结，B=1/g=4、100 步、单 seed。

**C295 勘误。** 原 after source 评估复用训练前图像 Z，而 own image encoder 在训练中更新，故原报 color .778→.500、shape .569→.611、DID −.259/−.069 **全部撤回，不得作为 margin 恶化证据**。训练 CE 上升与 raw retrieval 重新编码后的下降仍保留，但不足以判定 source 选择。

**C298 live-source 复核。** 每个 before/after 时点重新编码当前图像，并保存 after tiny ckpt。full（other 分支保留共享梯度）color/shape DID 为 −.008 [−.051,+.037]、+.016 [−.012,+.044]，均跨 0；`other_detach=True` 为 **+.461 [+.399,+.524]、+.044 [+.020,+.068]**，own-better color .792→1.000、shape .569→.819。初始 8 行 own/other 梯度 cos 约 .89/.92，不支持直接对冲解释。 detached 时 other CE 为常数，梯度只剩 \(\sigma(x)\nabla L_{\rm own}\)，所以这是 **margin 加权 own-CE**，不是完整的 \(\nabla L_{\rm own}-\nabla L_{\rm other}\) 对比分离。Lean 新增 `detached_other_own_deriv`/`detached_other_fixed_hasDerivAt` 只覆盖该标量边界。

**停止结论。** detached 的 i2t color/shape MAP .089→.122、any-two .225→.245，但 t2i .155→.100、.227→.192，exact 仍 1–2/128；因此没有双向共同 Z 对齐，不移植 Flickr、不扫 margin/lr/步数、不扩大 B。只覆盖单 tiny init/seed、100 步、同因子组合不同背景；不排除其他权重、部分解冻、严格 resume、多 seed 或真实语义 hard negatives。详见 [C295 勘误](../experiments/2026-12-13_c295-synthetic-minimal-donor-margin/README.md) 与 [C298 报告](../experiments/2026-12-13_c298-donor-margin-gradient-conflict/README.md)。

---


## 2026-12-22 归档整理迁入

> 本批从 [dev.md](dev.md) 迁入已明确关闭/否定/停止的章节（C813/C817 等后续线、早期词锚/谱带/旁路/CE 候选等）；保留原文与 `sec-` 锚点，dev.md 留指针。

<a id="sec-2.2.262"></a>
#### 2.2.262 可预测性分级的 fiber 联合/分布几何目标：新数学线推导大纲（DEV；C813 探针全负，候选推导/实现停止）

> **状态更新（2026-12-21，C813 权威完整运行）**：预注册冻结特征探针已完成，裁决 `pg_fiber_all_candidates_negative`，PG-JS/PG-FCL/PG-DO 均不晋级；按本节 Q5 停止在同一冻结数据上继续修补目标函数，候选专属推导、Lean 与训练损失实现均不启动。详见本节末“C813 探针结论”与 [C813 README](../experiments/2026-12-21_c813-pg-fiber-joint-probe/README.md)。§2.2.263/§2.2.264 已完成的有限代数/Lean 仍只是候选无关或局部代数凭据，不构成经验有效性或训练授权。

> **状态（2026-12-21）**：本节是按 2026-12-21 路线建立的**推导大纲**，不是已完成推导，也不授权实现训练损失。触发线索之一是外部社区复现 Roll-JEPA（时间分解短转移 + 终点约束 + 消费者监督、部署移除 predictor），但本项目当前是 B=1 图文共享 Z、无动作/时间条件，故只借鉴“联合/终点约束与消费者监督”的方法论，不移植其动作 rollout 配方；其 96.7% LIBERO 自报结果不是本线证据。正式推导（P1–P8）、Lean 核心命题、全折冻结特征探针与新预注册全部通过前，不新增生产损失、不改默认、不新增 `tests/` 测试。当前 C812 预注册（WC-RTA 长程 + cap on/off 配对）不受本节修改，也不与本节候选混臂。**进度（2026-12-21 晚）**：候选无关的 P1/P2/P3 加权脊柱有限代数已完成并通过 Lean，见 [§2.2.263](archive.md#sec-2.2.263)（`PredictabilityGradedJoint.lean`，`lake build` 通过）；候选 B/C 与 P4–P8 仍按本大纲待完成，本节其余“计划/待证”表述不因此升级为已证。

**0. 问题定位。** 证据链已把缺口收敛到同一处：(i) full-g RTA 的 MSE 80–84% 落在 teacher private residual（C784）；(ii) 线性 shared-only WC-RTA 漏掉 CCA64 正交补 `rest>64` 中的非线性跨模态可预测成分（C798/C800）；(iii) 点对点目标 \(T(x_{\text{other}})\) 对同图多 caption（同一 fiber）恒有零 pair margin（§2.2.260，Lean `PredictabilityTarget` 已证）；(iv) 未分级的联合 pair cosine 虽有 P0 信号（C802：P0 相关 `.71/.64`），但与 P2/P3 混合、teacher P2 margin 为负，不能直接当目标；(v) 旧 pooled 对称对比 PC1/PC2（§2.2.14.19，G=4，2026-12-06 阴性：own/other cos 同升 `.953/.951`、held-out top1 1/32、2048 置换中 1531 个得分高于恒等配对、PC-only `dead≈97.3%`）、配对 HSIC（同节，正确配对排名 5/24、6/24 低于平均置换）与矩 Bank 替代负样本（§2.2.45，纯矩截断、完全塌缩是正损失零梯度驻点）均已失败。因此新目标必须同时满足：**依赖联合/分布信息（非纯点对点）**、**按跨模态可预测性连续分级（不硬切 P0–P3）**、**只约束可预测成分而对不可预测残差中立**、**保持同模态可预测私有成分的可消费性**、**B=1/g=1 可估计或精确旁路**，且不得复活已否定的旧配方。

**1. 统一对象与记号（正式推导前冻结）。**

- **fiber（同纤维样本单元）**：固定图像 \(i\) 与其 caption 集合 \(\mathcal C_i=\{y_{i1},\dots,y_{iK_i}\}\)。训练在线数据管线已存在同图双 caption 通道（`data_prepare/hf_datasets.py::_select_good_view_pair` 返回 source caption A 与同图另一 caption B，good-view extra 携带完整图像 target）；本线默认先使用 A/B 两成员 fiber（\(K=2\)），离线探针可使用 Flickr30k/COCO 同图全部 caption（至多 5）。**Q3（见 §10）要求实现前只读核对该通道能否在不改变现有 CE 口径的前提下复用。**
- **特征空间**：离线阶段使用 C749/C753 冻结教师特征包（\(g_i,g_t\in\mathbb R^{256}\)，pooled，val512/eval1024 行包，C783 固定 val160 子集）；端到端阶段的学生对象先限定为 pooled/语义通道（`image_final_mean`/`text_final_mean` 或既定 g-token 通道），**不构造 token 级跨模态一一对应**（§2.2.14.19 已说明任意 flatten token 无天然配对）。
- **条件分解**：\(\mu_{t|i}(g_i)=\mathbb E[g_t\mid g_i]\) 用交叉拟合 RBF KRR 估计（C803–C809 协议：校准/训练/eval 窗口严格隔离、多 split seed），残差 \(r_t=g_t-\mu_{t|i}\)。线性 CCA 子空间 \(\mathcal L_{64}\) 与正交补 \(\mathcal R_{>64}\) 仅作**诊断分层**，不是目标中的硬掩码。
- **连续可预测性权重 \(q\)**：候选定义为交叉拟合的条件可预测度（如逐核/逐方向 held-out \(R^2\)、核典型相关谱或 \(\rho_j^2/\sum\rho^2\) 的非线性推广），取值截断到 \([0,1]\) 并显式归一化。\(q\) 的具体估计量、带宽、折数、归一化与平滑必须在探针预注册中**看数前冻结**；\(q\) 是统计权重，**不是语义真值**，其“大值≈P0/P1、小值≈P2/P3”是待检验假设 H-PG1，不存在自动定理。
- **学生侧几何**：\(z_i,z_t\)（离线探针中为待评估的各 ckpt native 特征；端到端阶段为模型 pooled 输出，教师帧/基按 [current-contract.md §3](current-contract.md) 作为离线标定资产或固定 non-trainable 缓冲，不周期重拟合、不写入训练损失的旋转自由度，遵循该节 2026-12-16 定帧裁决）。

**2. 三条候选目标族（平行推导、统一探针、至多一条进入实现）。** 不预承诺唯一答案；正式推导须对每条给出定义、零点/驻点、梯度、小 batch 语义与失败模式，再由第 6 节探针按预注册阈值选择，允许全部被否定。

- **候选 A：可预测性加权 fiber 联合分数回归（PG-Joint Score, PG-JS）。** 定义联合特征 \(\psi(g_i,g_t)\)（双线性 \(\operatorname{vec}(g_i g_t^\top)\)、固定 RFF 外积 \(\phi_i(g_i)\otimes\phi_t(g_t)\) 或离线拟合的低秩联合基），教师与学生使用同一固定形式：
  \[
  J_T(i,t)=\langle q,\psi_T(g_i,g_t)\rangle,\qquad
  J_Z(i,t)=\langle q_Z,\psi_Z(z_i,z_t)\rangle,\qquad
  \ell_{\mathrm{PGJS}}=\sum_{(i,t)\in\mathcal F_i}w_{it}\,\rho(J_Z(i,t)-J_T(i,t)),
  \]
  \(\rho\) 为平方或 Huber。fiber 内差 \(\Delta J(i;a,b)=J(i,a)-J(i,b)\) 显式依赖实际 caption 成员，因而不像点态 \(T(i)\) 那样恒零（对应 §2.2.260 的联合目标可能性）。主要风险：每对仅一个（或少数）标量，信号弱；教师联合基是 ckpt/校准集特异物；学生可能只校准分数而不形成可被 decoder 消费的 Z（C802 已观察到联合分数有 P0 信号但层级不可分）；\(\rho\) 在匹配点梯度为零，自身不提供反塌缩一阶压力。

- **候选 B：fiber 内教师条件分布蒸馏（PG-Fiber Conditional Likelihood, PG-FCL）。** 在同一 fiber 的 caption 成员上构造分布（不是跨图像 batch）：
  \[
  p_T(t\mid i)=\operatorname{softmax}_{t\in\mathcal C_i}\!\big(J_T(i,t)/\tau_T\big),\quad
  p_Z(t\mid i)=\operatorname{softmax}_{t\in\mathcal C_i}\!\big(J_Z(i,t)/\tau_Z\big),
  \]
  \[
  \ell_{\mathrm{PGFCL}}=\frac1{|\mathcal C_i|}\sum_{t\in\mathcal C_i}
  \mathrm{KL}\big(p_T(\cdot\mid i)\,\|\,p_Z(\cdot\mid i)\big)
  \quad(\text{或等价交叉熵 }-\sum_t p_T\log p_Z).
  \]
  与旧 PC1/PC2 的本质区别必须在推导中逐条证明/界定：(1) 候选集是**同一图像的多条 caption**（控制图像身份，消除旧 PC 中“其他图像当负例”的图身份/共同模捷径与假负例问题）；同图 caption 不是“错误负例”，而是同一视觉条件的多个合法语言实现，目标是匹配教师的偏好分布而非把它们推开；(2) 目标是 \(q\) 分级的教师软分布，不是 one-hot 正确配对；(3) \(K=2\) 时分布为 \((p,1-p)\)，**单个 B=1 microbatch 即非平凡**（旧 PC 在 G=1 时无负例必须旁路），但两点估计噪声大，g=4 累积 4 个 fiber 的口径须单独定义；(4) 先在冻结特征全折探针验证，不直接端到端。主要风险：同图 caption 差异可能主要由措辞/P2/P3 主导（正是 \(q\) 要压制的对象，若 H-PG1 被否则候选 B 同时被否）；softmax 对共同模平移不变（共同方向不可辨识，必须显式声明并依赖现有谱/迹守卫，不能宣称本目标反塌缩）；\(\tau\) 与教师分布偏差；\(K=2\) 的饱和/恒 \(1/2\) 退化。

- **候选 C：可预测性加权非线性互依赖算子匹配（PG-Dependence Operator, PG-DO）。** 用固定 RFF/核特征定义中心化跨模态互算子的窗口估计
  \[
  \widehat C^{Z}_{it}=\frac1G\sum_{g=1}^G
  \big(\phi_i(z_i^g)-\bar\phi_i\big)\big(\phi_t(z_t^g)-\bar\phi_t\big)^\top,
  \]
  教师目标为经 \(q\) 谱滤波的算子 \(C^{T,*}_{it}=\mathcal Q_q(C^T_{it})\)，损失
  \[
  \ell_{\mathrm{PGDO}}=\|\widehat C^Z_{it}-C^{T,*}_{it}\|_F^2
  \quad(\text{或核对齐/算子形式}).
  \]
  与旧 HSIC（§2.2.14.19）的区别：旧目标是**最大化标量依赖**（可被共同均值/位置模板/退化表示作弊，且不要求正确配对胜出）；新目标是**匹配一个特定的、经可预测性滤波的教师算子**，保留非线性（RFF 覆盖 `rest>64`）但只对可预测谱施压。主要风险：B=1 不可估计，需要跨 microbatch/step 窗口矩或持久状态——若用持久状态必须按 §2.2.14.19 第 8 条重新定义完整度标志、resume、DDP 配对不重排与陈旧语义（§2.2.45 已证明纯矩截断的局限，不能再用“矩能替代负样本”论证）；RFF 带宽/维数敏感；算子匹配可能过约束私有残差；窗口估计与 optimizer step、梯度累积的口径必须与现有 window 统计一致。

**3. 正式推导必须回答的命题链（P1–P8；当前全部为待证计划，不得在文档其他位置引用为已证）。**

- **P1 可辨识性与 fiber margin。** 扩展 Lean `PredictabilityTarget`：证明点态 \(T(i)\) 的 fiber margin 恒零（已有）；给出联合分数 \(J(i,t)\) 与 fiber 条件分布在什么非退化条件下 \(\Delta J\neq0\) / KL 非零；明确“非零 margin 只说明依赖实际成员，不说明跨模态可预测”（承接 §2.2.260 边界）。
- **P2 分级机制的数学性质（不是语义有效性）。** 证明 \(q\) 加权的线性性、\(q_k=0\) 分量的梯度/约束精确为零、\(q\) 归一化与损失尺度关系；H-PG1（\(q\) 与 P0–P3 层级的对应）只能由独立集分层审计经验检验，数学不证明 \(q\) 等于语义重要性。
- **P3 对不可预测残差的中立性。** 在理想正交分解 \(\psi=(\psi_{\mathrm{pred}},\psi_{\mathrm{res}})\) 与 \(q_{\mathrm{res}}=0\) 下证明目标对残差子空间梯度为零（或在软权重/估计误差下给出梯度范数上界与泄漏项）；说明 KRR 估计误差、线性 CCA 正交补与非线性可预测成分不精确对齐时的边界。
- **P4 与同模态私有通道的加性可分离。** 证明新项对现有 recon/CE/edited-token 梯度是加性独立项，不修改其目标集合与归一化；“私有成分被保持”最终由 C809  edited-token CE/top1 联合门经验裁决，数学只给出不直接施压的条件，不证明语义保持。
- **P5 退化、驻点与反塌缩分工。** 分别刻画 A（分数匹配点零梯度）、B（softmax 平移不变/均匀分布/饱和）、C（中心化算子在常数表示下为零）的退化几何与一阶梯度；明确哪些退化点必须由既有 \(\Psi/\Psi_{\mathrm{gate}}\)/迹守卫/escape 项排除，推导组合目标的驻点条件；不得把新目标描述为独立反塌缩机制。consumer-only 监督是否足以替代显式几何守卫是另一条 Ψ_gate B=1 端到端探针的问题，不在本节预设结论。
- **P6 小 batch 与窗口口径。** 给出 \(K=1/2\)、\(G=1\)、空 fiber、全 pad、零范数、\(q\) 全零等边界的精确旁路；B=1/g=1 与 g=4 的损失归一化（每 fiber 等权 vs token 加权）、跨 microbatch detach 语义、DDP rank-local 均值与全局 fiber 数加权、resume 空窗行为；候选 C 额外给出窗口/持久矩的合并（Chan 式）、陈旧性与 checkpoint 版本方案。
- **P7 坐标/标架与尺度。** 证明或界定目标对整体正交变换、共同模方向与温度/尺度参数的不变性或协变性；教师基/帧是 ckpt 与校准集特异物（[current-contract.md §3](current-contract.md) 2026-12-16 裁决），只能离线标定或作为固定缓冲，不得在训练损失内做可学习旋转/周期重拟合；给出与 `LossWeightScaling.lean` 一致的权重缩放代数。
- **P8 连续性与架构合规。** 目标只作用于连续 pooled/语义 \(Z\) 及其固定特征映射，不引入码本/量化（softmax 仅出现在候选读出/蒸馏端，同 token argmax 例外条款）；不新增 decoder/reader 的编码器内容旁路；不强制在线教师前向（优先离线教师目标/基；若必须在线，给 stop-grad、显存与算力边界）；不破坏“推理不写 memory_bank、不依赖 batch/历史统计”。

**4. 与 Roll-JEPA“短条件转移 + 终点约束”的映射和边界。** 可迁移的是方法论：把长程/难目标拆成短的、条件化的约束，只在可验证的终点/分布上施压；训练期辅助结构可在部署期移除。但本项目当前没有动作/时间条件变量：fiber 双 caption 是**静态同一视觉条件下的多语言成员**，不是时间 rollout，因此候选 A–C 是“静态联合/分布几何”，不是潜空间动力学。真正的动作条件短转移（\(\hat z_{t+(i+1)k}=g_\theta(\hat z_{t+ik},a_{\text{chunk}})\)、终点编码约束、BPTT）属于 [z-trajectory-robotics.md](../docs/z-trajectory-robotics.md) §5.3 与 [dynamics.py](../model/optin/dynamics.py) 契约下的**另一条未来数学线**，需独立的多步误差累积界、闭环稳定性、中间节点可观测性与 B=1 BPTT 显存评估，不在本节展开，也不得用 Roll-JEPA 的 LIBERO 结果替代这些证明。其“两端同一 action head”在本线的弱对应是：fiber 的图像端与各文本端挂同一个只读 consumer（候选分布头/既有 edited-token 读出），但这只是结构类比，不构成有效性证据。

**5. Lean 计划（先检索复用，不重复造）。** 复用并按需扩展：`InfoTheory/PredictabilityTarget.lean`（点态零 margin、联合目标非零 margin）、`PairedContrastive.lean`（softmax 非负、全相等 \(\log G\)、G=2 相等点导数）、`PairedHSIC.lean`（G=2 闭式、非负、零集）、`CenteredPrediction.lean`（中心化求和/常数消除）、`LossWeightScaling.lean`（权重缩放）。新增候选文件（名字暂定，以 `lean-math/` 实际模块布局为准）：`PredictabilityGradedJoint.lean`（P2/P3：q 加权恒等式、q=0 零梯度、fiber margin 分解）、`FiberConditionalLikelihood.lean`（P1/P5/P6：KL 非负与零点、softmax 平移不变、K=2 闭式梯度与退化点、q 加权分解、边界旁路）、仅当候选 C 进入正式推导时再写 `WindowedDependenceOperator.lean`（中心化算子窗口合并、N=1 零、q 滤波线性）。每个文件只证有限代数与给定前提，不形式化 RBF 特征完备性、交叉拟合 R² 的无偏/泛化、Adam/裁剪后更新、语义正确性或 GPU kernel。**只有选定候选的核心命题 `lake build` 通过后，才允许进入训练损失实现；冻结特征离线探针是只读分析，不以 Lean 完成为前提。**

**6. 本地冻结特征探针计划（全折、多 seed、不占远程 GPU）。** 复用 C783/C801/C805 脚本与 C749/C753 特征包（C783 val160 行包、val512/eval1024、C802 P0–P3 分层标签），对 A/B/C 与基线（raw full-g RTA、soft32 WC-RTA、C802 未分级 joint cosine）统一测量，以下阈值/窗口/候选数必须在探针启动前写入预注册或探针方案文件：

1. **fiber margin 与分层归属**：同图 A/B（离线扩到全部 caption）的 \(\Delta J\)/KL 幅度，及其在 P0/P1 vs P2/P3 层的贡献；图像簇 cluster bootstrap CI；若信号主要落在 P2/P3 且 \(q\) 不能压制，候选淘汰。
2. **rest>64 覆盖**：目标值/灵敏度在 \(\mathcal L_{64}\) 与 \(\mathcal R_{>64}\) 的分配比例，以及对 C798/C800 非线性可预测成分（\(\mu\) 的 R² 增量方向）的对齐度；覆盖为零或仅在 ≤64 内有效则该候选相对 WC-RTA 无新增价值。
3. **残差中立性**：目标对 \(r_t=g_t-\mu\) 方向的灵敏度（理想为 0；软权重下报告上界/泄漏）。
4. **小样本可估计性**：单 fiber（K=2）统计退化率、4-fiber 窗口方差、候选 C 的跨 step 估计漂移与所需最小窗口。
5. **共同模稳健性**：注入/移除共模方向前后目标值与梯度方向变化（沿用 [current-contract.md §3](current-contract.md) 与 §2.2.119 的共模审计口径），确认目标不能仅靠共模常数作弊。
6. **跨 ckpt/跨 split 稳定性**：C749 s600/s900、C769 s1800 等可用检查点与 ≥5 个 split seed；教师基/\(q\) 的跨 ckpt 迁移性单独报告，避免把 ckpt 特异构造成普遍能力。

探针只做裁决与选型，不修改训练代码；全部候选若在第 1/2/4/5 项出现预注册负结果即按“否定即停止”淘汰，不调参救场、不扫温度/权重。

**探针方案落地（2026-12-21，C813 已冻结）。** 上述六项已展开为运行前预注册 [C813 preregistration](../experiments/2026-12-21_c813-pg-fiber-joint-probe/preregistration.json)（`frozen_before_run`：用户于 2026-12-21 12:32 批准全部阈值与口径；C813 编号由并行会话先预留，本会话原子预留的 C814 空目录经用户裁决归并后已删除；脚本固定为 `experiments/2026-12-21_c813-pg-fiber-joint-probe/scripts/pg_fiber_probe.py`，本地 CPU 运行，完整机器结果写 `raw/probe/result.json`）。冻结要点：① 人群 F = C780 多 caption val512（512 图 ×5 caption，c749 s600/c753 s1800 两包，SHA256 已绑定），人群 M = C783 val160 最小对 + C780 base + C782 detail（复用 `build_pairs` 与 C802 的 P0–P3 映射）；② 图像级 50/50 双向交叉拟合，seed 42–46，簇 bootstrap 2000 次（seed 20261221），caption 行不作独立样本；③ \(q\) 主口径 = RBF-KRR \(\mu_{t|i}\)（median \(\gamma\)、\(\lambda=10^{-2}\)）留出折坐标 held-out \(R^2\) 的归一化 \(q_d\)，RFF 非线性 CCA 谱仅作一致性旁证、不参与主裁决；④ 三候选在探针侧的只读估计量已定义（PG-JS：\(\phi_Z=[z_i,z_t,z_i\odot z_t]\) ridge 回归教师 \(J_q^T=\cos(g_i,Q^{1/2}g_t)\)；PG-FCL：fiber 内 \(\tau=0.1\) 的教师/学生 softmax 分布与双向 KL/JSD，K=2 走 M 人群闭式；PG-DO：RFF D=128 中心化互算子与 G≤32 子采样稳定性）；⑤ 六项门全部数值化（如 P0+P1 簇 CI 下界 >0 且泄漏比 ≤C802 同口径 50%、\(c_{\rm rest}\ge0.20\) 且与 C800 rest>64 margin 的 Spearman ≥0.30、\(\eta_{\rm res}\le0.20\) 且 ≤未加权一半、K=2 退化率 ≤1% 且 G=4 CV≤0.25、共模无符号翻转且相对变化 ≤5%、两 ckpt/五 seed 方向一致且效应相对差 ≤30%），多候选用冻结字典序择一，全否则 `pg_fiber_all_candidates_negative` 回 Q5；⑥ 已知资产边界：eval1024 与 C807/C769 包每图仅 1 caption，不能做 fiber 测量，跨 ckpt 多 caption 复制目前只有 c749/c753 两点，更多 ckpt 的远程多 caption 导出列为 C812 之后的可选 eval-only 追加且不得与 C812 争 GPU。C813 纯本地 CPU、不连远程、不碰 C812；探针通过只授权展开候选专属推导与 Lean，端到端仍需新的预注册 C 编号。

**7. 端到端实验门（探针与 Lean 胜出后才启动；本节不预支实验编号）。** 新实验按 `docs/experiments/` 登记取得 C 编号（晚于当前 C812 序列，具体以目录为准）并训练前冻结预注册：默认 B=1/g=4、train28k fresh stream skip=2400，基线 checkpoint 与数据口径以 C812 裁决后的现行主线为准（本节不预设）。联合门沿用 [current-contract.md §4](current-contract.md)（2026-12-21 可预测性语义边界）：可预测分量 \(\mu\)/残差/全量 R²（多 split、校准隔离）、C809 edited-token CE/top1（编辑位与共享位分开、图像簇 bootstrap、阈值用 C809 校准包络在训练前冻结）、反塌缩/谱/dead、decoder/source ΔCE、`msg/h`，外加本线专属门（fiber 分层 margin、rest>64 覆盖、\(q\) 稳定性）。配对臂只做 baseline vs 固定权重新目标，不扫参；Ψ_gate 配对与 cap on/off 分别属于独立预注册，不与本线混臂。远程排队、租约、100→300 步递增、ckpt 回收按 AGENTS 与 `docs/experiments/current-status.md` 执行；若 C812 占用唯一主机，按预授权排队等待，不逐次询问。

**8. 三档成本与 GPU 边界（初步，正式推导时复核）。** 探针为本地 CPU 矩阵运算。训练新增（以候选 B 为例）：复用 good_view 双文本通道的编码结果，候选分数为 \(d\) 维点积或小型双线性/低秩头，新增计算约 \(O(d)\)–\(O(d^2K^2)\)、无持久状态；fp32 分数与 softmax、bf16 主干；B=1 峰值由单 fiber 激活决定，g=4 不改变峰值只改变累积。候选 A 成本类似但依赖离线联合基；候选 C 增加窗口 \(d\times d\)/RFF 状态与 \(O(Gd^2+Gr^2)\) 计算及 resume/DDP 协议，中/大档必须按真实 \(d\) 与 RFF 维数重算显存，不得从 tiny 外推。CPU tiny 冒烟须覆盖 K=1/2 旁路、B=1/g=1 与 g=4 更新、保存/恢复与有限梯度；GPU 友善路径走 SDPA/matmul 与既有 AMP/检查点，不引入串行不可向量化算子。

**9. 明确不做（non-goals）。** 不修改 C812 预注册与现行 WC-RTA 默认（权重 0、opt-in 状态不变）；不恢复旧 pooled InfoNCE/PC/HSIC/矩 Bank 配方，除非新推导显式区分机制并提供新 Lean 与新预注册；不引入离散码本/量化瓶颈；不把在线教师前向或周期重拟合帧设为默认；不在无动作数据时实现动作 rollout，不把 Roll-JEPA 的 LIBERO 成绩作为本线有效性证据；不宣称 \(q\) 等于语义、fiber margin 等于实例特异 grounding、或任何有限代数定理保证语义对齐/收敛/GPU 收益；本节不新增 `tests/`（测试准入要求能力已有推导与 Lean）。

**10. 待裁决开放问题。**

- **Q1 学生作用层**：默认 pooled/语义通道；是否以及如何下沉到 token 级，必须先解决跨模态位置对应（当前不存在），不在本线默认范围。
- **Q2 \(q\)/教师基标定集隔离**：使用 C783 固定 val160、另划 calibration split，还是复用 WC basis 的 skip 协议；必须训练前冻结，禁止用评测行包定标后再在同一行包验收。
- **Q3 good_view 通道复用核对（2026-12-21 只读完成；结论：数据零重制可行，干净 fiber 通道需小改管线，推导/Lean 门前不实现）。**
  - **远端 train28k 实证（只读 SSH，未触碰 C812 进程与产物）**：`/root/tf-logs/flickr_train28k_manifest.json` 为单源，指向 `/root/autodl-tmp/jepa_c405/flickr/flickr_train_28000.parquet`；28000 行，列为 `image(struct bytes/path)`、`caption(list<string>)`、`split`，**全部 28000 行恰好 5 条 caption，抽查首行 5 条互异**。本地同源 [flickr30k_train.parquet](../.trae/data-bootstrap/flickr30k_train.parquet) 为 29000 行同 schema（Karpathy train29k；train28k 是远端去 val 重叠后的版本，首行图像与 caption 一致）。
  - **实际 batch 结构**：manifest 路径走 `mixture_iterator`（[hf_datasets.py L826](../data_prepare/hf_datasets.py#L826)）→ `_make_stream` 的 good_view 分支（[L603-L625](../data_prepare/hf_datasets.py#L603-L625)），由 `_select_two_texts`（[L442-L468](../data_prepare/hf_datasets.py#L442-L468)；草稿中的 `_select_good_view_pair` 名称在代码中不存在）选出 A/B，yield `(crop, ids_A, {"good_view": {image=无增强全图, text=ids_B, distinct, use_image, use_text}})`；`real_batch_fn`（[L253-L355](../data_prepare/hf_datasets.py#L253-L355)）把 extra 堆叠到 `fn.last_good_view`，**batch 返回值本身仍是二元 `(images, text_A)`**；B=1 时每个 microbatch 恰为一个 K=2 fiber，g=4 即每 optimizer step 4 个 fiber。
  - **mask/loss 口径：A/B 不对称，B 不进 CE**。训练循环仅在 `good_view_target=True` 时把 B 与全图传入 loss（[train.py L894-L905](../training/train.py#L894-L905)）；loss 内 B 只经 **EMA target encoder（`no_grad`）** 编码（[losses.py L4494-L4501](../training/losses.py#L4494-L4501)），且仅用于替换 cross-pred 的文本/图像目标（[L7441-L7448](../training/losses.py#L7441-L7448)）。全仓 `good_view_txt` 只有这三处消费：**B 不经过在线 student 编码器，不参与任何 CE/recon/dense-CE**；mask 只作用于 A 的 student 前向，target 侧按 B 自身的 pad 生成 valid。主 batch 文本 A 才走在线编码与既有文本监督。
  - **当前主线未启用该通道**：C807/C812 训练脚本 flag 块（[run_c807_train_arm_remote.sh L31-L100](../experiments/2026-12-21_c807-c797-predictability-multiseed/scripts/run_c807_train_arm_remote.sh#L31-L100)）没有任何 `--good-view-*`；config 默认 `good_view_enabled/data/target=False`（[config.py L285-L293](../model/config.py#L285-L293)）；C807 归档探针 meta 记录 `data_text_selection=first`。即 C812 数据流是首 caption、无 good extra，本核对不改变 C812 任何口径。
  - **对 PG-FCL 的可行性裁决**：① 数据层零重制——5-caption list、A/B 选择器与 collate 机制现成；② 但**直接打开旧 flag 有双重混杂**：`good_view_data=True` 会把源视图改成随机 crop + 随机 A（C234 数据消融语义），`good_view_target=True` 会把 cross-pred 目标换成全图 + caption B，二者都不是“只新增 fiber 分布目标”，不能作为与 C812 baseline 的单变量配对；③ 干净做法（须在推导与 Lean 通过后实施）是新增**独立 opt-in fiber 侧通道**（新 extra 键与新 flag）：主 batch `(image, A=首 caption, 原增强)` 与 cross-pred 目标逐字不变，只额外携带 B；K=2 可直接复用 `_select_two_texts(source_first=True)`，K=5/全成员需扩展选择器与 collate（当前硬编码只产 1 个 B）并规定每 fiber 等权归一化；④ 若 PG-FCL 推导要求 **student 侧编码全部 K 个成员**（而非“教师成员分布 + 仅 student A”的非对称形式），现有通道不够，需新增一次 B 的在线文本前向（现仅有 EMA target 编码），其显存/算力按本节 §8 在 B=1 下重算；⑤ 工程边界：collate 要求同一数据流 good extra 有无一致（单 manifest 满足）；caption RNG 是流内 `random.Random(seed+104)`，resume 靠 `--resume-data-skip` 重放到达同位置（与 C812 skip=2400 协议同构）；多源/DDP 的 rank 种子（`mixture_iterator(seed=args.seed+rank)`）与跨 microbatch 窗口/持久状态语义留待 P6 推导冻结。
  - **Q3 结论**：数据可行，不需要重新准备数据；干净实现需要小改数据管线（独立 fiber 侧通道，而非复用会同时改变源视图与 cross-pred 目标的旧开关）。按 AGENTS 数学门禁，任何管线或损失代码改动仍以候选推导完成与 Lean 核心命题通过为前提；本轮仅只读核对与文档回写，无代码/配置/实验变更。
- **Q4 教师资产稳定性**：接受 ckpt/校准集特异的离线 \(q\)/基（同 WC basis 先例），还是要求跨 ckpt 稳定；探针第 6 项先测，再决定端到端资产形态。
- **Q5 全负路线裁决**：若 A/B/C 在探针或端到端门全部被否，应回到“扩充条件变量”（编辑操作、mask/同模态上下文、未来真实动作数据）而非继续在目标函数上修补；该路线级转向需新的数学提案与用户裁决，不在本节自动授权。

**变更记录。** 2026-12-21：建立推导大纲（§0–§10），仅文档变更；无代码、无 Lean、无实验、无默认值变更。同日完成 Q3 good_view 通道只读核对（含远端 train28k manifest/parquet 实证）并回写结论，修正 §4 两个相对链接与选择器函数名；随后本会话原子预留 C814 并写入 fiber 探针预注册草案；用户裁决归并到并行会话已于 12:22 预留的 C813，C814 目录删除，完整冻结预注册以 [C813 preregistration](../experiments/2026-12-21_c813-pg-fiber-joint-probe/preregistration.json) 为准（2026-12-21 12:32 `frozen_before_run`，阈值/口径看数前冻结）。探针脚本与结果见 [C813 README](../experiments/2026-12-21_c813-pg-fiber-joint-probe/README.md) 与 [result.json](../experiments/2026-12-21_c813-pg-fiber-joint-probe/raw/probe/result.json)；权威运行结论如下。

**C813 探针结论（2026-12-21 14:24 权威完整运行）。** 正式结果状态 `complete_frozen_run`、裁决 `pg_fiber_all_candidates_negative`、`selected_candidate=null`；六个输入包 SHA256 全部匹配，1929 个有效 pair、503 张图像、5 seed×互补两折均完整记录，每 ckpt 9645 条 pair records、2560 条 image records、10 个 fold 与 10 组 M5 注入明细。完整门表与复现命令以 [C813 README](../experiments/2026-12-21_c813-pg-fiber-joint-probe/README.md) 为准，此处只固化数学路线裁决所需结论：

- **M1 信号存在但泄漏门失败**：C802 重算 \(L=0.375443\)，冻结上限 \(0.5L=0.187722\)。三候选 P0+P1 合并 margin 的图像簇 bootstrap 95% CI 下界均 \(>0\)、5 seed 方向全正且 Holm \(p=0.001499\)，但 PG-JS 的 \(L=0.565220/0.694169\)（c749/c753），PG-FCL 与 PG-DO 在教师恒定帧上分别为 \(0.390947/0.390947\)、\(0.422675/0.422675\)，均未达到泄漏削减一半的要求。
- **M2 只有 JS/FCL 通过**：\(c_{\rm rest}^{raw}=0.954334\)、\(c_{\rm rest}^{q}=0.956885\)；PG-JS 绑定 rest-raw 的 \(\rho=0.581597/0.743026\)，PG-FCL 绑定 rest-q 的 \(\rho=0.987577/0.987577\)，CI 下界均 \(>0\)；PG-DO 的 \(\rho=0.208904/0.208904<0.30\)，M2 失败。
- **M3 残差中立性全部失败**：两次运行前 amendment 冻结的 D1 口径给出 \(\eta_{\rm raw}=0.405613\)、\(\eta_q=0.362491\)；后者同时超过绝对门 \(0.20\) 与相对门 \(0.5\eta_{\rm raw}=0.202806\)。严格中心化恒等式误差 \(3.9968\times10^{-15}\)，只作代数检查；FCL 残差移除 KL 中位数 \(0.033404\le0.05\) nat，附加项通过但不救援主门。
- **M4 小样本稳定性分化**：PG-JS G=4 离散度 \(0.142351/0.152401\le0.25\)，退化率 0，通过；PG-FCL 为 \(0.406785/0.377505>0.25\)，失败；PG-DO G=2–32 的 CV 与 rank 均稳定、无 NaN，但脚本按冻结文本的保守字面解释把 G=1 也纳入 rank≥2 比例，而 G=1 图像行重复使互算子结构上 rank≤1，故记录 M4 失败；该解释歧义已在 README 披露，且 DO 已先在 M1/M2/M3 失败，不改变裁决。
- **M5 共同模稳健性仅 DO 通过**：代数不变量误差 \(\le8.88\times10^{-16}\)，作弊检查未发现“移除均值后主效应下降 >50%”；候选注入最大相对变化 PG-JS 为 \(0.133333/0.223530\)、PG-FCL 为 \(0.075501/0.143875\)，均 \(>0.05\) 而失败；PG-DO 的 Frobenius cosine 对齐相对变化为 \(0.018252/0.018252\)、无符号翻转，通过（norm/distance 变化仅作附加诊断）。
- **M6 跨 ckpt 稳定性均通过但不救援**：标准化效应相对差 PG-JS \(0.275020\le0.30\)，PG-FCL/PG-DO 近似 0；5 seed P0+P1 方向均正，教师 pool 与 \(q\) 跨包最大差为 0。
- **q 估计旁证不稳定**：10 个 seed-fold 的 primary \(q\) 与 RFF-CCA spectral weight Spearman 仅 \(0.073517\)–\(0.148459<0.5\)，全部标为 unstable；按预注册只记录，不用于换口径救场。

**Q5 路线裁决（2026-12-21）。** C813 已触发本节 Q5 的“探针全负”条件：停止在当前冻结特征、当前 fiber 构造与 PG-JS/PG-FCL/PG-DO 目标函数上继续调参、加 seed、扫阈值或重跑；不启动候选专属完整推导、Lean 命题或训练损失实现。§2.2.263 与 §2.2.264 已完成并通过 Lean 的有限代数继续作为数学资产保留，但不被解释为经验有效性、端到端收益或训练授权。若要沿“可预测性分级 + 联合/分布几何”继续研究，必须按 Q5 转向扩充条件变量（编辑操作、mask/同模态上下文、未来真实动作数据等），形成新的数学提案、新的看数前预注册与用户裁决；C812 的 WC-RTA+cap 端到端长程门是独立证据线，不受 C813 探针裁决改写。执行审计：13:32 旧代码孤儿进程写出的 pre-fix 结果已隔离到 `/tmp/c813_pre_fix_result/`，未用于裁决；以上数字仅来自 14:24 写出的权威 `result.json`（SHA256 `dd79268908e11f7f4b8ed6c652699a590a56e20ac200a1036b09c113e166e3dd`）。

---

<a id="sec-2.2.183"></a>
#### 2.2.183 教师筛选的跨模态难负例 margin：只约束“正例仍被教师偏好”的局部次序（DEV，新 Lean H1–H4 + 复用 H5 已过；C577 本配方阴性停止）

**问题与增量。** §71 的集合质心与词义方向不互补；当前 r36/r37 的错误集中在细粒度候选，而不是完全没有粗主题。旧 §2.2.47 的教师相似度 InfoNCE 已在弱基线、identity/i2t-only、100 步条件下阴性并停止；本节**不恢复那条 softmax 线**。这里改为在当前 `linear + 4096 same-key InfoNCE` 强基线上增加一个独立的 **cross-modal pairwise hinge**：教师只负责提出近邻和排除教师已不支持的配对，不提供软目标、不要求学生复制教师绝对相似度，也不把难负例当半正例。

**对象与分数。** 对训练行 \(i\)，正例是同行另一模态的冻结教师键 \(k^+_{i,m}\)，候选负例 \(j\ne i\) 来自对应跨模态教师键库。学生 query 为 \(q_{i,m}=\operatorname{norm}(c_{i,m}-m_{z,m})\)，教师键为 \(\bar k_{j,m'}=\operatorname{norm}(p_{j,m'}-m_{p,m'})\)，其中 \(m\in\{i,t\}\)、\(m'\) 是另一模态。定义

\[
s^U_{ij,m}=\langle q_{i,m},\bar k_{j,m'}\rangle,\qquad
s^T_{ij,m}=\langle \bar p_{i,m},\bar k_{j,m'}\rangle,\qquad
\Delta^U_{ij,m}=s^U_{ii,m}-s^U_{ij,m}.
\]

教师候选集先取 \(s^T_{ij,m}\) 的 top-\(K_T\)（不含 \(i\)），再仅保留

\[
s^T_{ij,m}<s^T_{ii,m},\qquad J(i,j)<0.5,
\]

其中 \(J\) 是第 0 条 caption 的**内容词** Jaccard。第二条只排除高重合疑似复述；**不要求共享词**。令保留集合为 \(\mathcal H_{i,m}\)，\(n_{i,m}=|\mathcal H_{i,m}|\)。

**损失。** 取固定目标间隔 \(h>0\)：

\[
\ell_{ij,m}=\bigl[\max(0,h-\Delta^U_{ij,m})\bigr]^2,\qquad
L_{i,m}=\begin{cases}
\dfrac1{n_{i,m}}\sum_{j\in\mathcal H_{i,m}}\ell_{ij,m},&n_{i,m}>0,\\
0,&n_{i,m}=0,
\end{cases}
\qquad
L_H=\frac12(L_{i,i}+L_{i,t}).
\]

实验总目标是 \(L=L_{\rm tok}+w_{\rm nce}L_{\rm NCE}+w_H L_H\)，原项、权重、课程和优化器不变。空集是**精确零梯度旁路**，必须记录为空集，不能记成“难负例已满足”。每 query 先除 \(n_{i,m}\)，避免候选数多的行自动获得更大权重；双向各先按行平均再半权。

**H1（非负与零集）。** 每个 \(\ell\ge0\)；\(\ell=0\iff \Delta^U_{ij,m}\ge h\)；因此 \(L_H=0\) 当且仅当两个方向所有被保留的对都达到间隔（空集方向按定义为零，需单独计数）。Lean：`hinge_nonneg`、`hinge_eq_zero_iff`、`directions_mean_zero_iff`。

**H2（正间隔的次序证书）。** 若 \(h>0\) 且 \(\Delta^U_{ij,m}\ge h\)，则 \(s^U_{ii,m}>s^U_{ij,m}\)；若所有保留负例都满足，则正例分数高于该集合中的每个负例。Lean：`positive_margin_orders`、`all_selected_ordered`。这不是完整 4096 路或 eval 256 路 top-1 保证，因为未保留的候选不在命题内。

**H3（空集与归一化）。** 空集旁路为零；\(n>0\) 时均值非负；固定总和时，分母 \(n\) 增大不会增大该 query 的均值。该单调性**不**跨不同 query 的总和成立，也不证明最优 \(K_T\)。Lean：`empty_set_bypass`、`per_query_mean_nonneg`、`per_query_mean_not_increase_count`。

**H4（扰动到间隔的粗证书）。** 若正、负教师键范数均不超过 1，query 从 \(q\) 变为 \(q'\)，则单个内积至多改变 \(\|q-q'\|\)，故

\[
|(\Delta^U_{ij,m}(q))-(\Delta^U_{ij,m}(q'))|\le2\|q-q'\|.
\]

因此若当前 \(\Delta^U\ge h+2\varepsilon\) 且 \(\|q-q'\|\le\varepsilon\)，更新后仍有 \(\Delta^U\ge h\)。Lean：`inner_margin_error`。这里的 \(q,q'\) 是归一化后的同空间向量；该界不是参数位移、Adam 步长或编码器 Jacobian 的界。

**H5（与 InfoNCE 的关系，复用旧命题）。** 对同一正键和非负 exp-logit，负例子集 \(H\) 的 softmax 损失不超过全集 \(S\)（§2.2.47 的 `subset_negative_loss_le_full`）。本项**不是**该子集 InfoNCE，而是直接约束正—负分数差的 hinge；它不声称是全 NCE 的上界、下界或等价重写。选择教师 top-\(K_T\) 只是一种候选分布，不是“最硬学生负例”或“最优难例课程”的证明。

**为什么不用教师相似度软标签。** 被保留的 \(j\) 仍可能与 \(i\) 同主题，只是教师认为 \(i\) 应排在 \(j\) 前；若把 \(s^T_{ij}\) 当回归目标或软正例，会把这些近邻向 query 拉近，与实例判别相反。教师在这里仅给出**离散次序约束与噪声过滤**，学生无需复现教师的绝对余弦。

**小 batch、梯度与 checkpoint。** 每个 microbatch 只有当前 query 参与反向，正/负键全部 stop-grad，不需要 batch 内其他样本、跨 step 队列、动量编码器或方差估计；\(B=1,g=1\) 有定义，默认仍是 \(B=1,g=4\)。候选索引和教师分数只依赖冻结目标、训练行固定顺序与 \(m_p\)，不是随机 batch 统计。首版短训不保存候选缓存/EMA，故没有额外 resume 状态；若以后复用缓存，必须把数据清单、中心、候选版本和行顺序纳入 checkpoint。归一化在 fp32 进行；零范数 query 沿用 `F.normalize` 的 eps 路径，首步必须记录有限性。

**成本与三档路径。** 设训练键数 \(K\)、挖掘数 \(K_T=32\)、维度 768。预处理对两个 \(K\times K\) 教师 Gram 各一次 \(O(K^2\cdot768)\)（4096 行约数十秒级，在 CPU/GPU 均可；只保存每 query top-33，不保存全矩阵）。训练时每行只计算当前 query 对至多 32 个键的两个内积，\(O(K_T\cdot768)\)，相对现有 4096 路 NCE 的 \(O(K\cdot768)\) 更小；无新参数、无大 activation。CPU tiny 与 GPU 共用同一 torch matmul/topk 路径，0.3B–7B 不增加模型结构；若未来 \(K\) 到百万级，应改为 ANN/分片 top-k，不能显式构造全 Gram。

**经验前提与标定（C404 固定 old-eval，256 行，事后只读）。** r36/r37/r38 的教师 top-32 候选在排除 \(s^T_j\ge s^T_i\) 与 \(J\ge0.5\) 后，每方向约 7.86–7.89k 对、覆盖 98.4–99.2% 查询。学生 pairwise 胜率：i2t .7307–.7405、t2i .7433–.7516；query macro 平均 margin 约 .072–.079，负间隔比例约 25–27%。要求共享 ≥1 内容词几乎不改变胜率，要求 ≥2 词会漏 10–11% 查询，因此“同主题”以教师近邻操作化，词汇重合只作分层。教师仍排在正例前的 top-32 候选有 i2t 296、t2i 334 个，必须排除，不能把教师自身错误当正解。

**实验假设与否决。** 在其他条件与 r36 相同的新短训臂中，\(L_H\) 应先提高**同一固定候选定义**的 held-out pairwise 胜率与 margin，再检验完整 256 路检索、词义 AUC 和健康项。若只降低训练 hinge 而 held-out pairwise 不动，是记忆/过拟合；若 pairwise 升而完整 MRR 不升，说明局部次序不是全排序瓶颈，不得宣称检索改善。门限、独立 confirmation 窗口和停止规则由 C577 的预注册固定，不在本节事后移动。

**明确不证。** 不证明保留负例都是语义负例、教师排序正确或属性/关系已被学会；不证明完整库 top-1、MRR、语义 AUC、生成/decoder 或机器人收益；不证明非凸优化收敛、从塌缩点逃逸、反塌缩或单 seed 稳定性；不证明 \(K_T=32,h=0.05\) 最优。它也不是“细粒度语义”本身：教师近邻可能共享场景、句式或视觉 nuisance，必须靠词义/属性分层和独立窗口限定解释。

**Lean 证据。** `lean-math/LeanMath/Encoder/TeacherHardPairwiseMargin.lean`：`hinge_nonneg`、`hinge_eq_zero_iff`、`positive_margin_orders`、`all_selected_ordered`、`empty_set_bypass`、`per_query_mean_nonneg`、`per_query_mean_not_increase_count`、`directions_mean_nonneg/zero_iff`、`inner_margin_error`；2026-12-16 `lake env lean LeanMath/Encoder/TeacherHardPairwiseMargin.lean` 与 `lake build LeanMath.Encoder.TeacherHardPairwiseMargin` 实际通过，无 `sorry`。

**C577 实验结果（2026-12-16，阴性，停止本配方）。** 同 r36 的 A 对照与 B 处理各 2400 步、seed42、4096 键、`B=1/g=4`，均 EXIT=0；B 的自动剂量使加权梯度 `grad_H/grad_NCE=.500`（`w_H=162.1016`），不是空项。独立 confirmation 256 行、共同有效候选、保存的训练中心：t2i query-macro 胜率 **+.0108**（预注册门 ≥.03，95% CI [−.0107,+.0330]），平均 margin **−.00923**（CI [−.01497,−.00314]）；i2t 胜率 **−.0195**、MRR **.2676→.2253**，t2i MRR **.2187→.2011**，词义 AUC **.6534→.6242**，t2i `beats_lexical` **.7422→.7031**。old-eval 方向一致（t2i margin −.0052、MRR .2337→.1932、词义 .7138→.6910）。健康项 util/token 秩通过，两臂检索仍显著高于置换机会。⇒ 训练 pair 的拟合未转化为 held-out 间隔改善，且全库排序、词义与词汇对手退化；不扫 \(K_T/h/w\)、不转默认。该结果只否定当前教师近邻 + 平方 hinge 配方和单种子/单剂量，**不**证明所有硬负例或属性/关系/动作机制无效。完整数据与门限见 [C577](../experiments/2026-12-16_c577-topic-hardneg-margin/README.md)。

---

<a id="sec-2.2.180"></a>
#### 2.2.180 源条件答案 CE：SNC 二候选零集不约束第三词（DEV，Lean A1–A4 已过；C571 部分全词表命中但门失败；C583 decoder-only 隔离崩溃，已否决）

**问题与增量。** C569 在固定图像/shared 的 text-scope 下把 held-out
\(\Delta=M_{\rm own}-M_{\rm diff}\) 提高约 .96 nat，但 fixed successor 二候选正确率两臂均为
.667；全词表 argmax 仅从 18/54 到 36/54，B 的 count3 为 0/18。B 在 donor_diff 下的 donor
词 argmax 虽为 36/54，却只覆盖 \(3\to4\) 与 \(4\to2\)，\(2\to3\) 为 0/18。逐类 logits 显示
target2 的 donor3 行中 two=6.13、three=5.47、four=6.22：two−three 可以满足 margin 目标，
four 却赢得全词表。故本节只检验一个新的补充监督：**在 different-answer donor 源下，直接要求
donor 自己的答案词在全词表中竞争**，而不是继续扫 SNC 的 \(\tau/\epsilon/\lambda\)。

**适用域与非目标。** 该标签重编码只适用于“同一 query 模板/位置，且 donor 答案在该模板中语义
成立”的受控任务（计数、颜色、形状等可替换属性）。对自然语言，不同图像的完整 caption 不能随便
互换；必须先有人工/数据侧验证过的同模板属性标签或区域配对，否则本项会把错误答案当真值。它不是
source-swap：C325 是在 donor 源下仍抬高**原目标词** CE，本项是在 donor 源下监督 **donor 自己的
答案**。它也不是 InfoNCE、自然图像语义对齐、自由 AR 生成或 decoder-only 因果证明。

**定义（180.1）。** 对配对 \(b\)，\(w_b\) 是 own 答案，\(w'_b\) 是 different-count donor 的答案，
\(z^d_b\in\mathbb R^V\) 是同一全 mask query 配 donor 源时答案位的 logits。令

\[
H_b=-\log \frac{\exp z^d_{b,w'_b}}{\sum_{v=1}^{V}\exp z^d_{b,v}}
=\operatorname{logsumexp}_v z^d_{b,v}-z^d_{b,w'_b},
\qquad
L_{\rm ans}=\frac1N\sum_b \operatorname{relu}(H_b-\kappa),
\quad \kappa=\log 2.
\tag{180.1}
\]

C571 保留原 SNC 主项与 same-answer 控制项，总目标为
\(L=w_{\rm snc}(L_{\rm SNC}+\lambda_a L_{\rm ans})\)，其中 \(\lambda_a=0\) 为对照、1 为实验臂；
实现中 `snc_donor_ce_weight` 是相对于 SNC 的系数，**绝对系数为 \(w_{\rm snc}\lambda_a\)**。
C571 两臂 `snc_weight=1`，故 λa 就是绝对系数；其他配方不得忽略外层缩放。
实现复用 SNC 已经计算的 donor-diff logits，不增加 reader/decoder 前向。
\(\kappa=\log2\) 是充分 argmax 证书阈值，不是从数据选出的最优 CE；不扫 \(\kappa\)。

**有限命题与 Lean 证据**（`SourceAnswerCrossEntropy.lean`，导入 `SourceNecessaryContrast`）：

- **A1（SNC 零集不包含第三词；显式反例）**：取三词 logits
  \(z^o=(2,0,3)\)、\(z^d=(0,2,3)\)、\(z^s=z^o\)，候选 \((w,w')=(0,1)\)。则
  \(\Delta=4\)、\(\Delta_{\rm ctl}=0\)；在 \(\tau=.5,\epsilon=.05\) 下 SNC 两项均为 0，
  但 donor 源第三词 2 严格高于词 0/1。`snc_zero_third_word_witness`。
- **A2（CE 非负）**：\(0\le H\)。`ce_nonneg`。
- **A3（CE<ln2 ⇒ 全词表严格第一）**：若 \(H<\log2\)，则对任意 \(j\ne w'\)，
  \(z^d_j<z^d_{w'}\)。因为 \(\exp z_{w'}+\exp z_j\le\sum_v\exp z_v=S\)，而
  \(H<\log2\) 给出 \(S<2\exp z_{w'}\)。`top_of_ce_lt_log_two`。这是充分非必要条件：
  argmax 正确时 CE 仍可能大于 \(\log2\)。
- **A4（降低竞争词严格改善 CE）**：只把一个 \(j\ne w'\) 的 logit 调低、其他坐标不变，
  \(H\) 严格下降。`ce_strict_decrease_of_competitor_lowered`。

**梯度可达性与边界。** 对有限 logits，softmax 给出
\(\partial H_b/\partial z^d_{b,w'}=p_{w'}-1<0\)（\(V>1\)），
\(\partial H_b/\partial z^d_{b,j}=p_j>0\)（\(j\ne w'\)），所以答案 CE 同时抬高目标概率、
压低所有竞争概率；这正是二候选 margin 缺少的“第三词”压力。\(H_b>\kappa\) 时铰链梯度为 1，
\(H_b<\kappa\) 时精确为 0，等号点采用 PyTorch ReLU 的次梯度约定。donor 图像 Z 与答案 id 均
detach；梯度只经 reader/decoder 与共享 query 回传。B=1 时 \(N=1\)，没有跨样本均值、方差、
负样本数或队列批量估计要求；g=4 只是四个 microbatch 的平均累积。队列仍提供历史 donor，
其 Z 陈旧性与答案分布偏差没有被本项消除；DDP 多 rank 与 resume 队列语义沿用 SNC 的 fail-closed
边界（world_size=1，bank 不入 ckpt）。训练日志另按配置的答案 id 记录
`snc_pair_<w>_<w'>_n/donor_ce`：每个 optimizer step 的 n 对 g=4 全部 microbatch 求和，
CE 按 n 加权；它只描述当前 FIFO 实际选中的方向曝光，不是全数据混淆矩阵。某方向 n=0 时，
held-out 失败不能解释为“已训练但学不会”。

**小 batch、连续性、成本与替代比较。** 本项不改变编码器、Z 维数或离散化，Z 仍连续；没有新增
参数、教师或推理依赖。相对 C569 B，只对已有 \([N,V]\) logits 做一次全词表 CE，成本
\(O(NV)\)，不增加跨模态前向；相对无 SNC 主训练，仍是 own/diff/same 三源，约 3 次 reader/decoder
分支。CPU tiny 与 0.3B/7B 使用同一损失；大词表下沿用现有稀疏有效行 LM head，不为本项另计算
pad 行。直接 CE 与 hinge 的取舍：直接最小化 \(H\) 会持续追求趋近 0，可能放大 logits/置信度；
hinge 在充分 top-1 证书后停止，代价是 \(H<\log2\) 但尚未达到时仍有压力、而已经 top-1 但
\(H>\log2\) 时不会提前停止。二候选 SNC 保留，因为它约束 own 与 donor 的相对源差分；本项不替代
same-answer 控制。另一个更简单的方案是把候选扩成三词 CE，但它仍不覆盖完整词表，且不能给出
A3 的全词表证书，因此不采用。

**C571 验证与否决。** 两臂均从 C569 同一 p0h init、同 seed、同数据、text scope、B=1/g=4、
100 步、同 SNC \(\tau=.5,\epsilon=.05\)；唯一变量 \(\lambda_a=0/1\)。在预注册的开发/新确认
计数网格上报告 own/donor_diff/donor_same 的全词表 argmax、逐方向 \(2\to3,3\to4,4\to2\)
混淆矩阵、三候选 CE、固定 successor 二候选、\(\Delta/\Delta_{\rm ctl}\)、zero-invalid/zero-attn
CE、active 文本梯度与文本 PR。主门是确认网格 donor_diff 的 donor 词 argmax 与 own 源 own 词
argmax 的逐目标配对改善，而不是只看 \(H\) 或 \(\Delta\)；若 \(\Delta\) 升但全词表/逐方向不升，
仍否决。若梯度或无源标定继续显著恶化、文本 PR 跌破预注册下限，或只学会把所有源答成同一个词，
则不延长、不扫权重/阈值。单 seed、100 步、固定图像 Z、合成计数模板不能证明自然图像语义对齐、
自由 AR 生成或跨模板泛化。

**C571 实测（2026-12-16，weste4080/L0669，seed42、text scope、B1/g4、100 步、双网格 536000/571000）。**
两臂 EXIT=0、step100、无 NaN；A/B 各 162 个 `image_online/shared_online` 张量与 p0h 逐位相同。
在 571000 上，donor_diff 的 donor 词全词表 argmax 从 A 36/54 到 B **49/54**，B−A=**.2407**
[.0741,.4074]；own 词从 36/54 到 **50/54**，B−A=.2593 [.0926,.4074]；own CE −.158
[−.244,−.080]。536000 的 argmax 增量相同，不是单网格偶然。故 donor-answer CE 补上了部分
全词表内容选择，尤其 \(3\to4\) 从 0/18 到 18/18，\(4\to2\) 保持 18/18。

但 \(2\to3\) 从 18/18 **降到 13/18**（−.278，超过 −.10 停止线）。B 的 Δctl=−.0039，
配对 CI [−.0566,+.0480] 未完全包含于 [−.05,+.05]；\(\mathrm{median}/q90|\Delta_{\rm ctl}|\)
为 .094/.395，均失败；count4 尾部最差（.308/.514）。zero-attention CE 1.159→1.896
（B−A +.737 [+.557,+.917]），zero-invalid CE 也恶化。末 20 步梯度 1.14→4.49（**3.94×**），
cross-txt .202→.287（+.085），文本 PR .916×；图像 PR/std 严格不变。全 100 步 \(2\to3\)
有 52 个 FIFO pair（非零曝光），不能把回退仅归因于没训练。

**裁决：PARTIAL_SOURCE_ANSWER_GAIN / DIRECTION_CONTROL_AND_STABILITY_FAILURE。**
不延长、不扫 λ/κ/τ/ε/lr、不转默认。下一步只能以新假设处理方向不均衡、same-answer 尾部或
CE 梯度尺度，并重新预注册；不得用 Δ、own CE 或总体 argmax 掩盖逐方向和 zero-source 代价。
单 seed、固定图像 Z、合成模板与不均 FIFO 曝光不证明自然语义、自由 AR 或 decoder-only 因果。

**事后 logit 分解的边界（不构成新验收或新机制证明）。** zero-attn argmax 从全 three 变为全 four，
全词表 LSE 均值仅 −.106，而正确词 logit 均值 −.842；这与 query-only 答案先验移动一致。
但 zero-attn 随 query/count 改变，不是可全局减去的常数偏置；逐目标 subtract-zero 的三词反事实
未恢复 count4 margin，故不能据此提出事后 logit 校正。\(2\to3\) 的 5 个回退全部预测 two（own 答案），
说明还存在 own-source capture，不能把所有失败归因于 four 先验。训练末 20 步 \(|\Delta_{\rm ctl}|\)
均值 B=.075/A=.044，控制噪声在训练批次内已出现。后续“相对无源源效果/无源先验保持”或
decoder-only 隔离均是待推导、待批准的新假设；尚未证明其零集、梯度成本或泛化，不得直接实现。
另：C571 未运行通用 pooled-rank99 探针，该项是 **NOT_MEASURED**；zero-source CE 是次要 tradeoff，
不是预注册独立硬门。

**C583 decoder-only 隔离（2026-12-16，westc4090/L0680，seed42、`modality_update_mode=text_decoder`、
B=1/g=4、100 步、双网格 571000（dev）/583000（confirm）、预注册含 A1）。** 问题：冻结 reader/encoder/
shared/targets（只保留 `text_decoder` 参数梯度、AdamW 跳过其余参数与 weight decay、EMA 不更新任何
target）后，C571 donor-answer CE 是否保留全词表源跟随并降低方向/控制/梯度代价。两臂仅
`snc_donor_ce_weight=0`（A_dec）/ `1`（B_dec），其余配方同 C571。

- **隔离核验与 A1。** 两臂 EXIT=0、step100、events 100 步无 NaN；`update_scope_text_decoder=1`、
  `update_scope_text=0`，`update_active_tensors=239`、`update_active_elements=82,385,408`。
  逐张量对比 init：239 个 `text_decoder.*` 参数改变，**非 decoder 参数 0 个改变**；仅 6 个前向
  running-stat buffer（`np_{z,proj,teacher}_mean_{image,text}`，`register_buffer`）变化；init 的 7 个
  `frozen_bank_head.*`/`frozen_bank_queue_*` 键因当前 cfg `frozen_bank_weight=0` 在加载时丢弃；
  10 个额外 `sample_pool.*` 参数两臂逐位相同（跨臂 1240 个非 decoder 公共键全等）。原硬门按“所有
  非 `text_decoder.` tensor”会误计这些前向 buffer/未启用模块残缺键，在任何正式 run/评测前以
  预注册 A1 澄清为“所有非 decoder 参数逐位不变”，阈值/臂/种子/步数不变。
- **主结果（583000 confirm；571000 同型）。** A_dec 与 B_dec 的 own 全词表 argmax 均为 **36/54
  (.667)**、donor 全词表跟随均为 **36/54 (.667)**，B−A donor follow **.000** CI [−.222,.222]
  （<+.15 主门失败）。真正差异在 \(\Delta=M_{\rm own}-M_{\rm diff}\)：A .6043 → B **.0888**，
  B−A **−.5156** [−.6165,−.4203]，0% 目标改善；own CE 从 .9997 → 1.1520（B−A **+.1523**
  [+.0114,+.2935]），donor 自己答案 CE B−A +.1516 [+.0092,+.2916]。B 的 donor_diff 预测坍缩为
  count2→four 18/18、count3→four 18/18、count4→two 18/18（**three 0/54**，平衡门失败），逐方向
  \(2\to3\) 跟随 1.00→0.00（**−1.0**）、\(3\to4\) 0.00→1.00、\(4\to2\) 1.00→1.00；B 的 own 预测
  为 count2→two 18/18、count3→four 18/18、count4→four 18/18 —— own 总命中仍 36/54，只是从
  count2/3 正确换成 count2/4 正确。571000 同型：Δ .5925→.0895（B−A −.5030 [−.6028,−.4049]），
  own CE +.1456，donor CE +.1502，\(2\to3\) 1.0→0.0，three 0/54。
- **次要指标。** B 的控制尾部反而更小（B median/q90 \(|\Delta_{\rm ctl}|\)=.0103/.0253，A=.0508/.1483；
  配对 Δctl CI [−.0214,+.0217]），zero_attn CE 2.147→1.306（−.841）、zero_invalid CE 9.414→3.255
  （−6.159）。但这是 own/diff margin 同时收缩（B own margin .056、diff margin −.033）与无源
  answer-prior/标定捷径的结果，不是源特异消费改善；训练末 20 步 `snc_delta` .626→.047 与 eval
  Δ 坍缩一致。
- **Z 几何/探针边界。** 两臂两网格 `spectrum.json` 与 `z_cache` 逐位相同（`z` max diff 0.0），
  pooled rank99 36/36、PR .0111/.0108、dead dims 0、token rank99 136/135、within rank99 42、
  R1=L0=1.0。因 decoder-only scope 冻结全部 encoder/reader/target，Z 几何与线性探针在结构上
  必然相同；本项 pooled rank99 硬门通过**不是**处理效应，只是仪器核对（C571 该格未测的边界在此
  补齐）。
- **训练代价。** 末 20 步梯度 2.532→9.833（**3.88×**，>1.5× 门失败），cross_txt .301→.382
  （**+.081**，>+.05 门失败），文本 PR 比 1.0（冻结结构保证）；与 C571 text-scope 的 3.94×/
  +.085 近乎相同。故“冻结 reader 可降低 donor CE 梯度/cross_txt 代价”的假设被否决。
- **冻结裁决与闭环。** 583000 `frozen_grid_pass=false`（donor 主门、own 非劣 CI、own CE、\(2\to3\)
  方向、three 平衡门均失败；grid 谱/R1/L0 门通过属结构恒等）；571000 同型失败。结论：**C571
  donor-answer CE 的部分内容/词表增益依赖 text reader/encoder 的可塑性；decoder-only 隔离不但
  没有保留增益或降低成本，反而把 decoder 推向答案先验/方向坍缩捷径**。关闭 decoder-only
  donor-answer CE 路线：不扫权重/\(\kappa\)、不延长 300 步、不扩大 B；后续方向须有新数学推导、
  Lean 命题与新预注册。边界：单 seed、100 步、合成计数模板、固定图像 Z，全词表 argmax 不等于
  自然图像语义对齐或自由 AR 生成。

---

<a id="sec-2.2.150"></a>
#### 2.2.150 联合臂：池化侧塔旁路 + 教师共享目标（DEV；Lean J1–J4 已过；两主机已跑、未过门、已关闭）

> **状态（2026-12-15）：推导 + Lean；实现由两个已存在开关组合而成（`frontend_z_bypass_source=tower` + `shared_subspace_distill_*`），不新增默认、不改公式。** 本节回答：§8.11/§8.12 两个阴性各自缺什么，以及把两者叠加时成立所需的最小代数条件。

**1. 两个阴性拆出的必要条件。** §8.11（connector 前低秩旁路 + 共享目标）**有信号、无通道**：目标梯度存在，但注入点之后还有可训练的 head/core，增益被吸收（final \(\Delta\cos=-.0009\)）。§8.12（core 后塔旁路、无共享目标）**有通道、无信号**：\(W\) 自由可训（范数 \(0\to3.234\)），但方向与共享坐标正交（\(\cos(\Delta\mathrm{pred},s_{\rm avg})=-.013\)）。⇒ 联合臂 = 同一条池化侧目标接到同一条无下游可训练层的通道。

**2. 记号。** 文本 token 输出 \(z_t\in\mathbb R^{L\times256}\)、pooled \(\bar z=\mathrm{mean}_{\rm valid}(z_t)\)、塔均值 \(m=\mathrm{mean}_{\rm valid}(h_{\rm tower})\in\mathbb R^{768}\)、旁路 \(z'=z+Wh_{\rm tower}\Rightarrow \bar z'=\bar z+Wm\)、闭式适配器 \(A\in\mathbb R^{k\times256}\)（\(\bar z'A\approx s\)）、共享目标 \(s\in\mathbb R^k\)（\(k=16\)）。损失 \(L=1-\cos(\bar z'A,s)\)。

**3. 梯度通路（J3a/J3b）。** 对任意线性读出 \(u\)，\(\langle u, Wm\rangle=\langle u\,m^\top, W\rangle_F\) 只通过秩一外积依赖 \(W\)；`grad_factors_row` 给出 \(\mathrm{dotProduct}\,u\,(W*_v m)=\mathrm{dotProduct}\,(\mathrm{vecMul}\,u\,W)\,m\)，`grad_matrix_rank_le_one` 给出外积秩 \(\le1\)。⇒ 逐样本 \(\partial L/\partial W=u\,m^\top\)，批量平均秩 \(\le B\)，且方向由**池化梯度 \(u=(\partial L/\partial \bar z')A^\top\)** 与塔均值决定；注入点之后只有固定线性池化，**没有可再吸收的可训练层**。

**4. 可达性与零初始化（J1/J2）。** \(W=0\) 时 \(\bar z'=\bar z\) 逐位成立（`pooled_zero_bypass`）；任意 \(W\) 的输出都在可达集 \(\{\bar z+Xm\}\) 内且该集合含 \(\bar z\)（`reachable_superset`）⇒ 旁路只扩张可达集、不缩小，联合臂从对照臂精确出发。

**5. 精确可实现（J4）。** 若适配器 \(A\) 有右逆 \(B\)（\(AB=I\)，\(k\le256\) 时由满行秩给出），取 \(W=BR\) 得 \(A(Wm)=Rm\)（`exact_fit_of_right_inverse`）⇒ 当目标满足 \(s-\bar zA=Rm\) 时池化损失可精确为 0。⇒ 容量不是限制；限制在优化与目标竞争。

**6. 与 §8.12a 上界的关系。** 离线 oracle 已给出该通道的可达读出上界 \(.914\)（\(\Delta+.399\)）；J4 只解释“存在零损失 \(W\)”，不解释 SGD 在 200 步内是否到达。若联合臂仍阴性，唯一剩余解释是**竞争**：\(W\) 的梯度被其余损失按权重比例主导（`native_pool` .05 vs `cross_txt`≈5.5、`recon_txt`≈6.1），这与 §8.9 的梯度竞争审计工具可直接复用。

**7. 边界。** 不证优化可达、不证 200 步收敛、不证 held-out 提升；适配器每 128 行重拟合使目标非平稳（\(A_t\) 变化），本节只给固定 \(A\) 的代数；\(W\) 与 head/core 共享梯度，仍可能有二阶耦合；单 seed、0.3B、200 步。

**8. Lean 证据。** `lean-math/LeanMath/Encoder/PooledBypassDistill.lean`：`pooled_zero_bypass`、`reachable_superset`、`grad_factors_row`、`grad_matrix_rank_le_one`、`exact_fit_of_right_inverse`；`lake build LeanMath.Encoder.PooledBypassDistill` 通过（18251 jobs，无 `sorry`）。

**9. 两主机复核与关闭（2026-12-16）。** §8.13 联合臂在 \(w=.05\) 上跑了两臂两主机：westc 首次（§8.13b）final \(s_{\rm avg}\) cos \(.4985\to.5334\)、\(\Delta=+.0349\)（CI \([+.0296,+.0402]\)）、\(\Delta\)top1 \(+.0049\)、文本 PR/d \(1.34\times\)；westb 第二主机/第二快照（E4，同 p0h 起点、200 步、seed42）`text→s_avg` cos \(.2934\to.3306\)、\(\Delta=+.0371\)（CI \([+.0295,+.0448]\)）、\(\Delta\)top1 \(+.0029\)、文本 PR/d \(1.392\times\)、图像侧 \(\Delta=-.0063\)（CI \([-.0107,-.0022]\)）。两臂的绝对水平因导出协议不同不可横比，只可比 \(\Delta\)：两次独立运行方向一致、量级一致（\(+.034\)–\(+.037\)）、CI 均排除 0，但都低于预注册主门（cos \(\Delta\ge+.05\)、top1 \(\Delta\ge+.03\)），G2 均通过（不是“用塌缩换读数”）。⇒ 按 §8.13 停止规则**关闭接口/注入点路线**：不再扫旁路 rank、适配器 lr 或 SSD 权重；剂量/权重侧只能以新的独立预注册出现（§8.13c 属该新预注册，不是本节结论的延续）。本节 J1–J4 的代数命题不受影响，被否定的是“200 步内该注入点会被现有加权损失推向共享坐标”这一经验主张。

---

<a id="sec-2.2.142"></a>
#### 2.2.142 冻结文本连接器的低秩旁路适配（TCA）：定义、容量与门禁（DEV；Lean 已过；首臂已实现并判阴性，关闭）

**问题与证据（§8.10，只读）。** 文本分支的可读性 ceiling 不在文本塔、head/core 或池化：p0h 的冻结 SigLIP 文本塔原始 hidden（mean）对教师共享坐标有 cos→\(s_{\rm avg}\) **.923**、top1 **.488**，与图像塔 .926/.468 同档；经 `SigLIPTextFrontend.proj`（768→3072→1024 GELU MLP）后掉到 **.578/.107**，而图像 connector 只掉 .016/.035。`freeze_frontend_txt=1` 把该 connector 一起冻结，且它是在引入 SigLIP2 前端时新初始化、此后从未训练（p0h 从 c66 初始化）。学生 final 为 .488/.059，已用掉 connector 后 ceiling 的 84%。⇒ 文本缺失的共享内容主要是被**冻结的随机连接器 \(P\)** 丢掉的，不是塔内容或可训练接口。

**机制。** 对每个文本 token 的塔 hidden \(h\in\mathbb R^{d}\)（\(d=768\)）加一条低秩线性旁路，再进入原 connector：

\[
h' = P(h) + B A h,\qquad A\in\mathbb R^{r\times d},\ B\in\mathbb R^{D\times r},\ D=1024,
\]

\(B\) 初始化为 0；只训练 \(A,B\)，\(P\) 与塔保持冻结。池化读出为 \(\mathrm{mean}(P(h)+BAh)=\mathrm{mean}(P(h))+BA\,\mathrm{mean}(h)\)：旁路给池化特征一条**不经过非线性 \(P\)** 的线性通路，直接暴露塔 hidden 的共享方向。参数量 \(r(d+D)\)（\(r=16\) 时约 2.9 万），无 batch 统计，逐 token 矩阵乘。

**命题（Lean `TextConnectorAdapter.lean`）。**

- **T1 零初始化恒等**：\(B=0\Rightarrow h'=P(h)\) 逐点成立（`zero_init_identity`）。⇒ 适配器起始时逐位复现原模型，无 warmup 跳变。
- **T2 秩界**：\(\operatorname{rank}(BA)\le r\)（`bypass_rank_le`）。旁路只增加至多 \(r\) 个线性方向。
- **T3 值域**：对任意 \(h\)，\(BAh\in\operatorname{range}(B)\)（`bypass_mem_range`），即旁路贡献落在维数 \(\le r\) 的列空间内。
- **T3′ 容量**：若共享分量落在 \(k\) 维子空间 \(\operatorname{range}(E)\)（\(E^\top E=I\)），则存在秩 \(\le k\) 的线性旁路 \(M\) 精确恢复该子空间坐标：\(M(Ec)=c\)（`exists_low_rank_recovery`）。⇒ 教师共享目标秩 \(k=16\) 时，\(r\ge k\) 的旁路有足够容量把全部 16 个共享方向直接接到池化读出；\(r<k\) 则至多恢复 \(r\) 维。

**为什么不是事后线性适配 / 池化 / head。** 纯线性的事后池化映射满足 \(\mathrm{mean}(Lh)=L\,\mathrm{mean}(h)\)，其线性读出族不扩大——它无法绕过非线性 \(P\)。旁路必须作用在 token 侧（\(P\) 的输入），才能让池化特征含 \(BA\,\mathrm{mean}(h)\)。head/core 已在随机 256 投影上限附近（§8.10），继续改它们不会增加可读的共享内容。

**小 batch / GPU / 增量。** 逐 token 线性映射，\(B=1\) 与 \(B>1\) 语义相同；不引入 batch 统计、不改归一化；两个 matmul 走 GEMM/SDPA 前后均可融合，显存增量 \(O(r(d+D))\)；\(B=0\) 初始化使适配器可加到任意已有 ckpt 并在不训练时逐位退化，支持“先冻结跑对照、再加适配器续训”的增量路径。

**可证伪门禁（预注册草案，未跑）。** 两臂同快照/主机/seed42/B=1/g=4/200 步串行：`ctrl200`（无适配器）vs `tca200`（\(r=16\)、\(B=0\) 初始化、适配器独立 lr=1e-3）。初始化核对：\(tca200\) 第 0 步 eval 读数与 `ctrl200` 逐位一致（验证 T1 的实现，而不是只信代数）。主验收：eval 1024 行 `text→s_avg` cos 相对 ctrl200 **≥ +.05** 且逐行配对 CI 下界 > 0，top1 **≥ +.03**（从 .059 到 ≥.09）；次要：`text→s_i` cos/top1 同向、direct t2i MRR 不退化。G2 健康：文本 token PR/d ≥0.9× ctrl200、图像侧 eval 读数在噪声地板内、EXIT=0/无 NaN、步时 ≤1.3×。停止：Δcos <.03 或 Δtop1 <.02 ⇒ 关闭，不扫 \(r\)/lr；健康失败 ⇒ 关闭；过门 ⇒ 同配方 seed43 确认后才谈默认。

**边界。** Lean 只证代数容量与零初始化恒等，不证优化器能找到该 \(M\)、不证 held-out 可读性提升或下游任务收益；适配器不创造新信息（\(h'\) 仍是 \(h\) 的确定性函数，数据加工不等式），只改变线性可读的几何；connector 的随机性由「p0h 新初始化 + 冻结」推断，未直接读取 c66→p0h 初始化记录；单 ckpt/单 seed/200 步/0.3B，未覆盖更长训练或机器人数据。

**Lean 证据。** `lean-math/LeanMath/Encoder/TextConnectorAdapter.lean`：`zero_init_identity`、`bypass_rank_le`、`bypass_mem_range`、`exists_low_rank_recovery`；`lake build LeanMath.Encoder.TextConnectorAdapter` 通过（18251 jobs，无 `sorry`）。

**首臂结果（2026-12-15 18:13，§8.11；阴性关闭）。** `ctrl200_tca` vs `tca200_r16`（同快照/主机/seed42/200 步；适配器确已训练，online A 范数 2.53、B 1.53）：frontend cos→s_avg **.5783→.5893**、top1 .1074→.1143（旁路确实到达 connector 输出），pre-core +.0105，但 **final .4990→.4982（Δ−.0009，paired CI [−.0063,+.0042]）**、top1 −.0029，eval 文本 PR/d **.0736→.0441（0.60×）**；同臂 total loss 反低 7.4%。⇒ 容量命题不被否定，否定的是「在现有总损失与 head/core 共同训练下，这条线性旁路会自动把共享方向保留到 final」：前端局部增益被下游吸收且健康退化。关闭，不扫 \(r\)/lr/step；若重开必须把「保留到 final」写成独立约束（如冻结 head/core 或 final 侧对齐项）并重新预注册，不能只改 \(r\)。**注入点分析（未预注册）**：connector 损失 .345、head 再损失 .065、core 只损失 .025；把同一旁路改到 pre-core（head 后、core 前，\(B:r\to256\)）可让线性通路直接进入 final Z 的读出（池化线性、之后无可吸收的可训练层），Lean 命题与注入点无关，可直接复用；仍须新预注册与 A/B。

**注入点修正臂（§8.12，已预注册，已跑，阴性关闭）。** 同一零初始化旁路放到 **core 之后、mean 池化之前**，输入源换成冻结塔原始 hidden（\(d=768\)）：

\[
z' = z + W h_{\rm tower},\qquad W\in\mathbb R^{256\times 768},\ W_0=0,
\]

池化为线性 ⇒ \(\mathrm{mean}(z')=\mathrm{mean}(z)+W\,\mathrm{mean}(h_{\rm tower})\)，下游没有可再吸收的可训练层。跑前离线 ceiling 审计（`experiments/.../README.md` §8.12a，ctrl200 特征，不训练）：final 单用 \(.515/.071\)，加塔线性旁路后 held-out \(.914/.477\)（Δcos \(+.399\)，反向 split \(+.389\)）；把岭换成 MLP，final 上 \(.489\) **不高于**岭、塔上 \(.917\) 与岭相同 ⇒ final 的丢失是**信息丢失**而非非线性不可读，且结构上界是 \(.92\) 不是 \(.55\)。因此门禁 \(\Delta\cos\ge+.05\) 远低于上界；若本臂仍阴性，可判读为「现有加权损失没有把这个注入点推向共享内容」（文本侧 `native_pool` 权重 .05，而 `cross_txt`/`recon_txt` 高一个量级），而非容量或上界问题。

**§8.12b 结果（2026-12-15 20:24，阴性关闭）。** `ctrl200_zb` vs `zb200_tower` 同快照/主机/seed42/200 步；有效性：cfg `frontend_z_bypass_source=tower`、\(W\) 范数 \(0\to3.234\)、preflight `PROJ_DIFF 0`、双臂教师 pooler 与冻结塔特征逐位相同、ctrl 复现 §8.11 读数（.4990/.0605）。**门禁未过**：final \(\cos\to s_{\rm avg}\) \(.4990\to.5026\)，\(\Delta=+.0036\)，paired CI \([-.0014,+.0083]\)；\(\Delta\)top1 \(-.0020\)；eval 文本 pooled PR/d \(.0640\to.0453\)（\(0.71\times\)，G2 失败；逐样本 PR/d 反而 \(.0111\to.0188\)，说明 pooled 下降来自样本间共同分量）。**方向读数**：两臂各自岭预测投到同一 \(s_{\rm avg}\) 空间后，\(\Delta\mathrm{pred}\) 范数 \(.45\)（目标范数 \(2.71\) 的 17%），但 \(\cos(\Delta\mathrm{pred},s_{\rm avg})=-.013\) ⇒ 注入通道**可训、也确实改变了 final 读出，但方向与共享坐标正交**。这把瓶颈从接口/容量移到**训练信号**：§8.11 是「有信号、无通道」（增益被 head/core 吸收），§8.12 是「有通道、无信号」（\(W\) 自由但目标不奖励共享方向）。联合假设——塔旁路 + 池化侧共享目标（如 §2.2.132 的 `s_avg` 蒸馏）——是下一个可证伪的单变量臂，须重新预注册。

---

<a id="math-L12800"></a>
<a id="sec-2.2.132"></a>
#### 2.2.132 教师共享子空间的非对称蒸馏（SSD）：文本分支是共享内容的瓶颈（DEV；Gate 0 + Lean 已过；机制已实现；有效 200 步 run 判「平」，本实现关闭）

**动机。** C404 §23/§24 把直接 Z 对齐推到 2.2× 机会（`nce_sm400`，.0533/.0512，p=.005），但只保留教师相对对齐的 ~6%；允许任意 256×256 线性重映射也只有 1.8–2.9× 机会 ⇒ 事后换坐标关闭，缺口在两侧共同分量本身。CFD (9k) 进一步排除了「C42 学习型适配器没拟合」这一解释：完整教师 pooler 的逐样本变化不能从学生 pooled Z 线性读出。本节回答：如果目标是**教师跨模态共享分量**（而不是完整 pooler），学生的哪个分支还有 headroom？

**Gate 0（只读，本机；C436 的 472 条 eval 行，学生训练从未见过；236 fit / 236 eval）。** 输入是 C436 `geo3_c436_ridge400` 的 `pooled_vectors.npz`（学生 `mean_i/mean_t` 与配对教师 pooler `p_i/p_t`，教师 768-d）：
1. 教师岭化 CCA（fit 半、逐侧白化、λ=10 相对）：fit canonical corr top-8 = .777/.704/.629/.590/.575/.539/.504/.494；held-out 均值 k=8/16/32/64 = .720/.621/.484/.346。
2. 学生岭回归到共享坐标（fit 半拟合、eval 半读数、逐样本居中 cos）与 instance top-1（236 候选，chance **.00424**）：

| 读数 | k=8 | k=16 | k=32 | k=64 |
|---|---:|---:|---:|---:|
| 教师 i→t（共享坐标，top1） | .144 | .246 | .364 | .441 |
| 学生 image→s_t（cos） | .586 | .514 | .419 | .331 |
| 学生 image→s_t（top1） | .064 | .136 | **.182** | .229 |
| 学生 text→s_i（cos） | .413 | .305 | .231 | .176 |
| 学生 text→s_i（top1） | .034 | .030 | **.030** | .034 |
| 同模态 image→s_i（top1） | .203 | .547 | .814 | .936 |
| 同模态 text→s_t（top1） | .064 | .119 | .136 | .186 |
| 直接 Z→Z（i2t / t2i） | .0297 / .0169 | — | — | — |
| 打乱拟合 null（image cos） | −.020 | −.012 | −.020 | −.011 |

三条读数：**(i)** 教师共享坐标本身可配对检索（k=32 top1 .364，85× chance），held-out canonical corr 仍 .48 ⇒ 共享子空间不是估计噪声。**(ii)** **图像学生 Z 保留相当一部分共享内容**：image→s_t 在 k=32 的 top1 .182（43× chance，median 5）、cos .419，而直接 i2t 只有 .0297（7×）⇒ 直接 Z→Z 失败不是因为图像 Z 没有共享内容，而是它的度量被私有方向主导。**(iii)** **文本学生 Z 几乎没有逐样本共享内容**：text→s_i 的 top1 .030 与直接 t2i .017 同档、cos .231；连它自己的教师共享坐标 text→s_t top1 也只有 .136。⇒ 文本分支是共享内容的主要瓶颈。这与 (9d)（文本自读 .134 vs 图像 .170）、C436（prehead 文本 PR .739×）、C440（`pool_detach` 把 prehead 文本 PR 恢复到 1.937×）、CFD（text post-cos .17 vs image .5）同向：文本分支在读出健康与内容上都更弱。**边界**：C436 的 472 行与训练行不相交，但仍来自 Flickr train 流；C436 模型是 ridge 读出臂，不是 `nce_sm400`；单 ckpt 族。

**定义（SSD）。** FIFO 存 n 对教师 pooler $(y_i,y_t)$。每 K 步在 fp32/CPU 上解一次岭化 CCA：
$$\Sigma_i=\frac1n\sum (y_i-\mu_i)(y_i-\mu_i)^\top+\lambda I,\quad
C_{it}=\frac1n\sum (y_i-\mu_i)(y_t-\mu_t)^\top,\quad
T=\Sigma_i^{-1/2}C_{it}\Sigma_t^{-1/2}=USV^\top,$$
共享坐标 $s_i=(y_i-\mu_i)\Sigma_i^{-1/2}U_{:k}$、$s_t=(y_t-\mu_t)\Sigma_t^{-1/2}V_{:k}$，锚 $s=\tfrac12(s_i+s_t)$。文本侧闭式适配器
$$W_t=\arg\min_W\|Z_tW-S\|_F^2+\lambda'\|W\|_F^2,$$
$Z_t$ 是 detach 的文本 student pooled 行；损失
$$\mathcal L_{\rm SSD}=1-\frac1{|B|}\sum_{b\in B}\cos(z_{t,b}W_t,s_b),$$
$W_t$ non-trainable、每 K 行重估；梯度只经固定 $W_t$ 回文本 encoder。图像侧第一臂保持不动（锚），交替臂在每个 phase 交换锚/学生（用户的「轮流冻结」）。目标口径有两个实现选项：预注册臂用**平均锚** $s=(s_i+s_t)/2$（两侧噪声估计的均值，C436 k=16 的 held-out 线性可读性 text cos .429/top1 .093）；`paired` 选项让被训练侧对齐教师**对侧**共享坐标（文本→$s_i$、图像→$s_t$；C436 text→s_i .322/.025），与 Gate 0/G1 的 `text→s_i` 读数同口径，留给「G0 过而 G1 平」后的度量对齐臂。文本读出口径诊断（mean/last/max/head-mean/head-max，C436 236/236）显示池化不是瓶颈：各口径 text→s_i cos .286–.326、top1 .025–.030，mean+max 拼接（512-d）也只 +.003 cos。

**命题（Lean `SharedSubspaceDistill`，`lake build LeanMath` 18752 jobs 通过）。**
- **S1 共享子空间只看见共享方向**：$y_i=A_is$、$y_t=A_ts$ ⇒ $C_{it}=A_i(ss^\top)A_t^\top$（`cross_cov_eq`），$\operatorname{rank}C_{it}\le k$（`rank_cross_cov_le`）；若 $w^\top A_i=0$ 则 $w^\top C_{it}=0$（`private_left_null`）。⇒ 教师私有分量不进入 CCA 坐标；SSD 的 target 比完整 pooler 少掉私有/共模维度。
- **S2 适配器不能创造共享内容**：若 $Z_t^\top S=0$ 且 $Z_t^\top Z_t$ 可逆，则正规方程的唯一解是 $W_t=0$（`zero_cross_cov_fit_zero`）；精确拟合 $Z_tW=S$ 要求 $\operatorname{rank}S\le\operatorname{rank}Z_t$（`exact_fit_rank_bound`），$Z_t=S$ 时 $W=I$ 可达（`identity_fit_exact`）。⇒ 文本分支若没有逐样本共享变化或秩不足，闭式适配器只会返回零/欠拟合；**该臂必须训练 encoder，而不是只拟合读出**；文本 prehead PR 必须作为硬门禁（秩下界）。
- **S3 规范不变（内容而非定帧）**：闭式适配器按同一重参数化重拟合时会吸收学生侧可逆帧（CFD (9k)(c) 的 `refit_cancels`）⇒ SSD 是内容机制，不是定帧机制；验收必须用帧修正读数与独立行直接 Z→Z，raw cos 不作门禁。
- **S4 共模/常数目标**：共享坐标按构造居中；常数输出的平均余弦上界是目标均值范数（CFD (9k)(b) 的 `constant_output_bound`），故损失不奖励完全塌缩，但不排除部分塌缩；PR/rank 门禁仍必需。

**有效 run 结果（`ssd_fixed200d1`，total 修复后，200 步、B=1/g=4、w=.05、average 锚）。** G0：首拟合 step 80，`fit_cos=.800`、post 窗口 .2516（≥.25 边际过）。G1（独立 1024 行）：direct Z→Z 的 i2t/t2i MRR Δ −.0006/+.0014（CI 跨 0），教师共享坐标 `text→s_i cos` **−.0099**（|Δ| ≤ .017 噪声地板）、`image→s_t cos` −.0171（到地板）；raw pooled cos .804→.188，centered cos .0092→.0139。但两模态 pooled 均值向量范数仍为 14.45/14.95（ctrl 15.18/15.13），均值向量 cos .814→.195；无 SSD 梯度的 L0202 噪声臂 raw cos 也为 .718，故不能把 raw cos 下降全部归因于 SSD，更不能称为“均值被压零”。G2 训练 token IPR 对应 PR/d 约 1.01×，完整 eval/prehead 对照未知；G3 EXIT=0/无 NaN，步时跨主机/时段不可匹配（原始 ms 比约 1.69×，无同时段 control，不能据此认定 SSD 开销或无开销）。按预注册 seed 规则判「平」，关闭本实现，不调 k/λ/w、不追加 seed。**后续只读复核（2026-12-15，详见 SSD 报告 §8.6–8.7）收窄了 Gate 0 的绝对表述**：n=236 时学生 ridge λ=10 的协议搬到 n=4096 显著过强；固定教师 CCA 基、λ_s=.1 时 ctrl200 的 text→s_i cos/top1/MRR 为 **.424/.0352/.0894**（不是 chance），λ=1/10 为 .387/.0234/.0668 与 .313/.0107/.0412；d1 相对 ctrl 在 λ=.1 仍为 cos −.0088、MRR −.0095，主裁决不变。故“文本分支是相对瓶颈”仍成立（图像→s_t 更强），但“文本几乎没有共享内容/只有 chance”只能限定在 n=236、λ=10 的旧读出。Oracle 直接优化 eval Z 可在 10 步内把 `cos(ZW,s_avg)` 提到 .978、共享空间 top1 到 .997，却只把原生 centered t2i MRR 从 .0086 提到 .0110（100 步 .0142）；k=16–256 与双侧 oracle 也未恢复 raw Z 检索。这说明**非对称 W 的商空间对齐不蕴含原生 Z 度量可比**，不能用共享码 top1 代替共同 Z 验收。目标漂移、no-mask pad 污染、非线性 RBF、adapter λ' 与 CCA 样本量均已做只读排除；剩余待检验假设是每次 refit 重拟合 W 吸收学生表示漂移（`refit_cancels`），以同代码 refit128 vs refit0 A/B 裁决。**该 A/B 已完成并否定冻结方案**：同快照/同主机/同 seed，refit0 只在 step80 拟合一次；相对 refit128，text→s_i cos +.0075–.0086（低于 .017 run-noise 地板）、direct/mutual MRR 仅 +.001–.005 且 top1 仍 0–1/1024，全 eval valid-token PR/d .0765→.0526（**0.687×，G2 失败**），训练 post-cos 末值 .248→.037。故 `refit_cancels` 的代数事实不构成可修复的因果主因；固定 W 与漂移学生失配并可能损害几何，不采纳 refit0、不扫冻结时机。详见 SSD 报告 §8.8。

**机制边界（2026-12-15 09:58 更正，原“损失对均值不敏感/最省力压零均值”表述撤回）。** CCA 目标在 FIFO 拟合行上按列居中（\(\mathbf 1^\top S=0\)），但**逐行**余弦 \(1-\cos(z_bW,s_b)\) 对 \(z_bW\) 的共同平移并不 invariant：平移同时改变点积与行范数；当前 batch 经旧 CCA 均值投影后也不必有零均值。因此不能声称 SSD 损失“对均值不敏感”或“首先必然压掉学生共模”。

无 bias 的**最小二乘适配器**有可精确写出的均值项。令 \(X=X_c+\mathbf1\mu_X^\top\)、\(\mathbf1^\top X_c=0\)、\(\mathbf1^\top S=0\)，则
\[
\|XW-S\|_F^2=\|X_cW-S\|_F^2+n\|\mu_X^\top W\|_F^2,
\]
交叉项因 \(X_c^\top\mathbf1=0\) 与 \(S^\top\mathbf1=0\) 消失；再加入 \(\lambda'\|W\|_F^2\)。所以该 ridge 只额外惩罚**训练输入均值经 \(W\) 的映射** \(\mu_X^\top W\)，并不直接惩罚 encoder 的原始均值 \(\mu_X\)，也不保证每个当前 batch 的 \(z_bW\) 均值为零；训练用的余弦梯度更不等价于该最小二乘分解。

同样，**“加 bias 就保留均值”是错误推论**：若模型为 \(XW+b\)、目标 \(S\) 在拟合集列均值为 0，则无正则截距的最优值是 \(b=-\mu_XW\)，训练输出均值仍为 0；它只是把均值建模从 \(W\) 移到 \(b\)。若后续要保留特定学生均值或共模几何，必须显式定义要保留的统计量（原始 \(\mu_Z\)、当前 batch 均值或教师一阶矩）并加入相应锚/参数化，再另行推导与 Lean 验证。上述代数只解释适配器目标，不证明 SGD 会沿哪一方向下降，也不证明 raw cos 变化的因果来源。

**边界。** CCA 只识别线性共享子空间；共享关系非线性时 SSD 看不见。教师 CCA 是**教师定义**的共享子空间，不是语义真值；k 的选择（预注册 k=16）改变目标秩。文本分支弱可能同时是容量/健康问题（prehead PR、C440 的 `pool_detach`），SSD 不能替代这些修复。适配器可吸收帧，收益必须用 CCA/Procrustes 读数、独立行与直接 Z→Z 共同验收。训练目标作用在**干净输入**的 masked-mean pooled Z 上（`losses.py` 的 `img_tokens/txt_tokens` 来自未掩码在线前向；`img_ctx/txt_ctx` 只进 JEPA/预测），与 Gate 0/G1 的 clean-input 导出同分布；训练内 `ssd_post_cos` 仍只能当 engagement 读数、不能当内容证据。单 seed、单 ckpt 族。

**相邻但不同目标的只读可行性（C444 sharedPCA256，不是 SSD CCA k=16）。** 固定 C436 original256 教师 \(p_i,p_t\) 的无标签 sharedPCA256，并用同 256 行学生 raw pooled Z 拟合 ridge、在 216 unseen rows 评估：教师 q 自身 MRR .859/.862；分模态 \(A_i,A_t\) 预测共同 q 为 **.140/.130**，单个共享 \(A\)（两侧数据项与 \(2\lambda I\)）为 **.094/.084**，原生恒等 Z .028/.028；分模态−共享 paired Δ≈+.046，两侧 CI 约 [+.017,+.076]。这说明 raw Z 含有可泛化到该教师共同坐标的信息，但至少在线性、256 拟合行条件下两侧需要不同适配器；它**不是** SSD 的 CCA16 目标可达性、训练后结果或原生共同 Z 证明，也不支持“共享 A 已足够”。同一 holdout 的探索性四色审计中，分模态预测 acc .236、精确类别轴 p=.625，共享预测 .164/p=.917，原生 Z .182/p=.958；教师 q 为 .455/p=.083。故事例级 held-out MRR 没有伴随可检测的颜色轴语义保留，G1 的检索/帧读数不能替代语义门。原始：C444 `raw/student_rawZ_to_sharedPCA_feasibility.json`、`raw/student_sharedpca_color_probe.json`。

**执行接线边界（2026-12-15）。** 仅把 SSD 写入 `base`/`parts` 或在 `weighted_losses` 中做梯度归因，**不等于它进入训练目标**：首次启动因远端非交互 shell 无 `python3` 而得到空 argv；修正后又发现 `total` 求和漏加 `base["shared_subspace"]`，所以日志中的非零 SSD 数值没有对应参数梯度。两次运行分别标记 `INVALID_MISSING_SSD_ARGV`、`INVALID_NOT_IN_TOTAL`，不得用于 G0/G1。修复后 total 中只加一次该项，默认关闭时仍是连接零；CPU 冒烟必须断言 \(\partial\mathrm{total}/\partial\mathcal L_{\rm SSD}=w_{\rm SSD}=.05\)，而不能只检查 `parts` 有键或 total 有限。该断言是实现正确性检查，不是新数学命题、收敛证明或训练收益证据。

**预注册（历史执行方案；首个有效结果见本段末 `ssd_fixed200d1`）。** 两臂、各 200 步、B=1/g=4、同 init/seed/主机：`ctrl200` = C432 control100 配方（learned 适配器、`native_pool_distill/residual=.05`）延长到 200 步；`ssd_t200` = 同配方 + 文本侧 SSD（k=16、FIFO 512 对、warmup 320 行、refit 128 行、λ=10、λ'=1e-2 相对、w=.05）。两臂都取 `native_pool_text_last_nomask=1`：Gate 0 的教师 `p_t` 是 C436 的 no-mask 末位 pooler（C401 A8：no-mask pooled i2t/t2i MRR .8695/.8340 vs valid-mask .1177/.1033），CCA 目标必须同口径；SSD 运行时优先 `text_last_nomask`、缺失时回退 valid-mask。实现落点：`model/optin/shared_subspace_distill.py`（`TeacherSharedSubspace`，FIFO 三行表 + fp64 CPU 岭化 CCA/eigh/SVD + 学生侧闭式适配器）、`--shared-subspace-distill-*`（默认关闭、关闭时逐位旧路径；目标口径 `average`（预注册）|`paired`）、诊断 `ssd_{fitted,fit_rows,fit_cos,post_cos,canon_corr_top}`。本机冒烟：合成共享潜变量 held-out `cos(zW,s)=.735`（打乱 .396）、`ZᵀS=0` 时 `fit_cos=0`、秩 2 学生 Z 的适配器秩 2、state_dict 往返、未拟合连接零、tiny 模型 12 步 `forward_losses` 首拟合于第 8 行且梯度有限。**接线门禁（事故后新增）**：SSD 曾被写入 `base`/`parts` 却漏加进 `total`，日志有数值但 encoder 梯度为零；现在冒烟必须断言 `∂total/∂L_SSD = w`（权重恰出现一次），否则不得启动训练。首轮 200 步 `ssd_t200`（L0202）因此判 `INVALID_NOT_IN_TOTAL`，其 G0/G1 数字不得用作 SSD 有效或无效的证据。
- **G0 拟合**：第 80 步首拟合后 `ssd_fit_cos≥.6`，且 post-fit 当前 batch 的 text→s cos（自 fit 后 16 步起）≥.25；只到 .1–.2 ⇒ 文本 Z 的逐样本共享内容不足，臂作废。
- **G1 内容**：C436 式独立行上，直接 t2i top1 相对 `ctrl200` ≥ +50%（或 frame-corrected 词 AP ≥0）；i2t 不退化。
- **G2 健康**：文本 prehead PR ≥0.9× `ctrl200`、text `PR/d` ≥0.8×；token util 不退化。**执行口径补充（2026-12-15）**：prehead 主读数必须覆盖完整 eval 行（可用一阶/二阶矩累积，不受 `prehead_stats` 前 32 行与 `pr_over_d(max_rows=8192)` 截断限制），同时保留前 32 行以便与旧日志比较；只有 32 行 hook 时不得宣布全窗口 G2 通过。若实际 run 未保存全窗口统计且 ckpt 已删，只能标 G2 未知，不能用输出 token PR 替代。
- **G3 训练**：EXIT=0、无 NaN、步时 ≤1.3×。

停止规则：G0 不过 ⇒ 关闭 SSD；G0 过而 G1 平 ⇒ 共享内容在文本侧存在但读出/优化不可达，回到容量/健康修复（C440 `pool_detach` 路线），不再调 k/λ/w。

**运行有效性更正（2026-12-15 08:03；09:20 证据链再更正）。** L0202 虽完成 200 步并导出特征，但启动于 07:40，实际加载的 `training/losses.py` 是 **`e470d25a…`**；该版本的 `total` 漏加 `base["shared_subspace"]`，故该臂仍是 **INVALID_NOT_IN_TOTAL**：step80 的 `fit_cos≈.804`、post-cos、direct Z 与 shared-top1 都不能作为 SSD 梯度训练后的 G0/G1 证据，也不能据此宣布 SSD 阴性。早先引用的 `5c7a3f3c…` 是 07:51 已加入 total 后的源码；对应 SHA 文件在运行后被重新生成，不能证明启动时内容。保留的 07:13 pyc 与“从 `5c7a3f3c…` 删除 total 行重建”的源码编译结果逐字节一致，完成了运行时版本核验。ctrl200（w=0）不受该漏加项影响；有效 treatment 仍需在修复后以全新 TAG/LOGDIR 重跑，并先断言实际 argv 与 \(\partial\mathrm{total}/\partial\mathcal L_{\rm SSD}=.05\)。详见 SSD 报告 §7.1–7.2 与 `raw/invalid_not_in_total_attempt/RUNTIME_HASH_CORRECTION.json`。

**首个有效 treatment 与裁决（`ssd_fixed200d1`，2026-12-15 09:18–09:37，200 步，B=1/g=4，seed42）。** 运行时 SHA/argv/cfg 与 total 梯度冒烟均有效。G0 仅贴线通过：step80 首拟合 `fit_cos=.800`，拟合后 16–32 步 `post_cos` 均值 **.2516**（门限 .25），末值 .2414；`fit_cos` 末值 .705 是拟合行内读数。G1 不支持机制假设：1024 eval 行上 `text→s_i` cos .2992→.2893（Δ−.0099，配对 CI [−.0136,−.0060]），`image→s_t` .5639→.5468（Δ−.0171，CI [−.0216,−.0124]）；direct eval-centered t2i MRR .00858→.00996（Δ+.00138，CI 跨 0），i2t MRR .01098→.01041（CI 跨 0），raw/fit-centered 同样没有实质改善。t2i top1 从 1/1024 到 2/1024 的计数变化不满足稳定检索证据，也不触发“+50%”字面阈值的阳性解释。按预注册停止规则，**关闭本 SSD 配方的 k/λ/w/target 扫描与 seed43 追加**。边界：只否定“该教师 CCA 平均锚 + 该闭式适配器 + 该文本 pooled Z + 200 步”的干预，不否定教师共享坐标本身的可读性，也不证明其他目标、 paired 锚、更长训练或文本健康修复后的 SSD 都无效。训练 token IPR 对应 PR 比值约 1.01，文本代理未恶化；完整 eval/prehead G2 因 ctrl 未保存 token 而未知；步时约为 ctrl 末 50 步的 1.69×，G3 未过，且尚未完成同时段性能归因。详见 SSD 报告 §8。

---

<a id="sec-3.19.8.20"></a>
#### 3.19.8.20 DC 成对中点残差：AC 不变量、事后配对信号与停止实施（S25，DEV，未实现训练）

**问题。** C440 切断 pooled NCE 到 encoder 的梯度后 token 健康改善，但原生 pooled Z 的跨模态检索仍接近机会；C431 的 frontend 信息保留较多。一个自然猜想是：**不再用 DC 目标重塑整个 encoder，而只在最终 Z 上添加逐样本 DC 残差**。本节区分该操作的严格代数性质、事后线性可读性与训练/decoder 有效性。

**定义。** 对模态 \(m\) 的一条样本，固定 base token \(z_{m,j}\in\mathbb R^d\)，有效位置集合 \(J_m\)，均值 \(\bar z_m=|J_m|^{-1}\sum_{j\in J_m}z_{m,j}\)，AC 分量 \(a_{m,j}=z_{m,j}-\bar z_m\)。加同一向量 \(r_m\) 后 \(z'_{m,j}=z_{m,j}+r_m\)。对配对两侧定义理想半差值
\[
r_i=\tfrac12(\bar z_t-\bar z_i),\qquad r_t=\tfrac12(\bar z_i-\bar z_t).
\tag{8.20-S25a}
\]
这里使用 pooled DC，而不是每个 token 各自预测不同位移。

**D1（均值平移与 AC 不变；Lean `meanZ_add_const` / `ac_add_const`）。**
\[
\overline{z_m+r_m}=\bar z_m+r_m,\qquad
z'_{m,j}-\overline{z'_m}=z_{m,j}-\bar z_m.
\tag{8.20-S25b}
\]
因此在 **base Z 固定、所有有效位置加同一 \(r_m\)** 时，AC 逐位置不变；无效/pad 位置不参与均值。若 \(r_m=0\)，输出逐值不变。

**D2（理想中点；Lean `image_plus_half_diff` / `text_plus_half_diff` / `midpoint_eq_of_ideal`）。**
\[
\bar z_i+r_i=\bar z_t+r_t=\tfrac12(\bar z_i+\bar z_t),\qquad r_i=-r_t.
\tag{8.20-S25c}
\]
**D3（中点一致弱于原 Z 相同；Lean `half_diff_zero_iff`）。** 若 \(\bar z_i=\bar z_t\)，则 \(r_i=r_t=0\)；但中点相同本身不推出 \(\bar z_i=\bar z_t\)。所以不能把“中点残差可拟合”写成“原生 Z 已恒等对齐”，也不能把该目标说成恢复了被平均掉的 token/实例信息。

**梯度边界（不可由 D1 越过）。** D1 只是固定前向张量的恒等式。若 \(r_m=R_\theta(h_m)\) 且 \(h_m\) 不 stop-grad，则损失仍经 \(R_\theta(h_m)\) 改变 base frontend/proj/head，训练后的 AC 可以变化。只有 (i) 离线拟合后固定 \(R\)，或 (ii) 对生成 \(r_m\) 的 base 输入 stop-grad、且只训练独立适配器参数，才能把“base AC 不受该适配器梯度影响”作为实现性质；即便如此，decoder/core 对修改后 Z 的梯度是否再回传 base，也必须单独切断或核算。本节未实现这些接线，未验证 autograd、checkpoint、B=1 更新或 decoder 梯度。

**小 batch / 代价（若未来实现）。** 每样本只产生一个 \(d\) 维 DC 向量，适配器若从 \(H\) 维 pooled \(h\) 线性映射则每侧约 \(Hd\) 次乘加，随后对 \(L_m\) 个位置做 \(L_md\) 次加法；无跨样本均值/方差统计，严格 B=1 可定义，GPU 上是 GEMM/broadcast add。若采用配对 FIFO 闭式 ridge，则与其他交叉协方差/回归一样受 \(n\)、正则化和陈旧性约束，不能宣称 B=1 可估出满秩 \(H\times d\) 映射；resume 必须保存/重建拟合窗口。三档只改变 \(H,d,L\)，无需专用 kernel。

**只读证据 1：p0h train4096→eval512。** 用本模态 final/frontend pooled 特征、λ=10 ridge 预测 (S25a)，再把预测加到 base 每个 token 的 pooled 表示上（离线只评估均值，未构造完整 token 序列）。全目标拟合 \(R^2\) 被巨大的模态间均值差主导（final .924/.941）；去掉固定训练目标均值与预测训练均值后，eval 残差 \(R^2\) 降为 final **.478/.570**、frontend **.430/.554**，cos .66–.74。故不得把 .92/.94 解释成实例恢复。

同一 512 候选检索（冻结训练输出中心；raw 见原始 JSON）：

| 映射 | i2t / t2i MRR |
|---|---:|
| identity Z | .0149 / .0152 |
| final 半中点残差 | .0593 / .0503 |
| frontend 半中点残差 | **.0828 / .0833** |
| frontend 全差值（\(2r\)） | .0153 / .0165 |
| frontend 直接跨模态替换 | .0135 / .0121 |
| frontend 仅自身 \(-\tfrac12 z_m\) 分量 | .0145 / .0161 |
| frontend 仅对方 \(+\tfrac12 z_{m'}\) 分量 | .0599 / .0659 |

frontend 半中点相对 identity 的 paired row bootstrap ΔMRR 为 **+.0679/+ .0680**，95% CI 约 [+.051,+.086] / [+.051,+.086]（4000 次，seed459）。全差值与直接替换变差说明不是“位移越大越好”；own-only 几乎无增益，cross-only 有一部分，完整中点最强。但这些都是固定缓存的事后映射，row CI 不含训练 seed/split 不确定性。

**只读证据 2：C436 original256 fit→holdout216。** 为避免只在同一 p0h 缓存上观察，使用 C436 step400 的原生 pooled Z，仅在 original256 上拟合：

| 映射 | raw i2t/t2i | 冻结训练中心 i2t/t2i |
|---|---:|---:|
| identity | .0281 / .0282 | .0345 / .0338 |
| 半中点残差 | **.0816 / .0780** | **.1037 / .0812** |
| 仅 cross 分量 | .0598 / .0631 | .0950 / .0778 |
| 仅 own 分量 | .0288 / .0243 | .0331 / .0332 |

半中点−identity 的冻结中心 ΔMRR 为 **+.0692/+ .0475**，95% CI 分别 [+.0376,+.1024]、[+.0204,+.0756]。进一步在拟合时只打乱对方目标行、保留 own 项：两个全局置换 seed 的冻结中心为 .0274–.0381 / .0242–.0431，两个同长度层内置换为 .0430–.0456 / .0268–.0410，均低于真实配对的 .1037/.0812。故增益含有**配对目标信息**，不能全归为边际共模或长度；但仍未控制场景/实体/近重复图，且打乱次数很少，不能当精确零分布。

**为何停止在实施之前。**
1. C436 已报告普通直接 \(Z_i\!\to\!Z_t\) ridge（λ=10）holdout .0722/.0939、Procrustes .0978/.0813；中点残差的 .1037/.0812 基本处于同一量级，并未证明优于更简单的直接跨模态映射，也不是新的信息来源。
2. 所有数字都是**事后外部线性映射 +  pooled 检索**；没有把 \(r_m\) 加到真实完整 token 序列后交给 decoder，没有 own−donor/zero-source CE，也没有生成或语义证据。因此不能声称 decoder 会使用该 DC 信息。
3. 适配器的在线学习、FIFO 配对新鲜度、resume、联合梯度与 B=1/g=4 稳定性均未验证；D1–D3 不覆盖这些。
4. 当前 eval 窗口被多轮评估，C436 holdout 也不是按 scene/感知哈希隔离的全新数据集。要重开，必须使用未参与拟合/选点的新窗口，并与直接跨模态 ridge/Procrustes 同协议比较，增加 decoder 反事实和全窗口健康门。

**裁决：不新增生产模块、不启动训练、不扫 λ/α。** 保留本节作为“AC 不变 DC 平移”的严格边界和只读负/混合结果；若未来有独立证据表明 decoder 需要可移动的 pooled DC，再作为新预注册机制重开，而不是把上述 MRR 当作已验证对齐。

**Lean 证据。** [`DCMidpointResidual.lean`](../lean-math/LeanMath/Encoder/DCMidpointResidual.lean) 的 `meanZ_add_const`、`ac_add_const`、`image_plus_half_diff`、`text_plus_half_diff`、`half_diffs_neg`、`midpoint_eq_of_ideal`、`half_diff_zero_iff` 已通过 `lake env lean`，并登记到 `LeanMath.lean`。只覆盖有限实向量加法/数乘；不覆盖均值 mask 的真实 autograd、优化、泛化、语义、decoder 或 GPU 收益。

原始：C431 `raw/p0h_dc_pair_residual.json`、`p0h_dc_pair_residual_controls.json`、`p0h_dc_variants_audit.json`、`p0h_dc_own_cross_decomp.json`；C436 `raw/dc_midpoint_residual_holdout.json`、`dc_midpoint_shuffled_fit_control.json`。一次性计算脚本在 `/tmp/c431_dc_*.py`、`/tmp/c436_dc_*.py`，按仓库规则不入 `dev/`。

---

<a id="math-L12100"></a>
<a id="sec-2.2.120"></a>
#### 2.2.120 memory-bank 距离矩阵匹配：二阶关系目标的可证边界（DEV，Lean R1–R7 已过；G1 阴性停止，未实现）

**证据起点（C394 只读审计，2026-12-14）。** 对象为本地只读 `p0h_s400`（$d=256$、depth 24、hybrid）与固定 `eval_fixed_512`。reader 审计 16 行；pooled / manifold 审计 512 行；未训练、未改默认。

| 量 | source token | reader 输出 | decoder 输出 |
|---|---:|---:|---:|
| `PR/d` | .0408 | .00628 | .0106 |
| `PR/rank_cap` | .0410 | .0920 | .158 |
| `rank99` | 73.0 | 8.38 | 4.31 |
| `top1_energy` | .251 | .775 | .432 |

reader 的 `rank99/(n_q-1)=.467`（$n_q=19.06$），注意力 `entropy/log S=.9919`、有效支撑 244.9/256、最大权重 .0081、top-8 质量 .0567；`source→reader` RSA Pearson .0507、配对检索 top1=0（机会 .0667）；`source→decoder` RSA −.088。**reader 的带宽瓶颈成立**：query 预算小、近均匀注意力、输出低秩、实例关系近零；绝对 `PR/d` 的下降同时受 $n_q$ 限制（按 `rank_cap` 归一化 reader .0920 vs source .0410），所以准确说法是“预算小且未用满”，不是“频谱更塌”。decoder 的 `PR/d` 略升但 `rank99` 降到 4.31、RSA 为负，未恢复关系。

pooled 几何：image `PR/d=.0717`、`rank99=106`、`top1=.169`、均值能量占比 .900；text `.0557/138/.235`。图文 pooled RSA .0612、配对检索 top1=0。向 `trace/d·I` 收缩 $\lambda=0/.05/.1/.2/.4$ 时 image `PR/d` 从 .0717 升到 .1767、`rank99` 从 106 升到 250 ⇒ **尾部秩对口径敏感，单点 PR/尾部不能当几何事实**。manifold 三量（caption 词存在性弱标签，40 类）：image 类内 `dim_pr=12.06`、半径/行范数 .297、类均值 $|\mathrm{corr}|=.284$、held-out ridge macro AUC .618；text 对应 8.93/.307/.327/.715。恒等映射的关系预检：$\mathcal L_{\rm rel}=.0876$、距离矩阵 Pearson .0612、$D^I$ 均值/标准差 1.001/.217、$D^T$ .999/.225 ⇒ 尺度相近、方差相近，缺口是**关系不对齐**，不是常数距离或尺度差。

**问题。** §2.2.108 已测到一阶（中心化/均值）读出可改善约 6.5×，但类均值 Gram 的二阶 RSA 只有 1.03×；§2.2.119 / O6–O7 又证明正交桥、中心化等等距后处理保内积，**不可能**改变 RSA。因此需要一个直接作用在二阶关系上的训练信号，且必须在 $B=1$、单卡、小显存下可估。C394 预注册的 memory-bank 距离矩阵匹配（MBRM）就是候选。

**定义。** 取 paired FIFO bank
$$
\mathcal B=\{(\bar z_i^I,\bar z_i^T)\}_{i=1}^{K},\qquad
\bar z_i^m=\frac{z_i^m-\mu_{\rm hist}^m}{\|z_i^m-\mu_{\rm hist}^m\|},
$$
其中 $\mu_{\rm hist}^m$ 只由历史行估计并 stop-grad；$K=64$。两模态分别构造
$$
D^m_{ij}=1-\langle \bar z_i^m,\bar z_j^m\rangle,\qquad i\ne j,
$$
并定义未归一化与归一化关系损失
$$
L_{\rm raw}=\sum_{i\ne j}(D^I_{ij}-D^T_{ij})^2,\qquad
\mathcal L_{\rm rel}=\frac{L_{\rm raw}}
{\operatorname{sg}\!\left(\tfrac12\sum_{i\ne j}\big[(D^I_{ij})^2+(D^T_{ij})^2\big]\right)+\epsilon}.
$$
分母是 stop-grad 的正标量，只改变梯度尺度，不改变零集与单调方向。$B=1$ 时 bank 中 $K-1$ 行是 detach 的历史，当前 pair 是唯一 online 行；当前样本与历史形成 $2(K-1)$ 个有序关系约束。

**R1（非负；Lean `relLoss_nonneg`）。** $L_{\rm raw}\ge0$，故 $\mathcal L_{\rm rel}\ge0$（分母为正）。证明是平方和非负求和。

**R2（零损失刻画；Lean `relLoss_eq_zero_iff`）。** $L_{\rm raw}=0\iff$ 对所有 $i\ne j$ 有 $D^I_{ij}=D^T_{ij}$。证明：非负项之和为零 ⇒ 每项为零 ⇒ 平方为零 ⇒ 差为零。**它只刻画观测到的 off-diagonal 距离，不刻画逐点对应、语义或绝对坐标。**

**R3（等距不变；Lean `cosDist_isometry` / `relLoss_image_isometry`）。** 对同一模态的任意线性等距 $R$（保内积/范数），$\cos(Rx,Ry)=\cos(x,y)$，故该模态距离矩阵不变、$L_{\rm raw}$ 不变。**这是限制而不是优点**：若两模态的差异只是一个正交帧/旋转，$D^I=D^T$、$\mathcal L_{\rm rel}=0$，MBRM 既看不见也修不了它；§2.2.119 的规范缺口不由本节解决。MBRM 只能作用于**非等距**的关系差异；G1 必须先确认 $D^I\ne D^T$。

**R4（常数距离塌缩 witness；Lean `relLoss_const_same`）。** 若两模态距离矩阵同为常数 $c$（$D^I_{ij}=D^T_{ij}=c$ 对所有 $i\ne j$），则 $L_{\rm raw}=0$，与内容无关。注意：若 $c_I\ne c_T$，则 $L=N(c_I-c_T)^2>0$，所以 witness 必须是**同一常数**。因此 $\mathcal L_{\rm rel}$ 单独**不是**反塌缩项；它必须与现有 spectral/variance 项和 G2c 联合判读。

**R5（单条目更新与严格下降；Lean `relLoss_bump` / `relLoss_bump_lt`）。** 只把 $D^I_{ij}$ 增加 $\delta$（$i\ne j$）：
$$
L_{\rm raw}(D^I+\delta e_{ij},D^T)
=L_{\rm raw}(D^I,D^T)+2\delta\,(D^I_{ij}-D^T_{ij})+\delta^2.
$$
若 $D^I_{ij}\ne D^T_{ij}$，取 $\delta=-(D^I_{ij}-D^T_{ij})$ 得到严格下降。对 $B=1$ 的当前 pair，历史 detach 时有
$$
\nabla_{z_t^I}L_{\rm raw}
=4\sum_{j\ne t}(D^I_{tj}-D^T_{tj})\,\nabla_{z_t^I}D^I_{tj},
$$
（对称项 $(t,j)$ 与 $(j,t)$ 合并；归一化损失再除以正分母），文本侧同理。**Lean 只形式化到距离条目与离散更新；从条目到 $z$ 的链式法则、余弦距离在非零向量处的非退化性、以及 softmax/注意力 Jacobian 不在 Lean 中**。因此 R5 是“梯度的代数核心”，不是“任意编码器参数必收到非零梯度”的证明。

**R6（同时置换不变；Lean `relLoss_perm`）。** 对 bank 索引做同一置换 $\pi$，两模态距离矩阵同时重排，$L_{\rm raw}$ 不变。含义：MBRM 是**关系目标**，不含绝对坐标/行身份；bank 的配对关系是唯一锚，置换只是重新标号。它也因此不会单独定帧（与 R3 一致）。

**R7（有界漂移界；Lean `sq_diff_perturb` / `relLoss_perturb_bound`）。** 设历史距离逐项漂移至多 $\epsilon$，原失配逐项不超过 $M=\max_{i\ne j}|D^I_{ij}-D^T_{ij}|$。对单项，
$$
\big|(a'-b')^2-(a-b)^2\big|\le 4\epsilon(M+\epsilon),
$$
从而
$$
|L_{\rm raw}'-L_{\rm raw}|
\le K^2\cdot 4\epsilon(M+\epsilon).
$$
归一化损失按同一正分母缩放。**这是有限步/有界漂移的 Lipschitz 型界，不是随机过程、不是无偏估计、也不是全局收敛**；它只说明 bank 陈旧会把损失地板抬高约这个量级。

**B=1 可估性与代价。** $K=64$、$d=256$：bank 显存约 $64\times256\times2\times4$ B = 128 KB；距离矩阵 $64\times64$，每步 $O(K^2d)\approx4$M 乘加，$B=1$ 可跑，无新增 kernel。当前 pair 的梯度只落在历史行张成的子空间，$\operatorname{rank}\le K-1=63<d$；若历史退化/共线，梯度秩更低。$K$ 个 bank 行不是独立样本，有效样本数小于 $K$；这是“B=1 可用”与“统计充分”的区别。

**与一阶/二阶的关系。** 一阶（中心化/偏置）是平移/接口修正，二阶（RSA）是距离关系；O6/O7 封死了用等距后处理改二阶。MBRM 直接最小化 $D^I$ 与 $D^T$ 的逐项差，目标对象就是二阶关系；但它对共享等距（R3）和同时置换（R6）不变，因此**不替代**帧对齐、也不替代逐点/语义目标。它最多把“非等距的关系不一致”压低，不能保证 instance 对应、语义正确或 decoder 可消费。

**候选实现（未实现）。** bank 存 paired pooled Z（`image_final_mean` / `text_final_mean` 的 masked mean，L2 归一化），FIFO $K=64$，历史全 detach；去均值只用历史统计并 stop-grad；损失在 warmup 20 步后以 $\lambda=0.05$ 加入；分母 stop-grad；bank 随 checkpoint 保存/恢复。**只覆盖 pooled Z**；token 级关系（$K\times L\times L$）成本高，暂不做。GPU 路径是两次 $K\times K$ 余弦 + 平方差，`torch.compile` 可融合，符合三档同构；不引入量化/离散码本，$Z$ 仍连续。

**可检验预测与停止规则（预注册详见 `experiments/2026-12-14_c394-memory-bank-relational/`）。**
- G1：冻结 p0h 特征上，rank-32 线性映射在 held-out 把 $\mathcal L_{\rm rel}$ 降 $\ge10\%$ 且不损配对检索 MRR；若恒等 $\mathcal L_{\rm rel}\approx0$（只剩旋转缺口），停止。
- G2a：paired retrieval MRR $+0.01$ 或 top1 $+5$pp，CI 排除 0；G2b：image-text RSA $+0.05$，CI 排除 0。
- G2c：token `PR/d` $\ge0.8\times$ control、均值能量占比 $\le1.05\times$ control；G2d：source-necessary cloze 的 own−shuffled CE 不比 control 差 $>0.05$ nat；G2e：held-out $\mathcal L_{\rm rel}$ 下降且不是常数距离/陈旧 bank 造成。
- 若 $\mathcal L_{\rm rel}$ 降而 RSA/检索不升，判为“可优化但不对应实例关系”，停止；若 `PR/d` 或源敏感性退化，判为以塌缩换关系分数，停止。不扫 $\lambda/K/$warmup/步数。

**G1 实测（2026-12-14，阴性，停止）。** 冻结 p0h eval512 的 `image_final_mean`/`text_final_mean`，$W=I+UV^\top$（$U,V\in\mathbb R^{256\times32}$，$U=0$、$V$ 小随机 ⇒ 起点 identity，更新秩 $\le32$），Adam 200 步、lr $10^{-3}$、wd $10^{-3}$；主协议 50/50，另有 5 折复核。主协议：$\mathcal L_{\rm rel}$ 从 .09482 降到 .06192（**−34.70%**，bootstrap Δ CI [.0254,.0404]）；但 paired retrieval MRR 从 .03132 降到 .02524（**−.00607**，CI [−.0167,+.0050]）、top1 .0078→0；RSA .0544→.1410（+.0865）；$D_T/D_I$ std 比 .722（距离方差收缩 28%）。5 折：$\mathcal L_{\rm rel}$ 降幅 .339（5/5 过 10%）、MRR 变化 −.0032（仅 2/5 不低）、RSA +.072、std 比 .658。**关键诊断**：把 $D_T$ 换成常数（mean-only）时 $\mathcal L_{\rm rel}$ 比 identity 低 **49.81%**，高于 learned map 的 34.70%；把 $D_T$ 的均值/标准差对齐到 $D_I$ 后 learned map 的降幅只剩 15.91%。因此当前 $D_T$ 的方差在 MSE 意义下主要是噪声，$\mathcal L_{\rm rel}$ **单独是塌缩兼容的**（R4 的实测版）；rank-32 映射主要在做距离方差收缩/一个方向的强烈拉伸（top-8 奇异值 5.10/.60/.47/.41/.36/.29/.17/.14）。按 G1b/停止规则**不进入 G2**；下一步不是调参，而是先修 reader 带宽/高秩接口，或给关系目标加显式方差/判别守卫后重新预注册。

**边界（诚实）。** (1) 只证有限代数 R1–R7；不证训练可达、收敛、泛化或下游收益。(2) R3/R6 是硬不变性：MBRM 不能修帧/旋转，也不识别绝对坐标；若缺口主要是规范旋转（§2.2.119），它应失败或无效，这是可预见的负结果。(3) R4 说明常数距离解存在，$\mathcal L_{\rm rel}$ 单独不是反塌缩项。(4) bank 行陈旧，R7 只给界；$B=1$ 的 $K$ 行不独立。(5) 只覆盖 pooled Z，不覆盖 token 级对应、decoder、生成或语义。(6) 证据是 p0h 单 ckpt、16/512 行只读审计；reader 带宽瓶颈是独立问题，不由本节修复。

**Lean。** `lean-math/LeanMath/Encoder/RelationalMatch.lean`：R1 `relLoss_nonneg`、R2 `relLoss_eq_zero_iff`、R3 `cosDist_isometry` / `relLoss_image_isometry`、R4 `relLoss_const_same`、R5 `relLoss_bump` / `relLoss_bump_lt`、R6 `relLoss_perm`、R7 `sq_diff_perturb` / `relLoss_perturb_bound`；`lake build` 18702 jobs 通过，无 `sorry`/`axiom`。未实现训练损失、未接线、未训练。

---

<a id="sec-2.2.119.5"></a>
#### 2.2.119.5 支撑集限制：把「文本是有损压缩」下沉到 token 级（DEV；Phase 0 阴性；Lean `SupportRestriction` 已过）

**动机与 Phase 0 读数。** §2.2.119.4 把「文本是有损压缩 ⇒ 文本对应 Z 的一个区域」形式化为 pooled 锥；它约束的是**角度**，没有规定哪些图像 token 进入 pooled 向量。2026-12-15 的只读 Phase 0（`experiments/2026-12-15_focus-support-phase0/report.md`）用冻结 SigLIP2 pooler 的 probe→patch attention 作为 focus selector，在 p0h_s400 前 256 行（256 张唯一图）上做帧修正词读数：连续 top-25% 的 Procrustes AP **.2582**，同尺寸随机 **.2728/.2776/.2735**（Δ −.015…−.019，一个 seed 的 95% CI 排除 0）；软 attention 加权 **.2587** vs `all` **.2784**（Δ −.0198，CI [−.0365,−.0054]）。4×4 分格 top-k 控制覆盖后 strat25% **.2783**，与随机 .2728/.2776/.2735 的 Δ 全跨 0，但比连续 top25% 高 **+.0201**（CI [−.0014,+.0451]）。⇒ 连续 focus 的负结果主要是**覆盖惩罚**；修掉覆盖后，教师 attention 排序与随机没有可检测差异。该 selector 不是 caption-conditioned（它是主体显著性），而 eval 半区通过的 13 个词主要是颜色/衣物/场景，selector 与词表支撑不匹配。因此本节结论只覆盖「教师 pooler attention 这个 selector」，不覆盖 caption-conditioned selector；phrase-box 臂因远端数据主机未跑。**Phase 0b（caption-conditioned，2026-12-15）**：改用学生自身 token Z 的逐词 text-token cosine（`maxword`/`meanword`/`caption`，raw 与 frame 两版）做 selector，raw maxword top-25% 的 Procrustes **.2712** vs 同尺寸随机 **.2728/.2776/.2735**，frame 版 **.2631–.2741**，所有 Procrustes Δ 的 95% CI 全跨 0；补集 .2747/.2719 也不更低。该 selector 依赖学生自身（弱）token 对应，属于循环读数，不能替代独立 grounding selector（phrase-box / 预训练 grounding）；exact `txt_from_img` reader attention 因本机 OOM 未跑（C204 已测到近均匀）。

**对象。** 图像 token 集 $I$，focus 支撑 $S\subseteq I$，补集 $B=I\setminus S$，$k=|S|$，$m=|B|$，$n=k+m$。池化
$$
\bar z_S=\frac1k\sum_{i\in S}z_i,\qquad
\bar z_I=\frac1n\sum_{i\in I}z_i.
$$
支撑限制目标 $\mathcal L_S=\frac1k\sum_{i\in S}\ell(f(t),z_i)$（或 $\ell(f(t),\bar z_S)$），全图目标 $\mathcal L_I=\frac1n\sum_{i\in I}\ell(f(t),z_i)$。mask 可以是硬的 $m_i\in\{0,1\}$、软的 $m_i\in[0,1]$（教师 attention）或 top-k；以下只讨论有限和的代数，不指定 selector。

**S1 池化偏差的 Jensen 上界（Lean `norm_mean_sq_le_mean_norm_sq`）。** 对任意有限非空 $S$ 与 $z_i$，
$$
\left\|\frac1k\sum_{i\in S}z_i\right\|^2\le\frac1k\sum_{i\in S}\|z_i\|^2.
$$
若 $z_i=\mu(t)+\epsilon_i$，则池化偏差 $\bar\epsilon_S=\frac1k\sum_{i\in S}\epsilon_i$ 的平方范数不超过逐 token 偏差平方的均值；$k$ 固定时，逐 token 条件偏差更小的支撑给出更小的上界。**这不是说 focus 一定更好**：上界只说明「选低偏差 token」有潜在收益，selector 必须真的与条件偏差相关；Phase 0 的教师 attention 不满足这一点。

**S2 支撑交换（Lean `swap_noise_sum_le`）。** 若 $i\in S$、$j\notin S$、$n_j\le n_i$（逐 token 偏差平方），则把 $i$ 换成 $j$ 不增大 $\sum_{i\in S}n_i$。因此「固定 $k$ 的最优支撑 = $k$ 个最小条件偏差 token」是有限交换版本的直接推论。**边界**：条件偏差 $n_i=\mathbb E[\|z_i-\mu(t)\|^2\mid t]$ 依赖文本，不能仅由图像侧观测；用教师 attention 或图像显著性估计它，等价于假设「视觉显著 ⇒ 低条件偏差」，Phase 0 正是对这个假设的否证。

**S3 共享 softmax 的稀释（Lean `dilution_error_eq` / `dilution_ne_of_pos`）。** 设 focus-only 与 periphery-only 的注意力输出为 $o_S,o_B$，periphery 质量 $\pi_B=\frac{\sum_{j\in B}e^{q\cdot k_j}}{\sum_{i\in S\cup B}e^{q\cdot k_i}}\in[0,1]$，则
$$
o_{S\cup B}=(1-\pi_B)o_S+\pi_B o_B,\qquad
\|o_{S\cup B}-o_S\|=\pi_B\|o_B-o_S\|.
$$
只要 $\pi_B\ne0$ 且 $o_B\ne o_S$，联合输出就不等于 focus-only。⇒ 仅调温度/加 bias 不能把「共享 K/V 的整图 attention」变成「focus-only」；要实现后者必须硬 mask、分离 K/V，或让 $o_B=o_S$（退化巧合）。这是 MPEG-Diffusion Proposition 1 在本仓的对应物：1 个 pooled/低分辨率 token 无法等价替代 $n$ 个 focus token 的注意力效应。

**S4 全图目标已包含 focus 项（Lean `full_mean_convex`）。** 对任意逐 token 损失 $\ell_i$，
$$
\frac1n\sum_{i\in I}\ell_i=\frac{k}{n}\cdot\frac1k\sum_{i\in S}\ell_i+\frac{m}{n}\cdot\frac1m\sum_{i\in B}\ell_i.
$$
即全图均值是 focus 均值与补集均值的凸组合。**mask 首先是一个重加权，而不是新的总体目标**：在同一个 $(\theta,t)$ 上，$\mathcal L_S$ 只是 $\mathcal L_I$ 的 $S$ 分量乘以 $n/k$。因此「把 focus 从图像里分出来」若只改权重，不会改变总体最优解；真正改变的是下一节的**梯度支撑**。

**S5 梯度支撑（Lean `masked_mean_congr`）。** 若两 token 数组在 $S$ 上逐点相同，则它们的 masked sum/mean 逐位相同；被 mask 掉的 token 对 $\bar z_S$ 没有影响。结合 S4：全图目标的梯度通过 $\bar z_I$ 到达每个 token（系数 $1/n$），masked 目标的梯度只到达 $S$（系数 $1/k$），$B$ 上恒为零。⇒ 支撑限制是一个**梯度支撑干预**，它的收益必须来自「把不可预测 token 的噪声梯度移出对齐项」，而不是来自改变总体均值；它的代价是 $S$ 上的梯度被放大 $n/k$ 倍，可能加剧这些 token 的容量/秩代价（§2.2.119.4(10e) 的锥臂已实测图像 PR/d 收缩）。

**S6 与锥的关系（Lean `cone_projection_orthogonal`）。** 对 $z_I=\alpha z_S+\beta z_B$、$\langle z_B,z_T\rangle=0$，有 $\langle z_I,z_T\rangle=\alpha\langle z_S,z_T\rangle$：锥的分子只看见 focus 方向上的投影，正交周边不进入分子；**但锥的分母仍含 $\|z_I\|$，所以正交周边仍可通过范数影响余弦**，S6 只说明分子不看周边。锥约束 pooled 角度（相对预算），mask 决定哪些 token 进入 pooled 向量与梯度；二者互补，不能互相替代。锥在 §2.2.119.4 已实现并训练（100/300 步有小的 identity 增益，但与锚/容量 trade-off，最终关闭）；mask 尚未实现、未训练。

**可辨识性（本节最重要的边界）。** mask 是另一个 gauge 型隐变量：
- **常量 mask 是固定点**：$m\equiv1$ 逐位退化为全图目标；$m\equiv0$ 需要零约定。任何「学 mask」的目标都至少包含这两个解。
- **选择效应**：对固定 $(\theta,t)$，在 $k$-子集上取最小平均损失总能 ≤ 全图平均（选最容易的 $k$ 个 token），所以训练集上的 masked loss 下降不构成「focus 选对了」的证据；必须用 held-out 行/词和同尺寸随机对照。
- **可辨识条件**：selector 必须由外部证据钉住（冻结教师、phrase-box 弱真值、caption-conditioned attention），或至少在与对齐目标不同的数据上拟合；否则「选哪个支撑」与「对齐到什么」互相解释，无法区分。
- **Phase 0 的教训**：教师 attention 是一个合法的外部 selector，但它选的是主体显著性，不是 caption 指称；它通过了「非循环」条件，却没通过「与词表支撑匹配」条件。Phase 0b 的学生自身 text-token cosine 虽是 caption-conditioned，但依赖当前 Z 的弱 token 对应（raw/frame 均未超过同尺寸随机），属于循环读数。下一轮若继续，只剩**独立 grounding selector**（phrase-box 或预训练 grounding 模型），并预注册 focus/random/complement 三读数。

**边界。** （1）Lean 只证有限维实内积空间与有限和的代数；不含条件方差的估计、selector 的语义正确性、优化动力学、Adam/裁剪、B=1 稳定性或训练收益。（2）S1/S2 的「条件偏差」是总体量；S4/S5 的凸组合/梯度支撑是逐点代数，不证明 masked 目标一定比全图目标泛化好。（3）Phase 0 是单 ckpt（p0h_s400）、256 行、13 个 eval 词、单一 selector；`all` 的 Procrustes .2784 已接近 `text_self` .2760，绝对水平不可与 §2.2.119 的 .1884 直接比较。（4）不改变默认配置，不新增训练项；任何进入训练的方向仍须先过数学、Lean 与 B=1/g=4 门禁。

**Lean。** `lean-math/LeanMath/Encoder/SupportRestriction.lean`（S1 `norm_mean_sq_le_mean_norm_sq`、S2 `swap_noise_sum_le`、S3 `dilution_error_eq` / `dilution_ne_of_pos`、S4 `full_mean_convex`、S5 `masked_mean_congr`、S6 `cone_projection_orthogonal`），`lake build LeanMath` 18792 jobs 通过、无 sorry。

<a id="sec-2.2.119.9"></a>
**2.2.119.9 配对目标不含「单侧旋转」的规范自由度：G2′ 的边界（DEV；Lean `PairingGauge` P1–P3 已过、已注册进 `LeanMath.lean`；无训练臂）。**

**为什么必须补这一节。** §2.2.119 的 G2′ 说：**可训练**的共用线性端让损失沿相对帧 $R$ 严格平坦（$W'=WS$、$SR=1$），因此"共用"本身没有定帧力，定帧力只来自参考**不可训练**。这条结论对**单流读出**（每个样本对比一个冻结锚/教师/目标）成立，但**不能套到配对损失**上——配对损失的两侧来自同一批行、彼此互为参考，$R$ 会同时改变配对距离的分子与配对结构。P1 把这件事证死：

**P1（配对损失迫使单侧旋转为恒等；Lean `PairingGauge.pairing_forces_identity`）。** 设两模态共用同一个**单射**线性端 $W$，若对一切配对 $(x,y)$ 有
$$\lVert W'Rz_i-W'z_t\rVert^2=\lVert Wz_i-Wz_t\rVert^2 ,$$
则 $R=I$。证明只需取 $y=Rx$：左边为 $0$，故 $Wz=WRz$，单射给出 $Rz=z$。⇒ **配对目标里不存在 G1/G2′ 那种"单侧帧被共用端吸收"的对称性**；G2′ 只是单流读出的结论，不能拿来论证"配对 identity 目标没有定帧力"。

**P2（残余规范只剩正缩放；Lean `PairingGauge.injective_readout_scale_only`）。** 若余弦目标被完全满足且 $W$ 单射，则 $Wz_i=c\,Wz_t$ 强制 $z_i=c\,z_t$：配对余弦一旦逐行达到 1，帧与尺度都定死到**正标量**，不含旋转。这也是"逐点 identity 目标只适合信息量相近的两模态"（§2.2.119.4 的边界）在代数上的对应形式。

**P3（满秩是必要条件；Lean `PairingGauge.kernel_shear_invisible`）。** 若 $\ker W\ne0$，任取 $v\in\ker W$、$v\ne0$，则 $R=I+A$（$A z=\frac{z_{j_0}}{v_{j_0}}v$）满足 $R\ne I$ 且 $W R=W$：沿核方向的剪切对共用端**逐位不可见**，这些帧方向拿不到任何梯度。⇒ 共用端的**秩**（不是"是否共用"）决定有多少帧方向没有训练信号；$\operatorname{rank}W<d_Z$ 时至少有 $d_Z-\operatorname{rank}W$ 维帧未定。

**与实测的关系（离线读数，不是训练证据）。** §3.15 的只读审计在 head 输入（1024 维塔输出）上给出：把同一 tap 压到**同一维数** 256，顶能子空间保住 87–92% 的锚定帧读数、随机/正交子空间只保住 70–73%，而 head 的 256 维输出在三个标定预算上几乎不动（.258/.259/.274），缺口随预算拉开（fit512 7–9%、fit768/1024 23–24%、λ=1.0 档到 50%），换成**旋转共变**读数（先全协方差白化再 ridge）后排序不变（顶能 256 维比通用 256 维高 46–69%、head 低 24–37%）⇒ 不是"选哪组基"的伪影（注意 `frontend 不压` 那一列是 1024 维 ridge 在 n=384 上的欠定估计，故"压缩只花 8%"是压缩成本的**上界**；缺口读数只用两个良定的 256 维估计 `pca:256` 与 `precore`）；**(a) 线性搬运不可用**：在 precore 上标定读数、再用岭逆从 final 还原 precore，锚定帧从 .274/.327 掉到 .023/.022（chance .0026，λ=.01/0.1/1.0 同向）⇒ 部署只能"在 tap 上读"或"训练里改 core"，不存在事后搬运的补救（§3.17）；**(b) tap 优势协议无关**：同一批行换成纯配对帧（无教师，n=512、chance .0039），frontend/final 仍是 1.95–2.25×（`procrustes_raw` .207 对 .092、`cca_k32` .164 对 .084）⇒ "从 head 输入接帧"不是教师锚定的产物，部署口径也成立（§3.18）；**(c) 门限只属于锚定读出**：同一批行换成纯配对 `procrustes_raw`（无教师），同一"纯度曲线"是**平滑**的（覆盖 0→100% 为 .159→.191→.202→.207，chance .0013），而 head 的 precore 只有 **.134**——**连随机 256 维投影（.159）都不占优**（差 .025≈1.5 SE，不能称显著但无优势）⇒ 两个协议的共同结论是"head 的 256 维没把可配对结构保住到随机投影之上"，且"只有纯子空间才有内容"只对锚定读出成立（§3.19、`raw/purity_paired_protocol.json`）；**(d) 机制**：head 的**估计**行空间覆盖顶能 256 维 **.759**（同 span 随机 256 维 null .500、全空间期望 .25；岭估计偏向上界）；但"纯度曲线"（top-k 主方向 ⊕ 随机补，实测覆盖 .25–1.00）显示读数**不是**覆盖率线性函数：只有**几乎纯**的顶能 256 维到 **.336**（且该数**基不变**——子空间内随机旋转后 λ=.001/.1 读 .335/.350），50–77% 纯度一律停在 .23–.28（λ=.001 时 77% 仅 .232，λ=1.0 时 .280）⇒ head 的 best-of-λ .259 落在"纯度 5–7 成"这一档 ⇒ 训练侧目标应是**把纯度做到接近 1**，而不是"补 24% 覆盖换 30% 读数"；任何引用都必须带 λ（只有 100% 档可免）（§3.15 末段、`raw/head_coverage_curve.json`、`raw/top256_basis_rotation.json`）；另两条**否定性**读数（(e)(f)，列在本段末尾）：(e) PR/能量不是这条读数的代理——臂内图像侧 PR 只掉 11% 而逐侧读数掉 13%、文本侧 PR 腰斩（31.0→13.1）而读数只掉 10.5%，跨 11 个归档臂 PR 与 `cca_k64` 读数的 |r|≤.23（n=11），且 `PR_text/PR_image` 在这些臂里从 0.77 到 3.71（98 个特征文件 0.37–4.49，中位 1.22）⇒ 没有哪一侧被系统性压塌，**不得把 PR/谱当定帧或内容门禁**；(f) 阶段重建 R² 91–97% ⇒ 方差守恒而读数不守恒。把它读成 P3 的经验对照时要小心：P3 说的是**共用读出端 $W$ 的秩**，§3.15 说的是**head 取哪些方向**（$W$ 的行空间），两者都指向"256 维不是瓶颈、方向才是"，但都不构成训练可达性证明。缺口必须与预算、λ 一起报，不能单说"低 23%"。证据：[`experiments/2026-12-16_frame-calibration-cost/README.md`](../experiments/2026-12-16_frame-calibration-cost/README.md) §3.15。

**边界（诚实）。** P1 的假设是"**所有**配对的距离逐位不变"，这是比"损失在真实数据上沿 $R$ 平坦"强得多的条件——真实目标只在一个有限行集上平坦，P1 不排除"在该行集上近似平坦"的 $R$；P2/P3 是逐点代数，不含 InfoNCE 的软目标、温度、队列、$\ell_2$ 归一化、优化可达性、容量代价或训练收益。三条都是**必要条件刻画**，不是"配对目标一定能定帧"的充分条件；与 §2.2.119 的 (8)（oracle 逐样本余弦只有 .118）、§2.2.119.4（锥/identity 的容量权衡）并读，不能据此宣称逐点 identity 目标可用。


<a id="sec-2.2.119.10"></a>
**2.2.119.10 主干×归一化交互的机制假设：Q/K 逐头 RMS 校准（DEV；Lean `QkRmsStability` 四命题已过；C637 交互 + C645 同批正效应 + C649 两 seed 未复现 ⇒ inconclusive，撤回候选，`core_qk_norm` 默认关）**

**为什么补这一节。** C637 同批 2×2（hybrid/transformer × layernorm/scalar_rms）没有给出 norm 主效应，而是给出**交互**：hybrid 上 `scalar_rms` 相对 `layernorm` 的 natural96 own CE 低 $.370$ nat（配对 95% CI $[-.508,-.240]$），transformer 上 `scalar_rms` 的 top1 低 $1.94$ pp（CI $[-3.71,-.21]$）。若把 `.370` 读成"RMS 更好"或把 `1.94pp` 读成"RMS 更差"，两条都会与另一格矛盾。需要一个能同时解释两格的机制假设，而不是继续扫 norm。

**机制假设（待验证）。** `ScalarRMSNorm`（§2.2.119 (10r)）只有一个标量增益，**不具备逐通道尺度表达能力**；`LayerNorm` 的逐维 affine 具备。两者在主干中的可替代性取决于该层的读取方式：

- **SSM 层**：`a_t=\delta+(1-\gamma-\delta)\sigma(Wx_t)` 与 `SSMBlock` 的逐通道读出都在**通道维**上做门控/缩放，通道尺度可在层内被吸收，因此缺少逐维 gain 只损失少量容量；
- **attention 层**：logit 是 $q\cdot k/\sqrt{d_h}$ 的**全局点积**，通道尺度直接进入 logit。缺少可学习的通道校准时，logit 尺度由残差流的各向异性决定，softmax 的动态范围不受控。

即：**norm 的可替代性不是主干属性，而是"该层的算子是否消费通道尺度"的属性**。C637 的两格正好对应"6 层中 2 层 attention"和"6 层全 attention"。

**形式化边界（Lean `QkRmsStability`，已过、无 sorry）。** 若在 Q/K 投影后、softmax 前做逐头 RMS 归一化（每头一个标量增益），则在 $\lVert q\rVert,\lVert k\rVert\le\sqrt n$ 的条件下：

1. `rms_dir_smul_invariant`：$(\lVert c\,x\rVert)^{-1}(c\,x)=(\lVert x\rVert)^{-1}x$（$c>0$），故 $\logit$ 对 Q 或 K 的**各向同性缩放不变**——残差流整体尺度漂移不再进入 logit；
2. `logit_abs_le`：$|\langle q,k\rangle|/\sqrt n\le\sqrt n$，logit 有与输入尺度无关的常数上界；
3. `logit_gap_le` / `softmax_ratio_le`：同一 query 下任意两 key 的 $\logit$ 差 $\le 2\sqrt n$，softmax 概率比 $\le e^{2\sqrt n}$，不会因尺度漂移饱和。

这三条只切断"尺度不可控"这一条具体通道，**不证明训练收益**，也不涉及梯度条件数或逐头划分。

**与帧协变的关系（诚实边界）。** `ScalarFrameTrunk.rms_norm_covariant` 保证**残差流上**的标量增益归一化与正交帧交换；QK 归一化作用在**投影之后**、按头切分，一般**不**与跨头正交帧交换（除非帧在头内作用）。因此它是"保留残差流帧协变、只放弃 QK 子空间协变"的折中，**不是**帧协变的扩展；若走 `transformer+layernorm` 路线，则连残差流协变一并放弃。两种折中都需要实验裁决，不能靠代数偏好选定。

**一条被这条假设顺带否掉的相邻候选。** 若机制是"RMS 少做了逐 token 去均值（DC）"，则"去均值 + 标量增益"（$centered\_rms$）应当复现 LN 的 logit 行为。CPU 只读探针（0.3b 尺寸 $d=256$、16 头、6 层、$L=320$，共模幅度 $\{0,1,3\}$ × 通道各向异性 $\{0,1\}$）给出：`layernorm`、`scalar_rms`、`centered_rms` 的 query 无关键偏置 / 双中心化交互项 / 注意力熵在**三位小数上完全一致**（如共模 3 + 各向异性 1：bias $.324$、inter $.292$、熵 $5.75$）。⇒ 初始化时刻三者不可区分，交互效应只能来自**训练中的可学习容量**，不能来自 DC 或初始化尺度。故 `centered_rms` 不作为独立臂。

**可证伪预测（C645 预注册）。**

- **P1**：`T_RMS+qk` 的 natural96 own CE 不高于 `T_LN` 加 $0.1$ nat、top1 不低于 `T_LN` 减 $1$ pp（交互被补平）；
- **P2**：若 `T_LN+qk` 相对 `T_LN` **显著**改善，则机制不是"替代逐维增益"而是"logit 尺度本身需要独立控制"；若两者都不显著，则否掉本假设；
- **P3**：两格 qk 均无改善时，不得再以"norm 不对"重开同方向，转 reader/decoder 热启动与顺序混合（§2.2.14.22）。

**C645 三格结果（2026-12-17，同批 200 步/seed42，`core_qk_norm` 为唯一结构变量）。** natural96 top1 / own CE：`T_LN` **.1019 / 6.1452**、`T_RMS_QK` **.1410 / 6.0126**、`T_LN_QK` **.1447 / 5.9715**。配对 95% CI：`T_RMS_QK−T_LN` top1 **+3.91pp** $[+2.00,+5.93]$、CE **$-.133$** $[-.227,-.038]$；`T_LN_QK−T_LN` top1 **+4.28pp** $[+2.05,+6.58]$、CE **$-.174$** $[-.285,-.059]$；source512 两条都跨 0。几何健康（img PR $.192$–$.202$、dead 0）。

据此（仅限 C645 同批）：**P1 与 P2 都成立**，且 `T_LN_QK` 在 LayerNorm 已提供逐维 affine 的前提下仍有独立收益。

**C649 两 seed 复核：未复现，裁决 inconclusive（2026-12-17，同批四 run：`T_LN`/`T_LN_QK` × seed42/43，200 步）。** natural96 own CE：`T_LN` **5.9840 / 5.8866**（均值 5.9353，极差 0.0974）、`T_LN_QK` **6.0594 / 5.9423**（均值 6.0009，极差 0.1171）；同 seed 配对 `QK−LN` CE **+0.0754** $[-.058,+.213]$（s42，CE 改善 50/96）、**+0.0557** $[-.046,+.157]$（s43，45/96），top1 −0.0000 / −0.0134，均跨 0。预注册判据（§C649 preregistration）：A 需 `max_ce(QK)<min_ce(LN)` → $6.059<5.887$ 否；B 需 `range(LN)≥0.15` 且 `range(QK)≤0.05` → $0.097$、$0.117$ 否；⇒ **inconclusive**。QK 增益终值仍 $[0.992,1.008]$（未学温度），`cross_txt` 两 seed 均略差（5.746/5.995 vs 5.685/5.923），位置/置换响应不变。

**真因是跨批波动大于效应量。** 同 seed42 `T_LN` 三次同配方：C637 **5.969**、C645 **6.145**、C649 **5.984**（极差 **0.176**），C649 与 C637 只差 0.015、C645 是偏离值；同配置跨批轨迹在 step 25 已分叉（5.775 vs 5.686），而 seed42/43 同批极差仅 0.097。因此 C645 的 $-0.174$ 落在单 run 波动幅度内，不能当作结构效应。

**现行状态：撤回该方向的乐观解读。** `core_qk_norm` 默认保持关闭，默认配方仍 `hybrid+scalar_rms`；按 C649 预注册停止条件，停止在 norm/QK 方向继续加臂。后续再做结构小臂前，必须先固定可复现的测量口径（或改用多 run 平均），否则 1–2 run/臂无法判定 $<0.2$ nat 的效应。

**代价。** 每头两个标量（0.3b：16 头 = 32 参数）；SDPA 前一次逐头 RMS（$O(BHLd_h)$），相对注意力本身可忽略；tiny/small/0.3b–7b 同构，无 GPU-only 组件。

**边界。** 不证明训练收益、收敛或泛化；不覆盖文本路径、decoder、reader；C645/C649 为单批 200 步、0.3B、flickr 子集，只用于机制判定，不作为默认架构切换依据；C649 期间 `training/losses.py` 仅加了一处 `eigvalsh` 诊断容错（`full_diagnostics` + `no_grad` 内，不进入 loss/梯度，见 C649 `source_snapshot/PATCH.md`）。

---

<a id="sec-2.2.118"></a>
#### 2.2.118 校准复合概念锚：把配对线性接口折回冻结读出（DEV，Lean 核心代数已过；C392 训练阴性，停止该锚线）

**证据起点。** C387-A 在 4096 行 fit / 1024 行 eval 上证明：每个 ckpt 内，线性 image→text 映射 \(M\) 加同 λ 文本词探针 \(W_T\) 的 AP 为 .213（init）/.219（pooled43），远高于直接 image→\(W_T\) 的 .045/.051 和置换 null .036；但 p0h 的 \(M\) 跨 ckpt 后降到 .157（control43）/.113（pooled43），不是便携共享帧。C390 进一步表明简单 pooled 非线性 MLP 也未优于线性。故本节只问：**能否把 ckpt 内可学的配对接口作为固定图像读出，使训练梯度直接落在已校准的词方向上**，而不是再学一个下游 adapter。

**构造（无新生产算子）。** 给定 p0h 配对 pooled 特征 \(X,T\in\mathbb R^{n\times d}\) 与 caption 多热标签 \(P\in\{0,1\}^{n\times C}\)，在 4096 个训练流行上拟合**无截距**岭回归（\(\lambda=1\)，不做均值中心化）：

\[
M_0=(X^\top X+\lambda I)^{-1}X^\top T,\qquad
W_{T0}=(T^\top T+\lambda I)^{-1}T^\top P,\qquad
V_0=(M_0W_{T0})^\top\in\mathbb R^{C\times d}.
\tag{118.1}
\]

这里 \(W_{T0}\) 是文本监督词探针，不是原 c313 文本锚 \(A\)。预注册前也检查了 \(AM_0^\top\)：其初始 cosine AP 仅约 .056，故不作为主候选。把 \(V_0\) 的行作为现有 `shared_concept_anchor_ckpt` 的 `weight`，`ids/tau` 不变。训练仍是 §2.2.83 的 pooled CE（C381 的首命中词版本，**不是** C380 multi-positive），只是将 \(A\) 换成 \(V_0\)；锚恒冻结、文本路 detach，Z 维度、encoder、decoder 与数据选择均不变。无截距形式使未归一化分数严格满足 \(zM_0W_{T0}=zV_0^\top\)；若使用中心化拟合，则还需每类偏置或独立 center 支持，不能谎称矩阵完全等价。8 个 fit 无正例导致 \(W_{T0}\) 零行的类回退为原 \(A\) 行（索引 23,32,62,65,66,71,137,140），因此主锚是 158 个校准行 + 8 个原锚行的混合体，必须另报 158 行敏感性。

**命题 T1（零空间对线性分数不可见；Lean `composed_score_add_null` / `composed_score_sub_null`）。** 把 \(z,\delta\) 视为行向量，若 \(\delta^\top M_0=0\)，则 \((z+\delta)M_0W_{T0}=zM_0W_{T0}\)；更一般地，若 \(\delta^\top M_0W_{T0}=0\)，复合词分数也不变。Lean 的 \(M:E\to F\) 对应这里的 \(M_0^\top\)，故其 `hδ : M δ = 0` 正是上述行向量左零空间条件。因此仅由这些 logits 决定的 CE 对该位移的**未归一化线性分数**不变。若 \(V_0\equiv0\)，所有样本分数相同（`zero_composition_constant`），目标无判别力。

**命题 T2（cosine 的额外范数边界；Lean `norm_add_sq_expand` / `norm_add_eq_iff`）。** 生产 `_concept_logits` 使用 \(z/\|z\|\) 与 \(V_c/\|V_c\|\)。T1 不自动推出 cosine logits 或 CE 不变：锚行不变时，还需 \(\|z+\delta\|=\|z\|\)，实内积空间中等价于 \(2\langle z,\delta\rangle+\|\delta\|^2=0\)。特别地，\(\delta\perp z\) 且 \(\delta\ne0\) 会增大范数，从而改变归一化温度。故零空间只能解释“不直接改变词朝向”，不能据此声称反塌缩或全 Z 不受影响。

**可检验假设与停止条件。** 在 C381 的 Flickr/p0h/100 步配方上只把原 c313 锚换成 \(V_0\)（首命中词 CE，非 C380 COCO 多正例）：若校准锚提高**原锚** AP 与独立图像探针/跨窗口词 AP，且不降低 pooled/token 谱与 source identity，才说明校准读出是更好的 top-down 接口；若只提高“对同一 \(V_0\) 的训练 AP”而独立 \(A\)、文本 \(W_T\)、instance/source 读数不动，则仍是商空间自证。不得把 \(V_0\) 的训练 AP 与原 \(A\) 的历史 AP 直接横比；必须在同一 eval 特征上同时报告原锚、\(V_0\)、独立 \(W_I/W_T\) 与跨 ckpt 冻结 \(V_0\)。

**C392 实验裁决（2026-12-14，100 步，B=1/g=4，seed42）。** 在与 C381 pooled100 相同的 eval1024/875 active/85 词协议下，原锚 \(A\) 的 centered AP 从 C381 的 .0537 降到 **.0349**；配对 bootstrap Δ=−.0195，95% CI [−.0248,−.0141]。同一冻结 \(V_0\) 上，C392 为 **.0801**，C381 pooled100 为 .0528，Δ=+.0297 [+.0214,+.0395]，但 raw \(V_0\) AP 从 init .2121 降到 .1449。独立 4096-fit 图像探针为 .2845/.2814/.2650（λ=1/10/100），同协议 init 为 .2740/.2760/.2649，未见容量下降；image→\(M\)→\(W_T\) 为 .2155/.2041/.1709，仍与 init 同量级。训练无 NaN/OOM，26–100 步均时为 C381 同区间 1.084×，pooled PR/d=.104（active875），高于 C381 .0763；OOF macro/micro=.0111/.0137，显著低于 C381 .0331/.0537，主导类 `coffee` 49 次预测零命中。完整证据见 `experiments/2026-12-14_c392-calibrated-concept-anchor/README.md`（本地实验目录，默认不入 git）。事后固定 stage1 target 码本/尺度/残差器、仅重拟各臂 ridge decoder 的商空间补测中，C392 own CE=5.8533、Δ=1.0782、top1=3.52%，stage1 为 5.8538/1.0777/3.61%；`CE_stage1−CE_C392=+.0005` [−.0003,+.0013]。这支持该单读出器下行特异信息基本保留，但仍是事后描述性诊断，**不等于视觉 instance、decoder source 或主迁移门成功**。若各臂使用自己的码本，CE 差混入几何/尺度，不得解释为 retention。

**结论与保留边界。** 按预注册判为 **SELF_READOUT_ONLY**：训练改善了 \(V_0\) 自身的相对读出，却没有迁移到原锚或 OOF top-1，故停止“把单个 ckpt 的线性接口折回固定锚”的延长、权重/λ 扫描。该阴性不否定 \(M\) 在 ckpt 内可学习，也不否定其它定帧、双侧文本梯度、token/区域对应或生成式目标；它只否定本实验中的特定静态校准锚作为更好的共享语义接口。8 个回退类均不在 eval85 中，因此不影响上述主 AP。

**边界。** (1) \(C=166\ll d=256\)，且 \(M_0\) 本身可能降秩；\(V_0\) 只定义低维语义商，不约束 \(\ker V_0\)、instance identity、token 对应或解码器使用。(2) 岭回归在 p0h 训练流行上拟合，fit/eval 行不重叠但并非未见图；\(V_0\) 携带该数据域/初始化的统计偏差。(3) 不证明最优 \(\lambda\)、收敛、泛化、跨 ckpt 可移植或反塌缩；这些都需独立实验。(4) 与 §2.2.117 的双侧漂移不同，本机制仍保持文本固定锚，不解除文本 detach。

---

---

<a id="sec-2.2.113"></a>
#### 2.2.113 词宽度证书：κ 的坐标不变性、κ 上界⇔R 上界与形状约束候选（DEV，Lean 已过，C379 已跑：**干预关闭**）

**问题来源与定位。** C366 在 p0h 冻结 pooled Z 上测到两件不同的事：(i) 逐词协方差/宽度作为**读出**不改善词识别（闭合集 17 词：gauss_full .201 vs ridge .192 vs lda .209，G1–G3 全失败；逐词隶属 AP：gauss .144 vs ridge .292）；(ii) 宽度本身是稳定、语义有别的量（颜色 κ≈38 vs 物体 κ≈66，词级 95% CI [−39.2,−4.9]；逐词协方差中位 PR/d .335）。因此“文本→区域”不能作为读出补丁，但可以作为一个**形状证书**：对齐更新允许移动类均值，但不允许把每个词的角向区域压得太窄。

同时，形状问题的两条旧路线已被实测排除：C362/§2.2.107 证明语义 CE 的谱变化是尾部先塌，且主要是**权重份额**问题（C359：weight .1→.03 后 PR/d .825×、centered 4.77×、类间/类内 1.004×），PR/d 不再是决策门；§2.2.111/C364 证明**全局池化谱带**（d×d 线性重塑）会把读出从 5.61× 打到 2.56×，谱带族关闭。剩下唯一未被测过的形状干预是**逐词标量宽度上限**——它不进读出、不做全局线性映射，只在损失侧约束每个概念的角向集中度。

**记号。** 固定原点 \(o\)（训练流均值或阶段锚）；对词 \(c\) 的图像 pooled 族 \(z_i\)，令 \(c_i=z_i-o\)，\(m_c=\frac1{n_c}\sum_i c_i\)，定义平均投影
\[
\bar R_c=\frac1{n_c}\sum_i \cos(c_i,m_c),\qquad
\kappa_c=\frac{r-1}{1-\bar R_c}\quad(r=\text{测量子空间维数}).
\tag{113.1}
\]
\(\bar R_c\in[0,1]\) 越大越集中，\(\kappa_c\) 越大越窄（颜色 ≈38，物体 ≈66，C366）。自锚 \(\kappa_c^0\) 取 p0h 的估计；B=1 时用逐词 EMA（\(\eta_c=\max(\eta,1/(n_c+1))\)），阶段边界 reset，\(\kappa_c^0\) detach。

**T1（平移协变；Lean `rbarAt_translate`）。** 对任意 \(v\)，
\[
\bar R_{o+v}(z+v)=\bar R_o(z).
\tag{113.2}
\]
证书没有绝对原点：它只对“原点随数据一起搬运”的变换不变。因此它**不能钉住类均值**，也不能被用来把 Z 拉回某个绝对位置；实现时原点必须随阶段锚一起存进记忆。反过来，若固定原点而平移数据，(113.2) 不成立——这是度量边界，不是实现细节。

**T2（正交不变；Lean `rbarAt_orthogonal`）。** 对 \(R^\top R=I\)，
\[
\bar R_{Ro}(Rz)=\bar R_o(z).
\tag{113.3}
\]
宽度证书对旋转/正交桥接口免疫：不能靠换接口满足它；它与 §2.2.103 的正交桥、§2.2.108 的 RSA 结论同源。

**T3（各向同性缩放不变；Lean `rbarAt_smul`）。** 对 \(c>0\)，\(\bar R_{co}(cz)=\bar R_o(z)\)。证书对整体尺度重标定免疫。**但各向异性重标定会改变它**：取 \(z_1=(1,0),z_2=(0,1),z_3=(1,1)\)、\(o=0\)，\(\bar R=(1-2/\sqrt{10})/3\approx.1225\)；施加 \(T=\mathrm{diag}(1,2)\) 后 \(\bar R'=(1-7/\sqrt{85}+1/\sqrt{10})/3\approx.1856\)，\(\kappa(2,\cdot)\) 从 1.139 变到 1.228。故实现必须在**固定/白化度量**下测量，否则编码器可以用重标定“装宽”。

**T4（κ 对 R 严格递增；Lean `kappa_strictMonoOn`）。** \(\kappa(r,\cdot)\) 在 \(\bar R<1\) 上严格递增。因此“宽度不许压窄”是一个单侧约束：\(\kappa_c\le(1+\epsilon)\kappa_c^0\)。

**T5（hinge 零集；Lean `hinge_eq_zero_iff`）。** \(\max(\kappa_c-(1+\epsilon)\kappa_c^0,0)=0\iff \kappa_c\le(1+\epsilon)\kappa_c^0\)。零集内梯度为 0；惩罚只在越界时生效。

**T6（谱带证书；Lean `pr_ge_inv_cond_sq`）。** 谱落在 \([1,\mathrm{cond}]\) ⇒ \(\mathrm{PR}/d\ge(1/\mathrm{cond})^2\)（复用于 §2.2.106 `SpectralBand.pr_ge_ratio_sq`）。**只作证书，不作为干预**：§2.2.111/C364 已否决全局池化谱带。

**T7（κ 上界 ⇔ R 上界；Lean `kappa_le_iff_rbar_le`）。** 对 \(K>0,\bar R<1\)，
\[
\kappa(r,\bar R)\le K\iff \bar R\le 1-\frac{r-1}{K}.
\tag{113.4}
\]
把宽度上限写成可实现的集中度上限；实现只需监控 \(\bar R_c\)，不必显式计算 κ。

Lean：`lake build` 18682 jobs 通过、无 sorry（`ShapeCertificate.lean`）。

**候选机制。** 在语义 CE 旁加
\[
L_{\text{shape}}=\lambda_w\sum_{c\in\mathcal B}
\big[\kappa_c-(1+\epsilon)\kappa_c^0\big]_+^2,
\tag{113.5}
\]
\(\kappa_c\) 由当前 pooled Z 在固定中心化坐标下计算（detach 的 \(\kappa^0\) 来自 EMA 记忆）；\(\mathcal B\) 是当前 batch 出现的词。B=1 时每步每词只有 1 个样本，\(\bar R_c\) 的估计由 EMA 承担；未覆盖词不惩罚（记录覆盖率）。

**实现口径（已按 C379 结论删除，仅留记录）。** 当时的实现（`model/shape_width_memory.py`，opt-in）不逐字计算 (113.5)，而是用 T7 的等价形式：
\[
L_{\text{shape}}=\lambda_w\cdot\frac1{|\mathcal B|}\sum_{c\in\mathcal B}
\big[\bar R_c-\bar R_c^{\rm cap}\big]_+^2,\qquad
\bar R_c^{\rm cap}=1-\frac{1-\bar R_c^0}{1+\epsilon}.
\tag{113.6}
\]
两者零集完全相同（T5 + T7），但 (113.6) 的梯度被 \(\bar R^{\rm cap}\) 界在 \([0,1]\)，避开了 \(\kappa\) 在 \(\bar R\to1\) 的除法数值爆炸；代价是**损失幅度口径不同**，(113.6) 的 \(\lambda_w\) 不能与 (113.5) 的字面值互换。实现存的是逐词 \(\bar R^0\) 而不是 \(\kappa^0\)，因为 \(r\) 在比值 \(\kappa_c/\kappa_c^0\) 中消去，"κ 上界"与"\(\bar R\) 上界"对任意固定 \(r\) 等价。

**实现边界（诚实，已由 CPU 冒烟确认）。** \(\bar R_c\) 是余弦，\(\cos\theta\) 在 \(\theta=0\) 是极大值 ⇒ **一阶梯度按 \(\sin\theta\) 消失**。数值上 \(\cos\to1\) 时 (113.6) 的罚值发散而梯度归零：已经压到近单点的词**不会**被本罚项拉回，本机制只能阻止"仍在有限夹角内继续压窄"。这与 §2.2.8.2 的 `LowVarianceEquilibrium`（塌缩点损失为正但导数为零 ⇒ 塌缩是稳定汇）同型，是必须监测的失效通道；C366 实测 p0h 的词宽度是有限角（κ 34–77，\(\bar R\) 明显小于 1），所以实验起点不在退化区，但 G3 的逐词 κ 比正是该通道的监测器。

**原点由自锚携带（这一点也是 C379 暴露问题的地方，见下）。** T1 只说"原点随数据一起搬运"时不变，换原点等于换度量，因此实现不让损失借用读出侧的中心向量：`dev/export_shape_width_anchor.py` 在导出 \(\bar R^0\) 的同一次前向里把所用原点 \(o\) 写进锚文件，`ShapeWidthMemory` 持有并扣除这个 `origin`。这样"参考宽度"和"训练中测到的宽度"严格在同一坐标，代价是锚文件与 lexicon 行序必须逐位一致（加载时失败关闭）。

**与已死路线的区别。**
1. 不是读出：不改变锚/桥/线性头，C366 的阴性不适用。
2. 不是全局谱带：不做 d×d 线性映射，不碰读出接口；C364 的失败机制（低方差方向被随机重塑）不适用。
3. 不是方差下界/预条件：C347 约束总方差、§2.2.107 D4 已把预条件下调；本节约束**逐词角向集中度**，与总能量解耦。
4. 不是权重匹配：C359 已证明权重是有效旋钮；本节要回答的是“能否在 w=.1 下用形状证书达到 w=.03 的几何”，即**解耦权重与形状**。

**C379 实测（2026-12-14，westb4090，三臂 100 步全部 EXIT=0；锚 = p0h 4096 行、88/166 词 ≥20 样本、R̄⁰ 中位 .461）。** 臂：ctrl=w.1、A=w.1+cap、B=w.03+cap（ε=.1、λ=.1、min_count=3，见 `amendment_01`）。同一 1024 行 eval 流上的配对结果：

| 臂 | macro | ×chance | 类内/类间 | trace | R̄（锚原点） | κ 比（锚原点） | R̄（自身质心） | κ 比（自身质心） |
|---|---|---|---|---|---|---|---|---|
| p0h | .0116 | 0.91× | .612 | 18.0 | .501 | 1.10 | .503 | 1.10 |
| ctrl w=.1 | .0231 | 1.83× | .594 | 7.33 | .989 | 56.6 | .510 | 1.11 |
| A w=.1+cap | .0210 | 1.66× | .586 | 7.36 | .986 | 43.4 | .516 | 1.11 |
| B w=.03+cap | .0195 | 1.54× | .607 | 14.8 | .956 | 13.9 | .512 | 1.12 |

A−ctrl = **−0.53pp**，配对 bootstrap CI [−1.59,+0.53]（跨 0）。

**结论一（前提不成立）。** 用 T1 一致的原点（每个 ckpt 自己的流质心）测量，逐词角宽度从 p0h 的 R̄ .501 只变到 .510–.516，κ 比 1.10→1.11–1.12：**w=.1 的 100 步语义 CE 并没有压窄逐词宽度**。因此本节要检验的对象在 100 步尺度上不存在，宽度证书无事可做。该结论只覆盖 100 步/1024 行；C386 的 300 步/4096 行复核见下，w=.10 出现可测压窄。

**结论二（实现违 T1）。** 训练时用的原点是自锚冻结的 p0h 均值；各臂训练后样本均值大幅漂移（\(\|\mu_{\rm arm}-\mu_{\rm p0h}\|^2\approx 9.25\times{\rm trace}_0\)、\(\cos(\mu_{\rm p0h},\mu_{\rm arm})=.561\)；注意 trace 18.0→7.3 是**中心化**量、不含均值，两者不是一回事），残差共模把 cos 抬到 .96–.99，于是 κ 比虚高到 14–57×，罚项（预检与训练日志里 `shape_width` 从 0 升到 1.57/1.69）实际在惩罚**均值漂移**而不是宽度。这正是 T1 明文禁止的"钉住类均值"：证书没有绝对原点，固定原点 = 换度量。若要复用本机制，原点必须跟随阶段（EMA）并把 \(\bar R^0\) 在同一阶段坐标里重估，而不是冻结参考集原点。

**追因（trace 收缩的分解，只读，2026-12-14）。** C379 的 `trace` 是**中心化**后的 pooled 二阶矩（`eval_arms.py`：\(z_c=z-\bar z\)、`trace = mean‖z_c‖²`），所以 18.0→7.3 本身不含均值分量。在本地同流缓存特征上分解（`eval1024.pt`，sha `ce41cb…`；p0h + C354 `bridge_s100` + C363 `floor0`——C354 配方 w=.1、100 步，与 C379 ctrl 同基座；证据 `experiments/2026-12-14_c379-shape-certificate/raw/spectrum_decomp.json`）：

- **不是共模收缩**：\(\|\mu\|^2\) 168.7→206.8（**反升** 1.23×），且均值本就不进入 trace；
- **主导是沿既有主轴的近似均匀尺度收缩**：最优单一缩放 \(s^2={\rm tr}_1/{\rm tr}_0=.446\) 已解释 \(L_2(\Delta\lambda)\) 的 **90.5%**；主 32 维子空间对齐 \(\|U_0^\top U_1\|_F^2/32=.669\)（随机基线 \(32/d=.125\)），即没有换轴；
- **但不严格各向同性**：头部保留、尾部压缩——\(\lambda_1\) .71×、\(\lambda_{2\text{–}8}\) .48×、\(\lambda_{9\text{–}32}\) .36×、秩 \(\ge129\) **.29×**（头尾差 **2.45×**，与 C362 独立估得的 2.4× 吻合）；
- **均值漂移是量级更大的独立事实**：\(\|\Delta\mu\|^2\approx 9.25\times{\rm trace}_0\)，比中心化方差本身大一个数量级——这才是冻结原点下 R̄ 被抬到 .96–.99 的机制，但它不出现在 trace 里；
- **对照**：同配方文本侧 trace 1.22×、分段倍率 1.17–1.23（近均匀）、\(\cos\mu=.955\) ⇒ 该收缩是图像路径特有的；但**符号随配方翻转**：独立 eval512 流上两个 100 步臂（C256 `control_s100`/`verifier_w01_s100`）图像 trace 反而 1.17×/1.20×；
- **裁决（不设计尺度目标）**：(i) 主导成分是单一标量缩放，任何"保 trace / 保 PR"约束只约束一个幅度、不携带语义方向，还会与语义 CE 的更新方向直接竞争（C358 的权重实验已说明这不是尺度问题）；(ii) 逐词相对结构未变（R̄ 不变、主 32 维子空间 .669）；(iii) trace 与读出质量不相关甚至反向（C379 ctrl trace .41× 而 macro 1.83× 机会）。保留的只有测量口径。

**判读与关闭理由。** 干预在 G3 上无对象可约束（结论一），在 G1 上与 ctrl 无差异（CI 跨 0）；按预注册停止规则（A 不在 G1 上超过参照 ⇒ 关闭），**逐词宽度上限方向关闭**。保留的是 T1–T7 与 \(\bar R/\kappa\) 的**测量口径**（`dev/common/concept_geometry.py`、`dev/export_shape_width_anchor.py`），它们与"是否存在逐词压窄"这个事实问题无关，仍可复用。**边界补充**：100 步/1024 行的逐词 R̄ 只有约 6 行/词，G3 要求的 ±10% 带宽在该精度下连 p0h 自己都只有 25% 的词达标 ⇒ G3 需要 ≥4096 行/词的估计精度，1024 行评测不足以判 G3。

**C386 追加（300 步、4096 行，2026-12-14，measurement-audit）。** 同一冻结词锚配方、p0h 基座、B=1/g=4、seed42，两臂 `shared_concept_weight` 0.03/0.10，各 300 步；导出 4096 行、88/166 词、每词 ≥20 行，200 次 bootstrap。结果：w=.10 的中位 ΔR̄ **+0.0291**、95% CI **[+0.0193,+0.0327]**、83% 词上升、κ 比 1.045 ⇒ **G1 收窄确认**；w=.03 为 +0.0100、CI [+0.0070,+0.0152]、73% ⇒ G3（CI 不含 0 但低于 +0.02 门槛）。因此 C379 的 100 步阴性应解释为瞬态/欠功率，而不是“宽度对象不存在”；C379 的 cap 干预仍按原预注册关闭，C386 只是测量审计，不重开 cap。逐词 ΔR̄ 与 C387 seed43 的逐词 AP 增益在 80 个交集词上 Spearman +0.367、控制 baseline AP 后偏相关 +0.379（CI [+0.198,+0.551]），说明收窄与词级语义增益相关，但相关只有中等强度，仍不构成 instance/decoder 或生成证据。证据：`experiments/2026-12-14_c386-word-width-300/raw/paired_width.json`、`raw/link_c386_c387.json`。

**C386 事后控制（收尾后只读追加，不改预注册裁决）。** 三条对照（脚本与输出：`raw/{white_control,subspace_control,random_subset_null}.py`、`raw/posthoc_controls.txt`）：(i) 逐 ckpt 全局协方差白化后，中位 \(\Delta\bar R\) 从 \(+29.1\times10^{-3}\) 掉到 **\(+0.8\times10^{-3}\)**（w=.03 从 +10.0 到 +0.3；同号词 59%，≈随机）——以"该 ckpt 自身谱"为单位，词簇没有变窄；(ii) 参考子空间（p0h 前 \(k\) 主方向、同一度量投影）\(k=32/64/128\) 分别 \(+14.2/+24.3/+27.9\times10^{-3}\)，效应沿整条谱累积而非少数方向；(iii) 随机等规模子集（与每词真实行数同规模、20 次、seed 20261214）中位 **\(-5.6\times10^{-3}\)**（w=.03 为 \(-1.1\times10^{-3}\)），上下各半——不是"任何子集都收紧"。

判读：收窄是**词簇特有**的（(iii) 排除全局"万物变紧"），但其幅度与同批谱收缩（trace 18.18→11.87、top1 份额 .159→.227）**不可分离**（(i)(ii) 与 §2.2.113 T3 只保证各向同性缩放不变一致）。因此逐词角宽度在固定度量下确有可测对象，但该数值与全局度量变化共变，不能当作独立的类级压缩量；C379 的 cap 干预在读出上仍为负，故结论（不加 cap）不变，但**理由要更正**：不是"没有对象"，而是"有对象、量不可分离、且直接干预已为负"。同理，追因段"非逐词压窄"只适用于 100 步/1024 行/锚原点；300 步/4096 行/自质心下词簇确有收窄。

**C386 修正案 02：200 步剂量点（2026-12-17，同口径 4096 行/88 词/200 bootstrap）。** 只补 w=.10、200 步（B200），与 B300 共用代码快照 `3780fe6`（六文件 sha 逐个一致；仅最终存盘改为旧序列化且不存 optimizer/RNG，不影响训练数值）。R̄ 中位 p0h .3516 → B200 .3760 → B300 .3790；B200−p0h 中位 ΔR̄ **+0.0177**、CI [+0.0093,+0.0207]、76% 词上升（对 p0h 仍为 G3）；**B200−B300 中位 −0.0123、CI [−0.0149,−0.0084]、仅 24% 词上升 ⇒ D1 剂量继续、未饱和**（CI 排除 0 且为负）。但 B200 与 B300 各自白化后差值 **0.0e-3**、同号词 51%：200→300 的额外收窄同样被全局谱重标定完全吸收。结论：同口径曲线只有 200/300 两点（C379 的 100 步因 1024 行/锚原点不可并入，不宣称三点单调）；剂量在继续，但继续变化的仍是与全局度量共变的 R̄，不构成独立宽度目标，也不支持为追该指标加步数。证据：`experiments/2026-12-14_c386-word-width-300/raw/dose200_vs_{p0h,300}.json`、`raw/dose200_serialization.patch`。

**候选臂（C379，预注册）。** 基座 C358/C359 配方（0.3B、B=1、g=4、100 步、seed42、centered 读出）。
- B0 = C359（w=.03）——当前最好；B1 = C358（w=.1）——形状失败参照。
- A = B1 + (113.5)，ε=.1；B = B0 + (113.5)；C = B1 + **全局** \(\bar R\) 上限（单一阈值，控制“逐词是否必要”）。
- 判据：G1 centered 零样本 ≥2.5× 且 ≥0.8×B0；G2a 拟合 pooled 读出 ≥0.8×p0h；G2b 类间/类内 ≥0.9×；G2c 能量 ≥0.4×；G2d 无标签 instance MRR ≥0.9×；G3 逐词 \(\kappa_c/\kappa_c^0\in[0.8,1.10]\) 的词 ≥90%；G4 无 NaN/OOM、步时 ≤1.3×。
- 停止：B0 已满足 G3 且 A/B 不在 G1 上超过 B0 ⇒ 权重足够，关闭；A 在 w=.1 下同时满足 G1/G2/G3 ⇒ 解耦成立，采纳；A 的 G1 掉 >0.5pp ⇒ 增益依赖压窄，关闭。

**边界（诚实）。**
1. T1/T3 只对“原点随数据搬运/各向同性缩放”成立；各向异性重标定会改变证书，必须固定度量（上文数值见证）。
2. \(\kappa^0\) 由在线 EMA 估计，C361 已证在线矩对陈旧失明；阶段边界必须 reset，且只作慢变量。
3. 文本侧宽度不可用（C340：文本路径词信息 −54%、有效秩 156→46），所以这是**自锚**，不是 text→region；真正的文本宽度约束要等更强文本主干。
4. 不证明约束不被“移动类均值”绕过（\(\bar R_c\) 相对当前类均值定义），也不证明收敛、收益或与 JEPA/重建项的交互。
5. PR/d 与 \(s_1\) 只作诊断，不作门（§2.2.107）；不证开放词表、instance、decoder 或生成收益。
6. (113.6) 的梯度按 \(\sin\theta\) 缩放，顶点退化；"压到单点"是损失大但梯度为零的逃逸通道，未证不可达。
7. 自锚 \(\bar R^0\) 是外部冻结文件（行序 = lexicon），实现失败关闭；它与训练流分布不一致时，本机制约束的是"相对参考的宽度"，不是绝对宽度。

---

<a id="sec-2.2.109"></a>
#### 2.2.109 类均值 Gram 记忆目标：EMA 偏差界、低秩捷径不可能性与候选臂（DEV，Lean C1/C2 已过，已实现 opt-in；C364 300 步 G3 阴性，低秩/尾加权变体停止）

**问题来源（全部是已测事实）。**
1. §2.2.108 测得二阶语义结构弱且不动：图像类均值 Gram 与锚行 Gram 的 RSA 在 .08–.12，而文本侧同锚为 .27–.32；100 步读出训练把一阶 centered 读数抬 6.5×，RSA 只动 1.05×。
2. 同节 O6/O7 证明 RSA 在正交群下不变 ⇒ 桥、中心化后的正交映射、正交预条件**都不可能**推进它。
3. §2.2.19 的 TGA（窗口 \(G\times G\) 跨模态 Gram 对齐）实测"训练窗口 Gram 拟合到近零，held-out 既没提高"——机制是**低秩捷径**：\(G=4\) 的目标 Gram 秩 ≤3，学生用一个 3 维子空间就能拟合窗口内全部 16 个标量约束。

因此需要一个**约束数足够多**、且对正交接口免疫的语义目标。本节给出候选：逐类图像 pooled Z 的 EMA 记忆，加上类均值 Gram 对齐；只动记忆模块（仓库允许），不动主干结构。

**1. 定义。** 记忆 \(M\in\mathbb R^{C\times d}\)（\(C\) = 词表类数，\(d\) = Z 维），初始为 0，学习率按类自适应：
\[
\eta_c=\max\big(\eta,\ \tfrac{1}{n_c+1}\big),\qquad
M_c \leftarrow (1-\eta_c)M_c+\eta_c\,\bar z_c ,
\tag{109.1}
\]
其中 \(\bar z_c\) 是当前 microbatch 中属于类 \(c\) 的样本的 masked pooled Z 均值，\(n_c\) 是该类被更新的次数。**读写分离**：历史 \(M_c\) 走 `stop_gradient`，只有当前 microbatch 的 \(\bar z_c\) 保留梯度：
\[
\tilde M_c=(1-\eta_c)\,\mathrm{sg}(M_c)+\eta_c\,\bar z_c\quad(c\in S),\qquad \tilde M_c=\mathrm{sg}(M_c)\quad(c\notin S).
\tag{109.2}
\]
目标侧用冻结锚行 \(w_c\)（§2.2.103）。两侧都去共模再做余弦：
\[
\hat G^{\text{img}}_{cc'}=\cos(\tilde M_c-\bar{\tilde M},\ \tilde M_{c'}-\bar{\tilde M}),\qquad
\hat G^{\text{txt}}_{cc'}=\cos(w_c-\bar w,\ w_{c'}-\bar w),
\tag{109.3}
\]
\[
L_G=\frac{1}{C^2}\sum_{c,c'}\big(\hat G^{\text{img}}_{cc'}-\hat G^{\text{txt}}_{cc'}\big)^2 .
\tag{109.4}
\]
去共模是必须的：§2.2.108 D3 实测共模能量占比已从 .903 涨到 .961，不去掉会让 Gram 被单一方向主导。

**2. C1（EMA 偏差几何收缩；Lean `ema_bias_step` / `ema_bias_iterate`）。** 设每次观测偏差 \(\|x_t-\mu\|\le B\)、\(0\le\eta\le1\)，则
\[
\|M_t-\mu\|\ \le\ (1-\eta)^t\|M_0-\mu\|+B .
\tag{109.5}
\]
证明：一步用三角不等式与 \(\|c\,v\|=|c|\|v\|\)，归纳步用 \((1-\eta)+\eta=1\) 消去常数项（`ClassGramMemory.lean`，`lake build` 18251 jobs 通过）。
工程含义：\(\eta=.05\) 时 60 次更新后初值项衰减到 \(.95^{60}=.046\)；常数项 \(B\) 就是"记忆陈旧"的上界。\(B=1,g=4\) 下每步只更新 \(|S|\) 个类，实测 \(|S|\) 均值 8.78（eval 流）/24.7（训练流）、中位数 2/6 ⇒ 覆盖 166 类约需 **19 步**一个来回，100 步约 5 个来回，够用但不宽裕。

**3. C2（低秩捷径不可能；Lean `no_low_rank_gram_shortcut` / `gram_det_eq_zero_of_low_rank`）。** 若类均值矩阵可因子化 \(M=ZP\)、\(Z\in\mathbb R^{C\times r}\)（即类均值张成不超过 \(r\) 维），且 \(\hat G^{\text{img}}\)（即 \(M M^\top\) 的归一化版本）非奇异，则必 \(C\le r\)。证明用 \(\operatorname{rank}(M M^\top)=\operatorname{rank}M\)（非奇异）与 \(\operatorname{rank}(ZP)\le\operatorname{rank}Z\le r\)。
推论（对本节的用处）：**与 TGA 的差别不是"更多同类项"，而是秩**——\(G=4\) 时目标 Gram 秩 ≤3，故 \(r=3\) 就够；类级目标 \(C=166\) 时精确拟合要求 \(r\ge166\)。

**实测目标谱（同一锚，165 个非零特征值）**：中心化余弦 Gram 的 \(s_1\) 占 34.64/166、\(\operatorname{PR}=17.4\)、rank@50%/90%/99% = **11 / 55 / 106**、最小特征值 \(-3.3\times10^{-8}\)（数值奇异，cond ≈3e31）。因此：
- **精确**拟合需要 166 维，低秩捷径不存在；
- **\(\epsilon\) 拟合**只需 rank@\((1-\epsilon)\) 维：想压掉 99% 能量需 106 维、90% 需 55 维、50% 只需 11 维。平方误差按特征值加权，大特征值主导 ⇒ 该目标的"有效约束"远多于 TGA 的 3 维，但**不是** 166 个等权约束。这条实测谱必须写进判读：**\(L_G\) 显著下降不等于 RSA 上升**，必须直接测 RSA。

**4. C3（接口不变性）。** 由 O6/O7，\(L_G\) 在任何正交 \(R\) 与任何正缩放下逐项不变 ⇒ (a) 桥/中心化不能降低它，(b) 它不与 §2.2.107 的谱收缩对抗（尺度自由），(c) 它与一阶读出修复正交，可独立检验。代价是 \(L_G\) 的极小点有 \(\mathrm{O}(d)\) 规范自由度；但所有极小点在 \(\hat G\) 上等价，而 \(\hat G\) 正是我们要的读数，故不构成退化风险。

**5. C4（目标噪声与地板，设计约束）。** 类均值由 \(n_c\) 行估计，误差 \(\sim\sigma/\sqrt{n_c}\)；\(L_G\) 是平方差，故最优值处的期望**严格为正**（噪声地板），且在 \(\hat G^{\text{txt}}\) 本身由有限行锚拟合时还会再抬高。因此：
- **判据不能用 \(L_G\to0\)**，只用 RSA 的配对变化；
- 需要**收缩**：\(M^{sh}_c=(1-\beta_c)M_c+\beta_c\bar M\)，\(\beta_c=\lambda/(n_c+\lambda)\)，把低计数类拉向全局均值（等价于把它们的 Gram 行拉向"与所有类等高相关"，是**有偏但低方差**的估计）；锚侧保持原值，因此存在系统性偏差，\(\lambda\) 必须由初始 \(L_G\) 与 RSA 的对照读出，而不是凭经验设定；
- 反向风险：锚侧噪声会被"学进去"，所以必须同时报 **held-out 行上的 RSA**（当前 `--class-rsa` 就用全部 active 行类均值，需改成 fit/hold 分半再报）。

**6. 候选臂（预注册草案，未实现、未跑）。** 基座 = C358 配方（p0h init、B=1、g=4、100 步、lr 2e-4、centered 读出、桥不接读出、`shared_concept_weight .1`）。唯一新增变量：`--class-gram-weight w`（opt-in，默认 0）+ `--class-gram-eta .05`、`--class-gram-shrink 8`、`--class-gram-min-count 2`。
门禁：
- **G1** centered 零样本 ≥ C358 的 4.74×（不降超过 0.3× 绝对）；
- **G2a/G2d** 同 §2.2.108（拟合读出、无标签 instance MRR）；
- **G3（新，主）** RSA 在**训练流**（89 类/3916 对，SE .031，有功效分辨 1.3×）≥ **1.3×** C358 的 .1255（即 ≥.163），且两臂差值的保守 CI（各臂留一类刀切 SE 平方和开方）下界 >0；eval1024 的 38 类口径功效不足，只作旁证；
- **G4** \(L_G\) 与记忆覆盖率（\(n_c\ge1\) 的类数）入日志，无 NaN；
- **G5** 步时 ≤1.15× C358（记忆 166×256 fp32 = 170 KB，Gram 166² = 0.11 MB，成本可忽略）。
分支：G3 过且 G1/G2 不降 ⇒ 二阶目标可用，推 200 步；G3 过但 G1 降 ⇒ 语义目标与一阶读出争容量，需要权重/课程；G3 不过而 \(L_G\) 明显下降 ⇒ 命中 C2 的 \(\epsilon\)-rank 现象（只拟合了头部 11 维），提高有效约束（增大 \(C\)、加类间 margin、或换用 Gram 的秩加权损失）。

**6. 实现状态（2026-12-14，opt-in 默认关闭）。** `model/optin/class_gram_memory.py`（`ClassGramMemory`：EMA 写入 + 读取保梯度 + 收缩 + 去共模余弦 Gram）已接线：
- 配置 `class_gram_weight/eta/min_count/shrink/eps`，CLI `--class-gram-*`，`model/jepa.py` 在 `class_gram_weight>0` 时创建（缺 `shared_concept_*` 锚则 fail-closed），`training/losses.py` 调 `loss()` 后 `observe()`，`loss_contrib_class_gram` 进归因表；
- 单元测试 `tests/test_class_gram_memory.py` 9 项通过（首次观测 η=1、未出现的类不衰减、Gram 相同损失=0、正交不变、梯度只经当前类、min_count 门、收缩有限、参数 fail-closed）；
- `tiny`/`--data synthetic` CPU 冒烟 4 步：`class_gram_valid=1`、覆盖类数 4→7、`loss_contrib_class_gram` .034–.082，无 NaN；checkpoint 双向兼容（有/无 `class_gram` buffer 的 ckpt 与开/关该 flag 的模型三种组合都能加载，旧 ckpt 从零记忆开始）。

**7. D6（平权平方误差与 RSA 反向排序 ⇒ 逆谱加权，实测 + 已实现）。** 在 eval_fixed_1024 的 101 类上，用 C366 s300 的类均值 Gram（学生）与同一批类的锚行 Gram（目标）做谱带截断：

| 量 | 数值 |
|---|---|
| 学生 vs 目标（全谱） | MSE **.0734**、RSA **.0839** |
| 学生截到 top-5 / 11 / 22 / 44 | RSA .0760 / .0847 / .0854 / .0843（top-5 已保留 90%） |
| 目标截到 top-5 / 11 / 22 | 自 RSA .765 / .892 / .959；到全目标的 MSE .0762 / .0775 / .0774 |
| 目标 rank@50/90/99% | 13 / 49 / 83 |

关键读数：**目标的 top-22 截断对全目标的 MSE 是 .0774（比学生的 .0734 更差），但 RSA 是 .959（比学生的 .0839 好 11×）** ⇒ **低平方误差不必是高 RSA 解，两者可以反向排序**。所以直接优化 \(C^{-2}\sum(E_{cc'})^2\) 不能保证把 RSA 推上去（这正是 C364 只跑平权版的否决理由）。

**加权形式（已实现，`--class-gram-spectral-balance`）。** 设 \(G^\star=U\Lambda U^\top\)、相对地板 \(\epsilon=\rho\lambda_{\max}\)、\(w_k=1/\max(\lambda_k,\epsilon)^2\) 并归一化到均值 1，令 \(M=U\mathrm{diag}(w)U^\top\)，损失
\[
L_\rho=\frac{1}{C^2}\sum_{cc'}E_{cc'}(ME)_{cc'},\qquad E=G^{\text{img}}-G^{\text{star}} .
\tag{109.6}
\]
性质（`tests/test_class_gram_memory.py` 13 项全过）：
- **零集不变**：\(L_\rho=0\iff E=0\)；
- **\(\rho=1\Rightarrow M=I\)**：逐位退化为旧的 `mean(E²)`（默认 `spectral_balance=0` 亦走旧路径，默认行为不变）；
- **相对误差同权**：对单方向误差 \(E=\delta\lambda_k u_ku_k^\top\)（\(\lambda_k\ge\epsilon\)），\(L_\rho=\delta^2\) 与 \(k\) 无关；平权版本是 \(\delta^2\lambda_k^2\)（实测头部/尾部比 ~6400）；
- **地板只压不放大**：\(\lambda_k<\epsilon\) 的方向权重 \(<1\)，所以奇异/近奇异目标（锚 Gram 的 \(\lambda_{\min}\approx-3\times10^{-8}\)）有界、无 inf；
- **不改梯度方向**：\(M\) 只由**冻结锚侧**计算且 detach，学生梯度仍是 \(2M E\) 的谱重排；
- 正交/尺度不变性沿用 O6/O7（Gram 由余弦构成）。

**边界**：\(L_\rho\) 是 RSA 的**代理**而不是等价物（Spearman 是秩统计，不可微）；\(\rho\) 无理论最优值（默认 0.01 = 忽略低于 1% λ_max 的方向，若真信号活在地板之下则本损失看不见）；未在训练中验证；不改变 C2 关于"精确拟合需满秩"的结论。

**8. C3a/C3b（Gram 匹配决定不了首阶读出；Lean 已过）。** 上文 C3 说"接口对 Gram 免疫"，这里给出它的**对偶**，它决定 C364 的门禁怎么设：

- **C3a**（`gram_mul_orthogonal`）：对任意类均值矩阵 \(W\) 与正交 \(R\)，\((WR^\top)(WR^\top)^\top=WW^\top\)。即"所有行做同一个正交变换"不改 Gram（中心化后同理）。
- **C3b**（`readout_not_gram_determined`）：存在正交锚 \(a=e_0\)、\(b=e_1\) 与图像行 \(x=b\)，使 \(\langle a,b\rangle=0\)、\(\|a\|=\|b\|=1\)（配置 \(\{a,b\}\) 与 \(\{b,a\}\) 的 Gram 完全相同），但 \(\langle x,a\rangle=0<\langle x,b\rangle=1\) ⇒ 最近锚行是 \(b\) 而不是 \(a\)。

⇒ **类均值 Gram 匹配对正交群不变，而固定锚下的首阶读出不是**：Gram 对齐留下一个 \(\mathrm{O}(d)\) 规范自由度，读出的坐标必须由别的机制（桥/中心化/监督）来钉住。工程含义：C364 的 G1（读出）只能是"不许降"，不能期望它被 Gram 目标推高；反过来 C358 的桥把读出从 1.93× 抬到 11.80× 而 RSA 不动（§2.2.108），两个通道互相独立。**边界**：C3b 只是二维反例，不证明高维下读出与 Gram 的定量关系；也不排除联合目标（Gram + 类级读出）同时推进两者。

**9. D7（C364 实测：机制被估计噪声卡住；Lean 之外的经验否决）。** 300 步、weight .1、逆谱加权 ρ=.01（EXIT=0，5.0 s/step），同 draw `eval_fixed_1024`：

| 读数 | p0h | 基座 C366 s300 | C364 cg010 |
|---|---:|---:|---:|
| centered（×机会） | 0.73 | 5.24 | 4.83 |
| fitted（×机会） | 6.53 | 7.92 | 7.79 |
| PR/d | .0760 | .0682 | .0677 |
| instance MRR | .0335 | .0449 | .0429 |
| RSA（38 类） | .0765 | .1081 | **.1160**（SE .064，Δ CI 跨 0） |

- **G3（RSA ≥1.3× 基座）未过**（.116 < .1405）；G1/G2a/G2d 全过。
- **损失被压下去了**：`class_gram_mse` .852→**.055（−94%）**，覆盖率 .036→.874。
- **但记忆的 RSA proxy 仍低**：终值 .059。当时另记“从 ckpt 按 counts≥1/4/8/16 读记忆 RSA=.049/.064/.109/.214”，但原始输出未留档且 ckpt 已删，**不作为可复核证据**（见下文“证据留档更正”）。

**机制解释的边界（2026-12-14 谱分解后更正）。** “失效点就是类均值样本量”在当时只是**量级假设**，不是已证结论。若各类行近似独立、各维方差为 \(\sigma^2\)，则
\[
\mathbb E\|\hat\mu_c-\mu_c\|^2=\frac{d\sigma^2}{n_c},
\tag{109.7}
\]
但本行独立性、\(\sigma/\|\mu_c\|\approx1\) 与“类间距离同量级”均未在本 run 测量；连续图文行的相关性还会降低有效 \(n_c\)。因此 (109.7) 只能说明小 \(n_c\) 下噪声不可忽略，**不能**单独推出“只有头部可估、尾部纯噪声”，也不能证明逆谱加权就是被噪声击败。

**10. D8（C364 head/tail 分解：变化小、头部集中只是点估计，尾部不可独立解释）。** 用同一 38 类 eval 特征、固定教师谱子空间做 top-r/tail Spearman，并补留一类刀切。C366→C364 的 full RSA .1081→.1160（Δ=.0079）；top3 .1042→.1154、top10 .1036→.1131，而 tail1 .0528→.0526、tail5 −.0998→−.0993、tail10 −.0500→−.0564、tail22 −.0288→−.0272。预注册的**保守 Δ CI（两臂刀切 SE 平方和）全部跨 0**，故 G3 失败，且不能宣称 \(\epsilon\)-rank 已被统计确认。利用同删类顺序的配对差只作敏感诊断：full Δ=.0079（CI [−.0010,+.0169]）、top3 +.0112（[+.0000,+.0223]）、top10 +.0095（[+.0001,+.0189]），所有 tail 的 CI 跨 0；这些分段高度相关且未作多重比较。

更重要的是，**top/tail 目标矩阵并不独立**：同一教师上 \(\rho(G_{\rm top3},G_{\rm tail3})=-.408\)、r=5 为 −.523、r=10 为 −.677、r=22 为 −.699，而 \(\rho(G,G_{\rm top})\) 分别 .766/.854/.921/.977。故 tail 的负 RSA 至少部分是头部对比的镜像，不能当作“独立尾部真值未被学到”。半样本中 tail5 的分数却很稳定（C366 −.055/−.057、C364 −.052/−.056），说明也不能简单说“尾部全是随机噪声”；可重复的是与固定教师分段的对比，不是一个可独立优化的尾部结构。

**C364b 裁决：停止（本轮证据下）。** 原拟把 Gram 放到锚 PCA 前 \(r\) 维，以把逐维均方噪声从 \(d\sigma^2/n_c\) 降到 \(r\sigma^2/n_c\)；该代数收益成立，但它同时丢弃投影外结构、进一步强调 top 成分。当前既没有“尾部存在独立可拟合信号”的证据，也没有低秩投影提高 RSA 的实验依据，因此不实现、不训练；“显式尾加权 / 1/λ 加权”同理暂停，不能把 (109.7) 当作放大尾部权重的理由。这里的“停止”是**当前证据与预算下的优先级裁决**，不是数学上证明低秩 Gram 永远无效。若未来要重启，必须先在高计数类或独立大样本上证明：(i) 存在稳定且与头部解耦的 tail 目标；(ii) 投影/尾加权在 held-out 类上提高 RSA，再重新预注册。

**标签口径复核。** gate 的 `gold` 是 caption 中**第一个**词表词，`present` 才是多词集合。用 `--label-mode present`（所有含该词的 active 行、类可重叠、≥8 行/类）得到 100 类，split-half 可靠性提高到 .33–.36（gold 38 类为 .18）；full RSA p0h/C366/C364 = .0719/.0768/.0793，C364−C366 Δ=.0026（配对 CI [−.0019,+.0070]，保守 CI 跨 0）。⇒ **首词分配/多词混杂不能解释 C364 的阴性**；但 `present` 类互相重叠，不能当作独立类别的泛化证据。

**跨图词 AP（事后探索，非 Gate；含一次已更正的实现错误）。** 必须先用冻结锚把 pooled \(Z\) 映成 166 个词分数 \(S=ZW^\top/\tau\)，不能把 256 维 latent 直接当词列。同一 887 active 行、91 个 ≥5 正例词上，raw macro AP：p0h **.0346**（1.20× prevalence）→ C366 **.0739**（2.57×）→ C364 .0736（2.56×）；C364−C366 Δ=−.00025，2000 次行配对 95% CI [−.00312,+.00311]。centered（仅减本 eval 887 active 行均值，不是 gate 的 pool 行中心化）：.0340→.0701→.0705，Δ=+.00040，CI [−.00252,+.00294]。⇒ C366 的语义训练使 pooled 跨图词 AP 约翻倍，但 **class-Gram 没有可分辨增量**；两口径 CI 均跨 0。AP 与 C377 的 token-LSE AP 不同，且是事后分析，不得追认为 C364 的预注册判据。首轮内联计算曾误把 latent 维当词列并产生 .035/“raw 小负”的错误结论，已由统一入口 `compare_scores.py` 复算并作废，不得引用旧值。

**证据留档更正。** §9 所记“从 ckpt 读记忆 RSA=.049/.064/.109/.214”没有保存对应原始输出，且 ckpt/buffer 已删除；该组数字降级为未复核的当时观察，不进入机制证据。可复核的训练侧事实仅为 tb 的 `class_gram_rsa_proxy` 终值 .059、MSE .079→.055 与覆盖 .43→.87。

**边界（诚实）。**
1. 已在 0.3B/真实数据上跑 300 步单臂；**没有**观察到达到 G3 的 RSA 收益。单 seed、单 init、单 eval draw，不能排除小效应或其他步数/权重下的效应。
2. C1 只给"偏差不超界"，不给收敛速度/收敛点；\(B\) 是假设不是测量。
3. C2 只对**精确**拟合给下界；\(\epsilon\)-拟合的实际维数由实测谱（11/55/106）决定，不能宣称"任何低维捷径都无效"。
4. C4 的噪声地板只作定性论证（未形式化）；收缩系数 \(\lambda\) 无理论最优值；(109.7) 的独立同方差前提未验证。
5. 目标锚来自文本侧、单一数据集；RSA 本身是秩相关、对单调重标定不敏感，不证明语义接地或生成收益；不证明该损失与 §2.2.106/§2.2.107 的谱约束兼容。
6. 预注册字面 G3 要求**训练流** RSA，但 C366/C364 的训练流特征未导出且 ckpt 已删，故字面 G3 始终未判定；能判定的是 eval 代理 G3 未达。

---

<a id="sec-2.2.45"></a>
#### 2.2.45 累积特征 Bank 替代 InfoNCE 负样本：读出恒等式、矩截断与可证伪边界（DEV；纯矩替代已否定，原型/RFF 未实施）

> **状态（2026-12-12）：数学推导完成；C232 通用只读探针与 7 项测试完成，未新增生产损失/配置/checkpoint。** 同队列真实学生头/FIFO 检验否定了“纯二阶矩 Bank 可替代 InfoNCE 负键”的候选；原型/GMM 与 RFF 仍未实施、未训练。回答的问题来自一个直觉：$\bar M$ 能用 $(n,\mu,C)$ 在 $B=1$ 下做反塌缩，能否用同类的“累积特征 Bank”替代 $B$ 个样本在 InfoNCE 中的作用。结论分三层：
>
> 1. **query 侧梯度确实只需要一个负键分布的读出**：$\nabla_q L=s(1-p_+)(\mathbb E_{p^-}[k]-k_+)$。所以“不存样本、只存累积特征”在这一侧有严格定义，不是空想。
> 2. **纯 $(n,\mu,\Sigma)$ 矩 Bank 只是该读出的二阶截断**：每 query 的梯度至多落在 3 维子空间，完全塌缩是“正损失但零梯度”的驻点，且存在同一 $(n,\mu,\Sigma)$、不同真实 softmax 的多模态反例。它不能替代 InfoNCE 的 hard negative，只能作为廉价的均匀性/反塌缩代理。
> 3. **要保留 hard negative，需要原型/GMM 或高分辨率核均值（RFF）**；但 Bank 只替代负侧。$B>1$ 还提供“别的样本的正键作为本样本的负键”以及“别的 query 的正拉力”，严格 $B=1,g=1$ 时这两项 Bank 恢复不了。现有精确队列（信息严格多于任何矩/素描 Bank）在 100–300 步内都没有把 held-out 跨模态身份写进 $Z$，因此不能把 Bank 当作对齐的主方案。
>
> 本节不证明任何训练收益、收敛或语义对齐；纯矩 Bank 作为“InfoNCE 替代”的路线先在第 3 节标记为**理论死路**，并在第 11 节被 C232 真实队列检验否定（限于该 checkpoint/头/FIFO/温度与数据规模，不声称所有分布普适）。原型/RFF 作为“负侧反塌缩”候选保留，但必须先过第 9 节的实验门禁。

**1. 记号与当前事实。** 取单位 query $q\in\mathbb R^d$、正键 $k_+\in\mathbb R^d$、负键多重集 $\mathcal K^-=\{k_j\}_{j=1}^{n}$，温度倒数 $s=1/\tau>0$。记

$$
Z^-=\sum_{j=1}^{n}e^{s q^\top k_j},\qquad
Z=e^{s q^\top k_+}+Z^-,\qquad
L=-\log\frac{e^{s q^\top k_+}}{Z}. \tag{BK-1}
$$

当前仓库的 InfoNCE（[sample_contrast.py](file:///home/simon-ma/JEPA/model/sample_contrast.py)）已经在 $B=1$ 下用“当前 $g$ 个 microbatch 的 pooled Z + FIFO/target 队列”定义，$g=4$ 时每步有 4 个 query/正键，严格 $g=1$ 时队列仍提供负键。因此本节的“$B=1$ 不能用 InfoNCE”应精确理解为“$B=1$ 时缺少足够的具体负键和交叉正拉力”，而不是损失无定义。

**2. 精确读出恒等式（BK-2）。** 令 $p_+=e^{s q^\top k_+}/Z$、$p_j=e^{s q^\top k_j}/Z$、$p^-_j=p_j/(1-p_+)$，则

$$
\nabla_q L
=s\Bigl(p_+k_+ + \sum_{j=1}^{n}p_jk_j\Bigr)-s k_+
=s(1-p_+)\bigl(\mathbb E_{p^-}[k]-k_+\bigr), \tag{BK-2}
$$

其中 $\mathbb E_{p^-}[k]=\sum_jp^-_jk_j$ 是负键在 softmax 倾斜分布下的均值。等价地，

$$
\nabla_q\log Z^-=s\,\mathbb E_{p^-}[k],\qquad
1-p_+=\sigma\bigl(\log Z^- - s q^\top k_+\bigr). \tag{BK-3}
$$

**边界。** 式 (BK-2) 说明 Bank 只需要回答“给定 $q$，负键的倾斜均值是什么”，不需要逐个负键的 logit；这正好解释了为什么 key 侧可以全部 detach。但它**不提供**逐负键的 logit、也不提供 key 侧梯度，因此不能通过 Bank 训练一个 key 编码器；它只对当前 query 的反传路径成立。若当前正键也被放进 Bank，则中心化后的正残差可能为零，Bank 必须只累积历史负键，并在 optimizer step 末提交（与 [§2.2.18](active.md#sec-2.2.18) 的队列语义一致）。

**3. 二阶矩 Bank：$(n,\mu,\Sigma)$ 的闭式读出。** 设 Bank 保存

$$
\mu=\frac1n\sum_{j=1}^{n}k_j,\qquad
\Sigma=\frac1n\sum_{j=1}^{n}(k_j-\mu)(k_j-\mu)^\top, \tag{BK-4}
$$

其中 $\Sigma$ 是总体协方差（与 `CumulativeMemoryBank` 的 $C/n$ 同口径）。把负键看作高斯 $k\sim\mathcal N(\mu,\Sigma)$，得到的是**定义在矩上的代理**，不是真实 softmax 的上下界；若键受单位球面约束，这个高斯模型只是二阶 cumulant 近似，不是真实球面分布。此时

$$
Z^-_{\rm mom}=n\exp\!\left(s q^\top\mu+\frac{s^2}{2}q^\top\Sigma q\right),\qquad
\mathbb E_{p^-}[k]=\mu+s\Sigma q, \tag{BK-5}
$$

$$
\boxed{
L_{\rm mom}=\operatorname{softplus}\!\left(\log n+s q^\top\mu+\frac{s^2}{2}q^\top\Sigma q-s q^\top k_+\right)
} \tag{BK-6}
$$

$$
\nabla_q L_{\rm mom}=\sigma(m)\,s\,(\mu+s\Sigma q-k_+),\qquad
m=\log n+s q^\top\mu+\frac{s^2}{2}q^\top\Sigma q-s q^\top k_+. \tag{BK-7}
$$

作为 cumulant 展开，$\log\mathbb E e^{s q^\top k}=s q^\top\mu+\frac{s^2}{2}q^\top\Sigma q+O(s^3)$，故 $\mathbb E_{p^-}[k]=\mu+s\Sigma q+O(s^2)$。这是对 $s$ 的截断，不是对 $n$ 的截断；实际 $\tau=0.07$ 时 $s\approx14$，$O(s^3)$ 项不能视为小量，矩 Bank 只在键分布近似高斯时才是好近似。若用 EMA 矩，$n_\alpha$ 是分数计数（[§2.2.14.26](dev.md#sec-2.2.14.26) 的 R26.5 已给出秩反例），式 (BK-6) 的 $\log n$ 只能当尺度参数或改用固定容量，不能解释为有限样本的真实配分。

由此直接得到三条边界。

**命题 BK-1（梯度张成至多 3 维）。** 对任意 $q$，

$$
\nabla_q L_{\rm mom}\in\operatorname{span}\{k_+,\mu,\Sigma q\}. \tag{BK-8}
$$

因此单个 query 的负侧排斥方向至多 3 个；$B=1$ 每步一个 query 时，矩 Bank 不可能提供 $B$ 个具体负键的方向分辨率。它只能做“按 $\mu$ 去共模 + 沿 $\Sigma q$ 的协方差排斥”，与 [§2.2.26](active.md#sec-2.2.26) 的队列均值中心化、以及现有 variance/cov 项高度重叠。

**命题 BK-2（完全塌缩是正损失驻点）。** 若所有负键都等于某个 $k$，且 $k_+=k$，则 $\mu=k$、$\Sigma=0$、$m=\log n$，于是

$$
L_{\rm mom}=\operatorname{softplus}(\log n)>0,\qquad
\nabla_q L_{\rm mom}=0. \tag{BK-9}
$$

也就是说，**损失为正不等于能逃逸**。这与“常数批的协方差梯度为零”同源；矩 Bank 自身没有离开完全塌缩的机制，必须依赖其他反塌缩项或初始化多样性。

**命题 BK-3（矩碰撞）。** $L_{\rm mom}$ 与 $\nabla_q L_{\rm mom}$ 只依赖 $(n,\mu,\Sigma)$。因此任意两个负键多重集只要有相同的 $(n,\mu,\Sigma)$，对**所有** $q$ 给出相同的 Bank 损失与梯度。一个具体的 $d=2$ 反例：取

$$
A=\{\pm e_1,\pm e_2\},\qquad
B=\left\{\pm\frac{e_1+e_2}{\sqrt2},\ \pm\frac{e_1-e_2}{\sqrt2}\right\}. \tag{BK-10}
$$

两者都有 $n=4$、$\mu=0$、$\Sigma=2I$；在 $q=e_1$、$s=1$ 时，真实配分分别为

$$
Z^-_A=2\cosh 1+2\approx5.09,\qquad
Z^-_B=4\cosh(1/\sqrt2)\approx4.51, \tag{BK-11}
$$

而 Bank 对两者给出同一个 $Z^-_{\rm mom}=4e$。这说明矩 Bank 无法区分“四方向均匀”与“旋转 45° 的四方向”，而后者正是 hard-negative 结构所在。式 (BK-11) 是数值见证（Python 测试），不作 Lean 的超越不等式证明；Lean 只证“Bank 输出只依赖矩”这一不变性。

**高阶矩为什么救不了。** 现有 $\bar M$ 还保存边际 $M_3,M_4$，但 softmax 配分的三阶 cumulant 是 $q^{\otimes3}\!\cdot\kappa_3$，需要**联合**三阶张量，而不是逐坐标的边际向量；联合三阶张量是 $O(d^3)$（$d=256$ 约 $1.7\times10^7$ 项，$d=768$ 约 $4.5\times10^8$ 项），联合四阶是 $O(d^4)$，与 [§2.2.13.5](dev.md#sec-2.2.13.5) 的记录一致。因此“继续加阶”不是当前格式下的可行路线。矩 Bank 的实际定位只能是**廉价的负侧均匀性代理**，不是 InfoNCE 的替代。

**4. 原型/GMM Bank：保留 hard negative 的累积结构。** 设 Bank 保存 $K$ 个原型 $(n_c,m_c,\Sigma_c)_{c=1}^{K}$，$n_c>0$，并把它解释为负键分布的混合高斯：

$$
Z^-_{\rm mix}=\sum_{c=1}^{K}n_c\exp\!\left(s q^\top m_c+\frac{s^2}{2}q^\top\Sigma_cq\right),\qquad
\pi_c=\frac{n_c\exp(\cdot)}{Z^-_{\rm mix}}, \tag{BK-12}
$$

$$
\mathbb E_{p^-}[k]=\sum_{c=1}^{K}\pi_c\,(m_c+s\Sigma_cq),\qquad
L_{\rm mix}=\operatorname{softplus}\!\left(\log Z^-_{\rm mix}-s q^\top k_+\right). \tag{BK-13}
$$

**命题 BK-4（混合梯度张成）。** 若各原型共享同一个 $\Sigma$，则

$$
\nabla_q L_{\rm mix}\in\operatorname{span}\{k_+,\,m_1,\dots,m_K,\,\Sigma q\}, \tag{BK-14}
$$

至多 $K+2$ 维；若每个原型各有 $\Sigma_c$，则至多 $2K+1$ 维。与矩 Bank 的 3 维相比，原型 Bank 用 $K$ 个离散方向换回了 hard-negative 分辨率。低温 $\tau=0.07$ 时 softmax 由最近的 $m_c$ 主导，$\pi_c$ 近似 one-hot，这正是“最硬负例”的累积近似。

**更新规则。** $B=1$ 时每步只有一条 target key $k$（detach）。硬分配 $c^*=\arg\min_c\|k-m_c\|^2$，然后对第 $c^*$ 个原型做 Chan 合并：

$$
n_{c^*}\leftarrow n_{c^*}+1,\qquad
m_{c^*}\leftarrow m_{c^*}+\frac{k-m_{c^*}}{n_{c^*}},\qquad
\Sigma_{c^*}\leftarrow\text{Chan 协方差更新}. \tag{BK-15}
$$

也可以用 soft responsibility $\pi_c$ 做加权 Chan 更新。分配不可微，但 key 本来就 detach，不影响 query 侧反传。$K$ 必须固定上限，不能随数据增长；可以用“合并最近原型/剪枝低计数原型”控制容量。原型的计数是历史 replay 的计数，不是当前分布的独立样本数；原型会随编码器漂移而陈旧，分配噪声还会制造假硬负例。这些边界与 [§2.2.14.26](dev.md#sec-2.2.14.26) 的方向原型命题包一致，`DirectionPrototypeMemory.lean` 只覆盖固定历史键直接进入表示梯度的代数，不覆盖原型分配、版本或语义正确性。

**完全塌缩边界。** 若所有 $m_c$ 都等于 $k$、所有 $\Sigma_c=0$、且 $k_+=k$，则 $L_{\rm mix}=\operatorname{softplus}(\log\sum_cn_c)>0$ 但 $\nabla_qL_{\rm mix}=0$，与 BK-2 同构。原型 Bank 只有在原型彼此不同、且 query 不等于所有原型时才有非零排斥；初始化多样性和 anti-collapse 仍然必要。

**5. RFF/核均值 Bank：最符合“只存累积特征”的形式。** 对单位 $q,k$，

$$
q^\top k=1-\frac12\|q-k\|^2
\quad\Longrightarrow\quad
e^{s q^\top k}=e^s e^{-\frac{s}{2}\|q-k\|^2}. \tag{BK-16}
$$

因此 InfoNCE 的分母就是键分布在带宽 $1/s$ 的高斯核下的核均值嵌入乘以 $n e^s$。这里的 $Z^-_{\rm rff}$ 估计的是**键分布的期望配分**，不是有限 $n$ 个键的经验配分；后者在低温下由最近键主导，前者是平滑均值。取随机 Fourier 特征

$$
\phi_j(x)=\sqrt{\frac{2}{m}}\cos(w_j^\top x+b_j),\qquad
w_j\sim\mathcal N(0,sI),\quad b_j\sim U[0,2\pi], \tag{BK-17}
$$

则 $\mathbb E[\phi(q)^\top\phi(k)]=e^{-\frac{s}{2}\|q-k\|^2}$（Bochner 定理；prose，不在 Lean 内）。Bank 只存

$$
\bar\phi=\frac1n\sum_{j=1}^{n}\phi(k_j)\in\mathbb R^m, \tag{BK-18}
$$

读出为

$$
Z^-_{\rm rff}\approx n e^s\,\phi(q)^\top\bar\phi,\qquad
L_{\rm rff}=\operatorname{softplus}\!\left(\log n+s+\log(\phi(q)^\top\bar\phi)-s q^\top k_+\right). \tag{BK-19}
$$

矩 Bank 是同一核均值读出在高斯闭合/二阶 cumulant 下的特例；RFF 用 $m$ 个特征提高分辨率，原型用 $K$ 个局部均值提高分辨率，三者是同一“负分布读出”家族的不同截断。

**命题 BK-5（RFF 读出梯度张成）。** 若 $\phi(q)^\top\bar\phi>0$，则

$$
\nabla_q L_{\rm rff}=\sigma(m)\,s\left(
\frac{J_\phi(q)^\top\bar\phi}{\phi(q)^\top\bar\phi}-k_+
\right),\qquad
J_\phi(q)^\top\bar\phi=-\sqrt{\frac{2}{m}}\sum_{j=1}^{m}\bar\phi_j\sin(w_j^\top q+b_j)\,w_j, \tag{BK-20}
$$

故梯度落在 $\operatorname{span}\{k_+,w_1,\dots,w_m\}$ 内，至多 $m+1$ 维。状态 $O(m)$，合并是加权均值，精确且 $B=1$ 友好；[§2.2.14.26](dev.md#sec-2.2.14.26) 的 R26.6–R26.9 与 `RFFMeanMemory.lean` 已覆盖均值合并与单样本方向导数。

**边界。** (i) 式 (BK-19) 的 $\log(\phi(q)^\top\bar\phi)$ 可能因有限 $m$ 的非正估计而无定义，必须加正性保护并记录；保护会改变损失零集，不能声称精确 softmax 语义。(ii) $\tau=0.07$ 时 $w$ 的标准差约 $\sqrt{s}\approx3.78$，核带宽约 $0.26$；核均值是**平滑平均**，而经验 softmax 由最近键主导，$m$ 不够大时恰好在最硬负例处低估峰值。RFF 的一阶误差是 $O(1/\sqrt m)$，但 softmax 是比值，峰值误差不能只按一阶界解释；这是开放问题，不是“$m$ 足够大就等价”。(iii) 特征频率/相位/版本必须固定并随 checkpoint 保存，否则历史 $\bar\phi$ 不能与当前特征合并；这与 R26.10 的 $\phi_*$ 版本约束相同。

**6. Bank 只替代负侧：$B>1$ 还有什么。** 式 (BK-2) 的正键项 $-s k_+$ 是唯一携带“哪个样本配哪个样本”的项；$\mathbb E_{p^-}[k]$ 对负键的置换不变，也不知道键来自哪个样本。因此任何 Bank（矩、原型、RFF、甚至精确队列）都只能提供**排斥/均匀性**，不能教配对。更具体地，$B>1$ 的一个 step 提供三件事：

1. 其他样本的键作为本样本的负键；
2. 其他 query 各自的正拉力；
3. 交叉项：样本 $i$ 的正键同时是样本 $j$ 的负键。

严格 $B=1,g=1$ 时，Bank 只能恢复第 1 项；第 2、3 项需要“同一 step 内同时存在多个 query”，Bank 无法恢复（$B=1,g=4$ 的当前窗口有 4 个 query，能部分提供第 2、3 项，但仍是逐 microbatch 的部分窗口，且相邻样本可能相关）。所以即使 Bank 精确复现了负分布，严格 $g=1$ 的 InfoNCE 几何仍比 $B>1$ 少了两类耦合。这是信息结构差异，不是存储容量差异。

**与现有证据的关系（经验边界，不是定理）。** P1 300 步、C208 100 步、P1-EMA、TMRD、CPD、TGA 都是“对比损失/蒸馏损失正常下降，但 held-out 跨模态检索或 $Z$ 探针不迁移”（[§2.2.18](active.md#sec-2.2.18)、[§2.2.19](active.md#sec-2.2.19)、[§2.2.20](active.md#sec-2.2.20)、[§2.2.21](active.md#sec-2.2.21)、[§2.2.22](active.md#sec-2.2.22)）。这些都是**真实键**的队列/记忆，信息严格多于任何矩或有限素描 Bank；它们没有解决的正是正侧身份信号。把真实键压成 Bank 不会创造缺失的正侧信息，因此不能把“换一种更省存储的 Bank”当作对齐主方案。该证据只覆盖单 seed、100–300 步、特定 init/数据/配方，不否定更长训练、其他正侧目标或更大的候选集。

**7. Lean 命题包（计划）。** 复用 `Encoder/PairedContrastive.lean`（InfoNCE 有限行代数）、`AntiCollapse/SecondOrder/RFFMeanMemory.lean`（R26.6–R26.9）、`DirectionPrototypeMemory.lean`（固定历史键的二次型方向导数）与 `SampleQueueReg.lean`（队列反塌缩零集）。新增最小命题：

| 名称（计划） | 内容 | 不覆盖 |
|---|---|---|
| `tiltedMeanGrad_eq` | 式 (BK-2)/(BK-3)：有限键 logsumexp 对 $q$ 的梯度等于 $s(1-p_+)(\mathbb E_{p^-}[k]-k_+)$ | 编码器 Jacobian、key 侧梯度、DDP |
| `momentSurrogate_grad_span` | 式 (BK-8)：梯度落在 $\operatorname{span}\{k_+,\mu,\Sigma q\}$ | 参数梯度非零、优化动力学 |
| `momentSurrogate_collapse_stationary` | 式 (BK-9)：完全塌缩时损失正、梯度零 | 其他塌缩形态、随机梯度 |
| `momentSurrogate_eq_of_moments` | Bank 输出只依赖 $(n,\mu,\Sigma)$；同矩不同多重集给出相同输出 | 真实 softmax 的差异（数值见证） |
| `mixtureSurrogate_grad_span` | 式 (BK-14)：混合读出的梯度张成 | 原型分配、陈旧性 |
| `mixtureSurrogate_collapse_stationary` | 所有原型相同且 $k_+=m_c$ 时损失正、梯度零 | 原型初始化、合并策略 |
| `kernelPartition_eq_exp_neg_dist` | 式 (BK-16)：单位向量上 $e^{s q^\top k}=e^s e^{-\frac{s}{2}\|q-k\|^2}$ | RFF 期望、有限 $m$ 误差 |
| `rffReadout_grad` | 式 (BK-20)：余弦特征读出的显式梯度 | 正性保护、低温柔软分辨率 |
| `rffMean_merge` | 式 (BK-18)：同一固定 $\phi$ 下加权均值精确合并（复用 R26.7） | EMA 分数计数、版本迁移 |

**明确未形式化**：Bochner 定理与 RFF 无偏性、有限 $m$ 的 softmax 峰值误差、低温柔软分辨率、原型分配的稳定性/陈旧性、跨 rank 归并、autograd 经过编码器、优化器更新、收敛、语义与检索收益。式 (BK-11) 的超越不等式用 Python 数值测试；Lean 只证不变性与有限代数。

**8. 成本与三档。** 所有 Bank 都只作用于**样本级 pooled Z**，不是 token 行；token 级矩的 $n$ 是位置数，不能直接当样本级负键计数。当前 `CumulativeMemoryBank` 的 `token/h/psi` 空间没有样本级 pooled 空间，若接入需要新增空间键与 checkpoint 格式版本，不能把 token 矩直接复用。

| Bank | 状态 | 每 query 计算 | $d=256$ 量级 | $d=768$ 量级 | GPU 友善 |
|---|---:|---|---:|---:|---|
| 二阶矩 | $O(d^2)$ | $O(d^2)$ matmul | 65k 浮点，~0.26 MB | 590k，~2.4 MB | 是（fp32，关 autocast） |
| 原型 $K$（仅均值） | $O(Kd)$ | $O(Kd)$ 分配 + softmax | $K=256$：65k，~0.26 MB | 196k，~0.8 MB | 是（matmul+argmin） |
| 原型 $K$（满协方差） | $O(Kd^2)$ | $O(Kd^2)$ | $K=64$：4.2M，~17 MB | 37.7M，~151 MB | 需谨慎；建议共享/对角协方差 |
| RFF | $O(m)$ | $O(md)$ 特征 + $O(m)$ 读出 | $m=1024$：262k MAC/行 | 786k MAC/行 | 是（逐元素 cos） |

三档共用同一实现，只由配置切换 $K/m$；不新增架构模块、不引入 batch 统计、不做 $d^3$ 张量。小档 CPU tiny 可跑；中/大档只需把 Bank 放在 pooled 样本级，成本与 token 数无关。

**9. 实验门禁与停止条件。** **执行状态（2026-12-12）：第 1 步已由 C232 完成，结果见第 11 节；主门禁失败，未进入第 2 步，也未启动训练 A/B。** 原计划顺序保留如下：

1. **同队列双读出（0 新状态）**：在现有 `sample_contrast` 队列上，同时计算完整 softmax InfoNCE 与矩 Bank 读出 $L_{\rm mom}$，比较两者的 query 梯度余弦、损失轨迹和 100 步训练效果。若矩读出的梯度与现有 variance/cov 项近似共线、或训练后 held-out 无增量，则**纯矩 Bank 线停止**，不扫权重。
2. **矩 Bank 作为辅助反塌缩**：若第 1 步有增量，再把 $L_{\rm mom}$ 作为辅助项，与现有 variance/cov 做同 init、同数据的 100 步 A/B；报告的是**相对 variance/cov 的增量**，不是总 loss 下降。
3. **原型 Bank**：只在前两步显示负侧仍有空间时启动。$K=64$–$256$，target Z 空间，流式 Chan，固定 $K$，不接可学习头；$B=1/g=4$ 与严格 $g=1$ 各 100 步；对照为 control、完整队列 InfoNCE、矩 Bank。预注册 held-out cross $R^2$/top1、direct own−other、CE32/source16、token PR/dead；若 held-out cross top1 未达预注册增量，停止，不延长、不扫 $K$。
4. **RFF Bank**：只在没有可学习投影头、且 $m$ 足够大时考虑；$m=256$–$1024$，必须记录 $\phi(q)^\top\bar\phi\le0$ 的比例和正性保护次数；若保护频繁或低温柔软分辨率导致 top1 不改善，停止。
5. **共同门禁**：任何 Bank 都不得只报训练损失；必须同时报告 held-out 跨模态检索、direct own−other、CE/source、token PR/dead、梯度范数、墙钟与状态大小。若 Bank 只在训练窗口有效、held-out 不迁移，按 [§2.2.18](active.md#sec-2.2.18) 的同类阴性处理，记录为负结果，不保留“再调一调”的默认开关。

**10. 明确不声称。** 不声称 Bank 能创建跨模态对齐、能替代 $B>1$ 的完整几何、或与 InfoNCE 等价；不声称有限 $m$ 的 RFF 足够、原型分配稳定、陈旧原型安全、或矩 Bank 在所有数据上无效。矩 Bank 可能是一个廉价的负侧均匀性代理，但这是**反塌缩目标**，不是对齐目标；其收益必须由第 9 节的 A/B 证明，不能由式 (BK-2) 的恒等式推出。

**11. C232 同队列双读出：真实学生头/FIFO 否定（2026-12-12，无新训练损失）。** 完整协议、逐 query JSON 与复现命令见 [C232 报告](../experiments/2026-12-12_c232-moment-bank-readout/README.md)。由于 C208 原 ckpt 已清理，先用同代码、同 C66-LIF init、同参数复跑 C208 等价 100 步（exit 0、step100、FIFO=400），只恢复训练后的独立 MLP128 头与队列；这不是独立 seed 或新训练臂。通用只读实现为 [`probe_moment_bank_readout.py`](../dev/probe_moment_bank_readout.py)，BK-2/BK-7 与 autograd 对拍及 7 项测试通过。

主协议：256 条 eval pooled 行，当前训练头投影为 query/正键，负键为同一 400 行 FIFO 的当前头投影，未中心化，$s=1/0.07$；梯度在 L2 归一化切空间比较。mean-only 使用自己的一阶配分 $m_\mu=\log n+sq^\top\mu-sq^\top k_+$，不借用含 $\Sigma q$ 的 $p_{\rm mom}$。

| 协议 | 方向 | cos 中位 / p10 | $\|g_{\rm mom}\|/\|g_{\rm exact}\|$ | 相对误差：矩 / mean | 损失差：矩 / mean | ESS |
|---|---|---:|---:|---:|---:|---:|
| eval query + FIFO | i2t | 0.095 / −0.025 | 2.63 | 2.71 / 0.90 | +0.39 / −2.64 | 17.3 |
| eval query + FIFO | t2i | 0.461 / 0.396 | 2.06 | 1.86 / 0.88 | +0.70 / −2.36 | 25.3 |
| FIFO 自身行、排除自己的正键 | i2t | 0.368 / 0.039 | 4.02 | 3.68 / 0.88 | +5.45 / −3.93 | 54.0 |
| FIFO 自身行、排除自己的正键 | t2i | 0.362 / 0.053 | 3.60 | 3.42 / 0.89 | +4.79 / −3.58 | 44.7 |

训练分布 query + 同一 FIFO 也给出 i2t/t2i cos≈0.079/0.455，排除“只是 eval 分布外推”。固定精确 $p_+$ 后，方向余弦仍只有约 0.095/0.461（FIFO-eval）与 0.368/0.362（FIFO-self）；因此失败不只是标量配分校准，$\mu+s\Sigma q$ 也没有捕获精确倾斜均值的方向。$q^\top\Sigma q$ 在 FIFO-self 中位约 0.11，经 $s^2/2\approx102$ 放大后严重高估高斯配分；协方差项在这些真实头上**比 mean-only 更差**。

必须同时记录相反的简单情形：同一 eval 流的严格因果历史窗口只有 $M=32$ 个负键时，学生头空间 ESS≈31/32（近乎均匀），矩/精确梯度 cos≈1.000、相对误差约 0.006/0.0001。这不是矩恢复了 hard negative，而是 $p^-$ 近似均匀、$\mathbb E_{p^-}[k]\approx\mu$ 且 $s\Sigma q$ 很小。中心化使 ESS 降至约 8，矩相对误差升至 0.221/0.195，但仍未同时通过预设的全部余弦/范数/损失阈值；真实 FIFO 中心化后仍失败。

**结论边界。** C232 否定的是“在该训练头/FIFO、$\tau=0.07$、400 行规模与数据域上，用单一全局高斯二阶矩替代精确负键读出”的工程候选，并给出“均匀区近似准确、尖峰区失效”的机制证据。它不是所有温度/分布/原型/RFF 的不可能性定理，也不证明 mean-only 作为独立反塌缩目标无效。按预注册不启动矩损失 100 步 A/B、不扫权重/温度/队列。原型/GMM 必须保存局部方向或局部协方差，RFF 必须另证低温峰值分辨率；两者仍只替代负侧，不提供正侧配对身份。

---

<a id="sec-2.2.156"></a>
#### 2.2.156 教师锚定流式帧：目标替换、帧分分解与在线 buffer（DEV；Lean T2 已过；opt-in 实现；C542 实测：估计器与批量解等价，训练期帧折损 0.68/0.32 ⇒ 不作部署路径）

**当前口径（2026-12-16 06:20，先读这段；下文是推导与历史读数）**

- **部署读出（两个方向对称，各自留在自己的教师空间）**：图像前端 \(\to\) 教师图像 pooler，与离线**教师文本**库做跨空间 CSLS；文本前端 \(\to\) 教师文本 pooler，与离线**教师图像**库做跨空间 CSLS。**不要**把一侧投进对方空间（那会低 17pp，§6y.21）。
- **读出层是冻结的随机子网（§6y.22，2026-12-16 修正）**：`*_embed_mean`（连接器输出）与 `*_frontend_mean`（连接器 + 8 块 frontend）在 6 个不同 ckpt 上**逐位相同**（\(\max|\Delta|=0\)，head/final 差 \(.48\)–\(1.99\)），`image_embed_mean` 由 ckpt 的 `proj` 权重作用于缓存塔 token 复算得到（cos \(.99997\)）。\(\Rightarrow\) 本节的强读数是**冻结特征图上的线性可读性**，不是训练后 \(Z\) 的可读性；"每 ckpt 定帧"在部署层上是伪需求（帧与 ckpt 无关），per-ckpt 只对 head/core 有意义。层置换（p0h，跨空间，8 划分）：`embed` \(.7654/.2200\)、`frontend` \(.7449/.1621\)、`head` \(.6680/.1003\)、`final` \(.6248/.0947\)，embed 相对 frontend \(+.0205/+.0579\)、8/8，两侧解耦；C542-A（no-mask）frontend \(.7129/.7762\to\) precore \(.6116/.7057\to\) final \(.5573/.6802\) 单调变差。**再往上一层仍单调**：冻结塔 token-mean（768）在 512 行 fit256/eval256 上为 \(.7656/.0879\)（\(\lambda=.01\)）、\(.7642/.1001\)（\(\lambda=.1\)），相对 frontend \(+.1001/+.0352\)（8/8、7/8）\(\Rightarrow\) 从预训练塔出发，随机连接器 \(\to\) 随机 8 块 \(\to\) 训练 head \(\to\) 训练 core **单调变差**，这条线上一切非预训练模块都是净损失；塔层是纯教师侧的线性对齐（与 \(Z\) 无关），但它对所有 ckpt/run 通用。
- **读数**：图像方向单侧 CSLS \(.719\pm.009\) @1k（8/8 划分 ≥.70，占上限 .859），库 10k 为 \(.3926\)（占上限 .684）；文本方向配对 \(.7764\pm.0031\)、n=4096 为 \(.7832\)（占上限 **.915**）、库 10k 为 \(.5059\)（占上限 **.825**）。**文本方向依赖非默认调用**：C542 两臂带 `--native-text-no-mask 1`，p0h 默认 masked 时同协议只有 \(.1621\)（frontend）/\(.2200\)（embed）\(\Rightarrow\) 不能当作默认协议的部署数字。
- **标定**：训练后一次前向 + \(\le2\)k 干净配对行；\(\lambda\) 按侧（图像 .01–.03、文本 .03–.1）；CSLS 的 \(k\) **按方向**：图像 \(k=5\)–\(10\)，文本 \(k=10\)（10k 库上重标定，\(k=10\) 比 \(k=5\) 高 \(+1.0\)pp）。部署层因冻结而与 ckpt 无关，标定只需**每个 init 一次**。
- **已否决（不再立项）**：训练期在线帧、两段读出、投对方空间、非线性/核帧、低秩化/一致性正则/白化/CCA、检索上下文的线性融合、跨 ckpt 复用帧（对训练层）。
- **前端解冻门已结算（C543，§6y.23，2026-12-16）**：p0h + 100 步的唯一变量 `--freeze-frontend-img/txt 0` 使 frontend \(.7129/.7762\to.7266/.6024\)（i2t \(+.0137\)、8/8；t2i \(-.1738\)、0/8）、precore \(-.0820/-.5741\)、final \(-.1215/-.6483\)（均 0/8），`text_final` PR \(11.44\to1.08\)、`image_final` \(33.95\to1.43\)；两臂 loss 曲线几乎重合（\(3.61/5.41/7.12/7.72/6.80\) 对 \(3.61/5.69/7.17/7.68/6.71\)）\(\Rightarrow\) 塌缩在**秩**不在 loss，冻结随机前端在本配方里同时充当反塌缩稳定器。\(\Rightarrow\) **部署配方必须保留 `freeze_frontend_*`**，本节"原生 \(Z\)"只能指冻结特征图；训练前端的中间折中（只解冻 1–2 块 / 低 LR）未测，需新预注册。
- **待测**：跨域迁移；C542-A 上的 `embed` 层重导出（需 GPU）。

**起点（只读复核，2026-12-16）。** §6v/§6w 显示：把两侧 pooled \(Z\) 各用一个 ridge 线性映射投到**冻结教师 pooler 空间**，再用留出配对行做检索，C 臂 final/precore/frontend 为 \(.232/.275/.356\)（512/512，\(\lambda=.01\)，教师上限 \(.823\)），p0h+推理 no-mask 为 \(.166/.226/.387\)（无训练），同权重 masked 只有 \(.019\)；同样的配对统计在 \(Z\) 空间内做 CCA 只有 \(.004\)–\(.016\)。本节的目的是把这条**读数**做成在线 buffer，并写清它能说明什么、不能说明什么。

**定义。** 学生 pooled \(z_i,z_t\in\mathbb R^d\)（\(d=256\)），冻结教师 pooler \(t_i,t_t\in\mathbb R^m\)（\(m=768\)）。逐样本累加
\[
\Sigma_{zz}^{(s)}\leftarrow \rho\Sigma_{zz}^{(s)}+(1-\rho)z_sz_s^\top,\qquad
\Sigma_{zt}^{(s)}\leftarrow \rho\Sigma_{zt}^{(s)}+(1-\rho)z_st_s^\top,\quad s\in\{i,t\},
\]
并累加 \(\sum z_s,\sum t_s\)。refresh 时取去偏质量 \(\mu_{\rm mass}=n\)（\(\rho=1\)）或 \(1-\rho^n\)（\(\rho<1\)），按
\[
z_s^{\rm c}=(z_s-\hat\mu_{z_s})/\hat\sigma_{z_s},\quad t_s^{\rm c}=t_s-\hat\mu_{t_s},\qquad
W_s=\Sigma_{z^cz^c}^{(s)}\bigl(\Sigma_{z^cz^c}^{(s)}+\lambda\,\mathrm{tr}(\Sigma_{z^cz^c}^{(s)})/d\,I\bigr)^{-1}
\]
读出。评分是 \(\cos(z_iW_i,\ z_tW_t)\)。\(W_s\) 是 **buffer 而非参数**：不产生梯度、不进优化器、不改 \(Z\)。

**T1（估计器：目标替换不改变 P3/P4）。** 固定 \(z\) 侧，\(W_s\) 就是 §2.2.155 P3 的岭最优解，只是目标由另一模态 \(Z\) 换成教师 \(t_s\)。P3 的闭式最优与增益、P4 的逐样本可累加性对**任意目标分布**成立，故在线估计不需要新定理；矩阵版按坐标逐项应用一维结论。边界：中心化/标准化是输入仿射变换，其风险不被 P3 覆盖（§2.2.93 N2 的 nuisance 放大提醒）；经验上只做非配对中心化的 top1 只有 \(.0052\)（\(2\times\) chance），说明收益不是去共模。

**T2（帧分 = 教师分 + 残差项；Lean `TeacherAnchor`）。** 记 \(u=t_i^{\rm c},v=t_t^{\rm c}\)，\(e_i=z_iW_i-u,\ e_t=z_tW_t-v\)。则
\[
\langle z_iW_i,z_tW_t\rangle=\langle u,v\rangle+\langle e_i,v\rangle+\langle u,e_t\rangle+\langle e_i,e_t\rangle,
\]
\[
\bigl|\langle z_iW_i,z_tW_t\rangle-\langle u,v\rangle\bigr|\le \|e_i\|\|v\|+\|u\|\|e_t\|+\|e_i\|\|e_t\|.
\]
单位教师对且两侧残差 \(\le\varepsilon\) 时界为 \(2\varepsilon+\varepsilon^2\)。**这条界是“帧不能凭空创造对齐”的正式版本**：教师对强不蕴含帧分高；文本侧残差大（masked 分支）时帧分可以接近 0。它也解释了 §6v 的实测：两侧各自与真教师的配对 cosine 为 \(.64\)，但 pred↔pred 只有 \(.225\)，低于真配对的 \(.355\)——两侧残差不共享。

**T3（协议前提，经验）。** 教师目标必须与部署读出同协议：`native_text_no_mask` + `native_pool_text_last_nomask`。masked 文本分支映到 no-mask 教师只有 \(.019\pm.003\)（对照 no-mask \(.166\pm.008\)）；这不是估计器问题，而是 T2 中 \(e_t\) 过大。**方向性细化（§6y.2）**：把两侧分开后，masked ckpt 的**图像侧**单侧读数为 \(.520\)（对照 C 的 \(.516\)，差 \(\le.004\)），只有**文本侧**从 \(.570\) 崩到 \(.046\) ⇒ 协议前提只约束**文本→图像**方向；“图像 Z \(\to\) 帧 \(\to\) 查离线教师文本库”在 masked ckpt 上同样到 \(.58\)。**跨 5 ckpt 横向**（C537-C/A_mirror/zb_ctrl13/zb_ssd13/ssd_freeze200，统一口径）图像→教师文本库为 \(.455/.454/.482/.472/.483\)（CSLS \(.584/.584/.613/.598/.612\)），文本→教师图像库为 \(.581/.041/.042/.057/.041\) ⇒ 图像侧**普遍可用**；过去据双侧判死的 \(.0635\)（§6t）与 \(.019\)（§6v）把图像侧可用与文本侧崩塌混在一起，both-flags 训练买到的是双向能力而非图像侧能力。

**T4（读出侧：低秩化与一致性正则有害，hubness 校正有效；经验，§6y）。** 记两侧预测 \(p_i=z_iW_i\)、\(p_t=z_tW_t\)，原始评分为 \(S_{ij}=\cos(p_i^{(j)},p_t^{(j)})\)（行/列分别为图/文）。四条负结果把 \(W_s\) 的解空间压死了：(a) 加配对一致性项 \(\mu\|p_i-p_t\|^2\)（联合岭）随 \(\mu=0.3/1/3\) 单调恶化 \(.268\to.249/.204/.006\)（p0h 上 $\mu=.3$ 持平）；(b) 目标先投教师 CCA 的 \(r\) 维子空间（\(r=16/32/64/128\)）为 \(.105/.140/.150/.146\)；(c) 在 pred 上再做配对 CCA（\(k=64\)）为 \(.034\)；(d) 同侧白化 \(\Sigma_{pp}^{-1/2}\) 使两侧掉到 \(.051\)。⇒ 对应不是低秩可提炼的，两侧残差 \(e_i,e_t\) 的**不共享**是结构性的（T2 的分解决定它不能靠惩罚项消掉），且帧输出的各向异性属于信号。**读出层（单侧，§6y.3，统一口径 `dev/probe.py teacher_frame`）**：图像 \(Z\to\) 帧 \(\to\) 离线教师文本库在 final/precore/frontend 上为 \(.455/.515/.583\)（C，fit512，CSLS 后 \(.584/.631/.699\)）与 \(.399/.474/.590\)（p0h，fit2048，CSLS 后 \(.562/.625/.723\)），占教师上限的 \(66/72/79\%\)（C）与 \(67/74/86\%\)（p0h）——**必须用“学生 CSLS / 教师 CSLS”同 k 口径**，教师上限也从 \(.804/.749\) 抬到 \(.881/.841\) ⇒ **帧应建在 frontend 而非 final**，这是纯读出侧改动（不改 token 级 \(Z\)、不改模型）；**部署限定**：frontend pooled 目前只在导出脚本里由 forward hook 抓 head 输入后做 masked mean 得到，部署需在 head 前暴露 token 并加一个**无参数 mean-pool 分支**。**跨层拼接无增益**：frontend+head+final 在 p0h 为 \(.600\to.717\)（单层 \(.590\to.723\)）、C537-C 为 \(.582\to.694\)（单层 \(.583\to.699\)）⇒ frontend 单层已含其他层的可对齐信息，部署只需一个 \(1024\times768\) 映射。**标定 λ 随 $n/d$ 走（frontend）**：$n/d\ge2$（p0h）在 $\lambda=.003$–$.03$ 平坦（CSLS $.721$–$.723$）、$\lambda\ge.1$ 退化；$n/d<1$（C537-C，$d=1024$/$n=512$）必须放大到 $.03$–$.1$ 才到 $.716$–$.718$（占上限 $81.4\%$，$\lambda=.01$ 只有 $.699$）⇒ 行数不足可用 λ 部分补偿，C 的 frontend 偏低有相当部分是正则没调；规则：$n/d\ge2$ 用 $.01$，$n/d<1$ 用 $.03$–$.1$，$\lambda\ge.3$ 两侧退化。**标定 λ 随 $n/d$ 走（frontend）**：$n/d\ge2$（p0h）在 $\lambda=.003$–$.03$ 平坦（CSLS $.721$–$.723$）、$\lambda\ge.1$ 退化；$n/d<1$（C537-C，$d=1024$/$n=512$）必须放大到 $.03$–$.1$ 才到 $.716$–$.718$（占上限 $81.4\%$，$\lambda=.01$ 只有 $.699$）⇒ 行数不足可用 λ 部分补偿，C 的 frontend 偏低有相当部分是正则没调；规则：$n/d\ge2$ 用 $.01$，$n/d<1$ 用 $.03$–$.1$，$\lambda\ge.3$ 两侧退化。**λ 可无标签自动选（`--lam-select`）**：从标定行切 25% 做内层验证、扫 λ 后用全量重拟合；8 划分下 C537-C 自动选中 $[.1,.03,1.0,.1,.1,.3,.03,.1]$，读数 $.709$（占上限 $80.7\%$）对固定 $.01$ 的 $.697$（$79.3\%$）；p0h 选 $.003$，$.721$（$85.7\%$）对固定 $.01$ 的 $.723$（$86.0\%$）⇒ 欠定有小增益、充足持平，不需要 eval 标签。**λ 可无标签自动选（`--lam-select`）**：从标定行切 25% 做内层验证、扫 λ 后用全量重拟合；8 划分下 C537-C 自动选中 $[.1,.03,1.0,.1,.1,.3,.03,.1]$，读数 $.709$（占上限 $80.7\%$）对固定 $.01$ 的 $.697$（$79.3\%$）；p0h 选 $.003$，$.721$（$85.7\%$）对固定 $.01$ 的 $.723$（$86.0\%$）⇒ 欠定有小增益、充足持平，不需要 eval 标签。**库规模（矩形检索）**：p0h frontend（fit2048/query512）库 $1024$ 时学生 $.593\to.712$、教师上限 CSLS $.834$（占 $85.4\%$）；库 $2048$ 时 $.507\to.612$、上限 $.775$（占 $79.0\%$）⇒ 库翻倍绝对掉 $14\%$，但占上限只掉 $6$ 个百分点（教师同步衰减）⇒ 帧无额外库规模敏感性，$G_l$ 应以“相对比例仍 $\sim0.7+$”而非绝对读数为判据。**标定 λ 随 $n/d$ 走（frontend）**：$n/d\ge2$（p0h）在 $\lambda=.003$–$.03$ 平坦（CSLS $.721$–$.723$）、$\lambda\ge.1$ 退化；$n/d<1$（C537-C，$d=1024$/$n=512$）必须放大到 $.03$–$.1$ 才到 $.716$–$.718$（占上限 $81.4\%$，$\lambda=.01$ 只有 $.699$）⇒ 行数不足可用 λ 部分补偿，C 的 frontend 偏低有相当部分是正则没调；规则：$n/d\ge2$ 用 $.01$，$n/d<1$ 用 $.03$–$.1$，$\lambda\ge.3$ 两侧退化。**标定 λ 随 $n/d$ 走（frontend）**：$n/d\ge2$（p0h）在 $\lambda=.003$–$.03$ 平坦（CSLS $.721$–$.723$）、$\lambda\ge.1$ 退化；$n/d<1$（C537-C，$d=1024$/$n=512$）必须放大到 $.03$–$.1$ 才到 $.716$–$.718$（占上限 $81.4\%$，$\lambda=.01$ 只有 $.699$）⇒ 行数不足可用 λ 部分补偿，C 的 frontend 偏低有相当部分是正则没调；规则：$n/d\ge2$ 用 $.01$，$n/d<1$ 用 $.03$–$.1$，$\lambda\ge.3$ 两侧退化。**库规模（矩形检索）**：p0h frontend（fit2048/query512）库 $1024$ 时学生 $.593\to.712$、教师上限 CSLS $.834$（占 $85.4\%$）；库 $2048$ 时 $.507\to.612$、上限 $.775$（占 $79.0\%$）⇒ 库翻倍绝对掉 $14\%$，但占上限只掉 $6$ 个百分点（教师同步衰减）⇒ 帧无额外库规模敏感性，$G_l$ 应以“相对比例仍 $\sim0.7+$”而非绝对读数为判据。**标定预算**（p0h frontend，eval1024）：$256/512/1024/1536/2048$ 行为 $.383/.473/.570/.585/.590$，CSLS 后 $.485/.594/.691/.720/.723$ ⇒ 饱和在 $\sim1.5$–$2$k 配对行（final 层 $d=256$ 在 512 行即饱和）；因此可用帧应来自**训练后一次前向扫描的 post-hoc 标定**，而不是在线累积（100 步仅 400 对，落在 256–512 行档）。**口径警示**：探索期脚本 `csls_deploy.py` 用更大 gallery + gallery 自身均值 + i2t/t2i 取优，会把 p0h frontend 单侧抬到 \(.752\to.806\)（表观“98% 上限”）；该数字仅作参照，结论一律用统一口径（\(.590\to.723\)）。**跨 ckpt 复用（§6y.5）**：教师冻结，故复用等价于“两个 ckpt 的 Z 坐标相同”。C537-C 与 A_mirror（同数据/seed/100 步、只差文本协议）的图像 Z 余弦 \(.991\)、文本 Z \(.888\)；图像侧帧跨用仍有 \(.328/.264\)（同 ckpt \(.441/.445\)，掉 \(25\)–\(40\%\)），文本侧跨用崩到 \(.004\) ⇒ **每 ckpt 必须重标定**（成本是一次前向 + 2k 行 ridge），复用只在权重漂移极小时对图像→文本方向可用。**补（frontend）**：两臂的 `image_frontend_mean` **逐位相同**（$\max|\Delta|=0$）、frontend 帧跨 ckpt 复用零损失（$.594=.594$），而 precore/final 的 $\max|\Delta|$ 为 $.17/.45$ ⇒ **漂移源是共享 core（及其上游 head），不是图像前端**；若 encoder 未变，frontend 帧可零损失复用。**补（frontend）**：两臂的 `image_frontend_mean` **逐位相同**（$\max|\Delta|=0$）、frontend 帧跨 ckpt 复用零损失（$.594=.594$），而 precore/final 的 $\max|\Delta|$ 为 $.17/.45$ ⇒ **漂移源是共享 core（及其上游 head），不是图像前端**；若 encoder 未变，frontend 帧可零损失复用。**容量侧**：图像 \(Z\to\) 教师的留出 \(R^2=.341\)、cos \(=.624\)；独立误差下预测配对 cos 应为 \(.139\)，实测 \(.217\)、真教师 \(.361\) ⇒ 误差部分相关但远不足以恢复教师自身相似度，单侧读出（\(.53\)–\(.68\)）已接近容量上限。唯一正增益是 hubness 校正
\[
\tilde S_{ij}=2S_{ij}-\frac1k\sum_{j'\in \mathrm{NN}_k(i)}S_{ij'}-\frac1k\sum_{i'\in \mathrm{NN}_k(j)}S_{i'j},
\]
\(k=10\) 时 \(.268\to.324\)（\(+21\%\)）；它只改 \(S\)、不动 \(W\)，故不改变 T1/T2 的任何前提。**部署读出的定义据此更新为 \(\tilde S\)**，主读数取单侧（图像 \(Z\to\) 帧 \(\to\) 查离线教师文本库：\(.526\to.581\)；文本库可离线预计算，图像不可）。**边界**：$\tilde S$ 是 transductive 的（只用到 gallery 的无标签近邻均值）；\(k\) 与 gallery 规模耦合，3 万条真实库下的 \(k\) 未标定；本条是经验事实，不含新定理。

**T5（在线帧实测：估计器等价，折损全在观测行；经验，C542）。** 100 步、400 对、\(\lambda=.01\)、decay\(=1\) 的 A/B（A 不建帧，`experiments/2026-12-16_c542-teacher-anchor-100`）：raw \(Z\) 配对 top1 两臂都在机会水平（\(.002/.001\)），B 的训练期帧双侧 \(.0273/.0186\)（CSLS \(.0303/.0225\)），只有按 fit 行中心化的教师上限 \(.7324\) 的 **\(3.7\%\)**；单侧"图像 \(Z\to\) 帧 \(\to\) 查离线教师文本库"为 \(.2148\)（CSLS5 \(.2891\)），仍低于同层同 \(n\) 离线帧的 \(.3174\)（\(.4385\)）。**估计器无罪**：用 `StreamingTeacherAnchor` 本体在 B 的 fit 前 400 行上仿真（chunk\({}=1/4/16/400\)）与批式 `fit_teacher_anchor` **逐位相同**（图 \(.3174/.4385\)、文 \(.1670/.2178\)）⇒ G4 的 \(0.20\) 比值来自"训练行（增强视图、仅 400 行、\(Z\) 仍在漂移）vs 评测行（干净视图）"，不是实现缺陷，也不应靠调 \(\lambda\)/refresh 掩盖。**折损是均匀的弱映射**：教师命中余弦在 ckpt 帧上是 \(.4727/.1817\)（图/文），离线 \(n=400\) 为 \(.5850/.2524\)、\(n=2048\) 为 \(.7055/.3962\)；若训练期教师与导出教师读出口错位，应看到 §6v 负对照那种 \(.019\) 量级崩塌，而不是 20–30% 的均匀折损。**层**：同 \(n\) 下 frontend 恒高于 final（\(.4609/.5684\) vs \(.3174/.4385\) @400；\(.5898/.7275\) vs \(.4102/.5645\) @2048），且 A/B 的 `image_frontend_mean` **逐位相同**（\(\max|\Delta|=0\)，final 为 \(.2534\)）⇒ 可部署读出（frontend post-hoc 帧 + CSLS \(k=5\)，占上限 \(.8693\)）与训练臂无关。**结论**：训练期帧**不作部署路径**，§2.2.156 应读作"可在线观测的标定缓冲"而非训练收益项；帧是**部署期一次前向 + \(\le2\)k 干净配对行**的标定部件，T2 的残差界不因在线化而改善。**库规模（\(G_l\) 执行，同域 512→5120）**：学生单侧 CSLS 为 \(.777/.691/.604/.488\)、增益 \(+16.0\%/+16.4\%/+20.2\%/+21.9\%\)、占教师 CSLS 上限 \(.886/.863/.807/.731\)（教师上限同步 \(.877\to.668\)）⇒ 判据（增益 \(\ge15\%\)、绝对 \(\ge.25\)）通过，且增益随 \(N\) **单调上升** ⇒ CSLS 不需要随 \(N\) 重标定 \(k\)；但绝对读数掉 \(37\%\)，故 \(G_d\) 的绝对阈值（\(.70\)）只在 \(\sim1\)k 库成立，大库部署须改为"占上限 \(\ge.70\) + 绝对 \(\ge.25\)"。**文本侧（同实验 A 臂，§6y.9）**：文本 query → 离线教师**图像**库在 frontend/mean 上 \(n{=}4096\)、\(\lambda{=}.1\) 为 \(.5420\to.6504\)（占上限 \(.8564\) 的 \(75.7\%\)）；**池化 mean 最优**（last/max 在 \(n{=}2048\) 为 \(.4062/.3848\) 对 \(.5459\)），**行预算未饱和**（\(.3887\to.5459\to.6289\) @1024/2048/4096），**\(\lambda\) 必须按侧定**（同 \(n{=}4096\)、同 \(d\)、同 \(n/d\) 下图像 frontend 要 \(.01\)–\(.03\)、文本 frontend 要 \(.03\)–\(.1\)，\(\lambda{=}.1\) 在图像侧退化到 \(.7109\)）⇒ §6y.3 的"只按 \(n/d\)"规则修正为"按侧 + 按 \(n/d\)"。**上限是容量不是标定**：图像前端留出 \(R^2{=}.70\)、文本前端 \(.27\)（p0h 初始化只有 \(.02\)，读出 \(.07\)–\(.09\)，约训练后的 \(1/7\)）⇒ 文本方向可训练但 100 步只买到图像侧约三分之一容量，帧侧再调只剩 \(+2.5\) 个百分点，能动的只有 head/core 的目标/结构（与协议）。**冻结范围修正（C542 s400，2026-12-16 05:10）**：两臂 `text_frontend_*` **逐位相同**（\(\max|\Delta|=0\)）、`image_frontend` 只有 bf16 噪声级差异，而 `text_precore/final` 差 \(1.07/1.22\) ⇒ **两个前端都是冻结塔**（`--freeze-text-tower 1 --freeze-frontend-txt/img 1`），只有 head/core 在训练；\(.27\) 是**冻结文本塔 masked-mean 读出**的上限，"训练文本前端"不成路线。同口径 512/512 初判：400 步对 `text_final/precore` 的 \(R^2\) 只改 \(+0.001/+0.0004\)；**已按 4096 行协议结算（C542 §9.2）**：`text_frontend` 的 \(R^2\) 两臂完全相同（.2686，冻结塔）、读数 .6504 对 .6494，`text_final` 为 .2232 对 .2217（略降）⇒ **D2 成立**（CSLS <.67 且 \(R^2\)<.30），文本侧容量是信息上限而非训练不足。**G_c 的廉价路径关闭（§6y.12，λ 匹配）**：把近邻 caption 的教师文本均值线性拼进查询，在任何 \(\lambda\) 下都不优于直连（检索读数 \(.5117\) 对 \(.5605\)，\(R^2\) 只在 \(\lambda{=}1\) 打平 \(+0.001\)），仅上下文的预测器全程最差（\(R^2\approx.16\)）⇒ 近邻均值只是同一信息的平滑版本，**不互补**；\(G_c\) 若仍立项只能走"学习式 reader 读 top-k 离散 caption"，目前无正证据支持，且 §6y.11 已排除非线性容量增益。**部署读数的方差（§6y.13，8 划分）**：图像前端 → 教师文本库在 n=2048 的子集平均为 \(.7190\pm.0094\)（min .7041、max .7314、**8/8 划分 ≥.70**，占上限 .859），文本前端 → 教师图像库为 \(.6011\pm.0072\)（n=2048）⇒ 单点 \(.7275\) 是偏好子集，部署读数应报**子集平均**；\(G_d\) 的 .70 门稳健。**方向对称性（§6y.14）**：同一流上文本→图像库的占上限在库 512/1024/2048/5120 为 \(.790/.710/.651/.547\)，图像→文本为 \(.886/.863/.807/.731\) ⇒ 两方向都过 \(G_l\)（5k 增益 \(+37\%\)、top1 \(.373\)），但文本方向随库衰减更快，大库部署应把该方向库控制在 \(\le2\)k。**文本方向的两段读出（§6y.15）**：`Z_text →(学生帧) 教师文本 →(第二段) 教师图像` 在 n=2048 的配对 8 划分子集上比直连稳定高 \(+.0250\pm.0029\)（8/8 全胜；直连 \(.5999\pm.0081\)、链式 \(.6249\pm.0098\)），n=4096 为 \(.5596/.6719\) 对 \(.5420/.6504\)；最优为 \(\lambda_{\rm student}{=}.03,\lambda_{\rm teacher}{=}.1\)，\(\lambda_{\rm teacher}\ge1\) 退化。机制同 §6y.10：第二段惩罚落在教师坐标里，等价于直连单 λ 族取不到的结构化正则；代价是多存一个 \(768\times768\) 映射，仍不需要训练。**库规模上两段仍更好**：库 512/1024/2048/5120 上 chain 为 \(.7246/.6289/.5195/.3945\)、direct 为 \(.7070/.5977/.5059/.3730\)，占上限 \(.810/.747/.668/.579\) 对 \(.790/.710/.651/.547\) ⇒ 文本方向部署形态定为两段。**\(G_l\) 在 10k/15k 结算（§6y.16）**：库 10240 时图像→文本为 \(.3926\)（增益 \(+21.1\%\)、占上限 \(.684\)）、文本→图像两段为 \(.3262\)（\(+41.5\%\)、占上限 \(.532\)），15360 时为 \(.3359\)（\(.656\)）与 \(.2754\)（\(.495\)）⇒ \(G_l\) 在原始 10k 判据上**通过**；文本方向在大库下相对能力不足（占上限 \(.50\)–\(.53\)），两段只能补 \(+3.2\)pp。**两段读出的部署契约（§6y.17）**：`--save-chain` 输出 `mz1/sz1/w1 + mz2/sz2/w2`，部署侧 `t=((z-mz1)/sz1)w1; p=((t-mz2)/sz2)w2` 后做 CSLS，独立复算与进程内读数**逐位一致**（.5596/.6719）⇒ 与 §6y.4 的单侧读出同属可交付部署件。**文本方向的瓶颈（§6y.18）**：两段的第 1 段（文本→教师文本）是瓶颈——\(R^2\) 在 frontend/precore/final 上为 \(.6667/.5427/.5261\)、cos 为 \(.8212/.7402/.7278\)，链式读数同步 \(.6729/.5840/.5615\) ⇒ **head/core 训练使第 1 段单调变差**；第 2 段在真教师文本输入下为 \(.7734\)，链式保留 \(87\%\)，剩余 \(13\%\) 全来自第 1 段误差。与 §6y.9（\(R^2{=}.27\)）、§6y.11（非线性无效）一起构成三条独立证据 ⇒ **任何模型内部改动都无法提升文本→图像方向**，要提升只能换/训练文本塔本身（超出本路线）；链式最优第一段 \(\lambda=.01\)（\(.01\)–\(.03\) 平坦）。**更早的池化层（§6y.20，前瞻）**：p0h 四层在同协议下单调——`image_embed_mean` 的 \(R^2{=}.7100\)、读出 \(.6348/.7441\)，frontend \(.6596\)/\(.6055/.7109\)、head \(.5430\)、final \(.4637\)；embed 上 poly2 再高 \(+2.0\)pp（\(.7637\)）。但 `image_embed_mean` 的产层在当前导出器中已不存在（源码不在工作树）⇒ **不可直接据此改部署**；确认实验为在 C542 上 `--save-tower-means` 重导出，门：`image_tower_mean` 与 frontend 的**配对 8 划分差 \(\ge+.01\) 且 8/8 为正**。**机制是条件数不是信息**：`image_embed_mean → image_frontend_mean` 的线性留出 \(R^2{=}.9743\)，配对检验在 \(\lambda{=}.01/.1\) 下为 \(+.0137\pm.0048\) 与 \(+.0232\pm.0087\)（均 8/8 正）⇒ 期望增益 \(+1.4\)–\(2.3\)pp，与 §6y.10 的链式增益同源；用 frontend 估计 embed 再标定**不能复现**（\(-.0034\)，8 划分 2/8）⇒ 必须用真实更早层。**协议修正（§6y.21，推翻本节文本侧的强弱结论）**：§6y.9–§6y.18 的文本侧数字都是"把预测**投进教师图像空间**"的口径；SigLIP 的原生检索是**跨空间余弦**，正确读法是"文本 \(Z\to\) 教师文本空间 \(\to\) 直接与教师图像库比"。配对 8 划分下跨空间 \(.7764\pm.0031\)，两段 \(.6204\)、投图像空间 \(.6057\)；n=4096 点值 \(.7383/.7832\)（教师上限 \(.8125/.8564\)，占 \(.915\)），库 10k 占上限 \(.825\) ⇒ **文本方向不弱，且在每一档库规模上都优于图像方向**（\(.825\) 对 \(.684\) @10k）。两段读法被支配；§6y.18 的"模型内部改动无用"只在投图像空间口径下成立，跨空间口径下**不需要任何改动**。口径纪律：单侧读出的比较空间必须与部署协议一致。**线性 vs 核（§6y.11）**：同一批 fit4096/eval1024 行上把线性 ridge 换成 degree-2/3 多项式核岭与 RBF 核岭——文本三层**全部不如线性**（`text_frontend` 线性 \(R^2{=}.2686\)、poly2 \(-.0094\)、poly3 \(.1174\)、rbf \(.2494\)；precore/final 同型），图像 frontend 只有 rbf 把 \(R^2\) 从 \(.6839\) 抬到 \(.7077\)、检索读数 \(.7197\) 仍低于 \(\lambda{=}.01\) 线性帧的 \(.7266\) ⇒ **文本侧的 \(.27\) 是信息上限而非线性容量限制**，"非线性/核帧"与"非线性 consumer"均不立项。边界：核容量受 4096 标定行限制，应表述为"该标定规模下的可达上限"。

**T6（帧不增信息：线性消费的函数类被 `Z` 上的线性类包含；Lean `TeacherAnchorReadout`）。** 帧是 `p = zW`（`W : Matrix (Fin m) (Fin d)`，本仓 `d=1024`、`m=768`，C542 实测 `rank W=768`）。对任意读出系数 `a`，
\[
a^\top (Wz) = (W^\top a)^\top z ,
\]
故 \(\{z\mapsto a^\top Wz\}=\{z\mapsto b^\top z: b\in\operatorname{range}(W^\top)\}\)（`frame_readout_mem_linear`）——**帧读出只是 `Z` 上的线性泛函，不新增信息**；且 \(m<d\) 时该函数类被真包含。若 \(w\ne0\)、\(Ww=0\)，则所有帧读数在 \(w\) 上取值为 0，而 \(w^\top w>0\) ⇒ 泛函 \(z\mapsto w^\top z\) 不可达（`frame_readout_blind_on_null`），且 `z` 与 `z+c\,w` 的读数恒相同（`frame_readout_null_invariant`）。**经验对照（§6y.10，C542-A，fit4096/eval1024）**：(i) 目标空间选教师**图像** pooler（hub）为 \(.5928/.7266\)，改为直接学"图→教师文本"只有 \(.4668/.5537\)（直连 λ 全程扫过）⇒ hub 不能换成文本空间；(ii) 链式 \(Z\to\) 教师图像 \(\to\) 教师文本为 \(.4902/.5889\)，比直连最优高 \(+5.0\%/+5.1\%\) 且扫 λ 追不平 ⇒ 这是**结构化正则**（两段各在自己的坐标加惩罚），不是信息增加；(iii) 朴素检索上下文（p 空间 k=10 近邻的教师文本均值）只有 \(.1719/.2139\)，被否决。⇒ **\(G_c\) 的基线必须是当前最优帧读出（图像 hub + CSLS），不是 raw \(Z\)；consumer 要消费"检索结果"而不是 `p` 本身，"把 `p` 喂 decoder"单独不足以构成机制。**

**Lean 映射。** `lean-math/LeanMath/InfoTheory/TeacherAnchor.lean`：`frame_score_decomp`（精确分解）、`frame_score_perturb_le`（非单位界）、`frame_score_perturb_le_unit`（单位对的 \(2\varepsilon+\varepsilon^2\)）；`lake build LeanMath.InfoTheory.TeacherAnchor` 通过（18251 jobs，无 `sorry`）。**T6** 见 `lean-math/LeanMath/InfoTheory/TeacherAnchorReadout.lean`：`frame_readout_mem_linear`、`frame_readout_blind_on_null`、`frame_readout_null_invariant`；`lake build LeanMath.InfoTheory.TeacherAnchorReadout` 通过（18251 jobs，无 `sorry`）。T1 引 `LeanMath.InfoTheory.StreamFrame` 的 `ridge_opt`/`ridge_optimal_le`/`ridge_residual_le_identity`/`ridge_strict`，不重复证明。**本文件不证**：岭回归在真实特征上的泛化、标准化/EMA 的偏差、检索 top1 的单调性、语义 grounding 或下游 reader/decoder 可用性。

**实现（opt-in，默认关闭）。** `model/optin/teacher_anchor.py::StreamingTeacherAnchor`（buffer：四组矩 + 均值/标准差 + 两个 \(d\times m\) 映射；fp64 解、fp32 落盘；`min_rows` 前 `fitted=False`、`apply` 返回 `None`）；`model/config.py` 的 `teacher_anchor_frame{,_lam,_decay,_refresh,_min_rows,_dim}`；`model/jepa.py` 建模块/`apply_teacher_anchor`/旧 ckpt 允许缺失；`training/losses.py` 在教师池已捕获时 `observe`（detach、无梯度；`text_last_nomask` 优先；输入是 **masked token mean**，与导出 `image_final_mean/text_final_mean` 同口径，不跟随 `sample_pool` 的 attn/crossattn）；`dev/export_eval_pooled_features.py --teacher-anchor` 导出 `image_anchor/text_anchor`；`training/train.py` 的 bf16 存档保留 `teacher_anchor.` 为 fp32。关闭时不建模块、不加 buffer、逐位旧路径。**当前约束**：教师捕获复用 native-pool 路径，`native_pool_text_last_nomask=1` 仍要求 `native_pool_distill_weight>0`（config 校验）；要让锚定帧完全独立于 NP，需要单独放宽该校验并补一条无 NP 的冒烟。

**CPU 冒烟（2026-12-16）。** 流式 vs 批量 `fit_teacher_anchor` 的最大绝对差 \(2.3\times10^{-7}\)；模块无参数、无梯度；EMA \(\rho=.99\) 去偏后有限；tiny + Dummy SigLIP 教师一步 forward 后 `rows=1`、`fitted=True`、`W` 有限、`apply` 形状正确；旧 ckpt 缺 `teacher_anchor.*` 可 strict 加载；关闭时 state_dict 无该前缀。`tests/test_native_pool_distill.py` + `tests/test_checkpoint_and_visual.py` 52 项通过。

**预注册（C542，待 GPU）。** A = C537 C 配方（`native_text_no_mask=1`、`native_pool_text_last_nomask=1`、`native_pool_distill_weight=.05`、B=1/g=4、100 步、seed42）；B = A + `--teacher-anchor-frame 1 --teacher-anchor-lam .01 --teacher-anchor-decay 1.0 --teacher-anchor-refresh 10 --teacher-anchor-min-rows 64`。**G0**：两臂 EXIT=0/无 NaN/100 步，B 的 `rows=400`；**G1**：B 从 ckpt 帧导出的 `image_anchor↔text_anchor` 留出 top1 \(\ge 5\times\) raw 且 \(\ge 10\times\) chance（离线同 n=400 参考 \(.20\)–\(.26\)）；**G2**：|B_raw−A_raw| \(\le .005\)（帧不改 raw Z）；**G4**：B 的模型帧与同 n 离线 `fit_teacher_anchor` 的 i2t 比值 \(\in[.3,3]\)。不扫 \(\lambda/\rho/\)refresh；不过 G1 先查协议与 `rows`，不延长。

**边界。** 帧只服务检索/记忆读出；`CrossModalReader` 与 decoder 只收 \(d\) 维 \(Z\)，不能直接消费 768 维教师空间（§6v.6）。DDP 下各 rank 的教师/行不同，帧是 rank-local；默认 `broadcast_buffers=True` 会广播 rank 0 的矩，多卡需显式关闭广播或改为跨 rank 归约（本模块不处理）。100 步/单 seed 只回答“在线估计是否复现离线帧”，不回答长期漂移、跨域或语义 grounding。

---

<a id="sec-2.2.86"></a>
#### 2.2.86 源交换重建 margin：让 decoder 必须使用源模态（DEV，C325 候选）

**问题。** §2.2.76 的 C306 同点生成在 100 步把 own CE 降了约 .16，但 own−mean donor ≈ 0；C315–C324 的 pooled/残差目标也都没有做出 source specificity。共同现象是：decoder 可以由位置、语言先验或类均值满足重建，而不使用源模态。**只要 decoder 对源近似不变，任何加在 Z 上的对比/对齐项都会被"共同解"吸收**（C323 的 3× 方差收缩、C324 的零变化都是这一机制的两种表现）。

**构造（C325）。** 用 FIFO 记忆 bank 存历史 detach 配对 \((Z_I,Z_T)\)，B=1 下提供 donor。对文本目标 \(T\)（clean ids）：

\[
\ell_{\rm own}=\mathrm{CE}\big(D_T(R_{I\to T}),T\big),\qquad
\ell_{\rm don}=\mathrm{CE}\big(D_T(R_{I'\to T}),T\big),
\]
\[
L_{\rm src}={\rm softplus}\big(m+\ell_{\rm own}-\ell_{\rm don}\big),
\]

其中 \(I'\) 是 bank 里的 donor 图像源，target \(T\) 不变；\(R_{I'\to T}\) 只替换源、query 与 target 不变。**两支都保留梯度**：own 分支被压低、donor 分支被抬高，\(\partial L/\partial \ell_{\rm don}<0\)。donor **源 token** detach（不训练历史样本），但 donor 分支的 reader/decoder 参数可回传——这是抬高 donor CE 的唯一途径。总项 \(w_{\rm src}L_{\rm src}\)，默认关闭。

**方向修正（2026-12-14，预注册运行前）。** 首版写成 \(L_{\rm src}={\rm softplus}(m+\ell_{\rm don}-{\rm sg}(\ell_{\rm own}))\)，并声称"只惩罚 donor CE"。该式对 \(\ell_{\rm don}\) 严格**递增**，最小化的唯一方向是**压低** donor CE——等价于要求模型用**错误图像源**重建本样本文本，即训练源不变性，与目标相反；正例 stop-grad 又切断了 \(\ell_{\rm own}\) 上升的补偿路径，因此方向错误无法被抵消。C111 的 logistic 排名 \( \log(1+\sum_a e^{\ell_{\rm own}-\ell_a})\) 方向才是对的。修正后 \(L_{\rm src}\) 对 \(\ell_{\rm don}\) 严格递减，与 C111 同向，并在 gap \(\ge m\) 后饱和（\(\le\log 2\)），因此 own 分支只是有界地重复主 cross CE。Lean `SourceSwapMargin.old_form_strictMono_donor / new_form_strictAnti_donor / new_margin_saturates` 已通过。

**能力边界（关键）。** 若 reader 输出对源**完全**不变，则两支的 CE 是同一函数在同一输入上的取值，\(\ell_{\rm own}=\ell_{\rm don}\) 且两支对参数的梯度相同，\(L_{\rm src}\) 的 gap 项梯度为零。所以本项是**放大器**：它放大已存在的源依赖，不能从严格源不变点创建源依赖。C325 G0 在 qres=0 测到的 .0136 nat 种子依赖是它的前提；真正的"从零创建"需要 source-necessary 构造（候选集内 query 完全相同、源缺失时只能到 \(\log K\) 下限，见 §2.2.79 与并行 C326 线程），二者不可互相替代。

**为什么它不同于 pooled/残差目标。** donor 换了源但 target 不变：铰链直接对"own 与 donor 的 CE 差"定价，而 pooled 相似度目标可以同时抬高 own 与 donor 的相似度（共同解）而不改善差。它针对 C306 的 own−donor≈0 与 C225 的 decoder 源通道≈1e-4 nat；但受上一条边界限制，只在已有非零源依赖时可放大。

**G0 只读诊断（C325，2026-12-14，p0h_s400）。** 在固定 eval 512 上：
- 正确图像源在 8 个候选中的排名 **top1 .094（机会 .125）、MRR .293（机会 .340）**，own−mean donor **−.00012**、own−best donor **+.0014**——正确源低于机会。
- token 通道 Δ（置换源−正确源）**+.00017** CI [−.00116,+.00158]；latent img2txt Δ **−.027** CI [−.190,+.138]、txt2img **+.008** CI [−.127,+.141]；flow `cond_shuf/own` 1.0115。
- **decoder 正对照**：干净文本 Z 的 CE 6.047，Z 置零后 8.726（+2.68）——decoder 会用 Z，不是容量问题。
- **reader 汇聚是瓶颈**：换源时 image token Z 平均绝对变化约 .505（token 范数 15.2），reader 输出只变化 **.0376**；把 reader 的 attention 输出整体置零，CE 只变 **.0003**。query 残差置零后 own−donor Δ 升到 **+.0136**，但 zero-attention 反而改善 CE **−.054**，attention gain 1/2/4 的 Δ 仅 .0136/.0143/.0147。
- image token 同位置跨图像余弦 **.773**（同图跨位置 .812；跨图像方差 .202 vs 跨位置 .169），文本 .899/.938——图像 token 不是退化的位置码，源差异存在，但 reader 输出对换源只变 .0376。
- **进一步定位（同一 G0）**：raw 的 attention 有效源数 \(N_{\rm eff}=1/\sum_j w_j^2\) 为 **235.3/256**；β=4 只降到 111.6。top-k 能把 \(N_{\rm eff}\) 强制到 3.9/7.8/15.4/30.6，但 own−donor Δ 仍为 +.0002/+.00009/+.00001/−.00008——**选择本身不产生源信息**。去共模+β=4 的 Δ .0117 由少数行驱动（median .00086、18/32）。qres=0.25/0.5/0 的 Δ 分别为 +.0018/+.0010/+.0136，own CE 6.45/6.25/6.87；qres=0 时 zero-attention 仍改善 CE .054。
- **decoder 正对照（clean text Z own vs donor）**：own CE 5.5614、donor 5.8136，Δ **+.2522**、median +.2076、donor 更差 **28/32**。decoder 对 Z 的 instance 内容高度敏感，比 reader Z 的 Δ .0003 高三个数量级。**瓶颈是 reader 输出的 Z 本身不携带 decoder 可用的实例内容，而不只是平均稀释**；top-k 也无法释放不存在的信号。

**方差稀释恒等式（为什么"平均"会杀掉 instance）。** 设源 token \(x_j=c+s_j\)，\(c\) 为共同成分、\(\mathbb E[s_j]=0\)、\(\mathrm{Var}(s_j)=\sigma^2\) 且跨位置独立；reader 输出为凸组合 \(y=\sum_j w_j x_j=c+\sum_j w_j s_j\)（\(\sum_j w_j=1,\ w_j\ge0\)）。则
\[
\mathbb E\|y-c\|^2=\sigma^2\sum_j w_j^2 .
\]
均匀权重 \(w_j=1/N\) 给出 \(\sigma^2/N\)，one-hot 给出 \(\sigma^2\)：**N 倍的信噪比差**。这解释了均匀 attention 下 reader 输出对换源只变 .0376；但 top-k 把 \(N_{\rm eff}\) 降到 3.9 仍不产生源差，说明稀释只是次要因素——**主因是 reader 的 V/K 输出本身没有 decoder 可用的 instance 内容**（clean text Z 的 own−donor Δ .25 是 decoder 侧可达上界）。Lean 形式化为加权和方差恒等式（正交零均值标量情形），不证真实 token 独立或注意力可学。

**修正后的构造（C325）。** 在 donor margin 之外，必须同时让 reader 汇聚选择性：
1. **source 去共模**：\(y\leftarrow y-\bar y_{\rm source}\)（减去 source token 均值）或对 \(y\) 做 LayerNorm 后再进 decoder，削弱共同成分；默认关闭，作为单变量候选。
2. **低温度/top-k 注意力**：在 `_attend` 的 softmax 上乘温度 \(\beta>1\) 或只保留 top-k 权重，降低有效 \(N_{\rm eff}=1/\sum_j w_j^2\)；Lean/日志记录 \(N_{\rm eff}\)。
3. **donor margin**：在上述结构下用 \(L_{\rm src}={\rm softplus}(m+\ell_{\rm own}-\ell_{\rm don})\)；先验证 own−donor CE 超过 p0h 的 .014，再看 instance ridge。
三个开关都默认关闭；C325 首版只选一个结构开关（去共模或低温度）与 margin 组合，避免多变量。

**边界（诚实）。**
- donor 是单个历史样本，margin 的期望不是互信息；donor 分布有偏、陈旧；训练流存在重复 caption（512 eval 全唯一，但训练流不是），同 caption 不同图像会构成假负例，需要记录并可选按 caption 去重。
- 源交换只在 reader 条件路径上生效；若 decoder 有 target 泄漏（target query 含目标内容），margin 可被泄漏满足，必须同时审计全 mask query 的完整性。
- B=1 每步一个 own/donor 对，方差大；g=4 有 4 对。可能学到源范数/位置等非语义统计，需同时看 own−donor CE 与 instance ridge。
- 计算代价：每步多一次 donor decoder 前向（B=1 可接受）；不改变主干结构，只加记忆 bank 与损失项。

**Lean 状态。** `SourceSwapMargin.lean` 已通过：softplus 严格正/严格单调、源不变恒等式、旧写法对 donor CE 严格递增（反对比方向）、修正写法严格递减（对比方向）、铰链饱和 \(\ell\le\log 2\)、加权和方差恒等式。不证：真实 token 独立/正交、注意力可学、decoder 语义、优化收敛、检索收益、互信息界；也不证"从严格源不变点能创建源依赖"（见上条边界）。

**C325 门禁（预注册草案，G0 已完成）。**
- **G0（已完成）**：p0h 上正确源排名低于机会、token Δ≈0、zero-attention Δ≈0、decoder-Z 正对照 +2.68 → 源不变性在 reader 汇聚，不在 decoder。
- 训练：p0h init、B=1/g=4、100 步、C315 exp 配方 + **一个结构开关（source 去共模 或 低温度/top-k）+ donor margin**（预先指定组合，不扫）。
- G1（选择性）：held-out own−donor CE 显著 >0（配对 CI 下界 >0），且中位数高于 p0h 基线 .014；同时记录 \(N_{\rm eff}\)，要求低于均匀基线。
- G2（instance）：instance ridge 相对 C315 exp100 提升：top1 ≥4/103、MRR ≥.120 且配对 CI 下界 >0。
- G3（反塌缩/词级）：image total_ss ≥2360、text ≥5680、残差/raw ≥4%；首词 val+test ≥15.3%、val/test 各 ≥15%。
- 失败即停止；不扫结构开关、margin 权重、温度或 top-k。

**C325 双臂 100 步结果（2026-12-14，阴性；A=qres0-only，B=qres0+margin，p0h init、B=1/g=4、400 对）。**
- 臂 A（只去掉 query 残差）：固定 eval own CE **6.87→11.20**，把 attention 输出置零反而降低 CE **3.36 nat**（消息成为负贡献），image token 跨图像方差 **.202→.118（−42%）**；instance ridge 4/103、MRR .1110（Δ 对 C315 +.0035，CI 跨 0）。
- 臂 B（再加修正后的对比 margin，w=1、m=.2、bank 64）：own CE 回到 **6.97**，但 own−donor Δ **−.00036**（CI [−.00209,+.00145]），训练 gap step100 ≈ **−.002**；image token 跨图像方差进一步到 **.069（−66%）**、跨图像同位置余弦 .773→**.923**；instance ridge 2/103、MRR .0876。
- 词级（固定 p0h 文本锚，图像首词 top-1）：A **17.32%**（val 15.38/test 19.32）与 C315 exp 相同；B **15.64%**（test 13.64 低于 15% 门）。两臂 exit 0、无 NaN/OOM。
- **机制结论**：在 gap≈0 的边界，铰链的两支梯度差为零，CE 下降的最便宜方向是把源通道压成常量（decoder 仍可用偏置/先验）。因此"现有 CE/reader 通道 + 配对/排名项"这一族（C111、C225、C143、C323、C324、C325）判为不可修复。结合下面的 oracle 归因，首要下一步是让 decoder 直接访问源 token 序列；source-necessary 构造（无源时 provably 到 \(\log K\) 下限）与教师 pooled 身份接口（85/84）是并行的候选，而不是继续调 margin 权重/m/容量。
- 预注册缺陷（如实记录，不事后改门）：G4 的"margin 贡献 ≤ .5"在 \(m=.2\) 时不可满足——gap=0 时损失已是 \(\mathrm{softplus}(.2)=.798\)，要 ≤.5 需 gap ≥ .63 nat；G3 的 `total_ss` 阈值定义在 class-mean 分解探针上，本轮改用 token 方差探针，仅作趋势比较。`source_swap_margin_gap` 当时被 `full_diagnostics` 门控未落盘，已改为无条件输出。
- 报告：[C325](../experiments/2026-12-14_c325-source-swap-margin/README.md)。边界：32 行 eval、单 seed、100 步、400 对；gap 由 loss 反解；不否定更长训练、更大数据或其他 donor 策略。
- **oracle 源归因（同一 C325 探针，p0h，32 行）**：把源换成**目标自己的干净文本 Z**（实例信息充足），经 reader 后 own−donor 差只有 **+.0201**（qres=0，CI [−.0316,+.0754]）/+**.0037**（qres=1），换窗口 skip32 回落到 +.0041；而同一干净文本 Z **直接进 decoder** 为 **+.2522**（28/32 donor 更差）。即 reader 的"256 token → Lq query 向量"汇聚丢掉了 92–98% 的实例信号，图像源与文本源同样过不去，decoder 容量不是瓶颈。**这解释了 C323/C324/C325 一族的失败：它们都在已经丢失实例信息的位置上加目标**；下一步应让 decoder 直接访问源 token 序列（跳过低带宽汇聚），而不是继续在消息上加对比/残差/margin。

---

<a id="sec-2.2.90"></a>
#### 2.2.90 源 token 直连 decoder：汇聚核、逐 token 梯度秩与 C332/C562（DEV，Lean 已过，已实现 opt-in，训练与固定权重均未建立内容选择性）

**问题与证据（2026-12-14）。** 三条独立证据把瓶颈指到同一个位置——源 token 到文本 decoder 的**汇聚层**：

1. **oracle 源上限（C325 附加诊断，p0h，32 行）**：把源换成目标自己的干净文本 Z（实例信息充足），经 reader 后 own−donor CE 差只有 **+.0201**（qres=0，CI [−.0316,+.0754]）/+**.0037**（qres=1），换窗口 skip32 回落到 +.0041；而同一干净文本 Z **直接进 decoder** 为 **+.2522**（28/32 donor 更差）。共同 Z 宽度相同、decoder 相同，差别只在是否经过 reader 汇聚。
2. **C327 local-context cloze（source-necessary，100/400 步）**：own / shuffled / zero 三路 held-out top1 **逐点相同**（400 步 0.1230/0.1230/0.1250，chance 0.1194），margin 差 \(\le 2\times10^{-5}\)，loss 2.319 始终高于 \(\log K\approx2.12\)——连"忽略 source 的常数解"都没收敛到。
3. **C328 fixed-vocab cloze（常数 query + 固定 16 候选 + 类平衡）**：训练把 source 敏感度**压低**（img0−img1 .0183→.0015、img0−zero .3156→.0627），同时抬高某个候选 logit——优化器主动选择 query/候选先验并抑制 source，而不是"学不会"。

因此 C323/C324/C325（在消息上加目标）与 C326–C328（换数据让 source 必需）都失败，而 C315 的词级成功与 C329 的候选平衡只改变谱/先验，不改变这一层的带宽。C330 的 token 读出用两阶段拟合的线性 \(P\) 绕开 reader，但它只做**只读读出**，不改训练路径上的 decoder 输入。

**形式设定。** 源 token \(S=[s_1,\dots,s_N]\in\mathbb R^{N\times d}\)，reader 对每个 query 给出 \(y=\sum_{j=1}^{N}w_j s_j\)（\(w\in\Delta^{N-1}\)，softmax 权重），decoder 只看到 \(y\)（加 query 残差与位置），CE 记为 \(L(y)\)。

**P1（汇聚核：零均值偏差不可见）。** 映射 \(P_w:S\mapsto\sum_j w_j s_j\) 是线性的。取两点源 \(S\) 与 \(S+\Delta\)：
\[
P_w(S+\Delta)-P_w(S)=\sum_j w_j \Delta_j .
\]
当 \(w\) 均匀（\(w_j=1/N\)）时，任何满足 \(\sum_j \Delta_j=0\) 的偏差都给出零差，即 \(L(y(S+\Delta))=L(y(S))\)；\(\ker P_w\) 至少包含 \((N-1)d\) 维子空间。**这不是"模型没学好"，而是任何 \(y\) 的下游函数（含 decoder）在构造上无法区分的源差异。**
Lean：`pool_two_kernel`（\(N=2\) 非平凡核）、`uniform_pool_zero_mean_invisible`、`two_token_retained_deviation`（非均匀权重只保留 \((w_1-w_2)d\)，均匀时恰为 0）。

**P2（逐 token 梯度秩）。** 若 \(L\) 只经由 \(y\) 依赖源，则
\[
\frac{\partial L}{\partial s_j}=w_j\,\nabla_y L ,
\]
所有 token 的梯度**共线**（秩 1），幅度正比于 \(w_j\)：汇聚层无法给不同 token 分配不同方向的责任。直连时 \(\partial L/\partial s_j=J_j^\top\nabla L\)（\(J_j\) 为 decoder 对第 \(j\) 个源的雅可比），一般互相独立，秩可达 \(\min(N,d)\)。
Lean：`pooled_gradient_parallel`（线性读出 \(L=u\cdot\sum_j w_j s_j\) 时 \(\partial L/\partial s_j=w_j\,u\)，全部平行）。

**P3（容量计数，非互信息界）。** \(y\) 只有 \(d\) 个数；要在最坏情形区分 \(N\) 个 \(d\) 维 token 需要 \(N\cdot d\) 个数。汇聚把可区分内容上限压到 \(d\)。这是计数论证：若源偏差分布在低维子空间（例如单一语义方向），\(d\) 维足以承载，**因此 P3 不构成"必然丢失"的证明**，只说明最坏情形上限。

**机制（C332 候选，opt-in）。** `cross_text_source_access=append`：把图像源 token 序列接到文本 decoder 输入序列尾部（源 token 共用一个固定位置槽 `text_max_len-1`，不加新参数），文本位置仍用 reader 消息，CE 仍只在前 \(L_q\) 个位置。off（默认）与旧路径逐位相同；无新参数，p0h 可严格加载。decoder 的自注意力因此可直接按内容检索源 token，梯度按 P2 逐 token 独立回传。

**为什么这不是"再加一个损失"。** C323/C324/C325 都在 \(y\) 上加目标，而 P1 说明 \(y\) 已丢失的信息无法由任何 \(y\) 的函数恢复；C332 改变的是**函数类**（decoder 可见 256 个源 token），与 cloze 数据构造（C326–C328）正交。两者可叠加：先确认接口能否被使用，再用 source-necessary 任务加压。

**边界（诚实）。**
- 只移除架构上限，**不保证优化器选择"用源"解**：C328 已观测到优化器在 source-necessary 任务上主动抑制 source。故门禁必须测 own−donor gap，而不只看 CE 或 loss。
- 源 token 共用位置槽：文本有效长度等于 `text_max_len` 时与最后一个文本位置冲突（记录，不设为默认）。
- 只接**图像源→文本 CE**；文本源（oracle）通路禁止开启（会把答案当源传入）。
- 计算：decoder 序列 \(L_q\to L_q+N\)（64+256 约 5×），只在这一条路径；须记录步时。
- 不证：收敛、语义、检索、反塌缩；P1/P2 是线性代数事实，P3 是计数而非互信息下界。

**C332 预注册草案（预注册已建，未执行）。**
- G1 接口被使用：固定 eval（32 行，qres=0 与 1）own−donor Δ 配对 CI 下界 \(>0\) 且点估计 \(\ge .05\)（pooled 基线 .0136–.0201，目标是达到 direct-Z .2522 的 20%）。
- G2 instance：direct ridge top1 \(\ge4/103\)、MRR \(\ge.120\)、配对 CI 下界 \(>0\)。
- G3 词级/反塌缩：首词 val+test \(\ge15.3\%\)、val/test 各 \(\ge15\%\)；image token 跨图像方差 \(\ge .15\)（不低于 p0h .202 的 75%）。
- G4 健康：无 NaN/OOM；cross_txt 不高于 C315 exp100 +1.0；步时不超过 C315 的 1.5×。
- 失败即停止，不扫位置槽、层数、权重。
**C332 结果（2026-12-14，100 步单臂，p0h init、B=1/g=4、C315 exp 配方 + `cross_text_source_access=append`，westb4090/4090 执行）。**
- **直连被使用（幅度受限）**：固定权重下 step1 `cross_txt` 5.674 vs pooled 5.774（**−0.10 nat**，干净归因）；100 步后 append 臂 own CE **6.13**（qres=1）/6.80（qres=0），低于 p0h 的 6.87，但 p0h 不是同 step 的 pooled 对照，故 0.74 的差不能全部归因于接口；step100 `cross_txt` 4.462（pooled 4.128）。
- **但没有实例选择性**：own−donor Δ **−0.00026**（qres=1，CI [−0.0054,+0.0053]，donor 更差 16/32）、−0.00419（qres=0，CI [−0.0294,+0.0189]，15/32）；远低于 .05 门，也远离 clean-Z 直连的 +.2522 上限。G1 失败，G2/G3 未测（执行线程评测前删除了 ckpt，预注册 G1 失败即停）。
- **结论**：把源 token 直接放进 decoder 输入能让 decoder **用上源**（固定权重 −0.10 nat，训练后 CE 低于 p0h），但用上的是共享/上下文信息而非实例身份；因此瓶颈不再是汇聚带宽，而是**目标/优化**——与 C328（source-necessary 任务下优化器主动压低 source 敏感度）一致。下一步：在直连之上加 source-necessary 目标（固定 16 词 cloze，忽略源的下界为 \(\ln 16\)），判据是 val CE 能否低于该地板。
- 边界：32 行探针、单 seed、100 步、4090 硬件（步时不可与 A800 直接比）；无 ridge/词级/token 方差数字；zero-attention 变体在 append 下仍带 own 源，语义与 pooled 口径不同。
**C337 结果（2026-12-14，source-necessary 固定 16 词 cloze + 直连，100 步单臂）。** 数据/切分/种子与 C328 完全相同（752 train、192 val、K=16、ln K=2.7726），唯一变量 `--source-access append`：own/shuffled/zero/query_only top1 在 25/50/75 步全为 .0625，step100 own=.0729、shuffled=.0729（gap **+0.000**，CI [−.026,+.026]）；own CE 2.803 **> ln16**；128 条已优化 train-fit 上 own .078 vs shuffled .062（+1.6pp）、fit CE 2.8024 > ln16；own−shuffled max|Δlogit| 0.184→**0.024**（×0.13）、own−zero 0.226→0.047、跨样本 logit std 0.064→0.0024（×0.04）；PR/d .133→.029。**即：直连 + 只有用源才能低于 ln16 的任务，100 步后仍收敛到常数类解，并主动压低源影响。**
- 判读：信息不在瓶颈（C328 线性读出 P 在同样 token 上 val 55.6%），任务也不在瓶颈（source-independent 解被钉在 1/16 与 ln16）；init 时源对 logit 的影响只有 0.18；在均匀点附近，**类别对称且与标签独立的随机 logit 扰动**在期望上产生非负的 CE 方差项（单次扰动若恰好抬高 gold 仍可降低 CE；非对称/固定方向不适用）。若这部分无关波动压过了与标签相关的一阶信号，短期下降可能偏向压低源波动，而不是找出其中微弱的身份方向。这里的“弱信号 < 噪声”是待验证的优化解释，不是对任意源扰动或真实训练成立的普遍定理。
- 下一步（未实现）：用已工作的线性读出 P 的候选 logits 作稠密教师，把源注意力/decoder 读出**蒸馏/SFT** 到正确方向（P 冻结），再用 CE 微调；这是给弱信号提供密集监督，不是再加 reader/记忆结构。
- 边界：单 seed、100 步、K=16、image-level split；不证语义、instance 或开放词表；直连共用位置槽；C328 的 off 结果作控制但未在新驱动上重跑。

**C562 结果（2026-12-16，固定 p0h 权重、C529 计数任务、54 目标，只读）。** 为排除“自然图像信息未到 reader”与“先验压死候选 margin”的解释，复用 C529 的 pooled Z/reader 计数线性可分 1.000 仪器，并固定 own reader 输出，只改变 appended source tokens。reader-only 的 270 条历史记录逐位复现；主端点改为不受 CE softmax 压缩的 \(D_{\rm llr}=m(diff)-m(same)\)，其中 \(m=\ell(correct)-\ell(alt)\)，正确内容选择性应使 \(D_{\rm llr}<0\)。实测 append \(D_{\rm llr}=+0.01624\) nat（95% CI [+.01110,+.02137]，77.8% 为正），相对 reader 的选择性改善为 **−.01619**（CI [−.02141,−.01099]）；own−diff margin 为 −.01602（CI [−.02132,−.01079]）。因此预注册 G1/G2/G3 全失败，且方向与“错误答案源支持错误词”相反。正确词 CE 的 diff−same 为 −.00993，但它由 correct logit +.00731 与 alt logit −.00893 共同形成，不能单独解释为源身份改善。
- **通路连通但不等于内容可用**：256/256 源 token 的 answer-margin 梯度非零；`source_valid=False` 与无 source 的 logit 差约 \(4\times10^{-6}\)；位置槽 0/2/62/63、随机源与零源均改变整行 logit。源位置置换在双向自注意力且共用位置槽下差异约 \(10^{-8}\)，是结构对称性而非顺序理解。
- **顺序假说未通过全量复核**：同一权重把源从 append 改为 prepend，\(D_{\rm llr}=+.01686\)，与 append 几乎相同；只保留两个原有 attention block 的评测裁剪版为 +.00319（prepend 同值），仍无正确方向。纯 mamba 的后置源对答案位置严格零影响只支持局部顺序事实，不能解释 hybrid 全量结果，也不授权改主干。oracle 干净文本 Z 在本协议下也只有 +.000185 的 diff−own margin；受 query/source 分布与评分位置限制，不与 C325 的另一协议 +.2522 直接比较。
- **结论边界**：C562 关闭的是“当前 p0h、该计数仪器、固定权重下，append 完整源 token 已提供可用答案内容”的具体假设，不证明任何未来训练、cross-attention/KV、因果 decoder 或稠密教师都无效。它与 C332/C337 合起来说明：**增加源序列带宽是必要条件的候选，不是 decoder 获得内容增益的充分条件**；下一步若重开，必须提出新的内容方向监督或独立消费机制，不得继续扫位置槽、层数、门控/尺度或 seed。详见 [C562 报告](../experiments/2026-12-16_c562-direct-count-source/README.md)。

---

<a id="sec-2.2.112"></a>
#### 2.2.112 固定正交读出蒸馏：不可被读出吸收的稠密梯度、闭式最优、球内可达降幅与去中心秩 1 捷径（DEV，Lean 已过；C374/C375/C376 已跑，C377 已预注册）

**问题来源。** C371（只训投影）grad_norm 0.01–0.07、Δown 逐位 0；C372（像素重建 + 可训练 image_decoder）grad_norm 13–28 但梯度被 decoder 吸收（anchor rms .006）；C373（全解码器冻结 + 只训投影）grad_norm 又回到 0.06–0.12、recon 仅 −15%。结论：**经过可训练或未为 Z 训练的解码器，梯度要么被吸收、要么过小**。需要一个与 Z **直接线性相连、且读出本身不能吸收梯度**的稠密目标。

**机制（候选）。** 取固定正交线性映射 \(W:\mathbb R^d\to\mathbb R^m\)（0.3B 档 \(d=\)`cfg.dim`\(=256\)、\(m=768\)（SigLIP2-base hidden）、\(W^\top W=I_d\)；由固定 seed 的高斯矩阵 QR 得到，训练中冻结），目标 \(f\) 为冻结 SigLIP 视觉塔的逐 patch 特征（每图 \(J=256\) 个）：
\[
L_{\mathrm{feat}}=\frac{1}{J}\sum_{j=1}^J\|W z_j-f_j\|^2 .
\]
W 冻结 ⇒ 无读出参数可吸收梯度；\(\partial L/\partial z_j=2W^\top(Wz_j-f_j)\) 直接落在 Z 上。

**S1（Pythagoras 分解，Lean `FixedReadoutDistill.fixed_readout_identity`）。** 若 \(\|Wx\|=\|x\|\)（等距），则
\[
\|Wz-f\|^2=\|z-W^\top f\|^2+\big(\|f\|^2-\|W^\top f\|^2\big).
\]
右边第二项与 \(z\) 无关，是线性不可达残差。

**S2（闭式最优与唯一性，Lean `fixed_readout_minimizer` / `fixed_readout_decomposition`）。** 最优 \(z^\*=W^\top f\)，且
\[
\min_z\|Wz-f\|^2=\|f\|^2-\|W^\top f\|^2 .
\]
即训练只能把 \(z\) 拉向 \(W^\top f\)（SigLIP 特征在 W 列空间中的坐标）；不能像深解码器那样通过改自己来降低损失。

**S3（硬锚球内的可达降幅与门禁可行性；未形式化，只用于实验门禁设计）。** 记 \(r=W^\top f\)、\(c=\|f\|^2-\|W^\top f\|^2\)，则
\[
L(z)=\frac{\|z-r\|^2+c}{Jm}.
\]
在逐 token 球 \(\|\delta_j\|\le\varepsilon\) 内，最优位移沿 \(r_j-z_j\) 推到边界，单 token 最大降幅为
\[
\Delta L_j^{\max}=\frac{2\varepsilon\|r_j-z_j\|-\varepsilon^2}{Jm}\quad(\varepsilon\le\|r_j-z_j\|),\qquad
\frac{\Delta L_j^{\max}}{L_j^{\text{res}}}=2\rho_j-\rho_j^2,\ \ \rho_j=\frac{\varepsilon}{\|r_j-z_j\|}.
\tag{112.1}
\]
\(\rho_j\ll1\) 时可达相对降幅只有 \(\approx2\rho_j\) 的线性小量。**关键量纲事实**：\(\varepsilon=\varepsilon_{\text{rel}}\cdot\mathrm{rms}(z)\) 是逐 token 的 \(d\) 维球半径，只占 token 范数的 \(\varepsilon_{\text{rel}}/\sqrt d\)。0.3B 真实形状（\(m=768,d=256,J=256\)，\(\varepsilon=.095\) 即 \(\varepsilon_{\text{rel}}=.1\)、锚 rms .950；6 步冒烟实测，val 192 行口径）：\(L_0=3.399\)、\(L_{\text{opt}}=2.055=(1-d/m)\|f\|^2\)（不可约残差占 \(L_0\) 的 60%）、\(L_{\text{ball}}(\varepsilon=.095)=3.391\)，即球内最优只比 \(L_0\) 低 **0.23%**（占 \(L_0-L_{\text{opt}}\) 的 0.59%）；64 个随机球内方向 × 4 档步长的最好值与 \(L_0\) 几乎相同（代数自检，同比例 shape）。

**由此得到两条设计规则（C374 起生效）。**
1. **禁止绝对降幅阈值**：ε=.1 下"feat 下降 ≥30%"数学上不可达。门禁必须是可行域归一化 \(\mathrm{util}_{\text{ball}}=(L_0-L_{\text{final}})/(L_0-L_{\text{ball}})\)。要达到 30% 绝对降幅需把 \(\varepsilon_{\text{rel}}\) 放大两个数量级（约 10，即 token 范数的 ~40%），已远超"保读出校准"的锚。
2. **必须在同一批 val 行上配对测量**：跨 microbatch 的图像能量差异远大于 0.4% 的信号，first40/last40 的均值不可用。

**边界（诚实）。**
- W 是**随机**正交映射，不保证 \(W^\top f\) 是语义最优坐标；本机制只保证"稠密、不可吸收、闭式最优"。
- 硬锚 \(\|z-z^0\|\le\varepsilon\) 会限制 \(z\) 能走多远；若 \(W^\top f\) 在球外，feat 损失只能部分下降。
- \(L_{\mathrm{feat}}\) 下降不证下游读出、语义对齐或跨模态；它只检验"图像侧能否被稠密目标驱动"。
- 目标 \(f\) 是冻结 SigLIP 特征，继承其语义与尺度；不证开放词表或生成收益。

**C374 预注册（已写、已排队；未出结果）。** 从 stage1 ckpt 继续 200 步，只训 `image_online.patch_embed.proj`（reader/text_decoder/image_decoder/SigLIP/共享 trunk 冻结；源 token 仍带梯度，故不传 `--freeze-source`），损失 = CE + 蒸馏 + 1.0·\(L_{\mathrm{feat}}\)，lr 1e-3。**双臂只差锚**：A=`feat`（硬锚 ε=.1×锚 rms）、B=`feat_open`（无锚，s⁰ 仍缓存用于诊断与 $L_{\text{ball}}$ 边界）。门禁按 S3 归一化：G_feat_A `util_ball ≥.5` 且 \(L_A<L_0\)；G_budget_A `sqrt(anchor_mse)/ε ≥.3`；G_readout_A val ≥ stage1−5pp、gap ≥10pp；G_geom_A PR ≥.10、teacher ≥.8×stage1；G_feat_B `util_opt ≥.5`；G_geom_B PR ≥.10（无锚稠密满秩目标的秩保持，teacher/val 只报告）。分支：A 过而绝对降幅仍 ~0.4% ⇒ 约束在锚预算，下一步让稠密特征目标与 reader 共同训练或放大 ε_rel；B 过且 PR ≥.10 ⇒ 稠密满秩目标能重塑 Z 而不塌缩，下一步"稠密特征约束 + 读出重校准"（第一条可能真正提升准确率的路径）；B 不过而 grad_norm 为 O(1) ⇒ 瓶颈在投影 MLP/冻结 trunk；G_geom_B 失败 ⇒ 无约束稠密目标压塌 Z，需回到秩守卫（§2.2.112 的恒等式只保证最优性，不保证秩）。

**C374 实测（2026-12-14，westb4090，两臂各 200 步，exit 0；租约 L0077 已释放）。** 臂 A（硬锚 ε=.095）：val .2812（逐位不变）、PR/d .1330、teacher .5885（逐位）、anchor rms .0059（ε 的 6.25%）、feat 3.3991→3.3965（−0.077%，球内可行域的 33%，第 25–75 步峰值 42% 后被 CE+蒸馏推回）、grad_norm .009–.067（中位 .024）。臂 B（无锚）：**25 步内 PR/d .1332→.0050、teacher .5885→.130**；200 步 val −5.7pp（CI [−13.0,+1.0]）、PR .0074、teacher .1875、feat 3.3991→2.9255（−13.9%，util_opt .35）、grad_norm .63–29.9、Z 位移 rms 1.29（与 token rms .95 同量级）。

**判读。** ①**梯度通路已通**：臂 B 的 grad_norm 比 C371 大 100–1000×，Z 能被稠密线性目标重塑，"送不到图像侧"不再是瓶颈。②**未中心化 MSE 存在秩 1 捷径**：匹配逐图共模即可大幅降损，25 步就把 token 结构抹平，目标本身的几何（\(W^\top f\)）是上限。③**硬锚下锚不是绑定约束**（只用 6.25% 预算），绑定的是共享 proj 上 256 个 token 逐 token 梯度的相干性；锚把几何/语义逐位保住，但只"保"不"长"。④下一轮先改目标口径（去中心），并把目标几何入日志。

**S4（未中心化 MSE 的秩 1 捷径；C375 前置命题，Lean 已过：`FixedReadoutCentered` 的 `sum_sq_mean_decomp` / `centered_identity` / `constant_structure_term` / `centered_gap` / `centered_token_lower_bound`，`lake build` 18253 jobs 通过、无 sorry）。** 记 \(\bar f=\frac1J\sum_j f_j\)、\(\bar z=\frac1J\sum_j z_j\)，则逐行有正交分解
\[
\frac1J\sum_{j=1}^J\|Wz_j-f_j\|^2
=\|W\bar z-\bar f\|^2+\frac1J\sum_{j=1}^J\|W(z_j-\bar z)-(f_j-\bar f)\|^2 .
\tag{112.2}
\]
常数解 \(z_j\equiv c\) 令结构项恰为 \(\frac1J\sum_j\|f_j-\bar f\|^2\)，即**完全不含 token 差异**，故未中心化目标总允许一个只匹配共模的解；它的图像是单点/零中心化秩，不应无条件称为矩阵“秩 1”。若再取 \(Wc=P_W\bar f\) 且 \(P_W\bar f\) 可达，则均值项也为 0。去中心目标在同一常数解上取 \(\frac1J\sum_j\|f_j-\bar f\|^2\)。由 S2 逐项应用于 \(\tilde f_j=f_j-\bar f\)，并取 \(z_j-\bar z=W^\top\tilde f_j\)（该族均值为 0，故与自身一致），可得全局最优值
\[
\min_{z}\frac1J\sum_j\|W(z_j-\bar z)-(f_j-\bar f)\|^2
=\frac1J\sum_j\bigl(\|f_j-\bar f\|^2-\|P_W(f_j-\bar f)\|^2\bigr)
\]
（此最优值公式是 S2 的逐项推论；当前 Lean `centered_gap` 只把常数解能量恒等拆成“残差 + 可达部分”，`centered_token_lower_bound` 给出逐项下界，未单独注册上述 `min` 定理）。因此**当且仅当 \(\sum_j\|P_W(f_j-\bar f)\|^2>0\) 时，常数解严格次优**；若教师去中心能量全部落在 \(\operatorname{range}(W)^\perp\)，常数解仍可取到该目标的最小值，不能声称“捷径已被排除”。在真实 \(d=256<m=768\) 的随机等距 W 下，这个非零条件通常成立，但它是概率/实测事实，不是对任意 f、W 的定理。逐维标准化（除 \(\sigma_f\)）把“大方差维优先”改为等权，是同族可选加强项。**边界**：S4 只说明常数解何时不再最优，不保证 SGD 找到满秩解、不排除其他低秩/重复 token 解，也不保证读出/语义保持——仍需实测门禁。

**C375 预注册（已写、排队 westb4090）。** 单臂：去中心目标、无锚、只训投影、200 步、lr 1e-3；损失 \(=\mathrm{CE}+\text{蒸馏}+1.0\cdot\frac1{Jm}\|W(z-\bar z)-(f-\bar f)\|^2\)。门禁：G_rank \(PR/d\ge.10\)（C374 无锚臂 .0074）、G_feat \(\mathrm{util}_{\text{opt}}\ge.5\)、G_readout val ≥ stage1−5pp 且 gap ≥10pp、G_semantic teacher ≥ .471、G_health；并记录目标几何 \(PR(f)/PR(f-\bar f)/PR(W^\top f)/PR(W^\top(f-\bar f))\) 与共模份额 \(\|\bar f\|^2/\|f\|^2\)。分支：G_rank+G_feat 过且读数保持 ⇒ 下一步加长预算 + reader 重校准；G_rank 过但读数掉 ⇒ 加小的未中心化项或限位移；G_rank 不过 ⇒ 看目标几何，若 \(f-\bar f\) 本身低秩则换标准化/白化或换特征层，而不是加步数。

**C375 实测（2026-12-14，westb4090，exit 0，租约 L0081 已释放）。** 去中心、无锚、weight 1：val **.3125**（+3.1pp，CI [−4.2,+9.9]）、**PR/d .1332→.0061**（第 25 步已 .0059）、teacher .5885→**.151**、feat 2.1345→2.0901（util_opt 5.9%）、Z 位移 rms 1.25。目标几何：PR(f)=.118、PR(f−f̄)=.119、PR(Wᵀf)=.279、PR(Wᵀ(f−f̄))=.283、共模份额 .333。

**判读（重要）。** ①**目标几何不低秩**（.283），但 Z 仍塌到 .0061 ⇒ 塌缩由**任务（CE+蒸馏）**驱动，不是目标共模驱动；与 C360 λ=0 的 .008 一致。②塌缩后 val 反而升到 .3125 ⇒ **16 词 cloze 不要求 token 结构**，反塌缩必须是显式约束，或任务本身必须要求逐 token 信息。③**梯度标定**（`grad_ratio_probe`，stage1 初始点，8 行）：`g_task` 参数梯度范数均值 **207.1**、`g_feat`（去中心）**1.44**、比值 **154×**、cos **0.02** ⇒ weight=1 时稠密项只有任务梯度的 0.6%，这就是 C374/C375 中 feat 几乎不动的原因；要让两者可比需 weight ≈ 150–500。④测量口径：B=1 缓存 s⁰ 与 B=192 整批 eval 的 feat 有 ~3% 数值差（TF32/规约顺序），util 必须以实测 init 作 \(L_0\)。

**C376 预注册（已写、排队）。** 单臂：去中心特征目标、**weight=200**（按 ③ 标定）、无锚、只训投影、200 步、lr 1e-3；门禁同 C375（PR ≥.10、util_opt ≥.5、val ≥ stage1−5pp、teacher ≥.471、无 NaN/OOM）。分支：PR 保住 ⇒ 稠密项可作反塌缩正则，再叠加自上而下语义目标；PR 仍塌 ⇒ 权重不是杠杆，转显式结构约束（谱/协方差）或逐 token 任务（区域/掩码 patch 监督）。

**C376 实测（2026-12-14，westb4090，exit 0，租约 L0085 已释放）。** 去中心、weight 200、无锚：feat 2.1345→**1.6231（util_opt 67.7%）**、PR/d .1332→**.1530**（第 25 步先被任务压到 .0285，随后单调回升）、val **.1615**（−12.0pp，CI [−18.8,−5.7]）、teacher **.1302**、Z 位移 rms 1.38。

**判读。** ①**权重是几何的杠杆**：按 154× 标定到 200 后，稠密项走完可行域 2/3，**不需要硬锚就把 token 秩维持并抬高**；C375 的失败是权重太小（0.6%），不是信号不存在。②**两阶段竞争**：任务先把 PR 压到 .0285，稠密项再拉回并超过初始值。③但 \(W\) 随机正交 ⇒ \(W^\top f\) 与词义/readout 无关；稠密项一旦强到能控制几何，就把 Z 拉离 reader 校准区（val −12pp、teacher .13）⇒ **几何与语义在该目标下冲突**，不是权重能同时满足的。④**C377 预注册（稠密几何骨架 + reader 共同训练，scope `proj_decoder`，任务项对 Z stop-gradient）**：保留 weight 200 的稠密项作几何骨架（Z 只由它塑形），同时解冻 `txt_from_img.*` 与 `text_decoder.*`，CE+蒸馏在 `sg(Z)` 上只训 reader（自上而下重建读数）；门禁：val ≥ stage1（不再只要求 −5pp）、PR ≥ .10、util_opt ≥ .5、无 NaN/OOM；若 val 回不到 stage1 以上，说明随机正交几何骨架与语义目标不可兼容，需把骨架方向换成语义相关目标（如 SigLIP pooled 对比嵌入）。

**C377 实测（2026-12-14，200 步、B=1/g=4、seed42；主臂与去蒸馏副臂均 EXIT=0）。** 主臂最终 val own **.1979**、CE 2.2478、source gap **+.1354**、token PR/d **.2032**、feat 2.1345→1.5533、固定 val 口径 util **.769**、teacher .5885→**.0417**、rms .970；去蒸馏副臂 own **.1823**、gap +.1042、PR .2042、util .772。故 **G_rank/G_feat/G_health 过，G_accuracy 失败**：.1979 低于 stage1 .2812−2pp；相对 stage1 的配对差 −.0833，95% CI [−.1719,+.0104]，而预注册决策是 −2pp 非劣阈值，CI 跨 0 不等于通过非劣。own 从 50 步 .0677 回升到 200 步 .1979，说明 reader 在移动目标上持续恢复但未追平；去掉蒸馏没有改善，故“蒸馏禁止适应”不是主因。结论仅限于 **sg(Z) 块坐标路由下，随机稠密几何可保秩且 reader 可继续学习，但 200 步内不能保持 stage1 准确率或固定语义读出**；不证明联合目标最优（S6(c)）、语义对齐或 instance/decoder 对齐。未保存 ckpt。

**C377 400 步补充（同 reader lr=2e-4、同 detach/结构配方；非原 200 步主判据）。** 100/200/300/400 步 val own=.1406/.2083/.2448/.3333，source gap=.078/.141/.167/.255，PR/d=.171/.205/.231/.232，util=.677/.772/.811/.828；400 步 CE 1.9725、rms .9704、EXIT=0，记录梯度最大 1100.55（<1e4）。相对 stage1 的 own 差 +.0521，配对 CI [−.0208,+.125]，按 −2pp 非劣阈值通过 G_accuracy+gap，G_rank/G_feat/G_health 亦过。因此 **200 步只是 reader 尚未追平，不能宣称其无法适应**；但 teacher 全程 .026–.047，400 步仅 .042，说明恢复的是当前 16 词任务的可读性/source 使用，不是 p0h 固定语义坐标或 instance 对齐。该臂未保存 ckpt，不能补做 AP/donor；后续必须保存 ckpt 并独立验收语义与迁移层。**600 步同配方补充**：200/400/500/600 步 own=.224/.302/.286/.359、gap=.156/.208/.214/.297、PR=.204/.232/.241/.255、util=.772/.823/.834/.842，而 teacher=.042/.042/.021/.047；任务可读性继续随预算波动上升，固定语义读出仍不恢复。故不能把 400 步当任务平台，也不能把任务准确率上升解释为语义保持。

**C378 语义池化 + 结构臂实测（2026-12-14，200 步、冻结 reader、seed42）。** 8 行初始梯度标定 \(\lambda_{\mathrm{pool}}=170.14\)（\(g_{\mathrm{feat}}=1.4369,g_{\mathrm{pool}}=1.6891\)），且 \(\cos(g_{\mathrm{feat}},g_{\mathrm{pool}})=-.683\)；该余弦是参数空间初始事实，不违反 S5 的 token 空间正交。两次同 seed 执行（170.148/170.14，仅舍入差）分别达到 feat util .599/.606、pool util .848/.847、PR/d .1181/.1148，故 **G_feat/G_pool/G_rank/G_health 过**；但 val own 仅 **.1823/.1719**，低于 stage1 .28125−6pp 的 .22125，相对 stage1 配对差 −.0990 \([-.1615,-.0365]\) / −.1094 \([-.1823,-.0313]\)，**G_accuracy 失败**。source gap 仍有 +.120/+.109，teacher 降到 .141/.146；150 步一次 own .255 时 PR=.091，175 步 PR=.103 时 own=.208，没有已评估点同时过 accuracy+rank，且无 ckpt 可供事后选择。**关键混淆**：该 projector-scope 臂没有 `detach-task-z`，CE+蒸馏仍向 Z 反传，25 步 PR 已降至约 .019，随后由结构项拉回；因此不能把准确率损失全部归因于 pool/feat 方向或“任何强稠密项”。结论是：语义池化目标可达且最终秩可保，但冻结 reader 的准确率非劣未成立；下一步必须先隔离任务梯度（C379 G/S 或等价 detach 对照），在冻结 reader 的 200 步语境下不得据此扫 λ、降权或延长；若解冻 reader，则必须作为新的 400 步预注册臂并保存 ckpt，不能直接沿用本臂的准确率结论。两次同 seed 运行不构成 seed 方差证据。

**跨模态均值目标的 query 陷阱与 C391 修正（2026-12-14，启动前）。** 原 `cross-modal-mean-target` 准备把 cloze `query_ids` 的均值当作逐行文本目标，但审计 C328 的 944 条样本：944 个不同 row/caption、全部 `query_mode=constant`，且只有 **1 个唯一 query 序列**（`[MASK]+7[PAD]`；`dev/mine_discriminative_cloze.py` 固定模板）。故该目标 \(t(r)\approx t_0\) 与图像行无关，去批均值后的文本矩阵近似为零，配对检索不构成图文对齐证据；原预注册在执行前撤回。C391 改为独立编码样本的完整 `caption`，按 `(row,caption_index,token_position,target_id)` 缓存，并在唯一序列/跨样本均值退化时拒绝启动。另明确：S5 的“均值目标对零和 token 扰动不变、与去中心结构梯度正交”只覆盖**逐图均值子空间**，不能保证跨图像均值不塌缩；token PR/d 先减每个 token 行的全局均值，也看不到 \(\bar z_i\) 的跨样本塌缩。因此 C391 额外记录 `mean_pr_over_d`、`between_row_std_rms` 与居中余弦，这些是有限 192 行诊断阈值，不是收敛/泛化定理。完整 caption 均值含非视觉词与句法，不等于词义集合或 patch 对应；即便通过也只支持均值级配对，不支持 instance、decoder 或生成对齐。

**C391 实测（2026-12-14，400 步、B=1/g=4、seed42、weight17）：均值 MSE 可降而配对残差不动，检索失败。** 944/944 caption 序列唯一，文本均值非退化；固定 192 行 val 的总 MSE .99615→.49354，按预注册主式仅以 **.50456** 过 .5 阈值，但 microbatch 后 40/前 40 为 **−.8631**（反而升高）。i2t/t2i top1 .0104→**.0052**，未过 .026 且未增加 3pp；图像均值 PR/d .0607→.2158、between-row std 保持 **.951×**，token PR/d .2189、feat util .788 均健康，而 own top1 仅 **.229**（gap +.167），任务绝对准确率失败。1024 行精确分解给出了机制性解释：总 MSE .9915→.4959 中，共同均值差项 **.8384→.3404**，逐行去中心 MSE **.15307→.15550**（略增）；图像 RMS .854→.434、去中心 RMS .265→.269，居中配对 cos 仅 .0032→.0042。即**总 MSE 的改善来自共同均值/范数，不来自配对差异方向**，与 S7 的共同模边界一致；不能把 X_loss 过线称为跨模态对齐。冻结锚 AP .0367→.0348（Δ−.0023，CI 跨 0）、row20000 Δ+.0019（CI 跨 0）、instance ΔMRR +.0016（CI 跨 0）。另一方面，4096-fit 图像 ridge AP .2743→.3050、M→\(W_T\) .2130→.2354，但直接 image→\(W_T\) .0451→.0374；无同进程 control，不能把这些容量/映射变化归因于 caption 损失，也不能推出可移植共享标架。**停止该权重的延长/扫描；后续若再设计均值目标，必须把逐行去中心配对残差/检索作为主损失或主门，而不能用含共同均值的总 MSE 代替。** 详见 [C391 报告](../experiments/2026-12-14_c391-caption-crossmean-guard/README.md)。

**S5（语义池化目标的结构盲性；C378 前置命题，Lean 已过：`PooledSemanticTarget` 的 `meanVec_add` / `meanVec_eq_zero_of_zeroSum` / `meanVec_add_of_zeroSum` / `pooled_loss_invariant` / `inner_const_zeroSum`，18255 jobs、无 sorry）。** 池化目标 \(L_{\text{pool}}=\|W_s\bar z-e\|^2\)（\(e\) 为冻结 SigLIP 的 attention-pooled 语义嵌入）只依赖逐图均值 \(\bar z=\frac1J\sum_j z_j\)：对任意零和 token 扰动 \(u\)（\(\sum_j u_j=0\)）有 \(\overline{z+u}=\bar z\)，故 \(L_{\text{pool}}\) 完全不变 ⇒ **它不提供任何 token 秩信号**。同时池化项在 token 空间的梯度逐 token 相同（常数向量），去中心结构项的梯度零和，二者逐 token 内积之和为零 ⇒ 两目标在 **token 空间正交**、不能互相替代：池化管逐图语义，结构项管秩。**边界**：只证 token 空间的正交分解；不证参数空间（共享 proj）无干扰、不证优化收敛、不证语义对齐成立。

**S6（C377 的梯度路由边界：sg 是块坐标最小化，不是联合驻点；不需要形式化的定义性事实 + 一个反例）。** 记 \(Z\) 为图像 token 场、\(\theta\) 为 reader/decoder 参数，
\[
L(Z,\theta)=L_{\text{task}}(Z,\theta)+\lambda L_{\text{feat}}(Z),\qquad
\tilde L(Z,\theta)=L_{\text{task}}(\mathrm{sg}\,Z,\theta)+\lambda L_{\text{feat}}(Z).
\]
(a) 对任意 \(\theta\)，\(\partial\tilde L/\partial Z=\lambda\nabla L_{\text{feat}}(Z)\)：任务项对 \(Z\) 的梯度**恒为 0**，与 \(\lambda_{\text{task}}\)、蒸馏权重都无关；\(Z\) 的离散轨迹是 \(L_{\text{feat}}\) 的梯度流，其驻点集是 \(\{\nabla L_{\text{feat}}=0\}\)（W 列满秩时逐 token 唯一为 \(P_Wf_j\)）。这是定义性恒等式，不需要 Lean。
(b) 对 \(\theta\)，\(\partial\tilde L/\partial\theta=\partial L_{\text{task}}(\mathrm{sg}Z,\theta)/\partial\theta\)：reader 在"当前 \(Z\) 当常数"的子问题上做块最小化。\(Z\) 每步移动都会移动该子问题的最优解，故 reader 的最优性只相对于当步 \(Z\) 成立（滞后误差），C377 的 val 轨迹是这一误差的度量，不是收敛证书。
(c) **sg 不动点一般不是联合目标 \(L\) 的驻点**。反例（1 维）：\(L_{\text{task}}=(z-a)^2+(r-z)^2\)、\(L_{\text{feat}}=(z-1)^2\)，\(a\ne1\)。sg 轨迹收敛到 \(z=1\)（\(L_{\text{feat}}\) 的极小）与 \(r=1\)（\(r\) 对 \(z=1\) 的最优响应），而该点处 \(\partial_zL=2(1-a)\ne0\)。因此"几何骨架与 reader 共存"（C377 的阳性判据）**不等于**联合最优，也不保证任务损失在 \(Z\) 方向已最优；若要使 C377 成为联合目标的合法下降，需把任务项对 \(Z\) 的梯度重新接入（例如小权重的未 detach 副本），那是另一条臂，不在本预注册内。
**边界**：S6 只描述梯度路由与驻点集关系，不断言收敛速度、不保证 reader 的滞后误差可被 200 步 2e-4 吸收，也不排除 \(L_{\text{feat}}\) 的驻点远离 reader 校准区；这些只能由 C377 的 PR/val/teacher 实测判定。

**S7（跨模态均值目标的结构盲性与检索控制；S5 的直接推论，不需要新 Lean）。** 把 S5 的冻结目标从图像池化嵌入 $e$ 换成冻结文本塔的逐行均值 \(\bar t\)，目标变为 \(L_\text{cross}=\lVert\bar z-\bar t\rVert^2/d\)。因为 \(\partial L_\text{cross}/\partial z_j=(2/(Jd))(\bar z-\bar t)\) **逐 token 相同**，它与零和的去中心结构梯度在 token 空间正交（S5 的 `inner_const_zeroSum` 直接适用）⇒ 该目标**不提供任何 token 秩信号**，秩仍只能由结构项负责；反之，结构项移动零和分量也不改变 \(L_\text{cross}\)。**可达性**：\(\bar z\) 无约束时最小值 0，在 \(\bar z=\bar t\) 处取到；但逐 row 常数 token 也能满足它（S5 的 `pooled_loss_invariant`），所以"损失降下来"不等于"token 携带语义"。**检索读数的控制**：本臂的 i2t/t2i 用**减批均值后**的余弦，因此跨行共模平移被消掉，只有逐行对齐分量 \((\bar t_i-\frac1n\sum_i\bar t_i)\) 会提升检索；若检索不升而 \(L_\text{cross}\) 大降，说明模型走的是批内共模/常数解，而不是逐图语义对齐。**边界**：均值对齐不约束 token–词对应；文本塔冻结，语义是继承的；不证生成、开放词表或 decoder 迁移。

**C377 实测（2026-12-14，westb4090，租约 L0094，两臂各 200 步）。** 主臂（`proj_decoder`、sg(Z)、蒸馏 1.0、reader lr 2e-4）：val **.2812→.1979**（−8.3pp，配对 CI [−17.2,+1.0]，含 0）、gap +13.5pp、CE 2.2478、**PR/d .1332→.2032**、util_opt **.769**、teacher .5885→.0417、rms .970；val 轨迹 .042→.068→.125→.146→.120→.161→.167→.198（末三次仍升），PR 轨迹 .062→.116→.142→.171→.172→.182→.201→.203。副臂（`--distill-weight 0`）：val .1823（−9.9pp，CI [−18.8,−0.5]）、PR .2042、util .772；主臂−副臂 +1.6pp（CI [−1.6,+4.7]，不显著）。门禁：G_rank/G_feat/G_health PASS，G_accuracy FAIL（要求 ≥.2612）。

**判读。** ①**梯度解耦解决了秩冲突**：Z 只由稠密项塑形时，PR 不仅没塌，还升到 .203（C376 随机骨架 .153），稠密目标走完可行域 77%（C376 67.7%）⇒ 保秩与优化目标可同时成立，无需硬锚。②**冲突主要是校准点错位**：reader 在 step 50 触底后单调回升，200 步仍未见顶。③蒸馏锚不是瓶颈（副臂只低 1.6pp，不显著）。④提高 reader lr 到 1e-3 会破坏 reader（400 步臂 val 全程 .073–.125、CE 2.64–2.77）⇒ 适应预算应加在步数而非 lr。⑤冻结 teacher 探针在 Z 移动 1.4 rms 后失效（.0417）是预期的，不能作为 Z 质量证据。

**C377 预算阶梯（同配方，reader lr 2e-4）。** 200 步 val .1979 / PR .203 / util .769；**400 步 val .3333**（+5.2pp vs stage1，CI [−2.1,+12.5]）、gap +25.5pp、CE 1.9725、**PR .2318**、util .828；**600 步 val .3594**（+7.8pp，CI [0.0,+15.6]）、gap +29.7pp、CE 1.9209、**PR .2549**、util .842、fit .4219（fit>val，未过拟合）。读出与秩随预算单调改善；reader lr 1e-3 的 400 步臂 val 仅 .073–.125 ⇒ 预算应加在步数而非 lr。**边界**：末检查点未保存，teacher 探针在 Z 移动后失效（.042），故不证明固定语义保持、instance 判别或 decoder/生成迁移；val 仅 192 行，+5–8pp 的 CI 宽（下界 −2.1/0.0）。

**冻结读出复核（600 步 + 保存 ckpt；752 行、200 epoch、val 选择，与驱动 teacher 同协议）**：s⁰ 的新鲜读出 val **.5729**（fit .750），最终 Z **.6042**（fit .878）；共同训练 reader .3021；PR/d .1332→**.2543**。⇒ 最终 Z 的逐词线性可读性不低于 s⁰（+3.1pp，约 6 个 val 行），秩翻倍；"提升只是 reader 重校准"这一替代解释被削弱，但仍未被完全排除。**边界**：同配方 600 步的三次 reader val 为 **.3594 / .3438 / .3021**（A800 一次、4090 两次）⇒ run-to-run 方差与 +1.6~3.1pp 的效应同量级；128 行协议下最终 Z .2865 vs s⁰ .2812 持平；seeds 43/44/45 已完成：reader val .3333/.2969/.3854，加 seed42 .3594，均值 .3438、sd .038、范围 .297–.385（4/4 ≥ .2812）；PR .239–.256。 多 seed 复核（4×600 步）：.3594/.3333/.2969/.3854，均值 .3438、sd .038、范围 .297–.385，4/4 ≥ .2812；PR .239–.256。

**C378 实测（同窗口，`λ_pool=170.14`，200 步，reader 冻结）。** 扩展 probe（8 行）：\(g_\text{pool}=1.689\)、\(\cos(\text{feat},\text{pool})=\mathbf{-0.683}\)（任务与两者的 cos ≈0）。池化臂：feat util **.606**、pool util **.847**、PR **.1148**、val **.1719**（−10.9pp，CI [−18.2,−3.1]）、teacher .146；与 C376 的 val 差 +1.0pp（CI [−4.7,+6.8]，不显著）。**判读**：语义池化项确实被优化（84.7%），但**没有救回冻结 reader**；两个稠密目标在参数空间强烈反平行（S5 只保证 token 空间正交），等范数标定下互相抵消（PR .153→.115、feat util .677→.606）。**结论**：C376 的"几何 vs 语义冲突"不是方向问题，而是**校准点问题**——任何强到能移动 Z 的稠密项都会把 Z 移出冻结 reader 的校准区；语义方向只能作为低权重辅助项、且必须与 reader 共同训练。该臂路线（语义骨架 + 冻结 reader）被否定，不再扫 \(\lambda_\text{pool}\)。

**跨模态 caption 均值目标的早期摘要已由后一段 C391 完整复核取代（2026-12-14）。** 原始记录中的 `.4923/50.6%` 是 `final_fit`（128 行拟合集）而非预注册的 192 行 val；正确的 val 为 `.99615→.49354`（50.46%），fit final 为 `.47577`。C391 正式 ckpt 已验证并在全部规划探针完成后按 SHA 删除，mean-health 与 1024 行共模分解也已完成；统一数字、CI 与边界见上方“C391 实测”段及报告。结论不变：X_loss 主门勉强过、检索与准确率失败，停止直接回归含自由共模的 caption 均值。

**35 词表复验（同一配方 600 步；C359 的 1540 行，每行从 35 词池抽 16 候选，35 个目标词均在 192 val 中出现）**：val .1354→**.3385**（+20.3pp）、gap +7.3→+25.5pp、PR .123→.231、feat util .840、fit .3125；末点由 ~.234 跳到 .339 且 val>fit，故只作"可迁移到更大词表"的证据，不当稳定效应量；切分按 gold_index（16 个候选位置）分层而非按词，逐词噪声大。

**弱语义辅助 + 共同训练（同窗口，400 步，\(\lambda_\text{pool}=17.0=0.1\times170.14\)，scope `proj_decoder`+sg(Z)）**：val **.3125**（+3.1pp vs stage1，CI [−4.2,+10.4]）、gap +24.0pp、CE 2.0461、**PR .2304**、feat util **.821**、pool util **.773**、fit .3281、rms .970 ⇒ 四门全过；相对几何-only 400 步（.3333）只低 2.1pp（预注册允许 ≤3.3pp）。**判读**：语义项不是不能加，而是不能与几何项**等权并列**——0.1× 权重 + reader 共同训练下，两个目标都能被优化且秩几乎不变；16 词上 val 差异 CI 很宽，**不证语义增益**，只证可共存。

**S8（固定参考的配对残差目标：常数解严格次优；Lean 已过 `CrossModalPairedMean`，18255 jobs、无 sorry）。** 记 \(\bar z_i=\frac1J\sum_j z_{ij}\)、\(\bar t_i\) 为冻结 caption 文本均值、\(\bar t=\frac1n\sum_i\bar t_i\)，固定 \(\mu_z\)（stage1 训练行图像均值）与 \(\mu_t=\bar t\)，定义
\[
L_\text{ref}(z)=\sum_i\big\|(\bar z_i-\mu_z)-(\bar t_i-\bar t)\big\|^2 .
\]
(a) 取 \(\bar z_i=\mu_z+(\bar t_i-\bar t)\) 时 \(L=0\)（`ref_match_loss_zero`）；(b) 常数解 \(\bar z_i\equiv c\) 时
\[
L_\text{ref}(c)=n\|c-\mu_z\|^2+\sum_i\|\bar t_i-\bar t\|^2
\]
（`ref_constant_loss_decomp`），且文本非平凡时后一项严格为正（`text_variance_pos_of_nontrivial`），故任意常数 \(c\) 严格劣于匹配解（`matching_beats_every_constant`）。**边界**：只证无参数约束的 Z 空间中的全局几何；不证 SGD 可达、不证检索泛化、不证 token–词对应；\(\mu_z\) 必须固定，若随 z 更新会重新吸收共模。C396 预注册了该目标（λ=17、400 步），并已完成真实实验：**固定参考并未改善，paired_ref MSE .1483→.4432（util −1.988），i2t .0104→.0052、t2i .0156→0，P_loss/P_retrieval/G_accuracy 失败**；同时图像 mean PR/d .0607→.2148、行间 std 保持 .953×、token PR .2163、feat util .788、全部 400 步 grad 最大 264.4（step1；每 10 步日志抽样最大 41.2）、EXIT=0。故在该 λ=17/结构 200/reader 共同训练配方下，仅去除自由共模并不足以保证优化或逐行配对：固定参考后验证损失仍上升，逐行检索保持 chance；这也不能反推 C391 总 MSE 下降的唯一来源。**这不否定 S8 的有限代数命题**（常数解在无约束 Z 中严格劣于匹配解），只说明该配方在 400 步内未到达匹配解，不能据此断言更长训练、其他参数化或其他权重也不可达；有效梯度剂量、结构项竞争和固定 μ_z 漂移均可能有关，但本轮未做归因，也不允许据此扫 λ。代码训练对单个 batch row 使用 \(1/d\) 归一化、验证对 \(192d\) 个元素取均值，与上述未归一化平方和相差固定正数；λ=17 是代码 MSE 口径，不是 Lean 求和式的同数值权重。按预注册停止均值级跨模态路线，转向逐对判别/ token 对应或直接可消费的源接口。

---

<a id="sec-2.2.114"></a>
#### 2.2.114 集合值文本锚 MIL：每图 token 去均值、logsumexp 界与共模塌缩排除（DEV，Lean 已过，已实现 opt-in，未训练）

**问题来源。** 三条实测把下一步限定得很窄：

1. C315 的 pooled 冻结锚 CE 在 100 步把图像词 top-1 从 1.12% 抬到 **17.32%**（CI [+10.61,+22.35]），但 C340 证明 micro 增益主要是类先验（macro 不动、maxshare 升高），200 步发生 class-mean 漂移；一个 pooled 向量必须同时承载句内所有词，是结构性瓶颈。
2. C335/C338 的 token 读出在每词样本足够时到 **58–62.5%**（K=16，chance 6.25%），说明词身份活在 token 空间；但 C338 的 +3.1pp 已被 §3.13 的 token×P 2×2 分解撤回为**联合重拟合产物**，不是“训练提升 held-out 对齐”的证明。
3. C249/C352d/C364b 把 instance 级路线排除：raw/direct≈chance，source 通道换图只值 0.0012 nat，去掉 bag 后模型直接停止使用源（0.160→0.008 nat）。因此继续追求“点对点 identity”在当前监督下不成立；文本能给的是**词集合**，不是图像实例。

本节把目标从“pooled 点对点”改成**集合值**：文本词 \(c\) 对应一组图像 token，而不是一个 pooled 点。它直接对应“文本是有损压缩，'红色' 对应一组 Z 坐标”的语义直觉，也是当前唯一同时具备正证据（token 词身份）与可解释性（文本锚）的目标形式。

**记号与机制。** 冻结文本锚 \(W\in\mathbb R^{K\times d}\)（C329 的 166 词 SigLIP 余弦头，\(\tau=.07\)，`weight/ids/tau/meta`；训练和评测同一矩阵）。图像 token \(z_j\in\mathbb R^d\)，\(j\in\mathcal S\)（有效位）。先做**每图 token 去均值**
\[
\bar z=\frac1{|\mathcal S|}\sum_{j\in\mathcal S}z_j,\qquad
\tilde z_j=z_j-\bar z,
\tag{114.1}
\]
再单位化 \(\hat z_j=\tilde z_j/\|\tilde z_j\|\)、\(\hat w_c=w_c/\|w_c\|\)。逐词分数
\[
a_{j,c}=\frac{\langle \hat z_j,\hat w_c\rangle}{\tau}.
\tag{114.2}
\]
caption 的词表正例集 \(\mathcal C(x)\subseteq[K]\)（由 `concept_labels` 的 `present` 给出，同句多词都是正例）。集合值 MIL 损失
\[
L_{\rm mil}=\frac1{|\mathcal C(x)|}\sum_{c\in\mathcal C(x)}
\left[-\log\sum_{j\in\mathcal S}\exp(a_{j,c})\right].
\tag{114.3}
\]
可选覆盖 hinge（第一臂默认 \(\lambda_{\rm cov}=0\)，只监控）：
\[
\alpha_{j,c}=\frac{\exp(a_{j,c})}{\sum_{j'\in\mathcal S}\exp(a_{j',c})},\qquad
u_j=\frac1{|\mathcal C(x)|}\sum_{c\in\mathcal C(x)}\alpha_{j,c},
\tag{114.4}
\]
\[
L_{\rm cov}=\frac1{|\mathcal S|}\sum_{j\in\mathcal S}
\big[\gamma-u_j\big]_+^2,\qquad \gamma=\frac{\rho_{\rm cov}}{|\mathcal S|}.
\tag{114.5}
\]
\(u\) 是 token 上的概率向量（每个词的 \(\alpha_{\cdot,c}\) 和为 1，平均后仍为 1）。$\gamma$ 取均匀份额的一半（\(\rho_{\rm cov}=.5\)）时，hinge 只惩罚“几乎不被任何词使用”的 token，不强制均匀注意力。

**M1（存在性下界；Lean `SetValuedMIL.le_milScore`）。** 对任意 \(j,c\)，
\[
a_{j,c}\le \operatorname{lse}_c:=\log\sum_{j'}\exp(a_{j',c}).
\tag{114.6}
\]
因此 \(L_{\rm mil}\le -\max_j a_{j,c}\)：最小化损失必然把每个词的**至少一个** token 抬到 \(-L_{\rm mil}\) 以上。这是“集合覆盖”的存在性证书。

**M2（一致性上界；Lean `SetValuedMIL.milScore_le_add_log`）。** 若 \(\forall j,\ a_{j,c}\le M\)，则
\[
\operatorname{lse}_c\le M+\log|\mathcal S|,\qquad
L_{\rm mil}\ge -M-\log|\mathcal S|.
\tag{114.7}
\]
所以损失不能靠“一个 token 很高、其余全低”无限下降；它要求整组 token 的分数一致地高（或至少一个 token 高到足以抵消 \(\log|\mathcal S|\)）。M1/M2 合起来给出 set-level 的夹层证书。

**M3（梯度支撑；Lean `TokenClozeReadout.token_weight_pos/sum_one`）。** 对分数求导
\[
\frac{\partial L_{\rm mil}}{\partial a_{j,c}}=-\frac{\alpha_{j,c}}{|\mathcal C(x)|},
\qquad \alpha_{j,c}>0,\quad \sum_j\alpha_{j,c}=1.
\tag{114.8}
\]
每个词的梯度是 token 上的凸组合，权重是**逐词 softmax**；不存在 pooled 读出把多个词压进同一共模方向的步骤。这是与 C315 的关键结构差异：C315 的梯度必须先经过 `masked_mean`，再进入一个 166 类 softmax；本节的梯度直接落在逐 token 分数上。

**M4（置换不变；Lean `SetValuedMIL.milScore_perm`）。** 对 token 置换 \(\sigma\)，
\[
L_{\rm mil}(a\circ\sigma)=L_{\rm mil}(a).
\tag{114.9}
\]
目标只约束 token **集合**，不约束 token 的顺序或空间排列。这既是“文本有损”的形式化（文本不指定是哪个 patch），也是本机制的诚实边界：它不能创造 instance identity，也不能替代区域/位置对应。

**M5（重复激励；Lean `SetValuedMIL.lse_two_le_duplicate` / `max_surrogate_duplication_witness`）。** 对两个 token 的分数 \(a\ge b\)，
\[
\log(e^a+e^b)\le \log 2+a,
\tag{114.10}
\]
即“把当前最大 token 复制一份”不会增大损失（通常减小）。在 max 代理下，两个集合
\[
A=\begin{pmatrix}1&0\\0&1\end{pmatrix},\qquad
B=\begin{pmatrix}1&1\\1&1\end{pmatrix}
\tag{114.11}
\]
的逐词最大值完全相同（都是 (1,1)），但 A 的两个词由不同 token 承担，B 的两个 token 都复制了最优值。因此**任何只看逐词最大值的损失都不能区分集合覆盖与单 token 复制**；需要覆盖 hinge（M6）或 PR/usage 监控。

**M6（覆盖 hinge；Lean `SetValuedMIL.coverage_hinge_zero_iff` / `coverage_hinge_nonneg`）。** 对任意 \(\gamma,u\)，
\[
\max(\gamma-u,0)=0\iff u\ge\gamma,\qquad \max(\gamma-u,0)\ge0.
\tag{114.12}
\]
零集内梯度为 0；越界 token 收到把 \(u_j\) 抬到 $\gamma$ 的梯度。它不改变 MIL 的最优集合，只排除“死 token”；B=1 逐样本有定义，无跨 batch 统计。

**M7（去均值对共同平移不变；Lean `SetValuedMIL.centerBy_add_const`）。** 对任意 \(v\in\mathbb R^d\)，
\[
\operatorname{center}(z+v)=\operatorname{center}(z),
\tag{114.13}
\]
因此 MIL 分数对“所有 token 加同一个向量”完全不变：把全部 token 压到同一共模向量后，\(\tilde z_j=0\)，分数退化为 0，损失为 \(-\log|\mathcal S|\)，远劣于任何非共模覆盖解。这条不变性把 M5 的重复激励限制在**非共模**的最优 token 上；M5 的抽象见证（B 集合两个 token 都复制同一个最优值）在共模方向被 M7 排除，但在非共模方向仍可能出现“多个 token 复制同一个非共模最优值”的退化，需 PR/usage 监控。

**几何可实现性与锚相干界（prose，未 Lean 化）。** M5 的见证是**抽象分数矩阵**，不保证能被 cosine 锚实现。对单位锚 \(W\)（\(K\times d\)）与任意单位 \(z\)，令 \(u_c=\langle z,\hat w_c\rangle\)。由 Cauchy–Schwarz 与 Gershgorin（对 Gram \(G=WW^\top\)，\(\rho=\max_{c\ne c'}|\langle\hat w_c,\hat w_{c'}\rangle|\)）：
\[
\frac1K\sum_{c=1}^K u_c
\le \sqrt{\frac{1+(K-1)\rho}{K}}.
\tag{114.14}
\]
单个 token 的平均分数被锚相干 \(\rho\) 限制；\(\rho\) 越高，共模/质心解越有竞争力。

**C114 CPU 预检（2026-12-14，真实 166 词锚，无训练）。** 在 `.trae/c329-anchor/anchor_w.pt`（166×256，\(\tau=.07\)）上直接计算：

| 设置 | 锚相干 | 理想 4 token | 质心 256 token | 随机 256 token |
|---|---|---:|---:|---:|
| 原始余弦 | max .9966 / mean .4265 | **−14.29** | **−13.47** | −6.03 |
| 每图 token 去均值 | 同上（锚未变） | **−11.90** | **−5.67** | −5.96 |

- 原始余弦下，质心解只比“每词一个专用 token”差 **0.82 nat**（几乎最优）；M5/M7 的警告在真实锚上成立。
- 每图去均值后，质心解降到随机基线附近（−5.67 vs −5.96），而 4 个专用 token 仍有 −11.90；“4 个专用 + 252 随机”混合为 −10.28。共模塌缩被构造性排除，非共模覆盖信号保留。
- 覆盖 hinge 对质心解**无效**：质心解的 usage 熵为 \(\log 256\)、coverage=0（所有 token 被均匀使用）；它只惩罚死 token，不惩罚“所有 token 同向”。因此去均值是必需项，覆盖 hinge 只是补充。
- 备选白化锚（中心化 + 协方差 \(^{-1/2}\)，floor \(10^{-3}\lambda_{\max}\)）也能把质心解压到理想值以下（gap +1.66 nat），但它改变锚的语义几何、且锚协方差极病态（71% 特征值 <\(10^{-2}\)、38% <\(10^{-4}\)）；第一臂不采用，保留为对照。

**p0h 固定锚基线（1024 行 / 875 active / holdout 205，seed123）。** `dev/eval_anchor_gate.py` 在同一 C329 锚上测得：micro **2.93%**、macro **0.93%**（0.86× chance）、maxshare **58.0%**、coverage **1.85%**（54 个 holdout 类里只有 1 类被命中）、PR/d **0.0743**。即 p0h 不仅 macro 低于 chance，而且预测高度集中、覆盖极窄；C315 的 100 步增益也集中在 2 个 gold 类。因此 C378 的 G2 不能只要求“coverage 不降”，必须要求 **coverage ≥ +5pp 且 ≥0.10**；否则 micro/macro 的提升仍可能是类先验。

**预检结论。** 第一臂的机制定义为 **“每图 token 去均值 + 原始锚 MIL”**；原始（未去均值）MIL 只作机制诊断臂，用来验证 0.82 nat 的质心竞争是否在训练中真实发生。

**与 C315/C338 的区别。**
1. 不是 pooled CE：C315 的 `masked_mean` 把句内所有词压进一个向量，本节的梯度逐词、逐 token；C340 的类先验瓶颈在结构上被绕开（但仍需 macro 门禁验证）。
2. 不是 token 读出 P：C338 训练 \(P\) 与 encoder，收益是联合重拟合；本节冻结文本锚 \(W\)，不引入 \(P\)，只训图像侧 token。
3. 不是 region–phrase margin（C253）：不需要区域标注，不用 hinge 的 pair gap；正例是 caption 词集合。**勘误（C377）**：token 维 logsumexp 的分母只对同一词的图像 token 求和，**不提供词类负例**；原式对未在 caption 出现的词没有任何损失项。同句其它词不屏蔽，是因为集值目标允许一个 token 同时服务多个词，而不是因为存在隐式词类对比。需要类间判别时，必须另加词类维 softmax/多标签目标（见本节 C377 修正）。
4. 不是 C315 的多正例 pooled CE（C321）：C321 的目标是 pooled 向量上的均匀分布，本节是逐词 token 集合的 logsumexp；C321 的“首词精度下降、any-correct 不显著”不直接适用于本节。

**预期失败模式与门禁。**
- **类先验吸收**：micro 升、macro/maxshare 不动（C340 的教训）。主判据必须是 **macro 逐词 top-1 + maxshare + 逐词覆盖率**，不能只看 micro。
- **token 塌缩**：PR/d 下降；门禁 \(\mathrm{PR}/d\ge0.8\times\) init，rms ∈ [.85,1.05]，无 NaN/OOM。
- **非共模复制/秩塌缩**：若 PR/d 下降或逐词 argmax token 高度重合，第二臂再加覆盖/分配（新预注册），不在第一臂同时改两个变量；共模塌缩已由去均值排除（M7）。
- **锚质量**：166 词锚是 307 行拟合的线性/余弦头，文本自身 test top-1 约 20%，不是完整语义空间；图像侧收益必须与同锚的文本侧、行置换 null 和 control 比较。

**预注册草案（未跑）。**
- 基座：C315 配方（p0h init、0.3B、B=1/g=4、100 步、SigLIP 166 词、冻结锚、`text_weight=0`）。
- 臂 A：control（`shared_concept_weight=0`、MIL 权重 0）。
- 臂 B：pooled CE（C315，w=.1）。
- 臂 C：raw MIL（w=.1、`shared_concept_token_center=0`、\(\lambda_{\rm cov}=0\)）——机制诊断，预期出现质心竞争。
- 臂 D：centered MIL（w=.1、`shared_concept_token_center=1`、\(\lambda_{\rm cov}=0\)）——主臂。
- 主判据：D 的 macro 逐词 top-1 相对 B 的配对差（行 bootstrap，两个窗口）；maxshare 不升；PR/d ≥0.8×init；teacher/ridge 不退化。
- 次级：C vs D 的 PR/d、usage 熵、逐词 best-token cos；若 C 出现 PR 下降/质心竞争而 D 不出现，预检成立。
- 停止：D 的 macro ≤ B 且 PR 下降 ⇒ 停，转覆盖/分配（新预注册）；不扫权重/温度/步数，不延长到 200 除非 100 步两窗都过。

**边界（诚实）。**
1. 这是**语义集合对齐**，不是 instance 对齐；M4 明确说明它不约束 token 排列，不能替代区域/位置对应或 decoder 使用。
2. M1/M2/M5/M6 是有限代数事实；不证明 cosine 可达性、优化收敛、开放词表、与 JEPA/重建项的交互或生成收益。
3. 锚 \(W\) 是文本侧拟合的探针，不是完整语义空间；166 词是粗粒度视觉词，背景/共现捷径仍可能存在。
4. M5 的重复激励是**未归一化 logsumexp** 的性质；若改用 \(-\log\frac1S\sum_j\exp(a_{j,c})\)，复制激励仍在（见 (114.10) 的直接推论），但尺度不同；本节固定未归一化形式，避免引入额外的 \(\log S\) 门禁歧义。M7 只排除**共模**复制；非共模复制仍需 PR/usage 监控。
5. 不证明“文本词集合”与“图像区域”一一对应；一个 token 可以同时服务多个词（如红色汽车），这是集值目标的特性，不是缺陷。

**Lean 状态。** `lean-math/LeanMath/Encoder/SetValuedMIL.lean`：M1 `le_milScore`、M2 `milScore_le_add_log`、M4 `milScore_perm`、M5a `lse_two_le_duplicate`、M5b `max_surrogate_duplication_witness`、M6 `coverage_hinge_zero_iff`/`coverage_hinge_nonneg`、M7 `centerBy_add_const`、M8 `le_milScore_of_cover`/`milLoss_le_neg_kappa_of_cover`；M3 复用 `TokenClozeReadout` 的 `token_weight_pos/sum_one`。已注册到 `LeanMath.lean`，全量 `lake build` **18684 jobs 通过、无 sorry**。

**M8（可辨识性反例；Lean `SetValuedMIL.le_milScore_of_cover` / `milLoss_le_neg_kappa_of_cover`）。** 设固定 token 集合 \(\mathcal T\)（与图像无关）满足：\(\forall c,\ \exists j\in\mathcal T,\ a_{j,c}\ge\kappa\)。则对任意词 \(c\)，\(\operatorname{lse}_c\ge\kappa\)，于是任意 caption \(\mathcal C\) 的损失满足
\[
L_{\rm mil}(\mathcal C)=-\frac1{|\mathcal C|}\sum_{c\in\mathcal C}\operatorname{lse}_c\le-\kappa,
\tag{114.17}
\]
**与 \(\mathcal C\) 的具体内容无关**。因此 presence-only 目标（114.3）不能排除“同一组万能 token 服务所有 caption”的解，也不能强迫 token 集合随图像变化。定量见证（C378 实测锚，166 词、\(d=256\)）：单方向 \(\bar w/\|\bar w\|\) 对全部锚词的平均 cos 为 **0.622**；贪心覆盖给出 \(\kappa=.70\) 需 **61** 个固定方向、\(\kappa=.90\) 需 **62** 个、\(\kappa=.95\) 需 **73** 个，均 $\ll|\mathcal S|=256$。即 (114.17) 的 caption 无关近优解在真实锚的几何下**可构造**，不需要优化巧合。M7 只排除共模单点解，不排除这种“锚锥覆盖”解；M2 的 \(\log|\mathcal S|\) 一致性压力反而奖励“很多 token 同时中等偏高”，与覆盖解方向一致。

**C378 实验结果（2026-12-14，Flickr 29k 流、p0h init、0.3B、B=1/g=4、100 步、seed42、四臂）。** 预注册与启动见 [C378 报告](../experiments/2026-12-14_c378-set-mil/README.md)。固定评估：1024 行 / 875 active / seed123 holdout 205，锚冻结不重拟合；macro 在 43 个 train-pool 与 holdout 共现类上平均，coverage 分母是 holdout 的 54 个 gold 类，chance（预测限制在 92 个 train 类）≈1.09%。

| 臂 | 语义损失 | micro | macro | maxshare | coverage | PR/d |
|---|---|---:|---:|---:|---:|---:|
| init（p0h） | — | .0293 | .0093 | .580 | .0185 | .0743 |
| A control | 无 | .0585 | **.0243** | .766 | .0370 | .1295 |
| B pooled | pooled CE | .0732 | .0213 | .463 | **.0556** | .0763 |
| C raw MIL | 原始余弦 | .0000 | .0000 | .688 | .0000 | .0337 |
| D centered MIL | 去均值 | .0488 | .0211 | .571 | .0185 | .0446 |

- **G1 失败**：D−B 的配对 \(\Delta\)macro \(=-0.0002\)，95% CI \([-.012,+.012]\)，且 D 的 macro 低于 A control；不存在 +3pp 语义增益。
- **G2 失败**：D 的 coverage 回到 init（.0185），maxshare 高于 B；**G3 失败**：D 的 PR/d \(.0446<0.8\times.0743\)。步时 D/A \(=1.02\)、无 NaN。
- **G4/G5**：G5 成立——C 的 PR/d .0337 最低、`s₁` .304（init .165、A .106、B .160、D .206），且其在 pooled 空间 micro 为 0，说明原始余弦 MIL 的下降主要来自 C114 预检预测的质心/共模竞争，而不是词义写入。
- **逐词分解（回答“macro 从哪来”，未中心化读数）**：holdout gold 以颜色词（blue 37、red 22、black 21、white 17、green 15）和数词（two 11、three 7）为主。A 的 macro 全部来自 `two`（recall 1.00，maxshare .766，颜色 macro .006）；D 也只保住 `two`（.91，颜色 macro 0）；**B 是未中心化读数下唯一保住颜色语义的臂**（red .32、black .14、颜色 macro .058，接近 init 的 .050），且 maxshare 从 .766 降到 .463。即 pooled CE 有真实但窄的语义效应，token 集合臂没有；中心化读数下 B 的宽词 macro/coverage 更高（见下），说明这些逐词数字强依赖读数协议。
- **集合读出（MIL 自身坐标，一次性诊断，非预注册主判据）**：远端按 (114.1)–(114.3) 同一公式导出逐词 `lse` 与 `max-cos`。D 的 set-argmax macro **0**（maxshare .31）；每行 present 词的平均 lse \(.736\) 与 absent 词 \(.852\)（\(\tau\) 单位，零对齐基线 .388）几乎同高，absent 词的最高 max-cos 达 **.932**；present-vs-absent 的逐行 rank-AUC 为 lse **.370** / max-cos **.369**（A/B/C 分别 .44/.46/.40、.36/.38/.42，全部 <0.5）。即在集合坐标里，D 的 token 集合对所有词（含未出现词）都给出高分，present 与 absent 不可区分——这是 M8 覆盖解的直接实测，也是 C377 类间 CE 修正所针对的同一缺陷。
- **C 的假阳性警惕**：C 的 set-argmax micro 17–18% 看似高，但 maxshare .91–.97 且全部来自单一类 `blue`（gold 18%），仍是类先验而非语义；不能据此说 raw MIL“在集合坐标有效”。
- **裁决**：在 100 步 / 166 词 / 冻结锚预算下，presence-only 集合值 MIL（含去均值版本）**不被支持**；不扫权重/温度/步数，不延长 200。可复用结论是 (i) 原始余弦 MIL 的质心竞争已被实测确认，(ii) 去均值只排除共模单点，**不能**排除 M8 的锚锥覆盖解，(iii) 词义写入需要**词类间判别**（C377 的 (114.16) 类间 CE）或**容量/稀疏约束**（限制每词可用的 token 数或令 \(|\mathcal S_{\rm eff}|<|\mathcal W|\)），或 caption 级负例；三者都必须重新推导与预注册，不在本轮叠加。
- **边界**：单 seed、100 步、400 次配对曝光；eval 行与训练流同源，且 C381 已逐行核对 eval1024 首 caption 与训练 parquet row 0–1023 **1024/1024 完全相同**，故不是独立测试集；训练 `shuffle_buffer=10000`，各行是否实际被采样尚未重放，不能声称全部记忆，也不能声称未见图像泛化。后续需用 row≥20000 或独立数据集；holdout 只有 205 行、43 个被评估类，多数 gold 类仅 2–3 行；set 读出是事后诊断，不能替代预注册的 pooled 主判据；不声称 instance、区域对应、decoder 或生成收益。

**C378 事后读数诊断（hypothesis-generating，不改变上面的预注册裁决）。** 主判据用的是未中心化 cosine，而 §2.2.107/§2.2.108 与 C354/C361 已证该类读数有强类偏置（\(b_c=\langle\mu,w_c\rangle\)）。用同一批 `raw/features/*.npz` 补三套只读读数（通用脚本 `dev/readout_variants.py`，机读结果 `readout_variants.json`）：

1. **中心化**（图像侧减 train-pool 全局均值、锚侧减锚均值，1 个向量、无逐类参数、无标签）：seed123 holdout 205 的 macro 为 init .0080 / A .0122 / B **.0442** / C .0301 / D .0037；maxshare 为 .063/.059/**.044**/.171/.093，coverage 为 .056/.074/**.111**/.074/.056。配对：B−A \(+.0300\)，CI \([-.0161,+.0748]\)；B−init \(+.0345\)，CI \([-.0057,+.0750]\)；D−B \(-.0405\)，CI \([-.0794,-.0028]\)。
2. **5 折 OOF**（875 active 行，每折 μ 只用其余折估计，预测限制在该折训练类）：macro 为 init .0096 / A .0058 / B **.0331** / C .0269 / D .0063，coverage 为 .097/.097/**.165**/.097/.087，maxshare 为 .058/.054/.071/**.178**/.094。配对：B−A \(+.0301\)，CI \([+.0135,+.0456]\)；B−init \(+.0266\)，CI \([+.0125,+.0425]\)；D−B \(-.0295\)，CI \([-.0451,-.0132]\)。pooled 的增益不是类先验（maxshare .071、coverage 16.5%）。
3. **kNN**（不拟合，train 行 gold 首词 cos 投票）：init 在 k=5 已有 micro .112 / macro .087，pooled k=5 为 .088/.020、k=10 为 .117/.034。**词身份在 Z 的近邻结构里本来就存在**（p0h 已可读），线性文本锚读不出不等于信息不存在；目标应是“把 Z 的语义邻域对齐到文本锚坐标”，而不是从零注入词信息。

**与 §5.5（并行工作的逐类截距校准 + 第二窗口）的冲突必须保留。** 那套读数（307 行逐类截距，92 个类参数）在 W2 上得到 raw-MIL > pooled（\(\Delta\)macro \(+.0335\)，CI \([+.0208,+.0466]\)）；本节用 1 个全局均值中心化在 875 行 OOF 上得到 pooled > control，且 raw-MIL 的 maxshare 是 pooled 的 2.5×、coverage 更低。两套读数的**参数容量（92 vs 1）、行集、分数形式（pooled cosine vs token-LSE）**都不同，谁更好没有被判定；两套都是事后选择。可复用的结论只有：(i) 未中心化 cosine 不能做主判据；(ii) centered-MIL 的集合解在两套读数下都无收益（OOF D−B \(-.0295\)，CI 排除 0），M8 覆盖解不因此被解除。**任何后续机制必须在新预注册里固定读数协议，并同时报告中心化、逐类校准与 kNN 三种读数，不允许事后挑选。**

**C378 跨模态实例诊断（回答“词义增益是不是 instance 对齐”）。** 用 `dev/compare_paired_pooled_retrieval.py`（holdout 205、行置换 null、配对 bootstrap）与逐行中心化配对余弦（1024 行）：pooled vs init 的 MRR .0228→.0290（1.27×，\(\Delta+.0062\)，CI \([-.0008,+.0141]\)），top-1 \(0\to.0049\)；raw-MIL vs init MRR .0228→.0324（\(\Delta+.0096\)，CI \([+.0001,+.0205]\)）；pooled vs control \(\Delta+.0034\)，CI \([-.0064,+.0132]\)，top-1 不变。逐行中心化配对余弦（真实−置换）：init \(+.0010\)、control \(+.0060\)、pooled \(+.0143\) \([+.0062,+.0222]\)、raw-MIL \(+.0349\) \([+.0242,+.0451]\)、centered-MIL \(-.0039\)；但 1024 路 i2t/t2i top-1 对所有臂都在 0–0.29%（chance .098%）。**结论：词级增益没有转化为实例级跨模态对齐**；raw-MIL 的配对 margin 最大却词读出为 0，说明配对余弦 margin 可被非语义方向驱动，不能当作语义证据。当前证据支持“pooled CE 写入的是词级 quotient，不是 instance 绑定”，与 C249/C352d 一致。

**C378 语义几何 vs 线性可读性（回答“pooled CE 改了什么”）。** (a) 图像 Z 对 “两行 caption 至少共享一个 lexicon 词” 的中心化 cosine AUC：init .5494、control .5515、pooled .5491、raw-MIL .5485、centered-MIL .5342；打乱 caption 的 null .497–.499；逐词 within−outside 在 init 已有 ocean \(+.50\)、guitar \(+.39\)、beach \(+.38\)、dog \(+.36\)。即 **Z 的语义几何在 init 就存在，100 步四臂基本没改变它**（centered-MIL 略破坏）。(b) 正交桥 split（fit 50% active、eval 另一半、3 seeds，`dev/probe_bridge_readout.py`）：pooled 的 fresh-centered macro .0358（2.85× chance）、fresh-bridge .0260（2.09×）、maxshare .095/.087；同一 ckpt text-centered .0251（2.59×）。**桥没有比纯中心化更好**，缺口不是图像/文本坐标间的固定线性旋转。综合：pooled CE 的收益是**把 Z 已有的语义几何对齐到文本锚可读的坐标**（线性读出上升），而非注入新信息（kNN、聚类 AUC 不升）。这把目标重新表述为“提高 Z 对文本锚的线性可读性/可交流性”，并说明效应小的原因是 166 词探针覆盖窄、信息量未增；下一步应增加可读词覆盖/监督带宽，或直接优化线性可读性，而不是继续改 token 聚合。

**C378 AP 读数与 top-1 天花板（读数修正）。** 同一锚与 OOF 协议下，**文本侧自身**的 top-1 macro 只有 .0206–.0292（init .0269、control .0276、pooled .0206、centered .0292），而图像 pooled 为 .0331：top-1 macro 被锚与 43 类标签结构封顶在 3% 附近，不能再作为灵敏度主判据。改用 C377 同口径的逐词跨图像 AP（85 个正例 ≥5 的词；`dev/eval_anchor_ap.py`，机读 `anchor_ap.json`）：

| 臂 | AP raw | AP centered | balanced | null | lift | text AP |
|---|---:|---:|---:|---:|---:|---:|
| init | .0379 | .0367 | .0370 | .0370 | 0.99× | .0590 |
| control | .0351 | .0368 | .0371 | .0371 | 0.99× | .0615 |
| pooled | **.0602** | .0537 | .0543 | .0367 | **1.46×** | .0629 |
| raw MIL | **.0763** | .0707 | .0713 | .0371 | **1.90×** | .0626 |
| centered MIL | .0441 | .0399 | .0402 | .0371 | 1.08× | .0625 |

双窗口（行 0–511 / 512–1023，各自 ≥5 正例词集，null 20 次置换）：win0 init .0504(null .0536)、control .0522(.0527)、pooled .0783(.0493)、raw .0940(.0487)；win1 init .0470(.0515)、control .0497(.0506)、pooled .0724(.0546)、raw .1006(.0485)。**pooled/raw 的 AP 增益在两半都复现，init/control 始终在 null 附近。** 逐词 pooled−control：20/85 词 \(\Delta\)AP ≥.02、均值 \(+.0251\)，q4 高频 \(+.079\)、q1 稀有 \(-.001\)。**边界**：AP 可被共模方向抬高（raw 的 AP 最高但 top-1 maxshare .688），必须与 maxshare、balanced、逐词表同报；AP 是 C381 起的预注册主判据。

**C381 pooled 剂量响应（已跑，2026-12-14）。** 同一 C378 代码快照（train.py 8af283d3 等），100/200/300 步、B=1/g=4、seed42，全部 EXIT=0。中心化 AP：pooled **.0537 → .0792 → .0880**，对应 null lift **1.46× → 2.14× → 2.37×**；balanced .0543 → .0800 → .0889；两个 control 始终在 null（control_100 .0368/lift .99、control_300 .0359/lift .98）。配对 bootstrap（2000 reps，向量化 AP 与逐词实现逐值核对）：pooled_100−control_100 \(+.0172\) \([+.0116,+.0227]\)；pooled_300−pooled_100 \(+.0355\) \([+.0283,+.0434]\)；pooled_300−control_100 \(+.0526\) \([+.0445,+.0608]\)。OOF top-1 macro（次要）同步上升 .0331 → .0438 → .0570，coverage .165 → .184 → .204；双窗口 AP 复现（win0 .0783→.1049→.1146，win1 .0724→.1102→.1277）。

门禁：G1/G2/G5 过；G4 的 pooled 谱/步时/健康项过，但**同 fixed-eval 的 token 级 PR/d 因 ckpt 已清理而缺失**（训练窗 token PR 仅旁证）；**G3 仅 maxshare 子门失败**（pooled_300 .123 > .10），但主导预测类是 `dog`（share .123、goldN 13、命中 11 ⇒ recall .85），而 control_100 的主导类是 `coffee`（share .054、goldN 1、命中 0）——即集中来自语义正确的高召回词，不是类先验。**裁决 partial go**：按预注册严格措辞不转默认，保留为语义对齐候选基线；下一步是第二 seed 的 300 步复现、把 maxshare 守卫改为“maxshare + 主导类 goldN/hits/recall 联合判定”，以及扩大可读词覆盖（稀有词 q1 仍无增益，是当前天花板）。详见 [C381 报告](../experiments/2026-12-14_c381-pooled-dose-response/README.md)。事后补做的无标签 paired-instance 检索不构成新门禁：205 行 holdout 上 pooled_300−pooled_100 的双侧平均 MRR \(+.0079\)（95% CI \([-.0036,+.0206]\)），pooled_300−control_300 \(+.0110\)（\([-.0007,+.0248]\)），均跨 0；完整 1024 行 i2t/t2i top1 仅 1/1024、2/1024。故只能记为弱排序趋势，不能声称 instance 对齐或 decoder/生成迁移。进一步的读出分层（同一 875 行/85 词、5 折 OOF、ridge λ=1、kNN k=20）为：pooled 100/200/300 的监督 ridge AP **.2000/.1976/.1968**（init .1967、control300 .1945），kNN AP **.1427/.1492/.1428**（init .1464）；同期冻结锚 AP .0537→.0792→.0880。故剂量响应支持**固定文本锚接口/商空间可读性**增强，而未观察到词级线性或邻域可解码容量增加；这些是描述性点估计、无配对等价检验，不证明所有语义容量或非线性信息完全不变，也不支持继续单靠加步数追求新语义信息。

**C387 seed43 复现（已跑，2026-12-14）。** 同一 C378 代码快照、300 步、B=1/g=4、seed43：pooled centered AP **.0889**（lift 2.44×、balanced .0896），control43 .0379（1.02×）；配对 pooled43−control43 \(+.0528\) \([+.0445,+.0612]\)，pooled43−pooled42 \(+.0011\) \([-.0073,+.0100]\)（不是 seed 等效检验）；OOF top1 macro .0742、maxshare .080、coverage .214；两个 512 行窗同号。R1/R2/R3/R5 通过；R4 的 EXIT、无 NaN/OOM、步时（末 25 步比 .998）与全 1024 行 pooled PR/d .0840（1.11× init）通过，但**固定 eval 的 token 级 PR/d 未取得，不能宣称完整 R4 通过**。同口径读出分解：5 折 OOF 图像 ridge AP .1999、近邻 AP .1488、共享部分 AP .1338、投影能量 .671（与 seed42 的 .1968/.1428/.1336/.671 同带）⇒ **跨 seed 复现的主要是「锚接口/朝向效应」，没有观察到共享子空间增长**。4096 行 fit 的独立监督图像探针从 init .2740 到 pooled .2835（Δ+.0095，词 bootstrap 95% CI [+.0017,+.0179]），文本探针 Δ+.0127；二者都小于预注册 .02 效应带，但统计区间不排除小的正变化，故不能写成“语义容量严格不变”。详见 [C387 报告](../experiments/2026-12-14_c387-pooled-seed43-300/README.md)。

**C387 附录 A（接口可学性，2026-12-14）。** 用 4096 行（index 1024–5119）拟合、1024 行 eval（875 active/85 词）：图像侧探针 B=.274/.284、文本侧探针 C=.295/.308（A1/A2 过）；图像→文本特征线性映射 M 再经**文本监督帧**读出得 **.213/.219**（置换 null .036），而经**冻结锚**读出只有 .055/.061。补充互读（同 4096 行、点积）：文本帧读文本 .292/.304、读图像只有 **.044/.057**；图像帧读图像 .276/.281、读文本 .038/.043。结论：**配对学出的线性接口在单个 ckpt 内可学**（到图像侧容量的 ~78%），冻结 307 行锚是弱读出（它读文本自己也只有 .059/.061）；M 不跨 ckpt 便携（p0h 的 M 用于 pooled300 退化到约 .10），且不等于共享容量或 instance/decoder 对齐。

**C392 校准锚训练检验（2026-12-14，100 步、seed42、单臂；并行实验已有结果）。** 把 C387-A 在 p0h/4096 fit 学出的无截距 \(M_0W_{T0}\) 折成 166 行冻结锚 \(V_0\)（8 个零文本正词行回退原 A），其余同 C381 pooled100。原始 A 读数从 init .0367 降到 **.0349**，相对 C381 pooled100 .0537 的配对差 **−.0195**（95% CI [−.0248,−.0141]）；V0 自身 centered AP .0801（init .0602、C381 pooled100 在 V0 下 .0528），相对 C381 同 V0 +.0297（CI [+.0214,+.0395]）。这是典型的 **self-readout-only**：训练更适配 V0，但没有迁移回独立原锚，不能称更好的共享语义坐标；也不否定 C387-A 的“每 ckpt 内线性 M 可学”，因为该 M 是 p0h 特异且不跨 ckpt 便携。报告与原始 JSON 在 `experiments/2026-12-14_c392-calibrated-concept-anchor/`（该目录由并行流程维护，此处只引用已存在的 `ap_original_A.json`/`ap_calibrated_V0.json`）。

**曝光-响应（C381 事后描述性分析）。** 用 eval1024 的逐词正例率近似 300 步 × g=4 = 1200 对的曝光：`corr(log exposure, ΔAP@300)=.388`；按正例率分组，<.01（<12 次曝光）的 21 个词平均 ΔAP **+.002**（不动），.01–.02（12–24）+.024，.02–.05（24–60）+.092，≥.05（≥60）**+.132**。即稀有词的地板由**曝光/数据覆盖**决定，而不是词义不可学；继续加步数应先推动 mid-frequency，稀有词需要更多 caption/词表覆盖。该关系只用 eval 分布近似训练曝光，是描述性证据，不构成因果定理。**释义泛化（C381 事后）**：训练/主 AP 只用首句，但在“同图其余 4 句出现、首句未出现”的 83 个词上，pooled_200/300 的 AP 为 .0488/.0428，control_100/300 为 .0276/.0308；pooled_300−control_100 \(+.0169\)（1000 次行 bootstrap，95% CI \([+.0097,+.0239]\)），而 pooled_300−pooled_200 \(-.0067\)（\([-.0152,+.0009]\)）。故收益部分迁移到未监督的同图释义词，不是纯首句用词记忆；但 300 步在该指标上不优于 200，且“其他 caption 提及”不是视觉接地的充分标签，不能据此直接采用 all-caption 多正例训练。

**读出分层：AP 是接口读数，不是 Z 的语义容量（C378 特征，2026-12-14 只读追加）。** 上面的 AP 只经过一种读出——冻结锚的 centered cosine。用同一批 1024 行 / 875 active / 85 词与同一行置换 null，比较三种读出：(i) 冻结锚 cosine（上述 AP）；(ii) OOF 近邻读出（\(k=20\) 邻域的 cos 加权词票数，不拟合参数）；(iii) 监督线性探针（OOF 折内岭回归 \(W=(X^\top X+\lambda I)^{-1}X^\top Y\)，\(Y\) 为 caption 多热词标签，\(\lambda=1\)）。结果（init/A/pooled/raw/centered）：近邻 AP **.1464/.1591/.1427/.1258/.1074**，探针 AP **.1967/.1965/.2000/.1994/.1981**，冻结锚 AP .0367/.0368/.0537/.0707/.0399；三种读出的 null 都在 .034–.037（探针 null .0339，5.8× lift）。三点结论：(1) **p0h init 未经语义训练的 Z 已有 .197 的词级线性可解码容量**（51/85 词 ≥.10、32/85 ≥.20；dog .87、beach .84、snow .78，底端 cup/scarf/bottle ≈.01）；(2) 训练在该 ridge/kNN 口径下**未显示容量增加**（pooled .2000 vs control .1965，\(\Delta+.003\)；近邻读出反而 .1591→.1427；均为描述性点估计、无等价检验），即没有证据表明 pooled 锚 CE 注入新的词级线性/近邻信息；C381 的 200/300 步同口径复算给出同一结论（探针 .1976/.1968、近邻 .1492/.1428、control_300 .1945/.1551，全部与 init .1967/.1464 同带；文本侧探针 .1535–.1592 也平），而同期锚 AP 单调升到 .0880；(3) 因此 C381 的 .0880 只有探针容量 .20 的 **44%**、近邻容量 .14 的 **62%**，训练真正改变的是「Z 与 166 个冻结锚方向的对齐」，属**跨模态接口**读数，剂量效应是接口效应；同一锚读文本特征也只有 .0590–.0634（各臂）而文本探针 .1535–.1592，说明**瓶颈在 307 行拟合的 166 词线性余弦锚本身**，两模态词信息量相当（图像 .197 vs 文本 .158）。**共享子空间是否被放大（同一批行，C381 `subspace_overlap_arms.json`，`dev/probe_shared_subspace.py`；描述性折均值，无配对区间/等价检验）**：把 OOF 折内的图像探针 \(W_{\rm img}\) 投影到文本探针 \(W_{\rm txt}\) 的列空间，6 个臂（init/control_100/pooled_100/pooled_200/pooled_300/control_300）的共享部分 AP 为 .139/.156/.148/.147/.134/.161、正交部分 .100/.112/.114/.114/.110/.106、投影能量比 .681/.668/.668/.668/.671/.675、主角余弦中位数 .93。即**两模态词子空间在该线性探针口径下本来就高度重叠（能量 .67），但未观察到训练放大共享子空间**（control_300 的共享 AP 反而最高；不排除其他探针/非线性定义下的变化），.037→.088 的锚 AP 提升只是 Z 相对 166 个锚**特定方向**的朝向变好。后续任何声称「扩大跨模态共享语义」的机制，必须以共享部分 AP 或投影能量比**超出 .13–.16 / .67 带**为可测目标，而不是只看锚 AP。**线性接口评分上限更正（C387-A 前置审计）**：不能再用冻结弱锚给 image→text 映射评分后要求恢复大部分图像词容量——真实文本经该锚只有 AP≈.059，原 A3 的 .192 对完美映射也不可达。改用 fit 行监督文本探针 \(W_T\) 评分：p0h/3072 fit、1024 eval 上 \(M:Z_I\to Z_T\)（map λ=1）后 AP **.2048**（图像/文本探针 .2660/.2791、直接 image→\(W_T\) .0407、打乱配对 null≈.0376）；C381 五折 OOF 的 M λ=1→\(W_T\) 为 init .1613、control300 .1586、pooled300 .1629（λ=10 为 .1663/.1647/.1668）。故**每个 ckpt 内的线性跨模态接口可学习**，旧 cross-map≈.077 只说明弱锚读数低，不证明几何不相容或必须上非线性。M 是 ckpt 特异校准：p0h/3072 拟合的同一 M+W_T 用于 control300/pooled300 仅 .1477/.0990（map λ=1），不可宣称跨 ckpt 可移植标架；OOF 差异无配对区间，不支持“训练显著扩大共享结构”的强结论。通用入口 `dev/fit_crossmodal_adapter.py --score-text-probe` 保留两种评分。

**边界**：探针用同一批行的 caption 词标签做 OOF 拟合，衡量线性可解码性而非零样本跨模态对齐，且不排除共现/场景捷径；三种读出的零假设不同，数值只能同表比较；单 seed、100 步（300 步点来自 C381）。**下一步含义**：若要提高「文本可读的语义对齐」，瓶颈在把 Z 映射到锚/文本坐标的接口，继续用同一冻结锚训练编码器只会逼近饱和；检验它需要与 eval 行不重叠的拟合行（当前特征只有 1024 行，需扩行导出）。详见 [C378 §5.11](../experiments/2026-12-14_c378-set-mil/README.md)。

**C378 固定 512/W2 校准补充（2026-12-14，只读 ckpt 复用；不改变上述裁决）。** 用与 C315 相同的固定 512 行 eval 和 `skip=512` 的第二 512 行复算，并先用 C315 特征校验比较器后：未校准 raw-MIL 首词仍为 0；但每臂仅在 W1 前 307 行估计逐类 logit 截距后，raw-MIL 对 pooled 的 val+test macro 差为 **+.0540**（分层 95% CI [+.0349,+.0743]）。W2 冻结该偏置后 Δmacro **+.0335**（[+.0208,+.0466]）、micro .1027 vs .0246；不屏蔽同句其他正词时仍为 .096 vs .025。与此同时，raw-MIL step100 token PR/d=.0511（control .0899、pooled .0678），i2t direct-ridge top1 4→1、MRR .1053→.0868。故只能把“**类间校准后的词排序**”作为新run的待确认假设，不能宣称整体 Z/instance 对齐、信息无损或原 G1 已过；也不因此延长本 run。W2 的 present−absent 均分差为 +.105，与上述另一 holdout 的 absent 更高不一致，M8 覆盖解的适用范围仍需逐窗报告。详见 [C378 §5.5](../experiments/2026-12-14_c378-set-mil/README.md#55-独立-512-行评分与第二窗口复核补充不替代-52-主协议)。

**C377 修正与类间 CE 分支（DEV，已实现 opt-in；100 步主假设未通过，不转默认）。** 上述 \(L_{\rm mil}\) 只优化 caption 中出现的词，跨样本排序不是其零集的充分条件：若每张图都有一组覆盖全部锚词的 token，则不同 caption 的损失都可以很低；M7 只排除共同的**单点共模**解，不排除非共模的“万能词袋”集合。为此新增 `shared_concept_token_class_ce=1`：仍用 (114.1) 的 token-LSE \(s_{ic}\)，但把它作为第 \(c\) 个类的 logit，在词类维计算与 §2.2.83 相同的均匀多标签目标
\[
p_{ic}=\operatorname{softmax}_c(s_{ic}),\qquad
t_{ic}=\frac{\mathbf 1[c\in\mathcal C(x_i)]}{|\mathcal C(x_i)|},\qquad
L_{\rm clsc}=-\frac1{|\mathcal B_a|}\sum_{i\in\mathcal B_a}\sum_c t_{ic}\log p_{ic}.
\tag{114.16}
\]
此时 \(\partial L_i/\partial s_{ic}=p_{ic}-t_{ic}\)，类间分母提供竞争；单正词时退化为标准 CE。核心代数直接复用 `MultiPositiveConcept.multiGrad_eq_mean_single`，token 聚合的置换不变复用 M4；没有新增收敛、语义或泛化定理。未出现词只是弱标签意义下的负例，不是人工审核负例。

**C377 实验边界与结果。** 同数据、同锚、同 p0h init、同 base 配方比较 pooled 多词 CE、原始 token-LSE 多词 CE、去均值 token-LSE 多词 CE；主指标是 held-out 逐词 macro average precision（跨图像），不是训练 MIL、句内 coverage 或 micro top-1。C378 的原覆盖 LSE 预注册不因此被改写，也不把 C377 的类间 CE 结果当作 C378 原机制结果。实现默认 `class_ce=False`，保持原路径。

2026-12-14 的 COCO 子集 100 步四臂结果（256 固定行、192 active、27 个 ≥5 正例词）：p0h/control/pooled/raw-token 的原始 LSE macro AP 分别为 .0686/.0744/.2975/.3064；raw−pooled = **+.0088，配对 95% CI [−.0079,+.0294]**，未过 +.02 且跨 0，故 token 聚合优于 pooled 的主假设失败。pooled/raw 相对 init 的提升为 +.229/+ .238（CI 排除 0），相对 control 也很大，说明**类间语义目标有效，但 token 集合聚合在该预算下没有额外可测收益**。三臂 dead=0、PR/d≈.072–.073（centered .094），不是 token 塌缩阴性。centered 臂在原始锚 LSE 上仅 .111（相对 pooled −.186，CI [−.234,−.144]），在 centered-LSE 上为 .189（相对 raw 的 centered 读出 +.060，CI [+.010,+.106]）：只支持局部去共模读出改善，不支持整体共享几何对齐或转默认。第二窗口因正式 ckpt 被并行清理而未完成，不能声称独立复现。详见 [C377 报告](../experiments/2026-12-14_c377-token-set-class-ce/README.md)。**停止**扫描 τ/权重/覆盖项/步数；不把该结果外推到 instance、区域对应、decoder 使用、生成或开放词表。

**C380 迁移复核（2026-12-14，只读探针 + 两臂 100 步复现）。** 为检验上述词类 CE 是否从商空间进入 decoder，在 COCO 同配方重跑 control/pooled 并保留到探针完成：词 LSE macro AP 为 .0735/.3000，复现 C377；但在每图仅一条 caption 的 32 个 unique-image 序列上，control/pooled 的 other−own CE 为 −.000221/+.000005 nat，pooled−control 配对差 +.000226（95% CI [−.00198,+.00272]），zero−own 从 .1199 降到 .0666（变化 −.0533，CI [−.0682,−.0357]）。40 个 holdout 的 cross-ridge \(R^2\) 仅 .0105→.0128（image）与 .0070→.0079（text）；12 个重叠 split 的补充复核中，image→text query MRR 12/12 为正但均值仅 +.00375，text→image target MRR 8/12 为正、均值 +.01335，top1 不稳定，故只记为弱排序线索而非 instance 对齐。**语义词 oracle**（直接把 caption 正词锚行送入 reader，含答案泄漏）相对数量/范数匹配随机词的 CE 差为 pooled −.0152（CI [−.0478,+.0125]）、control −.0064（CI [−.0165,+.0035]）；control 的正词与随机词都比 zero 低约 .09 nat，故主要是通用源尺度效应。

**结论边界。** 词类间目标能可靠提高固定锚商空间的跨样本排序，但没有证据表明它改善 decoder 的正确源身份、源使用或 instance 对应；当前 reader/decoder 对“词锚行集合”这一 oracle 形式也没有正词选择性。该结果不证明所有语义接口或 SFT/RL 都无效，只否定“把同一词锚旁路到 decoder 就会自动产生跨模态生成对齐”的推论。下一步必须直接检验可消费的源表示与跨模态任务奖励，不以词 AP 代替 decoder/生成验收。详见 [C380 报告](../experiments/2026-12-14_c380-semantic-to-decoder-transfer/README.md)。

**C382：T→I 确定性重建同样源盲（2026-12-14，p0h 只读）。** 固定目标图像与全 mask 图像 query，仅替换文本源，在 COCO 32 张唯一图像上，other−own 重建 MSE 平均 **+2.48e−6**（95% CI [−8.80e−6,+1.41e−5]），zero-attention−own **+6.38e−6**（[−8.84e−5,+1.03e−4]），三者 MSE≈.0755。故当前 p0h 的 T→I 重建也没有可测文本源依赖；不能把“跨模态重建/生成天然迫使 Z 对齐”当作前提。该结论只覆盖该 checkpoint、确定性 MSE 与全 mask query，不覆盖 Flow/score、其他训练点或未来 source-necessary 任务。详见 [C382 报告](../experiments/2026-12-14_c382-t2i-source-sensitivity/README.md)。

---

<a id="sec-2.2.119"></a>
#### 2.2.119 模态帧的规范自由度：现有损失为何不能把两模态拉进同一坐标（DEV，只读几何证据 + Lean `GaugeFreedom` 已过，候选训练未跑）

**证据起点（只读诊断，`experiments/2026-12-14_modality-gap-rotation/`）。** 用 C387 归档特征（eval 行 0–1023、fit 行 1024–5119，$d=256$），固定同一文本词帧 $W_{\rm txt}$（fit 行文本特征岭回归到 caption 多热词标签，$\lambda=10$），只改图像侧变换再读 eval 行图像：

| 图像侧变换 | pooled43 | control43 | init(p0h) |
|---|---|---|---|
| identity | .0574 | .0372 | .0442 |
| 平移（只对齐均值） | .0574 | .0372 | — |
| **正交 Procrustes $R$** | **.1884** | **.1150** | **.1783** |
| 旋转 + 标量 | .1884 | .1150 | — |
| 全线性岭映射 | .2040 | .1280 | — |
| 文本帧读文本（容量参照） | .3043 | .2870 | .2922 |

$R$ 只用 fit 行**配对**（同一样本的两模态特征）估，无标签；打散配对后重估的 null 为 .0371（≈ identity）。fit 行前半拟合、后半读数：identity .0454 → Procrustes .1412 → 全线性 .1508。间隙形态：两模态均值距离 15.43、云半径 3.58/3.84（约 4σ），逐词条件均值位移相对全局位移的残差比 .1046。结论：$z^{\rm img}\approx R\,z^{\rm txt}+$ 小内容残差，$R$ 正交；**缺的是坐标（规范），不是信息**。

**生成式跨模态目标已在这个配方里（2026-12-15 核对）。** C387 pooled 配方本身带 `--cross-text-all-mask-query 1`（目标侧文本 query 全掩、源为图像上下文）与 `--cross-weight 0.5 --cross-txt-weight 0.5`，即「由图像 Z 生成整句文本 + 由文本 Z 重建图像」在 300 步里一直开着；预检 3 步日志里 `cross_txt≈3–5`、`cross_pred_t_to_txt_pooled_cos≈.944`。同一 ckpt 的 identity 读数仍是 .0574（Procrustes .1884）。这与命题 A 一致：**生成/重建目标可以被 reader/decoder 按模态分流吸收，不构成定帧力**。所以「用跨模态生成强迫对齐」在当前架构里已被检验过一次；要靠它必须让生成端**无法按模态分流**（同一个线性端 + 逐点读数），否则不会改变帧。边界：这是单 ckpt、pooled 读数的观察，不是「任何生成式目标都无效」的定理；文本全掩只覆盖目标侧，源侧仍是随机掩码图像上下文。

**文献对照。** Liang et al. 2022（*Mind the Gap*）把 CLIP 的 modality gap 归因于两塔独立初始化形成互不重叠的锥（cone effect）＋对比目标把间隙保留甚至放大；后续工作（arXiv:2502.04263、arXiv:2405.18570）沿用并细化该归因。本节的只读测量与之相容（init 即存在间隙、均值相距约 4σ）。**关键差别**：本仓库的读数是词帧 AP，它对全局平移严格不变（identity 与 translation 同为 .0574），因此对读数真正有害的分量是**旋转**而非锥间平移；而正交 Procrustes 对齐（Artetxe 等跨语言词嵌入；SITTA 的图像–文本对齐；arXiv:2510.13406 的「近似内积保持 ⇒ 正交变换足以对齐」）恰好只移除旋转。这也解释了为什么「平移对齐 + 余弦读出」（§2.2.101 的桥）只能救读出，不能把两塔拉进同一坐标。

**定义。** 记两模态 pooled 映射 $z^{\rm img}_i=f_i(x_i)$、$z^{\rm txt}_i=f_t(t_i)$。称 $R\in O(d)$ 为**帧变换**：若把图像塔输出整体换成 $R z^{\rm img}$（等价于把图像侧所有下游可训练权重的输入基换掉），在理想化下不改变任何「只依赖几何量」的损失值，则 $R$ 是损失景观的平坦方向。

**命题 A（逐模态线性端精确吸收帧变换；Lean `GaugeFreedom.separate_heads_absorb`）。** 设两模态各有线性端 $W_i,W_t$，配对一致性为 $\|W_iz^{\rm img}_i-W_tz^{\rm txt}_i\|^2$。对任意有左逆 $S$（$SR=I$）的 $R$，取 $W_i'=W_tS$ 后，把 $z^{\rm img}$ 换成 $Rz^{\rm img}$ 的损失与原损失**逐位相同**：$W_i'(Rz)=W_tS Rz=W_tz$。故**逐模态的 adapter / 投影头可以精确把 $R$ 藏起来**，训练信号不含定帧分量。这给出一条可检验的历史解释：C208（`sample_contrast_shared=0` 的独立投影头 InfoNCE，100 步）与 §2.2.20（逐模态线性 adapter 到教师空间）都属此类，理论上都不可能把 $R$ 拉回 $I$。

**命题 B（共用端定帧；Lean `GaugeFreedom.shared_head_fixes_gauge`）。** 若两模态共用**同一个单射**线性端 $W$，且对所有 $z$ 有 $W(Rz)=Wz$，则 $R=I$。即：共用端无法再吸收 $R$；只要 $W$ 单射（$\ker W=0$，$d\le D$ 时可达），「共用端读数不变」只有 $R=I$ 一个解。**注意这是必要条件刻画**：真实 InfoNCE 是软目标（只要求正样本相对更近），并不要求逐点相等，因此共用端至多把 $R$ 中「落在 $\mathrm{row}(W)$ 上」的分量压掉——当 $\mathrm{proj\_dim}=128<d=256$ 时仍有 $\dim\ker W\ge128$ 的自由度。

**命题 A′（可训练的共用端零定帧力；Lean `GaugeFreedom.trainable_shared_absorbs`）。** 命题 B 的前提是 $W$ **固定**。若 $W$ 可训练，取 $W'=WR^{-1}$ 就有 $W'(Rz)=Wz$：损失与梯度沿 $R$ 方向严格平坦，训练信号里的定帧分量**精确为零**，与逐模态 adapter（命题 A）同类。所以「共用」本身不产生定帧力，定帧力来自参考**不可训练**。GAUGE1 真机复核（共用 vs 逐模态线性头、`proj_dim=256`、100 步）的 identity Δ $+.0037\ [-.0012,+.0087]$ 正是这一恒等式的实测对照，不应再解释成「优化没跑起来」或需要扫 lr/w；要检验共用端定帧，必须**冻结** $W$，且取非正交——正交 $W_0$ 使 $\cos(W_0a,W_0b)=\cos(a,b)$，对帧同样零信号（(10r) L3）。这一条同时把 M1 从「待验证候选」改为「代数上等价于无操作」：可训练共用端不构成定帧机制，真机臂只作对照。

**命题 C（冻结锚只定住行空间；Lean `GaugeFreedom.anchor_blind_direction`）。** 对冻结词锚 $W_a\in\mathbb R^{C\times d}$，$W_av=0\Rightarrow W_a(z+v)=W_az$：锚对 $\ker W_a$ 完全不可见。当前 $C=166<d=256$，锚至多定住 166 个方向（实际还有降秩与共线），其余 $d-\mathrm{rank}$ 维的帧分量没有任何训练信号。这正是 C387 读出分层（锚 AP 翻 2.4×、探针/kNN/共享 AP/投影能量全不动）的代数解释。

**命题 D（旋转不变目标不含定帧梯度；非 Lean，代数恒等）。** 若某目标只通过 Gram、协方差谱、白化交叉谱或 PR 依赖特征，则它在 $z^{\rm img}\mapsto Rz^{\rm img}$（$R\in O(d)$）下**严格不变**：Gram $ZZ^\top$ 不变，$\Sigma_{xx}\mapsto R\Sigma_{xx}R^\top$、$\Sigma_{xy}\mapsto R\Sigma_{xy}$ 且 $(R\Sigma_{xx}R^\top)^{-1/2}=R\Sigma_{xx}^{-1/2}R^\top$，故 $T=\Sigma_{xx}^{-1/2}\Sigma_{xy}\Sigma_{yy}^{-1/2}\mapsto RT$、$\operatorname{tr}(T^\top T)$ 不变。因此 `token_spectral` / `escape` / `gram_anchor` / `teacher_cross_gram` / `class_gram` / `cross_spectrum` 无论权重多大都**不可能**定帧；把它们的权重调大只会改变容量，不会改变 $R$。

**推论（可用的定帧资源只有三类）。** (i) 冻结锚：rank $\approx166$ 的部分定帧；(ii) **共用**的线性端：rank = `proj_dim`；(iii) 配对样本本身（identity 配对 $\|z^{\rm img}_i-z^{\rm txt}_i\|^2$）：rank $=d$，但两模态信息量不同，属于强约束，必须配反塌缩门禁。逐模态端（adapter、独立投影头）与旋转不变项都不在此列。

**候选机制（预注册前不定稿，按代价排序）。**
- **M1 共用线性端对比**：`--sample-contrast-shared 1 --sample-contrast-head-kind linear --sample-contrast-proj-dim 256`（无 bias），队列与温度沿用现有默认。它把 §2.2.18 的目标从「逐模态投影后可比」改成「同一线性读数下可比」。**按命题 A′，可训练的共用端定帧力精确为零**（$W'=WR^{-1}$ 逐位吸收），GAUGE1 真机 Δ $+.0037\ [-.0012,+.0087]$ 与之一致；要检验共用端定帧，必须冻结 $W_0$ 并给足谱展布，见 §2.2.119.7。
- **M2 配对 identity 对齐**：$1-\cos(z^{\rm img}_i,\mathrm{sg}(z^{\rm txt}_i))$（或对称），秩 $d$，最直接但最易塌缩，必须先给反塌缩门禁与 stop-grad 方向的推导。
- **M3 共用教师适配器**：把 §2.2.20 的两个 adapter 合成一个共用线性端，教 Targets 取冻结 SigLIP 的配对教师嵌入——语义帧（人类可读）由教师定义，但需改了 §2.2.20 的失败结论并重跑门禁。

**可检验预测（这是本节最值钱的部分）。** 若「间隙=规范」成立，定帧机制应把 **identity 读数抬向同一 ckpt 的 Procrustes 读数**（pooled43：.057 → ≥.14），而 Procrustes 读数本身**基本不动**（旋转被消掉后，旋转读数没有额外可捞的增益）；同时图像/文本探针、kNN、PR/d 不应退化。若某机制只抬 identity 而 Procrustes 读数同步下降，说明它是在换帧而不是定帧，必须判为不同机制。

**边界（诚实）。** (1) 证据是只读特征 + 线性读数，不证明训练可达、也不证明「强制 $R=I$ 后 identity 读数一定到 Procrustes 值」；(2) $R$ 的跨 ckpt 稳定性只在 init↔pooled43 一对上测过（`trace_cos` .6103，$R$(init) 用到 pooled43 得 .1133），control43/pooled42/pooled43 共用同一 fit 文件，不能当作「训练不改变 $R$」的证据；(3) 命题 B 是代数必要条件，InfoNCE 的软目标只保证主要分量被压；(4) 命题 A 的「逐位相同」要求左逆存在与线性端可自由取，实际优化受初始化与其它损失牵制；(5) eval 行 0–1023 与训练流 row0–1023 首 caption 相同（C389 已审计），跨帧设计只避免拟合泄漏，不是独立测试集；(6) 本节不涉及 instance 对齐、语义正确性或解码器可用性。

**119.1 机制筛选（合成探针，只读证据）。** 在 `data_prepare.synthetic` 的 颜色×形状×位置 合成图文对上做受控复现（两塔 CNN/字符均值，$d=32$，72 类因子 CE + 方差逃逸 + 待测跨模态项；报告 `experiments/2026-12-14_gauge-synthetic-probe/`）。同口径 identity / Procrustes AP：

| 跨模态项 | identity AP | Procrustes AP | 间隙 |
|---|---|---|---|
| 无 | .044 | .170 | .126 |
| InfoNCE 共用线性端（w=.5–2，300–3000 步） | .030–.054 | .165–.277 | 不闭合 |
| InfoNCE 逐模态线性端（w=1–2） | .026–.073 | .103–.229 | 不闭合 |
| 配对余弦（未中心化，w=1） | .041 | .305 | .264（共模 cos 已达 .85） |
| 配对余弦（未中心化，w=10，1200 步） | .052 | .380 | .328（**cos .991 而 identity 仍 chance**） |
| 居中配对余弦（w=1 / w=3 / w=10） | .066 / .116 / **.279–.378** | .271 / .255 / .371–.388 | .205 / .139 / **.01–.09** |
| 共用满秩分类头（语义端共用，600/3000 步） | .093 / .088 | .244 / .218 | .15 / .13 |

**真机复核（GAUGE1，0.3B，100 步，seed42）**：C387 pooled 配方 + `sample_contrast_weight .1`，共用 vs 逐模态线性头（proj_dim 256）两臂的 identity 分别为 .0659 / .0622（Δ +.0037 [−.0012,+.0087]），Procrustes .1916 / .1904，冻结锚 .0553 / .0540（Δ +.0010）——**与合成探针同向阴性**，规范间隙不变。

三条结论：(1) **InfoNCE 不行**——即使共用满秩线性端，3000 步也不闭合，与 C208 的 100 步阴性和 CLIP modality-gap 文献「对比目标保留间隙」一致；(2) **未中心化的配对余弦被共模吃掉**（余弦高但 identity AP 仍在 chance，Lean `CenteredAlignment.common_mode_inflates_cosine`）；(3) **居中 + 足够大的权重**才闭合间隙，代价是 text_self 从 1.0 掉到 .90。

**119.2 对候选机制的修正（重要边界）。** 合成数据里文本**完全决定**图像因子，因此「配对 identity 对齐」在那里是良定义目标；真实 Flickr caption 是有损的（本项目的立论前提），强行让 $z^{\rm img}\approx z^{\rm txt}$ 会要求图像侧丢掉 caption 不含的实例细节。因此：

1. **M1（共用线性对比头）应降级**：合成与 C208 都指向阴性，真机臂只作对照而不是主候选。
2. **M2（配对 identity）只在「共享部分」上有意义**：必须先有一个共享子空间/教师帧把「该对齐什么」定义出来，不能对全向量做硬 identity；否则 P2/Q3 的容量门禁大概率失败。
3. **M3（共用教师适配器）曾是主线；CPD 100 步未改善 identity，但可达性结论必须按公平口径表述**：C393 双侧锚失败后，CPD shared/sep 在 w=.1/.5 与 lr×20 下均未改善 identity，在线教师余弦仍约 0。早期闭式 LS 曾报告 centered_affine shared .1852 vs separate .8460，但该比较给 separate 加了拟合 bias、未给 shared 加，**该差异已作废，不得作为“shared 表达不可达”的证据**。在 p0h 4096 对同序学生/教师特征、3072 fit / 1024 heldout 上，双方统一为中心化坐标且均无 bias 后，heldout cos 为 shared .1384/.2319 vs separate .1424/.2475（i2t/t2i； centered），归一化后 .1450/.2321 vs .1546/.2496；较明显的差异在 fit 行配对 MRR：shared .1964/.2788 vs separate .4360/.4409。raw_nobias 的 .85–.93 主要是共模（训练教师均值基线 heldout cos 已为 .928/.752）。因此当前证据只能说明：**优化/样本剂量与 shared 拟合折中尚未分离，且 raw 余弦不是帧证据**；不能声称 shared 线性端已被证伪。不再对当前无 bias、100 步配方扫 lr/w 或简单延长；若重开，先过“训练行教师 cos/配对检索显著高于均值基线”的可拟合性门，再检验帧力，并为显式模态中心/必要仿射参考、全秩共享空间或 token 目标重新推导与预注册。该结论不排除 token 级教师、非线性共享端或配对 identity 的部分共享子空间。**§2.2.119.3 随后用配对 top-1 口径补上了该 Z 上的闭式上限（共享端 3.3% vs 教师 79%），并证明 valid-mask 目标会让早期读数失效；该上限仍是冻结 Z 上的，不是联合训练上界。**
4. 定帧的**强度是可观测权衡**：合成里 w=3 只闭合一半、w=10 才接近闭合且 text_self 下降；真机必须预注册「identity 抬升 vs 探针/PR 代价」的联合门禁，不许只报前者。

**119.3 教师读出的可达上限与 M3 关闭（只读诊断；`experiments/2026-12-14_m3-teacher-readout-ceiling/`）。** GAUGE2 的 CPD 适配器 100 步内损失停在 1.0（$\cos\approx0$），lr×20 相同；归档 §2.2.29(b) 的共享适配器拟合到 cos .82 却在 A 空间检索 0–1.9%。这三个观测此前无法区分「优化没跑起来」「目标坏了」「共享端信息不可达」。用 `p0h_s400` 的**冻结** pooled Z 与同一冻结教师（2048 拟合 / 512 评估，中心化口径）分解：

| 量 | valid-mask 文本教师 | no-mask 文本教师 |
|---|---:|---:|
| 教师自身图文配对余弦 / 配对 top-1（512 候选，chance .00195） | .026 / **.088** | .168 / **.791** |
| `Z_img→t_img` 中心化 $R^2$（自模态） | .499 | .499 |
| `Z_txt→t_txt` 中心化 $R^2$ | **.486**（目标本身无配对） | .134 |
| `Z_img→t_txt`（CPD 的原方向） | **−.049** | .128 |
| 共享端 own 目标：cos_img / cos_txt / **配对 top-1** | .636 / .642 / **.0098** | .622 / .371 / **.033** |
| 共享 MLP / 逐模态 MLP 的配对 top-1（MLP 口径） | — | **.0195 / .031** |
| 学生 pooled Z 直接配对 top-1 | **.0039** | .0039 |
| RBF 核岭回归（自模态 / 跨模态中心化余弦） | — | .729 / .399（线性 .710 / .391） |

四条结论：

(a) **目标坏了。** valid-mask 文本 pooler 的配对 top-1 只有 8.8%，其 `Z_img→t_txt` 的 $R^2$ 为负，而 CPD/GAUGE2 用的正是它（臂里没有 `native_pool_text_last_nomask`）。换成 no-mask 后跨模态 $R^2$ 从 −.05 升到 .13，机制才第一次真正可测。这与 C55/C56 的弱/强教师一致，但这里给的是配对检索口径。

(b) **拟合质量不是对齐价值。** valid-mask 的 `Z_txt→t_txt` 能拟到 $R^2=.486$、余弦 .71，却因目标无配对而零帧信息——只看「适配器 loss 降了 / cos 升了」的验收会把它当进展（与 Lean C1 同型）。

(c) **读出端的逐样本精度不够**：闭式最优共享端配对 top-1 只有 3.3%（no-mask）/ 1.0%（valid-mask），共享 MLP 2.0%，而**逐模态** MLP 对照也只有 3.1%，教师自身 79%。即共享性只再损失约 1 个百分点——**主要瓶颈不是共享约束，而是 pooled Z 的逐样本读出精度**。按 `inner_perturbation`（`TeacherTokenAnchor.lean`：$\|p-u\|,\|q-v\|\le\varepsilon\Rightarrow|\langle p,q\rangle-\langle u,v\rangle|\le2\varepsilon$），要保住教师 $\delta=.168$ 的配对间隔需 $\varepsilon<\delta/2=.084$；读出端实测残差 $\varepsilon=\sqrt{2-2\cos}$ 为 **.90（图像）/ 1.20（文本）**，差一个数量级。非线性不救：RBF 与线性几乎相同。

(d) **M3 不能 bootstrap。** 共享端要求两模态内容已经兼容，而「兼容」就是对帧本身；它是**一致性约束**，不是**施力约束**。

**M3 在 pooled 级关闭。** 三类定帧资源现均有实测：冻结锚 rank≈166 零作用（C393）、共用对比端阴性（GAUGE1）、共用教师端不可达（本节）、配对 identity 仅合成阳性（§2.2.119.1）。下一个候选必须直接作用在 Z 的相对帧上、又不要求逐点相等——把「文本是有损压缩 ⇒ 文本对应 Z 的一个区域」形式化为**锥约束** $\cos(\hat z_i,\hat z_t)\ge\tau$ 的 hinge，并配反坍缩门禁（§2.2.119.4，未写、未实现、未训练）。

**边界。** 单 ckpt 家族、单一切分、只覆盖 pooled 级读出；冻结 Z 上的可达性**不是**联合训练的上界（编码器可以把 Z 改成更可读的形态），本节排除的是「在同一 Z 上换读出头即可对齐」；不涉及 token 级、decoder、生成或语义正确性。

**Lean。** `lean-math/LeanMath/Encoder/GaugeFreedom.lean`（G1 `separate_heads_absorb`、G2 `shared_head_fixes_gauge`、G3 `anchor_blind_direction` / `anchor_kernel_equivalence`）与 `lean-math/LeanMath/Encoder/CenteredAlignment.lean`（C1 `common_mode_inflates_cosine`、C2 `centered_pair_zero_iff`），`lake build` 18251 jobs 通过；传输界复用 `TeacherTokenAnchor.lean` 的 `inner_perturbation`。

**119.4 语义锥约束：帧精度需求与可实现的定帧力（DEV；推导完成、Lean `ConeAlignment` 已过；未实现、未训练、不改默认）。**

**（1）精度需求（只读实测，`experiments/2026-12-14_m3-teacher-readout-ceiling/`）。** 在 pooled43（fit 4096 / eval 1024、λ=10）上把图像侧变换换成**帧路径** $R_t=\mathrm{polar}\big((1-t)I+tR\big)$（$R$ 为 fit 行配对 Procrustes），词读数 AP 随 $t$：

| $t$ | 0 | .1 | .2 | .3 | .4 | .5 | .6 | .7 | .8 | .9 | 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 文本帧读图像 AP | .0574 | .0637 | .0704 | .0819 | .1012 | **.1377** | **.1736** | .1819 | .1874 | .1892 | .1884 |

随机正交帧走同一条路径作为对照，AP 全程 **.042–.059**（终点 .042）⇒ 上升只对**正确的帧方向**成立，不是任何正交混合的平滑效应。读数对帧误差**高度非线性**：修正 30% 只拿到 .082（+19% 增益），修正 50% 拿 .138（62%），60% 拿 .174（89%）。**因此「定帧」的验收标准是残余旋转 ≤ 约 40°，而不是 loss 下降。**

**（1b）反事实：锥的施力方向是否有用（同一脚本 `--mix-fractions`）。** 不做旋转，改把 eval 行图像中心化向量按比例 $s$ 混向**它自己的配对文本方向**，再用同一文本词帧读数（pooled43，85 词）：

| $s$ | 0 | .1 | .2 | .3 | .5 | .7 | .9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 读 AP（混向配对文本） | .0574 | .0684 | .0828 | **.1066** | **.1838** | .2716 | .3089 |
| 读 AP（打散配对对照） | — | .0577 | .0578 | .0581 | .0532 | .0488 | .0432 |
| `image_self`（容量） | .2809 | .2785 | .2703 | .2491 | .1679 | .0825 | .0467 |

读 AP 单调上升，$s=.5$ 已等于 Procrustes 上限（.184 vs .188）；打散配对全程平坦 ⇒ 上升来自**配对**而非平滑。代价可量化：$s=.5$ 时图像容量保留约 60%。**同一混合下冻结锚读数不动**（s=0/.3/.5/.7 为 .0889/.0954/.0874/.0756，`mix50−mix00`=−.0009 [−.0103,+0.0077]）⇒ 「跨帧可迁移性」与「锚语义读出」是两个轴，锥的剂量交换是**跨帧 ↑ / 图像自容量 ↓ / 锚语义持平**。这条反事实说明 §2.2.119.4(3) 的锥方向**有用**，并把 $\tau$ 标定到「$\tau\approx.5$ 对应读数到 Procrustes 上限、图像容量保留 ~60%」。边界：这是**替换整向量**的代理，锥只罚角度亏空、允许保留与 $\hat z_t$ 正交的细节，故同 $s$ 下容量代价应更小；代理不等于训练可达。

**（2）现状与「纯旋转」一致。** pooled43 的**中心化**配对余弦仅 **.027**（中位 .022、p90 .154）。随机正交帧下该量期望恰为 0，故现状不是「内容不同」而是「帧没定」——与 §2.2.119 的 Procrustes 读数（.188）一致。

**（3）机制（锥/hinge，不是等式）。** 对中心化 pooled $\hat z_i=z_i-\mu_i$、$\hat z_t=z_t-\mu_t$（$\mu_i,\mu_t$ 是**与受约束向量同空间**的运行均值：2026-12-15 起为 `cone_z_mean_image/text`，由 `commit_semantic_cone_means()` 每 optimizer step 按 `semantic_cone_mean_alpha` 提交的 EMA；$B=1$ 可用。**不得复用 `np_z_mean_*`**——那是 `sample_pooled` 空间的均值；错中心会让共模留在中心化向量里（Lean C7）并与 C1 一起把余弦抬到与样本无关的高位，实测训练内 .69 而 eval 中心化 .008；**不得改用 `sample_pooled` 读出**：`init-from` 的 ckpt 没有 `sample_pool` 模块，新建 attention pool 未训练，其图文余弦主要是共模——首轮 3 步预检实测 `semantic_cone` .051→0（锥被判「已满足」）。在线 EMA 只是总体均值的有噪/陈旧估计，不是精确总体中心，resume 只恢复已提交值，故下述零均值几何不逐位适用于每个 microbatch；**口径是 masked-mean pooled Z**，与 §2.2.119 的间隙证据、eval 导出特征、§119.4(1b) 反事实混合同一空间）：
$$
\mathcal L_{\rm cone}=\mathrm{relu}\!\big(\tau-\cos(\hat z_i,\mathrm{sg}\,\hat z_t)\big)+\lambda_t\,\mathrm{relu}\!\big(\tau-\cos(\hat z_t,\mathrm{sg}\,\hat z_i)\big),\qquad \tau\in(0,1).
\tag{119.4}
$$
$\tau\to1$ 退化为 §2.2.119 的 identity 配对（M2）；$\tau<1$ 只要求「图像落在文本方向的锥内」，锥外才施力——这是「文本是有损压缩 ⇒ 文本对应 Z 的一个区域」的形式化：图像的私有细节只要不把余弦压到 $\tau$ 以下就不受罚。默认 $\lambda_t=0$（只把图像拉进**文本帧**，文本侧按构造不变）与 $\lambda_t=1$（对称）两档。

**（4）可证命题（Lean `lean-math/LeanMath/Encoder/ConeAlignment.lean`）。**
- **L1 `hinge_nonneg_iff`**：$\mathrm{relu}(\tau-\langle a,b\rangle)=0\iff \tau\le\langle a,b\rangle$（单位向量口径）。
- **L2 `cone_bounds_displacement`**：$\|a\|=1$、$\langle Ra,a\rangle\ge\tau$ ⇒ $\|Ra-a\|^2\le 2(1-\tau)$。故 $\tau=.5$ 允许位移 $\le1$（等价角 $\le60^\circ$），$\tau=.8$ 允许 $\le.4$（$\le36^\circ$）——这正是 (1) 里「残余旋转 ≤40°」的可证版本。
- **L3 `cone_tight_fixes_frame`**：Lean 定理实际是**逐向量**：若 $\|a\|=1$ 且 $\langle Ra,a\rangle=1$，则 $Ra=a$；只有把前提加强为“对所有单位 $a$ 成立”，才由线性性得到 $R=I$。因此不能把 L3 单独写成“某些训练样本上的 $\tau=1$ 就固定了整个帧”。
- **C6 `center_cancels_common_mode` / C7 `wrong_center_keeps_common_mode`**：$(x+c)-(m+c)=x-m$ 而 $(x+c)-m=(x-m)+c$。即只有向量与中心**同步、同量**平移时共模才被逐位消掉；错空间中心或滞后 EMA 都会把偏移留在中心化向量里，与 C1 合起来给出「余弦被共有偏移抬高、hinge 被廉价满足」的代数解释。这两条把实现级陷阱写成可检查的前提：**均值缓冲不仅必须与锥的读出同空间，还必须与当前表示的时间/分布口径相容**；C6 不是 EMA 有效性或 eval 泛化定理。
- **推论（非 Lean）**：L2 的位移界也只对**实际满足锥条件的单个向量 $a$** 成立；在一组配对数据上满足 $\cos(\hat z_i^I,\hat z_i^T)\ge\tau$，只约束这些观测方向及其张成空间，**不保证未观测方向、$\ker$ 分量或完整相对正交帧 $R$ 被确定**。$\tau<1$ 时允许的角半径至多 $\arccos\tau$，更不是完全定帧；由 (1) 的经验曲线，$\tau\gtrsim.7\text{–}.8$ 才可能把当前词读数推到 Procrustes 附近，$\tau=.5$ 只期望到 .12–.14。该曲线是特定 ckpt/探针上的经验映射，不是“达到 $\tau$ 就必然达到某 AP”的定理。

**（5）反坍缩。** 零向量在 eps 归一化下给出 $\cos=0$ ⇒ hinge $=\tau>0$，故「两模态一起塌成常数」**不会被奖励**；但零向量处的余弦梯度为 0，这一项**不能**让塌缩自救——反坍缩仍由既有 escape/var 项负责，并要靠 S0 诊断（配对余弦）发现「所有行都被罚但不动」的状态。

**（6）预注册判据（已被 (7) 的中心有效性补充限定）。** 原 **S0 机制生效**：训练日志里的中心化配对余弦从 .027 升到 $\ge\tau-.1$；若停在 .03 则机制未生效（与 CPD 的 loss≡1.0 同型）。第二轮证明**单看训练日志 S0 不充分**：必须再用独立固定窗口均值重算 P0，并报告 ckpt EMA 中心敏感性。**P1**：cross-frame「文本帧读图像」$\ge.10$（相对同配方 pooled100 .0638 的 $\Delta\ge+.03$，按词 bootstrap 排除 0；早期 pooled43 .0574 只作跨 seed 参照），且 Procrustes 读数基本不动。**P2**：image/text self probe 按实验 JSON 的 .15/.17 门限（早期 .18/.22 草稿作废）。**P3**：EXIT、NaN/OOM、梯度、步时、token PR/d 与 escape/spectral 按 prereg 与同配方事件比较；`token_pr_over_d_*_valid=1` 是有效位，不是 PR 值。

**（7）代价与边界。** 逐样本余弦 + 两个**与被约束向量同读出的**运行均值，$O(Bd)$，无新可训练参数（$\tau$ 固定），$B=1$ 有定义，GPU 走既有逐元素路径。**2026-12-15 实现更正：必须使用专用 `cone_z_mean_image/text`（masked-token mean 的 step-EMA），不得复用 `np_z_mean_*`。** 后者更新自 `sample_pooled`；默认 `sample_pool_kind=crossattn` 时两者不是同一向量，错误中心化曾使旧 cone run 的训练余弦升至 .694，而固定 eval/fit 特征的同口径去中心配对余弦仅 .0077/.0130。修复前 run 的 S0/P1 一律不得作为机制证据。专用 pending 在每个 optimizer step 末按该 step 全部 microbatch 的 sum/count 提交，DDP 归约、首步赋值、之后按 `semantic_cone_mean_alpha` EMA，并随 ckpt 保存；resume 不恢复未提交的步内 pending。**提交时序是 optimizer.step 之后，而 loss 在下一步之前读取，所以第 \(t\) 步损失使用的是截至第 \(t-1\) 步的中心；\(\alpha=1\) 也只是替换为第 \(t-1\) 个 optimizer step 的均值，不是当前 microbatch 或当前 step 的同步中心。** 该一步滞后与 4 样本噪声仍需在 S0/P0 中报告，不能写成“batch-mean 已同步”。该实现只保证中心统计与约束向量同源，不证明 EMA 等于 eval 均值，也不消除训练/eval 分布差。**2026-12-15 第二轮 100 步实测进一步收紧“同源”的含义**：`cone_fixedmean_s100` 的训练末步中心 cos=.813、hinge=0；用 ckpt EMA 中心对同一 eval1024 去中心得 .8167，但用 eval 自身均值或独立 fit4096 均值得 .0190/.0189。两个数据窗口的均值彼此只差 .09/.14，而 EMA 中心距它们约 9.3–9.6；即主要误差不是 eval/fit 窗口分布差，而是 online 表示在 100 步内移动后，慢 EMA 中心严重滞后。令 $m_t=\mu+b_t$、$b_t$ 为中心滞后偏差，则 $\hat z_t=x-\mu-b_t$；C6 只在向量与中心同时加上**同一个常数**时消去共模，**不覆盖非零 $b_t$**。C7 的 $(x-m)=(x-\mu)+(\mu-m)$ 仍适用：即使 $m$ 来自同一读出空间，滞后项也能主导余弦。实测 $\|\delta_i\|/\overline{\|r_i\|}\approx5.27$、$\|\delta_t\|/\overline{\|r_t\|}\approx2.30$，$\cos(\delta_i,\delta_t)=.906$，故 .817 主要是偏移共模，不是样本残差配对。**因此“专用缓冲”只是必要条件，不是充分有效性条件；任何 EMA/历史中心目标必须同时报告当前窗口中心敏感性与 $\mu-m$ 滞后，不得把 EMA 中心下的 cos/hinge 当残差对齐证据。** 后续若继续此机制，需先提出并验证同步窗口/免中心构造及其小 batch 统计边界，不能只调 $\alpha$、$\tau$ 或权重；$\alpha$ 改变滞后与方差的权衡，并不自动保证 eval 中心正确。其余边界不变：只约束 pooled 级共享内容，不涉及 token/decoder/生成；$\tau$ 的可行区间受 caption 有损度限制，必须实测而非推导；本节的精度曲线是**读数**对帧精度的敏感度，不证明训练能达到该精度，也不证明语义正确性或实例身份。

**（7c）α=1 的同机对照：有限词方向增益，但不是完整对齐（C432，2026-12-15）。** 在同一 westc init（SHA `1a090fc2…`）、seed42、B=1/g=4、100 步下，`cone_a1_t15`（τ=.15、w=2）相对 `cone_w0` 对照的 split-half identity Δ=**.0226，95% CI [+.0057,+.0500]**，零拟合 `cone_text` Δ=**.0204 [+.0010,+.0488]**，冻结锚 centered AP Δ=**.0085 [+.0033,+.0137]**；fit4096→eval1024 identity Δ=**.0149 [+.0027,+.0307]**。control−init 仅 +.0016（CI 跨 0），所以这部分不能归为普通百步漂移。P0 同样分离：eval 自中心配对 cos init/control/treatment=.0032/.0069/.0400。**但边界必须同时保留**：treatment identity 绝对仅 .0793（split-half）/.0547（fit），远低于 Procrustes .190/.176；`cone_image` split-half .174→.141、fit .162→.120，说明图像自身词方向可读性受损；split-half linear ridge −.0096 [−.0193,−.0007]，fit4096 为 −.0047 [−.0119,+.0024]（不显著）；末25步梯度为 control 的 1.62×，步时基本相同。故正确结论是“**持续施力的配对 pooled hinge 可产生小而可重复的跨模态词方向改善**”，不是“共享帧/实例身份/decoder 源必要/生成语义已对齐”。C432 预注册的延长绝对门 .08 未达（.07932），不授权新增 τ/w 扫描或直接延长；300 步臂若存在，只作为独立步数探索。证据见 `experiments/2026-12-15_c432-cone-a1-same-host-control/`。**300 步 decoder source 复核进一步限定外推**：固定 eval skip0/32 各 8 行，other−own 合并 −.00101 nat、95% CI [−.00582,+.00330]、9/16 other 更差；zero−own 仍 +.089–.101 nat。即词方向与 pooled identity 的小幅改善没有转化为正确图像源相对 donor 的 decoder 偏好；一般源依赖不等于实例特异条件化，16 行/donor 非语义负例的边界仍在。

**（8）帧差从哪一层进来（只读，p0h eval512 dump）。** 同一批配对样本在四个深度上的**配对余弦**（raw / 中心化 / Procrustes 对齐后）：

| 深度 | 维 | raw | 中心化 | Procrustes 对齐后 |
|---|---:|---:|---:|---:|
| embed | 1024 | +.033 | +.000 | **+.550** |
| frontend | 1024 | +.009 | +.001 | **+.476** |
| head | 256 | +.025 | +.002 | **+.401** |
| final | 256 | +.373 | +.009 | **+.339** |

两条结论：**(i)** 帧差在**最浅一层（patch embed 的 token 均值）就已存在**，而且每一层都保留「同一内容、差一个旋转」的结构（Procrustes 后 .55→.34，说明可训练 core 反而丢了一点跨模态对应）；因此「把最后一层 head 两模态绑成同一个线性端」**不能**定帧——旋转在输入侧，绑 head 只是去掉了下游的另一个吸收通道，不改变输入帧差。**(ii)** 冻结前端的 *pooler* 空间是语义对齐的（教师图文配对 top-1 .791），但**token 掩码均值**几乎正交（中心化 +.000）——本仓库所有读数与 JEPA pooled Z 用的正是后者，所以「间隙」是 token 均值空间的属性，不是教师塔没对齐。

**（9）候选（未实现、未训练）：冻结 Procrustes 校准。** 由 (8)，帧差是一个跨模态正交变换，可一次性用配对行估计 $R$（§2.2.119 已测：identity .057 → Procrustes .188），把它作为**冻结 buffer** 施加到图像侧输出（等价于选一次坐标基）。它的作用是让**共用消费端**（共享 decoder、shared_concept、跨模态生成）在同一坐标里工作；数学上它是等距重标基，不增加信息、不破坏 $Z$ 连续性。**必须写明的边界**：它会让 identity 读数**按构造成立**（读数变成 Procrustes 读数的重述），因此不得把 identity 抬升当作机制收益；唯一有价值的验收是**功能性**的——锚/词语义读出、跨模态生成与 decoder 可用性是否在共享坐标下变好。该候选与本节的锥机制互斥地竞争同一目标（帧），故先看锥臂结果再决定是否实现。

**（10）锥的中心口径必须是同一空间（第一臂实测的陷阱，已修）。** 第一臂（`cone_mm_s100_seed42`，w=2、τ=.5、100 步）训练内 `semantic_cone_cos_image` 从 .032 升到 **.694**、hinge 归零，但 eval 特征的**中心化**配对余弦只有 **.0077**（同配方对照 .0146），identity Δ +.0015（CI 含 0），冻结锚 AP 反而 **−.0093 [−.0146,−.0041]**。根因：锥用 `np_z_mean_*` 去中心化，而那是 **`sample_pooled` 空间**的 EMA 均值，与 masked-mean 不同源；错中心使 $z^{\rm mm}-\mu^{\rm sp}$ 被两模态共有的常量偏移主导，余弦**与样本无关地饱和**——§119.1 的 C1（共模抬高余弦）在"错中心"下的再现。修复：专用 `cone_z_mean_{image,text}` 缓冲 + 每 optimizer step 一次的 `commit_semantic_cone_means()`（EMA 率 `semantic_cone_mean_alpha`，与 `np_z` 独立）。**验收口径**：训练内 cos 与 eval 中心化 cos 必须**同向**变化，只看训练内统计不得判机制生效。

**（11）直读帧角：是诊断项，**不是**门禁（2026-12-15，工具已接 + 可辨识性复核）。** `dev/cross_frame_split_probe.py` 对每个臂同时输出 `frame_angle_deg = arccos((tr R−1)/(d−1))` 与 `frame_residual = ‖R−I‖_F/√(2d)`（$R$ 为该臂 fit 行的配对 Procrustes；0° / 0 表同帧，随机正交期望 90° / 1）。实测 `pooled100` **90.3° / 1.000**、旧错中心锥臂 **90.1° / 0.999**。**但这一读数不能当定帧门禁**：在 `pooled43`（875 有效行、$d=256$）上把行对半切，两半各自拟合的 $R_1,R_2$ 全维平均角就有 **88.5°**；按交叉协方差 $C=X_i^\top X_t$ 的 top-$k$ 右奇异方向读 $\mathrm{mean}_j\angle(R_1u_j,R_2u_j)$ 为 $k=1{:}27.4°$、$2{:}34.0°$、$5{:}42.5°$、$10{:}49.8°$、$20{:}58.2°$、$50{:}68.1°$、$256{:}87.9°$（top-3 奇异值 449/273/191）。即**只有前几个强共享方向能较稳地估帧**，全矩阵角几乎恒在 90°。**结论**：定帧验收仍必须用 fit→held-out 的跨帧读数（identity .057→Procrustes .188 正是这种口径）；`frame_angle_deg` 只作诊断，且不得用来比较两臂「谁的帧更对齐」。**对候选 (9) 的含义**：全秩冻结 Procrustes 校准在 $n\sim10^3,d=256$ 下估不准，可辨识的只有低秩部分（与 §2.2.127 C6、C409 一致），若实现须**低秩 + 显式 k 选择 + 留出验证**。

**（10b）运行均值的「时间」口径：α 必须快于云的漂移（2026-12-15 实测）。** (10) 只保证均值与受约束向量**同空间**；它还必须是**当前**的。`cone_fix_t15`（α=.1、τ=.15、w=2）的日志给出：step 2–3 中心化 cos≈**.010**（新鲜均值，口径正确），step 25 升到 **.307**、50 **.489**、100 **.638**，而 raw 只有 .15–.24 ⇒ 滞后均值在中心化后留下两模态共有的常量偏移，cos 被抬到 τ 以上，`active_image=0`、hinge≡0，机制在 ~20 步后**自废**。这正是 C7（错中心保留共模）的**时间版**：把陈旧均值记作 $\mu_{\rm old}=\mu-\Delta$，则 $z-\mu_{\rm old}=(z-\mu)+\Delta$，$\Delta$ 是跨模态共享的漂移残差。**约束**：EMA 有效窗口 $1/\alpha$ 必须显著短于「云均值移动一个云半径所需步数」；早期训练 Z 漂移最快，故默认 $\alpha=1$（每 optimizer step 直接用该 step 全部 microbatch 均值，$B=1/g=4$ 时即 4 样本均值）比 $\alpha=.1$ 更合适。**边界**：$\alpha=1$ 的均值含每个样本自身 $1/(B g)$ 权重，会少量扣除样本自身方向；它是无偏但高噪的当前均值估计，不是总体均值，也不保证 cos 稳定在低值——这必须由 25 步预检（step≥2 全程 cos ≤.25 且末步仍在施力）实测，而不是由本条推断。另：跨主机同一路径的 `p0h_s400.pt` 不是同一 ckpt（westc SHA `1a090fc2…`、init raw cos .372；westb init raw cos .032），任何 A/B 必须记录 init SHA 并只在同主机内比较。

**（10c）α=1 让锥持续在场，并给出首个显著跨帧增益（2026-12-15 03:4x，单 seed/100 步/池化级）。** 同主机同 init（westc `p0h_s400` SHA `1a090fc2…`）、seed42、B=1/g=4、w=2、100 步，唯一差别是 `semantic_cone_mean_alpha`。50 步预检：α=1 的 step-50 中心化 cos **.132**（α=.1 同点 .307），`active=.75`、hinge .029 ⇒ 力持续在场。结果（split-half、52 词、词 bootstrap 1000）：

| 臂 | identity | Procrustes | eval centered cos | `cone_text` | `image_self` | `cone_image` |
|---|---:|---:|---:|---:|---:|---:|
| init（未训练） | .0551 | .1855 | .0032 | .0555 | .2285 | .1678 |
| 惰性对照（τ=.15/α=.1） | .0628 | .1909 | .0042 | .0633 | .2267 | .1677 |
| τ=.15/α=1 | **.0793** | .1905 | .0400 | .0816 | .2226 | .1415 |
| τ=.5/α=1 | .0771 | .1905 | .0556 | .0828 | .2247 | .1256 |

- `τ=.15/α=1 − 惰性`: identity **+.0165 [+.0029,+.0350]**（CI 排除 0），Procrustes −.0005；`τ=.5/α=1 − 惰性` +.0143 [−.0008,+.0363]；`τ=.5 − τ=.15` −.0022 ⇒ **把 hinge 幅度抬 3× 无额外收益，w=2 下剂量饱和**。
- 语义轴同步：`cone_text` 从 .0633（惰性）升到 .0816/.0828，null 从 .063 到 .066（lift 1.24×）⇒ 不是单纯换内容。
- 代价不对称：`image_self` 几乎不动（−.002…−.004），但同模态零拟合方向 `cone_image` 从 .168 掉到 .141（τ=.15）/.126（τ=.5）。
- **边界**：identity .079 仍 <.10、远低于 Procrustes .191；Procrustes 读数保持不变 ⇒ 这不是「把帧整体转过去」，而是 100 步内把 identity 对齐推进了一小步，与 §(1b) 混合曲线的低 $s$ 段一致（但同 cos 下比混合更省容量）。单 seed、单 ckpt、池化级，不含 token/decoder/生成；`cone_image` 的下降说明词方向可读性有真实代价。
- **下一步**：同配方 300 步（`cone_a1_t15_300`）检验 100→300 是否继续单调；若仍 <.10，则瓶颈是池化级力的可达速率，应转向输出侧**低秩**规范固定（(9)，需低秩 + 显式 k + 留出验证）。

**（10d）300 步：锥给的是加速度，不是新终点（2026-12-15 04:3x）。** `cone_a1_t15_300`（τ=.15、w=2、α=1、300 步、同 init SHA、seed42）训练内 300 步全程 `active_image≥.5`（多数 1.0）、hinge .02–.24、中心化 cos 在 −.09…+.16 徘徊。eval（split-half、52 词）：identity **.0821**、Procrustes .1921、`cone_text` **.0949**、`text_self` .1822、`image_self` .2308、`cone_image` **.1319**。配对 Δ：`300 − 100` identity +.0028 [−.0054,+.0091]（**饱和**）；`300 − 惰性 100` +.0193 [+.0042,+.0420]（仍显著）；`300 − pooled43`（300 步纯配方、seed43）**−.0010 [−.0121,+.0120]**（同水平）。⇒ 锥在 100 步内把 identity 从 .063 推到 .079，但 300 步纯配方自己也到 .083；锥臂在 `cone_image`（.132 vs .192）与 `text_self`（.182 vs .199）上留下容量代价。**结论（待同控确认）**：池化级锥力是「更快」，不是「更远」，且以词方向容量换取；`pooled43` 的 init SHA 未记录，故已排 `cone_a1_ctrl300`（w=0、300 步、seed42、同 init）做严格对照。健康项：300 步锥臂 `grad_norm` 8.8–18.3（基线 2.155，4–8.5×），全局裁剪把其它项更新压小，是容量代价的一个可能来源。

**（10e）α=1 池化级锥的增益伴随图像残差秩收缩，帧仍未旋转（2026-12-15 04:4x，只读归因）。** 对 eval1024（fit4096 复核）导出特征用项目共享原语 `dev/common/stats.py::representation_geometry`（SADL 型 excitation + 去中心 PR/top1/rank99；CLI 入口 `dev/probe.py pooled_geometry`）计算。`PR/d`/`top1` 取自去中心协方差，`mshare=‖μ‖²/E‖z‖²`，`exc` 越低越接近低秩：

| 臂 | identity | `cone_text` | `cone_image` | img PR/d | img top1 | img exc | img mshare | txt PR/d |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| init | .0551 | .0555 | .1678 | .076 | .161 | .138 | .904 | .056 |
| 惰性 100（α=.1） | .0628 | .0633 | .1677 | .077 | .140 | .047 | .980 | .072 |
| a1 τ=.15 100 | .0793 | .0816 | .1415 | **.044** | .242 | **.027** | .990 | .082 |
| a1 τ=.50 100 | .0771 | .0828 | .1256 | **.023** | .385 | .041 | .977 | .077 |
| a1 τ=.15 300 | .0821 | **.0949** | .1319 | **.028** | .338 | .038 | .980 | **.117** |

fit4096 复核同趋势（惰性 `PR/d .073`；a1 100 步 `.041`、τ=.5 `.021`、300 步 `.026`；文本 `.072→.083/.077/.119`）。子空间分解（文本侧岭回归词帧 85 维列空间，isotropic 参照 .332）：图像残差落在 `span(W_txt)` 的能量比 **.523（init）/.504（惰性）→.479/.457/.359（a1 100 步/τ=.5/300 步）**，该子空间内图像秩 `.118/.123→.079/.033/.056`，文本残差落在 `span(W_img)` 的能量比 .601→.744–.767。⇒ **(a)** 帧角 88–90°、Procrustes 读数 .19 不动 ⇒ 增益**不是帧旋转**；**(b)** 图像残差在词帧子空间内外的能量与秩同时下降 ⇒ 不是「把图像塞进词子空间」，而是整个图像残差被压缩，同时给出 `cone_image` .168→.126–.142 的代价；**(b′，截断对照)** 固定 init 文本词帧、在各臂自己的 fit 行上估 PCA 后把 eval 图像残差截到 top-$k$ 再读词 AP（166 词）：`stage1` 全秩 .028、k=32 .027；惰性 .029/.029；`a1_t15_100` .036/.036；`a1_t15_300` 全秩 .044、k=32 .043、k=8 .036 ⇒ **对对照臂做同样的低秩截断不产生锥臂的增益**，且锥臂增益在 k≈32 内基本保留 ⇒ 增益来自图像残差 top-32 方向的**朝向**变化，不是压缩本身；**(c)** 100→300 步秩从 .044 再降到 .028 而 identity 仅 +.0028（CI 跨 0），τ=.5 秩更低（.023）但 identity 不更高 ⇒ **加 τ/步数只是更狠压秩**。代数方向与 (L1)/Lean C2 一致：cos 只依赖相对预算，压小残差（尤其私有分量）提高余弦；§9h 的 WPA（PR 7.3→3.3、原型检索降到 chance）是同一族失败的第二个实例。惰性臂 `cone_fix_t50`（α=.1、τ=.5）`PR/d=.083` ⇒ 压秩来自**持续施力**而非配方；`mshare≈.98–.99` 在含几乎不施力的 `cone_mm` 上也出现，**不归因给锥**。**边界**：PR/excitation 是有限样本二阶统计量，不是信息损失定理；`image_self` .223–.231 说明 85 词任务在低秩残差上仍可分；本归因不含 decoder/生成/实例身份，不能断言重建一定坏。**设计约束（硬）**：后续任何池化级对齐臂必须同时报 `PR/d`、`top1`、`excitation`、`mshare`，并设 `PR/d ≥ 0.8×惰性臂` 容量门；只改 τ/w/步数不构成修复，秩保持机制（显式守卫或尺度不变度量）须先推导 + Lean 再实现。原始证据：`experiments/2026-12-14_cone-text-frame-100/README.md §10`、`raw/features/*.npz`（一次性归因脚本在 `/tmp/cone_attr/`，未入库）。

**（10f）秩守卫的参数化与窗口标定（2026-12-15，已实现、默认关闭、CPU 测试通过；未训练）。** 直接复用既有 C103/C127 的 PR 铰链 $\mathcal L_{\rm PR}=[S/T^2-1/r]_+^2$（$S=\sum\lambda_i^2,T=\sum\lambda_i$，窗口=已提交 FIFO 行+当前行），只做两处默认关闭的参数化：**(a)** `pooled_mean_pr_target_r`（0=旧口径 $r=\min(d,G-1)$；否则 $r=\min(r_{\rm target},G-1)$，Lean `MinimumParticipationRatio.loss_eq_zero_iff_pr_ge` 对任意 $r>0$ 成立，故零集/方向不变）；**(b)** `pooled_mean_pr_side ∈ {both,image,text}`（默认 both=旧的 $0.5(\mathcal L_I+\mathcal L_T)$；image 只取图像项）。为什么需要 (b)：本会话 α=1 锥臂的图像 PR 塌到 .028 而文本 PR 升到 .117，对称平均会让文本项把图像项的铰链摊薄。**窗口标定**（eval1024 特征上抽 $G$ 行子集 40 次，PR 为 256 维协方差的 participation ratio）：$G=20$ 时图像中位 PR 为 init 9.70 / 惰性 9.40 / a1-100 7.34 / a1-300 5.27，文本为 8.05/9.40/10.08/11.10；$G=32$ 时图像 11.67/11.70/8.19/5.74。⇒ 自然窗口 PR 约为 $G/2$，旧口径 $r=G-1$ 远高于它，因此**旧铰链无论容量多少都在把谱推向最大扩散**；要让守卫锚在「不低于惰性臂」需要 $r\approx10$（$G=20$），这正是 (a) 的用途。**边界**：窗口 PR 不等于 eval PR/d（后者用 1024 行）；守卫是标量二阶力，不保证秩不被噪声方向刷高，也不保证语义；后续臂必须同时报训练窗口 PR、eval PR/d、top1、excitation、`cone_image` 与 `image_self`，并用 `pooled_mean_pr_side=image` 时的图像项单独核对。实现：`model/config.py`（校验）、`training/losses.py`（`r_cap` 传递、单侧选择、以及 `_pmpr_w>0` 时把 `pooled_mean_pr_guard_{pr,valid,r,g}_image` 并入训练日志 parts；权重 0 时不加键）、`training/train.py`（CLI）、`tests/test_sequence_mean_fifo.py`（校验用例，15 passed）；默认 0/both 时逐位等价于旧路径。首次预检（w=0/PM_PR_R=10/cap=20/side=image/W=20，50 步）日志 `pooled_mean_pr=0.007→0.001`，W=20 下贡献量级 0.14→0.02，与 cone 的末段量级可比。

**（10g）300 步严格同控：锥相对同配方对照无显著 identity/锚增量（2026-12-15 05:1x）。** `cone_a1_ctrl300`（w=0、τ=.15、α=1、300 步、seed42、同 init SHA `1a090fc2…`、sample_contrast=1、同主机 westc，EXIT=0，末步 loss 11.410 vs 锥臂 11.409）。eval（split-half、52 词、bootstrap 1000）：

| 臂 | identity | Procrustes | ridge | `cone_text` | swap | `cone_image` | `image_self` | `text_self` | 锚 centered AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| init | .0551 | .1855 | .1994 | .0555 | .0567/.0623 | .1678 | .2285 | .1923 | .0367 |
| ctrl300 | **.0741** | .1697 | .1813 | .0812 | .0663/.0690 | .1434 | .2205 | .1853 | **.0567** |
| cone300 | .0821 | .1921 | .1970 | .0949 | .0668/.0664 | .1319 | .2308 | .1822 | .0595 |

`ctrl300−init`：identity **+.0190 [+.0045,+.0392]**、锚 AP **+.0206 [+.0142,+.0264]**；`cone300−ctrl300`：identity **+.0080 [−.0039,+.0221]**、锚 AP **+.0031 [−.0032,+.0096]**（均不显著）。锥相对同控只剩 Procrustes +.0225 / ridge +.0157 与 `cone_image` −.0115。ctrl300 的 Procrustes 低于 init（.1697 vs .1855）而 identity 升高 ⇒ 配方把 Z 推向**文本/锚读出**而非配对 Procrustes 帧（与 C392 readout-adaptation 同型）；其 `cone_text/swap`=.081/.068（lift 1.20×）也弱于锥臂的 .095/.067（1.42×）。**几何**：ctrl300 图像 `PR/d .051`、`exc .057`、`top1 .207`、`mshare .970`，文本 `PR/d .103`、`exc .042`、`mshare .985`；即**图像秩收缩的大头来自配方（.076→.051），锥再压到 .028**，文本 PR 在两者都升。⇒ 不能把 (10e) 的秩代价全记在锥上，也不能把配方的 identity/锚提升当作健康对齐：需要配方级几何门禁。**固定帧诊断**（init 文本词帧、166 词口径）：inert .029、ctrl300 .030、cone300 .044（k=32 .031/.043）⇒ 对照的 identity 增益在固定 init 帧下消失（来自自己的文本帧适配，readout adaptation），而锥把图像 top-32 方向朝固定文本帧移动了 +.014；标准 identity（各自文本帧）与固定帧读数必须同时报。**裁决**：关闭「池化配对锥 300 步提升 identity/锚」路线（100 步 +.0165 仍是加速效应）；下一臂在 ctrl300 上加图像侧 PR 守卫（(10f)，target r=10、capacity 20、side=image），检验配方增益是否依赖图像秩收缩。原始证据：`experiments/2026-12-14_cone-text-frame-100/README.md §11`、`cross_frame_ctrl300.json`、`anchor_ap_ctrl300.json`、`raw/features/cone_a1_ctrl300*.npz`、`raw/train/cone_a1_ctrl300_s300_seed42_train.log`。

**（10h）图像侧 PR 守卫（W=20）保住配方 identity/锚并恢复几何（2026-12-15 05:5x，单臂 300 步，EXIT=0）。** `ctrl300_prg20`（SC1、w=0、`PM_PR_W=20`、capacity 20、target r=10、side=image、300 步、同 init SHA/seed42）：末步 loss 12.067（ctrl 11.410），步时 **1.44×**（每 microbatch 的 20×256 协方差+eigh）；ckpt 内窗口 FIFO image PR **5.74**、text 10.61（守卫末步仍活跃 `pooled_mean_pr=.012`，**未达 target 10**）。eval1024：image `PR/d .051→.069`、`top1 .207→.135`、`exc .057→.062`；text `exc .042→.134`、`PR/d .103→.122`、`mshare .985→.931`。读数：identity **.0739**（Δ −.0002 [−.0105,+.0103]）、锚 **.0568**（Δ +.0001 [−.0049,+.0054]）、Procrustes +.0147、ridge +.0141、`cone_image` **+.0260**、`image_self` +.0103、`text_self` +.0074、固定 init 帧 .030→.033。⇒ **配方 300 步的 identity/锚增益不依赖图像秩收缩**；守卫以 +0.66 loss 与 1.44× 步时换取几何恢复和 oracle 帧读数提升。边界：单 seed；W=20 未饱和（窗口 PR 5.74<10），W=50 的 dose-response 待跑；守卫的 step-time 开销需要生产化摊销（按 optimizer step 计算或更小窗口）。下一臂：守卫 + 锥（w=2、τ=.15、α=1），检验锥的固定帧 +.014 能否变成显著的标准 identity/锚增量并保持 PR。原始证据：`experiments/2026-12-15_recipe-pr-guard-300/README.md §5.1`、`pooled_geometry_prg20.json`、`cross_frame_prg20.json`、`anchor_ap_prg20.json`、`raw/fifo_pr_ctrl300_prg20.json`。**W=50（`ctrl300_prg50`，06:29 完成）**：窗口 image PR **10.08**（达 target）、eval image `PR/d .082`（>init .076）、`top1 .106`；identity **.0747**（vs prg20 +.0008 [−.0091,+.0113]）、Procrustes **.1939**、ridge .1985、`cone_image` **.1859**、`image_self` **.2418**、锚 centered AP **.0673**（vs prg20 **+.0106 [+.0051,+.0158]**、vs ctrl300 **+.0107 [+.0049,+.0161]**，均显著）；`cone_text` .0793（略降）。⇒ **更强守卫不只是保底：它把冻结锚语义读数显著抬高 +0.011、Procrustes +.024（vs ctrl300），identity 一位不差**；代价是末步 loss 12.16、步时 1.44×。**逐词分布**：48/85 词改善，均值 +.0105、**中位 +.0010**，增益集中在 beach +.294、dog +.131、mountain +.129，而 stone −.069、table −.030 ⇒ 锚提升是少数显著词的重新排序，不是均匀语义改善；与词频 Spearman 仅 +.15。**按 lexicon 组分解**（`experiments/2026-12-15_recipe-pr-guard-300/scripts/holdout_split.py`）：29 个 ≥5 正例的 color+nature 词 Δ **+.0233 [+.0063,+.0483]**，56 个其余活跃词仅 **+.0038 [−.0020,+.0104]** ⇒ 守卫增益集中在 color+nature，而这正是 WPA 下一臂的留出组，故 WPA 必须按组与 prg50 比较。固定 init 文本帧 prg50=.030（prg20 .033、ctrl .030）⇒ 锚增益不是朝 init 文本帧。**因果边界**：守卫同时改变优化轨迹与几何（loss 12.16 vs 11.41），「PR 恢复导致锚 AP 上升」需 matched-PR/随机扰动对照才能分离，本臂只证明两者同时出现且 identity 不受损。**结论**：以 W=50 作为受守卫基准配方，下一臂加锥。**管线教训**：抢机轮询器在驱动正常结束后不会退出，只在循环顶部检查 `COMPLETE_MARKER`；缺 marker 会重新抢机重跑同一 ARM_SPECS（本次重复占用 westb 约 3 分钟，预检被手动终止、L0189 已释放）。以后链结束必须 `touch` marker。

**（10i）锥 + W=50 守卫：identity 首次显著，但锚 AP 显著下降、population PR 仍塌（2026-12-15 07:0x）。** `cone_g50_t15`（SC1、τ=.15、w=2、α=1、PM guard W=50/cap20/target r=10/side=image、300 步、同 init SHA/seed42，EXIT=0）：预检 step 50 中心化 cos .078、active 1.0、hinge .072；训练到 step 225 cone active .75、守卫项 0（窗口 PR 已达 target）。eval：identity **.0906** vs prg50 .0747，Δ **+.0159 [+.0054,+.0286]**；锚 centered AP **.0546** vs .0673，Δ **−.0131 [−.0202,−.0062]**；`cone_text` .0916（lift 1.44× vs 1.22×）、Procrustes −.0124、ridge −.0221、`cone_image` −.0340、`image_self` −.0153；image `PR/d` **.041**（prg50 .082）、`top1 .237`、`exc .030`、`mshare .987`。⇒ **训练窗口 PR 守卫可被满足而 eval/population PR 仍塌一半**：20 行窗口 PR 不是 population rank 的守卫，锥可以在窗口内满足目标、同时压塌总体几何（**标定更正见 (10l)**：population 其实停在守卫目标 r=10 附近，不是独立塌陷）。**结论**：池化配对锥（有/无守卫）关闭——identity 与锚/容量是此机制的硬 trade-off，不是剂量/守卫可调和的。原始证据：`experiments/2026-12-15_cone-guard-300/README.md §5`、`pooled_geometry_cone_g50.json`、`cross_frame_g50.json`、`anchor_ap_g50.json`。下一臂：WPA + W=50 守卫（`experiments/2026-12-15_wpa-guard-300`，留出 color+nature），eval PR/d 为硬门禁。

**（10j）WPA + W=50 守卫：机制接通但留出词语义被破坏（2026-12-15 07:5x）。** `wpa_g50_w1`（SC1、PM guard W=50/cap20/r10/side=image、WPA image w=1/τ=.1/m=.99、留出 color+nature 共 36 词、300 步、同 init/seed，EXIT=0）：末步 loss 16.80；step 125 `word_proto_cos_image_to_text_proto` **.310**、`words_ready_image` 126/130、collapsed 0、守卫项 .047（活跃）⇒ 机制强接通。eval：image `PR/d` **.046**（prg50 .082）、`top1 .228`、`exc .011`、`mshare .997`；identity .0805 vs .0747（Δ **+.0058 [−.0042,+.0161]**，n.s.）；锚 AP **.0517** vs .0673（Δ **−.0162 [−.0225,−.0104]**）；`image_self` −.0224、`cone_image` −.0255；**留出词（29）Δ −.0438 [−.074,−.021]（6/29 改善），活跃词（56）−.0010（持平）**。⇒ 不是「训练词有效、留出词泛化」，而是训练词持平、留出词被破坏；窗口 PR 守卫无法保护 population 几何（与 (10i) 同型）。**结论**：关闭 WPA 目标；池化级配对锥与 WPA 在窗口守卫下都无法同时保住冻结锚语义与反塌缩。**下一步**：population 级协方差守卫（EMA 协方差 + PR floor，需推导 + Lean）或共享 decoder 的生成式对齐路径。原始证据：`experiments/2026-12-15_wpa-guard-300/README.md §5`、`pooled_geometry_wpa.json`、`cross_frame_wpa.json`、`anchor_ap_wpa.json`。

**（10k）锚正交补锥：把对齐力投影到冻结锚行空间的正交补（2026-12-15，推导 + Lean + 数值核对已过；默认关、臂排队）。** (10i)/(10j) 的共同现象是：对齐力一旦施力，冻结锚 AP 与 population PR 同时下降。一个可检验的隔离设计是把对齐损失只作用在**冻结锚行空间的正交补**上。设冻结锚 $A\in\mathbb R^{C\times d}$（$C=166$，`shared_concept_head.weight`），$P=I-A^\top(AA^\top)^+A$，则 $P$ 对称、幂等、且对每个锚行 $a$ 有 $Pa=0$。把锥改成
$$\mathcal L_{\rm comp}=\mathrm{relu}\big(\tau-\cos(P\hat z_i,\mathrm{sg}\,P\hat z_t)\big)+\lambda_t\,\mathrm{relu}\big(\tau-\cos(P\hat z_t,\mathrm{sg}\,P\hat z_i)\big).$$
**命题（Lean `AnchorComplementCone.anchor_complement_stationary`）**：令 $u=P\hat z$，$g_u=\partial\ell/\partial u$，余弦尺度不变给出 $\langle g_u,u\rangle=0$；则梯度 $g_{\hat z}=Pg_u$ 满足 **(a)** $\langle g_{\hat z},a\rangle=0$（对每个锚行 $a$），**(b)** $\langle g_{\hat z},\hat z\rangle=0$。故一步更新 $\hat z\mapsto\hat z-\eta g_{\hat z}$ 保持锚内积 $\hat z\cdot a$ 与范数 $\|\hat z\|$ 的一阶不变。**注意这条命题不足以推出「锚余弦不变」**：锚余弦的分母含补空间范数，见 (10m) 的精确分解与实测证伪。**边界**：只证一阶（无穷小）；不涉及有限步长、其他损失/优化器、网络非线性、锚中心化口径差异，也不保证补空间里存在可满足的锥或 identity 收益。补空间维数 $d-\mathrm{rank}(A)\approx90$；若文本词帧 $W_{\rm txt}$ 与 $\mathrm{row}(A)$ 高度重叠，锥在补空间里可能无信号，identity 增益会消失——这正是本设计的判别点：**若 identity 增益保留而锚 AP 不变 ⇒ 对齐可与锚隔离；若 identity 增益消失 ⇒ 对齐与锚共享同一子空间，冲突是根本的，需要转向生成式路径**。实现：`semantic_cone_anchor_project`（config/train CLI/losses；默认关、逐位旧路径；运行时要求 `shared_concept_head` 冻结）、非持久 `_cone_anchor_proj` 缓存（device/dim 变化重建）、日志 `semantic_cone_anchor_project`。数值核对 `experiments/2026-12-14_cone-text-frame-100/scripts/smoke_cone_proj.py`：P 对称幂等、$\|AP\|\approx10^{-7}$、梯度锚内积/切向内积 $\approx10^{-8}$（float32），`tests/test_memory_and_losses.py` 165 passed。300 步 `cone_proj_g50` 臂已排队（同 prg50 参照，门禁 identity Δ≥+.01 CI>0、锚 AP Δ≥−.002、PR/d≥.066、`cone_image`≥.16）。

**（10k-读数）跑前的子空间分解（2026-12-15，只读本机，`/tmp/cone_proj_attr/decompose.py`）。** 把 `2026-12-15_cone-guard-300` 的三份归档 pooled 特征（`init_wc`、`ctrl300_prg50`、`cone_g50_t15`）分别投影到 $P$（正交补）与 $P_A=A^\top(AA^\top)^{-1}A$（锚行空间），再用同一 split-half 探针读数（同 captions/lexicon/52 个读数词）：

| 空间 | init identity | prg50 | cone_g50 | Δcone−prg50 |
|---|---:|---:|---:|---:|
| full（原读数） | .0551 | .0747 | .0906 | +.0159 [+.0054,+.0286] |
| 锚行空间 $P_A$ | .0561 | .0778 | .0916 | **+.0138 [+.0053,+.0226]** |
| 正交补 $P$ | .0596 | .0592 | .0770 | +.0177 [−.0015,+.0419] |

两条推论：**(a) 配方自身的 identity 增益（prg50−init +.0196）几乎全部落在锚行空间**（$P_A$ 内 +.0217 显著，补空间内 −.0004≈0）⇒ 词身份信号与冻结锚读的是同一子空间，这解释了 (10i)/(10j) 里「对齐一施力锚就掉」不是偶然的能量竞争，而是同一区域的旋转/改写。**(b) 锥相对 prg50 的增量在两个空间都能读到**（$P_A$ +.0138 显著、$P$ +.0177 点估计更大但 CI 含 0），所以投影掉锚行空间**不一定**吃掉锥的全部增益——这正是 `cone_proj_g50` 与「增益全在锚行空间」这一悲观预判之间的判别点。口径边界：两个投影空间的 AP 由各自空间内重拟合的岭读出，**跨空间不可比**，只能比较同一空间内的臂间差；投影在 float32 特征上进行，$P$ 的核残差 $\|PW^\top\|_\text{max}\approx7\times10^{-7}$。**实现精度补记**：投影缓存改为 float64 求解再回转（float32 求解的核泄漏 5.0e-6、幂等误差 3.9e-7；float64 求解后回转 7.5e-7/2.7e-7），`smoke_cone_proj.py` 仍 pass。**预检读数不稳定**：同一臂（同 seed/init）的 50 步预检两次读到 $\cos=\pm.50$、第三次读到 **.044**（`n_sat=0/2`、active 1.00、loss .106）——正交补里的中心化向量范数很小，逐 microbatch 余弦由噪声主导，故预检只能做退化/施力检查（见 prereg `amendments`），不能当机制读数。

**（10l）守卫标定：`target_r` 必须与评测门禁同量纲（2026-12-15，只读日志 + 现有 Lean 覆盖，无新机制）。** 现有池化 PR 守卫的零集是 $\mathrm{PR}\ge r$（Lean `MinimumParticipationRatio.loss_eq_zero_iff_pr_ge`，任意 $r>0$），所以 **`pooled_mean_pr_target_r` 是一个绝对参与比目标**，换成与评测同口径的比值是 $r/d$：$r=10\Rightarrow\mathrm{PR}/d=.039$，而 A3 门禁要求 $\mathrm{PR}/d\ge.066\Rightarrow \mathrm{PR}\ge17$。`cone_g50_t15` 的训练日志证实 population 停在目标附近而不是独立塌陷：`pooled_mean_pr_guard_pr_image` 全程 **4.18–8.84**（20 行窗口，均值 ~6.5）、守卫项 `pooled_mean_pr` 仅 **0.000–0.019**（$=50\cdot\text{hinge}^2$，即窗口 hinge $\le .02$），而 eval population 是 **PR≈10.5**（`PR/d .041`）；同守卫下不含锥的 `ctrl300_prg50` 到 **PR≈21**（`.082`），说明守卫在锥压力下**确实binding**、把总体秩稳在自己的 $r=10$。两条实现边界：**(a)** 窗口容量必须显著大于 $r$——20 行样本的 PR 上界是 19，且有限样本集中度 $S/T^2$ 被噪声抬高 ⇒ 样本 PR 系统性**低于**总体 PR（实测窗口 4–9 vs 总体 10.5），所以 $r=17$ 必须配 `capacity` 64；**(b)** 上表只说明「$r$ 是运行点的下界、锥压力大时总体停在 $r$ 附近」，**不是**均衡等式（均衡由 $W\,(1/\mathrm{PR}-1/r)^2$ 与锥力共同决定），也不保证提高 $r$ 不反过来压低 identity。下一臂（若 `cone_proj` 的 A3 不过）：`PM_PR_CAP=64 PM_PR_R=18`，其余同臂，把 population 目标抬到门禁之上。**实测（`gauge_guard300`，2026-12-15 16:1x，300 步 EXIT=0）：该臂失败且方向相反。** 固定帧 + `w=50/cap=64/r=18` 让 image PR/d 从 .0679 **掉到 .0186**（PR≈4.8）、image top1 能量 .154→**.386**、`image_self` .233→.175、`cone_image` .182→.120、identity .159→.120（−.0389 [−.0578,−.0215]）；锚 −.0049 [−.0116,+.0023]（CI 跨 0）；文本侧几乎不动（text_self .192、text PR/d .0706）。⇒ **`r` 不能超过窗口可估计的范围**：cap=64 的合法窗口 PR 实测集中在 4–9，`r=18` 使绝大多数窗口落在 hinge 激活区，守卫变成主导损失并把表示压向「窗口内高 PR」的退化解——总体 PR 反而崩塌。这条**否定**了「抬 `r` 到门禁同量纲就能把秩抬到门禁之上」的推断；要修守卫必须改目标函数的口径（例如用跨 step EMA 谱统计代替单窗口谱，或对窗口 PR 的采样偏差做无偏/收缩估计），而不是继续调 `r` 或加权重。**日志直接证据**：`gauge_guard300` 的 13 条 `pooled_mean_pr_guard_pr_image` 为 0.96–4.18（中位 **1.57**，无一条 ≥10），而 `gaugefix300` 是 0.96–11.46（中位 **8.61**，8% ≥10）；同时总体 `rank99` 仍 103 ⇒ 塌缩是「能量集中到少数方向」，且塌缩与 hinge 互为因果（塌缩→hinge 大→更强压制→更塌缩），不是单纯窗口采样偏差。

**（10m）锚余弦的稀释分解与 `cone_proj` 的证伪（2026-12-15）。** 设 $x=x_A+x_\perp$，$x_A\in\mathrm{row}(A)$、$x_\perp\perp\mathrm{row}(A)$，则对任意锚行 $a$
$$\cos(x,a)=\frac{\langle x_A,a\rangle}{\|x\|\|a\|}=\cos(x_A,a)\cdot\sqrt{\frac{\|x_A\|^2}{\|x\|^2}},$$
即锚余弦**精确等于**「锚内分量自身余弦 × 锚能量占比的平方根」（Lean `AnchorCosineDilution.cos_eq_cos_anchor_mul_share`，以及同文件 `cos_lt_of_norm_lt`：同一 $x_A$、补空间范数更大则锚余弦严格更小）。所以「梯度与锚行正交」只保证 $\langle\dot x,a\rangle=0$，**不能**保证锚余弦不变——分母由补空间范数决定，而多损失训练里补空间范数不受控。实测 `cone_proj_g50`（300 步、EXIT=0、投影日志=1）：identity **.0850** vs prg50 .0747（Δ **+.0104 [+.0014,+.0194]**，A1 字面通过但低于无投影锥 +.0159）；锚 centered AP **.0473** vs .0673（Δ **−.0203 [−.0262,−.0146]**，**比无投影锥的 −.0131 更差**）；image `PR/d` **.058**（非 .082，A3 fail）、`top1 .165`、`exc .016`、`cone_image .160`、`image_self .222`；图像侧**锚能量占比 .759→.664**、文本侧不变 .815；固定 init 帧只 +.0037（自由帧 +.0104，说明增益主要来自文本帧适配）。⇒ **池化级配对锥（无投影/有投影/加窗口守卫）全部关闭**，且「对齐可与冻结锚隔离」不是实现细节问题而是数学上不成立的目标函数设计：一阶内积不变过弱，锚读数真正受控的量是锚能量占比。**边界**：分解式只用到正交分解与内积线性，无条件成立；但它解释的是**给定分解后**的读数，不证明任何特定机制必然改变占比，也不排除「直接约束占比」的另一种设计。原始证据：`experiments/2026-12-15_cone-anchor-complement-300/README.md §5`、`preregistration.json.result`。

**（10n）共享 decoder 生成式对齐：作用域、判别点与下一步（2026-12-15，推导 + Lean；未实现；10:20 修正测量对象）。** 池化级配对力（锥/正交补锥/WPA）全部关闭后，用户提出的生成式路线是唯一还没被证伪的方向；而且配方自带的跨模态 CE（`cross_weight .5`、`cross_txt_weight .5`）已经**同时**抬高 identity（+.0196）与冻结锚（+.0314）并守住 PR（.082），是现有全部证据里唯一不 trade-off 的对齐力来源。把 decoder 主干在潜空间的作用一阶记为线性 $f$, 任何建在它之上的生成/重建损失都是 $L\circ f$：**(S1，可见性)** $a-b\in\ker f\Rightarrow L(f a)=L(f b)$ 对任意 $L$ 成立（Lean `SharedDecoderScope.gen_loss_flat_on_coset`）⇒ 生成式对齐对 $\ker f$ 内的坐标**完全不可见**，所以它**不能**替代反塌缩守卫（补空间秩不受约束）；**(S2，模核对齐)** $f a=f b\Rightarrow a-b\in\ker f$（`align_modulo_ker`）⇒ 跨模态生成只能把两模态对齐到商空间 $Z/\ker f$，**推不出逐坐标相等**。两条推论给出一个可测判别点：若冻结锚行空间与 $\mathrm{row}\,f$ 近正交，则生成式对齐在理论上**不碰锚读数**（与 (10i)(10m) 的锥形成对照——锥直接作用在配对余弦上，必然改锚能量占比）。**实现前必须先测（2026-12-15 10:20 修正测量对象）**：生产 `cross_text` 的生成节点是 `txt_from_img` 输出的**逐 token 序列**（reader，或 C302 的 predictor），输入为掩码文本 query 与图像 source tokens；pooled masked-mean \(Z\) 不是该 decoder 的直接输入。因此“text decoder 对 pooled \(Z\) 的 Jacobian 行空间”对当前 cross-CE 没有定义明确的直接对象，不能据此判断它是否改变锚读数。可执行的一阶判别是 **source-token VJP**：在真实样本上计算 \(g_{i,j}=\partial\mathcal L_{\rm crossCE}/\partial z_{i,j}\)，报告 (a) 逐 token \(g\)、(b) 按图像有效位置平均后的 pooled 梯度 \(\bar g_i\) 在冻结锚 \(A\) 行空间的投影能量，并与同维随机子空间/置乱锚比较。投影高 ⇒ cross-CE 的直接输入梯度可改变锚方向，语义/私有分流必须显式处理；近零也只说明该一阶输入方向不可见，**不能**推出 shared trunk 参数梯度、更新后表示或锚 AP 不变。**当前执行结果**：`ctrl400_prg50` 已完成，identity .0747→.0779（Δ+.0033，CI [−.0036,+.0103]），未达 D1 的 +.005 且下界>0，判平台；图像 PR/d .072、top1 .132、cone .183、self .236 仍过 D3，但文本 PR/d .067→.045、top1 .213→.273、共模能量占比 .960→.983。故不继续加到 800 步；若继续生成路线，先做上述 source-VJP 判别，再决定强化生成还是语义/私有分流。**既有负结果（不要重复跑）**：按模态轮流更新 `modality_update_mode=phases` 的 500+500 步单 seed 对照已失败（8 组 CE32 margin 的 phases−all CI 全跨 0、7/8 点估计为负，token PR 下降；`math/current-contract.md` C193）；同点 predictor 条件生成（C302/C306 百步）未获稳定 source/配对支持；URGC 权重课程（C303）source gate 未过。⇒ 生成路线的现有旋钮都已在 100 步尺度上试过，若 400 步剂量仍平台，应做「语义/私有分流」的新机制（先推导 + Lean），而不是换旋钮重跑。

**（10n-VJP）C480 实测：无大的锚空间优先耦合（2026-12-15，p0h，只读）。** 按上述 source-token VJP 协议，在 skip0/32 两窗口分别取得 **32/31** 个有效 B=1 行，计算 \(g_{ij}=\partial\mathcal L_{\rm crossCE}/\partial z_{ij}\)，以 12 个同秩随机正交基校正维数。主指标为 pooled 源梯度 \(\bar g_i\) 在 top32 锚方向的富集：两窗均值 **1.016/.981**，行 bootstrap 95% CI **[.942,1.095]/[.917,1.050]**，按预注册判 `NO_PREFERENTIAL_COUPLING_DETECTED`。次级：top16 pooled 富集 **1.135/1.159**（部分 CI 排除 1），top32 token-centered **1.101/1.086**；top64/full166 没有整体优先性。故只能说存在小的低维/中心化方向偏好，不能说梯度与锚无关，也不能在看完结果后把次级项改为主门。**边界**：这是 p0h、当前 all-mask query/reader、随机 mask CE 的**直接输入一阶 VJP**；不覆盖 shared trunk 参数梯度、优化器/多步更新、训练后锚 AP、其他 ckpt 或 predictor/dense 变体。它不支持“必须先设计强梯度投影/私有分流”的前提，但也**不是**生成式训练的语义安全证书；继续该路线应测参数梯度或训练后锚/源必要性，而非把富集≈1 外推成“decoder 对齐不会影响语义”。证据：`experiments/2026-12-15_c480-crossce-source-vjp-anchor/README.md`、`raw/probe/result.json`、`decision.json` 与实际 runtime 源码快照。

**（10p）池化 identity 的规范（gauge）分解：读数、可辨识性与「坐标对齐」候选（2026-12-15，只读 + 推导；未实现）。** 400 步平台 + 文本秩下降（(10n) 执行结果）说明继续加步数不再有信息量；本段回答「剩下的 identity 缺口是内容还是坐标」。**读数**：在 ctrl300/ctrl400 的 eval1024 上，用前 $n$ 行拟合词帧 $W_t$ 与配对 Procrustes 帧 $R$、在不相交剩余行读数（自定义脚本 `/tmp/frame_transfer/identifiability.py`，与探针口径的绝对水平不可比、只比同口径内的差）：$n=64/128/256/512/768$ 时 raw $=.042/.042/.048/.065/.092$、framed $=.071/.093/.124/.168/.199$，比值 **1.7/2.2/2.6/2.6/2.2×**——**一个全局正交帧就能把跨模态读数抬到 raw 的 2.4–2.6 倍，且 $n\gtrsim256$ 后比值饱和**；官方口径下同一 ckpt 的 `identity .0747` 与 `procrustes .1939 ≈ text_self .1912` 给出同一结论。**可辨识性**：同一 ckpt 内两个不相交 512 行子集拟合出的帧，平均转角 **88.6°**（≈随机正交的 90°），但读数仍能交叉迁移——把 ctrl300 的帧直接用到 ctrl400 上得 $.1170$，对 ctrl400 自帧 $.1438$ 保留 **81%**；⇒ 平均转角把 $d$ 维等权是误导指标，真正起作用的是少数主导方向，$n\ge256$ 的 FIFO 已足够。**硬边界**：`identity` 是**规范相关**读数，不是信息量；旋转图像特征可让它从 .075 跳到 .19 而模型信息不变（与 (9j) 的 gauge 结论一致）。所以任何「帧」机制只有在**进入模型前向并随模型导出**时才算是真对齐；只在探针里转就是指标作弊，不能当机制收益。**候选机制（坐标对齐 = 一致换基）**：设图像 pooled $Z$ 的下游消费者为 $\{f_k\}$（image decoder、image reader/predictor、cross reader、统计项）。取正交 $R$（FIFO 上配对 Procrustes 闭式估计、detach），把图像 $Z\mapsto Rz$ 且每个消费者输入侧权重 $W_k\mapsto W_kR^\top$，则**所有函数逐点不变**（换基恒等式），共享坐标被移到文本帧，而文本侧冻结锚按构造完全不动；$R$ 需 $n\ge256$ 对（$g=4$ 时约 64 个优化步）才饱和，可一次性或每 100 步做一次。**Lean 义务（已完成）**：`lean-math/LeanMath/Encoder/GaugeEquivariance.lean`（`gauge_subst`：$W(Rz)=(W\circ R)z$；`cos_map_map`：$\cos(Rx,Ry)=\cos(x,y)$；`anchor_cos_invariant`：特征与锚行同步旋转时锚余弦不变），全量 build 通过。**与 (10n) 的关系**：生成式对齐改内容/充分性，坐标对齐改 gauge，两者正交；但生成式的收益会被 gauge 淹没在 identity 读数里，**先固定 gauge 才能干净地测内容增益**。**实现状态（2026-12-15 11:0x）**：`image_gauge_fix` / `image_gauge_fix_init_frame` / `image_gauge_fix_ramp_steps` / `image_gauge_fix_track_every` / `image_gauge_fix_track_rows` 已落在 config/encoder/jepa/losses/train CLI，默认关（关时不建属性、不进 state_dict）；两编码器同帧、ramp 用 `polar((1−t)I+tR0)`、跟踪用 FIFO 最近 ≥`track_rows` 对 pooled 行闭式重估 `R ← R_old · polar(XcᵀYc)`（行约定：`z = z_raw @ R`，增量 Δ 把当前帧里的 X 转到 Y，故必须**右乘**；数值核对：正确顺序对齐残差 4.7e-2、错误顺序 5.6e0）、最终帧随 ckpt 的 `image_gauge_frame` 键保存并在 `dev/common/ckpt.build_model` 恢复。本地冒烟：R 正交 6e-7、编码器输出逐位 `z0@R`、PR 18.4872→18.4872、tiny B=1 两步前向+反向 loss 9.04→8.22 有限；跟踪的 cadence/最小行数/清空/正交/传播全部通过；ckpt 保存与 `build_model` 恢复帧逐位一致；`tests/test_pooled_mean_pr.py` + `tests/test_sequence_mean_fifo.py` 24 passed。**首臂结果（`gaugefix300`，固定 init 帧，300 步、EXIT=0）**：identity **.1590** vs prg300 .0747（Δ **+.0843 [+.0566,+.1125]**）、锚 .0642（−.0032 [−.0096,+.0035]）、image PR/d **.068**（−.014，仍 > .066）、`cone_text` .136、`text_self` .195、text PR/d .076（升）、cross_pred .134 vs .085（+58%）、jepa .124 vs .076（+63%）；导出特征自身帧角相对 I **62°**、相对 R0 90.5° ⇒ **模型在 300 步里把帧又漂走了**。⇒ 坐标对齐假设成立（目前唯一不牺牲锚而把语义读数翻倍的机制），但一次性换基会衰减；`gauge_track300` 臂（track_every=100、rows=384）已排队检验稳定性与 predictor 代价能否回落。**frame vs content 的精确分解（2026-12-15 补测）**：gaugefix300 的导出用的是 init 帧 R0（`image_gauge_frame` 键是跑完后才加的），故可精确反推原始坐标 `z_raw = z_exported @ R0ᵀ`（正交误差 7.7e-7）：raw identity **.0576**（vs prg300 .0747，Δ **−.0171 [−.0425,−.0008]**）、framed **.1590**、帧不变读数 `procrustes` 两者同为 **.1883**。⇒ **+.084 全部来自外部帧；编码器自身坐标没有变好（略差），内容读数也比 prg300 的 .1939 低 .0056**。这条把结论收紧成：「坐标换基可以让文本词帧读到图像内容」，**不是**「编码器学会了原生对齐」。更根本的读法是：**prg300 的帧不变读数 .1939 已 ≈ text_self .1912，内容在加帧之前就在 ceiling，唯一缺的是 frame**；而配方里 recon/JEPA/cross/对比对图像 Z 的全局正交旋转近似不变（gauge 对称），帧是平坦方向，训练不会推动它——这正是「单纯从 encoder 下手很难对齐」的代数原因。已知能显式破坏该对称的训练项（`token_center_anchor`/C7-N、C78 frontend 版）历史上多次未过秩联合验收（held-out PR≈1.05–1.09、rank99=3、能量上升但更集中），所以**不应靠加大锚权去做原生对齐**；可行组合是「外部固定帧 + 帧稳定性 + population 反塌缩守卫」，并把对齐定义为 (a) 帧不变内容 ≥ 文本 ceiling −.01、(b) 帧固定且稳定、(c) image PR ≥ .066。当前 (a) .188/.195=96% 达标、(b) 一次性固定会漂 62°（跟踪臂检验）、(c) .068 边缘。**帧泄漏检验（2026-12-15，只读）**：R0 与读数行同为那 1024 条 eval 行，故用完全不相交的两向协议复核（源半 512 行估 $R$、词帧也只在源半 captions 上拟合、目标半读数）：`gaugefix300` 原始坐标 raw **.0525** → framed **.1859**（Δ **+.1334**）；把同一协议作用在已带 R0 的导出坐标上只得到残差帧 +.0381，且两者最终坐标同为 `raw@polar(ZᵀY)` ⇒ 帧收益**不是泄漏**，不相交估计在留出行上甚至更高（词帧/读数切分不同）。**双基线分解（2026-12-15，只读，`experiments/2026-12-15_image-gauge-refctrl-100`）**：此前只用 `ctrl300_prg50`（守卫 w=50）作对照，无法把「帧」与「守卫」分开；补测同配方**无守卫**的 `ctrl300` 后得到干净的两步分解：守卫效应（prg50−ctrl300）identity +.0006、procrustes **+.0242**、锚 **+.0106**、image PR/d .0511→.0821；帧效应（gaugefix300−prg50）identity **+.0843**、procrustes −.0056 [−.0159,+.0036]、锚 −.0032 [−.0096,+.0035]、image PR/d .0821→.0679。⇒ **内容/秩/锚的增益主要来自 population 守卫，帧只改规范**；相对的「帧臂内容降 .0056」只是相对守卫基线成立，相对同配方无守卫仍是 +.0186 [+.0040,+.0342]（合计 +.0242−.0056 的量级一致）。这也解释了 T3 的 PR 门禁为何必须与守卫一起读。**帧的作用位置边界（2026-12-15，读代码）**：现有 `image_gauge_fix` 把 `z ← z @ R` 放在 `ImageEncoder.forward` 的 **core 之后**，而 0.3B 预设 `share_trunk=True`（`core_depth=6`）⇒ 帧统一的是**下游消费者**（decoder/reader/predictor/池化统计）看到的坐标，**共享主干内部仍以图像原生坐标处理图像 token**。若把帧前移到 core 输入（候选开关 `gauge_position=pre_core`），共享计算才真正落在公共坐标上；但 core 非线性 ⇒ 前移**不是** gauge 变换（会改变函数值），需要训练适配与独立验收，不能用本段的换基恒等式直接声称「无损」。可测预检：在固定 ckpt 上比较 `core(u @ R)` 与 `core(u) @ R` 的相对差——若很小，说明 core 近似旋转等变、前移近似免费；若不小，前移属于新机制（先推导 + Lean，再实现）。**为什么预期不免费（代数事实）**：transformer 块的第一层是对**特征维**做归一化的 LayerNorm/ RMSNorm，$\mathrm{LN}(xR)\ne \mathrm{LN}(x)R$（旋转把维度混合，均值/方差按维统计），所以即使所有线性层都能被换基吸收，归一化也破坏旋转等变；加上 SSM 扫描与位置/掩码交互，`core` 不是 $O(d)$ 等变的。因此 pre_core 帧不是「无损换基」，其收益必须单独训练 + 验收。**实测（2026-12-15，p0h_s400，随机 token 输入，n=16/64）**：`rel=‖core(uR)−core(u)R‖/‖core(u)R‖ = 1.13/1.18`、逐 token 余弦均值 **.36/.31** ⇒ core 远非旋转等变（连方向都不保持），确认它不是「坐标选错了」而是**权重已适配图像原生坐标**。所以 (i) 现有 post_core 帧只能统一下游消费者坐标，(ii) 若要让共享主干也在公共坐标上计算，必须把帧前移并重新训练适配（新机制，需推导 + Lean + 独立验收），不能用本段的换基恒等式声称无损。因此 pre_core 帧不是「无损换基」，其收益必须单独训练 + 验收。 **跟踪臂结果（`gauge_track300`，300 步、EXIT=0，2026-12-15 15:1x）：T1–T5 全 FAIL。** identity **.1260**（vs 固定帧 .1590，Δ **−.0329 [−.0537,−.0126]**）、锚 **.0505**（Δ −.0139 [−.0205,−.0066]）、image PR/d **.0498**（门禁 .066）、`cone_text` .1090、`cone_image` .1538；帧质量 resid **R0 1.1050 / R_final 1.1522 / R* 1.0455** ⇒ 用训练流估的最终帧在**留出 eval 行**上反而更差。**同 ckpt 三坐标分解（决定性）**：同一导出特征的 raw **.0554** → raw@R0 **.1475** → raw@R_final **.1260**，即同一模型只换帧就差 **−.0215**；再叠加内容退化（.1590→.1475 = **−.0115**），合计 −.0330 ≈ 观测 −.0329，两项完全可加。**机制原因**：`z ← z@R` 只旋转编码器输出、**没有同步旋转消费者输入权重**（Lean `gauge_subst` 要求 $W\mapsto WR^\top$ 才逐点不变），所以每次帧更新都是一次非平稳冲击——训练日志 `step 100 loss 35.66`（前后 11–12）、`step 125 回到 11.54`；共享 predictor 的两路输入不能只对图像换基，这部分冲击无法用权重补偿。**具体可修复点（未验证）**：ramp 期（step 0–19）的 FIFO 行在不同帧下收集（约 80/396 行），污染第一次更新；若再试跟踪，应先「ramp 结束后才开始收集/清空 FIFO」+ 降频或 EMA。**裁决**：回退固定帧（identity .159 仍是历史最高、且不牺牲锚），下一臂改为固定帧 + binding population 守卫（`r=18/cap=64`）；不得重复「每 100 步用训练流闭式重估帧」这一组合。

**与并行结论的合成（2026-12-15）**：`§2.2.137`/`zreadout-identity` 显示判别项可被**私有读出吸收**（头空间 own cos .80 而直接 Z .009），`c480-crossce-source-vjp-anchor` 显示 cross-CE 对源 token 的一阶梯度**不偏好冻结锚方向**（NO_PREFERENTIAL_COUPLING），本段 gauge 臂则证明「把公共 pooled 坐标换到文本帧」能直接抬 eval 读数且不碰锚。三者合起来给出同一结论：**对齐必须落在公共 pooled 表示上**——私有头会吸收训练信号、池化配对余弦以锚/秩为代价、坐标换基是第一个既公共又不碰锚的路径。据此，若跟踪臂 T1–T4 通过，下一步应把 gauge 与内容生成联合（复用 C480 协议在**已对齐帧**下重测源梯度是否开始偏好语义方向），而不是回到池化配对力。**两条并行警戒**：`c490` 的 decoder own/other/zero 反事实（16 行）CI 全跨 0，**「decoder 真的在用源内容」尚未被证明**，强化生成前需要更大样本的源敏感性读数；`zreadout` 的读出吸收则提醒任何新损失都要核对它作用的**公共 pooled** 读数，而不是私有头。

**（10s）EMA 谱守卫：用跨 step 二阶矩替换单窗口谱（2026-12-15，推导；未实现）。** 背景：(10l) 的实测——`gauge_guard300`（`cap=64, r=18`）不但没把 image PR/d 抬到 .070，反而从 .0679 掉到 **.0186**（PR≈4.8），窗口 `pooled_mean_pr_guard_pr_image` 中位 1.57、无一 ≥10，top1 能量 .386，而总体 `rank99` 仍 103；`gaugefix300`（`r=10`）的同一窗口量中位 8.61。所以问题不是「`r` 设得不够高」，而是**用单窗口样本谱去估总体谱**：估计噪声让 $\widehat{\mathrm{PR}}$ 系统性低于总体 $\mathrm{PR}$，`r` 一旦落在这个偏差带里，hinge 就恒正、守卫变成持续大力，优化动态把谱压向少数方向（塌缩→hinge 更大→更强压制）。**模型**：每步当前 microbatch 行 $X_t\in\mathbb R^{G\times d}$（$G=g$ 个 pooled 行，仅这部分带梯度），窗口 $\mathcal W_t$ 为最近 $n$ 行（其余 detach），$\hat\Sigma_t=\mathrm{Cov}(\mathcal W_t)$，$\hat c_t=\|\hat\Sigma_t\|_F^2/(\mathrm{tr}\hat\Sigma_t)^2=1/\widehat{\mathrm{PR}}$，$L_t=\mathrm{relu}(\hat c_t-1/r)^2$。**三条结构性事实**：**(E1，尺度不变)** $\hat c(c\hat\Sigma)=\hat c(\hat\Sigma)$，故 $L$ 只约束谱形状、不约束能量尺度（Lean `scale_invariant`/`loss_scale_invariant` 已有）；**(E2，秩上界)** 居中样本谱至多 $n-1$ 个非零，$\mathrm{PR}(\hat\Sigma)\le\operatorname{rank}\hat\Sigma\le n-1$（新增 Lean `pr_le_support_card`），故 $r>n-1$ 时零集为空；**(E3，偏差的精确分解与有限样本近似)** 记 $f(\lambda)=1/\mathrm{PR}(\lambda)=S/T^2$、$c=\langle\lambda,\varepsilon\rangle$、$t=\mathbf 1^\top\varepsilon$、$S_\varepsilon=\|\varepsilon\|^2$，则 $S(\lambda+\varepsilon)=S+2c+S_\varepsilon$、$T(\lambda+\varepsilon)=T+t$，于是**精确恒等式**
$$f(\lambda+\varepsilon)-f(\lambda)=\frac{2cT^2-2STt+S_\varepsilon T^2-St^2}{T^2\,(T+t)^2}.$$
两个直接推论：**(i) 正交零和扰动**（$c=0,\ t=0$）时分子只剩 $S_\varepsilon T^2$，故
$$f(\lambda+\varepsilon)=f(\lambda)+\frac{S_\varepsilon}{T^2},$$
即 `1/PR` **精确增加** $\|\varepsilon\|^2/T^2$、PR 严格减小（新增 Lean `LeanMath.AntiCollapse.Spectral.EmaSpectralGuard.inv_pr_orthogonal_zero_sum_increase`，已 build）；**(ii) 一般扰动**按 $\varepsilon$ 的阶展开：一阶 $2c/T^2-2St/T^3$（$\mathbb E\varepsilon=0$ 时期望为 0，故**一阶无偏**），二阶 $S_\varepsilon/T^2-4ct/T^3+3St^2/T^4$ 就是偏差来源。**有限样本近似（关键）**：设每坐标估计噪声方差为 $\sigma^2$、噪声近似正交零和，则由 (i) 精确地 $\widehat{\mathrm{PR}}=T^2/(S+S_\varepsilon)$；用 $n$ 个样本估 $\Sigma$ 时 $\mathbb E[S_\varepsilon]\approx d\sigma^2\approx \mathrm{tr}\Sigma/n=T/n$，于是
$$\boxed{\ \widehat{\mathrm{PR}}\ \approx\ \frac{T^2}{S+T/n}=\frac{\mathrm{PR}}{1+\mathrm{PR}/n}\ }$$
⇒ **样本 PR 系统性低于总体 PR，偏差随 $\mathrm{PR}/n$ 增大**。把它代进零集 $\widehat{\mathrm{PR}}\ge r$ 得**可行域**
$$\mathrm{PR}\ \ge\ \frac{r\,n}{n-r}\qquad(r<n),$$
这正好解释两次实测：`gaugefix300` 的总体 PR≈17.4、窗口 $n=64$ ⇒ 需要 $\mathrm{PR}\ge 10\cdot64/54=11.9$（可达，故 `r=10` 只是间歇 binding，窗口 PR 中位 8.6）；`gauge_guard300` 的 $r=18$ ⇒ 需要 $\mathrm{PR}\ge 18\cdot64/46=25.0$，比实际 17.4 高 44% ⇒ **零集不可达、hinge 恒正**，守卫持续大力并把谱压塌（实测 image PR/d .0186、窗口 PR 中位 1.57）。这就是 (10l) 的 `r=18/cap=64` 失败原因，而不是「`r` 设得不够」。**机制**：维护 EMA 二阶矩与均值
$$m_t=(1-\beta)m_{t-1}+\beta\bar x_t,\qquad M_t=(1-\beta)M_{t-1}+\beta\,\tfrac1G\textstyle\sum_b z_{t,b}z_{t,b}^\top,\qquad \tilde\Sigma_t=M_t-m_tm_t^\top,$$
守卫改为 $L_t=\mathrm{relu}(\tilde c_t-1/r)^2$、$\tilde c_t=\|\tilde\Sigma_t\|_F^2/(\mathrm{tr}\tilde\Sigma_t)^2$；$\tilde\Sigma$ 的历史部分 detach，只有当前 $G$ 行连接，梯度支撑与窗口版相同（与 `MinimumParticipationRatio.loss_eq_zero_iff_pr_ge` 的零集语义一致），但**分母的谱统计来自有效样本量 $n_{\rm eff}$ 而非 $n$**。**有效样本量**：权重 $w_j=\beta(1-\beta)^j$ 满足 $\sum_j w_j=1$、$\sum_j w_j^2=\beta/(2-\beta)$，故 $n_{\rm eff}=(\sum w)^2/\sum w^2=(2-\beta)/\beta\approx2/\beta$（$\beta=10^{-2}\Rightarrow199$，$\beta=5\cdot10^{-3}\Rightarrow399$）；把上式的 $n$ 换成 $n_{\rm eff}$ 即得 EMA 版可行域 $\mathrm{PR}\ge r\,n_{\rm eff}/(n_{\rm eff}-r)$：**PR 的相对偏差从 $\approx\mathrm{PR}/n$（$n=64$）压到 $\approx\mathrm{PR}/n_{\rm eff}$**。具体地，$r=18$ 在 $n=64$ 下要求 $\mathrm{PR}\ge25.0$（不可达），在 $\beta=10^{-2}$（$n_{\rm eff}\approx199$）下只要求 $\mathrm{PR}\ge19.8$（$\mathrm{PR}/d=.077$），在 $\beta=5\cdot10^{-3}$ 下要求 $18.9$（$.074$）——这才是「$r=18$ 能否作为可达目标」的定量依据，也是下一臂取 $\beta=10^{-2}$、$r=17$–$18$ 的理由（$r=17$ 对应 $\mathrm{PR}\ge18.6$）。**边界（必须一起读）**：**(a)** $n_{\rm eff}$ 的推导假设加权行近似独立；连续帧/同一 episode 的相关行会让真实 $n_{\rm eff}$ 小于闭式值，故 $r$ 仍应取「闭式 $n_{\rm eff}$ 的保守分数」，且必须同时记 `ema_rows`/`ema_trace` 以便事后核对；**(b)** 非平稳分布下 EMA 有 $O(n_{\rm eff})$ 步滞后，可能把「过时健康」当成当前健康——需与 `drift` 统计联合判读；**(c)** EMA 不改变「只有当前 $G$ 行带梯度」的可达集限制：它让**读数**更接近总体，但不保证守卫能在 $G=1..4$ 行上把总体谱推到目标；**(d)** 与 (10l) 一致，$r$ 是绝对 PR 目标而非 PR/d；$d=256$ 时 $r=18$ 对应 PR/d $=.0703$。**实现状态（2026-12-15，已落地、默认关）**：`model/config.py` 的 `pooled_mean_pr_ema_beta`（0=旧路径逐位不变）、`model/jepa.py` 的 `_pmpr_ema` 状态（fp32/detach/不入 state_dict）、`training/losses.py` 的 `ema_pooled_mean_pr_term`（按上式，`n_eff=max((2-β)/β,G)` 传入 `minimum_pr_spectral_from_moments`，`C=n_eff·Σ̃`）、`training/train.py` 的 `--pooled-mean-pr-ema-beta`、`run_arm_cone.sh` 的 `PM_PR_EMA_BETA`。**冒烟（`experiments/2026-12-15_image-gauge-ema-guard-300/scripts/smoke_ema_guard.py`，全 PASS）**：S1 $\beta=1$ 与 `pooled_mean_pr_term([],cur)` 逐位等价（最大差 4.7e-9，G=4/8 与 G=1 旁路都过）；S2 EMA 状态与手算一致（$|\Delta m|=|\Delta M|=0$）；S3 $n_{\rm eff}<3\Rightarrow r<2$ 精确零旁路；S4 梯度只通过 current、state 全程 detach；S5 tiny 3 步真实训练出现 `pooled_mean_pr_ema_n_eff_image=3.0`/`ema_updates` 递增、loss 有限；`tests/test_pooled_mean_pr.py`+`tests/test_sequence_mean_fifo.py` 24 passed（旧路径无回归）。**Lean 状态**：`pr_le_support_card`（PR ≤ 非零谱个数，Cauchy–Schwarz）与 `inv_pr_orthogonal_zero_sum_increase`（正交零和扰动使 `1/PR` 精确增加 $S_\varepsilon/T^2$）已在 `LeanMath/AntiCollapse/Spectral/EmaSpectralGuard.lean` build 通过；`ewma_effective_n`（几何级数闭式 $(2-\beta)/\beta$）只在本文档给出，未形式化（不影响机制判据）。**已排队臂（`experiments/2026-12-15_image-gauge-ema-guard-300/`，2026-12-15 19:4x）**：固定帧 + EMA 守卫 $\beta=10^{-2}$、$r=17$、$w=50$、`cap=0`（EMA 不需要 FIFO），可行域要求 $\mathrm{PR}\ge18.6$（PR/d .0726）；门禁 G1 identity ≥ .149、G2 锚 ±.006、G3 image PR/d ≥ .070、G4 text_self ≥ .185、G5 健康、**G6 估计器**（日志 `ema_n_eff≈199`、`ema_updates` 单调、$r\le n_{\rm eff}-1$、无连续 INVALID）；对照 `gaugefix300`（r=10 窗口）与 `gauge_guard300`（r=18 窗口，已塌缩）。**明确不做**：再调 `r`/`cap`、把 `w` 加大、用单窗口谱加温度。**首臂结果（2026-12-16，weste4080/L0614，EXIT=0，300 步 25m43s=1.14×）：G1/G2/G3 FAIL，G4/G5/G6 PASS。** identity **.1170**（gaugefix .1590，Δ −.0420 [−.0583,−.0256]）、锚 **.0581**（Δ −.0061 [−.0118,+.0005]）、image PR/d **.0130**（PR≈3.33、rank99=75、top1=.497）、text PR/d .0655、text_self .1872；固定帧角 R−R0=0.0°，procrustes .1514（−.0369）、image_self .2090、cone_image .104 ⇒ 不是帧漂，而是表示退化。估计器按日志工作：n_eff=199、updates 2.5→1198.5 单调、无连续 INVALID、无 NaN；当前批 guard PR 从 step 1 的 1.09 到 step 300 的 3.70，hinge 始终非零（原始值 .747→.045，与 `(1/PR−1/17)²` 数值一致），而 gaugefix 同期窗口 PR 5.7→9.5。**冷启动缺陷（同日复核，必须与结果一起读）**：实现中 `m/M` 从零开始且未按权重和归一化，`n_eff` 恒为 199、`r=17` 自第 1 个 microbatch 生效。令 $W_t=1-(1-\beta)^t$，早期 $m\approx W_t\mu$、$M\approx W_t\mathbb E[zz^\top]$，故 $M-mm^\top\approx W_t\Sigma+W_t(1-W_t)\mu\mu^\top$：额外共模项把 PR 压向 1。合成高共模数据（d=64、G=4、β=.01）复现 $t=1$ PR 1.04/hinge .82、$t=100$ 1.12/.69、$t\approx400$ 才 4.74；真实 step 1 的 1.09/.747 与之吻合。窗口版的 $r=\min(d,g-1,r_{\rm cap})$ 随行数增长且 $g<3$ 旁路，EMA 版却在 $t=1$ 就按 $n_{\rm eff}=199$ 取 r=17。**因此本臂只证伪了「冷启动未校正 + 全程 r=17」这一具体变体，不能据此否定稳态 EMA 估计器。** 正确修法（未落地）：$\hat m=m/W_t$、$\hat M=M/W_t$ 后再算协方差；$Q_t=\beta(1-(1-\beta)^{2t})/(2-\beta)$、$n_{\rm eff}(t)=W_t^2/Q_t$ 传给 helper，使 $r=\min(d,n_{\rm eff}(t)-1,r_{\rm cap})$ 在 $n_{\rm eff}<18$ 时旁路/渐进；β=1 时 $W_t=1$、$n_{\rm eff}=G$，保持与窗口版逐位等价（S1）。**推导边界收紧**：可行域只是零集存在的必要条件；本轮最终总体 PR≈3.3，远低于 r=17 所需 18.6，且梯度只经当前 G 行——少行梯度 + 持续强 hinge 本身足以压塌谱，「估计偏差」不是 r=17/18 失败的唯一或主要原因。是否在冷启动修正后做一次同参数重跑需单独决策；在那之前不扫 β/r/w。证据：`experiments/2026-12-15_image-gauge-ema-guard-300/{README.md,verdict.json,audit_g5g6.txt}` 与训练日志、特征 npz。

**（10s-warmup）冷启动偏差校正：权重和归一化 + 时变 `n_eff`（2026-12-16，推导 + Lean 已过，已实现并冒烟；2026-12-17 v2 完成，阴性，EMA 路线停止调参）。** 设第 $t$ 次更新（每次 $G$ 行）后未归一化状态为 $m_t=\beta\sum_{j=0}^{t-1}\rho^j\bar x_{t-1-j}$、$M_t=\beta\sum_j\rho^j(\frac1G\sum_b zz^\top)_{t-1-j}$，$\rho=1-\beta$。权重和与平方权重和的有限 $t$ 闭式为
$$W_t=1-\rho^t,\qquad Q_t=\beta^2\sum_{j=0}^{t-1}\rho^{2j}=\frac{\beta(1-\rho^{2t})}{2-\beta}.$$
（Lean `ema_weight_sum` / `ema_weight_sq_sum`，`EmaSpectralGuard.lean`，build 通过。）归一化估计 $\hat m_t=m_t/W_t$、$\hat M_t=M_t/W_t$ 后，$\hat M_t-\hat m_t\hat m_t^\top$ 不再含 $W_t(1-W_t)\mu\mu^\top$ 伪共模项；这不是无偏性证明（均值与二阶矩来自同一加权样本，仍有居中自由度偏差），只是去掉零初始化导致的尺度/共模伪影。若把每行视为等权 $\beta/G$，则
$$n_{\rm eff}(t)=\frac{G\,W_t^2}{Q_t}\ \xrightarrow{t\to\infty}\ \frac{G(2-\beta)}{\beta},$$
实现把它传给 `minimum_pr_spectral_from_moments(n=n_eff(t), C=n_eff(t)\tilde\Sigma)`，于是 $r_t=\min(d,\lfloor n_{\rm eff}(t)\rfloor-1,r_{\rm cap})$：早期 $n_{\rm eff}<3$ 精确零旁路，$3\le n_{\rm eff}<18$ 时 $r_t<n_{\rm cap}$，约 $t\ge18$ 次更新后才逐步接近 17（$\beta=.01,G=1$ 时 $t=18/25/50/100$ 对应 $n_{\rm eff}\approx18.0/24.9/49.0/92.4$）。**β=1 退化**：$\rho=0$，$W_t=Q_t=1$（$t\ge1$），$n_{\rm eff}=G$，$\hat m,\hat M$ 就是当前批统计，与 `pooled_mean_pr_term([], current)` 逐位等价（保留冒烟 S1）。日志须同时记录 $n_{\rm eff}(t)$ 与 `ema_updates`；G6 不再要求首步就是 199，而是核对 $n_{\rm eff}(t)=GW_t^2/Q_t$、单调增至稳态、$r_t\le n_{\rm eff}-1$。**实现注记**：累加与协方差使用 fp64（state 仍 detach、不入 state_dict），避免共模主导时 $M-\ mm^\top$ 在 fp32 下灾难性抵消；v2 臂为 `gauge_ema_norm300`（`experiments/2026-12-16_image-gauge-ema-warmup-300/`），除本校正外与 v1 同参（β=.01、r=17、w=50、固定帧、300 步）。**v2 结果（2026-12-17，EXIT=0，20m04s）：G2/G5/G6 PASS、G1/G3/G4 FAIL。** identity **.1252**（ref .1590，Δ −.0338 [−.0551,−.0141]）、锚 **.0600**（Δ −.0041，CI 跨 0，PASS）、image PR/d **.0310**（PR≈7.9、top1 .294、mshare .999；v1 .0130）、text PR/d .0721、text_self .1812；procrustes .1835（−.0048，CI 跨 0）、固定帧不漂 ⇒ 帧不变内容读数基本保住，退化在原始坐标/秩/私有读出。G6 逐点符合时变公式（n_eff 2.5→199、r 渐进），warmup 消除了首步全权重压制；但 step150 后当前批 PR 4.6→1.95、末段 pmpr×50 使总 loss 抬到 20–26，而 recon/cross 与基线同量级。**裁决：冷启动校正是真实修复（锚回到门禁内、identity/PR 较 v1 改善），但不是秩塌缩主因；在 G=1 单行梯度支撑下，稳态 n_eff≈199 的持续 r=17 hinge 仍把谱压向低秩。按 prereg 停止 EMA 路线、回退固定帧+r=10，不再扫 β/r/w/cap。** 后续反塌缩若继续，应换梯度支撑/消费者结构而非估计器参数。另注：2026-12-17 工作区 preset 默认已转向 scalar_rms/transformer/M4/crossattn，本臂通过 `INIT_CONFIG_FROM=init` 继承 p0h 的 layernorm/hybrid/M4-off/mean-pool，确保与 v1 同结构；该开关已加入 `run_arm_cone.sh`（默认仍 preset）。

<a id="sec-2.2.119.6"></a>
**（10q）规范缓冲的 P0 只读复核：帧是接口，不是实例内容（2026-12-15，工具已落地，未训练）。** 上游 (10p) 把帧定义为可一次估计、随 ckpt 导出的公共坐标；本段把「估计—读数—反作弊」做成可复用工具并复核归档 ckpt。工具：`dev/common/gauge.py`（正交 Procrustes / ridge-CCA、支撑秩、split-half 主角、实例检索、帧 npz 读写）；入口：`dev/cross_frame_split_probe.py --instance --frame-diag --frame-save-dir --frame-load --fit-max-rows`。数据：fit4096（训练流 1024–5119）估帧与词头，eval1024（训练流 0–1023）只读数；d=256、85 个读数词、chance i2t top1=.00098。

**估计器与可证边界。** 全维正交帧 $R=\mathrm{polar}(X_c^\top Y_c)$；CCA 为逐侧 ridge 白化 `Σ^{-1/2}` 后取配对交叉协方差 top-$k$ 方向。正交帧保范、保内积、保谱（Lean `GaugeFreedom` / `FrameGauge` / `GaugeEquivariance`），因此**不注入信息**；CCA 只重加权度量，需要相对谱地板。可辨识性来自交叉协方差谱：本批 5 个臂的支撑秩（$s>10^{-2}s_1$）为 **27–97**（$s>10^{-3}s_1$ 为 116–200），split-half 全帧弦距离 **.956–.964**（近随机）、top64 右子空间主角中位 **23.8–32.9°**、top128 **12.5–17.6°**。⇒ **全帧平均角（87–90°）不是门禁**；只能报支撑秩 + top-r 主角 + 打散 null + 同模态 ceiling。

**结果（fit4096→eval1024）。** 词级：identity .0368（`c391_final`）/.0440（`stage1`）/.1090（`gaugefix300`）/.0974（`gauge_track300`）/.0727（`gauge_guard300`）；Procrustes **.1752–.2074**；CCA256 **.2030–.2286**；同模态 `text_self` .2884–.2950。CCA 跨臂几乎不变 ⇒ 臂间 identity 差异主要是训练帧/读出适配，不是内容差异。实例级 clean 口径：Procrustes top1 **.0107–.0195**（中位 173–270）、CCA256 **.0146–.0283**（中位 136–200）、打散配对 null **.0000–.0020** ⇒ **11–29× 机会**，远未到可用实例检索。`gaugefix300` 的 identity **.0928**（中位 37）是**训练帧接口**：模型在 R0 中训练并在 R0 中导出；把 raw 坐标反推后，用不相交半边 init 行估帧、另一半 trained 行读数只剩 **.0098**，用全量 init 行估帧则 .0908 ⇒ **历史 .09–.12 依赖同一批 1024 行估帧/读数，不是 held-out 实例对齐**。行预算（`c391_final` / `gaugefix300`）：n=512→4096 时 Procrustes 词 AP .151/.128→.207/.182、CCA256 .140/.149→.229/.208、实例 Procrustes top1 .0068/.0039→.0195/.0195、CCA256 .0010/.0029→.0244/.0283；**n≤512 时 CCA 不优于正交帧，n≥2048 才胜出**（与审计 §6c 一致）。借帧反作弊：目标 `c391_final` 借 `stage1`/`gaugefix300` 的 R 后，词 Procrustes 从 .2074 掉到 .0350/.0413、实例 top1 从 .0195 掉到 .0000/.0020；`stage1` 借 `c391_final` 的 R 从 .1777 掉到 .0388、实例 .0117→.0010 ⇒ **R 严格绑定 ckpt；CCA 只能在目标 fit 行上重估协议，不能借 R**。

**部署规则。** (i) 模型**在固定帧中训练**时，保存并复用该训练帧；framed identity 可作接口读数，但必须标“训练帧”，不得当 post-hoc/held-out 对齐；不要再在同批行上叠一个 post-hoc 帧混报（`gaugefix300` 的 post-hoc Procrustes/CCA 只有 .020/.028 实例 top1，低于训练帧 .093）。(ii) 模型**未在帧中训练**时，用 fit 行估 post-hoc 帧，按 n 选择正交帧（≤512）或 CCA（≥2k），报 clean 口径。(iii) 实例级验收至少报 top1/top5/中位排名 + 打散 null；词级报 Procrustes/CCA + 同模态 ceiling；raw `cone_text` 只作诊断。(iv) 全维帧在 512 行不可辨识，必须报支撑秩与行预算，不得用同一批行估帧后重读同一批行。

**结论与边界。** 帧修正是**读数接口**，不是对齐机制：词级收益稳健且大，实例级 clean 收益只有 11–29× 机会；剩余实例缺口属于内容/任务（与 §2.2.125 的源必要性、C505/C517 的 content/presence 比一致），不是规范。边界：单 ckpt 族、Flickr30k、85 词、d=256、eval1024 是训练流前缀（行留出，不是独立测试集）；只读 pooled 特征，不覆盖 token/decoder/生成/语义正确性；`gaugefix300` raw 坐标由上游反推（误差 7.7e-7）。证据：`experiments/2026-12-15_gauge-buffer-p0/README.md`、`raw/summary.md`、`raw/frames/`、`raw/frame_transfer_*.json`。

**（10r）帧在共享主干输入端的结构：标量归一化、标量门控与冻结读出（DEV；Lean `ScalarFrameTrunk` 已过；实现默认关闭、待 GPU 短训）。** (10p) 把帧放在 core **之后**，只统一下游消费者；本段回答“能否把帧移到 core 输入，让共享主干在公共坐标里算”。结论先说：**精确 $O(d)$ 等变与一般线性混合/逐元素非线性不相容**，因此目标不是等变，而是“减少非等变源 + 固定帧 + 显式定帧力”三件事。

**结构。** (A) encoder 侧：frontend/head 输出乘**冻结正交帧 $R_0$**（non-trainable buffer，闭式估计，≥2k 配对行；512 行只做 top-$r$ 部分等距；不跟踪），不插任何逐模态 adapter（否则按 Lean G1 可精确吸收帧）。(B) 共享主干：SSM → attention（可选保留一个**标量门控 EMA** 分支，$a_t=\sigma(\alpha\|x_t\|/\sqrt d+\beta)$ 逐 token 标量、跨通道共享），LayerNorm → **标量增益 RMSNorm**（去掉逐维 gain/bias）。(C) 主干输出加**冻结共享单射读出** $W_0\in\mathbb R^{D\times d}$（$D\ge d$、rank $d$，闭式标定后不重估），配对 cos/InfoNCE + 反塌缩门禁；$W_0$ 必须是**非正交**单射（正交 $W_0$ 使 $\cos(W_0a,W_0b)=\cos(a,b)$，对帧零信号）。

**可证命题（`lean-math/LeanMath/Encoder/ScalarFrameTrunk.lean`，`lake build LeanMath` 通过）。**
- **L1 `rms_norm_covariant`**：$\|\rho x\|=\|x\|$ ⇒ $(\|\rho x\|)^{-1}\bullet\rho x=\rho((\|x\|)^{-1}\bullet x)$。标量增益 RMSNorm 与正交帧交换；逐维 gain/bias 不满足（$\rho\mathbf 1\neq\mathbf 1$ 时均值/方差改变）。
- **L2 `ema_covariant`**：门控只依赖范数（`scalar_gate_invariant`）且输入整体旋转 ⇒ 标量门控 EMA 状态整体旋转：$\mathrm{ema}(\rho x)=\rho\,\mathrm{ema}(x)$。
- **L3 `injective_readout_pins`**：$W$ 单射且 $W(\rho x)=Wx$ ⇒ $\rho x=x$。这是 (9j) G2 的逐点版本；软目标只压主要分量。
- **L4 `relu_not_equivariant`**：$\mathrm{relu}(x\rho)\neq\mathrm{relu}(x)\rho$ 的显式见证（$x=(1,-1)$、90° 帧）。逐元素非线性只与置换交换；这是 LN 之外无法消除的非等变源。
- **L5 `precore_eq_postcore`**：若主干精确等变，则 $\rho^{-1}(f(\rho x))=f(x)$ ⇒ pre-core 与 post-core **函数等价**。因此 pre-core 的唯一收益是“内部状态也在公共帧里”，不是输出更对齐；且它不能反过来当“pre-core 无损”的证据，因为真实主干不满足前提（L4 与 (10p) 实测 `rel=1.13/1.18`、逐 token 余弦 .36/.31）。
- **代数边界**：$O(d)$ 的交换子是标量矩阵；任何有表达力的 $W_Q,W_K,W_V,W_{1},W_{2}$ 都破坏“对所有帧等变”。所以不存在既保留一般 Transformer 容量、又对任意帧精确等变的结构。

**门禁（三臂、单变量尽量分离、100 步、B=1/g=4、同 init/seed）。** A=现行 hybrid core + LayerNorm + 无帧；B=attention-only core + 标量 RMSNorm + 无帧（检验换结构本身的代价）；C=B + pre-core 冻结 $R_0$（head 级配对行估计）。读数：EXIT/NaN、步时、末步 loss/grad_norm、token PR/d 与能量、`cross_pred/jepa`、以及 P0 的 clean fit→eval 帧修正读数（Procrustes/CCA256、打散 null、同模态 ceiling、实例 top1/中位）；**raw `cone_text` 只作诊断**。通过条件：C 的帧修正词读数 ≥ B（允许 ±.01）、实例 top1 不低于 B ×0.8、PR/d ≥ 0.8× A、步时 ≤1.3× A；若 C 只在 identity 上高而 Procrustes/对齐不动，判为“内部换基”而非对齐收益。**冻结读出 $W_0$ 不在首臂启用**：它是 paired-identity 家族（C432 锥：identity +.0165、`cone_image` −.03、300 步无显著增量），先验证结构本身能训练、再单独预注册。

**六臂 100 步结果（2026-12-15，westb/L0370 + L0375，B=1/g=4、seed42、EXIT=0）。** A=production hybrid；A_fresh=同 hybrid 重建 shared core；B=transformer+scalar_rms（重建 core）；C_eval=B+pre_core 帧（R0 用 eval 行估）；C_fitcal=同 C 但 R0 只用 fit 行（`--rows 2048 --skip 1024`）；C_rand=同 C 但随机正交帧。clean fit4096→eval1024：

| 臂 | identity | procrustes | cca256 | text_self | image_self | cone_text | proc inst | cca inst | img PR/d |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | .0421 | .1777 | .2044 | .2976 | .2799 | .0439 | .0156 | .0186 | .0764 |
| A_fresh | .0480 | .1803 | .1996 | .2929 | .2793 | .0436 | .0137 | .0195 | .0740 |
| B | .0384 | **.1907** | .2078 | **.3080** | **.2998** | .0408 | .0166 | **.0244** | **.1258** |
| C_eval | .1620 | .1961 | .2155 | .3190 | .3030 | .1260 | .0137 | .0225 | .1140 |
| C_fitcal | **.1423** | .1846 | .2106 | .3031 | .2979 | **.1221** | .0166 | .0225 | .1263 |
| C_rand | .0391 | .1911 | .2102 | .3092 | .2996 | .0445 | .0137 | **.0254** | .1189 |

**B 的正结果稳健**：相对 A_fresh 的 Procrustes +.0104、CCA256 +.0082、text/image self +.015/.021、实例 CCA top1 +.0049、image PR/d **1.70×**；C_fitcal/C_rand 重复同一水平（Procrustes .1846/.1911、PR .1263/.1189）。**pre-core 帧判为内部换基**：C_fitcal 的 identity +.104、`cone_text` +.081 仍大，但 Procrustes **.1846 < B .1907（−.0061）**、CCA +.0028（噪声级）、text/image self 略低、实例 Proc 持平 / CCA −.0019 ⇒ 收益只在原始坐标可读性，不在帧不变内容。**随机帧对照成立**：C_rand 的 identity .0391、cone .0445 回到 B 水平，说明抬升需要特定帧方向；**eval 帧额外优势**（C_eval−C_fitcal：identity +.020、Procrustes +.0115）方向与“帧见过 eval 行”一致，但主效应在 fit 标定后仍存在，故污染只解释小部分，结论仍是规范读数而非内容。**裁决**：B 为干净正结果；pre-core 帧关闭为“内部换基”路线，不再扫 ramp/跟踪/帧强度。**E6 结构预检（2026-12-16，p0h_s400，16 真实行、拟合 R 与评测行不相交）**：真实 `u=head(h)` 上 `rel=1.354/1.268`（图/文）、token cos .094/.211；block0/1 attention 仍近似等变（rel .13–.31），**block2 首个 SSM 后跳到 .85–1.21**；输出 ridge 与输入自由 \(W\to F(u)R\) 的 held-out rel 仅 `.411/.387` 与 `.415/.336`（60 步、未完全收敛、W 非正交）⇒ 便宜线性补偿不足以近似 post-core（≤.20），E6 的 300 步双臂触发条件不成立；要让共享主干在公共坐标计算，须先针对 SSM 段提新结构并重新过数学/Lean/预注册。证据：`experiments/2026-12-16_e6-precore-preflight/README.md`、`raw/preflight16_fittedR.json`；`experiments/2026-12-15_frame-trunk-100/README.md §5`、`raw/summary.md`、`raw/pooled_geometry*.json`。

**（10s）norm 选项与共模：scalar_rms 是默认，L2 是重参数化，none 不解决帧；共模不能靠 norm 层修（DEV；仅代数与既有证据，无新训练）。** 三个候选都可写成 $N(x)=x\,g(\|x\|)$：`scalar_rms` 取 $g=\gamma/\mathrm{rms}(x)$（输出范数 $\gamma\sqrt d$）、`l2`/`scalar_scale_norm` 取 $g=\gamma'/\|x\|$（输出范数 $\gamma'$）、`none + residual scalar` 取 $g=s$（输出范数不固定）。前两者同族：令 $\gamma'=\gamma\sqrt d$、$\epsilon'=d\epsilon$ 时 **L2+标量 gain 与 RMS 逐位相同**；因此 L2 只有在“故意固定单位范数”的读出头上才是独立选择，在残差主干里不是新机制。三者雅可比分别为 $\frac{\gamma}{\|x\|}(I-\hat x\hat x^\top)$（秩 $d-1$，径向零方向）与 $sI$（满秩）；RMS/L2 的分支输出比 L2 大 $\sqrt d$ 倍（同 $s_0$ 下），L2 不补偿 gain 就等于把每个 block 的有效贡献压低 $\sqrt d$。**共模方面三者都没有帮助**：RMS/L2 只归一度量、保留均值；none 连尺度都不约束。唯一去均值的 LayerNorm 正是破坏 $O(d)$ 协变的来源（$\mathrm{LN}(xR)\neq\mathrm{LN}(x)R$，除非 $R$ 是置换）。

**共模仍是主导能量。** P0/几何读数里 `mshare=‖μ‖²/E‖z‖²` 为 **.96–.99**（四/六臂），即均值占能量约 97%；这与 C1（共模抬高余弦）、C6/C7（错中心/滞后中心保留共模）一致。所以“余弦高/identity 高”在很多臂里首先是共模，不是配对内容。现有处理是**损失侧中心化 + 同空间运行均值**：`token_center_anchor`（逐序列去均值）、`cone_z_mean_*`（专用掩码均值，$\alpha=1$ 每 step 提交）、C42/C43 的残差均值；它们的边界是**估计与滞后**（C7），不是协变性——只要均值与受约束向量同空间、同帧、同步更新，去均值是帧协变的（$\mu\mapsto\mu R$、$xR-\mu R=(x-\mu)R$）。`cone_fix_t15` 的 $\alpha=.1$ 在 ~20 步后自废就是滞后导致的；$\alpha=1$ 只是“当前 step 的 4 样本均值”，仍有 $1/(Bg)$ 自权重与噪声，不是总体均值。

**可选的帧协变共模抑制（未实现，需推导+Lean+实验）。** (i) **全中心化**：$x-\mu$，$\mu$ 为同空间运行均值；最强，但会去掉共享语义的均值分量（C391 的均值目标失败说明均值本身不携带可对齐的配对残差，但也说明不能用它当唯一目标）。(ii) **均值方向陷波**：$x-(\langle x,\hat\mu\rangle)\hat\mu$，只去掉主导共模方向、保留其余共享方向；$\hat\mu$ 随数据旋转时帧协变，比全中心化温和，可作为新 norm/预处理候选。(iii) **逐序列中心化**：减去每个序列的 token 均值，去掉序列内共模，已有 `token_center_anchor`；权重 0.1 可能偏弱，但加大权重会碰秩/锚的联合门禁（历史上多次未过）。(iv) **白化/CCA**：去均值且重加权，但 §9g 证明白化放大私有方向、压掉共享结构，且需谱地板，不推荐作为共模修复。

**更换实验的入口（若未来需要）。** 只改 `core_norm_kind`：`layernorm`（现状/对照，去均值但非协变）、`scalar_rms`（默认候选，已 100 步正结果）、`l2`（gain 初始化 $\sqrt d$ 才与 RMS 公平，预期等价、信息量低）、`none`（不是帧方案，是稳定性议程，需独立预注册与初始化/lr 重标定）。统一读数：clean Procrustes/CCA256/实例 top1、PR/d、`mshare`、`cone_text`（仅诊断）、B=1 与步时；**不得只用 identity/余弦判共模或对齐**。边界：以上是代数与既有读数，L2/none 无新训练证据；`mshare` 是均值能量占比，不是完整共模分解；单 seed/100 步不构成收敛结论。

**均值方向陷波：只读审计阴性（2026-12-15）。** 四个归档臂 + C391 的 fit4096→eval1024 上，`mshare` 为 **.92–.97**（C391 image .61/text .90），但中心化配对余弦仅 **.003–.096**；用 fit 行估 $\mu/\hat\mu$ 后，`center` 与 `notch_mean` 的 clean 读数（Procrustes、CCA256、`cone_text`、实例）与 `raw` **逐位相同**（差 ≤.002），因为所有 clean 读数内部已减均值；`pc2/pc4` 把 `mshare` 降到 .001–.009，读数仍持平。⇒ 陷波只多去掉“沿均值方向的逐样本方差”，该方差可忽略；**它不是新机制**，共模风险在未中心化的损失/优化与统计口径，而不在 clean 读数。证据：`experiments/2026-12-15_common-mode-notch-audit/README.md`、`raw/audit.json`。

<a id="sec-2.2.119.7"></a>
**2.2.119.7 冻结共享读出对相对帧的定帧力：可训练/冻结的分界与度量谱的速率作用（DEV；Lean `GaugeFreedom.trainable_shared_absorbs` / `scalar_metric_common_rotation_invariant` 已过；数值曲率探针 2026-12-15；实现 opt-in、默认关，未训练）。**

**问题与一处更正。** 早期草稿把「正交 $W_0$ ⇒ 零定帧力」当成结论，那是把**共同帧**与**相对帧**混为一谈。共同旋转（两模态同乘一个 $R$）不可观测，$M=cI$ 时它确实是损失的平坦方向；但定帧要定的是**相对**旋转（只转一侧），这个方向对任何冻结可逆 $W_0$ 都有力。下面把两件事分开。

**形式。** 记文本侧潜在 $b$（其帧取为参照），图像侧 $a=Rb$，$R\in O(d)$ 为相对帧。冻结读出 $W_0$ 的配对 Mahalanobis 余弦
$$\ell(R)=\cos_M(Rb,b)=\frac{b^\top R^\top Mb}{\sqrt{b^\top R^\top MRb}\sqrt{b^\top Mb}},\qquad M=W_0^\top W_0\succ0 .$$
$R=I$ 是全局最大点（$\ell=1$）。取 $R=e^{\theta\Omega}$（$\Omega^\top=-\Omega$）展开：
$$\ell=1-\frac{\theta^2}{2}C_M(\Omega;b)+O(\theta^3),\qquad
C_M(\Omega;b)=\frac{(\Omega b)^\top M(\Omega b)-\tfrac12 b^\top[M,\Omega^2]b}{b^\top Mb}-\frac{(b^\top[M,\Omega]b)^2}{(b^\top Mb)^2}.$$
一阶项恒为零（$R=I$ 是最大点），**二阶曲率 $C_M$ 决定该模式的收敛速率**。

**C1（冻结端有力，与 $M$ 是否正交无关；Lean `scalar_metric_common_rotation_invariant`）。** $M=I$ 时 $C=\|\Omega b\|^2/\|b\|^2>0$：正交读出不是「零力」，而是**普通配对余弦**（M2），对相对帧有力、且各模式速率相同。$M=cI$ 只让损失对**共同**旋转不变——这是不可观测的全局规范，不能当作定帧力。(10r) 的「正交 $W_0$ 对帧零信号」应读作「正交 $W_0$ 不改变已有损失」，不是「没有力」。

**C2（可训练端零力；Lean `trainable_shared_absorbs`）。** $W$ 可训练时取 $W'=WR^{-1}$ 逐位复现 ⇒ 相对帧方向严格平坦。**冻结是必要前提**，这也是 GAUGE1 真机 Δ $+.0037\ [-.0012,+.0087]$ 的解释。

**C3（度量谱只改速率，不改固定点集合）。** 固定点集合始终是 $\{R:Rb\propto b\ \forall b\}=\{\pm I\}$，与 $M$ 无关；$M$ 只改 $C_M$ 在各模式上的分布。$d=32$、$b\sim N(0,I)$、$\theta=.05$ 的数值曲率谱（一次性探针，`/tmp/curv_only.py`）：

| $M$ | 曲率均值 | 最小 | 最大 | max/min |
|---|---:|---:|---:|---:|
| $I$（正交/无读出） | .0625 | .0492 | .0720 | 1.46 |
| diag，$\kappa=10$ | .0638 | .0181 | .1408 | 7.79 |
| diag，$\kappa=100$ | .0663 | .0035 | .2198 | 62.4 |
| 随机高斯 $W_0$（近正交） | .0639 | .0384 | .1066 | 2.77 |

正交端速率近似均匀（1.46 是有限样本噪声级）；非正交度量把模式速率拉开 8–60 倍，慢模式按 $1/C$ 滞后。**这是「哪些方向快、哪些慢」的旋钮，不是「有力/无力」的开关。**

**C4（与 M2 的关系）。** $\kappa=1$ 的冻结端就是 identity 头 + 配对余弦，即已有的 M2；$\kappa>1$ 只是给 M2 换一个固定度量。因此它不是新的定帧机制，而是**M2 的度量重加权**，风险谱系与 M2 相同（克隆/塌缩），收益只能来自「度量把资源集中到内容方向、而不是共模方向」。

**C5（度量陷波：中性，不是内容修复）。** 曾假设「把 $\hat\mu$ 压到小特征值的固定度量 = 无滞后的读出端陷波」能改善内容读数。合成探针（$d=32$、$k=8$ 共享内容、$\|\mu\|=3$、噪声 .05、只训图像侧线性 $Q$、300 步）在修正 ridge 口径（必须在**变换后**的 train 行上拟合）后显示：$Q=I$、$\kappa=1$、$\kappa=10$ 随机/陷波/$\mu$-最大五种情形的共享内容 $R^2$ **全部 .9975**（线性 $Q$ 不破坏线性可解码性），余弦从 .980/.954 抬到 .997/.991 且四种度量几乎相同 ⇒ **度量重加权在本设置下中性**：不改善也不破坏内容，只改速率（C3）。**更正**：早前 "$R^2$ .9975→.83" 是 ridge 在未变换 train 上拟合、却在变换后 test 上评估的口径错误，已作废。报告：[experiments/2026-12-15_frozen-readout-metric-toy](../experiments/2026-12-15_frozen-readout-metric-toy/README.md)。

**实现（opt-in、默认关）。** `sample_contrast_freeze_head=True` 要求 `sample_contrast_shared=True`、`head_kind=linear`、`proj_dim=dim`；构造时按 $\kappa$ 取 $\lambda$ 对数等距于 $[1/\sqrt\kappa,\sqrt\kappa]$ 的 $W_0=U\mathrm{diag}(\sqrt\lambda)V^\top$，随后 `requires_grad_(False)`；启动只校验 rank $=d$（$\kappa=1$ 保留为 M2 对照）。谱展布决定速率分布，不作 fail-closed 门禁。

**预注册门禁。** G0 机械：rank $=d$、$W_0$ 无梯度而编码器有梯度、loss 有限；G1 速率：identity 读数抬向同 ckpt 的 Procrustes；G2 不退化：探针/kNN/PR/d/`text_self` 相对对照臂；G3 健康：EXIT=0、无 NaN、步时 ≤1.3×。**判阳性需 G1 与 G2 同时通过**。

**边界（诚实）。** (1) 曲率是局部二阶量，不证全局收敛速度或 100 步可达；(2) 曲率表是 $d=32$、$b\sim N(0,I)$ 的一次性探针，真实 Z 的协方差与批噪声未覆盖；(3) 冻结 $W_0$ 不参与训练，但队列分布仍影响 $B=1$；(4) 不涉及语义可读性与 grounding。

<a id="sec-2.2.119.8"></a>
**2.2.119.8 子空间限制读出：只在共享子空间上定帧（DEV；Lean `GaugeFreedom.projection_readout_pins_on_subspace` 已过；合成探针 2026-12-15，含一次 ridge 口径更正；未实现训练臂）。**

**动机。** §2.2.119.7 的结论是冻结度量端对相对帧有力，但全空间配对余弦会以有效秩为代价（下表 $r=d$ 的 PR 从 15.79 砍到 7.99）。§2.2.119 推论 (iii) 早已指出「配对 identity 只在共享部分上有意义」。本段把这个约束形式化：只在**共享子空间** $S$（$\dim S=r$，$P$ 为到 $S$ 的正交投影）上比较两模态。

**形式。** 读出损失
$$\mathcal L_S=1-\cos(Pz_i,\,Pz_t),\qquad P^\top=P,\ P^2=P,\ \operatorname{rank}P=r .$$
相对帧 $R$ 下 $Pz_i\mapsto PRz_i$。

**S1（子空间内定帧；Lean `projection_readout_pins_on_subspace`）。** 若 $PRP=P$，则对一切 $v\in\operatorname{range}P$ 有 $P(Rv)=v$：$S$ 内相对旋转被压成恒等。残余自由是 $S^\bot$ 内部旋转与 $S^\bot\to S$ 的混合块，即规范只被定住 $r$ 维。

**S2（私有方向结构上不受该项约束）。** $\mathcal L_S$ 只通过 $Pz$ 依赖 $Z$，故 $S^\bot$ 分量对该项梯度为零；$S^\bot$ 里的私有内容不会被这一项直接改写（仍可经共享主干间接受影响）。

**S3（退化端点）。** $r=d$ 退化为全空间配对余弦（M2）；$r=0$ 为精确零旁路。$r$ 同时是定帧秩与内容保护范围。

**合成探针（$d=32$、共享 8 维 / 图像私有 8 维 / 文本私有 8 维、$\|\mu\|=3$、噪声 .05、只训图像侧线性 $Q$、300 步 Adam；$R^2$ 在**变换后**的 train 行上拟合、test 行上评估）。**

| 变体 | 共享 $R^2$ | 私有 $R^2$ | raw cos | centered cos | PR | **子空间内 ctrS** |
|---|---:|---:|---:|---:|---:|---:|
| baseline（$Q=I$） | .9974 | .9975 | .6698 | .4703 | 15.79 | .4703 |
| 全空间 $r=32$（M2） | .9974 | .8913 | .8230 | .6912 | **7.99** | .6912 |
| 共享 $r=8$ | .9974 | **.9975** | .6578 | .4468 | **15.35** | **.9971** |
| 共享 $r=4$ | .9974 | **.9975** | .6661 | .4603 | 15.37 | .9960 |
| 随机 $r=8$（私有维） | .9974 | .9819 | .5417 | .5646 | **5.05** | **.0055** |
| 共享 $r=8$ + 中心化 | .9974 | .9975 | .6518 | .4375 | 15.15 | .9971 |
| 全空间 + 中心化 | .9974 | .9170 | .4491 | .6910 | 8.01 | .6910 |

**判读。** (1) 共享子空间把**子空间内**对齐拉满（ctrS .470→**.997**），同时私有内容 $R^2$ 保持 .9975、有效秩保持 15.35——S2 在数值上成立。(2) 全空间配对余弦只到 ctrS .691，并把 PR 砍到 7.99：对齐信号被私有/共模稀释，且以秩塌缩为代价。(3) 随机子空间不落在共享内容上 ⇒ ctrS .0055、PR 5.05：投影落在哪就在哪改写。(4) 中心化对子空间版没有额外增益（.9971 相同），因为子空间版已把目标限制在共享维。(5) **口径更正**：早前报告「共享 $R^2$ .9974→.91、私有 −7.27」是 ridge 在未变换 train 上拟合的错误，已作废；线性可解码性在修正后全部保持，真正的健康指标是 **PR 与 ctrS**。

**结论与下一步（$r<d$ 冻结头已实现、未训练）。** 子空间限制既是结构护栏（保住 $S^\bot$ 私有内容与秩），也是**充分的对齐载体**（ctrS→.997）。实现已落地：`sample_contrast_freeze_head` 允许 `proj_dim<=dim`，`init_log_spectrum_` 支持 $[r,d]$（$\kappa=1$ 为随机 r-子空间，$\kappa>1$ 为可控谱），构造后冻结并校验 rank$=r$；tiny 冒烟 6 项过（形状 $[r,d]$、rank$=r$、无梯度、投影 $[B,r]$、loss 有限、编码器有梯度）。**下一步**：把 $S$ 从随机子空间换成**语义子空间**——冻结教师锚行空间或 top-$r$ PCA，并在远程短训前先做零拟合 ctrS 读数。

**真实特征零拟合预检（p0h/pooled 归档，2026-12-15）。** 在 `feats_bank.pt`（fit 4096）与 `feats_p0h_e1024.pt`（eval 1024）上，用 fit 行联合 PCA 取 $S=\mathrm{top}\text{-}r$，eval 行算中心化配对余弦：identity 为 r=16 .1111、32 .1227、64 .1214、128 .1208、166 .1270、**256 .1366**；子空间内 Procrustes 后为 −.0057/+.0033/+.0184/+.0090/+.0403/−.0341。即**限制到低秩子空间并不抬高逐样本读数**，且子空间内最优旋转后仍≈0——实例级缺口是内容而不是帧（与 §2.2.119 (8) 的 oracle 逐样本余弦 .118 一致）。因此子空间读出的可宣称收益只有 (a) 保住 $S^\bot$ 的私有内容与有效秩、(b) 可能在词级 AP 上减少稀释；**不能**当作实例对齐或 identity 抬升的证据。脚本：`experiments/2026-12-15_frozen-readout-metric-toy/scripts/ctrS_real.py`。

**真实特征零拟合预检（p0h/pooled 归档，2026-12-15）。** 在 `feats_bank.pt`（fit 4096）与 `feats_p0h_e1024.pt`（eval 1024）上，用 fit 行联合 PCA 取 $S=\mathrm{top}\text{-}r$，eval 行算中心化配对余弦：identity 为 r=16 .1111、32 .1227、64 .1214、128 .1208、166 .1270、**256 .1366**；子空间内 Procrustes 后为 −.0057/+.0033/+.0184/+.0090/+.0403/−.0341。即**限制到低秩子空间并不抬高逐样本读数**，且子空间内最优旋转后仍≈0——实例级缺口是内容而不是帧（与 §2.2.119 (8) 的 oracle 逐样本余弦 .118 一致）。因此子空间读出的可宣称收益只有 (a) 保住 $S^\bot$ 的私有内容与有效秩、(b) 可能在词级 AP 上减少稀释；**不能**当作实例对齐或 identity 抬升的证据。脚本：`experiments/2026-12-15_frozen-readout-metric-toy/scripts/ctrS_real.py`。

**配对检索零拟合（同批特征、无标签）。** eval 1024 行的 i2t MRR / top1：r=16 .00763/0、32 .00663/0、64 .00664/0、128 .00728/0、166 .00780/.00098、256 .00707/0；子空间内 Procrustes 后 .0062–.0090、top1 ≤.0029。子空间限制对实例检索也**中性**（全部≈chance，与 §2.2.125 的实例缺口一致），不能据此宣称对齐收益。

**综合判据：规范条件是必要不充分。** (i) 部分定帧（rank $r<d$）留下 $d-r$ 维未定，而词级 identity AP 由缺失方向主导（上表 $r=16/166$ 的 identity 都是 .034–.038，与 $r=256$ 相同）⇒ 词锚（166）与子空间（$r<d$）都不能闭合间隙；(ii) 冻结是必要条件（命题 A′）；(iii) 满足「满秩 + 冻结 + 非自体目标」的逐 token 教师锚是现成反例：它在 100–1600 步 holdout 只有 0–2%（§2.2.29 已归档负结果）。⇒ **规范条件只是必要条件**：三条都满足仍可能不产生可迁移对齐，剩余缺口是内容/任务而不是帧（与 §2.2.119 (8)、§2.2.125、§2.2.143 一致）。因此本方向不应再以「找更强的定帧资源」为路线；子空间/度量端只保留 PR 与私有内容护栏的工程价值。

**预注册臂（等主机空闲）。** C387 pooled 配方 + `--sample-contrast-weight 0.1 --sample-contrast-shared 1 --sample-contrast-head-kind linear --sample-contrast-proj-dim 166 --sample-contrast-freeze-head 1 --sample-contrast-head-condition 1`，$B=1/g=4$、seed42、100 步；对照为 GAUGE1 可训练共用端（已归档）与全空间 $r=256$。门禁：G0 rank=166/无梯度/编码器有梯度；G1 identity 抬向同 ckpt Procrustes；G2 PR/d、`text_self`、探针不退化；G3 健康。**不期待实例级提升**（零拟合已证），只检验「强配对压力下不塌 PR」。

**配对检索零拟合（同批特征、无标签）。** eval 1024 行的 i2t MRR / top1：r=16 .00763/0、32 .00663/0、64 .00664/0、128 .00728/0、166 .00780/.00098、256 .00707/0；子空间内 Procrustes 后 .0062–.0090、top1 ≤.0029。子空间限制对实例检索也**中性**（全部≈chance，与 §2.2.125 的实例缺口一致），不能据此宣称对齐收益。

**预注册臂（等主机空闲）。** C387 pooled 配方 + `--sample-contrast-weight 0.1 --sample-contrast-shared 1 --sample-contrast-head-kind linear --sample-contrast-proj-dim 166 --sample-contrast-freeze-head 1 --sample-contrast-head-condition 1`，$B=1/g=4$、seed42、100 步；对照为 GAUGE1 可训练共用端（已归档）与全空间 $r=256$。门禁：G0 rank=166/无梯度/编码器有梯度；G1 identity 抬向同 ckpt Procrustes；G2 PR/d、`text_self`、探针不退化；G3 健康。**不期待实例级提升**（零拟合已证），只检验「强配对压力下不塌 PR」。

**训练动态版探针（共享主干 MLP + 逐模态线性头 + 线性重建，600 步；配对余弦权重 $w=0.1/1/3$，$d=32$）。** 全空间：PR $6.12\to1.96/1.23/1.14$，ctrS .231/.301/.311；子空间 $r=8$：PR $5.38/4.75/6.58$，ctrS **.394/.442/.441**；shared $R^2$ 全部 $\ge.995$。⇒ 全空间配对余弦在任何权重下都把有效秩压到 ~1（能量被单一方向主导），子空间在**更高** ctrS 下保住 PR。**注意 PR 是能量口径**：$R^2$ 仍高说明内容在线性意义上存在但能量极小，因此 PR 与 $R^2$ 必须并报，不能单看一个。

**训练动态版探针（共享主干 MLP + 逐模态线性头 + 线性重建，600 步；配对余弦权重 $w=0.1/1/3$，$d=32$）。** 全空间：PR $6.12\to1.96/1.23/1.14$，ctrS .231/.301/.311；子空间 $r=8$：PR $5.38/4.75/6.58$，ctrS **.394/.442/.441**；shared $R^2$ 全部 $\ge.995$。⇒ 全空间配对余弦在任何权重下都把有效秩压到 ~1（能量被单一方向主导），子空间在**更高** ctrS 下保住 PR。**注意 PR 是能量口径**：$R^2$ 仍高说明内容在线性意义上存在但能量极小，因此 PR 与 $R^2$ 必须并报，不能单看一个。

**词级 AP（官方探针 `dev/cross_frame_split_probe.py`，窗口训练流 1024–4095，166 词词表，96 词过 min_positives；`--split half`）。** identity 随 $r$ 几乎不变：$r=16$ .0379、64 .0361、128 .0347、166 .0341、256 .0349；Procrustes 随 $r$ 单调下降：.0553/.0945/.1203/.1320/.1431（随机 $r$-子空间同型：.0387/.0320/.0333 与 .0563/.0904/.1253）。⇒ **帧间隙不在低秩子空间**：截断到 top-$r$ 把 Procrustes 上界削得比 identity 提升更快（$r=16$ 时间隙 .017，$r=256$ 时 .108）。子空间读出因此**不能**作为词级对齐修复，只能作 PR/私有内容的护栏。

**词级 AP（官方探针 `dev/cross_frame_split_probe.py`，窗口训练流 1024–4095，166 词词表，96 词过 min_positives；`--split half`）。** identity 随 $r$ 几乎不变：$r=16$ .0379、64 .0361、128 .0347、166 .0341、256 .0349；Procrustes 随 $r$ 单调下降：.0553/.0945/.1203/.1320/.1431（随机 $r$-子空间同型：.0387/.0320/.0333 与 .0563/.0904/.1253）。⇒ **帧间隙不在低秩子空间**：截断到 top-$r$ 把 Procrustes 上界削得比 identity 提升更快（$r=16$ 时间隙 .017，$r=256$ 时 .108）。子空间读出因此**不能**作为词级对齐修复，只能作 PR/私有内容的护栏。

**边界。** 合成、单 seed、线性 $Q$、全批；$S$ 由构造已知，真实系统里 $S$ 需教师锚或数据估计并报支撑秩与行预算；不覆盖 decoder 可消费性、语义正确性或 $B=1$ 队列统计；随机 $S$ 只是机械对照，不是语义对齐证据。

**p0h 单批审计（2026-12-15，B=4，step 50/100）。** 按“权重 × |⟨g_common, μ̂⟩|”排序，共模梯度主要来自 `psi_h_var`(txt)≈5.6e-5、`psi_h_cov`(txt)≈3.6e-5、`score_anchor`(txt)≈2.2e-5、`recon_txt`≈1.2e-5；`cross_img/cross_txt` 的 share≈0，`gram_anchor` 对齐但 |g|~1e-6。机制：`score_anchor_loss` 直接对未中心化 $z$ 取 $\mathrm{mean}((z+(1+\sigma^2)s)^2)$，docstring 自承“可只提供均值方向梯度”；PSCO var/cov 的 $C$ 是批内中心 Gram，但 `observe` 的 Chan 合并 $C=C_s+C_b+(n_sn_b/n)\delta\delta^\top$（$\delta=\mu_s-\mu_b$，历史侧 detach）使均匀平移当前 batch 改变跨组协方差 ⇒ 对当前 batch 均值敏感；`token_center_anchor`（w=.1、loss .42）对捕获 Z 的梯度≈1e-12，需核查 gate/detach；`jepa/cross_pred` 对捕获 Z 无梯度（未测到）。单批、未计 `contrib` 权重，结论待复验。证据：`experiments/2026-12-15_mean-gradient-projection/README.md`、`raw/mgp_p0h.json`。

**p0h v2 复验（B=8，step 50/80）。** 总损失梯度本身强对齐均值方向：step 50 `cos=+.936/share=.875`、step 80 `cos=+.894/share=.799`（投影 +4.7e-6/+4.3e-6）。逐项近似（权重未按 mscale 半折）：`recon_txt` −7.6e-6（cos −.37）对抗 `psi_h_var` +5.6e-6（+.90）、`psi_h_cov` −2.6e-6（−.89）、`score_anchor` +4.8e-6（+.96）；`psi_var` +1.0e-6。`jepa`/`cross_pred`/`cross_img`/`cross_txt` 的 common share ≤.002，**不是共模来源**；`jepa` 连第 2 次在线编码、`cross_pred` 连第 3 次，v1 的“无梯度”是捕获点错误。`token_center_anchor` 在全部 Z 捕获点与 predictor 输入上仍为零梯度（wproj≈1e-15），不是捕获点问题，而是该项在当前前向未连接到在线 Z，需专项核查 gate/detach/张量来源。证据：`experiments/2026-12-15_mean-gradient-projection/raw/mgp_p0h_s50.json`、`s80.json`。

**v3 更正（max-target）。** v2 的 total `cos=.936/.894` 是“首个非 None 目标”的选择偏差；在全部 Z/predictor 目标中取最大 $|g|$ 后，step 50/80 的 total `cos=.743/.660`、`share=.551/.435`、`proj=+1.79e-5/+1.76e-5`，净推力在文本侧。逐项近似：`psi_h_var` +5.2e-5、`psi_h_cov` −3.3e-5、`score_anchor` +2.2e-5、`psi_var` +1.0e-5、`recon_txt` −7.6e-6、`cross_txt` −2.5e-6；`jepa`/`cross_pred` share .006/.002；`token_center_anchor` 连接正常（debug：image/text 两项 `z.req=True`、loss .215/.521），但 $|g|\sim7e-12$：`loss=raw_l/raw_a` 的分母是 anchor 能量**求和**，梯度被 $1/raw_a$ 压缩；`shape=(1,64,1024)`、`z.req=False`、loss=0 的调用是 frontend anchor 的另一项。**后续更正（C8.6e）**：pooled 梯度小的根因是序列内居中的零和恒等式，而非 `raw_a` 尺度；逐序列比值均值在 B=1 与现式等价且同样对共同 offset 零导数，不作为共模修复实施。

**风险与边界。** (i) 换 attention 失去 SSM 已证的收缩/有界/多尺度记忆（§3.7.4 的 $\bar A=\exp(\Delta A)$ 定理不再覆盖新 block），也失去逐维下界；(ii) 标量 RMSNorm 去掉逐维 gain 会损失容量，量化需重调；(iii) 标量 EMA 只有单一记忆时标；(iv) block 类型变化 ⇒ 旧 ckpt 不兼容，preset 的 attention/SSM 混合比例属规模路线，需重训并重过 B=1/GPU/DDP 门禁；(v) PSCO 的夹层是独立机制（`make_contractive_a` 的 $a\in(\delta,1-\gamma)$，见 `model/psco.py` / `model/operator.py`），换 trunk 不碰其契约，但主干输出分布变化后其不动点与 token 统计需单独复核；(vi) 帧仍不注入信息，P0 的 clean 实例上限 .011–.028 仍适用。

**（7b）实现口径陷阱（2026-12-15 预检实测）。** cone 的 $\hat z$ 必须固定在 **masked-mean pooled Z**，与 §2.2.119 的间隙证据、eval 导出的 `image_final_mean/text_final_mean` 和混合反事实同空间。首轮实现误用 `sample_pooled`：`init-from` 的 p0h ckpt 是 `sample_pool_kind=mean`、没有 `sample_pool.*`，新 preset 却构造了未训练的 attention pool；其图文余弦主要是共模，3 步内 hinge 从 .051 变为 0，造成“锥已满足”的假象。该预检臂不得作为机制证据。此问题与 M̄ 是否正确提交是两件事：先核对读出空间，再讨论均值与 τ。

**（8）oracle 余弦可行性预检（2026-12-15，只读，非上界定理）。** 在 p0h train4096→独立 eval512 与 pooled43 fit4096→eval1024 上，用 fit 均值和配对交叉协方差估正交 Procrustes $R$，再计算中心化逐样本余弦。identity 的 heldout 均值仅 .009/.027；oracle $R$ 后也只有 **.118/.117**，中位数 .112/.111，p90 .343/.290，$\ge.5$ 的行占 **.031/.010**，$\ge.7$ 为 **0/0**（p0h 换逐行归一化后求 Procrustes，heldout 均值 .114，结论不变）。因此：**(a)** 全局正交帧可以显著改变词 AP（§1），却不意味着逐样本残差方向重合；词帧收益主要来自类/共享语义方向，不能当作实例残差已对齐。**(b)** $\tau=.7\text{–}.8$ 不是“只修复旋转”的可达阈值；在当前固定 Z 上要求它会同时要求改变信息内容/表示，且可能诱发容量损失。**(c)** 该结果**不否定** $\tau=.5$ 的施力/engagement 测试，也不是任意非线性训练或联合优化的不可达上界；它只否定把高 $\tau$ 的满足解释成“纯定帧”。按冻结锚 166 行空间投影后，p0h oracle heldout 均值仅 .121、$\ge.5$ 行占 .031，未显示简单子空间限制就能消除该内容缺口。原始数据：`experiments/2026-12-14_cone-text-frame-100/raw/probe/oracle_frame_cosine_p0h_pooled43.json`。

**(9) 集合值词锥的零拟合读数（2026-12-15，只读，无训练臂）。** 上面 (1)–(8) 全部是**配对级**的量。用户给的目标更强的形式是「文本『红色』对应图像 Z 里的一组坐标」：文本模态自己为词 $w$ 指的方向，就是图像里该词区域的方向，**不需要再拟合任何头**。读数（`dev/cross_frame_split_probe.py --concept-cone`）：只用 fit 行文本特征算 $\hat u_w^T$（`diff`：$\mathrm{mean}_{w\in}-\mathrm{mean}_{w\notin}$；`proto`：含该词各行单位方向均值再归一化），在 eval 行图像上零拟合读 $\cos(\hat z_i,\hat u_w^T)$ 的词 AP；null 用**别的词**的方向（`swap`），并在 Procrustes 帧后重算（`pr-swap`）——没有这一列就无法区分「帧对上」与「共模在旋转后更好读」。原始数据：`experiments/2026-12-14_concept-cone-zeroshot/`。

| 特征（$d=256$，85 词、chance .030） | `cone_text` | `swap` | `cone_procrustes` | `pr-swap` | 同模态 `cone_image` |
|---|---:|---:|---:|---:|---:|
| `stage1`（init） | .0394 | .0381 | .0968 | .0514 | .1471 |
| `pooled43`（C387 300 步 + 跨模态 CE） | .0649 | .0445 | .1239 | .0567 | .1698 |

三条读数：**(i)** init 上跨模态零拟合方向等于 null（1.03×），`pooled43` 上是真信号（1.46×）⇒ 训练**创造出**了少量「文本词方向≈图像词方向」，但幅度很小；**(ii)** oracle 全局正交帧把它抬到 2.2× null，即帧解释了到同模态零拟合上界缺口的 **56%**，**不是 88%**——词级零拟合口径下「几乎全是帧」不成立；**(iii)** `proto` 与 `diff`、`contrastive`（减其余词均分）与绝对式读数相同 ⇒ 换方向估计或换决策规则都不是瓶颈，瓶颈是方向质量本身。

**(L1) 锥 = 相对预算（Lean `cone_relative_budget`）。** $\cos(\hat z,\hat w)\ge\tau\iff\|\hat z_\perp\|^2\le(1/\tau^2-1)\|\hat z_\parallel\|^2$。$\tau=.5$ 允许正交分量达平行分量的 $\sqrt3$ 倍：锥在**相对**意义上很松，但一旦满足，再压私有细节无收益，而整体放大平行分量**同样**满足它——这是「共享分量膨胀可以伪装对齐」的代数根源，也说明绝对阈值可分性的问题不是实现细节。

**(L2) 集合口径的放大是每词常数（Lean `proto_unit_norm_le` / `proto_inner_amplification`）。** 令 $e_j$ 为含 $w$ 的各 caption 配对单位方向、$u=\frac1n\sum_j e_j$，则 $\|u\|\le1$ 且 $\cos(z,\hat u)=\frac{1}{\|u\|}\mathrm{mean}_j\cos(z,e_j)$。**关键边界**：该因子与 $z$ 无关，故对词内排序/AP **严格无影响**（实测 `proto`≈`diff`）；它的作用全在**阈值**上——要求 $\cos(z,\hat u)\ge\tau$ 恰好等价于要求**该词的配对平均余弦** $\mathrm{mean}_j\cos(z,e_j)\ge\tau\|u_w\|$。因 $\|u_w\|\le1$，**同一 $\tau$ 下词级锥严格弱于配对级锥**，这正是「一个词对应一个区域、不与每条 caption 逐点相等」的代数形式；反过来要让词级与配对级等强需 $\tau_w=\tau_{\rm pair}/\|u_w\|$，实测 $\|u_{\rm proto}\|=.24$（`pooled43`）$.34$（100 步各臂）⇒ 配对级 $\tau=.5$ 对应词级 $\tau\approx1.5$–$2.1>1$，**不可行**：词级锥的可达强度上界由集中度决定，不可能等价于配对 identity。跨词 scale-free 的做法是把 hinge 作用在配对平均值 $\mathrm{mean}_j\cos(z,e_j)$ 上，或用 $\tau_w=\tau/\|u_w\|$ 把读数统一回配对口径再比较。

**(L3) 绝对阈值不可分（实测）。** `pooled43` 上正例 $\cos$ 均值 .142、负例均值 −.003 但 **p90 .443** ⇒ 任何单一绝对阈值都无法既覆盖多数正例又排除多数负例（绝对尺度被与词无关的共性分量主导，是 §2.2.119.1「未中心化配对 cos .85 vs identity .04」在词级的重演）。

**(L4) 剩余缺口的来源分解（实测）。** **(a) 无监督 nuisance 子空间阴性**：把 $\hat u_w^T$ 投到 fit 文本残差 top-$k$ 主方向补空间后读数（$k=1,4,16,64,128$，null 同投影）为 .066/.062/.055/.044/.039（`pooled43`，$k=0$ 为 .065）⇒ 缺口**不是**文本侧低秩共模/句法子空间，这条便宜路线关闭。**(b) 逐词样本量**：每词 fit 正例数 $n_w$（9/49/621）与逐词 AP 的 Spearman $\rho=+.82$（`pooled43`）/$+.77$（`stage1`），而**同模态−跨模态缺口与 $n_w$ 无关**（$\rho=-.10/+.05$）⇒ 绝对水平被每词上下文数主导（方向估计噪声 $\sim1/\sqrt{n_w}$，支持「训练数据设计」路线），但相对缺口不是估计噪声，是两种模态对词方向的定义差异。

**（9b）只用词存在性拟合全局帧：同词表高、留出词塌。** 若「对齐两模态各自的词原型就够了」，那么只用 (image, word-set) 监督（不要逐样本完整配对）拟合的全局正交帧 $R=\mathrm{polar}(U_I^\top U_T)$ 应当复现配对 Procrustes 的读数。实测（85 词，`fit4096→eval1024`，`dev/cross_frame_split_probe.py --proto-frame`，原始数据 `raw/proto_frame.json`）：拟合词 = 读数字时 AP **.2131**（`pooled43`）/ .1947（`stage1`），确实高于配对 Procrustes（.1884/.1777）；但**留出词**（43 拟合 / 42 读数，两向平均）只有 **.1012** / .0890，远低于配对 Procrustes；拟合残差 $\|U_IR-U_T\|/\|U_T\|$ 仍有 .78–.80；容量列（新帧内重拟合图像头）等于原值 .2809/.2760（正交变换不损容量，`proto_frame_sub` 只在 $\mathrm{span}(U_I)$ 上生效时为 .2774）。⇒ 词方向拟合的帧主要在**记住那 $C=85$ 个方向**，$C\ll d$ 使补空间不可辨识（与 §2.2.119 命题 C 同型）。**推论**：任何以「词原型/词方向」为目标的机制（如跨模态词原型对齐）在**同一词表**上的读数都能被记忆通过，门禁必须加**留出词**读数；同切分基线已实测（`pooled43` 的 `cone_text` 两半 .0592/.0708、`stage1` .0416/.0371、配对 Procrustes 两半 .1244/.1234），半切噪声约 ±.006。

**（9c）跨模态词原型对齐（WPA，已实现、默认关闭、CPU 冒烟与 B=1/恢复边界通过；未训练）。** 针对 (9)/(9b) 测出的「两模态对词方向的定义不同」：两模态各维护 EMA 词原型 $P^I_w,P^T_w$（含全局运行均值 $\bar m$），损失为**以对方模态原型为分类权重**的多正例 softmax
$$\mathcal L_I=-\frac{1}{|P(b)|}\sum_{w\in P(b)}\log\operatorname{softmax}_w\big(\cos(\hat z^I_b,\hat u^T_w)/\tau\big),\qquad \mathcal L_T\ \text{对称},$$
原型全部 detach、无新可训练参数、不用逐样本完整配对（只用词存在性）。三条性质：**(W1)** 一阶梯度 $\nabla_{z_b}\mathcal L_I\in\operatorname{span}\{\hat u^T_w:w\in\mathcal C_{\mathrm{ready}}\}+\operatorname{span}\{\hat z^I_b\}$——第一项是**全部就绪 logits 键**，不是只有本 batch 在场词；**注意第二项**，多正例 softmax 的权重和不为 0 故有沿样本自身方向的分量。因此保证的是「与这些方向正交的分量一阶不动」，不是「只在 caption 词子空间内更新」（初版漏了自身项，被冒烟 S3 抓出并数值验证残差 0）。**(W2)** 对同词集合内的样本置换严格不变。**(W3，2026-12-15 更正)** 全同向是**正损失零梯度驻点**，不是“可逃逸的非极小点”：原型同向时 logits 相同、损失 $\ln C>0$，且 softmax $p$ 与多正例目标 $q$ 总质量均为 1，所以 $\nabla_s\mathcal L=(\sum_kp_ku_k-\sum_{w\in P}q_wu_w)/\tau=0$，无论该共同方向是否为零；该代数恒等式已由 Lean `MultiPositiveConcept.common_prototype_gradient_zero` 验证（只假设 $\sum p=\sum q=1$）。分开且查询匹配时可到 $\approx0$（冒烟 S4：1.792 vs .021）；这支持使用跨词 softmax 而非逐词 hinge，但**不构成反完全/部分塌缩保证**。零残差的就绪词必须保留为零 logits 键并单报 collapsed 数，不能掩掉使损失静默为 0。**(W4)** 作用域是 rank$\le C$ 的词子空间（(9b)），其余 $d-C$ 个帧方向要靠配对/identity 资源。**实现**：`model/optin/word_prototype_align.py`（`WordPrototypeBank` + `word_prototype_loss` + `attach_word_prototype_bank`，bank 惰性挂到模型上以免污染旧 ckpt 的 state_dict）、`word_proto_weight_img/text/tau/momentum/min_count`（config + train CLI）、`losses.py` 四处接线（加权项/求和/未加权项/权重表）；`w=0` 时不创建 bank、日志不出现 `word_proto` 键（逐位旧行为）。**冒烟**：`experiments/2026-12-14_word-prototype-align-100/scripts/smoke_wpa.py`（S1 惰性；S2 EMA 收敛到中心化真值 .012；S3 梯度支撑残差 0；S4 塌缩界；S5 真实 `train.py` 2 步，`word_proto=0.402` vs `0.000`，无 NaN），`pytest tests` 987 passed / 1 skipped / 73 subtests。**边界**：EMA 是陈旧/有噪估计，$B=1$ 每步只覆盖少量词；首个 microbatch 无历史原型时损失为连接输入的精确 0、只登记，后续先用旧原型计算再更新（否则 B=1 当前行会被自身均值零中心），g=4 仍逐 microbatch 更新而非 step 末统一提交；bank 已在 resume 前挂载并验证保存/恢复，旧 ckpt 缺键时从空统计开始；日志 cos 已与 `cos/τ` 分开。一阶陈述不排除多步累积与二阶交互；验收必须用 (9b) 的**留出词**门禁和 pre-head PR。这里的“留出词”特指**未参与该次对齐损失/帧拟合的词**，不是训练全部词后在评测时按奇偶分组。2026-12-15 冻结 pooled43 线性模拟的口径校正：全部 85 词参与训练时 400/800 步 AP +.038/+.048；真正 even/odd 两折中，已见词 +.0465/+.0294，而未见词仅 **+.0121/+.0030**（低于 +.02），故旧“留出词也涨”作废。未见词的文本方向仍由 fit 行估计，不代表全新词表泛化；AP 点估计也未完成逐词 bootstrap。不主张替代定帧、实例身份或 decoder 可消费性，也不主张防止部分/完全塌缩。

**(9c-留出词口径，2026-12-15 实现)。** 留出词必须**同时**从 softmax 键与正例中移除（`--word-proto-holdout-groups` 按 lexicon `groups` 取下标写入 `word_proto_holdout`，bank 上以 `persistent=False` 的 `active_words` 生效）。只从正例里删、仍留在分母，会**主动把它们当负例压下去**，留出词读数的下降就不再是泛化失败而是口径错误。实现细节：掩码后 logits 含 $-\infty$，而 $-\infty\cdot0=\mathrm{NaN}$，所以正例归约必须先 `masked_fill(~keep,0)` 再求和（全活跃时与旧写法逐位相同，已数值核对）；原型更新不受掩码影响，留出词仍被记录以便事后评估。

**（9d）方向性：缺口对称，优先对称臂。** 把两模态角色对调（图像词方向读文本）并各配同模态自读上界与打散词 null（`raw/cone_directionality.json`）：`pooled43` 正向 .0649 / null .0445 / 同模态 .1698，反向 .0579 / null .0455 / 同模态 .1335；`stage1` 正反向均 ≈null（.0394/.0395），同模态 .1471/.0822。⇒ (i) 缺口**基本对称**，不是某一侧把方向搞坏；(ii) 文本侧自读上界更低（.134 vs .170），可提升空间更大；(iii) 训练同时抬两侧（文本同模态 .082→.134）。因此 WPA 的**对称臂（两侧各 0.1）优先**，单向臂只作分解对照。**（2026-12-15 跑前推翻，见 (9g)：bank 是 `momentum**n` 的 EMA，100 步/166 词下每词仅 ~7 次观测，m=.99 时目标 93% 冻结，对称损失的动力学是两模态几何的「交换」而不是会合；首选改为图像作学生的非对称臂，G1 主读数改为查询→目标余弦。）**

**（9e）「一个词＝一个方向」的可分性上界：锥族在 pooled 级关闭。** 逐词 Mann–Whitney AUC：`stage1` **.514**（=随机）、`pooled43` **.594**；覆盖 90% 正例时，一个全局 τ 会放进 **80%/.89** 的负例，改用逐词 τ_w 也只降到 **.71/.80**（τ_w 变异系数 .93/.51 ⇒ 不该共用一个 τ，但改阈值不是瓶颈）。把词建成 k 个原型（**图像侧** fit 正例 k-means，读出取 `max_j cos`，k=1 即 `cone_image`）后 AP/AUC/泄漏三口径**单调变差**（`pooled43`：.1698/.788/.446 → k=8 的 .0917/.687/.591）⇒ 词的正例集**不是若干离散簇**，单方向已在该族里最优。**结论**：pooled 级「词=方向锥（含 k 原型、任意阈值规则）」作为分类器不成立，且这**不是**对齐问题——即使跨模态方向完全对齐，`cone_text` 的天花板也只到同模态的 **.17** 附近。因此 WPA 的 `+.02` 门限量级正确，不应期待 `.3`；真正的语义读出仍是线性头（`image_self` .281 / `text_self` .304），读的是功能而非方向。用户说的「一组坐标」更可能是**沿一个方向的区间/带宽**，不是多个方向。

**（9f）WPA 目标的冻结特征可行性（必要不充分；并附一条口径更正）。** 文本侧冻结、只优化图像侧线性映射 `A=I+Δ`（65k 参数、B=1、τ=.1、eval 行不进损失、词表奇偶对半）：400 步 eval 词 AP **.0649→.1025**、800 步 **.1125（+.0476）**、AUC .594→**.729**、两半词 Δ +.0608/+ .0342、`proto_pair_cos` ≈0→.296。**同 Frobenius 范数的随机映射对照**：AP **.063**（≈基线）、`self_ap` **.2809**（不变）。三条推论：**(i)** 目标良定且泛化到留出词，且增益**不是任意扰动**都能得到（随机对照为 0）；**(ii)** 与 (9b) 的 polar 帧（最小化 $\|U_IR-U_T\|_F$，留出词 .213→.101）对照 ⇒ **目标函数比映射族更关键**：优化 softmax 读出会泛化，拟合方向 L2 残差会记忆；**(iii)** `proto_pair_cos` 只到 .30 而 AP 已显著上升 ⇒ 收益不要求原型先对齐到 1，G1 门限不必抬高。**口径更正（我自己上一版写错）**：`eval_self_ap` 是**重拟合**图像头的读数，而**任何可逆线性映射都使它不变**（随机对照同样 .2809）⇒ 它只能检测秩/信息损失，**不能**用来论证“映射友好地保持容量”；真实容量代价只在拒绝重拟合（冻结头→测的是帧漂移）、秩下降或非可逆操作（锥的“混向文本”替换）时出现。**边界**：冻结特征上的线性映射比训练 encoder 更受限，但也能利用 encoder 学不到的后验方向，且在同分布 fit 行上拟合 ⇒ 必要不充分，排除的是「目标不可优化」与「任意扰动都涨」，不保证 0.3B 一定涨。**真留出词（2026-12-15 补）**：训练限制在一半词、读另一半没训练过的词时，增益只有 **+.0121/+ .0030**（偶数训练→奇数读数 .0708→.0829；奇数训练→偶数读数 .0592→.0622）⇒ WPA 学到的是**逐词对应**而非通用帧，不能主张对任意新词的跨模态对齐。**方向与剂量（2026-12-15 补）**：镜像模拟（冻结图像方向、只学文本侧）在 800 步给 +.037（两半 +.039/+.035），小于图像作学生的 +.048 ⇒ 首选图像作学生；步数截断显示**满权重** 50/100/200 步 = .0735/.0816/.0845（基线 .0649）⇒ 满剂量 100 步上限 ≈+.017、之后递减，故 w=.1 在 100 步里按一阶近似只有 ~+.002，第一臂改用 `wpa_w1`（w=1.0）。

**（9g）词身份只有 ~10% 残余；跨模态共享结构在高方差方向（2026-12-15，只读、本机；两条代数内核已 Lean 化）。** 三组测量（`pooled43`，`fit4096→eval1024`，协议同 `cone_text`；本地复现 α=0 精确得到 .0649/.0445/.1698/.1335，确认口径一致）：

**(i) 共模主导 ⇒ WPA 必须去中心。** 词原型的原始两两平均 $|\cos|$ 为 **.985（图像）/.993（文本）**；减全局样本均值后降到 **.260/.161**（fit）、.218/.153（eval），残余/范数 = **.112/.080**（fit）、.110/.091（eval）。同词**跨模态**原型余弦仅 **.087(fit)/.091(eval)**，小于同模态内不同词的 $|\cos|$（.16–.26）⇒ 跨模态词身份在原型层面**基本不存在**，WPA 面对的是「从 0 建立」而不是「纠正已有对齐」。词原型矩阵（135 词）去中心后的有效秩 **7.3（图像）/25.1（文本）** ⇒ 均值原型只承载约 7 维图像词身份；而重拟合线性头能到 .281，说明信息在更多维里、只是均值估计器取不到（判别式 $ \text{mean}_{w\in}-\text{mean}_{w\notin}$ 与均值原型几乎同向：范数比 1.012、余弦逐位相同 ⇒ 换估计器无效）。

**(ii) 白化度量放大私有结构、压掉共享结构。** 按 $\Sigma^{-\alpha/2}$ 白化（两模态各自估）后重算零拟合读数：$\alpha:0\to1$ 时 `image_self` **.170→.283**、`text_self` **.134→.308**，而 `cone_text` **.0649→.0478**（仅文本侧白化 .0675，噪声量级；仅图像侧 .0492）。⇒ **模态私有的词结构在低方差方向，跨模态共享的词结构在高方差（共模附近）方向**。这同时解释两件事：只从 encoder 下手为何总失败（重建/预测奖励私有细节，越练私有维越强），以及 WPA 为何必须用**未白化**余弦。二轴标量版本已 Lean 化（`lean-math/LeanMath/Encoder/WhiteningMetricSuppression.lean`，命名空间 `WhiteningMetric`）：`whitened_ratio_eq`（白化后共享/私有比值 $=(s/p)(\sigma_p/\sigma_s)$）、`whitening_suppresses_shared`（$\sigma_p<\sigma_s$ 时严格变小）、`whitening_amplifies_shared`（$\sigma_s<\sigma_p$ 时严格变大）、`whitening_neutral`（$\sigma_p=\sigma_s$ 无变化）。**边界**：两轴、各向同性、方差已知、无估计噪声；真实是 $d=256$ 的谱且 $\Sigma$ 由有限样本估计，小特征值方向的估计误差会被白化放大——这也是不能反用「白化读数」推因果的原因。

**(iii) 不可辨识边界。** $n=135$ 词 $\ll d=256$ 时跨模态 CCA 前 12 维典型相关 **.95–.99**，打散词 null 也 **.88–.94** ⇒ CCA 谱与全矩阵「帧角」都不能当门禁（与并行会话的帧稳定性结论一致）；可用的弱正证据只有原型级 135 路检索 **.0593**（8× chance .0074；打散对照 .0149）。

**(iv) 对称臂的交换退化与剂量（跑前改臂的直接依据）。** `WordPrototypeBank.update` 为「首命中取块均值，之后 `proto ← m**n · proto + (1-m**n) · block`」；100 步 × g=4 = 400 个 microbatch、166 词、每条 caption 约 2–4 个视觉词 ⇒ **每词平均只被观测 ~7 次**，$m=.99$ 时初值权重 $m^{n}\approx.93$ ⇒ bank 几乎冻结在初始化几何（同词跨模态余弦 .087）。此时对称损失收缩的是 bank 之间的差：$a\leftarrow(1-\alpha)a+\alpha b$、$b\leftarrow(1-\alpha)b+\alpha a$（$\alpha=1-m$），不动点处 `cos(current image, current text)` 仍 ≈.087，即损失下降而当前对齐不变 ⇒ **对称臂在 100 步尺度上对机制几乎没有信息量**。该标量递推已 Lean 化（`lean-math/LeanMath/Encoder/WordPrototypeConsensus.lean`，命名空间 `WordPrototypeConsensus`）：`sum_conserved`（$a_n+b_n=a_0+b_0$）、`diff_closed_form`（$a_n-b_n=(2m-1)^n(a_0-b_0)$）、`diff_zero_of_eq`、`slow_contraction_default`（$m=99/100$ 时 7 次观测后差仍为 $ (49/50)^7$ 倍）与 `fast_contraction_09`（$m=9/10$ 时 7 次后 $<1/4$）。**边界**：标量、两方向、无查询/梯度/学习率、两侧观测数相等、块值恰等于对方 bank 值；真实 bank 每词观测数不等、块值是查询特征且查询在被优化 ⇒ 只证明「慢速目标下对称更新收缩的是 bank 之差」这一必要条件，不证明训练一定不对齐、也不证明会塌缩。因此跑前把首选臂改为**图像作学生的非对称臂**、剂量提到 **w=1.0**（依据见 (9f) 的步数截断），并把 G1 主读数从 `proto_pair_cos`（bank-bank、被冻结）换成**查询→目标余弦** `word_proto_cos_{image,text}_to_*_proto`；`proto_pair_cos` 降为辅助，另设 `stale_bank_signature`（query 涨而 bank-bank 不动 ⇒ 下一臂降 momentum 或改计数均值）。

**（9h）WPA 的低秩捷径：实测与候选秩守卫（DEV；未实现、未 Lean 化、不改默认）。** 首臂 `wpa_w1`（图像作学生、w=1.0、100 步、B=1/g=4）机制接通（查询→原型余弦 −.021→+.132、spread 1.02×、零塌缩词、无 NaN）但目标读数下降：`cone_text` .0649→.0531（Δ −.0118 [−.0200,−.0045]），135 路跨模态原型检索 .0593→**.0074（= chance）**，同时图像词原型 PR **7.31→3.28**、词身份残余占比 .112→**.0299**、同模态不同词 |cos| .260→.352，而 `image_self` .2809→.2608（正好压在下限 .2609）。**这不是 0.3B 特有**：同一目标在冻结特征上（只学一个线性映射）仍把 PR 6.10→4.61（100 步）→3.31（300 步），只是那里换取到 +.043 AP。⇒ **多正例 softmax 在 $C=166$、$\tau=.1$ 下把「让本词排更前」最省力的解法就是压掉互相混淆的方向**；真实 encoder 压得更快（100 步 7.3→3.3）且要同时满足重建/预测，代价转成读数下降。

*为什么可压*：logits 只通过 $\cos(\hat z,\hat u_w)=\langle z,u_w\rangle/(\|z\|\|u_w\|)$ 依赖 $z$，故 $z$ 在 $\operatorname{span}\{\hat u_w\}$ 的正交补上的分量只改变**尺度** $\|z_\perp\|/\|z_S\|$，不改变排序；当损失低于 $\ln C$ 时减小该尺度会降低损失，于是「压掉私有方向」在目标内是免费的（这也与 (W1) 的梯度支撑一致，但方向相反：W1 说私有方向一阶不动，这里说**整体缩小**私有范数一阶有收益）。**边界**：这是对「范数进入分母」的一阶陈述，不是「最优解必然降秩」的定理；稠密/稀疏、$\tau$、以及与其他损失的交互都会改变量级。

*候选守卫（未实现）*：在原型侧加 $\lambda\,\max(0,\rho^\star-\mathrm{PR}(\hat U))^2$，其中 $\mathrm{PR}(\hat U)=(\sum_k\lambda_k)^2/\sum_k\lambda_k^2$ 取自去中心原型 Gram 的特征值，$\rho^\star$ 取 init 的 PR 的固定比例（如 .8）。三条待证性质：**(a)** 该项在 $\mathrm{PR}\ge\rho^\star$ 时恒为 0（不改变已达标解的驻点）；**(b)** 其梯度只经原型进入 query，即 $\partial\,\mathrm{PR}/\partial z\in\operatorname{span}\{\hat u_w\}+\operatorname{span}\{\hat z\}$（不额外碰私有方向）；**(c)** 与对齐项同时下降时存在非平凡折中（不保证不互斥）。**Lean 义务（未完成）**：(a) 与 (b) 的支撑陈述必须先形式化，才允许实现；另外 PR 是粗统计量，可能被少数离群方向「刷高」，实现时必须同时报 `within_side_abs_cos` 与 collapsed 词数，不能只看 PR。**2026-12-15 07:5x 关闭更新**：在 W=50 窗口 PR 守卫下重跑 300 步（`wpa_g50_w1`）仍把 image PR/d 压到 .046、锚 AP −.016，且**留出词（未参与损失）−.044、活跃词持平** ⇒ 不是记忆/泛化问题，而是训练压力本身破坏留出语义；关闭 WPA 目标，详见 (10j)。

**（9i）跨模态共享子空间不低秩；闭式配对帧的读数（原记 .277，2026-12-15 更正为同模态口径，见段末）。** 在配对 fit 行上做追白化 CCA（`/tmp/shared_subspace_rank.py`），取 top-$k$ 左右奇异方向作低秩规范坐标，在 eval 行上量同一零拟合词读数（`pooled43`，fit4096→eval1024）：$k=4/8/16/32/64/128/256$ 对应 `cone_text` **.093/.131/.165/.208/.243/.269/.277**，平均典型相关 .590/.513/.430/.355/.279/.196/.111；参照 `identity` .0574、全秩 Procrustes .1884、`linear_ridge` .2040、同模态零拟合 .1698。两条结论：**(i)** 共享子空间**不**低秩——要到 .188 需 $k\approx24$–$32$，要到 .24 需 $k=64$，故 §2.2.55 ASV-D 的「低秩共享 + 私有残差」若按 $k\le16$ 实现会把上限压到 .13–.17，**低于**全秩结果，不应按低秩去实现；**(ii)** 信息在且**闭式**可解（.277 是留出 eval 行读数），而训练端所有尝试（paired contrast C19/C276/PC2、dense CE C49/C51/C52、锥、WPA、mp）都失败——差别在估计方式：闭式解用 4096 对一次解出 $d\times d$ 变换，梯度在 $B=1$、$g=4$、100 步下学不出同一变换。**候选机制（未实现、未 Lean 化）**：把「帧」从可训练参数改为**按 FIFO 样本闭式估计的缓冲**（最近 $N$ 对 pooled 的 Procrustes/CCA，每 $K$ 步解一次，存 non-trainable buffer；跨模态/词读数在 $z_iW$ 与 $z_t$ 上算，recon/JEPA 仍用原 Z）。三条待证：(a) 固定可逆/正交帧下余弦排序的不变性边界；(b) 帧陈旧误差（$W_t$ vs $W_{t-k}$）如何进入读数、是否有界；(c) 帧只作用于跨模态路径时重建/私有细节的一阶不变性。另须报「帧龄」与切换帧前后的读数跳变；FIFO 的有效 $N$ 不能超过实际可见配对数（$B=1$、100 步时约 400）。**（2026-12-15 口径更正：`/tmp/shared_subspace_rank.py` 里的 `.277` 是 CCA 坐标下的**同模态**读数——它的方向取自图像规范 fit 坐标、又读图像规范 eval 坐标；跨模态 CCA 读数是 **.2054**。见 (9j)。）**

**（9j）规范修正后重读：池化级词目标的 raw 增益是规范（gauge），不是内容（2026-12-15，只读、本机；G1–G5 已 Lean 化）。**

**动机与口径。** (9i) 的候选机制（把帧改成闭式缓冲）在写代码前必须先回答一个更基本的问题：**过去所有 100 步臂的 `cone_text` 上升，是内容增加，还是规范移动？** 因为 `cone_text` 是**原始坐标**下的跨模态零拟合读数，而两模态相差一个近 90° 的全局帧（各臂 `frame_angle` 88–90°、`frame_residual` .98–1.00），任何旋转都能改这一读数。本轮在 `dev/cross_frame_split_probe.py` 新增 `--cone-cca-k` / `--cone-cca-ridge` / `--cone-cca-null-seed`，在**同一 fit→eval 协议**下重读所有有 fit4096+eval1024 的归档臂（fit 行 1024–5119、eval 行 0–1023，**行不相交**；85 个读数词；岭 λ=10；CCA 白化相对岭 .1）。三档读数：

- `cone_text`：原始坐标（旧主读数）；
- `cone_procrustes`：**纯正交**帧（fit 行配对 Procrustes，`R = polar(XᵢᵀXₜ)`）；
- `cone_cca_k`：**规范 + 度量**帧（逐侧白化 `Σ^{-1/2}` 后取配对交叉协方差 top-$k$ 左右奇异方向，fit 行估计、eval 行套用）；
- 对照：`cone_cca_self_k`（**同模态**、同坐标同估计）、`cone_cca_reverse_k`（图像词方向读文本）、`cone_cca_null_k`（打散 fit 配对估旋转，白化不变）。

**基线 `pooled43`（fit4096→eval1024）：**

| 读数 | 值 | 说明 |
|---|---:|---|
| `cone_text` | .0649 | 原始坐标，旧主读数 |
| `cone_procrustes` | .1239 | 纯正交帧（1.9×） |
| `cone_cca_64 / 128 / 256` | .1923 / .2027 / **.2054** | 规范+度量帧（3.2×） |
| `cone_cca_self_256` | **.2771** | 同模态、同坐标同估计（天花板） |
| `cone_cca_reverse_256` | .1732 | 图像方向读文本（反向对角） |
| `cone_cca_null_256` | **.0379** | 打散配对估旋转 ≈ 词 null .0445 |
| `identity / procrustes / linear_ridge / image_self` | .0574 / .1884 / .2040 / .2809 | 旧三档（线性头口径） |

两条硬事实：**(i)** 规范+度量把跨模态从 .0649 抬到 .2054（3.2×），而打散配对的 null 在机会水平 ⇒ 这不是「任意白化旋转都能抬读数」的伪信号；**(ii)** `.2771` 是**同模态**读数，不是跨模态——它与 (9i) 的 `.277` 是同一个量（见下的口径更正）。

**(9i) 的口径更正。** `/tmp/shared_subspace_rank.py` 里 `xif_m = Ci @ U[:, :k]`（图像规范 fit 坐标）、`u = xif_m[pos].mean(0)`、`xie_m = (xie @ Wi) @ U[:, :k]`（图像规范 eval 坐标）⇒ 它的 `cone_text` 是**图像方向读图像特征**，即 `cone_cca_self_k`。跨模态要把方向换成 `Ct @ V[:, :k]`（文本规范 fit 坐标）。更正后：跨模态 CCA **.2054**、同模态 **.2771**，缺口 **.072**，而不是「已到同模态天花板」。(9i) 的「信息在、闭式可解」结论仍成立（.2054 vs raw .0649，null .0379），但**幅度**必须按 .2054 记；任何引用 .277 当作跨模态上界的判断都要撤回。

**同 step、同 seed 对照下的臂重读。** 正确对照不是 300 步/seed43 的 `pooled43`，而是同配方、同 init、同 seed42、同 100 步的 `cone_w0_s100_seed42`（C432 的 `semantic_cone_weight=0` 对照，cfg 已归档）。每臂都用自己的 fit4096 拟合帧，按词配对 bootstrap 4000 次：

| 臂 | `cone_text` | Δ raw vs 对照 | `cone_procrustes` | Δ procrustes | `cca_256` | Δ cca_256 |
|---|---:|---:|---:|---:|---:|---:|
| 对照 `cone_w0_s100` | .0421 | — | .1105 | — | .1968 | — |
| `pooled43`（300 步/seed43） | .0649 | +.0228 [+.008,+.045]* | .1239 | +.0134 [+.005,+.023]* | .2054 | +.0087 [−.001,+.018] |
| `bilateral`（300 步） | .0634 | +.0213 [+.007,+.043]* | .1235 | +.0130 [+.003,+.023]* | .2044 | +.0077 [−.003,+.017] |
| `cone_a1_t15` | .0628 | +.0208 [+.007,+.040]* | .0943 | **−.0162 [−.026,−.007]*** | .2020 | +.0052 [−.003,+.013] |
| `cone_a1_t15_300` | .0750 | +.0330 [+.018,+.054]* | .0942 | **−.0163 [−.029,−.005]*** | .2019 | +.0052 [−.005,+.015] |
| `cone_a1_t50` | .0647 | +.0226 [+.008,+.044]* | .0852 | **−.0253 [−.037,−.015]*** | .1993 | +.0026 [−.006,+.012] |
| `mp` | .0592 | +.0172 [+.005,+.036]* | .1013 | **−.0092 [−.017,−.002]*** | .2023 | +.0056 [−.001,+.013] |
| `wpa_w1` | .0531 | +.0111 [−.003,+.032] | .0905 | **−.0200 [−.033,−.009]*** | .2013 | +.0045 [−.005,+.014] |
| `wpa_w03` | .0553 | +.0133 [+.001,+.033]* | .1014 | −.0091 [−.019,+.000] | .1989 | +.0022 [−.004,+.008] |
| `cone_fix_t15` | .0441 | +.0021 [−.005,+.011] | .1052 | −.0053 [−.011,+.000] | .2008 | +.0040 [−.003,+.011] |
| `cone_fix_t15w10` | .0478 | +.0057 [−.002,+.016] | .1065 | −.0040 [−.012,+.003] | .2056 | +.0088 [−.001,+.019] |
| `cone_fix_t50` | .0565 | +.0145 [+.004,+.030]* | .1061 | −.0044 [−.013,+.004] | .2041 | +.0074 [+.000,+.015]* |
| `oldcenter` | .0449 | +.0029 [−.006,+.016] | .1044 | −.0061 [−.013,+.001] | .2027 | +.0060 [−.003,+.015] |

`*` = 95% CI 排除 0。**读法（`cone_procrustes` 与 `cca_256` 的符号结构跨参照稳健；raw 的符号随参照变，见第 5 点）**：

1. **raw 与 procrustes 反向**：`cone_a1_t15/t50/t15_300`、`mp`、`wpa_w1` 的 raw 读数显著高于同 step 对照（+.011–+.033），但**纯正交帧后的读数显著更低**（−.009 到 −.025）。同一臂、同一协议内两个读数的符号相反，不能用「参照步数」解释：它们是同一批特征上的两种帧修正。⇒ **这些机制的「增益」是把点云转得更靠近 identity 规范，而不是让文本词方向更可读；一旦允许拟合一个全局正交帧，它们比对照更差。**
2. **metric 修正后全部回到噪声**：所有臂的 Δ `cca_256` 都在 ±.009 内，只有 `cone_fix_t50` 的 CI 刚刚排除 0（+.0074 [+.000,+.015]），不足以单独宣称机制有效（单 seed、85 词、多臂比较未做多重校正）。
3. **300 步的普通训练反而同时抬 raw 与 procrustes**（`pooled43`/`bilateral` 的 Δprocrustes = +.013，CI 排除 0；cca +.008 ns）⇒ 「延长普通训练」能小幅改善帧修正后的几何，而词级机制没有跑赢它。
4. **词帧留出检验**（`--proto-frame`：用一半词的单位方向拟合 `R = polar(U_IᵀU_T)`，读另一半词，两向平均）：对照 .0895、`cone_a1_t15_300` .0978、`cone_a1_t15` .0881、`mp` .0863、`wpa_w1` .0907。⇒ 「机制只转动了词子空间、Procrustes 看不出来」这条辩护也不成立：**留出词**的词帧读数没有一致提升（差异 ≤.01，且切分只有 ~42 词）。
5. **换参照后只有符号结构不变**：若改用 300 步/seed43 的 `pooled43`，同一批臂的 Δ raw 变成 −.0021/+.0101*/−.0057/−.0118*（不再一致为正），而 Δ procrustes 仍是 −.0296*/−.0297*/−.0226*/−.0334*（全部显著为负）、Δ cca_256 仍是 −.0034/−.0035/−.0031/−.0042（全部 ns）。⇒ **「正交帧后更差、metric 帧后无差」跨参照稳健；raw 的符号随参照变**，这正是「raw 是规范量」的直接证据。**边界**：对照与各臂不保证同主机/同数据顺序（C432 已记录 westb/westc 的 p0h init SHA 曾不同），跨臂 CI 不含训练 seed/主机噪声；因此只主张符号结构的稳健性，不主张单臂 Δ 的精确值。

**残余缺口 .072 的分解（`pooled43`，同一 `cca` 坐标与估计）。** 按 fit 词频分层：

| fit 词频 n | 词数 | `cca_256` | `cca_self_256` | 缺口 |
|---|---:|---:|---:|---:|
| 9–29 | 23 | .0972 | .1986 | **.1014** |
| 30–112 | 43 | .2561 | .3235 | .0673 |
| 113–621 | 22 | .2071 | .2511 | **.0440** |

`corr(n, cone_text)=.63`、`corr(n, 缺口)=−.12` ⇒ 稀有词的缺口主要是方向估计噪声（$n=9$–$29$，每词只几十条 caption），但 $n\ge30$ 仍有 **.044–.067** 的缺口，不能用估计噪声全部解释。两个附加控制：**(i)** RBF 核岭（image→text，2048 fit 行，γ/λ 内层验证选择）的同一零拟合读数 **.1119**，低于同规模线性 CCA 的 **.1798** ⇒ 一个朴素的非线性映射并不闭合缺口；**(ii)** 反向 CCA（图像方向读文本）**.1732 < .2054**，与文本侧自身零拟合读出更低同向 ⇒ 缺口随「被读侧」的内容而定，不是单纯查询噪声。**(iii)** 有监督头迁移（CCA 规范坐标 $k=256$；fit 图像坐标拟合词头 → eval 文本坐标，λ=1/10/100）：图像自读 .275/.276/.282、文本自读 .305/.305/.307、**文本头→图像 .189/.189/.196、图像头→文本 .114/.117/.142**。⇒ 即便允许标签、且在 CCA 对齐后的同一坐标里，跨模态线性词头仍只有 .19/.14，远低于同模态 .28/.31。有监督头不是上界（比零拟合方向迁移 .2054 还低），但它说明**剩余缺口不是「无监督方向迁移」一句话能解释的**，更像两侧词定义/共享信息不足（或非线性）——这是内容目标，不是接口目标。**口径边界**：`linear_ridge` .2040 是「配对线性映射 + 文本词头」，不是有监督跨模态上界；本轮已补反向有监督读数，不再把 .072 全部归给接口。

**实例级配对检索：同一个帧效应（`pooled43`，eval1024，1024 条 caption 全唯一，chance top-1 = 1/1024）。** 词读数可能把「词方向可读」与「实例对应」混在一起，所以另测 i2t/t2i 的 top-1/top-5/中位排名（去 fit 均值、逐侧 L2 归一化）：

| 帧 | i2t top1 | i2t top5 | i2t 中位 | t2i top1 | t2i top5 |
|---|---:|---:|---:|---:|---:|
| raw | .0020 | .0107 | 487 | .0000 | .0088 |
| Procrustes | **.0176** | .0547 | 187 | **.0156** | .0469 |
| CCA $k=256$ | **.0176** | **.0576** | **156** | .0117 | .0537 |
| CCA + 打散配对 null | .0020 | .0049 | 516 | .0000 | .0049 |

⇒ 一个闭式正交帧把 i2t top-1 从 .0020 抬到 .0176（**18× 机会**）、中位排名 487→187，CCA 再压到 156，null 在机会水平。**这不是词读数特有的伪信号，而是实例级对应。** 每臂（各自 fit 行估帧）在 CCA 下都在 **.017–.023 top-1、155–168 中位**（`control100` .0234/168、`pooled43` .0176/156、`cone_a1_t15` .0234/164、`mp` .0225/161、`wpa_w1` .0225/155、`cone_fix_t15` .0166/167），差异 ≤7/1024（二项 SE≈.0044）⇒ **没有训练臂改善实例级对齐；改善全部来自接口的帧/度量。**

**标定预算与跨 ckpt（部署边界）。** 从 `pooled43` fit4096 随机抽 $n$ 行拟合、eval1024 读数：CCA $k=256$ 的（词 AP / i2t top1 / 中位）为 $n=128$ .1293/.0023/387、256 .1260/.0011/334、512 .1284/.0046/276、1024 .1707/.0091/214、2048 .1843/.0114/180、4096 .2054/.0183/133；正交 Procrustes 为 .1287/.0046/297、.1001/.0069/233、.1039/.0069/221、.1123/.0057/183、.1202/.0103/168、.1239/.0194/152。⇒ 词 AP 在 $n=1024$ 已到 .2054 的 83%、$n=2048$ 到 90%；**$n\le512$ 时正交帧在 top1/中位上优于 CCA；$n\ge1024$ 时 CCA 的词 AP 明显胜出，$n=4096$ 时 CCA 词 AP .2054 vs .1239、中位 133 vs 152，但 top1 两者相当（.0183 vs .0194）**。跨 ckpt 借用帧：`pooled43` 的帧套到 `control100`（own .1968/.0240 → borrowed **.0488/.0011**），反向（own .2054/.0183 → **.0748/.0011**）⇒ 实例 top1 掉到 chance，帧必须逐 ckpt 重估（比 §2.2.101 的正交桥陈旧代价更严格：不是变差，是失效）。

**caption 标签噪声不是 .072 的主因。** Flickr30k 每图 5 句（本地 `.trae/phase0/captions_train.jsonl`，前 1024 行与 eval 同序）：固定「≥3/5 一致」选出的 47 个词，只改标签——第 1 句出现 .3009/.3938/缺口 .0929（prevalence .042），≥3/5 出现 .2889/.3894/缺口 **.1005**（prevalence .020）⇒ 更严标签**不缩小**缺口。不同词集的跨/同比值：85 词 .2054/.2771=**.741**、47 词 .2889/.3894=**.742**、10 词 .3476/.4009=.867（样本太小）⇒ **跨模态读数稳定在同期同模态天花板的 ~74%**，与标签严格化无关；缺口更像共享信息/词定义，不是「caption 提到但图没画」的标签噪声。

**深度剖面（C206 dump，p0h_s400，split-half 512/512，无标签配对检索）。** 该 dump 行序与 eval captions 不一致（词读数全在 chance、CCA 典型相关 .855），故只读配对检索：embed raw .0020/257、Procrustes **.0479/72**、CCA .0234/188；frontend .0010/236、.0410/96、.0244/182；head .0039/254、.0361/118、.0312/168；final .0029/246、**Procrustes .0215/150**、CCA **.0322/156**。两条：(i) **正交帧下配对对齐从 embed 到 final 单调减半**（top1 .048→.022、中位 72→150，两半方向一致；分步 embed→frontend .048→.041、frontend→head .041→.036（1024→256 JL）、**head→final .036→.022（core 最大一步）**）⇒ 冻结 SigLIP 输入本已近似对齐，学习到的 head/core 把它转坏；(ii) **CCA 度量把损失基本收回且深度顺序反转**（final .032/156 ≥ head .031/168 ≥ frontend .024/182 ≈ embed .023/188）⇒ core 的破坏是**线性可逆的度量变化**，不是信息删除；「用 pre-head frontend 替代 final」（C206 建议）在帧修正后不再成立，应先做规范+度量修正再决定接口，不建议先加宽/换前端。边界：单 ckpt、512 行拟合、CCA 两半差异明显（head .035/.027），只读单调趋势。

**caption 长度：文本侧池化稀释是缺口的一部分。** `pooled43` eval1024，CCA $k=256$ 规范坐标里的层内配对检索：长度 8–15 词（191 行）paired cos **+.0836**、i2t top1 **.0733**、中位 **21**；16–19（313 行）+.0721/.0479/40；20–23（256 行）+.0632/.0312/38；24–44（264 行）**+.0466/.0341/70**；`corr(len, paired cos)=−.165`。⇒ **短 caption 的跨模态配对明显更好**，文本侧 masked-mean 池化随长度稀释图像特异内容，这是 .072 缺口的一部分。**边界**：长度与图像复杂度/场景杂乱度相关、层内候选集大小不同（chance .0032–.0052），不能把整条趋势全归因于池化；下一步是文本侧 attention/词级池化（与并行 pooling 线重叠，本线不重复实现），并用同一帧修正读数验收。

**代数边界（`lean-math/LeanMath/Encoder/FrameGauge.lean`，命名空间 `FrameGauge`，`lake build LeanMath` 18742 jobs 通过）。**

- **G1 `range_cos_comp_frame`**：对线性可逆帧 `W`，`{cos (W x) y | x} = {cos x y | x}`。⇒ **在损失里乘一个常数帧不能改变可达余弦集合**；若帧可训练而编码器自由，帧与输出旋转构成规范对称，梯度无法定帧。「定帧」只能来自编码器之外的约定（闭式估计/读出），不能来自一个固定的损失项。
- **G2 `rowGram_mul_orthogonal`**：`Q * Qᵀ = 1 ⇒ (X Q)(X Q)ᵀ = X Xᵀ`（G5 给逐条目形式）。⇒ 正交帧保行 Gram、全部奇异值、逐样本范数与余弦排序；**正交帧不可能塌缩或放大表示**。这是桥/正交帧的安全性质，也是它相对白化/岭映射的唯一硬优势。
- **G3 `frameObjective_add` / `frameObjective_sub`**：`J(W) = tr(Wᵀ C)`（`C = Xᵀ Y` 为配对交叉协方差）满足 `J(W+D) − J(W) = tr(Dᵀ C)`。⇒ 帧修正只看见 `C` 的列空间；`C` 零空间方向的帧增量**精确为 0**，没有任何帧信号。这与 §11 的实测一致：半切帧角全维 88.5°，只有前几个强奇异方向可估（$k=1{:}27.4°$、$k=2{:}34.0°$、$k=5{:}42.5°$）。
- **G4 `frame_null_witness`**：`C = diag(1,0)` 时 `W₁ = I` 与 `W₂ = diag(1,−1)` 都正交、目标值都为 1、但 `W₁ ≠ W₂`。⇒ 零空间方向的符号不可辨识；任何「已定帧」的全秩声明都必须给出可辨识子空间与行数边界。
- **G5**：见 G2 的逐条目形式。

**架构含义（不改默认；实现需单独预注册）。**

1. **把「跨模态接口」显式定义成 `Z_enc + 规范缓冲`**：正交 `R` 或带谱地板的 CCA 度量 `W`，用 1–2k 配对行闭式估计一次、存 non-trainable buffer；跨模态读出/解码消费用它，recon/JEPA 仍用原 `Z`。依据：`.0649 → .2054` 是**不训练**就能拿到的最大单项提升，且 null 在机会水平；正交帧按 G2 保谱，CCA 度量必须加相对谱地板（否则小特征值方向会被放大，§(9g-ii) 的未配对白化已把 `cone_text` 压到 .048）。**陈旧边界**：§2.2.101 已实测旧 `R` 跨 ckpt 的代价是 3.3×（正向）/7×（反向），必须每 ckpt 重估并记录帧龄/校准行数。
2. **停止在池化级加词级对齐损失**。`experiments/2026-12-15_multi-positive-word-head-100/README.md` §1 已列 8 个阴性变体；本轮再追加「raw 增益是 gauge」的同一臂内证据（raw↑、procrustes↓、cca 平）。继续扫权重/τ 不会改变这个符号结构。
3. **未来臂的验收必须用帧修正读数**：`cone_text`（raw）只能作诊断，不能作门禁；主读数用 `cone_cca_k`（或至少 `cone_procrustes`）+ 打散配对 null + 同模态天花板，并报 $n$ 分层，避免稀有词噪声主导宏平均。
4. **下一个训练目标应是内容（跨模态共享信息），不是 identity**：identity 是 gauge 的函数；在 `.2054` 与 `.2771` 之间的 .072 中，$n\ge30$ 仍占 .044–.067，这是「文本词方向在图像里没有对应区域」或「两种模态对词的定义不同」的剩余量，需要信息注入（跨模态生成/数据/更强教师），而不是再加一条对齐损失。

**边界（诚实）。** 单 ckpt 族、Flickr30k、166 词表、85 个读数词、$d=256$、4096 对；eval 行是训练流前 1024 行（C389 已审计），所以这是**帧的留出**，不是**数据的留出**；CCA 是无监督线性接口，不证明语义正确、不证明 decoder/生成可用；`cca_256` 不是上界（$k=d$ 且无岭会更高，但估计噪声更大）；RBF 核岭只测了一个核族与 2048 行；多臂 Δ 未做多重比较校正；`gauge_*`/`cpd_*` 归档目录的 `.pt` 只有 1024 行（是 eval 的另一份导出），没有 fit 行，**不能**进这套 fit→eval 审计（强行喂会把所有读数压到机会水平）。


**设计约束（不改默认、未训练）。**

**设计约束（不改默认、未训练）。** (a) 现有**配对级**锥 $\tau=.5$ 超过 §2.2.119.4(8) 的 oracle 可达逐对余弦（.118），也超过词级正例余弦均值（.142 属于**词级**口径，不可与配对级直接比）⇒ 它不是「只修帧」的剂量，S0 一旦显示 cos 升到 .5，内容必然被改写，image 自容量下降是机制后果而非优化器走偏。(b) 若做**词级（集合值）**锥，按 (L2) 同一 $\tau$ 严格弱于配对级（因子 $\|u_w\|\le1$），自然剂量区间是 $\tau\in[.15,.3]$（词级口径），且**不可能**等价于配对 identity；跨词比较必须用 $\tau/\|u_w\|$ 或直接在配对平均值上设阈。(c) `cone_procrustes` 是**配对拟合**的 oracle 帧，不代表无监督可达。

**边界。** 单 ckpt 对走 `fit4096→eval1024`，100 步各臂只有 `split-half`（~480 行、52 词）；`diff`/`proto` 都是线性方向估计；`cone_image` 是「同模态零拟合」而非任何上界定理；AP 是词级排序读数，不含实例身份、不含 decoder 可消费性、不含生成；`swap` null 只打散词不打散样本行；L1/L2 不涉及 eps 归一化实现、优化动力学、可达性，也不证明「达到 $\tau$ 就达到某 AP」。

**（9k）闭式适配器蒸馏（CFD）：学习型适配器为何没拟合，以及闭式版本能/不能做什么（DEV；Lean `ClosedFormDistill` 已过、实现已加且默认关闭；200 步首臂 G0a/G0b 未过）。**

**问题（实测）。** C42 `native_pool_distill`（w=.05）在 `mp`、`wpa_w1` 两个 100 步臂的日志里，`native_pool` 损失全程 **0.75–1.26**（等价 cos≈0–0.25），即学习型线性适配器在 100 步 × g=4 内没有拟合出哪怕线性可读的部分；与 CPD 的 ≈0.99 同型。⇒ 该权重下的这一项给出的不是教师方向，而是接近随机方向的梯度；把它当「教师对齐项」解释任何几何读数都不成立。闭式拟合在同一批特征上已知可达较高留出余弦（§2.2.119.1 的中心化/规范化口径），因此最小改动是**保留教师与逐样本余弦，只把适配器换成闭式岭回归缓冲**。

**定义（CFD）。** 设 FIFO 中最近 $n$ 对为 $(x_i,y_i)$（学生 `sample_pooled` detach、教师 pooler detach，$x_i\in\mathbb R^d$、$y_i\in\mathbb R^{D}$）：
$$W^\star=(X^\top X+\lambda I)^{-1}X^\top Y,\qquad
\mathcal L_{\mathrm{CFD}}=\frac12\sum_{m\in\{I,T\}}\frac1{|\mathcal B|}\sum_{i\in\mathcal B}\big[1-\cos(x_i^mW^\star,y_i^m)\big],$$
$W^\star$ 是 non-trainable buffer（`weight` 形状与 `nn.Linear` 一致，forward 为 `F.linear`）；前 `warmup_rows` 行只观测、损失为连接输入的精确 0，达到阈值后拟合一次，可选每新增 $K$ 行重估。`kind=learned`（默认）时不创建任何 buffer、state_dict 逐键不变。

**四条边界（Lean `lean-math/LeanMath/Encoder/ClosedFormDistill.lean`，命名空间 `ClosedFormDistill`，`lake build LeanMath` 18746 jobs 通过）。**

**(a) 残差是学生张成空间的正交补；CFD 不能创造共享信息。** `normal_equation_residual_orthogonal`：正规方程 $X^\top(XW)=X^\top Y$ 下 $X^\top(XW-Y)=0$。`residual_mem_orthogonal` / `residual_eq_zero_iff`：残差 $y-P_Sy\in S^\perp$，且 $y-P_Sy=0\iff y\in S$。⇒ λ=0 的最优拟合只把教师列投到学生行张成的样本空间内；零残差 $\iff$ 每个教师坐标都是学生坐标的线性组合。**口径警告**：`inner_projection_eq_norm_sq` 只说 $\cos(P_Sy,y)=\|P_Sy\|/\|y\|$，而 CFD 的逐样本余弦是 $\cos(x_iW^\star,y_i)$（$W^\star$ 在特征侧混合，投影在**样本侧**），二者不能互相替换；不能从「损失降到 .1」推出「残差小」，也不能从「残差小」推出「语义对齐」。

**(b) 重拟合目标不奖励秩塌缩，但两次重拟合之间的固定 $W$ 梯度可能。** `projection_norm_mono`：$S\le T\Rightarrow\|P_Sy\|\le\|P_Ty\|$（用 $P_Sy\in T$、$T$ 自伴与 Cauchy–Schwarz）。⇒ **重拟合后的拟合残差随学生张成空间变大而不增；秩收缩不能降低它**。但训练在两次重拟合之间用固定 $W^\star$ 的逐样本余弦，其最小值可由「把所有 $x_i$ 压到 $W^\star$ 的少数行方向」达到；这一条不在 Lean 中，必须用 `PR/d`、`top1`、`excitation` 与同 step 对照单独判读。**因此 CFD 臂必须同时过 (10f) 的容量门（`PR/d ≥ 0.8×` 同 step 对照），不能只看损失下降。**

**(c) 完全常数塌缩被排除（弱反塌缩）。** `constant_output_bound`：$\sum_i\langle c,y_i\rangle\le\|c\|\,\|\sum_i y_i\|$；`unit_pair_norm_add_lt`：两个不同单位目标 $\|u+v\|<2$。⇒ 单位常数输出的平均余弦上界是 $\|\mathrm{mean}_i\hat y_i\|<1$，完全常数塌缩不可能是零损失。**边界**：只排除**完全常数**塌缩，不排除部分塌缩到含目标均值的低维子空间；目标高度相关时该地板很小；未中心化 pooler 的共模让 cos 本身已在 .85–.93 量级（§2.2.119.1），所以损失值不能当反塌缩读数。

**(d) 固定 $W$ 破规范、重拟合又把规范吸收；窗口行数决定拟合是否有信息。** `absorb_of_comp_eq`：学生侧右乘 $Q$ 后仍用同一 $W$，复合变成 $QW$，$QW=W$ 时预测逐位不变；`fixed_adapter_breaks_frame` 给出一维见证（$Q=-I$、$W=I$ 时输出变号）⇒ 固定适配器**破规范**，但只钉住 $\operatorname{col}(W)$ 方向。`refit_cancels`：若按同一重参数化把适配器重拟合为 $Q^{-1}W$，则 $(XQ)(Q^{-1}W)=XW$ 逐位不变 ⇒ **带重拟合的 CFD 对可逆线性重参数化规范不变，不能用来定帧**。这与 (9j) 一致：CFD 的收益必须用 `cone_procrustes` / `cone_cca_k` 判读，raw `cone_text` 不是门禁。`interpolate_of_rightInverse`：只要学生行有右逆（典型 $n\le d$ 且行独立），任意教师目标都能被某个 $W=RY$ 精确拟合 ⇒ **窗口行数不超过 $d$ 时零拟合残差不含跨模态信息**；`warmup_rows` 必须显著大于 $d$（默认 512 > 256），拟合质量须在留出行上评估（§6c 标定预算：$n=1024$ 到 CCA 词 AP 的 83%、$n=2048$ 到 90%，$n\le512$ 时正交帧在实例 top1 上更好）。**陈旧边界**：重拟合之间 $W$ 固定，学生漂移使损失与梯度不同步；本文件不给陈旧误差的量化界（R7 型界只在 §2.2.120 的 bank 距离目标下证过），只要求日志报「拟合行数 / 距上次拟合行数 / 拟合时损失 / 当前损失」。

**实现（默认关闭、已跑 200 步阴性）。** `model/optin/closed_form_adapter.py`：`ClosedFormAdapter`（`weight` 与 FIFO `rows_x/rows_y` 均为 buffer；`observe` / `ready` / `maybe_fit` / `fit`，`fit` 在 fp32/CPU 上用 `torch.linalg.solve` 解 $(X^\top X+\lambda I)W=X^\top Y$，避免 bf16 正规方程病态；DDP world_size>1 时 `fit` 直接报错，防止各 rank FIFO 不同导致权重发散）。`model/config.py`：`native_pool_adapter_kind ∈ {learned, closed_form}`、`native_pool_adapter_ridge`（相对岭，默认 $10^{-3}$）、`native_pool_adapter_warmup`（默认 512）、`native_pool_adapter_refit`（默认 0）、`native_pool_adapter_capacity`（默认 1024）。`model/jepa.py` 在 `native_pool_*` 路径按 kind 创建；`training/losses.py` 的 `_native_pool_closed_form_step` 先 `observe`（detach 的配对有效行）再 `maybe_fit`，未就绪时直接项与残差项都返回连接零且不写 pending；就绪后走原 `native_pool_cosine_from_pooled`。**约束**：closed_form 与 `native_token_distill_weight>0` 互斥（token 行分布不同，禁止把 pooled 拟合的 W 套到 token 行）；`native_pool_text_last_nomask=1` 允许，但 closed_form 下直接项与残差项必须统一到同一文本目标（代码选 no-mask；C228 已测 valid-mask 原生配对约 5–9%、no-mask 约 94%）；`w=0` 时不创建 buffer，`kind=learned` 时 state_dict 逐键不变。**诊断**：仅在 closed_form 下把 `native_pool_adapter_fitted/rows/fit_cos`、`native_pool_post_cos_image/text`、`native_pool_residual_cos_image/text` 写进纯文本 loss 行（`stats` 只进 TB，不能用于 G0 裁决）。

**验收（预注册）。** 第一臂只改一个变量：C432 `control100`（`cone_w0_s100_seed42`、同主机/同 init、`native_pool_distill_weight=.05`、residual=.05）的完全同配方 + 闭式适配器。**步数取 200 而非 100**：B=1/g=4 下 100 步只有 400 行，而 (d) 要求拟合行数显著大于 $d=256$；`warmup=512` 在 100 步内根本达不到（该项会全程为 0），故按 100→200 阶梯取 200 步（800 行），首拟合在第 128 步、`refit=0`（只拟合一次，避免残差 EMA 在重估后出现陈旧均值凹坑），有效施力 72 步、G0b 读第 150–200 步；重估间隔留作后续单变量。其余配方（lr/权重/数据/seed/init）逐项不变。**文本教师改用 no-mask（与 control100 不同，必须写明）**：C228 已测 valid-mask 文本 pooler 的原生配对仅 5–9%、no-mask 约 94%，用弱教师做 CFD 目标会让文本侧 G0b 不可解释；因此首臂 `native_pool_text_last_nomask=1`，direct 与 residual 共用同一目标。代价：与 control100 不再是严格单变量对照，G1/G2 只能作描述；若 G0b 过，再补 learned+no-mask 对照做严格比较。
- **G0 拟合门**：日志 `native_pool_adapter_fitted=1`（首拟合在第 ~128 步）；post-fit `native_pool_post_cos_image/text` ≥.6（loss ≤.4），且对照100 的同类读数是 cos≈0–.25。**注意 `native_pool_adapter_fit_cos` 是 in-sample 拟合余弦，不能当内容证据**：$n=512$、$d=256$ 的随机配对岭拟合本身就能给出较高的样本内余弦（投影自由度），G0 只看「适配器是否真的解出来了」。
- **G0b 非平凡门（关键）**：第 150–200 步的 `native_pool_residual_cos_image/text` 均值 ≥.20（中心化残差余弦；对照100 的 `native_pool_residual`≈0.99–1.01 ⇒ 残差 cos≈0；EMA 均值首步直接赋值，故不能读首拟合步）。若 G0a 过而 G0b 不过，说明闭式 W 只拟合了共模，逐样本内容为零 ⇒ 该线关闭，不再加步数。
- **G1 内容门**：`cone_procrustes` 与 `cone_cca_256` 相对同 step 对照 ≥0（fit4096→eval1024、85 词、bootstrap）；raw `cone_text` 只记录、不判读。**对照必须同 step/同 init**；本轮另需一个「warmup 同延迟但 `w=0`」的对照才能把「去掉噪声梯度」与「闭式对齐」分开（若 G0b 不过则不必跑）。
- **G2 容量/身份门**：图像/文本 `PR/d` ≥ 0.8× 对照；实例 i2t top1 与中位排名不退化（对照 .0234/168）。
- **G3 训练门**：无 NaN/Inf、步时 ≤1.3× 对照、`native_pool_residual` 与 CPD 不异常。

停止规则：G0 不过则关闭该线；G0 过而 G1 平，说明「适配器没拟合」不是缺口主因，回到 (9j) 第 4 条的内容路线（跨模态生成/数据），不再调 CFD 的 λ/窗口。

**200 步首臂结果（2026-12-15，`cfd_s200_seed42`，westc/L0183，EXIT=0）。** 约第 128 步后开始拟合，step150 的 in-sample `fit_cos=.887`，但 step150/175/200 的 post-cos image/text 为 .502/.171、.319/.152、.342/.301，窗口均值 **.388/.208 < G0a 的 .60/.60**；residual-cos image/text 为 .114/.171、−.049/−.012、.069/.102，均值 **.045/.087 < G0b 的 .20/.20**。故严格裁决是 **G0a 与 G0b 均失败**，不能只凭 fitted=1 或 in-sample .887 宣称适配器有效。eval1024 原生 Z centered MRR 仅 .0110/.0097（chance≈.0075），直接共同 Z 仍未建立；G1/G2 以同 fit→eval 的帧修正/容量分析为准，不能由该原生检索替代。按预注册不扫 λ/warmup/refit、不延长。G1 也未过合取门：Procrustes Δ−.0097 [−.0182,−.0018]，CCA256 Δ+.0090 [+.0019,+.0166]，不能称双向内容改善。G2 在 image 侧失败：eval1024 `PR/d` image .0658 vs control .0847 = **0.777×**（<0.8×）、text .0866/.0873 = .992×，且 `cone_image` Δ **−.0154 [−.0280,−.0029]**；G3 通过（EXIT=0、无 NaN/Inf，200 步 3.73 s/step vs control 4.08 s/step，非同时段配对）。完整证据见 CFD 报告、`raw/train/cfd_log_window_summary.json` 与 `raw/probe/cfd_frame_readout.json`。边界：单 seed、200 步、no-mask 文本教师及 200 vs 100 步使该臂与 C432 control100 非严格单变量；本结果只否定该配方下“仅换闭式适配器”的路线，不否定其他教师或 token/区域监督。

**边界（诚实）。** 单 ckpt 族、Flickr30k、$d=256$、$D=768$；闭式解只保证训练行的最小二乘，不保证留出行/下游语义；未中心化余弦受共模主导，CFD 臂的损失下降可以主要来自共模拟合；Lean 只证有限维实内积与矩阵代数，不含岭 $\lambda>0$ 的显式解、谱条件数、有限样本噪声、优化动力学；「固定 $W$ 的梯度导致秩塌缩」只是可发生的机制，不是定理。

**（9l）中心化 CFD（P1b）：把共模从拟合与余弦里同时拿掉（DEV；Lean `CenteredClosedFormDistill` 已过；实现默认关闭、未训练）。** (9k) 的 200 步阴性显示：闭式 W 的 in-sample `fit_cos=.887`，但 post-cos image/text 窗口均值 **.388/.208**、residual-cos **.045/.087**，均远低于 G0a/G0b；同时 100 步臂的未中心化 pooler 余弦本身已在 .85–.93 量级（§2.2.119.1）。这给出一个最小解释：**未中心化的闭式拟合把有限行上的共模/均值方向拟合得很好，而逐样本残差方向没有被拟合**。P1b 的唯一改动是同时中心化拟合与余弦：
$$X_c=X-\mu_x,\quad Y_c=Y-\mu_y,\quad
W^\star=\arg\min_W\|X_cW-Y_c\|_F^2+\lambda\|W\|_F^2,\quad
\mathcal L_{\mathrm{cCFD}}=\tfrac12\sum_m\frac1{|\mathcal B|}\sum_i\big[1-\cos((x_i^m-\mu_x^m)W^\star,\,y_i^m-\mu_y^m)\big],$$
$\mu_x,\mu_y$ 由**同一 FIFO 行**在拟合时计算并存为 non-trainable buffer；`forward` 返回中心化预测，损失侧用 `center_target(y)=y-\mu_y`。默认 `native_pool_adapter_center=0`，逐位旧路径；只有 `native_pool_adapter_kind=closed_form` 且 `center=1` 时创建均值 buffer；DDP world_size>1 仍 fail-closed。

**可证边界（`lean-math/LeanMath/Encoder/CenteredClosedFormDistill.lean`，`lake build LeanMath` 18808 jobs 通过）。**
- `mean_add_const` / `center_shift` / `center_shift_pair`：共同常量平移只改均值，中心化向量不变；因此任何以中心化向量为输入的函数（含余弦）在平移下不变。⇒ **共模的均值分量被精确拿掉**。
- `centerRows_shift`：矩阵逐行共同平移不改变中心化矩阵，故中心化最小二乘的输入不变。
- `centered_normal_equation_residual_orthogonal`：中心化拟合的残差仍精确正交于**中心化**学生张成空间；⇒ 中心化不能创造该空间之外的信息。
- `centered_refit_cancels`：重拟合的中心化适配器仍吸收可逆线性重参数化（`(XcQ)(Q⁻¹W)=XcW`）⇒ **P1b 是内容机制，不是定帧机制**；验收仍须用帧修正读数。
- 完全常数塌缩的地板沿用 (9k) 的 `constant_output_bound`（对中心化目标同样成立）；中心化只去掉一阶矩，**不排除均值之外的共模/低秩共享分量**。因此 P1b 必须同时报 `fit_cos`、`post_cos`、`residual_cos`、`PR/d`，并加**打散配对 null**：若打散配对的中心化 post-cos 也达到 .6，说明拟合的是共享方向而非配对内容。

**预注册（唯一变量 = 中心化）。** 同 `cfd_s200_seed42`（200 步、B=1/g=4、p0h init、no-mask 文本教师、`native_pool_distill/residual=.05`、`warmup=512`、`refit=0`），只加 `native_pool_adapter_center=1`。门禁：
- **G0a** 中心化 post-cos image/text ≥.60；**G0b** 中心化 residual-cos ≥.20；
- **G0-null** 打散配对拟合同样行数后，真实配对的中心化 post-cos 相对 null 的增益 ≥.10（或 null ≤.10），否则中心化只拟合共享方向；
- **G1** 帧修正读数 `cone_procrustes` / `cone_cca_256` 相对同 step 对照 ≥0；raw `cone_text` 只记录；
- **G2** 图像/文本 `PR/d` ≥0.8× 对照，实例 i2t top1/中位不退化（对照 .0234/168）；
- **G3** EXIT=0、无 NaN/Inf、步时 ≤1.3×。
停止规则：G0a/G0b 再失败 ⇒ 关闭中心化 CFD 线，不扫 λ/warmup/refit；G0 过而 G1/G2 失败 ⇒ 池化级教师内容不可线性读出或容量代价不可接受，转 (10n) 的源必要生成/数据路线。边界：单 seed/200 步/Flickr；中心化只去一阶矩；不证留出泛化、decoder/token 或语义正确性。实现/Lean/CPU 冒烟已过（center=1 residual cos 1.0 vs center=0 .55；共同平移 `max|ΔW|=1.2e-7`；`lake build LeanMath` 18808 jobs）。**200 步结果（`ccfd_s200_seed42`，EXIT=0，2026-12-15）**：step150–200 中心化 post-cos image/text **−.001/.080**、residual-cos **.023/.104** ⇒ **G0a/G0b 均失败**；`fit_cos=.724`（in-sample）但 fit 后仍接近 0。G1：`cone_procrustes` **+.0118 [+.0050,+.0189]**、`cca_256` **−.0032 [−.0096,+.0026]**（合取门未过）；G2：image/text PR/d **.0827/.1124** vs cfd **.0658/.0866**（1.26×/1.30×）、实例 i2t top1 **.0137 vs .0107**（中位 204 vs 219）⇒ 容量/实例侧通过、内容侧失败。**裁决：关闭中心化 CFD 线**，不扫 λ/warmup/refit；中心化只修复了容量/秩，没有把逐样本教师内容写进 pooled Z，剩余瓶颈是池化级线性可读内容上限，转 P2 源必要任务/读出与 P3 reader/池化带宽。证据：`experiments/2026-12-15_centered-cfd-100/README.md`。

---

<a id="sec-2.2.141"></a>
<a id="sec-multimodal-gauge"></a>
#### 2.2.141 多模态规范：数据支持图、树/森林与学习拓扑（DEV，注册表与接入/退役协议已实现；学习拓扑未实现）

**问题。** §2.2.119 只处理两个模态的单一相对帧 $R$。当模态类型集合为 $\mathcal M$（$|\mathcal M|=K$）且可动态增删时，规范自由度是每个连通分量的 $K-1$ 个相对旋转；共同旋转不可观测（G2 只定相对帧，且 identity 读数对共同旋转不变）。**手写 hub 数量不是必要的架构超参**；需要的是让模型在数据支持图上学习对齐结构，同时保留可辨识性、动态接入与故障隔离。

**数据支持图。** 节点是**模态类型**，不是传感器实例。边 $(j,k)$ 存在当且仅当有配对/同步数据、共享冻结教师，或共享冻结动力学（§2.2.123）。语义上“应该重合”但没有数据支持的边只是假设，不是训练边；无边的连通分量只能标 `uncalibrated`（§2.15 的 U 轨）。这直接继承 §2.15.7 的条件 2：对应关系必须由数据/目标提供。

**树/森林而不是全对。** 全对有 $\binom{K}{2}$ 条边且含环；环上的相对旋转必须满足 $R_{ij}R_{jk}R_{ki}=I$，真实旋转满足、带噪估计不满足，而 pairwise 损失没有任何项约束这个乘积。生成树有 $K-1$ 条边、无环，自动一致，是**最小且可辨识**的边集；森林处理断开分量。完整图时正确做法是**树训练、弦验证**：用未训练的边检查两端规范间隙能否由树路径误差解释，而不是加 $O(K^2)$ 项。

| 维度 | 两两 | 树/森林 |
|---|---|---|
| 项数 / 队列 | $O(K^2)$ / 每对一套 | $O(K)$ / 一个参考队列（非对称） |
| 一致性 | 环条件不被约束 | 无环，自动一致 |
| 梯度 | 每个 encoder 出现在 $K-1$ 个 pair，目标可冲突 | 每个模态只有一个父边目标 |
| 部分重合 | 每对在自己的重合子空间对齐，子空间不同则互相矛盾 | 全局帧与每边共享子空间解耦 |
| 动态接入 | 加 $K$ 条边、$K$ 个队列 | 加 1 条边、1 个权重 |
| 故障 | 坏模态污染所有含它的 pair | 只影响自己的边 |

**学习拓扑，而不是手写 hub。** 架构能力要求是：一个共享 set reader（§2.15）、per-source validity/type、可学习边门控 $g_{jk}$（标量或低秩双线性）、以及 masked-modality 目标（遮住模态 $k$ 的 pooled Z，用 reader 从其余模态预测，目标经同一个共享端）。hub 是注意力/门控的涌现结果，不是配置项。三条硬约束：(i) 学习只能选择数据支持的边，不能创造对应；(ii) 学出来的参考必须冻结或 EMA 快照，否则它漂、所有模态跟着漂；(iii) 必须有内容守卫（闭环/重建/JEPA），否则“所有模态塌到同一子空间”也能让共识目标下降（frame swap）。当前只有 2 模态的实现与只读证据，学习拓扑未实现、未验证。

**类型 vs 实例：多手多脚不增加规范数。** 同一类型的多个实例共享 encoder/frontend ⇒ 帧由构造相同，不需要逐实例定帧；实例差异用非内容控制（slot id、安装位置、坐标系）和 Z 之前的 per-instance 校准。跨实例对应（左右手、哪个触觉点）是 assignment/路由问题，不是 gauge；为每只手建一个规范会把 assignment 错误伪装成对齐错误。

**部分重合。** 语音–文字只在语言子空间重合，音色/韵律私有；图像–手只在空间/身体子空间重合。相对帧只在两者都携带同一内容的方向上可辨识，正交补自由且不该被约束。因此：(i) 用对比目标而不是逐点 identity（后者强制内容相等，只适合信息量相近的两模态）；(ii) 每边独立权重与门禁；(iii) “满秩”应读作“在共享子空间上满秩”，SADL 的 $F_{\rm exc}$（§2.2.77、`dev/common/supply.py`）可作为数据激励秩的只读预检；(iv) 断开的分量标 `uncalibrated`，不得宣称全局帧。v3 toy 实测：C 只观测共享 2D 时共享误差 0、私有误差 1.0；动作只驱动私有方向时共享误差 0.623 ⇒ 每条边只在共享子空间可辨识，私有方向自由是正确行为（[报告](../experiments/2026-12-15_dynamics-gauge-toy-v3/README.md)）。v19 三模态树/森林：A–B 完整 $Q$ 0、B–C 部分共享 0/私有 1、A–C 弦共享 0、断开 D 共享 1.62 标 `uncalibrated`（[报告](../experiments/2026-12-15_dynamics-gauge-toy-v19/README.md)）。v20 树深/噪声：2 跳 E 共享仍 0、$\sigma=0.05/0.1$ 共享 0.0048/0.0155；全局 $F$ 下树等价星型，**深度不累积误差**（[报告](../experiments/2026-12-15_dynamics-gauge-toy-v20/README.md)）。

**接入/退役协议（2026-12-15/16，已实现、未接前向）。** `model/modality_registry.py` 存节点/边/参考与 fail-closed 计数（§2.2.124.2）；`model/modality_access.py` 做三个**只读预演**（用注册表快照，不写回）：
- `plan_attach(name, instance, supports=[...], certificate=..., adapter=..., shared_trunk_update=False, recertification_probes=False)`：新模态必须至少一条数据支持边；`dynamics` 边必须带冻结 $F$ 版本；无支持边时只能 `allow_uncalibrated=True` 显式标 `uncalibrated`；返回接入后的分量、帧秩（$K-1$）、是否桥接两个分量，以及参考（`dynamics` 用 $F$ 版本，其余用锚节点）。共享主干默认冻结；要求更新时须带旧模态探针并列出全部在用节点的 `requires_recertification`（v82）；桥接可用 `AdapterEvidence` 的 `FrameEstimate.ok` 替代投票证书，证书优先（v83）。见 [§2.2.124.5](#sec-2.2.124.5)。 **适配器证据的适用域（v100/v101）**：`FrameEstimate.ok` 只证明"适配器把信号搬进了现有帧"，不证明两个语义模态之间存在帧——真实图文配对在 frontend/precore/final/teacher-pool 四个读出上跨半帧差 1.33–1.41≈$\sqrt2$，而 teacher pool 的配对检索 i2t top1 有 .84 ⇒ 有对应、没有正交帧。语义新模态的接入必须另配对应型证据（配对检索提升 / 任务收益 / v100 的真值配对协议），不得为过门放宽 `residual_tol`（真实残差 .24–.61 与 v53/v54 的错配残差 .165–.607 重叠）。
- `plan_retire(node, certificates=[...])`：模拟删点删边，报告拆出的孤立分量、该节点是否曾是某节点通往参考的唯一通路，以及锚包含该节点的证书（`stale_certificates`）。
- `plan_switch(from_node, to_node, certificate, gate, active_certificates=[...])`：热备接管的四条 fail-closed（`accepted` 证书覆盖备用 ∧ 同帧身份 ∧ 同分量 ∧ 门禁放行）；放行后旧证书列 `superseded_certificates`。`record_switch_outcome(reg, plan)` 是唯一写回入口（仅调用方确认执行后调用）：放行记 `independent`、`gate_joint_failure_evidence` 记 `coupled`，其它拒绝不写——判定因此成为吸收态，换新门禁重掷会被 `plan_switch` 直接拒绝（v49）。吸收态会随切换次数耗尽备用（v50：单备用 $S$=20 时 3.7% 的生命周期失去接管），所以注册表用 `GateRecord(verdict, rejects, max_rejects)` 记录拒绝数，`set_gate_budget` 在第一次尝试前**预提交**上限 $R$（每次只用 $\beta/R,\delta/R$）；拒绝数用尽后回到 `gate_coupled_persisted`，接管成功不消耗该预算。

**桥接必须出示帧证书。** 两个原本断开的分量之间相对帧不可观测（本节第 1 段），用 paired/sync/teacher 边把它们粘起来是**断言**而不是观测：`plan_attach` 在 `merges=True` 时要求 `FrameCertificate`（`modality_registry.certify_frame` 产出，绑定票数、`f_max`、ρ、α、锚与证据版本），证书被拒、锚不覆盖或版本不匹配都 `fail-closed`。唯一例外是**全 dynamics 桥**：所有桥接边都是同一冻结 $F$ 版本时，相对帧由 $F$ 直接钉住（§2.2.123 的冻结守卫），不需要投票认证；版本不同则仍等价于两个未认证帧。退役时锚含该节点的证书同时失效，`requires_recertification=True`。

这些规则把本节的三条硬约束变成可检查的元数据操作：边必须有数据支持、断开单点只能 `uncalibrated`、桥接要么有 $F$ 版本要么有可审计的认证凭据。单测 25/25（`tests/test_modality_access.py`，含 `plan_switch` 6 项、`record_switch_outcome` 的判定持久化与 v50 拒绝预算重试、`plan_retire` 的状态清除策略与 `plan_attach` 的零 state 初始化）+ 15/15（`tests/test_modality_registry.py`，含 `certify_frame` 3 项与 `GateRecord` 预算记账）。协议只回答"元数据上能不能接/退役"，不实现 token 路由、不冻结参数、不验证语义，也不估计 $\hat f_{\max}$/$\hat\rho$（由 §2.2.124.2 的校准提供）。

**边界。** 只定共享子空间的帧，不提供 token 对应；没有配对/同步/教师/动力学就没有规范可辨识；$O(K)$ 是模块/项数，不是 FLOPs（§2.15.4）；当前无 3 模态训练实验（只有 v2/v19/v20 的静态 toy）。静态代数核心仍是 §2.2.119 的 G1–G3（Lean `GaugeFreedom`）；本节不新增算术命题，树/森林结论是组合与渐近论证，不是训练可达性证明。


<a id="sec-2.2.141.1"></a>
#### 2.2.141.1 尺度不匹配强制出的帧残差下界（DEV；Lean `ScaleFrameFloor` 已过；生产诊断已接线、`ok` 判据不变）

**动机。** v101 显示同一个估计器在四个读出上都判"没有正交帧"，但其中 `precore` 的残差 .770 与"两侧 RMS 尺度差 3.7 倍"高度重合。若这部分残差是**标量尺度**造成的，那它既不是语义问题、也不是旋转或估计器问题，而是一个可以在配对之前就消除的平凡量。本节把这件事写成命题，并给出生产侧的原因诊断。

**设定。** 配对行 $X,Y\in\mathbb R^{n\times d}$，估计器报告相对残差
$$r(\hat R)=\frac{\lVert X\hat R-Y\rVert_F}{\lVert Y\rVert_F},\qquad \hat R=\arg\min_{R\in O(d)}\lVert XR-Y\rVert_F .$$
记两侧尺度 $s=\lVert Y\rVert_F/\lVert X\rVert_F>0$。

**命题 102.1（尺度下界）。** 对任意 $R\in O(d)$，
$$\lVert XR-Y\rVert_F\ \ge\ \bigl|\lVert Y\rVert_F-\lVert X\rVert_F\bigr|,\qquad\text{即}\qquad r(R)\ \ge\ \frac{|s-1|}{s}.$$

*证明。* $R$ 正交 ⇒ $\lVert XR\rVert_F=\lVert X\rVert_F$（Frobenius 范数在正交右乘下不变）；反向三角不等式给出 $\lVert XR-Y\rVert_F\ge\bigl|\lVert XR\rVert_F-\lVert Y\rVert_F\bigr|$；两边同除 $\lVert Y\rVert_F$ 即得。$\square$

**命题 102.2（等号可达）。** 若 $Y=s\,XQ$（$Q\in O(d)$），则 $\hat R=Q$ 且 $r(\hat R)=|s-1|/s$。⇒ 下界不是松界，它就是"纯尺度关系"的残差本身。反过来，$|s-1|/s=0\iff s=1$：只有相似关系才可能被正交帧精确表示。

**命题 102.3（门限含义）。** 若容差 $\tau<|s-1|/s$，则**任何**正交帧都过不了帧门——这类拒绝与配对内容、旋转、估计器都无关。

**Lean。** `lean-math/LeanMath/InfoTheory/ScaleFrameFloor.lean`：`abs_floor`（反向三角）、`rel_floor`（相对形式）、`scaled_residual_eq`（等号）、`scaleFloor_nonneg`、`scaleFloor_eq_zero_iff`、`gate_blocked_by_scale`、`scaleFloor_mono`（$s\ge1$ 时单调）；`lake build LeanMath` 通过。**不证**：矩阵情形的正交不变性（把矩阵当 Frobenius 内积向量后是标准事实）、SVD 版最优残差 $\min_R\lVert A-R\rVert_F^2=\sum_i(\sigma_i-1)^2$（mathlib 无一般 SVD，未形式化）、以及 $s$ 的估计误差。

**生产诊断（v102，未改 `ok`）。** `model/frame_estimator.py` 的 `FrameEstimate` 新增 `scale`（$=\lVert Y\rVert_F/\lVert X\rVert_F$）与 `scale_floor_rel`（$=|s-1|/s$）；`estimate_relative_frame` 只报不判，`ok`/`reasons` 逐位不变。判读规则：**残差贴着下界 ⇒ 先做尺度归一（两侧各除自己的 Frobenius 范数，无需配对）；残差远高于下界 ⇒ 才是真正的非正交**。

**真实数据检验（v101 的四个 tap，p0h init/nomask）。**

| tap | 残差 $r$ | 下界 $\lvert s-1\rvert/s$ | $s$ | 超出 |
|---|---:|---:|---:|---:|
| final (256) | .339 | .049 | 1.052 | +.290 |
| precore (256) | **.770** | **.733** | **3.749** | +.037 |
| frontend (1024) | .408 | .088 | 1.097 | +.320 |
| teacher pool (768) | .608 | .274 | 1.378 | +.334 |

四条都满足 $r\ge$ 下界（命题 102.1 的实测核对）；`precore` 的 .770 里 .733 是纯尺度，只有 .037 是"形状"差异；其余三个 tap 的拒绝才是各向异性/非正交。把尺度归一后（等价于相似变换拟合）残差分别是 .339/.443/.408/.604 ⇒ **归一化是必要的，但不充分**：没有任何 tap 因此过门。这条同时说明 v101 的"没有帧"不是"忘了归一化 RMS"造成的。

**与门控的关系。** 这条只改变"为什么被拒"的报告，不改变拒绝本身：`residual_tol`、`require_full_rank`、`bad_dirs` 全部不动。它也解释了为什么不能靠放宽 `residual_tol` 让接入通过——下界本身就是数据的性质，放宽阈值只会让真正的帧错位（v53/v54 的错配残差 .165–.607）一起被放过。

**边界。** 只对同一时刻的配对定义；$s$ 用的是两侧 Frobenius 范数，若某一侧已经做过非等距白化，$s$ 会把这些预处理吸收进去（这正是 v88 要求声明 `preprocessing` 的原因）；"超出"不是可加的分解，只是差值，不能读成"各向异性造成的残差恰好是多少"。


<a id="sec-2.2.141.2"></a>
#### 2.2.141.2 语义新模态的对应型接入证据（DEV；置换零已在真实数据上标定、协议已实现；未接前向）

**为什么需要第二条证据路线。** v101/v102 把 G2 的两类失败分开了：正交帧判据在语义模态上**恒拒**（尺度下界 $|s-1|/s$ 与跨半帧差 √2），而**对应**本身在 teacher pool 上是强的（i2t top1 .839）。`plan_attach` 的全部放行路径（投票证书、orth 适配器、free 适配器）都以"存在帧"为前提，因此对没有共同物理帧的新模态只能 `allow_uncalibrated=True`——那是**没有证据**，不是"证据较弱"。本节补一条只证对应、不证帧的路线。

**证据与零分布。** 给定 $n$ 对 $(x_i,y_i)$，令 $\mathrm{top1}$ 为 $y\to x$ 的检索命中率。零分布由把 $y$ 行随机置换 $B$ 次得到，取 $q_{1-\alpha}$ 分位。放行要求
$$n\ge n_{\min},\qquad \mathrm{top1}>\max\bigl(q_{1-\alpha},\,2/n\bigr).$$
v103 在真实 eval1024 上标定（$B$=400、$\alpha$=.05）：零均值 .0009（chance .00098）、$q_{.95}$ .0020–.0029；teacher pool top1 **.839**（lift +.836）通过，`final`/`precore`/`frontend` 的 .000–.002 全拒。

**$n_{\min}$ 由功效曲线标定（v104）。** 把 teacher pool 的配对**稀释**到 $\rho$ 比例正确（其余替换成同批另一行），对每个 $n$ 重复 24 次、每次 $B$=200 次列置换（$Y$ 的行置换等价于相似度矩阵的列置换，故每个 $n$ 只算一次矩阵乘），统计通过率与零信号下的误放率：

| $n$ | $\rho$=1.0 | 0.5 | 0.2 | 0.1 | 0.0（size） |
|---:|---:|---:|---:|---:|---:|
| 32 | 1.00 | 1.00 | .92/.88 | **.46–.54** | 0.00 |
| 64 | 1.00 | 1.00 | 1.00 | **.83–.88** | 0.00 |
| 128 | 1.00 | 1.00 | 1.00 | **1.00** | 0.00 |
| 256/512 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00–.04 |

（$\rho$=0.2/0.1 两列给出 nomask/masked 两个文件的区间；四个学生 tap 在所有 $n$ 与 $\rho$ 下的通过率 0–.12，24 次重复下与名义 $\alpha$=.05 同量级。）⇒ **10% 正确配对在 $n$=128 就有 1.00 功效**，$n$=64 只有 .83–.88、$n$=32 为 .46–.54；因此生产默认取 `min_pairs=128`（原 v103 的 256 是未标定的设计值），多候选接入时按 $\delta/K$ 或升到 256。

**多候选修正（v105）。** 同时筛 $K$ 个候选模态时，单候选的 $q_{.95}$ 不再控制族错误率。按 Šidák 取 $\alpha_K=1-(1-\alpha)^{1/K}$ 的分位，并把 $(\alpha_K,K)$ 写进证据；规划器核对 `evidence.alpha <= 1-(1-alpha)^{1/K}` 且 `evidence.candidates >= K`，否则 `correspondence_level_mismatch`（fail-closed，防止"用单候选 q95 去筛 K 个"）。实测代价（teacher pool、$B$=200、24 次重复）：$\alpha_K$=.0253（$K$=2）时 $\rho$=.1 在 $n$=64 为 **.92**、$n\ge128$ 仍 **1.00**；$\alpha_K$=.0127（$K$=4）时 $n$=128 仍 **1.00**、零信号 0.00 ⇒ **$n$=128 在 $K\le4$ 下仍够用**，瓶颈是弱信号而不是多重比较。

**为什么必须排除"已有帧"。** 若同批配对的跨半帧差 $\le.2$，说明这两条通道本来就有帧关系，必须走 `plan_attach` 的证书/适配器（更强）。允许用对应型证据会让"帧已对齐"被降级标成"只有语义对应"，从而丢掉"旧读出仍然有效"这一事实——这正是 v81 的边界。

**协议（`model/modality_access.plan_semantic_attach`）。** 通过时 `calibration="correspondence"`、`readout_policy="private_until_frame"`、`requires_state_init=True` / `state_init_policy="zero"`；四条 fail-closed：`no_correspondence_evidence`、`correspondence_underpowered`、`correspondence_below_null`、`frame_present_use_frame_path`；语义路径**不桥接**（锚必须在同一分量，否则 `bridge_requires_frame`）且**没有** `shared_trunk_update` 开关（无帧就无从谈"旧读出仍有效"）。`test_modality_access` **55/55**（新增 3 项）。

**证据计算与协议同源。** top1、置换零分位与打包逻辑只有一份实现：`model/correspondence.py` 的 `similarity` / `retrieval_top1` / `permutation_null_top1` / `correspondence_evidence`（列置换，$O(\text{shuffles}\cdot n)$），`tests/test_correspondence.py` 8/8（恒等配对 top1=1、行置换回机会、分位随 $\alpha$ 单调且同 seed 可复现、证据驱动 `plan_semantic_attach` 放行/拒绝、短配对触发 underpowered、拟合读出的零必须同源）。这样 v103/v104 的标定口径与部署口径不会漂移。

**拒绝侧特异性（v110）。** v103 只在**已知正例**（teacher pool top1 .839）上验证过这道门；只在正例上验证过的门，可能对任何输入都放行。用 v100 的**已知负例**复核：真值 region–phrase 配对（同 chain 的 box 特征均值 ↔ 短语特征）在两个真实 ckpt 上跑同一条生产路径（`correspondence_evidence` → `plan_semantic_attach`，$B$=400、$\alpha$=.05、`min_pairs`=128）：留出 `gt` top1 **.000–.0088**（1 次命中/113–137 行，chance $1/n$=.0073–.0088）、零分位 .0146–.0219，全部被拒（`correspondence_below_null`；留出 $n$=113 先报 `correspondence_underpowered`）；train（$n$=294）top1 **.0034**、零分位 .0070–.0102，同样拒绝；两臂的跨半帧差 **1.408–1.411 ≈ $\sqrt2$** 与 v100/v101 一致，故 `frame_present_use_frame_path` 不会误触发。同一 bank 上把 10% 的行替换成对应 $x$（**合成**对应）后 top1 **.099–.102**（$n\ge137$ 的 6 格）并放行（含 $n$=113 的 8 格为 .097–.106） ⇒ 门的拒绝来自数据而不是接线坏了（本 bank 的 GT 配对本身就是噪声，靠"保留 10% GT"造不出正例，正控只能注入）。**判读**：这道门在已知负例上正确拒绝，与 v100 的独立结论（真值配对无实例对应）一致；它不能证明门的功效（那是 v104）或对所有语义模态都可用。**边界**：只复核 1 个 bank（Flickr30k Entities chain，2 个 ckpt、student/native 两侧）、留出 $n$=113 低于 `min_pairs` 故先报 `correspondence_underpowered`、`inject10` 是 wiring 正控不是科学证据。证据：[v110 报告](../experiments/2026-12-16_g4-correspondence-specificity-v110/README.md)、`raw/probe_v110.json`。

**与已有证据的关系。** 它与 v83/v87/v94 的适配器证据是**互斥**的两类：适配器证据回答"能不能把一个同帧信号搬进现有帧"，对应型证据回答"新模态有没有可检索的实例对应"。两者都不能替代投票证书（后者回答"两端是否共享同一物理帧"）。

**边界。** 置换零是 Monte Carlo 分位（$B$ 次），不是解析上界；多候选已按 Šidák 修正（v105），但更弱信号（$\rho<.1$）的功效未测；$n_{\min}$=128 是功效标定值而非定理（$K\le4$、$\rho\ge.1$ 下成立）；不证明语义正确性；`private_until_frame` 只表达"读出必须私有"，不实现路由或冻结。


<a id="sec-2.2.141.3"></a>
#### 2.2.141.3 从对应到帧：语义节点的提升路径（DEV；协议已实现、复用既有证据；未接前向）

**问题。** v103 的语义接入把读出钉在 `private_until_frame`，但**没有出口**：一旦这个模态后来攒够配对、能定出帧，它仍然只能停在私有读出上，接入收益永远汇不进共享 $Z$。本节定义这条出口，并说明它为什么必须比接入更严。

**规则（`model/modality_access.plan_promote`，fail-closed）。**

1. 节点必须存在且未退役；`current_calibration` 只能是 `correspondence` 或 `uncalibrated`（否则 `already_framed`）；
2. 必须出示帧证据：证书 `accepted` + `has_evidence`（v71/v77）且 `covers([node])`（裸票证书 ⇒ `promotion_requires_frame_evidence`，v65：票≠可辨识），或满秩适配器（`adapter.frame.ok`）；
3. `frame_version` 与证据的帧身份不一致 ⇒ `frame_version_mismatch`（v41：帧身份不可互换）；
4. 对应必须仍在：`top1 > max(q95, 2/n)`（v103）⇒ 否则 `correspondence_lost`——提升后共享读出仍要可检索，否则只是把私有读出换成更差的共享读出；
5. 必须显式给 `readout_refit_rows > 0`（v81：换帧后旧读出误差 .0495→1.3511，27×；100 行重拟合才回到 .0523）⇒ 否则 `readout_budget_missing`；
6. 通过时返回 `requires_readout_recertification=True`、`stale_readouts=(node,)`，并把证据版本、重拟合预算与对应读数写进计划。

**读出路线与代价（v107）。** 提升后原私有读出作废，之后有两条合法路线，代价差一个量级（合成 toy，$d$=16、$m$=4、$\sigma$=.05、5 seeds）：

| 路线 | 正交帧 | 带尺度帧（1.4/0.7） | 预算 |
|---|---:|---:|---|
| 陈旧私有读出用在共享坐标上 | **1.512–1.518** | **1.544–1.552** | 禁止 |
| `shared`（帧估计 + 共享读出） | .135 / .078 / .073（$n_{\rm cal}$=16/32/512） | **.157–.184（不收敛）** | $n_{\rm cal}\approx2$–$4d$ |
| 白化 + `shared` | .321 / .088 / .073 | .338 / .089 / .074 | $n_{\rm cal}\ge2d$ |
| `refit`（在 $\hat Z$ 上重拟合） | .292 / .099 / .083 / .075（$n$=16/32/64/256） | .296 / .101 / .084 / .076 | $\approx4$–$8d$ |

地板 .053、提升前私有读出 .075。三条结论：(i) **"只换坐标不换读出"是 29× 地板**，必须禁止；(ii) 正交帧下 `shared` 在 $n_{\rm cal}$=32–64 就回到地板，且不需要任何重拟合；(iii) 非正交帧下 `shared` 卡在 3× 地板（v102 的尺度下界在读出上的表现），白化或 `refit` 修复，而 `refit` 只需 4–8d 行（重拟合的是 $d\times m$ 读出，不是 $d\times d$ 帧，故不需要 $d^2$）。因此协议把 `readout_route` 做成显式二选一：`refit` 要求 `readout_refit_rows>0`（任意帧可用），`shared` 要求 `calibration_rows>0` 且只许配正交帧证据；非法路线 `bad_readout_route`、缺预算分别 `readout_budget_missing` / `calibration_budget_missing`。

**为什么不能自动提升。** 提升的触发条件是"有帧证据 + 对应仍在 + 有重拟合预算"三者同时成立，而前两者都来自外部测量（证书/检索探针），协议层无法自行产生；因此它和 `plan_switch` 一样是**可审计的预演**，由调用方在攒够证据后显式调用，而不是训练循环里的隐式状态迁移。

**与其它计划的关系。** 接入、提升、退役三者的边界：接入证"有没有对应"，提升证"能不能共享帧"，退役证"断掉谁"。提升不改变帧秩（不增删节点），只改变该节点的读出归属；它也不替代证书——证书是提升的**输入**。

**边界。** 只做预演，不执行重拟合（`readout_refit_rows` 只是预算声明，v81 的恢复到 .0523 是 toy 证据，不是保证）；只支持单节点提升，多节点要重复调用、无原子性；不验证提升后误差真的恢复，也不覆盖"提升后旧证书是否失效"（若帧身份变化，按 v41 应另行 `plan_switch`/退役）。


<a id="sec-2.2.141.4"></a>
#### 2.2.141.4 生命周期组合契约：接入 → 提升 → 切换 → 退役（DEV；端到端单测已过）

**为什么需要组合测试。** 前面每个计划都有独立单测，但真实运维是**串行**的：退役会拆分量、拆分量会让旧的桥接证书失效、提升后不能再提升、切换要求两端仍在同一分量。单测都过并不等于这些约束在组合下仍成立——v74/v75 对帧链做过同样的事（估计→环→证书→规划），本节对 G4 的生命周期做一遍。

**场景与断言（`tests/test_modality_lifecycle.py`，3 项）。**

1. **退役拆分量**：`vision–text–audio` 链上退役 `text` ⇒ `plan_retire` 报 `stale_certificates`（锚含 `text` 的证书失效）且 `requires_recertification=True`；执行后得到两个单点分量；此时用 `vision`+`audio` 桥接**无证书** ⇒ `bridge_uncertified`，出示覆盖两端的证书才放行（`merges=True`、帧秩 2）。
2. **语义接入 → 提升**：`plan_semantic_attach` 放行时 `readout_policy="private_until_frame"`；执行接入后 `plan_promote` 用覆盖该节点的证书 + 对应 + `readout_refit_rows=128` 放行，`stale_readouts=(node,)`；再用 `current_calibration="frame"` 提升 ⇒ `already_framed`；退役该节点后 ⇒ `retired_node`。
3. **切换三段门**：同分量 + 同帧身份 + 门禁放行才 `allowed`，并列出被 `supersede` 的旧证书版本；门禁拒绝 ⇒ `gate_joint_failure_evidence`，`record_switch_outcome` 写回 `coupled`，同一 (备用, 帧版本) 再问 ⇒ `gate_coupled_persisted`（v49 的吸收态）；帧身份不同 ⇒ `frame_version_mismatch`；证书不覆盖备用 ⇒ `certificate_anchors_mismatch`。

**世代绑定（v109）。** 组合测试暴露的口子是：证书只绑**节点 id**（`anchors=("audio#0",)`）与 `reference_version`/`frame_version`，**不绑节点版本或注册表世代**；跨注册表重建（同 id、同帧身份）时旧证书仍会被 `covers()` 接受。v109 给 `ModalityRegistry` 加 `epoch`（世代标识，例如 ckpt 摘要或运维批次），给 `FrameCertificate`/`AdapterEvidence`/`LinearAdapterEvidence` 加可选 `registry_epoch`；`plan_attach`（桥接证书与两条适配器路径）、`plan_promote`（证书与适配器）、`plan_switch`（证书）在证据绑定世代时比对，不一致分别返回 `certificate_registry_mismatch` / `adapter_registry_mismatch`。空串=未绑定，保持旧行为（既有实验脚本不受影响）；生产上应在建表时显式给 `epoch`（如 ckpt `sha256` 前缀）。**边界**：绑定是元数据纪律，不是防伪——调用方仍可伪造相同 epoch；它关闭的是"无意的跨世代复用"，不是恶意重放。

**边界。** 测试只覆盖计划层的串行交互，不执行任何 `add_edge` 之外的前向/训练动作；`readout_refit_rows`/`calibration_rows` 仍只是预算声明；不覆盖并发接入（多节点同时提升无原子性）、多注册表迁移；证书**重签**见 §2.2.141.7（节点版本绑定与重签预演）。


<a id="sec-2.2.141.5"></a>
#### 2.2.141.5 读出作用域必须可执行：`private_until_frame` 不是标签（DEV；路由闸门已实现、单测；未接前向）

**问题。** v103 把"语义新模态的读出必须私有"写进 `AttachPlan.readout_policy` 这个**字符串**，v106/v107 把作废的私有读出名放进 `stale_readouts`。两者都是预演（plan），没有任何运行时部件阻止调用方把私有读出当作共享读出使用。而 v107 实测这种"只换坐标不换读出"的误差是地板（.053）的 **29×**（1.512–1.552）。标签不执行，边界就不存在。

**为什么混用是硬错误，不是容差问题。** 设节点 $k$ 的私有读出 $W$ 是在它的私有坐标 $z_k=R_kZ$ 上拟合的，即 $Wz_k\approx y$。把它直接用在共享坐标 $Z$ 上：

$$WZ=WR_k^{-1}z_k\approx R_k^{-1}y
\quad\Longrightarrow\quad
\text{误差}=\|(R_k^{-1}-I)y\| .$$

$R_k$ 为线性等距时（Lean `ReadoutScope.sq_error`）

$$\|R_k^{\top}y-y\|^2=2\|y\|^2-2\langle y,R_ky\rangle .$$

于是**混用项**完全由标签方向与帧的相对位置决定（读出自身的拟合噪声另计，见 v107 的 1.51 略高于 $\sqrt2$）：

| 情形 | $\langle y,R_ky\rangle$ | 相对误差 | Lean |
|---|---:|---:|---|
| 同帧 $R_k=I$ | $\|y\|^2$ | 0 | （定义） |
| **正交帧**（跨半帧差 $\sqrt2$） | 0 | **$\sqrt2$** | `rel_error_sqrt_two` |
| 翻转 $R_k=-I$ | $-\|y\|^2$ | **2** | `rel_error_max` |
| 任意 | $\ge-\|y\|^2$ | $\le2$ | `rel_error_le_two` |

相对形式 $(\|R^{\top}y-y\|/\|y\|)^2=2-2\langle y,Ry\rangle/\|y\|^2$ 见 `rel_error_sq`。**关键**：v101 的跨半帧差 $\sqrt2$ 与这里的正交帧情形是同一个量——v107 的"29× 地板"不是读出侧的调参空间，而是帧缺口在**标签空间**里的再现；只有换坐标（`refit` / 白化 + `shared`）才能消掉它，这正是 `plan_promote` 的 `readout_route` 二选一的存在理由。

**协议（`model/readout_routing.py`）。** 把标签落成状态机：每个节点最多一个有效绑定
`ReadoutBinding(node, readout_id, scope, frame_version, registry_epoch)`，`scope ∈ {private, shared}`；`ReadoutRouter` 持有**当前**共享帧身份 `frame_version` 与世代 `registry_epoch`，并只回答"这次读能不能发生"：

| reason | 条件 |
|---|---|
| `unknown_node` | 没有该节点的绑定 |
| `retired_node` | 节点已退役（退役后也不允许直接重新绑定） |
| `private_scope_blocked` | 共享读请求命中私有绑定（v103：无帧 ⇒ 读出必须私有） |
| `shared_readout_not_private` | 私有读请求命中共享绑定（提升后旧私有读出已作废） |
| `stale_readout` | 读出 id 在 stale 集合中，即使被重新登记也不复活（v106/v107） |
| `registry_epoch_mismatch` | 绑定世代与路由器当前世代不一致（v109） |
| `missing_frame_version` | 共享绑定没有声明它是在哪个帧上拟合的 |
| `frame_version_mismatch` | 绑定帧身份 ≠ 当前共享帧（v41：帧身份不可互换；v107：换帧后旧读出 1.35，重拟合才回 .05） |
| `empty_batch` | 批量读为空 |

**批量语义。** `route_batch(nodes, "shared")` 只要有一个节点不合格就**整批拒绝**并列出全部不合格节点（`blocked`）。这条不是保守，而是正确性：部分聚合会把两套坐标系的读出混进同一个头部，误差按上表逐节点叠加，且事后无法从输出里分辨哪些行被污染。

**写侧与计划同源。** `apply_attach(plan, readout_id)` 只接受 `allowed` 且 `readout_policy=="private_until_frame"` 的 `AttachPlan`；`apply_promote(plan, readout_id)` 只接受 `allowed` 的 `PromotePlan`，把 `plan.stale_readouts` 里的节点的旧读出记入 stale，并按 `plan.frame_version` 绑定共享读出。计划与路由器不共享数据类型之外的东西，但**策略字符串、帧身份、世代三项必须逐字一致**，否则在写侧直接报错——不允许"尽量登记"。

**边界。** 本模块只做访问控制：不计算统计、不改前向、不写注册表，也不判断绑定是否**合法**（那是 `modality_registry` / `modality_access` 的计划回答）。`frame_version` 是路由器级单一身份，不支持多帧并存（多分量各持一帧时需要拆成多个路由器，未实现）；`route_batch` 只保证同批作用域一致，不保证节点在同一连通分量（那是 `plan_attach` 的 `bridge_requires_frame`）；并发提升/退役无原子性（与 v108/v109 同一边界）；退役后重新接入需要新的注册流程（未实现，当前直接拒绝重新绑定）。


<a id="sec-2.2.141.6"></a>
#### 2.2.141.6 提升证据：线性映射能读到对应，但不是共享帧（DEV；真实特征只读，未实现）

**问题。** v106 的 `plan_promote` 要求帧证据（证书或 `frame.ok`），而 v101/v102 说明真实语义模态没有正交帧 ⇒ 真实节点永远停在 `private_until_frame`，提升阶梯在真实数据上不可达。那条"用线性映射代替帧"的捷径能不能走？本节在真实特征上量出三个事实，结论是：**能读到对应，但那是一个私有工件，不是共享帧。**

**设置。** p0h_init 与 c541_A_s100 两个 ckpt，各自 `fit`（4096 对，与 eval 图像**零重叠**）与 `eval`（1024 对）；两个 tap：teacher pool（768，冻结塔池化）与 student Z（256，`final_mean`）。模型类：正交 Procrustes、对角尺度、岭线性（$d\times d$）；两种零分布：v103 的行置换零，以及**打乱配对后重拟合**的零（同一条拟合流程，配对被破坏）。复现见 [v112 报告](../experiments/2026-12-16_g4-linear-promotion-v112/README.md)。

**事实 1：残差最优的映射会毁掉对应。** teacher pool 原始余弦 i2t **.833**（阈值 .0029）；L2 最优岭（$n$=4096、$\lambda$=.1）留出残差 .645 但 i2t 只有 **.376**；正交 Procrustes .433（`FrameEstimate.ok=False`，残差 .709）；去共模后岭 **.609**（残差 .863）；打乱配对零 .0007–.0013。去共模秩扫描 $k$=8/16/32/64/128/256 → .016/.046/.122/.286/.415/.512，**秩越高越接近、但始终低于原始余弦**。⇒ 残差与对应是**两个不同目标**：按残差/`frame.ok` 选映射，会选中最先把 .833 压到 .376 的那个。v106 的 `correspondence_lost` 必要，但证据必须是**映射后**的 top1。

**事实 2：student Z 有对应，但只在有监督线性读出下可见。** raw 与去共模余弦都是 **.001**（=chance），而在**不相交**的 fit 对上拟合的去共模仿射岭，eval 检索 **.125**（p0h）/**.113**（c541），打乱配对零 .0003–.0016 ⇒ 约 **110–125× chance、70–110× 零**；两个方向都对（t2i .123/.112）。秩预算 $k$=8/16/32/64/128/256 → .014/.047/.074/**.111**/.116/.122，即 **25% 的秩拿到 91% 的效果**（≈$d^2/4$ 参数、$n$=16d 对）。这回答了 v100/v101 留下的假设"瓶颈是读出位置"：**信号在，度量看不见**；同一 ckpt 的 teacher pool 是 .833，student Z 保留约 **1/7**。

**事实 3：这个读出是私有工件，不是共享帧。**

- **绑定前处理**：在 `nomask_fit` 上拟合的映射用到 `masked_eval` 上，student 侧塌到 **.005**（同 ckpt，只换输入掩码口径）；teacher 侧不变（.833，塔特征不受掩码影响）⇒ 映射绑定节点的完整前处理，不能当共享坐标。
- **跨半不稳定（除非重正则）**：两半各拟一个映射，$\|A_A-A_B\|_F/\sqrt d$ 在 $\lambda$=1e-4 时 student 3.44、teacher 8.81；$\lambda$=1 时降到 .030/.235，但重正则本身把检索压到 .071/.575 ⇒ 稳定性与可读性冲突。
- **参数预算与 v87 分属两件事**：v87/v94 的 $n\ge d^2$ 是**残差地板**的预算；**对应**只需 $n\approx16d$ 加打乱拟合零。

**拟合读出的样本预算（v116）。** v103 的 `min_pairs`=128 是在**固定特征**上用行置换零标定的（v104 的功效曲线：10% 正确配对、$n$=128 功效 1.00）。但 v112/v113 的读出是**用配对拟合**出来的，此时"评估集大小"（检索候选数）与"拟合集大小"是两笔预算。固定 $\lambda$=1e-3、去共模、$d$=256，扫描 $n_{\rm fit}$（两个 ckpt）：

| $n_{\rm fit}$ | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---:|---:|---:|---:|---:|---:|
| p0h i2t | .0078 | .0117 | .0361 | .0693 | .0996 | **.1250** |
| c541 i2t | .0059 | .0088 | .0244 | .0625 | .0908 | **.1133** |
| 占参照平台 | 5–6% | 8–9% | 22–29% | 55% | 80% | 参照值（仍未饱和） |

⇒ 拟合读出的预算量级是 **$n_{\rm fit}\approx8d$ 到 80%、$\ge16d$ 仍未饱和**；v103 的 128（=0.5d）只值参照平台的 5–6%，比 chance（.001）只高 6–8 倍。因此 `CorrespondenceEvidence.n_pairs`（评估集）**不能**替代 `readout_fit_pairs`（拟合集，v113）：生产上拟合读出的对应证据必须按 $n_{\rm fit}/d$ 报预算，不能复用 128。

**$d$ 的影响（同一探针扩到 teacher pool，$d$=768）。** 曲线**非单调**：128/256/512/1024/2048/4096 → .1445/.1387/.0713/.1963/.4258/.5596。$n<d$ 区间由正则主导（映射接近缩放恒等，检索反而受益），$n$=512 处最差，$n\ge2d$ 才单调上升且到 5.3d 仍远低于原始余弦 .738。因此"8d"是 **$d$=256、$n\ge0.5d$ 区间**的陈述，不能按比例外推到 $n<d$ 的欠定区。

**协议含义。**

1. 对应证据必须在**节点自己的读出过程之后**计算，并记录读出过程（中心化、映射类、$\lambda$、秩）与 $n_{\rm fit}$（v116 给出它的量级：8d 到 80%、16d 仍未饱和）；v103 的口径是"给定特征上的检索"，对"拟合出来的特征"不成立。
2. 零分布必须**重跑同一拟合过程**（打乱配对后重拟合），否则门测到的是映射容量而不是节点对应。
3. `plan_promote` 的帧证据要求**保持不变**：线性映射不构成帧，不能升到共享读出；它只能支撑"私有读出仍可读"，即 `private_until_frame` 的维持，而不是提升。若将来要允许"线性共享坐标"，那会改变所有既有读出依赖的度量，必须另立契约（v81/v107 的 refit 只是给该节点重拟合读出，不是共享帧）。

**协议落地（v113）。** `CorrespondenceEvidence` 新增 `readout_fit_pairs`（拟合读出用掉多少配对；0=固定变换如居中/白化）与 `null_source`（`row_permutation` | `shuffled_fit`）；`plan_semantic_attach` 与 `plan_promote` 在 `readout_fit_pairs>0` 而 `null_source≠"shuffled_fit"` 时一律 `correspondence_null_mismatch`。`correspondence_evidence()` 仍只算行置换零（它不知道拟合流程），拟合读出的零必须由调用方用**同一流程**在打乱配对上重跑，并显式声明；非法 `null_source` 直接 `ValueError`。`test_correspondence` 8/8（新增 2 项：接入的放行/拒绝与非法值、提升的拒绝与放行）。

**边界。** 两个 ckpt、Flickr30k eval1024、每图一条 caption、只测 mean-pool 口径；`.125` 是 top1 而非任务收益，不证明下游可用；打乱配对零只做 3 次；$n$=4096 是本地可得的最大配对量（$n>16d$ 的收益未测，teacher 侧 5.3d 仍在涨）；不覆盖 token 级或非线性读出；`masked_eval` 那一格是预处理不匹配而非掩码消融（没有 masked fit 文件）；v116 只扫 $\lambda$=1e-3 与 $d$=256，且"参照平台"取本地最大 $n$、该点仍未饱和（2048→4096 涨 24–26%）。


<a id="sec-2.2.141.7"></a>
#### 2.2.141.7 证据重签：证书必须绑定**节点版本**（DEV；协议已实现、端到端单测；未接前向）

**问题。** v108 的组合测试与 v109 的世代绑定留下同一条边界：证书只绑**节点 id**（`anchors`）、`reference_version`、`frame_version`、`registry_epoch`，**不绑节点版本**。`epoch` 是整表粒度——局部升级（只换一个节点的编码器 / 适配器版本、`epoch` 不变）它看不见，旧证书仍会被 `covers()` 接受。真实运维里"换一条通道的编码器"远比"重建整表"常见，所以这个口子必须关。

**协议（v114）。**

- `FrameCertificate.node_versions`：签发时绑定被认证节点的版本（`certify_frame(..., node_versions=...)`），只允许绑**锚内**节点（否则 `ValueError`——给锚外节点绑版本只会误导审计）；空 = 未绑定（旧行为）。
- `version_mismatches(versions)`：给出绑定版本与当前不一致的节点；**节点消失也算不一致**（它的帧证据同样失效）。
- 三个计划（`plan_attach` 的桥接路径、`plan_promote`、`plan_switch`）在绑定时比对，不一致 ⇒ `certificate_node_version_mismatch`。
- **重签预演** `plan_resign(reg, certificate)`：只回答"要不要重签、新证书该绑什么"，不签发证书。四种结论：`certificate_unbound`（旧证书无从判断 ⇒ 必须重签，fail-closed）、`anchor_missing`（锚里的节点已不在表里）、`node_version_changed`（列出 `stale_nodes` / `unchanged_nodes`）、`up_to_date`。需要重签时 `must_reframe=True`：**协议无法判断"版本变化是否保持帧"，因此不继承旧帧证据**（与 v82 的"主干更新必须重认证"同一条纪律）；`bind_versions` 给出新证书应绑的 `(node, version)`，调用方拿它去 `certify_frame`。

**为什么不是"把 `epoch` 换得更细"。** `epoch` 的语义是"整表是哪一代"，同一代内各节点各有版本；把 `epoch` 换成逐节点版本会让"换世代"和"局部升级"混进同一个字段，且既有证书无法区分二者。两条绑定**互补**：`epoch` 防跨表复活（v109），`node_versions` 防同表内局部升级（v114）。

**持久化（v115）。** v109 的 `epoch` 只活在内存对象上：`to_dict()` 里没有它，于是忠实保存/重载后 `epoch` 变回 `""`，所有绑定世代的证书被 `certificate_registry_mismatch` **误拒**（可用性损失）；更糟的是"重载后忘记重设"的表会让 v109 的保护**静默失效**（空串=未绑定）。v115 把 `epoch` 写进 `to_dict` / `from_dict`（缺失时按 `""` 读，向后兼容旧文件）。实测：同世代重载后桥接证书仍放行，把 `epoch` 改成 `gen-2` 的重载则拒绝。`test_modality_registry` 18/18（新增 1 项；同时清掉两处同名重复定义——后者静默覆盖前者，原"17/17"里实际只有 15 个不同用例）。

**边界。** 绑定是**元数据纪律**不是防伪（可伪造相同版本号）；它关闭的是"无意的版本漂移"，不是恶意重放。`plan_resign` 不签发、不验证新证据（验证在 `certify_frame`），也不覆盖"重签期间旧证书是否继续生效"的时间窗语义——当前是不一致即拒、没有宽限期；并发重签无原子性。


<a id="sec-2.2.141.8"></a>
#### 2.2.141.8 批量计划的顺序预演：单个合法 ≠ 连在一起合法（DEV；协议已实现、端到端单测；未接前向）

**问题。** 到 v116 为止，每个计划都只对**当前**注册表做预演；真实运维是一串操作（先退役再接入、批量接两个节点、接入后立刻切换）。单个计划各自 `allowed` 并不代表连起来合法：先退役再接入会让第二份计划的支持边指向已退役锚；同一 id 接两次在应用时才抛"已注册"；重复边同理。v108 的三段串行是用**手写顺序 + 当场重算**覆盖的，没有把"一批计划"本身变成可预演的输入。

**协议（v117）。**

- **计划必须可重放**：`AttachPlan` 新增 `node_spec=(name, instance, version, kind)` 与 `supports=((anchor, support, evidence_version), …)`。没有这两项，计划只能当注释读、不能当审计记录；旧计划（空 `node_spec`）在序列预演里报 `unsupported_step`，不假装能重放。
- **`plan_sequence(reg, plans)`**：在 `to_dict`/`from_dict` 的忠实副本（含 `epoch`，v115）上按给定顺序应用，返回 `SequencePlan(allowed, reason, failed_index, failed_reason, applied, steps, components_before/after)`。四种拒绝：
  - `step_rejected`：该步在生成时就被拒（`allowed=False`），`failed_reason` 是它自己的 reason；
  - `conflict`：该步在**当时的模拟状态**上应用失败（重复注册 / 指向已退役锚 / 重复边），`failed_reason` 是注册表抛出的原因；
  - `unsupported_step`：提升 / 切换 / 降级切换这类**没有注册表写回**的计划（校准状态与门禁判定在表外），或旧计划缺 `node_spec`；
  - `empty`：空序列。
- **只预演、不改真实表**：调用方确认后按预演顺序逐条执行。

**为什么不做自动回滚。** "事务"要把提升 / 切换的外部状态（校准、门禁判定）也纳入边界，而那些状态**不在注册表里**；假装能回滚会给出比现状更强的保证。因此本层只回答"这批计划在什么顺序下会在第几步失败、失败后的分量长什么样"，原子性留给调用方。

**边界。** 只覆盖 `AttachPlan` / `RetirePlan`；`conflict` 的判定依赖注册表自身的 fail-closed（`add_modality` 重复、`add_edge` 退役/重复），不是重跑证据门；因为应用的是**已放行**的计划（证书、版本、对应都在生成时检查过），模拟表只改变结构、不改变证据，所以序列预演不重检证据；并发（多进程同时改同一张表）仍不在范围内。


<a id="sec-2.2.141.9"></a>
#### 2.2.141.9 读出的跨 ckpt 可移植性：失配几乎全在均值（DEV；真实特征只读，未实现）

**问题。** v112/v116 的拟合读出是在**单个 ckpt** 上拟合的。部署上它能不能跨 ckpt 复用？v81 的合成 toy 说"更新共享主干后旧读出误差 .0495→1.3511（27×），必须重拟合"，v106 因此要求提升带 `readout_refit_rows>0`，v111 的路由器把世代 / 版本做成硬门。这些结论在真实特征上有多强？

**设置。** ckpt A = `p0h_init`，ckpt B = `c541_A_s100`（同 init + 100 步训练）；两者的 fit（4096 对）与 eval（1024 对）**图像完全同序**，所以跨 ckpt 配对合法。student tap（$d$=256）与 teacher pool（$d$=768，冻结塔——两 ckpt 特征逐位相同，作**管道正控**）。四臂（全部去共模岭）：in-ckpt、cross（用**目标 ckpt 自己的均值**居中）、cross（用**源 ckpt 的均值**居中）、打乱拟合零。

**结果（i2t，$d$=256）。**

| $\lambda$ | in-A | in-B | cross（B 均值） | cross（A 均值） | 零 |
|---|---:|---:|---:|---:|---:|
| 1e-4 | .1221 | .1084 | .0703 | .0029 | .0010 |
| 1e-3 | .1250 | .1133 | .0752 | .0029 | .0020 |
| 1e-2 | .1211 | .1133 | .0977 | .0059 | .0010 |
| 1e-1 | .1006 | .0957 | **.1025** | .0020 | .0000 |
| 1 | .0713 | .0693 | .0762 | .0020 | .0020 |

teacher pool 的 `cross ≡ in`（.55–.61）⇒ 管道正确。

**判读。**

1. **跨 ckpt 迁移保留 66–102%**（$\lambda\ge$1e-3 时 .075–.103 vs .100–.125）：100 步训练没有把帧转到"必须重拟合"的程度。v81 的 27× 是**全局旋转** toy，不是真实的小步漂移。
2. **失配几乎全在均值**：同一映射若用源 ckpt 的均值居中目标，立刻塌到 chance（.002–.006）；换成目标自己的均值就恢复（λ=.1 时 cross **.1025**，in-A/in-B 为 .1006/.0957）。$\lambda$ 越大迁移越好（映射更接近缩放恒等，对帧变化不敏感）。

**协议含义。** `plan_promote` 的 `refit` 路线（v106/v107）在**帧变化**时必要；但当漂移只是均值平移时，**重居中**（$d$ 个数）就能拿回大半，比重拟合（$d\times m$）便宜。当前协议**没有** recenter 路线，也不凭这两点加：判"是否只是均值漂移"需要独立的漂移测量，否则会把真实帧变化当成平移"治好"。v111 的硬门（帧身份 / 世代不一致即拒）仍然正确——它拦的是"未经检查就继续读"。

**边界。** 两个 ckpt（同 init、100 步）、单 dataset、mean-pool、线性去共模读出；更长训练、更大漂移、跨架构 / 跨 pretrain 迁移未测（预期更差）；"重居中够用"是**观测**不是判据。

**漂移的几何（v119）。** 上面的"失配几乎全在均值"只由行为证据推出；本节直接量几何：把同一批图像在两个 ckpt 下的表示当配对、各自用自己的 fit 均值居中，`estimate_relative_frame` 给出 A→B 的相对帧。

| tap | side | 去均值后残差 | 尺度 $s$ | 到恒等帧距离 | 跨半差 | 原始漂移 |
|---|---|---:|---:|---:|---:|---:|
| student | image | **.4973** | **.7787** | **.2991** | .3155 | .5130 |
| student | text | **.5906** | **.6560** | **.2446** | .1934 | .5033 |
| teacher | image | .0085 | 1.0000 | .0141 | .9576 | .0097 |
| teacher | text | .0003 | 1.0000 | .1748 | .9443 | .0000 |

teacher 两行是**正控**（两 ckpt 特征逐位相同）：残差 .0085/.0003 说明管道正确；同时它们的"到恒等帧距离"（.0141/.1748）与跨半差（.96/.94）说明**数据完全相同时旋转在退化子空间里不可辨识**（v65 的老问题），所以这个距离必须配跨半可复现性一起读。

**修正 v118 的初判。** 学生侧去均值后仍是**全局线性变化**（尺度缩到 .66–.78、到恒等帧距离 .25–.30、非等距残差 .50–.59），不是恒等。那为什么迁移还保留 66–102%？因为迁移臂在 $\lambda$ 较大时读出接近**缩放恒等**，而余弦检索对"被检索的两侧同时受同一个全局线性变换"不敏感（$\lambda$=1e-3 时读出是一个真映射，旋转就咬得住，只剩 66%）。正确的说法是：**均值是唯一被验证"单独恢复即可救回"的因素**，帧与尺度确实在变；"重居中够用"不能推广成"漂移只是平移"。

---

<a id="sec-2.2.123"></a>
#### 2.2.123 动力学定帧：冻结共享动力学作为无配对参考（DEV，Lean `DynamicsGauge` 线性核心已过；CPU toy 已过；未实现）

**动机。** §2.2.141 的边仍需要配对/同步/教师。机器人自身还有第三种参考：**动作与观测的动力学**。同一个物理动作在所有模态上产生后果；若所有模态共用同一个动作条件动力学，则相对帧必须与整族动力学交换。这给出一条**无配对**的定帧路径，尤其适合只有动作-观测序列、没有跨模态配对的新模态。

**形式。** 设物理状态 $s$ 在共享图卡 $\phi(s)$ 中演化，$\phi(s')=F(\phi(s),a)$；模态 $k$ 的帧为 $R_k$，$z_k\approx R_k\phi(s)$。若所有模态共用同一个 $F_\theta$，则模态 $k$ 上的观测必须满足
$$
z_k'=R_kF_\theta(R_k^{-1}z_k,a)
\quad\Longrightarrow\quad
R_kF_\theta(\cdot,a)=F_\theta(\cdot,a)R_k,\ \ \forall a.
$$
残差为零时，$R_k$ 必须与整族动力学交换。

**T1（线性可控；Lean `eq_one_of_commute_of_reachable_top`）。** 设 $A\in\mathbb R^{d\times d}$、$B\in\mathbb R^{d\times m}$，$(A,B)$ 可控，即
$$
\bigvee_{k\ge0}\operatorname{im}(A^kB)=\mathbb R^d .
$$
若 $R$ 满足 $RA=AR$、$RB=B$，则 $R=I$。**证明**：$RB=B$ ⇒ $R$ 在 $\operatorname{im}B$ 上恒等；若 $R$ 在 $\operatorname{im}(A^kB)$ 上恒等，则对 $w=A^kBv$ 有 $R(Aw)=A(Rw)=Aw$，故在 $\operatorname{im}(A^{k+1}B)$ 上恒等；归纳得 $R$ 在可达子空间上恒等，由可控性为 $\mathbb R^d$。证明不要求 $R$ 正交或 $A$ 可对角化。

**T2（可控性必要；Lean `reachable_zero_action`）。** $B=0$ 时可达子空间为 $\bot$：没有动作就没有参考，任意与 $A$ 交换的 $R$ 都满足条件。因此“丰富”不是修辞，是前提。

**“丰富”的精确含义。** 线性：$(A,B)$ 可控。非线性控制仿射 $\dot z=f_0(z)+\sum_i a_i f_i(z)$：若 $\{f_i\}$ 生成的 Lie 代数在每点张满切空间（bracket-generating），则与所有流交换且固定 $f_i$ 的微分同胚是恒等（Sussmann 型，**DEV 候选，未 Lean**）。数据层面：动作序列要**持续激励**；机器人只会直走时动作子空间小，可达集低维，残差规范更大。**采集策略决定规范可辨识性**。

**残余规范 = 动力学的对称群。** $\{R:RF(\cdot,a)=F(\cdot,a)R\ \forall a\}$ 是一个群：通用动力学为平凡群；左右对称身体含镜像；可互换的同构肢体含置换。规范只能定到对称群，不能定到 $I$。这正好解释多手多脚：同构的两只手在动力学上本来就不可区分，分开它们靠 assignment/slot 身份，不是规范项。

**实现方案（未实现）。**
1. **阶段 0**：在锚模态/已有模态上用动作-观测序列训练 $F_\theta$，然后**冻结**；或使用外部物理/预训练世界模型。
2. **阶段 1**：新模态只训 Z 之前的前端 $P_{K+1}$，损失
$$
\mathcal L_{\rm dyn}=\sum_t\big\|F_\theta(z(t),a_t)-z(t+1)\big\|^2 ,
$$
$F_\theta$ 不接收梯度。
3. **阶段 2**：用 $H$ 步动作序列 rollout，$\mathcal L_{\rm roll}=\sum_h\|F_\theta^{(h)}(z(t),a_{t:t+h-1})-z(t+h)\|^2$；长程放大不交换分量，也让“单步等变”更难作弊。
4. **阶段 3**：只在动作可控且跨模态共享的子空间上加损失（共享投影 $P_{\rm sh}$，带秩/能量下限）；私有内容不进入，避免违反 §2.3 的“只对齐可预测信息”。
5. **阶段 4**：验收新模态的 identity/Procrustes 间隙、闭环误差、动作激励度、旧模态逐位不变。

**无配对路径：U → D → P。**

| 轨道 | 需要什么 | 能得到什么 | 不能宣称什么 |
|---|---|---|---|
| U | 只有本模态数据 | 自洽、本模态 decoder、闭环误差 | 跨模态帧、语义对齐 |
| **D（本节）** | U + 动作序列 + 冻结 $F$ | 帧对齐到旧模态，**模动力学对称群** | 语义正确、token 对应 |
| P | D + 配对/同步/教师 | 语义帧 + 帧对齐 | token 对应、开放词表 |

D 轨把 U 从“自洽但孤立”提升到“与旧模态同帧”，不需要配对语料。**接入协议**：旧 encoder/trunk/$F$/共享端/decoder 全冻结；新模态只训 Z 之前的前端；新 token 路由隔离（不进入旧序列）；旧模态 Z 逐位或 $\le10^{-6}$ 不变；$F$ 版本、参考版本、全局帧进 checkpoint。

**最小验证（dynamics-gauge-toy，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy/README.md)）。** 2D 线性、$R_0=R(40^\circ)$、$A=0.9R(12.5^\circ)$、$B=I$、1200 步 Adam、无噪声；只训 $P$，判据是 $Q=PR_0$ 与 $I$ 的 Frobenius 距离。

| 变体 | $Q$ | $\lVert Q-I\rVert_F$ | 判读 |
|---|---|---:|---|
| 解析 $F$ | $I$ | **0.0000** | 正对照：冻结 $F$ 把帧定到 $I$ |
| 学习 $F$（只在模态 1 上训后冻结） | $I$ | **0.0000** | realistic 正对照通过 |
| $F$ 与 $P$ 联合训练 | $R(20^\circ)$ | 0.5339 | $F$ 吸收一半旋转，损失仍为 0 |
| $B=0$ | $R_0$ | 0.9674 | 不可辨识 |
| $B=e_1$、$A=\mathrm{diag}(1,2)$ | $\mathrm{diag}(1,.71)$ | 0.2902 | 未激励方向保留残余规范 |
| $A=I$、$B=e_1$ | $\begin{pmatrix}1&-.622\\0&.71\end{pmatrix}$ | 0.6867 | 第一列被 $B$ 固定、第二列自由 |

结论：T1 在解析与学习 $F$ 下都机器精度成立；T2/持续激励是硬前提；**联合训练的 $F$ 会把帧吸收一半**，实测了“$F$ 必须冻结/版本化”；残余规范是动力学的对称群，不能定到 $I$。toy 只覆盖 2D 线性、全观测、无噪声；不含 MLP/非线性、部分观测、多步 rollout 与真实数据。

**扩展验证（dynamics-gauge-toy-v2，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v2/README.md)）。** 在 v1 基础上测四件事：三模态共享同一个冻结 $F$（$R_2=R(40^\circ)$、$R_3=R(-25^\circ)$）、观测噪声（$\sigma=0.01/0.05$）、$H=4$ rollout、非线性 MLP $F$。结果：三模态独立/联合训 $Q_2,Q_3$ 均到机器精度；噪声 $Q$ 误差 $1.3\times10^{-4}/3.3\times10^{-3}$；rollout 仍为 0；MLP $F$ 的 $Q$ 误差 $5.1\times10^{-5}$（探索性，非线性 bracket-generating 未证明）。含义：**一个冻结 $F$ 可同时定住 $K-1$ 个相对帧**；动态接入不需要为每对新模态重建动力学；噪声只抬地板、不被放大。边界：2D、线性为主、星型而非 partial overlap/树；未测动作噪声/过程噪声。

**部分重合验证（dynamics-gauge-toy-v3，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v3/README.md)）。** 状态 = 共享 2D + 私有 1D；A/B 观测完整 3D，C 只观测共享 2D；冻结 $F$，只训 C 的 $3\times2$ 前端。结果：完整边 B 的 $Q$ 误差 0；C 的**共享误差 0、私有误差 1.0**（正确：规范只在共享子空间可辨识）；C 完整观测对照 $Q$ 误差 0；动作只驱动私有 $p$、共享 2D 不可控时，**共享误差 0.623**、损失 0.346（不可辨识）。含义：**每条边只在自己的共享子空间定帧，私有补集应保持自由**；per-edge 门禁必须同时报共享误差与私有误差；共享动作是定帧前提。

**失败模式。** (i) $F_\theta$ 与 encoder 联合训练 ⇒ $F$ 可学成对 $R$ 等变，把帧藏进去（与低秩 $W$ 的核同类漏洞）；(ii) 动作编码逐模态 ⇒ 动作编码器吸收 $R$，动作必须是**共享的非内容条件**；(iii) 部分观测 ⇒ 只在可观/可控子空间可辨识；(iv) 对称身体 ⇒ 残余对称群；(v) $B=0$ 或动作单维 ⇒ 不可辨识；(vi) 私有内容未拆分 ⇒ 动力学项会把私有内容逼成共享。

**$B=1$ 与代价。** 单条轨迹的单步/多步损失不依赖跨样本统计；线性 $F$ 每步 $O(Hd^2)$，小 MLP 同量级；无新增队列。可在 tiny/small CPU 先验证，再接 0.3B。

**Lean。** `lean-math/LeanMath/Encoder/DynamicsGauge.lean`：`reachable`、`reachable_zero_action`（T2）、`commute_pow`、`eq_one_of_commute_of_reachable_top`（T1）；单文件 `lake env lean` 通过、全量 `lake build` 18704 jobs 通过，无 `sorry`/`axiom`。**不证明**非线性 bracket-generating、优化可达、persistent excitation、残余对称群、部分观测、动作共享或任何训练收益；本节未实现、未训练。


<a id="sec-2.2.123.1"></a>
#### 2.2.123.1 一致性损失：零集、rollout、塌缩排除与掩码边界（DEV；Lean `DynamicsLoss` 已过；生产函数默认关闭）

**损失。** 设新模态前端输出 $z_t=P(x_t)$，$F_\theta$ 为冻结的共享转移（G1 模块），动作 $a_t$ 作用于 $t\to t+1$。定义
$$
\mathcal L_H(P)=\frac1H\sum_{h=1}^{H}\mathbb E_t\Big\|M\big(F_\theta^{(h)}(z_t,a_{t:t+h-1})-z_{t+h}\big)\Big\|^2,
\qquad
F^{(h)}=F(\cdot,a_{t+h-1})\circ\cdots\circ F(\cdot,a_t),
$$
$M$ 是共享子空间行投影（$M=I$ 为全空间）。生产默认 $H=1$、$M=I$。

**L1（rollout 不扩张零集）。** 对任意 $M$、无噪声、$F$ 精确时，$\mathcal L_H(P)=0\iff$ 每个 $h$ 项为 $0$；$h=1$ 项即单步 $M$-残差为零，而单步成立时对 $h$ 归纳得所有项为零。因此 **$H>1$ 不改变可辨识性**，只改变优化条件：不交换分量在 $h$ 步后按 $A^h$ 放大，噪声与 $F$ 的模型误差也被一起放大。这与 v8 一致（rollout 分数 AUC 0.884 < 时间平均 0.964）。$H>1$ 只在"单步残差被噪声淹没且 $F$ 误差可控"时有意义。

**L2（零集 = 残余规范群）。** 若数据由 $z_t=R_k\varphi_t$、$\varphi_{t+1}=F(\varphi_t,a_t)$ 精确产生，则 $\mathcal L_1(P)=0\iff R_kF(\cdot,a)=F(\cdot,a)R_k$ 对所有被激励的 $a$ 成立；$M=I$ 且 $(A,B)$ 可控时由 T1 得 $R_k=I$。损失与 T1 是同一命题的损失版与代数版，不额外提供语义对齐。

**L3（常值前端塌缩：条件与排除）。** 若前端塌缩为 $z_t\equiv c$，则 $\mathcal L_H=0\iff F(c,a)=c$ 对所有出现的 $a$ 成立。线性 $F(z,a)=Az+Ba$ 下两个动作同时满足固定点条件，相减得
$$
B(a_1-a_2)=0 .
$$

| 情形 | 是否存在常值零损失解 | 结论 |
|---|---|---|
| $A=I$、$B=0$（**G1 初始化**） | 存在，任意 $c$ | $\mathcal L$ 退化为 $\mathbb E\|z_t-z_{t+1}\|^2$，**单独启用会在初始化即塌缩** |
| 动作恒定 $a_t\equiv a_0$ | 存在当且仅当 $(A-I)c=-Ba_0$ 有解 | 机器人静止/单动作采集时无定帧力 |
| $\operatorname{rank}\big(B(a_t-\bar a)\big)\ge1$ | 不存在 | 塌缩被排除，动作项提供反塌缩力 |

与 T2 同源：$B=0$ 时既没有参考也没有反塌缩力。**生产门禁**：$F$ 未训练（$B=0$ 或 MLP 恒等初始化）或动作无激励时，损失只返回退化标志、不产生梯度，不静默训练。

**L4（掩码双边）。** $M$ 只测共享方向：(i) $M$ 秩不足 ⇒ 零集扩张为 $\{R:(I-M)(RF-FR)=0\}$，被漏掉的方向保留残余规范；(ii) $M$ 纳入私有方向 ⇒ 私有内容被迫满足共享动力学，被压成可预测分量（失败模式 vi）。因此 $M$ 必须有秩/能量下限，并与 v3 的 per-edge 门禁一样同时报共享误差与私有误差。

**L5（$F$ 必须冻结）。** 若 $F$ 与 $P$ 联合训练，$(P,F'=RFR^{-1})$ 同样零损失；v1 实测联合训练把帧吸收一半（$Q=R(20^\circ)$）。生产实现用**硬检查**而非静默 detach：`freeze_transition=True` 时若 $F$ 仍有可训练参数就报错，避免把违规路径当成正常路径。

**$B=1$ 与代价。** 损失只沿时间轴，不依赖跨样本统计；线性 $F$ 每步 $O(d^2)$、$H$ 步 $O(Hd^2)$，MLP 同量级。按 $1/H$ 归一，使 `weight` 不随 $H$ 漂移；坐标上取平均（每坐标 MSE），与 $\lVert\cdot\rVert^2$ 只差常数因子 $d$，使 `weight` 不随维度漂移。

**生产实现（`model/optin/dynamics.py` 的 `dynamics_consistency_loss`，默认关闭、训练入口未接）。** 接口：`(F, z[B,T,d], actions[B,T-1,m])`，可选 `horizon` / `projector[d,d]` / `freeze_transition` / `min_action_rank`；返回 `(loss, info)`，`info` 含 `degenerate`、逐 $h$ 项、`action_rank`、`image_rank`。守卫实现：`centered = a_t-\bar a` 的 $[N,m]$ 小 SVD 给 `action_rank`，线性 $F$ 用 $\operatorname{rank}(B V)$（$V$ 为 $A_c$ 行空间基）给 `image_rank`，避免每步 $O(Nd^2)$ 的 $[N,d]$ SVD；MLP 用反转动作序列的敏感度代替（$\le$ 一次前向）。退化时返回与图相连的零（`z.sum()*0`），不产生梯度。

**冒烟（2026-12-15，11/11；[脚本](../experiments/2026-12-15_dynamics-gauge-module/loss_smoke.py)、[结果](../experiments/2026-12-15_dynamics-gauge-module/raw/g1_loss_smoke_results.json)）。** 正确帧 $0.0$、$30^\circ$ 错帧 $0.0713$；$H=4$ 正确帧仍 $0.0$、错帧 $0.1452$（项 $0.0713/0.1135/0.1831/0.2130$）；$B=0$ 时最优常值前端损失 $0$、守卫 `image_rank=0` 退化；$B=I$ 时最优常值前端仍有 $0.5306$（每坐标 $0.2653$）、守卫不退化，与解析 $\mathrm{Var}(Ba)$ 逐位一致；共享 2D+私有 1D 下 mask 后 $0.0$、全空间 $0.4050$；冻结守卫报错；动作恒定 `action_rank=0`、rank-1 动作在 `min_action_rank=2` 下退化；`horizon` 超长报错；$B=1$ 反向 `grad_max` 0.0739 且 $F$ 参数梯度全为 `None`。仍是 2D/3D、合成动作、CPU；**不证明训练收益**。

**Lean。** `lean-math/LeanMath/Encoder/DynamicsLoss.lean`：`fixed_point_action_image_eq`（常值塌缩 ⇒ 两动作 $B$-像相同）、`no_common_fixed_point_of_action_image_ne`（动作像不同 ⇒ 无常值零损失解）、`identity_fixed_iff`（$A=I$ 时常值解 $\iff Ba=0$）、`sum_nonneg_eq_zero_iff`（非负项和为零 $\iff$ 每项为零，L1 的代数核）；`lake build` 18820 jobs 通过，无 `sorry`/`axiom`。**不证明**优化可达性、$M$ 的秩选择、MLP 非线性或任何训练收益。

---

<a id="sec-2.2.124"></a>
#### 2.2.124 故障隔离与动态输入输出：隔离可证、补偿有界（DEV，复用 §2.15 与 `ModalDropoutViews`；未实现）

**问题。** 输入与输出集合不应固定：一只手臂的触觉 encoder 与动作 decoder 同时坏掉时，其他模态的输出准确性不应受影响。这要拆成三种故障与两层要求。

| 故障类型 | 表现 | 机制 |
|---|---|---|
| 缺失（absent） | 没有输入/输出，或明确不可用 | validity=0 / missing token / 缺 decoder |
| 静默损坏（silent corruption） | 有输出但内容是错的 | 可靠性估计；validity 不够 |
| 退役/替换（retire/replace） | 永久移除或换新硬件 | 模态注册表 + 版本化 + 重接入 |

两层要求必须分开：**隔离（isolation）**——坏模态不能污染其他输出，这是计算图可达性问题，**可证**；**补偿（compensation）**——其他输出仍准确，受信息论下界约束，**不可证**，只能承诺优雅退化。若某内容只有坏模态携带，任何模型都补不回来。

**输入侧：缺失。** §2.15 的 reader 已支持非空/全空/无效源，Lean `weight_invalid`、`empty_read_zero`、`invalid_content_irrelevant`。前提：**score 不读被排除内容**。实现要求：mask 在 softmax 之前；无效 token 用固定 missing embedding 或根本不进序列；不用 top-k/ANN 先选后读。训练侧用 `ModalDropoutViews`（已有）做 modality dropout，让“任何子集可前向”从接口能力变成实际能力。

**输入侧：静默损坏。** 坏 encoder 可能输出“看起来合法”的 Z，validity 抓不到。需要可靠性分数作为非内容控制进 reader：(i) 自洽——该模态自己的闭环误差；(ii) 跨模态一致——其他模态对它的预测误差；(iii) 健康元数据（时间戳、丢包、饱和）。低于阈值排除；安全关键动作 fail-closed。可靠性是学出来的检测器，本身会错，不能只靠它。

**输出侧：decoder 与动作。** per-modality decoder 只读 Z 与自身参数，坏一个不影响其他 decoder；但**闭环反馈**会把 decoder 输出写回 Z，这是故障传播路径，必须门控：只有 valid、闭环误差在阈内、跨模态一致通过的输出才允许写回，否则该模态反馈旁路。动作侧要求**状态估计与动作输出分离**：per-actuator validity mask；坏手臂不接收动作，其他关节照常；状态仍可由视觉/触觉估计；两者都坏时标 "dark"（状态 unknown、动作禁用），不得用平均/预测动作填补。训练侧用 decoder dropout，防止共享 Z 与某个 decoder co-adaptation。

**动态集合的工程能力。** (i) 模态注册表（type、instance、version、spec、health）；(ii) validity/type/timestamp/version/reliability 作为非内容控制；(iii) 路由隔离：旧 query 不读新/坏 source，新 token 不进旧序列，SSM 段首重置（当前未实现，是硬缺口）；(iv) missing token / unknown 槽（缺失是显式状态，不是零向量）；(v) 版本化 checkpoint（注册表、全局帧、共享端版本、参考版本、可靠性校准）；(vi) $O(K)$ 模块，增删模态不改计算图结构。

**与规范的关系。** 规范是 **Z 的属性**，不是运行时输入集合的属性：缺一个模态不会改变已训练的帧，其他模态的 identity/Procrustes 读数不变。但**损坏**的模态如果进入对齐统计会污染帧，所以对齐项只能用 valid+reliable 的行；在线学习遇到故障模态必须过滤或冻结，否则等于**全局 re-gauge**。永久退役一个模态可能让树断开；剩余模态的相对帧仍在，退役模态的帧无关紧要；替换新硬件走重接入协议（冻结旧参数 + 路由隔离 + 新前端 + 树边/动力学参考）。

**形式化。** 故障隔离就是计算图可达性：若故障节点输出不进入其他节点输入（或只经门控路径），其他节点输出不变。与 §2.15 的 `old_route_unchanged_if_frozen_and_isolated` 同型，可加 `fault_isolation`；`frozen_parameters_do_not_imply_route_invariant` 提醒只冻结参数不够。**补偿**不可证：只能给“给定剩余模态的信息下界”。

**最小验证（dynamics-gauge-toy-v4，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v4/README.md)）。** 2D 两模态；C 的 Z 分别做帧损坏（$R_x=R(70^\circ)$）、内容加噪、共享 Procrustes 统计混入 50% 损坏行。结果：干净/过滤后的相对帧误差 0°，混入损坏行后 **37.7°**；纯帧故障被前端吸收（$Q_C$ 0、残差 0.613→0）；内容故障不可吸收（$Q_C$ 0.402、残差 0→0.299）；B 的 $Q_B$ 在 C 损坏前后保持 0（独立前端 + 冻结 $F$）。含义：**帧故障、内容故障、共享统计污染是三类不同故障**，分别用前端吸收、残差门控、validity 过滤；隔离依赖路由/统计不共享，共享主干版本仍需单独验证。

**共享主干验证（dynamics-gauge-toy-v5，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v5/README.md)）。** 校准后冻结 $P_B,P_C$，共享可训练 $G$（2×2，初始化 $I$），让 C 的输入分别发生帧故障（$R_x$）与内容故障（0.5 噪声）。结果：干净 $G$ 偏离 $I$ 0、B 误差 0；帧故障不过滤 $G$ 偏离 **0.812**、B 误差 **0.328**，过滤后 0；内容故障不过滤 $G$ 偏离 **0.156**、B 误差 **0.012**，过滤后 0。含义：**共享主干是故障传播路径，仅“前端独立”不够**；帧故障是系统性偏移，比零均值内容噪声更毒；per-modality 路由隔离或梯度门控是硬要求。

**可靠性门控（dynamics-gauge-toy-v6，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v6/README.md)）。** 用冻结 $P_C$ 的逐行动力学残差 $r_i=\lVert F(P_Cz_i,a_i)-P_Cz_i'\rVert^2$ 作可靠性分数，阈值 = 干净行 $\mathrm{mean}+3\sigma$。5 种故障（帧 $10^\circ/30^\circ/70^\circ$、内容 $\sigma=0.2/0.5$）：坏行 512/512 全排除、干净行误排 8/512；B 误差 unfiltered/gate/oracle = 0.088/0.018/0.002/0.0042/0.0001 → **0**。含义：**残差门控不需要额外标签**，但必须在冻结/版本化前端下计算，否则前端会把故障吸收、残差失去检测力；干净残差地板≈0 是理想化，真实部署需噪声/失配下的阈值校准与 ROC。

**噪声地板与 ROC（dynamics-gauge-toy-v7，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v7/README.md)）。** 给干净行加观测噪声 $\sigma_{\rm obs}\in\{0,0.05,0.1\}$，扫帧 $10^\circ/70^\circ$ 与内容 $0.5$。结果：$\sigma_{\rm obs}=0$ 时 AUC 1.0、门控后 B 误差 0；$\sigma_{\rm obs}=0.1$ 时 AUC 0.992（帧 70°）、0.973（内容 0.5）、**0.808（帧 10°）**；帧 10° 只检出 198/512、B 误差 0.0020→0.0012（oracle 0）。含义：**大地故障对噪声稳健，小故障会被噪声淹没**；阈值随干净残差地板从 0 漂到 0.0374，真实部署必须在线校准并报 ROC/AUC；安全关键应按高召回 fail-closed，而不是固定 $3\sigma$。

**多步/跨模态分数（dynamics-gauge-toy-v8，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v8/README.md)）。** $H=4$、$\sigma_{\rm obs}=0.1$、持续性帧 $10^\circ$：`single`（逐步残差时间平均）AUC **0.9635**、门控后 B 0.0004；`multi`（$H$ 步 rollout）AUC **0.8840**、B 0.0011；`cross`（B/C 共同帧一致性）AUC **1.0000**、B 0。含义：**持续性帧故障用跨模态一致性最敏感；rollout 会把噪声/模型误差一起放大，不如时间平均**；不同故障类型需要不同可靠性分数，且 `cross` 依赖参考侧干净。

**多参考与共识的边界（dynamics-gauge-toy-v9，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v9/README.md)）。** 三模态共同帧的两两距离：只坏 C 时 per-modality 正确指向 C；但“只坏 A”和“B/C 同旋转坏”给出完全相同的距离矩阵 $(0.478,0.478,0)$，共识把 A 判成故障（在 B/C 同坏时是错的）。含义：**pair 共识只能定位单个离群者，不能替代可信参考**；锚定参考（教师/EMA/独立健康检查）负责绝对判据，成对一致性负责发现参考漂移；参考自己坏时必须再有第二个独立参考。

**双参考与二对二僵局（dynamics-gauge-toy-v10，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v10/README.md)）。** 四节点 A/B/C + 独立参考 E：A 坏时 A/E 冲突、E 与 B/C 一致 ⇒ 可判 A；B/C 同坏时 A/E 一致、B/C 远离两参考 ⇒ 可判 B/C；但“A/E 同坏”与“B/C 同坏”给出逐项相同的距离矩阵 $(d_{AE}=0,\ d_{AB}=d_{AC}=d_{BE}=d_{CE}=0.478,\ d_{BC}=0)$，二对二僵局不可区分；E 漂移 $10^\circ$ 时 $d_{AE}=0.031$，可检测但难与小故障区分。含义：**两参考覆盖“一方一对一错”，不覆盖“二对二”**；需要第三个独立参考/外部教师或 fail-closed；参考自身要有漂移监控与版本刷新。

**第三参考与多数投票边界（dynamics-gauge-toy-v11，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v11/README.md)）。** 6 节点 A/B/C + R1/R2/R3 按 $d<\tau$ 聚类：R1 单独坏 5 vs 1、A/B 同坏 4 vs 2 可定位；A/B/C 同坏与 R1/R2/R3 同坏都给出 $\{A,B,C\}/\{R1,R2,R3\}$ 的 **3 vs 3 平局**，不可定位；三参考共模漂移 $10^\circ$ 仍是 3 vs 3。含义：**多数投票只在故障独立且少于一半时有效**；三对三与共模失效必须 fail-closed 或引入外部教师；参考的故障独立性比数量更重要。

**参考相关性与多数投票（dynamics-gauge-toy-v12，2026-12-15，纯 CPU 组合 Monte Carlo；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v12/README.md)）。** $M=3$、$p=0.1$、5000 trials：独立失效（$\rho=0$）时 R=3 干净多数 0.988、R=5 0.995；共模 $\rho=1$ 时 R=3 只有 72% 平局 + 28% 错误，R=5 **100% 错误多数**；两组异构参考（2+2）在 $\rho=0.5$ 时 0.698，优于同构 R=5 的 0.494，但 $\rho=1$ 仍 100% 错误。含义：**参考的故障独立性比数量更重要**；同源参考堆数量在共模失效下会让错误多数更稳；工程上应选不同失效模式的参考、监控参考间相关性，并在参考簇可能成为多数时 fail-closed。

**Attention 主干的隔离（dynamics-gauge-toy-v13，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v13/README.md)）。** 1 层共享 self-attention，B 只看第一维、C 只看第二维、目标为完整 2D：`full` 干净误差 0.0079、C 符号翻转后 B 误差 **2.0264**；`dropout`（训练丢 C 50%）干净 0.0136、损坏后 **1.9943**；`masked`（B 不看 C）损坏前后都是 **0.5128**（逐位不变，但永远拿不到第二维）。含义：**全注意力把 C 的故障直接传给 B；硬 mask 是精确隔离但有补偿代价；modality dropout 不等于可靠性门控**——块无法区分干净/损坏的 C。route isolation 应按可靠性门控，而不是硬 mask 或 dropout。v21 端到端：残差 0.0097/3.82，门控把 corrupt B 误差 **1.45→0.55**（[报告](../experiments/2026-12-15_dynamics-gauge-toy-v21/README.md)）。v22 小故障（10°）：no_gate **0.022** 最优，oracle 门控 0.266 ⇒ **可靠性≠应该门控**，需 impact-aware（[报告](../experiments/2026-12-15_dynamics-gauge-toy-v22/README.md)）。v23 impact：10° 0.0146=no_gate、180° 0.353 vs 0.729（[报告](../experiments/2026-12-15_dynamics-gauge-toy-v23/README.md)）。v24 κ 剂量：κ=1 平均 0.183 最优，45° 不门控最好、180° κ=0.5 最好（[报告](../experiments/2026-12-15_dynamics-gauge-toy-v24/README.md)）。

**可靠性门控的收益/代价（dynamics-gauge-toy-v14，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v14/README.md)）。** 给 C 一个 $r_C\in\{0,1\}$，$r_C=0$ 时 C→B logit 置 $-\infty$：`clean_r1` 0.032；`corrupt_r0`（oracle 门控）**0.536**（把 2.06 的传播压到无 C 先验的代价）；`corrupt_r1`（假阴）**2.063**；`clean_r0`（假阳）**0.536**。含义：**门控确实能阻断传播，但只和可靠性分数一样好**；假阴无保护、假阳与缺失同价；期望误差由检测器 ROC 与代价不对称决定，安全关键应按高召回选点。

**代价感知阈值（dynamics-gauge-toy-v15，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v15/README.md)）。** 把 v7 残差 ROC 与 v14 代价（TP 0.536、FN 2.063、FP 0.536、TN 0.032）接起来扫阈值：帧 10° 最优阈值 0.0049（$3\sigma$ 0.0374），TPR 0.893/FPR 0.578，期望误差 **0.512 vs $3\sigma$ 0.757**；帧 70° 最优≈$3\sigma$（0.312 vs 0.311）；内容 0.5 最优 0.0247、0.356 vs 0.360。含义：**代价不对称把最优阈值推低**；$3\sigma$ 不是通用门限；门控只能选工作点，不能超过检测器 AUC。

**Held-out 阈值校准（dynamics-gauge-toy-v16，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v16/README.md)）。** 20 seeds、$\sigma_{\rm obs}=0.1$、calibration/held-out 分离：帧 10° 的 $3\sigma$ 期望误差 **0.770**（比 no_gate 0.536 更差），calibration 代价最优阈值在 held-out 上 **0.526**（oracle 0.516）；帧 70° 三者都在 0.312–0.314。含义：**$3\sigma$ 在弱检测器 + 不对称代价下可以是负收益**；阈值必须在独立 calibration 集上按代价最小化选择并报 held-out 误差。

**分布漂移下的重校准（dynamics-gauge-toy-v17，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v17/README.md)）。** $\sigma_{\rm cal},\sigma_{\rm test}\in\{0.02,0.05,0.1\}$、帧 10°、10 seeds：同分布时 fixed≈recal≈oracle（0.328/0.424/0.529）；跨噪声时 fixed 明显退化（cal=0.02→test=0.05 0.424→0.465；cal=0.10→test=0.02 0.341→0.395）；用 256 行测试域 calibration 重校准后恢复到 0.424/0.341，距 oracle 0.001–0.006。含义：**门控阈值是域相关的**，不能跨噪声/ckpt/模态复用；部署时应带一小批已知干净/故障行重校准，并监控残差漂移。

**无标签阈值（dynamics-gauge-toy-v18，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v18/README.md)）。** 帧 10°、$\sigma_{\rm obs}=0.1$、10 seeds：50% 故障时 Otsu **0.855**（比 no_gate 0.536 更差），clean 分位 q50 **0.527** 接近 cost_opt 0.530；10% 故障时 Otsu **0.190** 接近 cost_opt 0.187，clean 分位 q50 0.328、q05 0.518。含义：**没有单一无标签方法覆盖所有 prevalence**——Otsu 偏少数故障，clean 分位偏高 prevalence；优先用已知干净/故障行做有监督校准，无标签时先估计 prevalence 再选方法。

**深层泄漏与门控放置（dynamics-gauge-toy-v25，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v25/README.md)）。** 1/2 层 attention、oracle 门控：深度把 corrupt B 误差从 180° 1.3227 抬到 3.1477、45° 0.3126→0.6019、10° 0.0289→0.1138；**只在最后一层挡（180° 3.0993）几乎等于不挡（3.1477）**，只在第一层挡仍漏 0.6556，全层挡回到 `prior` 0.4973（与深度无关）。sensitivity 估计器：`fd4` ≈ exact（0.0795/0.2553/0.3388 vs 0.0846/0.2515/0.3291，逐行相关 0.89），Hutchinson-1 相关 0.42、180° 只挡 76% 坏行（exact 93%、期望 0.5513）。规则对比：impact 在 10°/45° 最好、$3\sigma$ 在 180° 最好（0.2702 vs 0.3291），`impact ∨ (r>3σ)` 为折中（0.1443/0.2674/0.2792）⇒ **大帧故障超出线性化范围**，局部 Jacobian 低估位移。

**边界。** (1) 独占内容缺失不可补偿；(2) 静默损坏检测器有假阳/假阴，安全关键 fail-closed；(3) 反馈回路是故障传播路径，闭环越强越需要门控；(4) 共享 SSM 的**状态**不跨模态：当前生产模型按模态分别调用主干（`share_trunk` 只共享权重、不共享序列），每次前向都从零 state 开始，退役/接入不会在别的模态留下 $\bar A^t$ 残差（CPU 检查：无 state buffer，交错的文本前向不改变图像 $Z$，逐位相同）；v46/v47 的清段/影子契约只在把多模态放进**同一扫描序列**或引入**跨调用流式 state**时才生效，两者都未实现（v46：共享 state 下"停止写入"留 $\bar A^t$ 残差——$\bar A$=.9/.99 时总残差 1.7%/**23%**、半衰期 6.6/69 步；逐段 state 或影子状态减法残差 $10^{-31}$，读出端掩码反而涨到 0.37/0.67；v47：选择性扫描下影子必须回放同一段 $\Delta_t$，用平均 $\bar A$ 仍留 4e-4 偏差，热接入复制当前 state 残差 0.93/0.85、零 state 为 0）。动态接入的真正风险因此是**共享权重**漂移：继续训练会移动旧模态的 $Z$，没有隔离保证，必须靠冻结/回放/局部更新（见 (5)）；(5) 在线学习 + 故障模态 = 全局 re-gauge，必须过滤/冻结；(6) 本节未实现、无实验。


<a id="sec-2.2.124.1"></a>
<a id="sec-fault-evidence-summary"></a>
#### 2.2.124.1 v1–v136 证据汇总与实现门禁（综合，只读；未改默认）

**用途。** 把 §2.2.123 的动力学定帧与 §2.2.124 的故障隔离 toy 收敛成一张“主张 → 证据 → 状态 → 门禁”表，避免继续用孤立 toy 推进。所有 toy 都是合成 2D/低维、CPU、无生产代码改动。

| # | 主张 | 证据 | 状态 | 生产门禁 |
|---|---|---|---|---|
| 1 | 冻结共享动力学把相对帧推回 $I$ | v1/v2：解析/学习 $F$ 的 $Q$ 误差 0 | 线性 toy 通过 | 需动作数据 + 生产模块 |
| 2 | 联合训练 $F$ 会吸收帧 | v1：$Q$ 停在 $R_0$ 的一半（20°/40°） | 负结果成立 | 冻结/版本化 $F$ 硬约束 |
| 3 | 一个冻结 $F$ 可同时定多个帧 | v2：三模态 $Q_2,Q_3$≈0；噪声 $10^{-4}/10^{-3}$；v19/v20：树/森林/2 跳深度通过 | 线性 toy 通过 | v19/v20 toy 过；生产模块未做 |
| 4 | 部分重合只在共享子空间定帧 | v3：共享 0、私有 1.0；v19：B–C 共享 0/私有 1、A–C 弦 0、D 断开 1.62 | 通过 | per-edge 共享/私有门禁 |
| 5 | 帧故障可被前端吸收、内容故障不可 | v4：帧故障 $Q_C$ 0、残差 .613→0；内容 $Q_C$ .402、残差 0→.299 | 通过 | 可靠性分数 + 过滤 |
| 6 | 共享主干是故障传播路径 | v5：帧故障不过滤 B 误差 .328，过滤 0；内容 .012/0 | 通过 | 路由隔离/梯度门控 |
| 7 | 残差门控有效但受检测器限制 | v6/v7：零噪声坏行 512/512；$\sigma=0.1$ 帧 10° AUC .808 | 通过（有边界） | 需 held-out ROC |
| 8 | 跨模态分数强于 rollout | v8：cross 1.0、single .9635、multi .8840 | 通过 | 需参考侧干净 |
| 9 | 共识不能替代可信参考 | v9–v12：单参考歧义、2v2/3v3/共模平局；$\rho=1$ 时 R=5 100% 错误多数 | 负结果成立 | 异构参考 + 相关性监控 |
| 10 | attention 主干会传播，mask 隔离有代价 | v13/v14：full 2.03、mask 0.513、dropout 1.99；oracle 门控 2.06→0.536、假阴 2.063 | 通过 | 可靠性门控而非 dropout |
| 11 | $3\sigma$ 不是安全门限 | v15/v16：帧 10° $3\sigma$ .770 > no_gate .536；cost_opt .526（oracle .516） | 通过 | 独立 calibration + held-out |
| 12 | 阈值是域相关、无标签方法不通用 | v17：跨噪声 fixed .424→.465；重校准恢复；v18：50% Otsu .855、10% Otsu .190 | 通过 | 在线重校准 + prevalence 估计 |
| 13 | 门控应按下游 impact 而非残差 | v21–v24：180° 1.45→0.55；10°/45° no_gate 最优；impact κ=1 平均 .183 最优 | 通过（toy） | impact 校准 + 生产门控 |
| 14 | 深度放大泄漏，门控必须每层 | v25：180° 1.32→3.15；只挡最后一层≈不挡（3.0993）；只挡第一层漏 0.6556；全层回到 prior 0.4973 | 通过（2 层 toy） | 每层掩码；层数↑需重测 |
| 15 | sensitivity 用 FD-4、规则不唯一 | v25：fd4≈exact（0.0795/0.2553/0.3388 vs 0.0846/0.2515/0.3291）；Hutch1 180° 0.5513；$3\sigma$ 180° 0.2702 最好；组合 0.1443/0.2674/0.2792 | 通过（toy） | per-task 校准 + fail-closed 补充 |
| 16 | 掩码必须覆盖所有 head | v26：180° 全 head 0.4950/0.4959、只掩 head0 3.0745/1.2042、不掩 3.5196/3.2712；2/3 层地板一致 | 通过（2 head toy） | `[B,heads,Lq,Lk]` 广播 + 形状断言 |
| 17 | 多数只在 $R>2f$ 且独立时可认证 | Lean `ReferenceMajority`（unique/tie/const）；注册表 15/15 冒烟 | 计数部分通过 | 外部校准 $\hat f_{\max}$/$\hat\rho$ |
| 18 | 失帧反馈是塌缩算子 | Lean `norm_sq_feedback`/`iter`/`deviation_sum_le`；v27：45°/90° 每步 0.833/0.639，真值相对误差 1.0 | 通过（2D 等距 toy） | 反馈通道必须帧认证 |
| 19 | 偏置判据看不见帧故障 | Lean `feedback_helps_iff`；v27：$R\ne I,b=0$ 判据恒开、偏置稳态 $5.6\times10^{-17}$ | 负结果成立 | 帧认证优先于 impact/bias |
| 20 | 非等距帧可发散或加速塌缩 | v28：$s=+0.3,\eta=0.8/1.0$ 每步 1.0709/1.1700 发散；$s=-0.3,\eta=1$ 0.6300；范数上界保守 | 通过（2D toy） | $\lVert R\rVert$ 上界 + 谱半径 |
| 21 | 带噪偏置需上界与弃权区 | v28：稳态 trace 与闭式 1% 内；$\sigma=0.05,W=2$ 弃权、frame45 仍误开；`feedback_gate` 8/8 | 通过（toy+单测） | 滑窗 $\delta$ + 帧认证 |
| 22 | 内容故障不被深度平均掉 | v29：content 0.5 $0.1922\to0.3404$、1.0 $0.7050\to1.2716$（d1→d3）；帧故障 d2 饱和；全挡在 content 0.5 的 d3 净亏 | 负结果成立（2D toy） | 每层掩码 + impact 判据 |
| 23 | 认证风险在 $\hat f_{\max}$ 而非规则 | v30：$\hat f_{\max}=1$ 且 1 坏参考 0.0136（≈oracle 0.0083）；2 坏参考误认证故障通道 0.6055；$\hat f_{\max}\ge2$ 全 abstain 1.0295 | 通过（2D toy） | $\hat f_{\max}$ 置信上界 + `certify_agreement` |
| 24 | 认证瓶颈是 R 与校准量 | v31：错误率 1–3%≈α；R=5/p=0.2 不可认证；R=9,n=800 .983；R=15,n=200 .969 | 通过（统计模拟） | 先加 R，再加 $n_{\rm cal}$ |
| 25 | 相关性下 iid 分位失效、$R_{\rm eff}$ 守卫不可用 | v32：ρ=.1 时 R=9/21/50 覆盖 .955/.953/.891（R 越大越差）；ρ=.3/p=.1 错误认证 4.5–5.6%；$R_{\rm eff}$ 守卫通过时覆盖仅 .907 | 负结果成立（v31 判据撤回） | `iid` 模式强制 ρ=0；相关性走 Cantelli |
| 26 | 标签噪声走同一上界通道 | `label_error` 2 项单测（校准 12/12）：R=5/p=0.1/n=800 下 ε≤0.05 可认证、ε=0.1 变 f_max=3 不可认证；v32：ε=.05 会掩盖 ρ=.02（.907→.985） | 通过（保守上移，双向） | 标注质量计入预算，不作相关性证据 |
| 27 | Cantelli 是相关下唯一仍成立的口径 | v32：全格 coverage 1.000；R=50/p=.05/ρ=.02/ε=0 $f$=18 可认证、ρ=.05/p=.05 $f$=38 不可认证；R=100/p=.02/ρ=.05 $f$=48 可认证 | 通过（分布无关、保守） | 先压 ρ；ρ≥.05 且 p≥.05 关反馈 |
| 28 | 相关性预算与 R 无关 | `correlation_budget`：$\rho_{\rm crit}$=.038–.168；有限 R 更严（R=50 时 $2f$=48 贴住 R） | 通过（渐近） | $\hat\rho$ 置信上界 + 小 R 保守性 |
| 29 | 桥接接入必须出示帧证书 | `plan_attach` 25/25（access 套件）+ `certify_frame` 15/15（registry 套件）单测：非 dynamics 桥无证书 `bridge_uncertified`、证书被拒/锚不覆盖/版本不符全 fail-closed；同版本全 dynamics 桥免证书；退役使引用该节点的证书失效 | 通过（元数据层） | 证书接运行时投票 + 版本化审计 |
| 30 | DKW 分位校准在相关下可用且不依赖 ρ | v33：R=50/ρ=.1 $f$=19、覆盖 .994（同格 cantelli 拒绝）；R=100/ρ=.05 $f$=18、覆盖 .993；ρ=.2 仅 5% 可认证；$n$=500/1000 全 fail-closed、$n$=8000 时 $f$=14 | 通过（分布无关，需同分布） | $n\ge\ln(1/\delta)/(2\alpha^2)$ + 在线重校准 |
| 31 | ρ 不能靠数据在小区间认证 | `rho_upper_bound`：p≈.05、R=50 时上界饱和到 1（需 ~$10^6$ 配置）；v33 `cantelli_est` 全拒绝（$f$=50/96） | 负结果成立 | 结构性独立性证据或改走分位口径 |
| 32 | 漂移下旧证书必须显式作废 | v34：块级误报 ≤δ（.0055–.0090）；p .05→.10 时 m=128 两块、m≥256 一块；闭环 stale 11% 步认证故障通道、err .013→.050，monitored 7 步检出后 fail-closed | 通过（监控层） | 滑窗+α 花费；检出后重校准 |
| 33 | anytime-valid 检测必须处理资本衰减 | v35：纯 e-process 误报 .0020、新鲜流 7/41/244 样本；960 清洁观测后闭环反而更慢（134 vs 127 步、745 vs 378 错误认证）；epoch 花费（Σδ_k=δ）后 126 步、311 | 通过（监控层） | 已知重启点用纯版；无界流用 epoch/分块 |
| 34 | 漂移后重开需要独立留出验证 | v36：104 步检出、63 步收集 4000 新鲜计数、167 步重开（f=14，留出 23/2000），err 0.85→0.014；混旧 regime 的缓冲区被拒；坏证书重开率 ≤δ/2 | 通过（生命周期） | B=1 的 4000 步代价；重开失败转退役 |
| 35 | GQA/MQA 的掩码粒度是 kv 组 | v37：MHA 单 head 掩码只消除 .111（≈1/8）；GQA G=2 单 head .142、整组 .485（≈1/2）；MQA 组=全部，整组才消除 1.0 | 通过（单层 toy） | 掩码按 kv 组展开；模型仍 MHA |
| 36 | 重开失败必须转退役而不是继续等 | v38：强漂移 $f_{\rm new}=39$（$2f=78>50$）⇒ `retire`；退役使证书 `ckpt-A` 失效、剩余节点需重新认证；误差保持 0.76 | 通过（生命周期） | standby 替换；部分退役 |
| 37 | 热备证书不能共享失效源 | v39：预签发 C2 使切换 1 步、err 0.012（vs 重校准 63 步）；相关 standby 切过去 1 步内再失效、err 0.70；retire+attach 元数据路径通过 | 通过（生命周期） | standby 池 / 相关性联合监控 |
| 38 | 热备独立性必须被联合监控 | v40：独立时误报 0/200；相关 ρ=1/0.5/0.2/0.1 的中位检测 49/144.5/674/1893 样本 | 通过（监控层） | 切换前要求未报警；弱相关需长窗口 |
| 39 | 切换门禁必须条件化，不能查无条件联合率 | v41：主集强漂移时无条件联合率被抬到 $\alpha\Pr(A)$，备用边际 $b=\alpha$ 时 $a\ge.26$ 就 100% 误报、$b=.006$/$a=.9$ 也有 53%；条件化 SPRT 误拒 0/200 且与 $a$ 无关；$q_1=.5$ 放行好热备 8 个信息量/29 样本、$\rho=1$ 判耦合 3/10 个、$\rho=.2$ 拒 35.5%（$q_1=.2$ 时 99%，代价放行 27/104）；中等漂移下相关热备尾段 1.0117 → 拒绝转重校准 0.0123（好热备 0.0118，多 5 个闭环步），强漂移拒绝后退役与 `primary_only` 同（1.058）但坏通道认证 60→0；额外参考评估 0.009%；**备用池**：安全池（1 独立 + 3 耦合）Bonferroni 后仍 100% 选对、代价 8→10 信息量（29→37 样本），但 $K$ 个 $\rho=.2$ 的无差别区候选"放行任一"从 $K=1$ 的 .685 升到 $K=8$ 的 **1.000** ⇒ $\beta$ 只约束 $q\ge q_1$，**不能用池去挑独立备用** | 通过（监控层 + 生命周期） | 切换前要求 `SwitchGate.decide().allowed`；池成员须结构性预筛 |
| 40 | 热备接管必须在元数据层同时出示证书与门禁结论 | `plan_switch` 6/6 单测（放行并 supersede、门禁拒绝、证书被拒/锚不覆盖、帧身份缺失/不一致、缺活动证书/跨分量、未知/退役节点）；v41 闭环里 gated 臂每次尝试都过它，`meta_reason` 为 `ok` / `gate_joint_failure_evidence` / `gate_standby_drift`，放行后旧证书进 `superseded_certificates`；无 `frame_version` 的证书一律拒绝 | 通过（元数据层） | 接管前要求 `plan_switch().allowed`；帧身份须外部标定 |
| 41 | GQA 掩码必须"整组 × 每层" | v42（3 层、3 seeds×20 trials）：每层全掩在 $L=1/2/3$ 残余全为 0；只掩最后一层 $L=2$ 消除 0.48–0.51、$L=3$ 只剩 0.35–0.39，只掩第一层 $L=2$ 0.47–0.50、$L=3$ 0.31–0.33；单 head 只消除 0.11–0.15（≈$1/H$）、GQA 整组 0.48–0.52（≈$1/G$）且**不随深度变化**（0.510/0.519/0.482）；MQA 整组=全 head | 通过（多层 toy） | 每层按 kv 组展开掩码；模型仍 MHA，属前瞻约束 |
| 42 | 组级掩码只在端点最优，阈值由 κ 决定 | v43（$L=1/3$、$G=8/2/1$、$\delta$ 0.4–4）：故障/健康曲线在 $k=G$ 处**精确相等**（cost 0.0012（L=1）/0.0045（L=3）），中间点与端点连线的最大偏差 0.028 ⇒ 部分掩码被端点支配；盈亏平衡 $\delta^*$=0.6/0.8/1.0 对应 $\kappa$=1/1.5/3，且与 $L$、$G$ 无关；$\kappa=1+(1-\pi)p_{\rm fp}/(\pi(1-p_{\rm fn}))$（$\pi$=.1/$p_{\rm fp}$=.05/$p_{\rm fn}$=.1 ⇒ 1.5） | 通过（成本侧 toy） | 掩码决策用 κ 规则：leak > κ·cost 才掩整组；κ 由任务代价与检测器 ROC 给出 |
| 43 | 组级决策必须逐组做，端点支配只是对称特例 | v44（$L=1/3$、$G=2/4$、路由 $b$=0–4、$\delta$=0.5–4）：路由后各组 leak/cost 比值分开 10–30 倍（$b$=2/4 时读 C 组 6.9–12、读 D 组 69–205；$b$=0 时四组 39–49）；逐组 κ 规则在 **64/64** cell 与实测最优一致（最大后悔 0.07%、中位 0），内部最优仅 2/64（$b$=4、$\delta$=0.5 时"只掩一个读 D 的组"）；$L=3,G=2,\delta=2$：none .448 / 只掩读 C 组 .079 / 全掩 .062 | 通过（路由 toy） | 逐 (组, 模态) 用 κ 规则，组内整组掩；per-edge **帧**权重另属 G2 |
| 44 | 多故障下 κ 规则可分解，κ 标定比粒度更重要 | v45（3 模态、$G=3$、64 个联合策略、$L=1/3$、$b=2/4$、$\kappa$=1.5/20）：$\kappa$=1.5 时逐对与模态求和 **12/12 决策一致**、后悔 ≤1.6%（中位 0.3%）；$\kappa$=20 时逐对后悔 1.06–5.72×、模态求和 1.06–8.88×（求和被主导组的 cost 否决）；粗规则"坏模态全掩"0–32.5%、"只掩 home 组"0.18–4.28× | 通过（多故障 toy） | 逐 (组, 模态) 用 κ 判；$\kappa$ 必须由 held-out 代价标定，不能默认取大 |
| 45 | 共享 SSM 退役必须清段或扣影子状态 | v46（对角 SSM $d$=8、退役 100/200 步）：停止写入的残差 1.69e-2（$\bar A$=.9）/0.232（$\bar A$=.99），$T$ 时瞬时占该步能量 53%/88%、$T+50$ 仍有 26.5%（$\bar A$=.99），半衰期 6.6/69 步；影子状态减法与逐段 state 残差 $3\times10^{-33}$/$0$（逐位相同）；读出端掩码反而 0.369/0.673；解析 $\lVert Ch^B_T\rVert^2\sum_k\bar A^{2k}$ 与实测比值 1.000；`plan_retire` 以 `requires_state_clear` / `state_clear_policy`（`drop_segment`/`subtract_shadow`）把该要求登记进元数据（25/25 单测） | 通过（线性 SSM toy） | 退役/接入必须逐段 state 或影子减法；掩码不算隔离；`plan_retire().state_clear_policy` 须接线 |
| 46 | 选择扫描下影子退役须回放同一段 Δ，热接入等于复制历史 | v47（$\bar A_t=\exp(-s\,\mathrm{softplus}(g_t))$，平均 $\bar A$=.902/.990）：同 $\Delta$ 影子残差 $5\times10^{-33}$/$2\times10^{-31}$，用平均 $\bar A$ 的影子 4.0e-4/3.4e-4（**非 0**），停写 1.44e-2/0.276、读出掩码 0.427/0.669；热接入（复制当前 state）残差 0.933/0.851，零 state 为 0 | 通过（选择性 SSM toy） | 影子必须保存退役段的 $\Delta_t$ 序列；新模态必须零 state 进入（`plan_attach().state_init_policy` / `plan_retire().state_clear_policy`） |
| 47 | 门禁预算必须按生命周期发放 | v48（$S$ 次切换、300 lifetimes、好备 $b=\alpha$、坏备 $\rho$=.5/$q$=.525）：每次 $\delta=\beta$=.01 时终身误拒/误放 $S$=5 为 .010/.017、$S$=20 为 .033/.077；$\delta/S$、$\beta/S$ 后 .003/.010 与 .000/.017；递次 `lifetime_budget` 为 .003/.000 与 .000/.003（好备信息量 8→13→18）；`SwitchGate(lifetime_switches=S)` 内置拆分（monitor 24/24 单测） | 通过（预算 toy） | $\delta,\beta$ 按预期切换次数拆分；$S$ 无界时用递次发放或显式记录运维假设 |
| 48 | 同一备用的重试必须绑定判定，不能换新门禁重掷 | v49（$q$=.525、300 lifetimes）：耦合备用用新门禁重试 $K$=10/100 次的放行率 **.030/.343**（单次 ~0.3%）；判定绑定到 (备用, 帧版本) 或每次 $\beta/K$ 时均为 **0**；`set_gate_verdict`/`gate_verdict` 把判定存进注册表（随序列化保留，`plan_switch` 直接拒绝 `gate_coupled_persisted`），`record_switch_outcome` 是唯一写回入口（放行→`independent`、联合失效→`coupled`，其它拒绝不写，25/25 单测） | 通过（预算 toy） | 判定按 `(to_node, frame_version)` 持久化，重试只喂同一门禁 |
| 49 | 吸收态必须配可重试预算，否则生命周期内耗尽备用 | v50（$n$=2/3、$S$=5/20、300 lifetimes、$q$=.525）：干净池 $n$=2、$S$=20 时吸收态存活 **.963**、平均 0.43 个回合无备用；预提交 $\beta/R,\delta/R$（$R$=3）→ **.987**（信息量 10.1→11.9）；$\delta/S,\beta/S$ → **1.000**（→15.8）；满额重掷 .973；$n$=3 四条策略全 1.000；30% 备用耦合时全部掉到 .61–.93 ⇒ 池质量主导。`GateRecord(verdict, rejects, max_rejects)` + `set_gate_budget` 把上限变成预提交、不可事后放宽的元数据（25/25 + 15/15 单测） | 通过（闭环 toy） | 单备用系统必须声明 `max_rejects>1` 并拆预算，或增加节点数；默认 `max_rejects=1` 是吸收态 |
| 50 | 误差地板由帧决定，切换动作本身不修复 | v51（2D 线性闭环 + v49 门禁，512 样本、300 lifetimes、$\eta=g=1$、$b$=.05）：好备切 $.086$（与 $\theta$ 无关）、无备 $.123/.361/.772$（$\theta$=5/20/45°）、**误切同源与无备逐位相同**、错帧 $\theta/2$ $.096/.197/.403$、$2\sin(\theta/2)$ $.087/.347/.765$；单次误放 .021 ⇒ 期望误差 .098/.173/.304，其中约 2/3 来自"没换成"而非"换错" | 通过（闭环 toy） | 切换前必须过帧认证；误放不是"多切一次"，而是让系统在错误帧上看起来正常 |
| 51 | 流式帧必须在未认证帧上停喂，偏差随"延迟×占比"平方衰减 | v52（`model/pooled_frame.StreamingPooledFrame`、$d$=32、4000 帧、$B$=1、$\theta$=20°、漂移长 50、无噪声）：解析 $p^2(2\sin(\theta/2))^2$；无门控残差 .00167/.00644（占比 .113/.225，解析 .0015/.0061），延迟 1 帧 $.00000/.00002$、延迟 7 帧 $.00005/.00024$、延迟 25 帧 $.00051/.00216$；行数损失 11–22%；各臂 top-1 均 .998–1.000（检索饱和，不能当判据） | 通过（生产模块 toy） | 帧认证未通过时停喂二阶矩；先门控再攒行，优于多喂脏行 |
| 52 | 错帧期可以修帧，但必须先判"帧错位"而非"内容错配" | v53（生产 `StreamingPooledFrame`、$d$=32、4000 帧、$\theta$=20°）：帧错位（$y=zR^\top$）时 Procrustes 纠正后残差与 drop 同量级（$\sigma$=0 均 $10^{-6}$；$\sigma$=.1 为 .00020–.00025 vs .00028–.00032），且多保住 11–22% 行；内容错配（配对错位）时 repair 反而差 **20–100 倍**（.0068–.048 vs .00028–.00032）；Procrustes 相对残差把两类分开：帧错位 .05–.12、内容错配 1.05–1.27（阈值 0.3–0.5） | 通过（生产模块 toy） | 证书只答"帧未认证"；动作是"算 ProcResid，小则修、大则丢"；$\hat R$ 只在窗口内用，不外推 |
| 53 | 混合故障下判别器有盲区，稳健 Procrustes 收益为负 | v54（40 窗×32 行、$d$=32、$\theta$=20°、错配占比 $q$）：plain 残差 $q$=.05/.1/.25/.5 → .00118/.00356/.01475/.03869（drop 基准 0）；ProcResid 相应 .165/.271/.460/.607（$q\le.1$ 落在 v53 的"帧错位"区间 ⇒ 规则误判为修）；trim 0.1/0.25 与 IRLS-Huber 在每个 $q$ 上都比 plain 差（$q$=0 时 trim 也差 250 倍）⇒ 内容错配在旋转估计里是零均值噪声，降权只放大方差 | 通过（负结论，边界实验） | 修帧阈值收紧到 ProcResid $\le$.05；`.05–.3` 与 $\ge$.3 都停喂；不要用截尾/IRLS 处理随机错配 |
| 54 | 残差不能检测正交漂移，真实特征上正交帧估计不可用 | v55（toy $d$=32 + `feats_bank` $4096\times256$）：给 $Y$ 右乘正交 $R$ 后 ProcResid 逐位不变（toy 两侧都停在 $10^{-15}$、真实 **1.000**：$\min_\Omega\lVert YR\Omega-X\rVert=\min_{\Omega'}\lVert Y\Omega'-X\rVert$）；帧距离 $\lVert\hat\Omega-\hat\Omega_{\rm ref}\rVert/\sqrt d$ 精确给出 $2\sin(\theta/2)=.3473$，但真实特征干净窗口之间该距离为 **1.38–1.41**（跨窗噪声 ≈ 4× 信号，正交 Procrustes 由各向异性主导）⇒ v53/v54 的修帧只适用于近似等距的同帧配对，不能用于原始跨模态 pooled 特征 | 通过（负结论，修正适用域） | 原特征上只做 v52 的停喂；要用修帧先由岭帧/白化把关系变成近似等距，并用多窗平均检测 |
| 55 | 估计器自监控只看得见大漂移，小漂移必须靠投票证书 | v56（`feats_bank` $4096\times256$、岭帧 $\lambda$=$10^{-3}$、互不重叠窗口）：功能距离干净窗 null .522–.567（$n$=256）/.334–.346（512）/.221–.230（1024）；漂移 10° 为 .563/.428/.346（**$n\le512$ 落在噪声内**）、20° .983/.690/.510（1.7–2.2×）、45° 2.087/1.998/1.263（3.7–5.8×）；内容错配 $q$=.1 反而降到 .207/.123/.078；截断 top32 不改善 SNR（null 1.04/.81/.59） | 通过（真实特征，边界） | 证书判"帧可信"（含小漂移）；估计器自监控只做 ≥20° 的兜底告警；内容故障另用残差相对基线 |
| 56 | 分块监控存在检出下限 $L\gtrsim2m$，门控会以数据饥饿换安全 | v57（真实 `CertificateMonitor` + `StreamingPooledFrame`、4000 帧、20 episodes、$\alpha$=.05→.40、$\delta$=.01）：$m$=64 时 $L$=8/16/32 的检出率 **.15/.45/.95**，$L\ge64$ 才 1.00；$m$=16 延迟 16–18 帧、$m$=64 为 26–49 帧；门控只有在 $m\lesssim L/4$ 时才赢（$L$=64、$m$=16 把残差 .0125→.0060，$m$=64 反而升到 .0193），$L$=8/16 因跳过大量干净帧净亏（.00025/.0014 vs .00024/.00083）；$L$=128、$m$=16 为 .0184 vs .0498 | 通过（真实模块串联） | 窗口按 $m\approx L_{\min}/4$ 选；失效后必须快速重校准（v36），否则门控退化为数据饥饿；$L<m/2$ 靠 v56 或内容路径 |
| 57 | 生命周期误差由重校准可靠性与节点数主导，预算只在小 $p_{\rm dead}$ 时有用 | v58（合成 v50×v51，$S$=20）：$E[\rm err]$=偏置地板 .086 + $p_{\rm dead}(E_{\rm drift}-.086)$，$\theta$=20° 每 1% $p_{\rm dead}$ 加 .0028、45° 加 .0069；重校准 1.0 时 absorb .0924 vs lifetime .0865（差 7%），重校准 .95 时 $p_{\rm dead}$ .417、预算差别被淹没（.1797 vs .1864）；$n$=3 把 $p_{\rm dead}$ 压到 .093（.1120），零额外信息量；30% 耦合时 $n$=2 任何策略都 ≥.164 | 通过（合成） | 有冗余（$n\ge3$）用吸收态即可；单备用必须同时开重试预算与快速重校准，目标 $p_{\rm dead}\le1\%$；池耦合 >10% 先换认证口径 |
| 58 | 重校准按样本量计费，$N^*\gg$ 生命周期帧数 ⇒ 备用池只减不增 | v59（生产 `recertify_from_fresh`+`decide_recovery`、$\alpha$=.04、$\delta$=.01、60 次重复）：重开率在 $N$=3200 全 0；$R$=9/15 在 $N$=6400 到 1.00，$R$=5 要 12800，$R$=9 且 $p_1$=2× 要 25600；$\delta$ 放到 .05–.1 把 $N^*$ 压到 3200；$\alpha$ 与监控一致取 .05 且 $\delta$=.1 时 $N^*$=**1600**（$\alpha_{\rm cal}>\alpha_{\rm mon}$ 会让监控自触发，故 .1/.2 的 400/200 不可用）；时间线（$g$=190、$S$=20、生命周期 3800 帧）给出 $p_{\rm dead}$=.95（$n$=2）/.90（$n$=3），$E_{20}$=.347/.334、$E_{45}$=.738/.703 | 通过（生产模块 + 时间线） | 退役节点按容量记账、不假设回归；$\delta$ 放宽到 .05–.1；$S\ge10$ 且 $g\lesssim200$ 时 $n\ge4$ 或换恢复通道 |
| 59 | 证书过期不等于不可用：接管与否由漂移后验与地板单调性决定，恢复成本从样本预算降为一次漂移率标定 | v60（v51 闭环地板全曲线 + 2D 随机游走后验，512 样本、$\eta=g$=1、$b$=.05）：$E(\varphi)$ 单调 .0865→1.4180（0→90°，90° 与 $2\sin45^\circ$=1.414 一致）⇒ 切换动作不改地板、只有"换到的帧"改地板；盈亏平衡 $E(\varphi^\star)=E(\theta)$ ⇒ **$\varphi^\star=\theta$**，与证书是否在有效期内无关；Rayleigh 后验 $P(\varphi_\tau>\theta)=e^{-\theta^2/(2\sigma_d^2\tau)}$ ⇒ $\tau^\star=\theta^2/(2\sigma_d^2\ln(1/\alpha_{\rm risk}))$，$\alpha$=.05 时 $\sigma_d$=.05 给 $\theta$=20° **26705** 帧（140 episode）、$\sigma_d$=.1 给 6676、.2 给 1669（8.8）、.5 给 267（1.4）；覆盖 3800 帧生命周期需 $\sigma_d\le$**.133**（20°）/.298（45°）；池耗尽后（$S$=20、$g$=190、300 lifetimes）：$\sigma_d$=.05 时三条降级策略都落到 **.1020** vs 空转 .197/.361/.772，$\sigma_d$=.2、20° 时 bayes-mean .2129 vs 空转 .3612（always 有害率 .097、risk $\alpha$=.05 只接 40% 且有害 .008），$\sigma_d$=.5、20° 时 always .4679（有害 .586，**比空转 .3612 还差**）、bayes .3380（.215）、risk .3522（.020）；漂移率失配按 $\alpha^{1/k^2}$ 放大（$\sigma_d$ 低估 2× 把 5% 变成 **.473**）；oracle 上界 .1301–.4416 | 通过（2D 闭环 + 后验决策） | 已实现 `model/modality_access.plan_degraded_switch`（独立可审计计划：记录 $\alpha_{\rm risk}$/$\sigma_{\rm assumed}$/$\tau$/风险值与年龄上界、显式 `degraded=True`、超预算拒绝、同分量 + 同帧身份 + 门禁判定绑定，`test_modality_access` 31/31）；Lean `DegradedTakeover`（`tail_event_subset`/`tail_event_eq`/`risk_mono`/`tau_star_iff`/`harmful_le_alpha`）已过；未接训练入口；$\sigma_d$ 需跨 episode 标定并按上界取用 |
| 60 | 恢复通道有两笔独立成本：漂移率标定是 $K$ 次探针，证书重签才是 $N^*$ 票 | v61（2D 随机游走 + 卡方界，$K\in\{3,5,10,20,50\}$、$\tau_k=k\cdot190$、$\delta$=.05、400 次重复）：$\hat\sigma^2=\sum\hat\varphi_i^2/(2\sum\tau_i)$ 无偏；naive $\nu=2K$ 在递增年龄网格上覆盖 **.917–.943**（不是上界），Satterthwaite $\nu_{\rm eff}=2(\sum\tau)^2/\sum\tau^2$（$K$=20 为 30.7）修正后 **.940–.978**，$k_{\rm med}$=1.96/1.62/1.40/1.24/1.16；$\tau^\star(\bar\sigma)=\tau^\star/k^2$：$\sigma_d$=.1、20° 时 6676→**4142**（$K$=20，覆盖 3800 帧全程、实际风险 .008）/3295（.85）/2307（.60），$\sigma_d$=.2 时 1669→1036（.25）⇒ 此时约束是漂移率不是探针数；寿命误差（$K$=20）：.1 档上界 **.1476** vs oracle .1365 vs 空转 .3612、.2 档 .3054 vs .2807 vs .3612，有害率 .001–.003（低估 $\sigma/2$ 均值 .2139 但有害率 **.097**）；成本：$K$=20 = **640 成对帧** = $N^*$=1600 的 1/2.5、12800 的 1/20；探针噪声 $\eta\le.5^\circ$ 不影响（单 episode 漂移 1.4–2.8°） | 通过（2D 随机游走 + 卡方界） | 已实现 `model/modality_access.drift_std_upper_bound`（Satterthwaite + Wilson–Hilferty 分位、无 scipy 依赖，`test_modality_access` 34/34）；Lean `risk_mono_std`/`risk_upper_bound_sound` 已过；探针调度未接训练入口；$K\ge10$、$\delta$ 需按上界下达（$\sigma_d$=.2、$K\ge20$ 两格覆盖 .940/.948 略低于名义值） |
| 61 | 恢复通道接成生产策略后，启动延迟是 $\text{min\_probes}-1$ 个 episode，代价 $\approx(m-1)/S\cdot(E_{\rm none}-E_{\rm ideal})$ | v62（**生产** `plan_recovery` 重放 v61 轨迹：$S$=20、$g$=190、300 lifetimes、$\theta$=20°、$\alpha$=.05、$\delta$=.05，四臂配对同轨迹）：$\sigma_d$=.1 时空转 .3612 / oracle .1365 / ideal_bar（同 $\bar\sigma_k$、无启动门）.1746，planner $m$=3/5/10 = **.1870/.2113/.2660**，$\Delta$=+.0123/+.0366/+.0914 与解析 +.0187/+.0373/+.0840 一致到 .008；$\sigma_d$=.2 时 .3132/.3241/.3425（$\Delta$ +.0060/+.0169/+.0354，解析 +.0054/+.0108/+.0243）；动作分布：`probe_more` 比例正好 $(m-1)/S$，$\sigma_d$=.1 时 `switch_degraded` .74/.65/.42、`fail_closed` .16/.15/.13，$\sigma_d$=.2 时 .21/.17/.09 与 .69/.63/.46；$m$=3 已把误差压到 1.9×、$m$=10 只剩 1.36× | 通过（生产策略重放） | 已实现 `model/reference_lifecycle.plan_recovery`（优先级：有效证书 → 探针不足 → 风险预算内降级 → 超预算 `fail_closed` 且标 `needs_recalibration`；只读、不改注册表，`test_reference_lifecycle` 8/8）；$K$（标定预算）与 $m$（启动门）是两个独立旋钮，生产默认取 $m$=3–5；未接训练入口 |
| 62 | 多备用选择必须做多重比较修正：裸 $\delta$ 的覆盖率随 $n$ 掉到 .81，Šidák $\delta/n$ 恢复；真实收益只有 2–6% | v63（Rayleigh 探针 + 卡方上界 + v62 决策链；可交换候选、600 次重复、$S$=20、$g$=190、$\theta$=20°）：覆盖率（名义 .95、$\sigma_d$=.1）：$n$=1 .952–.958，$n$=2 .907–.917，$n$=3 .842–.893，$n$=4 **.812–.843**；Šidák 修正后 .950–.983；被选中者 $\bar\sigma/\sigma$ 中位随 $n$ 从 1.25 降到 1.10（Šidák 1.25→1.21）即选择偏差；寿命误差（$\sigma_d$=.1、$K$=20）$n$=1 .1491 → $n$=4 裸 .1377 / Šidák **.1402**（空转 .3612），$\sigma_d$=.2 时 .3054→.3004（−1.6%）⇒ **均值改善大半来自偏差**；$K$ 10→20 的收益（−13%）大于 $n$ 1→4（−6%） | 通过（选择偏差 + 并集界） | 已实现 `model/reference_lifecycle.select_candidate` / `plan_multi_recovery`（有效证书优先、$\delta/n$ 固定后幂等重算、无候选 `fail_closed/no_candidate`，`test_reference_lifecycle` 12/12）；Lean `SelectionRisk.selection_risk_le`（有限并集界）已过；未接训练入口 |
| 63 | 逐 episode 重看（optional stopping）要么没有保证，要么把恢复通道压死：应固化为一次判定，$\delta$ 按**条件覆盖**标定 | v64（逐 look 重算 $\bar\sigma$、$S$=20、$g$=190、$\theta$=20°、$\alpha$=.05、800 lifetimes）：`naive`（每次 $\delta/n$，总和 $20\delta$）在 $\sigma_d$=.2 的条件覆盖只有 **.930**；严格发放后 `geometric`/`telescoping`/`bonferroni` 的接管率从 .589 掉到 **.024–.139**、误差 .343–.359（空转 .3612）⇒ 通道近乎失效；一次判定（`single`、$m$=3）在 $\sigma_d$=.1 为 **.163**（vs .185–.205）、$\sigma_d$=.2 为 **.316**（vs .34–.36），但条件覆盖只有 .870；$\delta$ 扫描（$n$=2）显示要回到 .95 需 $\delta\approx.02$（接管率 .366→.139、误差 .3158→.3440） | 通过（optional stopping + 条件覆盖） | 已实现 `model/reference_lifecycle.look_weight` / `selection_budget`（naive/single/bonferroni/geometric/telescoping，$\sum_t w_t\le1$，`test_reference_lifecycle` 13/13）；生产默认 `single`（一次判定）+ $\delta$ 按目标条件覆盖标定；未接训练入口 |
| 64 | 残差不能证认定帧：共享子空间秩亏时 Procrustes 解在补集上任意，必须查秩而不是看残差 | v65（生产 `model/frame_estimator.py`，$d$=4/8、$n$=256、50 次重复）：$r<d$ 时残差与满秩同量级（$\sigma$=0 恰为 0），行空间误差 ≈0，而**补集误差饱和在 $\sqrt{2(d-r)}$ 量级**（$d$=8、$r$=2 为 3.560，$d$=4、$r$=1 为 2.398）；残差-only 放行在 $r<d$、$\sigma\le.01$ 时 **1.00**，`ok`（满秩 + 残差）为 **0.00** ⇒ 秩亏会被残差验证 100% 误放；Lean `FrameNonIdentifiability.coset_solution`（$XQ=X$ ⇒ $X(QR)=XR$）与 `unique_of_orthonormal_rows`（$X^\top X=1$ ⇒ 解唯一） | 通过（生产估计器 + 可辨识性诊断） | 已实现 `estimate_relative_frame`（Procrustes + 数值秩，默认 `require_full_rank=True` fail-closed，`test_frame_estimator` 4/4）；接线时 `certify_frame` 前必须先过 `FrameEstimate.ok`；噪声误差界、条件数、跨边三角闭合未做；未接训练入口 |
| 65 | 定帧故障需要**覆盖该边**的冗余环：树不可检、单环不可定位、$m\ge2$ 且覆盖才定位 | v66（生产 `model/frame_consistency.py`、$d$=3、5 模态星形 + 多余边、200 次重复、故障固定 $(0,2)$）：$m$=0（树）检出 **0.000**（任何故障被整体重定帧吸收）；$m$=1 检出 1.000 但定位 **0.000**（歧义 1.000）；$m$=2 定位 1.000（噪声 0）/.870（0.5°）/.210（1° 且故障 2°）、5° 时 .995；$m$=3 不优于 $m$=2（第三个环 $(3,4)$ 不含故障边）⇒ **冗余要覆盖而非堆数量**；阈值（空载最坏环 95% 分位）0/.033–.034/.065–.068；Lean `GaugeCycle.edge_invariant`（全局重定帧不改环积）与 `cycle_shift`（$E_1\mapsto CE_1$ 把环积精确抬成 $C$） | 通过（多模态环一致性 + 单故障定位） | 已实现 `cycle_residual`/`check_cycles`/`localize`（坏环边集交集；为空或 $>1$ 时 `ambiguous`，`test_frame_consistency` 6/6）；多故障下的交集退化未测；未接到注册表退役路径，未接训练入口 |
| 66 | 多故障下交集必失效；定位能力由环族的**边分离度**决定，最小命中集才能解码 | v67（生产 `frame_consistency.min_hitting_sets`、$d$=3、5 模态、10° 故障、100 次重复、阈值按图/噪声重标定）：星形（7 边/3 环、覆盖不均）单故障 correct **.286**（=落在 $\ge2$ 环的 2/7）、双故障 0 / alias .476 / ambiguous .523；$K_5$ 的 10 个三角形（每边 3 环）单故障 **1.000**、双故障交集 **ambiguous 1.000** 而命中集 **.999**；0.5° 噪声下 $K_5$ 单/双为 .963–.968/.970（阈值 .0346/.0356；无噪声回落到下限 .0200） | 通过（多故障组合定位） | 已实现 `min_hitting_sets`（精确枚举最小基数命中集）+ `localize(mode="hitting_set")`（多解即 `ambiguous`，`test_frame_consistency` 9/9）；三故障与更大环族未测；未接注册表退役路径，未接训练入口 |
| 67 | Procrustes 帧误差按 $\sigma d/\sqrt n$ 标度（**不是** $\sigma\sqrt{d/n}$）；残差 $\approx\sigma$ 与 $d,n$ 无关，不能当误差代理 | v68（生产 `estimate_relative_frame`、30 次重复中位、$\sigma\in\{10^{-3},10^{-2},10^{-1}\}$、$n\le4096$、$d\le16$）：对 $n$ 的指数 **−0.451…−0.515**、对 $d$ 的指数 **+1.144…+1.409**；$c'=\text{err}/(\sigma d/\sqrt n)$ 中位 **.639**（范围 .252–.736，$d\ge4$ 为 .63–.74），而 $c=\text{err}/(\sigma\sqrt{d/n})$ 从 .357 漂到 2.943（错误标度）；残差 $\approx\sigma$（$d$=16 时 $n$=64→.00950、$n$=4096→.00999） | 通过（误差标度律） | 诊断公式：给定 $\varepsilon$ 需 $n\ge(0.64\sigma d/\varepsilon)^2$；`estimate_relative_frame` 已报 `residual_rel`；尚未内置预算函数（各向异性/条件数版本未验证）；未接训练入口 |
| 68 | 各向异性让帧误差**亚线性**增长（$\kappa^{0.59}$）：线性 $\kappa$ 界在 $\kappa$=100 时高估约 6.6× | v69（生产 `estimate_relative_frame`、$d$=8、$\sigma$=.01、几何谱、30 次重复）：$\kappa$ 指数 **+0.576…+0.605**（$n$=128/512/2048 为 +0.605/+0.576/+0.588）；$c_\kappa=\text{err}/(\kappa\sigma d/\sqrt n)$ 从 .677（$\kappa$=1）降到 .093–.108（$\kappa$=100）⇒ 相对线性预测越来越小；残差随 $\kappa$ 从 .00989 升到 .02411；精度预算 $n\gtrsim(c_\kappa\kappa^{0.59}\sigma d/\varepsilon)^2$（$\kappa$=100、$\varepsilon$=1e-3 时约 1.4e4，而线性估计要 9e5） | 通过（各向异性标度） | 诊断公式：几何谱实测；单方向病态/重尾谱未测（那会趋近 $\kappa^{1}$），工程上仍建议线性界 fail-closed；未内置预算函数；未接训练入口 |
| 69 | $\kappa$ 指数由**病态方向数**决定：单方向病态 $\approx0$（正交补齐），$\ge2$ 个方向才回到 $\kappa^{0.58}$ | v70（生产 `estimate_relative_frame`、$d$=8、$\sigma$=.01、30 次重复）：单方向谱的 $\kappa$ 指数 **+0.023/+0.020/+0.009**（$n$=128/512/2048，$\kappa$=100 时误差 .00540 vs $\kappa$=1 的 .00466，$c_\kappa$=.0076），双方向谱 **+0.580/+0.607/+0.529**、几何谱 +0.559/+0.584/+0.588（$\kappa$=100 误差 .0628/.0645，$c_{\rm iso}$ 8.88/9.12） | 通过（谱形状决定指数） | 诊断公式：预算应按有效病态方向数 $r_{\rm bad}$ 取指数（$0$ 或 $\approx0.58$），而非条件数本身；$r_{\rm bad}$ 的自动判定阈值与重尾谱未测；未接训练入口 |
| 70 | 定帧证据门默认「满秩 + 病态方向数 $\le1$」：单方向病态可由正交约束补齐，$\ge2$ 个才按 $\kappa^{0.58}$ 放大 | v70 的谱形状表（单方向指数 +0.02、双方向/几何 +0.53…+0.61）作为判据依据；生产 `estimate_relative_frame` 现在返回 `bad_dirs`（奇异值 $\le$ `energy_rtol`·$s_{\max}$ 的方向数，默认 `energy_rtol`=1e-2），`ok` 额外要求 `bad_dirs <= max_bad_dirs`（默认 1）；新测试覆盖单/双方向谱 → ok True/False（`test_frame_estimator` 5/5） | 通过（生产门 + 单测） | 已实现 `bad_dirs`/`energy_rtol`/`max_bad_dirs`；阈值是设计参数（v70 只测 $\kappa\le100$ 的几何/单/双方向谱），重尾谱与 $r_{\rm bad}$ 自动判定未标定；未接 `certify_frame` 前置与训练入口 |
| 71 | 票数不能替代帧证据：`certify_frame` 给出 `FrameEstimate` 时必须同时过它的 `ok` 判据 | v71 接线：`certify_frame(..., evidence=est)` 在 `est.ok=False` 时把 `accepted` 置 False 并追加 `frame_evidence_rejected`（不传 `evidence` 时行为不变）；新测试覆盖 好估计/双方向病态/不传证据三态（`test_modality_registry` 16/16）；依据 v65（秩）、v70（病态方向数 ≤1）、v68（残差不能当误差代理） | 通过（生产接线 + 单测） | 已接线 `evidence` 参数；调用方仍可显式不传（保持旧行为，属有意后门，需在审计里标注）；未把 `localize` 的环结论并进证书、未接训练入口 |
| 72 | 环定位也是证书证据：检出但**歧义**，或唯一嫌疑落在证书锚内，一律拒绝 | v72 接线：`certify_frame(..., consistency=loc)` 在 `loc.detected ∧ loc.ambiguous` 时记 `frame_consistency_ambiguous`；唯一嫌疑的边两端都在证书锚内时记 `frame_inconsistent`；未检出不干预；`accepted` 改为同时要求 `reasons` 为空（fail-closed）；新测试覆盖歧义/锚外/锚内/未检出四态（`test_modality_registry` 17/17） | 通过（生产接线 + 单测） | 已接线 `consistency` 参数；多故障的命中集结论（v67）仍是"多解即歧义"，未做超图解码置信度；未接训练入口 |
| 73 | $\kappa$ 指数是**谱陡峭度的函数**：单方向 0.02 < 几何 0.59 < 幂律 0.75 < 线性 1 | v74（生产 `estimate_relative_frame`、$d$=8、幂律谱 $\lambda_i=i^{-s}$、$\kappa=d^s$、30 次重复）：跨 $s$=0.5/1/2（$\kappa$=2.8/8/64）的 $\kappa$ 指数 **+0.762/+0.768/+0.725**；$c_\kappa$ 从 .470 降到 .188（$c_\kappa$ 中位 .328）⇒ 越陡越接近线性界（$s$=2 时线性高估约 5.3×）；残差 .01727→.02695 仍与 $\kappa$ 弱相关 | 通过（谱族标度） | 诊断法则：$\alpha$ 只有三个实验点，无可解析形式；工程默认 $\alpha$=1（线性）fail-closed，能测谱时用实测 $\alpha$；未测 $s>2$ 与谱估计误差；未接训练入口 |
| 74 | 组合契约成立：估计 → 环一致性 → 证书三门 → 恢复规划，证据门失败会一路传到 `fail_closed` | v75 端到端测试（`test_reference_lifecycle` 14/14）：好估计 + 无环故障 ⇒ 证书 `accepted`，`plan_recovery` 走 `switch_valid`/`fail_closed`；把同一批票配上"双方向病态"估计 ⇒ 证书记 `frame_evidence_rejected` 且 `accepted=False`，`plan_recovery` 只能 `fail_closed`（降级路径也被帧身份/预算挡住） | 通过（端到端组合） | 组合契约已在单测层面锁定；`plan_recovery` 仍是纯规划、不改前置；未接训练入口 |
| 75 | 单入口 `certify_and_plan`：证书三门失败即 `fail_closed`，不进入恢复规划 | v75 接线：`model/reference_lifecycle.certify_and_plan` 先 `certify_frame(evidence, consistency)`，被拒时返回 `fail_closed / certificate_rejected:<理由>`（`needs_recalibration=True`），不再调用 `plan_recovery`；新测试覆盖 通过/被拒 两态（`test_reference_lifecycle` 15/15） | 通过（单入口 + 单测） | 已实现单入口；只把"证书→规划"串起来，多备用选择仍走 `plan_multi_recovery`；未接训练入口 |
| 76 | G2 定帧链的回归基线：估计 → 一致性 → 证书 → 单入口规划，全链 **123** 项测试通过 | v76 回归：`test_frame_estimator`(5) + `test_frame_consistency`(9) + `test_reference_lifecycle`(15) + `test_modality_access`(34) + `test_modality_registry`(17) + `test_reference_monitor`(24) + `test_reference_calibration`(19) = **123 passed**（CPU、秒级）；对应 Lean `FrameNonIdentifiability`/`GaugeCycle`/`SelectionRisk`/`DegradedTakeover` 均已过 `lake build LeanMath` | 通过（回归基线） | 新改动必须先跑这条基线；它**不**覆盖真实数据、训练入口与 G3 生产掩码 |
| 77 | 多备用选择可要求"证书带帧证据"：`has_evidence` 记录证书是否由 `FrameEstimate` 出具，`select_candidate(require_evidence=True)` 过滤裸票证书 | v77 接线：`FrameCertificate.has_evidence`（`evidence is not None`）；`select_candidate` 新增 `require_evidence`，只接受"有效 + 带证据"的候选，否则 `mode="none"`（fail-closed）；新测试（`test_reference_lifecycle` 16/16） | 通过（选择门 + 单测） | 默认 `require_evidence=False`（兼容既有调用）；多备用入口 `plan_multi_recovery` 尚未暴露该开关；未接训练入口 |
| 78 | 多备用入口也走证据门：`plan_multi_recovery(require_evidence=True)` 把裸票候选整个排除 | v78 接线：`plan_multi_recovery` 透传 `require_evidence` 到 `select_candidate`；开启后只有"有效 + 带证据"候选可被选中，全被排除时返回 `fail_closed / no_candidate`（新测试，`test_reference_lifecycle` 17/17） | 通过（多入口接线 + 单测） | 默认已在 v89 翻为 `True`；旧证书需重签或显式豁免；未接训练入口 |
| 79 | 单入口默认强制帧证据：缺 evidence 即 certificate_rejected:no_evidence | v79：certify_and_plan 默认 require_evidence=True（新函数无外部调用方），缺证据直接 fail_closed 并标 needs_recalibration；test_reference_lifecycle 18/18 | 通过（默认收紧 + 单测） | 多入口与 certify_frame 仍允许不传证据；接线前需迁移旧证书；未接训练入口 |
| 80 | 组级掩码可做成可审计二值决策：κ 阈值 + 端点支配 + 整组×每层列恒定，未标定即 fail-closed | v80（Lean `MaskCost`：差值恒等式、κ 规则、三条单调性、端点支配；`model/reliability_mask.py` + `tests/test_reliability_mask.py` 10/10）：决策与"掩码期望误差更小"逐点等价；异质组只掩超阈值组、每列恒定、展开到组内全部 head；缺失/未标定/非法单元一律掩 | 通过（Lean + 生产决策器 + 单测） | κ 仍要 held-out 标定；多故障汇总在调用方；线性化不覆盖 v25 深度放大；未接前向 |
| 81 | 退役/接入更新共享主干是**重定帧**而非信息丢失：旧模态几何不变、旧 decoder 全部失效；默认应冻结主干 + 新模态适配器，任何主干更新（含回放）都要求旧模态重认证 | v81（CPU toy、$d$=8、10 seeds）：`naive` 的 `gauge_B` .0039（纯换基）但旧读出 .0495→1.3511（27×），100 行旧 B 重拟合回到 .0523；`freeze` 旧侧零漂移但新模态残差 1.345≈√2，加适配器后 .0711；50% 回放仍 `gauge_B` .4733 / 旧读出 .6769 / 新模态 .6750（两头不靠）；四臂重认证读出全部 .0523–.0528 | 通过（toy） | 线性满秩、正交前端、合成数据；未覆盖非线性秩塌缩、真实非正交特征（v55）、适配器容量与探针预算（v59/v60）；未接生产 |
| 82 | 接入协议必须显式声明是否更新共享主干：默认冻结；要求更新时须出示旧模态探针并列出全部在用节点的重认证义务，否则 fail-closed | v82（`plan_attach(shared_trunk_update, recertification_probes)`、`AttachPlan.requires_recertification/recertification_evidence`；Lean `TrunkRegauge`：`gram_invariant`、`stale_readout_witness`（距离 0 / 旧读出误差 2）、`adapter_exists_1d`；`test_modality_access` 39/39，新增 5 例） | 通过（Lean + 生产计划 + 单测） | 只在计划层，未接前向；探针数量/预算未定（v59/v61）；"全部在用节点"是保守上界 |
| 83 | 适配器接入必须出示帧证据：留出配对的 `FrameEstimate.ok`，训练损失不能替代；证书优先于适配器 | v83（`AdapterEvidence(frame, frame_version, rows)` + `plan_attach(adapter=...)`）：满秩适配器 ⇒ `calibration="adapter"`、`certificate_version=frame_version`、`adapter_rows`；秩亏（残差仍小）⇒ `adapter_evidence_rejected`；同给坏证书 + 好适配器仍按证书拒绝；非桥接接入忽略适配器；`test_modality_access` 43/43，新增 4 例 | 通过（生产计划 + 单测；复用 v65/v70/v71 的 Lean 结论） | 只在计划层，未接前向；`rows`/残差阈值的标定未定；真实特征非正交（v55）时适配器可能不成立 |
| 84 | 帧 `ok` 只保证可辨识，不保证误差小：适配器还必须满足 $n\ge(c\sigma d/\varepsilon)^2$ 的样本预算，否则 `adapter_underpowered` | v84（`frame_estimator.required_rows` 反解 v68 标度 + `plan_attach(adapter_max_error=5e-2)` 门；Lean `FrameSampleBudget`：`err_scale_le_iff`、`err_scale_antitone`、`err_scale_mono_sigma`）：`test_frame_estimator` 7/7（反解/舍入边界、零残差与非法预算）、`test_modality_access` 45/45（样本不足拒绝、充足时记录 `adapter_min_rows`） | 通过（Lean + 生产门 + 单测） | $\kappa>1$ 的谱放大不在函数内猜（v74），由调用方按线性上界乘入；$\sigma$ 用残差代理；未接前向 |
| 85 | 样本预算必须把谱放大算进去：`FrameEstimate.cond` 进 $\kappa^\alpha$（默认 $\alpha$=1 线性上界），各向异性帧需要更多配对 | v85（`FrameEstimate.cond = s_max/s_min`、`required_rows(kappa=None→cond, alpha=1)`、`plan_attach` 拒绝 `cond` 非有限的适配器；Lean `err_scale_mono_const`）：等方性 `cond`≈1.3 时预算 1–12 对，谱缩放 1/20 时同一预算需 >64 对 ⇒ 拒绝；`test_frame_estimator` 8/8、`test_modality_access` 46/46 | 通过（Lean + 生产门 + 单测） | $\alpha$ 仍取线性上界（v74 实测指数更小 ⇒ 更保守）；不改任何模型默认；未接前向 |
| 86 | 适配器路由只认证正交帧：条件数看不出非正交，Procrustes 残差才看得出；`residual_tol` 是非正交预算，白化后恢复但必须写进 `frame_version` | v86（CPU toy、$d$=8、$n$=512、10 seeds）：`orth` .0100 放行、`scale1.1` .0358 放行、`scale1.2` .0686 起拒绝、`shear0.3` .0746 拒绝而 `cond` 仍 1.234；双侧 ZCA 后全部 .0096–.0101、`cond`=1、全放行 | 通过（toy） | 合成高斯、线性、满秩；不覆盖非线性前端、白化估计误差与真实语义结构；未改生产默认 |
| 87 | 适配器必须声明参数化类别：`free`（$d^2$）在小样本过拟合、`orth` 需白化才能吸收非正交关系；私有内容决定误差地板 | v87（CPU toy、$d$=8、10 seeds、$n$=16/64/512）：留出地板 .28–.29；$n$=16 两类 .35–.42；$n$=512 `scale1.5` 的 `orth` .3513 vs `free` .2798、白化后 .2828；`free` 对白化逐位不敏感；36/36 旧 B 漂移 0 | 通过（toy） | 线性合成、独立高斯私有内容；不覆盖非线性适配器、正则化选择、$n<d$ 白化不可逆；未改生产默认 |
| 88 | 非正交适配器必须显式声明前处理与帧版本：残差超正交预算即拒绝，白化不能事后补 | v88（`AdapterEvidence.preprocessing` + `plan_attach(adapter_orth_tol=2e-2)`；v86 标定：正交 ≈.0100、`scale1.1` .0358、`shear0.3` .0746）：未声明 ⇒ `adapter_nonorthogonal_undocumented`；声明 `zca` ⇒ 放行并记录；正交残差 ≤2e-2 不需声明；`test_modality_access` 48/48 | 通过（生产门 + 单测） | 2e-2 由 v86 标定、不是定理；只到计划层；未接前向 |
| 89 | 多备用路径的证据门默认必须开启：裸票证书不再被选中，旧证书只能重签或显式豁免 | v89：`select_candidate`/`plan_multi_recovery` 的 `require_evidence` 默认改为 `True`；默认下裸票候选 `mode="none"` / `fail_closed:no_candidate`，显式 `False` 才回到旧行为（`test_reference_lifecycle` 18/18） | 通过（默认收紧 + 单测） | 显式豁免是兼容后门，必须审计且重签后移除；`certify_frame` 本身仍允许不传证据；未接训练入口 |
| 90 | 原始真实图文特征不满足正交帧前提：生产门整体拒绝，白化只修协方差、不修残差；跨半帧差 ≈1.36 ⇒ 无固定帧 | v90（只读探针、真实 ckpt、4096×256 配对 `final_mean`）：四变体 `ok=False`；`raw` 秩 141/256、残差 .423、`cond` 243、`bad_dirs` 168；`zca` 秩 255/`cond` 1.55 但残差 1.234；CCA $\rho_0$ .800、无 $\rho>0.9$、13/256 $>0.5$、均值 .236；跨半帧差 1.362–1.369 | 通过（真实特征、只读） | 单 ckpt/单 bank、CCA 同批行略乐观；未测 CCA/岭投影后的重估；未改生产默认 |
| 91 | CCA 子空间里也没有可认证的正交帧：门槛需 $\bar\rho\ge.99875$，真实 train 最高 .633；岭桥留出残差 ≈1.0 ⇒ 无可外推线性对应 | v91（只读、75/25 切分、岭白化 + CCA）：$k$=8–256 全 `ok=False`，test 残差 1.053–1.227；$k$=8 train $\bar\rho$ .633（解析 .857）vs test 1.062（反推 .44）；岭桥留出残差 raw 1.016 / 白化 1.032 | 通过（真实特征、只读） | 单 ckpt/单 bank、pooled `final_mean`；线性类；不证明该 ckpt 无跨模态结构，只说明此粒度下线性帧不可认证 |
| 92 | 换表示层救不回跨模态线性对应：四层岭桥留出残差都 ≥1.16，PCA(32) 满秩但残差 .93–1.48；瓶颈是配对内容而非空间 | v92（只读、512 行配对、75/25 切分、embed/frontend/head/final 四层）：岭桥 1.222/1.555/1.193/1.159；PCA 残差 1.485/1.005/.929/1.152、rank 32/32；CCA test 读数受 $n$=128/$d$=32 样本偏差支配 | 通过（真实特征、只读） | 单 ckpt/512 行；高维层受样本量限制（v93 已把 ~1.0 岭桥归因到 $n_{\rm train}$=384 欠定） |
| 93 | token 级最优配对也不产生可认证帧，但线性信号存在；v91/v92 的 ~1.0 岭桥是 $n$=384 欠定所致 | v93（只读、512 样本 token 特征、98 304/32 768 对）：匹配 vs 随机残差 .5159/.5320（train）、.6095/.6233（test）、总体 .6556/.6553；岭桥 **.3678**/.3764；rank 91、cond 49.95、`ok=False`；严格匹配臂仅 94/16 对 | 通过（真实特征、只读） | 单 ckpt、余弦匹配非内容真值、线性类；未测训练后的共享子空间 |
| 94 | 自由线性适配器可作第二条桥接证据：留出残差 + $n\ge d^2$ 参数预算；证书 > orth > free | v94（`LinearAdapterEvidence` + `plan_attach(linear_adapter=...)`）：放行记 `calibration="adapter_free"`/`adapter_class="free"`/预算；`rows<d²`、残差超 tol、未标定分别拒绝；正交与证书优先；`test_modality_access` 52/52 | 通过（生产计划 + 单测；依据 v87 toy） | $d^2$ 是设计阈值非定理；留出残差由调用方给；未接前向 |
| 95 | 认证帧的误差上界必须从闭环门收缩裕度里扣除：$c_{\rm true}\le c_{\rm hat}+\eta\varepsilon a$，否则会把 abstain 判成 open | v95（Lean `FeedbackFrameSlack`：`norm_sub_le`/`perturb_le`/`contraction_bound`；`feedback_gate(frame_error_bound, a_norm)`；2000 组随机 2D 数值验证最大超出 4.8e-9；`test_feedback_gate` 11/11） | 通过（Lean + 生产门 + 单测） | 只给范数上界，不证 $\varepsilon$ 的统计置信与 $c$ 的估计；未接前向 |
| 96 | 帧误差上界可由样本量正向算出：$\hat\varepsilon=c\kappa^\alpha\sigma d/\sqrt n$，与 `required_rows` 严格互逆，可直接喂闭环门 | v96（`rotation_error_bound`；单测在 $n$=1/need/need+1/4·need 上逐点验证互逆；Lean `FrameSampleBudget.err_scale_le_iff`；`test_frame_estimator` 10/10） | 通过（生产函数 + 单测；复用 Lean） | 仍用残差代 $\sigma$、$\alpha$=1 上界；未接前向 |
| 97 | 容量不是残差瓶颈：MLP 只比线性岭桥好 1–2%，剩余 .34 来自数据/配对；朴素共享编码器会塌缩 | v97（真实 token 特征、98k 对、75/25 切分）：ridge .3436 vs MLP .3369/.3407；shared64（线性/2 层）塌缩到 rank 9/2（残差 1.10/.86） | 通过（真实特征、只读） | 单 ckpt、余弦匹配、CPU 小网络；shared 臂是优化失败，不代表学习型子空间不可行 |
| 98 | VICReg 修复塌缩，但共享空间对齐残差 .416–.484 仍差于直接预测 .337–.344，帧门仍拒绝 | v98（真实 token 特征、98k 对、20 epochs）：dim 64 → 残差 .484/秩 64/`min_std` .57；dim 256 → .416/秩 209/`cond` 16.7；两臂 `frame_ok=False`（.465/.391）；白化残差 1.55 | 通过（真实特征、只读） | 单 ckpt、CPU 小网络、未扫 λ/容量/对比损失；后验拟合非训练中的共享塔 |
| 99 | 真实 token 特征里可预测的是样本无关语义、实例对应≈0：跨样本配对几乎不劣于同一样本配对 | v99（真实 token 特征、98k 对、75/25）：帧残差 .5159/.5163/.5638（same/cross/random，train）、.6095/.6183/.6519（test）；岭桥 .3436/.3505/.3988 | 通过（真实特征、只读） | 单 ckpt、余弦匹配；不证明训练中的共享塔或 region–phrase 真值配对同样不可用 |
| 100 | 换成**真值** region–phrase 配对也没有实例对应：GT 与错位/跨图配对的检索与帧残差同值，跨半帧差=√2 | v100（真实 `region_c49`/`c60` 特征、Flickr30k Entities chain 真值、train 294 对 / eval 113–137 对）：同图判别 student **.218/.242、.286/.301**（c60 .243/.259），native .235/.242、.366/.301；全局检索 GT top1=.0034（=chance）而错位/跨图同值，GT−错位 MRR 的 95% CI 全部跨 0；帧残差 GT/错位/跨图 = .342/.340/.343（train）、岭桥 .308/.309/.309；跨半帧差 **1.408–1.411**（自读 .31、互读 .44）；去均值后同图 top1 仍 ≤chance、GT−错位 CI 跨 0、岭桥 **1.007**；正对照（注入 `y=x+ε`）检索 top1=1.000、满秩子空间帧恢复误差 .044 | 通过（真实特征、真值配对、只读） | mean-pool 口径；塔的 attention-pool/MAP 读出未测；64+32 图、train 秩 234/256，`ok` 本就不可能通过；不证明"多模态对应不存在" |
| 101 | 有对应、但没有帧：同一估计器在四个读出位置上都说"没有正交帧"，跨半帧差≈√2；塔池化读出把实例对应保住（i2t .84） | v101（真实 eval1024、p0h init / A_img s100 / rand0 四个文件）：final 残差 .242–.381、precore .449–.797、frontend .408–.489、**teacher pool .608**；跨半帧差 **1.328–1.407**（四个 tap 全贴 √2）；相似变换后残差几乎不变（teacher .604、final .339）；检索 top1：学生侧全部 **.000–.002**（≈机会），**teacher pool .837–.839 / .833**；去均值后残差 .79–1.25、去长度后 .98–3.45，仍无帧 | 通过（真实特征、只读） | 单 ckpt 族、Flickr30k eval1024、每图 1 caption；不含 region crop / decoder 侧；岭桥在 1024 维被 n 限制，只能当上界 |

| 102 | 非正交关系的正交帧残差有**尺度下界** $\lvert s-1\rvert/s$（$s=\lVert Y\rVert_F/\lVert X\rVert_F$），可达、不可放宽；生产只报 `scale`/`scale_floor_rel` 以归因、不改 `ok` | v102（Lean `ScaleFrameFloor` 7 条、`lake build LeanMath` 通过；`FrameEstimate.scale`/`scale_floor_rel` 只报不判，3 项新单测 `test_frame_estimator` 13/13；v101 四个 tap 实测 $r\ge$ 下界：precore **.770 vs .733**（$s$=3.749、超出仅 .037）、teacher .608/.274、final .339/.049、frontend .408/.088；尺度归一后 .443/.604/.339/.408 仍全拒） | 通过（Lean + 生产诊断 + 真实数据核对） | 只覆盖同刻配对与 Frobenius 尺度；SVD 版 $\min_R\lVert A-R\rVert^2=\sum(\sigma_i-1)^2$ 与 $s$ 的估计误差未形式化；不改任何门限 |

| 103 | 语义新模态需要**第二条证据路线**：配对检索相对置换零的超出可放行接入，但不能替代帧证书 | v103（真实 eval1024、$B$=400、$\alpha$=.05）：零均值 .0009（chance .00098）、$q_{.95}$ .0020–.0029；teacher pool top1 **.839**（lift +.836）通过，final/precore/frontend .000–.002 全拒；`plan_semantic_attach` 实现 4 条 fail-closed + 不桥接/不更新主干/读出私有（`private_until_frame`），`test_modality_access` **55/55** | 通过（真实数据标定 + 生产协议 + 单测） | 置换零是 MC 分位不是解析界；多候选未做 $\delta/n$ 修正；不证明语义正确性；未接前向 |

| 104 | 对应型证据的 $n_{\min}$ 可由**功效曲线**标定：10% 正确配对在 $n$=128 已有 1.00 功效，$n$=64 为 .83–.88、$n$=32 为 .46–.54 | v104（真实 teacher pool、人工稀释 $\rho$、24 次重复、$B$=200 列置换）：$\rho$=1/0.5 全 $n$ 1.00；$\rho$=0.2 在 32 为 .88–.92、$\ge64$ 为 1.00；$\rho$=0.1 为 **.46–.54 / .83–.88 / 1.00**（$n$=32/64/128+）；$\rho$=0 误放 0–.04；四个学生 tap 全格 0–.12（名义 $\alpha$=.05）⇒ 生产 `min_pairs` 默认从 256 改为 **128**（v103 的 256 是未标定设计值） | 通过（真实数据功效曲线 + 生产默认更新 + `test_modality_access` 55/55） | 单 ckpt 族；稀释是人工构造的弱信号，不代表真实弱模态；24 次重复的分辨率约 ±.04；多候选 $\delta/K$ 修正仍未做 |

| 105 | 多候选同时筛选必须折算显著性：证据记录分位水平与已折算候选数，规划器核对，不匹配即 fail-closed | v105（`CorrespondenceEvidence.alpha/candidates` + `plan_semantic_attach(alpha=…, candidates=…)` 的 `correspondence_level_mismatch`；Šidák $\alpha_K=1-(1-\alpha)^{1/K}$）：实测 $K$=2（$\alpha_K$=.0253）时 $\rho$=.1 在 $n$=64 为 **.92**、$n\ge128$ 仍 **1.00**；$K$=4（.0127）时 $n$=128 仍 **1.00**、零信号 0.00 ⇒ 128 在 $K\le4$ 下仍够用；`test_correspondence` 6/6、`test_modality_access` 55/55 | 通过（协议 + 真实数据功效核对 + 单测） | 只有 Šidák/Bonferroni 型控制（候选相关时偏保守）；$\rho<.1$ 的弱信号未测；不覆盖"候选间共享配对"的降维效应 |

| 106 | 对应型接入必须有**提升**出口：攒够帧证据后从私有读出升到共享帧读出，且必须带重拟合预算；提升比接入更严 | v106（`plan_promote` + `PromotePlan`）：证书须 `accepted`+`has_evidence`+`covers([node])`（裸票 ⇒ `promotion_requires_frame_evidence`，v65），适配器须 `frame.ok`，`frame_version` 须一致（v41），对应仍须 `top1 > max(q95, 2/n)`（v103 否则 `correspondence_lost`），`readout_refit_rows > 0`（v81：换帧后旧读出 .0495→1.3511、100 行重拟合回 .0523）；`test_modality_access` **58/58**（新增 3 项） | 通过（协议 + 复用 v81/v65/v71/v77/v103 证据 + 单测） | 只预演、不执行重拟合；单节点提升、无原子性；不验证提升后误差实际恢复；不处理提升后旧证书失效（另走 `plan_switch`/退役） |

| 107 | 提升的读出迁移有三条路线，代价差一个量级：陈旧私有读出 ≈29× 地板；正交帧下 `shared` 只需 $n_{\rm cal}\approx2$–$4d$；非正交帧 `shared` 卡在 3× 地板，白化或 `refit`（≈4–8d 行）修复 | v107（合成、$d$=16/$m$=4、5 seeds）：floor .053、private .075；**stale 1.512–1.552**；正交 shared .135/.078/.075/.073（$n_{\rm cal}$=16/32/64/512）、白化 .321/.088/.073；带尺度 shared **.157–.184（不收敛）**、白化 .089→.074、refit .076；refit 曲线 16/32/64/128/256 = .292/.099/.083/.078/.075；`plan_promote` 的 `readout_route`（refit/shared）落地，`test_modality_access` 59/59 | 通过（合成 toy + 协议 + 单测） | 线性、独立高斯、单模态；$d$=16 常数不可外推；只测一个带尺度帧（未扫剪切/秩亏）；未测非线性读出与多模态共享读出冲突 |

| 108 | 计划层的生命周期必须做**组合**测试：退役拆分量→桥接要证书、语义接入→提升→不可重复提升、切换要同分量同帧+门禁；证书只绑 id 不绑节点版本 | v108（`tests/test_modality_lifecycle.py` 3 项端到端）：退役报 `stale_certificates`/`requires_recertification` 后桥接无证书 ⇒ `bridge_uncertified`，有证书 ⇒ `merges`+帧秩 2；接入→提升放行且 `stale_readouts=(node,)`，再提升 `already_framed`、退役后 `retired_node`；切换三段门通过并列出 `superseded_certificates`，门禁拒 ⇒ `gate_joint_failure_evidence`→写回 `coupled`→再问 `gate_coupled_persisted`，帧身份/锚不覆盖分别 `frame_version_mismatch`/`certificate_anchors_mismatch` | 通过（端到端组合 + 单测） | 证书不绑节点版本/注册表世代：跨注册表重建且 id 相同时旧证书仍被接受（靠 id 命名空间纪律兜底，schema 变更未做）；不覆盖并发提升与重签流程 |

| 109 | 证据必须能绑定**注册表世代**：同 id + 同帧身份的旧证书在换表重建后仍会被 `covers()` 接受 | v109（`ModalityRegistry(epoch)`；`FrameCertificate`/`AdapterEvidence`/`LinearAdapterEvidence.registry_epoch`；`plan_attach` 桥接证书与两条适配器、`plan_promote`、`plan_switch` 比对，不一致 ⇒ `certificate_registry_mismatch` / `adapter_registry_mismatch`）：同 id 重建（gen-2）后旧证书（gen-1）被拒、新证书放行；空串=未绑定保持旧行为；`test_modality_access` 61/61、`test_modality_lifecycle` 4/4 | 通过（协议 + 端到端 + 单测） | 世代是**元数据纪律**不是防伪（可伪造相同 epoch），只关闭无意的跨世代复用；未覆盖并发与重签流程 |
| 110 | 对应门的**拒绝侧**必须挡住已知负例：只在正例上验证过的门可能对任何输入恒放行 | v110（v100 的真值 region–phrase bank、2 个 ckpt × student/native、$B$=400、$\alpha$=.05、`min_pairs`=128，走生产路径 `correspondence_evidence`→`plan_semantic_attach`）：留出 `gt` top1 **.000–.0088** vs chance .0073–.0088、零分位 .0146–.0219 ⇒ 全部 `correspondence_below_null`（$n$=113 先报 `correspondence_underpowered`）；train（$n$=294）**.0034**、零分位 .0070–.0102 同拒；跨半帧差 **1.408–1.411≈√2** 使 `frame_present_use_frame_path` 不误触发；合成 10% 对应（`inject10`）top1 **.099–.102** 且在 $n\ge137$ 放行 | 通过（第二个真实 bank：拒绝侧 + 接线核对） | 只 1 个 bank；正控是**注入**（本 bank 的 GT 配对本身是噪声，保留 GT 造不出正例）；不测功效（v104），也不证明对其余语义模态可用 |
| 111 | 读出作用域必须**可执行**：`private_until_frame` 只有在运行时被拦截才是边界；混用私有/共享读出的误差由帧缺口决定（正交帧 $\sqrt2$、翻转 2），不是容差问题 | v111（`model/readout_routing.py`：`ReadoutBinding`/`RouteDecision`/`ReadoutRouter`；共享读只对 `scope="shared"` + 帧身份一致 + 世代一致 + 未作废放行，私有读只对 `scope="private"` 放行，`route_batch` 任一不合格即整批拒绝并列出 `blocked`；`apply_attach`/`apply_promote` 只接受放行计划，按 `stale_readouts` 与 `plan.frame_version` 写绑定；Lean `ReadoutScope` 5 条：平方恒等式、相对形式、正交帧 $\sqrt2$、翻转 2、全局界 2；v107 的 29× 地板是该恒等式在标签空间的再现）；`test_readout_routing` 5/5 | 通过（协议 + Lean + 单测） | 只做访问控制（不判绑定合法性、不计算统计、不改前向）；`frame_version` 是路由器级单一身份，不支持多帧并存；并发提升/退役无原子性；退役后重新绑定需要新注册流程（当前直接拒绝） |
| 112 | "用线性映射代替帧"的提升捷径：**能读到对应，但不是共享帧**——残差最优的映射会毁掉对应，而 student Z 的对应只在有监督线性读出下可见 | v112（真实特征、fit 4096 / eval 1024 **零重叠**、p0h_init 与 c541_A_s100 双 ckpt）：teacher pool 原始 i2t **.833** vs L2 最优岭 **.376**（残差 .645）、正交 .433、去共模岭 .609，打乱配对零 .0007–.0013；student Z raw 与去共模余弦都 **.001**（=chance），去共模岭 **.125/.113**（双 ckpt）、t2i .123/.112、零 .0003–.0016；秩预算 $k$=64/256（25%）已拿 91%（.111/.122）；跨半映射距离 $\lambda$=1e-4 为 3.44/8.81、$\lambda$=1 才 .030/.235 但检索压到 .071/.575；`nomask_fit→masked_eval` 塌到 .005 ⇒ 映射绑定前处理 | 通过（测量 + 双 ckpt 复现 + 两种零） | 只两个 ckpt、mean-pool、每图 1 caption；top1 不是任务收益；不覆盖 token/非线性读出；**不改变** `plan_promote` 的帧证据要求（线性映射不是帧，只能维持私有读出） |
| 113 | 拟合读出与零分布必须同源：用配对拟合的读出不得配"行置换零"，否则门测到的是映射容量而不是节点对应 | v113（`CorrespondenceEvidence.readout_fit_pairs`/`null_source`；`plan_semantic_attach` 与 `plan_promote` 在 `readout_fit_pairs>0 ∧ null_source≠shuffled_fit` 时 `correspondence_null_mismatch`；`correspondence_evidence()` 仍只算行置换零并把声明写进证据；非法 `null_source` 直接 `ValueError`）；`test_correspondence` **8/8**（新增 2 项：接入的放行/拒绝与非法值、提升的拒绝与放行） | 通过（协议 + 单测） | 声明是**元数据纪律**（无法验证零真的重跑了同一流程）；只覆盖对应证据，不覆盖残差/帧证据；`readout_fit_pairs=0` 保持旧行为 |
| 114 | 证书必须绑定**被认证的节点版本**：`epoch` 只有整表粒度，局部升级（只换一个节点、`epoch` 不变）旧证书仍被 `covers()` 接受；重签必须重新出证据，不得继承 | v114（`FrameCertificate.node_versions` + `version_mismatches`；`certify_frame(node_versions=…)` 只许绑锚内节点；`plan_attach` 桥接 / `plan_promote` / `plan_switch` 不一致 ⇒ `certificate_node_version_mismatch`；`plan_resign` 给 `certificate_unbound` / `anchor_missing` / `node_version_changed` / `up_to_date` 与 `bind_versions`，需要重签时 `must_reframe=True`）；`test_modality_lifecycle` **7/7**（新增 3 项：提升拒绝、桥接拒绝+重签恢复、旧证书 unbound 被标记） | 通过（协议 + 端到端 + 单测） | 版本号是元数据（可伪造）；不一致即拒、无宽限期；`plan_resign` 不签发也不验证新证据；并发重签无原子性 |
| 115 | 证据世代必须**持久化**：`epoch` 只存在内存里时，忠实保存/重载会丢掉世代绑定（误拒绑定证书，或让 v109 静默失效） | v115（`ModalityRegistry.to_dict`/`from_dict` 读写 `epoch`，缺失按空串兼容；同世代重载后桥接证书放行、改成 `gen-2` 的重载被 `certificate_registry_mismatch` 拒绝）；`test_modality_registry` **18/18**（新增 1 项；并清掉两处同名重复定义——后者静默覆盖前者，原"17/17"实际只有 15 个不同用例） | 通过（bug 修复 + 单测） | 只修持久化、不改绑定语义；`epoch` 仍是元数据纪律（可伪造）；旧格式（无 `epoch` 键）读回仍是未绑定 |
| 116 | 拟合读出的对应有**独立样本预算**：评估集大小不能替代拟合集大小；v103 的 `min_pairs`=128 只值参照平台的 5–6% | v116（真实特征、$d$=256、去共模岭 $\lambda$=1e-3、双 ckpt，$n_{\rm fit}$=128/256/512/1024/2048/4096）：p0h i2t .0078/.0117/.0361/.0693/.0996/.1250、c541 .0059/.0088/.0244/.0625/.0908/.1133 ⇒ 80% 参照平台在 **8d**、16d 仍未饱和；128（0.5d）只有 5–6%（chance .001） | 通过（测量 + 双 ckpt 复现） | 单 $\lambda$、$d$=256、mean-pool；"平台"取本地最大 $n$ 且该点未饱和；同一探针扩到 $d$=768 时曲线**非单调**（.14/.14/.07/.20/.43/.56），sub-$d$ 区由正则主导 ⇒ "8d" 只适用 $d$=256、$n\ge0.5d$；未扫非线性读出 |
| 117 | 一批计划连在一起可能非法：顺序依赖（先退役再接入）、重复 id / 重复边只会在应用时才炸；提升/切换没有注册表写回，不能在序列里假装可回滚 | v117（`AttachPlan.node_spec`/`supports` 使计划可重放；`plan_sequence` 在 `to_dict`/`from_dict` 副本（含 `epoch`）上按序应用，返回 `failed_index`/`failed_reason`/`applied`/`components_before/after`，四种拒绝 `step_rejected`/`conflict`/`unsupported_step`/`empty`）；`test_modality_lifecycle` **10/10**（新增 3 项：顺序反转冲突、重复接入、被拒步与不支持的步） | 通过（协议 + 端到端 + 单测） | 只覆盖接入/退役；不做自动回滚（提升/切换的外部状态不在表内）；`conflict` 依赖注册表自身 fail-closed；并发仍不覆盖 |
| 118 | 拟合读出的**跨 ckpt 可移植性**：真实小步漂移（同 init + 100 步）下读出仍保留大半，**均值是唯一被验证可单独救回的因素**（v119 修正：帧与尺度也在变）；v81 的 27× 是全局旋转 toy，不是小步漂移 | v118（两 ckpt 的 fit/eval 图像同序、$d$=256 去共模岭、i2t）：in-A/in-B **.125/.113**（λ=1e-3）；cross（目标 ckpt 自己均值居中）**.075–.103**、λ=.1 时 **.1025**（in-A/in-B 为 .1006/.0957）；cross（源均值居中）**.002–.006 = chance**；打乱拟合零 .000–.002；teacher pool（d=768、特征逐位相同）`cross ≡ in` 作正控；同探针的 d=768 预算曲线非单调（.14/.14/.07/.20/.43/.56），"8d" 只适用 d=256、n≥0.5d；v119 几何：去均值后 student 残差 .497/.591、尺度 .779/.656、到恒等帧距离 .299/.245 ⇒ 迁移存活靠近恒等读出 + 余弦对共同线性变换不敏感，**不是帧未变** | 通过（测量 + 双 ckpt + 正控） | 同 init + 100 步、单 dataset、mean-pool、线性读出；更长训练/跨架构未测；"重居中够用"是观测不是判据，协议不因此加 recenter 路线 |
| 119 | 跨 ckpt 漂移的**几何**：去均值后 A→B 仍是全局线性变化（尺度 + 帧 + 非等距残差），并非"只是平移"；迁移存活的原因是近恒等读出 + 余弦对共同线性变换不敏感 | v119（同 v118 的两 ckpt、eval 图像同序、各自 fit 均值居中）：student image/text 去均值残差 **.497/.591**、尺度 **.779/.656**、到恒等帧距离 **.299/.245**、跨半差 .316/.193；teacher 正控残差 **.0085/.0003**（特征逐位相同）但帧距离 .014/.175、跨半差 .96/.94 ⇒ 数据相同时旋转不可辨识（v65）；对照 v118：λ=.1 迁移 .1025 ≈ in、λ=1e-3 只 .075（66%） | 通过（测量 + 正控 + 退化读法） | 单 dataset、两 ckpt（同 init+100 步）、mean-pool；"到恒等帧距离"只在跨半可复现时才可读；未扫更长训练/更大漂移 |
| 120 | 真实特征上的行级残差门控：整行换图可检出且掩后几乎回到 oracle；轻度内容故障**不可见**；阈值是**按任务标定**的量 | v120（p0h/c541 双 ckpt；fit 对半=拟合/标定；$s=1-\cos(Ax,y)$；$\alpha$=.05；20% 污染；gallery 用干净 $y$）：swap AUC **.88/.84**（student）、**.96/.96**（teacher），$\tau$ 处漏报 .53/.65 与 .20/.20、误掩 .042/.049，掩后 top1 .096/.080 vs oracle .105/.089（student）、.454/.452 vs .459/.455（teacher）；blend≤.2 与 noise≤.1 的 AUC **.50–.58**（不可见）；$\tau$=1.03/1.10（student）、.891/.891（teacher） | 通过（真实数据 + 双 ckpt + 两族故障） | 行级、线性读出、单 dataset、只测内容故障；$A$ 只用 2048 对（~80% 平台）；选择性偏差使"掩 vs 干净基线"不可比；阈值跨任务差 7% 只是两点 |

| 121 | 帧故障是另一类：内容-标定的行分数基本抓不住它（20% 行漏报 .82–.89），且分数**水平不能分诊**；可分诊的是**残差方向**（帧故障共线 align .78–.83 vs 内容 .09，全批 align 无标签可测）；掩行是错药，补救阶梯 掩行 < 重居中（36–45%）< 重认证（87–115%） | v121（同 v120 口径 + 两 ckpt 同图同序替换 query 侧 $x$）：20% 帧行 AUC **.837/.766**、漏报 **.815/.893**、flag .070/.061、top1 .0811/.0872/.1001 与 .0674/.0717/.0818；全局帧故障 top1 **.0049/.0078**（干净 .1055/.0918）而分数中位只 .658→.913；坏行 align 帧 .779–.834 vs swap .092–.095，全批 align .044→.086/.159/.391/.779（10/20/50/100%）；混合臂已 flag 坏行里帧 vs 内容分类 AUC .308/.167；陈旧读出 .0020/.0059、仅重居中 .0479/.0332、重认证 .0918/.1055；teacher 冻结塔（漂移 .66%）帧臂全空且零误报，swap 仍 .954；全量拟合与 v118 表对齐（.125/.113/.0029/.0752） | 通过（真实数据 + 双 ckpt + 负控） | 只 student tap 有漂移（teacher 仅负控）；单侧换帧=陈旧缓存场景；100 步、单 dataset、线性读出；align 只对均值主导的帧故障灵敏（重定心后 .05 漏），只报相对干净基线的倍数、无绝对阈值 |

| 122 | 帧故障的分诊升级为「**一个全局仿射校正能解释坏行多少**」：它不依赖均值失配，因而覆盖 v121 漏掉的纯旋转；可**无标签**执行（两步选最差 $k$ 行重拟合）；但残差下降不能当补救——估出的映射排序不恢复 | v122（同 v120/v121 口径 + 双向；坏行两折留出，带截距岭 + 内层选 $\lambda$）：student oracle red frame **.381/.386 与 .530/.537**（20%）、frame100 .404/.550、rot **.648/.666 与 .609/.634**、swap ≤**.11**、clean **−.004/−.010**；无标签两步回收 **83–98%**；teacher clean 零假设 **+.105**（同 tap 的 frame 臂同值）⇒ 阈值须按 tap 标定；真值校正 $C=QA$ 下 rot 坏行 top1 **.105–.132** 而估计映射只有 **.015–.037**（teacher .444 vs .281），两者残差下降只差 ≤3 点 ⇒ 残差不是排序代理（v68/v112），诊断≠补救 | 通过（真实数据 + 双向 + 真值参照 + 零假设）；**red 口径已被 v123 限定，无标签两步撤回** | 只 student 有真实漂移；`rot` 为合成故障；20% 时每折 ~100 行 $<d$=256，依赖岭/低秩先验；未扫 <20% 与并发故障 |

| 123 | 残差幅值类统计**不能**当帧故障分诊判据：`red` 被岭**收缩**（随机 10 行已复制真值校正的 95%）与**基线坏度**（未校正 $\rho_A$：rot 3.01 / frame 1.72 / swap 1.18）主导；无标签两步增益全为负；有标签配对增益只在 $f\ge20\%$ 存活 | v123（student，$n_{\rm batch}$=1024、$h$=512、60 draws、$r_{\rm ref}$=4.047）：真值校正 $\rho_{\rm true}$ **1.002–1.009**；oracle 增益 frame **+.12…+.28**、swap **≈0**（−.01…+.008）、rot <20% 为负、≥20% 仅 +.07；$g_{\rm unsup}$ 在所有 $f<100\%$ 为负（−.03…−.47）；干净零分布 $\rho$ 1.12–1.42、增益 95 分位 −.24…+.22；teacher（$r_{\rm ref}$ 11.7 ≈ $\lVert y\rVert$ 11.6）$g\approx0$（含旋转）⇒ 弱读出下统计退化；"回收 83–98%"撤回 | 通过（真实数据 + 双 tap + 真值标定 + 零分布） | 单 dataset、线性读出；`rot` 为合成；$h<d$ 进插值区；$\rho$ 分母须由标定批估；未接前向 |

| 124 | **有帧库**时帧故障可无标签定位：逐行判帧（同一 $x$ 在两套读出下的分数差）AUC **.94–.95**、5% 虚警下召回 **.63–.78**；**按行路由读出**把全局帧故障 top1 从 **.0186/.0166 补回 .1074/.0879**（干净 .0977/.0957）；帧差≈0 时识别退化为掷硬币但无害；内容故障会被部分误判（.28–.31 @5%），但路由不救内容、也不制造新错误 | v124（student 双向；$A_{\rm same}$=基线帧→基线文本、$A_{\rm cross}$=供体帧→基线文本，同一批 fit 行、带截距仿射；阈值=干净 margin 95 分位）：frame10/20/50/100% 召回 **.725/.746/.779/.780** 与 **.667/.683/.637/.630**，误判 .052–.061/.043–.051，top1 .0908→.0996、.0850→.1035、.0557→.1045、.0186→.1074（反方向 .0850→.0977、.0752→.0918、.0518→.0918、.0166→.0879）；swap20 AUC .749/.800、误判 .278/.307，但 bad-row top1 路由前后同为 .0049/.0098；teacher（`image_pool` 漂移 .66%）误判 .485/.516、AUC .49–.51、top1 三档 .453–.458 相同 | 通过（真实数据 + 双向 + 负控） | 只有 student 有帧差；覆盖"陈旧图像缓存"（$x$ 旧帧、$y$ 当前帧）；100 步/单 ckpt 对/线性读出；内容误判未做"路由后改善"二段验证；未接前向 |

| 125 | 帧识别的**二段验证**（路由后是否归位）几乎免费地压低内容误判：q95 下帧行通过 .987–1.00、top1 与一段相同，内容误判 **.210→.141 / .263→.234**；阈值移到 q90 再降到 **.078/.166**（帧召回只掉 1–2 pp，.678/.620）；排名改善量（rank-gain）作二段因重尾失败并撤回 | v125（student 双向；$\tau_{\rm cross}$=供体帧标定行在 $A_{\rm cross}$ 下分位，只用 fit 标定半）：frame20 一段 .693/.644 → 二段 q95 .688/.639、q90 .678/.620；swap20 .210/.263 → .141/.234 → .078/.166；干净误判 q90 .032/.026；q50–q99 扫描内容误判 .005→.210/.263、帧召回 .405–.693；混合臂一段 .716/.265 → 二段 .696/.176（c541 .627/.206→.618/.167）；一段已 flag 坏行上 $s_{\rm cross}$ 分类帧/内容 AUC **.930/.969**；rank-gain 干净 p95 **313/511** vs 帧 +160…+201 ⇒ bothb .049–.088、top1 .031–.093 | 通过（真实数据 + 双向 + 负控 + 阈值扫描） | 只有 student 有帧差；二段只有"供体干净"一个标定集；100 步/单 ckpt 对/单 dataset/线性读出；混合臂 AUC 仅 10%+10%；未接前向 |

| 126 | 二段阈值可**无标签自校准**：在一段已 flag 的行上做 GMM-2，混合批上几乎复现真值最优点（p0h .657/.049 vs 上界 .667/.049；c541 .471/.000 vs .559/.000），比固定 q90 的内容误判减半或清零；齐次批上会**少判**（纯帧 .43–.51）但方向安全；双峰系数与谷深都不能作信任门 | v126（student 双向；Otsu / GMM-2 / 供体分位 q90/q95 / 真值最优；混合 10%+10% + 齐次批）：frame20 GMM .488/.507（q90 .678/.620）、frame100 .430/.420（.718/.560）、swap20 .073/.078（.078/.166）、干净误判 .029/.012（q90 .030/.027）；混合批 GMM .657/.049 与 .471/.000、q90 .696/.108 与 .618/.127；BC .17–.20、谷深纯帧 .99–1.00 / 混合 .29–.50 / 干净 p0h .375 | 通过（真实数据 + 双向 + 真值上界 + 负控） | 只有 student 有帧差；混合比例固定 10%+10%；GMM-2 共享方差/分位数初始化未扫；未接前向 |

| 127 | 端到端**三档门控**：批级一段 flag 率 $f_1$ 判"是否全局帧故障"（$>$.5 跳过二段、保住召回），混合批才用 GMM-2 二段；全局内容批不被误判；全部无标签 | v127（student 双向；$\theta_{\rm high}$=.5、$\theta_{\rm low}$=.1）：frame100 $f_1$ **.738/.576** → global，top1 **.1074/.0879**（仅一段同值；GMM 只 .1064/.0879，路由比例 .43/.42→.74/.58）；swap100 $f_1$ **.250/.268** → mixed（非全局），内容行只被路由 .095/.126、top1 不变；frame10–50% 三档 top1 与仅一段相同；干净 $f_1$ .039/.040、误路由 .029/.012、top1 .0977→.0986；混合 10+10 路由 .657/.049 与 .461/.000、top1 .0723→.0840 / .0703→.0781；teacher 全 clean_like | 通过（真实数据 + 双向 + 负控） | 只有 student 有帧差；全局内容只测 100%；帧/内容各 50% 同批未测；$\theta_{\rm high}$ 只在两个漂移方向观测（余量 .238/.076）；未接前向 |

| 128 | $\theta_{\rm high}$ 的漂移标定：触发点在半程漂移（帧残差 ≈.244），且**盲区本身无害**（残差 ≤.05 时不检测只掉 3% top1）；混合档在残差 .116 处仍把 top1 拉回干净水平——阈值不敏感 | v128（student，p0h→c541 特征插值轴 $x(\alpha)$，$\alpha$=0 干净、1=真实 100 步；`estimate_relative_frame` 残差作横轴）：α=.10 残差 .045、$f_1$ .002、top1 .0947（干净 .0977）；α=.25 残差 .116、$f_1$ .196 → mixed、三档路由 .130、top1 .0811→.0977；α=.50 残差 .244、$f_1$ **.546** → global、路由 .546、top1 .0518→.1152；α=1 残差 .497、$f_1$ .738、top1 .0186→.1074；teacher 全程 $f_1\le$.05 不触发；中间 α 的 top1 偏乐观（插值拉向均值），只 $f_1(\alpha)$ 可作标定 | 通过（真实数据 + 合成轴 + 负控） | **合成漂移轴**非真实训练轨迹；只有 student 有帧差；20% 批只测 p0h 方向；真实小漂移（残差 .05–.24）仍需带 fit、同 `text_protocol` 的 ckpt 对；未接前向 |

| 129 | 双侧漂移可判"哪一侧陈旧"：四读出 argmin 在 student 上判对率 x-only **.829**、both **.997**、y-only **.992**；**判对后路由只对 x 侧有效**（x-only top1 .0186→.1055；y-only 用"正确" $A_{bd}$ 反而 .0420 < $A_{bb}$ 的 .0742 ⇒ 应刷新 $y$，不是换读出） | v129（student，四读出 $A_{bb}/A_{xb}/A_{dd}/A_{bd}$，fit 半、去共模、带截距）：clean 四路判对 .805、argmin top1 .1006（基线 .0977）；x_only .829（直方 .07/.83/.05/.05）、top1 .0186→.0957→**.1055**；both .997、.0068→.0391；y_only .992、.0742→**.0420**；x_only20 坏行判对 .815、bad top1 .0927→**.1171**；both20 .995、bad top1 .0829；teacher `text_pool` 逐位相同 ⇒ dd/bd 退化、判对率 .484/.000、二路掷硬币 | 通过（真实数据 + 负控 + 双向状态） | 只有 student 的 $y$ 侧移动；单 ckpt 对/单 dataset/线性读出；四路无拒识阈值；未测两侧漂移幅度不同；未接前向 |

| 130 | 真实小漂移对（c541 A/B 两臂，相对差 .040）上：门控**不误触发**（$f_1$ .127/.069 → mixed/clean_like）、代价有限（A→B 整批 top1 −15%、路由补回 47%；B→A 本来就没受影响），但 **$f_1$ 不只由残差决定**——同残差 .0292 下 A→B .127 vs B→A .069（1.8×），合成轴只给 .002 ⇒ 阈值必须按 tap+方向用配对探针实测；四读出在这么小的漂移上失效（判对 .56/.44，干净行 .19/.23） | v130（base=A/donor=B 与反方向，同 init/同步数/同图/同协议 `auto`；阈值只取各自基地标定半）：帧残差两向均 **.0292**、$\tau_m$ .061/.067；clean $f_1$ .059/.052、top1 .0957/.0938 不变；all_donor .127/.069、top1 .0811→.0879 与 .0947→.0957；donor20 .077/.053、.0908→.0947 与 .0938→.0967；四读出判对 all_donor .562/.438、all_dd .276/.263、clean .194/.228（chance .25）；teacher tap 两臂共用教师 ⇒ 残差 0、无信号 | 通过（真实小漂移对 + 双向 + 对照） | 只有 student 漂移非零；A/B 协议为 `auto`、绝对 top1 不可跨轮比较；单 dataset、线性读出；四读出无拒识；未接前向 |

| 131 | 路由收益**方向对称**：i2t 与 t2i 都被修回干净水平；且帧错位在 **t2i 上更致命**（20% 坏行 t2i 基线 **.0000** vs i2t .0341，路由后 .0976）⇒ 只报 i2t 会低估代价；内容故障两方向都不受益 | v131（student，同一对 p0h/c541、同一 $\tau_m$）：clean i2t .0977→.0986、t2i .1045→.1045；x100 i2t **.0186→.1074**、t2i **.0420→.1113**；x20 i2t .0850→.1035、t2i .0967→.1074，坏行 i2t .0341→.1220、t2i **.0000→.0976**；swap20 两方向 .0049→.0049；teacher 两方向 .43–.45 不变 | 通过（真实数据 + 双口径 + 负控） | 单 ckpt 对/单 dataset/线性读出；只测 top1 未测 MRR/CSLS；20% 臂 t2i 基线 0 是真实观测；未接前向 |

| 132 | 帧库外的帧**不能靠 argmin**：student 上 44.8% 的未知帧行被静默判成最近已知帧；$s_{\min}$ 阈值在 5% 误拒预算下只拒识 **.473**（teacher .842 只因其已知帧判帧本就 50%）⇒ 帧身份必须**声明**、帧库只做闭集验证，缺帧 fail-closed，禁止开放集推断 | v132（student/teacher；未知帧=base 特征右乘随机正交阵，$\tau_{\rm rej}$=已知帧标定行 $s_{\min}$ 的 95 分位）：student 未知帧拒识 .473、静默判 xb .448、clean 误拒 .047；teacher 拒识 .842 但已知帧判帧仅 .484/.504；20% 未知混入拒识 .468、clean 误拒 .051（donor 上下文 .537） | 通过（真实数据 + 合成未知帧 + 负控） | **未知帧为合成**、非真实新 ckpt；单 ckpt 对/单 dataset/线性读出；四读出下拒识未测；未接前向 |

| 133 | **声明帧正确但预处理协议不同**（masked vs nomask 文本）：代价与全局帧故障同级（top1 .0977→**.0049**），但闭集拒识只识破 **.494**——分数**饱和**（相对差 .72 只把 $s_{bb}$ 从 .652 抬到 .966，阈值 .965 正落在中位数）；teacher tap 因 `text_pool` 逐位相同而完全无感 ⇒ 声明必须扩到 **"帧 + 预处理协议 + tap"**，三者缺一 fail-closed | v133（p0h；图像特征两协议逐位相同、`text_final_mean` 相差 .72；$\tau_{\rm rej}$=.965）：student masked 全批 $s_{bb}$ .966、拒识 .494、top1 .0049；masked 20% 拒识 .468、干净误拒 .051、top1 .0840；clean $s_{bb}$ .652、拒识 .047、top1 .0977；teacher masked 全批 $s_{bb}$ .591、拒识 .043、top1 .4531（`text_pool` 逐位相同） | 通过（真实数据 + 同 ckpt 协议对照 + tap 对照） | 单 ckpt/单 dataset；masked 只影响学生文本；只有 eval 有 masked 导出、未测补救；未接前向 |

| 134 | 协议落地为可执行契约：`route_with_claim` 要求每行声明 **帧 + 预处理协议 + tap**，缺项/不符/未验证一律 fail-closed；只比较字符串、无前向开销 | v134（`model/readout_routing.py`：`ReadoutBinding.preprocessing/tap`、`FrameClaim`、`route_with_claim`，reason 覆盖 `frame_claim_incomplete`/`binding_undeclared`/`frame_claim_unverified`/`frame_claim_mismatch`/`preprocessing_claim_mismatch`/`tap_claim_mismatch`；`tests/test_readout_routing.py` **16/16**，新增 11 例：齐备放行、三字段缺失、三字段不符、绑定未声明、推断来源须验证、作用域优先） | 通过（实现 + 单测；访问控制层，不改前向） | 不验证声明真伪（由数据管线/帧库保证）；`preprocessing`/`tap` 取值域未定义；未接前向 |

| 135 | 生产侧声明闭环：导出 meta 写 `frame_id`(=ckpt 内容哈希)/`preprocessing_id`(规范化字符串)/`taps`；加载器 `claim_from_meta` 优先用规范字段、**旧导出按同一公式派生**（缺字段才拒绝）；协议不同 → `preprocessing_claim_mismatch`，tap 不在导出 → 报错 | v135（`dev/export_eval_pooled_features.py` meta 三项 + `dev/common/ckpt.py::claim_from_meta`；就地验证：旧 p0h nomask 派生 `text=nomask;eff=True;img=256;len=64;aug=0;tok=SigLIPTokenizer` 并放行；masked 派生 `text=masked;eff=False;...` → `preprocessing_claim_mismatch`；缺 `ckpt_sha256` 被拒；新形状含 `taps` → tap 成员检查） | 通过（实现 + 就地验证；未改导出数值/前向） | 派生依赖旧 meta 字段真实（`auto` 导出在 v136 前为 `eff=None`、之后为实际值或 `unrecorded`）；旧导出无 `taps`；未接前向 |

| 136 | `auto` 协议不再留空：导出解析**实际生效**的文本协议（`True/False`）；前端不可读时写 `eff=unrecorded` 且 `declared=False`；派生同构 ⇒ 未记录的导出对已声明绑定必然 mismatch（fail-closed） | v136（`dev/export_eval_pooled_features.py` 解析 `native_no_mask` + `dev/common/ckpt.py` 派生 `unrecorded`；就地验证：nomask→`eff=True`、masked→`eff=False`（同 frame_id、仅协议不同 → `preprocessing_claim_mismatch`）、c541 `auto`→`eff=unrecorded` 对 nomask 绑定 mismatch） | 通过（实现 + 就地验证；未改导出数值/前向） | `unrecorded` 导出不能过声明式读取（有意）；显式协议仍需前端支持 `native_no_mask` |
**真值配对下仍无实例对应（v100，2026-12-16，真实特征、只读）。** v99 留下的两条边界（配对是余弦自选、没有 region–phrase 真值对应）由本臂一起补上：用 Flickr30k Entities 的 GT chain 配对（同 chain 的 box 区域特征 ↔ 该 chain 的短语特征，`region_c49_features.pt` train 64 图/294 对、eval 32 图/113 对；`region_c60_skip32_features.pt` 为复现 ckpt、eval 137 对），三种配对共享同一批边缘分布、只换对应关系（`gt` / 同图错位 / 跨图）。结果：(i) 同图判别（短语配到同图 region，chance=1/K）student 为 **.218/.242（train）、.286/.301（eval）**、c60 .243/.259 ⇒ **低于 chance**；native（冻结塔 `last_hidden_state` 同位置均值）为 .235/.242、.366/.301。(ii) 全局检索 GT top1 **.0034=chance**、MRR 与同图错位/跨图同值（GT−错位 MRR 的 95% CI 在四个 block 全部跨 0）。(iii) 帧残差 GT/错位/跨图 = **.342/.340/.343**（train），岭桥（train 拟合、eval 留出）**.308/.309/.309**；按图像对半各估一帧的**跨半帧差 = 1.408–1.411 ≈ √2**（自读 .31、互读 .44）⇒ 两半的 $\hat R$ 互相正交，是"没有帧"而不是"帧不准"。(iv) 只用 train 边缘均值去均值后（无配对信息），同图 top1 仍 ≤chance、GT−错位 CI 仍跨 0、岭桥掉到 **1.007** ⇒ 未去均值时那点 .31 来自两侧**共模**（样本无关分量），与 v99 第 2 条同源。(v) 正对照：在真实区域特征上注入 $y=x+\epsilon$，检索 top1 **1.000**；注入 $y=xQ+\epsilon$ 并在满秩子空间（k=128）估计，恢复误差 **.044**、`ok=True`（学生侧因投影后仍病态而 `ok=False`，即 v70 的 fail-closed，不是漏检）。**判读**：真值配对同样没有实例级信号，且**冻结塔的 mean-pool 也一样** ⇒ 不是"head+core 把内容弄丢"独有的现象，而是 mean-pool 的区域/短语表示本身不带对应；因此 G2 帧门在 pooled Z 上的拒绝（v90–v100）是**正确行为**，不要去放宽 `residual_tol`/`require_full_rank`，要换的是**读出位置**（塔的 attention-pool/MAP 头或前端 tap）；v101 进一步表明换读出能救回**对应**、救不回**帧**，故 region–phrase 路线的前置门应是"跨半帧差 ≤.2"（本臂给出其零分布 1.40–1.41）。**边界**：只覆盖 mean-pool 口径（塔自身对比学习读出未测）、64+32 图、train 秩 234/256（`ok` 本就不可能通过）、每图 1 条 caption。证据：[报告](../experiments/2026-12-16_g2-region-phrase-pair-v100/README.md)、`raw/probe_v100{,_centered}.json`、`raw/selftest_{student,native}.json`。

**有对应、没有帧（v101，2026-12-16，真实特征、只读）。** v100 留下的混淆是"帧门全拒"既可读成"没有对应"、也可读成"模型类不对"。同一批真实 eval1024 行、同一个估计器，只换读出位置：`final`（256，学生 Z）残差 **.242–.381**、`precore` **.449–.797**、`frontend`（1024，head 输入）**.408–.489**、**teacher pool（768，冻结塔自己的 attention-pool 读出）.608**；四个 tap 的跨半帧差全部 **1.328–1.407 ≈ √2**（两半的 $\hat R$ 互相正交）。同时配对检索（cosine top1）只在 teacher pool 上有信号：**i2t .837–.839 / t2i .833**，学生侧四个 tap 全部 **.000–.002**（≈机会 .001）。给正交解乘最优正标量（相似变换）几乎不改残差（teacher .604、final .339）；去均值后残差 .79–1.25、文本侧去长度后 **.98–3.45**，仍无帧。⇒ 对应与帧**解耦**：v90–v100 的拒绝既不能读成"没有跨模态对应"（teacher pool .84），也不能读成"估计器坏了"（跨半 √2 在两个完全不同的读出位置上同形），唯一自洽的解释是**模型类不对**——真实跨模态关系不是刚性正交帧，而是度量/近似线性对齐（SigLIP 只约束 cosine，不约束旋转）。**生产含义**：G2 帧认证（v65–v71）的适用域收窄到"本来同帧、只差一次重参数化"的配对（gauge/重定帧、v81、v55 的岭帧修复）；语义新模态的接入证据必须换成**对应型**（配对检索提升 / 任务收益 / v100 的真值协议），不能指望 `FrameEstimate.ok`；也不要为过门放宽 `residual_tol`（真实残差 .24–.61 与 v53/v54 的错配残差 .165–.607 重叠）。**边界**：单 ckpt 族（p0h init / A_img s100 / rand0）、Flickr30k eval1024、每图 1 caption；只覆盖 mean-pool 与塔池化头，不含 region crop / decoder 侧；1024 维岭桥受 $n$=1024 限制，只能当上界。证据：[报告](../experiments/2026-12-16_g2-tap-frame-v101/README.md)、`raw/probe_v101{,_centered,_delength}.json`。

**认证门控保护流式帧估计（v52，2026-12-16，生产模块 toy）。** §2.2.155 的 `StreamingPooledFrame` 只在"配对样本同帧"时无偏：干净帧 $x=y=z$、错帧 $y=Rz$（固定正交）时 $\Sigma_{yy}=nI$、$\Sigma_{xy}=n[(1-p)I+pR^\top]$，故 $W=(1-p)I+pR^\top$、留出残差 $p^2(2\sin(\theta/2))^2$。v52（$d$=32、4000 帧、$B$=1、$\theta$=20°、漂移长 50、无噪声）：无门控残差 .00167/.00644（占比 .113/.225，解析 .0015/.0061）；按帧认证停喂后，延迟 1 帧降到 $2\times10^{-5}$ 以下、延迟 7 帧 $.00005/.00024$、延迟 25 帧 $.00051/.00216$（≈半个漂移期的泄漏）；代价是 11–22% 的行数；各臂 top-1 均 .998–1.000（检索饱和，不能当判据）（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v52/README.md)）。**接线要求**：`StreamingPooledFrame.observe` 只应在证书 `accepted` 时调用，判据用残差/$\lVert W-I\rVert$，不用 top-1。**v53（2026-12-16）再进一步**：错帧期的配对可以**修**而不必丢——帧错位是正交变换时，用正交 Procrustes $\hat R=UV^\top$（$Y^\top X=USV^\top$）在窗口内纠正后累加，残差与停喂同量级（$\sigma$=0 均 $10^{-6}$；$\sigma$=.1 为 .00020–.00025 vs .00028–.00032）并多保住 11–22% 行；但**内容错配**（配对错位）时同一操作会把错配洗成一致，差 20–100 倍（.0068–.048 vs .00028–.00032）。判别器是 Procrustes 相对残差：帧错位 .05–.12、内容错配 1.05–1.27，取 0.3–0.5 即可分开 ⇒ 动作规则是"算 ProcResid，小则修、大则丢"，$\hat R$ 只在窗口内用、不外推（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v53/README.md)）。**v54（2026-12-16）收紧该规则**：窗口内两类故障混合时判别器有盲区——错配占比 $q$=.05/.1 的 ProcResid 只有 .165/.271（落在"帧错位"区间），规则会误判为修，残差升到 .00118/.00356；截尾 Procrustes 与 IRLS-Huber 在**每个** $q$ 上都比普通 Procrustes 差（$q$=0 时 trim 也差 250 倍）⇒ 内容错配在旋转估计里是零均值噪声，降权/剔行只放大方差。于是阈值收紧到 **ProcResid $\le$.05** 才修，`.05–.3` 与 $\ge$.3 都停喂（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v54/README.md)）。**v55（2026-12-16）给出适用域**：残差对正交换帧**恒不变**（$\min_\Omega\lVert YR\Omega-X\rVert=\min_{\Omega'}\lVert Y\Omega'-X\rVert$；toy 两侧都停在 $10^{-15}$（数值零）、真实特征 **1.000**），所以 v53/v54 的残差阈值只能用来查内容错配、查不出漂移；漂移信号是帧距离 $\lVert\hat\Omega-\hat\Omega_{\rm ref}\rVert/\sqrt d$（精确等于 $2\sin(\theta/2)=.3473$）。但真实 `feats_bank`（$4096\times256$）上干净窗口之间的 $\hat\Omega$ 距离是 **1.38–1.41**，约为 20° 信号的 4 倍（真实跨模态关系非正交，正交 Procrustes 由各向异性主导）⇒ **原始 pooled 特征上不能用 Procrustes 修帧**，只做 v52 的停喂；要修帧必须先由岭帧/白化把关系变成近似等距，并用多窗平均（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v55/README.md)）。**v56（2026-12-16）**：换成"岭帧 + 功能距离"自监控后，干净窗噪声 .52/.33/.22（$n$=256/512/1024），20° 漂移 1.7–2.2×、45° 3.7–5.8× 可分，但 **10° 在 $n\le512$ 落在噪声内**（.563 vs 上界 .567），内容错配反而让距离变小（.21/.12/.08）⇒ 估计器自监控只能做 ≥20° 的兜底告警，小漂移必须依赖参考投票证书（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v56/README.md)）。**v57（2026-12-16）给出检出下限**：真实 `CertificateMonitor`（$m$=64）对 $L$=8/16/32 的漂移检出率只有 **.15/.45/.95**（$L\ge64$ 才 1.00），漏检期的配对照样进 $\Sigma_{xy}$；门控只有在 $m\lesssim L/4$ 时才赢（$L$=64、$m$=16 把残差 .0125→.0060，$m$=64 反而升到 .0193），$L$=8/16 因跳过大量干净帧净亏（.00025/.0014 vs .00024/.00083）⇒ 窗口按 $m\approx L_{\min}/4$ 选、失效后必须快速重校准（v36），$L<m/2$ 只能靠 v56 或内容路径（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v57/README.md)）。

**生命周期期望误差（v58，2026-12-16，合成表）。** 把 v50 的 $p_{\rm dead}$ 与 v51 的误差地板乘起来：
$E[{\rm err}]=E_{\rm good}+p_{\rm dead}(E_{\rm drift}-E_{\rm good})$（$E_{\rm good}$=.086，$E_{\rm drift}$=.361/.772 对应 20°/45°），
于是每 1% $p_{\rm dead}$ 加 **.0028**（20°）或 **.0069**（45°）。用 v50 的 64 个 cell 算出的关键读数：
重校准 1.0、$n$=2、$S$=20 时 absorb .0924 vs split .0866 vs lifetime .0865（预算只值 7%）；
重校准 .95 时 $p_{\rm dead}$ 跳到 .417，三种预算策略都落在 .18–.19（差别被淹没），而加第三个节点把它压回 .093（.1120，零额外信息量）；
备用池 30% 耦合时 $n$=2 的任何策略都 ≥.164，$n$=3 为 .116。⇒ 顺序是"重校准 > 节点冗余 > 预算拆分"，
单备用系统要把目标定为 $p_{\rm dead}\le1\%$（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v58/README.md)）。**v59（2026-12-16）量出重校准的代价**：生产 `recertify_from_fresh` 在 $N$=3200 全部重开失败， $R$=9/15 需 $N^*$=6400、$R$=5 需 12800（$p_1$=2× 时 25600），$\delta$ 放到 .05–.1 可降到 3200；与监控一致的 $\alpha$=.05、$\delta$=.1 最便宜（**1600**，$\alpha_{\rm cal}>\alpha_{\rm mon}$ 会自触发监控）； 由于 $N^*\gg gS$（$g$=190、$S$=20 ⇒ 生命周期 3800 帧），被退役/重校准的节点**整个生命周期都回不来**， 时间线给出 $p_{\rm dead}$=.95（$n$=2）/.90（$n$=3）、$E_{20}$=.347/.334、$E_{45}$=.738/.703 ⇒  先放宽 $\delta$、退役按容量记账，$S\ge10$ 时 $n\ge4$（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v59/README.md)）。**v60（2026-12-16）给出第四条恢复通道**：把"过期证书"当"不可用"是**策略选择**而非资源下界——v51 闭环地板对 $\varphi$ 单调（.0865→1.4180，$90^\circ$ 与 $2\sin45^\circ$ 一致），故"降级接管 vs 空转"的盈亏平衡就是 $\varphi^\star=\theta$，与证书有效期无关；Rayleigh 后验下 $\tau^\star=\theta^2/(2\sigma_d^2\ln(1/\alpha_{\rm risk}))$，$\sigma_d$=.1、20° 时 6676 帧、$\sigma_d$=.2 时 1669 帧，覆盖 3800 帧生命周期需 $\sigma_d\le$.133（20°、$\alpha$=.05）；池耗尽后 $\sigma_d$=.05 的三条降级策略都落到 .1020（空转 .197/.361/.772），$\sigma_d$=.2、20° 时 bayes-mean .2129 vs 空转 .3612，$\sigma_d$=.5 时 always .4679 反而比空转差（有害率 .586）而 risk-bounded .3522（有害率 .020）⇒ 恢复通道的成本从"$N^*$=1600–12800 个新鲜票"变成"**一次漂移率标定 + 尾部风险预算**"，且 $\sigma_d$ 低估 2× 会把 5% 风险放大到 .473（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v60/README.md)；已实现 `plan_degraded_switch` + Lean `DegradedTakeover`，`test_modality_access` 34/34，未接训练入口）。**v61（2026-12-16）量出标定本身的代价**：漂移率用 $K$ 次稀疏探针估计，$\hat\sigma^2=\sum\hat\varphi^2/(2\sum\tau)$ 无偏，但 naive $\nu=2K$ 在递增年龄网格上覆盖只有 .917–.943（**不是上界**），Satterthwaite $\nu_{\rm eff}=2(\sum\tau)^2/\sum\tau^2$ 修正后回到 .940–.978、$k_{\rm med}$=1.24（$K$=20）；$\tau^\star$ 按 $1/k^2$ 收缩（$\sigma_d$=.1、20°：6676→**4142**，覆盖整个 3800 帧生命周期），寿命误差 .1476 vs 空转 .3612；$K$=20 只要 **640 个成对帧**，是 $N^*$=1600 的 1/2.5 ⇒ 恢复通道的两笔成本必须分开记（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v61/README.md)）。**v62（2026-12-16）把决策链接成生产策略**：`model/reference_lifecycle.plan_recovery` 按「有效证书 → 探针不足 → 风险预算内降级 → 超预算 fail-closed（标 `needs_recalibration`）」的固定优先级出决策；用它在 v61 的轨迹上配对重放（$S$=20、300 lifetimes、$\theta$=20°）得到**启动代价 $\Delta\approx(m-1)/S\cdot(E_{\rm none}-E_{\rm ideal})$**：$\sigma_d$=.1 时 $m$=3/5/10 的 planner 为 .1870/.2113/.2660（空转 .3612、ideal .1746），$\Delta$=+.0123/+.0366/+.0914 与解析 +.0187/+.0373/+.0840 一致到 .008 ⇒ **标定预算 $K$ 与启动门 $m$ 是两个独立旋钮**，生产取 $m$=3–5（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v62/README.md)）。**v63（2026-12-16）给多备用选择补上多重比较修正**：可交换候选上挑最小的 $\hat\sigma$ 是赢家诅咒——裸 $\delta$ 的覆盖率随 $n$ 从 .952 掉到 **.812**，Šidák $\delta/n$ 回到 .950–.983；被选中者 $\bar\sigma/\sigma$ 中位从 1.25 降到 1.10（修正后 1.21）；寿命误差 $\sigma_d$=.1、$K$=20 时 $n$=1 .1491 → $n$=4 裸 .1377 / 修正 **.1402** ⇒ **均值改善大半是偏差**，$K$ 10→20（−13%）比 $n$ 1→4（−6%）值钱；Lean `SelectionRisk.selection_risk_le`（有限并集界）已过，`select_candidate`/`plan_multi_recovery` 已实现（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v63/README.md)）。**v64（2026-12-16）把“判几次”也纳入预算**：`plan_multi_recovery` 每个 episode 都会重看一次，接管时刻是随机停时——按 look 发放预算会把 $\sigma_d$=.2 的接管率从 .589 压到 **.024–.139**（误差 .343–.359，几乎等于空转 .3612），不发放则 $\sigma_d$=.2 的条件覆盖只有 **.930**；一次判定（`single`、$m$=3）在两端最优（.163/.316）但条件覆盖 .870，要回到 .95 需 $\delta\approx.02$（接管率 .366→.139）⇒ **生产上只判一次**，$\delta$ 按目标条件覆盖标定（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v64/README.md)）。**v65（2026-12-16）把「定帧」做成生产估计器并量出验证陷阱**：`estimate_relative_frame` （Procrustes + 数值秩）在 $r=d$ 时精确恢复，但在 $r<d$ 时残差与满秩同量级（$\sigma$=0 恰为 0）、补集误差饱和在 $\sqrt{2(d-r)}$ 量级（$d$=8、$r$=2 为 3.560），**残差-only 验证 100% 误放**；Lean `FrameNonIdentifiability.coset_solution`/`unique_of_orthonormal_rows` 给出"行空间恒等 ⇒ 另一个精确解"与"满秩 ⇒ 唯一" ⇒ 生产判据必须是 `rank == d ∧ residual ≤ tol`（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v65/README.md)）。**v66（2026-12-16）把定帧故障做成可定位的环一致性检查**：`frame_consistency.localize` 取坏环边集的交集——树（$m$=0）检出 **0.000**（任何故障都被整体重定帧吸收）、单环检出 1.000 但定位 **0.000**（歧义 1.000）、$m\ge2$ 且故障边被覆盖时定位 1.000（噪声 0）/.870（0.5°）/.210（1°+2° 故障）；$m$=3 不优于 $m$=2（第三个环不含故障边）⇒ **冗余要覆盖而非堆数量**；Lean `GaugeCycle.cycle_shift` 给出"单边故障把环积精确抬成 $C$"（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v66/README.md)）。**v67（2026-12-16）给多故障补上命中集解码**：交集法在 $K_5$ 上双故障 **100% 歧义**，`min_hitting_sets` 把双故障解到 **.999**（0.5° 噪声 .970）；星形图（覆盖不均）单故障只有 **.286**（=2/7）、双故障 .475 别名/.525 歧义 ⇒ **定位能力由环族的边分离度决定，换算法救不回来**（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v67/README.md)）。**v68（2026-12-16）量出帧估计的误差标度**：对 $n$ 的指数 −0.45…−0.52、对 $d$ 的指数 **+1.14…+1.41**，即 $\lVert\hat R-R\rVert_F\approx0.64\,\sigma d/\sqrt n$（**不是** $\sigma\sqrt{d/n}$：后者的常数从 .357 漂到 2.943）；残差 $\approx\sigma$ 且与 $d,n$ 无关 ⇒ **残差不能当误差代理**；给定 $\varepsilon$ 需 $n\ge(0.64\sigma d/\varepsilon)^2$（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v68/README.md)）。**v69（2026-12-16）量出各向异性的影响**：几何谱下 $\kappa$ 指数 **+0.576…+0.605**，$c_\kappa$ 从 .677 降到 .093–.108 ⇒ 误差 $\propto\kappa^{0.59}$，**线性 $\kappa$ 界在 $\kappa$=100 时高估约 6.6×**；精度预算 $n\gtrsim(c_\kappa\kappa^{0.59}\sigma d/\varepsilon)^2$（$\kappa$=100、$\varepsilon$=1e-3 需 1.4e4，线性估计要 9e5）（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v69/README.md)）。**v70（2026-12-16）把 $\kappa$ 指数归到"病态方向数"**：单方向谱指数 **+0.023/+0.020/+0.009**（$\kappa$=100 误差 .00540 vs $\kappa$=1 的 .00466），双方向与几何谱 **+0.53…+0.61** ⇒ **正交约束只能补齐一个方向**；线性 $\kappa$ 界在单方向病态下高估约 $\kappa$ 倍、在多方向病态下仍高估 6.6×（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v70/README.md)）。**v71（2026-12-16）把 v70 的判据装进生产门**：`estimate_relative_frame` 现在返回 `bad_dirs`（奇异值 $\le$ `energy_rtol`·$s_{\max}$ 的方向数，默认 1e-2），`ok` 额外要求 `bad_dirs <= max_bad_dirs`（默认 1）——单方向病态可由正交约束补齐（v70 指数 +0.02）而 $\ge2$ 个会按 $\kappa^{0.58}$ 放大；新测试覆盖单/双方向谱 → ok True/False（[估计器](../../model/frame_estimator.py)，`test_frame_estimator` 5/5）。**v72（2026-12-16）把证据门接进证书**：`certify_frame(..., evidence=est)` 在 `est.ok=False` 时强制 `accepted=False` 并追加 `frame_evidence_rejected`（不传 `evidence` 时行为不变）——**票数只证明参考相互一致，不证明帧可辨识**；新测试覆盖好估计/双方向病态/不传证据三态（`test_modality_registry` 16/16）。**v73（2026-12-16）把环结论也并进证书**：`certify_frame(..., consistency=loc)` 在环**检出但歧义**时记 `frame_consistency_ambiguous`、唯一嫌疑落在证书锚内时记 `frame_inconsistent`，并把 `accepted` 收紧为"`reasons` 为空"（fail-closed）；未检出不干预。新测试覆盖歧义/锚外/锚内/未检出四态（`test_modality_registry` 17/17）。**v74（2026-12-16）给出谱陡峭度的标度**：幂律谱 $\lambda_i=i^{-s}$ 的 $\kappa$ 指数为 **+0.762/+0.768/+0.725**（$s$=0.5/1/2，$\kappa$=2.8/8/64），$c_\kappa$ .470→.188 ⇒ 指数随陡峭度从 0.02（单方向）升到 0.75（幂律），工程默认线性 fail-closed（[报告](../experiments/2026-12-16_dynamics-gauge-toy-v74/README.md)）。**v75（2026-12-16）锁定组合契约**：估计 → 环一致性 → 证书三门 → 恢复规划的端到端测试通过（`test_reference_lifecycle` 14/14）：证据门失败会一路传到 `fail_closed`，降级路径也被帧身份/预算挡住。**v76（2026-12-16）把这条链收成单入口**：`certify_and_plan` 先出证书（三门），被拒即 `fail_closed / certificate_rejected:<理由>` 并标 `needs_recalibration`，不再进入规划（`test_reference_lifecycle` 15/15）。**v77–v79（2026-12-16）把证据门接进多入口与单入口**：`FrameCertificate.has_evidence` 记录证书是否由 `FrameEstimate` 出具，`select_candidate`/`plan_multi_recovery` 支持 `require_evidence`，单入口 `certify_and_plan` 默认开启、缺证据即 `certificate_rejected:no_evidence`。**v89（2026-12-16）把默认全面收紧**：`select_candidate` 与 `plan_multi_recovery` 的 `require_evidence` 默认改为 `True` ⇒ 裸票证书不再被选中、多备用入口直接 `fail_closed / no_candidate`；旧证书要么按 v71 重签（带 `FrameEstimate`），要么显式传 `require_evidence=False`（有意兼容后门，必须在审计里标注）并在重签后移除。`test_reference_lifecycle` 18/18（新增默认拒绝、保留显式豁免两态）。

**尚未测试（不得据 toy 外推）。** (i) 3 模态树的生产模块、per-edge 权重、非线性 $F$（v19/v20 只测线性 toy）；(ii) token 路由、attention 残差隔离在真实主干与训练栈上的效果（v26/v42 只测合成），以及内容故障与种子相关性的叠加；(iii) 真实动作数据、生产模块、GPU/0.3B；(iv) 动力学定帧的语义正确性、token 对应或 decoder 收益；(v) 闭环只在 2D 线性/等距帧误差下测过（v27），非线性 decoder、时变帧、随机偏置与真实闭环未测；(vi) 参考故障只测过可交换 β-混合（v32/v33）；精确可交换尾界（3 点极值 LP）、时变 $\rho$/漂移下的分位重校准未做；$\rho$ 的数据置信上界已证在实际区间不可行（v33）；渐进漂移、滑窗与检出后的重校准未做（v34 只测突变）；(vii) v100 只覆盖 mean-pool 口径，塔自身 attention-pool / MAP 读出与 region crop 编码未测（这是"对应是否存在"的最后一条未测路径）。

**实现门禁（按顺序，不跳步）。**
- **G1**：`ActionConditionedTransition` 生产模块（默认关闭、tiny CPU、B=1/g=4、保存恢复）通过冒烟；**生产模块 + 配置 + 默认关闭 + 11/11 接线冒烟已过（[报告](../experiments/2026-12-15_dynamics-gauge-module/model_integration_smoke.py)）**；**一致性损失 §2.2.123.1 已实现并 11/11 冒烟（[报告](../experiments/2026-12-15_dynamics-gauge-module/loss_smoke.py)）**；训练入口与动作数据未接。
- **G2**：3 模态 partial overlap + 树/森林，旧模态逐位不变、私有方向自由、断开分量标 `uncalibrated`。**toy 通过（v19/v20：树/深度/噪声）**；生产、per-edge 权重、非线性未做。
- **G3**：attention 路由隔离接真实残差分数，按代价校准阈值并报 held-out；假阴/假阳与 B 误差同时报。**端到端 toy（v21–v26）**：180° 门控 1.45→0.55；10° no_gate 0.022 最优；impact-aware κ=1 平均 0.183 最优；**v25：2 层时只挡最后一层≈不挡、只挡第一层仍漏 0.656，必须每层挡；fd4 可替代 exact，Hutchinson-1 在 180° 漏挡最坏行（0.5513）；无单一规则全胜**；**v26：只掩部分 head 留 87%/37% 无门控伤害，全 head 掩码在 2/3 层都回到 prior**；>2 head/GQA-MQA（v37：掩码粒度=kv 组，MHA 单 head 只消除 .111、GQA 整组 .485、MQA 必须全 head；**v42：多层下必须「整组 × 每层」——每层全掩 $L=1/2/3$ 残余全 0，只掩最后一层 $L=3$ 仍留 .65/.61/.65、只掩第一层 .67/.67/.69，单 head 仍只消除 .11–.15、GQA 整组 .48–.52 且不随深度变；**v43 成本侧：部分掩码被端点支配，阈值 $\delta^*$=0.6/0.8/1.0 对应 $\kappa$=1/1.5/3 且与 $L$、$G$ 无关，$\kappa=1+(1-\pi)p_{\rm fp}/(\pi(1-p_{\rm fn}))$；v44 路由下该支配只是对称特例——逐组 leak/cost 比值分开 10–30 倍，逐组 κ 规则 64/64 与实测最优一致（最大后悔 0.07%）；v45 多故障下逐对 κ 与模态求和 12/12 一致、后悔 ≤1.6%，但 κ=20 时后悔 1.1–5.7×（求和 8.9×），κ 标定比粒度更重要**）、内容故障、生产未做。
- **G4**：参考注册表/版本化 + 参考相关性监控；二对二/三对三/共模必须 fail-closed，不得靠投票硬判。**计数规则 Lean `ReferenceMajority` 已过（新增 `wrong_not_majority_of_fmax`/`bad_fraction_transfer`）；`model/modality_registry.py` 纯 bookkeeping 已实现并 15/15 冒烟（组件/帧秩/退役/`dynamics` 边版本/三条 fail-closed/序列化）**；**校准已实现（`model/reference_calibration.py`，19/19 单测）：`iid` 模式要求 ρ=0，`cantelli` 给相关下的原始计数上界（$\rho_{\rm crit}$ 与 R 无关），`quantile` 用 DKW 分位绕过 ρ**；v32 证明 `R_eff` 守卫不是计数上界并撤回该判据；**v33：分位口径在 R=50/ρ=.1 给 $f$=19、覆盖 .994（同格 cantelli 拒绝），但 $n\ge\ln(1/\delta)/(2\alpha^2)$ 才非平凡，且 ρ 的数据上界不可行**；**v34：分块二项检验监控超限率（`reference_monitor`），漂移后证书显式作废、参考版本变化直接失效；v35：e-process（Ville 上鞅 + epoch 花费，15/15 单测）在新鲜流上 7/41/244 样本检出；v36：`recertify_from_fresh` 重校准 + 独立留出验证后重开（err 0.85→0.014）；v39–v41：热备预签发证书 + 切换门禁（`SwitchGate` 条件化 SPRT，24/24 单测）——中等漂移下相关热备尾段 1.0117→0.0123，好热备只多 5 个闭环步**；**v48–v50：生命周期预算（$\delta/S,\beta/S$）+ 判定绑定 (备用, 帧版本) + 预提交拒绝预算 `GateRecord`——单备用 $S$=20 时吸收态 3.7% 的生命周期失去接管，拆预算 $R$=3 回到 1.3%（信息量 +18%），$\delta/S$ 回到 0（+56%）**；**v51：把门禁接回 2D 闭环——误差地板由帧决定（无备与误切同源逐位相同 $.123/.361/.772$，好备切换回到偏置地板 $.086$），期望误差 .098/.173/.304 中约 2/3 来自"没换成"**；生产接线未做。**v30 端到端**：$\hat f_{\max}$ 真为上界时认证≈oracle，低估时误认证故障通道、高估时全 abstain（1.0295）；`certify_agreement` 已修正"disagree 多数被当成通过"的 API 陷阱。**闭环接线前提**：§2.2.124.3 证明失帧反馈是塌缩算子，反馈通道启用前必须先用本节的帧认证，未认证通道 $g=0$；`model/feedback_gate.py` 已把该前提与偏差上界判据实现为三区间策略（8/8 单测）。
- **G5**：0.3B + 真实动作数据；只有过 G5 才允许把“动力学定帧”写成生产默认或语义对齐证据。

**G1 冒烟（2026-12-15）。** 参考实现 `ActionConditionedTransition`（linear/mlp，末层零初始化）通过 **6/6**：恒等初始化 0、5 步训练梯度有限且 `action_enc` 0.0159、microbatch 累积 $2.2\times10^{-16}$、save/load 0、B=1 float32 可用。**只证明模块可构造/可反传/可保存，不证明训练收益；未进 `model/`、未接线。**

**G1 生产接线（2026-12-15）。** `model/optin/dynamics.py` + `dynamics_gauge_*` 配置 + `MultimodalJEPA` 条件构造；默认关闭不产生 state_dict 键，开启后仅新增 `dynamics_gauge.*`；**11/11**：恒等初始化 0、`[B,L,d]` 广播、B=1 反传、梯度累积 $2.8\times10^{-17}$、save/load 0、线性拟合 $3.0\times10^{-10}$。**仍未接训练入口；不证明训练收益。**

**G1 一致性损失（2026-12-15，§2.2.123.1）。** `dynamics_consistency_loss(F, z[B,T,d], a[B,T-1,m])` 已实现、默认关闭；**11/11**：正确帧 0 / 错帧 $0.0713$、$H=4$ 零集不变且错帧 $0.1452$、$B=0$ 常值前端最优损失 $0$（守卫退化）、$B=I$ 常值前端最优 $0.5306$（守卫不退化，解析 $\mathrm{Var}(Ba)$ 一致）、投影把私有方向释放（mask $0$ / full $0.4050$）、冻结守卫报错、动作恒定与 rank-1 激励守卫、horizon 形状守卫、$B=1$ 梯度只到前端。**训练入口与真实动作数据仍未接；不证明训练收益。**

**G3 端到端（v21，2026-12-15）。** 残差 $r_C$ 接 attention 门控：clean/bad 0.0097/3.82；corrupt 无门控 1.445 → 门控 0.546（退回无 C 先验），clean 保持 0.009；$3\sigma$ 与 cost 阈值都挡住坏行。**第一条残差→门控→attention 的端到端链；仍是 2D、符号翻转、单层。**

**G3 小故障（v22，2026-12-15）。** 10°/$\sigma=0.1$：$r$ 0.0097/0.0386；no_gate 期望 **0.022**，$3\sigma$ 0.115，cost 0.383，oracle **0.266**。block 对 10° 只产生 0.035 误差，门控用 0.5 补偿换 0.035 传播，**净亏**；v14 的代价表不能跨任务复用，需要 impact-aware 判据（预测下游误差 > 补偿代价才挡）。

**G3 impact-aware（v23，2026-12-15）。** `impact = sensitivity × sqrt(residual)`，仅当 `impact > prior` 时挡 C：10° 门控 0/0、期望 **0.0146 = no_gate**；180° 挡 64% 坏行、**0.353 vs no_gate 0.729**（$3\sigma$ 0.271 / oracle 0.260）。单一规则避免“10° 过度门控、180° 不门控”两端失败；阈值剂量（$0.5/1/2\times$prior）未扫。

**G3 impact 剂量（v24，2026-12-15）。** $\kappa\times$prior 扫 $\{0.25,0.5,1,2\}\times\{10^\circ,45^\circ,180^\circ\}$：**κ=1 平均 0.183 最优**（no_gate 0.257 / $3\sigma$ 0.218 / oracle 0.267）；10° 时 κ≥1 安全，**45° 不门控最好**（0.167，oracle 0.267），**180° κ=0.5 最好**（0.290）。单一 κ 只是折中；要逐行最优需按任务实际故障敏感度校准。

**G3 深层泄漏与门控放置（v25，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v25/README.md)）。** 1/2 层 attention、oracle 门控、$\theta\in\{10^\circ,45^\circ,180^\circ\}$。**深度放大泄漏**：corrupt B 误差 180° $1.3227\to3.1477$、45° $0.3126\to0.6019$、10° $0.0289\to0.1138$。**门控必须加在每层**：只在最后一层挡（180° 3.0993）几乎等于不挡（3.1477），因为第一层已把损坏内容写进 B 的残差流；只在第一层挡仍漏 0.6556；全层挡回到 `prior`（0.4973，无 C 地板），且地板与深度无关（depth 2 的 prior 更低，0.4973 < depth 1 的 0.5225）。**sensitivity 估计器**（depth 2）：`fd4` 与 exact 一致（0.0795/0.2553/0.3388 vs 0.0846/0.2515/0.3291，逐行 $\log$ 相关 0.89），代价与 $d$ 无关；Hutchinson-1 相关仅 0.42，180° 只挡 76% 坏行（exact 93%），期望 0.5513 ⇒ 单次反向不是免费替代。**规则对比**：impact 在 10°/45° 最好、$3\sigma$ 在 180° 最好（0.2702 vs 0.3291）；`impact ∨ (r>3σ)` 折中（0.1443/0.2674/0.2792）。机制：大帧故障超出线性化范围，局部 Jacobian 低估真实位移，残差 fail-closed 互补。

**多头部分掩码（dynamics-gauge-toy-v26，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v26/README.md)）。** 2 head、token dim 4、2/3 层：`prior` 0.4950/0.4959；180° corrupt B 误差 `all` 0.4950/0.4959、`head0` **3.0745/1.2042**、`none` 3.5196/3.2712 ⇒ **只掩码部分 head 等于静默泄漏**（留 87%/37% 的无门控伤害）；10°/45° 下 `head0` 0.1162/0.3858 优于 `all` 0.4950，但以 180° 漏挡为代价。逐头 o-投影贡献同量级（0.34–1.00），不存在“另一个 head 兜住”。全 head 掩码回到 `prior`，2/3 层一致 ⇒ **隔离地板与深度、头数无关**；45° 全掩码（0.4950）仍劣于不门控（0.4261），复现中故障的补偿代价。

**内容故障 vs 帧故障的深度曲线（dynamics-gauge-toy-v29，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v29/README.md)）。** 1/2/3 层、单头：frame45 $0.3126\to0.6019\to0.6016$（d2 饱和），frame180 $1.3227\to3.1477\to3.1364$（饱和）；content $\sigma=0.5$ $0.1922\to0.2465\to0.3404$、$\sigma=1.0$ $0.7050\to0.7995\to1.2716$（约 1.8×，d3 仍增长）⇒ **零均值内容噪声不会被深度平均掉**，残差流保留 C 的噪声、后续层继续读到它。`all` 全挡在所有故障/深度都回到 `prior`（0.5225/0.4973/0.5072），但 content 0.5 的 d3（0.3404）低于 `prior` ⇒ **全挡净亏，impact-aware 仍然必要**。

**认证 → 门控 → 闭环（v30，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v30/README.md)）。** 三参考对两通道（healthy / 帧故障）投票，`certify_agreement` 决定放行，只放行通道参与闭环；$\tau$ 取干净相对距离 q95 = 0.3375。open_all 0.1558、oracle 0.0083、closed_all 1.0295；$\hat f_{\max}=1$ 且 0/1 个坏参考时 certified 0.0112/0.0136（≈oracle，故障门 0.00）；2 个坏参考时**误认证故障通道**（0.6055）；$\hat f_{\max}\ge2$ 触发 $R>2f$ 守卫、全 abstain（1.0295）。**风险全在 $\hat f_{\max}$ 是否真是上界**；同时修正了 `accept=True` 可能是 `disagree` 多数的 API 陷阱（`certify_agreement`）。

**G3 设计结论（v21–v29）。** 推荐门控：`impact = sensitivity × sqrt(r)`，仅当 `impact > κ·prior` 时挡 C；sensitivity 用 **4 方向有限差分**（不用 Hutchinson-1）；**可靠性掩码加在每一层、并广播到所有 head**（`[B,heads,Lq,Lk]`；入口层必须有，出口层无效，漏一个 head 就泄漏）；默认 κ=1，按任务实际故障敏感度校准。$3\sigma$ 只作**大故障的 fail-closed 补充**（`impact ∨ r>3σ`），不作主判据；组合规则只在任务同时混有小/大故障时开。10°/45° 不门控最优，180° κ=0.5 最优；κ=1 平均最优（v24 0.183）。**内容故障随深度增长（约 1.8×）且可能低于 prior**，所以每层掩码对两类故障都必要，但是否挡仍按 impact。剩余：>2 head/GQA-MQA、逐层注入内容噪声、per-task 校准、生产 reader 接线。

**闭环失帧（v27，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v27/README.md)）。** 门控闭环 $z^+=((1-\eta g)I+\eta gR)Az+\eta g b$（§2.2.124.3）：等距恒等式误差 $5.3\times10^{-15}$；失帧 45°/90° 每步 $0.8330/0.6393$（预测 $0.8315/0.6364$），末态与真值相对误差 **1.0000**（状态被转到与真值正交），10° 为 1.5852；$R=I$ 保持 $0.9009=A$；偏置稳态与 $(I-A)^{-1}\eta b$ 差 $5.6\times10^{-17}$。**偏置判据 $B<(1-c)E$ 在 $R\ne I,b=0$ 时恒开 ⇒ 帧故障对判据不可见**，反馈通道必须先用 G4 的帧认证。

**闭环非等距与噪声（v28，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v28/README.md)）。** 缩放旋转帧：$s=-0.3,\eta=1$ 每步 $0.6300$（加速塌缩），$s=+0.3,\eta=0.8/1.0$ 每步 $1.0709/1.1700$ 且**发散**，$\eta=0.5$ 时范数上界 1.035 但实测 0.9576（上界保守）；带噪偏置稳态 trace 与 $2\eta^2\sigma^2/(1-0.81)$ 在 1% 内一致；稳健门控 $\sigma=0.05,W=2$ 时 $\delta=0.0354>B$ ⇒ 弃权，$R=45^\circ$ 仍误开 ⇒ **不确定度只解决偏置故障，帧故障必须先认证**。`model/feedback_gate.py` 三区间策略 8/8 单测。

**决定。** 动力学定帧是**坐标参考**，不是语义对齐；可靠性门控是**impact-aware**，且必须**每层**生效、sensitivity 用 FD-4、$3\sigma$ 只作 fail-closed 补充。G1（模块+损失）已完成接线冒烟，但训练入口与动作数据未接；下一步优先 G3 的多头/≥3 层泄漏与 per-task 校准、G4 的参考注册表，而不是继续加同质 toy。


<a id="sec-2.2.124.2"></a>
#### 2.2.124.2 参考注册表、多数阈值与 fail-closed（DEV；Lean `ReferenceMajority` 已过；注册表纯 bookkeeping、校准已实现，均未接训练）

**问题。** v9–v12 证明共识不能替代可信参考：二对二、三对三与共模漂移会平局或给出错误多数。G4 需要把"什么时候能信多数"变成可判据的规则，并给动态模态/参考一个可版本化的注册表。

**多数阈值（Lean `ReferenceMajority`）。** 设参考集 $S$（$|S|=R$），$\mathrm{vote}:S\to V$，`Majority(S,vote,v)` 定义为支持 $v$ 的票数严格过半：$2\,\#\{i:\mathrm{vote}_i=v\}>R$。
- `majority_unique`：严格多数至多一个值 ⇒ **没有严格多数时必须 abstain**，不能取最大票数（平局会被任意打破）。
- `majority_truth`：真值票数 $>R/2$ ⇒ 真值是唯一严格多数。
- `tie_witness`：$R=2$ 可平局（一票真、一票错）；取 $f$ 份直积得 $R=2f$ 可平局 ⇒ **$R>2f$ 是"严格多数必然存在"的必要条件**。
- `majority_all_of_const`：所有参考投同一个错值 ⇒ 错值是严格多数（共模失效，v12 的 $\rho=1$）。

**决策规则（G4）。** 只在**有独立性认证**的子集 $S_{\rm cert}$ 上做严格多数：
$$
\text{accept}(v)\iff |S_{\rm cert}|>2\hat f_{\max}\ \wedge\ 2\,\#\{i\in S_{\rm cert}:\mathrm{vote}_i=v\}>|S_{\rm cert}|\ \wedge\ \hat\rho\le\rho_{\max}.
$$
三条 fail-closed 条件：没有 $S_{\rm cert}$ 满足 $|S_{\rm cert}|>2\hat f_{\max}$；没有任何值严格过半（含 $R=2f$ 平局）；参考间相关性 $\hat\rho$ 超阈（v12：$\rho=1$ 时 $R=5$ 为 100% 错误多数）。$\hat f_{\max}$ 与 $\hat\rho$ 必须来自外部校准（v12/v16/v18 的方法），注册表不估计它们。

**`f_max` 的外部校准（`model/reference_calibration.py`，已实现、19/19 单测）。** 三种口径：`iid`（Beta-二项分位，要求 $\rho=0$）、`cantelli`（矩界 + 给定 $\rho$ 上界）、`quantile`（DKW 分位，绕过 $\rho$，见下）。校准集给出 `m/n_cal` 条故障参考；均匀先验 `Beta(1,1)` 的后验为 `Beta(m+1, n−m+1)`，部署 `R` 个参考的故障数服从 Beta-二项分布，取 `1−α` 分位作 `f_max`，即 `P(f_deploy>f_max)≤α`（`dependence="iid"`，要求 $\rho=0$）。计数引理 `clean_majority_of_fmax`：$f\le f_{\max}\wedge 2f_{\max}<R\Rightarrow f<R-f$；`wrong_not_majority_of_fmax`：同条件下错值不可能是严格多数；`bad_fraction_transfer`：有限样本空间上坏配置占比 ≤α 且错认证 ⊆ 坏配置 ⇒ 错认证占比 ≤α。`n_cal=0` 或 `R≤2f_max` 返回 `certifiable=False`（fail-closed）。Hoeffding 上界 `hoeffding_upper` 提供 $p_{\rm hi}$。

**校准前沿（v31，2026-12-15，统计模拟；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v31/README.md)）。** α=0.05、4000 trials/格：错误多数率在所有格子 0.01–0.03（≈α）；**R=5、p=0.2 无论 `n_cal` 多大都不可认证**（`Bin(5,0.2)` 的 95% 分位已是 3，`5>6` 不成立）；R=9、p=0.2 从 `n_cal=50` 的 .679 升到 `n_cal=800` 的 .983；R=15、p=0.2 在 `n_cal=200` 达 .969。**认证瓶颈是 R，不是校准量**（独立前提下；v32 显示 $\rho>0$ 时结论反转）：p 高、R 小时应加参考而不是加数据或放宽 α；`best n` 里 R=5/p=0.2 选 50 是小样本偶尔给出偏低 `f_max` 的代价假象，错误率并未下降。

**相关故障：iid 分位失效，`R_eff` 守卫撤回，改用 Cantelli 原始计数界（v32）。** 让参考故障可交换相关：潜在帧故障率 $Q\sim\mathrm{Beta}(a,b)$、$\mathbb E Q=p$、$a+b=1/\rho-1$，则两两相关恰为 $\rho$。iid 分位在 $\rho>0$ 时 coverage 跌破承诺，且**固定 $\rho$ 下 $R$ 越大越差**：$\rho=0.1$ 时 R=9/21/50 的 $\Pr(f\le f_{\max})$ 为 0.955/0.953/0.891（设计效应 $1+(R-1)\rho$ 线性增长，iid 分位只按 $\sqrt{Rp(1-p)}$）；$\rho=0.3,p=0.1$ 时 coverage 0.846–0.910、错误认证率 4.5–5.6%（≥α）。这与 v31「独立时加 R 最有效」相反：**相关性把加参考从收益变成风险**。

v31 的守卫 $R_{\rm eff}=R/(1+(R-1)\rho)>2f_{\max}$ **不是计数上界**：它比较有效票数与原始 $f_{\max}$，而 `majority_decision` 比较原始票数与原始 $f_{\max}$。R=50、ρ=0.02、干净标签时守卫 100% 通过而 coverage 只有 0.907；ρ≥0.1 时守卫又全部拒绝——**既不安全也不有用，该判据撤回**。`certified_fmax` 的 `iid` 模式现在要求 $\rho=0$（有相关性直接报错），$R_{\rm eff}$ 只保留为诊断量 `effective_refs`。

分布无关的替代是单侧 Cantelli：$S=\sum X_i$、$\mathbb E S\le Rp_{\rm hi}$、$\operatorname{Var}S\le R\,p_v(1+(R-1)\rho)$，$p_v=\max_{p'\le p_{\rm hi}}p'(1-p')$。对任意依赖，
$$
\Pr(S\ge \mathbb E S+t)\le\frac{\operatorname{Var}}{\operatorname{Var}+t^2},\qquad t=\sqrt{\operatorname{Var}(1-\alpha)/\alpha},
$$
故 $f_{\max}=\lceil\mathbb E S+t\rceil-1$（`cantelli_upper_count`）满足 $\Pr(S>f_{\max})\le\alpha$；$p_{\rm hi}$ 的 Hoeffding 与计数界各用 $\alpha/2$，总失败 ≤α，与 iid 分位取 max 仍是 $(1-\alpha)$ 上界。大 $R$ 下可认证要求 $p_{\rm hi}+\sqrt{p_v\rho(1-\alpha)/\alpha}<1/2$，即**相关性预算**
$$
\rho<\rho_{\rm crit}=\frac{(1/2-p_{\rm hi})^2\alpha}{(1-\alpha)p_v},
$$
与 $R$ 无关；本实验 $p_{\rm hi}$ 下为 0.038–0.168。有限 $R$ 更严（R=50/ε=0.05 时 $2f=48$ 贴住 $R=50$，ρ=0.02 只剩 70% 可认证）。可用窗口：ρ≤0.02 且 R=50（干净标签 $f=18$）、R=100/p=0.02/ρ=0.05（$f=48$）；ρ≥0.05 且 p≥0.05 时 $2f_{\max}\ge R$（R=50 时 $f_{\max}=38$–$50$，R=9 时 $=R$），fail-closed。

**闭环代价（v32 B 部分，2D toy）。** 把校准结果接回 v30 的闭环：ρ=0 且 R=50 时三种口径都 err 0.012–0.013；ρ≥0.1 时 `iid` 臂 err 0.013–0.023 但以 1–4% 步数打开故障通道，`cantelli` 全关（err≈1.0，与 closed_all 同量级）。**没有"中等成本+可靠"的中间态**：要么独立性被认证，要么反馈关掉。标签噪声会掩盖相关性（R=50/ρ=0.02：ε=0 覆盖 0.907，ε=0.05 升到 0.985），不能当作相关性已处理的证据。

**DKW 分位校准：绕过 ρ 的分布无关口径（v33，2026-12-16；[报告](../experiments/2026-12-16_dynamics-gauge-toy-v33/README.md)）。** 关键观察是——**计数分布本身已经包含相关性**，不需要建模 $\rho$。令 $S_k=\sum_i X_{ki}$、$F_n$ 为 $n$ 个独立配置的经验分布、$\varepsilon=\sqrt{\ln(1/\delta)/(2n)}$，取
$$
f_{\max}=\min\{k:\ F_n(k)\ge 1-\alpha+\varepsilon\}.
$$
DKW 不等式 $\Pr(\sup_k|F_n(k)-F(k)|>\varepsilon)\le\delta$ 给出 $\Pr(F(f_{\max})<1-\alpha)\le\delta$，于是 $\Pr_{\rm deploy}(S>f_{\max})\le\alpha$，总失败 $\le\alpha+\delta$；Lean `quantile_calibration_sound` 形式化其中的确定性一步。**不假设独立、相关结构或任何矩**；代价是要求校准与部署同分布，且
$$
n\ \ge\ \ln(1/\delta)/(2\alpha^2)
$$
才能给出非平凡界（$\alpha=.04,\delta=.01$ 时 1438）。

v33（20 次校准 × 2000 部署配置）：R=50、$\rho=0.1$ 时 `quantile` 给 $f_{\max}=19$、100% 可认证、覆盖 **0.994**，而同格 `cantelli`（真实 ρ）$f=27$ 只能拒绝；R=100、$\rho=0.05$ 时 $f=18$、覆盖 0.993；R=21、$\rho=0.1$ 时 $f=11$、只有 30% 可认证；$\rho=0.2$ 时 R=50 的 95% 分位已是 28/50，仅 5% 可认证——**数量规则本身到顶，不是口径问题**。$n=500/1000$ 全部 fail-closed，$n=8000$ 时 $f$ 从 19 收到 14、覆盖 0.979，与样本量规则一致。闭环里 `quantile` 与 `oracle` 同量级（err 0.012–0.013），但这些格子故障多数概率 <1%，误差读数分不出口径差别——**差别在覆盖（iid 0.85 vs 0.99），不在单次误差**。

**漂移与证书失效（`model/reference_monitor.py`，v34，2026-12-16；[报告](../experiments/2026-12-16_dynamics-gauge-toy-v34/README.md)）。** 分位校准的唯一前提是"校准与部署同分布"；参考集变化（接入/退役、域漂移、$\rho$ 变化）会让 $P(S>f_{\max})>\alpha$ 而证书不会自己失效。监控对块内 $m$ 个计数做单侧二项检验：$e=\#\{S_k>f_{\max}\}$、$p=P(\mathrm{Bin}(m,\alpha)\ge e)$，$p\le\delta$ 判漂移并作废证书。块不重叠 ⇒ 每块误报 ≤δ、$K$ 块 ≤Kδ；检出只做**失效**、不修正 $f_{\max}$（漂移后的分布未知，继续用旧值或现场外推都会破坏保证）。参考版本变化直接判失效（`version_change`），不等计数——新模态接入后参考集已经不同，旧证书不可复用。

v34：$\alpha=.05,\delta=.01$ 时块级误报 0.000（$p_{\rm exc}=\alpha/2$）与 0.0055–0.0090（$p_{\rm exc}=\alpha$）；超限率 .05→.10 时 $m=128$ 需 2 块（256 样本）、$m\ge256$ 一块，.05→.20 一块必检。闭环（$t_0$ 后 $p$ .02→.25、$\rho$ .02→.20）：`stale` 仍用旧证书，11% 轨迹步认证故障通道、err 0.013→0.0497；`monitored` 在 $t_0+7$ 检出并 fail-closed，err 0.644（closed_all 量级），盲窗内 0.5% 错误认证。**误差读数不足以暴露失效**（0.0497 看起来仍"正常"），必须显式监控超限率。分块部分 6/6 单测（模块共 24/24）。

**anytime-valid 监控与资本衰减（v35，2026-12-16；[报告](../experiments/2026-12-16_dynamics-gauge-toy-v35/README.md)）。** 分块检验要等块满，盲窗最长 $m$。`EProcessMonitor` 对超限指示维护混合资本 $K_t=\frac1J\sum_j\prod_{s\le t}(1+\lambda_j(X_s-\alpha))$；$H_0$ 下每个因子期望 $1+\lambda(p-\alpha)\le1$ ⇒ 非负上鞅 ⇒ Ville $\Pr(\sup_tK_t\ge1/\delta)\le\delta$，每步可检、$p=\min(1,1/K_t)$。但**长清洁期会让每个 $\lambda$ 臂的资本按 $(1-\lambda\alpha)^t$ 衰减**，混合由最慢臂主导：闭环里 960 个清洁观测后，纯 e-process 反而比分块慢（134 vs 127 步）、盲窗内错误认证 745 vs 378。`epoch` 花费（$\delta_k=\delta\cdot6/(\pi^2(k+1)^2)$，$\sum=\delta$）把衰减截断在段内：检出 126 步、错误认证 311、误报 0/200；代价是第 $k$ 段阈值按 $(k+1)^2$ 增长。新鲜流上 e-process 明显更快（$p_1=.2/.5$：41/7 样本 vs 分块 256），渐进漂移（500 步爬升）中位 232 步。**anytime-valid ≠ 无条件下更快**：已知重启点（接入/退役/重校准）用纯 e-process，无界流用 epoch 花费或分块。`model/reference_monitor.py` 24/24 单测（分块 + e-process + 联合 + 切换门禁 + 生命周期预算）。


**证书生命周期：失效 → 重校准 → 留出验证 → 重开（v36，2026-12-16；[报告](../experiments/2026-12-16_dynamics-gauge-toy-v36/README.md)）。** 漂移后不能复用旧 $f_{\max}$，但也不该永久关闭。`recertify_from_fresh` 用**漂移后的新鲜计数**重做分位校准（前 $n_{\rm cal}$ 个，$\delta/2$ 预算），再用后 $n_{\rm val}$ 个做单侧二项检验（$e_{\rm val}=\#\{c>f_{\rm new}\}$、$p_{\rm val}=P(\mathrm{Bin}(n_{\rm val},\alpha)\ge e_{\rm val})$），只有 $p_{\rm val}>\delta$ 且 $n_{\rm refs}>2f_{\rm new}$ 才重开。以坏证书重开的概率 ≤$\delta/2$（坏证书只来自校准失效，验证只减少重开、不创造有效性）；合格证书被误拒 ≤$\delta/2+\delta$。v36 闭环：$t_0=100$ 漂移（$p$ .02→.08、$\rho$ .02→.05）、104 步检出、63 步收集 4000 个新鲜计数、167 步重开（$f_{\rm new}=14$，留出 23/2000 超限），误差从 0.85（一直关）回到 0.014（oracle 0.0082）。**$B=1$ 时 4000 个样本要 4000 步**——样本量是重开的主要代价，下限由 $n\ge\ln(1/\delta_{\rm cal})/(2\alpha^2)$ 决定。混入旧 regime 的缓冲区会被留出验证拒绝。校准 19/19 单测（含重校准与恢复决策 3 项）。 **失败分支（v38）**：`decide_recovery` 三选一——`reopen`（留出通过且 $R>2f$）、`keep_collecting`（可认证但留出失败）、`retire`（$2f\ge R$，继续收集也不会改变）。强漂移（$p$ .02→.25、$\rho$ .02→.20）下重校准给 $f_{\rm new}=39$、不可认证 ⇒ `retire`；退役使锚含该参考的证书失效（`stale_certificates=['ckpt-A']`）、`requires_recertification=True`、剩余节点变孤立，误差保持 0.76（关闭态）。 **热备（v39）**：预签发 C2 的备用集在 S1 退役后立即接管（1 步切换，err 0.013），把 v36 的 63 步重校准压到 1 步；但**相关 standby** 会 1 步内再次失效（err 0.70）——证书不能共享失效源。元数据上替换 = `plan_retire` + `plan_attach(C2)`。 **联合失效监控（v40）**：把两组的超限指示相乘，对 $H_0:\mathbb EZ\le\alpha^2$ 做 Ville 检验（`JointFailureMonitor`）；独立时误报 0/200，$\rho$=1/0.5/0.2/0.1 的中位检测 49/144.5/674/1893 样本。弱相关需要长窗口（信息量问题，与 v33 一致）；**切换前未报警才允许把备用当独立证据**。

**切换门禁：条件化联合失效的 SPRT（`SwitchGate`，v41，2026-12-16；[报告](../experiments/2026-12-16_dynamics-gauge-toy-v41/README.md)）。** v40 的无条件联合率 $\mathbb E Z\le\alpha^2$ 只在**主备都在证书内**时成立：主集一旦漂移，$\Pr(A>f_a)$ 从 $\alpha$ 抬到 1/3 量级，即使备用完全独立，联合率也被抬到 $\alpha\Pr(A)$（最多放大 $1/\alpha$ 倍），报警不再指向共享失效源——而切换恰恰发生在主集漂移之后。门禁因此改成**条件化**检验，只统计主集超限的配置：
$$
q=\Pr(B>f_b\mid A>f_a),\quad H_0:q\le\alpha,\quad H_1:q\ge q_1,
$$
双侧 SPRT 的对数似然比与两条边界
$$
L_t=\sum_{s\le t}\Big[x_s\log\frac{q_1}{\alpha}+(1-x_s)\log\frac{1-q_1}{1-\alpha}\Big],\qquad
L\ge\log\frac{2K}{\delta}\Rightarrow\text{coupled},\quad L\le-\log\frac{K}{\beta}\Rightarrow\text{independent},
$$
$q\le\alpha$ 时单步因子期望 $\le1$（Ville）⇒ 误拒 $\le\delta$；$q\ge q_1$ 时对偶因子期望 $\le1$ ⇒ 误放 $\le\beta$；$(\alpha,q_1)$ 之间是无差别区，**不**被当成已认证独立，中间态 fail-closed。同一批配对另喂 `CertificateMonitor(f_b)` 查**备用自身边际漂移**（$\delta$ 两道对半分、$K$ 个候选再除 $K$），任一触发都拒绝。

v41（200 trials、cap 5000、$a=.26$、$b=.006$、$\delta=\beta=.01$）：
1. **有效性**：无条件监控在 $b=\alpha$ 时 $a\ge.26$ 就 **100% 误报**，$b=.006$/$a=.9$ 也有 53%；条件化门禁误拒 **0/200**，且与 $a$ 无关——零假设只关于条件率，不受主集边际影响。
2. **检测力**（$q_1=.5$）：好热备 **8 个信息量/29 样本**放行；$\rho=1$ 判耦合 **3/10**、$\rho=.5$ **5/23**（拒绝率 1.000/0.985）、$\rho=.2$ 17/60.5（0.355）、$\rho=.1$ 12/46（0.015）。$q_1=.2$ 把 $\rho=.2$ 的拒绝率提到 0.990、$\rho=.1$ 0.380，代价是放行好热备从 29 个样本涨到 **104**（3.6×）：$q_1$ 是**认证边界**，不是相关系数估计。
3. **闭环**（中等漂移 $p$ .02→.08、$\rho$ .02→.05、$f_1=f_2=6$）：不带门禁的相关热备尾段 err **1.0117**；带门禁拒绝（$\rho=1$ inf=3、1 步；$\rho=.5$ inf=10、7 步）转重校准后 **0.0123**，好热备 0.0118（多 5 个闭环步、门禁窗口内 err 0.054）。强漂移（$p$→.25）下重校准 $2f\ge R$ ⇒ `retire`，拒绝臂尾段 1.058 与 `primary_only` 相同——**门禁不创造恢复**，收益是不发错证书（坏通道认证 60 → 0）与不消耗 C2。$\rho=.2$ 的强漂移臂由**备用自身边际**（`standby_drift`，inf=43）拦下，说明两道条件互补。
4. **成本**：门禁只在切换请求期间评估备用，14 个臂合计 13 200 次备用参考评估 vs 主集 $1.5\times10^8$，**0.009%**；不需要 v40 那种前置清洁窗口。
5. **元数据门禁**：`plan_switch` 要求备用证书 `accepted`、锚覆盖备用节点、`frame_version` 非空且与主证书一致、两端同分量，且 `SwitchGate` 放行；通过后旧证书进 `superseded_certificates`。v41 闭环里 gated 臂的每次尝试都过它，`meta_reason` 为 `ok`/`gate_joint_failure_evidence`/`gate_standby_drift`。**无帧身份的证书一律拒绝**——否则"换参考集"会悄悄变成"换帧"，正是 v27 的塌缩场景。元数据只能校验帧身份标签与图连通性，帧矩阵本身仍由外部标定保证。

边界：耦合模型是"以概率 $\rho$ 整行复制 + 独立"的混合（$q=\rho+(1-\rho)\alpha$），不是一般/时变相关；证书层仍看参考级真值故障计数（检测器噪声未接，见 v30）；单 seed；每步 8 个配对配置，$B=1$ 时门禁窗口 $\approx$ 信息量$/\Pr(A>f_a)$ 步。**备用池**（D）：安全池（1 独立 + 3 个 $\rho=1$）在 `candidates=1/4` 下都 100% 选对，代价是选中信息量 8→10、样本 29→37（$\log K$ 量级）；但 $K$ 个 $\rho=.2$ 的无差别区候选中"放行任一"随 $K=1/2/4/8$ 为 .685/.890/.965/1.000——$\beta$ 只约束 $q\ge q_1$，选"最先放行"等于选择偏差，**池成员必须先按结构性独立预筛**，不能靠门禁从池里挑独立。


**估计 $\rho$ 不可行（`rho_upper_bound`，只作监控）。** 逐对乘积的 Hoeffding 上界 + $C(R,2)$ 并集界：$p\approx0.05$、$R=50$ 时信号 $p^2=2.5\times10^{-3}$ 远小于噪声 $\sqrt{\ln(2\cdot1225/\alpha)/(2n)}\approx0.05$，上界饱和到 1、$f_{\max}=R$；要分辨 $\rho\approx0.02$ 约需 $10^6$ 个配置。**结论：$\rho$ 不能靠数据在小 $p$ 区间认证**——要么结构性保证独立（异构参考/构造），要么放弃矩路径改用分位校准。

**校准标签噪声（`label_error`）。** 若故障标签的最坏错误率（假阳+假阴上界）为 ε，先把 `m` 上移 `ceil(ε·n_cal)` 再算分位。R=5、p=0.1、n=800：ε=0.02/0.05 时 `f_max` 仍为 2（可认证），ε=0.1 时 `p̂`0.2、`f_max`3（不可认证）⇒ 标签质量约等价于 0.1 的故障率预算；标注噪声与故障率走同一个上界通道。分位口径下该通道不适用：`quantile_fmax` 的保证针对**检测到的**计数（校准与部署用同一检测器），检测器噪声与真实故障的分离仍未建模。

**认证 ≠ 多数获胜（`certify_agreement`）。** `majority_decision` 回答"哪个值获胜"；帧认证问的是"`agree` 是否获胜"。因此 `accept=True` 也可能表示 `disagree` 以 2:1 获胜——那应当判为**不认证**。v30 第一次跑就踩到这个 API 陷阱（故障通道被 2:1 的 `disagree` 误判为通过）；`certify_agreement` 显式要求 `value == "agree"`。

**端到端组合（v30，2026-12-15，纯 CPU toy；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v30/README.md)）。** 真实状态 + 两条回灌通道（healthy / 帧故障）+ 三个参考（前 $n_{\rm corrupt}$ 个与故障通道同帧），每个通道对每个参考按**相对距离**投票，`certify_agreement` 决定是否放行，只放行认证通道参与闭环。$\tau$ 取干净相对距离的 q95 = 0.3375：open_all 0.1558、oracle 0.0083、closed_all 1.0295；$n_{\rm corrupt}=0/1$ 且 $\hat f_{\max}=1$ 时 certified 0.0112/0.0136（≈oracle，故障通道门 0.00）；$n_{\rm corrupt}=2$ 但 $\hat f_{\max}=1$ 时规则**自信地认证故障通道**（0.90）并拒绝健康通道，误差 0.6055；$\hat f_{\max}\ge2$ 触发 $R>2f$ 守卫、全部 abstain，退回 closed_all（1.0295）。含义：**多数规则本身正确，风险全在 $\hat f_{\max}$ 是否真是上界**；fail-closed 安全但可能昂贵（健康通道承载大部分信息时，全关比开错更差）。

**注册表（`model/modality_registry.py`，纯 bookkeeping、默认不被训练调用）。** 字段与不变量：

| 对象 | 字段 | 不变量 |
|---|---|---|
| 模态 | `name`（类型）、`instance`、`version`、`kind`（sensor/actuator）、`retired` | 节点 id = `name#instance` 唯一；退役保留记录并删除其边 |
| 边 | `a,b`、`support`（paired/sync/teacher/dynamics）、`evidence_version` | 两端必须已注册且未退役；不自连、不重复；`dynamics` 边必须带冻结 $F$ 版本 |
| 参考 | `name`、`version`、`frozen`、`failure_mode`（independent/common_mode）、`agree` | 只有 `frozen ∧ independent` 计入认证；未冻结不能作锚 |
| 帧 | 每个连通分量的相对帧秩 $K-1$；无边单节点分量标 `uncalibrated` | 只报秩，不复制 $R$；退役后分量重算 |

`majority_decision(votes, f_max, rho, rho_max)` 返回 `accept/value/reasons`，三个 reason 与上面的 fail-closed 条件一一对应。认证结果可用 `certify_frame` 封成 `FrameCertificate`（票数/`f_max`/ρ/α/锚/证据版本/**帧身份 `frame_version`**），供 §2.2.141 的桥接接入与热备切换做门禁。注册表不提供 token 对应、不改前向、不创造数据支持（边仍须有配对/同步/教师/冻结动力学证据）。

**冒烟（15/15，`pytest tests/test_modality_registry.py -q`）。** 组件与帧秩（3 节点链 = 2、孤立节点 = 0）、退役删边、退役节点拒绝加边、`dynamics` 边缺版本报错、自连/重复/非法 support 报错、$R=5>2f=4$ 接受且 $R=2f$ 平局 abstain、$\rho$ 超阈 abstain、无严格多数 abstain、认证参考排除未冻结/共模、`to_dict/from_dict` 往返一致。

**边界。** 多数阈值只覆盖"给定投票与真值"的计数；`bad_fraction_transfer` 只把"坏配置占比"传递到"错认证占比"，不证明 $f_{\max}$ 本身被正确估计，也不涉及检测器 ROC 或训练收益。Cantelli 只用一、二阶矩，不假设独立或可交换，代价是 $f_{\max}$ 大（ρ 稍高即不可认证）；可交换 β-混合只是一种相关模型，时变 $\rho$ 与部分故障未覆盖，精确的可交换尾界（3 点极值 LP）未做。DKW 分位校准不依赖 $\rho$，但要求**校准与部署同分布**：域/时间漂移下会静默失效（覆盖跌破承诺），必须配在线重校准或滑窗；它的保证针对**检测到的**计数，检测器噪声与真实故障的分离仍未建模。$\rho$ 的数据置信上界已证在实际区间内不可行（v33），因此 $\hat\rho$ 只能来自结构性证据或独立监控。注册表是元数据，不参与前向；学习拓扑仍由 §2.2.141 的数据支持图决定。


<a id="sec-2.2.124.3"></a>
#### 2.2.124.3 门控闭环：偏置稳态、每步判据与失帧塌缩（DEV；Lean `ClosedLoopGate` 已过；CPU toy 已过；未实现）

**设定。** 在 §3.6 式 23 的观测器上加 gate 与帧误差：预测 $\hat z=Az$，回灌 $y=R\hat z+b$，校正 $z^+=\hat z+\eta g\,(y-\hat z)$，于是
$$
z^+=\big((1-\eta g)I+\eta gR\big)Az+\eta g b .
$$
$R=I,b=0$ 时反馈是恒等（只重复预测，无信息增益）；$b\ne0$ 是 decoder 的系统偏置；$R\ne I$ 是解码-重编码的**帧误差**（§2.2.124 的输出侧故障）。

**P1（等距恒等式；Lean `norm_sq_feedback`）。** 对等距 $R$ 与任意 $\eta$：
$$
\big\|((1-\eta)I+\eta R)v\big\|^2=\|v\|^2-\eta(1-\eta)\|Rv-v\|^2 .
$$
$\eta\in[0,1]$ ⇒ 不放大（`norm_feedback_le`）；$\eta\in(0,1)$ 且 $Rv\ne v$ ⇒ 严格缩小（`norm_feedback_lt`）。

**P2（失帧塌缩；Lean `norm_sq_feedback_iter`/`feedback_deviation_sum_le`）。** 迭代 $t$ 步：
$$
\|v_t\|^2=\|v_0\|^2-\eta(1-\eta)\sum_{k<t}\|(R-I)v_k\|^2,
\qquad
\sum_{k<t}\|(R-I)v_k\|^2\le\frac{\|v_0\|^2}{\eta(1-\eta)} .
$$
因此状态收敛到 $R$ 的不动子空间；2D 旋转没有非零不动点 ⇒ $z\to0$。这是**自洽的塌缩**：软反馈创新 $\|(R-I)z\|$ 非零，环路把它当作要修正的误差、越修越小，$E\circ g$ 不会报警。

**P3（偏置稳态；Lean `fixed_point_bias`/`geom_error`）。** $A$ 稳定时 $z_\infty=(I-A)^{-1}\eta g b$，误差按 $|e_t-e^\*|=c^t|e_0-e^\*|$ 几何收敛。偏置被环路 DC 增益 $\|(I-A)^{-1}\|$ 放大，$g$ 是唯一的逐步限幅。

**P4（每步判据及其盲区；Lean `feedback_helps_iff`）。** 设旁路误差 $E$、反馈收缩因子 $c=\|(1-\eta g)I+\eta gR\|$、注入偏差 $B=\eta g\|b\|$，反馈后误差 $\le cE+B$，故
$$
\text{开反馈优于旁路}\iff B<(1-c)E .
$$
两条推论：(i) $R=I$（$c=1$）⇒ 任何 $b\ne0$ 都应关闭——正确帧下反馈没有信息增益，只有偏置，这与 §5「软反馈不能校正正确性」一致；(ii) $R\ne I,b=0$ ⇒ $0<(1-c)E$ 恒成立，判据永远说"有帮助"，**帧故障对偏置判据不可见**。因此反馈通道的启用前提是 §2.2.124.2 的**帧认证**，而不是 impact/bias 判据。

**P5（非等距帧：两种失效方向；Lean `norm_feedback_le_of_opNorm`）。** 若 $\|R\|\le r$，则
$$
\|((1-\eta)I+\eta R)v\|\le\big((1-\eta)+\eta r\big)\|v\|,
$$
与 $A$ 相乘后一步因子上界 $((1-\eta)+\eta r)\|A\|$。$r>1$ 且 $\eta$ 较大时上界 $>1$（可能发散）；$r<1$ 时是额外收缩（加速塌缩）。上界**充分不必要**：v28 中 $\eta=0.5,r=1.3$ 的上界 1.035 而实测 0.9576（$\|M\|_2$ 小于该上界）。

**P6（带噪偏置与稳健门控；Lean `robust_gate_open`/`robust_gate_close`）。** $b_t=b+\xi_t$、$\xi$ 零均值协方差 $\sigma^2I$ 时，中心化协方差满足 $\Sigma_{t+1}=MA\,\Sigma_t(MA)^\top+\eta^2g^2\sigma^2I$；标量收缩因子 $c$ 下稳态方差 $V^\*=\eta^2g^2\sigma^2/(1-c^2)$。门控只能用偏差**上界**：若 $\|b-\hat b\|\le\delta$ 且 $\eta g(\|\hat b\|+\delta)<(1-c)E$，则置信域内任何真实 $b$ 都使反馈严格优于旁路；若 $\eta g(\|\hat b\|-\delta)\ge(1-c)E$ 则应关闭；两者之间 **abstain**。$c=1$ 时只有"关/弃权"两态，永不"开"。生产策略 `model/feedback_gate.py` 实现该三区间判定（未认证帧直接 `CLOSED`），单测 8/8。

**toy（v27，2026-12-15，纯 CPU；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v27/README.md)）。** 2D、$A=0.9R(12.5^\circ)$、$\eta=0.5$、512 初值、100 步：恒等式最大误差 $5.3\times10^{-15}$；失帧每步实测/预测 10° $0.8976/0.8966$、45° $0.8330/0.8315$、90° $0.6393/0.6364$（含 $A$ 的 0.9），45°/90° 末态与真值相对误差 $1.0000$、10° $1.5852$（状态被转到与真值正交，不只是变小）；$0^\circ$ 保持 $0.9009=A$；偏置稳态与 $(I-A)^{-1}\eta b$ 差 $5.6\times10^{-17}$；判据方向 `frame_0` 关闭、`frame_45/90` 开启（误判）、`bias` 关闭、`frame_45`+小偏置仍误判。

**toy（v28，2026-12-15，纯 CPU；[报告](../experiments/2026-12-15_dynamics-gauge-toy-v28/README.md)）。** 缩放旋转帧 $R=(1+s)\mathrm{rot}(45^\circ)$：$s=-0.3$、$\eta=1$ 每步 $0.6300$（加速塌缩）；$s=+0.3$、$\eta=0.8/1.0$ 每步 $1.0709/1.1700$ 且**发散**，$\eta=0.5$ 时上界 1.035 但实测 0.9576（上界保守）。带噪偏置（$R=I$）：稳态 trace 与 $2\eta^2\sigma^2/(1-0.81)$ 在 1% 内一致（$\sigma=0.01$：$2.635\times10^{-4}$ vs $2.632\times10^{-4}$）。稳健门控：$\sigma=0.05,W=2$ 时 $\delta=0.0354$ 超过 $B=0.0292$ ⇒ **弃权**；$R=45^\circ$ 时 $(1-c)E=0.0761>B+\delta$ ⇒ 仍误开，**不确定度救不了帧故障**。

**帧误差消耗收缩裕度（v95，2026-12-16；Lean `FeedbackFrameSlack` 已过）。** v27 的门判据 $\eta b<(1-c)E$ 把 $c$ 当已知常数，但运行时只有**认证过的帧**，证书给的是误差上界 $\varepsilon=\lVert\hat R-R\rVert$。真实收缩因子满足
$$\lVert(1-\eta)I+\eta R\rVert\le\lVert(1-\eta)I+\eta\hat R\rVert+\eta\lVert R-\hat R\rVert,$$
把 $A$ 的范数记为 $a$ 即 $c_{\rm true}\le c_{\rm hat}+\eta\varepsilon a$（Lean `contraction_bound`/`perturb_le`/`norm_sub_le`；2000 组随机 2D 数值验证最大超出 $4.8\times10^{-9}$，属浮点误差）。`feedback_gate` 新增 `frame_error_bound`（默认 0，保持旧行为）与 `a_norm`（默认 1）：开判据用 $c_{\rm hi}=c+\eta\varepsilon a$、关判据用 $c_{\rm lo}=\max(c-\eta\varepsilon a,0)$，中间 abstain；$c_{\rm hi}\ge1$ 直接关闭（`frame_slack_exceeds_contraction_margin`）。含义：证书的误差上界不是装饰——它直接从 $(1-c)E$ 的裕度里扣；把 $\varepsilon$ 当 0 会把本该 abstain 的情形判成 open（$\eta$=1、$c$=.5、$E$=1、$b$=.3 时：$\varepsilon$=0 open、.3 abstain、.6 closed）。$\varepsilon$ 可由 v96 的 `rotation_error_bound` 从探针数直接算出，不必手填。`test_feedback_gate` 11/11。

**边界。** 线性；v27 覆盖等距帧+恒定偏置，v28 覆盖缩放旋转帧+高斯噪声+稳健门控；未测非交换帧误差、时变尺度、重尾噪声、非线性 decoder、与训练耦合；toy 是 2D 合成，不证明真实系统的故障检测率、发散条件或闭环收益。


<a id="sec-2.2.124.4"></a>
#### 2.2.124.4 组级掩码决策：κ 阈值、端点支配与整组×每层不变量（DEV；Lean `MaskCost` 已过；决策器已实现、未接前向）

**问题。** G3 的 impact-aware 掩码在 v21–v26/v37/v42/v43/v44/v45 里已有"该掩什么"的结论，但缺一层把结论变成**可审计二值决策**的契约：输入是什么、阈值从哪来、哪些情况必须 fail-closed、输出粒度是什么。没有这层，"掩码"只能停在 toy 里的 oracle 动作，前向与审计都无法复用。

**模型（加性代价，v43 的线性化）。** 对一个决策单元（一个 kv 组，在**全部层**上同时掩 / 不掩），记故障先验 $\pi$、检测器漏检率 $p_{\rm fn}$、误报率 $p_{\rm fp}$、泄漏 $\ell$（故障未拦截的期望误差增量）、掩码成本 $c$（该组不参与读出的期望误差增量）。两种动作的期望误差：
不掩 $u=\pi\ell$；掩 $m=c[\pi(1-p_{\rm fn})+(1-\pi)p_{\rm fp}]+\pi p_{\rm fn}\ell$（只有检测到故障或误报才支付成本，漏检仍然泄漏）。于是
$$u-m=\pi(1-p_{\rm fn})\ell-c\big[\pi(1-p_{\rm fn})+(1-\pi)p_{\rm fp}\big],$$
**掩码严格更好 $\iff \kappa c<\ell$**，$\kappa=1+\dfrac{(1-\pi)p_{\rm fp}}{\pi(1-p_{\rm fn})}$（v43 的实测值：$\pi$=.1/$p_{\rm fp}$=.05/$p_{\rm fn}$=.1 ⇒ 1.5）。相等时取不掩（不付成本）。

**端点支配。** $G$ 个同质单元只掩 $k$ 个时总误差 $E(k)=k\,m+(G-k)u=G u+k(m-u)$ 是 $k$ 的仿射函数，最小值必在 $k=0$ 或 $k=G$；"部分掩码"永远不是最优（v43：故障/健康曲线在 $k=G$ 精确相等、中间点与端点连线偏差 ≤0.028）。异质组（v44：leak/cost 差 10–30 倍）不破坏结论——总误差是各组之和，逐组各取端点。

**粒度不变量。** 决策单元是组，不是行或 head：v42 的"只掩最后一层 $L=3$ 仍留 .649/.606/.649、只掩第一层 .667/.667/.686"说明逐层分别决策会漏；v26 的"只掩 head0 在 180° 留 3.07/1.20"与 v37 的"MHA 单 head 只消除 .111、MQA 必须全 head"说明掩码要覆盖组内全部 query head。因此输出是 $[L][G]$ 的布尔矩阵且**每列恒定**，展开到 head 维后再按 $[B,H,L_q,L_k]$ 广播。

**单调性（Lean 三条）。** $\kappa$ 对 $\pi$ 递减、对 $p_{\rm fp}$ 与 $p_{\rm fn}$ 递增：故障更常见更容易掩；误报更贵、漏检更多都让掩码更难被证明值得。

**fail-closed。** 单元缺失（没有上报）、`calibrated=False`、leak/cost 非有限或为负，一律**掩**并记 `reasons`、`ok=False`；$\pi/p_{\rm fp}/p_{\rm fn}$ 越界直接报错（掩码方向由它们决定，不能静默放行）。$\kappa$ 必须由 held-out 代价与检测器 ROC 标定（v15/v16/v17/v18），模块不猜。v45 的多故障汇总留在调用方（逐模态 κ 规则在 $\kappa$=1.5 与联合最优 12/12 一致、后悔 ≤1.6%；$\kappa$=20 时求和被主导组否决），模块只接受已聚合的单条 leak。

**实现。** `model/reliability_mask.py`：`mask_threshold`、`decide_mask(units, *, layers, groups, pi, p_fp, p_fn, require_calibrated=True)`、`to_attention_mask(mask, *, heads_per_group)`、`expected_error`（审计 / 测试用，不参与决策）；`require_calibrated=False` 是显式豁免（有意后门，需在审计里标注）。单测 10/10（`tests/test_reliability_mask.py`）：κ 与"掩码期望误差更小"逐点等价、三条单调性、端点支配、列恒定与整组 × 全 head 展开、缺失/未标定/非法单元 fail-closed、重复与越界单元报错。

**边界。** (1) 线性化：v25 的深度放大是**超线性**的，本模型只给"按声明模型最优"，不保证真实最优，低估泄漏时只会更倾向不掩；(2) 不证检测器 ROC 的统计置信与 $\kappa$ 的估计误差；(3) 多故障汇总、异质单元的 leak/cost 标定都在调用方；(4) 未接前向、未改默认，也没有训练收益证据。


<a id="sec-2.2.124.5"></a>
#### 2.2.124.5 退役/接入的重定帧：旧模态丢的是帧而不是信息（DEV；CPU toy v81；未接生产）

**问题。** 生产布局是"共享**权重**、不共享序列"（各模态分别调用主干），所以动态接入/退役的真实风险不是 state 残留（v46/v47），而是共享权重更新后旧模态的 $Z$ 与它的 decoder 落在旧基上（Architecture 把这条列为未隔离风险）。需要回答：旧模态到底丢了什么，代价能否用一次重认证买回。

**toy（v81，2026-12-16，纯 CPU；[报告](../experiments/2026-12-16_dynamics-gauge-toy-v81/README.md)）。** 三模态 A/B/C、$d$=8、冻结正交前端、线性共享主干 $G$（$G_0=P_BP_A^\top$）、10 seeds。用 A/B 训练后退役 B、接入 C，比较四种更新域（每臂 600 步 Adam、lr .1）：

| 臂 | `gauge_B` | 旧读出 | 重认证读出 | 新模态残差 |
|---|---:|---:|---:|---:|
| `naive`（继续更新 $G$） | .0039 | **1.3511** | .0523 | .0709 |
| `freeze`（冻结 $G$） | 0 | .0495 | .0523 | **1.3450** |
| `freeze_adapter`（冻结 + C 适配器） | 0 | .0495 | .0523 | .0711 |
| `replay`（50% 旧回放） | .4733 | .6769 | .0528 | .6750 |

基线：旧读出 .0495、重认证读出 .0523。

**判读。** (1) `naive` 的 `gauge_B` 只有 .0039（纯全局换基），旧读出却从 .0495 升到 1.3511（27×），用 **100 行**旧 B 重拟合即回到 .0523 ⇒ **退役/接入更新共享主干是重定帧，不是丢信息**；代价是旧 decoder 全部落在旧基上，必须按 §2.2.124.2 让 `frame_version` 失效并重认证，而不是重训。(2) `freeze` 旧侧零漂移，但 C 的残差 1.345≈$\sqrt2$（两帧正交的最大值）⇒ 冻结不足以接入新模态，必须给新模态一个 $d\times d$ 适配器（`freeze_adapter` 后 .0711，与 `naive` 同级）——这正是 v53 的帧对齐，也是接入协议的最小充分动作。(3) 50% 回放**不是重定帧保护**：`gauge_B` 仍 .4733、旧读出 .6769，新模态只拟合到 .6750（两头不靠）；它减缓几何漂移，但不阻止重定帧，也不能替代适配器或重认证。(4) 四臂的 `recert_readout_B` 全部回到 .0523–.0528 ⇒ 满秩线性共享主干下"遗忘"表现为坐标系移动而非容量损失。

**工程规则（待生产验证）。** 动态接入/退役默认**冻结共享主干 + 新模态适配器**（旧侧零漂移、新模态可拟合，代价是新模态不改进共享表征）；任何更新共享主干的路径（**包括回放**）都必须触发所有旧模态的帧重认证，并要求保留旧模态探针——没有探针就没有重定帧，旧 decoder 直接失效。

**接入协议义务（v82，2026-12-16；Lean `TrunkRegauge` 已过）。** 把上述规则写进 `model/modality_access.plan_attach`：新增参数 `shared_trunk_update=False`（默认冻结主干）与 `recertification_probes=False`，`AttachPlan` 新增 `shared_trunk_update`、`requires_recertification`、`recertification_evidence` 三个字段。放行规则：默认冻结 ⇒ 不列重认证；要求更新主干时，若注册表有在用节点而**没有**旧模态探针，直接 `trunk_update_without_probes` fail-closed；有探针时 `requires_recertification` 列出**全部在用节点**（主干是全局权重，任何更新都重定帧所有模态），并记 `recertification_evidence="probes"`；空注册表没有旧节点可失效，不要求探针。Lean `TrunkRegauge` 三条核：`gram_invariant`（右乘正交换基保 Gram ⇒ Procrustes 距离 0）、`stale_readout_witness`（一维 $y_0=1,y_1=-1$：距离 0 但旧读出误差 2 ⇒ 几何不变不能替代重认证）、`adapter_exists_1d`（$r=p_cp_b$ 把新帧对齐到旧帧且仍正交）。`test_modality_access` 39/39（新增 5 例：默认冻结、无探针拒绝、有探针列出全部旧节点、空注册表豁免、uncalibrated 也受同一守卫）。

**适配器证据（v83，2026-12-16；复用 G2）。** 冻结主干 + 适配器是默认接入路径，但"适配器够不够准"不能由训练损失自证（残差不是误差代理，v68）。桥接两个断开分量时新增 `AdapterEvidence(frame: FrameEstimate, frame_version, rows)` 路由：留出配对上的帧估计必须 `ok`（满秩 + 病态方向 ≤1 + 残差 ≤ tol，v65/v70/v71），否则 `adapter_evidence_rejected`；放行时 `calibration="adapter"`、`certificate_version=frame_version`、`reference=(frame_version,)`、`adapter_rows=rows`。优先级固定：证书 > 适配器 > 拒绝（同给时证书路径说话，坏证书不会被好适配器救回）；非桥接的普通接入忽略适配器证据。`test_modality_access` 43/43（新增 4 例：满秩适配器放行、秩亏拒绝、证书优先、非桥接忽略）。

**样本预算（v84，2026-12-16；Lean `FrameSampleBudget` 已过）。** `ok` 只保证帧**可辨识**（满秩、病态方向 ≤1、残差 ≤ tol），不保证旋转误差小：残差 $\approx\sigma$ 且不随 $n$ 下降，而误差按 $\lVert\hat R-R\rVert\approx c\,\kappa^\alpha\sigma d/\sqrt n$ 只随 $\sqrt n$ 收缩（v68）。所以适配器路由再加一道**样本预算门**：`frame_estimator.required_rows(est, max_error, c=0.64)` 用可观测代理 $\sigma\leftarrow$ `residual_rel` 反解 $n\ge(c\sigma d/\varepsilon)^2$（Lean `FrameSampleBudget.err_scale_le_iff` 证明该门限与误差预算等价，`err_scale_antitone`/`err_scale_mono_sigma` 给单调方向）；`plan_attach(adapter_max_error=5e-2)` 在 `adapter.rows < required_rows(...)` 时拒绝为 `adapter_underpowered` 并记录 `adapter_min_rows`。$\kappa>1$ 的谱放大不在此函数里猜（v74：$\alpha$ 随谱形状变化），调用方按线性上界另行乘入。`test_frame_estimator` 7/7（新增 2 例：反解与舍入边界、零残差/非法预算）、`test_modality_access` 45/45（新增 2 例：样本不足拒绝、样本充足记录门限）。

**谱放大进预算（v85，2026-12-16；Lean `FrameSampleBudget.err_scale_mono_const`）。** 上一版的预算默认 $\kappa=1$，但 v69/v74 的实测是 $\lVert\hat R-R\rVert\propto\kappa^{0.59\text{–}0.77}$、线性上界 $\kappa^1$；把 $\kappa$ 留给调用方等于留了一个静默低估的入口。现在 `FrameEstimate` 直接携带 `cond = s_max / s_min`（共享子空间上的谱条件数，秩亏为 `inf`），`required_rows(est, max_error, c, kappa=None, alpha=1.0)` 默认取 `kappa=est.cond`、$\alpha=1$（线性上界，fail-closed 方向），即 $n\ge(c\,\kappa^\alpha\sigma d/\varepsilon)^2$；`plan_attach` 的适配器路由对 `cond` 非有限的估计直接拒绝（无法预算）。Lean 侧把谱放大写成常数替换：$\kappa^\alpha\ge1$ 时取 $c'=c\kappa^\alpha$，`err_scale_mono_const` 证 $c\le c'\Rightarrow$ 预算单调。实测（$d$=4、$\sigma\approx.01$、$n$=64）：等方性 `cond`≈1.3 时 `required_rows`=1–12，谱缩放 $1/20$ 的 `cond`>10 时同一预算要 >64 对 ⇒ `adapter_underpowered`。`test_frame_estimator` 8/8（新增 cond 进预算、显式 kappa 覆盖与非法 alpha）、`test_modality_access` 46/46（新增各向异性适配器被拒）。

**非正交关系的边界（v86，2026-12-16，纯 CPU toy；[报告](../experiments/2026-12-16_dynamics-gauge-toy-v86/README.md)）。** v83/v84 的适配器证据假设 $Y\approx XR$（$R$ 正交）；v55 已测出真实特征远非正交，所以直接测这个前提：$d$=8、$n$=512、$\sigma$=.01、10 seeds，$Y=XM+\varepsilon$。结果：`orth` 残差 .0100、门放行 1.00；`scale1.1` .0358 仍放行、`scale1.2` .0686 起拒绝 0.00；`shear0.3`（$I+0.3e_0e_1^\top$）残差 .0746 被拒，而 `cond` 仍是 1.234 ⇒ **条件数看不出非正交，残差才看得出**；双侧 ZCA 白化后**所有族**残差 .0096–.0101、`cond`=1、全部放行。含义：(1) `residual_tol`=.05 实际是"非正交预算"，$d$=8 时约允许 13–14% 的各向异性偏离，要在真实特征上用适配器必须显式声明这个预算；(2) 白化会让任意满秩线性关系变成正交，因而"适配器 = 白化 ∘ 帧"，白化必须写进 `frame_version` 才能重放/审计（v90 在真实特征上修正：只有 $\rho\approx1$ 的可逆线性关系才成立；真实图文 $\rho<1$ 时白化只修协方差、不修残差）；(3) v55 的 1.38–1.41 Procrustes 距离在这条门下会被**拒绝**而不是静默误配。

**适配器参数化（v87，2026-12-16，纯 CPU toy；[报告](../experiments/2026-12-16_dynamics-gauge-toy-v87/README.md)）。** v86 只界定了正交 Procrustes 的适用域；这里比较新模态适配器的两类参数化：`free`（无约束线性 lstsq，$d^2$ 参数）与 `orth`（正交 Procrustes，$d(d-1)/2$ 参数）。设定 $d$=8、10 seeds、$n_{\rm train}$=16/64/512、新模态带与 A 无关的私有内容 $\eta$（权重 .3）。结果：留出残差地板 .28–.29 由 $\eta$ 决定；$n$=16 时两类都过拟合（.35–.42），$n$=64 起 `free` 到地板；$n$=512 时 `orth` 在 `scale1.5` 上仍 .3513（`free` .2798），白化后追平 .2828；`free` 对白化**逐位不敏感**（白化只是重参数化）；36/36 格旧 B 漂移 = 0。含义：(1) 适配器类必须显式声明——当前 `AdapterEvidence` 只认证 `orth` 类（`estimate_relative_frame`），`free` 类需要另一套证据（正则化 + 留出残差 + $n\gtrsim d^2$）；(2) 非正交关系下 `orth` 必须白化，`free` 不需要；(3) 私有内容决定误差地板，适配器选择不能突破它。

**非正交预算声明（v88，2026-12-16）。** v86 的残差门可以被"先白化再估"通过，但白化是适配器的一部分：事后白化而不声明，同一 `frame_version` 就无法重放。把这条写成生产门：`AdapterEvidence` 新增 `preprocessing`，`plan_attach(adapter_orth_tol=2e-2)` 在 `residual_rel > 2e-2`（约两倍噪声地板；v86 标定：纯正交 ≈.0100、`scale1.1` .0358、`shear0.3` .0746）且 `preprocessing` 或 `frame_version` 为空时拒绝为 `adapter_nonorthogonal_undocumented`；放行时把 `preprocessing` 记进计划。噪声级残差不要求声明。`test_modality_access` 48/48（新增 2 例：未声明的非正交适配器被拒、正交适配器无需声明）。

**真实特征上的探针（v90，2026-12-16，只读；[报告](../experiments/2026-12-16_g2-real-feature-probe-v90/README.md)）。** 用一个真实 ckpt 的配对 `final_mean` 特征（`experiments/2026-12-14_c351-readout-bank/raw/feats_bank.pt`，4096×256）直接跑生产 `estimate_relative_frame`：`raw` 的 `ok=False`（秩 141<256、残差 .423、`cond` 243、`bad_dirs` 168、`required_rows`≈1.1e11）；`centered` 残差 1.220；`zca` 把秩/条件数修好（255、1.55、`bad_dirs`=1）但残差 **1.234**；`unit_std` 与 `raw` 同级。四个变体的**跨半帧差**都 ≈1.36（随机正交量级）、跨半读出残差 .443/1.280/1.393/1.437 ⇒ 没有固定帧能同时解释两半。CCA 给出原因：$\rho_0$=.800、$\rho_1$=.684、$\rho_{10}$=.511、$\rho_{50}$=.377、$\rho_{100}$=.276，**无 $\rho>0.9$**、仅 13/256 维 $\rho>0.5$、均值 .236 ⇒ 图文不是可逆线性关系，Procrustes 残差由 $1-\rho_i$ 决定。**结论**：G2 的 Procrustes 帧链在原始真实特征上不可用；这也界定了 v86 的白化结论——白化只在 $\rho\approx1$（可逆线性、满秩、无内容错配）时把关系变正交，真实 $\rho<1$ 时白化只修协方差、不修残差。任何真实部署必须先把两模态投影到共享子空间（CCA/岭桥），并在那里**重新定义帧与残差门**。

**共享子空间里也没有可认证的帧（v91，2026-12-16，只读；[报告](../experiments/2026-12-16_g2-real-cca-probe-v91/README.md)）。** 按行 75/25 切分（3072/1024），在 train 上做岭白化 + CCA，再对前 $k$ 维投影重跑生产估计：$k$=8/16/32/64/128/256 全部 `ok=False`，test 残差 1.062/1.182/1.227/1.216/1.166/1.053；解析式 $\sqrt{2(1-\bar\rho_k)}$ 说明 `residual_tol`=.05 需要 $\bar\rho\ge.99875$，而 train 最高 .633 ⇒ 不是调阈值能解决的。CCA 在小样本上过拟合：$k$=8 的 train $\bar\rho$=.633（解析残差 .857）而 test 残差 1.062（反推 test $\bar\rho\approx.44$）。岭桥（自由线性，v87 的 `free` 类）留出残差原始 **1.016**、白化 **1.032** ⇒ 这批 pooled 特征在留出行上**没有可外推的线性对应**，任何线性适配器（`orth` 或 `free`）都无法把它变成可认证的帧。含义：真实部署的瓶颈是"配对内容对应"，不是 Procrustes/白化阈值；下一步要么换训练出来的共享子空间，要么换内容可核验的细粒度配对后重测。

**换表示层也不能救（v92，2026-12-16，只读；[报告](../experiments/2026-12-16_g2-layer-probe-v92/README.md)）。** 在同一批 512 个配对样本上比较四个表示层（embed/frontend 1024 维、head/final 256 维），全部只在 train 上拟合：岭桥留出残差 **1.222/1.555/1.193/1.159**（四层都 ≥1）；train-PCA(32) 投影后 `rank`=32/32、`cond` 6–9 都正常，但生产残差 **1.485/1.005/.929/1.152**，全部 `ok=False`；CCA8 的 test 读数 .73–.87 受 $n_{\rm test}$=128、$d$=32 的样本偏差支配（零假设上限 ≈.5），不能当泛化证据。⇒ 换层不改变"帧认证不了"的结论。**v93 修正其中"无可外推线性对应"的措辞**：pooled 级的 ~1.0 岭桥受 $n_{\rm train}$=384、$d$=256 的欠定限制；token 级 98k 对时线性信号确实存在（岭桥 .368），但仍远不足以过帧门。

**token 级配对：线性信号在、帧不在（v93，2026-12-16，只读；[报告](../experiments/2026-12-16_g2-token-pair-probe-v93/README.md)）。** 用同一 ckpt 的 token 特征（`zi` 512×256×256、`zt` 512×64×256），按样本 75/25 切分，对每个有效 patch 取余弦最优 token 作"内容可核验配对"（`margin=0`，98 304/32 768 对），随机配对作对照。结果：最优匹配 vs 随机的残差 .5159/.5320（train）、.6095/.6233（test 匹配对）、总体口径 .6556/.6553；岭桥 test 残差 **.3678/.3764**；`rank`=91/256、`cond`=49.95、全部 `ok=False`。含义：(1) **内容匹配不改变结论**——token 级也没有可认证的正交帧（残差仍 ≫.05）；(2) 但线性信号确实存在：98k 对下岭桥 .368 ≪ pooled 级的 ~1.0 ⇒ **v91/v92 的"无可外推线性对应"应修正为"样本量不足"**（$n_{\rm train}$=384、$d$=256 时被欠定压成预测均值），可预测性出现但与帧门差一个量级；(3) 98k 对下有效秩只有 91 ⇒ 该 ckpt 的 token 特征集中在 ~91 维，与 v91 的 CCA 头几维（ρ≈.6–.8）一致。严格匹配臂（margin=.02）只剩 94/16 对，只作试点。

**自由线性适配器路由（v94，2026-12-16）。** v87 证明 `free` 类适配器在 $n\ge d^2$ 时到误差地板、且能吸收缩放/剪切；把它做成桥接的第二条证据路由：`LinearAdapterEvidence(heldout_residual, rows, dim, frame_version, preprocessing, calibrated)`，`plan_attach(linear_adapter=..., linear_adapter_tol=5e-2)` 在 `rows < dim²` 时拒绝 `linear_adapter_underpowered`、`heldout_residual > tol` 拒绝 `linear_adapter_residual_too_large`、`calibrated=False` 拒绝 `linear_adapter_uncertified`；放行时 `calibration="adapter_free"`、`adapter_class="free"`、`linear_adapter_rows/min_rows` 入计划。优先级固定：证书 > 正交适配器（`orth`，用 `FrameEstimate.ok`）> 自由适配器（`free`，用留出残差 + 参数预算）。$d^2$ 是 v87 的设计阈值而非定理（已在 docstring 标注），留出残差由调用方按任务预算给。`test_modality_access` 52/52（新增 4 例：放行并记录预算、样本不足、残差超限/未标定、正交优先与证书优先）。

**误差上界的正向形式（v96，2026-12-16）。** v84/v85 的 `required_rows` 是"给定误差预算反解样本量"，而闭环门（v95）要的是"给定样本量给出误差上界"。新增 `frame_estimator.rotation_error_bound(est, *, rows, c=0.64, kappa=None, alpha=1)`：$\hat\varepsilon=c\,\kappa^\alpha\,\sigma\,d/\sqrt n$（$\sigma\leftarrow$ `residual_rel`、$\kappa\leftarrow$ `cond`），与 `required_rows` 严格互逆（Lean `FrameSampleBudget.err_scale_le_iff`；单测在 $n$=1/need/need+1/$4\cdot$need 上逐点验证 `bound ≤ ε ⟺ rows ≥ need`）。这样 `feedback_gate(frame_error_bound=rotation_error_bound(est, rows=探针数))` 就把"证书 + 探针数"直接接到闭环门，不必手填 ε。`test_frame_estimator` 10/10（新增反向估计的互逆与单调性/零残差）。

**容量不是瓶颈（v97，2026-12-16，只读；[报告](../experiments/2026-12-16_g2-mlp-subspace-v97/README.md)）。** 在 v93 的 token 配对（98 304/32 768 对）上把线性岭桥换成 2 层 MLP（256→256→256 ReLU）：留出残差 **.3436（ridge）→ .3369/.3407（MLP）**，只降 1–2%；朴素共享编码器（双线性 / 2 层到 64 维 + MSE + 方差地板）分别塌缩到 `rank`=9 / `rank`=2（残差 1.10 / .86），属优化失败、不构成"学习型共享子空间不可行"的证据。含义：(1) 剩余 .34 的残差来自**数据/配对本身**（caption 只描述部分图像、patch 与 token 粒度不匹配），不是线性容量；(2) 即使换 MLP，残差仍 ≫ 帧门 `.05`——"能预测"与"能认证帧"差一个量级，v93/v97 两次独立实现一致；(3) 学习型共享子空间需要 VICReg/白化/对比损失，留作下一步。

**VICReg 共享空间仍过不了帧门（v98，2026-12-16，只读；[报告](../experiments/2026-12-16_g2-vicreg-subspace-v98/README.md)）。** 按 VICReg 加协方差项重做（对齐 MSE + $\lambda_v$=5 方差 + $\lambda_c$=0.5 协方差，20 epochs）：共享维 64 时有效秩 64/64、`min_std`=.57（塌缩修好），但对齐残差 **.484**；共享维 256 时秩 209/256、残差 **.416**——两者都**差于**直接预测的 .337–.344，帧残差 .465/.391 ≫ .05、`cond` 26/16.7，`frame_ok=False`；白化残差 1.55（再次印证"白化只修协方差、不修相关性"）。⇒ 把两模态压进同一空间并约束分布会让"对齐"更难；v93/v97/v98 三次独立实现一致，"能预测 .34 / 能认证帧 .05"的鸿沟来自**数据/配对**，不是模型类。下一步要么换内容核验配对/数据，要么正式把 G2 帧链限定在合成与受控场景。

**没有实例对应（v99，2026-12-16，只读；[报告](../experiments/2026-12-16_g2-instance-pairing-v99/README.md)）。** 把 v93 的"样本内匹配 vs 随机"升级成**跨样本配对**（样本 $s$ 的 patch 配样本 $s+1$ 的最优 token）：帧残差 .5159（same）/.5163（cross）/.5638（random）train、.6095/.6183/.6519 test；岭桥 .3436（same）/.3505（cross）/.3988（random）。⇒ 跨样本几乎不比同一样本差（岭桥差 .0069），只有随机配对才明显退化（+16%）⇒ 这批 token 特征里**可线性预测的是样本无关的共享语义，实例级对应贡献接近 0**。G2 的"配对共享同一帧"前提在这批特征上**数据层面不成立**，与估计器/投影/容量/正则化无关；v90–v99 的真实数据线到此闭合。

**边界。** 线性满秩、正交前端、合成数据；不覆盖非线性主干的秩塌缩、真实特征的非正交性、适配器容量不足、退役后的探针预算（v59/v60）与任何训练收益；v90–v93 已用真实特征确认这条边界（原始 `final_mean` 被生产门整体拒绝；CCA/岭桥/换层/token 配对都不能恢复可认证的帧）；状态仍只在 toy / 只读探针 / 计划层，**未接前向**。


<a id="sec-2.2.124.6"></a>
#### 2.2.124.6 行级残差门控在真实特征上：检出、代价与阈值标定（DEV；真实特征只读，v120；未接前向）

**问题。** G3 的可靠性门控证据此前全部来自合成 toy（v6/v7 的残差门控、v15/v17/v18 的阈值与漂移、v43–v45 的 leak/cost 与 per-edge κ）。真实特征上"逐行残差能不能查出坏行、掩掉以后代价多大、阈值跨任务/跨强度能不能搬"从未测过。

**设置（v120）。** 把 fit 行对半切成**拟合半 / 标定半**（不用拟合行标定自己的残差）；拟合半上拟合去共模岭映射 $A$（与 v112 的对应读出同口径），逐行分数 $s_i=1-\cos(Ax_i,y_i)$（对幅度不敏感——用 L2 残差时"混入别的行"会因幅度缩小而被判成更干净）；标定半上注入整行换图（gross swap），按 $\alpha$=.05 取干净分数的 .95 分位作阈值 $\tau$；eval 上注入不同族/强度，检索口径是 **gallery 用干净 $y$、query 用（可能被污染的）$x$ 经 $A$ 映射**（污染只在 query 侧，否则 gallery 同时被污染会让自匹配仍然成立）。

**结果（p0h / c541 两个 ckpt，20% 污染行，$\alpha$=.05）。**

| tap | 故障 | AUC | 漏报（在 $\tau$） | 误掩干净行 | top1 不掩 / 掩 / oracle |
|---|---|---:|---:|---:|---|
| student（d=256） | swap | .88 / .84 | .53 / .65 | .042 / .049 | .084/.096/.105（c541 .071/.080/.089） |
| student | blend .05–.2 | .50–.52 | .97 | .042 | .105/.110/.105（几乎没坏） |
| student | noise .05/.1 | .53/.58 | .97 | .042 | .101/.105/.105 |
| teacher（d=768） | swap | .96 / .96 | .20 / .20 | .040 / .040 | .367/.454/.459（c541 .364/.452/.455） |
| teacher | blend .05–.2 | .51–.54 | .94–.95 | .040 | .443–.449/.464–.468/.459 |
| teacher | noise .05/.1 | .52/.56 | .95 | .040 | .444–.449/.464–.467/.459 |

**判读。**

1. **整行换图（gross）可检出、掩掉后几乎恢复到 oracle**：teacher 掩后 .454 vs oracle .459（98%），student .096 vs .105（74%）。这是 v6/v7 的残差门控结论在真实特征上的第一次复核。
2. **在 $\alpha$=.05 的工作点上"可检出"≠"抓住了"**：student 漏报 .53–.65（AUC .88 但固定 5% 误掩预算只能抓住一半），teacher 漏报 .20；但被抓住的正是最伤排序的行，所以 top1 仍恢复大半。
3. **轻度故障（混入 ≤20%、噪声 ≤10%）对行残差几乎不可见（AUC ≈ .5）**：此时无所谓"掩不掩"，因为没什么可恢复的——与 v22 的"小故障 no_gate 最优"一致，现在有真实数据支撑。
4. **阈值按任务标定**：$\alpha$ 标定出的 $\tau$ 在 eval 上的误掩率 .040–.049（目标 .05）；teacher 的 $\tau$ 在两个 ckpt 上几乎相同（.891/.891），student 差约 7%（1.03/1.10）⇒ 阈值是**任务相关**的量，必须逐任务在干净标定集上取分位，不能搬绝对值（v15/v17/v24 反复留的 per-task calibration 边界）。
5. **选择性偏差必须报告**：在干净数据上按分数掩码会把 kept top1 从 .1055 抬到 .1098（分数与逐行难度相关），所以"掩 vs 不掩"只能对 oracle 掩比，不能对干净基线比。

**边界。** 行级、线性读出、单 dataset、两个 ckpt、只测内容故障（帧故障需要另一套口径，见 v53/v55）；$A$ 用拟合半 2048 对（v116 的 8d 预算只到 ~80% 平台）；未覆盖非线性读出与 token 级门控；"$\tau$ 跨任务差 7%"只是两点之差，不构成标度律。


<a id="sec-2.2.124.7"></a>
#### 2.2.124.7 帧故障的行级门控：检出、分诊与补救阶梯（DEV；真实特征只读，v121；未接前向）

**问题。** v120 的门控证据只覆盖**内容故障**（整行换图、混入、加噪）。部署里还有另一类：这一行的图像特征来自**另一个帧**（共享权重更新后旧侧未重认证、特征缓存过期、两侧不同步）——内容没错，坐标系错了。需要回答：(1) 内容-标定的同一个分数能不能抓住帧故障、代价多大；(2) 同一分数能不能**分诊**两类故障（补救方式完全不同：帧故障要重定帧，内容故障要掩行）；(3) 掩行能救回多少，正确的补救阶梯是什么。

**设置（v121）。** 用两个 ckpt（p0h init / c541 同 init + 100 步）的**同图同序** eval 特征构造帧故障：部分行（只在 query 侧）的 $x$ 换成另一 ckpt 的同一行 $x_B$，$y$ 保持基线帧——等价于"该行图像特征来自另一帧"。其余口径与 v120 逐位一致：fit 行对半切拟合/标定、去共模岭 $A$、$s_i=1-\cos(Ax_i,y_i)$、标定半 swap 的 .95 分位作 $\tau$（$\alpha$=.05）、gallery 用干净 $y$、query 用污染 $x$。分诊统计全部可**无标签**计算：flag 率、残差方向相干性 $\mathrm{align}=\lVert\sum_i r_i\rVert/\sum_i\lVert r_i\rVert$（$r_i=Ax_i-y_i$，各向同性 $\approx1/\sqrt n$）、首奇异方向能量占比；全批与"分数最高 20% 行"各算一次。

**结果（student $d$=256；p0h / c541 两个方向）。**

| 臂（20% 坏行） | AUC | 漏报 | 误掩 | flag 率 | top1 不掩/掩/oracle |
|---|---:|---:|---:|---:|---|
| 干净 | – | – | .039/.046 | .039/.046 | .1055/.1098/–、.0918/.0962/– |
| swap（内容） | .877/.832 | .551/.698 | .042/.049 | .123/.100 | .0850/.0969/.1050、.0713/.0792/.0891 |
| blend ≤20% / noise ≤10% | .50–.56 | .93–.98 | .04–.05 | .039–.049 | 与干净持平 |
| 帧 10% | .848/.750 | .814/.912 | .040/.047 | .055/.051 | .0898/.0950/.0998、.0781/.0823/.0846 |
| **帧 20%** | .837/.766 | **.815/.893** | .042/.049 | .070/.061 | .0811/.0872/.1001、.0674/.0717/.0818 |
| 帧 50% | .832/.762 | .811/.891 | .045/.053 | .117/.081 | .0459/.0520/.0859、.0420/.0457/.0742 |
| 帧 100%（全局） | – | .805/.876 | .000 | .195/.124 | **.0049**/.0061/–、**.0078**/.0089/– |

teacher 塔（$d$=768）是**负控**：两 ckpt 的 `image_pool` 只差 .66%（冻结塔），所有帧故障臂 AUC .49–.54、flag 率 .043 = 干净、top1 .446–.449（干净 .446/.449）⇒ 分数不是对"另一个 ckpt"这一事实反应，而是对真实帧变化反应；同一 tap 的 swap 仍 AUC .954、掩后 .444 vs oracle .459。

**分诊：分数水平不行，残差方向可以。**

| 统计 | 干净 | swap | blend/noise | 帧 10% | 帧 20% | 帧 50% | 帧 100% |
|---|---:|---:|---:|---:|---:|---:|---:|
| 坏行 $\mathrm{align}$（p0h/c541） | – | .095/.092 | .089–.098 | .790/.834 | .782/.832 | .783/.833 | .779/.831 |
| 坏行首方向能量占比 | – | .128/.197 | .13–.15 | .626/.699 | .615/.696 | .616/.697 | .611/.694 |
| 全批 $\mathrm{align}$ | .044/.047 | .044/.046 | .043–.045 | .086/.106 | .159/.183 | .391/.425 | .779/.831 |
| 最高 20% 行 $\mathrm{align}$ | .129/.101 | .083/.079 | .08–.14 | .251/.215 | .405/.348 | .635/.606 | .791/.833 |

混合臂（10% 帧 + 10% 内容，同 20% 总污染）：帧行分数中位 **.920/.927**、内容行 **.987/.962**；在**已 flag 的坏行**里按分数分类帧 vs 内容的 AUC 只有 **.308/.167**——帧行系统性更低（多数落在 $\tau$ 以下），所以"分数越高=越坏"的直觉在两类故障混合时是错的。但坏行残差方向给出干净分离：帧故障几乎共线（align .78–.83、首方向 .61–.70），内容故障接近各向同性（align .09、首方向 .13–.20），且该分离不随故障比例变化（10%→100% 几乎不变）。全批 align 因此可作**无标签系统性故障监视**：.044（干净）→ .086/.159/.391/.779（10/20/50/100% 帧行），近似线性于故障比例，而内容故障完全不移动它（.044）。

**补救阶梯（student；teacher 无帧差，三档都 .447–.449）。**

| 措施 | p0h 基→c541 供体 | c541 基→p0h 供体 |
|---|---:|---:|
| 陈旧 $A$ + 源均值居中（"缓存过期"） | **.0020** | **.0059** |
| 只把供体对按自己的均值重居中（$d$ 个数） | .0479（45%） | .0332（36%） |
| 在供体帧同一拟合半上重拟合（重认证） | .0918（87%） | .1055（115%） |
| 基线干净 top1 | .1055 | .0918 |

掩行对帧故障是**错药**：20% 帧故障时掩码只补回 30–32% 的差距（.0811→.0872，oracle .1001；c541 .0674→.0717，oracle .0818）；全局帧故障时 80% 行仍带同一个帧误差，top1 停在 .006（干净 .1055）。批均值重定心把全局帧故障从 .0049 拉到 .0449（干净的 43%），同时把坏行 align 从 .782 压到 .709、全批 .159→.081 ⇒ 帧故障的**共线部分正是均值失配**（v119 的尺度 .78、帧距离 .30 是剩余部分），但只重居中仍值 >50% 的检索损失。全量拟合行（4096）的跨 ckpt 迁移与 §2.2.124.5 的 v118 表逐位对齐：in-A/in-B **.125/.113**、cross 源均值居中 **.0029**、目标均值居中 **.0752**（反方向 .113/.125、.0117、.0459，方向一致）。

**判读。**

1. **帧故障不是内容故障的"更强版本"，而是另一类**：全局帧故障把 top1 打到干净的 5–9%（.0049/.1055、.0078/.0918），但行分数中位只从 .658 升到 .913（0–2 标度），$\tau$ 处只 flag 19.5%/12.4% ⇒ v120 的内容标定门基本抓不住帧故障（20% 行时漏报 .82–.89，比 swap 的 .55–.70 更差）。
2. **同一分数不能按水平分诊，但残差方向可以**：内容故障各行独立（align ≈ 各向同性），帧故障各行共享同一方向（align .78–.83）。这把"分诊"从阈值问题变成**残差几何**问题，且无需标签——但统计量只对"系统性、均值主导"的帧故障灵敏，纯旋转型帧故障（重定心后 align .05）会漏。
3. **补救顺序固定：掩行 < 重居中 < 重认证**。掩行只在稀疏内容故障上正确；帧故障是系统性的，必须按 §2.2.124.2 的帧身份/重认证路径处理，v111 的硬门（帧身份不一致即拒）因此仍然正确。
4. **负控说明因果**：冻结塔（漂移 .66%）的帧故障臂全空且无误报 ⇒ 上述统计测的是真实帧变化，不是"ckpt 不同"本身。

**边界。** 只有 student tap 有真实漂移（teacher 塔冻结，只能当负控）；100 步、单 dataset、mean-pool、线性去共模读出。帧故障是**单侧**替换（$x$ 换帧、$y$ 留基线）= 陈旧缓存/未重认证场景；自洽新帧对由 `donor_pair` 臂覆盖（源均值居中都塌到 chance，与 v118 一致）。分诊统计依赖线性残差 $r=Ax-y$，非线性读出、token 级、多故障并发未测；$\mathrm{align}$ 的零分布依赖 $n$ 与残差各向同性程度，本文只报相对干净基线的倍数，不给绝对阈值。未接前向、不改默认。


<a id="sec-2.2.124.8"></a>
#### 2.2.124.8 帧故障的分诊：一次全局仿射校正能否解释坏行（DEV；真实特征只读，v122；未接前向）

**问题。** v121 的残差方向相干性只对**均值主导**的帧故障灵敏：把供体对按自己的均值重居中后坏行 $\mathrm{align}$ 掉到 .05，而 top1 仍只有干净的 43%。纯旋转型帧故障（坐标系转了、原点没动）需要一个不依赖均值失配的分诊统计，并且要回答"没有标签能不能执行"。

**判据。** 帧故障是**系统性**的：存在**一个**全局仿射映射 $C$ 同时解释整批坏行（所有行共享同一个 $M,\delta$）；内容故障是**逐行独立**的，没有任何单个 $C$ 能同时修好。于是坏行一半拟合 $C$（岭 + 内层留出选 $\lambda$、带截距），在**另一半坏行**上量残差下降 $\mathrm{red}=1-\lVert xC-y\rVert/\lVert xA-y\rVert$；同一 $C$ 在干净行上的 red 作对照；零假设由 `clean` 臂（整批干净、同样两折）给出。另测**无标签两步**：全批拟合 $C_0$ → 取残差最大的 $k$ 行（$k$=假设故障行数）→ 只用这 $k$ 行重拟合 $C_1$，在**另一半批的坏行**上评估。故障族：`frame`（换另一 ckpt 同一行，含均值失配）、`rot`（去均值后右乘随机正交阵，**纯旋转**）、`swap`（整行换图）。

**结果（student $d$=256；p0h / c541 两个方向）。**

| 臂 | n_bad | `align` | oracle red（full/pca32） | 干净行 red | 无标签 red（full/pca32） | top1_bad 基线→估计 |
|---|---:|---:|---|---:|---|---|
| frame 20% | 205 | .78/.83 | **.381/.386** 与 **.530/.537** | −.028/−.019 | .316/.362 与 .448/.508 | .005→.010 与 .010→.020 |
| frame 50% | 512 | .78/.83 | .400/.394 与 .548/.547 | −.008/−.009 | .391/.389 与 .536/.545 | .006→.020 与 .010→.023 |
| frame 100% | 1024 | .78/.83 | .404/.393 与 .550/.543 | – | .402/.392 与 .547/.542 | .005→.031 与 .008→.028 |
| **rot 20%** | 205 | **.07** | **.648/.666** 与 **.609/.634** | −.086/−.089 | .600/.651 与 .565/.619 | .000→.015 与 .000→.010（**真值 .127/.132**） |
| rot 100% | 1024 | .06 | .671/.667 与 .644/.639 | – | .668/.665 与 .641/.637 | .001→.037 与 .000→.036（真值 .105/.092） |
| swap 20% | 205 | .07 | .000/.083 与 −.018/.082 | −.109/−.116 | −.083/.047 与 −.122/.034 | .000→.000（两侧） |
| swap 100% | 1024 | .04 | .083/.102 与 .077/.100 | – | .082/.101 与 .079/.101 | .002→.002 |
| **clean（零假设）** | 1024 | .04 | **−.004/−.010** 与 −.006/−.010 | – | −.015/−.020 与 −.017/−.020 | .105→.037 与 .092→.036 |

**判读。**

1. **分诊成立且覆盖旋转（v123 限定：仅 `red` 口径，见下）**：坏行 red 为 frame .38–.55、rot .61–.67、内容 ≤.11、零假设 ≈0（student）；v121 漏掉的纯旋转（$\mathrm{align}$ .05–.07）在这里是**最高**的一档。PCA-32 秩受限几乎不掉（rot .666/.667），说明可解释分量集中在低维子空间。
2. ~~**无标签两步够用**：回收 oracle 的 83–98%~~ **（v123 撤回）**：该数由 `red` 口径得到，而 `red` 被岭收缩与基线坏度主导；改用尺度无关归位比后，两步增益 $g_{\rm unsup}$ 在所有 $f<100\%$ 上为**负**（−.03…−.47）⇒ 无标签选择不可用，详见 §2.2.124.9。
3. **零假设按 tap 变**：teacher（$d$=768、$A$ 只用 2048 行、读出本身样本受限）的 clean 臂 red 是 **+.105**，其 frame 臂同值（塔冻结、无帧差），rot .69–.72、swap .10–.22 ⇒ 统计量必须按**同一 tap 的干净批**标定，绝对阈值会把 teacher 上的内容故障（.16–.22）误读成系统性。
4. **诊断 ≠ 补救**：`rot` 有真值校正 $C=QA$，真值下坏行 top1 回到 .105–.132（干净 .092–.105；teacher .691→.444–.457）；而**估出来**的 $C$ 残差下降已与真值差 ≤3 个点（.648–.723 vs .645–.691），留出 top1 却只有 **.015–.037**（teacher .281）。残差下降不是排序恢复的代理（同 v68/v112），所以这个检验只能当诊断；修复仍走 v121 的**配对探针重认证**（.092/.1055）。
5. **方向不对称**：同一 20% 帧故障 p0h→c541 只被解释 .381、c541→p0h 被解释 .530，与 v119 的两向漂移幅度不对称一致。

**v123 修正（本节结论的适用范围）。** `red` 有两处混淆：(a) **收缩**——纯旋转 2% 时用**随机 10 行**拟合的映射 red 已达 .637，而真值校正 $C=QA$ 是 .668（`red_true` 在所有 $f$ 上恒定 .668、`red_rand`=.53–.65），即 red 的 95% 可由"预测零"复制；(b) **插值**——$n_{\rm fit}\lesssim d$ 时仿射映射近似插值，逐行残差不具排序意义（$h$=256 时旋转行残差排在最**小**的 4 行里）。改用尺度无关归位比 $\rho=\mathrm{mean}\lVert x_{\rm bad}C-y_{\rm bad}\rVert/r_{\rm ref}$ 后：未校正的 $\rho_A$ 是 rot **3.01**、frame **1.72**、swap **1.18** ⇒ 原来的家族排序主要度量**基线坏度**；真值校正标定 $\rho_{\rm true}$=1.002–1.009；有标签的配对增益（oracle vs 同 $k$ 随机行）才是存活信号：frame **+.12…+.28**、swap ≈0，旋转要 $f\ge20\%$ 才 +.07。本节表格保留为 `red` 口径的原始记录，**不得**再当作"归位/可解释性"证据；完整工作特性见 §2.2.124.9。

**边界。** 只有 student tap 有真实帧漂移（teacher 塔冻结，只能当零假设/边界）；`rot` 是**合成**故障（真实特征上右乘随机正交阵），用来补"纯旋转"这一格，`frame` 才是真实 ckpt 漂移。20% 故障时每折只有 ~100 行（$<d$=256），结果依赖岭与低秩先验，不能读成"任意 $n$ 都可行"。未扫 <20% 与多类故障并发；未接前向、不改默认。


<a id="sec-2.2.124.9"></a>
#### 2.2.124.9 分诊统计的工作特性：收缩/插值混淆、归位比与功效边界（DEV；真实特征只读，v123；未接前向）

**问题。** §2.2.124.8 的 `red` 只有两个点、没有零分布，也没回答"故障行少到多少就测不出来"。更根本的是：岭映射在小拟合集上会**收缩**，而帧错位让基线预测 $\lVert xA-y\rVert$ 本来就偏大——"预测零"就能让 red 变正。

**两个混淆（实测）。** (a) **收缩**：纯旋转 2% 时，用**随机 10 行**拟合的映射 red 已达 **.637**，真值 $C=QA$ 是 .668（`red_true` 在所有 $f$ 上恒定 .668、`red_rand`=.53–.65）⇒ red 的 95% 可由"预测零"拿到，与"解释故障"无关。(b) **插值**：$n_{\rm fit}=d$ 时仿射映射近似插值，逐行残差失去排序意义——v123 初版在 $h$=256 上，旋转行残差排在最**小**的 4 行（rank 252–255/256），"取最差 $k$ 行"退化为随机。

**归位比。** 以干净行残差水平 $r_{\rm ref}=\mathrm{mean}\lVert xA-y\rVert$ 为分母，$\rho=\mathrm{mean}\lVert x_{\rm bad}C-y_{\rm bad}\rVert/r_{\rm ref}$：$\rho\approx1$ ⇒ 校正把坏行带回干净水平，收缩只会让 $\rho$ 变大。真值校正标定 $\rho_{\rm true}$=**1.002–1.009**。**但结构性事实**：student $r_{\rm ref}$=4.047 vs $\lVert y\rVert$=4.259、teacher 11.708 vs 11.574 ⇒ **干净残差 ≈ 目标范数**（线性读出在 L2 上几乎不解释目标，与 v90–v99 一致），"预测零"就落在干净水平，故 $\rho$ 只能度量"坏行比干净水平高多少"。

**结果（student $d$=256；$n_{\rm batch}$=1024、$h$=512、60 draws、$r_{\rm ref}$=4.047）。**

| 臂 | $k$ | $\rho_A$ | $\rho_{\rm oracle}$ | $\rho_{\rm rand}$ | $\rho_{\rm true}$ | $g$=rand−oracle | $g_{\rm unsup}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| frame 2% | 10 | 1.723 | 1.209 | 1.351 | – | **+.142** | −.326 |
| frame 5% | 26 | 1.716 | 1.264 | 1.549 | – | **+.284** | −.467 |
| frame 10% | 51 | 1.720 | 1.291 | 1.461 | – | **+.170** | −.339 |
| frame 20% | 102 | 1.719 | 1.207 | 1.325 | – | **+.118** | −.197 |
| frame 50% | 256 | 1.719 | 1.081 | 1.101 | – | +.020 | −.026 |
| rot 2% | 10 | 3.015 | 1.211 | 1.099 | 1.003 | **−.113** | −.086 |
| rot 5% | 26 | 3.021 | 1.329 | 1.194 | 1.006 | **−.135** | −.151 |
| rot 10% | 51 | 3.016 | 1.430 | 1.336 | 1.009 | **−.094** | −.234 |
| rot 20% | 102 | 3.013 | 1.365 | 1.436 | 1.006 | +.071 | −.328 |
| rot 50% | 256 | 3.013 | 1.142 | 1.218 | 1.006 | +.076 | −.053 |
| swap 2–50% | 10–256 | 1.18 | 1.23–1.52 | 1.22–1.51 | – | **−.01…+.008** | −.19…−.03 |
| swap 100% | 512 | 1.180 | 1.142 | 1.142 | – | .000 | .000 |

零分布（干净行同流程）：$\rho$ 1.12–1.42（随 $k$ 变）、增益 95 分位 −.24…+.22。teacher 对照（$d$=768、$r_{\rm ref}$=11.708）：$\rho_{\rm oracle}\approx\rho_{\rm rand}$、$g\approx0$（含旋转），因为干净残差已 ≈ 目标范数，$\rho$ 无法分辨任何故障；真值 $\rho_{\rm true}$=1.002–1.008。

**判读。**

1. **`red` 的家族排序（rot .65 > frame .40 > swap .08）主要由基线坏度决定**：未校正的 $\rho_A$ 是 rot 3.01、frame 1.72、swap 1.18；§2.2.124.8 的表格只能当 `red` 口径的原始记录。
2. **无标签两步不成立**：$g_{\rm unsup}$ 在所有 $f<100\%$ 上为负（−.03…−.47）⇒ "回收 83–98%"是收缩伪迹，已撤回。teacher 上 $g_{\rm unsup}$ 甚至为正（+.02…+.11，因其 swap 行残差可排序），说明该行为依 tap 而变、不可移植。
3. **有标签的配对增益是唯一存活信号**：$g$ 在 frame 为 **+.12…+.28**、swap ≈**0**（−.01…+.008）；旋转要 $f\ge20\%$ 才转正（+.07），2–10% 为负（10–50 行估不出 256 维旋转）。
4. **显著性 ≠ 效应量**：swap 在 20%/50% 的"检出率"达 .82/1.00，只因零分布增益极窄；应按效应量（frame ≥.1 vs swap ≈0）判断。
5. **功效边界**：frame 在 2–10% 的检出率仅 .33–.53；旋转 <20% 无正增益；$f$=50–100% 时 $\rho$ 的特异性塌陷（内容故障也落进宽零带）。可用区间只有 **$f\approx$20–50% 且已知坏行集合**。

**操作含义。** 残差幅值类统计（red、$\rho$）**不能**作为帧故障分诊的通用判据；无标签分诊仍只有 v121 的**残差方向共线**（且只覆盖均值失配型）；若有**帧库 + 配对探针**，改用 §2.2.124.10 的逐行帧识别与读出路由。有已知坏行集合时可用 $g$ 在 $f\gtrsim20\%$ 区分系统性与逐行故障，但旋转只有 +.07。部署动作不变：帧故障 → v121 重认证阶梯，内容故障 → 掩行；**不得**用本统计自动触发重认证。

**边界。** 单 dataset、两个 tap（teacher 仅对照且其 $r_{\rm ref}\approx\lVert y\rVert$ 使统计退化）、线性去共模读出；`rot` 为合成故障；批大小固定 1024，$h\lesssim d$ 会进插值区；$\rho$ 的分母用同批干净行（部署须由标定批估同一标量，跨批漂移未测）；未接前向、不改默认。


<a id="sec-2.2.124.10"></a>
#### 2.2.124.10 有帧库时的逐行帧识别与读出路由（DEV；真实特征只读，v124；未接前向）

**问题。** §2.2.124.9 否定了残差幅值类分诊。但部署里帧不是未知的：系统知道有哪些编码器版本（帧库），重认证时也能让**同一批探针图过两帧**得到两套读出。问题于是从"检测异常"变成**帧识别**：给定一行 $(x,y)$ 与帧库，它的 $x$ 来自哪一帧？

**方法。** $A_{\rm same}$=基线帧图像特征→基线文本空间；$A_{\rm cross}$=**供体帧**图像特征→**基线**文本空间（用同一批 fit 行的配对探针拟，v83–v85 的适配器前提）。逐行分数 $s_f=1-\cos(xA_f,y)$，判帧 $m=s_{\rm same}-s_{\rm cross}>0$ ⇒ 该行 $x$ 来自供体帧；按判帧结果**路由读出**（判 cross 用 $A_{\rm cross}$），阈值取干净行 $m$ 的 95 分位。两个读出都是带截距仿射（吸收两帧各自的均值，不做隐式选边），fit/eval 零重叠。

**结果（student $d$=256；p0h 基/c541 供体 与反方向）。**

| 臂 | AUC($m$) | 召回@5% | 干净误判@5% | top1 不路由→路由@5%/oracle | 干净 top1 |
|---|---|---:|---:|---|---:|
| frame 10% | .940/.941 | .725/.667 | .052/.051 | .0908→.0996/.0977；.0850→.0977/.0938 | .0977/.0957 |
| frame 20% | .943/.943 | .746/.683 | .053/.045 | .0850→**.1035**/.0967；.0752→.0918/.0918 | |
| frame 50% | .949/.936 | .779/.637 | .061/.043 | .0557→**.1045**/.0967；.0518→.0918/.0928 | |
| frame 100% | – | .780/.630 | – | **.0186→.1074**/.0957；**.0166→.0879**/.0908 | |
| swap 20%（内容） | .749/.800 | .278/.307（误判为帧） | .053/.045 | .0791→.0801；.0762→.0771（路由不救内容） | |

teacher（$d$=768，两 ckpt 的 `image_pool` 只差 .66%）是**负控**：干净行误判 **.485/.516**（掷硬币）、阈值 +.004、AUC .49–.51，5% 工作点"召回" .039–.055 ≈ 误判率 ⇒ **无法识别**；但 top1 在不路由/路由/真值路由下都是 .453–.458，因为两个读出几乎相同，**不识别也无害**。

**判读。**

1. **有帧库时逐行帧识别成立**：AUC **.94–.95**、5% 虚警下召回 **.63–.78**，两方向一致；识别功率随帧差（v119 的旋转距离 .30 vs teacher 的 .014）。
2. **路由能完全补回检索**：全局帧故障 top1 **.0186/.0166→.1074/.0879**（干净 .0977/.0957），20% 部分故障 .0850/.0752→.1035/.0918 ⇒ 这就是 v111 `private_until_frame` 的可执行语义：**按行换读出**，不掩行、不全局重拟合。
3. **内容故障会被部分误判成帧故障**（5% 工作点 .278/.307；无阈值 .429/.580，AUC .749/.800），因为换图也让 $m$ 偏移；但**误判代价低**——把内容行路由到 $A_{\rm cross}$ 后 bad-row top1 仍 .0049/.0098（不路由同值），不制造新的检索错误。故判帧只能当**路由依据**，不能当"这是帧故障"的结论；要下结论还需"路由后残差/排序确实改善"的二段验证（下一步）。
4. **帧差≈0 时识别退化但无害**：teacher 上两帧几乎相同，判帧是掷硬币，而两个读出等价，路由与不路由 top1 相同。
5. **覆盖场景是"陈旧图像缓存"**（$x$ 旧帧、$y$ 当前帧文本）；两侧同时换帧（整塔更新）由 v118 的跨 ckpt 迁移覆盖，不在本臂。

**协议含义。** 帧库里每个注册帧需要两条读出（本帧→本帧文本空间、本帧→基线文本空间），都用配对探针拟；运行时只多一次矩阵乘 + 一次余弦比较，判帧结果写入该行的 `frame_version` 后路由即可；阈值必须按干净批的 margin 分位标定（5% 工作点），不能搬绝对值。

**边界。** 只有 student 有真实帧差（teacher 塔冻结，只能当"帧差≈0"负控）；100 步、单 dataset、单 ckpt 对、mean-pool、线性仿射读出；内容故障误判率偏高（.28–.31 @5%）且未做二段验证；未接前向、不改默认。


<a id="sec-2.2.124.11"></a>
#### 2.2.124.11 帧识别的二段验证：路由后是否归位（DEV；真实特征只读，v125；未接前向）

**问题。** §2.2.124.10 的逐行判帧在 5% 虚警下有 .28–.31 的内容故障行被判成帧故障。误判不制造检索错误，但会让"这是帧故障"的结论错、触发错误的重认证。

**二段验证。** 真帧故障行在 $A_{\rm cross}$ 下应**归位**（像供体帧的干净行），内容故障行换图后没有单帧读出能救。故：一段 $m>\tau_m$（$\tau_m$=基线标定行 $m$ 的 95 分位）；二段 $s_{\rm cross}\le\tau_{\rm cross}$（$\tau_{\rm cross}$=**供体帧标定行**在 $A_{\rm cross}$ 下的分位）；两段都过才判帧故障并路由，否则判内容故障。阈值只用 fit 的标定半。另测替代二段（rank-gain：路由后该行 $y$ 的名次改善量）。

**结果（student $d$=256；p0h 基/c541 供体与反方向）。**

| 臂 | 一段通过 | 二段(q95) | 二段(q90) | 干净误判 一段/二段(q90) | top1 不路由→一段→二段 |
|---|---|---:|---:|---|---|
| frame 20% | .693/.644 | .688/.639 | .678/.620 | .042/.026 | .0850→.1035→.1035；.0752→.0918→.0918 |
| frame 100% | .738/.576 | .729/.568 | – | – | .0186→.1074→.1074；.0166→.0879→.0879 |
| swap 20%（内容） | .210/.263 | .141/.234 | **.078/.166** | .042/.026 | .0791→.0801→.0801（路由不救内容） |

$\tau_{\rm cross}$ 扫描（帧20% 通过 / 内容20% 误判 / 干净误判）：q50 **.454/.405 / .005/.005 / .005/.001**；q75 .595/.566 / .044/.049 / .022/.009；q90 **.678/.620 / .078/.166 / .032/.026**；q95 .688/.639 / .141/.234 / .038/.034；q99 .693/.644 / .210/.263 / .040/.039。混合臂（10% 帧+10% 内容）一段 .716/.265 → 二段 .696/.176（p0h）、.627/.206 → .618/.167（c541）；一段已 flag 的坏行上 $s_{\rm cross}$ 对帧/内容的分类 AUC **.930/.969**。teacher 负控（帧差 .66%）一段 2–6% = 干净水平，任何 $\tau_{\rm cross}$ 都不产生信号。

**判读。**

1. **二段在 q95 上几乎免费**：帧行通过 .987–1.00、top1 与一段相同；内容误判 .210→.141、.263→.234。
2. **阈值是显式权衡旋钮**：移到 q90 内容误判再降到 **.078/.166**，帧召回只掉 1–2 pp（.678/.620）；q75 更严（.044/.049）但要付 6–8 pp 召回。**没有同时高召回+近零误判的阈值**。
3. **信息在分数里、瓶颈在校准**：已 flag 坏行上 $s_{\rm cross}$ 的 AUC .930/.969 说明帧/内容可分，但 $\tau_{\rm cross}$ 只能从供体干净行取分位，没有内容故障标定集 ⇒ 无标签选不到最优点；应报告整条曲线按代价选点。
4. **rank-gain 二段失败并撤回**：干净行名次改善量重尾（p95 **313/511**、均值 −264/−304），帧行仅 +160…+201 ⇒ 阈值拒掉 71–95% 的帧行（bothb .049–.088、top1 .031–.093）；c541 上帧（.061–.088）与内容（.078）重叠甚至反序。
5. **teacher 负控**：帧差≈0 时一段本身无功率（2–6%），二段不制造假信号。

**协议含义。** 二段需要一份**供体帧标定批**（与 v124 的跨帧读出同一份数据）；默认取 $\tau_{\rm cross}$=q90（内容误判 .08–.17、帧召回 .62–.68），更怕误重认证就取 q75。判帧仍只作**路由依据**；"帧故障"结论必须附"路由后归位"，否则按内容故障处理；不得用 rank-gain。

**边界。** 只有 student 有帧差（teacher 仅负控）；100 步、单 ckpt 对、单 dataset、线性仿射读出；二段只有"供体干净"一个标定集；曲线是两点数据集的观测、不是标度律；混合臂 AUC 只对 10%+10% 成立；未接前向、不改默认。


<a id="sec-2.2.124.12"></a>
#### 2.2.124.12 二段阈值的无标签自校准：批次内 GMM-2 近似复现真值最优点（DEV；真实特征只读，v126；未接前向）

**问题。** §2.2.124.11 的二段验证把内容误判压到 .08–.17，但 $\tau_{\rm cross}$ 只能从**供体帧干净行**取分位，没有"内容故障标定集"，选不到最优点。本轮检验两条**无标签**自校准：在一段已 flag 的行上对 $s_{\rm cross}$ 做 Otsu 一维两类分割 / GMM-2（两成分一维高斯、共享方差、分位数初始化）。

**结果（student $d$=256；p0h / c541）。** 混合批（10% 帧+10% 内容）：

| 阈值来源 | p0h 帧通过/内容误判 | c541 帧通过/内容误判 |
|---|---|---|
| Otsu | .549/.020 | .441/.000 |
| **GMM-2** | **.657/.049** | **.471/.000** |
| q90（供体分位） | .696/.108 | .618/.127 |
| q95 | .696/.176 | .618/.167 |
| 真值最优（上界） | .667/.049 | .559/.000 |

齐次批（自校准的失效模式）：frame20 GMM 通过 **.488/.507**（q90 参照 .678/.620）、frame100 **.430/.420**（.718/.560）、swap20 **.073/.078**（.078/.166）、干净行被误判 **.029/.012**（q90 .030/.027）。双峰系数 BC 在所有臂都是 **.17–.20**（远低于 5/9），**不能**作信任门；阈值处直方图谷深在纯帧批 ≈**.99–1.00**（单峰无谷）、混合批 .29–.50，但干净批 p0h 也有 .375 ⇒ 谷深只能提示"纯帧批没有第二峰"，不能单独裁决。

**判读。**

1. **GMM-2 在混合批上几乎复现真值最优点**：p0h .657/.049 vs 上界 .667/.049；c541 .471/.000 vs .559/.000（84% 召回、零内容误判）⇒ v125 的校准瓶颈基本解除，且不需要内容故障标定集。
2. **相对固定 q90 是明确改进**：q90 召回更高（.696/.618）但内容误判 .108/.127；GMM-2 把内容误判减半或清零，代价 4–15 pp 召回。
3. **齐次批上自校准"造边界"但方向安全**：纯帧批只通过 .43–.51（少判），干净批仅 1.2–2.9% 被误判；不会把内容行大批量误判成帧。
4. **Otsu 一致偏保守**（.44–.55），在单峰/重尾上切低尾；GMM-2 更接近上界。
5. **没有可靠的无标签信任门**（BC 无信息、谷深只对纯帧有效），所以自校准应作**默认策略**而非"先判断再决定"。
6. **teacher 负控**：一段只 flag 6–51 行、自校准无样本，不产生信号（帧差 .66%）。

**协议含义。** 二段阈值默认用 GMM-2 在"一段已 flag 的行"上自校准；纯帧批会少判，若业务要求高召回可对"谷深≈1"的批回退 q90；干净批的 1.2–2.9% 误判只影响 `frame_version` 标记，不影响路由后 top1（§2.2.124.10）。

**边界。** 只有 student 有帧差（teacher 仅负控）；100 步、单 ckpt 对、单 dataset、线性仿射读出；混合批固定 10%+10%，其它比例/多类并发未测；GMM-2 用共享方差与分位数初始化，未扫其它初始化；未接前向、不改默认。


<a id="sec-2.2.124.13"></a>
#### 2.2.124.13 三档门控：批级 flag 率识别全局帧故障，二段只用于混合批（DEV；真实特征只读，v127；未接前向）

**问题。** §2.2.124.12 的二段自校准在混合批上接近真值最优，但**齐次纯帧批**上会少判（只通过 .43–.51，因为单峰分布没有第二峰）。该缺口可由**批级一段 flag 率** $f_1$ 直接补：全局帧故障时几乎所有行都过一段（$f_1\approx.74$），干净批只有 .04。

**三档。** (1) $f_1>\theta_{\rm high}=.5$（全局帧故障）：整批按一段判帧并路由，**跳过二段**；(2) $\theta_{\rm low}<f_1\le\theta_{\rm high}$（混合）：一段 + GMM-2 自校准二段；(3) $f_1\le\theta_{\rm low}=.1$（基本干净）：一段 + 二段。口径同 v125/v126。

**结果（student $d$=256；p0h / c541）。**

| 臂 | $f_1$ | 档位 | 帧行被路由 | top1 基线 → 三档 | 参照 仅一段 / GMM |
|---|---|---:|---:|---|---|
| clean | .039/.040 | clean_like | –（干净行误路由 .029/.012） | .0977/.0957 → **.0986/.0977** | 同 |
| frame 10% | .102/.097 | mixed/clean_like | .529/.490 | .0908/.0850 → **.0996/.0957** | 同 |
| frame 20% | .172/.160 | mixed | .571/.527 | .0850/.0752 → **.1035/.0918** | 同 |
| frame 50% | .391/.311 | mixed | .570/.484 | .0557/.0518 → **.1045/.0918** | 同 |
| **frame 100%** | **.738/.576** | **global** | **.738/.576** | .0186/.0166 → **.1074/.0879** | .1074/.0879；GMM 只 .1064/.0879 |
| swap 20% | .075/.084 | clean_like | 内容行被路由 .063/.083 | .0791/.0762 → 不变 | 同 |
| **swap 100%** | **.250/.268** | mixed（非全局） | 内容行被路由 .095/.126 | .0020/.0049 → 不变 | 同 |
| mixed 10+10 | .130/.117 | mixed | .657/.049、.461/.000 | .0723/.0703 → **.0840/.0781** | 同 |

teacher 负控（帧差 .66%）：所有臂 $f_1$=.039–.062 → clean_like、路由 2–5%、top1 不变。

**判读。**

1. **全局规则补回纯帧批召回**：frame100 的 $f_1$=.738/.576 > .5 ⇒ 跳过二段，top1 .1074/.0879（=仅一段），路由比例从 GMM 的 .43/.42 回到 .74/.58。
2. **全局内容批不会被误判成全局帧故障**：swap100 的 $f_1$=.250/.268 远低于 .5，仍走混合档、只路由 .095/.126 内容行，top1 不变。
3. **部分帧故障走混合档不损 top1**：frame10–50% 三档 top1 与仅一段相同 ⇒ top1 对"多路由那 12–20% 帧行"不敏感。
4. **干净批误路由 1.2–2.9%**，top1 略升（.0977→.0986，同 v120 的选择性偏差）。
5. **阈值余量不对称**：p0h frame100 余量 .238、c541 只有 .076（flag 率依赖漂移幅度，v119 两向不对称）；漂移更小时 $\theta_{\rm high}$ 需按 tap 下调，否则退回 GMM 的少判。

**协议含义。** 三档全部无标签：$f_1$ 判"是否全局"、GMM-2 判"混合批里哪些是帧行"、按判帧路由；不需要内容故障标定集、不需要逐批人工阈值。$\theta_{\rm high}$ 应按 tap 的干净 $f_1$ 与已知漂移幅度标定；若 $f_1$ 恰在 .5 附近（漂移很小），回退"仅一段"——此时帧差本身也小，§2.2.124.10 已证"不识别也无害"。

**边界。** 只有 student 有帧差（teacher 仅负控）；100 步、单 ckpt 对、单 dataset、线性仿射读出；全局内容只测 100% 一种强度，帧/内容各 50% 同批未测；$\theta_{\rm high}$ 只在两个漂移方向上观测；未接前向、不改默认。


<a id="sec-2.2.124.14"></a>
#### 2.2.124.14 θ_high 的漂移标定：半程漂移处触发，盲区本身无害（DEV；真实特征只读 + 合成轴，v128；未接前向）

**问题。** §2.2.124.13 的 $\theta_{\rm high}=.5$ 只有两个真实观测（frame100 的 $f_1$=.738/.576，余量 .238/.076）。真实小漂移点不可用：仓库只有 `c541_B_stream_s20_seed42_eval.pt`、**没有 fit 导出**（无法用配对探针拟 $A_{\rm cross}$），且其 `text_protocol='auto'` 与基线 `nomask` 不同、文本不可比。

**方法（合成轴，明确标注）。** 把两帧特征按 $x(\alpha)=(1-\alpha)x_{\rm base}+\alpha x_{\rm donor}$ 插值（fit/eval 同做）：$\alpha$=0 干净、$\alpha$=1 真实 100 步漂移。v119 已证真实漂移近似全局线性，故该路径与真实漂移同族；但**不是**真实 20 步 ckpt，只用于标定 $f_1$ 随漂移的增长。每个 $\alpha$ 用 `estimate_relative_frame` 的残差作横轴。

**结果（student $d$=256，p0h→c541）。**

| $\alpha$ | 帧残差 | $f_1$（全批） | 档位 | $f_1$（20% 批） | 三档路由比例 | top1 基线→仅一段→三档 |
|---:|---:|---:|---|---:|---:|---|
| 0 | .000 | .000 | clean_like | .000 | .000 | .0977→.0977→.0977 |
| .10 | .045 | .002 | clean_like | .000 | .000 | .0947→.0947→.0947 |
| .25 | .116 | .196 | mixed | .053 | .130 | .0811→.0977→**.0977** |
| .50 | .244 | **.546** | **global** | .137 | .546 | .0518→.1152→.1152 |
| .75 | .375 | .680 | global | .161 | .680 | .0283→.1064→.1064 |
| 1.00 | .497 | .738 | global | .172 | .738 | .0186→.1074→.1074 |

teacher（$d$=768，残差 .000–.009）：$f_1\le$.050，全程 clean_like、top1 不变。

**判读。**

1. **$\theta_{\rm high}=.5$ 对应帧残差 ≈.244**，约 100 步真实漂移（.497）的一半；两个真实端点（.738/.576）落在 α=.75–1.0 段，与 §2.2.124.13 一致。
2. **阈值不敏感**：$f_1$ 在 α=.25→.50 从 .196 跳到 .546；真实漂移残差 ≥.24 时全局档必触发。低于它走混合档，而混合档在 α=.25 仍把 top1 从 .0811 拉回 **.0977**（=干净），只路由 13% 行。
3. **盲区（残差 ≤.05）本身无害**：α=.10 门控完全不触发、top1 .0947 vs 干净 .0977（掉 3%）⇒"检测不到的漂移"与"不检测也无所谓"基本重合。
4. **中间 α 的 top1 偏乐观**（α=.5 路由后 .1152 > 干净 .0977），因为插值把特征拉向均值、检索变容易 ⇒ **只有 $f_1(\alpha)$ 可作标定**，中间点 top1 不能读成真实故障代价。
5. **teacher 全程不触发**（帧差 .0066、$f_1\le$.05），与负控一致。

**协议含义。** $\theta_{\rm high}=.5$ 可安全使用：标定在半程漂移附近，低于该漂移由混合档处理且 top1 仍回到干净水平；再低不检测也只损失 3%。若部署预期漂移远小于半程，门控落混合档甚至不触发，此时**不做重认证**（v118 的跨 ckpt 迁移保留 66–102%）比调低 θ 去追噪声更正确。真实小漂移（残差 .05–.24）仍需一个带 fit 导出、同 `text_protocol` 的 ckpt 对才能标定。

**边界。** **合成漂移轴**（线性插值不是真实训练轨迹，$f_1(\alpha)$ 只在该路径上可读）；只有 student 有帧差；单 dataset、单 ckpt 对、线性仿射读出；20% 故障批只测 p0h 方向；未接前向、不改默认。


<a id="sec-2.2.124.15"></a>
#### 2.2.124.15 双侧漂移的帧识别：四读出判「哪一侧陈旧」（DEV；真实特征只读，v129；未接前向）

**问题。** §2.2.124.10–.14 的 gate 只覆盖**图像侧陈旧**（$x$ 旧帧、$y$ 当前帧）。整塔更新让两侧同时移动，文本缓存陈旧则相反；三种状态的动作不同（重认证 $x$ / 刷新 $y$ / 两者），所以要先判"哪一侧"。

**方法。** 四套读出（fit 半、去共模、带截距仿射）：$A_{bb}$（base x→base y）、$A_{xb}$（donor x→base y）、$A_{dd}$（donor x→donor y）、$A_{bd}$（base x→donor y）。逐行四分数 argmin 判状态，按判定读出路由；gallery 用该臂自己的 $y$。

**结果（student $d$=256，p0h→c541）。**

| 臂 | 四路判对率 | 直方 bb/xb/dd/bd | top1 基线→真值读出→argmin 路由 |
|---|---|---|---|
| clean | **.805** | – | .0977→.0977→.1006 |
| x_only 全批 | **.829** | .07/.83/.05/.05 | .0186→.0957→**.1055** |
| both 全批 | **.997** | .00/.00/1.00/.00 | .0068→.0391→.0391 |
| y_only 全批 | **.992** | .00/.00/.01/.99 | .0742→**.0420**→.0420 |
| x_only 20% | .815（坏行）/.806（干净行） | .09/.81/.04/.06 | 坏行 .0927→**.1171** |
| both 20% | .995 | .00/.00/1.00/.00 | 坏行 .0829→.0829 |

teacher（$d$=768）：判对率 **.484/.000/.000**、直方只有 bb/xb——`text_pool` 两 ckpt 逐位相同（$y$ 侧不动），$A_{dd}\equiv A_{xb}$、$A_{bd}\equiv A_{bb}$，四路问题退化且帧差 .66%。

**判读。**

1. **学生侧能判"哪一侧"**：x-only .829、both .997、y-only .992；混淆集中在相邻态（x-only 各 5% 判成 bd/dd）。
2. **判对后路由只对 x 侧有效**：x-only 的 argmin 把 top1 从 .0186 拉回 **.1055**（真值读出 .0957）；both 的 argmin 与真值同为 .0391。
3. **y 侧陈旧不能用路由修**：y-only 用"正确"的 $A_{bd}$ 只有 **.0420**，反低于 $A_{bb}$ 的 **.0742** ⇒ 文本缓存陈旧应**刷新 $y$**，路由只负责识别与拒绝。识别 ≠ 补救。
4. **干净行四路判对率 .805**（二路时 .888）：候选从 2 到 4、混淆增加，但集中在 x-only/bd 相邻态，对路由影响小（clean 的 argmin top1 .1006 ≥ .0977）。
5. **teacher 负控**：$y$ 侧不动时 dd/bd 退化，四路问题无定义；只能判 x 侧而帧差 .66% 又判不出，与 §2.2.124.13 一致。

**协议含义。** 只需再注册 $A_{dd}$/$A_{bd}$（同样配对探针）即可把 gate 扩到四读出；判定可与 v127 的一段/二段串联（先判"是否帧问题"，再判"哪一侧"）。**动作映射**：x 侧 → 换读出或重认证；y 侧 → 刷新文本缓存；两侧 → 重认证 + 刷新。干净行四路判对率 .805 意味着约 20% 干净行会被判成某侧，但只有同时过一段才会动作，实际误动作率由 §2.2.124.11/.12 的串联数字约束。

**边界。** 只有 student 的 $y$ 侧真的移动（teacher `text_pool` 逐位相同，四路退化）；单 ckpt 对、单 dataset、线性仿射读出；四路 argmin 无拒识阈值（"都不像"未测）；未测两侧漂移幅度不同的情况；未接前向、不改默认。


<a id="sec-2.2.124.16"></a>
#### 2.2.124.16 真实小漂移对上的门控：不误触发、代价有限，但 $f_1$ 不只由残差决定（DEV；真实特征只读，v130；未接前向）

**问题。** §2.2.124.14 的"残差 ≤.05 时不触发、top1 只掉 3%"来自**合成**插值轴。仓库里有一对**真实**小漂移特征：c541 的 `A_nomask_s100` 与 `B_stream_s100`（同 init、同 100 步、同图同序、同导出协议 `auto`），图像/文本相对差只有 .040/.046。

**结果（student $d$=256，base=A、donor=B 与反方向；阈值只取各自基地的标定半）。**

| 臂 | A→B $f_1$ | A→B top1 | B→A $f_1$ | B→A top1 |
|---|---:|---|---:|---|
| clean | .059 | .0957（不变） | .052 | .0938（不变） |
| all_donor | **.127**（mixed） | .0811→**.0879** | **.069**（clean_like） | .0947→.0957 |
| donor 20% | .077 | .0908→**.0947** | .053 | .0938→**.0967** |

两向帧残差同为 **.0292**、$\tau_m$=.061/.067；四读出判对 A→B .562/.276、B→A **.438/.263**（clean .194/.228，均低于 4 类 chance .25）。teacher tap：A/B 的 `image_pool` 逐位相同（两臂共用冻结教师）⇒ 残差 .0000、$f_1$=0、四读出 clean 判对 1.00（平凡）。

**判读。**

1. **小漂移不触发全局档**（$f_1$=.127/.069<.5，走 mixed/clean_like），与 §2.2.124.14 方向一致。
2. **代价有限**：A→B 整批 top1 .0957→.0811（−15%）、路由后 .0879（补回 47%）；B→A 的 top1 本就没受影响（.0947 vs 干净 .0938，噪声内）、$f_1$ 也更低（.069）。
3. **$f_1$ 的方向不对称**（同残差 .0292）：A→B **.127** vs B→A **.069**，差 1.8×；叠加 §2.2.124.13 的大漂移两向（.738/.576）⇒ 共三个方向证据，**$f_1$ 取决于漂移方向与读出方向的关系**，不能用残差推算。
4. **合成轴在数值上偏低**：同为残差 ~.03–.045，合成 α=.10 的 $f_1$ 只有 .002，真实 A→B 是 .127。
5. **四读出在小漂移上失效**：判对 .562/.438、干净行 .19/.23（低于 4 类 chance .25）——四个读出几乎重合；四读出判侧只在实质漂移时可用（§2.2.124.15 的 .83–.997）。
6. **teacher 对照**：同一对 ckpt 在 teacher tap 上不是帧故障（两臂共用教师）⇒ "帧对"依赖 tap。

**协议含义。** 三档门控在真实小漂移上安全（不误触发、路由只做局部修补、top1 接近干净）；但**阈值必须按 tap + 方向用配对探针实测**，不能由残差幅度推算。四读出判侧需加拒识（margin 太小判"无法区分"），否则小漂移会把干净行判成 xb（本轮 clean 有 46% 判成 xb）。

**边界。** 只有 student 的漂移非零（teacher 上两臂共用教师、残差 0）；单 dataset、c541 两臂、线性仿射读出；A/B 导出协议是 `auto`（与 p0h 基座的 `nomask` 不同），绝对 top1 不能与 v120–v129 直接比较、只能读"同一对内的基线"；四读出无拒识阈值；未接前向、不改默认。


<a id="sec-2.2.124.17"></a>
#### 2.2.124.17 路由收益的方向对称性：i2t 与 t2i（DEV；真实特征只读，v131；未接前向）

**问题。** §2.2.124.10–.16 的 top1 全部是 i2t。门控的动作是"按行换读出"，只有两个检索方向都改善，才能说明它修的是**帧错位**而不是某方向的排序偶然；同时 i2t 可能低估帧故障代价。

**结果（student $d$=256，同一对 p0h/c541、同一 $\tau_m$）。**

| 臂 | i2t 不路由→路由 | t2i 不路由→路由 | 坏行 i2t | 坏行 t2i |
|---|---|---|---|---|
| clean | .0977→.0986 | .1045→.1045 | – | – |
| x100 | **.0186→.1074** | **.0420→.1113** | 同左 | 同左 |
| x20 | .0850→.1035 | .0967→.1074 | .0341→**.1220** | **.0000→.0976** |
| swap20 | .0791→.0801 | .0947→.0957 | .0049→.0049 | .0049→.0049 |

teacher（$d$=768）：两方向都在 .43–.45、路由前后不变（帧差 .66%，无故障可修）。

**判读。**

1. **收益方向对称**：x100 的 i2t .0186→.1074、t2i .0420→.1113；x20 两方向都回到干净水平 ⇒ 路由修的是帧错位，不是单方向的排序偶然。
2. **帧错位在 t2i 上更致命**：x20 坏行 t2i 基线 **.0000**（旧帧图像完全查不回），i2t 还有 .0341；路由后 t2i 回到 .0976 ⇒ 只报 i2t 会低估帧故障代价。
3. **干净批 t2i 略高于 i2t**（.1045 vs .0977），不改变任何结论方向。
4. **内容故障两方向都不受益**（.0049→.0049），与 §2.2.124.10 一致。
5. **teacher 负控**：两方向都无变化 ⇒ 改善不是"换读出总能提分"的伪影。

**协议含义。** 门控验收应同时报 i2t 与 t2i（只报 i2t 会低估代价：x20 坏行 0 vs .034）；路由逻辑与检索方向无关（同一相似度矩阵按行/列取秩），无需额外改动。

**边界。** 单 ckpt 对、单 dataset、线性仿射读出；只测 top1，未测 MRR/CSLS；20% 臂的 t2i 基线为 0 是真实观测（1024 gallery 下 205 个坏行全查不回）；未接前向、不改默认。


<a id="sec-2.2.124.18"></a>
#### 2.2.124.18 帧库外的帧：argmin 静默误判，拒识只到一半（DEV；真实特征只读 + 合成未知帧，v132；未接前向）

**问题。** §2.2.124.10–.17 的判帧都是"在已知帧里选最近"，没有"都不像"选项。线上出现**未注册** ckpt（帧库没有它的读出）时，argmin 会判给最近的已知帧并静默路由。

**设置。** 已知帧 base（bb）/donor（xb）；**未知帧** = base 特征右乘随机正交阵 $Q$（合成、不在帧库）。逐行 $s_{\min}=\min(s_{bb},s_{xb})$，$\tau_{\rm rej}$ 取**已知帧标定行** $s_{\min}$ 的 95 分位（只由 base 自配对给出，不碰未知帧）。

**结果。**

| tap | $\tau_{\rm rej}$ | clean 误拒 | x-stale 误拒 | unknown 拒识 | unknown 被静默判 xb |
|---|---:|---:|---:|---:|---:|
| student | .965 | .047 | .048 | **.473** | **.448** |
| teacher | .886 | .043 | .043 | **.842** | .504（已知帧也 50/50） |

20% 未知混入（student）：未知行拒识 .468、干净行误拒 .051；donor 上下文中未知行拒识 .537。

**判读。**

1. **无拒识的 argmin 不安全**：student 上 **44.8%** 的未知帧行被静默判成 xb，20% 混入时同量级。
2. **$s_{\min}$ 阈值的拒识能力有限**：student 只有 **.473**（5% 误拒预算）；teacher 的 .842 不是好消息——它的已知帧判帧本来就 50%（两帧几乎相同），高拒识来自"两个读出一视同仁"。student 拒识弱与 §2.2.124.9 同源：$r_{\rm ref}\approx\lVert y\rVert$，分数幅值不可分。
3. **协议结论**：帧身份必须**声明**（数据管线记录 ckpt/版本），帧库只做**验证**：声明帧在库内 → 用该帧读出 + 二段归位；声明缺失/不在库内 → **fail-closed 拒绝**，不许 argmin 去猜。这与 v111 的 `private_until_frame` 一致。
4. 这也解释了 §2.2.124.15 的四读出在小漂移上失效：开放集判帧需要分数间隔，而本仓库的线性读出在幅值上给不出稳定间隔。

**协议含义。** **禁止**开放集帧推断；只允许"闭集验证 + 缺帧 fail-closed"。要支持未注册帧，必须先注册（配对探针 + 标定 $\tau$）再判帧。拒识阈值留给"声明帧与观测分数严重不符"的告警侧（本轮误拒 .043–.048 可用于该侧）。

**边界。** **未知帧是合成**（随机正交旋转），不代表真实新 ckpt 的漂移方向；单 ckpt 对、单 dataset、线性仿射读出；只测二分类已知帧，四读出下的拒识未测；未接前向、不改默认。


<a id="sec-2.2.124.19"></a>
#### 2.2.124.19 声明帧正确但预处理协议不同：代价同级、闭集验证只识破一半（DEV；真实特征只读，v133；未接前向）

**问题。** §2.2.124.18 的结论是"帧身份必须声明、帧库只做闭集验证、缺帧 fail-closed"。但声明正确也可能出错：同一 ckpt 的文本用了另一种预处理协议。仓库里有 `p0h_init_masked_eval`：图像特征与 nomask **逐位相同**、`text_final_mean` 相差 **.72**。

**设置。** $A_{bb}$（nomask 拟合半）、$A_{xb}$（供体 x → nomask y）；$\tau_{\rm rej}$ 取 nomask 标定行 $s_{\min}$ 的 95 分位；masked 文本替换 eval 的 $y$（图像不变）。

**结果。**

| tap / 臂 | $s_{bb}$ 坏/干净 | 拒识 坏/干净 | top1 |
|---|---|---|---:|
| student clean | –/.652 | –/.047 | .0977 |
| student masked 全批 | **.966**/– | **.494**/– | **.0049** |
| student masked 20% | .954/.651 | .468/.051 | .0840 |
| teacher masked 全批 | .591/.591 | .043/.043 | .4531 |

teacher 的 `text_pool` 在两种协议下逐位相同，故该 tap 完全不受影响（协议只动学生文本塔）。

**判读。**

1. **协议错配的代价与全局帧故障同级**：student top1 .0977→**.0049**（5%），20% 混入 .0840。
2. **闭集拒识只识破一半**：全批 .494、20% 混入 .468（干净误拒 .051）。原因是分数**饱和**——相对差 .72 只把 $s_{bb}$ 从 .652 抬到 .966，而 $\tau_{\rm rej}$=.965 正落在中位数上，一半落到阈值下方。这是 §2.2.124.9"幅值不可分"的又一表现。
3. **teacher 完全无感**：协议只改学生文本，`text_pool` 逐位相同 ⇒ 同一故障在不同 tap 上可见性不同，"声明"必须**按 tap** 记录。
4. **协议结论**：声明内容必须从"帧（ckpt）"扩展到 **"帧 + 预处理协议 + tap"**；缺任何一项都 fail-closed。只靠分数验证不够——饱和让它无法区分"中等偏离"与"严重错配"。

**协议含义。** 每条特征行至少带 `ckpt/frame_version`、`preprocessing`（文本 nomask/masked、图像尺寸/增强）、`tap` 三个字段，缺一即拒绝读；帧库注册时同时注册预处理协议，协议变体各自注册读出而非共享；分数验证只用于"声明与观测严重不符"的告警，不能作唯一门禁（本轮 .494 即上限证据）。

**边界。** 单 ckpt（p0h）、单 dataset；masked 只影响学生文本，teacher 无变化是数据属性而非结论；只有 eval 有 masked 导出，无法拟合协议专用读出，故只测检测与代价、未测补救；未接前向、不改默认。


<a id="sec-2.2.124.20"></a>
#### 2.2.124.20 协议落地：声明式身份的三元组与 fail-closed 路由（实现，v134；只读访问控制，未接前向）

**动机。** §2.2.124.18–.19 的结论是：帧身份必须声明、帧库只做闭集验证、缺项/不符一律 fail-closed；且"声明帧正确、预处理协议不同"的代价与全局帧故障同级（top1 .0977→.0049），而分数验证只识破一半（.494）。这条协议此前只存在于证据里，`readout_routing` 只有作用域/帧身份/世代，没有"预处理协议"与"tap"两个维度。

**实现（`model/readout_routing.py`，访问控制层，不改前向/损失/采样）。**

- `ReadoutBinding` 增加 `preprocessing`（拟合时的文本/图像协议）与 `tap`（消费的特征层），默认空串保持旧行为；`bind(...)` 接受对应关键字。
- 新增 `FrameClaim(frame_version, preprocessing, tap, source="declared", verified=False)`。
- 新增 `route_with_claim(node, claim, want="shared")`：先走原 `route`（作用域/世代/帧/作废规则不变），再按顺序 fail-closed：`frame_claim_incomplete`（三元组缺一）、`binding_undeclared`（绑定缺协议/tap，无法验证）、`frame_claim_unverified`（`source="evidence"` 但未通过二段归位）、`frame_claim_mismatch`、`preprocessing_claim_mismatch`、`tap_claim_mismatch`。
- 该函数**只比较字符串**，不计算任何分数；判帧与二段验证仍在模块外完成（v124–v133 的实验协议）。这与 v111 的分工一致：闸门只回答"给定绑定，这次读能不能发生"。

**测试（`tests/test_readout_routing.py` 16/16，新增 11 例）。** 三元组齐备且一致放行；缺任一字段拒绝；帧/协议/tap 各自不符时给出对应 reason；绑定侧缺协议或 tap 时 `binding_undeclared`；`source="evidence"` 未验证拒绝、已验证放行；声明齐全也不能绕过私有/共享作用域（`private_scope_blocked` 优先）。

**判读。** 这把 v120–v133 的协议从"证据"变成"可执行契约"：任何调用方要读一条特征行，必须提供三元组声明；提供不了或与绑定不符就拒绝，而不是让 argmin 去猜（v132）或让分数验证兜底（v133 只识破一半）。代价是一次字符串比较，无前向开销。

**边界。** 只管访问控制；不验证声明本身的真伪（真伪由数据管线与帧库注册保证），也不替代证书/适配器证据；`preprocessing`/`tap` 的取值域未定义（当前是自由字符串，需调用方约定）；未接任何前向路径。


<a id="sec-2.2.124.21"></a>
#### 2.2.124.21 生产侧声明：导出 meta 的 frame_id / preprocessing_id / taps（实现，v135；未改前向）

**动机。** §2.2.124.20 给了消费契约 `route_with_claim`，但导出元数据里没有帧身份与预处理协议的规范化字段，读取侧无法构造 claim——契约没有生产者。

**实现。** 导出器 `dev/export_eval_pooled_features.py` 在 meta 里新增三项：

- `frame_id` = `ckpt_sha256`（帧身份用**内容哈希**，不用路径——路径会变，哈希不会）；
- `preprocessing_id` = 规范化字符串 `text=<protocol>;eff=<bool>;img=<size>;len=<len>;aug=0;tok=<name>`（供 `route_with_claim` 做字符串相等比较）；同时保留结构化 `preprocessing` 字典供人读；
- `taps` = 该文件实际导出的键列表（判 claim 的 `tap` 是否属于这个导出）。

共享加载器 `dev/common/ckpt.py` 新增 `claim_from_meta(meta, tap)`：优先用规范字段；**旧导出**（无 `frame_id`/`preprocessing_id`）按与导出器相同的公式从既有事实（`ckpt_sha256`/`text_protocol`/`image_size`/`text_len`/`tokenizer`）**派生**，派生值与重新导出会写出的值一致；缺任一字段才报错；`tap` 不在 `taps` 里也报错。返回可直接喂 `FrameClaim(**claim)` 的三元组。

**就地验证（只读，无新测试文件）。** (1) 旧导出 p0h nomask 派生成功：`text=nomask;eff=True;img=256;len=64;aug=0;tok=SigLIPTokenizer`，经 `route_with_claim` 放行；(2) 同 ckpt 的 masked 导出派生出 `text=masked;eff=False;...`，对 nomask 绑定报 `preprocessing_claim_mismatch`（v133 场景在访问层被拦住）；(3) 缺 `ckpt_sha256` 的 meta 被拒（`缺少声明字段 [...]`）；(4) 新导出形状（含 `taps`）→ claim → 放行，`tap` 不在列表 → 报错。

**判读。** 声明链现在是"导出写三元组/旧导出派生 → 加载器构造 claim → 路由器 fail-closed 验证"的完整闭环；**现有产物无需重新导出即可被声明式读取**，而缺字段仍拒绝。派生只是复用既有事实、不放松任何检查：masked 与 nomask 走同一路径时仍被 `preprocessing_claim_mismatch` 拦下。`augment=False` 被写进 `preprocessing_id`：导出是确定性视图，与训练期增强视图不可混读（v120 的教训）。

**边界。** 只加字段与一个构造 helper，不改任何导出数值、不改前向；派生依赖旧 meta 的字段真实（`text_protocol_effective=None` 的 `auto` 导出会派生出 `eff=None`，即"未记录"）；旧导出没有 `taps`，故 `tap` 成员检查只对新导出生效；`tap` 的取值域仍由各导出器的键集合定义。


<a id="sec-2.2.124.22"></a>
#### 2.2.124.22 `auto` 协议不再留空：能从模型读出就记录，读不出写 `unrecorded`（实现，v136）

**动机。** §2.2.124.21 的 `preprocessing_id` 在 `--text-protocol auto` 下会写成 `eff=None`——两个不同时期的 `auto` 导出因此可能得到相同声明，这正是 v133 要防止的"协议不同却同声明"。

**实现。** 导出器先解析 `model.text_online.patch_embed.native_no_mask`（显式协议时按参数覆盖，`auto` 时读模型现值），把**实际生效**的布尔值写进 `preprocessing.text_protocol_effective` / `preprocessing_id`（`eff=True/False`）；若前端没有该属性，则写 `text_protocol_effective=None`、`preprocessing.declared=False`、id 里 `eff=unrecorded`。`claim_from_meta` 的派生分支与之一致（`None → unrecorded`）。

**就地验证。** p0h nomask → `eff=True`；同 ckpt 的 masked → `eff=False`（两者 `frame_id` 相同、仅协议不同，路由报 `preprocessing_claim_mismatch`）；c541 旧 `auto` 导出 → `eff=unrecorded`，对 nomask 绑定报 mismatch（fail-closed，而不是被当成 nomask 放行）。

**判读。** `auto` 从"声明空值"变成"声明实际值或显式 unrecorded"：前者可用于正常读，后者一定读不进去、逼调用方重新导出并显式指定协议。这不是兼容性回归，而是把 v133 的代价（协议错配 top1 → 5%）挡在读取侧。

**边界。** 只改元数据解析与字符串，不改导出数值/前向；`unrecorded` 导出仍可作分析用，只是不能过声明式读取；显式协议仍需前端支持 `native_no_mask`。

---

<a id="sec-2.2.125"></a>
#### 2.2.125 源必要生成与交替定帧：实例身份的信息论判据（DEV，Lean N1–N5 已过；保护项 opt-in 未训练；C413 修正跨 ckpt CE 口径）

**证据起点 1（实例级天花板，只读 `experiments/2026-12-14_gauge-instance-ceiling/`）。** 同一 C387 归档 pooled 特征（eval 1024 行、fit 4096 行、$d=256$），fit 行估变换、eval 行读实例检索（chance top1 .098%）：

| 图像侧变换 | i2t top1 | i2t MRR | t2i top1 | t2i MRR |
|---|---:|---:|---:|---:|
| identity | .20% | .0103 | .00% | .0081 |
| procrustes（无标签正交） | **.68%** | **.0287** | **.68%** | **.0274** |
| linear_ridge | .49% | .0166 | **1.76%** | .0461 |
| null（打散 fit 配对重估 R） | 0–.10% | .006–.008 | 0–.20% | .007–.008 |

同 ckpt 词级读数为 identity .0574 → Procrustes .1884 → 全线性 .2040（§2.2.119）。**词级缺口约 88% 由帧解释；实例级只把 MRR 抬 2.8×、top1 仍是 7/1024。** 因此"交替定帧"只能作维护项，实例身份只能靠信息注入。

**证据起点 2（当前生成任务不源必要）。** C382 的 T→I 全 mask 重建 `other−own` MSE 仅 $+2.5\times10^{-6}$；C223 图像侧 `other−own` 为 $-1.2\times10^{-5}$，且 own MSE 劣于同 eval 行的 train-only 像素均值基线；C391 的 caption 均值 MSE 减半而 i2t 从 .0104 降到 .0052。⇒ **decoder 的 target-query / 位置 / 共模先验足以解释目标，源身份不进入 loss。**

**定义。** 取有限联合分布 $P(s,t)>0$，边际 $p_S,p_T$，条件负对数似然
$$
R(q)=\mathbb E_{P}[-\log q(S,T)],\qquad R_{\rm ag}(q)=\mathbb E_P[-\log q(T)] .
$$
称一个跨模态任务在源 $S$ 上**源必要**，当且仅当
$$
\Delta \;=\; R_{\rm ag}(p_T)-R(p_{T|S})\;=\;I(T;S)\;>\;0\quad(\text{nats}),
$$
其中 $I(T;S)=\sum_{s,t}P\log\frac{P}{p_Sp_T}$。$\Delta$ 就是"own 与源无关基线"的生成间隔，它由任务本身决定，不是权重或温度。

**N1（Gibbs，Lean `mutualInfo_nonneg`）。** 有限分布上 $I(T;S)\ge0$，等号只在独立时成立。

**N2（超额风险 = 互信息，Lean `excess_risk_eq_mutualInfo`）。** 对任意 $P$，
$$
R_{\rm ag}(p_T)-R(p_{T|S})=I(T;S).
$$
即：**生成任务的 own−donor 间隔精确等于条件互信息**；因此"间隔太小"不是损失设计问题，而是任务属性。

**N3（独立 ⇒ 任何 decoder 都造不出间隔，Lean `independent_no_source_gain`）。** 若 $P(s,t)=p_S(s)p_T(t)$，则 $\Delta=0$。推论：**当实测间隔恒为 0 时，换架构、换 decoder、加容量都不能产生信号，只能换任务或换数据**；这是把本仓库大量阴性结果统一起来的最简解释。

**N4（残差非零 ⇒ 未冻结侧梯度非零，Lean `residual_grad_nonzero`）。** 对正交帧 $R$（$RR^\top=I$），若 $R^\top(Ra-b)=0$ 则 $Ra=b$。故只要两朵云未对齐，交替定帧的未冻结侧一阶梯度 $2R^\top(Ra-b)$ 非零 ⇒ 过程不会在帧未对齐的点上停住。

**N5（正交帧不塌缩，Lean `dot_mulVec_orthogonal`）。** $\langle Rx,Ry\rangle=\langle x,y\rangle$ ⇒ 保范数、保余弦排序、PR 按构造不变。这条同时是**上界**：正交定帧不注入任何信息，与证据起点 1 的实例天花板一致。

**G1 初始读数（`experiments/2026-12-14_source-necessity-quotient/`，只读 CPU，fit 4096 行拟合、eval 1024 行读数，chance top1 .098%；下表是各 ckpt 自己的任务，跨 ckpt CE 差后被 C413 判定不可比）。** 解码器为岭回归（$\lambda=10$），损失为 $K$ 路识别的绝对 log-loss，$\tau$ = 各臂自己的码均方能量/2，基线取均匀分布 $\ln K$：

| 读数（K=1024） | pooled300(seed43) | control300 |
|---|---:|---:|
| 全空间 Δ / top1 | +0.290 nats / 0.88% | +0.041 / 0.29% |
| **去词集语义（残差器 fit-only）Δ / top1** | **+0.988（14.2% lnK）/ 3.22%** | +0.733 / 0.59% |
| donor（打散源）CE | 7.169 | 6.957 |
| 自拟合（记忆上界）top1 | 4.39% | 4.98% |

两条观察与一条**已撤回的因果解释**直接约束机制：(a) **实例身份在该商空间读数下比全空间更可辨**——初始 pooled300 的商空间 top1 比全空间高约 3.7×，故实例口径应同时报告商空间或大 $K$，不能只用全空间余弦；(b) ~~“主训练目标专门破坏 init 已有实例身份，锚项只护住”~~ **该强结论已被 C413 撤回**：原比较的每个 ckpt 使用自己的码本、均值、$\tau$ 与残差器，$+0.378$ 等跨 ckpt CE 差不是同一任务上的退化量。C413 固定 stage1 目标/残差器后，C400 control/no_cross 100 步重拟合 ridge 的 $\Delta$CE 约 $-0.0004$ nat（CI 跨 0），冻结旧 ridge 仅 $+0.0094/+0.0101$ nat；C387 300 步冻结 stage1 ridge 的恶化为 $+0.042$ 至 $+0.113$ nat，但因缺同 ckpt fit4096，不能区分坐标漂移与信息损失。C391 文本 pooled 特征在该 `proj_decoder/detach_task_z` 作用域下逐位不变，其 CE 不变不是保持证据；(c) 硬负例 $K=8$（最近文本邻居）仍有 2× chance，说明小 $K$ 无法可靠分离实例与语义，只有大 $K$ 或商空间才是实例口径。

**C400 control300 复验（2026-12-15，独立 `jepa_c400c` 租约与带 step 标签的导出）。** 为区分码本伪影与 100→300 步漂移，同一 p0h/Flickr 配方重新训练 control300（300 步 EXIT=0；`training/train.py=5b1579cd…`、`training/losses.py=86db22be…`，与 C387 历史快照不同），并保存其 fit4096/eval1024。固定 stage1 目标/均值/$\tau$/残差器、各臂重拟 ridge 后：stage1 CE=5.8538/top1 3.61%，control100=5.8534/3.42%，control300=**5.8537/3.42%**；control300−stage1 的 CE 差为 +.0001 [−.0010,+.0011]。各自 fit 码本的旧口径下，新 control300 也仅 CE=5.8625、Δ=1.0689、top1=2.64%，**没有复现 C387 control300 的 CE=6.198/top1=.59%**。因此当前证据不支持把“100–300 步主目标必然压掉实例方向”作为稳定前提，也不支持继续做 300 步单项损失归因；差异可能来自代码快照、数据流/运行批次或历史特定轨迹，尚未定位。该非复现不证明历史 JSON 错误，也不证明所有 300 步运行都无坐标/信息漂移；保护项不得再以该强因果故事为依据。

**G1 严格复测（C400，2026-12-15，同 seed、同导出协议、固定 stage1 目标）。** 每臂用自己的 fit4096 重拟合 decoder：stage1 5.8538 / top1 3.61%、control300-s42 5.8522（ΔCE −0.0016）/ top1 3.71%、no_cross300-s42 5.8513（−0.0025）/ top1 3.32%；control : no_cross = −0.0009 nat。**换成冻结 stage1 decoder 后**三臂分别退化 +0.1136 / +0.1213 / +0.0415（s43）nat、top1 掉到 1.2–2.0%，而重拟合即恢复。结论：(i) 300 步内实例**信息没有丢失**；(ii) 漂移的是**读出帧**，重拟合可逆；(iii) 跨模态 CE **不是**漂移原因（no_cross 与 control 退化相同）；(iv) 漂移幅度依赖 seed（s42 +0.11、s43 +0.04）⇒ 更像优化轨迹的帧噪声。**因此 retention 分支的前提（主目标在毁掉实例身份）不成立**，该分支保留为默认关闭的已实现工具，动机改由帧稳定性承担（§2.2.119 的共享单射端 / 交替 Procrustes）。

**候选机制 SNG-AF（预注册前不定稿）。**
- **目标形式**：把跨模态项从 pairwise 统计改成**源必要生成**——decoder 只看源 $Z$ 与非内容 query，输出在固定码本上的**绝对** log-loss（不是 margin、不是到均值的 MSE）；码本由两侧共用，因此该读出端按 §2.2.119 G2 具备定帧能力。
- **正例必须是冻结码（实现层的关键修正，CPU 冒烟实测）**：若正例取"当前模型自己的图像码"，文本与图像可以一起塌到常数（正例相似度恒 1），损失先降、等 FIFO 被塌缩码填满才回到 $\ln(K+1)$——在 100 步预算内这个**瞬态会奖励塌缩**。故正例必须按样本键（caption token ids 的确定性哈希）索引一个**冻结**码本：正负例都不随训练漂移，常数解立即付出 $\ln(K+1)$。冒烟实测：文本塌到码本均值方向时 CE 5.53 > $\ln(K+1)$ 3.50。
- **目标码（按 G1 实测的可辨识性排序）**：**T0 商空间实例残差码**——先把词集语义子空间线性投掉（残差器冻结、fit-only），再在残差上建 $K$ 路码本；G1 测得 $\Delta=0.988$，是当前最好的训练信号。T1 冻结教师实例码（bank $g$ 的量化/哈希）——实例特异最强，但受 §9.4 扰动界约束（需 $\varepsilon<0.01$ 而可学误差约 0.6），须**稠密化**才可能过。T2 目标侧自身 Z token 集合（stop-grad）——内容相关、可泛化，风险是共模解。T3 词集码——G1 的裸 BCE 已被词先验压败（同空间 $\Delta<0$），只保留 AP/平衡口径。
- **交替定帧**：每 $N$ 步用配对 buffer 闭式估 $R$（Procrustes，无标签），把一侧旋入另一侧帧；$R$ 正交故不塌缩（N5），残差非零故有梯度（N4）。它的作用是把"定帧"从损失里拿出来，避免被逐模态端吸收（G1）。**注意口径分工**：定帧只在共享读出帧下考核（identity→Procrustes），对"拟合解码器 + 大 $K$"口径是负作用（G1 实测 $\Delta$ .018 vs .290），两者不能混用。
- **实现状态（opt-in、默认关闭、未训练）**：`model/optin/instance_retention.py`（`FrozenInstanceBank` + `instance_retention_loss`）、`model/config.py` 的 `instance_retention_*`、`training/losses.py` 的接线与 `gate_factor` 条目、`dev/build_instance_bank.py`（制品 `jepa.instance_bank/v1`：`A_image/A_text`、`keys`、`codes`）。CPU 冒烟（`experiments/2026-12-14_c400-instance-collapse-attribution/scripts/smoke_instance_retention.py`）覆盖：命中/未命中、梯度只到文本侧、塌缩界、哈希唯一性、`train.py` 2 步与 ckpt 缓冲。**产物制品未导出、无训练证据。**

**可检验预测（本节最值钱的部分）。**
1. **源必要性预检先于任何训练**：在选定任务上直接测 $\Delta$；若 $\Delta\approx0$（C382 的 T→I 即如此，$+2.5\times10^{-6}$），判该任务无源信号、换任务，不得开训。
2. SNG 有效 ⇒ own CE 显著低于 $\ln K$，且**held-out 未见样本**仍低于 $\ln K$；只在训练集低于 $\ln K$ 是记忆（C115）。
3. 实例口径必须用商空间，且**主判据取 $\Delta$/CE 而不是 top1**：fit 行对半切实测 top1 在 3.22%/2.34% 之间跳（$\pm0.9$pp，$n=1024$ 下噪声级），而 CE_own 只动 $10^{-4}$。故主门为 **$\Delta\ge\Delta_{\rm stage1}-0.05$ nat（配对行 bootstrap CI 排除 0）且 CE_own $\le$ stage1 $+0.05$ nat**；top1 同向报告、不单独裁决。只保住不够，还需 100→300 步单调趋势才谈放大。全空间 0.88% 只作次要读数。
4. **同目标归因先于加项**：跨 ckpt 必须固定目标码本、均值、$\tau$ 与语义残差器，并分别报告 refit/fixed decoder；不同码本的 CE 差不能定位“哪项损失压实例”。C413 后不再以原“主目标破坏”结论为前提启动保护项；若要做 300 步归因，先补齐同 ckpt fit 行或保存的 ckpt。
5. 定帧有效 ⇒ identity 读数抬向同 ckpt 的 Procrustes 读数，而 Procrustes 读数基本不动（§2.2.119 的判据）；该判据只约束共享读出帧。
6. 反塌缩门禁：PR/d、trace、token 能量不低于 control 带；$R$ 正交，故若 PR 下降，责任只能在 encoder 或目标项，不能在定帧。

**边界（诚实）。** (1) N2 用有限联合分布与 log-loss，不含 minibatch/估计偏差，也不覆盖 MSE/余弦目标；(2) N3 是"该任务无源信号"的充分判据，不是"所有任务都应有源信号"的主张；(3) N4/N5 是代数必要条件，不含优化动力学、收敛性或容量无损；(4) T1 的可行性仍受 §9.4 margin 界限制；(5) G1 的商空间残差包含"词存在性解释不了的部分"，它可能是实例身份，也可能是 caption 句式/长度/图像风格等行特异线索，**不声称**是视觉实例或语义 grounding；(6) 自拟合 top1 仅 4–5%，线性解码器容量本身是当前天花板之一；(7) 本节未实现、未训练、未改默认，不构成实例对齐、语义正确性或 decoder 可用性证据。

**C505 p0h 源必要性实测（2026-12-15，32 图；PARTIAL，不得把 zero 异常当身份证据）。** 固定 query/target 的全 mask 文本 CE 上，other-image−own 仅 **+.00010 nat**（image-cluster 95% CI [−.00051,+.00068]，19/13 图）；zero-invalid−own **+.822 nat**（[+.696,+.942]，32/32 图）；更干净的 zero-attention−own **+.0378 nat**（[+.0182,+.0585]，22/10 图）。故一般 attention 消息对 CE 有小的平均贡献，严重无效 source 有大的分布外效应，但**没有可测的图像身份选择性**。这与 G2 的“own−donor 源差异”直接相关：zero-invalid 的大 gap 不满足 donor 特异性，也不能证明正确内容/语义被使用；other 是 next-row 未审核 donor，CI 跨 0 不等于证明 decoder 完全不用图像。后续 minimal-content pair 必须先有“替换内容会改变正确答案”的数据 Gate，不能用 zero/other 的 CE 差替代。证据：`experiments/2026-12-15_c505-source-necessary-content-gate/README.md`、`raw/summary.json`。

**C505 区域内容正对照（2026-12-15，34 对/30 图，caption all-mask；内容效应被上界，不是“无功效”）。** 针对上一条遗留的“内容改变正对照”，协议保留原 caption 位置、把全部非 pad id 换成 mask，只在该方向被审核的对比词位读取 CE/logit，源取 p 区域 crop / q 区域 crop / 整图 / 另一图 crop / zero-invalid。冻结判据要求 `mean D ≥ .01 nat` 且图聚类 CI 下界 >0、≥21/34 对为正。实测：margin 口径 **D=+.000309**（CI [−.000299,+.000880]，18/34 为正）；CE 双差（opposite−own crop，同一答词位）**+.000928**（[+.000271,+.001720]，22/34 为正）；机器裁决 `NO_DETECTABLE_REGION_CONTENT_EFFECT`。关键不在空结果，而在**功效**：该位置源**存在性**效应 `CE(own)−CE(zero invalid)` 为 **−1.54 nat**，且 `p/q/full/other` 四源之间差 <0.001 nat；CE 双差的配对 SD 仅 .00216，故 30 图足以在当前尺度判定 0.01 nat，95% 上界约 **.0017 nat**。内容/存在性比约 **1/1600**，二选一率在 own/opposite/full/other 上完全相同（.544，zero 为 .500）⇒ 当前 reader→decoder 通路主要传递“有源消息”，而不是“正确的区域内容”。先验诊断：zero 源下候选词 margin 中位 |·| 为 **.285 nat**（个别对 3.3），而 p/q 交换会强制二选一率为 .5，故**二选一率不能当先验诊断**；该位置的 CE 敏感性已被强先验压平（§2.2.139 S3/S4）。对 SNG 的直接含义：本节 $\Delta=I(T;S)$ 若在该任务上测得，主要由 presence 项支撑，$\Delta_{\text{content}}$ 近零；把这类任务当源必要生成的正例，会让训练去拟合与图像身份无关的 presence 消息。边界：单 ckpt/单窗口、区域框非实例 mask、p 与 q 共享同图场景、24/34 为 gender 且多为 man/woman、color 9/spatial 1 不足分组推断。后续不再用自然 caption 答词位，改按 [C505 任务验证方案](../experiments/2026-12-15_c505-source-necessary-content-gate/config/source_required_task_plan.json) 的 L0/L1/L1b/L2/L3 顺序：先证编码器可读（留出线性探针）、再证答词位有功效（≥.05 nat 且 ≥1% CE）、再要求 presence 与 content 在构造上正交、最后才是双差 `CE(不同答案 donor)−CE(同答案 donor) ≥ .01 nat`。证据：README 第 5–6 节、`raw/region_caption_summary.json`。

**C517 合成属性源门（T-S 执行，2026-12-15，72 图/36 目标；仪器通过 L0/L1，任务因先验过强未通过 L3）。** 用 `data_prepare/synthetic.py` 的 6 色×4 形状×3 位置网格（caption `a {color} {shape} at the {position}`，三词均单 token），query 全 mask，源取 own / 三个**最小对换** donor（只改一个因子）/ zero-invalid / zero-attn，候选词对固定为「自身词 vs 相关 donor 词」。**L0**：pooled Z 的闭式 ridge 6 折（按颜色分层）留出准确率 color **1.00**、shape **1.00**、position .403（置换 p95 .333/.487/.639）⇒ Z 线性可读地编码颜色与形状，位置在 pooled 均值下不可读。**L1**：`CE(zero-invalid) − CE(own)` 在 color 为 **+0.115 nat**（CI [+.0915,+.1387]，CE_own 8.06）、shape **+0.727 nat**、position −.243（CI 跨 0）⇒ 颜色/形状位置上 decoder 确实依赖源。**L3 失败**：zero 源候选词 margin 中位 |·| 为 **1.564 / 1.896 / 0.925 nat**（门槛 .10），且二选一率在 6 个源上逐位相同（.583/.417/.500，zero .444）⇒ 该位置的词序完全由 decoder 自身的词频/模板先验决定。**L2 未过**：`D_content = CE(donor_rel) − mean(CE(donor_irrel))` 在 color 为 **−.00133**（CI [−.00313,+.00036]，13/36 正），shape **+.00217**（CI [+.00084,+.00360]，23/36 正）但 margin 反号（−.002，CI [−.003,−.001]）⇒ shape 的正号是 LSE/锐度伪迹而非内容；三项的无关变化都在 ±.001 nat 内，说明双差干净、零结果不是混杂。内容/存在性比值 color 1/186、shape 1/334、position 1/291，均低于方案 1/50 的可训练下限。裁决 `TASK_PRIOR_TOO_STRONG`：按冻结顺序（L0→L1→L3→L2）这是**仪器失败**，其 L2 空结果不得当作“decoder 不用内容”的独立确证；但双差对先验免疫且 CI 宽度仅 ±.002–.004 nat，因此仍可带保留地判定 color 词位的内容效应 **<.004 nat**。与 C505 两设计（自然 caption 1/1600、区域 1/1600）合并看，三个独立设计一致指向：源存在性可测，内容选择性在 1e-3 nat 量级或更低。要提功效只能改读出（≥8 路闭集打分、任务内微调 decoder、或改读 reader↔词嵌入），不能靠换更干净的合成数据，因为先验在 decoder 侧。证据：[C517 报告](../experiments/2026-12-15_c517-synthetic-attribute-source-gate/README.md)、`raw/summary.json`。

**C517 闭集（K 路）扩展（2026-12-15，同任务同源，只改读出）。** 把答词与整组候选比较（color 6 / shape 4 / position 3）以去掉全词表 LSE：裁决 `PRIOR_DOMINATED`（zero 源 median |llr| 1.088 / .699 / 1.049 nat，门槛 .5）。三条结构事实比裁决更有用：(i) **组内排序与图像源完全无关**——color 与 shape 的 `rank_k` 在 own / 三个 donor / zero-invalid / zero-attn 六个源上**逐目标完全相同**（36/36，跨度 0；color 的 own rank 直方图恰为每个名次 6 次）⇒ 排序是词的常数函数；(ii) **源改的是电平**——图像 vs zero 的候选 logit 逐词跨度 **.238 nat**（max .249），而「换被问属性 vs 换无关属性」的逐词跨度只有 **.0115 nat**（max .0276），同组先验间距 1.088 nat ⇒ 内容/先验 ≈ **1/95**，排序不可能翻转；(iii) **方向也不支持内容**——color 的 D_llr **−.0022**（CI [−.0039,−.0006]），换掉被问颜色反而让正确词相对其余候选略好，与内容选择相反，D_p/D_logp 仅 1e-4–1e-3 且方向不一致。**合并机制结论**：当前 reader→decoder 在答词位施加的是与图像身份基本无关的**有源电平**（0.1–1.5 nat），属性内容只以 ~.01 nat 的逐词差异出现，比同位置先验间距小约两个数量级，因此既不改排序也不改 CE；这与「信息在 Z 里」（L0 留出 1.00）和「decoder 用源」（L1 +.115/+.727 nat）并不矛盾，缺的是内容到候选 logits 的增益。证据：[C517 报告](../experiments/2026-12-15_c517-synthetic-attribute-source-gate/README.md) 第 8 节、`raw/closed_summary.json`。

**SNG 冻结码本 Gate 0 复核（2026-12-15，只读，未训练）。** 用 C391 归档的同一 stage1 `fit4096/eval1024` pooled 特征、fit-only 词集残差器与 C359/C346 固定 eval captions，`dev/eval_instance_quotient.py` 精确复现 quotient 基线：CE own **5.8538**、top1 **3.61%**、Δ **+1.0777**（95% CI [+1.046,+1.110]），证明特征/caption/词表行对齐正确。随后按 `FrozenInstanceBank` 的 L2 商空间码与 caption-key 哈希构造 4096 项银行：

- fit 与 eval caption key 分别 4096/4096、1024/1024 唯一；但 **eval 对 fit 银行命中 0/1024**。fit captions 的 `skip=1024` 与固定 eval 窗口不是同一批行，且两个 caption 集合文本交集为 0。故该银行只能覆盖其导出前缀，不能直接用于 held-out key lookup；把 eval 码加入银行会改变评估任务并造成目标泄漏。
- 同一 fit 前缀、τ=.07、1 正例 + 256 随机负例：文本商空间码查询的 CE **5.4704**，均匀随机查询基线 \(\ln257=5.5491\)，仅低 **.0787 nat**；own/负例平均余弦 **.2392/.0615**。这是训练前缀自身的冻结码读数，**不是 held-out 泛化、训练后收益或 decoder 可用性证据**。
- 全 1024 eval 码的余弦检索（无 ridge、非 SNG 训练损失口径）CE **6.8571** vs \(\ln1024=6.9315\)、top1 **0.195%**；打乱文本查询后 CE **9.3361**。该数与 ridge-Euclidean 的 5.8538/3.61% 不可直接比较：读出函数、距离、温度和候选集均不同。

**实现门禁（正式 SNG 前必须修复并测试）。** (1) **已修复（2026-12-15）**：`instance_retention_loss` 原先对所有行的 CE 取均值后乘 `hit.mean()`，未命中行使用零 `pos_code` 与 target=0，会作为假正例/负例污染损失；现改为只对 hit 行求和并除以 hit 数，全 miss 返回连接 `rt` 的精确零。实验 smoke 新增“一命中、一未命中”断言：miss 行梯度非零元素为 0、全 miss 梯度为 0；模块、2 步 tiny 接线与 ckpt 投影检查通过。该修复不证明 SNG 训练有效。(2) **身份方案已改为 image_path（2026-12-15）**：caption key 只适用于无重复 caption 的数据源；全量 Flickr30k 存在 4 行重复，不能静默覆盖。`FrozenInstanceBank(identity_kind="image_path")` 使用解码前 `image.path/image_id` 的 SHA256 前 63 位，训练 batch 经 `last_image_paths → forward(image_keys=...)` 传播；缺失/不等长身份直接报错，未命中银行的行仍按 (1) 跳过。路径只在同一数据视图/机器前缀下稳定，迁移后必须重新验证，不能把 path 哈希当跨数据集统一语义 ID。(3) **SHA256 恢复契约已实现（2026-12-15）**：`FrozenInstanceBank` 的 keys/codes 明确不随 ckpt 保存，模型构建要求外部 `instance_retention_ckpt`；首次加载把实际文件 SHA256 写入 `cfg.instance_retention_sha256`，resume 时与 ckpt 中期望值比对，不一致即拒绝。另校验 key 唯一非空、codes 有限且维度正确、A/词表行数一致。tiny 2 步 smoke 验证 cfg 中的 SHA 与制品一致，篡改同路径文件后恢复被 `ValueError` 拒绝；A_i/A_t/ids 仍作为 persistent buffer 保存。外部制品本身仍需随 run 归档。(4) `dev/build_instance_bank.py` 现支持 features 内 `text_ids/text_ids_valid`（由 `export_eval_pooled_features.py --save-text-ids` 生成）或外部 captions，强制行数一致、key 唯一和有限特征，并记录数据规格/覆盖契约；它可用于显式导出的训练窗口，但**不能自动证明训练流全覆盖，也不是 held-out SNG 评估工具**。

**裁决。** SNG 尚未达到“可直接开 100 步”的 Gate 0：不是实例信息被否定，而是**真实训练流的冻结码覆盖尚未导出/验证**；混合命中污染、SHA256 恢复契约、image_path 数据传播与工具链格式兼容性已修复。用户已选择“全覆盖离线银行”：下一步需在空闲 AutoDL 上用训练 manifest 的**同一 train specs、seed、shuffle 与 text_selection**导出目标行数的 pooled 图像码、`text_ids` 和 `image_paths`，以 `--identity image_path` 构建银行并在实际训练起始窗口报告命中率；只有覆盖率达到预注册要求（先做显式有限窗口 100%，持续随机流不得宣称全覆盖）才允许 100 步。本轮未抢机、未导出远程真实图像特征、未训练 SNG 实验臂。`verify_instance_bank_coverage` 与 `--verify-keys` 可报告逐行/唯一 key 覆盖率、缺失数与样例；合成全覆盖/部分/全缺失、内嵌图像 parquet、真实 parquet 的 mock 解码顺序对照和 tiny B=1/g=4 前反向均通过，但**这些不是远程真实图像覆盖或训练有效性证据**。

**远程导出的待执行契约（机器空闲后）。** (a) 使用与训练相同的 `/root/tf-logs/flickr_only_manifest.json` train specs（导出显式 `--data-split train`，避免 auto 优先 eval）、`text_selection=first`、`image_size=256/text_len=64/tokenizer=siglip_text`、seed=42+rank 与 **`shuffle_buffer=10000`**（`model/config.py` 默认；不要误用导出工具常用的 0）。`export_eval_pooled_features.py` 当前 `augment=False`，因此导出的是确定性图像视图，而训练图像增强可能不同；必须把它标为“冻结初始化码”，不能声称与训练时 online pooled 码逐位一致，增强敏感性需单独实测。(b) 先导出一个明确有限窗口（例如实际 100 步×g=4 所需的 400 个 microbatch，另加余量）及 `--save-text-ids`，构建银行并用同一窗口 key 流执行 `--verify-keys`；目标为逐行/唯一 key **100%** 且无重复 key。由于 `mixture_iterator` 无限循环、shuffle 顺序依赖 datasets 实现，这只证明该有限窗口，不证明 29k 全量或后续随机流覆盖。(c) **全量唯一性检查已完成（本地 parquet，SHA256 `db49dea5…d7aa8`）**：29000 行、29000 个不同 image path、28996 个唯一首 caption/key；只有 2 个重复组、共 4 行多余重复。一组是 2 张不同图像共用 greyhound 描述（rows 5615/5931），另一组是 4 张不同图像共用 “Images are missing…” 损坏占位文本（rows 6650/8005/8011/14493）。因此 **caption-key 不能作为全量图像身份，当前构建器拒绝这些重复键是正确的**。可选修复只有两类：显式排除/屏蔽这 6 个风险行并固定过滤后数据规格（会改变原训练流，需预注册），或把银行身份改为稳定图像 path/id 并让训练 batch 传播该身份（需改数据管线与 key 契约）；不得用 caption 覆盖其中任意一张图。原始：`raw/flickr_train_caption_key_audit.json`。(d) 训练启动日志必须报告实际 `instance_retention_hit/rows`；若持续 miss，损失为精确零并应停止，不得把 bank size 当覆盖率。若以后改用当前配对冻结码 + 队列，必须重新推导常数解地板、B=1 梯度与 resume 并过 Lean。原始：`experiments/2026-12-14_c400-instance-collapse-attribution/raw/sng_gate0_stage1.json`。

**2026-12-15 正例/负例去重修复。** 初版负例从全银行均匀抽样，可能把该行自己的冻结码抽进负例；当仅 1 个负例时两个 logit 相同，CE=ln2 且梯度精确抵消。现 `lookup(..., return_indices=True)` 返回排序后的银行索引，`sample_negatives(..., exclude=...)` 对每个命中行在其余 \(K-1\) 码中有放回均匀抽样；全 miss 在抽样前直接返回零，因此 miss 的 -1 索引不会进入映射。信息报告的 `floor` 仍是 \(\ln(N_{\rm neg}+1)\)，但这是“候选数上限”而非保证可达的最小值：不同负例与正例一般不重合，且码间相似度非零。该修复改变了 SNG 的实际 logits 集合，Gate 0 中“全银行随机负例”的历史 CE 5.4704 不能直接当作新实现的数值基线；远程覆盖通过后须用去重实现重新做只读初始化读数，不扫 τ/负例数。

**2026-12-15 C500 数据 split 与覆盖口径修正。** 不再使用“29k 全表银行 + 同表 eval”的方案：远端真实 parquet 已核验 `/root/autodl-tmp/jepa_c405/flickr/flickr_train_28000.parquet` 与 `flickr_val_1000.parquet`，分别 28000/1000 个唯一 path、**交集 0**、图片缺失 0、首 caption 与原 29k 表逐行一致（SHA `c7bd7ab0…b170` / `0e1d40d6…354c`，原始审计存 C500 `raw/data_split_audit.json`）。因此正式 Gate 0 是 **train28k 全量银行**，val1k 不得加入银行；path-disjoint 不等于近重复场景/caption 已隔离，也不是外部域。`export_eval_pooled_features.py --all-rows` 支持单源一轮完整导出（禁止 limit、shuffle>0、skip>0 与非 first 文本），`build_instance_bank.py --verify-image-source` 用 Arrow `image.path` 要求银行与源集合**完全相等**：缺行或混入额外 val 行均 fail-closed。真实 29k 表上完整集合通过，删一行/加一额外行均被拒绝。该集合证明独立于 shuffle 顺序；实际训练窗口仍需 `--verify-keys` 与运行时 hit/rows，因为集合覆盖不证明跨 datasets 版本的行序一致。

**2026-12-15 负例与覆盖统计修正。** 初版每个 microbatch 都重置同一负例 seed，现改为 `seed + 1000003 * global_micro_step`，由 `global_micro_step` 确定性推进；resume 必须保持该计数。负例逐行排除自身正例后，stage1 fit4096、τ=.07、256 negatives、seed2026 的自身窗口采样 CE 重算为 **5.451892**（旧允许自身负例的 5.470402 不再作为新实现基线；这不是 held-out 或训练收益）。训练循环在 optimizer step 汇总全部 microbatch 的 hit/rows/coverage 与按 hit 加权的 CE/own_sim，避免 `stats_window.update` 只保留最后一个 B=1 microbatch；hit/rows/valid 在非诊断步也记录。C500 预注册已建立：同一冻结代码快照、新跑 control 与 SNG 两臂、100 步 B=1/g=4、唯一变量为 weight=.1 的银行项；主判据为 path-disjoint val 的固定目标商空间 CE/Δ 与新 control 的配对差，训练银行 CE 只作接通/记忆读数。真实导出与训练仍未启动。

**2026-12-15 接线复核（尚未远程执行）。** 导出须加 `--require-image-path --save-text-ids`，构建须加 `--identity image_path`；训练读取银行的 `identity_kind` 后自动开启原始结构保留，无需另加数据开关；目前仅支持通用 HF/parquet 图文流，ImageFolder/Flickr Entities 会在装配时显式拒绝，待其传播真实路径后再扩展。HF `Image(decode=True)` 会在流内变成 PIL，EXIF 转置副本还可能丢失 `filename`，因此身份模式在 `ds.shuffle` 前把图像列改为 `decode=False`，先记录原始 `image.path/image_id`，再用保留原 `mode` 的解码 feature 手动解码；默认流不 cast、不改变解码路径。内嵌图像 parquet 的 8 个循环样本在默认/身份流间逐像素、逐 caption 一致；真实 Flickr parquet 在本机用 mock 解码避开无权限远程图片后，`shuffle_buffer=10000` 的前 8 行文本顺序一致且 path 8/8 唯一。**这只验证本机 datasets 5.2.0 的实现；远程导出与训练必须使用同一代码版本、datasets 版本、rank seed 和 shuffle 设置，并在真实图片环境核对首批身份，不能把本机顺序对照当作远程覆盖证明。** 另修复三处口径/工具问题：SNG 文本查询固定为与导出相同的 masked-mean，不再随 `sample_pool_kind=attn/crossattn` 改变；`parts` 补回未加权 `instance_retention` 供训练日志读取；特征装载同时支持真正 NPZ 与历史 `torch.save` 字典（旧导出也常用 `.npz` 后缀），并由 `dev/common/ckpt.py` 共享。tiny 模型 B=1 命中行有文本梯度、全 miss 行梯度为 0、缺失 `image_keys` 报错，B=1/g=4 反传/裁剪/optimizer step 有限；现有数据与区域测试 34 项通过。上述均为机械契约，不是 SNG 收益证据。

**Lean。** `lean-math/LeanMath/Encoder/SourceNecessity.lean`（N1 `mutualInfo_nonneg`、N2 `excess_risk_eq_mutualInfo`、N3 `independent_no_source_gain`、N4 `residual_grad_nonzero`、N5 `dot_mulVec_orthogonal`），`lake build` 18710 jobs 通过。


**E5a 词表分层审计（2026-12-16，128 行，复用 C505 gate）。** 目的是检验“源必要性只在部分词上成立”这一可能：在 C505 的 all-mask query 内容 CE 上，按 166 词表把目标 token 分成内容词/功能词组，逐图计算 own/other/zero/zero_attn 四条件的逐 token CE 差，用图像簇 bootstrap 给 CI；启动门为 ≥64 图、≥\(+.02\) nat、CI 下界 \(>0\)、正 margin token ≥20%。实测 128 图、2381 个目标 token（349 个命中词表）：overall `other−own` \(=+0.00002\)（95% CI \([-0.00020,+0.00024]\)）、正 margin token 51.4%；`other_content` \(=-0.00004\)（\([-0.00030,+0.00022]\)）、`other_lexicon` \(=-0.00020\)（\([-0.00092,+0.00043]\)）；同位置的源**存在性**仍是 `zero−own` \(=+0.63\sim+0.72\) nat。⇒ 没有任何词表分层通过 E5b 启动门（裁决 `NO_TOKEN_STRATUM`），故**不训练 token 级源损失、不回到 source-margin 族**。这与本节主体一致：N1–N3 只保证 \(\Delta=I(T;S)\ge0\)，不保证内容效应在可测幅度上非零；该 ckpt 上内容/存在性之比约 \(10^{-4}\)，与 C505 区域读数的 \(1/1600\) 同量级。边界：donor 是下一张图、token↔词表匹配是近似（349/2381）、单 ckpt/seed，故只否定“这批词上存在可训练的内容信号”，不否定更强读出（闭集候选、任务内微调、reader↔词嵌入）下的内容效应。

---

<a id="sec-2.2.148"></a>
#### 2.2.148 词身份在 reader 输出处丢失，以及内容词辅助头（DEV，Lean A1–A3 已过；opt-in 已实现、λ=0 逐位等价；C525/C528/C533 三档预算后**关闭该族**）

**证据链（p0h，C407 README §11–§12）。** (i) 图像 token 的 mean-pool 池上多标签线性探针可恢复词级内容（macro AP $.284$ vs 基线 $.055$）。(ii) 但同一位置的 `txt_from_img` **reader 输出**预测真词：top-1 $.028$–$.075$、macro AP $.068$–$.082$，与随机置换标签的上界（top-1 $.047$–$.075$、AP $.066$–$.088$）**不可分**；同头的图像 mean-pool 天花板为 top-1 $.075$–$.113$、AP $.119$–$.133$，明显高于其置换上界。(iii) 固定 LM head 的词偏好在 own/donor/shuffle 下完全相同（$.722$，§2.2.129 实测）。三条合起来把瓶颈钉在 **reader**：图像池里还在的词身份，经过 query–source 汇聚 + 共享输出映射后被抹掉，而不是 LM head 不会用。

**机制（候选，未实现）。** 在 reader 输出上加一条**丢弃式**辅助头
$$
\mathcal L_{\rm cw}=\mathrm{CE}\big(U r_j,\; w_j\big),\qquad U\in\mathbb R^{V_c\times d},
\tag{130.1}
$$
$V_c$ 为训练集内出现 $\ge2$ 次的**内容词 id**（C407 当前为 42 类），$r_j$ 为被 mask 位置的 reader 输出；推理时不使用该头，只保留它对 reader 的训练效应。与 C312 的区别：C312 是 decoder 侧闭词表（16/35 词）cloze，且其数据门禁 G0b 未过；本机制是 reader 侧、开放内容词表、以"reader 输出丢失词身份"这条实测为前提。

**A1（容量/方向界；Lean `dot_add_orthogonal` / `ce2_orthogonal_irrelevant`）。** 由于 $\mathcal L_{\rm cw}$ 只通过 $\langle u_w, r_j\rangle$ 依赖 $r_j$，任何与 $U$ 的行空间正交的分量**不进入损失、也得不到梯度**：该头最多教 reader $V_c-1$ 个方向。这是硬上界——它解释了为什么辅助头可能提升词身份却不改善其他性质，也说明 $\lambda$ 不能替代主目标。

**A2（共模无关；Lean `ce2_common_shift`）。** 两类竞争时 $\mathrm{CE}=\log(1+e^{z_v-z_w})$，$z_w,z_v$ 同时抬升不改变损失；因此该头优化的是 §2.2.129 的 $2d$，不是共模 $c$。

**A3（方向一致；Lean `ce2_strictAnti` / `ce2_diff_monotone`）。** 真词分数抬升严格降低 CE，且沿 $u_w-u_{w'}$ 的抬升等价于把差坐标增大；因此辅助头的梯度方向与 §2.2.129 的 $d$ **同向**，但它绕过了 256k 词表 softmax 的先验主导——这正是"同样优化 $d$，主 CE 做不到"的原因。

**实现（opt-in，默认关闭；C525）。** `model/config.py` 新增 `content_word_head_enable/weight/ids`；`training/losses.py::content_word_head_loss` 在 `ce_valid` 位置上对 reader 输出做线性无 bias 分类（类别 = 固定 id 集合，当前 42 类）；`training/train.py` 建头并作为**独立 ckpt 键**保存（不进 `model.state_dict`，旧 ckpt 兼容），只支持 `cross_text_gen_point=reader`，多卡直接 fail-closed。冒烟（tiny、char、B=2、2 步）：`λ=0` 时 361 个 model 张量**逐位相同**且整行 step 日志逐字相同；`λ=1` 时 `V_c=8`、`rows=6`、`top1=0/0`、`ap=.696→.390`、U 已离开初始化；空 ID 集合时 `rows=0`、项恒零且权重与关闭臂逐位相同。这些只证实现可运行与开关等价，**不证机制有效**。

**C525 实测（2026-12-15，p0h，两臂各 100 步，B=1/g=4）。** A 对照 / B（λ=1）均 EXIT=0、step=100；`cross_txt` 末 20 步 $5.576/5.632$（$.056$ nat，在 G3 的 $.10$ 内），步时 $4.32/4.18$ s。**G1 两臂都不过**：held-out 42 类 top-1 均为 $.0472$（同臂置换上界 $.0849$），B 的 macro AP $.0701$ 仍低于置换 AP 上界 $.0762$。**G2 也不转正**：B 的固定 LM head $\delta$ 在 skip0 为 $-.1292$（row-CI $[-.2460,-.0189]$）、skip32 为 $-.0551$（CI 跨 0）；A 为 $+.0023/-.0181$（均跨 0）。按预注册落 `negative` 分支。

**这个负结果首先是一次密度不足的检验。** 训练期 `content_word_head_rows` 全程均值只有 $0.80\to1.17$，100 步合计 **101 行**；42 类分类器只见到约 100 个样本，训练 top1 停在 $.09$–$.11$，与"每步 1 个样本"一致。用训练同款 tokenizer 在 4096 条 caption 上按 **token id** 统计，42 个 id 只覆盖 **9.0%** 的 token（初版按词型统计得到的 $.538$ 是错的：词型不等于 SentencePiece 单 token）；按 $4\times9.75\times.09$ 估算约 3.5 行/step，与实测同量级。因此瓶颈是两个乘子——每步 masked 位置数与类别集的 token 覆盖；后者可在不改主目标的前提下修（取覆盖 30% 的 1151 类 ⇒ 约 11.7 行/step，C526）。因此本节能支持的结论仅限"在 B=1、当前 mask 密度、100 步预算下该辅助头未恢复词身份、也未让固定 head 的 $\delta$ 转正"；不支持"reader 侧辅助监督不可行"。要检验后者，需先把有效行数提到可学量级（每样本多个 masked 位置），而那会改变主跨模态 CE，必须另立对照臂与预注册。

**三档预算的收敛结果与关闭。** C525（100 步/101 行）、C528（300 步/290 行）、C533（900 步/796 行）用同一 42 类、同一 λ=1、同一 mask 协议，只加预算：

| 实验 | 步数 / 有效行 | G1 top-1（置换上界，多数类 .0660） | G2 固定 head δ（skip0 / skip32） | 健康 |
|---|---|---|---|---|
| C525 | 100 / 101 | A .0472、B .0472（.0849） | A +.0023 / −.0181；B **−.1292** / −.0551 | — |
| C528 | 300 / 290 | A .0377、B .0755（.0566），CI 下限 .0303 | A −.0731 / −.0586；B **−.0063** / −.0259 | PR/d 比 .577 |
| C533 | 900 / 796 | A .0377、B **.0943**（.0566），CI 下限 .0476 | A −.1039 / −.0212；B **+.1182 / +.0843**，CI 均含 0 | PR/d 比 **.371**、`cross_txt` +.1135 |

形状上，辅助头确实把固定 head 的 δ 从 C525 的 −.129 一路推到 C533 的双窗正值，G1 的 top-1 也从 .047 升到 .094；但**没有任何一档过门**：G1 的 CI 下限始终低于多数类 .0660（106 个 eval 位的分辨率约 $.0094$），G2 的 CI 全部跨 0，且代价随预算放大——token PR/d 比降到 .371、`cross_txt` 升 +.1135 nat。两者都越过预注册的健康门（≥.6×、≤+.10 nat）。

因此按 C533 预注册的"最后一次预算扩展"条款**关闭该族**：不是"再多跑就能成"，而是"方向对但代价超门"。后续若还要碰 reader 的词身份，不能再走"同一条 reader 输出上加大权重/加步数"的路，必须改变读出结构（例如在 attention logits 上做可学习的稀疏选择），并先给出与本节 A1 类似的方向上界与代价界。

**三档预算的收敛结果与关闭（C525/C528/C533）。** 同一 42 类、同一 λ=1、同一 mask 协议，只加预算：

| 实验 | 步数 / 有效行 | G1 top-1（置换上界；多数类 .0660） | G2 固定 head δ（skip0 / skip32） | 健康 |
|---|---|---|---|---|
| C525 | 100 / 101 | A .0472、B .0472（.0849） | A +.0023 / −.0181；B −.1292 / −.0551 | — |
| C528 | 300 / 290 | A .0377、B .0755（.0566），CI 下限 .0303 | A −.0731 / −.0586；B −.0063 / −.0259 | PR/d 比 .577 |
| C533 | 900 / 796 | A .0377、B .0943（.0566），CI 下限 .0476 | A −.1039 / −.0212；B +.1182 / +.0843（CI 均含 0） | PR/d 比 **.371**、`cross_txt` **+.1135** |

形状上，辅助头把固定 head 的 δ 从 C525 的 −.129 推到 C533 的双窗正值，G1 top-1 从 .047 升到 .094；但**没有一档过门**：G1 的 CI 下限始终低于多数类（106 个 eval 位，top-1 分辨率 ≈$.0094$），G2 的 CI 全部跨 0，且代价随预算放大——token PR/d 比掉到 .371、`cross_txt` 升 +.1135 nat，两者都越过预注册健康门（≥.6×、≤+.10 nat）。

因此按 C533"最后一次预算扩展"条款**关闭该族**：结论不是"再多跑就能成"，而是"方向对但代价超门"。后续若还要碰 reader 的词身份，不能再在同一个 reader 输出上加权重/加步数，必须改读出结构（例如在 attention logits 上做可学习的稀疏选择），并先给出与 A1 类似的方向上界与代价界。

**三档预算的收敛结果与关闭（C525/C528/C533）。** 同一 42 类、同一 λ=1、同一 mask 协议，只加预算：

| 实验 | 步数 / 有效行 | G1 top-1（置换上界；多数类 .0660） | G2 固定 head δ（skip0 / skip32） | 健康 |
|---|---|---|---|---|
| C525 | 100 / 101 | A .0472、B .0472（.0849） | A +.0023 / −.0181；B −.1292 / −.0551 | — |
| C528 | 300 / 290 | A .0377、B .0755（.0566），CI 下限 .0303 | A −.0731 / −.0586；B −.0063 / −.0259 | PR/d 比 .577 |
| C533 | 900 / 796 | A .0377、B .0943（.0566），CI 下限 .0476 | A −.1039 / −.0212；B +.1182 / +.0843（CI 均含 0） | PR/d 比 **.371**、`cross_txt` **+.1135** |

形状上，辅助头把固定 head 的 δ 从 C525 的 −.129 推到 C533 的双窗正值，G1 top-1 从 .047 升到 .094；但**没有一档过门**：G1 的 CI 下限始终低于多数类（106 个 eval 位，top-1 分辨率 ≈$.0094$），G2 的 CI 全部跨 0，且代价随预算放大——token PR/d 比掉到 .371、`cross_txt` 升 +.1135 nat，两者都越过预注册健康门（≥.6×、≤+.10 nat）。

因此按 C533"最后一次预算扩展"条款**关闭该族**：结论不是"再多跑就能成"，而是"方向对但代价超门"。后续若还要碰 reader 的词身份，不能再在同一个 reader 输出上加权重/加步数，必须改读出结构（例如在 attention logits 上做可学习的稀疏选择），并先给出与 A1 类似的方向上界与代价界。

**边界（诚实）。** (a) A1–A3 是代数与单调性，不证可达、不证泛化、不证 LM head 的源必要性会因此改善。(b) 42 类是样本量所限；类别集变化会改变"教哪些方向"，跨 ckpt 不可比。(c) 辅助头与主 CE 竞争同一 reader 输出，可能只把 42 个方向教好而牺牲主任务；必须同时报主 CE、token PR/rms 与步时。(d) 推理不用该头，所以任何收益都必须体现在**固定 LM head** 的 held-out 读数上，不能以辅助头自身准确率代替。(e) 未实现、未训练、不改默认；100 步对照须另立预注册。

**Lean（已过）。** `lean-math/LeanMath/Encoder/ContentWordHead.lean`：`dot_add_orthogonal`、`ce2_orthogonal_irrelevant`（A1）、`ce2_common_shift`（A2）、`ce2_strictAnti` / `ce2_diff_monotone`（A3）；`lake build LeanMath.Encoder.ContentWordHead` 通过并已 import，无 `sorry`、无新公理。

**定位更新（2026-12-16，C407 §13 五段拆解，只读）。** 把 `CrossModalReader` 前向拆成 `src_mean → attn_h（out 前）→ out_h（尾部前）→ reader（完整输出）` 四段，外加 `meanpath`（把 `src_mean` 直接送 `out→norm1→mlp`），同协议（fit/val/eval 311/66/141 位、42 类、3 种头、800 步）逐段做词身份多分类。held-out macro AP（线性）：`src_mean` $.124$、`attn_h` $.118$、`out_h` $.114$、`reader` $.068$（多数类 top-1 $.066$、prevalence $.024$）、`meanpath` $.149$；三种头排序一致，尾部重放自检误差 $0$。

三点结论：(i) 丢失发生在 **`out_h → reader`**（q 残差 + `norm1` + `mlp`）这一段，**不是** attention 加权、也不是 qkv——若加权把身份摊平，`attn_h` 就应已掉到 $.068$ 水平；(ii) 尾部并非固定破坏性映射（`meanpath` 反而升到 $.149$），故准确说法是「位置特定的 attention 消息 × q 残差 × LayerNorm × MLP 交互后，身份对线性/浅非线性读出不可见」；(iii) **C525 的辅助头恰好挂在本表最差位点 `reader`**，因此“辅助头 100 步没恢复词身份”与“挂载点已无身份”是同一件事，不能推出“辅助监督不可行”。边界：106 个 eval 位下 `out_h` 与 `reader` 的 CI 相交（$[.103,.191]$ vs $[.062,.119]$），归因靠三头一致排序而非 CI 分离；「读出不可见」不等于 decoder 用不了（但固定 LM head 源盲与 $\delta<0$ 表明当前实现确实没用上）。

**这条更新改变的是候选方向，不是门禁。** 若继续走 reader 词身份，下一候选只能是**尾部之前（`out_h`）的旁路读出**（或等价的 `query_residual_scale` 主导性修复），并须先给出与 A1 同类的方向上界（旁路最多把哪一层身份接到 decoder、代价与 PR/rms 界）与 Lean 证明后才能实现；禁止再在 `reader_out` 上加权重或加步数。

---

<a id="sec-2.2.149"></a>
#### 2.2.149 源必要内容对比项（SNC）：把 C529 的双差测量写成损失（DEV，Lean S1–S9 已过；C535/C569/C573 均有 margin 增量，但 C573 两 seed 谱/秩门失败、seed43 n4 控制尾部失败；不转默认）

**证据起点（C529，只读，`p0h_s400`，54 张合成计数图；[报告](../experiments/2026-12-15_c529-count-source-gate/README.md)）。** 三件事同时成立：(i) 计数在 pooled 图像 $Z$ 上 3 类留出线性可读性 **1.000**，在**不经过 decoder** 的 reader 注意力消息与 reader 输出（即 decoder 输入）上同样 1.000（54/54，置换 p95 .59）⇒ **信息到达了 decoder 输入**；(ii) decoder 侧 own 相对无源只把 CE 抬高 $+0.040$ nat（$0.59\%$ CE，未过 §2.2.125 的 L1 门槛 $.05$ nat/$1\%$），且这个位移几乎不落在候选词 margin 上（$0.0000\pm.025$）⇒ 源效应主要是**电平**；(iii) 内容双差（换「不同答案」图 vs 换「同答案」图）在 CE 上 $+0.0001$ nat（CI $[-.0002,+.0004]$）、在 margin 上 $+0.0000$（CI $[-.0003,+.0004]$），而同位置先验间距是 **$2.01$ nat**；局部增益 $\|\partial\,\text{margin}/\partial x\|$ 中位 $0.026$ nat/单位、内容位移 $0.83$ ⇒ 约 $5\times10^{-4}$ nat，翻转先验需约 $3.8\times10^3\times$ 增益。

**这条证据排除两个更简单的解释。** §2.2.125 N3 说任务独立时任何 decoder 都造不出间隔；但 C529 的 R1 已测到 $I(T;S)>0$ 在 reader 输出上完全可读，所以**不能**用「任务不源必要」解释空结果。另一方面，§2.2.129 O7/O8 已证源效应分解为共模 $c$ 与差分 $d$、只有 $d$ 改变 $p(w')/p(w)$；C529 的 own−zero 位移正是共模（margin 不动、CE 动）。⇒ 剩下的唯一可动点是**增益**：decoder 必须把已在输入处的差分信号放大到能压过先验的量级。本节给出为此设计的损失与它的一阶性质。

**定义（149.1）。** 同一 query（全 mask）、同一位置 $j$、同一候选对 $(w,w')$，源 $s$ 的 logits 为 $z_s\in\mathbb R^{V}$，记

$$
M_s:=z_{s,w}-z_{s,w'},\qquad
\Delta:=M_{\text{own}}-M_{\text{donor}_{\neq}},\qquad
\Delta_{\rm ctl}:=M_{\text{own}}-M_{\text{donor}_{=}},
\tag{149.1}
$$

其中 $\text{donor}_{\neq}$ 是**答案不同**的另一张图，$\text{donor}_{=}$ 是**答案相同**的另一张图。源必要内容对比项为

$$
\mathcal L_{\rm SNC}=\mathrm{relu}(\tau-\Delta)\;+\;\mathrm{deadzone}_\varepsilon(\Delta_{\rm ctl}),
\qquad \mathrm{deadzone}_\varepsilon(x)=\mathrm{relu}(x-\varepsilon)+\mathrm{relu}(-x-\varepsilon).
\tag{149.2}
$$

第一项要求「正确答案的源比错误答案的源更支持 $w$ 至少 $\tau$ nat」；第二项是**控制项**：own 与同答案 donor 的 margin 差不该超过 $\varepsilon$，它把「own 与别的图不同」这类身份/新颖度响应与真正的答案内容分开。

**S1（先验精确相消；Lean `contentContrast_add_bias`）。** 对任意源无关偏置 $b\in\mathbb R^V$，$\Delta(z_o+b,z_d+b)=\Delta(z_o,z_d)$。词频先验与模板偏置在四个 margin 里各自出现两次并相消，故 $\mathcal L_{\rm SNC}$ 不含任何可被先验直接降低的项（与 §2.2.129 O1/O2 同源）。

**S2（共模盲；Lean `contentContrast_zero_of_common_mode`、`common_mode_loss_floor`）。** 若两源在两个候选坐标上的效应相同（$z_{d,w}-z_{o,w}=z_{d,w'}-z_{o,w'}$，即只有「有源」这一信息），则 $\Delta=0$，损失停在 $\tau$。⇒ 任何 presence/电平通道都**不能**降低第一项；这与 C529 实测（margin 位移 $0$、CE 位移 $+.04$）一致。

**S3（源无关下限；Lean `source_independent_loss` / `source_independent_loss_pos`）。** 若 decoder 完全忽略源（$z_{\rm own}=z_{\rm donor}$），则 $\Delta=\Delta_{\rm ctl}=0$、$\mathcal L_{\rm SNC}=\tau>0$。⇒ 该损失不是软偏好：**不读源的解严格为正**。

**S4（身份捷径也过不了；Lean `identity_shortcut_floor`）。** 若源效应只是一个「own 与非 own」的身份量 $\kappa$（两个控制源都取 $0$），则 $\Delta=\Delta_{\rm ctl}=\kappa$，

$$
\mathcal L_{\rm SNC}(\tau,\varepsilon;\kappa,\kappa)=\mathrm{relu}(\tau-\kappa)+\mathrm{relu}(\kappa-\varepsilon)+\mathrm{relu}(-\kappa-\varepsilon)\;\ge\;\tau-\varepsilon ,
$$

且当 $0<\varepsilon\le\tau$ 时最小值恰为 $\tau-\varepsilon$（在 $\kappa\in[\varepsilon,\tau]$ 上取到）。⇒ 身份/新颖度捷径最多把损失降到 $\tau-\varepsilon>0$，**不能**到零；这正是第二项存在的理由（没有它，$\kappa\ge\tau$ 就能满足第一项）。

**S5（零点集 = 选择性；Lean `sncLoss_eq_zero_iff`）。** $\mathcal L_{\rm SNC}=0\iff \Delta\ge\tau\ \wedge\ |\Delta_{\rm ctl}|\le\varepsilon$。⇒ 「训练到零损失」在本协议下等价于 C529 的 L2 判据（内容双差达到 $\tau$）加上控制项约束，不需要额外口径。

**S6（反号与不变量；Lean `contentContrast_antisymm` / `contentContrast_swap_words` / `contentContrast_double_swap`）。** 只换源或只交换候选词都使 $\Delta$ 反号，两者同时交换则不变（$\Delta$ 是「源 $\times$ 词」的交叉差分）。⇒ 常数解或对称解无法同时满足两个方向；验收可以成对报告。

**S7（log-odds 读法；Lean `odds_ratio_of_contrast`）。** 温度 1 的二候选 softmax 下 $\log\frac{p_s(w)}{p_s(w')}=M_s$，故 $\Delta\ge\tau\iff$ own 的 odds 至少是 donor 的 $e^{\tau}$ 倍。⇒ $\tau$ 有直接的概率含义，可按「至少 $e^\tau$ 倍」选值。

**S8（可达性/增益界；Lean `gain_lower_bound`、`unreachable_of_gain_small`）。** 若内容位移为 $X$（$\|x_{\rm own}-x_{\rm donor}\|$）、decoder 沿内容方向的增益为 $\gamma$，则 $\Delta\le\gamma X$；要 $\Delta\ge\tau$ 必须 $\gamma X\ge\tau$，即 $\gamma\ge\tau/X$。⇒ 「想要多大的 $\tau$」直接换算成「需要多大增益」，这是可测的（C529：$\Delta_{\rm 实测}\approx5\times10^{-4}$，$\tau=0.5$ 需约 $10^3\times$ 放大）。

**S9（尺度绑定；Lean `contentContrast_scale`）。** $\Delta(cz_o,cz_d)=c\,\Delta(z_o,z_d)$，故 $\tau$ 只能在**部署温度**下解释，跨温度不可比（与 §2.2.129 O4 一致）。

**实测校准（把 $\tau,\varepsilon$ 定成可预注册的数，不靠调参）。** C529 在同一位置测得：$\Delta$ 的 95% CI 半宽约 $4\times10^{-4}$ nat ⇒ 该位置上的「观测噪声」；own−同答案 donor 的 $\Delta_{\rm ctl}$ 中位 $\approx0$、CI $\pm.025$ nat ⇒ 取 $\varepsilon=0.05$ nat（约两倍）。训练目标 $\tau$ 取 **$0.5$ nat**（先验 $2.01$ 的四分之一，对应 $e^{0.5}\approx1.65$ 倍 odds）：它小到不要求一步跨过先验，大到远超当前噪声上限；若 100 步内 $\Delta$ 单调上升但未达 $\tau$，延到 300 步再看趋势，不改 $\tau$。

**训练协议（C535 已运行；以下为原始草案，实际 512 张训练图、all-update、dense CE 以 C535 配置为准）。** 数据用 C529 的计数渲染器（2/3/4 个同色圆、caption `there are {two|three|four} circles`，答案词单 token）：训练 54 张，**另用不同 seed 的 54 张作 held-out**，held-out 只评估、不参与 donor 选择。每个训练样本展开 3 源（own、successor donor、crc32 同答案 donor），stack 成 $B=3$ 的 reader 前向与一次 decoder 前向，只读 3 个答词位；损失逐样本，**不需要跨样本统计**，故 $B=1$ 直接成立（$g=4$ 累积）。A 臂 $\lambda=0$（逐位相同的 loader）、B 臂 $\lambda=1$，其余配方相同；100 步，seed 固定。GPU 侧只增加 2 份 cross-text 前向（3× 该项代价），全部走既有 SDPA/linear，无新 kernel、无同步点。donor 从当前 batch / replay 抽，不做全量假设。

**验收门（原始草案；其中 G1/G3 的正号不适用于 SNC，C535 结果段已更正）。** G1（机制）：held-out 上 $\Delta$（LLR 双差）$\ge 0.01$ nat（C529 上界 $4\times10^{-4}$ 的 $25\times$）、图聚类 95% CI 下界 $>0$、$\ge70\%$ 对为正；G2（不退化）：R1 仍 $\ge0.9$、L0 仍 $1.0$、PR/d 不低于 A 臂 $0.9\times$、主 CE 不劣于 A 臂 $+0.05$ nat；G3（对照）：A 臂同协议下 $\Delta\le0.001$ nat；G4（排除电平）：B 臂 own−同答案 donor 的 $\Delta_{\rm ctl}$ 留在 $|\cdot|\le\varepsilon$，且 own−zero 的 CE 位移不上升。失败分支：G1 不过但 loss 下降 ⇒ 损失被控制项或记忆满足，改看 held-out 与重采样 donor；G1 过但 G2 不过 ⇒ 内容增益与反塌缩/主任务冲突，须先解决冲突再放大。

**备选方案比较（为什么是这一条）。** (i) **整句/答词 CE 或 own−zero**：能被共模满足（§2.2.129 O7/O8、C529 实测 margin 位移 $0$、CE 位移 $+.04$），S2 直接说明它降不到零；(ii) **只保留第一项（own vs 不同答案 donor）**：S4 说明身份/新颖度捷径 $\kappa\ge\tau$ 就能满足它，故必须带控制项；(iii) **softplus($\tau-\Delta$) 替代 hinge**：软版本在 $\Delta>\tau$ 后仍持续推高 margin，容易放大尖锐度并撞上 §2.2.144 的先验/温度问题；hinge 在达标后梯度为零，零点集由 S5 精确刻画，更可控；若实测梯度过稀，再单独预注册软版本；(iv) **batch 内 InfoNCE / 大 $K$ 闭集**：需要跨样本负例，与 $B=1$ 的机器人底线冲突（负例只能来自同 batch 时 $B=1$ 无定义）；本项是**逐样本**的，$B=1$ 天然成立；(v) **冻结码本生成（SNG-AF）**：目标是实例身份、$K$ 大、需要外部码本与命中级；SNC 只做属性内容、$K=2$、无外部制品，作为最小可判仪器更合适，两者可并行不互斥。

**与 §2.2.125 SNG-AF、§2.2.129 的关系。** SNG-AF 是实例身份的冻结码本生成项（大 $K$、商空间、按样本键索引），修的是 $Z$ 的实例身份；SNC 是属性内容的二元候选对比，规模小、判据直接，修的是 decoder 的**增益**。N2/N3 仍是任务级前置：若任务本身 $I(T;S)=0$，SNC 的下限同样是 $\tau$，不会凭空造信号；而 C529 已用 R1 证明该任务在此 checkpoint 上 $I(T;S)>0$，因此适用 SNC 而不是「换任务」。

**实现与冒烟（C534，2026-12-15；opt-in、默认关闭）。** `model/config.py` 的 `snc_*` 六字段 + `snc_answer_ids_from_spec`；`model/optin/source_margin.py::SncDonorBank`（图像 Z + valid + 答案 id 的 FIFO，buffer 非持久化、不进 ckpt，`match` 确定性）；`model/jepa.py::commit_snc_donor`；`training/losses.py::snc_content_loss` 与 `forward_losses` 接线；`training/train.py` 的 CLI/cfg/`world_size=1` fail-closed/答案 id 注入。CPU 冒烟（`experiments/2026-12-15_c534-snc-loss-smoke/`，tiny、B=3 与 B=1/g=4）：`weight=0` 两条路径损失与参数**逐位相同**（最大参数差 0.0）；队列空时损失是连接计算图的精确零且反传梯度为 0；一次入队后 `pairs=3`、`loss=0.4618`、`Δ=0.2063`、`Δ_ctl=0.2161`，reader/decoder 梯度 L1 为 10.15/3.47；B=1 冷启动 `grad_norm=0`、预热后 `grad_norm=5.05` 且单对损失与 (149.2) 精确相符；`train.py` 2 步 returncode=0、ckpt 内无 donor 队列表。冒烟期间修掉三个接线缺陷：`gate_factor` 缺 `snc`（contrib 归因 KeyError）、冷启动零未接计算图、`parts` 同名键被 detach 版本覆盖。**数据前置条件：样本间至少要存在 2 个不同答案 id**（否则永远没有 donor≠；C534 的 char 语料正因此 `snc=0.000`）。**2026-12-16 逐行 gather 审计修复。** `text_reconstruction_loss` 只返回 `ce_valid` 位置的二维 logits `[M,V]`。own 分支按 `row_in_logits` 取每个答案位，而旧 donor 分支写成 `logits[:,w]-logits[:,wp]`；当 `n_pairs>1` 且各候选 id 不同，`w/wp` 是向量，这会产生 `[n_pairs,n_pairs]` 并与 `[n_pairs]` 的 own margin 广播，**不是** (149.2) 的逐源、逐候选差。`n_pairs=1` 时不暴露，`n_pairs=3` 时形状可广播且旧 C534 冒烟数字有限，因此“能跑”不能证明索引正确。现改为显式 `rows=arange(n_pairs)` 后 `logits[rows,w]-logits[rows,wp]`，并校验 `logits.shape[0]==n_pairs`；两样本、不同候选 id 的 `/tmp` 合成用例已核对 own/diff/same 与总损失逐行公式及有限反传。旧冒烟的 Δ/Δ_ctl/loss 数值不得作为正确机制读数；$\tau/\varepsilon/\lambda$ 未做扫描，C535 的训练证据见下。

**C535 百步 A/B（2026-12-16，0.3B、B=1/g=4、seed42、512 张计数训练图、held-out C529 54 图）。**
两臂 EXIT=0、step=100，唯一配置差别为 `snc_weight=0/1`；代码含上述逐行 gather 修复。
**符号必须先核对**：C529 汇总的 \(D_{\rm llr}=M_d-M_s\) 与 SNC 直接量
\(\Delta=M_o-M_d\)、控制量 \(\Delta_{\rm ctl}=M_o-M_s\) 满足
\(D_{\rm llr}=\Delta_{\rm ctl}-\Delta\)。SNC 成功时 \(D_{\rm llr}<0\)，
原 C535 预注册要求 \(D_{\rm llr}\ge+.01\) 是方向错误；C529 原始“换源”问题的正号
不能直接搬到 SNC 训练门。按逐目标 records 与 4000 次 bootstrap：

| 量 | A control | B SNC | B−A |
|---|---:|---:|---:|
| \(\Delta\) | .4757 [.3815,.5722] | .6744 [.5983,.7517] | **+.1987 [+.1335,+.2659]** |
| \(\Delta_{\rm ctl}\) | −.0020 | −.0006 | +.0014 [−.0132,+.0165] |
| \(D_{\rm ce}=CE_d-CE_s\) | .2826 | .2425 | −.0401 [−.1133,+.0303] |

p0h 初始 ckpt 用同一 C529 脚本重评为 $D_{\rm llr}=0.0000$、$\Delta\approx0$，故 A 的 .476 是 100 步训练所得而非评估漂移；按原预注册 G3（A 的 |D_llr|≤.001）仍失败，decision tree 同时落入 INSTRUMENT_DRIFT 与 TRADEOFF，主门符号错误须在新预注册更正。A/B 的 Δ 均 54/54 为正，B−A 有 72.2% 目标改善；故 **SNC 在普通 dense-CE 已获得的强源效应上
再增加 margin**，不是“SNC 首次创造源消费”，也不是所有 CE 指标都改善（D_ce 的 B−A 跨 0）。
稳定性：末 20 步 cross_txt B=.2167 对 A=.2459；但 grad_norm 均值 5.07 对 1.68，
图像 z_std 比 .867（低于预注册 .9），图像 token PR 约 .776×，zero-invalid CE 5.68 对 2.87。
无 NaN，R1/L0 两臂均 1.0。由于 `modality_update_mode=all` 且每臂重新编码，
该结果是**全模型训练后的 reader→decoder 通路增量**，不是 decoder-only 因果隔离。
裁决为 **TRADEOFF / MECHANISM_INCREMENT**：不延长到 300 步、不扫 τ/ε/λ、不转默认；
若重开，先用 text-only/冻结图像与 shared core 的同协议对照隔离归因，并另预注册稳定性门。只读归因（records+z_cache，无 GPU）：own/diff/same 的全词表 LSE 在 A/B 内几乎相同、B−A 仅 +.025 nat，Δ 不是分母效应；B−A 的正确词坐标差 dw=−.036（CI 跨 0），错误词坐标差 dv=−.235 [−.252,−.217]，增量主要来自压低错误答案词。图像侧 B/A：eval pooled std .885、within-class .851、pooled PR/d 与 rank99≈不变（38→36）、死维 0，但 token PR/d .780，逐维 std 比中位 .887、q05 .444，属逐维重加权+局部变异收缩而非秩坍塌；z_std 在 step50 后才低于 A。新预注册 C573 改用 Δ 正向主端点、B−A 配对、seed42/43、expanded held-out n=246（MDE80≈.045）并加入 PR/rank/死维门。

**C573 两 seed 确认性复现（2026-12-16，[报告](../experiments/2026-12-16_c573-snc-count-v2/README.md)，246 个 rep≥18 新目标，3000 次 count 分层目标簇 bootstrap）。**
四个 100 步 run 均完成，A/B 的 ckpt cfg 唯一差异为 `snc_weight=0/1`；p0h 在 300 目标上的阴性对照为
\(\Delta=+.000499\)、\(D_{\rm llr}=-.000490\)，通过 `.001` 门。主结果：

| seed | A Δ | B Δ | B−A Δ [95% CI] | 目标改善比例 | Δctl B−A [95% CI] |
|---|---:|---:|---:|---:|---:|
| 42 | .0766 | .7891 | **+.7125 [+.7042,+.7205]** | 246/246 | −.0006 [−.0084,+.0070] |
| 43 | .0537 | 1.2406 | **+1.1870 [+1.1694,+1.2039]** | 246/246 | −.0202 [−.0396,−.0024] |

两 seed 的 G1（均值 ≥.05、CI 下界>0、≥70% 正）与 G2（B 绝对 Δ≥.01、CI>0、≥70% 正）均过；
但 **G3 两 seed 均失败**：token PR/d 末 20 步分别为 A 的 .689×/.724×，expanded eval pooled rank99
76→65、73→50（.855×/.685×），均低于 .90×；死维仍为 0、R1/L0=1.0，cross_txt 未超 A+.05。
seed42 另有 z_std_img=.774×A、own CE B−A=+.0631，也未过；seed43 的 z_std=.932×A、own CE 改善。
**G4：seed42 过；seed43 的 median|Δctl|=.0498 过、q90=.2393>.20 失败**，尽管其 B−A 平均 Δctl
等价 CI 仍在 [−.05,+.05]。失败集中在 n4：seed43 n4 的 median/q90 |Δctl|=.141/.367，32.9% 目标 >.20，
而 n2/n3 为 0%/3.7%。按冻结 decision tree，G1/G2 过但 G4 失败 ⇒ **IDENTITY_SHORTCUT**；
若单看其余门，两 seed 都是 **MECHANISM_WITH_COST**。这不是“所有类别均出现身份捷径”的证据，
也不是无代价的内容增益。

**G3/G4 的只读归因（2026-12-16 追加，[报告 §5.1–6/§8.1](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
G3 的 total rank99 下降不能直接等同于类内秩坍塌：pooled 总协方差分解给出类内 rank99
93→89（seed42）/93→92（seed43），而类间/总迹能量 .510→.632/.554→.807、top1 份额
.403→.570/.459→.774；seed43 总迹×1.74、类间迹×2.53。即总 rank99 主要被 count 类均值方向的
能量集中拉低。但 token 全局 PR 仍 .688/.724×A、sequence-within PR .744/.776×A，局部中心能量
下降而 token 平均能量上升，故局部变化收缩与方向集中仍真实存在。seed42 own CE +.063 也集中在
n4（+.639），其 own/diff margin 都更负，Δ 更多来自压低 diff；seed43 n4 own CE 改善 .493。
因此不能用同一个 Δ 推断两 seed 的 own 答案都改善。

G4 的形态不是 S4 经典的单向 own−same 身份增益：seed43 n4 尾部 27 个 |Δctl|>.20 中 11 正、16 负，
mean Δctl≈−.046；实为**同 count 不同图像的 margin 场离散度放大**（n4 own margin sd
.0075→.2004，donor .0063→.1610，二者相关≈.01）。固定 count/query/候选对时同一图像的
own 与 same-donor margin 逐位一致，故可重建全部有序对：seed43 n4 的 9900 对 q90|Δctl|=.459、
36.4%>.20，seed42 n4 q90=.184、7.9%>.20；不是 CRC 抽样碰巧选中少数坏 donor。
C569 固定图像/shared 后 n4 全有序对 q90 仍为 .248/.413（两网格），说明文本 reader/decoder
通路足以产生该现象，不能只归因于图像漂移。pooled 距离与 |Δctl| 仅中等相关，训练 donor
覆盖/方向 exposure/逐行 hinge 未记录，因此“FIFO 首个同答案 donor 覆盖不足”和“decoder 对
局部 token 方向的增益放大”仍是待复查假说，不是已证根因。复查应先做零训练的 margin 场、
源交换/位置置换与局部增益探针，再决定是否新预注册 donor 轮换或文本隔离短训；不应直接对
total/pooled rank99 加惩罚，因为其下降可能包含有益的类间分离。

**P1 零训练扰动探针（2026-12-16 追加，[报告 §6.1](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
同一 ckpt、同一冻结评估器与 z_cache，只改源 Z：`perm`（valid 内置换 token 顺序）、`pooled`
（全部 token 换成 pooled 均值）、`gauss`（按 token 均值/协方差重采样）、`scale±5%`。三条读数：
(i) `perm` 相对 `identity` 的最大 |Δmargin| ≤3.3e-6，与浮点噪声同阶——这不是训练结论而是结构事实，
`model/representation.py` 的 `_attend` 对源位置 j 求和并按有效数平均，源侧无位置编码，
故 reader 对源 token 顺序天然置换不变；这排除了「G3 的局部 token PR/位置中心能量下降通过空间排布
作用于 margin」这一通路，局部谱变化只能经由 order-free 的 token 分布（均值/协方差/高阶矩）起作用。
(ii) n4 margin 场的载体随 SNC 改变：A 臂几乎完全由 pooled 均值解释（pooled 后 sd 比 .91–1.00），
B 臂 seed43 n4 的 pooled 仅保留约 17% 方差（sd 比 .41）、\|Δctl\|>.20 配对 32/100→7/100，
overall q90|Δctl| 由 .228 降到 .112；按一/二阶矩重采样（gauss）仍保留约 62% 方差与 .206 q90
（n4 配对 31/100 仍过 .20）。seed42 同方向但更弱（pooled 后 sd .80×，overall q90 .105→.094）。
边界：gauss 是单次随机重采样，会引入采样方差甚至使 sd 超过 identity（s42 B n4 .088>.084，
s43 B n2 .044>.022），故均值/协方差/残差份额只能作描述性分解，不是严格正交分解；
seed43 B 的 n2/n3 也出现 pooled 均值塌落与 gauss sd 放大，n4 只是绝对尾部最大。(iii) 所有扰动下两选一 margin 符号在每臂每 count 上不变，因此 G4 的
`|Δctl|` 尾部对应的是**同答案源给出的置信幅度离散**，而非答案翻面；n4 的径向有限差
dm/d(相对尺度) 由 A 的 −.004/+.002 升到 B 的 +.184/+.649，说明源范数方向的增益也被放大，但单个
±5% 尺度扰动只造成约 .032 的 margin 位移（约 sd 的 16%），不是主因。边界不变：pooled/gauss 是破坏性扰动而非「无信息源」对照，
只定位载体不解释训练因果；G4 的预注册判据与 `IDENTITY_SHORTCUT` 裁决不改，若要区分「幅度离散是否
等同捷径」必须另立预注册，把 |Δctl| 离散与符号正确率、均值偏移分开验收。

**P1 补证：VJP 能量集中与 exposure 边界（2026-12-16 追加，[报告 §6.2](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
对 n4 前 16 个目标求 \(g=\partial m/\partial Z\)：seed43 B 的 g RMS≈3.85e-4（A≈1.96e-5），
pooled 梯度能量份额仅 .060/.058（own/same），top5 token 占 .609/.633；s42 B 的 RMS≈1.89e-4、
top5≈.195/.191，A 的 pooled 份额为 .48–.73。沿 g 做 ±1e-3·Z_rms 有限差，四臂 +g 线性比均值 0.999–1.008，
故这些是有效的局部一阶读数。但按 |Δctl| 高/低各 8 个目标分层，seed43 B 的 top5 为 .661/.608、
pooled .058/.068，差异很小：**高增益集中是 B 臂 n4 的整体属性，不是尾部 8 个样本独有**。
这支持「源 token 少数方向的增益放大 + 图像间方向差异」作为宽 margin 场的近端解释，
仍不证明训练因果或具体语义方向。donor 侧只能补做静态槽位审计：首个匹配规则在均衡 iid
答案序列上 diff top1/top5=.665/.997、same=.335/.793；用训练池生成顺序重放得到同量级集中度。
但训练 batch 由全局 `torch.randint` 抽取且未记录 index/mask SHA，donor buffer 又不进 ckpt，
所以**真实图像 exposure、逐行 hinge 与梯度贡献不可从现有产物重建**；池顺序不等于 batch 顺序，
槽位集中不等于图像覆盖不足。C569 原 ckpt 已删除且未归档，其固定图像 decoder 前向不可补做；
任何重训都必须标为新权重，不能冒充 C569 或 C573 的同一批证据。

**R1 token 几何与方向对齐（2026-12-16 追加，[报告 §6.3](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
(i) p1_summary 按 ddof=0 重算最大误差 5.6e-17；它用总体 sd，per-arm probe_summary 用样本 sd，
q90 为取序统计量（n4-82 为 .356，np.quantile 为 .367）。(ii) n4 token 几何：α 插值
\(Z_\alpha=\bar z+\alpha(z-\bar z)\) 在 s43 B 上 mean 由 pooled .870 经 .900/.1.012/1.228 到 1.526，
sd 由 .082 经 .086/.102/.141 到 .201，非线性；随机正交旋转（4 个 Q seed，保持均值、逐 token 范数、
内积与协方差特征值，只转坐标轴）把 s43 B n4 的 mean 拉到 .862±.021、sd .201→.083，各向同性随机云
四 seed 也到 .862±.001/.083；A 臂所有模式 own mean 变化 <.01、sd 不变；s42 B 同方向但更弱
（sd .084→.068、q90 .165→.149，mean 移到 −2.0）。s43 B 的 n2 上 α/orth/iso 主要改变均值
（.475→.138–.366）而 sd 基本不变（约 1.0×），n3 上主要压缩 sd（.058→.037–.046）而均值变化小；
只有 n4 同时出现大均值和大离散度下降。即 margin 不是总 token 离散度或协方差谱的标量
函数，而对特征轴与固定 reader/decoder 权重的对齐敏感；4 个 gauss seed 复核 s43 B n4 sd=.162
（.158–.169）、q90=.342，残差方差仍显著高于 A。(iii) z_cache 逐图统计：s43 B n4 的 own margin 与
图内 token 协方差 `pr_over_d` 的 Spearman 为 −.465（置换 p≈.0005）、与 top1_share +.394，
s43 A/s42 B 弱（|≤.2）；全有序对 q90=.459、裁剪双向 10 图后 .232，非单一 donor 假象。
(iv) 100 目标 VJP：四个臂跨目标梯度余弦均高（.77–.91），A 臂即有共享方向；但中心化梯度能量落在
**该图自身 token 协方差 top1/top5 子空间**的份额在 s43 B 为 .264/.314，而 s42 B 为 .045/.067、
A 臂 .005–.012/.023–.039（32 子集为 .256/.303，方向一致）；梯度范数与 margin 的 Pearson 在
s42 B 最强（+.637），s43 B +.359 与 s43 A +.341 接近，故不能把梯度范数-margin 正相关当作 s43 B
独有特征（32 子集的 +.662 在 100 目标回落为 .359）。这把「token 协方差集中/各向异性」与「沿主轴
的方向增益」联系起来。独立窗口 seed_base=541000（n4 100 目标，与训练/主评估/C569 渲染 seed 均不相交）
复现同方向：s43 B identity +1.538/.190/.449/.44（mean/sd/q90/frac20），alpha_050 1.015/.109，
orth_rot .872/.092，iso_rand .865/.092；s42 B identity −1.834/.085/.189/.09、orth −2.035/.070；
s43 B 的 own~PR Spearman −.477（p≈.001）、top1_share +.460；100 目标 VJP 的协方差 top1/top5 能量份额
s43 B .264/.317、s42 B .046/.066、s43 A .004/.023、s42 A .012/.041。但上述均为两个评估窗口的
零训练描述性证据，仍不等于训练因果；G4 门限与 `IDENTITY_SHORTCUT` 裁决不变，逐批 exposure 日志与
单变量新预注册训练仍待验证。

**PCA 分量干预与渲染几何（2026-12-16 续查，[报告 §6.3](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
对每张图 token 偏差做逐图 PCA 并只改指定分量：s43 B n4 上 top1_zero 使 mean 1.526→.898、sd .201→.094、
q90 .370→.217、尾部 .32→.14；bottom1_zero 逐位不变；只保留 top1（删其余 255 维）仍有 mean 1.328、
sd .190、q90 .447、尾部 .37；只将其余 255 维乘 .5 时 mean 1.412、sd .196、q90 .395、尾部 .36。
新窗口 541000 复现（identity 1.538/.190/.449/.44 → top1_zero .909/.097/.225/.18，top1_only
1.320/.194/.410/.50，rest_050 1.409/.197/.438/.51）；s42 B 较弱，A 臂不变。渲染 RNG 因子上，
s43 B 的 own margin 与圆 `overlap_pairs` 的 Spearman 为 −.520/−.425（主/新窗口），`max_gap` 为
−.394/−.513；与逐样本 VJP 的 `grad_top1_share` 为 +.586/+.511，控制 overlap/max_gap/pr 后偏秩
+.533/+.435。这把响应载体定位到**每图 token 协方差的 top-1 方向**及可观测的圆间距/重叠几何。进一步：
s43 B 的 top-1 特征向量在图像间近共同轴（n4 两两 |cos| 均值 .851/.838，n2 .925；A 臂 n4 仅
.454/.470），own margin 与 λ1/top1_share 正相关（+.333/+.394；A n4 +.047/−.022）；s43 B n2 上
top1_zero 把 mean .475→.156、top1_only 保持 .442、top5_zero .143；n3 的 sd .058 需 top5_zero
（.037）而非 top1_zero（.053）才明显压缩。p0h 初始控制显示该共享轴在 init 时更强（n4 |cos| .939、
top1_share .246、trace 28.9），但 margin sd 仅 .0012；A 臂 100 步后共享度 .45、share .07、trace
80–86，B 臂为 .82–.85/.11–.125/66。即 B 相对 A 保留/强化了共享 top-1 轴与能量，但共享轴本身
不产生宽场，还需 reader/decoder 梯度对齐（grad_top1 份额 A 臂 .005–.012 vs s43 B .264，
s42 B .045）。n4/n2 的响应主要由 top-1 方向（λ1）承载，n3 更依赖多方向离散度；但均为零训练
响应描述，不证明训练因果。

**top-1 轴的落点与背景 nuisance（2026-12-16 再续）。** s43 B n4 的 top-1 轴与该 count 均值向量
|cos| 为 .923，但 v1 与归一化 mean 的 |cos| 仅 .115（轴几乎正交于 pooled 方向）；跨 count 的轴
不同（s43 B 2–3/3–4/2–4 为 .569/.607/.334，s42 B 3–4 .857）。该轴能量在圆 patch（红色圆 16×16
patch，约 7.5%）与背景 patch 的均值比为 s42 B 2.91、s43 A 2.86、s43 B 仅 1.32；逐图 margin 与
背景-patch top1 能量正相关（+.474/+.498 主/新窗口）、与圆-patch 能量负相关（−.338/−.363），
控制 overlap/max_gap/min_gap 后为 +.350/+.308 与 −.229/−.215。背景反事实（保持圆 mask 与位置不变，
仅换同分布新噪声或常数 .125 再编码）：s43 B `bg_rand` 的 margin RMS 变化 .116（sd 比 1.028、
与原 margin 相关 .838），`bg_const` RMS 变化 .328、均值 1.526→1.834、sd 比 .976、相关 .838；
s42 B `bg_rand` .064（sd 比 1.017）、s43 A .009（1.176）、s42 A .018（1.133）。背景 nuisance
在 s43 B 上最大但不消除宽场，说明宽 margin 场主要是 token top-1 方向机制，背景噪声提供次要
随机分量；仍为描述性证据，门限与 `IDENTITY_SHORTCUT` 裁决不变。控制实验进一步区分幅度与方向：
`amp_match`（逐图 top-1 分量幅度缩放到组均值）对 s43 B n4 几乎无影响（sd .201→.194、q90
.370→.366）；`dir_match`（把逐图 top-1 方向统一到组共享轴、保留各图投影幅度）把 sd 降到 .138、
q90 .253、frac20 .32→.20；`both_match` 为 .133/.260/.16。故幅度离散不是主因，跨图顶-1 方向差异
约贡献一半方差，剩余是共享轴上的投影差异。VJP 线性校验：identity 处 g·ΔZ 预测 top1_zero
margin 变化的相关系数 .965、斜率 .593（高估幅度），top1_only .944/.769。跨臂 n4 共享轴 |cos|
在 A–A .849、B–B .777、同 seed A–B .761/.632、s42 A–s43 B .527：轴本身跨臂共享较多，
s43 B 特异的是轴与 margin/梯度的对齐，而非轴方向本身。p0h→A→B 演化：逐图 v1 与 p0h 的
|cos| 为 s42 A .553、s42 B .793、s43 A .590、s43 B .674；沿 s43 B 共享轴 u 的 token 能量份额
p0h .120 → A .031/.038 → B .068/.111。λ1 均值 p0h 7.10 → A 6.23/6.01 → B 7.26/8.21；trace
28.9 → 86.5/80.3 → 65.7/65.7。即无 SNC 的 A 臂稀释了初始共享 top-1 轴与能量，SNC 的 B 臂
保留/恢复它；s43 B 相对 A 的 Δλ1 与 margin 的图片级 Spearman +.354、Δtrace −.361。这是可检验的
训练侧假说（SNC 阻止稀释并对齐梯度），但并非训练重放证据。跨臂 Z 交换（同 n4 100 目标）：
s43 B 模型在 s43 A 的 Z 上 sd .095（own .201），s43 A 模型在 s43 B 的 Z 上 sd .0052（own .0073）；
s42 B 模型在 s42 A 的 Z 上 .099（own .084），s42 A 模型在 s42 B 的 Z 上 .0065；B 模型在 p0h 的 Z 上
s43 .048、s42 .042（A 为 .0032/.0049）。即宽场不能仅由 B 的 Z 分布产生（A 模型在 B Z 上仍平坦），
需 B 权重敏感性；B 权重乘自身 Z 最宽，说明是「权重敏感性 × Z 沿该轴变异」的交互；跨臂交换对
模型是分布外输入，属描述性分解。

**跨臂 VJP 2×2 与共享轴分量移植（2026-12-16 续，[报告 §6.3](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
s43 n4 同 32 目标四格（AA/AB/BA/BB，首字母模型、次字母输入 Z；交叉格为分布外）：中心化梯度沿共享轴 uB 的能量份额 BB .295/BA .243（沿 uA .107/.098，与 $\lvert u_A\cdot u_B\rvert=.632$ 的纯投影同量级），A 模型两格均 $\le.006$（即使在 B Z 上）；B 模型在 A Z 上的梯度投影到 B 逐图 v1 为 .213（投影到输入的 A 逐图 v1 仅 .054），自身 Z 为 .256/.060；同目标中心化梯度余弦「同模型换 Z」为 .880/.873，「同 Z 换模型」仅 .137/.168，说明梯度方向主要受权重控制；pooled 梯度能量份额 A 两格 .724/.740、B .147/.061。Z 侧 A vs B 沿 uB 的 token 方差 3.13 vs 7.55（2.41×），沿 uA 4.47 vs 4.23；$\lvert v_1\cdot u_B\rvert$ 均值 .429 vs .923；B 模型 margin 与输入 $\mathrm{var}_{u_B}$ 的 Pearson 在 BA/BB 为 .502/.665，与 $\mathrm{var}_{u_A}$ 仅 .167/.185。
前向分量反事实（同 n4 100 目标；只改 Z 中心化 token 沿 uB 的投影 $p=\mathrm{cen}\cdot u_B$，保留均值与正交分量）：B 模型 B-on-AZ baseline mean/sd/q90/frac20=.858/.095/.217/.12，B-on-BZ=1.526/.201/.370/.32；B Z 把 uB 分量置零落回 .880/.105/.219/.14；A Z 把 uB 方差逐图/全局缩放到 B 水平恢复到 1.174/1.175、sd .147/.150、q90 .364/.351、frac .23/.30（mean/sd/q90 的 BA→BB 差距恢复 47%/49–52%/88–96%），移植 B 投影为 1.297/.142/.298/.22；对照方向 $u_A^\perp$（uA 对 uB 正交化）缩放/移植为 .868/.890、sd .093/.095、q90 .208/.210（无恢复），A 模型在移植缓存上仍平（−.090/.0074/q90 .0149）；B Z 将 uB 方差缩到 A 水平或移植 A 投影为 1.162/1.087、sd .155/.151、q90 .290/.306（仅部分回落）。故 uB 分量是 B 宽场 Z 侧的主要必要且部分充分载体，剩余差异来自其他分量/联合分布；跨臂缓存是 OOD 输入，属零训练前向反事实而非训练因果，门限与 `IDENTITY_SHORTCUT` 裁决不变。

**模块替换分解（2026-12-16 续，[报告 §6.3](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
在同一 s43 B z_cache 上跨 ckpt 替换 `text_online`/`txt_from_img`/`text_decoder` 模块权重（n4 100 目标前向 + 32 目标 VJP，冻结代码；A/B 基线与既有记录 max diff 0）：
query 只平移 own mean（A/B/B 与 B/B/B 的逐图 margin 相关 .991，mean +3.665 对 +1.526，但 sd .192/.201、ctl q90 .338/.370、VJP top1/uB .248/.286 对 .256/.295 几乎不变；仅换 query 的 A 模型仍 sd .0037、uB .0058）。
reader 与 decoder 缺一不可：只换 reader（A/B/A）使 pooled 梯度份额 .740→.060、uB 从 .005→.048，但 A decoder 下场宽仍仅 sd .031；只换 decoder（A/A/B）保留 pooled 高份额 .743、uB .015、sd .032；二者同换为 B（A/B/B）恢复 sd .192、ctl q90 .338、top1/uB .248/.286（≈B 基线 .201/.370/.256/.295）。反向 B 模型上仅换 A reader（B/A/B）或 A decoder（B/B/A）分别把 sd 压到 .032/.026、uB 压到 .022/.070；reader+decoder 同换 A（B/A/A）回到 sd .0037、uB .0058、pooled .723。即权重侧轴敏感性是 reader 与 decoder 的共同产物，query 仅提供电平；仍属单 seed 零训练反事实，不改变门禁与裁决。

**细粒度模块替换（2026-12-16 续，[报告 §6.3](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
固定 query=A、对侧模块=B，在 s43 B z_cache 上进一步替换 reader/decoder 子块（n4 100 目标前向 + 32 VJP）：
reader：`q_adapter` 与 norms 几乎等于基线（sd .032/uB .015），`mlp` 弱（sd .046/uB .021）；attention 的 `qkv+out` 使 sd .143、ctl q90 .249、VJP top1/uB .192/.220（全 reader 控制 .192/.286，uB 为 77%）。单 q/k/v slice 的 uB 仅 .039/.051/.025（q/k 已把 pooled 梯度份额 .743→.374/.449），`qkv` 合并后 uB .099/pooled .066，再加 `out` 升到 .220。
decoder：`head`/`pos_embed`/`decoder.norm` 均无效（sd .030–.033、uB .048–.052）；四分之一块 0–5/6–11/12–17/18–23 的 uB 份额为 .095/.088/.063/.058（sd .052/.041/.033/.031），随深度递减；blocks0–5+6–11 单独仅 .095/.088 但合并 blocks0–11 达 .227（全 decoder .286 的 79%，sd .141、q90 .237），blocks12–23 仅 .080/sd .033，all blocks 为 uB .279、sd .171（≈全 decoder .286/.192），即早期多块存在非线性级联放大。即 reader attention(qkv+out) 与 decoder 前段多块共同放大 uB 方向，不是输出头重标定；仍属单 seed 零训练反事实，门限与裁决不变。

**G3 token 有效维数与 G4 场的共同载体（2026-12-16 续，[报告 §6.3](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
z_cache 逐图 token 中心化协方差与训练 `token_pr_over_d_img` 同口径（评估网格/训练 batch 不同）：s43 all token PR/d B/A 比 .727（n4 .719，近门禁 .724），s42 all .731（n4 .722）；top1_share 差 s43 +.0476、s42 +.0331（表见 json）。用 $\sum p_i^2=1/(d\cdot PR/d)=p_1^2+rest$ 加性分解，s43 all 的 inverse-PR 差距 74.8% 来自 top1²（n4 73.1%），s42 all 仅 48.2%（n4 53.9%）——s43 的 token 有效维下降约四分之三来自单主方向集中，s42 更多来自其余谱整体集中，与 s42 G4 过/s43 G4 失败方向一致。同一 `uB` 分量干预同时改变 G3 代理：s43 n4 A baseline PR/d .1109/top1 .0746、B .0798/.1248；A Z 缩放/移植 B 的 uB 投影使 PR/d→.0976/.0961、top1→.1113/.1159（关闭 43–48% PR / 73–82% top1 差距）且 margin 上升；B Z 去 uB 使 PR/d→.0906、top1→.0922（回收 35% PR / 65% top1 差距）且 margin 落回 A Z；uA⊥ 对照仅 .1132/.1131 与 .0712/.0713（反向 ~7%）且 margin 不动；10 个缓存 PR/d 与 B 模型 own sd/mean/ctl q90 的横截相关为 −.849/−.756/−.687。边界：只解释 token PR 项；pooled rank99 下降来自 count 类间均值能量集中（报告 §5.1），轴分量干预保持均值，不解释 pooled rank99。仍为零训练描述/干预，门禁与 `IDENTITY_SHORTCUT` 裁决不变。

**跨 seed 对照（2026-12-17 续，[报告 §6.3](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
s42 四格 32 目标 VJP（AA/BB 来自既有 `vjp_geom_full`，AB/BA 新跑；`raw/seed42/summary.json`）与 100 目标轴分量移植（`raw/seed42/axis_transplant/summary.json`）：A/B 共享轴 |cos| .761（s43 .632），沿 uB token 方差比 B/A 1.96（s43 2.41），s42 B 的 |v1·uB| .910；但 s42 B 模型沿 uB 梯度份额仅 .052/.055（BA/BB；s43 .243/.295），top1 份额 .018/.047（s43 .054/.256），pooled 梯度份额 .487/.440（s43 .147/.061）；同模型换 Z 中心化梯度余弦 .923/.897，同 Z 换模型仅 .054/.035。移植反事实：s42 A Z 注入 B 的 uB 只恢复 BA→BB 差距的 mean 17%/15%、sd 12%/7%、q90 6%/8%（s43 47%/66%、49%/44%、96%/53%）；s42 B Z 去 uB 使 mean −1.833→−1.957（向 A Z 移 32%）、sd .084→.077、q90 .165→.163 几乎不变（s43 1.526→.880、.201→.105、.370→.219）；对照方向 dmean +.001/+ .015，A 模型移植后仍平（sd .0141 vs .0140）。即 Z 侧 uB 方差并非 s42 宽场来源，uB 轴放大器是 seed43 特异权重侧性质；与 s42 G4 过/s43 G4 失败、token PR 分解（s42 48%/s43 75% 来自 top1²）一致。s42 已补模块替换（`raw/seed42/module_swap/summary.json`：A+B reader sd .013/uB .054 但场窄，A+B decoder sd .035/uB .008，A+B reader+decoder sd .113/q90 .224，B+A reader sd .026/uB .008，B+A decoder sd .013/uB .059，B+A reader+decoder sd .007≈A；同样需 reader 定方向与 decoder 定幅值联合）与细粒度替换（`raw/seed42/module_fine/summary.json`：reader 仅换 attention(qkv+out) → sd .116/q90 .232≈全控 .113/.224，仅 qkv .068/.140，单 Q/K 近基线、单 V 无 uB；decoder blocks0–11 → sd .062/q90 .131，blocks12–23 主要平移 mean），结构上与 s43 同型；2 seed 观察，门限与裁决不变。

**独立窗口 seed_base=541000 复现轴分量移植（2026-12-17 续）。**
s43 n4 100 新图像、同 ckpt/冻结评估器（`raw/axis_transplant_new541/summary.json`）：基线 B-on-AZ mean/sd/q90/frac20=+.859/.099/.231/.15，B-on-BZ=+1.538/.190/.449/.44，A-on-AZ=−.091/.0083/.020/0。恢复比例（干预−BA)/(BB−BA) 的 主窗/新窗：A Z uB scaleP mean/sd/q90=.47/.44、.49/.55、.96/.64；A Z 移植 B uB=.66/.64、.44/.44、.53/.55；B Z uB scaleA=.46/.47、.56/.57、.48/.58；B Z 移植 A uB=.34/.35、.53/.57、.58/.57；B Z 置零 uB=.03/.05、.09/.09、.02/.14（落回 BA 附近 +.891/.107/.261 vs +.859/.099/.231）。对照 uA⊥ 恢复 ≤.05（dmean +.008/+ .025），A 模型移植缓存仍平（−.090/.0084/q90 .021 vs 基线 −.091/.0083/.020）。独立窗口确认该轴分量机制不是主评估网格特有；门限与裁决不变。

**uB 梯度逐 token 剖面（2026-12-17 续）。**
读取已保存 own-VJP，令 $s=(g-\bar g)\cdot u_B$、$p=\mathrm{cen}\cdot u_B$ 为 256 个源 token 的标量（`raw/ub_token_profile.json`）：s43 主窗口 BB（100 目标）share_uB .304、corr(s,p) .516、corr(s,p²) **.839**、单 token 最大占 s 能量 .269，100% 目标 p² 相关高于 p；BA（32）为 .243/.586/.734/.262；新窗口 541000 BB 复现 .310/.498/.826/.288；A 臂 AA 仅 .006/.176/.042/.059（6%）。s42 BB/BA share_uB .054/.052，corr(s,p²) .705/.557，p²>p 仅 60%/41%，top1 token .125/.095。即 s43 B 的 uB 灵敏度集中在少数 token 且对投影呈强非线性（接近平方响应），与 reader attention Q/K 路由和 value/out 非线性一致；s42 无此结构。该相关为横截面描述，不单独证明 attention 权重或因果，门限与裁决不变。

**reader attention 权重（2026-12-17 续，[报告 §6.3](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
冻结代码提取 reader（4 heads）answer query（position 2）对 256 源 token 的 attention probs（`raw/reader_attention/summary.json`）：s43 B on B Z 归一化熵 .812、top1 weight .0642、top10 mass .405、corr(a,p²) .852、corr(a,s) **.878**，head 级 attention logit 方向 $r_h=W_{k,h}^\top q_h/\sqrt{d_h}$ 的 $|\cos(r_h,u_B)|$ 均值 .399（per-head .10/.56/.54/.40，75% head×目标 >.3），logit 与 p 的 |corr| .738；A on B Z 为 .992/.0079/.070/.070/−.149、.125（.08/.07/.20/.14）、.438；新窗 s43 B 为 .815/.0631/.403/.856/.897、.398、.734；s42 B on B Z 为 .913/.0301/.207/.663/.828、.301、.617，s42 A 为 .984/.0112/.091/.021/−.175、.121、.367。即 s43 B reader 注意力尖锐且偏向高 |p| token，Q/K 线性打分方向 3/4 heads 对准 uB，权重剖面与 VJP s 强相关（新窗复现）；A reader 近均匀且不相关，直接解释 A 梯度 pooled 主导；s42 B 中间偏弱。只取 answer 位置，未数值分解 value/key 梯度路径；门限与裁决不变。

**reader key/value 路径 VJP 分解（2026-12-17 续，[报告 §6.3](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
同 32 目标复制 reader forward 并拆开 attention 两路（`raw/reader_path_decomp/summary.json`）：key 路径让 probs 由 scores 依赖 Z、value detach；value 路径让 probs detach、value 投影依赖 Z；逐目标验证 $g_{\rm full}=g_{\rm key}+g_{\rm value}$（最大误差 $4.7\times10^{-10}$），主窗 full share_uB .2945 与既有 32 目标 VJP 逐位一致。s43 B 主窗：key 路径单独 share_uB .3633、value 路径 .0693；key/value 中心化梯度范数²占比 .345/.663；但 uB 投影占比 key **.631** / value .369。新窗口复现：full .3249、key .3943、value .0661、范数占比 .377/.640、uB 投影 .662/.338。s43 A on B Z：full .0052、key .0161、value .0022（两路绝对值都近零）。即 uB 特定灵敏度主要由 attention key 路径（Q/K 打分）贡献，value 路径占总梯度范数²更多但只占 uB 投影约 1/3；decoder 对两路的非线性二次增益未在此分解，门限与裁决不变。

**Q/K attention-logit uB 消融（2026-12-17 续，[报告 §6.3](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
在每个 query/head 的 attention scores 上精确减去 $(r_{h,l}\cdot u_B)(z_t\cdot u_B)$（不改权重），与对照方向 uA⊥ 及 token 级 uB 置零比较（n4 100 目标，`raw/qk_ablation/summary.json`）：s43 B 主窗 baseline 1.526/.201/.370/.32 → ablate_uB **.889/.103/.211/.14**、ablate_ctrl 1.563/.204/.373/.31、tokenBzero .880/.105/.219/.14；新窗 baseline 1.538/.190/.449/.44 → .900/.106/.262/.20、ctrl 1.569/.194/.449/.43、tokenBzero .891/.107/.261/.19；s42 baseline −1.833/.084/.165/.07 → −1.960/.075/.168/.03、ctrl −1.838/.083/.165/.06、tokenBzero −1.957/.077/.163/.04。只删 Q/K logit 的 uB 分量即复现 token 级 uB 置零，并与 A Z 基线同量级，正交对照不动；表明 uB 方差→margin 场的主要因果通路是 reader Q/K attention-logit 线性路径（value 路径剩余 uB 投影不足以维持宽场）。进一步把全部 attention logits 置零（uniform attention）作 floor：主窗 .870/.083/.177/.07（匹配源 token→pooled 的 .870/.082/.177/.064）、新窗 .872/.092/.226/.15、s42 −2.001/.068/.148/.01（匹配 pooled .067/.149）。主窗相对 floor 的 sd 超额 .118 中 uB logit 分量解释 83%（q90 超额 82%、frac 超额 72%），新窗 86%/84%/83%；剩余 .103→.083 来自 attention logits 中与 uB 正交的其他 token 方向；floor 来自 value/out+decoder 对 token 均值的响应。s42 q90 对 uB 消融不降（.165→.168），其尾部不由 uB 决定。逐 head 消融（`raw/qk_ablation/s43_B_on_BZ_heads/summary.json`）：h0 无效（1.525/.202/.368/.32），h1/h2/h3 分别 .1.192/.159/.274/.21、1.332/.169/.321/.25、1.386/.157/.306/.28，h1+h2+h3 合并 .891/.103/.209/.13 几乎等于全 heads .889/.103/.211/.14，因果排序与 head `|cos(r_h,uB)|`（.10/.56/.54/.40）一致。value 路径 uB 分量消融（只从 value 投影输入去掉中心化 uB，Q/K logits 不变）：主窗 →.957/.150/.255/.19（ctrl 1.477/.188/.335/.32）、新窗 →.982/.146/.320/.33（ctrl 1.494/.179/.408/.43），s42 →−1.943/.087/.170/.08（q90 不降）；对照方向有部分通用扰动，但 uB 更强，value 路径有贡献但弱于 Q/K logit 消融，与 key 占 uB 梯度投影 63–66% 一致。组合模式（`raw/qk_ablation/s43_B_on_BZ_combo/summary.json`）：`ablate_both_uB` `.880/.105/.219/.14`≈QK-only `.889/.103/.211/.14`，`uniform_value_uB` 与 `uniform` 逐位相同（`.870/.083/.177/.07`）⇒ value-uB 贡献依赖非均匀 attention 权重，QK 选择为主因。进一步 `uB_only_qk`（删每个 head 全部正交 token logit、只留 r_h 的 uB 分量）：s43 主窗 `1.419/.168/.327/.26`（baseline 1.526/.201/.370/.32，保留 sd 84%/q90 88%/frac 81%）、新窗 `1.417/.167/.370/.40`（保留 88%/82%/91%）、s42 `−1.883/.078/.181/.05`≈baseline，⇒ s43 宽场主要由 QK uB logit 分量承载，正交方向仅贡献 `.023–.033 sd/.043–.079 q90`。门限与裁决不变。

**decoder 局部增益（2026-12-17 续，[报告 §6.3](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
固定 modelB reader 在同一 B Z 的 32 目标输出 r，分别送 A/B decoder（`raw/decoder_gain/summary.json`）：主窗 A decoder margin sd .0225、`‖∂margin/∂r‖` .894、answer 位置梯度 .321、answer 占比 .360；B decoder margin sd .1966、梯度范数 2.481（2.78×）、answer 梯度 1.252（3.9×）、占比 .505；两 decoder 梯度方向余弦均值仅 .265。新窗几乎一致（sd .0194/.1811、范数比 2.79×、answer 占比 .360/.504、cos .262）。即 B decoder 在同一 reader 输出上有更大且更集中于 answer 位置的局部增益，并伴随方向重构；局部 Jacobian 比 2.8× 小于有限场宽 sd 比 ~9×，剩余来自方向/非线性与多层传播。s42 对照（同一 s42 B Z）：decoder 范数比 2.90×（同量级）、margin sd .0124→.0795，但 answer 位置占比 B 仅 .0147（A .3137，s43 .505）、grad cos .626（s43 .265），故 s42 的 decoder 放大不走向 answer 位置且方向更接近 A；s43 的宽场优势仍主要由 reader QK-uB 对齐贡献。门限与裁决不变。

**reader 权重更新对准 uB（2026-12-17 续，[报告 §6.3](../experiments/2026-12-16_c573-snc-count-v2/README.md)）。**
比较 A/B ckpt 的 `txt_from_img` q/k/v 投影矩阵（`raw/reader_update_alignment.json`；uB 取对应评估窗口轴，随机方向 2000 个）：s43 主窗 `W_k` 几乎不改 Fro 范数（B/A 1.007），但 `||W_k uB||` 比 A 大 **1.456×**（随机方向比 1.007±.009，uB 在 100th 百分位），ΔW_k 的 top singular 值 .687、右奇异向量 `|cos uB|=.700`、`||ΔW_k uB||=.491` 而随机方向 RMS=.060（8.2×）；新窗取轴为 1.451/.694/.486；s42 同方向但小（1.296/.690/.394，topSV .555）。q 的 ΔW topSV .915 但右奇异 `|cos uB|=.135`（uB 百分位 88.8% s43、9% s42，不对准 uB）；v 仅 1.065/.442 s43、1.022/.108 s42。即 SNC 对 reader key 投影的更新在输入空间显著对准 uB 方向，s43 幅度大于 s42，与 attention 尖锐度/head 对齐和 G4 场宽差异一致；权重更新对准本身为描述性证据，权重切片交换提供因果必要性（`raw/weight_swap/summary.json`）：s43 B 模型/B Z 上仅将 reader `qkv` 整体换回 A 权重使 100 目标场 sd/q90/frac `.201/.370/.32→.054/.117/.03`、32 目标 VJP top1/uB `.256/.295→.035/.040`、VJP 梯度均值方向份额（`energy_share_on_mean`）`.061→.757`（A 基线 `.724`）；单换 K/V/out 的 sd 为 `.110/.125/.141`，单换 Q 为 `.111` 但 top1/uB 保持 `.263/.306`，Q/K 单换恢复部分 VJP 梯度均值方向份额（`.405/.340`）而 V/out 不恢复（`.061/.066`），说明场宽放大需要 Q/K/V/out 权重共同参与，VJP 梯度均值方向份额的恢复更依赖 Q/K 侧（该份额是梯度对 token 均值的能量占比，不是 G3 pooled rank99）；该因果结果与 Q/K logit 消融（uB logit 场 sd `.201→.103`）方向一致。分组权重距离（`raw/update_profile.json`）显示 s43/s42 的 decoder blocks0–5/6–11/12–17/18–23 相对差分别 .091/.100、.082/.088、.085/.088、.084/.084（近均匀），pos_embed .147/.168 最大但功能替换无效，q_adapter/norm .002–.005 无效，head .024–.030 无效；A/B 全参数余弦 ≥.986。故参数改动幅度不能按分组排序功能；功能定位必须依赖模块/键前缀/slice 替换与 QK logit 消融。G3 pooled rank99 cross-seed 分解（`raw/g3_pooled_link.json`，300 图 pooled 特征）：s43 total/within/between rank99 73→50/93→92/2→2，between trace ×2.53、within ×.751，between/total .554→.807，类均值 2-3/2-4/3-4 距离 2.97/3.56/1.94→4.18/6.27/2.70；将 B 的 between trace 缩回 A 水平 rank99 50→67（A=73），缩 within 仅 50→56 ⇒ s43 主要由类间均值分离增强。s42 total 76→65、within 93→89，between ×1.07、within ×.646，between 缩回 A 后 rank99 65→66、within 缩回 A 后 65→71 ⇒ s42 主要由类内方差收缩。between 主方向与 uB |cos| s43 .133→.347、s42 .084→.199，说明 pooled rank99 与 G4 的 uB token top1 载体基本两套机制；图像编码器侧权重因果（`raw/encoder_swap/summary.json`，s43 B reader/decoder/query 固定，仅替换 `image_online.head`/`image_online.core` 并重编码 300 图；无替换 batch8 对照与基线逐位一致）：`swapAll`（head+core 全换 A）精确回到 A 的 Z 几何（token PR `.0804→.1106`、pooled r99 `50→73`、var_uB `7.28→3.03`）并使 B reader/decoder 的 margin 落回 `.858/.095/.217/.11`≈B-on-AZ baseline；单换 head 使 pooled r99 `50→66`、var_uB `5.04`、margin sd `.201→.141`、q90 `.370→.284`；单换 core attention blocks0–1 使 r99 `50→59`、sd `.169`；单换 core SSM blocks2–5 不恢复 r99（仍 50）而 class 距离升至 `4.64/6.93/2.93`、sd `.213`/q90 `.438`；core 0–5+norm 给 r99 58、token PR `.0949`、var_uB `4.80`、sd `.170`；按 A−B 差距恢复比例（0=B、1=A）：s43 head 恢复 between trace 85.8%、total trace 95.6%、rank99 69.6%、var_uB 52.7%，core attention between 50.9%、rank99 39.1%，core SSM between −36.8%、rank99 0%；s42 head 恢复 within trace 49.0%、rank99 72.7%、var_uB 55.5%，core attention rank99 27.3%、within −23.2%，SSM rank99 −9.1%；说明图像编码器的 head + core attention 是 G3 pooled 与 G4 场宽的共同上游因果载体，head 逆转了 s43 between 扩张与 s42 within 收缩两种 seed 特异主因，SSM blocks 不驱动 pooled rank99；s42 同型复现：head 单换 pooled r99 `65→73`、token PR `.0834→.0990`、var_uB `6.34→4.60`，core attention `65→68`，SSM 不恢复（64），swapAll 回到 A 几何（r99 76、token PR `.1140`、var_uB 3.21）且 margin `-2.218/.0994/.226/.15` 匹配 s42 B-on-AZ baseline；同缓存 B reader attention（`raw/encoder_swap/attention_summary.json`）：base entropy `.812`/top1 `.0642`/sd `.201`，head 单换 `.821/.0624/.141`，coreAttn `.838/.0567/.169`，coreSSM `.852/.0510/.213`，swapAll `.891/.0385/.095`——attention 整体保持尖锐，场宽变化主要来自 Z 的 uB 方差/几何而非 attention 均匀化；core attention 内部细拆（同 summary）：block0/block1 单换近似可加（r99 `50→55/54`、between trace `7.13→5.79/6.14`、var_uB `7.28→6.47/6.56`、sd `.201→.1844/.1864`），attention(qkv+out) 单换 r99 55、between trace 5.56（恢复 36%）而 token PR/var_uB 几乎不恢复（sd `.1955`，仅 5%），MLP 单换 r99 53、between 6.45（16%）但 token PR `.0860`（19%）、var_uB 5.84（34%）、sd `.1754`（24%），说明 core attention 混合权重主要驱动 pooled between 分离，MLP 主要驱动 uB 方差/场宽；s42 细拆同型：attn-only r99 `65→67`/between `2.71→2.35`/token PR `.0837`/var_uB `6.10`/sd `.0760`，MLP-only r99 67/between `2.40`/token PR `.0857`/var_uB `5.29`(33%)/sd `.0737`，whole coreAttn r99 68/var_uB 5.07/sd `.0662`，within trace 回升仍主要来自 head；独立窗口 seed_base=541000 复现编码器层级（`raw/encoder_swap/summary_new541.json`，n4 100 图，swapAll 与 A cache 误差 `2.9e-6`）：基线 B token PR `.0795`/var_uB `7.29`/sd `.1897`/q90 `.4486`/frac `.44`，head `.0924/5.02/.1406/.3337/.32`，coreAttn `.0866/5.82/.1593/.3760/.39`，coreSSM `.0899/6.29/.2038/.4878/.47`，swapAll `.1100/3.06`+margin `.859/.0987/.2305/.15`；tail shape（`raw/encoder_swap/tail_shape_summary.json`）：s43 partial swaps own margin Pearson `.957–.998`、`|Δctl|` Pearson `.912–.996`、top10 高 `|Δctl|` 图重叠 8–10/10，swapAll 降至 6/10 且 B-top10 中 `>0.2` 比例 `.70`；s42/new541 同型，说明 G4 尾部是固定图像级敏感度排序被共同增益放大，partial 编码器替换主要改全局幅度；head ΔW top-k SVD 子空间（`raw/encoder_swap/summary.json` 新增 `s43_headSVD{1,5,20}_A`，bias 保持 B）：rank1 即使 pooled r99 `50→66`（full 同）、between trace `7.13→2.97`（A 2.82），但 token PR `.0830`（9%）、var_uB `6.47`（19%）、sd `.1487`；rank5 `.0896/5.09/.1284`（30%/52%）；rank20 `.0923/4.96/.1442` 接近 full `.0941/5.04/.1411`，VJP uB `.223/.269/.257` vs full `.259`，说明 head 的 pooled 几何效应集中于 top-1 奇异方向，uB 方差/token PR/场宽需更高阶方向；top-1 功能对应（`raw/encoder_swap/head_top1_direction*.json`）：对冻结 frontend 隐状态计算 α=s1(h·v1)，image-mean α 的类间方差占比 s43 97.7%、s42 94.6%（类均值 s43 +.676/−.145/−.551、s42 −1.741/−1.480/−1.339），v1 读取的标量几乎纯编码 count；Z 空间 u1 上 pooled class-mean 投影 B 大于 A（s43 B +1.11/−.27/−.85 vs A +.24/−.09/−.15；s42 B −.48/+.13/+.35 vs A −.25/+.07/+.18），headSVD1/换回 A 缩小该投影（s43 .57/−.15/−.43）；但直接沿 u1 平移 Z 类均值（`raw/encoder_swap/u1_shift_test.json`）仅恢复 s43 between 15.0%/r99 8.7%、s42 between 53.7%/r99 0%，而 headSVD1 使 s43 between 7.13→2.97（96%）并把 orth 于 u1 的 class-mean 偏差范数拉回 A（A 2.07/1.18/1.63、B 3.25/1.03/2.77、headSVD1 2.06/.94/1.79），说明 top1 head 扰动经 core 混合到与 u1 正交的 Z 类均值方向，u1 一维平移不充分；沿全 A−B 类均值主导奇异方向 d1（cos u1 .329）平移 A 类均值则 s43 r99 73→59、between 2.82→7.26（≈B 7.13），s42 r99 76→74、between 2.54→2.98，即 s43 pooled r99 大头可由单一主导 class-mean 方向解释，s42 仍由 within-class 方差收缩主导；d1 平移后 B 模型 n4 margin probe 显示 G4 场只获得 A→B 差距的 sd 10.8%/q90 16.9%/frac 20.0%（sd .0951→.1065 vs B .2011，q90 .2170→.2428 vs B .3696），G3 pooled 与 G4 宽场可直接解耦；双向解离（`raw/g3_g4_dissociation.json`）：uB token-deviation 干预保持每图 pooled mean，s43/s42 pooled r99 完全不变（50/65；A_uB_transplant 仍 73/76）但 G4 场 sd 可降到 .105–.155、q90 .219–.298，而 d1 类均值平移主要改 G3 pooled、G4 只轻度外溢；组合 uB transplant+d1 平移（`raw/g3_g4_dissociation.json`）使 pooled r99 73→59（same as d1-only）且 G4 场恢复 A→B 差距的 sd 48.5%/q90 60.2%/frac 55.0%（uB-only 43.8/53.0/50.0%，d1-only 10.8/16.9/20.0%），两轴可同时重构约六成 G3 与约 50–60% G4；mean/dev 分拆（`raw/encoder_swap/mean_dev_caches/`）：`Amean_Bcen` 保持 A pooled 几何（r99 73/between 2.82）但导入 B token deviations（PR .0798/var_uB 7.28），margin sd .2037/q90 .390/frac .35（恢复 102.5/113.1/115%）；`Bmean_Acen` 保持 B pooled 几何（r99 50）但 token PR/var_uB 回 A（.1109/3.03），margin 仅恢复 28.7/33.4/60.0%（sd .1255）；仅 B 正交 token deviations（`Amean_Bcen_noUB`，uB 投影置零）margin 反降到 sd .0687/q90 .128/frac .03（低于 A，恢复 −24.9/−58.2/−45%），对比 A 正交+B uB（`A_uB_transplant_B` sd .1415）与 B 全 deviations（.2037）说明 uB 是宽场必要条件但充分放大依赖 B 同侧正交 deviations；同缓存 B reader attention（注：probe 记录的 corr p² 以各格自身共享 top1 轴定义；下列为固定 uB 口径）：Amean_Bcen 与 B 基线相同（entropy .812/top1 .0642/fixed-uB corr p² .852），Bmean_Acen entropy .8905/top1 .0385/fixed-uB corr p² .7177（局部轴 .458），Amean_Bcen_noUB near-uniform entropy .9562/top1 .0220（固定 uB 下 p≡0，corr 无定义；局部残余轴 −.084），表明 uB 是 attention 锐化/高 |p| 选择的必要条件；s42 mean/dev 复核（`raw/encoder_swap/mean_dev_caches_s42/`，s42 B 模型 n4 100 目标）：s42 B_on_BZ 场本窄于 A_on_AZ（sd .0843 vs .0993、q90 .1645 vs .2261、frac .07 vs .14），故 AZ→BZ 恢复比例无定义（gap≤1e-6 记 null）；绝对值 Amean_Bcen r99 76/var_uB 6.34 得 sd .1086/q90 .2517/frac .23，Bmean_Acen r99 65/var_uB 3.21 得 .0742/.1504/.03，Amean_Bcen_noUB r99 76/var_uB 0 得 .1027/.2172/.15（与 A 同量级而非像 s43 更低）；同缓存 s42 attention：Amean_Bcen 与 s42 B 基线逐项一致（entropy .913/top1 .0301/top10 .2065/fixed-uB corr p² .663），Bmean_Acen .9342/.0289/.1832 且 fixed-uB corr p² .4542（局部轴 .3425），Amean_Bcen_noUB 近均匀 .9638/.0191/.1331（固定 uB 下 p≡0，corr 无定义；局部残余轴 −.0678）⇒ 两 seed 都复现 uB 是 attention 锐化必要条件、均值平移不改 attention，但 uB×正交 deviations 的场宽协同爆炸只在 s43 强放大器下出现，s42 无此协同且 G4 通过；orth×uB 2×3 网格（mean=A，`raw/encoder_swap/orth_ub_grid_summary.json`）：s43 orth 效应随 uB 0→A→B 放大（sd +.0124/+ .0332/+ .0622，交互 +.0289；q90 交互 +.0555；frac 交互 +.08），attention 熵只随 uB 变化（Aorth .954/.891/.801、Borth .956/.899/.812，orth 效应 ≤.010；AuB/BuB fixed-uB corr p² 为 .718/.687 与 .854/.852），s42 同格交互仅 sd +.0044/q90 +.016/frac +.02、attention 熵 .959/.934/.910 与 .964/.937/.913，6 格 pooled r99 均保持 A（s43 73、s42 76）；独立窗口 seed_base=541000 复现（`orth_ub_grid_summary_new541.json`）：s43 交互 sd +.0284/q90 +.0671/frac +.01（尾部饱和）、orth 效应 sd +.0088/+ .0265/+ .0549、attention 熵 Aorth .954/.893/.802（orth 效应 ≤.013）、fixed-uB corr AuB/BuB .699/.666 与 .857/.856，s42 交互仅 sd +.0041/q90 +.0088/frac +.01，6 格 pooled r99=63 恒等；reader-state 分解（`grid_reader_link_summary.json`，s43/s42 主窗+new541，n4 32 目标，margin 与 probe maxerr=0）：B-reader 输出 r 的正交对比 RMS 从 uB=A 到 uB=B 放大 1.50×/1.54×（s43 主/新窗；s42 仅 1.27×），reader 正交交互范数 .0084/.0089 vs s42 .0027；decoder 梯度方向变化小（s43 grad cos .989–.993，s42 1.0000），端点一阶预测误差 orth ±6–7%、uB ±10–11%，参考格全格线性化 corr_all .9975–.9989（s42 .99994–.99997）、32 目标场宽交互实际 .0334/.0166 vs s42 .0050/.0036、一阶捕获 52–108% ⇒ 超加性交互已在 reader 输出（value×attention）形成，decoder 主要一阶读出并有轻度饱和；reader 路径分解（`grid_reader_decomp_summary.json`）显示该超加性由 value 路径承载：s43 固定 attention 权重只换 value 的路径 RMS 在 uB=A→B 放大 1.60×/1.66×（主/新窗），attention 权重变化 key 路径 1.00×/1.01×，交叉 0.94×；message h 的 value 份额 .902→.964、key 份额 .471→.328；decoder 一阶投影在 uB=B 时 val share 1.13–1.14、key −.02（s42 value 仅放大 1.30×且 key 投影份额 .63–.70）；同一网格 G3 n4 token PR/d 下降近似加性（s43 主窗 orth 效应 −.0200/−.0163、uB −.0148/−.0112、交互 +.0036；s42 −.0243/−.0222、−.0097/−.0076、+.0021；new541 s43 交互 +.0033），与场宽超加性交互 +.0289/+ .0284 分离；token 级 value 路径归因（`grid_token_attrib_summary.json`，token 和校验 maxerr ≤1.5e-7）：s43 正交对比 value 路径线性 margin 总贡献 uB=A→B 放大 2.68×（主窗 .0615→.1648、new541 .0752→.2017），top10 token |contrib| 份额 .378→.561/.401→.615、有效 token 10.7→6.1/9.5→5.6、top20 |p| 质量 .382→.616/.395→.648、corr(|contrib|,p²) .546→.709/.529→.720；s42 绝对贡献约低 6.2–7.4×且更分散（top10 .252/.261、eff 22.9/21.6、corr .459/.465）；count 依赖（`orth_ub_grid_counts_summary.json`，n2/n3 用 300 行 full-grid 缓存；原 axis_transplant 缓存仅改 n4 行）：s43 sd/q90 交互 n2 −.0005/−.0013、n3 +.0020/+ .0101、n4 +.0289/+ .0555（frac 0/0/+.08），与 B reader attention corr(a,p²) .533/.657/.852 同序；s42 三 count 交互 sd ≤.0044/q90 ≤.016，attention corr .618/.588/.663 无单调；该序与 B Z 沿 uB 份额同序（s43 n2/n3/n4 .028/.044/.111、var_uB 1.85/2.84/7.28；s42 .048/.075/.097），s43 n2 虽全谱更集中（token PR .0702/top1 .158）但 uB 份额低仍无交互；网格 token PR 的 orth 效应 s43 n2 −.0386（inter 0）、n3 −.0191/−.0182（+.0009）、n4 −.0200/−.0163（+.0036），s42 三 count −.0239～−.0269（inter ≤.0021），n2 退化最大但场宽交互 0；token 归因 count 对照：n2 .2076/.2058（ratio .991，eff 6.3 恒定）、n3 .0387/.0189（.489），仅 n4 .0615→.1648（2.68×、eff 10.7→6.1、corr .546→.709）；A/B decoder 交叉验证（`grid_decoder_gain_s43_summary.json`）：A decoder 在相同 B-reader 输出上仍得正交互但 sd/mean interaction 仅 B 的约 1/12–1/10（.0028/.0088 vs .0334/.0898），场宽 1/6–1/8，grad norm 比 2.36–2.81×、answer share .35/.49、grad cos .31–.39 ⇒ reader 输出已编码交互、B decoder 放大；count-specific 轴/decoder 对照（`count_axis_decoder_summary.json`）：n2 自身轴 share .148/corr .850、网格交互 sd .0020/q90 .0043，n3 .0028/.0106，n4 .0289/.0555；B decoder grad norm .417→1.171→2.481、B/A 1.18→1.95→2.78、answer share .434/.418/.505、margin sd .0229/.0460/.1966 ⇒ reader 轴对齐×decoder 灵敏度；词对/caption 对照（`decoder_pair_control_summary.json`）：同一 r 换词对/caption grad norm count2/4 .368–.440、count3/4 .629–.677、方向 cos −.906～−.977，固定词对 r 来源 n2/n4 .511–.658、n3/n4 .851–.911；基线梯度含词对×r×Z 因子（B/A .823/.971/1.185）；逐图配对 bootstrap（`interaction_bootstrap_summary.json`，B=2000、n=100）：s43 n4 主窗/new541 mean 交互 CI [.0798,.0943]/[.0904,.1052]、sd 交互 CI [.0182,.0382]/[.0197,.0363] 均排除 0，q90 CI [−.0184,+.1032]/[−.0210,+.1417] 含 0；s42 sd 交互小但 CI [.0026,.0064]/[.0017,.0064] 排除 0；own n2 mean CI [.0218,.0242] 排除 0 而 sd [−.0000,+.0042]、q90 [−.0110,+.0211] 含 0；fixed n2 sd CI 含 0、n3 sd CI 排除 0；bootstrap 不含 seed/model 变异；跨 seed 复核（`count_axis_decoder_summary_s42.json`、`decoder_pair_control_summary_s42.json`、`count_axis_cross_seed_summary.json`）：s42 自身轴网格 n2/n3/n4 sd 交互 .0011/.0008/.0044、q90 −.0002/.0003/.0160，reader 正交放大仅 1.277/1.165/1.274（s43 1.412/1.088/1.500；32 目标线性化 corr_all≥.9975，identity maxerr 0），B decoder answer 位置梯度份额 .097/.109/.015（s43 .434/.418/.505；total norm 2.99/2.21/6.65 但不在 answer 位置），词对/caption 因子 count2/4 .695–.848、count3/4 .244–.327 与 s43 .368–.440/.629–.677 相反，(reader excess×margin_sd_B) 与网格 sd 交互描述性 r .993/ρ .829（n=6 仅线索）；G4 场宽由 within-image token deviations（含 uB×正交协同）承载、G3 pooled 由 pooled class means 承载；场宽预测关系（`raw/encoder_swap/predictor_relationships.json`）：编码器替换 cells 中 margin sd 与 sqrt(var_uB×VJP uB share) 的 r s43 .982（n=13）/new541 .981（n=4），与 var_uB r .841、与 pooled r99 r −.963，而 s42 为负相关（amp −.661、var_uB −.800），d1 直接平移打破该关系（r99=59 时 sd .1065 vs 编码器 cells .169/.170）；训练事件只读轨迹（`raw/traj_metrics_summary.json`）：`token_pr_over_d_img` B/A 首次 `<.95` 在 step 27/28（s43/s42），`snc_delta` rolling5 首次 `≥.5` 在 step 29/31，B/A token PR 比与 Δ Spearman `−.74/−.59`，仅表明同窗共演化，无中间 ckpt/逐步权重不能确定 W_k 对准时间或因果先后；decoder key/value 线性/二阶非线性路径分解（`raw/decoder_kv_nonlin/summary.json`，s43 B 32 目标 own/same 64 例）：`B_uB_zero` 下 key/value/full `dm=-.660/-.589/-.669`、`lin=-.744/-.653/-.756`、`nl=+.084/+.064/+.086`（`|nl|/|dm|` 12.5/10.8/12.7%，actual/linear `.887/.902/.886`，二阶残差与 dm 反号为饱和衰减），`dm_cross=+.579`（占 full 86.5%），`nl_cross=-.062`；较小 `B_uB_scale_perimage_toA` 下 nl 占比 3.8/3.4/6.2%、cross 占 19.1%；s42 `B_uB_zero` 对照 nl 占比仅 2.6/2.1/2.5%、gain `.059–.063` vs s43 `.103–.108`；key 占 `sum|dm|` 52–54%，`cos(J_r,Δr)` 仅 `−.044–−.049`；逐 block 定位（`raw/decoder_kv_nonlin/s43_B_uB_zero_blockwise/summary.json`，边界 `nl_b=dm-<J_hb,Δh_b>`，`nl_last` 误差 ≤1.3e-6）：`B_uB_zero` full 残差 `+.0865` 分解为 decoder.norm `.0364`（42%）、blocks0–11 `.0400`（46%）、blocks12–23 `.0101`（12%），单 block top block0 `.0192`/block5 `.0121`/block1 `.0117`/block2 `.0096`，blocks6–8 负贡献部分抵消；scale 同型 norm 49%/blocks0–11 40%/后段 10%；逐输入 token Möbius（`raw/decoder_token_nonlin/summary.json`，s43 zero/scale + s42 zero，5 个有效 query token 枚举 32 子集，与 kv 汇总 maxerr ≤3.8e-6）：s43 zero 净 nl `.0865` = 单 token 局部 `.2189`（2.53×净） + 高阶交互 `−.1324`（−1.53×净），二阶 `−.1321` 中 93% 在 pair(2,4)=`−.1232`（位置2 count answer “ four” ×位置4 句尾结束符），三阶及以上绝对值 `.00064`（<1% 净），局部非线性 81.6% 在位置2；scale 同构（net `.0236`、local `.0621`、inter `−.0385`、pair(2,4) `−.0357`）；s42 zero net `.00325`、local `.00548`、inter `−.00223`、pair(2,4) `−.00286`，局部主位反转至位置4（79.8%）；局部与 full blockwise 差（交互块分布）blocks0–11 `−.0789`/norm `−.0326`/blocks12–23 `−.0209`；grid 逐 token 场宽分解（`raw/grid_token_nl_decomp/summary.json`，Aorth_AuB 参考，32 目标）：s43 主窗 sd 交互 actual `.03339`=linear `.02190`+局部曲率 `+.03649`+跨 token 交互 `−.02500`（net nonlinear `+.01149`，占 34.4%；linear 65.6%），new541 `.01659=.00858+.02527−.01727`（net `+.00801`，48.3%），s42 main `.00504=.00472+.00018+.00015`（net `+.00033`，6.5%）；count 扩展（fixed/own n2/n3 共 8 个 32 目标数据集，`grid_token_nl_decomp/summary.json`）：s43 fixed n2/n3 sd 交互 `−.00102/+.00361 = linear −.00165/+.00361 + local −.00026/−.00099 + cross +.00089/+.00099`（net `+.00063/≈0`），n4 时 local/cross 幅度放大到 `+.03649/−.02500`；s43 own n2 抵消最强（`.00256=.00670−.00822+.00408`，net `−.00414`），own n3 回落（`.00258=.00224−.00012+.00047`）；s42 各 count local/cross 绝对值 `≤.00047`、仍近纯线性；token 级 records 均值（相对 Aorth_AuB 的局部 NL）：s43 n2 own 轴 `Aorth_BuB/Borth_BuB` 局部 NL 集中于 pos2 `−.0846/−.1216`、pos4 `−.0462/−.0572`、pos1 `−.0087/−.0122`，由 pair(2,4) 正项 `+.1008/+.1271` 部分抵消，`Borth_AuB` 近零（pos2 `−.0034`）；fixed n2 的 `Borth_AuB/Borth_BuB` 均出现同量级负局部/pair 抵消（pos2 `−.1168/−.1216`、pair24 `+.1192/+.1271`）；s43 fixed n3 pos2 局部三 cell 全负（`−.0050/−.0044/−.0038`）、pair24 正（`.0030/.0029/.0015`）；s43 n4 pos2 局部转正（`.1061/.1672`）、pair24 转负（`−.0756/−.1214`）；s42 幅度小约一个量级；Borth_BuB 两网格共享、token 值逐项一致；各 cell nl/dm s43 主窗 10.2/7.2/12.2%（Aorth_BuB/Borth_AuB/Borth_BuB）、new541 10.2/5.9/12.4%、s42 1.4/1.2/2.3%；二阶仍由 pair(2,4) 主导（s43 主窗 Aorth_BuB `−.0756`/Borth_BuB `−.1214`，约 85–87%）；orthogonal QK 残差定位（`raw/orth_residual_localization/summary.json`）：s43 baseline−uB_only residual dm `.1109`、linear `95.8%`、nl `.00462`（4.17%）、local `+.01193`/inter `−.00731`、pair(2,4) `−.00648` 占二阶绝对值 85.2%；token2 占 `|lin|` 66.3%/非线性 80.7%，token4 占 `|lin|` 29.3%；blockwise 非线性 blocks0–11 `.00317`（68.6%）/norm `.00124`（26.9%）/blocks12–23 `.00021`（4.5%）；head 级去除/仅保留 perp 单头 own mean 变动最高 `±.25`（> residual gap `.1067`）、sd 恢复比例 `.58/.63/.20/.81`，softmax 重分配导致单 head 不可加；s42 residual dm `.0465`、linear `98.7%`、nl/dm `1.31%`、位置4占 `|lin|` 91.9%/nl 76.9%；源 token 归因（`perp_residual_tokens/summary.json`）：s43 主窗 residual dm `.1109`、top10 `.341`/top20 `.475`/eff `56.8`、与 `p²` corr `.570`/`|p|` `.461`/norm `.302`，head 线性能量 h0/h1/h2/h3 `.288/.380/.114/.218`，query 位置2 `+.1758`/位置4 `−.0760`；new541 复现 top10 `.321`/eff `63.1`/corr `.579`/query2 `+.1954`；s42 dm `.0465`/top10 `.232`/eff `96.5`/corr `p²` `.062`、query位置4 `+.0476`、head h3/h2 `.513/.339`；逐图 bootstrap（B=2000，`raw/recent_decomposition_bootstrap_summary.json`）：decoder token s43 zero `nl +.0865 [.0804,.0932]`/local `+.2189 [.1974,.2405]`/inter `−.1324 [−.1471,−.1176]`，grid s43 主窗 net nonlinear `+.0115 [.0058,.0164]`（local `+.0365 [.0188,.0511]`、cross `−.0250 [−.0350,−.0126]`）、new541 `+.0080 [.0045,.0109]`、s42 `.00033 [−.00002,.00066]` 含 0；orth 残差 s43 nl `.00462 [.00423,.00506]`；源 token top10 `.341 [.330,.353]`、corr `p²` `.570 [.542,.596]`；16×16 patch 几何（`perp_residual_tokens/geometry_summary.json`）：圆 patch 占 `7.2–7.4%`，贡献仅 `8.5%/9.3%/6.9%`（s43 主窗/new541/s42；per-token `1.17/1.32/0.93×` 背景），top10 圆 patch 占比 `.006/.005/.020`（top20 `.058/.082/.042`），尽管圆 `|p|` 更高（`2.95 vs 2.23`；s42 `4.08 vs 2.00`），orthogonal 残差主要来自背景/边缘 token；逐图耦合（`perp_residual_heads/coupling_summary.json`）：s43 `d_ctl~baseline ctl` r `.708`（Spearman `.556`、OLS slope `.205`/R² `.501`、top10 ctl 重叠 `5/10`、top10 baseline ctl 图占 residual `|d_ctl|` 质量 `.248`），s42 r `.431`、slope `.097`/R² `.185`、重叠 `0/10`、质量 `.103`（s43 部分放大既有尾部，s42 与基线尾部脱耦）；训练几何轨迹（`raw/traj_geometry_summary.json`，只读 tfevents）：step100 raw B/A s43 `between_top1 1.37/between_pr .64/between_trace 1.96`、`within_top1 1.59/within_pr .73`、`token_pr .64/top1 1.98`；s42 `between 1.11/.85/1.09`、`within_top1 1.52/within_pr .67`、`token_pr .68/top1 1.53`；between 5% 偏离 step `15–22` 早于 `token_pr <.95` `27/28` 与 `snc_delta rolling5≥.5` `29/31`；与 `snc_delta` 同窗 Spearman `token_pr −.894/−.692`、`token_top1 +.862/+.738`（s43/s42），但无中间权重、lag 随 tag/seed 不稳定，不定因果；全局 scalar 筛选（`raw/training_scalar_screen_summary.json`，712 共同 tag）：93 个跨 seed 同向（`min|log ratio|≥.05`）：`grad_clip_coef .240/.227`、`cross_txt .561/.661`、`cross_cos_sim .680/.599`、`gram_anchor .587/.534`、`native_residual_raw_image 1.716/1.599`、`token_pos_img_top1_energy 1.398/2.555`、between EMA `pr .508/.583`/`top1 1.534/1.571`（2 seed 多 tag 探索性、非因果）；最小权重级干预（`wk_ub_weight_edit/summary.json`）：`W_k'=W_k-(1-α)(W_k uB)uB^T` 与 activation uB logit 消融代数等价（B uB_zero α=0 复现 `1.526/.201/.370/.32→.889/.103/.211/.14`）；B 的 W_k uB 增益缩到 A（α=.6868）使 own sd `.2011→.1693`（−15.8%）、q90 `.3696→.3083`（−16.6%），仅占 full ablation 32.3%/38.7%，同 Fro 范数随机方向对照几乎不变；A 放大到 B（α=1.3858）sd `.00732→.00743` 几乎不变 ⇒ W_k uB 增益是部分而非充分权重杠杆；s42 B 缩到 A（α=.7717）sd `.0843→.0818`、q90 `.1645→.1686`，uB_zero 复现 ablate_uB `-1.960/.0748/.1684/.03`，A 放大到 B sd `.01404→.01416`，s42 权重杠杆更弱；逐 head query-aligned 匹配（`c_h=q_proj_h·(W_k,h uB)`：B/A `2.38/13.54/4.32/8.12`，γ `[.419,.074,.231,.123]`）使 B-on-BZ sd `.2011→.1108`（−44.9%）、q90 `.3696→.2208`（−40.3%），占 full uB ablation 差 `sd 91.9%/q90 94.0%`，说明 B 放大主因是逐 head query 与 k_uB 对齐而非全局 W_k uB 范数；直接 Q 投影沿 v_h 缩放（不改 W_k）同样使 B sd `.2011→.1025`/q90 `.3696→.2286`/frac `.32→.14`，占 full uB ablation 差 `100.2%/89.1%/100%`，确认 query 侧因果杠杆；跨 seed/反向：s42 B Q perhead sd `.0843→.0767`/q90 `.1645→.1627`（弱），s43 A Q 放大 sd `.00732→.01026`/q90 `.01393→.02140`（+40%/+54%；pos γ `.02455/.05683`）仍 frac0，单独放大仍不足以达到 B 失败场；count-specific uB query 幅度 B/A L2：s43 n2/n3/n4 `5.27/3.64/6.28`、s42 `6.42/3.39/3.72`（per-head 高达 15–24×），B 对齐非 s43/n4 独有，弱 n2/n3/s42 场由 decoder/readout 与 Z/value 门控解释；6 cell 事后因子（n=6 线索）：`qB_l2×margin_sd_B` `r=.991/rho=.943`，`qB_l2` 单独 `.895/.543`，`qB/A_l2` `.487/.257`，`margin_sd_B` 独自 `.977/.943`；单 head Q 缩放：h1/h2/h3 sd `.1602/.1755/.1534`（base `.2011`），h0 无作用，sum/all-head `sd 1.158×/q90 1.297×`，非单 head 主导；Q perhead 缩放使 n4 orth×uB 网格交互 s43 `.0871/.0289/.0555→-.0003/.0013/-.0004`（sd −95.4%），s42 `.0147/.0044/.0160→.0032/.0009/.0026`（−78.3%/−80.2%/−83.8%）；逐图配对 bootstrap（B=2000，seed 20261218，n=100，4 格与 baseline/edited 同下标）s43 edited own_sd `.0013 [.0004,.0022]`（delta `.0276 [.0177,.0364]`）、edited own_mean `-.0003 [-.0008,.0002]`、edited q90 `-.0004 [-.0105,.0206]`，s42 edited own_sd `.0009 [.0004,.0013]`（delta `.0035 [.0020,.0053]`）、edited own_mean `.0032 [.0028,.0036]`、edited q90 `.0026 [-.0047,.0091]`（两 seed sd 交互降幅 CI 均排除 0，q90 编辑后 CI 含 0；不含 seed/model 间变异）；Q per-head 对齐网格扩展（`grid_qperhead_extensions_summary.json`）：剂量 γ_t=1+t(γ−1) 两 seed own_mean/own_sd 交互随 t=0/.25/.5/.75/1 单调下降（s43 mean .0871→.0607→.0333→.0125→-.0003、sd .0289→.0218→.0130→.0058→.0013；s42 mean .0147→.0118→.0087→.0057→.0032、sd .0044→.0038→.0029→.0019→.0009；中间剂量 paired bootstrap delta CI 均排除 0，q90 CI 含 0）；s43 单 head：h0 无效（sd delta CI [-.0003,.0001]），h1/h2/h3 分别降 own_sd 44.2%/27.9%/50.5%（CI 均排除 0），占 all-head 减幅 .464/.292/.530（非可加）；A 模型沿 B 轴 uB 把 Q 放大到 B 幅度后网格交互仍近零（s43 own_mean .000095→.00142/sd ~0→-.00038/q90 -.00105→-.00269；s42 .00098→.00014/-.00007→.00009/-.00085→-.00196，B 基线 .0871/.0289/.0555 与 .0147/.0044/.0160），说明 Q×k_uB 幅度对齐是必要而非充分条件，需 B 侧 value/decoder 等共同门控；组件加回（addback_s43/s42）：将 decoder、reader K/V/out、norm1/norm2/mlp、text_online 换为 B 后仅对 A 的 Q 做 per-head uB 幅度匹配即可复现并略超 B 网格交互（s43 mean/sd .1043/.0373=120%/129% B 基线、s42 .0146/.0041=99%/92%；配对 bootstrap 增量 CI 排除 0；全换 B reader+decoder+text 精确复现 B 基线、QK/V/out/norm/MLP/decoder/text 换入 maxdiff 7.9e-5（q_adapter 未换）），缺 decoder/K/value-out/norm-MLP/text_online 时 s43 mean/sd 分别为 B 的 11/13%、34/23%、61/52%、97/100%、98/94%（text_online 主要使 q90 尾部由 .0685 降至 -.0230，B QK 换入无 norm/MLP 尾为 83%/78%）；B 模型组件必要性置换（necessity_s43，s43 B 基线 .0871/.0289/.0555/.08，逐项换回 A）：attA(qkv+out→A) 的 mean/sd 降至 2%/1%（减量 CI 均排除 0）、decA 9%/10%、kA 31%/26%、voutA 53%/47%、textA 63%/57%；尾段 mlpA 83%/78% 与 rdrtailA 相同（减量 CI 排除 0），normA 单独为 100%/100%（减量 CI 含 0）⇒ 尾段效应由 reader MLP 承载、LayerNorm 单独近无效；各置换后再做 per-head Q shrink 均把交互压近零；场宽翻译（field_qamp_edit_summary.json，s43 B-on-BZ n4 100 目标）：B 场 mean 1.526/sd .2011/q90 .3696/frac .32；A Q + 除 Q 外全部 B 组件在 Q 未放大时 mean 1.092/sd .1109/q90 .2204/frac .15，per-head Q 幅度匹配后 1.505/.2092/.3828/.31（B 的 99%/104%/104%/97%；配对增量 sd +.0983 [.0615,.1310]、q90 +.1624 [.1048,.2585]）；B 组件换回 A 必要性：attA 19%/23%/0%、decA 13%/10%/0%、kA 55%/59%/47%、voutA 42%/40%/16%、mlpA 80%/75%/62%、normA 100%/100%/100%、textA 96%/91%/75%（textA sd 减量 CI 含 0、mean 升至 3.665）；正向对照 maxdiff=0，normA+Q shrink 复现既有 B Q perhead 场 .1025/.2284/.14；s42 场宽对照（field_qamp_edit_summary_s42.json，B 基线 mean -1.8327/sd .0843/q90 .1645/frac .07；正向对照 maxdiff 3.3e-7）：A+除 Q 外全部 B 组件在 Q 未匹配时 sd/q90/frac 已达 B 的 88%/99%/57%，Q 匹配后 93%/100%/71%（配对 sd 增量 +.0042 [.0019,.0063]、q90 +.0010 [-.0101,.0295]）；B 换回 A：attA 29%/32%/0%、decA 16%/21%/0%、voutA 31%/31%/0%、kA 86%/100%/57%（q90 减量 CI 含 0）、mlpA 103%/104%/100%、normA 100%/100%/100%、textA 133%/136%/229%（移除 B text_online 反而加宽场，sd 减量 CI [-.0339,-.0225]），即 s42 场宽由 attention/value-out/decoder 主导，K/MLP/text_online 非限制因素；独立窗口 new541（field_qamp_edit_summary_s43new541.json，B 基线 mean 1.5382/sd .1897/q90 .4486/frac .44；正向对照与 axis_transplant_new541 baseline 差 ≤1.1e-6）：A+除 Q 外 B 组件未匹配 Q 时 sd/q90/frac 62%/60%/66%，匹配后 105%/96%/93%（配对 sd 增量 +.0816 [.0538,.1049]、q90 +.1630 [.1094,.3354]）；B 换 A：attA 23%/23%/0%、decA 12%/12%/0%、kA 62%/59%/70%、voutA 42%/41%/20%、mlpA 79%/78%/77%、normA 100%/100%/100%、textA 89%/87%/77%，逐项复现主窗组件矩阵；per-head K 换回 A（s43 实际场）：h0/h1/h2/h3 的 sd/q90 残差 96%/103%、85%/82%、90%/90%、79%/83%，sd 减量 CI 分别 .0078 [.0050,.0106]、.0306 [.0220,.0375]、.0204 [.0146,.0256]、.0418 [.0236,.0575]，h1/h3 为主且与 per-head Q shrink 模式一致；逐图形状（field_component_shape_summary.json）：A_minimum 的 Q 匹配恢复同一敏感度排序（s43 own_r .925→.992/slope .510→1.032/absctl_r .864→.986/top10 8→10；s42 .983→.993/.868→.927/9→9；new541 .906→.989/.559→1.036/6→9）；组件置换中 mlpA 近标量（s43 slope .797/absctl_r .996/top10 10/mean|ctl| .80；new541 .788/.997/10/.79；s42 1.024/.988/9/1.03），textA 近标量（s43 .948/.991/10/.88；s42 1.334/.999/9/1.35；new541 .886/.987/9/.85），voutA 近标量（s43 .414/.959/9/.43；new541 .407/.953/9/.43；s42 .277/.791/7/.33），kA 中间（s43 .497/.910/8/.60；s42 .846/.984/8/.91），attA/decA 重排更强（s43 .150/.772/6 与 .115/.907/8；s42 .247/.844/6 与 .066/.417/3），per-head K slope h0..h3 .956/.836/.896/.781、absctl_r .989/.973/.993/.971、top10 10/9/9/9；A_minimum 中 Q 匹配相对自身 baseline 非纯标量（s43 slope 1.719/absctl_r .855/top10 8；new541 1.493/.681/5；s42 1.046/.969/9），而是把敏感度排序对齐到 B 基线（对齐后 absctl_r .986/.972/.978）；reader 状态与 decoder 梯度（field_reader_state_summary.json，s43 B-on-BZ n4 100 目标）：各置换 reader 输出 norm ratio .981/1.000/.989/.988/1.027/1.015（attA/decA/kA/voutA/mlpA/textA）、cosine .987/1/.997/.990/.992/.981、去标量残差 .161/0/.073/.138/.128/.193；用 B decoder 梯度 <g_B,Δr> 预测 margin 变化：attA/kA/voutA/mlpA 相关 .9998/.9998/.9999/.9999、斜率 .86/.92/.88/.62，decA Δr=0 但场降至 13%/10%，textA 相关 -.74/slope 1.29（mean shift）⇒ 场宽差异来自 decoder 对 reader 方向残差的近线性放大而非 reader 范数；s42 对照（field_reader_state_summary_s42.json）：reader norm ratio/cosine/残差 attA .977/.989/.146、kA .997/.9998/.021、voutA .980/.990/.140、mlpA .951/.994/.110、textA .983/.993/.118；<g_B,Δr> corr .9998/.99997/.99985/.9926/.9993、slope .985/.982/.992/1.237/1.532（符号均一致；s42 textA 与梯度正相关 vs s43 -.74）；new541 复现（field_reader_state_summary_s43new541.json）：reader norm/cos/残差 attA .981/.987/.161、kA .989/.997/.074、voutA .987/.990/.138、mlpA 1.027/.992/.128、textA 1.015/.981/.193，<g_B,Δr> corr .9994/.9989/.9999/.99995/-.625、slope .862/.919/.880/.586/1.283（符号 attA/kA/voutA/textA 1.0，mlpA .84）；query 位置分解：s43 主窗/new541 梯度范数集中 pos2 7.09/6.04 与 pos4，attA/kA/voutA/mlpA pos2/pos4 abs share .61/.31、.71/.24、.47/.45、.46/.50（new541 .60/.32、.71/.23、.47/.46、.46/.51），pos2 与 dm 强正相关（.98-.99）、pos4 强负相关（-.72～-.96）近似抵消，textA pos2/pos4 .69/.27 corr -.73/+.76；s42 则 pos4 主导：kA/textA pos4 share .91/.92（corr .955/.995）、mlpA .66，attA/voutA pos2 .57/.53 但 pos2/pos4 同向正相关（.83-.99）；最小充分性链路（state_s43_n4_A_minimum，100 目标）：A_min baseline 相对 B reader norm/cos/残差 .989/.9972/.074、<g_B,Δr> corr .9998/slope .923/sign 1.0；Q 匹配相对 A_min baseline reader 1.011/.9975/.070、<g_B,Δr> corr .9995/slope .921/sign 1.0 ⇒ Q 匹配仅约 7% 方向残差经 B decoder 梯度放大为 sd .1109→.2092/q90 .2204→.3828；位置分解：A_min baseline/B 的 pos2/pos4 share .701/.241（corr .992/-.958），Q 匹配 baseline pos2/pos4 .732/.198（corr .995/-.961），同型反向抵消；new541 复现 A_min baseline/B reader .989/.9971/.075、Q 匹配 1.012/.9975/.071，corr .9991/.9988、slope .923/.921，pos2/pos4 .705/.237 与 .738/.192（corr .986/-.927、.996/-.958）；s42 A_min baseline/B .997/.9998/.021、Q 匹配 1.002/.9998/.019，corr 1.0/.9998、slope .978/.971，pos4 share .943/.913（corr .967/.932）；实际场 Q shrink 剂量响应（field_s43_n4_q_dose，100 目标）：t=0/.25/.5/.75/1 时 sd .2011→.1771→.1478→.1210→.1025（降幅 11.9/26.5/39.8/49.0%）、q90 .3696→.3309→.2792→.2487→.2286（10.5/24.5/32.7/38.2%）、frac .32→.29→.26→.19→.14，t=.5 达全剂量 sd/q90 降幅 54.1%/64.1%，配对 bootstrap 中 t≥.5 三项减量 CI 均排除 0（t=.25 frac CI 含 0）。reader 状态（field_s43_n4_q_dose/reader_states.npz）：t=.25/.5/.75/1 的 norm .996/.992/.988/.984、cosine .9997/.9987/.9972/.9953、方向残差 .024/.050/.075/.096（≈线性）；<g_B,Δr> 对实际 margin 变化 corr .99996/.99988/.99974/.99955、sign 1.0、slope .978/.950/.922/.898（全剂量约 10% 饱和），pos2/pos4 share .692/.245→.716/.219，corr 反向 .98-.995/-.93-.97。门限与裁决不变。 **encoder→reader→decoder 统一读出**（`encoder_reader_state_summary.json`，s43 B-on-BZ n4 100 目标）：在 B 模型上换入 A 图像编码器组件后捕获 reader 输出并以 B baseline `g_B` 一阶预测——`swapHead_A` reader norm/cos/残差 `.990/.9956/.094`、Δmargin mean `−.4264`/rms `.4316`、corr `.9995`/slope `.919`/sign `1.0`（pos2/pos4 `.670/.265`，corr `.992/−.957`）；`swapCoreBlock1_A` `.998/.9998/.018`、Δmean `−.0364`/rms `.0409`、corr `1.0`/slope `.978`；`swapCoreSSM_A` `1.000/.9973/.073`、Δmean `+.0174`/rms `.0424`、corr `.9997`/slope `1.044`/sign `.906`；`swapAll_A` `.983/.9853/.171`、Δmean `−.6747`/rms `.6870`、corr `.9993`/slope `.849`/sign `1.0`（pos2/pos4 `.741/.185`）；`base_batch8` 恒等（corr/slope `1.0`）。图像编码器置换的场宽变化同样由 reader 小方向残差经 B decoder 梯度线性读出，与 reader/Q 组件干预统一。跨 seed/窗口复核（`encoder_reader_state_summary_s42.json`、`encoder_reader_state_summary_s43new541.json`）：s42 swapHead/swapCoreAttn(blocks0–1)/swapAll reader norm/cos/残差 `1.008/.9979/.065`、`.995/.9997/.026`、`.992/.9938/.111`，corr `.99986/.99998/.99931`、slope `1.018/.976/.909`、sign 均 `1.0`，pos4 与 pos2 同号正相关（pos4 share `.228/.719/.844`、corr `.969/.992/.993`；pos2 `.504/.162/.078`、corr `.594/.715/.803`），不反向抵消；new541 三 cell 残差 `.095/.036/.172`、corr `.9983/.99997/.99827`、slope `.918/.963/.848`、sign 均 `1.0`，pos2/pos4 `.670/.266`、`.258/.687`、`.739/.188`（corr pos2 `+.981/+.974/+.986`、pos4 `−.889/−.768/−.922`），逐位复现主窗。全 100 目标场指标一阶读出复核（`reader_readout_full100_summary.json`、`decoder_reader_full100/`）：除 textA（Δmargin 均值 +2.14、查询分布变化大，s43 中心化 corr −.19、new541 −.67、场宽预测失败）与 decA（decoder 侧 Δr=0 对照）外，各 reader/encoder/Q 干预的 100 目标 own/same Δmargin corr 多在 .994–1.0（多数 ≥.998），重建 sd/q90/frac 与逐目标 control 位移定量一致（s43/new541 编码器 sd/q90 捕获 .95–1.18、s42 swapAll 因实际场变太小高估 1.5–1.8×；attA/kA/voutA/mlpA sd 捕获 .987–1.107，mlpA 有 +.032 常数偏移但居中残差 .0004；Q shrink 剂量 sd 捕获 1.02–1.04、t=1 q90 捕获 .83；A_min Q 匹配用局部梯度 corr .9987、slope 1.10、sd/q90 捕获 .91/.94）；dctl corr .9915–.9999、top10 8–10/10。decoder 路径二次响应复核（`reader_readout_curvature_summary.json`）：除 textA 外，s43/s42/new541 各干预的一阶残差与 midpoint 二次项 `b_hat` corr `.985–1.000`，二次校正后残差/Δmargin RMS `.000–.006`（线性 `.011–.787`），100 目标 sd/q90/frac 与 actual 近逐位一致并消除 s42 swapAll/q dose t=1 的场宽偏差（s42 swapAll sd/q90 `.099/.224` vs `.099/.226`；s43 q dose absmean `.230/.14` vs `.229/.14`）；textA 仅部分改善（残差 `.232→.071`、`.230→.072`、`.347→.079`）仍有更高阶非线性（s43 sd/q90 `.235/.421` vs `.192/.338`）。100 目标 orth×uB 网格复核（`grid_reader_link_full100_summary.json`）：对称端点二次读出将四格 Δmargin 残差降到 `.000–.003`（单点线性 `.012–.109`），逐格场指标 capture `.95–1.00`；s43/new541 的 orth×uB 交互 sd/q90 actual `.0289/.0555` 与 `.0284/.0671`，单点线性仅捕获 sd `.61/.63`、q90 `.55/.53`，对称直接捕获 sd `.976/.974`、q90 `.946/.979`，沿边链式 `.99+`；s42 小交互（sd `.0044/.0041`）对称捕获 `≈1.0`，说明 G4 super-additive 交互可由 reader→decoder 二次读出闭合。encoder→reader 路径分解（`encoder_reader_decomp_summary.json`）：message 恒等式误差 ≤4e-6，公式与保存 reader 状态 maxdiff ≤3.7e-6；`swapHead_A` final r value/key/inter share `.978/.107/.034`（new541 `.977/.112/.037`；s42 `1.013/.109/.046`），margin 投影 value share `.913/.910`、key `.096/.100`（s42 value `1.24×`/key `−.23×`）；`swapAll_A` s43/new541 投影 mean value `.766/.773`、key `.391/.395`、inter `−.157/−.168`（s42 `.882/.127/−.008`）；`swapCoreBlock1_A` key 主导 margin（`−.035 vs −.003`），`swapCoreSSM_A` value/key 近抵消（`+.134/−.119`，net `−.0024`）；new541/s42 `swapCoreAttn_A` key 投影份额 `.73/.15`。扩展至全部 23 encoder cells（含 headSVD1/5/20、CoreBlock0/1、SubAttn/SubMLP、Core、SSM；probe_records 100 目标）：公式与保存状态 maxdiff ≤3.5e-6，二次校正后残差/Δmargin `.0001–.0057`（b_hat 与一阶残差 corr `.980–1.000`），sd/q90/frac 重建与 actual 近逐位一致（如 s43 headSVD1 `.1482/.293/.23` vs `.1487/.294/.23`、SubMLP `.1754/.331`、Core `.1703/.352`、SSM `.2129/.438`；s42 CoreSSM mean `−.488` 但 sd/q90 `.0758/.164` 与 actual `.0759/.164` 一致）；headSVD1/5/20 value 主导（val `−.551/−.525/−.419` vs key `+.064/−.017/−.043`），s43 SubMLP key `−.076` 主导（val `−.030`）、SubAttn margin 近零，s43 Core val `+.079`/key `−.219` 反号，s42 CoreAttn 仍 value 主导（`−.119/−.020`）。Z 轴 uB/uAperp 路径分解（`z_axis_reader_decomp_summary.json`）：uB 干预同时作用于 reader value 与 attention-key 路径——s43 `B_uB_zero` margin 投影 `−.728 = −.630 − .716 + .619`，`A_uB_transplant_B` `+.395 = +.151 + .142 + .102`，`B_uB_transplant_A` `−.473 = −.250 − .335 + .112`；uAperp 对照仅 `+.01/+.03`；new541 复现，s42 同型但幅度更小；二次读出重建 sd/q90/frac 近逐位一致（s43 `B_uB_zero` `.1040/.221/.14` vs `.1048/.219/.14`，`A_uB_transplant_B` `.1419/.299/.22` vs `.1415/.298/.22`）。reader-state 干预的 decoder token 非线性分解（`readout_cases_summary.json`）：Q shrink/encoder swaps 的 `b_hat` 与 `nl_total` 几乎一致（s43 swapAll `.1168` vs `.1199`；new541 `.1209` vs `.1241`），局部正曲率（s43 pos2 局部份额 `.83–.85`，s42 pos4 `.745`）与负 `2×4` pair 交互（order2 abs `.74–.84`）抵消；`textA` order3+ abs `.620`（其他 `≤.0066`）、`b−nl=+.151`、top pair `1×2`，解释其二次展开残留。reader 组件路径分解（`reader_component_path_decomp_summary.json`）：`kA` 100% attention（投影 `−.490`/actual `−.451`），`mlpA` 100% MLP tail，`voutA` value/out `.378/.539`（投影 `−.270/−.212`；s42 out `+.029` 反号），`attA` s43/new541 attention 主导（投影 `−.706/−.716` vs actual `−.586/−.597`）而 s42 value 主导（`−.228` vs attn `−.138`），`textA` final r 变化 `.928/.927` 为 query_resid（s42 `.981`）、attn 仅 `.072/.073`（`.019`），margin 投影 query_resid `1.749/1.755` vs actual `2.139/2.137`——解释其大均值位移与非线性来自 query 残差路径。reader-state 方向几何（`reader_state_direction_geometry_summary.json`）：Q shrink/kA/A_min 近共线（cos `.969/.964`）并与 encoder head/swapAll `.636/.712` 同向；value/out/MLP/text 形成第二簇（attA-voutA `.920`、voutA-mlpA `.763`、mlpA-textA `.628`）；PCA 前两方向解释 s43 `.483+.239`、new541 `.525+.259`、s42 `.423+.190`，new541 与 s43 几乎逐位复现，s42 同簇但更弱。Z 轴 uB 几何（`reader_zaxis_direction_geometry_summary.json`）：uB 干预均落入 QK 轴（s43 `B_uB_zero` vs `q_shrink`/`swap_kA` `.995/.958`、`AZ_uB_transplant_B −.952/−.934`；new541 同），uAperp 对照正交（`≤.29`）；s42 uB 同轴但 encoder head 不再对齐。orth×uB 网格方向几何（`grid_reader_direction_geometry_summary.json`）：orth 与 uB 位移近正交（s43 `.003`、s42 `−.101`）、跨水平近平行（`.944/.974`、`.983/.962`），四方向前两 PCA 解释 `.989/.996`；网格 uB 位移沿 QK 轴（`q_shrink` cos `−.952/−.977`、s42 `−.910/−.941`），orth 与 QK/value 轴仅 `.04–.28`。orth×uB 交互来源分解（`grid_bilinear_decomp_summary.json`）：s43 `own_mean` 交互 `.0871 = .0058 bilinear + .0813 coupling`、`own_sd .0289 = .0079 + .0210`、`q90 .0555 = .0242 + .0313`；new541 同型；s42/s42 new541 耦合更占主导（`own_sd .0044 = −.0007 + .0051`）；reader 状态耦合向量 `r11−r_lin` 平均范数 `1.061/1.118/.345/.360`，相对 reader 输出范数 `.0189/.0198/.0056/.0059`（约 1.9%/2.0%/0.56%/0.59%），但相对 orth@AuB 单轴位移范数达 `.644/.678/.342/.348`；路径分解（`grid_coupling_path_decomp_summary.json`）显示 value 路径主导：s43 耦合 norm `1.075`（value/key/inter 份额 `1.021/.241/.097`），decoder 投影 total `.0781` ≈ value `.0839` + key `−.0124` + inter `+.0066`（new541 `.0914/.1050/−.0175/+.0039`，s42 `.0136/.0134/+.0010/−.0008`，s42new541 `.0164/.0169/+.0004/−.0010`）。说明超加和由 uB 放大/改变 orth 诱导的 value 路径位移驱动，decoder 双线性只占少部分并放大该耦合。耦合分量 decoder 充分性（`grid_coupling_sufficiency_summary.json`）：s43 耦合 margin `.0837` 单 value 分量捕获 `1.072`（key `−.151`、inter `+.082`），own_sd capture `.856`；new541 `1.147/1.003`，s42 `.985/1.116`，s42new541 `1.033/1.100`——value 路径分量几乎单独复现耦合效应。耦合投影位置分解：s43 total pos2 `+.1046`（share `.697`）与 pos4 `−.0360`（`.240`）相消，new541 同型；s42/s42new541 由 pos4 主导（`.827/.851`）。计数/网格分解（`count_grid_bilinear_decomp_summary.json`，fixed n4 轴 n2/n3 已用 full-grid `Aorth_BuB` 重跑）：fixed n4 轴 n2/n3/n4 s43 own_sd `−.00102/+.00361/+.03339` = bilinear `−.00154/+.00251/+.00844` + coupling `+.00052/+.00110/+.02495`（capture `1.51/.695/.253`、coupling/orth `.032/.237/.644`）；s42 `+.00005/+.00154/+.00504` = bilinear `−.00025/+.00006/−.00077` + coupling `+.00030/+.00149/+.00581`（`.165/.237/.342`）；own-count 轴 n2/n3 s43 own_sd `.00256/.00258`（capture `54.8%/7.8%`、coupling `.00115/.00238`）、s42 `.00021/.00108`（`9.7%/8.9%`、`.00019/.00099`）。原 `A_uB_transplant_B` 缓存仅改 n4 行导致 fixed-grid n2/n3 伪影；已改用同一固定 n4 轴、逐行公式等价的 `orth_ub_grid_caches_*_full/s*_Amean_Aorth_BuB` 重跑并恢复。fixed n4 轴 coupling 随 count 增强，但两网格轴定义不同（仅 n4 一致），不能据此抽纯 count 标度。count 路径分解（`grid_coupling_path_decomp_summary.json` 新增 fixed_n2/fixed_n3、own_n2/n3；路径和 maxerr `≤1.5e-8`）：fixed n4 轴耦合仍由 value 路径主导（value norm share s43 n2/n3 `1.018/.981`、s42 `1.046/.975`；own 轴 s43 `.858/.964`、s42 `.919/.951`），fixed 轴耦合 norm 随 count 增大（s43 `.249/.335`→n4 `1.075`、s42 `.290/.315`→n4 `.347`），decoder 一阶投影与 coupling margin 同号且量级一致（s43 n2/n3 total `+.0033/−.0043` vs `+.0025/−.0045`；s42 `+.0085/−.0031` vs `+.0084/−.0033`），value 为 total 同号主项（s43 `+.0062/−.0064`、s42 `+.0135/−.0028`）；own n2 路径混合（s43 total `+.0327` value/key/inter `.0160/.0061/.0106`、share `.489/.186/.325`；s42 `.0079/.0075/−.0015`、share `.566/.540`），own n3 total 近零（s43 `+.0001`、s42 `−.0016`）且 val/key 抵消。同 count 目标 fixed/own 轴状态几何（`count_axis_state_geometry_summary.json`）：耦合向量逐目标 cos s43 n2/n3 `.354/.560`、s42 `.903/.944`，Aorth_BuB 位移 cos s43 `.242/.529`、s42 `.782/.957`，decoder 梯度几乎相同（g cos `.971–1.000`），s43 n2 own 轴耦合范数 `1.450` vs fixed `.249`（投影 `+.0327 vs +.0033`，own pos2 share `.742 vs .575`）；count token-NL 逐图配对 bootstrap（B=2000，`recent_decomposition_bootstrap_summary.json` 新增）：s43 own n2 total nl `−.00414 [−.00549,−.00236]`、local `−.00822 [−.01260,−.00228]` 排除 0；s43 fixed n3 actual `+.00361 [+.00086,+.00621]` 但 total nl CI 含 0；s43 fixed n2 actual `−.00102 [−.00274,+.00049]` 与 s42 fixed/own n2 actual CI 含 0；s42 fixed/own n3 total nl 均 `+.00021 [+.00008,+.00033]`。独立窗口 new541 count 复现（32 目标，现场编码）：fixed n4 轴 s43 own_sd n2/n3/n4 `−.00140/+.00125/+.01659`（coupling `−.00068/+.00089/+.01232`、coupling/orth `.029/.241/.678` vs 主窗 `.032/.237/.644`），s42 `−.00006/+.00108/+.00362`（`.158/.239/.348` vs `.165/.237/.342`）；own 轴 s43 n2/n3 `−.00126/+.00142`（`.556/.142` vs `.564/.135`），s42 `+.00070/+.00070`（`.338/.225` vs `.335/.209`）；s43 own n2 mean coupling `+.0305` 复现 `+.0291` 而 own_sd 小交互不跨窗稳定；token-NL s43 own n2 net `−.00277`（主 `−.00414`，两窗 CI 均排除 0）、s42 四格 net `.00005/.00021/.00011/.00022` 与主窗近一致；状态几何耦合 cos s43 `.393/.668`、s42 `.894/.940`（主 `.354/.560`/`.903/.944`），g cos `.973–1.000`。count grids 32 目标 bootstrap（B=2000）：s43 fixed n4 own_sd bilinear `.00844 [.00174,.01408]`/coupling `.02495 [.01265,.03579]` 排除 0；fixed n3 bilinear 排除 0 而 coupling 含 0；own n2 sd actual/bilinear/coupling 均含 0 但 mean coupling `.02915 [.02744,.03088]` 稳健；own n3 actual/coupling 两窗均排除 0；s42 n2 sd 全含 0、n3 fixed/own actual 与 coupling 排除 0。耦合路径 new541 count 复现：fixed n4 轴 s43 n2/n3 norm/value-share `.222/1.069`、`.336/.984`（主 `.249/1.018`、`.335/.981`），s42 `.286/1.039`、`.306/.981`；own 轴 s43 n2 norm `1.419`、value share `.864`、投影 `+.0341 = val +.0168 + key +.0063 + inter +.0109`（主 `1.450/.858/+.0327 = +.0160/+.0061/+.0106`），own n3 norm `.216/.955`；s42 own n2/n3 同型；token 级 new541 s43 own n2 `Aorth_BuB/Borth_BuB` pos2 `−.0822/−.1211`、pos4 `−.0437/−.0554`、pair24 `+.0967/+.1247`（主 `−.0846/−.1216`、`−.0462/−.0572`、`+.1008/+.1271`），fixed n3 pos2 `−.0046/−.0033/−.0031`、pair24 `.0027/.0019/.0008`。耦合分量充分性 count 扩展（read fit/margin err ≤1.3e-4/2.0e-5）：fixed n4 轴 n2/n3 coupling margin 由 value 捕获且超额（s43 fixed n2 `.0025` → value `1.843`/key `−.337`/inter `−.512`、n3 `−.0045` → `1.446/−.424/−.016`；s42 `.0084` → `1.579`、`−.0033` → `.923`），own n2 value 仅约半（s43 `.0291` → `.479/.205/.330`、s42 `.0139` → `.569/.537/−.105`），new541 复现（`.0305` → `.485/.205/.324`、`.0142` → `.581/.515/−.095`）；sd_capture 小效应分母近零不作强解释。decoder blockwise 定位（`grid_token_blockwise/summary.json`，10 数据集；校验 maxerr ≤7.6e-6/2.4e-6）：s43 n4 local curvature `+.03649` 主要由 decoder.norm `+.01871` + blocks0–11 `+.01308` + blocks12–23 `+.00419`，pair24 effect `−.02284` 由 norm `−.01338` + blocks0–11 `−.00761`（new541 n4 复现 local `+.02527` → norm `+.01401`/blocks0–11 `+.00697`、pair24 `−.01574` → norm `−.01083`/blocks0–11 `−.00421`）；s43 own n2 相反，local `−.00822` 由 blocks0–11 `−.00853` 主导、pair24 `+.00313` 由 blocks0–11 `+.00317` 主导（new541 own n2 同型 `−.00422/+.00077`）；s43 fixed n3 local `−.00099`/pair24 `+.00094` 分布较均匀，s42 fixed/own n2/n3 小项多在 blocks0–11。new541 6 格 32 目标 VJP（`orth_ub_grid_vjp_summary_new541.json`）：s43 gnorm 沿 Aorth uB 0/A/B `.0380/.0635/.1102`、Borth `.0414/.0687/.1188`，pooled 梯度份额 `.348/.149/.0608` 与 `.314/.139/.0604`，top1/top5 份额 `.078/.145/.214` 与 `.247/.464/.695`，网格交互 gnorm `+.0034`/pooled `+.0090`/top1 `+.0038`/top5 `−.0060`；s42 gnorm `.0447/.0505/.0569`（Aorth）与 `.0426/.0493/.0558`（Borth）、pooled `.606/.492/.404` 与 `.660/.526/.435`，交互 gnorm `+.0001`/pooled `−.0030`/top5 `−.0130`；own-same margin 差 ≤.02、gnorm 差 ≤.0007。

坐标上，C573 两 seed 的 dw/dv 都有贡献：B−A correct-logit 差 +.377/+ .632，alt-logit 差
−.335/−.555；own/diff/same 的全词表 LSE 的 B−A 在每 seed 内几乎相同（42 约 −.563，43 约 +.232），
故 Δ 不是分母/LSE 伪迹。逐 count 幅度很不均匀：B−A Δ 在 seed42 n2/n3/n4=+.912/.099/+1.127，
seed43=+.676/.629/+2.255；所有类别都为正，但不能用总体均值掩盖 n3(42) 的小效应与 n4(43) 的控制尾部。

**C573 对 C535 复现边界的两个审计。** (i) C529 的 donor 由 `crc32(target|kind) % 当前类池大小`
选择；每类 18→100 后，原 54 目标的 diff/same donor 仅 1/54、0/54 保持不变。因此 expanded grid 中
`rep<18` 的 54 目标不是 C535 同 donor 条件。事后 54 池桥接（仅诊断）仍得 A42/A43 Δ=.074/.055、
B−A=+.722/+1.259。(ii) C535 A42 的 Δ=.476 未在 C573 A42 重现；两次训练核心源码/init/seed/配方相同，
step1–3 事件一致，step4 起出现微小 total-loss 差异并放大。故只能声称 **C573 内部同网格 A/B 配对成立**，
不能声称 C535 绝对基线或 +.199 效应量可逐位复制。另因未单独保存逐批 index/mask SHA，
轨迹配对只由 step1 相等、18 个数据/掩码代理 tag 全程一致与 RNG 路径审计支持，报告已记为协议偏差；
held-out 目标级配对是精确的。

**C569：固定图像/shared 的 text-scope A/B（2026-12-16，同 0.3B/B1/g4/100 步，双网格 529000 与新 536000）。**
两臂 image_online/shared_online 权重经 100 步 ckpt 逐张量比较均与 p0h 相同，故图像 Z 固定；但文本 online、
txt_from_img、decoder 与文本头仍训练，**不是 decoder-only**。正确端点
\(\Delta=M_o-M_d\) 的 B−A 配对增量在 529000 为 **+.9604** [+.813,+1.110]、
在未参与选择的 536000 为 **+.9571** [+.813,+1.104]，两网格均 54/54 改善；
\(\Delta_{\rm ctl}\) 的 B−A 约 +.006/+ .002，CI 跨 0。固定图像 Z 后增量没有消失，
说明文本 reader/decoder 通路可以直接学习该交叉差分，C535 的增益不必主要来自源整形。

**但不能把 margin 增量等同于普遍生成改善。** 536000 上 A/B 的固定 successor 二候选正确率都是 .667：
A 对 count3/4、count2 错，B 对 count2/4、count3 错；own CE 的 B−A=−.186，CI [−.376,+.013] 跨 0。
补充全词表 argmax（post-hoc）显示 A 的 54/54 都预测 three，仅 18/54 正确；B 的 argmax 全在
two/three/four，own 正确 **36/54**（count2/4 各 18/18，count3 0/18）。donor_diff 下 B 的 donor 词
argmax 也为 36/54，但仅覆盖 3→4 与 4→2，2→3 为 0/18 ⇒ 存在部分真实源跟随，方向极不均衡；
该探针需在下一轮预注册，不能用固定二候选指标掩盖全局先验变化，也不能据此宣称自由 AR 生成。
B 的 \(M_o\) .088→.514、\(M_d\) −.125→−.656，两侧共同贡献；D_ce 的 B−A=+.529，
表明 different-count 源相对 same-count 源的 CE 显著恶化。zero-invalid CE 1.85→7.96
（OOD 标定代价；zero-attn CE 1.32→1.16，不能混同）。末 20 步 active 文本总梯度均值
5.04 对 A 2.45（2.06×，超过 C569 预注册 1.5× 停止线），文本 PR .984×、z_std_txt 1.025×，
cross_txt .221 对 .457；无 NaN。`grad_norm_shared` 参数组名不等于 `shared_online` 模块，
不能用该 tag 推断共享 core 更新。

**裁决：MECHANISM_STRONG / PARTIAL_SOURCE_FOLLOWING / GRADIENT_COST。** 不延长、不扫 τ/ε/λ、不转默认。
下一次必须以候选判别/完整答案 CE 与自由 AR 生成为主门，并先分解梯度来自 own 项、donor 项还是控制项；
不得再只用 Δ 证明“decoder 内容消费”或自然图像语义对齐。

**边界（诚实）。** (a) S1–S9 是实数恒等式、`max` 的零点刻画与指数单调性，**不**证优化可达、不证泛化、不证语义 grounding；(b) $\tau,\varepsilon,\lambda$ 的最优值无理论保证，只能预注册后测，且 $\tau$ 绑定温度（S9）；(c) 控制项只挡身份/新颖度捷径，**不挡记忆**：必须用 held-out 图像与重采样 donor 判；(d) 合成域对 Flickr 训练的 checkpoint 是 OOD；(e) 单 checkpoint、单渲染器、计数范围 2–4；(f) 3 源前向约 3× cross-text 代价，$B=1$ 时方差须单独报；(g) 与主 CE 竞争可能牺牲主任务，G2 必须同时报；(h) SNC 仍默认关闭；C535 只有合成计数域、单 seed、100 步 A/B，不能据此声称自然图像/语义对齐、decoder-only 因果或长期稳定。

**Lean（已过）。** `lean-math/LeanMath/Encoder/SourceNecessaryContrast.lean`：S1 `contentContrast_add_bias`；S2 `contentContrast_zero_of_common_mode`、`common_mode_loss_floor`；S3 `source_independent_loss`、`source_independent_loss_pos`；S4 `identity_shortcut_floor`；S5 `sncLoss_eq_zero_iff`；S6 `contentContrast_antisymm`、`contentContrast_swap_words`、`contentContrast_double_swap`；S7 `odds_ratio_of_contrast`；S8 `gain_lower_bound`、`unreachable_of_gain_small`；S9 `contentContrast_scale`；辅助 `deadzone_nonneg`、`deadzone_eq_zero_iff`、`sncLoss_nonneg`、`contentContrast_self`。`lake build LeanMath.Encoder.SourceNecessaryContrast` 与 `lake build LeanMath` 均通过，无 `sorry`；`#print axioms` 只显示 `propext` / `Classical.choice` / `Quot.sound`（与 Mathlib 一致的三个标准公理），无自定义公理。

---

<a id="sec-2.2.133"></a>
#### 2.2.133 slot 专用 K/V 与 decoder 独立通路：源选择、汇聚核与梯度连通的分界（DEV，Lean 已过；只读 Q/K/V 未过，B 机械门禁过但源响应弱；未接入生产、未训练）

**问题与非目标。** C397/C397b 的 extra slots 与逐 slot 输出残差没有通过初始化预检：同 seed、同 `slot_q` 下 `h_slots rank99` 为 3→3、槽间 |cos| .796→.818。该结果不能区分两类原因：(i) 所有 slot 仍使用共享的 source K/V，读到相近的源消息；(ii) slot 与主 query 在同一 decoder 中共享 QKV/MLP，独立 reader 输出又被压到同一低秩子空间。本节分别提出 **slot 专用 K/V** 与 **独立 slot 编码 + 主行单向读取**，先推导它们在什么条件下可能突破、在什么条件下只是重新参数化，以及梯度是否真的可达。

本节**不**声称：增加参数就能恢复 instance 身份、提高检索或通过 CE 门禁；也不重复 C332/C337 的“源 token 直接 append 到共享 decoder”实验。C332/C337 已显示直连接口可降低部分 CE，却没有建立 own−donor 选择性，因此优化/任务侧的反证仍然成立。

**记号与现有数据流。** 对 batch 中一条样本，源共同 Z 为 \(s_j\in\mathbb R^d\)，\(j=1,\dots,N\)；第 \(i\) 个 slot 的 query 为 \(q_i\)，注意力权重 \(w_{ij}\ge0,\ \sum_jw_{ij}=1\)（无效 key 已在 softmax 前屏蔽）。现行 reader 先由共享 \(W_K,W_V\) 得到 \(k_j^0=W_Ks_j+b_K\)、\(v_j^0=W_Vs_j+b_V\)，再计算
\[
m_i=\sum_j w_{ij}v_j^0,\qquad z_i=F_{\rm shared}(q_i,m_i),
\]
其中 \(F_{\rm shared}\) 包含共享 `out`、残差、Norm 与 MLP。主文本行与 slot 行随后进入同一个 `TextDecoder`；默认 hybrid 主干同时含 self-attention 和 SSM。以下所有量均按单样本定义，\(B=1\) 可行，不使用跨样本统计。

### A. slot 专用 K/V

**定义 A1（K 残差，候选首选）。** 对 slot \(i\) 的源 key 使用
\[
k_{ij}=k_j^0+\gamma_K U_i^K V_i^K s_j,\qquad
\ell_{ij}=\frac{q_i^\top k_{ij}}{\sqrt{d_h}},\qquad
w_{ij}=\operatorname{softmax}_j(\ell_{ij}),
\]
其中 \(V_i^K\in\mathbb R^{k\times d}\)、\(U_i^K\in\mathbb R^{d\times k}\)，\(k=8\)、\(\gamma_K\) 固定且非零；主 query 行仍用共享 \(k_j^0\)。value 暂保持共享。K 残差改变的是**每个 slot 的源打分与支撑**，不是对已汇聚消息做事后旋转。

**定义 A2（V 残差，只作分解/诊断，不单独作为源选择臂）。**
\[
v_{ij}=v_j^0+\gamma_V U_i^V V_i^V s_j,\qquad
m_i=\sum_jw_{ij}v_{ij}.
\]
若 \(U_i^V,V_i^V\) 对所有源 token 共享，则有
\[
m_i=\underbrace{\sum_jw_{ij}v_j^0}_{m_i^0}
+\gamma_V U_i^V V_i^V\underbrace{\sum_jw_{ij}s_j}_{\bar s_i}.
\]
因此 V 残差可在 \(w_{ij}\) 固定时改变保留下来的均值方向，但**不能改变权重，也不能恢复加权和的核中分量**。

**K1（V 线性；Lean `valuePool_linear`）。** 对固定 \(w\) 与任意线性 \(T\)，
\[
\sum_jw_jT(s_j)=T\!\left(\sum_jw_js_j\right).
\]
这说明“先对每个 \(s_j\) 做同一个逐 slot V 映射，再池化”与“先池化，再做该映射”在固定权重下完全等价。若 \(T\) 位于共享 `out` 之前，它与“汇聚后接逐 slot 复合线性映射”等价；这与 C397b 在 `out+MLP` 之后加残差的位置不同，但不改变下面的核结论。

**K2（零和差模仍不可见；Lean `zeroWeightedDifference_invisible`）。** 若源扰动 \(\delta_j\) 满足 \(\sum_jw_{ij}\delta_j=0\)，则对任意线性 \(T_i\)，
\[
\sum_jw_{ij}T_i(s_j+\delta_j)=\sum_jw_{ij}T_i(s_j).
\]
所以 V 专用化不是源选择机制；它只能改变已保留均值的读出几何。特别地，均匀权重 \(w_{ij}=1/N\) 时，所有 \(\sum_j\delta_j=0\) 的源差异都在该消息的核中。

**K3（K 可改变源偏好；Lean `slotK_changesScore_witness`）。** 取 \(d=1,q=1\)，共享/零 K 映射给 \(k(1)=1,k(-1)=-1\) 同为 0 分，而 \(K_1=\mathrm{id}\) 给二者 \(+1,-1\) 分。因此存在逐 slot K 参数使原先不可区分的两个源方向获得不同 logits。结合 §2.2.121 的两点 softmax 权重比 \(\exp(2x/T)\)，非零分数差可改变权重；这只是可达性 witness，不保证训练后学到有意义的实例选择，也不保证注意力熵降低会提高 RSA/检索。

**K4（容量与秩边界）。** 每个 slot 的 reader 输出仍只有 \(d\) 维，\(r\) 行矩阵秩仍 ≤r（复用 §2.2.122 S1）。K 专用化只改变每行能读到的源组合，不突破“每行 \(d\) 个数”的信息计数上界；它也不保证不同 slot 学到不同源子集。

**K5（更省的 Q 替代；Lean `slotQ_changesScore_witness`）。** 若只给 slot query 加独立低秩残差 \(\Delta q_i=\gamma_Q U_i^QV_i^Qq_i\)，则源分数变为 \((q_i+\Delta q_i)^\top k_j^0/\sqrt{d_h}\)，同样能改变源选择。二维 witness 中 \(q=(1,0)\) 对 \(k_+=(1,1),k_-=(1,-1)\) 的初始分数都为 1，交换坐标后分别变为 +1/-1。它与 K 专用化的差别是：Q 残差只作用于 \(r\) 个 query，source K 仍共享；K 残差则允许同一 source token 的 key 随 slot 改变。两者都不是“事后输出旋转”。**首选先检验 Q**，因为参数与计算更小；若 Q 能改变权重却仍无 source-specific 收益，再检验 K，而不是同时开启 Q/K。

**A 的小 batch、梯度与代价。** K/V 残差只依赖当前样本的 \(q_i,s_j\)，无 batch 统计、队列、EMA 或推理期历史；\(B=1,g=1\) 与 \(g=4\) 均有定义，梯度累积和 DDP 沿用现有 reader 参数路径。新增参数为每 slot 两套 \(d\times k\) 矩阵；单独 K 或 V 为 \(2rdk\)，K+V 为 \(4rdk\)。r=8,k=8 时单套为：tiny d=64 **8,192**、small d=128 **16,384**、0.3b d=256 **32,768**、1b d=512 **65,536**、7b d=1024 **131,072**。额外源投影约 \(O(rNdk)\) 乘加；显式 \(k_{ij}/v_{ij}\) 张量为 \(r\times N\times d\)，实现时应按 slot 分块或使用 einsum/SDPA，避免大 \(N\) 时不必要的显存峰值。GPU 路径仍是 matmul/einsum + SDPA，无串行 token 循环（除 batch 行的位置索引）；尚未做编译、bf16 或吞吐实测。

### B. decoder 独立通路

**定义 B1（最小候选：独立 slot 编码器 + 主行末端单向 receiver）。** 为避免共享 decoder 的主行↔slot 混合，把计算拆成三个有向阶段：
\[
h_0=D_{\rm main}(Z_{\rm main}),\qquad
H_s=D_{\rm slot}(Z_s),\qquad
\tilde h=h_0+\gamma_R\,R_Q(h_0,H_s),
\]
其中 \(D_{\rm main}\) 是现有文本 decoder；\(D_{\rm slot}\) 是只处理 \(r\) 个 source-only slot 的小型独立 encoder（首选一个 Transformer block，不接收主文本 hidden、干净 target ids 或 target encoder hidden）；\(R_Q\) 是以主行 \(h_0\) 为 query、以 \(H_s\) 为 K/V 的 cross-attention，\(\gamma_R\neq0\)。共享 LM head 仍只对原有效主行计算 CE。这里的“独立”指 **slot 编码与主序列隔离**，不是把主 decoder 完全复制一份，也不是切断主行对 slot 的读取。

**D1（无 slot→main 边则 CE 梯度严格为零；Lean `noSlotEdge_zeroDeriv`）。** 若主 CE 只依赖 \(h_0\)，而 \(h_0\) 与 slot 参数 \(\theta_s\) 无计算图连接，则无论 \(D_{\rm slot}\) 产生什么，\(\partial L_{\rm CE}/\partial\theta_s=0\)。因此“完全独立、互不通信的双 decoder”不能靠主行 CE 训练 slot 分支；给 slot 行自身加辅助 CE 是另一个目标，不在本候选内。

**D2（零门控同样切断首步梯度；Lean `zeroGate_cutsSlot` / `unitGate_deriv_witness`）。** 若 \(\tilde h=h_0+\gamma_R R(H_s)\) 且 \(\gamma_R=0\)，则 \(\tilde h=h_0\)，slot/receiver 参数在该前向不接收主 CE 梯度。类似地，若把 receiver 的输出矩阵精确零初始化，即使外层 \(\gamma_R\neq0\)，反向传播到其输入侧的首步梯度也为零（输出权重为零）。所以最小候选必须使用**非零小的** \(\gamma_R\) 与非零随机输出投影，不能为“初始逐位等价旧模型”而把新通路完全置零。代价是初始主行会有小扰动，必须与 C397b 一样记录主行 rank/扰动，而不能声称 off/on 初始 logits 相同。D2 的单位门 witness 同时证明非零连接下存在 \(\partial \tilde h/\partial\theta_s\neq0\) 的参数点；不保证实际 CE 对每个参数都非零。

**D3（相同 reader 输出不能被任何确定性 decoder 区分；Lean `decoder_equalMessages_sameOutput`）。** 若两个源在所有 \(Z_{\rm main},Z_s\) 上的 reader 输出都相同，则后续独立 decoder、receiver 或更大的 decoder 都只是这些输出的确定性函数，不能产生源特异的 logits。B 只改变下游函数类与优化路径，不修复已经发生的源信息丢失。

**D4（SSM 历史使“仅屏蔽 attention 的联合序列”不充分；Lean `ssmHistory_witness`）。** 对角 SSM 的一步为 \(h_t=a_th_{t-1}+b_t\)。只要 slot 位于某个主 token 之后，后续 slot 状态就通过 \(a_t h_{t-1}\) 依赖此前主 token；attention mask 不能切断这条递归边。因此若把 main 与 slot 放进同一 hybrid/SSM decoder，必须**分段并在段首重置扫描状态**（或使用彼此独立的序列调用），不能只构造 main↔slot attention mask。B1 使用独立张量/模块，正是为了使 target-blind 前提不依赖尚未实现的 packing/段隔离。

**B 的替代构造比较。**
1. **完整复制主 decoder 作为 slot decoder**：参数与激活约翻倍，但 slot 只有 r=8 行，深度复用的必要性缺乏证据；不作为首选。
2. **联合序列 + attention mask**：attention 可挡边，但 D4 的 SSM 历史仍泄漏；需要新的段重置与 checkpoint 语义，超出最小检验。
3. **只在主 decoder 每层加 slot cross-attention**：可能更强，但同时改变多层主计算与 checkpoint，难定位；先做末端 receiver。
4. **直接 append 全源 token（C332）**：已做过并在 own−donor 选择性上阴性；B 只让主行读取 r 个 slot 摘要，带宽更小，不应重复宣称它等于全源直连。

**B 的小 batch、梯度、checkpoint 与代价。** 独立 slot encoder 只处理当前样本的 r 行，receiver 只处理当前样本的 Lq 个主 query 与 r 个 slot key/value；无跨样本统计，\(B=1\) 可运行。新增参数必须进入 state_dict、optimizer、EMA/保存恢复；旧 ckpt 缺省时按 opt-in 新模块处理，r=0/off 不创建。DDP 只增加普通参数梯度，不需要合并历史或特殊 rank 统计。若 slot block 使用一层、MLP ratio=2，忽略 bias/Norm，slot block 约 \(8d^2\)、receiver 约 \(4d^2\)，合计约 \(12d^2\)：d=64/128/256/512/1024 分别约 **49k/197k/786k/3.15M/12.58M** 参数。主 decoder 深度不增加；额外序列长度为 r，另有一层 r 行 self-attention 与 Lq×r cross-attention。GPU 可继续使用 SDPA、标准 Linear 和梯度检查点；尚未实测 compile/bf16/显存。

### 验证门禁与停止条件（先只读，后训练）

**共同前提：** 所有 off/on 审计先固定模型构造 seed，并记录 `slot_q_sha256`；U/V 初始化使用隔离 RNG，避免开启新模块改变后续共享参数。C397 的单行 rank99 已出现 2/3 的初始化差异，不能把单次 2→3 当配对效应。至少报告多个固定 eval 行，单行只用于形状/梯度冒烟，不用于 RSA/检索结论。

1. **G0 数学/Lean（本节）**：K1–K3、K5、D1–D4 通过；明确不证明训练可达、实例语义或收益。
2. **Q/K 只读接口门禁**：同一 ckpt、同一 `slot_q`、同一源与 query，比较 off / Q-on / K-on / V-on。Q-on 或 K-on 必须分别显示：(a) slot 间 source 权重或 top 源集合出现可测差异，而非只增加随机输出噪声；(b) `h_slots rank99≥4` 且槽间 |cos| 不高于 off；(c) 主行 rank 不降、扰动 ≤off 的 1.5×；(d) 多行 source→slot RSA 或 source-swap 响应有一致改善。只提高 rank、不改变源响应，判为“随机旋转/噪声”，不进入训练。V-on 若仅复现输出几何变化而无源选择改善，不单独开训练臂。
3. **B 梯度/隔离门禁**：主 CE 对 slot encoder 与 receiver 的梯度在至少一个有效目标位上非零且有限；slot 输出对 main/target hidden 的反事实替换严格不变；主行健康满足同一 rank/扰动边界。若首步只有 receiver 或只有主 decoder 有梯度，按 D2 检查零初始化，不得把“参数存在”当成梯度连通。
4. **正式训练前预注册**：A、B 分别只开一个变量，固定 r=8、k=8、γ、seed、100 步、B=1/g=4 与 control；不扫描 r/k/γ/门值。只有只读接口门禁通过才允许远程 100 步。训练验收沿用 C397/C332 的 source-specific 判据：own−donor/own−shuffled、paired retrieval、CE、token PR/能量与主行健康，不能只报 CE 下降或 slot rank。
5. **停止规则**：Q/K 只增加注意力熵/随机差异但没有多行源响应或 RSA 改善 ⇒ 停止该侧；B 无梯度连通、仍让 main 进入 slot 分支，或只降低 CE 而 own−donor 不升 ⇒ 停止 B；两者均过接口门禁但 100 步无 source-specific 收益 ⇒ 不延长、不组合扫参，回到 C332/C337 已指向的优化/任务问题。组合 Q/K/B 只能在各单变量臂分别有正信号后作为新预注册臂。

**Lean 核心（`lean-math/LeanMath/Encoder/SlotKVDecoderPath.lean`）。** K1 `valuePool_linear`、K2 `zeroWeightedDifference_invisible`、K3 `sharedK_scores_equal_zero`/`slotK_changesScore_witness`、K5 `slotQ_changesScore_witness`、D1 `noSlotEdge_loss_constant`/`noSlotEdge_zeroDeriv`、D2 `zeroGate_cutsSlot`/`zeroGate_zeroDeriv`/`unitGate_deriv_witness`/`zeroOutputWeight_zeroInputDeriv`、D3 `decoder_equalMessages_sameOutput`、D4 `ssmHistory_witness`。单文件 `lake env lean` 与全量 `lake build` 均通过，最终 **18766 jobs**。这些定理只覆盖上述有限线性/标量模型；不证明 softmax 训练后分工、真实 autograd 的每个张量梯度、完整 hybrid decoder 的段隔离、秩/检索/语义收益或任何 GPU/小 batch 收敛。

**与现行契约的关系。** 本节全部是 DEV 候选，不改变默认 reader/decoder、损失或 checkpoint 运行路径；`math/current-contract.md` 不加入未启用公式。任何实现必须等 Lean 核心通过后另行进行，并在实际启用时同步现行契约、配置默认值、Architecture 能力状态和 B=1/g=4 保存恢复验证。

### C397c 只读审计（2026-12-15，p0h s400，eval rows 0/1/5/17）

**协议。** 固定 seed=0、r=8、k=8、γ=.1；同一 `slot_q` SHA256 `6ede68e8…99115`，所有变体复用同一图像/文本编码、query/target/mask 与 source。Q/K/V 临时低秩探针只存在于审计脚本，pretrained 参数冻结，不训练、不保存 ckpt、不改生产配置。每行主 reader 输出差异均为 **0**。donor 是下一个 eval 行，仅替换 source；单行/4 行读数不是总体统计。原始结果：`experiments/2026-12-14_c397-reader-extra-slots/raw/c397c_qkv_rows01517.json`、`c397c_b_rows01517.json`、`c397c_q_gamma1_rows01517.json`。

| 指标（4 行均值） | off | Q γ=.1 | K γ=.1 | V γ=.1 |
|---|---:|---:|---:|---:|
| `h_slots rank99` 均值 | 2.75 | 2.75 | 2.75 | 2.75 |
| 达到 rank99≥4 的行数 | 0/4 | 0/4 | 0/4 | 0/4 |
| `h_slot` 两两 \|cos\| | .81732 | .81707 | .81732 | .81698 |
| slot 注意力权重余弦 | .99385 | .99393 | .99346 | .99385 |
| 注意力熵 / log N | .99944 | .99945 | .99940 | .99944 |
| `z_slot_swap_rel` | .085794 | .085798 | .085778 | .086367 |
| `h_main rank99` 均值 | 4.5 | 4.5 | 4.5 | 4.5 |
| 主行 h 相对 baseline 最大差均值 | 1.7662 | 1.7656 | 1.7664 | 1.7636 |

Q/K 没有带来可测的源选择分化，rank/共线度/source-swap 门禁均未过；V 不改变注意力（K 不变），只把 swap 相对响应平均提高约 **.000574**，且 `h_slots rank99` 不变，不构成源选择证据。γ=1 的单独敏感性复核中，Q 的权重余弦降到 .98693、熵 .99886，但 rank99 仍 2.75、swap 仅 .08608，仍未过门禁；这不是 γ 扫描或训练结论。4 行 pooled source→z/h RSA 点估计很高（off .928/.493，仅 6 个距离对），但 without-self top1=0/0、n=4，不能作为实例检索或多样本 RSA 证据。

**B 机械检查。** 临时模块为一层独立 Transformer slot encoder（8 行、MLP ratio=2）+ 主有效行 query→slot cross-attention，γ=.1、非零随机输出权重；梯度在 detached 主 decoder 特征上检查，不反向穿过冻结的 24 层主 decoder。row0 主 CE 对 slot encoder / receiver 的梯度绝对和为 **15.33 / 27.76**，非零元素 **527086 / 264191**，均有限；γ=0 对照二者严格为 **0**。随机替换主 query 的有效行后，slot reader 输出最大差 **0.0**；随机替换 B 的主 hidden 后，独立 slot 编码差也为 **0.0**，支持接口层 target/main-blind。四行 B 后主行 rank99 为 4/4/5/5（不降），主行 h 最大扰动 .0227–.0248；独立 `H_s` rank99=7（其 8 行经独立 block，不再与主 decoder 共用同一映射）。但 B 的 donor−own CE 为 **+6.0e−5 / +4.4e−5 / +2.6e−5 / −1.19e−4**，均值约 **+3.0e−6 nat**，没有稳定正确源选择性；本次未跑完整主 decoder 反向，故不证明生产接线后的全参数梯度或训练稳定性。

**裁决。** Q/K/V 不进入远程 100 步，不扫描 k/γ；这与 K1/K2 的边界一致：仅改输出/V 不恢复汇聚核，而本次 Q/K 低秩随机初始化也没有产生有意义的源分工。B **只通过“可训练连接 + 隔离 + 主行健康”机械门禁**，未通过任何源特异性功能门禁；若继续 B，必须先单独预注册其 100 步假设与停止条件，不能用本审计的非零梯度、rank=7 或 CE 小幅变化宣称有效，也不与 Q/K 组合。

### C397d 断点定位（2026-12-15）：K 不低秩，但分池消息仍共模；B 对答案级输入弱响应

**1. source K/Q 有足够 token 秩，不是 K 投影先塌缩。** p0h rows 0/1/5/17、每 row 256 个有效图像 token：source Z `rank99`≈73–77，`K rank99`≈63–66、`Q rank99`≈64–67；K 两两 |cos|≈.79–.85。故 Q/K 低秩探针的阴性不能归因于“K 矩阵只剩一维”。

**2. 强制互不相交的 source 子集也不能制造不同 slot 消息。** 每个 slot 读取 \(S_i=\{j:j\equiv i\pmod r\}\) 的有效 token（另做按 K 范数排序的同样分片），绕过“QK 学不会分工”这一解释。4 行结果：reader `z_slots rank99` 仍为 7、|cos|≈.532–.534；decoder 后 row0/1 的 `h_slots rank99` 仍为 3/2、|cos|≈.80/.81。进一步逐阶段测量 row0/1/5/17：

| 量 | 4 行范围/均值 |
|---|---|
| 分片 **V 加权和**两两 cos | .99830–.99893 |
| 共享 `out` 后 cos | .99952–.99971 |
| reader 最终 `z_slots` cos（主要来自不同 slot query 残差） | .5318–.5339 |

直接在 **source Z** 上做同样的 8 个分片子集均值，并扩展到 rows 0–15、32–47 共 **32 行**：

- 未去共模的池间 cos 均值 **.99641**（逐行 .99465–.99808）；
- 减去该图全部有效 token 的均值后，池间 cos 均值 **.46872**（.364–.517），32/32 行下降；
- 池间 RMS / token 总 RMS：source Z **.04793/.94985 = 5.05%**，学习 V 后 **.02793/.78687 = 3.55%**；
- source Z、centered pool、V pool 的 `rank99` 均值都约 **6.3/8**。

因此主断点不是 \(W_K\) 或 \(W_V\) 单独把高秩 token 压没，而是**每个大子集的均值都被同一图像共模主导，子集间残差只有约 5% RMS**。这与 §2.2.110 的 full≈mean、D6 的均匀汇聚核以及 C352 的“词级准确率由 bag/mean 项解释”一致。新读数只补充：即使人为强制不同 slot 读取互不相交的子集，均值消息仍近乎相同；增加 slot 数不能凭空创造局部身份。原始：`raw/c397d_oracle_receiver_rows01517.json`、`c397d_stage_localization.json`、`c397d_source_z_vs_v_32rows.json`。

**3. B 有梯度不等于输出会使用内容。** 在两行上比较 B 的 slot 输入：同一随机初始化 receiver 下，换随机 slot 使 CE 变化 +.00202/+.00076 nat，换 8 个 clean-text Z 位置仅 −.00028/+.00052 nat；相对于 γ=0 主 h，主 hidden 确有 .028–.036 max diff，但 CE 响应很小。直接把**完整 clean-text Z 序列**送入现有冻结主 decoder（答案泄漏正控制）则得到 reader→clean CE 差 −.1438/−.1587/+0.0007/−.0640 nat（rows 0/1/5/17），clean 位置打乱相对 clean CE +1.06/.83/.27/.94 nat。后者证明主 decoder/LM head 对整序列答案信息仍有响应，但**不是** 8-slot B 的容量上界，也不是可训练接口；它同时改变所有主行并泄漏答案。原始：`raw/c397d_direct_clean_controls.json`。

**4. 方向裁决。** 不再继续 Q/K/V、oracle 分片或独立 decoder B 的参数/门值扫描；它们没有触及“bag 共模主导 + CE 对换图不敏感”的联合瓶颈。去共模后裸 CE 训练已被 C364b 证明会把源依赖压到近零，不能仅因本次 centered-pool cos 降低就重跑。C400 最新复测也不再支持“主目标必然摧毁实例信息”的强前提：300 步后重拟合 ridge 可恢复，漂移主要是读出帧。故若继续本大方向，应另立**正向实例/稠密监督**假设（如 §2.2.125 的冻结实例码 SNG，或 C350+ 已验证过的稠密教师路线），先做数据/码本 Gate 0 与源必要性预检；不得把 reader 加槽、QK 锐化或去均值包装成新的身份机制。本地当前没有 fit4096 特征/已构建 instance bank，SNG 不能在本轮直接宣布可跑。

---

<a id="sec-2.2.134"></a>
#### 2.2.134 多正例集合 InfoNCE：共模不可降、集合梯度与假负例前提（DEV，Lean M1–M7 已过；C415/C458/C466/C468 后直接 Z/共识/均值 ridge 停止）

> **状态（2026-12-15）：候选机制，完成数学推导、有限代数 Lean 门禁与 C415/C458/C466/C468 只读 G0 审计；未进入 `current-contract.md`、未改任何损失/默认、未训练。** 裁决为**当前 p0h 直接 Z 的多 caption 训练、consensus/reliability 加权与五句均值 ridge 提案否定停止**：C415 已按预注册门给出 `NO_GO_FOR_MULTICAP_TRAINING`，C458 未提供反转证据，C466 表明文本共识只预测普遍相似度，C468 的均值 ridge 增益跨 split 不稳且未过 +.03 门；“现有 PC 把同图其他 caption 当负例”的实现前提也不成立。数学构造保留在 DEV，供未来出现新信息源/新表示时重新审查，不表示已验证有效。详见第 9–12 条与 [C458](../experiments/2026-12-15_c458-multipositive-geometry/README.md)、[C466](../experiments/2026-12-15_c466-caption-consensus-target/README.md)、[C468 报告](../experiments/2026-12-15_c468-multicap-ridge-denoise/README.md)。

**1. 为什么是它，而不是再做一次 caption 均值。**
- C391（普通 caption 均值回归，400 步）：cross MSE −50.6%、cos .37→.70，但 i2t 仍 chance；图像均值行间 std 仅 .251→.239，结论是“不是点塌缩，而是逐行配对方向没学到”。
- C396（固定参考配对均值，§2.2.112 S8，400 步）：paired_ref MSE .1483→.4432，i2t .0104→.0052、t2i .0156→0，P_loss/P_retrieval/G_accuracy 失败。按预注册“停止均值级跨模态路线”。
- §3.18 双 caption good-view **回归**（C234/C252，100 步）：target-only 基本恢复 control，data-only 复现随机 caption 退化；未形成稳定检索收益。
- 现有 `paired_contrastive_loss`（`training/losses.py:2474`）是**单正例**对称 InfoNCE，支持 queue + 历史 detach + 当前块梯度，B=1 可用；多正例只改变标签/分母集合，不需要新编码器或新统计量。**但 C19 已在 100 步上测过该单正例 PC：rank99=49/50，检索仅 1/32、0/32，CE 无稳定间隔，结论为不扫权/温度/扩大 B（§2.2.16 C19）。** 因此 A 臂本身不是“已验证基线”，多正例版本只有在候选集中确实存在同 scene 的其他观测时才有新内容；若 \(|P_i|=1\)，它逐字退化为 C19 的 PC，不应重新跑。

因此本节唯一新增假设是：**把同一 scene 的其他 caption 从“负例”改为“正例/屏蔽项”，并使用集合式排序目标**。它针对的是 MSE 与单正例 CE 的不同失效模式，不是调 λ。

**2. 记号与定义。** 对第 i 个图像锚点，候选集 \(N_i\)（当前窗口 + 可用历史 queue），正例集 \(P_i\subseteq N_i\) 由**同一 scene id** 的全部 caption 组成，\(l_{ik}=\cos(z_i,t_k)/\tau\)。集合式多正例 InfoNCE：
\[
L_i=-\log\frac{\sum_{p\in P_i}e^{l_{ip}}}{\sum_{k\in N_i}e^{l_{ik}}},\qquad L=\frac1{2G}\sum_i(L_i^{i\to t}+L_i^{t\to i}) .
\]
**必须用集合式，不能用“逐正例单正例 CE 的平均”**：后者在 logits 全相等时仍为 \(\log|N|\)，不随 \(|P|\) 下降；集合式在均匀 logits 下为 \(\log(|N|/|P|)\)。

**3. Lean 已证命题（`LeanMath/Encoder/MultiPositiveInfoNCE.lean`，无 `sorry`）。**
- **M1 共模平移不变**（`setCE_shift_invariant`）：\(l_k\leftarrow l_k+c\) 时 \(L\) 不变。与 MSE 不同，沿“整体预测数据集均值/共同余弦抬高”方向不能直接降低该损失。注意：这只排除**加性 logit 共模**，不排除表示空间的各向异性共模通过改变相对相似度来降低损失。
- **M2 常数/均匀解**：`setCE_uniform_zero` 给出全零 logits 下 \(L=\log(|N|/|P|)\)；`setCE_pos_of_negative` 在 \(P\neq N\) 时严格 \(L>0\)；`setCE_eq_zero_of_P_eq_N` 给出 \(P=N\Rightarrow L=0\)。
- **M3 共模梯度系数和为零**（`softmax_mass_sum_one`、`positive_mass_sum_one`、`grad_coeff_sum_zero`）：定义 \(q_k=e^{l_k}/Z_N\)、\(q_k^+=e^{l_k}/Z_P\)（\(k\in P\)，否则 0），梯度系数 \(g_k=q_k-q_k^+\) 满足 \(\sum_{k\in N}g_k=0\)。
- **M4 方向与假负例**（`grad_coeff_uniform_pos/neg`）：均匀 logits 且 \(P\subsetneq N\) 时，正例 \(g_p=1/|N|-1/|P|<0\)（梯度下降抬高其 logit），负例 \(g_j=1/|N|>0\)（压低）。若 \(j\) 与 \(i\) 同 scene 却因 id 缺失/未入 P 而留在 \(N\setminus P\)，它会被当作负例下压——**假负例有明确的代数方向**。

**4. 小 batch 与 queue 的硬边界（决定实现形态）。**
- **B=1 且无 queue、候选只有同图 J 条 caption 时 \(N=P\)**，由 M2 损失恒为 0、梯度恒为 0。故该目标**不能**作为“单图多 caption 内部”的自监督；必须有其他 scene 的候选（跨 microbatch 的累积窗口/queue 或同窗口其他图）。按当前 B=1、g=4，若每个 optimizer 步聚合 4 张图、每图 J=2 条 caption，则图像→文本方向有 \(N=8,|P|=2\)，在步级窗口内非平凡；单个 microbatch 内仍为 \(N=P\)，必须沿用 PC 的窗口/queue 聚合，不能在 microbatch 内单独反传一个“零损失”。文本→图像方向每图只有一个图像行，正例仍是 1 个，本质是单正例；除非同时加入同一图像的多个 crop/视图，否则“对称多正例”只在 i→t 成立，报告与权重不能宣称双向等价。
- 候选数 \(N\) 与正例数 \(|P|\) 必须按 **scene 等价类**统计，不能把“同图 5 条”误算成 5 个独立场景，也不能把其他图的近似 caption 当正例。
- 历史 queue 行必须继续 detach（沿用 PC 的当前块梯度约定），否则会把历史常数误计入当前编码器梯度；DDP 下需先确认候选是否跨 rank gather，未 gather 时各 rank 的负例数不同，\(\log(|N|/|P|)\) 不可直接横向比较。
- 该损失不需要跨样本均值/方差估计，B=1 的可估性没有统计量障碍；但**负例数量本身**就是温度/难度的一部分，改变 queue 长度会改变损失尺度与梯度，不得在实验中途更换。
- 算力：\(G\) 个候选的 Gram 为 \(G^2d\)；若 queue 长度 \(Q\)、当前块 \(g\)，每步约 \(gQd\) 次乘加，与现有 `paired_contrastive_loss` 同阶，GPU 走 matmul + `cross_entropy` 稳定 logsumexp，无逐样本循环。

**5. 与文献构造的比较（门禁第 4 条）。**
- **InfoNCE+Mask / 随机单正例**（MXM-CLR, arXiv:2303.10839）：把同 scene 其他观测从负例中屏蔽，每次随机选一个正例。计算与现有实现最接近，但单正例 CE 在均匀 logits 下仍是 \(\log|N|\)，且每次只用一个正例。
- **集合/多正例对比**（MPC 等）：分母保留全部候选、分子汇总正例质量，即本节主方案；代价是当 \(|P|\) 增大时正例梯度被 \(Z_P\) 归一化，单个 caption 的权重下降。
- **SigLIP 式 pairwise sigmoid**：天然支持多正例且无需 batch 全局 softmax，小 batch 更稳；但它**没有 M1 的平移不变性**，整体抬高所有 logits 可以降低损失，可能重新引入我们想避免的共模捷径。故本轮不作为首选；若集合 InfoNCE 在 B=1 下方差过大，再作为独立机制单独推导，不能直接替换。
- **软目标/动量教师**（ALBEF 式）能缓解语义假负例，但引入 EMA 教师分布与额外超参，且与 C396 的固定参考有类似“教师目标漂移”风险，不纳入第一版。
- 文献中“paragraph/长描述”在长描述检索上比多正例更重要的结果（arXiv:2608.05260）提示：**caption 数量不是唯一杠杆**；本节即使有效，也只覆盖“同 scene 多措辞”，不覆盖描述信息量。

**6. 可证伪的验收设计（若进入实验；本轮不跑）。** 原预注册的 A 臂表述需要修正：**“现有单正例 PC 把同 scene 其他 caption 仍为负”在当前数据流中不成立**。只有显式展开多 caption 后，A/B/C 才共享同一候选库；那时 A 是“每行 caption 只认自己的图像、同 scene 其他 caption 为负”的单正例对照，已不是原 C19 的逐样本 PC。B 为集合 logsumexp，C 为 SupCon 逐正例平均（M7：两者不能混称）。若不展开候选行，\(|P|=1\)，不得重跑 C19。
- **G0 数据前置**：训练流必须能提供 scene id 与同 scene 多 caption；若只有单行 caption、无法聚合，则机制不可执行，停止而不是用图像嵌入近邻伪造正例。还必须先测**候选集重复率**：若按现有流式顺序，一个窗口/queue 内同一 scene 通常只出现一次，则 \(|P_i|=1\)，B 退化为 C19 已失败的单正例 PC，应直接停止，不得以“多正例”名义重跑。要保证 \(|P_i|>1\)，最小实现是**每个选中图像显式编码至少两条 caption（现有 good-view 已提供 A/B）并展开为共享 scene key 的文本行**，而不是指望 queue 跨 epoch 偶遇同图；这会增加文本前向与候选数，必须计入算力与损失尺度。
  **代码级预检（2026-12-15，未接触远程数据）**：`data_prepare/hf_datasets.py` 的 `_select_two_texts`（约 397–423 行）能读到完整 caption 列表，但只返回选中的 `(caption_a, caption_b, distinct)`；`_make_stream` 的 yield（约 480–493 行）与 batch 侧 `last_good_view`（约 308–323 行）只传播图像、文本 ids、good-view/region/source，**没有 scene id 或同 scene 全部 caption 的编码**。`training/losses.py` 的 PC 调用（约 5110–5149 行）与 `_paired_contrast_rows` 也只保存逐样本一行 image/text；good-view 第二 caption 只进入 `good_view_txt` 目标通路，**不进入 PC**。因此当前 PC 不会把未编码的同图其他 caption 当负例；只加 scene mask 而不展开候选行也不会产生多正例。两种最小数据方案是：(i) 为每个样本传播稳定的 scene key 并随 PC queue 保存；(ii) 一次编码同图 J 条 caption 并展开为候选行、共享 scene key。后者增加每步文本前向与显存。
  **远程数据 schema 只读核验（2026-12-15，westb 上对 C404 正在使用的 `/root/autodl-tmp/jepa_c312/flickr30k_train.parquet` 读取 footer 与两列，不占 GPU、未改文件）**：29000 行、1 个 row group；字段为 `image: struct<bytes: binary, path: string>`、`caption: list<string>`、`split: string`。29000 行的 `image.path` 全部非空且**唯一**，示例为 `.../flickr30k/images/<Flickr id>.jpg`；每行 caption 数**恰为 5**，全部非空， caption 元组无重复。故**数据存在性 G0 通过**：可用 `Path(image.path).stem`（Flickr id，不要直接存跨机绝对路径）作为稳定 scene key，不需要近邻伪造正例。**实现 G0 仍未通过**：现有数据流在图像解码/变换后丢弃该 path，也没有把同图 ≥2 条 caption 展开成候选行；且 29000 行中每图只出现一次，普通顺序窗口/短 queue 不会自然产生同 scene 重复，必须显式编码多 caption。
- **G1 优化**：训练损失有限且下降，正例/非正例 cos 分离；不得只看总损失（M1 已排除加性共模，但仍需监控各向异性）。
- **G2 检索（主判据）**：在**唯一实例**口径与**多正例等价类**口径同时报告 i2t/t2i top1/MRR；若只在多正例口径改善而唯一实例不变，只能说明“学会同 scene 措辞等价”，不能宣称实例配对增强。
- **G3 健康**：prehead/token PR、行间 std、grad 范数不显著恶化；不得靠秩崩塌换检索。
- **停止规则**：若 G0 不满足则不实现；若 B 相对 A 在唯一实例 top1 上无改善且 G2 多正例口径仅按 \(|P|\) 机械上升（例如 gallery 变大），停止该方向，不扫温度/λ/queue。

**7. 明确不证。** 不证编码器/Jacobian 可达、SGD 收敛、队列无偏、温度最优、语义假负例可识别、跨 scene 近邻不是负例、DDP 等价、GPU 实测收益，也不证它能把实例身份写入 content Z。M1–M7 只是有限 logits 代数；`gradCoeff`/`supGradCoeff` 是 softmax 反向系数的定义，**未用 `HasDerivAt` 形式化求导过程**。

**8. Lean 证据。** `lean-math/LeanMath/Encoder/MultiPositiveInfoNCE.lean`：`setCE_shift_invariant`、`setCE_uniform_zero`、`setCE_pos_of_negative`、`setCE_eq_zero_of_P_eq_N`、`softmax_mass_sum_one`、`positive_mass_sum_one`、`grad_coeff_sum_zero`、`grad_coeff_uniform_pos`、`grad_coeff_uniform_neg`、`expSum_mono`、`grad_coeff_pos_nonpos`、`grad_coeff_neg_pos`、`qNeg_sum_over_P`、`grad_coeff_positive_sum`、`grad_coeff_negative_sum`、`supGradCoeff`、`grad_coeff_eq_sup_uniform`、`sup_grad_coeff_sum_zero`。单文件 `lake env lean` 通过；M1–M5 后全量 `lake build` 为 **18768 jobs**，M6/M7 后全量 `lake build` 为 **18770 jobs**（成功），无新增 `sorry`。

**9. M6/M7 对机制解释的收紧（2026-12-15）。** 令 \(Z_P=\sum_{p\in P}e^{l_p}\)、\(Z_N=\sum_{k\in N}e^{l_k}\)。M6 给出正例系数总和 \(Z_P/Z_N-1\)，负例总和 \(1-Z_P/Z_N\)。故当正例总质量很小时，图像锚点受到的正例方向是 \(\sum_p q_p^+z_p\)（\(q_p^+=e^{l_p}/Z_P\)），总系数约为 1，而不是每条 caption 各 1。均匀 logits 时就是算术均值。于是“集合多正例”与 C391/C396 的均值目标共享一个关键可达性问题：**把图像拉向同 scene 文本质心，是否足以建立可迁移的实例方向**。集合版额外有分母与平移不变性，不能把它等同于 MSE，但也不能仅凭“不是均值回归”宣称机制全新。M7 进一步区分集合 logsumexp 与 SupCon 平均：前者训练后按 \(q_p^+\) 集中于容易正例，后者给每个 p 相同正项权重；只有均匀 logits 下二者系数相同。

**10. C458 只读实测与裁决（p0h_s400，w1=512/w2=501 scene×5 caption）。** 完整表、CI、输入 SHA 与复现命令见 [C458 报告](../experiments/2026-12-15_c458-multipositive-geometry/README.md)。核心事实：
- **现有 PC 无假负例前提**：未编码的同 scene 其他 caption 不在 \(N\) 中；good-view B 不进入 PC。故“只屏蔽假负例”在当前实现中没有作用对象，多正例必须先展开候选行。
- **图像→集合信号弱**：w1/w2 final raw 的 cos margin 为 .000332/.000234，scene bootstrap CI 均跨 0；i2t scene top1 .00391/.00200，均未超过各自配对 null p95 .00586/.00399；pc8 为 .00586/.00599，也只等于或低于 null p95。t2i 同样弱。长度分层 null 不改变结论。w1 final raw 单正例/集合 CE=7.898/6.250（均匀 7.848/6.238），pc8=8.601/6.546，未见正确配对优势。
- **文本集合自身相干**：排除自身后的同 scene 最近邻 top1 在 w1/w2 raw 为 .0969/.0719、pc8 为 .1238/.1006，完全置换 null p95≈.0032，长度分层 null p95≤.0048；text–text margin CI 均 >0。故不能说“五条 caption 在学生 Z 里完全不是集合”；缺口在图像锚点到集合的对应。
- **教师正对照可检出**：w1 teacher raw/pc8 的 i2t scene top1=.0488/.1113、t2i=.0207/.0504，均显著高于 null；说明协议不是完全无信息。教师是不同表示，不能据此推断学生训练可达。
- **C104/C105 更早已经覆盖“评价假负例”和“随机选句训练”**：C104 在 C66-LIF/GELU 上将同图 5 句全部作为正例，i2t any-caption top1 仍均为 **1/32**，明确否定“多正例假负例是学生随机检索的主要解释”；C105 随机选句训练无跨窗口收益，并停止扫 caption 数/温度/课程/权重。它们与“训练 PC 是否把未编码 caption 放入分母”是两个不同问题：评价库可以包含全部 5 句，而训练 PC 当前每样本只编码一句。
- **C415 的预注册 G0 也已失败**：student image→scene-mean MRR=.0380–.0604、top1=0–1.94%，未达到“至少两个 split MRR≥.10 且相对单 caption +.03”的门，结论 `NO_GO_FOR_MULTICAP_TRAINING`；教师 MRR=.4659–.4810。因此本节的集合损失不是等待实现的优先实验；只有出现与既有失败不同的新表示或新机制证据才重开。
- **最终裁决**：**当前直接 Z 的多 caption 训练提案否定停止**，不实现生产展开、不训练、不扫 τ/λ/queue。C458 是去重后的补充审计，不是首次发现，也不构成独立反证次数。停止范围不包括所有 checkpoint、所有读出空间或软目标变体；但“新 ckpt 可能更好”不是重跑同一 G0 的充分增量。只有预先指定的不同表示/目标先达到 C415 的门并排除长度/模板混杂，或发现确有未编码同 scene 行进入训练 PC，才可重开；仅有总体 ridge 改善不算。

**11. C466：文本共识中心性预测共模相似度，不预测实例特异性（2026-12-15，预注册只读；停止 reliability-weighted 训练）。** 新问题不是“五条均值是否可用”，而是“能否只用文本挑出更可靠的图像目标”。定义 \(c_{sj}=\frac1{R-1}\sum_{k\ne j}\cos(t_{sj},t_{sk})\)，在 scene fixed-effect 回归 \(y_{sj}=\alpha_s+\beta c_{sj}+\gamma\ell_{sj}\) 中，\(y=\cos(i_s,t_{sj})\)、\(\ell\) 为词数。w1/w2 学生 final 的长度调整后 β（每 scene 内 1-SD 中心性）为 **.00590 [.00439,.00740] / .00758 [.00603,.00917]**，最高−最低中心性 own-cos 为 +.01107/+ .01516（scene CI 不含 0，置换 p=.0005）。**但检索门失败**：medoid 与 τ=.02/.05/.10 加权均值相对 uniform scene mean 的 i2t MRR Δ，w1 为 −.002731/+ .000158/+ .001194/+ .001188，w2 为 +.000629/+ .000261/−.000145/−.000155，**全部 |Δ|<.01 且配对 scene-bootstrap CI 跨 0**。机制分解：w1 other-image mean 的 β=+.00607，而 own−other mean β=−.00018（CI 跨 0）；w2 other=+.00722、own−other=+.00035（CI 跨 0）、own−hardest-other=−.00236（CI 为负）。故高共识 caption 主要是**对所有图像都更近的共模句**，不是更适合本 scene 的实例目标。教师 w1 的 β 反而为 −.00379，medoid ΔMRR=−.1086，说明同模态 consensus 不能当跨模态可靠性。完整预注册、精确 MRR/CI 与边界见 [C466 报告](../experiments/2026-12-15_c466-caption-consensus-target/README.md)。**裁决**：不实现 centrality/reliability 加权损失、不训练、不扫 τ/中心性/层；不排除 token 级、非线性或教师可靠性估计，但必须先提供不同于本口径的实例特异证据。

**12. C468：五句均值的 closed-form ridge 也未稳定过 门；all-rows 等价于 λ/R（2026-12-15，预注册只读）。** C415 的零拟合 cosine 与 C436 的单 caption ridge 都未回答“均值目标能否降低回归噪声”。C468 在相同 image final Z、teacher text Y、λ=10、scene 60/20/20（seed 123/456/789）上比较随机单句与五句均值，测试 gallery 始终为同一五句均值。image→scene-mean ΔMRR：w1 **+.02754/+.00484/+.03622**，w2 **+.01952/+.03609/−.00834**；每窗口只有 1/3 split 的点估计达到预注册 +.03，且只有 w2/456 的配对 scene CI 不含 0，故两窗口均失败，不进入在线均值目标或 encoder 训练。**代数控制**：重复 X 的未加权 all-rows 把数据项放大 R 倍，精确等价于 mean 目标使用 λ/R；代码实测系数差 2.8–4.4×10⁻¹⁵。其较大的 Δ（w1 +.0349～+.0419，w2 +.0211～+.0402）只能作为正则化剂量证据，不能记成“更多 caption 行”的独立收益，也不能用于挽救 mean。完整表见 [C468 报告](../experiments/2026-12-15_c468-multicap-ridge-denoise/README.md)。此结果不排除 token/非线性/新信息源；但不得在同特征上扫 λ、层、PCA、加权或新 ckpt 来事后救门。

---

<a id="sec-2.2.178"></a>
#### 2.2.178 池化全宽 skip：把"前端已有的对齐"结构上保住（DEV，Lean `PooledSkipNoLoss` 已过；**已实现并实测否决，代码已撤回**）

**动机（C565 实测，锚定仪器）。** 同一 init（`p0h_s400`）、同一协议、各自 fit4096 自标：

| 步数 | Z(256) i→T | frontend(1024) i→T |
|---|---|---|
| 0 | .4463 | .5996 |
| 100（C560 `T_xa`） | **.4443** | .5996 |

⇒ **100 步训练对 Z 的跨模态读数没有影响**，而冻结前端恒为 .5996；`Z` 又与"前端随机
256 维投影"同值（.502）⇒ 缺口是 `1024→256` 压缩，不是训练不足。池化级跨模态蒸馏
（CPD，§2.2.119.3）已被证否，不重复。

**构造。** 池化码改为拼接 \(c=[z;f]\)，\(f\) 是冻结前端的 masked-mean 池化（图像/文本各一条），
**零参数**；池化侧损失与部署读出都作用在 \(c\) 上（token 级 Z 不变）。

**命题（Lean `PooledSkipNoLoss`）。**
- **P1（no-loss）**：对任意前端线性读出 \(g\)，存在 \(c\) 的线性读出 \(r\) 使 \(r(z,f)=g(f)\)；
- **P2（不丢方向）**：\(f\mapsto(0,f)\) 单射；
- **P3（无新信息）**：任意 \(r\) 限制到 \(z=0\) 就是某个前端读出。

**实测（`S1_skip` 100 步、B=1/g=4、同 init；对照 `S0`=C560 `T_xa`）。**

| 指标 | S0（c=z） | S1（c=[z;f]） |
|---|---|---|
| `[z;f]` 锚定 i→T | .6064 | **.6055** |
| `[0;f]`（只前端） | .5996 | .5996 |
| `z` 单独 | .4443 | .4443 |
| 教师无关共享帧（3 tap / skip 码） | .4229/.4287；.4248/.4102 | .4180/.4131；.4238/.4170 |

⇒ **主判据与退化检查都不过**：`[z;f]−[0;f]` 在 S1 是 **+.006**、S0 是 **+.007**
——训练没有让 z 多携带任何前端之外的信息；训练期 `native_pool` 掉到 .165，
说明适配器只读 \(f\)、把 z 块压小。**按预注册否决**，`--pooled-frontend-skip` 与
`return_frontend_pool` 的全部代码已撤回（`encoder.py` 回到 HEAD）。

**教训（写给后续机制）。**
1. Z 宽度（256）不变时，任何"让它更容易读"的接线都只能回到前端水平（.60）；
2. 要超过 .60 必须让 z 携带图像关于文本的**新**信息，信息上界是教师 image pool
   在同估计器下的 .665，这需要**新的训练信号**，不是接线；
3. Lean 三条都是同义反复级事实，只排除"换成拼接会损失前端读数"这一种风险；
4. 本机制不解决 token 级 Z 的跨模态对齐；未改默认、未留开关。

---

<a id="sec-2.2.215"></a>
#### 2.2.215 实例内容对照绑定（ICB）：无坐标帧的实例级 token 内容监督（DEV；Lean `InstanceContentBinding` 已通过；C656 Gate 0 v2 PASS；C657 100 步 v3 `semantic_fail`；C659 恢复 p0h LowRankJLHead 文本头后 G3 几何 PASS 但 G0/G1/G2/G4 FAIL `negative_or_mechanical_fail`；C660 诊断：detached stale bank 漂移捷径，fresh donor margin≈0；C661 协议修复：donor 改为当前参数当代重编码 + Lean stale-donor 反例；**C662 诊断：global-mean 主导（98–99% 能量）+ CE 塌缩捷径，中心化后 eval512 margin +.20；C663 因果 running-mean 中心化 100 步 `negative_or_mechanical_fail`：残差 margin 增强（+.27/+.26）但 raw global-mean 能量升至 .9967/.9892、G1/G2/G3b/G4 FAIL；下一步需结构性去共模**）

**状态（2026-12-18）。** 候选理论的有限代数推导 + Lean 已通过（单文件
`lake env lean LeanMath/Encoder/InstanceContentBinding.lean` 与
`lake build LeanMath` 18968 jobs 全部通过，无 `sorry`）；已实现 `model/optin/icb.py`
与配置/训练接入（`icb_weight` 默认 0，checkpoint 不含 bank）并完成 C657 100 步
预注册臂。C657 v3（protection-off + 固定 tau=.07/w=1.0/bank=64/seed=123）G0 PASS
但 G1–G4 全 FAIL，判 `semantic_fail`；详见 §2.2.215 末段与实验报告。ICB 仍为 DEV，
不是生产默认，未证明可替代 `W_raw`/保护 head。

**动机与替代对象。** 当前 `0.3b_real` 及 C620/C623/C653 等行为最强臂依赖
`head_frame_init=W_raw`、`pooled_protect_rank=96`（mode=head）与
`freeze_protected_head`：它们把 teacher/ridge 帧的前 96 维线性坐标钉在 Z 中并
冻结对应 head 行（§2.2.199、§2.2.200），但只提供读出结构保护，不教 encoder
学会对齐，也不保证 decoder 消费源内容（C652/C653：G7/message 仍失败；E3
冻结消费者仍失败）。已有的 `sample_contrast`（§2.2.27）与 ITM 是 pooled/头
空间判别，MLP 头会吸收增益、Z 探针不变；SNC（§2.2.172）在计数任务上机制
有效但 token PR/rank99 失败（C573 `IDENTITY_SHORTCUT`）；source margin /
token 源 CE 已关闭。ICB 的设计目标是：**无读出头、直接作用在原生 Z token
上的实例内容对照监督**，用候选对照消除共模/答案先验/源存在性，用正交规范
不变性免掉固定 `W_raw` 帧，并用几何守卫防止 C573 式退化。

**1. 定义。** 对实例 \(i\)（一个 image–caption 对；同图多条 caption 视为同
实例正视图）：

- 取 query 侧有效 token 集合 \(Q_i=(q_1,\dots,q_m)\) 与源候选 \(S=(s_1,\dots,s_n)\)；
  \(m,n>0\) 为有效 token 数；实现先对 token 做
  \(\hat z=z/(\sqrt{\langle z,z\rangle}+\varepsilon)\) 归一化，空集合/零范数
  标 INVALID 或精确零旁路（不在 Lean 定理内）。
- 固定温度 \(\tau>0\)（不可学习，不作为扫描参数），单 query token 对源集合
  的 log-sum-exp 软匹配：
  \[
  A_\tau(q,S)=\log\sum_{b=1}^{n}\exp\!\left(\tau^{-1}\langle q,s_b\rangle\right).
  \]
- token 集合级内容分数：
  \[
  F_\tau(Q,S)=\frac{1}{m}\sum_{a=1}^{m}A_\tau(q_a,S)-\log n .
  \]
- 对实例 \(i\) 构造候选集
  \(C_i=\{\text{own}=i,\ \text{matched donor}=d(i),\ \text{random donor}=r(i)\}\)
  （K=3；donor 来自不同 image_id 且排除同图 caption 与重复行）。matched donor
  在 caption BOW/长度/模板上与 own 接近，用于消去词面/答案先验捷径；random
  donor 用于区分粗粒度内容。候选 logits \(u_c=F_\tau(Q_i,S_c)\)，own 为正例：
  \[
  L_i=-\log\frac{e^{u_{\text{own}}}}{\sum_{c\in C_i}e^{u_c}}
      =\log\sum_{c\in C_i}e^{u_c-u_{\text{own}}} .
  \]
- 对称方向：文本 query→图像源、图像 query→文本源各算一项（两模态都收到
  非零梯度）；own 侧与 query 侧反传，donor/历史队列侧 detach；多 caption
  正视图可对 own 正例取平均 CE（本节 Lean 只证单正例，未证多正例扩展）。
- 没有任何可学习投影/MLP/量化瓶颈；分数是固定 cosine + logsumexp + 候选
  softmax；实现需用 fp32 计算 logsumexp，bf16 仅在模型算子。

**2. 命题与推导。**

**(2.1) 共享正交规范不变性（`setScore_orthogonal` / `matchRow_orthogonal`）。**
设 \(R:\mathbb R^d\to\mathbb R^d\) 为保持内积的线性变换
（\(\langle Rx,Ry\rangle=\langle x,y\rangle\)）。逐项有
\(\langle Rq_a,Rs_b\rangle=\langle q_a,s_b\rangle\)，故
\[
F_\tau(RQ,RS)=F_\tau(Q,S),\quad L_i(RQ_c,RS_c)=L_i(Q_c,S_c).
\]
因此目标不依赖任何固定外部坐标帧：同时把两模态旋转到任意正交规范，损失
不变；它不要求匹配 teacher 的 \(W_{\text{raw}}\) 轴，也不能区分不同共享
正交帧。这是“无坐标保护”的数学依据：目标只约束两模态之间的相对几何；
raw i2t/t2i 仍有意义，因为两模态共享同一规范（同一套 Z 坐标）。边界：不
证明训练后坐标不漂移、不证明模态各自旋转变换下的不变性（那是“相对帧”被
破坏，loss 会变），也不证明 decoder 会使用该帧。

**(2.2) 候选无关加性项精确相消（`rowLoss_shift` / `candidateLoss_prior_cancel` /
`candidateLoss_decompose_common`）。** 对任意 \(b\in\mathbb R\)：
\[
L_i(u+b\mathbf 1)
=\log\sum_c e^{(u_c+b)-(u_{\text{own}}+b)}
=\log\sum_c e^{u_c-u_{\text{own}}}
=L_i(u).
\]
即若候选分数分解为 \(u_c=b(Q_i)+t_c\)，则 query-only 先验、答案先验偏置、
模板偏置、源存在性公共项都只改变 \(b\)，交叉熵不变。推导中提取
\(\sum_c e^{u_c}=e^b\sum_c e^{t_c}\) 与 \(\log(e^b)=b\) 即得；Lean 的
`rowLoss_shift` 用 `Real.log_mul`/`Real.log_exp` 证明，`candidateLoss_prior_cancel`
与 `candidateLoss_decompose_common` 是加性重排推论。

**(2.3) 均匀/塌缩下界与长度归一化（`uniform_candidate_loss` /
`collapsed_candidate_floor` / `candidateLoss_two_equal` / `matchRow_const_sim` /
`setScore_const_sim`）。** 若所有候选 logit 相等（任意常数 \(c\)），每个候选
概率 \(1/K\)，故
\[
L_i=\log K\quad(K=3\Rightarrow\log3;\ K=2\Rightarrow\log2).
\]
K=2 时退化为既有 `PairedContrastive.pairLoss`：
\(L=\log(1+e^{u_{\text{donor}}-u_{\text{own}}})=\mathrm{softplus}(u_{\text{donor}}-u_{\text{own}})\)
（复用 `pairLoss_eq_rowLoss`）；own/donor 间隔为 0 时损失 \(\log2\)。
若所有 query×source token 对余弦都等于 \(c\)，则
\(A_\tau(q,S)=\log n+c/\tau\)，从而
\[
F_\tau(Q,S)=\frac1m\sum_{a=1}^m\left(\log n+\frac c\tau\right)-\log n
=\frac c\tau ,
\]
与 \(m,n\) 无关：减去 \(\log n\) 在常数相似度情形精确抵消源 token 数 n 的
长度偏差。特别地，所有 token 都塌缩成同一单位向量 \(u\)（或任意实例内
共享方向）且 \(\langle u,u\rangle=1\) 时，所有候选得分同为 \(1/\tau\)，候选
损失固定为 \(\log K\)；常数/全局塌缩解不能通过降低损失获利（Lean
`collapsed_candidate_floor` 与 `setScore_const_sim` 组合）。边界：长度
归一化只在常数相似度时精确；相似度不均匀时 log-sum-exp 仍非线性依赖候选
token 数，需优先长度匹配的 donor 或控制变量，不能宣称完全无偏。

**(2.4) token 置换不变性（`matchRow_perm` / `setScore_perm_source` /
`setScore_perm_query`）。** 对源 token 置换 \(\sigma\in S_n\)，
\(A_\tau(q,S\circ\sigma)=\sum_b e^{\langle q,s_{\sigma(b)}\rangle/\tau}\)
经 `Equiv.sum_comp` 与 \(\sum_b e^{\langle q,s_b\rangle/\tau}\) 相等；query 侧
平均同理。因此分数不奖励 token 序号/排列本身，只能通过内容对应降低损失；
位置信息若需要保留，必须写入 token 内容本身（与架构“位置可解码≠被使用”
的警示一致）。

**3. 最优性与主要边界的诚实说明。**

- **只证有限代数，不证学习**：不证数据含有可辨识实例内容、encoder 优化
  能找到它、跨 seed/长期不退化、decoder 消费或生成收益；这些由 Gate 0 与
  预注册短训/第二 seed 裁决。Lean 定理也不蕴含任何收敛率或泛化界。
- **实例内 token 塌缩未被本节排除**：Loss 只要求 own 与 donor 的集合分数
  有差；若每个实例的 query/source token 全部塌缩为同一实例向量 \(u_i\)
  （跨模态共享），own 分数高、donor 低、损失可下降，但 token 有效维数/秩会
  塌（C573 的 `IDENTITY_SHORTCUT`）。因此必须叠加 C609 风格 between-mean
  FIFO 守卫、token PR/d 与 `dead` 下限，并检查梯度预算；不能把“损失下降”
  当作几何健康。
- **matched donor 构造是前提不是定理**：候选同时存在只消掉源存在性/答案
  先验；若 donor 未在 BOW/长度/模板上匹配，own 与 donor 的差异可来自
  表层统计而非实例内容；若 matched donor 的难度≈random donor，说明控制失效
  或数据中缺少实例内容，应先做数据 Gate 0。同图多 caption 必须作为正例且
  不进负例；重复行/损坏行按既有身份契约排除（参考 §2.2.125 SNG 的
  image_path 身份与去重，但 ICB 不使用冻结码本作为目标/头）。
- **候选设置的边界**：\(b(Q)\) 相消要求所有候选同时存在且分数可比；若
  donor 来自 FIFO 历史/跨 step 缓存，陈旧分布、候选缺失、温度 τ 与长度
  差异会破坏精确相消（Lean 未建模队列）；B=1/g=4 下需要数据流预配对或
  detached FIFO，不能用 batch 内负例假设。
- **无头吸收 ≠ 一定有梯度到该到的位置**：没有可学习投影头意味着损失
  只能通过改 Z token 下降，但 encoder 可以把实例信息塞进极少数 token 或
  少数通道；仍须审计 Z 梯度、token 有效秩与 decoder message 源敏感。
- **正/负视图与多正例**：本节只证单 own 候选；多 caption 正例平均、图像
  增强视图、双方向对称 CE 的组合尚未 Lean 化，先单变量实现/验证。
- **空集/零范数/数值**：Lean 定理要求 \(0<m,0<n\) 且 token 已单位化；空
  valid、全零 token、\(\varepsilon\) 归一化与 bf16 logsumexp 的精确实现
  必须显式定义 INVALID/零旁路与 fp32 计算（与现有契约一致），不包含在定理中。

**4. 与替代坐标保护的衔接（尚未执行）。** 实现臂必须显式关闭
`head_frame_init`/`pooled_protect_rank`/`freeze_protected_head` 及
`require_head_frame_init` fail-closed 约束（否则旧保护偷偷生效）；对照是
**同一配方 protection off** 的 baseline，而不是 C623/C653 的受保护读数；
G4/G6 需改为原生 content Z 的 raw/centered i2t/t2i（不做 post-hoc ridge/
Procrustes/CCA 帧拟合），并同时报 null/同模态天花板；G1/G2/G3/G5/G7 门与
梯度预算沿用当前预注册纪律，双 seed/第二窗口，不扫 τ/donor/权重。正式
实现前先 Gate 0：受控 synthetic（count/opposite region 等）与真实数据上
验证 matched donor 难度、oracle/teacher margin>0、BOW/长度控制和无重复/
假负例；任一控制失败不得进入 0.3B 扫描。

**5. Lean 验证（2026-12-17）。** 文件
`lean-math/LeanMath/Encoder/InstanceContentBinding.lean`，根模块
`LeanMath.lean` 已 import。定义 `dot`、`cosUnit`、`matchRow`、`setScore`、
`InnerProductPreserving`、`candidateLoss`；导入并复用
`PairedContrastive.rowLoss`/`rowLoss_constant`/`pairLoss_eq_rowLoss`。
已证定理：

| 定理 | 含义 |
|---|---|
| `dot_self_preserved` | 保内积变换保持 token 范数 |
| `matchRow_orthogonal` / `setScore_orthogonal` | 共享正交规范不变，无固定坐标帧依赖 |
| `rowLoss_shift` | 候选加同一常数，softmax CE 不变 |
| `candidateLoss_prior_cancel` / `candidateLoss_decompose_common` | query 先验/源存在性等候选无关项精确相消 |
| `uniform_candidate_loss` / `collapsed_candidate_floor` | 候选 logit 全相等时 CE=log K；常数/全局塌缩无免费下降 |
| `matchRow_const_sim` / `setScore_const_sim` | 常数相似度下 `−log n` 抵消长度，集合分数=c/τ |
| `matchRow_perm` / `setScore_perm_source` / `setScore_perm_query` | 源/query token 置换不变 |
| `candidateLoss_two_eq_softplus` / `candidateLoss_two_equal` | K=2 退化为既有 pairLoss；相等时 log2 |
| `setScore_single` | m=n=1 时集合分数 = dot/τ |
| `stale_donor_margin_counterexample` | 存在配置：当代 donor 间隔=0 而陈旧 donor 间隔>0（stale 假信号） |
| `stale_donor_false_ce_decrease` | 当代分数全相等 CE=log3，陈旧 donor 分数 CE<log3 |
| `dot_center_expand` / `dot_center_translation` | 中心化内积展开；中心化对共同平移严格不变 |
| `mean_dominance_suppresses_cosine` | 共享均值 M≥2 把 raw unit cosine 对比压到 ≤2/5，中心化恢复 ±1 |
| `collapse_lowers_loss_without_positive_margin` | own=0/donor=1,1 的 CE>log3，拉平候选分数即可降到 log3（无正 margin） |

构建：`cd lean-math && lake env lean LeanMath/Encoder/InstanceContentBinding.lean`
通过；`lake build LeanMath` 18968 jobs 全部成功（新文件 9.7s，仅既有
`Mathlib` 模块系统 import 警告）；文件无 `sorry`/`admit`。本节只覆盖代数
命题，不包含状态机/内核/前向实现，不回写 `math/current-contract.md`
（DEV 候选、未生效）。

**C656 Gate 0 实测（2026-12-17，本地 CPU 数据门；`experiments/2026-12-17_c656-icb-gate0/`）。**
固定 `tau=.07`、seed123、bootstrap4000、dhash 阈值 12；v2 预注册六项检查全
PASS：输入哈希一致；真实 eval512 无重复/近重复/同行 donor（unique 512/512、
near-dup 0）；matched donor 表面控制（BOW cos .524 vs .293 Δ+.232 CI
[+.220,+.243]、content-BOW Jaccard .128 vs .023、bigram .0665 vs .0111、
first-token match .617 vs .424、length diff .502 vs 5.871）；teacher pooled
双向 own−matched **+2.0005/+2.0523** CI 下界>1.92、own−random +2.5839/+2.5665；
synthetic count oracle 双向 own−matched +1.7272/+3.0651 CI 正；synthetic
opposite-attribute（C192 train120 240 directed phrases，模板包装且排除同图
group）双向 own−matched +1.3819/+2.9370 CI 正、surface 控制全过。v1 曾因合成
短语长度近似常数且允许同图另一 phrase 当 donor 而仅 length 控制失败，原始结果
保留于 `raw/gate0_results_v1.json`，v2 修订预注册后重跑（阈值/真实数据/门不变）。
诊断（非门）：p0h pooled/token 的 ICB own−matched margin CI 跨 0（token
own−matched +.0390/+.0101 CI [−.0219,+.1027]/[−.0232,+.0451]，win≈.51，
loss3 1.1748/1.1184 接近 log3 1.0986）⇒ 数据/oracle 有强信号，但当前 p0h
原生 Z 几乎无免费实例对照信号，ICB 训练需同时过优化可达与几何守卫。边界：
仅数据门，不证明训练收敛、几何/decoder 源消费；下一步实现 ICB loss 并预注册
protection-off 100 步单变量臂。

**C657 100 步 protection-off 结果（2026-12-18，v3；v1 中止、v2 守卫混淆均保留）。**
B=1/g=4、seed42、p0h_s400、关闭全部坐标保护；单变量 ctrl（icb_weight=0）vs
icb（icb_weight=1.0, tau=.07, bank64, seed123）。v1 因 pooled_mean_pr text 守卫
（w=100,r=8）在自然轨迹外主导（step25 loss 41）中止；v2 校准后 icb 臂仍被
co_train_mean 守卫（w=100,r=8）step100 尖峰主导（late loss 13.16>11）判机械失败；
v3 将两处 FIFO 均值守卫均校准为 w=20、r=2 灾变底线后 **G0 PASS**（ctrl late 7.33 /
final 6.82；icb late 9.24 / final 8.59；ICB active：bank64、valid1、train
own−matched margin t2i/i2t +.523/+.336），但科学门全 FAIL：G1 原生语义 content
raw .0078/.0039、centered .0234/.0117（阈值 .20/.35）；G2 eval512 token 绑定
own−matched t2i +.00102 CI 跨 0、i2t +.00067 CI 跨 0，臂−对照配对 CI 均跨 0；
G3 text pooled content PR/d .00948（init .0842、阈值 .0421）、token global
text .00860（init .0487、阈值 .0244），image token global .1071（ctrl .1669）、
min_dim_std .0571（ctrl .3062）⇒ 文本几何塌缩未恢复且 ICB 伴随尾部维度收缩代价；
G4 source512 ΔCE +.000268 CI 跨 0（阈值 ≥.01），natural96 健康 PASS（CE 5.7101 /
top1 .1682）但 hidden 源差仅 .00253。边界：单 seed/100 步/B=1 单 A800，固定
eval512 donor 协议，不证优化可达、长训、跨 seed 或 decoder 源消费；按预注册停在
100 步，不扫 tau/weight/donor/seed，不延长 200/300；下一步先解决 protection-off
文本几何塌缩机制。实验报告：`experiments/2026-12-17_c657-icb-protection-off/`。

**C658/C659 复验（2026-12-18：恢复 p0h 兼容 LowRankJLHead 文本头）。**
C658 分层诊断发现 C657 的 protection-off 配方用了 `--text-head-lowrank-rank 0`，
使 p0h 的 `LowRankJLHead` 文本头（`u/v`，rank16）因类型不兼容被丢弃，文本头
变成随机 `nn.Linear(1024→256)`（image head 则加载 p0h 权重），叠加
`native_text_no_mask=1` 使冻结文本前端 token PR/d 降到 .0135（p0h masked .0461）；
100 步塌缩集中在文本 head 权重谱（stable_rank 114.95→ctrl 23.39/icb 13.38，top1
能量 .0087→.0427/.0747）与共享 core（head_out token PR/d .0511→.0131/.0097、
core_out .0487→.0097/.0086、token_mean_ratio .811→.971/.987）。用 rank16 初始化
（`c658_init_rank16_nm1.pt`，text head 矩阵与 p0h 逐位差 0）跑 25 步 ctrl 诊断：
head stable_rank 152.74、top1 .0065、head_out PR/d .0462、core_out .0490（均
不再塌缩；25 步语义仍近随机）。C659 预注册 100 步双臂（同 C657 v3 配方仅
rank16 恢复；G3 阈值改用 rank16 init 基线 0.5×）：**G3 几何 PASS**（ICB 臂
text pooled content PR/d .10395 vs init .07666/阈值 .03833、token global .04576 vs
init .02786/阈值 .01393、within .00991 vs 阈值 .00382、dead 0；ctrl text global
.04660；ICB 臂 image token global .09828 vs ctrl .17399、min_dim_std .0535 vs
ctrl .3186），证明恢复 p0h 文本头可阻止文本 rank/PR 塌缩；但 **G0 机械门 FAIL**
（ICB 臂末步 loss 13.2508 > 12.0 上限，虽然 late mean 10.42≤11 且 ICB active：
bank64、valid1、train own−matched 均值 +.834/+1.031，训练 margin 在第 50 步
达 +2.24/+2.63 后在末步回落到 +.168/+.383，存在明显振荡），且 **G1/G2/G4 均
FAIL**：G1 语义 content raw .0078/.0117、centered .0117/.0156（阈值 .20/.35，
centered own−other .0606>0 但 top1 极低）；G2 eval512 own−matched t2i +.00047
CI 跨 0、i2t +.00515 CI 正但不足 .05 门、臂−对照配对 CI 跨 0；G4 source512 ΔCE
−.00111 CI 跨 0、natural96 CE 5.967 但 top1 .1268<.15（init .1612）。按预注册
判 `negative_or_mechanical_fail`（即使忽略 G0 亦不满足 G1/G2/G4）。边界：单
seed42/100 步/单 A800；rank16 的满空间 rank≥240 只保 head 秩，不保证 no-mask
14 维文本输入子空间、post-core PR、语义或 decoder 源消费（与 §2.2.14.31 边界
一致）；C659 仅证明“文本几何塌缩可归因于丢弃兼容文本头+随机 dense head”，不
证明 ICB/原生自训练对齐成功，不转默认、不扫参，停在 100 步。报告：
`experiments/2026-12-18_c658-collapse-decomposition/`、
`experiments/2026-12-18_c659-head-restored-icb/`。

**C660 诊断（2026-12-18）：detached FIFO bank 的 stale-donor 漂移捷径。**
对 C659 ICB ckpt 只读前向 3 个 512 样本集（固定 eval512、当前 manifest eval
前 512、训练同 seed42/shuffle_buffer10000/augment=True 流前 512 seen 分布
代理），用当前权重重新生成 donor（fresh_bank64/global）时，t2i/i2t
own−matched 仅 +.0005～+.0057（CI 多数跨 0），loss3 1.096–1.097 ≈ log3，own≈
matched≈random≈13.97；即最终宏模型对当代 donor 无有效内容判别。对应 C659
TensorBoard 全步训练日志：step2–10 margin 均值 t2i +2.18/i2t +2.06（step9
峰值 +4.45/+4.51）、step11–50 +1.22/+1.24、step51–100 回落到 +.19/+.18，
ICB loss 从 early .451 升到 late .969≈log3。机制：optimizer 每步更新后当前
own 对（query+source 同权重）与 bank 中旧权重 detached donor 处于不同表示帧，
“远离旧帧”即可降低候选 CE，表示快速移动期产生高 margin、减速后消失；这属于
代码超出既有数学证明边界的协议缺陷——Lean `InstanceContentBinding` 与本节
证明均假定固定 query/source/donor 张量，不覆盖跨参数更新后的 donor 一致性、
优化可达或泛化。另核对数据协议：当前 manifest train/eval 均指向训练 parquet
（29k 图，100 步仅 400 样本），G1/G4 的 manifest eval 与训练同分布，G2 固定
eval512 来自旧 manifest sha 491061...（与当前训练 parquet caption 仅 1/512
重叠）；G0 末步尖峰 TB late mean 9.43±1.43、max 14.31(step97)，来自
cross_txt/recon_txt/psi_gen 文本 CE 小样本方差而非 geometry guards。
**边界/下一步**：C660 为单 ckpt 只读诊断；在继续加长训练前必须先修复 donor
provenance（用当前 optimizer 步权重生成当代 donor，或给出有界漂移保证），
为该训练协议变更补充数学推导/Lean 边界与预注册单变量臂；不得把训练 log margin
当作对齐证据，不转默认。报告：`experiments/2026-12-18_c660-icb-gap-diagnosis/`。

**6. donor provenance 缺陷、Lean 反例与当代 donor 协议（C660→C661）。**
C660 表明既有实现把 donor token 存在 detached FIFO bank 中跨 optimizer step
复用：参数从 θ_s 更新到 θ_t 后，own 由 θ_t 编码、donor 仍是 θ_s 的旧帧，候选
CE 可通过“远离旧表示帧”下降，并不代表 θ_t 下 own 与当代 donor 有内容间隔。
这不在第 2.5 节 Lean 定理覆盖范围内（定理只对固定张量代数成立）。

**Lean 反例（2026-12-18，`InstanceContentBinding.lean` §7 已通过）。**
- `setScore_single`：m=n=1 时集合分数退化为 `dot q s / τ`；
- `stale_donor_margin_counterexample`：存在 token 配置（q=own=fresh=(1,0)，
  stale=(-1,0)，τ=1）使当代 donor 间隔 `S(own)−S(fresh)=0`，而陈旧 donor
  间隔 `S(own)−S(stale)=2>0`；
- `stale_donor_false_ce_decrease`：K=3 时当代分数全相等给出 `log 3`（均匀下界），
  而陈旧 donor 分数使候选 CE 严格小于 `log 3`（复用
  `rowLoss_lt_log_card_of_correct_max`）。因此“训练日志 ICB loss < log 3 或
  margin>0”在无当代 donor provenance 时不能作为对齐证据。
边界：反例只证代数可能性，不建模参数更新/优化轨迹/泛化，也不证明修复后必学到内容。

**当代 donor 协议（C661 实现契约）。**
1. `ICBDonorBank`（原 `ICBTokenBank`）从 “token 缓存” 改为 **样本输入缓存**：
   FIFO capacity=64，按 `(img 张量, txt token ids, image_key, caption_key,
   surface)` 存 detached CPU 副本；不含计算图、不进入 checkpoint。
2. 每个训练 microbatch 在计算 ICB 时：先用 `bank.select` 选 matched/random
   donor 索引（排除同 `image_key` 与同 `caption_key`；先选后入队），再取对应
   原始输入，在 `torch.no_grad()` + `fork_rng`（不消耗主训练 RNG）下用
   **当前参数 θ_t 的 online image/text encoder** 重新编码 donor，单位化后得到
   当代 donor token 集合；随后才把当前样本输入入队。
3. 同一 optimizer step 的 `grad_accum=4` 个 microbatch 共享同一组参数 θ_t
   （期间只有 backward/梯度累积，没有 `optimizer.step()`），所以任一 microbatch
   的 own 与 donor 都由同一 θ_t 编码；下一步被选 donor 重新编码，不存在跨 step
   陈旧帧。B=1/g=4 协议不变，不扩 batch；每 microbatch 至多 2 个 donor × 2 模态
   的 no_grad 编码开销。
4. 数学边界：固定 θ_t 下第 2 节有限代数结论（正交不变、加性相消、均匀/塌缩
   下界、置换不变）继续适用于当代 donor；但 donor 路径 stop-grad 意味着实际优化
   的是 \(L(\theta;\ \mathrm{own}(\theta),\ \mathrm{donor}(\theta_t))\) 的替代目标，
   不是 donor 也随 θ 移动的全梯度目标。该协议消除的是 stale-frame 伪造 margin
   的机制（Lean 反例），**不证明**内容可辨识性、优化可达/收敛、跨 seed 稳健性、
   token 几何不塌缩或 decoder 源消费；这些仍由 Gate 0、几何守卫与预注册实验裁决。
5. 代码—数学边界检查：`compute_icb_loss` 必须接收当前模型的 donor 编码函数并
   在每次选择后调用；不存在任何路径直接复用 bank 中的旧 token（bank 不再存
   token）。预注册 G0 需记录 `icb_donor_reencoded` > 0 证明当代重编码实际执行。

**7. C661 实现与 100 步结果（2026-12-18，`semantic_fail`）。**
按 §6 协议实现并完成双臂 100 步 seed42（逐位复用 C659 rank16 protection-off 配方）：
- G0 PASS：ctrl/icb TB 全步 steps51–100 均值 7.37/8.84、max 9.18/10.44，末步 logged 6.80/8.20；ICB 臂 late logged 均值 `icb_donor_reencoded=2.0`、bank 64、valid 1、`icb_t2i=icb_i2t=1.0927<log3`、matched surface > random surface；cfg/ckpt 检查通过（bank 不在 ckpt）。
- 当代 donor 轨迹：TB margin（t2i/i2t）steps1–10 `−0.126/−0.130` → 26–50 `+0.001/−0.002` → 76–100 `+0.009/+0.015`，ICB loss 全程贴近 `log3=1.0986`（step25 1.0988、step50 1.0876、step100 1.0985）；对照 C659 stale bank late logged +.834/+1.031（step50 峰 +2.24/+2.63）。stale 假信号消失，train margin 与 eval512 当代 margin 同量级。
- G1 FAIL：content raw .0156/.0156、centered .0234/.0117（阈值 .20/.35；对照 .0039/.0039、.0078/0）；
- G2 FAIL：eval512 own−matched t2i +.00207 CI [+.0010,+.0031]、i2t +.00192 CI [+.0001,+.0038]，own−random +.00399/+.00390，loss3 1.0966/1.0970；配对 vs ctrl t2i −.00855 CI [−.055,+.039]、i2t +.01106 CI [−.013,+.037] 均跨 0（阈值 ≥.05 且 CI>0）；
- G3 PASS：pooled content centered PR/d image .06049/text .11226；token global .10756/.04423（对照 .17442/.04588）、within .04080/.00984、dead 0、min_dim_std .0517/.0945>0；
- G4 FAIL：source512 ΔCE +.000556 CI [−.000216,+.001377]（阈值 ≥.01 CI>0）、natural96 CE 5.6974/top1 .1766/source_z .0851 健康通过。
- 边界：provenance 正确只保证当代对比代数成立（Lean §7 反例排除 stale 假信号），不保证 ICB 目标在 100 步/当前损失权重与初始化下产生有效学习信号；训练 margin 与 eval512 一致（~1e-3–1e-2）但几乎停在均匀下界 `log3`。下一步先做只读梯度/分数尺度诊断与数学命题，再预注册；不盲目加长/扫参/转默认。报告：`experiments/2026-12-18_c661-contemporary-donor-icb/`。

**8. C662 只读诊断：global-mean 主导、CE 塌缩捷径与 C663 中心化协议。**
C661 ckpt 在 eval512 上（`experiments/2026-12-18_c662-icb-scale-diagnosis/`）：
- **共模主导**：C661 icb 臂 token 平均范数 15.13，全局均值向量范数 15.07/15.01（image/text，
  `mean_energy_fraction` .9916/.9832，中心化 per-coord RMS 0.0866/0.1227，
  `centered_rms/mean_norm` .0057/.0081；归一化 token 随机对余弦均值 .9916/.9826，
  within-sample .9912/.9912；t2i/i2t 源 token softmax 熵 5.544≈log256 / 3.002≈log21，
  有效 token 数 255.8/21.1，max weight .004/.054）。对照 C661 ctrl：能量占比
  .7922/.9230、RMS .4317/.2617、ratio .0285/.0173；init rank16：.7272/.7902、RMS
  .4962/.4384、ratio .0326/.0286。C661 icb 臂 image/text 全局均值方向余弦 0.9988
  （init 0.2913），即训练把两模态共同均值方向压成几乎同一方向并抬到范数 15，
  同时把中心化能量压小（RMS 相对 init 缩 4–5×）；G3 的 centered PR/d 是尺度不变
  指标，未捕获这一共模/能量塌缩（数学边界盲点）。
- **原始 unit-token margin 被二阶压缩**：C661 icb 臂 raw_unit eval512 own−matched
  仅 +.0021 (CI +.0010,+.0031) / +.0019 (CI +.0001,+.0038)，loss3 1.0966/1.0970；
  init +.034/−.039（CI 跨 0）、ctrl +.0106/−.0091（CI 跨 0）。
- **减去全局均值后内容信号显现**（oracle 诊断）：C661 icb 臂 global-mean-centered
  eval512 的 own−matched 为 **+0.1987 CI [+0.1405,+0.2552] / +0.1929 CI
  [+0.1368,+0.2490]**，own−random +.386/+.427，loss3 1.004/0.998，own_gt_matched
  .619/.641；用前一半样本估计均值、后一半评估（`global_center_split`）反而
  +.3225/+.2652；init ckpt global_center 约 0（+0.0086/−0.0170），ctrl 约 0
  （−0.0081/−0.0010），说明该内容对齐是 ICB 臂特有，只是被 global mean 主导藏住。
- **per-set 中心化不能替代全局均值中心化**：每样本各自减 token 均值会删掉样本级
  均值偏移这一内容载体，eval512 margin 仍约 0（+.0110/−.0097 CI 跨 0）；只应
  减去跨样本共享的全局均值向量。
- **CE 塌缩捷径（Lean §8）**：K=3 时初始 own 劣于 donor 的分数 CE>log3（C661 初态
  loss3 约 1.15），把候选分数拉平到 margin=0（所有 token 近似平行）即可把 CE 降到
  `log3`，不需要正 margin/内容对齐；C661 icb 臂 raw_unit loss 从 1.15→1.0986 与
  global mean 范数升/中心化 RMS 缩同步，正是该捷径主导；中心化对共同平移严格
  不变，减去全局均值后 loss 不再奖励共模幅度。
- **梯度量级**：C661 icb ckpt 单训练样本手工 ICB raw_unit：token 梯度范数
  image/text 0.0038/0.0131（`grad/token_norm` 2e-5/1.1e-4，全为切向），参数梯度
  范数 0.517；完整 forward 总梯度 5.79，ICB 占比 8.9% 范数、与总梯度余弦 0.131；
  源 softmax 均匀使梯度方向与 per-set centered 梯度余弦仅 0.035；全局中心化
  梯度范数在 16 样本 proxy 均值守恒下为 126×（proxy 均值估计噪声大，loss 1.29，
  仅作量级参考，非精确对齐读数）。
- **Lean §8（2026-12-18 通过）**：`dot_center_expand`、`dot_center_translation`
  （中心化对共同平移严格不变）、`mean_dominance_suppresses_cosine`（共享均值 M≥2
  使 raw unit cosine 对比被 O(1/M²) 压缩：M=15 时 1−cos 差 ≤2/225，中心化恢复
  ±1 对比）、`collapse_lowers_loss_without_positive_margin`（own=0, donor=1,1 的
  CE=log(1+2e)>log3，拉平到 margin=0 即降到 log3，无正 margin）。
  边界：只证固定 token 代数/反例，不证优化可达、中心化后必学内容或收敛。

**C663 单变量协议（已实现并完成 100 步验证；仅改变 ICB token centering，其余逐位复用 C661 rank16 protection-off）**：
1. `ICBDonorBank` 增加 per-modality **因果 running mean** `μ_img, μ_txt`
  （detached CPU fp32 向量，初始 None；每个 microbatch 在算完 ICB 并用完当前
  μ 之后更新：`β=1/min(count+1, W)`，`μ←(1−β)μ+β·mean_valid_tokens(own)`，
  `W=200` microbatches≈50 optimizer steps；当前样本永不由包含自身均值的 μ 中心化）。
2. 评分前对 own 与当代重编码 donor 的 raw token 都做 `x_c = x − μ_modality`，
  再 `normalize_tokens` 与 `setScore`；两模态各自减自己的 μ（用同一时刻 mask 后的
  有效 token 均值；无效/零范数旁路不变）。
3. 数学依据：中心化内积恒等式与平移不变性（Lean §8）消除共模幅度/方向这一
   CE 塌缩通道；own/donor 使用同一 μ 保持候选比较同帧；donor provenance 仍为
   C661 当代重编码（§6/§7 不变）。
4. 预注册 G0 需记录 `icb_mean_count` 增长与 `icb_mean_img_norm/icb_mean_txt_norm`、
   `icb_mean_updates`（实际实现暴露这四项统计；原设想的 ratio 日志未在训练中单独
   暴露，改由 C662 尺度探针在 ckpt 上计算 `centered_rms/mean_norm`）；G3 增加防
   共模能量塌缩门：`centered_rms/mean_norm >= 0.5×rank16 init`（image≥.016323,
   text≥.014314），并报告 raw 与 global-centered 两套 eval512/语义诊断；其他门与
   C661 相同，不扫参、不加长、不扩 B、不转默认。
5. 边界：running mean 是模型自身激活的数据统计（非外部标定帧/坐标保护）；
   中心化 loss 仍只对当前 batch 优化，不证明内容可辨识/收敛/seed 稳健性；
   μ 不进入 checkpoint（与 bank 一致，resume 时重置，需在报告中说明）。

**9. C663 100 步结果（2026-12-18，`negative_or_mechanical_fail`；科学上 G1/G2/G4
FAIL 且防共模门 FAIL）。** 完整报告：`experiments/2026-12-18_c663-centered-icb/`。
- 机械/训练：双臂 exit0、step100、cfg/ckpt 检查通过，ctrl 健康（TB late mean
  7.36、max 9.20）；ICB 活性通过（late `icb=1.088≈log3`、valid=1、bank64、
  donor_reencoded=2、mean_count=298.5、mean_img/txt_norm=14.02/13.67、
  matched_surface .262>random −.041），但 ICB 臂 late loss 健康门 FAIL：
  logged（step50/75/100）均值 13.83>11、TB steps51–100 mean 11.53>11、max
  **38.78**>15（尖峰步 39–56、94–100，grad_norm 峰 43.2；记录步 `drift`
  2.37→5.91 vs ctrl .98–1.25、`align_higher` 饱和 8.999、`token_center_anchor`
  1.85 vs ctrl 1.03；ICB 项与 cross_txt/recon_txt/psi_gen 同 ctrl 量级，非 ICB 数值爆炸）。
- G1 FAIL：content raw .0039/.0039、centered .03125/.03125（阈值 .20/.35）。
- G2 FAIL：eval512 own−matched t2i **+.00117 CI[−.00778,+.00971]**、i2t
  **+.01311 CI[+.00034,+.02559]**（<.05）；配对 vs ctrl t2i −.0131 CI 跨 0、
  i2t +.0226 CI[+.00016,+.0479]（主阈值失败且 t2i 配对失败）；invalid=0。
- G3 FAIL（仅因新增防共模门）：既有尺度不变几何全 PASS（pooled content PR/d
  .08034/.11762；token global .13343/.07519、within .05075/.01196，优于 C661
  .10756/.04423），但 `centered_rms/mean_norm` image **.00358**（阈值 .016323）、
  text **.00649**（阈值 .014314）；能量占比 **.9967/.9892**（C661 .9916/.9832；
  init .7272/.7902），global mean norm 15.637/15.661，centered RMS .0561/.1022。
- G4 FAIL：source512 ΔCE +.000330 CI[−.000423,+.001063]、other_worse 264/512；
  natural96 CE 6.0208 通过、top1 .1118<.15 失败、source_z .0558>0 通过。
- 中心化诊断：eval512 global-center own−matched **+.2719 CI[+.2126,+.3307] /
  +.2572 CI[+.2012,+.3128]**（split-half +.3784/+.3308，loss3 .947/.957 与
  .911/.929），**优于 C661 的 +.1987/+.1929**；但 raw_unit 仅 +.0012/+.0131；
  per-set center +.0117/+.0030。训练 TB margin 早期 1–10 步峰 +.98/+1.33（running
  mean 少样本初始化瞬时偏差），11 步后回落，late 均值约 +.011/−.022 量级，ICB
  loss ≈log3；causal running mean ≠ oracle μ。
- 结论/边界：running-mean 中心化只增强了残差空间内容 margin，**未约束 raw token
  全局均值能量**（反而由 .9916/.9832 升到 .9967/.9892），故 raw G1/G2/G4 无改善；
  G3b 防共模门成功捕获该塌缩（C662 边界修正有效）。Lean §8 只证固定集合代数/
  CE 反例，不覆盖“因果 μ + 多损失共同更新”下 raw 均值增长，实验前边界声明与
  结果一致。下一步若继续，需在 Architecture 契约内提出结构性去共模（如 Z token
  输出空间固定/登记正交投影或零均值化层）并先完成数学推导 + Lean + 新预注册；
  不重试 per-set 中心、不扫参/不加长/不扩 B/不转默认。

**9. C663 100 步结果（2026-12-18，`negative_or_mechanical_fail`；科学上 G1/G2/G4
FAIL 且防共模门 FAIL）。** 完整报告：`experiments/2026-12-18_c663-centered-icb/`。
- 机械/训练：双臂 exit0、step100、cfg/ckpt 检查通过，ctrl 健康（TB late mean
  7.36、max 9.20）；ICB 活性通过（late `icb=1.088≈log3`、valid=1、bank64、
  donor_reencoded=2、mean_count=298.5、mean_img/txt_norm=14.02/13.67、
  matched_surface .262>random −.041），但 ICB 臂 late loss 健康门 FAIL：
  logged（step50/75/100）均值 13.83>11、TB steps51–100 mean 11.53>11、max
  **38.78**>15（尖峰步 39–56、94–100，grad_norm 峰 43.2；记录步 `drift`
  2.37→5.91 vs ctrl .98–1.25、`align_higher` 饱和 8.999、`token_center_anchor`
  1.85 vs ctrl 1.03；ICB 项与 cross_txt/recon_txt/psi_gen 同 ctrl 量级，非 ICB 数值爆炸）。
- G1 FAIL：content raw .0039/.0039、centered .03125/.03125（阈值 .20/.35）。
- G2 FAIL：eval512 own−matched t2i **+.00117 CI[−.00778,+.00971]**、i2t
  **+.01311 CI[+.00034,+.02559]**（<.05）；配对 vs ctrl t2i −.0131 CI 跨 0、
  i2t +.0226 CI[+.00016,+.0479]（主阈值失败且 t2i 配对失败）；invalid=0。
- G3 FAIL（仅因新增防共模门）：既有尺度不变几何全 PASS（pooled content PR/d
  .08034/.11762；token global .13343/.07519、within .05075/.01196，优于 C661
  .10756/.04423），但 `centered_rms/mean_norm` image **.00358**（阈值 .016323）、
  text **.00649**（阈值 .014314）；能量占比 **.9967/.9892**（C661 .9916/.9832；
  init .7272/.7902），global mean norm 15.637/15.661，centered RMS .0561/.1022。
- G4 FAIL：source512 ΔCE +.000330 CI[−.000423,+.001063]、other_worse 264/512；
  natural96 CE 6.0208 通过、top1 .1118<.15 失败、source_z .0558>0 通过。
- 中心化诊断：eval512 global-center own−matched **+.2719 CI[+.2126,+.3307] /
  +.2572 CI[+.2012,+.3128]**（split-half +.3784/+.3308，loss3 .947/.957 与
  .911/.929），**优于 C661 的 +.1987/+.1929**；但 raw_unit 仅 +.0012/+.0131；
  per-set center +.0117/+.0030。训练 TB margin 早期 1–10 步峰 +.98/+1.33（running
  mean 少样本初始化瞬时偏差），11 步后回落，late 均值约 +.011/−.022 量级，ICB
  loss ≈log3；causal running mean ≠ oracle μ。
- 结论/边界：running-mean 中心化只增强了残差空间内容 margin，**未约束 raw token
  全局均值能量**（反而由 .9916/.9832 升到 .9967/.9892），故 raw G1/G2/G4 无改善；
  G3b 防共模门成功捕获该塌缩（C662 边界修正有效）。Lean §8 只证固定集合代数/
  CE 反例，不覆盖“因果 μ + 多损失共同更新”下 raw 均值增长，实验前边界声明与
  结果一致。下一步若继续，需在 Architecture 契约内提出结构性去共模（如 Z token
  输出空间固定/登记正交投影或零均值化层）并先完成数学推导 + Lean + 新预注册；
  不重试 per-set 中心、不扫参/不加长/不扩 B/不转默认。

**9. C663 100 步结果（2026-12-18，`negative_or_mechanical_fail`；科学上 G1/G2/G4
FAIL 且防共模门 FAIL）。** 完整报告：`experiments/2026-12-18_c663-centered-icb/`。
- 机械/训练：双臂 exit0、step100、cfg/ckpt 检查通过，ctrl 健康（TB late mean
  7.36、max 9.20）；ICB 活性通过（late `icb=1.088≈log3`、valid=1、bank64、
  donor_reencoded=2、mean_count=298.5、mean_img/txt_norm=14.02/13.67、
  matched_surface .262>random −.041），但 ICB 臂 late loss 健康门 FAIL：
  logged（step50/75/100）均值 13.83>11、TB steps51–100 mean 11.53>11、max
  **38.78**>15（尖峰步 39–56、94–100，grad_norm 峰 43.2；记录步 `drift`
  2.37→5.91 vs ctrl .98–1.25、`align_higher` 饱和 8.999、`token_center_anchor`
  1.85 vs ctrl 1.03；ICB 项与 cross_txt/recon_txt/psi_gen 同 ctrl 量级，非 ICB 数值爆炸）。
- G1 FAIL：content raw .0039/.0039、centered .03125/.03125（阈值 .20/.35）。
- G2 FAIL：eval512 own−matched t2i **+.00117 CI[−.00778,+.00971]**、i2t
  **+.01311 CI[+.00034,+.02559]**（<.05）；配对 vs ctrl t2i −.0131 CI 跨 0、
  i2t +.0226 CI[+.00016,+.0479]（主阈值失败且 t2i 配对失败）；invalid=0。
- G3 FAIL（仅因新增防共模门）：既有尺度不变几何全 PASS（pooled content PR/d
  .08034/.11762；token global .13343/.07519、within .05075/.01196，优于 C661
  .10756/.04423），但 `centered_rms/mean_norm` image **.00358**（阈值 .016323）、
  text **.00649**（阈值 .014314）；能量占比 **.9967/.9892**（C661 .9916/.9832；
  init .7272/.7902），global mean norm 15.637/15.661，centered RMS .0561/.1022。
- G4 FAIL：source512 ΔCE +.000330 CI[−.000423,+.001063]、other_worse 264/512；
  natural96 CE 6.0208 通过、top1 .1118<.15 失败、source_z .0558>0 通过。
- 中心化诊断：eval512 global-center own−matched **+.2719 CI[+.2126,+.3307] /
  +.2572 CI[+.2012,+.3128]**（split-half +.3784/+.3308，loss3 .947/.957 与
  .911/.929），**优于 C661 的 +.1987/+.1929**；但 raw_unit 仅 +.0012/+.0131；
  per-set center +.0117/+.0030。训练 TB margin 早期 1–10 步峰 +.98/+1.33（running
  mean 少样本初始化瞬时偏差），11 步后回落，late 均值约 +.011/−.022 量级，ICB
  loss ≈log3；causal running mean ≠ oracle μ。
- 结论/边界：running-mean 中心化只增强了残差空间内容 margin，**未约束 raw token
  全局均值能量**（反而由 .9916/.9832 升到 .9967/.9892），故 raw G1/G2/G4 无改善；
  G3b 防共模门成功捕获该塌缩（C662 边界修正有效）。Lean §8 只证固定集合代数/
  CE 反例，不覆盖“因果 μ + 多损失共同更新”下 raw 均值增长，实验前边界声明与
  结果一致。下一步若继续，需在 Architecture 契约内提出结构性去共模（如 Z token
  输出空间固定/登记正交投影或零均值化层）并先完成数学推导 + Lean + 新预注册；
  不重试 per-set 中心、不扫参/不加长/不扩 B/不转默认。

---

<a id="sec-2.2.256"></a>
#### 2.2.256 可预测子空间对齐（PSA）：语义对齐目标只约束教师跨模态可预测分量（DEV；新命题 + Lean；C784 诊断后的目标修正候选）

**动机与证据（C784，2026-12-20）。** [C784](../experiments/2026-12-20_c784-semantic-target-consistency/README.md) 对当前 full-teacher 语义目标做了只读分解：教师帧 \(g=\mathrm{LN}(\mathrm{pool}\,R^\top)\) 的 top-\(k\) 线性共享子空间只占 text 能量 `.368`（val512）/`.399`（eval1024），private residual 占 `.632/.601`；private residual 的跨模态可预测性仅约 `2–4%`（PCA64 RBF）/`1.5%`（full 256d），而 shared 为 `22–33%`；RTA 的 MSE 有 `80–84%` 落在 teacher private residual，native Z 对 private residual 的 cos 为 `.77–.95`；C753→C769 中 full top1 `.7021→.6807`、`pr_txt 46.70→43.23`、`msg/h .461→.361` 变化，但 cross-fit shared top1 `.4834→.4814` 基本不变。判定为 `target_mostly_inconsistent_unpredictable_residual`：当前 full-\(g\) 语义目标把大量不可跨模态预测的私有细节纳入对齐，和“Z 承载同模态+跨模态可预测/可推理语义、跨模态对齐只作用于跨模态可预测/可推理成分、既非同模态也非跨模态可预测/可推理的细节由 decoder 补全”的架构目标不一致（full-g 把大量跨模态不可预测的私有细节纳入**对齐**）；G5/G4/G1 NI 的互相牵制至少部分来自这一目标错位（诊断性，不改变 C753/C769 旧裁决）。

**与既有共享目标工作的区别。** §2.2.132（SSD）用闭式文本侧适配器拟合教师 CCA 共享坐标，未改善原生 Z；§2.2.173（CCA 共享帧）是标定/读出帧，不是训练目标；§2.2.179（规范坐标蒸馏）蒸馏前端共享坐标且受 head/tap 错位限制；§2.2.226（RTA）回归完整 \(g\)。本节不是新增适配器或读出帧，而是**把现有 RTA 的教师目标限制到固定的可预测子空间**，两侧原生 token-mean Z 仍在同一教师帧中，不引入跨模态共享 \(W\) 的 gauge 问题。

**定义（PSA）。** 设教师帧 \(g_m\in\mathbb R^d\)（\(m\in\{i,t\}\)，\(d=256\)），在独立标定行上计算正则化教师 CCA，取前 \(k\) 个跨模态典型方向，在教师帧中张成共享子空间；用 QR 得到正交基 \(Q_m\in\mathbb R^{d\times k}\)（\(Q_m^\top Q_m=I_k\)），定义固定正交投影
\[
P_m=Q_mQ_m^\top,\qquad P_m^\top=P_m,\quad P_m^2=P_m,\quad \operatorname{rank}P_m=k.
\]
\(Q_i,Q_t\) 只依赖标定教师特征，训练时 detach、无梯度、推理期不需要教师。主候选 **PSA-proj** 为投影残差 RTA：
\[
\mathcal L_{\mathrm{PSA}}
=\frac12\sum_{m\in\{i,t\}}\frac1B\sum_{b=1}^B
\left\|P_m\bigl(z_{m,b}-g_{m,b}\bigr)\right\|_2^2 .
\]
它只惩罚共享子空间内的残差；private 残差 \((I-P_m)(z_m-g_m)\) 不进入损失与梯度。**PSA-remove**（后续独立臂，不是本节主候选）为 \(\frac12\sum_m\|z_m-P_mg_m\|_2^2\)，会额外把 \(z_m\) 的 private 分量压到零，对应“encoder 去除跨模态不可预测的 private 分量”的更强版本；按修正边界，同模态可预测/可推理的 private 信息应保留在 \(Z\) 的模态私有成分，不应被 PSA-remove 压掉；在 decoder 补全机制未验证前不把它与 PSA-proj 混为一谈。更一般的固定 PSD 权重形式为 \(W_m=Q_m\operatorname{diag}(w)Q_m^\top\)，主候选取硬 top-\(k\) 权重 \(w_j=\mathbf 1[j\le k]\)。

**P1（零点集与正交分解）。** 对任意 \(z_m,g_m\)：
\[
\|z_m-g_m\|^2
=\|P_m(z_m-g_m)\|^2+\|(I-P_m)(z_m-g_m)\|^2
\]
（Lean `pythagoras_proj`）。因此 \(\mathcal L_{\mathrm{PSA}}=0\) 当且仅当每个有效样本满足 \(P_mz_m=P_mg_m\)（两侧同时；Lean `psa_zero_iff`）；完整残差的 MSE 分解为共享项与 private 项，C784 测得的 `80–84%` private MSE 在 PSA 中恰好是被移除的那一项。

**P2（private 残差不变性与梯度支撑）。** 若 \(\delta z_m\in\ker P_m\)，则
\[
P_m(z_m+\delta z_m-g_m)=P_m(z_m-g_m),
\]
损失不变（Lean `psa_invariant_private_z`）；同理教师 private 扰动 \(\delta g_m\in\ker P_m\) 不改变目标（Lean `psa_invariant_private_g`）。对 \(z_m\) 的梯度
\[
\frac{\partial\mathcal L_{\mathrm{PSA}}}{\partial z_m}
=\frac1B P_m(z_m-g_m)\in\operatorname{ran}P_m,
\]
private 方向上的 RTA 梯度恒为 0（Lean `psa_grad_in_shared`）。这给出与 C784 对应的机制解释：PSA 不再把 80–84% 的 RTA 梯度用于拟合不可预测的 private residual；但它**不**主动把 private 分量压零（那是 PSA-remove），也不保证其他损失（native pool distill、JEPA、decoder）不触碰 private。

**P3（跨模态误差界）。** 若两侧共享投影匹配误差分别为 \(\varepsilon_i,\varepsilon_t\)，即 \(\|P_i(z_i-g_i)\|\le\varepsilon_i\)、\(\|P_t(z_t-g_t)\|\le\varepsilon_t\)，则对任意配对样本
\[
\|P_iz_i-P_tz_t\|
\le \|P_ig_i-P_tg_t\|+\varepsilon_i+\varepsilon_t
\]
（Lean `psa_cross_modal_bound`）。因此 PSA 的共享误差以加性方式传递到跨模态共享坐标距离；它不改变教师共享目标自身的跨模态差异 \(\|P_ig_i-P_tg_t\|\)，后者由教师与 CCA 标定决定。该界是范数界，不直接给出 top-1 检索界（top-1 还依赖候选分布与 margin）。

**P4（B=1 可估计性、连续性与无量化瓶颈）。** \(\mathcal L_{\mathrm{PSA}}\) 是逐样本平方范数之和，\(P_m\) 为固定线性投影，不含 batch 协方差、负样本队列或跨样本统计，故 \(B=1\) 下逐样本可估计；梯度为 \(P_m(z_m-g_m)\)，线性且随 \(z_m\) 连续；投影是连续线性映射，不引入离散量化瓶颈，\(Z\) 的连续性保持。GPU 上只需两次固定矩阵乘（\(d\times k\) 与 \(k\times d\)，\(k\ll d\)），可用 bf16/AMP；相对 full RTA 的额外代价是 \(O(Bdk)\)，可忽略。

**P5（目标能量与尺度边界）。** 记共享目标能量占比 \(\eta_m=\mathbb E\|P_mg_m\|^2/\mathbb E\|g_m\|^2\)。C784 在 val512/eval1024 上测到 \(\eta_i,\eta_t\approx .37\!-\!.41\)（\(k=32\)）与 `.63–.64`（\(k=64\)，接近 PCA \(r=64\) 上限）；private 占比为 \(1-\eta_m\)。一般地 \(\mathbb E\|P_m(z-g)\|^2\le\mathbb E\|z-g\|^2\)，且在最坏情形可把损失尺度缩小到原来的 \(\eta_m\) 量级；因此若保持 `raw_teacher_mean_weight=1.0` 不变，PSA 的有效梯度量级会低于 full RTA。预注册必须固定权重口径（建议保持权重不变，同时报告共享/私有梯度范数与目标能量，不扫权重）；若未来需要按能量归一，应另行推导并预注册，不能事后调权。

**P6（与架构目标的关系与边界）。** PSA-proj 对应“跨模态对齐只约束跨模态可预测/可推理成分”，保留 Z 中的 private 容量；按修正边界，同模态可预测/可推理的 private 信息应保留在 Z 的模态私有成分供 decoder 使用，只有既非同模态也非跨模态可预测/可推理的残差才由 decoder 先验/随机性补全。因此它只检验“**移除 private 对齐压力**是否足以缓解 G5/G4/G1 NI 冲突”，不检验“encoder 是否去除不可预测残差、decoder 是否补全、同模态可预测 private 是否保留”。后者需要 PSA-remove 或显式 private bottleneck + decoder 补全实验，另行预注册。边界：(i) CCA 只识别线性共享子空间，非线性可预测分量可能被漏掉；(ii) 教师 CCA 子空间是教师定义的，不是语义真值，\(k\) 是标定量（C784 主分析 \(k=32\)、敏感性 \(k=64\)），不得把某个 \(k\) 的结果当作绝对“可预测/不可预测”二分；(iii) private residual 仍有约 `2–4%` 线性/RBF 可预测性，PSA 会丢弃这部分弱可预测信息；(iv) 去掉 private 目标后 full top1/native retrieval 可能下降，这是目标改变的预期结果，主语义门必须改为 shared/predictable top1，full top1/`pr_txt` 只作诊断；(v) 不改变 C753/C769/C775 旧裁决，不改变生产默认。

**下一步预注册（C785，仅设计，尚未运行）。** 从 C749 seed44 step600 起，0.3B、\(B=1/g=4\)、fresh stream、训练期 `decoder_cross_attn_msg_ratio_cap=1.95/hard`，跑 300 步到 s900；两臂均设 `native_pool_distill_weight=0`、`native_pool_residual_weight=0` 以隔离 RTA 目标（避免 native pool 的 full-teacher 目标继续施加 private 压力）：A0 = RTA-full（旧目标），A1 = PSA-proj（固定 \(k=32\) 教师共享投影；\(k=64\) 仅作离线敏感性，不另开训练臂）。主门：G5 `msg/h≤.40`、G4 own CE 与 source ΔCE 非劣、shared cross-fit top1（\(k=32\)，val512/eval1024）相对 A0 非劣、trace/尺度护栏；full top1、`pr_txt`、native retrieval 降为诊断，不作否决门；不扫 \(k\)/权重/阈值。若 A1 在 shared top1 非劣下缓解 G5/G4/G1 NI 冲突，再进入多 seed/第二域与 native pool 目标投影；若 shared top1 也退化，则按预注册停止 PSA-proj 的端到端路线，回到目标/架构分解。

**C785 本地机制探针（2026-12-20；冻结 C749/C753 val512，train/eval 2-fold × seeds 123–125，教师 CCA \(k=32\)，残差 ridge adapter）。** 见 [local_probe.json](../experiments/2026-12-20_c785-psa-predictable-subspace-alignment/raw/local_probe.json)：C749 native `shared top1 .4297 / full .7240 / privE .523/.579 / privCos .785/.837`；PSA-proj `shared .4674 / full .7240 / privE .497/.557 / privCos .785/.837`（shared 对齐到与 full/remove 同一闭式最优，private MSE/cos 与 native 逐位相同）；full `shared .4674 / full .7402 / privMSE .0909/.1017 / privCos .799/.848`（额外拟合 private）；PSA-remove `shared .4674 / full .6712 / privE .244/.262`（private 被压掉，full top1 下降）。C753 同向：native shared .4642/full .7839，proj shared .4733/full .7780、private 不变，full full .7741、private MSE 下降，remove privE .284/.338/full .7422。探针只说明三种目标在冻结特征上的几何差异与 PSA-proj 的 private 不变性，不证明端到端训练收益。

**Lean 门禁（已过）。** 新文件 `lean-math/LeanMath/InfoTheory/PredictableSubspaceTarget.lean`（已加入 `LeanMath.lean`，单文件 `lake env lean` 与全量 `lake build LeanMath` 通过，18998 jobs，无 `sorry`/`axiom`）形式化：`proj_orthogonal`/`pythagoras_proj`、`psaRes_le_full`、`psaRes_zero_iff`/`psaLoss_eq_zero_iff`、`psa_invariant_private_z`/`psa_invariant_private_z_smul`/`psa_invariant_private_g`、`psa_grad_orthogonal_private`/`psa_grad_in_shared`、`psa_cross_modal_bound`、`psaLoss_nonneg`。实现为 opt-in `raw_teacher_shared_proj`/`raw_teacher_shared_mode`（默认空/proj 保持旧 full-g 路径），本地 helper/loader/config 冒烟通过。

**C785 端到端结果（2026-12-20，已归档；不改本节公式）。** 按上述预注册跑 C749 s600→900 两臂（A0 full-g RTA vs A1 PSA-proj，k=32，NP distill/residual=0，cap 1.95/hard，fresh stream skip=2400，B=1/g=4）：G0 PASS；G1 shared 语义非劣 PASS（val512 shared top1 `.4681→.4691`、eval1024 `.4569→.4549`，shared cos `+.0027/+ .0037`）；G2 decoder/source 健康 PASS（msg/h `.3221/.3150` vs `.3236/.3175`，natural96 own CE `5.353/5.644` vs `5.353/5.639`，source ΔCE 正且非劣），但 geometry guard `pr_img` ratio `.897/.896 < .90` FAIL（`pr_txt` `.954/.952` PASS）；full top1 `.7487→.7158`/`.6862→.6590`、private 对齐下降为预期诊断。裁决 `psa_health_or_mechanical_fail`：本单 seed/300 步隔离条件下 PSA-proj 保留 shared 语义与 decoder/source 健康，但未过预注册几何护栏；不放松 `.90` 阈值、不扫 k/权重、不转默认，不改 `math/current-contract.md` 或旧裁决。证据 [C785 README](../experiments/2026-12-20_c785-psa-predictable-subspace-alignment/README.md)、[verdict](../experiments/2026-12-20_c785-psa-predictable-subspace-alignment/raw/verdict.json)。**门禁一致性推论（描述性，不是新定理）**：总 PR（`pr_img/pr_txt`）同时包含 shared 与 private 方差；若语义目标按架构只约束可预测 shared 分量，private 对齐压力移除后总 PR 可以下降而 shared PR 不降（C785 实测：img 总 PR `41.34→37.09`，shared PR `18.44→18.80`，private PR `57.91→53.74`；text 总 PR `37.64→35.92`，shared PR `21.64→21.55`）。因此用总 PR/full top1 作为 PSA 的主门会再次把 private 分量引入目标—门禁冲突；下一步若继续 PSA，必须另开预注册把主几何门改为 shared PR 非劣，并把总 PR/full top1 降为诊断，不能事后修改 C785 的 `.90` 总 PR 门。

**C789 边界修正（本地只读，2026-12-20；不改 PSA 公式/旧裁决）**：C789 用 C783 最小对把 teacher private residual 按可预测层级分解（[C789 README](../experiments/2026-12-20_c789-residual-layer-and-native-self-sufficiency/README.md)）：teacher private 范数中 P0 可见 `.335`、P1 情境 `.304`、P2 主观+P3 表层 `.361`；P0 `margin_diff +.0334` CI `[+.0297,+.0369]`、P1 `+.0077` CI `[+.0056,+.0097]`。post-hoc shared/private 分解显示 teacher P0 margin_diff shared-only `+.0283`、private-only `+.0250` 同量级——**线性 CCA private residual 本身也承载可接地的 P0 语义，不是纯不可预测细节**；因此 §2.2.256 的线性共享投影 PSA-proj 只是“移除 private 对齐压力”的隔离测试，不是最终正确目标（C785 full top1 下降即其代价）；按修正边界，private 中同模态可预测/可推理的成分应保留在 \(Z\) 的模态私有成分，不应因跨模态对齐而删除，PSA-proj 保留 private 容量与之一致，但线性 CCA 投影不能区分 private 中可预测与不可预测成分。另外 C753 native−teacher 的 pair margin_diff `−.0018`、hit_A `+.0052`、hit_B `+.0124`、P0 margin_diff `−.0030`、base top1 `.7936 vs .8027` 达到 `native_self_sufficient`；C749 在 hit_A `−.0225`/P0 hit_A `−.0624` 为 `native_frame_dependent`。下一候选目标必须按可预测性分层/非线性保留 P0/P1 可接地成分、剔除 P2/P3，并同时报告 native-self 与 teacher-frame 两种 readout；仍需新数学+Lean+预注册，不转默认。

---

<a id="sec-2.2.263"></a>
#### 2.2.263 可预测性权重脊柱的有限代数：q 线性、q=0 残差精确中立与软泄漏界（DEV；P1/P2/P3 有限部分已 Lean；未实现）

> **状态（2026-12-21）**：本节完成 §2.2.262 命题链中**候选无关的加权脊柱**的有限代数部分（P1 的加权 margin 分解、P2 的 q 线性与局部敏感性、P3 的理想残差中立强形式与软权重泄漏界），并已通过 Lean 核心定理与全项目 `lake build`。它**不**证明 \(q\) 等于语义重要性（H-PG1 仍待独立集分层审计）、不证明交叉拟合 RBF-KRR 估计的无偏/泛化、不证明真实特征中 pred/res 精确正交、不证明优化收敛或端到端收益。候选 B（PG-FCL）的 KL/softmax/\(K=2\) 退化、候选 C（PG-DO）的窗口算子，以及 P4–P8 仍未完成；本节不授权任何训练损失实现，C812 预注册与默认值不受影响。

**1. 对象与定义（有限维、逐坐标）。** 固定坐标系（离线教师基/固定联合特征帧，遵循 [current-contract.md §3](current-contract.md) 2026-12-16 定帧裁决，不在训练损失内做可学习旋转或周期重拟合）。令联合坐标 \(z\in\mathbb R^n\)（候选 A 中 \(z=\psi_Z\)；B/C 中可为对应联合/算子特征的向量化坐标），逐坐标连续可预测性权重 \(q\in\mathbb R^n\)（截断 \([0,1]\) 后的估计量；本节代数允许任意实数 \(q\)）。定义加权联合分数与平方匹配损失
\[
S_q(z)=\sum_{j=1}^n q_j z_j,\qquad
L_q(z;t)=\big(S_q(z)-t\big)^2,\quad t\in\mathbb R.
\]
同 fiber 两成员 \(A,B\) 的加权 margin 定义为 \(M_q(A,B)=S_q(\psi_A)-S_q(\psi_B)\)。本节所有等式都是**有限批恒等式**，对任意 \(n\ge1\) 成立，不依赖 batch、窗口、分布或收敛假设。

**2. 命题（与 Lean 定理一一对应）。**

- **命题 1（q 线性，P2）。** 对任意 \(a,b\in\mathbb R\) 与权重 \(q,q'\)，
  \[
  S_{a q+b q'}(z)=a\,S_q(z)+b\,S_{q'}(z).
  \]
  Lean：`PredictabilityGradedJoint.score_linear_q`。含义：连续权重混合（如多估计器平均、\(q\) 平滑/截断）在分数层面是线性的，损失尺度随之可精确核算（与 `LossWeightScaling.lean` 的权重缩放代数一致）。

- **命题 2（单坐标局部敏感性，P2）。** 若 \(z'\) 与 \(z\) 仅在坐标 \(k\) 上可能不同，则
  \[
  S_q(z')-S_q(z)=q_k\,(z'_k-z_k).
  \]
  特别地，把坐标 \(k\) 更新为 \(z_k+h\) 时 \(S_q\) 恰增加 \(q_k h\)。Lean：`score_diff_single`、`score_update`。

- **命题 3（q=0 残差精确中立，P3 强形式）。** 若 \(q_k=0\)，则对任意 \(v\in\mathbb R\)，
  \[
  S_q(\mathrm{update}_k(z,v))=S_q(z),\qquad
  L_q(\mathrm{update}_k(z,v);t)=L_q(z;t).
  \]
  Lean：`score_invariant_of_q_zero`、`loss_invariant_of_weight_zero`。这是**全局不变性**，比“该坐标一阶梯度为零”更强：在理想逐坐标正交分解 \(\psi=(\psi_{\mathrm{pred}},\psi_{\mathrm{res}})\) 且残差坐标 \(q_{\mathrm{res}}=0\) 时，加权分数目标对残差子空间的**任意**扰动（包括有限步更新）都不施压。这从代数上把本目标与 full-g RTA“向教师私有残差回归”的失败模式（C784：80–84% MSE 落在 private residual）区分开：被 \(q=0\) 屏蔽的方向不产生回归压力。

- **命题 4（平方损失有限差分与形式梯度，P2/P5）。** 沿坐标 \(k\) 扰动 \(h\)：
  \[
  L_q(\mathrm{update}_k(z,z_k+h);t)-L_q(z;t)
    =2\big(S_q(z)-t\big)q_k h+(q_k h)^2.
  \]
  Lean：`sqLoss_update_diff`。故形式梯度坐标为 \(2(S_q(z)-t)q_k\)，在匹配点 \(S_q(z)=t\) 处为零。**边界（承接 P5）**：分数匹配项在最优点自身提供零一阶压力，不是反塌缩机制；常数/退化表示是否构成驻点须结合具体候选（A/B/C）与既有 \(\Psi/\Psi_{\mathrm{gate}}\)、迹/谱守卫另行推导，本节不宣称该目标能独立防塌缩。

- **命题 5（软权重泄漏界，P3 估计误差）。** 若残差方向只有软上界 \(|q_k|\le\varepsilon\)（连续 \(q\)、KRR 估计误差或 pred/res 非精确正交），则命题 4 的一阶项满足
  \[
  \big|2(S_q(z)-t)q_k h\big|\le 2\,|S_q(z)-t|\,\varepsilon\,|h|.
  \]
  Lean：`first_order_leak_bound`（前提 \(\varepsilon\ge0\)）。\(\varepsilon\to0\) 回到命题 3 的精确中立；该界只控制**一阶项**，二次项 \((q_k h)^2\) 与多坐标耦合须另行求和，不能据此宣称软权重严格无泄漏。

- **命题 6（fiber 加权 margin 分解与非退化，P1）。**
  \[
  M_q(A,B)=\sum_{j=1}^n q_j(\psi_{A,j}-\psi_{B,j}),
  \]
  且存在 \(n=1,q_1=1,\psi_A=1,\psi_B=0\) 使 \(M_q(A,B)=1\neq0\)。Lean：`fiberMargin_eq_sum`、`weighted_fiber_margin_nonzero`。这把 §2.2.260 的“联合目标可非零”具体化为 **q 加权的成员特征差之和**；但非零 margin 只说明目标依赖实际 caption 成员，**不**说明该差异跨模态可预测（§2.2.261 度量边界不变），其语义层级归属由探针 H-PG1 检验。

**3. 前提、坐标依赖与失效边界。**

1. **固定帧前提**：命题 3 的“残差坐标 \(q_k=0\)”依赖给定坐标系。任意正交旋转会把零权重子空间旋转为另一子空间；不变的是“被加权二次型零化的子空间”这一几何对象，而非某个具名坐标。实现中 \(q\)、联合基 \(\psi\) 与教师帧必须在同一固定标定帧内定义并作为离线资产/固定缓冲（同 WC basis 先例与 §3 定帧裁决）；在训练中学习旋转或周期重拟合 \(q\) 会破坏命题 3 的可解释性与跨 ckpt 可比性。
2. **逐坐标加权的局限**：本节采用对角权重 \(q_j\)。若可预测性以子空间/核谱形式给出（非对角），需先在固定帧对角化或使用矩阵 \(Q\)，对应命题需另行证明；不能把对角结论直接外推到任意算子滤波（候选 C 的 \(\mathcal Q_q\)）。
3. **估计量不在证明内**：\(q\) 由交叉拟合 RBF-KRR held-out \(R^2\)/核典型相关谱等估计，其折数、带宽、截断与归一化是探针预注册的看数前冻结对象；Lean 只证明“给定 \(q\) 之后”的代数，不证明 \(q\) 估计正确或 H-PG1 成立。
4. **小 batch 口径**：上述恒等式对 \(n=1\) 与任意 microbatch 数 \(G\) 成立，本身不需要跨样本统计；但 \(q\) 的**估计**与候选 B 的 fiber 分布、候选 C 的窗口算子各有独立的小样本可估计性问题（见 §2.2.262 P6 与本节第 5 条），不得用本节恒等式替代这些旁路设计。
5. **梯度可达性**：命题 3 是全局零敏感性（最强的一类“零当前梯度”）；命题 4 表明 \(q_k\neq0\) 时一阶压力非零，但其在匹配点消失，故新项对“已匹配但塌缩”的表示不提供持续反塌缩压力，必须依赖既有守卫，符合 §2.2.262 P5 分工。

**4. 与更简单构造的比较。** 精确硬掩码 \(q\in\{0,1\}\) 是命题 3 的特例（被屏蔽方向严格无压力），但按 2026-12-21“可预测/可推理边界连续模糊、不硬编码二值分区”的修正，正式候选优先使用连续 \(q\in[0,1]\) 加命题 5 的泄漏报告；硬掩码仅作为消融/诊断。相比直接对教师向量回归（full-g 或 WC-RTA），加权脊柱的增量是把“回归全部坐标”改为“只对可预测性加权的联合分数/坐标施压”，其代价是需要离线标定 \(q\) 与固定帧（ckpt/校准集特异资产，Q2/Q4 待探针裁决），且标量分数路径（候选 A）信号弱——这是已知取舍，不在本节消除。

**5. 验证计划与未完成门禁。**

- 已完成：Lean 新文件 [PredictabilityGradedJoint.lean](../../lean-math/LeanMath/InfoTheory/PredictabilityGradedJoint.lean)，命名空间 `PredictabilityGradedJoint`，已注册进 [LeanMath.lean](../../lean-math/LeanMath.lean)；`lake env lean LeanMath/InfoTheory/PredictabilityGradedJoint.lean` 单文件通过，`lake build` 全项目成功（19008 jobs，`Build completed successfully`），文件内无 `sorry`/`admit`/新增 `axiom`（以 `scripts/repo_tool.py math check` 剥离注释/字符串后的检查为准）。
- 待完成（不得在他处引用为已证）：P4 与 recon/CE/edited-token 梯度的加性独立的显式 Lean 分解；候选 B 的 KL 非负/零点、softmax 平移不变、\(K=2\) sigmoid 闭式梯度与均匀/饱和退化（计划文件 `FiberConditionalLikelihood.lean`）；候选 C 的中心化窗口算子合并、\(N=1\) 零与 \(q\) 谱滤波线性（仅当 C 进入正式推导）；P6 的 \(K=1/2\)、空 fiber、\(q\equiv0\) 旁路与 g=4 归一化；P7 的标架/温度协变与权重缩放；P8 的连续性/GPU 合规复核。
- 经验门禁顺序不变：全折本地冻结特征探针（C749/C753/C783 包，多 split、图像簇 bootstrap）先做候选 A/B/C 选型与否决，胜出候选再取新 C 编号、冻结预注册，之后才允许 B=1/g=4 端到端实现与两步预检；本节不新增 `tests/`、不改 `model/`/`training/` 代码或默认值。

**变更记录。** 2026-12-21：新增 §2.2.263 与 `PredictabilityGradedJoint.lean`（9 条定理/引理），完成 P1/P2/P3 候选无关有限代数；`lake build` 通过。仅文档与 Lean 证明变更，无生产代码、无实验、无默认值变更。

---

<a id="sec-2.2.264"></a>
#### 2.2.264 PG-FCL fiber 条件蒸馏的有限代数：KL/CE 等价与非负、共同模不可辨识、K=1 平凡、K=2 闭式梯度与退化（DEV；候选 B 的 P5/P6/P7 有限部分已 Lean；未实现）

> **状态（2026-12-21）**：本节把 §2.2.262 候选 B（PG-FCL）的**有限维分布代数与 \(K=2\) 闭式梯度/退化几何**形式化并通过 Lean 与全项目 `lake build`。仍**未**形式化：教师软分布如何由连续可预测性 \(q\) 构造（H-PG1）、温度标定、估计误差与泛化、多 fiber 聚合、Adam/裁剪/g=4 更新、resume、端到端收益。本节不授权训练损失实现，不改变 C812。

**0. 符号消歧。** §2.2.263 的 \(q_j\) 是**坐标**可预测性权重；本节教师在 fiber 成员上的概率质量记 \(\pi\in[0,1]\)（Lean `binaryTeacher q` 的形参 `q` 仅是局部命名，语义为 \(\pi\)）。两者在完整 PG-FCL 中通过“教师分布由可预测性分级构造”耦合，但该构造本身尚未推导/证明。

**1. 一般 \(K\) fiber 分布恒等式。** 对有限 fiber 成员集 \(\iota\)，教师/学生严格正分布 \(t,p\)，定义
\[
\mathrm{CE}(t,p)=-\!\sum_j t_j\log p_j,\quad
\mathrm{KL}(t\|p)=\sum_j t_j\log\frac{t_j}{p_j},\quad
H(t)=-\!\sum_j t_j\log t_j.
\]

- **命题 B1（KL=CE−熵；非负）。** 在 \(t_j,p_j>0\) 下 \(\mathrm{KL}(t\|p)=\mathrm{CE}(t,p)-H(t)\)；若再满足 \(\sum_j t_j=\sum_j p_j=1\)，则 \(\mathrm{KL}(t\|p)\ge0\)（有限和 Gibbs 不等式，用 \(\log y\le y-1\) 与归一化证明）。Lean：`fiberKL_eq_ce_sub_entropy`、`fiberKL_nonneg`。因此对学生 \(p\) 最小化 KL 与最小化 CE 有相同最优解，且损失有下界 \(0\)；但这是**逐 fiber 有限和**性质，不给出跨 fiber 聚合后的泛化或优化收敛。

- **命题 B2（softmax 合法与共同模不可辨识）。** 有限 softmax \(p_j=e^{x_j}/\sum_k e^{x_k}\) 满足 \(0<p_j\le1\)（Lean `softmax_pos`/`softmax_le_one`）；对温度缩放 logits \(\ell_j=u_j/\tau\)（\(\tau\neq0\)）与任意共同平移 \(c\)，
  \[
  \mathrm{softmax}\big((u_j+c)/\tau\big)_j=\mathrm{softmax}(u_j/\tau)_j,
  \]
  即 \(\ell\mapsto\ell+c\mathbf 1\) 不改变分布（Lean `fcl_common_mode_invariant`，复用 `SymmetricAnchorFrame.softmax_shift`）。**边界（P5/P7）**：fiber 条件分布只约束成员间**相对** logit，共同模/整体尺度方向不可由本目标辨识，塌缩成常数 logit 时分布退化为均匀；反塌缩仍须既有谱/迹/方差守卫，PG-FCL 不是反塌缩项。

**2. 小 batch 关键边界：K=1 平凡（P6）。** 当一个 fiber 只有一个 caption 成员时，softmax 概率恒为 1（Lean `softmax_fin_one`），教师/学生退化分布上的 CE 为 \(0\)（Lean `fiberCE_fin_one_zero`），**不产生任何成员对比梯度**。因此在线 \(B=1\) 单样本若只对应一条 caption，PG-FCL 项必须显式旁路（不计入损失/归一化、不制造伪梯度），并按 fiber 实际成员数 \(K_i\) 做掩码；\(K=2\) 是有信息的最小情形，需在训练数据侧确认同图多 caption fiber 的可得率（train28k 的 good_view 多 caption 覆盖率是探针/预注册前的数据事实，不得假设）。跨 microbatch 累积（g=4）只能累积**已存在的多成员 fiber**，不能把不同图像的 caption 拼成伪 fiber（那将退回被 §2.2.260 否定的跨图负例口径）。

**3. \(K=2\) 闭式梯度与退化（P5 核心）。** 设教师为软分布 \((\pi,1-\pi)\)，学生为 \((\sigma(x),1-\sigma(x))\)，其中 \(x=(u_0-u_1)/\tau\) 是两成员温度缩放相对 logit，\(\sigma(x)=1/(1+e^{-x})\)。定义闭式软目标 CE
\[
\ell_\pi(x)=\log(1+e^{-x})+(1-\pi)x.
\]

- **命题 B3（闭式一致性）。** 上述 \(\ell_\pi(x)\) 等于一般 `fiberCE(binaryTeacher π)(binaryStudent x)`；学生二元分布等于 logits \((x,0)\) 的 softmax（Lean `fiberCE_binary_eq`、`binaryStudent_eq_softmax`、`neg_log_sigmoid_identities`）。
- **命题 B4（标准残差梯度）。**
  \[
  \ell_\pi'(x)=\sigma(x)-\pi.
  \]
  Lean `hasDerivAt_binaryCE`（复用 `CaptionBagObjective.hasDerivAt_softplus` 与链式法则）。匹配点 \(\sigma(x)=\pi\) 处梯度为零（`binaryCE_match_grad_zero`）；梯度方向正确：学生概率高于教师时为正，梯度下降把相对 logit 拉回匹配。这说明 PG-FCL 在 \(K=2\) 退化为一个对**相对关系标量**的软标签二分类，信号维度为 1——它能约束“同图两 caption 的相对条件强度”，但不直接约束高维私有几何，这是候选 B 相对 C 的表达力限制。
- **命题 B5（均匀教师退化点正确但无分离压力）。** \(\pi=1/2,x=0\) 时 \(\ell=\log2\) 且梯度为 0；且 \(x>0\Rightarrow\sigma(x)-1/2>0\)、\(x<0\Rightarrow<0\)（`uniform_binary_stationary_at_zero`、`uniform_deriv_pos_of_pos`、`uniform_deriv_neg_of_neg`）。即等 logit 是均匀教师的唯一最小：**当教师对两成员无差异时，本目标正确地不制造任何成员分离**。若教师分布本身近似均匀（可预测性/语义差异不足），PG-FCL 不会也不应强行拉开成员——此时收益只能来自教师软标签的非平凡结构，须由 H-PG1 探针验证。
- **命题 B6（内点软目标无饱和零梯度）。** 若 \(0<\pi<1\)，则任意有限 \(x\) 都有 \(-\pi<\sigma(x)-\pi<1-\pi\)（`binaryCE_grad_interior_bounds`，由 \(0<\sigma(x)<1\)）。饱和零梯度只在 one-hot 极限 \(\pi\in\{0,1\}\) 且 \(|x|\to\infty\) 出现；连续软教师在有限 logit 下保持非零残差梯度。这为“软分布蒸馏比硬正确配对更不易饱和”提供有限代数依据，但不证明训练稳定、收敛或语义收益。

**4. 与候选 A/C 及既有目标的边界。** PG-FCL 与 §2.2.263 的 q 加权分数目标互补：前者约束 fiber 内**条件分布/相对关系**（概率单纯形上的 KL），后者约束加权**联合坐标/分数**（欧氏加权几何）。两者都不向 \(q=0\) 的不可预测残差施压（候选 B 中体现为：教师分布只编码被选入 fiber 目标的成员关系，而非逐坐标私有残差回归）。PG-FCL 与跨图 InfoNCE 的关键差别是**归一化域**：分母只含同一图像 fiber 的成员，不含跨图负例，因此不把同图 caption 当负例，也不依赖大批量负样本；代价是需要同图多成员数据与教师软分布构造。候选 C（PG-DO）的窗口算子谱滤波仍未推导，不得引用本节作为其证明。

**5. 验证与后续门禁。**

- Lean：新文件 [FiberConditionalLikelihood.lean](../../lean-math/LeanMath/InfoTheory/FiberConditionalLikelihood.lean)，命名空间 `PredictabilityFiberConditionalLikelihood`，已注册 [LeanMath.lean](../../lean-math/LeanMath.lean)；单文件 `lake env lean` 零错误，全项目 `lake build` 成功（19010 jobs），无 `sorry`/`admit`/新增 `axiom`。
- 仍待：教师软分布 \(\pi\) 与连续可预测性 \(q\) 的构造及其 H-PG1 分层审计（独立集、图像簇 bootstrap）；\(K\ge3\) 的温度/标定与纤维内相关性；P4 与 recon/CE/edited-token 梯度加性独立；P6 在真实 train28k good_view fiber 覆盖率上的 \(K\) 分布与旁路统计；P8 GPU 算子路径（fiber 内 softmax/kl 可向量化，但变长 fiber 需 mask/分段，避免串行）。
- 顺序不变：全折本地冻结特征探针先做 A/B/C 选型与否决 → 胜出候选取新 C 编号并冻结预注册 → 才允许 B=1/g=4 实现与两步预检；本节不新增 `tests/`、不改生产代码/默认值。

**变更记录。** 2026-12-21：新增 §2.2.264 与 `FiberConditionalLikelihood.lean`（15 条定理/引理），完成候选 B 一般 KL/CE 代数、共同模/K=1 边界与 K=2 闭式梯度退化；`lake build` 通过。仅文档与 Lean 变更，无生产代码、实验或默认值变更。

---

<a id="sec-2.2.265"></a>
#### 2.2.265 上下文条件化 fiber 几何：同模态条件变量下的可预测分量目标（DEV 提案；Stage-0 可行性已做；候选无关 P1–P6 Lean 脊柱已 build 通过，候选专属推导/Lean 未完成；未实现）

> **状态（2026-12-21）**：本节是 C813 触发 §2.2.262 Q5“扩充条件变量”路线裁决后，经用户于 2026-12-21 选择优先展开的**第一份新数学提案**：把 §2.2.262 的**无条件** fiber 分布/联合几何 \(p(t\mid i)\) 改为**上下文条件化**形式 \(p(t\mid i,c)\)，其中 \(c\) 是同模态上下文（同图另一 caption、其 masked/编辑位置上下文，或二者的组合）。本节目前只记录问题定位、Stage-0 探索性证据、候选目标族定义草案、Lean 命题计划与全折冻结探针设计；**不是已完成推导，不授权写训练代码、不授权跑权威探针或训练**。核心 Lean 命题通过、全折探针预注册（含阈值）经用户批准并取得新 C 编号后，才允许运行权威探针；探针胜出后再以新的训练前预注册进入 B=1/g=4 端到端。C812（WC-RTA+cap 长程四臂）与 C815（Ψ/Ψ_gate B=1）是独立证据线，本节不改动其预注册、脚本与结论。

**0. 为什么需要条件变量：C813 失败的诊断与本提案的增量。** C813（见 [§2.2.262](#sec-2.2.262) 末与 [C813 报告](../experiments/2026-12-21_c813-pg-fiber-joint-probe/README.md)）中 PG-JS/PG-FCL/PG-DO 的 P0+P1 图像簇信号均为正（Holm \(p=.001499\)），但完整门失败，集中在两处：(i) **泄漏比**（JS .565/.694、FCL/DO .391/.423，对照 M1 上限 .5 与更严的残差中立口径）——无条件 fiber 目标试图让学生匹配教师对“同图多条等价 caption”的偏好/联合分数，而这些成员间差异大部分是给定图像后**不可预测**的成员特异残差 \(r=g_t-\mu_{t|i}\)（C784：full-g RTA 的 MSE 80–84% 落在该 private residual），目标因此被迫编码不可预测信息；(ii) **残差中立/能量门**（M2/M3）与稳健性/几何注入门（M4/M5）。本提案的关键修改是：引入同模态上下文 \(c\) 作为**合法的额外条件变量**，把目标从 \(p(t\mid i)\) 改为 \(p(t\mid i,c)\)。这不是调参或换阈值，而是改变目标所依赖的信息集：同模态上下文承载的正是 [current-contract.md §4](current-contract.md) 要求 Z 同时保留的“同模态可预测私有成分”，而图像 \(i\) 承载跨模态共享可预测成分；给定 \((i,c)\) 后仍不可预测的残差 \(r_{IC}=g_t-\mathbb E[g_t\mid g_i,g_c]\) 仍不受目标施压。与 §2.2.262 旧三候选的本质区别：旧构造中 fiber 成员是**无序、可互换**的（置换对称），本构造中成员被赋予 **context（条件）/target（被预测）的非对称角色**，目标分布是“给定上文之后的下一成员/被遮 token”的条件分布，而不是 fiber 上的无条件偏好分布。

**1. Stage-0 探索性可行性证据（2026-12-21，非门、非预注册、不得用于事后定阈值）。** 为判断“同模态上下文是否真的提供图像之外的 held-out 可预测信息”，在 C780 多 caption 冻结包（[C780](../experiments/2026-12-20_c780-multicaption-feature-export/)：Flickr30k val512，512 图×5 caption，c749 s600 与 c753 s1800 两包，`image_final_mean` 512×256、`text_final_mean` 2560×256、`text_ids` 2560×64）上做只读分析：图像级 50/50 划分（同图 5 caption 不跨集）、seed 42–46，估计量沿用 C805 权威 RBF-KRR（median \(\gamma\)、\(\lambda=10^{-2}\)、\(\lambda n\) 岭项），联合模型用**加性核** \(K_I+K_C\)（两块各自 median \(\gamma\)）。脚本为一次性分析，存于 `/tmp/q5_stage0/cond_krr.py`（JSON：`/tmp/q5_stage0/cond_krr.json`、`cond_krr_extra.json`；/tmp 非持久证据，权威证据以未来预注册实验目录为准）。五 seed 均值（pooled \(R^2\)）：

| 量（被预测量均为目标 caption 的 `text_final_mean`） | c749 | c753 |
|---|---:|---:|
| \(R^2_I\)：仅图像 \(g_i\) | +0.1653 | +0.1401 |
| \(R^2_C\)：4 个兄弟 caption 特征均值 | +0.2416 | +0.1986 |
| \(R^2_{C1}\)：单个兄弟 caption（可直接对应 B=1 good_view 通道） | +0.1863 | +0.1494 |
| \(R^2_{IC,\mathrm{add}}\)：图像+兄弟均值的加性核 | +0.2684 | +0.2248 |
| 上下文对图像残差的增量 \(R^2_{C\to r_I}\) | +0.1223 | +0.0977 |
| 单兄弟对图像残差增量 \(R^2_{C1\to r_I}\) | +0.0932 | +0.0724 |
| 图像对上下文残差增量 \(R^2_{I\to r_C}\) | +0.0605 | +0.0532 |

所有量在 5 个 seed 上极稳定（波动 ≤.005）。读法（必须连同边界一起引用）：① 同模态上下文对“图像条件均值解释后的残差”仍有约 **.10–.12（均值上下文）/.07–.09（单兄弟）** 的 out-of-sample 解释力，且双向增量为正，支持“存在图像之外、但可由同模态上下文预测的成分”这一前提；② 加性核联合模型 \(R^2\) 最高（.268/.225），说明两条件块携带互补信息；③ **估计量敏感性已实测**：把 \([g_i,g_c]\) 朴素拼接进单一 RBF 核会因距离尺度/维数灾难使结果恶化（联合 \(R^2\) 降到 .22/.18，甚至错误地低于单上下文），因此权威探针必须冻结核构造（加性或分块标准化）并报告估计量一致性，不能用单一拼接核下结论；④ 同图 caption 两两 token 位置差异比例（difflib 对齐，1−equal/较短长度）均值 **.528**、中位 .545（5120 对），说明“私有/编辑位置”占比很大，token 级目标不能被简化为少量孤立词；⑤ 这些只是两个原生 pooled 特征 ckpt、单一数据集族上的**描述性可行性信号**，不证明任何训练目标有益、不证明 decoder 可消费、不构成阈值，也不重开 C813 已停止的 PG-JS/FCL/DO 调参。

**1b. 与既有资产的衔接与数据边界。** 可复用：C780 K=5 多 caption 包（离线 fiber/条件分布主数据）、C783 val160 最小对包（`variant_id=pair|A/B`、`text_ids`、`category/subtype`）、C809 edited-token 基线与 [edited_token_ce.py](../../dev/common/edited_token_ce.py)（own-vs-donor、编辑位/common 位分解、图像簇 bootstrap；注意其 `ce_delta=ce_own-ce_donor` 与模板 donor−own 列符号相反）、C803/C805/C807 的 KRR/多 split 口径。硬边界：eval1024 与 C807/C769 包每图仅 1 caption，**不能做同图 fiber/上下文臂**，只能做跨窗口泛化旁证；在线 train28k 目前只有 good_view A/B 双 caption 通道（且 B 仅经 EMA target 编码、不进在线 student/CE，见 §2.2.262 与 [train.py](../../training/train.py) 现状），因此在线 \(B=1/g=4\) 路径的天然条件变量是 **K=2 的非对称 A→B 或 masked-token 上下文**，K≥3 条件分布在训练管线中的覆盖率必须先审计（§2.2.264 P6 同款 K 分布问题），不得假设在线存在 5 caption fiber。

**2. 统一对象与条件分解（正式推导前冻结记号）。** 固定图像 \(i\) 与其 fiber \(\mathcal C_i=\{y_{i1},\dots,y_{iK_i}\}\)；有序样本为 \((i,a,b,M)\)：\(a\) 是上下文成员（或上下文 token 序列），\(b\) 是目标成员/被遮位置，\(M\) 是可选 mask/编辑位置集合（\(M=\varnothing\) 表示整成员预测）。冻结教师特征 \(g_i,g_a,g_b\in\mathbb R^{d}\)（pooled 先行；token 级另立通道）。定义交叉拟合条件期望算子：
\[
\mu_I(i)=\mathbb E[g_b\mid g_i],\quad
\mu_C(a)=\mathbb E[g_b\mid g_a],\quad
\mu_{IC}(i,a)=\mathbb E[g_b\mid g_i,g_a],
\]
及残差 \(r_I=g_b-\mu_I\)、\(r_C=g_b-\mu_C\)、\(r_{IC}=g_b-\mu_{IC}\)。总体最小二乘嵌套给出 \(\mathbb E\|r_{IC}\|^2\le \mathbb E\|r_I\|^2\)（条件信息增加不增大不可解释方差），增量可预测成分用交叉拟合 \(R^2_{C|I}=1-\mathbb E\|r_I-\mathbb E[r_I\mid g_a]\|^2/\mathbb E\|r_I\|^2\) 度量（Stage-0 已得正见证）。学生侧对应 \(z_i,z_a,z_b\) 与待设计的条件几何/分布头；教师帧/基沿用 [current-contract.md §3](current-contract.md) 定帧裁决作为固定 non-trainable 标定资产，不周期重拟合、不引入旋转自由度。所有 \(\mu\)、\(q_{IC}\)、核参数与归一化必须在权威探针看数前冻结。

**3. 三条平行候选目标族（至多一条晋级；允许全否）。** 不预承诺唯一答案，正式推导须给定义、零点/驻点、梯度、B=1 语义、失败模式与 Lean 命题。

- **CG-RC（Conditional Residual-Coordinate matching，条件残差坐标匹配）。** 在条件可预测坐标基 \(Q_{IC}\)（由交叉拟合条件 \(R^2\)/核 CCA 谱构造的连续权重 \(q_{IC}\)，截断 \([0,1]\) 并显式归一化）上定义教师/学生条件联合分数，例如 \(J_T=\langle q_{IC},\psi(g_i,g_a,g_b)\rangle\)、\(J_Z=\langle q_{IC}^Z,\psi_Z(z_i,z_a,z_b)\rangle\)，损失为加权 Huber/平方。与 PG-JS 的本质区别：\(q\) 与分数显式依赖**上下文 \(a\)**，且目标坐标是 \(\mu_{IC}\) 的可预测子空间而非无条件 fiber 偏好；对 \(r_{IC}\) 方向按构造不变（残差中立强形式，复用 §2.2.263 的 \(q=0\) 不变性脊柱，但权重换成条件 \(q_{IC}\)）。风险：三阶联合特征样本稀疏、教师基特异、学生只校准标量分数而 decoder 不可消费（C802 已观察到同类风险）。

- **CG-FCL-C（Context-conditioned Fiber Conditional Likelihood，上下文条件 fiber 分布蒸馏）。** 候选集为“给定上下文 \(a\) 后 fiber 内其余成员”：
\[
p_T(b\mid i,a)=\operatorname{softmax}_{b\in\mathcal C_i\setminus\{a\}}\!\big(J_T(i,a,b)/\tau_T\big),\quad
p_Z(b\mid i,a)=\operatorname{softmax}_{b\in\mathcal C_i\setminus\{a\}}\!\big(J_Z(i,a,b)/\tau_Z\big),
\]
损失为双向 KL/JSD。它保留 §2.2.264 已证的全部有限代数（KL=CE−熵、softmax 共同模不可辨识、内点梯度有界），但把无条件 fiber 分布换成**非对称条件分布**，直接编码“已知上文/同图另一 caption 后哪一个成员更可能”。\(K=2\) 时候选集大小为 \(K-1=1\)，分布恒为 one-hot、CE=0（与 §2.2.264 K=1 平凡同构），**因此在线 K=2 不得使用成员分布臂**，只能走 CG-MCE token 分支；CG-FCL-C 的成员分布形式仅在 K≥3 离线探针与（若未来审计通过的）多成员在线通道中有效。

- **CG-MCE（Masked/Edited-token Conditional CE，遮罩/编辑位 token 条件分布）。** 在位置集合 \(E\)（mask 位或 A/B 对齐差异位）上构造教师 token 条件分布 \(p_T(w_e\mid i,a,w_{<e},M)\) 与学生分布 \(p_Z\)，损失为掩码位置加权 KL/CE，共享位与编辑位分开聚合（沿用 edited_token_ce 的行恒等分解与图像簇 bootstrap）。**防重复条款（硬性）**：若该候选退化为对 own 硬标签的普通 decoder CE/recon，则它与既有 CE 线无增量，必须在探针中以“教师软分布/条件增益掩码/反事实 donor 对照”证明其独立机制，否则按非增量淘汰；C809 的 own-vs-donor ΔCE（编辑位 −.105…−.174）是测量基线，不是新目标有效的证据。

**4. 小 batch、窗口与增量训练边界。** 训练目标必须在 \(B=1,g=1\) 下有非平凡定义（CG-MCE 逐 token、CG-RC 单样本内标量/坐标；不得依赖跨图像 batch 负样本或大批量统计）；fiber/条件分布统计、核估计、\(q_{IC}\) 标定只存在于离线探针或跨 step 记忆中，不要求 microbatch 内可估计。梯度累积 \(g>1\) 时窗口历史 detach 口径、optimizer step 与 resume 语义须与现行训练循环一致；归一化统计、教师基、\(q_{IC}\) 与调度进度按 checkpoint 保存恢复。不得引入离散码本/量化瓶颈，不得破坏 \(Z\) 连续性，不得让长期记忆在分布漂移下永久掩盖塌缩。GPU 路径必须可向量化：fiber 内变长 softmax/分段掩码用 padding+mask 或 segment 算子，避免逐样本 Python 串行；优先 SDPA/融合 CE、bf16/AMP、梯度检查点与 `torch.compile`；GPU-only 组件进可选 extra，CPU tiny 档仍可冒烟。

**5. Lean 命题计划与脊柱验证状态。** 文件 `lean-math/LeanMath/InfoTheory/ContextConditionalFiber.lean`（命名空间 `ContextConditionalFiber`）已创建，候选无关脊柱已于 2026-12-21 编译验证（见本节末“脊柱验证记录”）；下列 P1–P6 的候选专属扩展仍未推导/未证明，完整门禁通过前不得实现。命题计划：

- **P1 投影嵌套与总体 \(R^2\) 单调。** 总体最小二乘中加入条件变量使可预测子空间嵌套 \(\mathcal L_I\subseteq\mathcal L_{IC}\)，故 \(\mathbb E\|r_{IC}\|^2\le\mathbb E\|r_I\|^2\)、总体 \(R^2_{IC}\ge R^2_I\)；明确有限样本/交叉拟合 \(R^2\) 不保证逐折单调（训练集内单调、留出集可能反转），Stage-0 的估计量敏感现象属于该边界，Lean 只证总体/投影代数，不证留出经验排序。
- **P2 方差分解（law of total variance）。** \(\operatorname{Var}(Y)=\mathbb E[\operatorname{Var}(Y\mid I,C)]+\operatorname{Var}(\mathbb E[Y\mid I,C])\)，并给出残差方差嵌套不等式。
- **P3 条件化降低熵 / 条件互信息非负。** 对离散 fiber 成员分布 \(H(Y\mid I,C)\le H(Y\mid I)\)、\(I(Y;C\mid I)\ge0\)；限定 \(C\) 与 \(Y\) 同属一个 fiber 观测，不引入跨图负例。
- **P4 残差方向不变性。** CG-RC 损失/分数对 \(\ker P_{IC}\)（不可预测残差方向）上的扰动精确不变，\(\partial \ell/\partial r_{IC}=0\)（复用 §2.2.263 引理模式），并给软权重一阶泄漏界。
- **P5 角色非对称与 K 退化。** 候选集大小 \(K-1\)；\(K=2\) 时 CG-FCL-C 单候选 CE 恒 0、梯度 0；交换 context/target 角色一般改变条件分布（非置换对称），不得把 A→B 与 B→A 当作同一目标重复计数。
- **P6 token 位加权恒等式。** 逐 token 行均 CE 的全量均值满足 \(all_\Delta=(n_E\,edit_\Delta+n_C\,common_\Delta)/n_{\rm valid}\)（与 [edited_token_ce.py](../../dev/common/edited_token_ce.py) 实现一致），并证明 donor/own 符号约定换算 \(donor-own=-(own-donor)\)。

Lean 只覆盖有限代数/概率不等式，不证明训练收敛、泛化、语义配对成立或 GPU 收益；候选专属核心命题实际 `lake build` 通过且无 `sorry/admit/新增 axiom` 后，才允许进入实现讨论。

**脊柱验证记录（2026-12-21）。** [ContextConditionalFiber.lean](../../lean-math/LeanMath/InfoTheory/ContextConditionalFiber.lean) 已创建并注册进根 [LeanMath.lean](../../lean-math/LeanMath.lean)；`lake env lean LeanMath/InfoTheory/ContextConditionalFiber.lean` 单文件 RC=0，`lake build LeanMath` 成功（19012 jobs，RC=0，仅有与本次无关的历史 module 风格 warning），全文无 `sorry/admit/unsafe/新增 axiom`。已形式化 10 个定理并按编号对应：P1 `added_orthogonal_component_residual_le`；P2 `sum_sq_around_decomp`（平方和恒等式，**非**期望形式 law of total variance）；P3 `conditional_mi_nonneg_of_joint_product`（归约调用 §2.2.264 `fiberKL_nonneg`，未形式化随机变量→有限原子映射）；P4 `projected_score_residual_invariant`、`residual_coordinate_loss_invariant`（线性投影原型，**非**微分 \(\partial\ell/\partial r=0\) 与软权重一阶泄漏界）；P5 `erase_context_card`、`context_role_changes_candidate_set`、`conditional_candidate_set_singleton_zero`（复用 `fiberCE_fin_one_zero`）；P6 `token_weighted_delta`、`donor_own_sign`。**边界**：这只是候选无关有限代数脊柱，不等于 CG-RC/CG-FCL-C/CG-MCE 任一候选的专属推导或核心命题已完成；条件期望存在性与估计一致性、交叉拟合 \(R^2\) 的有限样本排序、CMI 随机变量形式、教师 \(q_{IC}\)/核参数构造与 H-PG1 语义有效性、训练收敛/泛化/端到端可消费性/GPU 收益均未证明，不授权任何 `model/`/`training/` 生产代码，也不授权权威探针开跑（探针仍需独立校准集冻结阈值的新预注册与用户批准）。

**6. 全折冻结特征探针设计（权威探针；新 C 编号；阈值看数前冻结并经用户批准）。** 探针纯本地 CPU、不连远程、不与 C812/C815 争 GPU，固定脚本与 SHA 绑定。数据人群：F=C780 val512 K=5 两 ckpt（主 fiber/条件分布）、M=C783 val160 最小对 + C809 edited-token 包（token/ donor 对照）；eval1024 单 caption 包只做不可用声明下的跨窗口特征旁证，不进入条件臂。划分：图像级 50/50 双向交叉拟合，seed 42–46，图像簇 bootstrap ≥2000 次（seed 固定），caption/token 行不作独立样本。估计量冻结：分块加性 RBF-KRR（每块 median \(\gamma\)、\(\lambda=10^{-2}\)、\(\lambda n\) 岭）、线性 ridge 与 RFF 核 CCA 作一致性旁证；\(q_{IC}\) 用交叉拟合条件 \(R^2\) 归一化并截断 \([0,1]\)。门草案（**数值阈值在预注册中依据独立校准集冻结，本节不预设、不得用 Stage-0 结果反推**）：

1. **G-C0 条件增量存在**：\(\Delta R^2_{C|I}\)（含单兄弟可部署通道 \(C1\)）图像簇 95% CI 下界 >0，且两 ckpt、多 seed 方向一致；均值上下文仅作上界，不能替代单兄弟通道。
2. **G-C1 泄漏比**：CG-RC/CG-FCL-C 条件分数的泄漏比 ≤ 预注册上限（沿用 C802/C813 同口径定义；C813 的 .565/.694 已证明旧构造不过，新构造须独立达标，不得事后放宽）。
3. **G-C2 残差中立**：沿 \(r_{IC}\) 方向的分数/损失扰动在数值容差内不变（解析 P4 + 实测）。
4. **G-C3 残差能量**：目标不回归不可预测残差（\(\eta_{\rm res}\) ≤ 冻结上限，且不高于其未加权基线的一半量级，具体阈值预注册）。
5. **G-C4 稳健性**：seed/折/跨 ckpt 方向一致、相对差 ≤ 冻结上限；加性核/线性/RFF 三估计量结论不得相互矛盾（防止单估计量假象）。
6. **G-C5 可消费/几何注入（冻结特征层）**：学生 native 特征对条件分数/条件分布的固定读出（线性/RFF）显著且不依赖单一 ckpt；端到端可消费性与反塌缩只能在训练后门裁决，探针不替代。
7. **G-C6 B=1 路径非平凡与覆盖率**：审计 train28k good_view 的 K 分布与 A/B 角色通道；K=2 下成员分布臂判平凡，CG-MCE/CG-RC-token 须有非零梯度位置比例与编辑位覆盖率。

多候选按冻结字典序至多择一；全部失败则 `context_conditional_fiber_all_negative`，停止在“同冻结包+同条件构造”上继续修补，回到用户裁决（可能转向显式编辑操作数据或动作/轨迹线）。探针通过只授权展开候选专属完整推导与 Lean 补全，端到端仍需新的训练前预注册 C 编号。

**7. 端到端门与顺序（探针与 Lean 胜出后才启动）。** 新实验默认 B=1/g=4、fresh stream、固定 eval skip 窗口与多 seed；基线 checkpoint 与 WC-RTA/cap 口径以 C812 裁决后的现行 [current-contract.md](current-contract.md) 默认为准（本节不预设 cap=1.95 是否仍需要，也不改动其 opt-in 状态）。联合验收沿用 [current-contract.md §4](current-contract.md)：\(\mu/r/g_t\) 的多 split \(R^2\)、C809 edited-token own-vs-donor CE/top1（编辑位/common 位分开、图像簇 bootstrap、符号显式）、反塌缩/谱/dead、decoder/source ΔCE、`msg/h<.40`，外加本线专属门（条件增量 \(\Delta R^2_{C|I}\)、条件泄漏比、\(q_{IC}\) 稳定性、K 覆盖）。配对臂只做 baseline vs 固定权重新目标，不扫参、不事后换门；远程排队/租约/ckpt 回收按 AGENTS 与 [current-status.md](../docs/experiments/current-status.md) 执行，C812/C815 占机时排队等待，不逐次询问。

**8. 明确不做（non-goals）。** 现在不写任何 `model/`、`training/` 生产代码或默认开关；不把 Stage-0 的 pooled \(R^2\) 写成有效性/收敛/泛化结论；不重启 C813 已停止的 PG-JS/PG-FCL/PG-DO 同数据调参；不引入离散编辑码本或量化瓶颈；不把在线教师前向/周期重拟合帧设为默认；不在无真实动作数据时实现动作 rollout（那是 [z-trajectory-robotics.md](../docs/z-trajectory-robotics.md) 的独立未来数学线）；不触碰 C815 的 Ψ/Ψ_gate 实验与训练集成；本节不新增 `tests/`（测试准入要求能力已有推导与 Lean 并登记契约）。

**变更记录。** 2026-12-21：新增 §2.2.265 上下文条件化 fiber 几何 DEV 提案与 Stage-0 探索性条件 \(R^2\) 证据（C780 两包、图像级 5 split、加性 RBF-KRR；非门）；无生产代码、无实验编号、无默认值变更；权威探针与阈值待新预注册和用户批准。同日：候选无关 Lean 脊柱 `ContextConditionalFiber.lean`（10 定理，覆盖 P1–P6 的有限代数构件）创建、注册并 `lake build LeanMath` 通过（19012 jobs，无 `sorry/admit/新增 axiom`）；候选专属命题（条件期望/CMI 随机变量映射、残差微分不变性与软泄漏界、law of total variance 期望形式、\(q_{IC}\) 构造等）仍未完成，探针授权状态不变。2026-12-22：C817 第二次用户批准与 R1–R13 冻结后，权威 Stage B 探针裁决 `context_conditional_fiber_all_negative`（[result.json](../../experiments/2026-12-21_c817-context-conditional-fiber-probe/raw/probe/result.json) SHA256 `f0ed558434068571f5789d457e189e04146cada4cb20a1c30b86f65128b0cda5`）：G-C0/G-C1/G-C5/G-C6 PASS；CG-RC 未过 G-C3（\(\eta_{\rm res,q}=.24743>.20\)、\(\eta_q/\eta_{\rm unweighted}=.8854>.5\)）与 G-C4（加性 KRR/标准化 ridge/RFF 估计量符号冲突），CG-FCL-C 另未过 G-C2（残差移除 KL 中位数 `.22144>.05`）；Holm \(p_{\rm holm}=.0009995\) 显著但按冻结 R4 仅作多重性报告、不替代硬门。按预注册第 6 条与 [closed-directions §2.6](../docs/experiments/closed-directions.md)，停止在同冻结包/同条件构造上继续修补 pooled CG-RC/CG-FCL-C；CG-MCE 拆为独立 token 级 Stage B2（需独立校准协议与另一次批准；其候选专属推导见 §2.2.266，C821/C822 不替代 Stage B2）。本节不据此迁入 active、不改 [current-contract.md](current-contract.md)，也不授权任何生产代码或默认值变更；重开 pooled 条件 fiber 路线须新条件变量、新数学提案与新 Lean 命题。

---

---

## <a id="sec-2.2.269"></a>§2.2.269 中心化 decoder 查询路径 + 原始源 Z 通路（QCD-S：Query-Centered Decoder with Source Coupling，DEV 结构提案）

**状态与授权边界（2026-12-21）**：DEV 结构候选；已完成有限代数与 Lean 证明、opt-in 实现（默认 `decoder_query_center_tokens=False`）与本地 tiny B=1/g=1、g=4 冒烟；**无新 C 编号、无预注册、未运行远程训练、未改默认**。后续若实验须先新 C 预注册（冻结单变量/阈值/停止规则），再按 100→200→300… 步增量验证。

**0. 动机（来自 C825 与 C676/C683 的实证）。** C825 将 NFM-Z 应用到原生 token 均值通道后，结构不变量完全成立（val512 token-mean feature-mean=0、RMS=1.000、dead_dims=0），但两臂 raw semantic top1 仍近随机；对 C825 val512 特征做跨样本分解显示 image/text token mean 的 `mean_cos_sample_mean=.971–.991`、全局均值范数 `13.5–15.9` 而 centered RMS 仅 `.062`（>99% 能量在跨样本共同方向）。结合 C664 诊断（共模来源为冻结前端 h 固定均值被可训练 head/core 放大，bias 范数仅 ~0.3）与 C676/C683 的梯度诊断（per-token 损失通过共同平移方向污染 `semantic_pool`，RTA 梯度范数约 1.27 vs 其余项 mean 12.37，stop-grad 隔离后 centered 语义改善但 raw 共模仍在，C746 又靠 `z_output_center` running buffer 去共模），当前结构瓶颈是：
1. 原生 token mean 在单样本内跨 token 平均会稀释样本特异方向、保留冻结前端固定均值；
2. 即使引入 attention pooling，per-token decoder/重构损失也不是共同平移不变的，会沿共同方向污染语义均值通道，迫使使用 stop-grad 隔离；
3. 停止 per-token 污染后，decoder/source 又无法通过正常训练共同塑造该语义通道，需要额外新分支/缓冲维持对齐。

**1. 候选结构（QCD-S，opt-in）。** 在已有 mean–residual 因子化表示（encoder 可输出 `z_i = m + r_i`，`m` 为语义均值通道，`r_i` 零和残差；可配合现有 SAP pooling 或原生 token）上，把 **decoder 的 query/self 路径改为按有效 token 中心化后输入**，而 **source cross-attention 仍直接接收原始 `Z`**：
\[
z_i = m + r_i,\qquad \sum_i r_i=0,
\]
\[
z^{q}_i = C(z)_i = z_i-\frac1{|V|}\sum_{j\in V}z_j = r_i \quad(\text{对有效 token }i),
\]
\[
h_{\text{query}}=\operatorname{Decoder}_{\text{self/pm}}(z^q+\text{pos});\qquad
h_{\text{out}}=\operatorname{CrossAttn}(h_{\text{query}},\,Z_{\text{source }}).
\]
直觉：query/self 路径对共同平移 `+c` 精确不变，因而 token CE/recon 的 query 路径对语义均值通道 `m` 的一阶梯度为零（无需对 `m` 做 stop-grad）；同时 source cross-attention 保留原始 `m+r_i`，decoder 仍必须学习消费源 Z 的语义均值通道，使 encoder pooling/decoder 源路径通过同一条 Z 联合训练。`SourceSkip` 若开启也只注入中心化后的 `z^q`。默认关闭时逐位保持旧路径。

**2. 有限代数命题（Lean `CenteredDecoderSourceDecoupling.lean`，6 条 theorem/lemma）。**
- **P1 token 均值平移与残差不变**：`tokenMean_add_const`（给所有 token 加共享常量 `c` 后均值平移 `+c`）、`tokenResidual_add_const`（中心化残差 `C(z+c)=C(z)` 精确不变）；对应任意 per-token decoder 输出若只依赖 `C(z)`，则对共同平移不敏感。
- **P2 均值–残差装配恒等式**：`tokenMean_attachMean`（`z_i=m+r_i, ∑r=0 ⇒ tokenMean(z)=m`）、`tokenResidual_attachMean`（`C(attachMean m r)=r`）；这同时说明 query 中心化把 decoder query 路径中的语义均值 `m` 完全消去而保留残差 `r`。
- **P3 query 路径与源路径解耦**：对任意抽象 decoder query 函数 `g`，`queryOutput_add_const`（`queryOutput(g,z+c)=queryOutput(g,z)`）与 `queryOutput_attachMean`（`queryOutput(g,attachMean m r)=g r`）；source cross-attention 输入仍是原始 `attachMean m r`（含 `m`），因此源路径仍可对 `m` 产生梯度，而 query 路径不直接改变 `m`。
- **边界（不过强/过弱）**：Lean 只证明确定代数上的前向不变性/装配恒等式，**不**证明（a）query 路径经过 `m` 的间接参数共享梯度严格为零（共享 core/head 仍可能通过 residual 方向耦合），（b）source attention 梯度与 RTA 梯度的方向/幅度平衡，（c）attention pooling 能学出样本特异语义方向，（d）反塌缩有效秩、输出健康、seed 稳健性或长程收敛。QCD-S 是对 C676/C825 瓶颈的机制假设，不是已兑现的收益。

**3. 与既有路线的关系与边界。** `semantic_pool_token` 仍作为可选 pooling 层使用，但 QCD-S 要求 `semantic_pool_stopgrad_non_rta=False` 且 `decoder_source_cross_attn=True`（校验强制），目标是让 decoder 源路径与 RTA 联合训练同一语义通道，而不是靠 stop-grad 隔离或 `z_output_center` running buffer；可与 NFM-Z 叠加（NFM 只处理尺度/特征均值，QCD-S 处理 query 路径共同平移与源耦合），但首轮消融应将两者分开归因。不重新打开外部标定帧/保护 head/确定性 teacher pooler 接入；不改变 Architecture 的连续 Z、无量化瓶颈与无旁路约束（中心化是 Z 上的线性变换，query 读 Z，source 也读 Z）。

**4. 小 batch、GPU、三档与实现边界。** query 中心化逐样本 O(Ld) 归约/减法，无 batch 统计、无新参数、无缓冲；B=1/g=1 与 g=4 同算子；GPU 走 elementwise/归约，可与 decoder 输入相加融合；tiny CPU 快速前向/反向；0.3B/1b/7b 同配置。已实现开关 `decoder_query_center_tokens`（config/decoder/jepa/train，默认 False）；本地 tiny 验证 decoder 无源/有源共同平移前向差 ~2e-7/3.6e-7、损失有限、反向成功；未做 0.3B 训练。

**5. 下一阶段门禁（待执行）。** 新 C 预注册至少对比：A0 = attention-pooled mean-residual（SAP no-stopgrad, no zoc/no frame/no protect）+ 原始 decoder（可能对应 C676 后修复配方），A1 = A0 + `decoder_query_center_tokens=1`（单变量），以及必要的历史 C749/C696 参考（不作同臂因果替代）；冻结 cfg/阈值/停止规则；100 步 B=1/g=4 seed42 先看 G0 机械、G1 语义（raw/centered top1+gap）、G2 decoder/source（source ΔCE/natural96）、G3 几何/PR/dead_dims、G4 query 共同平移数值不变量（导出统计）与梯度健康；若 A1 相对 A0 无正向或健康退化则停止，不扩 seed/步数/不转默认。

**变更记录。** 2026-12-21：新增 §2.2.269 QCD-S DEV 结构提案；新建 `lean-math/LeanMath/InfoTheory/CenteredDecoderSourceDecoupling.lean`（6 条定理/引理，注册 `LeanMath.lean`，`lake build LeanMath` 通过 19020 jobs）；实现 opt-in 开关 `decoder_query_center_tokens`（默认 False）与本地 tiny 冒烟；无新 C 编号/预注册/远程训练/默认变更。2026-12-21 C827：100 步双臂（A0 SAP-no-stopgrad/no-zoc vs A1 +decoder_query_center_tokens）G0/G1 几何 PASS、G2 FAIL/证据不足（语义改善小且跨 split 不一致、natural/source own CE 变差、ca_msg_over_h 下降；ckpt 级不变性复测缺失记为证据缺口）；按预注册停在 100 步，不启动 200 步、不转默认，仍保留 DEV 候选与阴性结果记录。

---

---

## <a id="sec-2.2.270"></a>§2.2.270 跨样本坐标规范平移（zoc）与 QCD-S 的复合边界（C829 递进试验的数学锚点）

**状态（2026-12-22）**：DEV 推导补充，不是新默认；C829 已按预注册完成 300 步递进双臂（A0 SAP+zoc+stopgrad=0/qcenter=0 vs A1 +qcenter=1）：每阶段 G0/G1 健康 PASS，300 步两臂 G2 FAIL（val256 raw `.039/.023` vs `.031/.043`、centered `.227/.242` vs `.246/.258`，natural CE `6.603/6.612`，source delta `+.0092/+.0044`；`z_out_mean_norm` 33.6→75.2 / 31.7→73.7）；因 zoc 保留，本轮确认 stop-grad 移除是失败主因，QCD-S 只封 query 路径无法阻挡 source cross-attention 路径的 per-token 梯度污染语义均值通道。未转默认、未扩步/seed。

**1. C827 结果的归因缺口。** C827 同时在 A0/A1 中移除了 `semantic_pool_stopgrad_non_rta` 与 `z_output_center`，且只训 100 步；导出特征显示 token mean 范数 12.2 vs centered RMS 仅 .76（C825 同阶共模），raw semantic top1 被跨样本共同方向稀释；而 C746/C747/C749 的成功语义端点是在 300/600 步且保留 zoc 下达成的。因此 C827 不能区分「停止 stop-grad 失败」与「去掉 zoc 坐标规范导致 raw 共模重新占主导」两个原因；本次先修此混杂，保留 zoc 作为坐标原点规范，单独检验去掉 stop-grad（A0）及 QCD-S 联合训练（A1）能否在 100→200→300 步保持健康并达到已校准的语义/源消费门。

**2. 代数补充（Lean `CenteredDecoderSourceDecoupling.lean` 新增 3 条，共 9 theorem/lemma）。** 令跨样本平移为 `z_i -> z_i - μ`，写 `z_i = m + r_i`、`∑r_i=0`：
- `tokenMean_sub_const`：`tokenMean(z - μ) = tokenMean(z) - μ`，即 zoc 把 token 均值通道整体平移 `m -> m - μ`；它不改变残差通道。
- `queryOutput_sub_const`：`queryOutput(g, z - μ) = queryOutput(g, z)`；zoc 与 QCD-S 的中心化 query 路径复合后，query 路径仍只看残差 `r`，不依赖 `m` 或 `μ`。
- `queryOutput_attachMean_gauge`：`queryOutput(g, fun i => m + r_i - μ) = g r`；source cross-attention 仍接收平移后的原始 token `m - μ + r_i`，保留对残余均值通道 `m - μ` 的消费梯度。

**3. 边界（不过强/过弱）。** 代数证明只说明：zoc 是对所有样本的共同平移规范（不改变样本内残差与 query 路径），QCD-S 管 query 路径的 access NOT to mean；它**不**证明（a）去掉 zoc 后 RTA 会自己学出零跨样本均值（C827 证据反而显示不会），（b）QCD-S 能替代 stop-grad 保护 source/语义通道，（c）优化动力学、源梯度平衡、反塌缩/seed 稳健性或 300 步收益。C829 保留 zoc 只是隔离变量，不声称已满足「无 buffer」最终目标；若 C829 成功，下一步仍需单独设计/证明替代 zoc 的机制（例如目标/输出端可学习的 zero-gauge 约束），不得把保留 zoc 写成最终解决。

**4. C829 预先冻结的递进门。** 两臂均 `semantic_pool_token=1, lr_scale=10, stopgrad=0, z_output_center=1`，A1 仅加 `decoder_query_center_tokens=1`；按 100→200→300 步递进、每阶段探针；G0 机械、G1 健康（dead_dims=0、token mean 范数 ≤20、source delta/CE 不灾难退化），300 步 G2 采用 C746/C749 s300 校准阈值（val256 raw i2t≥.45,t2i≥.55 或 centered i2t≥.55,t2i≥.62；gap≤.10；own-other>0；natural own CE≤6.20；source delta>0.01），并冻结 A1 相对 A0 的非劣界；阶段失败立即停止，不盲目加步、不转默认。

**变更记录。** 2026-12-22：新增 §2.2.270；Lean `CenteredDecoderSourceDecoupling.lean` 增加 3 条 gauge-shift 定理（总 9 条，`lake build LeanMath` 通过 19020 jobs）；新建 C829 预注册与远端脚本；完成 C829 100→200→300 步递进双臂并记录 G2 FAIL（QCD-S 不足以替代 stop-grad；source 路径污染仍在）；无默认变更。

---

---

## <a id="sec-2.2.272"></a>§2.2.272 PGCT 候选 K 冻结核条件均值估计器探针（DEV；C836 独立确认未过全门；未实现、未训练、未改默认）

**状态（2026-12-22，C836 后）**：§2.2.267 的 Step-1 本地冻结特征可行性探针已执行一次独立确认（C817 cal256，脚本 SHA256 冻结于预注册）；共享/私有/残差分解与交叉项、sum 恒等式、q 谱多数门 PASS，但**非线性 rest>64 相对线性 ridge 增量门 FAIL（−.0067 < +.01）且 q_sum 数值容差轻微 FAIL（.99848，差 .00152>.001）**，按预注册停止，不进入在线 PGCT 实现/训练；见 `experiments/2026-12-22_c836-pgct-k-frozen-probe/README.md`。

**1. 候选 K 定义与冻结特征设置（预注册）。** 训练前可用的冻结教师特征 `g = LayerNorm(pool @ R^T)`（R 为 JL：Gaussian QR `[768,256]` seed=20261211，scale `sqrt(768/256)`）；文本目标 `Y=G_t`，共享条件 `O=G_i`，私有上下文 `C` 暂用同图其余 4 条 caption 教师均值（离线 sibling-mean 上界代理，**不是**在线 masked context）。按**图像**划分 4 个互斥折 A/B/D/E（每折 64 images/320 rows），5 seeds×4 rotations=20 folds：
- A 上拟合 RBF-KRR `mu_sh=f_A(O)`（median bandwidth、λ=1e-2）→ B 上残差 `e_B=Y_B-mu_sh(O_B)` → B 上拟合私有上下文 RBF-KRR `mu_pr=f_B(C)` → 在 D 估计 q 谱 → E 上评估 `mu_tot=mu_sh+mu_pr` 与 `r=Y-mu_tot`；D/E 不参与拟合。
- 分解（中心化 `mean_A`）：`share_sh=E||mu_sh-mean_A||²/E_tot`、`share_pr=E||mu_pr||²/E_tot`、`share_r=E||r||²/E_tot`，交叉项 `cross_sp=2E<(mu_sh-mean_A),mu_pr>/E_tot` 等；恒等式 `share_sh+share_pr+share_r+cross_* =1`。
- q 谱：D 上 `S_sum=S_sh+S_pr+S_r`（有限样本正交和代理，顺序写为对称 PSD 和），`S_sum` 特征基下 `q_k(j)=diag(E^T S_k E)/(diag(E^T S_sum E)+eps)`，`active` 为 `diag(E^T S_sum E)>1e-6 max`，`eps=1e-4 mean(diag S_sum)`；报告 active modes 上 q 均值/中位/占比与 `q_sum_mean`；交叉项与 `tr(S_sum)/tr(S_tot_raw)` 单独报告。
- 非线性 rest>64 诊断：A 上 CCA(rank64) 取文本 canonical 方向 QR 正交化得 `P64`，将 `Y_E, mu_sh_E, linear_ridge(O)_E, mean_A` 投影到 `(I-P64)` 后计算 `R2_rest64`；线性基线为 O 上的 ridge（λ=1e-2·n_A·tr(G)/d）。

**2. 有限样本数学边界（为什么需要预注册门而非“零交叉”声明）。** 候选 K 是冻结近似算子，不是总体条件期望：`mu_sh, mu_pr` 由有限校准折拟合，跨折估计误差使总体正交 `E<mu_sh,mu_pr>=0` 在 hold-out 上只近似成立；ridge 正则使嵌套残差正交性带 bias；D 上 `S_tot_raw` 含 empirical cross 项，`q_k` 在零/小方差方向依赖 eps 与 active-mode 截断。故数学上可证的是 §2.2.267 的总体分解/零权重不变/软泄漏界（Lean 24 条），不能证候选 K 的有限样本正交、q 排序或非线性优势；这些必须由独立预注册探针与门限检验。**表述收紧**：rest>64 上“非线性跨模态可预测”在 C836 数据/估计器下未被支持；只能说 rest>64 携带可预测共享结构（R² .072–.079），其中线性 ridge 与 RBF-KRR 近似打平（linear 略高），不能将其归因为非线性，也不能宣称非线性不存在（固定 KRR 超参/样本量/方差限制）。

**3. C836 独立确认结果与裁决。** 独立 cal256（256 images/1280 rows，parquet skip=512，与 Stage-0 val512 图像交集=0；dev val512 仅调试）：R²_sh `.0706±.0058`（≥.05 PASS）、R²_gain `.0724±.0075`（≥.03 PASS）、R²_tot `.1429±.0088`（≥.08 PASS）、share `.0372/.0491/.8571`（PASS）、cross_sp/sr/pr `.0165/.0168/.0233`（≤.10 PASS）、sum `1.0000`（PASS）、q finite/nonnegative PASS、q_sh/pr/r `.0546/.0583/.8855`（q_r 最大 PASS）；**R²_rest64 KRR `.0718` vs linear `.0786`，KRR−linear `−.0067`（FAIL 预注册 ≥+.01）**；**q_sum_mean `.99848`（diff `.00152 > .001`，FAIL 数值容差）**。裁决 `probe_fail_nonlinear_rest64_and_qsum_floor`：按预注册停止，不进在线实现/训练、不重跑 cal256、不改阈值/eps 事后补救；dev val512 上同一方向（KRR−linear `−.0040`）一致。下一步若要推进 PGCT，需先重新预注册“线性基线残差化后的非线性增量”定义（或明确放弃非线性归因，验证线性高秩可预测共享 + 私有上下文）与在线 B=1 可用的同模态 masked context，并在新独立集合确认；不做无数学定义的口径漂移。

**变更记录。** 2026-12-22：新增 §2.2.272（C836 候选 K 冻结特征探针预注册+独立确认，未过全门，未改生产代码/默认；PGCT §2.2.267 状态仍为未实现/未训练，下一步需先收紧非线性 rest>64 数学定义与在线 context）。

---

## <a id="sec-2.2.276"></a>§2.2.276 PGCT 度量迹归一化与 C842 尺度诊断（DEV；Lean 新增 10 条共44条 build 19022 jobs；C843 已实现默认关闭；C844 trace pilot G2 仍 FAIL→尺度假设被证伪并停止）

**状态（2026-12-22，C844 后）**：由 C842 预注册 100 步两臂 pilot 失败证据触发（§2.2.275 4c）：fixed PGCT 直接替换 TGC-RTA 后自身条件均值二次损失相对改善 +19.74%、residual 方向余弦 `.505/.576 → .133/.062`，但语义检索 raw/centered top1 从 `.398/.432 → .039/.041`（G2 FAIL）。离线 oracle 诊断（C841 算子在独立 C838 留出包）显示条件均值目标本身具有更强语义可分性：512 唯一图检索中 `mu_tot - teacher_mean` raw/centered top1 为 `.695/.814`、`.762/.856`（teacher g 为 `.691/.736`、`.717/.750`；`mu_tot` 未减均值 raw 仅 `.131/.113`）。因此当时优先怀疑度量尺度/优化不足而非目标缺少语义信息。本节提出**按模态 trace 归一化的 PGCT 度量**：保持 argmin、零特征空间与残差中立不变，同时消除可预测份额与算子迹对有效权重的混淆。本节为 DEV 提案；C843 已实现 opt-in 开关（默认 `none` 不改旧行为）。**C844 预注册 100 步两臂 pilot（TGC-RTA 对照 vs fixed PGCT-trace 替换，其余同 C842）已完成：trace 归一化在训练日志中严格生效（i/t trace=256/256 恒定），PGCT 训练损失尺度由 C842 ~.026 提升到 .43–1.06（约 16×），G3 归一化 val256 PGCT 损失 `.51398 → .39310`（+23.52%，PASS），G1 几何未塌缩（PASS），但 pgct 臂语义 top1 raw/centered 仅 `.0508/.0391`、`.0547/.0508`（对照 `.4414/.4414`、`.4180/.4805`，均低约 39.6pp），**G2 语义门仍 FAIL**。故“C842 失败主要由 PGCT 损失尺度偏小造成”的假设被证伪；触发第 7 节否定条件：停止该归一化单目标替换方向，按预注册停在 100 步（不扩 200、不调参），转入共享语义锚/子空间组合目标的新数学提案。C842 裁决与停止规则保持不变。**

**1. 问题与非目标。** 当前 PGCT 单目标（§2.2.275）为
\[
\mathcal L_{\mathrm{PGCT}}=\frac{1}{2}\sum_{m\in\{i,t\}}\frac{1}{d}\mathbb E_m\left[(z_m-\mu_m^{\mathrm{tot}})^\top W_m^{\mathrm{pred}}(z_m-\mu_m^{\mathrm{tot}})\right],
\quad W_m^{\mathrm{pred}}=W_m^{\mathrm{sh}}+W_m^{\mathrm{nl}}+\lambda_p W_m^{\mathrm{pr}}\succeq 0 .
\]
其目标 \(\mu_m^{\mathrm{tot}}=\mathbb E[G_m\mid O_m,C_m]\) 与零特征空间正确，但绝对尺度由 \(\mathrm{tr}(W_m^{\mathrm{pred}})\) 决定。C841 固定算子实测 `trace W_pred`：image `16.1845`（\(\alpha_i=\mathrm{tr}/d=0.06322\)），text `10.9006`（\(\alpha_t=0.04258\)），即平均特征值仅 `0.04–0.06`；因此 `raw_teacher_pgct_weight=1.0` 下 C842 训练项仅 `.0435 → .0259`（ps：常见 MSE 量级 `~0.283`），相对 RTA 的梯度和损耗尺度被压低约一个数量级。问题不是“目标错”，而是**可预测份额 \(q\) 很小的方向上迹小，导致同一 weight 对不同算子/模态/校准集的有效强度漂移**。非目标：不声称归一化可单独保证跨模态语义/检索/反坍缩/seed 稳健性；不改变残差方向权重；不引入可学习权重或额外外部标定帧；不替代 §2.2.267 的有限样本与估计器边界。

**2. 定义与归一化。** 对每个模态 \(m\)，令 \(W_m=W_m^{\mathrm{pred}}\) 为已由 stop-grad 固定校准/在线算子给出的对称半正定矩阵，\(d>0\)，\(\alpha_m=\mathrm{tr}(W_m)/d\)。当 \(\alpha_m>0\) 时定义迹归一化度量
\[
\widetilde W_m=\frac{1}{\alpha_m}W_m=\frac{d}{\mathrm{tr}(W_m)}W_m ,
\qquad
\mathcal L_{\mathrm{PGCT}}^{\mathrm{trace}}=\frac{1}{2}\sum_m \frac{1}{d}\mathbb E_m\left[(z_m-\mu_m^{\mathrm{tot}})^\top \widetilde W_m (z_m-\mu_m^{\mathrm{tot}})\right].
\]
若 \(\mathrm{tr}(W_m)=0\)（由 PSD 推出 \(W_m=0\)），不除以零：该模态项定义为零并显式记录 guard/诊断，不视为健康信号；实现时在算子加载/配置处校验 \(\mathrm{tr}(W_m)>0\) 或明确跳过。每个模态单独归一化（而非两模态合并一个总迹），保证两模态平均特征值均为 1、避免一个模态的迹/尺度压制另一个模态。与旧式关系：
\[
L_m=\alpha_m \widetilde L_m,\qquad
L_{\mathrm{PGCT}}^{\mathrm{trace}}=\frac12(\alpha_i^{-1}L_i+\alpha_t^{-1}L_t)
\]
（其中 \(L_m\) 为未归一化的逐模态项、\(\widetilde L_m=L_m/\alpha_m\)）。对 C842 记录，逐模态归一化后 ctrl `.511`、pgct `.375`（相对差 26.6%）；不再把可预测份额/算子迹误当作显式权重。

**3. 命题与 Lean 门禁。** Lean 文件 `PredictabilityDecomposedTarget.lean` 在 §2.2.275 的 34 条基础上新增 10 条（共 44 条；`lake env lean` 单文件通过，整库 `lake build LeanMath` 成功 19022 jobs）。在有限维对角/同一特征基坐标权重 `w : Fin n → ℝ` 上定义
\[
\tilde w_j=\frac{n w_j}{\sum_k w_k}
\]
（当 \(S=\sum w_k>0\)），Lean 已证明：
- `traceNormWeight_nonneg`：\(w_j\ge0\Rightarrow\tilde w_j\ge0\)（保持 PSD 对角坐标非负）；
- `traceNormWeight_sum`：\(n>0,S>0\Rightarrow \sum_j\tilde w_j=n\)（迹归一化：\(\mathrm{tr}(\widetilde W)=d\) 的坐标形式）；
- `traceNormWeight_eq_zero_iff` 与 `traceNormWeight_zero_of_zero`：\(S>0,n>0\) 时 \(\tilde w_j=0\iff w_j=0\)（零权重/残差方向精确保持）；
- `traceNormWeight_pos_of_pos`：\(w_j>0\Rightarrow\tilde w_j>0\)；
- `traceNormWeight_eq_scale` 与 `traceNormLoss_eq_scale_mul`：\(\tilde w_j=(n/S)w_j\)，归一化损失严格等于原损失乘 \(n/S\)，因此正缩放不改变 argmin、零特征空间和残差中立；
- `traceNormWeight_isotropic` 与 `traceNormLoss_isotropic`：若 \(W=cI\)（\(c>0\)），则 \(\widetilde W=I\)，损失精确退化为未加权欧氏 MSE \(\sum_j(z_j-m_j)^2\)，与 \(c\) 无关；
- `traceNormWeighted_sq_eq_zero_iff`：正权重坐标平方损失为零当且仅当该坐标精确对齐 \(z_j=m_j\)（而在 \(w_j=0\) 方向无压力）。

矩阵形式（非只对角坐标）：对任意实对称 PSD \(W\succeq0\) 且 \(\alpha=\mathrm{tr}(W)/d>0\)，显然 \(\widetilde W=\alpha^{-1}W\succeq0\)、\(\mathrm{tr}(\widetilde W)=d\)；对任意 \(r\)，\(r^\top\widetilde W r=\alpha^{-1}r^\top W r\)，故 \(\ker\widetilde W=\ker W\)、\(r^\top\widetilde W r=0\iff r\in\ker W\)、梯度 \((2/d)\widetilde W r=(1/\alpha)(2/d)Wr\)，argmin 仍为 \(\mu_m^{\mathrm{tot}}\)（在 \(\widetilde W\) 的正特征子空间上）；若 \(W=cI\)，\(\widetilde W=I\)。Lean 的 10 条形式化的是与既有 `gradedLoss` 同一特征基下的坐标权重版本；一般矩阵的谱分解/迹恒等式在文档中为标准线性代数，当前未单独写成 Lean 定理（不夸大为已形式化）。

**4. 小 batch、梯度可达性与检查点边界。** \(\alpha_m\) 仅依赖 stop-grad 固定算子 \(W_m\)，**不依赖当前 batch、窗口或历史**；因此对严格 \(B=1,g=1\)、\(B=1,g>1\)、\(B>1\)、DDP（各 rank 若持有同一固定算子则同尺度）以及 `resume` 语义一致，不存在样本离散度估计或 \(n=1\) 伪统计问题。梯度可达性：若 \(W_m\) 含正特征方向，\(\partial \mathcal L/\partial z_m=(1/d)\widetilde W_m(z_m-\mu_m^{\mathrm{tot}})\neq0\)（除 \(z=\mu\) 或在正特征子空间外）；残差方向 \(\ker W_m=\ker\widetilde W_m\) 梯度严格为 0。算子/目标仍 stop-grad，不更新教师/算子；不需要新增 checkpoint buffer（归一化在 loss/predict 中由 W 确定性计算；或加载算子时预乘常量，数值等价）。若 \(\alpha_m\to0\)（几乎无可预测份额），固定迹归一化会把噪声/估计误差方向放大；实现须要求校验 \(\alpha_m\ge\varepsilon\) 或在 trace 退化时禁用归一项并报警，不能静默除零。**连续性/架构**：只对 \(Z\) 的二次损失乘正定度量，不引入量化瓶颈/离散码本，保持 \(Z\) 连续与训练/推理解耦。

**5. 替代构造比较与取舍。**
- **直接手动调大 `raw_teacher_pgct_weight`**：可增大梯度，但最佳值会随校准算子迹、可预测份额、模态、数据分布漂移，无法跨模态/数据集迁移，且会把残差方向一起放大（虽然残差权重仍 0）；迹归一化把这些标量自由度确定性地吸收，保留显式 weight 作为算法级超参，因此优先归一化。
- **保留 full-g RTA 作为共享语义锚并叠加 PGCT**：可恢复 C842 缺失的强语义驱动，但 full-g MSE 会把不可预测残差重新写入共享目标，违背候选 K/Architecture 可预测边界；若要加锚应使用共享-only / 子空间锚并另做推导与预注册，不与本归一化混为一谈。
- **全局跨模态迹 vs 逐模态迹**：全局迹会让迹较大的模态在 0.5 平均后仍占更大有效尺度，且图像/文本可预测份额差异直接变成模态权重；逐模态归一化保证每个模态平均特征值 1、两项权重 0.5 明确，代价是多一个标量 \(\alpha_t/\alpha_i\)（仅计算/诊断，不是新可学习超参）。
- **不归一化而改旧 default**：没有数学依据让可预测份额决定有效损失权重；拒绝。

**6. 三档代价与 GPU 路径。** \(\alpha_m=\mathrm{tr}(W_m)/d\) 只需一次 \(O(d)\) 标量或加载时预乘 \(d/\mathrm{tr}(W_m)\)（\(d=256\) 时 \(\widetilde W\) 仍 256×256，约 256KiB fp32）；每步损失 FLOPs 与未归一化完全相同（仅多一次标量乘/常数矩阵），无新增参数、无额外大矩阵分解（归一化在算子构造时完成即可）、无额外显存峰值；小/中/大三档使用同一公式与同一损失接口；不改变 `torch.compile`/bf16 路径（算子 predict 继续 fp32；归一化标量用 fp32 计算并保护阈值）。训练/推理解耦：评估时仅使用的固定算子与 loss 为训练目标，不引入推理依赖。

**7. 验证计划与否定条件。** 需按顺序：
1. Lean `lake build LeanMath` 对新 10 条（共 44 条）通过且无 sorry/admit/新 axiom；同步本节与 §2.2.275/索引；
2. CPU 测试：归一化权重非负/和=dim/零权重保持/各向同性 W=cI 退化为欧氏 MSE/缩放不变性/退化 trace 保护，旧默认 weight=0 与旧 ckpt 不变；将配置开关与算子加载/预测接入、B=1/g=4 单测；
3. GPU 1-step smoke：对 C841 算子检查 normalized loss 尺度（预计算初始约 image `.966`/text `.609`、平均 `.787` 量级；仅诊断不作收益结论）、PGCT student grad 有限且非零、峰值/延迟无显著上升；
4. ~~新预注册 100 步两臂 pilot（仅 TGC-RTA 对照 vs fixed PGCT-trace 替换；其余 recipe/seed/数据与 C842 一致，冻结 `metric_norm=trace`、weight=1、λp=1；主门含 G2 语义绝对/相对非劣 + val256 归一化 PGCT 损失改善，停止规则同前；不事后改门槛/不扩 200）~~ → **C844 已完成并 G2 FAIL（停止于 100 步）**；G0/G1/G3 PASS，语义未恢复（见第 8 节与状态）。
- **否定条件**：若 Lean 发现归一化改变零空间/argmin 或梯度系数不成立（当前已证坐标形式，矩阵形式另行检查）；若归一化后 PGCT 仍在 100 步 G2 语义门 FAIL、或特征 norm/PR/反坍缩退化，则说明“尺度”不是主因，应停止该方向并转入共享锚/子空间目标的新数学提案；若 trace 退化导致无效数值/不稳定，则禁用归一化并记录失败而不是调小 eps 硬撑。

**边界与未决。** 迹归一化不改变 §2.2.267 / §2.2.275 的有限样本边界：不证明 RBF-KRR/岭条件均值估计一致性、泛化、掩码方差、优化收敛、跨模态配对一致性或语义/decoder 收益；不解决其他损失（decoder/JEPA/反坍缩）可能继续向 Z 写入细节的端到端问题；不证明 \(\alpha_m\) 在分布漂移下恒定（它随固定算子/校准集变化，漂移时需重标定或在在线模式重拟合后自动更新）。不承诺 C842 失败仅由尺度造成——oracle 检索仅证明目标包含语义可分信息，归一化 pilot 仍可能因目标空间/优化地形/语义锚缺失失败，届时按否定条件停止并另做推导。

**8. C843 实现映射与验证（2026-12-22；默认关闭）。**
- 代码：`model/config.py` 新增 `raw_teacher_pgct_metric_norm`（默认 `none`，仅 `none|trace`；`trace` 需 weight>0）；`model/optin/pgct.py` 的 `PGCTOperator` 在 `metric_norm=trace` 时对每个模态 `W_pred` 乘 `d/tr(W_pred)`（tensor 分支，构造/fixed 加载/online refit 校验 `tr>1e-8` 有限，退化 fail-fast/不静默除零）；`mu_tot` 三阶段预测不变；`weight_summary`/info 记录 metric_norm 与 trace；`training/train.py` 新增 `--raw-teacher-pgct-metric-norm`，不列入 resume 自动覆盖白名单。
- 本地验证：新增 trace 不变性/各向同性 MSE/零方向/配置迁移测试；完整 CPU `252 passed, 27 subtests passed`；`math check`、`git diff --check` 通过。
- 真实算子离线（C841 op + C838 pack）：trace raw `16.1845/10.9006` → 均 `256.0`；`mu_tot_max_diff=0.0`；z=0 loss `.0523818 → .99787581` 与 `0.5*(Li/α_i+Lt/α_t)` 误差 `1.7e-7`；C842 probe 重算归一化后 ctrl `.51099`、pgct `.37450`（相对 +26.71%，原 +19.74%；仅尺度重分析，不改 C842 verdict）。
- GPU smoke（RTX4090 B=1 1-step，同 C841 协议/算子）：all_checks_pass=true；`raw_teacher_pgct=1.741075`、trace `256.0/256.0`、PGCT student grad norm `9.9531`（67 tensors，C841 none `.6084` 约 16×，与 α 倒数一致）、总 loss `4.39358`、peak `5896.1MB`、fwd+bwd `1.052s`；远程清理 L0921 released。报告 `experiments/2026-12-22_c843-pgct-trace-metric-implementation/README.md`。
- 边界/下一步：synthetic 单步不含优化器/数据流/语义/反坍缩；下一步新预注册 100 步 TGC-RTA vs fixed PGCT-trace 两臂 pilot（冻结 G0/G1/G2/G3，G3 用归一化 loss），失败则按否定条件停止转共享锚/子空间推导。
- **C844 预注册两臂 100 步 pilot（2026-12-22，失败停止，远程清理 L0922 released）。** 两臂均 rc=0、100 unique steps、无 NaN；TGC buffer count=400 且均值范数一致（12.2358/10.2700）；pgct 臂 cfg `metric_norm=trace`，训练日志 trace 100 步恒为 `255.99997/256.00003`，PGCT part first/last/min/max `.787/.434/.290/1.062`（C842 none 为 `.0435/.0259/.0158`，约 16×），active/ready 100/100；G3 归一化 val256 PGCT loss ctrl `.513978` → pgct `.393099`（+23.52%，paired mean diff +0.12088，std 0.21236，70.3% rows 更低；image .4448→.5395 变差、text .5832→.2467 改善；原尺度诊断 loss .02648→.02231 即 +15.75%）；cos(z,μ_tot) `.5887/.4782 → .4221/.5529`，cos(z,residual) `.5074/.5800 → .1359/.0648`；val512 feat norm i/t `.8.70/8.49 → 6.18/4.45`、dead_dims 0/0、PR `26.6/18.1 → 20.6/17.5`、text 均值能量占比 `.069 → .410`、centered RMS `.515 → .216`；source val512 own CE delta other−own `+0.0244 → +0.0065`（均 >0）；**G2 语义 FAIL**：val256 raw i2t/t2i `.441/.441 → .051/.039`、centered `.418/.480 → .055/.051`，raw/centered mean 均低约 39.6pp，train256 raw mean `.465 → .059`。结论：尺度归一化消除了损失尺度混淆但未恢复语义，否定“仅尺度”解释；按预注册停在 100 步，转入“共享语义锚 + PGCT 可预测项/子空间”组合目标的新数学推导与 Lean 审查。报告 `experiments/2026-12-22_c844-pgct-trace-100-pilot/README.md`。

---

---

## <a id="sec-2.2.278"></a>§2.2.278 有界残差泄漏的教师对齐公共子空间双通道目标（BL-TCA，DEV；数学推导 + Lean 新增 12 条共 63 条；C847 独立冻结探针 PASS；C848 已 opt-in 实现 + GPU B=1 smoke PASS；C849 100 步 pilot G0/G1 PASS、G2/G3 FAIL 停止，默认关闭）

**动机与 C846 失败边界**：§2.2.277 的自身可观共享锚 \(t_m^{\mathrm{sh}}=B_m\mu_m^{\mathrm{sh}}\) 失败不是“自身观测不能承载语义”的证据，而是 \(B_m\) 把目标压成条件均值后语义坍缩（C838 开发诊断：oracle \(\mu^{\mathrm{sh}}\) centered 检索 `.447`，自身可观校准 `.36`；C846 独立 pack G1 `.192/.155`）。teacher 对齐坐标 \(g_m\) 同时包含跨模态可预测共享语义与估计残差；违反可预测性边界的不是“用自身 teacher 坐标”，而是“无条件保留全部残差方向”。本候选把共享锚改为**固定公共正交子空间投影** \(P_S\tilde g_m\)：它既是自身可观（\(g_m\) 是自身输入确定性函数）、又保持 teacher 同坐标系对齐；子空间由“跨模态共享可预测协方差 / 残差协方差”的广义特征构造，并以**残差泄漏预算** \(\delta_S\le\delta_{\max}\) 选秩；私有通道保留已验证的 \(\mu^{\mathrm{pr}}\)；非线性可预测成分通过共享锚中 \(\mu^{\mathrm{nl}}\) 协方差与探针 \(R^2_{\mathrm{nl}}\) 保留门显式约束。

- **0. 记号与固定资产**：冻结教师帧 \(g_m\in\mathbb R^d\)（\(d=256\)，JL-LayerNorm 池化，\(m\in\{i,t\}\)）；TGC 目标中心化 \(\tilde g_m=g_m-\mu_g\)（训练期因果窗口均值 \(\mu_g\)，stop-grad，§2.2.271）；固定算子候选 \(K\)（C841）把配对校准样本分解为
  \[
  g_m=\mu_m^{\mathrm{lin}}+\mu_m^{\mathrm{nl}}+\mu_m^{\mathrm{pr}}+r_m,\qquad
  \mu_m^{\mathrm{sh}}=\mu_m^{\mathrm{lin}}+\mu_m^{\mathrm{nl}},\qquad
  \mu_m^{\mathrm{tot}}=\mu_m^{\mathrm{sh}}+\mu_m^{\mathrm{pr}},
  \]
  其中 \(\mu^{\mathrm{lin}},\mu^{\mathrm{nl}}\) 是条件于对方模态 teacher 特征的非线性分解，\(\mu^{\mathrm{pr}}\) 是条件于自身 masked-view 上下文的私有增量，\(r\) 是联合残差（均满足 §2.2.273/§2.2.275 冻结边界）。
- **1. 公共子空间与泄漏预算**：在冻结校准 pack（C841 rows[26832,27344)，5 折按图像 OOF 预测，fold seed=123，ridge=\(10^{-2}\)）上计算去均值协方差（按模态 trace 归一后平均，防尺度支配）：
  \[
  \Sigma_{\mathrm{sh}}=\frac12\!\left(\frac{\operatorname{Cov}(\mu_i^{\mathrm{sh}})}{\operatorname{tr}\operatorname{Cov}(\mu_i^{\mathrm{sh}})}+\frac{\operatorname{Cov}(\mu_t^{\mathrm{sh}})}{\operatorname{tr}\operatorname{Cov}(\mu_t^{\mathrm{sh}})}\right),\quad
  \Sigma_r=\frac12\!\left(\frac{\operatorname{Cov}(r_i)}{\operatorname{tr}\operatorname{Cov}(r_i)}+\frac{\operatorname{Cov}(r_t)}{\operatorname{tr}\operatorname{Cov}(r_t)}\right),
  \]
  解广义特征问题 \(\Sigma_{\mathrm{sh}}u=\lambda\Sigma_r u\)（\(\Sigma_r\) 加 \(\varepsilon=10^{-4}\max\operatorname{diag}\) 岭稳定，按 \(\lambda\) 降序），对前 \(k\) 个广义特征向量作欧氏 QR 得固定正交基 \(Q_k\in\mathbb R^{d\times k}\)、\(P_k=Q_kQ_k^\top\)（stop-grad，只在校准 pack 计算，训练/推理不重解特征问题）。定义校准残差泄漏
  \[
  \delta_{\mathrm{cal}}(k)=\frac12\sum_{m\in\{i,t\}}\frac{\mathbb E\|P_kr_m\|^2}{\mathbb E\|r_m\|^2}.
  \]
  预注册预算 \(\delta_{\max}=0.35\)，取 \(k^*=\max\{k\ge1:\delta_{\mathrm{cal}}(k)\le\delta_{\max}\}\)；若 \(k^*\) 不存在则候选作废，不降预算不重采样。
- **2. 双通道目标（BL-TCA）**：模态 \(m\) 的低维共享通道 \(y_m^{\mathrm{sh}}\in\mathbb R^{k^*}\) 与私有通道 \(y_m^{\mathrm{pr}}\in\mathbb R^d\) 独立参数化、均从共同 \(Z\) 读出（连续线性/读出头，无量化瓶颈），目标全部 stop-grad：
  \[
  s_m=Q_{k^*}^\top\tilde g_m,\qquad p_m=\mu_m^{\mathrm{pr}}-\bar\mu_m^{\mathrm{pr}},
  \]
  其中 \(\bar\mu_m^{\mathrm{pr}}\) 是私有目标的因果窗口均值（与 TGC 同窗，避免常向量支配损失）。损失按校准每通道每坐标目标方差 \(\alpha_{m,\mathrm{sh}}=\tfrac1{k^*}\operatorname{tr}\operatorname{Cov}_{\mathrm{cal}}(s_m)\)、\(\alpha_{m,\mathrm{pr}}=\tfrac1d\operatorname{tr}\operatorname{Cov}_{\mathrm{cal}}(p_m)\) 归一（单位迹尺度 \(\Rightarrow\) 零输出损失为 1，消除 §2.2.276 尺度/量纲歧义）：
  \[
  \mathcal L_{\mathrm{BL}}=\frac12\sum_{m\in\{i,t\}}\left[
  \frac{1}{k^*\alpha_{m,\mathrm{sh}}}\mathbb E\|y_m^{\mathrm{sh}}-s_m\|^2
  +\lambda_p\frac{1}{d\,\alpha_{m,\mathrm{pr}}}\mathbb E\|y_m^{\mathrm{pr}}-p_m\|^2
  \right],\quad \lambda_p=1.
  \]
  - **共享语义对齐**：\(s_m\) 在共同正交坐标中保留 teacher 对齐几何；\(P_S\tilde g\) 为自身 teacher 特征的确定性线性函数，学生可精确可学，不再经过 \(B_m\mu^{\mathrm{sh}}\) 的语义坍缩。
  - **可预测/可推理性边界**：\(P_S\) 由共享可预测 vs 残差广义结构选秩并满足 \(\delta_{\mathrm{cal}}(k^*)\le\delta_{\max}\)；核外残差方向严格中立（\(P_S\delta=0\Rightarrow\) 目标不变）。边界是**有界泄漏**而非零泄漏：线性子空间 \(P_S\) 与非线性条件投影 \(B_m,Q_m\) 不对易，\(\mu\perp r\) 在 \(L^2\) 总体成立但不保证在 \(P_S\) 下交叉项为零；因此探针必须同时测量残差泄漏 \(\delta_S\)、目标残差占比、归一化交叉项 \(c_S=2\mathbb E\langle P_S\mu,P_Sr\rangle/\mathbb E\|P_S\tilde g\|^2\) 并设门，不能宣称精确残差中立。
  - **非线性可预测成分**：\(\Sigma_{\mathrm{sh}}\) 含固定算子非线性增量协方差，且锚为 \(P_S\tilde g\) 而非条件均值；探针须验证锚空间 \(R^2_{\mathrm{nl}}\) 增益（及 \(\mu^{\mathrm{nl}}\) 能量保留）不低于阈值，否则不得声称保留非线性可预测成分。
  - **同模态可预测成分**：私有通道 \(p_m\) 是自身 masked-view 上下文 \(\mu^{\mathrm{pr}}\) 的函数（自身可观、无跨模态对齐），独立通道消解 §2.2.275 的 P2 同点双目标冲突；共享通道不承担私有目标。
- **3. 核心命题与 Lean 对应（12 条，文件总计 63 条）**：在 `PredictabilityDecomposedTarget.lean` 新增：
  1. `proj_energy_decomp`：正交投影下 \(\|P(\mu+r)\|^2=\|P\mu\|^2+\|Pr\|^2+2\langle P\mu,Pr\rangle\)（残差/信号/交叉项分解恒等式）；
  2. `proj_resid_leak_nonneg`：\(\|Pr\|^2\ge0\)；
  3. `proj_resid_energy_le`：正交投影下 \(\|Pr\|^2\le\|r\|^2\)（残差泄漏比例 \(\delta\in[0,1]\)，预算 \(\delta_{\max}\) 有意义）；
  4. `proj_kernel_neutral`：\(P\delta=0\Rightarrow P(g+\delta)=Pg\)（核外残差严格中立）；
  5. `proj_energy_contraction`：\(\|Pg\|^2\le\|g\|^2\) 且 \(\|g\|^2=\|Pg\|^2+\|(I-P)g\|^2\)（正交 Pythagoras，目标能量不超过教师）；
  6. `proj_self_adjoint_inner`：\(\langle Px,y\rangle=\langle x,Py\rangle=\langle Px,Py\rangle\)（同正交基下保持内积/公共坐标几何）；
  7. `proj_cross_modal_bound`：若 \(\|P(z_i-g_i)\|\le\varepsilon_i\)、\(\|P(z_t-g_t)\|\le\varepsilon_t\)，则 \(\|Pz_i-Pz_t\|\le\|Pg_i-Pg_t\|+\varepsilon_i+\varepsilon_t\)（公共投影的跨模态误差传递；不声称 top-1）；
  8. `proj_centering_commute`：\(P(g-\mu)=Pg-P\mu\)（TGC 中心化与线性投影可交换，缓冲尺度一致）；
  9. `proj_energy_ratio_le_one`：对 \(\|g\|>0\)，\(0\le\|Pg\|^2/\|g\|^2\le1\)；
  10. `bltca_loss_nonneg`：双通道归一化损失 \(\ge0\)，且零当且仅当两通道均精确匹配（给定非退化尺度）；
  11. `bltca_dual_channel_separable`：若两通道参数/变量独立、目标固定，则联合损失的最小值等于两通道最小值之和，且通道 1 的改动不改变通道 2 的最优解（消解 P2 冲突）；
  12. `bltca_trace_metric_scale_invariance`：通道度量取单位迹（平均特征值 1）时，各向同性缩放目标的归一化损失与尺度 \(\alpha\) 一致（吸收 §2.2.276 迹/目标能量比例歧义）。
- **4. C838 开发诊断（仅 dev，非确认；OOF 基，\(\delta_{\max}=0.35\Rightarrow k^*=109\)，cal leak .349）**：
  - centered 检索：i2t **.719** / t2i **.574**（mean **.646**，margin .399；teacher g `.8125/.6801` mean `.746`，相对 **.866**）；raw 语义（减校准均值）同量级；对照：全 g RTA（\(k=d,\delta=1\)）等价不加边界，条件均值自身可观（C846）仅 `.192/.155`。
  - 边界：held-out 残差泄漏 \(\delta_r\) **.372/.353**（avg .363）；目标残差占比 **.556/.704**；归一化交叉项 \(c_S\) **.237/.161**；能量恒等式误差 <\(10^{-6}\)；私有能量泄漏（诊断）`.537/.258`。
  - 非线性/私有保留：锚空间 \(R^2_{\mathrm{lin}}/.R^2_{\mathrm{nl}}/.R^2_{\mathrm{pr}}/.R^2_{\mathrm{tot}}\) = image **.031/.180/.224/.436**、text **.073/.129/.090/.292**；全空间对照 nl_gain **.120/.078**（锚相对保留 >1），\(\mu^{\mathrm{nl}}\) 能量保留 **.690/.671**，\(\mu^{\mathrm{pr}}\) centered RMS `.135/.109`（C841 算子 C838 留出）。
  - 备选比较（C838 dev）：共同平均协方差 top128 centered `.752/.617` 但泄漏 `.73/.79`（同等语义下边界差）；广义基硬投影 k=96 `.695/.566` 泄漏 `.34/.33`；软 Wiener 权重可进一步压低泄漏但各向异性权重降低检索；模态特异 \(W_{\mathrm{pred}}\) 破坏对齐（C846 §0）；故取**共同正交投影 + 硬预算选秩**，软权重留作后续 DEV 候选。
- **5. 新独立预注册冻结探针（C847；预先冻结脚本/基/阈值，不得事后调门）**：新数据 slice `flickr_train_28000.parquet` rows[22000,22512)（512 图像×5 captions；先校验与本地所有已用 pack 图像路径交集为 0；train split 历史上可能被训练流消费，与 C838/C841/C846 同披露）；冻结教师 p0h_s400，冻结算子 C841，冻结基构造脚本与 `anchor_basis_c841_oof.pt`（记录脚本/算子/基 SHA）。
  - **G0 机制**：512×5 行、维度、有限值、基正交误差 \(\|Q^\top Q-I\|\le10^{-4}\)、\(1\le k\le d\)、\(\delta_{\mathrm{cal}}(k^*)\le.35\)、SHA/路径交集一致。
  - **G1 共享语义（冻结基，centered）**：i2t\(\ge.50\)、t2i\(\ge.40\)、mean\(\ge.50\)、相对 teacher centered mean \(\ge.70\)、margin\(\ge.05\)、centered RMS\(\ge.03\)、dead_dims 0/0。
  - **G2 残差泄漏/交叉项边界**：\(\delta_r\) image/text 均 \(\le.45\)、avg \(\le.45\)；\(c_S\) 均 \(\le.30\)；目标残差占比 image\(\le.75\)/text\(\le.80\)；能量恒等式误差 \(\le10^{-3}\)；私有能量泄漏仅报告不作门。
  - **G3 非线性/私有保留**：固定算子 R²：nl_gain\(\ge.02\)、pr_gain\(\ge.03\)、tot\(\ge.08\)（两模态）；\(\mu^{\mathrm{pr}}\) centered RMS\(\ge.03\)、dead_dims 0/0；锚空间 \(R^2_{\mathrm{nl}}\ge.03\) 且 \(\ge0.5\times\) 全空间 nl_gain、\(R^2_{\mathrm{tot}}\ge.10\)、\(R^2_{\mathrm{pr}}\ge.02\)、\(\mu^{\mathrm{nl}}\) 能量保留 \(\ge.20\)。
  - **裁决**：全过 `pass`，任一失败 `fail`，不修改当前定义在 C847 pack 重试。
- **6. 边界、非声称与实施约束**：
  - 不声称：线性 \(P_S\) 等于条件期望投影；不声称零残差泄漏或零交叉项；不声称 population 可辨识性/条件均值最优；不声称端到端训练收益、反塌缩、decoder/source 健康或 seed 稳健性（本 DEV 只覆盖冻结特征锚；需 PASS 后 opt-in 实现→CPU 单测→GPU 1-step smoke→新预注册 100 步，不得未预注册加长/扩 200）。
  - 算子 K 的容量/岭/有限样本误差使 \(\mu^{\mathrm{nl}}/\mu^{\mathrm{pr}}/r\) 均为估计量而非真条件分量；\(\delta_S\) 是相对 K 估计残差的泄漏，不是总体不可预测信息的精确度量；不同 pack 分布或教师尺度漂移会使 \(\delta_r\)、\(c_S\) 上升（探针门容差已含 margin，但仍为边界）。
  - 小 batch/机器人：损失为逐样本二次项、无 batch 统计/队列；\(B=1,g=1\) 可直接前向反向；TGC/私有窗口均值缓冲需随 checkpoint 持久化并恢复；trace 归一化不依赖样本方差，\(n=1\) 亦良定义；GPU 算子路径只有 \(d\times k\) 投影与读出投影，无特征分解在线计算；三档参数/算力代价近零（不增 encoder/decoder 主干参数，仅读出维度 \(k^*+d\)）；默认关闭 opt-in，未证明前不改默认。
  - **停止方向**：若 C847 G1 失败则停止“公共子空间教师锚”作为共享语义通道；若 G2 失败则停止该预算选秩构造；若 G3 非线性保留失败则停止“共享锚保留非线性可预测成分”的声称并另立非线性通道；若后续 100 步 pilot 破坏输出健康/语义保持/源消费平衡，则停止 BL-TCA 单臂并回到数学修订。
- **7. C847 独立探针执行结果（2026-12-22，train rows[22000,22512) 512×5，基/算子/阈值预注册冻结，无调参）**：G0 PASS（与本地全部带 image_paths 的 pack 交集 0、operator/basis SHA 匹配、basis k*=109、`Q^T Q` 误差 7.15e-7）；G1 PASS（anchor centered i2t/t2i **.6152/.4594**、mean **.5373**、teacher `.6639` 的 **.809**、margin .3601、centered RMS .4097/.4259、dead_dims 0/0）；G2 PASS（leak_resid **.3686/.3484** avg .3585、resid_frac_target .6093/.7330、cross_term **.2093/.1473**、identity_err 5.5e-8/8.2e-8）；G3 PASS（operator R² nl_gain .0967/.0723、pr_gain .2131/.1157、tot .2724/.2081；μ_pr RMS .1269/.1119、dead_dims 0/0；anchor R² nl_gain .1665/.1224、pr_gain .2304/.0973、tot .3666/.2574；nl retention ratio 1.72/1.69；μ_nl 能量保留 .6812/.6600）。裁决 `probe_pass_bltca_anchor`。远程 freeze 教师前向 24.49s（无训练/无 ckpt，清理+lease released），pack SHA `cd5aa0e6…`；只读冻结特征锚证据，尚未实现/未改默认，下一步 opt-in 实现→CPU 单测→GPU 1-step smoke→新预注册 100 步。详见 `experiments/2026-12-22_c847-bltca-shared-anchor-probe/README.md`。
- **8. Opt-in 实现与 C848 GPU smoke（2026-12-22）**：`model/optin/bltca.py` 实现 `BLTCAHead` + `bltca_loss_from_head` + `normalized_channel_mse`；`model/config.py` 新增 `raw_teacher_bltca_weight`（默认 0）、`raw_teacher_bltca_basis`、`raw_teacher_bltca_operator`、`raw_teacher_bltca_private_weight`（默认 1）与四个校准 α（默认 C841 行级校准值：sh_image .4507098794、sh_text .4481216073、pr_image .029894649982、pr_text .0141317965463）；`training/train.py` 暴露对应 CLI 字段；`training/losses.py` 仅在 weight>0 时进入，复用 TGC 的 `rta_target_mean_*` 教师均值 buffer，新增 `bltca.private_mean_*` 持久化私有均值 buffer；固定 basis/算子为模型非持久 buffer（从文件重建，不写 ckpt）；旧 ckpt 缺 bltca 键允许缺失、关闭 bltca 载入 ckpt 时丢弃 `bltca.*`；默认 weight=0 时不创建模块、旧路径逐字不变。
  - **读出参数化（独立通道但共享 Z 的边界）**：共享通道 `shared_readout: d→k*` 跨模态共用同一线性权重，初始化 \(Q_{k^*}^\top\)（在公共教师坐标直接读出，保持两模态公共坐标一致）；私有通道 `private_readout_{image,text}: d→d` 按模态独立、零初始化（初始输出 0、零输出损失约 \(1+\lambda_p\)），均无 bias、无量化。所有读出头可学习且只从 pooled Z 读出；`basis_Q`、固定算子、双通道目标与校准 α 全部 stop-grad。注意 Lean `bltca_dual_channel_separable` 的前提是通道变量/参数独立；本实现中两通道读出入共享同一编码器 Z，因此**端点联合优化仍共享编码器梯度**，该定理不声称一般网络端到端无冲突；需在 pilot 中审计读出头秩/共享梯度/串扰（证据只到冻结标量/线性读出头分离，不越界）。
  - **C848 GPU smoke**：远程 westb4090 RTX 4090 24GB，0.3B p0h_s400，B=1 单微步前向+反向，`k*`=109，basis 正交误差 4.77e-7，operator ready，active=1/valid_rows=1，`raw_teacher_bltca`=2.7507（shared image/text 3.2256/1.1845、private .3187/.7726、cos shared -.0389/.1674、private 0/0），读出头梯度范数 2.906/2.240/2.230，`private_mean_count`=1，TGC count=1，峰值显存 5885.5 MB，forward .676s / fwd+bwd 1.218s，所有检查 PASS。该 smoke 只证明模块接通/有梯度/B=1 可行，不证明训练收益；初始 cos 低是因为 p0h_s400 上 semantic_pool 为新参数随机初始化。下一步新预注册 100 步两臂 pilot（TGC-RTA 对照 vs BL-TCA 替换），不自动加长。
- **9. C849 100 步两臂 pilot（2026-12-22，预注册冻结，单变量 TGC-RTA 对照 vs BL-TCA 替换）→ `pilot_fail_stop_100`**：seed42/B=1/g=4/100 步（各 400 样本），G0 PASS（两臂 100 步无 NaN、TGC buffer count 400 且范数一致、bltca ckpt 6 键/private_mean_count 400/校准 α 匹配）、G1 PASS（dead_dims 0/0、PR 正、norm≤20、source delta>0、bltca active/valid 全程 1、训练日志有限）；训练日志 `raw_teacher_bltca` 3.4247→0.9058（-73.6%）、shared cos image/text -.039→.768/-.043→.757、private cos 0→.839/.568。**G2 FAIL**（相对 ctrl 非劣失败）：val256 raw mean ctrl **.4414**→bltca **.3340**（-10.74pp>5pp 门），centered mean **.4492→.3516**（-9.77pp>5pp 门），绝对阈值/own-other/gap/source balance 均过但不足。**G3 FAIL**（val512 固定 C841 中心/基/算子、固定共享 Q_k^T z 读出 + 私有 2 折 held-out ridge）：shared fixed loss .61445→.69816（**-13.62%**，image +26.3%、text +1.8%），private ridge loss .55467→.58710（**-5.85%**，text +7.7%）；配对 bltca 更低比例 shared image 2.34%、private text 38.09%。结构审计：shared head rank 109/109、相对 Q_k^T 漂移仅 4.34%（Q 子空间重叠 min .99751）→ 退化来自 Z 本身；private heads rank 254 但有效秩仅 18.86/18.04、条件数高，训练私有 loss 下降未转化为 held-out 私有 target 对齐改善。**边界结论**：实验证实 §2.2.277 的警告——两通道共用同一 pooled Z 时，Lean 的独立通道可分离性不覆盖共享 encoder 梯度耦合；去掉全 d TGC-RTA 后仅共享子空间锚 + 私有线性读出头在 100 步内失守语义与 hold-out 目标；不事后调 λ_p/α/读出头/权重、不扩 200、不扩 seed、不换名重试当前定义。详见 `experiments/2026-12-22_c849-bltca-100-pilot/README.md`；下一步须先给新数学/Lean 提案再另立预注册。

## <a id="sec-2.2.287"></a>§2.2.287 核心均值语义残差（CORE-MS，ARCHIVE：C872 100 步预注册 pilot FAIL，关闭；默认关闭）

**状态与授权边界（2026-12-22，已归档）**：`lean-math/LeanMath/InfoTheory/CoreMeanSemanticResidual.lean`（11 条 theorem，单文件 `lake env lean` 与 `lake build LeanMath` PASS、无 `sorry`/`admit`/新公理）保留；opt-in 实现 `semantic_core_residual` 已加入且**默认 False**；独立预注册 C872 100 步两臂 pilot 已执行并裁决 **`pilot_fail_stop_100`**（G0/G1 PASS，G2 source zero-attn 与 G3 固定目标 FAIL）。按预注册停止规则，本方向**关闭**：不调参、不改门、不扩 200 步、不换名重试，不移除现有默认路径；后续若重新研究须有新的数学提案/新证据并另立预注册。本归档不覆盖 C833/C834/C835/C868/C869/C870 的任何结论。

### 0. 动机（C833/C834/C835/C869/C870 证据与当前最大问题）

- 默认 0.3B 配方（C833/C834 连续流 300 步 G2+G3 PASS 后 `raw_teacher_mean_target_center` 默认化）中 `semantic_pool_token=1` + `semantic_pool_stopgrad_non_rta=1` 的实际 Z 构造为：在线 encoder core 输出 `u_i` 后，`s = SAP(frozen tower hidden)` 在 core 之外计算，`Z_i = sg(s) + (u_i - c)`（`c = mean_i u_i`），RTA 只读取 attached `_last_semantic_pool = s`。因此：(i) RTA 语义对齐梯度只进入 SAP 头（约 3.97e5 参数），不经过 encoder core；(ii) 零和残差 `r_i = u_i - c` 对非 RTA 损失完全屏蔽了 core 均值通道 `c`（所有 token 同加常数不改变 `r_i`），`c` 没有任何损失梯度、是闲置通道；(iii) core 自身不产生语义均值，共享主干未被语义对齐端到端训练。
- C835 结构支架消融（100 步）：`native`（去 SAP 分支）raw/centered ≈ `.008` 近随机，`sap_nosg`（去 stop-grad）raw `.094/.148`、centered `.168/.203`，两臂均 FAIL。说明 100 步预算下不能直接移除支架；但当前成功依赖外部支架而非 encoder/decoder 自身训练学出的语义对齐（与 §2.2.268 记录一致）。
- C869 200 步根因诊断（只读）：固定 109/147 硬分块截断 full-g 共享语义（ctrl raw `.625` vs dc `.5625`；ctrl `Q_p` 单独 top1 `.309`、`dc_z+P_Qp(ctrl_z)` 恢复 `.523`）→ **共享语义锚不得被任何固定子空间投影截断**。CORE-MS 因此不改 full-g TGC-RTA 锚、不改 SAP/stop-grad、不改现有损失与门，只在语义均值通道增加一条从 core 均值 `c` 出发的零初始化可学习残差路径。
- C870 单掩码文本探针（修正版，content n=38683）：单 token 细节主要不可由同位置 masked-view 线性预测（`tok_pos_resid` R² `.0618`、cos `.334`），可预测的是位置/全局统计（`pos_prior` R² `.628`）。因此 CORE-MS 不声称学到单 token 细节，只探索完整语义均值通道的端到端梯度路径。

### 1. 候选结构定义（CORE-MS，opt-in，不是默认）

对模态 \(m\in\{i,t\}\)，记在线 encoder core 输出的有效 token 为 \(u_1,\dots,u_L\in\mathbb R^d\)（即当前插入 SAP 之前的 core 输出），定义
\[
c_m:=\frac1L\sum_{i=1}^L u_i,\qquad r_{m,i}:=u_i-c_m,\qquad
s_m:=\mathrm{SAP}_m(\text{frozen tower hidden})\in\mathbb R^d,
\]
并新增每模态零初始化线性映射 \(W_m\in\mathbb R^{d\times d}\)（权重全零初始化，不消耗初始化 RNG）：
\[
s_m^{+}:=s_m+W_m c_m,\qquad
z_{m,i}:=\mathrm{sg}(s_m^{+})+r_{m,i}.
\]
- RTA（TGC-RTA 默认目标）仍读取 attached \(s_m^{+}\)（即替换 `_last_semantic_pool`）；非 RTA 损失只看 `sg(s_m⁺)+r_{m,i}`，与现行 `semantic_pool_stopgrad_non_rta=1` 的 stop-grad 隔离完全同构：不新增对 residual 通道的梯度，也不放开 non-RTA 对语义均值的梯度。
- 所有其它结构、损失、教师、TGC buffer、decoder、门与数据协议保持不变；不新增 token 长度、不改 full-g teacher 目标、不切除任何共享坐标、不引入固定共享/私有分块。
- \(W_m=0\) 时 \(s_m^{+}=s_m\) 且 \(z_{m,i}=\mathrm{sg}(s_m)+r_{m,i}\)，与现行默认逐值一致（相同初始化下 ctrl 严格退化），因此本候选是“保留成功支架 + 新增一条端到端语义梯度路径”的增量结构，而不是替换支架。
- 与已关闭 `frontend_z_bypass`（core 前 hidden 零初始化旁路进 Z，C63 代阴性）的区别：本路径起点是 **core 输出均值通道**（经过 core），终点是语义均值残差而非 residual token，不绕过 core、不替代 SAP、不改变 non-RTA 损失可见内容。

### 2. 有限代数命题（`CoreMeanSemanticResidual.lean`，11 条 theorem）

Lean 形式化对象为有限维实内积空间 \(E\) 上的 token 序列 `u : Fin n → E`、均值 `c`、零和残差 `r`、语义向量 `s`/`g` 与线性映射 `W : E →L[ℝ] E`、二次损失 `rtaLoss wt sm g = wt * ‖sm - g‖^2`：

| 定理 | 内容 |
|---|---|
| `sum_coreResidual_zero` | \(\sum_i r_i=0\) |
| `coreMean_inner_residual_sum_zero` | \(\sum_i\langle c,r_i\rangle=0\) |
| `token_energy_split` | \(\sum_i\|u_i\|^2=n\|c\|^2+\sum_i\|r_i\|^2\)（均值通道与残差通道在 token 和内积下正交、能量可加） |
| `tokenMean_const_add` | 若 \(\sum_i r_i=0\)，则 `tokenMean (m+r) = m` |
| `zTokens_mean` | `tokenMean(zTokens)=s⁺`（Z 的 token 均值仍精确是语义均值通道） |
| `semMean_zero` | \(W=0\Rightarrow s^+=s\) |
| `zTokens_zero_eq_ctrl` | \(W=0\Rightarrow Z\) 与旧 ctrl 构造逐 token 相等 |
| `zTokens_residual_eq_core` | `tokenResidual(Z)=r`（\(W\) 不改变零和残差通道） |
| `rtaLoss_zero_W_indep_c` | \(W=0\Rightarrow\) RTA 损失与 \(c\) 无关（旧结构 core 均值无 RTA 梯度） |
| `rta_loss_expand` | `rtaLoss(s+x,g)=wt*(‖s-g‖²+2⟪s-g,x⟫+‖x‖²)`，x=Wc |
| `exists_W_first_order_pos` | \(s\ne g\land c\ne0\Rightarrow\exists W,\ 0<\langle s-g,Wc\rangle\)（\(W=0\) 处存在一阶下降方向） |

对应梯度（欧氏矩阵微积分，文本说明，不是 Lean 形式化对象）：对 \(L(W)=\frac{w}{d}\|s+Wc-g\|^2\)，有 \(\partial L/\partial W=\frac{2w}{d}(s+Wc-g)c^\top\)、\(\partial L/\partial c=\frac{2w}{d}W^\top(s+Wc-g)\)。在 \(W=0\)：\(\partial L/\partial W=\frac{2w}{d}(s-g)c^\top\)（当 \(s\ne g,c\ne0\) 非零，Lean 以秩一映射给出正内积见证），而 \(\partial L/\partial c=0\)；因此**第一步只更新 \(W\)，\(W\ne0\) 之后 RTA 梯度才经 \(c\) 回传到 core 全部参数**（“一步延迟耦合”）。

### 3. 小 batch、GPU、三档与证明边界（过强/过弱反思）

- **B=1 与三档**：\(c\) 为逐样本 token 均值，\(W_m\) 为共享参数；无 batch 统计、无队列/EMA、无新增跨步状态；B=1/g=1 与 B=1/g=4 同算子，g 只累积梯度。参数量 \(+2d^2\)（d=256 时 +131,072，约 0.3B 的 0.04%）；算力/显存只增加 O(Ld) 均值与一次 d×d 矩阵乘；不改序列长度，GPU 友善，tiny/small/0.3b/1b 同字段切换，支持 ckpt 保存恢复（`W_m` 随模型 state_dict，旧 ckpt 缺失时零初始化并记录）。
- **过强风险（不声称）**：Lean 只证有限维代数恒等式与一阶项存在性；**不**证明 100 步内 \(W\) 学到有效方向、不证明 core 有足够容量/优化速度、不证明 AdamW 权重衰减不压小 \(W\)、不证明语义 top1/反坍缩/健康/source/decoder 消费/seed 稳健性收益或 GPU 性能。\(W=0\) 的“一步延迟”意味着若 \(W\) 更新过小实验可能接近 null，需要审计 \(W\) 与 \(\delta=Wc\) 范数及贡献。
- **过弱风险（不声称）**：本候选只增加端到端梯度路径，不承诺把语义对齐从 SAP 转移到 core；\(s^+=s+Wc\) 的加性分解在 \(s\) 与 \(Wc\) 之间不可辨识，RTA 只约束和 \(s^+\)，没有显式压力让 core 接管语义职责；若要最终去除/退火 SAP 支架，须另立数学/Lean 与预注册，不在本节范围。
- **与 C835/C869 的边界**：不改 stop-grad 隔离（C835 证明去掉会失败），不替换全 d TGC-RTA（C869 证明截断会失败），不引入固定基/离线 operator；仅复用目前的“闲置” core 均值通道 \(c\)。

### 4. 门禁与实现状态（2026-12-22 opt-in 已实现，默认关）

1. **独立冻结特征探针（零训练，必要非充分）**：固定 ckpt（如 `p0h_s400` 或 C869 `ctrl_s200`）与独立校准/评估划分，导出逐样本 `(s, c, g̃)`（TGC 目标口径），OOF ridge（图像分组 5 折×5 rotations）从 \(c\) 预测残差 \(g̃-s\)，报告 held-out R²/cos/RMS、残差能量可解释比例、`c` 与 `s` 相关及 dead_dims；若残差不可线性预测（R²≤0）则停止候选进入训练，不调阈值/换划分重试。
2. **opt-in 实现（默认关闭）**：新增开关（默认 0 走旧路径逐位不变）、`W_m` 零初始化不消耗 RNG、旧 ckpt 缺键零初始化与显式迁移；CPU `tiny` B=1/g=1 与 g=4 前反有限、W=0 时与 ctrl 输出逐值一致、W≠0 时 `W` 梯度非零且一步更新后 core 参数经 `c` 的语义梯度非零、保存/恢复一致。
3. **B=1 GPU 1-step smoke**：检查 `W` 形状/梯度/范数、`δ=Wc` 有限、显存/延迟增量、ckpt 键审计。
4. **独立预注册 100 步两臂 pilot**：ctrl = 现行 TGC-RTA 不变 vs cms = +CORE-MS（B=1/g=4/seed42/同 init/同数据/同门），除沿用 G0–G3 严格门（含语义 raw/centered 非劣、source、健康/反坍缩、固定目标）外，新增审计：W=0 初始化等价、`‖W‖`/`‖δ‖` 轨迹、`cos(δ, s-g̃)`、RTA 损失中 SAP 与 core 项分解、core 语义路径梯度范数非零；全门通过才可另立独立 200 步扩展，任何 FAIL 按预注册停在 100 步、不调参/不扩步/不换名，也不改写默认。

**实现状态（2026-12-22，opt-in 默认关）**：新增 `semantic_core_residual`（默认 False，需 `semantic_pool_token=True` 且 `semantic_pool_stopgrad_non_rta=True`；与 BSP 分块双头互斥），每模态零初始化 `nn.Linear(dim, dim, bias=False)` 作为 `W_m`，旧 ckpt 缺键零初始化、target/anchor 不携带 `W_m`；`W_m` 与 `semantic_pool` 同用 `semantic_pool_lr_scale` 组；只记录 `semantic_core_residual_{w_norm,delta_norm,base_norm,cos_delta_teacher_resid}_{image,text}` 诊断，不改默认路径。CPU 全量 `tests`: 282 passed（含 W=0 逐值退化、残差不变、W=0 时 RTA 对 core 一阶梯度为 0 且对 W 非零、非 RTA 不反传 W、W≠0 时 core/W 梯度非零、文本 valid 均值不变、配置互斥/迁移/CLI 测试）；Lean 11 定理单文件与 `lake build LeanMath` 通过（无 sorry/admit/新公理）。独立预注册见 `experiments/2026-12-22_c872-corems-two-arm-pilot/`（先 smoke 后 pilot）。

**C872 独立预注册 100 步两臂 pilot（2026-12-22，已执行）→ `pilot_fail_stop_100`**：ctrl=`semantic_core_residual=0`，corems=`1`（B=1/g=4/seed42/p0h_s400/同数据/同 TGC-RTA+SAP 配方）。冻结前 Lean 11 定理与 CPU `tests` 282 passed；GPU 1-step smoke 两臂 PASS（attempt 1 曾因 losses 诊断读取被 masked forward 覆盖的 `_last_semantic_pool_base` 失败，修复为与 `_sem_pool_i` 同步捕获 base 后重冻并重跑：ctrl 12/12、corems 21/21）。100 步结果：G0 PASS（两臂 100 步有限；ctrl 无 corems state/日志；corems state 恰为两个 `semantic_core_residual.weight`、2 键/131072 参数、target/anchor 无键；step1 W/delta=0；step100 W norm 2.476/2.744、delta norm 3.851/2.835、base norm 9.524/8.255、cos(delta,teacher resid) .263/.096；raw_teacher_mean_mse ctrl .250/.329 vs corems .248/.351）；G1 PASS（features finite、dead_dims 0/0、PR 正、norm≤20、source delta>0、grad_norm 100 步有限）；G2 val256 raw mean `.4219→.4297`（+0.78pp）、centered `.4570→.4727`（+1.56pp）均非劣且 top1 略升，但 source zeroattn−own `+.05259→−.01182` FAIL（own−other delta `.01680→.01671` 保留）；G3 固定目标 val512 shared mean `.11912→.12686`（+6.50%>1.00×，text +9.14%>1.05×）、private mean `.13723→.15264`（+11.23%>1.05×，image +12.12%/text +10.47% 均>1.10×）FAIL。结论：core 均值端到端注入在 100 步内使语义 top1 小升但破坏固定目标与 source 校准，未通过预注册非劣门；按规则停止/归档，不调参扩 200；`semantic_core_residual` 保持默认关。详见 `experiments/2026-12-22_c872-corems-two-arm-pilot/report.md` 与 `raw/verdict.json`。

**探索性预探针（非门禁；2026-12-22，23:43 修正后本机只读分析）**：在远端冻结 ckpt（C749 step600 seed44：`semantic_pool_token=1`、`semantic_pool_stopgrad_non_rta=1`、`z_output_center=1`、raw RTA 目标）上导出 `c = mean valid core tokens`、`s = SAP`、`g = LN(pool @ Rᵀ)`（按 `teacher_global_token_seed=20261211` 重建；val1024 验证 `cos(s,g)=.934/.925` 与 C749 训练日志 late cos .948/.934 同量级）。**修正记录**：首版导出脚本（`.trae/corems_probe/corems_export.py`）在 image/text 共享同一 core 模块时，两侧 forward hook 互相覆盖，`image_core_mean` 实际读到 text core 输出均值（旧 image 数字作废）；已改为单一共享 core hook 按调用顺序分别捕获（`corems_export_fixed_core.py`），重新导出 `feats_c749_val1024_corefix.pt`（验证 image/text core 原始配对 cos=-0.105、`cos(s,c)=.047/-.012`）。在 `val1024`（`rows=1024, skip=0, seed=123`）上做 OOF ridge（5 folds×5 rotations，lam sweep .1/.3/1/3，shuffled-c 对照）：
- image：`c→Y`（`Y=g−s`，RTA 残差）R² `.069–.088`、cos `.371–.393`；`s→Y` R² `.116–.151`；`[s,c]→Y` R² `.128–.161`（lam=1 时 s `.142` → `[s,c]` `.161`，+`.019`）；shuffle-c 对照 R² `<0`；
- text：`c→Y` R² `.067–.095`、cos `.365–.408`；`s→Y` R² `.115–.187`；`[s,c]→Y` R² `.141–.203`（lam=0.1 时 s `.187`→`[s,c]` `.203` +`.016`；lam=0.3 `.175→.193` +`.018`）；shuffle-c 对照 R² `<0`；
- 直接读出 `g←c` OOF R² `.353–.415`（image）、`.292–.382`（text），cos `.853–.869/.771–.804`；`g←s` R² `.632–.733/.660–.780`；`g←[s,c]` 仅比 s 高约 +`.002–.018` R²；跨模态居中检索（OOF 读出）：teacher g `.643/.671`、student s `.539/.584`、OOF `s` 读出 `.542/.572`（lam .1）、`c` 读出仅 `.117/.131`（lam .1），`[s,c]` 读出 `.556/.574`（相对 s +1.4pp/+0.2pp）。
- **判定与边界**：core 均值 `c` 本身含线性可读的 teacher 语义信息（`g←c` R² .35–.42）且残差可线性预测 R² 约 7–10%（两模态均非零、显著高于 shuffled 对照），但相对 `s` 的残差增量仅 +.016–.019 R²，且 `c` 单独读出的判别性跨模态检索仅 ~.12；综合判定为**弱阳性**（残差 R² 约 7–10% 且两模态均显著高于 shuffled 对照）；按 §4 停止规则（残差不可线性预测 R²≤0 才停止）未触发停止，故作为锚定式低风险增量进入 opt-in 实现与独立 100 步 C872 预注册；预期效应量小，不承诺 100 步内通过或带来语义收益，若 FAIL 按预注册停在 100 步且不调参。本探针不等价于 G0–G3 门禁，只检验固定 ckpt 上线性 `W c` 的泛化可预测性，不等于端到端训练演化、core 容量或语义收益；C749 为旧配方（`z_output_center=1`、raw 目标）且 OOF 样本 n=1024 对 256 维线性映射的统计功效有限，不能外推为“核心均值无信息”或“CORE-MS 证伪”。结果与脚本存 `.trae/corems_probe/`（本地记录，不进 Git）。

**变更记录（2026-12-22）**：新增 §2.2.287 CORE-MS DEV 提案与 `CoreMeanSemanticResidual.lean`（11 条 theorem，Lean PASS，无 sorry/admit/新公理）；完成冻结特征探针、opt-in 实现（默认关）与 CPU 282 passed；C872 预注册 100 步两臂 pilot 裁决 `pilot_fail_stop_100`（G0/G1 PASS、G2 source zeroattn FAIL、G3 固定目标 FAIL）；按预注册停止并迁入 `math/archive.md`，默认不变。

## <a id="sec-2.2.288"></a>§2.2.288 语义池化查询—头学习率解耦（QLR-SAP，ARCHIVE：C874 100 步预注册 pilot `pilot_fail_stop_100`；数学+Lean 5 条通过；opt-in 默认关、CPU 283 passed）

> 状态（2026-12-23）：数学推导、5 条有限代数 Lean 定理、冻结特征代理筛选、opt-in 实现/CPU 不变量、pre-pilot screen（C874，16/16 PASS）与 GPU smoke（两臂 26/26 PASS）+ 独立预注册 100 步两臂 pilot（C874）均已完成。C874 预注册裁决 **`pilot_fail_stop_100`**：G0 22/22、G1 14/14、G3 8/8 PASS，G2 23/24 仅 `qlr_s100_zeroattn_noninferior_0.02` FAIL（source zeroattn delta `.06664→.03668`，仍为正但低于 ctrl−0.02=.04664）；RTA fit cos/MSE、val256 centered、固定目标 shared/private 均改善，但按冻结门禁停止，不扩 200/不调参/不扩 seed/不改门/不换名重试。本节迁入 archive；默认路径与默认数值不变（`semantic_pool_query_lr_scale=0.0` 关闭）。本地实验目录 `experiments/2026-12-23_c874-qlr-sap-screen/`、`experiments/2026-12-23_c874-qlr-sap-100-pilot/`（不入 GIT）。

### 1. 出发点：成功经验与当前最大问题

**已成功且稳定的默认支架**（C833 seed42 / C834 seed44 连续流 300 步 G2+G3 PASS；C873 ctrl 200 步 G0/G1/G2 PASS）：TGC-RTA（`raw_teacher_mean_weight=1`、`raw_teacher_mean_target_center=1`、window200、`teacher_global_token=1`）直接读取 attached 语义池化 token `s`，非 RTA 损失只看到 `sg(s)`，`Z_i = sg(s) + r_i`，`r_i` 为零和残差；decoder 使用余弦 qk/门控/`bound_out_unit`。该支架把“语义均值通道”和“per-token 内容/源消费”隔开，避免 per-token 损失通过共同模污染语义均值（C835 的 `native` 与 `sap_nosg` 失败均说明 stop-grad 隔离必要）。

**当前最大问题**：

1. 语义通道 `s` 对冻结教师目标 `g` 的拟合仍明显未饱和：C833 A1 在 300 步的 centered RTA cos 仅 `.791/.778`、MSE `.155/.261`；固定目标探针 shared cos 约 `.74`。同时，近几轮所有“改对齐目标/加通道/事后校准”尝试（PGCT/OBDC/E-OBDC/CD-NRD/BSP/CAS/DC-BSP+OGC/CORE-MS/RTA-SP-CDNRD）要么在 100 步即失败，要么 100 步 PASS 后在 200 步出现 shared 固定目标或 raw 语义退化；继续给目标加分解/估计器很可能新增方差而非信号（见 §2.2.281 与 §2.2.287）。
2. 完整目标（Architecture §2.3：跨模态可预测部分对齐、同模态可预测部分保留、不可预测不写入 Z）仍缺少训练层面的统一实现；但本节的定位不是再改目标，而是先处理**稳定支架自身的可验证优化瓶颈**：SAP 只由 RTA 梯度训练、输入是冻结塔 hidden；其单查询注意力 `q` 与线性 head `W` 共用同一学习率，而查询的 logit 演化显著偏慢（C833/C873 日志 300 步 `qnorm` 仅约 `2.8–3.7`，而从初始化 `‖q‖=1` 到 logit 标准差 ~O(1) 需要 `‖q‖≈√D/σ_x≈15.6`；见下文）。
3. 用平方损失对齐完整教师目标在总体上是一个 proper scoring rule：若 `g` 是固定教师特征、`s` 是可训练预测，则总体最小化 `E‖s-g‖²` 的驻点满足一阶条件 `s=E[g|输入]`（对确定性教师即 `g` 本身；若按另一模态条件化则给出跨模态条件均值），不可预测残差只以零均值噪声进入有限步梯度，不产生估计偏差。因此，在**不动目标、不动 Z 构造、不破坏 stop-grad 隔离**的前提下，修复语义池化的拟合/优化瓶颈与完整目标不冲突，且风险显著低于再加一层 target 分解。

### 2. 机制与推导：查询—头梯度尺度失配

设 SAP 输入冻结 token hidden `x_j ∈ ℝ^D`（`j=1..L`，`D=tower_dim=768`），查询 `q ∈ ℝ^D`，logit 与注意力权重为

\[
z_j = \frac{\langle q, x_j\rangle}{\sqrt D},\qquad
a_j=\frac{e^{z_j}}{\sum_k e^{z_k}},\qquad
p=\sum_j a_j x_j,\qquad
s = W p + b,\quad W\in\mathbb R^{d\times D}.
\]

TGC-RTA 目标记为 `g̃ = g - μ_run`（窗口 200），损失 `L = (1/(2d))‖s-g̃‖²`（与 `raw_teacher_mean` 一致；对查询/头分别求导）。由于 `p` 是 token 的凸组合，

\[
\frac{\partial a_j}{\partial q}
 = \frac{a_j}{\sqrt D}(x_j-p),
\qquad
\nabla_q L = \frac{1}{d\sqrt D}\sum_j a_j\,\langle W^\top(s-\tilde g),x_j\rangle\,(x_j-p),
\]

而 head 梯度为

\[
\nabla_W L = \frac{1}{d}(s-\tilde g)p^\top .
\]

关键事实：

- 查询梯度落在**中心化 token 张成空间**内，并带 `1/√D` 因子；当注意力近均匀时 `(x_j-p)` 的协方差约等于 token 经验协方差，查询有效梯度尺度约为 head 梯度的 `O(‖x‖/(√D‖p‖))`。
- 记 token 每坐标标准差为 `σ_x`（本仓库冻结 SigLIP2 视觉/文本 hidden 实测约 `1.7–1.8`），则对 `‖q‖=1`，logit 标准差约为
  `σ_x/(√D) ≈ 1.77/27.7 ≈ 0.064`；`z_j` 的实测范围仅约 `[-0.12,0.15]`，softmax 权重接近均匀（`max a_j` 很小）。查询在 300 步后 `‖q‖≈3.3–3.7` 时 logit 标准差仍仅约 `0.21–0.24`，注意力仍非常软。
- Adam/AdamW 的每坐标步长约由 `lr` 决定；查询参数要在 100–300 步内进入选择性区域，提高查询学习率比提高 head 学习率更直接。若把 head 学习率也同步提高，会放大输出层方差并破坏已有拟合（本地代理 `h5x` 明显退化），因此需要**查询与 head 解耦**：保持 head/SAP 其他参数 `lr = base_lr × semantic_pool_lr_scale`，只把 query 参数放入独立组 `lr = base_lr × semantic_pool_query_lr_scale`。

### 3. 数学命题（Lean 5 条；`lean-math/LeanMath/Encoder/SemanticPoolQueryLR.lean`）

Lean 文件只证明有限、确定性代数边界，不形式化随机初始化分布、Adam 真实更新、梯度范数或泛化：

1. `softmaxAttnWeight_eq_inv_sum_shift`：`w_i = 1/Σ_j exp(s_j - s_i)`（平移不变写法，是温度比较的基础）。
2. `softmaxAttnWeight_scale_max_mono`：若 `m` 是 logit 最大者且 `β ≥ 1`，则 `w_m(s) ≤ w_m(β·s)`；即升高温度只会使最大权重不降，严格单调需要非平凡 spread（本命题只给非严格上界，避免过强表述）。
3. `softmaxAttnWeight_max_le_of_spread`：若 `s_m - s_j ≤ δ` 对所有 `j`，则 `w_m ≤ 1/(1+(n-1)e^{-δ})`；结合当前 `‖q‖` 可给出“近均匀”定量上界。注意这是上界，不证明注意力越尖越好或泛化单调。
4. `softmaxAttnWeight_eq_inv_card_of_const`：所有 logit 相等时 `w_i=1/n`（退化均匀；与既有 §2.2.229 `sap_attention_uniform_if_query_orthogonal` 一致）。
5. `logit_drift_bound_of_coord_step`：若每坐标 query 总漂移 `|q_T,i-q_0,i| ≤ Tη`，且每坐标 `|x_i| ≤ M`，则未缩放内积漂移 `|⟨q_T-q_0,x⟩| ≤ D·T·η·M`；说明在其余条件不变时，查询学习率加倍只线性放大可达 logit 漂移，不改变目标/几何。

未形式化（诚实边界）：真实 Adam 坐标步长是否恒 `≤ lr_q`（weight decay、amsgrad、梯度裁剪会修正）、`D·T·η·M` 界很松（仅方向性）、token 特征跨样本分布、SAP 查询越尖是否导致对 400 样本过拟合、以及任何 GPU 端到端收益。P2/P3 只是温度—集中关系，不声称“越集中越好”。

### 4. 冻结特征本地代理（必要非充分筛选）

数据：`/tmp/probe_feats256.pt`（512 条验证样本的冻结 SigLIP2 视觉/文本 hidden 与教师 pooler 输出：`VI[512,256,768]`、`TT[512,64,768]`、`PI/PT`）。目标 `g = LN(P @ Rᵀ)`，`R` 为 seed `20261211` 的正交 QR 投影（`768→256`、`×√3`）；训练/验证按 `seed%2` 固定划分 400/112；按训练管道设置 TGC running-mean（window 200，每 microbatch 更新一次，loss 用更新前 buffer）、每 optimizer step 4 个 microbatch（等价 `B=1,g=4`）、AdamW 无 weight decay、head/其余 SAP 参数 `lr=2e-3`（对应真实 `base_lr=2e-4 × semantic_pool_lr_scale=10`）。评估在验证集上对预测与目标都做同一验证集中心化后报告 MSE / cos / centered retrieval top1（`i2t/t2i` 平均）。5 个 seed（0..4）结果如下（均值；标准差从略）：

| 设置（head lr / query lr） | 100 步 MSE / cos / ctr | 300 步 MSE / cos / ctr | 600 步 MSE / cos / ctr | 300 步 qnorm |
|---|---:|---:|---:|---:|
| base（2e-3 / 2e-3） | .2583 / .6961 / .594 | .1963 / .7798 / .696 | .1728 / .8092 / .723 | 3.26 |
| q2×（2e-3 / 4e-3） | .2535 / .7011 / .591 | .1849 / .7925 / .716 | .1563 / .8269 / .746 | 5.15 |
| **q5×（2e-3 / 1e-2）** | **.2482 / .7082 / .591** | **.1696 / .8096 / .751** | **.1451 / .8400 / .769** | **8.06** |
| q10×（2e-3 / 2e-2） | .2471 / .7106 / .592 | .1636 / .8178 / .754 | .1459 / .8414 / .767 | 10.15 |

对照（300 步，5 seed 均值）：`both2x`（q与head都 4e-3）`.1920/.7856/.696`；`both5x`（都 1e-2）`.2034/.7775/.691`；`h5x`（head 1e-2、q 保持2e-3）`.3135/.6897/.560`；`q5x_h2x`（q 1e-2、head 4e-3）`.1771/.8029/.728`。`q5x` 在 300/600 步一致改善 fit 与 centered retrieval 而不损害 100 步；单独提高 head 或同步提高全体 SAP lr 均变差。代理的 base `qnorm=3.26@300` 与真实日志 `2.8–3.7` 吻合，说明代理至少捕获了 SAP 的查询优化动力学；但代理不含 encoder core/decoder/反塌缩/源 CE 交互，**不能替代端到端 pilot**。

### 5. 实现与预注册计划（默认关闭，待冻结）

- 新增 opt-in 字段 `semantic_pool_query_lr_scale`（默认 `0.0`：关闭，完全沿用旧分组/旧路径；`>0`：把 `semantic_pool` 中名字以 `query` 开头的可训练参数从原组拆到 `semantic_pool_query` 组，`lr=base_lr×semantic_pool_query_lr_scale`，其余 head/`semantic_core_residual` 参数仍在 `semantic_pool` 组使用 `semantic_pool_lr_scale`）。不改变参数量/state_dict/前向/损失/Z 构造/stop-grad，旧 checkpoint 可无缝加载。
- 候选臂（仅作计划，不在此文预注册数值门）：`ctrl` = 当前 TGC-RTA+SAP+stopgrad 配方；`qlr` = 仅加 `semantic_pool_query_lr_scale=50.0`（即 query lr `1e-2`，head 仍 `2e-3`），B=1/g=4/seed42、从 `p0h_s400.pt` 独立起跑；先按 §4.8 完成定理/CPU/代理 `pre_pilot_screen`，再做 100 步 GPU smoke 与独立预注册 100 步两臂 pilot；G0 必须审计 query/head 实际 lr 与分组、状态字段与默认路径不变；G1 健康；G2/G3 保留现有严格非劣与停止规则，不因本机制放宽门。只有 100 步 PASS 才另立 200 步独立扩展，不调参、不扩 seed、不换名重试。
- 需要重点观察：query/head 的优化轨迹与注意力熵（是否按预期进入选择性区域）、RTA centered MSE/cos 与 val256 raw/centered、固定目标 shared/private、source other−own/zeroattn、dead_dims/PR/feat norm、natural CE、以及是否出现验证集过拟合（更高 query lr 使注意力更尖可能过拟合 400 样本）。

### 6. 证明边界与反思（过强/过弱）

- **过强风险**：本地代理 `q5x` 的 300/600 步提升是冻结教师拟合口径；端到端中 SAP 与 decoder/源消费/反塌缩通过共享 Z 交互，query 变尖可能改变 attention 对语义 token 的选择，进而改变 shared 固定目标与 source zeroattn；不能用代理结果宣称端到端语义/固定目标必过。也没有证明 `q5x` 是最优倍率（`q10x` 在 300 步 fit 略好、600 步接近平台），`50.0` 只是冻结特征代理上简单未饱和的选择，不得在 pilot 后事后调倍率。
- **过弱风险**：本节只覆盖查询优化的一个尺度瓶颈；即使 pilot PASS，也只说明在相同步数内 SAP 拟合更好，不解决完整目标的同模态可预测保留/不可预测排除，也不解决 encoder core 的语义梯度问题；完整目标仍需后续独立数学提案。Lean 的 P2/P3 仅为温度单调/集中上界，不能推出检索或泛化提升；P5 的漂移界很松，只用于说明“不改参数化时提高 query lr 线性增加可达 logit 漂移”。
- **不重开已关闭方向**：不把 QLR 解释为 CORE-MS/DC-BSP/CD-NRD 的目标/通道改造；目标仍为完整 `g̃`，Z 仍为 `sg(s)+r`，stop-grad 不变，不引入任何固定基/算子/私有块/辅助预测器；若 pilot 失败按预注册停止并归档，不调 head lr/倍率/门重试。

### 7. 本轮实现/测试/筛选记录（2026-12-23）

- 代码：`model/optin/config.py` 新增 `semantic_pool_query_lr_scale: float = 0.0`；`model/config.py` 非负有限校验并要求 `semantic_pool_token=True`（0 关闭不要求）；`training/train.py::make_optimizer` 仅在 `q_scale>0` 时把 `query*` 参数从原组拆到 `semantic_pool_query` 组（`lr=base_lr×q_scale`），head/`semantic_core_residual` 留在 `semantic_pool` 组；`training/optin/cli.py` 增加 `--semantic-pool-query-lr-scale` 并接线；不改前向/损失/参数量/state_dict/Z 构造。
- 测试：新增 `tests/test_memory_and_losses.py::test_qlr_sap_config_migration_validation_cli_and_lr_groups`（默认 0、旧 ckpt 迁移、负值/无池化校验、CLI 转发、q_scale=50 分组 lr `1e-2` 与 head `2e-3`/q_scale=0 无新组）；全量 `.venv/bin/python -m pytest -q`：**283 passed, 10 warnings, 27 subtests passed**。
- Lean：`lean-math/LeanMath/Encoder/SemanticPoolQueryLR.lean` 已加入 `LeanMath.lean` 并 `lake build` 通过；5 条定理无 `sorry`/`admit`/新公理（只形式化温度单调/集中上界、常数均匀、query 步长→内积漂移上界；其余边界见 §3/§6）。
- Pre-pilot screen：`experiments/2026-12-23_c874-qlr-sap-screen/pre_pilot_screen.json`（sha256 `33ca9aef…`）+ `raw/diagnostics.json`（sha256 `02ef16d7…`）+ `raw/screen_report.json`：16/16 PASS，`pilot_decision=screen_pass_proceed_to_smoke_then_pilot`；仅证明冻结特征代理与实现审计达到预冻结阈值，不是 GPU/端到端证据。
- C874 GPU 1-step smoke（westb4090，§4.8）：两臂 26/26 PASS；实际 optimizer 分组审计 ctrl 无 `semantic_pool_query`（query+head 均在 `semantic_pool` lr=0.002），qlr `semantic_pool_query` 仅 query lr=0.01、`semantic_pool` 仅 head lr=0.002；参数总数/状态结构一致、query/head 梯度有限正、4 micro 后 `rta_target_mean_count=4`、无 optimizer update。
- C874 预注册 100 步两臂 pilot（`experiments/2026-12-23_c874-qlr-sap-100-pilot/`，冻结 `design_lock.json`/`preregistration_smoke.json`/`preregistration.json`，本地仅存）：裁决 **`pilot_fail_stop_100`**；G0 22/22、G1 14/14、G2 23/24（仅 `qlr_s100_zeroattn_noninferior_0.02` FAIL）、G3 8/8；不扩 200、不调参/扩 seed/改门/换名重试；按规则迁入 `math/archive.md`。

### 8. C874 独立 100 步两臂 pilot 结果与关闭结论（2026-12-23）

- 配方：`ctrl_s100` = 旧 SAP 分组（query/head lr=2e-3）；`qlr_s100` = 仅 `semantic_pool_query_lr_scale=50.0`（query lr=1e-2，head 仍 2e-3）；B=1/g=4/seed42/100 步/schedule300，从 `p0h_s400.pt` 独立起跑；目标、Z、stop-grad、参数量、state_dict 均与 ctrl 相同。
- 处理审计：query norm image `2.2643→5.5024`（2.43×）、text `2.4035→4.4540`（1.85×）；head norm image `10.7399→11.1547`、text `12.2676→12.6564`；query/head 梯度有限正；smoke 已证实际 optimizer group lr/成员。
- RTA fit（step81–100 均值）：cos image `.62441→.65697`、text `.66085→.66413`、两模态均值 `.64263→.66055`（+0.01792，过 +0.004 门）；MSE image `.27667→.23946`、text `.34298→.34064`、两模态均值 `.30983→.29005`（−0.01978，过 ≤ ctrl 门）。
- val256：raw mean `.4297→.4277`（−0.20pp，过 5pp 非劣；i2t `.4297→.4023`、t2i `.4297→.4531`），centered mean `.4492→.4629`（+1.37pp）；own−other raw `.27595→.30010`、centered `.30589→.32437`；mean_gap `.01953→.03516≤.15`。
- source：own CE `6.09494→6.09343`；other−own delta `.018088→.017512`（>0 且 ≥ctrl−.02 通过）；**zeroattn−own delta `.066644→.036675`**（仍 >0，但门槛要求 ≥ctrl−.02=.046644，差 −.009969 → **G2 唯一 FAIL**）。
- 健康/反塌缩：val feats finite、dead_dims 0/0、PR image `26.87→21.49`/text `18.14→17.62`、norm per sample image `8.85→7.31`/text `8.53→8.50`（≤20）；grad_norm 100 步有限正；均 PASS。
- 固定目标 val512：shared mean `.120107→.110895`（−7.67%，≤1.00× PASS；image −15.70%、text +0.15% 各≤1.05× PASS）；private mean `.139414→.113100`（−18.88%，≤1.05× PASS；image −40.16%、text −0.06% 各≤1.10× PASS）。
- 结论：预注册裁决 **`pilot_fail_stop_100`**（非 `pilot_pass_continue_200`）；尽管拟合、centered 与固定目标显著改善，source zeroattn 非劣门按冻结规则否决。按规则停止/归档，不扩 200、不调参、不扩 seed、不改门、不换名重试；默认行为不变（opt-in 默认 0 关闭）。边界：单 seed 100 步筛选；冻结特征代理不含 decoder/source/共享 Z 交互，故未预见 zeroattn 缺口；下一步需新独立数学提案解释并处理“语义拟合加速 vs decoder 源消费”耦合，不得复用本定义调参重试。远端 ckpt/临时目录已清理，租约 L0960 已释放。


## <a id="sec-2.2.289"></a>§2.2.289 读者源残差注意力（Reader Source Residual Attention, RSRA，ARCHIVE：C875 100 步 pilot `pilot_pass_continue_200`；C876 独立 200 步扩展 `extension_fail_stop_200`（唯一 G2 `rsrc_s200_zeroattn_pos` FAIL）；关闭，默认关闭）

> 状态（2026-12-23，ARCHIVE）：数学推导 + Lean 9 条有限代数/内积定理通过（`LeanMath/Encoder/ReaderSourceResidual.lean`，无 sorry/admit）；opt-in 已实现（`reader_source_residual` 默认 `False`，关闭逐位不变；无新参数/state 键）；CPU 全套 `284 passed, 10 warnings, 27 subtests passed`；C875 screen 22/22、smoke 两臂 31/31 PASS；C875 独立 100 步两臂 pilot `pilot_pass_continue_200`（67/67 全 PASS：fit cos +0.00749、val256 raw +1.17pp/centered +1.95pp、source own CE −0.0937、fixed shared −6.25%/private −1.99%）；**C876 独立 200 步扩展 `extension_fail_stop_200`：G0 23/23、G1 14/14、G3 8/8 PASS，唯一 G2 `rsrc_s200_zeroattn_pos` FAIL（rsrc zeroattn−own delta `−0.05286` <0），按预注册停止、不扩 300/不调参/不改门/不换名重试；关闭归档，默认仍关闭。**

### 1. 成功经验与当前最大问题

- 稳定默认支架（历史 G2/G3 PASS）：TGC-RTA（`raw_teacher_mean_weight=1.0`、`raw_teacher_mean_target_center=1`、window=200、`teacher_global_token=1`、seed=20261211）+ SAP（`semantic_pool_token=1`、`semantic_pool_lr_scale=10.0`、`semantic_pool_stopgrad_non_rta=1`）+ decoder source cross-attn（cosine qk、gate=0.2041241452319315、`bound_out_unit=1`）+ `z_output_center=0`；C833/C834 300 步 G2+G3 PASS。
- 上一轮 §2.2.288 QLR-SAP（C874）按预注册裁 `pilot_fail_stop_100`：G0/G1/G3 PASS，G2 仅 `qlr_s100_zeroattn_noninferior_0.02` FAIL；但处理生效（query norm image 2.43×、text 1.85×），RTA fit cos `.6426→.6606`、MSE `.3098→.2901`，val256 centered `.4492→.4629`，fixed shared/private `−7.67%/−18.88%` 均改善；唯一失败是 source zeroattn delta `.06664→.03668`（仍正，门槛 ≥`.04664`）。这暴露出当前最大问题：**语义均值 s 变好会同时改善 decoder 直连源路径，使 reader 注意力 `_attend` 的边际 CE 贡献下降；语义拟合收益与 reader 源消费度量耦合。**
- 已关闭方向不得重开：C364b `cross_text_source_view=centered` 是把**所有**源视图（含 decoder 源与 CE 源）一起去均值后训练裸 CE，导致模型放弃源（`zero_ce` 反而低、own−other delta 高但整体源使用崩塌）；§2.2.287 CORE-MS 与 §2.2.288 QLR-SAP 当前定义均已关闭。RSRA 新在：只在 reader 的 K/V 注意力内部残差化源，**decoder 直连源与 CE 源保持完整 Z（含语义均值 s）不变**；语义对齐目标、Z 构造、SAP、stop-grad、参数与 state_dict 全部不变。

### 2. 机制定义（唯一变量）

当前共同表示 `Z_i = sg(s) + r_i`，其中 `s = SAP(tower_feat)` 为逐样本语义均值，`r_i` 为有效 token 上的零和残差（`∑_{i∈valid} r_i = 0`，`mean_valid(r)=0`）。默认 `CrossModalReader._attend(q, source, source_valid)` 的 K/V 直接读取完整 `source`（`Z` token）；在 `reader_source_residual=True` 时仅在此处对有效源 token 去均值：

\[
m = \frac{1}{|V|}\sum_{j\in V} X_j,\qquad
\tilde X_j = X_j - m \quad (j\in V),
\]

再把 `\tilde X` 送入 `qkv` 的 K/V 投影；无效位置仍按原 `source_valid` 掩码排除；`source_valid=None` 视为全有效；`|V|=0` 时 `m=0` 且 `has_source=0` 输出零。**唯一改动**是 `model/representation.py::CrossModalReader._attend` + 配置/CLI 接线（默认关闭）；`model/encoder.py`（SAP、Z 构造、stop-grad）、`training/losses.py`（reader/decoder 源选择、CE 源、目标）均不引用该字段。

### 3. 数学推导与边界

设有限源 token `X_j = m + r_j`（`j∈V`，|V|=n），Q/K 线性投影为 `W_k`（含偏置常量项），V/out 复合线性映射为 `T`。

1. **注意力权重对源均值平移不变**：`k_j ∝ W_k(m+r_j)`。对任意 query q，`q·k_j = q·W_k r_j + q·W_k m`；第二项与 j 无关，softmax 权重只依赖 `q·W_k r_j`，故去掉 m 不改变权重 `a_j`（仅影响 value 内容）。Lean：`dot_add_const` + `softmaxAttnWeight_add_const` + `readerLogits_add_const_invariant`。
2. **消息分解**：`Σ_j a_j X_j = (Σ_j a_j) m + Σ_j a_j r_j`。当 `Σ a_j = 1`，`T(Σ_j a_j X_j) = T(m) + T(Σ_j a_j r_j)`；去均值后 reader 消息精确等于 `T(Σ_j a_j r_j)`，即只移除**与 query 和注意力权重无关**的源均值消息 `T(m)`，保留全部权重加权的零和残差消息。Lean：`weighted_centered_message_decomp` + `attention_message_mean_removed`。
3. **零和与能量正交分解**：去均值残差满足 `Σ_j r_j=0`、`mean(r)=0`（Lean：`readerResidual_sum_zero`、`readerMean_residual_zero`）；源平移 `X_j ↦ X_j+c` 时残差逐 token 不变（`tokenResidual_add_const`）；总能量分解 `Σ||X_j||² = n||m||² + Σ||r_j||²`（`reader_energy_split`，复用 `CoreMeanSemanticResidual.token_energy_split`）。
4. **与 decoder 直连源互补**：decoder 直连源路径与 CE 源保持完整 `Z=s+r`，仍可读取语义均值 s 与残差；RSRA 让 reader 注意力专门建模零和残差 `r`，避免它与 decoder 直连路径重复读取常量语义均值，从而在不关闭语义均值通路的前提下降低两者冗余。该互补性只是结构假设，**不证明**有限 100 步内 decoder 能补偿 reader 消息移除或产生净收益。

**证明边界（过强/过弱表述）**：
- 已证：有限维、线性 QK、sum-to-one 加权、有效位置均值定义下的精确代数恒等式（无泛化/性能声称）。
- 未证：PyTorch 非等长 valid mask 的浮点数值误差、bfloat16/Adam 动力学、100/200 步收敛、G0–G3 门达标、跨 seed 稳健性、decoder 直连源补偿速度、reader 注意力是否真的更偏向残差内容、语义对齐/反塌缩收益。实现按 valid 权重计算均值，CPU 测试与 smoke 另行审计 mask/NaN/零除边界。
- 过强风险：不能声称 RSRA 提高语义对齐（SAP 与目标不变）；不能声称零attn delta 一定上升（其幅度定义因前向移除常量消息而变化）。过弱风险：代数恒等式对任意线性 reader 都成立，不能区分好坏 reader；作用依赖当前 `Z=sg(s)+r` 构造与 decoder 直连源配置。

### 4. 冻结证据（C875 screen 前）

- C874 val512 `text_z`（同构造 `Z_i=sg(s)+r_i`；image token 未导出，性质由 Lean 与 CPU reader 不变量覆盖）：
  - 共同均值能量占比：ctrl `.855854`、qlr `.855729`（约 85.6% 源 token 能量在 query 无关均值）；
  - 零和残差能量占比：`.144146` / `.144272`；残差 rms `.220129` / `.220282`；残差 token 协方差 PR `4.7888` / `4.8661`（非单方向塌缩）；
  - 残差有效均值范数最大 `4.5e-7`；能量分解恒等式相对误差 `8.9e-8`。
- CPU `CrossModalReader` 实测：源整体加常量向量时 RSRA 输出最大差 `5.4e-7`；RSRA 与显式去均值旧 reader 输出差 `0.0`；`source_valid=None` 等价误差 `0`；默认关闭路径对平移敏感差范数 `8.13`（证明默认路径未被改动）；全 invalid 输出 `0.0`；开关前后 state_dict 键差 0、参数 numel 差 0；两种非法配置组合均 `ValueError` 拒绝。
- C875 screen：22/22 PASS，`screen_pass_proceed_to_smoke_then_pilot`；spec sha256 `0dc81b19dfe88a7c04746ce752fd4b47a9a4d4a3892cbe5ed460d40a92a8451b`；diagnostics sha256 `e761019c07a0bd99670c64e962df377951e3f9a029ecf8ef04786845a6b2d4fd`。

### 5. 实现与预注册计划

- 配置字段：`model/optin/config.py::reader_source_residual: bool = False`；CLI `--reader-source-residual 0/1` 经 `training/optin/cli.py::optin_config_kwargs` 转发；`model/config.py` 校验：开启时须 `cross_txt_reader=attention` 且 `cross_text_source_view=off`（互斥报错）；默认关闭路径无任何额外算子，保持逐位不变。
- `CrossModalReader(..., source_residual=False)` 新增参数；`model/jepa.py` 将开关传给 `img_from_txt` 与 `txt_from_img` 两个 CrossModalReader（对称）；不传 RelationField/LinearSourceReader/flow reader。
- 计划 C875 smoke（GPU 1-step，ctrl flag=0 vs rsrc flag=1）：验证 cfg 开关、`img_from_txt.source_residual/txt_from_img.source_residual` 真实为 0/1、state_dict keys/param count 相同、query/gradients finite、4 micro `rta_target_mean_count=4`、无 optimizer update；默认路径输出/审计不变；峰值显存与单步延迟。
- 计划 C875 100 步两臂 pilot：`ctrl_s100`（`reader_source_residual=0`）vs `rsrc_s100`（`=1`），其余同默认 TGC-RTA+SAP 配方；B=1/g=4/seed42、steps=100、schedule_steps=300、从 `p0h_s400.pt` 独立起跑，无 resume。
- 预注册门草案（须在 GPU 前冻结为 JSON）：
  - G0：两臂 scalars 1..100 完整有限；cfg 基线一致；ctrl/rsrc 开关 0/1；state keys/param numel 相同；smoke 两臂 PASS 且 `source_residual` 审计正确；`rta_target_mean_count=400`；无 corems/cdnrd/bltca/obdc。
  - G1：val feats finite、dead_dims=0、PR>0、norm≤20；source other−own delta>0；grad_norm step100 finite positive。
  - G2：语义绝对下限与 ctrl 非劣（raw/centered mean ≥ ctrl−0.05、train ≥ ctrl−0.10、mean_gap≤0.15、own−other>0）；source own CE 非劣（`rsrc mean_own_ce ≤ ctrl mean_own_ce`）；source other−own delta >0 且 ≥ ctrl−0.02；**因 RSRA 改动 `_attend` 消息定义，zeroattn delta 只要求 >0（不再要求幅度 ≥ ctrl−0.02，避免与移除常量均值消息后的定义冲突；此门为 RSRA 预注册专用，不回溯修改 §2.2.288）**；另记录 reader zeroattn absdiff/logits 尺度作解释性读数，不作硬门。
  - G3：fixed target shared mean ≤1.00× ctrl、每模态 ≤1.05×；private mean ≤1.05×、每模态 ≤1.10×（与 C874 同严格度保护语义）。
  - 裁决：G0–G3 全 PASS → `pilot_pass_continue_200`（需另立独立 200 步预注册）；否则 `pilot_fail_stop_100`；缺失/非有限 → incomplete no verdict；不调参/不扩 seed/不改门/不换名重试。

### 6. 边界与未声明

- RSRA 只改变 reader K/V 源的零和归一化方式，不改变目标 `g̃`、Z 构造、SAP、stop-grad、参数量、state_dict 或 decoder 直连源/CE 源；不声称提升语义对齐或解决可预测/半可预测/不可预测完整边界。
- 默认保持 `reader_source_residual=False`，直到有独立 100/200 步证据与跨 seed/长程验证支持再考虑默认化。
- C875 screen 只验证结构非退化、几何分解与 CPU/Lean 不变量，不证明端到端收益；GPU gate 预先冻结，结果出来后不得事后调门。

### 7. 本轮实现/测试/筛选记录（2026-12-23）

- 实现：`model/optin/config.py` 新增 `reader_source_residual: bool = False`；`model/representation.py::CrossModalReader` 新增 `source_residual` 参数并在 `_attend` 中对有效源去均值（`source_valid=None` 全有效；all-invalid 安全）；`model/jepa.py` 向 `img_from_txt`/`txt_from_img` 传递；`model/config.py` 配置互斥校验；`training/optin/cli.py` 新增 `--reader-source-residual` 并转发。
- Lean：`lean-math/LeanMath/Encoder/ReaderSourceResidual.lean` 9 条定理（softmax 平移不变、QK 线性平移常量、reader logits 平移不变、残差总和零、残差均值零、残差平移不变、加权中心化消息分解、权重和 1 时只移除均值消息、能量正交分解）；`lake build` 通过，无 sorry/admit/新公理；已加入 `LeanMath.lean` import。
- CPU：`tests/test_memory_and_losses.py::test_rsra_reader_source_residual_config_migration_cli_and_invariance` PASS；全套 `pytest -q tests` = `284 passed, 10 warnings, 27 subtests passed`。
- Screen：`experiments/2026-12-23_c875-rsra-screen/pre_pilot_screen.json` 冻结；`raw/diagnostics.json`；`raw/screen_report.json` = PASS 22/22；**待** C875 GPU smoke 与独立预注册 100 步两臂 pilot。

### 8. C875 100 步两臂 pilot 结果（2026-12-23，pilot_pass_continue_200）

- 冻结：pre-pilot screen `0dc81b19…`（22/22 PASS）、design_lock `a35a0d12…`、smoke_prereg `36197343…`、主 prereg `fb38db45…`；独立从 `p0h_s400.pt` 起跑，B=1/g=4/seed42/steps=100/schedule_steps=300；两臂仅差 `reader_source_residual=0/1`。
- Smoke：`ctrl`/`rsrc` 各 31/31 PASS；两臂同 `model_param_count`、state key count/sha 相同、无新增参数/无 query 分组；`ctrl` 全模型 reader 平移敏感度范数 28.74，`rsrc` 平移不变性误差 `1.77e-6`；4 micro loss 有限、RTA contrib 正、`rta_target_mean_count=4`。
- 裁决：**`pilot_pass_continue_200`**（`raw/verdict.json`，67/67 门 PASS）。
- 关键读数（ctrl → rsrc）：
  - RTA fit last20（steps81–100 均值）：cos image `.61582→.62354`、text `.65174→.65900`，均值 `.63378→.64127`（+0.00749）；MSE image `.28189→.27476`、text `.35009→.34444`，均值 `.31599→.30960`（−0.00639）。
  - val256 语义：raw mean `.40820→.41992`（+1.17pp；i2t `.38281→.40234`、t2i `.43359→.43750`）；centered mean `.41797→.43750`（+1.95pp；i2t `.38672→.41016`、t2i `.44922→.46484`）；mean_gap `.00977→.01758≤.15`；own−other raw `.26652→.28334`、centered `.29904→.30862`。
  - source：own CE `6.26987→6.17619`（−0.09368）；other−own delta `.02359→.01663`（>0 且 ≥ ctrl−0.02）；zeroattn delta `.14989→.09984`（仅要求 >0；按 RSRA 专属预注册不比较幅度，因 reader 前向定义移除了常量语义均值消息）。
  - val512 反塌缩：feats finite、dead_dims 0/0；PR image `27.07→26.43`、text `18.63→17.90`（>0）；norm per sample image `8.75→8.63`、text `8.39→8.44`（≤20）。
  - 固定目标：shared mean `.12586→.11800`（−6.25%；image `.12336→.11298`、text `.12836→.12302`，各 ≤1.05×）；private mean `.13612→.13342`（−1.99%；image `.12729→.12180`、text `.14495→.14503`，各 ≤1.10×）；paired 512 行显示 shared image 83.8% 更低、shared text 73.8% 更低、private image 69.7% 更低。
  - 处理指纹：query norm image `2.1359→2.1583`、text `2.3967→2.2856`（两臂极接近，因为 RSRA 不改 SAP query 优化，只改 reader 源消息）；state keys/numel 两臂相同（1492 / 746,387,269）；`rta_target_mean_count=400`。
- 解释与边界：在 100 步单 seed 上，RSRA 同时改善 RTA centered fit、val256 raw/centered 语义与 fixed shared/private，且 source own CE 更低、other-own 仍正/非劣、zeroattn 仍正；说明“reader 只读零和残差、decoder 直连/CE 仍读完整 Z”可以降低 reader 与 decoder 直连路径对公共语义均值的冗余，没有出现 C874 的语义拟合/源消费非劣冲突。仍为单 seed 100 步筛选，不证明 200/长程保持、跨 seed 稳健、最优训练动力学或完整可预测/半可预测/不可预测目标；按预注册必须另立独立 200 步扩展后再判断。
- 清理：远端 ckpt 已删、`/root/jepa_c875_repo` 与 `/root/autodl-tmp/jepa_c875_out` 已清理、租约 L0961 已释放。

### 9. C876 独立 200 步扩展结果（2026-12-23，extension_fail_stop_200，关闭）

- 冻结：C876 `design_lock.json` sha256 `7dcca14f4803e897133b2372332d564ade7f361d9dacd9c4890a594987ad1e63`、`preregistration_smoke.json` sha256 `9039a1fe53dc6233c50853247fea8fa1eeab5e0aa795d58b4b4a2034ae5a17f1`、`preregistration.json` sha256 `ac8cc4a312c0a5881cdfc6c990db82d930ec0ad92d4a8d29c26211ec862844ba`；与 C875 同配方，仅 steps 100→200、target mean count 400→800、臂名 `ctrl_s200`/`rsrc_s200`，从 `p0h_s400.pt` 独立起跑，B=1/g=4/seed42/schedule_steps=300。
- Smoke：两臂各 31/31 PASS，state schema/param count 相同、无新增参数、reader 平移审计通过（rsrc `1.77e-6`）。
- 裁决：**`extension_fail_stop_200`**（`raw/verdict.json`）；G0 **23/23**、G1 **14/14**、G2 **21/22**（唯一失败 `rsrc_s200_zeroattn_pos`）、G3 **8/8**。
- 关键读数（ctrl_s200 → rsrc_s200）：
  - RTA fit last20（steps181–200 均值）：cos image `.71963→.73320`、text `.74570→.75807`，均值 `.73266→.74564`（+0.01297）；MSE image `.22001→.21051`、text `.25135→.24085`，均值 `.23577→.22568`（−0.01009）。
  - val256 语义：raw mean `.58203→.61914`（+3.71pp；i2t `.53906→.59375`、t2i `.62500→.64453`）；centered mean `.60352→.63672`（+3.32pp；i2t `.57422→.61719`、t2i `.63281→.65625`）；mean_gap `.02148→.01758≤.15`；own−other raw `.32582→.32767`、centered `.34172→.34722`。
  - train256：raw mean `.58984→.61523`、centered `.59180→.61523`；own−other 正。
  - source：own CE `6.15394→6.06801`（−0.08593，≤ ctrl PASS）；**other−own delta `.02976→.03646`（>0 且 ≥ctrl−0.02 PASS，反而增强）**；**zeroattn−own delta `.04247→−0.05286`（FAIL，唯一失败）**：在 200 步，将 reader `_attend` 置零反而使 CE 降低约 .0529，说明 reader 残差注意力输出在该步已对 CE 呈负贡献；但 decoder 直连源仍被使用（other−own 正且上升）。
  - val512 反塌缩：feats finite、dead_dims 0/0；PR image `30.11→31.19`、text `22.88→24.07`（>0）；norm per sample image `8.65→8.72`、text `9.18→9.32`（≤20）。
  - 固定目标：shared mean `.093838→.092062`（−1.89%，≤1.00× PASS；image `.093075→.092101`、text `.094602→.092024`，各≤1.05×）；private mean `.147704→.152755`（+3.42%，≤1.05× PASS；image `.121513→.124411`、text `.173895→.181099`，各≤1.10×）；paired 512 行 shared text 71.5% 更低、shared image 55.3% 更低，private image/text 仅 30.7%/15.8% 更低（private 均值变差）。
  - 处理指纹：query norm image `2.8809→3.0615`、text `2.6973→2.8791`（rsrc 稍高 +6.3%/+6.7%）；两臂 state keys `1492`、numel `746,387,269` 相同；`rta_target_mean_count=800`。
- 解读（假设，不是已证因果）：RSRA 在 100 步让 reader 注意力只读零和残差、decoder 直连/CE 保留完整 Z，出现了 fit/语义/fixed shared/own CE 的同向改善；但 200 步时 reader `_attend` 自身的残差消息边际 CE 贡献转为负（zeroattn 置零更好），而 decoder 直连源消费仍增强、语义也继续改善，说明收益主要来自 decoder/direct source 与整体表示，而不是 reader 残差注意力被有效消费；RSRA 没有保证 reader 注意力训练路径在 200 步仍为正向贡献，因此按冻结门禁停止，不再扩展 300，不调参/不改门/不扩 seed/不换名重试。
- 边界：这是单 seed 200 步预注册筛查结论，不证明所有数据集、seed 或更长程行为；但按预注册已关闭该机制定义。默认 `reader_source_residual=False` 不变，所有 opt-in 仍关闭。
- 清理：远端 ckpt 已删、`/root/jepa_c876_repo`、`/root/autodl-tmp/jepa_c876_out`、C876 日志已清理；租约 L0962 释放。



## <a id="sec-2.2.290"></a>§2.2.290 解码器直连源值残差化（Decoder Source Value Residualization, DSVR，C878 关闭）

### 1. 原假设与机制

- 背景：C876（§2.2.289 RSRA）200 步唯一失败为 `rsrc_s200_zeroattn_pos`，reader 残差注意力在 200 步贡献转负，而 decoder 直连源消费仍正。DSVR 假设：让 reader 保留完整 `Z`（含语义均值 `s`），只从 decoder 直连 `SourceCrossAttention` 的 **V** 投影中移除有效源 token 均值消息，解除 decoder 直连旁路对语义均值的重复消费，使 reader 负责语义均值、直连路径补零和残差。
- 唯一变量：`decoder_source_value_residual=True` 时，在 `TextDecoder` 直连 `SourceCrossAttention` 中 `q=LN(h)W_q`，`k,v=kv_proj(Z).chunk(2)` 后计算有效源 V 均值
  `m_v = (1/|V|) Σ_{j∈V} v_j`，用 `ṽ_j = v_j - m_v` 作为 attention V；**K 仍由完整 `Z` 投影**，`qk_norm='cosine'` 与注意力权重不变；reader `img_from_txt`/`txt_from_img` 与 CE 源仍读完整 `Z`。
- 配置边界：开启必须 `decoder_source_cross_attn=True`；与 `decoder_source_content_line`、`decoder_cross_attn_msg_ratio_cap>0`、`decoder_cross_attn_bounded_linear`、`reader_source_residual=True` 互斥（保持公式边界）。默认 False，关闭逐位不变，零新参数/state 键。

### 2. 数学推导与证明边界（Lean 9 条）

- 对有效源均匀权重、`∑_i a_i=1`、线性 V 投影 `v_i=W_v Z_i + b_v`、线性 out 投影 `O` 与标量 gate：`∑_i a_i(v_i-m_v)=∑_i a_i v_i-m_v`；`O(∑ a_i ṽ_i)=O(∑a_i v_i)-O(m_v)`；因此 `h_out^DSVR = h_out^default - gate·O(m_v)`，差向量与 query hidden `h` 和注意力权重无关（本实验 `msg_ratio_cap=0`、`content_line=False` 保证无逐 token 非线性缩放）。
- 源零和残差经线性 V 投影后总和/样本均值严格为零；源整体平移 `Z_i↦Z_i+c` 时 V 残差逐 token 不变；V 投影后能量满足 `∑||v_i||² = n||mean v||² + ∑||residual v||²`。
- 但代码用 `qk_norm='cosine'` 且 K 读完整源，源平移会改变 K 方向/注意力权重，**不声称完整 DSVR 输出平移不变**；Lean 仅证明 V 残差及给定权重下消息的平移不变性，以及同权重下 DSVR 相对 default 的常量差。
- 证明边界：只证明有限维实内积空间中线性 V/O、固定权重、均匀有效均值的代数恒等式；不覆盖 PyTorch 非等长 mask 浮点误差、bf16、all-invalid clamp 数值、Adam 动力学、损失下降或 100/200 步收益；代数恒等式不保证性能收益（过强风险：把常量差当作性能保证；过弱风险：不区分好坏模型，且若 reader 未被训练成可靠语义通道仍可能失败）。
- Lean 文件：`lean-math/LeanMath/Encoder/DecoderSourceValueResidual.lean` 9 条定理（`valueResidual_weighted_sum`、`attention_value_message_minus_mean`、`out_projected_message_constant_shift`、`projected_residual_sum_zero`、`projectedResidual_sum_zero`、`projectedResidual_mean_zero`、`projectedResidual_shift_invariant`、`centered_message_shift_invariant`、`decoder_value_energy_split`）；`lake build` 通过（19030 jobs），无 sorry/admit；已加入 `LeanMath.lean` import。

### 3. 实现与 C877 pre-pilot screen

- 实现：`model/decoder.py::SourceCrossAttention` 新增 `value_residual=False` 并在 `kv_proj(source)` 后仅对 V 按 `source_valid` 去有效均值；`TextDecoder` 新增 `source_value_residual` 并传递；`model/jepa.py` 构造 `text_decoder` 时传 `cfg.decoder_source_value_residual`；`model/optin/config.py` 新增 `decoder_source_value_residual: bool = False`；`model/config.py` 增加互斥校验；`training/optin/cli.py` 新增 `--decoder-source-value-residual` 并转发。
- CPU：`tests/test_memory_and_losses.py::test_dsvr_decoder_source_value_residual_config_migration_cli_and_invariance` PASS；全套 `pytest -q tests` = `285 passed, 10 warnings, 27 subtests passed`。审计：默认 False/旧 ckpt migration/5 种非法组合 ValueError/CLI 转发/state keys & param numel 不变/cosine+bound_out_unit 常量差误差 8.2e-8/行内常量方差 8.0e-8/`qk_none` 平移不变 1.2e-7/`source_valid=None` 平移不变 6.0e-8/default off 平移敏感度 .198/all-invalid 输出等于 h/反向梯度有限。
- C877 screen：`experiments/2026-12-23_c877-dsvr-screen/`，`pre_pilot_screen.json` sha256 `3615c05693122b15e68c7f9ee0b721249fc319f413d8d74f120dac4cc839e638`，`raw/diagnostics.json` sha256 `e02e76ce36f4655410633da5b826927d6e434df568eb99730850456a9f735f52`，`raw/screen_report.json` sha256 `849f1a433ef9bd949b0ddb193b7979ea371b4b12a3707b091a1197d0904c3bca`；24/24 PASS，`screen_pass_proceed_to_smoke_then_pilot`。几何来自 C876 val512 `text_z`：均值能量占比 ctrl `.892137`/rsrc `.888672`、残差 rms `.200704/.207276`、残差 PR `4.78096/5.0529`、残差均值范数最大 `4.47e-7`；CPU SourceCrossAttention 平移/常量差/全 invalid 审计通过；screen 仅证明非退化与代数不变量，不证明收益。

### 4. C878 100 步两臂 pilot 结果（2026-12-23，pilot_fail_stop_100）

- 冻结（`experiments/2026-12-23_c878-dsvr-100-pilot/`）：`design_lock.json` sha256 `d4a082b8476d26437ad79a3c6153e640da13daeac45cc73a2734c6cb35614439`、`preregistration_smoke.json` sha256 `812209485d339f375df8472049a098d1529af427940e8470bafae0f2bb8bfc5c`、`preregistration.json` sha256 `05667c3fe6dd78a9f271e045acf43660ed444509b28a365176a18d642e6d71d9`。
- 协议：westb4090 RTX 4090，`ctrl_s100`（`decoder_source_value_residual=0`）vs `dsvr_s100`（`=1`）；其余同 TGC-RTA+SAP 配方，`reader_source_residual=False`、`semantic_core_residual=False`、query LR scale 0、`decoder_source_cross_attn=1`、gate 固定 `0.2041241452319315`、`qk_norm=cosine`、`bound_out_unit=1`；B=1/g=4/seed42/100 步/schedule_steps=300，从 `p0h_s400.pt` 独立起跑无 resume。
- GPU smoke：两臂各 36/36 PASS；模型参数 `1,121,374,273`、state key count `3023`、keys sha `d2d1f130…` 相同；`text_decoder.source_cross_attn.value_residual` 分臂 0/1、reader 两臂 False；DSVR 常量差误差 `3.066e-7`、行内常量方差 `2.037e-7`、全 invalid 差 `0.0`；4 micro loss/grad finite、`rta_target_mean_count=4`、无 optimizer update。
- 裁决：**`pilot_fail_stop_100`**（`raw/verdict.json`；G0 **23/23**、G1 **14/14**、G2 **22/23**、G3 **7/8**）。预注册 verifier 首轮把 smoke `checks{}` 内三个 audit 布尔误当 top-level 读取造成 G0 两个假阴性；仅修正只读 key 路径（不改门/阈值/训练），修正后 G0 23/23，G2/G3 失败与裁决不变；见 `raw/verdict_audit_note.json`。
- 关键读数（ctrl → dsvr）：
  - val256 语义：raw mean `.42969→.41797`（−1.17pp，仍 ≥ ctrl−5pp）；centered mean `.46484→.44531`（−1.95pp，仍 ≥ ctrl−5pp）；mean_gap `.03516→.02734≤.15`；own−other raw `.28432→.28017`、centered `.31022→.30789`（>0）。
  - train256：raw mean `.47266→.45508`、centered `.46484→.46680`（均过非劣），own−other 正。
  - source：**own CE `6.073326→6.093416`（+0.020090，超 `≤ ctrl+0.02` 门槛 0.000090，唯一 G2 FAIL）**；other−own delta `.014946→.003739`（>0 且 ≥ ctrl−.02 PASS）；zeroattn−own delta `.009767→.010554`（>0 且 ≥ ctrl−.02 PASS；保留 reader 完整 Z 的零 attention 边际仍正，但仅 100 步，未测 200）。
  - val512 反塌缩：feats finite、dead_dims 0/0；PR img `26.47→26.98`、txt `18.10→18.16`；norm per sample img `8.66→8.70`、txt `8.49→8.48`（均 ≤20）；mean_energy_fraction img `.0840→.0937`、txt `.0697→.0733`。
  - 固定目标：**shared mean `.11725599→.11883695`（+1.349%，超 ≤1.00×，唯一 G3 FAIL）**；shared image `.113570→.115389`（+1.60%≤1.05×）、text `.120942→.122285`（+1.11%≤1.05×）；private mean `.13476057→.13592909`（+0.867%≤1.05×）；private image `.122643→.124847`（+1.80%≤1.10×）、text `.146878→.147011`（+0.09%≤1.10×）。
  - RTA fit last20（仅记录）：cos mean `.646903→.643107`（−0.003796；img `.62867→.62332`、txt `.66513→.66289`）；MSE mean `.305410→.308382`（+0.002972）。处理指纹：query norm img `2.1667→2.2037`（×1.017）、txt `2.2911→2.3047`（×1.006）；train log step100 loss `7.3859→7.2428`。

### 5. 关闭依据与禁止重试

- 按冻结预注册：G2 own CE 非劣（≤ ctrl+0.02）刚超阈值 0.000090，且 G3 fixed shared mean 退化 +1.349% 超 ≤1.00×；同时 val256 语义 raw/centered 均略降（−1.17pp/−1.95pp）、RTA centered fit 略差。G1 反塌缩、语义绝对门、source other−own/zeroattn 非劣均通过，但不足以抵消预注册 G2/G3 失败。
- 解释边界（假设非已证因果）：在 100 步单 seed 下，移除 decoder 直连 V 的常量均值消息没有被 reader 完整 Z 路径补回，反而略损 shared fixed target 与 own CE；DSVR 的代数常量差/能量分解成立，但未转化为训练收益。此结果不证明所有 seed/更长程都无收益，但按预注册停止：不扩 200/300、不调参、不扩 seed、不改门、不换名重试当前 DSVR 定义。
- 默认保持 `decoder_source_value_residual=False`，opt-in 代码与 Lean 证明保留但关闭；跨模态语义对齐、反塌缩与可预测/半可预测/不可预测完整目标仍未完成。
- 清理：远端 ckpt 已删、`/root/jepa_c878_repo`、`/root/autodl-tmp/jepa_c878_out`、C878 日志已清理；租约 L0963 已释放。

## <a id="sec-2.2.291"></a>§2.2.291 解码器直连源键残差化（Decoder Source Key Residualization, DSKR，C880 关闭）

### 1. 原假设与机制

- 背景：C878 DSVR（§2.2.290）100 步失败（G2 own CE +0.02009 超门、G3 fixed shared +1.349% 超 1.00×，语义 raw/centered 均略降）说明移除 decoder 直连 V 的语义均值消息会损伤 shared fixed 目标/own CE；C876 RSRA（§2.2.289）200 步 reader 残差注意力贡献转负。DSKR 假设：移除 decoder 直连 `SourceCrossAttention` 的 **K** 均值而 **V 保持完整 Z**，让 cosine 注意力路由由零和残差方向决定（源平移不变），同时完整保留 V 的语义均值消息与 reader/CE 完整源，试图在不牺牲 shared fixed/own CE 的前提下提升 source token 选择性。
- 唯一变量：`decoder_source_key_residual=True` 时，在 `TextDecoder` 直连 `SourceCrossAttention` 中 `kv_proj(Z)` 拆出 `k,v` 后对 **K** 按有效源 token 去均值：`m_k=(1/|V|)∑_{j∈V} k_j`，`k̃_j=k_j-m_k`；**V 仍读完整 Z**；reader `img_from_txt`/`txt_from_img` 与 CE 源仍读完整 Z。
- 配置边界：要求 `decoder_source_cross_attn=True` 且 `decoder_cross_attn_qk_norm='cosine'`（`qk_norm='none'` 下 K 去均值只给 logits 加 token 无关常量，softmax 权重与完整 K 相同，可证 no-op）；与 `decoder_source_value_residual=True`、`decoder_source_content_line=True`、`decoder_cross_attn_msg_ratio_cap>0`、`decoder_cross_attn_bounded_linear=True` 互斥。默认 False，关闭逐位不变，零新参数/state 键。

### 2. 数学推导与证明边界（Lean 11 条）

- 设有效源 token `i∈V`，`k_i=W_k Z_i+b_k`、`v_i=W_v Z_i+b_v`，`Z_i=sg(s)+r_i` 且 `∑r_i=0`。`k̃_i=k_i-m_k=W_k r_i`（bias 抵消）：`∑k̃_i=0`、`mean(k̃)=0`；源整体平移 `Z_i↦Z_i+c` 时 `k̃_i` 逐 token 不变；cosine `cos(q,k̃_i)` 在平移下不变（非零范数边界；PyTorch `F.normalize eps=1e-6` 数值不在 Lean 范围），故 cosine attention 权重对源整体平移不变。
- V 仍读完整 Z：给定权重 `∑w_i=1`、线性 V/out 映射下，源平移使输出产生常量等变项 `O(W_v c)`（`gate·O(W_v c)`），即 DSKR 不删语义均值消息；这与 DSVR（移 V 均值，差 `-gate·O(m_v)`、输出丢失均值消息）本质不同。
- `qk_norm='none'` 边界：K 去均值使 logits 变化 `-⟪q,m_k⟫`（对所有 token 相同），softmax 权重与完整 K 完全相同（no-op），故配置强制 cosine。
- 能量分解：K 投影后 `∑||k_i||² = n||mean k||² + ∑||k̃_i||²`。
- Lean 文件：`lean-math/LeanMath/Encoder/DecoderSourceKeyResidual.lean` 11 条定理：辅助 `tokenMean_map_linear`、`projectedKeyResidual_eq_tokenResidual`；主定理 `projectedKeyResidual_shift_invariant`、`projectedKeyResidual_sum_zero`、`projectedKeyResidual_mean_zero`、`cosine_key_shift_invariant`、`normalizedKeyResidual_shift_invariant`、`key_residual_logit_constant_shift`、`softmax_key_residual_weights_eq_full`、`full_value_message_shift_equivariant`、`decoder_key_energy_split`；`lake build` 成功（19032 jobs），无 sorry/admit；已加入 `LeanMath.lean` import。
- 证明边界：仅证明有限维实内积空间中线性 K/V/out 映射、均匀有效均值、给定权重和的代数恒等式与平移性质；不证明训练收益、100/200 步门、Attention 熵/尖峰、非等长 mask、all-invalid 数值、bf16、Adam 动力学。不能把「cosine 权重平移不变」说成「完整输出平移不变」（V 完整导致输出等变）；也不能把注意力分布改变当作收益保证。

### 3. 实现、CPU 与 C879 screen

- 实现：`model/decoder.py::SourceCrossAttention` 末尾新增 `key_residual=False`，在 `kv_proj(source)` 后仅对 K 按 `source_valid` 去有效均值；`TextDecoder` 新增 `source_key_residual`；`model/jepa.py` 传 `cfg.decoder_source_key_residual`；`model/optin/config.py` 新增 `decoder_source_key_residual: bool = False`；`model/config.py` 校验（需 cross_attn + cosine，与 DSVR/content_line/cap>0/bounded_linear 互斥）；`training/optin/cli.py` 新增 `--decoder-source-key-residual`。默认关闭逐位不变，零新参数/state。
- CPU：`tests/test_memory_and_losses.py::test_dskr_decoder_source_key_residual_config_migration_cli_and_invariance` PASS；全套 `286 passed, 10 warnings, 27 subtests passed`。覆盖默认/迁移/6 冲突 ValueError/CLI/state&param 不变/cosine 平移常量等变 `gate·O(W_v c)`/`source_valid=None` 等变/`qk_norm=none` 与默认相同 no-op/all-invalid=h/反向梯度有限。
- C879 screen：`experiments/2026-12-23_c879-dskr-screen/`，26/26 PASS，`screen_pass_proceed_to_smoke_then_pilot`；`pre_pilot_screen.json` sha256 `b75e9223c395c04d28662f574ff1f0ae99982f0bddaf0364aa78067be54495e0`，`raw/diagnostics.json` sha256 `0d53129b1b48a7a2a137816336e5693aafd2b7534e551324c5373db939d71650`，`raw/screen_report.json` sha256 `965e1b0a110e7eedbb3f07440fd0b79b7c41d8dff7a9f5611a2d918732fb4c7a`。核心：`none_noop=2.98e-8`、cosine 平移等变 `1.94e-7`、行内常量方差 `1.43e-7`、default shift `.316`、treatment effect `.0462`、all-invalid `0`；C876 val512 token 几何均值能量 `.892/.889`、残差 rms `.201/.207`、PR `4.78/5.05`；screen 必要非充分。

### 4. C880 100 步两臂 pilot 结果（2026-12-23，pilot_fail_stop_100）

- 冻结（`experiments/2026-12-23_c880-dskr-100-pilot/`）：`design_lock.json` sha256 `91238d31d32035d8a7888945fc4264b5bca032fd879a98505fa52436eeacb535`、`preregistration_smoke.json` sha256 `882937caef1cdae1aa70e8992f3b5b0a56a8c72222f8ea38ee4ffe2114629192`、`preregistration.json` sha256 `71253b0377b2f47ca35897d729f00e1c384355e8a904a1cc1c31f105210a37b8`。
- 协议：westb4090 RTX 4090，`ctrl_s100`（`decoder_source_key_residual=0`）vs `dskr_s100`（`=1`）；`decoder_source_value_residual=False`、`reader_source_residual=False` 两臂；query LR scale 0；其余同 TGC-RTA+SAP 配方、gate 固定 `0.2041241452319315`、`qk_norm=cosine`、`bound_out_unit=1`；B=1/g=4/seed42/100 步/schedule_steps=300，从 `p0h_s400.pt` 独立起跑无 resume。
- GPU smoke：两臂各 37/37 PASS（实际 smoke 因新增 `sca_treatment_effect_ok` 为 37 项；预注册文字写 36 项，G0 只查 all_checks_pass/checks 与关键审计项，见 `raw/verdict_audit_note.json`）；模型参数 `1,121,374,273`、state key count `3023`、keys sha 两臂相同；`text_decoder.source_cross_attn.key_residual` 0/1、`value_residual=False` 两臂、reader False 两臂；常量平移等变误差 `1.630e-7`、行内常量方差 `1.295e-7`、all-invalid `0.0`；4 micro finite、`rta_target_mean_count=4`、无 optimizer update。
- 裁决：**`pilot_fail_stop_100`**（G0 **25/25** PASS、G1 **14/14** PASS、G2 **22/23** FAIL、G3 **8/8** PASS）。
- 关键读数（ctrl → dskr）：
  - val256 语义：raw mean `.41992→.41406`（−0.59pp，在 ctrl−5pp 内），centered mean `.44336→.44922`（**+0.59pp**）；mean_gap `.02344→.03516≤.15`；own−other raw `.28066→.28340`、centered `.30940→.30884`（>0）。
  - train256：raw mean `.46875→.44531`、centered `.48633→.46875`（均过非劣），own−other 正。
  - source：**own CE `6.068333→6.105801`（+0.037468 > `≤ ctrl+0.02`，唯一 G2 FAIL）**；other−own delta `.013087→.018195`（>0 且 ≥ ctrl−.02 PASS，改善）；zeroattn−own delta `.000461→.015144`（>0 且 ≥ ctrl−.02 PASS，改善）。
  - val512 反塌缩：feats finite、dead_dims 0/0；PR img `26.83→26.31`、txt `18.14→18.32`；norm per sample img `8.75→8.61`、txt `8.50→8.38`（≤20）；mean_energy_fraction img `.0970→.0803`、txt `.0728→.0723`。
  - 固定目标：shared mean `.119105→.118282`（**−0.69% ≤1.00× PASS**）；shared img `.116588→.114157`（−2.09%≤1.05×）、txt `.121622→.122408`（+0.65%≤1.05×）；private mean `.136728→.131524`（**−3.81%≤1.05× PASS**）；private img `.125837→.120526`（−4.22%≤1.10×）、txt `.147619→.142522`（−3.45%≤1.10×）。
  - RTA fit last20（仅记录）：cos mean `.643803→.643160`（−0.000643；img `.623675→.625257`、txt `.663930→.661062`）；MSE mean `.308109→.308496`（+0.000386）。查询范数 `img 2.1964→2.1220`（×0.966）、`txt 2.3161→2.3029`（×0.994）；train log step100 loss `7.3439→7.3461`。

### 5. 关闭依据与禁止重试

- 按冻结预注册：G2 `dskr_s100_own_ce_noninferior_ctrl_0.02` FAIL（own CE `6.068333→6.105801`，+0.037468 > +0.02）；尽管 G0/G1/G3 全过、fixed shared/private 与 source other−own/zeroattn 均改善、centered 语义 +0.59pp，预注册要求全部门通过，故 `pilot_fail_stop_100`。
- 解释边界（假设非已证因果）：K 残差化改变了注意力路由方向，可能让 decoder source 注意力更偏离 CE 目标 token 对齐，导致 own CE 退化；也可能 100 步 own CE 对源注意力扰动普遍敏感（DSVR +0.0201、DSKR +0.0375 均超门）。单 seed 100 步不能证明所有 seed/长程无收益，但按规则停止：不扩 200/300、不调参、不改门、不扩 seed、不换名重试当前 DSKR 定义。
- 默认保持 `decoder_source_key_residual=False`；opt-in 代码与 Lean 保留但关闭；跨模态语义对齐、反塌缩与完整可预测/半可预测/不可预测目标仍未完成。
- 清理：远端 ckpt 已删、`/root/jepa_c880_repo`、`/root/autodl-tmp/jepa_c880_out`、C880 日志已清理；租约 L0964 已释放。

## <a id="sec-2.2.292"></a>§2.2.292 可学习逐头凸混合源注意力路由（LARM-SCA，C881 关闭）

**1. 动机与经验边界。** C878 DSVR（§2.2.290）与 C880 DSKR（§2.2.291）说明：对 decoder 直连 `SourceCrossAttention` 的源消息做固定残差化会同时产生收益与代价。DSVR 去掉 V 投影有效均值后，100 步 G2 own CE 由 `6.073326→6.093416`（+0.020090，门槛 `ctrl+0.02`，差 0.000090）且 G3 shared fixed mean 变差；DSKR 保留 V 完整、只把 K 投影按有效源 token 去均值后，G0/G1/G3 全过且 source other−own 与 zeroattn 改善、fixed shared −0.69%/private −3.81%，但 G2 `own_ce_noninferior` 仍失败（`6.068333→6.105801`，+0.037468）。C876 RSRA（§2.2.289）则把 reader K/V 源残差化，100 步 own CE 改善、200 步 source zeroattn 转负。三条已关闭方向的共同实验事实是：**源 token 的语义均值通道 `s` 对 own CE/fixed 目标重要，而零和残差通道对 token 选择性与源消费重要；固定删掉任一路都由一个固定前/后约束替代了本应由训练决定的取舍。** 因此本节不再引入一个“删均值”的固定定义，而是构造一个**端到端可学习的逐头凸混合路由**：保留默认完整源路径与残差源路径，用可训练门决定每个头读多少完整 K 路由、多少残差 K 路由，并证明在任意混合系数下 V 语义均值消息的系数恒为 1。

**2. 结构定义。** 记 decoder `SourceCrossAttention` 的输入为 `h∈R^{B×Lq×d}`、源 `Z∈R^{B×Ls×d}`、有效源掩码 `m_i∈{0,1}`，head 数 `H`、每头维度 `d_h=d/H`。沿用当前默认的投影与归一化：`q=W_q LN(h)`、`(k,v)=W_{kv}Z` 按头切分为 `q_h,k_h,v_h`，`qk_norm='cosine'` 时对 `q_h,k_h` 做逐 token ℓ2 归一化。对每个样本、每个头、每个有效源 token 定义
\[
\bar k_h=\frac{\sum_i m_i k_{h,i}}{\sum_i m_i},\qquad
k^{R}_{h,i}=k_{h,i}-\bar k_h .
\tag{1}
\]
（`sum_i m_i=0` 的整行无有效源时按实现取 `clamp_min(1)` 并使 message 置零；见边界。）两支注意力权重为
\[
a^{F}_{h,i}=\operatorname{softmax}_i\!\bigl(\langle \hat q_h,\hat k_{h,i}\rangle\bigr),\qquad
a^{R}_{h,i}=\operatorname{softmax}_i\!\bigl(\langle \hat q_h,\widehat{k^{R}_{h,i}}\rangle\bigr),
\tag{2}
\]
其中 `\hat x=x/\max(\|x\|,\epsilon)`（与默认 cosine 归一化相同），无效源 token 的 logit 被 mask 掉。对每个头引入可训练标量 gate logit `\gamma_h`，令
\[
\alpha_h=\sigma(\gamma_h)\in(0,1),\qquad
a^{\alpha}_{h,i}=(1-\alpha_h)a^{F}_{h,i}+\alpha_h a^{R}_{h,i}.
\tag{3}
\]
注意力消息取线性插值
\[
M^{\alpha}_h=(1-\alpha_h)M^{F}_h+\alpha_h M^{R}_h
=\sum_i a^{\alpha}_{h,i} v_{h,i},
\qquad
M^{F}_h=\sum_i a^{F}_{h,i}v_{h,i},\quad
M^{R}_h=\sum_i a^{R}_{h,i}v_{h,i}.
\tag{4}
\]
第二等号由注意力对 V 的线性性与 `a^F,a^R` 均为概率分布直接得到；因此式 (3) 的权重混合与式 (4) 的消息凸混合**严格等价**。随后仍走默认的 `bound_out_unit` 投影与固定 gate `\rho`：
\[
h_{\rm out}=h+\rho\cdot O_{\rm unit}\bigl(\operatorname{concat}_h M^{\alpha}_h\bigr),
\qquad O_{\rm unit}=O/\max(\|O\|_F,\epsilon)\ \text{（默认 bound\_out\_unit）}.
\tag{5}
\]
初始化取 `\gamma_h=0`，即 `\alpha_h=1/2` 对所有头相同：这是完整路由与残差路由之间的**最大熵对称先验**（无偏向任何一支；不是把某一支当默认而把另一支当微调）。`\gamma_h` 由训练损失端到端学习；当 `\gamma_h\to-\infty` 时 `\alpha_h\to0`，式 (4) 精确退化为完整 K 注意力（C880 ctrl 路径）；当 `\gamma_h\to+\infty` 时 `\alpha_h\to1`，退化为 DSKR 的残差 K 路由（但 V 仍完整且每头可独立取值）；任意中间值对应端到端学到的凸混合。为了保持证明边界，开启本机制时要求 `decoder_source_cross_attn=True` 与 `decoder_cross_attn_qk_norm='cosine'`（`none` 下见命题 P2：残差 K 只给 logits 加与 token 无关常量，两支权重恒等，机制成为可证 no-op）；并与固定的 `decoder_source_key_residual`、`decoder_source_value_residual`、`decoder_source_content_line`、`msg_ratio_cap>0`、`bounded_linear` 互斥（避免同时改写 V、限制 message 或叠加第二条内容线而破坏下列边界）。

**3. 核心代数命题（证明义务，待 Lean 归档）。**

- **P1（语义均值消息系数恒为 1）.** 对任意概率权重 `a_i`（`a_i≥0, ∑a_i=1`），定义有效源 token 的 V 均值 `\bar v = (1/n_v)\sum_i v_i`（有效 token 数 `n_v>0`）与零和残差 `\tilde v_i=v_i-\bar v`，则
  \[
  \sum_i a_i v_i=\bar v+\sum_i a_i\tilde v_i .
  \tag{6}
  \]
  因为 `\sum_i a_i=1`。式 (4) 的混合权重 `a^\alpha` 仍是概率分布，故对任意 `\alpha_h∈[0,1]`、任意头、任意样本：
  \[
  M^{\alpha}_h=\bar v_h+\sum_i a^{\alpha}_{h,i}\tilde v_{h,i},
  \tag{7}
  \]
  V 语义均值项 `\bar v_h` 的系数恒为 1，不会像 DSVR 那样被删除，也不会随 `\alpha_h` 缩放。注意 `\bar v_h` 为 V 投影后有效 token 均值（含 `kv_proj` bias 常数项）；式 (6) 对任意 `\bar v_h` 定义均成立，只需 `\sum a_i=1`。
- **P2（`qk_norm='none'` 的 no-op 边界）.** 若注意力 logits 取线性内积而非 cosine 归一化，则对每个 token
  \[
  \langle q_h,k_{h,i}-\bar k_h\rangle
  =\langle q_h,k_{h,i}\rangle-\langle q_h,\bar k_h\rangle,
  \tag{8}
  \]
  第二项与 `i` 无关，softmax 对全部 logits 加同一常数不变，故 `a^R=a^F`；于是 `a^\alpha=a^F`、`M^\alpha=M^F` 对任意 `\alpha` 严格成立，且 `\partial L/\partial \gamma_h=0`。因此实现必须要求 cosine；这也把“学习门是否有定义”的边界写清楚。
- **P3（端点与凸性）.** `\alpha_h=0⇒M^\alpha_h=M^F_h`，`\alpha_h=1⇒M^\alpha_h=M^R_h`；`0≤\alpha_h≤1` 时 `a^\alpha` 是两概率分布的凸组合，故 `M^\alpha_h` 位于 `{v_{h,i}}` 的凸包内，`\|M^\alpha_h\|≤\max_{i:m_i=1}\|v_{h,i}\|`（在有效源集合上）。因此混合不会把 message 范数放大到超过任一单支注意力消息的凸包上界；对任意 `\alpha_h`，`M^F,M^R,M^\alpha` 三者范数都不超过有效源 `V` token 的最大范数。该结论不声称比完整路径更小，也不证明 `out_proj` 后的 RMS 上界（见边界）。
- **P4（逐头门梯度）.** 对单头损失 `L_h`，由式 (3)–(4)：
  \[
  \frac{\partial L_h}{\partial \gamma_h}
  =\alpha_h(1-\alpha_h)\left\langle
  \frac{\partial L_h}{\partial M^\alpha_h},\,
  M^{R}_h-M^{F}_h
  \right\rangle .
  \tag{9}
  \]
  因此当两支消息不同且上游梯度不全正交时门有非零梯度；当 `\alpha_h\in(0,1)` 时 `\alpha_h(1-\alpha_h)>0`，门可双向学习；若 `M^R_h=M^F_h`（如 `qk_norm='none'`）或梯度与差正交，门梯度为 0。该式只证明局部可学习性，不证明训练一定学到改善目标的 `\alpha_h`，也不证明门的非退化/非饱和。
- **P5（有效掩码/全 invalid 与消息为零边界）.** 若第 `b` 行全部 `m_i=0`，式 (1) 的均值以 `clamp_min(1)` 置零，两支注意力在 safe mask 下计算后由现有 `has_source` 掩码把 message 乘 0，故 `h_out=h`；若 `m_i` 部分有效，均值只对有效位置求和（无效位置 `m_i=0`）。混合不改变该既有边界。该命题是有限代数对现有实现掩码逻辑的约束，不含 eps 数值误差界。
- **P6（初始化与参数/状态边界）.** 开启时新增 `H` 个标量 gate logit 参数；初始化 `\gamma_h=0⇒\alpha_h=1/2`，因此初始前向不是默认路径的逐位副本（与 §2.2.291 DSKR 的无新参数/初始即改路由不同，是本机制“从对称混合开始端到端学习”的定义特征）。关闭时不得创建/读取该参数，`key_mix=False` 路径必须逐位保持默认行为（由 CPU 回归与 state/param 检查覆盖）；旧 ckpt 缺字段迁移为 `False`。开启时只改变 decoder 直连 `SourceCrossAttention` 的两支注意力权重混合；reader、encoder、CE 源与所有损失定义保持完整 Z，不新增辅助损失或 teacher/target。

**4. 与已关闭方向的区别（避免换名重试）.** 本节不是 §2.2.290 DSVR（删 V 均值）、§2.2.291 DSKR（所有头固定仅残差 K、无完整路径、无新参数）或 §2.2.289 RSRA（改 reader K/V）的改名重试：固定残差化的自由参数为 0，而本节的每个头有 **端到端学习** 的凸混合系数 `\alpha_h`，同时保留完整 K 路径与残差 K 路径、通过式 (3)–(4) 的概率凸性保持 V 语义均值系数 1。它直接回应当前最大问题（固定路由在 own CE 与 source 选择性之间取舍），把取舍交给训练目标而不是预注册前固定一个删均值定义。但仍受预注册门与单 seed 100 步筛选边界约束；若 100 步失败，不得通过调 `\alpha_h` 初值、改门或换名重开来规避。

**5. 待验证假设与预注册终点（尚未执行，不预判结果）.**
- H1（own CE 保护）：完整路径权重 `1-\alpha_h` 与 V 均值系数 1 保留，期望 own CE 非劣于 ctrl（按冻结门 `ctrl+0.02`），但这是待验证假设，不由代数恒等式推出。
- H2（源消费）：若部分头学习到残差路由 `\alpha_h` 增大，期望 source other−own 与 zeroattn 正效应保持/改善；若门学到 `\alpha_h→0`，可能退化为 ctrl 行为（同样需审计门分布，不能把 ctrl 等号当作机制成功）。
- H3（fixed/反坍缩）：期望 fixed shared/private 与 G1 反坍缩不退化；但 encoder 轨迹会通过 CE/重建梯度变化，不声称自动非劣。
- H4（稳定步数）：只做独立预注册 100 步两臂 pilot（ctrl TGC-RTA+SAP vs larm）；只有全部 G0–G3 门 PASS 才允许另立独立 200 步扩展，不调参、不改门、不扩 seed、不换名重试。
- 预注册需记录：门 logit 初始化 `0`、每头独立、`lr_scale` 沿用 decoder cross-attn 参数组（或明确单列规则）、smoke 必须审计处理臂 `\gamma_h` 梯度非零/参数存在/前向非退化、初始化 `\alpha_h=1/2` 与关闭路径逐位一致、冲突配置拒绝、以及 source/own CE/fixed/反坍缩门槛不变。

**6. 证明边界与明确不声称（Lean 已完成，C881 关闭）.**
- 本节的 P1–P5 是有限维线性代数、softmax 归一化与链式求导恒等式；P6 是参数/开关/迁移边界。它们**不证明**：训练损失下降、own CE/source/fixed 指标改善、100→200 步不反转、门不饱和、优化收敛、Adam 动力学、bf16/数值误差、eps 下的精确等号、all-invalid 数值 NaN、梯度有界、B>1 或持续训练收益。
- 式 (7) 的 `\bar v_h` 是 V 投影后有效 token 算术均值，不是 `Z` 的语义 token `s` 的投影本身；二者关系依赖 `kv_proj` 与 token 分布，因此不能把 P1 误读为“语义 token 在注意力中完整保留”，只能读作“V 均值消息系数守恒”。
- 该机制只作用于 decoder 直连源交叉注意力的路由权重；不改变 reader 的源消费因果路径，因此 source zeroattn 若已由 reader 决定，LARM 可能无法单独改善它；这是待实验验证的边界，不应夸大。
- 与 §2.2.286 的 CD-NRD 无关：本机制不引入 conditional predictor、teacher donor、stop-grad 辅助损失或 new target；也不解决“完整目标/可预测边界”问题，只改进 decoder 源路由的端到端学习自由度。

**7. 实现、Lean、CPU 与冻结屏幕（2026-12-23 完成）.** Lean 文件 `lean-math/LeanMath/Encoder/DecoderSourceKeyMix.lean` 17 条定理（无 sorry/admit，`lake build LeanMath` 19034 jobs 通过）并已加入 `LeanMath.lean` import；默认关闭 opt-in `decoder_source_key_mix=False` 已实现（`SourceCrossAttention` 每头 gate logit，初始 0/α=0.5，完整 K 与有效 token 去均值残差 K 两支同完整 V 的凸混合；`decoder_cross_attn_lr_scale` 组 lr=0.005；与 DSKR/DSVR/content_line/msg_ratio_cap/bounded_linear 等互斥）；CPU 全套 `287 passed, 10 warnings, 27 subtests passed`；C881 screen `experiments/2026-12-23_c881-larm-screen/` 30/30 PASS（`screen_pass_proceed_to_smoke_then_pilot`）；实际 decoder 头数 `H=_decoder_heads(cfg.dim)=4`（dim 256/64），`gate_param_numel=4`（预注册文字误写 H=16，属元数据笔误，见 `raw/verdict_audit_note.json`，不影响门定义）。默认未改，关闭时逐位不变。

**8. C881 100 步两臂 pilot 结果（2026-12-23，pilot_fail_stop_100）.**

- 冻结（`experiments/2026-12-23_c881-larm-100-pilot/`）：`design_lock.json` sha256 `634205111e860606abbfdb6535b6c56010466c8c91d8ac6c6c3c91b8703e0510`、`preregistration_smoke.json` sha256 `039de7cb18248e003c71b64e261c644476850c2abc1077aa6251790d96577d15`、`preregistration.json` sha256 `d55f1067049a332892a539fb47f32ebe59e9fd24f5a98cc986494ebaaa2f6c5b`。
- 协议：westb4090 RTX 4090，`ctrl_s100`（`decoder_source_key_mix=0`）vs `larm_s100`（`=1`）；`decoder_source_key_residual=False`、`decoder_source_value_residual=False`、`reader_source_residual=False` 两臂、query LR scale 0；其余同 TGC-RTA+SAP 配方、`decoder_source_cross_attn=1`、gate 固定 `0.2041241452319315`、`qk_norm=cosine`、`bound_out_unit=1`；B=1/g=4/seed42/100 步/schedule_steps=300，从 `p0h_s400.pt` 独立起跑无 resume。
- GPU smoke：修复 smoke 审计配置后两臂各 44/44 PASS（首次 ctrl 42/43 仅 `sca_treatment_effect_ok` 因沿用 DSKR 1e-3 阈值而失败，实际 α=0.5 中点效应 9.18e-4 恰为 DSKR 1.84e-3 一半；同时补 `decoder_cross_attn_lr_scale=25` 以镜像 pilot 配置；记录于 `smoke_fix_note.json` 与 `raw/smoke_failed_first/`，未启动训练、未改机制/门）。smoke 模型参数 ctrl `1,121,374,273` / larm `1,121,374,277`（+4 gate logits，H=4）；state key count +1；`sca_half_identity_max_err=2.38e-7`、端点误差 0、all-invalid `0`、gate 初始 α=0.5、larm gate grad `5.02e-8` 非零有限、LR 组 `decoder_cross_attn` lr=0.005；无 optimizer update；`rta_target_mean_count=4`。
- 裁决：**`pilot_fail_stop_100`**（G0 **25/25** PASS、G1 **14/14** PASS、G2 **20/23** FAIL、G3 **8/8** PASS）。
- 关键读数（ctrl → larm）：
  - val256 语义：raw mean `.41797→.43164`（**+1.37pp**），centered mean `.44922→.45703`（**+0.78pp**）；mean_gap `.03125→.02539≤.15`；own−other raw `.28294→.28086`、centered `.30786→.30900`（>0）。train256 raw `.45313→.46484`、centered `.46484→.47656`（均过非劣）。
  - source：**own CE `6.093329→6.188155`（+0.094826 > `≤ ctrl+0.02`，FAIL）**；**zeroattn−own delta `.047629→−.036759`（<0 且低于 ctrl−.02，FAIL）**；other−own delta `.019131→.015531`（>0 且 ≥ ctrl−.02 PASS，但较 ctrl 下降）。
  - val512 反塌缩：feats finite、dead_dims 0/0；centered PR img `26.86→26.67`、txt `18.31→18.13`；norm per sample img `8.69→8.72`、txt `8.45→8.53`（≤20）；mean_energy_fraction img `.0780→.0932`、txt `.0731→.0753`。
  - 固定目标：shared mean `.118384→.118137`（−0.21%≤1.00× PASS）；shared img `+.46%`、txt `−.83%`（≤1.05× PASS）；private mean `.134329→.137042`（+2.02%≤1.05× PASS）；private img `+2.01%`、txt `+2.03%`（≤1.10× PASS）。
  - RTA fit last20（仅记录）：cos mean `.640097→.645405`（**+0.005307**；img `.62123→.62747`、txt `.65897→.66334`）；MSE mean `.310814→.306759`（−0.004055，改善）。查询范数 `img 2.1731→2.2274`（×1.025）、`txt 2.3220→2.3122`（×0.996）；train log step100 loss `7.6927→7.4688`。
  - 门训练行为：larm gate logits norm `.1313`，α=`[0.4942, 0.4729, 0.5165, 0.5062]`（未饱和，相对初始 0.5 仅小幅移动）；端到端新参数确实获得梯度。
- 关闭依据：G2 `larm_s100_own_ce_noninferior_ctrl_0.02` 与 `larm_s100_zeroattn_pos`/`zeroattn_noninferior_0.02` FAIL；尽管 fixed shared/private、val256/train256 语义与 RTA fit 均非劣/改善，且 other−own 为正，预注册要求全部门通过，故 `pilot_fail_stop_100`。
- 解释边界（假设非已证因果）：逐头可学习凸门在 100 步虽未饱和且带来 fixed/semantic/fit 收益，但 decoder 直连源注意力对 own CE 的扰动强度反而高于固定 DSKR（own CE +0.0948、zeroattn delta 转负），说明端到端门并未自动学到对 own CE 安全的取舍；相反方向的自适应路由并未解决问题。单 seed/100 步不能证明所有 seed/长程无收益；按规则停止：不扩 200/300、不调参、不改初值、不改门、不扩 seed、不换名重试当前 LARM-SCA 定义。
- 默认保持 `decoder_source_key_mix=False`；opt-in 代码与 Lean 保留但关闭；跨模态语义对齐、反坍缩与完整可预测/半可预测/不可预测目标仍未完成。

## <a id="sec-2.2.293"></a>§2.2.293 余弦对齐门控的源消息幅度残差（CAG-SM，C882 关闭）

**1. 动机与最大问题。** C878 DSVR（只去 V 均值）own CE `+0.0201`、C880 DSKR（只去 K 均值）own CE `+0.0375`、C881 LARM-SCA（逐头完整/残差 K 消息凸混合，初始 α=1/2）own CE `+0.0948` 且 zeroattn−own 转负，三者都改写了 decoder 直连 `SourceCrossAttention` 的 K/V 路由或注意力权重，并在 p0h_s400 稳定工作点附近引入了非恒等初始化扰动；虽然 C881 保留 val256 语义/fixed/RTA fit 收益并真实训练了新门，但未保护 own CE。另一方面，C696/C698 的 unit-Frobenius out_proj + cosine qk + 固定 gate `γ=0.2041241452319315` 已证明是健康基线：消息幅度有上界且 `delta_no_cross_attn` 为正。因此当前首要问题不是继续改 K/V 内容，而是：**让源消息的幅度能够按 token 端到端适应，同时在不改变基线消息方向、且在初始化时精确保持基线行为的情况下保护 own CE 与源消费。**

**2. 结构定义（默认关闭 opt-in）。** 在现有 `SourceCrossAttention` 基线消息

\[
m_t = O_{\rm unit}\!\left(\mathrm{Attn}\big(\mathrm{LN}(h_t), K(Z_{\rm src}), V(Z_{\rm src})\big)\right)\in\mathbb R^d,
\qquad \gamma=0.2041241452319315,
\]

与残差输出 \(h'_t=h_t+\gamma m_t\) 之间，引入逐 token 余弦对齐门：

\[
c_t = \frac{\langle h_t,m_t\rangle}{\|h_t\|_2\|m_t\|_2+\varepsilon},\qquad
z_t = a\,c_t + b,\qquad
g_t = 2\,\sigma(z_t)=\frac{2}{1+e^{-z_t}},
\]

\[
\tilde m_t = g_t\, m_t,\qquad h'_t = h_t + \gamma\,\tilde m_t ,
\]

其中 \(a,b\in\mathbb R\) 为仅有的两个可学习标量（零初始化 `cos_gate_logits=torch.zeros(2)`，`a=logits[0], b=logits[1]`）；\(\sigma\) 为 logistic sigmoid。仅在 `decoder_source_cos_gate=True` 时创建该参数/状态键；要求 `decoder_source_cross_attn=True`、`decoder_cross_attn_qk_norm='cosine'`、`decoder_cross_attn_bound_out_unit=True`、`decoder_cross_attn_gate_learnable=False`，并与 DSVR/DSKR/LARM/content_line/msg_ratio_cap/bounded_linear/bound_out_norm 互斥；关闭时不创建参数、路径逐位不变。

**3. 命题（Lean `lean-math/LeanMath/Encoder/DecoderSourceCosGate.lean`）。**

- **P1（初等恒等提升 / identity lift）.** 当 \(a=b=0\) 时，对任意 \(c_t\)（含实现中的余弦边界）有 \(z_t=0\)、\(\sigma(0)=1/2\)、\(g_t=2\cdot(1/2)=1\)，因此 \(\tilde m_t=m_t\)、\(h'_t=h_t+\gamma m_t\) 精确退化为基线；不改变 K/V/注意力分布/消息方向。Lean：`gate_zero_weights_eq_one`、`effective_message_at_identity`。
- **P2（逐 token 门范围与正向性）.** 对任意 \(a,b,c\in\mathbb R\)，有 \(0<g_t<2\)；因此门永不翻转消息方向：若 \(m_t\ne0\)，则 \(\tilde m_t=g_t m_t\) 与 \(m_t\) 同向且 \(g_t>0\)。Lean：`gate_pos`、`gate_lt_two`、`gate_smul_pos`。
- **P3（对齐单调性）.** 固定 \(a,b\)，\(g(c)=2\sigma(ac+b)\)：若 \(a>0\)，\(g\) 严格随 \(c\) 递增；若 \(a<0\)，严格递减；若 \(a=0\)，\(g\) 恒为 \(2\sigma(b)\)。因此端到端学到的 \(a\) 符号决定“放大与 decoder hidden 对齐的源消息”还是“放大反对齐消息/抑制对齐消息”。Lean：`gate_cos_strictMono`、`gate_cos_strictAnti`、`gate_cos_const`。
- **P4（有界灵敏度与漂移界）.** \(g'(z)=2\sigma(z)(1-\sigma(z))=g(z)(1-g(z)/2)\)，且 \(\max_z g'(z)=1/2\)（在 \(z=0\) 取得）；故 \(|g(z)-1|\le \frac12|z|\)。由 \(|c_t|\le1\) 得 \(|z_t|\le|a|+|b|\)，从而
  \[
  |g_t-1|\le \frac12(|a|+|b|),\qquad
  2\sigma\!\left(-(|a|+|b|)\right)\le g_t\le 2\sigma\!\left(|a|+|b|\right).
  \]
  这给出相对初始化的有界偏差；若 Adam 每步参数变化有界，则门随步数不会无界爆炸（Adam 步长界本身不在本节证明内）。Lean：`gate_deriv_formula`、`gate_deriv_zero_eq_half`、`gate_deriv_nonneg_le_half`、`gate_abs_sub_one_le_half_abs`、`gate_bounds_of_abs_weights`。
- **P5（源消息范数与幅度安全界）.** 消息方向不变的标量门满足 \(\|\tilde m_t\|_2=g_t\|m_t\|_2\)；若基线 unit-Frobenius 投影的逐 token 消息满足 \(\|m_t\|_2\le M\)（C696 `unit_projected_rms` 的逐 token 版本上界；严格依赖 V  token 范数经验界和 bf16 之外实数算术），则对任意 \(a,b,c\) 有 \(\|\tilde m_t\|_2\le 2M\)，且有效残差 \(\|\gamma\tilde m_t\|_2\le2\gamma M\)。门不引入新的加性方向，也不放大到无界。Lean：`gate_scaled_message_norm_eq`、`gate_scaled_message_norm_le`。
- **P6（初始化门梯度形式）.** 设标量损失 \(L\)、\(v_t=\langle \partial L/\partial h'_t,\gamma m_t\rangle\)，则
  \[
  \frac{\partial L}{\partial a}\Big|_{a=b=0}=\frac12\sum_t c_t\,v_t,\qquad
  \frac{\partial L}{\partial b}\Big|_{a=b=0}=\frac12\sum_t v_t .
  \]
  因此两个新标量在初始化时即获得端到端梯度（非零当且仅当相应加权投影非零）；与 LARM 每头 logit 相比，CAG-SM 不改变注意力权重，只改变已有消息的逐 token 幅度。Lean：`gate_loss_grad_a_init`、`gate_loss_grad_b_init`（有限和形式）。
- **P7（无源/零消息安全）.** 若 \(m_t=0\)（含全 invalid 源被 `has_source` 掩零），则 \(\tilde m_t=0\)，输出精确等于 \(h_t\)，与 \(a,b,c_t\) 无关；不会因门参数产生虚假源消息。Lean：`gate_scaled_zero_message`。

**4. 与既有源路由机制的区别与边界。**

- 与 DSVR/DSKR/RSRA/LARM 不同：CAG-SM 完全不改 K/V 内容、不改变 softmax 注意力分布、不做两支混合；它只对已有 out_proj 后的消息做逐 token 正标量幅度调制，并在 \(a=b=0\) 精确保持基线轨迹。
- 与 C614 的全局可学习标量 gate（曾收缩到 0.0559 并削弱源响应）不同：CAG-SM 的门由逐 token 对齐 \(c_t\) 决定，且以 \(2\sigma(0)=1\) 的恒等初始化同时保留放大/抑制方向；它不是把固定门改成全局自由标量，也不引入额外 loss/stop-grad。
- **明确不声称**：P1–P7 只证有限标量 logistic 门恒等、范围、单调、导数/Lipschitz、标量缩放范数与零消息安全；不证明 CAG-SM 在 100 步训练提高/保住 own CE、source other−own、zeroattn−own、语义、fixed targets、反塌缩或收敛，不证明 \(a,b\) 会学到非零/不塌缩，不证明 bf16/eps/零向量余弦实现边界以外行为，不证明 B>1/长程/多 seed。所有收益必须在独立预注册中检验；若失败按规则关闭，不调参/不改初值/不复用 LARM 定义。

**5. C882 预注册假设与验收边界（待执行）。**

- 假设：以 \(a=b=0\) 恒等初始化的逐 token 余弦对齐门，在 100 步 B=1/g=4/seed42、从 `p0h_s400.pt` 独立起跑的 ctrl vs cag 两臂中，若 own CE 伤害被抑制/对齐消息放大，则应同时满足：G2 own CE ≤ ctrl+0.02、other−own ΔCE>0 且 ≥ctrl−0.02、zeroattn−own ΔCE>0 且 ≥ctrl−0.02；G2 语义与 G3 fixed targets 按既有严格非劣/改善界限；G1 反塌缩全过；G0 必须审计初始化精确恒等（前向输出最大差 0）、仅新增 2 个参数/1 个 state key、初始化 gate=1、a/b 端到端梯度非零有限、与基线 gate/unit projection 兼容、无 optimizer update 的 smoke、以及 `decoder_cross_attn` LR 组归属。任何一项失败即 `pilot_fail_stop_100`；全过才允许另立独立预注册 200 步扩展。
- 不在本阶段预设或放宽任何阈值、不调参、不换名重试；C882 之前所有 closed directions 保持关闭，默认仍为 TGC-RTA+SAP 且 `decoder_source_cos_gate=False`。

**6. 阶段状态（2026-12-23 实现与门禁前段完成）。** 阶段 0 数学推导完成（本节）；Lean `DecoderSourceCosGate.lean` 30 条定理通过（无 sorry/admit，`lake build LeanMath` 19036 jobs）；默认关闭 opt-in `decoder_source_cos_gate=False` 已实现（仅新增 2 个标量/1 个 state key；需要 cosine qk + bound_out_unit + 固定 gate + 固定 `decoder_cross_attn` LR 组 lr=0.005；11 种冲突配置 ValueError；a=b=0 前向与基线逐位误差 0；CPU 全量 `288 passed, 10 warnings, 27 subtests passed`）；C882 screen `experiments/2026-12-23_c882-cag-screen/` 33/33 PASS（`screen_pass_proceed_to_smoke_then_pilot`）。

**7. C882 100 步两臂 pilot 结果（2026-12-23，pilot_fail_stop_100）。**

- 冻结（`experiments/2026-12-23_c882-cag-100-pilot/`）：`design_lock.json` sha256 `175aa35c20ceb1cb87255cc1c45e9bcc7420ae1b883d05645e24627718a503b3`、`preregistration_smoke.json` sha256 `4d3608652a2689ad9f5868138774f19ecb52bd136d0896b208b8503a532c932a`、`preregistration.json` sha256 `d6e9def224f8563af7441e3f5677c92e8b2011277f57acf5c725dfbe983c5898`。
- 协议：westb4090 RTX 4090；`ctrl_s100`（`decoder_source_cos_gate=0`）vs `cag_s100`（`=1`）；两臂 `decoder_source_key_mix=False`、`decoder_source_key_residual=False`、`decoder_source_value_residual=False`、`reader_source_residual=False`、query LR scale 0；其余同 TGC-RTA+SAP 配方、`decoder_source_cross_attn=1`、gate 固定 `0.2041241452319315`、`qk_norm=cosine`、`bound_out_unit=1`、`decoder_cross_attn_lr_scale=25`；B=1/g=4/seed42/100 步/schedule_steps=300，从 `p0h_s400.pt` 独立起跑无 resume。
- GPU smoke：修复 smoke 只读输出字段遗漏前，首次 ctrl 42/43 仅 `sca_cos_gate_matches_arm` 因缺 `out["sca_key_mix"]` 失败（模型前向/恒等/门/梯度审计已通过）；补字段并重冻结脚本哈希后 ctrl/cag 各 **43/43 PASS**（记录于 `smoke_fix_note.json` 与 `raw/smoke_failed_first/`，未启动训练、未改机制/门/配方）。模型参数 ctrl `1,121,374,273` / cag `1,121,374,275`（+2 标量 cos_gate_logits）；state key count `3023→3024`；`sca_identity_max_err=0`、`sca_gate_init_max_err=0`、`sca_treatment_effect_norm=.025216`、`sca_message_norm_ratio=1.2555`、`sca_all_invalid_equals_h_max_err=0`；cag gate grad `6.23e-6` 非零有限、LR 组 `decoder_cross_attn` lr=.005；无 optimizer update；`rta_target_mean_count=4`。
- 裁决：**`pilot_fail_stop_100`**（G0 **25/25** PASS、G1 **14/14** PASS、G2 **20/23** FAIL、G3 **7/8** FAIL）。
- 关键读数（ctrl → cag）：
  - val256 语义：raw mean `.437500→.431641`（−0.59pp）、centered mean `.447266→.441406`（−0.59pp），均在 ctrl−5pp 非劣门内；mean_gap `.009766→.009766`；own−other raw `.28410→.28182`、centered `.30956→.30745`（>0）。train256 raw `.47461→.47266`、centered `.47852→.48242` 非劣。
  - source：**own CE `6.090006→6.209377`（+0.119371 > ctrl+0.02，FAIL）**；**zeroattn−own delta `.010257→−.087303`（<0 且 < ctrl−.02，FAIL）**；other−own delta `.016565→.014013`（>0 且 ≥ ctrl−.02 PASS，但下降）。
  - val512 反塌缩：feats finite、dead_dims 0/0；centered PR img `26.422→27.236`、txt `18.004→18.057`；norm per sample img `8.635→8.651`、txt `8.495→8.480`（≤20）；mean_energy_fraction img `.07888→.08797`、txt `.07154→.06607`。
  - 固定目标：shared mean `.11702957→.11739079`（**+0.309% > 1.00× FAIL**）；shared img `+.587%`、txt `+.049%`（≤1.05× PASS）；private mean `.13509303→.13487126`（−0.164%≤1.05× PASS）；private img `+.489%`、txt `−.708%`（≤1.10× PASS）。
  - RTA fit last20（仅记录）：cos mean `.645483→.643994`（−0.001488；img `.627160→.624747`、txt `.663806→.663242`）；MSE mean `.306475→.307612`（+0.001136，略差）。查询范数 `img 2.1977→2.1822`（×0.993）、`txt 2.3042→2.2933`（×0.995）；train log step100 loss `7.3135→7.3496`（step1 两臂同为 `6.1309`）。
  - 门训练行为：`cos_gate_logits=[a=0.0083618, b=-0.161133]`，norm `.16135`；gate 值 `[1.00418, 0.91961]`；`a≈0` 表示逐 token 余弦对齐特征几乎未被使用，`b<0` 使源消息整体缩小约 8%。即便仅 ~8% 全局幅度收缩，own CE 仍 +0.119 且 zeroattn delta 转负，门未保护 CE。
- 关闭依据：G2 `cag_s100_own_ce_noninferior_ctrl_0.02`、`zeroattn_pos`/`zeroattn_noninferior_0.02` FAIL 与 G3 `shared_mean_noninferior_1.00x` FAIL；语义/反塌缩/other−own/private 非劣，但预注册要求全部门通过，故 `pilot_fail_stop_100`。
- 解释边界：单 seed/100 步筛选；Lean 30 条与 screen/smoke 只证有限标量/初始化/边界，不证训练收益。CAG-SM 的 a≈0、b=-0.161 与 own CE/zeroattn 恶化说明当前 decoder 直连源消息与 own CE/reader 路径耦合极敏感，连近全局 8% 幅度收缩也失败；按规则不扩 200/300、不调参、不改初值/门/阈值、不扩 seed、不换名重试当前定义。
- 默认保持 `decoder_source_cos_gate=False`；opt-in 代码与 Lean 保留但关闭；跨模态语义对齐、反塌缩与完整可预测/半可预测/不可预测目标仍未完成。

## <a id="sec-2.2.294"></a>§2.2.294 逐 token 置信度加权 JEPA 目标（Uncertainty-Weighted JEPA，C883 学习头 / C885 闭式反馈关闭）

**1. 动机与 C870 探针依据。** C870 在 C855 独立文本 held-out 切片（rows `[24512,25024)`，512 张图 × 5 captions；修正 `attention_mask=(ids!=pad_id)` 后的 512 行同集对照）上重测单掩码冻结教师 token hidden 可预测性：content-only valid-mask `tok_pos_resid` OOF ridge R² `.3496`，copy baseline `.2989`，位置先验 `.2259`，shuffled-X `.3690` 负值；方差近似分解为 position/template prior 22.6% + masked-view 教师自洽复制 23.1% + ridge 额外线性映射 3.9% + 未能由线性探针解释约 50.4%。残差分析显示未解释部分 effective rank 130.7、pred-error 近正交、集中在稀有 content token（频率≥100 组 residual R² .451；频率=1 组 .210），top-200 token 线性身份解码 top1 18.47% 仅与 position-majority 18.57% 持平；简单 RFF 非线性探针未提高残差 R²。结论：原等权单点余弦目标同时拟合位置/模板/上下文共享分量与高秩、分散、不可约的稀有 content 残差；应让模型显式表达残余不确定性，而不是强行把所有位置压成单点。

**2. 目标定义（默认关闭 opt-in）。** 对每个有效 token \(\ell\)，保留原连续 \(Z\) 目标与 stop-gradient，令归一化预测与归一化目标为 \(\hat p_\ell=p_\ell/\max(\|p_\ell\|_2,\epsilon)\)、\(\hat z_\ell=z_\ell/\max(\|z_\ell\|_2,\epsilon)\)，角误差
\[
e_\ell = 1-\langle \hat p_\ell,\hat z_\ell\rangle = \tfrac12\|\hat p_\ell-\hat z_\ell\|_2^2\in[0,2].
\]
预测器共享 MLP 在输出最终线性层之前额外接一个标量置信度头，输出 logit \(r_\ell\in\mathbb R\)（仅当 `jepa_loss_kind="uncertainty"` 时创建，参数形状 \(h\times1\)，零权、bias 默认 `+8.0`）。置信度权重为
\[
w_\ell = w_{\min} + (1-w_{\min})\,\sigma(r_\ell)\in(w_{\min},1),\qquad w_{\min}=e^{-s_{\max}},
\]
其中 \(\sigma\) 为 logistic，默认 \(s_{\max}=4.0\)（\(w_{\min}\approx0.0183\)），\(\lambda=0.25\)（`jepa_uncertainty_prior`）。逐 token 损失为
\[
\ell_\ell(e_\ell,w_\ell)=w_\ell e_\ell-\lambda\log w_\ell .
\]
训练目标为有效 token 平均
\[
\bar\ell_m=\frac{\sum_{b\ell}a^m_{b\ell}\ell_{b\ell}(e,w)}
{\sum_{b\ell}a^m_{b\ell}},\qquad a^m=\mathrm{valid}_m\land\mathrm{target}_m,
\]
空集合返回与预测相连的零；其余损失、目标 stop-grad、B=1/g=4 累积与 DDP 口径不变。等价地 \(w\) 是点误差的有效权重，\(-\lambda\log w\) 是对低置信度的惩罚；高误差 token 可以降低 \(w\) 以避免强行拟合不可约残差，但 \(w\ge w_{\min}>0\) 保证点误差梯度始终有正下界，防止“把难 token 权重压到 0”的自证忽略（与 §2.2.281 的自证塌缩反例相容）。

**3. 关键性质与边界（Lean `UncertaintyWeightedJepa.lean`）。** 已形式化并通过 `lake build LeanMath` 的核心命题：

- `tokenLoss_nonneg`：\(\lambda\ge0,e\ge0,0<w\le1\Rightarrow \ell_\ell\ge0\)；
- `tokenLoss_eq_zero_iff`：\(\lambda>0,e\ge0,0<w\le1\) 时 \(\ell_\ell=0\iff e=0\land w=1\)；
- `tokenLoss_strictMono_error`：固定 \(w>0\) 时 \(\ell_\ell\) 对误差 \(e\) 严格递增；
- `tokenLoss_weight_one`：\(w=1\Rightarrow\ell_\ell=e\)，即高置信度时精确退化为原余弦损失；
- `tokenLoss_min_at_one_of_le`：若 \(e\le\lambda\)，可行域上最优权重为 \(w=1\)，最小损失为 \(e\)；
- `tokenLoss_ge_unconstrained_optimum`：若 \(e>0\)，任意可行 \(w>0\) 满足 \(\ell(e,\lambda/e)\le\ell(e,w)\)（无约束最优 \(w^*=\lambda/e\)）；
- `tokenLoss_mono_of_weight_threshold`：若 \(\lambda\le e w_1\)，则 \(w\ge w_1\) 上损失关于 \(w\) 非减，因此下界 \(w_{\min}\) 在 \(e\ge\lambda/w_{\min}\) 时达到约束最优；
- `logistic_pos` / `logistic_lt_one` / `confidenceWeight_bounds`：实现中的 logistic 参数化把任意 logit 映射到 \([w_{\min},1]\)（\(0<w_{\min}\le1\)）；
- `tokenLoss_min_at_wmin_of_threshold`：若 \(\lambda\le e w_{\min}\)，则下界 \(w_{\min}\) 在可行域 \([w_{\min},1]\) 上全局最优；
- `tokenLoss_min_at_interior`：若 \(e>\lambda>e w_{\min}\)，则内点 \(w^*=\lambda/e\in(w_{\min},1)\) 在可行域上全局最优；
- `tokenLoss_min_at_clip`：统一证明 \(w^*=\mathrm{clip}(\lambda/e,w_{\min},1)=\max(w_{\min},\min(1,\lambda/e))\) 在可行域 \([w_{\min},1]\) 上全局最优（\(e>0\)）；
- `tokenLoss_at_optimum`：内点最优值闭式 \(\ell(e,\lambda/e)=\lambda(1+\log(e/\lambda))\)；
- `confidenceWeight_strict_bounds` / `confidenceWeight_pos` / `wmin_exp_bounds`：实现参数化的严格界 \(w\in(w_{\min},1)\)、正性，以及 \(w_{\min}=e^{-s_{\max}}\in(0,1)\)（\(s_{\max}>0\)）；
- `tokenLoss_error_lipschitz` / `tokenLoss_error_lower_lipschitz`：误差改变的损失变化满足 \(w_{\min}|e_2-e_1|\le|\ell(e_2,w)-\ell(e_1,w)|\le|e_2-e_1|\)，给出点误差梯度权重的上下界；
- `tokenLoss_hasDerivAt_error` / `tokenLoss_hasDerivAt_weight`：给出导数闭式 \(\partial_e\ell=w\)、\(\partial_w\ell=e-\lambda/w\)。

因此无约束/有界最优权重可写为 \(w^*(e)=\min(1,\max(w_{\min},\lambda/e))\)：低误差 \(e\le\lambda\) 保持原余弦权重 1，高误差 token 被平滑降权，极端误差被限制在 \(w_{\min}\) 而有界梯度。该目标保持 \(Z\) 连续、无离散量化/码本、无 batch 统计、B=1/g=1 与 g=4 逐 token 有定义，GPU 路径仅为标量 logistic/exp/log 与一个小线性头，不需要额外前向或 kernel。

**明确不声称**：本目标不是完整条件分布/多假设采样器；\(\lambda,s_{\max}\)、置信度头结构/初始化、中心化方式与训练步数需要在独立预注册中冻结验证；数学只证有限逐 token 性质，不证优化动力学、置信度校准、稀有 content 语义保留/改善、反塌缩、检索/CE、跨 seed 稳健性或默认收益。风险是模型可能把难 content token 学到高不确定度而降权，故必须在小 batch/远程 pilot 中以语义与源消费门核对，不能仅以训练 mask loss 下降作为收益。

**4. 实现与默认边界（2026-12-23）。** 已按 opt-in 方式实现：`model/config.py` 新增 `jepa_loss_kind="uncertainty"`、`jepa_uncertainty_prior=0.25`、`jepa_uncertainty_s_max=4.0`、`jepa_uncertainty_init_bias=8.0`；`LatentPredictor(..., uncertainty_head=True)` 仅在 `jepa_loss_kind=="uncertainty"` 时创建零权/高偏置标量头（默认模型 state_dict 与旧 ckpt 键不变，init-from 旧 ckpt 允许缺失 `predictor.uncertainty_head.`）；`training/losses.py::jepa_target_loss` 新增 `kind="uncertainty"`，`forward_losses` 输出统计 `jepa_unc_weight_img/txt` 与 `jepa_unc_low_img/txt`；CLI/远程 wrapper 已透传三个字段。`tests/test_jepa_target.py` 覆盖非负/零集/梯度/权重界/配置迁移/头开关/微模型 B=1 前向反向；验证边界包括 CPU 全量测试（C883 screen 冻结日志 `294 passed`）、init-from 旧 ckpt 缺 head 允许从零权/8.0 bias 开始、B=1/g=4 微模型累积 4 microbatch 一步更新有限且 head bias 8→7.99892。

**学习头分支已由 C883 独立 100 步试点关闭（2026-12-23，`pilot_fail_stop_100`）**：预注册冻结配方 ctrl `cosine` vs uwise `uncertainty`（B=1/g=4/seed42/100 步，从 `p0h_s400.pt` 起跑），screen 40/40、GPU 1-step smoke 两臂 25/25 PASS；G0/G1/G2 PASS（val256 raw `−0.586pp`、centered `0.000pp`、source own CE `6.2152→6.0967`、zeroattn−own `−0.0170→+0.0407`、fit cos `+0.00306`），但 G3 fixed shared mean `+0.0596%` 越过严格 `1.00×` 门槛（`0.11907343→0.11914445`，`+7.10e-5`），G4 `uwise_head_learned_bias` 因 bf16 ckpt 在 bias=8.0 处 ULP=0.0625、保存值仍为 8.0 而失败；机制实际未形成有效 downweight（权重全程 `0.99967–0.99991`、low fraction=0，head weight norm 0.45 仅改变 hidden 方向而几乎不改 logit）。按预注册不调参、不放宽门槛、不扩 200 步、不换名重试；`jepa_loss_kind="uncertainty"` 保留为关闭 opt-in，默认仍 `cosine`；证据见 [C883 report](../experiments/2026-12-23_c883-uwise-100-pilot/report.md)。同节第 5 项 `uncertainty_feedback` 是独立无头分支，已由 C885 独立 100 步 pilot 关闭（见下）。

**5. 逐 token 闭式负反馈（`uncertainty_feedback`，同日扩展）。** 为去掉学习式置信度头/初始化 bias，令置信度直接由当前归一化误差反馈得到：
\[
w^*(e)=\operatorname{clip}\!\left(\frac{\lambda}{e},\,w_{\min},\,1\right)
=\max\!\left(w_{\min},\min\!\left(1,\frac{\lambda}{e}\right)\right),\quad e>0,
\]
且 \(w^*(0)=1\)（`e=0` 走 if 分支避免除零）；逐 token 闭环损失为
\[
\ell^{\mathrm{fb}}(e)=\min_{w\in[w_{\min},1]}\bigl(w e-\lambda\log w\bigr)
=\ell(e,w^*(e)).
\]
这是逐 token 负反馈：\(w^*\) 对误差单调不增（高误差自动降置信度、低误差升回 1），边界由 \(w_{\min}\) 与 \(1\) 限定；不创建预测头、不手工设逐 token 置信度、无跨 step 状态/batch 统计。由于 \(w^*(e)\) 用 detach 后的误差计算、梯度只经 \(e\)，由包络/最优性有 \(\partial_e\ell^{\mathrm{fb}}=w^*\in[w_{\min},1]\)，梯度仍有正下界；且 \(\ell^{\mathrm{fb}}\le e\)，对任意可行权重 \(w\) 满足 \(\ell^{\mathrm{fb}}\le\ell(e,w)\)。

Lean 新增 8 条（总 29 条，`UncertaintyWeightedJepa.lean`；`lake build LeanMath` 通过）：
- `feedbackWeight_bounds`（\(w^*(e)\in[w_{\min},1]\)）、`feedbackWeight_eq_clip`、`feedbackWeight_antitone_error`（对误差单调不增，负反馈）；
- `feedbackLoss_eq_opt`（闭环值等于约束最优）、`feedbackLoss_nonneg`、`feedbackLoss_eq_zero_iff`（仅 \(e=0\) 为零）、`feedbackLoss_minimizes`（对所有可行权重最小）、`feedbackLoss_le_error`（不超过原 cosine 误差）。

实现：`jepa_loss_kind="uncertainty_feedback"`，复用 `prior`（默认 0.25）与 `s_max`（默认 4，\(w_{\min}=e^{-s_{\max}}\)），不创建 `uncertainty_head`，不读 `init_bias`；`training/losses.py::jepa_feedback_weight` 返回 `(w,e)`，`jepa_target_loss` 支持该 kind，`forward_losses` 输出同名权重统计。`tests/test_jepa_target.py` 增 2 项（权重/损失性质与无头微模型 B=1 前向反向），CPU 全量 `293 passed`；B=1/g=4 无头微模型 4 microbatch 累积一步冒烟通过（有限、权重统计正常）。边界：这是**瞬时闭式**负反馈，不是跨 step EMA 状态反馈；仍可能对持续高误差 token 降权至 \(w_{\min}\)，需要预注册实验核对语义/源消费与自证塌缩风险；默认仍 `cosine`。


**6. 闭式反馈分支已由 C885 独立 100 步试点关闭（2026-12-23，`pilot_fail_stop_100`）。** 预注册冻结配方 ctrl `cosine` vs ufb `uncertainty_feedback`（prior=.25、s_max=4，无学习头；B=1/g=4/seed42/100 步，从 `p0h_s400.pt` 起跑），screen 42/42、GPU 1-step smoke 两臂 29/29 PASS；G0 21/21、G1 14/14、G3 8/8、G4 22/22 PASS，G2 20/23 FAIL：source own CE `6.131116→6.349640`（+0.218524 > ctrl+0.02）、zeroattn−own `+0.089260→−0.082801`（转负且低于 ctrl−0.02），另 `ufb_s100_zeroattn_pos` 同项失败；语义 val256 raw `0.410156→0.410156`（持平）、centered `0.453125→0.455078`（+0.2pp）、fixed shared `−1.384%`/private `−3.546%` 改善、fit last20 cos `+0.001613`/MSE `−0.001960`，weights 范围 `[.464,1]` 但 last10 img/txt `.99935/1.0`、low last10=0；两臂无 head/无额外 state。结论：逐 token 置信度加权 JEPA 的 `uncertainty`（C883）与 `uncertainty_feedback`（C885）两个分支均在 100 步失败关闭，默认仍 `jepa_loss_kind="cosine"`，不调参/不放宽门槛/不扩 200 步/不换名重试；证据见 [C885 report](../experiments/2026-12-23_c885-ufb-100-pilot/report.md)。
