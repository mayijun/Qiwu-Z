# 已否定、禁止与纯历史数学理论（archive）

> 本文件只保存**明确否定、违反硬约束、已排除、被替代或仅用于追溯历史实现**的理论。这里的内容原则上不作为可继续开发的候选，也不得作为当前代码契约或收敛保证。
>
> 暂时未启用但仍有使用可能、尚未证伪或仍有开放问题的理论在 [DEV 数学分支](dev.md)。重新研究 archive 中的方向需要新的证据或新的数学提案，不能直接恢复旧结论。返回 [math.md 索引](../math.md)。
>
> **2026-12-14 整理记录**：本批从 active.md 迁入 §2.2.25、§2.2.29、§2.2.32、§2.2.33、§2.2.34、§2.2.36，从 dev.md 迁入 §2.2.47、§2.2.48、§2.2.50、§2.2.51、§2.2.52、§2.2.56、§2.2.71。准入依据均为正文自身明确否定/停止/排除该方向，而不是仅因默认关闭；原文件保留锚点指针。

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
