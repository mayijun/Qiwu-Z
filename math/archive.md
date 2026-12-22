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


## 2026-12-22 归档整理迁入

> 本批从 [dev.md](dev.md) 迁入已明确关闭/否定/停止的章节（C813/C817 等后续线、早期词锚/谱带/旁路/CE 候选等）；保留原文与 `sec-` 锚点，dev.md 留指针。

<a id="sec-2.2.262"></a>
#### 2.2.262 可预测性分级的 fiber 联合/分布几何目标：新数学线推导大纲（DEV；C813 探针全负，候选推导/实现停止）

> **状态更新（2026-12-21，C813 权威完整运行）**：预注册冻结特征探针已完成，裁决 `pg_fiber_all_candidates_negative`，PG-JS/PG-FCL/PG-DO 均不晋级；按本节 Q5 停止在同一冻结数据上继续修补目标函数，候选专属推导、Lean 与训练损失实现均不启动。详见本节末“C813 探针结论”与 [C813 README](../experiments/2026-12-21_c813-pg-fiber-joint-probe/README.md)。§2.2.263/§2.2.264 已完成的有限代数/Lean 仍只是候选无关或局部代数凭据，不构成经验有效性或训练授权。

> **状态（2026-12-21）**：本节是按 2026-12-21 路线建立的**推导大纲**，不是已完成推导，也不授权实现训练损失。触发线索之一是外部社区复现 Roll-JEPA（时间分解短转移 + 终点约束 + 消费者监督、部署移除 predictor），但本项目当前是 B=1 图文共享 Z、无动作/时间条件，故只借鉴“联合/终点约束与消费者监督”的方法论，不移植其动作 rollout 配方；其 96.7% LIBERO 自报结果不是本线证据。正式推导（P1–P8）、Lean 核心命题、全折冻结特征探针与新预注册全部通过前，不新增生产损失、不改默认、不新增 `tests/` 测试。当前 C812 预注册（WC-RTA 长程 + cap on/off 配对）不受本节修改，也不与本节候选混臂。**进度（2026-12-21 晚）**：候选无关的 P1/P2/P3 加权脊柱有限代数已完成并通过 Lean，见 [§2.2.263](dev.md#sec-2.2.263)（`PredictabilityGradedJoint.lean`，`lake build` 通过）；候选 B/C 与 P4–P8 仍按本大纲待完成，本节其余“计划/待证”表述不因此升级为已证。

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
