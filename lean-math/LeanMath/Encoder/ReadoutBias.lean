import Mathlib

/-! # 读出截距：类偏置分解、中心化等价与 argmax 不变性

对应 `math/dev.md` §2.2.103 的命题 R1–R3。设 pooled 特征 \(x\)、文本均值
\(\mu\)、残差 \(r=x-\mu\)、冻结锚行 \(w_c\)。点积读出
\(\ell_c(x)=\langle x,w_c\rangle\) 满足

\[
\ell_c(\mu+r)=\underbrace{\langle\mu,w_c\rangle}_{b_c}+\underbrace{\langle r,w_c\rangle}_{s_c(r)} .
\]

\(b_c\) 只依赖类、不依赖样本，是**类偏置**。三条结论：

* **R1 分解**：`logit_add_mean_eq_bias_add`，\(\ell_c(\mu+r)=b_c+s_c(r)\)。
* **R2 中心化＝减偏置**：`centered_logit_eq_logit_sub_bias`，
  \(\langle x-\mu,w_c\rangle=\ell_c(x)-b_c\)。因此"特征中心化"与"逐类截距修正"
  在点积读出下是同一件事（不是两件事）。
* **R3 argmax 不变性**：若 \(b_c\) 与类无关（偏置退化为常数），则加回 \(b\)
  不改变任意两类之间的比较（`add_const_compare`），从而不改变 argmax。
  反之若 \(b_c\) 随类变化，\(\ell\) 与 \(s\) 的 argmax 可以不同——这正是
  CE 拟合锚在**未中心化**读出上读到机会附近的代数原因，而残差侧的类信号
  一直存在。

边界：只做点积代数。**不**涉及 cosine 归一化后的近似、不涉及有限样本估计
误差、不涉及 \(b_c\) 的经验估计（用训练流均值或逐类 logits 均值）、也不
声称任何具体读数。argmax 只以"两两比较不变"的形式陈述，不构造 `argmax`
算子（避免有限类型上的选择依赖）。
-/

namespace ReadoutBias

open Matrix

variable {n : Type*} [Fintype n]

/-- R1：点积读出把均值项分离成类偏置 \(b_c\) 与残差项 \(s_c(r)\)。 -/
theorem logit_add_mean_eq_bias_add (mu r w : n → ℝ) :
    (mu + r) ⬝ᵥ w = mu ⬝ᵥ w + r ⬝ᵥ w := by
  simp [dotProduct, Finset.sum_add_distrib, add_mul]

/-- R2：中心化读出恰等于点积读出减去类偏置。 -/
theorem centered_logit_eq_logit_sub_bias (mu x w : n → ℝ) :
    (x - mu) ⬝ᵥ w = x ⬝ᵥ w - mu ⬝ᵥ w := by
  simp [dotProduct, Finset.sum_sub_distrib, sub_mul]

/-- R3（两两形式）：偏置与类无关时，加上它不改变任意两类 logits 的大小关系。 -/
theorem add_const_compare (b s₁ s₂ : ℝ) :
    b + s₁ ≤ b + s₂ ↔ s₁ ≤ s₂ :=
  add_le_add_iff_left b

/-- R3′：同一行上"同一常数加回不影响比较"的措辞（供 §2.2.103 引用）。 -/
theorem argmax_agree_of_const_bias (b : ℝ) (s : ι → ℝ) (c₁ c₂ : ι) :
    (b + s c₁ ≤ b + s c₂) ↔ (s c₁ ≤ s c₂) :=
  add_le_add_iff_left b

end ReadoutBias
