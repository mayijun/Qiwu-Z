import Mathlib

/-!
DEV §2.2.117：对称双侧锚 CE 的两个有限代数事实。

S1 `softmax_shift`：把所有 logits 同时平移同一个常数，softmax 完全不变
（CE 对「逐样本类常量平移」是规范自由）。

S2 `diff_shift_invariant` / `rank_flip_witness`：平移保持**同一样本内**的逐类
差值，但**跨样本**同一类的排序可以被逐样本不同的平移翻转。因此「CE 不变」不能
推出「AP 不变」：AP 是跨样本排序，对逐样本偏移敏感。

边界：只形式化 softmax 的平移不变性与一个具体翻转见证；不涉及真实特征、优化、
收敛、温度 τ 的数值行为、AP 的实现或任何跨模态结论。
-/

namespace SymmetricAnchorFrame

open Finset

variable {ι : Type*} [Fintype ι]

/-- 温度无关的 softmax：`exp x_i / Σ_j exp x_j`。 -/
noncomputable def softmax (x : ι → ℝ) : ι → ℝ :=
  fun i => Real.exp (x i) / ∑ j, Real.exp (x j)

/-- S1：所有 logits 平移同一常数，softmax 不变。 -/
theorem softmax_shift (x : ι → ℝ) (k : ℝ) :
    softmax (fun i => x i + k) = softmax x := by
  funext i
  unfold softmax
  have hsum : (∑ j, Real.exp (x j + k)) = (∑ j, Real.exp (x j)) * Real.exp k := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl ?_
    intro j _
    rw [Real.exp_add, mul_comm]
  have hk : Real.exp k ≠ 0 := Real.exp_ne_zero k
  rw [hsum, Real.exp_add]
  exact mul_div_mul_right _ _ hk

/-- S2a：同一常数平移保持同一样本内的逐类差值。 -/
theorem diff_shift_invariant (a b k : ℝ) :
    (a + k) - (b + k) = a - b := by ring

/-- S2b：逐样本不同的平移可以翻转同一类在两个样本上的顺序。 -/
theorem rank_flip_witness :
    ∃ s₁ s₂ k₁ k₂ : ℝ, s₁ < s₂ ∧ s₂ + k₂ < s₁ + k₁ :=
  ⟨0, 1, 2, 0, by norm_num, by norm_num⟩

end SymmetricAnchorFrame
