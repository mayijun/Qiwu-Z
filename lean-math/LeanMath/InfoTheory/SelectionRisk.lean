import Mathlib

/-!
DEV §2.2.124.2 / v63：多备用选择的联合风险界（union bound）。

$n$ 个备用各自用 $\delta/n$ 的置信度给 $\bar\sigma_i$。若每个"$\sigma_i$ 未
被覆盖"的事件质量 $\le \alpha/n$，则**至少一个未被覆盖**的质量 $\le\alpha$：

$$\mu\Big(\bigcup_i A_i\Big)\le\sum_i\mu(A_i)\le n\cdot\frac{\alpha}{n}=\alpha .$$

这就是"挑最小的 $\hat\sigma$ 之后必须做多重比较修正"的全部依据（v63 实测：
裸 $\delta$ 时 $n$=4 的覆盖率从 .95 掉到 .81–.84，Šidák $\delta/n$ 回到
.95–.98）。

边界：只覆盖有限族与一般可测空间上的并集界；不证 $\bar\sigma$ 本身的分布、
探针独立性、选择规则的最优性或寿命收益。
-/

open MeasureTheory

namespace SelectionRisk

variable {Ω ι : Type*} [MeasurableSpace Ω] [Fintype ι] [Nonempty ι]

/-- 有限族上的选择风险界：每个事件 $\le\alpha/n$ ⇒ 并集 $\le\alpha$。 -/
theorem selection_risk_le (μ : Measure Ω) (A : ι → Set Ω) {α : ENNReal}
    (h : ∀ i, μ (A i) ≤ α / (Fintype.card ι : ENNReal)) :
    μ (⋃ i, A i) ≤ α := by
  have hcard : (Fintype.card ι : ENNReal) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  have hcard_top : (Fintype.card ι : ENNReal) ≠ ⊤ := by simp
  calc μ (⋃ i, A i) = μ (⋃ i ∈ (Finset.univ : Finset ι), A i) := by simp
    _ ≤ ∑ i ∈ (Finset.univ : Finset ι), μ (A i) := measure_biUnion_finset_le _ _
    _ ≤ ∑ _i ∈ (Finset.univ : Finset ι), α / (Fintype.card ι : ENNReal) := by
      apply Finset.sum_le_sum
      intro i _
      exact h i
    _ = α := by
      rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_comm]
      exact ENNReal.div_mul_cancel hcard hcard_top

/-- 单候选退化：$n=1$ 时无需修正（$\alpha/1=\alpha$）。 -/
theorem single_candidate (μ : Measure Ω) (A : Set Ω) {α : ENNReal}
    (h : μ A ≤ α) : μ A ≤ α := h

end SelectionRisk
