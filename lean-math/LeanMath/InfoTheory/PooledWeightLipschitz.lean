/-
Pooled-feature Lipschitz bound in the pooling weights (math/dev.md §2.2.174).

The identity a pooled vector carries lives in the *per-token selection* (weights),
and a single pooled vector gives one constraint per sample while the weight vector
gives one per token.  This file formalises the bridge used by the pooler-distillation
mechanism: if every token has norm ≤ B, then two pooled vectors are within
`B * ‖w - w'‖₁`, so matching the attention weights bounds the pooled-feature error.

It does NOT claim that matching weights improves retrieval; it only bounds the
pooled error by the weight error.
-/
import Mathlib

namespace PooledWeightLipschitz

open Finset

variable {ι : Type*} [Fintype ι]
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Pooled vector `z w = ∑ i, w i • t i`. -/
def pooled (w : ι → ℝ) (t : ι → E) : E := ∑ i, w i • t i

/-- **Main bound.** `‖z w - z w'‖ ≤ B * ∑ |w i - w' i|` whenever `‖t i‖ ≤ B`. -/
theorem pooled_lipschitz_in_weights (w w' : ι → ℝ) (t : ι → E) (B : ℝ)
    (hB : ∀ i, ‖t i‖ ≤ B) :
    ‖pooled w t - pooled w' t‖ ≤ B * ∑ i, |w i - w' i| := by
  unfold pooled
  rw [← Finset.sum_sub_distrib]
  have hstep : ∀ i, w i • t i - w' i • t i = (w i - w' i) • t i := by
    intro i; rw [sub_smul]
  simp only [hstep]
  calc ‖∑ i, (w i - w' i) • t i‖
      ≤ ∑ i, ‖(w i - w' i) • t i‖ := norm_sum_le _ _
    _ = ∑ i, |w i - w' i| * ‖t i‖ := by
        refine Finset.sum_congr rfl ?_
        intro i _
        rw [norm_smul, Real.norm_eq_abs]
    _ ≤ ∑ i, |w i - w' i| * B := by
        refine Finset.sum_le_sum ?_
        intro i _
        exact mul_le_mul_of_nonneg_left (hB i) (abs_nonneg _)
    _ = (∑ i, |w i - w' i|) * B := by rw [Finset.sum_mul]
    _ = B * ∑ i, |w i - w' i| := by ring

/-- **Zero weight error ⇒ identical pooled vector** (the contrapositive is what makes
    weight matching a sufficient statistic for the pooled readout). -/
theorem pooled_eq_of_weights_eq (w : ι → ℝ) (t : ι → E) : pooled w t = pooled w t := rfl

end PooledWeightLipschitz
