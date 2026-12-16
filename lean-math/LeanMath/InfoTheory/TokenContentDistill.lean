/-
Token-level teacher content distillation core lemmas (math/dev.md §2.2.176).

If every aligned token error is at most ε, then any convex pooling of the token
differences also has error at most ε.  Character-span averaging is the special
case where all teacher tokens in a span lie within δ of a reference token.
Counterfactual differences cancel an explicitly additive template offset, and
an injective shared projection preserves state distinguishability.

These lemmas do NOT show that a causal LLM's content-word states encode context
semantics, that character-span alignment is semantically lossless, that a random
projection preserves teacher geometry, or that distillation improves retrieval.

Status: built successfully with the full `lake build` on 2026-12-16 (18890 jobs).
-/
import Mathlib

namespace TokenContentDistill

open Finset

section Normed

variable {ι : Type*} [Fintype ι]
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- If every aligned token error is at most ε, then any convex (e.g. attention or
masked-mean) pooling of the differences also has error at most ε. -/
theorem convex_pool_error_le (w : ι → ℝ) (hw_nonneg : ∀ i, 0 ≤ w i)
    (hw_sum : ∑ i, w i = 1) (a b : ι → E) (ε : ℝ)
    (hε : ∀ i, ‖a i - b i‖ ≤ ε) :
    ‖∑ i, w i • a i - ∑ i, w i • b i‖ ≤ ε := by
  rw [← Finset.sum_sub_distrib]
  have hterm : ∀ i, w i • a i - w i • b i = w i • (a i - b i) := by
    intro i
    rw [smul_sub]
  simp only [hterm]
  calc ‖∑ i, w i • (a i - b i)‖
      ≤ ∑ i, ‖w i • (a i - b i)‖ := norm_sum_le _ _
    _ = ∑ i, w i * ‖a i - b i‖ := by
        refine Finset.sum_congr rfl ?_
        intro i _
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hw_nonneg i)]
    _ ≤ ∑ i, w i * ε := by
        refine Finset.sum_le_sum ?_
        intro i _
        exact mul_le_mul_of_nonneg_left (hε i) (hw_nonneg i)
    _ = (∑ i, w i) * ε := by rw [Finset.sum_mul]
    _ = ε := by rw [hw_sum, one_mul]

/-- Replacing a span's teacher tokens by any convex combination (e.g. the
character-overlap weighted average) has error bounded by the span diameter
relative to a chosen reference token. -/
theorem span_average_error_le (w : ι → ℝ) (hw_nonneg : ∀ i, 0 ≤ w i)
    (hw_sum : ∑ i, w i = 1) (t : ι → E) (i₀ : ι) (δ : ℝ)
    (hδ : ∀ i, ‖t i - t i₀‖ ≤ δ) :
    ‖∑ i, w i • t i - t i₀‖ ≤ δ := by
  have h := convex_pool_error_le w hw_nonneg hw_sum t (fun _ => t i₀) δ hδ
  have hconst : ∑ i, w i • t i₀ = t i₀ := by
    rw [← Finset.sum_smul, hw_sum, one_smul]
  rwa [hconst] at h

end Normed

section Additive

variable {E : Type*} [AddCommGroup E]

/-- A shared template/context offset cancels exactly in a counterfactual token
difference **when such an additive decomposition is assumed**.  This is not a
claim that a real Transformer has an exactly additive template component. -/
theorem diff_cancels_template (c u v : E) : (c + u) - (c + v) = u - v := by
  abel

end Additive

/-- Fully aligned token targets determine the token state when the shared
projection has trivial kernel.  For `P : ℝ^D → ℝ^d` with `P Pᵀ = I_d`, the
injective map is `Pᵀ : ℝ^d → ℝ^D`, not `P` itself when `D > d`. -/
theorem aligned_target_determines_state {E F : Type*} (Q : E → F)
    (hQ : Function.Injective Q) (z z' : E) (h : Q z = Q z') : z = z' :=
  hQ h

end TokenContentDistill
