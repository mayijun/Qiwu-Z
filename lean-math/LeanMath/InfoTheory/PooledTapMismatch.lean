/-
Pooled-tap operating-point mismatch (math/dev.md §2.2.172).

The repo's pooled-side losses read the JEPA *masked* forward, while export and
deployment read the *unmasked* forward.  This file formalises the elementary
fact behind "train on the deployment distribution instead": for a bounded loss
`f` and two finite distributions `p`, `q`, the difference of expected losses is
bounded by the L1 distance of the distributions times the sup-norm of the loss,
and it vanishes identically when the two distributions agree.

What this does NOT say: that the deployment risk is small.  It only says the
*mismatch* term disappears, i.e. the extra term introduced by training on a
different operating point is zero once the two distributions coincide.
-/
import Mathlib

namespace PooledTapMismatch

open Finset

variable {ι : Type*} [Fintype ι]

/-- L1 distance of two finite probability weights. -/
def l1 (p q : ι → ℝ) : ℝ := ∑ x, |p x - q x|

/-- Expected value of `f` under the weight `p`. -/
def expect (p f : ι → ℝ) : ℝ := ∑ x, p x * f x

/-- **T1 (mismatch bound).**  For any bounded `f` (`|f| ≤ B` on the support where the
    weights differ) the difference of expectations is bounded by `l1 p q * B`. -/
theorem tap_mismatch_bound (p q f : ι → ℝ) (B : ℝ)
    (hf : ∀ x, p x ≠ q x → |f x| ≤ B) :
    |expect p f - expect q f| ≤ l1 p q * B := by
  have hdiff : expect p f - expect q f = ∑ x, (p x - q x) * f x := by
    simp only [expect, sub_mul, Finset.sum_sub_distrib]
  rw [hdiff]
  calc |∑ x, (p x - q x) * f x|
      ≤ ∑ x, |(p x - q x) * f x| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ x, |p x - q x| * |f x| := by
        refine Finset.sum_congr rfl ?_
        intro x _
        rw [abs_mul]
    _ ≤ ∑ x, |p x - q x| * B := by
        refine Finset.sum_le_sum ?_
        intro x _
        by_cases h : p x = q x
        · simp [h]
        · exact mul_le_mul_of_nonneg_left (hf x h) (abs_nonneg _)
    _ = l1 p q * B := by
        rw [l1, Finset.sum_mul]

/-- **T2 (no mismatch when the operating points agree).**  If `p = q` the mismatch term
    is exactly zero, so training risk equals deployment risk for every `f`. -/
theorem tap_mismatch_vanishes (p f : ι → ℝ) :
    expect p f - expect p f = 0 ∧ l1 p p = 0 := by
  refine ⟨sub_self _, ?_⟩
  simp [l1]

/-- **T3 (bound is attained by a sign loss).**  The sup-norm factor cannot be dropped:
    for the loss `f x = if q x ≤ p x then B else -B` the bound is tight in the sense that
    `expect p f - expect q f = B * ∑ |p x - q x|` up to the sign convention.  This is the
    discrete counterpart of "the mismatch is the TV distance times the loss scale". -/
theorem tap_mismatch_sign_tight (p q : ι → ℝ) (B : ℝ) (hB : 0 ≤ B) :
    ∃ f : ι → ℝ, (∀ x, |f x| ≤ B) ∧
      expect p f - expect q f = B * l1 p q := by
  classical
  refine ⟨fun x => if q x ≤ p x then B else -B, ?_, ?_⟩
  · intro x
    by_cases h : q x ≤ p x <;> simp [h, abs_of_nonneg hB]
  · have hterm : ∀ x, (p x - q x) * (if q x ≤ p x then B else -B) = B * |p x - q x| := by
      intro x
      by_cases h : q x ≤ p x
      · have hnn : 0 ≤ p x - q x := sub_nonneg.mpr h
        simp [h, abs_of_nonneg hnn, mul_comm]
      · have hneg : p x - q x < 0 := sub_neg.mpr (not_le.mp h)
        simp [h, abs_of_neg hneg]
        ring
    have : expect p (fun x => if q x ≤ p x then B else -B)
             - expect q (fun x => if q x ≤ p x then B else -B)
           = ∑ x, (p x - q x) * (if q x ≤ p x then B else -B) := by
      simp only [expect, sub_mul, Finset.sum_sub_distrib]
    rw [this, Finset.sum_congr rfl (fun x _ => hterm x), ← Finset.mul_sum, l1]

end PooledTapMismatch
