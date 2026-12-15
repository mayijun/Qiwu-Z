import Mathlib

/-! # Patch-color softmax objective: exact binary gap and a counterexample

DEV §3.19.8.15, S20a.  The first draft claimed that, for two orthogonal unit
region directions `u_c`, the normalized color-word vector `u_c` is the unique
global minimizer of the cross-entropy.  That is false.  This file proves only
the narrow correction needed before any training proposal:

* for two classes with logits `(g, 0)`, CE is `log (1 + exp (-g))`;
* it strictly decreases as the correct-class margin `g` increases;
* in particular margin `sqrt 2` has lower loss than margin `1`.

The explicit `sqrt 2` vector construction and its gradient formula are not
formalized here.  No semantic convergence, patch separability, small-batch
stability, decoder use, or global optimality theorem is claimed.
-/

namespace PatchColorObjective

/-- Binary cross-entropy for correct logit `g` and competitor logit `0`. -/
noncomputable def binaryGapLoss (g : ℝ) : ℝ :=
  Real.log (1 + Real.exp (-g))

theorem binaryGapLoss_eq_softmax_ce (g : ℝ) :
    binaryGapLoss g = Real.log (Real.exp g + 1) - g := by
  rw [binaryGapLoss]
  have hpos : 0 < Real.exp g + 1 := by positivity
  have hexp : Real.exp g ≠ 0 := Real.exp_ne_zero g
  rw [show 1 + Real.exp (-g) = (Real.exp g + 1) / Real.exp g by
    rw [Real.exp_neg]
    field_simp [hexp]]
  rw [Real.log_div (by positivity) hexp]
  rw [Real.log_exp]

theorem binaryGapLoss_strictAnti : StrictAnti binaryGapLoss := by
  intro a b hab
  unfold binaryGapLoss
  apply Real.log_lt_log (by positivity)
  have h := Real.exp_strictMono (neg_lt_neg hab)
  linarith

theorem sqrtTwo_loss_lt_one_loss :
    binaryGapLoss (Real.sqrt 2) < binaryGapLoss 1 := by
  apply binaryGapLoss_strictAnti
  have h1 : (1 : ℝ) < 2 := by norm_num
  have := Real.sqrt_lt_sqrt (by positivity) h1
  simpa using this

/-- At the region centroid itself the margin is `1/τ`; this identity does not
say that the centroid minimizes CE. -/
theorem centroid_margin (τ : ℝ) (hτ : 0 < τ) :
    (1 / τ) * τ = 1 := by
  field_simp [hτ.ne']

end PatchColorObjective
