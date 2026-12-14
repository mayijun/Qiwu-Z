import Mathlib
import LeanMath.AntiCollapse.SecondOrder.JointCrossMoments

/-! # C264: detached paired-memory ridge bridge (DEV)

Minimal finite-real facts for a ridge regression built from paired rows:

1. `A = XᵀX + λI` is positive definite for `λ > 0`, hence invertible;
2. in one coordinate, the ridge training objective is strictly convex and its
   minimizer is the explicit unique solution;
3. a singleton centered within-block cross moment is zero, reusing J2.

These statements do NOT prove:
- general matrix normal-equation uniqueness (the scalar theorem only covers d=1);
- that a FIFO represents IID data or that old rows match the current encoder;
- nonzero encoder parameter gradients, Adam reachability, convergence,
  semantic alignment, DDP execution, checkpoint correctness or training gain;
- that a detached bridge prevents collapse or cannot be absorbed by a head.
-/

namespace PairedRidgeBridge

open BigOperators Finset

noncomputable section

/-- `XᵀX + λI` is positive definite over real square matrices. -/
theorem ridgeGram_posDef {n d : ℕ} (X : Matrix (Fin n) (Fin d) ℝ)
    {lam : ℝ} (hlam : 0 < lam) :
    (Matrix.transpose X * X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)).PosDef := by
  apply Matrix.PosDef.of_dotProduct_mulVec_pos
  · ext i j
    simp [Matrix.conjTranspose, Matrix.transpose_apply, Matrix.mul_apply]
  · intro x hx
    have hstar : star x = x := by
      funext i
      simp
    rw [hstar]
    obtain ⟨j, hj⟩ := Function.ne_iff.mp hx
    have hxx : 0 < ∑ i, x i * x i :=
      lt_of_lt_of_le (mul_self_pos.mpr hj)
        (Finset.single_le_sum (fun i _ => mul_self_nonneg (x i))
          (Finset.mem_univ j))
    have hpsd : (Matrix.transpose X * X).PosSemidef :=
      Matrix.posSemidef_conjTranspose_mul_self X
    have hnonneg : 0 ≤ dotProduct x ((Matrix.transpose X * X).mulVec x) := by
      simpa [hstar] using hpsd.dotProduct_mulVec_nonneg x
    have hmain :
        dotProduct x ((Matrix.transpose X * X +
          lam • (1 : Matrix (Fin d) (Fin d) ℝ)).mulVec x)
          = dotProduct x ((Matrix.transpose X * X).mulVec x)
            + lam * ∑ i, x i * x i := by
      rw [Matrix.add_mulVec]
      have hcoord : ∀ i,
          ((X.transpose * X).mulVec x +
            (lam • (1 : Matrix (Fin d) (Fin d) ℝ)).mulVec x) i
          = (X.transpose * X).mulVec x i + lam * x i := by
        intro i
        simp only [Pi.add_apply]
        congr 1
        change dotProduct ((lam • (1 : Matrix (Fin d) (Fin d) ℝ)) i) x = lam * x i
        simp [dotProduct, Matrix.one_apply, smul_eq_mul, mul_ite]
      unfold dotProduct
      apply Eq.trans (Finset.sum_congr rfl (fun i _ => by rw [hcoord i]))
      rw [Finset.sum_congr rfl (fun i _ => mul_add _ _ _)]
      rw [Finset.sum_add_distrib]
      congr 1
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [hmain]
    nlinarith [mul_pos hlam hxx]

/-- Positive-definite ridge Gram matrix is invertible. -/
theorem ridgeGram_isUnit {n d : ℕ} (X : Matrix (Fin n) (Fin d) ℝ)
    {lam : ℝ} (hlam : 0 < lam) :
    IsUnit (Matrix.transpose X * X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)) :=
  (ridgeGram_posDef X hlam).isUnit

/-- One-dimensional ridge residual objective around the normal equation. -/
def scalarObjective (a b lam w : ℝ) : ℝ :=
  (a * w - b) ^ 2 + lam * w ^ 2

/-- Completing the square in the scalar ridge objective. -/
theorem scalarObjective_eq_square_plus (a b lam w : ℝ) (hlam : 0 < lam) :
    scalarObjective a b lam w
      = (a ^ 2 + lam) * (w - a * b / (a ^ 2 + lam)) ^ 2
        + lam * b ^ 2 / (a ^ 2 + lam) := by
  have hden : a ^ 2 + lam ≠ 0 := by nlinarith [sq_nonneg a]
  unfold scalarObjective
  field_simp
  ring

/-- The scalar ridge solution minimizes the objective. -/
theorem scalarObjective_min (a b lam w : ℝ) (hlam : 0 < lam) :
    scalarObjective a b lam (a * b / (a ^ 2 + lam))
      ≤ scalarObjective a b lam w := by
  rw [scalarObjective_eq_square_plus a b lam w hlam,
    scalarObjective_eq_square_plus a b lam
      (a * b / (a ^ 2 + lam)) hlam]
  have hnonneg : 0 ≤ (a ^ 2 + lam) * (w - a * b / (a ^ 2 + lam)) ^ 2 :=
    mul_nonneg (by nlinarith [sq_nonneg a]) (sq_nonneg _)
  simpa using hnonneg

/-- Equality at the scalar minimizer forces the parameter to equal the unique
explicit solution. -/
theorem scalarObjective_eq_min_iff (a b lam w : ℝ) (hlam : 0 < lam) :
    scalarObjective a b lam w
        = scalarObjective a b lam (a * b / (a ^ 2 + lam))
      ↔ w = a * b / (a ^ 2 + lam) := by
  rw [scalarObjective_eq_square_plus a b lam w hlam,
    scalarObjective_eq_square_plus a b lam
      (a * b / (a ^ 2 + lam)) hlam]
  have hpos : 0 < a ^ 2 + lam := by nlinarith [sq_nonneg a]
  constructor
  · intro h
    have hsq : (w - a * b / (a ^ 2 + lam)) ^ 2 = 0 := by
      nlinarith
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp hsq)
  · intro h
    subst w
    rfl

/-- Reuse J2: one paired row gives zero within-block centered cross moment. -/
theorem singleton_cross_zero {n dI dT : ℕ}
    (u : Fin n → (Fin dI → ℝ)) (v : Fin n → (Fin dT → ℝ))
    (i : Fin n) (p : Fin dI) (q : Fin dT) :
    JointCrossMoments.crossOn {i} u v p q = 0 :=
  JointCrossMoments.crossOn_singleton u v i p q

end

end PairedRidgeBridge
