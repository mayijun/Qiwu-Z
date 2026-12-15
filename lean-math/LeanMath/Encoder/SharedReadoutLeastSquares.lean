import LeanMath.Decoder.SemanticSlotRank

/-! # Shared versus separate linear readouts (DEV §3.19.8.16, S21b/c)

For fixed codes `Xi/Xt` and same-modality teacher targets `Pi/Pt`, the shared
readout family `(A,A)` is a subfamily of all pairs `(Ai,At)`.  Therefore, if
`Ai⋆` and `At⋆` are individual minimizers, their total error is no larger than
the error of any shared `A`.

This file proves only that comparison.  It does not prove existence or
uniqueness of minimizers, the ridge normal equations, held-out generalization,
a common output-column space, native-Z alignment, semantic agreement, or SGD
reachability.  In particular, `Ai⋆ ≠ At⋆` for one selected pair does not by
itself prove that no common minimizer exists in the nonunique λ=0 case.
-/

open Matrix

namespace SharedReadoutLeastSquares

open SemanticSlotRank

variable {n d m : ℕ}

/-- Squared Frobenius error for one modality with readout `A : m × d`. -/
noncomputable def readoutError
    (X : Matrix (Fin n) (Fin d) ℝ)
    (P : Matrix (Fin n) (Fin m) ℝ)
    (A : Matrix (Fin m) (Fin d) ℝ) : ℝ :=
  frobSq (P - X * Aᵀ)

/-- Separate minimizers beat every shared readout, assuming each side is
optimal over its own readout family. -/
theorem separate_min_le_shared_of_individual_optimal
    (Xi Xt : Matrix (Fin n) (Fin d) ℝ)
    (Pi Pt : Matrix (Fin n) (Fin m) ℝ)
    (Ai At : Matrix (Fin m) (Fin d) ℝ)
    (hI : ∀ B, readoutError Xi Pi Ai ≤ readoutError Xi Pi B)
    (hT : ∀ B, readoutError Xt Pt At ≤ readoutError Xt Pt B)
    (A : Matrix (Fin m) (Fin d) ℝ) :
    readoutError Xi Pi Ai + readoutError Xt Pt At ≤
      readoutError Xi Pi A + readoutError Xt Pt A := by
  exact add_le_add (hI A) (hT A)

end SharedReadoutLeastSquares
