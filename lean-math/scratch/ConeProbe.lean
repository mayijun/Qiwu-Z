import Mathlib

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

example (R : E →ₗᵢ[ℝ] E) (a : E) : ⟪R a, a⟫_ℝ = ⟪R a, a⟫_ℝ := rfl

example (x y : E) : ‖x - y‖ ^ 2 = ‖x‖ ^ 2 - 2 * ⟪x, y⟫_ℝ + ‖y‖ ^ 2 := by
  rw [norm_sub_sq_real]
