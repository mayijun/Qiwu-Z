import Mathlib

open Matrix

variable {d : Type*} [Fintype d] [DecidableEq d]

example (C E1 E2 E3 : Matrix d d ℝ) (h : (E1 * E2) * E3 = 1) :
    (C * E1) * E2 * E3 = C := by
  simp only [Matrix.mul_assoc]
  rw [h, Matrix.mul_one]
