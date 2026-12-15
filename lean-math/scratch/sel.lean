import Mathlib

open MeasureTheory

example (a : ENNReal) (n : ℕ) (hn : n ≠ 0) : (n : ENNReal) * (a / n) = a := by
  have h0 : (n : ENNReal) ≠ 0 := by simpa using hn
  have htop : (n : ENNReal) ≠ ⊤ := by simp
  rw [mul_comm]
  exact ENNReal.div_mul_cancel h0 htop
