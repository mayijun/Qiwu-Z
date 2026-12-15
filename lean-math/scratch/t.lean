import Mathlib
example (a b : ℝ) : |a + b| ≤ |a| + |b| := by exact abs_add_le a b
