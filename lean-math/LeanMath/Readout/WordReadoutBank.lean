import Mathlib

/-! # 配对记忆读出头（word readout bank）：容量下界与设计边界

对应 `math/dev.md` §2.2.101（C351 候选机制）。本文件只形式化一条核心代数命题：

* **B1（容量下界）**：若读出头要在 bank 的 `K` 行上精确复现秩为 `C` 的标签矩阵
  `Y`（`C` 个类各有一行独立标签），则必须 `K ≥ C`。证明用
  `rank(X W) ≤ rank X ≤ K`。这条命题给出 bank 容量的硬下界：**行数少于类数时，
  无论 `W` 取什么值都不可能精确拟合**（更不可能泛化到未见行）。

不形式化（属于统计/实现边界，已在 §2.2.101 说明）：岭回归的泛化误差、
`K` 与宏平均准确率的经验曲线、读出陈旧化的 Lipschitz 常数、FIFO 采样偏差、
类别不均衡、重拟合频率与步时开销。
-/

namespace WordReadoutBank

open Matrix

/-- B1：精确拟合 `C` 个独立类标签至少需要 `C` 行 bank。 -/
theorem bank_rows_ge_classes {K d C : ℕ}
    (X : Matrix (Fin K) (Fin d) ℝ) (W : Matrix (Fin d) (Fin C) ℝ)
    (Y : Matrix (Fin K) (Fin C) ℝ) (hXW : X * W = Y) (hY : Y.rank = C) :
    C ≤ K := by
  have h1 : Y.rank ≤ X.rank := by
    rw [← hXW]
    exact Matrix.rank_mul_le_left _ _
  have h2 : X.rank ≤ K := by
    simpa using (Matrix.rank_le_height X)
  omega

/-- B1 的否定形式：`K < C` 时不存在能精确拟合的读出头。 -/
theorem no_exact_fit_of_rows_lt_classes {K d C : ℕ}
    (X : Matrix (Fin K) (Fin d) ℝ) (Y : Matrix (Fin K) (Fin C) ℝ)
    (hY : Y.rank = C) (hKC : K < C) :
    ¬ ∃ W : Matrix (Fin d) (Fin C) ℝ, X * W = Y := by
  rintro ⟨W, hXW⟩
  have h := bank_rows_ge_classes X W Y hXW hY
  omega

end WordReadoutBank
