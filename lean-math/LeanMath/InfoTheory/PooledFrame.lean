import Mathlib

/-!
# §2.2.154 学习式 pooled 帧：最小二乘最优、严格改进与塌缩次优（Lean G1–G4）

对应 `math/dev.md` §2.2.154。

把 pooled 文本 \(y\) 经线性帧 \(W\) 投到图像坐标 \(\hat y = Wy\)，用平方损失
\(\sum_i \|x_i - W y_i\|^2\) 训练。本文件的 1-D 核心（逐方向可加）形式化三件事：

- **G1（最优帧）**：\(c^\*=\sum x_iy_i/\sum y_i^2\)，最优风险
  \(\sum x_i^2-(\sum x_iy_i)^2/\sum y_i^2\)（`risk_eq` / `risk_sub_optimal`）。
- **G2（严格改进）**：只要 \(\sum x_iy_i\neq0\) 且 \(\sum y_i^2>0\)，最优风险**严格**
  低于"文本不起作用"的 \(\sum x_i^2\)（`strict_improvement`）。
- **G3（塌缩次优）**：文本整体塌缩（\(y\equiv0\)）时任何 \(c\) 的风险都等于
  \(\sum x_i^2\)，故一定严格劣于 G2 的非退化解（`collapsed_no_gain`）。

**边界（本文件不证）**：
- 矩阵版 \(W^\*=\Sigma_{xy}\Sigma_{yy}^{-1}\) 与 Schur 补残差是 1-D 结论的逐方向
  推广，未在此形式化；
- 不含方差/协方差正则项（那属于反塌缩的既有命题族）；
- 不证优化可达性、EMA 统计偏差、非线性编码器；
- 不证"文本侧私有内容不被牺牲"——G3 只说明'常数文本'不是最优，不排除把文本
  压成图像的线性函数而丢弃私有细节；后者需要方差下界/秩下界守卫。
-/

open scoped BigOperators

namespace LeanMath.PooledFrame

variable {n : ℕ}

/-- 图像侧平方和。 -/
noncomputable def Sxx (x : Fin n → ℝ) : ℝ := ∑ i, x i ^ 2

/-- 文本侧平方和。 -/
noncomputable def Syy (y : Fin n → ℝ) : ℝ := ∑ i, y i ^ 2

/-- 图文交叉和。 -/
noncomputable def Sxy (x y : Fin n → ℝ) : ℝ := ∑ i, x i * y i

/-- 线性帧 `c` 的平方风险。 -/
noncomputable def risk (x y : Fin n → ℝ) (c : ℝ) : ℝ :=
  ∑ i, (x i - c * y i) ^ 2

/-- 风险展开：`risk = Sxx - 2c Sxy + c² Syy`。 -/
theorem risk_eq (x y : Fin n → ℝ) (c : ℝ) :
    risk x y c = Sxx x - 2 * c * Sxy x y + c ^ 2 * Syy y := by
  simp only [risk, Sxx, Sxy, Syy]
  have h : ∀ i : Fin n, (x i - c * y i) ^ 2
      = x i ^ 2 - (2 * c) * (x i * y i) + (c ^ 2) * (y i ^ 2) := fun i => by ring
  simp only [h]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
  have h2 : ∑ i, (2 * c) * (x i * y i) = 2 * c * ∑ i, x i * y i := by
    rw [Finset.mul_sum]
  have h3 : ∑ i, (c ^ 2) * (y i ^ 2) = c ^ 2 * ∑ i, y i ^ 2 := by
    rw [Finset.mul_sum]
  rw [h2, h3]

/-- G1：最优帧的风险分解——`risk(c) - risk(c*) = Syy · (c - c*)²`。 -/
theorem risk_sub_optimal (x y : Fin n → ℝ) (hS : Syy y ≠ 0) (c : ℝ) :
    risk x y c - risk x y (Sxy x y / Syy y)
      = Syy y * (c - Sxy x y / Syy y) ^ 2 := by
  rw [risk_eq x y c, risk_eq x y (Sxy x y / Syy y)]
  field_simp [hS]
  ring

/-- G1（推论）：最优风险闭式。 -/
theorem optimal_risk_eq (x y : Fin n → ℝ) (hS : Syy y ≠ 0) :
    risk x y (Sxy x y / Syy y) = Sxx x - (Sxy x y) ^ 2 / Syy y := by
  rw [risk_eq x y (Sxy x y / Syy y)]
  field_simp [hS]
  ring

/-- G1（最优性）：`Syy > 0` 时最优帧的风险不高于任何 `c`。 -/
theorem optimal_le (x y : Fin n → ℝ) (hS : 0 < Syy y) (c : ℝ) :
    risk x y (Sxy x y / Syy y) ≤ risk x y c := by
  have hS' : Syy y ≠ 0 := ne_of_gt hS
  have h := risk_sub_optimal x y hS' c
  have hnn : 0 ≤ Syy y * (c - Sxy x y / Syy y) ^ 2 :=
    mul_nonneg (le_of_lt hS) (sq_nonneg _)
  linarith

/-- G2：非退化交叉项 ⇒ 最优风险严格低于 `Sxx`（"文本不提供信息"的风险）。 -/
theorem strict_improvement (x y : Fin n → ℝ) (hS : 0 < Syy y) (hxy : Sxy x y ≠ 0) :
    risk x y (Sxy x y / Syy y) < Sxx x := by
  rw [optimal_risk_eq x y (ne_of_gt hS)]
  have hsq : 0 < (Sxy x y) ^ 2 := by
    rcases lt_or_gt_of_ne hxy with h | h
    · have : (Sxy x y) ^ 2 = (-(Sxy x y)) ^ 2 := by ring
      rw [this]
      exact sq_pos_of_ne_zero (neg_ne_zero.mpr hxy)
    · exact sq_pos_of_ne_zero hxy
  have hpos : 0 < (Sxy x y) ^ 2 / Syy y := div_pos hsq hS
  linarith

/-- G3：文本整体塌缩（`y ≡ 0`）时，任何帧的风险都等于 `Sxx`。 -/
theorem collapsed_no_gain (x y : Fin n → ℝ) (hy : ∀ i, y i = 0) (c : ℝ) :
    risk x y c = Sxx x := by
  simp only [risk, Sxx]
  refine Finset.sum_congr rfl ?_
  intro i _
  simp [hy i]

/-- G3（推论）：塌缩解不可能达到 G2 的最优值。 -/
theorem collapsed_strictly_worse (x y : Fin n → ℝ) (hS : 0 < Syy y)
    (hxy : Sxy x y ≠ 0) (hy : ∀ i, y i = 0) (c : ℝ) :
    risk x y (Sxy x y / Syy y) < risk x y c := by
  rw [collapsed_no_gain x y hy c]
  exact strict_improvement x y hS hxy

end LeanMath.PooledFrame
