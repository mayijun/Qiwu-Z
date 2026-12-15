import Mathlib

/-! # §2.2.156 教师锚定帧：帧分 = 教师分 + 残差项

对应 `math/dev.md` §2.2.156。把两侧 pooled Z 各用线性映射 `W_i, W_t` 投到冻结教师
空间后，配对分数是 `⟪z_i W_i, z_t W_t⟫`。写成教师对 `(u, v)` 加两侧残差
`e_i = z_i W_i - u`、`e_t = z_t W_t - v`，则

`⟪u+e_i, v+e_t⟫ = ⟪u,v⟫ + ⟪e_i,v⟫ + ⟪u,e_t⟫ + ⟪e_i,e_t⟫`，

故偏差被 `‖e_i‖‖v‖ + ‖u‖‖e_t‖ + ‖e_i‖‖e_t‖` 控制。本文件只验证这条代数分解与界；
不验证岭回归估计、标准化、检索指标、语义内容或下游可用性。估计器本身（目标替换）
是 §2.2.155 P3/P4 的实例，由 `LeanMath.InfoTheory.StreamFrame` 覆盖。
-/

namespace LeanMath.TeacherAnchor

open scoped InnerProductSpace

noncomputable section

variable {E : Type*}
variable [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 帧分的精确分解：教师分 + 两个一阶残差项 + 二阶残差项。 -/
theorem frame_score_decomp (u v e_i e_t : E) :
    ⟪u + e_i, v + e_t⟫_ℝ
      = ⟪u, v⟫_ℝ + ⟪e_i, v⟫_ℝ + ⟪u, e_t⟫_ℝ + ⟪e_i, e_t⟫_ℝ := by
  rw [inner_add_left, inner_add_right, inner_add_right]
  ring

/-- 帧分相对教师分的偏差界（不要求单位向量）。 -/
theorem frame_score_perturb_le (u v e_i e_t : E) :
    |⟪u + e_i, v + e_t⟫_ℝ - ⟪u, v⟫_ℝ|
      ≤ ‖e_i‖ * ‖v‖ + ‖u‖ * ‖e_t‖ + ‖e_i‖ * ‖e_t‖ := by
  rw [frame_score_decomp]
  have h : (⟪u, v⟫_ℝ + ⟪e_i, v⟫_ℝ + ⟪u, e_t⟫_ℝ + ⟪e_i, e_t⟫_ℝ) - ⟪u, v⟫_ℝ
      = ⟪e_i, v⟫_ℝ + ⟪u, e_t⟫_ℝ + ⟪e_i, e_t⟫_ℝ := by ring
  rw [h]
  calc |⟪e_i, v⟫_ℝ + ⟪u, e_t⟫_ℝ + ⟪e_i, e_t⟫_ℝ|
      ≤ |⟪e_i, v⟫_ℝ| + |⟪u, e_t⟫_ℝ| + |⟪e_i, e_t⟫_ℝ| := by
        have h1 := abs_add_le (⟪e_i, v⟫_ℝ + ⟪u, e_t⟫_ℝ) (⟪e_i, e_t⟫_ℝ)
        have h2 := abs_add_le (⟪e_i, v⟫_ℝ) (⟪u, e_t⟫_ℝ)
        linarith
    _ ≤ ‖e_i‖ * ‖v‖ + ‖u‖ * ‖e_t‖ + ‖e_i‖ * ‖e_t‖ := by
        have h1 := abs_real_inner_le_norm e_i v
        have h2 := abs_real_inner_le_norm u e_t
        have h3 := abs_real_inner_le_norm e_i e_t
        linarith

/-- 单位教师对上的推论：两侧残差都不超过 ε 时，帧分与教师分之差不超过 2ε。 -/
theorem frame_score_perturb_le_unit (u v e_i e_t : E) (ε : ℝ)
    (hu : ‖u‖ = 1) (hv : ‖v‖ = 1)
    (hi : ‖e_i‖ ≤ ε) (ht : ‖e_t‖ ≤ ε) :
    |⟪u + e_i, v + e_t⟫_ℝ - ⟪u, v⟫_ℝ| ≤ 2 * ε + ε ^ 2 := by
  have h := frame_score_perturb_le u v e_i e_t
  have h1 : ‖e_i‖ * ‖v‖ ≤ ε := by rw [hv, mul_one]; exact hi
  have h2 : ‖u‖ * ‖e_t‖ ≤ ε := by rw [hu, one_mul]; exact ht
  have h3 : ‖e_i‖ * ‖e_t‖ ≤ ε ^ 2 := by
    nlinarith [norm_nonneg e_i, norm_nonneg e_t, hi, ht]
  linarith

end

end LeanMath.TeacherAnchor
