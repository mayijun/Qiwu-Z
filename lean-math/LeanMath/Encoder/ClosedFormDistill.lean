import Mathlib

/-!
# 闭式适配器蒸馏（CFD）的代数边界（DEV §2.2.119 (9k)）

本文件形式化「把 C42 的学习型线性适配器换成闭式岭/最小二乘适配器」这条候选的
四条核心代数事实。它们共同说明 CFD 能做什么、不能做什么：

1. `normal_equation_residual_orthogonal` / `residual_mem_orthogonal` /
   `residual_eq_zero_iff`：最小二乘拟合的残差精确垂直于学生张成空间；残差为零
   当且仅当目标落在该空间内。⇒ **CFD 只能对齐「线性可读出」的部分，不能创造
   共享信息**；逐样本余弦不是残差范数，高余弦可以与非零残差并存。
2. `projection_norm_mono`：若学生张成空间变大，则拟合残差范数不可能变大
   （投影范数对子空间包含单调）。⇒ **重拟合目标本身不奖励秩塌缩**；但这是
   「重拟合后」的性质，不是固定 `W` 下逐步梯度的性质。
3. `constant_output_bound` / `unit_pair_norm_add_lt`：逐样本余弦目标下，
   常数输出（完全塌缩）的平均余弦上界是目标均值的范数，两个不同单位目标时
   严格小于 1。⇒ 目标**排除**完全常数塌缩，但不排除部分塌缩/高度相关目标。
4. `absorb_of_comp_eq` / `refit_cancels` / `fixed_adapter_breaks_frame` /
   `interpolate_of_rightInverse`：固定 `W` 时学生侧可逆重参数化会改变复合映射
   （`QW ≠ W` 时有显式见证），因此固定适配器**破规范**；但若每次用当前行重拟合，
   `W' = Q⁻¹W` 使复合完全不变（规范被吸收）。⇒ **带重拟合的 CFD 是规范不变的，
   不能用来定帧**；且窗口行数不超过特征维数时，任意目标都能被精确插值（右逆
   见证），零拟合残差不含跨模态内容信息。

边界：只做有限维实内积空间与有限矩阵代数。不形式化岭回归 `λ>0` 的显式解、
`Σ^{-1/2}` 的谱条件数、有限样本噪声分布、优化动力学、训练收益，也不声称
「残差小」等价于「跨模态语义对齐」。第 4 条的插值结论只给充分条件（存在右逆），
不是对任意 `n ≤ d` 的充要刻画。
-/

namespace ClosedFormDistill

open scoped InnerProductSpace
open Matrix

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E]

/-! ## (a) 拟合残差 = 学生张成空间的正交补 -/

/-- 最小二乘正规方程的矩阵形式：若 `Xᵀ(XW) = XᵀY`，则残差 `XW − Y` 与 `X`
的每一行都正交（`Xᵀ (XW − Y) = 0`）。 -/
theorem normal_equation_residual_orthogonal {n d D : ℕ}
    (X : Matrix (Fin n) (Fin d) ℝ) (W : Matrix (Fin d) (Fin D) ℝ)
    (Y : Matrix (Fin n) (Fin D) ℝ) (h : Xᵀ * (X * W) = Xᵀ * Y) :
    Xᵀ * (X * W - Y) = 0 := by
  rw [Matrix.mul_sub, h, sub_self]

/-- 正交投影的残差落在正交补里。⇒ 拟合残差没有学生张成空间内的分量。 -/
theorem residual_mem_orthogonal (S : Submodule ℝ E) (y : E) :
    y - S.starProjection y ∈ Sᗮ :=
  S.sub_starProjection_mem_orthogonal y

/-- 残差为零当且仅当目标落在学生张成空间内。⇒ 精确拟合等价于目标可线性读出。 -/
theorem residual_eq_zero_iff (S : Submodule ℝ E) (y : E) :
    y - S.starProjection y = 0 ↔ y ∈ S := by
  rw [sub_eq_zero, eq_comm, Submodule.starProjection_eq_self_iff]

/-- 投影与目标的实内积等于投影范数的平方。⇒ 逐样本余弦
`cos(P y, y) = ‖P y‖ / ‖y‖`，它是投影范数与目标范数之比，**不是**残差范数：
非零残差下余弦仍可接近 1。 -/
theorem inner_projection_eq_norm_sq (S : Submodule ℝ E) (y : E) :
    ⟪S.starProjection y, y⟫_ℝ = ‖S.starProjection y‖ ^ 2 := by
  have hfix : S.starProjection (S.starProjection y) = S.starProjection y :=
    Submodule.starProjection_eq_self_iff.mpr (S.starProjection_apply_mem y)
  calc
    ⟪S.starProjection y, y⟫_ℝ
        = ⟪S.starProjection (S.starProjection y), y⟫_ℝ := by rw [hfix]
    _ = ⟪S.starProjection y, S.starProjection y⟫_ℝ :=
      S.inner_starProjection_left_eq_right _ _
    _ = ‖S.starProjection y‖ ^ 2 := real_inner_self_eq_norm_sq _

/-- 投影范数对子空间包含单调：`S ≤ T ⇒ ‖P_S y‖ ≤ ‖P_T y‖`。
⇒ 重拟合的残差范数 `‖(I − P_S)Y‖` 随学生张成空间变大而不增；**秩收缩不能
降低重拟合残差**。 -/
theorem projection_norm_mono {S T : Submodule ℝ E} (h : S ≤ T) (y : E) :
    ‖S.starProjection y‖ ≤ ‖T.starProjection y‖ := by
  have hfix : T.starProjection (S.starProjection y) = S.starProjection y :=
    Submodule.starProjection_eq_self_iff.mpr (h (S.starProjection_apply_mem y))
  have hinner : ‖S.starProjection y‖ ^ 2 = ⟪S.starProjection y, T.starProjection y⟫_ℝ := by
    rw [← inner_projection_eq_norm_sq S y,
      ← T.inner_starProjection_left_eq_right (S.starProjection y) y, hfix]
  have hcs : ‖S.starProjection y‖ ^ 2 ≤ ‖S.starProjection y‖ * ‖T.starProjection y‖ := by
    rw [hinner]
    exact real_inner_le_norm _ _
  by_cases hzero : ‖S.starProjection y‖ = 0
  · rw [hzero]; exact norm_nonneg _
  · have hpos : 0 < ‖S.starProjection y‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hzero)
    have h' : ‖S.starProjection y‖ * ‖S.starProjection y‖
        ≤ ‖S.starProjection y‖ * ‖T.starProjection y‖ := by
      simpa [pow_two] using hcs
    exact le_of_mul_le_mul_left h' hpos

/-! ## (b) 常数输出（完全塌缩）的目标地板 -/

omit [FiniteDimensional ℝ E] in
/-- 对任意输出 `c`，逐样本内积之和不超过 `‖c‖ · ‖Σ yᵢ‖`。
⇒ 单位 `c` 下，常数输出能达到的平均余弦不超过 `‖mean yᵢ‖`。 -/
theorem constant_output_bound {ι : Type*} [Fintype ι] (c : E) (y : ι → E) :
    ∑ i, ⟪c, y i⟫_ℝ ≤ ‖c‖ * ‖∑ i, y i‖ := by
  rw [← inner_sum]
  exact real_inner_le_norm _ _

omit [FiniteDimensional ℝ E] in
/-- 两个不同单位目标的「和范数」严格小于 2。⇒ 最优常数输出的平均余弦
`‖(u+v)/2‖` 严格小于 1：完全常数塌缩不可能是零损失。 -/
theorem unit_pair_norm_add_lt {u v : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) (hne : u ≠ v) :
    ‖u + v‖ < 2 := by
  have hlt : ⟪u, v⟫_ℝ < 1 :=
    (inner_lt_one_iff_real_of_norm_eq_one hu hv).mpr hne
  have hsq : ‖u + v‖ ^ 2 < 2 ^ 2 := by
    rw [norm_add_sq_real, hu, hv]
    nlinarith
  nlinarith [norm_nonneg (u + v)]

/-! ## (c) 固定 `W` 破规范、重拟合吸收规范 -/

/-- 若学生侧右乘 `Q` 后仍用同一 `W`，则复合映射变成 `Q W`；当 `Q W = W` 时
预测逐位不变（规范被吸收）。 -/
theorem absorb_of_comp_eq {n d D : ℕ} (X : Matrix (Fin n) (Fin d) ℝ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (W : Matrix (Fin d) (Fin D) ℝ)
    (h : Q * W = W) : (X * Q) * W = X * W := by
  rw [Matrix.mul_assoc, h]

/-- 若学生侧右乘可逆 `Q`，而适配器按同一重参数化重拟合为 `Q⁻¹ W`，则复合
映射逐位不变：`(X Q)(Q⁻¹ W) = X W`。⇒ **带重拟合的 CFD 对可逆线性重参数化
规范不变**，不能用来定帧。 -/
theorem refit_cancels {R : Type*} [Semiring R] {n d D : ℕ}
    (X : Matrix (Fin n) (Fin d) R) (Q Qinv : Matrix (Fin d) (Fin d) R)
    (W : Matrix (Fin d) (Fin D) R) (h : Q * Qinv = 1) :
    (X * Q) * (Qinv * W) = X * W := by
  rw [Matrix.mul_assoc, ← Matrix.mul_assoc Q Qinv W, h, Matrix.one_mul]

/-- 固定 `W` 时，`Q W ≠ W` 确实会改变输出：一维显式见证（`Q = −I`、`W = I`）。
⇒ 固定适配器破规范，但只钉住 `col(W)` 方向；重拟合又把它吸收（上一条）。 -/
theorem fixed_adapter_breaks_frame :
    ∃ (Q W : ℝ →ₗ[ℝ] ℝ) (x : ℝ), Q (W x) ≠ W x := by
  refine ⟨-LinearMap.id, LinearMap.id, 1, ?_⟩
  norm_num

/-! ## (d) 拟合窗口行数：右逆插值 -/

/-- 若学生行矩阵有右逆 `R`（行满秩，典型情形 `n ≤ d` 且行独立），则任意教师
目标 `Y` 都能被某个 `W = R Y` 精确拟合。⇒ **窗口行数不超过特征维数时，
零拟合残差不含跨模态内容信息**；拟合行数必须显著大于 `d`。 -/
theorem interpolate_of_rightInverse {n d D : ℕ}
    (X : Matrix (Fin n) (Fin d) ℝ) (R : Matrix (Fin d) (Fin n) ℝ)
    (h : X * R = 1) (Y : Matrix (Fin n) (Fin D) ℝ) :
    ∃ W : Matrix (Fin d) (Fin D) ℝ, X * W = Y :=
  ⟨R * Y, by rw [← Matrix.mul_assoc, h, Matrix.one_mul]⟩

end

end ClosedFormDistill
