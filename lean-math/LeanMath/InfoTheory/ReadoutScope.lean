import Mathlib

/-!
# 读出作用域的误差：私有读出用在共享坐标上会差多少（DEV §2.2.141.5）

对应 `math/dev.md` §2.2.141.5。设节点 $k$ 的私有读出 $W$ 在它的私有坐标
$z_k = R_k Z$ 上拟合，即 $W z_k \approx y$。若把它直接用在共享坐标 $Z$ 上，得到
$WZ = W R_k^{-1} z_k \approx R_k^{-1} y$，于是误差由**帧缺口作用在标签上**决定：

$$\|R_k^{\top}y - y\|^2 = 2\|y\|^2 - 2\langle y, R_k y\rangle .$$

本文件证明这个恒等式及其三个推论：

- **S1**：`sq_error`，即上式（$R$ 为线性等距等价时成立）；
- **S1′**：`rel_error_sq`，相对形式
  $(\|R^{\top}y-y\|/\|y\|)^2 = 2 - 2\langle y,Ry\rangle/\|y\|^2$；
- **S2**：`rel_error_sqrt_two`，当 $\langle y, Ry\rangle = 0$（跨半帧差 $\sqrt2$ 的
  情形）时相对误差**恰为** $\sqrt2$；
- **S3**：`rel_error_max`，当 $\langle y,Ry\rangle = -\|y\|^2$（$R=-\mathrm{id}$
  即翻转）时相对误差**恰为** 2，且 `rel_error_le_two` 给出全局上界。

**边界。** 本文件只给"作用域混用"的误差口径，不证：$\sqrt2$ 情形的存在性
（需要二维四分之一转，$R=-\mathrm{id}$ 已覆盖上界 2）；$R_k$ 非正交（尺度/剪切）
时的残差（见 `ScaleFrameFloor`）；以及读出权重自身的拟合噪声——v107 实测的
1.51 里，$\sqrt2$ 是坐标混用项，其余是读出噪声，两者不可由本文件的等式分离。
-/

namespace ReadoutScope

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- S1：正交帧 $R$ 作用在标签上的缺口平方
$\|Ry-y\|^2 = 2\|y\|^2 - 2\langle y, Ry\rangle$。 -/
theorem sq_error (R : E ≃ₗᵢ[ℝ] E) (y : E) :
    ‖R y - y‖ ^ 2 = 2 * ‖y‖ ^ 2 - 2 * ⟪y, R y⟫_ℝ := by
  rw [norm_sub_sq_real, LinearIsometryEquiv.norm_map, real_inner_comm]
  ring

/-- S1′：相对形式（$y\neq0$），把缺口写成 $2-2\langle y,Ry\rangle/\|y\|^2$。 -/
theorem rel_error_sq (R : E ≃ₗᵢ[ℝ] E) (y : E) (hy : y ≠ 0) :
    (‖R y - y‖ / ‖y‖) ^ 2 = 2 - 2 * (⟪y, R y⟫_ℝ / ‖y‖ ^ 2) := by
  have hpos : 0 < ‖y‖ := norm_pos_iff.mpr hy
  have hsq : 0 < ‖y‖ ^ 2 := by positivity
  rw [div_pow, sq_error]
  field_simp

/-- S2：$\langle y,Ry\rangle=0$（正交帧，跨半帧差 $\sqrt2$）时相对误差恰为 $\sqrt2$。 -/
theorem rel_error_sqrt_two (R : E ≃ₗᵢ[ℝ] E) (y : E)
    (h : ⟪y, R y⟫_ℝ = 0) :
    ‖R y - y‖ = Real.sqrt 2 * ‖y‖ := by
  have hsq : ‖R y - y‖ ^ 2 = 2 * ‖y‖ ^ 2 := by
    rw [sq_error, h]
    ring
  calc ‖R y - y‖ = Real.sqrt (‖R y - y‖ ^ 2) := (Real.sqrt_sq (norm_nonneg _)).symm
    _ = Real.sqrt (2 * ‖y‖ ^ 2) := by rw [hsq]
    _ = Real.sqrt 2 * ‖y‖ := by
      rw [show (2 : ℝ) * ‖y‖ ^ 2 = (Real.sqrt 2 * ‖y‖) ^ 2 by
            rw [mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]]
      exact Real.sqrt_sq (by positivity)

/-- S3：$\langle y,Ry\rangle=-\|y\|^2$（翻转 $R=-\mathrm{id}$）时相对误差恰为 2。 -/
theorem rel_error_max (R : E ≃ₗᵢ[ℝ] E) (y : E)
    (h : ⟪y, R y⟫_ℝ = -‖y‖ ^ 2) :
    ‖R y - y‖ = 2 * ‖y‖ := by
  have hsq : ‖R y - y‖ ^ 2 = (2 * ‖y‖) ^ 2 := by
    rw [sq_error, h]
    ring
  have hnn : 0 ≤ 2 * ‖y‖ := by positivity
  calc ‖R y - y‖ = Real.sqrt (‖R y - y‖ ^ 2) := (Real.sqrt_sq (norm_nonneg _)).symm
    _ = Real.sqrt ((2 * ‖y‖) ^ 2) := by rw [hsq]
    _ = 2 * ‖y‖ := Real.sqrt_sq hnn

/-- S4：无论 $R$ 怎么取，坐标混用的误差不超过 $2\|y\|$（翻转取等）。 -/
theorem rel_error_le_two (R : E ≃ₗᵢ[ℝ] E) (y : E) :
    ‖R y - y‖ ≤ 2 * ‖y‖ := by
  have hcross : 0 ≤ ‖y‖ ^ 2 + ⟪y, R y⟫_ℝ := by
    have h1 : |⟪y, R y⟫_ℝ| ≤ ‖y‖ * ‖R y‖ := abs_real_inner_le_norm y (R y)
    have h2 : ‖R y‖ = ‖y‖ := LinearIsometryEquiv.norm_map R y
    have h3 : -(‖y‖ ^ 2) ≤ ⟪y, R y⟫_ℝ := by
      have := (abs_le.mp h1).1
      rw [h2] at this
      nlinarith
    nlinarith
  have hsq : ‖R y - y‖ ^ 2 ≤ (2 * ‖y‖) ^ 2 := by
    have h : ‖R y - y‖ ^ 2 = (2 * ‖y‖) ^ 2 - 2 * (‖y‖ ^ 2 + ⟪y, R y⟫_ℝ) := by
      rw [sq_error]
      ring
    nlinarith
  have hnn : 0 ≤ 2 * ‖y‖ := by positivity
  calc ‖R y - y‖ = Real.sqrt (‖R y - y‖ ^ 2) := (Real.sqrt_sq (norm_nonneg _)).symm
    _ ≤ Real.sqrt ((2 * ‖y‖) ^ 2) := Real.sqrt_le_sqrt hsq
    _ = 2 * ‖y‖ := Real.sqrt_sq hnn

end ReadoutScope
