import Mathlib

/-!
# 岭白化帧在 λ>0 时不再是逐模态可逆变换不变的（DEV §2.2.175）

`dev/probe.py cross_modal_frame` 的帧是"标准化 + 岭白化 + SVD"：
对每个模态的协方差 `C` 用 `(C + λI)⁻¹ᐟ²` 白化。§2.2.173 的规范不变性
（`CCAGaugeInvariance.lean`）只在**精确**白化（`λ = 0`，`Wᵀ C W = 1`）下成立；
一旦 `λ > 0`，白化因子随坐标缩放改变，帧不再与逐模态可逆线性换基交换。

本文件用一维反例把这条边界钉住：

1. `ridge_gauge_equivariant_at_zero`：`λ = 0` 时 `x ↦ r x` 下白化因子按 `r⁻¹`
   协变（这正是 CCA 的规范自由度的来源）；
2. `ridge_not_gauge_equivariant`：`λ > 0`、`r > 1` 时协变**失效**，
   且失效量给定为 `λ (r² − 1) = 0` 的矛盾——即偏差随 `λ` 线性增长、
   随该维方差（此处 `s²`）不变。

**边界**：只证一维、对角、单维缩放的反例；不证明多维下"偏差 = 谱 + 坐标缩放
的函数"这一更强命题，也不证明 `λ` 的最优值、有限样本风险的单调性、
检索提升或部署收益。它只说明：**启用岭正则后，标准化口径成为帧定义的一部分**，
不能声称帧仍然"对逐模态可逆线性重参数化不变"。
-/

namespace RidgeFrameGauge

/-- 一维协方差 `c`、正则 `lam` 下的岭白化因子 `1 / √(c + lam)`。 -/
noncomputable def ridgeWhitening (c lam : ℝ) : ℝ := 1 / Real.sqrt (c + lam)

/-- `λ = 0`：白化因子在 `x ↦ r x`（`r > 0`）下按 `r⁻¹` 协变。 -/
theorem ridge_gauge_equivariant_at_zero (s r : ℝ) (hs : 0 < s) (hr : 0 < r) :
    ridgeWhitening (r ^ 2 * s ^ 2) 0 = r⁻¹ * ridgeWhitening (s ^ 2) 0 := by
  have hrs : 0 < r * s := mul_pos hr hs
  unfold ridgeWhitening
  rw [show r ^ 2 * s ^ 2 + 0 = (r * s) ^ 2 by ring,
    show s ^ 2 + 0 = s ^ 2 by ring,
    Real.sqrt_sq_eq_abs, Real.sqrt_sq_eq_abs, abs_of_pos hrs, abs_of_pos hs]
  field_simp

/-- `λ > 0`、`r > 1`：协变失效。证明把等式化成 `λ (r² − 1) = 0` 的矛盾。 -/
theorem ridge_not_gauge_equivariant (s r lam : ℝ) (hs : 0 < s) (hr : 1 < r)
    (hl : 0 < lam) :
    ridgeWhitening (r ^ 2 * s ^ 2) lam ≠ r⁻¹ * ridgeWhitening (s ^ 2) lam := by
  intro h
  have hr0 : 0 < r := lt_trans zero_lt_one hr
  have hB : 0 < s ^ 2 + lam := by positivity
  have hA : 0 < r ^ 2 * s ^ 2 + lam := by positivity
  have hsqB : Real.sqrt (s ^ 2 + lam) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hB)
  have hsqA : Real.sqrt (r ^ 2 * s ^ 2 + lam) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hA)
  -- 从 `1/√A = r⁻¹ · 1/√B` 得到 `√A = r · √B`
  have hmul : Real.sqrt (r ^ 2 * s ^ 2 + lam)
      = r * Real.sqrt (s ^ 2 + lam) := by
    have hinv : (Real.sqrt (r ^ 2 * s ^ 2 + lam))⁻¹
        = (r * Real.sqrt (s ^ 2 + lam))⁻¹ := by
      simpa [ridgeWhitening, one_div, mul_comm, mul_left_comm, mul_assoc] using h
    exact inv_inj.mp hinv
  -- 右端等于 `√(r² · B)`
  have hsqrt : Real.sqrt (r ^ 2 * (s ^ 2 + lam))
      = r * Real.sqrt (s ^ 2 + lam) := by
    rw [Real.sqrt_mul (by positivity), Real.sqrt_sq_eq_abs, abs_of_pos hr0]
  have heq : Real.sqrt (r ^ 2 * (s ^ 2 + lam))
      = Real.sqrt (r ^ 2 * s ^ 2 + lam) := by
    rw [hsqrt]
    exact hmul.symm
  have hAB : r ^ 2 * (s ^ 2 + lam) = r ^ 2 * s ^ 2 + lam :=
    (Real.sqrt_inj (by positivity) (by positivity)).mp heq
  have hlam : lam * (r ^ 2 - 1) = 0 := by nlinarith [hAB]
  have hr2 : 1 < r ^ 2 := by nlinarith
  nlinarith [hlam, hl, hr2]

end RidgeFrameGauge
