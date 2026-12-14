import Mathlib

/-! # 跨 step EMA 类均值 logit 偏置：去偏、固定参考残差与 EMA 收缩

对应 `math/dev.md` §2.2.89（C331 候选）。验证四条有限事实：

1. **去均值的样本和为零**：减去样本均值后，残差的样本和恰为零；
   这是"类均值偏置被移除"的一维代数原型（逐类坐标分别应用）。
2. **固定参考的残差**：logits 均值为 `b`、减去 `b_ref` 后，残差均值仍为
   `b - b_ref`；只有 `b_ref = b` 才完全消除。这是 C319 固定偏置在均值
   漂移后失效的代数原因。
3. **EMA 闭式**：`μ_{t+1} = (1-α)μ_t + α m` 满足
   `μ_t - m = (1-α)^t (μ_0 - m)`。
4. **误差不放大**：`α ∈ [0,1]` 时 `|μ_t - m| ≤ |μ_0 - m|`；几何收缩。
   这不证明 `m` 是真实类均值（漂移目标、非平稳），也不证明训练收益。
-/

namespace AnchorBiasEma

/-- 减去样本均值后，残差的样本和为零。 -/
theorem centered_sum_eq_zero {ι : Type*} [Fintype ι] [Nonempty ι]
    (x : ι → ℝ) :
    (∑ i, (x i - (∑ j, x j) / (Fintype.card ι : ℝ))) = 0 := by
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  rw [Finset.sum_sub_distrib]
  have hconst : (∑ _i : ι, (∑ j, x j) / (Fintype.card ι : ℝ)) = ∑ j, x j := by
    rw [← Finset.sum_div, Finset.sum_const, nsmul_eq_mul, Finset.card_univ]
    field_simp
  rw [hconst, sub_self]

/-- 减去常数 `c` 后，样本均值平移 `-c`：残差均值是 `b - c`。 -/
theorem mean_sub_const {ι : Type*} [Fintype ι] [Nonempty ι]
    (u : ι → ℝ) (c : ℝ) :
    (∑ i, (u i - c)) / (Fintype.card ι : ℝ)
      = (∑ i, u i) / (Fintype.card ι : ℝ) - c := by
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, Finset.card_univ]
  field_simp

/-- EMA 递推 `μ_{t+1} = (1-α) μ_t + α m`。 -/
noncomputable def ema (α μ₀ m : ℝ) : ℕ → ℝ
  | 0 => μ₀
  | t + 1 => (1 - α) * ema α μ₀ m t + α * m

/-- EMA 闭式：`μ_t - m = (1-α)^t (μ_0 - m)`。 -/
theorem ema_closed_form (α μ₀ m : ℝ) (t : ℕ) :
    ema α μ₀ m t - m = (1 - α) ^ t * (μ₀ - m) := by
  induction t with
  | zero => simp [ema]
  | succ t ih =>
      have hstep : (1 - α) * ema α μ₀ m t + α * m - m
          = (1 - α) * (ema α μ₀ m t - m) := by ring
      rw [ema, hstep, ih, pow_succ]
      ring

/-- `α ∈ [0,1]` 时 EMA 误差不放大：`|μ_t - m| ≤ |μ_0 - m|`。 -/
theorem ema_error_le (α μ₀ m : ℝ) (h0 : 0 ≤ α) (h1 : α ≤ 1) (t : ℕ) :
    |ema α μ₀ m t - m| ≤ |μ₀ - m| := by
  rw [ema_closed_form, abs_mul, abs_pow]
  have habs : |1 - α| ≤ 1 := by
    rw [abs_le]
    constructor <;> linarith
  calc |1 - α| ^ t * |μ₀ - m|
      ≤ 1 ^ t * |μ₀ - m| := by
        have hpow : |1 - α| ^ t ≤ 1 :=
          pow_le_one₀ (abs_nonneg _) habs
        simpa using mul_le_mul_of_nonneg_right hpow (abs_nonneg _)
    _ = |μ₀ - m| := by simp

end AnchorBiasEma
