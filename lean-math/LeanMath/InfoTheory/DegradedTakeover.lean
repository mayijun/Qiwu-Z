import Mathlib

/-!
DEV §2.2.124.2 / v60：过期证书的降级接管决策核。

v60 的全部判据只依赖两条数学事实：

1. **地板单调**：闭环误差地板 `E` 只由"在用参考的帧误差"决定，且对漂移角单调。
   于是有害接管（接管后更差）必然意味着"备用的漂移比当前参考更大"：
   `{φ | E θ < E φ} ⊆ {φ | θ < φ}`；`E` 严格单调时两者相等 ⇒ **决策等价于
   比较两边的漂移量**，与证书是否在有效期内无关。
2. **Rayleigh 尾**：漂移按 2D 随机游走累积时，年龄 `τ` 后的尾质量
   `exp(−θ²/(2σ²τ))` 随 `τ` 单调上升（`risk_mono`），故风险约束等价于一个
   年龄上界，且有闭式 `tau_star_iff`：
   `exp(−θ²/(2σ²τ)) ≤ α ↔ τ ≤ θ²/(2σ²·ln(1/α))`。

`harmful_le_alpha` 把两者接起来：接受（`τ ≤ τ*`）时"有害"事件的尾质量不超过 `α`。

边界：只覆盖"单参数单调地板 + 独立 2D 随机游走漂移"。不覆盖 `E` 的实测形状、
均值回复/跳变漂移、漂移率失配（`α^{1/k²}` 只是代入）、多模态耦合、内容故障，
也不构成任何训练收益或默认接线依据。
-/

namespace DegradedTakeover

/-- 单调地板：更小的漂移不更差。 -/
theorem floor_le_of_le {E : ℝ → ℝ} (hE : Monotone E) {φ θ : ℝ} (h : φ ≤ θ) :
    E φ ≤ E θ := hE h

/-- 有害接管蕴含"备用漂移更大"（`E` 非减）。 -/
theorem tail_event_subset {E : ℝ → ℝ} (hE : Monotone E) (θ : ℝ) :
    {φ : ℝ | E θ < E φ} ⊆ {φ : ℝ | θ < φ} := by
  intro φ hφ
  by_contra h
  exact absurd (hE (le_of_not_gt h)) (not_le.mpr hφ)

/-- `E` 严格单调时尾部事件相等：接管决策就是比较漂移量。 -/
theorem tail_event_eq {E : ℝ → ℝ} (hE : StrictMono E) (θ : ℝ) :
    {φ : ℝ | E θ < E φ} = {φ : ℝ | θ < φ} := by
  refine Set.Subset.antisymm (tail_event_subset hE.monotone θ) ?_
  intro φ hφ
  exact hE hφ

/-- Rayleigh 尾质量随证书年龄单调上升（`0 < a ≤ b`）。 -/
theorem risk_mono {θ σ a b : ℝ} (hσ : 0 < σ) (ha : 0 < a) (hab : a ≤ b) :
    Real.exp (-(θ ^ 2) / (2 * σ ^ 2 * a))
      ≤ Real.exp (-(θ ^ 2) / (2 * σ ^ 2 * b)) := by
  apply Real.exp_le_exp.mpr
  have hb : 0 < b := lt_of_lt_of_le ha hab
  have hBb : 0 < 2 * σ ^ 2 * b := by positivity
  have hBa : 0 < 2 * σ ^ 2 * a := by positivity
  rw [neg_div, neg_div, neg_le_neg_iff]
  rw [div_le_iff₀ hBb]
  rw [div_mul_eq_mul_div, le_div_iff₀ hBa]
  have hprod : θ ^ 2 * (2 * σ ^ 2 * a) ≤ θ ^ 2 * (2 * σ ^ 2 * b) := by
    have hden : 2 * σ ^ 2 * a ≤ 2 * σ ^ 2 * b := by nlinarith [hab]
    exact mul_le_mul_of_nonneg_left hden (sq_nonneg θ)
  linarith [hprod]

/-- 尾质量随漂移率上升：`σ ≤ σ'` ⇒ 用 `σ'` 算出的风险不小于用 `σ` 算出的。

于是"只会高估漂移率"的上界是安全方向（v61：稀疏探针只能给 `σ̄ ≥ σ`）。 -/
theorem risk_mono_std {θ σ σ' a : ℝ} (hσ : 0 < σ) (hle : σ ≤ σ') (ha : 0 < a) :
    Real.exp (-(θ ^ 2) / (2 * σ ^ 2 * a))
      ≤ Real.exp (-(θ ^ 2) / (2 * σ' ^ 2 * a)) := by
  apply Real.exp_le_exp.mpr
  have hσ' : 0 < σ' := lt_of_lt_of_le hσ hle
  have hBa : 0 < 2 * σ ^ 2 * a := by positivity
  have hBb : 0 < 2 * σ' ^ 2 * a := by positivity
  rw [neg_div, neg_div, neg_le_neg_iff]
  rw [le_div_iff₀ hBa]
  rw [div_mul_eq_mul_div, div_le_iff₀ hBb]
  have hprod : θ ^ 2 * (2 * σ ^ 2 * a) ≤ θ ^ 2 * (2 * σ' ^ 2 * a) := by
    have hsq : σ ^ 2 ≤ σ' ^ 2 := by
      have h1 : (0 : ℝ) ≤ σ' - σ := sub_nonneg.mpr hle
      have h2 : (0 : ℝ) ≤ σ' + σ := by nlinarith [hσ]
      have h3 : (0 : ℝ) ≤ (σ' - σ) * (σ' + σ) := mul_nonneg h1 h2
      nlinarith [h3]
    have hden0 : σ ^ 2 * a ≤ σ' ^ 2 * a :=
      mul_le_mul_of_nonneg_right hsq (le_of_lt ha)
    have hden : 2 * σ ^ 2 * a ≤ 2 * σ' ^ 2 * a := by nlinarith [hden0]
    exact mul_le_mul_of_nonneg_left hden (sq_nonneg θ)
  linarith [hprod]

/-- 用上界 `σ̄` 判定仍然安全：`σ ≤ σ̄` 且 `risk(σ̄) ≤ α` ⇒ `risk(σ) ≤ α`。 -/
theorem risk_upper_bound_sound {θ σ σbar a α : ℝ} (hσ : 0 < σ) (hle : σ ≤ σbar)
    (ha : 0 < a) (hacc : Real.exp (-(θ ^ 2) / (2 * σbar ^ 2 * a)) ≤ α) :
    Real.exp (-(θ ^ 2) / (2 * σ ^ 2 * a)) ≤ α :=
  le_trans (risk_mono_std hσ hle ha) hacc

/-- 风险门限的闭式：`exp(−θ²/(2σ²τ)) ≤ α ↔ τ ≤ θ²/(2σ²·ln(1/α))`。 -/
theorem tau_star_iff {θ σ τ α : ℝ} (hσ : 0 < σ) (hτ : 0 < τ)
    (hα0 : 0 < α) (hα1 : α < 1) :
    Real.exp (-(θ ^ 2) / (2 * σ ^ 2 * τ)) ≤ α ↔
      τ ≤ θ ^ 2 / (2 * σ ^ 2 * Real.log (1 / α)) := by
  have hs : 0 < Real.log (1 / α) := by
    rw [one_div, Real.log_inv, neg_pos]
    exact Real.log_neg hα0 hα1
  have hlog : -Real.log (1 / α) = Real.log α := by
    rw [one_div, Real.log_inv, neg_neg]
  have hden : 0 < 2 * σ ^ 2 := by positivity
  rw [← Real.log_le_log_iff (Real.exp_pos _) hα0, Real.log_exp]
  rw [neg_div, ← hlog, neg_le_neg_iff]
  rw [le_div_iff₀ (by positivity : (0 : ℝ) < 2 * σ ^ 2 * τ)]
  rw [le_div_iff₀ (mul_pos hden hs)]
  constructor
  · intro h
    nlinarith [h]
  · intro h
    nlinarith [h]

/-- 接在门限内的接管，其"更差"事件的尾质量不超过 `α`。 -/
theorem harmful_le_alpha {θ σ τ α : ℝ} (hσ : 0 < σ) (hτ : 0 < τ)
    (hα0 : 0 < α) (hα1 : α < 1)
    (haccept : τ ≤ θ ^ 2 / (2 * σ ^ 2 * Real.log (1 / α))) :
    Real.exp (-(θ ^ 2) / (2 * σ ^ 2 * τ)) ≤ α :=
  (tau_star_iff hσ hτ hα0 hα1).mpr haccept

end DegradedTakeover
