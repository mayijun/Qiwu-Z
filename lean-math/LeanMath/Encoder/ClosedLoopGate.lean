import Mathlib

/-!
DEV §2.2.124.3：门控闭环的代数核。

设定（§3.6 式 23 的门控版）：预测 `ẑ = A z`，回灌观测 `y = R ẑ + b`，
校正 `z⁺ = ẑ + η g (y − ẑ)`。于是单步是
`z⁺ = ((1−ηg) I + ηg R) A z + ηg b`。

- `norm_sq_feedback`：`R` 为等距时
  `‖(1−η)v + ηRv‖² = ‖v‖² − η(1−η)‖Rv−v‖²`。
- `norm_feedback_le` / `norm_feedback_lt`：`η∈[0,1]` 时反馈不放大范数；
  `η∈(0,1)` 且 `Rv≠v` 时严格缩小 ⇒ **失帧反馈是塌缩算子**（软反馈不会报错）。
- `feedback_helps_iff`：设旁路误差 `E`、反馈收缩因子 `c`、注入偏差 `B`，
  反馈后误差 `≤ cE+B`，故 `cE+B < E ↔ B < (1−c)E` ⇒ 每步门控判据。
- `geom_error`：`e_{t+1} = c e_t + β`、`0≤c<1` 时
  `|e_t − β/(1−c)| = c^t |e_0 − β/(1−c)|` ⇒ 偏置有界、误差几何收敛。
- `fixed_point_bias`：稳态 `e = ce+β` 在 `c<1` 时唯一，且 `e = β/(1−c)`。

边界：只覆盖线性/等距、恒定偏置、无过程噪声；不涉及非线性 decoder、
时变帧误差、随机偏置、与训练耦合或任何训练收益。
-/

namespace ClosedLoopGate

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 等距反馈的单步范数恒等式。 -/
theorem norm_sq_feedback (R : E ≃ₗᵢ[ℝ] E) (η : ℝ) (v : E) :
    ‖(1 - η) • v + η • R v‖ ^ 2 = ‖v‖ ^ 2 - η * (1 - η) * ‖R v - v‖ ^ 2 := by
  have hR : ‖R v‖ = ‖v‖ := R.norm_map v
  have hinner : ⟪R v, v⟫ = ‖v‖ ^ 2 - ‖R v - v‖ ^ 2 / 2 := by
    have h2 := norm_sub_sq_real (R v) v
    rw [hR] at h2
    linarith
  have hexp : ‖(1 - η) • v + η • R v‖ ^ 2
      = (1 - η) ^ 2 * ‖v‖ ^ 2 + η ^ 2 * ‖v‖ ^ 2
        + 2 * ((1 - η) * η * ⟪v, R v⟫) := by
    rw [norm_add_sq_real]
    rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      mul_pow, mul_pow, sq_abs, sq_abs]
    rw [real_inner_smul_left, real_inner_smul_right, hR]
    ring
  have hcomm : ⟪v, R v⟫ = ⟪R v, v⟫ := real_inner_comm _ _
  rw [hexp, hcomm, hinner]
  ring

/-- 反馈不放大范数：`η ∈ [0,1]`。 -/
theorem norm_feedback_le (R : E ≃ₗᵢ[ℝ] E) {η : ℝ} (h0 : 0 ≤ η) (h1 : η ≤ 1) (v : E) :
    ‖(1 - η) • v + η • R v‖ ≤ ‖v‖ := by
  have h := norm_sq_feedback R η v
  have hnn : 0 ≤ η * (1 - η) * ‖R v - v‖ ^ 2 := by
    have : 0 ≤ η * (1 - η) := mul_nonneg h0 (by linarith)
    positivity
  have hsq : ‖(1 - η) • v + η • R v‖ ^ 2 ≤ ‖v‖ ^ 2 := by
    rw [h]; linarith
  nlinarith [norm_nonneg ((1 - η) • v + η • R v), norm_nonneg v]

/-- 失帧反馈严格缩小：`η ∈ (0,1)` 且 `R v ≠ v`。 -/
theorem norm_feedback_lt (R : E ≃ₗᵢ[ℝ] E) {η : ℝ} (h0 : 0 < η) (h1 : η < 1) (v : E)
    (hne : R v ≠ v) :
    ‖(1 - η) • v + η • R v‖ < ‖v‖ := by
  have h := norm_sq_feedback R η v
  have hd : 0 < ‖R v - v‖ ^ 2 := by
    have : R v - v ≠ 0 := sub_ne_zero.mpr hne
    positivity
  have hcoef : 0 < η * (1 - η) := mul_pos h0 (by linarith)
  have hsq : ‖(1 - η) • v + η • R v‖ ^ 2 < ‖v‖ ^ 2 := by
    rw [h]
    nlinarith [mul_pos hcoef hd]
  nlinarith [norm_nonneg ((1 - η) • v + η • R v), norm_nonneg v]

/-- 失帧反馈的迭代形式：总缩短量 = 逐步偏差的累积（塌缩预算）。 -/
def feedbackMap (R : E ≃ₗᵢ[ℝ] E) (η : ℝ) (v : E) : E :=
  (1 - η) • v + η • R v

theorem norm_sq_feedback_iter (R : E ≃ₗᵢ[ℝ] E) (η : ℝ) (t : ℕ) (v : E) :
    ‖(feedbackMap R η)^[t] v‖ ^ 2
      = ‖v‖ ^ 2 - η * (1 - η) *
        ∑ k ∈ Finset.range t, ‖R ((feedbackMap R η)^[k] v) - (feedbackMap R η)^[k] v‖ ^ 2 := by
  induction t with
  | zero => simp
  | succ k ih =>
      have hstep : ‖(feedbackMap R η)^[k + 1] v‖ ^ 2
          = ‖(feedbackMap R η)^[k] v‖ ^ 2
            - η * (1 - η) *
              ‖R ((feedbackMap R η)^[k] v) - (feedbackMap R η)^[k] v‖ ^ 2 := by
        rw [Function.iterate_succ_apply']
        simpa [feedbackMap] using norm_sq_feedback R η ((feedbackMap R η)^[k] v)
      rw [hstep, ih, Finset.sum_range_succ]
      ring

/-- 塌缩预算：`η∈(0,1)` 时总偏差不超过 `‖v‖²/(η(1−η))`。 -/
theorem feedback_deviation_sum_le (R : E ≃ₗᵢ[ℝ] E) {η : ℝ} (h0 : 0 < η) (h1 : η < 1)
    (t : ℕ) (v : E) :
    ∑ k ∈ Finset.range t, ‖R ((feedbackMap R η)^[k] v) - (feedbackMap R η)^[k] v‖ ^ 2
      ≤ ‖v‖ ^ 2 / (η * (1 - η)) := by
  have hcoef : 0 < η * (1 - η) := mul_pos h0 (by linarith)
  have h := norm_sq_feedback_iter R η t v
  have hnn : 0 ≤ ‖(feedbackMap R η)^[t] v‖ ^ 2 := sq_nonneg _
  have hle : (∑ k ∈ Finset.range t,
      ‖R ((feedbackMap R η)^[k] v) - (feedbackMap R η)^[k] v‖ ^ 2) * (η * (1 - η))
      ≤ ‖v‖ ^ 2 := by
    rw [h] at hnn
    nlinarith
  rw [le_div_iff₀ hcoef]
  linarith

/-- 非等距帧误差的范数上界：`‖(1−η)v+ηRv‖ ≤ ((1−η)+η‖R‖)‖v‖`。 -/
theorem norm_feedback_le_of_opNorm (R : E →L[ℝ] E) {r η : ℝ} (hr : ‖R‖ ≤ r)
    (h0 : 0 ≤ η) (h1 : η ≤ 1) (v : E) :
    ‖(1 - η) • v + η • R v‖ ≤ ((1 - η) + η * r) * ‖v‖ := by
  have h1' : |1 - η| = 1 - η := abs_of_nonneg (by linarith)
  calc
    ‖(1 - η) • v + η • R v‖ ≤ ‖(1 - η) • v‖ + ‖η • R v‖ := norm_add_le _ _
    _ = (1 - η) * ‖v‖ + η * ‖R v‖ := by
      rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, h1', abs_of_nonneg h0]
    _ ≤ (1 - η) * ‖v‖ + η * (r * ‖v‖) := by
      have hRv : ‖R v‖ ≤ r * ‖v‖ := le_trans (R.le_opNorm v) (by
        have : 0 ≤ ‖v‖ := norm_nonneg v
        nlinarith)
      nlinarith
    _ = ((1 - η) + η * r) * ‖v‖ := by ring

/-- 稳健门控（开）：偏差上界满足 `η(‖b̂‖+δ) < (1−c)E` ⇒ 反馈严格优于旁路。 -/
theorem robust_gate_open {c E b_hat δ B eta : ℝ}
    (h : eta * (b_hat + δ) < (1 - c) * E) (hB : B ≤ eta * (b_hat + δ)) :
    c * E + B < E := by
  nlinarith

/-- 稳健门控（关）：`η(‖b̂‖−δ) ≥ (1−c)E` ⇒ 反馈不优于旁路，应保持预测。 -/
theorem robust_gate_close {c E b_hat δ B eta : ℝ}
    (h : (1 - c) * E ≤ eta * (b_hat - δ)) (hB : eta * (b_hat - δ) ≤ B) :
    E ≤ c * E + B := by
  nlinarith

/-- 每步门控判据：反馈后误差 `≤ cE+B`，反馈优于旁路 `⇔ B < (1−c)E`。 -/
theorem feedback_helps_iff {c E B : ℝ} :
    c * E + B < E ↔ B < (1 - c) * E := by
  constructor <;> intro h <;> nlinarith

/-- 偏置递推的几何收敛：误差到稳态的距离每步乘 `c`。 -/
theorem geom_error (c β : ℝ) (h0 : 0 ≤ c) (h1 : c < 1) (t : ℕ) (e0 : ℝ) :
    |(β / (1 - c) + c ^ t * (e0 - β / (1 - c))) - β / (1 - c)|
      = c ^ t * |e0 - β / (1 - c)| := by
  induction t with
  | zero => simp
  | succ k ih =>
      have hrec : β / (1 - c) + c ^ (k + 1) * (e0 - β / (1 - c))
          = c * (β / (1 - c) + c ^ k * (e0 - β / (1 - c))) + β := by
        have hc1 : c ≠ 1 := ne_of_lt h1
        field_simp
        ring
      have hshift : c * (β / (1 - c) + c ^ k * (e0 - β / (1 - c))) + β - β / (1 - c)
          = c * ((β / (1 - c) + c ^ k * (e0 - β / (1 - c))) - β / (1 - c)) := by
        have hc1 : c ≠ 1 := ne_of_lt h1
        field_simp
        ring
      rw [hrec, hshift, abs_mul, abs_of_nonneg h0, ih]
      ring

/-- 稳态唯一：`e = c e + β`、`c < 1` ⇒ `e = β/(1−c)`。 -/
theorem fixed_point_bias {c β e : ℝ} (h1 : c < 1) (h : e = c * e + β) :
    e = β / (1 - c) := by
  have hc : c ≠ 1 := ne_of_lt h1
  field_simp
  linarith

end ClosedLoopGate
