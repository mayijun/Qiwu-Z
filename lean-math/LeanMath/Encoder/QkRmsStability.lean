import Mathlib

/-!
# QK 归一化下的注意力 logit 稳定性（DEV §2.2.119.10）

本文件给出「在 Q/K 投影后做逐头 RMS 归一化」这一候选结构的最小代数事实。
它不证明训练收益，只把三件可检查的事写成命题：

1. `rms_dir_smul_invariant`：逐 token 各向同性缩放不改变归一化方向，
   因而 `q·k` 的 logit 对该缩放不变（注意力分布对残差流整体尺度漂移免疫）。
2. `logit_abs_le`：若 `‖q‖,‖k‖ ≤ √n`，则 `|q·k|/√n ≤ √n`，
   即 logit 的绝对值有与输入尺度无关的常数上界。
3. `logit_gap_le` / `softmax_ratio_le`：同一 query 下任意两 key 的 logit 差
   ≤ `2√n`，故 softmax 概率比 ≤ `exp(2√n)`，不会因尺度漂移饱和。

边界：只涉及有限维实内积与标量缩放；不涉及训练动力学、梯度条件数、
逐头划分与帧旋转的交换性（QK 归一化**不**与跨头正交帧交换，见 §2.2.119.10 的
前提说明）、也不证明语义或检索收益。
-/

namespace QkRmsStability

open scoped InnerProductSpace

section Scale

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 逐 token 各向同性缩放不改变 RMS 归一化方向：
`(‖c•x‖)⁻¹ • (c•x) = (‖x‖)⁻¹ • x`（`c > 0`）。 -/
theorem rms_dir_smul_invariant (c : ℝ) (hc : 0 < c) (x : E) (hx : x ≠ 0) :
    (‖c • x‖)⁻¹ • (c • x) = (‖x‖)⁻¹ • x := by
  have hnorm : ‖c • x‖ = c * ‖x‖ := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hc]
  have hxnorm : ‖x‖ ≠ 0 := norm_ne_zero_iff.2 hx
  rw [hnorm, smul_smul]
  congr 1
  field_simp

end Scale

section Logits

/-- 单位 RMS 假设下的 logit 上界：`|⟪q,k⟫| / √n ≤ √n`。 -/
theorem logit_abs_le {n : ℕ} (hn : 1 ≤ n) {q k : EuclideanSpace ℝ (Fin n)}
    (hq : ‖q‖ ≤ Real.sqrt (n : ℝ)) (hk : ‖k‖ ≤ Real.sqrt (n : ℝ)) :
    |⟪q, k⟫_ℝ| / Real.sqrt (n : ℝ) ≤ Real.sqrt (n : ℝ) := by
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hspos : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.2 hnpos
  have h1 : |⟪q, k⟫_ℝ| ≤ ‖q‖ * ‖k‖ := abs_real_inner_le_norm q k
  have h2 : ‖q‖ * ‖k‖ ≤ (n : ℝ) := by
    have hmul := mul_le_mul hq hk (norm_nonneg k) (le_of_lt hspos)
    rwa [Real.mul_self_sqrt (le_of_lt hnpos)] at hmul
  have h3 : |⟪q, k⟫_ℝ| ≤ (n : ℝ) := le_trans h1 h2
  calc |⟪q, k⟫_ℝ| / Real.sqrt (n : ℝ)
      ≤ (n : ℝ) / Real.sqrt (n : ℝ) :=
        div_le_div_of_nonneg_right h3 (le_of_lt hspos)
    _ = Real.sqrt (n : ℝ) := by
        rw [div_eq_iff (ne_of_gt hspos)]
        exact (Real.mul_self_sqrt (le_of_lt hnpos)).symm

/-- 同一 query 下任意两 key 的 logit 差有界：`≤ 2√n`。 -/
theorem logit_gap_le {n : ℕ} (hn : 1 ≤ n) {q k₁ k₂ : EuclideanSpace ℝ (Fin n)}
    (hq : ‖q‖ ≤ Real.sqrt (n : ℝ)) (h1 : ‖k₁‖ ≤ Real.sqrt (n : ℝ))
    (h2 : ‖k₂‖ ≤ Real.sqrt (n : ℝ)) :
    |⟪q, k₁⟫_ℝ / Real.sqrt (n : ℝ) - ⟪q, k₂⟫_ℝ / Real.sqrt (n : ℝ)|
      ≤ 2 * Real.sqrt (n : ℝ) := by
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hspos : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.2 hnpos
  have hsub : ‖k₁ - k₂‖ ≤ 2 * Real.sqrt (n : ℝ) := by
    calc ‖k₁ - k₂‖ ≤ ‖k₁‖ + ‖k₂‖ := norm_sub_le _ _
      _ ≤ Real.sqrt (n : ℝ) + Real.sqrt (n : ℝ) := add_le_add h1 h2
      _ = 2 * Real.sqrt (n : ℝ) := by ring
  have hinner : |⟪q, k₁ - k₂⟫_ℝ| ≤ Real.sqrt (n : ℝ) * (2 * Real.sqrt (n : ℝ)) := by
    calc |⟪q, k₁ - k₂⟫_ℝ| ≤ ‖q‖ * ‖k₁ - k₂‖ := abs_real_inner_le_norm _ _
      _ ≤ Real.sqrt (n : ℝ) * (2 * Real.sqrt (n : ℝ)) :=
          mul_le_mul hq hsub (norm_nonneg _) (le_of_lt hspos)
  have hrewrite : ⟪q, k₁⟫_ℝ / Real.sqrt (n : ℝ) - ⟪q, k₂⟫_ℝ / Real.sqrt (n : ℝ)
      = ⟪q, k₁ - k₂⟫_ℝ / Real.sqrt (n : ℝ) := by
    rw [inner_sub_right, sub_div]
  have hgoal : |⟪q, k₁ - k₂⟫_ℝ / Real.sqrt (n : ℝ)|
      = |⟪q, k₁ - k₂⟫_ℝ| / Real.sqrt (n : ℝ) := by
    rw [abs_div, abs_of_pos hspos]
  rw [hrewrite, hgoal]
  have hconst : Real.sqrt (n : ℝ) * (2 * Real.sqrt (n : ℝ)) / Real.sqrt (n : ℝ)
      = 2 * Real.sqrt (n : ℝ) := by
    field_simp
  calc |⟪q, k₁ - k₂⟫_ℝ| / Real.sqrt (n : ℝ)
      ≤ (Real.sqrt (n : ℝ) * (2 * Real.sqrt (n : ℝ))) / Real.sqrt (n : ℝ) :=
        div_le_div_of_nonneg_right hinner (le_of_lt hspos)
    _ = 2 * Real.sqrt (n : ℝ) := hconst

/-- softmax 概率比上界：`exp(logit₁ - logit₂) ≤ exp(2√n)`。 -/
theorem softmax_ratio_le {n : ℕ} (hn : 1 ≤ n) {q k₁ k₂ : EuclideanSpace ℝ (Fin n)}
    (hq : ‖q‖ ≤ Real.sqrt (n : ℝ)) (h1 : ‖k₁‖ ≤ Real.sqrt (n : ℝ))
    (h2 : ‖k₂‖ ≤ Real.sqrt (n : ℝ)) :
    Real.exp (⟪q, k₁⟫_ℝ / Real.sqrt (n : ℝ) - ⟪q, k₂⟫_ℝ / Real.sqrt (n : ℝ))
      ≤ Real.exp (2 * Real.sqrt (n : ℝ)) := by
  apply Real.exp_le_exp.2
  exact le_trans (le_abs_self _) (logit_gap_le hn hq h1 h2)

end Logits

end QkRmsStability
