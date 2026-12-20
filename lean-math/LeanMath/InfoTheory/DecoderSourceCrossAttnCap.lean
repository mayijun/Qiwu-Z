import Mathlib

/-! # Decoder source cross-attention 残差范数上界（DEV §2.2.209 / C646 候选）

C640 路径分解显示 M4 post cross-attn 的 message/hidden 范数比在 300 步增长到
0.6607，移除 cross-attn 反而使 own-source CE 降低 0.7375 nat。候选机制按 token
对 cross-attn message 做径向限幅：

  s = 1                                （‖m‖ = 0）
  s = min 1 (c * ‖h‖ / ‖m‖)            （‖m‖ ≠ 0）
  m̃ = s • m,  h' = h + γ m̃

本文件只证明有限代数边界：
1. `capScale_nonneg` / `capScale_le_one`：限幅系数位于 [0,1]；
2. `capScale_mul_norm_le`：‖m̃‖ ≤ c ‖h‖（残差范数/隐藏范数比上界 c）；
3. `capScale_eq_one_of_le_norm` / `cap_below_threshold_old_path`：
   未超预算时 s=1，逐位恢复旧残差路径 `h + γ m`（γ=1 时 `h + m`）；
4. `cap_zero_message_unchanged`：m=0 时输出不变；
5. `cap_same_message_same_output`：两源产生同一 message 时，限幅后输出仍相同；

**不声称**：不证 CE 改善、源敏感度保留、训练收敛/泛化；不证 softmax 权重归一；
限幅可能使方向相同但范数不同的两个 message 被压到同一幅度，从而缩小源差；
仅当方向不同时方向差异保留。c=0 在 Lean 中给出零 message，但生产实现把
cfg=0 解释为“关闭该机制、走旧路径”，二者语义边界不同。实现使用逐 token RMS
（固定 d 时与 ℓ2 范数只差常数因子 √d，比值相同）。
-/

namespace DecoderSourceCrossAttnCap

open Finset BigOperators

/-- 径向限幅系数：m=0 时取 1，否则 min(1, c‖h‖/‖m‖)。 -/
noncomputable def capScale {E : Type*} [NormedAddCommGroup E]
    (c : ℝ) (h m : E) : ℝ :=
  if ‖m‖ = 0 then 1 else min 1 (c * ‖h‖ / ‖m‖)

theorem capScale_nonneg {E : Type*} [NormedAddCommGroup E]
    {c : ℝ} (hc : 0 ≤ c) (h m : E) : 0 ≤ capScale c h m := by
  unfold capScale
  split_ifs with hm
  · norm_num
  · exact le_min (by norm_num)
      (div_nonneg (mul_nonneg hc (norm_nonneg h)) (norm_nonneg m))

theorem capScale_le_one {E : Type*} [NormedAddCommGroup E]
    (c : ℝ) (h m : E) : capScale c h m ≤ 1 := by
  unfold capScale
  split_ifs with hm
  · norm_num
  · exact min_le_left _ _

/-- 核心范数上界：限幅后的 message 满足 ‖m̃‖ ≤ c‖h‖（c ≥ 0）。 -/
theorem capScale_mul_norm_le {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E]
    {c : ℝ} (hc : 0 ≤ c) (h m : E) :
    ‖capScale c h m • m‖ ≤ c * ‖h‖ := by
  unfold capScale
  by_cases hm : ‖m‖ = 0
  · simp only [hm, ite_true, one_smul]
    exact mul_nonneg hc (norm_nonneg h)
  · simp only [hm, ite_false]
    have hmpos : 0 < ‖m‖ := lt_of_le_of_ne (norm_nonneg m) (Ne.symm hm)
    have hnonneg : 0 ≤ min 1 (c * ‖h‖ / ‖m‖) :=
      le_min (by norm_num)
        (div_nonneg (mul_nonneg hc (norm_nonneg h)) (norm_nonneg m))
    have hle : min 1 (c * ‖h‖ / ‖m‖) ≤ c * ‖h‖ / ‖m‖ := min_le_right _ _
    calc
      ‖min 1 (c * ‖h‖ / ‖m‖) • m‖
          = |min 1 (c * ‖h‖ / ‖m‖)| * ‖m‖ := norm_smul _ _
      _ = min 1 (c * ‖h‖ / ‖m‖) * ‖m‖ := by
            rw [abs_of_nonneg hnonneg]
      _ ≤ (c * ‖h‖ / ‖m‖) * ‖m‖ := by
            exact mul_le_mul_of_nonneg_right hle (norm_nonneg m)
      _ = c * ‖h‖ := by
            field_simp [hm]

/-- Post-gate composition (C755 / DEV §2.2.247): fixed nonnegative gate γ times
the capped message still satisfies the relative bound with constant γ·c. -/
theorem postGate_capScale_norm_le {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] {c gate : ℝ} (hc : 0 ≤ c) (hgate : 0 ≤ gate) (h m : E) :
    ‖gate • (capScale c h m • m)‖ ≤ gate * (c * ‖h‖) := by
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hgate]
  exact mul_le_mul_of_nonneg_left (capScale_mul_norm_le hc h m) hgate

/-- If γ·c ≤ ρ, the post-gate capped message satisfies ‖γ m̃‖ ≤ ρ‖h‖. -/
theorem postGate_capScale_ratio_le {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] {c gate rho : ℝ} (hc : 0 ≤ c) (hgate : 0 ≤ gate)
    (hbound : gate * c ≤ rho) (h m : E) :
    ‖gate • (capScale c h m • m)‖ ≤ rho * ‖h‖ := by
  calc
    ‖gate • (capScale c h m • m)‖
        ≤ gate * (c * ‖h‖) := postGate_capScale_norm_le hc hgate h m
    _ = (gate * c) * ‖h‖ := by ring
    _ ≤ rho * ‖h‖ := mul_le_mul_of_nonneg_right hbound (norm_nonneg h)

/-- 未超预算（‖m‖ ≤ c‖h‖）时限幅系数为 1。 -/
theorem capScale_eq_one_of_le_norm {E : Type*} [NormedAddCommGroup E]
    (h m : E) {c : ℝ} (hle : ‖m‖ ≤ c * ‖h‖) : capScale c h m = 1 := by
  unfold capScale
  by_cases hm : ‖m‖ = 0
  · simp [hm]
  · simp only [hm, ite_false]
    have hmpos : 0 < ‖m‖ := lt_of_le_of_ne (norm_nonneg m) (Ne.symm hm)
    have hratio : 1 ≤ c * ‖h‖ / ‖m‖ := by
      rw [one_le_div hmpos]
      exact hle
    exact min_eq_left hratio

/-- 未超预算时逐位恢复旧残差路径 `h + γ m`（取 γ=1）。 -/
theorem cap_below_threshold_old_path {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (h m : E) {c : ℝ} (hle : ‖m‖ ≤ c * ‖h‖) :
    h + capScale c h m • m = h + m := by
  rw [capScale_eq_one_of_le_norm h m hle, one_smul]

/-- Below the cap threshold the post-gate path reduces to h + γ m. -/
theorem postGate_below_threshold_old_path {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (h m : E) {c gate : ℝ} (hle : ‖m‖ ≤ c * ‖h‖) :
    h + gate • (capScale c h m • m) = h + gate • m := by
  rw [capScale_eq_one_of_le_norm h m hle, one_smul]

/-- message 为零时输出不变。 -/
theorem cap_zero_message_unchanged {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (h : E) (m : E) (c : ℝ) (hm : m = 0) :
    h + capScale c h m • m = h := by
  simp [hm]

/-- 两源产生同一 message 时，限幅后输出仍相同（下游任意读出相同）。 -/
theorem cap_same_message_same_output {E O : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (g : E → O) (h : E) (m1 m2 : E) (c : ℝ)
    (hm : m1 = m2) :
    g (h + capScale c h m1 • m1) = g (h + capScale c h m2 • m2) := by
  rw [hm]

end DecoderSourceCrossAttnCap
