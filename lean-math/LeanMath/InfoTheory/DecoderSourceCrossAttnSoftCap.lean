import Mathlib

/-! # Decoder source cross-attention 软饱和残差上界（DEV §2.2.211 / C647 候选）

C646 的硬 clamp `min(1, ρr_h/r_m)` 在 r_m ≥ ρr_h 后进入平坦区，把源相关的
message 范数差异压平，分支退化为贴上限的源无关常量方向（G1/G2 源敏感坍缩）。
候选软饱和：对每 token，令 R = ρ‖h‖、r = ‖m‖，
  s = R / sqrt(r² + R²),  m̃ = s • m
则 ‖m̃‖ = rR/sqrt(r²+R²) < R（范数上界），且在 R>0 时关于 r 严格单调递增，
平方比 r²/(r²+R²) 严格递增，源 message 的幅度差异不会被压平。

本文件证明：
1. `softFactor_nonneg` / `softFactor_le_one`：s∈[0,1]；
2. `softFactor_mul_le`：s*r ≤ R（残差范数上界 ρ‖h‖）；
3. `softNormSq_strictMono`：0<R 时 r↦r²/(r²+R²) 严格单调递增；
4. `soft_same_message_same_output`：同 message 同输出；
5. `soft_zero_message_unchanged`：零 message 不改变 hidden；

**不声称**：不证 CE、源敏感、训练收敛/泛化；eps>0 的实际实现严格小于 R；
R=0 时 ℝ 的 x/0=0 与 torch 需 eps 的数值边界不同；生产实现默认 cap=0 走
旧路径，激活时始终变换（无硬阈值恒等区）。
-/

namespace DecoderSourceCrossAttnSoftCap

open Finset BigOperators

/-- 软饱和系数 `R / sqrt(r² + R²)`（ℝ 中除零为 0）。 -/
noncomputable def softFactor (R r : ℝ) : ℝ :=
  R / Real.sqrt (r ^ 2 + R ^ 2)

theorem softFactor_nonneg {R r : ℝ} (hR : 0 ≤ R) : 0 ≤ softFactor R r := by
  unfold softFactor
  exact div_nonneg hR (Real.sqrt_nonneg _)

theorem softFactor_le_one {R r : ℝ} (hR : 0 ≤ R) : softFactor R r ≤ 1 := by
  unfold softFactor
  by_cases h0 : R = 0
  · simp [h0]
  · have hRpos : 0 < R := lt_of_le_of_ne hR (Ne.symm h0)
    have hsq : R ^ 2 ≤ r ^ 2 + R ^ 2 := by nlinarith [sq_nonneg r]
    have hroot_nonneg : 0 ≤ Real.sqrt (r ^ 2 + R ^ 2) := Real.sqrt_nonneg _
    have hroot : R ≤ Real.sqrt (r ^ 2 + R ^ 2) := by
      have hsq' : R ^ 2 ≤ (Real.sqrt (r ^ 2 + R ^ 2)) ^ 2 := by
        rw [Real.sq_sqrt (by positivity)]
        exact hsq
      exact (sq_le_sq₀ hR hroot_nonneg).mp hsq'
    rw [div_le_one (by positivity)]
    exact hroot

/-- 残差范数上界：软饱和后的 ‖m̃‖ = s * r ≤ R = ρ‖h‖。 -/
theorem softFactor_mul_le {R r : ℝ} (hR : 0 ≤ R) (hr : 0 ≤ r) :
    softFactor R r * r ≤ R := by
  unfold softFactor
  by_cases hR0 : R = 0
  · simp [hR0]
  · have hRpos : 0 < R := lt_of_le_of_ne hR (Ne.symm hR0)
    have hsumpos : 0 < r ^ 2 + R ^ 2 := by
      nlinarith [sq_nonneg r, sq_pos_of_pos hRpos]
    have hrootpos : 0 < Real.sqrt (r ^ 2 + R ^ 2) := Real.sqrt_pos.mpr hsumpos
    have hrle : r ≤ Real.sqrt (r ^ 2 + R ^ 2) := by
      have hroot_nonneg : 0 ≤ Real.sqrt (r ^ 2 + R ^ 2) := le_of_lt hrootpos
      have hsqle : r ^ 2 ≤ (Real.sqrt (r ^ 2 + R ^ 2)) ^ 2 := by
        rw [Real.sq_sqrt (le_of_lt hsumpos)]
        nlinarith [sq_nonneg R]
      exact (sq_le_sq₀ hr hroot_nonneg).mp hsqle
    have hmul : R * r ≤ R * Real.sqrt (r ^ 2 + R ^ 2) :=
      mul_le_mul_of_nonneg_left hrle hR
    calc
      R / Real.sqrt (r ^ 2 + R ^ 2) * r
          = (R * r) / Real.sqrt (r ^ 2 + R ^ 2) := by ring
      _ ≤ (R * Real.sqrt (r ^ 2 + R ^ 2)) / Real.sqrt (r ^ 2 + R ^ 2) := by
            exact div_le_div_of_nonneg_right hmul (le_of_lt hrootpos)
      _ = R := by field_simp [ne_of_gt hrootpos]

/-- Post-gate composition (C756 / DEV §2.2.248): fixed nonnegative gate γ times
the soft-capped message satisfies ‖γ • m̃‖ ≤ γ·R = γ·ρ‖h‖. -/
theorem postGate_softFactor_mul_le {R r gate : ℝ} (hR : 0 ≤ R) (hr : 0 ≤ r)
    (hgate : 0 ≤ gate) :
    gate * (softFactor R r * r) ≤ gate * R := by
  exact mul_le_mul_of_nonneg_left (softFactor_mul_le hR hr) hgate

/-- If γ·ρ ≤ ρ_post, the post-gate soft-capped message satisfies
‖γ • m̃‖ ≤ ρ_post‖h‖. -/
theorem postGate_softFactor_ratio_le {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] {rho gate rho_post : ℝ} (hrho : 0 ≤ rho)
    (hgate : 0 ≤ gate) (hbound : gate * rho ≤ rho_post) (h m : E) :
    ‖gate • (softFactor (rho * ‖h‖) ‖m‖ • m)‖ ≤ rho_post * ‖h‖ := by
  have hR : 0 ≤ rho * ‖h‖ := mul_nonneg hrho (norm_nonneg h)
  have hs : 0 ≤ softFactor (rho * ‖h‖) ‖m‖ := softFactor_nonneg hR
  have hnorm : ‖gate • (softFactor (rho * ‖h‖) ‖m‖ • m)‖
      = gate * (softFactor (rho * ‖h‖) ‖m‖ * ‖m‖) := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hgate, norm_smul,
      Real.norm_eq_abs, abs_of_nonneg hs]
  rw [hnorm]
  calc
    gate * (softFactor (rho * ‖h‖) ‖m‖ * ‖m‖)
        ≤ gate * (rho * ‖h‖) :=
          mul_le_mul_of_nonneg_left (softFactor_mul_le hR (norm_nonneg m)) hgate
    _ = (gate * rho) * ‖h‖ := by ring
    _ ≤ rho_post * ‖h‖ := mul_le_mul_of_nonneg_right hbound (norm_nonneg h)

/-- 平方范数比 `r²/(r²+R²)` 在 R>0 时关于 r 严格递增（保序，区别于硬 clamp 平台）。 -/
theorem softNormSq_strictMono {R r1 r2 : ℝ} (hR : 0 < R)
    (hr1 : 0 ≤ r1) (hlt : r1 < r2) :
    r1 ^ 2 / (r1 ^ 2 + R ^ 2) < r2 ^ 2 / (r2 ^ 2 + R ^ 2) := by
  have h1 : 0 < r1 ^ 2 + R ^ 2 := by positivity
  have h2 : 0 < r2 ^ 2 + R ^ 2 := by positivity
  have hsq : r1 ^ 2 < r2 ^ 2 := by nlinarith [sq_nonneg (r2 - r1), sq_nonneg r1, hlt]
  rw [div_lt_div_iff₀ h1 h2]
  nlinarith [sq_pos_of_pos hR, hsq]

theorem soft_same_message_same_output {E O : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (g : E → O) (h : E) (m1 m2 : E) (c : ℝ)
    (hm : m1 = m2) :
    g (h + (softFactor (c * ‖h‖) ‖m1‖) • m1)
      = g (h + (softFactor (c * ‖h‖) ‖m2‖) • m2) := by
  rw [hm]

theorem soft_zero_message_unchanged {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (h : E) (m : E) (c : ℝ) (hm : m = 0) :
    h + (softFactor (c * ‖h‖) ‖m‖) • m = h := by
  simp [hm]

end DecoderSourceCrossAttnSoftCap
