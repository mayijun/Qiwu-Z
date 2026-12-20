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
4. `softNorm_strictMono`：0<R 时实际输出范数 r↦s*r 严格单调递增（保序）；
5. `softNorm_hasDerivAt` / `softNorm_deriv_pos`：径向导数
   d/dr(s*r)=R³/(r²+R²)^(3/2)>0（有限 r 处径向梯度非退化）；
6. `soft_same_message_same_output`：同 message 同输出；
7. `soft_zero_message_unchanged`：零 message 不改变 hidden；

**不声称**：不证 CE、源敏感、训练收敛/泛化；eps>0 的实际实现严格小于 R；
R=0 时 ℝ 的 x/0=0 与 torch 需 eps 的数值边界不同；生产实现默认 cap=0 走
旧路径，激活时始终变换（无硬阈值恒等区）。径向导数严格正只说明标量径向
因子在有限 r 处不进入硬 clamp 的零梯度平台，不代表完整参数梯度非零或
autograd 行为。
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

/-- 实际输出范数 `s(r)*r` 在 R>0 时关于 r 严格递增：保序，不在硬阈值处出现平台。 -/
theorem softNorm_strictMono {R r1 r2 : ℝ} (hR : 0 < R)
    (hr1 : 0 ≤ r1) (hlt : r1 < r2) :
    softFactor R r1 * r1 < softFactor R r2 * r2 := by
  have hR0 : 0 ≤ R := le_of_lt hR
  have hr2 : 0 ≤ r2 := le_of_lt (lt_of_le_of_lt hr1 hlt)
  have hsq := softNormSq_strictMono hR hr1 hlt
  have hpos1 : 0 < r1 ^ 2 + R ^ 2 := by positivity
  have hpos2 : 0 < r2 ^ 2 + R ^ 2 := by positivity
  have hleft : (softFactor R r1 * r1) ^ 2 = R ^ 2 * (r1 ^ 2 / (r1 ^ 2 + R ^ 2)) := by
    unfold softFactor
    rw [mul_pow, div_pow, Real.sq_sqrt (le_of_lt hpos1)]
    field_simp [ne_of_gt (Real.sqrt_pos.mpr hpos1)]
  have hright : (softFactor R r2 * r2) ^ 2 = R ^ 2 * (r2 ^ 2 / (r2 ^ 2 + R ^ 2)) := by
    unfold softFactor
    rw [mul_pow, div_pow, Real.sq_sqrt (le_of_lt hpos2)]
    field_simp [ne_of_gt (Real.sqrt_pos.mpr hpos2)]
  have hnn1 : 0 ≤ softFactor R r1 * r1 :=
    mul_nonneg (softFactor_nonneg hR0) hr1
  have hnn2 : 0 ≤ softFactor R r2 * r2 :=
    mul_nonneg (softFactor_nonneg hR0) hr2
  have hsq_lt : (softFactor R r1 * r1) ^ 2 < (softFactor R r2 * r2) ^ 2 := by
    rw [hleft, hright]
    exact mul_lt_mul_of_pos_left hsq (sq_pos_of_pos hR)
  exact (sq_lt_sq₀ hnn1 hnn2).mp hsq_lt

/-- 软饱和径向映射 `r ↦ s(r) * r` 在 R>0 处的导数。 -/
theorem softNorm_hasDerivAt {R r : ℝ} (hR : 0 < R) :
    HasDerivAt (fun x : ℝ => softFactor R x * x)
      (R ^ 3 / (Real.sqrt (r ^ 2 + R ^ 2)) ^ 3) r := by
  have hpos : 0 < r ^ 2 + R ^ 2 := by positivity
  have hsqrtpos : 0 < Real.sqrt (r ^ 2 + R ^ 2) := Real.sqrt_pos.mpr hpos
  have hsqrtne : Real.sqrt (r ^ 2 + R ^ 2) ≠ 0 := ne_of_gt hsqrtpos
  have hnum : HasDerivAt (fun x : ℝ => R * x) R r := by
    simpa using (hasDerivAt_id r).const_mul R
  have hden : HasDerivAt (fun x : ℝ => Real.sqrt (x ^ 2 + R ^ 2))
      (r / Real.sqrt (r ^ 2 + R ^ 2)) r := by
    have hx2 : HasDerivAt (fun x : ℝ => x ^ 2 + R ^ 2) (2 * r) r := by
      have h := (hasDerivAt_pow 2 r).add_const (R ^ 2)
      simpa [add_comm] using h
    have hs := (Real.hasDerivAt_sqrt (x := r ^ 2 + R ^ 2) (ne_of_gt hpos)).comp r hx2
    have hs2 : HasDerivAt (fun x : ℝ => Real.sqrt (x ^ 2 + R ^ 2))
        (1 / (2 * Real.sqrt (r ^ 2 + R ^ 2)) * (2 * r)) r := by
      simpa [Function.comp_def] using hs
    convert hs2 using 1
    field_simp [hsqrtne]
  have hdiv := hnum.div hden hsqrtne
  have hfun : (fun x : ℝ => softFactor R x * x) =
      (fun x : ℝ => (R * x) / Real.sqrt (x ^ 2 + R ^ 2)) := by
    funext x
    unfold softFactor
    ring
  rw [hfun]
  convert hdiv using 1
  field_simp [hsqrtne]
  rw [Real.sq_sqrt (le_of_lt hpos)]
  ring

/-- 有限 r 处径向导数严格为正：软饱和没有硬 clamp 的零梯度平台。 -/
theorem softNorm_deriv_pos {R r : ℝ} (hR : 0 < R) :
    0 < R ^ 3 / (Real.sqrt (r ^ 2 + R ^ 2)) ^ 3 := by
  have hpos : 0 < r ^ 2 + R ^ 2 := by positivity
  have hsqrtpos : 0 < Real.sqrt (r ^ 2 + R ^ 2) := Real.sqrt_pos.mpr hpos
  positivity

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
