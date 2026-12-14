import Mathlib

/-! # 谱带证书：条件数给 PR/d 的下界（DEV §2.2.106）

**问题来源（C354 实测）。** 100 步语义目标训练后，同一 eval1024 上
pooled PR/d 从 .0759 掉到 .0478（0.63×）；但逐样本 pooled 位移
‖z−z⁰‖ = 11.76，而 ‖z⁰‖ = 13.66（位移是信号尺度的 86%），
协方差扰动 ‖ΔC‖₂ = 2.31 与 λ_max = 2.89 同量级。把这些数代入
§2.2.96 (96.7) 的 Weyl 夹层，下界为 0——**证书是空的**。因此
“冻结源位移球”无法在产生对齐增益的移动尺度上保证 PR。

**替代证书（本文件）。** 不约束位移，约束**谱带**：若协方差的全部特征值
落在 [μ, ν]（0 < μ ≤ ν），则

  PR/d = (Σλ)² / (d Σλ²) ≥ (μ/ν)².

证明只用两条求和界：Σλ ≥ dμ、Σλ² ≤ dν²。机制含义是
“**条件数上界即 PR 下界**”：把谱压进 [μ, ν] 就保证 PR/d ≥ 1/κ²（κ=ν/μ）。

**边界（诚实）。**
- 该下界**不紧**：谱只有两个值时（μ 与 ν 各占一半），真实 PR/d
  为 (1+r)²/(2(1+r²))（r=μ/ν），远大于 r²（r=0.247 时真实 .733、界 .061）。
  因此它是“保底”，不是“目标”。
- 只约束谱，**不约束语义**：投影会改变读出，读出保持需要另证。
- 不验证存在性、可微性、投影后仍是任务下降方向，也不验证有限样本估计误差。
-/

namespace SpectralBand

open Finset

/-- **主命题**：谱落在 [μ, ν]（0 < μ ≤ ν）⇒ PR/d ≥ (μ/ν)²。 -/
theorem pr_ge_ratio_sq {ι : Type*} [Fintype ι] [Nonempty ι]
    (lam : ι → ℝ) (mu nu : ℝ) (hmu : 0 < mu) (hnu : 0 < nu) (hmunu : mu ≤ nu)
    (hlo : ∀ i, mu ≤ lam i) (hhi : ∀ i, lam i ≤ nu) :
    (mu / nu) ^ 2 ≤
      (∑ i, lam i) ^ 2 / ((Fintype.card ι : ℝ) * ∑ i, lam i ^ 2) := by
  set d : ℝ := (Fintype.card ι : ℝ) with hd_def
  have hd : 0 < d := by
    rw [hd_def]
    exact_mod_cast Fintype.card_pos
  have hpos : ∀ i, 0 < lam i := fun i => lt_of_lt_of_le hmu (hlo i)
  -- Σλ ≥ d μ
  have hsum_lo : d * mu ≤ ∑ i, lam i := by
    have hle : ∑ i : ι, mu ≤ ∑ i, lam i :=
      Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => hlo i)
    have hconst : ∑ i : ι, mu = d * mu := by
      rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← hd_def]
    linarith [hle, hconst]
  -- Σλ² ≤ d ν²
  have hsum2_hi : ∑ i, lam i ^ 2 ≤ d * nu ^ 2 := by
    have hle : ∑ i, lam i ^ 2 ≤ ∑ i : ι, nu ^ 2 := by
      refine Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => ?_)
      nlinarith [hpos i, hhi i]
    have hconst : ∑ i : ι, nu ^ 2 = d * nu ^ 2 := by
      rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← hd_def]
    linarith [hle, hconst]
  have hsum2_pos : 0 < ∑ i, lam i ^ 2 := by
    have hle : ∑ i : ι, mu ^ 2 ≤ ∑ i, lam i ^ 2 := by
      refine Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => ?_)
      nlinarith [hlo i, hmu]
    have hpos_sum : 0 < ∑ i : ι, mu ^ 2 := by
      rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      have : 0 < (Fintype.card ι : ℝ) := by exact_mod_cast Fintype.card_pos
      positivity
    linarith [hle, hpos_sum]
  have hden_pos : 0 < d * ∑ i, lam i ^ 2 := by
    have : 0 < ∑ i, lam i ^ 2 := hsum2_pos
    positivity
  -- 交叉相乘：先证 (μ/ν)² · d·Σλ² ≤ (Σλ)²
  have hkey : (mu / nu) ^ 2 * (d * ∑ i, lam i ^ 2) ≤ (∑ i, lam i) ^ 2 := by
    have hstep : (mu / nu) ^ 2 * (d * ∑ i, lam i ^ 2) ≤
        (mu / nu) ^ 2 * (d * (d * nu ^ 2)) := by
      gcongr
    have hcollapse : (mu / nu) ^ 2 * (d * (d * nu ^ 2)) = mu ^ 2 * d ^ 2 := by
      field_simp
      try ring
    have hdm_pos : 0 < d * mu := mul_pos hd hmu
    have hsq : (d * mu) * (d * mu) ≤ (∑ i, lam i) * (∑ i, lam i) :=
      mul_self_le_mul_self hdm_pos.le hsum_lo
    have hnum : mu ^ 2 * d ^ 2 ≤ (∑ i, lam i) ^ 2 := by
      nlinarith [hsq]
    linarith [hstep, hcollapse, hnum]
  exact (le_div_iff₀ hden_pos).mpr hkey

/-- **特征值地板**：把谱逐项抬到 `max (lam i) mu` 后仍落在 [μ, ν]，
因此主命题的 PR 下界不变。这是“谱带投影”机制的代数依据。 -/
theorem pr_ge_ratio_sq_of_floor {ι : Type*} [Fintype ι] [Nonempty ι]
    (lam : ι → ℝ) (mu nu : ℝ) (hmu : 0 < mu) (hnu : 0 < nu) (hmunu : mu ≤ nu)
    (hhi : ∀ i, lam i ≤ nu) :
    (mu / nu) ^ 2 ≤
      (∑ i, max (lam i) mu) ^ 2 /
        ((Fintype.card ι : ℝ) * ∑ i, max (lam i) mu ^ 2) := by
  refine pr_ge_ratio_sq (fun i => max (lam i) mu) mu nu hmu hnu hmunu
    (fun i => le_max_right _ _) (fun i => ?_)
  exact max_le (hhi i) hmunu

end SpectralBand
