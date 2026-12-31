import Mathlib

/-!
# Decoder cross-attn 错源 token 替换（DSC）：两路径线性代理（L-DSC-*）

训练期以概率 `p` 把 decoder cross-attn 的源输入替换为历史队列中的错源源 Z token
（真实 `z`/reader 路径不变，标签 CE 不变）。与 PSSD（dropout 置空）的关键差别：
错源分支的风险包含 `B² v_s`（错源方差）项，即使 `c = 0`（源摘要与 z 不相关）
也会严格收缩直连路径权重；且 `p > 0` 使"z 路径不吸收源特异分量"的零风险点不再
存在：零超额风险当且仅当 z 吸收 `λ = b/a`（Lean `L_DSC_zero_excess`）。
-/

namespace DecoderSourceCorruption

/-- 错源替换混合风险（省略不可约方差 σ²）：
`L_p(A,B,λ) = (1-p)[(a-A-Bc)² v_z + (b-Aλ-B)² v_u]
 + p[(a-A)² v_z + (b-Aλ)² v_u + B² v_s]`。 -/
noncomputable def corruptRisk (a b c vz vu vs p A B lam : ℝ) : ℝ :=
  (1 - p) * ((a - A - B * c) ^ 2 * vz + (b - A * lam - B) ^ 2 * vu)
    + p * ((a - A) ^ 2 * vz + (b - A * lam) ^ 2 * vu + B ^ 2 * vs)

/-- `D(p) = (1-p)(c² v_z + v_u) + p v_s`。 -/
noncomputable def corruptDen (c vz vu vs p : ℝ) : ℝ :=
  (1 - p) * (c ^ 2 * vz + vu) + p * vs

/-- 固定 `A=a, λ=0` 时直接源路径的最优权重
`B*(p) = (1-p) b v_u / D(p)`。 -/
noncomputable def corruptOptB (b c vz vu vs p : ℝ) : ℝ :=
  (1 - p) * b * vu / corruptDen c vz vu vs p

/-- 错源风险非负（`0 ≤ p ≤ 1`，方差非负）。 -/
theorem L_DSC_risk_nonneg (a b c vz vu vs p A B lam : ℝ)
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    (hvz : 0 ≤ vz) (hvu : 0 ≤ vu) (hvs : 0 ≤ vs) :
    0 ≤ corruptRisk a b c vz vu vs p A B lam := by
  unfold corruptRisk
  have h1p : 0 ≤ 1 - p := by linarith
  have hz1 : 0 ≤ (a - A - B * c) ^ 2 * vz :=
    mul_nonneg (sq_nonneg _) hvz
  have hu1 : 0 ≤ (b - A * lam - B) ^ 2 * vu :=
    mul_nonneg (sq_nonneg _) hvu
  have hz2 : 0 ≤ (a - A) ^ 2 * vz :=
    mul_nonneg (sq_nonneg _) hvz
  have hu2 : 0 ≤ (b - A * lam) ^ 2 * vu :=
    mul_nonneg (sq_nonneg _) hvu
  have hs2 : 0 ≤ B ^ 2 * vs :=
    mul_nonneg (sq_nonneg _) hvs
  exact add_nonneg
    (mul_nonneg h1p (add_nonneg hz1 hu1))
    (mul_nonneg hp0 (add_nonneg (add_nonneg hz2 hu2) hs2))

/-- DSC-1：`0 < p < 1` 且各方差严格正时，零超额风险当且仅当
`A = a ∧ B = 0 ∧ a λ = b`（z 路径吸收源特异分量 `λ = b/a`，直连路径关闭）。 -/
theorem L_DSC_zero_excess (a b c vz vu vs p A B lam : ℝ)
    (hp0 : 0 < p) (hp1 : p < 1)
    (hvz : 0 < vz) (hvu : 0 < vu) (hvs : 0 < vs) :
    corruptRisk a b c vz vu vs p A B lam = 0 ↔
      A = a ∧ B = 0 ∧ a * lam = b := by
  constructor
  · intro hR
    have hz1 : 0 ≤ (a - A - B * c) ^ 2 * vz :=
      mul_nonneg (sq_nonneg _) (le_of_lt hvz)
    have hu1 : 0 ≤ (b - A * lam - B) ^ 2 * vu :=
      mul_nonneg (sq_nonneg _) (le_of_lt hvu)
    have hz2 : 0 ≤ (a - A) ^ 2 * vz :=
      mul_nonneg (sq_nonneg _) (le_of_lt hvz)
    have hu2 : 0 ≤ (b - A * lam) ^ 2 * vu :=
      mul_nonneg (sq_nonneg _) (le_of_lt hvu)
    have hs2 : 0 ≤ B ^ 2 * vs :=
      mul_nonneg (sq_nonneg _) (le_of_lt hvs)
    have h1p : 0 ≤ 1 - p := by linarith
    have hterm1 : 0 ≤ (1 - p) * ((a - A - B * c) ^ 2 * vz
        + (b - A * lam - B) ^ 2 * vu) :=
      mul_nonneg h1p (add_nonneg hz1 hu1)
    have hterm2 : 0 ≤ p * ((a - A) ^ 2 * vz
        + (b - A * lam) ^ 2 * vu + B ^ 2 * vs) :=
      mul_nonneg (le_of_lt hp0) (add_nonneg (add_nonneg hz2 hu2) hs2)
    have hS2 : p * ((a - A) ^ 2 * vz
        + (b - A * lam) ^ 2 * vu + B ^ 2 * vs) = 0 := by
      unfold corruptRisk at hR
      linarith
    have hS2zero : (a - A) ^ 2 * vz
        + (b - A * lam) ^ 2 * vu + B ^ 2 * vs = 0 := by
      rcases mul_eq_zero.mp hS2 with hpzero | hzero
      · exact absurd hpzero (ne_of_gt hp0)
      · exact hzero
    have hAterm : (a - A) ^ 2 * vz = 0 := by linarith
    have hBterm : B ^ 2 * vs = 0 := by linarith
    have hUterm : (b - A * lam) ^ 2 * vu = 0 := by linarith
    have hAeq : a - A = 0 := by
      by_contra hne
      have hpos : 0 < (a - A) ^ 2 := sq_pos_of_ne_zero hne
      have : 0 < (a - A) ^ 2 * vz := mul_pos hpos hvz
      linarith
    have hBeq : B = 0 := by
      by_contra hne
      have hpos : 0 < B ^ 2 := sq_pos_of_ne_zero hne
      have : 0 < B ^ 2 * vs := mul_pos hpos hvs
      linarith
    have hUeq : b - A * lam = 0 := by
      by_contra hne
      have hpos : 0 < (b - A * lam) ^ 2 := sq_pos_of_ne_zero hne
      have : 0 < (b - A * lam) ^ 2 * vu := mul_pos hpos hvu
      linarith
    have hA : A = a := by linarith
    refine ⟨hA, hBeq, ?_⟩
    rw [hA] at hUeq
    linarith
  · intro hzero
    rcases hzero with ⟨hA, hB, hAb⟩
    unfold corruptRisk
    rw [hA, hB, ← hAb]
    ring

/-- DSC-6：`λ=0`（z 路径未吸收源特异分量）且 `b≠0` 时，任意 `(A,B)` 的超额风险
严格为正（`0 < p < 1`）——错源替换制造正激励缺口。 -/
theorem L_DSC_positive_gap (a b c vz vu vs p A B : ℝ)
    (hb : b ≠ 0) (hp0 : 0 < p) (hp1 : p < 1)
    (hvz : 0 < vz) (hvu : 0 < vu) (hvs : 0 < vs) :
    0 < corruptRisk a b c vz vu vs p A B 0 := by
  have hnn : 0 ≤ corruptRisk a b c vz vu vs p A B 0 :=
    L_DSC_risk_nonneg a b c vz vu vs p A B 0
      (le_of_lt hp0) (le_of_lt hp1) (le_of_lt hvz) (le_of_lt hvu) (le_of_lt hvs)
  by_contra hnot
  have hzero : corruptRisk a b c vz vu vs p A B 0 = 0 := by linarith
  have hz := (L_DSC_zero_excess a b c vz vu vs p A B 0
    hp0 hp1 hvz hvu hvs).mp hzero
  have hbz : a * 0 = b := hz.2.2
  have : b = 0 := by linarith
  exact hb this

/-- DSC-3：z 路径吸收 `λ = b/a`（`a≠0`）时取 `A=a, B=0` 使超额风险对所有 `p` 为零。 -/
theorem L_DSC_absorb_zero (a b c vz vu vs p : ℝ) (ha : a ≠ 0) :
    corruptRisk a b c vz vu vs p a 0 (b / a) = 0 := by
  unfold corruptRisk
  have hba : b - a * (b / a) = 0 := by field_simp [ha]; ring
  have hz1 : a - a - 0 * c = 0 := by ring
  have hz2 : a - a = 0 := by ring
  rw [hz1, hz2, hba]
  ring

/-- DSC-4：`p=0` 时原 z 路径未吸收（`λ=0`）的联合 OLS `(A=a-cb, B=b)` 已使
超额风险为零（无错源替换时 z 学源没有相对激励）。 -/
theorem L_DSC_p0_ols_zero (a b c vz vu vs : ℝ) :
    corruptRisk a b c vz vu vs 0 (a - c * b) b 0 = 0 := by
  unfold corruptRisk
  ring

/-- DSC-5：z 路径已充分（`b=0`）时错源替换无风险缺口（`A=a, B=0, λ=0`）。 -/
theorem L_DSC_sufficient_z (a c vz vu vs p : ℝ) :
    corruptRisk a 0 c vz vu vs p a 0 0 = 0 := by
  unfold corruptRisk
  ring

/-- DSC-7（分母正性）：`0 ≤ p ≤ 1` 且方差严格正时 `D(p) > 0`。 -/
theorem L_DSC_den_pos (c vz vu vs p : ℝ)
    (hvz : 0 < vz) (hvu : 0 < vu) (hvs : 0 < vs)
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    0 < corruptDen c vz vu vs p := by
  unfold corruptDen
  have hpart : 0 < c ^ 2 * vz + vu := by
    have : 0 ≤ c ^ 2 * vz := mul_nonneg (sq_nonneg c) (le_of_lt hvz)
    linarith
  rcases lt_or_eq_of_le hp1 with hlt | heq
  · have h1p : 0 < 1 - p := by linarith
    have hterm : 0 < (1 - p) * (c ^ 2 * vz + vu) := mul_pos h1p hpart
    have hpv : 0 ≤ p * vs := mul_nonneg hp0 (le_of_lt hvs)
    linarith
  · have hp1eq : p = 1 := heq
    rw [hp1eq]
    have hpv : 0 < 1 * vs := by linarith
    linarith

/-- DSC-8（固定 `A=a, λ=0` 时 `B` 的配方恒等式）：`B*(p)` 唯一极小。 -/
theorem L_DSC_quad_B (a b c vz vu vs p B : ℝ)
    (hD : corruptDen c vz vu vs p ≠ 0) :
    corruptRisk a b c vz vu vs p a B 0
        - corruptRisk a b c vz vu vs p a (corruptOptB b c vz vu vs p) 0
      = corruptDen c vz vu vs p * (B - corruptOptB b c vz vu vs p) ^ 2 := by
  simp only [corruptRisk, corruptOptB, corruptDen] at *
  have hD' : (1 - p) * (c ^ 2 * vz + vu) + p * vs ≠ 0 := hD
  field_simp [hD']
  ring

/-- DSC-8（最优 `B*(p)` 处的风险缺口闭式）：
`L_p(a,B*,0) = b² v_u [(1-p)c² v_z + p v_s + p(1-p)v_u] / D(p)`。 -/
theorem L_DSC_gap_value (a b c vz vu vs p : ℝ)
    (hD : corruptDen c vz vu vs p ≠ 0) :
    corruptRisk a b c vz vu vs p a (corruptOptB b c vz vu vs p) 0
      = b ^ 2 * vu * ((1 - p) * c ^ 2 * vz + p * vs + p * (1 - p) * vu)
          / corruptDen c vz vu vs p := by
  simp only [corruptRisk, corruptOptB, corruptDen] at *
  have hD' : (1 - p) * (c ^ 2 * vz + vu) + p * vs ≠ 0 := hD
  field_simp [hD']
  ring

/-- DSC-9（直接路径严格收缩；`c=0` 也成立，区别于 dropout）：
`0<p<1, b≠0, v_s>0` 时 `|B*(p)| < |B*(0)|`，从而 `(B*)² v_u` 严格收缩。 -/
theorem L_DSC_direct_shrinks (b c vz vu vs p : ℝ)
    (hb : b ≠ 0) (hvz : 0 < vz) (hvu : 0 < vu) (hvs : 0 < vs)
    (hp0 : 0 < p) (hp1 : p < 1) :
    (corruptOptB b c vz vu vs p) ^ 2 * vu
      < (corruptOptB b c vz vu vs 0) ^ 2 * vu := by
  have hD0pos : 0 < corruptDen c vz vu vs 0 := by
    have h := L_DSC_den_pos c vz vu vs 0 hvz hvu hvs (by norm_num) (by norm_num)
    simpa using h
  have hDppos : 0 < corruptDen c vz vu vs p :=
    L_DSC_den_pos c vz vu vs p hvz hvu hvs (le_of_lt hp0) (le_of_lt hp1)
  have h1p : 0 < 1 - p := by linarith
  have hD0' : corruptDen c vz vu vs 0 = c ^ 2 * vz + vu := by
    unfold corruptDen
    ring
  have hDp_gt : (1 - p) * corruptDen c vz vu vs 0 < corruptDen c vz vu vs p := by
    unfold corruptDen
    have hpv : 0 < p * vs := mul_pos hp0 hvs
    nlinarith
  have hBpabs : |corruptOptB b c vz vu vs p|
      = ((1 - p) * |b| * vu) / corruptDen c vz vu vs p := by
    unfold corruptOptB
    rw [abs_div, abs_mul, abs_mul, abs_of_pos h1p, abs_of_pos hvu, abs_of_pos hDppos]
  have hB0abs : |corruptOptB b c vz vu vs 0|
      = ((1 - p) * |b| * vu) / ((1 - p) * corruptDen c vz vu vs 0) := by
    unfold corruptOptB
    rw [abs_div, abs_mul, abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 1 - 0),
      abs_of_pos hvu, abs_of_pos hD0pos]
    have h1p0 : 1 - (0:ℝ) = 1 := by norm_num
    rw [h1p0]
    field_simp [ne_of_gt h1p, ne_of_gt hD0pos]
  have hApos : 0 < (1 - p) * |b| * vu := by
    have habs : 0 < |b| := abs_pos.mpr hb
    positivity
  have hcross : ((1 - p) * |b| * vu) * ((1 - p) * corruptDen c vz vu vs 0)
      < ((1 - p) * |b| * vu) * corruptDen c vz vu vs p :=
    mul_lt_mul_of_pos_left hDp_gt hApos
  have hleftpos : 0 < (1 - p) * corruptDen c vz vu vs 0 :=
    mul_pos h1p hD0pos
  have hBlt : |corruptOptB b c vz vu vs p| < |corruptOptB b c vz vu vs 0| := by
    rw [hBpabs, hB0abs]
    have hdiff : 0 < ((1 - p) * |b| * vu) / ((1 - p) * corruptDen c vz vu vs 0)
        - ((1 - p) * |b| * vu) / corruptDen c vz vu vs p := by
      have hrew : ((1 - p) * |b| * vu) / ((1 - p) * corruptDen c vz vu vs 0)
          - ((1 - p) * |b| * vu) / corruptDen c vz vu vs p
          = ((1 - p) * |b| * vu)
              * (corruptDen c vz vu vs p - (1 - p) * corruptDen c vz vu vs 0)
              / (corruptDen c vz vu vs p * ((1 - p) * corruptDen c vz vu vs 0)) := by
        field_simp [ne_of_gt hDppos, ne_of_gt hleftpos]
      rw [hrew]
      have hnum : 0 < ((1 - p) * |b| * vu)
          * (corruptDen c vz vu vs p - (1 - p) * corruptDen c vz vu vs 0) :=
        mul_pos hApos (by linarith)
      have hden : 0 < corruptDen c vz vu vs p * ((1 - p) * corruptDen c vz vu vs 0) :=
        mul_pos hDppos hleftpos
      exact div_pos hnum hden
    exact sub_pos.mp hdiff
  have hsq : (corruptOptB b c vz vu vs p) ^ 2 < (corruptOptB b c vz vu vs 0) ^ 2 := by
    rw [sq_lt_sq]
    exact hBlt
  exact mul_lt_mul_of_pos_right hsq hvu

/-- DSC-10（最优风险缺口严格正）：`b≠0, 0<p<1` 且方差正时
`L_p(a,B*,0) > 0`。 -/
theorem L_DSC_gap_pos (a b c vz vu vs p : ℝ)
    (hb : b ≠ 0) (hp0 : 0 < p) (hp1 : p < 1)
    (hvz : 0 < vz) (hvu : 0 < vu) (hvs : 0 < vs) :
    0 < corruptRisk a b c vz vu vs p a (corruptOptB b c vz vu vs p) 0 := by
  have hDpos : 0 < corruptDen c vz vu vs p :=
    L_DSC_den_pos c vz vu vs p hvz hvu hvs (le_of_lt hp0) (le_of_lt hp1)
  have hDne : corruptDen c vz vu vs p ≠ 0 := ne_of_gt hDpos
  rw [L_DSC_gap_value a b c vz vu vs p hDne]
  have hb2 : 0 < b ^ 2 := sq_pos_of_ne_zero hb
  have hnum_inner : 0 < (1 - p) * c ^ 2 * vz + p * vs + p * (1 - p) * vu := by
    have hp1pvu : 0 < p * (1 - p) * vu := by
      have h1p : 0 < 1 - p := by linarith
      positivity
    have hpvs : 0 ≤ p * vs := mul_nonneg (le_of_lt hp0) (le_of_lt hvs)
    have hc2vz : 0 ≤ (1 - p) * c ^ 2 * vz := by
      have : 0 ≤ c ^ 2 * vz := mul_nonneg (sq_nonneg c) (le_of_lt hvz)
      positivity
    linarith
  have hnum : 0 < b ^ 2 * vu * ((1 - p) * c ^ 2 * vz + p * vs + p * (1 - p) * vu) := by
    positivity
  exact div_pos hnum hDpos

end DecoderSourceCorruption
