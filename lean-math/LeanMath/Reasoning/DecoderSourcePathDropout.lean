import Mathlib

/-!
# Decoder cross-attn 源通路 dropout（PSSD）：两路径线性代理（L-PSSD-*）
-/

namespace DecoderSourcePathDropout

/-- 路径 dropout 混合风险（省略不可约方差 σ²）：
`L_p(A,B) = (1-p)[(a-A-Bc)² v_z + (b-B)² v_u] + p[(a-A)² v_z + b² v_u]`。 -/
noncomputable def mixRisk (a b c vz vu p A B : ℝ) : ℝ :=
  (1 - p) * ((a - A - B * c) ^ 2 * vz + (b - B) ^ 2 * vu)
    + p * ((a - A) ^ 2 * vz + b ^ 2 * vu)

/-- `D(p) = v_u + p c² v_z`。 -/
noncomputable def mixDen (c vz vu p : ℝ) : ℝ := vu + p * c ^ 2 * vz

/-- 直接源路径最优权重 `B*(p) = b v_u / D(p)`。 -/
noncomputable def optB (b c vz vu p : ℝ) : ℝ := b * vu / mixDen c vz vu p

/-- z 路径最优权重 `A*(p) = a - (1-p) c B*(p)`。 -/
noncomputable def optA (a b c vz vu p : ℝ) : ℝ :=
  a - (1 - p) * c * optB b c vz vu p

/-- `D(p) > 0`（`v_z > 0, v_u > 0, p ≥ 0`）。 -/
theorem L_PSSD_den_pos (c vz vu p : ℝ) (hvu : 0 < vu) (hvz : 0 < vz) (hp0 : 0 ≤ p) :
    0 < mixDen c vz vu p := by
  unfold mixDen
  have hc2 : 0 ≤ c ^ 2 * vz := mul_nonneg (sq_nonneg c) (le_of_lt hvz)
  have hp : 0 ≤ p * (c ^ 2 * vz) := mul_nonneg hp0 hc2
  linarith

/-- PSSD-1：`(A*(p), B*(p))` 为混合风险的唯一极小点（配方恒等式）。
差值为半正定二次型 `v_z (δA + (1-p)c δB)² + (1-p) D(p) δB²`。 -/
theorem L_PSSD_quad_identity (a b c vz vu p A B : ℝ)
    (hD : mixDen c vz vu p ≠ 0) :
    mixRisk a b c vz vu p A B
        - mixRisk a b c vz vu p (optA a b c vz vu p) (optB b c vz vu p)
      = vz * (A - optA a b c vz vu p + (1 - p) * c * (B - optB b c vz vu p)) ^ 2
        + (1 - p) * mixDen c vz vu p * (B - optB b c vz vu p) ^ 2 := by
  have hD' : vu + p * c ^ 2 * vz ≠ 0 := by
    have : mixDen c vz vu p = vu + p * c ^ 2 * vz := rfl
    rwa [this] at hD
  unfold mixRisk optA optB mixDen
  field_simp [hD']
  ring

/-- PSSD-1（极小性）：`0 ≤ p ≤ 1`、`v_z, v_u > 0` 时 `(A*, B*)` 的混合风险不大于任意 `(A,B)`。 -/
theorem L_PSSD_opt_min (a b c vz vu p A B : ℝ)
    (hvz : 0 < vz) (hvu : 0 < vu) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    mixRisk a b c vz vu p (optA a b c vz vu p) (optB b c vz vu p)
      ≤ mixRisk a b c vz vu p A B := by
  have hDpos : 0 < mixDen c vz vu p := L_PSSD_den_pos c vz vu p hvu hvz hp0
  have hD : mixDen c vz vu p ≠ 0 := ne_of_gt hDpos
  have hid := L_PSSD_quad_identity a b c vz vu p A B hD
  have hsq1 : 0 ≤ vz * (A - optA a b c vz vu p + (1 - p) * c * (B - optB b c vz vu p)) ^ 2 :=
    mul_nonneg (le_of_lt hvz) (sq_nonneg _)
  have hsq2 : 0 ≤ (1 - p) * mixDen c vz vu p * (B - optB b c vz vu p) ^ 2 :=
    mul_nonneg (mul_nonneg (by linarith) (le_of_lt hDpos)) (sq_nonneg _)
  linarith

/-- PSSD-2：最优点处相对 σ² 的混合风险 `G(p) = b² v_u p (v_u + c² v_z) / D(p)`。 -/
theorem L_PSSD_opt_value (a b c vz vu p : ℝ) (hD : mixDen c vz vu p ≠ 0) :
    mixRisk a b c vz vu p (optA a b c vz vu p) (optB b c vz vu p)
      = b ^ 2 * vu * (p * (vu + c ^ 2 * vz)) / mixDen c vz vu p := by
  have hD' : vu + p * c ^ 2 * vz ≠ 0 := by
    have : mixDen c vz vu p = vu + p * c ^ 2 * vz := rfl
    rwa [this] at hD
  unfold mixRisk optA optB mixDen
  field_simp [hD']
  ring

/-- PSSD-2（strict gap）：`b ≠ 0, v_u > 0, v_z > 0, p > 0` 时 dropout 带来的风险缺口严格为正。 -/
theorem L_PSSD_gap_pos (a b c vz vu p : ℝ)
    (hb : b ≠ 0) (hvz : 0 < vz) (hvu : 0 < vu) (hp : 0 < p) :
    0 < mixRisk a b c vz vu p (optA a b c vz vu p) (optB b c vz vu p) := by
  have hDpos : 0 < mixDen c vz vu p := L_PSSD_den_pos c vz vu p hvu hvz (le_of_lt hp)
  have hD : mixDen c vz vu p ≠ 0 := ne_of_gt hDpos
  rw [L_PSSD_opt_value a b c vz vu p hD]
  have hb2 : 0 < b ^ 2 := sq_pos_of_ne_zero hb
  have hvuc : 0 < vu + c ^ 2 * vz := by
    have : 0 ≤ c ^ 2 * vz := mul_nonneg (sq_nonneg c) (le_of_lt hvz)
    linarith
  have hnum : 0 < b ^ 2 * vu * (p * (vu + c ^ 2 * vz)) := by positivity
  exact div_pos hnum hDpos

/-- PSSD-3：直接路径权重平方（乘 `v_u` 的已解释方差）随 `p>0` 严格收缩。 -/
theorem L_PSSD_direct_shrinks (b c vz vu p : ℝ)
    (hb : b ≠ 0) (hc : c ≠ 0) (hvz : 0 < vz) (hvu : 0 < vu)
    (hp0 : 0 < p) :
    (optB b c vz vu p) ^ 2 * vu < (optB b c vz vu 0) ^ 2 * vu := by
  have hD0 : mixDen c vz vu 0 = vu := by unfold mixDen; ring
  have hc2vz : 0 < c ^ 2 * vz := mul_pos (sq_pos_of_ne_zero hc) hvz
  have hDp_gt : mixDen c vz vu 0 < mixDen c vz vu p := by
    have hpos : 0 < p * c ^ 2 * vz := by
      have : p * c ^ 2 * vz = p * (c ^ 2 * vz) := by ring
      rw [this]; exact mul_pos hp0 hc2vz
    unfold mixDen
    nlinarith [hpos]
  have hD0pos : 0 < mixDen c vz vu 0 := by rw [hD0]; exact hvu
  have hDppos : 0 < mixDen c vz vu p := lt_trans hD0pos hDp_gt
  have hsq : mixDen c vz vu 0 ^ 2 < mixDen c vz vu p ^ 2 := by
    nlinarith
  unfold optB
  field_simp [ne_of_gt hD0pos, ne_of_gt hDppos]
  have hb2pos : 0 < b ^ 2 := sq_pos_of_ne_zero hb
  nlinarith [mul_lt_mul_of_pos_left hsq hb2pos]

/-- PSSD-3（边界）：`p=0` 为联合 OLS `(A=a-cb, B=b)`；`p=1` 为 z-only OLS `A=a`。 -/
theorem L_PSSD_endpoints (a b c vz vu : ℝ) (hvu : 0 < vu) :
    optB b c vz vu 0 = b ∧ optA a b c vz vu 0 = a - c * b ∧ optA a b c vz vu 1 = a := by
  have hD0 : mixDen c vz vu 0 = vu := by unfold mixDen; ring
  have hB0 : optB b c vz vu 0 = b := by
    unfold optB
    rw [hD0]
    field_simp
  refine ⟨hB0, ?_, ?_⟩
  · unfold optA
    rw [hB0]
    ring
  · unfold optA
    ring

/-- PSSD-3（z 路径权重相对联合 OLS 的偏移）：`A*(p)-(a-cb) = p c b (v_u+c²v_z)/D(p)`。 -/
theorem L_PSSD_z_shift (a b c vz vu p : ℝ) (hD : mixDen c vz vu p ≠ 0) :
    optA a b c vz vu p - (a - c * b)
      = p * c * b * (vu + c ^ 2 * vz) / mixDen c vz vu p := by
  have hD' : vu + p * c ^ 2 * vz ≠ 0 := by
    have : mixDen c vz vu p = vu + p * c ^ 2 * vz := rfl
    rwa [this] at hD
  unfold optA optB mixDen
  field_simp [hD']
  ring

/-- PSSD-4（z 路径充分时不损伤）：`b=0` 时对任意 `p`，`B*=0, A*=a`，混合风险为 0。 -/
theorem L_PSSD_sufficient_z (a c vz vu p : ℝ) :
    optB 0 c vz vu p = 0 ∧ optA a 0 c vz vu p = a
      ∧ mixRisk a 0 c vz vu p (optA a 0 c vz vu p) (optB 0 c vz vu p) = 0 := by
  have hB : optB 0 c vz vu p = 0 := by unfold optB; ring
  have hA : optA a 0 c vz vu p = a := by
    unfold optA; rw [hB]; ring
  refine ⟨hB, hA, ?_⟩
  unfold mixRisk
  rw [hA, hB]
  ring

/-- z 路径获得源特异分量 `λ u` 后的混合风险（省略 σ²）：
`z_λ = z + λ u` ⇒ 全分支残差 `(a-A-Bc)z + (b-Aλ-B)u`，
drop 分支残差 `(a-A)z + (b-Aλ)u`。 -/
noncomputable def mixRiskLam (a b c vz vu p lam A B : ℝ) : ℝ :=
  (1 - p) * ((a - A - B * c) ^ 2 * vz + (b - A * lam - B) ^ 2 * vu)
    + p * ((a - A) ^ 2 * vz + (b - A * lam) ^ 2 * vu)

/-- PSSD-5（dropout 的激励缺口）：`p=0` 时 `(A*, B*)` 已达零缺口（无额外风险）；
`p>0, b≠0` 时缺口严格为正；若 z 路径吸收源特异分量 `λ=b/a`（`a≠0`），
取 `A=a, B=0` 使两分支残差同时为零（缺口消失）。 -/
theorem L_PSSD_incentive (a b c vz vu p : ℝ)
    (hb : b ≠ 0) (ha : a ≠ 0) (hvz : 0 < vz) (hvu : 0 < vu) (hp : 0 < p) :
    0 < mixRisk a b c vz vu p (optA a b c vz vu p) (optB b c vz vu p)
      ∧ mixRiskLam a b c vz vu p (b / a) a 0 = 0
      ∧ mixRiskLam a b c vz vu 0 0 (optA a b c vz vu 0) (optB b c vz vu 0) = 0 := by
  have hD0 : mixDen c vz vu 0 = vu := by unfold mixDen; ring
  have hD0ne : mixDen c vz vu 0 ≠ 0 := by rw [hD0]; exact ne_of_gt hvu
  refine ⟨L_PSSD_gap_pos a b c vz vu p hb hvz hvu hp, ?_, ?_⟩
  · unfold mixRiskLam
    have hba : a * (b / a) = b := by field_simp
    rw [hba]
    ring
  · unfold mixRiskLam
    have hval := L_PSSD_opt_value a b c vz vu 0 hD0ne
    have hzero : mixRisk a b c vz vu 0 (optA a b c vz vu 0) (optB b c vz vu 0) = 0 := by
      rw [hval]
      ring
    simpa [mixRisk] using hzero

end DecoderSourcePathDropout
