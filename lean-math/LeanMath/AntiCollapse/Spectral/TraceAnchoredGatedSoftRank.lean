import LeanMath.AntiCollapse.Spectral.SoftRankPotential

/-!
# 迹锚定门控软秩势（Trace-Anchored Gated Soft-Rank Potential）

本文件形式化 §2.2.258 提出的正则化形状势：
对非负谱向量 `x : Fin r → ℝ`、参考迹 `Sref > 0`、锚定权重 `lamTr > 0`，
定义归一化软秩形状 `D̄ = D_shape / r`、光滑门控 `w(u)`（`u ≤ 0` 为 0，
`0 ≤ u ≤ 1` 为 `3u² − 2u³`，`u ≥ 1` 为 1）与迹锚定势

  `gatedAnchoredShape lamTr Sref x = w(S/Sref) * D̄(x) + lamTr * (S/Sref − 1)^2`。

核心命题：非负性；唯一零点 `S = Sref` 且谱均匀；`S → 0` 的二次包络
（形状项按 `O(S²)` 消失，无 `1/S` 奇异）；以及 `lamTr > 3 log 2` 时
沿每条缩放射线 `t ↦ t x` 的唯一极小点在 `S = Sref`（迹锚定不被形状项偏移）。
-/

namespace TraceAnchoredGatedSoftRank

open Finset BigOperators ParticipationRatioShape SoftRankPotential

variable {r : ℕ}

/-- 门控函数：`u ≤ 0` 取 0；`0 ≤ u ≤ 1` 取三次 smoothstep；`u ≥ 1` 取 1。 -/
noncomputable def gate (u : ℝ) : ℝ :=
  if u ≤ 0 then 0 else if u ≤ 1 then 3 * u ^ 2 - 2 * u ^ 3 else 1

lemma gate_zero : gate 0 = 0 := by
  unfold gate
  norm_num

lemma gate_one : gate 1 = 1 := by
  unfold gate
  norm_num

lemma gate_eq_smooth {u : ℝ} (h0 : 0 ≤ u) (h1 : u ≤ 1) :
    gate u = 3 * u ^ 2 - 2 * u ^ 3 := by
  unfold gate
  by_cases hle : u ≤ 0
  · have hu0 : u = 0 := le_antisymm hle h0
    subst hu0
    norm_num
  · simp [hle, h1]

lemma gate_eq_one_of_one_le {u : ℝ} (hu : 1 ≤ u) : gate u = 1 := by
  unfold gate
  have h0 : ¬ u ≤ 0 := by linarith
  by_cases h1 : u ≤ 1
  · have hu1 : u = 1 := le_antisymm h1 hu
    subst hu1
    norm_num
  · simp [h0, h1]

lemma gate_nonneg (u : ℝ) : 0 ≤ gate u := by
  unfold gate
  by_cases h0 : u ≤ 0
  · simp [h0]
  · by_cases h1 : u ≤ 1
    · have hu : 0 ≤ u := le_of_lt (lt_of_not_ge h0)
      have hfac : 3 * u ^ 2 - 2 * u ^ 3 = u ^ 2 * (3 - 2 * u) := by ring
      rw [if_neg h0, if_pos h1, hfac]
      exact mul_nonneg (sq_nonneg u) (by linarith)
    · simp [h0, h1]

lemma gate_le_one (u : ℝ) : gate u ≤ 1 := by
  unfold gate
  by_cases h0 : u ≤ 0
  · simp [h0]
  · by_cases h1 : u ≤ 1
    · have hu : 0 ≤ u := le_of_lt (lt_of_not_ge h0)
      have hfac : 1 - (3 * u ^ 2 - 2 * u ^ 3) = (1 - u) ^ 2 * (1 + 2 * u) := by ring
      have hnonneg : 0 ≤ (1 - u) ^ 2 * (1 + 2 * u) := by
        have h1u : 0 ≤ 1 - u := by linarith
        have h12u : 0 ≤ 1 + 2 * u := by linarith
        positivity
      rw [if_neg h0, if_pos h1]
      linarith
    · simp [h0, h1]

lemma one_sub_gate_le (u : ℝ) : 1 - gate u ≤ 3 * (1 - u) ^ 2 := by
  unfold gate
  by_cases h0 : u ≤ 0
  · rw [if_pos h0]
    have h1u : 1 ≤ 1 - u := by linarith
    have hsq : 1 ≤ (1 - u) ^ 2 := by nlinarith
    nlinarith
  · by_cases h1 : u ≤ 1
    · have hu : 0 ≤ u := le_of_lt (lt_of_not_ge h0)
      have hfac : 1 - (3 * u ^ 2 - 2 * u ^ 3) = (1 - u) ^ 2 * (1 + 2 * u) := by ring
      rw [if_neg h0, if_pos h1]
      have hle : 1 + 2 * u ≤ 3 := by linarith
      have hsq : 0 ≤ (1 - u) ^ 2 := sq_nonneg _
      calc 1 - (3 * u ^ 2 - 2 * u ^ 3)
          = (1 - u) ^ 2 * (1 + 2 * u) := hfac
        _ ≤ (1 - u) ^ 2 * 3 := mul_le_mul_of_nonneg_left hle hsq
        _ = 3 * (1 - u) ^ 2 := by ring
    · rw [if_neg h0, if_neg h1]
      have hsq : 0 ≤ (1 - u) ^ 2 := sq_nonneg _
      nlinarith

lemma gate_le_three_u_sq (u : ℝ) : gate u ≤ 3 * u ^ 2 := by
  unfold gate
  by_cases h0 : u ≤ 0
  · rw [if_pos h0]
    positivity
  · by_cases h1 : u ≤ 1
    · have hu : 0 ≤ u := le_of_lt (lt_of_not_ge h0)
      rw [if_neg h0, if_pos h1]
      have hu3 : 0 ≤ u ^ 3 := by positivity
      nlinarith
    · have hu : 1 ≤ u := le_of_lt (lt_of_not_ge h1)
      rw [if_neg h0, if_neg h1]
      have hu2 : 1 ≤ u ^ 2 := by nlinarith
      nlinarith

lemma trSum_nonneg {x : Fin r → ℝ} (hx : ∀ i, 0 ≤ x i) : 0 ≤ trSum x := by
  unfold trSum
  exact Finset.sum_nonneg (fun i _ => hx i)

lemma trSum_mul (x : Fin r → ℝ) (t : ℝ) :
    trSum (fun i => t * x i) = t * trSum x := by
  simp [trSum, Finset.mul_sum]

/-- 归一化软秩形状 `D̄ = D_shape / r`。 -/
noncomputable def normSoftRankShape (r : ℕ) (x : Fin r → ℝ) : ℝ :=
  softRankShape x / (r : ℝ)

/-- 门控形状项 `w(S/Sref) * D̄`。 -/
noncomputable def gatedShape (Sref : ℝ) (x : Fin r → ℝ) : ℝ :=
  gate (trSum x / Sref) * normSoftRankShape r x

/-- 迹锚定项 `(S/Sref − 1)^2`。 -/
noncomputable def traceAnchor (Sref : ℝ) (x : Fin r → ℝ) : ℝ :=
  (trSum x / Sref - 1) ^ 2

/-- 迹锚定门控软秩势 `V = w(S/Sref) D̄ + lamTr (S/Sref − 1)^2`。 -/
noncomputable def gatedAnchoredShape (lamTr Sref : ℝ) (x : Fin r → ℝ) : ℝ :=
  gatedShape Sref x + lamTr * traceAnchor Sref x

lemma normSoftRankShape_nonneg (hr : 0 < r) {x : Fin r → ℝ} (hx : ∀ i, 0 ≤ x i)
    (hS : 0 < trSum x) : 0 ≤ normSoftRankShape r x := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  unfold normSoftRankShape
  exact div_nonneg (softRankShape_nonneg hr x hx hS) (le_of_lt hrpos)

lemma normSoftRankShape_le_log2 (hr : 0 < r) {x : Fin r → ℝ} (hx : ∀ i, 0 ≤ x i)
    (hS : 0 < trSum x) : normSoftRankShape r x ≤ Real.log 2 := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hSnonneg : 0 ≤ trSum x := le_of_lt hS
  have hterm : ∀ i, 0 ≤ Real.log (1 + (r : ℝ) * x i / trSum x) := by
    intro i
    apply Real.log_nonneg
    have hdiv : 0 ≤ (r : ℝ) * x i / trSum x :=
      div_nonneg (mul_nonneg (le_of_lt hrpos) (hx i)) hSnonneg
    linarith
  have hsum : 0 ≤ ∑ i, Real.log (1 + (r : ℝ) * x i / trSum x) :=
    Finset.sum_nonneg (fun i _ => hterm i)
  have hle : softRankShape x ≤ (r : ℝ) * Real.log 2 := by
    unfold softRankShape
    linarith
  unfold normSoftRankShape
  calc softRankShape x / (r : ℝ)
      ≤ ((r : ℝ) * Real.log 2) / (r : ℝ) :=
        div_le_div_of_nonneg_right hle (le_of_lt hrpos)
    _ = Real.log 2 := by field_simp [ne_of_gt hrpos]

lemma gatedShape_nonneg (hr : 0 < r) {Sref : ℝ} (hSref : 0 < Sref)
    {x : Fin r → ℝ} (hx : ∀ i, 0 ≤ x i) : 0 ≤ gatedShape Sref x := by
  unfold gatedShape
  by_cases hS0 : trSum x = 0
  · have hu : trSum x / Sref = 0 := by simp [hS0]
    simp [gate, hu]
  · have hS : 0 < trSum x := lt_of_le_of_ne (trSum_nonneg hx) (Ne.symm hS0)
    exact mul_nonneg (gate_nonneg _) (normSoftRankShape_nonneg hr hx hS)

lemma gatedShape_le_quadratic (hr : 0 < r) {Sref : ℝ} (hSref : 0 < Sref)
    {x : Fin r → ℝ} (hx : ∀ i, 0 ≤ x i) :
    0 ≤ gatedShape Sref x ∧
      gatedShape Sref x ≤ 3 * (trSum x / Sref) ^ 2 * Real.log 2 := by
  constructor
  · exact gatedShape_nonneg hr hSref hx
  · unfold gatedShape
    by_cases hS0 : trSum x = 0
    · have hu : trSum x / Sref = 0 := by simp [hS0]
      simp [gate, hu]
    · have hS : 0 < trSum x := lt_of_le_of_ne (trSum_nonneg hx) (Ne.symm hS0)
      have hnorm := normSoftRankShape_le_log2 hr hx hS
      have hnorm_nonneg := normSoftRankShape_nonneg hr hx hS
      have hgate := gate_le_three_u_sq (trSum x / Sref)
      have hright_nonneg : 0 ≤ 3 * (trSum x / Sref) ^ 2 := by positivity
      calc gate (trSum x / Sref) * normSoftRankShape r x
          ≤ (3 * (trSum x / Sref) ^ 2) * Real.log 2 :=
            mul_le_mul hgate hnorm hnorm_nonneg hright_nonneg
        _ = 3 * (trSum x / Sref) ^ 2 * Real.log 2 := by ring

lemma gatedAnchoredShape_nonneg (hr : 0 < r) {lamTr Sref : ℝ} (hlam : 0 ≤ lamTr)
    (hSref : 0 < Sref) {x : Fin r → ℝ} (hx : ∀ i, 0 ≤ x i) :
    0 ≤ gatedAnchoredShape lamTr Sref x := by
  unfold gatedAnchoredShape
  have hg := gatedShape_nonneg hr hSref hx
  have ha : 0 ≤ lamTr * traceAnchor Sref x :=
    mul_nonneg hlam (sq_nonneg _)
  linarith

lemma gatedAnchoredShape_zero (lamTr Sref : ℝ) :
    gatedAnchoredShape lamTr Sref (fun _ : Fin r => (0 : ℝ)) = lamTr := by
  unfold gatedAnchoredShape gatedShape traceAnchor
  have htr : trSum (fun _ : Fin r => (0 : ℝ)) = 0 := by simp [trSum]
  rw [htr]
  simp [gate]

lemma gatedAnchoredShape_eq_zero_iff (hr : 0 < r) {lamTr Sref : ℝ}
    (hlam : 0 < lamTr) (hSref : 0 < Sref) {x : Fin r → ℝ} (hx : ∀ i, 0 ≤ x i) :
    gatedAnchoredShape lamTr Sref x = 0 ↔
      trSum x = Sref ∧ ∀ i j, x i = x j := by
  have hg := gatedShape_nonneg hr hSref hx
  have ha : 0 ≤ lamTr * traceAnchor Sref x :=
    mul_nonneg (le_of_lt hlam) (sq_nonneg _)
  constructor
  · intro h
    unfold gatedAnchoredShape at h
    have hg0 : gatedShape Sref x = 0 := by linarith
    have ha0 : lamTr * traceAnchor Sref x = 0 := by linarith
    have hanch0 : traceAnchor Sref x = 0 :=
      (mul_eq_zero.mp ha0).resolve_left (ne_of_gt hlam)
    unfold traceAnchor at hanch0
    have hratio : trSum x / Sref = 1 := by
      have hsq : (trSum x / Sref - 1) ^ 2 = 0 := hanch0
      have hzero : trSum x / Sref - 1 = 0 := sq_eq_zero_iff.mp hsq
      linarith
    have hS : trSum x = Sref := by
      field_simp [ne_of_gt hSref] at hratio
      linarith
    have hSpos : 0 < trSum x := by rw [hS]; exact hSref
    have hgshape : gatedShape Sref x = normSoftRankShape r x := by
      unfold gatedShape
      rw [hratio, gate_one, one_mul]
    have hnorm0 : normSoftRankShape r x = 0 := by
      rw [← hgshape]; exact hg0
    have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
    have hsoft0 : softRankShape x = 0 := by
      unfold normSoftRankShape at hnorm0
      exact (div_eq_zero_iff.mp hnorm0).resolve_right (ne_of_gt hrpos)
    have hall := (softRankShape_eq_zero_iff hr x hx hSpos).mp hsoft0
    exact ⟨hS, hall⟩
  · rintro ⟨hS, hall⟩
    have hSpos : 0 < trSum x := by rw [hS]; exact hSref
    have hsoft0 : softRankShape x = 0 :=
      (softRankShape_eq_zero_iff hr x hx hSpos).mpr hall
    have hnorm0 : normSoftRankShape r x = 0 := by
      unfold normSoftRankShape
      simp [hsoft0]
    have hratio : trSum x / Sref = 1 := by
      field_simp [ne_of_gt hSref]
      linarith
    have hgate1 : gate (trSum x / Sref) = 1 := by rw [hratio, gate_one]
    have hg0 : gatedShape Sref x = 0 := by
      unfold gatedShape
      simp [hgate1, hnorm0]
    have hanch0 : traceAnchor Sref x = 0 := by
      unfold traceAnchor
      rw [hratio]
      norm_num
    unfold gatedAnchoredShape
    rw [hg0, hanch0]
    ring

lemma gatedAnchoredShape_trace_eq_le_log2 (hr : 0 < r) {lamTr Sref : ℝ}
    (hSref : 0 < Sref) {x : Fin r → ℝ} (hx : ∀ i, 0 ≤ x i)
    (hS : trSum x = Sref) :
    gatedAnchoredShape lamTr Sref x ≤ Real.log 2 := by
  have hSpos : 0 < trSum x := by rw [hS]; exact hSref
  have hratio : trSum x / Sref = 1 := by
    field_simp [ne_of_gt hSref]
    linarith
  have hg : gatedShape Sref x = normSoftRankShape r x := by
    unfold gatedShape
    rw [hratio, gate_one, one_mul]
  have ha : traceAnchor Sref x = 0 := by
    unfold traceAnchor
    rw [hratio]
    norm_num
  unfold gatedAnchoredShape
  rw [hg, ha]
  simpa using normSoftRankShape_le_log2 hr hx hSpos

lemma gatedAnchoredShape_scale_ray_min_of_trace_eq (hr : 0 < r) {lamTr Sref : ℝ}
    (hSref : 0 < Sref) (hlam : 3 * Real.log 2 < lamTr)
    {x : Fin r → ℝ} (hx : ∀ i, 0 ≤ x i) (hS : trSum x = Sref)
    {t : ℝ} (ht : 0 < t) (ht1 : t ≠ 1) :
    gatedAnchoredShape lamTr Sref x <
      gatedAnchoredShape lamTr Sref (fun i => t * x i) := by
  have hSpos : 0 < trSum x := by rw [hS]; exact hSref
  have htr_t : trSum (fun i => t * x i) = t * Sref := by
    rw [trSum_mul, hS]
  have hu_t : trSum (fun i => t * x i) / Sref = t := by
    rw [htr_t]
    field_simp [ne_of_gt hSref]
  have hscale : softRankShape (fun i => t * x i) = softRankShape x :=
    softRankShape_scale_invariant hr x ht (ne_of_gt hSpos)
  have hnorm_t : normSoftRankShape r (fun i => t * x i) = normSoftRankShape r x := by
    unfold normSoftRankShape
    rw [hscale]
  have hnorm_nonneg : 0 ≤ normSoftRankShape r x :=
    normSoftRankShape_nonneg hr hx hSpos
  have hnorm_le : normSoftRankShape r x ≤ Real.log 2 :=
    normSoftRankShape_le_log2 hr hx hSpos
  have hu_x : trSum x / Sref = 1 := by
    rw [hS]
    field_simp [ne_of_gt hSref]
  have hVx : gatedAnchoredShape lamTr Sref x = normSoftRankShape r x := by
    unfold gatedAnchoredShape gatedShape traceAnchor
    rw [hu_x, gate_one, one_mul]
    norm_num
  have hVtx : gatedAnchoredShape lamTr Sref (fun i => t * x i) =
      gate t * normSoftRankShape r x + lamTr * (t - 1) ^ 2 := by
    unfold gatedAnchoredShape gatedShape traceAnchor
    rw [hu_t, hnorm_t]
  rw [hVx, hVtx]
  have hlog2pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlam_pos : 0 < lamTr := by linarith
  have hdiff : 0 < lamTr * (t - 1) ^ 2 + (gate t - 1) * normSoftRankShape r x := by
    by_cases ht_lt : t < 1
    · have ht0 : 0 < t := ht
      have ht_le1 : t ≤ 1 := le_of_lt ht_lt
      have hgt : gate t = 3 * t ^ 2 - 2 * t ^ 3 := gate_eq_smooth (le_of_lt ht0) ht_le1
      have hle_gate : 1 - gate t ≤ 3 * (1 - t) ^ 2 := one_sub_gate_le t
      have hprod_le : (1 - gate t) * normSoftRankShape r x ≤
          3 * (1 - t) ^ 2 * Real.log 2 := by
        have hstep1 : (1 - gate t) * normSoftRankShape r x ≤
            3 * (1 - t) ^ 2 * normSoftRankShape r x :=
          mul_le_mul_of_nonneg_right hle_gate hnorm_nonneg
        have hstep2 : 3 * (1 - t) ^ 2 * normSoftRankShape r x ≤
            3 * (1 - t) ^ 2 * Real.log 2 :=
          mul_le_mul_of_nonneg_left hnorm_le (by positivity)
        linarith
      have h1t_sq : 0 < (1 - t) ^ 2 := by positivity
      have hmain : 3 * (1 - t) ^ 2 * Real.log 2 < lamTr * (1 - t) ^ 2 := by
        have hmul := mul_lt_mul_of_pos_right hlam h1t_sq
        linarith
      have hrewrite : (gate t - 1) * normSoftRankShape r x =
          - ((1 - gate t) * normSoftRankShape r x) := by ring
      have hsquare : (t - 1) ^ 2 = (1 - t) ^ 2 := by ring
      rw [hrewrite, hsquare]
      linarith
    · have ht1le : 1 ≤ t := le_of_not_gt ht_lt
      have hgt : gate t = 1 := gate_eq_one_of_one_le ht1le
      have hsq_pos : 0 < (t - 1) ^ 2 := by
        have hne : t - 1 ≠ 0 := by
          intro h
          have ht_eq : t = 1 := by linarith
          exact ht1 ht_eq
        positivity
      rw [hgt]
      have hpos : 0 < lamTr * (t - 1) ^ 2 := mul_pos hlam_pos hsq_pos
      nlinarith
  linarith

lemma gatedAnchoredShape_scale_ray_min (hr : 0 < r) {lamTr Sref : ℝ}
    (hSref : 0 < Sref) (hlam : 3 * Real.log 2 < lamTr)
    {x : Fin r → ℝ} (hx : ∀ i, 0 ≤ x i) (hS : 0 < trSum x)
    {t : ℝ} (ht : 0 < t) (ht0 : t ≠ Sref / trSum x) :
    gatedAnchoredShape lamTr Sref (fun i => (Sref / trSum x) * x i) <
      gatedAnchoredShape lamTr Sref (fun i => t * x i) := by
  let c0 : ℝ := Sref / trSum x
  have hc0 : 0 < c0 := div_pos hSref hS
  let y : Fin r → ℝ := fun i => c0 * x i
  have hy_nonneg : ∀ i, 0 ≤ y i := fun i => mul_nonneg (le_of_lt hc0) (hx i)
  have htr_y : trSum y = Sref := by
    dsimp [y, c0]
    rw [trSum_mul]
    field_simp [ne_of_gt hS]
  have ht_c0 : 0 < t / c0 := div_pos ht hc0
  have hneq : t / c0 ≠ 1 := by
    intro h
    have htc : t = c0 := by
      field_simp [ne_of_gt hc0] at h
      linarith
    exact ht0 htc
  have hscale_eq : (fun i => t * x i) = (fun i => (t / c0) * y i) := by
    funext i
    dsimp [y]
    field_simp [ne_of_gt hc0]
  rw [hscale_eq]
  exact gatedAnchoredShape_scale_ray_min_of_trace_eq hr hSref hlam hy_nonneg htr_y
    ht_c0 hneq

lemma gatedAnchoredShape_collapse_gt_trace_eq (hr : 0 < r) {lamTr Sref : ℝ}
    (hSref : 0 < Sref) (hlam : 3 * Real.log 2 < lamTr)
    {x : Fin r → ℝ} (hx : ∀ i, 0 ≤ x i) (hS : trSum x = Sref) :
    gatedAnchoredShape lamTr Sref x <
      gatedAnchoredShape lamTr Sref (fun _ : Fin r => (0 : ℝ)) := by
  have hle := gatedAnchoredShape_trace_eq_le_log2 (lamTr := lamTr) hr hSref hx hS
  have hzero := gatedAnchoredShape_zero (r := r) lamTr Sref
  have hlog2pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  rw [hzero]
  linarith

end TraceAnchoredGatedSoftRank
