import LeanMath.AntiCollapse.Spectral.ParticipationRatioShape

/-!
# 软秩势（Soft-Rank Potential）

对有限谱向量 `x : Fin r → ℝ`（非负特征值），记 `S = trSum x = Σ_i x_i`，温度 `τ > 0`。
本文件形式化 §2.2.257 的软秩势提案：

  * 软秩计数 `F_τ(x) = Σ_i log(1 + x_i / τ)`（`softCount`）；
  * 软秩 Jensen 间隙 `D_τ(x) = r log(1 + S/(r τ)) − F_τ(x)`（`softRank`）；
  * 尺度不变形状势 `D(x) = r log 2 − Σ_i log(1 + r x_i / S)`（`softRankShape`，即 `τ = S/r`）；
  * 迹锚定势 `D_τ(x) + (S/τ_ref − 1)²`（`anchoredSoftRank`）；
  * 硬极限（`τ → 0+`）的对数行列式过剩 `r log(S/r) − Σ_i log x_i`（AM-GM 形式）。

核心命题：
1. `D_τ ≥ 0`，等号当且仅当所有 `x_i` 相等；注意 `x = 0` 也是零点（纯形状势，不是塌缩检测器）；
2. 尺度等变 `D_{cτ}(c x) = D_τ(x)`；`τ = S/r` 时 `D` 尺度不变，零点集（`S > 0`）为等谱紧框架；
3. `D_τ` 单坐标梯度 `1/(τ + S/r) − 1/(τ + x_i)`，固定 `τ` 时绝对值 `≤ 1/τ`；
4. 固定迹下的 Robin Hood 质量转移严格降低 `D_τ`（Schur 凸方向）；
5. 迹锚定势非负，零点当且仅当 `S = τ_ref` 且所有 `x_i` 相等（与 `Ψ` 同零点集）；
6. 信息预算：迹上界 `S ≤ S_ref` 下，超过阈值 `m` 的方向数 `≤ S_ref / m`；
7. 硬极限：`Σ log x_i ≤ r log(S/r)`，等号当且仅当所有 `x_i` 相等。
-/

namespace SoftRankPotential

open Finset BigOperators ParticipationRatioShape

variable {r : ℕ}

/-- 软秩计数 `F_τ(x) = Σ_i log(1 + x_i / τ)`。 -/
noncomputable def softCount (τ : ℝ) (x : Fin r → ℝ) : ℝ :=
  ∑ i, Real.log (1 + x i / τ)

/-- 软秩 Jensen 间隙 `D_τ(x) = r log(1 + S/(r τ)) − F_τ(x)`。 -/
noncomputable def softRank (τ : ℝ) (x : Fin r → ℝ) : ℝ :=
  (r : ℝ) * Real.log (1 + trSum x / ((r : ℝ) * τ)) - softCount τ x

/-- 尺度不变（`τ = S/r`）的软秩形状势 `D(x) = r log 2 − Σ_i log(1 + r x_i / S)`。 -/
noncomputable def softRankShape (x : Fin r → ℝ) : ℝ :=
  (r : ℝ) * Real.log 2 - ∑ i, Real.log (1 + (r : ℝ) * x i / trSum x)

/-- 迹锚定软秩势 `D_τ(x) + (S/τ_ref − 1)²`。 -/
noncomputable def anchoredSoftRank (τ τref : ℝ) (x : Fin r → ℝ) : ℝ :=
  softRank τ x + (trSum x / τref - 1) ^ 2

/-! ## 0. 对数恒等式与 Jensen 引理 -/

lemma log_one_add_div_eq {τ x : ℝ} (hτ : 0 < τ) (hx : 0 ≤ x) :
    Real.log (1 + x / τ) = Real.log (τ + x) - Real.log τ := by
  have hpos : 0 < τ + x := add_pos_of_pos_of_nonneg hτ hx
  have h : 1 + x / τ = (τ + x) / τ := by
    field_simp [ne_of_gt hτ]
  rw [h, Real.log_div (ne_of_gt hpos) (ne_of_gt hτ)]

/-- 有限对数 Jensen：正数列的几何平均不超过算术平均（对数形式）。 -/
lemma sum_log_le_r_log_mean (hr : 0 < r) {z : Fin r → ℝ} (hz : ∀ i, 0 < z i) :
    ∑ i, Real.log (z i) ≤ (r : ℝ) * Real.log ((∑ i, z i) / (r : ℝ)) := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hw : ∀ i ∈ (Finset.univ : Finset (Fin r)), (0 : ℝ) ≤ (1 / (r : ℝ)) := by
    intro i _; positivity
  have hw1 : ∑ i ∈ (Finset.univ : Finset (Fin r)), (1 / (r : ℝ)) = 1 := by
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    field_simp [ne_of_gt hrpos]
  have hmem : ∀ i ∈ (Finset.univ : Finset (Fin r)), z i ∈ Set.Ioi (0 : ℝ) := by
    intro i _; exact hz i
  have hconc : ConcaveOn ℝ (Set.Ioi (0 : ℝ)) Real.log :=
    strictConcaveOn_log_Ioi.concaveOn
  have hj := hconc.le_map_sum hw hw1 hmem
  have hleft : ∑ i : Fin r, (1 / (r : ℝ)) • Real.log (z i)
      = (1 / (r : ℝ)) * ∑ i, Real.log (z i) := by
    simp [Finset.mul_sum, smul_eq_mul]
  have hright : ∑ i : Fin r, (1 / (r : ℝ)) • z i = (∑ i, z i) / (r : ℝ) := by
    have hsum := (Finset.sum_mul (Finset.univ : Finset (Fin r)) z (r : ℝ)⁻¹).symm
    calc ∑ i : Fin r, (1 / (r : ℝ)) • z i
        = ∑ i : Fin r, z i * (r : ℝ)⁻¹ := by
            refine Finset.sum_congr rfl (fun i _ => ?_)
            simp [smul_eq_mul, div_eq_mul_inv, mul_comm]
      _ = (∑ i : Fin r, z i) * (r : ℝ)⁻¹ := by simpa using hsum
      _ = (∑ i : Fin r, z i) / (r : ℝ) := by rw [div_eq_mul_inv]
  rw [hleft, hright] at hj
  have hmul := mul_le_mul_of_nonneg_left hj (le_of_lt hrpos)
  calc ∑ i, Real.log (z i)
      = (r : ℝ) * ((1 / (r : ℝ)) * ∑ i, Real.log (z i)) := by
          field_simp [ne_of_gt hrpos]
    _ ≤ (r : ℝ) * Real.log ((∑ i, z i) / (r : ℝ)) := hmul

/-- 有限对数 Jensen 的等号条件：等号当且仅当所有 `z_i` 相等。 -/
lemma sum_log_eq_r_log_mean_iff (hr : 0 < r) {z : Fin r → ℝ} (hz : ∀ i, 0 < z i) :
    ∑ i, Real.log (z i) = (r : ℝ) * Real.log ((∑ i, z i) / (r : ℝ))
      ↔ ∀ i j, z i = z j := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hwpos : ∀ i ∈ (Finset.univ : Finset (Fin r)), (0 : ℝ) < (1 / (r : ℝ)) := by
    intro i _; positivity
  have hw1 : ∑ i ∈ (Finset.univ : Finset (Fin r)), (1 / (r : ℝ)) = 1 := by
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    field_simp [ne_of_gt hrpos]
  have hmem : ∀ i ∈ (Finset.univ : Finset (Fin r)), z i ∈ Set.Ioi (0 : ℝ) := by
    intro i _; exact hz i
  have hstrict : StrictConcaveOn ℝ (Set.Ioi (0 : ℝ)) Real.log :=
    strictConcaveOn_log_Ioi
  have hjiff := hstrict.map_sum_eq_iff hwpos hw1 hmem
  have hright : ∑ i : Fin r, (1 / (r : ℝ)) • z i = (∑ i, z i) / (r : ℝ) := by
    have hsum := (Finset.sum_mul (Finset.univ : Finset (Fin r)) z (r : ℝ)⁻¹).symm
    calc ∑ i : Fin r, (1 / (r : ℝ)) • z i
        = ∑ i : Fin r, z i * (r : ℝ)⁻¹ := by
            refine Finset.sum_congr rfl (fun i _ => ?_)
            simp [smul_eq_mul, div_eq_mul_inv, mul_comm]
      _ = (∑ i : Fin r, z i) * (r : ℝ)⁻¹ := by simpa using hsum
      _ = (∑ i : Fin r, z i) / (r : ℝ) := by rw [div_eq_mul_inv]
  have hleft : ∑ i : Fin r, (1 / (r : ℝ)) • Real.log (z i)
      = (1 / (r : ℝ)) * ∑ i, Real.log (z i) := by
    simp [Finset.mul_sum, smul_eq_mul]
  rw [hright, hleft] at hjiff
  constructor
  · intro h
    have hlog : Real.log ((∑ i, z i) / (r : ℝ))
        = (1 / (r : ℝ)) * ∑ i, Real.log (z i) := by
      rw [h]
      field_simp [ne_of_gt hrpos]
    have hall := hjiff.mp hlog
    intro i j
    rw [hall i (Finset.mem_univ i), hall j (Finset.mem_univ j)]
  · intro h
    have hmean : ∀ j, z j = (∑ i, z i) / (r : ℝ) := by
      intro j
      have hzconst : ∀ i, z i = z j := fun i => h i j
      have hsum : ∑ i, z i = (r : ℝ) * z j := by
        simp [hzconst, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      rw [hsum]
      field_simp [ne_of_gt hrpos]
    have hmean' : ∀ j ∈ (Finset.univ : Finset (Fin r)),
        z j = (∑ i, z i) / (r : ℝ) := by
      intro j _
      exact hmean j
    have hlog := hjiff.mpr hmean'
    rw [hlog]
    field_simp [ne_of_gt hrpos]

/-! ## 1. `softRank` 的等价对数形式、非负性与零点集 -/

lemma softRank_eq_sum_log (hr : 0 < r) (hτ : 0 < τ) (x : Fin r → ℝ)
    (hx : ∀ i, 0 ≤ x i) :
    softRank (r := r) τ x
      = (r : ℝ) * Real.log (τ + trSum x / (r : ℝ)) - ∑ i, Real.log (τ + x i) := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hSnonneg : 0 ≤ trSum x := by
    unfold trSum
    exact Finset.sum_nonneg (fun i _ => hx i)
  have hlogS : Real.log (1 + trSum x / ((r : ℝ) * τ))
      = Real.log (τ + trSum x / (r : ℝ)) - Real.log τ := by
    have hpos : 0 < τ + trSum x / (r : ℝ) := by positivity
    have h : 1 + trSum x / ((r : ℝ) * τ) = (τ + trSum x / (r : ℝ)) / τ := by
      field_simp [ne_of_gt hτ, ne_of_gt hrpos]
    rw [h, Real.log_div (ne_of_gt hpos) (ne_of_gt hτ)]
  have hsumlog : ∑ i : Fin r, Real.log τ = (r : ℝ) * Real.log τ := by
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  unfold softRank softCount
  simp_rw [log_one_add_div_eq hτ (hx _)]
  rw [Finset.sum_sub_distrib, hsumlog, hlogS]
  ring

lemma softRank_nonneg (hr : 0 < r) (hτ : 0 < τ) (x : Fin r → ℝ)
    (hx : ∀ i, 0 ≤ x i) : 0 ≤ softRank τ x := by
  rw [softRank_eq_sum_log hr hτ x hx]
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hz : ∀ i, 0 < τ + x i := fun i => add_pos_of_pos_of_nonneg hτ (hx i)
  have h := sum_log_le_r_log_mean hr hz
  have hsum : (∑ i : Fin r, (τ + x i)) / (r : ℝ) = τ + trSum x / (r : ℝ) := by
    have hsum' : ∑ i : Fin r, (τ + x i) = (r : ℝ) * τ + trSum x := by
      simp [trSum, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    rw [hsum']
    field_simp [ne_of_gt hrpos]
  rw [hsum] at h
  linarith

lemma softRank_eq_zero_iff (hr : 0 < r) (hτ : 0 < τ) (x : Fin r → ℝ)
    (hx : ∀ i, 0 ≤ x i) :
    softRank τ x = 0 ↔ ∀ i j, x i = x j := by
  rw [softRank_eq_sum_log hr hτ x hx]
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hz : ∀ i, 0 < τ + x i := fun i => add_pos_of_pos_of_nonneg hτ (hx i)
  have hiff := sum_log_eq_r_log_mean_iff hr hz
  have hsum : (∑ i : Fin r, (τ + x i)) / (r : ℝ) = τ + trSum x / (r : ℝ) := by
    have hsum' : ∑ i : Fin r, (τ + x i) = (r : ℝ) * τ + trSum x := by
      simp [trSum, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    rw [hsum']
    field_simp [ne_of_gt hrpos]
  rw [hsum] at hiff
  constructor
  · intro h
    have heq : ∑ i, Real.log (τ + x i)
        = (r : ℝ) * Real.log (τ + trSum x / (r : ℝ)) := by linarith
    have hall := hiff.mp heq
    intro i j
    have hij : τ + x i = τ + x j := hall i j
    linarith
  · intro h
    have hall : ∀ i j, τ + x i = τ + x j := fun i j => by rw [h i j]
    have heq := hiff.mpr hall
    linarith

/-- 精确塌缩 `x = 0` 也是 `D_τ` 的零点：纯形状势本身不是塌缩检测器。 -/
lemma softRank_collapse_zero :
    softRank (r := r) τ (fun _ : Fin r => 0) = 0 := by
  unfold softRank softCount trSum
  simp

/-! ## 2. 尺度等变性与 `τ = S/r` 形状势 -/

lemma softRank_scale (hr : 0 < r) (hτ : 0 < τ) (x : Fin r → ℝ) {c : ℝ} (hc : 0 < c) :
    softRank (c * τ) (fun i => c * x i) = softRank τ x := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hS : trSum (fun i => c * x i) = c * trSum x := by
    simp [trSum, Finset.mul_sum]
  have h1 : ∀ i, 1 + c * x i / (c * τ) = 1 + x i / τ := by
    intro i
    field_simp [ne_of_gt hc, ne_of_gt hτ]
  have h2 : 1 + c * trSum x / ((r : ℝ) * (c * τ))
      = 1 + trSum x / ((r : ℝ) * τ) := by
    field_simp [ne_of_gt hc, ne_of_gt hτ, ne_of_gt hrpos]
  unfold softRank softCount
  rw [hS]
  simp_rw [h1]
  rw [h2]

lemma softRank_div_trSum (hr : 0 < r) (x : Fin r → ℝ) (hS : 0 < trSum x) :
    softRank (trSum x / (r : ℝ)) x = softRankShape x := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hτ : 0 < trSum x / (r : ℝ) := div_pos hS hrpos
  have h1 : 1 + trSum x / ((r : ℝ) * (trSum x / (r : ℝ))) = 2 := by
    field_simp [ne_of_gt hrpos, ne_of_gt hS]
    ring
  have h2 : ∀ i, 1 + x i / (trSum x / (r : ℝ))
      = 1 + (r : ℝ) * x i / trSum x := by
    intro i
    field_simp [ne_of_gt hrpos, ne_of_gt hS]
  unfold softRank softCount softRankShape
  simp_rw [h1, h2]

lemma softRankShape_scale_invariant (hr : 0 < r) (x : Fin r → ℝ) {c : ℝ} (hc : 0 < c)
    (hS : trSum x ≠ 0) :
    softRankShape (fun i => c * x i) = softRankShape x := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hS' : trSum (fun i => c * x i) = c * trSum x := by
    simp [trSum, Finset.mul_sum]
  have h : ∀ i, (r : ℝ) * (c * x i) / (c * trSum x)
      = (r : ℝ) * x i / trSum x := by
    intro i
    field_simp [ne_of_gt hc, hS]
  unfold softRankShape
  rw [hS']
  simp_rw [h]

lemma softRankShape_nonneg (hr : 0 < r) (x : Fin r → ℝ) (hx : ∀ i, 0 ≤ x i)
    (hS : 0 < trSum x) : 0 ≤ softRankShape x := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  rw [← softRank_div_trSum hr x hS]
  exact softRank_nonneg hr (div_pos hS hrpos) x hx

lemma softRankShape_eq_zero_iff (hr : 0 < r) (x : Fin r → ℝ) (hx : ∀ i, 0 ≤ x i)
    (hS : 0 < trSum x) :
    softRankShape x = 0 ↔ ∀ i j, x i = x j := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  rw [← softRank_div_trSum hr x hS]
  exact softRank_eq_zero_iff hr (div_pos hS hrpos) x hx

/-! ## 3. 迹锚定势 -/

lemma anchoredSoftRank_nonneg (hr : 0 < r) (hτ : 0 < τ)
    (x : Fin r → ℝ) (hx : ∀ i, 0 ≤ x i) :
    0 ≤ anchoredSoftRank τ τref x := by
  unfold anchoredSoftRank
  exact add_nonneg (softRank_nonneg hr hτ x hx) (sq_nonneg _)

lemma anchoredSoftRank_eq_zero_iff (hr : 0 < r) (hτ : 0 < τ) (hτref : 0 < τref)
    (x : Fin r → ℝ) (hx : ∀ i, 0 ≤ x i) :
    anchoredSoftRank τ τref x = 0 ↔ trSum x = τref ∧ ∀ i j, x i = x j := by
  unfold anchoredSoftRank
  have hsr := softRank_nonneg hr hτ x hx
  have hsq : 0 ≤ (trSum x / τref - 1) ^ 2 := sq_nonneg _
  constructor
  · intro h
    have h1 : softRank τ x = 0 := by linarith
    have h2 : (trSum x / τref - 1) ^ 2 = 0 := by linarith
    have h3 : trSum x / τref - 1 = 0 :=
      pow_eq_zero_iff (n := 2) (by norm_num) |>.mp h2
    have h4 : trSum x / τref = 1 := by linarith
    have htr : trSum x = τref := (div_eq_one_iff_eq (ne_of_gt hτref)).mp h4
    exact ⟨htr, (softRank_eq_zero_iff hr hτ x hx).mp h1⟩
  · intro h
    obtain ⟨htr, heq⟩ := h
    have h1 : softRank τ x = 0 := (softRank_eq_zero_iff hr hτ x hx).mpr heq
    have h2 : (trSum x / τref - 1) ^ 2 = 0 := by
      rw [htr]
      have hdiv : τref / τref = 1 := div_self (ne_of_gt hτref)
      rw [hdiv]
      ring
    rw [h1, h2]
    ring

/-! ## 4. 单坐标导数与有界梯度 -/

/-- `t ↦ log(1 + t/τ)` 在 `t ≥ 0` 的导数 `1/(τ+t)`。 -/
lemma hasDerivAt_log_one_add_div (hτ : 0 < τ) (t : ℝ) (ht : 0 ≤ t) :
    HasDerivAt (fun s : ℝ => Real.log (1 + s / τ)) (1 / (τ + t)) t := by
  have h1 : HasDerivAt (fun s : ℝ => 1 + s / τ) (1 / τ) t := by
    have h : HasDerivAt (fun s : ℝ => s / τ) (1 / τ) t :=
      (hasDerivAt_id t).div_const τ
    simpa using h.const_add 1
  have hpos : 0 < 1 + t / τ := by positivity
  have hlog := h1.log (ne_of_gt hpos)
  convert hlog using 1
  field_simp [ne_of_gt hτ]

/-- `softRank` 沿单坐标路径 `λ_i(t) = t`（其余固定，`S(t) = S0 + t`）的一维函数。 -/
noncomputable def softRankCoordPath (r : ℕ) (τ S0 rest t : ℝ) : ℝ :=
  (r : ℝ) * Real.log (1 + (S0 + t) / ((r : ℝ) * τ))
    - (rest + Real.log (1 + t / τ))

lemma hasDerivAt_softRankCoordPath (hr : 0 < r) (hτ : 0 < τ) (S0 rest t : ℝ)
    (hS0 : 0 ≤ S0) (ht : 0 ≤ t) :
    HasDerivAt (fun s : ℝ => softRankCoordPath r τ S0 rest s)
      (1 / (τ + (S0 + t) / (r : ℝ)) - 1 / (τ + t)) t := by
  unfold softRankCoordPath
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hlin : HasDerivAt (fun s : ℝ => (S0 + s) / ((r : ℝ) * τ))
      (1 / ((r : ℝ) * τ)) t := by
    have h : HasDerivAt (fun s : ℝ => S0 + s) 1 t := by
      simpa using (hasDerivAt_id t).const_add S0
    have h2 := h.div_const ((r : ℝ) * τ)
    convert h2 using 1
  have hfirstArg : HasDerivAt (fun s : ℝ => 1 + (S0 + s) / ((r : ℝ) * τ))
      (1 / ((r : ℝ) * τ)) t := hlin.const_add 1
  have hfirstPos : 0 < 1 + (S0 + t) / ((r : ℝ) * τ) := by positivity
  have hfirst := (hfirstArg.log (ne_of_gt hfirstPos)).const_mul (r : ℝ)
  have hsecond := hasDerivAt_log_one_add_div hτ t ht
  have hsub := hfirst.sub (hsecond.const_add rest)
  convert hsub using 1
  field_simp [ne_of_gt hτ, ne_of_gt hrpos]

/-- `softRank` 的单坐标梯度绝对值 `≤ 1/τ`（固定 `τ` 下一致有界）。 -/
lemma softRank_grad_bound (hr : 0 < r) (hτ : 0 < τ) (x : Fin r → ℝ)
    (hx : ∀ i, 0 ≤ x i) (i : Fin r) :
    |1 / (τ + trSum x / (r : ℝ)) - 1 / (τ + x i)| ≤ 1 / τ := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hSnonneg : 0 ≤ trSum x := by
    unfold trSum
    exact Finset.sum_nonneg (fun j _ => hx j)
  have hxi_le_S : x i ≤ trSum x := by
    unfold trSum
    exact Finset.single_le_sum (fun j _ => hx j) (Finset.mem_univ i)
  have hApos : 0 < τ + trSum x / (r : ℝ) := by positivity
  have hBpos : 0 < τ + x i := add_pos_of_pos_of_nonneg hτ (hx i)
  have hAle : 1 / (τ + trSum x / (r : ℝ)) ≤ 1 / τ := by
    refine one_div_le_one_div_of_le hτ ?_
    exact le_add_of_nonneg_right (div_nonneg hSnonneg (le_of_lt hrpos))
  have hBle : 1 / (τ + x i) ≤ 1 / τ := by
    refine one_div_le_one_div_of_le hτ ?_
    exact le_add_of_nonneg_right (hx i)
  have hA0 : 0 < 1 / (τ + trSum x / (r : ℝ)) := by positivity
  have hB0 : 0 < 1 / (τ + x i) := by positivity
  rw [abs_le]
  constructor <;> linarith

/-- 软秩权重：每个方向对 `F_τ` 的对数导数贡献 `x/(τ+x) ∈ [0,1)`。 -/
lemma softRank_weight_mem {τ x : ℝ} (hτ : 0 < τ) (hx : 0 ≤ x) :
    0 ≤ x / (τ + x) ∧ x / (τ + x) < 1 := by
  have hpos : 0 < τ + x := add_pos_of_pos_of_nonneg hτ hx
  constructor
  · exact div_nonneg hx (le_of_lt hpos)
  · rw [div_lt_one hpos]
    linarith

/-! ## 5. 固定迹下的 Robin Hood 转移 -/

lemma softRank_robin_hood_two (hτ : 0 < τ) (a b ε : ℝ) (ha : 0 ≤ b)
    (hε0 : 0 < ε) (hε : ε < a - b) :
    let x : Fin 2 → ℝ := fun i => if i = 0 then a else b
    let x' : Fin 2 → ℝ := fun i => if i = 0 then a - ε else b + ε
    softRank τ x' < softRank τ x := by
  intro x x'
  have hx_nonneg : ∀ i, 0 ≤ x i := by
    intro i
    fin_cases i <;> simp [x] <;> linarith
  have hx'_nonneg : ∀ i, 0 ≤ x' i := by
    intro i
    fin_cases i <;> simp [x'] <;> linarith
  have hS : trSum x' = trSum x := by
    simp [trSum, x, x', Fin.sum_univ_two]
  have hr2 : 0 < (2 : ℕ) := by norm_num
  rw [softRank_eq_sum_log (r := 2) hr2 hτ x hx_nonneg,
      softRank_eq_sum_log (r := 2) hr2 hτ x' hx'_nonneg, hS]
  suffices h : ∑ i : Fin 2, Real.log (τ + x i)
      < ∑ i : Fin 2, Real.log (τ + x' i) by linarith
  simp [Fin.sum_univ_two, x, x']
  have haε : 0 < a - ε := by linarith
  have hbε : 0 < b + ε := by linarith
  have hpos1 : 0 < τ + (a - ε) := by linarith
  have hpos2 : 0 < τ + b := by linarith
  have hden : τ + b < τ + (a - ε) := by linarith
  have hinv : 1 / (τ + (a - ε)) < 1 / (τ + b) :=
    one_div_lt_one_div_of_lt hpos2 hden
  have hfrac : ε / (τ + (a - ε)) < ε / (τ + b) := by
    calc ε / (τ + (a - ε)) = ε * (1 / (τ + (a - ε))) := div_eq_mul_one_div _ _
      _ < ε * (1 / (τ + b)) := mul_lt_mul_of_pos_left hinv hε0
      _ = ε / (τ + b) := (div_eq_mul_one_div _ _).symm
  have hlog : Real.log (1 + ε / (τ + (a - ε))) < Real.log (1 + ε / (τ + b)) := by
    apply Real.log_lt_log (by positivity)
    linarith
  have h1 : Real.log (τ + a) - Real.log (τ + (a - ε))
      = Real.log (1 + ε / (τ + (a - ε))) := by
    rw [← Real.log_div (by linarith) (by linarith)]
    congr 1
    field_simp [ne_of_gt hpos1]
    ring
  have h2 : Real.log (τ + (b + ε)) - Real.log (τ + b)
      = Real.log (1 + ε / (τ + b)) := by
    rw [← Real.log_div (by linarith) (by linarith)]
    congr 1
    field_simp [ne_of_gt hpos2]
    ring
  linarith

/-! ## 6. 信息预算与硬极限 -/

lemma active_count_budget (x : Fin r → ℝ) (hx : ∀ i, 0 ≤ x i) (m : ℝ) :
    ((Finset.univ.filter (fun i => m ≤ x i)).card : ℝ) * m ≤ trSum x := by
  have hcard : ((Finset.univ.filter (fun i => m ≤ x i)).card : ℝ) * m
      = ∑ i ∈ Finset.univ.filter (fun i => m ≤ x i), m := by
    simp [Finset.sum_const, nsmul_eq_mul]
  rw [hcard]
  calc ∑ i ∈ Finset.univ.filter (fun i => m ≤ x i), m
      ≤ ∑ i ∈ Finset.univ.filter (fun i => m ≤ x i), x i := by
        refine Finset.sum_le_sum (fun i hi => ?_)
        exact (Finset.mem_filter.mp hi).2
    _ ≤ ∑ i ∈ Finset.univ, x i := by
        refine Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) ?_
        intro i _ _
        exact hx i
    _ = trSum x := rfl

lemma active_count_le_of_trace_le (x : Fin r → ℝ) (hx : ∀ i, 0 ≤ x i) {m Sref : ℝ}
    (hm : 0 < m) (hS : trSum x ≤ Sref) :
    ((Finset.univ.filter (fun i => m ≤ x i)).card : ℝ) ≤ Sref / m := by
  have h := active_count_budget x hx m
  rw [le_div_iff₀ hm]
  linarith

/-- 硬极限（`τ → 0+`）的对数行列式过剩：`r log(S/r) − Σ log x_i ≥ 0`。 -/
lemma logdet_excess_nonneg (hr : 0 < r) (x : Fin r → ℝ) (hx : ∀ i, 0 < x i) :
    0 ≤ (r : ℝ) * Real.log (trSum x / (r : ℝ)) - ∑ i, Real.log (x i) := by
  unfold trSum
  have h := sum_log_le_r_log_mean hr hx
  linarith

lemma logdet_excess_eq_zero_iff (hr : 0 < r) (x : Fin r → ℝ) (hx : ∀ i, 0 < x i) :
    (r : ℝ) * Real.log (trSum x / (r : ℝ)) - ∑ i, Real.log (x i) = 0
      ↔ ∀ i j, x i = x j := by
  unfold trSum
  have hiff := sum_log_eq_r_log_mean_iff hr hx
  constructor
  · intro h
    exact hiff.mp (by linarith)
  · intro h
    have := hiff.mpr h
    linarith

/-! ## 7. `τ = S/r` 形状势的单坐标导数与梯度界 -/

lemma afun_apply (x : Fin r → ℝ) (i j : Fin r) :
    (if j = i then x i else x j) = x j := by
  by_cases h : j = i
  · subst h; simp
  · simp [h]

lemma Sfun_apply (x : Fin r → ℝ) (i : Fin r) :
    ∑ k : Fin r, (if k = i then x i else x k) = trSum x := by
  unfold trSum
  refine Finset.sum_congr rfl (fun k _ => ?_)
  exact afun_apply x i k

/-- 固定 `x, i`，把第 `i` 个坐标替换成 `t` 后的 `softRankShape` 路径。 -/
noncomputable def softRankShapeCoordPath (r : ℕ) (x : Fin r → ℝ) (i : Fin r) (t : ℝ) : ℝ :=
  (r : ℝ) * Real.log 2
    - ∑ j : Fin r, Real.log (1 + (r : ℝ) * (if j = i then t else x j)
        / (∑ k : Fin r, (if k = i then t else x k)))

lemma softRankShapeCoordPath_apply (x : Fin r → ℝ) (i : Fin r) :
    softRankShapeCoordPath r x i (x i) = softRankShape x := by
  unfold softRankShapeCoordPath softRankShape
  congr 1
  refine Finset.sum_congr rfl (fun j _ => ?_)
  rw [afun_apply x i j, Sfun_apply x i]

lemma hasDerivAt_afun (x : Fin r → ℝ) (i j : Fin r) (t : ℝ) :
    HasDerivAt (fun s : ℝ => if j = i then s else x j) (if j = i then 1 else 0) t := by
  by_cases hji : j = i
  · subst hji
    simpa using (hasDerivAt_id' t)
  · simp [hji, hasDerivAt_const]

lemma hasDerivAt_Sfun (x : Fin r → ℝ) (i : Fin r) (t : ℝ) :
    HasDerivAt (fun s : ℝ => ∑ k : Fin r, (if k = i then s else x k)) 1 t := by
  have hterm : ∀ k ∈ (Finset.univ : Finset (Fin r)),
      HasDerivAt (fun s : ℝ => if k = i then s else x k) (if k = i then 1 else 0) t := by
    intro k _
    exact hasDerivAt_afun x i k t
  have hsum := HasDerivAt.fun_sum hterm
  convert hsum using 1
  simp [Finset.sum_ite_eq']

lemma hasDerivAt_log_one_add_mul_div (r : ℝ) (a S : ℝ → ℝ) (a' S' : ℝ) {t : ℝ}
    (ha : HasDerivAt a a' t) (hS : HasDerivAt S S' t)
    (hSpos : 0 < S t) (hpos : 0 < S t + r * a t) :
    HasDerivAt (fun s : ℝ => Real.log (1 + r * a s / S s))
      (r * (a' * S t - a t * S') / (S t * (S t + r * a t))) t := by
  have hquot : HasDerivAt (fun s : ℝ => r * a s / S s)
      (r * (a' * S t - a t * S') / (S t) ^ 2) t := by
    have hnum : HasDerivAt (fun s : ℝ => r * a s) (r * a') t := ha.const_mul r
    have h := hnum.div hS (ne_of_gt hSpos)
    convert h using 1
    ring
  have harg : HasDerivAt (fun s : ℝ => 1 + r * a s / S s)
      (r * (a' * S t - a t * S') / (S t) ^ 2) t := hquot.const_add 1
  have hargpos : 0 < 1 + r * a t / S t := by
    have h : 1 + r * a t / S t = (S t + r * a t) / S t := by
      field_simp [ne_of_gt hSpos]
    rw [h]
    exact div_pos hpos hSpos
  have hlog := harg.log (ne_of_gt hargpos)
  convert hlog using 1
  field_simp [ne_of_gt hSpos, ne_of_gt hpos]

lemma hasDerivAt_softRankShapeCoordPath (hr : 0 < r) (x : Fin r → ℝ)
    (hx : ∀ i, 0 ≤ x i) (hS : 0 < trSum x) (i : Fin r) :
    HasDerivAt (fun t : ℝ => softRankShapeCoordPath r x i t)
      ((r : ℝ) / trSum x *
        (∑ j : Fin r, x j / (trSum x + (r : ℝ) * x j)
          - trSum x / (trSum x + (r : ℝ) * x i))) (x i) := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  unfold softRankShapeCoordPath
  have hterm : ∀ j ∈ (Finset.univ : Finset (Fin r)),
      HasDerivAt (fun t : ℝ => Real.log (1 + (r : ℝ) * (if j = i then t else x j)
          / (∑ k : Fin r, (if k = i then t else x k))))
        ((r : ℝ) * ((if j = i then (1 : ℝ) else 0) * trSum x - x j)
          / (trSum x * (trSum x + (r : ℝ) * x j))) (x i) := by
    intro j _
    have h := hasDerivAt_log_one_add_mul_div (r : ℝ)
      (fun t => if j = i then t else x j)
      (fun t => ∑ k : Fin r, (if k = i then t else x k))
      (if j = i then 1 else 0) 1
      (hasDerivAt_afun x i j (x i)) (hasDerivAt_Sfun x i (x i)) ?_ ?_
    · convert h using 1
      by_cases hji : j = i <;> simp [hji, trSum, Sfun_apply]
    · rw [Sfun_apply]; exact hS
    · rw [Sfun_apply, afun_apply]
      have hxj : 0 ≤ x j := hx j
      positivity
  have hsum := HasDerivAt.fun_sum hterm
  have hconst : HasDerivAt (fun _ : ℝ => (r : ℝ) * Real.log 2) 0 (x i) :=
    hasDerivAt_const (x i) _
  have hsub := hconst.sub hsum
  convert hsub using 1
  · rw [zero_sub]
    have hterm_eq : ∀ j : Fin r,
        (r : ℝ) * ((if j = i then (1 : ℝ) else 0) * trSum x - x j)
          / (trSum x * (trSum x + (r : ℝ) * x j))
        = (r : ℝ) / trSum x *
          (((if j = i then (1 : ℝ) else 0) * trSum x - x j)
            / (trSum x + (r : ℝ) * x j)) := by
      intro j
      field_simp [ne_of_gt hS]
    simp_rw [hterm_eq]
    rw [← Finset.mul_sum]
    have hsplit : (∑ j : Fin r, ((if j = i then (1 : ℝ) else 0) * trSum x - x j)
          / (trSum x + (r : ℝ) * x j))
        = trSum x / (trSum x + (r : ℝ) * x i)
          - ∑ j : Fin r, x j / (trSum x + (r : ℝ) * x j) := by
      have hsubterm : ∀ j : Fin r,
          (((if j = i then (1 : ℝ) else 0) * trSum x - x j)
            / (trSum x + (r : ℝ) * x j))
          = ((if j = i then (1 : ℝ) else 0) * trSum x) / (trSum x + (r : ℝ) * x j)
            - x j / (trSum x + (r : ℝ) * x j) := by
        intro j
        rw [sub_div]
      simp_rw [hsubterm]
      rw [Finset.sum_sub_distrib]
      congr 1
      have hfirst : ∀ j : Fin r,
          ((if j = i then (1 : ℝ) else 0) * trSum x) / (trSum x + (r : ℝ) * x j)
          = if j = i then trSum x / (trSum x + (r : ℝ) * x j) else 0 := by
        intro j
        by_cases hji : j = i <;> simp [hji]
      simp_rw [hfirst]
      simp [Finset.sum_ite_eq']
    rw [hsplit]
    ring

lemma softRankShape_grad_bound (hr : 0 < r) (x : Fin r → ℝ) (hx : ∀ i, 0 ≤ x i)
    (hS : 0 < trSum x) (i : Fin r) :
    |(r : ℝ) / trSum x *
        (∑ j : Fin r, x j / (trSum x + (r : ℝ) * x j)
          - trSum x / (trSum x + (r : ℝ) * x i))| ≤ (r : ℝ) / trSum x := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hsum_nonneg : 0 ≤ ∑ j : Fin r, x j / (trSum x + (r : ℝ) * x j) := by
    refine Finset.sum_nonneg (fun j _ => ?_)
    have hden : 0 < trSum x + (r : ℝ) * x j :=
      add_pos_of_pos_of_nonneg hS (mul_nonneg (le_of_lt hrpos) (hx j))
    exact div_nonneg (hx j) (le_of_lt hden)
  have hsum_le_one : ∑ j : Fin r, x j / (trSum x + (r : ℝ) * x j) ≤ 1 := by
    calc ∑ j : Fin r, x j / (trSum x + (r : ℝ) * x j)
        ≤ ∑ j : Fin r, x j / trSum x := by
          refine Finset.sum_le_sum (fun j _ => ?_)
          have hle : trSum x ≤ trSum x + (r : ℝ) * x j := by
            have : 0 ≤ (r : ℝ) * x j := mul_nonneg (le_of_lt hrpos) (hx j)
            linarith
          exact div_le_div_of_nonneg_left (hx j) hS hle
      _ = 1 := by
          rw [← Finset.sum_div]
          have htr : ∑ j : Fin r, x j = trSum x := rfl
          rw [htr, div_self (ne_of_gt hS)]
  have hterm_pos : 0 < trSum x / (trSum x + (r : ℝ) * x i) := by
    have hden : 0 < trSum x + (r : ℝ) * x i :=
      add_pos_of_pos_of_nonneg hS (mul_nonneg (le_of_lt hrpos) (hx i))
    exact div_pos hS hden
  have hterm_le_one : trSum x / (trSum x + (r : ℝ) * x i) ≤ 1 := by
    have hden : 0 < trSum x + (r : ℝ) * x i :=
      add_pos_of_pos_of_nonneg hS (mul_nonneg (le_of_lt hrpos) (hx i))
    rw [div_le_one hden]
    have : 0 ≤ (r : ℝ) * x i := mul_nonneg (le_of_lt hrpos) (hx i)
    linarith
  have hinner_abs : |∑ j : Fin r, x j / (trSum x + (r : ℝ) * x j)
      - trSum x / (trSum x + (r : ℝ) * x i)| ≤ 1 := by
    rw [abs_le]
    constructor <;> linarith
  have hcoef : 0 ≤ (r : ℝ) / trSum x := div_nonneg (le_of_lt hrpos) (le_of_lt hS)
  calc |(r : ℝ) / trSum x *
        (∑ j : Fin r, x j / (trSum x + (r : ℝ) * x j)
          - trSum x / (trSum x + (r : ℝ) * x i))|
      = (r : ℝ) / trSum x *
        |∑ j : Fin r, x j / (trSum x + (r : ℝ) * x j)
          - trSum x / (trSum x + (r : ℝ) * x i)| := by
          rw [abs_mul, abs_of_nonneg hcoef]
    _ ≤ (r : ℝ) / trSum x * 1 := mul_le_mul_of_nonneg_left hinner_abs hcoef
    _ = (r : ℝ) / trSum x := mul_one _

end SoftRankPotential
