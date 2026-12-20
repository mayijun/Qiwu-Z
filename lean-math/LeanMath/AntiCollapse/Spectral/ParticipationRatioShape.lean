import Mathlib

/-!
# 参与率形状势（Participation-Ratio Shape Potential）

对有限谱向量 `x : Fin r → ℝ`（非负特征值），定义

  * `S = trSum x = Σ_i x_i`，`Q = frobSq x = Σ_i x_i^2`；
  * 参与率 `PR = S^2 / Q`（`pr`）；
  * 尺度不变形状势 `Φ = 1 - PR / r = 1 - S^2 / (r Q)`（`phi`）；
  * 秩自适应谱势 `L_r = (1/r) Σ_i (√x_i - 1)^2`（`lr`）。

本文件形式化 §2.2.254 的核心代数命题：
1. Cauchy–Schwarz 恒等式与 `PR ≤ r`，等号当且仅当所有 `x_i` 相等；
2. `Φ` 的尺度不变性、非负性、零点集（任意正尺度等谱紧框架）；
3. `Φ` 与 `L_r` 的零点集差异：`L_r` 只接受尺度 `1`，`Φ` 解耦尺度；
4. `Φ` 的特征值梯度公式与有界性，以及 `L_r` 梯度在 `x_i → 0+` 无下界（显式 witness）；
5. Robin Hood 质量转移严格增加 `PR`（固定迹下的平坦化方向）。
-/

namespace ParticipationRatioShape

open Finset BigOperators

variable {r : ℕ}

/-- 迹和 `S = Σ_i x_i`。 -/
def trSum (x : Fin r → ℝ) : ℝ := ∑ i, x i

/-- 平方和 `Q = Σ_i x_i^2`。 -/
def frobSq (x : Fin r → ℝ) : ℝ := ∑ i, (x i) ^ 2

/-- 参与率 `PR = S^2 / Q`。 -/
noncomputable def pr (x : Fin r → ℝ) : ℝ := (trSum x) ^ 2 / frobSq x

/-- 尺度不变形状势 `Φ = 1 - PR / r = 1 - S^2 / (r Q)`。 -/
noncomputable def phi (x : Fin r → ℝ) : ℝ :=
  1 - (trSum x) ^ 2 / ((r : ℝ) * frobSq x)

/-- 秩自适应谱势 `L_r = (1/r) Σ_i (√x_i - 1)^2`。 -/
noncomputable def lr (x : Fin r → ℝ) : ℝ :=
  (1 / (r : ℝ)) * ∑ i, (Real.sqrt (x i) - 1) ^ 2

/-! ## 1. Cauchy–Schwarz 恒等式与 `PR ≤ r` -/

lemma sum_sq_pair (x : Fin r → ℝ) :
    ∑ i : Fin r, ∑ j : Fin r, (x i - x j) ^ 2
      = 2 * ((r : ℝ) * frobSq x - (trSum x) ^ 2) := by
  have h1 : ∑ i : Fin r, ∑ j : Fin r, (x i - x j) ^ 2
      = ∑ i : Fin r, ∑ j : Fin r, ((x i) ^ 2 - 2 * x i * x j + (x j) ^ 2) := by
    refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
    ring
  have h2 : ∑ i : Fin r, ∑ j : Fin r, (x i) ^ 2 = (r : ℝ) * frobSq x := by
    simp [frobSq, Finset.sum_const, nsmul_eq_mul, Finset.mul_sum]
  have h3 : ∑ i : Fin r, ∑ j : Fin r, (x j) ^ 2 = (r : ℝ) * frobSq x := by
    simp [frobSq, Finset.sum_const, nsmul_eq_mul, Finset.mul_sum]
  have h4 : ∑ i : Fin r, ∑ j : Fin r, 2 * x i * x j = 2 * (trSum x) ^ 2 := by
    have hinner : ∀ i : Fin r, ∑ j : Fin r, 2 * x i * x j = 2 * x i * trSum x := by
      intro i
      rw [trSum, Finset.mul_sum]
    simp only [hinner]
    have h2' : (∑ i : Fin r, 2 * x i) = 2 * trSum x := by
      rw [trSum, Finset.mul_sum]
    rw [← Finset.sum_mul, h2']
    ring
  rw [h1]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, h2, h3, h4]
  ring

lemma cs_identity (x : Fin r → ℝ) :
    (r : ℝ) * frobSq x - (trSum x) ^ 2
      = (1 / 2 : ℝ) * ∑ i : Fin r, ∑ j : Fin r, (x i - x j) ^ 2 := by
  have h := sum_sq_pair x
  nlinarith

lemma cs_le (x : Fin r → ℝ) :
    (trSum x) ^ 2 ≤ (r : ℝ) * frobSq x := by
  have h := cs_identity x
  have hnn : 0 ≤ (1 / 2 : ℝ) * ∑ i : Fin r, ∑ j : Fin r, (x i - x j) ^ 2 := by
    refine mul_nonneg (by norm_num) ?_
    refine Finset.sum_nonneg (fun i _ => ?_)
    refine Finset.sum_nonneg (fun j _ => ?_)
    exact sq_nonneg (x i - x j)
  nlinarith

lemma eq_of_cs_eq (x : Fin r → ℝ)
    (h : (trSum x) ^ 2 = (r : ℝ) * frobSq x) :
    ∀ i j : Fin r, x i = x j := by
  have hid := cs_identity x
  have hzero : ∑ i : Fin r, ∑ j : Fin r, (x i - x j) ^ 2 = 0 := by
    nlinarith
  intro i j
  have houter : ∀ i ∈ (Finset.univ : Finset (Fin r)),
      ∑ j : Fin r, (x i - x j) ^ 2 = 0 := by
    refine (Finset.sum_eq_zero_iff_of_nonneg ?_).mp hzero
    intro i _
    refine Finset.sum_nonneg (fun j _ => sq_nonneg (x i - x j))
  have hi := houter i (Finset.mem_univ i)
  have hinner : ∀ j ∈ (Finset.univ : Finset (Fin r)), (x i - x j) ^ 2 = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (x i - x j))).mp hi
  have hij := hinner j (Finset.mem_univ j)
  have hsub : x i - x j = 0 := by
    exact pow_eq_zero_iff (n := 2) (by norm_num) |>.mp hij
  linarith

lemma pr_le_rank (hr : 0 < r) (x : Fin r → ℝ) (hQ : 0 < frobSq x) :
    pr x ≤ (r : ℝ) := by
  unfold pr
  have hle := cs_le x
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  exact (div_le_iff₀ hQ).mpr hle

lemma pr_eq_rank_iff (hr : 0 < r) (x : Fin r → ℝ) (hQ : 0 < frobSq x) :
    pr x = (r : ℝ) ↔ ∀ i j : Fin r, x i = x j := by
  unfold pr
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  constructor
  · intro h i j
    apply eq_of_cs_eq x
    have h' : (trSum x) ^ 2 = (r : ℝ) * frobSq x := by
      rw [div_eq_iff (ne_of_gt hQ)] at h
      exact h
    exact h'
  · intro h
    have heq : (trSum x) ^ 2 = (r : ℝ) * frobSq x := by
      apply le_antisymm (cs_le x)
      have hid := cs_identity x
      have hzero : ∑ i : Fin r, ∑ j : Fin r, (x i - x j) ^ 2 = 0 := by
        refine Finset.sum_eq_zero (fun i _ => Finset.sum_eq_zero (fun j _ => ?_))
        rw [h i j]
        ring
      nlinarith
    rw [heq]
    field_simp [ne_of_gt hQ]

/-! ## 2. `Φ` 的尺度不变性、非负性与零点集 -/

lemma phi_eq_one_sub_pr_div (x : Fin r → ℝ) :
    phi x = 1 - pr x / (r : ℝ) := by
  unfold phi pr
  ring

lemma phi_scale_invariant (hr : 0 < r) (x : Fin r → ℝ) {c : ℝ} (hc : 0 < c) :
    phi (fun i => c * x i) = phi x := by
  have hr0 : (r : ℝ) ≠ 0 := by positivity
  have hS : trSum (fun i => c * x i) = c * trSum x := by
    simp [trSum, Finset.mul_sum]
  have hQ : frobSq (fun i => c * x i) = c ^ 2 * frobSq x := by
    simp [frobSq, Finset.mul_sum, mul_pow]
  unfold phi
  rw [hS, hQ]
  field_simp [hr0, ne_of_gt (pow_pos hc 2), ne_of_gt hc]

lemma phi_nonneg (hr : 0 < r) (x : Fin r → ℝ) (hQ : 0 < frobSq x) :
    0 ≤ phi x := by
  unfold phi
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hden : 0 < (r : ℝ) * frobSq x := mul_pos hrpos hQ
  have hle := cs_le x
  rw [sub_nonneg, div_le_one hden]
  exact hle

lemma phi_eq_zero_iff (hr : 0 < r) (x : Fin r → ℝ) (hQ : 0 < frobSq x) :
    phi x = 0 ↔ ∀ i j : Fin r, x i = x j := by
  have hpr := pr_eq_rank_iff hr x hQ
  have hphi := phi_eq_one_sub_pr_div x
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  constructor
  · intro h
    have h1 : pr x / (r : ℝ) = 1 := by linarith
    have h2 : pr x = (r : ℝ) := by
      field_simp [ne_of_gt hrpos] at h1
      linarith
    exact hpr.mp h2
  · intro h
    have h2 : pr x = (r : ℝ) := hpr.mpr h
    rw [hphi, h2]
    field_simp [ne_of_gt hrpos]
    ring

lemma phi_const_eq_zero (hr : 0 < r) (x : Fin r → ℝ) (a : ℝ)
    (hx : ∀ i, x i = a) (ha : 0 < a) :
    phi x = 0 := by
  apply (phi_eq_zero_iff hr x ?_).mpr
  · intro i j; rw [hx i, hx j]
  · have hQ : frobSq x = (r : ℝ) * a ^ 2 := by
      simp [frobSq, hx, Finset.sum_const, nsmul_eq_mul]
    rw [hQ]
    have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
    positivity

/-! ## 3. `Φ` 与 `L_r` 的零点集差异（尺度解耦） -/

lemma lr_const (hr : 0 < r) (a : ℝ) :
    lr (fun _ : Fin r => a) = (Real.sqrt a - 1) ^ 2 := by
  unfold lr
  have hrne : (r : ℝ) ≠ 0 := by positivity
  simp [Finset.sum_const, nsmul_eq_mul]
  field_simp [hrne]

lemma lr_zero_iff (hr : 0 < r) (x : Fin r → ℝ) (hx : ∀ i, 0 ≤ x i) :
    lr x = 0 ↔ ∀ i, x i = 1 := by
  unfold lr
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hnonneg : 0 ≤ ∑ i : Fin r, (Real.sqrt (x i) - 1) ^ 2 :=
    Finset.sum_nonneg (fun i _ => sq_nonneg _)
  constructor
  · intro h
    have hsum : ∑ i : Fin r, (Real.sqrt (x i) - 1) ^ 2 = 0 := by
      have h1 : (1 / (r : ℝ)) * ∑ i : Fin r, (Real.sqrt (x i) - 1) ^ 2 = 0 := h
      exact (mul_eq_zero.mp h1).resolve_left (by positivity)
    intro i
    have hi : (Real.sqrt (x i) - 1) ^ 2 = 0 := by
      exact (Finset.sum_eq_zero_iff_of_nonneg
        (fun j _ => sq_nonneg (Real.sqrt (x j) - 1))).mp hsum i (Finset.mem_univ i)
    have hs : Real.sqrt (x i) - 1 = 0 := pow_eq_zero_iff (n := 2) (by norm_num) |>.mp hi
    have hsqrt : Real.sqrt (x i) = 1 := by linarith
    have := Real.sq_sqrt (hx i)
    rw [hsqrt] at this
    norm_num at this
    exact this.symm
  · intro h
    have hzero : ∀ i ∈ (Finset.univ : Finset (Fin r)),
        (Real.sqrt (x i) - 1) ^ 2 = 0 := by
      intro i _
      rw [h i, Real.sqrt_one]
      ring
    rw [Finset.sum_eq_zero hzero]
    ring

lemma lr_const_zero_iff (hr : 0 < r) (a : ℝ) (ha : 0 ≤ a) :
    lr (fun _ : Fin r => a) = 0 ↔ a = 1 := by
  rw [lr_const hr a]
  constructor
  · intro h
    have h0 : Real.sqrt a - 1 = 0 := pow_eq_zero_iff (n := 2) (by norm_num) |>.mp h
    have hsqrt : Real.sqrt a = 1 := by linarith
    have := Real.sq_sqrt ha
    rw [hsqrt] at this
    norm_num at this
    exact this.symm
  · intro h
    rw [h, Real.sqrt_one]
    ring

/-! ## 4. 特征值梯度：`Φ` 有界、`L_r` 在零特征值处无下界 -/

/-- `Φ` 沿单坐标 `λ_i = t`（其余固定）的一维函数：`S(t)=S0+t`、`Q(t)=Q0+t^2`。 -/
noncomputable def phiPath (r : ℕ) (S0 Q0 t : ℝ) : ℝ :=
  1 - (S0 + t) ^ 2 / ((r : ℝ) * (Q0 + t ^ 2))

lemma hasDerivAt_phiPath (hr : 0 < r) (S0 Q0 t : ℝ) (hQ : Q0 + t ^ 2 ≠ 0) :
    HasDerivAt (fun s => phiPath r S0 Q0 s)
      (-(2 * (S0 + t) / ((r : ℝ) * (Q0 + t ^ 2))) *
        (1 - (S0 + t) * t / (Q0 + t ^ 2))) t := by
  unfold phiPath
  have hrne : (r : ℝ) ≠ 0 := by positivity
  have hnum : HasDerivAt (fun s : ℝ => (S0 + s) ^ 2) (2 * (S0 + t)) t := by
    have h1 : HasDerivAt (fun s : ℝ => S0 + s) 1 t := by
      simpa using (hasDerivAt_id t).const_add S0
    have h2 : HasDerivAt (fun s : ℝ => (S0 + s) * (S0 + s)) (1 * (S0 + t) + (S0 + t) * 1) t :=
      h1.mul h1
    have h3 : (1 * (S0 + t) + (S0 + t) * 1) = 2 * (S0 + t) := by ring
    rw [h3] at h2
    simpa [pow_two] using h2
  have hden : HasDerivAt (fun s : ℝ => (r : ℝ) * (Q0 + s ^ 2)) ((r : ℝ) * (2 * t)) t := by
    have h1 : HasDerivAt (fun s : ℝ => s * s) (1 * t + t * 1) t :=
      (hasDerivAt_id t).mul (hasDerivAt_id t)
    have h2 : HasDerivAt (fun s : ℝ => s ^ 2) (2 * t) t := by
      have h3 : (1 * t + t * 1) = 2 * t := by ring
      rw [h3] at h1
      simpa [pow_two] using h1
    have h3 : HasDerivAt (fun s : ℝ => Q0 + s ^ 2) (2 * t) t := by
      simpa using h2.const_add Q0
    exact h3.const_mul (r : ℝ)
  have hquot : HasDerivAt (fun s : ℝ => (S0 + s) ^ 2 / ((r : ℝ) * (Q0 + s ^ 2)))
      ((2 * (S0 + t) * ((r : ℝ) * (Q0 + t ^ 2))
        - (S0 + t) ^ 2 * ((r : ℝ) * (2 * t)))
        / (((r : ℝ) * (Q0 + t ^ 2)) ^ 2)) t :=
    hnum.div hden (mul_ne_zero hrne hQ)
  have hphi := hquot.const_sub 1
  convert hphi using 1
  field_simp [hrne, hQ]

lemma phi_grad_bounded (hr : 0 < r) (x : Fin r → ℝ) (hx : ∀ i, 0 ≤ x i)
    (hQ : 0 < frobSq x) (i : Fin r) :
    |-(2 * trSum x / ((r : ℝ) * frobSq x)) *
        (1 - trSum x * x i / frobSq x)| ≤ 2 * trSum x / frobSq x := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hSnonneg : 0 ≤ trSum x := by
    unfold trSum
    exact Finset.sum_nonneg (fun j _ => hx j)
  have hxi_le_S : x i ≤ trSum x := by
    unfold trSum
    exact Finset.single_le_sum (fun j _ => hx j) (Finset.mem_univ i)
  have hpr_le : (trSum x) ^ 2 / frobSq x ≤ (r : ℝ) := pr_le_rank hr x hQ
  have hz_nonneg : 0 ≤ trSum x * x i / frobSq x := by
    have hnum : 0 ≤ trSum x * x i := mul_nonneg hSnonneg (hx i)
    exact div_nonneg hnum (le_of_lt hQ)
  have hz_le : trSum x * x i / frobSq x ≤ (r : ℝ) := by
    have h1 : trSum x * x i ≤ (trSum x) ^ 2 := by
      have hS := hSnonneg
      nlinarith [mul_le_mul_of_nonneg_left hxi_le_S hS]
    have h2 : trSum x * x i / frobSq x ≤ (trSum x) ^ 2 / frobSq x := by
      exact div_le_div_of_nonneg_right h1 (le_of_lt hQ)
    exact h2.trans hpr_le
  have hfac_nonneg : 0 ≤ 2 * trSum x / ((r : ℝ) * frobSq x) := by positivity
  have hr1 : (1 : ℝ) ≤ (r : ℝ) := by exact_mod_cast hr
  have hinner : |1 - trSum x * x i / frobSq x| ≤ (r : ℝ) := by
    rw [abs_le]
    constructor <;> nlinarith
  rw [abs_mul, abs_neg, abs_of_nonneg hfac_nonneg]
  have hmul := mul_le_mul_of_nonneg_left hinner hfac_nonneg
  have hrne : (r : ℝ) ≠ 0 := by positivity
  have hQne : frobSq x ≠ 0 := ne_of_gt hQ
  have heq : 2 * trSum x / ((r : ℝ) * frobSq x) * (r : ℝ) = 2 * trSum x / frobSq x := by
    field_simp [hrne, hQne]
  simpa [heq] using hmul

/-- 一维 `L_r` 坐标函数。 -/
noncomputable def lrCoord (r : ℕ) (t : ℝ) : ℝ :=
  (1 / (r : ℝ)) * (Real.sqrt t - 1) ^ 2

lemma hasDerivAt_lrCoord (hr : 0 < r) (t : ℝ) (ht : 0 < t) :
    HasDerivAt (fun s : ℝ => lrCoord r s)
      ((1 / (r : ℝ)) * (1 - 1 / Real.sqrt t)) t := by
  unfold lrCoord
  have hsqrt : HasDerivAt Real.sqrt (1 / (2 * Real.sqrt t)) t := by
    simpa using Real.hasDerivAt_sqrt (ne_of_gt ht)
  have hsq : HasDerivAt (fun s : ℝ => (Real.sqrt s - 1) ^ 2)
      (2 * (Real.sqrt t - 1) * (1 / (2 * Real.sqrt t))) t := by
    have h1 : HasDerivAt (fun s : ℝ => Real.sqrt s - 1) (1 / (2 * Real.sqrt t)) t := by
      simpa using hsqrt.sub_const 1
    have h2 : HasDerivAt (fun s : ℝ => (Real.sqrt s - 1) * (Real.sqrt s - 1))
        ((1 / (2 * Real.sqrt t)) * (Real.sqrt t - 1)
          + (Real.sqrt t - 1) * (1 / (2 * Real.sqrt t))) t := h1.mul h1
    have h3 : ((1 / (2 * Real.sqrt t)) * (Real.sqrt t - 1)
          + (Real.sqrt t - 1) * (1 / (2 * Real.sqrt t)))
        = 2 * (Real.sqrt t - 1) * (1 / (2 * Real.sqrt t)) := by ring
    rw [h3] at h2
    simpa [pow_two] using h2
  have h := hsq.const_mul (1 / (r : ℝ))
  convert h using 1
  have hst : Real.sqrt t ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr ht)
  field_simp [hst]

/-- `L_r` 的特征值梯度在 `x_i → 0+` 无下界：对任意 `M>0` 有显式 witness。 -/
lemma lr_deriv_unbounded (hr : 0 < r) (M : ℝ) (hM : 0 < M) :
    ∃ t : ℝ, 0 < t ∧
      (1 / (r : ℝ)) * (1 - 1 / Real.sqrt t) < -M ∧
      HasDerivAt (fun s : ℝ => lrCoord r s)
        ((1 / (r : ℝ)) * (1 - 1 / Real.sqrt t)) t := by
  let D : ℝ := 2 + (r : ℝ) * M
  have hD : 0 < D := by positivity
  let t : ℝ := (1 / D) ^ 2
  have ht : 0 < t := by positivity
  have hsqrt : Real.sqrt t = 1 / D := by
    unfold t
    rw [Real.sqrt_sq_eq_abs]
    rw [abs_of_nonneg (by positivity)]
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  refine ⟨t, ht, ?_, hasDerivAt_lrCoord hr t ht⟩
  rw [hsqrt]
  have hDne : D ≠ 0 := ne_of_gt hD
  have hrne : (r : ℝ) ≠ 0 := ne_of_gt hrpos
  have hval : (1 / (r : ℝ)) * (1 - 1 / (1 / D)) = -(M + 1 / (r : ℝ)) := by
    field_simp [hDne, hrne]
    unfold D
    ring
  rw [hval]
  have : 0 < 1 / (r : ℝ) := by positivity
  linarith

/-! ## 5. 固定迹下的 Robin Hood 转移严格增加 `PR` -/

lemma pr_robin_hood_two (a b ε : ℝ) (ha : 0 ≤ b) (hb : b < a)
    (hε0 : 0 < ε) (hε : ε < a - b) :
    let x : Fin 2 → ℝ := fun i => if i = 0 then a else b
    let x' : Fin 2 → ℝ := fun i => if i = 0 then a - ε else b + ε
    (trSum x') = trSum x ∧ frobSq x' < frobSq x ∧ pr x < pr x' := by
  intro x x'
  have hS : trSum x' = trSum x := by
    simp [trSum, x, x', Fin.sum_univ_two]
  have hQ' : frobSq x' = (a - ε) ^ 2 + (b + ε) ^ 2 := by
    simp [frobSq, x', Fin.sum_univ_two]
  have hQ : frobSq x = a ^ 2 + b ^ 2 := by
    simp [frobSq, x, Fin.sum_univ_two]
  have hQlt : frobSq x' < frobSq x := by
    rw [hQ', hQ]
    nlinarith [mul_pos hε0 (sub_pos.mpr hε)]
  have hSpos : 0 < trSum x := by
    simp [trSum, x, Fin.sum_univ_two]
    linarith
  have hapos : 0 < a := by linarith
  have hQpos : 0 < frobSq x := by
    rw [hQ]
    positivity
  have hQ'pos : 0 < frobSq x' := by
    rw [hQ']
    have h1 : 0 ≤ a - ε := by linarith
    have h2 : 0 ≤ b + ε := by linarith
    positivity
  have hpr : pr x < pr x' := by
    unfold pr
    rw [hS]
    have hsq : 0 < (trSum x) ^ 2 := by positivity
    rw [div_lt_div_iff₀ hQpos hQ'pos]
    nlinarith
  exact ⟨hS, hQlt, hpr⟩

/-! ## 5. 迹锚定形状势 `Ψ = r² (Φ + (S/τ - 1)²)` -/

/-- 参考迹 `τ > 0` 的锚定形状势：形状项 `Φ` 加相对迹偏移平方。 -/
noncomputable def anchoredPhi (τ : ℝ) (x : Fin r → ℝ) : ℝ :=
  (r : ℝ) ^ 2 * (phi x + (trSum x / τ - 1) ^ 2)

lemma anchoredPhi_nonneg (hr : 0 < r) (hτ : 0 < τ) (x : Fin r → ℝ)
    (hQ : 0 < frobSq x) : 0 ≤ anchoredPhi τ x := by
  unfold anchoredPhi
  have hphi := phi_nonneg hr x hQ
  have hanchor : 0 ≤ (trSum x / τ - 1) ^ 2 := sq_nonneg _
  exact mul_nonneg (sq_nonneg _) (add_nonneg hphi hanchor)

lemma anchoredPhi_eq_zero_iff (hr : 0 < r) (hτ : 0 < τ) (x : Fin r → ℝ)
    (hQ : 0 < frobSq x) :
    anchoredPhi τ x = 0 ↔ trSum x = τ ∧ ∀ i j : Fin r, x i = x j := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hr2pos : 0 < (r : ℝ) ^ 2 := pow_pos hrpos 2
  have hphi_nn := phi_nonneg hr x hQ
  have hanchor_nn : 0 ≤ (trSum x / τ - 1) ^ 2 := sq_nonneg _
  constructor
  · intro h
    unfold anchoredPhi at h
    have hsum : phi x + (trSum x / τ - 1) ^ 2 = 0 := by
      exact (mul_eq_zero.mp h).resolve_left (ne_of_gt hr2pos)
    have hphi0 : phi x = 0 := by linarith
    have hanchor0 : (trSum x / τ - 1) ^ 2 = 0 := by linarith
    have h1 : trSum x / τ - 1 = 0 :=
      pow_eq_zero_iff (n := 2) (by norm_num) |>.mp hanchor0
    have h2 : trSum x / τ = 1 := by linarith
    have htr : trSum x = τ := (div_eq_one_iff_eq (ne_of_gt hτ)).mp h2
    exact ⟨htr, (phi_eq_zero_iff hr x hQ).mp hphi0⟩
  · intro h
    obtain ⟨htr, heq⟩ := h
    unfold anchoredPhi
    have hphi0 : phi x = 0 := (phi_eq_zero_iff hr x hQ).mpr heq
    have hanchor0 : (trSum x / τ - 1) ^ 2 = 0 := by
      rw [htr]
      have h1 : τ / τ = 1 := div_self (ne_of_gt hτ)
      rw [h1]
      ring
    rw [hphi0, hanchor0]
    ring

lemma anchoredPhi_scale_ge (hr : 0 < r) (hτ : 0 < τ) (x : Fin r → ℝ)
    (c : ℝ) (hc : 0 < c) :
    (r : ℝ) ^ 2 * phi x ≤ anchoredPhi τ (fun i => c * x i) := by
  unfold anchoredPhi
  rw [phi_scale_invariant hr x hc]
  have hanchor : 0 ≤ (trSum (fun i => c * x i) / τ - 1) ^ 2 := sq_nonneg _
  have hr2nn : 0 ≤ (r : ℝ) ^ 2 := sq_nonneg _
  nlinarith [mul_nonneg hr2nn hanchor]

lemma anchoredPhi_scale_eq_iff (hr : 0 < r) (hτ : 0 < τ) (x : Fin r → ℝ)
    (c : ℝ) (hc : 0 < c) :
    anchoredPhi τ (fun i => c * x i) = (r : ℝ) ^ 2 * phi x ↔ c * trSum x = τ := by
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hr2pos : 0 < (r : ℝ) ^ 2 := pow_pos hrpos 2
  unfold anchoredPhi
  rw [phi_scale_invariant hr x hc]
  constructor
  · intro h
    have hsq : (trSum (fun i => c * x i) / τ - 1) ^ 2 = 0 := by
      have h1 : (r : ℝ) ^ 2 * (trSum (fun i => c * x i) / τ - 1) ^ 2 = 0 := by
        nlinarith
      exact (mul_eq_zero.mp h1).resolve_left (ne_of_gt hr2pos)
    have h2 : trSum (fun i => c * x i) / τ - 1 = 0 :=
      pow_eq_zero_iff (n := 2) (by norm_num) |>.mp hsq
    have htr : trSum (fun i => c * x i) = c * trSum x := by
      simp [trSum, Finset.mul_sum]
    rw [htr] at h2
    have h3 : c * trSum x / τ = 1 := by linarith
    exact (div_eq_one_iff_eq (ne_of_gt hτ)).mp h3
  · intro h
    have htr : trSum (fun i => c * x i) = c * trSum x := by
      simp [trSum, Finset.mul_sum]
    have hsq : (trSum (fun i => c * x i) / τ - 1) ^ 2 = 0 := by
      rw [htr, h]
      have h1 : τ / τ = 1 := div_self (ne_of_gt hτ)
      rw [h1]
      ring
    rw [hsq]
    ring

end ParticipationRatioShape
