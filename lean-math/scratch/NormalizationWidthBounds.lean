import Mathlib

/-!
# §2.2.324 第 6 节：Transformer 宽度下限的 Lean 4 定理草稿（已验证）

本文件对应 `math/dev.md §2.2.324` 第 6 节：
* 所有代数/结构定理均已给出完整 Lean 证明，无占位证明或新公理；
* 已通过 `lake env lean scratch/NormalizationWidthBounds.lean` 编译验证；
* 论文（Ni et al., ICLR 2027, arXiv:2610.21527v2）的浅层逼近宽度下界
  仍属于外部定理，在文件末尾以注释保留接口与待形式化清单，不引入公理；
* 本文件位于 `scratch/`，不导入 `LeanMath.lean`，不参与根 `lake build`。
-/

noncomputable section
open scoped BigOperators

namespace NormalizationWidthBoundsDraft

variable {d : ℕ}

def mean (x : Fin d → ℝ) : ℝ :=
  if _ : d = 0 then 0 else (∑ i, x i) / (d : ℝ)

def center (x : Fin d → ℝ) : Fin d → ℝ := fun i => x i - mean x

def rms (x : Fin d → ℝ) : ℝ :=
  if _ : d = 0 then 0 else Real.sqrt ((∑ i, x i ^ 2) / (d : ℝ))

def rmsNorm (x : Fin d → ℝ) : Fin d → ℝ := fun i => x i / rms x
def layerNorm (x : Fin d → ℝ) : Fin d → ℝ := rmsNorm (center x)

def shiftedRelu (c : ℝ) : ℝ → ℝ := fun t => max (t - c) 0

lemma layerNorm_eq_rmsNorm_center (x : Fin d → ℝ) :
    layerNorm x = rmsNorm (center x) := rfl

lemma mean_apply (hd : d ≠ 0) (x : Fin d → ℝ) :
    mean x = (∑ i, x i) / (d : ℝ) := by
  simp [mean, hd]

lemma center_apply (hd : d ≠ 0) (x : Fin d → ℝ) (i : Fin d) :
    center x i = x i - (∑ j, x j) / (d : ℝ) := by
  simp [center, mean_apply hd]

lemma sum_center_eq_zero (hd : d ≠ 0) (x : Fin d → ℝ) :
    (∑ i, center x i) = 0 := by
  have hdR : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd
  calc
    (∑ i, center x i) = ∑ i, (x i - (∑ j, x j) / (d : ℝ)) := by
      simp [center_apply hd]
    _ = (∑ i, x i) - ∑ _i : Fin d, ((∑ j, x j) / (d : ℝ)) := by
      rw [Finset.sum_sub_distrib]
    _ = (∑ i, x i) - (d : ℝ) * ((∑ j, x j) / (d : ℝ)) := by
      congr 1
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
      simp [nsmul_eq_mul]
    _ = (∑ i, x i) - (∑ j, x j) := by
      field_simp [hdR]
    _ = 0 := by ring

lemma center_idempotent (hd : d ≠ 0) (x : Fin d → ℝ) :
    center (center x) = center x := by
  funext i
  have hsum := sum_center_eq_zero hd x
  have hmean : mean (center x) = 0 := by
    simp [mean, hd, hsum]
  simp [center, hmean]

lemma mean_add_const (hd : d ≠ 0) (x : Fin d → ℝ) (c : ℝ) :
    mean (fun i => x i + c) = mean x + c := by
  have hdR : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd
  simp [mean, hd, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  field_simp [hdR]

lemma center_add_const (hd : d ≠ 0) (x : Fin d → ℝ) (c : ℝ) :
    center (fun i => x i + c) = center x := by
  funext i
  simp [center, mean_add_const hd, add_sub_add_right_eq_sub]

lemma layerNorm_mean_shift_invariant (hd : d ≠ 0) (x : Fin d → ℝ) (c : ℝ) :
    layerNorm (fun i => x i + c) = layerNorm x := by
  simp [layerNorm, center_add_const hd]

lemma rms_scale (hd : d ≠ 0) (x : Fin d → ℝ) {c : ℝ} (hc : 0 < c) :
    rms (fun i => c * x i) = c * rms x := by
  have hdR : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd
  simp [rms, hd]
  have hsum : (∑ i, (c * x i) ^ 2) = c ^ 2 * (∑ i, x i ^ 2) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hsum]
  rw [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq (le_of_lt hc)]
  ring

lemma rmsNorm_scale_invariant (hd : d ≠ 0) (x : Fin d → ℝ) {c : ℝ} (hc : 0 < c) :
    rmsNorm (fun i => c * x i) = rmsNorm x := by
  funext i
  have hc0 : c ≠ 0 := ne_of_gt hc
  have hr := rms_scale hd x hc
  by_cases h0 : rms x = 0
  · simp [rmsNorm, hr, h0]
  · simp only [rmsNorm, hr]
    field_simp [hc0, h0]

lemma rms_sq (hd : d ≠ 0) (x : Fin d → ℝ) :
    (rms x) ^ 2 = (∑ i, x i ^ 2) / (d : ℝ) := by
  have hdR : (0 : ℝ) < d := by exact_mod_cast Nat.pos_of_ne_zero hd
  have hS : 0 ≤ (∑ i, x i ^ 2) := Finset.sum_nonneg (fun i _ => sq_nonneg (x i))
  simp [rms, hd]
  rw [div_pow, Real.sq_sqrt hS, Real.sq_sqrt (le_of_lt hdR)]

lemma sum_sq_rmsNorm_le (hd : 0 < d) (x : Fin d → ℝ) :
    (∑ i, (rmsNorm x i) ^ 2) ≤ (d : ℝ) := by
  have hdne : d ≠ 0 := Nat.ne_of_gt hd
  by_cases h0 : rms x = 0
  · simp [rmsNorm, h0]
  · have hrnonneg : 0 ≤ rms x := by
      simp [rms, hdne]
      positivity
    have hrpos : 0 < rms x := lt_of_le_of_ne hrnonneg (Ne.symm h0)
    have hsum : (∑ i, (rmsNorm x i) ^ 2) = (d : ℝ) := by
      calc
        (∑ i, (rmsNorm x i) ^ 2) = ∑ i, (x i) ^ 2 / (rms x) ^ 2 := by
          apply Finset.sum_congr rfl
          intro i _
          simp only [rmsNorm]
          field_simp [ne_of_gt hrpos]
        _ = (∑ i, x i ^ 2) / (rms x) ^ 2 := by rw [Finset.sum_div]
        _ = (d : ℝ) := by
          have hdR : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hdne
          have hdpos : (0 : ℝ) < d := by exact_mod_cast hd
          have hSpos : 0 < (∑ i, x i ^ 2) := by
            have hsqpos : 0 < (rms x) ^ 2 := pow_pos hrpos 2
            rw [rms_sq hdne x] at hsqpos
            exact (div_pos_iff_of_pos_right hdpos).mp hsqpos
          rw [rms_sq hdne x]
          field_simp [hdR, ne_of_gt hSpos]
    rw [hsum]

lemma sum_rmsNorm_eq_zero (h : (∑ i, x i) = 0) :
    (∑ i, rmsNorm x i) = 0 := by
  by_cases h0 : rms x = 0
  · simp [rmsNorm, h0]
  · simp only [rmsNorm]
    rw [← Finset.sum_div, h]
    simp

lemma coord_bound_of_sum_zero
    (hd : 0 < d) (y : Fin d → ℝ)
    (hsum : (∑ i, y i) = 0)
    (hnorm : (∑ i, y i ^ 2) ≤ (d : ℝ)) (i : Fin d) :
    |y i| ≤ Real.sqrt ((d : ℝ) - 1) := by
  let s := (Finset.univ : Finset (Fin d)).erase i
  have hmem : i ∈ (Finset.univ : Finset (Fin d)) := Finset.mem_univ i
  have hcard : (s.card : ℝ) = (d : ℝ) - 1 := by
    have hcardNat : s.card = d - 1 := by
      simp [s, Finset.card_erase_of_mem hmem, Fintype.card_fin]
    rw [hcardNat, Nat.cast_sub (show 1 ≤ d from hd)]
    norm_num
  have hsum_s : (∑ j ∈ s, y j) = - y i := by
    rw [Finset.sum_erase_eq_sub (s := Finset.univ) (f := y) (a := i) hmem, hsum]
    ring
  have hsum_sq_s : (∑ j ∈ s, y j ^ 2) = (∑ j, y j ^ 2) - y i ^ 2 := by
    rw [Finset.sum_erase_eq_sub (s := Finset.univ) (f := fun j => y j ^ 2) (a := i) hmem]
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq s (fun j => y j) (fun _ : Fin d => (1 : ℝ))
  simp only [mul_one, one_pow, Finset.sum_const, nsmul_eq_mul, hcard] at hcs
  rw [hsum_s, hsum_sq_s] at hcs
  have hdR : (0 : ℝ) < d := by exact_mod_cast hd
  have hd1 : 0 ≤ (d : ℝ) - 1 := by linarith
  have hstep : y i ^ 2 ≤ ((∑ j, y j ^ 2) - y i ^ 2) * ((d : ℝ) - 1) := by
    simpa [neg_sq] using hcs
  have hS_le : (∑ j, y j ^ 2) - y i ^ 2 ≤ (d : ℝ) - y i ^ 2 := by linarith
  have hstep2 : y i ^ 2 ≤ ((d : ℝ) - y i ^ 2) * ((d : ℝ) - 1) := by
    exact le_trans hstep (mul_le_mul_of_nonneg_right hS_le hd1)
  have hfinal : y i ^ 2 ≤ (d : ℝ) - 1 := by
    nlinarith [sq_nonneg (y i), hdR, hstep2]
  calc
    |y i| = Real.sqrt (y i ^ 2) := (Real.sqrt_sq_eq_abs (y i)).symm
    _ ≤ Real.sqrt ((d : ℝ) - 1) := Real.sqrt_le_sqrt hfinal

lemma rmsNorm_coord_bound (hd : 0 < d) (x : Fin d → ℝ) (i : Fin d) :
    |rmsNorm x i| ≤ Real.sqrt (d : ℝ) := by
  have hdne : d ≠ 0 := Nat.ne_of_gt hd
  by_cases h0 : rms x = 0
  · simp [rmsNorm, h0]
  · have hrnonneg : 0 ≤ rms x := by
      simp [rms, hdne]
      positivity
    have hrpos : 0 < rms x := lt_of_le_of_ne hrnonneg (Ne.symm h0)
    have hdpos : (0 : ℝ) < d := by exact_mod_cast hd
    have hxi_le : (x i) ^ 2 ≤ (∑ j, x j ^ 2) := by
      exact Finset.single_le_sum (fun j _ => sq_nonneg (x j)) (Finset.mem_univ i)
    have hrms_sq := rms_sq hdne x
    have hfrac : (x i) ^ 2 / (rms x) ^ 2 ≤ (d : ℝ) := by
      have hdR : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hdne
      have hSpos : 0 < (∑ j, x j ^ 2) := by
        have hr2 : 0 < (rms x) ^ 2 := pow_pos hrpos 2
        rw [hrms_sq] at hr2
        exact (div_pos_iff_of_pos_right hdpos).mp hr2
      rw [hrms_sq]
      field_simp [hdR, ne_of_gt hSpos]
      nlinarith [hxi_le, hdpos]
    have hsq : (rmsNorm x i) ^ 2 ≤ (d : ℝ) := by
      simp only [rmsNorm]
      rw [div_pow]
      exact hfrac
    calc
      |rmsNorm x i| = Real.sqrt ((rmsNorm x i) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
      _ ≤ Real.sqrt (d : ℝ) := Real.sqrt_le_sqrt hsq

lemma layerNorm_coord_bound (hd : 0 < d) (x : Fin d → ℝ) (i : Fin d) :
    |layerNorm x i| ≤ Real.sqrt ((d : ℝ) - 1) := by
  have hdne : d ≠ 0 := Nat.ne_of_gt hd
  apply coord_bound_of_sum_zero hd (layerNorm x)
  · exact sum_rmsNorm_eq_zero (sum_center_eq_zero hdne x)
  · exact sum_sq_rmsNorm_le hd (center x)

lemma sum_sq_mulVec_orthogonal
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Q.transpose * Q = 1) (x : Fin d → ℝ) :
    (∑ i, (Q.mulVec x i) ^ 2) = ∑ i, x i ^ 2 := by
  have hdot : (∑ i, (Q.mulVec x i) ^ 2) = (Q.mulVec x) ⬝ᵥ (Q.mulVec x) := by
    simp [dotProduct, sq]
  rw [hdot]
  calc
    (Q.mulVec x) ⬝ᵥ (Q.mulVec x) = Matrix.vecMul (Q.mulVec x) Q ⬝ᵥ x := by
      rw [Matrix.dotProduct_mulVec]
    _ = (Q.transpose.mulVec (Q.mulVec x)) ⬝ᵥ x := by
      rw [← Matrix.mulVec_transpose]
    _ = ((Q.transpose * Q).mulVec x) ⬝ᵥ x := by
      rw [Matrix.mulVec_mulVec]
    _ = ((1 : Matrix (Fin d) (Fin d) ℝ).mulVec x) ⬝ᵥ x := by rw [hQ]
    _ = x ⬝ᵥ x := by rw [Matrix.one_mulVec]
    _ = ∑ i, x i ^ 2 := by simp [dotProduct, sq]

lemma rmsNorm_orthogonal_covariant
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Q.transpose * Q = 1) (x : Fin d → ℝ) :
    rmsNorm (Q.mulVec x) = Q.mulVec (rmsNorm x) := by
  by_cases hd0 : d = 0
  · subst d
    funext i
    exact Fin.elim0 i
  · funext i
    have hsum := sum_sq_mulVec_orthogonal Q hQ x
    have hrms_eq : rms (Q.mulVec x) = rms x := by
      have h1 := rms_sq hd0 (Q.mulVec x)
      have h2 := rms_sq hd0 x
      rw [hsum] at h1
      have hn1 : 0 ≤ rms (Q.mulVec x) := by
        simp [rms, hd0]
        positivity
      have hn2 : 0 ≤ rms x := by
        simp [rms, hd0]
        positivity
      nlinarith [h1, h2, hn1, hn2]
    simp [Matrix.mulVec, rmsNorm, hrms_eq, dotProduct, Finset.sum_div, mul_div_assoc]

lemma layerNorm_not_covariant_2d :
    ∃ (Q : Matrix (Fin 2) (Fin 2) ℝ) (x : Fin 2 → ℝ),
      Q.transpose * Q = 1 ∧ layerNorm (Q.mulVec x) ≠ Q.mulVec (layerNorm x) := by
  let Q : Matrix (Fin 2) (Fin 2) ℝ :=
    Matrix.of (fun i j : Fin 2 => if (i, j) = (0, 1) then -1
      else if (i, j) = (1, 0) then 1 else 0)
  let x : Fin 2 → ℝ := fun i => if i = 0 then 1 else 0
  refine ⟨Q, x, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Q, Function.swap, Matrix.mul_apply]
  · intro h
    have h0 := congrFun h 0
    norm_num [Q, x, layerNorm, rmsNorm, rms, center, mean, Matrix.mulVec,
      Matrix.mul_apply, dotProduct] at h0

lemma residual_width_lb_rms (N r d : ℕ) (hr : 0 < r) (hm : N + 1 ≤ r * d) :
    (N + 1 + r - 1) / r ≤ d := by
  rw [Nat.div_le_iff_le_mul hr]
  have hm' : N + 1 ≤ d * r := by rwa [Nat.mul_comm] at hm
  omega

lemma residual_width_lb_ln (N r d : ℕ) (hr : 0 < r) (hm : N + 2 ≤ r * d) :
    (N + 2 + r - 1) / r ≤ d := by
  rw [Nat.div_le_iff_le_mul hr]
  have hm' : N + 2 ≤ d * r := by rwa [Nat.mul_comm] at hm
  omega

lemma ln_minus_rms_residual_gap (N r : ℕ) (hr : 0 < r) :
    ((N + 2 + r - 1) / r : ℕ) - (N + 1 + r - 1) / r =
      if (N + 1) % r = 0 then 1 else 0 := by
  set a := N + 1
  have hLN : (a + 1 + r - 1) / r = a / r + 1 := by
    have h : a + 1 + r - 1 = a + r := by omega
    rw [h, Nat.add_div_right _ hr]
  have hRMS : (a + r - 1) / r =
      a / r + (if a % r = 0 then 0 else 1) := by
    let q := a / r
    let m := a % r
    have hdecomp : a = r * q + m := by
      have := Nat.div_add_mod a r
      dsimp [q, m]
      omega
    have hm_lt : m < r := Nat.mod_lt a hr
    by_cases h0 : m = 0
    · have hdiv : (a + r - 1) / r = q := by
        refine Nat.div_eq_of_lt_le (k := q) (n := r) (m := a + r - 1) ?_ ?_
        · rw [hdecomp, h0, Nat.mul_comm q r]
          omega
        · rw [hdecomp, h0, Nat.add_mul, Nat.mul_comm q r]
          omega
      have hmod0 : a % r = 0 := by simpa [m] using h0
      rw [hdiv, hmod0]
      simp [q]
    · have hm_pos : 1 ≤ m := Nat.succ_le_of_lt (Nat.pos_of_ne_zero h0)
      have hdiv : (a + r - 1) / r = q + 1 := by
        refine Nat.div_eq_of_lt_le (k := q + 1) (n := r) (m := a + r - 1) ?_ ?_
        · rw [hdecomp, Nat.add_mul, Nat.mul_comm q r]
          omega
        · rw [hdecomp, Nat.add_mul, Nat.add_mul, Nat.mul_comm q r]
          omega
      have hmodne : a % r ≠ 0 := by simpa [m] using h0
      rw [hdiv]
      simp [hmodne, q]
  rw [show N + 2 + r - 1 = a + 1 + r - 1 by omega, hLN,
    show N + 1 + r - 1 = a + r - 1 by omega, hRMS]
  by_cases h0 : a % r = 0
  · simp [h0]
  · simp [h0]

def sumLin (d : ℕ) : (Fin d → ℝ) →ₗ[ℝ] ℝ where
  toFun x := ∑ i, x i
  map_add' x y := by simp [Finset.sum_add_distrib]
  map_smul' c x := by simp [Finset.mul_sum]

lemma sumLin_surjective (hd : 0 < d) : Function.Surjective (sumLin d) := by
  intro c
  let i0 : Fin d := ⟨0, hd⟩
  refine ⟨fun i => if i = i0 then c else 0, ?_⟩
  simp [sumLin, i0]

lemma finrank_ker_sumLin (hd : 0 < d) :
    Module.finrank ℝ (LinearMap.ker (sumLin d)) = d - 1 := by
  have hrank := LinearMap.finrank_range_add_finrank_ker (sumLin d)
  have hrange : Module.finrank ℝ (LinearMap.range (sumLin d)) = 1 := by
    rw [LinearMap.range_eq_top.mpr (sumLin_surjective hd)]
    rw [finrank_top, Module.finrank_self]
  have hV : Module.finrank ℝ (Fin d → ℝ) = d := by
    rw [Module.finrank_fintype_fun_eq_card]
    simp
  rw [hrange, hV] at hrank
  omega

def preLnBlock (h : (Fin d → ℝ) → (Fin d → ℝ)) (x : Fin d → ℝ) : Fin d → ℝ :=
  fun i => x i + h (center x) i

lemma preLn_ln_block_mean_shift_equivariant
    (hd : d ≠ 0) (h : (Fin d → ℝ) → (Fin d → ℝ))
    (x : Fin d → ℝ) (c : ℝ) :
    preLnBlock h (fun i => x i + c) = fun i => preLnBlock h x i + c := by
  funext i
  simp [preLnBlock, center_add_const hd]
  ring

lemma preLn_ln_output_mean_shift_invariant
    (hd : d ≠ 0) (h : (Fin d → ℝ) → (Fin d → ℝ)) (x : Fin d → ℝ) (c : ℝ) :
    layerNorm (preLnBlock h (fun i => x i + c)) = layerNorm (preLnBlock h x) := by
  calc
    layerNorm (preLnBlock h (fun i => x i + c))
        = layerNorm (fun i => preLnBlock h x i + c) := by
            rw [preLn_ln_block_mean_shift_equivariant hd h x c]
    _ = layerNorm (preLnBlock h x) :=
          layerNorm_mean_shift_invariant hd (preLnBlock h x) c

def preLnRmsBlock (h : (Fin d → ℝ) → (Fin d → ℝ)) (x : Fin d → ℝ) : Fin d → ℝ :=
  fun i => x i + h (rmsNorm x) i

lemma preLn_rms_radial_linear
    (hd : d ≠ 0) (h : (Fin d → ℝ) → (Fin d → ℝ))
    (u : Fin d → ℝ) (r : ℝ) (hr : 0 < r) :
    preLnRmsBlock h (fun i => r * u i) =
      fun i => r * u i + h (rmsNorm u) i := by
  funext i
  simp only [preLnRmsBlock]
  rw [rmsNorm_scale_invariant hd u hr]

lemma post_ln_rank_bound
    (L : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ))
    (hL : ∀ x, (∑ i, L x i) = 0) :
    Module.finrank ℝ (LinearMap.range L) ≤ d - 1 := by
  by_cases hd : d = 0
  · subst d
    have hLzero : L = 0 := by
      apply LinearMap.ext
      intro x
      funext i
      exact Fin.elim0 i
    rw [hLzero]
    simp
  · have hle : LinearMap.range L ≤ LinearMap.ker (sumLin d) := by
      intro y hy
      rcases hy with ⟨x, rfl⟩
      rw [LinearMap.mem_ker]
      exact hL x
    have hmono := Submodule.finrank_mono hle
    rwa [finrank_ker_sumLin (Nat.pos_of_ne_zero hd)] at hmono

lemma post_ln_width_lb {D : ℕ} (hd : 0 < d)
    (L : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ))
    (hL : ∀ x, (∑ i, L x i) = 0)
    (hD : D ≤ Module.finrank ℝ (LinearMap.range L)) :
    D + 1 ≤ d := by
  have h := post_ln_rank_bound L hL
  omega

lemma center_matrix_rank (hd : 0 < d) :
    let P : Matrix (Fin d) (Fin d) ℝ :=
      Matrix.of (fun i j => if i = j then 1 - (d : ℝ)⁻¹ else -(d : ℝ)⁻¹)
    P.rank = d - 1 := by
  intro P
  have hdne : d ≠ 0 := Nat.ne_of_gt hd
  have hdR : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hdne
  have hrow (i : Fin d) : P.row i = fun j => (if i = j then (1 : ℝ) else 0) - (d : ℝ)⁻¹ := by
    funext j
    by_cases hij : i = j <;> simp [P, hij]
  have hsum_row (i : Fin d) : (∑ j, P i j) = 0 := by
    have h : ∀ j, P i j = (if i = j then (1 : ℝ) else 0) - (d : ℝ)⁻¹ := by
      intro j
      by_cases hij : i = j <;> simp [P, hij]
    calc
      (∑ j, P i j) = ∑ j, ((if i = j then (1 : ℝ) else 0) - (d : ℝ)⁻¹) := by
        apply Finset.sum_congr rfl
        intro j _
        exact h j
      _ = (∑ j, if i = j then (1 : ℝ) else 0) - ∑ _j : Fin d, (d : ℝ)⁻¹ := by
        rw [Finset.sum_sub_distrib]
      _ = 1 - (d : ℝ) * (d : ℝ)⁻¹ := by
        congr 1
        · simp
        · rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
          simp [nsmul_eq_mul]
      _ = 0 := by
        field_simp [hdR]
        ring
  have hle1 : Submodule.span ℝ (Set.range P.row) ≤ LinearMap.ker (sumLin d) := by
    rw [Submodule.span_le]
    rintro _ ⟨i, rfl⟩
    change (sumLin d) (P.row i) = 0
    simpa [sumLin] using hsum_row i
  have hle2 : LinearMap.ker (sumLin d) ≤ Submodule.span ℝ (Set.range P.row) := by
    intro x hx
    rw [LinearMap.mem_ker] at hx
    have hxsum : (∑ i, x i) = 0 := by simpa [sumLin] using hx
    rw [Submodule.mem_span_range_iff_exists_fun ℝ]
    refine ⟨x, ?_⟩
    funext j
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Matrix.row_apply]
    have hcol (i : Fin d) : P i j = (if i = j then (1 : ℝ) else 0) - (d : ℝ)⁻¹ := by
      by_cases hij : i = j <;> simp [P, hij]
    calc
      (∑ i, x i * P i j)
          = ∑ i, x i * ((if i = j then (1 : ℝ) else 0) - (d : ℝ)⁻¹) := by
            apply Finset.sum_congr rfl
            intro i _
            rw [hcol i]
      _ = ∑ i, x i * (if i = j then (1 : ℝ) else 0) -
            ∑ i, x i * (d : ℝ)⁻¹ := by
            rw [← Finset.sum_sub_distrib]
            apply Finset.sum_congr rfl
            intro i _
            ring
      _ = x j - (∑ i, x i) * (d : ℝ)⁻¹ := by
            congr 1
            · simp
            · rw [← Finset.sum_mul]
      _ = x j := by
            rw [hxsum]
            simp
  have hspan : Submodule.span ℝ (Set.range P.row) = LinearMap.ker (sumLin d) :=
    le_antisymm hle1 hle2
  rw [Matrix.rank_eq_finrank_span_row P, hspan]
  exact finrank_ker_sumLin hd

lemma rank_center_drop_le_one (hd : 0 < d) (X : Matrix (Fin d) (Fin d) ℝ) :
    let P : Matrix (Fin d) (Fin d) ℝ :=
      Matrix.of (fun i j => if i = j then 1 - (d : ℝ)⁻¹ else -(d : ℝ)⁻¹)
    (X * P).rank + 1 ≥ X.rank := by
  intro P
  have hrank := Matrix.rank_mul_ge X P
  have hP := center_matrix_rank hd
  dsimp only at hP
  rw [hP, Fintype.card_fin] at hrank
  omega

lemma shiftedRelu_zero_of_coord_bound
    {m : ℕ} {c : ℝ} {z : Fin m → ℝ}
    (hz : ∀ i, |z i| ≤ c) (i : Fin m) :
    shiftedRelu c (z i) = 0 := by
  have hle : z i ≤ c := (abs_le.mp (hz i)).2
  have hsub : z i - c ≤ 0 := sub_nonpos.mpr hle
  simp [shiftedRelu, max_eq_right hsub]

lemma rms_pn_constant_of_sqrt_le
    {m : ℕ} {c : ℝ} (hc : Real.sqrt (m : ℝ) ≤ c)
    (z : Fin m → ℝ) (hz : ∀ i, |z i| ≤ Real.sqrt (m : ℝ)) :
    (fun i => shiftedRelu c (z i)) = fun _ => 0 := by
  funext i
  exact shiftedRelu_zero_of_coord_bound (fun j => le_trans (hz j) hc) i

lemma ln_pn_constant_of_sqrt_le
    {m : ℕ} {c : ℝ} (hc : Real.sqrt ((m : ℝ) - 1) ≤ c)
    (z : Fin m → ℝ) (hz : ∀ i, |z i| ≤ Real.sqrt ((m : ℝ) - 1)) :
    (fun i => shiftedRelu c (z i)) = fun _ => 0 := by
  funext i
  exact shiftedRelu_zero_of_coord_bound (fun j => le_trans (hz j) hc) i

lemma threshold_width_lb_rms (N c m : ℕ)
    (h : max (N + 1) (c ^ 2 + 1) ≤ m) :
    c ^ 2 + 1 ≤ m :=
  le_trans (le_max_right _ _) h

lemma threshold_width_lb_ln (N c m : ℕ)
    (h : max (N + 2) (c ^ 2 + 2) ≤ m) :
    c ^ 2 + 2 ≤ m :=
  le_trans (le_max_right _ _) h

/-!
## 论文外部宽度定理（待独立复核/Lean 化）

以下命题来自 Ni et al., ICLR 2027, arXiv:2610.21527v2；完整 Lean 化需要先定义
单隐层 MLP 类、AN/PN 归一化网络类、紧集一致误差与 `Continuous`/`StrictMonoOn`。
本草稿不把它们写成公理或假定理，只保留接口清单：

* Prop 7.1：恒等激活下 RMSNorm 宽度 `d ≤ N` 误差 ≥ 1/2；LN 宽度 `d ≤ N + 1` 同样。
* Prop 7.2：固定连续非常数激活的 AN 下界：RMS 需 `N + 1`，LN 需 `N + 2`。
* Prop 7.3：固定激活在非退化区间严格单调时的 PN 下界：RMS 需 `N + 1`，LN 需 `N + 2`。
* Prop 7.4：深度扩展逐模块保持对应宽度下界（误差常数随深度增长）。
* Thm 4.1/6.1、Thm 5.1/5.3/5.4、Prop 6.2：对应的上界与误差率。
-/

end NormalizationWidthBoundsDraft

