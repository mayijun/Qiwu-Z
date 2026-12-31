import Mathlib
import LeanMath.Reasoning.DecoderSourceQueryReadBounded
import LeanMath.InfoTheory.BoundedLinearSource

/-!
# §2.2.340 QCSR-VRA：值残差语义对齐 logits

异于 §2.2.339 只放大聚合残差幅度，本机制把每个源 token 的中心化 V 残差方向
归一化后作为 query 对齐分数加入 attention logits；默认 gain γ=0 逐位旧路径。
本文件证明有限维实算术核心界与恒等式（不改真实训练收益断言）。
-/

namespace DecoderSourceQueryReadValueResidualAlignment

open Finset BigOperators
open LinearSourceGain BoundedLinearSource
open DecoderSourceQueryReadBounded

noncomputable section

/-- 有效源值 token 的逐坐标均值 `v̄`。 -/
def tokenMeanVec {n m : ℕ} (v : Fin m → Fin n → ℝ) (k : Fin n) : ℝ :=
  (∑ i : Fin m, v i k) / (m : ℝ)

/-- 中心化 V 残差 `δv_j=v_j-v̄`。 -/
def centeredValue {n m : ℕ} (v : Fin m → Fin n → ℝ) (i : Fin m)
    (k : Fin n) : ℝ :=
  v i k - tokenMeanVec v k

/-- 平滑死区门 `clip((RMS(δv)-ε)/ε,0,1)`。 -/
def deadZoneGate {n : ℕ} (dv : Fin n → ℝ) (eps : ℝ) : ℝ :=
  max 0 (min 1 ((rms dv - eps) / eps))

/-- 向量 L2 范数平方。 -/
def l2Sq {n : ℕ} (x : Fin n → ℝ) : ℝ := ∑ k : Fin n, (x k) ^ 2

/-- 向量 L2 范数。 -/
def l2Norm {n : ℕ} (x : Fin n → ℝ) : ℝ := Real.sqrt (l2Sq x)

/-- 死区门 + L2 单位化的残差方向（≤1 范数，零残差为 0）。 -/
def residualDir {n : ℕ} (dv : Fin n → ℝ) (eps : ℝ) : Fin n → ℝ :=
  fun k => (deadZoneGate dv eps / max (l2Norm dv) eps) * dv k

/-- query 与残差方向的对齐分数 `c_j = <q̂, δu_j>`。 -/
def alignmentScore {n : ℕ} (qhat dv : Fin n → ℝ) (eps : ℝ) : ℝ :=
  ∑ k : Fin n, qhat k * residualDir dv eps k

/-! ### VRA-1 分解与平移不变 -/

theorem centeredValue_sum_zero {n m : ℕ} (hm : 0 < m)
    (v : Fin m → Fin n → ℝ) (k : Fin n) :
    ∑ i : Fin m, centeredValue v i k = 0 := by
  have hmR : (m : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hm)
  unfold centeredValue tokenMeanVec
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  field_simp [hmR]
  ring

theorem tokenMeanVec_add_const {n m : ℕ} (hm : 0 < m)
    (v : Fin m → Fin n → ℝ) (c : Fin n → ℝ) (k : Fin n) :
    tokenMeanVec (fun i j => v i j + c j) k = tokenMeanVec v k + c k := by
  have hmR : (m : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hm)
  unfold tokenMeanVec
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  field_simp [hmR]

theorem centeredValue_add_const {n m : ℕ} (hm : 0 < m)
    (v : Fin m → Fin n → ℝ) (c : Fin n → ℝ) (i : Fin m) (k : Fin n) :
    centeredValue (fun a b => v a b + c b) i k = centeredValue v i k := by
  unfold centeredValue
  rw [tokenMeanVec_add_const hm v c k]
  ring

theorem residual_shift_invariant {n m : ℕ} (hm : 0 < m)
    (g : Fin m → Fin n → ℝ) (c : Fin n → ℝ) (i : Fin m) :
    centeredValue (fun a b => g a b + c b) i =
      centeredValue g i := by
  funext k
  exact centeredValue_add_const hm g c i k

/-! ### VRA-2 死区门与残差方向范数界 -/

theorem deadZoneGate_mem_unit {n : ℕ} (dv : Fin n → ℝ) (eps : ℝ) :
    0 ≤ deadZoneGate dv eps ∧ deadZoneGate dv eps ≤ 1 := by
  unfold deadZoneGate
  constructor
  · exact le_max_left _ _
  · exact max_le (by norm_num) (min_le_left _ _)

theorem deadZoneGate_eq_zero_of_rms_le {n : ℕ} (dv : Fin n → ℝ) {eps : ℝ}
    (heps : 0 < eps) (hrms : rms dv ≤ eps) :
    deadZoneGate dv eps = 0 := by
  unfold deadZoneGate
  have hq : (rms dv - eps) / eps ≤ 0 :=
    div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hrms) (le_of_lt heps)
  have hmin : min (1 : ℝ) ((rms dv - eps) / eps) ≤ 0 :=
    le_trans (min_le_right _ _) hq
  exact max_eq_left hmin

theorem deadZoneGate_eq_one_of_two_eps_le {n : ℕ} (dv : Fin n → ℝ) {eps : ℝ}
    (heps : 0 < eps) (hrms : 2 * eps ≤ rms dv) :
    deadZoneGate dv eps = 1 := by
  unfold deadZoneGate
  have hq : (1 : ℝ) ≤ (rms dv - eps) / eps := by
    rw [le_div_iff₀ heps]
    linarith
  have hmin : min (1 : ℝ) ((rms dv - eps) / eps) = 1 :=
    min_eq_left hq
  rw [hmin]
  norm_num

theorem l2Sq_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ l2Sq x :=
  Finset.sum_nonneg (fun k _ => sq_nonneg (x k))

theorem l2Norm_sq_eq {n : ℕ} (x : Fin n → ℝ) :
    (l2Norm x) ^ 2 = l2Sq x := by
  unfold l2Norm
  exact Real.sq_sqrt (l2Sq_nonneg x)

theorem residualDir_norm_le_one {n : ℕ} (dv : Fin n → ℝ)
    (eps : ℝ) (heps : 0 < eps) :
    l2Sq (residualDir dv eps) ≤ 1 := by
  let d := max (l2Norm dv) eps
  let g := deadZoneGate dv eps
  have hdpos : 0 < d := lt_of_lt_of_le heps (le_max_right _ _)
  have hdge : l2Norm dv ≤ d := le_max_left _ _
  have hg0 : 0 ≤ g := (deadZoneGate_mem_unit dv eps).1
  have hg1 : g ≤ 1 := (deadZoneGate_mem_unit dv eps).2
  have hfun : residualDir dv eps = fun k => (g / d) * dv k := by
    funext k
    rfl
  rw [hfun]
  have hsmul : l2Sq (fun k => (g / d) * dv k)
      = (g / d) ^ 2 * l2Sq dv := by
    unfold l2Sq
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    ring
  rw [hsmul, ← l2Norm_sq_eq dv]
  have hsq : (l2Norm dv) ^ 2 ≤ d ^ 2 :=
    pow_le_pow_left₀ (Real.sqrt_nonneg _) hdge 2
  have hsqg : (g / d) ^ 2 ≤ 1 / d ^ 2 := by
    rw [div_pow]
    have hg2 : g ^ 2 ≤ 1 := by
      have := pow_le_pow_left₀ hg0 hg1 2
      simpa using this
    exact div_le_div_of_nonneg_right hg2 (sq_nonneg d)
  calc (g / d) ^ 2 * (l2Norm dv) ^ 2
      ≤ (1 / d ^ 2) * (l2Norm dv) ^ 2 :=
        mul_le_mul_of_nonneg_right hsqg (sq_nonneg _)
    _ = (l2Norm dv) ^ 2 / d ^ 2 := by ring
    _ ≤ 1 := (div_le_one (pow_pos hdpos 2)).mpr hsq

theorem residualDir_eq_zero_of_rms_le {n : ℕ} (dv : Fin n → ℝ)
    {eps : ℝ} (heps : 0 < eps) (hrms : rms dv ≤ eps) :
    residualDir dv eps = 0 := by
  funext k
  unfold residualDir
  rw [deadZoneGate_eq_zero_of_rms_le dv heps hrms]
  simp

theorem constant_value_dir_zero {n : ℕ} {eps : ℝ} (heps : 0 < eps) :
    residualDir (fun _ : Fin n => (0 : ℝ)) eps = 0 := by
  apply residualDir_eq_zero_of_rms_le (fun _ : Fin n => (0 : ℝ)) heps
  have hzero : rms (fun _ : Fin n => (0 : ℝ)) = 0 := by
    unfold rms rmsSq
    simp
  rw [hzero]
  exact heps.le

/-! ### VRA-3 对齐分数有界 -/

theorem alignmentScore_abs_le_one {n : ℕ} (qhat dv : Fin n → ℝ)
    {eps : ℝ} (heps : 0 < eps)
    (hq : l2Sq qhat ≤ 1) :
    |alignmentScore qhat dv eps| ≤ 1 := by
  have hu : l2Sq (residualDir dv eps) ≤ 1 :=
    residualDir_norm_le_one dv eps heps
  have hCau : (alignmentScore qhat dv eps) ^ 2
      ≤ l2Sq qhat * l2Sq (residualDir dv eps) := by
    unfold alignmentScore l2Sq
    exact Finset.sum_mul_sq_le_sq_mul_sq
      (s := (Finset.univ : Finset (Fin n))) qhat (residualDir dv eps)
  have hle1 : l2Sq qhat * l2Sq (residualDir dv eps) ≤ 1 := by
    have h0 : 0 ≤ l2Sq qhat := l2Sq_nonneg qhat
    have h1 : 0 ≤ l2Sq (residualDir dv eps) :=
      l2Sq_nonneg (residualDir dv eps)
    nlinarith
  have hsq : (alignmentScore qhat dv eps) ^ 2 ≤ 1 := le_trans hCau hle1
  rw [← Real.sqrt_sq_eq_abs]
  have hsqrt : 1 = Real.sqrt 1 := (Real.sqrt_one).symm
  rw [hsqrt]
  exact Real.sqrt_le_sqrt hsq

/-! ### VRA-4 logits 与 odds 比有界 -/

theorem vraLogit_abs_le {cosTerm resid c α γ : ℝ}
    (hc : |c| ≤ 1) (hr : |resid| ≤ 1) (hcos : |cosTerm| ≤ 1)
    (ha : 0 ≤ α) (hg : 0 ≤ γ) :
    |cosTerm + α * resid + γ * c| ≤ 1 + α + γ := by
  calc |cosTerm + α * resid + γ * c|
      ≤ |cosTerm + α * resid| + |γ * c| :=
        abs_add_le _ _
    _ ≤ (|cosTerm| + |α * resid|) + |γ * c| := by
        gcongr
        exact abs_add_le _ _
    _ = |cosTerm| + α * |resid| + γ * |c| := by
        rw [abs_mul, abs_mul, abs_of_nonneg ha, abs_of_nonneg hg]
    _ ≤ 1 + α * 1 + γ * 1 := by
        gcongr
    _ = 1 + α + γ := by ring

theorem vra_odds_exp_le {l1 l2 B : ℝ}
    (h1 : |l1| ≤ B) (h2 : |l2| ≤ B) :
    Real.exp (l1 - l2) ≤ Real.exp (2 * B) := by
  apply Real.exp_le_exp.mpr
  have h1a := abs_le.mp h1
  have h2a := abs_le.mp h2
  linarith

/-! ### VRA-5/VRA-6/VRA-7 恒等与 no-op -/

theorem keyAugmentation_identity {n : ℕ} (qhat khat du : Fin n → ℝ) (γ : ℝ) :
    (∑ k : Fin n, qhat k * (khat k + γ * du k))
      = (∑ k : Fin n, qhat k * khat k)
        + γ * ∑ k : Fin n, qhat k * du k := by
  calc (∑ k : Fin n, qhat k * (khat k + γ * du k))
      = ∑ k : Fin n, (qhat k * khat k + γ * (qhat k * du k)) := by
        apply Finset.sum_congr rfl
        intro k _
        ring
    _ = (∑ k : Fin n, qhat k * khat k)
        + ∑ k : Fin n, γ * (qhat k * du k) :=
        Finset.sum_add_distrib
    _ = (∑ k : Fin n, qhat k * khat k)
        + γ * ∑ k : Fin n, qhat k * du k := by
        rw [Finset.mul_sum]

theorem constant_value_score_zero {n : ℕ} (qhat : Fin n → ℝ)
    {eps : ℝ} (heps : 0 < eps) :
    alignmentScore qhat (fun _ : Fin n => (0 : ℝ)) eps = 0 := by
  unfold alignmentScore
  rw [constant_value_dir_zero heps]
  simp

theorem vra_gain_zero_recovers_base (cosTerm resid α : ℝ) :
    (γ : ℝ) = 0 → cosTerm + α * resid + γ * 0 = cosTerm + α * resid := by
  intro hγ
  simp [hγ]

theorem vra_gain_zero_identity {n : ℕ} (qhat khat du : Fin n → ℝ) :
    (∑ k : Fin n, qhat k * (khat k + (0 : ℝ) * du k))
      = ∑ k : Fin n, qhat k * khat k := by
  simp

end

end DecoderSourceQueryReadValueResidualAlignment
