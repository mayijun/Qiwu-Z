import LeanMath.AntiCollapse.Spectral.ParticipationRatioShape

/-!
# 秩敏感形状势 `L_rank = r·Q/S² − 1` 与 `eps` 正则边界

对有限谱向量 `x : Fin r → ℝ`（非负特征值），记

  * `S = trSum x = Σ_i x_i`，`Q = frobSq x = Σ_i x_i^2`；
  * `PR = S² / Q`（`pr`），`Φ = 1 − PR/r`（`phi`）；
  * 未正则化秩敏感势 `L_rank = r Q / S² − 1 = r / PR − 1`（`lrank`）；
  * 正则化势 `L_rank^eps = r (Q + eps)/(S² + eps) − 1`（`lrankEps`，C772 取 `eps=1e-8`）。

本文件形式化 §2.2.255 的核心代数命题：
1. `L_rank` 与 `PR`/`Φ` 的精确恒等式：`L_rank = r/PR − 1 = Φ/(1−Φ)`，`PR/r = 1/(1+L_rank)`；
2. 非负性、上界 `≤ r−1`、零点集 `L_rank = 0 ↔ 所有 x_i 相等`（尺度自由紧框架），
   以及与 `Φ` 单调变换同零点集（保序）；
3. 整体正尺度不变性（不推动 trace）；
4. 单坐标/路径导数与相对 `Φ` 的梯度放大因子 `(1−Φ)⁻² = (r/PR)²`；
5. `eps` 正则边界：非负、严格正下界 `(r−1)eps/(S²+eps)`（`r≥2`）、上界 `≤ r−1`、
   精确塌缩点取值 `r−1`、`eps→0+` 还原 `L_rank`，以及沿塌缩射线一阶导数为 0（一阶盲性）。
-/

namespace RankSensitivePotential

open Finset BigOperators ParticipationRatioShape

variable {r : ℕ}

/-- 未正则化秩敏感势 `L_rank = r Q / S² − 1 = r / PR − 1`（需 `S ≠ 0`）。 -/
noncomputable def lrank (x : Fin r → ℝ) : ℝ :=
  (r : ℝ) * frobSq x / (trSum x) ^ 2 - 1

/-- `eps` 正则化秩敏感势 `L_rank^eps = r (Q + eps)/(S² + eps) − 1`。 -/
noncomputable def lrankEps (eps : ℝ) (x : Fin r → ℝ) : ℝ :=
  (r : ℝ) * (frobSq x + eps) / ((trSum x) ^ 2 + eps) - 1

/-! ## 1. 与 `PR` / `Φ` 的恒等式 -/

lemma lrank_eq_r_div_pr_sub_one (x : Fin r → ℝ)
    (hS : trSum x ≠ 0) (hQ : frobSq x ≠ 0) :
    lrank x = (r : ℝ) / pr x - 1 := by
  unfold lrank pr
  have hS2 : (trSum x) ^ 2 ≠ 0 := pow_ne_zero 2 hS
  field_simp [hS2, hQ]

lemma lrank_eq_phi_div_one_sub_phi (hr : 0 < r) (x : Fin r → ℝ)
    (hS : trSum x ≠ 0) (hQ : frobSq x ≠ 0) :
    lrank x = phi x / (1 - phi x) := by
  unfold lrank phi
  have hrne : (r : ℝ) ≠ 0 := by positivity
  have hS2 : (trSum x) ^ 2 ≠ 0 := pow_ne_zero 2 hS
  field_simp [hrne, hS2, hQ]
  ring

lemma pr_div_r_eq_one_div_one_add_lrank (hr : 0 < r) (x : Fin r → ℝ)
    (hS : trSum x ≠ 0) (hQ : frobSq x ≠ 0) :
    pr x / (r : ℝ) = 1 / (1 + lrank x) := by
  unfold pr lrank
  have hrne : (r : ℝ) ≠ 0 := by positivity
  have hS2 : (trSum x) ^ 2 ≠ 0 := pow_ne_zero 2 hS
  field_simp [hrne, hS2, hQ]
  ring

/-- `t ↦ t/(1−t)` 在 `t<1` 上保序；配合 `L_rank = Φ/(1−Φ)` 得与 `Φ` 同零点集。 -/
lemma phi_transform_mono {u v : ℝ} (hu : 0 ≤ u) (huv : u ≤ v) (hv : v < 1) :
    u / (1 - u) ≤ v / (1 - v) := by
  have h1 : 0 < 1 - v := by linarith
  have h2 : 0 < 1 - u := by linarith
  rw [div_le_div_iff₀ h2 h1]
  nlinarith

/-! ## 2. 非负性、上界与零点集 -/

lemma frobSq_le_trSum_sq (x : Fin r → ℝ) (hx : ∀ i, 0 ≤ x i) :
    frobSq x ≤ (trSum x) ^ 2 := by
  unfold frobSq
  calc ∑ i, (x i) ^ 2 ≤ ∑ i, x i * trSum x := by
        refine Finset.sum_le_sum (fun i _ => ?_)
        have hle : x i ≤ trSum x :=
          Finset.single_le_sum (fun j _ => hx j) (Finset.mem_univ i)
        simpa [sq] using mul_le_mul_of_nonneg_left hle (hx i)
    _ = (∑ i, x i) * trSum x := by rw [Finset.sum_mul]
    _ = (trSum x) ^ 2 := by rw [sq, trSum]

lemma lrank_nonneg (hr : 0 < r) (x : Fin r → ℝ) (hx : ∀ i, 0 ≤ x i)
    (hS : trSum x ≠ 0) : 0 ≤ lrank x := by
  unfold lrank
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hS2pos : 0 < (trSum x) ^ 2 :=
    lt_of_le_of_ne (sq_nonneg (trSum x)) (Ne.symm (pow_ne_zero 2 hS))
  have hcs := cs_le x
  rw [sub_nonneg, one_le_div hS2pos]
  nlinarith [hcs, hrpos]

lemma lrank_le_r_sub_one (hr : 0 < r) (x : Fin r → ℝ) (hx : ∀ i, 0 ≤ x i)
    (hS : trSum x ≠ 0) : lrank x ≤ (r : ℝ) - 1 := by
  unfold lrank
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hS2pos : 0 < (trSum x) ^ 2 :=
    lt_of_le_of_ne (sq_nonneg (trSum x)) (Ne.symm (pow_ne_zero 2 hS))
  have hQle := frobSq_le_trSum_sq x hx
  have hdiv : (r : ℝ) * frobSq x / (trSum x) ^ 2 ≤ (r : ℝ) := by
    rw [div_le_iff₀ hS2pos]
    exact mul_le_mul_of_nonneg_left hQle (le_of_lt hrpos)
  linarith

lemma lrank_eq_zero_iff (hr : 0 < r) (x : Fin r → ℝ) (hx : ∀ i, 0 ≤ x i)
    (hS : trSum x ≠ 0) :
    lrank x = 0 ↔ ∀ i j : Fin r, x i = x j := by
  unfold lrank
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hS2pos : 0 < (trSum x) ^ 2 :=
    lt_of_le_of_ne (sq_nonneg (trSum x)) (Ne.symm (pow_ne_zero 2 hS))
  constructor
  · intro h
    have hQ : (r : ℝ) * frobSq x = (trSum x) ^ 2 := by
      have h1 : (r : ℝ) * frobSq x / (trSum x) ^ 2 = 1 := by linarith
      exact (div_eq_one_iff_eq (ne_of_gt hS2pos)).mp h1
    apply eq_of_cs_eq x
    linarith
  · intro h
    let a := x ⟨0, hr⟩
    have hxa : ∀ i, x i = a := fun i => h i ⟨0, hr⟩
    have hSval : trSum x = (r : ℝ) * a := by
      unfold trSum
      simp [hxa, Finset.sum_const, nsmul_eq_mul]
    have hQval : frobSq x = (r : ℝ) * a ^ 2 := by
      unfold frobSq
      simp [hxa, Finset.sum_const, nsmul_eq_mul]
    have hane : a ≠ 0 := by
      intro ha
      apply hS
      rw [hSval, ha]
      ring
    rw [hQval, hSval]
    field_simp [hrpos.ne', hane]
    ring

lemma lrank_const_eq_zero (hr : 0 < r) (a : ℝ) (ha : 0 < a) :
    lrank (fun _ : Fin r => a) = 0 := by
  have hS : trSum (fun _ : Fin r => a) ≠ 0 := by
    unfold trSum
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
    exact mul_ne_zero hrpos.ne' ha.ne'
  apply (lrank_eq_zero_iff hr (fun _ : Fin r => a) (fun _ => le_of_lt ha) hS).mpr
  intro i j
  rfl

/-! ## 3. 整体正尺度不变性 -/

lemma lrank_scale_invariant (x : Fin r → ℝ) {c : ℝ} (hc : 0 < c)
    (hS : trSum x ≠ 0) :
    lrank (fun i => c * x i) = lrank x := by
  unfold lrank
  have hS' : trSum (fun i => c * x i) = c * trSum x := by
    simp [trSum, Finset.mul_sum]
  have hQ' : frobSq (fun i => c * x i) = c ^ 2 * frobSq x := by
    simp [frobSq, Finset.mul_sum, mul_pow]
  rw [hS', hQ']
  have hcne : c ≠ 0 := ne_of_gt hc
  have hSne : trSum x ≠ 0 := hS
  field_simp [hcne, hSne]

/-! ## 4. 导数与相对 `Φ` 的梯度放大因子 -/

/-- `h(φ) = φ/(1−φ)` 的导数 `1/(1−φ)² > 0`（`L_rank = h(Φ)` 的链式放大因子）。 -/
lemma hasDerivAt_phiToLrank (φ : ℝ) (hφ : 1 - φ ≠ 0) :
    HasDerivAt (fun t : ℝ => t / (1 - t)) (1 / (1 - φ) ^ 2) φ := by
  have hden : HasDerivAt (fun t : ℝ => 1 - t) (-1) φ := by
    simpa using (hasDerivAt_id φ).const_sub (1 : ℝ)
  have h := (hasDerivAt_id φ).div hden hφ
  convert h using 1
  · funext t
    rfl
  · field_simp [hφ]
    simp only [id_eq]
    ring

/-- `L_rank` 沿单坐标路径 `S(t)=S0+t, Q(t)=Q0+t²` 的函数。 -/
noncomputable def lrankPath (r : ℕ) (S0 Q0 t : ℝ) : ℝ :=
  (r : ℝ) * (Q0 + t ^ 2) / (S0 + t) ^ 2 - 1

lemma hasDerivAt_lrankPath (S0 Q0 t : ℝ) (hS : S0 + t ≠ 0) :
    HasDerivAt (fun s : ℝ => lrankPath r S0 Q0 s)
      (2 * (r : ℝ) * (S0 * t - Q0) / (S0 + t) ^ 3) t := by
  unfold lrankPath
  have hsq : HasDerivAt (fun s : ℝ => s ^ 2) (2 * t) t := by
    have h1 : HasDerivAt (fun s : ℝ => s) 1 t := hasDerivAt_id t
    have h2 : HasDerivAt (fun s : ℝ => s * s) (1 * t + t * 1) t := h1.mul h1
    have h3 : (1 * t + t * 1) = 2 * t := by ring
    rw [h3] at h2
    simpa [pow_two] using h2
  have hnum : HasDerivAt (fun s : ℝ => (r : ℝ) * (Q0 + s ^ 2))
      ((r : ℝ) * (2 * t)) t :=
    (hsq.const_add Q0).const_mul (r : ℝ)
  have hden : HasDerivAt (fun s : ℝ => (S0 + s) ^ 2) (2 * (S0 + t)) t := by
    have h1 : HasDerivAt (fun s : ℝ => S0 + s) 1 t := by
      simpa using (hasDerivAt_id t).const_add S0
    have h2 : HasDerivAt (fun s : ℝ => (S0 + s) * (S0 + s))
        (1 * (S0 + t) + (S0 + t) * 1) t := h1.mul h1
    have h3 : (1 * (S0 + t) + (S0 + t) * 1) = 2 * (S0 + t) := by ring
    rw [h3] at h2
    simpa [pow_two] using h2
  have hquot := hnum.div hden (pow_ne_zero 2 hS)
  have hsub := hquot.sub_const 1
  convert hsub using 1
  field_simp [hS]
  ring

/-- 相对 `Φ` 路径导数的放大恒等式：`L_rank' = (r/PR)² · Φ' = (1−Φ)⁻² · Φ'`。 -/
lemma lrank_path_deriv_eq_phi_deriv_mul (S0 Q0 t : ℝ)
    (hS : S0 + t ≠ 0) (hQ : Q0 + t ^ 2 ≠ 0) (hr : (r : ℝ) ≠ 0) :
    (2 * (r : ℝ) * (S0 * t - Q0) / (S0 + t) ^ 3)
      = ((r : ℝ) * (Q0 + t ^ 2) / (S0 + t) ^ 2) ^ 2 *
        (-(2 * (S0 + t) / ((r : ℝ) * (Q0 + t ^ 2))) *
          (1 - (S0 + t) * t / (Q0 + t ^ 2))) := by
  field_simp [hS, hQ, hr]
  ring

/-- `1 − Φ` 沿同一路径等于 `S²/(rQ)`，故放大因子也等于 `(1−Φ)⁻²`。 -/
lemma one_sub_phiPath_eq (S0 Q0 t : ℝ) :
    1 - phiPath r S0 Q0 t = (S0 + t) ^ 2 / ((r : ℝ) * (Q0 + t ^ 2)) := by
  unfold phiPath
  ring

/-! ## 5. `eps` 正则边界 -/

lemma lrankEps_nonneg (hr : 0 < r) (heps : 0 < eps) (x : Fin r → ℝ)
    (hx : ∀ i, 0 ≤ x i) : 0 ≤ lrankEps (r := r) eps x := by
  unfold lrankEps
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hden : 0 < (trSum x) ^ 2 + eps := by positivity
  have hcs := cs_le x
  have hfloor : 0 ≤ ((r : ℝ) * (frobSq x + eps) - ((trSum x) ^ 2 + eps)) := by
    have hr1 : (1 : ℝ) ≤ (r : ℝ) := by exact_mod_cast hr
    have hmul : (0 : ℝ) ≤ ((r : ℝ) - 1) * eps :=
      mul_nonneg (by linarith) (le_of_lt heps)
    nlinarith [hcs, hmul]
  rw [sub_nonneg, one_le_div hden]
  linarith

lemma lrankEps_pos (hr : 2 ≤ r) (heps : 0 < eps) (x : Fin r → ℝ)
    (hx : ∀ i, 0 ≤ x i) : 0 < lrankEps (r := r) eps x := by
  unfold lrankEps
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast (by omega : 0 < r)
  have hden : 0 < (trSum x) ^ 2 + eps := by positivity
  have hcs := cs_le x
  have hfloor : 0 < ((r : ℝ) * (frobSq x + eps) - ((trSum x) ^ 2 + eps)) := by
    have hmul : (0 : ℝ) < ((r : ℝ) - 1) * eps := by
      apply mul_pos _ heps
      have : (1 : ℝ) < (r : ℝ) := by exact_mod_cast (by omega : 1 < r)
      linarith
    nlinarith [hcs, hmul]
  rw [sub_pos, one_lt_div hden]
  linarith

lemma lrankEps_le_r_sub_one (hr : 0 < r) (heps : 0 < eps) (x : Fin r → ℝ)
    (hx : ∀ i, 0 ≤ x i) : lrankEps (r := r) eps x ≤ (r : ℝ) - 1 := by
  unfold lrankEps
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hden : 0 < (trSum x) ^ 2 + eps := by positivity
  have hfrac : (frobSq x + eps) / ((trSum x) ^ 2 + eps) ≤ 1 := by
    rw [div_le_one hden]
    linarith [frobSq_le_trSum_sq x hx]
  have hmul : (r : ℝ) * ((frobSq x + eps) / ((trSum x) ^ 2 + eps)) ≤ (r : ℝ) * 1 :=
    mul_le_mul_of_nonneg_left hfrac (le_of_lt hrpos)
  rw [mul_div_assoc]
  linarith

lemma lrankEps_zero_eq (eps : ℝ) (heps : eps ≠ 0) :
    lrankEps (r := r) eps (fun _ => 0) = (r : ℝ) - 1 := by
  unfold lrankEps trSum frobSq
  simp
  field_simp [heps]

lemma lrankEps_tendsto (x : Fin r → ℝ) (hS : trSum x ≠ 0) :
    Filter.Tendsto (fun eps : ℝ => lrankEps (r := r) eps x)
      (nhdsWithin (0 : ℝ) (Set.Ioi 0)) (nhds (lrank x)) := by
  have hS2 : (trSum x) ^ 2 ≠ 0 := pow_ne_zero 2 hS
  have hcont : ContinuousAt (fun e : ℝ =>
      (r : ℝ) * (frobSq x + e) / ((trSum x) ^ 2 + e)) 0 := by
    have hnum : Continuous (fun e : ℝ => (r : ℝ) * (frobSq x + e)) :=
      continuous_const.mul (continuous_const.add continuous_id)
    have hden : Continuous (fun e : ℝ => (trSum x) ^ 2 + e) :=
      continuous_const.add continuous_id
    exact hnum.continuousAt.div hden.continuousAt (by simpa using hS2)
  have hle : nhdsWithin (0 : ℝ) (Set.Ioi 0) ≤ nhds (0 : ℝ) := nhdsWithin_le_nhds
  have hlim := hcont.tendsto.mono_left hle
  have hlim2 := hlim.sub_const 1
  simpa [lrankEps, lrank] using hlim2

/-- 沿精确塌缩射线 `x(t)=t·v`（`S(t)=t·Sv, Q(t)=t²·Qv`）在 `t=0` 处一阶导数为 0：
中心化谱势的一阶盲性（§2.2.251(C)）在 `L_rank^eps` 上同样成立。 -/
lemma lrankEps_ray_deriv_at_zero (eps Qv Sv : ℝ) (heps : 0 < eps) :
    HasDerivAt (fun t : ℝ => (r : ℝ) * (Qv * t ^ 2 + eps) / (Sv * t ^ 2 + eps) - 1)
      0 0 := by
  have hden0 : Sv * (0 : ℝ) ^ 2 + eps ≠ 0 := by simpa using ne_of_gt heps
  have hsq : HasDerivAt (fun t : ℝ => t ^ 2) (2 * (0 : ℝ)) (0 : ℝ) := by
    have h1 : HasDerivAt (fun s : ℝ => s) (1 : ℝ) (0 : ℝ) := hasDerivAt_id (0 : ℝ)
    have h2 : HasDerivAt (fun s : ℝ => s * s) ((1 : ℝ) * 0 + 0 * 1) (0 : ℝ) := h1.mul h1
    have h2' : HasDerivAt (fun s : ℝ => s * s) (2 * (0 : ℝ)) (0 : ℝ) := by
      convert h2 using 1
      ring
    simpa [pow_two] using h2'
  have hnum : HasDerivAt (fun t : ℝ => (r : ℝ) * (Qv * t ^ 2 + eps)) 0 0 := by
    have h1 : HasDerivAt (fun t : ℝ => Qv * t ^ 2) (Qv * (2 * (0 : ℝ))) 0 :=
      hsq.const_mul Qv
    have h2 : HasDerivAt (fun t : ℝ => Qv * t ^ 2 + eps) (Qv * (2 * (0 : ℝ))) 0 :=
      h1.add_const eps
    have h3 : HasDerivAt (fun t : ℝ => (r : ℝ) * (Qv * t ^ 2 + eps))
        ((r : ℝ) * (Qv * (2 * (0 : ℝ)))) 0 := h2.const_mul (r : ℝ)
    have h4 : (r : ℝ) * (Qv * (2 * (0 : ℝ))) = 0 := by ring
    rwa [h4] at h3
  have hden : HasDerivAt (fun t : ℝ => Sv * t ^ 2 + eps) 0 0 := by
    have h1 : HasDerivAt (fun t : ℝ => Sv * t ^ 2) (Sv * (2 * (0 : ℝ))) 0 :=
      hsq.const_mul Sv
    have h2 : HasDerivAt (fun t : ℝ => Sv * t ^ 2 + eps) (Sv * (2 * (0 : ℝ))) 0 :=
      h1.add_const eps
    have h3 : Sv * (2 * (0 : ℝ)) = 0 := by ring
    rwa [h3] at h2
  have hquot := hnum.div hden hden0
  have hsub := hquot.sub_const 1
  convert hsub using 1
  ring

end RankSensitivePotential
