import Mathlib
import LeanMath.Reasoning.DecoderSourceQueryReadBounded
import LeanMath.InfoTheory.BoundedProjectionSource

/-!
# §2.2.339 QCSR-RR：有界注意力下的源 token 值残差归一化读出

E079（§2.2.338）的 G1 证明 bounded_debias 让 final decoder SCA 从近均匀变成
有界、非退化、内容/query 更敏感的分布，但 G2 主内容端点 `sd_masked_z_donor_resid`
Δ=−.000098 CI 跨 0：注意力仍广覆盖（eff≈.728，maxp≈.0195）时，
`m_attn = Σ_j p_j v_j` 中的 token 值残差被均值路径稀释。QCSR-RR 保留完整
`m_attn`（均值路径不变），额外注入中心化 V 残差的逐 query/head 归一化方向：

  v̄ = (1/|V|) Σ_j v_j,   δv_j = v_j - v̄,
  r = m_attn - v̄ = Σ_j p_j δv_j,
  g(r) = clip((RMS(r) - ε)/ε, 0, 1),
  u = g(r)·r / max(RMS(r), ε),   m = m_attn + β·u   (β≥0),

其中 p 为 bounded_debias softmax 权重（和 1、正），ε>0。平滑死区门 g 使
`RMS(r)≤ε ⇒ u=0`（数值上均匀注意力的浮点舍入残差不会被 1/ε 放大）且
`RMS(r)≥2ε ⇒ RMS(u)=1`，中间连续过渡到 0..1；`RMS(u)≤1` 恒成立。本文件只证明有限维
实算术核心命题：

1. `residualMessage_eq_sub` / `centeredValue_sum_zero`：任意 `∑p=1` 权重下
   `r = m_attn - v̄`，中心化值零和；
2. `uniform_residualMessage_zero` / `uniform_normalizedResidual_zero`：
   均匀注意力 `p_j=1/m` 时 `r=0,u=0`（不能凭空造内容信号）；
3. `normalizedResidual_rmsSq_le_one` / `normalizedResidual_rms_le_one` /
   `normalizedResidual_zero`：`RMS(u)≤1`，`r=0⇒u=0`；
4. `residualMessage_shift_invariant`：所有源值 token 同加常量时残差不变；
5. `injectedMessage_beta_zero` / `rmsSq_add_scaled_le` / `rms_add_scaled_le` /
   `injectedMessage_rms_le` / `projected_residual_readout_rms_le`：
   `β=0` 逐位旧消息，注入后 `RMS(m)≤RMS(m_attn)+|β|`，Frobenius≤1 的
   out_proj 不放大该预算；
6. `uniform_attention_no_residual_readout` / `nonuniform_residual_witness`：
   均匀 no-op 非恒零；QCSR-BD 权重满足 `BD_prob_sum_one` 因而可直接套用。

不证明：真实 0.3B 训练收益、G2/G3 达标、梯度/收敛、bf16/eps 数值误差、
mask/all-invalid 实现细节、跨 seed/长程泛化；也不把“有界/非零”当作收益保证。
-/

namespace DecoderSourceQueryReadResidualReadout

open Finset BigOperators
open LinearSourceGain BoundedLinearSource BoundedProjectionSource
open DecoderSourceQueryReadBounded

noncomputable section

/-- 有效源值 token 的逐坐标均值 `v̄`。 -/
def tokenMeanVec {n m : ℕ} (v : Fin m → Fin n → ℝ) (k : Fin n) : ℝ :=
  (∑ i : Fin m, v i k) / (m : ℝ)

/-- 值 token 的中心化残差 `δv_j = v_j - v̄`。 -/
def centeredValue {n m : ℕ} (v : Fin m → Fin n → ℝ) (i : Fin m)
    (k : Fin n) : ℝ :=
  v i k - tokenMeanVec v k

/-- 默认注意力消息 `m_attn = Σ p_j v_j`。 -/
def attnMessage {n m : ℕ} (w : Fin m → ℝ) (v : Fin m → Fin n → ℝ)
    (k : Fin n) : ℝ :=
  ∑ i : Fin m, w i * v i k

/-- 中心化值残差消息 `r = Σ p_j (v_j - v̄)`。 -/
def residualMessage {n m : ℕ} (w : Fin m → ℝ) (v : Fin m → Fin n → ℝ)
    (k : Fin n) : ℝ :=
  ∑ i : Fin m, w i * centeredValue v i k

/-- 平滑死区门 `clip((RMS(r)-ε)/ε, 0, 1)`：rms≤ε 时 0，rms≥2ε 时 1。 -/
def deadZoneGate {n : ℕ} (r : Fin n → ℝ) (eps : ℝ) : ℝ :=
  max 0 (min 1 ((rms r - eps) / eps))

/-- 逐 query/head 的残差归一化 `u = g(r)·r / max(RMS(r), ε)`。 -/
def normalizedResidual {n : ℕ} (r : Fin n → ℝ) (eps : ℝ) : Fin n → ℝ :=
  fun k => (deadZoneGate r eps / max (rms r) eps) * r k

/-- 注入残差通道后的 pre-out 消息 `m = m_attn + β·u`。 -/
def injectedMessage {n m : ℕ} (w : Fin m → ℝ) (v : Fin m → Fin n → ℝ)
    (β eps : ℝ) (k : Fin n) : ℝ :=
  attnMessage w v k + β * normalizedResidual (residualMessage w v) eps k

/-! ### RR-1 分解与零和 -/

theorem residualMessage_eq_sub {n m : ℕ} (w : Fin m → ℝ)
    (v : Fin m → Fin n → ℝ) (hw : ∑ i : Fin m, w i = 1) (k : Fin n) :
    residualMessage w v k = attnMessage w v k - tokenMeanVec v k := by
  unfold residualMessage centeredValue attnMessage tokenMeanVec
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib]
  congr 1
  rw [← Finset.sum_mul, hw, one_mul]

theorem centeredValue_sum_zero {n m : ℕ} (hm : 0 < m)
    (v : Fin m → Fin n → ℝ) (k : Fin n) :
    ∑ i : Fin m, centeredValue v i k = 0 := by
  have hmR : (m : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hm)
  unfold centeredValue tokenMeanVec
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  field_simp [hmR]
  ring

/-! ### RR-2 均匀注意力 no-op -/

theorem uniform_attnMessage_eq_mean {n m : ℕ} (hm : 0 < m)
    (v : Fin m → Fin n → ℝ) (k : Fin n) :
    attnMessage (fun _ : Fin m => (1 : ℝ) / (m : ℝ)) v k
      = tokenMeanVec v k := by
  have hmR : (m : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hm)
  unfold attnMessage tokenMeanVec
  rw [← Finset.mul_sum]
  field_simp [hmR]

theorem uniform_residualMessage_zero {n m : ℕ} (hm : 0 < m)
    (v : Fin m → Fin n → ℝ) :
    residualMessage (fun _ : Fin m => (1 : ℝ) / (m : ℝ)) v = 0 := by
  funext k
  have hmR : (m : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hm)
  have hw : (∑ i : Fin m, (1 : ℝ) / (m : ℝ)) = 1 := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    field_simp [hmR]
  rw [residualMessage_eq_sub (fun _ : Fin m => (1 : ℝ) / (m : ℝ)) v hw k,
    uniform_attnMessage_eq_mean hm v k, sub_self]
  rfl

theorem deadZoneGate_mem_unit {n : ℕ} (r : Fin n → ℝ) (eps : ℝ) :
    0 ≤ deadZoneGate r eps ∧ deadZoneGate r eps ≤ 1 := by
  unfold deadZoneGate
  constructor
  · exact le_max_left _ _
  · exact max_le (by norm_num) (min_le_left _ _)

theorem deadZoneGate_eq_zero_of_rms_le {n : ℕ} (r : Fin n → ℝ) {eps : ℝ}
    (heps : 0 < eps) (hrms : rms r ≤ eps) : deadZoneGate r eps = 0 := by
  unfold deadZoneGate
  have hq : (rms r - eps) / eps ≤ 0 :=
    div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hrms) (le_of_lt heps)
  have hmin : min (1 : ℝ) ((rms r - eps) / eps) ≤ 0 :=
    le_trans (min_le_right _ _) hq
  exact max_eq_left hmin

theorem deadZoneGate_eq_one_of_two_eps_le {n : ℕ} (r : Fin n → ℝ) {eps : ℝ}
    (heps : 0 < eps) (hrms : 2 * eps ≤ rms r) : deadZoneGate r eps = 1 := by
  unfold deadZoneGate
  have hq : (1 : ℝ) ≤ (rms r - eps) / eps := by
    rw [le_div_iff₀ heps]
    linarith
  have hmin : min (1 : ℝ) ((rms r - eps) / eps) = 1 :=
    min_eq_left hq
  rw [hmin]
  norm_num

theorem normalizedResidual_zero {n : ℕ} (eps : ℝ) (heps : 0 < eps) :
    normalizedResidual (fun _ : Fin n => (0 : ℝ)) eps = 0 := by
  funext k
  have hrms : rms (fun _ : Fin n => (0 : ℝ)) = 0 := by
    simp [rms, rmsSq]
  have hgate : deadZoneGate (fun _ : Fin n => (0 : ℝ)) eps = 0 := by
    unfold deadZoneGate
    rw [hrms]
    have : (0 - eps) / eps = -1 := by
      field_simp [heps.ne']
      ring
    rw [this]
    norm_num
  simp [normalizedResidual, hgate]

theorem uniform_normalizedResidual_zero {n m : ℕ} (hm : 0 < m)
    (eps : ℝ) (heps : 0 < eps) (v : Fin m → Fin n → ℝ) :
    normalizedResidual
      (residualMessage (fun _ : Fin m => (1 : ℝ) / (m : ℝ)) v) eps = 0 := by
  rw [uniform_residualMessage_zero hm v]
  exact normalizedResidual_zero eps heps

/-! ### RR-3 归一化 RMS 界与零向量 -/

theorem rmsSq_nonneg {n : ℕ} (r : Fin n → ℝ) : 0 ≤ rmsSq r := by
  unfold rmsSq
  exact div_nonneg
    (Finset.sum_nonneg (fun i _ => sq_nonneg (r i)))
    (Nat.cast_nonneg n)

theorem rms_sq_eq_rmsSq {n : ℕ} (r : Fin n → ℝ) :
    (rms r) ^ 2 = rmsSq r := by
  unfold rms
  exact Real.sq_sqrt (rmsSq_nonneg r)

theorem normalizedResidual_rmsSq_le_one {n : ℕ} (r : Fin n → ℝ)
    (eps : ℝ) (heps : 0 < eps) :
    rmsSq (normalizedResidual r eps) ≤ 1 := by
  let d := max (rms r) eps
  let g := deadZoneGate r eps
  have hdpos : 0 < d := lt_of_lt_of_le heps (le_max_right _ _)
  have hdge : rms r ≤ d := le_max_left _ _
  have hg0 : 0 ≤ g := (deadZoneGate_mem_unit r eps).1
  have hg1 : g ≤ 1 := (deadZoneGate_mem_unit r eps).2
  have hfun : normalizedResidual r eps = fun k => (g / d) * r k := by
    funext k
    rfl
  rw [hfun, rmsSq_smul]
  have hrev : rmsSq r = (rms r) ^ 2 := (rms_sq_eq_rmsSq r).symm
  rw [hrev]
  have hsq : (rms r) ^ 2 ≤ d ^ 2 :=
    pow_le_pow_left₀ (rms_nonneg r) hdge 2
  have hg2 : g ^ 2 ≤ 1 := by
    have := pow_le_pow_left₀ hg0 hg1 2
    simpa using this
  have hcoef : (g / d) ^ 2 * (rms r) ^ 2 ≤ 1 := by
    have hgd : (g / d) ^ 2 ≤ 1 / d ^ 2 := by
      rw [div_pow]
      exact div_le_div_of_nonneg_right hg2 (sq_nonneg d) |> fun h => by
        simpa using h
    calc (g / d) ^ 2 * (rms r) ^ 2
        ≤ (1 / d ^ 2) * (rms r) ^ 2 :=
            mul_le_mul_of_nonneg_right hgd (sq_nonneg (rms r))
      _ = (rms r) ^ 2 / d ^ 2 := by field_simp [ne_of_gt hdpos]
      _ ≤ 1 := (div_le_one (pow_pos hdpos 2)).mpr hsq
  exact hcoef

theorem normalizedResidual_rms_le_one {n : ℕ} (r : Fin n → ℝ)
    (eps : ℝ) (heps : 0 < eps) :
    rms (normalizedResidual r eps) ≤ 1 := by
  unfold rms
  rw [← Real.sqrt_one]
  exact Real.sqrt_le_sqrt (normalizedResidual_rmsSq_le_one r eps heps)

/-! ### RR-4 源值整体平移不变性 -/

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

theorem residualMessage_shift_invariant {n m : ℕ} (hm : 0 < m)
    (w : Fin m → ℝ) (v : Fin m → Fin n → ℝ) (c : Fin n → ℝ) :
    residualMessage w (fun i j => v i j + c j) = residualMessage w v := by
  funext k
  unfold residualMessage
  apply Finset.sum_congr rfl
  intro i _
  rw [centeredValue_add_const hm v c i k]

/-! ### RR-5 注入消息的 RMS 预算与 out_proj 预算 -/

theorem injectedMessage_beta_zero {n m : ℕ} (w : Fin m → ℝ)
    (v : Fin m → Fin n → ℝ) (eps : ℝ) :
    injectedMessage w v 0 eps = attnMessage w v := by
  funext k
  simp [injectedMessage]

theorem rmsSq_add_scaled_le {n : ℕ} (hn : 1 ≤ n)
    (a u : Fin n → ℝ) (β : ℝ) :
    rmsSq (fun k => a k + β * u k)
      ≤ (rms a + |β| * rms u) ^ 2 := by
  have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hnR : (n : ℝ) ≠ 0 := ne_of_gt hnpos
  let Sa : ℝ := ∑ k : Fin n, (a k) ^ 2
  let Su : ℝ := ∑ k : Fin n, (u k) ^ 2
  let Sau : ℝ := ∑ k : Fin n, a k * u k
  have hSa0 : 0 ≤ Sa :=
    Finset.sum_nonneg (fun k _ => sq_nonneg (a k))
  have hSu0 : 0 ≤ Su :=
    Finset.sum_nonneg (fun k _ => sq_nonneg (u k))
  have hCau : Sau ^ 2 ≤ Sa * Su :=
    Finset.sum_mul_sq_le_sq_mul_sq
      (s := (Finset.univ : Finset (Fin n))) a u
  have hSau_abs : |Sau| ≤ Real.sqrt (Sa * Su) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt hCau
  have hSau_le : Sau ≤ Real.sqrt (Sa * Su) :=
    le_trans (le_abs_self Sau) hSau_abs
  have hβSau : β * Sau ≤ |β| * Real.sqrt (Sa * Su) := by
    calc β * Sau ≤ |β * Sau| := le_abs_self _
      _ = |β| * |Sau| := abs_mul _ _
      _ ≤ |β| * Real.sqrt (Sa * Su) :=
          mul_le_mul_of_nonneg_left hSau_abs (abs_nonneg β)
  have hSa_eq : Sa = (n : ℝ) * rmsSq a := by
    unfold Sa rmsSq
    field_simp [hnR]
  have hSu_eq : Su = (n : ℝ) * rmsSq u := by
    unfold Su rmsSq
    field_simp [hnR]
  have hsqrt_prod : Real.sqrt (Sa * Su)
      = (n : ℝ) * (rms a * rms u) := by
    rw [hSa_eq, hSu_eq]
    rw [show (n : ℝ) * rmsSq a * ((n : ℝ) * rmsSq u)
        = (n : ℝ) ^ 2 * (rmsSq a * rmsSq u) by ring]
    rw [Real.sqrt_mul (sq_nonneg (n : ℝ))]
    rw [Real.sqrt_sq (le_of_lt hnpos)]
    rw [Real.sqrt_mul (rmsSq_nonneg a)]
    rfl
  have hsum_exp : (∑ k : Fin n, (a k + β * u k) ^ 2)
      = Sa + 2 * β * Sau + β ^ 2 * Su := by
    calc (∑ k : Fin n, (a k + β * u k) ^ 2)
        = ∑ k : Fin n,
            ((a k) ^ 2 + 2 * β * (a k * u k) + β ^ 2 * (u k) ^ 2) := by
          apply Finset.sum_congr rfl
          intro k _
          ring
      _ = Sa + 2 * β * Sau + β ^ 2 * Su := by
          rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
          have h1 : (∑ k : Fin n, 2 * β * (a k * u k))
              = 2 * β * Sau := by rw [← Finset.mul_sum]
          have h2 : (∑ k : Fin n, β ^ 2 * (u k) ^ 2)
              = β ^ 2 * Su := by rw [← Finset.mul_sum]
          rw [h1, h2]
  have hexp : rmsSq (fun k => a k + β * u k)
      = (Sa + 2 * β * Sau + β ^ 2 * Su) / (n : ℝ) := by
    unfold rmsSq
    rw [hsum_exp]
  have h2 : 2 * β * Sau ≤ 2 * |β| * ((n : ℝ) * (rms a * rms u)) := by
    calc 2 * β * Sau = 2 * (β * Sau) := by ring
      _ ≤ 2 * (|β| * Real.sqrt (Sa * Su)) :=
          mul_le_mul_of_nonneg_left hβSau (by norm_num : (0 : ℝ) ≤ 2)
      _ = 2 * |β| * ((n : ℝ) * (rms a * rms u)) := by
          rw [hsqrt_prod]
          ring
  have hnum : Sa + 2 * β * Sau + β ^ 2 * Su
      ≤ Sa + 2 * |β| * ((n : ℝ) * (rms a * rms u)) + β ^ 2 * Su := by
    linarith
  have hSa_sq : Sa = (n : ℝ) * (rms a) ^ 2 := by
    rw [hSa_eq, rms_sq_eq_rmsSq]
  have hSu_sq : Su = (n : ℝ) * (rms u) ^ 2 := by
    rw [hSu_eq, rms_sq_eq_rmsSq]
  have hrhs : (rms a + |β| * rms u) ^ 2
      = (Sa + 2 * |β| * ((n : ℝ) * (rms a * rms u)) + β ^ 2 * Su)
        / (n : ℝ) := by
    rw [hSa_sq, hSu_sq]
    field_simp [hnR]
    rw [← sq_abs β]
    ring
  calc rmsSq (fun k => a k + β * u k)
      = (Sa + 2 * β * Sau + β ^ 2 * Su) / (n : ℝ) := hexp
    _ ≤ (Sa + 2 * |β| * ((n : ℝ) * (rms a * rms u)) + β ^ 2 * Su)
          / (n : ℝ) := div_le_div_of_nonneg_right hnum (le_of_lt hnpos)
    _ = (rms a + |β| * rms u) ^ 2 := hrhs.symm

theorem rms_add_scaled_le {n : ℕ} (hn : 1 ≤ n)
    (a u : Fin n → ℝ) (β : ℝ) :
    rms (fun k => a k + β * u k) ≤ rms a + |β| * rms u := by
  unfold rms
  have h := rmsSq_add_scaled_le hn a u β
  have hnonneg : 0 ≤ rms a + |β| * rms u :=
    add_nonneg (rms_nonneg a) (mul_nonneg (abs_nonneg β) (rms_nonneg u))
  calc Real.sqrt (rmsSq (fun k => a k + β * u k))
      ≤ Real.sqrt ((rms a + |β| * rms u) ^ 2) := Real.sqrt_le_sqrt h
    _ = rms a + |β| * rms u := Real.sqrt_sq hnonneg

theorem injectedMessage_rms_le {n m : ℕ} (hn : 1 ≤ n)
    (w : Fin m → ℝ) (v : Fin m → Fin n → ℝ) (β eps : ℝ)
    (heps : 0 < eps) :
    rms (injectedMessage w v β eps)
      ≤ rms (attnMessage w v) + |β| := by
  let u : Fin n → ℝ := normalizedResidual (residualMessage w v) eps
  have htri := rms_add_scaled_le hn (attnMessage w v) u β
  have hu : rms u ≤ 1 :=
    normalizedResidual_rms_le_one (residualMessage w v) eps heps
  have hmul : |β| * rms u ≤ |β| * 1 :=
    mul_le_mul_of_nonneg_left hu (abs_nonneg β)
  have hfun : injectedMessage w v β eps
      = fun k => attnMessage w v k + β * u k := by
    funext k
    rfl
  rw [hfun]
  calc rms (fun k => attnMessage w v k + β * u k)
      ≤ rms (attnMessage w v) + |β| * rms u := htri
    _ ≤ rms (attnMessage w v) + |β| * 1 := by linarith
    _ = rms (attnMessage w v) + |β| := by ring

theorem projected_residual_readout_rms_le {n m : ℕ} (hn : 1 ≤ n)
    (w : Fin m → ℝ) (v : Fin m → Fin n → ℝ) (β eps : ℝ)
    (heps : 0 < eps) (W : Fin n → Fin n → ℝ)
    (hW : (∑ k : Fin n, ∑ j : Fin n, (W k j) ^ 2) ≤ 1) :
    rms (fun k => ∑ j : Fin n, W k j * injectedMessage w v β eps j)
      ≤ rms (attnMessage w v) + |β| := by
  have hpre := injectedMessage_rms_le hn w v β eps heps
  have hWsq : rmsSq (fun k => ∑ j : Fin n, W k j * injectedMessage w v β eps j)
      ≤ 1 ^ 2 * rmsSq (injectedMessage w v β eps) :=
    rmsSq_frob_le_K W (injectedMessage w v β eps) 1 (by norm_num)
      (by simpa using hW)
  have hpost : rms (fun k => ∑ j : Fin n, W k j * injectedMessage w v β eps j)
      ≤ rms (injectedMessage w v β eps) := by
    unfold rms
    have hle : rmsSq (fun k => ∑ j, W k j * injectedMessage w v β eps j)
        ≤ rmsSq (injectedMessage w v β eps) := by
      simpa using hWsq
    exact Real.sqrt_le_sqrt hle
  exact le_trans hpost hpre

/-! ### RR-6 均匀 no-op 与非均匀 witness -/

theorem uniform_attention_no_residual_readout {n m : ℕ} (hm : 0 < m)
    (eps : ℝ) (heps : 0 < eps) (v : Fin m → Fin n → ℝ) (β : ℝ) :
    injectedMessage (fun _ : Fin m => (1 : ℝ) / (m : ℝ)) v β eps
      = attnMessage (fun _ : Fin m => (1 : ℝ) / (m : ℝ)) v := by
  funext k
  have hz : normalizedResidual
      (residualMessage (fun _ : Fin m => (1 : ℝ) / (m : ℝ)) v) eps k = 0 := by
    rw [uniform_normalizedResidual_zero hm eps heps v]
    rfl
  show attnMessage (fun _ : Fin m => (1 : ℝ) / (m : ℝ)) v k
      + β * normalizedResidual
          (residualMessage (fun _ : Fin m => (1 : ℝ) / (m : ℝ)) v) eps k
      = attnMessage (fun _ : Fin m => (1 : ℝ) / (m : ℝ)) v k
  rw [hz, mul_zero, add_zero]

theorem bdWeight_residualMessage_eq_sub {n m : ℕ} (hm : 0 < m)
    (c debias : Fin m → ℝ) (rho α : ℝ)
    (v : Fin m → Fin n → ℝ) (k : Fin n) :
    residualMessage (bdWeight c debias rho α) v k
      = attnMessage (bdWeight c debias rho α) v k - tokenMeanVec v k := by
  have : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  exact residualMessage_eq_sub (bdWeight c debias rho α) v
    (BD_prob_sum_one c debias rho α) k

theorem bdWeight_residual_readout_rms_le_one {n m : ℕ}
    (c debias : Fin m → ℝ) (rho α eps : ℝ) (heps : 0 < eps)
    (v : Fin m → Fin n → ℝ) :
    rms (normalizedResidual
      (residualMessage (bdWeight c debias rho α) v) eps) ≤ 1 :=
  normalizedResidual_rms_le_one
    (residualMessage (bdWeight c debias rho α) v) eps heps

theorem nonuniform_residual_witness :
    residualMessage
      (fun i : Fin 2 => if i = 0 then (0 : ℝ) else 1)
      (fun i : Fin 2 => fun _ : Fin 1 => if i = 0 then (0 : ℝ) else 1) 0
      = 1 / 2 := by
  unfold residualMessage centeredValue tokenMeanVec
  simp [Fin.sum_univ_two]
  norm_num

end

end DecoderSourceQueryReadResidualReadout
