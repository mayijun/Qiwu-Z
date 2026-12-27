import LeanMath.InfoTheory.PredictabilityGatedSpotAlignmentRefinements

/-!
# PGSA-NRS III：小有效样本门控校正、归一化能量尺度与相对退火起点（DEV §2.2.309）

对应 `math/dev.md` §2.2.309，回应 E015 GPU pilot 的 `pilot_fail_stop`：
1. EMA 权重与有效样本量界；
2. 岭回归有效自由度界、自由度校正 R² 与保守门控；
3. 归一化噪声份额、尺度不变性与权重上界；
4. 相对起点退火 `relAnneal` 的有界/单调/平移不变/微批不变与 resume 饱和反例；
5. 可选 held-out 双门取小的确定性上界（不形式化概率期望/泛化保证）。

所有命题均为有限维标量/有限和/抽象实内积空间上的确定性不等式；不声称
分布无偏、交叉拟合一致性、优化收敛、语义/decoder 收益或 GPU 收益。
-/

namespace PredictabilityGatedSpotAlignmentScaleCorrections

open scoped BigOperators
open PredictabilityDecomposedTarget PredictabilityGatedSpotAlignment

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ### 1. EMA 权重与有效样本量 -/

/-- 单位样本、每步权重 `n` 的 EMA 权重递推 `w_{t+1}=β w_t+n`，`w_0=0`。 -/
def emaWeightN (β n : ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => β * emaWeightN β n t + n

/-- 闭式：`w_t = n (1-β^t)/(1-β)`（`β≠1`）。 -/
theorem emaWeightN_eq (β n : ℝ) (hβ : β ≠ 1) (t : ℕ) :
    emaWeightN β n t = n * (1 - β ^ t) / (1 - β) := by
  induction t with
  | zero => simp [emaWeightN]
  | succ t ih =>
      have h1 : 1 - β ≠ 0 := sub_ne_zero.mpr (Ne.symm hβ)
      simp only [emaWeightN, ih, pow_succ]
      field_simp [h1]
      ring

/-- EMA 权重非负。 -/
theorem emaWeightN_nonneg (β n : ℝ) (hβ0 : 0 ≤ β) (hβ1 : β < 1)
    (hn : 0 ≤ n) (t : ℕ) : 0 ≤ emaWeightN β n t := by
  have hβne : β ≠ 1 := ne_of_lt hβ1
  have hden : 0 < 1 - β := by linarith
  rw [emaWeightN_eq β n hβne t]
  have hpow_le : β ^ t ≤ 1 := pow_le_one₀ hβ0 (le_of_lt hβ1)
  exact div_nonneg (mul_nonneg hn (by linarith)) hden.le

/-- EMA 权重上界：`w_t ≤ n/(1-β)`（`0≤β<1`）。 -/
theorem emaWeightN_le (β n : ℝ) (hβ0 : 0 ≤ β) (hβ1 : β < 1)
    (hn : 0 ≤ n) (t : ℕ) : emaWeightN β n t ≤ n / (1 - β) := by
  have hβne : β ≠ 1 := ne_of_lt hβ1
  have hden : 0 < 1 - β := by linarith
  rw [emaWeightN_eq β n hβne t]
  have hpow : 0 ≤ β ^ t := pow_nonneg hβ0 t
  have hnum : n * (1 - β ^ t) ≤ n := by
    simpa using mul_le_mul_of_nonneg_left (show 1 - β ^ t ≤ 1 by linarith) hn
  exact div_le_div_of_nonneg_right hnum hden.le

/-- 指数权重有限样本 Kish 有效样本量（按 `∑β^k` 权重归一化后的
`(∑w)^2/∑w^2`）。 -/
def kishEffective (β : ℝ) (t : ℕ) : ℝ :=
  (∑ k ∈ Finset.range t, β ^ k) ^ 2 /
    (∑ k ∈ Finset.range t, (β ^ k) ^ 2)

private lemma sum_sq_pow_eq (β : ℝ) (t : ℕ) :
    (∑ k ∈ Finset.range t, (β ^ k) ^ 2) =
      ∑ k ∈ Finset.range t, (β ^ 2) ^ k := by
  apply Finset.sum_congr rfl
  intro k _
  rw [sq, ← pow_add]
  have h2 : k + k = 2 * k := by ring
  rw [h2, ← pow_mul]

/-- 指数权重 Kish 有效样本量闭式（`t≥1`、`0≤β<1`）：
`n_eff = (1+β)/(1-β) · (1-β^t)/(1+β^t)`。 -/
theorem kishEffective_eq (β : ℝ) (hβ0 : 0 ≤ β) (hβ1 : β < 1)
    (t : ℕ) (ht : 1 ≤ t) :
    kishEffective β t =
      (1 + β) / (1 - β) * ((1 - β ^ t) / (1 + β ^ t)) := by
  have hβne : β ≠ 1 := ne_of_lt hβ1
  have hβ2ne : β ^ 2 ≠ 1 := by
    have hβsq : β ^ 2 < 1 := by nlinarith
    exact ne_of_lt hβsq
  have hden1 : 1 - β ≠ 0 := sub_ne_zero.mpr (Ne.symm hβne)
  have hden2 : 1 - β ^ 2 ≠ 0 := by
    have : β ^ 2 < 1 := by nlinarith
    linarith
  have hden3 : 1 + β ≠ 0 := by linarith
  have hpowlt : β ^ t < 1 := by
    have hle : β ^ t ≤ β := by
      rcases lt_or_eq_of_le hβ0 with hβpos | hβ0eq
      · have hpow_le : β ^ t ≤ β ^ 1 := by
          exact pow_le_pow_of_le_one hβ0 (le_of_lt hβ1) ht
        simpa using hpow_le
      · subst hβ0eq
        have htpos : 0 < t := by omega
        simp [zero_pow (ne_of_gt htpos)]
    exact lt_of_le_of_lt hle hβ1
  have hsum1 : (∑ k ∈ Finset.range t, β ^ k) = (1 - β ^ t) / (1 - β) := by
    rw [geom_sum_eq hβne t]
    field_simp [hden1]
    ring
  have hsum2 : (∑ k ∈ Finset.range t, (β ^ 2) ^ k) =
      (1 - (β ^ 2) ^ t) / (1 - β ^ 2) := by
    rw [geom_sum_eq hβ2ne t]
    field_simp [hden2]
    ring
  have hsq : (β ^ 2) ^ t = (β ^ t) ^ 2 := by
    rw [← pow_mul, ← pow_mul, mul_comm]
  unfold kishEffective
  rw [sum_sq_pow_eq, hsum1, hsum2, hsq]
  have hfac : 1 - (β ^ t) ^ 2 = (1 - β ^ t) * (1 + β ^ t) := by ring
  have hpow_nonneg : 0 ≤ β ^ t := pow_nonneg hβ0 t
  have hpow_nonneg : 0 ≤ β ^ t := pow_nonneg hβ0 t
  have h1mt : 1 - β ^ t ≠ 0 := by linarith
  have h1pt : 1 + β ^ t ≠ 0 := by linarith
  rw [hfac]
  field_simp [hden1, hden2, h1mt, h1pt]
  ring

/-- 有限样本 Kish 有效样本量不超过指数权重极限上界 `(1+β)/(1-β)`。 -/
theorem kishEffective_le (β : ℝ) (hβ0 : 0 ≤ β) (hβ1 : β < 1)
    (t : ℕ) (ht : 1 ≤ t) :
    kishEffective β t ≤ (1 + β) / (1 - β) := by
  rw [kishEffective_eq β hβ0 hβ1 t ht]
  have hpow_nonneg : 0 ≤ β ^ t := pow_nonneg hβ0 t
  have hden_pos : 0 < 1 + β ^ t := by linarith
  have hratio : (1 - β ^ t) / (1 + β ^ t) ≤ 1 := by
    rw [div_le_one hden_pos]
    linarith
  have hpre : 0 ≤ (1 + β) / (1 - β) := by
    have h1 : 0 < 1 - β := by linarith
    exact div_nonneg (by linarith) h1.le
  calc
    (1 + β) / (1 - β) * ((1 - β ^ t) / (1 + β ^ t))
        ≤ (1 + β) / (1 - β) * 1 :=
          mul_le_mul_of_nonneg_left hratio hpre
    _ = (1 + β) / (1 - β) := by ring

/-! ### 2. 岭回归有效自由度与自由度校正 R² -/

/-- 岭回归有效自由度 `df(λ)=∑ σ_i/(σ_i+λ)`（`σ_i` 为协方差特征值）。 -/
def ridgeDf {ι : Type*} (s : Finset ι) (σ : ι → ℝ) (lam : ℝ) : ℝ :=
  ∑ i ∈ s, σ i / (σ i + lam)

/-- 有效自由度非负。 -/
theorem ridgeDf_nonneg {ι : Type*} (s : Finset ι) (σ : ι → ℝ)
    (hσ : ∀ i ∈ s, 0 ≤ σ i) (lam : ℝ) (hlam : 0 < lam) :
    0 ≤ ridgeDf s σ lam := by
  unfold ridgeDf
  exact Finset.sum_nonneg fun i hi =>
    div_nonneg (hσ i hi) (add_nonneg (hσ i hi) hlam.le)

/-- `df(λ) ≤ tr(C)/λ`（因 `σ/(σ+λ) ≤ σ/λ`）。 -/
theorem ridgeDf_le_sum_div {ι : Type*} (s : Finset ι) (σ : ι → ℝ)
    (hσ : ∀ i ∈ s, 0 ≤ σ i) (lam : ℝ) (hlam : 0 < lam) :
    ridgeDf s σ lam ≤ (∑ i ∈ s, σ i) / lam := by
  unfold ridgeDf
  have hsumdiv : (∑ i ∈ s, σ i) / lam = ∑ i ∈ s, σ i / lam :=
    Finset.sum_div s σ lam
  rw [hsumdiv]
  apply Finset.sum_le_sum
  intro i hi
  have hpos : 0 < σ i + lam := add_pos_of_nonneg_of_pos (hσ i hi) hlam
  field_simp [ne_of_gt hpos, ne_of_gt hlam]
  nlinarith [hσ i hi]

/-- 迹为零时岭自由度为零。 -/
theorem ridgeDf_eq_zero_of_sum_zero {ι : Type*} (s : Finset ι) (σ : ι → ℝ)
    (hσ : ∀ i ∈ s, 0 ≤ σ i) (hsum : ∑ i ∈ s, σ i = 0) (lam : ℝ) :
    ridgeDf s σ lam = 0 := by
  unfold ridgeDf
  apply Finset.sum_eq_zero
  intro i hi
  have hle : σ i ≤ ∑ j ∈ s, σ j := by
    exact Finset.single_le_sum (fun j hj => hσ j hj) hi
  have hzi : σ i = 0 := by linarith [hσ i hi]
  simp [hzi]

/-- 取 `λ = γ·tr(C)/n`（`γ>0`）时 `df ≤ n/γ`。 -/
theorem ridgeDf_le_of_scale {ι : Type*} (s : Finset ι) (σ : ι → ℝ)
    (hσ : ∀ i ∈ s, 0 ≤ σ i) {γ n : ℝ} (hγ : 0 < γ) (hn : 0 < n)
    (hS : 0 < ∑ i ∈ s, σ i) :
    ridgeDf s σ (γ * (∑ i ∈ s, σ i) / n) ≤ n / γ := by
  have hlam : 0 < γ * (∑ i ∈ s, σ i) / n :=
    div_pos (mul_pos hγ hS) hn
  have h := ridgeDf_le_sum_div s σ hσ (γ * (∑ i ∈ s, σ i) / n) hlam
  have heq : (∑ i ∈ s, σ i) / (γ * (∑ i ∈ s, σ i) / n) = n / γ := by
    have hSne : (∑ i ∈ s, σ i) ≠ 0 := ne_of_gt hS
    field_simp [hSne, ne_of_gt hγ, ne_of_gt hn]
  rw [heq] at h
  exact h

/-- 自由度校正 R²：`R²_adj = max(0, 1 - (1-R²)(n-1)/(n-df-1))`。 -/
def adjR2 (n df r : ℝ) : ℝ :=
  max 0 (1 - (1 - r) * (n - 1) / (n - df - 1))

/-- 自由度校正 R² 非负。 -/
theorem adjR2_nonneg (n df r : ℝ) : 0 ≤ adjR2 n df r :=
  le_max_left _ _

/-- 自由度校正 R² 不超过 1（`0≤r≤1`、`df≥0`、`n>df+1`）。 -/
theorem adjR2_le_one (n df r : ℝ) (_hr0 : 0 ≤ r) (hr1 : r ≤ 1)
    (hdf : 0 ≤ df) (hden : 0 < n - df - 1) : adjR2 n df r ≤ 1 := by
  unfold adjR2
  apply max_le
  · norm_num
  · have hn1 : 0 ≤ n - 1 := by linarith
    have hfac : 0 ≤ (1 - r) * (n - 1) / (n - df - 1) := by
      exact div_nonneg (mul_nonneg (by linarith) hn1) hden.le
    linarith

/-- 自由度校正 R² 是原始 R² 的保守下界（`0≤r≤1`、`df≥0`、`n>df+1`）。 -/
theorem adjR2_le_self (n df r : ℝ) (hr0 : 0 ≤ r) (hr1 : r ≤ 1)
    (hdf : 0 ≤ df) (hden : 0 < n - df - 1) : adjR2 n df r ≤ r := by
  unfold adjR2
  apply max_le hr0
  have hn1_pos : 0 < n - 1 := by linarith
  have hratio : (1 : ℝ) ≤ (n - 1) / (n - df - 1) := by
    rw [le_div_iff₀ hden]
    linarith
  have h1mr : 0 ≤ 1 - r := by linarith
  have hmul : 1 - r ≤ (1 - r) * ((n - 1) / (n - df - 1)) := by
    calc
      1 - r = (1 - r) * 1 := by ring
      _ ≤ (1 - r) * ((n - 1) / (n - df - 1)) :=
        mul_le_mul_of_nonneg_left hratio h1mr
  have : (1 - r) * (n - 1) / (n - df - 1) =
      (1 - r) * ((n - 1) / (n - df - 1)) := by ring
  linarith

/-- 自由度校正 R² 对原始 R² 单调非降。 -/
theorem adjR2_mono (n df r1 r2 : ℝ) (h12 : r1 ≤ r2)
    (hdf : 0 ≤ df) (hden : 0 < n - df - 1) : adjR2 n df r1 ≤ adjR2 n df r2 := by
  unfold adjR2
  apply max_le_max_left
  have hn1 : 0 ≤ n - 1 := by linarith
  have hfac : 0 ≤ (n - 1) / (n - df - 1) :=
    div_nonneg hn1 hden.le
  have hlin : 1 - (1 - r1) * ((n - 1) / (n - df - 1)) ≤
      1 - (1 - r2) * ((n - 1) / (n - df - 1)) := by
    have : (1 - r2) * ((n - 1) / (n - df - 1)) ≤
        (1 - r1) * ((n - 1) / (n - df - 1)) := by
      exact mul_le_mul_of_nonneg_right (by linarith) hfac
    linarith
  have heq1 : (1 - r1) * (n - 1) / (n - df - 1) =
      (1 - r1) * ((n - 1) / (n - df - 1)) := by ring
  have heq2 : (1 - r2) * (n - 1) / (n - df - 1) =
      (1 - r2) * ((n - 1) / (n - df - 1)) := by ring
  linarith

/-- 自由度校正移除的乐观量不超过 `df/(n-df-1)`。 -/
theorem adjR2_optimism_le (n df r : ℝ) (hr0 : 0 ≤ r) (hr1 : r ≤ 1)
    (hdf : 0 ≤ df) (hden : 0 < n - df - 1) :
    r - adjR2 n df r ≤ df / (n - df - 1) := by
  let f : ℝ := (n - 1) / (n - df - 1)
  let q : ℝ := 1 - (1 - r) * f
  have hf_nonneg : 0 ≤ f := by
    dsimp [f]
    exact div_nonneg (by linarith) hden.le
  have hf_one : 1 ≤ f := by
    dsimp [f]
    rw [le_div_iff₀ hden]
    linarith
  have hf_sub : f - 1 = df / (n - df - 1) := by
    dsimp [f]
    field_simp [ne_of_gt hden]
    ring
  have hq_def : 1 - (1 - r) * (n - 1) / (n - df - 1) = q := by
    dsimp [q, f]
    ring
  unfold adjR2
  rw [hq_def]
  by_cases hq : 0 ≤ q
  · rw [max_eq_right hq]
    have hdiff : r - q = (1 - r) * (f - 1) := by
      dsimp [q]
      ring
    rw [hdiff, hf_sub]
    have h1mr : 0 ≤ 1 - r := by linarith
    have hle1 : 1 - r ≤ 1 := by linarith
    have hdiv_nonneg : 0 ≤ df / (n - df - 1) :=
      div_nonneg hdf hden.le
    have hmul : (1 - r) * (df / (n - df - 1)) ≤
        1 * (df / (n - df - 1)) :=
      mul_le_mul_of_nonneg_right hle1 hdiv_nonneg
    simpa using hmul
  · have hqneg : q < 0 := lt_of_not_ge hq
    rw [max_eq_left (le_of_lt hqneg)]
    have hf_lt : 1 < (1 - r) * f := by
      dsimp [q] at hqneg
      linarith
    have hf_def : f = (n - 1) / (n - df - 1) := rfl
    rw [hf_def] at hf_lt
    have hcross : n - df - 1 < (1 - r) * (n - 1) := by
      have hpos : 0 < n - df - 1 := hden
      have htmp : 1 * (n - df - 1) <
          ((1 - r) * ((n - 1) / (n - df - 1))) * (n - df - 1) :=
        mul_lt_mul_of_pos_right hf_lt hpos
      have hcancel : ((1 - r) * ((n - 1) / (n - df - 1))) * (n - df - 1) =
          (1 - r) * (n - 1) := by
        field_simp [ne_of_gt hpos]
      rw [hcancel] at htmp
      linarith
    have hden1 : 0 < n - 1 := by linarith
    have hr_lt : r < df / (n - 1) := by
      rw [lt_div_iff₀ hden1]
      nlinarith
    have hratio : df / (n - 1) ≤ df / (n - df - 1) := by
      field_simp [ne_of_gt hden1, ne_of_gt hden]
      nlinarith [hdf, mul_nonneg hdf hdf]
    linarith

/-- 用自由度校正后的 R² 计算门控，得到不超过原始门的保守门。 -/
theorem correctedGate_le_gate (c n df r : ℝ) (hc : 0 < c)
    (hr0 : 0 ≤ r) (hr1 : r ≤ 1) (hdf : 0 ≤ df) (hden : 0 < n - df - 1) :
    gate c (adjR2 n df r) ≤ gate c r := by
  exact gate_monotone c hc (adjR2_le_self n df r hr0 hr1 hdf hden)

/-- 自由度校正后的门仍在 `[0,1]`。 -/
theorem correctedGate_bounds (c n df r : ℝ) :
    0 ≤ gate c (adjR2 n df r) ∧ gate c (adjR2 n df r) ≤ 1 :=
  ⟨gate_nonneg _ _, gate_le_one _ _⟩

/-- held-out 双门取小：结果不超过训练门（仅确定性上界，不形式化概率期望）。 -/
theorem heldoutMinGate_le_train (c gTrain gVal : ℝ) :
    min (gate c gTrain) (gate c gVal) ≤ gate c gTrain :=
  min_le_left _ _

/-! ### 3. 归一化噪声份额与权重上界 -/

/-- 无 eps 的噪声份额 `‖Tx‖²/‖x‖²`（`x≠0`）。 -/
def noiseShare (T : E →L[ℝ] E) (x : E) : ℝ :=
  ‖T x‖ ^ 2 / ‖x‖ ^ 2

/-- 噪声份额非负。 -/
theorem noiseShare_nonneg (T : E →L[ℝ] E) (x : E) : 0 ≤ noiseShare T x :=
  div_nonneg (sq_nonneg _) (sq_nonneg _)

/-- 噪声份额对非零缩放不变：`noiseShare T (c•x) = noiseShare T x`。 -/
theorem noiseShare_smul (T : E →L[ℝ] E) (x : E) {c : ℝ} (hc : c ≠ 0) :
    noiseShare T (c • x) = noiseShare T x := by
  unfold noiseShare
  have h1 : T (c • x) = c • T x := map_smul T c x
  rw [h1, norm_smul, norm_smul]
  simp only [Real.norm_eq_abs, mul_pow, sq_abs]
  have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 hc
  field_simp [hc2]

/-- 正交投影下噪声份额不超过 1（`x≠0`）。 -/
theorem noiseShare_le_one (T : E →L[ℝ] E) (hT : IsOrthProj T) (x : E)
    (hx : x ≠ 0) : noiseShare T x ≤ 1 := by
  unfold noiseShare
  have hden : 0 < ‖x‖ ^ 2 := sq_pos_of_ne_zero (norm_ne_zero_iff.mpr hx)
  rw [div_le_one hden]
  have hle : ‖T x‖ ≤ ‖x‖ := norm_proj_le T hT.1 hT.2 x
  exact pow_le_pow_left₀ (norm_nonneg _) hle 2

/-- 带 eps 的噪声份额 `‖Tx‖²/(‖x‖²+eps)`（实现用 eps>0 防除零）。 -/
def noiseShareEps (T : E →L[ℝ] E) (eps : ℝ) (x : E) : ℝ :=
  ‖T x‖ ^ 2 / (‖x‖ ^ 2 + eps)

/-- 带 eps 噪声份额非负（`eps≥0`）。 -/
theorem noiseShareEps_nonneg (T : E →L[ℝ] E) (eps : ℝ) (heps : 0 ≤ eps)
    (x : E) : 0 ≤ noiseShareEps T eps x := by
  unfold noiseShareEps
  exact div_nonneg (sq_nonneg _) (by positivity)

/-- 正交投影下带 eps 噪声份额不超过 1（`eps>0`）。 -/
theorem noiseShareEps_le_one (T : E →L[ℝ] E) (hT : IsOrthProj T)
    (eps : ℝ) (heps : 0 < eps) (x : E) :
    noiseShareEps T eps x ≤ 1 := by
  unfold noiseShareEps
  have hden : 0 < ‖x‖ ^ 2 + eps := by positivity
  rw [div_le_one hden]
  have hle : ‖T x‖ ≤ ‖x‖ := norm_proj_le T hT.1 hT.2 x
  have hsq : ‖T x‖ ^ 2 ≤ ‖x‖ ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hle 2
  linarith

/-- 收缩增益 `2λ-λ²` 在 `λ∈[0,1]` 上属于 `[0,1]`。 -/
theorem shrinkGain_bounds (lam : ℝ) (h0 : 0 ≤ lam) (h1 : lam ≤ 1) :
    0 ≤ 2 * lam - lam ^ 2 ∧ 2 * lam - lam ^ 2 ≤ 1 := by
  constructor <;> nlinarith

/-- 未归一化噪声能量的缩放：`‖T(c•x)‖² = c²‖Tx‖²`。 -/
theorem noiseEnergy_smul (T : E →L[ℝ] E) (x : E) (c : ℝ) :
    ‖T (c • x)‖ ^ 2 = c ^ 2 * ‖T x‖ ^ 2 := by
  rw [map_smul, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]

/-- 归一化 shrink 损失上界：`noise_w (2λ-λ²) noiseShareEps ≤ noise_w`。 -/
theorem normalizedShrinkLoss_le (T : E →L[ℝ] E) (hT : IsOrthProj T)
    (eps lam noiseW : ℝ) (heps : 0 < eps)
    (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1) (hw : 0 ≤ noiseW) (x : E) :
    noiseW * (2 * lam - lam ^ 2) * noiseShareEps T eps x ≤ noiseW := by
  have hg := shrinkGain_bounds lam hlam0 hlam1
  have hs0 := noiseShareEps_nonneg T eps heps.le x
  have hs1 := noiseShareEps_le_one T hT eps heps x
  have hmul : (2 * lam - lam ^ 2) * noiseShareEps T eps x ≤ 1 := by
    have h := mul_le_mul hg.2 hs1 hs0 (by norm_num : (0 : ℝ) ≤ 1)
    simpa using h
  calc
    noiseW * (2 * lam - lam ^ 2) * noiseShareEps T eps x
        = noiseW * ((2 * lam - lam ^ 2) * noiseShareEps T eps x) := by ring
    _ ≤ noiseW * 1 := mul_le_mul_of_nonneg_left hmul hw
    _ = noiseW := by ring

/-! ### 4. 相对起点退火 -/

/-- 相对起点退火：`η = clip((step-start)/T, 0, 1)`（`T≤0` 时取 1）。 -/
def relAnneal (start step T : ℝ) : ℝ :=
  if T ≤ 0 then 1 else max 0 (min 1 ((step - start) / T))

/-- 绝对 step 退火（旧实现语义）：`clip(step/T,0,1)`。 -/
def absAnneal (step T : ℝ) : ℝ :=
  if T ≤ 0 then 1 else max 0 (min 1 (step / T))

/-- 相对退火有界于 `[0,1]`（`T>0`）。 -/
theorem relAnneal_bounds (start step T : ℝ) (hT : 0 < T) :
    0 ≤ relAnneal start step T ∧ relAnneal start step T ≤ 1 := by
  unfold relAnneal
  rw [ite_eq_right (not_le.mpr hT)]
  constructor
  · exact le_max_left _ _
  · apply max_le
    · norm_num
    · exact min_le_left _ _

/-- 相对退火在起点为 0（`T>0`）。 -/
theorem relAnneal_zero_at_start (start T : ℝ) (hT : 0 < T) :
    relAnneal start start T = 0 := by
  unfold relAnneal
  rw [ite_eq_right (not_le.mpr hT)]
  have h0 : (start - start) / T = 0 := by ring
  rw [h0]
  simp

/-- 相对退火在 `step ≥ start + T` 时达到 1（`T>0`）。 -/
theorem relAnneal_one_of_ge (start step T : ℝ) (hT : 0 < T)
    (h : start + T ≤ step) : relAnneal start step T = 1 := by
  unfold relAnneal
  rw [ite_eq_right (not_le.mpr hT)]
  have hge : (1 : ℝ) ≤ (step - start) / T := by
    rw [le_div_iff₀ hT]
    linarith
  have hmin : min 1 ((step - start) / T) = 1 := min_eq_left hge
  rw [hmin]
  simp

/-- 相对退火对 step 单调非降（`T>0`）。 -/
theorem relAnneal_monotone_step (start step1 step2 T : ℝ) (hT : 0 < T)
    (h : step1 ≤ step2) :
    relAnneal start step1 T ≤ relAnneal start step2 T := by
  unfold relAnneal
  rw [ite_eq_right (not_le.mpr hT), ite_eq_right (not_le.mpr hT)]
  have hdiv : (step1 - start) / T ≤ (step2 - start) / T := by
    exact div_le_div_of_nonneg_right (by linarith) hT.le
  exact max_le_max_left 0 (min_le_min_left 1 hdiv)

/-- 相对退火对 `(start, step)` 同步平移不变。 -/
theorem relAnneal_translation_invariant (start step T s : ℝ) :
    relAnneal (start + s) (step + s) T = relAnneal start step T := by
  unfold relAnneal
  have hdiff : (step + s) - (start + s) = step - start := by ring
  rw [hdiff]

/-- 微批步与优化器步一致：`g>0` 时
`relAnneal (g·start) (g·step) (g·T) = relAnneal start step T`。 -/
theorem relAnneal_microbatch_invariant (start step T g : ℝ)
    (hT : 0 < T) (hg : 0 < g) :
    relAnneal (g * start) (g * step) (g * T) = relAnneal start step T := by
  unfold relAnneal
  rw [ite_eq_right (not_le.mpr (mul_pos hg hT)), ite_eq_right (not_le.mpr hT)]
  have hratio : (g * step - g * start) / (g * T) = (step - start) / T := by
    field_simp [ne_of_gt hg, ne_of_gt hT]
  rw [hratio]

/-- resume 饱和反例：当 `0 < T ≤ start` 时，绝对退火在 start 已为 1，
而相对退火在 start 为 0。 -/
theorem absAnneal_resume_saturated (start T : ℝ) (hT : 0 < T)
    (hTs : T ≤ start) :
    absAnneal start T = 1 ∧ relAnneal start start T = 0 := by
  constructor
  · unfold absAnneal
    rw [ite_eq_right (not_le.mpr hT)]
    have hge : (1 : ℝ) ≤ start / T := by
      rw [le_div_iff₀ hT]
      linarith
    have hmin : min 1 (start / T) = 1 := min_eq_left hge
    rw [hmin]
    simp
  · exact relAnneal_zero_at_start start T hT

end

end PredictabilityGatedSpotAlignmentScaleCorrections
