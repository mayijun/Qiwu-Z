import Mathlib

/-!
# 可预测性分层训练目标（PSO-Loss v1）的有限代数与梯度掩码脊柱（DEV §2.2.312）

对应 `math/dev.md` §2.2.312。本文件形式化“共享可预测 / 同模态私有可预测 / 不可预测残差”
三层权重、逐位置加权 CE、残差 stop-grad 梯度掩码、归一化截断与 B=1 良定义的有限代数核心：

设 `p = p_cross ∈ [0,1]`（跨模态可预测性）、`q = p_same ∈ [0,1]`（同模态可预测性），定义
- 共享权重 `a = p`；
- 私有权重 `b = (1 - p) q`；
- 残差权重 `r = (1 - p)(1 - q)`。

核心结论：
- `weights_nonneg` / `weights_partition`：三层权重非负且 `a + b + r = 1`（概率单纯形）；
- `weights_extreme_shared` / `weights_extreme_private` / `weights_extreme_residual`：退化边界；
- `shared_mono_p` / `private_antitone_p` / `residual_antitone_p` /
  `private_mono_q` / `residual_antitone_q`：可预测性提高把权重从残差/私有移向共享；
- `clip01_mem` / `entropyGain_mem` / `entropyGain_zero_of_no_gain` /
  `entropyGain_antitone_hcond`：熵增益可预测性标量在 `[0,1]`、无增益为 0、随条件熵上升不增；
- `weightedCE_nonneg` / `zero_weight_term` / `zero_weight_deriv_zero`：加权 CE 非负、
  零权重位置损失与梯度贡献为 0；
- `residual_grad_z` / `residual_grad_z_masked` /
  `residual_grad_z_masked_zero_of_residual` / `residual_grad_z_masked_zero_of_private` /
  `residual_grad_decoder`：残差项对 `Z` 的梯度按 `stopgradMask r = 1 - r` 掩码后，
  在残差（`r = 1`）或共享/私有（`r = 0`）边界精确为 0，同时 decoder 梯度保留；
- `stopgradMask_mem` / `stopgradMask_eq_predictable` / `predictable_eq_one_sub_residual`：
  `p_e = a + b = 1 - r` 与梯度掩码一致；
- `cappedWeight_nonneg` / `cappedWeight_le` / `cappedWeight_eq_of_le` / `safeDiv_zero_den` /
  `safeDiv_nonneg`：归一化/截断有界与空分母安全；
- `weights_eq_of_summary_eq`：权重只依赖条件熵摘要，不依赖目标 token；
- `perPositionLoss_nonneg` / `sampleLoss_eq_sum` / `batchMean_singleton` / `batchMean_nonneg`：
  逐位置损失、单样本损失与 B=1 平均良定义（无 batch 统计依赖）；
- `all_shared_weight_one` / `all_shared_recovers_old_ce`：全共享且无截断时退化为旧 dense CE。

**不形式化**：条件熵的估计一致性/校准、参考预测器质量、优化收敛、泛化、真实 CE 下降、
主门指标的统计显著性/MDE、GPU 性能与三档缩放；这些属于 `math/dev.md` §2.2.312 的
只读审计 A、协议实现 D 与预注册门禁，不由此文件声称。
-/

namespace PredictabilityStratifiedObjective

open scoped BigOperators

noncomputable section

/-- 0–1 截断。 -/
def clip01 (x : ℝ) : ℝ := max 0 (min 1 x)

theorem clip01_mem (x : ℝ) : 0 ≤ clip01 x ∧ clip01 x ≤ 1 := by
  unfold clip01
  constructor
  · exact le_max_left 0 _
  · exact max_le (by norm_num) (min_le_left 1 x)

theorem clip01_zero : clip01 0 = 0 := by
  unfold clip01
  norm_num

theorem clip01_mono {x y : ℝ} (h : x ≤ y) : clip01 x ≤ clip01 y := by
  unfold clip01
  exact max_le_max le_rfl (min_le_min le_rfl h)

/-- 归一化熵增益（可预测性标量）：`clip01 ((H_prior - H_cond) / max H_prior eps)`。 -/
def entropyGain (hPrior hCond eps : ℝ) : ℝ :=
  clip01 ((hPrior - hCond) / max hPrior eps)

theorem entropyGain_mem (hPrior hCond eps : ℝ) :
    0 ≤ entropyGain hPrior hCond eps ∧ entropyGain hPrior hCond eps ≤ 1 :=
  clip01_mem _

theorem entropyGain_zero_of_no_gain {hPrior hCond eps : ℝ} (heq : hPrior = hCond)
    (heps : 0 < eps) : entropyGain hPrior hCond eps = 0 := by
  unfold entropyGain
  have hden : max hPrior eps ≠ 0 := by
    have hpos : 0 < max hPrior eps := lt_of_lt_of_le heps (le_max_right _ _)
    exact ne_of_gt hpos
  have hnum : hPrior - hCond = 0 := by linarith
  rw [hnum, zero_div]
  exact clip01_zero

theorem entropyGain_antitone_hcond {hPrior hCond1 hCond2 eps : ℝ}
    (heps : 0 < eps) (hle : hCond1 ≤ hCond2) :
    entropyGain hPrior hCond2 eps ≤ entropyGain hPrior hCond1 eps := by
  unfold entropyGain
  apply clip01_mono
  have hden : 0 < max hPrior eps := lt_of_lt_of_le heps (le_max_right _ _)
  have hnum : hPrior - hCond2 ≤ hPrior - hCond1 := by linarith
  exact div_le_div_of_nonneg_right hnum (le_of_lt hden)

/-- 共享可预测权重 `a = p`。 -/
def sharedWeight (p : ℝ) : ℝ := p

/-- 同模态私有可预测权重 `b = (1 - p) q`。 -/
def privateWeight (p q : ℝ) : ℝ := (1 - p) * q

/-- 不可预测残差权重 `r = (1 - p)(1 - q)`。 -/
def residualWeight (p q : ℝ) : ℝ := (1 - p) * (1 - q)

theorem weights_nonneg {p q : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hq0 : 0 ≤ q)
    (hq1 : q ≤ 1) :
    0 ≤ sharedWeight p ∧ 0 ≤ privateWeight p q ∧ 0 ≤ residualWeight p q := by
  refine ⟨hp0, ?_, ?_⟩
  · unfold privateWeight
    exact mul_nonneg (by linarith) hq0
  · unfold residualWeight
    exact mul_nonneg (by linarith) (by linarith)

theorem weights_partition (p q : ℝ) :
    sharedWeight p + privateWeight p q + residualWeight p q = 1 := by
  unfold sharedWeight privateWeight residualWeight
  ring

theorem weights_extreme_shared (q : ℝ) :
    sharedWeight 1 = 1 ∧ privateWeight 1 q = 0 ∧ residualWeight 1 q = 0 := by
  unfold sharedWeight privateWeight residualWeight
  norm_num

theorem weights_extreme_private :
    sharedWeight 0 = 0 ∧ privateWeight 0 1 = 1 ∧ residualWeight 0 1 = 0 := by
  unfold sharedWeight privateWeight residualWeight
  norm_num

theorem weights_extreme_residual :
    sharedWeight 0 = 0 ∧ privateWeight 0 0 = 0 ∧ residualWeight 0 0 = 1 := by
  unfold sharedWeight privateWeight residualWeight
  norm_num

theorem shared_mono_p {p1 p2 : ℝ} (h : p1 ≤ p2) :
    sharedWeight p1 ≤ sharedWeight p2 := h

theorem private_antitone_p {p1 p2 q : ℝ} (h : p1 ≤ p2) (hq0 : 0 ≤ q) :
    privateWeight p2 q ≤ privateWeight p1 q := by
  unfold privateWeight
  nlinarith

theorem residual_antitone_p {p1 p2 q : ℝ} (h : p1 ≤ p2) (hq1 : q ≤ 1) :
    residualWeight p2 q ≤ residualWeight p1 q := by
  unfold residualWeight
  nlinarith

theorem private_mono_q {p q1 q2 : ℝ} (h : q1 ≤ q2) (hp1 : p ≤ 1) :
    privateWeight p q1 ≤ privateWeight p q2 := by
  unfold privateWeight
  nlinarith

theorem residual_antitone_q {p q1 q2 : ℝ} (h : q1 ≤ q2) (hp1 : p ≤ 1) :
    residualWeight p q2 ≤ residualWeight p q1 := by
  unfold residualWeight
  nlinarith

theorem predictable_eq_one_sub_residual (p q : ℝ) :
    sharedWeight p + privateWeight p q = 1 - residualWeight p q := by
  unfold sharedWeight privateWeight residualWeight
  ring

/-- 零权重位置的单点 CE 项为 0。 -/
theorem zero_weight_term (w ce : ℝ) (hw : w = 0) : w * ce = 0 := by
  simp [hw]

/-- 有限加权 CE 和非负。 -/
theorem weightedCE_nonneg {ι : Type*} (s : Finset ι) (w ce : ι → ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hce : ∀ i ∈ s, 0 ≤ ce i) :
    0 ≤ ∑ i ∈ s, w i * ce i := by
  exact Finset.sum_nonneg fun i hi => mul_nonneg (hw i hi) (hce i hi)

/-- 零权重位置对线性 CE 项的导数贡献为 0。 -/
theorem zero_weight_deriv_zero (w ce : ℝ) (hw : w = 0) :
    HasDerivAt (fun x : ℝ => w * x) 0 ce := by
  simpa [hw] using (hasDerivAt_id ce).const_mul w

/-- 逐位置损失定义（无 batch 参数）。 -/
def perPositionLoss (w ce : ℝ) : ℝ := w * ce

theorem perPositionLoss_nonneg {w ce : ℝ} (hw : 0 ≤ w) (hce : 0 ≤ ce) :
    0 ≤ perPositionLoss w ce := mul_nonneg hw hce

theorem sampleLoss_eq_sum {ι : Type*} (s : Finset ι) (w ce : ι → ℝ) :
    (∑ i ∈ s, perPositionLoss (w i) (ce i)) = ∑ i ∈ s, w i * ce i := by
  rfl

/-- 批平均；B=1 时退化为单样本损失。 -/
def batchMean {β : Type*} (b : Finset β) (loss : β → ℝ) : ℝ :=
  (∑ j ∈ b, loss j) / (b.card : ℝ)

theorem batchMean_singleton {β : Type*} (j : β) (loss : β → ℝ) :
    batchMean ({j} : Finset β) loss = loss j := by
  unfold batchMean
  simp

theorem batchMean_nonneg {β : Type*} (b : Finset β) (loss : β → ℝ)
    (hloss : ∀ j ∈ b, 0 ≤ loss j) : 0 ≤ batchMean b loss := by
  unfold batchMean
  exact div_nonneg (Finset.sum_nonneg hloss) (Nat.cast_nonneg _)

/-- 残差 stop-grad 的梯度掩码 `1 - r`。 -/
def stopgradMask (r : ℝ) : ℝ := 1 - r

theorem stopgradMask_mem {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r ≤ 1) :
    0 ≤ stopgradMask r ∧ stopgradMask r ≤ 1 := by
  unfold stopgradMask
  constructor <;> linarith

theorem stopgradMask_eq_predictable {p q : ℝ} :
    stopgradMask (residualWeight p q) = sharedWeight p + privateWeight p q := by
  unfold stopgradMask
  rw [← predictable_eq_one_sub_residual]

/-- 残差项对 `Z` 的未掩码导数。 -/
theorem residual_grad_z (z w r : ℝ) :
    HasDerivAt (fun z' : ℝ => r * (w * z')) (r * w) z := by
  have h1 : HasDerivAt (fun z' : ℝ => w * z') w z := by
    simpa using (hasDerivAt_id z).const_mul w
  simpa using h1.const_mul r

/-- 掩码后的残差 `Z` 梯度：`(1 - r) * r * w = r * w * (1 - r)`。 -/
theorem residual_grad_z_masked (w r : ℝ) :
    stopgradMask r * (r * w) = r * w * (1 - r) := by
  unfold stopgradMask
  ring

theorem residual_grad_z_masked_zero_of_residual (w r : ℝ) (hr : r = 1) :
    stopgradMask r * (r * w) = 0 := by
  simp [stopgradMask, hr]

theorem residual_grad_z_masked_zero_of_private (w r : ℝ) (hr : r = 0) :
    stopgradMask r * (r * w) = 0 := by
  simp [stopgradMask, hr]

/-- decoder 参数的梯度保留（`r` 为位置权重时仍为 `r * z`）。 -/
theorem residual_grad_decoder (z w r : ℝ) :
    HasDerivAt (fun w' : ℝ => r * (w' * z)) (r * z) w := by
  have h1 : HasDerivAt (fun w' : ℝ => w' * z) z w := by
    simpa using (hasDerivAt_id w).mul_const z
  simpa using h1.const_mul r

theorem residual_grad_decoder_retained (z w : ℝ) :
    HasDerivAt (fun w' : ℝ => (1 : ℝ) * (w' * z)) z w := by
  simpa using residual_grad_decoder z w 1

/-- 归一化并截断后的逐位置权重。 -/
def cappedWeight (w wbar wmax : ℝ) : ℝ := min (w / wbar) wmax

theorem cappedWeight_nonneg {w wbar wmax : ℝ} (hw : 0 ≤ w) (hwbar : 0 < wbar)
    (hwmax : 0 ≤ wmax) : 0 ≤ cappedWeight w wbar wmax := by
  unfold cappedWeight
  exact le_min (div_nonneg hw (le_of_lt hwbar)) hwmax

theorem cappedWeight_le (w wbar wmax : ℝ) : cappedWeight w wbar wmax ≤ wmax := by
  unfold cappedWeight
  exact min_le_right _ _

theorem cappedWeight_eq_of_le {w wbar wmax : ℝ} (h : w / wbar ≤ wmax) :
    cappedWeight w wbar wmax = w / wbar := by
  unfold cappedWeight
  exact min_eq_left h

/-- 空分母安全除法：分母为 0 时返回 0。 -/
def safeDiv (num den : ℝ) : ℝ := if den = 0 then 0 else num / den

theorem safeDiv_zero_den (num : ℝ) : safeDiv num 0 = 0 := by
  simp [safeDiv]

theorem safeDiv_nonneg {num den : ℝ} (hn : 0 ≤ num) (hd : 0 ≤ den) :
    0 ≤ safeDiv num den := by
  unfold safeDiv
  by_cases h : den = 0
  · simp [h]
  · simp only [h, ↓reduceIte]
    exact div_nonneg hn hd

/-- 权重只依赖条件熵摘要，不依赖目标 token。 -/
theorem weights_eq_of_summary_eq {hP hC hS hP' hC' hS' eps eps' : ℝ}
    (hP_eq : hP = hP') (hC_eq : hC = hC') (hS_eq : hS = hS') (heps : eps = eps') :
    let p := entropyGain hP hC eps
    let q := entropyGain hP hS eps
    let p' := entropyGain hP' hC' eps'
    let q' := entropyGain hP' hS' eps'
    sharedWeight p = sharedWeight p' ∧ privateWeight p q = privateWeight p' q' ∧
      residualWeight p q = residualWeight p' q' := by
  simp [hP_eq, hC_eq, hS_eq, heps]

theorem all_shared_weight_one : cappedWeight 1 1 10 = 1 := by
  unfold cappedWeight
  norm_num

theorem all_shared_recovers_old_ce {n : ℕ} (ce : Fin n → ℝ) :
    (∑ i : Fin n, (1 : ℝ) * ce i) / (n : ℝ) = (∑ i : Fin n, ce i) / (n : ℝ) := by
  simp

end

end PredictabilityStratifiedObjective
