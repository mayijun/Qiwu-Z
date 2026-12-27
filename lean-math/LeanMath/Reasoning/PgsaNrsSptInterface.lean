import Mathlib
import LeanMath.InfoTheory.PredictabilityGatedSpotAlignmentMetric

/-!
# PGSA-NRS → SPT 接口：旧三路消融、G_r=I 退化与目标角色涌现接口（DEV §2.2.311）

对应 `math/dev.md` §2.2.311 与代码：
- `model/optin/geometry.py`：GateBundle（旧消融/诊断）与度量工具；
- `model/optin/pgsa_nrs.py`：set_metric / 旧 export_gate_bundle / token scores；
- `model/optin/spt.py`：旧三路 router（仅消融）、G-归一化方向、metric-aware 路径能量；
- `training/optin/spt_losses.py`：G-区域残差与 G_r=I 退化路径。

本文件形式化可有限验证的代数核心：

1. **G_r=I 退化（I）**：`G=I` 时 G-二次型、G-范数、G-cosine、G-投影、
   G-方向归一化与 G-路径能量逐项退化为欧氏公式；无效/未启用 G_r 模式时
   fail-closed 回退单位度量。
2. **G-度量方向与步长能量（N）**：对正定二次型，G-归一化方向满足
   `gQuad G (normalizeG G u) = 1`，G-路径能量 `stepEnergyG G δ (normalizeG G u)
   = δ/2`；带 router/调制权重 `w` 时为 `δ w²/2`；G-区域残差在 `G=I` 时恢复欧氏平方距离。
3. **G-正交残差（P）**：单基 `gProj1` 与一般多列基 `gProjMat` 的残差均满足
   G-正交；多列基复用 §2.2.310 的投影幂等/Pythagoras/欧氏恢复；`G=I` 时退化为欧氏投影。
4. **三路 router（R，旧 opt-in 消融基线）**：3 类 softmax 正且和为 1；掩码 share 非负、和 1、
   update weight = 1 - free share；free 为 0 时 update weight = 1，
   shared/private 全 0 或三路掩码全 0 时 update weight = 0。该组仅用于说明旧消融行为，不是目标架构语义。
5. **token 分数（T，旧 opt-in 消融基线）**：从 G-正交归一基的投影能量证明 `es+ef≤et`；
   在 `es,ef≥0, es+ef≤et, eps>0` 下带 eps/clamp 的语义/噪声/private 分数在 `[0,1]`
   且和为 1；无效 token mask 乘 0 后分数为 0；无效基返回全 0。
6. **相对噪声分解（D）**：`N_res = N_epi + N_nuis + N_ale` 的非负分解、
   residual 下界 `N_res ≥ N_ale`、可约部分 `N_res - N_ale = N_epi + N_nuis`，
   可约分量不增时 residual 不增；固定信号下相对噪声份额随 residual 单调不增。
7. **目标接口（S1–S8）**：`OnlineStats` 无效时 fail-closed 为 `G=I` 与中性调制 `m=1`；
   连续软调制 `m=1-η·σ(-a)` 在 `η∈[0,1]` 下严格为正、≤1（无硬零掩码），
   `η=0` 时精确退回基线，固定 `η>0` 时对证据 logit 严格单调；
   在线置信度有界 `[0,1]`；五项损失加权和非负，无角色监督项。

**不形式化**：SVD 数值稳定性、`G_r` 的在线估计一致性、门控/退火
训练动力学、真实 encoder/decoder 的噪声转移收益、角色涌现/迁移语义必然性、
SPT 训练收敛、S2 验证器语义可靠性、GPU 性能或任何下游指标。
-/

open scoped BigOperators InnerProductSpace Matrix

namespace PgsaNrsSptInterface

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ## 1. G-度量基本对象与 G_r=I 退化 -/

/-- G-内积 `⟨x,y⟩_G = ⟪x, G y⟫`（不假设 G 对称；正交性只用线性）。 -/
noncomputable def gInner (G : E →L[ℝ] E) (x y : E) : ℝ := ⟪x, G y⟫_ℝ

/-- G-二次型 `q_G(x) = xᵀ G x`。 -/
noncomputable def gQuad (G : E →L[ℝ] E) (x : E) : ℝ := gInner G x x

/-- G-范数；单位度量时退化为欧氏范数。 -/
noncomputable def gNorm (G : E →L[ℝ] E) (x : E) : ℝ := Real.sqrt (gQuad G x)

/-- G-归一化方向 `u / ‖u‖_G`；零向量保持零。 -/
noncomputable def normalizeG (G : E →L[ℝ] E) (u : E) : E :=
  (gNorm G u)⁻¹ • u

/-- G-路径能量 `1/2 · δ · ‖v‖_G²`。 -/
noncomputable def stepEnergyG (G : E →L[ℝ] E) (δ : ℝ) (v : E) : ℝ :=
  (1 / 2 : ℝ) * δ * gQuad G v

/-- G-cosine。 -/
noncomputable def gCos (G : E →L[ℝ] E) (a b : E) : ℝ :=
  gInner G a b / (gNorm G a * gNorm G b)

/-- 单基 G-正交投影 `b (⟨b,x⟩_G / ⟨b,b⟩_G)`。 -/
noncomputable def gProj1 (G : E →L[ℝ] E) (b x : E) : E :=
  (gInner G b x / gInner G b b) • b

lemma gQuad_id (x : E) :
    gQuad (ContinuousLinearMap.id ℝ E) x = ‖x‖ ^ 2 := by
  unfold gQuad gInner
  simp

lemma gQuad_smul (G : E →L[ℝ] E) (c : ℝ) (x : E) :
    gQuad G (c • x) = c ^ 2 * gQuad G x := by
  unfold gQuad gInner
  simp only [map_smul, real_inner_smul_left, real_inner_smul_right]
  ring

lemma gNorm_id (x : E) :
    gNorm (ContinuousLinearMap.id ℝ E) x = ‖x‖ := by
  unfold gNorm
  rw [gQuad_id, Real.sqrt_sq (norm_nonneg x)]

lemma normalizeG_id (u : E) :
    normalizeG (ContinuousLinearMap.id ℝ E) u = (‖u‖)⁻¹ • u := by
  unfold normalizeG
  rw [gNorm_id]

lemma gCos_id (a b : E) :
    gCos (ContinuousLinearMap.id ℝ E) a b =
      ⟪a, b⟫_ℝ / (‖a‖ * ‖b‖) := by
  unfold gCos gNorm gInner
  rw [gQuad_id, gQuad_id, Real.sqrt_sq (norm_nonneg a),
    Real.sqrt_sq (norm_nonneg b)]
  simp only [ContinuousLinearMap.id_apply]

lemma gProj1_id (b x : E) :
    gProj1 (ContinuousLinearMap.id ℝ E) b x =
      (⟪b, x⟫_ℝ / ‖b‖ ^ 2) • b := by
  unfold gProj1 gInner
  simp only [ContinuousLinearMap.id_apply]
  rw [real_inner_self_eq_norm_sq]

lemma stepEnergyG_id (δ : ℝ) (v : E) :
    stepEnergyG (ContinuousLinearMap.id ℝ E) δ v =
      (1 / 2 : ℝ) * δ * ‖v‖ ^ 2 := by
  unfold stepEnergyG
  rw [gQuad_id]

/-- **I1（G_r=I 退化打包）**：G=I 时所有度量工具逐项退化为欧氏公式。 -/
theorem identity_metric_degradation (x a b u : E) (δ : ℝ) :
    gQuad (ContinuousLinearMap.id ℝ E) x = ‖x‖ ^ 2 ∧
    gNorm (ContinuousLinearMap.id ℝ E) x = ‖x‖ ∧
    gCos (ContinuousLinearMap.id ℝ E) a b =
      ⟪a, b⟫_ℝ / (‖a‖ * ‖b‖) ∧
    gProj1 (ContinuousLinearMap.id ℝ E) b x =
      (⟪b, x⟫_ℝ / ‖b‖ ^ 2) • b ∧
    normalizeG (ContinuousLinearMap.id ℝ E) u = (‖u‖)⁻¹ • u ∧
    stepEnergyG (ContinuousLinearMap.id ℝ E) δ x =
      (1 / 2 : ℝ) * δ * ‖x‖ ^ 2 := by
  exact ⟨gQuad_id x, gNorm_id x, gCos_id a b, gProj1_id b x,
    normalizeG_id u, stepEnergyG_id δ x⟩

/-- 有效度量选择：只有 bundle 有效且显式启用 `g_r` 模式时才采用非单位 G；
否则 fail-closed 回退单位度量（对应 `spt_metric_mode=g_r` 的缺失/无效分支）。 -/
noncomputable def effectiveMetric (bundleValid metricMode : Bool)
    (G : E →L[ℝ] E) : E →L[ℝ] E :=
  if bundleValid = true ∧ metricMode = true then G else ContinuousLinearMap.id ℝ E

/-- **I2**：bundle 无效或未启用 G_r 模式时，有效度量退回 `G=I`。 -/
lemma effectiveMetric_fail_closed (G : E →L[ℝ] E)
    (bundleValid metricMode : Bool)
    (h : ¬ (bundleValid = true ∧ metricMode = true)) :
    effectiveMetric bundleValid metricMode G = ContinuousLinearMap.id ℝ E := by
  unfold effectiveMetric
  simp [h]

/-- **I2**：即使传入单位度量，有效度量仍为单位度量。 -/
lemma effectiveMetric_identity (bundleValid metricMode : Bool) :
    effectiveMetric bundleValid metricMode (ContinuousLinearMap.id ℝ E) =
      ContinuousLinearMap.id ℝ E := by
  unfold effectiveMetric
  split <;> rfl

/-! ## 2. G-度量方向与路径能量 -/

/-- **N1**：正定二次型下 G-归一化方向的 G-二次型为 1。 -/
theorem normalizeG_quad (G : E →L[ℝ] E) (u : E)
    (hpos : 0 < gQuad G u) :
    gQuad G (normalizeG G u) = 1 := by
  unfold normalizeG gNorm
  rw [gQuad_smul]
  have hsqrt : Real.sqrt (gQuad G u) ≠ 0 :=
    ne_of_gt (Real.sqrt_pos.mpr hpos)
  have hsq : Real.sqrt (gQuad G u) ^ 2 = gQuad G u :=
    Real.sq_sqrt (le_of_lt hpos)
  calc
    (Real.sqrt (gQuad G u))⁻¹ ^ 2 * gQuad G u
        = (Real.sqrt (gQuad G u))⁻¹ ^ 2 * (Real.sqrt (gQuad G u)) ^ 2 := by
          rw [hsq]
    _ = 1 := by
          field_simp [hsqrt]

/-- **N2**：G-归一化方向的路径能量严格为 `δ/2`（G_r=I 时即 `δ/2`）。 -/
theorem stepEnergyG_normalized (G : E →L[ℝ] E) (δ : ℝ) (u : E)
    (hpos : 0 < gQuad G u) :
    stepEnergyG G δ (normalizeG G u) = (1 / 2 : ℝ) * δ := by
  unfold stepEnergyG
  rw [normalizeG_quad G u hpos]
  ring

/-- **N3**：带 router 更新权重 `w` 的归一化方向，G-路径能量为 `δ w² / 2`。 -/
theorem stepEnergyG_weighted_normalized (G : E →L[ℝ] E) (δ w : ℝ) (u : E)
    (hpos : 0 < gQuad G u) :
    stepEnergyG G δ (w • normalizeG G u) = (1 / 2 : ℝ) * δ * w ^ 2 := by
  unfold stepEnergyG
  rw [gQuad_smul, normalizeG_quad G u hpos]
  ring

/-- **N3**：δ≥0 时，带权归一化方向的 G-路径能量非负。 -/
lemma stepEnergyG_weighted_nonneg (G : E →L[ℝ] E) {δ w : ℝ} (u : E)
    (hδ : 0 ≤ δ) (hpos : 0 < gQuad G u) :
    0 ≤ stepEnergyG G δ (w • normalizeG G u) := by
  rw [stepEnergyG_weighted_normalized G δ w u hpos]
  exact mul_nonneg (mul_nonneg (by norm_num) hδ) (sq_nonneg w)

/-- G-区域残差（端点/目标位移的 G-平方距离，对应 `metric_residual_sq`）。 -/
noncomputable def gRegionResidualSq (G : E →L[ℝ] E) (z target : E) : ℝ :=
  gQuad G (z - target)

/-- **N4**：G-区域残差在 `G=I` 时恢复欧氏平方距离。 -/
lemma gRegionResidualSq_id (z target : E) :
    gRegionResidualSq (ContinuousLinearMap.id ℝ E) z target = ‖z - target‖ ^ 2 := by
  unfold gRegionResidualSq
  rw [gQuad_id]

/-- **N4**：G-二次型非负时，G-区域残差非负。 -/
lemma gRegionResidualSq_nonneg (G : E →L[ℝ] E) (z target : E)
    (h : 0 ≤ gQuad G (z - target)) :
    0 ≤ gRegionResidualSq G z target := h

/-! ## 3. G-正交残差 -/

/-- **P1**：单基 G-正交投影的残差与基 G-正交。 -/
theorem gProj1_residual_gOrth (G : E →L[ℝ] E) (b x : E)
    (hb : gInner G b b ≠ 0) :
    gInner G b (x - gProj1 G b x) = 0 := by
  unfold gInner at hb
  unfold gProj1 gInner
  rw [map_sub, map_smul, inner_sub_right, real_inner_smul_right]
  field_simp [hb]
  ring

/-- 多列基 G-投影矩阵（复用 §2.2.310 的 `gProj`）。 -/
noncomputable abbrev gProjMat {d k : ℕ}
    (G : Matrix (Fin d) (Fin d) ℝ) (U : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  PredictabilityGatedSpotAlignmentMetric.gProj G U GramInv

/-- 多列基 G-正交化残差 `target - P_U^G target`（对应 `metric_orthogonalize`）。 -/
noncomputable def multiBasisOrthogonalize {d k : ℕ}
    (G : Matrix (Fin d) (Fin d) ℝ) (U : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ) (target : Fin d → ℝ) : Fin d → ℝ :=
  target - gProjMat G U GramInv *ᵥ target

/-- **P2**：一般多列基 G-投影的残差与基 G-正交：
`Uᵀ G (x - P_U^G x) = 0`。 -/
theorem multi_basis_projection_residual_orth {d k : ℕ}
    (G : Matrix (Fin d) (Fin d) ℝ) (U : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ)
    (hInv : (Uᵀ * G * U) * GramInv = 1) (x : Fin d → ℝ) :
    Uᵀ *ᵥ (G *ᵥ (x - gProjMat G U GramInv *ᵥ x)) = 0 := by
  have hleft : Uᵀ * G * gProjMat G U GramInv = Uᵀ * G :=
    PredictabilityGatedSpotAlignmentMetric.gLeft_mul_gProj G U GramInv hInv
  calc
    Uᵀ *ᵥ (G *ᵥ (x - gProjMat G U GramInv *ᵥ x))
        = (Uᵀ * G) *ᵥ (x - gProjMat G U GramInv *ᵥ x) := by
          rw [Matrix.mulVec_mulVec]
    _ = (Uᵀ * G) *ᵥ x - (Uᵀ * G) *ᵥ (gProjMat G U GramInv *ᵥ x) := by
          rw [Matrix.mulVec_sub]
    _ = (Uᵀ * G) *ᵥ x - ((Uᵀ * G * gProjMat G U GramInv) *ᵥ x) := by
          rw [Matrix.mulVec_mulVec]
    _ = 0 := by rw [hleft, sub_self]

/-- **P2**：多列基 G-正交化残差与基 G-正交（`metric_orthogonalize` 的不变量）。 -/
theorem multi_basis_orthogonalize_residual_orth {d k : ℕ}
    (G : Matrix (Fin d) (Fin d) ℝ) (U : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ)
    (hInv : (Uᵀ * G * U) * GramInv = 1) (target : Fin d → ℝ) :
    Uᵀ *ᵥ (G *ᵥ (multiBasisOrthogonalize G U GramInv target)) = 0 := by
  simpa [multiBasisOrthogonalize] using
    multi_basis_projection_residual_orth G U GramInv hInv target

/-- **P2**：多列基 G-投影幂等（左逆形式）。 -/
theorem multi_basis_projection_idem {d k : ℕ}
    (G : Matrix (Fin d) (Fin d) ℝ) (U : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ)
    (hInvL : GramInv * (Uᵀ * G * U) = 1) :
    gProjMat G U GramInv * gProjMat G U GramInv = gProjMat G U GramInv :=
  PredictabilityGatedSpotAlignmentMetric.gProj_idem (G := G) (U := U)
    (GramInv := GramInv) hInvL

/-- **P2**：多列基 G-投影的 Pythagoras 恒等式。 -/
theorem multi_basis_projection_pythagoras {d k : ℕ}
    (G : Matrix (Fin d) (Fin d) ℝ) (U : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ)
    (hGsym : Gᵀ = G) (hGramsym : GramInvᵀ = GramInv)
    (hInvL : GramInv * (Uᵀ * G * U) = 1) (x : Fin d → ℝ) :
    PredictabilityGatedSpotAlignmentMetric.qForm G x =
      PredictabilityGatedSpotAlignmentMetric.qForm G (gProjMat G U GramInv *ᵥ x) +
      PredictabilityGatedSpotAlignmentMetric.qForm G
        ((1 - gProjMat G U GramInv) *ᵥ x) :=
  PredictabilityGatedSpotAlignmentMetric.gProj_pythagoras (G := G) (U := U)
    (GramInv := GramInv) hGsym hGramsym hInvL x

/-- **P2**：多列基 G-投影在 `G=I` 时恢复欧氏投影 `U (Uᵀ U)⁻¹ Uᵀ`。 -/
theorem multi_basis_projection_euclid {d k : ℕ}
    (U : Matrix (Fin d) (Fin k) ℝ) (GramInv : Matrix (Fin k) (Fin k) ℝ) :
    gProjMat (1 : Matrix (Fin d) (Fin d) ℝ) U GramInv = U * GramInv * Uᵀ :=
  PredictabilityGatedSpotAlignmentMetric.gProj_eq_euclid_of_identity
    (d := d) (k := k) (U := U) (GramInv := GramInv)

/-! ## 4. 三路 router：shared/private/free 归一化与 update weight -/

/-- 归一化 share：总权重为 0 时返回 0（与代码的 clamp_min 保护一致）。 -/
noncomputable def routerNorm (w total : ℝ) : ℝ :=
  if total = 0 then 0 else w / total

/-- 三路 router 的更新权重 `(w_s+w_p)/(w_s+w_p+w_f)`。 -/
noncomputable def routerUpdateWeight (ws wp wf : ℝ) : ℝ :=
  routerNorm (ws + wp) (ws + wp + wf)

lemma routerNorm_nonneg {w total : ℝ} (hw : 0 ≤ w) (ht : 0 ≤ total) :
    0 ≤ routerNorm w total := by
  unfold routerNorm
  by_cases h : total = 0
  · simp [h]
  · simp [h]
    exact div_nonneg hw ht

lemma routerShares_sum {ws wp wf : ℝ} (h : ws + wp + wf ≠ 0) :
    routerNorm ws (ws + wp + wf) +
      routerNorm wp (ws + wp + wf) +
      routerNorm wf (ws + wp + wf) = 1 := by
  unfold routerNorm
  simp only [h, ite_false]
  field_simp [h]

lemma routerUpdateWeight_eq_one_minus_free {ws wp wf : ℝ}
    (h : ws + wp + wf ≠ 0) :
    routerUpdateWeight ws wp wf =
      1 - routerNorm wf (ws + wp + wf) := by
  unfold routerUpdateWeight routerNorm
  simp only [h, ite_false]
  field_simp [h]
  ring

lemma routerUpdateWeight_nonneg {ws wp wf : ℝ}
    (hws : 0 ≤ ws) (hwp : 0 ≤ wp) (hwf : 0 ≤ wf) :
    0 ≤ routerUpdateWeight ws wp wf := by
  unfold routerUpdateWeight
  apply routerNorm_nonneg (by linarith) (by linarith)

lemma routerUpdateWeight_le_one {ws wp wf : ℝ}
    (_hws : 0 ≤ ws) (_hwp : 0 ≤ wp) (hwf : 0 ≤ wf) :
    routerUpdateWeight ws wp wf ≤ 1 := by
  unfold routerUpdateWeight routerNorm
  by_cases h : ws + wp + wf = 0
  · simp [h]
  · have ht : 0 < ws + wp + wf := by
      have h0 : 0 ≤ ws + wp + wf := by linarith
      exact lt_of_le_of_ne h0 (Ne.symm h)
    simp [h]
    rw [div_le_one ht]
    linarith

/-- **R1**：free 权重为 0 时，update weight 为 1（只要 shared/private 非全零）。 -/
theorem routerUpdateWeight_eq_one_of_free_zero {ws wp : ℝ}
    (_hws : 0 ≤ ws) (_hwp : 0 ≤ wp) (hsum : ws + wp ≠ 0) :
    routerUpdateWeight ws wp 0 = 1 := by
  unfold routerUpdateWeight routerNorm
  have h : ws + wp + 0 ≠ 0 := by simpa using hsum
  simp [hsum]

/-- **R2**：shared/private 全为 0 时，update weight 为 0（free 不更新）。 -/
theorem routerUpdateWeight_eq_zero_of_shared_private_zero (wf : ℝ) :
    routerUpdateWeight 0 0 wf = 0 := by
  unfold routerUpdateWeight routerNorm
  by_cases h : 0 + 0 + wf = 0 <;> simp

/-- 3 类 softmax 概率（对应代码 `router_head` 输出的 `router_probs`）。 -/
noncomputable def softmax3 (l : Fin 3 → ℝ) : Fin 3 → ℝ :=
  fun i => Real.exp (l i) / ∑ j : Fin 3, Real.exp (l j)

lemma softmax3_den_pos (l : Fin 3 → ℝ) :
    0 < ∑ j : Fin 3, Real.exp (l j) := by
  apply Finset.sum_pos
  · intro j _
    exact Real.exp_pos (l j)
  · exact ⟨0, by simp⟩

/-- **R3**：3 类 softmax 每个分量严格为正。 -/
lemma softmax3_pos (l : Fin 3 → ℝ) (i : Fin 3) : 0 < softmax3 l i := by
  unfold softmax3
  exact div_pos (Real.exp_pos (l i)) (softmax3_den_pos l)

/-- **R3**：3 类 softmax 概率和为 1。 -/
lemma softmax3_sum (l : Fin 3 → ℝ) :
    ∑ i : Fin 3, softmax3 l i = 1 := by
  unfold softmax3
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (softmax3_den_pos l))

/-- 掩码后的三路 share `w_i / W`（总权重为 0 时 fail-closed 为 0）。 -/
noncomputable def maskedRouterShare (p μ : Fin 3 → ℝ) (i : Fin 3) : ℝ :=
  routerNorm (p i * μ i) (∑ j : Fin 3, p j * μ j)

/-- 掩码后的 router 更新权重 `w_s + w_p`。 -/
noncomputable def maskedUpdateWeight (p μ : Fin 3 → ℝ) : ℝ :=
  maskedRouterShare p μ 0 + maskedRouterShare p μ 1

/-- **R3**：非负概率与掩码下，掩码 share 非负。 -/
lemma maskedRouterShare_nonneg (p μ : Fin 3 → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hm : ∀ i, 0 ≤ μ i) (i : Fin 3) :
    0 ≤ maskedRouterShare p μ i := by
  unfold maskedRouterShare
  apply routerNorm_nonneg (mul_nonneg (hp i) (hm i))
  exact Finset.sum_nonneg (fun j _ => mul_nonneg (hp j) (hm j))

/-- **R3**：总权重 `W≠0` 时，三路掩码 share 和为 1。 -/
lemma maskedRouterShare_sum (p μ : Fin 3 → ℝ)
    (h : ∑ j : Fin 3, p j * μ j ≠ 0) :
    maskedRouterShare p μ 0 + maskedRouterShare p μ 1 +
      maskedRouterShare p μ 2 = 1 := by
  unfold maskedRouterShare routerNorm
  simp only [h, ite_false]
  have hsum : (∑ j : Fin 3, p j * μ j) =
      p 0 * μ 0 + p 1 * μ 1 + p 2 * μ 2 := by
    simp [Fin.sum_univ_three]
  have h' : p 0 * μ 0 + p 1 * μ 1 + p 2 * μ 2 ≠ 0 := by
    simpa [hsum] using h
  rw [hsum, ← add_div, ← add_div]
  exact div_self h'

/-- **R3**：`W≠0` 时，掩码 update weight = `1 - free share`。 -/
lemma maskedUpdateWeight_eq_one_minus_free (p μ : Fin 3 → ℝ)
    (h : ∑ j : Fin 3, p j * μ j ≠ 0) :
    maskedUpdateWeight p μ = 1 - maskedRouterShare p μ 2 := by
  unfold maskedUpdateWeight
  have hsum := maskedRouterShare_sum p μ h
  linarith

/-- **R3**：三路总权重 `W=0`（例如掩码全 0）时，share 为 0。 -/
lemma maskedRouterShare_zero_total (p μ : Fin 3 → ℝ)
    (h : ∑ j : Fin 3, p j * μ j = 0) (i : Fin 3) :
    maskedRouterShare p μ i = 0 := by
  unfold maskedRouterShare routerNorm
  simp [h]

/-- **R3**：三路总权重 `W=0` 时，update weight 为 0（fail-closed）。 -/
lemma maskedUpdateWeight_zero_total (p μ : Fin 3 → ℝ)
    (h : ∑ j : Fin 3, p j * μ j = 0) :
    maskedUpdateWeight p μ = 0 := by
  unfold maskedUpdateWeight
  rw [maskedRouterShare_zero_total p μ h 0,
    maskedRouterShare_zero_total p μ h 1]
  simp

/-! ## 5. token 级三路代理分数 -/

/-- `[0,1]` 截断（对应代码的 `clamp(0,1)`）。 -/
noncomputable def clamp01 (x : ℝ) : ℝ := max 0 (min 1 x)

lemma clamp01_mem (x : ℝ) : 0 ≤ clamp01 x ∧ clamp01 x ≤ 1 := by
  constructor
  · exact le_max_left _ _
  · exact max_le (by norm_num) (min_le_left _ _)

/-- token 的 private 代理分数 `clamp(1 - es/et - ef/et, 0, 1)`。 -/
noncomputable def tokenPrivateShare (es ef et : ℝ) : ℝ :=
  clamp01 (1 - es / et - ef / et)

/-- **T1**：在正交基能量分解 `es+ef≤et`、`et>0` 下，三路分数均在 `[0,1]`
且和为 1；private 分数等于 `(et-es-ef)/et`。 -/
theorem token_scores_valid (es ef et : ℝ) (het : 0 < et)
    (hes : 0 ≤ es) (hef : 0 ≤ ef) (hle : es + ef ≤ et) :
    let s := es / et
    let f := ef / et
    let p := tokenPrivateShare es ef et
    0 ≤ s ∧ s ≤ 1 ∧ 0 ≤ f ∧ f ≤ 1 ∧ 0 ≤ p ∧ p ≤ 1 ∧
      s + f + p = 1 := by
  intro s f p
  have het0 : et ≠ 0 := ne_of_gt het
  have hsum_div : es / et + ef / et = (es + ef) / et := by
    field_simp [het0]
  have hdiv_le : (es + ef) / et ≤ 1 := (div_le_one het).mpr hle
  have hs0 : 0 ≤ s := div_nonneg hes (le_of_lt het)
  have hs1 : s ≤ 1 := by
    have h1 : 0 ≤ ef / et := div_nonneg hef (le_of_lt het)
    have : s + f ≤ 1 := by
      dsimp [s, f]
      rw [hsum_div]
      exact hdiv_le
    linarith
  have hf0 : 0 ≤ f := div_nonneg hef (le_of_lt het)
  have hf1 : f ≤ 1 := by
    have h1 : 0 ≤ es / et := div_nonneg hes (le_of_lt het)
    have : s + f ≤ 1 := by
      dsimp [s, f]
      rw [hsum_div]
      exact hdiv_le
    linarith
  have harg0 : 0 ≤ 1 - es / et - ef / et := by
    have : es / et + ef / et ≤ 1 := by
      rw [hsum_div]
      exact hdiv_le
    linarith
  have harg1 : 1 - es / et - ef / et ≤ 1 := by
    have h1 : 0 ≤ es / et := div_nonneg hes (le_of_lt het)
    have h2 : 0 ≤ ef / et := div_nonneg hef (le_of_lt het)
    linarith
  have hp_eq : p = 1 - es / et - ef / et := by
    dsimp [p, tokenPrivateShare, clamp01]
    rw [min_eq_right harg1, max_eq_right harg0]
  have hp0 : 0 ≤ p := by rw [hp_eq]; exact harg0
  have hp1 : p ≤ 1 := by rw [hp_eq]; exact harg1
  have hsum1 : s + f + p = 1 := by
    dsimp [s, f]
    rw [hp_eq]
    ring
  exact ⟨hs0, hs1, hf0, hf1, hp0, hp1, hsum1⟩

/-- **T2**：无效 token 的 mask 为 0 时，三路分数均为 0（代码中乘 `m` 的结果）。 -/
theorem token_scores_masked_zero (es ef et : ℝ) :
    let s := es / et
    let f := ef / et
    let p := tokenPrivateShare es ef et
    s * 0 = 0 ∧ f * 0 = 0 ∧ p * 0 = 0 := by
  intro s f p
  simp

/-- 语义/噪声基在向量 `x` 上的 G-投影能量 `‖Uᵀ G x‖₂²`。 -/
noncomputable def basisEnergy {d k : ℕ}
    (G : Matrix (Fin d) (Fin d) ℝ) (U : Matrix (Fin d) (Fin k) ℝ)
    (x : Fin d → ℝ) : ℝ :=
  (Uᵀ *ᵥ (G *ᵥ x)) ⬝ᵥ (Uᵀ *ᵥ (G *ᵥ x))

/-- **T3**：若 `Us,Uf` 各自 G-正交归一且相互 G-正交，则其投影能量满足
`0≤es`、`0≤ef`、`es+ef≤q_G(x)`，即 T1 所需的能量分解前提。 -/
theorem token_energy_sum_le {d k l : ℕ}
    (G : Matrix (Fin d) (Fin d) ℝ)
    (Us : Matrix (Fin d) (Fin k) ℝ) (Uf : Matrix (Fin d) (Fin l) ℝ)
    (x : Fin d → ℝ)
    (hGsym : Gᵀ = G)
    (hPSD : PredictabilityGatedSpotAlignmentMetric.isPSD G)
    (hUs : Usᵀ * G * Us = 1)
    (hUf : Ufᵀ * G * Uf = 1)
    (hOrth : Usᵀ * G * Uf = 0) :
    0 ≤ basisEnergy G Us x ∧ 0 ≤ basisEnergy G Uf x ∧
      basisEnergy G Us x + basisEnergy G Uf x ≤
        PredictabilityGatedSpotAlignmentMetric.qForm G x := by
  have hInvL : (1 : Matrix (Fin k) (Fin k) ℝ) * (Usᵀ * G * Us) = 1 := by
    simp [hUs]
  have hGramSym : (1 : Matrix (Fin k) (Fin k) ℝ)ᵀ = 1 := by simp
  have hPyth := PredictabilityGatedSpotAlignmentMetric.gProj_pythagoras
    (G := G) (U := Us) (GramInv := (1 : Matrix (Fin k) (Fin k) ℝ))
    hGsym hGramSym hInvL x
  have hqPs : PredictabilityGatedSpotAlignmentMetric.qForm G
      (PredictabilityGatedSpotAlignmentMetric.gProj G Us 1 *ᵥ x) =
      basisEnergy G Us x := by
    dsimp [basisEnergy]
    exact PredictabilityGatedSpotAlignmentMetric.qForm_gProj_orthonormal G Us hUs x
  have hPs : PredictabilityGatedSpotAlignmentMetric.gProj G Us 1 =
      Us * Usᵀ * G := by
    unfold PredictabilityGatedSpotAlignmentMetric.gProj
    simp
  have hOrth_t : Ufᵀ * G * Us = 0 := by
    have ht := congrArg Matrix.transpose hOrth
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
      Matrix.transpose_zero, hGsym] at ht
    simpa [Matrix.mul_assoc] using ht
  have hUfP : Ufᵀ * G *
      PredictabilityGatedSpotAlignmentMetric.gProj G Us 1 = 0 := by
    rw [hPs]
    calc
      Ufᵀ * G * (Us * Usᵀ * G) = (Ufᵀ * G * Us) * Usᵀ * G := by
        simp only [Matrix.mul_assoc]
      _ = 0 := by rw [hOrth_t, Matrix.zero_mul, Matrix.zero_mul]
  have hUf_res : Ufᵀ *ᵥ (G *ᵥ
      ((1 - PredictabilityGatedSpotAlignmentMetric.gProj G Us 1) *ᵥ x)) =
      Ufᵀ *ᵥ (G *ᵥ x) := by
    calc
      Ufᵀ *ᵥ (G *ᵥ
          ((1 - PredictabilityGatedSpotAlignmentMetric.gProj G Us 1) *ᵥ x))
          = (Ufᵀ * G) *ᵥ
              ((1 - PredictabilityGatedSpotAlignmentMetric.gProj G Us 1) *ᵥ x) := by
            rw [Matrix.mulVec_mulVec]
      _ = (Ufᵀ * G *
              (1 - PredictabilityGatedSpotAlignmentMetric.gProj G Us 1)) *ᵥ x := by
            rw [Matrix.mulVec_mulVec]
      _ = ((Ufᵀ * G) - (Ufᵀ * G *
              PredictabilityGatedSpotAlignmentMetric.gProj G Us 1)) *ᵥ x := by
            rw [Matrix.mul_sub, Matrix.mul_one]
      _ = (Ufᵀ * G) *ᵥ x := by rw [hUfP, sub_zero]
      _ = Ufᵀ *ᵥ (G *ᵥ x) := by rw [Matrix.mulVec_mulVec]
  have hEf_le : basisEnergy G Uf x ≤
      PredictabilityGatedSpotAlignmentMetric.qForm G
        ((1 - PredictabilityGatedSpotAlignmentMetric.gProj G Us 1) *ᵥ x) := by
    have hle := PredictabilityGatedSpotAlignmentMetric.gProjectionEnergy_le
      G Uf hGsym hPSD hUf
      ((1 - PredictabilityGatedSpotAlignmentMetric.gProj G Us 1) *ᵥ x)
    dsimp [basisEnergy]
    rw [hUf_res] at hle
    exact hle
  have hes0 : 0 ≤ basisEnergy G Us x := by
    dsimp [basisEnergy]
    exact PredictabilityGatedSpotAlignmentMetric.dotProduct_self_nonneg _
  have hef0 : 0 ≤ basisEnergy G Uf x := by
    dsimp [basisEnergy]
    exact PredictabilityGatedSpotAlignmentMetric.dotProduct_self_nonneg _
  refine ⟨hes0, hef0, ?_⟩
  rw [hqPs] at hPyth
  linarith

/-- 带 eps 与截断的 shared/free/private 分数（对应 `pgsa_token_scores`）。 -/
noncomputable def tokenSharedScore (es _ef et eps : ℝ) : ℝ :=
  clamp01 (es / (et + eps))

noncomputable def tokenFreeScore (_es ef et eps : ℝ) : ℝ :=
  clamp01 (ef / (et + eps))

noncomputable def tokenPrivateScore (es ef et eps : ℝ) : ℝ :=
  clamp01 (1 - tokenSharedScore es ef et eps - tokenFreeScore es ef et eps)

/-- 带 basis 有效标志的 `Fin 3` 三路分数（0=shared，1=private，2=free）；
basis 无效时 fail-closed 全 0。 -/
noncomputable def tokenScores (basisValid : Bool) (es ef et eps : ℝ) : Fin 3 → ℝ :=
  fun i =>
    if basisValid then
      if i = 0 then tokenSharedScore es ef et eps
      else if i = 1 then tokenPrivateScore es ef et eps
      else tokenFreeScore es ef et eps
    else 0

/-- **T4**：basis 无效时，token 分数 fail-closed 全 0。 -/
lemma token_scores_invalid_basis_zero (es ef et eps : ℝ) :
    tokenScores false es ef et eps = fun _ => 0 := by
  funext i
  simp [tokenScores]

/-- **T1′**：带 eps/clamp 的实际 token 分数：在 `et≥0, eps>0, es,ef≥0,
`es+ef≤et` 下，三路分数均在 `[0,1]` 且和为 1（private 额外含 `eps/(et+eps)` 项）。 -/
lemma token_scores_eps_valid (es ef et eps : ℝ)
    (hes : 0 ≤ es) (hef : 0 ≤ ef) (het : 0 ≤ et) (heps : 0 < eps)
    (hle : es + ef ≤ et) :
    let τ := tokenScores true es ef et eps
    0 ≤ τ 0 ∧ τ 0 ≤ 1 ∧ 0 ≤ τ 1 ∧ τ 1 ≤ 1 ∧
      0 ≤ τ 2 ∧ τ 2 ≤ 1 ∧ τ 0 + τ 1 + τ 2 = 1 := by
  intro τ
  have hden : 0 < et + eps := by linarith
  have hden0 : et + eps ≠ 0 := ne_of_gt hden
  have hs_raw0 : 0 ≤ es / (et + eps) := div_nonneg hes (le_of_lt hden)
  have hf_raw0 : 0 ≤ ef / (et + eps) := div_nonneg hef (le_of_lt hden)
  have hsum_div : es / (et + eps) + ef / (et + eps) =
      (es + ef) / (et + eps) := by
    field_simp [hden0]
  have hle_et : (es + ef) / (et + eps) ≤ 1 := by
    rw [div_le_one hden]
    linarith
  have hs_raw1 : es / (et + eps) ≤ 1 := by
    have h1 : 0 ≤ ef / (et + eps) := hf_raw0
    have hsum : es / (et + eps) + ef / (et + eps) ≤ 1 := by
      rw [hsum_div]; exact hle_et
    linarith
  have hf_raw1 : ef / (et + eps) ≤ 1 := by
    have h1 : 0 ≤ es / (et + eps) := hs_raw0
    have hsum : es / (et + eps) + ef / (et + eps) ≤ 1 := by
      rw [hsum_div]; exact hle_et
    linarith
  have hs_cl : tokenSharedScore es ef et eps = es / (et + eps) := by
    unfold tokenSharedScore clamp01
    rw [min_eq_right hs_raw1, max_eq_right hs_raw0]
  have hf_cl : tokenFreeScore es ef et eps = ef / (et + eps) := by
    unfold tokenFreeScore clamp01
    rw [min_eq_right hf_raw1, max_eq_right hf_raw0]
  have harg0 : 0 ≤ 1 - tokenSharedScore es ef et eps -
      tokenFreeScore es ef et eps := by
    rw [hs_cl, hf_cl]
    have hsum : es / (et + eps) + ef / (et + eps) ≤ 1 := by
      rw [hsum_div]; exact hle_et
    linarith
  have harg1 : 1 - tokenSharedScore es ef et eps -
      tokenFreeScore es ef et eps ≤ 1 := by
    rw [hs_cl, hf_cl]
    linarith
  have hp_cl : tokenPrivateScore es ef et eps =
      1 - tokenSharedScore es ef et eps - tokenFreeScore es ef et eps := by
    unfold tokenPrivateScore clamp01
    rw [min_eq_right harg1, max_eq_right harg0]
  have hτ0 : τ 0 = es / (et + eps) := by
    simp [τ, tokenScores, hs_cl]
  have hτ1 : τ 1 = tokenPrivateScore es ef et eps := by
    simp [τ, tokenScores]
  have hτ2 : τ 2 = ef / (et + eps) := by
    simp [τ, tokenScores, hf_cl]
  have hsp : tokenPrivateScore es ef et eps =
      1 - es / (et + eps) - ef / (et + eps) := by
    rw [hp_cl, hs_cl, hf_cl]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hτ0]; exact hs_raw0
  · rw [hτ0]; exact hs_raw1
  · rw [hτ1, hsp]; linarith
  · rw [hτ1, hsp]; linarith
  · rw [hτ2]; exact hf_raw0
  · rw [hτ2]; exact hf_raw1
  · rw [hτ0, hτ1, hτ2, hsp]; ring

/-! ## 6. 相对噪声分解与转移 -/

/-- **D1**：相对噪声 `N_res = N_epi + N_nuis + N_ale` 的非负分解、
residual 下界、可约部分恒等式与零残差充要条件。 -/
theorem relative_noise_decomposition (epi nuis ale : ℝ)
    (hepi : 0 ≤ epi) (hnuis : 0 ≤ nuis) (hale : 0 ≤ ale) :
    0 ≤ epi + nuis + ale ∧
      ale ≤ epi + nuis + ale ∧
      epi + nuis + ale - ale = epi + nuis ∧
      (epi + nuis + ale = 0 ↔ epi = 0 ∧ nuis = 0 ∧ ale = 0) := by
  refine ⟨by linarith, by linarith, by ring, ?_⟩
  constructor
  · intro h
    exact ⟨by linarith, by linarith, by linarith⟩
  · rintro ⟨rfl, rfl, rfl⟩
    norm_num

/-- **D2**：可约分量不增时，相对噪声 residual 不增（固定不可约下界）。 -/
theorem relative_noise_transfer_monotone {epi epi' nuis nuis' ale : ℝ}
    (hepi : epi' ≤ epi) (hnuis : nuis' ≤ nuis) :
    epi' + nuis' + ale ≤ epi + nuis + ale := by
  linarith

/-- **D3**：residual 等于不可约下界 iff 两个可约分量均为 0。 -/
theorem relative_noise_floor_iff (epi nuis ale : ℝ)
    (hepi : 0 ≤ epi) (hnuis : 0 ≤ nuis) :
    epi + nuis + ale = ale ↔ epi = 0 ∧ nuis = 0 := by
  constructor
  · intro h
    exact ⟨by linarith, by linarith⟩
  · rintro ⟨rfl, rfl⟩
    ring

/-- **D4**：固定非负信号项时，相对噪声份额 `N_res/(N_res+N_sig)` 对 residual 单调不增。 -/
lemma relative_noise_share_monotone {r r' sig : ℝ}
    (hr' : 0 ≤ r') (hle : r' ≤ r) (hsig : 0 ≤ sig) :
    r' / (r' + sig) ≤ r / (r + sig) := by
  by_cases hsig0 : sig = 0
  · subst sig
    simp only [add_zero]
    by_cases hr0 : r' = 0
    · subst r'
      simp only [zero_div]
      have hrnonneg : 0 ≤ r := le_trans hr' hle
      by_cases hr : r = 0
      · simp [hr]
      · have hrpos : 0 < r := lt_of_le_of_ne hrnonneg (Ne.symm hr)
        simp [div_self (ne_of_gt hrpos)]
    · have hr'pos : 0 < r' := lt_of_le_of_ne hr' (Ne.symm hr0)
      have hrpos : 0 < r := lt_of_lt_of_le hr'pos hle
      rw [div_self (ne_of_gt hr'pos), div_self (ne_of_gt hrpos)]
  · have hsigpos : 0 < sig := lt_of_le_of_ne hsig (Ne.symm hsig0)
    have hd1 : 0 < r' + sig := by linarith
    have hd2 : 0 < r + sig := by linarith
    have hdiff : r / (r + sig) - r' / (r' + sig) =
        (sig * (r - r')) / ((r + sig) * (r' + sig)) := by
      field_simp [ne_of_gt hd1, ne_of_gt hd2]
      ring
    rw [← sub_nonneg, hdiff]
    apply div_nonneg
    · exact mul_nonneg (le_of_lt hsigpos) (by linarith)
    · exact (mul_pos hd2 hd1).le

/-! ## 7. 目标接口：在线统计 fail-closed、连续软调制与无硬掩码

本节对应 §2.2.311 的目标架构（角色涌现、不预分角色）：
- `OnlineStats` 无效时 fail-closed 为 `G=I` 与中性调制 `m=1`；
- SPT 连续软调制 `m = 1 - η·σ(a)` 对任意有限 logit 严格为正、≤1，
  因而不会形成硬零掩码，保留后续迁移的梯度路径；
- 固定正退火系数时，调制对证据 logit 严格单调，表示分配可随数据/反馈连续移动；
- 目标损失是跨模态/同模态/decoder/正则/反馈五项的非负加权竞争，
  不包含 shared/private/noise 角色监督标签。
-/

/-- 连续软调制 logit 的 sigmoid `σ(a)=1/(1+e^{-a})`。 -/
noncomputable def softGate (a : ℝ) : ℝ := 1 / (1 + Real.exp (-a))

lemma softGate_den_pos (a : ℝ) : 0 < 1 + Real.exp (-a) := by
  linarith [Real.exp_pos (-a)]

lemma softGate_pos (a : ℝ) : 0 < softGate a := by
  unfold softGate
  exact one_div_pos.mpr (softGate_den_pos a)

lemma softGate_lt_one (a : ℝ) : softGate a < 1 := by
  unfold softGate
  rw [div_lt_one (softGate_den_pos a)]
  linarith [Real.exp_pos (-a)]

lemma softGate_mem (a : ℝ) : 0 < softGate a ∧ softGate a < 1 :=
  ⟨softGate_pos a, softGate_lt_one a⟩

/-- **S1**：软调制 sigmoid 严格单调；证据 logit 增大时分配权重可连续上升。 -/
lemma softGate_strictMono : StrictMono softGate := by
  intro x y hxy
  unfold softGate
  have hx : 0 < 1 + Real.exp (-x) := softGate_den_pos x
  have hy : 0 < 1 + Real.exp (-y) := softGate_den_pos y
  have hden : 1 + Real.exp (-y) < 1 + Real.exp (-x) := by
    have hexp : Real.exp (-y) < Real.exp (-x) :=
      Real.exp_lt_exp.mpr (by linarith)
    linarith
  exact one_div_lt_one_div_of_lt hy hden

/-- SPT 连续软调制：`m = 1 - η·σ(-a)`；`η∈[0,1]` 为相对退火/置信系数，
`a` 为证据 logit（越大表示越应保留更新）。 -/
noncomputable def softModulation (η a : ℝ) : ℝ :=
  1 - η * softGate (-a)

lemma softModulation_pos {η a : ℝ} (_hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    0 < softModulation η a := by
  unfold softModulation
  have hσ0 : 0 < softGate (-a) := softGate_pos (-a)
  have hσ1 : softGate (-a) < 1 := softGate_lt_one (-a)
  have hle : η * softGate (-a) ≤ softGate (-a) := by
    calc
      η * softGate (-a) ≤ 1 * softGate (-a) :=
        mul_le_mul_of_nonneg_right hη1 (le_of_lt hσ0)
      _ = softGate (-a) := by ring
  linarith

lemma softModulation_le_one {η a : ℝ} (hη0 : 0 ≤ η) :
    softModulation η a ≤ 1 := by
  unfold softModulation
  have hprod : 0 ≤ η * softGate (-a) :=
    mul_nonneg hη0 (le_of_lt (softGate_pos (-a)))
  linarith

lemma softModulation_nonneg {η a : ℝ} (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    0 ≤ softModulation η a := le_of_lt (softModulation_pos hη0 hη1)

/-- **S2**：连续软调制有界且严格为正：`0 < m ≤ 1`，无硬零掩码。 -/
lemma softModulation_mem {η a : ℝ} (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    0 < softModulation η a ∧ softModulation η a ≤ 1 :=
  ⟨softModulation_pos hη0 hη1, softModulation_le_one hη0⟩

/-- **S3**：退火系数为 0 时，软调制退化为中性 `m=1`（保持基线路径）。 -/
lemma softModulation_zero_anneal (a : ℝ) :
    softModulation 0 a = 1 := by
  unfold softModulation
  ring

/-- **S4**：固定正退火系数时，调制对证据 logit 严格单调。 -/
lemma softModulation_strictMono {η : ℝ} (hη : 0 < η) :
    StrictMono (fun a => softModulation η a) := by
  intro x y hxy
  unfold softModulation
  have hg : softGate (-y) < softGate (-x) := softGate_strictMono (by linarith)
  have hmul : η * softGate (-y) < η * softGate (-x) :=
    mul_lt_mul_of_pos_left hg hη
  change 1 - η * softGate (-x) < 1 - η * softGate (-y)
  exact sub_lt_sub_left hmul 1

/-- 在线统计有效性：无效时软调制 fail-closed 为中性 `m=1`。 -/
noncomputable def effectiveSoftModulation (statsValid : Bool) (η a : ℝ) : ℝ :=
  if statsValid then softModulation η a else 1

lemma effectiveSoftModulation_invalid (η a : ℝ) :
    effectiveSoftModulation false η a = 1 := by
  simp [effectiveSoftModulation]

/-- **S5**：有效统计下 `0 < m_eff ≤ 1`；无效统计下 `m_eff = 1`。 -/
lemma effectiveSoftModulation_mem {η a : ℝ} (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    0 < effectiveSoftModulation true η a ∧
      effectiveSoftModulation true η a ≤ 1 := by
  simp only [effectiveSoftModulation, ite_true]
  exact softModulation_mem hη0 hη1

/-- **S6**：统计无效时目标接口 fail-closed：`G_eff=I` 且调制中性 `m=1`。 -/
lemma online_stats_invalid_fail_closed (G : E →L[ℝ] E) (η a : ℝ) :
    effectiveMetric false true G = ContinuousLinearMap.id ℝ E ∧
      effectiveSoftModulation false η a = 1 := by
  constructor
  · unfold effectiveMetric
    simp
  · exact effectiveSoftModulation_invalid η a

/-- 带连续软调制的 G-路径能量（归一化方向）。 -/
theorem stepEnergyG_soft_normalized (G : E →L[ℝ] E) (δ w η a : ℝ)
    (u : E) (hpos : 0 < gQuad G u) :
    stepEnergyG G δ ((w * softModulation η a) • normalizeG G u) =
      (1 / 2 : ℝ) * δ * (w * softModulation η a) ^ 2 := by
  unfold stepEnergyG
  rw [gQuad_smul, normalizeG_quad G u hpos]
  ring

lemma stepEnergyG_soft_normalized_nonneg (G : E →L[ℝ] E) (δ w η a : ℝ)
    (u : E) (hδ : 0 ≤ δ) (hpos : 0 < gQuad G u) :
    0 ≤ stepEnergyG G δ ((w * softModulation η a) • normalizeG G u) := by
  rw [stepEnergyG_soft_normalized G δ w η a u hpos]
  exact mul_nonneg (mul_nonneg (by norm_num) hδ) (sq_nonneg _)

/-- 目标在线置信度（连续后验读数，不是角色标签）截断到 `[0,1]`。 -/
noncomputable def onlineConfidence (x : ℝ) : ℝ := clamp01 x

/-- **S7**：在线置信度有界 `[0,1]`，只作为连续读数/软调制输入。 -/
lemma online_confidence_mem (x : ℝ) :
    0 ≤ onlineConfidence x ∧ onlineConfidence x ≤ 1 :=
  clamp01_mem x

/-- 目标五项损失竞争：跨模态/同模态/decoder/正则/反馈。 -/
noncomputable def weightedLossSum (wCross wSame wDec wReg wFb : ℝ)
    (lCross lSame lDec lReg lFb : ℝ) : ℝ :=
  wCross * lCross + wSame * lSame + wDec * lDec +
    wReg * lReg + wFb * lFb

/-- **S8**：非负权重与非负损失下，五项竞争总损失非负，无角色监督项。 -/
lemma weightedLossSum_nonneg
    {wCross wSame wDec wReg wFb lCross lSame lDec lReg lFb : ℝ}
    (hwCross : 0 ≤ wCross) (hwSame : 0 ≤ wSame) (hwDec : 0 ≤ wDec)
    (hwReg : 0 ≤ wReg) (hwFb : 0 ≤ wFb)
    (hlCross : 0 ≤ lCross) (hlSame : 0 ≤ lSame) (hlDec : 0 ≤ lDec)
    (hlReg : 0 ≤ lReg) (hlFb : 0 ≤ lFb) :
    0 ≤ weightedLossSum wCross wSame wDec wReg wFb lCross lSame lDec lReg lFb := by
  unfold weightedLossSum
  exact add_nonneg
    (add_nonneg
      (add_nonneg
        (add_nonneg (mul_nonneg hwCross hlCross) (mul_nonneg hwSame hlSame))
        (mul_nonneg hwDec hlDec))
      (mul_nonneg hwReg hlReg))
    (mul_nonneg hwFb hlFb)

end

end PgsaNrsSptInterface
