import Mathlib

/-!
# 任务组成与 SPT 可学性（DEV §2.2.313）的标量代数边界

对应 `math/dev.md` §2.2.313。只证一维/逐坐标的二次风险代数命题：
- L-A：恒等任务（目标共享态 = 源共享态）下残差步 `u=0` 是唯一最小；
- L-B：恒等/变换混合分布（比例 `ρ`）下最优步 `u* = ρ·Δ`，最小风险 `ρ(1-ρ)Δ²`；
- L-C：任务上下文可区分两类任务时，门控可同时取 `u0=0, u1=Δ` 达到 0 风险；
  与共享步相比的额外风险正是 `ρ(1-ρ)Δ²`；
- L-D（§2.2.314）：恒等（权重 1）+ 文本补全（权重 `w`、位移 `d`、不可约项 `rmin`）
  的加权风险，最优步 `w·d/(1+w)`、最小风险 `w·rmin + w·d²/(1+w)`、门控增益
  `w·d²/(1+w)`，且最优步与位移项随 `w` 严格递增。

边界：仅证前向二次风险代数与最优性；不证 SPT 实际能被 SGD 学成该最优步、
不证能力生成质量/语义、不证 source usage/CE/top1 改善、不证真实数据分布满足混合模型假设。
逐坐标成立 ⇒ 对 `Fin d → ℝ` 的平方范数按坐标求和同样成立（未在 Lean 中展开向量版）。
-/

set_option linter.unusedVariables false

namespace TaskCompositionSpt

/-- 单任务二次风险：`(zs + u - zt)^2`。 -/
def risk (zs zt u : ℝ) : ℝ := (zs + u - zt) ^ 2

/-- L-A1：恒等任务（`zt = zs`）下风险等于 `u^2`。 -/
theorem L_A1_identity_risk_eq (z u : ℝ) : risk z z u = u ^ 2 := by
  unfold risk
  ring

/-- L-A2：恒等任务下 `u=0` 达到唯一最小（风险 0）。 -/
theorem L_A2_identity_min_unique (z u : ℝ) :
    0 ≤ risk z z u ∧ (risk z z u = 0 ↔ u = 0) := by
  rw [L_A1_identity_risk_eq]
  constructor
  · positivity
  · constructor
    · intro h
      have : u = 0 := by nlinarith [sq_nonneg u]
      exact this
    · intro h
      subst h
      ring

/-- 混合风险：比例 `r` 的变换任务（位移 `d`）与 `1-r` 的恒等任务。 -/
def mixRisk (r d u : ℝ) : ℝ := (1 - r) * u ^ 2 + r * (u - d) ^ 2

/-- L-B1：混合风险配方差分解。 -/
theorem L_B1_mix_risk_decomp (r d u : ℝ) :
    mixRisk r d u = (u - r * d) ^ 2 + r * (1 - r) * d ^ 2 := by
  unfold mixRisk
  ring

/-- L-B2：`r ∈ [0,1]` 时最优步为 `u* = r·d`，且最小风险为 `r(1-r)d²`。 -/
theorem L_B2_mix_risk_min_at (r d u : ℝ) :
    mixRisk r d (r * d) = r * (1 - r) * d ^ 2 ∧
    mixRisk r d u - mixRisk r d (r * d) = (u - r * d) ^ 2 := by
  constructor
  · unfold mixRisk
    ring
  · rw [L_B1_mix_risk_decomp r d u, L_B1_mix_risk_decomp r d (r * d)]
    ring

/-- L-B3：`r=0`（纯恒等）⇒ 最优步为 0；`r>0` 且 `d≠0` ⇒ 最优步非零。 -/
theorem L_B3_step_zero_iff (r d : ℝ) :
    (r = 0 → r * d = 0) ∧ (0 < r → d ≠ 0 → r * d ≠ 0) := by
  constructor
  · intro h
    simp [h]
  · intro hr hd
    exact mul_ne_zero (ne_of_gt hr) hd

/-- 门控风险：上下文可区分两类任务时分别取步 `u0`（恒等）与 `u1`（变换）。 -/
def gatedRisk (r d u0 u1 : ℝ) : ℝ := (1 - r) * u0 ^ 2 + r * (u1 - d) ^ 2

/-- L-C1：`r ∈ [0,1]` 时门控风险非负。 -/
theorem L_C1_gated_nonneg (r d u0 u1 : ℝ) (hr0 : 0 ≤ r) (hr1 : r ≤ 1) :
    0 ≤ gatedRisk r d u0 u1 := by
  unfold gatedRisk
  have h0 : 0 ≤ (1 - r) * u0 ^ 2 := mul_nonneg (by linarith) (sq_nonneg u0)
  have h1 : 0 ≤ r * (u1 - d) ^ 2 := mul_nonneg hr0 (sq_nonneg (u1 - d))
  linarith

/-- L-C2：`r ∈ (0,1)` 时门控风险在 `u0=0, u1=d` 达到唯一最小（0）。 -/
theorem L_C2_gated_min_unique (r d u0 u1 : ℝ) (hr0 : 0 < r) (hr1 : r < 1) :
    0 ≤ gatedRisk r d u0 u1 ∧
    (gatedRisk r d u0 u1 = 0 ↔ u0 = 0 ∧ u1 = d) := by
  constructor
  · exact L_C1_gated_nonneg r d u0 u1 (le_of_lt hr0) (le_of_lt hr1)
  · constructor
    · intro h
      have hsum : (1 - r) * u0 ^ 2 + r * (u1 - d) ^ 2 = 0 := h
      have ha : 0 ≤ (1 - r) * u0 ^ 2 := mul_nonneg (by linarith) (sq_nonneg u0)
      have hb : 0 ≤ r * (u1 - d) ^ 2 := mul_nonneg (le_of_lt hr0) (sq_nonneg (u1 - d))
      have ha0 : (1 - r) * u0 ^ 2 = 0 := by linarith
      have hb0 : r * (u1 - d) ^ 2 = 0 := by linarith
      have hu0 : u0 ^ 2 = 0 := by
        rcases mul_eq_zero.mp ha0 with h1 | h1
        · linarith
        · exact h1
      have hud : (u1 - d) ^ 2 = 0 := by
        rcases mul_eq_zero.mp hb0 with h1 | h1
        · exact absurd h1 (ne_of_gt hr0)
        · exact h1
      have h0 : u0 = 0 := by nlinarith [sq_nonneg u0]
      have h1 : u1 = d := by nlinarith [sq_nonneg (u1 - d)]
      exact ⟨h0, h1⟩
    · intro h
      rcases h with ⟨h0, h1⟩
      subst h0
      subst h1
      unfold gatedRisk
      ring

/-- L-C3：门控最小风险（0）≤ 共享步最小风险；当 `r∈(0,1)` 且 `d≠0` 时差距严格为正。 -/
theorem L_C3_gating_gain (r d : ℝ) (hr0 : 0 < r) (hr1 : r < 1) (hd : d ≠ 0) :
    gatedRisk r d 0 d = 0 ∧
    0 < mixRisk r d (r * d) := by
  constructor
  · unfold gatedRisk
    ring
  · rw [L_B1_mix_risk_decomp r d (r * d)]
    have h1 : 0 < 1 - r := by linarith
    have h2 : 0 < d ^ 2 := by exact sq_pos_of_ne_zero hd
    have h3 : 0 < r * (1 - r) := mul_pos hr0 h1
    nlinarith [mul_pos h3 h2]

/-! ### §2.2.314 文本补全任务（prefix→suffix）的加权混合（L-D）

对应 `math/dev.md` §2.2.314：恒等任务（权重 1，目标共享态 = 源共享态）与补全任务
（权重 `w`，所需位移 `d`，不可约项 `rmin ≥ 0`）的加权二次风险。
-/

/-- 补全任务二次风险：`rmin + (u - d)^2`。 -/
def compRisk (rmin d u : ℝ) : ℝ := rmin + (u - d) ^ 2

/-- 恒等（权重 1）+ 补全（权重 `w`）的加权风险。 -/
def wCompRisk (w rmin d u : ℝ) : ℝ := u ^ 2 + w * compRisk rmin d u

/-- 门控加权风险：恒等任务取步 `u0`，补全任务取步 `u1`。 -/
def wCompGatedRisk (w rmin d u0 u1 : ℝ) : ℝ := u0 ^ 2 + w * (rmin + (u1 - d) ^ 2)

/-- L-D1：加权风险配方差分解。 -/
theorem L_D1_weighted_comp_decomp (w rmin d u : ℝ) (hw : 1 + w ≠ 0) :
    wCompRisk w rmin d u =
      w * rmin + (1 + w) * (u - w * d / (1 + w)) ^ 2 + w * d ^ 2 / (1 + w) := by
  unfold wCompRisk compRisk
  field_simp [hw]
  ring

/-- L-D2：`w>0`、`d≠0`、`rmin≥0` 时最优步 `u* = w·d/(1+w)`，最小风险严格为正，
且任意步与最优步之差为 `(1+w)(u-u*)^2`。 -/
theorem L_D2_weighted_comp_opt (w rmin d u : ℝ)
    (hw : 0 < w) (hd : d ≠ 0) (hr : 0 ≤ rmin) :
    wCompRisk w rmin d (w * d / (1 + w)) = w * rmin + w * d ^ 2 / (1 + w) ∧
    0 < wCompRisk w rmin d (w * d / (1 + w)) ∧
    wCompRisk w rmin d u - wCompRisk w rmin d (w * d / (1 + w)) =
      (1 + w) * (u - w * d / (1 + w)) ^ 2 := by
  have hw1 : 1 + w ≠ 0 := by linarith
  have hpos : 0 < 1 + w := by linarith
  have hmin : wCompRisk w rmin d (w * d / (1 + w)) =
      w * rmin + w * d ^ 2 / (1 + w) := by
    have h := L_D1_weighted_comp_decomp w rmin d (w * d / (1 + w)) hw1
    have hzero : w * d / (1 + w) - w * d / (1 + w) = 0 := sub_self _
    rw [hzero] at h
    simpa using h
  refine ⟨hmin, ?_, ?_⟩
  · rw [hmin]
    have h1 : 0 ≤ w * rmin := mul_nonneg (le_of_lt hw) hr
    have h2 : 0 < d ^ 2 := sq_pos_of_ne_zero hd
    have h3 : 0 < w * d ^ 2 := mul_pos hw h2
    have h4 : 0 < w * d ^ 2 / (1 + w) := div_pos h3 hpos
    linarith
  · rw [L_D1_weighted_comp_decomp w rmin d u hw1, hmin]
    ring

/-- L-D3：任务上下文可区分时门控风险最小为 `w·rmin`；与共享步最优风险之差为
`w·d²/(1+w) > 0`（门控增益严格为正）。 -/
theorem L_D3_weighted_comp_gate_gain (w rmin d : ℝ) (hw : 0 < w) (hd : d ≠ 0) :
    wCompGatedRisk w rmin d 0 d = w * rmin ∧
    wCompRisk w rmin d (w * d / (1 + w)) - wCompGatedRisk w rmin d 0 d =
      w * d ^ 2 / (1 + w) ∧
    0 < w * d ^ 2 / (1 + w) := by
  have hw1 : 1 + w ≠ 0 := by linarith
  have hpos : 0 < 1 + w := by linarith
  have hmin : wCompRisk w rmin d (w * d / (1 + w)) = w * rmin + w * d ^ 2 / (1 + w) := by
    have h := L_D1_weighted_comp_decomp w rmin d (w * d / (1 + w)) hw1
    have hzero : w * d / (1 + w) - w * d / (1 + w) = 0 := sub_self _
    rw [hzero] at h
    simpa using h
  have hgate : wCompGatedRisk w rmin d 0 d = w * rmin := by
    unfold wCompGatedRisk
    ring
  refine ⟨hgate, ?_, ?_⟩
  · rw [hmin, hgate]
    ring
  · have h2 : 0 < d ^ 2 := sq_pos_of_ne_zero hd
    exact div_pos (mul_pos hw h2) hpos

/-- L-D4：`d>0` 时最优步 `w·d/(1+w)` 随补全权重 `w` 严格递增。 -/
theorem L_D4_weighted_comp_step_monotone (w1 w2 d : ℝ)
    (hw1 : 0 ≤ w1) (hw12 : w1 < w2) (hd : 0 < d) :
    w1 * d / (1 + w1) < w2 * d / (1 + w2) := by
  have h1 : 0 < 1 + w1 := by linarith
  have h2 : 0 < 1 + w2 := by linarith
  have hdiff : w1 * d / (1 + w1) - w2 * d / (1 + w2) =
      (w1 - w2) * d / ((1 + w1) * (1 + w2)) := by
    field_simp [ne_of_gt h1, ne_of_gt h2]
    ring
  have hneg : w1 * d / (1 + w1) - w2 * d / (1 + w2) < 0 := by
    rw [hdiff]
    exact div_neg_of_neg_of_pos
      (mul_neg_of_neg_of_pos (by linarith) hd) (mul_pos h1 h2)
  linarith

/-- L-D5：补全权重越大，最小风险中的位移项 `w·d²/(1+w)` 严格越大。 -/
theorem L_D5_weighted_comp_transport_monotone (w1 w2 d : ℝ)
    (hw1 : 0 ≤ w1) (hw12 : w1 < w2) (hd : d ≠ 0) :
    w1 * d ^ 2 / (1 + w1) < w2 * d ^ 2 / (1 + w2) := by
  have h1 : 0 < 1 + w1 := by linarith
  have h2 : 0 < 1 + w2 := by linarith
  have hdiff : w1 * d ^ 2 / (1 + w1) - w2 * d ^ 2 / (1 + w2) =
      (w1 - w2) * d ^ 2 / ((1 + w1) * (1 + w2)) := by
    field_simp [ne_of_gt h1, ne_of_gt h2]
    ring
  have hneg : w1 * d ^ 2 / (1 + w1) - w2 * d ^ 2 / (1 + w2) < 0 := by
    rw [hdiff]
    exact div_neg_of_neg_of_pos
      (mul_neg_of_neg_of_pos (by linarith) (sq_pos_of_ne_zero hd)) (mul_pos h1 h2)
  linarith

end TaskCompositionSpt
