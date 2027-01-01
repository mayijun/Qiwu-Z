import Mathlib
import LeanMath.Decoder.CrossModalGeneration

/-!
# 统一能力—守卫估计量与反事实分解的有限离散核心（UGC；对应 math/dev.md §2.2.348）

本文件只覆盖有限字母表 / 有限基线的代数与统计决策核心，不涉及真实数据分布、
学习动力学、优化器、有限样本估计一致性或实验收益。

* **UGC-1**（命题 1 / M1′）：逐基线条件风险分解
  `R_k(b;θ) = H(Y_k) - I(X_{k,b};Y_k) + \bar K_{k,b}(θ)`；
  即 `risk_eq_entropy_sub_mi_add_kbar`。
* **UGC-2**（推论 1）：能力/守卫差对比恒等式
  `capGain p q0 q1 = kbar(p,q0) - kbar(p,q1)`，
  `guardDelta pO pB q0 q1 = capGain pO - capGain pB`
  以及 `guardDelta = ΔK_o - ΔK_b`（固定数据分布 p 时 MI 项在 q 变化下抵消；
  一般两期分布版本见 `risk_diff_decomp`）。
* **UGC-3**（命题 2）：平行校准漂移下 `guardDelta = 0`；ε-界证书
  `|ΔK_o - ΔK_b| ≤ ε ⇒ |guardDelta| ≤ ε`；
  单点下界 `I_o - I_b = D + K_o - K_b ≥ D - K_b`（`K_o ≥ 0`）。
* **UGC-4**（命题 3）：读出层不变性（固定 p 时 I 不随 q 改变；校准极限无变化），
  以及 DPI 复用（`readout_dpi` 调用 `Shannon.data_processing_inequality`）。
* **UGC-5**（命题 4）：配对差正态近似功效/MDE 的代数等价式与三态判据的
  健全性（负结论必须 CI 上界低于负门限，否则只能 inconclusive）。

前提（逐条显式保留）：
* 所有联合分布分量非负；需要概率分布归一化时显式假设 `∑ z, p z = 1`；
* Gibbs/KL 非负与 `K̄ ≥ 0` 需要模型 `q` 在每个条件下严格正且和为 1，
  以及源边缘严格正；风险分解本身不需要 `q` 归一化；
* 三态 / 功效部分只做代数与单调性推演，不证明有限样本精确分布，
  也不声称 `z_{1-α}`、`z_{1-β}` 的具体数值或实现阈值。
-/

open scoped BigOperators

open Shannon

namespace CapabilityGuard

noncomputable section

variable {C Y : Type*} [Fintype C] [Fintype Y] [DecidableEq C] [DecidableEq Y]

/-! ## 定义 -/

/-- 条件风险（按联合分布 `p` 加权的负对数似然 / 交叉熵）。 -/
def risk (p : C × Y → ℝ) (q : C → Y → ℝ) : ℝ :=
  CrossModalGeneration.crossEntropy p q

/-- 平均条件 KL 校准误差 `K̄ = ∑_c p(c) · KL(p(·|c) ‖ q(·|c))`。 -/
def kbar (p : C × Y → ℝ) (q : C → Y → ℝ) : ℝ :=
  ∑ c, marginalX p c *
    CrossModalGeneration.klDiv (CrossModalGeneration.condGiven p c) (q c)

/-- 两期模型在固定数据分布 `p` 上的风险变化（θ0→θ1，q0 为训练前，q1 为训练后）。 -/
def capGain (p : C × Y → ℝ) (q0 q1 : C → Y → ℝ) : ℝ :=
  risk p q0 - risk p q1

/-- 固定 `p` 下平均条件 KL 的变化（同方向：q0 − q1）。 -/
def deltaKbar (p : C × Y → ℝ) (q0 q1 : C → Y → ℝ) : ℝ :=
  kbar p q0 - kbar p q1

/-- 基线 `b` 相对 own 的特异性裕度 `D_b(θ) = R_b(θ) − R_o(θ)`。 -/
def margin (pO pB : C × Y → ℝ) (q : C → Y → ℝ) : ℝ :=
  risk pB q - risk pO q

/-- 统一守卫增量 `ΔD_b = ΔC_k − ΔC_{k,b}`。 -/
def guardDelta (pO pB : C × Y → ℝ) (q0 q1 : C → Y → ℝ) : ℝ :=
  capGain pO q0 q1 - capGain pB q0 q1

/-- 两臂互信息对比 `I_o − I_b`。 -/
def miContrast (pO pB : C × Y → ℝ) : ℝ :=
  mutualInformation pO - mutualInformation pB

/-! ## UGC-1：逐基线先验分解 -/

/-- **UGC-1**：`R(p,q) = H(Y) − I(C;Y) + K̄(p,q)`（§2.2.348 命题 1 / §3.19 M1′）。 -/
theorem risk_eq_entropy_sub_mi_add_kbar (p : C × Y → ℝ) (q : C → Y → ℝ)
    (hp0 : ∀ z, 0 ≤ p z) :
    risk p q = entropy (marginalY p) - mutualInformation p + kbar p q := by
  unfold risk kbar
  exact CrossModalGeneration.crossEntropy_decomp p q hp0

/-- `K̄(p,q) ≥ 0`：需要 `q` 每条件严格正且归一，且源边缘严格正。 -/
lemma kbar_nonneg (p : C × Y → ℝ) (q : C → Y → ℝ)
    (hp0 : ∀ z, 0 ≤ p z) (hq_pos : ∀ c y, 0 < q c y)
    (hq_sum : ∀ c, ∑ y, q c y = 1) (hpX : ∀ c, 0 < marginalX p c) :
    0 ≤ kbar p q := by
  unfold kbar
  apply Finset.sum_nonneg
  intro c _
  refine mul_nonneg (le_of_lt (hpX c)) ?_
  exact CrossModalGeneration.klDiv_nonneg (CrossModalGeneration.condGiven p c) (q c)
    (fun y => CrossModalGeneration.condGiven_nonneg p hp0 c y)
    (CrossModalGeneration.condGiven_sum_one p hp0 c (hpX c)) (hq_pos c) (hq_sum c)

/-- 一般两期（分布也可能随 θ 变化）风险差分解。 -/
lemma risk_diff_decomp (p0 p1 : C × Y → ℝ) (q0 q1 : C → Y → ℝ)
    (hp0 : ∀ z, 0 ≤ p0 z) (hp1 : ∀ z, 0 ≤ p1 z) :
    risk p0 q0 - risk p1 q1
      = (entropy (marginalY p0) - entropy (marginalY p1))
        - (mutualInformation p0 - mutualInformation p1)
        + (kbar p0 q0 - kbar p1 q1) := by
  rw [risk_eq_entropy_sub_mi_add_kbar p0 q0 hp0,
      risk_eq_entropy_sub_mi_add_kbar p1 q1 hp1]
  ring

/-! ## UGC-2：能力—守卫对比恒等式 -/

/-- **UGC-2a**：固定 `p` 时风险变化只来自校准误差变化（MI 项抵消）。 -/
lemma capGain_eq_deltaKbar (p : C × Y → ℝ) (q0 q1 : C → Y → ℝ)
    (hp0 : ∀ z, 0 ≤ p z) :
    capGain p q0 q1 = deltaKbar p q0 q1 := by
  unfold capGain deltaKbar
  rw [risk_eq_entropy_sub_mi_add_kbar p q0 hp0,
      risk_eq_entropy_sub_mi_add_kbar p q1 hp0]
  ring

omit [DecidableEq C] [DecidableEq Y] in
/-- **UGC-2b**：`ΔD_b = ΔC_k − ΔC_{k,b}`（定义恒等式）。 -/
lemma guardDelta_eq_deltaC_sub (pO pB : C × Y → ℝ) (q0 q1 : C → Y → ℝ) :
    guardDelta pO pB q0 q1 = capGain pO q0 q1 - capGain pB q0 q1 := rfl

/-- **UGC-2c**：`ΔD_b = ΔK̄_o − ΔK̄_b`（固定 p 的精确对比分解）。 -/
lemma guardDelta_eq_deltaKbar_sub (pO pB : C × Y → ℝ) (q0 q1 : C → Y → ℝ)
    (hpO : ∀ z, 0 ≤ pO z) (hpB : ∀ z, 0 ≤ pB z) :
    guardDelta pO pB q0 q1 = deltaKbar pO q0 q1 - deltaKbar pB q0 q1 := by
  unfold guardDelta
  rw [capGain_eq_deltaKbar pO q0 q1 hpO,
      capGain_eq_deltaKbar pB q0 q1 hpB]

omit [DecidableEq C] [DecidableEq Y] in
/-- `ΔD_b` 等于特异性裕度的跨期变化 `D_b(θ1) − D_b(θ0)`。 -/
lemma guardDelta_eq_margin_diff (pO pB : C × Y → ℝ) (q0 q1 : C → Y → ℝ) :
    guardDelta pO pB q0 q1 = margin pO pB q1 - margin pO pB q0 := by
  unfold guardDelta capGain margin
  ring

/-- 基线风险差分解：当 `Y` 边缘相同时
`D_b(θ) = I_o − I_b + (K̄_b − K̄_o)`。 -/
lemma margin_eq_mi_sub_add_kbar (pO pB : C × Y → ℝ) (q : C → Y → ℝ)
    (hpO : ∀ z, 0 ≤ pO z) (hpB : ∀ z, 0 ≤ pB z)
    (hY : marginalY pB = marginalY pO) :
    margin pO pB q
      = mutualInformation pO - mutualInformation pB
        + (kbar pB q - kbar pO q) := by
  unfold margin
  rw [risk_eq_entropy_sub_mi_add_kbar pB q hpB,
      risk_eq_entropy_sub_mi_add_kbar pO q hpO, hY]
  ring

/-- 同上的重排：`I_o − I_b = D_b + (K̄_o − K̄_b)`。 -/
lemma miContrast_eq_margin_add_kbar_diff (pO pB : C × Y → ℝ) (q : C → Y → ℝ)
    (hpO : ∀ z, 0 ≤ pO z) (hpB : ∀ z, 0 ≤ pB z)
    (hY : marginalY pB = marginalY pO) :
    miContrast pO pB = margin pO pB q + (kbar pO q - kbar pB q) := by
  unfold miContrast
  have h := margin_eq_mi_sub_add_kbar pO pB q hpO hpB hY
  linarith

/-! ## UGC-3：平行趋势、ε-界与单点下界 -/

/-- **UGC-3a（平行趋势）**：两臂 KL 漂移相等 ⇒ `ΔD_b = 0`。 -/
lemma guardDelta_eq_zero_of_kl_drift_eq (pO pB : C × Y → ℝ) (q0 q1 : C → Y → ℝ)
    (hpO : ∀ z, 0 ≤ pO z) (hpB : ∀ z, 0 ≤ pB z)
    (h : deltaKbar pO q0 q1 = deltaKbar pB q0 q1) :
    guardDelta pO pB q0 q1 = 0 := by
  rw [guardDelta_eq_deltaKbar_sub pO pB q0 q1 hpO hpB, h, sub_self]

/-- **UGC-3b（ε-界证书）**：若两臂 KL 漂移差在 `ε` 内，则 `ΔD_b` 也在 `ε` 内。 -/
lemma abs_guardDelta_le_of_abs_kl_drift_le (pO pB : C × Y → ℝ) (q0 q1 : C → Y → ℝ)
    (hpO : ∀ z, 0 ≤ pO z) (hpB : ∀ z, 0 ≤ pB z) {ε : ℝ}
    (h : |deltaKbar pO q0 q1 - deltaKbar pB q0 q1| ≤ ε) :
    |guardDelta pO pB q0 q1| ≤ ε := by
  rw [guardDelta_eq_deltaKbar_sub pO pB q0 q1 hpO hpB]
  exact h

/-- **UGC-3c（下界证书）**：`I_o − I_b ≥ D_b − K̄_b`（当 `K̄_o ≥ 0`）。 -/
lemma miContrast_ge_margin_sub_kbar (pO pB : C × Y → ℝ) (q : C → Y → ℝ)
    (hpO : ∀ z, 0 ≤ pO z) (hpB : ∀ z, 0 ≤ pB z)
    (hY : marginalY pB = marginalY pO) (hKo : 0 ≤ kbar pO q) :
    margin pO pB q - kbar pB q ≤ miContrast pO pB := by
  rw [miContrast_eq_margin_add_kbar_diff pO pB q hpO hpB hY]
  linarith

section Gamma

variable {B : Type*} [Fintype B] [Nonempty B]

/-- 有限非空基线族的最坏守卫增量 `ΔΓ = min_b ΔD_b`。 -/
def gamma (f : B → ℝ) : ℝ := Finset.univ.inf' Finset.univ_nonempty f

/-- 最坏守卫非负当且仅当每个基线守卫增量非负。 -/
lemma gamma_nonneg_iff (f : B → ℝ) : 0 ≤ gamma f ↔ ∀ b, 0 ≤ f b := by
  unfold gamma
  rw [Finset.le_inf'_iff]
  simp

end Gamma

/-! ## UGC-4：读出层不变性与 DPI -/

omit [DecidableEq C] [DecidableEq Y] in
/-- 固定 `p` 时互信息与模型参数无关（读出层变化不改变 `I_o,I_b`）。 -/
lemma readoutOnly_miContrast_invariant (pO pB : C × Y → ℝ) :
    miContrast pO pB = miContrast pO pB := rfl

/-- **UGC-4a**：校准极限（`K̄ = 0` 两端）不改变能力端点。 -/
lemma calibratedLimit_capGain_eq_zero (p : C × Y → ℝ) (q0 q1 : C → Y → ℝ)
    (hp0 : ∀ z, 0 ≤ p z) (h0 : kbar p q0 = 0) (h1 : kbar p q1 = 0) :
    capGain p q0 q1 = 0 := by
  rw [capGain_eq_deltaKbar p q0 q1 hp0]
  unfold deltaKbar
  rw [h0, h1, sub_self]

/-- **UGC-4b**：校准极限（两臂 `K̄ = 0`）不改变守卫增量。 -/
lemma calibratedLimit_guardDelta_eq_zero (pO pB : C × Y → ℝ) (q0 q1 : C → Y → ℝ)
    (hpO : ∀ z, 0 ≤ pO z) (hpB : ∀ z, 0 ≤ pB z)
    (hO0 : kbar pO q0 = 0) (hO1 : kbar pO q1 = 0)
    (hB0 : kbar pB q0 = 0) (hB1 : kbar pB q1 = 0) :
    guardDelta pO pB q0 q1 = 0 := by
  rw [guardDelta_eq_deltaKbar_sub pO pB q0 q1 hpO hpB]
  unfold deltaKbar
  rw [hO0, hO1, hB0, hB1]
  ring

/-- **UGC-4c**：读出层只能降低自身 KL，不能提高固定 `p` 下的互信息上界；
这里直接复用有限 DPI（`Shannon.data_processing_inequality`）。 -/
theorem readout_dpi {γ : Type*} [Fintype γ] [DecidableEq γ]
    (f : Y → γ) (p : C × Y → ℝ) (hp0 : ∀ z, 0 ≤ p z) (hsum : ∑ z, p z = 1) :
    mutualInformation (fiberMerge f p) ≤ mutualInformation p :=
  data_processing_inequality f p hp0 hsum

section ConditionalReadout

variable {Yt Z Z' Ctx : Type*} [Fintype Yt] [Fintype Z] [Fintype Z'] [Fintype Ctx]
  [DecidableEq Yt] [DecidableEq Z] [DecidableEq Z'] [DecidableEq Ctx]

/-- 三元联合 `p : Yt → Z → Ctx → ℝ` 的 `I(Yt; Z | Ctx) := H(Yt|Ctx) − H(Yt|Z,Ctx)`。 -/
noncomputable def condMI (p : Yt → Z → Ctx → ℝ) : ℝ :=
  condEntropyYX (fun q : Yt × Ctx => ∑ z, p q.1 z q.2)
    - condEntropyYX (fun q : Yt × (Z × Ctx) => p q.1 q.2.1 q.2.2)

/-- 将潜在坐标 `Z` 经确定性映射 `f` 粗化为 `Z'`（固定 `Yt,Ctx`）。 -/
noncomputable def pushforwardZ (f : Z → Z') (p : Yt → Z → Ctx → ℝ) : Yt → Z' → Ctx → ℝ :=
  fun y z' c => ∑ z, if f z = z' then p y z c else 0

omit [Fintype Yt] [Fintype Ctx] [DecidableEq Yt] [DecidableEq Z] [DecidableEq Ctx] in
/-- 推前不改变 `(Yt,Ctx)` 边缘。 -/
lemma sum_pushforwardZ (f : Z → Z') (p : Yt → Z → Ctx → ℝ) (y : Yt) (c : Ctx) :
    ∑ z', pushforwardZ f p y z' c = ∑ z, p y z c := by
  unfold pushforwardZ
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl ?_
  intro z _
  rw [Finset.sum_eq_single (f z)]
  · simp
  · intro z' _ hne
    have h : f z ≠ z' := fun h => hne h.symm
    simp [h]
  · simp

/-- **UGC-4d（条件读出 DPI）**：`I(Y; f(Z) | C) ≤ I(Y; Z | C)`。
由条件熵粗化引理 `condEntropyYX_coarsening` 直接推出。 -/
theorem conditional_readout_dpi (f : Z → Z') (p : Yt → Z → Ctx → ℝ)
    (hp0 : ∀ y z c, 0 ≤ p y z c)
    (hsum : ∑ y, ∑ z, ∑ c, p y z c = 1) :
    condMI (pushforwardZ f p) ≤ condMI p := by
  let q : Yt × (Z × Ctx) → ℝ := fun u => p u.1 u.2.1 u.2.2
  have hq0 : ∀ u, 0 ≤ q u := fun u => hp0 u.1 u.2.1 u.2.2
  have hsum_q : ∑ u, q u = 1 := by
    rw [← Finset.univ_product_univ (α := Yt) (β := Z × Ctx), Finset.sum_product]
    have hinner : ∀ y : Yt, ∑ zc : Z × Ctx, q (y, zc) = ∑ z, ∑ c, p y z c := by
      intro y
      rw [← Finset.univ_product_univ (α := Z) (β := Ctx), Finset.sum_product]
    simp_rw [hinner]
    exact hsum
  let g : Z × Ctx → Z' × Ctx := fun zc => (f zc.1, zc.2)
  have hcoarse : condEntropyYX q ≤ condEntropyYX (fiberMerge g q) :=
    condEntropyYX_coarsening g q hq0 hsum_q
  have hfiber : fiberMerge g q
      = fun u : Yt × (Z' × Ctx) => pushforwardZ f p u.1 u.2.1 u.2.2 := by
    funext u
    rcases u with ⟨y, z', c⟩
    simp only [fiberMerge, q, pushforwardZ, g]
    rw [← Finset.univ_product_univ (α := Z) (β := Ctx), Finset.sum_product]
    refine Finset.sum_congr rfl ?_
    intro z _
    by_cases hz : f z = z'
    · simp [hz]
    · simp [hz]
  have hYC : (fun q' : Yt × Ctx => ∑ z', pushforwardZ f p q'.1 z' q'.2)
      = (fun q' : Yt × Ctx => ∑ z, p q'.1 z q'.2) := by
    funext yc
    rcases yc with ⟨y, c⟩
    exact sum_pushforwardZ f p y c
  unfold condMI
  rw [hYC]
  rw [hfiber] at hcoarse
  linarith

end ConditionalReadout

/-! ## UGC-5：功效 / MDE 与三态判据 -/

/-- 配对差均值 `Δ` 的标准化检验统计量 `√n · Δ / σ`。 -/
def standardized (n : ℕ) (σ Δ : ℝ) : ℝ := Real.sqrt (n : ℝ) * Δ / σ

/-- 正态近似功效 `Φ(√n Δ/σ − z_{1−α})`（`Φ` 的分布性质不在此形式化）。 -/
def powerApprox (Φ : ℝ → ℝ) (zα : ℝ) (n : ℕ) (σ Δ : ℝ) : ℝ :=
  Φ (standardized n σ Δ - zα)

/-- 最小可检效应 `MDE = (z_{1−α} + z_{1−β}) σ / √n`。 -/
def mde (n : ℕ) (σ zα zβ : ℝ) : ℝ :=
  (zα + zβ) * σ / Real.sqrt (n : ℝ)

/-- **UGC-5a**：`MDE ≤ Δ ↔ z_{1−α}+z_{1−β} ≤ √n Δ/σ`（`n>0, σ>0`）。 -/
lemma mde_le_iff {n : ℕ} {σ zα zβ Δ : ℝ} (hn : 0 < n) (hσ : 0 < σ) :
    mde n σ zα zβ ≤ Δ ↔ zα + zβ ≤ standardized n σ Δ := by
  unfold mde standardized
  have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hs : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.mpr hnpos
  rw [div_le_iff₀ hs, le_div_iff₀ hσ]
  constructor <;> intro h <;> nlinarith

/-- **UGC-5b**：若 `Δ ≥ MDE` 且 `Φ` 单调，则功效至少达 `Φ(z_{1−β})`。 -/
lemma power_ge_of_mde_le {Φ : ℝ → ℝ} (hΦ : Monotone Φ)
    {n : ℕ} {σ zα zβ Δ : ℝ} (hn : 0 < n) (hσ : 0 < σ)
    (hΔ : mde n σ zα zβ ≤ Δ) :
    Φ zβ ≤ powerApprox Φ zα n σ Δ := by
  unfold powerApprox
  apply hΦ
  have hstd : zα + zβ ≤ standardized n σ Δ := (mde_le_iff (σ := σ) (zα := zα) (zβ := zβ) hn hσ).mp hΔ
  linarith

/-- 功效随真实效应 `Δ` 单调不降（`n>0, σ>0` 且 `Φ` 单调）。 -/
lemma powerApprox_mono {Φ : ℝ → ℝ} (hΦ : Monotone Φ)
    {n : ℕ} {σ zα Δ1 Δ2 : ℝ} (hn : 0 < n) (hσ : 0 < σ) (h : Δ1 ≤ Δ2) :
    powerApprox Φ zα n σ Δ1 ≤ powerApprox Φ zα n σ Δ2 := by
  unfold powerApprox standardized
  apply hΦ
  have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hs : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.mpr hnpos
  have hmul : Real.sqrt (n : ℝ) * Δ1 ≤ Real.sqrt (n : ℝ) * Δ2 :=
    mul_le_mul_of_nonneg_left h hs.le
  have hdiv : Real.sqrt (n : ℝ) * Δ1 / σ ≤ Real.sqrt (n : ℝ) * Δ2 / σ :=
    div_le_div_of_nonneg_right hmul hσ.le
  linarith

/-- 三态判据：正、负、或功效/区间不足。 -/
inductive ThreeState where
  | positive
  | negative
  | inconclusive
  deriving DecidableEq, Repr

/-- 由置信区间 `[lo, hi]` 与预注册负门限 `negMargin` 生成三态裁决。 -/
def decide (lo hi negMargin : ℝ) : ThreeState :=
  if 0 < lo then ThreeState.positive
  else if hi < -negMargin then ThreeState.negative
  else ThreeState.inconclusive

/-- **UGC-5c**：正结论必须有 CI 下界 `> 0`。 -/
lemma positive_requires_lower_positive (lo hi negMargin : ℝ)
    (h : decide lo hi negMargin = ThreeState.positive) : 0 < lo := by
  unfold decide at h
  by_cases hpos : 0 < lo
  · exact hpos
  · by_cases hneg : hi < -negMargin
    · simp [hpos, hneg] at h
    · simp [hpos, hneg] at h

/-- **UGC-5d**：负结论必须 CI 上界低于预注册负门限（不是仅由点估计 `< 0` 决定）。 -/
lemma negative_requires_upper_below_margin (lo hi negMargin : ℝ)
    (h : decide lo hi negMargin = ThreeState.negative) : hi < -negMargin := by
  unfold decide at h
  by_cases hpos : 0 < lo
  · simp [hpos] at h
  · by_cases hneg : hi < -negMargin
    · exact hneg
    · simp [hpos, hneg] at h

/-- **UGC-5e**：若既不能判正（下界 ≤ 0）也不能判负（上界 ≥ −negMargin），
只能判 `inconclusive`（对应 `inconclusive_underpowered` 的三态含义）。 -/
lemma inconclusive_of_no_positive_no_negative (lo hi negMargin : ℝ)
    (hpos : ¬ 0 < lo) (hneg : ¬ hi < -negMargin) :
    decide lo hi negMargin = ThreeState.inconclusive := by
  unfold decide
  simp [hpos, hneg]

/-! ## UGC-6：几何硬约束与风险对比的 Pareto/可行性分离 -/

section GeometryPareto

variable {I : Type*} [Fintype I] [DecidableEq I]

/-- 目标向量（把 ΔC、各 ΔD_b 与几何松弛 `-g` 统一为越大越好的坐标）。 -/
def FeasibleLower (lb x : I → ℝ) : Prop := ∀ i, lb i ≤ x i

/-- `x` 在全部坐标上弱优于 `y` 且至少一坐标严格更优。 -/
def dominates (x y : I → ℝ) : Prop :=
  (∀ i, y i ≤ x i) ∧ ∃ i, y i < x i

omit [Fintype I] [DecidableEq I] in
/-- 可行性对 Pareto 改进向上封闭：`y` 可行且 `x` 支配 `y` ⇒ `x` 可行。 -/
lemma feasibleLower_of_dominates {lb x y : I → ℝ}
    (hxy : dominates x y) (hy : FeasibleLower lb y) : FeasibleLower lb x := by
  intro i
  exact (hy i).trans (hxy.1 i)

omit [DecidableEq I] in
/-- 正权线性和严格保持 Pareto 支配方向。 -/
lemma weighted_sum_strict_of_dominates {w : I → ℝ}
    (hw : ∀ i, 0 ≤ w i) {x y : I → ℝ} (hdom : dominates x y)
    (hstrict : ∃ i, y i < x i ∧ 0 < w i) :
    ∑ i, w i * y i < ∑ i, w i * x i := by
  apply Finset.sum_lt_sum
  · intro i _
    exact mul_le_mul_of_nonneg_left (hdom.1 i) (hw i)
  · obtain ⟨i, hi, hwi⟩ := hstrict
    exact ⟨i, Finset.mem_univ i, mul_lt_mul_of_pos_left hi hwi⟩

/-- 几何硬约束与风险可行性分离：几何松弛 `g > 0` 不能被任何 ΔC/ΔD 补偿。 -/
def JointFeasible (lb : I → ℝ) (risk : I → ℝ) (g : ℝ) : Prop :=
  FeasibleLower lb risk ∧ g ≤ 0

omit [Fintype I] [DecidableEq I] in
lemma geometry_violation_blocks_feasible {lb risk : I → ℝ} {g : ℝ}
    (hg : 0 < g) : ¬ JointFeasible lb risk g := by
  intro h
  linarith [h.2]

omit [Fintype I] [DecidableEq I] in
/-- 同 cone/Pareto 判据的坐标上界：若 `y` 在所有坐标（含几何松弛）被 `x` 支配，
`x` 可行则 `y` 可行；反之单坐标不满足硬下界时，其他坐标再大也不可行。 -/
lemma one_coordinate_violation_blocks {lb risk : I → ℝ} {i : I}
    (hfail : risk i < lb i) : ¬ FeasibleLower lb risk := by
  intro h
  exact not_le.mpr hfail (h i)

end GeometryPareto

/-! ## UGC-7：容忍带内的四态守卫决策（修正 A838 把「容忍内负点」误标 inconclusive） -/

/-- 守卫裁决：正、非劣（容忍内）、越过容忍的负、或不确定。 -/
inductive GuardState where
  | positive
  | nonInferior
  | negativeBeyond
  | inconclusive
  deriving DecidableEq, Repr

/-- 给定 CI `[lo,hi]` 与预注册容忍 `tau ≥ 0` 的四态裁决。 -/
def guardDecide (lo hi tau : ℝ) : GuardState :=
  if 0 < lo then GuardState.positive
  else if -tau < lo then GuardState.nonInferior
  else if hi < -tau then GuardState.negativeBeyond
  else GuardState.inconclusive

lemma guardDecide_positive (lo hi tau : ℝ)
    (h : guardDecide lo hi tau = GuardState.positive) : 0 < lo := by
  unfold guardDecide at h
  by_cases hpos : 0 < lo
  · exact hpos
  · by_cases hni : -tau < lo <;> by_cases hneg : hi < -tau <;>
      simp [hpos, hni, hneg] at h

lemma guardDecide_nonInferior (lo hi tau : ℝ)
    (h : guardDecide lo hi tau = GuardState.nonInferior) : -tau < lo := by
  unfold guardDecide at h
  by_cases hpos : 0 < lo
  · simp [hpos] at h
  · by_cases hni : -tau < lo
    · exact hni
    · by_cases hneg : hi < -tau <;> simp [hpos, hni, hneg] at h

lemma guardDecide_negativeBeyond (lo hi tau : ℝ)
    (h : guardDecide lo hi tau = GuardState.negativeBeyond) : hi < -tau := by
  unfold guardDecide at h
  by_cases hpos : 0 < lo
  · simp [hpos] at h
  · by_cases hni : -tau < lo
    · simp [hpos, hni] at h
    · by_cases hneg : hi < -tau
      · exact hneg
      · simp [hpos, hni, hneg] at h

lemma guardDecide_inconclusive (lo hi tau : ℝ)
    (h : guardDecide lo hi tau = GuardState.inconclusive) :
    lo ≤ -tau ∧ -tau ≤ hi := by
  unfold guardDecide at h
  by_cases hpos : 0 < lo
  · simp [hpos] at h
  · by_cases hni : -tau < lo
    · simp [hpos, hni] at h
    · by_cases hneg : hi < -tau
      · simp [hpos, hni, hneg] at h
      · exact ⟨le_of_not_gt hni, le_of_not_gt hneg⟩

/-- 容忍内证书：`CI 下界 > -tau` 时不可能判为越过容忍的负结论。 -/
lemma guardDecide_not_negativeBeyond_of_tolerance (lo hi tau : ℝ)
    (h : -tau < lo) : guardDecide lo hi tau ≠ GuardState.negativeBeyond := by
  unfold guardDecide
  by_cases hpos : 0 < lo
  · simp [hpos]
  · simp [hpos, h]

/-- 四态细化了 UGC-5 三态：越过容忍的负必落入旧三态的负；正必落入旧正。 -/
lemma guardDecide_negativeBeyond_implies_threeState_negative {lo hi tau : ℝ}
    (htau : 0 ≤ tau) (h : guardDecide lo hi tau = GuardState.negativeBeyond) :
    decide lo hi tau = ThreeState.negative := by
  have hneg : hi < -tau := guardDecide_negativeBeyond lo hi tau h
  have hni : ¬ -tau < lo := by
    intro hni
    unfold guardDecide at h
    by_cases hpos : 0 < lo
    · simp [hpos] at h
    · simp [hpos, hni] at h
  have hlo : lo ≤ -tau := le_of_not_gt hni
  have hpos : ¬ 0 < lo := by linarith
  unfold decide
  simp [hpos, hneg]

lemma guardDecide_positive_implies_threeState_positive {lo hi tau : ℝ}
    (h : guardDecide lo hi tau = GuardState.positive) :
    decide lo hi tau = ThreeState.positive := by
  have hpos : 0 < lo := guardDecide_positive lo hi tau h
  unfold decide
  simp [hpos]

/-! ## UGC-8：最坏基线 `gamma` 的误差界与同时置信预算 -/

section GammaNoise

variable {B : Type*} [Fintype B] [Nonempty B]

/-- `gamma` 对逐点序单调。 -/
lemma gamma_mono {a c : B → ℝ} (h : ∀ b, a b ≤ c b) : gamma a ≤ gamma c := by
  unfold gamma
  rw [Finset.le_inf'_iff]
  intro b _
  exact (Finset.inf'_le a (Finset.mem_univ b)).trans (h b)

/-- 常数平移：`min_b (f_b + c) = min_b f_b + c`。 -/
lemma gamma_shift (f : B → ℝ) (c : ℝ) :
    gamma (fun b => f b + c) = gamma f + c := by
  apply le_antisymm
  · obtain ⟨b, _, hb⟩ :=
      Finset.exists_mem_eq_inf' (s := Finset.univ) (H := Finset.univ_nonempty) (f := f)
    have hb' : gamma f = f b := hb
    have hle : gamma (fun b => f b + c) ≤ f b + c := by
      unfold gamma
      exact Finset.inf'_le (fun b => f b + c) (Finset.mem_univ b)
    rw [hb']
    exact hle
  · unfold gamma
    rw [Finset.le_inf'_iff]
    intro b _
    have h := Finset.inf'_le f (Finset.mem_univ b)
    linarith

/-- 最坏基线不放大一致误差：逐基线误差 ≤ η ⇒ `|gamma(θhat) - gamma θ| ≤ η`。 -/
lemma abs_gamma_sub_gamma_le_of_abs_error_le (θ ε : B → ℝ) {η : ℝ}
    (h : ∀ b, |ε b| ≤ η) :
    |gamma (fun b => θ b + ε b) - gamma θ| ≤ η := by
  have hlow : gamma θ - η ≤ gamma (fun b => θ b + ε b) := by
    have hpoint : ∀ b, θ b + (-η) ≤ θ b + ε b := by
      intro b
      have := (abs_le.mp (h b)).1
      linarith
    calc
      gamma θ - η = gamma (fun b => θ b + (-η)) := by
        rw [gamma_shift]
        ring
      _ ≤ gamma (fun b => θ b + ε b) := gamma_mono hpoint
  have hhigh : gamma (fun b => θ b + ε b) ≤ gamma θ + η := by
    have hpoint : ∀ b, θ b + ε b ≤ θ b + η := by
      intro b
      have := (abs_le.mp (h b)).2
      linarith
    calc
      gamma (fun b => θ b + ε b) ≤ gamma (fun b => θ b + η) := gamma_mono hpoint
      _ = gamma θ + η := by rw [gamma_shift]
  rw [abs_le]
  constructor <;> linarith

/-- `gamma` 的严格正证书：同时下界 `L_b ≤ θ_b` 且 `min L_b > 0` ⇒ 全部基线 `θ_b > 0`。 -/
lemma gamma_pos_iff (f : B → ℝ) : 0 < gamma f ↔ ∀ b, 0 < f b := by
  unfold gamma
  rw [Finset.lt_inf'_iff]
  simp

lemma gamma_pos_of_simultaneous_lower {L θ : B → ℝ}
    (hL : ∀ b, L b ≤ θ b) (hpos : 0 < gamma L) : 0 < gamma θ := by
  have hmono : gamma L ≤ gamma θ := gamma_mono hL
  linarith

/-- **union-bound 预算证书**：若各基线误差预算 `e_b ≥ 0` 且总和 `≤ α`，
则 `gamma` 的联合误差 ≤ α（配合同时置信事件即得多重比较校正证书）。 -/
lemma abs_gamma_sub_gamma_le_of_budget (θ ε : B → ℝ) (e : B → ℝ) {α : ℝ}
    (he : ∀ b, 0 ≤ e b) (hbudget : ∑ b, e b ≤ α) (h : ∀ b, |ε b| ≤ e b) :
    |gamma (fun b => θ b + ε b) - gamma θ| ≤ α := by
  have hα : ∀ b, |ε b| ≤ α := by
    intro b
    have hb : e b ≤ ∑ b', e b' :=
      Finset.single_le_sum (fun b' _ => he b') (Finset.mem_univ b)
    exact (h b).trans (hb.trans hbudget)
  exact abs_gamma_sub_gamma_le_of_abs_error_le θ ε hα

end GammaNoise

/-! ## UGC-9：CE 风险不标识 `(I, K̄)` 的有限反例 -/

section NonIdentifiability

/-- 二元均匀边缘 `P(Y=0)=P(Y=1)=1/2`。 -/
def pY2 : Fin 2 → ℝ := fun _ => (1 / 2 : ℝ)

/-- 相关联合：`X = Y`，`P(X=Y=0)=P(X=Y=1)=1/2`。 -/
def pCorr2 : Fin 2 × Fin 2 → ℝ :=
  fun z => if z.1 = z.2 then (1 / 2 : ℝ) else 0

/-- 常量源联合：`X ≡ 0`，`Y` 均匀（`I(X;Y)=0`）。 -/
def pConstX2 : Fin 2 × Fin 2 → ℝ :=
  fun z => if z.1 = 0 then (1 / 2 : ℝ) else 0

/-- 无信息读出 `q(y|x)=1/2`。 -/
def qUnif2 : Fin 2 → Fin 2 → ℝ := fun _ _ => (1 / 2 : ℝ)

lemma entropy_pY2 : entropy pY2 = Real.log 2 := by
  unfold entropy pY2
  rw [Fin.sum_univ_two]
  simp [Real.negMulLog]
  ring

lemma pCorr2_eq_diag : pCorr2 = diag (id : Fin 2 → Fin 2) pY2 := by
  funext z
  rcases z with ⟨x, y⟩
  by_cases h : x = y <;> simp [pCorr2, diag, pY2, h]

lemma map_id_pY2 : map (id : Fin 2 → Fin 2) pY2 = pY2 := by
  funext y
  unfold map
  rw [Finset.sum_eq_single y]
  · simp
  · intro b _ hb
    split_ifs with h
    · exact False.elim (hb (by simpa using h))
    · rfl
  · simp

lemma mutualInformation_pCorr2 : mutualInformation pCorr2 = Real.log 2 := by
  rw [pCorr2_eq_diag,
    mutualInformation_eq_entropy_of_deterministic (g := id) (p := pY2), map_id_pY2, entropy_pY2]

lemma margX_pConstX2 : marginalX pConstX2 = fun c : Fin 2 => if c = 0 then 1 else 0 := by
  funext c
  fin_cases c <;> norm_num [marginalX, pConstX2, Fin.sum_univ_two]

lemma margY_pConstX2 : marginalY pConstX2 = pY2 := by
  funext y
  fin_cases y <;> norm_num [marginalY, pConstX2, pY2, Fin.sum_univ_two]

lemma entropy_margX_pConstX2 : entropy (marginalX pConstX2) = 0 := by
  rw [margX_pConstX2]
  unfold entropy
  rw [Fin.sum_univ_two]
  norm_num [Real.negMulLog]

lemma entropy_pConstX2 : entropy pConstX2 = Real.log 2 := by
  unfold entropy
  rw [← Finset.univ_product_univ (α := Fin 2) (β := Fin 2), Finset.sum_product]
  simp [pConstX2, Real.negMulLog]

lemma mutualInformation_pConstX2 : mutualInformation pConstX2 = 0 := by
  unfold mutualInformation
  rw [entropy_margX_pConstX2, margY_pConstX2, entropy_pConstX2, entropy_pY2]
  ring

lemma margY_pCorr2 : marginalY pCorr2 = pY2 := by
  funext y
  fin_cases y <;> norm_num [marginalY, pCorr2, pY2, Fin.sum_univ_two]

lemma crossEntropy_const_half (p : Fin 2 × Fin 2 → ℝ) :
    CrossModalGeneration.crossEntropy p qUnif2 = (∑ z, p z) * Real.log 2 := by
  unfold CrossModalGeneration.crossEntropy
  have hlog : -Real.log (1 / 2 : ℝ) = Real.log 2 := by
    rw [one_div, Real.log_inv]
    ring
  calc
    ∑ z, p z * (-Real.log (qUnif2 z.1 z.2))
        = ∑ z, p z * Real.log 2 := by
          refine Finset.sum_congr rfl ?_
          intro z _
          rw [show qUnif2 z.1 z.2 = (1 / 2 : ℝ) by rfl, hlog]
    _ = (∑ z, p z) * Real.log 2 := by rw [Finset.sum_mul]

lemma sum_pCorr2 : ∑ z, pCorr2 z = 1 := by
  rw [← Finset.univ_product_univ (α := Fin 2) (β := Fin 2), Finset.sum_product]
  norm_num [pCorr2, Fin.sum_univ_two]

lemma sum_pConstX2 : ∑ z, pConstX2 z = 1 := by
  rw [← Finset.univ_product_univ (α := Fin 2) (β := Fin 2), Finset.sum_product]
  norm_num [pConstX2, Fin.sum_univ_two]

lemma nonneg_pCorr2 : ∀ z, 0 ≤ pCorr2 z := by
  intro z
  unfold pCorr2
  split_ifs <;> norm_num

lemma nonneg_pConstX2 : ∀ z, 0 ≤ pConstX2 z := by
  intro z
  unfold pConstX2
  split_ifs <;> norm_num

lemma crossEntropy_pCorr2_qUnif2 :
    CrossModalGeneration.crossEntropy pCorr2 qUnif2 = Real.log 2 := by
  rw [crossEntropy_const_half, sum_pCorr2, one_mul]

lemma crossEntropy_pConstX2_qUnif2 :
    CrossModalGeneration.crossEntropy pConstX2 qUnif2 = Real.log 2 := by
  rw [crossEntropy_const_half, sum_pConstX2, one_mul]

/-- **UGC-9（CE 不标识 I/K̄）**：存在两个具有相同 `Y` 边缘、相同读出风险、
但互信息不同的有限联合分布；由 UGC-1 同一风险对应的 `K̄` 也不同。
因此仅凭 CE 端点表无法分离 `ΔI` 与 `ΔK̄`。 -/
theorem crossEntropy_does_not_identify_mi_kbar :
    ∃ (p₁ p₂ : Fin 2 × Fin 2 → ℝ) (q : Fin 2 → Fin 2 → ℝ),
      (∀ z, 0 ≤ p₁ z) ∧ (∀ z, 0 ≤ p₂ z) ∧
      (∑ z, p₁ z = 1) ∧ (∑ z, p₂ z = 1) ∧
      marginalY p₁ = marginalY p₂ ∧
      CrossModalGeneration.crossEntropy p₁ q =
        CrossModalGeneration.crossEntropy p₂ q ∧
      mutualInformation p₁ ≠ mutualInformation p₂ := by
  refine ⟨pCorr2, pConstX2, qUnif2, nonneg_pCorr2, nonneg_pConstX2,
    sum_pCorr2, sum_pConstX2, ?_, ?_, ?_⟩
  · rw [margY_pCorr2, margY_pConstX2]
  · rw [crossEntropy_pCorr2_qUnif2, crossEntropy_pConstX2_qUnif2]
  · rw [mutualInformation_pCorr2, mutualInformation_pConstX2]
    exact ne_of_gt (Real.log_pos (by norm_num : (1 : ℝ) < 2))

end NonIdentifiability

/-! ## UGC-10：多能力联合可行性与加权和的不可补偿性 -/

section MultiCapability

variable {K : Type*} [Fintype K] [DecidableEq K]

/-- 多能力/多守卫联合判据：全部能力 `c_k ≥ δ_k` 且全部守卫 `g_k ≥ -τ_k`。 -/
def jointPass (δ τ c g : K → ℝ) : Prop :=
  (∀ k, δ k ≤ c k) ∧ (∀ k, -(τ k) ≤ g k)

omit [Fintype K] [DecidableEq K] in
/-- 联合判据对逐坐标改进向上封闭（Pareto 改进保持通过）。 -/
lemma jointPass_mono {δ τ cA gA cB gB : K → ℝ}
    (hc : ∀ k, cA k ≤ cB k) (hg : ∀ k, gA k ≤ gB k)
    (hpass : jointPass δ τ cA gA) : jointPass δ τ cB gB := by
  refine ⟨fun k => (hpass.1 k).trans (hc k), fun k => (hpass.2 k).trans (hg k)⟩

omit [Fintype K] [DecidableEq K] in
/-- 任一能力失败不能被其他能力的正增益补偿（联合判据无补偿性）。 -/
lemma jointPass_fails_of_capability_fail {δ τ c g : K → ℝ} {k0 : K}
    (hfail : c k0 < δ k0) : ¬ jointPass δ τ c g := by
  intro h
  exact not_le.mpr hfail (h.1 k0)

omit [Fintype K] [DecidableEq K] in
/-- 任一守卫越过容忍不能被其他守卫/能力补偿。 -/
lemma jointPass_fails_of_guard_fail {δ τ c g : K → ℝ} {k0 : K}
    (hfail : g k0 < -(τ k0)) : ¬ jointPass δ τ c g := by
  intro h
  exact not_le.mpr hfail (h.2 k0)

/-- **加权标量分数可掩盖失败（UGC-10 反例）**：两个能力坐标下，
非负权重加权和为正但联合判据失败；故不能用平均/加权总分替代逐能力联合门。 -/
lemma weighted_sum_can_mask_joint_failure :
    ∃ (c g w : Fin 2 → ℝ),
      (∀ k, 0 ≤ w k) ∧
      0 < ∑ k, w k * c k ∧
      ¬ jointPass (fun _ : Fin 2 => (0 : ℝ)) (fun _ : Fin 2 => (0 : ℝ)) c g := by
  refine ⟨fun k => if k = 0 then (1 : ℝ) else -1,
    fun _ => 0, fun k => if k = 0 then (2 : ℝ) else 1, ?_, ?_, ?_⟩
  · intro k
    fin_cases k <;> norm_num
  · norm_num [Fin.sum_univ_two]
  · intro h
    have hfail : (fun k : Fin 2 => if k = 0 then (1 : ℝ) else -1) 1 <
        (fun _ : Fin 2 => (0 : ℝ)) 1 := by norm_num
    exact jointPass_fails_of_capability_fail hfail h

end MultiCapability

end

end CapabilityGuard
