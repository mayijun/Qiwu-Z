import Mathlib
import LeanMath.InfoTheory.DataProcessing
import LeanMath.Encoder.CounterfactualSourceRanking
import LeanMath.Decoder.ImageConditionalFlow

/-! # 跨模态生成作为训练信号的有限代数核心（DEV，未实现）

对应 `math/dev.md` §3.19。只覆盖有限字母表/有限维代数：

* **M1** 生成交叉熵 = `H(y) - I(c;y) + ∑_c p(c)·KL(p(·|c)‖q(·|c))`；
  推论 `H(y) - L(q) ≤ I(c;y)`（配对损失差值作为互信息证书的方向）。
* **M2** 配对−置换差的分解 `Δ = I(c;y) + KL_shuf - KL_own`。
* **M3** 配对目标地板 = 条件方差；最优预测器是条件均值而非单个样本，
  地板项与预测器无关。
* **M4** 多采样均值分解把方差项与对齐方向解耦；任意 `λ>0` 的方差惩罚
  使非零方差严格变差（塌缩为确定性映射）。
* **M5** 与源无关的生成器在反事实项上恒有 `≥ log 2`。
* **M6** 满足间隔且 `L_gen ≤ H - I` 的解严格优于任意退化解。
* **M8** 常数目标上"不用源"即可取到零损失，故目标侧非退化前提不可省。

前提（未在语句中隐藏，逐条标注）：源边缘严格正 `0 < ∑_y p(c,y)`、
模型 `q` 是同一条件下的分布、目标侧 stop-grad 且非退化。

**不覆盖**：真实图像/文本分布、学习到的解码器与 EMA、Flow 离散误差、
token 级变长 Z、reader/target-query、GPU kernel、B=1 梯度、优化器更新、
非 Z bypass 的实际存在性（`I(c;y) ≤ I((c,u);y)` 由 DPI 单独成立，不在此文件）、
训练稳定性或任何收益。
-/

open scoped BigOperators

open Shannon

namespace CrossModalGeneration

noncomputable section

variable {C Y : Type*} [Fintype C] [Fintype Y] [DecidableEq C] [DecidableEq Y]

/-! ## 定义 -/

/-- 以模型 `q(y|c)` 对联合分布 `p(c,y)` 评分的交叉熵（自然对数）。 -/
def crossEntropy (p : C × Y → ℝ) (q : C → Y → ℝ) : ℝ :=
  ∑ z, p z * (-Real.log (q z.1 z.2))

/-- 条件分布 `p(y|c)`；源边缘为 0 时约定为 0（与 `condDistYX` 一致）。 -/
def condGiven (p : C × Y → ℝ) (c : C) : Y → ℝ :=
  fun y =>
    let pc := ∑ y', p (c, y')
    if pc = 0 then 0 else p (c, y) / pc

/-- 有限 KL 散度（自然对数）。 -/
def klDiv (r s : Y → ℝ) : ℝ :=
  ∑ y, r y * (Real.log (r y) - Real.log (s y))

/-- 交换联合分布的两个坐标；用于复用 `condEntropyYX` / `condDistYX`。 -/
def transposed (p : C × Y → ℝ) : Y × C → ℝ := fun z => p (z.2, z.1)

/-- 置换源臂的理想损失：源与目标独立，模型仍在给定（错配）源下评分。 -/
def crossEntropyProduct (p : C × Y → ℝ) (q : C → Y → ℝ) : ℝ :=
  ∑ c, ∑ y, marginalX p c * marginalY p y * (-Real.log (q c y))

/-- 有限维平方欧氏距离。 -/
def sqDist {d : ℕ} (a b : Fin d → ℝ) : ℝ := ∑ i, (a i - b i) ^ 2

/-- 有限样本族的算术中心。 -/
def centroid {K d : ℕ} (s : Fin K → Fin d → ℝ) : Fin d → ℝ :=
  fun i => (K : ℝ)⁻¹ * ∑ k, s k i

/-! ## 基础事实 -/

/-- `∑ r log r = -H(r)`。 -/
lemma sum_mul_log_eq_neg_entropy (r : Y → ℝ) :
    ∑ y, r y * Real.log (r y) = -entropy r := by
  unfold entropy
  rw [← Finset.sum_neg_distrib]
  exact Finset.sum_congr rfl (fun y _ => by
    rw [Real.negMulLog]
    ring)

/-- `H(r) + KL(r‖s) = ∑ r·(-log s)`。无分布假设。 -/
lemma entropy_add_klDiv (r s : Y → ℝ) :
    entropy r + klDiv r s = ∑ y, r y * (-Real.log (s y)) := by
  unfold entropy klDiv
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun y _ => by
    rw [Real.negMulLog]
    ring)

lemma marginalX_transposed (p : C × Y → ℝ) :
    marginalX (transposed p) = marginalY p := rfl

lemma marginalY_transposed (p : C × Y → ℝ) :
    marginalY (transposed p) = marginalX p := rfl

/-- 交换坐标不改变联合熵。 -/
lemma entropy_transposed (p : C × Y → ℝ) :
    entropy (transposed p) = entropy p := by
  unfold entropy transposed
  conv_lhs => rw [← Finset.univ_product_univ (α := Y) (β := C)]
  conv_rhs => rw [← Finset.univ_product_univ (α := C) (β := Y)]
  rw [Finset.sum_product, Finset.sum_product, Finset.sum_comm]

/-- `H(y|c)` 与交换后的 `condEntropyYX` 相同。 -/
lemma condEntropy_eq_condEntropyYX_transposed (p : C × Y → ℝ) :
    condEntropy p = condEntropyYX (transposed p) := by
  unfold condEntropy condEntropyYX
  rw [entropy_transposed]
  rfl

lemma condGiven_eq_condDistYX (p : C × Y → ℝ) (c : C) :
    condGiven p c = condDistYX (transposed p) c := rfl

/-- 条件熵按源边缘加权分解：`H(y|c) = ∑_c p(c)·H(p(·|c))`。 -/
lemma condEntropy_eq_sum_cond (p : C × Y → ℝ) (hp0 : ∀ z, 0 ≤ p z) :
    condEntropy p = ∑ c, marginalX p c * entropy (condGiven p c) := by
  rw [condEntropy_eq_condEntropyYX_transposed]
  rw [condEntropyYX_eq_sum (transposed p) (fun z => hp0 (z.2, z.1))]
  refine Finset.sum_congr rfl ?_
  intro c _
  rw [marginalY_transposed, condGiven_eq_condDistYX]

/-- 逐点还原：`p(c)·p(y|c) = p(c,y)`。 -/
lemma marginalX_mul_condGiven (p : C × Y → ℝ) (hp0 : ∀ z, 0 ≤ p z) (c : C) (y : Y) :
    marginalX p c * condGiven p c y = p (c, y) := by
  by_cases hc : (∑ y', p (c, y')) = 0
  · have hzero : p (c, y) = 0 := by
      have hall := (Finset.sum_eq_zero_iff_of_nonneg (fun y' (_ : y' ∈ Finset.univ) =>
        hp0 (c, y'))).mp hc
      exact hall y (Finset.mem_univ y)
    simp [condGiven, marginalX, hc, hzero]
  · dsimp only [condGiven]
    rw [if_neg hc]
    simp only [marginalX]
    field_simp

/-- 源边缘非零时条件分布的显式商式。 -/
lemma condGiven_eq_div (p : C × Y → ℝ) (c : C) (y : Y)
    (h : (∑ y', p (c, y')) ≠ 0) :
    condGiven p c y = p (c, y) / ∑ y', p (c, y') := by
  dsimp only [condGiven]
  rw [if_neg h]

/-- 条件分布分量非负。 -/
lemma condGiven_nonneg (p : C × Y → ℝ) (hp0 : ∀ z, 0 ≤ p z) (c : C) (y : Y) :
    0 ≤ condGiven p c y := by
  have hsum_nonneg : 0 ≤ ∑ y', p (c, y') :=
    Finset.sum_nonneg (fun y' (_ : y' ∈ Finset.univ) => hp0 (c, y'))
  by_cases hc : (∑ y', p (c, y')) = 0
  · simp [condGiven, hc]
  · rw [condGiven_eq_div p c y hc]
    exact div_nonneg (hp0 (c, y)) (le_of_lt (lt_of_le_of_ne hsum_nonneg (Ne.symm hc)))

/-- 源边缘为正时，条件分布是概率分布。 -/
lemma condGiven_sum_one (p : C × Y → ℝ) (hp0 : ∀ z, 0 ≤ p z) (c : C)
    (hpos : 0 < marginalX p c) :
    ∑ y, condGiven p c y = 1 := by
  have hne : marginalX p c ≠ 0 := ne_of_gt hpos
  have hmul : marginalX p c * ∑ y, condGiven p c y = marginalX p c := by
    rw [Finset.mul_sum]
    calc
      ∑ y, marginalX p c * condGiven p c y = ∑ y, p (c, y) :=
        Finset.sum_congr rfl (fun y _ => marginalX_mul_condGiven p hp0 c y)
      _ = marginalX p c := by simp [marginalX]
  exact mul_left_cancel₀ hne (by simpa using hmul)

/-- 有限 Gibbs 不等式。 -/
lemma klDiv_nonneg (r s : Y → ℝ) (hr0 : ∀ y, 0 ≤ r y) (hr1 : ∑ y, r y = 1)
    (hs : ∀ y, 0 < s y) (hs1 : ∑ y, s y = 1) :
    0 ≤ klDiv r s := by
  have hterm : ∀ y, r y - s y ≤ r y * (Real.log (r y) - Real.log (s y)) := by
    intro y
    by_cases hy : r y = 0
    · simp only [hy, zero_mul, zero_sub]
      linarith [hs y]
    · have hrpos : 0 < r y := lt_of_le_of_ne (hr0 y) (Ne.symm hy)
      have h1 : Real.log (s y / r y) ≤ s y / r y - 1 :=
        Real.log_le_sub_one_of_pos (div_pos (hs y) hrpos)
      rw [Real.log_div (ne_of_gt (hs y)) (ne_of_gt hrpos)] at h1
      have h2 : 1 - s y / r y ≤ Real.log (r y) - Real.log (s y) := by linarith
      have h3 : r y * (1 - s y / r y) = r y - s y := by
        field_simp
      have h4 := mul_le_mul_of_nonneg_left h2 (le_of_lt hrpos)
      rw [h3] at h4
      exact h4
  have hsum := Finset.sum_le_sum (fun y (_ : y ∈ Finset.univ) => hterm y)
  rw [Finset.sum_sub_distrib, hr1, hs1] at hsum
  unfold klDiv
  linarith

/-- 源边缘求和为 1。 -/
lemma marginalX_sum_one (p : C × Y → ℝ) (hsum : ∑ z, p z = 1) :
    ∑ c, marginalX p c = 1 := by
  have h : ∑ c, ∑ y, p (c, y) = 1 := by
    rw [← Finset.sum_product]
    simpa [Finset.univ_product_univ] using hsum
  simpa [marginalX] using h

/-! ## M1：生成损失的先验分解 -/

/-- **M1**：`L(q) = H(y|c) + ∑_c p(c)·KL(p(·|c)‖q(·|c))`。 -/
theorem crossEntropy_eq_condEntropy_add_kl (p : C × Y → ℝ) (q : C → Y → ℝ)
    (hp0 : ∀ z, 0 ≤ p z) :
    crossEntropy p q
      = condEntropy p + ∑ c, marginalX p c * klDiv (condGiven p c) (q c) := by
  have hT : crossEntropy p q = ∑ c, ∑ y, p (c, y) * (-Real.log (q c y)) := by
    unfold crossEntropy
    rw [← Finset.univ_product_univ (α := C) (β := Y), Finset.sum_product]
  have hstep : ∀ c : C,
      marginalX p c * (entropy (condGiven p c) + klDiv (condGiven p c) (q c))
        = ∑ y, p (c, y) * (-Real.log (q c y)) := by
    intro c
    rw [entropy_add_klDiv, Finset.mul_sum]
    exact Finset.sum_congr rfl (fun y _ => by
      rw [← mul_assoc, marginalX_mul_condGiven p hp0 c y])
  rw [hT, condEntropy_eq_sum_cond p hp0, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun c _ => by
    rw [← mul_add]
    exact (hstep c).symm)

/-- **M1（展开形式）**：`L(q) = H(y) - I(c;y) + ∑_c p(c)·KL(p(·|c)‖q(·|c))`。 -/
theorem crossEntropy_decomp (p : C × Y → ℝ) (q : C → Y → ℝ)
    (hp0 : ∀ z, 0 ≤ p z) :
    crossEntropy p q
      = entropy (marginalY p) - mutualInformation p
        + ∑ c, marginalX p c * klDiv (condGiven p c) (q c) := by
  rw [crossEntropy_eq_condEntropy_add_kl p q hp0,
    mutualInformation_eq_entropy_marginalY_sub_condEntropy]
  ring

/-- **M2a（证书方向）**：`H(y) - L(q) ≤ I(c;y)`。

前提：`q` 在每个条件上是概率分布，且源边缘严格正。 -/
theorem mutualInformation_ge_entropy_sub_crossEntropy
    (p : C × Y → ℝ) (q : C → Y → ℝ) (hp0 : ∀ z, 0 ≤ p z)
    (hsum : ∑ z, p z = 1) (hq : ∀ c y, 0 < q c y)
    (hq1 : ∀ c, ∑ y, q c y = 1) (hpX : ∀ c, 0 < marginalX p c) :
    entropy (marginalY p) - crossEntropy p q ≤ mutualInformation p := by
  rw [crossEntropy_decomp p q hp0]
  have hkl : ∀ c, 0 ≤ marginalX p c * klDiv (condGiven p c) (q c) := by
    intro c
    have hcond0 : 0 ≤ marginalX p c := le_of_lt (hpX c)
    refine mul_nonneg hcond0 ?_
    exact klDiv_nonneg (condGiven p c) (q c)
      (fun y => condGiven_nonneg p hp0 c y)
      (condGiven_sum_one p hp0 c (hpX c)) (hq c) (hq1 c)
  have hsum_kl : 0 ≤ ∑ c, marginalX p c * klDiv (condGiven p c) (q c) :=
    Finset.sum_nonneg (fun c (_ : c ∈ Finset.univ) => hkl c)
  linarith

/-! ## M2：配对−置换差 -/

/-- **M2 上半支**：置换源臂的损失 `= H(y) + ∑_c p(c)·KL(p(y)‖q(·|c))`。 -/
theorem crossEntropyProduct_eq (p : C × Y → ℝ) (q : C → Y → ℝ)
    (hsum : ∑ z, p z = 1) :
    crossEntropyProduct p q
      = entropy (marginalY p)
        + ∑ c, marginalX p c * klDiv (marginalY p) (q c) := by
  have hsumX : ∑ c, marginalX p c = 1 := marginalX_sum_one p hsum
  have hinner : ∀ c : C,
      marginalX p c * (entropy (marginalY p) + klDiv (marginalY p) (q c))
        = ∑ y, marginalX p c * marginalY p y * (-Real.log (q c y)) := by
    intro c
    rw [entropy_add_klDiv, Finset.mul_sum]
    exact Finset.sum_congr rfl (fun y _ => by ring)
  have hsplit : ∀ c : C,
      marginalX p c * (entropy (marginalY p) + klDiv (marginalY p) (q c))
        = marginalX p c * entropy (marginalY p)
          + marginalX p c * klDiv (marginalY p) (q c) := fun c => mul_add _ _ _
  calc
    crossEntropyProduct p q
        = ∑ c, ∑ y, marginalX p c * marginalY p y * (-Real.log (q c y)) := rfl
    _ = ∑ c, marginalX p c
          * (entropy (marginalY p) + klDiv (marginalY p) (q c)) := by
      exact Finset.sum_congr rfl (fun c _ => (hinner c).symm)
    _ = ∑ c, (marginalX p c * entropy (marginalY p)
          + marginalX p c * klDiv (marginalY p) (q c)) :=
      Finset.sum_congr rfl (fun c _ => hsplit c)
    _ = (∑ c, marginalX p c) * entropy (marginalY p)
          + ∑ c, marginalX p c * klDiv (marginalY p) (q c) := by
      rw [Finset.sum_add_distrib, Finset.sum_mul]
    _ = entropy (marginalY p)
          + ∑ c, marginalX p c * klDiv (marginalY p) (q c) := by
      rw [hsumX, one_mul]

/-- **M2**：`Δ = ΔL = I(c;y) + KL_shuf - KL_own`。 -/
theorem pairedGap_decomp (p : C × Y → ℝ) (q : C → Y → ℝ)
    (hp0 : ∀ z, 0 ≤ p z) (hsum : ∑ z, p z = 1) :
    crossEntropyProduct p q - crossEntropy p q
      = mutualInformation p
        + (∑ c, marginalX p c * klDiv (marginalY p) (q c))
        - (∑ c, marginalX p c * klDiv (condGiven p c) (q c)) := by
  rw [crossEntropyProduct_eq p q hsum, crossEntropy_decomp p q hp0]
  ring

/-! ## M3：配对目标地板与条件均值最优 -/

/-- 标量中心分解：`∑(x-a)² = ∑(x-μ)² + K(μ-a)²`，`μ = K⁻¹∑x`。 -/
theorem scalar_centroid_decomp {K : ℕ} (x : Fin K → ℝ) (hK : 0 < K) (a : ℝ) :
    ∑ k, (x k - a) ^ 2
      = ∑ k, (x k - (K : ℝ)⁻¹ * ∑ j, x j) ^ 2
        + (K : ℝ) * ((K : ℝ)⁻¹ * ∑ j, x j - a) ^ 2 := by
  let μ : ℝ := (K : ℝ)⁻¹ * ∑ j, x j
  have hKne : (K : ℝ) ≠ 0 := by exact_mod_cast hK.ne'
  have hμ : μ * (K : ℝ) = ∑ j, x j := by
    dsimp only [μ]
    field_simp
  have hKμ : (K : ℝ) * μ = ∑ j, x j := by
    rw [mul_comm]; exact hμ
  have hcross : ∑ k, (x k - μ) = 0 := by
    rw [Finset.sum_sub_distrib]
    have hconst : ∑ k : Fin K, μ = (K : ℝ) * μ := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hconst]
    linarith
  have hmiddle : ∑ k, 2 * (x k - μ) * (μ - a)
      = 2 * (μ - a) * ∑ k, (x k - μ) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun k _ => by ring)
  have hconst' : ∑ k : Fin K, (μ - a) ^ 2 = (K : ℝ) * (μ - a) ^ 2 := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  calc
    ∑ k, (x k - a) ^ 2
        = ∑ k, ((x k - μ) ^ 2 + 2 * (x k - μ) * (μ - a) + (μ - a) ^ 2) :=
      Finset.sum_congr rfl (fun k _ => by ring)
    _ = (∑ k, (x k - μ) ^ 2) + (∑ k, 2 * (x k - μ) * (μ - a))
          + (∑ k, (μ - a) ^ 2) := by
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
    _ = (∑ k, (x k - μ) ^ 2) + 2 * (μ - a) * (∑ k, (x k - μ))
          + (K : ℝ) * (μ - a) ^ 2 := by
      rw [hmiddle, hconst']
    _ = ∑ k, (x k - μ) ^ 2 + (K : ℝ) * (μ - a) ^ 2 := by
      rw [hcross]; ring
    _ = ∑ k, (x k - (K : ℝ)⁻¹ * ∑ j, x j) ^ 2
          + (K : ℝ) * ((K : ℝ)⁻¹ * ∑ j, x j - a) ^ 2 := by
      dsimp only [μ]

/-- **M3**：向量形式。第一项是样本离散度（`K·trΣ`），第二项才是对齐项。 -/
theorem sqDist_centroid_decomp {K d : ℕ} (s : Fin K → Fin d → ℝ) (hK : 0 < K)
    (v : Fin d → ℝ) :
    ∑ k, sqDist (s k) v
      = ∑ k, sqDist (s k) (centroid s) + (K : ℝ) * sqDist (centroid s) v := by
  have hcoord : ∀ i : Fin d,
      ∑ k, (s k i - v i) ^ 2
        = ∑ k, (s k i - centroid s i) ^ 2
          + (K : ℝ) * (centroid s i - v i) ^ 2 :=
    fun i => scalar_centroid_decomp (fun k => s k i) hK (v i)
  have hL : ∑ k, ∑ i, (s k i - v i) ^ 2 = ∑ i, ∑ k, (s k i - v i) ^ 2 :=
    Finset.sum_comm
  have hR : ∑ k, ∑ i, (s k i - centroid s i) ^ 2
      = ∑ i, ∑ k, (s k i - centroid s i) ^ 2 := Finset.sum_comm
  simp only [sqDist]
  rw [hL, hR, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun i _ => hcoord i)

/-- **M3 推论**：中心的平方误差不超过任何其他预测器；地板项与 `v` 无关。 -/
theorem centroid_minimizes {K d : ℕ} (s : Fin K → Fin d → ℝ) (hK : 0 < K)
    (v : Fin d → ℝ) :
    ∑ k, sqDist (s k) (centroid s) ≤ ∑ k, sqDist (s k) v := by
  rw [sqDist_centroid_decomp s hK v]
  have hnonneg : 0 ≤ (K : ℝ) * sqDist (centroid s) v := by
    refine mul_nonneg (by positivity) ?_
    exact Finset.sum_nonneg (fun i (_ : i ∈ Finset.univ) => sq_nonneg _)
  linarith

/-! ## M4：方差惩罚导致塌缩 -/

/-- 非负方差且存在正分量时，`∑σ² + λ∑σ > 0`（`λ>0`）。 -/
theorem variancePenalty_pos_of_nonzero {d : ℕ} (σ : Fin d → ℝ) (hσ : ∀ i, 0 ≤ σ i)
    (lam : ℝ) (hlam : 0 < lam) (h : ∃ i, 0 < σ i) :
    0 < (∑ i, σ i ^ 2) + lam * ∑ i, σ i := by
  obtain ⟨i, hi⟩ := h
  have hsingle : σ i ^ 2 ≤ ∑ j, σ j ^ 2 :=
    Finset.single_le_sum (fun j (_ : j ∈ Finset.univ) => sq_nonneg (σ j)) (Finset.mem_univ i)
  have hsq : 0 < ∑ j, σ j ^ 2 :=
    lt_of_lt_of_le (by simpa using sq_pos_of_pos hi) hsingle
  have hsingle2 : σ i ≤ ∑ j, σ j :=
    Finset.single_le_sum (fun j (_ : j ∈ Finset.univ) => hσ j) (Finset.mem_univ i)
  have hsum : 0 < ∑ j, σ j := lt_of_lt_of_le hi hsingle2
  have hw : 0 < lam * ∑ j, σ j := mul_pos hlam hsum
  linarith

/-- **M4**：`lam>0` 时惩罚的零集恰为零方差，即唯一极小在确定性映射。 -/
theorem variancePenalty_eq_zero_iff {d : ℕ} (σ : Fin d → ℝ) (hσ : ∀ i, 0 ≤ σ i)
    (lam : ℝ) (hlam : 0 < lam) :
    (∑ i, σ i ^ 2) + lam * ∑ i, σ i = 0 ↔ ∀ i, σ i = 0 := by
  constructor
  · intro hzero i
    by_contra hne
    have hpos : 0 < σ i := lt_of_le_of_ne (hσ i) (Ne.symm hne)
    have hstrict := variancePenalty_pos_of_nonzero σ hσ lam hlam ⟨i, hpos⟩
    linarith
  · intro hall
    simp [hall]

/-! ## M5 / M6：反事实项排除退化解 -/

/-- **M5**：own 与 other 得分相同时（与源无关），反事实损失 `≥ log 2`。 -/
theorem cf_loss_at_equal_scores (m a : ℝ) (hm : 0 ≤ m) :
    Real.log 2 ≤ CounterfactualSourceRanking.rankingLoss m a a := by
  have hviol : CounterfactualSourceRanking.violation m a a = m := by
    unfold CounterfactualSourceRanking.violation
    ring
  unfold CounterfactualSourceRanking.rankingLoss CounterfactualSourceRanking.softplus
  rw [hviol]
  have hexp : (1 : ℝ) ≤ Real.exp m := Real.one_le_exp hm
  have hle : (2 : ℝ) ≤ 1 + Real.exp m := by linarith
  exact Real.log_le_log (by norm_num) hle

/-- **M5 严格版**：`m>0` 时退化解的反事实损失严格大于 `log 2`。 -/
theorem cf_loss_at_equal_scores_gt_log_two (m a : ℝ) (hm : 0 < m) :
    Real.log 2 < CounterfactualSourceRanking.rankingLoss m a a := by
  have hviol : CounterfactualSourceRanking.violation m a a = m := by
    unfold CounterfactualSourceRanking.violation
    ring
  unfold CounterfactualSourceRanking.rankingLoss CounterfactualSourceRanking.softplus
  rw [hviol]
  have hexp : (1 : ℝ) < Real.exp m := Real.one_lt_exp_iff.mpr hm
  have hlt : (2 : ℝ) < 1 + Real.exp m := by linarith
  exact Real.log_lt_log (by norm_num) hlt

/-- **M6**：满足间隔且 `L_gen ≤ H - I` 的解严格优于任意退化解。 -/
theorem margin_solution_beats_degenerate (H I Lgen cf m lam : ℝ) (hI : 0 < I)
    (hlam : 0 < lam) (hm : 0 < m) (hgen : Lgen ≤ H - I) (hcf : cf ≤ Real.log 2) :
    Lgen + lam * cf < H + lam * CounterfactualSourceRanking.rankingLoss m 0 0 := by
  have hdegen := cf_loss_at_equal_scores_gt_log_two m 0 hm
  have hgen' : Lgen < H := by linarith
  have hstep : cf < CounterfactualSourceRanking.rankingLoss m 0 0 := by linarith
  have hcf' : lam * cf < lam * CounterfactualSourceRanking.rankingLoss m 0 0 :=
    mul_lt_mul_of_pos_left hstep hlam
  linarith

/-! ## M8：目标侧非退化前提不可省 -/

/-- **M8**：常数目标上"不看源"即可取到零损失，故零损失不证明源被使用。 -/
theorem constantTarget_zeroLoss_witness {d : ℕ} (z0 : Fin d → ℝ) :
    ∑ i, (z0 i - z0 i) ^ 2 = 0 := by
  simp

end

end CrossModalGeneration
