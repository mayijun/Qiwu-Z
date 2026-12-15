import Mathlib

/-! # Caption 多词监督：软目标、梯度均值与目标熵

对应 `math/dev.md` §2.2.83。C317/C319 阴性后，单字 gold 的每样本语义信号太稀
（161 个观测类、800 个样本、每类约 5 个有效样本）。多词监督把同句所有词表词
\(P\) 作为正例，目标为 \(P\) 上的均匀分布 \(t\)。本文件验证三条有限事实：

1. **目标 = one-hot 均值**：\(t_j=\frac1{|P|}\sum_{y\in P}\mathbf 1[y=j]\)；
   \(|P|=1\) 时退化为单字 one-hot，即 C315 的 CE。
2. **梯度 = 单字梯度均值**：\(p_j-t_j=\frac1{|P|}\sum_{y\in P}(p_j-\mathbf 1[y=j])\)；
   多词梯度是句内各词单字梯度的算术平均。
3. **目标熵 = log |P|**：均匀目标的熵为 \(\log|P|\)，严格大于单字目标的 0
   （\(|P|>1\)），即目标更平滑、共模先验被稀释；
4. **交叉熵地板**：任意严格正 softmax 概率的均匀正词 CE ≥ log|P|，
   不同词数行的 CE 绝对值不可直接比较（M4）。

不验证：真实 caption 词是否视觉可见、图像侧可解性、softmax/CE 最优性、
word-marginal 的实际最大份额、优化收敛、梯度方差、top-1 提升或
instance/token/decoder 对齐。
-/

namespace MultiPositiveConcept

open Finset

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- 多词目标：`P` 上的均匀分布，`P` 外为 0。 -/
noncomputable def multiTarget (P : Finset ι) (j : ι) : ℝ :=
  if j ∈ P then ((P.card : ℝ))⁻¹ else 0

omit [Fintype ι] in
/-- M1：多词目标是句内 one-hot 的算术平均。 -/
theorem multiTarget_eq_mean_indicator (P : Finset ι) (j : ι) :
    multiTarget P j =
      ((P.card : ℝ))⁻¹ * ∑ y ∈ P, (if y = j then (1 : ℝ) else 0) := by
  unfold multiTarget
  by_cases hj : j ∈ P
  · rw [if_pos hj]
    have hsum : (∑ y ∈ P, (if y = j then (1 : ℝ) else 0)) = 1 := by
      rw [Finset.sum_eq_single j]
      · simp
      · intro b _ hbj
        simp [hbj]
      · intro hjnot
        exact absurd hj hjnot
    rw [hsum, mul_one]
  · rw [if_neg hj]
    have hsum : (∑ y ∈ P, (if y = j then (1 : ℝ) else 0)) = 0 := by
      apply Finset.sum_eq_zero
      intro y hy
      have hyj : y ≠ j := fun h => hj (h ▸ hy)
      simp [hyj]
    rw [hsum, mul_zero]

omit [Fintype ι] in
/-- M2：多词软目标梯度是句内单字梯度的算术平均。 -/
theorem multiGrad_eq_mean_single (p : ι → ℝ) (P : Finset ι) (hP : P.Nonempty)
    (j : ι) :
    p j - multiTarget P j =
      ((P.card : ℝ))⁻¹ *
        ∑ y ∈ P, (p j - (if y = j then (1 : ℝ) else 0)) := by
  have hk : (P.card : ℝ) ≠ 0 := by
    exact_mod_cast (Finset.card_ne_zero.mpr hP)
  by_cases hj : j ∈ P
  · have hsum : (∑ y ∈ P, (if y = j then (1 : ℝ) else 0)) = 1 := by
      rw [Finset.sum_eq_single j]
      · simp
      · intro b _ hbj
        simp [hbj]
      · intro hjnot
        exact absurd hj hjnot
    rw [Finset.sum_sub_distrib, Finset.sum_const, hsum, nsmul_eq_mul,
        multiTarget, if_pos hj]
    field_simp [hk]
  · have hsum : (∑ y ∈ P, (if y = j then (1 : ℝ) else 0)) = 0 := by
      apply Finset.sum_eq_zero
      intro y hy
      have hyj : y ≠ j := fun h => hj (h ▸ hy)
      simp [hyj]
    rw [Finset.sum_sub_distrib, Finset.sum_const, hsum, nsmul_eq_mul,
        multiTarget, if_neg hj]
    field_simp [hk]
    ring

omit [Fintype ι] in
/-- M1 的单字退化：`|P|=1` 时目标就是该词的 one-hot。 -/
theorem multiTarget_singleton (y j : ι) :
    multiTarget ({y} : Finset ι) j = if j = y then 1 else 0 := by
  unfold multiTarget
  by_cases hj : j = y
  · subst hj
    simp
  · have hnot : j ∉ ({y} : Finset ι) := by simp [hj]
    rw [if_neg hnot, if_neg hj]

omit [Fintype ι] in
/-- M3：均匀多词目标的熵为 `log |P|`；`|P|>1` 时严格大于单字目标的 0。 -/
theorem uniform_target_entropy (P : Finset ι) (hP : P.Nonempty) :
    -∑ j ∈ P, multiTarget P j * Real.log (multiTarget P j) =
      Real.log (P.card : ℝ) := by
  have hkpos : (0 : ℝ) < (P.card : ℝ) := by
    exact_mod_cast (Finset.card_pos.mpr hP)
  have hk : (P.card : ℝ) ≠ 0 := ne_of_gt hkpos
  have hterm : ∀ j ∈ P, multiTarget P j * Real.log (multiTarget P j) =
      ((P.card : ℝ))⁻¹ * Real.log (((P.card : ℝ))⁻¹) := by
    intro j hj
    rw [multiTarget, if_pos hj]
  rw [Finset.sum_congr rfl hterm, Finset.sum_const, nsmul_eq_mul,
      Real.log_inv]
  field_simp

/-- M4：均匀多标签目标的交叉熵不低于 `log |P|`。即使预测把全部概率质量
均匀放在正词集合 P 上，也只能达到这个熵地板；不同 |P| 的行不能直接比较 CE
绝对值。证明对正词概率使用加权 AM-GM，并用 `∑_{c∈P} q c ≤ 1`。 -/
theorem uniform_positive_crossEntropy_ge_log_card
    (P : Finset ι) (hP : P.Nonempty) (q : ι → ℝ)
    (hqpos : ∀ c, 0 < q c) (hqsum : ∑ c, q c = 1) :
    Real.log (P.card : ℝ) ≤
      -∑ c ∈ P, (P.card : ℝ)⁻¹ * Real.log (q c) := by
  have hCpos : (0 : ℝ) < (P.card : ℝ) := by
    exact_mod_cast (Finset.card_pos.mpr hP)
  have hw : (∑ _c ∈ P, (P.card : ℝ)⁻¹) = 1 := by
    rw [Finset.sum_const, nsmul_eq_mul]
    field_simp
  have hqP_le_one : (∑ c ∈ P, q c) ≤ 1 := by
    calc
      (∑ c ∈ P, q c) ≤ ∑ c ∈ (Finset.univ : Finset ι), q c := by
        apply Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ P)
        intro i _hi _hnot
        exact (hqpos i).le
      _ = 1 := hqsum
  have hamgm := Real.geom_mean_le_arith_mean_weighted (s := P)
    (w := fun _c => (P.card : ℝ)⁻¹) (z := q)
    (fun i _hi => by positivity) hw (fun i _hi => (hqpos i).le)
  have hmean_le : (∑ c ∈ P, (P.card : ℝ)⁻¹ * q c) ≤ (P.card : ℝ)⁻¹ := by
    rw [← Finset.mul_sum]
    calc
      (P.card : ℝ)⁻¹ * (∑ c ∈ P, q c) ≤ (P.card : ℝ)⁻¹ * 1 := by
        exact mul_le_mul_of_nonneg_left hqP_le_one (inv_nonneg.mpr hCpos.le)
      _ = (P.card : ℝ)⁻¹ := mul_one _
  have hprod_le : (∏ c ∈ P, q c ^ (P.card : ℝ)⁻¹) ≤ (P.card : ℝ)⁻¹ :=
    hamgm.trans hmean_le
  have hprod_pos : 0 < ∏ c ∈ P, q c ^ (P.card : ℝ)⁻¹ :=
    Finset.prod_pos (fun c _hc => Real.rpow_pos_of_pos (hqpos c) _)
  have hlog := Real.log_le_log hprod_pos hprod_le
  rw [Real.log_prod] at hlog
  · rw [Finset.sum_congr rfl (fun c hc => Real.log_rpow (hqpos c) _),
        Real.log_inv] at hlog
    linarith
  · intro c _hc
    exact (Real.rpow_pos_of_pos (hqpos c) _).ne'

omit [DecidableEq ι] in
/-- W3：所有 logits 类共用同一原型向量 `v` 时，多正例 CE 的原型加权和为 0。
`p` 是 softmax 分布，`t=multiTarget P` 是多正例目标；两者总质量都为 1。
因此 `Σ_j (p_j-t_j) u_j = 0`，与共同方向是否为零无关。该定理只描述梯度
关于 logits/原型的代数系数，不证明优化不会到达该驻点，也不涉及 query 梯度
之外的编码器动力学。 -/
theorem common_prototype_gradient_zero
    {V : Type*} [AddCommGroup V] [Module ℝ V]
    (p t : ι → ℝ) (v : V)
    (hp : ∑ j, p j = 1) (ht : ∑ j, t j = 1) :
    ∑ j, (p j - t j) • v = 0 := by
  rw [← Finset.sum_smul, Finset.sum_sub_distrib, hp, ht, sub_self, zero_smul]

end MultiPositiveConcept
