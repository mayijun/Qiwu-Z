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
   （\(|P|>1\)），即目标更平滑、共模先验被稀释。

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

end MultiPositiveConcept
