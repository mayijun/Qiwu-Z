import Mathlib

/-! # 指称安全的局部 phrase–region 候选目标

对应 `math/dev.md` §2.2.184。正例集合 `R` 是已校验 phrase 对应的区域
patch/区域；`N` 是通过指称与空间重叠筛选后的已标注候选；未标注 patch
不进入候选分母。本文件只证明：

1. 候选 exp 和可拆成正、负两部分；
2. 正、负概率质量非负且和为 1；
3. 正质量至多 `1/2` 时，`-log p_R ≥ log 2`；
4. 同一 query 的加性 phrase 偏置在正负分数差中抵消；
5. 均匀 exp 权重下，正质量等于 `|R| / (|R| + |N|)`。

这些命题不证明 Flickr Entities 标注正确、候选无假负例、视觉定位、
grounding、编码器可达性、梯度非零、优化收敛、跨域泛化或训练收益。
-/

namespace ReferredRegionContrast

set_option linter.unusedSectionVars false

open scoped BigOperators

variable {ι : Type*} [DecidableEq ι]

/-- 候选总分拆成正区域与合格负区域两部分。`R`、`N` 必须不交，且
`C = R ∪ N`；未标注项不属于 `C`。 -/
theorem candidate_sum_split (R N : Finset ι) (e : ι → ℝ)
    (hdis : Disjoint R N) :
    ∑ j ∈ R ∪ N, e j = (∑ j ∈ R, e j) + ∑ j ∈ N, e j := by
  exact Finset.sum_union hdis

/-- 正、负候选质量的代数恒等式。`A`、`B` 分别是正、负 exp 和，
`A+B>0` 是实现必须显式检查的非空/有限分母条件。 -/
theorem mass_sum_one (A B : ℝ) (hpos : 0 < A + B) :
    A / (A + B) + B / (A + B) = 1 := by
  field_simp [ne_of_gt hpos]

theorem pos_mass_nonneg (A B : ℝ) (hA : 0 ≤ A) (_hB : 0 ≤ B)
    (hpos : 0 < A + B) : 0 ≤ A / (A + B) := by
  exact div_nonneg hA (le_of_lt hpos)

theorem neg_mass_nonneg (A B : ℝ) (_hA : 0 ≤ A) (hB : 0 ≤ B)
    (hpos : 0 < A + B) : 0 ≤ B / (A + B) := by
  exact div_nonneg hB (le_of_lt hpos)

theorem pos_mass_le_one (A B : ℝ) (_hA : 0 ≤ A) (hB : 0 ≤ B)
    (hpos : 0 < A + B) : A / (A + B) ≤ 1 := by
  rw [div_le_one hpos]
  linarith

/-- 若正区域只拿到至多一半候选质量，则区域 NLL 至少为 `log 2`。
这里要求 `A>0`，因为 `log 0` 在实数中没有定义；`A=0` 的实现必须
单独报告零正质量，不能套用本下界。 -/
theorem nll_lower_bound_of_pos_mass_le_half (A B : ℝ)
    (hA : 0 < A) (hB : 0 ≤ B) (hhalf : A / (A + B) ≤ 1 / 2) :
    Real.log 2 ≤ -Real.log (A / (A + B)) := by
  have hden : 0 < A + B := by linarith
  have hp : 0 < A / (A + B) := div_pos hA hden
  have hlog : Real.log (A / (A + B)) ≤ Real.log (1 / 2) :=
    Real.log_le_log hp hhalf
  have hhalf_log : Real.log (1 / 2) = -Real.log 2 := by
    rw [show (1 / 2 : ℝ) = 1 / 2 by rfl, Real.log_div (by norm_num) (by norm_num)]
    simp
  rw [hhalf_log] at hlog
  linarith

/-- 同一 phrase query 的加性偏置 `b` 在负-正分数差中精确抵消；
区域偏置 `bR`、`bN` 不被消去。该式只说明 query-only 偏置不能解释
pairwise margin，不说明真实 Transformer 分数具有这种加性分解。 -/
theorem phrase_bias_cancels (s r r' : ℝ) (b bR bN : ℝ) :
    (s * r' + b + bN) - (s * r + b + bR)
      = (s * r' - s * r) + (bN - bR) := by
  ring

/-- 均匀正 exp 权重 `c>0` 时，正质量只由正、负候选基数决定，
而不是由区域 patch 数以外的语义分值决定。 -/
theorem uniform_positive_mass (R N : Finset ι) (c : ℝ) (hc : 0 < c)
    (hR : R.Nonempty) :
    (∑ _j ∈ R, c) / ((∑ _j ∈ R, c) + ∑ _j ∈ N, c)
      = (R.card : ℝ) / ((R.card : ℝ) + (N.card : ℝ)) := by
  simp only [Finset.sum_const, nsmul_eq_mul]
  have hR0 : R.card ≠ 0 := by exact_mod_cast Finset.card_ne_zero.mpr hR
  have hc0 : c ≠ 0 := ne_of_gt hc
  by_cases hN : N.card = 0
  · simp [hN, hR0, hc0]
  · have hN' : (N.card : ℝ) ≠ 0 := by exact_mod_cast hN
    field_simp [hR0, hN', hc0]

end ReferredRegionContrast
