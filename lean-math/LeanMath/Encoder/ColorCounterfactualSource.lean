import Mathlib

/-! # C474：相同 query、两个互补目标词的无源 CE 下界

对应 `math/dev.md` §3.19.8.21（S26）。若同一 query 下两个不同目标词由同一个
与图像 source 无关的词表分布评分，其概率 `p,q>0` 且 `p+q≤1`，则两个目标位置
CE 的算术平均至少为 `log 2`。完整词表中 `p+q` 通常严格小于 1；不能把 `q`
写成 `1-p`，除非先把候选分布二选一归一化。

本文件只证明实数对数不等式与有限对均值。它不证明真实 query 相同、模型与
source 无关、source 被实际使用、颜色区域绑定、SGD 可达、Z 对齐或泛化。
-/

namespace ColorCounterfactualSource

noncomputable section

/-- 同一位置两个目标词 CE 的算术平均（自然对数）。 -/
def pairAvgCE (p q : ℝ) : ℝ := -(Real.log p + Real.log q) / 2

/-- **S26a**：完整词表中两个目标词的概率和不超过 1；正概率保证有限对数 CE。 -/
theorem pair_avg_ce_ge_log_two {p q : ℝ}
    (hp : 0 < p) (hq : 0 < q) (hsum : p + q ≤ 1) :
    Real.log 2 ≤ pairAvgCE p q := by
  have hpq_nonneg : 0 ≤ p * q := mul_nonneg hp.le hq.le
  have h4 : 4 * p * q ≤ 1 := by
    nlinarith [sq_nonneg (p - q),
      mul_nonneg (add_nonneg hp.le hq.le) (sub_nonneg.mpr hsum)]
  have h4pos : 0 < 4 * p * q := by positivity
  have hlog := Real.log_le_log h4pos h4
  have hlog4 : Real.log 4 = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
    norm_num
  have hlog_expand : Real.log (4 * p * q)
      = Real.log 4 + Real.log p + Real.log q := by
    rw [Real.log_mul (by positivity : (4 * p : ℝ) ≠ 0) (ne_of_gt hq),
      Real.log_mul (by norm_num : (4 : ℝ) ≠ 0) (ne_of_gt hp)]
  rw [hlog_expand, Real.log_one, hlog4] at hlog
  unfold pairAvgCE
  linarith

/-- 有限个互补目标对的平均仍不低于 `log 2`。每个 i 是一对，不是 token 行数。 -/
theorem mean_pair_avg_ce_ge_log_two {ι : Type*}
    (s : Finset ι) (hs : s.Nonempty) (p q : ι → ℝ)
    (hp : ∀ i ∈ s, 0 < p i) (hq : ∀ i ∈ s, 0 < q i)
    (hsum : ∀ i ∈ s, p i + q i ≤ 1) :
    Real.log 2 ≤ (∑ i ∈ s, pairAvgCE (p i) (q i)) / (s.card : ℝ) := by
  have hterm : ∀ i ∈ s, Real.log 2 ≤ pairAvgCE (p i) (q i) := by
    intro i hi
    exact pair_avg_ce_ge_log_two (hp i hi) (hq i hi) (hsum i hi)
  have hsum_ce : (s.card : ℝ) * Real.log 2 ≤ ∑ i ∈ s, pairAvgCE (p i) (q i) := by
    calc
      (s.card : ℝ) * Real.log 2 = ∑ _i ∈ s, Real.log 2 := by
        rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ i ∈ s, pairAvgCE (p i) (q i) := Finset.sum_le_sum hterm
  have hcard : (0 : ℝ) < (s.card : ℝ) := by
    exact_mod_cast Finset.card_pos.mpr hs
  rw [le_div_iff₀ hcard]
  calc
    Real.log 2 * (s.card : ℝ) = (s.card : ℝ) * Real.log 2 := by ring
    _ ≤ _ := hsum_ce

/-- 红色正确相对 margin：`CE(B)-CE(R)=log P(R)-log P(B)`。 -/
def redMargin (pR pB : ℝ) : ℝ := Real.log pR - Real.log pB

/-- 蓝色正确相对 margin，与红色定义使用同一对概率、方向相反。 -/
def blueMargin (pR pB : ℝ) : ℝ := Real.log pB - Real.log pR

/-- **S26a′**：若两个 source 对同一 query 给出同一分布，红/蓝正确 margin
逐对抵消；不需要 `pR+pB=1`，也不受颜色先验不对称影响。 -/
theorem source_free_color_margins_cancel (pR pB : ℝ) :
    redMargin pR pB + blueMargin pR pB = 0 := by
  unfold redMargin blueMargin
  ring

/-- 有限 pair 集在同一 source-free 前提下的平均正确 margin 为 0。
每个 i 是一对；各对的 query 与概率可以不同。 -/
theorem mean_source_free_color_margin_eq_zero {ι : Type*}
    (s : Finset ι) (pR pB : ι → ℝ) :
    (∑ i ∈ s, (redMargin (pR i) (pB i) + blueMargin (pR i) (pB i)))
      / (2 * (s.card : ℝ)) = 0 := by
  have hsum : ∑ i ∈ s,
      (redMargin (pR i) (pB i) + blueMargin (pR i) (pB i)) = 0 := by
    calc
      ∑ i ∈ s, (redMargin (pR i) (pB i) + blueMargin (pR i) (pB i))
          = ∑ _i ∈ s, (0 : ℝ) := by
            apply Finset.sum_congr rfl
            intro i _hi
            exact source_free_color_margins_cancel (pR i) (pB i)
      _ = 0 := by simp
  rw [hsum]
  simp

end

end ColorCounterfactualSource
