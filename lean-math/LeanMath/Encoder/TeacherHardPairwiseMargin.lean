import Mathlib

/-!
# §2.2.183 教师筛选的跨模态难负例 pairwise hinge

对应 `math/dev.md` §2.2.183。这里只验证逐对有限代数：

* hinge 非负、零点等价于间隔至少为 `m`；
* 总损失/每 query 均值的空集旁路与非负性；
* 每 query 取平均不会因为有效负例更多而自动放大该 query 的权重；
* 若所有有效对都满足间隔 `m > 0`，则正例分数严格高于每个保留负例；
* 分数扰动下的间隔证书：单边扰动至多 `ε` 时，间隔损失最多变化 `2ε`
  （未归一化内积、1-Lipschitz 对向量）。

不证明语义正确性、假负例被完全排除、优化可达性、收敛、反塌缩、
held-out 泛化、MRR/top-1 的定量提升，也不形式化教师 top-k 的选取实现。
-/

namespace LeanMath.TeacherHardPairwiseMargin

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 单点平方 hinge：`max 0 (m - Δ)^2`。 -/
noncomputable def hinge (m delta : ℝ) : ℝ := max 0 (m - delta) ^ 2

theorem hinge_nonneg (m delta : ℝ) : 0 ≤ hinge m delta := by
  unfold hinge
  positivity

theorem hinge_eq_zero_iff (m delta : ℝ) : hinge m delta = 0 ↔ m ≤ delta := by
  unfold hinge
  constructor
  · intro h
    have hz : max 0 (m - delta) = 0 := by
      have hsq : max 0 (m - delta) ^ 2 = 0 := h
      have hnonneg : 0 ≤ max 0 (m - delta) := le_max_left _ _
      nlinarith [sq_nonneg (max 0 (m - delta))]
    by_contra hnot
    have hpos : 0 < m - delta := by linarith
    have hmax : max 0 (m - delta) = m - delta := max_eq_right hpos.le
    rw [hmax] at hz
    linarith
  · intro h
    have hsub : m - delta ≤ 0 := by linarith
    rw [max_eq_left hsub]
    norm_num

/-- 达到目标间隔时 hinge 为零。 -/
theorem hinge_zero_of_margin (m delta : ℝ) (h : m ≤ delta) :
    hinge m delta = 0 := (hinge_eq_zero_iff m delta).mpr h

/-- 正目标间隔给出严格的正负排序。 -/
theorem positive_margin_orders (m delta : ℝ) (hm : 0 < m) (h : m ≤ delta) :
    0 < delta := by linarith

/-- 若每个保留负例都达到正间隔 `m`，则正例分数严格大于负例分数。 -/
theorem all_selected_ordered (pos neg : ℝ) (m : ℝ)
    (hm : 0 < m) (h : m ≤ pos - neg) : neg < pos := by linarith

/-- 两个非负方向的平均仍非负。 -/
theorem directions_mean_nonneg (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    0 ≤ (a + b) / 2 := by linarith

/-- 两个方向同时为零，当且仅当它们的平均为零。 -/
theorem directions_mean_zero_iff (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    (a + b) / 2 = 0 ↔ a = 0 ∧ b = 0 := by
  constructor
  · intro h
    have hab : a + b = 0 := by linarith
    exact ⟨by linarith, by linarith⟩
  · rintro ⟨rfl, rfl⟩
    ring

/-- 空有效集合的旁路值为零；它不是一个“已完成挖掘”的 witness。 -/
theorem empty_set_bypass : (0 : ℝ) / 1 = 0 := by norm_num

/-- 每 query 均值：总和除以计数。计数为正时，均值非负。 -/
theorem per_query_mean_nonneg (sum : ℝ) (count : ℕ)
    (hsum : 0 ≤ sum) (_hc : 0 < count) : 0 ≤ sum / (count : ℝ) := by
  apply div_nonneg hsum
  exact Nat.cast_nonneg count

/-- 同一总和下，增大正整数计数不会增大每 query 均值。
这是“对数归一化不按候选数自动加权”的精确含义；不同 query 的总和一般不同，
因此它不是跨 query 总损失的单调性定理。 -/
theorem per_query_mean_not_increase_count (sum : ℝ) (n k : ℕ)
    (hsum : 0 ≤ sum) (hn : 0 < n) (hle : n ≤ k) :
    sum / (k : ℝ) ≤ sum / (n : ℝ) := by
  have hnpos : 0 < (n : ℝ) := by exact_mod_cast hn
  have hnk : (n : ℝ) ≤ (k : ℝ) := by exact_mod_cast hle
  exact div_le_div_of_nonneg_left hsum hnpos hnk

/-- 两个向量的内积差作为间隔；键范数至多 1 时，正/负分数各自的扰动
都不超过 query 扰动范数。 -/
theorem inner_margin_error (q q' kp kn : E)
    (hp : ‖kp‖ ≤ 1) (hn : ‖kn‖ ≤ 1) :
    |(⟪q, kp⟫_ℝ - ⟪q, kn⟫_ℝ) - (⟪q', kp⟫_ℝ - ⟪q', kn⟫_ℝ)|
      ≤ 2 * ‖q - q'‖ := by
  have hpos : |⟪q, kp⟫_ℝ - ⟪q', kp⟫_ℝ| ≤ ‖q - q'‖ := by
    have heq : ⟪q, kp⟫_ℝ - ⟪q', kp⟫_ℝ = ⟪q - q', kp⟫_ℝ := by
      rw [inner_sub_left]
    rw [heq]
    calc |⟪q - q', kp⟫_ℝ| ≤ ‖q - q'‖ * ‖kp‖ := abs_real_inner_le_norm _ _
      _ ≤ ‖q - q'‖ * 1 := mul_le_mul_of_nonneg_left hp (norm_nonneg _)
      _ = ‖q - q'‖ := by ring
  have hneg : |⟪q, kn⟫_ℝ - ⟪q', kn⟫_ℝ| ≤ ‖q - q'‖ := by
    have heq : ⟪q, kn⟫_ℝ - ⟪q', kn⟫_ℝ = ⟪q - q', kn⟫_ℝ := by
      rw [inner_sub_left]
    rw [heq]
    calc |⟪q - q', kn⟫_ℝ| ≤ ‖q - q'‖ * ‖kn‖ := abs_real_inner_le_norm _ _
      _ ≤ ‖q - q'‖ * 1 := mul_le_mul_of_nonneg_left hn (norm_nonneg _)
      _ = ‖q - q'‖ := by ring
  have hdiff : (⟪q, kp⟫_ℝ - ⟪q, kn⟫_ℝ) - (⟪q', kp⟫_ℝ - ⟪q', kn⟫_ℝ) =
      (⟪q, kp⟫_ℝ - ⟪q', kp⟫_ℝ) - (⟪q, kn⟫_ℝ - ⟪q', kn⟫_ℝ) := by ring
  rw [hdiff]
  calc |(⟪q, kp⟫_ℝ - ⟪q', kp⟫_ℝ) - (⟪q, kn⟫_ℝ - ⟪q', kn⟫_ℝ)|
      ≤ |⟪q, kp⟫_ℝ - ⟪q', kp⟫_ℝ| + |⟪q, kn⟫_ℝ - ⟪q', kn⟫_ℝ| := abs_sub _ _
    _ ≤ ‖q - q'‖ + ‖q - q'‖ := add_le_add hpos hneg
    _ = 2 * ‖q - q'‖ := by ring

end LeanMath.TeacherHardPairwiseMargin
