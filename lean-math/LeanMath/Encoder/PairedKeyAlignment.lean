import Mathlib

/-! # 配对教师键余弦对齐：零集、距离界与查询空间余弦迁移

对应 `math/dev.md` §2.2.48。C230/C243 的只读特征分析显示：内容图像/文本 Z
各自都能用线性读出预测强教师 key（self holdout 约 20–36/103），但两侧预测
彼此一致率只有约 3–7/103。也就是说，问题不只是“有没有信息”，而是**两个
模态被拉向的样本方向是否一致**。

本文件验证配对余弦目标的三条有限维事实：

1. 配对损失 `(1 - ⟪q_i,k_t⟫)/2 + (1 - ⟪q_t,k_i⟫)/2` 非负，且为零当且仅当
   两个方向的对齐同时为 1；
2. 单方向对齐误差 `1 - ⟪q,k⟫ ≤ ε` 对单位向量给出 `‖q-k‖ ≤ sqrt(2ε)`；
3. 若两个方向各自满足该误差，则同一查询空间的双侧余弦满足
   `⟪q_i,q_t⟫ ≥ ⟪k_t,k_i⟫ - (sqrt(2ε_i)+sqrt(2ε_t))`；
   即查询一致性由“教师键本身的配对余弦”减去两侧对齐误差控制。
   实现中的 q/k 是去中心、归一化后的对比向量，不是 raw content Z；
4. 中心化键集上，常数 query 的平均对齐为 0，故常数塌缩在配对目标下不是
   低损失解（它给出每方向损失 1，而精确解给出 0）。

不验证：优化可达性、队列均值无偏性、教师 key 的语义正确性、no-mask 教师
协议优于 valid-mask、B=1 训练稳定性、held-out 泛化或 decoder/grounding 收益。
-/

namespace PairedKeyAlignment

open scoped InnerProductSpace
open Finset BigOperators

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable section

/-- 两方向配对余弦损失的对称半权重形式。 -/
def pairLoss (ci ct : ℝ) : ℝ := (1 - ci) / 2 + (1 - ct) / 2

/-- 当两个余弦都不超过 1 时，配对损失非负。 -/
theorem pairLoss_nonneg {ci ct : ℝ} (hi : ci ≤ 1) (ht : ct ≤ 1) :
    0 ≤ pairLoss ci ct := by
  unfold pairLoss
  linarith

/-- 配对损失为零当且仅当两个方向的对齐都为 1。 -/
theorem pairLoss_eq_zero_iff {ci ct : ℝ} (hi : ci ≤ 1) (ht : ct ≤ 1) :
    pairLoss ci ct = 0 ↔ ci = 1 ∧ ct = 1 := by
  unfold pairLoss
  constructor
  · intro h
    constructor <;> linarith
  · rintro ⟨rfl, rfl⟩
    ring

/-- 单位向量下，单方向余弦损失等于平方距离的一半。 -/
theorem one_sub_inner_eq_half_dist_sq {d : ℕ}
    (q k : EuclideanSpace ℝ (Fin d)) (hq : ‖q‖ = 1) (hk : ‖k‖ = 1) :
    1 - ⟪q, k⟫_ℝ = ‖q - k‖ ^ 2 / 2 := by
  rw [norm_sub_sq_real, hq, hk]
  ring

/-- 单方向对齐误差界：`1 - ⟪q,k⟫ ≤ ε` 且两者单位，则 `‖q-k‖ ≤ sqrt(2ε)`。 -/
theorem dist_le_sqrt_of_align {d : ℕ}
    (q k : EuclideanSpace ℝ (Fin d)) (hq : ‖q‖ = 1) (hk : ‖k‖ = 1)
    {ε : ℝ} (hε : 1 - ⟪q, k⟫_ℝ ≤ ε) :
    ‖q - k‖ ≤ Real.sqrt (2 * ε) := by
  have hinner_le : ⟪q, k⟫_ℝ ≤ 1 := by
    have h := abs_real_inner_le_norm q k
    rw [hq, hk, mul_one] at h
    exact (abs_le.mp h).2
  have hε0 : 0 ≤ ε := by linarith
  have hsq : ‖q - k‖ ^ 2 = 2 - 2 * ⟪q, k⟫_ℝ := by
    rw [norm_sub_sq_real, hq, hk]
    ring
  have hsq_le : ‖q - k‖ ^ 2 ≤ 2 * ε := by
    rw [hsq]
    linarith
  calc
    ‖q - k‖ = Real.sqrt (‖q - k‖ ^ 2) := (Real.sqrt_sq (norm_nonneg _)).symm
    _ ≤ Real.sqrt (2 * ε) := Real.sqrt_le_sqrt hsq_le

/-- **查询空间余弦迁移界**。若图像 query 对齐文本 key、文本 query 对齐图像 key
的误差分别为 `εi/εt`，则 `qi` 与 `qt` 的余弦不低于教师键配对余弦减去两侧距离。
这给出“配对教师目标改善查询一致性”的**条件性**下界；它不保证右侧为正，
不保证训练能达到小误差，也不覆盖未经归一化/去中心的 raw Z 检索。 -/
theorem direct_cos_ge_key_cos_sub {d : ℕ}
    (qi kt qt ki : EuclideanSpace ℝ (Fin d))
    (hqi : ‖qi‖ = 1) (hkt : ‖kt‖ = 1) (hqt : ‖qt‖ = 1) (hki : ‖ki‖ = 1)
    {εi εt : ℝ}
    (hi : 1 - ⟪qi, kt⟫_ℝ ≤ εi) (ht : 1 - ⟪qt, ki⟫_ℝ ≤ εt) :
    ⟪kt, ki⟫_ℝ - (Real.sqrt (2 * εi) + Real.sqrt (2 * εt)) ≤ ⟪qi, qt⟫_ℝ := by
  have hdi : ‖qi - kt‖ ≤ Real.sqrt (2 * εi) :=
    dist_le_sqrt_of_align qi kt hqi hkt hi
  have hdt : ‖qt - ki‖ ≤ Real.sqrt (2 * εt) :=
    dist_le_sqrt_of_align qt ki hqt hki ht
  have hdecomp : ⟪qi, qt⟫_ℝ - ⟪kt, ki⟫_ℝ
      = ⟪qi - kt, qt⟫_ℝ + ⟪kt, qt - ki⟫_ℝ := by
    rw [inner_sub_left, inner_sub_right]
    ring
  have h1 : -‖qi - kt‖ ≤ ⟪qi - kt, qt⟫_ℝ := by
    have habs := abs_real_inner_le_norm (qi - kt) qt
    rw [hqt, mul_one] at habs
    have hneg := neg_abs_le (⟪qi - kt, qt⟫_ℝ)
    linarith
  have h2 : -‖qt - ki‖ ≤ ⟪kt, qt - ki⟫_ℝ := by
    have habs := abs_real_inner_le_norm kt (qt - ki)
    rw [hkt, one_mul] at habs
    have hneg := neg_abs_le (⟪kt, qt - ki⟫_ℝ)
    linarith
  linarith

/-- 中心化键集上的常数 query：平均内积为 0。 -/
theorem sum_inner_centered {ι : Type*} [Fintype ι]
    (q : E) (k : ι → E) (h : ∑ i, k i = 0) :
    ∑ i, ⟪q, k i⟫_ℝ = 0 := by
  rw [← inner_sum]
  simp [h]

/-- 中心化键集上，常数 query 的平均对齐为零；因此若键集非退化（存在非零键），
常数 query 的每方向余弦损失为 1，而精确配对 `q_i=k_i, q_t=k_t` 的损失为 0。
这里只陈述平均内积为零的代数事实，不讨论优化。 -/
theorem constant_query_mean_alignment_zero {ι : Type*} [Fintype ι]
    (q : E) (k : ι → E) (h : ∑ i, k i = 0) :
    (∑ i, ⟪q, k i⟫_ℝ) / (Fintype.card ι : ℝ) = 0 := by
  rw [sum_inner_centered q k h]
  simp

end

end PairedKeyAlignment
