import Mathlib

/-! # 区域–短语同图 margin：非负、零集与常数解边界

对应 `math/dev.md` §2.2.54。C249/C250 说明当前内容表示缺少跨模态共享身份，
重排同一批 token 不能创造信息；C253 的候选是把 Flickr30k Entities 的
同图 phrase–region 对应作为新的局部监督：对每张图内的有效有序对
`(phrase k, region l)`，正例是 `l = k`，负例是 `l ≠ k`，最小化

`[cos(s_k, r_l) - cos(s_k, r_k) + m]_+`

在有效对集上的均值。本文件只验证非空有效对集上的损失代数：

1. 非负；
2. 零损失当且仅当每个负例都比正例低至少 `m`；
3. 正负分数相等（常数/共模解）时损失为 `m > 0`，因此常数解不是零损失解。

空对集在实现中返回图连接的 0 并标记 `valid=False`；该 0 不是对齐证据。
本文件不验证：Flickr 标注/框/patch 映射正确、phrase span 无歧义、编码器
可达性、优化收敛、raw Z 对齐、语义 grounding、decoder 使用或训练收益。
-/

namespace RegionPhraseMargin

set_option linter.unusedSectionVars false

open scoped BigOperators

variable {π : Type*} [Fintype π] [Nonempty π]

/-- 有效有序对上的同图区域–短语 margin 损失。`pos p` 是正例余弦，
`neg p` 是负例余弦。 -/
noncomputable def marginLoss (pos neg : π → ℝ) (m : ℝ) : ℝ :=
  (1 / (Fintype.card π : ℝ)) * ∑ p, max 0 (neg p - pos p + m)

/-- 损失非负：每个 hinge 项非负，正权重非负。 -/
theorem marginLoss_nonneg (pos neg : π → ℝ) (m : ℝ) :
    0 ≤ marginLoss pos neg m := by
  unfold marginLoss
  have hsum : 0 ≤ ∑ p, max 0 (neg p - pos p + m) := by
    exact Finset.sum_nonneg (fun p _ => le_max_left _ _)
  have hinv : 0 ≤ (1 / (Fintype.card π : ℝ)) := by positivity
  exact mul_nonneg hinv hsum

/-- `max 0 a = 0` 当且仅当 `a ≤ 0`。 -/
theorem max_zero_eq_zero_iff {a : ℝ} : max 0 a = 0 ↔ a ≤ 0 := by
  constructor
  · intro h
    have := le_max_right (0 : ℝ) a
    linarith
  · intro h
    exact max_eq_left h

/-- 零损失当且仅当每个有效负例都比正例低至少 `m`。 -/
theorem marginLoss_eq_zero_iff (pos neg : π → ℝ) (m : ℝ) :
    marginLoss pos neg m = 0 ↔ ∀ p, neg p - pos p + m ≤ 0 := by
  unfold marginLoss
  have hcard : (0 : ℝ) < (Fintype.card π : ℝ) := by
    exact_mod_cast Fintype.card_pos
  constructor
  · intro h p
    have hsum : ∑ q, max 0 (neg q - pos q + m) = 0 := by
      rcases mul_eq_zero.mp h with h1 | h2
      · exfalso
        linarith [one_div_pos.mpr hcard]
      · exact h2
    have hterm : max 0 (neg p - pos p + m) = 0 := by
      exact (Finset.sum_eq_zero_iff_of_nonneg
        (fun q _ => le_max_left _ _)).mp hsum p (Finset.mem_univ p)
    exact max_zero_eq_zero_iff.mp hterm
  · intro h
    have hterm : ∀ p, max 0 (neg p - pos p + m) = 0 := by
      intro p
      exact max_zero_eq_zero_iff.mpr (h p)
    have hsum : ∑ p, max 0 (neg p - pos p + m) = 0 := by
      simp [hterm]
    rw [hsum, mul_zero]

/-- 正负分数相等（常数/共模解）时损失恰为 `m`；`m > 0` 时常数解不是零损失解。
这证明 pooled 对齐（所有区域/短语均值相同）不蕴含区域–短语零损失。 -/
theorem marginLoss_const (pos neg : π → ℝ) (m : ℝ)
    (hm : 0 ≤ m) (h : ∀ p, neg p = pos p) :
    marginLoss pos neg m = m := by
  unfold marginLoss
  have hterm : ∀ p, max 0 (neg p - pos p + m) = m := by
    intro p
    rw [h p]
    ring_nf
    exact max_eq_right hm
  have hsum : ∑ p, max 0 (neg p - pos p + m) = ∑ _p : π, m := by
    exact Finset.sum_congr rfl (fun p _ => hterm p)
  rw [hsum, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have hcard : (Fintype.card π : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  field_simp [hcard]

/-- `m > 0` 时常数解损失严格为正。 -/
theorem marginLoss_const_pos (pos neg : π → ℝ) (m : ℝ)
    (hm : 0 < m) (h : ∀ p, neg p = pos p) :
    0 < marginLoss pos neg m := by
  rw [marginLoss_const pos neg m (le_of_lt hm) h]
  exact hm

end RegionPhraseMargin
