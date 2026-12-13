import Mathlib

/-! # ASV-D 核心有限代数：验证器、槽多样性与常数码次优

对应 `math/dev.md` §2.2.55。ASV-D 的首要反塌缩思路不是再增加一个跨样本
协方差统计，而是让常数共享表示在条件生成、概念和真假配对任务上严格次优。
本文件只证明三组可在 B=1 内定义的有限代数：

1. 验证器 hinge 的非负、零集、有限均值，以及真假分数相等时损失为 margin；
2. 可选槽多样性 hinge 平方的非负、零集，以及所有余弦为 1 时的正值；
3. 两点 `±1` 目标上，常数预测的 MSE 为 `1+c² ≥ 1`，分离预测 `(1,-1)`
   的 MSE 为 0，因此存在严格优于任意固定常数码的分离码。

不验证：真实 encoder/decoder、注意力或腐蚀生成、参数梯度非零、优化可达、
语义对齐、held-out 泛化、DDP、记忆恢复、收敛、GPU 收益或机器人闭环。
空有效对集在实现中必须标 INVALID 并旁路；本文件使用非空有限索引类型。
-/

namespace ASVDCore

set_option linter.unusedSectionVars false

open scoped BigOperators

/-! ## 1. 验证器 hinge -/

/-- 单个真/假配对的 margin hinge。`vt` 是真实配对分数，`vc` 是腐蚀配对分数。 -/
noncomputable def verifierHinge (m vt vc : ℝ) : ℝ :=
  max 0 (m - vt + vc)

/-- 验证器 hinge 非负。 -/
theorem verifierHinge_nonneg (m vt vc : ℝ) :
    0 ≤ verifierHinge m vt vc := by
  exact le_max_left _ _

/-- `max 0 a = 0` 当且仅当 `a ≤ 0`。 -/
theorem max_zero_eq_zero_iff {a : ℝ} : max 0 a = 0 ↔ a ≤ 0 := by
  constructor
  · intro h
    have := le_max_right (0 : ℝ) a
    linarith
  · intro h
    exact max_eq_left h

/-- 单项 hinge 为零当且仅当真实分数至少比腐蚀分数高 `m`。 -/
theorem verifierHinge_eq_zero_iff (m vt vc : ℝ) :
    verifierHinge m vt vc = 0 ↔ m - vt + vc ≤ 0 := by
  exact max_zero_eq_zero_iff

variable {π : Type*} [Fintype π] [Nonempty π]

/-- 非空有限有效对集上的等权平均验证器损失。 -/
noncomputable def verifierLoss (m : ℝ) (vt vc : π → ℝ) : ℝ :=
  (1 / (Fintype.card π : ℝ)) * ∑ p, verifierHinge m (vt p) (vc p)

/-- 平均验证器损失非负。 -/
theorem verifierLoss_nonneg (m : ℝ) (vt vc : π → ℝ) :
    0 ≤ verifierLoss m vt vc := by
  unfold verifierLoss
  have hsum : 0 ≤ ∑ p, verifierHinge m (vt p) (vc p) := by
    exact Finset.sum_nonneg (fun p _ => verifierHinge_nonneg _ _ _)
  have hinv : 0 ≤ (1 / (Fintype.card π : ℝ)) := by positivity
  exact mul_nonneg hinv hsum

/-- 平均损失为零当且仅当每个有效对都满足间隔条件。 -/
theorem verifierLoss_eq_zero_iff (m : ℝ) (vt vc : π → ℝ) :
    verifierLoss m vt vc = 0 ↔ ∀ p, m - vt p + vc p ≤ 0 := by
  unfold verifierLoss
  have hcard : (0 : ℝ) < (Fintype.card π : ℝ) := by
    exact_mod_cast Fintype.card_pos
  constructor
  · intro h p
    have hsum : ∑ q, verifierHinge m (vt q) (vc q) = 0 := by
      rcases mul_eq_zero.mp h with h1 | h2
      · exfalso
        linarith [one_div_pos.mpr hcard]
      · exact h2
    have hterm : verifierHinge m (vt p) (vc p) = 0 := by
      exact (Finset.sum_eq_zero_iff_of_nonneg
        (fun q _ => verifierHinge_nonneg _ _ _)).mp hsum p (Finset.mem_univ p)
    exact (verifierHinge_eq_zero_iff _ _ _).mp hterm
  · intro h
    have hterm : ∀ p, verifierHinge m (vt p) (vc p) = 0 := by
      intro p
      exact (verifierHinge_eq_zero_iff _ _ _).mpr (h p)
    have hsum : ∑ p, verifierHinge m (vt p) (vc p) = 0 := by
      simp [hterm]
    rw [hsum, mul_zero]

/-- 所有真实/腐蚀分数相等时，平均损失恰为 `m`。 -/
theorem verifierLoss_diagonal (m : ℝ) (vt vc : π → ℝ)
    (hm : 0 ≤ m) (h : ∀ p, vc p = vt p) :
    verifierLoss m vt vc = m := by
  unfold verifierLoss
  have hterm : ∀ p, verifierHinge m (vt p) (vc p) = m := by
    intro p
    unfold verifierHinge
    rw [h p]
    ring_nf
    exact max_eq_right hm
  have hsum : ∑ p, verifierHinge m (vt p) (vc p) = ∑ _p : π, m := by
    exact Finset.sum_congr rfl (fun p _ => hterm p)
  rw [hsum, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have hcard : (Fintype.card π : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  field_simp [hcard]

/-- `m > 0` 且真假分数相等时，验证器损失严格为正；常数码不能达到零间隔。 -/
theorem verifierLoss_diagonal_pos (m : ℝ) (vt vc : π → ℝ)
    (hm : 0 < m) (h : ∀ p, vc p = vt p) :
    0 < verifierLoss m vt vc := by
  rw [verifierLoss_diagonal m vt vc (le_of_lt hm) h]
  exact hm

/-! ## 2. 可选槽多样性 -/

/-- 单个有序槽对的 hinge 平方。`c` 是两槽余弦，`τ` 是允许阈值。 -/
noncomputable def diversityTerm (τ c : ℝ) : ℝ :=
  max 0 (c - τ) ^ 2

/-- 非空有限有序槽对上的平均多样性损失。 -/
noncomputable def diversityLoss (τ : ℝ) (c : π → ℝ) : ℝ :=
  (1 / (Fintype.card π : ℝ)) * ∑ p, diversityTerm τ (c p)

/-- 多样性损失非负。 -/
theorem diversityLoss_nonneg (τ : ℝ) (c : π → ℝ) :
    0 ≤ diversityLoss τ c := by
  unfold diversityLoss
  have hsum : 0 ≤ ∑ p, diversityTerm τ (c p) := by
    exact Finset.sum_nonneg (fun p _ => sq_nonneg _)
  have hinv : 0 ≤ (1 / (Fintype.card π : ℝ)) := by positivity
  exact mul_nonneg hinv hsum

/-- 平均多样性为零当且仅当每个余弦都不超过阈值。 -/
theorem diversityLoss_eq_zero_iff (τ : ℝ) (c : π → ℝ) :
    diversityLoss τ c = 0 ↔ ∀ p, c p ≤ τ := by
  unfold diversityLoss
  have hcard : (0 : ℝ) < (Fintype.card π : ℝ) := by
    exact_mod_cast Fintype.card_pos
  constructor
  · intro h p
    have hsum : ∑ q, diversityTerm τ (c q) = 0 := by
      rcases mul_eq_zero.mp h with h1 | h2
      · exfalso
        linarith [one_div_pos.mpr hcard]
      · exact h2
    have hterm : diversityTerm τ (c p) = 0 := by
      exact (Finset.sum_eq_zero_iff_of_nonneg
        (fun q _ => sq_nonneg _)).mp hsum p (Finset.mem_univ p)
    have hsq : max 0 (c p - τ) = 0 := by
      exact (sq_eq_zero_iff).mp hterm
    linarith [max_zero_eq_zero_iff.mp hsq]
  · intro h
    have hterm : ∀ p, diversityTerm τ (c p) = 0 := by
      intro p
      unfold diversityTerm
      rw [max_zero_eq_zero_iff.mpr (by linarith [h p])]
      norm_num
    have hsum : ∑ p, diversityTerm τ (c p) = 0 := by
      simp [hterm]
    rw [hsum, mul_zero]

/-- 所有槽对余弦均为 1 时，多样性损失为 `(1-τ)²`。 -/
theorem diversityLoss_const_one (τ : ℝ) (hτ : τ ≤ 1) (c : π → ℝ)
    (h : ∀ p, c p = 1) :
    diversityLoss τ c = (1 - τ) ^ 2 := by
  unfold diversityLoss
  have hterm : ∀ p, diversityTerm τ (c p) = (1 - τ) ^ 2 := by
    intro p
    unfold diversityTerm
    rw [h p]
    exact congrArg (fun x : ℝ => x ^ 2) (max_eq_right (by linarith))
  have hsum : ∑ p, diversityTerm τ (c p) = ∑ _p : π, (1 - τ) ^ 2 := by
    exact Finset.sum_congr rfl (fun p _ => hterm p)
  rw [hsum, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have hcard : (Fintype.card π : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  field_simp [hcard]

/-- `τ < 1` 且所有余弦为 1 时，多样性损失严格为正。 -/
theorem diversityLoss_const_one_pos (τ : ℝ) (hτ : τ < 1) (c : π → ℝ)
    (h : ∀ p, c p = 1) :
    0 < diversityLoss τ c := by
  rw [diversityLoss_const_one τ (le_of_lt hτ) c h]
  have hpos : 0 < 1 - τ := by linarith
  exact sq_pos_of_pos hpos

/-! ## 3. 两点目标上的常数码 MSE witness -/

/-- 两个样本目标为 `1` 与 `-1`，同一常数预测 `c` 的等权 MSE。 -/
noncomputable def constantCodeMse (c : ℝ) : ℝ :=
  ((1 - c) ^ 2 + (-1 - c) ^ 2) / 2

/-- 常数 MSE 的闭式为 `1+c²`。 -/
theorem constantCodeMse_eq (c : ℝ) : constantCodeMse c = 1 + c ^ 2 := by
  unfold constantCodeMse
  ring

/-- 任意常数预测的 MSE 至少为 1；均值预测 `c=0` 达到 1。 -/
theorem constantCodeMse_ge_one (c : ℝ) : 1 ≤ constantCodeMse c := by
  rw [constantCodeMse_eq]
  have hsq : 0 ≤ c ^ 2 := sq_nonneg c
  linarith

/-- 分离预测 `(1,-1)` 在两个目标上的 MSE 为 0。 -/
theorem separatedCodeMse_zero :
    ((1 - (1 : ℝ)) ^ 2 + (-1 - (-1 : ℝ)) ^ 2) / 2 = 0 := by
  norm_num

/-- 对任意固定常数 `c`，存在分离预测严格优于该常数预测。
这里只比较 `(1,-1)` 与 `c,c`，不涉及 decoder 可实现性。 -/
theorem exists_separated_code_beats_constant (c : ℝ) :
    ∃ (yA yB : ℝ), yA = 1 ∧ yB = -1 ∧
      ((1 - yA) ^ 2 + (-1 - yB) ^ 2) / 2 < constantCodeMse c := by
  refine' ⟨1, -1, rfl, rfl, _⟩
  rw [separatedCodeMse_zero]
  have hpos : 0 < constantCodeMse c := by
    rw [constantCodeMse_eq]
    linarith [sq_nonneg c]
  exact hpos

end ASVDCore
