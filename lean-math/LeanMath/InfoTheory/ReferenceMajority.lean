import Mathlib

/-!
DEV §2.2.124.2：参考多数与 fail-closed 的计数核心。

G4 的决策规则：只有当一个**可独立认证**的参考子集里"支持同一值"的票数
严格过半时，才接受该值；否则 abstain（fail-closed）。

- `Majority s vote v`：`v` 在 `s` 上严格过半。
- `majority_unique`：严格多数至多一个值 ⇒ "没有严格多数"时不能取最大票数，
  必须 abstain。
- `majority_truth`：真值票数过半 ⇒ 真值是严格多数。
- `tie_witness`：`R = 2` 的平局见证（一票真值、一票错值时双方都不是严格多数）
  ⇒ `R > 2f` 是严格多数可保证的必要条件；`2f` 的一般情形由该见证取 `f` 份直积得到。
- `majority_all_of_const`：所有参考投同一个错值 ⇒ 该错值是严格多数
  ⇒ 共模失效下数量再多也没用（v12）。

边界：只形式化"给定投票与真值"的计数事实，不涉及参考是否独立、故障概率、
相关性估计、检测器 ROC 或任何训练收益。
-/

namespace ReferenceMajority

open Finset

variable {ι V : Type*} [DecidableEq V]

/-- `v` 在 `s` 上严格过半。 -/
def Majority (s : Finset ι) (vote : ι → V) (v : V) : Prop :=
  2 * (s.filter fun i => vote i = v).card > s.card

/-- 严格多数至多一个值：没有合格多数时必须 abstain，而不是取最大票数。 -/
theorem majority_unique [DecidableEq ι] (s : Finset ι) (vote : ι → V) {v w : V}
    (hv : Majority s vote v) (hw : Majority s vote w) : v = w := by
  by_contra hne
  have hdisj : Disjoint (s.filter fun i => vote i = v) (s.filter fun i => vote i = w) := by
    rw [Finset.disjoint_iff_ne]
    intro a ha b hb hab
    simp only [Finset.mem_filter] at ha hb
    have hb' : vote a = w := by
      rw [hab]
      exact hb.2
    exact hne (ha.2.symm.trans hb')
  have hle : (s.filter fun i => vote i = v).card
      + (s.filter fun i => vote i = w).card ≤ s.card := by
    rw [← Finset.card_union_of_disjoint hdisj]
    exact Finset.card_le_card (Finset.union_subset
      (Finset.filter_subset _ _) (Finset.filter_subset _ _))
  unfold Majority at hv hw
  omega

/-- 真值票数严格过半 ⇒ 真值是严格多数。 -/
theorem majority_truth (s : Finset ι) (vote : ι → V) (truth : V)
    (h : 2 * (s.filter fun i => vote i = truth).card > s.card) :
    Majority s vote truth := h

/-- `R = 2` 的平局见证：一票真值、一票错值时双方都不是严格多数。 -/
theorem tie_witness :
    ¬ Majority (Finset.univ : Finset Bool) (fun b => if b then (0 : ℕ) else 1) 0 ∧
    ¬ Majority (Finset.univ : Finset Bool) (fun b => if b then (0 : ℕ) else 1) 1 := by
  have h0 : (Finset.univ.filter
      (fun b : Bool => (if b then (0 : ℕ) else 1) = 0)) = {true} := by
    ext b
    cases b <;> simp
  have h1 : (Finset.univ.filter
      (fun b : Bool => (if b then (0 : ℕ) else 1) = 1)) = {false} := by
    ext b
    cases b <;> simp
  constructor
  · intro h
    unfold Majority at h
    rw [h0] at h
    simp at h
  · intro h
    unfold Majority at h
    rw [h1] at h
    simp at h

/-- 所有参考投同一个错值 ⇒ 该错值是严格多数（共模失效）。 -/
theorem majority_all_of_const (s : Finset ι) (vote : ι → V) (w : V)
    (hs : s.Nonempty) (h : ∀ i ∈ s, vote i = w) : Majority s vote w := by
  unfold Majority
  have hfilter : (s.filter fun i => vote i = w) = s := by
    apply Finset.filter_true_of_mem
    intro i hi
    exact h i hi
  rw [hfilter]
  have hpos : 0 < s.card := Finset.card_pos.mpr hs
  omega

/-- 校准守卫：故障数不超过 `f_max` 且 `R > 2 f_max` ⇒ 干净参考严格多于故障。 -/
theorem clean_majority_of_fmax {R f fmax : ℕ} (hf : f ≤ fmax) (hguard : 2 * fmax < R) :
    f < R - f := by
  omega

/-- 安全方向：故障数不超过上界且 `2 f_max < R` ⇒ 错值不可能是严格多数。

`Majority` 要求 `2·(错值票数) > R`；本引理给出该式在计数上界下不成立，
因此"认证通过"不可能落在错值上（与 `majority_unique` 合用得唯一真值）。 -/
theorem wrong_not_majority_of_fmax {R f fmax : ℕ} (hf : f ≤ fmax)
    (hguard : 2 * fmax < R) : ¬ 2 * f > R := by
  omega

/-- 分位校准的确定性核心：若经验分布在 `k` 处至少 `1-α+ε`，且经验分布与
真实分布在该点相差不超过 `ε`，则真实分布在 `k` 处至少 `1-α`。

DKW 不等式给出"以 ≥1-δ 的概率 `|F_n(k)-F(k)| ≤ ε`"；本引理只负责把该事件
与经验分位的选择拼成结论（算术部分，不含测度）。 -/
theorem quantile_calibration_sound {Fn F α ε : ℝ} (hdev : Fn - ε ≤ F)
    (hk : 1 - α + ε ≤ Fn) : 1 - α ≤ F := by
  linarith

/-- 有限样本空间上的失败率传递：坏配置占比 ≤ `a/b`，且每次错认证都发生在
坏配置上，则错认证占比 ≤ `a/b`。

这是把"校准置信度"转成"认证错误率"的一步：`bad` = 故障数超过 `f_max`
的配置，`cert` = 认证了错值的配置，`hsub` 由 `wrong_not_majority_of_fmax`
提供。只做有限计数，不涉及概率测度。 -/
theorem bad_fraction_transfer {Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (bad cert : Ω → Prop) [DecidablePred bad] [DecidablePred cert]
    (hsub : ∀ ω, cert ω → bad ω) (b a : ℕ)
    (hbound : (Finset.univ.filter bad).card * b
      ≤ a * (Finset.univ : Finset Ω).card) :
    (Finset.univ.filter cert).card * b
      ≤ a * (Finset.univ : Finset Ω).card := by
  have hle : (Finset.univ.filter cert).card ≤ (Finset.univ.filter bad).card := by
    refine Finset.card_le_card ?_
    intro ω hω
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hω ⊢
    exact hsub ω hω
  exact le_trans (Nat.mul_le_mul_right b hle) hbound

end ReferenceMajority
