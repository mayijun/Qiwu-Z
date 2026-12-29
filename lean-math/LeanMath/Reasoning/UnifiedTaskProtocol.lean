import Mathlib
import LeanMath.Encoder.MaskedJepaLoss
import LeanMath.Reasoning.SharedZAlgebra
import LeanMath.Reasoning.FourTaskComposition

/-!
# 统一条件预测任务协议（P1+P3）的有限代数边界

对应 `math/dev.md` §2.2.325。只证明有限集合/有限和与掩码代数命题：

* U1：masked 归约只依赖 active 集、空目标零旁路与正计数；
* U2：非负逐位置损失/权重下任务与总损失非负；正权重下零损失 iff 各 active 位置损失为零；
* U3：目标空间 `z` / `obs` 可加分解，无隐式跨空间平均；
* U4：按权重归一化的嵌套任务均值与 token 加权均值在 active 计数相等时相等，
  计数不等时有显式 witness；
* U5：多流输入下可见位相同时 mask 后输入、确定性编码器输出相同（预测模式无标签泄漏）；
* U6：`reconstruct` 与 `predict` 模式必须区分；预测模式监督位不得出现在输入可见位；
* U7：共享算子下显式任务上下文严格降低共享步风险（复用 FourTaskComposition）；
  条件槽与监督集不交；
* U8：所有任务目标为空时总损失为零；
* U9：梯度累积等计数与全窗口 token 均值一致，计数不等时不等（复用 MaskedJepaLoss）；
* U10：任务分组重排不改变总损失；新增任务只增加自身项，旧任务项不变。

边界：只证有限求和、掩码划分与协议不变性；不证优化动力学、收敛、跨模态对齐、
反塌缩、生成质量、T2I 语义或新模态自动迁移收益。
-/

namespace UnifiedTaskProtocol

open Finset

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-! ## 基本任务损失 -/

/-- 任务的 active 目标位置集合。 -/
def activeSet (a : ι → Bool) : Finset ι := Finset.univ.filter (fun i => a i = true)

/-- active 目标位置计数。 -/
def taskCount (a : ι → Bool) : ℕ := (activeSet a).card

lemma taskCount_eq_targetCount (a : ι → Bool) :
    taskCount a = MaskedJepaLoss.targetCount (fun _ => true) a := by
  unfold taskCount activeSet MaskedJepaLoss.targetCount MaskedJepaLoss.active
  simp

/-- 单任务 masked 均值损失；`taskLoss` 直接复用 `MaskedJepaLoss.maskedMean`。 -/
noncomputable def taskLoss (a : ι → Bool) (ℓ : ι → ℝ) : ℝ :=
  MaskedJepaLoss.maskedMean (fun _ => true) a ℓ

lemma taskLoss_eq_maskedMean (a : ι → Bool) (ℓ : ι → ℝ) :
    taskLoss a ℓ = MaskedJepaLoss.maskedMean (fun _ => true) a ℓ := rfl

/-! ## U1：masked 归约只依赖 active 集 -/

theorem U1_congr_on_active (a : ι → Bool) (ℓ ℓ' : ι → ℝ)
    (h : ∀ i, a i = true → ℓ i = ℓ' i) : taskLoss a ℓ = taskLoss a ℓ' := by
  rw [taskLoss_eq_maskedMean, taskLoss_eq_maskedMean]
  apply MaskedJepaLoss.maskedMean_congr_on_active
  intro i _ ht
  exact h i ht

theorem U1_empty_zero (a : ι → Bool) (ℓ : ι → ℝ)
    (h : ∀ i, a i = false) : taskLoss a ℓ = 0 := by
  rw [taskLoss_eq_maskedMean]
  have hcount : MaskedJepaLoss.targetCount (fun _ => true) a = 0 := by
    rw [← taskCount_eq_targetCount]
    unfold taskCount activeSet
    apply Finset.card_eq_zero.mpr
    apply Finset.eq_empty_of_forall_notMem
    intro i hi
    simp [h i] at hi
  exact MaskedJepaLoss.maskedMean_zero_of_count_zero (fun _ => true) a ℓ hcount

theorem U1_count_pos (a : ι → Bool) (h : ∃ i, a i = true) :
    0 < MaskedJepaLoss.targetCount (fun _ => true) a := by
  rcases h with ⟨i, hi⟩
  apply MaskedJepaLoss.targetCount_pos_of_exists
  exact ⟨i, by simp [hi]⟩

/-! ## U2：非负性与零损失刻画 -/

lemma taskLoss_nonneg (a : ι → Bool) (ℓ : ι → ℝ)
    (hℓ : ∀ i, 0 ≤ ℓ i) : 0 ≤ taskLoss a ℓ := by
  rw [taskLoss_eq_maskedMean]
  unfold MaskedJepaLoss.maskedMean
  split_ifs with hc
  · exact le_rfl
  · apply div_nonneg
    · unfold MaskedJepaLoss.targetSum
      exact Finset.sum_nonneg (fun i _ => hℓ i)
    · exact Nat.cast_nonneg _

lemma taskLoss_eq_zero_iff (a : ι → Bool) (ℓ : ι → ℝ)
    (hℓ : ∀ i, 0 ≤ ℓ i) :
    taskLoss a ℓ = 0 ↔ ∀ i, a i = true → ℓ i = 0 := by
  rw [taskLoss_eq_maskedMean]
  unfold MaskedJepaLoss.maskedMean
  by_cases hc : MaskedJepaLoss.targetCount (fun _ => true) a = 0
  · constructor
    · intro _ i hi
      exfalso
      have hpos := MaskedJepaLoss.targetCount_pos_of_exists
        (valid := fun _ => true) (target := a) ⟨i, by simp [hi]⟩
      omega
    · intro _
      simp [hc]
  · simp only [hc, ↓reduceIte]
    constructor
    · intro hzero i hi
      have hsum : MaskedJepaLoss.targetSum (fun _ => true) a ℓ = 0 := by
        have hden : (MaskedJepaLoss.targetCount (fun _ => true) a : ℝ) ≠ 0 := by
          exact_mod_cast hc
        rw [div_eq_zero_iff] at hzero
        exact hzero.resolve_right hden
      have hmem : i ∈ Finset.univ.filter
          (fun j => MaskedJepaLoss.active (fun _ => true) a j) := by
        simp [MaskedJepaLoss.active, hi]
      exact (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ.filter
          (fun j => MaskedJepaLoss.active (fun _ => true) a j))
        (f := ℓ) (fun j _ => hℓ j)).mp hsum i hmem
    · intro hall
      have hsum : MaskedJepaLoss.targetSum (fun _ => true) a ℓ = 0 := by
        unfold MaskedJepaLoss.targetSum
        apply Finset.sum_eq_zero
        intro j hj
        have haj : a j = true :=
          ((MaskedJepaLoss.mem_active (fun _ => true) a j).mp hj).2
        exact hall j haj
      simp [hsum]

/-! ## 多任务总损失、目标空间分解与归一化 -/

section Tasks

variable {τ : Type*} [Fintype τ] [DecidableEq τ]

/-- 多任务加权总损失 `L = Σ_t w_t L_t`。 -/
noncomputable def totalLoss (a : τ → ι → Bool) (ℓ : τ → ι → ℝ)
    (w : τ → ℝ) : ℝ :=
  ∑ t, w t * taskLoss (a t) (ℓ t)

/-- 只保留指定空间标签 `p` 的任务项。 -/
noncomputable def spacePart (p : τ → Bool) (a : τ → ι → Bool)
    (ℓ : τ → ι → ℝ) (w : τ → ℝ) : ℝ :=
  ∑ t, if p t then w t * taskLoss (a t) (ℓ t) else 0

theorem U2_total_nonneg (a : τ → ι → Bool) (ℓ : τ → ι → ℝ) (w : τ → ℝ)
    (hw : ∀ t, 0 ≤ w t) (hℓ : ∀ t i, 0 ≤ ℓ t i) :
    0 ≤ totalLoss a ℓ w := by
  unfold totalLoss
  exact Finset.sum_nonneg (fun t _ =>
    mul_nonneg (hw t) (taskLoss_nonneg (a t) (ℓ t) (hℓ t)))

theorem U2_total_eq_zero_iff (a : τ → ι → Bool) (ℓ : τ → ι → ℝ)
    (w : τ → ℝ) (hw : ∀ t, 0 ≤ w t) (hℓ : ∀ t i, 0 ≤ ℓ t i) :
    totalLoss a ℓ w = 0 ↔
      ∀ t, 0 < w t → ∀ i, a t i = true → ℓ t i = 0 := by
  constructor
  · intro hzero t hwt i hi
    have hterm_nonneg : ∀ s, 0 ≤ w s * taskLoss (a s) (ℓ s) :=
      fun s => mul_nonneg (hw s) (taskLoss_nonneg (a s) (ℓ s) (hℓ s))
    have hterm : w t * taskLoss (a t) (ℓ t) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ)
        (f := fun s => w s * taskLoss (a s) (ℓ s))
        (fun s _ => hterm_nonneg s)).mp hzero t (Finset.mem_univ t)
    have hwt_ne : w t ≠ 0 := ne_of_gt hwt
    have htl : taskLoss (a t) (ℓ t) = 0 := by
      rcases mul_eq_zero.mp hterm with h | h
      · exact absurd h hwt_ne
      · exact h
    exact (taskLoss_eq_zero_iff (a t) (ℓ t) (hℓ t)).mp htl i hi
  · intro hall
    unfold totalLoss
    apply Finset.sum_eq_zero
    intro t _
    by_cases hwt : w t = 0
    · simp [hwt]
    · have hpos : 0 < w t := lt_of_le_of_ne (hw t) (Ne.symm hwt)
      have htl : taskLoss (a t) (ℓ t) = 0 :=
        (taskLoss_eq_zero_iff (a t) (ℓ t) (hℓ t)).mpr (hall t hpos)
      simp [htl]

theorem U3_space_additive (p : τ → Bool) (a : τ → ι → Bool)
    (ℓ : τ → ι → ℝ) (w : τ → ℝ) :
    totalLoss a ℓ w =
      spacePart p a ℓ w + spacePart (fun t => !p t) a ℓ w := by
  unfold totalLoss spacePart
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro t _
  cases h : p t <;> simp [h]

/-- 按权重归一化的嵌套任务均值。 -/
noncomputable def nestedTaskMean (mean w : τ → ℝ) : ℝ :=
  let W := ∑ t, w t
  if W = 0 then 0 else (∑ t, w t * mean t) / W

/-- token 加权均值：每任务权重乘其 token 计数。 -/
noncomputable def tokenWeightedMean (n mean w : τ → ℝ) : ℝ :=
  let total := ∑ t, w t * n t
  if total = 0 then 0 else (∑ t, w t * n t * mean t) / total

theorem U4_equal_counts (n mean w : τ → ℝ) (c : ℝ)
    (hn : ∀ t, n t = c) (hc : c ≠ 0) (hW : ∑ t, w t ≠ 0) :
    nestedTaskMean mean w = tokenWeightedMean n mean w := by
  unfold nestedTaskMean tokenWeightedMean
  have htotal : ∑ t, w t * n t = c * ∑ t, w t := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro t _
    rw [hn t, mul_comm]
  have hnum : ∑ t, w t * n t * mean t = c * ∑ t, w t * mean t := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro t _
    rw [hn t]
    ring
  rw [htotal, hnum]
  have hcW : c * ∑ t, w t ≠ 0 := mul_ne_zero hc hW
  simp only [hW, hcW, ↓reduceIte]
  field_simp [hc, hW]

theorem U4_unequal_counts_witness :
    nestedTaskMean (![0, 1] : Fin 2 → ℝ) (fun _ => 1) = (1 : ℝ) / 2 ∧
      tokenWeightedMean (![1, 100] : Fin 2 → ℝ) (![0, 1] : Fin 2 → ℝ)
        (fun _ => 1) = (100 : ℝ) / 101 := by
  constructor <;>
    norm_num [nestedTaskMean, tokenWeightedMean, Fin.sum_univ_two]

theorem U7_context_gain_strict (w d : τ → ℝ)
    (hW : FourTaskComposition.totalW w ≠ 0) (hw : ∀ i, 0 ≤ w i)
    (i j : τ) (hwi : 0 < w i) (hwj : 0 < w j) (hdij : d i ≠ d j) :
    0 < FourTaskComposition.sharedRisk w d (FourTaskComposition.meanD w d) ∧
      FourTaskComposition.gatedRisk w d d = 0 :=
  FourTaskComposition.L_E5_context_gain_strict w d hW hw i j hwi hwj hdij

/-- 条件槽与监督集不交。 -/
def ConditionDisjoint (sup cond : ι → Bool) : Prop :=
  ∀ i, sup i = true → cond i = false

theorem U7_condition_not_supervised (sup cond : ι → Bool)
    (h : ConditionDisjoint sup cond) (i : ι) (hi : sup i = true) :
    cond i = false := h i hi

theorem U8_all_tasks_empty_zero (a : τ → ι → Bool) (ℓ : τ → ι → ℝ)
    (w : τ → ℝ) (h : ∀ t i, a t i = false) : totalLoss a ℓ w = 0 := by
  unfold totalLoss
  apply Finset.sum_eq_zero
  intro t _
  have ht : taskLoss (a t) (ℓ t) = 0 := U1_empty_zero (a t) (ℓ t) (h t)
  simp [ht]

theorem U10_legacy_regroup (p : τ → Bool) (a : τ → ι → Bool)
    (ℓ : τ → ι → ℝ) (w : τ → ℝ) :
    totalLoss a ℓ w =
      spacePart p a ℓ w + spacePart (fun t => !p t) a ℓ w :=
  U3_space_additive p a ℓ w

/-- 新增一个任务（`none`）只增加自身项；旧任务（`some t`）项不变。 -/
theorem U10_add_task_decomp
    (a : Option τ → ι → Bool) (ℓ : Option τ → ι → ℝ) (w : Option τ → ℝ) :
    totalLoss a ℓ w =
      totalLoss (fun t => a (some t)) (fun t => ℓ (some t))
        (fun t => w (some t)) +
        w none * taskLoss (a none) (ℓ none) := by
  unfold totalLoss
  rw [Fintype.sum_option]
  ring

theorem U10_old_tasks_invariant
    (a : Option τ → ι → Bool) (ℓ : Option τ → ι → ℝ) (w : Option τ → ℝ) :
    totalLoss a ℓ w - w none * taskLoss (a none) (ℓ none) =
      totalLoss (fun t => a (some t)) (fun t => ℓ (some t))
        (fun t => w (some t)) := by
  rw [U10_add_task_decomp]
  ring

end Tasks

/-! ## U5：多流输入的掩码独立性 -/

section Leakage

variable {M α β : Type*} [Fintype M] [DecidableEq M] {n : ℕ}

theorem U5_multi_stream_mask_independent
    (rawX rawY : M → Fin n → α) (mask : M → Fin n → Bool) (maskToken : α)
    (h : ∀ m j, mask m j = false → rawX m j = rawY m j) :
    (fun m => SharedZAlgebra.applyMask (rawX m) (mask m) maskToken)
      = (fun m => SharedZAlgebra.applyMask (rawY m) (mask m) maskToken) := by
  funext m
  exact SharedZAlgebra.applyMask_independent_of_target_labels
    (rawX m) (rawY m) (mask m) maskToken
    (fun j hj => h m j (by simpa using hj))

theorem U5_multi_stream_encoder_independent
    (E : (M → Fin n → α) → β)
    (rawX rawY : M → Fin n → α) (mask : M → Fin n → Bool) (maskToken : α)
    (h : ∀ m j, mask m j = false → rawX m j = rawY m j) :
    E (fun m => SharedZAlgebra.applyMask (rawX m) (mask m) maskToken)
      = E (fun m => SharedZAlgebra.applyMask (rawY m) (mask m) maskToken) := by
  rw [U5_multi_stream_mask_independent rawX rawY mask maskToken h]

end Leakage

/-! ## U6：reconstruct 与 predict 模式边界 -/

inductive TaskMode
  | reconstruct
  | predict
  deriving DecidableEq, Repr

/-- 预测模式要求监督位不在输入可见位；重建模式允许同观测经 Z 恒等重建。 -/
def LeakFree (mode : TaskMode) (visible sup : ι → Bool) : Prop :=
  mode = TaskMode.reconstruct ∨ ∀ i, sup i = true → visible i = false

theorem U6_predict_disjoint (visible sup : ι → Bool)
    (h : LeakFree TaskMode.predict visible sup) :
    ∀ i, sup i = true → visible i = false := by
  rcases h with h | h
  · cases h
  · exact h

theorem U6_mode_witness :
    LeakFree TaskMode.reconstruct (fun _ : Fin 1 => true) (fun _ : Fin 1 => true) ∧
      ¬ LeakFree TaskMode.predict (fun _ : Fin 1 => true) (fun _ : Fin 1 => true) := by
  constructor
  · left
    rfl
  · intro h
    rcases h with h | h
    · cases h
    · have hbad := h (0 : Fin 1) rfl
      simp at hbad

/-! ## U9：梯度累积等计数条件（复用 MaskedJepaLoss） -/

section Accumulation

theorem U9_equal_counts_microbatch_eq_global (g : ℕ) (hg : 0 < g) (c : ℝ)
    (hc : c ≠ 0) (mean : Fin g → ℝ) :
    MaskedJepaLoss.microbatchAverage mean =
      MaskedJepaLoss.globalTokenMean (fun _ => c) (fun k => c * mean k) :=
  MaskedJepaLoss.microbatchAverage_eq_globalTokenMean_of_equal_counts hg c hc mean

theorem U9_unequal_counts_witness :
    MaskedJepaLoss.microbatchAverage (![0, 1] : Fin 2 → ℝ) ≠
      MaskedJepaLoss.globalTokenMean (![1, 100] : Fin 2 → ℝ)
        (![0, 100] : Fin 2 → ℝ) :=
  MaskedJepaLoss.unequal_counts_microbatchAverage_ne_globalTokenMean

end Accumulation

end UnifiedTaskProtocol
