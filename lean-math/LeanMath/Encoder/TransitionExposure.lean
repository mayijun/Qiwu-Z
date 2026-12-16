import Mathlib

/-! # 转移条件的信息暴露边界（DEV §2.2.177）

最小有限事实：

1. 同一上下文有两个不同未来时，任何上下文无关的确定性平方损失预测都有
   不可约风险；最优常数是两个未来的加权中点。
2. 若 transition 条件能区分两个未来，条件预测可以达到零风险。
3. 完全忽略条件变量的模型对条件 shuffle 不敏感；反之，一个显式 witness
   表明配对正确时零误差、交换条件后严格变差。
4. 相同文本条件可以对应不同连续未来，因此 text-only 一般不能替代连续
   transition 变量。

这些命题不证明真实编码器/FDM 会使用条件变量、不证明低 FDM 风险等价于
物理动作可辨识、不证明连续低维向量具有有限记忆容量，也不覆盖优化、泛化、
语言语义、噪声、B=1 训练稳定性或闭环控制。
-/

namespace TransitionExposure

noncomputable section

/-- 同一上下文下两个未来的混合平方风险。`p` 是未来 `y₀` 的权重。 -/
def mixedRisk (p y0 y1 a : ℝ) : ℝ :=
  p * (a - y0) ^ 2 + (1 - p) * (a - y1) ^ 2

/-- 加权中点。 -/
def mixtureMean (p y0 y1 : ℝ) : ℝ := p * y0 + (1 - p) * y1

/-- 两点分布的条件方差。 -/
def mixtureVariance (p y0 y1 : ℝ) : ℝ := p * (1 - p) * (y1 - y0) ^ 2

/-- 平方风险的偏差—方差分解；这里没有使用概率测度，只是有限加权恒等式。 -/
theorem mixedRisk_decomp (p y0 y1 a : ℝ) :
    mixedRisk p y0 y1 a =
      (a - mixtureMean p y0 y1) ^ 2 + mixtureVariance p y0 y1 := by
  unfold mixedRisk mixtureMean mixtureVariance
  ring

/-- 无 transition 条件时，任何预测的风险至少为不可约的两点方差。 -/
theorem mixedRisk_lower_bound (p y0 y1 a : ℝ) :
    mixtureVariance p y0 y1 ≤ mixedRisk p y0 y1 a := by
  rw [mixedRisk_decomp]
  exact le_add_of_nonneg_left (sq_nonneg _)

/-- 加权中点达到该下界。 -/
theorem mixedRisk_at_mean (p y0 y1 : ℝ) :
    mixedRisk p y0 y1 (mixtureMean p y0 y1) = mixtureVariance p y0 y1 := by
  rw [mixedRisk_decomp]
  simp

/-- 两个未来都有正权重且不同，则不可约风险严格为正。 -/
theorem mixedRisk_strictly_positive_of_distinct_futures
    {p y0 y1 : ℝ} (hp0 : 0 < p) (hp1 : p < 1) (hy : y0 ≠ y1)
    (a : ℝ) : 0 < mixedRisk p y0 y1 a := by
  have h1p : 0 < 1 - p := sub_pos.mpr hp1
  have hne : y1 - y0 ≠ 0 := sub_ne_zero.mpr (Ne.symm hy)
  have hvar : 0 < mixtureVariance p y0 y1 := by
    unfold mixtureVariance
    exact mul_pos (mul_pos hp0 h1p) (sq_pos_of_ne_zero hne)
  exact lt_of_lt_of_le hvar (mixedRisk_lower_bound p y0 y1 a)

/-- 两个 transition 分支分别预测时的风险。 -/
def conditionalRisk (p y0 y1 a0 a1 : ℝ) : ℝ :=
  p * (a0 - y0) ^ 2 + (1 - p) * (a1 - y1) ^ 2

/-- 两个分支都预测正确未来时风险为零。 -/
theorem conditionalRisk_zero_of_correct (p y0 y1 : ℝ) :
    conditionalRisk p y0 y1 y0 y1 = 0 := by
  simp [conditionalRisk]

/-- 若两个分支被迫使用同一个预测，就退回上下文无关的混合风险。 -/
theorem conditionalRisk_same_prediction (p y0 y1 a : ℝ) :
    conditionalRisk p y0 y1 a a = mixedRisk p y0 y1 a := rfl

/-- 条件正确可到零，而任何单一预测在不同未来前严格为正。 -/
theorem conditional_separation_witness :
    conditionalRisk (1 / 2) 0 2 0 2 = 0 ∧
      0 < mixedRisk (1 / 2) 0 2 1 := by
  constructor
  · norm_num [conditionalRisk]
  · norm_num [mixedRisk]

/-- 完全忽略 q 的预测器：无论 q 如何变化，输出都等于 a。 -/
def qBlindPredictor (a _q : ℝ) : ℝ := a

/-- q-blind 预测器的单样本风险与条件值无关。 -/
theorem qBlind_risk_independent_of_q (a q y : ℝ) :
    (qBlindPredictor a q - y) ^ 2 = (a - y) ^ 2 := rfl

/-- q-blind 模型在同一配对集合上不会仅因 q 被置换而改变逐行风险。 -/
theorem qBlind_sum_permutation_invariant {ι : Type*} (s : Finset ι)
    (a y : ι → ℝ) (q q' : ι → ℝ) :
    ∑ i ∈ s, (qBlindPredictor (a i) (q i) - y i) ^ 2 =
      ∑ i ∈ s, (qBlindPredictor (a i) (q' i) - y i) ^ 2 := by
  apply Finset.sum_congr rfl
  intro i _hi
  exact qBlind_risk_independent_of_q (a i) (q i) (y i) |>.trans
    (qBlind_risk_independent_of_q (a i) (q' i) (y i)).symm

/-- 显式使用 q 的预测器 `f(q)=2q`：q 与未来正确配对时零误差，
    交换两个 q 后两行误差平方和为 8（未平均）。 -/
theorem aligned_q_zero_shuffled_positive :
    (2 * (0 : ℝ) - 0) ^ 2 + (2 * (1 : ℝ) - 2) ^ 2 = 0 ∧
      (2 * (1 : ℝ) - 0) ^ 2 + (2 * (0 : ℝ) - 2) ^ 2 = 8 := by
  constructor <;> norm_num

/-- 文本条件相同并不排除不同连续未来；text-only 单一预测仍有正风险。 -/
theorem same_text_different_continuous_futures
    {p y0 y1 s0 s1 : ℝ} (_hs : s0 = s1) (hp0 : 0 < p) (hp1 : p < 1)
    (hy : y0 ≠ y1) (f : ℝ → ℝ) :
    0 < mixedRisk p y0 y1 (f s0) := by
  subst s1
  exact mixedRisk_strictly_positive_of_distinct_futures hp0 hp1 hy (f s0)

/-- 一个实数值 q 可以区分两个未来；因此“连续、低维”本身不是有限容量证明，
    也不是防止目标端点泄漏的充分条件。这里只给出两点 witness，不讨论任意
    有限集合插值或真实编码器的信息论容量。 -/
theorem scalar_q_separates_two_futures :
    (0 : ℝ) ≠ 1 ∧ (2 * (0 : ℝ)) = 0 ∧ (2 * (1 : ℝ)) = 2 := by
  norm_num

end

end TransitionExposure
