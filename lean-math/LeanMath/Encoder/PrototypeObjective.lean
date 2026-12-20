import Mathlib

/-!
# 原型辅助目标在 B=1 下的塌缩与可估计性边界（DEV §2.2.242）

对应 math/dev.md §2.2.242 的有限数学核心：

1. softmax 对全体 logit 加同一标量不变（`softmax_shift_invariant`）；常数 logit
   给出均匀分布（`softmax_const`），零 logit 给出均匀分布。
2. 交叉熵 `crossEntropy q p = -Σ q_k log p_k`：one-hot 目标与 one-hot 预测重合时
   损失为 0（完全塌缩是全局最优）；均匀目标与均匀预测的交叉熵为 `log K > 0`。
3. 均匀目标 + 常数学生 logit 时 logit 梯度 `p - q = 0`（正损失零梯度驻点）；
   因此“全部样本落到同一原型”与“常数学生 / 均匀目标”都是塌缩驻点。
4. B=1 批内中心化退化为零（`singleton_centered_zero`）；单样本经验原型边际是
   one-hot（熵 0、dead count `K-1`），批内均匀性/中心化在 B=1 不可估计。
5. 中心化只减去与样本无关的向量：若全体样本 logit 相同，中心化后 logit 为零，
   teacher 目标变均匀，但学生常数 logit 在该目标下梯度为零（退化驻点）。

边界：只证明有限 K 类概率/交叉熵代数与 B=1 边际退化；不证明优化收敛、EMA 动力学、
Sinkhorn 收敛、白化效果、队列 staleness 偏差、encoder 梯度收益、检索泛化或训练收益；
也不证明原型头进入 Z 或语义正确。
-/

namespace PrototypeObjective

open Finset BigOperators
open scoped InnerProductSpace

noncomputable section

/-- 长度 K 的 softmax。 -/
def softmax {K : ℕ} (s : Fin K → ℝ) (k : Fin K) : ℝ :=
  Real.exp (s k) / ∑ j : Fin K, Real.exp (s j)

/-- `K > 0` 时 softmax 分母严格为正。 -/
theorem softmax_denom_pos {K : ℕ} (hK : 0 < K) (s : Fin K → ℝ) :
    0 < ∑ j : Fin K, Real.exp (s j) := by
  have : Nonempty (Fin K) := ⟨⟨0, hK⟩⟩
  exact Finset.sum_pos (fun j _ => Real.exp_pos (s j)) Finset.univ_nonempty

/-- 常数 logit 的 softmax 是均匀分布。 -/
theorem softmax_const {K : ℕ} (hK : 0 < K) (c : ℝ) (k : Fin K) :
    softmax (fun _ : Fin K => c) k = 1 / (K : ℝ) := by
  unfold softmax
  have hsum : ∑ j : Fin K, Real.exp c = (K : ℝ) * Real.exp c := by
    simp [Finset.sum_const, nsmul_eq_mul]
  rw [hsum]
  have hK' : (K : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hK)
  have hexp : Real.exp c ≠ 0 := ne_of_gt (Real.exp_pos c)
  field_simp [hK', hexp]

/-- 零 logit 的 softmax 是均匀分布。 -/
theorem softmax_zero {K : ℕ} (hK : 0 < K) (k : Fin K) :
    softmax (fun _ : Fin K => (0 : ℝ)) k = 1 / (K : ℝ) :=
  softmax_const hK 0 k

/-- softmax 对全体 logit 加同一标量不变。 -/
theorem softmax_shift_invariant {K : ℕ} (hK : 0 < K) (s : Fin K → ℝ) (a : ℝ) (k : Fin K) :
    softmax (fun j => s j + a) k = softmax s k := by
  unfold softmax
  have hsum : ∑ j : Fin K, Real.exp (s j + a) = Real.exp a * ∑ j : Fin K, Real.exp (s j) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro j _
    rw [Real.exp_add]
    ring
  rw [hsum, Real.exp_add]
  have hpos : ∑ j : Fin K, Real.exp (s j) ≠ 0 := ne_of_gt (softmax_denom_pos hK s)
  have hexpa : Real.exp a ≠ 0 := ne_of_gt (Real.exp_pos a)
  field_simp [hexpa, hpos]

/-- 交叉熵（以 logit 概率 `p` 为预测、`q` 为目标分布）。 -/
def crossEntropy {K : ℕ} (q p : Fin K → ℝ) : ℝ :=
  - ∑ k : Fin K, q k * Real.log (p k)

/-- one-hot 分布。 -/
def oneHot {K : ℕ} (kStar : Fin K) : Fin K → ℝ :=
  fun k => if k = kStar then 1 else 0

/-- K 类均匀分布。 -/
def uniformProb (K : ℕ) : Fin K → ℝ := fun _ => (1 : ℝ) / (K : ℝ)

/-- 使用熵（与 `crossEntropy p p` 同式）。 -/
def usageEntropy {K : ℕ} (p : Fin K → ℝ) : ℝ :=
  - ∑ k : Fin K, p k * Real.log (p k)

/-- logit 梯度（softmax + 交叉熵对 logits 的导数形式 `p - q`）。 -/
def logitGrad {K : ℕ} (q p : Fin K → ℝ) (k : Fin K) : ℝ := p k - q k

/-- one-hot 目标与 one-hot 预测重合时交叉熵为 0：完全塌缩是全局最优。 -/
theorem collapsed_oneHot_zero_loss {K : ℕ} (kStar : Fin K) :
    crossEntropy (oneHot kStar) (oneHot kStar) = 0 := by
  unfold crossEntropy oneHot
  refine neg_eq_zero.mpr ?_
  apply Finset.sum_eq_zero
  intro k _
  by_cases hk : k = kStar
  · subst hk
    simp
  · simp [hk]

/-- one-hot 边际的使用熵为 0。 -/
theorem usageEntropy_oneHot {K : ℕ} (kStar : Fin K) :
    usageEntropy (oneHot kStar) = 0 := by
  unfold usageEntropy
  rw [← collapsed_oneHot_zero_loss kStar]
  rfl

/-- 均匀分布的自交叉熵为 `log K`。 -/
theorem crossEntropy_uniform {K : ℕ} (hK : 0 < K) :
    crossEntropy (uniformProb K) (uniformProb K) = Real.log (K : ℝ) := by
  unfold crossEntropy uniformProb
  have hK' : (K : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hK)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  rw [nsmul_eq_mul]
  have hlog : Real.log (1 / (K : ℝ)) = - Real.log (K : ℝ) := by
    rw [one_div, Real.log_inv]
  rw [hlog]
  field_simp [hK']

/-- `K > 1` 时均匀分布的熵为正（`log K > 0`）。 -/
theorem crossEntropy_uniform_pos {K : ℕ} (hK : 1 < K) :
    0 < crossEntropy (uniformProb K) (uniformProb K) := by
  rw [crossEntropy_uniform (Nat.zero_lt_of_lt hK)]
  apply Real.log_pos
  exact_mod_cast hK

/-- 均匀目标 + 常数学生 logit：概率为均匀，logit 梯度 `p - q = 0`。 -/
theorem uniform_target_constant_student_grad_zero {K : ℕ} (hK : 0 < K) (c : ℝ) :
    ∀ k : Fin K, logitGrad (uniformProb K) (softmax (fun _ : Fin K => c)) k = 0 := by
  intro k
  unfold logitGrad uniformProb
  rw [softmax_const hK c k]
  ring

/-- 常数学生 logit 在均匀目标下是正损失零梯度驻点（`K > 1`）。 -/
theorem constant_student_uniform_target_stationary {K : ℕ} (hK : 1 < K) (c : ℝ) :
    (∀ k : Fin K, logitGrad (uniformProb K) (softmax (fun _ : Fin K => c)) k = 0) ∧
      0 < crossEntropy (uniformProb K) (uniformProb K) := by
  exact ⟨uniform_target_constant_student_grad_zero (Nat.zero_lt_of_lt hK) c,
    crossEntropy_uniform_pos hK⟩

/-- 列表均值（用于 B=1 批内中心化边界）。 -/
def listMean (xs : List ℝ) : ℝ := xs.sum / xs.length

theorem listMean_singleton (x : ℝ) : listMean [x] = x := by
  simp [listMean]

/-- B=1 批内中心化退化为零。 -/
theorem singleton_centered_zero (x : ℝ) : x - listMean [x] = 0 := by
  simp [listMean]

/-- 单样本经验原型边际：命中原型为 1、其余为 0。 -/
def empiricalProb {K : ℕ} (assign : List (Fin K)) (k : Fin K) : ℝ :=
  ((assign.filter (fun a => a = k)).length : ℝ) / (assign.length : ℝ)

theorem empiricalProb_singleton {K : ℕ} (kStar k : Fin K) :
    empiricalProb [kStar] k = if k = kStar then 1 else 0 := by
  unfold empiricalProb
  by_cases hk : k = kStar
  · subst hk
    simp
  · have hk' : ¬ kStar = k := fun h => hk h.symm
    simp [hk, hk']

/-- 单样本经验边际是 one-hot，因此其使用熵为 0。 -/
theorem empiricalProb_singleton_entropy_zero {K : ℕ} (kStar : Fin K) :
    usageEntropy (fun k => empiricalProb [kStar] k) = 0 := by
  have hfun : (fun k : Fin K => empiricalProb [kStar] k) = oneHot kStar := by
    funext k
    rw [empiricalProb_singleton]
    by_cases hk : k = kStar
    · simp [hk, oneHot]
    · simp [hk, oneHot]
  rw [hfun]
  exact usageEntropy_oneHot kStar

/-- 单样本经验边际的 dead prototype 数为 `K - 1`。 -/
theorem deadCount_singleton {K : ℕ} (kStar : Fin K) :
    (Finset.univ.filter (fun k : Fin K => empiricalProb [kStar] k = 0)).card = K - 1 := by
  have hfilter : Finset.univ.filter (fun k : Fin K => empiricalProb [kStar] k = 0) =
      Finset.univ.erase kStar := by
    ext k
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_erase]
    rw [empiricalProb_singleton]
    by_cases hk : k = kStar
    · simp [hk]
    · simp [hk]
  rw [hfilter, Finset.card_erase_of_mem (Finset.mem_univ kStar), Finset.card_univ,
    Fintype.card_fin]

/-- 全体样本 logit 相同且减去同一向量后为零时，teacher 目标退化为均匀。 -/
theorem centered_constant_logits_uniform_target {K : ℕ} (hK : 0 < K) (c : ℝ) (k : Fin K) :
    softmax (fun _ : Fin K => c - c) k = 1 / (K : ℝ) := by
  have hzero : (fun _ : Fin K => c - c) = (fun _ : Fin K => (0 : ℝ)) := by
    funext j
    ring
  rw [hzero]
  exact softmax_zero hK k

/-! ### 动态原型集（无固定 K）的有限命题

以下命题对应动态原型集结构：

1. one-hot 目标下，均匀/常数学生不是零梯度驻点；
2. 对偶价格在原型过用时降低其调整后 margin，并可把胜负翻转；
3. 近重复单位原型的合并误差受 `sqrt(2ε)` 控制；
4. 对价格加同一常数（如去均值）不改变任何 margin。

边界：只证明单样本 logit 梯度、margin 代数与有限维余弦扰动界；不证明
动态出生/合并策略的收敛、价格动力学稳定性、队列 staleness 或训练收益。
-/

/-- 对偶价格调整后的 margin：原型 `j` 相对 `k` 的分数差。 -/
def priceMargin {K : ℕ} (s b : Fin K → ℝ) (j k : Fin K) : ℝ :=
  (s j - b j) - (s k - b k)

/-- 对偶价格单步更新（只更新原型 `j`；全局均值平移不影响 margin）。 -/
def priceStep {K : ℕ} (u : Fin K → ℝ) (b : Fin K → ℝ) (η : ℝ) (j : Fin K) : Fin K → ℝ :=
  Function.update b j (b j + η * (u j - 1 / (K : ℝ)))

/-- one-hot 目标下，均匀/常数学生在目标类上的 logit 梯度为 `1/K - 1`。 -/
theorem oneHot_target_uniform_student_grad_target {K : ℕ} (hK : 0 < K) (c : ℝ)
    (kStar : Fin K) :
    logitGrad (oneHot kStar) (softmax (fun _ : Fin K => c)) kStar = 1 / (K : ℝ) - 1 := by
  unfold logitGrad
  rw [softmax_const hK c kStar]
  have hhot : oneHot kStar kStar = 1 := by simp [oneHot]
  rw [hhot]

/-- `K > 1` 时，one-hot 目标下均匀/常数学生在目标类上的梯度非零。 -/
theorem oneHot_target_uniform_student_grad_nonzero {K : ℕ} (hK : 1 < K) (c : ℝ)
    (kStar : Fin K) :
    logitGrad (oneHot kStar) (softmax (fun _ : Fin K => c)) kStar ≠ 0 := by
  rw [oneHot_target_uniform_student_grad_target (Nat.zero_lt_of_lt hK) c kStar]
  intro h
  have hKpos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast (Nat.zero_lt_of_lt hK)
  have hKne : (K : ℝ) ≠ 0 := ne_of_gt hKpos
  have hKne1 : (K : ℝ) ≠ 1 := by exact_mod_cast (ne_of_gt hK)
  field_simp [hKne] at h
  exact hKne1 (by linarith)

/-- 更一般地：均匀学生在任一目标质量不等于 `1/K` 的类上梯度非零。 -/
theorem uniform_student_grad_nonzero_of_target_ne_uniform {K : ℕ} (hK : 0 < K)
    (q : Fin K → ℝ) (k : Fin K) (hq : q k ≠ 1 / (K : ℝ)) :
    logitGrad q (softmax (fun _ : Fin K => (0 : ℝ))) k ≠ 0 := by
  unfold logitGrad
  rw [softmax_const hK 0 k]
  intro h
  exact hq (sub_eq_zero.mp h).symm

/-- 对价格加同一常数（如减去均值）不改变任何 margin。 -/
theorem priceMargin_add_const {K : ℕ} (s b : Fin K → ℝ) (c : ℝ) (j k : Fin K) :
    priceMargin s (fun i => b i + c) j k = priceMargin s b j k := by
  unfold priceMargin
  ring

/-- 更新原型 `j` 的价格后，`j` 相对 `k ≠ j` 的 margin 精确减少
`η * (u j - 1/K)`。 -/
theorem priceMargin_priceStep {K : ℕ} {j k : Fin K} (hjk : j ≠ k)
    (s b u : Fin K → ℝ) (η : ℝ) :
    priceMargin s (priceStep u b η j) j k
      = priceMargin s b j k - η * (u j - 1 / (K : ℝ)) := by
  unfold priceMargin priceStep
  have hkj : k ≠ j := Ne.symm hjk
  simp [Function.update, hkj]
  ring

/-- 若原型 `j` 过用（`u j > 1/K`）且 `η > 0`，更新价格后其相对 `k` 的 margin
严格下降。 -/
theorem priceMargin_priceStep_lt {K : ℕ} {j k : Fin K} (hjk : j ≠ k)
    (s b u : Fin K → ℝ) {η : ℝ} (hη : 0 < η) (hover : 1 / (K : ℝ) < u j) :
    priceMargin s (priceStep u b η j) j k < priceMargin s b j k := by
  rw [priceMargin_priceStep hjk s b u η]
  have hpos : 0 < η * (u j - 1 / (K : ℝ)) :=
    mul_pos hη (sub_pos.mpr hover)
  linarith

/-- 若过用带来的 margin 降幅大于原 margin，则更新后 `k` 严格胜过 `j`。 -/
theorem priceStep_flips_margin {K : ℕ} {j k : Fin K} (hjk : j ≠ k)
    (s b u : Fin K → ℝ) {η : ℝ}
    (h : priceMargin s b j k < η * (u j - 1 / (K : ℝ))) :
    priceMargin s (priceStep u b η j) j k < 0 := by
  rw [priceMargin_priceStep hjk s b u η]
  linarith

/-- 两个单位原型内积 `≥ 1 - ε` 时，平方距离不超过 `2ε`。 -/
theorem merge_dist_sq_le {d : ℕ} (p q : EuclideanSpace ℝ (Fin d))
    (hp : ‖p‖ = 1) (hq : ‖q‖ = 1) {ε : ℝ} (hε : 1 - ⟪p, q⟫_ℝ ≤ ε) :
    ‖p - q‖ ^ 2 ≤ 2 * ε := by
  have hinner_le : ⟪p, q⟫_ℝ ≤ 1 := by
    have h := abs_real_inner_le_norm p q
    rw [hp, hq, mul_one] at h
    exact (abs_le.mp h).2
  have hε0 : 0 ≤ ε := by linarith
  have hsq : ‖p - q‖ ^ 2 = 2 - 2 * ⟪p, q⟫_ℝ := by
    rw [norm_sub_sq_real, hp, hq]
    ring
  rw [hsq]
  linarith

/-- 近重复单位原型的合并对任意单位读出方向 `z` 的内积影响不超过
`sqrt(2ε)`。 -/
theorem merge_inner_diff_le_sqrt {d : ℕ} (p q z : EuclideanSpace ℝ (Fin d))
    (hp : ‖p‖ = 1) (hq : ‖q‖ = 1) (hz : ‖z‖ = 1) {ε : ℝ}
    (hε : 1 - ⟪p, q⟫_ℝ ≤ ε) :
    |⟪z, p⟫_ℝ - ⟪z, q⟫_ℝ| ≤ Real.sqrt (2 * ε) := by
  have hsq : ‖p - q‖ ^ 2 ≤ 2 * ε := merge_dist_sq_le p q hp hq hε
  have hε0 : 0 ≤ ε := by
    have hinner_le : ⟪p, q⟫_ℝ ≤ 1 := by
      have h := abs_real_inner_le_norm p q
      rw [hp, hq, mul_one] at h
      exact (abs_le.mp h).2
    linarith
  have hdist : ‖p - q‖ ≤ Real.sqrt (2 * ε) := by
    calc
      ‖p - q‖ = Real.sqrt (‖p - q‖ ^ 2) := (Real.sqrt_sq (norm_nonneg _)).symm
      _ ≤ Real.sqrt (2 * ε) := Real.sqrt_le_sqrt hsq
  have hinner : ⟪z, p⟫_ℝ - ⟪z, q⟫_ℝ = ⟪z, p - q⟫_ℝ := by
    rw [inner_sub_right]
  rw [hinner]
  calc
    |⟪z, p - q⟫_ℝ| ≤ ‖z‖ * ‖p - q‖ := abs_real_inner_le_norm _ _
    _ = ‖p - q‖ := by rw [hz, one_mul]
    _ ≤ Real.sqrt (2 * ε) := hdist

end

end PrototypeObjective
