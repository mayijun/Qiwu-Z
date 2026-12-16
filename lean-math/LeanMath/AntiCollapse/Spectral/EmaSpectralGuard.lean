import LeanMath.AntiCollapse.Spectral.MinimumParticipationRatio

/-! # EMA 谱守卫：有限样本偏差的代数边界（DEV (10q)）

对应 `math/dev.md` (10q)：把单窗口样本谱换成跨 step EMA 二阶矩后，
守卫读数逼近总体谱、`r` 的可行域扩大。这里只证明两条与实现直接相关的
有限实数代数事实，不含概率、Wishart 分布、独立同分布假设或训练结论：

1. `pr_le_support_card`：非负谱的参与比不超过**非零谱个数**
   （Cauchy–Schwarz）。这是「居中样本协方差至多 `n-1` 个非零特征值」
   在谱层面的直接推论：`r` 超过支撑数时零集为空、hinge 恒正。
2. `inv_pr_orthogonal_zero_sum_increase`：与谱正交（`⟨λ,ε⟩=0`）且零和
   （`Σε=0`）的扰动使 `1/PR` **精确增加** `S(ε)/T²`，即 `PR` 严格减小。
   这是「估计噪声让样本 PR 系统性偏低」的代数机制：降低估计方差
   （EMA 的 `n_eff` 增大）即减小该项。

边界：不形式化矩阵→特征值映射、EMA 的独立性/有效样本量 `(2-β)/β`、
非平稳滞后、浮点协议、编码器梯度或任何实验收益；也不声称
「一般扰动一定降低 PR」（非正交扰动可升可降）。
-/

namespace MinimumParticipationRatio

open Finset BigOperators

noncomputable section

/-- 正谱的支撑（非零坐标）。 -/
def support {d : ℕ} (lam : Fin d → ℝ) : Finset (Fin d) :=
  Finset.univ.filter (fun i => 0 < lam i)

/-- 非负谱上，全和等于支撑上的和（支撑外坐标为 0）。 -/
theorem sum_eq_sum_support {d : ℕ} (lam : Fin d → ℝ)
    (hnonneg : ∀ i, 0 ≤ lam i) :
    ∑ i, lam i = ∑ i ∈ support lam, lam i := by
  symm
  refine Finset.sum_subset (Finset.subset_univ _) ?_
  intro i _ hi
  have hnot : ¬ 0 < lam i := by
    simpa [support] using hi
  exact le_antisymm (le_of_not_gt hnot) (hnonneg i)

/-- 非负谱上，平方和等于支撑上的平方和。 -/
theorem sum_sq_eq_sum_support_sq {d : ℕ} (lam : Fin d → ℝ)
    (hnonneg : ∀ i, 0 ≤ lam i) :
    ∑ i, lam i ^ 2 = ∑ i ∈ support lam, lam i ^ 2 := by
  symm
  refine Finset.sum_subset (Finset.subset_univ _) ?_
  intro i _ hi
  have hnot : ¬ 0 < lam i := by
    simpa [support] using hi
  have h0 : lam i = 0 := le_antisymm (le_of_not_gt hnot) (hnonneg i)
  simp [h0]

/-- `PR ≤ 非零谱个数`：`r` 超过支撑数时 `PR ≥ r` 的零集为空。 -/
theorem pr_le_support_card {d : ℕ} (lam : Fin d → ℝ)
    (hnonneg : ∀ i, 0 ≤ lam i) (hT : 0 < T lam) :
    participationRatio lam ≤ ((support lam).card : ℝ) := by
  have hSpos : 0 < S lam := S_pos_of_T_pos lam hT
  have hs : T lam = ∑ i ∈ support lam, lam i := sum_eq_sum_support lam hnonneg
  have hs2 : S lam = ∑ i ∈ support lam, lam i ^ 2 :=
    sum_sq_eq_sum_support_sq lam hnonneg
  have hcs : (∑ i ∈ support lam, lam i) ^ 2
      ≤ ((support lam).card : ℝ) * ∑ i ∈ support lam, lam i ^ 2 :=
    sq_sum_le_card_mul_sum_sq
  unfold participationRatio
  rw [div_le_iff₀ hSpos]
  simpa [hs, hs2] using hcs

/-- 和的平移：`T(λ+ε) = T λ + T ε`。 -/
theorem T_add {d : ℕ} (lam eps : Fin d → ℝ) :
    T (fun i => lam i + eps i) = T lam + T eps := by
  unfold T
  rw [Finset.sum_add_distrib]

/-- 平方和的平移展开：`S(λ+ε) = S λ + 2⟨λ,ε⟩ + S ε`。 -/
theorem S_add {d : ℕ} (lam eps : Fin d → ℝ) :
    S (fun i => lam i + eps i)
      = S lam + 2 * (∑ i, lam i * eps i) + S eps := by
  unfold S
  have h : ∀ i, (lam i + eps i) ^ 2 = lam i ^ 2 + 2 * (lam i * eps i) + eps i ^ 2 :=
    fun i => by ring
  simp only [h]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]

/-- **估计噪声使 PR 下偏**：若扰动与谱正交且零和，则

`1/PR(λ+ε) = 1/PR(λ) + S(ε)/T(λ)²`，

即 `PR` 精确减少（`S(ε)>0` 时严格）。这是「单窗口样本谱的 PR 系统性
低于总体谱」的代数机制；EMA 增大有效样本量就是压低 `S(ε)/T²` 这一项。 -/
theorem inv_pr_orthogonal_zero_sum_increase {d : ℕ} (lam eps : Fin d → ℝ)
    (_hT : T lam ≠ 0) (hsum : T eps = 0)
    (horth : ∑ i, lam i * eps i = 0) :
    S (fun i => lam i + eps i) / T (fun i => lam i + eps i) ^ 2
      = S lam / T lam ^ 2 + S eps / T lam ^ 2 := by
  rw [T_add, S_add, hsum, horth]
  simp only [mul_zero, add_zero]
  rw [add_div]

/-- **几何权重和**：`(1-ρ) ∑_{j<t} ρ^j = 1-ρ^t`。 -/
theorem geom_weighted_sum (ρ : ℝ) (t : ℕ) :
    (1 - ρ) * ∑ j ∈ Finset.range t, ρ ^ j = 1 - ρ ^ t := by
  induction t with
  | zero => simp
  | succ t ih =>
      rw [Finset.sum_range_succ, mul_add, ih, pow_succ]
      ring

/-- EWMA 一阶权重和 `W_t = ∑_{j<t} β(1-β)^j` 的闭式：`W_t = 1-(1-β)^t`。 -/
theorem ema_weight_sum (β : ℝ) (t : ℕ) :
    β * ∑ j ∈ Finset.range t, (1 - β) ^ j = 1 - (1 - β) ^ t := by
  have h := geom_weighted_sum (1 - β) t
  ring_nf at h ⊢
  exact h

/-- EWMA 平方权重和 `Q_t = β² ∑_{j<t}(1-β)^{2j}` 的闭式恒等式：

`β(2-β) ∑_{j<t}(1-β)^{2j} = 1-(1-β)^{2t}`，

故 `Q_t = β(1-(1-β)^{2t})/(2-β)`（`β≠0` 且 `β≠2`）。 -/
theorem ema_weight_sq_sum (β : ℝ) (t : ℕ) :
    β * (2 - β) * ∑ j ∈ Finset.range t, (1 - β) ^ (2 * j)
      = 1 - (1 - β) ^ (2 * t) := by
  have h := geom_weighted_sum ((1 - β) ^ 2) t
  have hpow : ∀ j : ℕ, ((1 - β) ^ 2) ^ j = (1 - β) ^ (2 * j) := by
    intro j
    rw [pow_mul]
  simp only [hpow] at h
  have hcoef : 1 - (1 - β) ^ 2 = β * (2 - β) := by ring
  rw [hcoef] at h
  exact h

end

end MinimumParticipationRatio
