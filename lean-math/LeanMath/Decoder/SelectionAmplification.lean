import LeanMath.Decoder.VerifierSearchedGeneration

/-! # 非局部候选的验证器选择（DEV，未实现）

对应 `math/dev.md` §3.23。复用 `VerifierSearchedGeneration` 的 soft 权重与带权均值：

* `softWeight_pos`：soft 权重严格为正；
* `softWeight_ratio`：`w_a / w_b = exp((ℓ_b - ℓ_a)/τ)`——选择对验证器差异做指数倾斜；
* `weightedMean_eq_of_const`：候选损失全相等时带权均值等于该常数（零展布 ⇒ 零选择增益）；
* `weightedMean_le_of_isMax`：带权均值不超过最大候选；
* `weightedMean_sub_min_le_range`：选择增益不超过候选损失极差（展布是选择信号的上界）。

**不覆盖**：真实 flow 采样、验证器噪声、选择偏差、Adam 动力学、B=1/g=4、
语义、泛化或训练收益。
-/

open scoped BigOperators

namespace SelectionAmplification

open VerifierSearchedGeneration

variable {K : ℕ}

lemma softWeight_pos (τ : ℝ) (ℓ : Fin K → ℝ) (k : Fin K) :
    0 < softWeight τ ℓ k := by
  unfold softWeight
  have hpos : 0 < ∑ j, Real.exp (-(ℓ j) / τ) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨k, Finset.mem_univ k⟩
  exact div_pos (Real.exp_pos _) hpos

/-- 选择权重比等于验证器损失的指数倾斜。 -/
lemma softWeight_ratio (τ : ℝ) (ℓ : Fin K → ℝ) (a b : Fin K) (hτ : τ ≠ 0) :
    softWeight τ ℓ a / softWeight τ ℓ b = Real.exp ((ℓ b - ℓ a) / τ) := by
  have h1 : softWeight τ ℓ a / softWeight τ ℓ b
      = Real.exp (-(ℓ a) / τ) / Real.exp (-(ℓ b) / τ) := by
    unfold softWeight
    have hS : (∑ j, Real.exp (-(ℓ j) / τ)) ≠ 0 :=
      (Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨a, Finset.mem_univ a⟩).ne'
    exact div_div_div_cancel_right₀ hS _ _
  rw [h1, ← Real.exp_sub]
  congr 1
  field_simp [hτ]
  ring

/-- 候选损失全相等时，带权均值等于该常数（零展布 ⇒ 零选择增益）。 -/
lemma weightedMean_eq_of_const (w ℓ : Fin K → ℝ) (c : ℝ)
    (h : ∀ k, ℓ k = c) (hw1 : ∑ k, w k = 1) :
    weightedMean w ℓ = c := by
  unfold weightedMean
  calc ∑ k, w k * ℓ k = ∑ k, w k * c := by
        apply Finset.sum_congr rfl
        intro k _
        rw [h k]
    _ = c := by
        rw [← Finset.sum_mul, hw1, one_mul]

/-- 带权均值不超过最大候选。 -/
lemma weightedMean_le_of_isMax (w ℓ : Fin K → ℝ) (kmax : Fin K)
    (hmax : ∀ k, ℓ k ≤ ℓ kmax) (hw0 : ∀ k, 0 ≤ w k)
    (hw1 : ∑ k, w k = 1) :
    weightedMean w ℓ ≤ ℓ kmax := by
  unfold weightedMean
  calc ∑ k, w k * ℓ k ≤ ∑ k, w k * ℓ kmax := by
        apply Finset.sum_le_sum
        intro k _
        exact mul_le_mul_of_nonneg_left (hmax k) (hw0 k)
    _ = ℓ kmax := by
        rw [← Finset.sum_mul, hw1, one_mul]

/-- 选择增益不超过候选损失极差；展布是选择信号的上界。 -/
lemma weightedMean_sub_min_le_range (w ℓ : Fin K → ℝ) (kmin kmax : Fin K)
    (hmin : ∀ k, ℓ kmin ≤ ℓ k) (hmax : ∀ k, ℓ k ≤ ℓ kmax)
    (hw0 : ∀ k, 0 ≤ w k) (hw1 : ∑ k, w k = 1) :
    weightedMean w ℓ - ℓ kmin ≤ ℓ kmax - ℓ kmin := by
  have hlow : ℓ kmin ≤ weightedMean w ℓ :=
    weightedMean_ge_of_isMin w ℓ kmin hmin hw0 hw1
  have hhigh : weightedMean w ℓ ≤ ℓ kmax :=
    weightedMean_le_of_isMax w ℓ kmax hmax hw0 hw1
  linarith

end SelectionAmplification
