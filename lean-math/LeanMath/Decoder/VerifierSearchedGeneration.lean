import Mathlib

/-! # 验证器搜索的条件生成（VSCG，DEV，未实现）

对应 `math/dev.md` §3.22。只覆盖有限代数：

* `softWeight_nonneg` / `softWeight_sum_one`：soft-min 权重非负且和为 1，
  因而搜索梯度是候选梯度的凸组合；
* `weightedMean_ge_of_isMin`：带权均值不低于最小候选，故 best-of-K 与
  soft-min 的训练损失下降不构成 one-shot 改善的证书；
* `paired_gap_le_oracle`：任意 proposal 的配对差不超过逐臂 oracle 上界，
  oracle 搜索是有效天花板；
* `zero_gap_of_same_residual`：两臂同残差时证书恒为零（源无关零模型）。

**不覆盖**：真实 token CE 的非线性、搜索噪声与选择偏差、Adam 动力学、
B=1/g=4、DDP/resume、语义、泛化或训练收益。
-/

open scoped BigOperators

namespace VerifierSearchedGeneration

variable {K d : ℕ}

/-- soft-min 权重：`w_k = exp(-ℓ_k/τ) / Σ_j exp(-ℓ_j/τ)`。 -/
noncomputable def softWeight (τ : ℝ) (ℓ : Fin K → ℝ) (k : Fin K) : ℝ :=
  Real.exp (-(ℓ k) / τ) / ∑ j, Real.exp (-(ℓ j) / τ)

lemma softWeight_nonneg (τ : ℝ) (ℓ : Fin K → ℝ) (k : Fin K) :
    0 ≤ softWeight τ ℓ k := by
  unfold softWeight
  have hpos : 0 < ∑ j, Real.exp (-(ℓ j) / τ) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨k, Finset.mem_univ k⟩
  exact div_nonneg (Real.exp_pos _).le hpos.le

lemma softWeight_sum_one (τ : ℝ) (ℓ : Fin K → ℝ) (k0 : Fin K) :
    ∑ k, softWeight τ ℓ k = 1 := by
  unfold softWeight
  rw [← Finset.sum_div]
  have hpos : 0 < ∑ j, Real.exp (-(ℓ j) / τ) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨k0, Finset.mem_univ k0⟩
  exact div_self hpos.ne'

/-- 有限候选上的带权均值。 -/
def weightedMean (w ℓ : Fin K → ℝ) : ℝ :=
  ∑ k, w k * ℓ k

lemma weightedMean_ge_of_isMin (w ℓ : Fin K → ℝ) (k0 : Fin K)
    (hmin : ∀ k, ℓ k0 ≤ ℓ k) (hw0 : ∀ k, 0 ≤ w k)
    (hw1 : ∑ k, w k = 1) :
    ℓ k0 ≤ weightedMean w ℓ := by
  unfold weightedMean
  calc ℓ k0 = ∑ k, w k * ℓ k0 := by
        rw [← Finset.sum_mul, hw1, one_mul]
    _ ≤ ∑ k, w k * ℓ k := by
        apply Finset.sum_le_sum
        intro k _
        exact mul_le_mul_of_nonneg_left (hmin k) (hw0 k)

/-- 同一目标下，任意 proposal 的配对差不超过逐臂 oracle 上界。 -/
lemma paired_gap_le_oracle (Lown Lshuf : (Fin d → ℝ) → ℝ)
    (aOwn aShuf mOwn mShuf : Fin d → ℝ)
    (hOwn : Lown mOwn ≤ Lown aOwn)
    (hShuf : Lshuf aShuf ≤ Lshuf mShuf) :
    Lshuf aShuf - Lown aOwn ≤ Lshuf mShuf - Lown mOwn := by
  linarith

/-- 两臂使用同一残差时，配对证书为零（源无关零模型）。 -/
lemma zero_gap_of_same_residual (L : (Fin d → ℝ) → ℝ) (a : Fin d → ℝ) :
    L a - L a = 0 :=
  sub_self _

end VerifierSearchedGeneration
