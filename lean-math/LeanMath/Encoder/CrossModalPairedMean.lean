import Mathlib
import LeanMath.Encoder.FixedReadoutCentered

/-! # 跨模态配对残差目标：共模不能被用来冒充逐行对齐（DEV §2.2.112 S8）

C391 前的 caption 均值实验（λ=17、400 步）观察到：均值 MSE 下降、余弦上升，
但减批均值后的 i2t 检索仍在 chance。普通均值回归允许共同均值/尺度分量贡献损失下降。

本文件为**固定参考均值**的配对残差目标提供代数依据（μz 固定、μt = meanVec t）：

  `L_ref(z) = Σ_i ‖(z_i − μz) − (t_i − t̄)‖²`

它不需要 batch 内其他样本，因此 B=1 可算。

主要结果：

1. `ref_match_loss_zero`：取 `z_i = μz + (t_i − t̄)` 时损失为 0；
2. `ref_constant_loss_decomp`：常数解 `z_i ≡ c` 的损失分解为
   `n‖c − μz‖² + Σ_i‖t_i − t̄‖²`；
3. `ref_constant_at_ref`：取 `c = μz` 时常数解损失恰为文本均值的跨行能量；
4. `text_variance_pos_of_nontrivial`：若文本均值跨行不完全相同，该能量严格为正；
5. `matching_beats_every_constant`：此时任一常数 z 的损失都严格大于匹配解的 0。

因此当文本跨行有变化时，**任何常数 z 都不可能是该目标的全局最优**。这只排除
“常数/共模冒充配对”的全局解，不排除 SGD 停在非最优配对解、不证明检索泛化、
不证明 token–词对应，也不涉及参数空间（共享 proj）的优化干扰。μz 固定是必要条件：
若允许 μz 随 z 自由移动，它会重新吸收共同均值分量。 -/

namespace CrossModalPairedMean

open scoped InnerProductSpace BigOperators

variable {E : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

variable {n : ℕ} [NeZero n]

open FixedReadoutCentered (meanVec meanVec_const meanVec_sub sum_sub_meanVec
  sum_sq_mean_decomp)

/-- 文本均值的去中心族跨行求和为零。 -/
theorem text_centered_zeroSum (t : Fin n → E) :
    ∑ i, (t i - meanVec t) = 0 :=
  sum_sub_meanVec t

/-- 去中心文本族的均值为零。 -/
theorem meanVec_text_centered (t : Fin n → E) :
    meanVec (fun i => t i - meanVec t) = 0 := by
  rw [meanVec_sub, meanVec_const, sub_self]

/-- S8-a：逐行匹配解的损失为 0。 -/
theorem ref_match_loss_zero (μz : E) (t : Fin n → E) :
    ∑ i, ‖((μz + (t i - meanVec t)) - μz) - (t i - meanVec t)‖ ^ 2 = 0 := by
  apply Finset.sum_eq_zero
  intro i _
  simp

/-- S8-b：常数 z=c 时，共同偏移 `c−μz` 与文本去中心能量正交分解。 -/
theorem ref_constant_loss_decomp (μz c : E) (t : Fin n → E) :
    ∑ i, ‖(c - μz) - (t i - meanVec t)‖ ^ 2
      = (n : ℝ) * ‖c - μz‖ ^ 2 + ∑ i, ‖t i - meanVec t‖ ^ 2 := by
  set d := c - μz with hd
  set tc := fun i => t i - meanVec t with htc
  have h := sum_sq_mean_decomp (fun i => d - tc i)
  have hmean : meanVec (fun i => d - tc i) = d := by
    rw [meanVec_sub, meanVec_const, meanVec_text_centered, sub_zero]
  rw [hmean] at h
  have hterm : ∀ i, ‖(d - tc i) - d‖ ^ 2 = ‖tc i‖ ^ 2 := by
    intro i
    have hsplit : (d - tc i) - d = -(tc i) := by abel
    rw [hsplit, norm_neg]
  simp_rw [hterm] at h
  exact h

/-- S8-c：取 c=μz 时，常数解损失恰为文本去中心能量。 -/
theorem ref_constant_at_ref (μz : E) (t : Fin n → E) :
    ∑ i, ‖(μz - μz) - (t i - meanVec t)‖ ^ 2
      = ∑ i, ‖t i - meanVec t‖ ^ 2 := by
  rw [ref_constant_loss_decomp μz μz t]
  simp

/-- S8-d：若文本族至少有一行偏离其均值，则去中心能量严格为正。 -/
theorem text_variance_pos_of_nontrivial (t : Fin n → E)
    (i : Fin n) (hi : t i ≠ meanVec t) :
    0 < ∑ j, ‖t j - meanVec t‖ ^ 2 := by
  have hnonneg : ∀ j ∈ Finset.univ, 0 ≤ ‖t j - meanVec t‖ ^ 2 :=
    fun j _ => sq_nonneg _
  have hpos : 0 < ‖t i - meanVec t‖ ^ 2 :=
    pow_pos (norm_pos_iff.mpr (sub_ne_zero.mpr hi)) 2
  have hsum := Finset.sum_le_sum hnonneg
  have hi_mem : i ∈ (Finset.univ : Finset (Fin n)) := Finset.mem_univ i
  have hle := Finset.single_le_sum hnonneg hi_mem
  linarith

/-- S8-e：文本非平凡时，匹配解（损失 0）严格优于任意常数 z。 -/
theorem matching_beats_every_constant (μz c : E) (t : Fin n → E)
    (i : Fin n) (hi : t i ≠ meanVec t) :
    (∑ k, ‖((μz + (t k - meanVec t)) - μz) - (t k - meanVec t)‖ ^ 2)
      < ∑ k, ‖(c - μz) - (t k - meanVec t)‖ ^ 2 := by
  rw [ref_match_loss_zero, ref_constant_loss_decomp]
  have hpos := text_variance_pos_of_nontrivial t i hi
  have hn : (0 : ℝ) ≤ (n : ℝ) := by positivity
  have hc : 0 ≤ ‖c - μz‖ ^ 2 := sq_nonneg _
  nlinarith [mul_nonneg hn hc]

end CrossModalPairedMean
