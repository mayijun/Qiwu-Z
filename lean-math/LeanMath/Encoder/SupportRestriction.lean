import Mathlib

/-!
DEV §2.2.119.5：support restriction（把「文本是有损压缩」下沉到 token 支撑集）的代数边界。

背景：2026-12-15 的 Phase 0（教师 pooler attention selector，256 行）阴性：连续 top-k
低于同尺寸随机子集，分层后与随机持平。本节只形式化「support restriction 能买什么、
不能买什么」，不证明任何 selector 的好坏。

S1 `norm_mean_sq_le_mean_norm_sq`：有限支撑上的池化偏差满足 Jensen 上界
   ‖(1/k) ∑_{i∈S} ε_i‖² ≤ (1/k) ∑_{i∈S} ‖ε_i‖²；
   k 固定时，逐 token 偏差更小的支撑给出更小的上界。

S2 `swap_noise_sum_le`：把支撑内的高偏差 token 换成支撑外的低偏差 token 不会增大
   偏差平方和；这是「最优支撑 = k 个最小条件方差 token」的有限交换版本。

S3 `dilution_error_eq` / `dilution_ne_of_pos`：共享 softmax 下，
   o_{S∪B} = (1-π_B) o_S + π_B o_B，且 ‖o_{S∪B} - o_S‖ = π_B ‖o_B - o_S‖。
   只要 π_B ≠ 0 且 o_B ≠ o_S，联合注意力的输出就不等于 focus-only；温度/bias 不够，
   必须硬 mask 或分离 K/V。

S4 `full_mean_convex`：全图均值是 focus 均值与补集均值的凸组合，
   full = (k/n) focus + (m/n) comp。因此「在 focus 上取平均」不是新的总体目标，
   它改变的是权重与梯度支撑；真正的新机制是 S5 的梯度支撑限制。

S5 `masked_mean_congr`：被 mask 掉的 token 对 masked mean 没有影响；
   结合 S4，mask 的作用是 zero-out 外围 token 的梯度，而不是改变总体均值。

S6 `cone_projection_orthogonal`：锥约束的分子只看见 focus 方向上的投影；
   与文本正交的周边分量不进入分子。锥与 mask 是互补的：锥约束 pooled 角度，
   mask 决定哪些 token 进入 pooled 向量/梯度。

边界：只形式化有限维实内积空间与有限和的代数。不涉及条件方差的估计、selector 的
语义正确性、优化动力学、Adam/裁剪、B=1 稳定性或训练收益；Phase 0 的阴性只覆盖
教师 pooler attention selector，不覆盖 caption-conditioned selector。
-/

namespace SupportRestriction

open scoped BigOperators InnerProductSpace

/-- S5：被 mask 掉的 token 对 masked mean 没有影响（梯度支撑限制的集论形式）。 -/
theorem masked_mean_congr {ι M : Type*} [AddCommMonoid M] (S : Finset ι)
    (x y : ι → M) (h : ∀ i ∈ S, x i = y i) :
    ∑ i ∈ S, x i = ∑ i ∈ S, y i :=
  Finset.sum_congr rfl h

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- S1：有限支撑上的池化偏差满足 Jensen 上界。 -/
theorem norm_mean_sq_le_mean_norm_sq {ι : Type*} [Fintype ι] [Nonempty ι]
    (x : ι → E) :
    ‖(Fintype.card ι : ℝ)⁻¹ • (∑ i, x i)‖ ^ 2 ≤
      (Fintype.card ι : ℝ)⁻¹ * ∑ i, ‖x i‖ ^ 2 := by
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hnorm : ‖(Fintype.card ι : ℝ)⁻¹ • (∑ i, x i)‖ =
      (Fintype.card ι : ℝ)⁻¹ * ‖∑ i, x i‖ := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  rw [hnorm]
  have hsq : ‖∑ i, x i‖ ^ 2 ≤ (Fintype.card ι : ℝ) * ∑ i, ‖x i‖ ^ 2 := by
    have hnorm_le : ‖∑ i, x i‖ ≤ ∑ i, ‖x i‖ := norm_sum_le Finset.univ x
    have hsq_norm : ‖∑ i, x i‖ ^ 2 ≤ (∑ i, ‖x i‖) ^ 2 := by
      simpa [pow_two] using mul_self_le_mul_self (norm_nonneg _) hnorm_le
    have hsq_sum : (∑ i, ‖x i‖) ^ 2 ≤
        (Fintype.card ι : ℝ) * ∑ i, ‖x i‖ ^ 2 := by
      simpa using sq_sum_le_card_mul_sum_sq (s := (Finset.univ : Finset ι))
        (f := fun i => ‖x i‖)
    exact le_trans hsq_norm hsq_sum
  calc
    ((Fintype.card ι : ℝ)⁻¹ * ‖∑ i, x i‖) ^ 2
        = ((Fintype.card ι : ℝ)⁻¹) ^ 2 * ‖∑ i, x i‖ ^ 2 := by ring
    _ ≤ ((Fintype.card ι : ℝ)⁻¹) ^ 2 *
          ((Fintype.card ι : ℝ) * ∑ i, ‖x i‖ ^ 2) := by
      exact mul_le_mul_of_nonneg_left hsq (by positivity)
    _ = (Fintype.card ι : ℝ)⁻¹ * ∑ i, ‖x i‖ ^ 2 := by
      field_simp

/-- S2：支撑内高偏差 token 换成支撑外低偏差 token，不增大偏差平方和。 -/
theorem swap_noise_sum_le {ι : Type*} [DecidableEq ι] (S : Finset ι) (i j : ι)
    (n : ι → ℝ) (hi : i ∈ S) (hj : j ∉ S) (h : n j ≤ n i) :
    ∑ k ∈ insert j (S.erase i), n k ≤ ∑ k ∈ S, n k := by
  have hji : j ∉ S.erase i := fun hmem => hj (Finset.mem_of_mem_erase hmem)
  rw [Finset.sum_insert hji]
  rw [← Finset.sum_erase_add (s := S) (f := n) hi]
  linarith

/-- S3a：联合 softmax 的输出是 focus 与 periphery 输出的凸组合；
它与 focus-only 的偏差恰为 periphery 质量乘以两者之差。 -/
theorem dilution_error_eq (oS oB : E) (π : ℝ) :
    ‖((1 - π) • oS + π • oB) - oS‖ = |π| * ‖oB - oS‖ := by
  have h : ((1 - π) • oS + π • oB) - oS = π • (oB - oS) := by
    rw [smul_sub]
    module
  rw [h, norm_smul, Real.norm_eq_abs]

/-- S3b：只要 periphery 质量非零且两个输出不同，联合输出就不等于 focus-only。 -/
theorem dilution_ne_of_pos (oS oB : E) (π : ℝ) (hπ : π ≠ 0) (hne : oS ≠ oB) :
    ((1 - π) • oS + π • oB) ≠ oS := by
  intro h
  have hzero : ‖((1 - π) • oS + π • oB) - oS‖ = 0 := by
    rw [h, sub_self, norm_zero]
  have hprod : |π| * ‖oB - oS‖ = 0 := by
    simpa [dilution_error_eq] using hzero
  have h1 : |π| ≠ 0 := abs_ne_zero.mpr hπ
  have h2 : ‖oB - oS‖ ≠ 0 := norm_ne_zero_iff.mpr (sub_ne_zero.mpr hne.symm)
  exact (mul_ne_zero h1 h2) hprod

/-- S4：全图均值是 focus 均值与补集均值的凸组合。 -/
theorem full_mean_convex (lS lB : ℝ) (k m : ℕ) (hk : 0 < k) (hm : 0 < m) :
    (lS + lB) / ((k : ℝ) + m) =
      ((k : ℝ) / ((k : ℝ) + m)) * (lS / k) +
        ((m : ℝ) / ((k : ℝ) + m)) * (lB / m) := by
  have hk' : (k : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hk
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hm
  have hkm : ((k : ℝ) + m) ≠ 0 := by positivity
  field_simp

/-- S6：锥约束的分子只看见文本方向上的投影；与文本正交的周边分量不进入分子。 -/
theorem cone_projection_orthogonal (zS zB zT : E) (α β : ℝ)
    (hB : ⟪zB, zT⟫_ℝ = 0) :
    ⟪α • zS + β • zB, zT⟫_ℝ = α * ⟪zS, zT⟫_ℝ := by
  rw [inner_add_left, inner_smul_left, inner_smul_left, hB]
  simp

end SupportRestriction
