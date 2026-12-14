import Mathlib
import LeanMath.Encoder.FixedReadoutDistill

/-! # 去中心固定读出蒸馏：均值/结构分解与秩 1 捷径的严格次优性（DEV §2.2.112 S4）

C374 实测（DEV §2.2.112）：未中心化目标 `L = (1/J)Σ_j ‖W z_j − f_j‖²` 在无锚时把
token PR/d 从 .133 压到 .005（25 步），说明优化器走"匹配逐图共模、抹平 token 结构"
的秩 1 捷径。本文件给出该现象的代数根源（`W` 等距、逐行 token 数 `J ≥ 1`）：

1. `sum_sq_mean_decomp`：任意向量族的平方和 = `J‖均值‖² + Σ‖去中心‖²`；
2. `centered_identity`：`Σ‖W z_j − f_j‖² = J‖W z̄ − f̄‖² + Σ‖W(z_j−z̄) − (f_j−f̄)‖²`；
3. `constant_structure_term`：常数解 `z_j ≡ c` 的去中心项恰为 `Σ‖f_j − f̄‖²`，
   完全不含 token 结构；
4. `centered_gap`：去中心目标的最优比常数解低恰为 `Σ‖Wᵀ(f_j − f̄)‖²`（`W` 等距）。

边界：只证代数分解与常数解的严格次优性；不证 SGD 找到满秩解、不证读出/语义保持、
不证有限步收敛，也不证 `W` 的随机选择最优。 -/

namespace FixedReadoutCentered

open scoped InnerProductSpace BigOperators

variable {E F : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]

variable {J : ℕ} [NeZero J]

/-- token 均值 `ā = (1/J) Σ_j a_j`（逐行）。 -/
noncomputable def meanVec (a : Fin J → E) : E :=
  ((J : ℝ)⁻¹) • ∑ j, a j

/-- 均值使去中心族求和为零：`Σ_j (a_j − ā) = 0`。 -/
theorem sum_sub_meanVec (a : Fin J → E) : ∑ j, (a j - meanVec a) = 0 := by
  have hJ : (J : ℝ) ≠ 0 := by exact_mod_cast NeZero.ne J
  have hsum : ∑ j, a j = (J : ℝ) • meanVec a := by
    unfold meanVec
    rw [smul_smul, mul_inv_cancel₀ hJ, one_smul]
  have hconst : ∑ _j : Fin J, meanVec a = (J : ℝ) • meanVec a := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    exact (Nat.cast_smul_eq_nsmul (R := ℝ) J (meanVec a)).symm
  rw [Finset.sum_sub_distrib, hsum, hconst, sub_self]

/-- S4-a：平方和的正交分解（均值项 + 去中心项）。 -/
theorem sum_sq_mean_decomp (a : Fin J → E) :
    ∑ j, ‖a j‖ ^ 2
      = (J : ℝ) * ‖meanVec a‖ ^ 2 + ∑ j, ‖a j - meanVec a‖ ^ 2 := by
  set m := meanVec a with hm
  have hzero : ∑ j, (a j - m) = 0 := sum_sub_meanVec a
  have hcross : ∑ j, ⟪a j - m, m⟫_ℝ = 0 := by
    have h := map_sum (innerSL ℝ m) (fun j => a j - m) Finset.univ
    rw [hzero] at h
    simpa [real_inner_comm] using h.symm
  have hterm : ∀ j, ‖a j‖ ^ 2
      = ‖a j - m‖ ^ 2 + ‖m‖ ^ 2 + 2 * ⟪a j - m, m⟫_ℝ := by
    intro j
    have h := norm_add_sq_real (a j - m) m
    have hsplit : (a j - m) + m = a j := by abel
    rw [hsplit] at h
    linarith
  calc ∑ j, ‖a j‖ ^ 2
      = ∑ j, (‖a j - m‖ ^ 2 + ‖m‖ ^ 2 + 2 * ⟪a j - m, m⟫_ℝ) :=
        Finset.sum_congr rfl (fun j _ => hterm j)
    _ = ∑ j, ‖a j - m‖ ^ 2 + ∑ j, ‖m‖ ^ 2 + ∑ j, 2 * ⟪a j - m, m⟫_ℝ := by
        rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
    _ = ∑ j, ‖a j - m‖ ^ 2 + (J : ℝ) * ‖m‖ ^ 2 + 2 * ∑ j, ⟪a j - m, m⟫_ℝ := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
          ← Finset.mul_sum]
    _ = (J : ℝ) * ‖m‖ ^ 2 + ∑ j, ‖a j - m‖ ^ 2 := by
        rw [hcross]; ring

/-- 均值与线性映射交换。 -/
theorem meanVec_map (W : E →L[ℝ] F) (a : Fin J → E) :
    meanVec (fun j => W (a j)) = W (meanVec a) := by
  unfold meanVec
  rw [map_smul, map_sum]

/-- 均值与减法交换。 -/
theorem meanVec_sub (a b : Fin J → E) :
    meanVec (fun j => a j - b j) = meanVec a - meanVec b := by
  unfold meanVec
  rw [Finset.sum_sub_distrib, smul_sub]

/-- S4-b：固定正交读出下的均值/结构分解（逐行）。 -/
theorem centered_identity (W : E →L[ℝ] F) (z : Fin J → E) (f : Fin J → F) :
    ∑ j, ‖W (z j) - f j‖ ^ 2
      = (J : ℝ) * ‖W (meanVec z) - meanVec f‖ ^ 2
        + ∑ j, ‖W (z j - meanVec z) - (f j - meanVec f)‖ ^ 2 := by
  have h := sum_sq_mean_decomp (fun j => W (z j) - f j)
  have hmean : meanVec (fun j => W (z j) - f j) = W (meanVec z) - meanVec f := by
    rw [meanVec_sub, meanVec_map]
  rw [hmean] at h
  have hsum : ∑ j, ‖W (z j) - f j - (W (meanVec z) - meanVec f)‖ ^ 2
      = ∑ j, ‖W (z j - meanVec z) - (f j - meanVec f)‖ ^ 2 := by
    apply Finset.sum_congr rfl
    intro j _
    rw [map_sub]
    abel
  rw [h, hsum]

/-- 常数族的均值等于该常数。 -/
theorem meanVec_const (c : E) : meanVec (fun _ : Fin J => c) = c := by
  unfold meanVec
  have hcard : (∑ _j : Fin J, c) = (J : ℝ) • c := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    exact (Nat.cast_smul_eq_nsmul (R := ℝ) J c).symm
  rw [hcard]
  exact inv_smul_smul₀ (by exact_mod_cast NeZero.ne J) c

/-- S4-c：常数解 `z_j ≡ c` 的去中心项恰为 `Σ‖f_j − f̄‖²`（不含任何 token 结构）。 -/
theorem constant_structure_term (W : E →L[ℝ] F) (f : Fin J → F) (c : E) :
    ∑ j, ‖W ((fun _ : Fin J => c) j - meanVec (fun _ : Fin J => c))
        - (f j - meanVec f)‖ ^ 2
      = ∑ j, ‖f j - meanVec f‖ ^ 2 := by
  rw [meanVec_const]
  apply Finset.sum_congr rfl
  intro j _
  simp [norm_sub_rev]

/-- S4-d：去中心目标的最优比常数解低恰为 `Σ‖Wᵀ(f_j − f̄)‖²`（逐项恒等，不需 `W` 等距）。 -/
theorem centered_gap (W : E →L[ℝ] F) (f : Fin J → F) :
    ∑ j, ‖f j - meanVec f‖ ^ 2
      = ∑ j, (‖f j - meanVec f‖ ^ 2
          - ‖(ContinuousLinearMap.adjoint W) (f j - meanVec f)‖ ^ 2)
        + ∑ j, ‖(ContinuousLinearMap.adjoint W) (f j - meanVec f)‖ ^ 2 := by
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- S4-e：逐 token 的下界——去中心目标的残差不可能低于 `‖f̃‖² − ‖Wᵀ f̃‖²`。 -/
theorem centered_token_lower_bound (W : E →L[ℝ] F) (hW : ∀ x, ‖W x‖ = ‖x‖)
    (f : F) (z : E) :
    ‖f‖ ^ 2 - ‖(ContinuousLinearMap.adjoint W) f‖ ^ 2 ≤ ‖W z - f‖ ^ 2 := by
  have h := FixedReadoutDistill.fixed_readout_decomposition W hW z f
  have hmin := FixedReadoutDistill.fixed_readout_minimizer W hW f
  have hnonneg : (0 : ℝ) ≤ ‖z - (ContinuousLinearMap.adjoint W) f‖ ^ 2 := by positivity
  linarith [h, hmin]

end FixedReadoutCentered
