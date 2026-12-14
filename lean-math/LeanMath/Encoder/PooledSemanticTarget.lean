import Mathlib
import LeanMath.Encoder.FixedReadoutCentered

/-! # 语义池化目标的结构盲性（DEV §2.2.112 S5）

C378 候选：在逐图均值 `z̄ = (1/J)Σ_j z_j` 上回归冻结 SigLIP 的 attention-pooled
语义嵌入 `e`：`L_pool = ‖W_s z̄ − e‖²`。本文件证明它**只依赖逐图均值**：

1. `meanVec_add_of_zeroSum`：零和扰动不改变均值；
2. `pooled_loss_invariant`：`L_pool` 对任意零和 token 扰动不变 ⇒ 池化目标对 token
   结构完全盲，不能提供任何秩信号；
3. `inner_const_zeroSum`：常数向量与零和族逐 token 内积之和为零 ⇒ 池化项的 token
   空间梯度（逐 token 相同）与去中心项的 token 空间梯度（零和）正交。

因此"池化语义 + 去中心结构"在 token 空间是正交分解的两半：池化项管逐图语义，
结构项管 token 秩，二者不能互相替代。边界：只证这两条代数性质，不证优化收敛、
不证语义对齐成立、不证两目标在**参数空间**（共享 proj）中的相互作用。 -/

namespace PooledSemanticTarget

open scoped InnerProductSpace BigOperators

variable {E F : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]

variable {J : ℕ} [NeZero J]

/-- 零和族（逐 token 去中心扰动）。 -/
def ZeroSum (u : Fin J → E) : Prop := ∑ j, u j = 0

/-- S5-a：均值对加法可加。 -/
theorem meanVec_add (z u : Fin J → E) :
    FixedReadoutCentered.meanVec (fun j => z j + u j)
      = FixedReadoutCentered.meanVec z + FixedReadoutCentered.meanVec u := by
  unfold FixedReadoutCentered.meanVec
  rw [Finset.sum_add_distrib, smul_add]

/-- S5-b：零和族的均值为零。 -/
theorem meanVec_eq_zero_of_zeroSum (u : Fin J → E) (hu : ZeroSum u) :
    FixedReadoutCentered.meanVec u = 0 := by
  unfold FixedReadoutCentered.meanVec
  rw [hu, smul_zero]

/-- S5-c：零和扰动不改变逐图均值。 -/
theorem meanVec_add_of_zeroSum (z u : Fin J → E) (hu : ZeroSum u) :
    FixedReadoutCentered.meanVec (fun j => z j + u j)
      = FixedReadoutCentered.meanVec z := by
  rw [meanVec_add, meanVec_eq_zero_of_zeroSum u hu, add_zero]

/-- S5-d：池化目标对零和 token 扰动不变（结构盲）。 -/
theorem pooled_loss_invariant (W : E →L[ℝ] F) (e : F) (z u : Fin J → E)
    (hu : ZeroSum u) :
    ‖W (FixedReadoutCentered.meanVec (fun j => z j + u j)) - e‖
      = ‖W (FixedReadoutCentered.meanVec z) - e‖ := by
  rw [meanVec_add_of_zeroSum z u hu]

/-- S5-e：常数向量与零和族的逐 token 内积之和为零（token 空间正交）。 -/
theorem inner_const_zeroSum (c : E) (u : Fin J → E) (hu : ZeroSum u) :
    ∑ j, ⟪c, u j⟫_ℝ = 0 := by
  have h := map_sum (innerSL ℝ c) u Finset.univ
  rw [hu] at h
  simpa [real_inner_comm] using h.symm

end PooledSemanticTarget
