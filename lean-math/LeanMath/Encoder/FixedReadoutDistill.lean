import Mathlib

/-! # 固定正交读出蒸馏：闭式最优与残差分解（DEV §2.2.112）

对应 C374 候选机制：在 Z token 上接一个**冻结**正交线性映射
`W : R^d → R^m`（`WᵀW = I`），回归冻结 SigLIP patch 特征 `f`：
`L(z) = ‖W z − f‖²`。与 C372/C373 的可训练解码器不同，W 不吸收梯度；
其闭式最优为 `z* = Wᵀ f`，且

`‖W z − f‖² = ‖z − Wᵀ f‖² + (‖f‖² − ‖Wᵀ f‖²)`，

右边第二项与 z 无关，是线性不可达残差。因此该目标给 Z 一个**稠密、不可被读出吸收**
的梯度，最优解是把 Z 拉到 `Wᵀ f`（SigLIP 特征在 W 列空间中的坐标）。

本文件只证这两条代数事实（R 为线性等距时）。不验证：Z 能否到达 Wᵀf（硬锚 ε 球限制）、
任务收益、语义对齐、优化收敛、W 的随机选择是否最优、下游读出是否改善。
-/

namespace FixedReadoutDistill

open scoped InnerProductSpace

variable {E F : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]

/-- S1：固定正交读出下的 Pythagoras 分解。`hR` 表示 `W` 等距（`‖W z‖ = ‖z‖`）。 -/
theorem fixed_readout_identity (W : E →L[ℝ] F) (hW : ∀ x, ‖W x‖ = ‖x‖)
    (z : E) (f : F) :
    ‖W z - f‖ ^ 2 = ‖z - (ContinuousLinearMap.adjoint W) f‖ ^ 2 + (‖f‖ ^ 2 - ‖(ContinuousLinearMap.adjoint W) f‖ ^ 2) := by
  have h1 := norm_sub_sq_real (W z) f
  have h2 := norm_sub_sq_real z ((ContinuousLinearMap.adjoint W) f)
  have h3 : ‖W z‖ ^ 2 = ‖z‖ ^ 2 := by rw [hW z]
  have h4 : ⟪W z, f⟫_ℝ = ⟪z, (ContinuousLinearMap.adjoint W) f⟫_ℝ :=
    (ContinuousLinearMap.adjoint_inner_right W z f).symm
  rw [h1, h2, h3, h4]
  ring

/-- S2：`z* = Wᵀ f` 的损失等于不可达残差 `‖f‖² − ‖Wᵀ f‖²`。 -/
theorem fixed_readout_minimizer (W : E →L[ℝ] F) (hW : ∀ x, ‖W x‖ = ‖x‖) (f : F) :
    ‖W ((ContinuousLinearMap.adjoint W) f) - f‖ ^ 2 = ‖f‖ ^ 2 - ‖(ContinuousLinearMap.adjoint W) f‖ ^ 2 := by
  have h := fixed_readout_identity W hW ((ContinuousLinearMap.adjoint W) f) f
  have hzero : ‖(ContinuousLinearMap.adjoint W) f - (ContinuousLinearMap.adjoint W) f‖ ^ 2 = 0 := by simp
  rw [hzero, zero_add] at h
  exact h

/-- S2 的等价形式：任意 z 的损失 = 到最优点的距离² + 不可达残差。 -/
theorem fixed_readout_decomposition (W : E →L[ℝ] F) (hW : ∀ x, ‖W x‖ = ‖x‖)
    (z : E) (f : F) :
    ‖W z - f‖ ^ 2 = ‖z - (ContinuousLinearMap.adjoint W) f‖ ^ 2 + ‖W ((ContinuousLinearMap.adjoint W) f) - f‖ ^ 2 := by
  rw [fixed_readout_identity W hW z f, fixed_readout_minimizer W hW f]

/-- 一维见证：`W = id` 时最优 `z = f`、残差 0；`W = 0` 时残差为 `‖f‖²`。 -/
theorem fixed_readout_witness (f : ℝ) :
    ‖(ContinuousLinearMap.id ℝ ℝ) f - f‖ ^ 2 = 0 ∧
      ‖(0 : ℝ →L[ℝ] ℝ) f - f‖ ^ 2 = ‖f‖ ^ 2 := by
  constructor <;> simp

end FixedReadoutDistill
