import Mathlib
import LeanMath.Encoder.PairedKeyAlignment

/-! # 冻结线性读出的边界：读出一致不推出 raw Z 一致

对应 `math/dev.md` §2.2.49。C243 的只读复算显示：在训练清单 4096 对上拟合的
共享线性读出，eval holdout 的单侧教师 key 检索可达 56/50（/103），但两侧读出
预测的 dual 只有 1/103。C244 因此把该读出冻结，只让 encoder 通过它学习。
本文件只验证两条有限维事实：

1. 线性读出的核向量不改变读出：`A v = 0 → A (z+v) = A z`；
2. 读出相等不推出 raw 内积一致：二维反例 `z_i=e0+e1`、`z_t=e0-e1` 在
   第一坐标读出下相同，但 raw 内积为 0。

不验证：优化可达性、readout 的训练分布外泛化、raw Z 对齐、教师语义或
decoder/grounding 收益。冻结读出只是接口约束，不是 raw Z 对齐证明。
-/

namespace FrozenReadout

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- 线性读出的核向量不改变读出。因此只约束 `A z` 的目标无法约束 `z` 在
`ker A` 方向上的分量；raw Z 的相似度仍可不同。 -/
theorem readout_invariant_under_kernel (A : E →ₗ[ℝ] F) (z v : E)
    (hv : A v = 0) : A (z + v) = A z := by
  rw [map_add, hv, add_zero]

/-- 二维单位正交基向量。 -/
noncomputable def e0 : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 0 1

noncomputable def e1 : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 1 1

/-- 二维反例：第一坐标读出下 `e0+e1` 与 `e0-e1` 的读出相同，但 raw 内积为 0。
这说明“readout 空间对齐”不能单独当作 raw content Z 对齐。 -/
theorem readout_equal_but_raw_inner_zero :
    (⟪e0 + e1, e0⟫_ℝ = ⟪e0 - e1, e0⟫_ℝ) ∧
    (⟪e0 + e1, e0 - e1⟫_ℝ = 0) := by
  constructor
  · simp [e0, e1, EuclideanSpace.inner_single_right]
  · rw [inner_add_left, inner_sub_right]
    simp [e0, e1, EuclideanSpace.inner_single_left,
      EuclideanSpace.inner_single_right]

end FrozenReadout
