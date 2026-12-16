import Mathlib

/-!
# 池化侧加性旁路 + 共享目标的可达性与梯度通路（联合臂，DEV §2.2.145）

§8.11/§8.12 两个阴性把瓶颈拆成两半：TCA 臂（connector 前的低秩旁路）有共享
目标的梯度，但增益被注入点之后仍可训练的 head/core 吸收；塔旁路臂（core 之后、
mean 池化之前的加性旁路 `z' = z + W h_tower`）有直通池化读出的通道，但现有加权
损失没有把它推向共享坐标（`cos(Δpred, s_avg) = -.013`）。联合假设是：把同一个
教师共享目标（池化侧 cosine）接到这条**没有下游可训练层**的通道上。

本文件形式化联合臂成立所需的四个代数事实（不涉及优化可达性）：

记 pooled 学生行 `z̄ ∈ ℝ^256`、塔均值 `m ∈ ℝ^768`、旁路 `W : 256×768`、
共享目标 `s ∈ ℝ^k`、闭式适配器 `A : k×256`（`s ≈ A z̄` 的岭解）。

1. `pooled_zero_bypass`：`W = 0` 时 `z̄ + W m = z̄`，联合臂逐位复现对照臂。
2. `reachable_superset`：任意 `W` 的输出都落在可达集 `{z̄ + X m}` 内；该集合包含
   `z̄`（`X = 0`），即旁路只扩张可达集、不缩小。
3. `grad_factors_rank_one`：对任意线性读出 `u`，`dotProduct u (W *ᵥ m)` 只通过
   秩一矩阵 `u mᵀ` 依赖 `W`；⇒ 逐样本 `∂L/∂W` 是秩一外积，批量平均秩 ≤ 批大小，
   且方向由**池化梯度**与塔均值决定，不经过 head/core。
4. `exact_fit_of_right_inverse`：若适配器 `A` 有右逆 `B`（`A * B = 1`），则对任意
   目标 `R` 取 `W = B * R` 得 `A *ᵥ ((B * R) *ᵥ m) = R *ᵥ m`：池化侧共享目标在
   旁路通道上可精确实现（存在性，不含优化可达性）。

边界：只做有限维实矩阵代数。不证明 SGD 能找到该 `W`、不证明 200 步内收敛、
不证明 held-out 读数提升；不形式化「冻结塔的共享内容可线性读出」这一经验事实
（由 §8.12a 的 .917 held-out 读数提供，不是 Lean 命题）。
-/

namespace PooledBypassDistill

open Matrix

variable {d n k : ℕ}

/-- J1：旁路权重为 0 时池化行逐位等于对照臂。 -/
theorem pooled_zero_bypass (z : Fin d → ℝ) (m : Fin n → ℝ) :
    z + (0 : Matrix (Fin d) (Fin n) ℝ) *ᵥ m = z := by
  simp [Matrix.zero_mulVec]

/-- J2：任何旁路输出都落在可达集内，且该集合包含无旁路输出（`X = 0`）。 -/
theorem reachable_superset (z : Fin d → ℝ) (m : Fin n → ℝ)
    (W : Matrix (Fin d) (Fin n) ℝ) :
    (∃ X : Matrix (Fin d) (Fin n) ℝ, z + W *ᵥ m = z + X *ᵥ m) ∧
      (∃ X : Matrix (Fin d) (Fin n) ℝ, z = z + X *ᵥ m) :=
  ⟨⟨W, rfl⟩, ⟨0, by simp [Matrix.zero_mulVec]⟩⟩

/-- J3a：线性读出只通过 `u ᵥ* W`（W 的一行组合）依赖 ‖W‖；因此对 W 的梯度方向
是塔均值 `m` 与 `u` 的外积，不经过 head/core。 -/
theorem grad_factors_row (u : Fin d → ℝ) (m : Fin n → ℝ)
    (W : Matrix (Fin d) (Fin n) ℝ) :
    dotProduct u (W *ᵥ m) = dotProduct (vecMul u W) m :=
  Matrix.dotProduct_mulVec u W m

/-- J3b：上述梯度矩阵（`u mᵀ` 的外积）的秩不超过 1。 -/
theorem grad_matrix_rank_le_one (u : Fin d → ℝ) (m : Fin n → ℝ) :
    (vecMulVec u m).rank ≤ 1 :=
  Matrix.rank_vecMulVec_le u m

/-- J4：适配器有右逆时，池化侧共享目标在旁路通道上可精确实现：
`W = B * R` ⇒ `A *ᵥ (W *ᵥ m) = R *ᵥ m`。 -/
theorem exact_fit_of_right_inverse {A : Matrix (Fin k) (Fin d) ℝ}
    {B : Matrix (Fin d) (Fin k) ℝ} (hB : A * B = 1) (R : Matrix (Fin k) (Fin n) ℝ)
    (m : Fin n → ℝ) :
    A *ᵥ ((B * R) *ᵥ m) = R *ᵥ m := by
  rw [Matrix.mulVec_mulVec, ← Matrix.mul_assoc, hB, Matrix.one_mul]

/-- J5：固定适配器 A 时，加性塔旁路把池化读出精确分解为原 Z 项与塔项：
`A(z + Wm) = Az + A(Wm)`；若 `W = BR` 且 `AB=1`，塔项等于 `Rm`。
这是 §8.15「从第 0 步起使用同一离线标定」的首步/固定目标恒等式；
不涉及 FIFO、在线重估、优化可达性或 held-out 泛化。 -/
theorem fixed_adapter_bypass_decomp
    {A : Matrix (Fin k) (Fin d) ℝ} {B : Matrix (Fin d) (Fin k) ℝ}
    (hB : A * B = 1) (R : Matrix (Fin k) (Fin n) ℝ)
    (z : Fin d → ℝ) (m : Fin n → ℝ) :
    A *ᵥ (z + ((B * R) *ᵥ m)) = A *ᵥ z + R *ᵥ m := by
  rw [Matrix.mulVec_add, exact_fit_of_right_inverse hB R m]

end PooledBypassDistill
