import Mathlib

/-!
DEV §2.2.141 / v65：相对帧的**可辨识性**代数核。

配对数据满足 `Y = X * R`（行向量约定），`R` 是正交相对帧。给两组样本时
Procrustes 解 `R̂` 只在 `X` 的行空间上被数据约束：

- `coset_solution`：若 `X * Q = X`（`Q` 在 `X` 的行空间上作用为恒等），则
  `R` 与 `Q * R` 给出**逐位相同**的 `Y` ⇒ 残差无法区分它们（v55 的
  "残差对正交漂移不变"在这里是秩亏版本的同一件事）。
- `unique_of_orthonormal_rows`：当 `Xᵀ * X = 1`（行空间铺满 `ℝ^d`）时
  `X * Q = X ⇒ Q = 1`，解唯一 ⇒ **满秩是定帧可辨识的充分条件**。

边界：只给代数陈述（存在性与唯一性）；不证数值秩判定、噪声下的误差界、
Procrustes 最优性、条件数影响或任何训练收益。
-/

open Matrix

namespace FrameNonIdentifiability

variable {n d : Type*} [Fintype n] [Fintype d] [DecidableEq d]

omit [Fintype n] [DecidableEq d] in
/-- 行空间上的恒等变换给出**另一个精确解**：残差无法排除它。 -/
theorem coset_solution (X : Matrix n d ℝ) (R Q : Matrix d d ℝ)
    (hQ : X * Q = X) : X * (Q * R) = X * R := by
  calc X * (Q * R) = (X * Q) * R := (Matrix.mul_assoc X Q R).symm
    _ = X * R := by rw [hQ]

/-- 行空间铺满 (`Xᵀ * X = 1`) 时解唯一。 -/
theorem unique_of_orthonormal_rows (X : Matrix n d ℝ) (Q : Matrix d d ℝ)
    (hX : Xᵀ * X = 1) (hQ : X * Q = X) : Q = 1 := by
  have h := congrArg (fun M => Xᵀ * M) hQ
  have h2 : (Xᵀ * X) * Q = Xᵀ * X := by
    simpa [Matrix.mul_assoc] using h
  rw [hX] at h2
  simpa using h2

end FrameNonIdentifiability
