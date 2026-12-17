import Mathlib

/-! # W_raw 保护读出的坐标同步旋转（DEV §2.2.210）

行向量约定：`q = z * U`，`C = Uᵀ * W`，`c = b * U`。若 `U' = U * R`，
则 `q' = q * R`、`C' = Rᵀ * C`、`c' = c * R`。若 `L * U = 1`，优化器
漂移后的最小回缩 `W' = W + Lᵀ * (C-UᵀW)`、`b' = b + (c-bU)L` 恢复
`UᵀW'=C`、`b'U=c`。

最后用 `A=UᵀU`、`S=RᵀAR` 表示硬投影。`R` 与 `A` 可逆时，
`(UR)S⁻¹(UR)ᵀ = U A⁻¹ Uᵀ`，所以 decoder/reader 消费的物理 `z` 可以不变。

只证有限维代数；不证任意非线性网络等变、跨子空间更新无损、bf16 精确性、
DDP/resume、语义、收敛或训练收益。
-/

namespace CoordinateSyncRotation

open Matrix

variable {d h k : ℕ}

/-- `U'=UR` 时保护坐标主动变为 `qR`。 -/
theorem protectedCoords_rotate (z : Matrix (Fin 1) (Fin d) ℝ)
    (U : Matrix (Fin d) (Fin k) ℝ) (R : Matrix (Fin k) (Fin k) ℝ) :
    z * (U * R) = (z * U) * R :=
  (Matrix.mul_assoc z U R).symm

/-- `C=UᵀW` 在新基 `UR` 下应变为 `RᵀC`。 -/
theorem readoutWeight_rotate (U : Matrix (Fin d) (Fin k) ℝ)
    (R : Matrix (Fin k) (Fin k) ℝ) (W : Matrix (Fin d) (Fin h) ℝ) :
    (U * R)ᵀ * W = Rᵀ * (Uᵀ * W) := by
  rw [Matrix.transpose_mul, Matrix.mul_assoc]

/-- 偏置保护坐标 `c=bU` 在新基下变为 `cR`。 -/
theorem readoutBias_rotate (b : Matrix (Fin 1) (Fin d) ℝ)
    (U : Matrix (Fin d) (Fin k) ℝ) (R : Matrix (Fin k) (Fin k) ℝ) :
    b * (U * R) = (b * U) * R :=
  (Matrix.mul_assoc b U R).symm

/-- 权重回缩一步恢复 `UᵀW'=C`。 -/
theorem weightRetract_coord (U : Matrix (Fin d) (Fin k) ℝ)
    (L : Matrix (Fin k) (Fin d) ℝ) (C : Matrix (Fin k) (Fin h) ℝ)
    (W : Matrix (Fin d) (Fin h) ℝ) (hLU : L * U = 1) :
    let W' := W + Lᵀ * (C - Uᵀ * W)
    Uᵀ * W' = C := by
  dsimp only
  rw [Matrix.mul_add, ← Matrix.mul_assoc Uᵀ Lᵀ, ← Matrix.transpose_mul,
    hLU, Matrix.transpose_one, Matrix.one_mul]
  abel

/-- 偏置回缩一步恢复 `b'U=c`。 -/
theorem biasRetract_coord (U : Matrix (Fin d) (Fin k) ℝ)
    (L : Matrix (Fin k) (Fin d) ℝ) (c : Matrix (Fin 1) (Fin k) ℝ)
    (b : Matrix (Fin 1) (Fin d) ℝ) (hLU : L * U = 1) :
    let b' := b + (c - b * U) * L
    b' * U = c := by
  dsimp only
  rw [Matrix.add_mul, Matrix.mul_assoc, hLU, Matrix.mul_one]
  abel

/-- 已满足约束时，权重回缩量为零。 -/
theorem weightRetract_zero_of_coord (U : Matrix (Fin d) (Fin k) ℝ)
    (L : Matrix (Fin k) (Fin d) ℝ) (C : Matrix (Fin k) (Fin h) ℝ)
    (W : Matrix (Fin d) (Fin h) ℝ) (h : Uᵀ * W = C) :
    W + Lᵀ * (C - Uᵀ * W) = W := by
  rw [h, sub_self, Matrix.mul_zero, add_zero]

/-- `A=UᵀU` 可逆且 `R` 可逆时，`S=RᵀAR` 也可逆。 -/
theorem gramRotate_isUnit (A R : Matrix (Fin k) (Fin k) ℝ)
    (hA : IsUnit A.det) (hR : IsUnit R.det) : IsUnit (Rᵀ * A * R).det := by
  rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose]
  exact IsUnit.mul (IsUnit.mul hR hA) hR

/-- `(RᵀAR)⁻¹=R⁻¹A⁻¹R⁻¹ᵀ`。 -/
theorem gramRotate_inv (A R : Matrix (Fin k) (Fin k) ℝ)
    (hA : IsUnit A.det) (hR : IsUnit R.det) :
    (Rᵀ * A * R)⁻¹ = R⁻¹ * A⁻¹ * R⁻¹ᵀ := by
  have hAAinv : A * A⁻¹ = 1 := Matrix.mul_nonsing_inv A hA
  have hRRinv : R * R⁻¹ = 1 := Matrix.mul_nonsing_inv R hR
  have hRtInv : Rᵀ * R⁻¹ᵀ = 1 := by
    rw [← Matrix.transpose_mul, Matrix.nonsing_inv_mul R hR, Matrix.transpose_one]
  apply Matrix.inv_eq_right_inv
  calc
    (Rᵀ * A * R) * (R⁻¹ * A⁻¹ * R⁻¹ᵀ)
        = Rᵀ * A * (R * R⁻¹) * A⁻¹ * R⁻¹ᵀ := by
          simp only [Matrix.mul_assoc]
    _ = Rᵀ * (A * A⁻¹) * R⁻¹ᵀ := by
      rw [hRRinv, Matrix.mul_one]
      simp only [Matrix.mul_assoc]
    _ = Rᵀ * R⁻¹ᵀ := by rw [hAAinv, Matrix.mul_one]
    _ = 1 := hRtInv

/-- 同一子空间内的可逆右变换保持正交投影 `U(UᵀU)⁻¹Uᵀ`。 -/
theorem projection_rotate (U : Matrix (Fin d) (Fin k) ℝ)
    (R A : Matrix (Fin k) (Fin k) ℝ)
    (hA : A = Uᵀ * U) (hAunit : IsUnit A.det) (hR : IsUnit R.det) :
    let S := Rᵀ * A * R
    (U * R) * S⁻¹ * (U * R)ᵀ = U * A⁻¹ * Uᵀ := by
  subst A
  let A := Uᵀ * U
  change (U * R) * (Rᵀ * A * R)⁻¹ * (U * R)ᵀ = U * A⁻¹ * Uᵀ
  have hRRinv : R * R⁻¹ = 1 := Matrix.mul_nonsing_inv R hR
  have hRinvRt : R⁻¹ᵀ * Rᵀ = 1 := by
    rw [← Matrix.transpose_mul, Matrix.mul_nonsing_inv R hR, Matrix.transpose_one]
  rw [gramRotate_inv A R hAunit hR]
  simp only [Matrix.transpose_mul]
  calc
    (U * R) * (R⁻¹ * A⁻¹ * R⁻¹ᵀ) * (Rᵀ * Uᵀ)
        = U * (R * R⁻¹) * A⁻¹ * (R⁻¹ᵀ * Rᵀ) * Uᵀ := by
          simp only [Matrix.mul_assoc]
    _ = U * A⁻¹ * Uᵀ := by rw [hRRinv, hRinvRt, Matrix.mul_one, Matrix.mul_one]

end CoordinateSyncRotation
