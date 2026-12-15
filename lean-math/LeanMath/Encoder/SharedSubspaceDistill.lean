import Mathlib

/-!
# 教师共享子空间蒸馏（SSD）的代数核心（DEV §2.2.132）

本文件形式化「把蒸馏目标从完整教师 pooler 换成教师跨模态 CCA 共享坐标」这条
候选的三个核心事实：

1. `cross_cov_eq` / `rank_cross_cov_le` / `private_left_null`：若教师两侧都只由
   同一潜变量 `s` 经线性映射生成（`Y_i = A_i s`、`Y_t = A_t s`），则交叉协方差
   精确等于 `A_i (s sᵀ) A_tᵀ`，秩 ≤ k；任何与 `range A_i` 正交的“私有方向”
   对交叉协方差贡献严格为 0。⇒ CCA 只看见共享方向，私有教师分量不会进入
   共享坐标。
2. `zero_cross_cov_fit_zero`：若学生行 `Z` 与共享坐标 `S` 的交叉协方差
   `Zᵀ S = 0` 且 `ZᵀZ` 可逆，则最小二乘适配器的唯一解是 `W = 0`，拟合输出
   恒为 0。⇒ **文本分支若没有逐样本共享变化，闭式适配器无法把它“补”出来**；
   必须让 encoder 动，而不是只拟合读出。
3. `exact_fit_rank_bound`：任何精确拟合 `Z W = S` 都要求
   `rank S ≤ rank Z`。⇒ 共享目标秩为 r 时，学生行矩阵必须至少有 r 个非零
   方向；这给出「文本侧 prehead 秩健康」是 SSD 前提的代数表述。
   `identity_fit_exact` 是上界见证：`Z = S` 时 `W = I` 精确拟合。

边界：只做有限维实矩阵代数。不形式化 CCA 的奇异值最优性、岭化白化
`Σ^{-1/2}` 的存在性/条件数、有限样本估计误差、优化动力学或训练收益。
`zero_cross_cov_fit_zero` 只覆盖**线性**适配器；非线性读出不在本文件内。
-/

namespace SharedSubspaceDistill

open Matrix

variable {n d di dt k : ℕ}

/-- S1：共享潜变量模型下，教师交叉协方差精确等于 `A_i (s sᵀ) A_tᵀ`。 -/
theorem cross_cov_eq (S : Matrix (Fin k) (Fin n) ℝ)
    (Ai : Matrix (Fin di) (Fin k) ℝ) (At : Matrix (Fin dt) (Fin k) ℝ) :
    (Ai * S) * (At * S)ᵀ = Ai * (S * Sᵀ) * Atᵀ := by
  calc
    (Ai * S) * (At * S)ᵀ = (Ai * S) * (Sᵀ * Atᵀ) := by rw [Matrix.transpose_mul]
    _ = Ai * (S * (Sᵀ * Atᵀ)) := by rw [Matrix.mul_assoc]
    _ = Ai * ((S * Sᵀ) * Atᵀ) := by rw [← Matrix.mul_assoc S Sᵀ Atᵀ]
    _ = Ai * (S * Sᵀ) * Atᵀ := by rw [← Matrix.mul_assoc]

/-- S1（秩上界）：共享潜变量维数为 k 时，交叉协方差的秩不超过 k。 -/
theorem rank_cross_cov_le (S : Matrix (Fin k) (Fin n) ℝ)
    (Ai : Matrix (Fin di) (Fin k) ℝ) (At : Matrix (Fin dt) (Fin k) ℝ) :
    ((Ai * S) * (At * S)ᵀ).rank ≤ k := by
  calc
    ((Ai * S) * (At * S)ᵀ).rank ≤ (Ai * S).rank :=
      Matrix.rank_mul_le_left _ _
    _ ≤ Ai.rank := Matrix.rank_mul_le_left _ _
    _ ≤ k := Matrix.rank_le_width Ai

/-- S1（私有方向零贡献）：若 `w` 与 `range A_i` 正交，则 `wᵀ C = 0`。 -/
theorem private_left_null (C : Matrix (Fin di) (Fin dt) ℝ)
    (Ai : Matrix (Fin di) (Fin k) ℝ) (M : Matrix (Fin k) (Fin k) ℝ)
    (At : Matrix (Fin dt) (Fin k) ℝ) (hC : C = Ai * M * Atᵀ)
    (w : Matrix (Fin 1) (Fin di) ℝ) (hw : w * Ai = 0) :
    w * C = 0 := by
  calc
    w * C = w * (Ai * M * Atᵀ) := by rw [hC]
    _ = w * (Ai * (M * Atᵀ)) := by rw [Matrix.mul_assoc]
    _ = (w * Ai) * (M * Atᵀ) := by rw [← Matrix.mul_assoc]
    _ = 0 := by rw [hw, Matrix.zero_mul]

/-- S2：学生与共享坐标的交叉协方差为 0 时，最小二乘适配器唯一解是 `W = 0`。
⇒ 文本分支没有逐样本共享变化时，闭式读出无法拟合该目标。 -/
theorem zero_cross_cov_fit_zero
    (Z : Matrix (Fin n) (Fin d) ℝ) (S : Matrix (Fin n) (Fin k) ℝ)
    (W : Matrix (Fin d) (Fin k) ℝ)
    (hdet : IsUnit (Zᵀ * Z).det)
    (hnormal : (Zᵀ * Z) * W = Zᵀ * S) (hcross : Zᵀ * S = 0) :
    W = 0 := by
  have h : (Zᵀ * Z) * W = 0 := by rw [hnormal, hcross]
  have h1 : (Zᵀ * Z)⁻¹ * ((Zᵀ * Z) * W) = W := by
    rw [← Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hdet, Matrix.one_mul]
  rw [← h1, h, Matrix.mul_zero]

/-- S2（秩下界）：精确拟合 `Z W = S` 要求 `rank S ≤ rank Z`。
⇒ 共享目标秩为 r 时，学生行矩阵必须至少有 r 个非零方向。 -/
theorem exact_fit_rank_bound
    (Z : Matrix (Fin n) (Fin d) ℝ) (W : Matrix (Fin d) (Fin k) ℝ)
    (S : Matrix (Fin n) (Fin k) ℝ) (h : Z * W = S) :
    S.rank ≤ Z.rank := by
  rw [← h]
  exact Matrix.rank_mul_le_left Z W

/-- S2（上界见证）：`Z = S` 时 `W = I` 精确拟合。 -/
theorem identity_fit_exact (S : Matrix (Fin n) (Fin k) ℝ) :
    ∃ W : Matrix (Fin k) (Fin k) ℝ, S * W = S :=
  ⟨1, Matrix.mul_one S⟩

end SharedSubspaceDistill
