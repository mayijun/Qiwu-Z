/-
§2.2.151 线性互协方差的秩上限与「一维潜变量」的边界。

对应 math/dev.md §2.2.151：

- 线性特征 + 与潜变量独立的零均值噪声下
      X = A S + ε,  Y = B S + δ
  ⇒ Cov(X,Y) = A Cov(S) Bᵀ，故 rank Cov(X,Y) ≤ rank Cov(S) ≤ r。
  这是"文本只描述 r 个独立因子 ⇒ 线性 pooled 读出最多 r 个共享方向"的代数核心；
  r=1 时给出 rank ≤ 1，与图像维度无关。
- 边界（本文件同时形式化，防止把结论说过强）：秩上限是**特征线性跨度**的性质，
  不是信息论上界。一维潜变量 s ∈ {−1,0,1} 配非线性特征 x(s) = (s, s²)
  仍有 rank-2 的（经验）互协方差：Cov = diag(2/3, 2/9)。

本文件只证总体/经验二阶量的代数事实。**不证**：
- 有限样本估计噪声、CCA 白化后的谱、rank 的有限样本膨胀；
- 非线性编码器不能暴露更高阶共享矩（W1 恰好说明可以）；
- 互信息或任何信息论上界；
- 优化可达性：损失能否把特征推到某个秩，不在本文件范围。
-/

import Mathlib

open scoped BigOperators
open Matrix

namespace LeanMath.DataRankCeiling

/-- 线性特征下的互协方差 `A * Cov(S) * B`。 -/
noncomputable def crossCov {dx dy r : ℕ}
    (A : Matrix (Fin dx) (Fin r) ℝ) (C : Matrix (Fin r) (Fin r) ℝ)
    (B : Matrix (Fin r) (Fin dy) ℝ) : Matrix (Fin dx) (Fin dy) ℝ :=
  A * C * B

/-- L1：线性特征 + 秩 r 因子 ⇒ 互协方差秩 ≤ r。 -/
theorem crossCov_rank_le_latent {dx dy r : ℕ}
    (A : Matrix (Fin dx) (Fin r) ℝ) (C : Matrix (Fin r) (Fin r) ℝ)
    (B : Matrix (Fin r) (Fin dy) ℝ) :
    (crossCov A C B).rank ≤ r := by
  unfold crossCov
  calc (A * C * B).rank ≤ (A * C).rank := Matrix.rank_mul_le_left _ _
    _ ≤ C.rank := Matrix.rank_mul_le_right _ _
    _ ≤ r := Matrix.rank_le_width C

/-- L2：文本侧只有一维因子（r=1）⇒ 线性互协方差秩 ≤ 1，与图像侧维度无关。 -/
theorem scalar_factor_rank_le_one {dx dy : ℕ}
    (A : Matrix (Fin dx) (Fin 1) ℝ) (C : Matrix (Fin 1) (Fin 1) ℝ)
    (B : Matrix (Fin 1) (Fin dy) ℝ) :
    (crossCov A C B).rank ≤ 1 :=
  crossCov_rank_le_latent A C B

/-! ## W1：一维潜变量的非线性特征可以给出 rank 2

潜变量 `s ∈ {−1, 0, 1}`（等权），特征 `x(s) = (s, s²)`，中心化后的三行是
`(1, 1/3)`, `(0, −2/3)`, `(−1, 1/3)`；经验互协方差（与自身）为
`(1/3) Σ c cᵀ = diag(2/3, 2/9)`，行列式非零 ⇒ 秩 2。
-/

/-- 中心化后的特征行：`s = 1, 0, −1` 时的 `(s, s² − E[s²])`。 -/
noncomputable def witnessCentered : Matrix (Fin 3) (Fin 2) ℝ :=
  !![1, 1 / 3; 0, -2 / 3; -1, 1 / 3]

/-- 三行等权（1/3）的经验互协方差（特征与自身）。 -/
noncomputable def witnessCov : Matrix (Fin 2) (Fin 2) ℝ :=
  (1 / 3 : ℝ) • (witnessCenteredᵀ * witnessCentered)

/-- W1 的闭式：`diag(2/3, 2/9)`。 -/
theorem witnessCov_eq : witnessCov = !![(2 / 3 : ℝ), 0; 0, 2 / 9] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [witnessCov, witnessCentered, Matrix.mul_apply,
      Fin.sum_univ_three] <;>
    norm_num

/-- W1：一维潜变量 + 非线性特征仍可给出秩 2 的线性互协方差。 -/
theorem witnessCov_rank_two : witnessCov.rank = 2 := by
  rw [witnessCov_eq]
  have hdet : (!![(2 / 3 : ℝ), 0; 0, 2 / 9]).det ≠ 0 := by
    rw [Matrix.det_fin_two]
    norm_num
  simpa using Matrix.rank_of_det_ne_zero hdet

/-- 对照：同一潜变量若只取线性特征 `x(s) = s`，互协方差秩为 1。 -/
noncomputable def witnessLinear : Matrix (Fin 3) (Fin 1) ℝ :=
  !![1; 0; -1]

/-- 线性特征下的经验方差 `Var(s) = 2/3`（作为对照的 1×1 协方差）。 -/
noncomputable def witnessLinearCov : Matrix (Fin 1) (Fin 1) ℝ :=
  (1 / 3 : ℝ) • (witnessLinearᵀ * witnessLinear)

theorem witnessLinearCov_eq : witnessLinearCov = !![(2 / 3 : ℝ)] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [witnessLinearCov, witnessLinear, Matrix.mul_apply,
      Fin.sum_univ_three] <;>
    norm_num

end LeanMath.DataRankCeiling
