import Mathlib

/-! # 语义槽位 vs 行均值读出：可辨识性与秩上界（DEV §3.19.8.6 / C404）

C401–C403 用 `mask 行均值`（DC）作为跨模态语义码。本文件证明这条通道的三条结构性限制，
作为引入**显式语义槽位**（序列里一个专门 token 的 Z）的数学依据：

1. `mean_map_comm`：逐 token 线性映射与行均值可交换——DC 码等于"映射作用于 token 均值"；
2. `code_eq_of_mean_eq`：两个 token 集合若行均值相同，则任何"逐 token 线性映射 + 行均值"
   的码完全相同，即该通道**无法区分承载位置不同但均值相同的样本**；
3. `rank_code_le_rank_mean`：n 个样本的码矩阵 `M * A` 的秩不超过均值矩阵 `M` 的秩，
   即线性 readout 不能凭空提高码的秩（实测文本 DC 有效秩 2 维，教师池化目标 30.7 维）。

**不覆盖**：注意力槽位的可达集与优化动力学、冻结核心对 OOD 槽位 token 的响应、
B=1 训练、语义正确性、泛化或训练收益。命题 1–3 都是初等代数事实，不证明槽位一定有效。
-/

open scoped BigOperators
open Matrix

namespace SemanticSlotRank

variable {n m d : ℕ}

/-- 行均值：`n` 个 token 的坐标均值。 -/
noncomputable def rowMean (_hn : 0 < n) (x : Fin n → Fin m → ℝ) : Fin m → ℝ :=
  fun j => (n : ℝ)⁻¹ * ∑ i, x i j

/-- 命题 1：逐 token 线性映射与行均值可交换（DC 码 = 映射作用于均值）。 -/
theorem mean_map_comm (hn : 0 < n) (A : Matrix (Fin m) (Fin d) ℝ)
    (x : Fin n → Fin m → ℝ) :
    rowMean hn (fun i j => ∑ k, x i k * A k j)
      = fun j => ∑ k, rowMean hn x k * A k j := by
  funext j
  simp only [rowMean]
  rw [Finset.mul_sum]
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k _
  calc ∑ i, (n : ℝ)⁻¹ * (x i k * A k j)
      = ∑ i, ((n : ℝ)⁻¹ * x i k) * A k j := by
        apply Finset.sum_congr rfl
        intro i _
        ring
    _ = (∑ i, (n : ℝ)⁻¹ * x i k) * A k j := (Finset.sum_mul ..).symm

/-- 命题 2：行均值相同的两个 token 集合，在任何"逐 token 线性映射 + 行均值"下码相同。 -/
theorem code_eq_of_mean_eq (hn : 0 < n) (A : Matrix (Fin m) (Fin d) ℝ)
    (x y : Fin n → Fin m → ℝ) (h : rowMean hn x = rowMean hn y) :
    (fun j => ∑ k, rowMean hn x k * A k j)
      = fun j => ∑ k, rowMean hn y k * A k j := by
  rw [h]

/-- 命题 3：码矩阵 `M * A` 的秩不超过均值矩阵 `M` 的秩。

`M : Matrix (Fin n) (Fin m)` 的每一行是一个样本的 token 均值，
`A : Matrix (Fin m) (Fin d)` 是逐 token 线性映射；
码矩阵就是 `M * A`，因此线性 readout 不能把码的秩抬到均值的秩以上。 -/
theorem rank_code_le_rank_mean (M : Matrix (Fin n) (Fin m) ℝ)
    (A : Matrix (Fin m) (Fin d) ℝ) : (M * A).rank ≤ M.rank :=
  Matrix.rank_mul_le_left M A

/-- Frobenius 平方误差 `‖E‖_F² = trace(EᵀE)` 的显式有限和形式。 -/
noncomputable def frobSq {n k : ℕ} (E : Matrix (Fin n) (Fin k) ℝ) : ℝ :=
  ∑ s, ∑ j, E s j ^ 2

lemma frobSq_eq_trace {n k : ℕ} (E : Matrix (Fin n) (Fin k) ℝ) :
    frobSq E = Matrix.trace (Eᵀ * E) := by
  simp only [frobSq, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
  simp_rw [pow_two]
  rw [Finset.sum_comm]

/-- S5 的正交性最优准则（DEV §3.19.8.7，式 8.7-S5 的核心）。

`M : n×d`，`B : k×d`，`R = P - M*Bᵀ` 是已拟合残差。若正规方程 `MᵀR=0`，
则任意其他读出 `B'` 的误差都不小于 `R` 的误差。证明用 trace 展开并消去两个
交叉项；不要求 `n≤d`、不构造伪逆，也不证明最小二乘解存在、held-out 泛化、
InfoNCE 或在线优化可达。 -/
theorem least_squares_optimal_of_normal_eq
    {n d k : ℕ} (M : Matrix (Fin n) (Fin d) ℝ)
    (P R : Matrix (Fin n) (Fin k) ℝ) (B : Matrix (Fin k) (Fin d) ℝ)
    (hR : R = P - M * Bᵀ) (hnormal : Mᵀ * R = 0)
    (B' : Matrix (Fin k) (Fin d) ℝ) :
    frobSq R ≤ frobSq (P - M * B'ᵀ) := by
  subst R
  let R := P - M * Bᵀ
  let D : Matrix (Fin k) (Fin d) ℝ := B' - B
  let Q := M * Dᵀ
  have hdiff : P - M * B'ᵀ = R - Q := by
    simp [R, Q, D, Matrix.mul_sub, Matrix.transpose_sub]
  rw [hdiff]
  simp only [frobSq_eq_trace]
  have hRtM : Rᵀ * M = 0 := by
    rw [show Rᵀ * M = (Mᵀ * R)ᵀ by rw [Matrix.transpose_mul, Matrix.transpose_transpose],
      hnormal, Matrix.transpose_zero]
  have hcross1 : Matrix.trace (Rᵀ * Q) = 0 := by
    dsimp only [Q]
    rw [← Matrix.mul_assoc, hRtM, Matrix.zero_mul, Matrix.trace_zero]
  have hcross2 : Matrix.trace (Qᵀ * R) = 0 := by
    dsimp only [Q]
    rw [Matrix.transpose_mul, Matrix.mul_assoc, hnormal, Matrix.mul_zero,
      Matrix.trace_zero]
  have hexpand : Matrix.trace ((R - Q)ᵀ * (R - Q))
      = Matrix.trace (Rᵀ * R) + Matrix.trace (Qᵀ * Q) := by
    simp [Matrix.transpose_sub, Matrix.sub_mul, Matrix.mul_sub,
      Matrix.trace_sub, hcross1, hcross2]
  rw [hexpand]
  have hnonneg : 0 ≤ Matrix.trace (Qᵀ * Q) := by
    rw [← frobSq_eq_trace]
    simp only [frobSq]
    positivity
  exact le_add_of_nonneg_right hnonneg

/-- S5 的行满秩右逆构造：若 `M * Mr = 1`，则任意目标 `P` 都可由某个 `Bᵀ`
精确表示为 `M * Bᵀ`。这里 `Mr : d×n` 是右逆，不要求 `n ≤ d` 的显式假设；
`M * Mr = 1` 本身已蕴含训练行映射满射。该结论只给**训练行**零残差，
不涉及未见行、ridge 收缩、InfoNCE 或在线 SGD。 -/
theorem exists_readout_zero_train_error_of_right_inverse
    {n d k : ℕ} (M : Matrix (Fin n) (Fin d) ℝ)
    (Mr : Matrix (Fin d) (Fin n) ℝ) (hM : M * Mr = 1)
    (P : Matrix (Fin n) (Fin k) ℝ) :
    ∃ B : Matrix (Fin k) (Fin d) ℝ, M * Bᵀ = P := by
  refine ⟨(Mr * P)ᵀ, ?_⟩
  rw [Matrix.transpose_transpose, ← Matrix.mul_assoc, hM, Matrix.one_mul]

/-- 零训练误差是 Frobenius 平方误差的全局最小点（无需正规方程）。 -/
theorem frobSq_zero_minimal {n k : ℕ} (E : Matrix (Fin n) (Fin k) ℝ) :
    0 ≤ frobSq E := by
  simp only [frobSq]
  positivity

/-- 若线性方程 `M*Bᵀ=P` 有解，则训练误差可以精确到零，且任何其他读出的误差非负。
本定理只假设解存在；`n≤d` 且 `M` 满行秩时的存在性需另证，不能由本定理单独推出。 -/
theorem exact_interpolation_optimal
    {n d k : ℕ} (M : Matrix (Fin n) (Fin d) ℝ)
    (P : Matrix (Fin n) (Fin k) ℝ) (B : Matrix (Fin k) (Fin d) ℝ)
    (h : M * Bᵀ = P) (B' : Matrix (Fin k) (Fin d) ℝ) :
    frobSq (P - M * Bᵀ) ≤ frobSq (P - M * B'ᵀ) := by
  rw [h, sub_self]
  have hzero : frobSq (0 : Matrix (Fin n) (Fin k) ℝ) = 0 := by
    simp [frobSq]
  rw [hzero]
  exact frobSq_zero_minimal (P - M * B'ᵀ)

end SemanticSlotRank
