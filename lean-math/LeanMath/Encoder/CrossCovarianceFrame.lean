import Mathlib

/-!
# 交叉协方差与相对标架：秩上界、共模消除与谱不变性（DEV §2.2.127）

本文件形式化 C_xy 目标的四个核心代数事实：

1. `crossCov_rank_le_shared`：若两模态特征都是同一个 k 维共享潜变量的线性函数，
   则配对交叉协方差的秩不超过 k。任何只依赖 C_xy 的目标都不能创造超过 k
   的共享维数；它只能旋转/缩放已经存在的共享子空间。
2. `trace_cross_gram_orthogonal`：在正交帧变换下，白化交叉谱的二阶能量
   `tr(TᵀT)` 不变。因此只最大化该能量（或只看其残差谱）的目标仍然对相对
   标架盲目，不能定帧；定帧需要非谱泛函（如 `tr(T)`）或配对 identity 目标。
3. `centerRows_of_const`：逐模态中心化精确消除常数共模；`C_xy` 只看见样本
   特异变化，常数共模不进入交叉协方差。
4. `trace_frame_witness`：`tr(T)` 不是正交不变的，给出一个 2×2 witness，
   说明它可以区分相对标架。

边界：只做有限维实矩阵代数。不形式化白化矩阵 `Σ^{-1/2}` 的存在性、
典范相关的谱上界 `σ_i ≤ 1`、有限样本噪声分布、优化动力学或训练收益；
`C_xy` 能否在真实数据上超过配对置换 null 属于统计/实验问题。
-/

namespace CrossCovarianceFrame

open Matrix

/-- C1：若 `X = S * A`、`Y = S * B`，则 `Xᵀ * Y` 的秩不超过共享潜变量维数 `k`。 -/
theorem crossCov_rank_le_shared {n k d : ℕ}
    (S : Matrix (Fin n) (Fin k) ℝ) (A B : Matrix (Fin k) (Fin d) ℝ) :
    (((S * A)ᵀ * (S * B)).rank) ≤ k := by
  calc
    ((S * A)ᵀ * (S * B)).rank ≤ (S * A)ᵀ.rank := Matrix.rank_mul_le_left _ _
    _ = (S * A).rank := Matrix.rank_transpose _
    _ ≤ S.rank := Matrix.rank_mul_le_left _ _
    _ ≤ k := by simpa using Matrix.rank_le_width S

/-- C2：逐行中心化算子 `X i j - (1/n) Σ_k X k j`。 -/
noncomputable def centerRows {n d : ℕ} (X : Matrix (Fin n) (Fin d) ℝ) :
    Matrix (Fin n) (Fin d) ℝ :=
  fun i j => X i j - (1 / (n : ℝ)) * ∑ k, X k j

/-- C2：常数共模行经中心化后精确为零。 -/
theorem centerRows_of_const {n d : ℕ} (hn : 0 < n) (a : Fin d → ℝ) :
    centerRows (n := n) (d := d) (fun _ j => a j) = 0 := by
  ext i j
  simp [centerRows, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  field_simp
  ring

/-- C3 辅助：正交共轭不改变迹。 -/
theorem trace_conj_orthogonal {d : ℕ}
    (Q A : Matrix (Fin d) (Fin d) ℝ) (h : Qᵀ * Q = 1) :
    (Q * A * Qᵀ).trace = A.trace := by
  rw [Matrix.trace_mul_cycle Q A Qᵀ]
  rw [h, Matrix.one_mul]

/-- C3：正交帧变换下，白化交叉谱的二阶能量不变。

`Q₁`、`Q₂` 分别作用于两个模态；`T` 的白化已在假设中完成（即把 `C`
视为已白化的交叉协方差）。结论说明 `tr(TᵀT)` 对相对标架 `Q₁, Q₂` 不敏感。 -/
theorem trace_cross_gram_orthogonal {d : ℕ}
    (Q₁ Q₂ C : Matrix (Fin d) (Fin d) ℝ)
    (h₁ : Q₁ᵀ * Q₁ = 1) (h₂ : Q₂ᵀ * Q₂ = 1) :
    ((Q₁ * C * Q₂ᵀ)ᵀ * (Q₁ * C * Q₂ᵀ)).trace = (Cᵀ * C).trace := by
  have ht : (Q₁ * C * Q₂ᵀ)ᵀ = Q₂ * Cᵀ * Q₁ᵀ := by
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
    exact (Matrix.mul_assoc _ _ _).symm
  calc
    ((Q₁ * C * Q₂ᵀ)ᵀ * (Q₁ * C * Q₂ᵀ)).trace
        = (Q₂ * Cᵀ * Q₁ᵀ * Q₁ * C * Q₂ᵀ).trace := by
          rw [ht]
          simp only [Matrix.mul_assoc]
    _ = (Q₂ * Cᵀ * C * Q₂ᵀ).trace := by
          simp [h₁, Matrix.mul_assoc]
    _ = (Cᵀ * C).trace := by
          have hassoc : Q₂ * Cᵀ * C * Q₂ᵀ = Q₂ * (Cᵀ * C) * Q₂ᵀ := by
            noncomm_ring
          rw [hassoc]
          exact trace_conj_orthogonal Q₂ (Cᵀ * C) h₂

/-- C4：2×2 交换矩阵。 -/
def swap2 : Matrix (Fin 2) (Fin 2) ℝ :=
  fun i j => if (i = 0 ∧ j = 1) ∨ (i = 1 ∧ j = 0) then 1 else 0

/-- C4：交换矩阵是正交的。 -/
theorem swap2_orthogonal : swap2ᵀ * swap2 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [swap2, Matrix.mul_apply]

/-- C4：`tr(Q₁ * C * Q₂ᵀ)` 不是正交不变的：取 `Q₁ = 1`、`Q₂ = swap2`、
`C = 1`，迹从 2 变为 0。 -/
theorem trace_frame_witness :
    ∃ (Q₁ Q₂ C : Matrix (Fin 2) (Fin 2) ℝ),
      Q₁ᵀ * Q₁ = 1 ∧ Q₂ᵀ * Q₂ = 1 ∧ (Q₁ * C * Q₂ᵀ).trace ≠ C.trace := by
  refine ⟨1, swap2, 1, by simp, swap2_orthogonal, ?_⟩
  have hswap : swap2ᵀ.trace = 0 := by
    simp [Matrix.trace, swap2]
  have hone : (1 : Matrix (Fin 2) (Fin 2) ℝ).trace = 2 := by
    simp [Matrix.trace]
  simp [hswap, hone]

/-- C5：3 个中心化样本上，配对交叉协方差可为零也可非零。

`x=(1,-1,0)`、`y=(1,1,-2)` 给出零交叉协方差；`x` 与自身给出 2。
三者都零均值，故没有额外的配对信息时，样本 `C_xy` 无法区分“共享信号”与
“样本特异噪声”。 -/
theorem centered_cross_witness :
    (∑ i : Fin 3, (![1, -1, 0] : Fin 3 → ℝ) i = 0) ∧
    (∑ i : Fin 3, (![1, 1, -2] : Fin 3 → ℝ) i = 0) ∧
    (∑ i : Fin 3, (![1, -1, 0] : Fin 3 → ℝ) i * (![1, 1, -2] : Fin 3 → ℝ) i = 0) ∧
    (∑ i : Fin 3, (![1, -1, 0] : Fin 3 → ℝ) i * (![1, -1, 0] : Fin 3 → ℝ) i = 2) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num [Fin.sum_univ_three]

/-- C6：样本空间上的求和线性泛函。 -/
noncomputable def sumLM (n : ℕ) : (Fin n → ℝ) →ₗ[ℝ] ℝ where
  toFun v := ∑ i, v i
  map_add' x y := by simp [Finset.sum_add_distrib]
  map_smul' c x := by simp [Finset.mul_sum]

/-- C6：`n > 0` 时求和泛函非零。 -/
theorem sumLM_ne_zero {n : ℕ} (hn : 0 < n) : sumLM n ≠ 0 := by
  intro h
  have h1 := congrArg (fun f : (Fin n → ℝ) →ₗ[ℝ] ℝ => f (fun _ => 1)) h
  have h2 : (∑ _ : Fin n, (1 : ℝ)) = n := by simp
  simp [sumLM, h2] at h1
  omega

/-- C6：中心化（每列和为零）后，样本维度的秩至多 `n-1`。

这是 B=1 小 batch 的硬边界：`n` 个配对样本最多张成 `n-1` 维中心化空间，
因此 `C_xy` 的秩至多 `n-1`，无法用它估计/定帧超过 `n-1` 个方向。 -/
theorem rank_le_pred_of_col_sum_zero {n d : ℕ} (hn : 0 < n)
    (X : Matrix (Fin n) (Fin d) ℝ) (h : ∀ j, ∑ i, X i j = 0) :
    X.rank ≤ n - 1 := by
  rw [Matrix.rank_eq_finrank_span_cols]
  have hle : Submodule.span ℝ (Set.range X.col) ≤ LinearMap.ker (sumLM n) := by
    rw [Submodule.span_le]
    rintro v ⟨j, rfl⟩
    simp [sumLM, h j]
  have hker : Module.finrank ℝ (LinearMap.ker (sumLM n)) = n - 1 := by
    have h1 := Module.Dual.finrank_ker_add_one_of_ne_zero (sumLM_ne_zero hn)
    rw [Module.finrank_fintype_fun_eq_card, Fintype.card_fin] at h1
    omega
  exact (Submodule.finrank_mono hle).trans_eq hker

end CrossCovarianceFrame
