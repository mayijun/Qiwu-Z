import Mathlib
import LeanMath.AntiCollapse.SecondOrder.TokenVarianceFloor

/-! # 跨图 token FIFO 上的协方差秩证书：为什么单图方差下界不够

对应 `math/dev.md` §2.2.98（C347 后的候选机制）。§2.2.97 的逐维方差下界
`L_var = (1/d) Σ_k max(0, γ - σ_k)²` 只约束每维尺度；本文件把三件事形式化：

* **K1（联合零集是满秩证书）**：若 d×d 协方差矩阵非对角为零、对角严格正，
  则它的秩恰为 d。因此"逐维方差 ≥ γ² + 非对角相关为零"的联合零集只含满秩场。
* **K2（单图不可达）**：N 行 token 的 Gram 矩阵秩 ≤ N；当 N < d 时，它不可能
  同时是非对角为零且对角严格正。这就是 `queue_vicreg` 在 `n < d+1` 时把协方差项
  乘 0 的代数原因：单图 J=256 < d=768 时联合零集为空，强推只会把活跃子空间
  旋转/压到少数坐标。跨图 FIFO（N ≥ d+1）才使它可估。
* **K3（方差下界单独不排除 rank-1）**：取方向恒为 1 的 rank-1 场
  `x_{i,j} = a_i`，只要 `cvar(a) ≥ γ²`，每一维的方差都等于 `cvar(a)`，逐维 hinge
  全为 0，而该场秩 ≤ 1。故 §2.2.97 的软下界**不是**秩证书，必须与协方差项联用。

不验证：经验相关矩阵的估计误差、FIFO 陈旧性、优化可达性、与 CE/蒸馏损失的
相互作用、训练收益、语义对齐或收敛。这些都是实现/统计边界。
-/

namespace TokenFIFOCovariance

open TokenVarianceFloor
open Matrix

/-! ## K1：非对角为零且对角严格正 ⇒ 满秩 -/

/-- 对角矩阵的秩等于非零对角元个数；对角元全正时为 d。 -/
theorem rank_diagonal_of_pos {d : ℕ} (v : Fin d → ℝ) (hv : ∀ i, 0 < v i) :
    (Matrix.diagonal v).rank = d := by
  rw [Matrix.rank_diagonal]
  have hcard : Fintype.card {i : Fin d // v i ≠ 0} = Fintype.card (Fin d) := by
    apply Fintype.card_congr
    refine Equiv.subtypeUnivEquiv ?_
    intro i
    exact (hv i).ne'
  simpa using hcard

/-- **K1（联合零集证书）**：`C = diag(v)` 且 `v > 0` 时 `rank C = d`。
即"非对角相关为零 + 逐维方差严格正"的零集只含满秩场。 -/
theorem rank_eq_dim_of_diagonal_pos {d : ℕ} (C : Matrix (Fin d) (Fin d) ℝ)
    (v : Fin d → ℝ) (hdiag : C = Matrix.diagonal v) (hv : ∀ i, 0 < v i) :
    C.rank = d := by
  rw [hdiag, rank_diagonal_of_pos v hv]

/-! ## K2：N 行 token 的 Gram 秩 ≤ N；N < d 时联合零集不可达 -/

/-- N 行、d 列的 token 矩阵，其 Gram 矩阵秩不超过 N。 -/
theorem gram_rank_le_rows {N d : ℕ} (X : Matrix (Fin N) (Fin d) ℝ) :
    (Xᵀ * X).rank ≤ N := by
  rw [Matrix.rank_transpose_mul_self]
  exact Matrix.rank_le_height X

/-- **K2（单图不可达）**：当 token 行数 N < 维度 d 时，Gram 矩阵不可能同时
是非对角为零、对角严格正。这就是单图 256 token（d=768）上协方差零集为空、
`queue_vicreg` 在 `n < d+1` 时禁用协方差项的代数依据。 -/
theorem no_diagonal_pos_gram_of_rows_lt {N d : ℕ} (hNd : N < d)
    (X : Matrix (Fin N) (Fin d) ℝ) (v : Fin d → ℝ) (hv : ∀ i, 0 < v i) :
    Xᵀ * X ≠ Matrix.diagonal v := by
  intro h
  have hrank : (Xᵀ * X).rank = d := by
    rw [h, rank_diagonal_of_pos v hv]
  have hle : (Xᵀ * X).rank ≤ N := gram_rank_le_rows X
  omega

/-! ## K3：方差下界单独不排除 rank-1 -/

/-- **K3（rank-1 见证）**：方向恒为 1 的 rank-1 场 `x_{i,j} = a_i` 在
`cvar(a) ≥ γ²` 时每一维方差都等于 `cvar(a) ≥ γ²`，逐维 hinge 全为 0，
而该场秩 ≤ 1。因此逐维方差下界不能作为秩证书。 -/
theorem rank_one_hinge_zero {N d : ℕ} (a : Fin N → ℝ) (γ : ℝ)
    (hγ : 0 ≤ γ) (hfloor : γ ^ 2 ≤ cvar a) :
    (∀ _j : Fin d, hinge γ (cvar (fun i => a i * (1 : ℝ))) = 0) ∧
      (Matrix.of (fun (i : Fin N) (_j : Fin d) => a i)).rank ≤ 1 := by
  have hcv : 0 ≤ cvar a := le_trans (sq_nonneg γ) hfloor
  constructor
  · intro _j
    have hvar : cvar (fun i => a i * (1 : ℝ)) = cvar a := by
      simp
    rw [hvar]
    exact (hinge_eq_zero_iff hγ hcv).mpr hfloor
  · have h := Matrix.rank_vecMulVec_le a (fun _ : Fin d => (1 : ℝ))
    simpa [Matrix.vecMulVec] using h

/-- 具体的 rank-1 见证：`a ≡ 1` 时 `cvar(a) = 0`，只覆盖 γ=0 的退化情形；
非零散布的 `a` 才是 K3 的一般形式。 -/
theorem rank_one_constant_example {N d : ℕ} (hN : N ≠ 0) :
    (∀ _j : Fin d, hinge 0 (cvar (fun _i : Fin N => (1 : ℝ))) = 0) := by
  intro _j
  have hcv : 0 ≤ cvar (fun _i : Fin N => (1 : ℝ)) := cvar_nonneg hN _
  simpa using (hinge_eq_zero_iff (le_refl (0 : ℝ)) hcv).mpr (by simpa using hcv)

end TokenFIFOCovariance
