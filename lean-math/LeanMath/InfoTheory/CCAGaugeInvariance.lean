import Mathlib

/-!
# CCA 双投影规范不变性（DEV §2.2.173）

行向量约定：若 `z' = z * R`，则协方差 `Σ' = Rᵀ * Σ * R`。
两侧的变换分别为 `Ri`、`Rt`，交叉协方差为 `Sit`。白化矩阵 `Wi`、`Wt`
满足 `Wiᵀ * Sii * Wi = 1`（实现中使用对称正则化平方根；这里只假设白化等式）。

本文件证明三件事：

1. `whitenedCross_exact_gauge`：在精确候选白化 `Ri⁻¹ * Wi`、`Rt⁻¹ * Wt` 下，
   白化互协方差严格不变；
2. `relWhitener_orthogonal`：同一协方差的任意另一个白化矩阵，在原矩阵可逆时，
   只差一个右乘正交因子 `Q`；
3. `whitenedCross_charpoly_invariant` 与 `canonical_left_map_invariant`：
   白化因子的正交变化只把 `M` 变成 `Qiᵀ * M * Qt`，不改变 `MᵀM` 的特征多项式；
   对配套变换的奇异向量，典型方向 `W*U` 与 `W*V` 保持不变。

**边界**：不构造逆矩阵或平方根，不证明对称正定/可逆条件在有限样本上自动成立；
不证明 top-k 典型相关之和的最优性、不证明任意独立 SVD 的符号或重根子空间一致，
也不证明检索提升、有限样本估计误差、训练收敛或部署收益。特征多项式不变不等同于
逐奇异向量在任意 SVD 选择下相同。
-/

namespace CCAGaugeInvariance

open Matrix

variable {di dt k : ℕ}

/-- 有限维方阵的一侧逆也是另一侧逆（沿用 `mul_eq_one_comm`）。 -/
theorem mul_transpose_eq_one {d : ℕ} (Q : Matrix (Fin d) (Fin d) ℝ)
    (hQ : Qᵀ * Q = 1) : Q * Qᵀ = 1 :=
  mul_eq_one_comm.mp hQ

/-- 正交共轭保持特征多项式；这里采用与 `FrameBlindness` 相同的 Sylvester 证明。 -/
theorem charpoly_orthogonal_conj (S Q : Matrix (Fin dt) (Fin dt) ℝ)
    (hQ : Qᵀ * Q = 1) : (Qᵀ * S * Q).charpoly = S.charpoly := by
  have hQQ : Q * Qᵀ = 1 := mul_transpose_eq_one Q hQ
  calc
    (Qᵀ * S * Q).charpoly = (Qᵀ * (S * Q)).charpoly := by rw [Matrix.mul_assoc]
    _ = ((S * Q) * Qᵀ).charpoly := Matrix.charpoly_mul_comm _ _
    _ = (S * (Q * Qᵀ)).charpoly := by rw [Matrix.mul_assoc]
    _ = S.charpoly := by rw [hQQ, Matrix.mul_one]

/-- `Ri * Ri⁻¹ = 1` 的转置形式：`Riᵀ * (Ri⁻¹)ᵀ = 1`。 -/
theorem transpose_nonsing_inv_mul (R : Matrix (Fin di) (Fin di) ℝ)
    (hR : IsUnit R.det) : Rᵀ * R⁻¹ᵀ = 1 := by
  rw [← Matrix.transpose_mul, Matrix.nonsing_inv_mul R hR, Matrix.transpose_one]

/-- `(Ri⁻¹)ᵀ * Riᵀ = 1`，由 `Ri * Ri⁻¹ = 1` 转置。 -/
theorem transpose_mul_nonsing_inv (R : Matrix (Fin di) (Fin di) ℝ)
    (hR : IsUnit R.det) : R⁻¹ᵀ * Rᵀ = 1 := by
  rw [← Matrix.transpose_mul, Matrix.mul_nonsing_inv R hR, Matrix.transpose_one]

/-- G1：精确逆变换给出的白化因子使白化互协方差逐位不变。 -/
theorem whitenedCross_exact_gauge
    (Sit : Matrix (Fin di) (Fin dt) ℝ)
    (Wi : Matrix (Fin di) (Fin di) ℝ)
    (Wt : Matrix (Fin dt) (Fin dt) ℝ)
    (Ri : Matrix (Fin di) (Fin di) ℝ)
    (Rt : Matrix (Fin dt) (Fin dt) ℝ)
    (hRi : IsUnit Ri.det) (hRt : IsUnit Rt.det) :
    let Sit' := Riᵀ * Sit * Rt
    let Wi' := Ri⁻¹ * Wi
    let Wt' := Rt⁻¹ * Wt
    Wi'ᵀ * Sit' * Wt' = Wiᵀ * Sit * Wt := by
  dsimp only
  have hleft : Ri⁻¹ᵀ * Riᵀ = (1 : Matrix (Fin di) (Fin di) ℝ) :=
    transpose_mul_nonsing_inv Ri hRi
  have hright : Rt * Rt⁻¹ = (1 : Matrix (Fin dt) (Fin dt) ℝ) :=
    Matrix.mul_nonsing_inv Rt hRt
  simp only [Matrix.transpose_mul, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc Ri⁻¹ᵀ Riᵀ, hleft, Matrix.one_mul,
    ← Matrix.mul_assoc Rt Rt⁻¹, hright, Matrix.one_mul]

/-- G1b：同一变换也保持各自的白化等式；故候选 `Ri⁻¹*Wi` 确实是白化矩阵。 -/
theorem whitener_exact_gauge
    (Sii Wi Ri : Matrix (Fin di) (Fin di) ℝ) (hRi : IsUnit Ri.det) :
    (Ri⁻¹ * Wi)ᵀ * (Riᵀ * Sii * Ri) * (Ri⁻¹ * Wi)
      = Wiᵀ * Sii * Wi := by
  have hleft : Ri⁻¹ᵀ * Riᵀ = (1 : Matrix (Fin di) (Fin di) ℝ) :=
    transpose_mul_nonsing_inv Ri hRi
  have hright : Ri * Ri⁻¹ = (1 : Matrix (Fin di) (Fin di) ℝ) :=
    Matrix.mul_nonsing_inv Ri hRi
  simp only [Matrix.transpose_mul, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc Ri⁻¹ᵀ Riᵀ, hleft, Matrix.one_mul,
    ← Matrix.mul_assoc Ri Ri⁻¹, hright, Matrix.one_mul]

/-- G2：给定原白化矩阵可逆，任意另一白化矩阵 `W'` 都可写成 `W*Q`，
且 `Qᵀ*Q=1`。不要求事先知道 `W'` 可逆。 -/
theorem relWhitener_orthogonal
    (S W W' : Matrix (Fin di) (Fin di) ℝ)
    (hW : Wᵀ * S * W = 1) (hW' : W'ᵀ * S * W' = 1)
    (hWunit : IsUnit W.det) :
    let Q := W⁻¹ * W'
    W' = W * Q ∧ Qᵀ * Q = 1 := by
  let Q := W⁻¹ * W'
  change W' = W * Q ∧ Qᵀ * Q = 1
  have hWQ : W * Q = W' := by
    dsimp only [Q]
    rw [← Matrix.mul_assoc, Matrix.mul_nonsing_inv W hWunit, Matrix.one_mul]
  constructor
  · exact hWQ.symm
  · have hfactor : (W * Q)ᵀ * S * (W * Q) = Qᵀ * (Wᵀ * S * W) * Q := by
      simp only [Matrix.transpose_mul, Matrix.mul_assoc]
    rw [hWQ] at hfactor
    rw [hW', hW] at hfactor
    simpa using hfactor.symm

/-- G3：两侧任意正交白化变化后，右交叉 Gram `MᵀM` 仅被正交共轭。 -/
theorem whitenedCross_orthogonal_change
    (M : Matrix (Fin di) (Fin dt) ℝ)
    (Qi : Matrix (Fin di) (Fin di) ℝ)
    (Qt : Matrix (Fin dt) (Fin dt) ℝ)
    (hQi : Qiᵀ * Qi = 1) (_hQt : Qtᵀ * Qt = 1) :
    ((Qiᵀ * M * Qt)ᵀ * (Qiᵀ * M * Qt))
      = Qtᵀ * (Mᵀ * M) * Qt := by
  have hQi' : Qi * Qiᵀ = 1 := mul_transpose_eq_one Qi hQi
  calc
    (Qiᵀ * M * Qt)ᵀ * (Qiᵀ * M * Qt)
        = Qtᵀ * (Mᵀ * (Qi * (Qiᵀ * (M * Qt)))) := by
          simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
    _ = Qtᵀ * (Mᵀ * (M * Qt)) := by
          rw [← Matrix.mul_assoc Qi Qiᵀ (M * Qt), hQi', Matrix.one_mul]
    _ = Qtᵀ * (Mᵀ * M) * Qt := by
          simp only [Matrix.mul_assoc]

/-- G3b：故 `MᵀM` 的特征多项式不变；在有限维实谱解释下即典型相关平方的多重集不变。 -/
theorem whitenedCross_charpoly_invariant
    (M : Matrix (Fin di) (Fin dt) ℝ)
    (Qi : Matrix (Fin di) (Fin di) ℝ)
    (Qt : Matrix (Fin dt) (Fin dt) ℝ)
    (hQi : Qiᵀ * Qi = 1) (hQt : Qtᵀ * Qt = 1) :
    ((Qiᵀ * M * Qt)ᵀ * (Qiᵀ * M * Qt)).charpoly
      = (Mᵀ * M).charpoly := by
  rw [whitenedCross_orthogonal_change M Qi Qt hQi hQt]
  exact charpoly_orthogonal_conj (Mᵀ * M) Qt hQt

/-- G4：若左奇异向量按 `U' = Qiᵀ*U` 配套变换，则典型方向 `W*U` 不变。
`U` 可以只取前 k 列；不要求它是完整方阵。 -/
theorem canonical_left_map_invariant
    (W Qi : Matrix (Fin di) (Fin di) ℝ)
    (U : Matrix (Fin di) (Fin k) ℝ) (hQi : Qiᵀ * Qi = 1) :
    (W * Qi) * (Qiᵀ * U) = W * U := by
  have hQi' : Qi * Qiᵀ = 1 := mul_transpose_eq_one Qi hQi
  rw [← Matrix.mul_assoc (W * Qi) Qiᵀ U, Matrix.mul_assoc W Qi Qiᵀ,
    hQi', Matrix.mul_one]

/-- G4b：右侧典型方向同理，`V' = Qtᵀ*V`。 -/
theorem canonical_right_map_invariant
    (W Qt : Matrix (Fin dt) (Fin dt) ℝ)
    (V : Matrix (Fin dt) (Fin k) ℝ) (hQt : Qtᵀ * Qt = 1) :
    (W * Qt) * (Qtᵀ * V) = W * V :=
  canonical_left_map_invariant W Qt V hQt

end CCAGaugeInvariance
