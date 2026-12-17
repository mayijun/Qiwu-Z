import Mathlib

/-!
# 多视图 CCA / GCCA：共同正交规范、SUMCOR 交叉项与 GCCA 最小二乘消元

对应 `math/dev.md` §2.2.204。约定样本矩阵 `Xₐ : ℝ^{n×dₐ}`，投影
`Wₐ : ℝ^{dₐ×k}`，视图得分 `Yₐ = XₐWₐ : ℝ^{n×k}`，共同表示
`G : ℝ^{n×k}`。

本文件只证明有限维实矩阵代数：

1. `pairScore_common_orthogonal`：所有视图共同右乘正交 `Q` 时，SUMCOR 的
   逐对交叉迹不变；`gccaViewLoss_common_orthogonal` 同理。故共同坐标旋转
   不由目标本身确定。
2. `sumcor_two_views_ordered`：两视图、有序视图对的 SUMCOR 交叉项是
   `2 tr(U₀ᵀU₁)`；无序对写法没有因子 2。
3. `gccaViewLoss_normal_eq_optimal`：若 `Xᵀ(XW-G)=0`，则对任意 `V`，
   `||XV-G||² = ||XW-G||² + ||X(V-W)||²`。所以 `W` 是全局最小二乘解；
   不要求 `XᵀX` 可逆，也不声称解唯一。
4. `gccaViewLoss_min_eq_norm_sub_fit`：在同一正规方程下，最小残差为
   `||G||² - ||XW||²`。
5. `gccaLoss_min_eq_card_norm_sub_sum_fit`：多视图求和版本。若另设
   `GᵀG=1`，则 `||G||²=k`，总残差为 `Mk - Σₐ||XₐWₐ||²`。

**不覆盖**：MCCA 各视图分别白化约束下的 SVD/特征向量最优性、GCCA 中 `G`
的 top-k 特征解存在性与完整交替算法收敛、典型相关系数估计误差、缺失模态、
非线性/核方法、小 batch 协方差估计、检索或机器人控制收益。这些需要单独的
统计、优化或实验命题。
-/

namespace MultiViewCCA

open Matrix

variable {n k : ℕ}

/-- 得分矩阵的 Frobenius 平方；`trace(YᵀY)=ΣᵢⱼYᵢⱼ²`。 -/
noncomputable def frobSq (Y : Matrix (Fin n) (Fin k) ℝ) : ℝ :=
  (Yᵀ * Y).trace

/-- 一对视图的 SUMCOR 交叉分。 -/
noncomputable def pairScore (U V : Matrix (Fin n) (Fin k) ℝ) : ℝ :=
  (Uᵀ * V).trace

/-- 固定共同表示时，单个视图的 GCCA 最小二乘损失。 -/
noncomputable def gccaViewLoss {d : ℕ}
    (X : Matrix (Fin n) (Fin d) ℝ) (W : Matrix (Fin d) (Fin k) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) : ℝ :=
  frobSq (X * W - G)

/-- `tr(YᵀZ)=tr(ZᵀY)`。 -/
theorem trace_cross_symm (Y Z : Matrix (Fin n) (Fin k) ℝ) :
    (Yᵀ * Z).trace = (Zᵀ * Y).trace := by
  calc
    (Yᵀ * Z).trace = ((Yᵀ * Z)ᵀ).trace := (Matrix.trace_transpose _).symm
    _ = (Zᵀ * Y).trace := by
      rw [Matrix.transpose_mul, Matrix.transpose_transpose]

/-- `pairScore` 对称。 -/
theorem pairScore_symm (U V : Matrix (Fin n) (Fin k) ℝ) :
    pairScore U V = pairScore V U :=
  trace_cross_symm U V

/-- 两视图的有序对交叉项等于两倍无序对交叉项。 -/
theorem sumcor_two_views_ordered (U₀ U₁ : Matrix (Fin n) (Fin k) ℝ) :
    pairScore U₀ U₁ + pairScore U₁ U₀ = 2 * pairScore U₀ U₁ := by
  rw [pairScore_symm U₀ U₁]
  ring

/-- 正交矩阵也有 `Q*Qᵀ=1`。 -/
theorem orthogonal_mul_transpose {Q : Matrix (Fin k) (Fin k) ℝ}
    (hQ : Qᵀ * Q = 1) : Q * Qᵀ = 1 :=
  mul_eq_one_comm.mp hQ

/-- 共同正交变换不改变一对视图的交叉迹。 -/
theorem pairScore_common_orthogonal
    (U V : Matrix (Fin n) (Fin k) ℝ) (Q : Matrix (Fin k) (Fin k) ℝ)
    (hQ : Qᵀ * Q = 1) : pairScore (U * Q) (V * Q) = pairScore U V := by
  have hQQ : Q * Qᵀ = 1 := orthogonal_mul_transpose hQ
  unfold pairScore
  have hassoc : (U * Q)ᵀ * (V * Q) = Qᵀ * (Uᵀ * V) * Q := by
    simp only [Matrix.transpose_mul, Matrix.mul_assoc]
  change ((U * Q)ᵀ * (V * Q)).trace = (Uᵀ * V).trace
  rw [hassoc, Matrix.trace_mul_cycle Qᵀ (Uᵀ * V) Q]
  rw [hQQ, Matrix.one_mul]

/-- 正交右乘保持 Frobenius 平方。 -/
theorem frobSq_mul_orthogonal (Y : Matrix (Fin n) (Fin k) ℝ)
    (Q : Matrix (Fin k) (Fin k) ℝ) (hQ : Qᵀ * Q = 1) :
    frobSq (Y * Q) = frobSq Y := by
  exact pairScore_common_orthogonal Y Y Q hQ

/-- 任意可逆右坐标变换配合逆投影，不改变 GCCA 视图损失。 -/
theorem gccaViewLoss_right_gauge {d : ℕ}
    (X : Matrix (Fin n) (Fin d) ℝ) (R : Matrix (Fin d) (Fin d) ℝ)
    (W : Matrix (Fin d) (Fin k) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) (hR : IsUnit R.det) :
    gccaViewLoss (X * R) (R⁻¹ * W) G = gccaViewLoss X W G := by
  have hXR : (X * R) * (R⁻¹ * W) = X * W := by
    calc
      (X * R) * (R⁻¹ * W) = X * (R * R⁻¹) * W := by
        simp only [Matrix.mul_assoc]
      _ = X * W := by rw [Matrix.mul_nonsing_inv R hR, Matrix.mul_one]
  unfold gccaViewLoss
  rw [hXR]

/-- 共同正交变换不改变 GCCA 视图残差。 -/
theorem gccaViewLoss_common_orthogonal {d : ℕ}
    (X : Matrix (Fin n) (Fin d) ℝ) (W : Matrix (Fin d) (Fin k) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) (Q : Matrix (Fin k) (Fin k) ℝ)
    (hQ : Qᵀ * Q = 1) :
    gccaViewLoss X (W * Q) (G * Q) = gccaViewLoss X W G := by
  have hxw : X * (W * Q) = X * W * Q := (Matrix.mul_assoc X W Q).symm
  have h : X * (W * Q) - G * Q = (X * W - G) * Q := by
    rw [hxw, Matrix.sub_mul]
  unfold gccaViewLoss
  rw [h]
  exact frobSq_mul_orthogonal (X * W - G) Q hQ

/-- Frobenius 展开：`||E+Z||² = ||E||² + ||Z||² + 2 tr(ZᵀE)`。 -/
theorem frobSq_add (E Z : Matrix (Fin n) (Fin k) ℝ) :
    frobSq (E + Z) = frobSq E + frobSq Z + 2 * (Zᵀ * E).trace := by
  unfold frobSq
  simp only [Matrix.transpose_add, Matrix.add_mul, Matrix.mul_add,
    Matrix.trace_add]
  rw [trace_cross_symm E Z]
  ring

/-- 正规方程给出的残差与任意可行的增量得分正交（在 Frobenius 内积下）。 -/
theorem normal_eq_increment_trace_zero {d : ℕ}
    (X : Matrix (Fin n) (Fin d) ℝ) (W : Matrix (Fin d) (Fin k) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) (V : Matrix (Fin d) (Fin k) ℝ)
    (h : Xᵀ * (X * W - G) = 0) :
    ((X * (V - W))ᵀ * (X * W - G)).trace = 0 := by
  have hz : (X * (V - W))ᵀ * (X * W - G) = 0 := by
    rw [Matrix.transpose_mul, Matrix.mul_assoc, h, Matrix.mul_zero]
  rw [hz]
  simp

/-- GCCA 单视图的 Pythagoras / 全局最优性；不要求 `XᵀX` 可逆。 -/
theorem gccaViewLoss_normal_eq_optimal {d : ℕ}
    (X : Matrix (Fin n) (Fin d) ℝ) (W : Matrix (Fin d) (Fin k) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ)
    (h : Xᵀ * (X * W - G) = 0) (V : Matrix (Fin d) (Fin k) ℝ) :
    gccaViewLoss X V G =
      gccaViewLoss X W G + frobSq (X * (V - W)) := by
  have htrace := normal_eq_increment_trace_zero X W G V h
  have hdecomp : X * V = X * W + X * (V - W) := by
    rw [← Matrix.mul_add]
    congr 1
    abel
  unfold gccaViewLoss
  rw [hdecomp]
  have harg : X * W + X * (V - W) - G = (X * W - G) + X * (V - W) := by
    abel
  rw [harg, frobSq_add, htrace]
  ring

/-- `frobSq(-Y)=frobSq Y`。 -/
theorem frobSq_neg (Y : Matrix (Fin n) (Fin k) ℝ) :
    frobSq (-Y) = frobSq Y := by
  unfold frobSq
  simp only [Matrix.transpose_neg, Matrix.neg_mul, Matrix.mul_neg]
  rw [neg_neg]

/-- 正规方程下的最小残差：`||G||² - ||XW||²`。 -/
theorem gccaViewLoss_min_eq_norm_sub_fit {d : ℕ}
    (X : Matrix (Fin n) (Fin d) ℝ) (W : Matrix (Fin d) (Fin k) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ)
    (h : Xᵀ * (X * W - G) = 0) :
    gccaViewLoss X W G = frobSq G - frobSq (X * W) := by
  have hop := gccaViewLoss_normal_eq_optimal X W G h 0
  have hzero : X * (0 - W) = -(X * W) := by simp
  simp only [hzero] at hop
  have hbase : gccaViewLoss X 0 G = frobSq G := by
    unfold gccaViewLoss
    simpa using frobSq_neg G
  rw [hbase, frobSq_neg] at hop
  linarith

variable {μ : Type*} [Fintype μ]

/-- 多视图总损失。 -/
noncomputable def gccaLoss (d : μ → ℕ)
    (X : ∀ a, Matrix (Fin n) (Fin (d a)) ℝ)
    (W : ∀ a, Matrix (Fin (d a)) (Fin k) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) : ℝ :=
  ∑ a, gccaViewLoss (X a) (W a) G

/-- 每个视图都满足正规方程时，总损失可消去投影矩阵。 -/
theorem gccaLoss_min_eq_card_norm_sub_sum_fit (d : μ → ℕ)
    (X : ∀ a, Matrix (Fin n) (Fin (d a)) ℝ)
    (W : ∀ a, Matrix (Fin (d a)) (Fin k) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ)
    (h : ∀ a, (X a)ᵀ * (X a * W a - G) = 0) :
    gccaLoss d X W G =
      (Fintype.card μ : ℝ) * frobSq G - ∑ a, frobSq (X a * W a) := by
  unfold gccaLoss
  calc
    ∑ a, gccaViewLoss (X a) (W a) G
        = ∑ a, (frobSq G - frobSq (X a * W a)) := by
          apply Finset.sum_congr rfl
          intro a _
          exact gccaViewLoss_min_eq_norm_sub_fit (X a) (W a) G (h a)
    _ = (∑ _a : μ, frobSq G) - ∑ a, frobSq (X a * W a) := by
          rw [Finset.sum_sub_distrib]
    _ = (Fintype.card μ : ℝ) * frobSq G - ∑ a, frobSq (X a * W a) := by
          simp [Finset.sum_const, Finset.card_univ]

/-- 若 `GᵀG=1`，则 `frobSq G=k`；这是 GCCA 防止零解所需的归一化。 -/
theorem frobSq_of_orthonormal_columns
    (G : Matrix (Fin n) (Fin k) ℝ) (hG : Gᵀ * G = 1) :
    frobSq G = (k : ℝ) := by
  unfold frobSq
  rw [hG]
  simp [Matrix.trace]

/-- 没有 `GᵀG=1` 时，`G=0,W=0` 使 GCCA 损失为 0；故必须排除零解。 -/
theorem gccaViewLoss_zero_zero {d : ℕ}
    (X : Matrix (Fin n) (Fin d) ℝ) :
    gccaViewLoss X (0 : Matrix (Fin d) (Fin k) ℝ)
      (0 : Matrix (Fin n) (Fin k) ℝ) = 0 := by
  unfold gccaViewLoss frobSq
  simp

/-- 有序多视图 SUMCOR：包含所有 `(a,b)`，因此 `(a,b)` 与 `(b,a)` 各计一次。 -/
noncomputable def sumcorOrdered
    (Y : ∀ _a : μ, Matrix (Fin n) (Fin k) ℝ) : ℝ :=
  ∑ a : μ, ∑ b : μ, pairScore (Y a) (Y b)

/-- 有序 SUMCOR 等于所有视图得分之和的 Frobenius 平方。 -/
theorem sumcor_ordered_eq_frob_sum
    (Y : ∀ _a : μ, Matrix (Fin n) (Fin k) ℝ) :
    sumcorOrdered Y = frobSq (∑ a, Y a) := by
  unfold sumcorOrdered pairScore frobSq
  simp only [Matrix.transpose_sum, Matrix.sum_mul, Matrix.mul_sum,
    Matrix.trace_sum]
  rw [Finset.sum_comm]

/-- 各视图都有 `YₐᵀYₐ=1` 时，有序 SUMCOR 的对角项总和为 `M*k`。 -/
theorem sumcor_ordered_diag_eq_card_mul_k
    (Y : ∀ _a : μ, Matrix (Fin n) (Fin k) ℝ)
    (h : ∀ a, (Y a)ᵀ * (Y a) = 1) :
    ∑ a, pairScore (Y a) (Y a) = (Fintype.card μ : ℝ) * k := by
  calc
    ∑ a, pairScore (Y a) (Y a) = ∑ _a : μ, (k : ℝ) := by
      apply Finset.sum_congr rfl
      intro a _
      unfold pairScore
      rw [h a]
      simp [Matrix.trace]
    _ = (Fintype.card μ : ℝ) * k := by
      simp [Finset.sum_const, Finset.card_univ]

end MultiViewCCA
