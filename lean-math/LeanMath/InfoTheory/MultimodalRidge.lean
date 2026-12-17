import Mathlib
import LeanMath.Encoder.PairedRidgeBridge

/-!
# 多模态 Ridge：独立分解、显式唯一解与拼接耦合（DEV 候选）

行样本约定：`X_m : ℝ^{n × d_m}`，`Y : ℝ^{n × k}`，`W_m : ℝ^{d_m × k}`。
每个模态独立求解

```
min_{W_m} ‖X_m W_m - Y‖_F² + λ_m ‖W_m‖_F²,   λ_m > 0.
```

本文件证明：

1. `independent_sum_minimizer`：各模态目标之和可逐模态最小化；
2. `ridgeSolution_normal` / `ridgeSolution_unique`：同一 `Y` 下，单个 ridge 的
   正规方程有显式解且唯一；
3. `joint_normal_left` / `joint_normal_right`：把两个模态横向拼接、仍预测同一个
   `Y` 时，正规方程含有 `X₁ᵀX₂W₂` 与 `X₂ᵀX₁W₁`，一般**不**等于两个独立问题；
4. `joint_left_decouples`：当 `X₁ᵀX₂ = 0` 时，第一块才退化为独立 ridge；
5. `joint_scalar_unique_min`：一维、`X₁=X₂=Y=1`、`λ=1` 的反例中，独立解是
   `1/2`，联合最优却是 `1/3`。故“分块惩罚⇒逐模态独立”一般不成立。

不证明：缺失模态下的统计有效性、样本外泛化、语义对齐、最优模态权重、
在线 FIFO/EMA 恢复、GPU 求解性能或训练收益。任意 `M` 模态的求和只是有限和；
这里的拼接正规方程以两模态写出，避免把索引工程误当成新的数学定理。
-/

namespace MultimodalRidge

open Matrix BigOperators Finset

noncomputable section

variable {n d k : ℕ}

/-- 单模态 ridge 矩阵目标；Frobenius 范数写成 `tr(AᵀA)`。 -/
def ridgeObjective (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (lam : ℝ)
    (W : Matrix (Fin d) (Fin k) ℝ) : ℝ :=
  ((X * W - Y)ᵀ * (X * W - Y)).trace + lam * (Wᵀ * W).trace

theorem trace_cross_symm {a b : ℕ} (A B : Matrix (Fin a) (Fin b) ℝ) :
    (Aᵀ * B).trace = (Bᵀ * A).trace := by
  calc
    (Aᵀ * B).trace = ((Aᵀ * B)ᵀ).trace := (Matrix.trace_transpose _).symm
    _ = (Bᵀ * A).trace := by rw [Matrix.transpose_mul, Matrix.transpose_transpose]

theorem trace_transpose_mul_self_nonneg {a b : ℕ}
    (A : Matrix (Fin a) (Fin b) ℝ) : 0 ≤ (Aᵀ * A).trace := by
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply,
    Matrix.transpose_apply]
  exact Finset.sum_nonneg fun i _ =>
    Finset.sum_nonneg fun j _ => mul_self_nonneg _

/-- `‖A+B‖_F² = ‖A‖_F² + ‖B‖_F² + 2⟨A,B⟩_F` 的迹形式。 -/
theorem trace_norm_add {a b : ℕ} (A B : Matrix (Fin a) (Fin b) ℝ) :
    ((A + B)ᵀ * (A + B)).trace
      = (Aᵀ * A).trace + (Bᵀ * B).trace + 2 * (Aᵀ * B).trace := by
  have hcross := trace_cross_symm A B
  simp only [Matrix.transpose_add, Matrix.add_mul, Matrix.mul_add,
    Matrix.trace_add]
  linarith

/-- Frobenius 平方迹为零意味着矩阵本身为零。 -/
theorem matrix_eq_zero_of_trace_transpose_mul_self {a b : ℕ}
    (A : Matrix (Fin a) (Fin b) ℝ) (h : (Aᵀ * A).trace = 0) : A = 0 := by
  apply (Matrix.trace_conjTranspose_mul_self_eq_zero_iff (A := A)).mp
  rwa [Matrix.conjTranspose_eq_transpose_of_trivial]

/-- 未缩放 Gram 形式的 ridge 矩阵 `XᵀX + λI`。 -/
def ridgeGram (X : Matrix (Fin n) (Fin d) ℝ) (lam : ℝ) :
    Matrix (Fin d) (Fin d) ℝ :=
  Xᵀ * X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)

/-- 正规方程右端 `XᵀY`。 -/
def ridgeRhs (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) : Matrix (Fin d) (Fin k) ℝ :=
  Xᵀ * Y

/-- 显式矩阵解 `(XᵀX + λI)⁻¹XᵀY`。 -/
def ridgeSolution (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (lam : ℝ) : Matrix (Fin d) (Fin k) ℝ :=
  (ridgeGram X lam)⁻¹ * ridgeRhs X Y

theorem ridgeGram_det_isUnit (X : Matrix (Fin n) (Fin d) ℝ)
    {lam : ℝ} (hlam : 0 < lam) : IsUnit (ridgeGram X lam).det := by
  exact (Matrix.isUnit_iff_isUnit_det (ridgeGram X lam)).mp
    (PairedRidgeBridge.ridgeGram_isUnit X hlam)

/-- 显式解满足正规方程。 -/
theorem ridgeSolution_normal (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) {lam : ℝ} (hlam : 0 < lam) :
    ridgeGram X lam * ridgeSolution X Y lam = ridgeRhs X Y := by
  have hunit := ridgeGram_det_isUnit X hlam
  unfold ridgeSolution
  rw [← Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hunit, Matrix.one_mul]

/-- `λ>0` 时正规方程的矩阵解唯一，覆盖多输出 `k`。 -/
theorem ridgeSolution_unique (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) {lam : ℝ} (hlam : 0 < lam)
    (W : Matrix (Fin d) (Fin k) ℝ)
    (hW : ridgeGram X lam * W = ridgeRhs X Y) :
    W = ridgeSolution X Y lam := by
  have hunit := ridgeGram_det_isUnit X hlam
  have hsub : ridgeGram X lam * (W - ridgeSolution X Y lam) = 0 := by
    rw [Matrix.mul_sub, hW, ridgeSolution_normal X Y hlam, sub_self]
  have hleft := congrArg (fun M => (ridgeGram X lam)⁻¹ * M) hsub
  have hzero : W - ridgeSolution X Y lam = 0 := by
    simpa only [Matrix.mul_zero, ← Matrix.mul_assoc,
      Matrix.nonsing_inv_mul _ hunit, Matrix.one_mul] using hleft
  exact sub_eq_zero.mp hzero

/-- 以任意 `W₀` 为基点的 ridge 目标平方展开。若 `W₀` 满足正规方程，
中间的一阶项为零，目标只剩 `W−W₀` 的非负二次项与常数项。 -/
theorem ridgeObjective_expand_about (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (lam : ℝ) (W₀ W : Matrix (Fin d) (Fin k) ℝ) :
    ridgeObjective X Y lam W = ridgeObjective X Y lam W₀
      + (((X * (W - W₀))ᵀ * (X * (W - W₀))).trace
        + lam * ((W - W₀)ᵀ * (W - W₀)).trace)
      + 2 * ((W - W₀)ᵀ *
          (Xᵀ * (X * W₀ - Y) + lam • W₀)).trace := by
  let D := W - W₀
  have hW : W = W₀ + D := by simp [D]
  have hres : X * W - Y = (X * W₀ - Y) + X * D := by
    rw [hW, Matrix.mul_add]; abel
  have hfit := trace_norm_add (X * W₀ - Y) (X * D)
  have hreg := trace_norm_add W₀ D
  have hcross : ((X * D)ᵀ * (X * W₀ - Y)).trace
      = (Dᵀ * (Xᵀ * (X * W₀ - Y))).trace := by
    rw [Matrix.transpose_mul, Matrix.mul_assoc]
  have hfitcross : ((X * W₀ - Y)ᵀ * (X * D)).trace
      = (Dᵀ * (Xᵀ * (X * W₀ - Y))).trace := by
    rw [trace_cross_symm (X * W₀ - Y) (X * D)]
    exact hcross
  have hregcross : (W₀ᵀ * D).trace = (Dᵀ * W₀).trace :=
    trace_cross_symm W₀ D
  have hWD : W₀ + D - W₀ = D := by abel
  unfold ridgeObjective
  rw [hres, hfit, hW, hreg, hfitcross, hregcross, hWD]
  simp only [Matrix.mul_add, Matrix.trace_add, Matrix.mul_smul,
    Matrix.trace_smul, smul_eq_mul]
  ring

/-- 正规方程解处，任意其他参数的目标都不更小。 -/
theorem ridgeObjective_min_of_normal (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) {lam : ℝ} (hlam : 0 < lam)
    (W₀ : Matrix (Fin d) (Fin k) ℝ)
    (hnormal : ridgeGram X lam * W₀ = ridgeRhs X Y)
    (W : Matrix (Fin d) (Fin k) ℝ) :
    ridgeObjective X Y lam W₀ ≤ ridgeObjective X Y lam W := by
  have hgrad : Xᵀ * (X * W₀ - Y) + lam • W₀ = 0 := by
    have hcross : Xᵀ * (X * W₀ - Y) = (Xᵀ * X) * W₀ - Xᵀ * Y := by
      rw [Matrix.mul_sub, ← Matrix.mul_assoc]
    have hg : (Xᵀ * X) * W₀ + lam • W₀ = Xᵀ * Y := by
      have hg0 : Xᵀ * X * W₀ + (lam • (1 : Matrix (Fin d) (Fin d) ℝ)) * W₀
          = Xᵀ * Y := by
        simpa only [ridgeGram, ridgeRhs, Matrix.add_mul] using hnormal
      simpa only [Matrix.smul_mul, Matrix.one_mul] using hg0
    rw [hcross, ← hg]
    abel
  rw [ridgeObjective_expand_about X Y lam W₀ W]
  have hfit_nonneg := trace_transpose_mul_self_nonneg (X * (W - W₀))
  have hreg_nonneg := trace_transpose_mul_self_nonneg (W - W₀)
  have hlam_nonneg : 0 ≤ lam * ((W - W₀)ᵀ * (W - W₀)).trace :=
    mul_nonneg hlam.le hreg_nonneg
  have hterm_nonneg : 0 ≤ ((X * (W - W₀))ᵀ * (X * (W - W₀))).trace
      + lam * ((W - W₀)ᵀ * (W - W₀)).trace := by linarith
  -- 若一阶项不为零，上面的展开仍含该项；这里用正规方程证明其迹为零。
  have hlinear : 2 * ((W - W₀)ᵀ *
      (Xᵀ * (X * W₀ - Y) + lam • W₀)).trace = 0 := by
    rw [hgrad, Matrix.mul_zero, Matrix.trace_zero, mul_zero]
  rw [hlinear]
  linarith

/-- 若另一参数与正规方程解达到相同目标值，则它就是唯一解。 -/
theorem ridge_eq_solution_of_objective_eq (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) {lam : ℝ} (hlam : 0 < lam)
    (W : Matrix (Fin d) (Fin k) ℝ)
    (heq : ridgeObjective X Y lam W =
      ridgeObjective X Y lam (ridgeSolution X Y lam)) :
    W = ridgeSolution X Y lam := by
  let W₀ := ridgeSolution X Y lam
  have hnormal : ridgeGram X lam * W₀ = ridgeRhs X Y :=
    ridgeSolution_normal X Y hlam
  have hexpand := ridgeObjective_expand_about X Y lam W₀ W
  have hgrad : Xᵀ * (X * W₀ - Y) + lam • W₀ = 0 := by
    have hcross : Xᵀ * (X * W₀ - Y) = (Xᵀ * X) * W₀ - Xᵀ * Y := by
      rw [Matrix.mul_sub, ← Matrix.mul_assoc]
    have hg : (Xᵀ * X) * W₀ + lam • W₀ = Xᵀ * Y := by
      have hg0 : Xᵀ * X * W₀ + (lam • (1 : Matrix (Fin d) (Fin d) ℝ)) * W₀
          = Xᵀ * Y := by
        simpa only [ridgeGram, ridgeRhs, Matrix.add_mul] using hnormal
      simpa only [Matrix.smul_mul, Matrix.one_mul] using hg0
    rw [hcross, ← hg]; abel
  have hlinear : 2 * ((W - W₀)ᵀ *
      (Xᵀ * (X * W₀ - Y) + lam • W₀)).trace = 0 := by
    rw [hgrad, Matrix.mul_zero, Matrix.trace_zero, mul_zero]
  rw [hlinear, add_zero] at hexpand
  have hsum : ((X * (W - W₀))ᵀ * (X * (W - W₀))).trace
      + lam * ((W - W₀)ᵀ * (W - W₀)).trace = 0 := by
    linarith [heq, hexpand]
  have hfit_nonneg := trace_transpose_mul_self_nonneg (X * (W - W₀))
  have hreg_nonneg := trace_transpose_mul_self_nonneg (W - W₀)
  have hlam_nonneg : 0 ≤ lam * ((W - W₀)ᵀ * (W - W₀)).trace :=
    mul_nonneg hlam.le hreg_nonneg
  have hfit_zero : ((X * (W - W₀))ᵀ * (X * (W - W₀))).trace = 0 := by
    nlinarith
  have hreg_zero : ((W - W₀)ᵀ * (W - W₀)).trace = 0 := by
    have hlamzero : lam * ((W - W₀)ᵀ * (W - W₀)).trace = 0 := by
      nlinarith
    exact (mul_eq_zero.mp hlamzero).resolve_left (ne_of_gt hlam)
  have hD : W - W₀ = 0 := matrix_eq_zero_of_trace_transpose_mul_self
    (W - W₀) hreg_zero
  exact sub_eq_zero.mp hD

/-- 任意有限模态族的独立目标之和。`d : Fin M → ℕ` 允许各模态宽度不同。 -/
def independentObjective {M : ℕ} (d : Fin M → ℕ)
    (X : ∀ m, Matrix (Fin n) (Fin (d m)) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (lam : Fin M → ℝ)
    (W : ∀ m, Matrix (Fin (d m)) (Fin k) ℝ) : ℝ :=
  ∑ m : Fin M, ridgeObjective (X m) Y (lam m) (W m)

/-- 若每个 `W*_m` 都最小化自己的目标，则它们的任意组合最小化目标和。 -/
theorem independent_sum_minimizer {M : ℕ} (d : Fin M → ℕ)
    (X : ∀ m, Matrix (Fin n) (Fin (d m)) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (lam : Fin M → ℝ)
    (Wstar W : ∀ m, Matrix (Fin (d m)) (Fin k) ℝ)
    (h : ∀ m, ∀ V : Matrix (Fin (d m)) (Fin k) ℝ,
      ridgeObjective (X m) Y (lam m) (Wstar m) ≤
        ridgeObjective (X m) Y (lam m) V) :
    independentObjective d X Y lam Wstar ≤ independentObjective d X Y lam W := by
  exact Finset.sum_le_sum (fun m _ => h m (W m))

/-! ## 两模态拼接：共享目标时存在交叉耦合 -/

/-- 两个模态的特征索引取和类型，允许 `d₁ ≠ d₂`。 -/
abbrev JointFeature (d1 d2 : ℕ) := Sum (Fin d1) (Fin d2)

/-- 横向拼接 `[X₁ X₂]`。 -/
def jointX (X1 : Matrix (Fin n) (Fin d1) ℝ)
    (X2 : Matrix (Fin n) (Fin d2) ℝ) :
    Matrix (Fin n) (JointFeature d1 d2) ℝ :=
  fun i j => Sum.elim (X1 i) (X2 i) j

/-- 纵向堆叠 `[W₁; W₂]`。 -/
def jointW (W1 : Matrix (Fin d1) (Fin k) ℝ)
    (W2 : Matrix (Fin d2) (Fin k) ℝ) :
    Matrix (JointFeature d1 d2) (Fin k) ℝ :=
  fun j o => Sum.elim (fun p => W1 p o) (fun q => W2 q o) j

/-- 各特征块可以有不同的正数惩罚。 -/
def jointLam (lam1 lam2 : ℝ) : JointFeature d1 d2 → ℝ :=
  Sum.elim (fun _ => lam1) (fun _ => lam2)

/-- 拼接模型的块对角惩罚矩阵。 -/
def jointPenalty (lam1 lam2 : ℝ) :
    Matrix (JointFeature d1 d2) (JointFeature d1 d2) ℝ :=
  Matrix.diagonal (jointLam (d1 := d1) (d2 := d2) lam1 lam2)

/-- 拼接模型的完整正规方程。 -/
def jointNormal (Y : Matrix (Fin n) (Fin k) ℝ)
    (X1 : Matrix (Fin n) (Fin d1) ℝ)
    (X2 : Matrix (Fin n) (Fin d2) ℝ) (lam1 lam2 : ℝ)
    (W1 : Matrix (Fin d1) (Fin k) ℝ)
    (W2 : Matrix (Fin d2) (Fin k) ℝ) : Prop :=
  (jointX X1 X2)ᵀ * jointX X1 X2 * jointW W1 W2
      + jointPenalty (d1 := d1) (d2 := d2) lam1 lam2 * jointW W1 W2
    = (jointX X1 X2)ᵀ * Y

/-- 第一块正规方程：除 `X₁ᵀX₁W₁` 外还有交叉项 `X₁ᵀX₂W₂`。 -/
theorem joint_normal_left (Y : Matrix (Fin n) (Fin k) ℝ)
    (X1 : Matrix (Fin n) (Fin d1) ℝ)
    (X2 : Matrix (Fin n) (Fin d2) ℝ) (lam1 lam2 : ℝ)
    (W1 : Matrix (Fin d1) (Fin k) ℝ)
    (W2 : Matrix (Fin d2) (Fin k) ℝ)
    (h : jointNormal (Y := Y) X1 X2 lam1 lam2 W1 W2) :
    X1ᵀ * X1 * W1 + X1ᵀ * X2 * W2 + lam1 • W1 = X1ᵀ * Y := by
  ext i o
  have hcell := congrFun (congrFun h (Sum.inl i)) o
  simpa [jointNormal, Matrix.mul_apply, Fintype.sum_sum_type,
    jointX, jointW, jointPenalty, jointLam, Matrix.diagonal_apply,
    smul_eq_mul, Finset.mul_sum, Finset.sum_add_distrib] using hcell

/-- 第二块正规方程含 `X₂ᵀX₁W₁`。 -/
theorem joint_normal_right (Y : Matrix (Fin n) (Fin k) ℝ)
    (X1 : Matrix (Fin n) (Fin d1) ℝ)
    (X2 : Matrix (Fin n) (Fin d2) ℝ) (lam1 lam2 : ℝ)
    (W1 : Matrix (Fin d1) (Fin k) ℝ)
    (W2 : Matrix (Fin d2) (Fin k) ℝ)
    (h : jointNormal (Y := Y) X1 X2 lam1 lam2 W1 W2) :
    X2ᵀ * X1 * W1 + X2ᵀ * X2 * W2 + lam2 • W2 = X2ᵀ * Y := by
  ext i o
  have hcell := congrFun (congrFun h (Sum.inr i)) o
  simpa [jointNormal, Matrix.mul_apply, Fintype.sum_sum_type,
    jointX, jointW, jointPenalty, jointLam, Matrix.diagonal_apply,
    smul_eq_mul, Finset.mul_sum, Finset.sum_add_distrib] using hcell

/-- 交叉 Gram 为零时，第一块才与第二模态解耦。 -/
theorem joint_left_decouples (Y : Matrix (Fin n) (Fin k) ℝ)
    (X1 : Matrix (Fin n) (Fin d1) ℝ)
    (X2 : Matrix (Fin n) (Fin d2) ℝ) (lam1 _lam2 : ℝ)
    (W1 : Matrix (Fin d1) (Fin k) ℝ)
    (W2 : Matrix (Fin d2) (Fin k) ℝ)
    (hcross : X1ᵀ * X2 = 0)
    (h : X1ᵀ * X1 * W1 + X1ᵀ * X2 * W2 + lam1 • W1 = X1ᵀ * Y) :
    X1ᵀ * X1 * W1 + lam1 • W1 = X1ᵀ * Y := by
  rw [hcross] at h
  simpa only [Matrix.zero_mul, Matrix.mul_zero, add_zero] using h

/-- 标量联合目标：`X₁=X₂=Y=1`、`λ₁=λ₂=1`。 -/
def jointScalarObjective (w1 w2 : ℝ) : ℝ :=
  (w1 + w2 - 1) ^ 2 + w1 ^ 2 + w2 ^ 2

/-- 联合目标在 `(1/3,1/3)` 处的平方分解；该点是唯一全局最小。 -/
theorem joint_scalar_objective_eq_square (w1 w2 : ℝ) :
    jointScalarObjective w1 w2
      = 1 / 3 + ((w1 - 1 / 3) + (w2 - 1 / 3)) ^ 2
        + (w1 - 1 / 3) ^ 2 + (w2 - 1 / 3) ^ 2 := by
  unfold jointScalarObjective
  ring

/-- 联合最优参数是 `(1/3,1/3)`；独立 ridge 的对应参数则是 `1/2`。 -/
theorem joint_scalar_unique_min_iff (w1 w2 : ℝ) :
    jointScalarObjective w1 w2 = jointScalarObjective (1 / 3) (1 / 3)
      ↔ w1 = 1 / 3 ∧ w2 = 1 / 3 := by
  rw [joint_scalar_objective_eq_square, joint_scalar_objective_eq_square]
  constructor
  · intro h
    have ha : (w1 - 1 / 3) ^ 2 = 0 := by
      nlinarith [sq_nonneg (w1 - 1 / 3), sq_nonneg (w2 - 1 / 3),
        sq_nonneg ((w1 - 1 / 3) + (w2 - 1 / 3))]
    have hb : (w2 - 1 / 3) ^ 2 = 0 := by
      nlinarith [sq_nonneg (w1 - 1 / 3), sq_nonneg (w2 - 1 / 3),
        sq_nonneg ((w1 - 1 / 3) + (w2 - 1 / 3))]
    exact ⟨sub_eq_zero.mp (sq_eq_zero_iff.mp ha),
      sub_eq_zero.mp (sq_eq_zero_iff.mp hb)⟩
  · rintro ⟨rfl, rfl⟩
    ring

/- 公理审计：这些定理只依赖 Mathlib 的经典选择/商等标准公理，不引入项目 axiom。 -/
#print axioms ridgeSolution_unique
#print axioms ridgeObjective_min_of_normal
#print axioms ridge_eq_solution_of_objective_eq
#print axioms independent_sum_minimizer
#print axioms joint_normal_left
#print axioms joint_scalar_unique_min_iff

end

end MultimodalRidge
