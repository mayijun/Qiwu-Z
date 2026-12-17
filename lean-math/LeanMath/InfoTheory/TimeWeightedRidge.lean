import Mathlib
import LeanMath.InfoTheory.MultimodalRidge

/-!
# 时间分量进入 Ridge：增广、时间权重与分时段/动力学边界（DEV）

本文件不把“时间”当成新的统计分布假设，只把它落实为明确的矩阵对象：

1. `timeWeightedObjective`：每个样本行有非负时间权重 `r i`（衰减、掩码或两者乘积）；
2. `sqrtWeights` + `weightedObjective_eq_ridgeObjective`：加权目标严格等于
   `S*X, S*Y` 的普通 ridge，其中 `S=diagonal(sqrt r)`；
3. `timeWeightedSolution_normal/unique/min`：`r i ≥ 0`、`λ>0` 时，
   加权正规方程唯一且给出原加权目标的全局最小解；不要求每个 `r i>0`，
   但 `λ>0` 保证即使所有时间权重为零也可逆；
4. `time_stratified_sum_minimizer`：不同时间段各有 `X_t,Y_t,W_t` 时，
   目标和可逐时段独立最小化；
5. `coupledTimeObjective` / `coupled_time_unique_min`：若额外加入跨时刻差分项
   `β(w₁-w₂)²`，两个时刻不再能分别按 `Y₁=0,Y₂=2` 独立求解；
   `β=1` 时联合最优点是 `(2/3,4/3)`，不是独立的 `(0,2)`。

时间戳作为额外输入列、时间 embedding 或额外输出坐标时，只需改变 `d/k`，
`MultimodalRidge` 的任意维定理继续适用；本文件不另证明这一平凡维度替换。

不证明：时间同步正确、时间衰减符合非平稳分布、有效样本量充足、
在线状态可恢复、时间动力学稳定、泛化/检索/控制收益或 GPU 性能。
-/

namespace TimeWeightedRidge

open Matrix BigOperators Finset
open MultimodalRidge

noncomputable section

variable {n d k : ℕ}

/-- 样本行时间权重（可由衰减与观测掩码相乘得到）。 -/
def timeWeights (r : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.diagonal r

/-- 非负权重的平方根对角矩阵。 -/
def sqrtWeights (r : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.diagonal (fun i => Real.sqrt (r i))

/-- 加权 Frobenius 拟合目标 + 未加权的参数惩罚。 -/
def timeWeightedObjective (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (r : Fin n → ℝ) (lam : ℝ)
    (W : Matrix (Fin d) (Fin k) ℝ) : ℝ :=
  ((X * W - Y)ᵀ * timeWeights r * (X * W - Y)).trace
    + lam * (Wᵀ * W).trace

/-- `SᵀS = diag(r)`，只使用 `r i ≥ 0`。 -/
theorem sqrtWeights_transpose_mul (r : Fin n → ℝ) (hr : ∀ i, 0 ≤ r i) :
    (sqrtWeights r)ᵀ * sqrtWeights r = timeWeights r := by
  ext i j
  by_cases hij : i = j
  · subst j
    simp [sqrtWeights, timeWeights, Real.mul_self_sqrt (hr i)]
  · simp [sqrtWeights, timeWeights, Matrix.mul_apply, Matrix.diagonal_apply, hij]

/-- 加权残差的迹等于平方根变换后的普通 Frobenius 残差。 -/
theorem weighted_fit_eq_sqrt_fit (A : Matrix (Fin n) (Fin k) ℝ)
    (r : Fin n → ℝ) (hr : ∀ i, 0 ≤ r i) :
    (Aᵀ * timeWeights r * A).trace
      = ((sqrtWeights r * A)ᵀ * (sqrtWeights r * A)).trace := by
  rw [← sqrtWeights_transpose_mul r hr]
  rw [Matrix.transpose_mul]
  simp only [Matrix.mul_assoc]

/-- 时间加权目标严格等价于对 `S X,S Y` 的普通 ridge。 -/
theorem timeWeightedObjective_eq_ridgeObjective
    (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (r : Fin n → ℝ) (hr : ∀ i, 0 ≤ r i)
    (lam : ℝ) (W : Matrix (Fin d) (Fin k) ℝ) :
    timeWeightedObjective X Y r lam W
      = ridgeObjective (sqrtWeights r * X) (sqrtWeights r * Y) lam W := by
  unfold timeWeightedObjective ridgeObjective
  rw [weighted_fit_eq_sqrt_fit (X * W - Y) r hr]
  rw [Matrix.mul_sub, ← Matrix.mul_assoc]

/-- 加权 Gram：`Xᵀ diag(r) X + λI`。 -/
def weightedGram (X : Matrix (Fin n) (Fin d) ℝ) (r : Fin n → ℝ)
    (lam : ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  Xᵀ * timeWeights r * X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)

/-- 加权右端：`Xᵀ diag(r) Y`。 -/
def weightedRhs (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (r : Fin n → ℝ) :
    Matrix (Fin d) (Fin k) ℝ :=
  Xᵀ * timeWeights r * Y

/-- 显式加权解。 -/
def timeWeightedSolution (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (r : Fin n → ℝ) (lam : ℝ) :
    Matrix (Fin d) (Fin k) ℝ :=
  (weightedGram X r lam)⁻¹ * weightedRhs X Y r

theorem weightedGram_eq_ridgeGram (X : Matrix (Fin n) (Fin d) ℝ)
    (r : Fin n → ℝ) (hr : ∀ i, 0 ≤ r i) (lam : ℝ) :
    weightedGram X r lam = ridgeGram (sqrtWeights r * X) lam := by
  unfold weightedGram ridgeGram
  have hS : (sqrtWeights r * X)ᵀ * (sqrtWeights r * X)
      = Xᵀ * timeWeights r * X := by
    rw [← sqrtWeights_transpose_mul r hr, Matrix.transpose_mul]
    simp only [Matrix.mul_assoc]
  rw [hS]

theorem weightedRhs_eq_ridgeRhs (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (r : Fin n → ℝ) (hr : ∀ i, 0 ≤ r i) :
    weightedRhs X Y r = ridgeRhs (sqrtWeights r * X) (sqrtWeights r * Y) := by
  unfold weightedRhs ridgeRhs
  rw [← sqrtWeights_transpose_mul r hr, Matrix.transpose_mul]
  simp only [Matrix.mul_assoc]

theorem timeWeightedSolution_eq_ridgeSolution
    (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (r : Fin n → ℝ) (hr : ∀ i, 0 ≤ r i)
    (lam : ℝ) :
    timeWeightedSolution X Y r lam
      = ridgeSolution (sqrtWeights r * X) (sqrtWeights r * Y) lam := by
  unfold timeWeightedSolution ridgeSolution
  rw [weightedGram_eq_ridgeGram X r hr, weightedRhs_eq_ridgeRhs X Y r hr]

/-- 加权解满足 `XᵀR XW + λW = XᵀRY`。 -/
theorem timeWeightedSolution_normal
    (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (r : Fin n → ℝ) (hr : ∀ i, 0 ≤ r i)
    {lam : ℝ} (hlam : 0 < lam) :
    weightedGram X r lam * timeWeightedSolution X Y r lam
      = weightedRhs X Y r := by
  rw [timeWeightedSolution_eq_ridgeSolution X Y r hr,
    weightedGram_eq_ridgeGram X r hr, weightedRhs_eq_ridgeRhs X Y r hr]
  exact ridgeSolution_normal (sqrtWeights r * X) (sqrtWeights r * Y) hlam

/-- 时间加权不改变 `λ>0` 下的正规方程唯一性。 -/
theorem timeWeightedSolution_unique
    (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (r : Fin n → ℝ) (hr : ∀ i, 0 ≤ r i)
    {lam : ℝ} (hlam : 0 < lam) (W : Matrix (Fin d) (Fin k) ℝ)
    (hW : weightedGram X r lam * W = weightedRhs X Y r) :
    W = timeWeightedSolution X Y r lam := by
  rw [timeWeightedSolution_eq_ridgeSolution X Y r hr]
  apply ridgeSolution_unique (sqrtWeights r * X) (sqrtWeights r * Y) hlam W
  rwa [← weightedGram_eq_ridgeGram X r hr, ← weightedRhs_eq_ridgeRhs X Y r hr]

/-- 显式加权解使原时间加权目标全局最小。 -/
theorem timeWeightedObjective_min
    (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (r : Fin n → ℝ) (hr : ∀ i, 0 ≤ r i)
    {lam : ℝ} (hlam : 0 < lam) (W : Matrix (Fin d) (Fin k) ℝ) :
    timeWeightedObjective X Y r lam (timeWeightedSolution X Y r lam)
      ≤ timeWeightedObjective X Y r lam W := by
  rw [timeWeightedObjective_eq_ridgeObjective X Y r hr,
    timeWeightedObjective_eq_ridgeObjective X Y r hr,
    timeWeightedSolution_eq_ridgeSolution X Y r hr]
  exact ridgeObjective_min_of_normal (sqrtWeights r * X)
    (sqrtWeights r * Y) hlam (ridgeSolution (sqrtWeights r * X)
      (sqrtWeights r * Y) lam)
    (ridgeSolution_normal (sqrtWeights r * X) (sqrtWeights r * Y) hlam) W

/-- 达到同一加权最优值的参数只能是显式唯一解。 -/
theorem timeWeighted_eq_solution_of_objective_eq
    (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin k) ℝ) (r : Fin n → ℝ) (hr : ∀ i, 0 ≤ r i)
    {lam : ℝ} (hlam : 0 < lam) (W : Matrix (Fin d) (Fin k) ℝ)
    (heq : timeWeightedObjective X Y r lam W
      = timeWeightedObjective X Y r lam (timeWeightedSolution X Y r lam)) :
    W = timeWeightedSolution X Y r lam := by
  have heqRidge : ridgeObjective (sqrtWeights r * X) (sqrtWeights r * Y) lam W
      = ridgeObjective (sqrtWeights r * X) (sqrtWeights r * Y) lam
          (ridgeSolution (sqrtWeights r * X) (sqrtWeights r * Y) lam) := by
    calc
      ridgeObjective (sqrtWeights r * X) (sqrtWeights r * Y) lam W
          = timeWeightedObjective X Y r lam W :=
        (timeWeightedObjective_eq_ridgeObjective X Y r hr lam W).symm
      _ = timeWeightedObjective X Y r lam (timeWeightedSolution X Y r lam) := heq
      _ = ridgeObjective (sqrtWeights r * X) (sqrtWeights r * Y) lam
          (ridgeSolution (sqrtWeights r * X) (sqrtWeights r * Y) lam) := by
        rw [timeWeightedSolution_eq_ridgeSolution X Y r hr]
        exact timeWeightedObjective_eq_ridgeObjective X Y r hr lam _
  have hW := ridge_eq_solution_of_objective_eq (sqrtWeights r * X)
    (sqrtWeights r * Y) hlam W heqRidge
  rwa [timeWeightedSolution_eq_ridgeSolution X Y r hr]

/-- 分时段独立拟合：每个时刻/时段有自己的数据与参数时，目标和可分别最小。 -/
theorem time_stratified_sum_minimizer {T : ℕ}
    (X : Fin T → Matrix (Fin n) (Fin d) ℝ)
    (Y : Fin T → Matrix (Fin n) (Fin k) ℝ)
    (lam : Fin T → ℝ) (Wstar W : Fin T → Matrix (Fin d) (Fin k) ℝ)
    (h : ∀ t, ∀ V : Matrix (Fin d) (Fin k) ℝ,
      ridgeObjective (X t) (Y t) (lam t) (Wstar t)
        ≤ ridgeObjective (X t) (Y t) (lam t) V) :
    ∑ t, ridgeObjective (X t) (Y t) (lam t) (Wstar t)
      ≤ ∑ t, ridgeObjective (X t) (Y t) (lam t) (W t) := by
  exact Finset.sum_le_sum (fun t _ => h t (W t))

/-- 跨时刻耦合的标量目标；`β=1` 时额外惩罚 `(w₁-w₂)²`。 -/
def coupledTimeObjective (w1 w2 : ℝ) : ℝ :=
  w1 ^ 2 + (w2 - 2) ^ 2 + (w1 - w2) ^ 2

/-- 在联合最优点 `(2/3,4/3)` 处的平方分解，常数 `4/3` 是最小目标值。 -/
theorem coupledTimeObjective_eq_squares (w1 w2 : ℝ) :
    coupledTimeObjective w1 w2
      = 4 / 3 + (w1 - 2 / 3) ^ 2 + (w2 - 4 / 3) ^ 2
        + ((w1 - 2 / 3) - (w2 - 4 / 3)) ^ 2 := by
  unfold coupledTimeObjective
  ring

/-- 跨时间平滑耦合后，独立最优 `(0,2)` 不再是联合最优；唯一联合解为 `(2/3,4/3)`。 -/
theorem coupled_time_unique_min_iff (w1 w2 : ℝ) :
    coupledTimeObjective w1 w2 = coupledTimeObjective (2 / 3) (4 / 3)
      ↔ w1 = 2 / 3 ∧ w2 = 4 / 3 := by
  rw [coupledTimeObjective_eq_squares, coupledTimeObjective_eq_squares]
  constructor
  · intro h
    have ha : (w1 - 2 / 3) ^ 2 = 0 := by
      nlinarith [sq_nonneg (w1 - 2 / 3), sq_nonneg (w2 - 4 / 3),
        sq_nonneg ((w1 - 2 / 3) - (w2 - 4 / 3))]
    have hb : (w2 - 4 / 3) ^ 2 = 0 := by
      nlinarith [sq_nonneg (w1 - 2 / 3), sq_nonneg (w2 - 4 / 3),
        sq_nonneg ((w1 - 2 / 3) - (w2 - 4 / 3))]
    exact ⟨sub_eq_zero.mp (sq_eq_zero_iff.mp ha),
      sub_eq_zero.mp (sq_eq_zero_iff.mp hb)⟩
  · rintro ⟨rfl, rfl⟩
    ring

#print axioms timeWeightedSolution_unique
#print axioms timeWeightedObjective_min
#print axioms timeWeighted_eq_solution_of_objective_eq
#print axioms time_stratified_sum_minimizer
#print axioms coupled_time_unique_min_iff

end

end TimeWeightedRidge
