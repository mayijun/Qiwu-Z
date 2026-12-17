import Mathlib

/-! # 自适应坐标帧：绑定均值读出、对偶保护强度与在线岭估计（C628 / DEV §2.2.202）

本文件只证明四个候选实现共享的有限维代数事实：

1. `tiedBias_centered` / `drift_at_mean_zero`：若保护 head 的 bias 与运行均值绑定
   `b = -W μ`，则读出为 `W(h-μ)`；权重漂移 `ΔW` 在 `h=μ` 处不再产生常值偏移，
   而未绑定 bias 的读出在同一点会多出 `ΔW μ`。
2. `dualStep_nonneg` / `dualStep_mono` / `dualStep_zero_of_nonpos`：保护强度的对偶
   投影更新 `λ←max(0, λ+η(drift-ε))` 保持非负，并随当前漂移单调；零强度遇到
   未超预算的漂移时保持零。
3. `ridge_scalar_square` / `ridge_scalar_min`：EMA 岭估计在标量情形的平方配方与
   唯一最小点。矩阵/CCA 的方向最优性、有限样本泛化与收敛不在本文件内。

不证明：在线统计的收敛、跨模态语义正确、raw 检索改善、优化稳定性、DDP 全局一致、
resume 已持久化，或任何具体训练收益。
-/

namespace AdaptiveCoordinateFrame

open Finset BigOperators

/-- 行向量乘矩阵。 -/
def rowMul {n k : ℕ} (x : Fin n → ℝ) (W : Fin n → Fin k → ℝ) : Fin k → ℝ :=
  fun j => ∑ i, x i * W i j

/-- 绑定运行均值的仿射读出：`Wh+b`，其中 `b=-Wμ`。 -/
def tiedReadout {n k : ℕ} (h μ : Fin n → ℝ) (W : Fin n → Fin k → ℝ) :
    Fin k → ℝ :=
  rowMul h W - rowMul μ W

/-- 未绑定 bias 的读出在 `h=μ` 处为 `Wμ+b`。 -/
def untiedReadoutAtMean {n k : ℕ} (μ : Fin n → ℝ)
    (W : Fin n → Fin k → ℝ) (b : Fin k → ℝ) : Fin k → ℝ :=
  rowMul μ W + b

/-- 绑定 bias 等价于先中心化再乘权重。 -/
theorem tiedBias_centered {n k : ℕ} (h μ : Fin n → ℝ)
    (W : Fin n → Fin k → ℝ) :
    tiedReadout h μ W = rowMul (fun i => h i - μ i) W := by
  funext j
  change rowMul h W j - rowMul μ W j = _
  simp only [rowMul]
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [sub_mul]

/-- 绑定均值后，权重漂移 `ΔW` 产生的读出变化为 `ΔW(h-μ)`。 -/
theorem tiedDrift_eq_centered {n k : ℕ} (h μ : Fin n → ℝ)
    (W Δ : Fin n → Fin k → ℝ) :
    tiedReadout h μ (fun i j => W i j + Δ i j) - tiedReadout h μ W
      = rowMul (fun i => h i - μ i) Δ := by
  rw [tiedBias_centered, tiedBias_centered]
  funext j
  simp only [rowMul, Pi.sub_apply, mul_add, Finset.sum_add_distrib]
  abel

/-- 在运行均值 `h=μ` 处，绑定均值的漂移项为零。 -/
theorem tiedDrift_at_mean_zero {n k : ℕ} (μ : Fin n → ℝ)
    (W Δ : Fin n → Fin k → ℝ) :
    tiedReadout μ μ (fun i j => W i j + Δ i j) = tiedReadout μ μ W := by
  have h := tiedDrift_eq_centered μ μ W Δ
  have hzero : rowMul (fun i => μ i - μ i) Δ = 0 := by
    funext j
    simp [rowMul]
  rw [hzero] at h
  exact sub_eq_zero.mp h

/-- 未绑定 bias 时，同样的漂移在 `h=μ` 处一般为 `ΔW μ`；本式给出精确分解。 -/
theorem untiedDrift_at_mean {n k : ℕ} (μ : Fin n → ℝ)
    (W Δ : Fin n → Fin k → ℝ) (b : Fin k → ℝ) :
    untiedReadoutAtMean μ (fun i j => W i j + Δ i j) b
      = untiedReadoutAtMean μ W b + rowMul μ Δ := by
  funext j
  change rowMul μ (fun i j => W i j + Δ i j) j + b j =
    rowMul μ W j + b j + rowMul μ Δ j
  simp only [rowMul]
  have hsum : ∑ i, μ i * (W i j + Δ i j)
      = ∑ i, μ i * W i j + ∑ i, μ i * Δ i j := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    rw [mul_add]
  rw [hsum]
  abel

/-- 对偶投影更新：`[lambda+eta(drift-eps)]_+`。 -/
def dualStep (lambda drift eps eta : ℝ) : ℝ := max 0 (lambda + eta * (drift - eps))

/-- 对偶强度始终非负。 -/
theorem dualStep_nonneg (lambda drift eps eta : ℝ) :
    0 ≤ dualStep lambda drift eps eta := by
  exact le_max_left _ _

/-- 对偶更新对当前漂移单调（步长非负）。 -/
theorem dualStep_mono_drift {lambda d₁ d₂ eps eta : ℝ}
    (hη : 0 ≤ eta) (hd : d₁ ≤ d₂) :
    dualStep lambda d₁ eps eta ≤ dualStep lambda d₂ eps eta := by
  unfold dualStep
  apply max_le_max_left
  nlinarith

/-- 零强度、非负步长且漂移未超预算时，对偶强度保持零。 -/
theorem dualStep_zero_of_nonpos {drift eps eta : ℝ} (hη : 0 ≤ eta)
    (h : drift ≤ eps) : dualStep 0 drift eps eta = 0 := by
  unfold dualStep
  have h' : eta * (drift - eps) ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos hη (by linarith)
  simp [h']

/-- 标量岭目标的平方配方；`a+λ>0` 时最小值在 `w=c/(a+λ)`。 -/
theorem ridge_scalar_square (a l c w : ℝ) (hpos : 0 < a + l) :
    (a + l) * w ^ 2 - 2 * c * w
      = (a + l) * (w - c / (a + l)) ^ 2 - c ^ 2 / (a + l) := by
  field_simp [ne_of_gt hpos]
  ring

/-- 岭解最小化 `(a+λ)w²-2cw`：任意 `w` 与最优解之差为非负平方项。 -/
theorem ridge_scalar_min (a l c w : ℝ) (hpos : 0 < a + l) :
    (a + l) * (c / (a + l)) ^ 2 - 2 * c * (c / (a + l))
      ≤ (a + l) * w ^ 2 - 2 * c * w := by
  rw [ridge_scalar_square a l c w hpos, ridge_scalar_square a l c (c / (a + l)) hpos]
  have hsq : 0 ≤ (a + l) * (w - c / (a + l)) ^ 2 :=
    mul_nonneg hpos.le (sq_nonneg _)
  have hzero : c / (a + l) - c / (a + l) = 0 := sub_self _
  rw [hzero]
  simpa using hsq

end AdaptiveCoordinateFrame
