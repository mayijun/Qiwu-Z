import Mathlib

/-! # 保护内容坐标的训练期不变性（DEV §2.2.200 / C623）

C620–C622 的 `pooled_protect` 在 final Z 中保留 head 前 k 行输出，但该 head 行
在训练中仍可被 optimizer 更新。由于冻结前端输出 h 的均值很大且 W_raw 与 bias
按 fit 均值近似抵消，微小的 head 行漂移 `ΔW` 会产生模态特异的常值偏移
`ΔW·E[h]`：它只改变原始余弦检索、被去均值（centering）完全消除。

本文件形式化两条结论：

1. `run_restore_eq` / `run_restore_coords_eq`：若每一步 optimizer 更新后都把
   被保护 head 行恢复为初始 `W0`，则任意步数后保护坐标恒等于 `x·W0`
   （与优化轨迹/学习率无关）。
2. `center_add_const`：对任一样本集合，给所有样本加任意常向量（模态特异偏移）
   不改变去均值表示，因此原始检索与去均值检索对常值偏移的敏感性不同。

不验证：优化收益、源消费、loss 收敛、teacher 坐标质量或跨模态语义本身；
恢复步只保证坐标不变性，不保证训练目标改善。
-/

namespace ProtectedHeadFreeze

open Finset BigOperators

/-- 行向量乘矩阵 `x W`（输出坐标 `j = ∑ i, x i * W i j`）。 -/
def rowMul {n k : ℕ} (x : Fin n → ℝ) (W : Fin n → Fin k → ℝ) : Fin k → ℝ :=
  fun j => ∑ i, x i * W i j

/-- 矩阵逐元素相加（表示无恢复时的一次 optimizer 更新 `W0 + Δ`）。 -/
def addMat {n k : ℕ} (A B : Fin n → Fin k → ℝ) : Fin n → Fin k → ℝ :=
  fun i j => A i j + B i j

/-- 无恢复时坐标漂移分解：`x·(W0+Δ) = x·W0 + x·Δ`。 -/
theorem rowMul_addMat {n k : ℕ} (x : Fin n → ℝ)
    (A B : Fin n → Fin k → ℝ) :
    rowMul x (addMat A B) = fun j => rowMul x A j + rowMul x B j := by
  funext j
  simp only [rowMul, addMat, mul_add, Finset.sum_add_distrib]

/-- 单步更新：`restore=true` 时把被保护行恢复为初始 `W0`，否则累加更新 `Δ`。 -/
def stepFrom {n k : ℕ} (restore : Bool) (W0 : Fin n → Fin k → ℝ)
    (Δ : Fin n → Fin k → ℝ) (W : Fin n → Fin k → ℝ) : Fin n → Fin k → ℝ :=
  if restore then W0 else fun i j => W i j + Δ i j

/-- 从 `W0` 出发执行任意 `T` 步更新。 -/
def run {n k : ℕ} (restore : Bool) (W0 : Fin n → Fin k → ℝ)
    (Δ : ℕ → Fin n → Fin k → ℝ) : ℕ → Fin n → Fin k → ℝ
  | 0 => W0
  | t + 1 => stepFrom restore W0 (Δ t) (run restore W0 Δ t)

/-- 每步恢复保护行时，任意步数后的权重恒等于 `W0`。 -/
theorem run_restore_eq {n k : ℕ} (W0 : Fin n → Fin k → ℝ)
    (Δ : ℕ → Fin n → Fin k → ℝ) (T : ℕ) :
    run True W0 Δ T = W0 := by
  cases T <;> simp [run, stepFrom]

/-- 推论：任意输入 `x` 的保护坐标在训练每一步后都逐位等于初始坐标 `x·W0`。 -/
theorem run_restore_coords_eq {n k : ℕ} (x : Fin n → ℝ)
    (W0 : Fin n → Fin k → ℝ) (Δ : ℕ → Fin n → Fin k → ℝ) (T : ℕ) :
    rowMul x (run True W0 Δ T) = rowMul x W0 := by
  rw [run_restore_eq]

/-- 去均值算子：`center x i = x i - mean(x)`。 -/
noncomputable def center {n : ℕ} (x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => x i - (∑ j, x j) / (n : ℝ)

/-- 给所有样本加任意常数 `c`（模态特异偏移）不改变去均值表示。 -/
theorem center_add_const {n : ℕ} (hn : (n : ℝ) ≠ 0) (x : Fin n → ℝ) (c : ℝ) :
    center (fun i => x i + c) = center x := by
  funext i
  simp only [center]
  have hsum : (∑ j : Fin n, (x j + c)) = (∑ j : Fin n, x j) + (n : ℝ) * c := by
    rw [Finset.sum_add_distrib]
    simp [Finset.sum_const, nsmul_eq_mul]
  rw [hsum]
  field_simp [hn]
  ring

/-- 一次更新后不做恢复时，保护坐标显式含漂移项 `x·Δ`。 -/
theorem unprotected_step_coords {n k : ℕ} (x : Fin n → ℝ)
    (W0 Δ : Fin n → Fin k → ℝ) :
    rowMul x (fun i j => W0 i j + Δ i j) =
      fun j => rowMul x W0 j + rowMul x Δ j := by
  funext j
  simp only [rowMul, mul_add, Finset.sum_add_distrib]

end ProtectedHeadFreeze
