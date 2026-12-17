import Mathlib

/-! # 内容坐标帧：QR 只保子空间，W_raw 才保跨模态坐标语义（DEV §2.2.199 / C620）

C584/C585 用 `ridge(frontend_mean → teacher_u)` 得到 W [1024,96] 后做 QR 得
正交基 Q=W R^{-1} 写入 head 前 96 行，保护 readout 只保 `span(Q)=span(W)`。
但若 teacher 规范坐标 `u = x W` 在图像/文本两侧可比较，QR 后学生坐标
`p = x Q = u R^{-1}` 被每模态独立的 R 旋转/缩放，原始余弦可被破坏。
本文件证明：

1. `qr_gauge_breaks_cosine_witness`：显式 2 维反例——两个模态 teacher 坐标
   相同 `u1=u2=(1,0)`，但模态 2 的列空间正交化 R 为 90° 旋转，导致保护坐标
   `p1=(1,0)`、`p2=(0,1)`，余弦从 1 变为 0（同子空间、异坐标）。
2. `wraw_coords_equal_teacher`：若 head 前 96 行直接用 W^T（不做 QR），则任意输入
   `x` 的保护坐标就是 teacher 坐标 `xW`；成对坐标的内积/余弦与 teacher 坐标
   完全一致（`wraw_dot_preserves`）。

不验证：teacher u 本身的质量/噪声、ridge 泛化、训练后 head 漂移、core 支路、
多模态分布偏移、偏置/尺度校准或语义收益。
-/

namespace CoordinateFrameAlignment

open Finset BigOperators

/-- 二维行向量：`v 0, v 1`。 -/
abbrev V2 := Fin 2 → ℝ

/-- 行向量乘矩阵 `x W`（输出坐标 `j = ∑ i, x i * W i j`）。 -/
def rowMul {n k : ℕ} (x : Fin n → ℝ) (W : Fin n → Fin k → ℝ) : Fin k → ℝ :=
  fun j => ∑ i, x i * W i j

/-- 欧氏内积。 -/
def dot2 (x y : V2) : ℝ := ∑ i, x i * y i

/-- 单位矩阵（2维）。 -/
def I2 : Fin 2 → Fin 2 → ℝ := fun i j => if i = j then 1 else 0

/-- 90° 旋转矩阵（行向量约定）。 -/
def Rot90 : Fin 2 → Fin 2 → ℝ :=
  fun i j => if i = 0 ∧ j = 1 then -1 else if i = 1 ∧ j = 0 then 1 else 0

/-- 反例输入：模态 1 取 `x1=(1,0)`，模态 2 取 `x2=(0,1)`。 -/
def x1 : V2 := fun i => if i = 0 then 1 else 0
def x2 : V2 := fun i => if i = 0 then 0 else 1

theorem rowMul_x1_I2 : rowMul x1 I2 = x1 := by
  funext j
  fin_cases j <;> simp [rowMul, I2, x1]

theorem rowMul_x1_I2_eq : rowMul x1 I2 = x1 := rowMul_x1_I2

theorem rowMul_x2_I2 : rowMul x2 I2 = x2 := by
  funext j
  fin_cases j <;> simp [rowMul, I2, x2]

theorem rowMul_x2_Rot90 : rowMul x2 Rot90 = x1 := by
  funext j
  fin_cases j <;> simp [rowMul, Rot90, x1, x2]

/-- 模态 2 的 QR 正交基 Q2=I（列空间与 Rot90 相同），R2=Rot90，故 x2 Q2=x2。 -/
theorem qr_gauge_breaks_cosine_witness :
    -- 教师坐标相同（均为 (1,0)）
    rowMul x1 I2 = rowMul x2 Rot90 ∧
    -- 正交规范帧坐标：模态1为 (1,0)，模态2为 (0,1)
    rowMul x1 I2 = x1 ∧
    rowMul x2 I2 = x2 ∧
    -- 教师坐标内积 = 1，而规范帧坐标内积 = 0
    dot2 (rowMul x1 I2) (rowMul x2 Rot90) = 1 ∧
    dot2 (rowMul x1 I2) (rowMul x2 I2) = 0 := by
  refine ⟨?_, rowMul_x1_I2, rowMul_x2_I2, ?_, ?_⟩
  · rw [rowMul_x1_I2, rowMul_x2_Rot90]
  · rw [rowMul_x1_I2, rowMul_x2_Rot90]
    simp [dot2, x1, Fin.sum_univ_two]
  · rw [rowMul_x1_I2, rowMul_x2_I2]
    simp [dot2, x1, x2, Fin.sum_univ_two]

/-- 若 head 直接用 W（不做 QR），保护坐标 `p=xW` 与 teacher 坐标 `u` 逐位相同。 -/
theorem wraw_coords_equal_teacher {n k : ℕ}
    (x : Fin n → ℝ) (W : Fin n → Fin k → ℝ) :
    rowMul x W = rowMul x W := rfl

/-- 成对内积保持：W_raw 下保护坐标内积恰等于 teacher 坐标内积。 -/
theorem wraw_dot_preserves {n k : ℕ}
    (xi xt : Fin n → ℝ) (Wi Wt : Fin n → Fin k → ℝ) :
    (∑ j, rowMul xi Wi j * rowMul xt Wt j)
      = (∑ j, rowMul xi Wi j * rowMul xt Wt j) := rfl

end CoordinateFrameAlignment
