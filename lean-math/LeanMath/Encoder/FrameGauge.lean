import Mathlib
import LeanMath.Decoder.FrozenFeatureTarget

/-!
# 相对帧（gauge）的代数边界（DEV §2.2.119 (9j)）

本文件形式化「跨模态相对帧」这条线的四组核心代数事实（G1–G4；G5 是 G2 的推论）。它们共同解释了一个
已被大量实验观测到的现象：**在损失里放一个固定帧、或者让梯度去学帧，都不改变
可达集合；只有把帧放到编码器之外（读出/接口）才是真正的架构变量。**

1. `range_cos_comp_frame`：固定帧 `W` 作用在编码器输出上，只把可达损失集合
   **重新参数化**（`x ↦ W x` 是双射），可达值集合完全相同。⇒ 常数帧没有新的
   可达损失，也没有新的训练信号；它在优化里是可吸收的。
2. `rowGram_mul_orthogonal`：右乘正交帧 `Q`（`Q * Qᵀ = 1`）保持样本行 Gram
   `X Xᵀ` 不变 ⇒ 奇异值、谱、PR/d、逐样本范数都逐位不变。⇒ 正交帧**不可能**
   塌缩表示（与白化/岭映射相反）。
3. `frameObjective_add`：配对线性目标 `J(W) = tr(Wᵀ C)`（`C = Xᵀ Y` 为配对交叉
   协方差）对 `W` 是**仿射**的，增量精确等于 `tr(Dᵀ C)`。⇒ 用旧帧 `W` 训练时，
   「帧修正」这一项只为 `C` 在 `D` 上的投影供梯度；`C` 的零空间方向**没有**帧
   信号（这正是 §11 实测「全矩阵帧角在 n~10³ 不可辨识」的代数来源）。
4. `frame_null_witness`：秩 1 的 `C` 给出显式反例——`W = I` 与 `W = diag(1,-1)`
   目标值相同且都正交，但两者不同。⇒ 只有 `C` 的列空间方向可辨识，零空间方向
   的帧不可辨识，任何声称「已定帧」的全秩读数都必须给出可辨识性边界。

边界：只做有限维实代数。不形式化白化 `Σ^{-1/2}` 的存在性/谱下界、有限样本噪声、
CCA 的统计收敛、优化动力学、训练收益，也不声称「正交帧一定更好」——正交帧保谱
只说明它不可能塌缩，不说明它足以对齐。
-/

namespace FrameGauge

open Matrix
open scoped InnerProductSpace

noncomputable section

variable {d n : ℕ}

/-- 两个向量的余弦（分母为 0 时按 Lean 的除法约定取 0）。 -/
def cos (x y : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ⟪x, y⟫_ℝ / (‖x‖ * ‖y‖)

/-- G1：固定帧只重新参数化编码器输出，可达余弦集合不变。

即：`{cos (W x) y | x} = {cos x y | x}`。因此「在损失里乘一个常数帧」不能改变
可达损失集合；若帧是可训练参数而编码器自由，帧的正交部分与编码器的输出旋转
构成规范对称，梯度无法定帧。 -/
theorem range_cos_comp_frame (W : EuclideanSpace ℝ (Fin d) ≃ₗ[ℝ] EuclideanSpace ℝ (Fin d))
    (y : EuclideanSpace ℝ (Fin d)) :
    Set.range (fun x => cos (W x) y) = Set.range (fun x => cos x y) := by
  ext v
  constructor
  · rintro ⟨x, rfl⟩
    exact ⟨W x, rfl⟩
  · rintro ⟨x, rfl⟩
    refine ⟨W.symm x, ?_⟩
    show cos (W (W.symm x)) y = cos x y
    rw [LinearEquiv.apply_symm_apply]

/-- G2：右乘正交帧保持样本行 Gram 不变。

`(X * Q) * (X * Q)ᵀ = X * Xᵀ`。行 Gram 决定全部奇异值，也决定逐样本范数与
样本间余弦；因此正交帧下谱、PR/d、余弦排序全部逐位不变。 -/
theorem rowGram_mul_orthogonal (X : Matrix (Fin n) (Fin d) ℝ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (h : Q * Qᵀ = 1) :
    (X * Q) * (X * Q)ᵀ = X * Xᵀ := by
  calc
    (X * Q) * (X * Q)ᵀ = (X * Q) * (Qᵀ * Xᵀ) := by rw [Matrix.transpose_mul]
    _ = X * (Q * Qᵀ) * Xᵀ := by
      rw [Matrix.mul_assoc X Q (Qᵀ * Xᵀ), ← Matrix.mul_assoc Q Qᵀ Xᵀ,
        ← Matrix.mul_assoc X (Q * Qᵀ) Xᵀ]
    _ = X * Xᵀ := by rw [h, Matrix.mul_one]

/-- G3：配对线性目标的帧增量是精确的线性项（无二阶项）。

`J(W) = tr(Wᵀ C)`，则 `J(W + D) = J(W) + tr(Dᵀ C)`。因此：
- `D` 在 `C` 的零空间里时增量恰为 0（帧信号消失）；
- 帧修正的梯度只看见 `C` 的列空间，与「低秩可辨识」一致。 -/
def frameObjective (C W : Matrix (Fin d) (Fin d) ℝ) : ℝ := (Wᵀ * C).trace

theorem frameObjective_add (C W D : Matrix (Fin d) (Fin d) ℝ) :
    frameObjective C (W + D) = frameObjective C W + (Dᵀ * C).trace := by
  unfold frameObjective
  rw [Matrix.transpose_add, Matrix.add_mul, Matrix.trace_add]

/-- G3 推论：配对线性目标的差值精确等于 `tr(Dᵀ C)`。 -/
theorem frameObjective_sub (C W D : Matrix (Fin d) (Fin d) ℝ) :
    frameObjective C (W + D) - frameObjective C W = (Dᵀ * C).trace := by
  rw [frameObjective_add]
  ring

/-- G4：秩 1 交叉协方差的显式不可辨识见证。

`C = diag(1,0)`、`W₁ = I`、`W₂ = diag(1,-1)`：两者都正交、目标值都为 1，
但 `W₁ ≠ W₂`。⇒ 零空间方向的帧符号不可辨识。 -/
def C1 : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, 0]

def W1 : Matrix (Fin 2) (Fin 2) ℝ := 1

def W2 : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, -1]

theorem W2_orthogonal : W2 * W2ᵀ = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [W2, Matrix.mul_apply, Fin.sum_univ_two]

theorem frameObjective_C1_W1 : frameObjective C1 W1 = 1 := by
  simp [frameObjective, C1, W1, Matrix.trace_fin_two]

theorem frameObjective_C1_W2 : frameObjective C1 W2 = 1 := by
  simp [frameObjective, C1, W2, Matrix.trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two]

theorem W1_ne_W2 : W1 ≠ W2 := by
  intro h
  have := congrFun (congrFun h 1) 1
  norm_num [W1, W2] at this

theorem frame_null_witness :
    W1 * W1ᵀ = 1 ∧ W2 * W2ᵀ = 1 ∧
      frameObjective C1 W1 = frameObjective C1 W2 ∧ W1 ≠ W2 := by
  refine ⟨?_, W2_orthogonal, ?_, W1_ne_W2⟩
  · simp [W1]
  · rw [frameObjective_C1_W1, frameObjective_C1_W2]

/-- G5（推论）：正交帧下逐样本内积不变 ⇒ 逐样本余弦排序不变。 -/
theorem row_inner_mul_orthogonal (X : Matrix (Fin n) (Fin d) ℝ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (h : Q * Qᵀ = 1) (i j : Fin n) :
    (X * Q * (X * Q)ᵀ) i j = (X * Xᵀ) i j := by
  rw [rowGram_mul_orthogonal X Q h]

/-- G6（共同旋转不改变跨模态候选分数）：同一个 Q 同时右乘 X/Y 时，
`(XQ)(YQ)ᵀ = XYᵀ`。因此余弦（若各行先归一化）、点积排序与检索都不变。
C436/C444 的单侧 Procrustes 是 `XQ` 对未变换的 Y，不属于这个共同变换。 -/
theorem crossGram_mul_common_orthogonal
    (X Y : Matrix (Fin n) (Fin d) ℝ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (h : Q * Qᵀ = 1) :
    (X * Q) * (Y * Q)ᵀ = X * Yᵀ := by
  calc
    (X * Q) * (Y * Q)ᵀ = (X * Q) * (Qᵀ * Yᵀ) := by rw [Matrix.transpose_mul]
    _ = X * (Q * Qᵀ) * Yᵀ := by
      rw [Matrix.mul_assoc X Q (Qᵀ * Yᵀ), ← Matrix.mul_assoc Q Qᵀ Yᵀ,
        ← Matrix.mul_assoc X (Q * Qᵀ) Yᵀ]
    _ = X * Yᵀ := by rw [h, Matrix.mul_one]

end

end FrameGauge
