import Mathlib
import LeanMath.Encoder.ClosedFormDistill

/-!
# 中心化闭式适配器（P1b）的代数边界（DEV §2.2.119 (9l)）

CFD (9k) 的 200 步阴性显示：未中心化的闭式适配器可以拟合 in-sample 余弦，
但 post-cos / residual-cos 都低。P1b 的最小改动是**同时中心化拟合与余弦**：

* 拟合：`W* = argmin ||(X-μx)W - (Y-μy)||² + λ||W||²`；
* 损失：`1 - cos((x-μx)W*, y-μy)`。

本文件只证四条中心化特有的代数事实：

1. `mean_add_const` / `center_shift` / `center_shift_pair`：共同常量平移不改变
   中心化向量，因此任何以中心化向量为输入的函数（含余弦）在平移下不变。
2. `centerRows_shift`：矩阵逐行共同平移不改变中心化矩阵，因此中心化最小二乘
   拟合的输入不变。
3. `centered_normal_equation_residual_orthogonal`：中心化拟合的残差仍精确正交于
   中心化学生张成空间；中心化不能创造该空间之外的信息。
4. `centered_refit_cancels`：重拟合的中心化适配器仍吸收可逆线性重参数化
   `Q`（`(Xc Q)(Q⁻¹ W) = Xc W`），所以 P1b 仍是内容机制，不是定帧机制。

边界：只做有限维实内积与有限矩阵代数；不证明岭回归 `λ>0` 的显式解、留出泛化、
谱条件数、优化动力学或训练收益；也不排除「均值之外的共模/低秩共享分量」仍主导
中心化余弦——这正是 P1b 臂必须用打散配对 null、`post_cos`、`residual_cos` 与
`PR/d` 联合判读的原因。
-/

namespace CenteredClosedFormDistill

open scoped InnerProductSpace
open Matrix

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 有限非空索引上的均值（标量乘逆，避免在向量空间上使用除法）。 -/
def mean {ι : Type*} [Fintype ι] [Nonempty ι] (y : ι → E) : E :=
  ((Fintype.card ι : ℝ)⁻¹) • (∑ i, y i)

/-- 逐样本中心化。 -/
def center {ι : Type*} [Fintype ι] [Nonempty ι] (y : ι → E) : ι → E :=
  fun i => y i - mean y

/-- 共同常量平移只改变均值，不改变中心化向量。 -/
theorem mean_add_const {ι : Type*} [Fintype ι] [Nonempty ι] (y : ι → E) (c : E) :
    mean (fun i => y i + c) = mean y + c := by
  unfold mean
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ]
  rw [← Nat.cast_smul_eq_nsmul ℝ (Fintype.card ι) c]
  rw [smul_add, smul_smul]
  have hc : (Fintype.card ι : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  rw [inv_mul_cancel₀ hc, one_smul]

/-- `(y+c) - mean(y+c) = y - mean(y)`。 -/
theorem center_shift {ι : Type*} [Fintype ι] [Nonempty ι] (y : ι → E) (c : E) :
    center (fun i => y i + c) = center y := by
  funext i
  unfold center
  rw [mean_add_const]
  simp only [sub_eq_add_neg]
  abel

/-- 任意以中心化向量为输入的函数（含余弦）在共同常量平移下不变。 -/
theorem center_shift_pair {ι : Type*} [Fintype ι] [Nonempty ι]
    (y z : ι → E) (c d : E) (f : (ι → E) → (ι → E) → ℝ) :
    f (center (fun i => y i + c)) (center (fun i => z i + d)) =
      f (center y) (center z) := by
  rw [center_shift, center_shift]

/-- 矩阵的行均值（`Fin (n+1)` 行，避免空行）。 -/
def rowMean {n d : ℕ} (X : Matrix (Fin (n + 1)) (Fin d) ℝ) : Fin d → ℝ :=
  fun j => (∑ i, X i j) / ((n + 1 : ℕ) : ℝ)

/-- 矩阵逐行中心化。 -/
def centerRows {n d : ℕ} (X : Matrix (Fin (n + 1)) (Fin d) ℝ) :
    Matrix (Fin (n + 1)) (Fin d) ℝ :=
  X - Matrix.of (fun _ j => rowMean X j)

/-- 行加常量不改变中心化矩阵；中心化拟合的输入在共同平移下不变。 -/
theorem centerRows_shift {n d : ℕ} (X : Matrix (Fin (n + 1)) (Fin d) ℝ)
    (c : Fin d → ℝ) :
    centerRows (X + Matrix.of (fun _ j => c j)) = centerRows X := by
  ext i j
  unfold centerRows rowMean
  simp only [Matrix.sub_apply, Matrix.add_apply, Matrix.of_apply]
  rw [Finset.sum_add_distrib]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn : (((n + 1 : ℕ) : ℝ)) ≠ 0 := by positivity
  field_simp [hn]
  ring

/-- 中心化最小二乘的正规方程残差仍正交于中心化学生张成空间。 -/
theorem centered_normal_equation_residual_orthogonal {n d D : ℕ}
    (X : Matrix (Fin (n + 1)) (Fin d) ℝ) (Y : Matrix (Fin (n + 1)) (Fin D) ℝ)
    (W : Matrix (Fin d) (Fin D) ℝ)
    (h : (centerRows X)ᵀ * ((centerRows X) * W) = (centerRows X)ᵀ * (centerRows Y)) :
    (centerRows X)ᵀ * ((centerRows X) * W - centerRows Y) = 0 :=
  ClosedFormDistill.normal_equation_residual_orthogonal
    (centerRows X) W (centerRows Y) h

/-- 重拟合的中心化适配器仍吸收可逆线性重参数化：`(Xc Q)(Q⁻¹ W) = Xc W`。
⇒ P1b 是内容机制，不是定帧机制。 -/
theorem centered_refit_cancels {n d D : ℕ}
    (X : Matrix (Fin (n + 1)) (Fin d) ℝ)
    (Q Qinv : Matrix (Fin d) (Fin d) ℝ) (W : Matrix (Fin d) (Fin D) ℝ)
    (h : Q * Qinv = 1) :
    (centerRows X * Q) * (Qinv * W) = centerRows X * W := by
  rw [Matrix.mul_assoc, ← Matrix.mul_assoc Q Qinv W, h, Matrix.one_mul]

end

end CenteredClosedFormDistill
