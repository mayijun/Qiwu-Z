import Mathlib

/-! # 潜空间位移接口的有限代数边界（DEV §2.2.138）

三个最小事实：

1. `delta_add_common`：给同一转移的两个端点加相同向量，位移不变。
   因此位移不能表示只由共同状态均值承载的信息。
2. `sqDelta_grad_at_constant`：一维平方误差逆动力学目标在常数输出点
   `z_t = z_next = 0` 仍可有非零的端点导数。是否传到编码器参数是另一个
   Jacobian 问题；本文件不证明优化逃逸。
3. `delta_only_not_action_identifiable`：在状态依赖矩阵 `B s` 的线性动力学中，
   两个不同动作可产生完全相同的 `Δz`。因此一般需要 `[z_t, Δz]`、
   动作条件动力学或额外状态，而不能宣称 `Δz` 单独辨识动作。

只覆盖有限维实代数与显式 witness；不覆盖真实编码器、自动微分、噪声、
跨 episode 数据、B=1 统计、收敛、泛化、语言语义或闭环控制。
-/

namespace LatentDeltaInterface

open Matrix

noncomputable section

/-- 同一条轨迹相邻端点的位移。 -/
def delta {d : Type*} [AddCommGroup d] (z_next z_t : d) : d := z_next - z_t

/-- D1：共同平移不改变位移。 -/
theorem delta_add_common {d : Type*} [AddCommGroup d] (z_next z_t c : d) :
    delta (z_next + c) (z_t + c) = delta z_next z_t := by
  unfold delta
  abel

/-- 一维平方逆动力学损失。 -/
def sqLoss (w z_next z_t a : ℝ) : ℝ := (w * (z_next - z_t) - a) ^ 2 / 2

/-- 一维平方损失 `(w (z_next-z_t) - a)^2 / 2` 对 `z_t` 的导数。 -/
def sqLossDt (w z_next z_t a : ℝ) : ℝ := -w * (w * (z_next - z_t) - a)

/-- 一维平方损失对 `z_next` 的导数。 -/
def sqLossDnext (w z_next z_t a : ℝ) : ℝ := w * (w * (z_next - z_t) - a)

/-- D2：在常数端点 0、非零解码器权重和非零动作残差下，`z_t` 导数非零。 -/
theorem sqDelta_grad_at_constant (w a : ℝ) (hw : w ≠ 0) (ha : a ≠ 0) :
    sqLossDt w 0 0 a ≠ 0 := by
  rw [sqLossDt]
  simp only [sub_zero, mul_zero, zero_sub]
  intro h
  have hwa : w * a ≠ 0 := mul_ne_zero hw ha
  apply hwa
  exact (by simpa only [mul_neg, neg_mul, neg_neg] using h : w * a = 0)

/-- D2 的另一方向：`z_next` 导数与 `z_t` 导数精确相反。 -/
theorem sqDelta_grad_opposite (w z_next z_t a : ℝ) :
    sqLossDnext w z_next z_t a = -sqLossDt w z_next z_t a := by
  unfold sqLossDnext sqLossDt
  ring

/-- `sqLossDt` 确为损失对 `z_t` 的导数。 -/
theorem sqLoss_hasDerivAt_t (w z_next z_t a : ℝ) :
    HasDerivAt (fun t => sqLoss w z_next t a) (sqLossDt w z_next z_t a) z_t := by
  unfold sqLoss sqLossDt
  have h : HasDerivAt (fun t => w * (z_next - t) - a) (-w) z_t := by
    have h0 : HasDerivAt (fun t => z_next - t) (-1) z_t := by
      simpa using (hasDerivAt_id z_t).const_sub z_next
    simpa only [mul_sub, mul_neg_one] using (h0.const_mul w).sub_const a
  exact (h.pow 2).div_const 2 |>.congr_deriv (by ring)

/-- `sqLossDnext` 确为损失对 `z_next` 的导数。 -/
theorem sqLoss_hasDerivAt_next (w z_next z_t a : ℝ) :
    HasDerivAt (fun n => sqLoss w n z_t a) (sqLossDnext w z_next z_t a) z_next := by
  unfold sqLoss sqLossDnext
  have h : HasDerivAt (fun n => w * (n - z_t) - a) w z_next := by
    have h0 : HasDerivAt (fun n => n - z_t) 1 z_next :=
      (hasDerivAt_id z_next).sub_const z_t
    simpa only [mul_sub, mul_one] using (h0.const_mul w).sub_const a
  exact (h.pow 2).div_const 2 |>.congr_deriv (by ring)

/-- 二动作、一维状态/动作空间中的状态依赖动力学 witness。

`B(s,a) = s*a`。在 `s=0` 时，任意动作的位移都是 0，因此动作不可辨识。 -/
def stateDependentStep (s a : ℝ) : ℝ := s * a

/-- D3：同一状态下两个不同动作产生相同位移。 -/
theorem delta_only_not_action_identifiable :
    stateDependentStep 0 1 = stateDependentStep 0 2 ∧ (1 : ℝ) ≠ 2 := by
  constructor
  · simp [stateDependentStep]
  · norm_num

/-- D3 的矩阵形式：固定状态 `s` 的动作矩阵有非零零空间时，不同动作差
    `v ∈ ker B` 给出相同位移。结论按两个动作向量表述。 -/
theorem matrix_delta_not_action_identifiable
    {d m : Type*} [Fintype d] [DecidableEq d] [Fintype m] [DecidableEq m]
    (B : Matrix d m ℝ) (a v : m → ℝ) (hv : B *ᵥ v = 0) :
    B *ᵥ (a + v) = B *ᵥ a := by
  rw [Matrix.mulVec_add, hv, add_zero]

end

end LatentDeltaInterface
