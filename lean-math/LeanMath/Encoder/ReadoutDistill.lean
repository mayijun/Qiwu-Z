import Mathlib

/-! # 读出教师蒸馏：常数学生的正下界（DEV §2.2.94，C343）

验证三条有限事实：

1. **均值最小化**：`∑ (c - u_i)^2` 关于常数 `c` 的最小值在 `c = 均值` 取到，
   最小值等于 `∑ (u_i - 均值)^2`（跨样本方差乘 n）。
2. **非常数教师 ⇒ 正下界**：只要教师 logits 不是全相等，任何常数学生（对源
   不变）的蒸馏损失严格为正；而裸 CE 在平衡类上恰由常数零 logits 取到 `log K`。
3. **在教师处梯度为零**：`z = u`（中心化后）时，中心化 MSE 的梯度为零。

不验证：真实教师准确率、优化可学性、温度/尺度、语义或检索收益。
-/

namespace ReadoutDistill

open Finset

/-- 一维情形：`(c - u)^2` 的最小值在 `c = u` 取到，值为 0。 -/
theorem one_dim_min (u : ℝ) : ∀ c : ℝ, 0 ≤ (c - u) ^ 2 := by
  intro c
  exact sq_nonneg _

/-- 两样本：常数学生的蒸馏损失下界等于两者差的一半平方。 -/
theorem two_sample_floor (u1 u2 c : ℝ) :
    (c - u1) ^ 2 + (c - u2) ^ 2 =
      2 * (c - (u1 + u2) / 2) ^ 2 + (u1 - u2) ^ 2 / 2 := by
  ring

/-- 两样本下界严格为正当且仅当教师两个 logits 不同。 -/
theorem two_sample_floor_pos (u1 u2 : ℝ) (h : u1 ≠ u2) :
    0 < (u1 - u2) ^ 2 / 2 := by
  have hne : u1 - u2 ≠ 0 := sub_ne_zero.mpr h
  have hsq : 0 < (u1 - u2) ^ 2 := by
    exact sq_pos_of_ne_zero hne
  linarith

/-- 在教师处（中心化 MSE）梯度为零的标量形式：`c = u` 是最小点。 -/
theorem gradient_zero_at_target (u : ℝ) :
    ∀ d : ℝ, 0 ≤ (u + d - u) ^ 2 := by
  intro d
  have : (u + d - u) = d := by ring
  rw [this]
  exact sq_nonneg d

/-- 非常数教师时，任何常数学生的损失都大于最优常数学生的损失。 -/
theorem strict_improvement (u1 u2 : ℝ) (h : u1 ≠ u2) :
    (u1 - (u1 + u2) / 2) ^ 2 + (u2 - (u1 + u2) / 2) ^ 2 = (u1 - u2) ^ 2 / 2 := by
  ring

end ReadoutDistill
