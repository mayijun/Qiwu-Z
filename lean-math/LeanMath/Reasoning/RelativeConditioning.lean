import Mathlib

/-!
# 相对条件中心：固定位移区域的平移等变与幅度缩放（DEV §2.2.239 / C732）

C732 测试“相对区域头”：条件 c 只决定固定位移 d(c)（由方向 u(c) 与正幅度 α(c) 组成），
中心写成 center(z, c) = z + d(c)，而不是像 TokenRegionHead 那样由 (z, cond) 共同预测
state-dependent 中心残差。本文件只证该结构的有限代数性质：

1. 平移等变：center(z + a, c) = center(z, c) + a；
2. 相对位移不变：center(z + a, c) - (z + a) = center(z, c) - z；
3. 正幅度缩放：若 ‖u‖ = 1 且 α > 0，则 ‖α • u‖ = α。

边界：不证明宽度头平移等变（C732 的宽度仍依赖 z）、不证明学习到的方向/幅度正确、
不证明幅度校准、条件交换、反塌缩、收敛、泛化或相对头优于 state-dependent 头；
只证固定位移中心的形式性质。宽度/投影/端点误差等仍需实验门禁。
-/

namespace RelativeConditioning

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- 条件只决定固定位移 `d(c)` 的相对中心。 -/
def relativeCenter (z d : E) : E := z + d

/-- 相对中心对锚点平移等变：`center(z + a, c) = center(z, c) + a`。 -/
theorem relativeCenter_translate (z a d : E) :
    relativeCenter (z + a) d = relativeCenter z d + a := by
  simp [relativeCenter, add_assoc, add_comm, add_left_comm]

/-- 相对位移不随锚点平移变化：`center(z+a,c)-(z+a) = center(z,c)-z`。 -/
theorem relative_displacement_invariant (z a d : E) :
    relativeCenter (z + a) d - (z + a) = relativeCenter z d - z := by
  simp [relativeCenter, add_sub_cancel_right]

/-- 单位方向乘以正幅度后的范数等于幅度。 -/
theorem norm_amplitude_eq (u : E) (hu : ‖u‖ = 1) {α : ℝ} (hα : 0 < α) :
    ‖α • u‖ = α := by
  rw [norm_smul, hu, mul_one, Real.norm_eq_abs, abs_of_pos hα]

/-- 边界：幅度为 0 时位移为零（不提供非零方向信号）。 -/
theorem zero_amplitude_displacement (u : E) :
    relativeCenter 0 ((0 : ℝ) • u) = 0 := by
  simp [relativeCenter]

/-- 正幅度单调：同一单位方向下，α₁ ≤ α₂ 推出位移范数 ≤。 -/
theorem norm_amplitude_monotone (u : E) (hu : ‖u‖ = 1) {α₁ α₂ : ℝ}
    (hα₁ : 0 < α₁) (hα₁α₂ : α₁ ≤ α₂) :
    ‖α₁ • u‖ ≤ ‖α₂ • u‖ := by
  rw [norm_amplitude_eq u hu hα₁, norm_amplitude_eq u hu (lt_of_lt_of_le hα₁ hα₁α₂)]
  exact hα₁α₂

/-- 正幅度序的范数判据：‖α₁ • u‖ ≤ ‖α₂ • u‖ 当且仅当 α₁ ≤ α₂。 -/
theorem norm_amplitude_le_iff (u : E) (hu : ‖u‖ = 1) {α₁ α₂ : ℝ}
    (hα₁ : 0 < α₁) (hα₂ : 0 < α₂) :
    ‖α₁ • u‖ ≤ ‖α₂ • u‖ ↔ α₁ ≤ α₂ := by
  rw [norm_amplitude_eq u hu hα₁, norm_amplitude_eq u hu hα₂]

/-- 幅度比等于位移范数比（同一单位方向、正幅度）。 -/
theorem norm_amplitude_ratio (u : E) (hu : ‖u‖ = 1) {α₁ α₂ : ℝ}
    (hα₁ : 0 < α₁) (hα₂ : 0 < α₂) :
    ‖α₂ • u‖ / ‖α₁ • u‖ = α₂ / α₁ := by
  rw [norm_amplitude_eq u hu hα₂, norm_amplitude_eq u hu hα₁]

/-- 同一方向、不同正幅度：位移互为正标量倍（方向共享，只有长度不同）。 -/
theorem positive_scalar_multiple_of_unit (u : E) {α₁ α₂ : ℝ}
    (hα₁ : 0 < α₁) (hα₂ : 0 < α₂) :
    ∃ c : ℝ, 0 < c ∧ α₁ • u = c • (α₂ • u) := by
  refine ⟨α₁ / α₂, div_pos hα₁ hα₂, ?_⟩
  rw [smul_smul]
  congr 1
  field_simp

/-- 幅度交换反事实：同一锚点下，α₁ ≤ α₂ 时 center(z, α₁u) 的位移范数 ≤ α₂u。 -/
theorem relative_center_amplitude_order (z u : E) (hu : ‖u‖ = 1) {α₁ α₂ : ℝ}
    (hα₁ : 0 < α₁) (hα₁α₂ : α₁ ≤ α₂) :
    ‖relativeCenter z (α₁ • u) - z‖ ≤ ‖relativeCenter z (α₂ • u) - z‖ := by
  simp [relativeCenter, norm_amplitude_monotone u hu hα₁ hα₁α₂]

end RelativeConditioning
