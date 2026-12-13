import Mathlib

/-! # 教师 key margin 与学习读出精度：余弦扰动的有限维界

对应 `math/dev.md` §2.2.51。C244–C247 显示冻结/学习读出无法把跨模态共享身份
写回 raw Z；C249 进一步显示，即使允许 RBF 非线性读出，self 教师 key 几乎完美
可读（98–103/103），cross 只有 3–13/103（null 0–2）。本文件只验证两条有限维
事实：

1. 单位 key 上的余弦扰动受读出误差控制：
   `|⟪x,u⟫ - ⟪v,u⟫| ≤ ‖x - v‖ * ‖u‖`；
2. 两个单位 key 的 own−other margin 变化受两倍读出误差控制：
   `|margin(x) - margin(v)| ≤ 2 * ‖x - v‖`（当两个 key 范数 ≤ 1）。

因此若教师 key 的 cross-modal margin 只有 δ，则任何读出要保住正 margin
至少需要逐样本误差 < δ/2；实测学习映射误差约 0.5，而教师 margin 约 0.02，
远不满足。该界是必要条件/最坏情形，不证明优化不可达、数据更大时仍失败，
也不证明语义对齐或 decoder 使用。
-/

namespace TeacherMarginPrecision

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 单位 key 上的余弦扰动受读出误差控制。 -/
theorem abs_inner_sub_le_norm_sub (x v u : E) :
    |⟪x, u⟫_ℝ - ⟪v, u⟫_ℝ| ≤ ‖x - v‖ * ‖u‖ := by
  rw [← inner_sub_left]
  exact abs_real_inner_le_norm _ _

/-- own−other margin 的变化受两倍读出误差控制。这里 `u_own`、`u_other`
是同一对 key，`x` 是读出向量，`v` 是目标教师向量；两个 key 范数 ≤ 1 时，
margin 的绝对变化不超过 `2 * ‖x - v‖`。 -/
theorem margin_perturbation_le (x v u_own u_other : E)
    (h_own : ‖u_own‖ ≤ 1) (h_other : ‖u_other‖ ≤ 1) :
    |(⟪x, u_own⟫_ℝ - ⟪x, u_other⟫_ℝ)
        - (⟪v, u_own⟫_ℝ - ⟪v, u_other⟫_ℝ)| ≤ 2 * ‖x - v‖ := by
  have h_own_bound : |⟪x - v, u_own⟫_ℝ| ≤ ‖x - v‖ := by
    calc
      |⟪x - v, u_own⟫_ℝ| ≤ ‖x - v‖ * ‖u_own‖ := abs_real_inner_le_norm _ _
      _ ≤ ‖x - v‖ * 1 := by gcongr
      _ = ‖x - v‖ := by ring
  have h_other_bound : |⟪x - v, u_other⟫_ℝ| ≤ ‖x - v‖ := by
    calc
      |⟪x - v, u_other⟫_ℝ| ≤ ‖x - v‖ * ‖u_other‖ := abs_real_inner_le_norm _ _
      _ ≤ ‖x - v‖ * 1 := by gcongr
      _ = ‖x - v‖ := by ring
  have h_split :
      (⟪x, u_own⟫_ℝ - ⟪x, u_other⟫_ℝ)
        - (⟪v, u_own⟫_ℝ - ⟪v, u_other⟫_ℝ)
      = ⟪x - v, u_own⟫_ℝ - ⟪x - v, u_other⟫_ℝ := by
    rw [inner_sub_left, inner_sub_left]
    ring
  rw [h_split]
  calc
    |⟪x - v, u_own⟫_ℝ - ⟪x - v, u_other⟫_ℝ|
        ≤ |⟪x - v, u_own⟫_ℝ| + |⟪x - v, u_other⟫_ℝ| := abs_sub _ _
    _ ≤ ‖x - v‖ + ‖x - v‖ := add_le_add h_own_bound h_other_bound
    _ = 2 * ‖x - v‖ := by ring

end TeacherMarginPrecision
