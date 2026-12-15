import Mathlib

/-!
# §2.2.152 文本塔协议不一致时的目标衰减（Lean P1–P6）

对应 `math/dev.md` §2.2.152。

设冻结尾塔在两种 attention 协议下给出同一句子的两个嵌入 `a = g_masked(y)`、
`b = g_nomask(y)`（如项目 valid-mask 与 SigLIP 原生 no-mask，固定 64 长度）。
若训练目标同时把学生 `f(y)` 拉向 `a` 与 `b`（在线 no-mask、EMA target / anchor /
NP 教师仍 masked），平方损失下逐点最优解是两者中点 `m = (a + b) / 2`：

  `‖f - a‖² + ‖f - b‖² = 2‖f - m‖² + ‖a - b‖² / 2`      (P1)

故最小风险是 `‖a - b‖² / 2`（P2），且任意 `f` 都不低于中点（P3）。
沿任一方向 `u`，中点相对两目标的偏差恰为协议差投影的一半（P4），
平方衰减为 `⟪a - b, u⟫² / 4`（P5）；与协议差正交的方向**完全不受影响**（P6）。

这解释了为什么“只改在线学生、教师仍 masked”会把 no-mask 暴露出来的增量方向
系统性地压回去：被压的正是 `a - b` 张成的方向，而不是随机噪声方向。

**边界（本文件不证）**：
- 不证 CCA 谱、`effect_rank`、有限样本置换零分布；
- 不证余弦损失的定量最优解（本文件只覆盖平方损失；余弦情形只有定性同向）；
- 不证优化可达性、EMA 滞后、其它损失项（重建 / 解码）的联合效应；
- 不证“中点即部署最优”——它只是**该两项平方损失**的逐点最优。
-/

open scoped RealInnerProductSpace

namespace LeanMath.ProtocolConsistency

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- P1：两项平方目标可分解为「到中点的平方距离」与「协议差的平方」。 -/
theorem two_target_decomp (f a b : E) :
    ‖f - a‖ ^ 2 + ‖f - b‖ ^ 2
      = 2 * ‖f - (2 : ℝ)⁻¹ • (a + b)‖ ^ 2 + ‖a - b‖ ^ 2 / 2 := by
  have hfa : f - a = (f - (2 : ℝ)⁻¹ • (a + b)) - ((2 : ℝ)⁻¹ • (a - b)) := by
    rw [smul_add, smul_sub]
    module
  have hfb : f - b = (f - (2 : ℝ)⁻¹ • (a + b)) + ((2 : ℝ)⁻¹ • (a - b)) := by
    rw [smul_add, smul_sub]
    module
  have hpar : ‖(f - (2 : ℝ)⁻¹ • (a + b)) - ((2 : ℝ)⁻¹ • (a - b))‖ ^ 2
      + ‖(f - (2 : ℝ)⁻¹ • (a + b)) + ((2 : ℝ)⁻¹ • (a - b))‖ ^ 2
      = 2 * ‖f - (2 : ℝ)⁻¹ • (a + b)‖ ^ 2
        + 2 * ‖(2 : ℝ)⁻¹ • (a - b)‖ ^ 2 := by
    have h := parallelogram_law_with_norm ℝ (f - (2 : ℝ)⁻¹ • (a + b))
      ((2 : ℝ)⁻¹ • (a - b))
    linarith [h]
  have hhalf : ‖(2 : ℝ)⁻¹ • (a - b)‖ ^ 2 = ‖a - b‖ ^ 2 / 4 := by
    rw [norm_smul]
    have h2 : ‖((2 : ℝ)⁻¹)‖ = 1 / 2 := by
      rw [Real.norm_eq_abs]
      norm_num
    rw [h2]
    ring
  rw [hfa, hfb, hpar, hhalf]
  ring

/-- P2：中点处的两项风险恰为协议差的平方之半。 -/
theorem midpoint_risk (a b : E) :
    ‖(2 : ℝ)⁻¹ • (a + b) - a‖ ^ 2 + ‖(2 : ℝ)⁻¹ • (a + b) - b‖ ^ 2
      = ‖a - b‖ ^ 2 / 2 := by
  simpa using two_target_decomp ((2 : ℝ)⁻¹ • (a + b)) a b

/-- P3：中点逐点最优——任何 `f` 的两项平方风险都不低于中点。 -/
theorem midpoint_le (f a b : E) :
    ‖(2 : ℝ)⁻¹ • (a + b) - a‖ ^ 2 + ‖(2 : ℝ)⁻¹ • (a + b) - b‖ ^ 2
      ≤ ‖f - a‖ ^ 2 + ‖f - b‖ ^ 2 := by
  rw [midpoint_risk, two_target_decomp f a b]
  nlinarith [sq_nonneg ‖f - (2 : ℝ)⁻¹ • (a + b)‖]

/-- P4：沿方向 `u`，中点相对第一个目标的偏差是协议差投影的一半。 -/
theorem inner_midpoint_sub (a b u : E) :
    ⟪(2 : ℝ)⁻¹ • (a + b) - a, u⟫ = -⟪a - b, u⟫ / 2 := by
  simp only [inner_sub_left, inner_add_left, real_inner_smul_left]
  ring

/-- P5：沿方向 `u` 的平方衰减等于协议差投影平方的四分之一。 -/
theorem attenuation_sq (a b u : E) :
    ⟪(2 : ℝ)⁻¹ • (a + b) - a, u⟫ ^ 2 = ⟪a - b, u⟫ ^ 2 / 4 := by
  rw [inner_midpoint_sub]
  ring

/-- P6：与协议差正交的方向不受影响——中点的投影等于第一个目标的投影。 -/
theorem midpoint_eq_of_orthogonal (a b u : E) (h : ⟪a - b, u⟫ = 0) :
    ⟪(2 : ℝ)⁻¹ • (a + b), u⟫ = ⟪a, u⟫ := by
  have h1 : ⟪(2 : ℝ)⁻¹ • (a + b) - a, u⟫ = 0 := by
    rw [inner_midpoint_sub, h]
    simp
  have h2 : ⟪(2 : ℝ)⁻¹ • (a + b), u⟫ - ⟪a, u⟫ = 0 := by
    rw [← inner_sub_left]
    exact h1
  linarith

end LeanMath.ProtocolConsistency
