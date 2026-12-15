import Mathlib

/-!
DEV §2.2.119.4(10k)：锚正交补锥的一阶不变性。

设 `P` 是对称幂等投影（`P² = P`、`Pᵀ = P`），其核包含冻结锚行空间
（对每个锚行 `a` 有 `P a = 0`）。把锥损失定义在 `u = P z` 上，且损失只通过
单位方向 `û` 依赖 `u`（余弦尺度不变 ⇒ `⟪g_u, u⟫ = 0`）。

命题：
- (a) 对任意锚行 `a`（`P a = 0`），梯度 `g_z = P g_u` 满足 `⟪g_z, a⟫ = 0`；
- (b) `⟪g_z, z⟫ = 0`。

故一步梯度更新 `z ↦ z − η g_z` 同时保持锚内积 `z·a` 与范数 `‖z‖` 的一阶不变，
从而冻结锚的余弦读数 `cos(z, a)` 一阶不变。

边界：只证**一阶（无穷小）**不变性；不涉及有限步长、其他损失/优化器、网络非线性、
锚均值/中心化口径差异，也不证明在这个补空间里对齐有效或可达。它只说明「把对齐
力投影到锚行空间的正交补」不会一阶改动锚读数，因此是一个可检验的隔离设计。
-/

namespace AnchorComplementCone

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- `P a = 0 ⇒ ⟪P g, a⟫ = 0`：梯度落在锚行空间的正交补。 -/
theorem inner_proj_eq_zero_of_ker
    (P : E →L[ℝ] E)
    (hsymm : ∀ x y : E, inner ℝ (P x) y = inner ℝ x (P y))
    {a : E} (ha : P a = 0) (g : E) :
    inner ℝ (P g) a = 0 := by
  rw [hsymm g a, ha, inner_zero_right]

/-- 若 `u = P z` 且 `⟪g, u⟫ = 0`，则 `⟪P g, z⟫ = 0`（余弦尺度不变 ⇒ 无径向分量）。 -/
theorem inner_proj_eq_zero_of_tangent
    (P : E →L[ℝ] E)
    (hsymm : ∀ x y : E, inner ℝ (P x) y = inner ℝ x (P y))
    {z u g : E} (hu : u = P z) (hg : inner ℝ g u = 0) :
    inner ℝ (P g) z = 0 := by
  rw [hsymm g z, ← hu]
  exact hg

/-- 两项合起来：锚行内积与范数的一阶导数均为零。 -/
theorem anchor_complement_stationary
    (P : E →L[ℝ] E)
    (hsymm : ∀ x y : E, inner ℝ (P x) y = inner ℝ x (P y))
    {a z u g : E} (ha : P a = 0) (hu : u = P z) (hg : inner ℝ g u = 0) :
    inner ℝ (P g) a = 0 ∧ inner ℝ (P g) z = 0 :=
  ⟨inner_proj_eq_zero_of_ker P hsymm ha g,
   inner_proj_eq_zero_of_tangent P hsymm hu hg⟩

end AnchorComplementCone
