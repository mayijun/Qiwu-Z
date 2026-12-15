import Mathlib

/-! # patch 级颜色目标的三个代数核心：均值平坦方向、单 token 依赖、驻点残差径向

对应 `math/dev.md` §3.19.8.15 的 S20b 与 S20a（2026-12-15 更正版）。本文件只形式化
**不依赖具体数值、也不依赖优化动力学**的三条结构事实，用来把「池化目标为什么会磨平
token 方差」与「颜色词的驻点为什么不必等于区域质心」写成可检查的命题。

记号：token 码 `z : ι → ℝ`（`ι` 有限）、池化均值 `z̄ = (1/|ι|) Σ_i z_i`；
颜色目标里区域质心 `μ̂_k`、softmax `q`、正确颜色 one-hot `y`，残差
`r = Σ_k (q_k - y_k) μ̂_k`（切向梯度只由 `r` 决定，见 dev.md 式 8.15-S20b）。

* **C1（均值对零和重分布不变）**：若 `Σ_i d_i = 0`，则 `Σ_i (z_i + d_i) = Σ_i z_i`。
  因此任何只通过 `z̄` 进入损失的目标（池化项就是这种）对「token 之间互相搬运方差」
  完全没有一阶偏好——这正是 S20b 说的「每个 token 收到同一个匀移」的代数来源。
  Lean：`mean_add_zero_sum` / `mean_functional_invariant`。
* **C2（单坐标依赖）**：只依赖第 `j` 个坐标的损失，对其它坐标的任何改动严格不变。
  这是 patch 颜色目标与池化目标的相反之处：`∂L/∂z_t^k = 0 (k ≠ j)`。
  Lean：`single_coord_invariant`。
* **C3（驻点 ⇒ 残差径向）**：若 `r` 与所有垂直于 `z` 的方向正交，则 `r = λ • z`。
  即温度 softmax 的驻点条件只要求残差落在 `z` 的射线上，**不**要求 `z` 等于
  `μ̂_c`。这是对原稿「唯一最小点 `ẑ = μ̂_c`」的正式否证边界（该命题已在 dev.md 撤回）。
  Lean：`residual_radial_of_tangent_orthogonal`。
  加强版：若再要求残差与 `z` 本身正交，则残差必须为零（退回强结论的唯一情形）。
  Lean：`residual_zero_of_radial_orthogonal`。

边界（必须一起读）：
- C1/C2 是**函数结构**命题，不是梯度公式；它们不证明优化会走向某个点，也不证明塌缩或对齐。
- C3 只给「驻点残差必须径向」这一必要条件；它**不**说明该驻点是极小、不说明唯一性、
  也不给收敛速率。真实损失里 `q` 依赖 `z`，因此 C3 的假设在真实驻点上还需先证
  `q` 的形式，本文件不覆盖这一步。
- 全部为有限维/坐标形式，不涉及 core 内部的位置混合、归一化层、优化器或 batch 统计。
-/

namespace PatchColorStationarity

open Finset

open scoped BigOperators InnerProductSpace

section mean

variable {ι : Type*} [Fintype ι]

/-- C1：零和重分布不改变 token 坐标之和（因此也不改变池化均值）。 -/
theorem mean_add_zero_sum (z d : ι → ℝ) (hd : (∑ i, d i) = 0) :
    (∑ i, (z i + d i)) = ∑ i, z i := by
  rw [Finset.sum_add_distrib, hd, add_zero]

/-- C1（函数形式）：只通过「坐标之和」进入的损失对零和重分布完全不敏感。 -/
theorem mean_functional_invariant (g : ℝ → ℝ) (z d : ι → ℝ)
    (hd : (∑ i, d i) = 0) :
    g (∑ i, (z i + d i)) = g (∑ i, z i) := by
  rw [mean_add_zero_sum z d hd]

end mean

section single

variable {ι : Type*} [DecidableEq ι]

/-- C2：只依赖第 `j` 个坐标的损失，对第 `k ≠ j` 个坐标的改动严格不变。 -/
theorem single_coord_invariant (g : ℝ → ℝ) (z : ι → ℝ) (j k : ι) (a : ℝ)
    (hkj : j ≠ k) :
    g ((fun i => if i = k then a else z i) j) = g (z j) := by
  simp [hkj]

end single

section radial

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- C3：残差与所有切向方向正交 ⇒ 残差与 `z` 共线（驻点只要求径向，不要求等于质心）。 -/
theorem residual_radial_of_tangent_orthogonal (z r : V) (hz : z ≠ 0)
    (h : ∀ v : V, ⟪v, z⟫_ℝ = 0 → ⟪r, v⟫_ℝ = 0) :
    ∃ lam : ℝ, r = lam • z := by
  have hzz_pos : 0 < ⟪z, z⟫_ℝ := real_inner_self_pos.mpr hz
  have hzz_ne : ⟪z, z⟫_ℝ ≠ 0 := ne_of_gt hzz_pos
  refine ⟨⟪r, z⟫_ℝ / ⟪z, z⟫_ℝ, ?_⟩
  set lam : ℝ := ⟪r, z⟫_ℝ / ⟪z, z⟫_ℝ with hlam
  have hvz : ⟪r - lam • z, z⟫_ℝ = 0 := by
    rw [inner_sub_left, real_inner_smul_left, hlam]
    field_simp
    ring
  have hrv : ⟪r, r - lam • z⟫_ℝ = 0 := h _ hvz
  have hzv : ⟪z, r - lam • z⟫_ℝ = 0 := by
    rw [real_inner_comm]
    exact hvz
  have hvv : ⟪r - lam • z, r - lam • z⟫_ℝ = 0 := by
    rw [inner_sub_left, hrv, real_inner_smul_left, hzv, mul_zero, sub_zero]
  have hzero : r - lam • z = 0 := inner_self_eq_zero.mp hvv
  exact sub_eq_zero.mp hzero

/-- C3（加强）：若残差同时也是径向正交的，则它必须为零 —— 这是「码沿质心方向」
这一强结论唯一成立的退化情形。 -/
theorem residual_zero_of_radial_orthogonal (z r : V) (hz : z ≠ 0)
    (horth : ⟪r, z⟫_ℝ = 0)
    (h : ∀ v : V, ⟪v, z⟫_ℝ = 0 → ⟪r, v⟫_ℝ = 0) :
    r = 0 := by
  obtain ⟨lam, hlam⟩ := residual_radial_of_tangent_orthogonal z r hz h
  have hzz : ⟪z, z⟫_ℝ ≠ 0 := ne_of_gt (real_inner_self_pos.mpr hz)
  have h1 : ⟪r, z⟫_ℝ = lam * ⟪z, z⟫_ℝ := by
    rw [hlam, real_inner_smul_left]
  rw [h1] at horth
  have hlam0 : lam = 0 := by
    rcases mul_eq_zero.mp horth with h' | h'
    · exact h'
    · exact absurd h' hzz
  rw [hlam, hlam0, zero_smul]

end radial

end PatchColorStationarity
