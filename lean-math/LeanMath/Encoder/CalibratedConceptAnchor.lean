import Mathlib

/-! # 校准概念锚：线性分数、零空间与尺度边界（DEV §2.2.118）

设 `z : E` 为 pooled image Z，`M : E →L[ℝ] F` 为冻结的跨模态线性映射，
`A : F →L[ℝ] G` 为冻结文本词探针/词锚。校准分数为 `s(z) = A (M z)`。
有限标签 CE 只依赖这些分数（以及固定金标），因此零空间方向在**未归一化
线性分数**上严格不可见。

生产 `shared_concept_loss` 还会分别对 z 与每行锚做 L2 归一化。故严格地说，
`δ ∈ ker (A ∘ M)` 只保证 `A (M (z+δ)) = A (M z)`；cosine 分数不变还需要
`‖z+δ‖ = ‖z‖`（等价于 `2⟪z,δ⟫ + ‖δ‖² = 0`）。单纯 `δ ⟂ z` 且 `δ≠0`
会增大范数，反而改变温度。本文件不证明词 AP 提升、实例对齐、语义完备、
收敛、泛化或反塌缩。
-/

namespace CalibratedConceptAnchor

open scoped InnerProductSpace

variable {E F G : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]
  [NormedAddCommGroup G] [InnerProductSpace ℝ G]

/-- 复合读出的线性分数。 -/
theorem composed_score_add_null
    (M : E →L[ℝ] F) (A : F →L[ℝ] G) {z δ : E}
    (hδ : M δ = 0) : A (M (z + δ)) = A (M z) := by
  simp only [map_add, hδ, add_zero, map_add, add_zero]

/-- 同一事实的减法形式：零空间位移不改变复合线性读出。 -/
theorem composed_score_sub_null
    (M : E →L[ℝ] F) (A : F →L[ℝ] G) {z δ : E}
    (hδ : M δ = 0) : A (M (z - δ)) = A (M z) := by
  simp only [map_sub, hδ, sub_zero, map_sub, sub_zero]

/-- 若整个复合算子为零，则所有 z 的词分数相同；这是“校准锚完全无信息”
的充分条件，不意味着每个非零 V 都有判别力。 -/
theorem zero_composition_constant
    (M : E →L[ℝ] F) (A : F →L[ℝ] G) (h : A.comp M = 0)
    (z : E) : A (M z) = 0 := by
  have hz := congrArg (fun T : E →L[ℝ] G => T z) h
  simpa using hz

/-- 范数平方展开；不假设位移为零或正交。 -/
theorem norm_add_sq_expand {z δ : E} :
    ‖z + δ‖ ^ 2 = ‖z‖ ^ 2 + 2 * ⟪z, δ⟫_ℝ + ‖δ‖ ^ 2 := by
  rw [norm_add_sq_real]

/-- 等范数条件：它是归一化分数不因分母改变的充分必要条件（内积实空间）。 -/
theorem norm_add_eq_iff {z δ : E} :
    ‖z + δ‖ = ‖z‖ ↔ 2 * ⟪z, δ⟫_ℝ + ‖δ‖ ^ 2 = 0 := by
  constructor
  · intro h
    have hsq := norm_add_sq_expand (z := z) (δ := δ)
    rw [h] at hsq
    nlinarith
  · intro h
    have hsq := norm_add_sq_expand (z := z) (δ := δ)
    have hnorm : ‖z + δ‖ ^ 2 = ‖z‖ ^ 2 := by nlinarith
    nlinarith [norm_nonneg (z + δ), norm_nonneg z]

end CalibratedConceptAnchor
