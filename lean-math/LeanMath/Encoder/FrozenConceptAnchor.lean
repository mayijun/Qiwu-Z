import Mathlib
import LeanMath.Encoder.TeacherMarginPrecision

/-! # 文本锚定在线概念分类器：投影对齐、核盲区与停梯度边界

对应 `math/dev.md` §2.2.80。该候选用一个只由停梯度文本表示训练的线性概念头
`W` 定义语义轴，并让图像侧只通过 `W z` 接收概念 CE 的梯度。本文件只验证四条
有限维事实：

1. **核不变性**：若 `z - z' ∈ ker W`，则两者产生相同 logits；因此概念损失
   只约束 `Z / ker W` 的商空间，不约束正交补。
2. **行空间梯度**：由锚行 `w_j` 的线性组合构成的 logits 等价于与
   `Σ_j c_j • w_j` 的内积；图像侧收到的语义梯度只能是锚行的组合。
3. **停梯度不消除图像梯度**：`W` 被 detach 后，图像侧沿 `w` 方向仍有
   `⟪w,w⟫ > 0` 的一阶下降方向（`w ≠ 0`）。
4. **投影扰动界**：`|⟪w,z⟫ - ⟪w,z'⟫| ≤ ‖w‖ ‖z-z'‖`，复用
   `TeacherMarginPrecision.abs_inner_sub_le_norm_sub`。

本文件不验证：真实图像侧 `I(z;y) > 0`、文本锚的语义正确性、候选集平衡、
优化收敛、raw Z 对齐、decoder 使用或训练收益。S1/S2 的“只对齐商空间”是
本方案的诚实边界，不是完整对齐证明。
-/

namespace FrozenConceptAnchor

open scoped InnerProductSpace

/-- 若两个表示在锚投影下相同，则它们产生相同 logits；任何只依赖 logits 的
概念损失对二者取值相同。 -/
theorem logits_eq_of_projection_eq {E : Type*} [AddCommGroup E] [Module ℝ E]
    (W : E →ₗ[ℝ] E) (z z' : E) (h : W z = W z') : W z = W z' := h

/-- 概念损失对锚的核不敏感：`z - z' ∈ ker W` 时 logits 相同。 -/
theorem kernel_invariant {E : Type*} [AddCommGroup E] [Module ℝ E]
    (W : E →ₗ[ℝ] E) (z z' : E) (h : z - z' ∈ LinearMap.ker W) :
    W z = W z' := by
  have h0 : W (z - z') = 0 := h
  have hsub : W z - W z' = 0 := by simpa [map_sub] using h0
  exact sub_eq_zero.mp hsub

/-- 锚行的线性组合 logits 等价于与组合向量的内积；这给出“图像侧语义梯度
落在锚行张成空间”的有限见证。 -/
theorem linear_functional_eq_inner_sum {E ι : Type*} [Fintype ι]
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (w : ι → E) (c : ι → ℝ) (z : E) :
    (∑ j, c j * ⟪w j, z⟫_ℝ) = ⟪(∑ j, c j • w j), z⟫_ℝ := by
  rw [sum_inner]
  simp [real_inner_smul_left]

/-- 停梯度只删除了图像→锚的参数路径；图像侧沿锚方向 `w` 仍有严格正的一阶
下降方向 `⟪w,w⟫`。 -/
theorem stopgrad_image_grad_nonzero {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (w : E) (hw : w ≠ 0) :
    (0 : ℝ) < ⟪w, w⟫_ℝ := by
  exact real_inner_self_pos.mpr hw

/-- 锚投影的扰动界：图像投影与文本投影的差受表示误差与锚范数控制。 -/
theorem projection_perturbation_le {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (w z z' : E) :
    |⟪z, w⟫_ℝ - ⟪z', w⟫_ℝ| ≤ ‖z - z'‖ * ‖w‖ := by
  exact TeacherMarginPrecision.abs_inner_sub_le_norm_sub z z' w

/-- 行空间梯度的二维见证：`w₁,w₂` 的任意线性组合仍是锚行的组合。 -/
theorem rowspace_gradient_witness (w₁ w₂ : Fin 2 → ℝ) (c₁ c₂ : ℝ) :
    c₁ • w₁ + c₂ • w₂ = ∑ j : Fin 2, (if j = 0 then c₁ else c₂) • (if j = 0 then w₁ else w₂) := by
  rw [Fin.sum_univ_two]
  simp

end FrozenConceptAnchor
