import Mathlib

/-! # 双侧冻结教师几何：池化对齐的扰动证书（DEV §3.19.8 / C401）

C401 用同一个冻结正交读出 `W`（`WᵀW = I`）把图像与文本两侧的 Z 同时回归到
冻结 SigLIP 的 token 特征与 pooled 对比嵌入。`W` 是线性等距，因此学生侧的
跨模态内积等于 `⟨Wz_I, Wz_T⟩`；只要两侧回归残差小，学生内积就接近教师内积。

本文件证明两条有限命题：

1. **内积扰动界**：`|⟨a',b'⟩ − ⟨a,b⟩| ≤ εa‖b'‖ + εb‖a‖`（`inner_perturb_bound`）；
   单位范数版本 `≤ εa(1+εb) + εb`（`unit_inner_perturb_bound`）。
2. **两候选排序稳定**：教师分数领先 `2ε`、学生分数逐项误差 `≤ε` 时排序不变
   （`ranking_stable_two`）。

**未覆盖**：`W` 的正交性由构造保证（`Encoder/IsometricProjection`）；本文件不证
回归可达性、优化动力学、逐 token 对应、语义容量或训练收益。
-/

open scoped InnerProductSpace

namespace PooledTeacherTransfer

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 内积的扰动界：两个向量的误差分别由 `εa`、`εb` 控制。 -/
theorem inner_perturb_bound (a a' b b' : E) (εa εb : ℝ)
    (ha : ‖a' - a‖ ≤ εa) (hb : ‖b' - b‖ ≤ εb) :
    |⟪a', b'⟫_ℝ - ⟪a, b⟫_ℝ| ≤ εa * ‖b'‖ + εb * ‖a‖ := by
  have h : ⟪a', b'⟫_ℝ - ⟪a, b⟫_ℝ
      = ⟪a' - a, b'⟫_ℝ + ⟪a, b' - b⟫_ℝ := by
    rw [inner_sub_left, inner_sub_right]
    ring
  rw [h]
  calc |⟪a' - a, b'⟫_ℝ + ⟪a, b' - b⟫_ℝ|
      ≤ |⟪a' - a, b'⟫_ℝ| + |⟪a, b' - b⟫_ℝ| := abs_add_le _ _
    _ ≤ ‖a' - a‖ * ‖b'‖ + ‖a‖ * ‖b' - b‖ := by
        exact add_le_add (abs_real_inner_le_norm _ _)
          (abs_real_inner_le_norm _ _)
    _ ≤ εa * ‖b'‖ + ‖a‖ * εb := by
        exact add_le_add
          (mul_le_mul_of_nonneg_right ha (norm_nonneg _))
          (mul_le_mul_of_nonneg_left hb (norm_nonneg _))
    _ = εa * ‖b'‖ + εb * ‖a‖ := by ring

/-- 单位范数版本：`|⟨a',b'⟩ − ⟨a,b⟩| ≤ εa(1+εb) + εb`。 -/
theorem unit_inner_perturb_bound (a a' b b' : E) (εa εb : ℝ)
    (ha : ‖a‖ = 1) (hb : ‖b‖ = 1)
    (hεa : 0 ≤ εa) (hεb : 0 ≤ εb)
    (hda : ‖a' - a‖ ≤ εa) (hdb : ‖b' - b‖ ≤ εb) :
    |⟪a', b'⟫_ℝ - ⟪a, b⟫_ℝ| ≤ εa * (1 + εb) + εb := by
  have h1 := inner_perturb_bound a a' b b' εa εb hda hdb
  have hbn : ‖b'‖ ≤ 1 + εb := by
    calc ‖b'‖ = ‖b + (b' - b)‖ := by rw [show b + (b' - b) = b' by abel]
      _ ≤ ‖b‖ + ‖b' - b‖ := norm_add_le _ _
      _ ≤ 1 + εb := by rw [hb]; linarith
  have hb'nonneg : 0 ≤ ‖b'‖ := norm_nonneg _
  nlinarith

/-- 两候选排序稳定：教师领先 `2ε`，学生分数误差 `≤ε`，则学生排序不变。 -/
theorem ranking_stable_two (s₁ s₂ t₁ t₂ ε : ℝ)
    (hgap : t₂ + 2 * ε < t₁)
    (h₁ : |s₁ - t₁| ≤ ε) (h₂ : |s₂ - t₂| ≤ ε) :
    s₂ < s₁ := by
  have h1 : t₁ - ε ≤ s₁ := by
    have := (abs_le.mp h₁).1
    linarith
  have h2 : s₂ ≤ t₂ + ε := by
    have := (abs_le.mp h₂).2
    linarith
  linarith

end PooledTeacherTransfer
