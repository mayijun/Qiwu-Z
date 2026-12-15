import Mathlib
import LeanMath.Encoder.IsometricProjection

/-! # 冻结稠密目标的跨模态生成：源无关地板、源必要性差与等距传递（DEV §3.19.7）

对应臂 A：冻结 SigLIP 逐 patch 特征 `f` 与冻结正交读出 `W`（`WᵀW = I`），
只让文本源 `S` 经 reader 生成目标场 `Ĝ`，损失 `L = ‖W Ĝ − f‖²`。

本文件证明三组有限命题：

1. **源无关地板（G1）**：若 `Ĝ` 与源无关（常数场 `g`），两点损失有
   `‖g − f₁‖² + ‖g − f₂‖² = 2‖g − m‖² + ‖f₁ − f₂‖²/2`，
   故 `L ≥ ‖f₁ − f₂‖²/4 > 0`。这正是 C382 的零解在冻结目标下被排除的代数原因。
2. **源必要性差（G4）**：`sourceGap` 在常数生成器上恒为 0；在"各自源都精确"的
   两点见证上等于 `2‖f_own − f_donor‖² > 0`。因此 `Δ > 0` 是读出层使用源的
   必要非充分证书（非语义线索仍可能通过）。
3. **等距传递（G3）**：线性等距 `W` 保持内积与余弦，故检索分数在 `W` 下逐位不变；
   单位向量上 `⟪a,b⟫ = 1 − ‖a−b‖²/2`，特征 MSE 与余弦误差是同一件事。

**未覆盖**：`util_opt` 的通用投影最优值已由 [`Encoder/FixedReadoutDistill.lean`]
的 `fixed_readout_identity` / `fixed_readout_minimizer` 证过，本文件不重复；
reader 的非等距部分、逐行 MLP 突破秩界、优化动力学、`B=1` 梯度、训练收益与
语义对齐均不在证明范围。
-/

open scoped BigOperators
open scoped InnerProductSpace

set_option linter.unusedSectionVars false

namespace FrozenFeatureTarget

variable {E F : Type*}
variable [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-! ## 1. 源无关地板（G1） -/

/-- 两点源无关地板的精确分解：`g` 到两个目标的残差平方和
= `2` 倍到中点的偏置² + 两目标间距²的一半。 -/
theorem const_gen_floor_two (f₁ f₂ g : E) :
    ‖g - f₁‖ ^ 2 + ‖g - f₂‖ ^ 2
      = 2 * ‖g - (1 / 2 : ℝ) • (f₁ + f₂)‖ ^ 2 + ‖f₁ - f₂‖ ^ 2 / 2 := by
  have h := parallelogram_law_with_norm (𝕜 := ℝ)
    (g - (1 / 2 : ℝ) • (f₁ + f₂)) ((1 / 2 : ℝ) • (f₁ - f₂))
  have h₁ : g - (1 / 2 : ℝ) • (f₁ + f₂) + (1 / 2 : ℝ) • (f₁ - f₂) = g - f₂ := by
    simp only [smul_add, smul_sub]
    module
  have h₂ : g - (1 / 2 : ℝ) • (f₁ + f₂) - (1 / 2 : ℝ) • (f₁ - f₂) = g - f₁ := by
    simp only [smul_add, smul_sub]
    module
  have h₃ : ‖(1 / 2 : ℝ) • (f₁ - f₂)‖ ^ 2 = ‖f₁ - f₂‖ ^ 2 / 4 := by
    rw [norm_smul]
    norm_num
    ring
  rw [h₁, h₂, h₃] at h
  linarith

/-- 源无关生成器的损失下界：两点目标不同时严格为正，故"不看源"的零解不存在。 -/
theorem const_gen_floor_two_ge (f₁ f₂ g : E) :
    ‖f₁ - f₂‖ ^ 2 / 2 ≤ ‖g - f₁‖ ^ 2 + ‖g - f₂‖ ^ 2 := by
  rw [const_gen_floor_two]
  nlinarith [sq_nonneg ‖g - (1 / 2 : ℝ) • (f₁ + f₂)‖]

/-! ## 2. 源必要性差（G4） -/

/-- 两点源必要性差：donor 配对损失减 own 配对损失。 -/
noncomputable def sourceGap (gOwn gDonor fOwn fDonor : E) : ℝ :=
  (‖gDonor - fOwn‖ ^ 2 + ‖gOwn - fDonor‖ ^ 2)
    - (‖gOwn - fOwn‖ ^ 2 + ‖gDonor - fDonor‖ ^ 2)

/-- 生成器与源无关时，own / donor 两臂相同，故 Δ = 0。 -/
theorem sourceGap_zero_of_const (g fOwn fDonor : E) :
    sourceGap g g fOwn fDonor = 0 := by
  unfold sourceGap
  ring

/-- 各自源都精确时的 Δ 闭式：`2‖f_own − f_donor‖²`。 -/
theorem sourceGap_perfect_eq (fOwn fDonor : E) :
    sourceGap fOwn fDonor fOwn fDonor = 2 * ‖fOwn - fDonor‖ ^ 2 := by
  unfold sourceGap
  rw [norm_sub_rev fDonor fOwn]
  simp
  ring

/-- 两点目标不同时，完美配对模型的 Δ 严格为正：Δ 是源使用的必要证书。 -/
theorem sourceGap_perfect_pos {fOwn fDonor : E} (h : fOwn ≠ fDonor) :
    0 < sourceGap fOwn fDonor fOwn fDonor := by
  rw [sourceGap_perfect_eq]
  have hne : fDonor - fOwn ≠ 0 := sub_ne_zero.mpr (Ne.symm h)
  have hpos : 0 < ‖fOwn - fDonor‖ := norm_pos_iff.mpr (sub_ne_zero.mpr h)
  nlinarith [sq_pos_of_pos hpos]

/-! ## 3. 等距传递与余弦–残差恒等式（G3） -/

/-- 线性等距保持内积：检索分数在冻结正交读出下逐位不变。 -/
theorem isometry_inner_eq (W : E →ₗᵢ[ℝ] F) (a b : E) :
    ⟪W a, W b⟫_ℝ = ⟪a, b⟫_ℝ :=
  IsometricProjection.inner_map_map W a b

/-- 线性等距保持余弦（含范数归一）。 -/
theorem isometry_cos_eq (W : E →ₗᵢ[ℝ] F) (a b : E) :
    ⟪W a, W b⟫_ℝ / (‖W a‖ * ‖W b‖) = ⟪a, b⟫_ℝ / (‖a‖ * ‖b‖) := by
  rw [isometry_inner_eq W a b, W.norm_map, W.norm_map]

/-- 单位向量的余弦–残差恒等式：`cos = 1 − ‖a − b‖² / 2`。 -/
theorem unit_inner_eq_one_sub_sq_div_two (a b : E) (ha : ‖a‖ = 1) (hb : ‖b‖ = 1) :
    ⟪a, b⟫_ℝ = 1 - ‖a - b‖ ^ 2 / 2 := by
  have h := norm_sub_sq_real a b
  rw [ha, hb] at h
  linarith

end FrozenFeatureTarget
