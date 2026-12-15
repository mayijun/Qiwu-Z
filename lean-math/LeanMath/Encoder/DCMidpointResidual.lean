import Mathlib

/-! # DC 成对中点残差：逐 token 共模加法的 AC 不变性与中点代数（DEV 候选）

设 `Z : Fin L → V`，`r : V`，输出 `z'_j = z_j + r`。这里 `r` 可以由本模态的
池化码经适配器产生，但对当前 token 序列的所有位置相同。以下只覆盖有限维实向量的
加法代数，不覆盖适配器学习、泛化、语义、decoder 使用、GPU 实现或训练稳定性。
-/

namespace DCMidpointResidual

open scoped BigOperators

variable {V : Type*} [AddCommGroup V] [Module ℝ V]
variable {L : ℕ} [NeZero L]

/-- 有限序列均值；与项目其他均值定义相同，除以非零的 `L`。 -/
noncomputable def meanZ (z : Fin L → V) : V :=
  (L : ℝ)⁻¹ • ∑ j, z j

/-- 每个位置减去自身均值后的 AC 分量。 -/
noncomputable def ac (z : Fin L → V) : Fin L → V :=
  fun j => z j - meanZ z

omit [NeZero L] in
theorem sum_meanZ (z : Fin L → V) : ∑ _j : Fin L, meanZ z = (L : ℝ) • meanZ z := by
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  norm_cast

theorem meanZ_add_const (z : Fin L → V) (r : V) :
    meanZ (fun j => z j + r) = meanZ z + r := by
  unfold meanZ
  rw [Finset.sum_add_distrib, smul_add]
  congr 1
  have hL : (L : ℝ) ≠ 0 := by exact_mod_cast (NeZero.ne L)
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  rw [inv_smul_eq_iff₀ hL]
  norm_cast

/-- **D1**：给所有 token 加同一个 DC 向量，AC 逐位置严格不变。 -/
theorem ac_add_const (z : Fin L → V) (r : V) :
    ac (fun j => z j + r) = ac z := by
  funext j
  simp only [ac, meanZ_add_const]
  abel

/-- **D2**：两侧各走半个差值时，理想输出都是配对中点。 -/
theorem image_plus_half_diff (i t : V) : i + (2 : ℝ)⁻¹ • (t - i) = (2 : ℝ)⁻¹ • (i + t) := by
  module

theorem text_plus_half_diff (i t : V) : t + (2 : ℝ)⁻¹ • (i - t) = (2 : ℝ)⁻¹ • (i + t) := by
  module

/-- 两个残差互为相反数；不需要 `i=t`。 -/
theorem half_diffs_neg (i t : V) :
    (2 : ℝ)⁻¹ • (i - t) = -((2 : ℝ)⁻¹ • (t - i)) := by
  module

/-- **D3**：中点一致不推出原坐标相同；当 `i≠t` 时二者不同但中点相同。
因此“中点对齐”是比恒等 Z 更弱的目标，不能写成原始 Z 已逐点相等。 -/
theorem midpoint_eq_of_ideal (i t : V) :
    i + (2 : ℝ)⁻¹ • (t - i) = t + (2 : ℝ)⁻¹ • (i - t) := by
  rw [image_plus_half_diff, text_plus_half_diff]

/-- **D4**：若两侧已经相同，半位移为零；反之半位移为零也给出 `i=t`。 -/
theorem half_diff_zero_iff (i t : V) :
    (2 : ℝ)⁻¹ • (t - i) = 0 ↔ i = t := by
  constructor
  · intro h
    have hdiff : t - i = 0 := by
      simpa using congrArg (fun x : V => (2 : ℝ) • x) h
    exact sub_eq_zero.mp hdiff |>.symm
  · intro h
    rw [h, sub_self, smul_zero]

end DCMidpointResidual
