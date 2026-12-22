import Mathlib

/-!
# 特征维归一化 token 均值通道 + 零和残差分解（DEV §2.2.268）

对应 `math/dev.md` §2.2.268：把每样本 token 均值通道在特征维做 LayerNorm 型归一化
（减去特征均值方向、按中心化范数归一化），再把零和残差 token 加回，得到结构化的
共同 Z 表示 `z'_i = LN_feature(mean z) + (z_i - mean z)`。

本文件只证明有限维内积空间中的确定代数性质：
- 特征均值方向投影 `centered u` 与固定单位方向 `u` 正交、对沿 `u` 的平移不变；
- 归一化均值方向 `lnDir u` 零特征均值、在非退化时单位范数、对正尺度缩放不变、
  对沿特征均值方向的平移不变；
- token 均值/零和残差分解在“把均值替换为归一化均值并保留残差”后：
  token 均值精确等于归一化均值方向，残差通道逐 token 不变。

不形式化：LayerNorm 的 `eps` 平滑版本、优化动力学、语义对齐增益、decoder/source
健康、反塌缩几何、B=1 训练收敛或跨 seed 稳健性；这些必须由后续实验门禁检验。
-/

namespace NormalizedMeanResidual

open scoped InnerProductSpace BigOperators

noncomputable section

variable {E : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 固定特征均值方向的单位向量（在 `E = ℝ^d` 中即 `1/√d · (1,...,1)`）。 -/
def centered (u x : E) : E :=
  x - (⟪u, x⟫_ℝ) • u

/-- LayerNorm 型特征归一化方向：中心化后除以范数；退化中心化为 0 时精确取 0。 -/
def lnDir (u x : E) : E :=
  if ‖centered u x‖ = 0 then 0 else (‖centered u x‖)⁻¹ • centered u x

theorem centered_inner_u_zero (u : E) (hu : ‖u‖ = 1) (x : E) :
    ⟪u, centered u x⟫_ℝ = 0 := by
  unfold centered
  rw [inner_sub_right, inner_smul_right]
  have huu : ⟪u, u⟫_ℝ = 1 := by
    rw [real_inner_self_eq_norm_sq, hu]
    norm_num
  rw [huu]
  ring

theorem centered_add_along (u : E) (hu : ‖u‖ = 1) (x : E) (t : ℝ) :
    centered u (x + t • u) = centered u x := by
  unfold centered
  have hinner : ⟪u, x + t • u⟫_ℝ = ⟪u, x⟫_ℝ + t := by
    rw [inner_add_right, inner_smul_right]
    have huu : ⟪u, u⟫_ℝ = 1 := by
      rw [real_inner_self_eq_norm_sq, hu]
      norm_num
    rw [huu]
    ring
  rw [hinner, add_smul]
  abel

theorem centered_smul (u : E) (x : E) (c : ℝ) :
    centered u (c • x) = c • centered u x := by
  unfold centered
  rw [inner_smul_right, smul_sub, smul_smul]

theorem lnDir_inner_u_zero (u : E) (hu : ‖u‖ = 1) (x : E) :
    ⟪u, lnDir u x⟫_ℝ = 0 := by
  unfold lnDir
  by_cases h : ‖centered u x‖ = 0
  · rw [if_pos h]
    simp
  · rw [if_neg h, inner_smul_right, centered_inner_u_zero u hu x]
    simp

theorem lnDir_zero_of_centered_zero (u : E) (x : E)
    (h : centered u x = 0) : lnDir u x = 0 := by
  unfold lnDir
  have hnorm : ‖centered u x‖ = 0 := by rw [h, norm_zero]
  rw [if_pos hnorm]

theorem lnDir_norm_one (u : E) (x : E) (h : centered u x ≠ 0) :
    ‖lnDir u x‖ = 1 := by
  unfold lnDir
  have hnorm : ‖centered u x‖ ≠ 0 := by
    intro hz
    exact h (norm_eq_zero.mp hz)
  rw [if_neg hnorm, norm_smul, norm_inv, norm_norm]
  have hpos : 0 < ‖centered u x‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hnorm)
  field_simp [ne_of_gt hpos]

theorem lnDir_add_along (u : E) (hu : ‖u‖ = 1) (x : E) (t : ℝ) :
    lnDir u (x + t • u) = lnDir u x := by
  unfold lnDir
  rw [centered_add_along u hu x t]

theorem lnDir_smul_pos (u : E) (x : E) {t : ℝ} (ht : 0 < t) :
    lnDir u (t • x) = lnDir u x := by
  unfold lnDir
  rw [centered_smul, norm_smul, Real.norm_eq_abs, abs_of_pos ht]
  by_cases h : ‖centered u x‖ = 0
  · rw [h, mul_zero, if_pos rfl]
    simp [h]
  · have htpos : t ≠ 0 := ne_of_gt ht
    have htn : t * ‖centered u x‖ ≠ 0 := mul_ne_zero htpos h
    rw [if_neg htn, if_neg h, smul_smul]
    have hcoef : (t * ‖centered u x‖)⁻¹ * t = (‖centered u x‖)⁻¹ := by
      field_simp [htpos, h]
    rw [hcoef]

theorem centered_of_inner_zero (u : E) (hu : ‖u‖ = 1) (x : E)
    (hx : ⟪u, x⟫_ℝ = 0) : centered u x = x := by
  unfold centered
  rw [hx, zero_smul, sub_zero]

theorem lnDir_of_inner_zero (u : E) (hu : ‖u‖ = 1) (x : E)
    (hx : ⟪u, x⟫_ℝ = 0) : lnDir u x = if ‖x‖ = 0 then 0 else ‖x‖⁻¹ • x := by
  unfold lnDir
  rw [centered_of_inner_zero u hu x hx]

/-- 非空 token 序列的均值（硬编码 `Fin n`，`n>0`）。 -/
def tokenMean {n : ℕ} (hn : 0 < n) (z : Fin n → E) : E :=
  ((n : ℝ)⁻¹) • ∑ i : Fin n, z i

def tokenResidual {n : ℕ} (hn : 0 < n) (z : Fin n → E) : Fin n → E :=
  fun i => z i - tokenMean hn z

def attachNormalizedMean {n : ℕ} (hn : 0 < n) (u : E) (z : Fin n → E) : Fin n → E :=
  fun i => lnDir u (tokenMean hn z) + tokenResidual hn z i

theorem sum_tokenResidual_zero {n : ℕ} (hn : 0 < n) (z : Fin n → E) :
    ∑ i : Fin n, tokenResidual hn z i = 0 := by
  unfold tokenResidual tokenMean
  rw [Finset.sum_sub_distrib]
  have hconst : (∑ _i : Fin n, ((n : ℝ)⁻¹) • ∑ j : Fin n, z j) =
      (n : ℝ) • (((n : ℝ)⁻¹) • ∑ j : Fin n, z j) := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    rw [Nat.cast_smul_eq_nsmul]
  rw [hconst]
  have hnpos : (n : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hn)
  have hcancel : (n : ℝ) • (((n : ℝ)⁻¹) • ∑ j : Fin n, z j) = ∑ j : Fin n, z j := by
    rw [smul_smul]
    have : (n : ℝ) * (n : ℝ)⁻¹ = 1 := mul_inv_cancel₀ hnpos
    rw [this, one_smul]
  rw [hcancel, sub_self]

theorem tokenMean_attachNormalizedMean {n : ℕ} (hn : 0 < n) (u : E) (z : Fin n → E) :
    tokenMean hn (attachNormalizedMean hn u z) = lnDir u (tokenMean hn z) := by
  change ((n : ℝ)⁻¹) • (∑ i : Fin n,
      (lnDir u (tokenMean hn z) + tokenResidual hn z i)) = lnDir u (tokenMean hn z)
  rw [Finset.sum_add_distrib]
  have hsum_sem : (∑ i : Fin n, lnDir u (tokenMean hn z)) =
      (n : ℝ) • lnDir u (tokenMean hn z) := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    rw [Nat.cast_smul_eq_nsmul]
  have hsum_res : (∑ i : Fin n, tokenResidual hn z i) = 0 := sum_tokenResidual_zero hn z
  rw [hsum_sem, hsum_res, add_zero, smul_smul]
  have hnpos : (n : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hn)
  have : (n : ℝ)⁻¹ * (n : ℝ) = 1 := inv_mul_cancel₀ hnpos
  rw [this, one_smul]

theorem tokenResidual_attachNormalizedMean {n : ℕ} (hn : 0 < n) (u : E) (z : Fin n → E) :
    tokenResidual hn (attachNormalizedMean hn u z) = tokenResidual hn z := by
  funext i
  change attachNormalizedMean hn u z i - tokenMean hn (attachNormalizedMean hn u z) =
    z i - tokenMean hn z
  rw [tokenMean_attachNormalizedMean hn u z]
  change (lnDir u (tokenMean hn z) + (z i - tokenMean hn z)) -
      lnDir u (tokenMean hn z) = z i - tokenMean hn z
  rw [add_sub_cancel_left]

theorem tokenMean_attach_normalized_bound {n : ℕ} (hn : 0 < n) (u : E) (_hu : ‖u‖ = 1)
    (z : Fin n → E) :
    ‖tokenMean hn (attachNormalizedMean hn u z)‖ = 1 ∨
      tokenMean hn (attachNormalizedMean hn u z) = 0 := by
  rw [tokenMean_attachNormalizedMean hn u z]
  by_cases h : centered u (tokenMean hn z) = 0
  · right
    exact lnDir_zero_of_centered_zero u (tokenMean hn z) h
  · left
    exact lnDir_norm_one u (tokenMean hn z) h

end

end NormalizedMeanResidual
