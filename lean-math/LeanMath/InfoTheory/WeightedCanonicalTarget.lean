import Mathlib

/-!
# 加权典型坐标对齐（WC-RTA）：按教师 CCA 相关性分级加权（DEV §2.2.259）

对应 `math/dev.md` §2.2.259。C789 显示 teacher private residual 含可接地的
P0/P1 成分；C790 在 C783 最小对上显示按 canonical 相关性 `rho` / `rho^2`
软加权可在保留 P0/P1 margin 的同时压低 P2/P3，而硬 top-k 与单纯加宽 top-k
均不满足预注册 `graded_win`。本节形式化加权 canonical 目标的核心代数：

`L_WC(w, A, z, g) = 1/2 * Σ_j w_j * (A (z - g))_j^2`，

其中 `A : E →ₗ[ℝ] (Fin r → ℝ)` 是固定的教师 canonical 坐标线性映射，
`w_j ≥ 0` 是固定的非负权重（例如 `rho_j^2`）。

本文件证明：
- `wSq_nonneg` / `wcLoss_nonneg`：非负权重下损失非负；
- `wSq_eq_zero_iff` / `wcLoss_eq_zero_iff`：零点集逐坐标刻画；
- `wcLoss_invariant_kernel`：`A δ = 0` 的 private 方向不改变损失；
- `wcLoss_invariant_zero_weight`：权重为 0 的 canonical 坐标不受约束；
- `wSq_le_sum_sq_of_le_one`：权重不超过 1 时加权范数不超过无权范数；
- `wcLoss_scale`：联合缩放 `z, g` 时损失按 `c^2` 缩放。
-/

namespace WeightedCanonicalTarget

open scoped BigOperators

variable {r : ℕ}

/-- 加权平方范数 `Σ_j w_j y_j²`。 -/
def wSq (w y : Fin r → ℝ) : ℝ :=
  ∑ j, w j * (y j) ^ 2

lemma wSq_nonneg {w y : Fin r → ℝ} (hw : ∀ j, 0 ≤ w j) : 0 ≤ wSq w y := by
  unfold wSq
  exact Finset.sum_nonneg fun j _ => mul_nonneg (hw j) (sq_nonneg _)

lemma wSq_eq_zero_iff {w y : Fin r → ℝ} (hw : ∀ j, 0 ≤ w j) :
    wSq w y = 0 ↔ ∀ j, w j = 0 ∨ y j = 0 := by
  unfold wSq
  rw [Finset.sum_eq_zero_iff_of_nonneg]
  · constructor
    · intro h j
      have hj := h j (Finset.mem_univ j)
      rcases mul_eq_zero.mp hj with hwj | hyj
      · exact Or.inl hwj
      · exact Or.inr (sq_eq_zero_iff.mp hyj)
    · intro h j _
      rcases h j with hwj | hyj
      · simp [hwj]
      · simp [hyj]
  · intro j _
    exact mul_nonneg (hw j) (sq_nonneg _)

lemma wSq_update_zero_weight {w y : Fin r → ℝ} (j : Fin r) (hwj : w j = 0) (t : ℝ) :
    wSq w (Function.update y j t) = wSq w y := by
  unfold wSq
  apply Finset.sum_congr rfl
  intro k _
  by_cases hkj : k = j
  · subst hkj
    simp [hwj]
  · simp [Function.update, hkj]

lemma wSq_le_sum_sq_of_le_one {w y : Fin r → ℝ} (hw1 : ∀ j, w j ≤ 1) :
    wSq w y ≤ ∑ j, (y j) ^ 2 := by
  unfold wSq
  apply Finset.sum_le_sum
  intro j _
  exact mul_le_of_le_one_left (sq_nonneg _) (hw1 j)

lemma wSq_smul (w : Fin r → ℝ) (c : ℝ) (y : Fin r → ℝ) :
    wSq w (c • y) = c ^ 2 * wSq w y := by
  unfold wSq
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  simp [Pi.smul_apply, mul_pow]
  ring

section LinearMap

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- 加权 canonical 对齐损失：`1/2 Σ_j w_j (A (z-g))_j²`。 -/
noncomputable def wcLoss (w : Fin r → ℝ) (A : E →ₗ[ℝ] (Fin r → ℝ)) (z g : E) : ℝ :=
  (1 / 2) * wSq w (A (z - g))

lemma wcLoss_nonneg {w : Fin r → ℝ} (hw : ∀ j, 0 ≤ w j)
    (A : E →ₗ[ℝ] (Fin r → ℝ)) (z g : E) : 0 ≤ wcLoss w A z g := by
  unfold wcLoss
  exact mul_nonneg (by norm_num) (wSq_nonneg hw)

lemma wcLoss_eq_zero_iff {w : Fin r → ℝ} (hw : ∀ j, 0 ≤ w j)
    (A : E →ₗ[ℝ] (Fin r → ℝ)) (z g : E) :
    wcLoss w A z g = 0 ↔ ∀ j, w j = 0 ∨ (A (z - g)) j = 0 := by
  unfold wcLoss
  have hhalf : (1 / 2 : ℝ) ≠ 0 := by norm_num
  rw [mul_eq_zero]
  simp only [hhalf, false_or]
  exact wSq_eq_zero_iff hw

lemma wcLoss_invariant_kernel {w : Fin r → ℝ} (A : E →ₗ[ℝ] (Fin r → ℝ))
    {z g δ : E} (hδ : A δ = 0) :
    wcLoss w A (z + δ) g = wcLoss w A z g := by
  unfold wcLoss
  have h : A (z + δ - g) = A (z - g) := by
    rw [map_sub, map_add, hδ]
    simp
  rw [h]

lemma wcLoss_invariant_zero_weight_coord {w : Fin r → ℝ} (A : E →ₗ[ℝ] (Fin r → ℝ))
    {z g δ : E} (j : Fin r) (hwj : w j = 0)
    (hsupp : ∀ k, k ≠ j → (A (z + δ - g)) k = (A (z - g)) k) :
    wcLoss w A (z + δ) g = wcLoss w A z g := by
  unfold wcLoss
  have h : wSq w (A (z + δ - g)) = wSq w (A (z - g)) := by
    unfold wSq
    apply Finset.sum_congr rfl
    intro k _
    by_cases hkj : k = j
    · subst hkj
      simp [hwj]
    · rw [hsupp k hkj]
  rw [h]

lemma wSq_scale_weights (w y : Fin r → ℝ) (c : ℝ) :
    wSq (fun j => c * w j) y = c * wSq w y := by
  unfold wSq
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  ring

lemma wSq_normalize_weights (w y : Fin r → ℝ) (hsum : (∑ j, w j) ≠ 0) :
    wSq (fun j => w j / (∑ k, w k)) y = wSq w y / (∑ k, w k) := by
  have h : (fun j => w j / (∑ k, w k)) =
      fun j => (1 / (∑ k, w k)) * w j := by
    funext j
    ring
  rw [h, wSq_scale_weights]
  field_simp [hsum]

lemma wcLoss_scale (w : Fin r → ℝ) (A : E →ₗ[ℝ] (Fin r → ℝ)) (c : ℝ) (z g : E) :
    wcLoss w A (c • z) (c • g) = c ^ 2 * wcLoss w A z g := by
  unfold wcLoss
  have h : A (c • z - c • g) = c • A (z - g) := by
    rw [← smul_sub, map_smul]
  rw [h, wSq_smul]
  ring

end LinearMap

end WeightedCanonicalTarget
