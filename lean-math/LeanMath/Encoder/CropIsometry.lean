import Mathlib

/-!
DEV §2.2.126：crop 诱导的选择算子与「等变即局部性」的边界。

记号：有限 patch 网格上的 token 空间取为 `n → ℝ`（逐 token 标量；张量版由
`S ⊗ I_d` 逐分量给出，本节不重复形式化）。选择矩阵 `selMat e` 的第 `i` 行在第
`e i` 列取 1，其余为 0，即「只保留子网格、删掉其余位置」。

E1 `selMat_mul_transpose`：`S * Sᵀ = 1`（`e` 单射）⇒ `S` 的部分等距初始投影是
`Sᵀ * S`，等价地 `S` 的非零奇异值全为 1。
E1b `selMat_transpose_mul_idem` / `selMat_transpose_mul_symm`：`Sᵀ * S` 幂等且自伴
⇒ 它是正交投影，即遮蔽式 `ϱ` 的正交性来源。
E2 `selMat_comp`：`S_f * S_g = S_{g ∘ f}`，即 `{S_G'}` 对子网格包含关系构成逆变
函子；crop 不可逆，故只有半群/范畴结构。
E3 `selMat_norm_sq_le`：`‖S u‖² ≤ ‖u‖²`，等号要求支撑落在子网格内 ⇒ crop 等变
只做删除、不创造能量，因此**不能当反塌缩机制**。
E4 `patchwise_equiv`：逐 patch 编码器的输出恰好等于选择算子作用于逐 patch 特征
⇒ 在该类编码器上等变恒成立、`L_eq ≡ 0`、不提供梯度；等变损失的全部内容只能来自
跨 patch 依赖。
E7 `upsample_not_isometry`：复制上采样把范数平方放大 2 倍 ⇒ crop + resize 的复合
不是部分等距，必须用不 resize 的整数 patch crop。

边界：本节只形式化有限维实矩阵代数与范数不等式。`E` 是否**近似**等变是经验问题，
不由这些命题推出；E5 的一阶泄漏公式、E8 的误差支撑尺度、E9 的容量与相对误差口径
不在此形式化。也不涉及优化动力学、训练收益、跨模态对齐或 instance 身份。
-/

namespace CropIsometry

open Matrix

variable {m n : Type*} [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- 选择矩阵：第 `i` 行只保留第 `e i` 列。 -/
def selMat (e : m → n) : Matrix m n ℝ := fun i j => if e i = j then 1 else 0

/-- E1：`S * Sᵀ = 1`（`e` 单射）。 -/
theorem selMat_mul_transpose (e : m → n) (he : Function.Injective e) :
    selMat e * (selMat e)ᵀ = 1 := by
  ext i k
  rw [Matrix.mul_apply, Matrix.one_apply]
  have hterm : ∀ j, (selMat e) i j * (selMat e)ᵀ j k
      = if e i = j then (if e k = e i then 1 else 0) else 0 := by
    intro j
    by_cases h1 : e i = j
    · rw [← h1]
      simp [selMat, Matrix.transpose_apply]
    · simp [selMat, Matrix.transpose_apply, h1]
  simp only [hterm]
  rw [Finset.sum_ite_eq]
  simp only [Finset.mem_univ, ite_true]
  by_cases hik : i = k
  · subst hik; simp
  · have h2 : e k ≠ e i := fun hh => hik (he hh).symm
    simp [h2, hik]

/-- E1b：`Sᵀ * S` 幂等。 -/
theorem selMat_transpose_mul_idem (e : m → n) (he : Function.Injective e) :
    ((selMat e)ᵀ * selMat e) * ((selMat e)ᵀ * selMat e) = (selMat e)ᵀ * selMat e := by
  calc ((selMat e)ᵀ * selMat e) * ((selMat e)ᵀ * selMat e)
      = (selMat e)ᵀ * (selMat e * ((selMat e)ᵀ * selMat e)) := Matrix.mul_assoc _ _ _
    _ = (selMat e)ᵀ * ((selMat e * (selMat e)ᵀ) * selMat e) := by
          rw [Matrix.mul_assoc (selMat e) ((selMat e)ᵀ) (selMat e)]
    _ = (selMat e)ᵀ * ((1 : Matrix m m ℝ) * selMat e) := by
          rw [selMat_mul_transpose e he]
    _ = (selMat e)ᵀ * selMat e := by rw [Matrix.one_mul]

/-- E1b：`Sᵀ * S` 自伴。 -/
theorem selMat_transpose_mul_symm (e : m → n) :
    ((selMat e)ᵀ * selMat e)ᵀ = (selMat e)ᵀ * selMat e := by
  rw [Matrix.transpose_mul, Matrix.transpose_transpose]

/-- E2：复合律 `S_f * S_g = S_{g ∘ f}`（`g ∘ f` 即「先裁大窗口再裁小窗口」）。 -/
theorem selMat_comp {p : Type*} [Fintype p] [DecidableEq p]
    (f : p → m) (g : m → n) :
    selMat f * selMat g = selMat (g ∘ f) := by
  ext i j
  rw [Matrix.mul_apply]
  simp only [selMat]
  rw [Finset.sum_eq_single (f i)]
  · simp
  · intro k _ hk
    simp [show f i ≠ k from fun h => hk h.symm]
  · intro h
    exact absurd (Finset.mem_univ _) h

/-- 选择算子作用于向量：`S u = u ∘ e`。 -/
theorem selMat_mulVec (e : m → n) (u : n → ℝ) :
    (selMat e).mulVec u = fun i => u (e i) := by
  ext i
  rw [Matrix.mulVec, dotProduct]
  rw [Finset.sum_eq_single (e i)]
  · simp [selMat]
  · intro j _ hj
    simp [selMat, show e i ≠ j from fun h => hj h.symm]
  · intro h
    exact absurd (Finset.mem_univ _) h

/-- E4：逐 patch 编码器的输出等于 `ρ` 作用于逐 patch 特征 ⇒ 等变恒成立。 -/
theorem patchwise_equiv (e : m → n) (f : ℝ → ℝ) (u : n → ℝ) :
    (fun i => f (u (e i))) = (selMat e).mulVec (fun j => f (u j)) := by
  rw [selMat_mulVec]

/-- E3：`‖S u‖² ≤ ‖u‖²`（`e` 单射）；crop 只删除能量。 -/
theorem selMat_norm_sq_le (e : m → n) (he : Function.Injective e) (u : n → ℝ) :
    ∑ i, (u (e i)) ^ 2 ≤ ∑ j, u j ^ 2 := by
  have hsub : (Finset.univ.image e) ⊆ (Finset.univ : Finset n) :=
    Finset.subset_univ _
  have himg : ∑ i, (u (e i)) ^ 2 = ∑ j ∈ Finset.univ.image e, u j ^ 2 := by
    rw [Finset.sum_image]
    intro a _ b _ hab
    exact he hab
  rw [himg]
  exact Finset.sum_le_sum_of_subset_of_nonneg hsub (fun j _ _ => sq_nonneg (u j))

/-- E7：复制上采样把范数平方放大 2 倍，故不是等距（crop + resize 的复合失去部分等距性质）。 -/
theorem upsample_not_isometry (v : Fin 1 → ℝ) (hv : v 0 ≠ 0) :
    ∑ _i : Fin 2, (v 0) ^ 2 ≠ ∑ j : Fin 1, v j ^ 2 := by
  simp [Fin.sum_univ_two, Fin.sum_univ_one]
  intro h
  have h2 : v 0 ^ 2 = 0 := by linarith
  exact hv (sq_eq_zero_iff.mp h2)

end CropIsometry
