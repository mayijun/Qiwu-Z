import Mathlib

/-!
# 对齐目标的吸收口与余弦分母（DEV §2.2.137）

本文件形式化两个在 SSD 有效 run 之后提出的结构事实：

1. **余弦目标的分母自由度**：`cos(z, s) = α / √(α²+β²)`，其中 `α` 是沿目标
   方向的分量、`β` 是目标正交分量的范数。固定 `α>0` 时 `β` 增大使 `cos²` 严格
   下降（`cosSq_strictAnti`），`β→0` 时趋到 1（`cosSq_shrink_witness`）。因此
   「压掉与目标正交的分量」与「提高沿目标方向的分量」在损失上等价，但前者
   不需要任何新的跨模态共享内容，代价是抹掉模态私有（实例）分量。
   `sum_inner_mean_shift` 补充另一半：目标行居中时，给所有学生行加同一平移
   `m` 不改变分子 ⇒ 平移只是分母膨胀，没有内容收益。

2. **线性读出的零空间吸收**：若损失只通过读出行 `A.mulVec z` 依赖 `z`，则
   `A.mulVec m = 0` 的方向上的任何改变对损失完全不可见
   （`mulVec_nullspace_invariant`）；`p < d` 时这样的方向非零存在
   （`exists_null_direction`）。⇒ 投影头 / 低秩读出把 `p` 维之外的学生行
   自由度留给读出本身，目标无法要求这些维度对齐。

边界：只做有限维实内积与矩阵代数。**不**形式化余弦的梯度下降动力学、
SGD 是否沿该方向走、`α` 是否同时上升、MLP 头的逐点 Jacobian、训练收益，
也不形式化 InfoNCE 的常数输出上界（见 §2.2.134 `setCE_uniform_zero`）。
`exists_null_direction` 只给零空间非平凡，不给该方向在真实数据上可分。
-/

namespace ReadoutAbsorption

open scoped BigOperators InnerProductSpace

variable {ι : Type*} [Fintype ι]

section Inner

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- P1a：目标行居中（`∑ s = 0`）时，给所有学生行加同一平移 `m` 不改变余弦分子。 -/
theorem sum_inner_mean_shift (u s : ι → E) (m : E) (hs : (∑ i, s i) = 0) :
    (∑ i, ⟪(m + u i), s i⟫_ℝ) = ∑ i, ⟪(u i), s i⟫_ℝ := by
  calc (∑ i, ⟪(m + u i), s i⟫_ℝ)
      = ∑ i, (⟪m, s i⟫_ℝ + ⟪u i, s i⟫_ℝ) := by
        refine Finset.sum_congr rfl ?_
        intro i _
        rw [inner_add_left]
    _ = (∑ i, ⟪m, s i⟫_ℝ) + (∑ i, ⟪u i, s i⟫_ℝ) := Finset.sum_add_distrib
    _ = ⟪m, (∑ i, s i)⟫_ℝ + (∑ i, ⟪u i, s i⟫_ℝ) := by rw [inner_sum]
    _ = ∑ i, ⟪(u i), s i⟫_ℝ := by rw [hs, inner_zero_right, zero_add]

end Inner

/-- P1b：固定对齐分量 `α>0` 时，正交分量 `β` 增大使 `cos² = α²/(α²+β²)` 严格下降。 -/
theorem cosSq_strictAnti (α β γ : ℝ) (hα : 0 < α) (hβ : 0 ≤ β) (hβγ : β < γ) :
    α ^ 2 / (α ^ 2 + γ ^ 2) < α ^ 2 / (α ^ 2 + β ^ 2) := by
  have hpos : 0 < α ^ 2 + β ^ 2 := by positivity
  have hsq : β ^ 2 < γ ^ 2 := by nlinarith
  have hlt : α ^ 2 + β ^ 2 < α ^ 2 + γ ^ 2 := by linarith
  exact div_lt_div_of_pos_left (by positivity) hpos hlt

/-- P1b 见证：`α=β=1` 时 `cos²=1/2`；压掉正交分量后 `cos²=1`。 -/
theorem cosSq_shrink_witness :
    (1 : ℝ) ^ 2 / ((1 : ℝ) ^ 2 + 1 ^ 2) = 1 / 2 ∧
      (1 : ℝ) ^ 2 / ((1 : ℝ) ^ 2 + 0 ^ 2) = 1 := by
  norm_num

section Matrix

variable {p d : ℕ}

/-- P2a：线性读出的零空间不变性。`A.mulVec m = 0` 时，沿 `m` 的任何平移不改变读出。 -/
theorem mulVec_nullspace_invariant (A : Matrix (Fin p) (Fin d) ℝ) (m z : Fin d → ℝ)
    (hm : A.mulVec m = 0) (t : ℝ) :
    A.mulVec (z + t • m) = A.mulVec z := by
  rw [Matrix.mulVec_add, Matrix.mulVec_smul, hm, smul_zero, add_zero]

/-- P2b：`p < d` 时线性读出必有非零零空间方向；该方向的改变对损失不可见。 -/
theorem exists_null_direction (h : p < d) (A : Matrix (Fin p) (Fin d) ℝ) :
    ∃ m : Fin d → ℝ, m ≠ 0 ∧ A.mulVec m = 0 := by
  by_contra hc
  have hker : ∀ m : Fin d → ℝ, A.mulVec m = 0 → m = 0 := by
    intro m hm
    by_contra hm0
    exact hc ⟨m, hm0, hm⟩
  have hinj : Function.Injective A.mulVec := by
    intro x y hxy
    have hsub : A.mulVec (x - y) = 0 := by
      rw [Matrix.mulVec_sub, hxy, sub_self]
    have hzero : x - y = 0 := hker (x - y) hsub
    exact sub_eq_zero.mp hzero
  have hle := LinearMap.finrank_le_finrank_of_injective
    (f := Matrix.mulVecLin A) (by
      intro x y hxy
      exact hinj hxy)
  simp at hle
  omega

/-- P2c：`p = d` 的恒等读出没有零空间，任何非零改变都被读出看见。 -/
theorem identity_readout_sees_all (z : Fin d → ℝ) :
    (1 : Matrix (Fin d) (Fin d) ℝ).mulVec z = z := by
  simp

end Matrix

end ReadoutAbsorption
