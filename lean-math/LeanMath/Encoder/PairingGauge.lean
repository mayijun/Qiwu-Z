import Mathlib

/-!
DEV §2.2.119 补充：**配对目标**下的规范边界（与 `GaugeFreedom.lean` 互补）。

`GaugeFreedom.lean` 的 G1/G2/G2′/G3 处理的是「读数复现」与「锚的核方向」。本节补三条
和**配对损失**直接相关的结论：

P1 `pairing_forces_identity`：若两模态共用同一个单射线性端 $W$，且配对平方距离
$\lVert W'Rz_i-W'z_t\rVert^2$ 对所有配对逐位等于原来的 $\lVert Wz_i-Wz_t\rVert^2$，
则单侧帧变换 $R$ 只能是恒等。⇒ 配对目标（与单流读出不同）**不含**「单侧旋转可被
共用端吸收」的对称性。G2′ 的「损失沿 R 平坦」只对单流读出成立，不能套到配对损失。

P2 `injective_readout_scale_only`：若余弦目标被完全满足且 $W$ 单射，则
$Wz_i=c\,Wz_t$ 强制 $z_i=c\,z_t$；残余规范只剩**正缩放**，不含旋转。

P3 `kernel_shear_invisible`：满秩是必要的。若 $\ker W\neq0$，存在非恒等 $R$ 使
$W R=W$（沿核方向的剪切），该帧变换对共用端完全不可见；因此 $W$ 的秩决定有多少
帧方向没有任何梯度。

边界：只证有限维实矩阵代数。不涉及 InfoNCE 软目标、温度、队列、优化可达性或训练收益；
这些是必要条件刻画，不是「定帧可行」的充分条件。
-/

namespace PairingGauge

open Matrix

variable {d D : Type*}

/-- 配对平方距离（逐元素平方和；避免依赖范数实例）。 -/
def sqDist [Fintype d] (x y : d → ℝ) : ℝ := ∑ i, (x i - y i) ^ 2

@[simp] theorem sqDist_self [Fintype d] (x : d → ℝ) : sqDist x x = 0 := by
  simp [sqDist]

theorem eq_of_sqDist_eq_zero [Fintype d] {x y : d → ℝ} (h : sqDist x y = 0) :
    x = y := by
  have hterm : ∀ i, (x i - y i) ^ 2 = 0 := by
    have := (Finset.sum_eq_zero_iff_of_nonneg
      (s := Finset.univ) (f := fun i => (x i - y i) ^ 2)
      (fun i _ => sq_nonneg (x i - y i))).mp h
    simpa using this
  funext i
  have := hterm i
  have hdiff : x i - y i = 0 := by
    exact pow_eq_zero_iff (n := 2) (by norm_num) |>.mp this
  linarith

/-- P1：配对损失下，单侧旋转不能被共用单射端吸收。 -/
theorem pairing_forces_identity [Fintype d] [DecidableEq d] [Fintype D]
    (W : Matrix D d ℝ) (hW : Function.Injective (fun x : d → ℝ => W *ᵥ x))
    (W' : Matrix D d ℝ) (R : Matrix d d ℝ)
    (h : ∀ x y : d → ℝ,
      sqDist (W' *ᵥ (R *ᵥ x)) (W' *ᵥ y) = sqDist (W *ᵥ x) (W *ᵥ y)) :
    R = 1 := by
  have hx : ∀ x : d → ℝ, R *ᵥ x = x := by
    intro x
    have h0 := h x (R *ᵥ x)
    rw [sqDist_self] at h0
    have h1 : W *ᵥ x = W *ᵥ (R *ᵥ x) := eq_of_sqDist_eq_zero h0.symm
    exact (hW h1).symm
  ext i j
  have := congrFun (hx (Pi.single j 1)) i
  simpa [Matrix.mulVec, Matrix.one_apply, Pi.single_apply] using this

/-- P2：余弦目标 + 单射端 ⇒ 残余规范只剩正缩放。 -/
theorem injective_readout_scale_only [Fintype d] [Fintype D]
    (W : Matrix D d ℝ) (hW : Function.Injective (fun x : d → ℝ => W *ᵥ x))
    (zi zt : d → ℝ) (c : ℝ) (h : W *ᵥ zi = c • (W *ᵥ zt)) :
    zi = c • zt := by
  have hmul : W *ᵥ (c • zt) = c • (W *ᵥ zt) := by
    ext i
    simp [Matrix.mulVec]
  rw [← hmul] at h
  exact hW h

/-- P3：满秩必要——核方向的剪切对共用端不可见。 -/
theorem kernel_shear_invisible [Fintype d] [DecidableEq d] [Fintype D]
    (W : Matrix D d ℝ) (v : d → ℝ) (hv : W *ᵥ v = 0) (hv0 : v ≠ 0) :
    ∃ R : Matrix d d ℝ, R ≠ 1 ∧ ∀ z : d → ℝ, W *ᵥ (R *ᵥ z) = W *ᵥ z := by
  classical
  have hex : ∃ j, v j ≠ 0 := by
    by_contra h
    apply hv0
    funext j
    by_contra hj
    exact h ⟨j, hj⟩
  obtain ⟨j0, hj0⟩ := hex
  let A : Matrix d d ℝ := Matrix.of (fun i j => if j = j0 then v i / v j0 else 0)
  have mulVec_smul : ∀ (c : ℝ) (z : d → ℝ), W *ᵥ (c • z) = c • (W *ᵥ z) := by
    intro c z
    ext i
    simp [Matrix.mulVec]
  have hA : ∀ z : d → ℝ, A *ᵥ z = (z j0 / v j0) • v := by
    intro z
    ext i
    simp only [Matrix.mulVec, dotProduct]
    rw [Finset.sum_eq_single j0]
    · simp only [Pi.smul_apply, smul_eq_mul, A, Matrix.of_apply, ite_true]
      field_simp
    · intro j _ hj
      simp [A, hj]
    · intro hnot
      exact absurd (Finset.mem_univ j0) hnot
  have hAv : A *ᵥ v = v := by
    rw [hA, div_self hj0, one_smul]
  refine ⟨1 + A, ?_, ?_⟩
  · intro hR
    have h2 : (2 : ℝ) • v = v := by
      have hcalc : (1 + A) *ᵥ v = v + v := by
        rw [Matrix.add_mulVec, Matrix.one_mulVec, hAv]
      rw [hR, Matrix.one_mulVec] at hcalc
      rw [two_smul]
      exact hcalc.symm
    have h21 : (2 : ℝ) • v = (1 : ℝ) • v := by simpa using h2
    have hsub : (2 - 1 : ℝ) • v = 0 := by
      rw [sub_smul, h21, sub_self]
    have hne : (2 - 1 : ℝ) ≠ 0 := by norm_num
    exact hv0 ((smul_eq_zero.mp hsub).resolve_left hne)
  · intro z
    rw [Matrix.add_mulVec, Matrix.one_mulVec, Matrix.mulVec_add]
    have : W *ᵥ (A *ᵥ z) = 0 := by
      rw [hA, mulVec_smul, hv, smul_zero]
    rw [this, add_zero]

end PairingGauge
