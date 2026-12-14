import Mathlib

/-!
DEV §2.2.118：模态帧的规范自由度（gauge）与「定帧」的代数条件。

G1 `separate_heads_absorb`：若两个模态各有自己的可训练线性端 W_i / W_t，则对任意
有左逆 S 的帧变换 R（S * R = 1），取 W_i = W_t * S 就让配对一致性逐位不变
⇒ 逐模态线性端可以**精确吸收**帧差，训练信号里不含定帧分量。

G2 `shared_head_fixes_gauge`：若两模态共用同一个单射线性端 W，且对所有 z 都有
W (R z) = W z，则 R = 1 ⇒ 共用端把相对旋转压成恒等，规范自由度被消除。

G3 `anchor_blind_direction`：冻结锚对核方向完全不可见：W v = 0 ⇒ 把 v 加到特征上
不改变任何锚 logits。因此锚只定住其行空间，核方向的帧分量不受约束。

边界：只形式化有限维实矩阵代数（必要条件刻画）。不涉及 InfoNCE 的软目标、
优化动力学、收敛性、温度、真实特征或任何实验结论；「共用端能定帧」是代数
必要条件的描述，不是训练可达性或容量无损的证明。
-/

namespace GaugeFreedom

open Matrix

/-- G1：逐模态线性端可以精确吸收任意（有左逆的）帧变换 R。 -/
theorem separate_heads_absorb {d D : Type*} [Fintype d] [DecidableEq d] [Fintype D]
    (Wt : Matrix D d ℝ) (R S : Matrix d d ℝ) (hSR : S * R = 1) :
    ∃ Wi : Matrix D d ℝ, ∀ z : d → ℝ, Wi *ᵥ (R *ᵥ z) = Wt *ᵥ z := by
  refine ⟨Wt * S, fun z => ?_⟩
  have hstep : (Wt * S) *ᵥ (R *ᵥ z) = ((Wt * S) * R) *ᵥ z := by
    rw [Matrix.mulVec_mulVec]
  rw [hstep, Matrix.mul_assoc, hSR, Matrix.mul_one]

/-- G2：共用单射线性端 + 「帧变换后逐点读数不变」⇒ 帧变换是恒等。 -/
theorem shared_head_fixes_gauge {d D : Type*} [Fintype d] [DecidableEq d] [Fintype D]
    (W : Matrix D d ℝ) (hW : ∀ x y : d → ℝ, W *ᵥ x = W *ᵥ y → x = y)
    (R : Matrix d d ℝ) (hR : ∀ z : d → ℝ, W *ᵥ (R *ᵥ z) = W *ᵥ z) : R = 1 := by
  have hz : ∀ z : d → ℝ, R *ᵥ z = z := fun z => hW _ _ (hR z)
  ext i j
  have h := congrFun (hz (Pi.single j 1)) i
  simpa [Matrix.mulVec, Matrix.one_apply, Pi.single_apply] using h

/-- G3：锚对核方向不可见（把核向量加到特征上不改变锚 logits）。 -/
theorem anchor_blind_direction {d D : Type*} [Fintype d] [Fintype D]
    (W : Matrix D d ℝ) (v z : d → ℝ) (hv : W *ᵥ v = 0) :
    W *ᵥ (z + v) = W *ᵥ z := by
  rw [Matrix.mulVec_add, hv, add_zero]

/-- G3 推论：两个只差一个核向量的帧在锚读数上完全等价。 -/
theorem anchor_kernel_equivalence {d D : Type*} [Fintype d] [Fintype D]
    (W : Matrix D d ℝ) (v z z' : d → ℝ) (hv : W *ᵥ v = 0) (hz : z' = z + v) :
    W *ᵥ z' = W *ᵥ z := by
  subst hz
  exact anchor_blind_direction W v z hv

end GaugeFreedom
