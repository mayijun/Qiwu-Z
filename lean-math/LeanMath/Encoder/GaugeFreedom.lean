import Mathlib

/-!
DEV §2.2.118：模态帧的规范自由度（gauge）与「定帧」的代数条件。

G1 `separate_heads_absorb`：若两个模态各有自己的可训练线性端 W_i / W_t，则对任意
有左逆 S 的帧变换 R（S * R = 1），取 W_i = W_t * S 就让配对一致性逐位不变
⇒ 逐模态线性端可以**精确吸收**帧差，训练信号里不含定帧分量。

G2 `shared_head_fixes_gauge`（W 固定时）：若两模态共用同一个单射线性端 W，且对
所有 z 都有 W (R z) = W z，则 R = 1 ⇒ 共用端把相对旋转压成恒等。

注意两个不同的量：**共同**旋转（两模态同乘）在 M = WᵀW = cI 时不可观测
（`scalar_metric_common_rotation_invariant`）；**相对**旋转（只转一侧）对任何
冻结可逆 W 都有非零曲率，正交读出并不等于「零力」。

G2′ `trainable_shared_absorbs`：G2 的结论依赖 W **固定**。若 W 可训练，取
W' = W S（S R = 1）就逐位复现原读数 ⇒ 损失沿 R 平坦，可训练的共用端没有
定帧力。定帧力来自参考不可训练，不来自「共用」。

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

/-- G2′：**可训练**的共用端不能定帧。G2 的结论依赖 W 固定；若 W 可训练，
取 `W' = W * S`（`S * R = 1`）即让「换帧后的输入」逐位复现原读数，
故损失沿 R 方向严格平坦，训练信号里没有定帧分量。

这是 G1 在共用端上的直接实例化，也是「共用但可训练」与「共用且冻结」的分界：
定帧力来自参考**不可训练**，不来自「共用」。 -/
theorem trainable_shared_absorbs {d D : Type*} [Fintype d] [DecidableEq d] [Fintype D]
    (W : Matrix D d ℝ) (R S : Matrix d d ℝ) (hSR : S * R = 1) :
    ∃ W' : Matrix D d ℝ, ∀ z : d → ℝ, W' *ᵥ (R *ᵥ z) = W *ᵥ z :=
  separate_heads_absorb W R S hSR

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

/-- C1：标量度量（正交读出）只对**共同**旋转不变；这是不可观测的全局规范，
不能读作「相对帧零力」——相对旋转只作用一侧，冻结端对它有非零曲率。 -/
theorem scalar_metric_common_rotation_invariant {d : Type*} [Fintype d] [DecidableEq d]
    (R : Matrix d d ℝ) (hR : Rᵀ * R = 1) (c : ℝ) :
    Rᵀ * (c • (1 : Matrix d d ℝ)) * R = c • (1 : Matrix d d ℝ) := by
  rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, hR]

/-- C1 的对偶见证：非标量度量破坏**共同**旋转不变性（$RᵀMR\neq M$）。
它只说明「正交读出」是共同帧的特例，与相对帧定帧力无关。 -/
theorem nonScalarMetric_breaks_common_invariance :
    ∃ (M R : Matrix (Fin 2) (Fin 2) ℝ),
      Rᵀ * R = 1 ∧ Rᵀ * M * R ≠ M := by
  refine ⟨Matrix.diagonal ![1, 2], !![0, -1; 1, 0], ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two]
  · intro h
    have h00 := congrFun (congrFun h 0) 0
    simp [Matrix.mul_apply, Fin.sum_univ_two] at h00

/-- S1：子空间限制读出只在子空间上定帧。若 $P R P = P$，则对
$v\in\operatorname{range}P$ 有 $P(Rv)=v$；即共享子空间内的相对旋转被压成恒等，
正交补不受该损失约束。 -/
theorem projection_readout_pins_on_subspace {d : Type*} [Fintype d]
    (P R : Matrix d d ℝ) (h : P * R * P = P) (v : d → ℝ) (hv : P *ᵥ v = v) :
    P *ᵥ (R *ᵥ v) = v := by
  have h2 : (P * R * P) *ᵥ v = (P * R) *ᵥ v := by
    calc (P * R * P) *ᵥ v = (P * R) *ᵥ (P *ᵥ v) := by
          rw [← Matrix.mulVec_mulVec]
      _ = (P * R) *ᵥ v := by rw [hv]
  calc P *ᵥ (R *ᵥ v) = (P * R) *ᵥ v := by rw [Matrix.mulVec_mulVec]
    _ = (P * R * P) *ᵥ v := h2.symm
    _ = P *ᵥ v := by rw [h]
    _ = v := hv

end GaugeFreedom
