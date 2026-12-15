import Mathlib

/-!
DEV §2.2.125：源必要生成的信息论判据，以及交替定帧的代数条件。

背景：本仓库所有"直接从 Z 做对比 / margin / MSE / 关系"的跨模态目标都只移动读出接口，
不把实例身份写进 Z（C198/C204/C391 等）。本文件把"为什么"形式化为可判定命题：

N1 `mutualInfo_nonneg`：有限联合分布上互信息非负（Gibbs 不等式）。
N2 `excess_risk_eq_mutualInfo`：源无关预测器相对真条件预测器的超额风险**恰好等于**
   \(I(T;S)\)（nats）。即 own−donor 间隔就是条件互信息。
N3 `independent_no_source_gain`：目标与源独立 ⇒ 超额风险为 0 ⇒ **任何** decoder / 架构 /
   训练都无法在该任务上造出 own−donor 间隔，collapse 到源无关解最优。
   推论：测到任务级间隔恒为 0 时，问题在数据/任务，不在模型。
N4 `residual_grad_nonzero`：正交帧下残差在 \(R^\top\) 方向为零 ⇒ 残差为零（否则未冻结侧
   的一阶梯度 \(2R^\top(Ra-b)\) 非零）⇒ 交替定帧不会停在帧未对齐的点上。
N5 `dot_mulVec_orthogonal`：正交帧变换保逐对內积 ⇒ 保范数、保余弦排序、按构造不塌缩。

边界：只刻画有限概率与有限维实代数。不涉及真实分布估计、minibatch 偏差、优化动力学、
收敛性、温度/权重或任何实验结论；N3 是"该任务上不存在源信号"的充分判据，不是
"所有任务都应存在源信号"的主张。
-/

namespace SourceNecessity

open Finset Matrix

noncomputable section

variable {S T : Type*} [Fintype S] [Fintype T] [Nonempty S] [Nonempty T]

/-- 源边际 \(p_S(s)=\sum_t P(s,t)\)。 -/
def pS (P : S → T → ℝ) (s : S) : ℝ := ∑ t, P s t

/-- 目标边际 \(p_T(t)=\sum_s P(s,t)\)。 -/
def pT (P : S → T → ℝ) (t : T) : ℝ := ∑ s, P s t

/-- 条件预测器的负对数似然（源相关）。 -/
def risk (P : S → T → ℝ) (q : S → T → ℝ) : ℝ :=
  -∑ s, ∑ t, P s t * Real.log (q s t)

/-- 源无关预测器（不含 s）的负对数似然；collapse 到源无关解就是这一类。 -/
def riskAgnostic (P : S → T → ℝ) (q : T → ℝ) : ℝ :=
  -∑ s, ∑ t, P s t * Real.log (q t)

/-- N1：互信息非负（有限 Gibbs 不等式）。 -/
theorem mutualInfo_nonneg (P : S → T → ℝ) (hP : ∀ s t, 0 < P s t)
    (hP1 : ∑ s, ∑ t, P s t = 1) :
    0 ≤ ∑ s, ∑ t, P s t * Real.log (P s t / (pS P s * pT P t)) := by
  have hpS : ∀ s, 0 < pS P s := fun s =>
    Finset.sum_pos (fun t _ => hP s t) Finset.univ_nonempty
  have hpT : ∀ t, 0 < pT P t := fun t =>
    Finset.sum_pos (fun s _ => hP s t) Finset.univ_nonempty
  -- 逐点：P·log(Q/P) ≤ Q − P，其中 Q = pS·pT
  have hpt : ∀ s t, P s t * Real.log ((pS P s * pT P t) / P s t) ≤
      pS P s * pT P t - P s t := by
    intro s t
    have hQ : 0 < pS P s * pT P t := mul_pos (hpS s) (hpT t)
    have hne : P s t ≠ 0 := ne_of_gt (hP s t)
    have hlog : Real.log ((pS P s * pT P t) / P s t) ≤
        (pS P s * pT P t) / P s t - 1 :=
      Real.log_le_sub_one_of_pos (div_pos hQ (hP s t))
    have hmul := mul_le_mul_of_nonneg_left hlog (le_of_lt (hP s t))
    have hid : P s t * ((pS P s * pT P t) / P s t - 1) = pS P s * pT P t - P s t := by
      rw [mul_sub, mul_one, mul_div_cancel₀ _ hne]
    rwa [hid] at hmul
  have hsum : ∑ s, ∑ t, P s t * Real.log ((pS P s * pT P t) / P s t) ≤ 0 := by
    have h := Finset.sum_le_sum (fun s (_ : s ∈ (univ : Finset S)) =>
      Finset.sum_le_sum (fun t (_ : t ∈ (univ : Finset T)) => hpt s t))
    have hzero : ∑ s, ∑ t, (pS P s * pT P t - P s t) = 0 := by
      have ht : ∑ t, pT P t = 1 := by
        unfold pT
        rw [Finset.sum_comm]
        exact hP1
      have hstep : ∀ s, ∑ t, (pS P s * pT P t - P s t) = 0 := by
        intro s
        rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ht, mul_one]
        simp [pS]
      exact Finset.sum_eq_zero (fun s _ => hstep s)
    rw [hzero] at h
    exact h
  have hneg : ∑ s, ∑ t, P s t * Real.log (P s t / (pS P s * pT P t))
      = -∑ s, ∑ t, P s t * Real.log ((pS P s * pT P t) / P s t) := by
    rw [← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro s _
    rw [← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro t _
    have hQ : 0 < pS P s * pT P t := mul_pos (hpS s) (hpT t)
    rw [Real.log_div (ne_of_gt (hP s t)) (ne_of_gt hQ),
        Real.log_div (ne_of_gt hQ) (ne_of_gt (hP s t))]
    ring
  rw [hneg]
  linarith

/-- N2：源无关预测器相对真条件预测器的超额风险 = 互信息（不需要归一化假设）。 -/
theorem excess_risk_eq_mutualInfo (P : S → T → ℝ) (hP : ∀ s t, 0 < P s t) :
    riskAgnostic P (pT P) - risk P (fun s t => P s t / pS P s)
      = ∑ s, ∑ t, P s t * Real.log (P s t / (pS P s * pT P t)) := by
  have hpS : ∀ s, 0 < pS P s := fun s =>
    Finset.sum_pos (fun t _ => hP s t) Finset.univ_nonempty
  have hpT : ∀ t, 0 < pT P t := fun t =>
    Finset.sum_pos (fun s _ => hP s t) Finset.univ_nonempty
  unfold riskAgnostic risk
  have hBA : (∑ s, ∑ t, P s t * Real.log (P s t / pS P s))
      - (∑ s, ∑ t, P s t * Real.log (pT P t))
      = ∑ s, ∑ t, (P s t * Real.log (P s t / pS P s)
          - P s t * Real.log (pT P t)) := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro s _
    rw [← Finset.sum_sub_distrib]
  have hsign : -(∑ s, ∑ t, P s t * Real.log (pT P t))
      - -(∑ s, ∑ t, P s t * Real.log (P s t / pS P s))
      = (∑ s, ∑ t, P s t * Real.log (P s t / pS P s))
        - (∑ s, ∑ t, P s t * Real.log (pT P t)) := by ring
  rw [hsign, hBA]
  apply Finset.sum_congr rfl
  intro s _
  apply Finset.sum_congr rfl
  intro t _
  have hcond : 0 < P s t / pS P s := div_pos (hP s t) (hpS s)
  have hlog : Real.log (P s t / pS P s) - Real.log (pT P t)
      = Real.log (P s t / (pS P s * pT P t)) := by
    rw [← Real.log_div (ne_of_gt hcond) (ne_of_gt (hpT t)), div_div]
  rw [← hlog]
  ring

/-- N3：目标与源独立 ⇒ 源无关解最优，超额风险为 0（任何 decoder 都造不出间隔）。 -/
theorem independent_no_source_gain (P : S → T → ℝ) (hP : ∀ s t, 0 < P s t)
    (hind : ∀ s t, P s t = pS P s * pT P t) :
    riskAgnostic P (pT P) - risk P (fun s t => P s t / pS P s) = 0 := by
  have hmi := excess_risk_eq_mutualInfo P hP
  have hpS : ∀ s, 0 < pS P s := fun s =>
    Finset.sum_pos (fun t _ => hP s t) Finset.univ_nonempty
  have hpT : ∀ t, 0 < pT P t := fun t =>
    Finset.sum_pos (fun s _ => hP s t) Finset.univ_nonempty
  have hzero : ∑ s, ∑ t, P s t * Real.log (P s t / (pS P s * pT P t)) = 0 := by
    apply Finset.sum_eq_zero
    intro s _
    apply Finset.sum_eq_zero
    intro t _
    have hQ : pS P s * pT P t ≠ 0 := ne_of_gt (mul_pos (hpS s) (hpT t))
    rw [hind s t, div_self hQ, Real.log_one, mul_zero]
  rw [hmi, hzero]

/-- N4：正交帧下残差在转置方向上的投影为零 ⇒ 残差本身为零。
即只要两朵云还没对齐（残差非零），未冻结侧的一阶梯度 \(2R^\top(Ra-b)\) 就非零，
交替定帧不会在帧未对齐的点上停住。 -/
theorem residual_grad_nonzero {d : Type*} [Fintype d] [DecidableEq d]
    (R : Matrix d d ℝ) (hR : R * Rᵀ = 1) (e : d → ℝ) (he : Rᵀ *ᵥ e = 0) : e = 0 := by
  have h : (R * Rᵀ) *ᵥ e = R *ᵥ (Rᵀ *ᵥ e) := by rw [Matrix.mulVec_mulVec]
  rw [hR, Matrix.one_mulVec, he, Matrix.mulVec_zero] at h
  exact h

/-- N5：正交帧变换保逐对內积 ⇒ 保范数、保余弦排序、按构造不塌缩（PR 不变）。 -/
theorem dot_mulVec_orthogonal {d : Type*} [Fintype d] [DecidableEq d]
    (R : Matrix d d ℝ) (hR : Rᵀ * R = 1) (x y : d → ℝ) :
    (R *ᵥ x) ⬝ᵥ (R *ᵥ y) = x ⬝ᵥ y := by
  have h1 : (R *ᵥ x) ⬝ᵥ (R *ᵥ y) = (Rᵀ *ᵥ (R *ᵥ x)) ⬝ᵥ y := by
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
  have h2 : Rᵀ *ᵥ (R *ᵥ x) = x := by
    calc Rᵀ *ᵥ (R *ᵥ x) = (Rᵀ * R) *ᵥ x := Matrix.mulVec_mulVec x Rᵀ R
      _ = 1 *ᵥ x := by rw [hR]
      _ = x := Matrix.one_mulVec x
  rw [h1, h2]

end

end SourceNecessity
