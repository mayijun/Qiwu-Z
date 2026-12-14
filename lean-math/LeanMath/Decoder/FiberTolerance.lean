/-
§4.1.11 P3.11 纤维容差（fiber tolerance）的最小形式化。

把"文本 token 重建整张图"从**点对点**改成**容差集**：

    L_τ(x, y) = max(0, d(x, y) - τ)

其中 y 是配对样本、τ 是容差半径。本文件证明它的四条基本性质：

    零集 = 闭球 B(y, τ)                     （hinge_eq_zero_iff）
    τ = 0 退化为点对点                       （hinge_zero_tau）
    对 τ 单调不增                            （hinge_antitone）
    容差类直径 ≤ 2τ（故 δ > 2τ 时不可分辨）  （tolerance_diameter）
    有限样本上经验损失为零 ⟺ 全部残差 ≤ τ      （hinge_sum_eq_zero_iff）

**不证**：τ 与速率 / 比特数的定量关系（需要率失真理论）、hinge 在球内的零梯度
（可微性 + 链式法则，代价大而结论是初等的）、以及"容差半径应取多大"的经验判据。
-/

import Mathlib

open scoped BigOperators

open MeasureTheory

namespace FiberTolerance

variable {E : Type*} [NormedAddCommGroup E]

/-- 纤维容差 hinge：残差超过容差半径 `τ` 才计罚。 -/
noncomputable def hinge (τ : ℝ) (x y : E) : ℝ := max 0 (dist x y - τ)

theorem hinge_nonneg (τ : ℝ) (x y : E) : 0 ≤ hinge τ x y :=
  le_max_left _ _

/-- 容差损失为零当且仅当落进闭球 `B(y, τ)`：这就是"纤维容差"的形式内容。 -/
theorem hinge_eq_zero_iff {τ : ℝ} (hτ : 0 ≤ τ) (x y : E) :
    hinge τ x y = 0 ↔ dist x y ≤ τ := by
  unfold hinge
  rw [max_eq_left_iff, sub_nonpos]

/-- `τ = 0` 时退化为点对点残差。 -/
theorem hinge_zero_tau (x y : E) : hinge 0 x y = dist x y := by
  unfold hinge
  simp

/-- 容差越大，损失越小（单调不增）。 -/
theorem hinge_antitone {τ₁ τ₂ : ℝ} (h : τ₁ ≤ τ₂) (x y : E) :
    hinge τ₂ x y ≤ hinge τ₁ x y := by
  unfold hinge
  exact max_le_max le_rfl (by linarith)

/-- 容差损失不超过点对点残差。 -/
theorem hinge_le_dist {τ : ℝ} (hτ : 0 ≤ τ) (x y : E) : hinge τ x y ≤ dist x y := by
  unfold hinge
  exact max_le dist_nonneg (by linarith)

/-- 容差类的直径不超过 `2τ`：两个都可接受的点最多相距 `2τ`。 -/
theorem tolerance_diameter {τ : ℝ} {x x' y : E}
    (hx : dist x y ≤ τ) (hx' : dist x' y ≤ τ) : dist x x' ≤ 2 * τ := by
  calc dist x x' ≤ dist x y + dist y x' := dist_triangle _ _ _
    _ = dist x y + dist x' y := by rw [dist_comm y x']
    _ ≤ τ + τ := add_le_add hx hx'
    _ = 2 * τ := by ring

/-- 有限样本上：容差经验损失为零，当且仅当每个样本的残差都在容差内。 -/
theorem hinge_sum_eq_zero_iff {ι : Type*} (s : Finset ι) (τ : ℝ) (d : ι → ℝ) :
    s.sum (fun i => max 0 (d i - τ)) = 0 ↔ ∀ i ∈ s, d i ≤ τ := by
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun i _ => le_max_left _ _)]
  constructor
  · intro h i hi
    have hh := h i hi
    rw [max_eq_left_iff] at hh
    linarith
  · intro h i hi
    rw [max_eq_left_iff]
    have hh := h i hi
    linarith

/-! ## 2. 接受域与居中不可兼得（逐点损失的不可能性）

P3.11(d) 的缺陷是结构性的：任何**逐点**损失，只要它在 `[0, τ]` 上为零，就不可能在
该区间内提供把输出拉向中心的力。因此"既要容差又要居中"必须引入非逐点项
（批级方差 / 容量项）或让容差随训练退火。 -/

/-- 若损失在 `(0, τ)` 上恒为零，则它在该区间上不可能严格递减：
接受域内没有向心梯度。 -/
theorem no_strict_pull_inside_acceptance (φ : ℝ → ℝ) {τ : ℝ} (hτ : 0 < τ)
    (hzero : ∀ d ∈ Set.Ioo (0 : ℝ) τ, φ d = 0) :
    ¬ StrictMonoOn φ (Set.Ioo (0 : ℝ) τ) := by
  intro hmono
  have ha : τ / 2 ∈ Set.Ioo (0 : ℝ) τ := ⟨by linarith, by linarith⟩
  have hb : τ * 3 / 4 ∈ Set.Ioo (0 : ℝ) τ := ⟨by linarith, by linarith⟩
  have hlt : τ / 2 < τ * 3 / 4 := by linarith
  have := hmono ha hb hlt
  rw [hzero _ ha, hzero _ hb] at this
  exact lt_irrefl (0 : ℝ) this

/-- 双向修正版：`max(0, d - τ) + λ·d`。`λ > 0` 时球内有向心力，
但接受域随之消失（除 `d = 0` 外损失处处为正）。 -/
noncomputable def hingeWithPull (τ lam : ℝ) (x y : E) : ℝ :=
  max 0 (dist x y - τ) + lam * dist x y

theorem hingeWithPull_pos {τ lam : ℝ} (hlam : 0 < lam) {x y : E} (h : x ≠ y) :
    0 < hingeWithPull τ lam x y := by
  have hd : 0 < dist x y := dist_pos.mpr h
  have : 0 < lam * dist x y := mul_pos hlam hd
  unfold hingeWithPull
  linarith [le_max_left (0 : ℝ) (dist x y - τ)]

/-- 向心力大小恰为 `λ`（球内）：把 `hingeWithPull` 在可接受点的导数下界写出来。 -/
theorem hingeWithPull_ge_pull {τ lam : ℝ} (hτ : 0 ≤ τ) (hlam : 0 ≤ lam) (x y : E) :
    lam * dist x y ≤ hingeWithPull τ lam x y := by
  unfold hingeWithPull
  linarith [le_max_left (0 : ℝ) (dist x y - τ)]

/-! ## 3. 读出扰动下的判定稳定性（一致率的离散内核）

P3.14：一致率 = "扰动后 argmax 不变"的概率。这里给出与读出是否线性无关的内核：
只要每个 logit 的变动不超过原 margin 的一半，原 argmax 就不会翻转。 -/

/-- 若原 logits 在 `i` 上领先其余至少 `m`，而扰动后每个 logit 变动不超过 `m/2`，
则 `i` 仍严格领先其余所有类别。 -/
theorem argmax_stable_of_margin {ι : Type*} (ℓ ℓ' : ι → ℝ) (i : ι) (m : ℝ)
    (hi : ∀ j, j ≠ i → ℓ j + m ≤ ℓ i)
    (hpert : ∀ j, |ℓ' j - ℓ j| < m / 2) :
    ∀ j, j ≠ i → ℓ' j < ℓ' i := by
  intro j hj
  have h1 : ℓ' j < ℓ j + m / 2 := by
    have := (abs_lt.mp (hpert j)).2
    linarith
  have h2 : ℓ i - m / 2 < ℓ' i := by
    have := (abs_lt.mp (hpert i)).1
    linarith
  have h3 : ℓ j + m ≤ ℓ i := hi j hj
  linarith

/-! ## 4. P3.14(a) 积分形式的链式不等式

对路径 `γ` 与读出 `Φ`，核心估计是

    ‖Φ (γ 1) - Φ (γ 0)‖
      ≤ ∫ t in 0..1, ‖DΦ(γ t) (γ' t)‖
      ≤ L * ∫ t in 0..1, ‖γ' t‖.

这里不假设 `DΦ` 为常数，也不假设路径为直线。最后一个不等式要求
`‖DΦ(γ t)‖ ≤ L`；若进一步取 `γ t = z + t • δ`，则 `∫ ‖γ'‖ = ‖δ‖`，
才得到 `‖Φ(z + δ) - Φ z‖ ≤ L * ‖δ‖`。 -/

section IntegralChain

variable [NormedSpace ℝ E]
variable {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] [CompleteSpace F]

/-- 微积分基本定理 + Bochner 积分三角不等式：端点位移不超过导数范数积分。 -/
theorem norm_sub_le_integral_norm_deriv
    (f : ℝ → F) (f' : ℝ → F)
    (hcont : ContinuousOn f (Set.Icc 0 1))
    (hderiv : ∀ t ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt f (f' t) t)
    (hint : IntervalIntegrable f' volume 0 1) :
    ‖f 1 - f 0‖ ≤ ∫ t in (0 : ℝ)..1, ‖f' t‖ := by
  have hftc : ∫ t in (0 : ℝ)..1, f' t = f 1 - f 0 :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le zero_le_one hcont hderiv hint
  rw [← hftc]
  exact intervalIntegral.norm_integral_le_integral_norm zero_le_one

omit [CompleteSpace F] in
/-- 逐点使用算子范数的次乘性，把读出速度积分压到 `L` 乘路径速度积分。 -/
theorem integral_readout_speed_le
    (J : ℝ → E →L[ℝ] F) (v : ℝ → E) (L : ℝ)
    (hint : IntervalIntegrable (fun t => J t (v t)) volume 0 1)
    (hvNorm : IntervalIntegrable (fun t => ‖v t‖) volume 0 1)
    (hJ : ∀ t ∈ Set.Icc (0 : ℝ) 1, ‖J t‖ ≤ L) :
    ∫ t in (0 : ℝ)..1, ‖J t (v t)‖ ≤ L * ∫ t in (0 : ℝ)..1, ‖v t‖ := by
  have hLint : IntervalIntegrable (fun t => L * ‖v t‖) volume 0 1 := hvNorm.const_mul L
  calc
    ∫ t in (0 : ℝ)..1, ‖J t (v t)‖ ≤ ∫ t in (0 : ℝ)..1, L * ‖v t‖ := by
      apply intervalIntegral.integral_mono_on zero_le_one hint.norm hLint
      intro t ht
      exact (J t).le_opNorm (v t) |>.trans
        (mul_le_mul_of_nonneg_right (hJ t ht) (norm_nonneg (v t)))
    _ = L * ∫ t in (0 : ℝ)..1, ‖v t‖ := by
      rw [intervalIntegral.integral_const_mul]

/-- 路径长度是端点距离的上界，而不是相反：`‖γ 1 - γ 0‖ ≤ len(γ)`。
因此任意弯曲路径的长度一般不能替换成端点位移 `‖δ‖`。 -/
theorem norm_endpoint_le_integral_norm_velocity
    [CompleteSpace E] (γ v : ℝ → E)
    (hcont : ContinuousOn γ (Set.Icc 0 1))
    (hderiv : ∀ t ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt γ (v t) t)
    (hint : IntervalIntegrable v volume 0 1) :
    ‖γ 1 - γ 0‖ ≤ ∫ t in (0 : ℝ)..1, ‖v t‖ :=
  norm_sub_le_integral_norm_deriv γ v hcont hderiv hint

/-- 任意 `C¹` 路径上的两段链式估计；`f' t = J t (v t)` 由实际链式法则提供。 -/
theorem norm_sub_le_mul_integral_norm_velocity
    (f : ℝ → F) (J : ℝ → E →L[ℝ] F) (v : ℝ → E) (L : ℝ)
    (hcont : ContinuousOn f (Set.Icc 0 1))
    (hderiv : ∀ t ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt f (J t (v t)) t)
    (hint : IntervalIntegrable (fun t => J t (v t)) volume 0 1)
    (hvNorm : IntervalIntegrable (fun t => ‖v t‖) volume 0 1)
    (hJ : ∀ t ∈ Set.Icc (0 : ℝ) 1, ‖J t‖ ≤ L) :
    ‖f 1 - f 0‖ ≤ L * ∫ t in (0 : ℝ)..1, ‖v t‖ := by
  calc
    ‖f 1 - f 0‖ ≤ ∫ t in (0 : ℝ)..1, ‖J t (v t)‖ :=
      norm_sub_le_integral_norm_deriv f (fun t => J t (v t)) hcont hderiv hint
    _ ≤ L * ∫ t in (0 : ℝ)..1, ‖v t‖ :=
      integral_readout_speed_le J v L hint hvNorm hJ

/-- 直线 `γ t = z + t • δ` 的导数恒为 `δ`。 -/
theorem hasDerivAt_straightLine (z δ : E) (t : ℝ) :
    HasDerivAt (fun s : ℝ => z + s • δ) δ t := by
  have hid : HasDerivAt (fun s : ℝ => s) (1 : ℝ) t := hasDerivAt_id' t
  simpa using (hid.smul_const δ).const_add z

omit [NormedSpace ℝ E] in
/-- 单位参数区间上，恒定速度 `δ` 的路径长度恰为 `‖δ‖`。 -/
theorem straightLine_speed_integral (δ : E) :
    ∫ _t in (0 : ℝ)..1, ‖δ‖ = ‖δ‖ := by
  simp

omit [CompleteSpace F] in
/-- 线性读出在直线段上的端点差恰为常速度 `W δ`，故其范数等于读出速度积分。
注意这不等于 `‖W δ‖ = ‖W‖ * ‖δ‖`：后者只在 `δ` 达到算子范数方向等条件下成立。 -/
theorem linear_straight_readout_eq (W : E →L[ℝ] F) (z δ : E) :
    ‖W (z + δ) - W z‖ = ∫ _t in (0 : ℝ)..1, ‖W δ‖ := by
  have hsub : W (z + δ) - W z = W δ := by
    rw [map_add]
    abel
  rw [hsub]
  simp

/-- 非线性读出沿直线段的端点估计：若线段上 `‖DΦ‖ ≤ L`，则
`‖Φ(z + δ) - Φ z‖ ≤ L * ‖δ‖`。 -/
theorem straight_readout_bound
    (Φ : E → F) (J : E → E →L[ℝ] F) (z δ : E) (L : ℝ)
    (hcont : ContinuousOn (fun t : ℝ => Φ (z + t • δ)) (Set.Icc 0 1))
    (hΦ : ∀ t ∈ Set.Ioo (0 : ℝ) 1,
      HasFDerivAt Φ (J (z + t • δ)) (z + t • δ))
    (hint : IntervalIntegrable (fun t => J (z + t • δ) δ) volume 0 1)
    (hJ : ∀ t ∈ Set.Icc (0 : ℝ) 1, ‖J (z + t • δ)‖ ≤ L) :
    ‖Φ (z + δ) - Φ z‖ ≤ L * ‖δ‖ := by
  have hderiv : ∀ t ∈ Set.Ioo (0 : ℝ) 1,
      HasDerivAt (fun s : ℝ => Φ (z + s • δ)) (J (z + t • δ) δ) t := by
    intro t ht
    exact (hΦ t ht).comp_hasDerivAt t (hasDerivAt_straightLine z δ t)
  have hvNorm : IntervalIntegrable (fun _t : ℝ => ‖δ‖) volume 0 1 :=
    continuousOn_const.intervalIntegrable_of_Icc zero_le_one
  have h := norm_sub_le_mul_integral_norm_velocity
    (fun t : ℝ => Φ (z + t • δ))
    (fun t => J (z + t • δ))
    (fun _t => δ) L hcont hderiv hint hvNorm hJ
  rw [straightLine_speed_integral] at h
  simpa using h

end IntegralChain

end FiberTolerance