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

end FiberTolerance