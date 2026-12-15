import Mathlib

/-!
# 共同帧的缺口：一个线性帧何时能同时服务两个模态（DEV §2.2.161）

对应 `math/dev.md` §2.2.161，回答的是"定帧"这个提法的数学内容：

设两模态的 pooled 行各自给出一个线性最小二乘问题
`f_m(w) = ‖A_m w − y_m‖²`（`A_m` 是该模态的行算子，`y_m` 是冻结教师池行）。
每个模态各自的最优帧是 `w₁`、`w₂`（满足各自的正规方程）。**共同帧**要求同一个 `w`
同时逼近两个模态。本文件证明：

- **F1（Pythagoras）**：正规方程下，`f_m(w) = f_m(w_m) + ‖A_m (w − w_m)‖²`；
- **F2**：故逐模态最优值是的共同目标的下界（残差不可能低于各自最优）；
- **F3（缺口分解）**：共同目标相对"两个最优值之和"的**缺口**恰为
  `‖A₁(w−w₁)‖² + ‖A₂(w−w₂)‖²` ⇒ 缺口是"两个帧不一致"的二次度量，
  而不是检索指标的替代品；
- **F4（缺口为零 ⟺ 帧重合）**：当 `A₁`、`A₂` 都单射（该模态的设计在该步上可辨识）时，
  缺口为零当且仅当 `w = w₁` 且 `w = w₂`，即两模态的最优帧**是同一个**；
- **F5（边界）**：单射性不可丢——`A = 0`（该模态无信号）时任何帧都最优，缺口为零
  却不含任何"帧已重合"的信息。

**边界（本文件不证）**：存在性/唯一性用"给定满足正规方程的点"的形式假设，不在本文件
构造最小二乘解；岭回归 `λ>0` 下的唯一性、缺口与 top-1 检索的定量关系、`n ≪ d` 时
插值导致的退化（见 `ClosedFormDistill.interpolate_of_rightInverse`）、以及训练动力学
是否把缺口压小，都不在本文件范围内。
-/

namespace FrameGap

open scoped InnerProductSpace

noncomputable section

variable {E F : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- 一个模态的拟合残差（平方形式写成乘法，避免 `pow` 归一化上的麻烦）。 -/
def resSq (A : E →L[ℝ] F) (y : F) (w : E) : ℝ :=
  ‖A w - y‖ * ‖A w - y‖

/-- F1：正规方程下残差满足 Pythagoras 分解。⇒ 残差 = 最优残差 + 偏离最优帧的像的平方。 -/
theorem pythagoras (A : E →L[ℝ] F) (y : F) (w w₀ : E)
    (h : ∀ δ : E, ⟪A w₀ - y, A δ⟫_ℝ = 0) :
    resSq A y w = resSq A y w₀ + resSq A 0 (w - w₀) := by
  have hsplit : A w - y = (A w₀ - y) + A (w - w₀) := by
    rw [map_sub]
    abel
  have horth : ⟪A w₀ - y, A (w - w₀)⟫_ℝ = 0 := h (w - w₀)
  unfold resSq
  rw [hsplit, norm_add_sq_eq_norm_sq_add_norm_sq_real horth]
  simp

/-- F1′（岭回归）：岭正规方程下，岭目标 `‖Aw−y‖² + λ‖w‖²` 精确分解，
多出 `λ‖w−w₀‖²` 一项。⇒ 闭式适配器实际用的 `λ>0` 口径与 F1 同构，
只是"偏离最优帧"的代价从 `‖Aδ‖²` 变成 `‖Aδ‖² + λ‖δ‖²`。 -/
theorem ridge_pythagoras (A : E →L[ℝ] F) (y : F) (w w₀ : E) (lam : ℝ)
    (h : ∀ δ : E, ⟪A w₀ - y, A δ⟫_ℝ + lam * ⟪w₀, δ⟫_ℝ = 0) :
    ‖A w - y‖ ^ 2 + lam * ‖w‖ ^ 2 =
      (‖A w₀ - y‖ ^ 2 + lam * ‖w₀‖ ^ 2) +
        (‖A (w - w₀)‖ ^ 2 + lam * ‖w - w₀‖ ^ 2) := by
  have hsplit : A w - y = (A w₀ - y) + A (w - w₀) := by
    rw [map_sub]
    abel
  have hw : w = w₀ + (w - w₀) := by abel
  have hcross : ⟪A w₀ - y, A (w - w₀)⟫_ℝ + lam * ⟪w₀, w - w₀⟫_ℝ = 0 := h (w - w₀)
  rw [hsplit, hw, norm_add_sq_real, norm_add_sq_real]
  simp only [add_sub_cancel_left]
  linarith [hcross]

/-- F2：给定正规方程，`w₀` 处的残差不超过任何 `w` 处的残差。 -/
theorem le_of_normal_equation (A : E →L[ℝ] F) (y : F) (w w₀ : E)
    (h : ∀ δ : E, ⟪A w₀ - y, A δ⟫_ℝ = 0) :
    resSq A y w₀ ≤ resSq A y w := by
  rw [pythagoras A y w w₀ h]
  have hnn : 0 ≤ resSq A 0 (w - w₀) := by
    unfold resSq
    positivity
  linarith

/-- **缺口**：共同帧目标相对"两模态各自最优值之和"的多余残差。 -/
def gapAt (A₁ A₂ : E →L[ℝ] F) (y₁ y₂ : F) (w w₁ w₂ : E) : ℝ :=
  (resSq A₁ y₁ w + resSq A₂ y₂ w) - (resSq A₁ y₁ w₁ + resSq A₂ y₂ w₂)

/-- F3：缺口精确等于两个模态"偏离各自最优帧"的像的平方和。 -/
theorem gapAt_eq (A₁ A₂ : E →L[ℝ] F) (y₁ y₂ : F) (w w₁ w₂ : E)
    (h₁ : ∀ δ : E, ⟪A₁ w₁ - y₁, A₁ δ⟫_ℝ = 0)
    (h₂ : ∀ δ : E, ⟪A₂ w₂ - y₂, A₂ δ⟫_ℝ = 0) :
    gapAt A₁ A₂ y₁ y₂ w w₁ w₂ = resSq A₁ 0 (w - w₁) + resSq A₂ 0 (w - w₂) := by
  unfold gapAt
  rw [pythagoras A₁ y₁ w w₁ h₁, pythagoras A₂ y₂ w w₂ h₂]
  ring

/-- F3（推论）：共同帧的残差不可能低于两个模态各自最优值之和。 -/
theorem shared_ge_sum (A₁ A₂ : E →L[ℝ] F) (y₁ y₂ : F) (w w₁ w₂ : E)
    (h₁ : ∀ δ : E, ⟪A₁ w₁ - y₁, A₁ δ⟫_ℝ = 0)
    (h₂ : ∀ δ : E, ⟪A₂ w₂ - y₂, A₂ δ⟫_ℝ = 0) :
    resSq A₁ y₁ w₁ + resSq A₂ y₂ w₂ ≤ resSq A₁ y₁ w + resSq A₂ y₂ w := by
  have hgap := gapAt_eq A₁ A₂ y₁ y₂ w w₁ w₂ h₁ h₂
  have hnn : 0 ≤ gapAt A₁ A₂ y₁ y₂ w w₁ w₂ := by
    rw [hgap]
    have h1 : 0 ≤ resSq A₁ 0 (w - w₁) := by unfold resSq; positivity
    have h2 : 0 ≤ resSq A₂ 0 (w - w₂) := by unfold resSq; positivity
    linarith
  unfold gapAt at hnn
  linarith

/-- F4：两个设计都单射时，缺口为零当且仅当该帧同时是两模态的最优帧。 -/
theorem gap_eq_zero_iff (A₁ A₂ : E →L[ℝ] F) (y₁ y₂ : F) (w w₁ w₂ : E)
    (h₁ : ∀ δ : E, ⟪A₁ w₁ - y₁, A₁ δ⟫_ℝ = 0)
    (h₂ : ∀ δ : E, ⟪A₂ w₂ - y₂, A₂ δ⟫_ℝ = 0)
    (hinj₁ : ∀ δ : E, A₁ δ = 0 → δ = 0)
    (hinj₂ : ∀ δ : E, A₂ δ = 0 → δ = 0) :
    resSq A₁ y₁ w + resSq A₂ y₂ w = resSq A₁ y₁ w₁ + resSq A₂ y₂ w₂ ↔
      (w = w₁ ∧ w = w₂) := by
  constructor
  · intro heq
    -- 缺口为零 ⇒ 两个偏差像都为零
    have hgap := gapAt_eq A₁ A₂ y₁ y₂ w w₁ w₂ h₁ h₂
    have hzero : resSq A₁ 0 (w - w₁) + resSq A₂ 0 (w - w₂) = 0 := by
      have : gapAt A₁ A₂ y₁ y₂ w w₁ w₂ = 0 := by
        unfold gapAt
        linarith
      rw [← hgap]
      exact this
    have hn1 : 0 ≤ resSq A₁ 0 (w - w₁) := by unfold resSq; positivity
    have hn2 : 0 ≤ resSq A₂ 0 (w - w₂) := by unfold resSq; positivity
    have hz1 : resSq A₁ 0 (w - w₁) = 0 := by linarith
    have hz2 : resSq A₂ 0 (w - w₂) = 0 := by linarith
    have hA1 : A₁ (w - w₁) = 0 := by
      have hz : ‖A₁ (w - w₁)‖ * ‖A₁ (w - w₁)‖ = 0 := by
        simpa [resSq] using hz1
      exact norm_eq_zero.mp (mul_self_eq_zero.mp hz)
    have hA2 : A₂ (w - w₂) = 0 := by
      have hz : ‖A₂ (w - w₂)‖ * ‖A₂ (w - w₂)‖ = 0 := by
        simpa [resSq] using hz2
      exact norm_eq_zero.mp (mul_self_eq_zero.mp hz)
    exact ⟨sub_eq_zero.mp (hinj₁ (w - w₁) hA1),
           sub_eq_zero.mp (hinj₂ (w - w₂) hA2)⟩
  · rintro ⟨rfl, rfl⟩
    rfl

/-- 若存在一个共同帧达到"两个最优值之和"，则两模态的最优帧必须相同。 -/
theorem common_frame_implies_coincide (A₁ A₂ : E →L[ℝ] F) (y₁ y₂ : F)
    (w w₁ w₂ : E)
    (h₁ : ∀ δ : E, ⟪A₁ w₁ - y₁, A₁ δ⟫_ℝ = 0)
    (h₂ : ∀ δ : E, ⟪A₂ w₂ - y₂, A₂ δ⟫_ℝ = 0)
    (hinj₁ : ∀ δ : E, A₁ δ = 0 → δ = 0)
    (hinj₂ : ∀ δ : E, A₂ δ = 0 → δ = 0)
    (hopt : resSq A₁ y₁ w + resSq A₂ y₂ w = resSq A₁ y₁ w₁ + resSq A₂ y₂ w₂) :
    w₁ = w₂ := by
  have hw := (gap_eq_zero_iff A₁ A₂ y₁ y₂ w w₁ w₂ h₁ h₂ hinj₁ hinj₂).mp hopt
  exact hw.1.symm.trans hw.2

/-- F5（边界）：单射性不可丢。该模态无信号（`A = 0`、目标为 0）时，任何帧都最优，
缺口为零却完全不含"两帧重合"的信息。 -/
theorem gap_zero_without_identification :
    ∃ (A₁ A₂ : ℝ →L[ℝ] ℝ) (y₁ y₂ w₁ w₂ : ℝ),
      w₁ ≠ w₂ ∧
        resSq A₁ y₁ w₁ + resSq A₂ y₂ w₂ =
          resSq A₁ y₁ w₂ + resSq A₂ y₂ w₂ := by
  refine ⟨0, 0, 0, 0, 0, 1, by norm_num, ?_⟩
  simp [resSq]

end

end FrameGap
