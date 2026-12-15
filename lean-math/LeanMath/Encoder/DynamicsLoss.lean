import Mathlib

/-!
DEV §2.2.123.1：动作条件转移一致性损失的代数核。

L3（常值塌缩）：`F(z,a)=Az+Ba` 若在一个常值 `c` 上对两个动作 `a₁,a₂` 都是
固定点，则 `B a₁ = B a₂`。因此只要观测动作的 `B`-像非常值（例如
`rank B(a_t − ā) ≥ 1`），常值前端不可能把损失降为零，塌缩被排除。
`A = 1` 时常值解存在当且仅当 `B a = 0`，即 G1 的恒等初始化（`B = 0`）
单独启用损失就会塌缩。

L1（rollout 不扩张零集）：非负项之和为零 ⇔ 每项为零；H 步 rollout 含
`h=1` 项，所以其零集与单步相同。

边界：只形式化有限维实矩阵代数与"非负和为零"。不涉及优化可达性、
掩码秩选择、MLP 非线性、数据激励或训练收益。
-/

namespace DynamicsLoss

open Matrix

variable {d m : Type*} [Fintype d] [Fintype m]

/-- 常值前端 `z ≡ c` 对两个动作都是固定点 ⇒ 两动作的 `B`-像相同。 -/
theorem fixed_point_action_image_eq (A : Matrix d d ℝ) (B : Matrix d m ℝ) (c : d → ℝ)
    {a₁ a₂ : m → ℝ} (h₁ : A *ᵥ c + B *ᵥ a₁ = c) (h₂ : A *ᵥ c + B *ᵥ a₂ = c) :
    B *ᵥ a₁ = B *ᵥ a₂ := by
  have e₁ : B *ᵥ a₁ = c - A *ᵥ c := by
    calc B *ᵥ a₁ = (A *ᵥ c + B *ᵥ a₁) - A *ᵥ c := by abel
    _ = c - A *ᵥ c := by rw [h₁]
  have e₂ : B *ᵥ a₂ = c - A *ᵥ c := by
    calc B *ᵥ a₂ = (A *ᵥ c + B *ᵥ a₂) - A *ᵥ c := by abel
    _ = c - A *ᵥ c := by rw [h₂]
  rw [e₁, e₂]

/-- 两动作的 `B`-像不同 ⇒ 不存在常值零损失解。 -/
theorem no_common_fixed_point_of_action_image_ne (A : Matrix d d ℝ) (B : Matrix d m ℝ)
    {a₁ a₂ : m → ℝ} (hne : B *ᵥ a₁ ≠ B *ᵥ a₂) :
    ¬ ∃ c : d → ℝ, A *ᵥ c + B *ᵥ a₁ = c ∧ A *ᵥ c + B *ᵥ a₂ = c := by
  rintro ⟨c, h₁, h₂⟩
  exact hne (fixed_point_action_image_eq A B c h₁ h₂)

/-- `A = 1` 时常值 `c` 在动作 `a` 下不动 ⇔ `B a = 0`。 -/
theorem identity_fixed_iff [DecidableEq d] (B : Matrix d m ℝ) (c : d → ℝ) (a : m → ℝ) :
    (1 : Matrix d d ℝ) *ᵥ c + B *ᵥ a = c ↔ B *ᵥ a = 0 := by
  rw [Matrix.one_mulVec]
  constructor
  · intro h
    have h' := congrArg (fun x => x - c) h
    simpa using h'
  · intro h
    rw [h, add_zero]

/-- `A = 1`、`B a ≠ 0` ⇒ 任何常值 `c` 都不是固定点。 -/
theorem identity_no_fixed_point [DecidableEq d] (B : Matrix d m ℝ) (a : m → ℝ)
    (h : B *ᵥ a ≠ 0) :
    ∀ c : d → ℝ, (1 : Matrix d d ℝ) *ᵥ c + B *ᵥ a ≠ c := by
  intro c hc
  exact h ((identity_fixed_iff B c a).mp hc)

/-- 非负项之和为零 ⇔ 每项为零（L1 的代数核）。 -/
theorem sum_nonneg_eq_zero_iff {ι : Type*} (s : Finset ι) (f : ι → ℝ)
    (hf : ∀ i ∈ s, 0 ≤ f i) :
    (∑ i ∈ s, f i = 0) ↔ ∀ i ∈ s, f i = 0 :=
  Finset.sum_eq_zero_iff_of_nonneg hf

end DynamicsLoss
