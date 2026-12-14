import Mathlib

/-! # C291: full text-decoder parameter freeze

The decoder parameter θ is held fixed while the decoder input z remains a
differentiable function of upstream parameters.  The finite scalar statements
cover zero parameter dependence and a nonzero input-path derivative under an
explicit chain-rule premise.  They do not prove real autograd behavior,
optimizer state handling, checkpoint restoration, convergence, retrieval,
semantic alignment, or any benefit from freezing.
-/

namespace TextDecoderFreeze

open BigOperators

noncomputable section

/-- A loss evaluated with a frozen decoder parameter `θ₀`. -/
def frozenLoss (ℓ : ℝ → ℝ) (z θ₀ : ℝ) (_θ : ℝ) : ℝ := ℓ (z * θ₀)

theorem frozenLoss_independent_theta (ℓ : ℝ → ℝ) (z θ₀ θ₁ θ₂ : ℝ) :
    frozenLoss ℓ z θ₀ θ₁ = frozenLoss ℓ z θ₀ θ₂ := rfl

theorem frozenLoss_hasDerivAt_theta (ℓ : ℝ → ℝ) (z θ₀ θ : ℝ) :
    HasDerivAt (fun t => frozenLoss ℓ z θ₀ t) 0 θ := by
  simpa [frozenLoss] using hasDerivAt_const θ (ℓ (z * θ₀))

/-- Freezing θ does not remove the upstream z path.  `z'` is the derivative of
the upstream input map; the derivative of the decoder scalar wrt z is explicit
as `ℓ'`. -/
theorem frozen_input_path_hasDerivAt
    (ℓ : ℝ → ℝ) (z θ₀ z' ℓ' : ℝ)
    (hℓ : HasDerivAt ℓ ℓ' (z * θ₀))
    (hz : HasDerivAt (fun u : ℝ => z + u * z') z' 0) :
    HasDerivAt (fun u => ℓ ((z + u * z') * θ₀)) (ℓ' * (z' * θ₀)) 0 := by
  have hzθ : HasDerivAt (fun u : ℝ => (z + u * z') * θ₀) (z' * θ₀) 0 :=
    hz.mul_const θ₀
  have hℓ0 : HasDerivAt ℓ ℓ' ((z + (0 : ℝ) * z') * θ₀) := by
    have heq : (z + (0 : ℝ) * z') * θ₀ = z * θ₀ := by simp
    rw [heq]
    exact hℓ
  change HasDerivAt (ℓ ∘ fun u : ℝ => (z + u * z') * θ₀) (ℓ' * (z' * θ₀)) 0
  exact HasDerivAt.comp (𝕜 := ℝ) (𝕜' := ℝ) (x := 0)
    (h₂ := ℓ) (h := fun u : ℝ => (z + u * z') * θ₀)
    (h₂' := ℓ') (h' := z' * θ₀) hℓ0 hzθ

/-- If the decoder-input derivative and z sensitivity are nonzero, the
upstream path is not annihilated merely by freezing θ₀. -/
theorem frozen_input_path_nonzero
    (ℓ' z' θ₀ : ℝ) (hℓ : ℓ' ≠ 0) (hz : z' ≠ 0) (hθ : θ₀ ≠ 0) :
    ℓ' * z' * θ₀ ≠ 0 := mul_ne_zero (mul_ne_zero hℓ hz) hθ

/-- One optimizer step with no gradient for a parameter leaves it unchanged,
even with decoupled weight decay; `η` is the learning rate and `wd` the decay
coefficient.  This is the scalar `grad=None`/excluded-parameter contract, not
a claim that AdamW state is generally unchanged for every implementation. -/
def skippedAdamWStep (θ _η _m _v _wd : ℝ) : ℝ := θ

theorem skippedAdamWStep_eq (θ η m v wd : ℝ) :
    skippedAdamWStep θ η m v wd = θ := rfl

theorem skippedAdamWStep_no_decay (θ η m v wd : ℝ) :
    skippedAdamWStep θ η m v wd - θ = 0 := by simp [skippedAdamWStep]

end

end TextDecoderFreeze
