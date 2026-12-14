import Mathlib

/-!
# C282: bounded, identity-initialized SSM branch readout

The proposed readout is

```
s_t = pref(a, b)_t
y_t = gamma * rmsnorm(s_t) + c_t * s_t + d * u_t
x'  = x + alpha * y_t + mlp(norm2(x))
```

with `alpha ∈ [0,1]`, `gamma = 0` at initialization and bounded `a`.
These lemmas cover only finite scalar algebra:

* zero gate removes the normalized-state path exactly;
* zero C/D parameters remove their respective paths exactly;
* nonnegative bounded C and D give a finite amplitude bound on `c*s + d*u`;
* the residual Jacobian contains the identity path.

They do not prove rank preservation, semantic alignment, stable training,
gradient nonvanishing for every parameter, or GPU/kernel equivalence.
-/

namespace SSMReadout

noncomputable section

/-- Zero gamma removes the RMS-normalized state contribution. -/
theorem gamma_zero (r c s d u : ℝ) :
    0 * r + c * s + d * u = c * s + d * u := by
  ring

/-- Legacy initialization `C=1, D=γ=0` reproduces the raw state output. -/
theorem legacy_init (s u r : ℝ) : 1 * s + 0 * u + 0 * r = s := by
  ring

/-- Zero C and D leave only the gated RMS path. -/
theorem cd_zero (r γ : ℝ) : γ * r + 0 * (0 : ℝ) + 0 * (0 : ℝ) = γ * r := by
  ring

/-- Zero gamma, C and D make the entire readout zero, independent of states. -/
theorem all_zero (r s u : ℝ) : (0 : ℝ) * r + (0 : ℝ) * s + (0 : ℝ) * u = 0 := by
  ring

/-- With gamma=0 and C=D=0 the residual block is exactly the identity skip. -/
theorem residual_identity (x m : ℝ) : x + (0 : ℝ) + m = x + m := by
  ring

/-- Bounded nonnegative coefficients and finite states imply an amplitude bound. -/
theorem cd_abs_le (c d s u C D : ℝ)
    (hc0 : 0 ≤ c) (hc : c ≤ C) (hd0 : 0 ≤ d) (hd : d ≤ D)
    (_hC : 0 ≤ C) (_hD : 0 ≤ D) :
    |c * s + d * u| ≤ C * |s| + D * |u| := by
  have hcs : |c * s| ≤ C * |s| := by
    calc
      |c * s| = c * |s| := by rw [abs_mul, abs_of_nonneg hc0]
      _ ≤ C * |s| := mul_le_mul_of_nonneg_right hc (abs_nonneg s)
  have hdu : |d * u| ≤ D * |u| := by
    calc
      |d * u| = d * |u| := by rw [abs_mul, abs_of_nonneg hd0]
      _ ≤ D * |u| := mul_le_mul_of_nonneg_right hd (abs_nonneg u)
  calc
    |c * s + d * u| ≤ |c * s| + |d * u| := abs_add_le _ _
    _ ≤ C * |s| + D * |u| := add_le_add hcs hdu

/-- Bounded arbitrary-sign coefficients satisfy the same amplitude bound.
    The production `d` is currently unconstrained, so this is conditional on
    an additional bound `|d| ≤ D`; it is not a claim that training enforces one. -/
theorem cd_abs_le_of_abs (c d s u C D : ℝ)
    (hc : |c| ≤ C) (hd : |d| ≤ D) (_hC : 0 ≤ C) (_hD : 0 ≤ D) :
    |c * s + d * u| ≤ C * |s| + D * |u| := by
  have hcs : |c * s| ≤ C * |s| := by
    calc
      |c * s| = |c| * |s| := abs_mul c s
      _ ≤ C * |s| := mul_le_mul_of_nonneg_right hc (abs_nonneg s)
  have hdu : |d * u| ≤ D * |u| := by
    calc
      |d * u| = |d| * |u| := abs_mul d u
      _ ≤ D * |u| := mul_le_mul_of_nonneg_right hd (abs_nonneg u)
  calc
    |c * s + d * u| ≤ |c * s| + |d * u| := abs_add_le _ _
    _ ≤ C * |s| + D * |u| := add_le_add hcs hdu

/-- The derivative of the affine residual readout with respect to x contains
the identity term.  This is the algebraic skip, not a bound on the full
network Jacobian or a proof against vanishing gradients. -/
theorem residual_affine_derivative (a : ℝ) :
    HasDerivAt (fun x : ℝ => x + a * x) (1 + a) 0 := by
  have h := (hasDerivAt_id (0 : ℝ)).add ((hasDerivAt_id (0 : ℝ)).const_mul a)
  have hfun : (fun x : ℝ => x + a * x) = id + fun y => a * id y := by
    funext x
    simp
  rw [hfun]
  simpa [mul_comm] using h

end

end SSMReadout
