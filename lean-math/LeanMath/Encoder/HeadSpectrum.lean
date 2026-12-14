import Mathlib

/-! # C304: Weyl/Wedin-type norm bounds for the dense-residual head

Mathlib provides `LinearMap.singularValues` but no Weyl/Wedin perturbation
lemma and no norm bounds for singular values.  The design in `math/dev.md`
§2.2.78 only needs two norm inequalities, formalized here for real inner
product spaces:

* `adjoint_stretch`: `(c - d) ‖y‖ ≤ ‖(P + D)† y‖` when `P P† = c² • id` and
  `‖D† y‖ ≤ d ‖y‖`.  This is the adjoint form of
  `σ_min(P + D) ≥ σ_min(P) - ‖D‖`, i.e. the Weyl-type rank-safety bound;
  `adjoint_injective` turns it into full row rank when `d < c`.
* `wedin_residual`: the component of `(P + D)† y` outside `range P†` is at most
  `d / (c - d)` times its norm, the norm form of the Wedin row-space bound.

They are **not** the full spectral Weyl inequality
(`|σ_i(A+B) - σ_i(A)| ≤ ‖B‖`) nor the full Wedin sin-Θ theorem, which remain
unformalized.  No claim about training benefit, identity recovery or numerics.
-/

noncomputable section

open scoped InnerProductSpace

namespace HeadSpectrum

variable {E F : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [FiniteDimensional ℝ F]

/-- `P` is a `c`-tight map: `P P† = c² • id`. -/
def Tight (P : E →ₗ[ℝ] F) (c : ℝ) : Prop :=
  P.comp (LinearMap.adjoint P) = (c ^ 2 : ℝ) • LinearMap.id

theorem tight_apply (P : E →ₗ[ℝ] F) {c : ℝ} (hP : Tight P c) (y : F) :
    P ((LinearMap.adjoint P) y) = (c ^ 2 : ℝ) • y := by
  have h := congrArg (fun f : F →ₗ[ℝ] F => f y) hP
  simpa [Tight, LinearMap.comp_apply] using h

/-- The adjoint of a `c`-tight map stretches every vector by exactly `c`. -/
theorem norm_adjoint_of_tight (P : E →ₗ[ℝ] F) {c : ℝ} (hc : 0 ≤ c)
    (hP : Tight P c) (y : F) :
    ‖(LinearMap.adjoint P) y‖ = c * ‖y‖ := by
  have h2 := tight_apply P hP y
  have hinner : ⟪y, y⟫_ℝ = ‖y‖ ^ 2 := by
    simpa using (inner_self_eq_norm_sq (𝕜 := ℝ) y)
  have hinner' : ⟪(LinearMap.adjoint P) y, (LinearMap.adjoint P) y⟫_ℝ =
      ‖(LinearMap.adjoint P) y‖ ^ 2 := by
    simpa using (inner_self_eq_norm_sq (𝕜 := ℝ) ((LinearMap.adjoint P) y))
  have hsq : ‖(LinearMap.adjoint P) y‖ ^ 2 = c ^ 2 * ‖y‖ ^ 2 := by
    calc ‖(LinearMap.adjoint P) y‖ ^ 2
        = ⟪(LinearMap.adjoint P) y, (LinearMap.adjoint P) y⟫_ℝ := hinner'.symm
      _ = ⟪y, P ((LinearMap.adjoint P) y)⟫_ℝ :=
          LinearMap.adjoint_inner_left P ((LinearMap.adjoint P) y) y
      _ = ⟪y, (c ^ 2 : ℝ) • y⟫_ℝ := by rw [h2]
      _ = c ^ 2 * ⟪y, y⟫_ℝ := by rw [real_inner_smul_right]
      _ = c ^ 2 * ‖y‖ ^ 2 := by rw [hinner]
  have hsqrt : ‖(LinearMap.adjoint P) y‖ = Real.sqrt (c ^ 2 * ‖y‖ ^ 2) := by
    rw [← hsq, Real.sqrt_sq (norm_nonneg _)]
  rw [hsqrt, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc,
    Real.sqrt_sq (norm_nonneg _)]

/-- The forward map of a `c`-tight map is also bounded by `c`. -/
theorem norm_apply_le_of_tight (P : E →ₗ[ℝ] F) {c : ℝ} (hc : 0 ≤ c)
    (hP : Tight P c) (x : E) : ‖P x‖ ≤ c * ‖x‖ := by
  have hinner : ⟪P x, P x⟫_ℝ = ‖P x‖ ^ 2 := by
    simpa using (inner_self_eq_norm_sq (𝕜 := ℝ) (P x))
  have h1 : ‖P x‖ ^ 2 = ⟪x, (LinearMap.adjoint P) (P x)⟫_ℝ := by
    calc ‖P x‖ ^ 2 = ⟪P x, P x⟫_ℝ := hinner.symm
      _ = ⟪x, (LinearMap.adjoint P) (P x)⟫_ℝ := by
          rw [LinearMap.adjoint_inner_right]
  have h2 : ⟪x, (LinearMap.adjoint P) (P x)⟫_ℝ ≤
      ‖x‖ * ‖(LinearMap.adjoint P) (P x)‖ :=
    le_trans (le_abs_self _) (abs_real_inner_le_norm x _)
  have h3 : ‖(LinearMap.adjoint P) (P x)‖ = c * ‖P x‖ :=
    norm_adjoint_of_tight P hc hP (P x)
  have h4 : ‖P x‖ ^ 2 ≤ c * ‖x‖ * ‖P x‖ := by
    rw [h3] at h2
    rw [← h1] at h2
    nlinarith [h2]
  rcases eq_or_lt_of_le (norm_nonneg (P x)) with h0 | hpos
  · rw [← h0]
    exact mul_nonneg hc (norm_nonneg x)
  · have hmul : ‖P x‖ * ‖P x‖ ≤ (c * ‖x‖) * ‖P x‖ := by nlinarith [h4]
    exact le_of_mul_le_mul_right hmul hpos

/-- Weyl-type stretch: the adjoint of `P + D` is at least `c - d` on every
vector, so `P + D` has full row rank whenever `d < c`. -/
theorem adjoint_stretch (P D : E →ₗ[ℝ] F) {c d : ℝ} (hc : 0 ≤ c)
    (hP : Tight P c) (hD : ∀ y, ‖(LinearMap.adjoint D) y‖ ≤ d * ‖y‖) (y : F) :
    (c - d) * ‖y‖ ≤ ‖(LinearMap.adjoint (P + D)) y‖ := by
  have hadd : (LinearMap.adjoint (P + D)) y =
      (LinearMap.adjoint P) y + (LinearMap.adjoint D) y := by simp
  rw [hadd]
  have h1 : ‖(LinearMap.adjoint P) y‖ = c * ‖y‖ := norm_adjoint_of_tight P hc hP y
  have h2 : ‖(LinearMap.adjoint D) y‖ ≤ d * ‖y‖ := hD y
  have htri : ‖(LinearMap.adjoint P) y‖ - ‖(LinearMap.adjoint D) y‖ ≤
      ‖(LinearMap.adjoint P) y + (LinearMap.adjoint D) y‖ := by
    have h := norm_add_le ((LinearMap.adjoint P) y + (LinearMap.adjoint D) y)
      (-((LinearMap.adjoint D) y))
    have heq : ((LinearMap.adjoint P) y + (LinearMap.adjoint D) y) +
        (-((LinearMap.adjoint D) y)) = (LinearMap.adjoint P) y := by abel
    rw [heq] at h
    have h' : ‖(LinearMap.adjoint P) y‖ ≤
        ‖(LinearMap.adjoint P) y + (LinearMap.adjoint D) y‖ +
          ‖(LinearMap.adjoint D) y‖ := by
      simpa using h
    linarith
  nlinarith [h1, h2, htri]

/-- Weyl-type rank safety: if the residual is below the base stretch scale, the
adjoint of `P + D` is injective, hence `P + D` has full row rank. -/
theorem adjoint_injective (P D : E →ₗ[ℝ] F) {c d : ℝ} (hc : 0 ≤ c) (hcd : d < c)
    (hP : Tight P c) (hD : ∀ y, ‖(LinearMap.adjoint D) y‖ ≤ d * ‖y‖) :
    Function.Injective (LinearMap.adjoint (P + D)) := by
  have hpos : 0 < c - d := by linarith
  intro y₁ y₂ h
  have hzero : (LinearMap.adjoint (P + D)) (y₁ - y₂) = 0 := by
    rw [map_sub, h, sub_self]
  have hnorm := adjoint_stretch P D hc hP hD (y₁ - y₂)
  rw [hzero, norm_zero] at hnorm
  have hle : (c - d) * ‖y₁ - y₂‖ ≤ 0 := by linarith
  have hnorm0 : ‖y₁ - y₂‖ = 0 := by
    nlinarith [norm_nonneg (y₁ - y₂), hpos, hle]
  exact sub_eq_zero.mp (norm_eq_zero.mp hnorm0)

/-- The orthogonal projector onto `range P†` for a tight `P`. -/
def proj (P : E →ₗ[ℝ] F) (c : ℝ) : E →ₗ[ℝ] E :=
  (c ^ 2)⁻¹ • (LinearMap.adjoint P).comp P

theorem proj_apply_adjoint (P : E →ₗ[ℝ] F) {c : ℝ} (hc : c ≠ 0)
    (hP : Tight P c) (y : F) :
    proj P c ((LinearMap.adjoint P) y) = (LinearMap.adjoint P) y := by
  have h2 := tight_apply P hP y
  simp only [proj, LinearMap.smul_apply, LinearMap.comp_apply]
  rw [h2, map_smul, smul_smul, inv_mul_cancel₀ (pow_ne_zero 2 hc), one_smul]

theorem proj_inner (P : E →ₗ[ℝ] F) (c : ℝ) (z w : E) :
    ⟪proj P c z, w⟫_ℝ = ⟪z, proj P c w⟫_ℝ := by
  simp only [proj, LinearMap.smul_apply, LinearMap.comp_apply]
  rw [real_inner_smul_left, real_inner_smul_right]
  congr 1
  rw [real_inner_comm w ((LinearMap.adjoint P) (P z))]
  rw [LinearMap.adjoint_inner_right, LinearMap.adjoint_inner_right]
  exact real_inner_comm (P z) (P w)

theorem proj_idem (P : E →ₗ[ℝ] F) {c : ℝ} (hc : c ≠ 0) (hP : Tight P c) (z : E) :
    proj P c (proj P c z) = proj P c z := by
  have h2 := tight_apply P hP (P z)
  simp only [proj, LinearMap.smul_apply, LinearMap.comp_apply]
  rw [LinearMap.map_smul, h2, LinearMap.map_smul, LinearMap.map_smul]
  simp only [smul_smul]
  have hc2 : (c ^ 2)⁻¹ * ((c ^ 2)⁻¹ * c ^ 2) = (c ^ 2)⁻¹ := by
    rw [inv_mul_cancel₀ (pow_ne_zero 2 hc), mul_one]
  rw [hc2]

/-- A tight projector is nonexpansive on its residual. -/
theorem residual_le (P : E →ₗ[ℝ] F) {c : ℝ} (hc : c ≠ 0) (hP : Tight P c) (z : E) :
    ‖z - proj P c z‖ ≤ ‖z‖ := by
  have horth : ⟪proj P c z, z - proj P c z⟫_ℝ = 0 := by
    rw [inner_sub_right]
    have h1 : ⟪proj P c z, proj P c z⟫_ℝ = ⟪z, proj P c z⟫_ℝ := by
      rw [proj_inner, proj_idem P hc hP z]
    rw [h1, real_inner_comm z (proj P c z)]
    ring
  have hz : z = proj P c z + (z - proj P c z) := by abel
  have hpy : ‖z‖ * ‖z‖ = ‖proj P c z‖ * ‖proj P c z‖ +
      ‖z - proj P c z‖ * ‖z - proj P c z‖ := by
    conv_lhs => rw [hz]
    exact norm_add_sq_eq_norm_sq_add_norm_sq_real horth
  have hsq : ‖z - proj P c z‖ ^ 2 ≤ ‖z‖ ^ 2 := by
    nlinarith [hpy, sq_nonneg (‖proj P c z‖)]
  have hle : ‖z - proj P c z‖ ≤ ‖z‖ := by
    have hroot := Real.sqrt_le_sqrt hsq
    simpa [Real.sqrt_sq (norm_nonneg _)] using hroot
  exact hle

/-- Wedin-type residual bound: the part of `(P + D)† y` outside `range P†` is
at most `d / (c - d)` times the norm of `(P + D)† y`. -/
theorem wedin_residual (P D : E →ₗ[ℝ] F) {c d : ℝ} (hc : 0 < c) (hd : 0 ≤ d)
    (hcd : d < c) (hP : Tight P c)
    (hD : ∀ y, ‖(LinearMap.adjoint D) y‖ ≤ d * ‖y‖) (y : F) :
    ‖(LinearMap.adjoint (P + D)) y - proj P c ((LinearMap.adjoint (P + D)) y)‖
      ≤ d / (c - d) * ‖(LinearMap.adjoint (P + D)) y‖ := by
  have hadd : (LinearMap.adjoint (P + D)) y =
      (LinearMap.adjoint P) y + (LinearMap.adjoint D) y := by simp
  have hproj : proj P c ((LinearMap.adjoint (P + D)) y) =
      (LinearMap.adjoint P) y + proj P c ((LinearMap.adjoint D) y) := by
    rw [hadd, map_add, proj_apply_adjoint P (ne_of_gt hc) hP y]
  have hres : (LinearMap.adjoint (P + D)) y - proj P c ((LinearMap.adjoint (P + D)) y)
      = (LinearMap.adjoint D) y - proj P c ((LinearMap.adjoint D) y) := by
    rw [hproj, hadd]
    abel
  rw [hres]
  have h1 : ‖(LinearMap.adjoint D) y - proj P c ((LinearMap.adjoint D) y)‖ ≤
      ‖(LinearMap.adjoint D) y‖ := residual_le P (ne_of_gt hc) hP _
  have h2 : ‖(LinearMap.adjoint D) y‖ ≤ d * ‖y‖ := hD y
  have h3 : (c - d) * ‖y‖ ≤ ‖(LinearMap.adjoint (P + D)) y‖ :=
    adjoint_stretch P D (le_of_lt hc) hP hD y
  have h4 : 0 < c - d := by linarith
  have h5 : d * ‖y‖ ≤ d / (c - d) * ‖(LinearMap.adjoint (P + D)) y‖ := by
    rw [div_mul_eq_mul_div, le_div_iff₀ h4]
    nlinarith [h3, hd]
  linarith

end HeadSpectrum
