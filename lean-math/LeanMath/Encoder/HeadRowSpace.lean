import Mathlib

/-! # C304: learnable text-head row space (Scheme A)

Finite-dimensional statements used by `math/dev.md` §2.2.78:

* `rowSpace_mul_le`: rows of `A * B` lie in the row space of `B`;
* `rowSpace_mul_of_isUnit_det`: an invertible left factor does not change the
  row space, so a left factor only carries the output metric;
* `rowSpace_add_lowrank_le`: the current `P + U Vᵀ` family stays inside
  `rowSpace P ⊔ rowSpace Vᵀ`;
* `ker_inf_le_ker` and `rank_threshold`: a generic target row space forces
  `r ≥ d_z` for that family;
* `zero_residual_eq_base`: `Δ = 0` reproduces the base head exactly.

These are finite linear-algebra facts only.  They do not prove training
benefit, identity recovery, autograd behaviour, optimizer semantics, GPU cost
or checkpoint restoration.
-/

namespace HeadRowSpace

open Matrix

variable {K : Type*} [Field K]
variable {m n r : Type*} [Fintype m] [Fintype n] [Fintype r]
  [DecidableEq m] [DecidableEq n] [DecidableEq r]

/-- Row space of a matrix: the span of its rows. -/
def rowSpace (A : Matrix m n K) : Submodule K (n → K) :=
  Submodule.span K (Set.range A.row)

theorem row_mem_rowSpace (A : Matrix m n K) (i : m) : A.row i ∈ rowSpace A :=
  Submodule.subset_span ⟨i, rfl⟩

/-- The rows of `A * B` are linear combinations of the rows of `B`. -/
theorem rowSpace_mul_le (A : Matrix m n K) (B : Matrix n r K) :
    rowSpace (A * B) ≤ rowSpace B := by
  rw [rowSpace, Submodule.span_le]
  rintro _ ⟨i, rfl⟩
  have h : (A * B).row i = ∑ j, A i j • B.row j := by
    ext k
    simp [Matrix.row, Matrix.mul_apply, Finset.sum_apply]
  rw [h]
  exact Submodule.sum_mem _ fun j _ => Submodule.smul_mem _ _ (row_mem_rowSpace B j)

/-- An invertible left factor leaves the row space unchanged. -/
theorem rowSpace_mul_of_isUnit_det (A : Matrix m m K) (B : Matrix m n K)
    (hA : IsUnit A.det) : rowSpace (A * B) = rowSpace B := by
  refine le_antisymm (rowSpace_mul_le A B) ?_
  have h : B = A⁻¹ * (A * B) := by
    rw [← Matrix.mul_assoc, Matrix.nonsing_inv_mul A hA, Matrix.one_mul]
  have hle := rowSpace_mul_le A⁻¹ (A * B)
  rwa [← h] at hle

/-- Row space of a sum is contained in the supremum of the two row spaces. -/
theorem rowSpace_add_le (A B : Matrix m n K) :
    rowSpace (A + B) ≤ rowSpace A ⊔ rowSpace B := by
  rw [rowSpace, Submodule.span_le]
  rintro _ ⟨i, rfl⟩
  have h : (A + B).row i = A.row i + B.row i := by
    ext k
    simp [Matrix.row, Matrix.add_apply]
  rw [h]
  exact Submodule.add_mem_sup (row_mem_rowSpace A i) (row_mem_rowSpace B i)

/-- The low-rank residual family stays inside `rowSpace P ⊔ rowSpace Vᵀ`. -/
theorem rowSpace_add_lowrank_le (P : Matrix m n K) (U : Matrix m r K)
    (V : Matrix n r K) :
    rowSpace (P + U * Vᵀ) ≤ rowSpace P ⊔ rowSpace Vᵀ := by
  refine le_trans (rowSpace_add_le P (U * Vᵀ)) (sup_le ?_ ?_)
  · exact le_sup_left
  · exact le_trans (rowSpace_mul_le U Vᵀ) le_sup_right

/-- A row space is spanned by at most `card m` rows. -/
theorem finrank_rowSpace_le_card (A : Matrix m n K) :
    Module.finrank K (rowSpace A) ≤ Fintype.card m := by
  have hfin : (Set.range A.row).Finite := Set.finite_range A.row
  haveI : Fintype (Set.range A.row) := hfin.fintype
  have h1 : Module.finrank K (rowSpace A) ≤ (Set.range A.row).toFinset.card := by
    rw [rowSpace]
    exact finrank_span_le_card (Set.range A.row)
  have h2 : (Set.range A.row).toFinset.card ≤ Fintype.card m := by
    rw [Set.toFinset_card]
    exact Fintype.card_range_le A.row
  exact le_trans h1 h2

/-- `ker W ⊓ ker Vᵀ` lies in `ker P` for `W = P + U Vᵀ`. -/
theorem ker_inf_le_ker (P : Matrix m n K) (U : Matrix m r K) (V : Matrix n r K) :
    LinearMap.ker (Matrix.toLin' (P + U * Vᵀ)) ⊓ LinearMap.ker (Matrix.toLin' Vᵀ)
      ≤ LinearMap.ker (Matrix.toLin' P) := by
  intro x hx
  rw [Submodule.mem_inf] at hx
  obtain ⟨hxW, hxV⟩ := hx
  simp only [LinearMap.mem_ker, Matrix.toLin'_apply] at hxW hxV ⊢
  have h : (P + U * Vᵀ).mulVec x = P.mulVec x + U.mulVec (Vᵀ.mulVec x) := by
    rw [Matrix.add_mulVec, ← Matrix.mulVec_mulVec (v := x) (M := U) (N := Vᵀ)]
  rw [h, hxV, Matrix.mulVec_zero, add_zero] at hxW
  exact hxW

/-- Generic-position threshold: if the overlap of the two kernels has the
generic dimension `n - 2 d_z`, the residual rank must reach `d_z`. -/
theorem rank_threshold {n dz rk : ℕ}
    (P : Matrix (Fin dz) (Fin n) K) (U : Matrix (Fin dz) (Fin rk) K)
    (V : Matrix (Fin n) (Fin rk) K)
    (hW : Module.finrank K (LinearMap.range (Matrix.toLin' (P + U * Vᵀ))) = dz)
    (hV : Module.finrank K (LinearMap.range (Matrix.toLin' Vᵀ)) = rk)
    (hGP : Module.finrank K ↥((LinearMap.ker (Matrix.toLin' P) : Submodule K (Fin n → K)) ⊓
        (LinearMap.ker (Matrix.toLin' (P + U * Vᵀ)) : Submodule K (Fin n → K))) = n - 2 * dz)
    (hn : 2 * dz ≤ n) :
    dz ≤ rk := by
  have hdimW : Module.finrank K (LinearMap.ker (Matrix.toLin' (P + U * Vᵀ))) = n - dz := by
    have h := LinearMap.finrank_range_add_finrank_ker (Matrix.toLin' (P + U * Vᵀ))
    rw [Module.finrank_fintype_fun_eq_card, Fintype.card_fin, hW] at h
    omega
  have hdimV : Module.finrank K (LinearMap.ker (Matrix.toLin' Vᵀ)) = n - rk := by
    have h := LinearMap.finrank_range_add_finrank_ker (Matrix.toLin' Vᵀ)
    rw [Module.finrank_fintype_fun_eq_card, Fintype.card_fin, hV] at h
    omega
  let W := Matrix.toLin' (P + U * Vᵀ)
  let Vt := Matrix.toLin' Vᵀ
  have hdimW' : Module.finrank K ↥(LinearMap.ker W) = n - dz := by
    dsimp [W]
    exact hdimW
  have hdimV' : Module.finrank K ↥(LinearMap.ker Vt) = n - rk := by
    dsimp [Vt]
    exact hdimV
  have hsum := Submodule.finrank_sup_add_finrank_inf_eq (LinearMap.ker W) (LinearMap.ker Vt)
  rw [hdimW', hdimV'] at hsum
  have hsup : Module.finrank K ↥((LinearMap.ker W ⊔ LinearMap.ker Vt : Submodule K (Fin n → K))) ≤ n := by
    have h := Submodule.finrank_mono
      (le_top : (LinearMap.ker W ⊔ LinearMap.ker Vt : Submodule K (Fin n → K)) ≤ ⊤)
    simpa [Module.finrank_fintype_fun_eq_card, Fintype.card_fin] using h
  have hle : Module.finrank K ↥((LinearMap.ker W ⊓ LinearMap.ker Vt : Submodule K (Fin n → K))) ≤ n - 2 * dz := by
    have hmono := Submodule.finrank_mono
      (le_inf (ker_inf_le_ker P U V)
        (inf_le_left : (LinearMap.ker W ⊓ LinearMap.ker Vt : Submodule K (Fin n → K)) ≤ LinearMap.ker W))
    have hGP' : Module.finrank K ↥((LinearMap.ker (Matrix.toLin' P) ⊓ LinearMap.ker W : Submodule K (Fin n → K))) = n - 2 * dz := hGP
    exact le_trans hmono (le_of_eq hGP')
  have hB : n - dz - rk ≤
      Module.finrank K ↥((LinearMap.ker W ⊓ LinearMap.ker Vt : Submodule K (Fin n → K))) := by
    omega
  omega

/-- Zero residual reproduces the base head. -/
theorem zero_residual_eq_base (P : Matrix m n K) :
    P + (0 : Matrix m r K) * (0 : Matrix n r K)ᵀ = P := by
  simp

theorem rowSpace_zero_residual (P : Matrix m n K) :
    rowSpace (P + (0 : Matrix m r K) * (0 : Matrix n r K)ᵀ) = rowSpace P := by
  rw [zero_residual_eq_base]

end HeadRowSpace
