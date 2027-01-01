import Mathlib

/-!
# 对称初始化下的一阶梯度退化（DEV §2.2.344 D-1）

对应 `math/dev.md` §2.2.344 的 D-1。本文件只形式化一阶代数结论，不涉及随机初始化测度、
AdamW/B=1 随机梯度、动量或训练收敛。

核心结论：
- `fderiv_comp_eq_of_invariant`：若损失 `L` 在线性等变 `T` 下不变且 `T θ₀ = θ₀`，
  则 `fderiv L θ₀ ∘ T = fderiv L θ₀`。
- `fderiv_apply_eq_zero_of_anti_invariant`：若还有 `T v = -v`，则沿 `v` 的方向导数为 0。
- `fderiv_comp_eq_of_group_invariant`：对群作用逐元素成立。
- `gradient_fixed_of_isometry`：实 Hilbert 空间且 `T` 为线性等距时，`T (∇L θ₀) = ∇L θ₀`。
- `gradient_descent_step_fixed_of_symmetric`：对称初始化在一步梯度下降后仍落在 `Fix(T)`，
  即确定性一阶梯度下降不会自发破缺对称性。
- `gradient_zero_at_origin_of_even`：偶损失 `L (-x) = L x` 在原点梯度为 0。
- `fix_submodule_ne_top_of_ne_refl`：非恒等线性等变的固定子空间是真子空间。
- `fixed_point_not_escape_first_order`：固定点沿反不变方向的一阶更新为 0。
-/

namespace SymmetricInitGradient

open scoped Gradient InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E]

section Normed

variable [NormedSpace ℝ E]

/-- 不变损失在固定点的 Fréchet 导数在对称群作用下不变：
`(fderiv L θ₀) ∘ T = fderiv L θ₀`。 -/
theorem fderiv_comp_eq_of_invariant
    (L : E → ℝ) (T : E ≃L[ℝ] E)
    (hL : ∀ x, L (T x) = L x) (θ₀ : E) (hfix : T θ₀ = θ₀)
    (hdiff : DifferentiableAt ℝ L θ₀) :
    (fderiv ℝ L θ₀).comp (T : E →L[ℝ] E) = fderiv ℝ L θ₀ := by
  have hcomp : HasFDerivAt (fun x => L (T x))
      ((fderiv ℝ L (T θ₀)).comp (T : E →L[ℝ] E)) θ₀ := by
    exact HasFDerivAt.comp θ₀ (by simpa [hfix] using hdiff.hasFDerivAt)
      (T.hasFDerivAt (x := θ₀))
  have hfun : (fun x ↦ L (T x)) = L := funext hL
  rw [hfix] at hcomp
  have hcomp' : HasFDerivAt L ((fderiv ℝ L θ₀).comp (T : E →L[ℝ] E)) θ₀ := by
    rwa [hfun] at hcomp
  exact hcomp'.unique hdiff.hasFDerivAt

/-- 固定点处沿 `T`-不变方向的方向导数相等。 -/
theorem fderiv_apply_eq_of_invariant
    (L : E → ℝ) (T : E ≃L[ℝ] E)
    (hL : ∀ x, L (T x) = L x) (θ₀ : E) (hfix : T θ₀ = θ₀)
    (hdiff : DifferentiableAt ℝ L θ₀) (v : E) :
    fderiv ℝ L θ₀ (T v) = fderiv ℝ L θ₀ v := by
  have h := fderiv_comp_eq_of_invariant L T hL θ₀ hfix hdiff
  exact congrArg (fun f : E →L[ℝ] ℝ => f v) h

/-- 若 `T v = -v`，固定点处沿反不变方向的一阶（方向）导数为 0。 -/
theorem fderiv_apply_eq_zero_of_anti_invariant
    (L : E → ℝ) (T : E ≃L[ℝ] E)
    (hL : ∀ x, L (T x) = L x) (θ₀ : E) (hfix : T θ₀ = θ₀)
    (hdiff : DifferentiableAt ℝ L θ₀) (v : E) (hv : T v = -v) :
    fderiv ℝ L θ₀ v = 0 := by
  have h := fderiv_apply_eq_of_invariant L T hL θ₀ hfix hdiff v
  rw [hv, map_neg] at h
  have hx : fderiv ℝ L θ₀ v = -fderiv ℝ L θ₀ v := h.symm
  have h2 : fderiv ℝ L θ₀ v + fderiv ℝ L θ₀ v = 0 := by
    have hleft : fderiv ℝ L θ₀ v + fderiv ℝ L θ₀ v =
        (-fderiv ℝ L θ₀ v) + fderiv ℝ L θ₀ v := congrArg (fun w => w + fderiv ℝ L θ₀ v) hx
    exact hleft.trans (neg_add_cancel (fderiv ℝ L θ₀ v))
  have h3 : (2 : ℝ) • fderiv ℝ L θ₀ v = 0 := by
    simpa [two_smul] using h2
  exact (smul_eq_zero.mp h3).resolve_left two_ne_zero

/-- 群不变损失在固定点的 Fréchet 导数在群作用下不变。 -/
theorem fderiv_comp_eq_of_group_invariant
    {G : Type*} [Group G]
    (ρ : G → E ≃L[ℝ] E) (L : E → ℝ)
    (hL : ∀ (g : G) (x : E), L (ρ g x) = L x) (θ₀ : E)
    (hfix : ∀ g : G, ρ g θ₀ = θ₀)
    (hdiff : DifferentiableAt ℝ L θ₀) (g : G) :
    (fderiv ℝ L θ₀).comp ((ρ g : E ≃L[ℝ] E) : E →L[ℝ] E) = fderiv ℝ L θ₀ :=
  fderiv_comp_eq_of_invariant L (ρ g) (hL g) θ₀ (hfix g) hdiff

/-- 固定点沿群元素的 `-1` 特征方向（`ρ g v = -v`）一阶方向导数为 0。 -/
theorem fderiv_apply_eq_zero_of_group_anti_invariant
    {G : Type*} [Group G]
    (ρ : G → E ≃L[ℝ] E) (L : E → ℝ)
    (hL : ∀ (g : G) (x : E), L (ρ g x) = L x) (θ₀ : E)
    (hfix : ∀ g : G, ρ g θ₀ = θ₀)
    (hdiff : DifferentiableAt ℝ L θ₀) (g : G) (v : E) (hv : ρ g v = -v) :
    fderiv ℝ L θ₀ v = 0 :=
  fderiv_apply_eq_zero_of_anti_invariant L (ρ g) (hL g) θ₀ (hfix g) hdiff v hv

end Normed

section Hilbert

variable [InnerProductSpace ℝ E] [CompleteSpace E]

/-- 线性等距对称下的固定点梯度不变：若 `T` 保持内积且 `T θ₀ = θ₀`、`L ∘ T = L`，
则 `T (∇L θ₀) = ∇L θ₀`。 -/
theorem gradient_fixed_of_isometry
    (L : E → ℝ) (T : E ≃L[ℝ] E)
    (hT : ∀ x y : E, ⟪T x, T y⟫_ℝ = ⟪x, y⟫_ℝ)
    (hL : ∀ x, L (T x) = L x) (θ₀ : E) (hfix : T θ₀ = θ₀)
    (hdiff : DifferentiableAt ℝ L θ₀) :
    T (∇ L θ₀) = ∇ L θ₀ := by
  apply ext_inner_right ℝ
  intro w
  have hTw : ⟪T (∇ L θ₀), w⟫_ℝ = ⟪∇ L θ₀, T.symm w⟫_ℝ := by
    have h := hT (∇ L θ₀) (T.symm w)
    simpa using h
  have hder : fderiv ℝ L θ₀ w = fderiv ℝ L θ₀ (T.symm w) := by
    have h := fderiv_apply_eq_of_invariant L T hL θ₀ hfix hdiff (T.symm w)
    simpa using h
  have hinner : ⟪∇ L θ₀, w⟫_ℝ = ⟪∇ L θ₀, T.symm w⟫_ℝ := by
    simpa [toDual_gradient] using hder
  calc
    ⟪T (∇ L θ₀), w⟫_ℝ = ⟪∇ L θ₀, T.symm w⟫_ℝ := hTw
    _ = ⟪∇ L θ₀, w⟫_ℝ := hinner.symm

/-- 对称初始化的一步梯度下降仍在 `Fix(T)` 中：确定性一阶更新不会自发破缺等距对称性。 -/
theorem gradient_descent_step_fixed_of_symmetric
    (L : E → ℝ) (T : E ≃L[ℝ] E)
    (hT : ∀ x y : E, ⟪T x, T y⟫_ℝ = ⟪x, y⟫_ℝ)
    (hL : ∀ x, L (T x) = L x) (θ₀ : E) (hfix : T θ₀ = θ₀)
    (hdiff : DifferentiableAt ℝ L θ₀) (η : ℝ) :
    T (θ₀ - η • ∇ L θ₀) = θ₀ - η • ∇ L θ₀ := by
  have hg : T (∇ L θ₀) = ∇ L θ₀ :=
    gradient_fixed_of_isometry L T hT hL θ₀ hfix hdiff
  calc
    T (θ₀ - η • ∇ L θ₀) = T θ₀ - η • T (∇ L θ₀) := by
      rw [map_sub, map_smul]
    _ = θ₀ - η • ∇ L θ₀ := by rw [hfix, hg]

/-- 固定点沿 `-1` 特征方向的一阶梯度下降分量是 0（不会沿该方向离开固定点）。 -/
theorem gradient_descent_anti_invariant_component_zero
    (L : E → ℝ) (T : E ≃L[ℝ] E)
    (hT : ∀ x y : E, ⟪T x, T y⟫_ℝ = ⟪x, y⟫_ℝ)
    (hL : ∀ x, L (T x) = L x) (θ₀ : E) (hfix : T θ₀ = θ₀)
    (hdiff : DifferentiableAt ℝ L θ₀) (v : E) (hv : T v = -v) (η : ℝ) :
    ⟪θ₀ - η • ∇ L θ₀, v⟫_ℝ = ⟪θ₀, v⟫_ℝ := by
  have hg : T (∇ L θ₀) = ∇ L θ₀ :=
    gradient_fixed_of_isometry L T hT hL θ₀ hfix hdiff
  have hgrad_v : ⟪∇ L θ₀, v⟫_ℝ = 0 := by
    have h := fderiv_apply_eq_zero_of_anti_invariant L T hL θ₀ hfix hdiff v hv
    simpa [toDual_gradient] using h
  simp [inner_sub_left, inner_smul_left, hgrad_v]

/-- 偶损失 `L (-x) = L x` 在原点梯度为 0。 -/
theorem gradient_zero_at_origin_of_even
    (L : E → ℝ) (hL : ∀ x, L (-x) = L x)
    (hdiff : DifferentiableAt ℝ L 0) :
    ∇ L 0 = 0 := by
  let T : E ≃L[ℝ] E := ContinuousLinearEquiv.neg ℝ
  have hT : ∀ x y : E, ⟪T x, T y⟫_ℝ = ⟪x, y⟫_ℝ := by
    intro x y
    change ⟪-x, -y⟫_ℝ = ⟪x, y⟫_ℝ
    simp
  have hL' : ∀ x, L (T x) = L x := by
    intro x
    change L (-x) = L x
    exact hL x
  have hfix : T (0 : E) = 0 := by simp [T]
  have hg : T (∇ L 0) = ∇ L 0 :=
    gradient_fixed_of_isometry L T hT hL' 0 hfix hdiff
  have hneg : -∇ L 0 = ∇ L 0 := by
    simpa [T] using hg
  have h3 : (2 : ℝ) • ∇ L 0 = 0 := by
    have h2 : ∇ L 0 + ∇ L 0 = 0 := by
      calc
        ∇ L 0 + ∇ L 0 = (-∇ L 0) + ∇ L 0 := by
          exact congrArg (fun w => w + ∇ L 0) hneg.symm
        _ = 0 := neg_add_cancel (∇ L 0)
    simpa [two_smul] using h2
  exact (smul_eq_zero.mp h3).resolve_left two_ne_zero

end Hilbert

section NormedBottom

variable [NormedSpace ℝ E]

/-- 非恒等线性等变的固定子空间是真子空间（随机初始化偏离该子空间的条件入口；
本文件不形式化连续分布测度）。 -/
theorem fix_submodule_ne_top_of_ne_refl
    (T : E ≃L[ℝ] E) (hT : T ≠ ContinuousLinearEquiv.refl ℝ E) :
    LinearMap.ker ((T : E →L[ℝ] E).toLinearMap - (LinearMap.id : E →ₗ[ℝ] E)) ≠ ⊤ := by
  intro htop
  apply hT
  ext x
  have hx : x ∈ LinearMap.ker ((T : E →L[ℝ] E).toLinearMap - (LinearMap.id : E →ₗ[ℝ] E)) := by
    rw [htop]
    exact Submodule.mem_top
  have hx0 : ((T : E →L[ℝ] E).toLinearMap - (LinearMap.id : E →ₗ[ℝ] E)) x = 0 := hx
  simp only [LinearMap.sub_apply, LinearMap.id_apply, ContinuousLinearMap.coe_coe] at hx0
  exact sub_eq_zero.mp hx0

/-- 固定点沿反不变方向的一阶方向导数为 0（`fixed_point_not_escape_first_order` 的
直接别名，便于与 DEV D-1 条目对应）。 -/
theorem fixed_point_not_escape_first_order
    (L : E → ℝ) (T : E ≃L[ℝ] E)
    (hL : ∀ x, L (T x) = L x) (θ₀ : E) (hfix : T θ₀ = θ₀)
    (hdiff : DifferentiableAt ℝ L θ₀) (v : E) (hv : T v = -v) :
    fderiv ℝ L θ₀ v = 0 :=
  fderiv_apply_eq_zero_of_anti_invariant L T hL θ₀ hfix hdiff v hv

end NormedBottom

section MLPPermutation

/-- 单隐层逐点激活 MLP 的标量输出（用于审计 MJEPA 中 MLP hidden-unit 置换对称）。 -/
def mlpEval (D H O : ℕ) (φ : ℝ → ℝ)
    (W1 : Fin H → Fin D → ℝ) (b1 : Fin H → ℝ)
    (W2 : Fin O → Fin H → ℝ) (b2 : Fin O → ℝ)
    (x : Fin D → ℝ) (o : Fin O) : ℝ :=
  b2 o + ∑ i : Fin H, W2 o i * φ (b1 i + ∑ j : Fin D, W1 i j * x j)

/-- 对任意隐层置换 `σ`，同时置换 `W1` 行、`b1` 与 `W2` 列（同向索引）后，
MLP 逐点输出完全不变；因此对任意下游损失/读出/权重衰减（在参数被等距置换时）
总损失也不变。 -/
theorem mlpEval_perm_invariant (D H O : ℕ) (φ : ℝ → ℝ)
    (W1 : Fin H → Fin D → ℝ) (b1 : Fin H → ℝ)
    (W2 : Fin O → Fin H → ℝ) (b2 : Fin O → ℝ) (x : Fin D → ℝ)
    (σ : Equiv.Perm (Fin H)) (o : Fin O) :
    mlpEval D H O φ (fun i j => W1 (σ i) j) (fun i => b1 (σ i))
        (fun o i => W2 o (σ i)) b2 x o =
      mlpEval D H O φ W1 b1 W2 b2 x o := by
  unfold mlpEval
  congr 1
  let f : Fin H → ℝ := fun i =>
    W2 o i * φ (b1 i + ∑ j : Fin D, W1 i j * x j)
  have h := Equiv.sum_comp σ f
  calc
    (∑ i : Fin H, W2 o (σ i) * φ (b1 (σ i) +
        ∑ j : Fin D, W1 (σ i) j * x j)) = ∑ i : Fin H, f (σ i) := by
      rfl
    _ = ∑ i : Fin H, f i := h

end MLPPermutation

section D1B

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

/-- D-1(b) 方向证书：任意方向的方向导数绝对值受梯度范数控制，
`|D_v L(x)| ≤ ‖∇L(x)‖ ‖v‖`（D-1.3 中 Riesz 表示 + 算子范数）。 -/
theorem abs_fderiv_le_norm_gradient (L : E → ℝ) (x v : E) :
    |fderiv ℝ L x v| ≤ ‖∇ L x‖ * ‖v‖ := by
  have hnorm : ‖fderiv ℝ L x‖ = ‖∇ L x‖ := by
    have h := (InnerProductSpace.toDual ℝ E).norm_map (∇ L x)
    simpa [toDual_gradient] using h
  have h1 : ‖fderiv ℝ L x v‖ ≤ ‖fderiv ℝ L x‖ * ‖v‖ :=
    (fderiv ℝ L x).le_opNorm v
  rw [hnorm] at h1
  simpa [Real.norm_eq_abs] using h1

/-- 一维偶二次模型 `L(u)=c u²/2` 的梯度（导数）为 `c u`。 -/
theorem hasDerivAt_quad (c u : ℝ) :
    HasDerivAt (fun x : ℝ => (c / 2) * x ^ 2) (c * u) u := by
  have h : HasDerivAt (fun x : ℝ => x ^ 2) (2 * u) u := by
    simpa using hasDerivAt_pow 2 u
  have h2 := h.const_mul (c / 2)
  convert h2 using 1
  ring

/-- 正曲率 c>0 时，对称固定点(0)邻域的 GD 步 `u ↦ (1-ηc)u` 收缩：
非零梯度/扰动可以存在，但返回对称固定点，不能“逃逸”。 -/
theorem quadratic_gd_contracts {c η u : ℝ} (hc : 0 < c) (hη : 0 < η) (hη2 : η < 2 / c)
    (hu : u ≠ 0) :
    |(1 - η * c) * u| < |u| := by
  have h2 : η * c < 2 := (lt_div_iff₀ hc).mp hη2
  have hpos : 0 < η * c := mul_pos hη hc
  have hfac : |1 - η * c| < 1 := by
    rw [abs_lt]
    constructor <;> linarith
  have huabs : 0 < |u| := abs_pos.mpr hu
  have := mul_lt_mul_of_pos_right hfac huabs
  simpa [abs_mul] using this

/-- 负曲率 c<0 时，对称固定点(0)邻域的非零扰动在 GD 步下严格增大
（一维“逃逸”见证；核心反例：正曲率或零梯度时非零梯度不足以保证逃逸）。 -/
theorem quadratic_gd_expands {c η u : ℝ} (hc : c < 0) (hη : 0 < η) (hu : u ≠ 0) :
    |u| < |(1 - η * c) * u| := by
  have hfac : 1 < 1 - η * c := by
    have : 0 < η * (-c) := mul_pos hη (by linarith)
    linarith
  have habs : 1 < |1 - η * c| := by
    have hpos : 0 < 1 - η * c := by linarith
    simpa [abs_of_pos hpos] using hfac
  have huabs : 0 < |u| := abs_pos.mpr hu
  have := mul_lt_mul_of_pos_right habs huabs
  simpa [abs_mul] using this

end D1B

section Hessian

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

/-- 一般点（非固定点）的不变损失链式关系：
`(fderiv L (T x)) ∘ T = fderiv L x`。 -/
theorem fderiv_comp_eq_of_invariant_at
    (L : E → ℝ) (T : E ≃L[ℝ] E)
    (hL : ∀ x, L (T x) = L x) (x : E)
    (hdiff : DifferentiableAt ℝ L (T x)) :
    (fderiv ℝ L (T x)).comp (T : E →L[ℝ] E) = fderiv ℝ L x := by
  have hcomp : HasFDerivAt (fun y => L (T y))
      ((fderiv ℝ L (T x)).comp (T : E →L[ℝ] E)) x := by
    exact HasFDerivAt.comp x hdiff.hasFDerivAt (T.hasFDerivAt (x := x))
  have hfun : (fun y => L (T y)) = L := funext hL
  rw [hfun] at hcomp
  have hx : DifferentiableAt ℝ L x := hcomp.differentiableAt
  exact hcomp.unique hx.hasFDerivAt

/-- 等距对称下梯度在整个空间等变：`T (∇L x) = ∇L (T x)`。 -/
theorem gradient_equivariant_of_isometry
    (L : E → ℝ) (T : E ≃L[ℝ] E)
    (hT : ∀ x y : E, ⟪T x, T y⟫_ℝ = ⟪x, y⟫_ℝ)
    (hL : ∀ x, L (T x) = L x) (x : E)
    (hdiff : DifferentiableAt ℝ L (T x)) :
    T (∇ L x) = ∇ L (T x) := by
  apply ext_inner_right ℝ
  intro w
  have hTw : ⟪T (∇ L x), w⟫_ℝ = ⟪∇ L x, T.symm w⟫_ℝ := by
    have h := hT (∇ L x) (T.symm w)
    simpa using h
  have hder : fderiv ℝ L (T x) w = fderiv ℝ L x (T.symm w) := by
    have h := congrArg (fun f : E →L[ℝ] ℝ => f (T.symm w))
      (fderiv_comp_eq_of_invariant_at L T hL x hdiff)
    simpa using h
  have hinner : ⟪∇ L (T x), w⟫_ℝ = ⟪∇ L x, T.symm w⟫_ℝ := by
    simpa [toDual_gradient] using hder
  calc
    ⟪T (∇ L x), w⟫_ℝ = ⟪∇ L x, T.symm w⟫_ℝ := hTw
    _ = ⟪∇ L (T x), w⟫_ℝ := hinner.symm

/-- 固定点处 Hessian `H = fderiv (∇L) θ₀` 与等距对称交换：
`T ∘ H = H ∘ T`。 -/
theorem hessian_commutes_of_isometry
    (L : E → ℝ) (T : E ≃L[ℝ] E)
    (hT : ∀ x y : E, ⟪T x, T y⟫_ℝ = ⟪x, y⟫_ℝ)
    (hL : ∀ x, L (T x) = L x) (θ₀ : E) (hfix : T θ₀ = θ₀)
    (hdiff : ∀ x, DifferentiableAt ℝ L x)
    (hgrad : DifferentiableAt ℝ (fun x => ∇ L x) θ₀) :
    (T : E →L[ℝ] E).comp (fderiv ℝ (fun x => ∇ L x) θ₀) =
      (fderiv ℝ (fun x => ∇ L x) θ₀).comp (T : E →L[ℝ] E) := by
  let G : E → E := fun x => ∇ L x
  let H : E →L[ℝ] E := fderiv ℝ G θ₀
  have hGfun : (fun x => T (G x)) = (fun x => G (T x)) := by
    funext x
    exact gradient_equivariant_of_isometry L T hT hL x (hdiff (T x))
  have hleft : HasFDerivAt (fun x => T (G x)) ((T : E →L[ℝ] E).comp H) θ₀ := by
    exact HasFDerivAt.comp θ₀ (T.hasFDerivAt (x := G θ₀)) hgrad.hasFDerivAt
  have hright : HasFDerivAt (fun x => G (T x))
      (H.comp (T : E →L[ℝ] E)) θ₀ := by
    have hGD : HasFDerivAt G H (T θ₀) := by
      simpa [hfix] using hgrad.hasFDerivAt
    exact HasFDerivAt.comp θ₀ hGD (T.hasFDerivAt (x := θ₀))
  have hright' : HasFDerivAt (fun x => T (G x)) (H.comp (T : E →L[ℝ] E)) θ₀ := by
    rw [hGfun]
    exact hright
  exact hleft.unique hright'

/-- Hessian 保持反不变特征空间：若 `T u = -u`，则 `T (H u) = -H u`，
即反不变扰动方向上的 Hessian 块映射回反不变子空间。 -/
theorem hessian_anti_invariant
    (L : E → ℝ) (T : E ≃L[ℝ] E)
    (hT : ∀ x y : E, ⟪T x, T y⟫_ℝ = ⟪x, y⟫_ℝ)
    (hL : ∀ x, L (T x) = L x) (θ₀ : E) (hfix : T θ₀ = θ₀)
    (hdiff : ∀ x, DifferentiableAt ℝ L x)
    (hgrad : DifferentiableAt ℝ (fun x => ∇ L x) θ₀)
    (u : E) (hu : T u = -u) :
    T (fderiv ℝ (fun x => ∇ L x) θ₀ u) =
      - fderiv ℝ (fun x => ∇ L x) θ₀ u := by
  have hcomm := hessian_commutes_of_isometry L T hT hL θ₀ hfix hdiff hgrad
  have h := congrArg (fun f : E →L[ℝ] E => f u) hcomm
  simp only [ContinuousLinearMap.comp_apply] at h
  calc
    T (fderiv ℝ (fun x => ∇ L x) θ₀ u) =
        (fderiv ℝ (fun x => ∇ L x) θ₀) (T u) := h
    _ = (fderiv ℝ (fun x => ∇ L x) θ₀) (-u) := by rw [hu]
    _ = - (fderiv ℝ (fun x => ∇ L x) θ₀ u) := by rw [map_neg]

end Hessian

end SymmetricInitGradient
