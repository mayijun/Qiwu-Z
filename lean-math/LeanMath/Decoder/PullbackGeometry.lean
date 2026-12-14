/-
§4.1.10 P1.9 的线性代数核心：读出拉回度量的纤维平坦性。

对应 math.md §4.1.10（DEV）的 P1.1–P1.5 与 P1.9 (a)–(g)：

    G = Jᵀ J，⟨u,v⟩_G = ⟪J u, J v⟫                      （拉回形式）
    G|_V 正定，V = (ker J)ᗮ                               （P1.1）
    ker J 恰是 G 的根：纤维方向长度为零                     （P1.3 / P1.9(g)）
    (ker J)ᗮ = range J.adjoint                            （P1.9(f)）
    J|_V : V → range J 单射、维数相等 ⇒ 双射               （P1.9(d)）
    ⟪u,v⟫_G = ⟪J u, J v⟫ ⇒ 线性等距                       （P1.9(e)）
    Γ ≡ 0（平移不变度量的 Koszul 形式为零）                 （P1.9(h) 代数部分）

本文件只证有限维实内积空间上的代数与一阶结论。**不证**：
- `Γ ≡ 0 ⇒ 测地线方程 γ'' = 0 ⇒ 解唯一 ⇒ 指数映射是整体微分同胚` 的 ODE 部分：
  当前 Mathlib（v4.36.0）没有仿射联络 / 测地线 / 指数映射 API
  （`Geometry/Manifold/Riemannian/` 只有 `PathELength` 与 `riemannianEDist`），
  本文件只证「直线满足退化后的测地线方程」与「`v ↦ p + v` 是双射」；
- `riemannianEDist p q = ‖q - p‖`（需要曲线长度下界，即积分形式的三角不等式）；
- z 依赖 Jacobian 的分布曲率、非完整性与 holonomy；
- 支撑流形 M = supp p_Z 的曲率。
-/

import Mathlib

noncomputable section

set_option linter.unusedSectionVars false

open Module
open scoped RealInnerProductSpace

namespace PullbackGeometry

variable {E F : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [FiniteDimensional ℝ F]

/-! ## 1. 拉回形式：双线性、对称、非负 -/

/-- 读出拉回形式 `⟨u,v⟩_G = ⟪J u, J v⟫`（§4.1.10 P1.9(a)）。 -/
def pullbackForm (J : E →ₗ[ℝ] F) (u v : E) : ℝ := ⟪J u, J v⟫

theorem pullbackForm_apply (J : E →ₗ[ℝ] F) (u v : E) :
    pullbackForm J u v = ⟪J u, J v⟫ := rfl

/-- 对称性：`(JᵀJ)ᵀ = JᵀJ`。 -/
theorem pullbackForm_comm (J : E →ₗ[ℝ] F) (u v : E) :
    pullbackForm J u v = pullbackForm J v u := by
  simp only [pullbackForm_apply, real_inner_comm]

theorem pullbackForm_add_left (J : E →ₗ[ℝ] F) (u₁ u₂ v : E) :
    pullbackForm J (u₁ + u₂) v = pullbackForm J u₁ v + pullbackForm J u₂ v := by
  simp only [pullbackForm_apply, map_add, inner_add_left]

theorem pullbackForm_smul_left (J : E →ₗ[ℝ] F) (c : ℝ) (u v : E) :
    pullbackForm J (c • u) v = c * pullbackForm J u v := by
  simp only [pullbackForm_apply, map_smul, real_inner_smul_left]

theorem pullbackForm_nonneg (J : E →ₗ[ℝ] F) (u : E) :
    0 ≤ pullbackForm J u u := by
  simp only [pullbackForm_apply]
  exact real_inner_self_nonneg

theorem pullbackForm_eq_zero_iff (J : E →ₗ[ℝ] F) (u : E) :
    pullbackForm J u u = 0 ↔ J u = 0 := by
  simp only [pullbackForm_apply]
  exact inner_self_eq_zero

/-- `G` 由自伴算子 `JᵀJ = J.adjoint ∘ₗ J` 表示。 -/
theorem pullbackForm_eq_adjoint (J : E →ₗ[ℝ] F) (u v : E) :
    pullbackForm J u v = ⟪u, (J.adjoint ∘ₗ J) v⟫ := by
  simp only [pullbackForm_apply, LinearMap.comp_apply, LinearMap.adjoint_inner_right]

/-! ## 2. 可见子空间上正定（P1.1 / P1.9(b)） -/

/-- 在 `(ker J)ᗮ` 上 `G` 正定：若 `u ≠ 0` 且 `u ⟂ ker J`，则 `⟨u,u⟩_G > 0`。 -/
theorem pullbackForm_pos_on_orthogonal (J : E →ₗ[ℝ] F) {u : E}
    (hu : u ∈ J.kerᗮ) (hne : u ≠ 0) : 0 < pullbackForm J u u := by
  rw [pullbackForm_apply, real_inner_self_pos]
  intro hJu
  have hker : u ∈ J.ker := hJu
  have hzero : ⟪u, u⟫ = 0 :=
    (Submodule.mem_orthogonal (K := J.ker) u).mp hu u hker
  exact hne (inner_self_eq_zero.mp hzero)

/-! ## 3. 限制到 `(ker J)ᗮ`：单射、维数、双射（P1.2 / P1.9(c)(d)） -/

/-- `J` 限制到 `(ker J)ᗮ` 后单射：核为 `(ker J)ᗮ ∩ ker J = ⊥`。 -/
theorem restrict_injective (J : E →ₗ[ℝ] F) :
    Function.Injective (fun u : J.kerᗮ => J (u : E)) := by
  intro u v h
  apply Subtype.ext
  have hker : ((u : E) - (v : E)) ∈ J.ker := by
    simp [map_sub, h]
  have horth : ((u : E) - (v : E)) ∈ J.kerᗮ := J.kerᗮ.sub_mem u.2 v.2
  have hzero : ⟪(u : E) - (v : E), (u : E) - (v : E)⟫ = 0 :=
    (Submodule.mem_orthogonal (K := J.ker) ((u : E) - (v : E))).mp horth
      ((u : E) - (v : E)) hker
  exact sub_eq_zero.mp (inner_self_eq_zero.mp hzero)

/-- `dim (ker J)ᗮ = dim range J`（有限维秩-零化度）。 -/
theorem finrank_ker_orthogonal_eq_finrank_range (J : E →ₗ[ℝ] F) :
    finrank ℝ J.kerᗮ = finrank ℝ J.range := by
  have h₁ : finrank ℝ J.ker + finrank ℝ J.kerᗮ = finrank ℝ E :=
    Submodule.finrank_add_finrank_orthogonal J.ker
  have h₂ : finrank ℝ J.range + finrank ℝ J.ker = finrank ℝ E :=
    J.finrank_range_add_finrank_ker
  omega

/-- 把 `J` 限制到 `(ker J)ᗮ`，值域收窄到 `range J`。 -/
def restrictToRange (J : E →ₗ[ℝ] F) : J.kerᗮ →ₗ[ℝ] J.range where
  toFun u := ⟨J (u : E), ⟨(u : E), rfl⟩⟩
  map_add' u v := by
    ext
    simp
  map_smul' c u := by
    ext
    simp

theorem restrictToRange_injective (J : E →ₗ[ℝ] F) :
    Function.Injective (restrictToRange J) := by
  intro u v h
  apply restrict_injective J
  exact congrArg Subtype.val h

/-- `J|_V` 是满射：单射 + 维数相等。 -/
theorem restrictToRange_surjective (J : E →ₗ[ℝ] F) :
    Function.Surjective (restrictToRange J) := by
  have hdim := finrank_ker_orthogonal_eq_finrank_range J
  exact (LinearMap.injective_iff_surjective_of_finrank_eq_finrank hdim).mp
    (restrictToRange_injective J)

/-- `J|_V` 作为线性等价 `(ker J)ᗮ ≃ range J`。 -/
def restrictEquiv (J : E →ₗ[ℝ] F) : J.kerᗮ ≃ₗ[ℝ] J.range :=
  LinearEquiv.ofBijective (restrictToRange J)
    ⟨restrictToRange_injective J, restrictToRange_surjective J⟩

/-- 等距：拉回形式等于像空间的内积（P1.9(e)）。 -/
theorem pullback_isometry (J : E →ₗ[ℝ] F) (u v : J.kerᗮ) :
    pullbackForm J (u : E) (v : E) =
      ⟪(restrictEquiv J u : J.range), (restrictEquiv J v : J.range)⟫ := by
  rfl

/-! ## 4. 核 = 根，核与像互余（P1.3 / P1.9(f)(g)） -/

/-- 纤维方向长度为零：`k ∈ ker J` ⇒ `⟨k,z⟩_G = 0`。 -/
theorem degenerate_on_kernel (J : E →ₗ[ℝ] F) {k : E} (hk : k ∈ J.ker) (z : E) :
    pullbackForm J k z = 0 := by
  have hk' : J k = 0 := by simpa using hk
  simp [pullbackForm, hk']

/-- 反之亦真：对所有 `z` 都与 `k` 零内积的点必在核里，故 `ker J` 恰是 `G` 的根。 -/
theorem mem_ker_iff_forall_pullbackForm_eq_zero (J : E →ₗ[ℝ] F) (k : E) :
    k ∈ J.ker ↔ ∀ z, pullbackForm J k z = 0 := by
  constructor
  · intro hk z
    exact degenerate_on_kernel J hk z
  · intro h
    have hkk : pullbackForm J k k = 0 := h k
    simpa [pullbackForm, inner_self_eq_zero] using hkk

/-- `(ker J)ᗮ = range Jᵀ`（用伴随表示转置）。 -/
theorem kernel_orthogonal_range (J : E →ₗ[ℝ] F) :
    J.kerᗮ = J.adjoint.range :=
  J.orthogonal_ker

/-! ## 5. 常度量 ⇒ 平直（P1.9(h)：`Γ ≡ 0`）

本节把「度量不随基点变化」这一代数前提与它的一阶结论接起来。完整链条
`Γ ≡ 0 ⇒ γ'' = 0 ⇒ 解唯一 ⇒ 指数映射 = 加法` 的 ODE 唯一性部分不在 Mathlib 现有 API 内，
故这里只证：(a) 平移不变度量场 ⇒ Koszul 形式恒为零；(b) 线性读出的拉回度量场平移不变，
故 (a) 直接适用；(c) 直线 `t ↦ p + t • v` 以初值 `(p, v)` 满足退化后的测地线方程。 -/

/-- Koszul（Christoffel）三线性形式：度量场 `G`（第一参数是基点）对基点的方向导数组合。
`Γ ≡ 0` 即 Levi-Civita 联络在该坐标下为零、测地线方程退化为 `γ'' = 0`。 -/
def koszulDefect (G : E → E → E → ℝ) (q u v w : E) : ℝ :=
  (1 / 2) * ((fderiv ℝ (fun q' : E => G q' v w) q) u
           + (fderiv ℝ (fun q' : E => G q' w u) q) v
           - (fderiv ℝ (fun q' : E => G q' u v) q) w)

/-- 平移不变（与基点无关）的度量场其 Koszul 形式恒为零：`∂g ≡ 0 ⇒ Γ ≡ 0`。 -/
theorem koszulDefect_eq_zero_of_const (G : E → E → E → ℝ) (q : E)
    (hG : ∀ (q' : E) (a b : E), G q' a b = G q a b) (u v w : E) :
    koszulDefect G q u v w = 0 := by
  have h1 : (fderiv ℝ (fun q' : E => G q' v w) q) u = 0 := by
    have hc : (fun q' : E => G q' v w) = Function.const E (G q v w) := by
      funext q'
      exact hG q' v w
    rw [hc, fderiv_const]
    simp
  have h2 : (fderiv ℝ (fun q' : E => G q' w u) q) v = 0 := by
    have hc : (fun q' : E => G q' w u) = Function.const E (G q w u) := by
      funext q'
      exact hG q' w u
    rw [hc, fderiv_const]
    simp
  have h3 : (fderiv ℝ (fun q' : E => G q' u v) q) w = 0 := by
    have hc : (fun q' : E => G q' u v) = Function.const E (G q u v) := by
      funext q'
      exact hG q' u v
    rw [hc, fderiv_const]
    simp
  simp only [koszulDefect, h1, h2, h3]
  ring

/-- 线性读出 `J` 的拉回度量场：`J` 是常矩阵（`head = nn.Linear(dim, vocab)`），
故拉回度量不含基点，平移不变。 -/
def pullbackMetricField (J : E →ₗ[ℝ] F) : E → E → E → ℝ :=
  fun _ u v => pullbackForm J u v

/-- 线性读出下 `Γ ≡ 0`：这是 §4.1.10 P1.9(h)「常度量 ⇒ 曲率为零」的代数内核。 -/
theorem koszulDefect_pullback_eq_zero (J : E →ₗ[ℝ] F) (q u v w : E) :
    koszulDefect (pullbackMetricField J) q u v w = 0 :=
  koszulDefect_eq_zero_of_const _ q (fun _ _ _ => rfl) u v w

/-- 退化后的测地线方程被直线满足：`γ t = p + t • v` 以位置 `p`、速度 `v` 出发，
且速度恒定（二阶导为零）。 -/
theorem straight_line_flat_geodesic (p v : E) :
    (fun t : ℝ => p + t • v) 0 = p ∧
      HasDerivAt (fun t : ℝ => p + t • v) v 0 ∧
      HasDerivAt (fun _ : ℝ => v) 0 0 := by
  refine ⟨by simp, ?_, hasDerivAt_const (0 : ℝ) v⟩
  have hid : HasDerivAt (fun t : ℝ => t) (1 : ℝ) 0 := hasDerivAt_id' (0 : ℝ)
  simpa using (hid.smul_const v).const_add p

/-- `Γ ≡ 0` 下的指数映射就是加法：`exp_p(v) = p + v`。 -/
def flatExpMap (p v : E) : E := p + v

/-- 指数映射在整个切空间上有定义且为双射 ⇒ 常度量流形整体微分同胚于向量空间本身。 -/
theorem flatExpMap_bijective (p : E) : Function.Bijective (flatExpMap p) := by
  constructor
  · intro u v h
    exact add_left_cancel h
  · intro w
    exact ⟨w - p, by simp [flatExpMap]⟩

/-- 等距把直线映成直线：可见商 `(ker J)ᗮ` 上的测地线在 `range J` 中仍是直线段。 -/
theorem restrictEquiv_flatExp (J : E →ₗ[ℝ] F) (p v : J.kerᗮ) (t : ℝ) :
    restrictEquiv J (p + t • v) = restrictEquiv J p + t • restrictEquiv J v := by
  simp

end PullbackGeometry
