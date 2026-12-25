import Mathlib
import LeanMath.Reasoning.ZStatePathTransport
import LeanMath.InfoTheory.DataProcessing

/-!
# 无噪 Z 状态路径输运（SPT）扩展形式化（T36–T39，DEV）

补形式化 `math/dev.md` §4.1.14 的“未证明项”：
- T36：一般有限分布（参考分布 q 全支撑）的 KL-Pinsker 不等式；
- T37：有限随机种子随机噪声信道的 DPI 定理（混合确定信道模型）；
- T38：任意高维凸集（Hilbert 空间）度量投影/指示函数近端算子的变分不等式、
  唯一性、非扩张性与固定点集=凸集；
- T39：连续路径变分下界（长度/能量）的 Lean 形式化（若 Mathlib 积分 API 允许）。

仍不证真实神经网络全局 Lipschitz、验证器语义可靠性、真实 decoder 收益或 RL 全局收敛。
-/

open scoped BigOperators RealInnerProductSpace

namespace ZStatePathTransport

/-! ## T36：一般有限分布 KL-Pinsker -/

/-- 二点（Bernoulli）KL 散度。 -/
noncomputable def binKL (p q : ℝ) : ℝ :=
  p * (Real.log p - Real.log q) + (1 - p) * (Real.log (1 - p) - Real.log (1 - q))

/-- `logit x - 4x` 在 `(0,1)` 上单调不减。 -/
lemma logit_sub_four_monotone :
    MonotoneOn (fun x : ℝ => Real.log x - Real.log (1 - x) - 4 * x) (Set.Ioo 0 1) := by
  apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ioo 0 1)
  · -- continuity on (0,1)
    have h1 : ContinuousOn (fun x : ℝ => Real.log x) (Set.Ioo 0 1) :=
      Real.continuousOn_log.mono (by
        intro x hx
        simp only [Set.mem_compl_iff, Set.mem_singleton_iff]
        exact ne_of_gt hx.1)
    have hsub : ContinuousOn (fun x : ℝ => 1 - x) (Set.Ioo 0 1) :=
      (continuous_const.sub continuous_id).continuousOn
    have h2 : ContinuousOn (fun x : ℝ => Real.log (1 - x)) (Set.Ioo 0 1) := by
      refine Real.continuousOn_log.comp hsub ?_
      intro x hx
      simp only [Set.mem_compl_iff, Set.mem_singleton_iff]
      linarith [hx.2]
    have hlin : ContinuousOn (fun x : ℝ => 4 * x) (Set.Ioo 0 1) :=
      (continuous_const.mul continuous_id).continuousOn
    have hmain := (h1.sub h2).sub hlin
    convert hmain using 1
  · -- derivative on interior
    intro x hx
    have hxI : x ∈ Set.Ioo (0 : ℝ) 1 := by
      simpa [isOpen_Ioo.interior_eq] using hx
    have hlogx : HasDerivAt (fun y : ℝ => Real.log y) x⁻¹ x :=
      Real.hasDerivAt_log (ne_of_gt hxI.1)
    have hinner : HasDerivAt (fun y : ℝ => 1 - y) (-1 : ℝ) x := by
      simpa using ((hasDerivAt_id x).const_sub (1 : ℝ))
    have hlog1 : HasDerivAt (fun y : ℝ => Real.log (1 - y))
        ((-1 : ℝ) / (1 - x)) x := by
      have hne : (1 - x) ≠ 0 := by linarith [hxI.2]
      simpa using hinner.log hne
    have hfour : HasDerivAt (fun y : ℝ => 4 * y) (4 : ℝ) x := by
      simpa using (hasDerivAt_id x).const_mul (4 : ℝ)
    have hd := (hlogx.sub hlog1).sub hfour
    convert hd.hasDerivWithinAt using 1
  · -- derivative nonnegative
    intro x hx
    have hxI : x ∈ Set.Ioo (0 : ℝ) 1 := by
      simpa [isOpen_Ioo.interior_eq] using hx
    have hx0 : 0 < x := hxI.1
    have hx1 : x < 1 := hxI.2
    have hne0 : x ≠ 0 := ne_of_gt hx0
    have hne1 : (1 - x) ≠ 0 := by linarith
    have hd : HasDerivAt (fun y : ℝ => Real.log y - Real.log (1 - y) - 4 * y)
        (x⁻¹ + (1 - x)⁻¹ - 4) x := by
      have hlogx : HasDerivAt (fun y : ℝ => Real.log y) x⁻¹ x :=
        Real.hasDerivAt_log hne0
      have hinner : HasDerivAt (fun y : ℝ => 1 - y) (-1 : ℝ) x := by
        simpa using ((hasDerivAt_id x).const_sub (1 : ℝ))
      have hlog1 : HasDerivAt (fun y : ℝ => Real.log (1 - y))
          ((-1 : ℝ) / (1 - x)) x := by
        simpa using hinner.log hne1
      have hfour : HasDerivAt (fun y : ℝ => 4 * y) (4 : ℝ) x := by
        simpa using (hasDerivAt_id x).const_mul (4 : ℝ)
      have h := (hlogx.sub hlog1).sub hfour
      convert h using 1
      field_simp [hne0, hne1]
      ring
    have hrewrite : x⁻¹ - (-1 : ℝ) / (1 - x) - 4 =
        (2 * x - 1)^2 / (x * (1 - x)) := by
      field_simp [hne0, hne1]
      ring
    rw [hrewrite]
    apply div_nonneg
    · exact sq_nonneg _
    · exact mul_nonneg (le_of_lt hx0) (by linarith)

/-- 对 `0 < q ≤ t < 1`，`logit(t) - logit(q) ≥ 4(t-q)`。 -/
lemma logit_sub_ge_four_mul {q t : ℝ} (hq0 : 0 < q) (hqt : q ≤ t) (ht1 : t < 1) :
    4 * (t - q) ≤
      (Real.log t - Real.log (1 - t)) - (Real.log q - Real.log (1 - q)) := by
  have hq1 : q < 1 := lt_of_le_of_lt hqt ht1
  have hqI : q ∈ Set.Ioo (0 : ℝ) 1 := ⟨hq0, hq1⟩
  have htI : t ∈ Set.Ioo (0 : ℝ) 1 := ⟨lt_of_lt_of_le hq0 hqt, ht1⟩
  have hm := logit_sub_four_monotone hqI htI hqt
  dsimp at hm
  linarith

/-- `H(t) = binKL t q - 2 (t-q)^2` 在 `(0,1)` 上的导数。 -/
lemma binKL_sub_quad_hasDerivAt (p q : ℝ) (hp0 : 0 < p) (hp1 : p < 1)
    (hq0 : 0 < q) (hq1 : q < 1) :
    HasDerivAt (fun x : ℝ => binKL x q - 2 * (x - q)^2)
      ((Real.log p - Real.log (1 - p)) - (Real.log q - Real.log (1 - q)) -
        4 * (p - q)) p := by
  have hne0 : p ≠ 0 := ne_of_gt hp0
  have hne1 : (1 - p) ≠ 0 := by linarith
  have hne0q : q ≠ 0 := ne_of_gt hq0
  have hne1q : (1 - q) ≠ 0 := by linarith
  have hlogp : HasDerivAt (fun y : ℝ => Real.log y) p⁻¹ p :=
    Real.hasDerivAt_log hne0
  have hinner : HasDerivAt (fun y : ℝ => 1 - y) (-1 : ℝ) p := by
    simpa using ((hasDerivAt_id p).const_sub (1 : ℝ))
  have hlog1 : HasDerivAt (fun y : ℝ => Real.log (1 - y))
      ((-1 : ℝ) / (1 - p)) p := by
    simpa using hinner.log hne1
  have hterm1 : HasDerivAt (fun x : ℝ => x * (Real.log x - Real.log q))
      ((Real.log p - Real.log q) + p * p⁻¹) p := by
    have hdiff : HasDerivAt (fun x : ℝ => Real.log x - Real.log q) p⁻¹ p :=
      hlogp.sub_const (Real.log q)
    have h := (hasDerivAt_id p).mul hdiff
    convert h using 1
    · funext x
      rfl
    · simp only [id_eq]
      ring
  have hterm2 : HasDerivAt
      (fun x : ℝ => (1 - x) * (Real.log (1 - x) - Real.log (1 - q)))
      ((-1 : ℝ) * (Real.log (1 - p) - Real.log (1 - q)) +
        (1 - p) * ((-1 : ℝ) / (1 - p))) p := by
    have hinner2 : HasDerivAt (fun x : ℝ => 1 - x) (-1 : ℝ) p := by
      simpa using ((hasDerivAt_id p).const_sub (1 : ℝ))
    have hdiff : HasDerivAt (fun x : ℝ => Real.log (1 - x) - Real.log (1 - q))
        ((-1 : ℝ) / (1 - p)) p := hlog1.sub_const (Real.log (1 - q))
    have h := hinner2.mul hdiff
    convert h using 1
  have hKL : HasDerivAt (fun x : ℝ => binKL x q)
      (((Real.log p - Real.log q) + p * p⁻¹) +
        ((-1 : ℝ) * (Real.log (1 - p) - Real.log (1 - q)) +
          (1 - p) * ((-1 : ℝ) / (1 - p)))) p := by
    have h := hterm1.add hterm2
    convert h using 1
    · funext x
      simp only [binKL, Pi.add_apply]
  have hquad : HasDerivAt (fun x : ℝ => 2 * (x - q)^2)
      (4 * (p - q)) p := by
    have hsq : HasDerivAt (fun x : ℝ => (x - q)^2) (2 * (p - q)) p := by
      have h := (hasDerivAt_id p).sub_const q
      have h2 := h.mul h
      have hfun : (fun x : ℝ => (x - q)^2) =
          (fun x : ℝ => x - q) * (fun x : ℝ => x - q) := by
        funext x
        simp only [Pi.mul_apply]
        ring
      rw [hfun]
      convert h2 using 1 <;> simp only [Pi.mul_apply, id_eq] <;> ring
    have h2 := hsq.const_mul (2 : ℝ)
    convert h2 using 1
    ring
  have hd := hKL.sub hquad
  convert hd using 1
  field_simp [hne0, hne1]
  ring

/-- 指示函数近端算子（即到凸集度量投影）的刻画。 -/
def IsIndicatorProx {F : Type*} [NormedAddCommGroup F] (K : Set F)
    (x px : F) : Prop :=
  px ∈ K ∧ ∀ y ∈ K, ‖x - px‖ ≤ ‖x - y‖

/-! ## T38：任意高维凸集（Hilbert 空间）上的度量投影/指示函数近端 -/

section HilbertProjection

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- 度量投影的变分不等式刻画。 -/
theorem T38_projection_variational {K : Set F} (hK : Convex ℝ K)
    {u v : F} (hv : v ∈ K)
    (hmin : ∀ w ∈ K, ‖u - v‖ ≤ ‖u - w‖) :
    ∀ w ∈ K, ⟪u - v, w - v⟫ ≤ 0 := by
  classical
  haveI : Nonempty K := ⟨⟨v, hv⟩⟩
  have hEq : ‖u - v‖ = ⨅ w : K, ‖u - w‖ := by
    apply le_antisymm
    · apply le_ciInf
      intro w
      exact hmin w w.2
    · change (⨅ w : K, ‖u - w‖) ≤ ‖u - v‖
      exact ciInf_le
        (show BddBelow (Set.range (fun w : K => ‖u - w‖)) from
          ⟨0, by rintro _ ⟨w, rfl⟩; exact norm_nonneg _⟩) ⟨v, hv⟩
  exact (norm_eq_iInf_iff_real_inner_le_zero hK hv).mp hEq

/-- 非空完备凸集上投影存在且唯一。 -/
theorem T38_projection_exists_unique {K : Set F} (hne : K.Nonempty)
    (hcomplete : IsComplete K) (hK : Convex ℝ K) (u : F) :
    ∃! v : F, IsIndicatorProx K u v := by
  obtain ⟨v, hv, hdist⟩ :=
    exists_norm_eq_iInf_of_complete_convex hne hcomplete hK u
  have hmin : ∀ w ∈ K, ‖u - v‖ ≤ ‖u - w‖ := by
    intro w hw
    rw [hdist]
    change (⨅ z : K, ‖u - z‖) ≤ ‖u - w‖
    exact ciInf_le
      (show BddBelow (Set.range (fun z : K => ‖u - z‖)) from
        ⟨0, by rintro _ ⟨z, rfl⟩; exact norm_nonneg _⟩) ⟨w, hw⟩
  refine ⟨v, ⟨hv, hmin⟩, ?_⟩
  intro v' hv'
  have hvar_v := T38_projection_variational hK hv hmin
  have hvar_v' := T38_projection_variational hK hv'.1 hv'.2
  have h1 : ⟪u - v, v' - v⟫ ≤ 0 := hvar_v v' hv'.1
  have h2 : ⟪u - v', v - v'⟫ ≤ 0 := hvar_v' v hv
  have hsum : ⟪u - v, v' - v⟫ + ⟪u - v', v - v'⟫ ≤ 0 := by linarith
  have hself : ⟪u - v, v' - v⟫ + ⟪u - v', v - v'⟫ = ‖v' - v‖^2 := by
    have hneg : ⟪u - v', v - v'⟫ = -⟪u - v', v' - v⟫ := by
      rw [show v - v' = -(v' - v) by abel, inner_neg_right]
    have hsub : ⟪u - v, v' - v⟫ - ⟪u - v', v' - v⟫ =
        ⟪(u - v) - (u - v'), v' - v⟫ :=
      (inner_sub_left (u - v) (u - v') (v' - v)).symm
    have hvec : (u - v) - (u - v') = v' - v := by abel
    rw [hneg, ← sub_eq_add_neg, hsub, hvec, real_inner_self_eq_norm_sq]
  have hsq : ‖v' - v‖^2 ≤ 0 := by linarith
  have hzero : ‖v' - v‖^2 = 0 := le_antisymm hsq (sq_nonneg _)
  have hnorm : ‖v' - v‖ = 0 := sq_eq_zero_iff.mp hzero
  have hsub : v' - v = 0 := norm_eq_zero.mp hnorm
  exact sub_eq_zero.mp hsub

/-- 度量投影的非扩张性。 -/
theorem T38_projection_nonexpansive {K : Set F} (hK : Convex ℝ K)
    {x y px py : F} (hpx : px ∈ K) (hpy : py ∈ K)
    (hxmin : ∀ w ∈ K, ‖x - px‖ ≤ ‖x - w‖)
    (hymin : ∀ w ∈ K, ‖y - py‖ ≤ ‖y - w‖) :
    ‖px - py‖ ≤ ‖x - y‖ := by
  have hxvar := T38_projection_variational hK hpx hxmin
  have hyvar := T38_projection_variational hK hpy hymin
  have h1 : ⟪x - px, py - px⟫ ≤ 0 := hxvar py hpy
  have h2 : ⟪y - py, px - py⟫ ≤ 0 := hyvar px hpx
  let d := px - py
  have hxinner : 0 ≤ ⟪x - px, d⟫ := by
    have hneg : ⟪x - px, d⟫ = -⟪x - px, py - px⟫ := by
      dsimp [d]
      rw [show px - py = -(py - px) by abel, inner_neg_right]
    linarith
  have hd : ‖d‖^2 = ⟪x - y, d⟫ - ⟪x - px, d⟫ +
      ⟪y - py, d⟫ := by
    have hvec : x - y - (x - px) + (y - py) = d := by
      dsimp [d]
      abel
    calc
      ‖d‖^2 = ⟪d, d⟫ := by rw [real_inner_self_eq_norm_sq]
      _ = ⟪x - y - (x - px) + (y - py), d⟫ := by rw [hvec]
      _ = ⟪x - y, d⟫ - ⟪x - px, d⟫ + ⟪y - py, d⟫ := by
        simp only [inner_add_left, inner_sub_left]
  have hbound : ‖d‖^2 ≤ ⟪x - y, d⟫ := by
    have h2' : ⟪y - py, d⟫ ≤ 0 := by
      dsimp [d]
      exact h2
    linarith
  have hcs : ⟪x - y, d⟫ ≤ ‖x - y‖ * ‖d‖ :=
    real_inner_le_norm (x - y) d
  have hsq_bound : ‖d‖^2 ≤ ‖x - y‖ * ‖d‖ := by linarith
  by_cases hd0 : ‖d‖ = 0
  · rw [hd0]
    exact norm_nonneg _
  · have hdpos : 0 < ‖d‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hd0)
    have hmul : ‖d‖ * ‖d‖ ≤ ‖x - y‖ * ‖d‖ := by simpa [sq] using hsq_bound
    exact le_of_mul_le_mul_right hmul hdpos

/-- 凸集投影的固定点集恰为凸集本身。 -/
theorem T38_projection_fixed_iff {K : Set F}
    {x px : F} (hpx : px ∈ K)
    (hmin : ∀ w ∈ K, ‖x - px‖ ≤ ‖x - w‖) :
    px = x ↔ x ∈ K := by
  constructor
  · intro h
    rw [← h]
    exact hpx
  · intro hx
    have h0 : ‖x - px‖ ≤ ‖x - x‖ := hmin x hx
    have hnorm : ‖x - px‖ = 0 := by
      have : ‖x - x‖ = 0 := by simp
      linarith [norm_nonneg (x - px)]
    have hsub : x - px = 0 := norm_eq_zero.mp hnorm
    exact (sub_eq_zero.mp hsub).symm

end HilbertProjection

/-- 二点 Pinsker：`0 < p,q < 1` 时 `2(p-q)^2 ≤ binKL p q`。 -/
theorem T36_binary_pinsker {p q : ℝ} (hp0 : 0 < p) (hp1 : p < 1)
    (hq0 : 0 < q) (hq1 : q < 1) :
    2 * (p - q)^2 ≤ binKL p q := by
  let H : ℝ → ℝ := fun x => binKL x q - 2 * (x - q)^2
  have hHq : H q = 0 := by
    dsimp [H, binKL]
    ring
  have hHdiff : DifferentiableOn ℝ H (Set.Ioo (0 : ℝ) 1) := by
    intro x hx
    have hd := binKL_sub_quad_hasDerivAt x q hx.1 hx.2 hq0 hq1
    have hdH : HasDerivAt H
        ((Real.log x - Real.log (1 - x)) - (Real.log q - Real.log (1 - q)) -
          4 * (x - q)) x := by
      simpa [H] using hd
    exact hdH.differentiableAt.differentiableWithinAt
  have hHcont : ContinuousOn H (Set.Ioo (0 : ℝ) 1) :=
    hHdiff.continuousOn
  have hderiv_eq : ∀ x ∈ Set.Ioo (0 : ℝ) 1, deriv H x =
      ((Real.log x - Real.log (1 - x)) - (Real.log q - Real.log (1 - q)) -
        4 * (x - q)) := by
    intro x hx
    have hd := binKL_sub_quad_hasDerivAt x q hx.1 hx.2 hq0 hq1
    have hdH : HasDerivAt H
        ((Real.log x - Real.log (1 - x)) - (Real.log q - Real.log (1 - q)) -
          4 * (x - q)) x := by
      simpa [H] using hd
    exact hdH.deriv
  rcases lt_trichotomy p q with hpq | heq | hqp
  · -- p < q：在 [p,q] 上用中值定理，导数 ≤0 ⇒ H p ≥ H q = 0
    have hcont_pq : ContinuousOn H (Set.Icc p q) :=
      hHcont.mono (by
        intro x hx
        exact ⟨lt_of_lt_of_le hp0 hx.1, lt_of_le_of_lt hx.2 hq1⟩)
    have hdiff_pq : DifferentiableOn ℝ H (Set.Ioo p q) :=
      hHdiff.mono (by
        intro x hx
        exact ⟨lt_trans hp0 hx.1, lt_trans hx.2 hq1⟩)
    obtain ⟨c, hc, hslope⟩ := exists_deriv_eq_slope H hpq hcont_pq hdiff_pq
    have hc0 : 0 < c := lt_trans hp0 hc.1
    have hc1 : c < 1 := lt_trans hc.2 hq1
    have hcI : c ∈ Set.Ioo (0 : ℝ) 1 := ⟨hc0, hc1⟩
    have hqI : q ∈ Set.Ioo (0 : ℝ) 1 := ⟨hq0, hq1⟩
    have hderiv_nonpos : deriv H c ≤ 0 := by
      rw [hderiv_eq c hcI]
      have hm := logit_sub_four_monotone hcI hqI (le_of_lt hc.2)
      dsimp at hm
      linarith
    have hslope_nonpos : (H q - H p) / (q - p) ≤ 0 := by
      rw [← hslope]
      exact hderiv_nonpos
    have hqppos : 0 < q - p := sub_pos.mpr hpq
    have hle : H q - H p ≤ 0 := by
      have hm := mul_nonpos_of_nonpos_of_nonneg hslope_nonpos (le_of_lt hqppos)
      field_simp [ne_of_gt hqppos] at hm
      linarith
    have hHp : 0 ≤ H p := by
      rw [hHq] at hle
      linarith
    dsimp [H] at hHp
    linarith
  · -- p = q
    subst q
    simp [binKL]
  · -- q < p：在 [q,p] 上用中值定理，导数 ≥0 ⇒ H p ≥ H q = 0
    have hcont_qp : ContinuousOn H (Set.Icc q p) :=
      hHcont.mono (by
        intro x hx
        exact ⟨lt_of_lt_of_le hq0 hx.1, lt_of_le_of_lt hx.2 hp1⟩)
    have hdiff_qp : DifferentiableOn ℝ H (Set.Ioo q p) :=
      hHdiff.mono (by
        intro x hx
        exact ⟨lt_trans hq0 hx.1, lt_trans hx.2 hp1⟩)
    obtain ⟨c, hc, hslope⟩ := exists_deriv_eq_slope H hqp hcont_qp hdiff_qp
    have hc0 : 0 < c := lt_trans hq0 hc.1
    have hc1 : c < 1 := lt_trans hc.2 hp1
    have hcI : c ∈ Set.Ioo (0 : ℝ) 1 := ⟨hc0, hc1⟩
    have hderiv_nonneg : 0 ≤ deriv H c := by
      rw [hderiv_eq c hcI]
      have hlogit := logit_sub_ge_four_mul hq0 (le_of_lt hc.1) hc1
      linarith
    have hslope_nonneg : 0 ≤ (H p - H q) / (p - q) := by
      rw [← hslope]
      exact hderiv_nonneg
    have hpqpos : 0 < p - q := sub_pos.mpr hqp
    have hge : 0 ≤ H p - H q := by
      have hm := mul_nonneg hslope_nonneg (le_of_lt hpqpos)
      field_simp [ne_of_gt hpqpos] at hm
      linarith
    have hHp : 0 ≤ H p := by
      rw [hHq] at hge
      linarith
    dsimp [H] at hHp
    linarith

/-! ## T37：随机噪声信道（有限随机种子混合确定信道）的 DPI -/

section RandomChannelDPI

open scoped BigOperators

lemma entropy_prod {α β : Type*} [Fintype α] [Fintype β]
    (p : α → ℝ) (w : β → ℝ)
    (hp : ∑ a, p a = 1) (hw : ∑ b, w b = 1) :
    Shannon.entropy (fun z : α × β => p z.1 * w z.2) =
      Shannon.entropy p + Shannon.entropy w := by
  unfold Shannon.entropy
  rw [Fintype.sum_prod_type]
  calc
    (∑ a : α, ∑ b : β, Real.negMulLog (p a * w b))
        = ∑ a : α, ∑ b : β,
            (w b * Real.negMulLog (p a) + p a * Real.negMulLog (w b)) := by
          apply Finset.sum_congr rfl
          intro a _
          apply Finset.sum_congr rfl
          intro b _
          exact Real.negMulLog_mul (p a) (w b)
    _ = ∑ a : α, ((∑ b : β, w b) * Real.negMulLog (p a) +
          p a * (∑ b : β, Real.negMulLog (w b))) := by
          apply Finset.sum_congr rfl
          intro a _
          rw [Finset.sum_add_distrib]
          congr 1
          · rw [Finset.sum_mul]
          · rw [Finset.mul_sum]
    _ = ∑ a : α, (Real.negMulLog (p a) + p a * Shannon.entropy w) := by
          apply Finset.sum_congr rfl
          intro a _
          rw [hw, one_mul]
          rfl
    _ = Shannon.entropy p + (∑ a : α, p a) * Shannon.entropy w := by
          rw [Finset.sum_add_distrib, Finset.sum_mul]
          rfl
    _ = Shannon.entropy p + Shannon.entropy w := by
          rw [hp]
          ring

lemma attach_seed_sum_one {α β ρ : Type*} [Fintype α] [Fintype β] [Fintype ρ]
    (p : α × β → ℝ) (w : ρ → ℝ)
    (hp : ∑ z, p z = 1) (hw : ∑ r, w r = 1) :
    ∑ z : α × (β × ρ), p (z.1, z.2.1) * w z.2.2 = 1 := by
  rw [Fintype.sum_prod_type]
  have hinner : ∀ x : α,
      ∑ yr : β × ρ, p (x, yr.1) * w yr.2 = ∑ y : β, p (x, y) := by
    intro x
    rw [Fintype.sum_prod_type]
    apply Finset.sum_congr rfl
    intro y _
    change ∑ r : ρ, p (x, y) * w r = p (x, y)
    rw [← Finset.mul_sum, hw, mul_one]
  simp_rw [hinner]
  rw [Fintype.sum_prod_type] at hp
  exact hp

lemma marginalX_attach_seed {α β ρ : Type*} [Fintype α] [Fintype β] [Fintype ρ]
    (p : α × β → ℝ) (w : ρ → ℝ) (hw : ∑ r, w r = 1) :
    Shannon.marginalX (fun z : α × (β × ρ) => p (z.1, z.2.1) * w z.2.2) =
      Shannon.marginalX p := by
  funext x
  unfold Shannon.marginalX
  change ∑ yr : β × ρ, p (x, yr.1) * w yr.2 = ∑ y, p (x, y)
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro y _
  change ∑ r : ρ, p (x, y) * w r = p (x, y)
  rw [← Finset.mul_sum, hw, mul_one]

lemma marginalY_attach_seed {α β ρ : Type*} [Fintype α] [Fintype β] [Fintype ρ]
    (p : α × β → ℝ) (w : ρ → ℝ) :
    Shannon.marginalY (fun z : α × (β × ρ) => p (z.1, z.2.1) * w z.2.2) =
      fun yr : β × ρ => Shannon.marginalY p yr.1 * w yr.2 := by
  funext yr
  rcases yr with ⟨y, r⟩
  unfold Shannon.marginalY
  change ∑ x : α, p (x, y) * w r = (∑ x : α, p (x, y)) * w r
  rw [Finset.sum_mul]

lemma marginalY_sum_one {α β : Type*} [Fintype α] [Fintype β]
    (p : α × β → ℝ) (hp : ∑ z, p z = 1) :
    ∑ y : β, Shannon.marginalY p y = 1 := by
  unfold Shannon.marginalY
  rw [Finset.sum_comm]
  rw [Fintype.sum_prod_type] at hp
  exact hp

lemma entropy_attach_seed {α β ρ : Type*} [Fintype α] [Fintype β] [Fintype ρ]
    (p : α × β → ℝ) (w : ρ → ℝ)
    (hp : ∑ z, p z = 1) (hw : ∑ r, w r = 1) :
    Shannon.entropy (fun z : α × (β × ρ) => p (z.1, z.2.1) * w z.2.2) =
      Shannon.entropy p + Shannon.entropy w := by
  unfold Shannon.entropy
  rw [Fintype.sum_prod_type]
  have hstep : ∀ a : α,
      (∑ yr : β × ρ, Real.negMulLog (p (a, yr.1) * w yr.2)) =
        (∑ b : β, Real.negMulLog (p (a, b))) +
          (∑ b : β, p (a, b)) * Shannon.entropy w := by
    intro a
    rw [Fintype.sum_prod_type]
    calc
      (∑ b : β, ∑ r : ρ, Real.negMulLog (p (a, b) * w r))
          = ∑ b : β, ∑ r : ρ,
              (w r * Real.negMulLog (p (a, b)) +
                p (a, b) * Real.negMulLog (w r)) := by
            apply Finset.sum_congr rfl
            intro b _
            apply Finset.sum_congr rfl
            intro r _
            exact Real.negMulLog_mul (p (a, b)) (w r)
      _ = ∑ b : β, ((∑ r : ρ, w r) * Real.negMulLog (p (a, b)) +
            p (a, b) * Shannon.entropy w) := by
            apply Finset.sum_congr rfl
            intro b _
            rw [Finset.sum_add_distrib]
            congr 1
            · rw [Finset.sum_mul]
            · rw [Shannon.entropy, Finset.mul_sum]
      _ = ∑ b : β, (Real.negMulLog (p (a, b)) +
            p (a, b) * Shannon.entropy w) := by
            apply Finset.sum_congr rfl
            intro b _
            rw [hw, one_mul]
      _ = (∑ b : β, Real.negMulLog (p (a, b))) +
            (∑ b : β, p (a, b)) * Shannon.entropy w := by
            rw [Finset.sum_add_distrib, Finset.sum_mul]
  simp_rw [hstep]
  rw [Finset.sum_add_distrib]
  have hfirst : (∑ a : α, ∑ b : β, Real.negMulLog (p (a, b))) =
      ∑ z : α × β, Real.negMulLog (p z) := by
    rw [Fintype.sum_prod_type]
  have hsecond : (∑ a : α, (∑ b : β, p (a, b)) * Shannon.entropy w) =
      Shannon.entropy w := by
    rw [← Finset.sum_mul]
    have hp' : ∑ a : α, ∑ b : β, p (a, b) = 1 := by
      rw [Fintype.sum_prod_type] at hp
      exact hp
    rw [hp', one_mul]
  rw [hfirst, hsecond, Shannon.entropy]

lemma mutualInformation_attach_seed {α β ρ : Type*}
    [Fintype α] [Fintype β] [Fintype ρ]
    (p : α × β → ℝ) (w : ρ → ℝ)
    (hp : ∑ z, p z = 1) (hw : ∑ r, w r = 1) :
    Shannon.mutualInformation
        (fun z : α × (β × ρ) => p (z.1, z.2.1) * w z.2.2) =
      Shannon.mutualInformation p := by
  unfold Shannon.mutualInformation
  rw [marginalX_attach_seed p w hw]
  have hMySum : ∑ yr : β × ρ,
      (fun yr : β × ρ => Shannon.marginalY p yr.1 * w yr.2) yr = 1 := by
    rw [Fintype.sum_prod_type]
    have hsumY : ∑ y : β, Shannon.marginalY p y = 1 :=
      marginalY_sum_one p hp
    calc
      (∑ y : β, ∑ r : ρ, Shannon.marginalY p y * w r)
          = ∑ y : β, Shannon.marginalY p y * (∑ r : ρ, w r) := by
            apply Finset.sum_congr rfl
            intro y _
            rw [Finset.mul_sum]
      _ = ∑ y : β, Shannon.marginalY p y := by
            simpa using congrArg (fun t => ∑ y : β, Shannon.marginalY p y * t) hw
      _ = 1 := hsumY
  have hMyEnt : Shannon.entropy
      (Shannon.marginalY (fun z : α × (β × ρ) => p (z.1, z.2.1) * w z.2.2)) =
      Shannon.entropy (Shannon.marginalY p) + Shannon.entropy w := by
    rw [marginalY_attach_seed]
    exact entropy_prod (Shannon.marginalY p) w
      (marginalY_sum_one p hp) hw
  rw [hMyEnt, entropy_attach_seed p w hp hw]
  ring

/-- T37：有限随机噪声信道的 DPI。信道由随机种子 `w` 混合确定信道
`f r : β → γ` 给出；独立随机种子不改变 `I(X;Y)`，再由确定信道 DPI 得
`I(X; f_R(Y)) ≤ I(X; Y)`。没有假设信道由一般实随机矩阵给出（该分解不在本定理内）。 -/
theorem T37_random_channel_dpi {α β γ ρ : Type*}
    [Fintype α] [Fintype β] [Fintype γ] [Fintype ρ]
    [DecidableEq α] [DecidableEq β] [DecidableEq γ] [DecidableEq ρ]
    (p : α × β → ℝ) (hp0 : ∀ z, 0 ≤ p z)
    (hp1 : ∑ z, p z = 1)
    (w : ρ → ℝ) (hw0 : ∀ r, 0 ≤ w r) (hw1 : ∑ r, w r = 1)
    (f : ρ → β → γ) :
    Shannon.mutualInformation
        (Shannon.fiberMerge (fun yr : β × ρ => f yr.2 yr.1)
          (fun z : α × (β × ρ) => p (z.1, z.2.1) * w z.2.2)) ≤
      Shannon.mutualInformation p := by
  classical
  let pExt : α × (β × ρ) → ℝ :=
    fun z => p (z.1, z.2.1) * w z.2.2
  let F : β × ρ → γ := fun yr => f yr.2 yr.1
  change Shannon.mutualInformation (Shannon.fiberMerge F pExt) ≤
    Shannon.mutualInformation p
  have hpExt0 : ∀ z, 0 ≤ pExt z := by
    intro z
    exact mul_nonneg (hp0 _) (hw0 _)
  have hsumExt : ∑ z, pExt z = 1 := by
    exact attach_seed_sum_one p w hp1 hw1
  have hdp := Shannon.data_processing_inequality F pExt hpExt0 hsumExt
  have hmieq : Shannon.mutualInformation pExt = Shannon.mutualInformation p := by
    exact mutualInformation_attach_seed p w hp1 hw1
  rw [hmieq] at hdp
  exact hdp

end RandomChannelDPI

/-! ## T36：一般有限分布的 KL-Pinsker 不等式 -/

section FinitePinsker

open scoped BigOperators

/-- 有限分布的 KL 散度（自然对数；`p a = 0` 时按 Lean 约定 `log 0 = 0`，该项为 0）。 -/
noncomputable def finiteKL {α : Type*} [Fintype α] (p q : α → ℝ) : ℝ :=
  ∑ a, p a * (Real.log (p a) - Real.log (q a))

/-- Finset 上的 Gibbs 不等式（非概率归一化也可用于归一化后的纤维）。 -/
lemma gibbs_on_finset {α : Type*} [Fintype α] (S : Finset α)
    (r w : α → ℝ) (hr0 : ∀ a ∈ S, 0 ≤ r a) (hr1 : ∑ a ∈ S, r a = 1)
    (hwpos : ∀ a ∈ S, 0 < w a) (hw1 : ∑ a ∈ S, w a = 1) :
    0 ≤ ∑ a ∈ S, r a * (Real.log (r a) - Real.log (w a)) := by
  have hterm : ∀ a ∈ S, r a - w a ≤
      r a * (Real.log (r a) - Real.log (w a)) := by
    intro a ha
    by_cases hr : r a = 0
    · simp only [hr, zero_mul, zero_sub]
      linarith [hwpos a ha]
    · have hrpos : 0 < r a := lt_of_le_of_ne (hr0 a ha) (Ne.symm hr)
      have hlog := Real.log_le_sub_one_of_pos
        (div_pos (hwpos a ha) hrpos)
      rw [Real.log_div (ne_of_gt (hwpos a ha)) (ne_of_gt hrpos)] at hlog
      have h2 : 1 - w a / r a ≤ Real.log (r a) - Real.log (w a) := by linarith
      have h3 : r a * (1 - w a / r a) = r a - w a := by
        field_simp
      have h4 := mul_le_mul_of_nonneg_left h2 (le_of_lt hrpos)
      rw [h3] at h4
      exact h4
  have hsum : ∑ a ∈ S, (r a - w a) ≤
      ∑ a ∈ S, r a * (Real.log (r a) - Real.log (w a)) :=
    Finset.sum_le_sum (fun a ha => hterm a ha)
  rw [Finset.sum_sub_distrib, hr1, hw1] at hsum
  simpa using hsum

/-- 初等端点估计：`0 < u < 1` 时 `2 u^2 ≤ -log(1-u)`。 -/
lemma neg_log_one_sub_ge_quad {u : ℝ} (hu0 : 0 < u) (hu1 : u < 1) :
    2 * u^2 ≤ -Real.log (1 - u) := by
  let g : ℝ → ℝ := fun x => -Real.log (1 - x) - 2 * x^2
  have hg0 : g 0 = 0 := by simp [g]
  have hderiv : ∀ x ∈ Set.Ioo (0 : ℝ) u,
      HasDerivAt g (1 / (1 - x) - 4 * x) x := by
    intro x hx
    have hx1 : 1 - x ≠ 0 := by linarith [hx.2, hu1]
    have h1 : HasDerivAt (fun y : ℝ => y - 1) 1 x :=
      (hasDerivAt_id x).sub_const 1
    have h2 : HasDerivAt (fun y : ℝ => 1 - y) (-1) x := by
      have h := h1.neg
      have hfun : (fun y : ℝ => 1 - y) = -fun y : ℝ => y - 1 := by
        funext y
        change 1 - y = -(y - 1)
        ring
      rw [hfun]
      exact h
    have hlog : HasDerivAt (fun y : ℝ => Real.log (1 - y))
        ((-1) / (1 - x)) x := h2.log hx1
    have hneg : HasDerivAt (fun y : ℝ => -Real.log (1 - y))
        (1 / (1 - x)) x := by
      have h := hlog.neg
      convert h using 1
      field_simp
    have hsq : HasDerivAt (fun y : ℝ => 2 * y^2) (4 * x) x := by
      have hpow := (hasDerivAt_id x).pow 2
      have hpow' : HasDerivAt (fun y : ℝ => y^2) (2 * x) x := by
        convert hpow using 1
        · funext y; rfl
        · simp
      have h := hpow'.const_mul 2
      convert h using 1 <;> ring
    have hsub := hneg.sub hsq
    convert hsub using 1 <;> ring
  have hcont : ContinuousOn g (Set.Icc 0 u) := by
    have hlogcont : ContinuousOn (fun y : ℝ => Real.log (1 - y))
        (Set.Icc 0 u) := by
      apply ContinuousOn.log
      · exact (continuous_const.sub continuous_id).continuousOn
      · intro y hy
        have : 0 < 1 - y := by linarith [hu1, hy.2]
        exact ne_of_gt this
    exact hlogcont.neg.sub
      ((continuous_const.mul (continuous_id.pow 2)).continuousOn)
  have hmono : MonotoneOn g (Set.Icc 0 u) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc 0 u)
    · exact hcont
    · intro x hx
      have hxI : x ∈ Set.Ioo (0 : ℝ) u := by simpa using hx
      exact (hderiv x hxI).differentiableAt.differentiableWithinAt
    · intro x hx
      have hxI : x ∈ Set.Ioo (0 : ℝ) u := by simpa using hx
      have hd := hderiv x hxI
      have hpos : 0 < 1 - x := by linarith [hxI.2, hu1]
      have hval : 1 / (1 - x) - 4 * x = (1 - 2 * x)^2 / (1 - x) := by
        field_simp
        ring
      rw [hd.deriv, hval]
      exact div_nonneg (sq_nonneg _) (le_of_lt hpos)
  have hres : g 0 ≤ g u :=
    hmono (show (0 : ℝ) ∈ Set.Icc 0 u from ⟨le_rfl, le_of_lt hu0⟩)
      (show u ∈ Set.Icc 0 u from ⟨le_of_lt hu0, le_rfl⟩) (le_of_lt hu0)
  rw [hg0] at hres
  dsimp [g] at hres
  linarith

lemma binKL_one_endpoint {t : ℝ} (ht0 : 0 < t) (ht1 : t < 1) :
    2 * (1 - t)^2 ≤ binKL 1 t := by
  have hb : binKL 1 t = -Real.log t := by
    unfold binKL
    simp
  rw [hb]
  have h := neg_log_one_sub_ge_quad (show 0 < 1 - t by linarith)
    (show 1 - t < 1 by linarith)
  simpa using h

lemma binKL_zero_endpoint {t : ℝ} (ht0 : 0 < t) (ht1 : t < 1) :
    2 * t^2 ≤ binKL 0 t := by
  have hb : binKL 0 t = -Real.log (1 - t) := by
    unfold binKL
    simp
  rw [hb]
  exact neg_log_one_sub_ge_quad ht0 ht1

/-- 事件 `{q < p}`。 -/
noncomputable def posEvent {α : Type*} [Fintype α] (p q : α → ℝ) : Finset α := by
  classical
  exact Finset.univ.filter (fun a => q a < p a)

/-- 按正事件与其补集拆分任意有限和。 -/
lemma sum_posEvent_add_compl {α : Type*} [Fintype α]
    (p q : α → ℝ) (f : α → ℝ) :
    (∑ a ∈ posEvent p q, f a) +
        (∑ a ∈ Finset.univ.filter (fun a => ¬ q a < p a), f a) =
      ∑ a, f a := by
  classical
  unfold posEvent
  exact (Finset.sum_filter_add_sum_filter_not (s := Finset.univ)
    (p := fun a => q a < p a) (f := f))

/-- 事件版 KL 下界（Gibbs 不等式 + 纤维归一化）。 -/
lemma finiteKL_event_lower {α : Type*} [Fintype α] (p q : α → ℝ)
    (hp0 : ∀ a, 0 ≤ p a) (hq0 : ∀ a, 0 < q a)
    (hp1 : ∑ a, p a = 1) (hq1 : ∑ a, q a = 1)
    (hs0 : 0 < ∑ a ∈ posEvent p q, p a)
    (ht0 : 0 < ∑ a ∈ posEvent p q, q a)
    (ht1 : ∑ a ∈ posEvent p q, q a < 1) :
    binKL (∑ a ∈ posEvent p q, p a) (∑ a ∈ posEvent p q, q a) ≤
      finiteKL p q := by
  classical
  let S : Finset α := posEvent p q
  let T : Finset α := Finset.univ.filter (fun a => ¬ q a < p a)
  let s : ℝ := ∑ a ∈ S, p a
  let t : ℝ := ∑ a ∈ S, q a
  change binKL s t ≤ finiteKL p q
  have hmemS : ∀ a, a ∈ S ↔ q a < p a := by
    intro a
    simp [S, posEvent]
  have hmemT : ∀ a, a ∈ T ↔ p a ≤ q a := by
    intro a
    simp [T]
  have hsplit : ∀ f : α → ℝ, (∑ a ∈ S, f a) + (∑ a ∈ T, f a) = ∑ a, f a := by
    intro f
    simpa [S, T] using sum_posEvent_add_compl p q f
  have hs_le : s ≤ 1 := by
    have h := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ S)
      (by intro a _ _; exact hp0 a)
    simpa [s, hp1] using h
  have hpT : ∑ a ∈ T, p a = 1 - s := by
    have h := hsplit p
    rw [hp1] at h
    linarith
  have hqT : ∑ a ∈ T, q a = 1 - t := by
    have h := hsplit q
    rw [hq1] at h
    linarith
  -- 正事件纤维归一化
  let r : α → ℝ := fun a => p a / s
  let w : α → ℝ := fun a => q a / t
  have hr0S : ∀ a ∈ S, 0 ≤ r a := by
    intro a _
    exact div_nonneg (hp0 a) (le_of_lt hs0)
  have hr1S : ∑ a ∈ S, r a = 1 := by
    dsimp [r]
    rw [← Finset.sum_div]
    change s / s = 1
    exact div_self (ne_of_gt hs0)
  have hwposS : ∀ a ∈ S, 0 < w a := by
    intro a _
    exact div_pos (hq0 a) ht0
  have hw1S : ∑ a ∈ S, w a = 1 := by
    dsimp [w]
    rw [← Finset.sum_div]
    change t / t = 1
    exact div_self (ne_of_gt ht0)
  have hgibbsS := gibbs_on_finset S r w hr0S hr1S hwposS hw1S
  have hSterm : ∀ a ∈ S,
      p a * (Real.log (p a) - Real.log (q a)) =
        s * Real.log (s / t) * r a +
          s * (r a * (Real.log (r a) - Real.log (w a))) := by
    intro a ha
    have hlt : q a < p a := (hmemS a).mp ha
    have hppos : 0 < p a := lt_trans (hq0 a) hlt
    have hqpos : 0 < q a := hq0 a
    have hs_ne : s ≠ 0 := ne_of_gt hs0
    have ht_ne : t ≠ 0 := ne_of_gt ht0
    dsimp [r, w]
    rw [Real.log_div (ne_of_gt hs0) (ne_of_gt ht0)]
    rw [Real.log_div (ne_of_gt hppos) hs_ne]
    rw [Real.log_div (ne_of_gt hqpos) ht_ne]
    field_simp [hs_ne, ht_ne]
    ring
  have hSdecomp :
      (∑ a ∈ S, p a * (Real.log (p a) - Real.log (q a))) =
        s * Real.log (s / t) +
          s * (∑ a ∈ S, r a * (Real.log (r a) - Real.log (w a))) := by
    calc
      (∑ a ∈ S, p a * (Real.log (p a) - Real.log (q a)))
          = ∑ a ∈ S, (s * Real.log (s / t) * r a +
              s * (r a * (Real.log (r a) - Real.log (w a)))) :=
            Finset.sum_congr rfl (fun a ha => hSterm a ha)
      _ = s * Real.log (s / t) * (∑ a ∈ S, r a) +
            s * (∑ a ∈ S, r a * (Real.log (r a) - Real.log (w a))) := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
      _ = s * Real.log (s / t) +
            s * (∑ a ∈ S, r a * (Real.log (r a) - Real.log (w a))) := by
            rw [hr1S]
            ring
  have hSge : s * Real.log (s / t) ≤
      ∑ a ∈ S, p a * (Real.log (p a) - Real.log (q a)) := by
    have hmul : 0 ≤ s * (∑ a ∈ S, r a * (Real.log (r a) - Real.log (w a))) :=
      mul_nonneg (le_of_lt hs0) hgibbsS
    linarith
  by_cases hs_eq : s = 1
  · -- 端点 s = 1：补集 p 质量为 0，补集项为 0
    have hpT0 : ∑ a ∈ T, p a = 0 := by rw [hpT, hs_eq]; ring
    have hp_zero_T : ∀ a ∈ T, p a = 0 := by
      intro a ha
      have hnonneg : ∀ b ∈ T, 0 ≤ p b := by
        intro b _
        exact hp0 b
      exact (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hpT0 a ha
    have hTzero : (∑ a ∈ T, p a * (Real.log (p a) - Real.log (q a))) = 0 := by
      apply Finset.sum_eq_zero
      intro a ha
      simp [hp_zero_T a ha]
    have hmatch : s * Real.log (s / t) = binKL s t := by
      rw [hs_eq]
      unfold binKL
      field_simp
      simp [Real.log_div (show (1:ℝ) ≠0 by norm_num) (ne_of_gt ht0)]
    have hfin : finiteKL p q = ∑ a ∈ S, p a * (Real.log (p a) - Real.log (q a)) := by
      unfold finiteKL
      rw [← hsplit (fun a => p a * (Real.log (p a) - Real.log (q a)))]
      rw [hTzero, add_zero]
    rw [hfin, ← hmatch]
    exact hSge
  · -- 内部情形 0 < s < 1：补集 Gibbs 下界
    have hs_lt : s < 1 := lt_of_le_of_ne hs_le hs_eq
    let T' : Finset α := T
    let sp : ℝ := 1 - s
    let tp : ℝ := 1 - t
    have hsp0 : 0 < sp := by dsimp [sp]; linarith
    have htp0 : 0 < tp := by dsimp [tp]; linarith [ht1]
    let rT : α → ℝ := fun a => p a / sp
    let wT : α → ℝ := fun a => q a / tp
    have hr0T : ∀ a ∈ T', 0 ≤ rT a := by
      intro a _
      exact div_nonneg (hp0 a) (le_of_lt hsp0)
    have hr1T : ∑ a ∈ T', rT a = 1 := by
      dsimp [rT, sp, T']
      rw [← Finset.sum_div, hpT]
      exact div_self (ne_of_gt hsp0)
    have hwposT : ∀ a ∈ T', 0 < wT a := by
      intro a _
      exact div_pos (hq0 a) htp0
    have hw1T : ∑ a ∈ T', wT a = 1 := by
      dsimp [wT, tp, T']
      rw [← Finset.sum_div, hqT]
      exact div_self (ne_of_gt htp0)
    have hgibbsT := gibbs_on_finset T' rT wT hr0T hr1T hwposT hw1T
    have hTterm : ∀ a ∈ T',
        p a * (Real.log (p a) - Real.log (q a)) =
          sp * Real.log (sp / tp) * rT a +
            sp * (rT a * (Real.log (rT a) - Real.log (wT a))) := by
      intro a ha
      by_cases hpa0 : p a = 0
      · simp [rT, sp, hpa0]
      · have hppos : 0 < p a := lt_of_le_of_ne (hp0 a) (Ne.symm hpa0)
        have hqpos : 0 < q a := hq0 a
        dsimp [rT, wT]
        rw [Real.log_div (ne_of_gt hsp0) (ne_of_gt htp0)]
        rw [Real.log_div (ne_of_gt hppos) (ne_of_gt hsp0)]
        rw [Real.log_div (ne_of_gt hqpos) (ne_of_gt htp0)]
        field_simp [ne_of_gt hsp0, ne_of_gt htp0]
        ring
    have hTdecomp :
        (∑ a ∈ T', p a * (Real.log (p a) - Real.log (q a))) =
          sp * Real.log (sp / tp) +
            sp * (∑ a ∈ T', rT a * (Real.log (rT a) - Real.log (wT a))) := by
      calc
        (∑ a ∈ T', p a * (Real.log (p a) - Real.log (q a)))
            = ∑ a ∈ T', (sp * Real.log (sp / tp) * rT a +
                sp * (rT a * (Real.log (rT a) - Real.log (wT a)))) :=
              Finset.sum_congr rfl (fun a ha => hTterm a ha)
        _ = sp * Real.log (sp / tp) * (∑ a ∈ T', rT a) +
              sp * (∑ a ∈ T', rT a * (Real.log (rT a) - Real.log (wT a))) := by
              rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
        _ = sp * Real.log (sp / tp) +
              sp * (∑ a ∈ T', rT a * (Real.log (rT a) - Real.log (wT a))) := by
              rw [hr1T]
              ring
    have hTge : sp * Real.log (sp / tp) ≤
        ∑ a ∈ T', p a * (Real.log (p a) - Real.log (q a)) := by
      have hmul : 0 ≤ sp * (∑ a ∈ T', rT a * (Real.log (rT a) - Real.log (wT a))) :=
        mul_nonneg (le_of_lt hsp0) hgibbsT
      linarith
    have htotal : finiteKL p q =
        (∑ a ∈ S, p a * (Real.log (p a) - Real.log (q a))) +
          (∑ a ∈ T', p a * (Real.log (p a) - Real.log (q a))) := by
      unfold finiteKL
      rw [← hsplit (fun a => p a * (Real.log (p a) - Real.log (q a)))]
    have hbin : binKL s t = s * Real.log (s / t) + sp * Real.log (sp / tp) := by
      dsimp [sp, tp]
      unfold binKL
      rw [Real.log_div (ne_of_gt hs0) (ne_of_gt ht0)]
      have h1s_ne : (1 - s) ≠ 0 := by linarith [hs_lt]
      have h1t_ne : (1 - t) ≠ 0 := by linarith [ht1]
      rw [Real.log_div h1s_ne h1t_ne]
    rw [hbin, htotal]
    linarith

/-- 总变差距离由正事件 `{q < p}` 上的质量差给出。 -/
lemma tvDistance_eq_posEvent {α : Type*} [Fintype α] (p q : α → ℝ)
    (hp1 : ∑ a, p a = 1) (hq1 : ∑ a, q a = 1) :
    tvDistance p q = ∑ a ∈ posEvent p q, (p a - q a) := by
  classical
  let S : Finset α := posEvent p q
  let T : Finset α := Finset.univ.filter (fun a => ¬ q a < p a)
  have hmemS : ∀ a, a ∈ S ↔ q a < p a := by
    intro a; simp [S, posEvent]
  have hmemT : ∀ a, a ∈ T ↔ p a ≤ q a := by
    intro a; simp [T]
  have hsplit : ∀ f : α → ℝ, (∑ a ∈ S, f a) + (∑ a ∈ T, f a) = ∑ a, f a := by
    intro f
    simpa [S, T] using sum_posEvent_add_compl p q f
  have hSabs : (∑ a ∈ S, |p a - q a|) = ∑ a ∈ S, (p a - q a) := by
    apply Finset.sum_congr rfl
    intro a ha
    have hlt : q a < p a := (hmemS a).mp ha
    exact abs_of_pos (sub_pos.mpr hlt)
  have hTabs : (∑ a ∈ T, |p a - q a|) = ∑ a ∈ T, (q a - p a) := by
    apply Finset.sum_congr rfl
    intro a ha
    have hle : p a ≤ q a := (hmemT a).mp ha
    rw [abs_of_nonpos (sub_nonpos.mpr hle)]
    ring
  have hpT : ∑ a ∈ T, p a = 1 - ∑ a ∈ S, p a := by
    have h := hsplit p
    rw [hp1] at h
    linarith
  have hqT : ∑ a ∈ T, q a = 1 - ∑ a ∈ S, q a := by
    have h := hsplit q
    rw [hq1] at h
    linarith
  have hTS : (∑ a ∈ T, (q a - p a)) = ∑ a ∈ S, (p a - q a) := by
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, hpT, hqT]
    ring
  have hsum_abs : (∑ a, |p a - q a|) = 2 * ∑ a ∈ S, (p a - q a) := by
    have h := hsplit (fun a => |p a - q a|)
    rw [hSabs, hTabs, hTS] at h
    rw [← h]
    ring
  unfold tvDistance
  rw [hsum_abs]
  ring

/-- T36：一般有限分布（参考分布 `q` 全支撑）的 KL-Pinsker 不等式。 -/
theorem T36_finite_pinsker {α : Type*} [Fintype α] (p q : α → ℝ)
    (hp0 : ∀ a, 0 ≤ p a) (hq0 : ∀ a, 0 < q a)
    (hp1 : ∑ a, p a = 1) (hq1 : ∑ a, q a = 1) :
    2 * (tvDistance p q)^2 ≤ finiteKL p q := by
  classical
  let S : Finset α := posEvent p q
  let T : Finset α := Finset.univ.filter (fun a => ¬ q a < p a)
  have hmemS : ∀ a, a ∈ S ↔ q a < p a := by
    intro a; simp [S, posEvent]
  have hmemT : ∀ a, a ∈ T ↔ p a ≤ q a := by
    intro a; simp [T]
  have htv := tvDistance_eq_posEvent p q hp1 hq1
  by_cases hSempty : S = ∅
  · have hp_le_q : ∀ a, p a ≤ q a := by
      intro a
      have haS : a ∉ S := by rw [hSempty]; simp
      have hnot : ¬ q a < p a := fun hlt => haS ((hmemS a).mpr hlt)
      exact le_of_not_gt hnot
    have hpq : p = q := by
      funext a
      have hsum0 : (∑ b, (q b - p b)) = 0 := by
        rw [Finset.sum_sub_distrib, hq1, hp1]
        ring
      have hnonneg : ∀ b ∈ (Finset.univ : Finset α), 0 ≤ q b - p b := by
        intro b _
        exact sub_nonneg.mpr (hp_le_q b)
      have hzero := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hsum0
      have ha := hzero a (Finset.mem_univ a)
      linarith
    rw [hpq]
    simp [finiteKL, tvDistance]
  · have hSne : S.Nonempty := Finset.nonempty_iff_ne_empty.mpr hSempty
    have hTne : T.Nonempty := by
      by_contra hT
      have hTempty : T = ∅ := Finset.not_nonempty_iff_eq_empty.mp hT
      have hle : ∀ a ∈ (Finset.univ : Finset α), q a ≤ p a := by
        intro a _
        by_contra hnot
        have hp_lt_q : p a < q a := lt_of_not_ge hnot
        have haT : a ∈ T := (hmemT a).mpr (le_of_lt hp_lt_q)
        rw [hTempty] at haT
        simp at haT
      have hstrict : ∃ a ∈ (Finset.univ : Finset α), q a < p a := by
        obtain ⟨a, ha⟩ := hSne
        exact ⟨a, Finset.mem_univ a, (hmemS a).mp ha⟩
      have hlt := Finset.sum_lt_sum hle hstrict
      linarith
    have hs0 : 0 < ∑ a ∈ S, p a := by
      obtain ⟨a, ha⟩ := hSne
      have hpa : 0 < p a := lt_trans (hq0 a) ((hmemS a).mp ha)
      exact lt_of_lt_of_le hpa
        (Finset.single_le_sum (fun b _ => hp0 b) ha)
    have ht0 : 0 < ∑ a ∈ S, q a := by
      obtain ⟨a, ha⟩ := hSne
      have hqa : 0 < q a := hq0 a
      exact lt_of_lt_of_le hqa
        (Finset.single_le_sum (fun b _ => le_of_lt (hq0 b)) ha)
    have hs_le : ∑ a ∈ S, p a ≤ 1 := by
      have h := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ S)
        (by intro a _ _; exact hp0 a)
      simpa [hp1] using h
    have ht_lt : ∑ a ∈ S, q a < 1 := by
      have hTpos : 0 < ∑ a ∈ T, q a := by
        obtain ⟨a, ha⟩ := hTne
        exact lt_of_lt_of_le (hq0 a)
          (Finset.single_le_sum (fun b _ => le_of_lt (hq0 b)) ha)
      have hsplitq := sum_posEvent_add_compl p q q
      have hsplitq' : (∑ a ∈ S, q a) + (∑ a ∈ T, q a) = 1 := by
        simpa [S, T, hq1] using hsplitq
      linarith
    have hevent := finiteKL_event_lower p q hp0 hq0 hp1 hq1 hs0 ht0 ht_lt
    have hevent' : binKL (∑ a ∈ S, p a) (∑ a ∈ S, q a) ≤ finiteKL p q := by
      simpa [S] using hevent
    have htvval : tvDistance p q = (∑ a ∈ S, p a) - (∑ a ∈ S, q a) := by
      rw [htv]
      dsimp [S]
      rw [Finset.sum_sub_distrib]
    by_cases hs_eq : (∑ a ∈ S, p a) = 1
    · have hbin := binKL_one_endpoint ht0 ht_lt
      have hbin' : 2 * (1 - ∑ a ∈ S, q a)^2 ≤
          binKL (∑ a ∈ S, p a) (∑ a ∈ S, q a) := by
        simpa [hs_eq] using hbin
      rw [htvval, hs_eq]
      linarith
    · have hs_lt : ∑ a ∈ S, p a < 1 := lt_of_le_of_ne hs_le hs_eq
      have hbin := T36_binary_pinsker hs0 hs_lt ht0 ht_lt
      rw [htvval]
      linarith

end FinitePinsker

/-! ## T39：连续时间路径泛函（长度作用量）的变分下界 -/

section ContinuousVariational

open MeasureTheory
open scoped Interval

/-- 连续路径长度泛函 `∫_0^1 ‖γ'(t)‖ dt`。 -/
noncomputable def pathLength {E : Type*} [NormedAddCommGroup E]
    (γ' : ℝ → E) : ℝ :=
  ∫ t in (0 : ℝ)..1, ‖γ' t‖

/-- 连续路径能量泛函 `∫_0^1 (1/2)‖γ'(t)‖^2 dt`。 -/
noncomputable def pathEnergy {E : Type*} [NormedAddCommGroup E]
    (γ' : ℝ → E) : ℝ :=
  ∫ t in (0 : ℝ)..1, (1 / 2 : ℝ) * ‖γ' t‖^2

/-- 连接两点的直线路径。 -/
def straightLine {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (a b : E) (t : ℝ) : E :=
  t • (b - a) + a

/-- T39：连续可微路径的长度不小于端点距离（变分下界 / 直线最短）。 -/
theorem T39_continuous_path_length_lower_bound {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {γ γ' : ℝ → E}
    (hderiv : ∀ x ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt γ (γ' x) x)
    (hint : IntervalIntegrable γ' volume (0 : ℝ) 1) :
    ‖γ 1 - γ 0‖ ≤ pathLength γ' := by
  have hftc : (∫ t in (0 : ℝ)..1, γ' t) = γ 1 - γ 0 :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint
  have hnorm : ‖∫ t in (0 : ℝ)..1, γ' t‖ ≤
      ∫ t in (0 : ℝ)..1, ‖γ' t‖ :=
    intervalIntegral.norm_integral_le_integral_norm
      (by norm_num : (0 : ℝ) ≤ 1)
  simpa [pathLength, hftc] using hnorm

lemma straightLine_hasDerivAt {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (a b : E) (t : ℝ) :
    HasDerivAt (straightLine a b) (b - a) t := by
  have h1 : HasDerivAt (fun x : ℝ => x • (b - a)) (b - a) t := by
    simpa using (hasDerivAt_id t).smul_const (b - a)
  have hconst : HasDerivAt (fun _ : ℝ => a) (0 : E) t :=
    hasDerivAt_const t a
  have hsum := h1.add hconst
  convert hsum using 1
  · funext x
    simp [straightLine]
  · simp

lemma straightLine_zero {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (a b : E) : straightLine a b 0 = a := by
  simp [straightLine]

lemma straightLine_one {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (a b : E) : straightLine a b 1 = b := by
  simp [straightLine]

/-- 常速度路径的长度等于端点距离。 -/
lemma pathLength_const {E : Type*} [NormedAddCommGroup E] (v : E) :
    pathLength (fun _ : ℝ => v) = ‖v‖ := by
  unfold pathLength
  simp

/-- 常速度路径的能量等于 `(1/2)‖v‖^2`。 -/
lemma pathEnergy_const {E : Type*} [NormedAddCommGroup E] (v : E) :
    pathEnergy (fun _ : ℝ => v) = (1 / 2 : ℝ) * ‖v‖^2 := by
  unfold pathEnergy
  simp

/-- 直线路径达到长度下界，故连续长度泛函的全局极小值恰为端点距离。 -/
theorem T39_straightLine_minimizes_length {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    (a b : E) {γ γ' : ℝ → E}
    (hderiv : ∀ x ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt γ (γ' x) x)
    (hint : IntervalIntegrable γ' volume (0 : ℝ) 1)
    (h0 : γ 0 = a) (h1 : γ 1 = b) :
    ‖b - a‖ ≤ pathLength γ' ∧
      pathLength (fun _ : ℝ => b - a) = ‖b - a‖ ∧
      (∀ t : ℝ, HasDerivAt (straightLine a b) (b - a) t) ∧
      straightLine a b 0 = a ∧ straightLine a b 1 = b := by
  have h := T39_continuous_path_length_lower_bound hderiv hint
  rw [h0, h1] at h
  exact ⟨h, pathLength_const (b - a), straightLine_hasDerivAt a b,
    straightLine_zero a b, straightLine_one a b⟩

/-- T39：连续可微路径的能量下界（积分 Cauchy–Schwarz / Hölder）。 -/
theorem T39_continuous_path_energy_lower_bound {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {γ γ' : ℝ → E}
    (hderiv : ∀ x ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt γ (γ' x) x)
    (hint : IntervalIntegrable γ' volume (0 : ℝ) 1)
    (hcont : ContinuousOn γ' (Set.Icc (0 : ℝ) 1)) :
    (1 / 2 : ℝ) * ‖γ 1 - γ 0‖^2 ≤ pathEnergy γ' := by
  let μ : Measure ℝ := volume.restrict (Set.Ioc (0 : ℝ) 1)
  obtain ⟨C, hC⟩ := isCompact_Icc.exists_bound_of_continuousOn hcont
  have hcontIoc : ContinuousOn γ' (Set.Ioc (0 : ℝ) 1) := by
    refine hcont.mono ?_
    intro x hx
    exact ⟨le_of_lt hx.1, hx.2⟩
  have hmeas : AEStronglyMeasurable (fun t : ℝ => ‖γ' t‖) μ := by
    apply ContinuousOn.aestronglyMeasurable
    · exact continuous_norm.comp_continuousOn hcontIoc
    · exact measurableSet_Ioc
  have hgMem : MemLp (fun t : ℝ => ‖γ' t‖) (ENNReal.ofReal 2) μ := by
    apply MemLp.of_bound hmeas C
    filter_upwards [ae_restrict_mem measurableSet_Ioc] with t ht
    have hle : ‖γ' t‖ ≤ C := hC t ⟨le_of_lt ht.1, ht.2⟩
    simpa [Real.norm_eq_abs, abs_of_nonneg (norm_nonneg (γ' t))] using hle
  have hfMem : MemLp (fun _ : ℝ => (1 : ℝ)) (ENNReal.ofReal 2) μ :=
    memLp_const (1 : ℝ)
  have hμone : (∫ _ : ℝ, (1 : ℝ) ∂μ) = 1 := by
    simp [μ]
  have hholder :=
    MeasureTheory.integral_mul_le_Lp_mul_Lq_of_nonneg
      (μ := μ) (p := 2) (q := 2)
      (f := fun _ : ℝ => (1 : ℝ)) (g := fun t : ℝ => ‖γ' t‖)
      (Real.holderConjugate_iff.mpr ⟨by norm_num, by norm_num⟩)
      (Filter.Eventually.of_forall (fun _ => zero_le_one))
      (Filter.Eventually.of_forall (fun _ => norm_nonneg _))
      hfMem hgMem
  have hInt_one_mul : (∫ a : ℝ, (1 : ℝ) * ‖γ' a‖ ∂μ) =
      ∫ a : ℝ, ‖γ' a‖ ∂μ := by
    rw [show (fun a : ℝ => (1 : ℝ) * ‖γ' a‖) = fun a : ℝ => ‖γ' a‖ by
      funext a
      ring]
  have hInt_one_sq : (∫ _ : ℝ, (1 : ℝ) ^ (2 : ℝ) ∂μ) = 1 := by
    have hfun : (fun _ : ℝ => (1 : ℝ) ^ (2 : ℝ)) = fun _ : ℝ => (1 : ℝ) := by
      funext a
      rw [Real.one_rpow]
    rw [hfun]
    exact hμone
  have hbound_rpow : (∫ t : ℝ, ‖γ' t‖ ∂μ) ≤
      (∫ t : ℝ, ‖γ' t‖ ^ (2 : ℝ) ∂μ) ^ (1 / 2 : ℝ) := by
    have h := hholder
    rw [hInt_one_mul, hInt_one_sq, Real.one_rpow, one_mul] at h
    exact h
  have hbound : (∫ t : ℝ, ‖γ' t‖ ∂μ) ≤
      (∫ t : ℝ, ‖γ' t‖^2 ∂μ) ^ (1 / 2 : ℝ) := by
    have hfun : (fun t : ℝ => ‖γ' t‖ ^ (2 : ℝ)) = fun t : ℝ => ‖γ' t‖^2 := by
      funext t
      exact Real.rpow_two _
    rw [hfun] at hbound_rpow
    exact hbound_rpow
  have hA_nonneg : 0 ≤ ∫ t : ℝ, ‖γ' t‖ ∂μ :=
    integral_nonneg (fun _ => norm_nonneg _)
  have hB_nonneg : 0 ≤ ∫ t : ℝ, ‖γ' t‖^2 ∂μ :=
    integral_nonneg (fun _ => sq_nonneg _)
  have hbound_sqrt : (∫ t : ℝ, ‖γ' t‖ ∂μ) ≤
      Real.sqrt (∫ t : ℝ, ‖γ' t‖^2 ∂μ) := by
    rw [Real.sqrt_eq_rpow]
    exact hbound
  have hsq : (∫ t : ℝ, ‖γ' t‖ ∂μ)^2 ≤ ∫ t : ℝ, ‖γ' t‖^2 ∂μ := by
    have hpow := pow_le_pow_left₀ hA_nonneg hbound_sqrt 2
    simpa [Real.sq_sqrt hB_nonneg] using hpow
  have hIntL : (∫ t in (0 : ℝ)..1, ‖γ' t‖) =
      ∫ t : ℝ, ‖γ' t‖ ∂μ := by
    rw [intervalIntegral.integral_of_le (by norm_num : (0 : ℝ) ≤ 1)]
  have hIntQ : (∫ t in (0 : ℝ)..1, ‖γ' t‖^2) =
      ∫ t : ℝ, ‖γ' t‖^2 ∂μ := by
    rw [intervalIntegral.integral_of_le (by norm_num : (0 : ℝ) ≤ 1)]
  have hlen := T39_continuous_path_length_lower_bound hderiv hint
  have hL_nonneg : 0 ≤ ∫ t in (0 : ℝ)..1, ‖γ' t‖ := by
    rw [hIntL]
    exact hA_nonneg
  have hlen_sq : ‖γ 1 - γ 0‖^2 ≤
      (∫ t in (0 : ℝ)..1, ‖γ' t‖)^2 :=
    pow_le_pow_left₀ (norm_nonneg _) hlen 2
  have hQ : (∫ t in (0 : ℝ)..1, ‖γ' t‖)^2 ≤
      ∫ t in (0 : ℝ)..1, ‖γ' t‖^2 := by
    rw [hIntL, hIntQ]
    exact hsq
  have hmain : ‖γ 1 - γ 0‖^2 ≤
      ∫ t in (0 : ℝ)..1, ‖γ' t‖^2 :=
    le_trans hlen_sq hQ
  have hE : pathEnergy γ' =
      (1 / 2 : ℝ) * ∫ t in (0 : ℝ)..1, ‖γ' t‖^2 := by
    unfold pathEnergy
    rw [intervalIntegral.integral_const_mul]
  rw [hE]
  exact mul_le_mul_of_nonneg_left hmain (by norm_num : (0 : ℝ) ≤ 1 / 2)

/-- 直线路径同时达到能量下界；常速度路径的能量等于 `(1/2)‖b-a‖^2`。 -/
theorem T39_straightLine_minimizes_energy {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    (a b : E) {γ γ' : ℝ → E}
    (hderiv : ∀ x ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt γ (γ' x) x)
    (hint : IntervalIntegrable γ' volume (0 : ℝ) 1)
    (hcont : ContinuousOn γ' (Set.Icc (0 : ℝ) 1))
    (h0 : γ 0 = a) (h1 : γ 1 = b) :
    (1 / 2 : ℝ) * ‖b - a‖^2 ≤ pathEnergy γ' ∧
      pathEnergy (fun _ : ℝ => b - a) = (1 / 2 : ℝ) * ‖b - a‖^2 := by
  have h := T39_continuous_path_energy_lower_bound hderiv hint hcont
  rw [h0, h1] at h
  exact ⟨h, pathEnergy_const (b - a)⟩

end ContinuousVariational

/-! ## T40：可学习输运门控基础命题（DEV，非学习收敛保证） -/

section GateFramework

/-- 门控关断时，单步增量 `κ k • v k` 为零，因此状态保持不变。 -/
def gatedTrajectory {E : Type*} [AddCommGroup E] [Module ℝ E]
    (z0 : E) (v : ℕ → E) (κ : ℕ → ℝ) : ℕ → E
  | 0 => z0
  | k + 1 => gatedTrajectory z0 v κ k + κ k • v k

theorem T40_zero_gate_keeps_state {E : Type*} [AddCommGroup E] [Module ℝ E]
    (z0 : E) (v : ℕ → E) (κ : ℕ → ℝ) (k : ℕ) (hκ : κ k = 0) :
    gatedTrajectory z0 v κ (k + 1) = gatedTrajectory z0 v κ k := by
  simp [gatedTrajectory, hκ]

/-- 若某步之后门控持续为零，则此后状态恒等于该步状态。 -/
theorem T40_closed_gate_identity_from {E : Type*} [AddCommGroup E] [Module ℝ E]
    (z0 : E) (v : ℕ → E) (κ : ℕ → ℝ) (k₀ n : ℕ)
    (hclosed : ∀ j, k₀ ≤ j → κ j = 0) :
    gatedTrajectory z0 v κ (k₀ + n) = gatedTrajectory z0 v κ k₀ := by
  induction n with
  | zero => rfl
  | succ n ih =>
      have hstep : κ (k₀ + n) = 0 := hclosed (k₀ + n) (Nat.le_add_right _ _)
      calc
        gatedTrajectory z0 v κ (k₀ + n + 1)
            = gatedTrajectory z0 v κ (k₀ + n) := by
                simpa [Nat.add_assoc] using
                  T40_zero_gate_keeps_state z0 v κ (k₀ + n) hstep
        _ = gatedTrajectory z0 v κ k₀ := ih

/-- 门控初始关闭意味着整条轨迹恒等于起点（对任意步数）。 -/
theorem T40_closed_gate_identity {E : Type*} [AddCommGroup E] [Module ℝ E]
    (z0 : E) (v : ℕ → E) (κ : ℕ → ℝ) (_h0 : κ 0 = 0)
    (hclosed : ∀ j, κ j = 0) (n : ℕ) :
    gatedTrajectory z0 v κ n = z0 := by
  have h := T40_closed_gate_identity_from z0 v κ 0 n (fun j _ => hclosed j)
  simpa [gatedTrajectory] using h

/-- 二分支代价：`true` 选择输运分支 C1，`false` 选择纯读出/恒等分支 C0。 -/
def gatedBranchCost (a : Bool) (C0 C1 : ℝ) : ℝ :=
  if a then C1 else C0

/-- 理想 oracle 门控选择代价更小的分支；相等时选择不输运（最小干预）。 -/
noncomputable def oracleGate (C0 C1 : ℝ) : Bool :=
  decide (C1 < C0)

theorem T40_oracle_gate_is_min (C0 C1 : ℝ) :
    gatedBranchCost (oracleGate C0 C1) C0 C1 = min C0 C1 := by
  unfold oracleGate gatedBranchCost
  by_cases h : C1 < C0
  · simp [h, min_eq_right (le_of_lt h)]
  · have hle : C0 ≤ C1 := le_of_not_gt h
    simp [h, min_eq_left hle]

/-- 正确选择 oracle 分支时额外代价为 0；错误分支的额外代价等于分支代价差。 -/
theorem T40_gate_excess_eq (a : Bool) (C0 C1 : ℝ) :
    gatedBranchCost a C0 C1 - min C0 C1 =
      if a = oracleGate C0 C1 then 0 else |C1 - C0| := by
  unfold oracleGate gatedBranchCost
  by_cases h : C1 < C0
  · have hmin : min C0 C1 = C1 := min_eq_right (le_of_lt h)
    cases a <;> simp [h, hmin, abs_of_neg (sub_neg.mpr h)] <;> ring
  · have hmin : min C0 C1 = C0 := min_eq_left (le_of_not_gt h)
    cases a <;> simp [h, hmin, abs_of_nonneg (sub_nonneg.mpr (le_of_not_gt h))] <;> ring

/-- 阈值门控：`r > τ` 时打开。 -/
noncomputable def thresholdGate (r τ : ℝ) : Bool :=
  decide (τ < r)

/-- 残差估计误差不超过 ε 且真实残差高于 τ+ε 时，阈值门控一定打开。 -/
theorem T40_threshold_gate_open_of_high {r rhat τ ε : ℝ}
    (herr : |rhat - r| ≤ ε) (hhi : τ + ε < r) :
    thresholdGate rhat τ = true := by
  unfold thresholdGate
  have hlow : r - ε ≤ rhat := by
    have := (abs_le.mp herr).1
    linarith
  have : τ < rhat := by linarith
  simp [this]

/-- 残差估计误差不超过 ε 且真实残差低于 τ-ε 时，阈值门控一定关闭。 -/
theorem T40_threshold_gate_closed_of_low {r rhat τ ε : ℝ}
    (herr : |rhat - r| ≤ ε) (hlo : r < τ - ε) :
    thresholdGate rhat τ = false := by
  unfold thresholdGate
  have hhigh : rhat ≤ r + ε := by
    have := (abs_le.mp herr).2
    linarith
  have : ¬ τ < rhat := by linarith
  simp [this]

/-- 若门控只在边界区间 `[τ-ε, τ+ε]` 内可能判错，则区间外一定正确。 -/
theorem T40_threshold_gate_correct_outside_margin {r rhat τ ε : ℝ}
    (herr : |rhat - r| ≤ ε) :
    (r > τ + ε → thresholdGate rhat τ = true) ∧
    (r < τ - ε → thresholdGate rhat τ = false) := by
  exact ⟨fun h => T40_threshold_gate_open_of_high herr h,
    fun h => T40_threshold_gate_closed_of_low herr h⟩

end GateFramework

/-! ## T41：方向单位化后的几何步长界（方向与步长解耦） -/

/-- 逐 token 单位方向：非零向量归一化到单位球面；零向量保持零。 -/
noncomputable def unitDirection {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (v : E) : E := (‖v‖⁻¹) • v

/-- 单位方向的范数 ≤ 1（零向量为 0，非零向量为 1）。 -/
theorem T41_unitDirection_norm_le_one {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (v : E) : ‖unitDirection v‖ ≤ 1 := by
  unfold unitDirection
  have hinv : 0 ≤ ‖v‖⁻¹ := inv_nonneg.mpr (norm_nonneg v)
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hinv]
  by_cases h : ‖v‖ = 0
  · simp [h]
  · rw [inv_mul_cancel₀ h]

/-- 若每一步方向范数 ≤ 1 且标量步长 Δ_k ≥ 0，则 K 步位移范数 ≤ Σ Δ_k。 -/
theorem T41_normalized_step_displacement_le
    {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (K : ℕ) (Δ : ℕ → ℝ) (v : ℕ → E)
    (hΔ : ∀ k ∈ Finset.range K, 0 ≤ Δ k)
    (hv : ∀ k ∈ Finset.range K, ‖v k‖ ≤ 1) :
    ‖Finset.sum (Finset.range K) (fun k => Δ k • v k)‖
      ≤ Finset.sum (Finset.range K) (fun k => Δ k) := by
  calc
    ‖Finset.sum (Finset.range K) (fun k => Δ k • v k)‖
        ≤ Finset.sum (Finset.range K) (fun k => ‖Δ k • v k‖) :=
          norm_sum_le (Finset.range K) (fun k => Δ k • v k)
    _ = Finset.sum (Finset.range K) (fun k => Δ k * ‖v k‖) := by
          apply Finset.sum_congr rfl
          intro k hk
          rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hΔ k hk)]
    _ ≤ Finset.sum (Finset.range K) (fun k => Δ k) := by
          apply Finset.sum_le_sum
          intro k hk
          exact mul_le_of_le_one_right (hΔ k hk) (hv k hk)

/-- 单位方向 SPT：K 步累积位移范数由步长和 ΣΔ_k 控制（T41 主结论）。 -/
theorem T41_unitDirection_trajectory_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (K : ℕ) (Δ : ℕ → ℝ) (v : ℕ → E)
    (hΔ : ∀ k ∈ Finset.range K, 0 ≤ Δ k) :
    ‖Finset.sum (Finset.range K) (fun k => Δ k • unitDirection (v k))‖
      ≤ Finset.sum (Finset.range K) (fun k => Δ k) :=
  T41_normalized_step_displacement_le K Δ (fun k => unitDirection (v k)) hΔ
    (fun k _ => T41_unitDirection_norm_le_one (v k))

/-- 反例：不单位化时，仅约束标量步长不能约束位移幅度（标量 Δ>0, 速度 v=2）。 -/
theorem T41_scalar_step_does_not_bound_displacement
    (Δ : ℝ) (hΔ : 0 < Δ) : ∃ v : ℝ, ‖Δ • v‖ > |Δ| := by
  refine ⟨2, ?_⟩
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos hΔ]
  norm_num
  linarith

end ZStatePathTransport
