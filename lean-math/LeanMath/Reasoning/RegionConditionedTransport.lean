import Mathlib

/-!
# 区域化目标、条件 PSCO 与条件 Flow 的有限数学核心（DEV §2.2.237）

对应 math/dev.md §2.2.237 的三块补齐方案：

1. **区域化文本目标**：文本区域 `R = [l,u]`、投影 `clamp l u`、区域能量
   `regionEnergy`；投影是区域上的最近点，零能量 iff 在区域内，固定点集恰为区域。
2. **条件 PSCO**：
   - 严格收缩 `|f x - f y| ≤ q |x-y|, q<1` 至多有一个不动点（否定“严格全维收缩
     可以产生区域不动点”）；
   - 中性方向示例 `(x,y) ↦ (a x + b, y)` 的固定点是一条线（区域需要非严格方向）；
   - 投影收缩 `projOp l u a b x = clamp l u (a x+b)` 映射进区域、以 `a` 收缩、
     唯一不动点 `clamp l u (b/(1-a))`，并给出 `a^n` 误差界；
   - 条件族 `condOp l u a b c`：对每个固定条件 `c`，上述性质成立；固定条件的复合
     仍是收缩（`a₂ a₁ < 1`）。
3. **条件 Flow**：直线路径 `linearPath z1 z2 t` 的端点、区间凸性（两端在区域内
   则整条路径在区域内）、恒定目标速度的 Euler 离散精确到达 `z2`（`N≠0`），
   从而条件端点 `z2∈R(c)` 时终点落在区域内。

边界：本文件只证明标量/逐坐标与固定条件的有限代数核心；不证明高维流形投影、
学习到的速度场/算子、条件依赖状态时的外层收缩、CFM 分布收敛、ODE 全局误差、
区域覆盖率/多样性、语义接地、训练收益或默认配置。`linearPath`/Euler 只对应
“若速度场在路径上等于目标速度”的精确代数情形；实际网络误差不在证明内。
-/

namespace RegionConditionedTransport

/-! ## 1. 区域、投影与区域能量 -/

/-- 标量闭区间区域 `[l,u]`；高维按坐标直积（sup 范数）逐坐标应用。 -/
def Region (l u : ℝ) : Set ℝ := {x : ℝ | l ≤ x ∧ x ≤ u}

/-- 到区间 `[l,u]` 的投影（clamp）。 -/
noncomputable def clamp (l u x : ℝ) : ℝ := min u (max l x)

theorem clamp_mem {l u x : ℝ} (hl : l ≤ u) : clamp l u x ∈ Region l u := by
  unfold clamp Region
  constructor
  · exact le_min hl (le_max_left l x)
  · exact min_le_left u (max l x)

theorem clamp_eq_self_of_mem {l u x : ℝ} (hx : x ∈ Region l u) : clamp l u x = x := by
  rcases hx with ⟨hxl, hxu⟩
  unfold clamp
  rw [max_eq_right_iff.mpr hxl, min_eq_right_iff.mpr hxu]

theorem clamp_fixed_iff {l u x : ℝ} (hl : l ≤ u) :
    clamp l u x = x ↔ x ∈ Region l u := by
  constructor
  · intro h
    rw [← h]
    exact clamp_mem hl
  · intro hx
    exact clamp_eq_self_of_mem hx

/-- 投影 `clamp` 是 1-Lipschitz：`|clamp x - clamp y| ≤ |x-y|`。 -/
theorem clamp_lipschitz (l u x y : ℝ) :
    |clamp l u x - clamp l u y| ≤ |x - y| := by
  have h1 : |clamp l u x - clamp l u y| ≤
      max |u - u| |max l x - max l y| := by
    unfold clamp
    exact abs_min_sub_min_le_max u (max l x) u (max l y)
  have h2 : |max l x - max l y| ≤ |x - y| := by
    rw [max_comm l x, max_comm l y]
    exact abs_max_sub_max_le_abs x y l
  simp at h1
  exact h1.trans h2

/-- 投影的固定点集恰为区域本身（非严格 1-Lipschitz 映射可以有区域不动点集）。 -/
theorem clamp_fixed_set (l u : ℝ) (hl : l ≤ u) :
    {x : ℝ | clamp l u x = x} = Region l u := by
  ext x
  exact clamp_fixed_iff hl

/-- 投影是区域上的最近点：对任意 `y ∈ Region l u`，`|x - clamp x| ≤ |x-y|`。 -/
theorem clamp_min_dist {l u x y : ℝ} (hl : l ≤ u) (hy : y ∈ Region l u) :
    |x - clamp l u x| ≤ |x - y| := by
  rcases hy with ⟨hyl, hyu⟩
  rcases le_total x l with hxl | hxl
  · have hcl : clamp l u x = l := by
      unfold clamp
      rw [max_eq_left_iff.mpr hxl, min_eq_right_iff.mpr hl]
    rw [hcl, abs_of_nonpos (by linarith : x - l ≤ 0),
      abs_of_nonpos (by linarith : x - y ≤ 0)]
    linarith
  · rcases le_total u x with hxu | hxu
    · have hcl : clamp l u x = u := by
        unfold clamp
        rw [max_eq_right_iff.mpr hxl, min_eq_left_iff.mpr hxu]
      rw [hcl, abs_of_nonneg (by linarith : 0 ≤ x - u),
        abs_of_nonneg (by linarith : 0 ≤ x - y)]
      linarith
    · have hmem : x ∈ Region l u := ⟨hxl, hxu⟩
      rw [clamp_eq_self_of_mem hmem, sub_self, abs_zero]
      exact abs_nonneg _

/-- 区域能量：到区域的投影距离；零 iff 在区域内。 -/
noncomputable def regionEnergy (l u x : ℝ) : ℝ := |x - clamp l u x|

theorem regionEnergy_eq_zero_iff {l u x : ℝ} (hl : l ≤ u) :
    regionEnergy l u x = 0 ↔ x ∈ Region l u := by
  unfold regionEnergy
  rw [abs_eq_zero]
  constructor
  · intro h
    have hx : x = clamp l u x := sub_eq_zero.mp h
    rw [hx]
    exact clamp_mem hl
  · intro hx
    have hfix : clamp l u x = x := clamp_eq_self_of_mem hx
    rw [hfix, sub_self]

/-! ## 2. 严格收缩不能有区域不动点 -/

/-- 严格收缩（`0≤q<1`）在实线上至多有一个不动点。 -/
theorem fixed_point_unique_of_contraction
    {f : ℝ → ℝ} {q : ℝ} (_hq0 : 0 ≤ q) (hq1 : q < 1)
    (hf : ∀ x y, |f x - f y| ≤ q * |x - y|)
    {x y : ℝ} (hx : f x = x) (hy : f y = y) : x = y := by
  have h : |x - y| ≤ q * |x - y| := by
    calc
      |x - y| = |f x - f y| := by rw [hx, hy]
      _ ≤ q * |x - y| := hf x y
  have hnonneg : 0 ≤ |x - y| := abs_nonneg _
  have hle : |x - y| ≤ 0 := by
    have hpos : 0 < 1 - q := by linarith
    have hprod : 0 ≤ (1 - q) * |x - y| := mul_nonneg (le_of_lt hpos) hnonneg
    nlinarith
  have hzero : |x - y| = 0 := le_antisymm hle hnonneg
  exact sub_eq_zero.mp (abs_eq_zero.mp hzero)

/-- 中性方向示例：`(x,y) ↦ (a x+b, y)`（`a<1`）的固定点集是整条直线，
    不是单点——区域不动点集必须保留中性/切向方向（非严格收缩）。 -/
noncomputable def partialOp (a b : ℝ) (p : ℝ × ℝ) : ℝ × ℝ := (a * p.1 + b, p.2)

theorem partialOp_fixed_points_nonsingleton (a b : ℝ) (ha : a < 1) :
    ∃ p q : ℝ × ℝ, p ≠ q ∧ partialOp a b p = p ∧ partialOp a b q = q := by
  let x : ℝ := b / (1 - a)
  have hden : 1 - a ≠ 0 := ne_of_gt (sub_pos.mpr ha)
  have hx : a * x + b = x := by
    dsimp [x]
    field_simp [hden]
    ring
  refine ⟨(x, 0), (x, 1), ?_, ?_, ?_⟩
  · intro h
    have : (0 : ℝ) = 1 := congrArg Prod.snd h
    norm_num at this
  · unfold partialOp
    rw [hx]
  · unfold partialOp
    rw [hx]

/-- 外层状态依赖映射可以放大（即使内层仿射系数是收缩的）；这不是当前
    PSCO 状态依赖迭代收敛的证明，而是“内层收缩不推出外层收缩”的反例。 -/
theorem outer_map_can_expand :
    ∃ f : ℝ → ℝ, (∀ x y, |f x - f y| = 4 * |x - y|) ∧
      ¬ (∀ x y, |f x - f y| ≤ (1 / 2 : ℝ) * |x - y|) := by
  refine ⟨fun x => 4 * x, ?_, ?_⟩
  · intro x y
    rw [show 4 * x - 4 * y = 4 * (x - y) by ring, abs_mul,
      abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 4)]
  · intro h
    have h01 := h 0 1
    norm_num at h01

/-! ## 3. 投影收缩（条件 PSCO 的标量核心） -/

/-- 投影收缩算子：先做仿射收缩 `x ↦ a x+b`，再投影到区域 `[l,u]`。 -/
noncomputable def projOp (l u a b : ℝ) (x : ℝ) : ℝ := clamp l u (a * x + b)

theorem projOp_mapsTo_region {l u a b x : ℝ} (hl : l ≤ u) :
    projOp l u a b x ∈ Region l u :=
  clamp_mem hl

theorem projOp_contractive (l u a b x y : ℝ) (ha0 : 0 ≤ a) :
    |projOp l u a b x - projOp l u a b y| ≤ a * |x - y| := by
  unfold projOp
  calc
    |clamp l u (a * x + b) - clamp l u (a * y + b)|
        ≤ |(a * x + b) - (a * y + b)| := clamp_lipschitz l u _ _
    _ = |a * (x - y)| := by
      congr 1
      ring
    _ = |a| * |x - y| := abs_mul _ _
    _ = a * |x - y| := by rw [abs_of_nonneg ha0]

/-- 若 `a x* + b = x*`，则投影后 `clamp x*` 是 `projOp` 的不动点。 -/
theorem clamp_affine_projection {l u a b : ℝ} (hl : l ≤ u) (ha1 : a < 1)
    (hfix : a * (b / (1 - a)) + b = b / (1 - a)) :
    clamp l u (a * clamp l u (b / (1 - a)) + b) =
      clamp l u (b / (1 - a)) := by
  let xs : ℝ := b / (1 - a)
  have hxs : a * xs + b = xs := hfix
  have hb : b = (1 - a) * xs := by linarith
  by_cases hxl : xs ≤ l
  · have hcl : clamp l u xs = l := by
      unfold clamp
      rw [max_eq_left_iff.mpr hxl, min_eq_right_iff.mpr hl]
    rw [hcl]
    have hle : a * l + b ≤ l := by
      have hdiff : a * l + b - l = (1 - a) * (xs - l) := by
        rw [hb]
        ring
      have hprod : (1 - a) * (xs - l) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith)
      linarith
    unfold clamp
    rw [max_eq_left_iff.mpr hle, min_eq_right_iff.mpr hl]
  · have hlx : l ≤ xs := le_of_not_ge hxl
    by_cases hxu : u ≤ xs
    · have hcl : clamp l u xs = u := by
        unfold clamp
        rw [max_eq_right_iff.mpr hlx, min_eq_left_iff.mpr hxu]
      rw [hcl]
      have hge : u ≤ a * u + b := by
        have hdiff : a * u + b - u = (1 - a) * (xs - u) := by
          rw [hb]
          ring
        have hprod : 0 ≤ (1 - a) * (xs - u) :=
          mul_nonneg (by linarith) (by linarith)
        linarith
      unfold clamp
      rw [max_eq_right_iff.mpr (by linarith : l ≤ a * u + b),
        min_eq_left_iff.mpr hge]
    · have hxmem : xs ∈ Region l u := ⟨hlx, le_of_not_ge hxu⟩
      have hcl : clamp l u xs = xs := clamp_eq_self_of_mem hxmem
      rw [hcl, hxs, hcl]

/-- 投影收缩的唯一不动点是投影后的仿射不动点 `clamp l u (b/(1-a))`。 -/
theorem projOp_fixed_point_formula {l u a b : ℝ}
    (hl : l ≤ u) (ha1 : a < 1) :
    projOp l u a b (clamp l u (b / (1 - a))) = clamp l u (b / (1 - a)) := by
  have hden : 1 - a ≠ 0 := ne_of_gt (sub_pos.mpr ha1)
  have hfix : a * (b / (1 - a)) + b = b / (1 - a) := by
    field_simp [hden]
    ring
  exact clamp_affine_projection hl ha1 hfix

/-- 投影收缩的 `n` 步误差界：`|projOp^[n] x - p*| ≤ a^n |x - p*|`。 -/
theorem projOp_iterate_error_le {l u a b x : ℝ}
    (hl : l ≤ u) (ha0 : 0 ≤ a) (ha1 : a < 1) (n : ℕ) :
    |(projOp l u a b)^[n] x - clamp l u (b / (1 - a))|
      ≤ a ^ n * |x - clamp l u (b / (1 - a))| := by
  let p : ℝ := clamp l u (b / (1 - a))
  have hp : projOp l u a b p = p := projOp_fixed_point_formula hl ha1
  have hcon : ∀ y, |projOp l u a b y - p| ≤ a * |y - p| := by
    intro y
    have h := projOp_contractive l u a b y p ha0
    simpa [hp] using h
  induction n with
  | zero => simp
  | succ n ih =>
      rw [Function.iterate_succ_apply']
      calc
        |projOp l u a b ((projOp l u a b)^[n] x) - p|
            ≤ a * |(projOp l u a b)^[n] x - p| := hcon _
        _ ≤ a * (a ^ n * |x - p|) :=
          mul_le_mul_of_nonneg_left ih ha0
        _ = a ^ (n + 1) * |x - p| := by ring

/-- 固定条件的投影收缩族：每个条件 `c` 有各自的区域、收缩系数与不动点。 -/
noncomputable def condOp {C : Type*} (l u a b : C → ℝ) (c : C) (x : ℝ) : ℝ :=
  clamp (l c) (u c) (a c * x + b c)

theorem condOp_projected_contraction {C : Type*} (l u a b : C → ℝ) (c : C)
    (hl : l c ≤ u c) (ha0 : 0 ≤ a c) (ha1 : a c < 1) :
    (∀ x, condOp l u a b c x ∈ Region (l c) (u c)) ∧
    (∀ x y, |condOp l u a b c x - condOp l u a b c y| ≤ a c * |x - y|) ∧
    condOp l u a b c (clamp (l c) (u c) (b c / (1 - a c))) =
      clamp (l c) (u c) (b c / (1 - a c)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro x
    exact clamp_mem hl
  · intro x y
    unfold condOp
    calc
      |clamp (l c) (u c) (a c * x + b c) - clamp (l c) (u c) (a c * y + b c)|
          ≤ |(a c * x + b c) - (a c * y + b c)| := clamp_lipschitz _ _ _ _
      _ = |a c * (x - y)| := by
        congr 1
        ring
      _ = |a c| * |x - y| := abs_mul _ _
      _ = a c * |x - y| := by rw [abs_of_nonneg ha0]
  · have hden : 1 - a c ≠ 0 := ne_of_gt (sub_pos.mpr ha1)
    have hfix : a c * (b c / (1 - a c)) + b c = b c / (1 - a c) := by
      field_simp [hden]
      ring
    exact clamp_affine_projection hl ha1 hfix

/-- 固定条件复合的收缩常数相乘；`a₂ a₁ < 1` 时仍是严格收缩。 -/
theorem projOp_comp_contractive {l1 u1 l2 u2 a1 b1 a2 b2 x y : ℝ}
    (h1 : 0 ≤ a1) (h2 : 0 ≤ a2) :
    |projOp l2 u2 a2 b2 (projOp l1 u1 a1 b1 x) -
        projOp l2 u2 a2 b2 (projOp l1 u1 a1 b1 y)|
      ≤ (a2 * a1) * |x - y| := by
  calc
    |projOp l2 u2 a2 b2 (projOp l1 u1 a1 b1 x) -
        projOp l2 u2 a2 b2 (projOp l1 u1 a1 b1 y)|
        ≤ a2 * |projOp l1 u1 a1 b1 x - projOp l1 u1 a1 b1 y| :=
          projOp_contractive _ _ _ _ _ _ h2
    _ ≤ a2 * (a1 * |x - y|) :=
      mul_le_mul_of_nonneg_left (projOp_contractive _ _ _ _ x y h1) h2
    _ = (a2 * a1) * |x - y| := by ring

/-! ## 4. 条件 Flow：路径、凸性与精确 Euler 端点 -/

/-- 直线插值路径 `z_t=(1-t) z₁ + t z₂`。 -/
noncomputable def linearPath (z1 z2 t : ℝ) : ℝ := (1 - t) * z1 + t * z2

theorem linearPath_zero (z1 z2 : ℝ) : linearPath z1 z2 0 = z1 := by
  simp [linearPath]

theorem linearPath_one (z1 z2 : ℝ) : linearPath z1 z2 1 = z2 := by
  simp [linearPath]

/-- 区间凸性：若两端都在区域内且 `0≤t≤1`，则整条直线路径都在区域内。 -/
theorem linearPath_mem_region {l u z1 z2 t : ℝ}
    (hz1 : z1 ∈ Region l u) (hz2 : z2 ∈ Region l u)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    linearPath z1 z2 t ∈ Region l u := by
  rcases hz1 with ⟨hz1l, hz1u⟩
  rcases hz2 with ⟨hz2l, hz2u⟩
  unfold linearPath Region
  constructor
  · have h1 : (1 - t) * l ≤ (1 - t) * z1 :=
      mul_le_mul_of_nonneg_left hz1l (by linarith)
    have h2 : t * l ≤ t * z2 := mul_le_mul_of_nonneg_left hz2l ht0
    nlinarith
  · have h1 : (1 - t) * z1 ≤ (1 - t) * u :=
      mul_le_mul_of_nonneg_left hz1u (by linarith)
    have h2 : t * z2 ≤ t * u := mul_le_mul_of_nonneg_left hz2u ht0
    nlinarith

theorem linearPath_endpoint_mem_region {l u z1 z2 : ℝ}
    (hz2 : z2 ∈ Region l u) : linearPath z1 z2 1 ∈ Region l u := by
  simpa [linearPath_one] using hz2

/-- 恒定目标速度 `(z₂-z₁)` 的显式 Euler 步（步长 `1/N`）。 -/
noncomputable def eulerStep (N : ℕ) (z1 z2 z : ℝ) : ℝ :=
  z + (z2 - z1) / (N : ℝ)

noncomputable def eulerIter (N : ℕ) (z1 z2 : ℝ) : ℕ → ℝ
  | 0 => z1
  | k + 1 => eulerStep N z1 z2 (eulerIter N z1 z2 k)

theorem eulerIter_eq (N : ℕ) (z1 z2 : ℝ) (k : ℕ) :
    eulerIter N z1 z2 k = z1 + (k : ℝ) * ((z2 - z1) / (N : ℝ)) := by
  induction k with
  | zero => simp [eulerIter]
  | succ k ih =>
      simp [eulerIter, eulerStep, ih, Nat.cast_add, Nat.cast_one]
      ring

/-- 若速度场在路径上精确等于目标速度 `z₂-z₁`，`N≠0` 步 Euler 精确到达 `z₂`。 -/
theorem eulerIter_reaches_target {N : ℕ} (hN : N ≠ 0) (z1 z2 : ℝ) :
    eulerIter N z1 z2 N = z2 := by
  rw [eulerIter_eq]
  have hN' : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN
  field_simp [hN']
  ring

/-- 条件 Flow 端点区域性质：若条件 `c` 的目标端点 `z₂ ∈ R(c)`，则精确
    Euler 输运终点也在 `R(c)` 内。 -/
theorem conditioned_euler_endpoint_mem_region {C : Type*}
    (l u : C → ℝ) (c : C) (z1 z2 : ℝ) (N : ℕ)
    (hN : N ≠ 0) (hz2 : z2 ∈ Region (l c) (u c)) :
    eulerIter N z1 z2 N ∈ Region (l c) (u c) := by
  rw [eulerIter_reaches_target hN]
  exact hz2

/-! ## 条件泄漏：线性插值 + 源点输入使目标速度与条件无关（DEV §2.2.253 / C763）

训练目标 `z_t = linearPath z1 z2 t`、`v_target = z2 - z1`，且速度网络输入包含
`(z_t, t, z1)` 时，对任意 `t ≠ 0`，`(z_t - z1)/t = z2 - z1`：目标速度是
`(z_t, t, z1)` 的确定性函数，不依赖条件 `cond`。因此条件无关 shortcut 场在
`t ≠ 0` 上逐点达到零误差；条件对比 hinge 在 Bayes 最优处没有可辨识优势。
-/

/-- 目标速度 `z₂ - z₁`。 -/
noncomputable def targetVelocity (z1 z2 : ℝ) : ℝ := z2 - z1

/-- 精确泄漏恒等式：`t ≠ 0` 时 `(linearPath z1 z2 t - z1)/t = z2 - z1`。 -/
theorem linearPath_shortcut_eq_targetVelocity {z1 z2 t : ℝ} (ht : t ≠ 0) :
    (linearPath z1 z2 t - z1) / t = targetVelocity z1 z2 := by
  unfold linearPath targetVelocity
  field_simp [ht]
  ring

/-- 条件无关 shortcut 场的逐点平方误差为 0（`t ≠ 0` 上条件无关类达到全局最优）。 -/
theorem linearPath_shortcut_sq_error_zero {z1 z2 t : ℝ} (ht : t ≠ 0) :
    ((linearPath z1 z2 t - z1) / t - targetVelocity z1 z2) ^ 2 = 0 := by
  rw [linearPath_shortcut_eq_targetVelocity ht]
  ring

/-- 有限维逐坐标版本：对任意 `d` 与逐坐标线性插值，shortcut 等于目标速度。 -/
theorem linearPath_shortcut_eq_targetVelocity_vec {d : ℕ}
    {z1 z2 : Fin d → ℝ} {t : ℝ} (ht : t ≠ 0) :
    (fun i => (linearPath (z1 i) (z2 i) t - z1 i) / t)
      = fun i => targetVelocity (z1 i) (z2 i) := by
  funext i
  exact linearPath_shortcut_eq_targetVelocity ht

/-! ## 查表条件编码的 heldout 不可辨识（DEV §2.2.253 补充 / C744 静态核对）

命令条件模式 `encode_cond(c) = cond_proj(LayerNorm(E[c]))` 只使用命令 ID 查表行。
若训练损失只依赖已见命令集合 `S` 的行，则任意未见命令 `h ∉ S` 的嵌入行取值
不改变训练损失：同一训练数据下存在无穷多个训练损失完全相同的嵌入表，heldout
响应不由训练目标约束。
-/

theorem lookup_heldout_unidentifiable {K : ℕ} (S : Finset (Fin K)) (h : Fin K)
    (hh : h ∉ S) (L : (Fin K → ℝ) → ℝ)
    (hL : ∀ E E' : Fin K → ℝ, (∀ i ∈ S, E i = E' i) → L E = L E')
    (v v' : ℝ) (E : Fin K → ℝ) :
    L (Function.update E h v) = L (Function.update E h v') := by
  apply hL
  intro i hi
  have hih : i ≠ h := fun hEq => hh (hEq ▸ hi)
  simp [Function.update, hih]

/-! ## 因子化条件编码的仿射迁移边界（DEV §2.2.253 补充 / 未来预注册前提）

若条件位移写成 `Δ(c) = a(c) · u`（共享方向 `u` + 标量幅度读出 `a(c)=w·φ(c)+b`），
且 heldout 条件特征 `φ_h` 位于 seen 条件特征的仿射包 `φ_h = Σ α_i φ_i`（`Σ α_i = 1`），
则线性幅度读出在 heldout 上的预测等于 seen 幅度的同一仿射组合；且幅度读出对特征
差满足 Lipschitz 界 `|a(c)-a(c')| ≤ |w|·|φ(c)-φ(c')|`。这只是线性可迁移的充分结构，
不保证真实数据满足仿射/线性前提，也不替代预注册验证。
-/

theorem affine_feature_amplitude_transfer {ι : Type*} [Fintype ι]
    (w b : ℝ) (φ : ι → ℝ) (α : ι → ℝ) (hα : ∑ i, α i = 1)
    (φh : ℝ) (hφh : φh = ∑ i, α i * φ i)
    (a : ι → ℝ) (ha : ∀ i, a i = w * φ i + b) :
    w * φh + b = ∑ i, α i * a i := by
  have hb : b = ∑ i, α i * b := by
    rw [← Finset.sum_mul, hα, one_mul]
  calc
    w * φh + b = w * (∑ i, α i * φ i) + b := by rw [hφh]
    _ = (∑ i, α i * (w * φ i)) + b := by
      rw [Finset.mul_sum]
      congr 1
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = (∑ i, α i * (w * φ i)) + ∑ i, α i * b := by
      conv_lhs => rw [hb]
    _ = ∑ i, α i * (w * φ i + b) := by
      rw [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = ∑ i, α i * a i := by
      apply Finset.sum_congr rfl
      intro i _
      rw [ha i]

theorem amplitude_readout_lipschitz (w φ φ' : ℝ) :
    |w * φ - w * φ'| ≤ |w| * |φ - φ'| := by
  rw [← mul_sub, abs_mul]

end RegionConditionedTransport
