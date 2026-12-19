import Mathlib
import LeanMath.Reasoning.RegionConditionedTransport

/-!
# 相对条件：相对位移区域、幅度控制与零位移特例的有限数学核心（DEV §2.2.239）

对应 math/dev.md §2.2.239 与 docs/z-trajectory-robotics.md：

1. **相对位移区域**：条件 `c` 定义位移集合 `D(c)=[l,u]`，
   目标区域是锚点 `z₁` 的相对平移 `R(c;z₁)=z₁+D(c)`，
   即 `z ∈ R(c;z₁) ↔ z - z₁ ∈ Region l u`。
2. **相对投影（PSCO）**：`relativeProject l u z₁ δ = z₁ + clamp l u δ`
   把建议位移投影到 `D(c)`，映射进相对区域、在相对区域上为恒等、幂等；
   固定位移区域对锚点平移等变：`relativeProject l u (z₁+a) δ =
   relativeProject l u z₁ δ + a`。
3. **幅度控制与零位移特例**：
   - 若 `0 ∈ [l,u]`（`l ≤ 0 ≤ u`），零位移 `z₁` 是相对区域中的合法点，
     且从 `z₁` 到相对区域内点的直线路径整条留在相对区域；
   - 若 `l > 0`（相对变化要求正幅度下限），则 `z₁ ∉ R(c;z₁)`，
     任何目标位移都满足 `z₂ - z₁ ≥ l > 0`；零建议位移投影得到最小步长 `l`
     （`relativeProject l u z₁ 0 = z₁ + l`），不是恒等；
   - 精确恒定目标速度 Euler 输运的端点落在相对区域内。
4. **条件 Flow 端点**：若目标端点 `z₂ ∈ R(c;z₁)`，则精确 Euler 终点也在
   `R(c;z₁)`；但 `l > 0` 时路径起点 `z₁` 不在相对区域，线性路径只在
   位移进入 `[l,u]` 后留在区域内，不能直接套用绝对区域“两端在区域内
   则整条路径在区域内”的凸性结论。

边界：本文件只证明标量、固定位移区间 `[l,u]` 与固定锚点 `z₁` 的有限代数核心；
不证明高维流形投影、学习到的方向/幅度场、状态依赖 `D(c;z₁)` 的收敛、
条件语义接地、真实自然语言“更亮一点”的幅度校准、跨图像泛化、训练收益或默认配置。
-/

namespace RelativeRegion

open RegionConditionedTransport

/-! ## 1. 相对位移区域 -/

/-- 相对位移区域：目标位移 `z - z₁` 落在位移区间 `[l,u]` 内。 -/
def relativeRegion (l u z1 : ℝ) : Set ℝ :=
  {z : ℝ | z - z1 ∈ Region l u}

theorem relative_mem_iff {l u z1 z : ℝ} :
    z ∈ relativeRegion l u z1 ↔ z - z1 ∈ Region l u :=
  Iff.rfl

/-- 固定位移区域对锚点平移等变：`z₁ + δ` 属于相对区域 iff `δ ∈ [l,u]`。 -/
theorem relative_shift_mem_iff {l u z1 δ : ℝ} :
    z1 + δ ∈ relativeRegion l u z1 ↔ δ ∈ Region l u := by
  simp [relativeRegion]

/-- 零位移特例：锚点 `z₁` 本身属于相对区域，当且仅当 `0 ∈ [l,u]`。 -/
theorem relative_anchor_mem_iff {l u z1 : ℝ} :
    z1 ∈ relativeRegion l u z1 ↔ l ≤ 0 ∧ 0 ≤ u := by
  simp [relativeRegion, Region]

/-- 若幅度下限为正（相对变化要求非零位移），锚点不在相对区域内。 -/
theorem relative_anchor_not_mem_of_pos_lower {l u z1 : ℝ} (hl : 0 < l) :
    z1 ∉ relativeRegion l u z1 := by
  intro h
  have h0 : l ≤ 0 ∧ 0 ≤ u := (relative_anchor_mem_iff).mp h
  linarith [h0.1]

/-- 相对区域中任意目标的位移满足 `l ≤ z₂ - z₁`。 -/
theorem relative_displacement_ge_lower {l u z1 z2 : ℝ}
    (hz2 : z2 ∈ relativeRegion l u z1) : l ≤ z2 - z1 :=
  hz2.1

/-- 相对区域中任意目标的位移满足 `z₂ - z₁ ≤ u`（幅度上限）。 -/
theorem relative_displacement_le_upper {l u z1 z2 : ℝ}
    (hz2 : z2 ∈ relativeRegion l u z1) : z2 - z1 ≤ u :=
  hz2.2

/-- 幅度下限为正时，相对区域内任意目标位移严格为正。 -/
theorem relative_displacement_pos_of_pos_lower {l u z1 z2 : ℝ}
    (hl : 0 < l) (hz2 : z2 ∈ relativeRegion l u z1) : 0 < z2 - z1 :=
  lt_of_lt_of_le hl (relative_displacement_ge_lower hz2)

/-! ## 2. 相对投影（相对 PSCO）与平移等变 -/

/-- 相对投影：把建议位移 `δ` 投影到位移区域 `[l,u]`，再加回锚点 `z₁`。 -/
noncomputable def relativeProject (l u z1 δ : ℝ) : ℝ :=
  z1 + clamp l u δ

theorem relativeProject_mapsTo_relativeRegion {l u z1 δ : ℝ} (hl : l ≤ u) :
    relativeProject l u z1 δ ∈ relativeRegion l u z1 := by
  unfold relativeProject
  change z1 + clamp l u δ - z1 ∈ Region l u
  rw [show z1 + clamp l u δ - z1 = clamp l u δ by ring]
  exact clamp_mem hl

theorem relativeProject_eq_self_of_mem {l u z1 z : ℝ}
    (hz : z ∈ relativeRegion l u z1) :
    relativeProject l u z1 (z - z1) = z := by
  unfold relativeProject
  rw [clamp_eq_self_of_mem hz]
  ring

theorem relativeProject_idempotent {l u z1 δ : ℝ} (hl : l ≤ u) :
    relativeProject l u z1 (relativeProject l u z1 δ - z1) =
      relativeProject l u z1 δ :=
  relativeProject_eq_self_of_mem (relativeProject_mapsTo_relativeRegion hl)

/-- 固定位移区域下，相对投影对锚点平移等变。 -/
theorem relativeProject_translation (l u z1 a δ : ℝ) :
    relativeProject l u (z1 + a) δ = relativeProject l u z1 δ + a := by
  unfold relativeProject
  ring

/-- 若零位移合法（`0 ∈ [l,u]`），锚点在相对区域内，恒等/零位移可行。 -/
theorem relative_zero_motion_feasible {l u z1 : ℝ} (h0 : (0 : ℝ) ∈ Region l u) :
    z1 ∈ relativeRegion l u z1 :=
  relative_anchor_mem_iff.mpr ⟨h0.1, h0.2⟩

/-- 若幅度下限为正，零建议位移投影得到最小步长 `l`，不是恒等。 -/
theorem relativeProject_zero_of_pos_lower {l u z1 : ℝ} (hl : 0 < l) (hlu : l ≤ u) :
    relativeProject l u z1 0 = z1 + l := by
  unfold relativeProject clamp
  have hmax : max l 0 = l := max_eq_left (le_of_lt hl)
  have hmin : min u l = l := min_eq_right hlu
  rw [hmax, hmin]

/-! ## 3. 相对条件 Flow：端点、路径凸性与正幅度边界 -/

/-- 相对条件下的精确 Euler 输运终点：若 `z₂ ∈ R(c;z₁)`，终点仍在 `R(c;z₁)`。 -/
theorem relative_euler_endpoint_mem_region {l u z1 z2 : ℝ} (N : ℕ) (hN : N ≠ 0)
    (hz2 : z2 ∈ relativeRegion l u z1) :
    eulerIter N z1 z2 N ∈ relativeRegion l u z1 := by
  rw [eulerIter_reaches_target hN]
  exact hz2

/-- 若零位移合法，且目标在相对区域内，则从 `z₁` 到 `z₂` 的直线路径整条留在
    相对区域内（此时相对区域包含锚点，凸性成立）。 -/
theorem relative_linearPath_mem_region_of_zero_mem {l u z1 z2 t : ℝ}
    (h0 : (0 : ℝ) ∈ Region l u) (hz2 : z2 ∈ relativeRegion l u z1)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    linearPath z1 z2 t ∈ relativeRegion l u z1 := by
  change linearPath z1 z2 t - z1 ∈ Region l u
  have hlin : linearPath z1 z2 t - z1 = linearPath (0 : ℝ) (z2 - z1) t := by
    unfold linearPath
    ring
  rw [hlin]
  exact linearPath_mem_region h0 hz2 ht0 ht1

/-- 若幅度下限为正，线性路径起点 `z₁` 不在相对区域内；因此绝对区域的
    “两端在区域内 ⇒ 整条路径在区域内”凸性不能直接套用到正幅度相对条件。 -/
theorem relative_linearPath_start_not_mem_of_pos_lower {l u z1 z2 : ℝ} (hl : 0 < l) :
    linearPath z1 z2 0 ∉ relativeRegion l u z1 := by
  rw [linearPath_zero]
  exact relative_anchor_not_mem_of_pos_lower hl

/-! ## 4. 相对条件下的方向确定性判据 -/

/-- 正向可行：位移 `z₂ - z₁` 落在锚点 `z₁` 的位移区域 `D₁` 内。 -/
def forwardAdmissible (D1 : Set ℝ) (z1 z2 : ℝ) : Prop :=
  z2 - z1 ∈ D1

/-- 反向可行（同一条件、锚点换成 `z₂`）：位移 `z₁ - z₂` 落在 `D₂` 内。 -/
def reverseAdmissible (D2 : Set ℝ) (z1 z2 : ℝ) : Prop :=
  z1 - z2 ∈ D2

/-- 固定位移区域时，反向可行等价于 `-(z₂-z₁) ∈ D`。 -/
theorem reverseAdmissible_iff_neg_mem (D : Set ℝ) (z1 z2 : ℝ) :
    reverseAdmissible D z1 z2 ↔ -(z2 - z1) ∈ D := by
  unfold reverseAdmissible
  have h : z1 - z2 = -(z2 - z1) := by ring
  rw [h]

/-- 若正向位移集与反向位移集互不相容（`δ ∈ D₁ ⇒ -δ ∉ D₂`），
    则正向可行排除反向可行。 -/
theorem forward_excludes_reverse_of_disjoint (D1 D2 : Set ℝ)
    (hdisj : ∀ δ, δ ∈ D1 → -δ ∉ D2) {z1 z2 : ℝ}
    (hf : forwardAdmissible D1 z1 z2) : ¬ reverseAdmissible D2 z1 z2 := by
  intro hr
  have hneg : -(z2 - z1) ∈ D2 := (reverseAdmissible_iff_neg_mem D2 z1 z2).mp hr
  exact hdisj (z2 - z1) hf hneg

/-- 端点与条件可辨识任务方向：正反恰有一个可行。 -/
def directionDetermined (D1 D2 : Set ℝ) (z1 z2 : ℝ) : Prop :=
  (forwardAdmissible D1 z1 z2 ∧ ¬ reverseAdmissible D2 z1 z2) ∨
  (reverseAdmissible D2 z1 z2 ∧ ¬ forwardAdmissible D1 z1 z2)

theorem directionDetermined_of_forward_of_disjoint (D1 D2 : Set ℝ)
    (hdisj : ∀ δ, δ ∈ D1 → -δ ∉ D2) {z1 z2 : ℝ}
    (hf : forwardAdmissible D1 z1 z2) :
    directionDetermined D1 D2 z1 z2 :=
  Or.inl ⟨hf, forward_excludes_reverse_of_disjoint D1 D2 hdisj hf⟩

theorem not_directionDetermined_of_both (D1 D2 : Set ℝ) {z1 z2 : ℝ}
    (hf : forwardAdmissible D1 z1 z2) (hr : reverseAdmissible D2 z1 z2) :
    ¬ directionDetermined D1 D2 z1 z2 := by
  intro h
  rcases h with h | h
  · exact h.2 hr
  · exact h.2 hf

/-- 正幅度区间 `[l,u]`（`0 < l`）与自身反向不相容。 -/
theorem pos_lower_interval_disjoint_neg {l u : ℝ} (hl : 0 < l) (_hlu : l ≤ u) :
    ∀ δ, δ ∈ Region l u → -δ ∉ Region l u := by
  intro δ hδ hneg
  have hδl : l ≤ δ := hδ.1
  have hnegl : l ≤ -δ := hneg.1
  linarith

/-- 正幅度相对条件下，正向可行排除反向可行。 -/
theorem forward_excludes_reverse_pos_lower {l u : ℝ} (hl : 0 < l) (_hlu : l ≤ u)
    {z1 z2 : ℝ} (hf : z2 - z1 ∈ Region l u) :
    ¬ (z1 - z2 ∈ Region l u) := by
  have hdisj := pos_lower_interval_disjoint_neg hl _hlu
  have hfwd : forwardAdmissible (Region l u) z1 z2 := hf
  have hr := forward_excludes_reverse_of_disjoint (Region l u) (Region l u) hdisj hfwd
  simpa [reverseAdmissible] using hr

/-- 对称位移区域 `[-a,a]`（`0 ≤ a`）正反都可行：条件本身不能辨识方向。 -/
theorem symmetric_interval_both_directions {a z1 z2 : ℝ} (_ha : 0 ≤ a)
    (hf : z2 - z1 ∈ Region (-a) a) :
    (z1 - z2 ∈ Region (-a) a) ∧ forwardAdmissible (Region (-a) a) z1 z2 ∧
      reverseAdmissible (Region (-a) a) z1 z2 := by
  have hneg : z1 - z2 = -(z2 - z1) := by ring
  have hrev : z1 - z2 ∈ Region (-a) a := by
    rw [hneg]
    constructor <;> linarith [hf.1, hf.2]
  exact ⟨hrev, hf, hrev⟩

/-- 绝对区域 `R` 写成状态依赖相对位移区域 `D(c;z)={δ | z+δ ∈ R}`。 -/
def absoluteAsRelative (R : Set ℝ) (z : ℝ) : Set ℝ :=
  {δ : ℝ | z + δ ∈ R}

theorem absolute_forward_iff {R : Set ℝ} {z1 z2 : ℝ} :
    forwardAdmissible (absoluteAsRelative R z1) z1 z2 ↔ z2 ∈ R := by
  unfold forwardAdmissible absoluteAsRelative
  have hz : z1 + (z2 - z1) = z2 := by ring
  constructor
  · intro h
    change z1 + (z2 - z1) ∈ R at h
    rwa [hz] at h
  · intro h
    change z1 + (z2 - z1) ∈ R
    rwa [hz]

theorem absolute_reverse_iff {R : Set ℝ} {z1 z2 : ℝ} :
    reverseAdmissible (absoluteAsRelative R z2) z1 z2 ↔ z1 ∈ R := by
  unfold reverseAdmissible absoluteAsRelative
  have hz : z2 + (z1 - z2) = z1 := by ring
  constructor
  · intro h
    change z2 + (z1 - z2) ∈ R at h
    rwa [hz] at h
  · intro h
    change z2 + (z1 - z2) ∈ R
    rwa [hz]

/-- 绝对区域中两端都在区域内时，正向与反向都可行：条件本身不提供方向。 -/
theorem absolute_both_directions_of_mem {R : Set ℝ} {z1 z2 : ℝ}
    (hz1 : z1 ∈ R) (hz2 : z2 ∈ R) :
    forwardAdmissible (absoluteAsRelative R z1) z1 z2 ∧
      reverseAdmissible (absoluteAsRelative R z2) z1 z2 := by
  exact ⟨absolute_forward_iff.mpr hz2, absolute_reverse_iff.mpr hz1⟩

/-- 描述/恒等特例：`0 ∈ D` 时零位移正反都可行，方向退化。 -/
theorem zero_displacement_both_directions {D : Set ℝ} (h0 : (0 : ℝ) ∈ D) (z1 : ℝ) :
    forwardAdmissible D z1 z1 ∧ reverseAdmissible D z1 z1 := by
  simp [forwardAdmissible, reverseAdmissible, h0]

/-- 状态依赖相对区域 `D(·;z)` 下的方向互斥判据：
    若对任意锚点对 `(z₁,z₂)` 有 `δ ∈ D(z₁) ⇒ -δ ∉ D(z₂)`，则正向排除反向。 -/
theorem stateDependent_forward_excludes_reverse (D : ℝ → Set ℝ)
    (hdisj : ∀ z1 z2 δ, δ ∈ D z1 → -δ ∉ D z2) {z1 z2 : ℝ}
    (hf : z2 - z1 ∈ D z1) : ¬ (z1 - z2 ∈ D z2) := by
  intro hr
  have hneg : -(z2 - z1) ∈ D z2 := by
    have h : z1 - z2 = -(z2 - z1) := by ring
    rwa [h] at hr
  exact hdisj z1 z2 (z2 - z1) hf hneg

end RelativeRegion
