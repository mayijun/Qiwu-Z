import LeanMath.InfoTheory.ResolutionIndexedPredictability

/-!
# 绝对可预测能量与容量约束最细可行分辨率选择（RICD-RS，DEV §2.2.345）的 Lean 核心命题

对应 `math/dev.md` §2.2.345，复用 §2.2.306（`ResolutionIndexedPredictability`）与
§2.2.281（`PredictabilityDecomposedTarget`）的正交投影代数。本文件形式化：

1. **粗条件—分辨率能量平局**：若条件 `P` 粗于全部目标分辨率（`P Q = P`），则
   绝对可预测能量 `g(x)=‖P(Q x)‖² = ‖P x‖²` 与分辨率无关；任何可行分辨率在绝对
   能量目标下平局，不能仅靠能量最大化偏好更细分辨率。
2. **细条件—绝对能量随目标细化单调不减**：若条件 `P` 精细到固定最细目标 `Q 0`
   （`P Q 0 = Q 0`），且目标族嵌套 `Q_j Q_i = Q_j (i ≤ j)`，则
   `g_j ≤ g_i (i ≤ j)`，且差 `g_i − g_j = ‖Q_i x − Q_j x‖² ≥ 0`，
   等号当且仅当 `Q_i x = Q_j x`。
3. **非嵌套绝对能量反转反例（二维见证）**：条件与目标不可比时，目标细化可以使
   绝对可预测能量严格下降（`g_fine < g_coarse`）；因此 `argmax` 必须逐分辨率测
   绝对能量或验证嵌套前提，不能假设细化总是非降。
4. **容量约束选择**：成本随细化单调不减时可行集是向上闭的；在能量随细化单调不减
   时，最细可行分辨率在可行集内最大化 `g`；粗条件平局时所有可行分辨率同能量，
   需要次级代价 tie-break（取最粗可行）才能避免浪费容量。

**不形式化**：有限样本估计器（held-out / 交叉拟合 / ridge/KRR 正则）的一致性、
置信区间覆盖、选择规则对估计误差的稳健性、优化收敛、反坍缩、语义/decoder 收益、
GPU 性能；这些属于 §2.2.345 的只读 census 协议与后续预注册门禁。
-/

namespace ResolutionAbsoluteEnergySelection

open scoped InnerProductSpace BigOperators
open PredictabilityDecomposedTarget

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 绝对可预测能量（逐样本）：`g_S(λ)(x) = ‖P_S (Q_λ x)‖²`。 -/
def absPredictableEnergy (P Q : E →L[ℝ] E) (x : E) : ℝ :=
  ‖P (Q x)‖ ^ 2

lemma absPredictableEnergy_nonneg (P Q : E →L[ℝ] E) (x : E) :
    0 ≤ absPredictableEnergy P Q x := sq_nonneg _

/-- 粗条件（`P Q = P`）下绝对可预测能量退化为 `‖P x‖²`（与 §2.2.306 R1 一致）。 -/
theorem absEnergy_eq_of_condition_coarse (P Q : E →L[ℝ] E) (x : E)
    (hPQ : ∀ z, P (Q z) = P z) :
    absPredictableEnergy P Q x = ‖P x‖ ^ 2 := by
  simp [absPredictableEnergy, hPQ x]

/-- 粗条件（`∀ i, P Q i = P`）下所有分辨率的绝对可预测能量相同（平局）。 -/
theorem absEnergy_invariant_of_condition_coarse {P : E →L[ℝ] E}
    {Q : ℕ → E →L[ℝ] E} (x : E)
    (hPQ : ∀ i z, P (Q i z) = P z) :
    ∀ i j, absPredictableEnergy P (Q i) x = absPredictableEnergy P (Q j) x := by
  intro i j
  simp [absPredictableEnergy, hPQ i x, hPQ j x]

/-- 目标分辨率族嵌套（索引越小越细）：`i ≤ j → Q_j Q_i = Q_j`。 -/
def NestedTargetFamily (Q : ℕ → E →L[ℝ] E) : Prop :=
  ∀ i j, i ≤ j → ∀ x, Q j (Q i x) = Q j x

/-- 嵌套目标族中粗目标固定细目标的投影：`Q_i (Q_j x) = Q_j x (i ≤ j)`。 -/
lemma nested_target_coarse_apply {Q : ℕ → E →L[ℝ] E}
    (hQ : ∀ i, IsOrthProj (Q i)) (hNest : NestedTargetFamily Q)
    {i j : ℕ} (hij : i ≤ j) (x : E) : Q i (Q j x) = Q j x :=
  (cond_exp_projection_nested (Q j) (Q i) (hQ j) (hQ i) (hNest i j hij)).1 x

/-- 若条件固定最细目标 `Q 0`，则它固定任意更粗目标 `Q i`。 -/
lemma condition_fixes_target_of_fine {P : E →L[ℝ] E} {Q : ℕ → E →L[ℝ] E}
    (hQ : ∀ i, IsOrthProj (Q i)) (hNest : NestedTargetFamily Q)
    (hPfix : ∀ z, P (Q 0 z) = Q 0 z) (i : ℕ) (x : E) :
    P (Q i x) = Q i x := by
  have h0i : Q 0 (Q i x) = Q i x := nested_target_coarse_apply hQ hNest (Nat.zero_le i) x
  rw [← h0i]
  exact hPfix (Q i x)

/-- 细条件下嵌套目标族的绝对可预测能量差等于目标增量能量：
`g_i − g_j = ‖Q_i x − Q_j x‖²`。 -/
theorem absEnergy_gap_eq_sq_norm (P : E →L[ℝ] E) (Q : ℕ → E →L[ℝ] E) (x : E)
    (hQ : ∀ i, IsOrthProj (Q i)) (hNest : NestedTargetFamily Q)
    (hPfix : ∀ z, P (Q 0 z) = Q 0 z) {i j : ℕ} (hij : i ≤ j) :
    absPredictableEnergy P (Q i) x - absPredictableEnergy P (Q j) x =
      ‖Q i x - Q j x‖ ^ 2 := by
  have hPi : P (Q i x) = Q i x := condition_fixes_target_of_fine hQ hNest hPfix i x
  have hPj : P (Q j x) = Q j x := condition_fixes_target_of_fine hQ hNest hPfix j x
  have hQi : ‖Q i x‖ ^ 2 = ‖Q j x‖ ^ 2 + ‖Q i x - Q j x‖ ^ 2 := by
    have hfixj : Q j (Q i x) = Q j x := hNest i j hij x
    have hinner : ⟪Q j x, Q i x - Q j x⟫_ℝ = 0 := by
      have h1 : ⟪Q j x, Q i x⟫_ℝ = ⟪Q j x, Q j x⟫_ℝ := by
        calc
          ⟪Q j x, Q i x⟫_ℝ = ⟪x, Q j (Q i x)⟫_ℝ := by rw [(hQ j).2 x (Q i x)]
          _ = ⟪x, Q j x⟫_ℝ := by rw [hfixj]
          _ = ⟪Q j x, Q j x⟫_ℝ := by
            rw [(hQ j).2 x (Q j x), (hQ j).1 x]
      rw [inner_sub_right, h1, sub_self]
    have hdecomp : Q i x = Q j x + (Q i x - Q j x) := by abel
    have hfirst : ‖Q i x‖ ^ 2 = ‖Q j x + (Q i x - Q j x)‖ ^ 2 := by
      conv_lhs => rw [hdecomp]
    calc
      ‖Q i x‖ ^ 2 = ‖Q j x + (Q i x - Q j x)‖ ^ 2 := hfirst
      _ = ‖Q j x‖ ^ 2 + ‖Q i x - Q j x‖ ^ 2 := norm_add_sq_of_orthogonal hinner
  unfold absPredictableEnergy
  rw [hPi, hPj]
  linarith

/-- 细条件下目标粗化（索引变大）不增加绝对可预测能量：`i ≤ j → g_j ≤ g_i`。 -/
theorem absEnergy_monotone_of_fine_condition {P : E →L[ℝ] E} {Q : ℕ → E →L[ℝ] E}
    (x : E) (hQ : ∀ i, IsOrthProj (Q i)) (hNest : NestedTargetFamily Q)
    (hPfix : ∀ z, P (Q 0 z) = Q 0 z) {i j : ℕ} (hij : i ≤ j) :
    absPredictableEnergy P (Q j) x ≤ absPredictableEnergy P (Q i) x := by
  have hgap := absEnergy_gap_eq_sq_norm P Q x hQ hNest hPfix hij
  have hnn : 0 ≤ ‖Q i x - Q j x‖ ^ 2 := sq_nonneg _
  linarith

/-- 细条件下绝对能量差非负。 -/
theorem absEnergy_gap_nonneg (P : E →L[ℝ] E) (Q : ℕ → E →L[ℝ] E) (x : E)
    (hQ : ∀ i, IsOrthProj (Q i)) (hNest : NestedTargetFamily Q)
    (hPfix : ∀ z, P (Q 0 z) = Q 0 z) {i j : ℕ} (hij : i ≤ j) :
    0 ≤ absPredictableEnergy P (Q i) x - absPredictableEnergy P (Q j) x := by
  rw [absEnergy_gap_eq_sq_norm P Q x hQ hNest hPfix hij]
  exact sq_nonneg _

/-- 细条件下绝对能量差为零当且仅当该样本的细/粗目标投影相同（无目标增量）。 -/
theorem absEnergy_gap_eq_zero_iff (P : E →L[ℝ] E) (Q : ℕ → E →L[ℝ] E) (x : E)
    (hQ : ∀ i, IsOrthProj (Q i)) (hNest : NestedTargetFamily Q)
    (hPfix : ∀ z, P (Q 0 z) = Q 0 z) {i j : ℕ} (hij : i ≤ j) :
    absPredictableEnergy P (Q i) x - absPredictableEnergy P (Q j) x = 0 ↔
      Q i x = Q j x := by
  rw [absEnergy_gap_eq_sq_norm P Q x hQ hNest hPfix hij]
  constructor
  · intro h
    have hnorm : ‖Q i x - Q j x‖ = 0 := by
      have hnn := norm_nonneg (Q i x - Q j x)
      nlinarith
    have hzero : Q i x - Q j x = 0 := norm_eq_zero.mp hnorm
    exact sub_eq_zero.mp hzero
  · intro h
    simp [h]

/-- 细条件下目标增量非零时绝对能量严格增加。 -/
theorem absEnergy_strict_of_fine_condition (P : E →L[ℝ] E) (Q : ℕ → E →L[ℝ] E) (x : E)
    (hQ : ∀ i, IsOrthProj (Q i)) (hNest : NestedTargetFamily Q)
    (hPfix : ∀ z, P (Q 0 z) = Q 0 z) {i j : ℕ} (hij : i ≤ j)
    (hne : Q i x ≠ Q j x) :
    absPredictableEnergy P (Q j) x < absPredictableEnergy P (Q i) x := by
  have hgap := absEnergy_gap_eq_sq_norm P Q x hQ hNest hPfix hij
  have hsub : Q i x - Q j x ≠ 0 := by
    intro h0
    exact hne (sub_eq_zero.mp h0)
  have hnorm : 0 < ‖Q i x - Q j x‖ := norm_pos_iff.mpr hsub
  have hpos : 0 < ‖Q i x - Q j x‖ ^ 2 := by positivity
  linarith

/-- 粗条件平局：若所有分辨率绝对能量等于同一值，则任意两分辨率能量相同；
仅靠能量最大化无法偏好更细分辨率，需要次级 tie-break。 -/
theorem coarse_condition_tie_all (g : ℕ → ℝ) (hConst : ∀ i, g i = g 0)
    (i j : ℕ) : g i = g j := by
  rw [hConst i, hConst j]

/-- 可行集向上闭：成本随目标变粗（索引变大）不增时，细的可行蕴含更粗可行。 -/
theorem feasible_coarser_of_le {n : ℕ} (c : Fin n → ℝ) (C : ℝ)
    (hCost : ∀ i j : Fin n, i ≤ j → c j ≤ c i)
    {i j : Fin n} (hij : i ≤ j) (hi : c i ≤ C) : c j ≤ C :=
  le_trans (hCost i j hij) hi

/-- 容量约束下最细可行分辨率在可行集内最大化绝对可预测能量：
若 `i*` 可行且是全部可行分辨率的索引下界（最细可行），则在能量随细化单调不减
的前提下，所有可行 `j` 满足 `g_j ≤ g_i*`。 -/
theorem finest_feasible_energy_optimal {n : ℕ} (g c : Fin n → ℝ) (C : ℝ)
    (_hCost : ∀ i j : Fin n, i ≤ j → c j ≤ c i)
    (hEnergy : ∀ i j : Fin n, i ≤ j → g j ≤ g i)
    {iStar : Fin n} (hFeas : c iStar ≤ C)
    (hleast : ∀ j : Fin n, c j ≤ C → iStar ≤ j) :
    c iStar ≤ C ∧ ∀ j : Fin n, c j ≤ C → g j ≤ g iStar := by
  refine ⟨hFeas, ?_⟩
  intro j hj
  exact hEnergy iStar j (hleast j hj)

/-! #### 非嵌套反例：条件与目标不可比时绝对可预测能量可随细化严格下降 -/

abbrev V2 := EuclideanSpace ℝ (Fin 2)
private def e0v : V2 := EuclideanSpace.single 0 1
private def e1v : V2 := EuclideanSpace.single 1 1

/-- 沿单位向量 `(u0,u1)` 的秩一投影 `x ↦ (u0 x₀+u1 x₁) • u`。 -/
private def lineProj (u0 u1 : ℝ) : V2 →L[ℝ] V2 :=
  u0 • ((EuclideanSpace.proj (0 : Fin 2)).smulRight (u0 • e0v + u1 • e1v)) +
  u1 • ((EuclideanSpace.proj (1 : Fin 2)).smulRight (u0 • e0v + u1 • e1v))

private lemma lineProj_apply_zero (u0 u1 : ℝ) (x : V2) :
    (lineProj u0 u1 x).ofLp (0 : Fin 2) =
      (u0 * x.ofLp 0 + u1 * x.ofLp 1) * u0 := by
  simp [lineProj, e0v, e1v, EuclideanSpace.single,
    ContinuousLinearMap.smulRight_apply]
  ring

private lemma lineProj_apply_one (u0 u1 : ℝ) (x : V2) :
    (lineProj u0 u1 x).ofLp (1 : Fin 2) =
      (u0 * x.ofLp 0 + u1 * x.ofLp 1) * u1 := by
  simp [lineProj, e0v, e1v, EuclideanSpace.single,
    ContinuousLinearMap.smulRight_apply]
  ring

private lemma lineProj_idem (u0 u1 : ℝ) (hu : u0 ^ 2 + u1 ^ 2 = 1) :
    ∀ x, lineProj u0 u1 (lineProj u0 u1 x) = lineProj u0 u1 x := by
  intro x
  ext i
  fin_cases i
  · change (lineProj u0 u1 (lineProj u0 u1 x)).ofLp (0 : Fin 2) =
      (lineProj u0 u1 x).ofLp (0 : Fin 2)
    simp only [lineProj_apply_zero, lineProj_apply_one]
    calc
      (u0 * ((u0 * x.ofLp 0 + u1 * x.ofLp 1) * u0) +
          u1 * ((u0 * x.ofLp 0 + u1 * x.ofLp 1) * u1)) * u0
          = (u0 * x.ofLp 0 + u1 * x.ofLp 1) * (u0 ^ 2 + u1 ^ 2) * u0 := by ring
      _ = (u0 * x.ofLp 0 + u1 * x.ofLp 1) * u0 := by rw [hu]; ring
  · change (lineProj u0 u1 (lineProj u0 u1 x)).ofLp (1 : Fin 2) =
      (lineProj u0 u1 x).ofLp (1 : Fin 2)
    simp only [lineProj_apply_zero, lineProj_apply_one]
    calc
      (u0 * ((u0 * x.ofLp 0 + u1 * x.ofLp 1) * u0) +
          u1 * ((u0 * x.ofLp 0 + u1 * x.ofLp 1) * u1)) * u1
          = (u0 * x.ofLp 0 + u1 * x.ofLp 1) * (u0 ^ 2 + u1 ^ 2) * u1 := by ring
      _ = (u0 * x.ofLp 0 + u1 * x.ofLp 1) * u1 := by rw [hu]; ring

private lemma inner_v2 (x y : V2) :
    ⟪x, y⟫_ℝ = x.ofLp 0 * y.ofLp 0 + x.ofLp 1 * y.ofLp 1 := by
  rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, Fin.sum_univ_two]
  simp [mul_comm]

private lemma lineProj_symm (u0 u1 : ℝ) :
    ∀ x y, ⟪lineProj u0 u1 x, y⟫_ℝ = ⟪x, lineProj u0 u1 y⟫_ℝ := by
  intro x y
  rw [inner_v2, inner_v2]
  simp [lineProj_apply_zero, lineProj_apply_one]
  ring

private lemma lineProj_isOrth {u0 u1 : ℝ} (hu : u0 ^ 2 + u1 ^ 2 = 1) :
    IsOrthProj (lineProj u0 u1) :=
  ⟨lineProj_idem u0 u1 hu, lineProj_symm u0 u1⟩

private lemma norm_sq_v2 (x : V2) :
    ‖x‖ ^ 2 = x.ofLp 0 ^ 2 + x.ofLp 1 ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_two]
  simp

private def pLine : V2 →L[ℝ] V2 := lineProj (3 / 5) (4 / 5)
private def qCoarse : V2 →L[ℝ] V2 := lineProj 1 0

private lemma pLine_isOrth : IsOrthProj pLine :=
  lineProj_isOrth (by norm_num : ((3 / 5 : ℝ)) ^ 2 + ((4 / 5 : ℝ)) ^ 2 = 1)

private lemma qCoarse_isOrth : IsOrthProj qCoarse :=
  lineProj_isOrth (by norm_num : (1 : ℝ) ^ 2 + (0 : ℝ) ^ 2 = 1)

private lemma id_isOrth : IsOrthProj (ContinuousLinearMap.id ℝ V2) := by
  constructor
  · intro x; simp
  · intro x y; simp

private def xWitness : V2 := e0v - e1v

/-- 非嵌套绝对能量反转见证：条件 `P` 沿 `(3/5,4/5)`，目标细 = 恒等、粗 = 到
`e0` 的投影，`x = (1,-1)`。则 `g_fine = ‖P x‖² = 1/25 < 9/25 = ‖P(Q_coarse x)‖²
= g_coarse`：目标细化使绝对可预测能量严格下降。 -/
theorem nonnested_abs_energy_reversal_witness :
    ∃ (P Qfine Qcoarse : V2 →L[ℝ] V2) (x : V2),
      IsOrthProj P ∧ IsOrthProj Qfine ∧ IsOrthProj Qcoarse ∧
      (∀ z, Qcoarse (Qfine z) = Qcoarse z) ∧
      absPredictableEnergy P Qfine x < absPredictableEnergy P Qcoarse x := by
  refine ⟨pLine, ContinuousLinearMap.id ℝ V2, qCoarse, xWitness,
    pLine_isOrth, id_isOrth, qCoarse_isOrth, ?_, ?_⟩
  · intro z
    simp
  · unfold absPredictableEnergy
    simp only [ContinuousLinearMap.id_apply]
    simp only [norm_sq_v2]
    simp [pLine, qCoarse, lineProj_apply_zero, lineProj_apply_one,
      xWitness, e0v, e1v, EuclideanSpace.single]
    norm_num

end

end ResolutionAbsoluteEnergySelection
