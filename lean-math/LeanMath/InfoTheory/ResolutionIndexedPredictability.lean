import LeanMath.InfoTheory.PredictabilityDecomposedTarget

/-!
# 分辨率索引与条件集合分解（RICD，DEV §2.2.306）的 Lean 核心命题

对应 `math/dev.md` §2.2.306。复用 §2.2.281 的抽象正交投影公理
`IsOrthProj`、残差/增量能量与交互项定义，不重新构造条件期望测度。

本文件形式化四组命题：

1. **粗条件—细目标不变性**：若条件投影 `P` 的像包含于目标粗化投影 `Q` 的像
   （`P Q = P`），则绝对可预测能量 `‖P x‖²` 在目标由细变粗时不变，归一化
   可预测比例 `ρ_P = ‖P x‖²/‖x‖²` 随目标方差缩小而非降；且粗化残差
   `x - Q x` 在 `P` 下精确为零（粗条件看不到目标粗化后的组内残差）。
2. **嵌套目标粗化单调性**：若 `Q_coarse Q_fine = Q_coarse` 且 `P Q_fine = P`、
   `P Q_coarse = P`，则 `ρ_P(Q_fine x) ≤ ρ_P(Q_coarse x)`。
3. **任意有限条件链的望远镜与能量分解**：对嵌套正交投影族 `P 0 ≤ P 1 ≤ … ≤ P n`，
   增量算子望远镜求和等于 `P n - P 0`，各增量两两正交，总可预测能量等于
   各增量能量之和且每项非负。这把 §2.2.281 的两条件链推广到任意有限条件集合
   （多模态、时间/动作/任务等），为后续新模态作为链上新条件提供代数边界。
4. **非嵌套反例**：当条件投影 `P` 与目标粗化投影 `Q` 不可交换时，归一化可预测
   比例在目标粗化下可以下降；因此“越粗分辨率归一化可预测性越高”不是普遍定理，
   必须报告绝对增益、目标总方差、条件—目标嵌套关系与有限样本估计器。

**不形式化**：条件期望投影的存在/构造、条件 dropout 的有限样本估计一致性、
ridge/KRR 正则与交叉拟合偏差、训练动力学/反坍缩/语义收益、GPU 性能。
-/

namespace ResolutionIndexedPredictability

open scoped InnerProductSpace BigOperators
open PredictabilityDecomposedTarget

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 零算子是正交投影（用于把 `predictabilityGain 0 P` 与 `‖P x‖²` 对齐）。 -/
lemma isOrthProj_zero : IsOrthProj (0 : E →L[ℝ] E) := by
  constructor <;> simp

/-- 对正交投影 `P`，从平凡条件到 `P` 的绝对可预测能量等于 `‖P x‖²`。 -/
lemma gain_zero_left_of_orth (P : E →L[ℝ] E) (hP : IsOrthProj P) (x : E) :
    predictabilityGain (0 : E →L[ℝ] E) P x = ‖P x‖ ^ 2 := by
  have h := nested_residual_pythagoras (0 : E →L[ℝ] E) P isOrthProj_zero hP
    (by intro z; simp) x
  have hg : predictabilityGain (0 : E →L[ℝ] E) P x =
      incrementEnergy (0 : E →L[ℝ] E) P x := by
    unfold predictabilityGain
    linarith
  rw [hg]
  unfold incrementEnergy
  simp

/-- 命题 R1（粗条件—细目标不变性）：若 `P Q = P`，则绝对可预测能量
`g_P(x)=‖P x‖²` 与目标粗化 `Q x` 上相同；粗化只缩小总方差，不增加绝对
可预测能量。 -/
theorem condition_sub_target_gain_invariant
    (P Q : E →L[ℝ] E) (hP : IsOrthProj P) (hPQ : ∀ x, P (Q x) = P x) (x : E) :
    predictabilityGain (0 : E →L[ℝ] E) P x =
      predictabilityGain (0 : E →L[ℝ] E) P (Q x) := by
  rw [gain_zero_left_of_orth P hP x, gain_zero_left_of_orth P hP (Q x), hPQ x]

/-- 命题 R2（归一化比例单调）：若 `P Q = P` 且 `Q x ≠ 0`，则
`ρ_P(x) ≤ ρ_P(Q x)`；这是目标方差缩小导致的比值上升，不是绝对信息增加。 -/
theorem condition_sub_target_ratio_monotone
    (P Q : E →L[ℝ] E) (hQ : IsOrthProj Q)
    (hPQ : ∀ x, P (Q x) = P x) (x : E) (hQx : Q x ≠ 0) :
    predictabilityRatio P x ≤ predictabilityRatio P (Q x) := by
  unfold predictabilityRatio
  have hnum : ‖P (Q x)‖ ^ 2 = ‖P x‖ ^ 2 := by rw [hPQ x]
  rw [hnum]
  have hle_norm : ‖Q x‖ ≤ ‖x‖ := norm_proj_le Q hQ.1 hQ.2 x
  have hden : ‖Q x‖ ^ 2 ≤ ‖x‖ ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) hle_norm 2
  have hpos : 0 < ‖Q x‖ ^ 2 := by
    have hposn : 0 < ‖Q x‖ := norm_pos_iff.mpr hQx
    positivity
  exact div_le_div_of_nonneg_left (sq_nonneg _) hpos hden

/-- 命题 R3（组内残差不可见）：若 `P Q = P`，则粗化残差 `x - Q x` 在 `P`
下精确为零，且其绝对可预测能量为零。这是 §2.2.306 的“行均值 vs 行内残差”
代数脊柱：行级条件对行内残差没有任何线性可预测能量。 -/
theorem condition_sub_target_residual_unpredictable
    (P Q : E →L[ℝ] E) (hP : IsOrthProj P) (hPQ : ∀ x, P (Q x) = P x) (x : E) :
    P (x - Q x) = 0 ∧
      predictabilityGain (0 : E →L[ℝ] E) P (x - Q x) = 0 := by
  have hzero : P (x - Q x) = 0 := by
    rw [map_sub, hPQ x, sub_self]
  refine ⟨hzero, ?_⟩
  rw [gain_zero_left_of_orth P hP (x - Q x), hzero]
  simp

/-- 命题 R4（嵌套目标粗化）：若 `Q_coarse Q_fine = Q_coarse`，且 `P` 的像
包含于两个目标投影的像（`P Q_fine = P`、`P Q_coarse = P`），则目标从细到粗
时归一化可预测比例非降。 -/
theorem nested_target_ratio_monotone
    (P Qfine Qcoarse : E →L[ℝ] E)
    (hQc : IsOrthProj Qcoarse)
    (hPQf : ∀ x, P (Qfine x) = P x) (hPQc : ∀ x, P (Qcoarse x) = P x)
    (hQcQf : ∀ x, Qcoarse (Qfine x) = Qcoarse x) (x : E)
    (hcoarse : Qcoarse x ≠ 0) :
    predictabilityRatio P (Qfine x) ≤ predictabilityRatio P (Qcoarse x) := by
  unfold predictabilityRatio
  have hnumf : ‖P (Qfine x)‖ ^ 2 = ‖P x‖ ^ 2 := by rw [hPQf x]
  have hnumc : ‖P (Qcoarse x)‖ ^ 2 = ‖P x‖ ^ 2 := by rw [hPQc x]
  rw [hnumf, hnumc]
  have hle_norm : ‖Qcoarse x‖ ≤ ‖Qfine x‖ := by
    rw [← hQcQf x]
    exact norm_proj_le Qcoarse hQc.1 hQc.2 (Qfine x)
  have hden : ‖Qcoarse x‖ ^ 2 ≤ ‖Qfine x‖ ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) hle_norm 2
  have hpos : 0 < ‖Qcoarse x‖ ^ 2 := by
    have hposn : 0 < ‖Qcoarse x‖ := norm_pos_iff.mpr hcoarse
    positivity
  exact div_le_div_of_nonneg_left (sq_nonneg _) hpos hden

/-! #### 任意有限条件链（多模态 / 时间 / 动作 / 任务） -/

/-- 嵌套条件投影族：`i ≤ j` 时 `P_i P_j = P_i`（条件空间单调扩大）。 -/
def NestedFamily (P : ℕ → E →L[ℝ] E) : Prop :=
  ∀ i j, i ≤ j → ∀ x, P i (P j x) = P i x

/-- 命题 C1（望远镜求和）：沿任意有限链的增量算子逐点求和等于端点差。 -/
theorem chain_telescope (P : ℕ → E →L[ℝ] E) (x : E) (n : ℕ) :
    (∑ i ∈ Finset.range n, (P (i + 1) x - P i x)) = P n x - P 0 x := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [Finset.sum_range_succ, ih]
      abel

/-- 命题 C2（增量两两正交）：嵌套族中较早与较晚的增量在 `E` 中正交。 -/
theorem chain_increment_orthogonal (P : ℕ → E →L[ℝ] E)
    (hOrth : ∀ i, IsOrthProj (P i)) (hNest : NestedFamily P)
    (x : E) {i j : ℕ} (hij : i < j) :
    ⟪P (i + 1) x - P i x, P (j + 1) x - P j x⟫_ℝ = 0 := by
  let a := P (i + 1) x - P i x
  let b := P (j + 1) x - P j x
  have hsymm : ∀ u v, u ≤ v → ∀ y, P v (P u y) = P u y := by
    intro u v huv y
    exact (cond_exp_projection_nested (P u) (P v) (hOrth u) (hOrth v)
      (hNest u v huv)).1 y
  have hja : P j a = a := by
    dsimp [a]
    rw [map_sub, hsymm (i + 1) j (Nat.succ_le_of_lt hij) x,
      hsymm i j (Nat.le_of_lt hij) x]
  have hjb : P j b = 0 := by
    dsimp [b]
    rw [map_sub, hNest j (j + 1) (Nat.le_succ j) x, (hOrth j).1 x, sub_self]
  calc
    ⟪a, b⟫_ℝ = ⟪P j a, b⟫_ℝ := by rw [hja]
    _ = ⟪a, P j b⟫_ℝ := (hOrth j).2 a b
    _ = 0 := by rw [hjb, inner_zero_right]

/-- 命题 C3（链式能量分解）：端点增量能量等于各步增量能量之和。 -/
theorem chain_energy_decomp (P : ℕ → E →L[ℝ] E)
    (hOrth : ∀ i, IsOrthProj (P i)) (hNest : NestedFamily P)
    (x : E) (n : ℕ) :
    ‖P n x - P 0 x‖ ^ 2 =
      ∑ i ∈ Finset.range n, ‖P (i + 1) x - P i x‖ ^ 2 := by
  induction n with
  | zero => simp
  | succ n ih =>
      have hsymm0 : P n (P 0 x) = P 0 x :=
        (cond_exp_projection_nested (P 0) (P n) (hOrth 0) (hOrth n)
          (hNest 0 n (Nat.zero_le n))).1 x
      have hA : P n (P n x - P 0 x) = P n x - P 0 x := by
        rw [map_sub, (hOrth n).1 x, hsymm0]
      have hB : P n (P (n + 1) x - P n x) = 0 := by
        rw [map_sub, hNest n (n + 1) (Nat.le_succ n) x, (hOrth n).1 x, sub_self]
      have horth : ⟪P n x - P 0 x, P (n + 1) x - P n x⟫_ℝ = 0 := by
        calc
          ⟪P n x - P 0 x, P (n + 1) x - P n x⟫_ℝ
              = ⟪P n (P n x - P 0 x), P (n + 1) x - P n x⟫_ℝ := by rw [hA]
          _ = ⟪P n x - P 0 x, P n (P (n + 1) x - P n x)⟫_ℝ := (hOrth n).2 _ _
          _ = 0 := by rw [hB, inner_zero_right]
      have hsum : P (n + 1) x - P 0 x =
          (P n x - P 0 x) + (P (n + 1) x - P n x) := by abel
      rw [hsum, norm_add_sq_of_orthogonal horth, ih, Finset.sum_range_succ]

/-- 命题 C4（总增益 = 各增量之和）：端点残差能量差等于链上各步增量能量之和。 -/
theorem chain_total_gain_eq_sum (P : ℕ → E →L[ℝ] E)
    (hOrth : ∀ i, IsOrthProj (P i)) (hNest : NestedFamily P)
    (x : E) (n : ℕ) :
    residualEnergy (P 0) x - residualEnergy (P n) x =
      ∑ i ∈ Finset.range n, incrementEnergy (P i) (P (i + 1)) x := by
  have hpyth := nested_residual_pythagoras (P 0) (P n) (hOrth 0) (hOrth n)
    (hNest 0 n (Nat.zero_le n)) x
  have hgain : residualEnergy (P 0) x - residualEnergy (P n) x =
      incrementEnergy (P 0) (P n) x := by
    linarith
  rw [hgain]
  have hdecomp := chain_energy_decomp P hOrth hNest x n
  simpa [incrementEnergy] using hdecomp

/-- 命题 C5（链总增益非负）：各步增量非负，故总可预测增量非负。 -/
theorem chain_total_gain_nonneg (P : ℕ → E →L[ℝ] E)
    (hOrth : ∀ i, IsOrthProj (P i)) (hNest : NestedFamily P)
    (x : E) (n : ℕ) :
    0 ≤ residualEnergy (P 0) x - residualEnergy (P n) x := by
  rw [chain_total_gain_eq_sum P hOrth hNest x n]
  exact Finset.sum_nonneg (by intro i _; exact incrementEnergy_nonneg (P i) (P (i + 1)) x)

/-- 命题 R0（逐分辨率切片）：对任意分辨率族与条件集合族，每个分辨率上
§2.2.281 的两条链式恒等与交互项恒等逐点成立。 -/
theorem resolution_pointwise_identities {Λ : Type*} (P0 Pm Po Pj : Λ → E →L[ℝ] E)
    (x : E) (lam : Λ) :
    predictabilityGain (P0 lam) (Pj lam) x =
        predictabilityGain (P0 lam) (Po lam) x +
          predictabilityGain (Po lam) (Pj lam) x ∧
      predictabilityGain (P0 lam) (Pj lam) x =
        predictabilityGain (P0 lam) (Pm lam) x +
          predictabilityGain (Pm lam) (Pj lam) x ∧
      interactionTerm (P0 lam) (Pm lam) (Po lam) (Pj lam) x =
        predictabilityGain (Pm lam) (Pj lam) x -
          predictabilityGain (P0 lam) (Po lam) x := by
  refine ⟨?_, ?_, ?_⟩
  · unfold predictabilityGain; ring
  · unfold predictabilityGain; ring
  · unfold interactionTerm; ring

/-! #### 非嵌套反例：条件与目标粗化不可交换时归一化比例可下降 -/

abbrev rvV2 := EuclideanSpace ℝ (Fin 2)
private def rvE0 : rvV2 := EuclideanSpace.single 0 1
private def rvE1 : rvV2 := EuclideanSpace.single 1 1

/-- 沿单位向量 `(u0,u1)` 的秩一投影 `x ↦ (u0 x₀+u1 x₁) • u`。 -/
private def rvLineProj (u0 u1 : ℝ) : rvV2 →L[ℝ] rvV2 :=
  u0 • ((EuclideanSpace.proj (0 : Fin 2)).smulRight (u0 • rvE0 + u1 • rvE1)) +
  u1 • ((EuclideanSpace.proj (1 : Fin 2)).smulRight (u0 • rvE0 + u1 • rvE1))

private lemma rvLineProj_apply_zero (u0 u1 : ℝ) (x : rvV2) :
    (rvLineProj u0 u1 x).ofLp (0 : Fin 2) =
      (u0 * x.ofLp 0 + u1 * x.ofLp 1) * u0 := by
  simp [rvLineProj, rvE0, rvE1, EuclideanSpace.single,
    ContinuousLinearMap.smulRight_apply]
  ring

private lemma rvLineProj_apply_one (u0 u1 : ℝ) (x : rvV2) :
    (rvLineProj u0 u1 x).ofLp (1 : Fin 2) =
      (u0 * x.ofLp 0 + u1 * x.ofLp 1) * u1 := by
  simp [rvLineProj, rvE0, rvE1, EuclideanSpace.single,
    ContinuousLinearMap.smulRight_apply]
  ring

private lemma rvLineProj_idem (u0 u1 : ℝ) (hu : u0 ^ 2 + u1 ^ 2 = 1) :
    ∀ x, rvLineProj u0 u1 (rvLineProj u0 u1 x) = rvLineProj u0 u1 x := by
  intro x
  ext i
  fin_cases i
  · change (rvLineProj u0 u1 (rvLineProj u0 u1 x)).ofLp (0 : Fin 2) =
      (rvLineProj u0 u1 x).ofLp (0 : Fin 2)
    simp only [rvLineProj_apply_zero, rvLineProj_apply_one]
    calc
      (u0 * ((u0 * x.ofLp 0 + u1 * x.ofLp 1) * u0) +
          u1 * ((u0 * x.ofLp 0 + u1 * x.ofLp 1) * u1)) * u0
          = (u0 * x.ofLp 0 + u1 * x.ofLp 1) * (u0 ^ 2 + u1 ^ 2) * u0 := by ring
      _ = (u0 * x.ofLp 0 + u1 * x.ofLp 1) * u0 := by rw [hu]; ring
  · change (rvLineProj u0 u1 (rvLineProj u0 u1 x)).ofLp (1 : Fin 2) =
      (rvLineProj u0 u1 x).ofLp (1 : Fin 2)
    simp only [rvLineProj_apply_zero, rvLineProj_apply_one]
    calc
      (u0 * ((u0 * x.ofLp 0 + u1 * x.ofLp 1) * u0) +
          u1 * ((u0 * x.ofLp 0 + u1 * x.ofLp 1) * u1)) * u1
          = (u0 * x.ofLp 0 + u1 * x.ofLp 1) * (u0 ^ 2 + u1 ^ 2) * u1 := by ring
      _ = (u0 * x.ofLp 0 + u1 * x.ofLp 1) * u1 := by rw [hu]; ring

private lemma inner_rv (x y : rvV2) :
    ⟪x, y⟫_ℝ = x.ofLp 0 * y.ofLp 0 + x.ofLp 1 * y.ofLp 1 := by
  rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, Fin.sum_univ_two]
  simp [mul_comm]

private lemma rvLineProj_symm (u0 u1 : ℝ) :
    ∀ x y, ⟪rvLineProj u0 u1 x, y⟫_ℝ = ⟪x, rvLineProj u0 u1 y⟫_ℝ := by
  intro x y
  rw [inner_rv, inner_rv]
  simp [rvLineProj_apply_zero, rvLineProj_apply_one]
  ring

private lemma rvIsOrth {u0 u1 : ℝ} (hu : u0 ^ 2 + u1 ^ 2 = 1) :
    IsOrthProj (rvLineProj u0 u1) :=
  ⟨rvLineProj_idem u0 u1 hu, rvLineProj_symm u0 u1⟩

private lemma norm_sq_rv (x : rvV2) :
    ‖x‖ ^ 2 = x.ofLp 0 ^ 2 + x.ofLp 1 ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_two]
  simp

private def rvP : rvV2 →L[ℝ] rvV2 := rvLineProj (3 / 5) (4 / 5)
private def rvQ : rvV2 →L[ℝ] rvV2 := rvLineProj 1 0

private lemma rvP_isOrth : IsOrthProj rvP :=
  rvIsOrth (by norm_num : ((3 / 5 : ℝ)) ^ 2 + ((4 / 5 : ℝ)) ^ 2 = 1)

private lemma rvQ_isOrth : IsOrthProj rvQ :=
  rvIsOrth (by norm_num : (1 : ℝ) ^ 2 + (0 : ℝ) ^ 2 = 1)

/-- 命题 R5（非嵌套反例）：取条件方向 `(3/5,4/5)`、目标粗化到 `e0`、`x=(1,1)`，
`P Q ≠ P` 且 `ρ_P(Q x) = 9/25 < 49/50 = ρ_P(x)`；归一化可预测性在目标粗化下
可以下降。因此“越粗分辨率归一化可预测性越高”不是普遍定理。 -/
theorem resolution_nonnested_ratio_reversal_witness :
    ∃ (P Q : rvV2 →L[ℝ] rvV2) (x : rvV2),
      IsOrthProj P ∧ IsOrthProj Q ∧
      ¬ (∀ z, P (Q z) = P z) ∧
      predictabilityRatio P (Q x) < predictabilityRatio P x := by
  refine ⟨rvP, rvQ, rvE0 + rvE1, rvP_isOrth, rvQ_isOrth, ?_, ?_⟩
  · intro h
    have h1 := congrArg (fun v : rvV2 => v.ofLp (0 : Fin 2)) (h rvE1)
    simp [rvP, rvQ, rvLineProj_apply_zero, rvLineProj_apply_one,
      rvE1, EuclideanSpace.single] at h1
  · unfold predictabilityRatio
    simp only [norm_sq_rv]
    simp [rvP, rvQ, rvLineProj_apply_zero, rvLineProj_apply_one,
      rvE0, rvE1, EuclideanSpace.single]
    norm_num

end

end ResolutionIndexedPredictability
