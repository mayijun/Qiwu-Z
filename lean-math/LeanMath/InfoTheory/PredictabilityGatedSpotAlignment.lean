import LeanMath.InfoTheory.PredictabilityDecomposedTarget
import LeanMath.InfoTheory.ResolutionIndexedPredictability

/-!
# 可预测性门控光斑对齐与噪声参考软收缩（PGSA-NRS，DEV §2.2.307）的 Lean 核心命题

对应 `math/dev.md` §2.2.307。复用 §2.2.281 / §2.2.306 的抽象正交投影公理
`IsOrthProj` 与嵌套三分量分解，不重新构造条件期望测度。

本文件形式化四组代数命题：

1. **门控与退火（G）**：截断可预测性门 `gate c g` 非负、有界于 `[0,1]`、
   对可预测性估计 `g` 单调、在 `g≤0` 时为 0、在 `g≥c` 时为 1；退火门
   `annealedGate η c g = η * gate c g` 在 `η∈[0,1]` 时仍取值 `[0,1]`，
   对 `η` 单调，`η=0` 为纯保留起点、`η=1` 为完整门控。
2. **门控对齐损失（L）**：按共享 / 私有 / 不可预测三分量加权的
   `gatedAlign` 非负、在权重 `[0,1]` 下不超过全量对齐损失、权重全 1 时
   等于全量损失；权重为 0 的不可预测或私有分量扰动对损失精确中立；
   提高非负权重单调增加对齐压力。
3. **噪声参考软收缩（S）**：对正交投影噪声参考 `T` 与 `λ∈[0,1]`，
   `shrink T λ x = x - λ T x` 的平方范数分解为
   `‖x - T x‖² + (1-λ)²‖T x‖²`，能量下降 `(2λ-λ²)‖T x‖²` 且非扩张；
   当 `T Q = 0` 时 `P` 与 `Q` 分量（共享与私有语义）精确保留，且收缩只
   作用于不可预测残差；`λ<1` 时收缩算子单射（不坍缩 `Z`），`λ=1` 时核
   恰为 `range T`；若误用 `T = I - P`（盲删全部跨模态不可预测分量），
   `λ=1` 会把私有可预测分量 `Q x - P x` 一起删掉，能量损失为
   `‖Q x - P x‖² + ‖x - Q x‖²`。
4. **梯度正交、可靠性与读出几何（R）**：对齐梯度方向 `P(x-y)`、私有方向
   `(Q-P)x`、噪声方向 `T x` 两两正交；标量 Wiener 噪声份额
   `e²/(s²+e²) ∈ [0,1]`、对噪声方差单调、干净时退化为 0、纯噪声时退化为 1，
   且收缩后均方误差同时等于 `λ s²` 与 `(1-λ) e²`；逐向量正缩放（含 L2
   归一化读出）保持余弦对齐。

**不形式化**：条件期望投影/噪声参考算子 `T` 的存在与估计一致性、repeat /
augmentation 视图的交换性假设、有限样本置信区间与交叉拟合、门控/退火的
优化动力学与收敛、反坍缩/语义/decoder/任务收益、GPU 性能与三档缩放。
-/

namespace PredictabilityGatedSpotAlignment

open scoped InnerProductSpace BigOperators
open PredictabilityDecomposedTarget

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ### 1. 可预测性门控与退火 -/

/-- 截断可预测性门：`g` 是留出/在线估计的可预测比例，`c > 0` 是满权重尺度。 -/
noncomputable def gate (c g : ℝ) : ℝ := max 0 (min 1 (g / c))

/-- 退火门：`η ∈ [0,1]` 控制从纯保留（`η=0`）到完整门控（`η=1`）的渐进。 -/
noncomputable def annealedGate (η c g : ℝ) : ℝ := η * gate c g

lemma gate_nonneg (c g : ℝ) : 0 ≤ gate c g := le_max_left _ _

lemma gate_le_one (c g : ℝ) : gate c g ≤ 1 :=
  max_le (by norm_num) (min_le_left _ _)

lemma gate_eq_zero_of_nonpos (c g : ℝ) (hc : 0 < c) (hg : g ≤ 0) :
    gate c g = 0 := by
  unfold gate
  have hdiv : g / c ≤ 0 := div_nonpos_of_nonpos_of_nonneg hg hc.le
  have hmin : min (1 : ℝ) (g / c) = g / c :=
    min_eq_right (le_trans hdiv (by norm_num))
  rw [hmin]
  exact max_eq_left hdiv

lemma gate_eq_one_of_ge (c g : ℝ) (hc : 0 < c) (hg : c ≤ g) :
    gate c g = 1 := by
  unfold gate
  have hdiv : (1 : ℝ) ≤ g / c := (one_le_div hc).mpr hg
  have hmin : min (1 : ℝ) (g / c) = 1 := min_eq_left hdiv
  rw [hmin]
  exact max_eq_right (by norm_num)

lemma gate_monotone (c : ℝ) (hc : 0 < c) {g1 g2 : ℝ} (h : g1 ≤ g2) :
    gate c g1 ≤ gate c g2 := by
  unfold gate
  have hdiv : g1 / c ≤ g2 / c := div_le_div_of_nonneg_right h hc.le
  have hmin : min (1 : ℝ) (g1 / c) ≤ min (1 : ℝ) (g2 / c) :=
    min_le_min_left 1 hdiv
  exact max_le (le_max_left _ _) (le_trans hmin (le_max_right _ _))

lemma annealedGate_nonneg {η c g : ℝ} (hη : 0 ≤ η) :
    0 ≤ annealedGate η c g :=
  mul_nonneg hη (gate_nonneg c g)

lemma annealedGate_le_one {η c g : ℝ} (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    annealedGate η c g ≤ 1 := by
  unfold annealedGate
  have hg0 : 0 ≤ gate c g := gate_nonneg c g
  have hg1 : gate c g ≤ 1 := gate_le_one c g
  nlinarith

lemma annealedGate_monotone_eta {η1 η2 c g : ℝ} (hη : η1 ≤ η2) :
    annealedGate η1 c g ≤ annealedGate η2 c g := by
  unfold annealedGate
  exact mul_le_mul_of_nonneg_right hη (gate_nonneg c g)

lemma annealedGate_zero_warmup (c g : ℝ) : annealedGate 0 c g = 0 := by
  simp [annealedGate]

lemma annealedGate_full (c g : ℝ) : annealedGate 1 c g = gate c g := by
  simp [annealedGate]

/-! ### 2. 门控对齐损失：按共享 / 私有 / 不可预测分量加权 -/

/-- 门控对齐损失：`P` 为跨模态共享可预测投影，`Q` 为共享+私有联合可预测投影，
`wSh/wPr/wN` 分别作用于共享、私有、不可预测分量。 -/
noncomputable def gatedAlign (P Q : E →L[ℝ] E) (wSh wPr wN : ℝ) (x y : E) : ℝ :=
  wSh * ‖P (x - y)‖ ^ 2 +
    wPr * ‖(Q - P) (x - y)‖ ^ 2 +
    wN * ‖(x - y) - Q (x - y)‖ ^ 2

lemma gatedAlign_nonneg (P Q : E →L[ℝ] E) (wSh wPr wN : ℝ) (x y : E)
    (hSh : 0 ≤ wSh) (hPr : 0 ≤ wPr) (hN : 0 ≤ wN) :
    0 ≤ gatedAlign P Q wSh wPr wN x y := by
  unfold gatedAlign
  have h1 : 0 ≤ wSh * ‖P (x - y)‖ ^ 2 :=
    mul_nonneg hSh (sq_nonneg _)
  have h2 : 0 ≤ wPr * ‖(Q - P) (x - y)‖ ^ 2 :=
    mul_nonneg hPr (sq_nonneg _)
  have h3 : 0 ≤ wN * ‖(x - y) - Q (x - y)‖ ^ 2 :=
    mul_nonneg hN (sq_nonneg _)
  linarith

/-- 三分量平方分解（把 `Q-P` 写成 `Q d - P d` 的显式形式）。 -/
lemma diff_norm_sq_decomp_three (P Q : E →L[ℝ] E) (hP : IsOrthProj P)
    (hQ : IsOrthProj Q) (hPQ : ∀ x, P (Q x) = P x) (d : E) :
    ‖d‖ ^ 2 = ‖P d‖ ^ 2 + ‖(Q - P) d‖ ^ 2 + ‖d - Q d‖ ^ 2 := by
  have h := norm_sq_decomp_three P Q hP.2 hP.1 hQ.2 hQ.1 hPQ d
  have hsub : (Q - P) d = Q d - P d := by simp only [sub_apply]
  rw [hsub]
  linarith

/-- 权重在 `[0,1]` 内时，门控对齐损失不超过全量对齐损失 `‖x-y‖²`。 -/
lemma gatedAlign_le_total (P Q : E →L[ℝ] E) (hP : IsOrthProj P)
    (hQ : IsOrthProj Q) (hPQ : ∀ x, P (Q x) = P x)
    {wSh wPr wN : ℝ} (_hSh0 : 0 ≤ wSh) (hSh1 : wSh ≤ 1)
    (_hPr0 : 0 ≤ wPr) (hPr1 : wPr ≤ 1)
    (_hN0 : 0 ≤ wN) (hN1 : wN ≤ 1) (x y : E) :
    gatedAlign P Q wSh wPr wN x y ≤ ‖x - y‖ ^ 2 := by
  let d := x - y
  have hdec := diff_norm_sq_decomp_three P Q hP hQ hPQ d
  have ha : 0 ≤ ‖P d‖ ^ 2 := sq_nonneg _
  have hb : 0 ≤ ‖(Q - P) d‖ ^ 2 := sq_nonneg _
  have hc : 0 ≤ ‖d - Q d‖ ^ 2 := sq_nonneg _
  have h1 : wSh * ‖P d‖ ^ 2 ≤ 1 * ‖P d‖ ^ 2 :=
    mul_le_mul_of_nonneg_right hSh1 ha
  have h2 : wPr * ‖(Q - P) d‖ ^ 2 ≤ 1 * ‖(Q - P) d‖ ^ 2 :=
    mul_le_mul_of_nonneg_right hPr1 hb
  have h3 : wN * ‖d - Q d‖ ^ 2 ≤ 1 * ‖d - Q d‖ ^ 2 :=
    mul_le_mul_of_nonneg_right hN1 hc
  unfold gatedAlign
  dsimp [d] at hdec ⊢
  linarith

lemma gatedAlign_eq_total_of_ones (P Q : E →L[ℝ] E) (hP : IsOrthProj P)
    (hQ : IsOrthProj Q) (hPQ : ∀ x, P (Q x) = P x) (x y : E) :
    gatedAlign P Q 1 1 1 x y = ‖x - y‖ ^ 2 := by
  unfold gatedAlign
  have hdec := diff_norm_sq_decomp_three P Q hP hQ hPQ (x - y)
  linarith

/-- 提高任一分量的非负权重不会降低对齐压力。 -/
lemma gatedAlign_mono_weights (P Q : E →L[ℝ] E) {wSh wSh' wPr wPr' wN wN' : ℝ}
    (hSh : wSh ≤ wSh') (hPr : wPr ≤ wPr') (hN : wN ≤ wN') (x y : E) :
    gatedAlign P Q wSh wPr wN x y ≤
      gatedAlign P Q wSh' wPr' wN' x y := by
  unfold gatedAlign
  have ha : 0 ≤ ‖P (x - y)‖ ^ 2 := sq_nonneg _
  have hb : 0 ≤ ‖(Q - P) (x - y)‖ ^ 2 := sq_nonneg _
  have hc : 0 ≤ ‖(x - y) - Q (x - y)‖ ^ 2 := sq_nonneg _
  have h1 : wSh * ‖P (x - y)‖ ^ 2 ≤ wSh' * ‖P (x - y)‖ ^ 2 :=
    mul_le_mul_of_nonneg_right hSh ha
  have h2 : wPr * ‖(Q - P) (x - y)‖ ^ 2 ≤ wPr' * ‖(Q - P) (x - y)‖ ^ 2 :=
    mul_le_mul_of_nonneg_right hPr hb
  have h3 : wN * ‖(x - y) - Q (x - y)‖ ^ 2 ≤
      wN' * ‖(x - y) - Q (x - y)‖ ^ 2 :=
    mul_le_mul_of_nonneg_right hN hc
  linarith

/-- 不可预测扰动中立：当 `wN = 0` 且扰动 `δ` 位于 `ker P ∩ ker Q` 时，
门控对齐损失对 `x → x + δ` 不变。 -/
lemma gatedAlign_unpredictable_neutral (P Q : E →L[ℝ] E) (wSh wPr : ℝ) (x y δ : E)
    (hPδ : P δ = 0) (hQδ : Q δ = 0) :
    gatedAlign P Q wSh wPr 0 (x + δ) y =
      gatedAlign P Q wSh wPr 0 x y := by
  unfold gatedAlign
  have hshift : (x + δ) - y = (x - y) + δ := by abel
  have hPd : P ((x - y) + δ) = P (x - y) := by
    rw [map_add, hPδ, add_zero]
  have hQd : (Q - P) ((x - y) + δ) = (Q - P) (x - y) := by
    rw [map_add]
    have hzero : (Q - P) δ = 0 := by
      simp only [sub_apply, hQδ, hPδ, sub_self]
    rw [hzero, add_zero]
  rw [hshift, hPd, hQd]
  ring

/-- 私有可预测扰动中立：当 `wPr = 0` 且 `δ` 位于 `range Q ∩ ker P` 时，
门控对齐损失对 `x → x + δ` 不变（私有语义不被跨模态对齐拉扯）。 -/
lemma gatedAlign_private_neutral (P Q : E →L[ℝ] E) (wSh wN : ℝ) (x y δ : E)
    (hPδ : P δ = 0) (hQδ : Q δ = δ) :
    gatedAlign P Q wSh 0 wN (x + δ) y =
      gatedAlign P Q wSh 0 wN x y := by
  unfold gatedAlign
  have hshift : (x + δ) - y = (x - y) + δ := by abel
  have hPd : P ((x - y) + δ) = P (x - y) := by
    rw [map_add, hPδ, add_zero]
  have hRes : ((x - y) + δ) - Q ((x - y) + δ) =
      (x - y) - Q (x - y) := by
    rw [map_add, hQδ]
    abel
  rw [hshift, hPd, hRes]
  ring

/-! ### 3. 噪声参考软收缩：保留语义、只缩不可预测噪声 -/

/-- 软收缩算子：沿噪声参考投影 `T` 缩掉比例 `λ`，`0 ≤ λ ≤ 1`。 -/
noncomputable def shrink (T : E →L[ℝ] E) (lam : ℝ) (x : E) : E :=
  x - lam • T x

/-- 软收缩的平方范数分解：`‖x - λTx‖² = ‖x-Tx‖² + (1-λ)²‖Tx‖²`。 -/
lemma shrink_norm_sq (T : E →L[ℝ] E) (hT : IsOrthProj T) (lam : ℝ) (x : E) :
    ‖shrink T lam x‖ ^ 2 = ‖x - T x‖ ^ 2 + (1 - lam) ^ 2 * ‖T x‖ ^ 2 := by
  have hdecomp : shrink T lam x = (x - T x) + (1 - lam) • T x := by
    unfold shrink
    rw [sub_smul, one_smul]
    abel
  have horth : ⟪x - T x, (1 - lam) • T x⟫_ℝ = 0 := by
    rw [inner_smul_right]
    have h0 : ⟪x - T x, T x⟫_ℝ = 0 :=
      proj_residual_orthogonal T hT x x
    rw [h0, mul_zero]
  rw [hdecomp, norm_add_sq_of_orthogonal horth]
  have hnorm : ‖(1 - lam) • T x‖ ^ 2 = (1 - lam) ^ 2 * ‖T x‖ ^ 2 := by
    rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  rw [hnorm]

/-- 软收缩的能量下降恒等式：`‖x‖² - ‖shrink T λ x‖² = (2λ-λ²)‖T x‖²`。 -/
theorem shrink_energy_reduction (T : E →L[ℝ] E) (hT : IsOrthProj T)
    (lam : ℝ) (x : E) :
    ‖x‖ ^ 2 - ‖shrink T lam x‖ ^ 2 = (2 * lam - lam ^ 2) * ‖T x‖ ^ 2 := by
  have hsq := shrink_norm_sq T hT lam x
  have hdec := (proj_energy_contraction T hT.1 hT.2 x).2
  rw [hsq, hdec]
  ring

/-- 当 `λ∈[0,1]` 时，软收缩不增加范数（能量非增）。 -/
theorem shrink_energy_le (T : E →L[ℝ] E) (hT : IsOrthProj T)
    {lam : ℝ} (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1) (x : E) :
    ‖shrink T lam x‖ ^ 2 ≤ ‖x‖ ^ 2 := by
  have hred := shrink_energy_reduction T hT lam x
  have hnonneg : 0 ≤ 2 * lam - lam ^ 2 := by
    have hprod : 0 ≤ lam * (2 - lam) :=
      mul_nonneg hlam0 (by linarith)
    nlinarith
  have hTx : 0 ≤ ‖T x‖ ^ 2 := sq_nonneg _
  nlinarith

/-- 噪声参考正交于语义联合子空间（`T Q = 0`）时，`T` 的像落在 `ker Q`。 -/
lemma orthogonal_T_rangeQ (T Q : E →L[ℝ] E) (hT : IsOrthProj T)
    (hQ : IsOrthProj Q) (hTQ : ∀ x, T (Q x) = 0) :
    ∀ x, Q (T x) = 0 := by
  intro x
  have hinner : ∀ y, ⟪Q (T x), y⟫_ℝ = 0 := by
    intro y
    calc
      ⟪Q (T x), y⟫_ℝ = ⟪T x, Q y⟫_ℝ := hQ.2 (T x) y
      _ = ⟪x, T (Q y)⟫_ℝ := hT.2 x (Q y)
      _ = 0 := by rw [hTQ y, inner_zero_right]
  have hself : ⟪Q (T x), Q (T x)⟫_ℝ = 0 := hinner (Q (T x))
  exact inner_self_eq_zero.mp hself

/-- 若 `P ≤ Q`，则 `Q` 在 `range P` 上恒等。 -/
lemma nested_Q_fixes_P (P Q : E →L[ℝ] E) (hP : IsOrthProj P)
    (hQ : IsOrthProj Q) (hPQ : ∀ x, P (Q x) = P x) :
    ∀ x, Q (P x) = P x := by
  intro x
  have hinner : ∀ y, ⟪Q (P x), y⟫_ℝ = ⟪P x, y⟫_ℝ := by
    intro y
    calc
      ⟪Q (P x), y⟫_ℝ = ⟪P x, Q y⟫_ℝ := hQ.2 (P x) y
      _ = ⟪x, P (Q y)⟫_ℝ := hP.2 x (Q y)
      _ = ⟪x, P y⟫_ℝ := by rw [hPQ y]
      _ = ⟪P x, y⟫_ℝ := (hP.2 x y).symm
  have hzero : ⟪Q (P x) - P x, Q (P x) - P x⟫_ℝ = 0 := by
    rw [inner_sub_left, hinner (Q (P x) - P x), sub_self]
  exact sub_eq_zero.mp (inner_self_eq_zero.mp hzero)

/-- `T Q = 0` 蕴含 `T P = 0` 且 `T` 杀死私有增量方向 `Q-P`。 -/
lemma orthogonal_T_kills_semantic (P Q T : E →L[ℝ] E)
    (hP : IsOrthProj P) (hQ : IsOrthProj Q) (_hT : IsOrthProj T)
    (hPQ : ∀ x, P (Q x) = P x) (hTQ : ∀ x, T (Q x) = 0) :
    (∀ x, T (P x) = 0) ∧ (∀ x, T ((Q - P) x) = 0) := by
  have hQP : ∀ x, Q (P x) = P x := nested_Q_fixes_P P Q hP hQ hPQ
  constructor
  · intro x
    calc
      T (P x) = T (Q (P x)) := by rw [hQP x]
      _ = 0 := hTQ (P x)
  · intro x
    have hsub : (Q - P) x = Q x - P x := by simp only [sub_apply]
    rw [hsub, map_sub, hTQ x]
    have hTP : T (P x) = 0 := by
      calc
        T (P x) = T (Q (P x)) := by rw [hQP x]
        _ = 0 := hTQ (P x)
    rw [hTP, sub_zero]

/-- 命题 S1（语义保留）：若噪声参考满足 `T Q = 0`，则软收缩精确保留
共享分量 `P x` 与联合可预测分量 `Q x`。 -/
theorem shrink_preserves_semantic (P Q T : E →L[ℝ] E)
    (_hP : IsOrthProj P) (hQ : IsOrthProj Q) (hT : IsOrthProj T)
    (hPQ : ∀ x, P (Q x) = P x) (hTQ : ∀ x, T (Q x) = 0)
    (lam : ℝ) (x : E) :
    P (shrink T lam x) = P x ∧ Q (shrink T lam x) = Q x := by
  have hQT : ∀ x, Q (T x) = 0 := orthogonal_T_rangeQ T Q hT hQ hTQ
  have hPT : ∀ x, P (T x) = 0 := by
    intro x
    calc
      P (T x) = P (Q (T x)) := by rw [hPQ (T x)]
      _ = P 0 := by rw [hQT x]
      _ = 0 := by simp
  constructor
  · unfold shrink
    rw [map_sub, map_smul, hPT x, smul_zero, sub_zero]
  · unfold shrink
    rw [map_sub, map_smul, hQT x, smul_zero, sub_zero]

/-- 命题 S2（只缩不可预测残差）：`T Q = 0` 时 `T x = T(x - Q x)`，故软收缩
能量下降完全来自不可预测残差分量。 -/
theorem shrink_noise_lives_in_residual (Q T : E →L[ℝ] E)
    (hT : IsOrthProj T) (hQ : IsOrthProj Q)
    (hTQ : ∀ x, T (Q x) = 0) (x : E) :
    T x = T (x - Q x) ∧ Q (T x) = 0 := by
  constructor
  · rw [map_sub, hTQ x, sub_zero]
  · exact orthogonal_T_rangeQ T Q hT hQ hTQ x

/-- 命题 S3（非坍缩）：`λ < 1` 时软收缩算子单射，不会把非零 `Z` 压成零。 -/
theorem shrink_injective_of_lam_lt_one (T : E →L[ℝ] E) (hT : IsOrthProj T)
    {lam : ℝ} (hlam : lam < 1) {x : E} (hx : shrink T lam x = 0) : x = 0 := by
  have hsq := shrink_norm_sq T hT lam x
  have hsum : ‖x - T x‖ ^ 2 + (1 - lam) ^ 2 * ‖T x‖ ^ 2 = 0 := by
    rw [← hsq, hx]
    simp
  have h1nonneg : 0 ≤ ‖x - T x‖ ^ 2 := sq_nonneg _
  have h2nonneg : 0 ≤ (1 - lam) ^ 2 * ‖T x‖ ^ 2 :=
    mul_nonneg (sq_nonneg _) (sq_nonneg _)
  have h1zero : ‖x - T x‖ ^ 2 = 0 := by nlinarith
  have h2zero : (1 - lam) ^ 2 * ‖T x‖ ^ 2 = 0 := by nlinarith
  have hnorm1 : ‖x - T x‖ = 0 := by
    have := sq_eq_zero_iff.mp h1zero
    exact this
  have hnorm2 : ‖T x‖ = 0 := by
    have hsq0 : (1 - lam) ^ 2 = 0 ∨ ‖T x‖ ^ 2 = 0 :=
      mul_eq_zero.mp h2zero
    cases hsq0 with
    | inl hcoef =>
        have hcoef0 : 1 - lam = 0 := sq_eq_zero_iff.mp hcoef
        linarith
    | inr hnormSq =>
        have hnorm0 : ‖T x‖ = 0 := by
          have := sq_eq_zero_iff.mp hnormSq
          exact this
        exact hnorm0
  have hx1 : x - T x = 0 := norm_eq_zero.mp hnorm1
  have hx2 : T x = 0 := norm_eq_zero.mp hnorm2
  calc
    x = (x - T x) + T x := by abel
    _ = 0 := by rw [hx1, hx2, add_zero]

/-- 命题 S4（`λ=1` 核）：硬收缩 `shrink T 1 x = 0` 当且仅当 `x ∈ range T`。 -/
theorem shrink_one_eq_zero_iff (T : E →L[ℝ] E) (x : E) :
    shrink T 1 x = 0 ↔ T x = x := by
  unfold shrink
  simp only [one_smul]
  constructor
  · intro h
    exact (sub_eq_zero.mp h).symm
  · intro h
    rw [h, sub_self]

/-- 命题 S5（盲删反例）：若误把噪声参考取为 `T = I - P`（全部跨模态不可预测
方向），`λ=1` 会连同私有可预测分量 `Q x - P x` 一起删除，能量损失为
`‖Q x - P x‖² + ‖x - Q x‖²`。这说明“不可预测 ≠ 噪声”，噪声参考必须正交于
私有语义子空间（`T Q = 0`），而不是等于 `I-P`。 -/
theorem blind_cross_unpredictable_shrink_kills_private
    (P Q : E →L[ℝ] E) (hP : IsOrthProj P) (hQ : IsOrthProj Q)
    (hPQ : ∀ x, P (Q x) = P x) (x : E) :
    shrink ((1 : E →L[ℝ] E) - P) 1 x = P x ∧
      ‖x‖ ^ 2 - ‖shrink ((1 : E →L[ℝ] E) - P) 1 x‖ ^ 2 =
        ‖Q x - P x‖ ^ 2 + ‖x - Q x‖ ^ 2 := by
  have hshrink : shrink ((1 : E →L[ℝ] E) - P) 1 x = P x := by
    unfold shrink
    simp
  constructor
  · exact hshrink
  · rw [hshrink]
    have hdec := norm_sq_decomp_three P Q hP.2 hP.1 hQ.2 hQ.1 hPQ x
    linarith

/-! ### 4. 梯度正交、Wiener 可靠性与读出几何 -/

/-- 命题 R1（三通道梯度正交）：对齐方向 `P(x-y)`、私有方向 `(Q-P)x`、
噪声方向 `T x` 两两正交。因此共享对齐、私有保留、噪声收缩在一阶上互不抵消。 -/
theorem three_channel_gradients_orthogonal (P Q T : E →L[ℝ] E)
    (hP : IsOrthProj P) (hQ : IsOrthProj Q) (hT : IsOrthProj T)
    (hPQ : ∀ x, P (Q x) = P x) (hTQ : ∀ x, T (Q x) = 0) (x y : E) :
    ⟪P (x - y), (Q - P) x⟫_ℝ = 0 ∧
      ⟪P (x - y), T x⟫_ℝ = 0 ∧
      ⟪(Q - P) x, T x⟫_ℝ = 0 := by
  have hTkills := orthogonal_T_kills_semantic P Q T hP hQ hT hPQ hTQ
  have hTP : ∀ z, T (P z) = 0 := hTkills.1
  have hTpriv : ∀ z, T ((Q - P) z) = 0 := hTkills.2
  have hPpriv : ∀ z, P ((Q - P) z) = 0 := by
    intro z
    have hsub : (Q - P) z = Q z - P z := by simp only [sub_apply]
    rw [hsub, map_sub, hPQ z, hP.1 z, sub_self]
  constructor
  · have h0 : ⟪P (x - y), (Q - P) x⟫_ℝ =
        ⟪x - y, P ((Q - P) x)⟫_ℝ := hP.2 (x - y) ((Q - P) x)
    rw [h0, hPpriv x, inner_zero_right]
  constructor
  · have h0 : ⟪P (x - y), T x⟫_ℝ = ⟪T (P (x - y)), x⟫_ℝ :=
      (hT.2 (P (x - y)) x).symm
    rw [h0, hTP (x - y), inner_zero_left]
  · have h0 : ⟪(Q - P) x, T x⟫_ℝ = ⟪T ((Q - P) x), x⟫_ℝ :=
      (hT.2 ((Q - P) x) x).symm
    rw [h0, hTpriv x, inner_zero_left]

/-- 命题 R2（Wiener 噪声份额）：`λ = e²/(s²+e²)` 落在 `[0,1]`。 -/
theorem wiener_gate_bounds (s2 e2 : ℝ) (hs : 0 ≤ s2) (he : 0 ≤ e2)
    (hpos : 0 < s2 + e2) :
    0 ≤ e2 / (s2 + e2) ∧ e2 / (s2 + e2) ≤ 1 := by
  constructor
  · exact div_nonneg he hpos.le
  · exact (div_le_one hpos).mpr (by linarith)

/-- 命题 R3（Wiener 收缩均方误差对偶）：令 `λ = e²/(s²+e²)`、`α = s²/(s²+e²)`，
则收缩估计 `α x` 的均方误差同时等于 `λ s²` 与 `(1-λ) e²`。 -/
theorem wiener_mse_identity (s2 e2 : ℝ) (hpos : 0 < s2 + e2) :
    (let lam := e2 / (s2 + e2)
     let alpha := s2 / (s2 + e2)
     (1 - alpha) ^ 2 * s2 + alpha ^ 2 * e2 = lam * s2 ∧
       (1 - alpha) ^ 2 * s2 + alpha ^ 2 * e2 = (1 - lam) * e2) := by
  intro lam alpha
  have hden : s2 + e2 ≠ 0 := ne_of_gt hpos
  constructor <;> dsimp [lam, alpha] <;> field_simp [hden] <;> ring

/-- 命题 R4（噪声份额单调）：固定信号方差 `s²>0` 时，噪声方差越大，
Wiener 噪声份额 `e²/(s²+e²)` 越大。 -/
theorem wiener_gate_monotone (s2 : ℝ) (hs : 0 < s2) {e1 e2 : ℝ}
    (he0 : 0 ≤ e1) (he : e1 ≤ e2) :
    e1 / (s2 + e1) ≤ e2 / (s2 + e2) := by
  have hd1 : 0 < s2 + e1 := by linarith
  have hd2 : 0 < s2 + e2 := by linarith
  have hden1 : s2 + e1 ≠ 0 := ne_of_gt hd1
  have hden2 : s2 + e2 ≠ 0 := ne_of_gt hd2
  field_simp [hden1, hden2]
  nlinarith [mul_le_mul_of_nonneg_right he hs.le]

/-- 命题 R5（逐向量正缩放保持余弦）：L2 归一化读出等逐向量正缩放不改变
余弦对齐。 -/
theorem positive_scaling_preserves_cos (u v : E) {a b : ℝ}
    (ha : 0 < a) (hb : 0 < b) (hu : ‖u‖ ≠ 0) (hv : ‖v‖ ≠ 0) :
    ⟪a • u, b • v⟫_ℝ / (‖a • u‖ * ‖b • v‖)
      = ⟪u, v⟫_ℝ / (‖u‖ * ‖v‖) := by
  have ha0 : a ≠ 0 := ne_of_gt ha
  have hb0 : b ≠ 0 := ne_of_gt hb
  simp only [real_inner_smul_left, real_inner_smul_right, norm_smul,
    Real.norm_of_nonneg (le_of_lt ha), Real.norm_of_nonneg (le_of_lt hb)]
  field_simp [ha0, hb0, hu, hv]

/-- L2 归一化读出。 -/
noncomputable def l2norm (x : E) : E := (‖x‖)⁻¹ • x

lemma l2norm_norm (x : E) (hx : x ≠ 0) : ‖l2norm x‖ = 1 := by
  unfold l2norm
  have hpos : 0 < ‖x‖ := norm_pos_iff.mpr hx
  rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hpos.le),
    inv_mul_cancel₀ (ne_of_gt hpos)]

lemma l2norm_preserves_cos (u v : E) (hu : u ≠ 0) (hv : v ≠ 0) :
    ⟪l2norm u, l2norm v⟫_ℝ / (‖l2norm u‖ * ‖l2norm v‖)
      = ⟪u, v⟫_ℝ / (‖u‖ * ‖v‖) := by
  have hu' : 0 < ‖u‖ := norm_pos_iff.mpr hu
  have hv' : 0 < ‖v‖ := norm_pos_iff.mpr hv
  unfold l2norm
  exact positive_scaling_preserves_cos u v (inv_pos.mpr hu') (inv_pos.mpr hv')
    (ne_of_gt hu') (ne_of_gt hv')

end

end PredictabilityGatedSpotAlignment
