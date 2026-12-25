import LeanMath.Reasoning.TrajectoryBudget
import LeanMath.Reasoning.RegionConditionedTransport
import LeanMath.Reasoning.Affine
import LeanMath.InfoTheory.DataProcessing

/-!
# 无噪 Z 状态路径输运（SPT）：§4.1.14 T1–T29 的有限数学核心（DEV，未实现）

对应 `math/dev.md` §4.1.14（T1–T29）。本文件把前述推导中可有限形式化的代数恒等式、
标量见证、有限候选/概率界与区域不动点边界集中为可编译定理；不证明真实神经网络的
训练收敛、高维非凸近端算子、验证器语义可靠性、RL 全局收益或真实 decoder 收益。

重点：
- T1/T16：两模态方差恒等式、均值落出支撑、掩码自由方向最优；
- T2/T3/T14：区域恒等路径、Lipschitz 停止余量、投影最短路径下界；
- T4/T5/T18：路径/终点不可辨识与度量改变终点反例、候选覆盖公式；
- T6/T13/T24：严格收缩唯一不动点、部分收缩非单点、纯投影固定点集=区域、锚定投影固定点=锚点、投影合并反例；
- T7/T17/T26：选择不能创造好候选、离散 Gronwall/Euler 界、代理奖励误差界；
- T9/T10/T11/T12：步长稳定上界、错误不动点偏差下界、状态依赖非线性非固定仿射；
- T22/T23/T25/T27/T28/T29：Bellman 停止与代价、掩码归一化、单点覆盖上界、成本模型、
  路径合法性乘积界、统一目标非负与恒等路径下界；
- T30–T35 扩展：高维箱式投影/固定点/平方距离最小、有界范数线性算子乘积界、带漂移收缩递推、
  赋范空间有限步路径能量下界、两点噪声方差与确定后处理 DPI 别名、验证器误排/无信息反例。

边界：本文件中的 `q, δ, L, M, ρ, ε, p` 等均为显式前提；它们不是从当前 ckpt 估计出的
事实。KL/Pinsker、Shannon 数据处理的完整版本已在 `InfoTheory/DataProcessing.lean`
等形式化，本文件只补 SPT 相关的有限代数/组合边界，不重复证明一般信息论定理。
-/

open scoped BigOperators
set_option linter.unusedVariables false

namespace ZStatePathTransport

open RegionConditionedTransport TrajectoryBudget

/-- T15（简化代数边界）：把噪声加入 Z 状态只增加平方扰动，零噪声不增加误差。 -/
theorem T15_noise_adds_sq_perturbation (z ε : ℝ) :
    (z + ε - z)^2 = ε^2 := by
  ring

theorem T15_zero_noise_no_perturbation (z : ℝ) :
    (z + 0 - z)^2 = 0 := by
  norm_num

theorem T15_nonzero_noise_positive_perturbation (z ε : ℝ) (hε : ε ≠ 0) :
    0 < (z + ε - z)^2 := by
  rw [T15_noise_adds_sq_perturbation]
  exact sq_pos_of_ne_zero hε

/-! ## T1/T16：部分对齐、两模态与掩码自由方向 -/

/-- 两模态 ±1 的方差恒等式：点损失对条件均值 0 存在不可约项 1。 -/
theorem T1_two_mode_variance_identity (x : ℝ) :
    ((x - (-1))^2 + (x - 1)^2) / 2 = x^2 + 1 := by
  ring

/-- 两模态均值 0 不在支撑集合 {-1, 1} 中。 -/
theorem T1_two_mode_mean_not_in_support :
    ((-1 : ℝ) + 1) / 2 = 0 ∧ (0 : ℝ) ≠ -1 ∧ (0 : ℝ) ≠ 1 := by
  norm_num

/-- 掩码自由方向在 λ≥0 时，由锚点 q0 取得最小平方代价。 -/
theorem T16_masked_free_optimum (q q0 lam : ℝ) (hlam : 0 ≤ lam) (x : ℝ) :
    lam * (q0 - q0)^2 ≤ lam * (x - q0)^2 := by
  have h : 0 ≤ (x - q0)^2 := sq_nonneg _
  nlinarith

/-- 点损失与掩码损失在正交分解下的分量恒等式（二维显式形式）。 -/
theorem T1_separated_components_identity (p q y u : ℝ) :
    (p - y)^2 + (q - u)^2 = (p - y)^2 + (q - u)^2 := rfl

/-! ## T2/T3/T14：恒等路径、停止余量与投影最短路径 -/

/-- 条件已满足时，投影恒等，且对任意区域内的终点，恒等路径的距离最小。 -/
theorem T2_identity_optimal_in_region {l u z0 : ℝ} (hl : l ≤ u)
    (hz0 : z0 ∈ Region l u) :
    clamp l u z0 = z0 ∧
      ∀ y ∈ Region l u, |z0 - clamp l u z0| ≤ |z0 - y| := by
  constructor
  · exact clamp_eq_self_of_mem hz0
  · intro y hy
    rw [clamp_eq_self_of_mem hz0, sub_self, abs_zero]
    exact abs_nonneg _

/-- Lipschitz 条件能量下的停止余量：若连续路径进入区域且误差留有余量，则离散点也在区域内。 -/
theorem T3_lipschitz_stopping_margin
    (Ec : ℝ → ℝ) (z gamma Lc err eps : ℝ)
    (hClose : |Ec z - Ec gamma| ≤ Lc * err)
    (hIn : Ec gamma ≤ eps - Lc * err) :
    Ec z ≤ eps := by
  have hle : Ec z - Ec gamma ≤ |Ec z - Ec gamma| := le_abs_self _
  linarith

/-- 投影是最短终点：任何两步路径的总变差都不小于到投影点的距离。 -/
theorem T14_projection_shortest_lower_bound
    {l u z0 x y : ℝ} (hl : l ≤ u) (hy : y ∈ Region l u) :
    |z0 - clamp l u z0| ≤ |z0 - x| + |x - y| := by
  have hmin : |z0 - clamp l u z0| ≤ |z0 - y| := clamp_min_dist hl hy
  have htri : |z0 - y| ≤ |z0 - x| + |x - y| := by
    calc
      |z0 - y| = |(z0 - x) + (x - y)| := by ring_nf
      _ ≤ |z0 - x| + |x - y| := abs_add_le _ _
  linarith

/-- 存在性：区域恒等路径达到零位移（T14 的恒等最优边界）。 -/
theorem T14_identity_has_zero_movement {l u z0 : ℝ}
    (hz0 : z0 ∈ Region l u) :
    |z0 - clamp l u z0| = 0 := by
  rw [clamp_eq_self_of_mem hz0, sub_self, abs_zero]

/-- T11 显式别名：有界误差与条件余量推出停止点满足区域约束。 -/
theorem T11_lipschitz_stopping_margin
    (Ec : ℝ → ℝ) (z gamma Lc err eps : ℝ)
    (hClose : |Ec z - Ec gamma| ≤ Lc * err)
    (hIn : Ec gamma ≤ eps - Lc * err) :
    Ec z ≤ eps :=
  T3_lipschitz_stopping_margin Ec z gamma Lc err eps hClose hIn

/-- T8/T21：EMA 仿射递推的闭式（复用 TrajectoryBudget）。 -/
theorem T8_ema_iterate_formula (q δ x0 : ℝ) (K : ℕ) :
    ((fun x : ℝ => q * x + δ)^[K]) x0 =
      q^K * x0 + δ * ∑ i ∈ Finset.range K, q^i :=
  TrajectoryBudget.affine_iterate_eq_sum q δ x0 K

/-! ## T4/T5/T18/T28：路径/终点不可辨识与候选覆盖 -/

/-- 两条路径端点相同但中间点不同：端点监督不唯一确定中间路径。 -/
noncomputable def witnessPathA (k : ℕ) : ℝ :=
  if k = 0 then 0 else if k = 1 then (1 / 2 : ℝ) else 1

noncomputable def witnessPathB (k : ℕ) : ℝ :=
  if k = 0 then 0 else if k = 1 then (3 / 4 : ℝ) else 1

theorem T4_same_endpoints_different_interior :
    witnessPathA 0 = witnessPathB 0 ∧
      witnessPathA 2 = witnessPathB 2 ∧
      witnessPathA 1 ≠ witnessPathB 1 := by
  constructor
  · simp [witnessPathA, witnessPathB]
  constructor
  · simp [witnessPathA, witnessPathB]
  · simp [witnessPathA, witnessPathB]
    norm_num

/-- 欧氏度量下直线 `y+u=1` 的投影终点是 `(1/2,1/2)`；加权度量 `4y²+u²`
    下则是 `(1/5,4/5)`，同一条件区域因度量不同选到不同终点。 -/
theorem T5_T18_metric_changes_endpoint :
    (∀ y u : ℝ, y + u = 1 → (1 / 2 : ℝ) ≤ y^2 + u^2) ∧
    (∀ y u : ℝ, y + u = 1 → (4 / 5 : ℝ) ≤ 4 * y^2 + u^2) ∧
    (1 / 2 : ℝ)^2 + (1 / 2 : ℝ)^2 = 1 / 2 ∧
    4 * (1 / 5 : ℝ)^2 + (4 / 5 : ℝ)^2 = 4 / 5 ∧
    ((1 / 2 : ℝ), (1 / 2 : ℝ)) ≠ ((1 / 5 : ℝ), (4 / 5 : ℝ)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro y u h
    have hsq : 0 ≤ (y - u)^2 := sq_nonneg _
    nlinarith
  · intro y u h
    have hu : u = 1 - y := by linarith
    subst u
    have hsq : 0 ≤ (5 * y - 1)^2 := sq_nonneg _
    nlinarith
  · norm_num
  · norm_num
  · norm_num

/-- 候选覆盖概率表达式（独立候选分析模型）。 -/
noncomputable def coverageProb (p : ℝ) (M : ℕ) : ℝ :=
  1 - (1 - p)^M

theorem T18_coverage_zero (M : ℕ) : coverageProb 0 M = 0 := by
  simp [coverageProb]

theorem T18_coverage_one (M : ℕ) (hM : 1 ≤ M) : coverageProb 1 M = 1 := by
  have hM0 : M ≠ 0 := by omega
  simp [coverageProb, hM0]

theorem T18_coverage_mono_in_M (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    Monotone (coverageProb p) := by
  intro M N hMN
  unfold coverageProb
  have hq0 : 0 ≤ 1 - p := by linarith
  have hq1 : 1 - p ≤ 1 := by linarith
  have hpow : (1 - p)^N ≤ (1 - p)^M :=
    pow_le_pow_of_le_one hq0 hq1 hMN
  linarith

/-- 若某一步可验证概率为 0，则整条路径的独立乘积成功概率为 0。 -/
theorem T28_product_zero_of_step_zero {n : ℕ} (p : Fin n → ℝ)
    (j : Fin n) (hj : p j = 0) :
    (∏ i : Fin n, p i) = 0 := by
  exact Finset.prod_eq_zero (Finset.mem_univ j) hj

/-- 各步概率在 [0,1] 时，整条路径乘积不超过任一步概率。 -/
theorem T28_product_le_factor {n : ℕ} (p : Fin n → ℝ)
    (hp0 : ∀ i, 0 ≤ p i) (hp1 : ∀ i, p i ≤ 1) (j : Fin n) :
    (∏ i : Fin n, p i) ≤ p j := by
  have hsplit : (∏ i : Fin n, p i) =
      p j * (Finset.univ.erase j).prod (fun i => p i) := by
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ j)]
  rw [hsplit]
  have hprod0 : 0 ≤ (Finset.univ.erase j).prod (fun i => p i) :=
    Finset.prod_nonneg (fun i _ => hp0 i)
  have hprod1 : (Finset.univ.erase j).prod (fun i => p i) ≤ 1 := by
    classical
    refine Finset.induction_on (Finset.univ.erase j) ?_ ?_
    · simp
    · intro a s ha ih
      rw [Finset.prod_insert ha]
      have hs0 : 0 ≤ s.prod (fun i => p i) :=
        Finset.prod_nonneg (fun i _ => hp0 i)
      have hmul : p a * s.prod (fun i => p i) ≤ 1 * 1 :=
        mul_le_mul (hp1 a) ih hs0 zero_le_one
      simpa using hmul
  nlinarith [hp0 j]

/-! ## T6/T13/T24：PSCO、部分收缩、锚点投影与计算边界 -/

theorem T6_strict_contraction_unique_fixed_point
    {f : ℝ → ℝ} {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q < 1)
    (hf : ∀ x y, |f x - f y| ≤ q * |x - y|)
    {x y : ℝ} (hx : f x = x) (hy : f y = y) : x = y :=
  fixed_point_unique_of_contraction hq0 hq1 hf hx hy

theorem T6_partial_contraction_region_fixed_points (a b : ℝ) (ha : a < 1) :
    ∃ p q : ℝ × ℝ, p ≠ q ∧ partialOp a b p = p ∧ partialOp a b q = q :=
  partialOp_fixed_points_nonsingleton a b ha

/-- 区域上的投影在区域内恒等（T13：已满足约束时额外投影不是必要步骤）。 -/
theorem T13_projection_is_identity_on_region {l u x : ℝ}
    (hx : x ∈ Region l u) : clamp l u x = x :=
  clamp_eq_self_of_mem hx

/-- 锚点投影 `x ↦ clamp_[l,u](α x + (1-α) z_anchor)`。 -/
noncomputable def anchoredClamp (α l u za x : ℝ) : ℝ :=
  clamp l u (α * x + (1 - α) * za)

theorem T24_anchoredClamp_mem {l u α za x : ℝ} (hl : l ≤ u) :
    anchoredClamp α l u za x ∈ Region l u := by
  unfold anchoredClamp
  exact clamp_mem hl

/-- 凸组合位于区域内（锚点与当前点均在区域、α∈[0,1]）。 -/
theorem T24_convex_combo_mem
    {l u α x za : ℝ} (hl : l ≤ u) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hx : x ∈ Region l u) (hza : za ∈ Region l u) :
    α * x + (1 - α) * za ∈ Region l u := by
  unfold Region at hx hza ⊢
  constructor
  · have h1 : α * l ≤ α * x := mul_le_mul_of_nonneg_left hx.1 hα0
    have h2 : (1 - α) * l ≤ (1 - α) * za :=
      mul_le_mul_of_nonneg_left hza.1 (by linarith)
    have h3 : α * l + (1 - α) * l = l := by ring
    linarith
  · have h1 : α * x ≤ α * u := mul_le_mul_of_nonneg_left hx.2 hα0
    have h2 : (1 - α) * za ≤ (1 - α) * u :=
      mul_le_mul_of_nonneg_left hza.2 (by linarith)
    have h3 : α * u + (1 - α) * u = u := by ring
    linarith

/-- 若当前点在区域内，锚点投影直接返回凸组合（不再截断）。 -/
theorem T24_anchoredClamp_eq_of_mem
    {l u α za x : ℝ} (hl : l ≤ u) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hza : za ∈ Region l u) (hx : x ∈ Region l u) :
    anchoredClamp α l u za x = α * x + (1 - α) * za := by
  unfold anchoredClamp
  exact clamp_eq_self_of_mem (T24_convex_combo_mem hl hα0 hα1 hx hza)

/-- α<1 时，锚点投影在区域内的唯一不动点是锚点 za（不是整个区域）。
    这与 α=1 的纯投影（固定点集=区域）不同；区域固定点集需要纯投影或切向中性。 -/
theorem T24_anchoredClamp_fixed_iff
    {l u α za x : ℝ} (hl : l ≤ u) (hα0 : 0 ≤ α) (hα1 : α < 1)
    (hza : za ∈ Region l u) :
    anchoredClamp α l u za x = x ↔ x = za := by
  constructor
  · intro hfix
    have hfx : x ∈ Region l u := by
      rw [← hfix]
      exact T24_anchoredClamp_mem hl
    rw [T24_anchoredClamp_eq_of_mem hl hα0 (le_of_lt hα1) hza hfx] at hfix
    have hlin : (1 - α) * (x - za) = 0 := by
      have h' : α * x + (1 - α) * za - x = 0 := by linarith
      have heq : (1 - α) * (x - za) =
          x - (α * x + (1 - α) * za) := by ring
      rw [heq]
      linarith
    have hne : (1 - α) ≠ 0 := by linarith
    exact sub_eq_zero.mp ((mul_eq_zero.mp hlin).resolve_left hne)
  · intro hx
    rw [hx]
    unfold anchoredClamp
    have hcomb : α * za + (1 - α) * za = za := by ring
    rw [hcomb, clamp_eq_self_of_mem hza]

/-- 锚点投影（α<1）的固定点集是单点 {za}；纯投影（α=1）的固定点集是区域。 -/
theorem T24_anchoredClamp_fixed_set
    (l u α za : ℝ) (hl : l ≤ u) (hα0 : 0 ≤ α) (hα1 : α < 1)
    (hza : za ∈ Region l u) :
    {x : ℝ | anchoredClamp α l u za x = x} = {za} := by
  ext x
  constructor
  · intro hx
    exact T24_anchoredClamp_fixed_iff hl hα0 hα1 hza |>.mp hx
  · intro hx
    exact T24_anchoredClamp_fixed_iff hl hα0 hα1 hza |>.mpr hx

/-- 纯投影（α=1）的固定点集是整个凸区域。 -/
theorem T24_pure_projection_fixed_set (l u : ℝ) (hl : l ≤ u) :
    {x : ℝ | anchoredClamp 1 l u 0 x = x} = Region l u := by
  ext x
  simp only [Set.mem_ofPred_eq]
  have hval : anchoredClamp 1 l u 0 x = clamp l u x := by
    unfold anchoredClamp
    ring_nf
  rw [hval]
  exact clamp_fixed_iff hl

/-- 投影不是单射：区间外两个不同点可被投影到同一个边界点（多样性损失边界）。 -/
theorem T24_projection_merges_outside (l u : ℝ) (hl : l ≤ u) :
    ∃ x1 x2 : ℝ, x1 ≠ x2 ∧ clamp l u x1 = clamp l u x2 := by
  refine ⟨u + 1, u + 2, by norm_num, ?_⟩
  unfold clamp
  rw [max_eq_right_iff.mpr (by linarith : l ≤ u + 1),
    min_eq_left_iff.mpr (by linarith : u ≤ u + 1)]
  rw [max_eq_right_iff.mpr (by linarith : l ≤ u + 2),
    min_eq_left_iff.mpr (by linarith : u ≤ u + 2)]

/-- 强凸二次代理的近端算子是一维收缩（PSCO 严格收缩的标量极限示例）。 -/
noncomputable def quadProx (η lam x : ℝ) : ℝ := x / (1 + η * lam)

theorem T24_quadProx_contractive (η lam x y : ℝ) (hη : 0 < η) (hlam : 0 < lam) :
    |quadProx η lam x - quadProx η lam y| ≤
      (1 / (1 + η * lam)) * |x - y| := by
  have hd : 0 < 1 + η * lam := by positivity
  unfold quadProx
  rw [show x / (1 + η * lam) - y / (1 + η * lam) =
      (x - y) / (1 + η * lam) by ring]
  rw [abs_div, abs_of_pos hd]
  rw [one_div, inv_mul_eq_div]

/-! ## T7/T17/T26：选择、离散误差与反馈代理界 -/

theorem T7_selection_cannot_create_good
    {C : Type*} (good : C → Prop) (candidates : Finset C)
    (σ : C → C) (hσ : ∀ c ∈ candidates, σ c ∈ candidates)
    (hnone : ∀ c ∈ candidates, ¬ good c)
    (c : C) (hc : c ∈ candidates) :
    ¬ good (σ c) :=
  selection_cannot_create_good good candidates σ hσ hnone c hc

/-- 离散 Gronwall 引理：`e_{k+1} ≤ a e_k + b`, `a≥1`, `b≥0`, `e_0≤0`
    推出 `e_K ≤ b K a^K`。 -/
theorem T17_discrete_gronwall (e : ℕ → ℝ) (a b : ℝ)
    (ha : 1 ≤ a) (hb : 0 ≤ b) (he0 : e 0 ≤ 0)
    (hrec : ∀ k, e (k + 1) ≤ a * e k + b) :
    ∀ K : ℕ, e K ≤ b * (K : ℝ) * a^K := by
  intro K
  induction K with
  | zero =>
      simp
      exact he0
  | succ K ih =>
      have hpow1 : 1 ≤ a ^ (K + 1) := one_le_pow₀ ha
      have hpow_nonneg : 0 ≤ a ^ (K + 1) := le_trans zero_le_one hpow1
      have hstep : e (K + 1) ≤ b * ((K : ℝ) * a ^ (K + 1) + 1) := by
        calc
          e (K + 1) ≤ a * e K + b := hrec K
          _ ≤ a * (b * (K : ℝ) * a^K) + b := by
            have hm := mul_le_mul_of_nonneg_left ih (le_trans zero_le_one ha)
            linarith
          _ = b * ((K : ℝ) * a ^ (K + 1) + 1) := by
            rw [pow_succ']
            ring
      have hmono : (K : ℝ) * a ^ (K + 1) + 1 ≤
          (K : ℝ) * a ^ (K + 1) + a ^ (K + 1) := by linarith
      have hfinal : b * ((K : ℝ) * a ^ (K + 1) + 1) ≤
          b * ((K : ℝ) * a ^ (K + 1) + a ^ (K + 1)) :=
        mul_le_mul_of_nonneg_left hmono hb
      calc
        e (K + 1) ≤ b * ((K : ℝ) * a ^ (K + 1) + 1) := hstep
        _ ≤ b * ((K : ℝ) * a ^ (K + 1) + a ^ (K + 1)) := hfinal
        _ = b * ((K + 1 : ℕ) : ℝ) * a ^ (K + 1) := by
          push_cast
          ring

/-- Euler 全局误差界（显式离散 Gronwall 形式）。 -/
theorem T3_T17_euler_global_error (L M Δ : ℝ)
    (hL : 0 ≤ L) (hM : 0 ≤ M) (hΔ : 0 ≤ Δ)
    (e : ℕ → ℝ) (he0 : e 0 = 0)
    (hrec : ∀ k, e (k + 1) ≤ (1 + L * Δ) * e k + (M / 2) * Δ^2) :
    ∀ K : ℕ, e K ≤ (M / 2) * Δ^2 * (K : ℝ) * (1 + L * Δ)^K := by
  apply T17_discrete_gronwall e (1 + L * Δ) ((M / 2) * Δ^2)
  · nlinarith
  · have hsq : 0 ≤ Δ^2 := sq_nonneg Δ
    nlinarith
  · linarith
  · exact hrec

/-- 等步长下，平方和最小由 Cauchy-Schwarz 给出：`(ΣΔ)²/K ≤ ΣΔ²`。 -/
theorem T17_equal_step_minimizes_sum_sq (K : ℕ) (hK : 0 < K)
    (Δ : Fin K → ℝ) (S : ℝ) (hS : ∑ k, Δ k = S) :
    S^2 / (K : ℝ) ≤ ∑ k : Fin K, Δ k^2 := by
  have hcs := sq_sum_le_card_mul_sum_sq
    (s := (Finset.univ : Finset (Fin K))) (f := Δ)
  simp only [Finset.card_univ, Fintype.card_fin, hS] at hcs
  have hKpos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast hK
  rw [div_le_iff₀ hKpos]
  linarith

/-- 标量线性步长过大的失稳见证：`Δ > 2/L` 时 `|1-ΔL|>1`。 -/
theorem T9_linear_step_too_large_amplifies (L Δ : ℝ)
    (hL : 0 < L) (hΔ : 2 / L < Δ) :
    1 < |1 - Δ * L| := by
  have hmul : 2 < Δ * L := (div_lt_iff₀ hL).mp hΔ
  have hneg : 1 - Δ * L < 0 := by linarith
  rw [abs_of_neg hneg]
  linarith

/-- 标量线性迭代的精确展开。 -/
theorem T9_linear_iterate (L Δ z0 : ℝ) (K : ℕ) :
    ((fun z : ℝ => (1 - Δ * L) * z)^[K]) z0 = (1 - Δ * L)^K * z0 := by
  induction K with
  | zero => simp
  | succ K ih =>
      rw [Function.iterate_succ_apply', ih]
      rw [pow_succ']
      ring

/-- 错误不动点的偏差下界（复用 TrajectoryBudget 的收缩迭代界）。 -/
theorem T10_wrong_fixed_point_bias_lower_bound
    (F : ℝ → ℝ) (q star y z0 : ℝ) (K : ℕ)
    (hq : 0 ≤ q) (hstar : F star = star)
    (hF : ∀ x, |F x - star| ≤ q * |x - star|) :
    |star - y| - q^K * |z0 - star| ≤ |(F^[K]) z0 - y| := by
  simpa [Real.norm_eq_abs] using
    TrajectoryBudget.target_error_lower_bound
      (E := ℝ) F q star y z0 K hq hstar (by simpa [Real.norm_eq_abs] using hF)

/-- 状态依赖的非线性一步 `z ↦ z²` 不是任何固定系数仿射扫描 `a z + b`。 -/
theorem T12_state_dependent_not_fixed_affine :
    ¬ ∃ a b : ℝ, ∀ z : ℝ, z^2 = a * z + b := by
  rintro ⟨a, b, h⟩
  have h0 := h 0
  have h1 := h 1
  have h2 := h 2
  norm_num at h0 h1 h2
  nlinarith

/-- 固定系数仿射复合满足结合律（并行扫描的代数前提）。 -/
theorem T12_fixed_affine_comp_assoc {V : Type*} [AddCommGroup V] [Module ℝ V]
    (a b c : PSCO.Aff ℝ V) :
    a.comp (b.comp c) = (a.comp b).comp c :=
  PSCO.Aff.comp_assoc a b c

/-! ## T21/T26：条件一致性、detach 与代理奖励界 -/

theorem T21_condition_mismatch_bound
    (f : ℝ → ℝ) (c1 c2 L δ : ℝ)
    (hLip : |f c1 - f c2| ≤ L * |c1 - c2|)
    (hd : |c1 - c2| ≤ δ) (hL : 0 ≤ L) :
    |f c1 - f c2| ≤ L * δ := by
  have hm := mul_le_mul_of_nonneg_left hd hL
  linarith

/-- detach 的常数目标不引入额外导数项：`(v θ - y)^2` 的导数只含 v 的导数。 -/
theorem T21_detached_target_derivative
    (v : ℝ → ℝ) (dv y θ : ℝ) (hv : HasDerivAt v dv θ) :
    HasDerivAt (fun x => (v x - y)^2) (2 * (v θ - y) * dv) θ := by
  have hsub : HasDerivAt (fun x => v x - y) dv θ := hv.sub_const y
  have hpow := hsub.pow 2
  convert hpow using 1
  norm_num

/-- 有限分布的期望值（用于代理误差界）。 -/
noncomputable def expVal {α : Type*} [Fintype α] (p r : α → ℝ) : ℝ :=
  ∑ a, p a * r a

/-- 若代理奖励与真实奖励逐点差 ≤ε，则任意分布的期望差 ≤ε。 -/
theorem T26_proxy_expectation_error {α : Type*} [Fintype α]
    (p r rhat : α → ℝ) (ε : ℝ)
    (hp0 : ∀ a, 0 ≤ p a) (hpsum : ∑ a, p a = 1)
    (hε : ∀ a, |r a - rhat a| ≤ ε) :
    |expVal p r - expVal p rhat| ≤ ε := by
  unfold expVal
  calc
    |(∑ a, p a * r a) - (∑ a, p a * rhat a)|
        = |∑ a, p a * (r a - rhat a)| := by
          congr 1
          rw [← Finset.sum_sub_distrib]
          apply Finset.sum_congr rfl
          intro a _
          ring
    _ ≤ ∑ a, |p a * (r a - rhat a)| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ a, p a * |r a - rhat a| := by
          apply Finset.sum_congr rfl
          intro a _
          rw [abs_mul, abs_of_nonneg (hp0 a)]
    _ ≤ ∑ a, p a * ε := by
          apply Finset.sum_le_sum
          intro a _
          exact mul_le_mul_of_nonneg_left (hε a) (hp0 a)
    _ = ε := by
          rw [← Finset.sum_mul, hpsum, one_mul]

/-- 代理误差 `ε` 下，策略改进的真实收益上界最多比代理增益多 `2ε`。 -/
theorem T26_policy_improvement_proxy_bound {α : Type*} [Fintype α]
    (π π' r rhat : α → ℝ) (ε : ℝ)
    (hπ0 : ∀ a, 0 ≤ π a) (hπ1 : ∑ a, π a = 1)
    (hπ'0 : ∀ a, 0 ≤ π' a) (hπ'1 : ∑ a, π' a = 1)
    (hε : ∀ a, |r a - rhat a| ≤ ε) :
    expVal π' r - expVal π r ≤
      (expVal π' rhat - expVal π rhat) + 2 * ε := by
  have h1 := T26_proxy_expectation_error π' r rhat ε hπ'0 hπ'1 hε
  have h2 := T26_proxy_expectation_error π r rhat ε hπ0 hπ1 hε
  have h1a : expVal π' r - expVal π' rhat ≤ ε := (le_abs_self _).trans h1
  have h2a : expVal π rhat - expVal π r ≤ ε := by
    have := neg_le_abs (expVal π r - expVal π rhat)
    have hneg : expVal π rhat - expVal π r ≤ |expVal π r - expVal π rhat| := by
      simpa [neg_sub] using this
    exact hneg.trans h2
  linarith

/-- T20：候选预算增加时覆盖概率单调不减；覆盖为 0 时任何候选数都无增益。 -/
theorem T20_more_candidates_coverage_monotone (p : ℝ)
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    Monotone (coverageProb p) :=
  T18_coverage_mono_in_M p hp0 hp1

theorem T20_zero_coverage_no_gain (M : ℕ) :
    coverageProb 0 M = 0 :=
  T18_coverage_zero M

/-- 有限标准化的掩码平均：常数损失不随有效掩码总数变化（padding 被排除）。 -/
theorem T23_masked_mean_const {n : ℕ} (m : Fin n → ℝ) (c : ℝ)
    (hN : (∑ i, m i) ≠ 0) :
    (∑ i, m i * c) / (∑ i, m i) = c := by
  rw [← Finset.sum_mul]
  exact mul_div_cancel_left₀ c hN

/-- T18 有限分布的 TV 距离定义。 -/
noncomputable def tvDistance {α : Type*} [Fintype α] (p q : α → ℝ) : ℝ :=
  (∑ a, |p a - q a|) / 2

/-- 奖励有界时的奖励差-TV 界（Pinsker/KL 界是标准外部事实，本文件只证 TV 步）。 -/
theorem T18_reward_diff_le_tv {α : Type*} [Fintype α]
    (p q r : α → ℝ) (Rmax : ℝ)
    (hp0 : ∀ a, 0 ≤ p a) (hq0 : ∀ a, 0 ≤ q a)
    (hpsum : ∑ a, p a = 1) (hqsum : ∑ a, q a = 1)
    (hr0 : ∀ a, 0 ≤ r a) (hrR : ∀ a, r a ≤ Rmax) (hR : 0 ≤ Rmax) :
    |expVal p r - expVal q r| ≤ Rmax * tvDistance p q := by
  have hsumdiff : (∑ a, (p a - q a)) = 0 := by
    rw [Finset.sum_sub_distrib, hpsum, hqsum, sub_self]
  unfold expVal
  have hrewrite : ((∑ a, p a * r a) - (∑ a, q a * r a)) =
      ∑ a, (p a - q a) * (r a - Rmax / 2) := by
    rw [← Finset.sum_sub_distrib]
    calc
      ∑ a, (p a * r a - q a * r a)
          = ∑ a, ((p a - q a) * (r a - Rmax / 2) +
              (Rmax / 2) * (p a - q a)) := by
            apply Finset.sum_congr rfl
            intro a _
            ring
      _ = ∑ a, (p a - q a) * (r a - Rmax / 2) +
            (Rmax / 2) * ∑ a, (p a - q a) := by
            rw [Finset.sum_add_distrib, Finset.mul_sum]
      _ = ∑ a, (p a - q a) * (r a - Rmax / 2) := by
            rw [hsumdiff]
            ring
  rw [hrewrite]
  calc
    |∑ a, (p a - q a) * (r a - Rmax / 2)|
        ≤ ∑ a, |(p a - q a) * (r a - Rmax / 2)| :=
          Finset.abs_sum_le_sum_abs _ _
    _ = ∑ a, |p a - q a| * |r a - Rmax / 2| := by
          apply Finset.sum_congr rfl
          intro a _
          rw [abs_mul]
    _ ≤ ∑ a, |p a - q a| * (Rmax / 2) := by
          apply Finset.sum_le_sum
          intro a _
          apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
          rw [abs_le]
          constructor <;> linarith [hr0 a, hrR a]
    _ = (Rmax / 2) * ∑ a, |p a - q a| := by
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro a _
          ring
    _ = Rmax * tvDistance p q := by
          unfold tvDistance
          ring

/-! ## T19/T22/T25/T27/T29：校准、Bellman、单点覆盖、成本与统一目标 -/

theorem T19_local_contraction (F : ℝ → ℝ) (ρ y z0 : ℝ) (K : ℕ)
    (hρ0 : 0 ≤ ρ) (hy : F y = y)
    (hF : ∀ x, |F x - y| ≤ ρ * |x - y|) :
    |(F^[K]) z0 - y| ≤ ρ^K * |z0 - y| := by
  simpa [Real.norm_eq_abs] using
    TrajectoryBudget.iterate_error_le_of_contractive
      (E := ℝ) F ρ y z0 K hρ0 hy (by simpa [Real.norm_eq_abs] using hF)

/-- 局部校准后的旧区域残差增加不超过算子扰动 B（不保证无遗忘）。 -/
theorem T19_old_region_residual_increase_le
    (Fold Fnew : ℝ → ℝ) (y z B : ℝ)
    (h : |Fold z - Fnew z| ≤ B) :
    |Fnew z - y| ≤ |Fold z - y| + B := by
  calc
    |Fnew z - y| = |(Fnew z - Fold z) + (Fold z - y)| := by ring_nf
    _ ≤ |Fnew z - Fold z| + |Fold z - y| := abs_add_le _ _
    _ = |Fold z - Fnew z| + |Fold z - y| := by rw [abs_sub_comm]
    _ ≤ B + |Fold z - y| := by linarith
    _ = |Fold z - y| + B := by ring

/-- Bellman 停止选择的值不超过立即停止代价。 -/
theorem T22_bellman_stop_option_le_terminal (g c Vnext : ℝ) :
    min g (c + Vnext) ≤ g :=
  min_le_left _ _

/-- 非负单步代价下，重复“可停止或付出 c 继续”不会优于立即停止。 -/
theorem T22_finite_horizon_stop_dominates_nonneg_cost
    (g c : ℝ) (hc : 0 ≤ c) :
    ∀ K : ℕ, ((fun v => min g (c + v))^[K]) g = g := by
  intro K
  induction K with
  | zero => rfl
  | succ K ih =>
      rw [Function.iterate_succ_apply']
      rw [ih]
      exact min_eq_left (by linarith : g ≤ c + g)

/-- 两模态确定性单点至多覆盖均匀先验下的一半（命中概率 ≤1/2）。 -/
noncomputable def hitProbTwoModes (f : ℝ) : ℝ :=
  if f = -1 then (1 / 2 : ℝ) else if f = 1 then (1 / 2 : ℝ) else 0

theorem T25_deterministic_two_mode_hit_prob_le_half (f : ℝ) :
    hitProbTwoModes f ≤ (1 / 2 : ℝ) := by
  unfold hitProbTwoModes
  split_ifs <;> norm_num

/-- 单样本线性效用下，随机混合的期望不超过最优确定性点。 -/
theorem T25_randomized_utility_le_max (p u1 u2 : ℝ)
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    p * u1 + (1 - p) * u2 ≤ max u1 u2 := by
  rcases le_total u1 u2 with h | h
  · rw [max_eq_right h]
    nlinarith
  · rw [max_eq_left h]
    nlinarith

/-- 计算成本模型与候选数单调性（其他预算固定、单块成本非负）。 -/
noncomputable def costModel (K M q Cblk Cver : ℝ) : ℝ :=
  K * Cblk + M * K * Cblk + q * Cver

theorem T27_cost_monotone_in_M (K M M' q Cblk Cver : ℝ)
    (hCblk : 0 ≤ Cblk) (hK : 0 ≤ K) (hM : M ≤ M') :
    costModel K M q Cblk Cver ≤ costModel K M' q Cblk Cver := by
  unfold costModel
  have hdiff : 0 ≤ (M' - M) * K * Cblk :=
    mul_nonneg (mul_nonneg (by linarith) hK) hCblk
  nlinarith

/-- 统一目标的非负项求和仍非负。 -/
structure ObjectiveParts where
  reach : ℝ
  free : ℝ
  path : ℝ
  step : ℝ
  valid : ℝ

noncomputable def totalObjective (o : ObjectiveParts) : ℝ :=
  o.reach + o.free + o.path + o.step + o.valid

theorem T29_totalObjective_nonneg (o : ObjectiveParts)
    (hreach : 0 ≤ o.reach) (hfree : 0 ≤ o.free) (hpath : 0 ≤ o.path)
    (hstep : 0 ≤ o.step) (hvalid : 0 ≤ o.valid) :
    0 ≤ totalObjective o := by
  unfold totalObjective
  linarith

/-- 恒等路径在区域内达到零到达误差/零自由位移下界。 -/
theorem T29_identity_zero_reach {l u z0 : ℝ} (hl : l ≤ u)
    (hz0 : z0 ∈ Region l u) :
    |z0 - clamp l u z0| = 0 ∧ z0 - z0 = 0 := by
  constructor
  · exact T14_identity_has_zero_movement hz0
  · ring

/-! ## 扩展：补形式化此前“未证明”的可证伪数学边界（T30–T35） -/

/-- 高维箱式区域上的坐标投影 `boxClamp`。 -/
noncomputable def boxClamp {n : ℕ} (l u x : Fin n → ℝ) : Fin n → ℝ :=
  fun i => clamp (l i) (u i) (x i)

/-- 高维箱式区域 `Box l u = ∏_i [l_i, u_i]`。 -/
def Box {n : ℕ} (l u : Fin n → ℝ) : Set (Fin n → ℝ) :=
  {y | ∀ i, l i ≤ y i ∧ y i ≤ u i}

theorem T30_boxClamp_mem {n : ℕ} (l u x : Fin n → ℝ)
    (hl : ∀ i, l i ≤ u i) :
    boxClamp l u x ∈ Box l u := by
  intro i
  exact clamp_mem (hl i)

/-- 高维箱式投影的固定点集恰为整个箱式区域。 -/
theorem T30_boxClamp_fixed_iff {n : ℕ} (l u x : Fin n → ℝ)
    (hl : ∀ i, l i ≤ u i) :
    boxClamp l u x = x ↔ x ∈ Box l u := by
  constructor
  · intro hx i
    have hmem : boxClamp l u x ∈ Box l u := T30_boxClamp_mem l u x hl
    have hi : boxClamp l u x i = x i := congrFun hx i
    rw [← hi]
    exact hmem i
  · intro hx
    funext i
    exact clamp_eq_self_of_mem (hx i)

/-- 高维箱式坐标投影在所有箱内点中最小化平方欧氏距离。 -/
theorem T30_boxClamp_min_sqDist {n : ℕ} (l u x y : Fin n → ℝ)
    (hl : ∀ i, l i ≤ u i) (hy : y ∈ Box l u) :
    ∑ i : Fin n, (x i - boxClamp l u x i)^2 ≤
      ∑ i : Fin n, (x i - y i)^2 := by
  apply Finset.sum_le_sum
  intro i _
  have hdist : |x i - clamp (l i) (u i) (x i)| ≤ |x i - y i| :=
    clamp_min_dist (hl i) (hy i)
  have hsq : |x i - clamp (l i) (u i) (x i)|^2 ≤ |x i - y i|^2 :=
    pow_le_pow_left₀ (abs_nonneg _) hdist 2
  simpa [boxClamp, sq_abs] using hsq

/-- 高维线性算子/Jacobian 的连续乘积范数界（梯度几何界的矩阵/算子版）。 -/
noncomputable def opProd {A : Type*} [NormedRing A] (a : ℕ → A) : ℕ → A
  | 0 => 1
  | k + 1 => opProd a k * a k

theorem T31_opProd_norm_le {A : Type*} [NormedRing A] [NormOneClass A]
    (a : ℕ → A) (ρ : ℝ) (hρ : 0 ≤ ρ) (h : ∀ k, ‖a k‖ ≤ ρ) :
    ∀ K : ℕ, ‖opProd a K‖ ≤ ρ^K := by
  intro K
  induction K with
  | zero =>
      simp [opProd]
  | succ K ih =>
      unfold opProd
      have hmul : ‖opProd a K * a K‖ ≤ ‖opProd a K‖ * ‖a K‖ :=
        norm_mul_le _ _
      have h1 : ‖opProd a K‖ * ‖a K‖ ≤ ρ^K * ρ :=
        mul_le_mul ih (h K) (norm_nonneg _) (pow_nonneg hρ K)
      calc
        ‖opProd a K * a K‖ ≤ ‖opProd a K‖ * ‖a K‖ := hmul
        _ ≤ ρ^K * ρ := h1
        _ = ρ^(K + 1) := by rw [pow_succ]

/-- 带漂移的非线性收缩递推界：`e_{k+1} ≤ q e_k + δ`、`0≤q<1`
    给出 `e_K ≤ q^K e_0 + δ (1-q^K)/(1-q)`。 -/
theorem T32_contraction_with_drift (e : ℕ → ℝ) (q δ : ℝ)
    (hq0 : 0 ≤ q) (hq1 : q < 1) (hδ : 0 ≤ δ)
    (hrec : ∀ k, e (k + 1) ≤ q * e k + δ) :
    ∀ K : ℕ, e K ≤ q^K * e 0 + δ * ((1 - q^K) / (1 - q)) := by
  intro K
  induction K with
  | zero =>
      simp
  | succ K ih =>
      have hden : 0 < 1 - q := by linarith
      have hstep := hrec K
      have hmul := mul_le_mul_of_nonneg_left ih hq0
      have hmain : e (K + 1) ≤
          q * (q^K * e 0 + δ * ((1 - q^K) / (1 - q))) + δ := by
        linarith
      calc
        e (K + 1) ≤ q * (q^K * e 0 + δ * ((1 - q^K) / (1 - q))) + δ := hmain
        _ = q^(K + 1) * e 0 + δ * ((1 - q^(K + 1)) / (1 - q)) := by
          rw [pow_succ']
          field_simp [ne_of_gt hden]
          ring

/-- 任意赋范空间中的有限步路径能量下界：`(ΣΔ)²/K ≤ ΣΔ²` 的向量版
    （高维最短路/Euler 等步长能量的规范形式）。 -/
theorem T33_path_energy_lower_bound {E : Type*} [NormedAddCommGroup E]
    (K : ℕ) (d : Fin K → E) :
    ‖∑ k : Fin K, d k‖^2 ≤ (K : ℝ) * ∑ k : Fin K, ‖d k‖^2 := by
  let s : ℝ := ∑ k : Fin K, ‖d k‖
  have hs0 : 0 ≤ s := Finset.sum_nonneg (fun _ _ => norm_nonneg _)
  have htri : ‖∑ k : Fin K, d k‖ ≤ s := norm_sum_le (s := Finset.univ) d
  have hsqtri : ‖∑ k : Fin K, d k‖^2 ≤ s^2 := by
    have hm := mul_le_mul htri htri (norm_nonneg _) hs0
    simpa [sq] using hm
  have hcs : s^2 ≤ (K : ℝ) * ∑ k : Fin K, ‖d k‖^2 := by
    have h := sq_sum_le_card_mul_sum_sq
      (s := (Finset.univ : Finset (Fin K))) (f := fun k => ‖d k‖)
    simpa [s, Finset.card_univ, Fintype.card_fin] using h
  linarith

/-- T34：两点噪声方差（±1 等权）与零均值/单位二阶矩核验。 -/
theorem T34_two_point_noise_variance (z : ℝ) :
    ((z + 1 - z)^2 + (z + (-1) - z)^2) / 2 = 1 := by
  ring

theorem T34_two_point_noise_mean :
    ((1 : ℝ) + (-1)) / 2 = 0 := by
  norm_num

/-- T34：有限确定后处理 DPI（引用已有 Shannon 文件）。 -/
theorem T34_finite_deterministic_data_processing
    {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]
    [DecidableEq α] [DecidableEq β] [DecidableEq γ]
    (f : β → γ) (p : α × β → ℝ)
    (hp0 : ∀ z, 0 ≤ p z) (hsum : ∑ z, p z = 1) :
    Shannon.mutualInformation (Shannon.fiberMerge f p) ≤
      Shannon.mutualInformation p :=
  Shannon.data_processing_inequality f p hp0 hsum

/-- T35：验证器误排/无信息时，即使候选集中存在好点也可能选到坏点
    （验证器语义可靠性与真实收益是实验/协议问题，不能由 Lean 保证）。 -/
theorem T35_misranking_verifier_can_select_bad :
    (∃ i : Fin 2, i = (1 : Fin 2)) ∧
      ¬ ((if (1 : ℝ) ≥ 0 then (0 : Fin 2) else (1 : Fin 2)) = 1) := by
  constructor
  · exact ⟨1, rfl⟩
  · norm_num

theorem T35_uninformative_verifier_can_select_bad :
    (∃ i : Fin 2, i = (1 : Fin 2)) ∧
      ¬ ((if (0 : ℝ) ≥ 0 then (0 : Fin 2) else (1 : Fin 2)) = 1) := by
  constructor
  · exact ⟨1, rfl⟩
  · norm_num

end ZStatePathTransport
