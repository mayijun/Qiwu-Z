/-
§4.1.13 “system 0/1/2 = z 空间轨迹精度”的可形式化内核（DEV，未实现）。

本文件只处理单个样本上的确定性轨迹，不依赖 batch、队列、M̄ 或跨样本统计：

1. **深度轴**：若每步相对不动点 star 的误差满足
       ‖F x - star‖ ≤ q ‖x - star‖,  0 ≤ q < 1,
   则 K 步后误差 ≤ q^K ‖z₀ - star‖（`iterate_error_le_of_contractive`）。
   这是迭代截断误差，不是“几何更正确”。

2. **目标偏差轴**：对带常数加性偏差 δ 的标量仿射映射
       F x = q x + δ,  |q| < 1,
   有精确迭代展开与极限 δ/(1-q)（`affine_iterate_eq_sum`、
   `affine_iterate_tendsTo_bias`）。δ ≠ 0 时 K→∞ 仍不到达期望端点 0
   （`affine_limit_ne_zero_of_bias`）。因此增加步数不能消除每步目标/模型偏差。

3. **度量轴**：在二维坐标 witness 上，各向异性二次权重可以在欧氏能量相同的
   两个方向间严格重排路径代价（`metricCost_basis`、
   `metricCost_lt_of_weight_lt`）；而常数权重 c > 0 只是把代价乘 √c，
   不改变任何两条路径的排序（`metricCost_const_weight`、
   `metricCost_const_weight_le_iff`）。

4. **选择轴**：选择只能返回候选集中的元素；若候选集中没有 good 元素，
   任何选择规则都不能产生 good 输出（`selection_cannot_create_good`）。
   分支/验证器不是单条轨迹上的度量或迭代深度。

不证明：真实 neural 映射的全局 Lipschitz 常数、SGD/训练收敛、语义正确性、
流形曲率、测地线存在唯一性、验证器可靠性、best-of-N 的实际收益、
GPU 速度或任何 system 层级的有效性。这里的 q、δ、权重和 good 都是显式前提，
不是从当前 ckpt 估计出的事实。
-/

import Mathlib
import LeanMath.Reasoning.LoopedZReasoner
import LeanMath.Decoder.FiberTolerance

set_option linter.unusedSectionVars false

open scoped BigOperators

open Filter MeasureTheory

namespace TrajectoryBudget

/-! ## 1. 深度轴：收缩迭代的截断误差 -/

section Depth

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- 单步收缩误差界推出 K 步误差界。`star` 必须是 F 的不动点；
    `hF` 是对所有 x 的全局前提，实际网络通常只能在局部区域验证。 -/
theorem iterate_error_le_of_contractive
    (F : E → E) (q : ℝ) (star z0 : E) (K : ℕ)
    (hq : 0 ≤ q) (hstar : F star = star)
    (hF : ∀ x, ‖F x - star‖ ≤ q * ‖x - star‖) :
    ‖F^[K] z0 - star‖ ≤ q^K * ‖z0 - star‖ := by
  induction K with
  | zero => simp
  | succ K ih =>
      rw [Function.iterate_succ_apply']
      calc
        ‖F (F^[K] z0) - star‖ = ‖F (F^[K] z0) - F star‖ := by rw [hstar]
        _ ≤ q * ‖F^[K] z0 - star‖ := by
          simpa [hstar] using hF (F^[K] z0)
        _ ≤ q * (q^K * ‖z0 - star‖) := mul_le_mul_of_nonneg_left ih hq
        _ = q^(K + 1) * ‖z0 - star‖ := by ring

/-- 若迭代被吸引到 star，而期望端点 y ≠ star，则对 y 的误差有不可由步数消除的
    几何下界：`‖z_K-y‖ ≥ ‖star-y‖ - q^K‖z0-star‖`。
    当 q^K e0 足够小时，残差接近 `‖star-y‖`，而不是 0。 -/
theorem target_error_lower_bound
    (F : E → E) (q : ℝ) (star y z0 : E) (K : ℕ)
    (hq : 0 ≤ q) (hstar : F star = star)
    (hF : ∀ x, ‖F x - star‖ ≤ q * ‖x - star‖) :
    ‖star - y‖ - q^K * ‖z0 - star‖ ≤ ‖F^[K] z0 - y‖ := by
  have hit := iterate_error_le_of_contractive F q star z0 K hq hstar hF
  have htri : ‖star - y‖ ≤ ‖star - F^[K] z0‖ + ‖F^[K] z0 - y‖ := by
    calc
      ‖star - y‖ = ‖(star - F^[K] z0) + (F^[K] z0 - y)‖ := by abel_nf
      _ ≤ ‖star - F^[K] z0‖ + ‖F^[K] z0 - y‖ := norm_add_le _ _
  have hrev : ‖star - F^[K] z0‖ = ‖F^[K] z0 - star‖ := by
    rw [← norm_neg (star - F^[K] z0)]
    congr 1
    abel
  linarith

/-- 带逐步加性扰动的轨迹递推。`F k` 可以随深度步变化；
    这里只定义轨迹，不假设共同不动点。 -/
def trajectory (F : ℕ → E → E) (z0 : E) : ℕ → E
  | 0 => z0
  | k + 1 => F k (trajectory F z0 k)

/-- 误差递推的上界序列：`b_{k+1} = q b_k + δ_k`。 -/
def errorRec (q : ℝ) (δ : ℕ → ℝ) (e0 : ℝ) : ℕ → ℝ
  | 0 => e0
  | k + 1 => q * errorRec q δ e0 k + δ k

/-- 逐步扰动下，实际误差始终不超过误差递推序列。
    该形式不给出封闭的 q^(K-1-i) 求和，也不要求 δ 随步数衰减。 -/
theorem trajectory_error_le_errorRec
    (F : ℕ → E → E) (q : ℝ) (δ : ℕ → ℝ) (star z0 : E)
    (hq : 0 ≤ q)
    (hF : ∀ k x, ‖F k x - star‖ ≤ q * ‖x - star‖ + δ k) :
    ∀ K, ‖trajectory F z0 K - star‖ ≤ errorRec q δ ‖z0 - star‖ K := by
  intro K
  induction K with
  | zero => exact le_rfl
  | succ K ih =>
      have hδ : 0 ≤ δ K := by
        have h := hF K star
        rw [sub_self, norm_zero, mul_zero] at h
        have hn : 0 ≤ ‖F K star - star‖ := norm_nonneg _
        linarith
      calc
        ‖trajectory F z0 (K + 1) - star‖
            = ‖F K (trajectory F z0 K) - star‖ := rfl
        _ ≤ q * ‖trajectory F z0 K - star‖ + δ K := hF _ _
        _ ≤ q * errorRec q δ ‖z0 - star‖ K + δ K := by
          simpa [add_comm] using
            (add_le_add_left (mul_le_mul_of_nonneg_left ih hq) (δ K))
        _ = errorRec q δ ‖z0 - star‖ (K + 1) := rfl

end Depth

/-! ## 2. 目标偏差轴：常数偏差在 K→∞ 后仍留下非零极限 -/

section Bias

/-- 几何级数的移位恒等式：`1 + q Σ_{i<K} q^i = Σ_{i<K+1} q^i`。 -/
lemma one_add_q_mul_geom_sum (q : ℝ) (K : ℕ) :
    1 + q * (∑ i ∈ Finset.range K, q^i) =
      ∑ i ∈ Finset.range (K + 1), q^i := by
  induction K with
  | zero => norm_num
  | succ K ih =>
      rw [Finset.sum_range_succ, Finset.sum_range_succ]
      rw [mul_add, pow_succ]
      rw [← ih]
      ring

/-- 标量仿射映射的精确 K 步展开。 -/
theorem affine_iterate_eq_sum (q δ x0 : ℝ) (K : ℕ) :
    (fun x : ℝ => q * x + δ)^[K] x0 =
      q^K * x0 + δ * ∑ i ∈ Finset.range K, q^i := by
  induction K with
  | zero => simp
  | succ K ih =>
      rw [Function.iterate_succ_apply', ih]
      have hshift := one_add_q_mul_geom_sum q K
      calc
        q * (q^K * x0 + δ * ∑ i ∈ Finset.range K, q^i) + δ
            = q^(K + 1) * x0 + δ * (1 + q * ∑ i ∈ Finset.range K, q^i) := by
              rw [pow_succ]
              ring
        _ = q^(K + 1) * x0 + δ * (∑ i ∈ Finset.range (K + 1), q^i) := by
              rw [hshift]

/-- 即使 |q|<1，常数偏差 δ 的迭代也收敛到 δ/(1-q)，而不是期望端点 0。 -/
theorem affine_iterate_tendsTo_bias (q δ x0 : ℝ) (hq : |q| < 1) :
    Tendsto (fun K : ℕ => (fun x : ℝ => q * x + δ)^[K] x0)
      atTop (nhds (δ / (1 - q))) := by
  have hq1 : q ≠ 1 := by
    intro h
    rw [h] at hq
    norm_num at hq
  have hden : 1 - q ≠ 0 := by
    intro h
    exact hq1 (by linarith)
  have hpow : Tendsto (fun K : ℕ => q^K) atTop (nhds 0) :=
    LoopedZReasoner.pow_abs_tendsto_zero q hq
  have hterm : Tendsto (fun K : ℕ => q^K * x0) atTop (nhds 0) := by
    simpa using hpow.mul tendsto_const_nhds
  have hsum : Tendsto (fun K : ℕ => ∑ i ∈ Finset.range K, q^i)
      atTop (nhds (1 / (1 - q))) :=
    LoopedZReasoner.geometric_series_limit q hq
  have hδsum : Tendsto (fun K : ℕ => δ * ∑ i ∈ Finset.range K, q^i)
      atTop (nhds (δ / (1 - q))) := by
    convert tendsto_const_nhds.mul hsum using 1
    ring
  have hmain : Tendsto
      (fun K : ℕ => q^K * x0 + δ * ∑ i ∈ Finset.range K, q^i)
      atTop (nhds (δ / (1 - q))) := by
    simpa using hterm.add hδsum
  exact (tendsto_congr (fun K => affine_iterate_eq_sum q δ x0 K)).mpr hmain

/-- 偏差非零时，无限迭代的极限仍偏离期望端点 0。 -/
theorem affine_limit_ne_zero_of_bias (q δ : ℝ)
    (hq : |q| < 1) (hδ : δ ≠ 0) :
    δ / (1 - q) ≠ 0 := by
  have hq1 : q ≠ 1 := by
    intro h
    rw [h] at hq
    norm_num at hq
  exact div_ne_zero hδ (sub_ne_zero.mpr hq1.symm)

end Bias

/-! ## 3. 度量轴：各向异性权重可以重排等欧氏长度的轨迹 -/

section Metric

/-- 二维欧氏能量（未开方；开方后才是长度）。 -/
def energy2 (x : Fin 2 → ℝ) : ℝ := x 0 ^ 2 + x 1 ^ 2

/-- 二维对角度量能量 `xᵀ diag(w) x`。 -/
def weightedEnergy2 (w : Fin 2 → ℝ) (x : Fin 2 → ℝ) : ℝ :=
  ∑ i, w i * x i^2

/-- 路径差分 δ 的欧氏代价。 -/
noncomputable def euclideanCost2 (δ : Fin 2 → ℝ) : ℝ := Real.sqrt (energy2 δ)

/-- 路径差分 δ 的对角度量代价。 -/
noncomputable def metricCost2 (w : Fin 2 → ℝ) (δ : Fin 2 → ℝ) : ℝ :=
  Real.sqrt (weightedEnergy2 w δ)

def basis0 : Fin 2 → ℝ := fun i => if i = 0 then 1 else 0

def basis1 : Fin 2 → ℝ := fun i => if i = 1 then 1 else 0

def weights2 (a b : ℝ) : Fin 2 → ℝ := fun i => if i = 0 then a else b

lemma energy2_basis0 : energy2 basis0 = 1 := by
  norm_num [energy2, basis0]

lemma energy2_basis1 : energy2 basis1 = 1 := by
  norm_num [energy2, basis1]

lemma weightedEnergy2_basis0 (a b : ℝ) :
    weightedEnergy2 (weights2 a b) basis0 = a := by
  norm_num [weightedEnergy2, weights2, basis0, Fin.sum_univ_two]

lemma weightedEnergy2_basis1 (a b : ℝ) :
    weightedEnergy2 (weights2 a b) basis1 = b := by
  norm_num [weightedEnergy2, weights2, basis1, Fin.sum_univ_two]

/-- 两个基方向的欧氏代价都为 1。 -/
theorem euclideanCost2_basis :
    euclideanCost2 basis0 = 1 ∧ euclideanCost2 basis1 = 1 := by
  constructor
  · rw [euclideanCost2, energy2_basis0, Real.sqrt_one]
  · rw [euclideanCost2, energy2_basis1, Real.sqrt_one]

/-- 若第二个方向权重更大，则它在该度量下的代价严格更大；
    但两者欧氏代价相同。度量改变的是排序，不是端点本身。 -/
theorem metricCost_reorders_equal_euclidean (a b : ℝ)
    (ha : 0 ≤ a) (hab : a < b) :
    euclideanCost2 basis0 = euclideanCost2 basis1 ∧
      metricCost2 (weights2 a b) basis0 <
        metricCost2 (weights2 a b) basis1 := by
  have hb : 0 ≤ b := le_trans ha (le_of_lt hab)
  constructor
  · rw [euclideanCost2_basis.1, euclideanCost2_basis.2]
  · unfold metricCost2
    rw [weightedEnergy2_basis0, weightedEnergy2_basis1]
    exact Real.sqrt_lt_sqrt ha hab

/-- 常数权重下，加权能量恰为 c 倍欧氏能量。 -/
theorem weightedEnergy2_const (c : ℝ) (x : Fin 2 → ℝ) :
    weightedEnergy2 (fun _ => c) x = c * energy2 x := by
  unfold weightedEnergy2 energy2
  rw [Fin.sum_univ_two]
  ring

/-- 各向同性度量只是把所有代价乘以 √c。 -/
theorem metricCost2_const (c : ℝ) (hc : 0 ≤ c) (x : Fin 2 → ℝ) :
    metricCost2 (fun _ => c) x = Real.sqrt c * euclideanCost2 x := by
  rw [metricCost2, weightedEnergy2_const, Real.sqrt_mul hc]
  rfl

/-- 正的各向同性缩放不改变代价排序；因此“换了一个度量”只有在
    各向异性/位置依赖（或非半范数结构）时才可能改变路径优劣。 -/
theorem metricCost2_const_le_iff (c : ℝ) (hc : 0 < c) (x y : Fin 2 → ℝ) :
    metricCost2 (fun _ => c) x ≤ metricCost2 (fun _ => c) y ↔
      euclideanCost2 x ≤ euclideanCost2 y := by
  rw [metricCost2_const c (le_of_lt hc) x,
    metricCost2_const c (le_of_lt hc) y]
  exact mul_le_mul_iff_right₀ (Real.sqrt_pos.mpr hc)

/-- 约束可行集为 `{(s,s)}`、目标为 `(1,0)` 时的加权投影目标：
    `a(s-1)² + b s²`。无约束时任何正定度量的最优点都仍是 `(1,0)`；
    正是可行集约束使度量能够改变最优端点。 -/
def constrainedProjectionObjective (a b s : ℝ) : ℝ :=
  a * (s - 1)^2 + b * s^2

/-- 配方：目标 = 常数项 + 以 `a/(a+b)` 为中心的平方项。
    因此 `a+b>0` 时最小点显式为 `a/(a+b)`。 -/
theorem constrainedProjectionObjective_eq_sq (a b s : ℝ) (hab : a + b ≠ 0) :
    constrainedProjectionObjective a b s =
      a * b / (a + b) + (a + b) * (s - a / (a + b))^2 := by
  unfold constrainedProjectionObjective
  field_simp [hab]
  ring

/-- 各向同性 `a=b` 的投影中点是 `1/2`。 -/
theorem constrainedProjection_min_eq_half (a : ℝ) (ha : 0 < a) :
    a / (a + a) = 1 / 2 := by
  have h : a + a ≠ 0 := by linarith
  field_simp [h]
  ring

/-- `a=2,b=1` 时加权投影最小点为 `2/3`，与欧氏 `1/2` 不同。
    这是“约束下度量改变终点”的有限代数 witness，不是实际解码器度量估计。 -/
theorem constrainedProjection_changes_endpoint_witness :
    (2 : ℝ) / (2 + 1) ≠ 1 / 2 := by norm_num

end Metric

/-! ## 4. 读出侧度量：欧氏短路径不保证输出位移小 -/

section ReadoutMetric

variable {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F] [CompleteSpace F]

/-- 固定线性读出 `J` 下，`z` 中的一步 δ 对应输出位移 `J δ`。
    因此若只报告 `‖δ‖`，不同方向的输出代价可以差任意倍；
    拉回度量正是把这个输出代价重新记到 `z` 路径上。 -/
theorem readout_step_norm (J : E →L[ℝ] F) (z δ : E) :
    J (z + δ) - J z = J δ := by
  rw [map_add]
  abel

/-- 沿任意 C¹ 路径，输出端点位移不超过 `L` 乘 z 路径速度积分。
    这复用 §4.1.11 的积分链式估计；`L` 是路径上 `‖J(t)‖` 的上界。
    它是上界，不说明两条路径的精确长度或排序。 -/
theorem readout_endpoint_le_L_times_pathLength
    (Φ : E → F) (J : ℝ → E →L[ℝ] F) (γ v : ℝ → E) (L : ℝ)
    (hcont : ContinuousOn (fun t => Φ (γ t)) (Set.Icc 0 1))
    (hderiv : ∀ t ∈ Set.Ioo (0 : ℝ) 1,
      HasDerivAt (fun s => Φ (γ s)) (J t (v t)) t)
    (hint : IntervalIntegrable (fun t => J t (v t)) volume 0 1)
    (hvNorm : IntervalIntegrable (fun t => ‖v t‖) volume 0 1)
    (hJ : ∀ t ∈ Set.Icc (0 : ℝ) 1, ‖J t‖ ≤ L) :
    ‖Φ (γ 1) - Φ (γ 0)‖ ≤ L * ∫ t in (0 : ℝ)..1, ‖v t‖ := by
  exact FiberTolerance.norm_sub_le_mul_integral_norm_velocity
    (fun t => Φ (γ t)) J v L hcont hderiv hint hvNorm hJ

end ReadoutMetric

/-! ## 5. 选择轴：选择不能生成候选集中不存在的好结果 -/

section Selection

/-- 对任意候选集与返回候选集中元素的选择规则，若所有候选都不好，
    则选择结果也不好。该命题与度量、迭代次数无关。 -/
theorem selection_cannot_create_good
    {C : Type*} (good : C → Prop) (candidates : Finset C)
    (σ : C → C) (hσ : ∀ c ∈ candidates, σ c ∈ candidates)
    (hnone : ∀ c ∈ candidates, ¬ good c)
    (c : C) (hc : c ∈ candidates) :
    ¬ good (σ c) :=
  hnone (σ c) (hσ c hc)

/-- 选择器成功的充分条件：存在一个基准候选 `cg`，所有 bad 候选的分数都严格低于它；
    选择器返回分数不低于任意候选的元素。`hsep` 本身也迫使 `cg` 为 good：
    若 `cg` 是 bad，把 `hsep` 用于 `cg` 会得到 `score cg < score cg`。
    这不是“验证器通常可靠”的概率结论，而是精确的分离前提。 -/
theorem selection_good_of_score_separation
    {C : Type*} (good : C → Prop) (score : C → ℝ)
    (candidates : Finset C) (σ : C → C) (c cg : C)
    (_hc : c ∈ candidates) (hσc : σ c ∈ candidates)
    (hmax : ∀ d ∈ candidates, score d ≤ score (σ c))
    (hcg : cg ∈ candidates)
    (hsep : ∀ b ∈ candidates, ¬ good b → score b < score cg) :
    good (σ c) := by
  by_contra hbad
  have hlt : score (σ c) < score cg := hsep (σ c) hσc hbad
  have hle : score cg ≤ score (σ c) := hmax cg hcg
  linarith

end Selection

end TrajectoryBudget
