import LeanMath.InfoTheory.PredictabilityGatedSpotAlignment

/-!
# PGSA-NRS II：估计误差、重叠损伤、渐缩复合与多方向软收缩（DEV §2.2.308）

对应 `math/dev.md` §2.2.308。复用 §2.2.307 的 `gate` / `annealedGate` /
`gatedAlign` / `shrink` 与 §2.2.281 的 `IsOrthProj` 代数。

本文件补充五组命题：

1. **门控估计误差**：截断门 `gate` 与退火门对可预测性估计是 Lipschitz 的，
   估计误差 `|ĝ-g| ≤ ε` 转化为权重误差 `≤ ε/c`；门控对齐损失对权重扰动
   的敏感度不超过 `ε‖x-y‖²`。
2. **语义重叠损伤**：对任意正交投影 `S`，`shrink` 对 `S` 分量的改变量精确为
   `-λ S(Tx)`，平方损伤为 `λ²‖S(Tx)‖² ≤ λ²‖Tx‖²`；当 `TQ=0` 时为零。
3. **完整语义—残差能量分解**：`TQ=0` 时
   `‖shrink T λ x‖² = ‖P x‖² + ‖Qx-Px‖² + ‖shrink T λ (x-Qx)‖²`，
   即共享/私有语义能量原样保留，残差独立软收缩；并给出 `λ=1` 是平方范数
   最小点、`λ∈[0,2]` 非增的边界。
4. **渐缩复合**：同一噪声投影 `T` 的两次软收缩复合仍是一次软收缩，有效强度
   `1-(1-λ₁)(1-λ₂)`；`λ₁,λ₂∈[0,1]` 时有效强度仍在 `[0,1]`，两者均 `<1`
   时复合仍单射；`n` 次迭代有效强度 `1-(1-λ)ⁿ`，保持语义并始终 `<1`。
5. **多方向与配对偏差**：两个正交噪声投影可复合为双方向软收缩，能量下降为
   两方向之和且语义保留；若配对视图混入语义差 `δ`，观测噪声地板抬高
   `δ²/2`，Wiener 噪声份额单调上升（可能过缩）。

**不形式化**：算子/主方向估计一致性、有限样本置信区间、交叉拟合、优化收敛、
语义/decoder 收益、GPU 性能；标量 Wiener 结论不等于高维任意协方差最优滤波。
-/

namespace PredictabilityGatedSpotAlignmentRefinements

open scoped InnerProductSpace BigOperators
open PredictabilityDecomposedTarget PredictabilityGatedSpotAlignment

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ### 1. 门控估计误差与对齐损失敏感度 -/

private lemma abs_min_one_sub_le (a b : ℝ) :
    |min 1 a - min 1 b| ≤ |a - b| := by
  have h := abs_min_sub_min_le_max a 1 b 1
  have h1 : min a 1 = min 1 a := min_comm a 1
  have h2 : min b 1 = min 1 b := min_comm b 1
  rw [h1, h2] at h
  simpa using h

/-- 命题 E1：截断门 `gate c` 对可预测性估计是 `1/c`-Lipschitz 的。 -/
theorem gate_lipschitz (c : ℝ) (hc : 0 < c) (g1 g2 : ℝ) :
    |gate c g1 - gate c g2| ≤ |g1 - g2| / c := by
  unfold gate
  have h1 : |max 0 (min 1 (g1 / c)) - max 0 (min 1 (g2 / c))|
      ≤ |min 1 (g1 / c) - min 1 (g2 / c)| := by
    have h0 := abs_max_sub_max_le_abs (min 1 (g1 / c)) (min 1 (g2 / c)) 0
    rw [max_comm (min 1 (g1 / c)) 0, max_comm (min 1 (g2 / c)) 0] at h0
    exact h0
  have h2 : |min 1 (g1 / c) - min 1 (g2 / c)| ≤ |g1 / c - g2 / c| :=
    abs_min_one_sub_le (g1 / c) (g2 / c)
  have h3 : |g1 / c - g2 / c| = |g1 - g2| / c := by
    rw [← sub_div, abs_div, abs_of_pos hc]
  exact le_trans (le_trans h1 h2) (le_of_eq h3)

/-- 命题 E2：若可预测性估计误差不超过 `ε`，门权重误差不超过 `ε/c`。 -/
theorem gate_error_bound (c : ℝ) (hc : 0 < c) {g1 g2 ε : ℝ}
    (h : |g1 - g2| ≤ ε) :
    |gate c g1 - gate c g2| ≤ ε / c := by
  exact le_trans (gate_lipschitz c hc g1 g2)
    (div_le_div_of_nonneg_right h hc.le)

/-- 退火门 Lipschitz：`η ≥ 0` 时误差按 `η` 缩放。 -/
theorem annealedGate_lipschitz (η c : ℝ) (hη : 0 ≤ η) (hc : 0 < c) (g1 g2 : ℝ) :
    |annealedGate η c g1 - annealedGate η c g2| ≤ η * |g1 - g2| / c := by
  unfold annealedGate
  rw [← mul_sub, abs_mul, abs_of_nonneg hη]
  have h := gate_lipschitz c hc g1 g2
  have hmul := mul_le_mul_of_nonneg_left h hη
  calc
    η * |gate c g1 - gate c g2| ≤ η * (|g1 - g2| / c) := hmul
    _ = η * |g1 - g2| / c := by ring

/-- 命题 E3：门控对齐损失对三个权重扰动的敏感度不超过 `ε‖x-y‖²`
（当每个权重误差 ≤ `ε`）。 -/
theorem gatedAlign_weight_perturb_bound (P Q : E →L[ℝ] E)
    (hP : IsOrthProj P) (hQ : IsOrthProj Q)
    (hPQ : ∀ x, P (Q x) = P x)
    {wSh wSh' wPr wPr' wN wN' ε : ℝ}
    (hSh : |wSh' - wSh| ≤ ε) (hPr : |wPr' - wPr| ≤ ε)
    (hN : |wN' - wN| ≤ ε) (x y : E) :
    |gatedAlign P Q wSh' wPr' wN' x y - gatedAlign P Q wSh wPr wN x y|
      ≤ ε * ‖x - y‖ ^ 2 := by
  let d := x - y
  let a := ‖P d‖ ^ 2
  let b := ‖(Q - P) d‖ ^ 2
  let c := ‖d - Q d‖ ^ 2
  have hdec : ‖d‖ ^ 2 = a + b + c := diff_norm_sq_decomp_three P Q hP hQ hPQ d
  have ha : 0 ≤ a := sq_nonneg _
  have hb : 0 ≤ b := sq_nonneg _
  have hc : 0 ≤ c := sq_nonneg _
  have hdiff : gatedAlign P Q wSh' wPr' wN' x y -
      gatedAlign P Q wSh wPr wN x y =
      (wSh' - wSh) * a + (wPr' - wPr) * b + (wN' - wN) * c := by
    unfold gatedAlign
    dsimp [a, b, c, d]
    ring
  rw [hdiff]
  have h1 : |(wSh' - wSh) * a| ≤ ε * a := by
    rw [abs_mul, abs_of_nonneg ha]
    exact mul_le_mul_of_nonneg_right hSh ha
  have h2 : |(wPr' - wPr) * b| ≤ ε * b := by
    rw [abs_mul, abs_of_nonneg hb]
    exact mul_le_mul_of_nonneg_right hPr hb
  have h3 : |(wN' - wN) * c| ≤ ε * c := by
    rw [abs_mul, abs_of_nonneg hc]
    exact mul_le_mul_of_nonneg_right hN hc
  have hsum : |(wSh' - wSh) * a + (wPr' - wPr) * b + (wN' - wN) * c|
      ≤ |(wSh' - wSh) * a| + |(wPr' - wPr) * b| + |(wN' - wN) * c| := by
    have hAB : |(wSh' - wSh) * a + (wPr' - wPr) * b|
        ≤ |(wSh' - wSh) * a| + |(wPr' - wPr) * b| := abs_add_le _ _
    have hABC := abs_add_le ((wSh' - wSh) * a + (wPr' - wPr) * b)
      ((wN' - wN) * c)
    linarith
  calc
    |(wSh' - wSh) * a + (wPr' - wPr) * b + (wN' - wN) * c|
        ≤ |(wSh' - wSh) * a| + |(wPr' - wPr) * b| + |(wN' - wN) * c| := hsum
    _ ≤ ε * a + ε * b + ε * c := by linarith
    _ = ε * (a + b + c) := by ring
    _ = ε * ‖d‖ ^ 2 := by rw [hdec]
    _ = ε * ‖x - y‖ ^ 2 := by rfl

/-! ### 2. 语义重叠损伤：`T` 不完全正交于语义时的精确界 -/

/-- 任意线性投影 `S` 下，软收缩造成的 `S` 分量改变量为 `-λ S(Tx)`。 -/
lemma shrink_proj_damage_exact (S T : E →L[ℝ] E) (lam : ℝ) (x : E) :
    S (shrink T lam x) - S x = -(lam • S (T x)) := by
  unfold shrink
  rw [map_sub, map_smul]
  abel

/-- 命题 O1：`S` 分量的平方损伤精确为 `λ²‖S(Tx)‖²`。 -/
theorem shrink_proj_damage_norm_sq (S T : E →L[ℝ] E) (lam : ℝ) (x : E) :
    ‖S (shrink T lam x) - S x‖ ^ 2 = lam ^ 2 * ‖S (T x)‖ ^ 2 := by
  rw [shrink_proj_damage_exact S T lam x, norm_neg, norm_smul, Real.norm_eq_abs,
    mul_pow, sq_abs]

/-- 命题 O2：若 `S` 是正交投影，则损伤不超过 `λ²‖Tx‖²`（`S` 收缩不放大）。 -/
theorem shrink_proj_damage_le (S T : E →L[ℝ] E) (hS : IsOrthProj S)
    (lam : ℝ) (x : E) :
    ‖S (shrink T lam x) - S x‖ ^ 2 ≤ lam ^ 2 * ‖T x‖ ^ 2 := by
  rw [shrink_proj_damage_norm_sq]
  have hle : ‖S (T x)‖ ≤ ‖T x‖ := norm_proj_le S hS.1 hS.2 (T x)
  have hsq : ‖S (T x)‖ ^ 2 ≤ ‖T x‖ ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) hle 2
  exact mul_le_mul_of_nonneg_left hsq (sq_nonneg _)

/-- 命题 O3：当 `TQ=0` 时，`Q` 与 `P` 分量的重叠损伤精确为零。 -/
theorem shrink_semantic_damage_zero_of_TQ (P Q T : E →L[ℝ] E)
    (hP : IsOrthProj P) (hQ : IsOrthProj Q) (hT : IsOrthProj T)
    (hPQ : ∀ x, P (Q x) = P x) (hTQ : ∀ x, T (Q x) = 0)
    (lam : ℝ) (x : E) :
    P (shrink T lam x) = P x ∧ Q (shrink T lam x) = Q x :=
  shrink_preserves_semantic P Q T hP hQ hT hPQ hTQ lam x

/-! ### 3. 完整语义—残差能量分解与 `λ` 边界 -/

/-- 命题 D1：`TQ=0` 时，软收缩后的平方范数精确分解为共享语义、私有语义与
残差软收缩三部分。 -/
theorem shrink_energy_decomp_semantic (P Q T : E →L[ℝ] E)
    (hP : IsOrthProj P) (hQ : IsOrthProj Q) (hT : IsOrthProj T)
    (hPQ : ∀ x, P (Q x) = P x) (hTQ : ∀ x, T (Q x) = 0)
    (lam : ℝ) (x : E) :
    ‖shrink T lam x‖ ^ 2 =
      ‖P x‖ ^ 2 + ‖Q x - P x‖ ^ 2 +
        (‖(x - Q x) - T (x - Q x)‖ ^ 2 +
          (1 - lam) ^ 2 * ‖T (x - Q x)‖ ^ 2) := by
  have hQshrink : Q (shrink T lam x) = Q x :=
    (shrink_preserves_semantic P Q T hP hQ hT hPQ hTQ lam x).2
  have hTn : T (x - Q x) = T x := by
    rw [map_sub, hTQ x, sub_zero]
  have hres : shrink T lam x - Q (shrink T lam x) = shrink T lam (x - Q x) := by
    calc
      shrink T lam x - Q (shrink T lam x)
          = shrink T lam x - Q x := by rw [hQshrink]
      _ = (x - lam • T x) - Q x := rfl
      _ = (x - Q x) - lam • T x := by abel
      _ = (x - Q x) - lam • T (x - Q x) := by rw [hTn]
      _ = shrink T lam (x - Q x) := rfl
  have hQdecomp := (proj_energy_contraction Q hQ.1 hQ.2 (shrink T lam x)).2
  rw [hQdecomp, hres, hQshrink]
  have hQx : ‖Q x‖ ^ 2 = ‖P x‖ ^ 2 + ‖Q x - P x‖ ^ 2 :=
    context_increment_energy_eq P Q hP.2 hP.1 hPQ x
  have hshrinkN := shrink_norm_sq T hT lam (x - Q x)
  rw [hQx, hshrinkN]

/-- 命题 D2：`TQ=0` 时，能量下降完全来自不可预测残差的 `T` 分量。 -/
theorem shrink_energy_reduction_residual (P Q T : E →L[ℝ] E)
    (_hP : IsOrthProj P) (_hQ : IsOrthProj Q) (hT : IsOrthProj T)
    (_hPQ : ∀ x, P (Q x) = P x) (hTQ : ∀ x, T (Q x) = 0)
    (lam : ℝ) (x : E) :
    ‖x‖ ^ 2 - ‖shrink T lam x‖ ^ 2 =
      (2 * lam - lam ^ 2) * ‖T (x - Q x)‖ ^ 2 := by
  have hred := shrink_energy_reduction T hT lam x
  have hTn : T (x - Q x) = T x := by
    rw [map_sub, hTQ x, sub_zero]
  rw [hred, hTn]

/-- 命题 D3：`λ=1` 是软收缩平方范数的全局最小点（沿 `T` 方向精确投影掉）。 -/
theorem shrink_minimized_at_one (T : E →L[ℝ] E) (hT : IsOrthProj T)
    (eta : ℝ) (x : E) :
    ‖shrink T 1 x‖ ^ 2 ≤ ‖shrink T eta x‖ ^ 2 := by
  have h1 := shrink_norm_sq T hT 1 x
  have he := shrink_norm_sq T hT eta x
  have hzero : (1 - (1 : ℝ)) ^ 2 * ‖T x‖ ^ 2 = 0 := by norm_num
  rw [h1, hzero, add_zero]
  have hnonneg : 0 ≤ (1 - eta) ^ 2 * ‖T x‖ ^ 2 :=
    mul_nonneg (sq_nonneg _) (sq_nonneg _)
  nlinarith

/-- 命题 D4：`λ∈[0,2]` 时软收缩不增加平方范数（`λ∈[0,1]` 为子情形）。 -/
theorem shrink_energy_le_of_mem_two (T : E →L[ℝ] E) (hT : IsOrthProj T)
    {lam : ℝ} (h0 : 0 ≤ lam) (h2 : lam ≤ 2) (x : E) :
    ‖shrink T lam x‖ ^ 2 ≤ ‖x‖ ^ 2 := by
  have hred := shrink_energy_reduction T hT lam x
  have hcoef : 0 ≤ 2 * lam - lam ^ 2 := by
    have hprod : 0 ≤ lam * (2 - lam) := mul_nonneg h0 (by linarith)
    nlinarith
  have hTx : 0 ≤ ‖T x‖ ^ 2 := sq_nonneg _
  have hnonneg : 0 ≤ (2 * lam - lam ^ 2) * ‖T x‖ ^ 2 :=
    mul_nonneg hcoef hTx
  linarith

/-! ### 4. 渐缩复合：重复软收缩等价于一次有效强度软收缩 -/

lemma shrink_sub (T : E →L[ℝ] E) (lam : ℝ) (x y : E) :
    shrink T lam (x - y) = shrink T lam x - shrink T lam y := by
  unfold shrink
  rw [map_sub, smul_sub]
  abel

/-- 同一噪声投影 `T` 的两次软收缩复合为一次软收缩，有效强度
`1-(1-λ₁)(1-λ₂)`。 -/
theorem shrink_comp_same (T : E →L[ℝ] E) (hT : IsOrthProj T)
    (l1 l2 : ℝ) (x : E) :
    shrink T l2 (shrink T l1 x) =
      shrink T (1 - (1 - l1) * (1 - l2)) x := by
  have hTshrink : T (shrink T l1 x) = (1 - l1) • T x := by
    unfold shrink
    rw [map_sub, map_smul, hT.1 x]
    calc
      T x - l1 • T x = (1 : ℝ) • T x - l1 • T x := by rw [one_smul]
      _ = (1 - l1) • T x := by rw [sub_smul]
  calc
    shrink T l2 (shrink T l1 x)
        = shrink T l1 x - l2 • T (shrink T l1 x) := rfl
    _ = (x - l1 • T x) - l2 • ((1 - l1) • T x) := by
      rw [hTshrink]
      rfl
    _ = x - (l1 + l2 * (1 - l1)) • T x := by
      rw [smul_smul]
      rw [sub_sub, ← add_smul]
    _ = shrink T (1 - (1 - l1) * (1 - l2)) x := by
      have hcoef : l1 + l2 * (1 - l1) = 1 - (1 - l1) * (1 - l2) := by ring
      rw [hcoef]
      rfl

/-- 命题 C1：`λ₁,λ₂∈[0,1]` 时复合有效强度仍在 `[0,1]`。 -/
theorem shrink_comp_effective_bounds {l1 l2 : ℝ}
    (h10 : 0 ≤ l1) (h11 : l1 ≤ 1) (h20 : 0 ≤ l2) (h21 : l2 ≤ 1) :
    0 ≤ 1 - (1 - l1) * (1 - l2) ∧
      1 - (1 - l1) * (1 - l2) ≤ 1 := by
  have ha : 0 ≤ 1 - l1 := by linarith
  have hb : 0 ≤ 1 - l2 := by linarith
  have ha1 : 1 - l1 ≤ 1 := by linarith
  have hb1 : 1 - l2 ≤ 1 := by linarith
  have hprod : 0 ≤ (1 - l1) * (1 - l2) := mul_nonneg ha hb
  have hprod_le : (1 - l1) * (1 - l2) ≤ 1 := by
    calc
      (1 - l1) * (1 - l2) ≤ 1 * (1 - l2) :=
        mul_le_mul_of_nonneg_right ha1 hb
      _ = 1 - l2 := one_mul _
      _ ≤ 1 := hb1
  constructor <;> linarith

/-- 命题 C2：若 `λ₁,λ₂∈[0,1)`，两次软收缩复合仍单射（不坍缩）。 -/
theorem shrink_comp_injective (T : E →L[ℝ] E) (hT : IsOrthProj T)
    {l1 l2 : ℝ} (_h10 : 0 ≤ l1) (h11 : l1 < 1)
    (_h20 : 0 ≤ l2) (h21 : l2 < 1) :
    Function.Injective (fun x => shrink T l2 (shrink T l1 x)) := by
  have hpos1 : 0 < 1 - l1 := by linarith
  have hpos2 : 0 < 1 - l2 := by linarith
  have hprod : 0 < (1 - l1) * (1 - l2) := mul_pos hpos1 hpos2
  have heff_lt : 1 - (1 - l1) * (1 - l2) < 1 := by linarith
  intro x y hxy
  dsimp only at hxy
  have heff_eq : shrink T (1 - (1 - l1) * (1 - l2)) x =
      shrink T (1 - (1 - l1) * (1 - l2)) y := by
    rw [← shrink_comp_same T hT l1 l2 x,
      ← shrink_comp_same T hT l1 l2 y, hxy]
  have hdiff : shrink T (1 - (1 - l1) * (1 - l2)) (x - y) = 0 := by
    rw [shrink_sub, heff_eq, sub_self]
  have hzero := shrink_injective_of_lam_lt_one T hT heff_lt hdiff
  exact sub_eq_zero.mp hzero

/-- `n` 次重复软收缩。 -/
noncomputable def shrinkIter (T : E →L[ℝ] E) (lam : ℝ) : ℕ → E → E
  | 0 => fun x => x
  | n + 1 => fun x => shrink T lam (shrinkIter T lam n x)

/-- 命题 C3：`n` 次重复软收缩等价于有效强度 `1-(1-λ)ⁿ` 的一次软收缩。 -/
theorem shrinkIter_eq (T : E →L[ℝ] E) (hT : IsOrthProj T)
    (lam : ℝ) (n : ℕ) (x : E) :
    shrinkIter T lam n x = shrink T (1 - (1 - lam) ^ n) x := by
  induction n generalizing x with
  | zero =>
      simp [shrinkIter, shrink]
  | succ n ih =>
      simp only [shrinkIter]
      rw [ih]
      rw [shrink_comp_same T hT (1 - (1 - lam) ^ n) lam x]
      congr 1
      rw [pow_succ]
      ring

/-- 命题 C4：`λ∈[0,1]` 时，任意 `n` 次迭代有效强度在 `[0,1]`，且保持
`P` 与 `Q` 语义分量不变。 -/
theorem shrinkIter_bounds (lam : ℝ) (h0 : 0 ≤ lam) (h1 : lam ≤ 1) (n : ℕ) :
    0 ≤ 1 - (1 - lam) ^ n ∧ 1 - (1 - lam) ^ n ≤ 1 := by
  have ha : 0 ≤ 1 - lam := by linarith
  have hb : 1 - lam ≤ 1 := by linarith
  have hpow_nonneg : 0 ≤ (1 - lam) ^ n := pow_nonneg ha n
  have hpow_le : (1 - lam) ^ n ≤ 1 := pow_le_one₀ ha hb
  constructor <;> linarith

theorem shrinkIter_preserves_semantic (P Q T : E →L[ℝ] E)
    (hP : IsOrthProj P) (hQ : IsOrthProj Q) (hT : IsOrthProj T)
    (hPQ : ∀ x, P (Q x) = P x) (hTQ : ∀ x, T (Q x) = 0)
    (lam : ℝ) (n : ℕ) (x : E) :
    P (shrinkIter T lam n x) = P x ∧ Q (shrinkIter T lam n x) = Q x := by
  rw [shrinkIter_eq T hT lam n x]
  exact shrink_preserves_semantic P Q T hP hQ hT hPQ hTQ (1 - (1 - lam) ^ n) x

/-- 命题 C5：`λ∈[0,1)` 时，任意有限次迭代仍保持单射（不坍缩）。 -/
theorem shrinkIter_injective (T : E →L[ℝ] E) (hT : IsOrthProj T)
    {lam : ℝ} (_h0 : 0 ≤ lam) (h1 : lam < 1) (n : ℕ) :
    Function.Injective (fun x => shrinkIter T lam n x) := by
  have hpow_pos : 0 < (1 - lam) ^ n := pow_pos (by linarith) n
  have heff_lt : 1 - (1 - lam) ^ n < 1 := by linarith
  intro x y hxy
  dsimp only at hxy
  have heff_eq : shrink T (1 - (1 - lam) ^ n) x =
      shrink T (1 - (1 - lam) ^ n) y := by
    rw [← shrinkIter_eq T hT lam n x, ← shrinkIter_eq T hT lam n y, hxy]
  have hdiff : shrink T (1 - (1 - lam) ^ n) (x - y) = 0 := by
    rw [shrink_sub, heff_eq, sub_self]
  have hzero := shrink_injective_of_lam_lt_one T hT heff_lt hdiff
  exact sub_eq_zero.mp hzero

/-! ### 5. 多方向正交软收缩与配对视图偏差 -/

/-- 双方向软收缩：沿两个噪声方向分别缩 `l1,l2`。 -/
noncomputable def shrinkTwo (T1 T2 : E →L[ℝ] E) (l1 l2 : ℝ) (x : E) : E :=
  x - l1 • T1 x - l2 • T2 x

/-- 命题 M1：若 `T2 T1 = 0`，先缩 `T1` 再缩 `T2` 等于双方向软收缩。 -/
theorem shrink_comp_orthogonal_eq_two (T1 T2 : E →L[ℝ] E)
    (l1 l2 : ℝ) (x : E) (hT2T1 : T2 (T1 x) = 0) :
    shrink T2 l2 (shrink T1 l1 x) = shrinkTwo T1 T2 l1 l2 x := by
  unfold shrink shrinkTwo
  rw [map_sub, map_smul, hT2T1]
  simp only [smul_zero, sub_zero]

/-- 命题 M2：两个正交噪声投影的软收缩能量下降等于两方向下降之和。 -/
theorem shrinkTwo_energy_reduction (T1 T2 : E →L[ℝ] E)
    (hT1 : IsOrthProj T1) (hT2 : IsOrthProj T2)
    (hT2T1 : ∀ x, T2 (T1 x) = 0) (l1 l2 : ℝ) (x : E) :
    ‖x‖ ^ 2 - ‖shrinkTwo T1 T2 l1 l2 x‖ ^ 2 =
      (2 * l1 - l1 ^ 2) * ‖T1 x‖ ^ 2 +
        (2 * l2 - l2 ^ 2) * ‖T2 x‖ ^ 2 := by
  have h1 := shrink_energy_reduction T1 hT1 l1 x
  have h2 := shrink_energy_reduction T2 hT2 l2 (shrink T1 l1 x)
  have hT2y : T2 (shrink T1 l1 x) = T2 x := by
    unfold shrink
    rw [map_sub, map_smul, hT2T1 x, smul_zero, sub_zero]
  rw [hT2y] at h2
  have hz : shrink T2 l2 (shrink T1 l1 x) = shrinkTwo T1 T2 l1 l2 x :=
    shrink_comp_orthogonal_eq_two T1 T2 l1 l2 x (hT2T1 x)
  rw [hz] at h2
  linarith

/-- 命题 M3：若两个噪声投影都正交于 `Q`，双方向软收缩仍保留 `P,Q` 语义。 -/
theorem shrinkTwo_preserves_semantic (P Q T1 T2 : E →L[ℝ] E)
    (hP : IsOrthProj P) (hQ : IsOrthProj Q)
    (hT1 : IsOrthProj T1) (hT2 : IsOrthProj T2)
    (hPQ : ∀ x, P (Q x) = P x)
    (hT1Q : ∀ x, T1 (Q x) = 0) (hT2Q : ∀ x, T2 (Q x) = 0)
    (hT2T1 : ∀ x, T2 (T1 x) = 0) (l1 l2 : ℝ) (x : E) :
    P (shrinkTwo T1 T2 l1 l2 x) = P x ∧
      Q (shrinkTwo T1 T2 l1 l2 x) = Q x := by
  rw [← shrink_comp_orthogonal_eq_two T1 T2 l1 l2 x (hT2T1 x)]
  have h1 := shrink_preserves_semantic P Q T1 hP hQ hT1 hPQ hT1Q l1 x
  have h2 := shrink_preserves_semantic P Q T2 hP hQ hT2 hPQ hT2Q l2
    (shrink T1 l1 x)
  exact ⟨by rw [h2.1, h1.1], by rw [h2.2, h1.2]⟩

/-- 命题 M4：配对视图混入语义差 `δ` 时，观测噪声地板抬高 `δ²/2`，
Wiener 噪声份额不会下降（可能过缩）。 -/
theorem paired_view_noise_bias (s2 e2 δ2 : ℝ) (hs : 0 < s2)
    (he : 0 ≤ e2) (hδ : 0 ≤ δ2) :
    e2 / (s2 + e2) ≤ (e2 + δ2 / 2) / (s2 + (e2 + δ2 / 2)) := by
  have he2 : 0 ≤ e2 + δ2 / 2 := by linarith
  exact wiener_gate_monotone s2 hs he (by linarith)

/-- 命题 M5：真实噪声为零但配对存在语义差时，仍会产生正的收缩强度
（“非同内容配对会制造假噪声”）。 -/
theorem paired_view_mismatch_creates_shrinkage (s2 δ2 : ℝ)
    (hs : 0 < s2) (hδ : 0 < δ2) :
    0 < (δ2 / 2) / (s2 + δ2 / 2) := by
  have hnum : 0 < δ2 / 2 := by linarith
  have hden : 0 < s2 + δ2 / 2 := by linarith
  exact div_pos hnum hden

end

end PredictabilityGatedSpotAlignmentRefinements
