import Mathlib
import LeanMath.Reasoning.SptOuFiber

/-!
# SPT 闭式 OU 平稳高斯纤维头：低秩+对角协方差扩展（L-OLR-*）

本文件形式化 `math/dev.md` §2.2.334 中 2 维 rank-1 情形与标量初值行为的代数核心：
OU 平稳协方差不动点、`D + L Lᵀ` 严格正定、行列式引理、Woodbury 二次型与
NLL 分解、低秩项对二次风险的单调下降、对角嵌套、rank-1 白化方向的最优 NLL 增益，
以及 Rademacher 采样的均值/协方差矩。边界见文末。
-/

namespace SptOuFiberLowRank

open SptOuFiber

/-- 二维行列式。 -/
def det2 (a b c d : ℝ) : ℝ := a * d - b * c

/-- 二维 rank-1 协方差的白化行列式因子 `A = 1 + l1²/d1 + l2²/d2`。 -/
noncomputable def rank1A (d1 d2 l1 l2 : ℝ) : ℝ :=
  1 + l1 ^ 2 / d1 + l2 ^ 2 / d2

/-- 显式 Woodbury 逆矩阵元素：`Σ⁻¹ = D⁻¹ - (1/A) v vᵀ`，`v = (l1/d1, l2/d2)`。 -/
noncomputable def inv11 (d1 d2 l1 l2 : ℝ) : ℝ :=
  1 / d1 - (l1 / d1) ^ 2 / rank1A d1 d2 l1 l2

noncomputable def inv12 (d1 d2 l1 l2 : ℝ) : ℝ :=
  -((l1 / d1) * (l2 / d2)) / rank1A d1 d2 l1 l2

noncomputable def inv22 (d1 d2 l1 l2 : ℝ) : ℝ :=
  1 / d2 - (l2 / d2) ^ 2 / rank1A d1 d2 l1 l2

/-- L-OLR-1（OU 平稳协方差不动点）：对 `a = η λ ∉ {0, 2}`，
协方差递推 `c = (1 - a)^2 c + a (2 - a) Σ` 的唯一不动点为 `c = Σ`。 -/
theorem L_OLR_ou_stationary (a S c : ℝ) (ha0 : a ≠ 0) (ha2 : a ≠ 2)
    (hfix : c = (1 - a) ^ 2 * c + a * (2 - a) * S) : c = S := by
  have h1 : c * (1 - (1 - a) ^ 2) = a * (2 - a) * S := by
    nlinarith [hfix]
  have hcoef : 1 - (1 - a) ^ 2 = a * (2 - a) := by ring
  rw [hcoef] at h1
  have h2a : 2 - a ≠ 0 := sub_ne_zero.mpr (Ne.symm ha2)
  have hmul : a * (2 - a) ≠ 0 := mul_ne_zero ha0 h2a
  have h1' : c * (a * (2 - a)) = S * (a * (2 - a)) := by
    rw [h1]; ring
  exact mul_right_cancel₀ hmul h1'

/-- L-OLR-2（`D + L Lᵀ` 严格正定，2 维 rank-1）：`d1,d2>0` 时对任意非零 `x`，
二次型 `d1 x1² + d2 x2² + (l1 x1 + l2 x2)² > 0`。 -/
theorem L_OLR_quadratic_pos (d1 d2 l1 l2 x1 x2 : ℝ)
    (hd1 : 0 < d1) (hd2 : 0 < d2) (hx : x1 ≠ 0 ∨ x2 ≠ 0) :
    0 < d1 * x1 ^ 2 + d2 * x2 ^ 2 + (l1 * x1 + l2 * x2) ^ 2 := by
  have hcross : 0 ≤ (l1 * x1 + l2 * x2) ^ 2 := sq_nonneg _
  rcases hx with h1 | h2
  · have hx1 : 0 < x1 ^ 2 := sq_pos_of_ne_zero h1
    have hd1x : 0 < d1 * x1 ^ 2 := mul_pos hd1 hx1
    have h2nonneg : 0 ≤ d2 * x2 ^ 2 := mul_nonneg (le_of_lt hd2) (sq_nonneg _)
    nlinarith
  · have hx2 : 0 < x2 ^ 2 := sq_pos_of_ne_zero h2
    have hd2x : 0 < d2 * x2 ^ 2 := mul_pos hd2 hx2
    have h1nonneg : 0 ≤ d1 * x1 ^ 2 := mul_nonneg (le_of_lt hd1) (sq_nonneg _)
    nlinarith

/-- `rank1A > 0`。 -/
theorem L_OLR_A_pos (d1 d2 l1 l2 : ℝ) (hd1 : 0 < d1) (hd2 : 0 < d2) :
    0 < rank1A d1 d2 l1 l2 := by
  have h1 : 0 ≤ l1 ^ 2 / d1 := div_nonneg (sq_nonneg _) (le_of_lt hd1)
  have h2 : 0 ≤ l2 ^ 2 / d2 := div_nonneg (sq_nonneg _) (le_of_lt hd2)
  unfold rank1A
  linarith

/-- L-OLR-3（行列式引理，2 维 rank-1）：
`det(D + L Lᵀ) = d1 d2 (1 + l1²/d1 + l2²/d2) = d1 d2 A`。 -/
theorem L_OLR_det (d1 d2 l1 l2 : ℝ) (hd1 : 0 < d1) (hd2 : 0 < d2) :
    det2 (d1 + l1 ^ 2) (l1 * l2) (l1 * l2) (d2 + l2 ^ 2)
      = d1 * d2 * rank1A d1 d2 l1 l2 := by
  unfold det2 rank1A
  field_simp [ne_of_gt hd1, ne_of_gt hd2]
  ring

/-- L-OLR-4（对数行列式分解）：
`log det Σ = log d1 + log d2 + log A`。 -/
theorem L_OLR_logdet (d1 d2 l1 l2 : ℝ) (hd1 : 0 < d1) (hd2 : 0 < d2) :
    Real.log (d1 * d2 * rank1A d1 d2 l1 l2)
      = Real.log d1 + Real.log d2 + Real.log (rank1A d1 d2 l1 l2) := by
  have hA := L_OLR_A_pos d1 d2 l1 l2 hd1 hd2
  rw [Real.log_mul (ne_of_gt (mul_pos hd1 hd2)) (ne_of_gt hA),
    Real.log_mul (ne_of_gt hd1) (ne_of_gt hd2)]

/-- L-OLR-5a（Woodbury 逆矩阵验证）：显式逆矩阵的三条乘法恒等式。 -/
theorem L_OLR_inverse_mul (d1 d2 l1 l2 : ℝ)
    (hd1 : 0 < d1) (hd2 : 0 < d2) :
    (d1 + l1 ^ 2) * inv11 d1 d2 l1 l2 +
        (l1 * l2) * inv12 d1 d2 l1 l2 = 1 ∧
      (d1 + l1 ^ 2) * inv12 d1 d2 l1 l2 +
        (l1 * l2) * inv22 d1 d2 l1 l2 = 0 ∧
      (l1 * l2) * inv12 d1 d2 l1 l2 +
        (d2 + l2 ^ 2) * inv22 d1 d2 l1 l2 = 1 := by
  have hA := L_OLR_A_pos d1 d2 l1 l2 hd1 hd2
  refine ⟨?_, ?_, ?_⟩
  · simp only [inv11, inv12, rank1A]
    field_simp [ne_of_gt hd1, ne_of_gt hd2, ne_of_gt hA]
    ring
  · simp only [inv12, inv22, rank1A]
    field_simp [ne_of_gt hd1, ne_of_gt hd2, ne_of_gt hA]
    ring
  · simp only [inv12, inv22, rank1A]
    field_simp [ne_of_gt hd1, ne_of_gt hd2, ne_of_gt hA]
    ring

/-- L-OLR-5b（Woodbury 二次型）：
`eᵀ Σ⁻¹ e = e1²/d1 + e2²/d2 - (l1 e1/d1 + l2 e2/d2)² / A`。 -/
theorem L_OLR_quad_form (d1 d2 l1 l2 e1 e2 : ℝ)
    (hd1 : 0 < d1) (hd2 : 0 < d2) :
    e1 * (inv11 d1 d2 l1 l2 * e1 + inv12 d1 d2 l1 l2 * e2) +
        e2 * (inv12 d1 d2 l1 l2 * e1 + inv22 d1 d2 l1 l2 * e2)
      = e1 ^ 2 / d1 + e2 ^ 2 / d2 -
          (l1 * e1 / d1 + l2 * e2 / d2) ^ 2 / rank1A d1 d2 l1 l2 := by
  have hA := L_OLR_A_pos d1 d2 l1 l2 hd1 hd2
  unfold inv11 inv12 inv22 rank1A
  field_simp [ne_of_gt hd1, ne_of_gt hd2, ne_of_gt hA]
  ring

/-- L-OLR-5c（低秩项只降低给定 `d` 下的二次风险）：
对 `a = l1 e1/d1 + l2 e2/d2`、`A > 0`，
`eᵀ Σ⁻¹ e = e1²/d1 + e2²/d2 - a²/A ≤ e1²/d1 + e2²/d2`，
等号 iff `a = 0`。 -/
theorem L_OLR_quad_upper (d1 d2 l1 l2 e1 e2 : ℝ)
    (hd1 : 0 < d1) (hd2 : 0 < d2) :
    let q := e1 ^ 2 / d1 + e2 ^ 2 / d2 -
      (l1 * e1 / d1 + l2 * e2 / d2) ^ 2 / rank1A d1 d2 l1 l2
    q = e1 ^ 2 / d1 + e2 ^ 2 / d2 -
        (l1 * e1 / d1 + l2 * e2 / d2) ^ 2 / rank1A d1 d2 l1 l2 ∧
      q ≤ e1 ^ 2 / d1 + e2 ^ 2 / d2 ∧
      (q = e1 ^ 2 / d1 + e2 ^ 2 / d2 ↔
        l1 * e1 / d1 + l2 * e2 / d2 = 0) := by
  intro q
  have hA := L_OLR_A_pos d1 d2 l1 l2 hd1 hd2
  have hsq : 0 ≤ (l1 * e1 / d1 + l2 * e2 / d2) ^ 2 := sq_nonneg _
  have hdiv : 0 ≤ (l1 * e1 / d1 + l2 * e2 / d2) ^ 2 / rank1A d1 d2 l1 l2 :=
    div_nonneg hsq (le_of_lt hA)
  refine ⟨rfl, ?_, ?_⟩
  · dsimp [q]; linarith
  · constructor
    · intro heq
      dsimp [q] at heq
      have hzero : (l1 * e1 / d1 + l2 * e2 / d2) ^ 2 /
          rank1A d1 d2 l1 l2 = 0 := by linarith
      have hsq0 : (l1 * e1 / d1 + l2 * e2 / d2) ^ 2 = 0 := by
        rcases div_eq_zero_iff.mp hzero with h | h
        · exact h
        · exact absurd h (ne_of_gt hA)
      exact sq_eq_zero_iff.mp hsq0
    · intro ha
      dsimp [q]
      rw [ha]
      ring

/-- 二维 rank-1 高斯 NLL 风险（省略 `log(2π)/2`），与 `L-OLR-3/4/5` 一致。 -/
noncomputable def gaussRisk2 (r1 r2 m1 m2 d1 d2 l1 l2 : ℝ) : ℝ :=
  let e1 := r1 - m1
  let e2 := r2 - m2
  let A := rank1A d1 d2 l1 l2
  ((e1 ^ 2 / d1 + e2 ^ 2 / d2 -
      (l1 * e1 / d1 + l2 * e2 / d2) ^ 2 / A)
    + Real.log d1 + Real.log d2 + Real.log A) / 2

/-- L-OLR-6（对角嵌套）：`l1 = l2 = 0` 时 rank-1 NLL 严格退化为对角高斯风险之和。 -/
theorem L_OLR_nesting_diag (r1 r2 m1 m2 d1 d2 : ℝ) (_hd1 : 0 < d1) (_hd2 : 0 < d2) :
    gaussRisk2 r1 r2 m1 m2 d1 d2 0 0 =
      gaussRisk r1 m1 d1 + gaussRisk r2 m2 d2 := by
  unfold gaussRisk2 rank1A gaussRisk
  have hlog1 : Real.log (1 : ℝ) = 0 := Real.log_one
  simp [hlog1]
  ring

/-- 辅助：`u > 0` 时 `1 - 1/u ≤ log u`，等号 iff `u = 1`。 -/
theorem log_ge_one_sub_inv (u : ℝ) (hu : 0 < u) :
    1 - 1 / u ≤ Real.log u ∧ (Real.log u = 1 - 1 / u ↔ u = 1) := by
  have hinv : 0 < 1 / u := div_pos one_pos hu
  have h := Real.log_le_sub_one_of_pos hinv
  have hlog : Real.log (1 / u) = -Real.log u := by
    rw [one_div, Real.log_inv]
  rw [hlog] at h
  constructor
  · linarith
  · constructor
    · intro heq
      have hulog : Real.log (1 / u) = 1 / u - 1 := by linarith
      have hu1 : 1 / u = 1 := by
        by_contra hne
        have hlt := Real.log_lt_sub_one_of_pos hinv hne
        linarith
      have := (div_eq_one_iff_eq (ne_of_gt hu)).mp hu1
      exact this.symm
    · intro hu1
      subst hu1
      norm_num

/-- L-OLR-7（rank-1 白化方向的最优 NLL 增益）：
设白化残差能量 `c = ||ẽ||² ≥ 1`，rank-1 因子幅度平方 `s = ||u||² ≥ 0` 且方向与 `ẽ` 对齐时，
相对对角基线的 NLL 变化为 `Δ(c,s) = (log(1+s) - c s/(1+s))/2`。则
`log(1+s) - c s/(1+s) ≥ log c + 1 - c`，等号 iff `s = c - 1`；且 `log c + 1 - c ≤ 0`。
即最优 `s* = c - 1`（`u* = c - 1` 的因子幅度），最大 NLL 降低
`(c - 1 - log c)/2 ≥ 0`；`c ≤ 1` 时最优为 `s = 0`（不加低秩项）。 -/
theorem L_OLR_rank1_gain (c s : ℝ) (hc : 1 ≤ c) (hs : 0 ≤ s) :
    Real.log c + 1 - c ≤ Real.log (1 + s) - c * s / (1 + s) ∧
      (Real.log (1 + s) - c * s / (1 + s) = Real.log c + 1 - c ↔
        s = c - 1) ∧
      Real.log c + 1 - c ≤ 0 := by
  have hcpos : 0 < c := by linarith
  have ht : 0 < 1 + s := by linarith
  let t := 1 + s
  let u := t / c
  have hu : 0 < u := div_pos ht hcpos
  have hst : s / (1 + s) = 1 - 1 / t := by
    dsimp [t]
    field_simp [ne_of_gt ht]
    ring
  have hlogt : Real.log t = Real.log u + Real.log c := by
    have hteq : t = u * c := by
      dsimp [u]
      field_simp [ne_of_gt hcpos]
    rw [hteq, Real.log_mul (ne_of_gt hu) (ne_of_gt hcpos)]
  have hcomb : Real.log (1 + s) - c * s / (1 + s) - (Real.log c + 1 - c)
      = (Real.log u + 1 / u - 1) := by
    have h1 : Real.log (1 + s) = Real.log t := by dsimp [t]
    have hst2 : c * s / (1 + s) = c * (1 - 1 / t) := by
      rw [mul_div_assoc, hst]
    rw [h1, hlogt, hst2]
    have hu_eq : 1 / u = c / t := by
      dsimp [u]
      field_simp [ne_of_gt ht, ne_of_gt hcpos]
    rw [hu_eq]
    ring
  have hmain := log_ge_one_sub_inv u hu
  have hnonneg : 0 ≤ Real.log u + 1 / u - 1 := by linarith [hmain.1]
  have hlogc_le : Real.log c ≤ c - 1 := Real.log_le_sub_one_of_pos hcpos
  refine ⟨?_, ?_, ?_⟩
  · linarith
  · constructor
    · intro heq
      have hz : Real.log u + 1 / u - 1 = 0 := by
        have hkey : Real.log (1 + s) - c * s / (1 + s) = Real.log c + 1 - c := heq
        have := hcomb
        linarith
      have hu1 : u = 1 := hmain.2.mp (by linarith)
      have ht_eq : t = c := by
        dsimp [u] at hu1
        field_simp [ne_of_gt hcpos] at hu1
        linarith
      dsimp [t] at ht_eq
      linarith
    · intro hsc
      have ht_eq : t = c := by dsimp [t]; linarith
      have hu1 : u = 1 := by
        dsimp [u]
        rw [ht_eq]
        exact div_self (ne_of_gt hcpos)
      have hzero : Real.log u + 1 / u - 1 = 0 := by
        rw [hu1]
        norm_num
      have := hcomb
      linarith
  · linarith

/-- L-OLR-8（标量 rank-1 与零均值初值平坦点）：
对 `P=1`，rank-1 协方差 `v = d + l²` 的 NLL 关于 `l` 是偶函数（仅依赖 `l²`），
相对 `l=0` 的增量以 `u = l²/d ≥ 0` 表示：
`g(e,0,d+l²) - g(e,0,d) = (log(1+u) - (e²/d) u/(1+u))/2`。
因此 `l = 0` 处一阶变化为 0（零初始化低秩因子是平坦/鞍点，不能靠零初始化学习）。 -/
theorem L_OLR_zero_init_flat (e d l : ℝ) (hd : 0 < d) :
    gaussRisk e 0 (d + l ^ 2) - gaussRisk e 0 d
      = (Real.log (1 + l ^ 2 / d) -
          (e ^ 2 / d) * (l ^ 2 / d) / (1 + l ^ 2 / d)) / 2 ∧
      gaussRisk e 0 (d + l ^ 2) = gaussRisk e 0 (d + (-l) ^ 2) := by
  have hdne : d ≠ 0 := ne_of_gt hd
  have hfac : d + l ^ 2 = d * (1 + l ^ 2 / d) := by
    field_simp [hdne]
  have hpos : 0 < 1 + l ^ 2 / d := by
    have : 0 ≤ l ^ 2 / d := div_nonneg (sq_nonneg _) (le_of_lt hd)
    linarith
  constructor
  · unfold gaussRisk
    rw [hfac, Real.log_mul hdne (ne_of_gt hpos)]
    field_simp [hdne, ne_of_gt hpos]
    ring
  · unfold gaussRisk
    ring

/-- 八种 Rademacher 符号的平均。 -/
noncomputable def signAvg8 (f : ℝ → ℝ → ℝ → ℝ) : ℝ :=
  (f 1 1 1 + f 1 1 (-1) + f 1 (-1) 1 + f 1 (-1) (-1)
    + f (-1) 1 1 + f (-1) 1 (-1) + f (-1) (-1) 1
    + f (-1) (-1) (-1)) / 8

/-- 二维 rank-1 采样坐标 `x1 = m1 + √d1 ξ1 + l1 ξc`、`x2 = m2 + √d2 ξ2 + l2 ξc`。 -/
noncomputable def x1 (m1 d1 l1 ξ1 ξc : ℝ) : ℝ :=
  m1 + Real.sqrt d1 * ξ1 + l1 * ξc

noncomputable def x2 (m2 d2 l2 ξ2 ξc : ℝ) : ℝ :=
  m2 + Real.sqrt d2 * ξ2 + l2 * ξc

/-- L-OLR-9（Rademacher 闭式采样矩）：
`x1, x2` 对三个独立对称符号的平均给出 `E[x]=m`、
`Var(x1)=d1+l1²`、`Var(x2)=d2+l2²`、`Cov(x1,x2)=l1 l2`，
即采样协方差等于 `D + L Lᵀ`；迹 `= d1+d2+l1²+l2²`。 -/
theorem L_OLR_sample_mean_cov (m1 m2 d1 d2 l1 l2 : ℝ)
    (hd1 : 0 ≤ d1) (hd2 : 0 ≤ d2) :
    signAvg8 (fun ξ1 ξ2 ξc => x1 m1 d1 l1 ξ1 ξc) = m1 ∧
      signAvg8 (fun ξ1 ξ2 ξc => x2 m2 d2 l2 ξ2 ξc) = m2 ∧
      signAvg8 (fun ξ1 ξ2 ξc => (x1 m1 d1 l1 ξ1 ξc - m1) ^ 2) = d1 + l1 ^ 2 ∧
      signAvg8 (fun ξ1 ξ2 ξc => (x2 m2 d2 l2 ξ2 ξc - m2) ^ 2) = d2 + l2 ^ 2 ∧
      signAvg8 (fun ξ1 ξ2 ξc =>
          (x1 m1 d1 l1 ξ1 ξc - m1) * (x2 m2 d2 l2 ξ2 ξc - m2)) = l1 * l2 := by
  have hsq1 : (Real.sqrt d1) ^ 2 = d1 := Real.sq_sqrt hd1
  have hsq2 : (Real.sqrt d2) ^ 2 = d2 := Real.sq_sqrt hd2
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold signAvg8 x1
    ring
  · unfold signAvg8 x2
    ring
  · unfold signAvg8 x1
    ring_nf
    rw [hsq1]
    ring
  · unfold signAvg8 x2
    ring_nf
    rw [hsq2]
    ring
  · unfold signAvg8 x1 x2
    ring_nf

/-- L-OLR-10（采样迹正性 / 纤维非退化）：
`d1, d2 > 0` 时 `tr(D + L Lᵀ) = d1 + d2 + l1² + l2² > 0`。 -/
theorem L_OLR_trace_pos (d1 d2 l1 l2 : ℝ)
    (hd1 : 0 < d1) (hd2 : 0 < d2) :
    0 < d1 + d2 + l1 ^ 2 + l2 ^ 2 := by
  have h1 : 0 ≤ l1 ^ 2 := sq_nonneg l1
  have h2 : 0 ≤ l2 ^ 2 := sq_nonneg l2
  linarith

end SptOuFiberLowRank
