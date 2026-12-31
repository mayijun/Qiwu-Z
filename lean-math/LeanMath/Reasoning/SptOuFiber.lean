import Mathlib

/-!
# SPT 闭式 OU 平稳高斯纤维头（L-OU-*）

本文件形式化 §2.2.333（以及 `docs/z-spt-submersion-noise-session.md` §4.3）中
连续细节 fiber 的闭式 OU 平稳高斯模型的代数核心。边界见文末。
-/

namespace SptOuFiber

/-- 单点高斯负对数似然风险（忽略常数 `log (2π)/2`）。 -/
noncomputable def gaussRisk (r m v : ℝ) : ℝ :=
  ((r - m) ^ 2 / v + Real.log v) / 2

/-- L-OU-1（均值最优）：固定 `v > 0` 时，高斯风险在 `m = r` 取最小值，
且与任意 `m` 的差为 `(r - m)^2 / (2 v) ≥ 0`，等号当且仅当 `m = r`。 -/
theorem L_OU_mean_opt (r m v : ℝ) (hv : 0 < v) :
    gaussRisk r r v + (r - m) ^ 2 / (2 * v) = gaussRisk r m v ∧
      gaussRisk r r v ≤ gaussRisk r m v ∧
      (gaussRisk r r v = gaussRisk r m v ↔ m = r) := by
  have hvne : v ≠ 0 := ne_of_gt hv
  have hdiff : gaussRisk r m v = gaussRisk r r v + (r - m) ^ 2 / (2 * v) := by
    unfold gaussRisk
    field_simp [hvne]
    ring
  have hnonneg : 0 ≤ (r - m) ^ 2 / (2 * v) := by
    apply div_nonneg (sq_nonneg _)
    linarith
  refine ⟨hdiff.symm, ?_, ?_⟩
  · rw [hdiff]
    linarith
  · constructor
    · intro heq
      rw [hdiff] at heq
      have hz : (r - m) ^ 2 / (2 * v) = 0 := by linarith
      have hpos : 0 < 2 * v := by linarith
      have hsq : (r - m) ^ 2 = 0 := by
        rcases div_eq_zero_iff.mp hz with h | h
        · exact h
        · exact absurd h (ne_of_gt hpos)
      have hrm : r - m = 0 := sq_eq_zero_iff.mp hsq
      linarith
    · intro hm
      subst hm
      rfl

/-- L-OU-2（AM-GM / 方差最优）：若 `c > 0, v > 0`，则
`1 + log c ≤ c / v + log v`，等号当且仅当 `v = c`。 -/
theorem L_OU_amgm (c v : ℝ) (hc : 0 < c) (hv : 0 < v) :
    1 + Real.log c ≤ c / v + Real.log v ∧
      (c / v + Real.log v = 1 + Real.log c ↔ v = c) := by
  have hu : 0 < c / v := div_pos hc hv
  have hlog : Real.log (c / v) ≤ c / v - 1 :=
    Real.log_le_sub_one_of_pos hu
  have hlogc : Real.log c = Real.log (c / v) + Real.log v := by
    rw [Real.log_div (ne_of_gt hc) (ne_of_gt hv)]
    ring
  constructor
  · linarith
  · constructor
    · intro heq
      have hzero : c / v - 1 - Real.log (c / v) = 0 := by
        rw [hlogc] at heq
        linarith
      have hu1 : c / v = 1 := by
        by_contra hne
        have hlt := Real.log_lt_sub_one_of_pos hu hne
        linarith
      have := (div_eq_one_iff_eq (ne_of_gt hv)).mp hu1
      linarith
    · intro hvc
      subst v
      have hcv : c / c = 1 := div_self (ne_of_gt hc)
      rw [hcv]

/-- L-OU-3（单点 NLL 下界与方差最优）：
对 `c = (r - m)^2 > 0`，`gaussRisk r m v ≥ (1 + log c)/2`，
等号当且仅当 `v = c`。 -/
theorem L_OU_nll_bound (r m v : ℝ) (hv : 0 < v)
    (hc : 0 < (r - m) ^ 2) :
    (1 + Real.log ((r - m) ^ 2)) / 2 ≤ gaussRisk r m v ∧
      (gaussRisk r m v = (1 + Real.log ((r - m) ^ 2)) / 2 ↔
        v = (r - m) ^ 2) := by
  have h := L_OU_amgm ((r - m) ^ 2) v hc hv
  constructor
  · unfold gaussRisk
    linarith [h.1]
  · constructor
    · intro heq
      unfold gaussRisk at heq
      have hzero :
          ((r - m) ^ 2 / v + Real.log v) - (1 + Real.log ((r - m) ^ 2)) = 0 := by
        linarith
      exact h.2.mp (by linarith)
    · intro hvc
      unfold gaussRisk
      rw [hvc]
      have hcv : (r - m) ^ 2 / (r - m) ^ 2 = 1 :=
        div_self (ne_of_gt hc)
      rw [hcv]

/-- L-OU-4（不可预测零均值细节的 MSE 端点边界）：
对 `n` 个有限残差 `r : Fin n → ℝ`，若 `Σ_i r_i = 0`，则对任意常值预测 `m`，
`Σ_i (r_i - m)^2 / n = Σ_i r_i^2 / n + m^2 ≥ Σ_i r_i^2 / n`，等号仅在 `m = 0`。 -/
theorem L_OU_unpredictable_mse {n : ℕ} (hn : 0 < n) (r : Fin n → ℝ)
    (hmean : ∑ i, r i = 0) (m : ℝ) :
    (∑ i, (r i - m) ^ 2) / n = (∑ i, r i ^ 2) / n + m ^ 2 ∧
      (∑ i, r i ^ 2) / n ≤ (∑ i, (r i - m) ^ 2) / n ∧
      ((∑ i, (r i - m) ^ 2) / n = (∑ i, r i ^ 2) / n ↔ m = 0) := by
  have hnreal : (n : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hn)
  have hsum : ∑ i, (r i - m) ^ 2 = (∑ i, r i ^ 2) + (n : ℝ) * m ^ 2 := by
    have hterm : ∀ i, (r i - m) ^ 2 = r i ^ 2 - 2 * m * r i + m ^ 2 := by
      intro i; ring
    simp_rw [hterm]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
    have h1 : ∑ i, 2 * m * r i = 2 * m * ∑ i, r i := by
      rw [Finset.mul_sum]
    have h2 : ∑ i : Fin n, m ^ 2 = (n : ℝ) * m ^ 2 := by
      simp
    rw [h1, h2, hmean]
    ring
  have hdiv : (∑ i, (r i - m) ^ 2) / n = (∑ i, r i ^ 2) / n + m ^ 2 := by
    rw [hsum]
    field_simp [hnreal]
  refine ⟨hdiv, ?_, ?_⟩
  · rw [hdiv]
    have : 0 ≤ m ^ 2 := sq_nonneg m
    linarith
  · constructor
    · intro heq
      rw [hdiv] at heq
      have hz : m ^ 2 = 0 := by linarith
      exact sq_eq_zero_iff.mp hz
    · intro hm
      subst hm
      rw [hdiv]
      ring_nf

/-- L-OU-5（闭式采样矩与纤维非退化）：对 Rademacher 纤维噪声 `ξ = ±1`，
`r± = m ± √v`（`v ≥ 0`）的平均为 `m`、平均平方偏差为 `v`、
平均二阶矩为 `m^2 + v`；`m = 0 ∧ 0 < v` 时平均二阶矩严格为正。 -/
theorem L_OU_sample_moments (m v : ℝ) (hv : 0 ≤ v) :
    let s := fun ξ : ℝ => m + Real.sqrt v * ξ
    ((s 1 + s (-1)) / 2 = m) ∧
      ((s 1 - m) ^ 2 + (s (-1) - m) ^ 2) / 2 = v ∧
      ((s 1) ^ 2 + (s (-1)) ^ 2) / 2 = m ^ 2 + v ∧
      (m = 0 → 0 < v → 0 < ((s 1) ^ 2 + (s (-1)) ^ 2) / 2) := by
  intro s
  have hsq : (Real.sqrt v) ^ 2 = v := Real.sq_sqrt hv
  have hplus_sq : (m + Real.sqrt v * 1) ^ 2 =
      m ^ 2 + 2 * m * Real.sqrt v + v := by
    calc (m + Real.sqrt v * 1) ^ 2 = m ^ 2 + 2 * m * Real.sqrt v + (Real.sqrt v) ^ 2 := by
          ring
      _ = m ^ 2 + 2 * m * Real.sqrt v + v := by rw [hsq]
  have hminus_sq : (m + Real.sqrt v * (-1)) ^ 2 =
      m ^ 2 - 2 * m * Real.sqrt v + v := by
    calc (m + Real.sqrt v * (-1)) ^ 2 = m ^ 2 - 2 * m * Real.sqrt v + (Real.sqrt v) ^ 2 := by
          ring
      _ = m ^ 2 - 2 * m * Real.sqrt v + v := by rw [hsq]
  have hsq1 : (m + Real.sqrt v * 1 - m) ^ 2 = v := by
    calc (m + Real.sqrt v * 1 - m) ^ 2 = (Real.sqrt v) ^ 2 := by ring
      _ = v := hsq
  have hsq2 : (m + Real.sqrt v * (-1) - m) ^ 2 = v := by
    calc (m + Real.sqrt v * (-1) - m) ^ 2 = (-Real.sqrt v) ^ 2 := by ring
      _ = (Real.sqrt v) ^ 2 := by ring
      _ = v := hsq
  refine ⟨?_, ?_, ?_, ?_⟩
  · dsimp [s]; ring
  · dsimp [s]
    rw [hsq1, hsq2]
    ring
  · dsimp [s]
    rw [hplus_sq, hminus_sq]
    ring
  · intro hm hvp
    dsimp [s]
    rw [hplus_sq, hminus_sq]
    subst hm
    linarith

/-- L-OU-6（零均值头恒等）：均值为 0 时确定性均值修正为 0，
基座输出 `base` 保持恒等路径。 -/
theorem L_OU_zero_mean_identity (base : ℝ) :
    base + 0 = base := by ring

end SptOuFiber
