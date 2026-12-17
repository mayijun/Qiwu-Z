import Mathlib
import LeanMath.AntiCollapse.SecondOrder.GroupedDispersion
import LeanMath.AntiCollapse.Spectral.MinimumParticipationRatio

/-! # 跨样本窗口总协方差 PR 守卫（C608 前置）

对应 `math/dev.md` §2.2.196。C607 的每样本 PR 铰链只约束单样本 `within` 浓度，
而全局 token 协方差按既有 `GroupedDispersion.totalAt_global_eq_within_add_between`
（M25.1）分解为 `W + B`。本文件证明：

* **W1（within 浓度不蕴含总浓度，谱反例）**：各样本 `within` 谱各向同性
  `(σ,…,σ)` 时 `PR=d≥r`、铰链为零；只要再把 between 能量 `b` 集中在单一坐标上
  （总谱 `(σ+b,σ,…,σ)`），总 `PR=(dσ+b)^2/(dσ^2+2σb+b^2)` 可严格小于 `r`
  （`b=4drσ` 足够）。因此仅约束每样本 PR 的铰链不能作为全局 token PR 证书。
* **W2（单样本 between 精确为零）**：只有一条序列时 `between` 恒 0，`B=1` 的单个
  microbatch 看不到跨样本 between 分量；跨样本窗口（≥2 条完整序列）才能估计它
  （窗口合并的精确性复用 `GroupedDispersion` 的 M25.3–M25.5）。

不验证：PSD Gram 到特征值的谱映射（本文件沿用既有 `MinimumParticipationRatio`
的有限谱口径）、有限样本估计偏差、FIFO 陈旧性、优化可达性、CE/训练收益、语义对齐
或收敛，也不证明 `r` 的选择最优。所有边界见 `math/dev.md` §2.2.196。
-/

namespace WindowTotalCovariance

open Finset BigOperators GroupedDispersion MinimumParticipationRatio

noncomputable section

/-! ## 1. 谱反例：within 铰链为零但总谱铰链为正 -/

/-- 各向同性 within 谱：所有坐标都是 `σ`。 -/
def iso {d : ℕ} (σ : ℝ) : Fin d → ℝ := fun _ => σ

/-- 仅在坐标 `i0` 叠加 between 能量 `b` 后的总谱。 -/
def rankOneShift {d : ℕ} (i0 : Fin d) (σ b : ℝ) : Fin d → ℝ :=
  fun i => if i = i0 then σ + b else σ

theorem T_iso {d : ℕ} (σ : ℝ) : T (iso (d := d) σ) = (d : ℝ) * σ := by
  unfold T iso
  simp

theorem S_iso {d : ℕ} (σ : ℝ) : S (iso (d := d) σ) = (d : ℝ) * σ ^ 2 := by
  unfold S iso
  simp

theorem participationRatio_iso {d : ℕ} (σ : ℝ) (hσ : σ ≠ 0) :
    participationRatio (iso (d := d) σ) = (d : ℝ) := by
  unfold participationRatio
  rw [T_iso, S_iso]
  field_simp [hσ]

theorem T_rankOneShift {d : ℕ} (i0 : Fin d) (σ b : ℝ) :
    T (rankOneShift i0 σ b) = (d : ℝ) * σ + b := by
  unfold T rankOneShift
  have hsplit :
      ∑ i : Fin d, (if i = i0 then σ + b else σ)
        = ∑ i : Fin d, σ + ∑ i : Fin d, (if i = i0 then b else 0) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    split_ifs <;> ring
  rw [hsplit]
  simp

theorem S_rankOneShift {d : ℕ} (i0 : Fin d) (σ b : ℝ) :
    S (rankOneShift i0 σ b) = (d : ℝ) * σ ^ 2 + 2 * σ * b + b ^ 2 := by
  unfold S rankOneShift
  have hsplit :
      ∑ i : Fin d, (if i = i0 then σ + b else σ) ^ 2
        = ∑ i : Fin d, σ ^ 2
          + ∑ i : Fin d, (if i = i0 then (σ + b) ^ 2 - σ ^ 2 else 0) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    split_ifs <;> ring
  rw [hsplit]
  have hdelta : ∑ i : Fin d, (if i = i0 then (σ + b) ^ 2 - σ ^ 2 else (0 : ℝ))
      = (σ + b) ^ 2 - σ ^ 2 := by
    simp
  rw [hdelta]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

theorem participationRatio_rankOneShift {d : ℕ} (i0 : Fin d) (σ b : ℝ) :
    participationRatio (rankOneShift i0 σ b)
      = ((d : ℝ) * σ + b) ^ 2 / ((d : ℝ) * σ ^ 2 + 2 * σ * b + b ^ 2) := by
  unfold participationRatio
  rw [T_rankOneShift, S_rankOneShift]

/-- 取 `σ=1`、`b=4dr` 时，总谱的 PR 严格小于 `r`。 -/
theorem rankOneShift_pr_lt_of_scale
    {d : ℕ} (hd : 0 < d) (r : ℝ) (hr : 2 ≤ r) (hdr : r ≤ (d : ℝ)) :
    participationRatio (rankOneShift (⟨0, hd⟩ : Fin d) 1 (4 * (d : ℝ) * r)) < r := by
  rw [participationRatio_rankOneShift]
  have hdR : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
  have hrpos : (0 : ℝ) < r := by linarith
  have hbpos : (0 : ℝ) < 4 * (d : ℝ) * r := by positivity
  have hdenpos : (0 : ℝ) < (d : ℝ) * (1 : ℝ) ^ 2
      + 2 * (1 : ℝ) * (4 * (d : ℝ) * r) + (4 * (d : ℝ) * r) ^ 2 := by positivity
  rw [div_lt_iff₀ hdenpos]
  have hdr0 : (0 : ℝ) ≤ (d : ℝ) - r := by linarith
  -- 目标等价于 (d+b)^2 < r*(d+2b+b^2)，即 (r-1)b^2 + 2(r-d)b + d(r-d) > 0。
  nlinarith [sq_nonneg ((d : ℝ) - r), sq_nonneg (4 * (d : ℝ) * r),
    mul_nonneg hdr0 (sq_nonneg (4 * (d : ℝ) * r - (d : ℝ)))]

theorem loss_pos_of_pr_lt {d : ℕ} {r : ℝ} (hr : 0 < r) (lam : Fin d → ℝ)
    (hT : 0 < T lam) (hpr : participationRatio lam < r) : 0 < loss r lam := by
  have hnonneg : 0 ≤ loss r lam := loss_nonneg r lam
  have hne : loss r lam ≠ 0 := by
    intro h0
    have hge := (loss_eq_zero_iff_pr_ge r hr lam hT).mp h0
    linarith
  exact lt_of_le_of_ne hnonneg (Ne.symm hne)

/-- **W1（谱反例）**：存在各向同性 within 谱使 `PR=d≥r`、PR 铰链为零，但加入
单坐标 between 能量后总谱 `PR<r`、铰链严格为正。 -/
theorem exists_within_hinge_zero_total_hinge_pos
    {d : ℕ} (hd : 0 < d) (r : ℝ) (hr : 1 < r) (h2r : 2 ≤ r)
    (hdr : r ≤ (d : ℝ)) :
    ∃ (i0 : Fin d) (σ b : ℝ),
      0 < σ ∧ 0 < b ∧
      loss r (iso (d := d) σ) = 0 ∧
      participationRatio (rankOneShift i0 σ b) < r ∧
      0 < loss r (rankOneShift i0 σ b) := by
  refine ⟨⟨0, hd⟩, 1, 4 * (d : ℝ) * r, by norm_num, ?_, ?_, ?_, ?_⟩
  · have hdR : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
    positivity
  · have hpr : r ≤ participationRatio (iso (d := d) (1 : ℝ)) := by
      rw [participationRatio_iso (1 : ℝ) (by norm_num)]
      exact hdr
    have hT : 0 < T (iso (d := d) (1 : ℝ)) := by
      rw [T_iso]
      have hdR : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
      positivity
    exact (loss_eq_zero_iff_pr_ge r (by linarith) _ hT).mpr hpr
  · exact rankOneShift_pr_lt_of_scale hd r h2r hdr
  · have hdR : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
    have hT : 0 < T (rankOneShift (⟨0, hd⟩ : Fin d) 1 (4 * (d : ℝ) * r)) := by
      rw [T_rankOneShift]; positivity
    exact loss_pos_of_pr_lt (by linarith) _ hT
      (rankOneShift_pr_lt_of_scale hd r h2r hdr)

/-! ## 2. 单样本 between 恒为零（跨样本估计的必要性） -/

/-- **W2**：只有一条序列时，按全局加权均值的 between 离差恒为 0。 -/
theorem between_single_group_zero {d : ℕ} (N : Fin 1 → ℕ) (hN : 0 < N 0)
    (μ : Fin 1 → Fin d → ℝ) (p q : Fin d) :
    between N (Finset.univ : Finset (Fin 1)) μ p q = 0 := by
  unfold between betweenAt blockMean totalN
  have hNne : (N 0 : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hN
  simp only [Fin.sum_univ_one]
  field_simp [hNne]
  ring

end

end WindowTotalCovariance
