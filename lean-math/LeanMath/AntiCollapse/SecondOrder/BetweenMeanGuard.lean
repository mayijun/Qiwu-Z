import Mathlib
import LeanMath.AntiCollapse.SecondOrder.GroupedDispersion
import LeanMath.AntiCollapse.Spectral.MinimumParticipationRatio

/-! # 等长序列的 between Gram 与序列均值协方差（C609 前置）

对应 `math/dev.md` §2.2.197。C608 的 W/B 分解实测显示 token PR 塌缩集中在
between 分量（between PR/d .0172、trace 占比 .427）。本文件证明：

* **M1（等长缩放恒等式）**：当每条序列的 token 数都是同一个 `N>0` 时，
  `GroupedDispersion.between`（即 token 加权 between Gram \(B\)）等于
  \(N\) 乘以序列均值的未缩放中心 Gram
  \( \sum_g (\mu_g-\bar\mu)(\mu_g-\bar\mu)^\top \)。
  因此 `pooled_mean_pr_term` 在序列均值上的 PR 铰链与直接作用在 between Gram \(B\)
  上的 PR 铰链只差正标量 \(N\)；由既有 `MinimumParticipationRatio.scale_invariant`
  知两者零集/浓度相同（谱口径）。

不验证：PSD Gram 到特征值的谱映射（沿用既有谱口径）、非等长序列的加权差异、
FIFO 陈旧性、优化可达性或训练收益。
-/

namespace BetweenMeanGuard

open Finset BigOperators GroupedDispersion

noncomputable section

/-- **M1**：等长 `N` 序列的 between Gram = `N` × 序列均值中心 Gram。 -/
theorem between_const_eq_scaled_meanGram
    {G d : ℕ} (hG : 0 < G) (N : ℕ) (hN : 0 < N)
    (μ : Fin G → Fin d → ℝ) (p q : Fin d) :
    between (fun _ : Fin G => N) (Finset.univ : Finset (Fin G)) μ p q
      = (N : ℝ) * ∑ g : Fin G,
          (μ g p - (∑ h : Fin G, μ h p) / (G : ℝ))
            * (μ g q - (∑ h : Fin G, μ h q) / (G : ℝ)) := by
  have hGne : (G : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hG
  have hNne : (N : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hN
  unfold between betweenAt blockMean totalN
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hsum_p : ∑ g : Fin G, (N : ℝ) * μ g p = (N : ℝ) * ∑ g : Fin G, μ g p := by
    rw [Finset.mul_sum]
  have hsum_q : ∑ g : Fin G, (N : ℝ) * μ g q = (N : ℝ) * ∑ g : Fin G, μ g q := by
    rw [Finset.mul_sum]
  have hden : (G : ℝ) * (N : ℝ) ≠ 0 := mul_ne_zero hGne hNne
  have hmean_p :
      (∑ g : Fin G, (N : ℝ) * μ g p) / ((G : ℝ) * (N : ℝ))
        = (∑ h : Fin G, μ h p) / (G : ℝ) := by
    rw [hsum_p]
    field_simp [hGne, hNne]
  have hmean_q :
      (∑ g : Fin G, (N : ℝ) * μ g q) / ((G : ℝ) * (N : ℝ))
        = (∑ h : Fin G, μ h q) / (G : ℝ) := by
    rw [hsum_q]
    field_simp [hGne, hNne]
  rw [hmean_p, hmean_q]
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro g _
  ring

end

end BetweenMeanGuard
