import Mathlib
import LeanMath.AntiCollapse.SecondOrder.GroupedDispersion
import LeanMath.AntiCollapse.Spectral.EmaSpectralGuard

/-! # 共训 PR 守卫的图像等权充分统计量与 EMA 有效样本（C630 前置）

对应 `math/dev.md` §2.2.201。这里证明两个有限样本代数事实：

* **A1（任意 token 数的图像等权分解）**：每张图权重 `1/G`、图内每个 token 权重
  `1/(G*N_g)` 时，总离差精确等于「图内平均离差 + 图像均值间离差」。不要求各图
  token 数相同；图内残差和为零使交叉项消失。
* **A2（等长时恢复旧 token 等权 Gram）**：所有 `N_g=N` 时，旧的全 token 拼接
  `C_old` 等于 `N*G*C_A`。结合既有 `loss_scale_invariant`，PR 铰链在两种记账下
  同零集；矩阵到特征值的映射和浮点求和顺序不在本证明内。
* **B1（EMA 一阶窗口匹配）**：`β=2/(K+1)` 时稳态有效行数 `(2-β)/β=K`。这只是
  权重和的匹配，不声称 EMA 与 FIFO 同分布、同梯度或同训练轨迹。

不验证：EMA 有限时间 `n_eff` 的单调性、非平稳漂移、DDP、checkpoint、优化可达性、
小 batch 训练稳定性或任何实验收益。
-/

namespace CoTrainAdaptiveFIFO

open Finset BigOperators GroupedDispersion MinimumParticipationRatio

noncomputable section

/-- 图像等权、图内 token 等权的总离差 `C_A`（逐坐标双线性形式）。 -/
def imageWeightedTotal {G d : ℕ} (N : Fin G → ℕ)
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) (p q : Fin d) : ℝ :=
  let μ := groupMean x
  let c : Fin d → ℝ := fun r => (∑ g : Fin G, μ g r) / (G : ℝ)
  (1 / (G : ℝ)) * ∑ g : Fin G, (1 / (N g : ℝ)) *
    ∑ i : Fin (N g), (x g i p - c p) * (x g i q - c q)

/-- **A1**：任意正 `N_g` 下，图像等权总离差 = 平均图内 Gram + 图像均值间 Gram。 -/
theorem imageWeightedTotal_eq_within_add_between
    {G d : ℕ} (hG : 0 < G) (N : Fin G → ℕ)
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (hN : ∀ g, 0 < N g) (p q : Fin d) :
    imageWeightedTotal N x p q =
      (1 / (G : ℝ)) * ∑ g : Fin G, groupGram x g p q / (N g : ℝ)
      + (1 / (G : ℝ)) * ∑ g : Fin G,
          (groupMean x g p - (∑ h : Fin G, groupMean x h p) / (G : ℝ))
            * (groupMean x g q - (∑ h : Fin G, groupMean x h q) / (G : ℝ)) := by
  have hGne : (G : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hG
  let μ := groupMean x
  let c : Fin d → ℝ := fun r => (∑ g : Fin G, μ g r) / (G : ℝ)
  have hgroup : ∀ g : Fin G,
      ∑ i : Fin (N g), (x g i p - c p) * (x g i q - c q)
        = groupGram x g p q + (N g : ℝ) * (μ g p - c p) * (μ g q - c q) := by
    intro g
    have hne : (Finset.univ : Finset (Fin (N g))).Nonempty :=
      ⟨⟨0, hN g⟩, Finset.mem_univ _⟩
    have hres := group_residual_sum_zero x g (hN g) p
    have hresq := group_residual_sum_zero x g (hN g) q
    have hshift := CumulativeMemory.sum_mul_shift_center
      (Finset.univ : Finset (Fin (N g))) (fun i => x g i p) (fun i => x g i q)
      (groupMean x g p) (groupMean x g q) (c p) (c q)
    simp only [Finset.card_univ, Fintype.card_fin] at hshift
    rw [hres, hresq] at hshift
    simpa [μ, groupGram] using hshift
  unfold imageWeightedTotal
  dsimp only
  calc
    (1 / (G : ℝ)) * ∑ g : Fin G, (1 / (N g : ℝ)) *
        ∑ i : Fin (N g), (x g i p - (∑ h : Fin G, groupMean x h p) / (G : ℝ))
          * (x g i q - (∑ h : Fin G, groupMean x h q) / (G : ℝ))
        = (1 / (G : ℝ)) * ∑ g : Fin G,
            ((1 / (N g : ℝ)) * groupGram x g p q
              + (μ g p - c p) * (μ g q - c q)) := by
          congr 1
          apply Finset.sum_congr rfl
          intro g _
          rw [hgroup g, mul_add]
          have hNg : (N g : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt (hN g)
          field_simp [hNg]
    _ = (1 / (G : ℝ)) * ∑ g : Fin G, groupGram x g p q / (N g : ℝ)
          + (1 / (G : ℝ)) * ∑ g : Fin G, (μ g p - c p) * (μ g q - c q) := by
          rw [Finset.sum_add_distrib, mul_add]
          apply congrArg₂ (fun a b => a + b)
          · congr 1
            apply Finset.sum_congr rfl
            intro g _
            ring
          · rfl
    _ = _ := by rfl

/-- 等长时常数 `N` 的图像均值等于旧 token 加权全局均值。 -/
theorem constant_N_blockMean_eq_imageMean
    {G d : ℕ} (hG : 0 < G) (N : ℕ) (hN : 0 < N)
    (μ : Fin G → Fin d → ℝ) (p : Fin d) :
    blockMean (fun _ : Fin G => N) Finset.univ μ p
      = (∑ g : Fin G, μ g p) / (G : ℝ) := by
  have hGne : (G : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hG
  have hNne : (N : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hN
  unfold blockMean totalN
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [← Finset.mul_sum]
  field_simp [hGne, hNne]

/-- 常数 `N` 时，between Gram 就是 `N` 倍图像均值的未缩放中心 Gram。 -/
theorem between_const_N_eq_N_mul_meanGram
    {G d : ℕ} (hG : 0 < G) (N : ℕ) (hN : 0 < N)
    (μ : Fin G → Fin d → ℝ) (p q : Fin d) :
    between (fun _ : Fin G => N) Finset.univ μ p q
      = N * ∑ g : Fin G,
          (μ g p - (∑ h : Fin G, μ h p) / (G : ℝ))
            * (μ g q - (∑ h : Fin G, μ h q) / (G : ℝ)) := by
  have hGne : (G : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hG
  have hNne : (N : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hN
  rw [between, betweenAt, constant_N_blockMean_eq_imageMean hG N hN μ p,
    constant_N_blockMean_eq_imageMean hG N hN μ q]
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro g _
  ring

/-- **A2**：等长 `N>0` 时，旧 token 等权总离差等于 `N*G*C_A`。 -/
theorem totalAt_eq_NG_imageWeightedTotal_of_constant_N
    {G d : ℕ} (hG : 0 < G) (N : ℕ) (hN : 0 < N)
    (x : (g : Fin G) → Fin N → Fin d → ℝ) (p q : Fin d) :
    totalAt x Finset.univ
        (blockMean (fun _ : Fin G => N) Finset.univ (groupMean x)) p q
      = (N : ℝ) * (G : ℝ) * imageWeightedTotal (fun _ : Fin G => N) x p q := by
  have hGne : (G : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hG
  have hNne : (N : ℝ) ≠ 0 := by exact_mod_cast ne_of_gt hN
  have hNpos : 0 < totalN (fun _ : Fin G => N) (Finset.univ : Finset (Fin G)) := by
    unfold totalN
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    positivity
  have hM := totalAt_global_eq_within_add_between x
    (Finset.univ : Finset (Fin G)) (fun _ _ => hN) hNpos p q
  rw [hM]
  rw [imageWeightedTotal_eq_within_add_between hG (fun _ : Fin G => N) x
    (fun _ => hN) p q]
  rw [between_const_N_eq_N_mul_meanGram hG N hN (groupMean x) p q]
  simp only [within]
  have hsumdiv : ∑ g : Fin G, groupGram x g p q / (N : ℝ)
      = (∑ g : Fin G, groupGram x g p q) / (N : ℝ) := by
    rw [Finset.sum_div]
  rw [hsumdiv, mul_add]
  congr 1
  · field_simp [hGne, hNne]
  · field_simp [hGne]
    apply Finset.sum_congr rfl
    intro g _
    ring

/-- **B1**：`β=2/(K+1)` 时稳态有效图像行数 `(2-β)/β` 恰为 `K`。 -/
theorem ema_effective_rows_beta_match (K : ℝ) (hK : 1 < K) :
    (2 - (2 / (K + 1))) / (2 / (K + 1)) = K := by
  have hden : K + 1 ≠ 0 := by linarith
  have hbeta : 2 / (K + 1) ≠ 0 := by positivity
  field_simp [hden, hbeta]
  ring

end

end CoTrainAdaptiveFIFO
