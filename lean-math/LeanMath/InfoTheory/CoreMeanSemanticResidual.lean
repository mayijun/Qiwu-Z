import Mathlib
import LeanMath.InfoTheory.NormalizedMeanResidual

/-!
# 核心均值语义残差（Core-Mean Semantic Residual, CORE-MS，DEV §2.2.287）

设在线 encoder core 的 token 输出为 `u_i`（`i : Fin n`），其 token 均值为
`c = tokenMean u`，零和残差为 `r_i = tokenResidual u i`。当前默认配方中语义均值
通道由 SAP 分支 `s` 给出，`Z_i = sg(s) + r_i`；core 均值 `c` 既不在 `Z` 中，
也不接收任何损失的梯度。候选结构加入每模态零初始化线性映射 `W`，令

`s⁺ = s + W c`,  `Z_i = sg(s⁺) + r_i`,

且 RTA 损失仍读取 attached `s⁺`（非 RTA 损失只看到 `sg(s⁺)`）。

本文件只证明有限维内积空间中的确定代数性质：
- core 均值通道 `c` 与零和残差通道 `r` 的和正交、能量可加；
- `W = 0` 时 `s⁺ = s`（初始化严格退化为旧语义通道），且 `Z` 的 token 均值精确
  等于 `s⁺`，残差逐 token 不变；
- 二次 RTA 损失的展开恒等式：`W = 0` 时损失与 `c` 无关（旧结构 core 均值通道
  无 RTA 梯度）；`W ≠ 0` 时损失通过 `W c` 依赖 `c`；并给出 `W = 0` 处一阶项
  `2 wt ⟪s - g, W c⟫` 的展开，且当 `s ≠ g` 且 `c ≠ 0` 时存在使该一阶项为正的
  秩一线性映射 `W`。

不形式化：Adam/AdamW 更新动力学、权重衰减、有限步后 `W` 是否学到有效方向、
core 容量/优化难易、语义检索/反坍缩/decoder 源消费/seed 稳健性或 GPU 性能。
-/

namespace CoreMeanSemanticResidual

open scoped InnerProductSpace BigOperators
open NormalizedMeanResidual

noncomputable section

variable {E : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- core token 输出的均值通道 `c = tokenMean u`。 -/
def coreMean {n : ℕ} (hn : 0 < n) (u : Fin n → E) : E := tokenMean hn u

/-- core token 输出的零和残差通道 `r_i = u_i - c`。 -/
def coreResidual {n : ℕ} (hn : 0 < n) (u : Fin n → E) : Fin n → E :=
  tokenResidual hn u

/-- 加入 core 均值残差映射后的语义均值：`s⁺ = s + W c`。 -/
def semMean (W : E →L[ℝ] E) (s c : E) : E := s + W c

/-- 候选输出 token：语义均值广播 + core 零和残差。 -/
def zTokens {n : ℕ} (hn : 0 < n) (W : E →L[ℝ] E) (s : E)
    (u : Fin n → E) : Fin n → E :=
  fun i => semMean W s (coreMean hn u) + coreResidual hn u i

/-- 旧结构（SAP 语义通道，不含 core 均值项）：`Z_i = s + r_i`。 -/
def zTokensCtrl {n : ℕ} (hn : 0 < n) (s : E) (u : Fin n → E) : Fin n → E :=
  fun i => s + coreResidual hn u i

/-- 二次 RTA 损失（`wt` 为标量权重，例如 `1/(2d)`），输入为语义均值 `sm`。 -/
def rtaLoss (wt : ℝ) (sm g : E) : ℝ := wt * ‖sm - g‖ ^ 2

theorem sum_coreResidual_zero {n : ℕ} (hn : 0 < n) (u : Fin n → E) :
    ∑ i : Fin n, coreResidual hn u i = 0 :=
  sum_tokenResidual_zero hn u

theorem coreMean_inner_residual_sum_zero {n : ℕ} (hn : 0 < n) (u : Fin n → E) :
    ∑ i : Fin n, ⟪coreMean hn u, coreResidual hn u i⟫_ℝ = 0 := by
  unfold coreMean coreResidual
  have h : ∑ i : Fin n, ⟪tokenMean hn u, tokenResidual hn u i⟫_ℝ
      = ⟪tokenMean hn u, ∑ i : Fin n, tokenResidual hn u i⟫_ℝ := by
    rw [inner_sum]
  rw [h, sum_tokenResidual_zero hn u]
  simp

theorem token_energy_split {n : ℕ} (hn : 0 < n) (u : Fin n → E) :
    ∑ i : Fin n, ‖u i‖ ^ 2
      = (n : ℝ) * ‖coreMean hn u‖ ^ 2
        + ∑ i : Fin n, ‖coreResidual hn u i‖ ^ 2 := by
  have hdecomp : ∀ i : Fin n, u i = coreMean hn u + coreResidual hn u i := by
    intro i
    unfold coreMean coreResidual tokenResidual
    abel
  simp_rw [hdecomp]
  have hcross :
      ∑ i : Fin n, ⟪coreMean hn u, coreResidual hn u i⟫_ℝ = 0 :=
    coreMean_inner_residual_sum_zero hn u
  have h2 : ∑ i : Fin n, 2 * ⟪coreMean hn u, coreResidual hn u i⟫_ℝ = 0 := by
    rw [← Finset.mul_sum, hcross, mul_zero]
  have hsum_const : ∑ _i : Fin n, ‖coreMean hn u‖ ^ 2
      = (n : ℝ) * ‖coreMean hn u‖ ^ 2 := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    exact (Nat.cast_smul_eq_nsmul ℝ n (‖coreMean hn u‖ ^ 2)).symm
  have hexp : ∀ i : Fin n,
      ‖coreMean hn u + coreResidual hn u i‖ ^ 2
        = ‖coreMean hn u‖ ^ 2
          + 2 * ⟪coreMean hn u, coreResidual hn u i⟫_ℝ
          + ‖coreResidual hn u i‖ ^ 2 := by
    intro i
    exact norm_add_sq_real (coreMean hn u) (coreResidual hn u i)
  simp_rw [hexp, Finset.sum_add_distrib]
  rw [h2, hsum_const, add_zero]

theorem tokenMean_const_add {n : ℕ} (hn : 0 < n) (m : E) (r : Fin n → E)
    (hr : ∑ i : Fin n, r i = 0) :
    tokenMean hn (fun i => m + r i) = m := by
  unfold tokenMean
  rw [Finset.sum_add_distrib]
  have hsum_m : ∑ _i : Fin n, m = (n : ℝ) • m := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    exact (Nat.cast_smul_eq_nsmul ℝ n m).symm
  rw [hsum_m, hr, add_zero, smul_smul]
  have hnpos : (n : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hn)
  have : (n : ℝ)⁻¹ * (n : ℝ) = 1 := inv_mul_cancel₀ hnpos
  rw [this, one_smul]

theorem zTokens_mean {n : ℕ} (hn : 0 < n) (W : E →L[ℝ] E) (s : E)
    (u : Fin n → E) :
    tokenMean hn (zTokens hn W s u) = semMean W s (coreMean hn u) := by
  exact tokenMean_const_add hn (semMean W s (coreMean hn u))
    (coreResidual hn u) (sum_coreResidual_zero hn u)

theorem semMean_zero (s c : E) : semMean (0 : E →L[ℝ] E) s c = s := by
  simp [semMean]

theorem zTokens_zero_eq_ctrl {n : ℕ} (hn : 0 < n) (s : E) (u : Fin n → E) :
    zTokens hn (0 : E →L[ℝ] E) s u = zTokensCtrl hn s u := by
  funext i
  simp [zTokens, zTokensCtrl, semMean]

theorem zTokens_residual_eq_core {n : ℕ} (hn : 0 < n) (W : E →L[ℝ] E) (s : E)
    (u : Fin n → E) :
    tokenResidual hn (zTokens hn W s u) = coreResidual hn u := by
  funext i
  unfold tokenResidual
  rw [zTokens_mean hn W s u]
  simp [zTokens, coreResidual]

theorem rtaLoss_zero_W_indep_c {n : ℕ} (hn : 0 < n) (wt : ℝ) (s g : E)
    (u : Fin n → E) :
    rtaLoss wt (semMean (0 : E →L[ℝ] E) s (coreMean hn u)) g
      = rtaLoss wt s g := by
  simp [rtaLoss, semMean]

theorem rta_loss_expand (wt : ℝ) (s g x : E) :
    rtaLoss wt (s + x) g
      = wt * (‖s - g‖ ^ 2 + 2 * ⟪s - g, x⟫_ℝ + ‖x‖ ^ 2) := by
  unfold rtaLoss
  have hrew : s + x - g = (s - g) + x := by abel
  rw [hrew, norm_add_sq_real]

theorem exists_W_first_order_pos (s g c : E) (hs : s ≠ g) (hc : c ≠ 0) :
    ∃ W : E →L[ℝ] E, 0 < ⟪s - g, W c⟫_ℝ := by
  refine ⟨ContinuousLinearMap.smulRight (innerSL ℝ c) (s - g), ?_⟩
  have hsc : s - g ≠ 0 := sub_ne_zero.mpr hs
  have hinner : ⟪s - g, (ContinuousLinearMap.smulRight (innerSL ℝ c) (s - g)) c⟫_ℝ
      = ⟪c, c⟫_ℝ * ⟪s - g, s - g⟫_ℝ := by
    simp [ContinuousLinearMap.smulRight, innerSL, inner_smul_right]
  rw [hinner]
  have h1 : 0 < ⟪c, c⟫_ℝ := by
    rw [real_inner_self_eq_norm_sq]
    exact pow_pos (norm_pos_iff.mpr hc) 2
  have h2 : 0 < ⟪s - g, s - g⟫_ℝ := by
    rw [real_inner_self_eq_norm_sq]
    exact pow_pos (norm_pos_iff.mpr hsc) 2
  exact mul_pos h1 h2

end

end CoreMeanSemanticResidual
