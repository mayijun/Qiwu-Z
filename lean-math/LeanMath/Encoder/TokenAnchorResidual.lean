import Mathlib

/-! # 冻结 token 锚 + 有界残差（§2.2.96）

C338 §3.6/§3.7 的两臂只差图像 lr、其余（数据/切分/seed/100 步/每 25 步重拟合 P）
全同：lr `2e-5` 时 test .6133→.6328（+1.95pp）、PR/d .1292→.1296；lr `2e-4` 时
test .6133→.6003（−1.30pp）、PR/d .1292→.0561（−57%）。refit 已消掉读出映射失配，
所以差异只能来自 token 几何。本文件固定“锚 + 有界残差”最小可证边界：

1. `proj_norm_le`：径向投影后残差范数 ≤ ε（球不变性）；
2. `lse_lipschitz`：有限非空指数和的对数对 max 范数 1-Lipschitz；
3. `readout_lipschitz`：逐 token 内积扰动 ≤ Cε ⇒ 读出变化 ≤ Cε；
4. `margin_certificate`：锚 margin > 2B 的候选对不可能翻转；
5. `pr_lower_of_bounds` / `pr_lower_of_eigen_bounds`：PR/d 的标量夹层。

不验证：Weyl 特征值扰动本身（作为假设）、优化收敛、投影后残差仍是任务下降方向、
ε 内存在正增益、锚对未见词/组的迁移、解码器受益、Weyl 界的紧性。
-/

namespace TokenAnchorResidual

open Finset
open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 逐 token 径向投影：`x ↦ min 1 (ε / ‖x‖) • x`。 -/
noncomputable def proj (ε : ℝ) (x : E) : E := min 1 (ε / ‖x‖) • x

/-- P0：token 软权为 0 的 token 收不到任务梯度（读出的选择退化）。

读出的逐 token 梯度形如 \(\sum_k \alpha_{jk}\,c_k\)（\(c_k=(p_k-\delta_{yk})\,P^\top w_k\)）。
若某 token 在全部候选上的软权为 0，则其梯度恒为 0；注意 valid token 的 softmax 严格正，
严格零只发生在被 mask 的 token 上，真正生效的是下面 `token_grad_abs_le` 的定量版：
软权指数小时梯度也指数小，损失**实际不约束**未被选中的 token，因此防塌缩需要外生几何。 -/
theorem token_grad_zero_of_weight_zero {J K : Type*} [Fintype K]
    (alpha : J → K → ℝ) (coef : K → ℝ) (j : J)
    (h : ∀ k, alpha j k = 0) :
    ∑ k, alpha j k * coef k = 0 := by
  simp [h]

/-- P0 的定量版：软权 ≤ η、系数有界 C 时，逐 token 梯度 ≤ |K|·η·C。 -/
theorem token_grad_abs_le {J K : Type*} [Fintype K]
    (alpha : J → K → ℝ) (coef : K → ℝ) (j : J) {η C : ℝ}
    (ha : ∀ k, 0 ≤ alpha j k) (hη : ∀ k, alpha j k ≤ η) (hc : ∀ k, |coef k| ≤ C) :
    |∑ k, alpha j k * coef k| ≤ (Fintype.card K : ℝ) * η * C := by
  calc |∑ k, alpha j k * coef k| ≤ ∑ k, |alpha j k * coef k| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _k : K, η * C := by
        refine Finset.sum_le_sum fun k _ => ?_
        rw [abs_mul, abs_of_nonneg (ha k)]
        exact mul_le_mul (hη k) (hc k) (abs_nonneg _) (le_trans (ha k) (hη k))
    _ = (Fintype.card K : ℝ) * η * C := by
        rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
        ring

/-- P1：`ε ≥ 0` 时投影落在半径 `ε` 的球内。 -/
theorem proj_norm_le {ε : ℝ} (hε : 0 ≤ ε) (x : E) : ‖proj ε x‖ ≤ ε := by
  have hc0 : 0 ≤ min 1 (ε / ‖x‖) :=
    le_min zero_le_one (div_nonneg hε (norm_nonneg x))
  rw [proj, norm_smul, Real.norm_eq_abs, abs_of_nonneg hc0]
  rcases eq_or_ne ‖x‖ 0 with hx | hx
  · simp [hx, hε]
  · have hxpos : 0 < ‖x‖ := lt_of_le_of_ne (norm_nonneg x) (Ne.symm hx)
    by_cases hle : ε / ‖x‖ ≤ 1
    · rw [min_eq_right hle, div_mul_cancel₀ _ hx]
    · have hlt : 1 ≤ ε / ‖x‖ := (not_le.mp hle).le
      rw [min_eq_left hlt, one_mul]
      simpa using (le_div_iff₀ hxpos).mp hlt

/-- P2 的标量核心：两个有限非空指数和的对数之差不超过 max 范数差。 -/
theorem lse_lipschitz {ι : Type*} [Fintype ι] [Nonempty ι] (a b : ι → ℝ) {M : ℝ}
    (h : ∀ i, |a i - b i| ≤ M) :
    |Real.log (∑ i, Real.exp (a i)) - Real.log (∑ i, Real.exp (b i))| ≤ M := by
  have hpos : ∀ f : ι → ℝ, 0 < ∑ i, Real.exp (f i) := fun f =>
    Finset.sum_pos (fun i _ => Real.exp_pos (f i)) Finset.univ_nonempty
  have key : ∀ f g : ι → ℝ, (∀ i, |f i - g i| ≤ M) →
      Real.log (∑ i, Real.exp (f i)) ≤ Real.log (∑ i, Real.exp (g i)) + M := by
    intro f g hfg
    have hsum : ∑ i, Real.exp (f i) ≤ Real.exp M * ∑ i, Real.exp (g i) := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      have hi : f i ≤ g i + M := by
        have := (abs_sub_le_iff.mp (hfg i)).1
        linarith
      calc Real.exp (f i) ≤ Real.exp (g i + M) := Real.exp_le_exp.mpr hi
        _ = Real.exp M * Real.exp (g i) := by rw [Real.exp_add, mul_comm]
    have hlog := Real.log_le_log (hpos f) hsum
    rw [Real.log_mul (Real.exp_ne_zero M) (ne_of_gt (hpos g)), Real.log_exp] at hlog
    linarith
  refine abs_sub_le_iff.mpr ⟨?_, ?_⟩
  · linarith [key a b h]
  · have h' : ∀ i, |b i - a i| ≤ M := by
      intro i
      rw [abs_sub_comm]
      exact h i
    linarith [key b a h']

/-- P2：读出（logsumexp 形式）在有界残差下的 Lipschitz 界。 -/
theorem readout_lipschitz {ι : Type*} [Fintype ι] [Nonempty ι]
    (P : E →L[ℝ] E) (w : E) (s s0 : ι → E) {ε C τ : ℝ}
    (hτ : 0 < τ) (h : ∀ j, |⟪P (s j), w⟫_ℝ - ⟪P (s0 j), w⟫_ℝ| ≤ C * ε) :
    |τ * Real.log (∑ j, Real.exp (⟪P (s j), w⟫_ℝ / τ))
      - τ * Real.log (∑ j, Real.exp (⟪P (s0 j), w⟫_ℝ / τ))| ≤ C * ε := by
  have hM : ∀ j, |⟪P (s j), w⟫_ℝ / τ - ⟪P (s0 j), w⟫_ℝ / τ| ≤ C * ε / τ := by
    intro j
    rw [div_sub_div_same, abs_div, abs_of_pos hτ]
    exact div_le_div_of_nonneg_right (h j) hτ.le
  have hb := lse_lipschitz (fun j => ⟪P (s j), w⟫_ℝ / τ)
    (fun j => ⟪P (s0 j), w⟫_ℝ / τ) hM
  calc |τ * Real.log (∑ j, Real.exp (⟪P (s j), w⟫_ℝ / τ))
        - τ * Real.log (∑ j, Real.exp (⟪P (s0 j), w⟫_ℝ / τ))|
      = τ * |Real.log (∑ j, Real.exp (⟪P (s j), w⟫_ℝ / τ))
        - Real.log (∑ j, Real.exp (⟪P (s0 j), w⟫_ℝ / τ))| := by
        rw [← mul_sub, abs_mul, abs_of_pos hτ]
    _ ≤ τ * (C * ε / τ) := mul_le_mul_of_nonneg_left hb hτ.le
    _ = C * ε := by field_simp

/-- P3：锚 margin 超过两倍读出误差界时，预测不可能翻转。 -/
theorem margin_certificate {uy ul uy0 ul0 B : ℝ}
    (hy : |uy - uy0| ≤ B) (hl : |ul - ul0| ≤ B) (h0 : 2 * B < uy0 - ul0) :
    ul < uy := by
  have hy' : uy0 - B ≤ uy := by
    have := (abs_sub_le_iff.mp hy).2
    linarith
  have hl' : ul ≤ ul0 + B := by
    have := (abs_sub_le_iff.mp hl).1
    linarith
  linarith

/-- P4 的标量夹层：分子有下界、分母有上界时，PR/d 有下界。 -/
theorem pr_lower_of_bounds {A A0 B B0 d : ℝ} (hd : 0 < d) (hA0 : 0 ≤ A0)
    (hA : A0 ≤ A) (hB : 0 < B) (hB0 : B ≤ B0) :
    A0 ^ 2 / (d * B0) ≤ A ^ 2 / (d * B) := by
  have hA2 : A0 ^ 2 ≤ A ^ 2 := by nlinarith
  have hdB : d * B ≤ d * B0 := mul_le_mul_of_nonneg_left hB0 (le_of_lt hd)
  have hd0 : (0 : ℝ) < d * B := mul_pos hd hB
  have hd0' : (0 : ℝ) < d * B0 := mul_pos hd (lt_of_lt_of_le hB hB0)
  gcongr

/-- P4：把 Weyl 夹层（作为假设：`0 ≤ Σλ − dη`）代入标量夹层。 -/
theorem pr_lower_of_eigen_bounds {ι : Type*} [Fintype ι] [Nonempty ι]
    (lam : ι → ℝ) (eta : ℝ) (hlam : ∀ i, 0 ≤ lam i) (heta : 0 ≤ eta)
    (hB : 0 < ∑ i, (lam i) ^ 2)
    (hpos : 0 ≤ ∑ i, lam i - (Fintype.card ι : ℝ) * eta) :
    (∑ i, lam i - (Fintype.card ι : ℝ) * eta) ^ 2 /
        ((Fintype.card ι : ℝ) * ∑ i, (lam i + eta) ^ 2)
      ≤ (∑ i, lam i) ^ 2 / ((Fintype.card ι : ℝ) * ∑ i, (lam i) ^ 2) := by
  have hd : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hA : ∑ i, lam i - (Fintype.card ι : ℝ) * eta ≤ ∑ i, lam i := by
    have hnn : 0 ≤ (Fintype.card ι : ℝ) * eta := mul_nonneg (le_of_lt hd) heta
    linarith
  have hB0 : ∑ i, (lam i) ^ 2 ≤ ∑ i, (lam i + eta) ^ 2 := by
    refine Finset.sum_le_sum fun i _ => ?_
    have h1 : 0 ≤ lam i := hlam i
    nlinarith
  exact pr_lower_of_bounds hd hpos hA hB hB0

end TokenAnchorResidual
