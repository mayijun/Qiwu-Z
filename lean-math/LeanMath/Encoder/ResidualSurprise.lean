import Mathlib
import LeanMath.Encoder.TargetLogitMargin

/-! # 预测残差的噪声底、上下文可约性与记忆门控

对应 `math/dev.md` §2.2.66（C279）。本文件只验证可在有限实数代数内表述的边界：

1. 固定上下文后，常数预测的 MSE 等于目标组内方差加预测—组均值偏差平方；
2. 用同一批残差的逐坐标二阶矩白化并评分，平均分恒等于坐标数 `d`。
   这是“同窗自确认”恒等式，说明必须按序列/窗口切出校准集与评分集；
3. 预测器类扩大时，oracle 的下确界风险不增。它不说明有限模型、SGD 或
   某个固定 checkpoint 的实际残差会下降；
4. 可约性 `1 - e_more_context / e_less_context` 的符号与范围；
5. 非负记忆门控在不可约（`rho <= 0`）时精确为零，在 `rho > 0` 时为正。

不证明：真实残差高斯、卡方期望、`Sigma(c)` 可由对角二阶矩一致估计、
token 行是独立样本、跨窗口方向稳定、更多掩码上下文一定改善预测、
SGD/Adam 收敛、语义可学习性、记忆写入收益或 DDP/checkpoint 语义。
-/

namespace ResidualSurprise

open BigOperators Finset

noncomputable section

/-- 有限非空总体的算术均值；`n=0` 时定义为 0，但相关定理要求 `n≠0`。 -/
def mean1 {n : ℕ} (y : Fin n → ℝ) : ℝ :=
  (∑ i, y i) / (n : ℝ)

/-- 均值离差之和为零。 -/
theorem sum_sub_mean1_eq_zero {n : ℕ} (hn : n ≠ 0) (y : Fin n → ℝ) :
    ∑ i, (y i - mean1 y) = 0 := by
  have hnR : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  simp only [nsmul_eq_mul]
  unfold mean1
  field_simp [hnR]
  ring

/-- 固定上下文、固定标量预测 `p` 时，MSE 分解为目标组内方差与偏差平方。
`y i` 是同一条件组的有限样本；这不是跨任意预测器的一般偏差—方差定理。 -/
theorem const_pred_mse_eq_variance_add_bias_sq {n : ℕ}
    (hn : n ≠ 0) (p : ℝ) (y : Fin n → ℝ) :
    (∑ i, (p - y i) ^ 2) / (n : ℝ)
      = (∑ i, (y i - mean1 y) ^ 2) / (n : ℝ)
        + (p - mean1 y) ^ 2 := by
  have hnR : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  have hcross : ∑ i, 2 * (p - mean1 y) * (mean1 y - y i) = 0 := by
    have hzero : ∑ i, (mean1 y - y i) = 0 := by
      have hneg : ∑ i, (mean1 y - y i) = -∑ i, (y i - mean1 y) := by
        rw [← Finset.sum_neg_distrib]
        apply Finset.sum_congr rfl
        intro i _
        ring
      rw [hneg, sum_sub_mean1_eq_zero hn y, neg_zero]
    rw [← Finset.mul_sum, hzero, mul_zero]
  have hpoint : ∀ i,
      (p - y i) ^ 2
        = (y i - mean1 y) ^ 2 + (p - mean1 y) ^ 2
          + 2 * (p - mean1 y) * (mean1 y - y i) := by
    intro i
    ring
  calc
    (∑ i, (p - y i) ^ 2) / (n : ℝ)
        = (∑ i, ((y i - mean1 y) ^ 2 + (p - mean1 y) ^ 2
            + 2 * (p - mean1 y) * (mean1 y - y i))) / (n : ℝ) := by
          congr 1
          apply Finset.sum_congr rfl
          intro i _
          exact hpoint i
    _ = ((∑ i, (y i - mean1 y) ^ 2)
          + (n : ℝ) * (p - mean1 y) ^ 2) / (n : ℝ) := by
          rw [Finset.sum_add_distrib, Finset.sum_add_distrib,
            Finset.sum_const, Finset.card_univ, Fintype.card_fin,
            hcross]
          simp only [nsmul_eq_mul]
          ring
    _ = (∑ i, (y i - mean1 y) ^ 2) / (n : ℝ)
          + (p - mean1 y) ^ 2 := by
          field_simp [hnR]

/-- 逐坐标未中心化二阶矩。它是残差尺度的经验估计，不是条件方差的无偏估计。 -/
def secondMoment {n d : ℕ} (r : Fin n → Fin d → ℝ) (j : Fin d) : ℝ :=
  (∑ i, r i j ^ 2) / (n : ℝ)

/-- 单个残差向量的对角白化二次型；`v j <= 0` 时没有定义良好的噪声尺度。 -/
def coordScore {d : ℕ} (v r : Fin d → ℝ) : ℝ :=
  ∑ j, r j ^ 2 / v j

/-- 有限总体的平均白化得分。 -/
def populationScore {n d : ℕ}
    (r : Fin n → Fin d → ℝ) (v : Fin d → ℝ) : ℝ :=
  (∑ i, coordScore v (r i)) / (n : ℝ)

/-- 同一批残差既估计 `v` 又被评分时，平均得分恒为 `d`。
因此“得分没有升高”不能作为不存在系统性偏差或噪声已被正确建模的证据。 -/
theorem in_sample_whitened_score_eq_dim {n d : ℕ}
    (hn : n ≠ 0) (r : Fin n → Fin d → ℝ)
    (hv : ∀ j, 0 < secondMoment r j) :
    populationScore r (secondMoment r) = (d : ℝ) := by
  have hnR : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  have hterm : ∀ j,
      (∑ i, r i j ^ 2) / secondMoment r j = (n : ℝ) := by
    intro j
    have hvj : secondMoment r j ≠ 0 := ne_of_gt (hv j)
    have hsum : (∑ i, r i j ^ 2) ≠ 0 := by
      intro hzero
      apply hvj
      unfold secondMoment
      rw [hzero]
      simp
    unfold secondMoment
    field_simp [hnR, hsum]
  calc
    populationScore r (secondMoment r)
        = (∑ j, ((∑ i, r i j ^ 2) / secondMoment r j)) / (n : ℝ) := by
          unfold populationScore coordScore
          rw [Finset.sum_comm]
          congr 1
          apply Finset.sum_congr rfl
          intro j _
          rw [Finset.sum_div]
    _ = (∑ _j : Fin d, (n : ℝ)) / (n : ℝ) := by
          congr 1
          apply Finset.sum_congr rfl
          intro j _
          exact hterm j
    _ = (d : ℝ) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
          simp only [nsmul_eq_mul]
          field_simp [hnR]

/-- 给定损失函数 `L`，预测器集合 `P` 的 oracle 下确界风险。 -/
def oracleRisk {α : Type*} (L : α → ℝ) (P : Set α) : ℝ :=
  sInf (L '' P)

/-- 上下文/假设类扩张只保证 **oracle 下确界风险** 不增。
`P ⊆ Q` 可解释为更多可见 token、更长记忆或更大的假设类；
不保证当前固定预测器、有限训练或单次前向的残差下降。 -/
theorem oracleRisk_le_of_subset {α : Type*}
    (L : α → ℝ) (hL : ∀ p, 0 ≤ L p)
    {P Q : Set α} (hPQ : P ⊆ Q) (hP : P.Nonempty) :
    oracleRisk L Q ≤ oracleRisk L P := by
  have hb : BddBelow (L '' Q) := by
    refine ⟨0, ?_⟩
    intro x hx
    rcases hx with ⟨p, _, rfl⟩
    exact hL p
  exact csInf_le_csInf hb (hP.image L) (Set.image_mono hPQ)

/-- 可约性得分：`e_more` 是更多上下文的残差能量，`e_less` 是较少上下文的能量。 -/
def reducibility (e_more e_less : ℝ) : ℝ :=
  1 - e_more / e_less

theorem reducibility_pos_iff {e_more e_less : ℝ} (hless : 0 < e_less) :
    0 < reducibility e_more e_less ↔ e_more < e_less := by
  unfold reducibility
  constructor
  · intro h
    have hratio : e_more / e_less < 1 := by linarith
    have := (div_lt_one hless).mp hratio
    linarith
  · intro h
    have hratio : e_more / e_less < 1 := (div_lt_one hless).mpr h
    linarith

theorem reducibility_zero_iff {e_more e_less : ℝ} (hless : 0 < e_less) :
    reducibility e_more e_less = 0 ↔ e_more = e_less := by
  unfold reducibility
  constructor
  · intro h
    have hratio : e_more / e_less = 1 := by linarith
    have hmul := congrArg (fun x => x * e_less) hratio
    field_simp [ne_of_gt hless] at hmul
    linarith
  · intro h
    rw [h, div_self (ne_of_gt hless)]
    norm_num

theorem reducibility_le_one {e_more e_less : ℝ}
    (hmore : 0 ≤ e_more) (hless : 0 < e_less) :
    reducibility e_more e_less ≤ 1 := by
  unfold reducibility
  have hratio : 0 ≤ e_more / e_less := div_nonneg hmore hless.le
  linarith

/-- 连续记忆权重：惊奇因子严格为正，可约性只允许正部分进入权重。 -/
def memoryGate (β τ s ρ : ℝ) : ℝ :=
  TargetLogitMargin.softplus (β * (s - τ)) * max ρ 0

theorem memoryGate_nonneg (β τ s ρ : ℝ) :
    0 ≤ memoryGate β τ s ρ := by
  unfold memoryGate
  exact mul_nonneg (le_of_lt (TargetLogitMargin.softplus_pos _)) (le_max_right ρ 0)

/-- 没有观察到正的上下文可约性时，记忆权重精确为零。 -/
theorem memoryGate_zero_of_rho_nonpos (β τ s : ℝ) {ρ : ℝ} (hρ : ρ ≤ 0) :
    memoryGate β τ s ρ = 0 := by
  unfold memoryGate
  rw [max_eq_right hρ]
  ring

/-- `ρ>0` 时，有限 `s,τ,β` 下的 softplus 因子仍严格为正，因此门控为正。
这不是“高惊奇硬阈值”，低惊奇只会得到较小权重。 -/
theorem memoryGate_pos_of_rho_pos (β τ s : ℝ) {ρ : ℝ} (hρ : 0 < ρ) :
    0 < memoryGate β τ s ρ := by
  unfold memoryGate
  rw [max_eq_left hρ.le]
  exact mul_pos (TargetLogitMargin.softplus_pos _) hρ

end

end ResidualSurprise
