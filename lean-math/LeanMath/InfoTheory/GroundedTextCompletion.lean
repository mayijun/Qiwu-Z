import Mathlib
import LeanMath.InfoTheory.DataProcessing
import LeanMath.InfoTheory.MaskedTokenConditionalCE

/-!
# 图像接地的文本补全（grounded prefix→suffix）：条件信息分解、源必要性与共享 reader 加权
（DEV §2.2.315）

对应 `math/dev.md` §2.2.315。本文件只证明有限字母表上的条件熵/条件 CE 代数与标量二次
风险命题；不证明 SGD 收敛、真实数据分布假设、生成质量、T2I/CM 改善或端到端训练收益。

## 记号

`P : ι → κ → γ → ℝ` 是 `(S, P, I)` 的有限联合分布：`S` 后缀 token、`P` 前缀、`I` 图像，
分量非负且总和为 1。边缘 `margSP`（`(S,P)`）、`margSI`（`(S,I)`）、`margSPI`（`(S,(P,I))`）。
条件熵复用 `Shannon.condEntropyYX`，信息增益：

- `gainI P = I(S;I|P) = H(S|P) − H(S|P,I)`（图像接地增益）；
- `gainP P = I(S;P|I) = H(S|I) − H(S|P,I)`（给定图像的前缀增益）；
- `gainText P = I(S;P) = H(S) − H(S|P)`（纯文本前缀增益；P013 v2 文本端点目标）；
- `gainImg P = I(S;I) = H(S) − H(S|I)`。

## 命题清单

- G1（信息分解）：
  - `gainI_nonneg` / `gainP_nonneg` / `gainText_nonneg` / `gainImg_nonneg`：四个增益非负；
  - `gain_chain_rules`：`I(S;P,I) = I(S;P) + I(S;I|P) = I(S;I) + I(S;P|I)`；
  - `gainI_eq_sum_fiberKL`：严格正分布下 `I(S;I|P) = ∑_{p,i} q(p,i) KL(p_{S|p,i} ‖ p_{S|p})`；
  - `gainI_eq_zero_iff_cond_equal`：`I(S;I|P)=0 ↔ ∀ p i, p_{S|p,i} = p_{S|p}`（图像条件无关）；
  - `gainI_pos_of_cond_diff` / `gainI_eq_zero_of_cond_indep`：严格正判据与条件独立退化；
  - `strictWitness_gainI_pos` / `nullWitness_gainI_zero`：有限严格/零 witness。
- G2（条件 CE 地板与忽略图像退化）：
  - `condEntropyYX_le_condCE` / `condCE_at_true`：条件 CE 的下界是条件熵，真条件分布取等；
  - `grounded_ignore_equals_ungrounded`：忽略图像的 grounded 预测器 CE 等于 ungrounded CE；
  - `image_ignoring_ge_floor`：忽略图像者风险 ≥ `H(S|P) = H(S|P,I) + I(S;I|P)`。
- G3（共享 reader 残差的加权二次风险）：
  - `G3_weighted_decomp` / `G3_weighted_opt`：加权风险配方差与唯一最小步；
  - `G3_grounded_residual` / `G3_i2t_residual`：两项任务残差误差闭式；
  - `G3_grounded_residual_decreases` / `G3_i2t_residual_increases`：`w_g` 增大时的单调性；
  - `G3_step_monotone` / `G3_aligned_step`：共享步随 `w_g` 单调；两任务位移一致时无冲突；
  - `G3_null_grounding_shrinks_step`：零接地位移时 `w_g` 把共享步拉向 0（干扰 I2T）。

## 不证边界

不证：CE 景观精确等于二次代理；SGD 在有限步达到最优；真实数据满足有限分布/严格正假设；
门控或任务上下文可学；生成质量/语义正确性；I2T/T2I/CM 端点改善；反塌缩或 B=1 稳定性。
-/

namespace GroundedTextCompletion

open scoped BigOperators
open Shannon MaskedTokenConditionalCE PredictabilityFiberConditionalLikelihood

set_option linter.unusedSectionVars false

/-! ## 1. 边缘、条件分布与信息增益定义 -/

section InfoDecomp

variable {ι κ γ : Type*} [Fintype ι] [Fintype κ] [Fintype γ]
  [Nonempty ι] [Nonempty γ] [DecidableEq ι] [DecidableEq κ] [DecidableEq γ]

/-- `(S,P)` 边缘：`margSP P (s,p) = ∑_i P s p i`。 -/
noncomputable def margSP (P : ι → κ → γ → ℝ) : ι × κ → ℝ :=
  fun q => ∑ i : γ, P q.1 q.2 i

/-- `(S,I)` 边缘：`margSI P (s,i) = ∑_p P s p i`。 -/
noncomputable def margSI (P : ι → κ → γ → ℝ) : ι × γ → ℝ :=
  fun q => ∑ p : κ, P q.1 p q.2

/-- `(S,(P,I))` 联合：`margSPI P (s,(p,i)) = P s p i`。 -/
noncomputable def margSPI (P : ι → κ → γ → ℝ) : ι × (κ × γ) → ℝ :=
  fun q => P q.1 q.2.1 q.2.2

/-- `S` 边缘。 -/
noncomputable def margS (P : ι → κ → γ → ℝ) : ι → ℝ :=
  fun s => ∑ p : κ, ∑ i : γ, P s p i

/-- `(P,I)` 联合边缘。 -/
noncomputable def margPI (P : ι → κ → γ → ℝ) : κ → γ → ℝ :=
  fun p i => ∑ s : ι, P s p i

/-- `P` 边缘。 -/
noncomputable def margP (P : ι → κ → γ → ℝ) : κ → ℝ :=
  fun p => ∑ s : ι, ∑ i : γ, P s p i

/-- 给定 `(P=p, I=i)` 时 `S` 的条件分布。 -/
noncomputable def condS_given_PI (P : ι → κ → γ → ℝ) (p : κ) (i : γ) : ι → ℝ :=
  fun s => P s p i / margPI P p i

/-- 给定 `P=p` 时 `S` 的条件分布。 -/
noncomputable def condS_given_P (P : ι → κ → γ → ℝ) (p : κ) : ι → ℝ :=
  fun s => (∑ i : γ, P s p i) / margP P p

/-- 给定 `I=i` 时 `S` 的条件分布。 -/
noncomputable def condS_given_I (P : ι → κ → γ → ℝ) (i : γ) : ι → ℝ :=
  fun s => (∑ p : κ, P s p i) / (∑ s' : ι, ∑ p : κ, P s' p i)

/-- `H(S|P)`。 -/
noncomputable def H_SP (P : ι → κ → γ → ℝ) : ℝ := condEntropyYX (margSP P)

/-- `H(S|P,I)`。 -/
noncomputable def H_SPI (P : ι → κ → γ → ℝ) : ℝ := condEntropyYX (margSPI P)

/-- `H(S|I)`。 -/
noncomputable def H_SI (P : ι → κ → γ → ℝ) : ℝ := condEntropyYX (margSI P)

/-- `H(S)`。 -/
noncomputable def H_S (P : ι → κ → γ → ℝ) : ℝ := entropy (margS P)

/-- 图像接地增益 `I(S;I|P) = H(S|P) − H(S|P,I)`。 -/
noncomputable def gainI (P : ι → κ → γ → ℝ) : ℝ := H_SP P - H_SPI P

/-- 给定图像的前缀增益 `I(S;P|I) = H(S|I) − H(S|P,I)`。 -/
noncomputable def gainP (P : ι → κ → γ → ℝ) : ℝ := H_SI P - H_SPI P

/-- 纯文本前缀增益 `I(S;P) = H(S) − H(S|P)`（P013 v2 文本端点）。 -/
noncomputable def gainText (P : ι → κ → γ → ℝ) : ℝ := H_S P - H_SP P

/-- 图像边际增益 `I(S;I) = H(S) − H(S|I)`。 -/
noncomputable def gainImg (P : ι → κ → γ → ℝ) : ℝ := H_S P - H_SI P

/-- 联合增益 `I(S;P,I) = H(S) − H(S|P,I)`。 -/
noncomputable def gainJoint (P : ι → κ → γ → ℝ) : ℝ := H_S P - H_SPI P

/-! ### 边缘求和与 coarsening 恒等式 -/

lemma sum_margSPI_eq (P : ι → κ → γ → ℝ) :
    ∑ z : ι × (κ × γ), margSPI P z = ∑ s : ι, ∑ p : κ, ∑ i : γ, P s p i := by
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro s _
  rw [Fintype.sum_prod_type]
  rfl

lemma sum_margSP_eq (P : ι → κ → γ → ℝ) :
    ∑ z : ι × κ, margSP P z = ∑ s : ι, ∑ p : κ, ∑ i : γ, P s p i := by
  rw [Fintype.sum_prod_type]
  rfl

lemma sum_margSI_eq (P : ι → κ → γ → ℝ) :
    ∑ z : ι × γ, margSI P z = ∑ s : ι, ∑ p : κ, ∑ i : γ, P s p i := by
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro s _
  rw [Finset.sum_comm]
  rfl

lemma sum_margS_eq (P : ι → κ → γ → ℝ) :
    ∑ s : ι, margS P s = ∑ s : ι, ∑ p : κ, ∑ i : γ, P s p i := by
  rfl

lemma marginalX_margSP (P : ι → κ → γ → ℝ) : marginalX (margSP P) = margS P := by
  funext s
  rfl

lemma marginalX_margSI (P : ι → κ → γ → ℝ) : marginalX (margSI P) = margS P := by
  funext s
  simp only [marginalX, margSI, margS]
  rw [Finset.sum_comm]

lemma marginalY_margSP (P : ι → κ → γ → ℝ) (p : κ) :
    marginalY (margSP P) p = margP P p := by
  rfl

lemma marginalY_margSPI (P : ι → κ → γ → ℝ) (p : κ) (i : γ) :
    marginalY (margSPI P) (p, i) = margPI P p i := by
  rfl

lemma fiberMerge_fst_margSPI (P : ι → κ → γ → ℝ) :
    fiberMerge (Prod.fst : κ × γ → κ) (margSPI P) = margSP P := by
  funext q
  simp only [fiberMerge, margSPI, margSP]
  rw [Fintype.sum_prod_type]
  rw [Finset.sum_eq_single q.2]
  · simp
  · intro p _ hp
    simp [hp]
  · intro h
    exact absurd (Finset.mem_univ q.2) h

lemma fiberMerge_snd_margSPI (P : ι → κ → γ → ℝ) :
    fiberMerge (Prod.snd : κ × γ → γ) (margSPI P) = margSI P := by
  funext q
  simp only [fiberMerge, margSPI, margSI]
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro p _
  rw [Finset.sum_eq_single q.2]
  · simp
  · intro i _ hi
    simp [hi]
  · intro h
    exact absurd (Finset.mem_univ q.2) h

/-! ### G1a：四个增益非负 -/

theorem gainI_nonneg (P : ι → κ → γ → ℝ)
    (h0 : ∀ s p i, 0 ≤ P s p i)
    (hsum : ∑ s : ι, ∑ p : κ, ∑ i : γ, P s p i = 1) :
    0 ≤ gainI P := by
  unfold gainI H_SP H_SPI
  have hp0 : ∀ z : ι × (κ × γ), 0 ≤ margSPI P z := fun z => h0 z.1 z.2.1 z.2.2
  have hsum' : ∑ z : ι × (κ × γ), margSPI P z = 1 := by
    rw [sum_margSPI_eq]; exact hsum
  have hle := condEntropyYX_coarsening (Prod.fst : κ × γ → κ) (margSPI P) hp0 hsum'
  rw [fiberMerge_fst_margSPI] at hle
  linarith

theorem gainP_nonneg (P : ι → κ → γ → ℝ)
    (h0 : ∀ s p i, 0 ≤ P s p i)
    (hsum : ∑ s : ι, ∑ p : κ, ∑ i : γ, P s p i = 1) :
    0 ≤ gainP P := by
  unfold gainP H_SI H_SPI
  have hp0 : ∀ z : ι × (κ × γ), 0 ≤ margSPI P z := fun z => h0 z.1 z.2.1 z.2.2
  have hsum' : ∑ z : ι × (κ × γ), margSPI P z = 1 := by
    rw [sum_margSPI_eq]; exact hsum
  have hle := condEntropyYX_coarsening (Prod.snd : κ × γ → γ) (margSPI P) hp0 hsum'
  rw [fiberMerge_snd_margSPI] at hle
  linarith

theorem gainText_nonneg (P : ι → κ → γ → ℝ)
    (h0 : ∀ s p i, 0 ≤ P s p i)
    (hsum : ∑ s : ι, ∑ p : κ, ∑ i : γ, P s p i = 1) :
    0 ≤ gainText P := by
  unfold gainText H_S H_SP
  have hp0 : ∀ z : ι × κ, 0 ≤ margSP P z := fun z =>
    Finset.sum_nonneg (fun i _ => h0 z.1 z.2 i)
  have hsum' : ∑ z : ι × κ, margSP P z = 1 := by
    rw [sum_margSP_eq]; exact hsum
  have hmi := mutualInformation_nonneg (margSP P) hp0 hsum'
  have hchain := entropy_marginalX_eq_mutualInformation_add_condEntropyYX (margSP P)
  rw [marginalX_margSP] at hchain
  linarith

theorem gainImg_nonneg (P : ι → κ → γ → ℝ)
    (h0 : ∀ s p i, 0 ≤ P s p i)
    (hsum : ∑ s : ι, ∑ p : κ, ∑ i : γ, P s p i = 1) :
    0 ≤ gainImg P := by
  unfold gainImg H_S H_SI
  have hp0 : ∀ z : ι × γ, 0 ≤ margSI P z := fun z =>
    Finset.sum_nonneg (fun p _ => h0 z.1 p z.2)
  have hsum' : ∑ z : ι × γ, margSI P z = 1 := by
    rw [sum_margSI_eq]; exact hsum
  have hmi := mutualInformation_nonneg (margSI P) hp0 hsum'
  have hchain := entropy_marginalX_eq_mutualInformation_add_condEntropyYX (margSI P)
  rw [marginalX_margSI] at hchain
  linarith

/-- G1a 汇总：四个信息增益均非负。 -/
theorem gains_nonneg (P : ι → κ → γ → ℝ)
    (h0 : ∀ s p i, 0 ≤ P s p i)
    (hsum : ∑ s : ι, ∑ p : κ, ∑ i : γ, P s p i = 1) :
    0 ≤ gainI P ∧ 0 ≤ gainP P ∧ 0 ≤ gainText P ∧ 0 ≤ gainImg P :=
  ⟨gainI_nonneg P h0 hsum, gainP_nonneg P h0 hsum,
   gainText_nonneg P h0 hsum, gainImg_nonneg P h0 hsum⟩

/-- G1b：链式法则 `I(S;P,I) = I(S;P) + I(S;I|P) = I(S;I) + I(S;P|I)`。 -/
theorem gain_chain_rules (P : ι → κ → γ → ℝ) :
    gainJoint P = gainText P + gainI P ∧
    gainJoint P = gainImg P + gainP P := by
  unfold gainJoint gainText gainI gainImg gainP
  constructor <;> ring

/-! ### G1c：严格正分布下接地增益 = 期望 KL -/

lemma teacherEntropy_eq_entropy (t : ι → ℝ) : teacherEntropy t = entropy t := by
  unfold teacherEntropy entropy
  rw [← Finset.sum_neg_distrib]
  apply Finset.sum_congr rfl
  intro s _
  rw [Real.negMulLog]
  ring

lemma margPI_pos (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i)
    (p : κ) (i : γ) : 0 < margPI P p i :=
  Finset.sum_pos (fun s _ => hpos s p i) ⟨Classical.arbitrary ι, Finset.mem_univ _⟩

lemma margP_pos (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i)
    (p : κ) : 0 < margP P p := by
  unfold margP
  exact Finset.sum_pos (fun s _ =>
    Finset.sum_pos (fun i _ => hpos s p i)
      ⟨Classical.arbitrary γ, Finset.mem_univ _⟩)
    ⟨Classical.arbitrary ι, Finset.mem_univ _⟩

lemma condS_given_PI_pos (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i)
    (p : κ) (i : γ) (s : ι) : 0 < condS_given_PI P p i s :=
  div_pos (hpos s p i) (margPI_pos P hpos p i)

lemma condS_given_P_pos (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i)
    (p : κ) (s : ι) : 0 < condS_given_P P p s := by
  unfold condS_given_P
  apply div_pos
  · exact Finset.sum_pos (fun i _ => hpos s p i)
      ⟨Classical.arbitrary γ, Finset.mem_univ _⟩
  · exact margP_pos P hpos p

lemma condS_given_PI_sum_one (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i)
    (p : κ) (i : γ) : ∑ s : ι, condS_given_PI P p i s = 1 := by
  unfold condS_given_PI margPI
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (Finset.sum_pos (fun s _ => hpos s p i)
    ⟨Classical.arbitrary ι, Finset.mem_univ _⟩))

lemma condS_given_P_sum_one (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i)
    (p : κ) : ∑ s : ι, condS_given_P P p s = 1 := by
  unfold condS_given_P margP
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (margP_pos P hpos p))

/-- 对固定前缀 `p` 与任意预测分布 `q`：把图像条件分布按 `margPI` 加权平均回
`P` 条件下的 CE，等于用 `margP` 加权的无图像条件 CE。 -/
lemma sum_image_ce_predictor (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i)
    (p : κ) (q : ι → ℝ) :
    ∑ i : γ, margPI P p i * maskedCE (condS_given_PI P p i) q
      = margP P p * maskedCE (condS_given_P P p) q := by
  unfold maskedCE
  calc
    ∑ i : γ, margPI P p i * (∑ s : ι, condS_given_PI P p i s * (-Real.log (q s)))
        = ∑ i : γ, ∑ s : ι, P s p i * (-Real.log (q s)) := by
          apply Finset.sum_congr rfl
          intro i _
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro s _
          unfold condS_given_PI
          field_simp [ne_of_gt (margPI_pos P hpos p i)]
    _ = ∑ s : ι, (∑ i : γ, P s p i) * (-Real.log (q s)) := by
          rw [Finset.sum_comm]
          apply Finset.sum_congr rfl
          intro s _
          rw [← Finset.sum_mul]
    _ = margP P p * (∑ s : ι, condS_given_P P p s * (-Real.log (q s))) := by
          have hne : margP P p ≠ 0 := ne_of_gt (margP_pos P hpos p)
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro s _
          unfold condS_given_P
          field_simp [hne]

/-- `H(S|P) = ∑_p q(p) H(S|P=p)`。 -/
lemma H_SP_eq_sum_teacherEntropy (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i) :
    H_SP P = ∑ p : κ, margP P p * teacherEntropy (condS_given_P P p) := by
  unfold H_SP
  have hp0 : ∀ z : ι × κ, 0 ≤ margSP P z := fun z =>
    Finset.sum_nonneg (fun i _ => le_of_lt (hpos z.1 z.2 i))
  rw [condEntropyYX_eq_sum (margSP P) hp0]
  apply Finset.sum_congr rfl
  intro p _
  rw [marginalY_margSP, teacherEntropy_eq_entropy]
  have hcond : condDistYX (margSP P) p = condS_given_P P p := by
    funext s
    have hpy_pos : 0 < marginalY (margSP P) p := by
      rw [marginalY_margSP]; exact margP_pos P hpos p
    rw [condDistYX_eq_div_when_marginal_pos (margSP P) p hpy_pos s]
    rfl
  rw [hcond]

/-- `H(S|P,I) = ∑_{p,i} q(p,i) H(S|P=p,I=i)`。 -/
lemma H_SPI_eq_sum_teacherEntropy (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i) :
    H_SPI P = ∑ p : κ, ∑ i : γ, margPI P p i *
      teacherEntropy (condS_given_PI P p i) := by
  unfold H_SPI
  have hp0 : ∀ z : ι × (κ × γ), 0 ≤ margSPI P z := fun z => le_of_lt (hpos z.1 z.2.1 z.2.2)
  rw [condEntropyYX_eq_sum (margSPI P) hp0]
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro p _
  apply Finset.sum_congr rfl
  intro i _
  rw [marginalY_margSPI, teacherEntropy_eq_entropy]
  have hcond : condDistYX (margSPI P) (p, i) = condS_given_PI P p i := by
    funext s
    have hpy_pos : 0 < marginalY (margSPI P) (p, i) := by
      rw [marginalY_margSPI]; exact margPI_pos P hpos p i
    rw [condDistYX_eq_div_when_marginal_pos (margSPI P) (p, i) hpy_pos s]
    rfl
  rw [hcond]

lemma fiberCE_eq_maskedCE (t p : ι → ℝ) : fiberCE t p = maskedCE t p := rfl

lemma fiberEntropy_eq_teacherEntropy (t : ι → ℝ) :
    fiberEntropy t = teacherEntropy t := rfl

/-- 图像接地 KL 权重项：`q(p,i) · KL(p_{S|p,i} ‖ p_{S|p})`。 -/
noncomputable def klWeight (P : ι → κ → γ → ℝ) (p : κ) (i : γ) : ℝ :=
  margPI P p i * fiberKL (condS_given_PI P p i) (condS_given_P P p)

lemma klWeight_nonneg (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i)
    (p : κ) (i : γ) : 0 ≤ klWeight P p i :=
  mul_nonneg (le_of_lt (margPI_pos P hpos p i))
    (fiberKL_nonneg _ _ (condS_given_PI_pos P hpos p i) (condS_given_P_pos P hpos p)
      (condS_given_PI_sum_one P hpos p i) (condS_given_P_sum_one P hpos p))

/-- G1c：严格正分布下，图像接地增益等于按 `(p,i)` 加权的条件 KL：
`I(S;I|P) = ∑_{p,i} q(p,i) KL(p_{S|p,i} ‖ p_{S|p})`。 -/
theorem gainI_eq_sum_fiberKL (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i) :
    gainI P = ∑ p : κ, ∑ i : γ, klWeight P p i := by
  unfold gainI
  rw [H_SP_eq_sum_teacherEntropy P hpos, H_SPI_eq_sum_teacherEntropy P hpos]
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro p _
  have hkl : ∀ i : γ,
      margPI P p i * fiberKL (condS_given_PI P p i) (condS_given_P P p)
        = margPI P p i * maskedCE (condS_given_PI P p i) (condS_given_P P p)
          - margPI P p i * teacherEntropy (condS_given_PI P p i) := by
    intro i
    rw [fiberKL_eq_ce_sub_entropy (condS_given_PI P p i) (condS_given_P P p)
      (condS_given_PI_pos P hpos p i) (condS_given_P_pos P hpos p)]
    rw [fiberCE_eq_maskedCE, fiberEntropy_eq_teacherEntropy]
    ring
  have hsum := sum_image_ce_predictor P hpos p (condS_given_P P p)
  calc
    margP P p * teacherEntropy (condS_given_P P p)
        - ∑ i : γ, margPI P p i * teacherEntropy (condS_given_PI P p i)
      = margP P p * maskedCE (condS_given_P P p) (condS_given_P P p)
          - ∑ i : γ, margPI P p i * teacherEntropy (condS_given_PI P p i) := by
          rw [← maskedCE_at_match_eq_entropy (condS_given_P P p)]
    _ = (∑ i : γ, margPI P p i * maskedCE (condS_given_PI P p i) (condS_given_P P p))
          - ∑ i : γ, margPI P p i * teacherEntropy (condS_given_PI P p i) := by
          rw [← hsum]
    _ = ∑ i : γ, (margPI P p i * maskedCE (condS_given_PI P p i) (condS_given_P P p)
          - margPI P p i * teacherEntropy (condS_given_PI P p i)) := by
          rw [← Finset.sum_sub_distrib]
    _ = ∑ i : γ, klWeight P p i := by
          apply Finset.sum_congr rfl
          intro i _
          unfold klWeight
          rw [hkl i]

theorem gainI_nonneg_of_pos (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i) :
    0 ≤ gainI P := by
  rw [gainI_eq_sum_fiberKL P hpos]
  exact Finset.sum_nonneg (fun p _ =>
    Finset.sum_nonneg (fun i _ => klWeight_nonneg P hpos p i))

lemma fiberKL_eq_zero_iff (t u : ι → ℝ) (ht : ∀ j, 0 < t j) (hu : ∀ j, 0 < u j)
    (hts : ∑ j, t j = 1) (hus : ∑ j, u j = 1) :
    fiberKL t u = 0 ↔ u = t := by
  rw [fiberKL_eq_ce_sub_entropy t u ht hu]
  rw [fiberCE_eq_maskedCE, fiberEntropy_eq_teacherEntropy]
  constructor
  · intro h
    have h' : maskedCE t u = teacherEntropy t := by linarith
    exact (maskedCE_eq_entropy_iff_match t u ht hu hts hus).mp h'
  · intro h
    rw [h, maskedCE_at_match_eq_entropy]
    exact sub_self _

/-- G1c 判据：`I(S;I|P)=0 ↔ 对所有正概率 `(p,i)`，图像不改变后缀条件分布`。 -/
theorem gainI_eq_zero_iff_cond_equal (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i) :
    gainI P = 0 ↔ ∀ p i, condS_given_PI P p i = condS_given_P P p := by
  rw [gainI_eq_sum_fiberKL P hpos]
  constructor
  · intro h p i
    have hnonneg : ∀ p' i', 0 ≤ klWeight P p' i' := fun p' i' =>
      klWeight_nonneg P hpos p' i'
    have houter : ∀ p' : κ, 0 ≤ ∑ i' : γ, klWeight P p' i' := fun p' =>
      Finset.sum_nonneg (fun i' _ => hnonneg p' i')
    have hp0 : ∑ i' : γ, klWeight P p i' = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun p' _ => houter p')).mp h p
        (Finset.mem_univ p)
    have hterm0 : klWeight P p i = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun i' _ => hnonneg p i')).mp hp0 i
        (Finset.mem_univ i)
    unfold klWeight at hterm0
    have hkl0 : fiberKL (condS_given_PI P p i) (condS_given_P P p) = 0 := by
      rcases mul_eq_zero.mp hterm0 with h1 | h1
      · exact absurd h1 (ne_of_gt (margPI_pos P hpos p i))
      · exact h1
    exact ((fiberKL_eq_zero_iff _ _ (condS_given_PI_pos P hpos p i)
      (condS_given_P_pos P hpos p) (condS_given_PI_sum_one P hpos p i)
      (condS_given_P_sum_one P hpos p)).mp hkl0).symm
  · intro h
    apply Finset.sum_eq_zero
    intro p _
    apply Finset.sum_eq_zero
    intro i _
    unfold klWeight
    have hkl : fiberKL (condS_given_PI P p i) (condS_given_P P p) = 0 :=
      (fiberKL_eq_zero_iff _ _ (condS_given_PI_pos P hpos p i)
        (condS_given_P_pos P hpos p) (condS_given_PI_sum_one P hpos p i)
        (condS_given_P_sum_one P hpos p)).mpr (h p i).symm
    rw [hkl, mul_zero]

/-- 严格正判据：若某 `(p,i)` 下图像改变后缀条件分布，则 `I(S;I|P) > 0`。 -/
theorem gainI_pos_of_cond_diff (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i)
    (h : ∃ p i, condS_given_PI P p i ≠ condS_given_P P p) :
    0 < gainI P := by
  have hnn := gainI_nonneg_of_pos P hpos
  rcases h with ⟨p, i, hne⟩
  have hnz : gainI P ≠ 0 := by
    intro hz
    exact hne ((gainI_eq_zero_iff_cond_equal P hpos).mp hz p i)
  exact lt_of_le_of_ne hnn (Ne.symm hnz)

/-- 条件独立退化：若 `P(s,p,i) = p(s|p) · q(p,i)`（`S ⫫ I | P`），则 `I(S;I|P)=0`。 -/
theorem gainI_eq_zero_of_cond_indep (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i)
    (hfac : ∀ s p i, P s p i = condS_given_P P p s * margPI P p i) :
    gainI P = 0 := by
  rw [gainI_eq_zero_iff_cond_equal P hpos]
  intro p i
  funext s
  unfold condS_given_PI
  rw [hfac s p i]
  field_simp [ne_of_gt (margPI_pos P hpos p i)]

/-! ### G1d：严格/零有限 witness -/

/-- 严格正见证：`2×1×2` 分布 `P s () i = 3/8 (s=i) 或 1/8 (s≠i)`。 -/
noncomputable def strictWitness : Fin 2 → Unit → Fin 2 → ℝ :=
  fun s _ i => if s = i then (3 : ℝ) / 8 else (1 : ℝ) / 8

lemma strictWitness_pos : ∀ s p i, 0 < strictWitness s p i := by
  intro s p i
  unfold strictWitness
  split_ifs <;> norm_num

lemma strictWitness_sum :
    ∑ s : Fin 2, ∑ p : Unit, ∑ i : Fin 2, strictWitness s p i = 1 := by
  simp only [Fin.sum_univ_two, Finset.univ_unique, Finset.sum_singleton, strictWitness]
  norm_num

lemma strictWitness_cond_diff :
    condS_given_PI strictWitness () 0 ≠ condS_given_P strictWitness () := by
  intro h
  have h0 := congrFun h 0
  unfold condS_given_PI condS_given_P margPI margP strictWitness at h0
  simp only [Fin.sum_univ_two] at h0
  norm_num at h0

/-- 严格 witness：`I(S;I|P) > 0`。 -/
theorem strictWitness_gainI_pos : 0 < gainI strictWitness :=
  gainI_pos_of_cond_diff strictWitness strictWitness_pos
    ⟨(), 0, strictWitness_cond_diff⟩

/-- 零见证：`2×1×2` 均匀分布 `P s () i = 1/4`（图像不改变后缀条件分布）。 -/
noncomputable def nullWitness : Fin 2 → Unit → Fin 2 → ℝ :=
  fun _ _ _ => (1 : ℝ) / 4

lemma nullWitness_pos : ∀ s p i, 0 < nullWitness s p i := by
  intro s p i
  unfold nullWitness
  norm_num

lemma nullWitness_sum :
    ∑ s : Fin 2, ∑ p : Unit, ∑ i : Fin 2, nullWitness s p i = 1 := by
  simp only [Fin.sum_univ_two, Finset.univ_unique, Finset.sum_singleton, nullWitness]
  norm_num

/-- 零 witness：`I(S;I|P) = 0`（`S ⫫ I | P`）。 -/
theorem nullWitness_gainI_zero : gainI nullWitness = 0 := by
  rw [gainI_eq_zero_iff_cond_equal nullWitness nullWitness_pos]
  intro p i
  funext s
  unfold condS_given_PI condS_given_P margPI margP nullWitness
  simp only [Fin.sum_univ_two]
  norm_num

end InfoDecomp

/-! ## 2. 条件 CE 地板与忽略图像退化（G2） -/

section CondCE

variable {ι κ γ : Type*} [Fintype ι] [Fintype κ] [Fintype γ]
  [Nonempty ι] [Nonempty γ] [DecidableEq ι] [DecidableEq κ] [DecidableEq γ]

/-- 条件交叉熵：上下文 `K` 上的预测器 `q : κ → ι → ℝ` 在联合 `P : ι × κ → ℝ` 下的
平均 CE。 -/
noncomputable def condCE (P : ι × κ → ℝ) (q : κ → ι → ℝ) : ℝ :=
  ∑ k : κ, marginalY P k * maskedCE (condDistYX P k) (q k)

/-- G2 下界：真条件分布 `condDistYX P` 的 CE 恰等于条件熵 `H(S|K)`。 -/
theorem condCE_at_true (P : ι × κ → ℝ) (hp0 : ∀ z, 0 ≤ P z) :
    condCE P (condDistYX P) = condEntropyYX P := by
  unfold condCE
  rw [condEntropyYX_eq_sum P hp0]
  apply Finset.sum_congr rfl
  intro k _
  rw [maskedCE_at_match_eq_entropy, teacherEntropy_eq_entropy]

/-- G2 地板：任意严格正且归一的预测器，其条件 CE 不低于条件熵。 -/
theorem condEntropyYX_le_condCE (P : ι × κ → ℝ) (hp0 : ∀ z, 0 ≤ P z)
    (q : κ → ι → ℝ)
    (hqpos : ∀ k j, 0 < q k j) (hqsum : ∀ k, ∑ j, q k j = 1)
    (hPpos : ∀ z, 0 < P z) :
    condEntropyYX P ≤ condCE P q := by
  unfold condCE
  rw [condEntropyYX_eq_sum P hp0]
  apply Finset.sum_le_sum
  intro k _
  have hpy_pos : 0 < marginalY P k :=
    Finset.sum_pos (fun s _ => hPpos (s, k))
      ⟨Classical.arbitrary ι, Finset.mem_univ _⟩
  have hpy_nonneg : 0 ≤ marginalY P k := le_of_lt hpy_pos
  have htpos : ∀ j, 0 < condDistYX P k j := by
    intro j
    rw [condDistYX_eq_div_when_marginal_pos P k hpy_pos j]
    exact div_pos (hPpos (j, k)) hpy_pos
  have htsum : ∑ j, condDistYX P k j = 1 := by
    have hrewrite : ∀ j, condDistYX P k j = P (j, k) / marginalY P k :=
      fun j => condDistYX_eq_div_when_marginal_pos P k hpy_pos j
    simp only [hrewrite, ← Finset.sum_div]
    exact div_self (ne_of_gt hpy_pos)
  have hle := maskedCE_ge_entropy (condDistYX P k) (q k) htpos (hqpos k) htsum (hqsum k)
  have hle' : entropy (condDistYX P k) ≤ maskedCE (condDistYX P k) (q k) := by
    rw [← teacherEntropy_eq_entropy]
    exact hle
  exact mul_le_mul_of_nonneg_left hle' hpy_nonneg

/-- 忽略图像预测器的 grounded CE 等于同 `(S,P)` 边缘下的 ungrounded CE
（对任意图像耦合成立，故 own/donor 图像均相同）。 -/
theorem grounded_ignore_equals_ungrounded
    (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i)
    (qP : κ → ι → ℝ) (qPI : κ × γ → ι → ℝ)
    (hignore : ∀ p i, qPI (p, i) = qP p) :
    condCE (margSPI P) qPI = condCE (margSP P) qP := by
  unfold condCE
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro p _
  have hterm : ∀ i : γ,
      marginalY (margSPI P) (p, i) * maskedCE (condDistYX (margSPI P) (p, i)) (qPI (p, i))
        = margPI P p i * maskedCE (condS_given_PI P p i) (qP p) := by
    intro i
    rw [hignore p i]
    have hmy : 0 < marginalY (margSPI P) (p, i) := by
      rw [marginalY_margSPI]; exact margPI_pos P hpos p i
    have hcond : condDistYX (margSPI P) (p, i) = condS_given_PI P p i := by
      funext s
      rw [condDistYX_eq_div_when_marginal_pos (margSPI P) (p, i) hmy s]
      rfl
    rw [marginalY_margSPI, hcond]
  rw [Finset.sum_congr rfl (fun i _ => hterm i)]
  rw [sum_image_ce_predictor P hpos p (qP p)]
  have hmy : 0 < marginalY (margSP P) p := by
    rw [marginalY_margSP]; exact margP_pos P hpos p
  have hcond : condDistYX (margSP P) p = condS_given_P P p := by
    funext s
    rw [condDistYX_eq_div_when_marginal_pos (margSP P) p hmy s]
    rfl
  rw [hcond, marginalY_margSP]

/-- G2a：忽略图像的 grounded 预测器风险不低于 `H(S|P) = H(S|P,I) + I(S;I|P)`；
若 `I(S;I|P) > 0`，则严格高于 grounded 地板 `H(S|P,I)`。 -/
theorem image_ignoring_ge_floor
    (P : ι → κ → γ → ℝ) (hpos : ∀ s p i, 0 < P s p i)
    (qP : κ → ι → ℝ) (qPI : κ × γ → ι → ℝ)
    (hqpos : ∀ p s, 0 < qP p s) (hqsum : ∀ p, ∑ s, qP p s = 1)
    (hignore : ∀ p i, qPI (p, i) = qP p) :
    condEntropyYX (margSP P) ≤ condCE (margSPI P) qPI ∧
    H_SP P = H_SPI P + gainI P := by
  constructor
  · rw [grounded_ignore_equals_ungrounded P hpos qP qPI hignore]
    exact condEntropyYX_le_condCE (margSP P)
      (fun z => Finset.sum_nonneg (fun i _ => le_of_lt (hpos z.1 z.2 i)))
      qP hqpos hqsum
      (fun z => Finset.sum_pos (fun i _ => hpos z.1 z.2 i)
        ⟨Classical.arbitrary γ, Finset.mem_univ _⟩)
  · simp only [H_SP, H_SPI, gainI]
    ring

end CondCE

/-! ## 3. 共享 reader 残差的加权二次风险（G3） -/

section SharedReader

/-- 共享 reader 残差 `u` 上的加权二次风险：锚任务 `w0·u²`、I2T `wx(rx+(u-dx)²)`、
接地补全 `wg(rg+(u-dg)²)`。 -/
noncomputable def sharedRisk (w0 wx wg rx rg dx dg u : ℝ) : ℝ :=
  w0 * u ^ 2 + wx * (rx + (u - dx) ^ 2) + wg * (rg + (u - dg) ^ 2)

/-- G3a：加权风险配方差分解（`W = w0+wx+wg ≠ 0`）。 -/
theorem G3_weighted_decomp (w0 wx wg rx rg dx dg u : ℝ)
    (hW : w0 + wx + wg ≠ 0) :
    sharedRisk w0 wx wg rx rg dx dg u =
      (w0 + wx + wg) * (u - (wx * dx + wg * dg) / (w0 + wx + wg)) ^ 2
        + wx * rx + wg * rg
        + (w0 * wx * dx ^ 2 + w0 * wg * dg ^ 2 + wx * wg * (dx - dg) ^ 2)
            / (w0 + wx + wg) := by
  unfold sharedRisk
  field_simp [hW]
  ring

/-- G3b：`W > 0` 时任意步与最优步的风险差为 `W(u-u*)² ≥ 0`，`u*` 为唯一最小点。 -/
theorem G3_weighted_opt (w0 wx wg rx rg dx dg u : ℝ)
    (hWpos : 0 < w0 + wx + wg) :
    sharedRisk w0 wx wg rx rg dx dg u
        - sharedRisk w0 wx wg rx rg dx dg ((wx * dx + wg * dg) / (w0 + wx + wg))
      = (w0 + wx + wg) * (u - (wx * dx + wg * dg) / (w0 + wx + wg)) ^ 2 := by
  have hW : w0 + wx + wg ≠ 0 := ne_of_gt hWpos
  have h1 := G3_weighted_decomp w0 wx wg rx rg dx dg u hW
  have h2 := G3_weighted_decomp w0 wx wg rx rg dx dg
    ((wx * dx + wg * dg) / (w0 + wx + wg)) hW
  rw [h1, h2]
  have hzero : (wx * dx + wg * dg) / (w0 + wx + wg)
      - (wx * dx + wg * dg) / (w0 + wx + wg) = 0 := sub_self _
  rw [hzero]
  ring

theorem G3_weighted_opt_nonneg (w0 wx wg rx rg dx dg u : ℝ)
    (hWpos : 0 < w0 + wx + wg) :
    0 ≤ sharedRisk w0 wx wg rx rg dx dg u
        - sharedRisk w0 wx wg rx rg dx dg ((wx * dx + wg * dg) / (w0 + wx + wg)) := by
  rw [G3_weighted_opt w0 wx wg rx rg dx dg u hWpos]
  exact mul_nonneg (le_of_lt hWpos) (sq_nonneg _)

/-- G3c：`w0=0` 时接地任务残差误差闭式 `wx²(dx-dg)²/(wx+wg)²`。 -/
theorem G3_grounded_residual (wx wg dx dg : ℝ) (h : wx + wg ≠ 0) :
    ((wx * dx + wg * dg) / (wx + wg) - dg) ^ 2
      = wx ^ 2 * (dx - dg) ^ 2 / (wx + wg) ^ 2 := by
  field_simp [h]; ring

/-- G3c：`w0=0` 时 I2T 残差误差闭式 `wg²(dg-dx)²/(wx+wg)²`。 -/
theorem G3_i2t_residual (wx wg dx dg : ℝ) (h : wx + wg ≠ 0) :
    ((wx * dx + wg * dg) / (wx + wg) - dx) ^ 2
      = wg ^ 2 * (dg - dx) ^ 2 / (wx + wg) ^ 2 := by
  field_simp [h]; ring

/-- G3d：`w_g` 增大时接地任务残差误差严格下降（`wx>0, dx≠dg`）。 -/
theorem G3_grounded_residual_decreases (wx wg1 wg2 dx dg : ℝ)
    (hwx : 0 < wx) (hwg1 : 0 ≤ wg1) (hw12 : wg1 < wg2) (hdiff : dx ≠ dg) :
    wx ^ 2 * (dx - dg) ^ 2 / (wx + wg2) ^ 2
      < wx ^ 2 * (dx - dg) ^ 2 / (wx + wg1) ^ 2 := by
  have h1 : 0 < wx + wg1 := by linarith
  have h2 : 0 < wx + wg2 := by linarith
  have hnum : 0 < wx ^ 2 * (dx - dg) ^ 2 :=
    mul_pos (sq_pos_of_ne_zero (ne_of_gt hwx)) (sq_pos_of_ne_zero (sub_ne_zero.mpr hdiff))
  have hden : (wx + wg1) ^ 2 < (wx + wg2) ^ 2 := by
    nlinarith [mul_pos h1 (by linarith : 0 < wx + wg2)]
  have hd1 : wx + wg1 ≠ 0 := ne_of_gt h1
  have hd2 : wx + wg2 ≠ 0 := ne_of_gt h2
  field_simp [hd1, hd2]
  nlinarith [mul_pos hnum (sub_pos.mpr hden)]

/-- G3d：`w_g` 增大时 I2T 残差误差严格上升（`wx>0, dx≠dg`）：共享 reader 干扰代价。 -/
theorem G3_i2t_residual_increases (wx wg1 wg2 dx dg : ℝ)
    (hwx : 0 < wx) (hwg1 : 0 ≤ wg1) (hw12 : wg1 < wg2) (hdiff : dx ≠ dg) :
    wg1 ^ 2 * (dg - dx) ^ 2 / (wx + wg1) ^ 2
      < wg2 ^ 2 * (dg - dx) ^ 2 / (wx + wg2) ^ 2 := by
  have h1 : 0 < wx + wg1 := by linarith
  have h2 : 0 < wx + wg2 := by linarith
  have hsq : 0 < (dg - dx) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr (Ne.symm hdiff))
  have hstep : 0 ≤ wg1 / (wx + wg1) := div_nonneg hwg1 (le_of_lt h1)
  have hratio : wg1 / (wx + wg1) < wg2 / (wx + wg2) := by
    have hd1 : wx + wg1 ≠ 0 := ne_of_gt h1
    have hd2 : wx + wg2 ≠ 0 := ne_of_gt h2
    field_simp [hd1, hd2]
    nlinarith [mul_pos hwx (sub_pos.mpr hw12)]
  have hsqratio : (wg1 / (wx + wg1)) ^ 2 < (wg2 / (wx + wg2)) ^ 2 := by
    have h2nonneg : 0 ≤ wg2 / (wx + wg2) := div_nonneg (by linarith) (le_of_lt h2)
    exact sq_lt_sq.mpr (by rw [abs_of_nonneg hstep, abs_of_nonneg h2nonneg]; exact hratio)
  have hleft : wg1 ^ 2 * (dg - dx) ^ 2 / (wx + wg1) ^ 2
      = (wg1 / (wx + wg1)) ^ 2 * (dg - dx) ^ 2 := by
    field_simp [ne_of_gt h1]
  have hright : wg2 ^ 2 * (dg - dx) ^ 2 / (wx + wg2) ^ 2
      = (wg2 / (wx + wg2)) ^ 2 * (dg - dx) ^ 2 := by
    field_simp [ne_of_gt h2]
  rw [hleft, hright]
  exact mul_lt_mul_of_pos_right hsqratio hsq

/-- G3e：`w0=0, wx>0, dx<dg` 时共享最优步随 `w_g` 严格递增。 -/
theorem G3_step_monotone (wx wg1 wg2 dx dg : ℝ)
    (hwx : 0 < wx) (hwg1 : 0 ≤ wg1) (hw12 : wg1 < wg2) (hdg : dx < dg) :
    (wx * dx + wg1 * dg) / (wx + wg1) < (wx * dx + wg2 * dg) / (wx + wg2) := by
  have h1 : 0 < wx + wg1 := by linarith
  have h2 : 0 < wx + wg2 := by linarith
  have hdiff : (wx * dx + wg2 * dg) / (wx + wg2) - (wx * dx + wg1 * dg) / (wx + wg1)
      = wx * (dg - dx) * (wg2 - wg1) / ((wx + wg1) * (wx + wg2)) := by
    field_simp [ne_of_gt h1, ne_of_gt h2]
    ring
  have hpos : 0 < wx * (dg - dx) * (wg2 - wg1) / ((wx + wg1) * (wx + wg2)) := by
    apply div_pos
    · exact mul_pos (mul_pos hwx (by linarith)) (by linarith)
    · exact mul_pos h1 h2
  linarith

/-- G3e：两任务位移一致 `dg=dx` 时共享步恰为 `dx`，无任务冲突项。 -/
theorem G3_aligned_step (wx wg dx : ℝ) (hW : wx + wg ≠ 0) :
    (wx * dx + wg * dx) / (wx + wg) = dx := by
  field_simp [hW]

/-- G3f：零接地位移 `dg=0` 时，`w_g` 增大使共享步 `wx·dx/(wx+wg)` 绝对值严格缩小
（`dx>0`）：接地任务无图像特异信号时把共享 reader 拉向 0，形成对 I2T 的干扰。 -/
theorem G3_null_grounding_shrinks_step (wx wg1 wg2 dx : ℝ)
    (hwx : 0 < wx) (hwg1 : 0 ≤ wg1) (hw12 : wg1 < wg2) (hdx : 0 < dx) :
    wx * dx / (wx + wg2) < wx * dx / (wx + wg1) := by
  have h1 : 0 < wx + wg1 := by linarith
  have h2 : 0 < wx + wg2 := by linarith
  have hnum : 0 < wx * dx := mul_pos hwx hdx
  have hden : wx + wg1 < wx + wg2 := by linarith
  have hd1 : wx + wg1 ≠ 0 := ne_of_gt h1
  have hd2 : wx + wg2 ≠ 0 := ne_of_gt h2
  field_simp [hd1, hd2]
  nlinarith [mul_pos hnum (sub_pos.mpr hden)]

end SharedReader

end GroundedTextCompletion
