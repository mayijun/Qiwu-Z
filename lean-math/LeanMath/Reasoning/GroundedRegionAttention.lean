import Mathlib
import LeanMath.Encoder.InstanceContentBinding
import LeanMath.Encoder.ReaderSourceResidual

/-!
# Grounded Region Attention Supervision（GRA，DEV §2.2.343）

A830 在冻结 E008 s6500 上显示：D013 GPT-P grounded 短语任务的 oracle 短语框区域源
均值 `m_box` 对目标 token 的 `text_online` 表征有 held-out 条件可预测增量
`ΔR²(region)=+0.00123`（5/5 split 正）、`region_resid−mean=+0.00819`，但冻结
query-conditioned 余弦注意力池化 `attn` 读不出该区域信息（`attn−region=−0.00110`），
且 D011 v2 主端点 `sd_masked_z_donor_resid` 仍跨 0（`+0.00042`）。GRA 的新变量是
**训练期只在 GPT-P target 短语位置监督 `txt_from_img` reader 的 query→source
attention 分布落入该短语的 grounded 区域 patch 集合 `R_p`**：

  P_p = Σ_{j∈R_p} a_{p,j},   ℓ_{p} = −log P_p = log Σ_{j∈V_s} exp(s_j) − log Σ_{j∈R_p} exp(s_j),

其中 `a_{p,j}` 为 reader 现有 cross-attention softmax 权重，`R_p` 来自 D013 manifest
的 `region_patch_indices`（仅作训练监督标签，推理期不使用），损失对 head 与有效
target 位置求平均，`L_total = L_base + λ_reg · L_reg`（λ_reg 默认 0，opt-in）。
不新增参数、不改变 decoder/source SCA/推理前向、无量化/离散选择、无 batch 统计。

本文件只证明有限代数与概率边界：
1. `GRA-1`：区域注意力质量 `P ∈ [0,1]`，非空区域 `P>0`，空区域 P=0；
2. `GRA-2`：`−log P ≥ 0`；R=全 source 时 P=1、loss=0（no-op 边界）；均匀 logits 时
   `P=|R|/N`、`loss=log N − log |R|`；
3. `GRA-3`：给全部 logits 加同一常量不改变 P 与 loss（softmax 平移不变）；
4. `GRA-4`：提升区域 logits（`s_j+c, j∈R, c≥0`）使 P 不减、loss 不增；当补集质量
   非零且 c>0 时严格改善；给出 odds 比因子 `exp(c)` 的形式；
5. `GRA-5`：区域提升后的质量闭式 `P'=(e^c A)/(e^c A+B)`（A/B 为区域/补集 exp 和）；
6. `GRA-6`：消息残差分解 `h−v̄=Σ_j w_j(v_j−v̄)`，并精确分解为
   `P·r_R+(1−P)·r_C`（r_R/r_C 为区域/补集注意力加权残差均值）；若权重均匀集中在 R
   则消息恰为区域均值 `m_box`；
7. `GRA-7`：空区域/空 target 集/no-op 守卫与 `λ=0` 逐位旧路径；B=1 单 target 聚合
   等于该 target 的 loss。

不证明：真实训练收益、D011 G2 主端点通过、梯度下降动力学/收敛、bf16/SDPA 数值、
具体多头实现细节、跨 seed/长程泛化或非 GPT-P 任务迁移；这些由后续 CPU 回归与冻结
预注册 screen 检验。
-/

namespace GroundedRegionAttention

open Finset BigOperators

/-- 区域注意力质量：softmax 权重在区域 `R` 上的总质量。 -/
noncomputable def regionMass {ι : Type*} [Fintype ι]
    (R : Finset ι) (s : ι → ℝ) : ℝ :=
  ∑ j ∈ R, InstanceContentBinding.softmaxAttnWeight s j

/-- 带守卫的区域注意力监督 loss：区域为空时不产生监督项（返回 0）。 -/
noncomputable def regionLoss {ι : Type*} [Fintype ι] [Nonempty ι]
    (R : Finset ι) (s : ι → ℝ) : ℝ :=
  if R.Nonempty then - Real.log (regionMass R s) else 0

/-- 把区域 `R` 的 logits 整体提升 `c`（其余不变）。 -/
noncomputable def boostLogit {ι : Type*} [DecidableEq ι]
    (R : Finset ι) (c : ℝ) (s : ι → ℝ) (j : ι) : ℝ :=
  s j + if j ∈ R then c else 0

/-- 逐样本全局 token 均值（有效 token 族均值；`[Nonempty ι]` 保证非零）。 -/
noncomputable def tokenMean {ι : Type*} [Fintype ι] [Nonempty ι] {d : ℕ}
    (v : ι → Fin d → ℝ) : Fin d → ℝ :=
  fun k => (1 / (Fintype.card ι : ℝ)) * ∑ j : ι, v j k

/-- 对有限 target 位置集求平均；空集返回 0（无监督项）。 -/
noncomputable def meanOverTargets {P : Type*} [Fintype P]
    (l : P → ℝ) : ℝ := by
  classical
  exact if Nonempty P then (∑ p : P, l p) / (Fintype.card P : ℝ) else 0

/-- 全部 target 位置的 grounded 区域注意力监督 loss（逐 target 平均）。 -/
noncomputable def targetLoss {P : Type*} [Fintype P]
    {ι : Type*} [Fintype ι] [Nonempty ι]
    (R : P → Finset ι) (s : P → ι → ℝ) : ℝ :=
  meanOverTargets (fun p => regionLoss (R p) (s p))

/-- 总损失：`L_base + λ_reg · L_reg`（λ_reg=0 即逐位旧路径）。 -/
noncomputable def totalLoss (Lbase lam lreg : ℝ) : ℝ :=
  Lbase + lam * lreg

/-! ### GRA-1：区域质量界与空/全边界 -/

theorem regionMass_nonneg {ι : Type*} [Fintype ι] [Nonempty ι]
    (R : Finset ι) (s : ι → ℝ) : 0 ≤ regionMass R s := by
  unfold regionMass
  exact Finset.sum_nonneg (fun j _ =>
    le_of_lt (InstanceContentBinding.softmaxAttnWeight_pos s j))

theorem regionMass_pos {ι : Type*} [Fintype ι] [Nonempty ι]
    (R : Finset ι) (s : ι → ℝ) (hR : R.Nonempty) : 0 < regionMass R s := by
  unfold regionMass
  exact Finset.sum_pos (fun j _ =>
    InstanceContentBinding.softmaxAttnWeight_pos s j) hR

theorem regionMass_le_one {ι : Type*} [Fintype ι] [Nonempty ι]
    (R : Finset ι) (s : ι → ℝ) : regionMass R s ≤ 1 := by
  unfold regionMass
  have hle : (∑ j ∈ R, InstanceContentBinding.softmaxAttnWeight s j)
      ≤ ∑ j ∈ (Finset.univ : Finset ι),
          InstanceContentBinding.softmaxAttnWeight s j := by
    apply Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ R)
    intro j _ _
    exact le_of_lt (InstanceContentBinding.softmaxAttnWeight_pos s j)
  have hone : (∑ j ∈ (Finset.univ : Finset ι),
      InstanceContentBinding.softmaxAttnWeight s j) = 1 :=
    InstanceContentBinding.softmaxAttnWeight_sum_one s
  simpa [hone] using hle

theorem regionMass_empty {ι : Type*} [Fintype ι] [Nonempty ι]
    (s : ι → ℝ) : regionMass (∅ : Finset ι) s = 0 := by
  simp [regionMass]

theorem regionMass_univ {ι : Type*} [Fintype ι] [Nonempty ι]
    (s : ι → ℝ) : regionMass (Finset.univ : Finset ι) s = 1 := by
  unfold regionMass
  have : (∑ j ∈ (Finset.univ : Finset ι),
      InstanceContentBinding.softmaxAttnWeight s j)
      = ∑ j : ι, InstanceContentBinding.softmaxAttnWeight s j := by
    simp
  rw [this]
  exact InstanceContentBinding.softmaxAttnWeight_sum_one s

/-! ### GRA-2：loss 非负、全区域 no-op、均匀 logits 闭式 -/

theorem regionLoss_eq_neg_log {ι : Type*} [Fintype ι] [Nonempty ι]
    (R : Finset ι) (s : ι → ℝ) (hR : R.Nonempty) :
    regionLoss R s = - Real.log (regionMass R s) := by
  simp [regionLoss, hR]

theorem regionLoss_nonneg {ι : Type*} [Fintype ι] [Nonempty ι]
    (R : Finset ι) (s : ι → ℝ) (hR : R.Nonempty) : 0 ≤ regionLoss R s := by
  rw [regionLoss_eq_neg_log R s hR]
  have hpos := regionMass_pos R s hR
  have hle := regionMass_le_one R s
  have hlog : Real.log (regionMass R s) ≤ 0 := by
    have : Real.log (regionMass R s) ≤ Real.log 1 :=
      Real.log_le_log hpos (by simpa using hle)
    simpa using this
  linarith

theorem regionLoss_empty {ι : Type*} [Fintype ι] [Nonempty ι]
    (s : ι → ℝ) : regionLoss (∅ : Finset ι) s = 0 := by
  simp [regionLoss]

theorem regionLoss_univ {ι : Type*} [Fintype ι] [Nonempty ι]
    (s : ι → ℝ) : regionLoss (Finset.univ : Finset ι) s = 0 := by
  unfold regionLoss
  have hne : (Finset.univ : Finset ι).Nonempty := Finset.univ_nonempty
  rw [if_pos hne, regionMass_univ s]
  simp

theorem softmaxAttnWeight_const {ι : Type*} [Fintype ι] [Nonempty ι]
    (c : ℝ) (j : ι) :
    InstanceContentBinding.softmaxAttnWeight (fun _ : ι => c) j
      = ((Fintype.card ι : ℝ))⁻¹ := by
  unfold InstanceContentBinding.softmaxAttnWeight
  have hsum : (∑ k : ι, Real.exp c)
      = (Fintype.card ι : ℝ) * Real.exp c := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [hsum]
  have hpos : (0 : ℝ) < (Fintype.card ι : ℝ) := by
    exact_mod_cast Fintype.card_pos (α := ι)
  have hexp : Real.exp c ≠ 0 := ne_of_gt (Real.exp_pos c)
  field_simp [ne_of_gt hpos, hexp]

theorem regionMass_const {ι : Type*} [Fintype ι] [Nonempty ι]
    (R : Finset ι) (c : ℝ) :
    regionMass R (fun _ : ι => c)
      = (R.card : ℝ) / (Fintype.card ι : ℝ) := by
  unfold regionMass
  have hterm : ∀ j ∈ R, InstanceContentBinding.softmaxAttnWeight
      (fun _ : ι => c) j = ((Fintype.card ι : ℝ))⁻¹ := by
    intro j _
    exact softmaxAttnWeight_const c j
  rw [Finset.sum_congr rfl hterm]
  rw [Finset.sum_const, nsmul_eq_mul]
  have hpos : (0 : ℝ) < (Fintype.card ι : ℝ) := by
    exact_mod_cast Fintype.card_pos (α := ι)
  field_simp [ne_of_gt hpos]

theorem regionLoss_uniform {ι : Type*} [Fintype ι] [Nonempty ι]
    (R : Finset ι) (hR : R.Nonempty) (c : ℝ) :
    regionLoss R (fun _ : ι => c)
      = Real.log (Fintype.card ι : ℝ) - Real.log (R.card : ℝ) := by
  rw [regionLoss_eq_neg_log R _ hR, regionMass_const R c]
  have hcardR : (0 : ℝ) < (R.card : ℝ) := by
    exact_mod_cast Finset.card_pos.mpr hR
  have hcardN : (0 : ℝ) < (Fintype.card ι : ℝ) := by
    exact_mod_cast Fintype.card_pos (α := ι)
  rw [Real.log_div (ne_of_gt hcardR) (ne_of_gt hcardN)]
  ring

/-! ### GRA-3：softmax 平移不变 -/

theorem regionMass_add_const {ι : Type*} [Fintype ι] [Nonempty ι]
    (R : Finset ι) (s : ι → ℝ) (δ : ℝ) :
    regionMass R (fun j => s j + δ) = regionMass R s := by
  unfold regionMass
  apply Finset.sum_congr rfl
  intro j _
  exact ReaderSourceResidual.softmaxAttnWeight_add_const s δ j

theorem regionLoss_add_const {ι : Type*} [Fintype ι] [Nonempty ι]
    (R : Finset ι) (s : ι → ℝ) (δ : ℝ) :
    regionLoss R (fun j => s j + δ) = regionLoss R s := by
  by_cases hR : R.Nonempty
  · rw [regionLoss_eq_neg_log R _ hR, regionLoss_eq_neg_log R s hR,
        regionMass_add_const R s δ]
  · simp [regionLoss, hR]

/-! ### GRA-4 / GRA-5：区域 logits 提升的闭式、单调性与 odds 因子 -/

theorem boost_sum_region {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (R : Finset ι) (c : ℝ) (s : ι → ℝ) :
    (∑ j ∈ R, Real.exp (boostLogit R c s j))
      = Real.exp c * (∑ j ∈ R, Real.exp (s j)) := by
  unfold boostLogit
  have h : ∀ j ∈ R, Real.exp (s j + (if j ∈ R then c else 0))
      = Real.exp c * Real.exp (s j) := by
    intro j hj
    rw [if_pos hj, Real.exp_add]
    ring
  rw [Finset.sum_congr rfl h]
  rw [Finset.mul_sum]

theorem boost_sum_complement {ι : Type*} [Fintype ι] [DecidableEq ι]
    (R : Finset ι) (c : ℝ) (s : ι → ℝ) :
    (∑ j ∈ (Finset.univ : Finset ι) \ R, Real.exp (boostLogit R c s j))
      = ∑ j ∈ (Finset.univ : Finset ι) \ R, Real.exp (s j) := by
  apply Finset.sum_congr rfl
  intro j hj
  have hjR : j ∉ R := (Finset.mem_sdiff.mp hj).2
  unfold boostLogit
  rw [if_neg hjR, add_zero]

theorem boost_sum_univ {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (R : Finset ι) (c : ℝ) (s : ι → ℝ) :
    (∑ j : ι, Real.exp (boostLogit R c s j))
      = Real.exp c * (∑ j ∈ R, Real.exp (s j))
        + ∑ j ∈ (Finset.univ : Finset ι) \ R, Real.exp (s j) := by
  have hsplit : (∑ j ∈ (Finset.univ : Finset ι) \
        R, Real.exp (boostLogit R c s j))
      + ∑ j ∈ R, Real.exp (boostLogit R c s j)
      = ∑ j : ι, Real.exp (boostLogit R c s j) := by
    simpa using Finset.sum_sdiff (Finset.subset_univ R)
      (f := fun j => Real.exp (boostLogit R c s j))
  rw [← hsplit, boost_sum_region R c s, boost_sum_complement R c s]
  ring

theorem regionMass_eq_sum_div {ι : Type*} [Fintype ι]
    (R : Finset ι) (s : ι → ℝ) :
    regionMass R s
      = (∑ j ∈ R, Real.exp (s j)) / (∑ j : ι, Real.exp (s j)) := by
  unfold regionMass InstanceContentBinding.softmaxAttnWeight
  rw [← Finset.sum_div]

theorem regionMass_boost_formula {ι : Type*} [Fintype ι] [Nonempty ι]
    [DecidableEq ι] (R : Finset ι) (c : ℝ) (s : ι → ℝ) :
    regionMass R (boostLogit R c s)
      = (Real.exp c * (∑ j ∈ R, Real.exp (s j)))
        / (Real.exp c * (∑ j ∈ R, Real.exp (s j))
           + ∑ j ∈ (Finset.univ : Finset ι) \ R, Real.exp (s j)) := by
  unfold regionMass InstanceContentBinding.softmaxAttnWeight
  simp_rw [boost_sum_univ R c s]
  rw [← Finset.sum_div]
  rw [boost_sum_region R c s]

theorem boost_den_pos {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (R : Finset ι) (c : ℝ) (s : ι → ℝ) :
    0 < Real.exp c * (∑ j ∈ R, Real.exp (s j))
        + ∑ j ∈ (Finset.univ : Finset ι) \ R, Real.exp (s j) := by
  have h := boost_sum_univ R c s
  rw [← h]
  exact Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty

theorem regionMass_boost_ge {ι : Type*} [Fintype ι] [Nonempty ι]
    [DecidableEq ι] (R : Finset ι) (c : ℝ) (s : ι → ℝ) (hc : 0 ≤ c) :
    regionMass R s ≤ regionMass R (boostLogit R c s) := by
  rw [regionMass_boost_formula R c s, regionMass_eq_sum_div R s]
  set A := ∑ j ∈ R, Real.exp (s j)
  set B := ∑ j ∈ (Finset.univ : Finset ι) \ R, Real.exp (s j)
  have hA : 0 ≤ A := Finset.sum_nonneg (fun j _ => le_of_lt (Real.exp_pos _))
  have hB : 0 ≤ B := Finset.sum_nonneg (fun j _ => le_of_lt (Real.exp_pos _))
  have hec : 1 ≤ Real.exp c := Real.one_le_exp hc
  have hD : 0 < (∑ j : ι, Real.exp (s j)) := by
    apply Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  have hD2 : 0 < Real.exp c * A + B := boost_den_pos R c s
  have hD_eq : (∑ j : ι, Real.exp (s j)) = A + B := by
    have hsplit := Finset.sum_sdiff (Finset.subset_univ R)
      (f := fun j : ι => Real.exp (s j))
    rw [← hsplit]
    ring
  rw [hD_eq]
  have h1 : A / (A + B) ≤ (Real.exp c * A) / (Real.exp c * A + B) := by
    rw [div_le_div_iff₀ (by linarith) hD2]
    nlinarith [hA, hB, hec, mul_nonneg hA (sub_nonneg.mpr hec)]
  exact h1

theorem regionMass_boost_gt {ι : Type*} [Fintype ι] [Nonempty ι]
    [DecidableEq ι] (R : Finset ι) (c : ℝ) (s : ι → ℝ) (hR : R.Nonempty)
    (hc : 0 < c)
    (hB : 0 < ∑ j ∈ (Finset.univ : Finset ι) \ R, Real.exp (s j)) :
    regionMass R s < regionMass R (boostLogit R c s) := by
  rw [regionMass_boost_formula R c s, regionMass_eq_sum_div R s]
  set A := ∑ j ∈ R, Real.exp (s j)
  set B := ∑ j ∈ (Finset.univ : Finset ι) \ R, Real.exp (s j)
  have hApos : 0 < A :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) hR
  have hsum_eq : (∑ j : ι, Real.exp (s j)) = A + B := by
    have hsplit := Finset.sum_sdiff (Finset.subset_univ R)
      (f := fun j : ι => Real.exp (s j))
    rw [← hsplit]
    ring
  have hDpos : 0 < A + B := by
    rw [← hsum_eq]
    exact Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  have hD2pos : 0 < Real.exp c * A + B := boost_den_pos R c s
  rw [hsum_eq, div_lt_div_iff₀ hDpos hD2pos]
  have hec : 1 < Real.exp c := by
    simpa using Real.exp_lt_exp.mpr hc
  have hdiff : 0 < (A * B) * (Real.exp c - 1) :=
    mul_pos (mul_pos hApos (by simpa using hB)) (sub_pos.mpr hec)
  nlinarith [hdiff]

theorem regionLoss_boost_le {ι : Type*} [Fintype ι] [Nonempty ι]
    [DecidableEq ι] (R : Finset ι) (c : ℝ) (s : ι → ℝ) (hc : 0 ≤ c) :
    regionLoss R (boostLogit R c s) ≤ regionLoss R s := by
  by_cases hR : R.Nonempty
  · rw [regionLoss_eq_neg_log R _ hR, regionLoss_eq_neg_log R s hR]
    have h1 := regionMass_boost_ge R c s hc
    have hpos := regionMass_pos R s hR
    have hlog := Real.log_le_log hpos h1
    linarith
  · simp [regionLoss, hR]

theorem regionLoss_boost_lt {ι : Type*} [Fintype ι] [Nonempty ι]
    [DecidableEq ι] (R : Finset ι) (c : ℝ) (s : ι → ℝ) (hR : R.Nonempty)
    (hc : 0 < c)
    (hB : 0 < ∑ j ∈ (Finset.univ : Finset ι) \ R, Real.exp (s j)) :
    regionLoss R (boostLogit R c s) < regionLoss R s := by
  rw [regionLoss_eq_neg_log R _ hR, regionLoss_eq_neg_log R s hR]
  have hlt := regionMass_boost_gt R c s hR hc hB
  have hpos := regionMass_pos R s hR
  have hlog := Real.log_lt_log hpos hlt
  linarith

/-- 区域质量 odds：`P/(1−P)`。 -/
noncomputable def regionOdds {ι : Type*} [Fintype ι] (R : Finset ι)
    (s : ι → ℝ) : ℝ :=
  regionMass R s / (1 - regionMass R s)

theorem regionOdds_boost {ι : Type*} [Fintype ι] [Nonempty ι]
    [DecidableEq ι] (R : Finset ι) (c : ℝ) (s : ι → ℝ) (hR : R.Nonempty)
    (hB : 0 < ∑ j ∈ (Finset.univ : Finset ι) \ R, Real.exp (s j)) :
    regionOdds R (boostLogit R c s) = Real.exp c * regionOdds R s := by
  set A := ∑ j ∈ R, Real.exp (s j)
  set B := ∑ j ∈ (Finset.univ : Finset ι) \ R, Real.exp (s j)
  have hA : 0 < A := Finset.sum_pos (fun j _ => Real.exp_pos _) hR
  have hsum_eq : (∑ j : ι, Real.exp (s j)) = A + B := by
    have hsplit := Finset.sum_sdiff (Finset.subset_univ R)
      (f := fun j : ι => Real.exp (s j))
    rw [← hsplit]
    ring
  have hD1 : 0 < Real.exp c * A + B := boost_den_pos R c s
  have hD0 : 0 < A + B := by
    rw [← hsum_eq]
    exact Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  unfold regionOdds
  rw [regionMass_boost_formula R c s, regionMass_eq_sum_div R s, hsum_eq]
  have hP1 : Real.exp c * A / (Real.exp c * A + B) ≠ 1 := by
    intro h
    have hnum : Real.exp c * A = Real.exp c * A + B := by
      field_simp [ne_of_gt hD1] at h
      linarith
    have : B = 0 := by linarith
    exact ne_of_gt hB this
  have hP0 : A / (A + B) ≠ 1 := by
    intro h
    have hnum : A = A + B := by
      field_simp [ne_of_gt hD0] at h
      linarith
    have : B = 0 := by linarith
    exact ne_of_gt hB this
  have h1 : (1 : ℝ) - Real.exp c * A / (Real.exp c * A + B)
      = B / (Real.exp c * A + B) := by
    field_simp [ne_of_gt hD1]
    ring
  have h0 : (1 : ℝ) - A / (A + B) = B / (A + B) := by
    field_simp [ne_of_gt hD0]
    ring
  rw [h1, h0]
  field_simp [ne_of_gt hB, ne_of_gt hD1, ne_of_gt hD0]
  ring

/-! ### GRA-6：消息残差分解与区域均值特例 -/

theorem message_eq_mean_add_residual {ι : Type*} [Fintype ι] [Nonempty ι]
    {d : ℕ} (w : ι → ℝ) (hw : (∑ i : ι, w i) = 1)
    (v : ι → Fin d → ℝ) :
    InstanceContentBinding.convexPool w v
      = fun k => tokenMean v k
          + ∑ j : ι, w j * (v j k - tokenMean v k) := by
  funext k
  unfold InstanceContentBinding.convexPool tokenMean
  set m := (1 / (Fintype.card ι : ℝ)) * ∑ j : ι, v j k with hm
  have hsum : (∑ j : ι, w j * (v j k - m))
      = (∑ j : ι, w j * v j k) - m := by
    calc
      (∑ j : ι, w j * (v j k - m))
          = ∑ j : ι, (w j * v j k - w j * m) := by
            apply Finset.sum_congr rfl
            intro j _
            ring
      _ = (∑ j : ι, w j * v j k) - ∑ j : ι, w j * m := by
            rw [Finset.sum_sub_distrib]
      _ = (∑ j : ι, w j * v j k) - (∑ j : ι, w j) * m := by
            rw [Finset.sum_mul]
      _ = (∑ j : ι, w j * v j k) - m := by
            rw [hw, one_mul]
  rw [hsum]
  ring

theorem message_residual_split {ι : Type*} [Fintype ι] [Nonempty ι]
    [DecidableEq ι] {d : ℕ} (w : ι → ℝ) (hw : (∑ i : ι, w i) = 1)
    (R : Finset ι) (v : ι → Fin d → ℝ) :
    InstanceContentBinding.convexPool w v
      = fun k => tokenMean v k
          + (∑ j ∈ R, w j * (v j k - tokenMean v k))
          + (∑ j ∈ (Finset.univ : Finset ι) \ R,
              w j * (v j k - tokenMean v k)) := by
  funext k
  have h := congrFun (message_eq_mean_add_residual w hw v) k
  rw [h]
  have hsplit := Finset.sum_sdiff (Finset.subset_univ R)
    (f := fun j : ι => w j * (v j k - tokenMean v k))
  rw [← hsplit]
  ring

theorem message_residual_region_decomp {ι : Type*} [Fintype ι] [Nonempty ι]
    [DecidableEq ι] {d : ℕ} (w : ι → ℝ) (hw : (∑ i : ι, w i) = 1)
    (R : Finset ι) (hP : 0 < ∑ j ∈ R, w j)
    (hQ : 0 < ∑ j ∈ (Finset.univ : Finset ι) \ R, w j)
    (v : ι → Fin d → ℝ) :
    let P := ∑ j ∈ R, w j
    let Q := ∑ j ∈ (Finset.univ : Finset ι) \ R, w j
    InstanceContentBinding.convexPool w v
      = fun k => tokenMean v k
          + P * ((1 / P) * ∑ j ∈ R, w j * (v j k - tokenMean v k))
          + Q * ((1 / Q) * ∑ j ∈ (Finset.univ : Finset ι) \ R,
              w j * (v j k - tokenMean v k)) := by
  intro P Q
  have hPne : P ≠ 0 := ne_of_gt hP
  have hQne : Q ≠ 0 := ne_of_gt hQ
  funext k
  have h := congrFun (message_residual_split w hw R v) k
  rw [h]
  field_simp [hPne, hQne]

theorem regionUniform_message_eq_regionMean {ι : Type*} [Fintype ι]
    [DecidableEq ι] {d : ℕ} (R : Finset ι)
    (v : ι → Fin d → ℝ) :
    InstanceContentBinding.convexPool
        (fun j => if j ∈ R then ((R.card : ℝ))⁻¹ else 0) v
      = fun k => ((R.card : ℝ))⁻¹ * ∑ j ∈ R, v j k := by
  funext k
  unfold InstanceContentBinding.convexPool
  have hzero : ∀ j ∈ (Finset.univ : Finset ι), j ∉ R →
      (if j ∈ R then ((R.card : ℝ))⁻¹ else 0) * v j k = 0 := by
    intro j _ hj
    simp [hj]
  have hsub := Finset.sum_subset (Finset.subset_univ R) hzero
  rw [← hsub]
  have hcongr : ∀ j ∈ R,
      (if j ∈ R then ((R.card : ℝ))⁻¹ else 0) * v j k
        = ((R.card : ℝ))⁻¹ * v j k := by
    intro j hj
    simp [hj]
  rw [Finset.sum_congr rfl hcongr, Finset.mul_sum]

/-! ### GRA-7：空 target / no-op / B=1 聚合 -/

theorem meanOverTargets_empty_guard {P : Type*} [Fintype P]
    (l : P → ℝ) (hP : ¬ Nonempty P) : meanOverTargets l = 0 := by
  classical
  unfold meanOverTargets
  rw [if_neg hP]

theorem meanOverTargets_fin_one (l : Fin 1 → ℝ) :
    meanOverTargets l = l 0 := by
  classical
  unfold meanOverTargets
  have hPne : Nonempty (Fin 1) := ⟨(0 : Fin 1)⟩
  rw [if_pos hPne]
  simp

theorem meanOverTargets_nonneg {P : Type*} [Fintype P]
    (l : P → ℝ) (hl : ∀ p, 0 ≤ l p) : 0 ≤ meanOverTargets l := by
  classical
  unfold meanOverTargets
  by_cases hP : Nonempty P
  · rw [if_pos hP]
    apply div_nonneg
    · exact Finset.sum_nonneg (fun p _ => hl p)
    · exact_mod_cast Nat.cast_nonneg _
  · rw [if_neg hP]

theorem targetLoss_all_empty {P : Type*} [Fintype P]
    {ι : Type*} [Fintype ι] [Nonempty ι]
    (R : P → Finset ι) (s : P → ι → ℝ) (h : ∀ p, R p = ∅) :
    targetLoss R s = 0 := by
  classical
  unfold targetLoss meanOverTargets
  by_cases hP : Nonempty P
  · rw [if_pos hP]
    have hsum : (∑ p : P, regionLoss (R p) (s p)) = 0 := by
      apply Finset.sum_eq_zero
      intro p _
      simp [h p, regionLoss]
    rw [hsum, zero_div]
  · rw [if_neg hP]

theorem totalLoss_zero_weight (Lbase lreg : ℝ) :
    totalLoss Lbase 0 lreg = Lbase := by
  simp [totalLoss]

end GroundedRegionAttention
