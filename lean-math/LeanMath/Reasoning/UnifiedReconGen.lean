/-
# 统一重建–生成课程（URGC）的代数边界

math/dev.md §2.2.75 把重建、跨模态潜在预测与条件生成组织成一条按「目标可见度」递增的
课程，并规定「源依赖门通过」才允许提高生成权重。本文件只形式化该框架在落地前必须
成立的有限代数核心，不证明训练收敛、语义对齐或生成质量。

- U1 `unified_zero_extra`：跨模态与生成权重为 0 时，统一目标逐值退化为同模态项，
  因此新框架不是与现行重建/JEPA 并行的第二套目标。
- U2 `degenerate_target_prefers_source_free`：当目标退化（如均值图、高频模板 token）时，
  零生成损失的解集恰为「输出与源无关」的函数类；所以生成损失下降不能作为源被使用的证据。
- U3 `gen_advance_*`：源依赖门与回退上界组成的推进判据满足「门未过不推进」与
  「到上界必前进」，与 CurriculumDynamicGating 同构，避免训练死锁。
- U4 `quotient_equality_not_pointwise`：商空间一致不蕴含逐点相等，故对齐目标不能写成
  `Z_I = Z_T`；`quotient_eq_of_pointwise` 给出唯一成立的单向蕴含。
- U5 `positive_recon_weight_does_not_exclude_collapse`：只要各项非负且在常数解处取零，
  正的（masked）重建权重不排除常数塌缩解，不能把「重建权重为正」当作反塌缩保证。
-/

import Mathlib

namespace UnifiedReconGen

/-! ## U1 统一目标的退化一致性 -/

/-- 统一目标：同模态项 + 跨模态潜在项 + 跨模态生成项。权重均由课程给出。 -/
def unified (rec cross gen wx wg : ℝ) : ℝ := rec + wx * cross + wg * gen

/-- 当跨模态与生成权重为 0 时，统一目标逐值等于同模态重建/JEPA 项。
    这只保证接口退化，不证明同模态项本身能防止塌缩（见 U5）。 -/
theorem unified_zero_extra (rec cross : ℝ) :
    unified rec cross 0 0 0 = rec := by
  simp [unified]

/-- 权重非负时，提高生成权重只会线性增加生成项的贡献，不会改变其它项的相对构造。
    该引理只用于说明调度是「加性重加权」而非替换目标，不涉及梯度或优化动力学。 -/
theorem unified_additive_in_gen (rec cross gen wx : ℝ) (wg1 wg2 : ℝ) :
    unified rec cross gen wx wg2 - unified rec cross gen wx wg1
      = (wg2 - wg1) * gen := by
  simp [unified]
  ring

/-! ## U2 生成损失不辨识源使用 -/

/-- 平方误差：预测 `a` 对目标 `b`。 -/
def sqLoss (a b : ℝ) : ℝ := (a - b) ^ 2

/-- 平方损失非负。 -/
theorem sqLoss_nonneg (a b : ℝ) : 0 ≤ sqLoss a b := by
  unfold sqLoss
  exact sq_nonneg _

/-- 当目标恒为常数 `c` 时，零损失的函数类恰为「对所有源都输出 `c`」。
    这类解不读取源输入，因此生成损失为 0 不蕴含源被使用。反方向也成立：
    任何使用源且输出偏离 `c` 的解都有正损失。该结论依赖目标退化这一前提，
    不推广到真实多模态目标分布。 -/
theorem degenerate_target_prefers_source_free (c : ℝ) (f : ℝ → ℝ) :
    (∀ s, sqLoss (f s) c = 0) ↔ (∀ s, f s = c) := by
  constructor
  · intro h s
    have hs := h s
    simp [sqLoss] at hs
    exact sub_eq_zero.mp hs
  · intro h s
    simp [sqLoss, h s]

/-! ## U3 源依赖门控的推进安全 -/

/-- 生成阶段的推进判据：源依赖门通过，或训练进度到达回退上界 `t_max`。 -/
def genAdvance (gate : Bool) (t t_max : ℝ) : Prop := gate = true ∨ t ≥ t_max

/-- 门未通过且未到回退上界时，绝不推进到生成阶段。 -/
theorem gen_no_advance_when_gate_fails (t t_max : ℝ) (h_before_max : ¬ t ≥ t_max) :
    ¬ genAdvance false t t_max := by
  intro h
  rcases h with (h_gate | h_t)
  · cases h_gate
  · exact h_before_max h_t

/-- 前进性：到达回退上界时强制推进，避免门控因指标噪声永不满足而卡死。 -/
theorem gen_eventually_advances (gate : Bool) (t t_max : ℝ) (h : t ≥ t_max) :
    genAdvance gate t t_max :=
  Or.inr h

/-- 充要刻画：不推进当且仅当门未通过且未到回退上界。 -/
theorem gen_not_advance_iff (t t_max : ℝ) :
    ¬ genAdvance false t t_max ↔ ¬ t ≥ t_max := by
  constructor
  · intro h
    by_contra h_ge
    exact h (gen_eventually_advances false t t_max h_ge)
  · intro h_before
    exact gen_no_advance_when_gate_fails t t_max h_before

/-- 门通过时允许推进，与回退上界无关；这是「通过即允许」的方向，不保证训练收益。 -/
theorem gen_advance_when_gate_passes (t t_max : ℝ) :
    genAdvance true t t_max :=
  Or.inl rfl

/-! ## U4 商空间一致与逐点相等 -/

/-- 商空间读出 `Q` 相等不蕴含逐点相等：存在非平凡 `Q` 与不同点给出相同读出。
    因此把跨模态对齐写成 `Z_I = Z_T` 是过强条件。 -/
theorem quotient_equality_not_pointwise :
    ∃ (Q : ℝ → ℝ) (z₁ z₂ : ℝ), z₁ ≠ z₂ ∧ Q z₁ = Q z₂ :=
  ⟨fun _ => 0, 0, 1, by norm_num, rfl⟩

/-- 逐点相等则商空间读出相等；这是唯一成立的单向蕴含。 -/
theorem quotient_eq_of_pointwise (Q : ℝ → ℝ) {z₁ z₂ : ℝ} (h : z₁ = z₂) :
    Q z₁ = Q z₂ := by
  rw [h]

/-! ## U5 重建地板不排除塌缩 -/

/-- 若同模态与跨模态项在常数解 `c` 处均取零且各项非负、权重非负，则任意正的
    重建权重下 `c` 仍是联合目标的全局最小点。故「重建权重永不归零」不能作为
    反塌缩保证，健康判定仍须检查能量、有效秩与单侧塌缩。 -/
theorem positive_recon_weight_does_not_exclude_collapse
    (Lrec Lcross : ℝ → ℝ) (wrec wcross c : ℝ)
    (hwr : 0 ≤ wrec) (hwc : 0 ≤ wcross)
    (hr0 : Lrec c = 0) (hc0 : Lcross c = 0)
    (hrnn : ∀ z, 0 ≤ Lrec z) (hcnn : ∀ z, 0 ≤ Lcross z) :
    ∀ z, wrec * Lrec c + wcross * Lcross c
      ≤ wrec * Lrec z + wcross * Lcross z := by
  intro z
  simp [hr0, hc0]
  have h1 : 0 ≤ wrec * Lrec z := mul_nonneg hwr (hrnn z)
  have h2 : 0 ≤ wcross * Lcross z := mul_nonneg hwc (hcnn z)
  linarith

end UnifiedReconGen
