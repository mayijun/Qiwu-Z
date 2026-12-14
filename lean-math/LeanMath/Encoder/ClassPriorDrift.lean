import Mathlib

/-! # 类先验漂移与类平衡重加权：常量后验下的聚合梯度

对应 `math/dev.md` §2.2.81。C315 的 200 步冻结锚出现**类别漂移**：图像侧把
预测集中到训练流的高频类、丢掉低频类。本文件把这一现象写成有限代数的
“常量后验聚合梯度”，并区分两种固定点：

1. **不加权**：若所有类权重为 1，则常量后验 `p = π`（训练流类先验）是聚合
   梯度的零点；也就是说，图像侧在无实例信息时被推向“输出训练流先验”。
2. **类平衡重加权**：取 `w_c = (K π_c)⁻¹` 后，`p = 1/K`（均匀后验）是零点，
   而 `p = π` 在 `π` 非均匀时**不再是**零点；先验剥削不再是一阶下降方向。
3. **损失比较**：类平衡权重下，常量预测 `q = π` 的期望损失不低于均匀预测
   `q = 1/K` 的损失 `log K`（AM-GM；只证常量预测类，不证优化收敛）。
4. **cap=1 有界变体**：对归一化权重取 `min(·,1)` 后，固定点质量
   `π_j · min((Kπ_j)⁻¹,1)` 在高频分支等于 `K⁻¹`（彼此均匀），在长尾分支等于
   `π_j`（不被放大）；C317 用它把单样本权重压到 ≤1，避免 B=1 下极端长尾
   样本支配总损失。

这些命题只描述**常量后验/无实例信息**这一层的聚合梯度，不证明真实图像
携带哪些信息、不证明训练收敛或测试 top-1 改善，也不覆盖 masked 候选集带来
的逐行分母差异（正文说明其逐 mask 版本）。聚合梯度省略了 logit 雅可比
`J_u(z)ᵀ` 的左乘；固定点结论要求该雅可比在单纯形差空间上单射，见正文。
-/

namespace ClassPriorDrift

open Finset

variable {ι : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι]

/-- 常量后验 `p` 下，类 `c` 的样本对表示的第 `j` 个 logit 的聚合梯度
（省略 logit 雅可比的左乘）：`Σ_c w_c π_c (p_j - 1{c=j})`。 -/
noncomputable def aggregateGrad (w π p : ι → ℝ) (j : ι) : ℝ :=
  ∑ c, w c * π c * (p j - if c = j then (1 : ℝ) else 0)

omit [Nonempty ι] in
/-- 聚合梯度可写成“总权重 × 后验 − 加权先验”的差。 -/
theorem aggregateGrad_eq (w π p : ι → ℝ) (j : ι) :
    aggregateGrad w π p j = (∑ c, w c * π c) * p j - w j * π j := by
  have h2 : (∑ c, w c * π c * (if c = j then (1 : ℝ) else 0)) = w j * π j := by
    rw [Finset.sum_eq_single j]
    · simp
    · intro b _ hb
      simp [hb]
    · intro hj
      exact absurd (Finset.mem_univ j) hj
  unfold aggregateGrad
  calc
    (∑ c, w c * π c * (p j - if c = j then (1 : ℝ) else 0))
        = ∑ c, (w c * π c * p j - w c * π c * (if c = j then (1 : ℝ) else 0)) := by
          apply Finset.sum_congr rfl
          intro c _
          ring
    _ = (∑ c, w c * π c * p j) - ∑ c, w c * π c * (if c = j then (1 : ℝ) else 0) := by
          rw [Finset.sum_sub_distrib]
    _ = (∑ c, w c * π c) * p j - w j * π j := by
          rw [← Finset.sum_mul, h2]

omit [Nonempty ι] in
/-- 不加权时，常量后验 `p = π` 是聚合梯度的零点：训练流先验本身是一个
不动点，图像侧没有实例信息时会被推向它。 -/
theorem prior_stationary_unweighted (π p : ι → ℝ) (hsum : ∑ c, π c = 1)
    (hp : ∀ c, p c = π c) :
    ∀ j, aggregateGrad (fun _ => (1 : ℝ)) π p j = 0 := by
  intro j
  rw [aggregateGrad_eq]
  simp [hsum, hp j]

omit [DecidableEq ι] in
/-- 类平衡权重 `w_c = (K π_c)⁻¹` 的总质量：`Σ_c w_c π_c = 1`。 -/
theorem balanced_mass (π : ι → ℝ) (hpos : ∀ c, π c ≠ 0) :
    ∑ c, ((Fintype.card ι : ℝ) * π c)⁻¹ * π c = 1 := by
  have hK : (Fintype.card ι : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  have hterm : ∀ c, ((Fintype.card ι : ℝ) * π c)⁻¹ * π c = (Fintype.card ι : ℝ)⁻¹ := by
    intro c
    rw [mul_inv]
    field_simp [hpos c, hK]
  calc
    ∑ c, ((Fintype.card ι : ℝ) * π c)⁻¹ * π c
        = ∑ _c : ι, (Fintype.card ι : ℝ)⁻¹ :=
          Finset.sum_congr rfl (fun c _ => hterm c)
    _ = (Fintype.card ι : ℝ) * (Fintype.card ι : ℝ)⁻¹ := by simp
    _ = 1 := mul_inv_cancel₀ hK

/-- 类平衡权重下，均匀常量后验 `p = 1/K` 是聚合梯度的零点。 -/
theorem uniform_stationary_balanced (π p : ι → ℝ) (hpos : ∀ c, π c ≠ 0)
    (hp : ∀ c, p c = (Fintype.card ι : ℝ)⁻¹) :
    ∀ j, aggregateGrad (fun c => ((Fintype.card ι : ℝ) * π c)⁻¹) π p j = 0 := by
  intro j
  have hK : (Fintype.card ι : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  have hmass := balanced_mass (ι := ι) π hpos
  have hw : ((Fintype.card ι : ℝ) * π j)⁻¹ * π j = (Fintype.card ι : ℝ)⁻¹ := by
    rw [mul_inv]
    field_simp [hpos j, hK]
  rw [aggregateGrad_eq, hmass, hp j, hw]
  ring

/-- 类平衡权重下，先验常量后验 `p = π` 在 `π` 非均匀时不是零点：先验剥削
方向仍有一阶梯度。 -/
theorem prior_not_stationary_balanced (π : ι → ℝ) (hpos : ∀ c, π c ≠ 0)
    (hne : π ≠ fun _ => (Fintype.card ι : ℝ)⁻¹) :
    ∃ j, aggregateGrad (fun c => ((Fintype.card ι : ℝ) * π c)⁻¹) π π j ≠ 0 := by
  by_contra h
  push Not at h
  apply hne
  funext j
  have hK : (Fintype.card ι : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  have hmass := balanced_mass (ι := ι) π hpos
  have hw : ((Fintype.card ι : ℝ) * π j)⁻¹ * π j = (Fintype.card ι : ℝ)⁻¹ := by
    rw [mul_inv]
    field_simp [hpos j, hK]
  have hj := h j
  rw [aggregateGrad_eq, hmass, hw] at hj
  linarith

omit [DecidableEq ι] [Nonempty ι] in
/-- cap=1 的高频分支：原始权重未截断时，`π_j · min((Kπ_j)⁻¹, 1) = K⁻¹`，
即高频类的固定点质量相同（彼此均匀）。 -/
theorem capped_head_mass (π : ι → ℝ) (j : ι)
    (hpos : π j ≠ 0) (hK : (Fintype.card ι : ℝ) ≠ 0)
    (h : ((Fintype.card ι : ℝ) * π j)⁻¹ ≤ 1) :
    π j * min (((Fintype.card ι : ℝ) * π j)⁻¹) 1 = (Fintype.card ι : ℝ)⁻¹ := by
  rw [min_eq_left h, mul_inv]
  field_simp [hpos, hK]

omit [DecidableEq ι] [Nonempty ι] in
/-- cap=1 的长尾分支：原始权重大于 1 时被截断，`π_j · min((Kπ_j)⁻¹, 1) = π_j`，
即长尾类只保留自身先验质量、不被放大。 -/
theorem capped_tail_mass (π : ι → ℝ) (j : ι)
    (h : 1 ≤ ((Fintype.card ι : ℝ) * π j)⁻¹) :
    π j * min (((Fintype.card ι : ℝ) * π j)⁻¹) 1 = π j := by
  rw [min_eq_right h, mul_one]

omit [DecidableEq ι] in
/-- 类平衡权重下，常量预测 `q = π` 的期望损失不低于均匀常量预测
`q = 1/K` 的损失 `log K`：先验剥削在损失值上也不更便宜。由加权 AM-GM
`Real.geom_mean_le_arith_mean_weighted` 得到；为避免除法，结论写成乘 `K` 形式。 -/
theorem balanced_prior_loss_ge_uniform (π : ι → ℝ) (hpos : ∀ c, 0 < π c)
    (hsum : ∑ c, π c = 1) :
    (Fintype.card ι : ℝ) * Real.log (Fintype.card ι : ℝ) ≤
      -∑ c, Real.log (π c) := by
  have hKpos : (0 : ℝ) < Fintype.card ι := by
    exact_mod_cast Fintype.card_pos
  have hw : (∑ _c : ι, (Fintype.card ι : ℝ)⁻¹) = 1 := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    field_simp
  have hamgm := Real.geom_mean_le_arith_mean_weighted (s := Finset.univ)
    (w := fun _ : ι => (Fintype.card ι : ℝ)⁻¹) (z := π)
    (fun i _ => by positivity) hw (fun i _ => (hpos i).le)
  have hsum_inv : (∑ i, (Fintype.card ι : ℝ)⁻¹ * π i) = (Fintype.card ι : ℝ)⁻¹ := by
    rw [← Finset.mul_sum, hsum, mul_one]
  have hprod_le : (∏ i : ι, π i ^ ((Fintype.card ι : ℝ)⁻¹)) ≤
      (Fintype.card ι : ℝ)⁻¹ := by
    simpa [hsum_inv] using hamgm
  have hprod_pos : 0 < ∏ i : ι, π i ^ ((Fintype.card ι : ℝ)⁻¹) :=
    Finset.prod_pos (fun i _ => Real.rpow_pos_of_pos (hpos i) _)
  have hlog := Real.log_le_log hprod_pos hprod_le
  rw [Real.log_prod] at hlog
  · rw [Finset.sum_congr rfl (fun i _ => Real.log_rpow (hpos i) _),
        Real.log_inv, ← Finset.mul_sum] at hlog
    have hS : (∑ c, Real.log (π c)) ≤ -((Fintype.card ι : ℝ) * Real.log (Fintype.card ι : ℝ)) := by
      have hmul := mul_le_mul_of_nonneg_left hlog hKpos.le
      calc
        (∑ c, Real.log (π c)) = (Fintype.card ι : ℝ) *
            ((Fintype.card ι : ℝ)⁻¹ * ∑ c, Real.log (π c)) := by
          field_simp
        _ ≤ (Fintype.card ι : ℝ) * (-Real.log (Fintype.card ι : ℝ)) := hmul
        _ = -((Fintype.card ι : ℝ) * Real.log (Fintype.card ι : ℝ)) := by ring
    linarith
  · intro i _
    exact (Real.rpow_pos_of_pos (hpos i) _).ne'

end ClassPriorDrift
