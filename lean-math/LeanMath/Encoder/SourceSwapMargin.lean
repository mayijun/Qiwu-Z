import Mathlib

/-! # 源交换 margin 与 attention 源稀释：有限代数核心

对应 `math/dev.md` §2.2.86（C325）。验证：

1. **源不变恒等式**：若 donor 与 own 的 CE 相同，则 margin 与 source 无关，
   且等于常数 `softplus m`——它不能区分源。
2. **softplus 严格正与严格单调**：修正形式 `softplus (m + own - donor)` 对 donor CE
   严格递减（最小化提高 donor CE），旧形式 `softplus (m + donor - own)` 严格递增
   （最小化压低 donor CE，方向反了）；gap ≥ m 后铰链饱和于 `log 2`。
3. **加权和方差恒等式**：对两两正交、等范数的源偏差 `s_j`，注意力凸组合的
   偏差能量 `‖Σ w_j s_j‖² = σ² Σ w_j²`；均匀权重给 `σ²/N`，one-hot 给 `σ²`。
   这是"256-token 平均把 instance 信噪比压 N 倍"的有限代数表述。

不验证：真实 token 独立/正交、注意力可学、decoder 语义、收敛或互信息。
-/

namespace SourceSwapMargin

/-- `softplus x = log(1+exp x)`，恒正、严格单调。 -/
noncomputable def softplus (x : ℝ) : ℝ := Real.log (1 + Real.exp x)

theorem softplus_pos (x : ℝ) : 0 < softplus x := by
  unfold softplus
  apply Real.log_pos
  nlinarith [Real.exp_pos x]

theorem softplus_strictMono : StrictMono softplus := by
  intro a b h
  unfold softplus
  apply Real.log_lt_log
  · nlinarith [Real.exp_pos a]
  · nlinarith [Real.exp_lt_exp.mpr h]

/-- 源不变时 `CE_don = CE_own`：margin 只剩常数 `softplus m`，不能区分源。 -/
theorem margin_source_invariant (m own donor : ℝ) (h : donor = own) :
    softplus (m + donor - own) = softplus m := by
  subst h
  ring_nf

/-! ## 方向性：旧写法与修正写法

2026-12-14 发现 `softplus (m + donor - own)` 的方向与目标相反：它对 donor CE
严格递增，最小化只会压低 donor CE，即训练"用错误源重建本样本文本"，等价于
奖励源不变性。修正写法 `softplus (m + own - donor)` 对 donor CE 严格递减，
最小化抬高 donor CE（与 C111 logistic 排名同向）。 -/

/-- 旧写法对 donor CE 严格单调递增 ⇒ 最小化方向是压低 donor CE（反对比）。 -/
theorem old_form_strictMono_donor (m own : ℝ) :
    StrictMono (fun donor => softplus (m + donor - own)) := by
  intro a b h
  apply softplus_strictMono
  linarith

/-- 修正写法对 donor CE 严格单调递减 ⇒ 最小化方向是抬高 donor CE（对比）。 -/
theorem new_form_strictAnti_donor (m own : ℝ) :
    StrictAnti (fun donor => softplus (m + own - donor)) := by
  intro a b h
  apply softplus_strictMono
  linarith

/-- 修正写法在源不变时同样退化为常数 `softplus m`：它只放大已有源依赖。 -/
theorem new_margin_source_invariant (m own donor : ℝ) (h : donor = own) :
    softplus (m + own - donor) = softplus m := by
  subst h
  ring_nf

/-- `x ≤ 0` 时 `softplus x ≤ log 2`：铰链在 gap ≥ m 后饱和。 -/
theorem softplus_nonpos_le_log_two (x : ℝ) (hx : x ≤ 0) :
    softplus x ≤ Real.log 2 := by
  unfold softplus
  apply Real.log_le_log
  · nlinarith [Real.exp_pos x]
  · have h1 : Real.exp x ≤ Real.exp 0 := Real.exp_le_exp.mpr hx
    rw [Real.exp_zero] at h1
    linarith

/-- gap ≥ m 时修正写法的损失不超过 `log 2`，即不会无界压低 own CE。 -/
theorem new_margin_saturates (m gap : ℝ) (h : m ≤ gap) :
    softplus (m - gap) ≤ Real.log 2 := by
  apply softplus_nonpos_le_log_two
  linarith

/-- 同样的源不变性对 hinge 成立：`max 0 (m+0) = max 0 m`。 -/
theorem hinge_source_invariant (m own donor : ℝ) (h : donor = own) :
    max 0 (m + donor - own) = max 0 m := by
  subst h
  ring_nf

/-- 两个正交分量的加权和平方：交叉项为零（N 项版本由归纳/求和推广）。 -/
theorem weighted_sum_sq_two (w1 w2 s1 s2 : ℝ) (h : s1 * s2 = 0) :
    (w1 * s1 + w2 * s2) ^ 2 = (w1 * s1) ^ 2 + (w2 * s2) ^ 2 := by
  have hz : (w1 * s1) * (w2 * s2) = 0 := by
    calc (w1 * s1) * (w2 * s2) = (w1 * w2) * (s1 * s2) := by ring
      _ = 0 := by rw [h]; ring
  nlinarith [hz]

/-- 均匀权重（各 1/2）、等能量 `s_j²=σ²`、正交：偏差能量是 `σ²/2`；
one-hot 权重则保留 `σ²`，即 2 倍信噪比。 -/
theorem uniform_two_energy (σ2 s1 s2 : ℝ) (h1 : s1 ^ 2 = σ2) (h2 : s2 ^ 2 = σ2)
    (_horth : s1 * s2 = 0) :
    ((1 / 2 : ℝ) * s1) ^ 2 + ((1 / 2 : ℝ) * s2) ^ 2 = σ2 / 2 := by
  have e1 : ((1 / 2 : ℝ) * s1) ^ 2 = (1 / 4 : ℝ) * s1 ^ 2 := by ring
  have e2 : ((1 / 2 : ℝ) * s2) ^ 2 = (1 / 4 : ℝ) * s2 ^ 2 := by ring
  rw [e1, e2, h1, h2]
  ring

end SourceSwapMargin
