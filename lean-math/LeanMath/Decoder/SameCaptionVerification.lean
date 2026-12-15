import Mathlib
import LeanMath.Encoder.PairedCrossMoment

/-! # 同 caption 反事实验证（SCCV，DEV §2.2.140.2）

ITM（§2.2.140.1）是 **K 路不同 caption** 的匹配：负例来自其他样本的 caption。
SCCV 把负例改成**同一 caption + 单因子反事实源**，因此：

1. 正负两支文本完全相同，任何 caption/位置先验只能给两支加同一偏移；
2. 若 scorer 忽略源，两支得分相等，损失不低于 `2 ln 2`（`scsv_floor`）；
3. 只要两支得分出现「正例升、负例降」的差，损失就严格下降
   （`scsv_strict_of_gt_lt`）；特别地，`(ε, -ε)` 在 `ε > 0` 时严格低于下界
   （`scsv_descent_witness`）；
4. 反之，若 `scsvLoss sp sn < 2 ln 2`，则必有 `sp ≠ sn`
   （`scsv_below_floor_implies_gap`）——低于先验下界的唯一方式是源相关的得分差；
5. 若反事实源与正源得分相同（`sp = sn`），损失只能停在下界及以上
   （`scsv_floor`），先验无法把它压下去。

不覆盖：真实 reader 的源敏感性、因子可辨识性、优化可达、decoder 生成转移、
检索或跨模态对齐收益。
-/

namespace SameCaptionVerification

noncomputable section

open PairedCrossMoment

/-- SCCV 两支损失：正例得分 `sp` 走 `negLogistic`，负例得分 `sn` 走
`negLogistic (-sn)`（即 `-log (1 - σ(sn))`）。两支共享同一 caption。 -/
def scsvLoss (sp sn : ℝ) : ℝ := negLogistic sp + negLogistic (-sn)

/-- 把同分情形写成乘积的 log：`(1+e^s)(1+e^{-s})`。 -/
theorem scsvLoss_self_eq_log_mul (s : ℝ) :
    scsvLoss s s = Real.log ((1 + Real.exp s) * (1 + Real.exp (-s))) := by
  unfold scsvLoss negLogistic
  rw [← Real.log_mul (by positivity) (by positivity)]
  ring

/-- 同分时的乘积下界：`(1+e^s)(1+e^{-s}) ≥ 4`。 -/
theorem one_add_exp_mul_ge_four (s : ℝ) :
    (4 : ℝ) ≤ (1 + Real.exp s) * (1 + Real.exp (-s)) := by
  have hs : 0 < Real.exp s := Real.exp_pos s
  have ht : 0 < Real.exp (-s) := Real.exp_pos (-s)
  have hmul : Real.exp s * Real.exp (-s) = 1 := by
    rw [← Real.exp_add]
    simp
  have hsq : 0 ≤ (Real.exp s - Real.exp (-s)) ^ 2 := sq_nonneg _
  nlinarith

/-- S1（先验下界）：忽略源时两支同分，损失不低于 `2 ln 2`。
任何 caption/位置先验都只能给两支加同一偏移，因此不能把损失压到下界以下。 -/
theorem scsv_floor (s : ℝ) : 2 * Real.log 2 ≤ scsvLoss s s := by
  rw [scsvLoss_self_eq_log_mul]
  have h4 : (0 : ℝ) < 4 := by norm_num
  have hge := one_add_exp_mul_ge_four s
  have hlog := Real.log_le_log h4 hge
  have hlog4 : Real.log (4 : ℝ) = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
    ring
  linarith

/-- S1'：零得分处恰取下界 `2 ln 2`（源无关 scorer 的唯一最优）。 -/
theorem scsv_floor_at_zero : scsvLoss 0 0 = 2 * Real.log 2 := by
  unfold scsvLoss
  rw [negLogistic_zero]
  have h : negLogistic (-(0 : ℝ)) = Real.log 2 := by
    simpa using negLogistic_zero
  rw [h]
  ring

/-- S2（严格下降见证）：正例得分 `ε`、负例得分 `-ε` 时损失为
`2 · negLogistic ε`；`ε > 0` 时它严格低于 `2 ln 2`。
这就是「源相关得分差可以逃出先验下界」的代数形式。 -/
theorem scsv_descent_witness {ε : ℝ} (hε : 0 < ε) :
    scsvLoss ε (-ε) < 2 * Real.log 2 := by
  have hanti : negLogistic ε < negLogistic 0 :=
    negLogistic_strictAnti hε
  have h0 : negLogistic 0 = Real.log 2 := negLogistic_zero
  unfold scsvLoss
  rw [neg_neg]
  linarith

/-- S3（严格单调）：若正例得分升高且负例得分降低，损失严格下降。
⇒ 损失只对「源相关的得分差」产生一阶响应，而不是对共同偏移。 -/
theorem scsv_strict_of_gt_lt {sp sp' sn sn' : ℝ}
    (hsp : sp < sp') (hsn : sn' < sn) :
    scsvLoss sp' sn' < scsvLoss sp sn := by
  have h1 : negLogistic sp' < negLogistic sp := negLogistic_strictAnti hsp
  have h2 : negLogistic (-sn') < negLogistic (-sn) := by
    exact negLogistic_strictAnti (by linarith)
  unfold scsvLoss
  linarith

/-- S4（唯一逃逸方式）：损失低于 `2 ln 2` ⇒ 两支得分必不相等。
即低于先验下界必然要求源相关的得分差；`sp = sn` 时只能停在下界及以上。 -/
theorem scsv_below_floor_implies_gap {sp sn : ℝ}
    (h : scsvLoss sp sn < 2 * Real.log 2) : sp ≠ sn := by
  intro heq
  rw [heq] at h
  exact absurd h (not_lt_of_ge (scsv_floor sn))

end

end SameCaptionVerification
