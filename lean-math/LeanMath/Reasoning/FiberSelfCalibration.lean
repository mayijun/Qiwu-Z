import Mathlib

/-!
# Fiber 自标定估计器的“不自指 / 不塌缩逃逸”标量核心（L-SC-*）

背景：把 `pgsa_nrs_fiber_target_share` / `pgsa_nrs_fiber_floor_share` 从常数改为
running quantile / EMA buffer 的 self-feedback 时，必须满足：
1. 估计器统计量 stop-grad，且锚定在独立/冻结参考分布上（不自指）；
2. 自指版本（target/floor 直接跟随当前 share）在数学上不会产生非塌缩/匹配梯度，
   share 塌缩到 0 是零损失不动点（塌缩逃逸）；
3. 锚定正 target/floor 时，s=0 损失严格为正，且非塌缩项在 s<floor 时随 s
   增大而严格下降，最小化把 share 推向 floor；
4. 参考序列（stop-grad 观测）的 EMA/凸组合下界保持：若参考观测都 ≥ c>0，
   则 buffer 永远 ≥ c，因此 floor/target 不会被当前塌缩 share 拉低。

边界：本文件只形式化标量优化/统计不变量的核心命题，不涉及自动微分实现细节；
stop-grad 语义对应“参考序列 x_k 与当前优化变量 s 独立”这一建模前提。
-/

namespace FiberSelfCalibration

/-- L-SC-1（自指 target=share、floor=share）：匹配罚项与非塌缩罚项恒为 0，
没有任何非塌缩或目标恢复梯度。 -/
theorem L_SC_1_self_ref_zero (s wt wnc : ℝ) :
    wt * (s - s) ^ 2 + wnc * (max 0 (s - s)) ^ 2 = 0 := by
  simp

/-- L-SC-2（自指缩放 floor = α·share）：当 `0 ≤ α ≤ 1`、`s ≥ 0` 时，
floor 永远不高于 share，非塌缩项 `max 0 (floor - share)` 恒为 0，约束失效。 -/
theorem L_SC_2_self_ref_scaled_floor_zero (s α : ℝ)
    (hs : 0 ≤ s) (hα1 : α ≤ 1) :
    max 0 (α * s - s) = 0 := by
  have hle : α * s - s ≤ 0 := by
    have hmul : α * s ≤ 1 * s := mul_le_mul_of_nonneg_right hα1 hs
    nlinarith
  apply le_antisymm
  · exact max_le (le_refl 0) hle
  · exact le_max_left 0 _

/-- L-SC-2b：自指缩放 floor 下的非塌缩罚项恒为 0。 -/
theorem L_SC_2b_self_ref_scaled_floor_penalty_zero (s α wnc : ℝ)
    (hs : 0 ≤ s) (hα1 : α ≤ 1) :
    wnc * (max 0 (α * s - s)) ^ 2 = 0 := by
  rw [L_SC_2_self_ref_scaled_floor_zero s α hs hα1]
  ring

/-- L-SC-2c（自指缩放 target = α·share, 0≤α<1）：对 s>0 匹配误差严格为正，
最小化匹配项会被拉向 s=0（塌缩吸引子）。 -/
theorem L_SC_2c_self_ref_scaled_target_collapse (s α : ℝ)
    (hs : 0 < s) (hα1 : α < 1) :
    0 < (s - α * s) ^ 2 := by
  have hlt : α * s < 1 * s := mul_lt_mul_of_pos_right hα1 hs
  have hpos : 0 < s - α * s := by nlinarith
  exact sq_pos_of_pos hpos

/-- L-SC-3（锚定正 target）：当 target `t>0`、权重 `wt>0` 时，塌缩点 s=0
的 target-matching 损失严格为正，因此 s=0 不是零损失最优点。 -/
theorem L_SC_3_anchor_target_zero_pos (wt t : ℝ)
    (hwt : 0 < wt) (ht : 0 < t) :
    0 < wt * (0 - t) ^ 2 := by
  have hne : (0 : ℝ) - t ≠ 0 := by linarith
  exact mul_pos hwt (sq_pos_of_ne_zero hne)

/-- L-SC-4（锚定正 floor）：当 floor `f>0`、权重 `wnc>0` 时，塌缩点 s=0
的非塌缩罚项严格为正，零 share 不是零损失最优点。 -/
theorem L_SC_4_anchor_floor_zero_pos (wnc f : ℝ)
    (hwnc : 0 < wnc) (hf : 0 < f) :
    0 < wnc * (max 0 (f - 0)) ^ 2 := by
  have hle : f ≤ max 0 (f - 0) := by
    have hf0 : f - 0 = f := by ring
    rw [hf0]
    exact le_max_right 0 f
  have hpos : 0 < max 0 (f - 0) := lt_of_lt_of_le hf hle
  exact mul_pos hwnc (sq_pos_of_pos hpos)

/-- L-SC-5（锚定 floor 的推升方向）：对 `s1 < s2 ≤ f`、`wnc > 0`，
非塌缩罚项严格递减，最小化该项会把 share 从 s1 推向 f（不塌缩）。 -/
theorem L_SC_5_anchor_floor_push (wnc f s1 s2 : ℝ)
    (hwnc : 0 < wnc) (h12 : s1 < s2) (hs2f : s2 ≤ f) :
    wnc * (max 0 (f - s2)) ^ 2 < wnc * (max 0 (f - s1)) ^ 2 := by
  have h1 : 0 ≤ f - s1 := by linarith
  have h2 : 0 ≤ f - s2 := by linarith
  have hm1 : max 0 (f - s1) = f - s1 :=
    le_antisymm (max_le h1 (le_refl _)) (le_max_right _ _)
  have hm2 : max 0 (f - s2) = f - s2 :=
    le_antisymm (max_le h2 (le_refl _)) (le_max_right _ _)
  rw [hm1, hm2]
  have hnonneg : 0 ≤ f - s2 := by linarith
  have hlt : f - s2 < f - s1 := by linarith
  have hsumpos : 0 < (f - s2) + (f - s1) := by linarith
  have hdifpos : 0 < (f - s1) - (f - s2) := by linarith
  have hprod : 0 < ((f - s1) - (f - s2)) * ((f - s2) + (f - s1)) :=
    mul_pos hdifpos hsumpos
  have hsq : (f - s2) ^ 2 < (f - s1) ^ 2 := by
    nlinarith [hprod]
  exact mul_lt_mul_of_pos_left hsq hwnc

/-- L-SC-6（参考 EMA 的正下界保持）：若 stop-grad 参考观测 `x k ≥ c>0`、
buffer 初值 `b 0 ≥ c`、`0≤α≤1`，则 EMA 递推 `b(k+1)=(1-α)b k + α x k`
永远保持 `b k ≥ c>0`，故锚定 target/floor 不会被当前塌缩 share 拉低。 -/
theorem L_SC_6_reference_ema_lower_bound (c α : ℝ) (b x : ℕ → ℝ)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hb0 : c ≤ b 0) (hx : ∀ k, c ≤ x k)
    (hupd : ∀ k, b (k + 1) = (1 - α) * b k + α * x k) :
    ∀ k, c ≤ b k := by
  intro k
  induction k with
  | zero => exact hb0
  | succ k ih =>
      rw [hupd k]
      have h1 : 0 ≤ (1 - α) * (b k - c) :=
        mul_nonneg (by linarith) (by linarith)
      have h2 : 0 ≤ α * (x k - c) :=
        mul_nonneg hα0 (by linarith [hx k])
      have heq : (1 - α) * b k + α * x k - c
          = (1 - α) * (b k - c) + α * (x k - c) := by ring
      linarith

/-- L-SC-7（参考分布凸组合/分位锚定的正下界）：若有限参考样本 `x i ≥ c>0`
且权重 `w i ≥ 0` 归一（`∑ w i = 1`），则加权平均（以及参考分布支撑的
下界）仍 `≥ c>0`；可作为 running quantile buffer 的锚定下界性质。 -/
theorem L_SC_7_reference_weighted_lower_bound {ι : Type*} (s : Finset ι)
    (w x : ι → ℝ) (c : ℝ)
    (hw0 : ∀ i ∈ s, 0 ≤ w i) (hw : ∑ i ∈ s, w i = 1)
    (hx : ∀ i ∈ s, c ≤ x i) :
    c ≤ ∑ i ∈ s, w i * x i := by
  have hle : ∑ i ∈ s, w i * c ≤ ∑ i ∈ s, w i * x i := by
    exact Finset.sum_le_sum fun i hi =>
      mul_le_mul_of_nonneg_left (hx i hi) (hw0 i hi)
  have hc : ∑ i ∈ s, w i * c = c := by
    rw [← Finset.sum_mul, hw, one_mul]
  linarith

/-- 校准后的有效 target 公式：`max(ref, floor)`，其中 `ref` 是 stop-grad 参考
统计（EMA/分位 buffer），`floor` 是非塌缩下界。 -/
def calibratedTarget (ref floor : ℝ) : ℝ := max ref floor

/-- L-SC-8：校准后的有效 target 始终不小于 floor，消除 `target < floor` 的
目标匹配/下界惩罚冲突。 -/
theorem L_SC_8_calibrated_target_ge_floor (ref floor : ℝ) :
    floor ≤ calibratedTarget ref floor := le_max_right ref floor

/-- L-SC-9：参考 target 严格为正（或 floor 非负且 ref>0）时，校准后 target
仍严格为正，塌缩点 `s=0` 的匹配损失严格为正。 -/
theorem L_SC_9_calibrated_target_pos (ref floor : ℝ) (href : 0 < ref) :
    0 < calibratedTarget ref floor :=
  lt_of_lt_of_le href (le_max_left ref floor)

/-- L-SC-10：参考 EMA 观测满足正下界 `c>0` 时，任意步 buffer 都严格为正；
即使当前 share 塌缩到 0，stop-grad 参考统计也不会被拉低。 -/
theorem L_SC_10_clamped_ema_positive (c α : ℝ) (b x : ℕ → ℝ)
    (hc : 0 < c) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hb0 : c ≤ b 0) (hx : ∀ k, c ≤ x k)
    (hupd : ∀ k, b (k + 1) = (1 - α) * b k + α * x k) :
    ∀ k, 0 < b k := by
  intro k
  exact lt_of_lt_of_le hc
    (L_SC_6_reference_ema_lower_bound c α b x hα0 hα1 hb0 hx hupd k)

end FiberSelfCalibration
