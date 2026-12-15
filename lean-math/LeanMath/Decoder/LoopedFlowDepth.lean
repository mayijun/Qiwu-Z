import Mathlib

/-! # DEV §4.1.12：Z-Flow 的深度回环与逐步读出

本文件只机械化 Looped Z-Flow 的有限维 / 赋范向量空间代数核心：

1. 松弛深度步 `R_F(α,z)=(1-α)z+αF(z)`：α=0 退化为恒等、α=1 退化为 F；
2. 若 `z*` 是 F 的不动点且 F 在 z* 附近全局 Lipschitz 常数为 L，则
   `‖R_F(α,x)-z*‖ ≤ ((1-α)+αL)‖x-z*‖`（0≤α≤1），并对 K 次迭代给出
   `q^K` 误差递推；`0<α` 且 `L<1` 时 `q<1`；
3. 已在不动点上时，任意 loop 数都保持不动点；α=0 时任意 loop 数都不移动；
4. 深度坐标增量之和恒为 1，以及“最后一个 loop 的逐步目标等于教师速度”的
   系数恒等式 `a=1 ⇒ (1-a)v_prev+a v_T=v_T`。

**不覆盖**：学习到的速度场实际 Lipschitz 常数、随机 / minibatch 训练、
概率 flow matching 的分布收敛、深度 ODE 的存在唯一性与 Euler 全局截断误差、
跨 token attention、GPU kernel / 墙钟、端点可解码性或生成质量。
`q<1` 是“回环收敛到不动点”的充分条件，不是 Looped DiT 所代表的有限深度
输运 / 深度 ODE 的必要条件；非收缩 F 仍可有好的有限 K 轨迹。
-/

namespace LoopedFlowDepth

open Finset
open scoped BigOperators

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-! ## 1. 松弛深度步与 K 次回环 -/

/-- 一次松弛深度步；α 是深度步长，不是 flow 时间 t。 -/
noncomputable def relaxStep (F : E → E) (α : ℝ) (z : E) : E :=
  (1 - α) • z + α • F z

/-- 从 z₀ 起进行 K 次共享 F 的深度回环。 -/
noncomputable def loopF (F : E → E) (α : ℝ) : ℕ → E → E
  | 0, z => z
  | k + 1, z => relaxStep F α (loopF F α k z)

@[simp] theorem relaxStep_zero_alpha (F : E → E) (z : E) :
    relaxStep F 0 z = z := by
  simp [relaxStep]

@[simp] theorem relaxStep_one_alpha (F : E → E) (z : E) :
    relaxStep F 1 z = F z := by
  simp [relaxStep]

@[simp] theorem loopF_zero (F : E → E) (α : ℝ) (z : E) :
    loopF F α 0 z = z := rfl

@[simp] theorem loopF_succ (F : E → E) (α : ℝ) (k : ℕ) (z : E) :
    loopF F α (k + 1) z = relaxStep F α (loopF F α k z) := rfl

/-- α=0 时增加 loop 数不产生任何深度计算。 -/
theorem loopF_alpha_zero (F : E → E) (k : ℕ) (z : E) :
    loopF F 0 k z = z := by
  induction k with
  | zero => rfl
  | succ k ih => simp [loopF, ih]

/-- 精确不动点在任意 loop 数后保持不变。 -/
theorem loopF_fixed (F : E → E) (α : ℝ) {zstar : E} (hfix : F zstar = zstar) :
    ∀ k, loopF F α k zstar = zstar
  | 0 => rfl
  | k + 1 => by
      rw [loopF_succ, loopF_fixed F α hfix k]
      simp only [relaxStep, hfix]
      module

/-! ## 2. 不动点误差的一步与 K 步递推 -/

/-- 相对不动点的精确误差分解。 -/
theorem relaxStep_sub_fixed (F : E → E) (α : ℝ) {x zstar : E}
    (hfix : F zstar = zstar) :
    relaxStep F α x - zstar =
      (1 - α) • (x - zstar) + α • (F x - F zstar) := by
  rw [hfix]
  simp [relaxStep]
  module

/-- 单步误差界：q=(1-α)+αL。要求 0≤α≤1 以去掉绝对值并保持凸组合。 -/
theorem relaxStep_error_le (F : E → E) (α L : ℝ) {x zstar : E}
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hfix : F zstar = zstar)
    (hLip : ∀ u v, ‖F u - F v‖ ≤ L * ‖u - v‖) :
    ‖relaxStep F α x - zstar‖ ≤ ((1 - α) + α * L) * ‖x - zstar‖ := by
  rw [relaxStep_sub_fixed F α hfix]
  have h1α : 0 ≤ 1 - α := by linarith
  calc
    ‖(1 - α) • (x - zstar) + α • (F x - F zstar)‖
        ≤ ‖(1 - α) • (x - zstar)‖ + ‖α • (F x - F zstar)‖ :=
      norm_add_le _ _
    _ = (1 - α) * ‖x - zstar‖ + α * ‖F x - F zstar‖ := by
      rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
        abs_of_nonneg h1α, abs_of_nonneg hα0]
    _ ≤ (1 - α) * ‖x - zstar‖ + α * (L * ‖x - zstar‖) := by
      have hα : 0 ≤ α := hα0
      nlinarith [hLip x zstar]
    _ = ((1 - α) + α * L) * ‖x - zstar‖ := by ring

/-- 非共享不动点版本的一步误差：额外漂移项是 α·‖F z* - z*‖。
    这对应 LF-6 的单步递推；F 可以随深度 k 改变，只要本步 Lipschitz 常数为 L。 -/
theorem relaxStep_error_le_with_drift (F : E → E) (α L : ℝ) {x zstar : E}
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hLip : ∀ u v, ‖F u - F v‖ ≤ L * ‖u - v‖) :
    ‖relaxStep F α x - zstar‖
      ≤ ((1 - α) + α * L) * ‖x - zstar‖ + α * ‖F zstar - zstar‖ := by
  have h1α : 0 ≤ 1 - α := by linarith
  have hdecomp : relaxStep F α x - zstar =
      (1 - α) • (x - zstar)
        + α • (F x - F zstar)
        + α • (F zstar - zstar) := by
    simp [relaxStep]
    module
  rw [hdecomp]
  calc
    ‖(1 - α) • (x - zstar) + α • (F x - F zstar) + α • (F zstar - zstar)‖
        ≤ ‖(1 - α) • (x - zstar)‖ + ‖α • (F x - F zstar)‖
            + ‖α • (F zstar - zstar)‖ := by
      calc
        ‖(1 - α) • (x - zstar) + α • (F x - F zstar) + α • (F zstar - zstar)‖
            ≤ ‖(1 - α) • (x - zstar) + α • (F x - F zstar)‖
                + ‖α • (F zstar - zstar)‖ := norm_add_le _ _
        _ ≤ (‖(1 - α) • (x - zstar)‖ + ‖α • (F x - F zstar)‖)
                + ‖α • (F zstar - zstar)‖ :=
          add_le_add (norm_add_le _ _) le_rfl
    _ = (1 - α) * ‖x - zstar‖ + α * ‖F x - F zstar‖
          + α * ‖F zstar - zstar‖ := by
      simp only [norm_smul, Real.norm_eq_abs, abs_of_nonneg h1α, abs_of_nonneg hα0]
    _ ≤ (1 - α) * ‖x - zstar‖ + α * (L * ‖x - zstar‖)
          + α * ‖F zstar - zstar‖ := by
      have hα : 0 ≤ α := hα0
      nlinarith [hLip x zstar]
    _ = ((1 - α) + α * L) * ‖x - zstar‖ + α * ‖F zstar - zstar‖ := by ring

/-- K 步误差按 q^K 衰减；本结论是全局 Lipschitz 假设下的充分界。 -/
theorem loopF_error_le (F : E → E) (α L : ℝ) {z0 zstar : E}
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hL : 0 ≤ L)
    (hfix : F zstar = zstar)
    (hLip : ∀ u v, ‖F u - F v‖ ≤ L * ‖u - v‖) :
    ∀ k, ‖loopF F α k z0 - zstar‖
      ≤ (((1 - α) + α * L) ^ k) * ‖z0 - zstar‖
  | 0 => by simp
  | k + 1 => by
      have hq : 0 ≤ (1 - α) + α * L := by
        have : 0 ≤ 1 - α := by linarith
        nlinarith
      have ih := loopF_error_le (z0 := z0) F α L hα0 hα1 hL hfix hLip k
      calc
        ‖loopF F α (k + 1) z0 - zstar‖
            ≤ ((1 - α) + α * L) * ‖loopF F α k z0 - zstar‖ :=
          relaxStep_error_le F α L hα0 hα1 hfix hLip
        _ ≤ ((1 - α) + α * L) *
              ((((1 - α) + α * L) ^ k) * ‖z0 - zstar‖) :=
          mul_le_mul_of_nonneg_left ih hq
        _ = ((1 - α) + α * L) ^ (k + 1) * ‖z0 - zstar‖ := by
          rw [pow_succ]
          ring

/-- α>0 且 L<1 时 q<1：这是“更深 loop 收敛到同一不动点”的充分条件。 -/
theorem q_lt_one_of_pos_alpha_lt_one_L {α L : ℝ}
    (hα0 : 0 < α) (_hα1 : α ≤ 1) (hL : L < 1) :
    (1 - α) + α * L < 1 := by
  nlinarith [mul_pos hα0 (show 0 < 1 - L by linarith)]

/-- L>1 且 α>0 时 q>1：减小 α 只会减慢最坏界下的放大，不能把膨胀变成收缩。 -/
theorem q_gt_one_of_L_gt_one {α L : ℝ}
    (hα0 : 0 < α) (_hα1 : α ≤ 1) (hL : 1 < L) :
    1 < (1 - α) + α * L := by
  nlinarith [mul_pos hα0 (show 0 < L - 1 by linarith)]

/-- α=1 时误差因子就是 L；不额外要求 F 是收缩映射，L≥1 时此界不衰减。 -/
theorem q_at_alpha_one (L : ℝ) : (1 - 1) + 1 * L = L := by ring

/-! ## 3. 深度坐标与逐步目标 -/

/-- 深度区间 [0,1] 的任意离散化，增量之和恒为终点减起点。
    这只说明“覆盖同一深度区间”，不说明不同 K 的非线性轨迹逐点相同。 -/
theorem sum_depth_increments (s : ℕ → ℝ) (K : ℕ) :
    ∑ k ∈ range K, (s (k + 1) - s k) = s K - s 0 := by
  rw [Finset.sum_range_sub]

/-- 若 s₀=0、s_K=1，则总深度增量为 1。 -/
theorem sum_depth_increments_unit (s : ℕ → ℝ) {K : ℕ}
    (h0 : s 0 = 0) (hK : s K = 1) :
    ∑ k ∈ range K, (s (k + 1) - s k) = 1 := by
  rw [sum_depth_increments, h0, hK]
  ring

/-- Dooop 式逐步目标：`(1-a)v_prev+a v_T`；a=0 停留、a=1 等于教师速度。 -/
noncomputable def guidedLoopTarget (vPrev vT : E) (a : ℝ) : E :=
  (1 - a) • vPrev + a • vT

@[simp] theorem guidedLoopTarget_zero (vPrev vT : E) :
    guidedLoopTarget vPrev vT 0 = vPrev := by
  simp [guidedLoopTarget]

@[simp] theorem guidedLoopTarget_one (vPrev vT : E) :
    guidedLoopTarget vPrev vT 1 = vT := by
  simp [guidedLoopTarget]

/-- 最后一个 loop 取 `a=1` 时，逐步监督目标严格等于教师 / 终点目标。 -/
theorem final_loop_target_eq_teacher (vPrev vT : E)
    {a : ℝ} (ha : a = 1) :
    guidedLoopTarget vPrev vT a = vT := by
  rw [ha]
  exact guidedLoopTarget_one vPrev vT

/-! ## 4. 有限 K 的逐步损失（只证非负与零集） -/

/-- 每个 loop 输出都可单独监督；w_k 是该 loop 的损失权重。 -/
noncomputable def perLoopLoss (w : ℕ → ℝ) (x y : ℕ → E) (K : ℕ) : ℝ :=
  ∑ k ∈ range K, w k * ‖x k - y k‖ ^ 2

omit [NormedSpace ℝ E] in
theorem perLoopLoss_nonneg (w : ℕ → ℝ) (x y : ℕ → E) (K : ℕ)
    (hw : ∀ k ∈ range K, 0 ≤ w k) :
    0 ≤ perLoopLoss w x y K := by
  unfold perLoopLoss
  apply Finset.sum_nonneg
  intro k hk
  exact mul_nonneg (hw k hk) (sq_nonneg _)

omit [NormedSpace ℝ E] in
/-- 所有权重严格为正时，总损失为零当且仅当每个被监督 loop 都精确命中目标。 -/
theorem perLoopLoss_eq_zero_iff (w : ℕ → ℝ) (x y : ℕ → E) (K : ℕ)
    (hw : ∀ k ∈ range K, 0 < w k) :
    perLoopLoss w x y K = 0 ↔ ∀ k ∈ range K, x k = y k := by
  constructor
  · intro hsum k hk
    unfold perLoopLoss at hsum
    have hnonneg : ∀ j ∈ range K, 0 ≤ w j * ‖x j - y j‖ ^ 2 := by
      intro j hj
      exact mul_nonneg (le_of_lt (hw j hj)) (sq_nonneg _)
    have hterm : w k * ‖x k - y k‖ ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hsum k hk
    have hnorm2 : ‖x k - y k‖ ^ 2 = 0 := by
      apply (mul_eq_zero.mp hterm).resolve_left
      exact ne_of_gt (hw k hk)
    have hnorm : ‖x k - y k‖ = 0 := by nlinarith
    exact sub_eq_zero.mp (norm_eq_zero.mp hnorm)
  · intro h
    unfold perLoopLoss
    apply Finset.sum_eq_zero
    intro k hk
    rw [h k hk]
    simp

end LoopedFlowDepth
