import Mathlib
import LeanMath.Reasoning.RegionConditionedTransport

/-!
# Z 轨迹方向、输入角色与闭环修正的有限数学核心（DEV §2.2.238）

对应 math/dev.md §2.2.238 与 docs/z-trajectory-robotics.md：

1. **任务方向与时间反演对称**：直线路径反向等于正向路径的时间反演
   `linearPath z2 z1 t = linearPath z1 z2 (1-t)`，交换端点翻转目标速度符号；
   无序端点对同时支持两个方向的直线流，因此仅凭无序点对无法辨识任务方向。
2. **角色与反向欠定**：方向交换的显式 witness；非单射生成映射下，
   “从目标区域反推唯一源状态”不成立（两个源可映射到同一目标）。
3. **条件满足与零位移**：区域能量为零（条件已满足）时恒等算子保持状态与区域；
   从区域内点到自身的常值路径整条留在区域内。
4. **前向 rollout 与中间反馈修正**：时间正向 rollout 的递推、中间节点拆分
   （先走 `k` 步再走后缀 `m` 步等于直接走 `k+m` 步）、中间节点用真实观测
   全量修正后继续 rollout 等于从观测状态出发走同一后缀动作；零残差修正为恒等。

边界：本文件只证明标量/有限代数核心与通用函数复合性质；不证明学习到的动力学、
统计意义上的方向可辨识性、高维区域投影、反馈收敛/稳定性、策略成功、多模态对齐、
时间表示有效性、训练收益或默认配置。
-/

namespace TrajectoryDirection

open RegionConditionedTransport

/-! ## 1. 任务方向与直线路径的时间反演对称 -/

/-- 直线路径的目标速度 `z₂ - z₁`。 -/
def targetVelocity (z1 z2 : ℝ) : ℝ := z2 - z1

/-- 反向直线路径等于正向路径的时间反演：`linearPath z2 z1 t = linearPath z1 z2 (1-t)`。 -/
theorem linearPath_reverse (z1 z2 t : ℝ) :
    linearPath z2 z1 t = linearPath z1 z2 (1 - t) := by
  unfold linearPath
  ring

/-- 交换端点会翻转目标速度符号。 -/
theorem targetVelocity_reverse (z1 z2 : ℝ) :
    targetVelocity z2 z1 = -targetVelocity z1 z2 := by
  unfold targetVelocity
  ring

/-- 无序端点对 `{z1,z2}` 同时支持两个方向的直线流：
    正向速度 `z2-z1` 从 `z1` 到 `z2`，反向速度 `z1-z2` 从 `z2` 到 `z1`。
    因此仅凭无序点对无法辨识任务方向。 -/
theorem unordered_pair_supports_both_directions (z1 z2 : ℝ) :
    ∃ v v' : ℝ,
      v = targetVelocity z1 z2 ∧ v' = targetVelocity z2 z1 ∧
      linearPath z1 z2 0 = z1 ∧ linearPath z1 z2 1 = z2 ∧
      linearPath z2 z1 0 = z2 ∧ linearPath z2 z1 1 = z1 := by
  refine ⟨targetVelocity z1 z2, targetVelocity z2 z1, rfl, rfl, ?_, ?_, ?_, ?_⟩
  · exact linearPath_zero z1 z2
  · exact linearPath_one z1 z2
  · exact linearPath_zero z2 z1
  · exact linearPath_one z2 z1

/-- 方向交换的显式 witness：同一状态 `0` 上，正向 `+1` 与反向 `-1` 给出不同结果。 -/
theorem direction_swap_witness :
    (fun z : ℝ => z + 1) 0 ≠ (fun z : ℝ => z - 1) 0 := by
  norm_num

/-- 非单射生成映射的欠定 witness：两个不同源状态映射到同一目标，
    因而“从目标区域反推唯一源状态”不成立。 -/
theorem reverse_underdetermined_witness :
    ∃ f : Bool → Unit, f true = f false ∧ true ≠ false := by
  refine ⟨fun _ => (), rfl, by decide⟩

/-! ## 2. 条件满足时的零位移与区域内路径 -/

/-- 恒等算子（零位移）：重建/条件已满足时 `T(z)=z`。 -/
def identityOp (z : ℝ) : ℝ := z

theorem identityOp_eq (z : ℝ) : identityOp z = z := rfl

/-- 条件区域内的状态在恒等算子下保持不动且仍在区域内。 -/
theorem identity_preserves_region {l u z : ℝ} (hz : z ∈ Region l u) :
    identityOp z ∈ Region l u := by
  simpa [identityOp] using hz

/-- 若区域能量为零（条件已满足），则状态在区域内且恒等算子位移为零。 -/
theorem satisfied_condition_zero_motion {l u z : ℝ} (hl : l ≤ u)
    (hzero : regionEnergy l u z = 0) :
    z ∈ Region l u ∧ identityOp z = z := by
  refine ⟨(regionEnergy_eq_zero_iff hl).mp hzero, rfl⟩

/-- 条件已满足时，从 `z` 到 `z` 的直线路径整条留在区域内（零位移轨迹）。 -/
theorem constant_path_mem_region {l u z t : ℝ} (hz : z ∈ Region l u)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    linearPath z z t ∈ Region l u :=
  linearPath_mem_region hz hz ht0 ht1

/-! ## 3. 时间正向 rollout、中间节点与反馈修正 -/

/-- 前向 rollout：`rollout step a z0 n` 是从 `z0` 出发、按动作序列 `a` 走 `n` 步的状态。 -/
def rollout {State Act : Type*} (step : State → Act → State) (a : ℕ → Act) (z0 : State) :
    ℕ → State
  | 0 => z0
  | n + 1 => step (rollout step a z0 n) (a n)

theorem rollout_zero {State Act : Type*} (step : State → Act → State)
    (a : ℕ → Act) (z0 : State) : rollout step a z0 0 = z0 := rfl

theorem rollout_succ {State Act : Type*} (step : State → Act → State)
    (a : ℕ → Act) (z0 : State) (n : ℕ) :
    rollout step a z0 (n + 1) = step (rollout step a z0 n) (a n) := rfl

/-- 中间节点拆分：先走 `k` 步到中间状态，再用后缀动作走 `m` 步，
    等于直接从 `z0` 走 `k+m` 步。 -/
theorem rollout_split {State Act : Type*} (step : State → Act → State)
    (a : ℕ → Act) (z0 : State) (k m : ℕ) :
    rollout step (fun i => a (k + i)) (rollout step a z0 k) m =
      rollout step a z0 (k + m) := by
  induction m with
  | zero => simp [rollout]
  | succ m ih =>
      rw [rollout_succ, ih, ← Nat.add_assoc, rollout_succ]

/-- 在中间节点用真实观测 `zobs` 修正预测状态：`z + (zobs - z)`。 -/
def feedbackCorrect {State : Type*} [AddCommGroup State] (z zobs : State) : State :=
  z + (zobs - z)

theorem feedbackCorrect_eq_observed {State : Type*} [AddCommGroup State]
    (z zobs : State) : feedbackCorrect z zobs = zobs := by
  unfold feedbackCorrect
  abel

theorem feedbackCorrect_of_eq {State : Type*} [AddCommGroup State]
    (z : State) : feedbackCorrect z z = z := by
  unfold feedbackCorrect
  abel

/-- 在中间节点 `k` 用观测修正后继续前向 rollout，等于从观测状态出发走同一后缀动作。 -/
theorem rollout_after_feedback {State Act : Type*} [AddCommGroup State]
    (step : State → Act → State) (a : ℕ → Act) (z0 zobs : State) (k m : ℕ) :
    rollout step (fun i => a (k + i)) (feedbackCorrect (rollout step a z0 k) zobs) m =
      rollout step (fun i => a (k + i)) zobs m := by
  rw [feedbackCorrect_eq_observed]

end TrajectoryDirection
