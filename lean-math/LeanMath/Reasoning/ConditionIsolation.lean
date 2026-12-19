import Mathlib

/-!
# 条件编码隔离：共享编码器梯度抵消/表示冲突见证（DEV §2.2.237 / C723）

C709 的 both 臂中 PSCO 与 Flow 共享条件编码器（`cmd_embed` / `cond_norm` / `cond_proj`）；
C723 假设共享条件编码器承受两支路同量级更新是 both 臂 Flow 条件使用退化的可能原因之一。
本文件只证两个有限代数见证与一个边界：

1. **共享梯度可抵消**：若两支路对共享编码器参数的梯度为 `g₁`、`g₂`，共享更新为 `g₁ + g₂`；
   存在非零 `g₁ = 1, g₂ = -1` 使共享更新为 0，而分离编码器分别保留 `(g₁, g₂)`。
2. **冲突条件码不可共享但可分离**：两个指令要求同一个标量条件码同时取 0 和 1 时，
   共享函数 `s : Bool → ℝ` 不可能满足；两个独立函数 `s₁, s₂` 可以分别满足。
3. **边界**：隔离只去掉条件编码器上的跨支路项，不保证任一支路自身学到目标或泛化；
   若某支路自身梯度为零，分离后该支路仍为零。

不证明：学习动力学收敛、优化全局最优、泛化/零样本迁移、梯度正交性、条件编码器容量不足
或训练收益；也不证明分离一定优于共享（共享编码器容量足够时也可同时表示两支路条件）。
-/

namespace ConditionIsolation

/-- 共享条件编码器的单步梯度合成：两支路梯度相加。 -/
def sharedUpdate (g1 g2 : ℝ) : ℝ := g1 + g2

/-- 分离条件编码器的单步梯度：两支路各自保留自己的梯度。 -/
def separatedUpdate (g1 g2 : ℝ) : ℝ × ℝ := (g1, g2)

/-- 共享更新可发生非零梯度完全抵消。 -/
theorem shared_gradient_cancellation_witness :
    ∃ g1 g2 : ℝ, g1 ≠ 0 ∧ g2 ≠ 0 ∧ sharedUpdate g1 g2 = 0 := by
  refine ⟨1, -1, by norm_num, by norm_num, ?_⟩
  simp [sharedUpdate]

/-- 分离更新不会把两支路梯度相加抵消：分量分别等于原梯度。 -/
theorem separated_preserves_components (g1 g2 : ℝ) :
    (separatedUpdate g1 g2).1 = g1 ∧ (separatedUpdate g1 g2).2 = g2 := by
  simp [separatedUpdate]

/-- 共享标量条件码不能同时满足两个冲突的指令要求。 -/
theorem shared_conflicting_codes_impossible :
    ¬ ∃ s : Bool → ℝ, s false = 0 ∧ s true = 1 ∧ s false = 1 := by
  rintro ⟨s, h0, _h1, h0'⟩
  rw [h0] at h0'
  norm_num at h0'

/-- 两个独立条件码可以分别满足冲突的指令要求。 -/
theorem separated_conflicting_codes_possible :
    ∃ s1 s2 : Bool → ℝ,
      s1 false = 0 ∧ s1 true = 1 ∧ s2 false = 1 ∧ s2 true = 0 := by
  refine ⟨fun b => if b then 1 else 0, fun b => if b then 0 else 1, ?_, ?_, ?_, ?_⟩ <;> simp

/-- 边界：若某支路自身梯度为零，分离后该支路仍为零（隔离不创造学习信号）。 -/
theorem separated_zero_gradient_stays_zero (g2 : ℝ) :
    (separatedUpdate 0 g2).1 = 0 := by
  simp [separatedUpdate]

end ConditionIsolation
