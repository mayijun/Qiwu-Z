import Mathlib

/-! # 两段式权重切换对梯度场的改变：什么时候切换才不是「只改步长」

对应 `math/dev.md` §3.19.8.18 的 S23a。C404 §31/§32 实测到「强 token 项保秩、弱 token 项抬对齐」
的权衡，于是自然会问：能否先强后弱地分段训练。本文件只形式化一个纯代数事实：

若两项目标在参数点的梯度线性无关，则改变其中一项的权重会**改变合梯度的方向**；
若二者线性相关，切换只等于整体步长缩放（固定学习率下等价于学习率缩放）。

不验证：秩是否会「保留」到第二阶段（经验假设）、两段时间表是否更优、是否存在单一 Lyapunov 函数、
以及参数空间梯度与损失/特征几何上的正交是否一致。
-/

namespace TwoPhaseWeight

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

/-- S23a：若 `a,b` 线性无关（用「`c • a + d • b = 0 ⇒ c = d = 0`」表述），
则把 `a` 的系数从 `α` 换成 `α'`（`α ≠ α'`）会得到不同的合向量。 -/
theorem phase_switch_changes_direction (a b : V)
    (hindep : ∀ c d : ℝ, c • a + d • b = 0 → c = 0 ∧ d = 0)
    (α β α' β' : ℝ) (hne : α ≠ α') :
    α • a + β • b ≠ α' • a + β' • b := by
  intro h
  have h0 : (α - α') • a + (β - β') • b = 0 := by
    rw [sub_smul, sub_smul]
    have hre : α • a - α' • a + (β • b - β' • b)
        = (α • a + β • b) - (α' • a + β' • b) := by abel
    rw [hre, h, sub_self]
  have hzero := hindep (α - α') (β - β') h0
  exact hne (sub_eq_zero.mp hzero.1)

/-- S23a（反向读法）：若 `a,b` 线性相关（`b = k • a`），则改变 `a` 的权重
只是把合梯度换成另一个标量倍数，方向不变（或整体为零）。 -/
theorem dependent_switch_is_rescale (a : V) (k β β' : ℝ) (α α' : ℝ) (hα : α + β * k = α' + β' * k) :
    α • a + β • (k • a) = α' • a + β' • (k • a) := by
  rw [smul_smul, smul_smul]
  rw [← add_smul, ← add_smul, hα]

end TwoPhaseWeight
