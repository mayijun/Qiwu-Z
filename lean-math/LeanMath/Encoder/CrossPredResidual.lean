import Mathlib
import LeanMath.Encoder.PairedKeyAlignment

/-! # 跨模态 pooled 残差：共模偏移不变性与中心化边界

对应 `math/dev.md` §2.2.50。C240 显示 cross-pred pooled 输出原始余弦约 0.97–1.00，
但中心化后样本特异信号很弱；C244/C245 的读出路线没有建立 raw 对齐。C246 的候选
目标是对 pooled 预测/目标先减去 FIFO 历史均值，再最小化残差余弦：

`1 - cos(pred_pool - μ, target_pool - μ)`。

本文件只验证两条有限维事实：

1. 同一共模偏移 `c` 同时加到 pred 与 target 上，残差不改变；
2. 中心化键/目标上的常数预测平均对齐为零（复用 §2.2.48 的
   `constant_query_mean_alignment_zero`），因此常数预测在残差目标下损失为 1，
   不是零损失解。

不验证：FIFO 均值无偏/新鲜、优化可达性、源被实际使用、raw Z 对齐、语义或
decoder/grounding 收益。
-/

namespace CrossPredResidual

set_option linter.unusedSectionVars false

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 共模偏移不变性：pred/target 同时加 `c`，残差向量不变。 -/
theorem residual_offset_invariant (p t c : E) :
    (p + c) - (t + c) = p - t := by
  abel

/-- 残差内积也随偏移不变（由向量相等直接得到）。 -/
theorem residual_inner_offset_invariant (p t c : E) :
    ⟪(p + c) - (t + c), (p + c) - (t + c)⟫_ℝ = ⟪p - t, p - t⟫_ℝ := by
  rw [residual_offset_invariant]

/-- 中心化目标上的常数预测平均对齐为零；该引理直接复用 §2.2.48 的有限和版本。
它只说明总体精确中心化下的代数事实，不说明 FIFO 均值无偏。 -/
theorem constant_pred_mean_alignment_zero {ι : Type*} [Fintype ι]
    (u : E) (k : ι → E) (h : ∑ i, k i = 0) :
    (∑ i, ⟪u, k i⟫_ℝ) / (Fintype.card ι : ℝ) = 0 :=
  PairedKeyAlignment.constant_query_mean_alignment_zero u k h

end CrossPredResidual
