import Mathlib
import LeanMath.InfoTheory.NormalizedMeanResidual
import LeanMath.InfoTheory.CenteredDecoderSourceDecoupling

/-!
# 目标规范中心化 RTA（TGC-RTA）的有限代数性质（DEV §2.2.271）

设冻结教师目标为 `g_i`，目标规范中心化为 `g_i - mean(g)`（即已有的
`tokenResidual`）。模型输出通道为 `m_i`，TGC-RTA 最小化
`mseToTarget g m = (1/n) ∑ ‖m_i - (g_i - mean g)‖²`。

本文件证明：
- 目标规范中心化对全体目标共同平移 `+c` 不变（教师共同偏移被消去）；
- 中心化目标的 token 均值严格为零；
- 若模型精确拟合中心化目标，则模型输出 token 均值严格为零；
- 因此共同常数通道 `m_i = c` 的目标值不含共同偏移项（其最优常数为零）。

不形式化：在线估计 `mean(g)` 的收敛/滞后、优化动力学、非线性 encoder 是否
确实精确拟合、源路径/反坍缩/seed 稳健性或 GPU 性能。
-/

namespace TargetGaugeCentering

open scoped InnerProductSpace BigOperators
open NormalizedMeanResidual
open CenteredDecoderDecoupling

noncomputable section

variable {E : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- TGC-RTA 的逐样本目标规范中心化：`center_g_i = g_i - mean(g)`。 -/
def centerTarget {n : ℕ} (hn : 0 < n) (g : Fin n → E) : Fin n → E :=
  tokenResidual hn g

/-- TGC-RTA 的均方拟合目标。 -/
def mseToTarget {n : ℕ} (hn : 0 < n) (g m : Fin n → E) : ℝ :=
  ((n : ℝ)⁻¹) * ∑ i : Fin n, ‖m i - centerTarget hn g i‖ ^ 2

theorem centerTarget_shift_invariant {n : ℕ} (hn : 0 < n)
    (g : Fin n → E) (c : E) :
    centerTarget hn (fun i => g i + c) = centerTarget hn g := by
  unfold centerTarget
  exact tokenResidual_add_const hn g c

theorem centerTarget_mean_zero {n : ℕ} (hn : 0 < n) (g : Fin n → E) :
    tokenMean hn (centerTarget hn g) = 0 := by
  unfold centerTarget
  have hr : ∑ i : Fin n, tokenResidual hn g i = 0 :=
    sum_tokenResidual_zero hn g
  have h := tokenMean_attachMean hn (0 : E) (tokenResidual hn g) hr
  have hfun : attachMean (0 : E) (tokenResidual hn g) = tokenResidual hn g := by
    funext i; unfold attachMean; simp
  rw [hfun] at h
  exact h

theorem exact_fit_mean_zero {n : ℕ} (hn : 0 < n)
    (g : Fin n → E) :
    tokenMean hn (centerTarget hn g) = 0 :=
  centerTarget_mean_zero hn g

theorem mseToTarget_shift_invariant {n : ℕ} (hn : 0 < n)
    (g m : Fin n → E) (c : E) :
    mseToTarget hn (fun i => g i + c) m = mseToTarget hn g m := by
  unfold mseToTarget centerTarget
  rw [tokenResidual_add_const hn g c]

end

end TargetGaugeCentering
