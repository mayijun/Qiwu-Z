import Mathlib

/-! # Token-level cloze 读出：token softmax 权重与置换不变性

对应 `math/dev.md` §2.2.87。C312 的只读探针显示：单位投影下图像 token 在文本
head 行空间里只有 4.3–4.5% 的候选准确率，但学习一个 256×256 线性投影后可到
14.0–17.1%（chance 6.25%，shuffled-gold 对照 6.4%）。本文件固定该读出的
最小代数边界：

1. token softmax 权重 `α_j = exp(a_j) / Σ exp(a)` 严格为正且和为 1；
2. 读出对 token 置换不变（logsumexp 是置换不变的求和）；
3. 均匀候选输出处，单个 token 的加权梯度 `α_j (p - e_y)` 非零。

不验证：真实数据上 `I(z;y|c)>0`、投影可达性、联合训练收益、raw Z 对齐、
decoder 使用或检索。空/全 mask token 集合在实现中返回图连接的零。
-/

namespace TokenClozeReadout

set_option linter.unusedSectionVars false

open scoped BigOperators

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- token softmax 权重严格为正。 -/
theorem token_weight_pos (a : ι → ℝ) (i : ι) :
    0 < Real.exp (a i) / ∑ j, Real.exp (a j) := by
  apply div_pos (Real.exp_pos (a i))
  exact Finset.sum_pos (fun j _ => Real.exp_pos (a j)) Finset.univ_nonempty

/-- token softmax 权重和为 1；因此 logsumexp 的梯度是凸组合权重。 -/
theorem token_weight_sum_one (a : ι → ℝ) :
    (∑ i, Real.exp (a i) / ∑ j, Real.exp (a j)) = 1 := by
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt
    (Finset.sum_pos (fun j _ => Real.exp_pos (a j)) Finset.univ_nonempty))

/-- 读出对 token 置换不变：重排 source token 不改变 logsumexp 读出。 -/
theorem readout_perm_invariant (f : ι → ℝ) (e : ι ≃ ι) :
    (∑ i, f (e i)) = ∑ i, f i := by
  simpa using Equiv.sum_comp e f

/-- 均匀候选输出处，单个 token 的加权梯度非零：`α=1/2`、`p=1/2`、
`e_0=1` 时该 token 的候选梯度为 `-1/4`。这对应 D4 的 `p - e_y ≠ 0`
在 token 读出下的逐 token 分解。 -/
theorem token_weighted_uniform_grad_ne_zero :
    (fun k : Fin 2 => (1 / 2 : ℝ) * ((1 / 2 : ℝ) - if k = 0 then 1 else 0)) ≠ 0 := by
  intro h
  have h0 := congrFun h 0
  norm_num at h0

end TokenClozeReadout
