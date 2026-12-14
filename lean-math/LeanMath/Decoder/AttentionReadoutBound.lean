import LeanMath.Decoder.SelectionAmplification

/-! # 注意力读出的线性上界（DEV，未实现）

对应 `math/dev.md` §3.26。对线性词头，逐 token logit 为 `ℓ_i = w · z_i`；
注意力池化后的 logit 由线性性等于 `∑ i, α_i ℓ_i`。因此只要权重非负且和为 1，
池化 logit 就不超过最大 token logit：把 token 软池化成一个向量，不会比
max/top-k 逐 token 选择更强。

* `attention_logit_le_max`：`∑ i, α_i ℓ_i ≤ max_i ℓ_i`。

**不覆盖**：真实 token CE、非线性词头、门控、训练动力学、B=1/g=4、语义、
泛化或训练收益。
-/

open scoped BigOperators

namespace AttentionReadoutBound

open SelectionAmplification VerifierSearchedGeneration

variable {n : ℕ}

/-- 非负且和为 1 的注意力权重下，池化 logit 不超过最大 token logit。 -/
theorem attention_logit_le_max (ℓ α : Fin n → ℝ)
    (h0 : ∀ i, 0 ≤ α i) (h1 : ∑ i, α i = 1)
    (kmax : Fin n) (hmax : ∀ i, ℓ i ≤ ℓ kmax) :
    ∑ i, α i * ℓ i ≤ ℓ kmax := by
  simpa [weightedMean] using
    weightedMean_le_of_isMax α ℓ kmax hmax h0 h1

end AttentionReadoutBound
