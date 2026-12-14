import Mathlib

/-! # C302：同一 predictor 节点上的 latent + decoder 条件生成（DEV）

对应 `math/dev.md` §2.2.76。只覆盖有限掩码代数与一元标量链式法则：

* `maskedSum_no_active`：没有任何有效目标位置时，逐项加权和精确为零；
* `samePointObjective_hasDerivAt`：在线预测节点 `z` 同时接收 latent 目标距离与
  decoder 生成损失时，导数是两项导数的加权和，EMA/stop-grad 目标 `t` 是常数；
* `samePointObjective_at_target`：decoder 损失任意时，`z=t` 只把平方 latent 项
  归零，不把 decoder CE 归零，也不证明源模态被使用。

不覆盖真实 token 张量、cosine/L1 归一化、EMA 更新、autograd 图、共享参数多路径
梯度、optimizer、DDP、B=1/g=4、文本语义、source-specific grounding、泛化或收敛。
-/

namespace SamePointGeneration

/-- 有限目标集合上的逐项加权和；`a i` 是目标掩码或权重。 -/
def maskedSum {n : ℕ} (a loss : Fin n → ℝ) : ℝ :=
  ∑ i, a i * loss i

/-- 没有任何活跃目标时，加权和精确为零。 -/
theorem maskedSum_no_active {n : ℕ} (a loss : Fin n → ℝ)
    (h : ∀ i, a i = 0) :
    maskedSum a loss = 0 := by
  unfold maskedSum
  simp [h]

/-- 所有位置均活跃且权重为 1 时，加权和退化为普通有限和。 -/
theorem maskedSum_all_one {n : ℕ} (loss : Fin n → ℝ) :
    maskedSum (fun _ => 1) loss = ∑ i, loss i := by
  simp [maskedSum]

/-- 平方 latent 距离；真实实现可使用 cosine/L1，本文件只形式化其中一种。 -/
def latentSq (z t : ℝ) : ℝ := (z - t) ^ 2

/-- 同一在线节点上的 latent 与 decoder 目标。 -/
def samePointLoss (wz wce z t : ℝ) (dec : ℝ → ℝ) : ℝ :=
  wz * latentSq z t + wce * dec z

/-- `latentSq · t` 对在线 `z` 的导数是 `2(z-t)`；目标 `t` 为常数。 -/
theorem latentSq_hasDerivAt (z t : ℝ) :
    HasDerivAt (fun x => latentSq x t) (2 * (z - t)) z := by
  unfold latentSq
  have h : HasDerivAt (fun x => x - t) 1 z :=
    (hasDerivAt_id z).sub_const t
  convert h.pow 2 using 1 <;> ring

/-- 同点双损失的标量链式/加法法则。`decoderLoss` 必须在 `z` 处可微。 -/
theorem samePointLoss_hasDerivAt
    (wz wce z t decoderDeriv : ℝ) (dec : ℝ → ℝ)
    (hdec : HasDerivAt dec decoderDeriv z) :
    HasDerivAt
      (fun x => samePointLoss wz wce x t dec)
      (wz * (2 * (z - t)) + wce * decoderDeriv) z := by
  exact (latentSq_hasDerivAt z t).const_mul wz |>.add (hdec.const_mul wce)

/-- 达到 latent 目标只归零 latent 项；decoder 项仍保留。 -/
theorem samePointLoss_at_target
    (wz wce t decoderLoss : ℝ) :
    samePointLoss wz wce t t (fun _ => decoderLoss) = wce * decoderLoss := by
  simp [samePointLoss, latentSq]

/-- 零 decoder 权重时，目标点使总损失为零；这不是源使用或语义正确的结论。 -/
theorem samePointLoss_at_target_zero_ce (wz t : ℝ) :
    samePointLoss wz 0 t t (fun _ => 0) = 0 := by
  simp [samePointLoss, latentSq]

end SamePointGeneration
