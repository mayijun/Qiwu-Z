import Mathlib
import LeanMath.InfoTheory.CoreMeanSemanticResidual
import LeanMath.Encoder.ReaderSourceResidual

/-!
# §2.2.291 DSKR：解码器直连源键残差化（Decoder Source Key Residualization）

`SourceCrossAttention` 直连源 cross-attention 只对 K 投影按有效源 token 去均值，
V 仍读完整源 `Z = s + r`；reader 注意力与 CE 源保持完整 Z。

本文件只形式化有限代数与归一化边界：

1. K 投影残差的零和/零均值性、源整体平移下逐 token 不变；
2. cosine 归一化下（非零范数）K 残差的范数/余弦打分对源平移不变；
3. `qk_norm='none'` 时 K 去均值只给全部 token 的 logits 加同一常量，softmax
   权重与完整 K 完全相同（no-op 边界）；
4. V 仍读完整 Z 时，给定 softmax 权重和为 1、线性 V/out 映射下，源平移使
   输出产生与 query/权重无关的常量等变项 `O(W_v c)`，不删除语义均值消息；
5. K 投影后能量按均值与零和残差正交分解。

不证明：实际训练/泛化收益、100/200 步门达标、Attention 熵/尖峰变化、
`F.normalize(..., eps=1e-6)` 的 eps 数值、非等长 valid mask、all-invalid 行、
bf16、Adam 动力学或梯度有界性。
-/

namespace DecoderSourceKeyResidual

open scoped InnerProductSpace BigOperators
open NormalizedMeanResidual

noncomputable section

variable {E : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 当前方源 K 投影残差：`Kmap (z_i - mean z)`（线性部分；bias 在
`k_i - mean k` 中抵消）。 -/
def projectedKeyResidual {n : ℕ} (hn : 0 < n) (Kmap : E →L[ℝ] E)
    (z : Fin n → E) : Fin n → E :=
  fun i => Kmap (tokenResidual hn z i)

/-- 线性 K 映射与 token 均值可交换。 -/
theorem tokenMean_map_linear {n : ℕ} (hn : 0 < n) (Kmap : E →L[ℝ] E)
    (z : Fin n → E) :
    tokenMean hn (fun i => Kmap (z i)) = Kmap (tokenMean hn z) := by
  unfold tokenMean
  rw [← map_sum, ← map_smul]

/-- K 投影残差等价于 K 投影后序列的 token 残差。 -/
theorem projectedKeyResidual_eq_tokenResidual {n : ℕ} (hn : 0 < n)
    (Kmap : E →L[ℝ] E) (z : Fin n → E) :
    projectedKeyResidual hn Kmap z =
      fun i => tokenResidual hn (fun j => Kmap (z j)) i := by
  funext i
  unfold projectedKeyResidual tokenResidual
  rw [tokenMean_map_linear hn Kmap z, map_sub]

/-- 源整体平移下，K 投影残差逐 token 不变。 -/
theorem projectedKeyResidual_shift_invariant {n : ℕ} (hn : 0 < n)
    (Kmap : E →L[ℝ] E) (z : Fin n → E) (c : E) :
    projectedKeyResidual hn Kmap (fun i => z i + c) =
      projectedKeyResidual hn Kmap z := by
  funext i
  unfold projectedKeyResidual
  exact congrArg Kmap (congrFun
    (ReaderSourceResidual.tokenResidual_add_const hn z c) i)

/-- 经线性 K 投影后，有效源残差总和仍为零。 -/
theorem projectedKeyResidual_sum_zero {n : ℕ} (hn : 0 < n)
    (Kmap : E →L[ℝ] E) (z : Fin n → E) :
    ∑ i : Fin n, projectedKeyResidual hn Kmap z i = 0 := by
  unfold projectedKeyResidual
  rw [← map_sum, ReaderSourceResidual.readerResidual_sum_zero hn z, map_zero]

/-- 经线性 K 投影后，有效源 K 残差的样本均值严格为零。 -/
theorem projectedKeyResidual_mean_zero {n : ℕ} (hn : 0 < n)
    (Kmap : E →L[ℝ] E) (z : Fin n → E) :
    tokenMean hn (projectedKeyResidual hn Kmap z) = 0 := by
  unfold tokenMean
  rw [projectedKeyResidual_sum_zero hn Kmap z, smul_zero]

/-- 余弦相似度定义：`⟪q, x⟫ / (‖q‖‖x‖)`。 -/
def cosineSim (q x : E) : ℝ :=
  ⟪q, x⟫_ℝ / (‖q‖ * ‖x‖)

/-- 源整体平移下，K 残差的余弦打分不变（K 残差逐 token 不变）。 -/
theorem cosine_key_shift_invariant {n : ℕ} (hn : 0 < n)
    (Kmap : E →L[ℝ] E) (q : E) (z : Fin n → E) (c : E) (i : Fin n) :
    cosineSim q (projectedKeyResidual hn Kmap (fun j => z j + c) i) =
      cosineSim q (projectedKeyResidual hn Kmap z i) := by
  rw [projectedKeyResidual_shift_invariant hn Kmap z c]

/-- 逐 token ℓ2 归一化的 K 残差：`x ⦇ / ‖x‖`（零向量按 Lean 的 `0⁻¹ = 0`
映射为 0）。 -/
def normalizedKey {n : ℕ} (r : Fin n → E) : Fin n → E :=
  fun i => (‖r i‖)⁻¹ • r i

/-- 源整体平移下，归一化 K 残差逐 token 不变。 -/
theorem normalizedKeyResidual_shift_invariant {n : ℕ} (hn : 0 < n)
    (Kmap : E →L[ℝ] E) (z : Fin n → E) (c : E) :
    normalizedKey (projectedKeyResidual hn Kmap (fun j => z j + c)) =
      normalizedKey (projectedKeyResidual hn Kmap z) := by
  unfold normalizedKey
  rw [projectedKeyResidual_shift_invariant hn Kmap z c]

/-- 对任意完整 K 序列，去均值 K 残差的内积等于完整 K 内积减与 token 无关的
常量 `⟪q, mean k⟫`（`qk_norm='none'` 的 logit 平移恒等式）。 -/
theorem key_residual_logit_constant_shift {n : ℕ} (hn : 0 < n)
    (q : E) (k : Fin n → E) (i : Fin n) :
    ⟪q, k i - tokenMean hn k⟫_ℝ =
      ⟪q, k i⟫_ℝ - ⟪q, tokenMean hn k⟫_ℝ := by
  rw [inner_sub_right]

/-- `qk_norm='none'` 时，K 去均值给全部 token 的 logit 加同一常量，softmax
权重与完整 K 完全相同（no-op 边界）。 -/
theorem softmax_key_residual_weights_eq_full {n : ℕ} (hn : 0 < n)
    (q : E) (k : Fin n → E) (i : Fin n) :
    InstanceContentBinding.softmaxAttnWeight (fun j : Fin n =>
        ⟪q, projectedKeyResidual hn (ContinuousLinearMap.id ℝ E) (fun t => k t) j⟫_ℝ) i =
      InstanceContentBinding.softmaxAttnWeight (fun j : Fin n => ⟪q, k j⟫_ℝ) i := by
  have : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have hshift : (fun j : Fin n =>
      ⟪q, projectedKeyResidual hn (ContinuousLinearMap.id ℝ E) (fun t => k t) j⟫_ℝ) =
      fun j : Fin n =>
        ⟪q, k j⟫_ℝ + (-⟪q, tokenMean hn k⟫_ℝ) := by
    funext j
    have hid : projectedKeyResidual hn (ContinuousLinearMap.id ℝ E) (fun t => k t) j =
        k j - tokenMean hn k := by
      unfold projectedKeyResidual
      simp [tokenResidual]
    rw [hid, inner_sub_right]
    ring
  rw [hshift]
  exact ReaderSourceResidual.softmaxAttnWeight_add_const
    (fun j : Fin n => ⟪q, k j⟫_ℝ) (-⟪q, tokenMean hn k⟫_ℝ) i

/-- V 仍读完整 Z 时，给定注意力权重和为 1、线性 V/out 映射下，源整体平移
`z_i ↦ z_i + c` 使输出产生与 query/权重无关的常量等变项 `O(Vmap c)`。 -/
theorem full_value_message_shift_equivariant {n : ℕ}
    (Vmap : E →L[ℝ] E) (O : E →L[ℝ] E) (z : Fin n → E) (c : E)
    (w : Fin n → ℝ) (hw : ∑ i : Fin n, w i = 1) :
    O (∑ i : Fin n, w i • Vmap (z i + c)) =
      O (∑ i : Fin n, w i • Vmap (z i)) + O (Vmap c) := by
  have hmap : ∀ i : Fin n, Vmap (z i + c) = Vmap (z i) + Vmap c :=
    fun i => map_add Vmap (z i) c
  simp_rw [hmap, smul_add]
  rw [Finset.sum_add_distrib]
  have hconst : (∑ i : Fin n, w i • Vmap c) = (∑ i : Fin n, w i) • Vmap c :=
    (Finset.sum_smul).symm
  rw [hconst, hw, one_smul, map_add]

/-- K 投影后源 token 能量按均值分量与零和残差分量正交分解。 -/
theorem decoder_key_energy_split {n : ℕ} (hn : 0 < n)
    (Kmap : E →L[ℝ] E) (z : Fin n → E) :
    ∑ i : Fin n, ‖Kmap (z i)‖ ^ 2
      = (n : ℝ) * ‖tokenMean hn (fun i => Kmap (z i))‖ ^ 2
        + ∑ i : Fin n, ‖projectedKeyResidual hn Kmap z i‖ ^ 2 := by
  have hsplit := CoreMeanSemanticResidual.token_energy_split hn
    (fun i => Kmap (z i))
  rw [projectedKeyResidual_eq_tokenResidual hn Kmap z]
  simpa [CoreMeanSemanticResidual.coreMean,
    CoreMeanSemanticResidual.coreResidual] using hsplit

end

end DecoderSourceKeyResidual
