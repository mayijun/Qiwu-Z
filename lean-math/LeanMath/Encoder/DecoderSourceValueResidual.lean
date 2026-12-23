import Mathlib
import LeanMath.InfoTheory.CoreMeanSemanticResidual
import LeanMath.Encoder.ReaderSourceResidual

/-!
# §2.2.290 DSVR：解码器直连源值残差化（Decoder Source Value Residualization）

`SourceCrossAttention` 直连源 cross-attention 只对 V 投影按有效源 token 去均值，
K 与注意力权重仍读完整源 `Z = s + r`；reader 注意力与 CE 源保持完整 Z。

本文件只形式化有限代数边界：

1. 对任意合法权重（特别 attention 权重和为 1），去均值 V 消息把默认消息中的
   源 V 均值分量整体移除，且该差值经线性 out 映射后与 query/权重无关；
2. 有效源均值残差的零和性、V 投影残差的零和性/均值零性；
3. 源 token 平移常量在 V 投影后仍不改变零和残差逐 token 值，因此 V 中心化消息
   在权重固定时对源平移不变；
4. V 投影后能量按均值与零和残差正交分解。

不证明：实际训练/泛化收益、100/200 步门达标、softmax 权重本身在余弦 qk 下对
源平移的不变性（余弦 K 读完整源，本文件只对给定权重证明 V 残差消息）、
非等长 valid mask 的数值实现、all-invalid 行、Adam 动力学或梯度有界性。
-/

namespace DecoderSourceValueResidual

open scoped InnerProductSpace BigOperators
open NormalizedMeanResidual

noncomputable section

variable {E : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 对 V 逐 token 去有效源均值后的残差序列。 -/
def valueResidual {n : ℕ} (v : Fin n → E) (vMean : E) : Fin n → E :=
  fun i => v i - vMean

/-- 任意源的 V 投影残差：`Vmap (z_i - mean z)`（线性部分，等价于
`Vmap z_i - Vmap(mean z)`）。 -/
def projectedResidual {n : ℕ} (hn : 0 < n) (Vmap : E →L[ℝ] E)
    (z : Fin n → E) : Fin n → E :=
  fun i => Vmap (tokenResidual hn z i)

/-- 去均值 V 消息的加权展开：`∑ w_i (v_i - m) = ∑ w_i v_i - (∑ w_i) m`。 -/
theorem valueResidual_weighted_sum {n : ℕ} (v : Fin n → E) (vMean : E)
    (w : Fin n → ℝ) :
    ∑ i : Fin n, w i • valueResidual v vMean i =
      ∑ i : Fin n, w i • v i - (∑ i : Fin n, w i) • vMean := by
  unfold valueResidual
  simp_rw [smul_sub]
  rw [Finset.sum_sub_distrib]
  congr 1
  exact (Finset.sum_smul).symm

/-- attention 权重和为 1 时，去均值 V 消息精确等于默认 V 消息减源 V 均值。 -/
theorem attention_value_message_minus_mean {n : ℕ} (v : Fin n → E)
    (vMean : E) (w : Fin n → ℝ) (hw : ∑ i : Fin n, w i = 1) :
    ∑ i : Fin n, w i • valueResidual v vMean i =
      ∑ i : Fin n, w i • v i - vMean := by
  rw [valueResidual_weighted_sum v vMean w, hw, one_smul]

/-- 经线性 out 映射 `O` 后，V 中心化消息与默认消息之差为与 query/权重无关的常量
`-O(vMean)`。 -/
theorem out_projected_message_constant_shift {n : ℕ} (O : E →L[ℝ] E)
    (v : Fin n → E) (vMean : E) (w : Fin n → ℝ)
    (hw : ∑ i : Fin n, w i = 1) :
    O (∑ i : Fin n, w i • valueResidual v vMean i) =
      O (∑ i : Fin n, w i • v i) - O vMean := by
  rw [attention_value_message_minus_mean v vMean w hw, map_sub]

/-- 有效源均值残差总和为零（复用 `ReaderSourceResidual.readerResidual_sum_zero`）。 -/
theorem projected_residual_sum_zero {n : ℕ} (hn : 0 < n) (z : Fin n → E) :
    ∑ i : Fin n, tokenResidual hn z i = 0 :=
  ReaderSourceResidual.readerResidual_sum_zero hn z

/-- 经线性 V 投影后，有效源残差总和仍为零。 -/
theorem projectedResidual_sum_zero {n : ℕ} (hn : 0 < n) (Vmap : E →L[ℝ] E)
    (z : Fin n → E) :
    ∑ i : Fin n, projectedResidual hn Vmap z i = 0 := by
  unfold projectedResidual
  rw [← map_sum, ReaderSourceResidual.readerResidual_sum_zero hn z, map_zero]

/-- 经线性 V 投影后，有效源 V 残差的样本均值严格为零。 -/
theorem projectedResidual_mean_zero {n : ℕ} (hn : 0 < n)
    (Vmap : E →L[ℝ] E) (z : Fin n → E) :
    tokenMean hn (projectedResidual hn Vmap z) = 0 := by
  unfold tokenMean
  rw [projectedResidual_sum_zero hn Vmap z, smul_zero]

/-- 源 token 同时平移常量 `c` 时，V 投影残差逐 token 不变（Vmap 线性）。 -/
theorem projectedResidual_shift_invariant {n : ℕ} (hn : 0 < n)
    (Vmap : E →L[ℝ] E) (z : Fin n → E) (c : E) :
    projectedResidual hn Vmap (fun i => z i + c) =
      projectedResidual hn Vmap z := by
  funext i
  unfold projectedResidual
  exact congrArg Vmap (congrFun
    (ReaderSourceResidual.tokenResidual_add_const hn z c) i)

/-- 在 attention 权重固定且和为 1 时，V 中心化消息对源整体平移常量不变。 -/
theorem centered_message_shift_invariant {n : ℕ} (hn : 0 < n)
    (Vmap : E →L[ℝ] E) (z : Fin n → E) (c : E) (w : Fin n → ℝ) :
    (∑ i : Fin n, w i • projectedResidual hn Vmap (fun j => z j + c) i) =
      ∑ i : Fin n, w i • projectedResidual hn Vmap z i := by
  rw [projectedResidual_shift_invariant hn Vmap z c]

/-- V 投影后源 token 能量按均值分量与零和残差分量正交分解。 -/
theorem decoder_value_energy_split {n : ℕ} (hn : 0 < n)
    (Vmap : E →L[ℝ] E) (z : Fin n → E) :
    ∑ i : Fin n, ‖Vmap (z i)‖ ^ 2
      = (n : ℝ) * ‖tokenMean hn (fun i => Vmap (z i))‖ ^ 2
        + ∑ i : Fin n, ‖tokenResidual hn (fun i => Vmap (z i)) i‖ ^ 2 := by
  simpa [CoreMeanSemanticResidual.coreMean,
    CoreMeanSemanticResidual.coreResidual] using
    CoreMeanSemanticResidual.token_energy_split hn (fun i => Vmap (z i))

end

end DecoderSourceValueResidual
