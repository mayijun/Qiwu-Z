import Mathlib
import LeanMath.Encoder.InstanceContentBinding
import LeanMath.Encoder.SemanticPoolQueryLR
import LeanMath.InfoTheory.CoreMeanSemanticResidual

/-!
# §2.2.289 RSRA：读者源残差注意力（Reader Source Residual Attention）

将 CrossModalReader 注意力 K/V 的源 token 按有效位置去均值后，注意力消息只读
共同 Z 构造 `Z_i = sg(s) + r_i` 的零和残差 `r_i`；decoder 直连源路径与 CE
源仍读完整 Z。本文件只形式化有限代数边界：

1. 源 token 整体平移 `x ↦ x + c` 不改变 softmax 注意力权重（分数整体平移常量）；
2. 源去均值即零和残差（复用 tokenMean/tokenResidual，均值恒为零、总和为零）；
3. 线性 value/out 映射下，注意力消息 = 源均值消息 + 零和残差消息；
   去均值只移除与 query/权重无关的源均值消息；
4. 源 token 能量按均值分量与残差分量正交分解（复用 token_energy_split）。

不证明：实际训练/泛化收益、100 步 G0–G3 门达标、非等长 valid 掩码下
PyTorch `mean` 的数值实现、decoder 直连源是否在有限步内补偿均值消息移除、
softmax 数值稳定或梯度有界性；这些由实现审计、CPU 测试与预注册 GPU smoke/pilot 检查。
-/

namespace ReaderSourceResidual

open scoped InnerProductSpace BigOperators
open InstanceContentBinding

noncomputable section

/-- 给所有源 token 的每个坐标同时加常量 `c` 时，有限类 softmax 权重不变。 -/
theorem softmaxAttnWeight_add_const {ι : Type*} [Fintype ι] [Nonempty ι]
    (s : ι → ℝ) (δ : ℝ) (i : ι) :
    softmaxAttnWeight (fun j => s j + δ) i = softmaxAttnWeight s i := by
  rw [SemanticPoolQueryLR.softmaxAttnWeight_eq_inv_sum_shift (fun j => s j + δ) i,
      SemanticPoolQueryLR.softmaxAttnWeight_eq_inv_sum_shift s i]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  rw [show s j + δ - (s i + δ) = s j - s i by ring]

/-- 线性 Q·(x+c) 分数等于 Q·x 加上与 token 无关的常量 Q·c。 -/
theorem dot_add_const {d : ℕ} (q x c : Fin d → ℝ) :
    dot q (fun i => x i + c i) = dot q x + dot q c := by
  unfold dot
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- 源 token 全体加常量向量 `c` 时，有限 reader 注意力权重逐项不变。 -/
theorem readerLogits_add_const_invariant {d n : ℕ} (hn : 0 < n)
    (q : Fin d → ℝ) (x : Fin n → Fin d → ℝ) (c : Fin d → ℝ) (i : Fin n) :
    softmaxAttnWeight (fun j => dot q (fun k => x j k + c k)) i =
      softmaxAttnWeight (fun j => dot q (x j)) i := by
  have : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have hshift : (fun j : Fin n => dot q (fun k => x j k + c k)) =
      fun j => dot q (x j) + dot q c := by
    funext j
    exact dot_add_const q (x j) c
  rw [hshift]
  exact softmaxAttnWeight_add_const (fun j => dot q (x j)) (dot q c) i

/-- 去均值源残差的总和为零（零和约束，复用 `sum_tokenResidual_zero`）。 -/
theorem readerResidual_sum_zero {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n : ℕ} (hn : 0 < n) (z : Fin n → E) :
    ∑ i : Fin n, NormalizedMeanResidual.tokenResidual hn z i = 0 :=
  NormalizedMeanResidual.sum_tokenResidual_zero hn z

/-- 去均值源残差的样本均值严格为零。 -/
theorem readerMean_residual_zero {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n : ℕ} (hn : 0 < n) (z : Fin n → E) :
    NormalizedMeanResidual.tokenMean hn
        (NormalizedMeanResidual.tokenResidual hn z) = 0 := by
  unfold NormalizedMeanResidual.tokenMean
  rw [NormalizedMeanResidual.sum_tokenResidual_zero hn z, smul_zero]

/-- 所有源 token 同时平移常量向量 `c`，零和残差逐 token 不变。 -/
theorem tokenResidual_add_const {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n : ℕ} (hn : 0 < n) (z : Fin n → E) (c : E) :
    NormalizedMeanResidual.tokenResidual hn (fun i => z i + c) =
      NormalizedMeanResidual.tokenResidual hn z := by
  have hsum_c : (∑ _i : Fin n, c) = (n : ℝ) • c := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    exact (Nat.cast_smul_eq_nsmul ℝ n c).symm
  have hmean : NormalizedMeanResidual.tokenMean hn (fun i => z i + c) =
      NormalizedMeanResidual.tokenMean hn z + c := by
    unfold NormalizedMeanResidual.tokenMean
    rw [Finset.sum_add_distrib, hsum_c, smul_add, smul_smul]
    have hnpos : (n : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hn)
    rw [inv_mul_cancel₀ hnpos, one_smul]
  funext i
  unfold NormalizedMeanResidual.tokenResidual
  rw [hmean]
  exact add_sub_add_right_eq_sub (z i) (NormalizedMeanResidual.tokenMean hn z) c

/-- 线性 value/out 映射 `T` 下，源去均值后的注意力消息 =
    原注意力消息 − (权重和) × 源均值消息。 -/
theorem weighted_centered_message_decomp {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n : ℕ} (hn : 0 < n) (T : E →L[ℝ] E)
    (z : Fin n → E) (w : Fin n → ℝ) :
    T (∑ i : Fin n, w i • NormalizedMeanResidual.tokenResidual hn z i) =
      T (∑ i : Fin n, w i • z i)
        - (∑ i : Fin n, w i) • T (NormalizedMeanResidual.tokenMean hn z) := by
  have hsum : (∑ i : Fin n,
      w i • NormalizedMeanResidual.tokenResidual hn z i) =
      (∑ i : Fin n, w i • z i)
        - (∑ i : Fin n, w i) • NormalizedMeanResidual.tokenMean hn z := by
    unfold NormalizedMeanResidual.tokenResidual
    simp_rw [smul_sub]
    rw [Finset.sum_sub_distrib]
    congr 1
    exact (Finset.sum_smul).symm
  rw [hsum, map_sub, map_smul]

/-- 注意力权重和为 1 时，去均值恰好只移除源均值消息，保留全部残差消息。 -/
theorem attention_message_mean_removed {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n : ℕ} (hn : 0 < n) (T : E →L[ℝ] E)
    (z : Fin n → E) (w : Fin n → ℝ) (hw : ∑ i : Fin n, w i = 1) :
    T (∑ i : Fin n, w i • NormalizedMeanResidual.tokenResidual hn z i) =
      T (∑ i : Fin n, w i • z i)
        - T (NormalizedMeanResidual.tokenMean hn z) := by
  rw [weighted_centered_message_decomp hn T z w, hw, one_smul]

/-- 源 token 能量正交分解为均值分量与零和残差分量之和。 -/
theorem reader_energy_split {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n : ℕ} (hn : 0 < n) (z : Fin n → E) :
    ∑ i : Fin n, ‖z i‖ ^ 2
      = (n : ℝ) * ‖NormalizedMeanResidual.tokenMean hn z‖ ^ 2
        + ∑ i : Fin n, ‖NormalizedMeanResidual.tokenResidual hn z i‖ ^ 2 := by
  simpa [CoreMeanSemanticResidual.coreMean,
    CoreMeanSemanticResidual.coreResidual] using
    CoreMeanSemanticResidual.token_energy_split hn z

end

end ReaderSourceResidual
