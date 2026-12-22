import Mathlib
import LeanMath.InfoTheory.NormalizedMeanResidual

/-!
# 中心化 decoder 查询路径与原始源 Z 通路的有限代数解耦（DEV §2.2.269）

对应 `math/dev.md` §2.2.269：当 encoder 输出写成 `z_i = m + r_i`（`m` 为样本语义
均值通道，`∑ r_i = 0`），若 decoder query/self 路径只接收按 token 中心化的
`C(z)_i = z_i - mean(z)`，则 query 路径对共同平移 `z_i -> z_i + c` 完全不变，
因而不再依赖 `m`；而 source cross-attention 仍接收原始 `z_i = m + r_i`，保留
decoder 源消费对 `m` 的依赖。

本文件只证明：
- token 均值/残差的平移不变性与均值装配恒等式；
- query 路径对共同平移不变、对语义均值 `m` 的独立抽象函数 `g` 仅见残差 `r`；
- source 原始 token 按构造保留 `m + r_i`。

不形式化：优化动力学、梯度冲突/平衡、attention 源消费幅度、反塌缩几何、seed
稳健性或学习收益；这些必须由后续实验门禁检验。
-/

namespace CenteredDecoderDecoupling

open scoped InnerProductSpace BigOperators
open NormalizedMeanResidual

noncomputable section

variable {E : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem tokenMean_add_const {n : ℕ} (hn : 0 < n) (z : Fin n → E) (c : E) :
    tokenMean hn (fun i => z i + c) = tokenMean hn z + c := by
  unfold tokenMean
  rw [Finset.sum_add_distrib]
  have hconst : (∑ _i : Fin n, c) = (n : ℝ) • c := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    rw [Nat.cast_smul_eq_nsmul]
  rw [hconst, smul_add, smul_smul]
  have hnpos : (n : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hn)
  have : (n : ℝ)⁻¹ * (n : ℝ) = 1 := inv_mul_cancel₀ hnpos
  rw [this, one_smul]

theorem tokenResidual_add_const {n : ℕ} (hn : 0 < n) (z : Fin n → E) (c : E) :
    tokenResidual hn (fun i => z i + c) = tokenResidual hn z := by
  funext i
  unfold tokenResidual
  rw [tokenMean_add_const hn z c, add_sub_add_right_eq_sub]

/-- 把均值通道 `m` 与零和残差 `r` 装配为共同 Z：`z_i = m + r_i`。 -/
def attachMean {n : ℕ} (m : E) (r : Fin n → E) : Fin n → E :=
  fun i => m + r i

theorem tokenMean_attachMean {n : ℕ} (hn : 0 < n) (m : E) (r : Fin n → E)
    (hr : ∑ i : Fin n, r i = 0) :
    tokenMean hn (attachMean m r) = m := by
  unfold attachMean
  have hcomm : (fun i => m + r i) = (fun i => r i + m) := by
    funext i; rw [add_comm]
  rw [hcomm, tokenMean_add_const hn r m]
  have hrmean : tokenMean hn r = 0 := by
    unfold tokenMean
    rw [hr, smul_zero]
  rw [hrmean, zero_add]

theorem tokenResidual_attachMean {n : ℕ} (hn : 0 < n) (m : E) (r : Fin n → E)
    (hr : ∑ i : Fin n, r i = 0) :
    tokenResidual hn (attachMean m r) = r := by
  funext i
  unfold tokenResidual
  change m + r i - tokenMean hn (attachMean m r) = r i
  rw [tokenMean_attachMean hn m r hr]
  abel

/-- query 路径只依赖 token 中心化后的残差；对共同平移 `+c` 不变。 -/
def queryOutput {n : ℕ} {α : Type*} (hn : 0 < n) (g : (Fin n → E) → α)
    (z : Fin n → E) : α :=
  g (tokenResidual hn z)

theorem queryOutput_add_const {n : ℕ} {α : Type*} (hn : 0 < n)
    (g : (Fin n → E) → α) (z : Fin n → E) (c : E) :
    queryOutput hn g (fun i => z i + c) = queryOutput hn g z := by
  unfold queryOutput
  rw [tokenResidual_add_const hn z c]

theorem queryOutput_attachMean {n : ℕ} {α : Type*} (hn : 0 < n)
    (g : (Fin n → E) → α) (m : E) (r : Fin n → E)
    (hr : ∑ i : Fin n, r i = 0) :
    queryOutput hn g (attachMean m r) = g r := by
  unfold queryOutput
  rw [tokenResidual_attachMean hn m r hr]

/-- 跨样本坐标规范平移 `z_i -> z_i - μ`（如 z_output_center）只平移 token 均值，
不改变残差与 query 路径；source 路径看到平移后的均值 `m - μ`。 -/
theorem tokenMean_sub_const {n : ℕ} (hn : 0 < n) (z : Fin n → E) (c : E) :
    tokenMean hn (fun i => z i - c) = tokenMean hn z - c := by
  have h := tokenMean_add_const hn z (-c)
  have hfun : (fun i => z i + (-c)) = (fun i => z i - c) := by
    funext i; abel
  rw [hfun] at h
  rw [h, sub_eq_add_neg]

theorem queryOutput_sub_const {n : ℕ} {α : Type*} (hn : 0 < n)
    (g : (Fin n → E) → α) (z : Fin n → E) (c : E) :
    queryOutput hn g (fun i => z i - c) = queryOutput hn g z := by
  have h := queryOutput_add_const hn g z (-c)
  have hfun : (fun i => z i + (-c)) = (fun i => z i - c) := by
    funext i; abel
  rw [hfun] at h
  exact h

theorem queryOutput_attachMean_gauge {n : ℕ} {α : Type*} (hn : 0 < n)
    (g : (Fin n → E) → α) (m : E) (r : Fin n → E) (μ : E)
    (hr : ∑ i : Fin n, r i = 0) :
    queryOutput hn g (fun i => attachMean m r i - μ) = g r := by
  have hfun : (fun i => attachMean m r i - μ) = attachMean (m - μ) r := by
    funext i; unfold attachMean; abel
  rw [hfun]
  exact queryOutput_attachMean hn g (m - μ) r hr

end

end CenteredDecoderDecoupling
