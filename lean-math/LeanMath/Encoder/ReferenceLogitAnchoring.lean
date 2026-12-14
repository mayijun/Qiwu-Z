import Mathlib

/-! # 参考类均值 logit 锚定：参考均值归零、差分不变与梯度形式

对应 `math/dev.md` §2.2.82。C317 阴性后的只读校准显示：200 步的 test 回归是
逐类平均 logit 相对 p0h 参考的共模漂移；固定参考偏置
`b_j = mean_i u_j(z_i^p0h)` 后，同一批特征的 test 从 10.23% 回到 16–17%。
本文件验证该机制的有限代数核心：

1. **参考均值归零**：在参考集上，校准 logit `u_j - b_j` 的逐类均值恰为 0；
   训练后出现的非零 class-mean 都是写入的漂移，不是锚的固有偏置。
2. **逐样本差分不变**：同一类在两个样本上的 logit 差在校准后不变；偏置只改
   类间竞争，不压缩逐样本残差。
3. **零偏置恒等**：`b=0` 时逐位退化为 C315 的未校准损失。
4. **梯度形式不变**：对 `f y - b` 求导等于对 `f y` 求导（常数偏置不改变
   一阶梯度），与 §2.2.80 的 S2 同形。

不验证：参考集代表性、softmax/CE 的完整最优性、优化收敛、梯度方差、top-1
提升、instance/token/decoder 对齐或跨域收益。
-/

namespace ReferenceLogitAnchoring

open Finset

variable {κ ι : Type*} [Fintype κ] [Fintype ι]

/-- 参考集上的逐类平均 logit：`b_j = (1/|κ|) Σ_i u_i,j`。 -/
noncomputable def refBias (u : κ → ι → ℝ) : ι → ℝ :=
  fun j => (∑ i, u i j) / (Fintype.card κ : ℝ)

omit [Fintype ι] in
/-- R1：参考集上校准 logit 的逐类均值为零。 -/
theorem reference_mean_zero (u : κ → ι → ℝ)
    (hcard : (Fintype.card κ : ℝ) ≠ 0) (j : ι) :
    (∑ i, (u i j - refBias u j)) / (Fintype.card κ : ℝ) = 0 := by
  have hconst : (∑ _i : κ, refBias u j) = (Fintype.card κ : ℝ) * refBias u j := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [Finset.sum_sub_distrib, hconst]
  unfold refBias
  field_simp [hcard]
  ring

omit [Fintype ι] in
/-- R2：同一类在两个样本上的 logit 差在校准后不变。 -/
theorem bias_cancels_in_sample_difference (u : κ → ι → ℝ) (z z' : κ) (j : ι) :
    (u z j - refBias u j) - (u z' j - refBias u j) = u z j - u z' j := by
  ring

omit [Fintype κ] [Fintype ι] in
/-- R4：零偏置时校准 logit 等于原 logit。 -/
theorem zero_bias_identity (u : κ → ι → ℝ) :
    (fun i j => u i j - 0) = u := by
  funext i j
  simp

/-- R3：常数偏置不改变一阶导数。 -/
theorem bias_deriv_eq (f : ℝ → ℝ) (b x : ℝ) :
    deriv (fun y => f y - b) x = deriv f x := by
  exact deriv_sub_const b

end ReferenceLogitAnchoring
