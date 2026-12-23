import Mathlib
import LeanMath.InfoTheory.CoreMeanSemanticResidual
import LeanMath.Encoder.ReaderSourceResidual
import LeanMath.Encoder.DecoderSourceKeyResidual

/-!
# §2.2.292 LARM-SCA：可学习逐头凸混合源注意力路由

`SourceCrossAttention` 保留两条由同一 `V` 读出的注意力消息：
完整 K 路由 `M^F = ∑ a^F_i v_i` 与按有效 token 去均值的残差 K 路由
`M^R = ∑ a^R_i v_i`；每头门 `α_h = sigmoid γ_h ∈ (0,1)` 取凸混合
`M^α = (1-α) M^F + α M^R = ∑ ((1-α)a^F_i + αa^R_i) v_i`。

本文件只形式化有限代数/导数边界：

1. 混合权重非负、和为 1，等价于两支消息的凸混合；
2. 对任意概率权重，V 消息精确分解为“V 均值 + 零和残差加权和”，
   故 LARM 的混合消息对任意 α 保持 V 均值系数为 1；
3. 混合消息范数不超过有效 V token 的最大范数；
4. 端点 α=0 / α=1 分别退化为完整路由 / 残差路由；
5. `qk_norm='none'` 时残差 K 与完整 K 的 softmax 权重相同（引用 DSKR 定理），
   因而混合权重的 no-op 边界成立；
6. sigmoid 门取值 (0,1)、初始化为 1/2、对 logit 的导数为 `σ(1-σ)`，
   且混合消息作为门函数在任意点的导数为 `σ(1-σ) • (M^R - M^F)`。

不证明：训练收益、own CE/source/fixed 指标、门不饱和、优化收敛、Adam 动力学、
bf16/eps 数值误差、all-invalid 行的实现细节、梯度有界或 B>1 收益。
-/

namespace DecoderSourceKeyMix

open scoped InnerProductSpace BigOperators
open NormalizedMeanResidual

noncomputable section

variable {E : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 逐头凸混合权重：`α` 混合完整路由权重 `a` 与残差路由权重 `b`。 -/
def mixedWeight {ι : Type*} (α : ℝ) (a b : ι → ℝ) (i : ι) : ℝ :=
  (1 - α) * a i + α * b i

theorem mixedWeight_nonneg {ι : Type*} (α : ℝ) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (a b : ι → ℝ) (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, 0 ≤ b i) (i : ι) :
    0 ≤ mixedWeight α a b i := by
  unfold mixedWeight
  exact add_nonneg (mul_nonneg (sub_nonneg.mpr hα1) (ha i))
    (mul_nonneg hα0 (hb i))

theorem mixedWeight_sum_one {ι : Type*} [Fintype ι] (α : ℝ)
    (a b : ι → ℝ) (ha : ∑ i, a i = 1) (hb : ∑ i, b i = 1) :
    ∑ i, mixedWeight α a b i = 1 := by
  unfold mixedWeight
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ha, hb]
  ring

theorem mixedWeight_zero {ι : Type*} (a b : ι → ℝ) (i : ι) :
    mixedWeight 0 a b i = a i := by
  unfold mixedWeight
  ring

theorem mixedWeight_one {ι : Type*} (a b : ι → ℝ) (i : ι) :
    mixedWeight 1 a b i = b i := by
  unfold mixedWeight
  ring

/-- 两支注意力消息的凸混合严格等于以混合权重对同一组 V token 的加权和。 -/
theorem mixed_message_eq_weighted_sum {n : ℕ} (α : ℝ)
    (a b : Fin n → ℝ) (v : Fin n → E) :
    (1 - α) • (∑ i : Fin n, a i • v i) + α • (∑ i : Fin n, b i • v i) =
      ∑ i : Fin n, mixedWeight α a b i • v i := by
  rw [Finset.smul_sum, Finset.smul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  unfold mixedWeight
  rw [add_smul, smul_smul, smul_smul]

/-- 任意概率权重下，V 消息 = V 算术均值 + 加权零和残差。 -/
theorem weighted_message_eq_mean_add_residual {n : ℕ} (hn : 0 < n)
    (v : Fin n → E) (w : Fin n → ℝ) (hw : ∑ i : Fin n, w i = 1) :
    ∑ i : Fin n, w i • v i =
      tokenMean hn v + ∑ i : Fin n, w i • (v i - tokenMean hn v) := by
  have hres : ∑ i : Fin n, w i • (v i - tokenMean hn v) =
      ∑ i : Fin n, w i • v i - (∑ i : Fin n, w i) • tokenMean hn v := by
    simp_rw [smul_sub]
    rw [Finset.sum_sub_distrib, Finset.sum_smul]
  rw [hres, hw, one_smul]
  abel

/-- LARM 核心恒等式：混合消息对任意 α 与任意概率权重分布，V 均值系数恒为 1。 -/
theorem mixed_message_preserves_value_mean {n : ℕ} (hn : 0 < n) (α : ℝ)
    (a b : Fin n → ℝ) (v : Fin n → E)
    (ha : ∑ i : Fin n, a i = 1) (hb : ∑ i : Fin n, b i = 1) :
    (1 - α) • (∑ i : Fin n, a i • v i) + α • (∑ i : Fin n, b i • v i) =
      tokenMean hn v +
        ∑ i : Fin n, mixedWeight α a b i • (v i - tokenMean hn v) := by
  rw [mixed_message_eq_weighted_sum]
  exact weighted_message_eq_mean_add_residual hn v (mixedWeight α a b)
    (mixedWeight_sum_one α a b ha hb)

/-- 概率权重下消息范数不超过 token 最大范数。 -/
theorem weighted_message_norm_le {n : ℕ} (v : Fin n → E) (w : Fin n → ℝ)
    (hwpos : ∀ i, 0 ≤ w i) (hw : ∑ i : Fin n, w i = 1) {R : ℝ} (_hR0 : 0 ≤ R)
    (hR : ∀ i, ‖v i‖ ≤ R) :
    ‖∑ i : Fin n, w i • v i‖ ≤ R := by
  calc
    ‖∑ i : Fin n, w i • v i‖ ≤ ∑ i : Fin n, ‖w i • v i‖ := norm_sum_le _ _
    _ = ∑ i : Fin n, w i * ‖v i‖ := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hwpos i)]
    _ ≤ ∑ i : Fin n, w i * R :=
        Finset.sum_le_sum
          (fun i _ => mul_le_mul_of_nonneg_left (hR i) (hwpos i))
    _ = R := by
        rw [← Finset.sum_mul, hw, one_mul]

/-- 混合消息落在 V token 凸包内：范数不超过有效 V token 的最大范数。 -/
theorem mixed_message_norm_le {n : ℕ} (α : ℝ) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (a b : Fin n → ℝ) (v : Fin n → E)
    (ha0 : ∀ i, 0 ≤ a i) (hb0 : ∀ i, 0 ≤ b i)
    (ha : ∑ i : Fin n, a i = 1) (hb : ∑ i : Fin n, b i = 1)
    {R : ℝ} (hR0 : 0 ≤ R) (hR : ∀ i, ‖v i‖ ≤ R) :
    ‖(1 - α) • (∑ i : Fin n, a i • v i) +
        α • (∑ i : Fin n, b i • v i)‖ ≤ R := by
  rw [mixed_message_eq_weighted_sum]
  exact weighted_message_norm_le v (mixedWeight α a b)
    (fun i => mixedWeight_nonneg α hα0 hα1 a b ha0 hb0 i)
    (mixedWeight_sum_one α a b ha hb) hR0 hR

/-- 端点 α=0 精确退化为完整 K 路由消息。 -/
theorem mixed_message_at_zero {n : ℕ} (a b : Fin n → ℝ) (v : Fin n → E) :
    (1 - (0 : ℝ)) • (∑ i : Fin n, a i • v i) +
        0 • (∑ i : Fin n, b i • v i) =
      ∑ i : Fin n, a i • v i := by
  simp

/-- 端点 α=1 精确退化为残差 K 路由消息。 -/
theorem mixed_message_at_one {n : ℕ} (a b : Fin n → ℝ) (v : Fin n → E) :
    (1 - (1 : ℝ)) • (∑ i : Fin n, a i • v i) +
        1 • (∑ i : Fin n, b i • v i) =
      ∑ i : Fin n, b i • v i := by
  simp

/-- sigmoid 门取值严格在 (0,1)。 -/
theorem gate_sigmoid_mem_Ioo (g : ℝ) :
    0 < Real.sigmoid g ∧ Real.sigmoid g < 1 :=
  ⟨Real.sigmoid_pos g, Real.sigmoid_lt_one g⟩

/-- 初始化 γ=0 时门恰为对称最大熵值 1/2。 -/
theorem gate_zero_eq_half : Real.sigmoid (0 : ℝ) = (1 / 2 : ℝ) := by
  rw [Real.sigmoid_zero]
  norm_num

/-- 门对 logit 的导数为 `σ(1-σ)`（sigmoid 链式项）。 -/
theorem gate_deriv_formula (g : ℝ) :
    HasDerivAt Real.sigmoid (Real.sigmoid g * (1 - Real.sigmoid g)) g :=
  Real.hasDerivAt_sigmoid g

/-- 逐头消息作为门 logit 函数的导数：
`d/dγ [(1-σ(γ))•M^F + σ(γ)•M^R] = σ(γ)(1-σ(γ)) • (M^R - M^F)`。 -/
theorem mixed_message_hasDerivAt_gate (g : ℝ) (mF mR : E) :
    HasDerivAt
      (fun x : ℝ => (1 - Real.sigmoid x) • mF + Real.sigmoid x • mR)
      ((Real.sigmoid g * (1 - Real.sigmoid g)) • (mR - mF)) g := by
  have hs := Real.hasDerivAt_sigmoid g
  have h1 : HasDerivAt (fun x : ℝ => (1 - Real.sigmoid x) • mF)
      ((-(Real.sigmoid g * (1 - Real.sigmoid g))) • mF) g := by
    simpa using (hs.const_sub (1 : ℝ)).smul_const mF
  have h2 : HasDerivAt (fun x : ℝ => Real.sigmoid x • mR)
      ((Real.sigmoid g * (1 - Real.sigmoid g)) • mR) g := by
    simpa using hs.smul_const mR
  convert h1.add h2 using 1
  simp [sub_eq_add_neg, add_comm]

/-- `qk_norm='none'` 时，完整 K 与去均值残差 K 的 softmax 权重相同
（复用 §2.2.291 DSKR 的平移不变 no-op 定理）。 -/
theorem softmax_full_eq_residual_qk_none {n : ℕ} (hn : 0 < n)
    (q : E) (k : Fin n → E) (i : Fin n) :
    InstanceContentBinding.softmaxAttnWeight
        (fun j : Fin n => ⟪q, k j⟫_ℝ) i =
      InstanceContentBinding.softmaxAttnWeight
        (fun j : Fin n =>
          ⟪q, DecoderSourceKeyResidual.projectedKeyResidual hn
            (ContinuousLinearMap.id ℝ E) (fun t => k t) j⟫_ℝ) i :=
  (DecoderSourceKeyResidual.softmax_key_residual_weights_eq_full hn q k i).symm

/-- 两路权重相同意味着混合权重与 α 无关（no-op）。 -/
theorem mixedWeight_eq_of_distributions_eq {ι : Type*} (α : ℝ)
    (a b : ι → ℝ) (hab : a = b) (i : ι) :
    mixedWeight α a b i = a i := by
  subst hab
  unfold mixedWeight
  ring

end

end DecoderSourceKeyMix
