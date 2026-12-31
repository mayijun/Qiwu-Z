import Mathlib
import LeanMath.Encoder.ReaderTopK

/-!
# DEV §2.2.340：reader attention 温度对两源差模保留的有限代数核心

P022 冻结后验显示：`txt_from_img` reader 的 softmax logits 温度 τ 从 1 降到
0.125 时，base z 的 masked donor token 残差从 2.9% 升到 20.9%，D011 主内容
端点配对差 +0.0166 CI 下界 >0（仅推理期干预）。本文件只固定最小代数命题：

1. 两个源 `c + dv` 与 `c - dv` 的软最大消息 = `c + (p0 - p1) dv`；
2. `p0 - p1 = (exp(2x/τ) - 1) / (exp(2x/τ) + 1)`；
3. 当 `x ≥ 0`、`0 < τ1 ≤ τ2` 时，`p0(τ2) - p1(τ2) ≤ p0(τ1) - p1(τ1)`：
   温度越低，两点 softmax 对差模 `dv` 的保留系数越大（配合已有
   `ReaderTopK.uniform_two_sources`：均匀权重时差模精确抵消）。

不证明：训练收益、序列 softmax 熵/优化稳定性、梯度/bf16 数值、真实 0.3B
收敛、或其他能力端点；只给出 P022 机制候选的有限代数边界。
-/

namespace ReaderAttnTemp

open ReaderTopK

variable {d : ℕ}

/-- 两 logit `+x`、`-x` 在温度 `T > 0` 下 softmax 的源 0 权重。 -/
noncomputable def twoPointProb0 (x T : ℝ) : ℝ :=
  Real.exp (x / T) / (Real.exp (x / T) + Real.exp (-x / T))

/-- 两 logit `+x`、`-x` 在温度 `T > 0` 下 softmax 的源 1 权重。 -/
noncomputable def twoPointProb1 (x T : ℝ) : ℝ :=
  Real.exp (-x / T) / (Real.exp (x / T) + Real.exp (-x / T))

/-- 两点 softmax 权重和为 1（T>0）。 -/
theorem twoPointProb_sum_one (x T : ℝ) (_hT : 0 < T) :
    twoPointProb0 x T + twoPointProb1 x T = 1 := by
  have hpos : 0 < Real.exp (x / T) + Real.exp (-x / T) := by positivity
  unfold twoPointProb0 twoPointProb1
  field_simp [ne_of_gt hpos]

/-- 两源消息 = 共同项 `c` + 对比系数 `(p0 - p1)` 乘以差模 `dv`。 -/
theorem twoPoint_message (c dv : Fin d → ℝ) (x T : ℝ) (hT : 0 < T) :
    twoPointProb0 x T • twoSources c dv 0
      + twoPointProb1 x T • twoSources c dv 1
      = c + (twoPointProb0 x T - twoPointProb1 x T) • dv := by
  have hsum := twoPointProb_sum_one x T hT
  ext i
  simp only [twoSources, Pi.add_apply, Pi.smul_apply, smul_eq_mul, ite_true]
  have hc : twoPointProb0 x T + twoPointProb1 x T = 1 := hsum
  calc
    twoPointProb0 x T * (c i + dv i) + twoPointProb1 x T * (c i - dv i)
        = (twoPointProb0 x T + twoPointProb1 x T) * c i
            + (twoPointProb0 x T - twoPointProb1 x T) * dv i := by ring
    _ = 1 * c i + (twoPointProb0 x T - twoPointProb1 x T) * dv i := by rw [hc]
    _ = c i + (twoPointProb0 x T - twoPointProb1 x T) * dv i := by ring

/-- 对比系数等于 `(r - 1) / (r + 1)`，其中 `r = exp(2x/T)` 为权重比。 -/
theorem twoPointProb_contrast_eq (x T : ℝ) (_hT : 0 < T) :
    twoPointProb0 x T - twoPointProb1 x T
      = (twoPointWeightRatio x T - 1) / (twoPointWeightRatio x T + 1) := by
  have ha : Real.exp (x / T) ≠ 0 := Real.exp_ne_zero _
  have h2 : Real.exp (2 * x / T)
      = Real.exp (x / T) * Real.exp (x / T) := by
    rw [show 2 * x / T = x / T + x / T by ring, Real.exp_add]
  have hneg : Real.exp (-x / T) = (Real.exp (x / T))⁻¹ := by
    rw [show -x / T = -(x / T) by ring, Real.exp_neg]
  unfold twoPointProb0 twoPointProb1 twoPointWeightRatio
  rw [h2, hneg]
  field_simp [ha]

/-- 权重比增大时，对比系数 `(r - 1) / (r + 1)` 不减（`r ≥ 1`）。 -/
theorem contrast_le_contrast {r1 r2 : ℝ} (h2 : 1 ≤ r2) (h12 : r2 ≤ r1) :
    (r2 - 1) / (r2 + 1) ≤ (r1 - 1) / (r1 + 1) := by
  have h2pos : 0 < r2 + 1 := by linarith
  have h1pos : 0 < r1 + 1 := by linarith
  rw [div_le_div_iff₀ h2pos h1pos]
  nlinarith

/-- 温度越低（`0 < T1 ≤ T2`、`x ≥ 0`），两点 softmax 对差模的对比系数越大。 -/
theorem twoPointContrast_mono_temp (x T1 T2 : ℝ)
    (hx : 0 ≤ x) (hT1 : 0 < T1) (h12 : T1 ≤ T2) :
    twoPointProb0 x T2 - twoPointProb1 x T2
      ≤ twoPointProb0 x T1 - twoPointProb1 x T1 := by
  have hT2 : 0 < T2 := lt_of_lt_of_le hT1 h12
  rw [twoPointProb_contrast_eq x T2 hT2, twoPointProb_contrast_eq x T1 hT1]
  apply contrast_le_contrast
  · -- `1 ≤ exp(2x/T2)`：x ≥ 0 且 T2 > 0
    unfold twoPointWeightRatio
    rw [Real.one_le_exp_iff]
    exact div_nonneg (by linarith) (le_of_lt hT2)
  · exact twoPointWeightRatio_mono_temp x T1 T2 hx hT1 h12

/-- 高温极限的对比系数不大于有限温度；即 `T ≥ 1` 时锐化温度系数更大
    （`x ≥ 0`，作为温度选择 `τ=0.125 ≤ 1` 的边界面）。 -/
theorem twoPointContrast_temp_le_one (x T : ℝ) (hx : 0 ≤ x)
    (hT : 1 ≤ T) :
    twoPointProb0 x T - twoPointProb1 x T
      ≤ twoPointProb0 x 1 - twoPointProb1 x 1 := by
  exact twoPointContrast_mono_temp x 1 T hx (by norm_num) hT

end ReaderAttnTemp
