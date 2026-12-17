import LeanMath.InfoTheory.CosineSourceAttention
import LeanMath.InfoTheory.LinearSourceGain

/-! # 余弦覆盖 × 固定线性增益组合（DEV §2.2.214 / C654 候选）

把两份已证边界合成一个可同时成立的结论：
- 余弦归一化 Q/K 使 logits∈[-1,1]，从而任意两 key 权重比 ≤e²、有效 key 数
  （逆参与度）≥ 1+(n−1)e⁻²（`CosineSourceAttention`）；
- 固定线性残差增益 `h+g·m` 使源 message 差精确缩放 g（`LinearSourceGain`），
  方向与相对幅度序保持、无饱和导数衰减。

本文件只证两条性质的合取；**不证** 源敏感/CE 收益/训练收敛/残差绝对范数上界。
-/

namespace CosineLinearSourceGain

open CosineSourceAttention LinearSourceGain

/-- 余弦 logits 有界下权重比 ≤e² 与线性增益源差精确缩放 g 可同时成立。 -/
theorem cosine_weight_ratio_and_linear_contrast
    {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (l : ι → ℝ) (hl : ∀ j, |l j| ≤ 1) {i j : ι}
    {n : ℕ} {c : ℝ} (hc : 0 ≤ c) (m1 m2 : Fin n → ℝ) :
    softmaxW l i ≤ Real.exp 2 * softmaxW l j ∧
      rms (fun k => c * m1 k - c * m2 k) = c * rms (fun k => m1 k - m2 k) := by
  constructor
  · exact softmaxW_ratio_le l (abs_le.mp (hl i)).2 (abs_le.mp (hl j)).1
  · exact rms_diff_smul hc m1 m2

/-- 余弦 logits 有界下有效 key 下界与正线性增益源差精确缩放可同时成立。 -/
theorem cosine_effective_keys_and_linear_gain
    {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (l : ι → ℝ) (hl : ∀ j, |l j| ≤ 1) {n : ℕ} {c : ℝ} (hc : 0 < c)
    (m1 m2 : Fin n → ℝ) :
    1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-2)
        ≤ 1 / ∑ i, (softmaxW l i) ^ 2 ∧
      rms (fun k => c * m1 k - c * m2 k) = c * rms (fun k => m1 k - m2 k) := by
  constructor
  · exact effectiveKeys_ge l hl
  · exact rms_diff_smul (le_of_lt hc) m1 m2

end CosineLinearSourceGain
