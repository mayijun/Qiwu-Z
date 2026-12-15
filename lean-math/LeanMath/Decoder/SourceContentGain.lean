import Mathlib

/-!
DEV §2.2.141：源内容增益的接口门禁。

C517 观测（合成属性任务，36 目标）：答词位上「有源 vs 无源」的 CE 效应为
0.115（color）/ 0.727（shape）nat，而「换被问属性 vs 换无关属性」的内容差分
只有 0.0115 nat；同组候选的先验间距为 1.088 nat。组内排序在 36/36 目标上
从不随源改变。

本文件把「为什么单纯加大接口增益不够、以及什么条件才够」形式化为可判定命题：

G1 `rankFlip_iff`：候选 a、b 的 logit 给 a 加 δ 后翻转 ⇔ δ > b − a。
G2 `noFlip_of_le_gap`：δ ≤ b − a 且 a ≤ b ⇒ 不翻转。
G3 `scale_preserves_order`：正数缩放同时作用于两候选 ⇒ 排序不变。
G4 `scale_preserves_normalized_gap`：正数缩放保持归一化后的两点差 ⇒ 组内
   相对几何与总体增益无关（LayerNorm ε=0 时输出是尺度不变方向）。
G5 `bias_gap_gain_invariant`：logits = w·h + b 时，输入侧增益只放大 w·h 项，
   偏置差 b_a − b_b 与增益无关 ⇒ 纯输入增益无法消除偏置/词频先验造成的 gap。
G6 `additive_flip_threshold`：在 logits 上加 α·Δ（Δ 为内容差分）时翻转 ⇔
   α > (b − a)/Δ ⇒ 门槛可直接由观测的 gap 与 Δ 算出。
G7 `uniform_pool_cancels` / `nonuniform_keeps_difference`：两点 c±dv 的等权
   汇聚恰为 c（内容差分被抹掉），非均匀权重才保留 (2w−1)·dv 的差分。

边界：仅有限维实数代数。不含 softmax 非线性、归一化的 ε、dropout、优化动力学
与训练可达性；不证明任何接口实现在训练后能达到 G6 的门槛，也不对具体头结构
（线性/MLP）作断言。G3/G4 只说明「整体增益不改排序」，不说明「改变 z 的方向
也不改」——后者正是接口需要动的自由度。
-/

namespace SourceContentGain

/-- G1：给候选 a 的 logit 加 δ 后超过 b，当且仅当 δ 超过原有间隔。 -/
theorem rankFlip_iff (a b δ : ℝ) : a + δ > b ↔ δ > b - a := by
  constructor <;> intro h <;> linarith

/-- G2：δ 不超过间隔（且 a 本就不占优）时不可能翻转。 -/
theorem noFlip_of_le_gap (a b δ : ℝ) (_hab : a ≤ b) (hδ : δ ≤ b - a) : a + δ ≤ b := by
  linarith

/-- G3：正数整体缩放不改变两候选的排序。 -/
theorem scale_preserves_order (a b s : ℝ) (hs : 0 < s) : (s * a < s * b ↔ a < b) := by
  constructor
  · intro h
    by_contra hle
    push Not at hle
    have hs' : s * b ≤ s * a := mul_le_mul_of_nonneg_left hle (le_of_lt hs)
    linarith
  · intro h
    exact mul_lt_mul_of_pos_left h hs

/-- G4：正数缩放保持归一化后的两点差（c 为归一化分母对应的尺度）。 -/
theorem scale_preserves_normalized_gap (a b c s : ℝ) (hs : 0 < s) (hc : c ≠ 0) :
    (s * a - s * b) / (s * c) = (a - b) / c := by
  have hs0 : s ≠ 0 := ne_of_gt hs
  field_simp [hs0, hc]

/-- G5：logits = w·h + b 时，输入侧增益 g 只作用于 w·h，偏置差保持不变。 -/
theorem bias_gap_gain_invariant (w ha hb ba bb g : ℝ) :
    (w * (g * ha) + ba) - (w * (g * hb) + bb)
      = g * (w * (ha - hb)) + (ba - bb) := by
  ring

/-- G6：加性内容项要翻转排序，增益必须严格超过 gap/Δ。 -/
theorem additive_flip_threshold (a b Δ α : ℝ) (hΔ : 0 < Δ) :
    a + α * Δ > b ↔ α > (b - a) / Δ := by
  constructor
  · intro h
    have h1 : b - a < α * Δ := by linarith
    exact (div_lt_iff₀ hΔ).mpr h1
  · intro h
    have h1 : b - a < α * Δ := (div_lt_iff₀ hΔ).mp h
    linarith

/-- G7a：两点 c±dv 的等权汇聚恰好抹掉差分。 -/
theorem uniform_pool_cancels (c dv : ℝ) : (c + dv) / 2 + (c - dv) / 2 = c := by
  ring

/-- G7b：非均匀权重 w 下，残差差分按 (2w−1) 保留。 -/
theorem nonuniform_keeps_difference (c dv w : ℝ) :
    w * (c + dv) + (1 - w) * (c - dv) = c + (2 * w - 1) * dv := by
  ring

/-- G7c：只有等权（w=1/2）才使差分项严格消失。 -/
theorem uniform_iff_cancels (w : ℝ) : 2 * w - 1 = 0 ↔ w = 1 / 2 := by
  constructor <;> intro h <;> linarith

end SourceContentGain
