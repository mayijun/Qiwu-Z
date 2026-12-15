import Mathlib

/-!
白化度量为什么把「共享」压掉、把「私有」放大：二轴标量版本。

模型：只取两条轴，共享轴 $e_s$ 上分量为 $s$、方差 $\sigma_s^2$；私有轴 $e_p$ 上分量为 $p$、
方差 $\sigma_p^2$。按 $\Sigma^{-1/2}$ 白化后两轴分别被除以 $\sigma_s,\sigma_p$，于是
- 共享/私有的**比值**由 $s/p$ 变成 $(s/\sigma_s)/(p/\sigma_p) = (s/p)(\sigma_p/\sigma_s)$；
- 若 $\sigma_p < \sigma_s$（共享结构在高方差方向），该比值**严格变小**，即白化削弱共享分量；
- 若 $\sigma_p > \sigma_s$（共享结构在低方差方向），比值**严格变大**，白化放大共享分量。

对应到实测（DEV (9g)(ii)）：`pooled43` 上白化把同模态词读出 .170/.134 抬到 .283/.308、
却把跨模态 `cone_text` .0649 压到 .0478 ⇒ 共享词结构落在**高**方差方向，白化正好削弱它。

边界：两轴、各向同性、方差已知、无估计噪声。真实是 $d=256$ 的谱，且 $\Sigma$ 由有限样本估计
（估计误差会把小特征值方向放大 —— 这正是为什么不能用白化读数反过来推因果）。本文件只给出
「比值随方差比单调」这一代数事实，不涉及跨模态对齐是否可行。
-/

namespace WhiteningMetric

/-- 白化后的共享/私有比值 = 原比值 × 方差比。 -/
theorem whitened_ratio_eq (s p σs σp : ℝ) (hs : σs ≠ 0) (hp : σp ≠ 0) :
    (s / σs) / (p / σp) = (s / p) * (σp / σs) := by
  field_simp

/-- 共享结构在**高**方差方向（`σp < σs`）时，白化严格削弱共享分量。 -/
theorem whitening_suppresses_shared (s p σs σp : ℝ)
    (hs : 0 < σs) (hp : 0 < σp) (hvar : σp < σs) (hs' : 0 < s) (hp' : 0 < p) :
    (s / σs) / (p / σp) < s / p := by
  rw [whitened_ratio_eq s p σs σp (ne_of_gt hs) (ne_of_gt hp)]
  have hratio : σp / σs < 1 := by
    rw [div_lt_one hs]
    exact hvar
  have hsp : 0 < s / p := div_pos hs' hp'
  calc (s / p) * (σp / σs) < (s / p) * 1 := by
        exact mul_lt_mul_of_pos_left hratio hsp
    _ = s / p := mul_one _

/-- 共享结构在**低**方差方向（`σs < σp`）时，白化反而放大共享分量。 -/
theorem whitening_amplifies_shared (s p σs σp : ℝ)
    (hs : 0 < σs) (hp : 0 < σp) (hvar : σs < σp) (hs' : 0 < s) (hp' : 0 < p) :
    s / p < (s / σs) / (p / σp) := by
  rw [whitened_ratio_eq s p σs σp (ne_of_gt hs) (ne_of_gt hp)]
  have hratio : 1 < σp / σs := by
    rw [one_lt_div hs]
    exact hvar
  have hsp : 0 < s / p := div_pos hs' hp'
  calc s / p = (s / p) * 1 := (mul_one _).symm
    _ < (s / p) * (σp / σs) := by
        exact mul_lt_mul_of_pos_left hratio hsp

/-- 推论：`σp = σs` 时白化是各向同性缩放，比值不变（无悔也无益）。 -/
theorem whitening_neutral (s p σ : ℝ) (hσ : 0 < σ) :
    (s / σ) / (p / σ) = s / p := by
  rw [whitened_ratio_eq s p σ σ (ne_of_gt hσ) (ne_of_gt hσ)]
  field_simp

end WhiteningMetric
