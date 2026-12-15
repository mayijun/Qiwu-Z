import Mathlib

/-!
# §2.2.157 pooled Z 的锥几何：均值把余弦动态范围压掉多少（Lean C1–C5）

对应 `math/dev.md` §2.2.157。

设 pooled 向量 \(z_i = a\,e + r_i\)：\(e\) 为单位"共同模式"方向，\(r_i \perp e\) 为逐样本
残差，\(\|r_i\|=\sigma\)，且 \(\langle r_i, r_j\rangle = c\,\sigma^2\)（\(c\) 是配对/非配对的
相关度）。则余弦相似度**精确**等于

\[
\cos(z_i, z_j) = \frac{a^2 + c\,\sigma^2}{a^2 + \sigma^2}
=: \mathrm{cosOf}(a,\sigma,c).
\]

本文件把这件代数事实形式化，并给出三条直接推论：

- **C1**：零均值（\(a=0\)）时余弦退化为纯相关 \(c\)；
- **C2**：余弦的**动态范围**（\(c=1\) 与 \(c=-1\) 之差）为 \(2\sigma^2/(a^2+\sigma^2)\)；
- **C3**：该范围随共同模式 \(a\) **严格单调收缩**（\(a\) 越大、判别信号越小）；
  且不超过 \(2(\sigma/a)^2\)。
- **C4**：\(a=0\) 时范围取满 \(2\)（余弦可到 \(-1\)），即"去均值"恢复了全部动态范围。
- **C5**：范围是 \(c\) 的线性函数（斜率 \(\sigma^2/(a^2+\sigma^2)\)），所以均值不只压缩总量，
  也压缩每单位内容相关度的余弦回报。

**边界（本文件不证）**：向量层面的 Gram–Schmidt 分解（"\(r_i \perp e\)、等范数"是建模假设，
不是定理）；非线性、非等范数、多共同模式；检索 top-1 与余弦范围的定量关系
（范围小于批内噪声时排序失效，是经验事实）。本文件只证代数核心。
-/

namespace LeanMath.PooledCone

/-- 锥模型下的余弦：`z_i = a•e + r_i`，`⟨r_i,r_j⟩ = c σ²`，`e ⟂ r`，`‖r_i‖ = σ`。 -/
noncomputable def cosOf (a sigma c : ℝ) : ℝ :=
  (a ^ 2 + c * sigma ^ 2) / (a ^ 2 + sigma ^ 2)

/-- C1：零均值时余弦退化为纯相关 `c`（去均值恢复内容度量）。 -/
theorem cosOf_zero_mean (sigma c : ℝ) (h : sigma ≠ 0) :
    cosOf 0 sigma c = c := by
  simp only [cosOf]
  field_simp [h]
  ring

/-- C5：余弦对内容相关度 `c` 是线性函数，斜率 `σ²/(a²+σ²)`。 -/
theorem cosOf_affine_in_c (a sigma c : ℝ) :
    cosOf a sigma c = a ^ 2 / (a ^ 2 + sigma ^ 2)
      + c * (sigma ^ 2 / (a ^ 2 + sigma ^ 2)) := by
  simp only [cosOf]
  ring_nf

/-- C5（推论）：斜率非负，故余弦随 `c` 单调不减。 -/
theorem cosOf_mono_in_c (a sigma : ℝ) (c₁ c₂ : ℝ) (h : c₁ ≤ c₂) :
    cosOf a sigma c₁ ≤ cosOf a sigma c₂ := by
  have hden : 0 ≤ a ^ 2 + sigma ^ 2 := by positivity
  simp only [cosOf]
  apply div_le_div_of_nonneg_right _ hden
  nlinarith [sq_nonneg sigma, sq_nonneg a]

/-- C2：余弦动态范围（`c=1` 与 `c=-1` 之差）为 `2σ²/(a²+σ²)`。 -/
theorem cosOf_range (a sigma : ℝ) (h : a ^ 2 + sigma ^ 2 ≠ 0) :
    cosOf a sigma 1 - cosOf a sigma (-1)
      = 2 * sigma ^ 2 / (a ^ 2 + sigma ^ 2) := by
  simp only [cosOf]
  field_simp [h]
  ring

/-- C3：动态范围随共同模式 `a` 严格单调收缩（`0 < a₁ ≤ a₂`）。 -/
theorem range_antitone_in_mean (a₁ a₂ sigma : ℝ) (ha : 0 < a₁) (hle : a₁ ≤ a₂)
    (hs : 0 < sigma) :
    2 * sigma ^ 2 / (a₂ ^ 2 + sigma ^ 2) ≤ 2 * sigma ^ 2 / (a₁ ^ 2 + sigma ^ 2) := by
  have hpos1 : 0 < a₁ ^ 2 + sigma ^ 2 := by positivity
  have hpos2 : 0 < a₂ ^ 2 + sigma ^ 2 := by positivity
  have hsq : a₁ ^ 2 ≤ a₂ ^ 2 := by nlinarith
  have hnum : 0 < 2 * sigma ^ 2 := by positivity
  apply div_le_div_of_nonneg_left (le_of_lt hnum) hpos1
  linarith

/-- C3（推论）：动态范围不超过 `2(σ/a)²`。 -/
theorem range_le_two_ratio_sq (a sigma : ℝ) (ha : 0 < a) :
    2 * sigma ^ 2 / (a ^ 2 + sigma ^ 2) ≤ 2 * (sigma / a) ^ 2 := by
  have hden : 0 < a ^ 2 * (a ^ 2 + sigma ^ 2) := by positivity
  have hkey : 2 * sigma ^ 2 / (a ^ 2 + sigma ^ 2) - 2 * (sigma / a) ^ 2
      = -(2 * sigma ^ 4) / (a ^ 2 * (a ^ 2 + sigma ^ 2)) := by
    field_simp
    ring
  have hle : -(2 * sigma ^ 4) / (a ^ 2 * (a ^ 2 + sigma ^ 2)) ≤ 0 := by
    apply div_nonpos_of_nonpos_of_nonneg
    · nlinarith [sq_nonneg sigma, sq_nonneg (sigma ^ 2)]
    · positivity
  linarith

/-- C4：`a = 0` 时动态范围取满 `2`（余弦可达 `-1`）。 -/
theorem range_at_zero_mean (sigma : ℝ) (hs : 0 < sigma) :
    2 * sigma ^ 2 / (0 ^ 2 + sigma ^ 2) = 2 := by
  have h : sigma ^ 2 ≠ 0 := by positivity
  field_simp
  ring

/-- C6：读出被归一化到固定范数（`a² + σ² = d`）时，余弦动态范围只由**去均值能量占比**
`σ²/d` 决定：`2σ²/(a²+σ²) = 2 − 2a²/d`。 -/
theorem range_fixed_norm (a sigma d : ℝ) (h : a ^ 2 + sigma ^ 2 = d) (hd : d ≠ 0) :
    2 * sigma ^ 2 / (a ^ 2 + sigma ^ 2) = 2 - 2 * a ^ 2 / d := by
  rw [h]
  field_simp
  linarith

/-- C6（推论）：固定范数下，动态范围随去均值能量 `σ²` 单调不减、且与共同模式的
分布方式无关；`σ = 0` 时范围为 0（读出塌成单一方向）。 -/
theorem range_fixed_norm_mono (a₁ a₂ sigma₁ sigma₂ d : ℝ)
    (h₁ : a₁ ^ 2 + sigma₁ ^ 2 = d) (h₂ : a₂ ^ 2 + sigma₂ ^ 2 = d)
    (hd : 0 < d) (hs : sigma₁ ^ 2 ≤ sigma₂ ^ 2) :
    2 * sigma₁ ^ 2 / (a₁ ^ 2 + sigma₁ ^ 2) ≤ 2 * sigma₂ ^ 2 / (a₂ ^ 2 + sigma₂ ^ 2) := by
  rw [h₁, h₂]
  gcongr <;> linarith

/-- C6（边界情形）：去均值能量为零时余弦动态范围为 0。 -/
theorem range_fixed_norm_zero (a d : ℝ) (_h : a ^ 2 + 0 = d) (_hd : 0 < d) :
    2 * (0 : ℝ) ^ 2 / (a ^ 2 + 0) = 0 := by
  simp

end LeanMath.PooledCone
