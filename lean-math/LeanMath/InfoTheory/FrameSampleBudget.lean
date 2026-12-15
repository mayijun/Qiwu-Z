import Mathlib

/-!
DEV §2.2.141 / v84：帧估计的样本预算核。

v68 的实测标度是
$$\lVert\hat R-R\rVert_F\approx c\,\kappa^{\alpha}\,\sigma\,\frac{d}{\sqrt n},$$
其中 $\sigma$ 是配对噪声、$d$ 是维数、$n$ 是配对数。残差本身 $\approx\sigma$，
**不随 $n$ 下降**（v68），所以"残差小"不能当作"帧估得准"；能审计的替代量是
把可观测的 $(\sigma,d,n)$ 代进上式，再看它是否落在误差预算 $\varepsilon$ 内。

本文件只证这条门限的代数核（不是标度律本身）：

* `err_scale_le_iff`：$c\sigma d/\sqrt n\le\varepsilon \iff n\ge(c\sigma d/\varepsilon)^2$
  （两侧非负且 $\varepsilon>0$）——所以"够不够样本"可以闭式判断；
* `err_scale_antitone`：$n$ 越大误差越小；
* `err_scale_mono_sigma`：$\sigma$ 越大误差越大。

边界：$c,\alpha,\kappa$ 的取值是实测 / 工程上界，不由本文件证明；本文件只保证
"给定这些量后，$n$ 的门限与误差预算是等价的"。它不覆盖重尾噪声、非正交真实
特征（v55）与谱形状带来的 $\kappa$ 变化（v74）。
-/

namespace FrameSampleBudget

/-- 误差预算的标度量 $c\sigma d/\sqrt n$。 -/
noncomputable def errScale (c σ d n : ℝ) : ℝ := c * σ * d / Real.sqrt n

/-- 闭式样本门限：误差在预算内 $\iff$ 配对数不少于 $(c\sigma d/\varepsilon)^2$。 -/
theorem err_scale_le_iff {c σ d n ε : ℝ} (hc : 0 ≤ c) (hσ : 0 ≤ σ)
    (hd : 0 ≤ d) (hn : 0 < n) (hε : 0 < ε) :
    errScale c σ d n ≤ ε ↔ (c * σ * d / ε) ^ 2 ≤ n := by
  have hnum : 0 ≤ c * σ * d := by positivity
  have hsq : 0 < Real.sqrt n := Real.sqrt_pos.mpr hn
  rw [errScale, div_le_iff₀ hsq]
  constructor
  · intro h
    have h1 : c * σ * d / ε ≤ Real.sqrt n := by
      rw [div_le_iff₀ hε]
      linarith
    have h2 : (c * σ * d / ε) ^ 2 ≤ n := by
      have := pow_le_pow_left₀ (div_nonneg hnum (le_of_lt hε)) h1 2
      rwa [Real.sq_sqrt (le_of_lt hn)] at this
    exact h2
  · intro h
    have hs : 0 ≤ Real.sqrt n := Real.sqrt_nonneg n
    have ha : 0 ≤ c * σ * d / ε := div_nonneg hnum (le_of_lt hε)
    have hs2 : (Real.sqrt n) ^ 2 = n := Real.sq_sqrt (le_of_lt hn)
    have h1 : c * σ * d / ε ≤ Real.sqrt n := by
      nlinarith [h, hs2, hs, ha,
        sq_nonneg (Real.sqrt n - c * σ * d / ε)]
    rw [div_le_iff₀ hε] at h1
    linarith

/-- 配对数越多，误差预算越小（反单调）。 -/
theorem err_scale_antitone {c σ d n n' : ℝ} (hc : 0 ≤ c) (hσ : 0 ≤ σ)
    (hd : 0 ≤ d) (hn : 0 < n) (hle : n ≤ n') :
    errScale c σ d n' ≤ errScale c σ d n := by
  have hn' : 0 < n' := lt_of_lt_of_le hn hle
  have hnum : 0 ≤ c * σ * d := by positivity
  have hs : Real.sqrt n ≤ Real.sqrt n' := Real.sqrt_le_sqrt hle
  have hs0 : 0 < Real.sqrt n := Real.sqrt_pos.mpr hn
  have hs1 : 0 < Real.sqrt n' := Real.sqrt_pos.mpr hn'
  rw [errScale, errScale, div_le_div_iff₀ hs1 hs0]
  nlinarith

/-- 噪声越大，误差预算越大（单调）。 -/
theorem err_scale_mono_sigma {c σ σ' d n : ℝ} (hc : 0 ≤ c) (hd : 0 ≤ d)
    (hσ : σ ≤ σ') (hn : 0 < n) :
    errScale c σ d n ≤ errScale c σ' d n := by
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.mpr hn
  have hle : 0 ≤ c * d := mul_nonneg hc hd
  rw [errScale, errScale, div_le_div_iff₀ hs hs]
  nlinarith [mul_nonneg hle (sub_nonneg.mpr hσ)]

/-- 常数越大，误差预算越大：$\kappa^\alpha\ge1$ 的谱放大就是取 $c'=c\kappa^\alpha$。 -/
theorem err_scale_mono_const {c c' σ d n : ℝ} (hc : c ≤ c') (hσ : 0 ≤ σ)
    (hd : 0 ≤ d) (hn : 0 < n) :
    errScale c σ d n ≤ errScale c' σ d n := by
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.mpr hn
  rw [errScale, errScale, div_le_div_iff₀ hs hs]
  nlinarith [mul_nonneg (mul_nonneg (sub_nonneg.mpr hc) hσ) hd]

end FrameSampleBudget
