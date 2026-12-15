import Mathlib

/-!
DEV §2.2.124.4 / v80：组级掩码决策的代价核。

v43 的"κ 规则"只依赖一个两行模型：对单个决策单元（一个 kv 组，在全部层上
同时掩 / 不掩），记故障先验 `π`、检测器漏检率 `p_fn`、误报率 `p_fp`、泄漏
`leak`、掩码成本 `cost`，则

* 不掩：`u = π·leak`；
* 掩：`m = cost·(π(1−p_fn) + (1−π)p_fp) + π·p_fn·leak`
  （检测到故障或误报才支付成本；漏检仍然泄漏）。

`gap_eq` 给出差值恒等式，`mask_iff` 把它化成闭式阈值
`κ = 1 + (1−π)p_fp / (π(1−p_fn))`：**掩码严格更好 ⟺ κ·cost < leak**。
三条单调性把"故障更常见更容易掩、检测器更差更难掩"写成不等式；
`endpoint_dominance` 给出端点支配——`G` 个同质单元里只掩 `k` 个时总误差
`E(k) = G·u + k(m−u)` 是仿射函数，最小值必在 `k=0` 或 `k=G`，所以"部分
掩码"永远不是最优（v43 的中间点与端点连线偏差 ≤0.028 正是这条线性模型的
实测残差）。

边界：这是**加性代价的线性化**，不覆盖 v25 的深度超线性泄漏、检测器 ROC
的统计置信、异质单元的实测 leak/cost 误差，也不构成任何训练收益或默认
接线依据；生产决策器只按本模型给结论，并对其未标定输入 fail-closed。
-/

namespace MaskCost

/-- 不掩码的期望误差：故障未被拦截。 -/
def errUnmasked (π leak : ℝ) : ℝ := π * leak

/-- 掩码的期望误差：检测到故障或误报时支付成本，漏检仍泄漏。 -/
def errMasked (π pfn pfp cost leak : ℝ) : ℝ :=
  cost * (π * (1 - pfn) + (1 - π) * pfp) + π * pfn * leak

/-- 决策阈值 κ（v43）：`leak > κ·cost` 才掩。 -/
noncomputable def kappa (π pfn pfp : ℝ) : ℝ := 1 + (1 - π) * pfp / (π * (1 - pfn))

/-- 差值恒等式：`u − m = π(1−p_fn)·leak − cost·(π(1−p_fn) + (1−π)p_fp)`。 -/
theorem gap_eq (π pfn pfp cost leak : ℝ) :
    errUnmasked π leak - errMasked π pfn pfp cost leak =
      π * (1 - pfn) * leak - cost * (π * (1 - pfn) + (1 - π) * pfp) := by
  unfold errUnmasked errMasked
  ring

/-- κ 的等价分式形式：`κ·cost = cost·(π(1−p_fn)+(1−π)p_fp) / (π(1−p_fn))`。 -/
theorem kappa_mul_eq {π pfn pfp cost : ℝ} (hπ : 0 < π) (hfn : 0 < 1 - pfn) :
    kappa π pfn pfp * cost
      = cost * (π * (1 - pfn) + (1 - π) * pfp) / (π * (1 - pfn)) := by
  have hden : π * (1 - pfn) ≠ 0 := ne_of_gt (mul_pos hπ hfn)
  unfold kappa
  field_simp [hden]

/-- 掩码严格优于不掩码 ⟺ `κ·cost < leak`（v43 的 κ 规则）。 -/
theorem mask_iff {π pfn pfp cost leak : ℝ} (hπ : 0 < π) (hfn : 0 < 1 - pfn) :
    errMasked π pfn pfp cost leak < errUnmasked π leak ↔
      kappa π pfn pfp * cost < leak := by
  have hden : 0 < π * (1 - pfn) := mul_pos hπ hfn
  rw [← sub_pos, gap_eq, kappa_mul_eq hπ hfn, div_lt_iff₀ hden]
  constructor <;> intro h <;> nlinarith [h]

/-- κ 对故障先验 `π` 递减：故障更常见时更容易掩。 -/
theorem kappa_mono_pi {π π' pfn pfp : ℝ} (hπ : 0 < π') (hle : π' ≤ π)
    (hfn : pfn < 1) (hfp : 0 ≤ pfp) :
    kappa π pfn pfp ≤ kappa π' pfn pfp := by
  have hden : 0 < 1 - pfn := by linarith
  have hπ0 : 0 < π := lt_of_lt_of_le hπ hle
  have hstep : (1 - π) * pfp / (π * (1 - pfn))
      ≤ (1 - π') * pfp / (π' * (1 - pfn)) := by
    rw [div_le_div_iff₀ (by positivity : (0 : ℝ) < π * (1 - pfn))
      (by positivity : (0 : ℝ) < π' * (1 - pfn))]
    nlinarith [mul_nonneg hfp (mul_nonneg (le_of_lt hden) (sub_nonneg.mpr hle)),
      mul_nonneg (mul_nonneg hfp (le_of_lt hden)) (le_of_lt hπ0)]
  unfold kappa
  linarith

/-- κ 对误报率 `p_fp` 递增：误报越贵越难掩。 -/
theorem kappa_mono_pfp {π pfn pfp pfp' : ℝ} (hπ : 0 < π) (hπ1 : π ≤ 1)
    (hfn : pfn < 1) (hle : pfp ≤ pfp') :
    kappa π pfn pfp ≤ kappa π pfn pfp' := by
  have hden : 0 < π * (1 - pfn) := mul_pos hπ (by linarith)
  have hnon : 0 ≤ 1 - π := by linarith
  have hstep : (1 - π) * pfp / (π * (1 - pfn))
      ≤ (1 - π) * pfp' / (π * (1 - pfn)) := by
    apply div_le_div_of_nonneg_right _ (le_of_lt hden)
    exact mul_le_mul_of_nonneg_left hle hnon
  unfold kappa
  linarith

/-- κ 对漏检率 `p_fn` 递增：检测器越漏，掩码越不值得。 -/
theorem kappa_mono_pfn {π pfn pfn' pfp : ℝ} (hπ : 0 < π) (hπ1 : π ≤ 1)
    (_h0 : 0 ≤ pfn) (hle : pfn ≤ pfn') (hfn' : pfn' < 1) (hfp : 0 ≤ pfp) :
    kappa π pfn pfp ≤ kappa π pfn' pfp := by
  have h1 : 0 < 1 - pfn := by linarith
  have h2 : 0 < 1 - pfn' := by linarith
  have hnon : 0 ≤ 1 - π := by linarith
  have hstep : (1 - π) * pfp / (π * (1 - pfn))
      ≤ (1 - π) * pfp / (π * (1 - pfn')) := by
    rw [div_le_div_iff₀ (by positivity : (0 : ℝ) < π * (1 - pfn))
      (by positivity : (0 : ℝ) < π * (1 - pfn'))]
    nlinarith [mul_nonneg (mul_nonneg hnon hfp) (sub_nonneg.mpr hle),
      mul_nonneg (mul_nonneg hnon hfp) (le_of_lt h1), mul_nonneg (mul_nonneg hnon hfp) (le_of_lt h2)]
  unfold kappa
  linarith

/-- 仿射函数在区间上的最小值必在端点。 -/
theorem affine_endpoint_min {a b G k : ℝ} (_hG : 0 ≤ G) (hk0 : 0 ≤ k) (hkG : k ≤ G) :
    min a (a + b * G) ≤ a + b * k := by
  by_cases hb : 0 ≤ b
  · exact le_trans (min_le_left a (a + b * G)) (by nlinarith)
  · have hb' : b < 0 := lt_of_not_ge hb
    exact le_trans (min_le_right a (a + b * G)) (by nlinarith)

/-- 端点支配：`G` 个同质单元只掩 `k` 个时，最小值在 `k=0` 或 `k=G`。 -/
theorem endpoint_dominance {u m G k : ℝ} (_hG : 0 ≤ G) (hk0 : 0 ≤ k) (hkG : k ≤ G) :
    min (G * u) (G * m) ≤ k * m + (G - k) * u := by
  by_cases hmu : u ≤ m
  · have hle : G * u ≤ k * m + (G - k) * u := by
      nlinarith [mul_nonneg (sub_nonneg.mpr hmu) hk0]
    exact le_trans (min_le_left (G * u) (G * m)) hle
  · have hmu' : m ≤ u := le_of_not_ge hmu
    have hle : G * m ≤ k * m + (G - k) * u := by nlinarith
    exact le_trans (min_le_right (G * u) (G * m)) hle

end MaskCost
