import Mathlib

/-! # 语义对齐的度量纪律：微平均的先验膨胀与宏平均的先验免疫

对应 `math/dev.md` §2.2.91（C340 审计）。本文件只形式化**读数规则**，
不形式化任何对齐机制。

设评测流有 `K` 个类，类 `c` 的样本数 `n c`、其中判对数 `k c`，
`N = ∑ n`。定义

* 微平均 `micro = (∑ k c) / N`；
* 宏平均 `macro = (1/K) ∑ (k c / n c)`（各类内准确率的等权平均）；
* 类先验 `π c = n c / N`。

四条结论：

1. **L1 微平均是按先验加权的类内准确率**：`micro = ∑ π c · (k c / n c)`。
   因此微平均高不等于语义好，它只是把类内准确率按先验混合。
2. **L2 类内无信号 ⇒ 微平均恰为 1/K**：若所有类内准确率都等于 `1/K`，
   则 `micro = 1/K`，与先验 `π` 无关。
3. **L3 纯先验解的准确率是最大类占比**：若只在类 `c₀` 上全对、其余全错，
   则 `micro = π c₀`。这就是"17.3% 里有多少是类先验"的定量形式。
4. **L4 同组类内准确率下，微平均随先验改变、宏平均不变**（二类见证）。

边界：这些都是**给定判对数的有限算术**。它们不说明宏平均的无偏性
（类内样本很少时方差大）、不说明宏平均高就等于跨模态对齐、
也不排除"宏平均被少数高准确率小类抬高"的构造。C340 因此同时报告
类数、每类样本数与配对 bootstrap 区间，而不是只报一个数。
-/

namespace SemanticMetric

open Finset

variable {K : ℕ} [NeZero K]

/-- L1：微平均 = 按类先验加权的类内准确率之和。

`n c` 是类样本数，`k c` 是类内判对数；要求每个出现类 `n c ≠ 0`，
总和 `N = ∑ n` 非零（由 `hN` 给出）。 -/
theorem micro_eq_prior_weighted_macro
    (n k : Fin K → ℝ) (hN : (∑ c, n c) ≠ 0)
    (hpos : ∀ c, n c ≠ 0) :
    (∑ c, k c) / (∑ c, n c)
      = ∑ c, (n c / (∑ c', n c')) * (k c / n c) := by
  have hterm : ∀ c : Fin K,
      (n c / (∑ c', n c')) * (k c / n c) = k c / (∑ c', n c') := by
    intro c
    have := hpos c
    field_simp
  rw [Finset.sum_congr rfl fun c _ => hterm c, ← Finset.sum_div]

/-- L2：若每类准确率都是 `1/K`，则微平均恰为 `1/K`，与先验无关。 -/
theorem micro_eq_chance_of_uniform_macro
    (n k : Fin K → ℝ) (hN : (∑ c, n c) ≠ 0)
    (hpos : ∀ c, n c ≠ 0)
    (huniform : ∀ c, k c / n c = 1 / (K : ℝ)) :
    (∑ c, k c) / (∑ c, n c) = 1 / (K : ℝ) := by
  rw [micro_eq_prior_weighted_macro n k hN hpos]
  have hterm : ∀ c : Fin K, (n c / (∑ c', n c')) * (k c / n c)
      = (n c / (∑ c', n c')) * (1 / (K : ℝ)) := by
    intro c; rw [huniform c]
  rw [Finset.sum_congr rfl fun c _ => hterm c, ← Finset.sum_mul]
  have hpart : ∑ c : Fin K, (n c / (∑ c', n c')) = 1 := by
    rw [← Finset.sum_div]
    have : (∑ c', n c') ≠ 0 := hN
    field_simp
  rw [hpart, one_mul]

/-- L3：只在单类 `c₀` 上全对、其余全错时，微平均等于该类先验占比。

这里把"纯先验解"的逐类准确率直接写成 `1[c = c₀]`，于是微平均的
L1 分解只剩一项。 -/
theorem micro_eq_prior_of_prior_only
    (n : Fin K → ℝ) (c₀ : Fin K) (_hN : (∑ c, n c) ≠ 0) :
    (n c₀) / (∑ c, n c)
      = ∑ c : Fin K, (if c = c₀ then n c / (∑ c', n c') else 0) := by
  rw [Finset.sum_ite_eq' Finset.univ c₀ (fun c => n c / (∑ c', n c'))]
  simp

/-- L4：同一组类内准确率 `a = (1, 0)` 下，把先验从 `(1,1)` 换成 `(9,1)`，
微平均从 `1/2` 变为 `9/10`，而宏平均恒为 `1/2`。

这是"微平均含先验、宏平均不含先验"的最小见证：两组读数用**同一组**
类内准确率，只有类占比不同。 -/
theorem micro_prior_dependent_macro_not :
    (∑ c : Fin 2, (![(1 : ℝ), 1] : Fin 2 → ℝ) c * (![(1 : ℝ), 0] : Fin 2 → ℝ) c)
        / (∑ c : Fin 2, (![(1 : ℝ), 1] : Fin 2 → ℝ) c) = 1 / 2
    ∧ (∑ c : Fin 2, (![(9 : ℝ), 1] : Fin 2 → ℝ) c * (![(1 : ℝ), 0] : Fin 2 → ℝ) c)
        / (∑ c : Fin 2, (![(9 : ℝ), 1] : Fin 2 → ℝ) c) = 9 / 10
    ∧ (1 / 2 : ℝ) * ((![(1 : ℝ), 0] : Fin 2 → ℝ) 0 + (![(1 : ℝ), 0] : Fin 2 → ℝ) 1)
        = 1 / 2 := by
  refine ⟨?_, ?_, ?_⟩ <;> norm_num [Fin.sum_univ_two]

end SemanticMetric
