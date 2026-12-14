import Mathlib
import LeanMath.Encoder.CenteredTokenReadout

/-!
# DEV §2.2.121：reader 带宽/接口的差模抵消与 top-k 锐化 witness

本文件只证明有限代数核心：两个 source 的均匀消息会精确抵消零和差模，而
top-1 消息保留该差模。它说明“近均匀注意力等于均值汇聚”不是实现细节，而是
均匀权重的代数后果；因此 top-k / 低温可以改变消息的差模含量。

不证明：top-k 一定提升检索/语义、硬选择的优化稳定性、注意力熵与秩的因果
关系、输出矩阵的秩上界（DEV 中作为线性代数事实陈述）、或任何训练收益。
-/

namespace ReaderTopK

open CenteredTokenReadout

variable {d : ℕ}

/-- 两个 source：`c + dv` 与 `c - dv`。 -/
def twoSources (c dv : Fin d → ℝ) : Fin 2 → Fin d → ℝ :=
  fun j => if j = 0 then c + dv else c - dv

/-- 均匀消息 = 共同项 `c`；零和差模 `dv` 精确抵消（逐维）。 -/
theorem uniform_two_sources (c dv : Fin d → ℝ) :
    meanOf (twoSources c dv) = c := by
  funext i
  simp [meanOf, twoSources, Fin.sum_univ_two]

/-- top-1 只选第 0 个 source：消息 = `c + dv`。 -/
theorem top1_two_sources (c dv : Fin d → ℝ) :
    twoSources c dv 0 = c + dv := by
  simp [twoSources]

/-- 均匀消息与 top-1 消息之差正好是 `dv`。 -/
theorem top1_minus_uniform (c dv : Fin d → ℝ) :
    twoSources c dv 0 - meanOf (twoSources c dv) = dv := by
  rw [top1_two_sources, uniform_two_sources]
  abel

/-- 非零差模在 top-1 消息中保留；在均匀消息中不可见。 -/
theorem nonzero_difference_witness (c dv : Fin d → ℝ) (h : dv ≠ 0) :
    twoSources c dv 0 - c ≠ 0 := by
  rw [top1_two_sources]
  intro hzero
  apply h
  have hc : c + dv = c := by simpa using hzero
  exact add_left_cancel (show c + dv = c + 0 by simpa using hc)

/-- 两 logits `+x` / `-x` 的 softmax 权重比：`exp(2x/T)`。 -/
noncomputable def twoPointWeightRatio (x T : ℝ) : ℝ :=
  Real.exp (2 * x / T)

/-- 温度越低（T1 ≤ T2），两点 softmax 的权重比越大；这是“锐化”的标量核心。
    不证明多头/全序列 softmax 的熵单调性、训练稳定性或收益。 -/
theorem twoPointWeightRatio_mono_temp (x T1 T2 : ℝ)
    (hx : 0 ≤ x) (hT1 : 0 < T1) (h12 : T1 ≤ T2) :
    twoPointWeightRatio x T2 ≤ twoPointWeightRatio x T1 := by
  unfold twoPointWeightRatio
  apply Real.exp_le_exp.mpr
  have hT2 : 0 < T2 := lt_of_lt_of_le hT1 h12
  have hdiv : 2 * x / T2 ≤ 2 * x / T1 := by
    exact div_le_div_of_nonneg_left (by positivity) hT1 h12
  simpa [mul_comm] using hdiv

end ReaderTopK
