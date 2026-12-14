import Mathlib
import LeanMath.Encoder.DiscriminativeCloze
import LeanMath.Encoder.ReadoutLogitPath

/-! # 共享 logits 的词袋下限：位置无关读出为什么不能做逐位置身份

对应 `math/dev.md` §2.2.99。C344 的 CPU 预检给出：位置无关的加性读出
\(u_k\) 把 caption CE 降了 0.17–0.23 nat，但 own−shuffled 只有 0.0018–0.0025 nat。
C343 的稠密教师却能产生 0.21–0.29 nat 的 own−shuffled 差（学生 logits 逐位置不同，
代价是 token PR/d .133→.0047）。本文件把两者的差别固定为一条代数边界：

1. **共享 logits 词袋下限（K=2 直接版）**：两个位置共享同一组 logits、gold 各取
   一个候选时，总 CE \(=2\log(e^{u_0}+e^{u_1})-(u_0+u_1)\ge 2\log 2\)，等号仅当
   \(u_0=u_1\)。位置无关读出无法把两个不同词位置同时压对。
2. **一般 K 版**：N 个位置共享 logits 且 gold 恰好覆盖全部 K 个候选各一次时，
   总 CE \(\ge K\log K\)（由 `DiscriminativeCloze.uniform_ce_ge_log_card` 放大得到）。
3. **查询条件化见证**：位置相关 logits \((R,0)\) 与 \((0,R)\) 的总 CE
   \(=2\log(1+e^{-R})<2\log 2\)，且 \(R\to\infty\) 时趋 0。

不验证：查询条件化在真实数据/优化下有效、sampled-softmax 的近似误差、泛化、
语义 grounding；也不证明共享 logits 在**不平衡**词袋上没有收益（§2.2.95 的预检
正是靠边际词频拿到 0.17–0.23 nat）。
-/

namespace BagFloorReadout

open scoped BigOperators

/-- **共享 logits 的 K=2 词袋下限**：两个位置共享 `u : Fin 2 → ℝ`、gold 分别为
0 和 1 时，总交叉熵不小于 `2 log 2`；等号当且仅当 `u 0 = u 1`（本文件只证不等式）。 -/
theorem two_position_shared_floor (u : Fin 2 → ℝ) :
    2 * Real.log 2 ≤
      2 * Real.log (Real.exp (u 0) + Real.exp (u 1)) - (u 0 + u 1) := by
  have hsum : (0 : ℝ) < Real.exp (u 0) + Real.exp (u 1) := by positivity
  have hkey : 4 * Real.exp (u 0) * Real.exp (u 1) ≤
      (Real.exp (u 0) + Real.exp (u 1)) ^ 2 := by
    nlinarith [sq_nonneg (Real.exp (u 0) - Real.exp (u 1))]
  have hlog := Real.log_le_log
    (by positivity : (0 : ℝ) < 4 * Real.exp (u 0) * Real.exp (u 1)) hkey
  have hlog_lhs : Real.log (4 * Real.exp (u 0) * Real.exp (u 1)) =
      Real.log 4 + u 0 + u 1 := by
    rw [show (4 : ℝ) * Real.exp (u 0) * Real.exp (u 1) =
          4 * (Real.exp (u 0) * Real.exp (u 1)) by ring,
        Real.log_mul (by norm_num) (by positivity),
        Real.log_mul (by norm_num) (by positivity),
        Real.log_exp, Real.log_exp]
    ring
  have hlog_rhs : Real.log ((Real.exp (u 0) + Real.exp (u 1)) ^ 2) =
      2 * Real.log (Real.exp (u 0) + Real.exp (u 1)) := by
    rw [Real.log_pow]
    norm_num
  rw [hlog_lhs, hlog_rhs] at hlog
  have h4 : Real.log 4 = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
    norm_num
  rw [h4] at hlog
  linarith

/-- **一般 K 的共享 logits 词袋下限**：若 `p` 是候选集上的概率分布，且 N=K 个位置
的 gold 恰好覆盖每个候选一次，则总 CE `∑_k -log p_k ≥ K log K`。
这是 `DiscriminativeCloze.uniform_ce_ge_log_card` 乘以 `K` 的直接推论。 -/
theorem shared_logits_bag_floor {K : Type*} [Fintype K] [Nonempty K] [DecidableEq K]
    (p : K → ℝ) (hpos : ∀ k, 0 < p k) (hsum : ∑ k, p k = 1) :
    (Fintype.card K : ℝ) * Real.log (Fintype.card K : ℝ) ≤
      ∑ k, -Real.log (p k) := by
  have h := DiscriminativeCloze.uniform_ce_ge_log_card p hsum hpos
  have hcard : (0 : ℝ) < (Fintype.card K : ℝ) := by
    exact_mod_cast Fintype.card_pos
  have hmul : (Fintype.card K : ℝ) * Real.log (Fintype.card K : ℝ) ≤
      (Fintype.card K : ℝ) *
        (-((1 / (Fintype.card K : ℝ)) * ∑ k, Real.log (p k))) :=
    mul_le_mul_of_nonneg_left h hcard.le
  have hne : (Fintype.card K : ℝ) ≠ 0 := hcard.ne'
  have hsimp : (Fintype.card K : ℝ) *
      (-((1 / (Fintype.card K : ℝ)) * ∑ k, Real.log (p k))) =
        ∑ k, -Real.log (p k) := by
    rw [Finset.sum_neg_distrib]
    field_simp
  linarith [hmul, hsimp.le, hsimp.ge]

/-- **查询条件化见证**：位置 1 用 `(R,0)`、位置 2 用 `(0,R)`，总 CE
`=2 log(1+e^{-R}) < 2 log 2`，因此逐位置 logits 可以突破共享 logits 的词袋下限。 -/
theorem position_dependent_witness (R : ℝ) (hR : 0 < R) :
    2 * Real.log (1 + Real.exp (-R)) < 2 * Real.log 2 := by
  have h := ReadoutLogitPath.additive_readout_ce_lt_log_two R hR
  linarith

end BagFloorReadout
