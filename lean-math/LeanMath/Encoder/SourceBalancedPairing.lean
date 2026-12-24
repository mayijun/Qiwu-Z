import Mathlib
import LeanMath.Encoder.ColorCounterfactualSource

/-! # 源平衡配对训练分布（SBPT）核心不等式（§2.2.304）

本文件只证明有限实数/两目标词层面的代数事实：

1. 对同一 query 下两个不同目标词，若某个与 source 无关的分布给它们的概率为正
   且和为 `≤ 1`，则两目标位置 CE 的算术平均 `≥ log 2`（复用 S26a）。
2. 配对 CE 严格低于 `log 2` 时，两个源各自正确目标的概率和必 `> 1`，因此这两个
   预测不可能来自同一个与 source 无关的 query 条件分布（充分证书，非语义正确性）。
3. 两候选二分类上用加性 token 先验 logits `b₁,b₂` 预测时，无源配对 CE 可写成
   `log (exp d + exp (-d))`（`d=(b₁-b₂)/2`），它 `≥ log 2`，且等号当且仅当
   `b₁=b₂`：源无关的先验偏移不能把配对损失压到 `log 2` 以下，偏斜只会更差。
4. 源相关见证：每个源以概率 1 预测自己的正确目标时，配对 CE 为 0 < log 2。

不证明：真实训练集中的 query 相同/图像不同/标注正确、模型能在有限步学到源条件化、
SGD 收敛、B=1 方差/稳定性、反塌缩、语义对齐、泛化或 GPU 收益。
-/

namespace SourceBalancedPairing

noncomputable section

/-- 同一 token 位置两个目标词 CE 的算术平均（自然对数，复用 §3.19.8.21 S26 定义）。 -/
abbrev pairAvgCE := ColorCounterfactualSource.pairAvgCE

/-- 无源共同 query 分布的两个不同目标词概率和 ≤ 1 时，配对平均 CE ≥ log 2。 -/
theorem pair_avg_ce_ge_log_two {p q : ℝ}
    (hp : 0 < p) (hq : 0 < q) (hsum : p + q ≤ 1) :
    Real.log 2 ≤ pairAvgCE p q :=
  ColorCounterfactualSource.pair_avg_ce_ge_log_two hp hq hsum

/-- **SBPT-T1（源使用证书）**：若配对平均 CE < log 2，则两源正确目标概率和必 > 1；
同一与 source 无关的 query 条件分布在两个不同目标上的概率和不可能 > 1，
故此时预测必然依赖 source。仅是有限概率证书，不证明语义正确或泛化。 -/
theorem pair_avg_ce_lt_log_two_imp_one_lt_sum {p q : ℝ}
    (hp : 0 < p) (hq : 0 < q) (hce : pairAvgCE p q < Real.log 2) :
    1 < p + q := by
  by_contra h
  have hsum : p + q ≤ 1 := le_of_not_gt h
  have hge := pair_avg_ce_ge_log_two hp hq hsum
  linarith

/-- **SBPT-T2**：达到源无关 `log 2` 下界当且仅当两目标等概率且全部词表质量都在
这两个目标上（`p=q=1/2`）；任何偏向某一 token 的分布都会严格增大配对 CE。 -/
theorem pair_avg_ce_eq_log_two_iff {p q : ℝ}
    (hp : 0 < p) (hq : 0 < q) (hsum : p + q ≤ 1) :
    pairAvgCE p q = Real.log 2 ↔ p = 1 / 2 ∧ q = 1 / 2 := by
  constructor
  · intro hce
    have h4 : 4 * p * q ≤ 1 := by
      nlinarith [sq_nonneg (p - q),
        mul_nonneg (add_nonneg hp.le hq.le) (sub_nonneg.mpr hsum)]
    have h4pos : 0 < 4 * p * q := by positivity
    have h4eq : 4 * p * q = 1 := by
      by_contra hne
      have hlt : 4 * p * q < 1 := lt_of_le_of_ne h4 hne
      have hloglt := Real.log_lt_log h4pos hlt
      have hlog_expand : Real.log (4 * p * q)
          = Real.log 4 + Real.log p + Real.log q := by
        rw [Real.log_mul (by positivity : (4 * p : ℝ) ≠ 0) (ne_of_gt hq),
          Real.log_mul (by norm_num : (4 : ℝ) ≠ 0) (ne_of_gt hp)]
      have hlog4 : Real.log 4 = 2 * Real.log 2 := by
        rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
        norm_num
      rw [hlog_expand, Real.log_one, hlog4] at hloglt
      unfold pairAvgCE ColorCounterfactualSource.pairAvgCE at hce
      linarith
    have hpsq_ge : 1 ≤ (p + q) ^ 2 := by
      nlinarith [sq_nonneg (p - q)]
    have hpsq_le : (p + q) ^ 2 ≤ 1 := by
      have hsum_pos : 0 < p + q := add_pos hp hq
      have hmul : 0 ≤ (p + q) * (1 - (p + q)) :=
        mul_nonneg hsum_pos.le (sub_nonneg.mpr hsum)
      nlinarith
    have hpsq : (p + q) ^ 2 = 1 := le_antisymm hpsq_le hpsq_ge
    have hsum_eq : p + q = 1 := by
      have hpos : 0 < p + q := add_pos hp hq
      have hprod : (p + q - 1) * (p + q + 1) = 0 := by nlinarith
      have hplus : p + q + 1 ≠ 0 := by linarith
      have hzero : p + q - 1 = 0 := by
        rcases mul_eq_zero.mp hprod with h | h
        · exact h
        · exfalso; exact hplus h
      linarith
    have hdiff_sq : (p - q) ^ 2 = 0 := by nlinarith
    have hdiff : p - q = 0 := sq_eq_zero_iff.mp hdiff_sq
    constructor <;> linarith
  · rintro ⟨hp', hq'⟩
    subst p
    subst q
    have hlog : Real.log (1 / 2 : ℝ) = -Real.log 2 := by
      rw [one_div, Real.log_inv]
    unfold pairAvgCE ColorCounterfactualSource.pairAvgCE
    rw [hlog]
    ring

/-- 两候选二分类上，加性 token 先验 logits `b₁,b₂` 的无源配对平均 CE。 -/
def twoClassPriorAvgCE (b₁ b₂ : ℝ) : ℝ :=
  Real.log (Real.exp b₁ + Real.exp b₂) - (b₁ + b₂) / 2

lemma exp_add_exp_neg_sub_two_eq_sq (d : ℝ) :
    Real.exp d + Real.exp (-d) - 2
      = (Real.exp (d / 2) - Real.exp (-d / 2)) ^ 2 := by
  have hprod : Real.exp (d / 2) * Real.exp (-d / 2) = 1 := by
    rw [← Real.exp_add]
    ring_nf
    rw [Real.exp_zero]
  have hd : Real.exp d = Real.exp (d / 2) * Real.exp (d / 2) := by
    rw [← Real.exp_add]
    congr 1
    ring
  have hnd : Real.exp (-d) = Real.exp (-d / 2) * Real.exp (-d / 2) := by
    rw [← Real.exp_add]
    congr 1
    ring
  rw [hd, hnd, sub_sq]
  have h2ab : 2 * Real.exp (d / 2) * Real.exp (-d / 2) = 2 := by
    calc
      2 * Real.exp (d / 2) * Real.exp (-d / 2)
          = 2 * (Real.exp (d / 2) * Real.exp (-d / 2)) := by ring
      _ = 2 := by rw [hprod]; norm_num
  rw [h2ab]
  ring

lemma exp_add_exp_neg_ge_two (d : ℝ) : 2 ≤ Real.exp d + Real.exp (-d) := by
  have hsq := sq_nonneg (Real.exp (d / 2) - Real.exp (-d / 2))
  have h := exp_add_exp_neg_sub_two_eq_sq d
  linarith

lemma twoClassPriorAvgCE_eq_log_exp_sum (b₁ b₂ : ℝ) :
    twoClassPriorAvgCE b₁ b₂ =
      Real.log (Real.exp ((b₁ - b₂) / 2) + Real.exp (-((b₁ - b₂) / 2))) := by
  let m := (b₁ + b₂) / 2
  let d := (b₁ - b₂) / 2
  have hb1 : b₁ = m + d := by dsimp [m, d]; ring
  have hb2 : b₂ = m + (-d) := by dsimp [m, d]; ring
  have hpos1 : 0 < Real.exp m := Real.exp_pos m
  have hpos2 : 0 < Real.exp d + Real.exp (-d) := by positivity
  have hexpand : Real.exp b₁ + Real.exp b₂
      = Real.exp m * (Real.exp d + Real.exp (-d)) := by
    rw [hb1, hb2, Real.exp_add, Real.exp_add]
    ring
  unfold twoClassPriorAvgCE
  rw [hexpand, Real.log_mul (ne_of_gt hpos1) (ne_of_gt hpos2), Real.log_exp]
  dsimp [m, d]
  ring

/-- **SBPT-T3（先验偏移不能压过 log 2 地板）**：两候选加性 token 先验的配对
平均 CE 至少为 `log 2`；等号仅在先验完全平衡 `b₁=b₂` 时成立。 -/
theorem twoClassPriorAvgCE_ge_log_two (b₁ b₂ : ℝ) :
    Real.log 2 ≤ twoClassPriorAvgCE b₁ b₂ := by
  rw [twoClassPriorAvgCE_eq_log_exp_sum]
  have h2 : 2 ≤ Real.exp ((b₁ - b₂) / 2) + Real.exp (-((b₁ - b₂) / 2)) :=
    exp_add_exp_neg_ge_two ((b₁ - b₂) / 2)
  exact Real.log_le_log (by norm_num) h2

theorem twoClassPriorAvgCE_eq_log_two_iff (b₁ b₂ : ℝ) :
    twoClassPriorAvgCE b₁ b₂ = Real.log 2 ↔ b₁ = b₂ := by
  let d := (b₁ - b₂) / 2
  rw [twoClassPriorAvgCE_eq_log_exp_sum]
  change Real.log (Real.exp d + Real.exp (-d)) = Real.log 2 ↔ b₁ = b₂
  have hpos : 0 < Real.exp d + Real.exp (-d) := by positivity
  constructor
  · intro hlog
    have hsum : Real.exp d + Real.exp (-d) = 2 := by
      have hc := congrArg Real.exp hlog
      simpa [Real.exp_log hpos, Real.exp_log (by norm_num : (0 : ℝ) < 2)] using hc
    have hsquare : (Real.exp (d / 2) - Real.exp (-d / 2)) ^ 2 = 0 := by
      rw [← exp_add_exp_neg_sub_two_eq_sq]
      linarith
    have heqexp : Real.exp (d / 2) = Real.exp (-d / 2) := by
      have hsub : Real.exp (d / 2) - Real.exp (-d / 2) = 0 :=
        sq_eq_zero_iff.mp hsquare
      linarith
    have hd0 : d = 0 := by
      have h := Real.exp_injective heqexp
      linarith
    dsimp [d] at hd0
    linarith
  · intro hb
    have hd0 : d = 0 := by dsimp [d]; linarith
    rw [hd0]
    simp [Real.exp_zero]
    norm_num

/-- **SBPT-T4（源相关见证）**：两源各自以概率 1 预测正确目标时配对 CE=0<log2，
说明高于 log2 的部分确可由 source 条件化消去；这只是理想见证，不是训练可达性声明。 -/
theorem pair_avg_ce_source_aware_witness :
    pairAvgCE 1 1 = 0 ∧ (0 : ℝ) < Real.log 2 := by
  constructor
  · simp [pairAvgCE, ColorCounterfactualSource.pairAvgCE]
  · exact Real.log_pos (by norm_num)

end

end SourceBalancedPairing
