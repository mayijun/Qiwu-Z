import Mathlib

/-! # 源词读出加性 logits 路径：容量见证与有界性

对应 `math/dev.md` §2.2.95。C328/C337 在同一批数据上证明：reader→decoder 的
注意力通路在 source-necessary 任务上停在 `top1 = 1/K`、`CE = ln K`
（`DiscriminativeCloze.uniform_ce_ge_log_card`），而且连 128 条已优化训练样本
也不动。§2.2.87 的 token cloze 用线性投影 + logsumexp 池化在同一批冻结 token
上得到 55–62% 候选 top1。本节把该函数类做成 decoder logits 的加性项：

`logits'_k = logits_k + w * tau * logsumexp_j cos(P s_j, w_k) / tau`

本文件只固定三条代数边界：

1. **容量见证**：读出项非零时 CE 可以低于 `ln K` 地板（K=2、gold=0、读出 (R,0)）；
2. **上界**：cos ∈ [-1,1] 时，`logsumexp` 读出不超过 `log|S| + 1`，不随 token 范数膨胀；
3. **下界**：同一条件下读出不小于 -1（至少有一个 token 的 cos ≥ -1）。

不验证：真实数据上的梯度可达性、优化收敛、token 秩/反塌缩、语义 grounding、
开放词表或训练收益；也不证明“加性项一定优于注意力”。空有效源在实现中返回图
连接的零，不是对齐证据。
-/

namespace ReadoutLogitPath

open scoped BigOperators

/-- **容量见证（K=2）**：gold=0，读出 (R,0) 加到 logits 后，CE = log(1+e^{-R})。
对任意 R>0 它严格小于 log 2 = ln K，即加性读出可以突破源无关地板。 -/
theorem additive_readout_ce_lt_log_two (R : ℝ) (hR : 0 < R) :
    Real.log (1 + Real.exp (-R)) < Real.log 2 := by
  apply Real.log_lt_log (by positivity)
  have h_exp_lt_one : Real.exp (-R) < 1 := by
    have hlt : Real.exp (-R) < Real.exp 0 := by
      apply Real.exp_lt_exp.mpr
      linarith
    simpa using hlt
  linarith

/-- 读出项随 R 增大严格压低 CE：R₁ < R₂ 时 `CE(R₂) < CE(R₁)`。 -/
theorem additive_readout_ce_antitone {R₁ R₂ : ℝ} (h : R₁ < R₂) :
    Real.log (1 + Real.exp (-R₂)) < Real.log (1 + Real.exp (-R₁)) := by
  apply Real.log_lt_log (by positivity)
  have h_exp : Real.exp (-R₂) < Real.exp (-R₁) := by
    apply Real.exp_lt_exp.mpr
    linarith
  linarith

/-- **上界**：token 相似度 `a` 逐点 ≤ 1 时，`logsumexp a ≤ log|ι| + 1`。
实现里 `a = cos(P s_j, w_k) ∈ [-1,1]`，所以读出不会随 token 数超线性膨胀。 -/
theorem logsumexp_le_log_card_add_one {ι : Type*} [Fintype ι] [Nonempty ι]
    (a : ι → ℝ) (ha : ∀ i, a i ≤ 1) :
    Real.log (∑ i, Real.exp (a i)) ≤ Real.log (Fintype.card ι) + 1 := by
  have hcard_pos : (0 : ℝ) < (Fintype.card ι : ℝ) := by
    exact_mod_cast Fintype.card_pos
  have hsum_le : (∑ i, Real.exp (a i)) ≤ (Fintype.card ι : ℝ) * Real.exp 1 := by
    calc (∑ i, Real.exp (a i)) ≤ ∑ _i : ι, Real.exp 1 := by
          apply Finset.sum_le_sum
          intro i _hi
          exact Real.exp_le_exp.mpr (ha i)
      _ = (Fintype.card ι : ℝ) * Real.exp 1 := by
          rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have hsum_pos : (0 : ℝ) < ∑ i, Real.exp (a i) :=
    Finset.sum_pos (fun i _hi => Real.exp_pos (a i)) Finset.univ_nonempty
  have hlog := Real.log_le_log hsum_pos hsum_le
  have hlog_rhs : Real.log ((Fintype.card ι : ℝ) * Real.exp 1) =
      Real.log (Fintype.card ι) + 1 := by
    rw [Real.log_mul (ne_of_gt hcard_pos) (Real.exp_ne_zero 1), Real.log_exp]
  linarith [hlog, hlog_rhs.symm.le, hlog_rhs.le]

/-- **下界**：`a` 逐点 ≥ -1 时，`logsumexp a ≥ -1`（取任一 token 的 exp 下界）。 -/
theorem neg_one_le_logsumexp {ι : Type*} [Fintype ι] [Nonempty ι]
    (a : ι → ℝ) (ha : ∀ i, -1 ≤ a i) :
    -1 ≤ Real.log (∑ i, Real.exp (a i)) := by
  obtain ⟨i0⟩ := (inferInstance : Nonempty ι)
  have hterm : Real.exp (-1) ≤ Real.exp (a i0) := Real.exp_le_exp.mpr (ha i0)
  have hle : Real.exp (-1) ≤ ∑ i, Real.exp (a i) :=
    le_trans hterm (Finset.single_le_sum
      (fun i _hi => (Real.exp_pos (a i)).le) (Finset.mem_univ i0))
  have hpos : (0 : ℝ) < ∑ i, Real.exp (a i) :=
    Finset.sum_pos (fun i _hi => Real.exp_pos (a i)) Finset.univ_nonempty
  have hlog := Real.log_le_log (Real.exp_pos (-1)) hle
  have hlog_exp : Real.log (Real.exp (-1)) = -1 := Real.log_exp (-1)
  linarith [hlog, hlog_exp.le, hlog_exp.ge]

end ReadoutLogitPath
