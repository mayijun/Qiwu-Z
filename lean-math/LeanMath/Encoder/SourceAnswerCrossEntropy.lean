import Mathlib
import LeanMath.Encoder.SourceNecessaryContrast

/-! # 源条件答案交叉熵：补上 SNC 不约束第三词的缺口

对应 `math/dev.md` §2.2.180。C569 的有限 logits 观察：二候选 margin 已显著增大，
但全词表 argmax 仍可落在第三个计数词。这里只证明三个有限事实：

* `snc_zero_third_word_witness`：现有 SNC 的主项和 same-answer 控制项都为零，
  donor 源下仍是第三词取得最高分；因此 SNC 零集不是全词表源跟随证书。
* `ceLogits`：未归一化 logits 的全词表交叉熵，定义为 `logsumexp z - z t`。
  这与 `F.cross_entropy` 的 log-softmax 口径相同。
* `top_of_ce_lt_log_two`：若目标词 `t` 的 CE 严格小于 `log 2`，则任何其他词
  `j ≠ t` 的 logit 都严格低于 `t`。原因是 `exp z_t + exp z_j ≤ Σ_k exp z_k`，
  而 `S < 2 exp z_t`。
* `ce_nonneg` 与 `ce_strict_decrease_of_competitor_lowered`：CE 非负；只降低
  一个非目标竞争词、其他 logits 不变时，CE 严格下降。

这些命题不证明梯度下降可达、B=1 训练稳定、自然语言标签正确、泛化或语义对齐。
`B=1` 是 batch 维；这里的 `n` 是词表/候选坐标数，不是样本数。
-/

namespace SourceAnswerCrossEntropy

open SourceNecessaryContrast

noncomputable section

/-- 全词表 CE 的 logsumexp 形式（温度 1）。 -/
def ceLogits {n : ℕ} (z : Fin n → ℝ) (t : Fin n) : ℝ :=
  Real.log (∑ i, Real.exp (z i)) - z t

/-- 有限 logits 的 CE 非负：目标项只是 softmax 分母中的一项。 -/
theorem ce_nonneg {n : ℕ} (z : Fin n → ℝ) (t : Fin n) :
    0 ≤ ceLogits z t := by
  have ht : Real.exp (z t) ≤ ∑ i, Real.exp (z i) :=
    Finset.single_le_sum (fun i _ => le_of_lt (Real.exp_pos (z i)))
      (Finset.mem_univ t)
  have hlog : z t ≤ Real.log (∑ i, Real.exp (z i)) := by
    rw [← Real.log_exp (z t)]
    exact Real.log_le_log (Real.exp_pos _) ht
  unfold ceLogits
  linarith

/-- `CE < log 2` 是全词表严格 argmax 的充分证书，不是必要条件。 -/
theorem top_of_ce_lt_log_two {n : ℕ} (z : Fin n → ℝ) (t j : Fin n)
    (htj : t ≠ j) (hce : ceLogits z t < Real.log 2) : z j < z t := by
  let S : ℝ := ∑ i, Real.exp (z i)
  have : Nonempty (Fin n) := ⟨t⟩
  have hSpos : 0 < S := by
    dsimp [S]
    exact Finset.sum_pos (fun i _ => Real.exp_pos (z i)) Finset.univ_nonempty
  have htwo_pos : 0 < 2 * Real.exp (z t) := by positivity
  have hlog_eq : Real.log (2 * Real.exp (z t)) = Real.log 2 + z t := by
    rw [Real.log_mul (by norm_num) (Real.exp_ne_zero _), Real.log_exp]
  have hlog_lt : Real.log S < Real.log (2 * Real.exp (z t)) := by
    have hce' : Real.log S - z t < Real.log 2 := hce
    linarith
  have hS_lt : S < 2 * Real.exp (z t) :=
    (Real.log_lt_log_iff hSpos htwo_pos).mp hlog_lt
  have hpair_sum : Real.exp (z t) + Real.exp (z j) ≤ S := by
    have hpair : ∑ i ∈ ({t, j} : Finset (Fin n)), Real.exp (z i)
        = Real.exp (z t) + Real.exp (z j) := by
      rw [Finset.sum_pair htj]
    rw [← hpair]
    dsimp [S]
    exact Finset.sum_le_sum_of_subset_of_nonneg
      (Finset.subset_univ ({t, j} : Finset (Fin n)))
      (fun i _ _ => le_of_lt (Real.exp_pos (z i)))
  have hexp_lt : Real.exp (z j) < Real.exp (z t) := by linarith
  exact (Real.exp_lt_exp).mp hexp_lt

/-- 只压低一个非目标竞争词，其他坐标不变，则目标 CE 严格下降。 -/
theorem ce_strict_decrease_of_competitor_lowered {n : ℕ}
    (z z' : Fin n → ℝ) (t j : Fin n) (htj : t ≠ j)
    (hj : z' j < z j)
    (hother : ∀ i, i ≠ j → z' i = z i) :
    ceLogits z' t < ceLogits z t := by
  have ht_ne : t ≠ j := htj
  have ht : z' t = z t := hother t ht_ne
  have hsum : (∑ i, Real.exp (z' i)) < ∑ i, Real.exp (z i) := by
    rw [← Finset.sum_erase_add Finset.univ (fun i => Real.exp (z' i))
          (Finset.mem_univ j),
        ← Finset.sum_erase_add Finset.univ (fun i => Real.exp (z i))
          (Finset.mem_univ j)]
    have hrest : ∑ i ∈ Finset.univ.erase j, Real.exp (z' i)
        = ∑ i ∈ Finset.univ.erase j, Real.exp (z i) := by
      apply Finset.sum_congr rfl
      intro i hi
      exact congrArg Real.exp (hother i (Finset.ne_of_mem_erase hi))
    rw [hrest]
    exact add_lt_add_right (Real.exp_lt_exp.mpr hj) _
  have : Nonempty (Fin n) := ⟨j⟩
  have hSpos : 0 < ∑ i, Real.exp (z' i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos (z' i)) Finset.univ_nonempty
  have hlog : Real.log (∑ i, Real.exp (z' i))
      < Real.log (∑ i, Real.exp (z i)) :=
    Real.log_lt_log hSpos hsum
  unfold ceLogits
  rw [ht]
  linarith

/-- C569 型反例：两个候选词是 0/1，第三词是 2。
own/diff 的 margin 差为 4，same 控制差为 0；取 τ=1/2、ε=1/20 时 SNC 损失为 0，
但 donor 源的第三词 2 高于候选词 1 和 0。 -/
theorem snc_zero_third_word_witness :
    let zo : Fin 3 → ℝ := fun i => if i = 0 then 2 else if i = 1 then 0 else 3
    let zd : Fin 3 → ℝ := fun i => if i = 0 then 0 else if i = 1 then 2 else 3
    let zs : Fin 3 → ℝ := zo
    sncLoss (1 / 2) (1 / 20)
      (contentContrast zo zd 0 1) (contentContrast zo zs 0 1) = 0
    ∧ zd 1 < zd 2 ∧ zd 0 < zd 2 := by
  constructor
  · norm_num [sncLoss, contentContrast, margin, deadzone]
  · norm_num

end

end SourceAnswerCrossEntropy
