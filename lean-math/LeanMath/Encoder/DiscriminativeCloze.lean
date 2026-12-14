import Mathlib

/-! # 判别性 cloze：源无关上界、边际捷径与塌缩点梯度

对应 `math/dev.md` §2.2.79。C249/C301/C310 表明内容 Z 缺少跨模态样本身份，
而现有目标存在忽略 source 的解：JEPA/重建可由共模常数满足，全词表 caption CE
可由边际词频满足。本文件把候选方案的关键代数边界固定下来：训练任务是
“给定图像 source Z 与文本上下文，在受限候选集 `S`（`|S| = K`）中预测
被 mask 的判别性 token”。

1. **源无关上界**：若预测分布不依赖 source，则在候选集上均匀取 gold 时，
   期望准确率恰为 `1/K`；任何预测器的平均交叉熵不小于 `log K`。
   因此“忽略 source 的常数解”在该任务上不是零损失解。
2. **无信息上界**：若 gold 与 source 独立（图像不携带该 token 的信息），
   则任何 source 相关预测器的期望准确率也只有 `1/K`。这是数据门的必要性：
   采样必须保证 `I(z; y | c) > 0`，不能只靠任务形式。
3. **塌缩点梯度**：在均匀输出 `p = 1/K` 处，CE 对 logits 的梯度为
   `p - e_y`，平方范数 `1 - 1/K > 0`；对线性读出 `u = W z`，只要 `Wᵀ`
   单射且 `p ≠ e_y`，梯度 `Wᵀ(p - e_y) ≠ 0`。这与方差/高斯惩罚在
   `σ = 0` 处梯度为零的结构不同。

本文件不验证：真实数据上 `I(z; y | c) > 0`、候选集平衡与干扰项质量、
编码器可达性、优化收敛、raw Z 对齐、语义 grounding、decoder 使用或训练收益。
空候选/空有效位置在实现中返回图连接的零并标记无效，不是对齐证据。
-/

namespace DiscriminativeCloze

set_option linter.unusedSectionVars false

open scoped BigOperators

variable {K : Type*} [Fintype K] [Nonempty K] [DecidableEq K]

/-- 候选集上均匀取 gold 时，任意固定预测分布的平均准确率恰为 `1/|K|`。
`hq` 是预测分布在候选集上的归一化。 -/
theorem uniform_accuracy_eq_inv_card (q : K → ℝ) (hq : ∑ k, q k = 1) :
    (1 / (Fintype.card K : ℝ)) * ∑ k, q k = 1 / (Fintype.card K : ℝ) := by
  rw [hq, mul_one]

/-- 均匀 gold 下，严格正预测分布的平均交叉熵不小于 `log |K|`。
等号只在预测分布为均匀分布时成立（本文件不证等号条件）。 -/
theorem uniform_ce_ge_log_card (q : K → ℝ) (hq : ∑ k, q k = 1)
    (hpos : ∀ k, 0 < q k) :
    Real.log (Fintype.card K : ℝ) ≤
      -((1 / (Fintype.card K : ℝ)) * ∑ k, Real.log (q k)) := by
  have hcard : (0 : ℝ) < (Fintype.card K : ℝ) := by
    exact_mod_cast Fintype.card_pos
  have hw : ∀ k : K, 0 ≤ (1 / (Fintype.card K : ℝ)) := by
    intro _k
    positivity
  have hw' : ∑ _k : K, (1 / (Fintype.card K : ℝ)) = 1 := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    field_simp
  have hamgm := Real.geom_mean_le_arith_mean_weighted
    (s := Finset.univ)
    (w := fun _ : K => 1 / (Fintype.card K : ℝ))
    (z := q) (fun k _ => hw k) hw' (fun k _ => (hpos k).le)
  have harith : ∑ k : K, (1 / (Fintype.card K : ℝ)) * q k =
      1 / (Fintype.card K : ℝ) := by
    rw [← Finset.mul_sum, hq, mul_one]
  have hprod_pos : 0 < ∏ k : K, q k ^ (1 / (Fintype.card K : ℝ)) := by
    refine Finset.prod_pos ?_
    intro k _hk
    exact Real.rpow_pos_of_pos (hpos k) _
  have hlog := Real.log_le_log hprod_pos (by
    simpa only [harith] using hamgm)
  rw [Real.log_prod (fun k _hk => by
        exact (Real.rpow_pos_of_pos (hpos k) _).ne'),
      Real.log_div (one_ne_zero) (ne_of_gt hcard), Real.log_one, zero_sub]
    at hlog
  have hsum_log : ∑ k : K, Real.log (q k ^ (1 / (Fintype.card K : ℝ))) =
      (1 / (Fintype.card K : ℝ)) * ∑ k, Real.log (q k) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro k _hk
    rw [Real.log_rpow (hpos k)]
  rw [hsum_log] at hlog
  linarith

/-- 若 gold 与 source 独立（对每个 source 都按候选集均匀取 gold），则任何
预测器的期望准确率都只有 `1/|K|`，与它是否依赖 source 无关。实现上
`hrow` 要求预测分布在候选集上归一化。 -/
theorem source_uninformative_accuracy {Z : Type*} [Fintype Z] [Nonempty Z]
    (p : Z → K → ℝ) (hrow : ∀ z, ∑ k, p z k = 1) :
    (1 / (Fintype.card Z : ℝ)) *
        ∑ z, ((1 / (Fintype.card K : ℝ)) * ∑ k, p z k) =
      1 / (Fintype.card K : ℝ) := by
  have hK : (Fintype.card K : ℝ) ≠ 0 := by
    exact_mod_cast (Fintype.card_pos (α := K)).ne'
  have hZ : (Fintype.card Z : ℝ) ≠ 0 := by
    exact_mod_cast (Fintype.card_pos (α := Z)).ne'
  simp only [hrow, mul_one]
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp

/-- 非平凡候选集上，均匀预测不等于任何一个 one-hot gold。 -/
theorem uniform_ne_onehot [Nontrivial K] (y : K) :
    (fun _ : K => (1 / (Fintype.card K : ℝ))) ≠
      (fun k => if k = y then 1 else 0) := by
  intro h
  have hy := congrFun h y
  have hy1 : 1 / (Fintype.card K : ℝ) = 1 := by simpa using hy
  have hcard : (2 : ℝ) ≤ (Fintype.card K : ℝ) := by
    have := Fintype.one_lt_card (α := K)
    exact_mod_cast this
  have hlt : (1 : ℝ) / (Fintype.card K : ℝ) < 1 := by
    rw [div_lt_one (by linarith)]
    linarith
  rw [hy1] at hlt
  linarith

/-- 二元候选集上，均匀输出处的 CE 梯度 `p - e_y` 的平方范数为 `1/2`。 -/
theorem pair_uniform_grad_sq (y : Fin 2) :
    (∑ k : Fin 2, ((1 / 2 : ℝ) - if k = y then 1 else 0) ^ 2) = 1 / 2 := by
  fin_cases y <;> norm_num [Fin.sum_univ_two]

/-- 线性读出 `u = W z` 下，若 `Wᵀ` 单射且 `p ≠ e`，则塌缩点梯度
`Wᵀ (p - e)` 非零。`hinj` 对应读出矩阵行满秩（`K ≤ d`）的实现前提。 -/
theorem readout_grad_ne_zero {d : ℕ} (Wt : (K → ℝ) →ₗ[ℝ] (Fin d → ℝ))
    (hinj : ∀ x, Wt x = 0 → x = 0) (p e : K → ℝ) (hne : p ≠ e) :
    Wt (p - e) ≠ 0 := by
  intro h
  exact hne (sub_eq_zero.mp (hinj (p - e) h))

/-- 单射前提的可行见证：`K = d = 2` 时恒等读出满足 `Wᵀ` 单射，
且均匀输出处的梯度非零。 -/
theorem readout_grad_ne_zero_witness :
    (LinearMap.id : (Fin 2 → ℝ) →ₗ[ℝ] (Fin 2 → ℝ))
        ((fun _ : Fin 2 => (1 / 2 : ℝ)) -
          (fun k => if k = 0 then 1 else 0)) ≠ 0 := by
  intro h
  have h0 := congrFun (show ((fun _ : Fin 2 => (1 / 2 : ℝ)) -
      (fun k => if k = 0 then 1 else 0)) = 0 from h) 0
  norm_num at h0

end DiscriminativeCloze
