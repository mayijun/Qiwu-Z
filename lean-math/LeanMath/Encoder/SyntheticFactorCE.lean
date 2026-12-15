import Mathlib

/-! # 受控 K 因子任务：同一 query 下全部目标类的无源 CE 下界

对应 `math/dev.md` §3.19.8.22。合成数据的每个 query 组包含同一因子的
`K` 个取值（颜色 6、形状 4、位置 3），组内每个目标恰好出现一次。
若 source-free 解码器在该组的所有目标位置使用同一个完整词表分布 `q`，
则这 K 个目标词的概率和 `≤ 1`，该组的平均目标 CE 不低于 `log K`；
多个 query 组的宏平均也有同一下界。

这里**不假设 q 在 K 个目标词上归一化**。若另行把完整词表概率归一化到
候选集，才是 `DiscriminativeCloze.uniform_ce_ge_log_card` 的强前提版本。
本文件只证明实数对数不等式与 query 组平均，不证明真实 query 相同、
source 被使用、正确视觉绑定、泛化、Z 对齐或训练收益。
-/

namespace SyntheticFactorCE

open scoped BigOperators

variable {K : Type*} [Fintype K] [Nonempty K] [DecidableEq K]

/-- 固定 query 组中，K 个目标类各出现一次；q 是完整词表分布在目标类上
的限制，因此只要求概率和 `≤ 1`，不要求候选集内归一化。 -/
theorem all_targets_group_ce_ge_log_card (q : K → ℝ)
    (hq : ∑ k, q k ≤ 1) (hpos : ∀ k, 0 < q k) :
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
  have harith_le : ∑ k : K, (1 / (Fintype.card K : ℝ)) * q k ≤
      1 / (Fintype.card K : ℝ) := by
    rw [← Finset.mul_sum]
    simpa only [mul_one] using
      mul_le_mul_of_nonneg_left hq (hw (Classical.arbitrary K))
  have hprod_pos : 0 < ∏ k : K, q k ^ (1 / (Fintype.card K : ℝ)) := by
    refine Finset.prod_pos ?_
    intro k _hk
    exact Real.rpow_pos_of_pos (hpos k) _
  have hlog := Real.log_le_log hprod_pos (le_trans hamgm harith_le)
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

/-- 非空有限 query 组的宏平均：每组 K 个目标各一次，q_g 可随 query 改变，
但每组在完整词表中的 K 个目标概率和至多为 1。 -/
theorem mean_query_groups_ce_ge_log_card {G : Type*}
    (s : Finset G) (hs : s.Nonempty) (q : G → K → ℝ)
    (hq : ∀ g ∈ s, ∑ k, q g k ≤ 1)
    (hpos : ∀ g ∈ s, ∀ k, 0 < q g k) :
    Real.log (Fintype.card K : ℝ) ≤
      (∑ g ∈ s, -((1 / (Fintype.card K : ℝ)) * ∑ k, Real.log (q g k)))
        / (s.card : ℝ) := by
  have hterm : ∀ g ∈ s, Real.log (Fintype.card K : ℝ) ≤
      -((1 / (Fintype.card K : ℝ)) * ∑ k, Real.log (q g k)) := by
    intro g hg
    exact all_targets_group_ce_ge_log_card (q g) (hq g hg) (hpos g hg)
  have hsum : (s.card : ℝ) * Real.log (Fintype.card K : ℝ) ≤
      ∑ g ∈ s, -((1 / (Fintype.card K : ℝ)) * ∑ k, Real.log (q g k)) := by
    calc
      (s.card : ℝ) * Real.log (Fintype.card K : ℝ) =
          ∑ _g ∈ s, Real.log (Fintype.card K : ℝ) := by
        rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ _ := Finset.sum_le_sum hterm
  have hcard : (0 : ℝ) < (s.card : ℝ) := by
    exact_mod_cast Finset.card_pos.mpr hs
  rw [le_div_iff₀ hcard]
  calc
    Real.log (Fintype.card K : ℝ) * (s.card : ℝ) =
        (s.card : ℝ) * Real.log (Fintype.card K : ℝ) := by ring
    _ ≤ _ := hsum

end SyntheticFactorCE
