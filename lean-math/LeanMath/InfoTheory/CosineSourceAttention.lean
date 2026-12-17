import Mathlib

/-! # 余弦归一化 source cross-attention 的注意力覆盖下界（DEV §2.2.212 / C652 候选）

C647 的诊断显示，软饱和把 message 的 RMS 上界保住后，source cross-attention
的注意力仍坍缩到单个 key（有效 key≈1.14/256、熵≈.016），残差退化为近似
源无关常量方向。候选结构：对每个头与每个 query/key token 做 ℓ2 归一化
（余弦 logit），把 logits 限制在 `[-1, 1]`，与 q/k 投影权重范数及源 token
范数无关。

对单位向量的余弦 logit `ℓ_i = cos(q, k_i)`，由 Cauchy–Schwarz 有 `|ℓ_i| ≤ 1`。
本文件只证明由该 logit 界推出的纯代数 softmax 覆盖性质：

1. `softmaxW_ratio_le` / `softmaxW_lower_ratio`：任意两 key 权重比不超过 `e²`；
2. `softmaxW_le_max_bound`：每个 key 权重 ≤ `1 / (1 + (n-1)e⁻²)`；
3. `effectiveKeys_ge`：有效 key 数 `1 / Σ pᵢ² ≥ 1 + (n-1)e⁻²`；
4. `softmaxW_ge_min`：每个有效 key 权重 ≥ `e⁻² / n > 0`；
5. `cos_abs_le_one`：单位向量的余弦内积绝对值 ≤ 1。

**不声称**：CE、源敏感恢复、训练收敛/泛化；不涉及 masking/bf16 数值、
softmax 实现细节或混合精度舍入；归一化去掉尺度自由度后可能降低需要尖锐
注意力的任务的表达能力，收益须由预注册实验判定。
-/

namespace CosineSourceAttention

open Finset BigOperators

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- softmax 权重（分母对空类型为 0；所有定理均在 `[Nonempty ι]` 下使用）。 -/
noncomputable def softmaxW (l : ι → ℝ) (i : ι) : ℝ :=
  Real.exp (l i) / ∑ j, Real.exp (l j)

omit [DecidableEq ι] in
lemma exp_sum_pos [Nonempty ι] (l : ι → ℝ) : 0 < ∑ j, Real.exp (l j) := by
  obtain ⟨j0⟩ := ‹Nonempty ι›
  have hmem : j0 ∈ (univ : Finset ι) := mem_univ _
  have hpos : 0 < Real.exp (l j0) := Real.exp_pos _
  exact lt_of_lt_of_le hpos
    (Finset.single_le_sum (f := fun j => Real.exp (l j))
      (fun j _ => le_of_lt (Real.exp_pos _)) hmem)

lemma softmaxW_pos [Nonempty ι] (l : ι → ℝ) (i : ι) : 0 < softmaxW l i := by
  unfold softmaxW
  exact div_pos (Real.exp_pos _) (exp_sum_pos l)

lemma softmaxW_sum [Nonempty ι] (l : ι → ℝ) : ∑ i, softmaxW l i = 1 := by
  unfold softmaxW
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (exp_sum_pos l))

/-- logit 上界 + 下界给出权重比上界：`pᵢ ≤ e² pⱼ`（当 `ℓᵢ ≤ 1` 且 `ℓⱼ ≥ -1`）。 -/
lemma softmaxW_ratio_le [Nonempty ι] (l : ι → ℝ) {i j : ι}
    (hi : l i ≤ 1) (hj : -1 ≤ l j) :
    softmaxW l i ≤ Real.exp 2 * softmaxW l j := by
  unfold softmaxW
  rw [← mul_div_assoc]
  apply div_le_div_of_nonneg_right _ (le_of_lt (exp_sum_pos l))
  have hexp : Real.exp (l i) ≤ Real.exp (2 + l j) := Real.exp_le_exp.2 (by linarith)
  simpa [Real.exp_add] using hexp

/-- 权重比下界：`e⁻² pⱼ ≤ pᵢ`（当 `ℓᵢ ≥ -1` 且 `ℓⱼ ≤ 1`）。 -/
lemma softmaxW_lower_ratio [Nonempty ι] (l : ι → ℝ) {i j : ι}
    (hi : -1 ≤ l i) (hj : l j ≤ 1) :
    Real.exp (-2) * softmaxW l j ≤ softmaxW l i := by
  unfold softmaxW
  rw [← mul_div_assoc]
  apply div_le_div_of_nonneg_right _ (le_of_lt (exp_sum_pos l))
  have hprod : Real.exp (-2) * Real.exp (l j) = Real.exp (-2 + l j) := by
    rw [← Real.exp_add]
  rw [hprod]
  exact Real.exp_le_exp.2 (by linarith)

/-- 每个 key 的 softmax 权重上界：`pᵢ ≤ 1 / (1 + (n-1)e⁻²)`。 -/
lemma softmaxW_le_max_bound [Nonempty ι] (l : ι → ℝ)
    (hl : ∀ j, |l j| ≤ 1) (i : ι) :
    softmaxW l i ≤ 1 / (1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-2)) := by
  have hsum : ∑ j, softmaxW l j = 1 := softmaxW_sum l
  have hsplit : softmaxW l i + ∑ j ∈ (Finset.univ : Finset ι).erase i, softmaxW l j = 1 := by
    rw [Finset.add_sum_erase _ _ (mem_univ i), hsum]
  have hcard_pos : 0 < Fintype.card ι := Fintype.card_pos
  have hcard_nonneg : (0 : ℝ) ≤ (Fintype.card ι : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (Fintype.card ι : ℝ) := by exact_mod_cast hcard_pos
    linarith
  have hsum_rest :
      ((Fintype.card ι : ℝ) - 1) * (Real.exp (-2) * softmaxW l i)
        ≤ ∑ j ∈ (Finset.univ : Finset ι).erase i, softmaxW l j := by
    calc
      ((Fintype.card ι : ℝ) - 1) * (Real.exp (-2) * softmaxW l i)
          = ∑ j ∈ (Finset.univ : Finset ι).erase i, (Real.exp (-2) * softmaxW l i) := by
              rw [Finset.sum_const]
              have hc : (((Finset.univ : Finset ι).erase i).card : ℝ) = (Fintype.card ι : ℝ) - 1 := by
                rw [Finset.card_erase_of_mem (mem_univ i), Finset.card_univ]
                rw [Nat.cast_sub (Nat.succ_le_of_lt hcard_pos)]
                norm_num
              rw [← hc]
              simp [nsmul_eq_mul]
      _ ≤ ∑ j ∈ (Finset.univ : Finset ι).erase i, softmaxW l j := by
            apply Finset.sum_le_sum
            intro j hj
            have hji : j ≠ i := (Finset.mem_erase.mp hj).1
            have hj_lo : -1 ≤ l j := (abs_le.mp (hl j)).1
            have hi_hi : l i ≤ 1 := (abs_le.mp (hl i)).2
            exact softmaxW_lower_ratio l hj_lo hi_hi
  have hmain : softmaxW l i * (1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-2)) ≤ 1 := by
    have h1 : softmaxW l i + ((Fintype.card ι : ℝ) - 1)
        * (Real.exp (-2) * softmaxW l i) ≤ 1 := by linarith
    nlinarith [h1]
  have hqpos : 0 < 1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-2) := by
    have he : 0 < Real.exp (-2) := Real.exp_pos _
    nlinarith [mul_nonneg hcard_nonneg (le_of_lt he)]
  exact (le_div_iff₀ hqpos).2 hmain

/-- 有效 key 数（逆参与度）`1 / Σ pᵢ²` 的下界 `1 + (n-1)e⁻²`。 -/
lemma effectiveKeys_ge [Nonempty ι] (l : ι → ℝ) (hl : ∀ j, |l j| ≤ 1) :
    1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-2)
      ≤ 1 / ∑ i, (softmaxW l i) ^ 2 := by
  have hcard_pos : 0 < Fintype.card ι := Fintype.card_pos
  have hcard_nonneg : (0 : ℝ) ≤ (Fintype.card ι : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (Fintype.card ι : ℝ) := by exact_mod_cast hcard_pos
    linarith
  have hqpos : 0 < 1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-2) := by
    have he : 0 < Real.exp (-2) := Real.exp_pos _
    nlinarith [mul_nonneg hcard_nonneg (le_of_lt he)]
  have hsq_le : ∑ i, (softmaxW l i) ^ 2 ≤
      1 / (1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-2)) := by
    calc
      ∑ i, (softmaxW l i) ^ 2
          ≤ ∑ i, (1 / (1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-2)))
              * softmaxW l i := by
            apply Finset.sum_le_sum
            intro i _
            have hle := softmaxW_le_max_bound l hl i
            have hpos := le_of_lt (softmaxW_pos l i)
            calc
              (softmaxW l i) ^ 2 = softmaxW l i * softmaxW l i := sq _ 
              _ ≤ (1 / (1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-2)))
                    * softmaxW l i := by
                    exact mul_le_mul_of_nonneg_right hle hpos
      _ = (1 / (1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-2)))
            * ∑ i, softmaxW l i := by rw [Finset.mul_sum]
      _ = 1 / (1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-2)) := by
            rw [softmaxW_sum, mul_one]
  have hsq_pos : 0 < ∑ i, (softmaxW l i) ^ 2 := by
    obtain ⟨i0⟩ := ‹Nonempty ι›
    have hmem : i0 ∈ (univ : Finset ι) := mem_univ _
    have hterm : 0 < (softmaxW l i0) ^ 2 := by
      have := softmaxW_pos l i0
      positivity
    exact lt_of_lt_of_le hterm
      (Finset.single_le_sum (f := fun i => (softmaxW l i) ^ 2)
        (fun i _ => sq_nonneg _) hmem)
  rw [le_div_iff₀ hsq_pos]
  have hb := mul_le_mul_of_nonneg_left hsq_le (le_of_lt hqpos)
  rw [mul_one_div, div_self (ne_of_gt hqpos)] at hb
  linarith

/-- 每个有效 key 的权重下界：`pᵢ ≥ e⁻² / n > 0`（全部 key 都被覆盖）。 -/
lemma softmaxW_ge_min [Nonempty ι] (l : ι → ℝ) (hl : ∀ j, |l j| ≤ 1) (i : ι) :
    Real.exp (-2) / (Fintype.card ι : ℝ) ≤ softmaxW l i := by
  obtain ⟨j0, _, hj0max⟩ :=
    Finset.exists_max_image (univ : Finset ι) (softmaxW l) Finset.univ_nonempty
  have hge_avg : 1 / (Fintype.card ι : ℝ) ≤ softmaxW l j0 := by
    have hsum_le : ∑ j, softmaxW l j ≤ (Fintype.card ι : ℝ) * softmaxW l j0 := by
      calc
        ∑ j, softmaxW l j ≤ ∑ j, softmaxW l j0 :=
          Finset.sum_le_sum (fun j _ => hj0max j (mem_univ j))
        _ = (Fintype.card ι : ℝ) * softmaxW l j0 := by
          simp [Finset.sum_const, nsmul_eq_mul]
    rw [softmaxW_sum] at hsum_le
    have hpos : (0 : ℝ) < (Fintype.card ι : ℝ) := by exact_mod_cast Fintype.card_pos
    rw [div_le_iff₀ hpos]
    linarith
  have hi_lo : -1 ≤ l i := (abs_le.mp (hl i)).1
  have hj_hi : l j0 ≤ 1 := (abs_le.mp (hl j0)).2
  have hlow := softmaxW_lower_ratio l hi_lo hj_hi
  have hstep : Real.exp (-2) / (Fintype.card ι : ℝ)
      ≤ Real.exp (-2) * softmaxW l j0 := by
    have he : 0 < Real.exp (-2) := Real.exp_pos _
    calc
      Real.exp (-2) / (Fintype.card ι : ℝ)
          = Real.exp (-2) * (1 / (Fintype.card ι : ℝ)) := by ring
      _ ≤ Real.exp (-2) * softmaxW l j0 :=
            mul_le_mul_of_nonneg_left hge_avg (le_of_lt he)
  linarith

section Cosine

open scoped InnerProductSpace

/-- 单位向量的余弦内积绝对值不超过 1（Cauchy–Schwarz）。 -/
lemma cos_abs_le_one {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {q k : E} (hq : ‖q‖ = 1) (hk : ‖k‖ = 1) : |⟪q, k⟫_ℝ| ≤ 1 := by
  have h := abs_real_inner_le_norm q k
  simpa [hq, hk] using h

end Cosine

end CosineSourceAttention
