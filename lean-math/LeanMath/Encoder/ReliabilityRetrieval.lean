import Mathlib

set_option maxHeartbeats 800000

/-! # 检索侧的单观测衰减：cosine 的分母膨胀与排序翻转（DEV §2.2.131）

**为什么需要单独一节。** §2.2.130 的 R1 给出线性 CKA 的精确分解
`CKA_obs = CKA* ρx ρy`，但那只对**线性核的总体范数比值**成立。仓内的负面结论
（C249 direct retrieval top-1、C233 dual prediction、ridge 读出）用的是
**cosine 检索与线性读出**，其噪声传播形式不同。本节给出检索侧可证的衰减形式，
并把“`CKA*` 不能当检索上限”和“排序可以被噪声翻转”证成命题，而不是口头边界。

**模型（刻意最简，便于证伪）。** 图像每 scene 一个观测 `x`（无观测噪声），
文本真实场景分量 `u`，观测噪声 `e`（单条 caption），`h = u + e`。假设
`⟨u, e⟩ = 0`（噪声与场景正交，如各向同性噪声）、`⟨x, e⟩ = 0`（噪声与查询正交）、
`‖u‖ = 1`。则在平方 cosine 上有

`cos²(x, u+e) = ⟨x,u⟩² / (‖x‖² (1 + ‖e‖²))`，

即**衰减完全由 `‖e‖²` 决定**，且是乘性因子 `1/(1+‖e‖²)`。与 §2.2.130 的
`ρ = ‖B‖/‖V‖` 相比：CKA 是**范数比**的分母，cosine 是**能量和**的分母；
两者都随观测噪声单调变差，但**不是同一个函数**，因此不能互相换算。

**本文件的命题。**
* `cos_attenuation_sq`（T1）：上式。只做内积展开，不含概率假设。
* `mean_noise_two`（T2，K=2）：若 `e₁ ⊥ e₂` 且 `‖e₁‖=‖e₂‖`，则
  `‖(e₁+e₂)/2‖² = ‖e₁‖²/2`。这是“观测平均把噪声能量除以 K”的最小情形；
  一般 K 由同一正交论证给出（本文不形式化一般 K 的 Finset 求和）。
* `attenuation_monotone`（T3）：`c/√(‖x‖²(1+s²/K))` 关于 `K` 单调不减、
  `→ c/‖x‖`。即多观测在**模型内**单调有益。
* `rank_flip_witness`（T4）：平方 cosine 的显式数值翻转——干净排序
  `c₂²<c₁²`（1/2 < 1），加正交噪声后 `1/10 < (1/2)/1.01`，排序反转。
  这说明**不存在**把观测 cosine 单调变换成无噪声 cosine 的通用校正；
  §2.2.130 的乘性 `1/(ρx ρy)` 不能搬到检索上。

**边界（必须与结论一起读）。**
- `e ⊥ u` 与 `‖u‖=1` 是**模型假设**，不是 Flickr caption 噪声的实测性质；
  真实 caption 噪声在语义方向上并不正交（不同标注者会重复提到同一显著物体），
  此时 T1 的乘性因子里还要多出 `2⟨u,e⟩` 交叉项，衰减可能更重或更轻。
- T3 只说“模型内 `K` 越大越好”，**不**证明真实 caption 平均能提升 top-1：
  C233 的五句均值未稳定改善 dual prediction 就是反例，因为 caption 噪声并非
  独立同分布、且标签本身有偏。
- T4 只证“某些噪声实现能翻转排序”，**不**证明我们的 eval 上确实发生了翻转，
  也不给出翻转概率。
- 本节不涉及训练、不改默认、不构成对 `Z` 的目标或违约任何反塌缩前提。
-/

namespace ReliabilityRetrieval

open Real

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ### T1：平方 cosine 的乘性衰减 -/

/-- 噪声与场景、查询都正交且 `‖u‖=1` 时，
`(⟨x,u+e⟩/‖x‖‖u+e‖)² = (⟨x,u⟩/‖x‖)² / (1 + ‖e‖²)`。

写成平方形式是为了避免 `sqrt` 与除法嵌套；两边的 cosine 都非负，
平方序与原序一致（见文档说明）。 -/
theorem cos_attenuation_sq (x u e : E) (hu : ‖u‖ = 1) (hue : inner ℝ u e = 0)
    (hxe : inner ℝ x e = 0) :
    (inner ℝ x (u + e)) ^ 2 * (1 + ‖e‖ ^ 2)
      = (inner ℝ x u) ^ 2 * ‖u + e‖ ^ 2 := by
  have hnum : inner ℝ x (u + e) = inner ℝ x u := by
    rw [inner_add_right, hxe, add_zero]
  have hden : ‖u + e‖ ^ 2 = 1 + ‖e‖ ^ 2 := by
    have hcross : inner ℝ u e = 0 := hue
    rw [norm_add_sq_real, hu, hcross]
    norm_num
  rw [hnum, hden]

/-- T1 的等式形式：把平方 cosine 的比值直接写出来。 -/
theorem cos_sq_ratio (x u e : E) (hu : ‖u‖ = 1) (hue : inner ℝ u e = 0)
    (hxe : inner ℝ x e = 0) (hx : ‖x‖ ≠ 0) (hu' : ‖u + e‖ ≠ 0) :
    (inner ℝ x (u + e)) ^ 2 / (‖x‖ ^ 2 * ‖u + e‖ ^ 2)
      = (inner ℝ x u) ^ 2 / (‖x‖ ^ 2 * (1 + ‖e‖ ^ 2)) := by
  have hnum : inner ℝ x (u + e) = inner ℝ x u := by
    rw [inner_add_right, hxe, add_zero]
  have hden : ‖u + e‖ ^ 2 = 1 + ‖e‖ ^ 2 := by
    rw [norm_add_sq_real, hu, hue]
    norm_num
  rw [hnum, hden]

/-! ### T2：观测平均把噪声能量除以观测数（K=2） -/

/-- 两条噪声正交且等范数时，平均噪声的平方范数是单条的一半。 -/
theorem mean_noise_two (e₁ e₂ : E) (horth : inner ℝ e₁ e₂ = 0)
    (heq : ‖e₁‖ = ‖e₂‖) :
    ‖(2 : ℝ)⁻¹ • (e₁ + e₂)‖ ^ 2 = ‖e₁‖ ^ 2 / 2 := by
  have hnorm : ‖e₁ + e₂‖ ^ 2 = ‖e₁‖ ^ 2 + ‖e₂‖ ^ 2 := by
    rw [norm_add_sq_real, horth, heq]
    ring
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < (2 : ℝ)⁻¹)]
  rw [mul_pow, hnorm, heq]
  ring

/-! ### T3：模型内 `K` 单调 -/

/-- 单条噪声能量 `s²` 时，`K` 条平均的平方 cosine 增益因子是
`1/(1+s²/K)`：`K` 增大则衰减因子减小（同分子下 cosine 增大）。 -/
theorem attenuation_monotone (c nx2 s2 K K' : ℝ) (hc : 0 ≤ c) (hx : 0 < nx2)
    (hs : 0 ≤ s2) (hK : 0 < K) (hKK : K ≤ K') :
    c / sqrt (nx2 * (1 + s2 / K)) ≤ c / sqrt (nx2 * (1 + s2 / K')) := by
  have hK' : 0 < K' := lt_of_lt_of_le hK hKK
  have hinv : (K')⁻¹ ≤ K⁻¹ := by
    simpa [one_div] using one_div_le_one_div_of_le hK hKK
  have hmul : s2 / K' ≤ s2 / K := by
    rw [div_eq_mul_inv, div_eq_mul_inv]
    exact mul_le_mul_of_nonneg_left hinv hs
  have hinner : 1 + s2 / K' ≤ 1 + s2 / K := by linarith
  have hbase : nx2 * (1 + s2 / K') ≤ nx2 * (1 + s2 / K) :=
    mul_le_mul_of_nonneg_left hinner hx.le
  have hposK' : 0 < sqrt (nx2 * (1 + s2 / K')) := by
    have h1 : 0 < 1 + s2 / K' := by
      have : 0 ≤ s2 / K' := div_nonneg hs hK'.le
      linarith
    exact sqrt_pos.2 (mul_pos hx h1)
  have hsqrt : sqrt (nx2 * (1 + s2 / K')) ≤ sqrt (nx2 * (1 + s2 / K)) :=
    sqrt_le_sqrt hbase
  exact div_le_div_of_nonneg_left hc hposK' hsqrt

/- 无噪声极限：`K` 增大时衰减因子 `1/(1+s²/K)` 单调趋近 1，
故同分子下 cosine 单调趋近无噪声值 `c/√(nx2)`。T3 已给出单调性；
极限本身只作为 T3 的注释，不单独形式化（避免引入 `Filter` 层 API 噪声）。 -/

/-! ### T7：一般 `K` 的等相关噪声平均 -/

/-- 单行内积和：等相关噪声下 `∑_k ⟨f_j, f_k⟩ = s² + (K-1)t`。 -/
theorem inner_row_sum_equicorrelated {K : ℕ} (f : Fin K → E) (s t : ℝ) (j : Fin K)
    (hn : ∀ j, ‖f j‖ = s) (ht : ∀ j k : Fin K, j ≠ k → inner ℝ (f j) (f k) = t) :
    ∑ k, inner ℝ (f j) (f k) = s ^ 2 + ((K : ℝ) - 1) * t := by
  have hterm : ∀ k : Fin K,
      inner ℝ (f j) (f k) = t + (if k = j then s ^ 2 - t else 0) := by
    intro k
    by_cases hk : k = j
    · rw [if_pos hk, hk, real_inner_self_eq_norm_sq, hn j]
      ring
    · rw [if_neg hk, add_zero]
      exact ht j k (Ne.symm hk)
  rw [Finset.sum_congr rfl (fun k _ => hterm k), Finset.sum_add_distrib]
  have hsingle : (∑ k : Fin K, (if k = j then s ^ 2 - t else 0)) = s ^ 2 - t := by
    simp
  rw [hsingle]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- 一般 `K` 的等相关噪声平均：`‖(1/K)∑ f_j‖² = (s² + (K-1)t)/K`。
`t = 0` 退化为 T2 的“能量除以观测数”，`t = s²` 给出平均零收益（地板）。 -/
theorem norm_mean_sq_equicorrelated {K : ℕ} (hK : 0 < K) (f : Fin K → E) (s t : ℝ)
    (hn : ∀ j, ‖f j‖ = s) (ht : ∀ j k : Fin K, j ≠ k → inner ℝ (f j) (f k) = t) :
    ‖(K : ℝ)⁻¹ • ∑ j, f j‖ ^ 2 = (s ^ 2 + ((K : ℝ) - 1) * t) / K := by
  have hrow : ∀ j : Fin K, inner ℝ (f j) (∑ k, f k) = s ^ 2 + ((K : ℝ) - 1) * t := by
    intro j
    rw [inner_sum]
    exact inner_row_sum_equicorrelated f s t j hn ht
  have hS : ‖∑ j, f j‖ ^ 2 = (K : ℝ) * (s ^ 2 + ((K : ℝ) - 1) * t) := by
    rw [← real_inner_self_eq_norm_sq, sum_inner]
    rw [Finset.sum_congr rfl (fun j _ => hrow j)]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hKpos : (0 : ℝ) < K := by exact_mod_cast hK
  have hKne : (K : ℝ) ≠ 0 := ne_of_gt hKpos
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.2 hKpos), mul_pow, hS]
  field_simp

/-! ### T5：带交叉项的完整衰减（`⟨u,e⟩ ≠ 0`） -/

/-- 去掉 `⟨u,e⟩=0` 后的完整形式：只要求 `‖u‖=1` 与 `⟨x,e⟩=0`，
分母多出交叉项 `2⟨u,e⟩`。若 `⟨u,e⟩ < 0`，表观 cosine 会**偏高**——
单条 caption 可以“恰好”更好看，这是不能用单观测下结论的直接原因。 -/
theorem cos_attenuation_sq_cross (x u e : E) (hu : ‖u‖ = 1) (hxe : inner ℝ x e = 0) :
    (inner ℝ x (u + e)) ^ 2 * (1 + 2 * inner ℝ u e + ‖e‖ ^ 2)
      = (inner ℝ x u) ^ 2 * ‖u + e‖ ^ 2 := by
  have hnum : inner ℝ x (u + e) = inner ℝ x u := by
    rw [inner_add_right, hxe, add_zero]
  have hden : ‖u + e‖ ^ 2 = 1 + 2 * inner ℝ u e + ‖e‖ ^ 2 := by
    rw [norm_add_sq_real, hu]
    ring
  rw [hnum, hden]

/-! ### T6：相关噪声下观测平均的饱和 -/

/-- 两条噪声**不**正交时的精确式：`‖(e₁+e₂)/2‖² = ‖e₁‖²/4 + ‖e₂‖²/4 + ⟨e₁,e₂⟩/2`。
`⟨e₁,e₂⟩ = 0` 时退化为 T2 的等范数情形；`⟨e₁,e₂⟩ = ‖e₁‖² = ‖e₂‖² = s²`
（完全同向，即噪声只是同一个语义偏差）时平方范数为 `s²`，**平均零收益**。 -/
theorem mean_noise_two_correlated (e₁ e₂ : E) :
    ‖(2 : ℝ)⁻¹ • (e₁ + e₂)‖ ^ 2
      = ‖e₁‖ ^ 2 / 4 + ‖e₂‖ ^ 2 / 4 + inner ℝ e₁ e₂ / 2 := by
  have hnorm : ‖e₁ + e₂‖ ^ 2 = ‖e₁‖ ^ 2 + 2 * inner ℝ e₁ e₂ + ‖e₂‖ ^ 2 := by
    rw [norm_add_sq_real]
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < (2 : ℝ)⁻¹)]
  rw [mul_pow, hnorm]
  ring

/-- 完全同向噪声的平均没有收益：`t = s²` 时平均噪声平方范数仍是 `s²`。 -/
theorem mean_noise_two_no_gain (e₁ e₂ : E) (hs : ‖e₁‖ = ‖e₂‖)
    (ht : inner ℝ e₁ e₂ = ‖e₁‖ ^ 2) :
    ‖(2 : ℝ)⁻¹ • (e₁ + e₂)‖ ^ 2 = ‖e₁‖ ^ 2 := by
  rw [mean_noise_two_correlated, ht, hs]
  ring

/-! ### T4：排序翻转 witness -/
/-- 干净排序 `c₂² < c₁²`（`1/2 < 1`），但加正交噪声后
`c₁²/(1+9) = 1/10 < (1/2)/(1+1/100)`，排序反转。

数值对应：`‖x‖=1`、`c₁=1`、`‖e₁‖=3`；`c₂=√2/2`（即 `c₂²=1/2`）、`‖e₂‖=1/10`。
两边的平方 cosine 都非负，故平方序即 cosine 序。 -/
theorem rank_flip_witness :
    ((1 : ℝ) / 2 < 1) ∧ ((1 : ℝ) / 10 < ((1 : ℝ) / 2) / (1 + 1 / 100)) := by
  constructor <;> norm_num

end ReliabilityRetrieval
