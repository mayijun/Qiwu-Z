import Mathlib

/-! # 池化谱带：迹保持收缩的闭式 PR 与目标反解（DEV §2.2.111）

**动机（C363）。** 逐图 token 谱带（§2.2.106）在真实模型上触发 98.8%、位移超过信号范数、
把谱压成近似平的，代价 24% 的岭读出；而塌缩实际发生在**池化（跨图均值）谱**上。
本节把同一 PR 命题用到池化协方差，并把"最小干预"做成**闭式**。

**族。** 给定谱 \(λ_1..λ_d\)、\(S=\sum λ\)、\(\bar λ=S/d\)、\(V=\sum(λ_i-\bar λ)^2\)，
取迹保持收缩
\[
a_i(t)=\bar λ+(1-t)(λ_i-\bar λ),\qquad t\in[0,1].
\]
则 \(\sum a=S\)，且 \(\sum a^2=d\bar λ^2+(1-t)^2V\)（交叉项因 \(\sum(λ_i-\bar λ)=0\) 消失），故
\[
\frac{\mathrm{PR}}{d}(t)=\frac{S^2}{S^2+d(1-t)^2V}. \tag{108.1}
\]
于是对任意目标 \(p\in[\mathrm{PR}(0)/d,1]\)，**反解**
\[
t(p)=1-\sqrt{\frac{S^2(1-p)}{p\,d\,V}}\quad(V>0). \tag{108.2}
\]

**边界（诚实）。**
- 式 (111.1) 只描述**经验**谱；把收缩映射用到新样本上得到的是 \(M^\top C M\)，与
  \(M^\top\hat C M\) 差 \(\le\|M\|_2^2\eta\)。因此 p 只保证在拟合集上成立。
- \(λ_i\to0\) 时增益 \(g_i=\sqrt{(1-t)+t\bar λ/λ_i}\to\infty\)；实现必须岭化
  \(\hat C+\epsilon I\)，否则位移无界。
- 不验证投影后仍是任务下降方向、或读出是否保持；不验证有限样本集中常数。
-/

namespace PooledSpectralBand

open Finset

/-- 谱的中心化一阶矩为零：\(\sum_i (λ_i-\bar λ)=0\)。 -/
theorem sum_centered_eq_zero {ι : Type*} [Fintype ι] [Nonempty ι]
    (lam : ι → ℝ) :
    ∑ i, (lam i - (∑ j, lam j) / (Fintype.card ι : ℝ)) = 0 := by
  have hd : (0 : ℝ) < (Fintype.card ι : ℝ) := by exact_mod_cast Fintype.card_pos
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp
  ring

/-- 迹保持：\(\sum_i a_i(t)=S\)。 -/
theorem sum_a_eq {ι : Type*} [Fintype ι] [Nonempty ι]
    (lam : ι → ℝ) (t : ℝ) :
    ∑ i, ((∑ j, lam j) / (Fintype.card ι : ℝ)
          + (1 - t) * (lam i - (∑ j, lam j) / (Fintype.card ι : ℝ)))
      = ∑ j, lam j := by
  have hd : (0 : ℝ) < (Fintype.card ι : ℝ) := by exact_mod_cast Fintype.card_pos
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      ← Finset.mul_sum, sum_centered_eq_zero]
  field_simp
  ring

/-- 二阶矩展开：\(\sum_i a_i(t)^2=d\bar λ^2+(1-t)^2V\)。 -/
theorem sum_a_sq_eq {ι : Type*} [Fintype ι] [Nonempty ι]
    (lam : ι → ℝ) (t : ℝ) :
    ∑ i, ((∑ j, lam j) / (Fintype.card ι : ℝ)
          + (1 - t) * (lam i - (∑ j, lam j) / (Fintype.card ι : ℝ))) ^ 2
      = (Fintype.card ι : ℝ) * ((∑ j, lam j) / (Fintype.card ι : ℝ)) ^ 2
        + (1 - t) ^ 2 *
          ∑ i, (lam i - (∑ j, lam j) / (Fintype.card ι : ℝ)) ^ 2 := by
  have hd : (0 : ℝ) < (Fintype.card ι : ℝ) := by exact_mod_cast Fintype.card_pos
  set s : ℝ := (∑ j, lam j) / (Fintype.card ι : ℝ) with hs
  set c : ℝ := 1 - t with hc
  have hzero : ∑ i, (lam i - s) = 0 := by
    simpa [hs] using sum_centered_eq_zero (lam := lam)
  have hexp : ∑ i, (s + c * (lam i - s)) ^ 2
      = ∑ i, (s ^ 2 + (2 * s * c) * (lam i - s) + c ^ 2 * (lam i - s) ^ 2) := by
    exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [hexp, Finset.sum_add_distrib, Finset.sum_add_distrib]
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [← Finset.mul_sum, ← Finset.mul_sum]
  rw [hzero]
  ring

/-- **主命题（闭式 PR）**：迹保持收缩后的 PR/d 由 (111.1) 给出。 -/
theorem pr_shrink_formula {ι : Type*} [Fintype ι] [Nonempty ι]
    (lam : ι → ℝ) (t : ℝ) :
    (∑ i, ((∑ j, lam j) / (Fintype.card ι : ℝ)
          + (1 - t) * (lam i - (∑ j, lam j) / (Fintype.card ι : ℝ)))) ^ 2
      / ((Fintype.card ι : ℝ) *
          ∑ i, ((∑ j, lam j) / (Fintype.card ι : ℝ)
                + (1 - t) * (lam i - (∑ j, lam j) / (Fintype.card ι : ℝ))) ^ 2)
    = (∑ j, lam j) ^ 2
      / ((∑ j, lam j) ^ 2
          + (Fintype.card ι : ℝ) * (1 - t) ^ 2 *
            ∑ i, (lam i - (∑ j, lam j) / (Fintype.card ι : ℝ)) ^ 2) := by
  have hd : (0 : ℝ) < (Fintype.card ι : ℝ) := by exact_mod_cast Fintype.card_pos
  set S : ℝ := ∑ j, lam j with hS
  set s : ℝ := S / (Fintype.card ι : ℝ) with hs
  set V : ℝ := ∑ i, (lam i - s) ^ 2 with hV
  have h1 : ∑ i, (s + (1 - t) * (lam i - s)) = S := by
    simpa [hs] using sum_a_eq (lam := lam) t
  have h2 : ∑ i, (s + (1 - t) * (lam i - s)) ^ 2
      = (Fintype.card ι : ℝ) * s ^ 2 + (1 - t) ^ 2 * V := by
    simpa [hs, hV] using sum_a_sq_eq (lam := lam) t
  rw [h1, h2]
  have hden : (Fintype.card ι : ℝ)
        * ((Fintype.card ι : ℝ) * s ^ 2 + (1 - t) ^ 2 * V)
      = S ^ 2 + (Fintype.card ι : ℝ) * (1 - t) ^ 2 * V := by
    have hds : (Fintype.card ι : ℝ) * s ^ 2 = S ^ 2 / (Fintype.card ι : ℝ) := by
      rw [hs]; field_simp
    rw [mul_add, hds, mul_div_cancel₀ _ (ne_of_gt hd)]
    ring
  rw [hden]

end PooledSpectralBand
