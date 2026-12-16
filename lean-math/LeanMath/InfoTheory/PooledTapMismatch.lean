import Mathlib

/-!
# 池化 tap 错配：注意力池化上的约束不约束 masked-mean（DEV §2.2.179 边界 6）

动机（C560/C567）。本仓库所有 pooled 侧损失（含 §2.2.179 的规范坐标蒸馏）作用在
`training/losses.py::sample_pooled` 的返回值上：`sample_pool_kind=crossattn`（preset 默认）
时它是 `sample_pool` 的注意力池化 $p_{\mathrm{att}}(Z)=a(Z)\,Z$，其中 $a$ 是经 softmax 的
凸组合系数（$\sum_j a_j=1$）；而**所有读出**测的是 masked-mean
$\bar Z=\frac{1}{|V|}\sum_{i\in V}Z_i$，即**均匀**凸组合。
C560 实测 $\cos(p_{\mathrm{att}},\bar Z)=0.036$（近乎正交）。

本文件只写一个**结构性事实**：只要权重不是均匀的，就存在一个 token 配置使注意力池化读出
恰为 0 而均匀均值读出非 0。于是"$W p_{\mathrm{att}}(Z)$ 与目标对齐"不能推出
"$W\bar Z$ 与目标对齐"——两者是两个不同的线性泛函，除非把权重取成均匀
（`--sample-pool-kind mean`）。

**边界（不声称）**：这是**非蕴含**命题，不是"注意力池化一定学不到可迁移结构"。
存在性只在"某个 token 配置"上成立；真实的 $Z$ 由共享主干生成，没有自由度取到该见证。
它只排除"该损失必然改善 masked-mean 读出"这一种推理。
-/

namespace PooledTapMismatch

open Finset

/-- T1：随机权重 `a`（和为 1）若不是均匀权重，则存在标量 token 配置 `Z`，
使 `∑ a_j Z_j = 0` 而 `∑ (1/n) Z_j ≠ 0`。

见证：`w = a − uniform`（和为 0、非零），`α = ∑ a_j w_j = A − 1/n > 0`，
`A = ∑ a_j² > 0`，取 `Z = w − (α/A)·a`。则 `∑ a_j Z_j = α − (α/A)A = 0`，
而 `∑ (1/n) Z_j = −α/(nA) ≠ 0`。 -/
theorem exists_tokens_attention_zero_mean_nonzero
    {n : ℕ} (hn : 2 ≤ n) (a : Fin n → ℝ) (hsum : ∑ j, a j = 1)
    (hne : ∃ j, a j ≠ (n : ℝ)⁻¹) :
    ∃ Z : Fin n → ℝ, (∑ j, a j * Z j = 0) ∧ (∑ j, (n : ℝ)⁻¹ * Z j ≠ 0) := by
  classical
  have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (by omega : 0 < n)
  have hn0 : (n : ℝ) ≠ 0 := ne_of_gt hnpos
  -- 均匀权重之和为 1
  have hu : ∑ _j : Fin n, (n : ℝ)⁻¹ = 1 := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_inv_cancel₀ hn0
  -- w = a − uniform
  set w : Fin n → ℝ := fun j => a j - (n : ℝ)⁻¹ with hwdef
  have hwsum : ∑ j, w j = 0 := by
    simp only [hwdef, Finset.sum_sub_distrib, hsum, hu, sub_self]
  have hwne : w ≠ 0 := by
    intro h0
    obtain ⟨j, hj⟩ := hne
    have hz : w j = 0 := by rw [h0]; rfl
    simp only [hwdef, Pi.zero_apply] at hz
    exact hj (sub_eq_zero.mp hz)
  have hex : ∃ j, w j ≠ 0 := by
    by_contra h
    push_neg at h
    exact hwne (funext fun j => h j)
  -- A = ∑ a_j² > 0
  have hApos : 0 < ∑ j, a j * a j := by
    have hexa : ∃ j, a j ≠ 0 := by
      by_contra h
      push_neg at h
      have hz : ∑ j, a j = 0 := by simp [h]
      linarith
    obtain ⟨j, hj⟩ := hexa
    exact Finset.sum_pos' (fun k _ => mul_self_nonneg (a k))
      ⟨j, Finset.mem_univ j, mul_self_pos.mpr hj⟩
  -- ∑ w_j² = A − 1/n > 0
  have hsqid : ∑ j, w j * w j = (∑ j, a j * a j) - (n : ℝ)⁻¹ := by
    have hterm : ∀ j, w j * w j
        = a j * a j - 2 * (a j * (n : ℝ)⁻¹) + (n : ℝ)⁻¹ * (n : ℝ)⁻¹ := by
      intro j; simp only [hwdef]; ring
    rw [Finset.sum_congr rfl fun j _ => hterm j, Finset.sum_add_distrib,
      Finset.sum_sub_distrib]
    have h2 : ∑ j, 2 * (a j * (n : ℝ)⁻¹) = 2 * (n : ℝ)⁻¹ * ∑ j, a j := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    have h3 : ∑ _j : Fin n, (n : ℝ)⁻¹ * (n : ℝ)⁻¹ = (n : ℝ)⁻¹ := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← mul_assoc,
        mul_inv_cancel₀ hn0, one_mul]
    rw [h2, h3, hsum, mul_one]
    ring
  have hsqpos : 0 < ∑ j, w j * w j := by
    apply Finset.sum_pos'
    · intro j _; exact mul_self_nonneg (w j)
    · obtain ⟨j, hj⟩ := hex
      exact ⟨j, Finset.mem_univ j, mul_self_pos.mpr hj⟩
  -- α = ∑ a_j w_j = A − 1/n > 0
  set α : ℝ := ∑ j, a j * w j with hαdef
  have hα : α = (∑ j, a j * a j) - (n : ℝ)⁻¹ := by
    rw [hαdef]
    have hterm : ∀ j, a j * w j = a j * a j - a j * (n : ℝ)⁻¹ := by
      intro j; simp only [hwdef]; ring
    rw [Finset.sum_congr rfl fun j _ => hterm j, Finset.sum_sub_distrib]
    have h1 : ∑ j, a j * (n : ℝ)⁻¹ = (n : ℝ)⁻¹ := by
      rw [← Finset.sum_mul, hsum, one_mul]
    rw [h1]
  have hαpos : 0 < α := by rw [hα]; linarith
  -- 见证 Z = w − (α/A)·a
  refine ⟨fun j => w j - (α / (∑ k, a k * a k)) * a j, ?_, ?_⟩
  · have hterm : ∀ j, a j * (w j - (α / (∑ k, a k * a k)) * a j)
        = a j * w j - (α / (∑ k, a k * a k)) * (a j * a j) := by
      intro j; ring
    have step : ∑ j, a j * (w j - (α / (∑ k, a k * a k)) * a j) = 0 := by
      rw [Finset.sum_congr rfl fun j _ => hterm j, Finset.sum_sub_distrib,
        ← Finset.mul_sum, ← hαdef, div_mul_cancel₀ α (ne_of_gt hApos), sub_self]
    exact step
  · have hterm : ∀ j, (n : ℝ)⁻¹ * (w j - (α / (∑ k, a k * a k)) * a j)
        = (n : ℝ)⁻¹ * w j - ((n : ℝ)⁻¹ * (α / (∑ k, a k * a k))) * a j := by
      intro j; ring
    have step : ∑ j, (n : ℝ)⁻¹ * (w j - (α / (∑ k, a k * a k)) * a j)
        = -((n : ℝ)⁻¹ * (α / (∑ k, a k * a k))) := by
      rw [Finset.sum_congr rfl fun j _ => hterm j, Finset.sum_sub_distrib,
        ← Finset.mul_sum, ← Finset.mul_sum, hwsum, hsum]
      ring
    rw [step]
    exact neg_ne_zero.mpr
      (mul_ne_zero (inv_ne_zero hn0) (div_ne_zero (ne_of_gt hαpos) (ne_of_gt hApos)))

/-- 推论（非蕴含）：均匀均值读出与注意力池化读出是两个不同的线性泛函；
"注意力池化上对齐"不给出"均匀均值上对齐"。 -/
theorem attention_constraint_does_not_imply_mean_constraint
    {n : ℕ} (hn : 2 ≤ n) (a : Fin n → ℝ) (hsum : ∑ j, a j = 1)
    (hne : ∃ j, a j ≠ (n : ℝ)⁻¹) :
    ∃ Z : Fin n → ℝ, (∑ j, a j * Z j = 0) ∧ (∑ j, (n : ℝ)⁻¹ * Z j ≠ 0) :=
  exists_tokens_attention_zero_mean_nonzero hn a hsum hne

end PooledTapMismatch
