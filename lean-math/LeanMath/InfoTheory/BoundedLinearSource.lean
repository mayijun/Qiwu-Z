import Mathlib
import LeanMath.InfoTheory.LinearSourceGain

/-! # 有界线性 cross-attn 残差：RMSNorm(V)+Frobenius 归一化 out_proj 的输出预算
（DEV §2.2.216 / C655 候选）

C654 中余弦覆盖 + 固定线性增益已达到强源敏感与 CE 健康，但 out_proj 权重范数
随训练自适应增长（C654 out_proj Frobenius≈15.7，msg/h=.302 > 预定预算 .2242），
验证了 §2.2.213「线性增益无绝对范数上界」的边界。候选结构：
1. 每个 value token 逐头做无仿射 RMSNorm：`v_s / rms(v_s)`（RMS≤1）；
2. out_proj 权重每步按 Frobenius 范数归一化为 1、去掉 bias；
3. 固定线性 gate `g=ρ` 乘在 out_proj 输出上（无逐 token 饱和）。

本文件证明（有限维、实算术，不涉及 bf16/eps）：
- `weighted_sq_le`：加权 Cauchy–Schwarz `(∑ p_i v_i)² ≤ (∑ p_i)(∑ p_i v_i²)`（p≥0）；
- `rmsSq_convex_le`：单位 RMS token 的凸组合（∑p≤1）平方 RMS ≤1；
- `rmsSq_frob_le`：Frobenius 范数≤1 的矩阵作用于向量不增平方 RMS；
- `bounded_residual_rms`：组合后 `RMS(g · W · Σ p_i v_i) ≤ g`（绝对预算）；
- `bounded_relative_ratio`：若 `g ≤ budget · RMS(h)` 且 `RMS(h)>0`，则
  `RMS(msg)/RMS(h) ≤ budget`（相对预算条件形式）。

**不证**：CE、源敏感、训练收敛/泛化、注意力覆盖（由 §2.2.212 另证）、
bf16 舍入与 eps 数值偏差、RMS(h) 下界（由观测/G7 门约束）。
-/

namespace BoundedLinearSource

open LinearSourceGain

/-- 加权 Cauchy–Schwarz：对 `p≥0`，
`(∑ p_i v_i)² ≤ (∑ p_i)(∑ p_i v_i²)`。 -/
theorem weighted_sq_le {m : ℕ} (p v : Fin m → ℝ) (hp : ∀ i, 0 ≤ p i) :
    (∑ i, p i * v i) ^ 2 ≤ (∑ i, p i) * (∑ i, p i * (v i) ^ 2) := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq
    (s := (Finset.univ : Finset (Fin m)))
    (fun i => Real.sqrt (p i)) (fun i => Real.sqrt (p i) * v i)
  have h1 : (∑ i, Real.sqrt (p i) * (Real.sqrt (p i) * v i))
      = ∑ i, p i * v i := by
    apply Finset.sum_congr rfl
    intro i _
    calc Real.sqrt (p i) * (Real.sqrt (p i) * v i)
        = (Real.sqrt (p i) * Real.sqrt (p i)) * v i := by ring
      _ = p i * v i := by rw [Real.mul_self_sqrt (hp i)]
  have h2 : (∑ i, (Real.sqrt (p i)) ^ 2) = ∑ i, p i := by
    apply Finset.sum_congr rfl
    intro i _
    rw [sq, Real.mul_self_sqrt (hp i)]
  have h3 : (∑ i, (Real.sqrt (p i) * v i) ^ 2) = ∑ i, p i * (v i) ^ 2 := by
    apply Finset.sum_congr rfl
    intro i _
    calc (Real.sqrt (p i) * v i) ^ 2
        = (Real.sqrt (p i) * Real.sqrt (p i)) * (v i) ^ 2 := by ring
      _ = p i * (v i) ^ 2 := by rw [Real.mul_self_sqrt (hp i)]
  rw [h1, h2, h3] at hcs
  simpa [sq] using hcs

/-- 单位平方 RMS token 的凸组合（权重非负且和≤1）平方 RMS≤1。 -/
theorem rmsSq_convex_le {n m : ℕ} (hn : 1 ≤ n) (p : Fin m → ℝ)
    (hp0 : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i ≤ 1)
    (v : Fin m → Fin n → ℝ) (hv : ∀ i, rmsSq (v i) ≤ 1) :
    rmsSq (fun k => ∑ i, p i * v i k) ≤ 1 := by
  unfold rmsSq
  have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hP0 : 0 ≤ ∑ i, p i := Finset.sum_nonneg (fun i _ => hp0 i)
  have hP1 : ∑ i, p i ≤ 1 := hp1
  have hrow : ∀ k, (∑ i, p i * v i k) ^ 2
      ≤ (∑ i, p i) * (∑ i, p i * (v i k) ^ 2) := by
    intro k
    exact weighted_sq_le p (fun i => v i k) hp0
  have hsum1 : (∑ k : Fin n, (∑ i, p i * v i k) ^ 2)
      ≤ (∑ i, p i) * (∑ k : Fin n, ∑ i, p i * (v i k) ^ 2) := by
    calc (∑ k : Fin n, (∑ i, p i * v i k) ^ 2)
        ≤ ∑ k : Fin n, (∑ i, p i) * (∑ i, p i * (v i k) ^ 2) :=
          Finset.sum_le_sum (fun k _ => hrow k)
      _ = (∑ i, p i) * (∑ k : Fin n, ∑ i, p i * (v i k) ^ 2) := by
          rw [Finset.mul_sum]
  have hswap : (∑ k : Fin n, ∑ i, p i * (v i k) ^ 2)
      = ∑ i, p i * (∑ k : Fin n, (v i k) ^ 2) := by
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    rw [Finset.mul_sum]
  have hvsum : ∀ i, (∑ k : Fin n, (v i k) ^ 2) ≤ (n : ℝ) := by
    intro i
    have h := hv i
    unfold rmsSq at h
    have := (div_le_iff₀ hnpos).mp h
    simpa using this
  have hsum2 : (∑ i, p i * (∑ k : Fin n, (v i k) ^ 2)) ≤ (n : ℝ) := by
    calc (∑ i, p i * (∑ k : Fin n, (v i k) ^ 2))
        ≤ ∑ i, p i * (n : ℝ) := by
          apply Finset.sum_le_sum
          intro i _
          exact mul_le_mul_of_nonneg_left (hvsum i) (hp0 i)
      _ = (∑ i, p i) * (n : ℝ) := by rw [Finset.sum_mul]
      _ ≤ 1 * (n : ℝ) := mul_le_mul_of_nonneg_right hP1 (le_of_lt hnpos)
      _ = (n : ℝ) := one_mul _
  rw [hswap] at hsum1
  have hsum3 : (∑ k : Fin n, (∑ i, p i * v i k) ^ 2) ≤ (n : ℝ) := by
    calc (∑ k : Fin n, (∑ i, p i * v i k) ^ 2)
        ≤ (∑ i, p i) * (∑ i, p i * (∑ k : Fin n, (v i k) ^ 2)) := hsum1
      _ ≤ 1 * (n : ℝ) := mul_le_mul hP1 hsum2 (by
            exact Finset.sum_nonneg (fun i _ => mul_nonneg (hp0 i) (Finset.sum_nonneg (fun k _ => sq_nonneg _)))) (by norm_num)
      _ = (n : ℝ) := one_mul _
  exact (div_le_one hnpos).mpr hsum3

/-- Frobenius 平方范数≤1 的实矩阵作用于向量不增平方 RMS。 -/
theorem rmsSq_frob_le {n : ℕ} (W : Fin n → Fin n → ℝ) (A : Fin n → ℝ)
    (hW : (∑ k : Fin n, ∑ j : Fin n, (W k j) ^ 2) ≤ 1) :
    rmsSq (fun k => ∑ j, W k j * A j) ≤ rmsSq A := by
  unfold rmsSq
  have hrow : ∀ k, (∑ j, W k j * A j) ^ 2
      ≤ (∑ j, (W k j) ^ 2) * (∑ j, (A j) ^ 2) := by
    intro k
    exact Finset.sum_mul_sq_le_sq_mul_sq (s := (Finset.univ : Finset (Fin n)))
      (fun j => W k j) A
  have hA0 : 0 ≤ ∑ j : Fin n, (A j) ^ 2 :=
    Finset.sum_nonneg (fun j _ => sq_nonneg (A j))
  have hsum : (∑ k : Fin n, (∑ j, W k j * A j) ^ 2)
      ≤ (∑ k : Fin n, ∑ j : Fin n, (W k j) ^ 2) * (∑ j : Fin n, (A j) ^ 2) := by
    calc (∑ k : Fin n, (∑ j, W k j * A j) ^ 2)
        ≤ ∑ k : Fin n, (∑ j, (W k j) ^ 2) * (∑ j, (A j) ^ 2) :=
          Finset.sum_le_sum (fun k _ => hrow k)
      _ = (∑ k : Fin n, ∑ j : Fin n, (W k j) ^ 2) * (∑ j : Fin n, (A j) ^ 2) := by
          rw [Finset.sum_mul]
  have hle : (∑ k : Fin n, (∑ j, W k j * A j) ^ 2) ≤ (∑ j : Fin n, (A j) ^ 2) := by
    calc (∑ k : Fin n, (∑ j, W k j * A j) ^ 2)
        ≤ (∑ k : Fin n, ∑ j : Fin n, (W k j) ^ 2) * (∑ j : Fin n, (A j) ^ 2) := hsum
      _ ≤ 1 * (∑ j : Fin n, (A j) ^ 2) :=
            mul_le_mul_of_nonneg_right hW hA0
      _ = (∑ j : Fin n, (A j) ^ 2) := one_mul _
  exact div_le_div_of_nonneg_right hle (Nat.cast_nonneg n)

/-- 有界线性残差绝对 RMS 预算：
`RMS(g · W · Σ p_i v_i) ≤ g`，其中每 token RMS(v_i)≤1、权重 p≥0 且∑p≤1、
`‖W‖_F≤1`、g≥0。 -/
theorem bounded_residual_rms {n m : ℕ} (hn : 1 ≤ n)
    (p : Fin m → ℝ) (hp0 : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i ≤ 1)
    (v : Fin m → Fin n → ℝ) (hv : ∀ i, rmsSq (v i) ≤ 1)
    (W : Fin n → Fin n → ℝ) (hW : (∑ k : Fin n, ∑ j : Fin n, (W k j) ^ 2) ≤ 1)
    (g : ℝ) (hg : 0 ≤ g) :
    rms (fun k => g * ∑ j, W k j * (∑ i, p i * v i j)) ≤ g := by
  set A : Fin n → ℝ := fun j => ∑ i, p i * v i j with hA
  have hA1 : rmsSq A ≤ 1 := rmsSq_convex_le hn p hp0 hp1 v hv
  have hWA : rmsSq (fun k => ∑ j, W k j * A j) ≤ rmsSq A :=
    rmsSq_frob_le W A hW
  have hWA1 : rmsSq (fun k => ∑ j, W k j * A j) ≤ 1 := le_trans hWA hA1
  have hsmul : rmsSq (fun k => g * ∑ j, W k j * A j)
      = g ^ 2 * rmsSq (fun k => ∑ j, W k j * A j) := by
    have := rmsSq_smul (n := n) g (fun k => ∑ j, W k j * A j)
    simpa using this
  have hsq : rmsSq (fun k => g * ∑ j, W k j * A j) ≤ g ^ 2 := by
    rw [hsmul]
    nlinarith [sq_nonneg g]
  have hg2 : 0 ≤ g ^ 2 := sq_nonneg g
  unfold rms
  calc Real.sqrt (rmsSq (fun k => g * ∑ j, W k j * A j))
      ≤ Real.sqrt (g ^ 2) := Real.sqrt_le_sqrt hsq
    _ = g := Real.sqrt_sq hg

/-- 相对预算条件形式：若 `g ≤ budget · RMS(h)` 且 `RMS(h)>0`，则
`RMS(msg)/RMS(h) ≤ budget`。 -/
theorem bounded_relative_ratio {n : ℕ} (msg h : Fin n → ℝ) {g budget : ℝ}
    (hmsg : rms msg ≤ g) (hh : 0 < rms h) (hbudget : g ≤ budget * rms h) :
    rms msg / rms h ≤ budget := by
  have h1 : rms msg ≤ budget * rms h := le_trans hmsg hbudget
  exact (div_le_iff₀ hh).mpr h1

end BoundedLinearSource
