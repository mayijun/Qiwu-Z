import Mathlib
import LeanMath.InfoTheory.BoundedLinearSource

/-! # 固定范数 out_proj 投影：不 RMSNorm V 的线性 message 预算（DEV §2.2.235 / C695 候选）

C655 的 `BoundedLinearSource` 同时做了 V 逐 token RMSNorm 与 out_proj Frobenius
归一化（到 1），把 msg/h 压到 .0477，源敏感也跌到 .0019；C693（余弦 Q/K + 固定
线性增益 g=ρ，未做任何范数约束）行为门 G0–G4 全过但 out_proj 权重范数增长到
14.64，未门控 msg/h=2.54、门控 msg/h=.519（超 .40 预算）。候选结构只固定
out_proj 的 Frobenius 范数到初始化尺度 `K = out_std * d`（去掉 bias），不缩放 V、
不做逐 token 饱和：

- `rmsSq_frob_le_K`：Frobenius 平方范数≤K² 的矩阵作用后平方 RMS 放大≤K²；
- `rmsSq_convex_le_scale`：token 平方 RMS≤Vmax² 的凸组合平方 RMS≤Vmax²；
- `bounded_projected_rms`：`RMS(g · W · Σ p_i v_i) ≤ g · K · Vmax`（绝对预算，
  Vmax 由冻结源 token 范数给出，不假设 V 归一化）；
- `normalized_weight_frob`：前向归一化后权重 Frobenius 范数精确等于 K；
- `linear_message_diff`：message 差对源仍严格线性，不做饱和压缩。

**不证**：CE、源敏感、训练收敛/泛化、注意力覆盖（§2.2.212 另证）、bf16 舍入与
eps 数值偏差；Vmax 与 RMS(h) 由观测/门约束，不证其训练期上界。
-/

namespace BoundedProjectionSource

open LinearSourceGain BoundedLinearSource

/-- Frobenius 平方范数≤K² 的矩阵作用于向量不增平方 RMS（放大 K² 倍）。 -/
theorem rmsSq_frob_le_K {n : ℕ} (W : Fin n → Fin n → ℝ) (A : Fin n → ℝ)
    (K : ℝ) (_hK : 0 ≤ K)
    (hW : (∑ k : Fin n, ∑ j : Fin n, (W k j) ^ 2) ≤ K ^ 2) :
    rmsSq (fun k => ∑ j, W k j * A j) ≤ K ^ 2 * rmsSq A := by
  unfold rmsSq
  have hrow : ∀ k, (∑ j, W k j * A j) ^ 2
      ≤ (∑ j, (W k j) ^ 2) * (∑ j, (A j) ^ 2) := by
    intro k
    exact Finset.sum_mul_sq_le_sq_mul_sq (s := (Finset.univ : Finset (Fin n)))
      (fun j => W k j) A
  have hA0 : 0 ≤ ∑ j : Fin n, (A j) ^ 2 :=
    Finset.sum_nonneg (fun j _ => sq_nonneg (A j))
  have hsum : (∑ k : Fin n, (∑ j, W k j * A j) ^ 2)
      ≤ K ^ 2 * (∑ j : Fin n, (A j) ^ 2) := by
    calc (∑ k : Fin n, (∑ j, W k j * A j) ^ 2)
        ≤ ∑ k : Fin n, (∑ j, (W k j) ^ 2) * (∑ j, (A j) ^ 2) :=
          Finset.sum_le_sum (fun k _ => hrow k)
      _ = (∑ k : Fin n, ∑ j : Fin n, (W k j) ^ 2) * (∑ j : Fin n, (A j) ^ 2) := by
          rw [Finset.sum_mul]
      _ ≤ K ^ 2 * (∑ j : Fin n, (A j) ^ 2) :=
          mul_le_mul_of_nonneg_right hW hA0
  calc (∑ k : Fin n, (∑ j, W k j * A j) ^ 2) / (n : ℝ)
      ≤ (K ^ 2 * (∑ j : Fin n, (A j) ^ 2)) / (n : ℝ) :=
        div_le_div_of_nonneg_right hsum (Nat.cast_nonneg n)
    _ = K ^ 2 * ((∑ j : Fin n, (A j) ^ 2) / (n : ℝ)) := by ring

/-- token 平方 RMS≤Vmax² 的凸组合（权重非负且和≤1）平方 RMS≤Vmax²。 -/
theorem rmsSq_convex_le_scale {n m : ℕ} (hn : 1 ≤ n) (p : Fin m → ℝ)
    (hp0 : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i ≤ 1)
    (v : Fin m → Fin n → ℝ) (Vmax : ℝ) (hVmax : 0 ≤ Vmax)
    (hv : ∀ i, rmsSq (v i) ≤ Vmax ^ 2) :
    rmsSq (fun k => ∑ i, p i * v i k) ≤ Vmax ^ 2 := by
  by_cases hV0 : Vmax = 0
  · have hzero : ∀ i k, v i k = 0 := by
      intro i k
      have hi := hv i
      rw [hV0] at hi
      have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
      have hsum0 : (∑ j : Fin n, (v i j) ^ 2) ≤ 0 := by
        unfold rmsSq at hi
        have := (div_le_iff₀ hnpos).mp hi
        simpa using this
      have hmem : (v i k) ^ 2 ≤ ∑ j : Fin n, (v i j) ^ 2 :=
        Finset.single_le_sum (f := fun j => (v i j) ^ 2)
          (fun j _ => sq_nonneg (v i j)) (Finset.mem_univ k)
      have hsq0 : (v i k) ^ 2 = 0 :=
        le_antisymm (le_trans hmem hsum0) (sq_nonneg _)
      exact sq_eq_zero_iff.mp hsq0
    have hA : (fun k => ∑ i, p i * v i k) = fun _ => 0 := by
      funext k
      simp [hzero]
    rw [hA, hV0]
    simp [rmsSq]
  · have hVpos : 0 < Vmax := lt_of_le_of_ne hVmax (Ne.symm hV0)
    have hVne : Vmax ≠ 0 := ne_of_gt hVpos
    have hv' : ∀ i, rmsSq (fun k => v i k / Vmax) ≤ 1 := by
      intro i
      have h := hv i
      have hdiv : rmsSq (fun k => v i k / Vmax) = rmsSq (v i) / Vmax ^ 2 := by
        have h1 : (fun k => v i k / Vmax) = fun k => (1 / Vmax) * v i k := by
          funext k
          ring
        rw [h1, rmsSq_smul]
        field_simp [hVne]
      rw [hdiv]
      have hV2 : (0 : ℝ) < Vmax ^ 2 := by positivity
      exact (div_le_one hV2).mpr h
    have hconv := rmsSq_convex_le hn p hp0 hp1 (fun i k => v i k / Vmax) hv'
    have hA : (fun k => ∑ i, p i * (v i k / Vmax))
        = fun k => (1 / Vmax) * (∑ i, p i * v i k) := by
      funext k
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [hA, rmsSq_smul] at hconv
    have hV2 : (0 : ℝ) < Vmax ^ 2 := by positivity
    have h1 : (1 / Vmax) ^ 2 * rmsSq (fun k => ∑ i, p i * v i k) ≤ 1 := hconv
    have hmul := mul_le_mul_of_nonneg_left h1 (le_of_lt hV2)
    have hV2ne : Vmax ^ 2 ≠ 0 := ne_of_gt hV2
    have hsimp : Vmax ^ 2 * ((1 / Vmax) ^ 2 * rmsSq (fun k => ∑ i, p i * v i k))
        = rmsSq (fun k => ∑ i, p i * v i k) := by
      field_simp [hVne]
    rw [hsimp] at hmul
    simpa using hmul

/-- 固定范数 out_proj 投影的绝对 RMS 预算：
`RMS(g · W · Σ p_i v_i) ≤ g · K · Vmax`（p≥0 且∑p≤1，token RMS≤Vmax，
`‖W‖_F≤K`，g≥0）。 -/
theorem bounded_projected_rms {n m : ℕ} (hn : 1 ≤ n) (p : Fin m → ℝ)
    (hp0 : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i ≤ 1)
    (v : Fin m → Fin n → ℝ) (Vmax : ℝ) (hVmax : 0 ≤ Vmax)
    (hv : ∀ i, rmsSq (v i) ≤ Vmax ^ 2)
    (W : Fin n → Fin n → ℝ) (K : ℝ) (hK : 0 ≤ K)
    (hW : (∑ k : Fin n, ∑ j : Fin n, (W k j) ^ 2) ≤ K ^ 2)
    (g : ℝ) (hg : 0 ≤ g) :
    rms (fun k => g * ∑ j, W k j * (∑ i, p i * v i j)) ≤ g * K * Vmax := by
  set A : Fin n → ℝ := fun j => ∑ i, p i * v i j with hA
  have hA_bound : rmsSq A ≤ Vmax ^ 2 :=
    rmsSq_convex_le_scale hn p hp0 hp1 v Vmax hVmax hv
  have hWA : rmsSq (fun k => ∑ j, W k j * A j) ≤ K ^ 2 * rmsSq A :=
    rmsSq_frob_le_K W A K hK hW
  have hWA2 : rmsSq (fun k => ∑ j, W k j * A j) ≤ K ^ 2 * Vmax ^ 2 :=
    le_trans hWA (mul_le_mul_of_nonneg_left hA_bound (sq_nonneg K))
  have hsmul : rmsSq (fun k => g * ∑ j, W k j * A j)
      = g ^ 2 * rmsSq (fun k => ∑ j, W k j * A j) := by
    have := rmsSq_smul (n := n) g (fun k => ∑ j, W k j * A j)
    simpa using this
  have hsq : rmsSq (fun k => g * ∑ j, W k j * A j) ≤ (g * K * Vmax) ^ 2 := by
    rw [hsmul]
    have hmul := mul_le_mul_of_nonneg_left hWA2 (sq_nonneg g)
    calc g ^ 2 * rmsSq (fun k => ∑ j, W k j * A j)
        ≤ g ^ 2 * (K ^ 2 * Vmax ^ 2) := hmul
      _ = (g * K * Vmax) ^ 2 := by ring
  unfold rms
  calc Real.sqrt (rmsSq (fun k => g * ∑ j, W k j * A j))
      ≤ Real.sqrt ((g * K * Vmax) ^ 2) := Real.sqrt_le_sqrt hsq
    _ = g * K * Vmax := Real.sqrt_sq (by positivity)

/-- unit-Frobenius out_proj 投影（K=1）的绝对增益上界：
`RMS(g · W · Σ p_i v_i) ≤ g · Vmax`（`‖W‖_F≤1` 蕴含谱范数≤1，不 RMSNorm V；
C696 候选，§2.2.236）。 -/
theorem unit_projected_rms {n m : ℕ} (hn : 1 ≤ n) (p : Fin m → ℝ)
    (hp0 : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i ≤ 1)
    (v : Fin m → Fin n → ℝ) (Vmax : ℝ) (hVmax : 0 ≤ Vmax)
    (hv : ∀ i, rmsSq (v i) ≤ Vmax ^ 2)
    (W : Fin n → Fin n → ℝ)
    (hW : (∑ k : Fin n, ∑ j : Fin n, (W k j) ^ 2) ≤ 1)
    (g : ℝ) (hg : 0 ≤ g) :
    rms (fun k => g * ∑ j, W k j * (∑ i, p i * v i j)) ≤ g * Vmax := by
  have hW' : (∑ k : Fin n, ∑ j : Fin n, (W k j) ^ 2) ≤ (1 : ℝ) ^ 2 := by
    simpa using hW
  have h := bounded_projected_rms hn p hp0 hp1 v Vmax hVmax hv W 1 (by norm_num) hW' g hg
  simpa using h

/-- 前向归一化后 out_proj 的 Frobenius 范数精确等于参考尺度 K（W≠0, K>0）。 -/
theorem normalized_weight_frob {n : ℕ} (W : Fin n → Fin n → ℝ) (K : ℝ)
    (hK : 0 < K)
    (hW : 0 < ∑ k : Fin n, ∑ j : Fin n, (W k j) ^ 2) :
    (∑ k : Fin n, ∑ j : Fin n,
      ((K / Real.sqrt (∑ k : Fin n, ∑ j : Fin n, (W k j) ^ 2)) * W k j) ^ 2) = K ^ 2 := by
  set S : ℝ := ∑ k : Fin n, ∑ j : Fin n, (W k j) ^ 2 with hS
  have hSpos : 0 < S := hW
  have hsqrtpos : 0 < Real.sqrt S := Real.sqrt_pos.mpr hSpos
  have hsqrt2 : (Real.sqrt S) ^ 2 = S := Real.sq_sqrt (le_of_lt hSpos)
  have hfactor : (∑ k : Fin n, ∑ j : Fin n,
        ((K / Real.sqrt S) * W k j) ^ 2) = (K / Real.sqrt S) ^ 2 * S := by
    have h1 : ∀ k : Fin n, (∑ j : Fin n, ((K / Real.sqrt S) * W k j) ^ 2)
        = (K / Real.sqrt S) ^ 2 * (∑ j : Fin n, (W k j) ^ 2) := by
      intro k
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      ring
    rw [Finset.sum_congr rfl (fun k _ => h1 k), Finset.mul_sum]
  rw [hfactor, div_pow, hsqrt2]
  field_simp [ne_of_gt hsqrtpos]

/-- message 差对源仍严格线性：固定范数投影不引入输入依赖饱和。 -/
theorem linear_message_diff {n : ℕ} (W : Fin n → Fin n → ℝ) (g : ℝ)
    (a b : Fin n → ℝ) :
    (fun k => g * ∑ j, W k j * a j) - (fun k => g * ∑ j, W k j * b j)
      = fun k => g * ∑ j, W k j * (a j - b j) := by
  funext k
  simp only [Pi.sub_apply]
  rw [← mul_sub, ← Finset.sum_sub_distrib]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  ring

end BoundedProjectionSource
