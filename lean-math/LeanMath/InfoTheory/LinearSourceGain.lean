import Mathlib

/-! # 线性残差增益保留源差分幅度序（DEV §2.2.213 / C653 候选）

C646/C647 的逐 token 径向饱和与 C652 的余弦注意力都保住了 CE 健康，但源敏感
仍≈0；一个结构性原因是饱和函数在 r_m ≫ ρ‖h‖ 的饱和区把 message 范数压到近似
常量，源 message 的幅度差被强烈收缩（C640 的 msg/h≈.66，r/R≈3.05，软饱和
导数因子 (1+x²)^(-3/2)≈.03）。候选改为固定线性残差增益 `h + g • m`（g>0 为
常量，无输入依赖饱和）：方向与相对幅度序严格保持，源差 norm 精确缩放 g。

本文件证明：
1. `rmsSq_smul` / `rms_smul`：`RMS(g m) = g RMS(m)`（g≥0）；
2. `rms_pair_ratio_smul`：两源 message 的 RMS 比在固定增益下不变；
3. `rms_diff_smul`：两源 message 差精确缩放 g（保幅度序）；
4. `linear_output_diff`：线性残差输出差等于 g 倍 message 差；
5. `linear_zero_message_unchanged`：零 message 不改变 hidden；
6. `softNorm_two_mul_lt`：逐 token 软饱和对 2× 输入幅度给出 <2× 输出幅度
   （严格收缩幅度对比），而线性增益给出精确 2×；
7. `softNorm_lt_R`：软饱和输出幅度严格小于上界 R（R>0, r>0）。

**不声称**：不证 CE、源敏感、训练收敛/泛化；线性增益没有输入依赖的绝对
范数上界（`RMS(g m)=g RMS(m)` 取决于学到的 message 幅度），需由 G3/G7 经验
门约束；bf16 舍入与 eps 数值边界不在已证范围。
-/

namespace LinearSourceGain

open Finset BigOperators

/-- 平方 RMS：`∑ x_i² / n`（ℝ 中 n=0 时按除零为 0）。 -/
noncomputable def rmsSq {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  (∑ i, (x i) ^ 2) / (n : ℝ)

/-- RMS 范数 `sqrt(∑ x_i² / n)`。 -/
noncomputable def rms {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  Real.sqrt (rmsSq x)

theorem rmsSq_smul {n : ℕ} (c : ℝ) (x : Fin n → ℝ) :
    rmsSq (fun i => c * x i) = c ^ 2 * rmsSq x := by
  unfold rmsSq
  have h : (∑ i, (c * x i) ^ 2) = c ^ 2 * ∑ i, (x i) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro i _
    ring
  rw [h]
  ring

theorem rms_smul {n : ℕ} {c : ℝ} (hc : 0 ≤ c) (x : Fin n → ℝ) :
    rms (fun i => c * x i) = c * rms x := by
  unfold rms
  rw [rmsSq_smul, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc]

theorem rms_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ rms x :=
  Real.sqrt_nonneg _

/-- 正增益下两源消息的 RMS 比不变（相对幅度序保持）。 -/
theorem rms_pair_ratio_smul {n : ℕ} {c : ℝ} (hc : 0 < c) (x y : Fin n → ℝ)
    (hy : rms y ≠ 0) :
    rms (fun i => c * x i) / rms (fun i => c * y i) = rms x / rms y := by
  rw [rms_smul (le_of_lt hc) x, rms_smul (le_of_lt hc) y]
  field_simp [ne_of_gt hc, hy]

/-- 两源 message 差在固定增益下精确缩放 c（不饱和、不压平幅度差）。 -/
theorem rms_diff_smul {n : ℕ} {c : ℝ} (hc : 0 ≤ c) (x y : Fin n → ℝ) :
    rms (fun i => c * x i - c * y i) = c * rms (fun i => x i - y i) := by
  have h : (fun i => c * x i - c * y i) = (fun i => c * (x i - y i)) := by
    funext i
    ring
  rw [h, rms_smul hc]

/-- 线性残差输出差：`(h+c m₁) - (h+c m₂) = c (m₁-m₂)`。 -/
theorem linear_output_diff {n : ℕ} (h m1 m2 : Fin n → ℝ) (c : ℝ) :
    (fun i => h i + c * m1 i) - (fun i => h i + c * m2 i)
      = fun i => c * (m1 i - m2 i) := by
  funext i
  simp only [Pi.sub_apply]
  ring

theorem linear_zero_message_unchanged {n : ℕ} (h m : Fin n → ℝ) (c : ℝ)
    (hm : m = fun _ => 0) :
    (fun i => h i + c * m i) = h := by
  subst hm
  funext i
  simp

/-- 软饱和输出幅度 `r * R / sqrt(r² + R²)`（与 §2.2.211 同式）。 -/
noncomputable def softNorm (R r : ℝ) : ℝ :=
  r * R / Real.sqrt (r ^ 2 + R ^ 2)

/-- 软饱和输出幅度严格小于上界 R（R>0, r>0）。 -/
theorem softNorm_lt_R {R r : ℝ} (hR : 0 < R) (hr : 0 < r) :
    softNorm R r < R := by
  unfold softNorm
  have hsum : 0 < r ^ 2 + R ^ 2 := by positivity
  have hroot : 0 < Real.sqrt (r ^ 2 + R ^ 2) := Real.sqrt_pos.mpr hsum
  have hsq : r ^ 2 < r ^ 2 + R ^ 2 := by nlinarith [sq_pos_of_pos hR]
  have hlt : r < Real.sqrt (r ^ 2 + R ^ 2) := by
    have hroot2 := Real.sq_sqrt (le_of_lt hsum)
    nlinarith [Real.sqrt_nonneg (r ^ 2 + R ^ 2), sq_pos_of_pos hr]
  rw [div_lt_iff₀ hroot]
  nlinarith [mul_lt_mul_of_pos_left hlt hR, mul_pos hR hr]

/-- 软饱和对 2× 输入幅度只给 <2× 输出幅度（严格收缩幅度对比）；线性增益则精确 2×。 -/
theorem softNorm_two_mul_lt {R r : ℝ} (hR : 0 < R) (hr : 0 < r) :
    softNorm R (2 * r) < 2 * softNorm R r := by
  unfold softNorm
  have hsum1 : 0 < r ^ 2 + R ^ 2 := by positivity
  have hsum2 : 0 < (2 * r) ^ 2 + R ^ 2 := by positivity
  have hroot1 : 0 < Real.sqrt (r ^ 2 + R ^ 2) := Real.sqrt_pos.mpr hsum1
  have hroot2 : 0 < Real.sqrt ((2 * r) ^ 2 + R ^ 2) := Real.sqrt_pos.mpr hsum2
  have hsq : r ^ 2 + R ^ 2 < (2 * r) ^ 2 + R ^ 2 := by nlinarith [sq_pos_of_pos hr]
  have hroot : Real.sqrt (r ^ 2 + R ^ 2) < Real.sqrt ((2 * r) ^ 2 + R ^ 2) :=
    Real.sqrt_lt_sqrt (le_of_lt hsum1) hsq
  have hpos : 0 < 2 * r * R := by positivity
  have hcross : (2 * r * R) * Real.sqrt (r ^ 2 + R ^ 2)
      < (2 * r * R) * Real.sqrt ((2 * r) ^ 2 + R ^ 2) :=
    mul_lt_mul_of_pos_left hroot hpos
  rw [div_lt_iff₀ hroot2]
  have hmul : 2 * (r * R / Real.sqrt (r ^ 2 + R ^ 2))
        * Real.sqrt ((2 * r) ^ 2 + R ^ 2)
      = 2 * r * R * (Real.sqrt ((2 * r) ^ 2 + R ^ 2)
          / Real.sqrt (r ^ 2 + R ^ 2)) := by
    field_simp [ne_of_gt hroot1]
  rw [hmul]
  have hratio : 1 < Real.sqrt ((2 * r) ^ 2 + R ^ 2) / Real.sqrt (r ^ 2 + R ^ 2) := by
    rw [one_lt_div hroot1]
    exact hroot
  nlinarith [mul_pos hpos (sub_pos.mpr hratio)]

end LinearSourceGain
