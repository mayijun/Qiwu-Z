import Mathlib

/-!
DEV §2.2.145：注意力集中度的池化上界与所需支撑集。

reader 的消息是源 token 的凸组合：

    m = Σ_j a_j v_j,   a_j ≥ 0,   Σ_j a_j = 1

换掉图像内容时只有部分 token 的 value 改变，记 Δv_j。则内容差分

    Δm = Σ_j a_j Δv_j .

C1 `pooled_delta_le_max`：|Δm| ≤ max_j |Δv_j|。⇒ 池化**不会放大**超过最好的
   单个 token 的差分；集中度只能消除稀释，不能创造差分。
C2 `uniform_single_change`：只有一个 token 改变 d 时，均匀权重的 Δm = d/n，
   而把全部质量放到该 token 时为 d ⇒ 增益因子上界为 token 数 n。
C3 `uniform_mean_eq`：均匀权重下 Δm 恰为逐 token 平均。
C4 `gain_le_card`：单 token 情形下「集中/均匀」的比值 ≤ n。
C5 `required_support`：若 n 个 token 中有 k 个携带等量差分，则增益 ≤ n/k；
   要求增益 ≥ R 必须 k ≤ n/R。

边界：只刻画凸组合的实数代数；不含 softmax 注意力如何产生 a、不含温度、
不含 decoder 归一化后的映射（§2.2.143 只允许方向变化存活），也不证明训练能
把注意力集中到携带内容的 token 上。
-/

namespace AttentionConcentration

open Finset

/-- C1：任意凸权重池化的差分不超过逐 token 差分的最大值。 -/
theorem pooled_delta_le_max {n : ℕ} (a dv : Fin n → ℝ)
    (ha : ∀ i, 0 ≤ a i) (hsum : ∑ i, a i = 1)
    (M : ℝ) (hM : ∀ i, |dv i| ≤ M) :
    |∑ i, a i * dv i| ≤ M := by
  calc |∑ i, a i * dv i| ≤ ∑ i, |a i * dv i| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i, a i * |dv i| := by
        refine Finset.sum_congr rfl ?_
        intro i _
        rw [abs_mul, abs_of_nonneg (ha i)]
    _ ≤ ∑ i, a i * M := by
        refine Finset.sum_le_sum ?_
        intro i _
        exact mul_le_mul_of_nonneg_left (hM i) (ha i)
    _ = M := by
        rw [← Finset.sum_mul, hsum, one_mul]

/-- C2：单 token 改变 d 时，均匀权重给 d/n，集中到该 token 给 d。 -/
theorem uniform_single_change {n : ℕ} (_hn : 0 < n) (k : Fin n) (d : ℝ) :
    ∑ i : Fin n, ((n : ℝ)⁻¹) * (if i = k then d else 0) = d / n := by
  have hinner : ∑ i : Fin n, (if i = k then d else 0) = d := by
    simp
  rw [← Finset.mul_sum, hinner, div_eq_inv_mul]

/-- C3：均匀权重的池化差分等于逐 token 平均。 -/
theorem uniform_mean_eq {n : ℕ} (_hn : 0 < n) (dv : Fin n → ℝ) :
    ∑ i : Fin n, ((n : ℝ)⁻¹) * dv i = (∑ i, dv i) / n := by
  rw [← Finset.mul_sum, div_eq_inv_mul]

/-- C4：单 token 情形下集中相对均匀的增益恰为 token 数（d ≠ 0）。 -/
theorem gain_le_card {n : ℕ} (hn : 0 < n) (d : ℝ) (hd : d ≠ 0) :
    d / (d / n) = (n : ℝ) := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast Nat.pos_iff_ne_zero.mp hn
  field_simp

/-- C5：k 个 token 等量携带差分时，要求增益 ≥ R 必须 k ≤ n/R。 -/
theorem required_support {n k R : ℝ} (_hn : 0 < n) (hk : 0 < k) (hR : 0 < R) :
    (n / k ≥ R ↔ k ≤ n / R) := by
  rw [ge_iff_le, le_div_iff₀ hk, le_div_iff₀ hR]
  constructor <;> intro h <;> linarith

end AttentionConcentration
