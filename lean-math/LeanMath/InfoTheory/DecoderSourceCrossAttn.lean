import Mathlib

/-! # Decoder source cross-attention 残差（DEV §2.2.198）

自然 caption 上 C601–C605 表明 reader/hidden 源残差不足以让 LM head 消费源；
候选 M4：decoder hidden（目标 query）直接对图像源 Z token 做 cross-attention，
残差写回 `h_out = h + γ · m(h, Z_source)`（γ=0 恢复旧 decoder 路径）。

本文件只证明有限代数边界：
1. `ca_zero_gate_recovers`：γ=0 时逐位恢复旧 hidden（旧路径 opt-in 关闭等价）；
2. `ca_diff_decomp`：两源差的分解
   `Δh_out = Δh + γ Δm`；
3. `ca_source_diff_norm_lb`：γ≥0 时 `γ‖Δm‖−‖Δh‖ ≤ ‖Δh_out‖`（反向三角）；
4. `ca_message_const_of_values_const`：有限归一化权重下，若所有有效 source value
   都相同，则 attention message 恒等于该 value（keys/权重不能凭空制造源差异）；
5. `ca_same_message_same_output`：两源产生同一 message 时，任意下游读出输出相同。

**不声称**：不证 softmax 权重实际归一/非负（实现由 SDPA/掩码保证，本文件只证
加权和的代数）、不证训练会学到源消费/语义对齐/收敛/泛化，也不证梯度非零。
-/

namespace DecoderSourceCrossAttn

open Finset BigOperators

/-- 1. γ=0 时逐位恢复旧 decoder hidden。 -/
theorem ca_zero_gate_recovers {E : Type*} [AddCommMonoid E] [Module ℝ E]
    (h m : E) : h + (0 : ℝ) • m = h := by
  simp

/-- 1′. 对任意下游读出 `g`，γ=0 时输出与旧 hidden 完全相同。 -/
theorem ca_zero_gate_output {E O : Type*} [AddCommMonoid E] [Module ℝ E]
    (g : E → O) (h m : E) : g (h + (0 : ℝ) • m) = g h := by
  simp

/-- 2. 两源差的分解：`Δh_out = Δh + γ Δm`。 -/
theorem ca_diff_decomp {E : Type*} [AddCommGroup E] [Module ℝ E]
    (h1 h2 m1 m2 : E) (γ : ℝ) :
    (h1 + γ • m1) - (h2 + γ • m2) = (h1 - h2) + γ • (m1 - m2) := by
  rw [smul_sub]
  abel

/-- 3. 源差异范数下界：`γ‖Δm‖ − ‖Δh‖ ≤ ‖Δh_out‖`（γ ≥ 0）。 -/
theorem ca_source_diff_norm_lb {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (h1 h2 m1 m2 : E) {γ : ℝ} (hγ : 0 ≤ γ) :
    γ * ‖m1 - m2‖ - ‖h1 - h2‖ ≤ ‖(h1 + γ • m1) - (h2 + γ • m2)‖ := by
  have hdecomp : (h1 + γ • m1) - (h2 + γ • m2) = (h1 - h2) + γ • (m1 - m2) :=
    ca_diff_decomp h1 h2 m1 m2 γ
  have hnorm : ‖γ • (m1 - m2)‖ = γ * ‖m1 - m2‖ := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hγ]
  have htri : ‖γ • (m1 - m2)‖ ≤
      ‖(h1 - h2) + γ • (m1 - m2)‖ + ‖h1 - h2‖ := by
    have hsub := norm_sub_le ((h1 - h2) + γ • (m1 - m2)) (h1 - h2)
    have hcancel : ((h1 - h2) + γ • (m1 - m2)) - (h1 - h2) = γ • (m1 - m2) := by
      abel
    rwa [hcancel] at hsub
  rw [hdecomp]
  linarith

/-- 有限归一化权重下的加权 message。 -/
def weightedMessage {n : ℕ} (w v : Fin n → ℝ) : ℝ :=
  ∑ i, w i * v i

/-- 4. 所有 value 恒等于 `c` 且权重和为 1 时，message 恒等于 `c`（与 keys/权重无关）。 -/
theorem ca_message_const_of_values_const {n : ℕ}
    (w v : Fin n → ℝ) (c : ℝ)
    (hsum : ∑ i, w i = 1) (hv : ∀ i, v i = c) :
    weightedMessage w v = c := by
  unfold weightedMessage
  simp_rw [hv]
  rw [← Finset.sum_mul]
  simp [hsum]

/-- 5. 两源产生同一 message 时，任意下游函数输出相同。 -/
theorem ca_same_message_same_output {E O : Type*} [SMul ℝ E] [Add E]
    (g : E → O) (h : E) (m1 m2 : E) (γ : ℝ) (hm : m1 = m2) :
    g (h + γ • m1) = g (h + γ • m2) := by
  rw [hm]

end DecoderSourceCrossAttn
