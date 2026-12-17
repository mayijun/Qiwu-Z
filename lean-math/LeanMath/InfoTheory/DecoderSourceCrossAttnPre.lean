import Mathlib

/-! # Pre-decoder source cross-attention 残差（DEV §2.2.201）

候选 M4b：在 decoder 主干之前对输入 `z` 增加一条源 cross-attention 残差
`z' = z + γ_pre · m_pre(z, Z_source)`，随后进入 decoder 主干 `D`，再保留
原有 post-decoder 源 cross-attn `out = D z' + γ_post · m_post`。γ_pre=γ_post=0
时逐位恢复旧 decoder 路径。

本文件只证明有限代数边界：
1. `pre_post_zero_gate_recovers`：两条残差 gate=0 时恢复 `D z`；
2. `pre_post_linear_decomp`：主干线性时
   `D (z + γ_pre m_pre) + γ_post m_post = D z + γ_pre D m_pre + γ_post m_post`；
3. `pre_post_source_diff_bound`：线性主干下两源输出差的范数不超过
   `γ_pre ‖D (Δm_pre)‖ + γ_post ‖Δm_post‖`（三角上界）；
4. `pre_gate_nonzero_separates_source`：γ_pre≠0 且两源 pre message 不同时，
   送入 decoder 的输入必不同（源差异确实进入主干输入）。

**不声称**：不证 pre-cross-attn 能提升 CE/训练收敛/生成功效，也不证上下界紧；
`m_pre`/`m_post` 在实际模型中依赖 hidden（此处按固定 source message 抽象处理）。
-/

namespace DecoderSourceCrossAttnPre

open Finset BigOperators

/-- 1. 两条残差 gate=0 时逐位恢复旧 decoder 路径。 -/
theorem pre_post_zero_gate_recovers {E : Type*} [AddCommMonoid E] [Module ℝ E]
    (D : E → E) (z mpre mpost : E) :
    D (z + (0 : ℝ) • mpre) + (0 : ℝ) • mpost = D z := by
  simp

/-- 2. 线性主干下的 pre/post 残差展开。 -/
theorem pre_post_linear_decomp {E : Type*} [AddCommGroup E] [Module ℝ E]
    (D : E →ₗ[ℝ] E) (z mpre mpost : E) (gp gq : ℝ) :
    D (z + gp • mpre) + gq • mpost = D z + gp • D mpre + gq • mpost := by
  simp [map_add, map_smul]

/-- 3. 两源输出差的范数三角上界（线性主干 + fixed source messages）。 -/
theorem pre_post_source_diff_bound {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (D : E →ₗ[ℝ] E) (z mpre1 mpre2 mpost1 mpost2 : E)
    (gp gq : ℝ) (hgp : 0 ≤ gp) (hgq : 0 ≤ gq) :
    ‖(D (z + gp • mpre1) + gq • mpost1)
        - (D (z + gp • mpre2) + gq • mpost2)‖
      ≤ gp * ‖D (mpre1 - mpre2)‖ + gq * ‖mpost1 - mpost2‖ := by
  have hdecomp :
      (D (z + gp • mpre1) + gq • mpost1)
        - (D (z + gp • mpre2) + gq • mpost2)
      = gp • D (mpre1 - mpre2) + gq • (mpost1 - mpost2) := by
    have h1 : D (z + gp • mpre1) = D z + gp • D mpre1 := by
      rw [map_add, map_smul]
    have h2 : D (z + gp • mpre2) = D z + gp • D mpre2 := by
      rw [map_add, map_smul]
    have h3 : D (mpre1 - mpre2) = D mpre1 - D mpre2 := map_sub D mpre1 mpre2
    rw [h1, h2, h3, smul_sub, smul_sub]
    abel
  calc
    ‖(D (z + gp • mpre1) + gq • mpost1)
        - (D (z + gp • mpre2) + gq • mpost2)‖
        = ‖gp • D (mpre1 - mpre2) + gq • (mpost1 - mpost2)‖ := by rw [hdecomp]
    _ ≤ ‖gp • D (mpre1 - mpre2)‖ + ‖gq • (mpost1 - mpost2)‖ := by
          exact norm_add_le _ _
    _ = gp * ‖D (mpre1 - mpre2)‖ + gq * ‖mpost1 - mpost2‖ := by
          rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
              abs_of_nonneg hgp, abs_of_nonneg hgq]

/-- 4. γ_pre≠0 且两源 pre message 不同时，decoder 输入必不同。 -/
theorem pre_gate_nonzero_separates_source {E : Type*}
    [AddCommGroup E] [Module ℝ E] (z m1 m2 : E) {g : ℝ}
    (hg : g ≠ 0) (hm : m1 ≠ m2) :
    z + g • m1 ≠ z + g • m2 := by
  intro h
  have hsub : g • m1 = g • m2 := add_left_cancel h
  have hdiff : g • (m1 - m2) = 0 := by
    rw [smul_sub, sub_eq_zero]
    exact hsub
  have hzero : m1 - m2 = 0 := by
    rcases smul_eq_zero.mp hdiff with h' | h'
    · exact absurd h' hg
    · exact h'
  exact hm (sub_eq_zero.mp hzero)

end DecoderSourceCrossAttnPre
