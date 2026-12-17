import Mathlib

/-! # Decoder hidden 源残差直通：h_out = h_decoder + α z_reader（DEV §2.2.194）

C601/C602：自然 caption 上 decoder hidden 的 own−other 源差异仅 .0056（source Z
.416 → reader Z .064 → hidden .0056）；推理期把 reader Z 直接加回 hidden 可把
源差异恢复到 .0686，但冻结 head 未适配。候选结构（α=0 逐位旧路径、opt-in）：

  h_out = h_decoder(z_reader) + α · z_reader.

本文件形式化最小代数边界：
1. `skip_zero_recovers`：α=0 时逐位恢复旧 decoder hidden；
2. `skip_diff_decomp`：两源差
   Δh_out = (h1 + α z1) − (h2 + α z2) = Δh + α Δz；
3. `skip_source_diff_norm_lb`：若基底 decoder 忽略源（Δh=0），则
   ‖Δh_out‖ = α‖Δz‖；一般情形下 ‖Δh_out‖ ≥ α‖Δz‖ − ‖Δh‖（反向三角）；
4. `skip_exact_when_base_ignores`：上述等式的精确版。

**不声称**：不证残差后 head 能读出、源消费/语义对齐、训练收益、泛化或收敛；
只证残差代数与源差异范数下界。改动需重新训练 head/decoder 适配（C602 推理期
插入使 CE 变差）。
-/

namespace DecoderSourceSkip

/-- 1. α=0 时逐位恢复旧 decoder hidden。 -/
theorem skip_zero_recovers {E : Type*} [AddCommMonoid E] [Module ℝ E]
    (h z : E) : h + (0 : ℝ) • z = h := by
  simp

/-- 2. 两源差的分解：`Δh_out = Δh + α Δz`。 -/
theorem skip_diff_decomp {E : Type*} [AddCommGroup E] [Module ℝ E]
    (h1 h2 z1 z2 : E) (α : ℝ) :
    (h1 + α • z1) - (h2 + α • z2) = (h1 - h2) + α • (z1 - z2) := by
  rw [smul_sub]
  abel

/-- 3. 源差异范数下界：`α‖Δz‖ − ‖Δh‖ ≤ ‖Δh_out‖`（α ≥ 0）。 -/
theorem skip_source_diff_norm_lb {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (h1 h2 z1 z2 : E) {α : ℝ} (hα : 0 ≤ α) :
    α * ‖z1 - z2‖ - ‖h1 - h2‖ ≤ ‖(h1 + α • z1) - (h2 + α • z2)‖ := by
  have hdecomp : (h1 + α • z1) - (h2 + α • z2) = (h1 - h2) + α • (z1 - z2) :=
    skip_diff_decomp h1 h2 z1 z2 α
  have hnorm : ‖α • (z1 - z2)‖ = α * ‖z1 - z2‖ := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hα]
  have htri : ‖α • (z1 - z2)‖ ≤
      ‖(h1 - h2) + α • (z1 - z2)‖ + ‖h1 - h2‖ := by
    have hsub := norm_sub_le ((h1 - h2) + α • (z1 - z2)) (h1 - h2)
    have hcancel : ((h1 - h2) + α • (z1 - z2)) - (h1 - h2) = α • (z1 - z2) := by
      abel
    rwa [hcancel] at hsub
  rw [hdecomp]
  linarith

/-- 4. 若基底 decoder 忽略源（h1=h2），源差异精确保留为 `α‖Δz‖`。 -/
theorem skip_exact_when_base_ignores {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (h z1 z2 : E) {α : ℝ} (hα : 0 ≤ α) :
    ‖(h + α • z1) - (h + α • z2)‖ = α * ‖z1 - z2‖ := by
  have hdiff : (h + α • z1) - (h + α • z2) = α • (z1 - z2) := by
    rw [smul_sub]
    abel
  rw [hdiff, norm_smul, Real.norm_eq_abs, abs_of_nonneg hα]

end DecoderSourceSkip
