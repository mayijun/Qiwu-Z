import Mathlib

/-! # 软 token 锚：位移界与读出传播（DEV §2.2.104）

对应 C360 候选机制：源 token 不再逐位冻结，而是在任务损失外加强二次锚
`λ ‖s − s⁰‖²`，只训练图像前端投影（`image_online.patch_embed.proj`），
SigLIP 视觉塔与共享 trunk 冻结。本文件只证两条代数事实：

* **S1（位移界）**：若驻点满足一阶平衡 `∇g(s) + 2λ(s−s⁰)=0` 且
  `‖∇g(s)‖ ≤ G`、`λ>0`，则 `‖s−s⁰‖ ≤ G/(2λ)`。λ→0 时界无界——软锚不提供
  免费约束。
* **S2（读出传播）**：若线性读出差满足 `|⟪u, s−s⁰⟫| ≤ C‖s−s⁰‖`，
  则 `|Δ logit| ≤ C·G/(2λ)`。

不验证：驻点存在性（Fermat 未形式化；S1 把一阶条件作为假设）、G 的可估性、
任务收益、优化收敛、秩/PR、软锚与 §2.2.96 硬锚的等价性。
-/

namespace SoftTokenAnchor

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- S1：一阶平衡 + 梯度有界 ⇒ 位移有界。 -/
theorem shift_le {s s0 grad : E} {lam G : ℝ} (hlam : 0 < lam)
    (hstat : grad + (2 * lam) • (s - s0) = 0) (hG : ‖grad‖ ≤ G) :
    ‖s - s0‖ ≤ G / (2 * lam) := by
  have h2 : (0 : ℝ) < 2 * lam := by positivity
  have hgrad : grad = (-(2 * lam)) • (s - s0) := by
    have h := eq_neg_of_add_eq_zero_left hstat
    simpa using h
  have hnorm : ‖grad‖ = (2 * lam) * ‖s - s0‖ := by
    rw [hgrad, norm_smul, Real.norm_eq_abs, abs_neg, abs_of_pos h2]
  rw [hnorm] at hG
  rw [le_div_iff₀ h2]
  linarith

/-- S2：软锚位移界传播到线性读出（`u` 为读出方向，例如 `Pᵀw`）。 -/
theorem readout_le {s s0 grad u : E} {lam G C : ℝ} (hlam : 0 < lam) (hC : 0 ≤ C)
    (hstat : grad + (2 * lam) • (s - s0) = 0) (hG : ‖grad‖ ≤ G)
    (hread : |⟪u, (s - s0)⟫_ℝ| ≤ C * ‖s - s0‖) :
    |⟪u, (s - s0)⟫_ℝ| ≤ C * (G / (2 * lam)) := by
  have hshift := shift_le hlam hstat hG
  exact le_trans hread (mul_le_mul_of_nonneg_left hshift hC)

/-- 一维见证：`G = 2λ` 时位移上界为 1；同式在 `λ→0` 时无界。 -/
theorem shift_witness (lam : ℝ) (hlam : 0 < lam) :
    ‖(-(2 * lam) : ℝ)‖ ≤ 2 * lam ∧ (2 * lam) / (2 * lam) = 1 := by
  constructor
  · rw [Real.norm_eq_abs, abs_neg, abs_of_pos (by positivity : (0 : ℝ) < 2 * lam)]
  · field_simp

end SoftTokenAnchor
