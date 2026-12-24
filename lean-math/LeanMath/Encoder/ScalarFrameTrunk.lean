import Mathlib

/-!
# 帧在共享主干输入端的可证边界（DEV §2.2.119 (10r)）

本文件给出“把正交帧移到主干输入端”这一结构的最小代数事实。它不证明训练收益，
只把“哪些组件与帧交换、哪些不交换、以及定帧力从哪来”写成可检查的命题。

1. `rms_norm_covariant`：标量增益 RMS 归一化与正交帧交换
   （`(‖ρx‖)⁻¹ • ρx = ρ ((‖x‖)⁻¹ • x)`）。
2. `ema_covariant`：若门控只依赖范数（旋转不变量）、输入整体旋转，则标量门控 EMA
   的状态也整体旋转。
3. `injective_readout_pins`：共用单射读出若在帧变换下不变，则帧必须是恒等
   （逐点版本；软目标只压主要分量）。
4. `relu_not_equivariant`：逐元素非线性不与一般正交帧交换的显式见证。
5. `precore_eq_postcore`：若主干精确等变，则“输入帧 + 输出反旋”等于“输出帧”，
   即 pre-core 与 post-core 函数等价。
6. `scalar_gate_invariant`：门控只依赖范数时，帧不改变门控值。
7. `rms_norm_eps_covariant`：带正 `eps` 的 RMS 归一化（`ScalarRMSNorm` 实现口径）
   仍与正交帧交换。
8. `scalar_gain_covariant`：标量增益与正交帧交换。
9. `layer_norm_not_covariant`：2 维显式见证表明 LayerNorm 的均值/方差归一化
   （即使无 eps、无逐维 affine）不与一般正交帧交换；破坏交换性的不只是逐维
   gain/bias，去均值本身已不满足一般 O(d) 等变（只有置换等变保留）。
10. `per_dim_rms_not_covariant`：即使不改均值，逐维 gain RMSNorm（主流 LLM
    的 `RMSNorm`，无中心化、无 bias）也因非标量 gain 不与一般正交帧交换；
    2 维见证 `x=(1,1), γ=(2,1), Q=rot90`。只有标量 gain 才保持帧交换。

边界：只涉及有限维实内积与线性等距；不涉及优化动力学、GELU 的近似程度、
有限样本估计误差、谱条件数或训练收益。命题 5 以“精确等变”为前提，不能反过来
当作“pre-core 无损”的证据；真实主干不满足该前提（见 4 与 (10p) 的实测）。
命题 9/10 只证一般正交帧不等变（2 维见证），不证 LayerNorm/per-dim RMSNorm
训练更差/更好，也不排除置换等变或带特定参数时的特殊情况。
-/

namespace ScalarFrameTrunk

open scoped InnerProductSpace

section Isometry

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 标量增益 RMS 归一化与正交帧交换：`(‖ρx‖)⁻¹ • ρx = ρ ((‖x‖)⁻¹ • x)`。 -/
theorem rms_norm_covariant (ρ : E ≃ₗᵢ[ℝ] E) (x : E) :
    (‖ρ x‖)⁻¹ • ρ x = ρ ((‖x‖)⁻¹ • x) := by
  rw [map_smul, ρ.norm_map]

/-- 门控只依赖范数 ⇒ 帧不改变门控值。 -/
theorem scalar_gate_invariant (ρ : E ≃ₗᵢ[ℝ] E) (g : ℝ → ℝ) (x : E) :
    g ‖ρ x‖ = g ‖x‖ := by
  rw [ρ.norm_map]

/-- 带正 `eps` 的 RMS 归一化（`ScalarRMSNorm` 的 `(mean(x²)+eps)^(-1/2)` 口径，
与 `(‖x‖²+eps)^(-1/2)` 同式）仍与正交帧交换。 -/
theorem rms_norm_eps_covariant (ρ : E ≃ₗᵢ[ℝ] E) (eps : ℝ) (x : E) :
    (Real.sqrt (‖ρ x‖ ^ 2 + eps))⁻¹ • ρ x =
      ρ ((Real.sqrt (‖x‖ ^ 2 + eps))⁻¹ • x) := by
  rw [map_smul, ρ.norm_map]

/-- 标量增益与正交帧交换。 -/
theorem scalar_gain_covariant (ρ : E ≃ₗᵢ[ℝ] E) (g : ℝ) (x : E) :
    g • ρ x = ρ (g • x) := by
  rw [map_smul]

/-- 标量门控 EMA 的状态递推。 -/
def emaState (a : ℕ → ℝ) (x : ℕ → E) : ℕ → E
  | 0 => 0
  | n + 1 => a n • emaState a x n + (1 - a n) • x n

/-- 门控不变 + 输入整体旋转 ⇒ EMA 状态整体旋转。 -/
theorem ema_covariant (ρ : E ≃ₗᵢ[ℝ] E) (a : ℕ → ℝ) (x : ℕ → E) :
    ∀ n, emaState a (fun k => ρ (x k)) n = ρ (emaState a x n) := by
  intro n
  induction n with
  | zero => simp [emaState]
  | succ n ih =>
      simp [emaState, ih, map_add, map_smul]

/-- 若主干精确等变，则“输入帧 + 输出反旋”等于“输出帧”：pre-core 与 post-core
在函数层面等价。 -/
theorem precore_eq_postcore (ρ : E ≃ₗᵢ[ℝ] E) (f : E → E)
    (hf : ∀ x, f (ρ x) = ρ (f x)) (x : E) :
    ρ.symm (f (ρ x)) = f x := by
  rw [hf, ρ.symm_apply_apply]

end Isometry

section Readout

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [AddCommGroup F] [Module ℝ F]

/-- 共用单射读出在帧变换下不变 ⇒ 帧只能是恒等（逐点版本）。 -/
theorem injective_readout_pins (W : E →ₗ[ℝ] F) (hW : Function.Injective W)
    (ρ : E ≃ₗᵢ[ℝ] E) (x : E) (h : W (ρ x) = W x) : ρ x = x :=
  hW h

end Readout

section Witness

/-- 90° 旋转（行向量约定：`p ↦ (-p₂, p₁)`）。 -/
def rot90 (p : ℝ × ℝ) : ℝ × ℝ := (-p.2, p.1)

/-- 逐元素 ReLU。 -/
def relu2 (p : ℝ × ℝ) : ℝ × ℝ := (max p.1 0, max p.2 0)

/-- 逐元素非线性（ReLU）不与 90° 正交帧交换的显式见证。 -/
theorem relu_not_equivariant :
    relu2 (rot90 (1, -1)) ≠ rot90 (relu2 (1, -1)) := by
  norm_num [relu2, rot90]

/-- 2 维去均值（LayerNorm 的中心化部分；无方差缩放、无 affine）。 -/
noncomputable def center2 (p : ℝ × ℝ) : ℝ × ℝ :=
  (p.1 - (p.1 + p.2) / 2, p.2 - (p.1 + p.2) / 2)

/-- 2 维 LayerNorm 对照函数（去均值后按 center 的 RMS 缩放，无 eps、无 affine）。 -/
noncomputable def layerNorm2 (p : ℝ × ℝ) : ℝ × ℝ :=
  let c := center2 p
  let sd := Real.sqrt ((c.1 ^ 2 + c.2 ^ 2) / 2)
  (c.1 / sd, c.2 / sd)

/-- 去均值本身不与一般正交帧交换的显式见证。 -/
theorem center_not_equivariant :
    center2 (rot90 (1, 0)) ≠ rot90 (center2 (1, 0)) := by
  norm_num [center2, rot90]

/-- LayerNorm（即使无 eps、无逐维 affine）不与一般正交帧交换：
`layerNorm2 (ρ (1,0)) ≠ ρ (layerNorm2 (1,0))`。 -/
theorem layer_norm_not_covariant :
    layerNorm2 (rot90 (1, 0)) ≠ rot90 (layerNorm2 (1, 0)) := by
  have hsqrt : Real.sqrt (1 / 4 : ℝ) = 1 / 2 := by
    rw [show (1 / 4 : ℝ) = (1 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  norm_num [layerNorm2, center2, rot90, hsqrt]

/-- 2 维逐维 gain RMSNorm（无中心化、无 eps、无 bias；γ=(2,1)）。 -/
noncomputable def perDimRMS2 (p : ℝ × ℝ) : ℝ × ℝ :=
  let r := Real.sqrt ((p.1 ^ 2 + p.2 ^ 2) / 2)
  (2 * p.1 / r, p.2 / r)

/-- 逐维 gain RMSNorm 不与一般正交帧交换的显式见证：
`x=(1,1), Q=rot90, γ=(2,1)`，`R_γ(Qx)=(-2,1) ≠ Q R_γ(x)=(-1,2)`。 -/
theorem per_dim_rms_not_covariant :
    perDimRMS2 (rot90 (1, 1)) ≠ rot90 (perDimRMS2 (1, 1)) := by
  have hsqrt : Real.sqrt (1 : ℝ) = 1 := Real.sqrt_one
  norm_num [perDimRMS2, rot90, hsqrt]

end Witness

end ScalarFrameTrunk
