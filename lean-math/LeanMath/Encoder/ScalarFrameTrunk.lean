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

边界：只涉及有限维实内积与线性等距；不涉及优化动力学、GELU 的近似程度、
有限样本估计误差、谱条件数或训练收益。命题 5 以“精确等变”为前提，不能反过来
当作“pre-core 无损”的证据；真实主干不满足该前提（见 4 与 (10p) 的实测）。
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

end Witness

end ScalarFrameTrunk
