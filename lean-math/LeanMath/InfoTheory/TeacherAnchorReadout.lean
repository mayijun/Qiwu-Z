import Mathlib

/-! # §2.2.156 T6 帧读出的函数类：帧不增信息

对应 `math/dev.md` §2.2.156 T6。教师锚定帧把 pooled `Z` 线性映到教师空间
`p = z W`（`W : Matrix (Fin m) (Fin d) ℝ`，本仓 `d = 1024`、`m = 768`）。

本文件只验证两条代数事实：

* `frame_readout_mem_linear`：任何帧读数 `z ↦ a ⬝ᵥ (W *ᵥ z)` 都是 `z` 上的一个线性
  泛函（`b = a ᵥ* W`）⇒ 帧读出的函数类包含于 `Z` 上的线性类，**不新增信息**；
* `frame_readout_blind_on_null` / `frame_readout_null_invariant`：若 `W` 有非零右零向量
  `w`（`W *ᵥ w = 0`），则所有帧读数在 `w` 方向上的取值恒为 0，且无法区分 `z` 与
  `z + c • w` ⇒ 秩亏的帧（`rank W ≤ m < d`）**丢掉**这些方向。

不验证：岭回归是否真的产生秩亏的 `W`（这是数值事实，见 C542 的 `rank W = 768`）、
检索指标、CSLS、语义内容或下游 reader/decoder 的可用性。
-/

open Matrix

namespace TeacherAnchorReadout

variable {d m : ℕ}

/-- **T6a**：帧读出就是 `Z` 上的线性泛函（取 `b = a ᵥ* W`）。 -/
theorem frame_readout_mem_linear (W : Matrix (Fin m) (Fin d) ℝ) (a : Fin m → ℝ) :
    ∃ b : Fin d → ℝ, ∀ z : Fin d → ℝ, a ⬝ᵥ (W *ᵥ z) = b ⬝ᵥ z :=
  ⟨a ᵥ* W, fun z => dotProduct_mulVec a W z⟩

/-- **T6b**：若 `w ≠ 0` 且 `W *ᵥ w = 0`，则泛函 `z ↦ w ⬝ᵥ z` 不是任何帧读数
（所有帧读数在 `w` 上取值为 0，而 `w ⬝ᵥ w > 0`）。 -/
theorem frame_readout_blind_on_null (W : Matrix (Fin m) (Fin d) ℝ) {w : Fin d → ℝ}
    (hw : w ≠ 0) (hker : W *ᵥ w = 0) :
    ∀ a : Fin m → ℝ, a ⬝ᵥ (W *ᵥ w) ≠ w ⬝ᵥ w := by
  have hself : w ⬝ᵥ w ≠ 0 := by
    simpa using (dotProduct_self_eq_zero (v := w)).not.mpr hw
  intro a
  rw [hker, dotProduct_zero]
  exact fun h => hself h.symm

/-- **T6b′**：帧读数对零空间方向不敏感——`z` 与 `z + c • w` 的读出恒相同。 -/
theorem frame_readout_null_invariant (W : Matrix (Fin m) (Fin d) ℝ) {w : Fin d → ℝ}
    (hker : W *ᵥ w = 0) (a : Fin m → ℝ) (z : Fin d → ℝ) (c : ℝ) :
    a ⬝ᵥ (W *ᵥ (z + c • w)) = a ⬝ᵥ (W *ᵥ z) := by
  simp [mulVec_add, mulVec_smul, hker]

end TeacherAnchorReadout
