import Mathlib

/-!
# DEV §2.2.135：slot 专用低秩输出投影的有限代数核心

P1：共享输出映射只看见共享输入；相同输入必得相同输出。
P2：逐 slot 的独立映射存在把同一标量输入映到不同值的 witness。
P3：非 slot 主行不被专用残差改写。

不证明：真实 attention/decoder 后 slots 仍可区分、秩提升、检索/语义收益、
训练可达性、低秩近似充分性，或任何 GPU/小 batch 收敛性质。
-/

namespace ReaderSlotProjection

open Matrix

variable {d : ℕ}

/-- P1：同一个共享线性映射在相同输入上不可区分两个 slot。 -/
theorem sharedMatrix_congr (W : Matrix (Fin d) (Fin d) ℝ)
    {h_i h_j : Fin d → ℝ} (h : h_i = h_j) :
    W.mulVec h_i = W.mulVec h_j := by
  rw [h]

/-- P1 标量版：共享函数对相同输入给出相同输出。 -/
theorem sharedScalar_same (W : ℝ → ℝ) {h_i h_j : ℝ} (h : h_i = h_j) :
    W h_i = W h_j := by
  rw [h]

/-- 第 i 个 slot 使用自己的映射 `W i`。 -/
def specificScalar (W : Fin 2 → ℝ → ℝ) (i : Fin 2) (h : ℝ) : ℝ :=
  W i h

/-- P2：两个独立映射可以把同一输入 `1` 映成 `0` 与 `1`。
    这是存在性 witness，不是训练后参数保证。 -/
theorem specificScalar_witness :
    specificScalar (fun i => if i = 0 then (fun _ => 0) else (fun x => x)) 0 1 = 0 ∧
    specificScalar (fun i => if i = 0 then (fun _ => 0) else (fun x => x)) 1 1 = 1 := by
  constructor <;> simp [specificScalar]

/-- P3：仅 slot 位置添加 delta；`isSlot=false` 的主行保持 `h`。 -/
def addSlotDelta (h delta : Fin d → ℝ) (isSlot : Bool) : Fin d → ℝ :=
  if isSlot then h + delta else h

theorem maskedSlot_main (h delta : Fin d → ℝ) :
    addSlotDelta h delta false = h := by
  simp [addSlotDelta]

theorem maskedSlot_apply (h delta : Fin d → ℝ) :
    addSlotDelta h delta true = h + delta := by
  simp [addSlotDelta]

end ReaderSlotProjection
