import Mathlib

/-!
# DEV §2.2.121 / C397 G0：extra readout slots 的接口与秩边界

本文件形式化 S1–S4 的有限结构核心：

- S1：任何 `Lq+r` 行的输出矩阵秩 ≤ `Lq+r`；`Fin (Lq+r)` 与 `Fin Lq ⊕ Fin r`
  两种行索引都给出同一上界。
- S2：接口层面 target-blind——slot 路径的 query 只接收 source，不接收 target；
  `slotOutWithTarget` 对 target 参数恒定。Lean 只能验证 API 形状，不能验证
  实现中的数据流；后者需代码审计。
- S3：`Lq+r` 行可以取到满行秩（单位矩阵 witness）。这是容量上界可达性的
  一般构造，不证明具体 cosine reader 会产生它。
- S4：在 valid mask 与输出行上做“追加”扩展时，前 `Lq` 行的值/mask 逐位不变；
  这是接口语义，不是对 reader 实际计算的归纳证明。

不证明：具体 reader 的秩可达性、训练收益、slots 非死行、注意力分工、GPU 收益、
或 decoder self-attention 不会让 slots 间接影响主行。
-/

namespace ReaderSlots

open Matrix

variable {S T Q O : Type*}

/-! ## S1：行数上界 -/

/-- S1：`Lq ⊕ r` 行的输出矩阵秩 ≤ `Lq+r`。 -/
theorem slot_rank_bound (Lq r d : ℕ)
    (A : Matrix (Fin Lq ⊕ Fin r) (Fin d) ℝ) :
    A.rank ≤ Lq + r := by
  simpa [Fintype.card_sum, Fintype.card_fin] using Matrix.rank_le_card_height A

/-- S1（`Fin (Lq+r)` 行索引版本）。 -/
theorem slot_rank_bound_fin (Lq r d : ℕ)
    (A : Matrix (Fin (Lq + r)) (Fin d) ℝ) :
    A.rank ≤ Lq + r := by
  simpa [Fintype.card_fin] using Matrix.rank_le_card_height A

/-! ## S3：满行秩 witness -/

/-- S3：`Lq+r` 行可以取到秩 `Lq+r`（单位矩阵）。 -/
theorem full_rank_slot_witness (Lq r : ℕ) :
    ∃ A : Matrix (Fin (Lq + r)) (Fin (Lq + r)) ℝ, A.rank = Lq + r := by
  refine ⟨1, ?_⟩
  rw [Matrix.rank_one, Fintype.card_fin]

/-! ## S2：slot 路径的 target-blind 接口 -/

/-- 两条读取路径：main query 可看 target，slot query 只看 source。 -/
structure ReaderPaths (Source Target Query Output : Type*) where
  mainQuery : Source → Target → Query
  slotQuery : Source → Query
  read : Query → Source → Output

/-- main 路径：query 可以依赖 target。 -/
def mainOut (I : ReaderPaths S T Q O) (s : S) (y : T) : O :=
  I.read (I.mainQuery s y) s

/-- slot 路径：query 只依赖 source。 -/
def slotOut (I : ReaderPaths S T Q O) (s : S) : O :=
  I.read (I.slotQuery s) s

/-- 显式把 target 传进 slot 路径也不会改变输出；接口层 target-blind。 -/
def slotOutWithTarget (I : ReaderPaths S T Q O) (s : S) (_y : T) : O :=
  slotOut I s

/-- S2：改变 target 不改变 slot 输出（定义层）。 -/
theorem slotOutWithTarget_eq (I : ReaderPaths S T Q O) (s : S) (y y' : T) :
    slotOutWithTarget I s y = slotOutWithTarget I s y' := rfl

/-! ## S4：valid mask 与行扩展 -/

/-- S4：在 `L` 个主 valid 位后追加 `r` 个恒 valid 的 slot 位。 -/
def extendValid {L r : ℕ} (main : Fin L → Bool) : Fin (L + r) → Bool :=
  Fin.append main (fun _ => true)

/-- S4：扩展后前 `L` 位的 valid 与原 mask 逐位相同。 -/
theorem extendValid_main {L r : ℕ} (main : Fin L → Bool) (i : Fin L) :
    extendValid main (Fin.castAdd r i) = main i := by
  simp [extendValid, Fin.append_left]

/-- S4：追加的 `r` 个 slot 位恒 valid。 -/
theorem extendValid_slot {L r : ℕ} (main : Fin L → Bool) (i : Fin r) :
    extendValid main (Fin.natAdd L i) = true := by
  simp [extendValid, Fin.append_right]

/-- S4：把 slot 行追加到主输出矩阵后面。 -/
def appendRows {L r d : ℕ} (main : Matrix (Fin L) (Fin d) ℝ)
    (slots : Matrix (Fin r) (Fin d) ℝ) : Matrix (Fin (L + r)) (Fin d) ℝ :=
  fun i j => Fin.addCases (motive := fun _ => ℝ)
    (fun i => main i j) (fun i => slots i j) i

/-- S4：追加后主行的值逐位不变。 -/
theorem appendRows_main {L r d : ℕ} (main : Matrix (Fin L) (Fin d) ℝ)
    (slots : Matrix (Fin r) (Fin d) ℝ) (i : Fin L) (j : Fin d) :
    appendRows main slots (Fin.castAdd r i) j = main i j := by
  simp [appendRows, Fin.addCases_left]

/-- S4：追加行的值来自 slots。 -/
theorem appendRows_slot {L r d : ℕ} (main : Matrix (Fin L) (Fin d) ℝ)
    (slots : Matrix (Fin r) (Fin d) ℝ) (i : Fin r) (j : Fin d) :
    appendRows main slots (Fin.natAdd L i) j = slots i j := by
  simp [appendRows, Fin.addCases_right]

/-- S4（固定长度 pad 模式）：把 slot 位并进 valid，不增加张量长度。 -/
def padSlotValid {L : ℕ} (main slots : Fin L → Bool) : Fin L → Bool :=
  fun i => main i || slots i

/-- pad 模式：非 slot 位置保持原 valid。 -/
theorem padSlotValid_of_not_slot {L : ℕ} (main slots : Fin L → Bool)
    (i : Fin L) (h : slots i = false) : padSlotValid main slots i = main i := by
  simp [padSlotValid, h]

/-- pad 模式：slot 位置恒 valid。 -/
theorem padSlotValid_slot {L : ℕ} (main slots : Fin L → Bool)
    (i : Fin L) (h : slots i = true) : padSlotValid main slots i = true := by
  simp [padSlotValid, h]

end ReaderSlots
