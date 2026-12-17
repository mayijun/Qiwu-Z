import Mathlib

/-! # 解码器源消费的必要条件（DEV §2.2.187）

目标：把“下一步架构门槛是让 decoder 真正消费跨模态源 Z”写成可证伪的零集命题。

核心边界：

1. `output_eq_of_same_z`：若源观测 `s` 经 `Z` 映射 `E` 到同一个状态
   `E s = E s'`，则任何**只读 Z** 的确定性 decoder `D` 对两者给出完全相同输出。
   因此源必要性差（own−donor）为 0；decoder 容量/深度/非线性无法恢复 encoder→Z
   已经合并的信息。这是“所有跨模态信息经 Z”契约的直接后果。
2. `loss_gap_zero_of_same_z`：对任意只依赖 decoder 输出的损失 `L`，同 Z ⇒ 损失差为 0。
3. `loss_gap_zero_of_ignores_source`：若 decoder 在任务上忽略源（对所有源输出同一结果），
   则即使 Z 不同、损失差也为 0；⇒ **Z 不同只是可消费的必要条件，不是充分条件**。
4. `nonzero_gap_witness`：存在 Z 不同且 decoder 使用它时损失差不全为 0 的有限 witness，
   说明门禁不是恒零空命题。
5. `ne_z_of_readout_ne`：若某个（受保护）线性读出在 own/donor 上不同，则 Z 必然不同；
   把“坐标保护有区分度”与“Z 可区分源”联系起来，但不推出 decoder 会使用它。

**不声称**：不证明训练可学到该 decoder、不证明互联信息量或泛化、不证明任何具体
任务/模态、不证明保护坐标的语义正确性、不证明梯度非零或优化可达。
-/


namespace DecoderSourceUse

/-- 只读 Z 的确定性 decoder 无法区分映射到同一 Z 的两个源。 -/
theorem output_eq_of_same_z {S Z Q O : Type*} (E : S → Z) (D : Z → Q → O)
    {s s' : S} (h : E s = E s') (q : Q) : D (E s) q = D (E s') q := by
  rw [h]

/-- 同 Z 蕴含任意 decoder-output 损失的 own−donor 差为 0。 -/
theorem loss_gap_zero_of_same_z {S Z Q O : Type*} (E : S → Z) (D : Z → Q → O)
    (L : O → ℝ) {s s' : S} (h : E s = E s') (q : Q) :
    L (D (E s) q) - L (D (E s') q) = 0 := by
  rw [output_eq_of_same_z E D h q, sub_self]

/-- 若 decoder 对给定任务完全忽略源（输出与源无关），即使 Z 不同，损失差也为 0。 -/
theorem loss_gap_zero_of_ignores_source {S Z Q O : Type*} (E : S → Z) (D : Z → Q → O)
    (L : O → ℝ) (s0 : S)
    (hign : ∀ z q, D z q = D (E s0) q) (s s' : S) (q : Q) :
    L (D (E s) q) - L (D (E s') q) = 0 := by
  rw [hign (E s) q, hign (E s') q, sub_self]

/-- 非零 witness：存在 Z 不同、decoder 确实读取它且损失差不全为 0 的有限情形。
这里 `S = Fin 2`、`Z = Fin 2`、`Q = Unit`、`O = ℝ`、`L = id`。 -/
theorem nonzero_gap_witness :
    ∃ (E : Fin 2 → Fin 2) (D : Fin 2 → Unit → ℝ) (L : ℝ → ℝ) (s s' : Fin 2),
      E s ≠ E s' ∧ L (D (E s) ()) - L (D (E s') ()) ≠ 0 := by
  refine ⟨id, fun z _ => (z : ℝ), id, 0, 1, ?_, ?_⟩
  · decide
  · norm_num

/-- 若某读出 `r : Z → V` 在 own/donor 上不同，则两个 Z 状态必不同。 -/
theorem ne_z_of_readout_ne {S Z V : Type*} (E : S → Z) (r : Z → V) {s s' : S}
    (h : r (E s) ≠ r (E s')) : E s ≠ E s' := by
  intro hz
  exact h (by rw [hz])

end DecoderSourceUse
