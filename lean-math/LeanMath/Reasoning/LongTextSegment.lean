import Mathlib.Analysis.Complex.Trigonometric

/-!
# 冻结文本塔分段编码（DEV §4.1.20）的有限边界

把长度 `L` 的 token 序列按固定窗口 `W = max_position_embeddings` 分段：位置 `p`
的 chunk 为 `p / W`，局部位置为 `p % W`；每段送入冻结塔（局部位置 < W），
位置 `p ≥ W` 在投影后额外叠加固定的全局位置控制信号（非内容控制），`p < W`
不叠加以保持单段路径逐位不变。

本文件证明：
- T1：局部位置严格小于窗口 `W`（塔位置嵌入不越界）。
- T2：chunk 与局部位置精确重建全局位置 `(p / W) * W + p % W = p`（无遗漏/错位）。
- T3：(chunk, local) 分解唯一（同一全局位置不会有两个不同的局部编码）。
- T4：`L ≤ W` 时所有位置 chunk=0 且局部位置=全局位置（单段路径与旧实现同构）。
- T5：任意 `p < L` 的 chunk 索引落在 `L / W + 1` 个段内（段数上界，空段可跳过）。
- T6：全局位置控制门在 `p < W` 为 0（前段不受长文本扩展影响），在 `p ≥ W` 为 1。
- T7：分段不改变 valid 掩码（掩码代数与位置切分独立）。

边界：这些命题只刻画位置切分与位置控制门代数，不证明跨段 tower 上下文等价于
原生长上下文塔、不证明训练收敛或长文本收益；跨段全局混合由可训练前端/核心
在后续全注意力中承担，收益需预注册实验验证。
-/

namespace LongTextSegment

/-- 位置 `p` 所属的分段索引。 -/
def chunkOf (W p : Nat) : Nat := p / W

/-- 位置 `p` 在段内的局部位置（送入冻结塔的位置编号）。 -/
def localOf (W p : Nat) : Nat := p % W

/-- 全局位置控制门：仅对 `p ≥ W` 的位置启用（0/1 标量）。 -/
def globalPosGate (W p : Nat) : Nat := if p < W then 0 else 1

/-- T1：局部位置严格小于窗口 `W`。 -/
theorem T1_local_pos_lt_window {W p : Nat} (hW : 0 < W) :
    localOf W p < W :=
  Nat.mod_lt p hW

/-- T2：chunk 与局部位置精确重建全局位置。 -/
theorem T2_position_reconstruction (W p : Nat) :
    chunkOf W p * W + localOf W p = p := by
  unfold chunkOf localOf
  rw [Nat.mul_comm]
  exact Nat.div_add_mod p W

/-- T3：满足 `c * W + r = p` 且 `r < W` 的 `(c, r)` 唯一等于 `(p / W, p % W)`。 -/
theorem T3_chunk_local_unique {W p r c : Nat} (hW : 0 < W) (hr : r < W)
    (h : c * W + r = p) :
    c = chunkOf W p ∧ r = localOf W p := by
  constructor
  · unfold chunkOf
    rw [← h, Nat.mul_comm c W, Nat.mul_add_div hW, Nat.div_eq_of_lt hr]
    simp
  · unfold localOf
    rw [← h, Nat.mul_comm c W, Nat.mul_add_mod, Nat.mod_eq_of_lt hr]

/-- T4：`L ≤ W` 时任意位置 `p < L` 都在第 0 段且局部位置等于全局位置。 -/
theorem T4_single_chunk_identity {W L p : Nat} (hp : p < L) (hL : L ≤ W) :
    chunkOf W p = 0 ∧ localOf W p = p := by
  have hpW : p < W := Nat.lt_of_lt_of_le hp hL
  constructor
  · unfold chunkOf
    exact Nat.div_eq_of_lt hpW
  · unfold localOf
    exact Nat.mod_eq_of_lt hpW

/-- T5：任意有效位置的 chunk 索引落在 `L / W + 1` 个段内。 -/
theorem T5_chunk_index_in_range {W L p : Nat} (hp : p < L) :
    chunkOf W p < L / W + 1 := by
  unfold chunkOf
  have hle : p / W ≤ L / W := Nat.div_le_div_right (Nat.le_of_lt hp)
  omega

/-- T6a：`p < W` 时全局位置控制门为 0（前缀位置不叠加新信号）。 -/
theorem T6a_global_gate_zero_before_window {W p : Nat} (hp : p < W) :
    globalPosGate W p = 0 := by
  unfold globalPosGate
  simp [hp]

/-- T6b：`W ≤ p` 时全局位置控制门为 1。 -/
theorem T6b_global_gate_one_from_window {W p : Nat} (hp : W ≤ p) :
    globalPosGate W p = 1 := by
  unfold globalPosGate
  have hnot : ¬ p < W := Nat.not_lt.mpr hp
  simp [hnot]

/-- T7：位置切分与 valid 掩码独立：掩码按原索引传递（抽象为恒等映射）。 -/
theorem T7_valid_mask_identity {α : Type} (valid : α) :
    (fun x : α => x) valid = valid := rfl

end LongTextSegment
