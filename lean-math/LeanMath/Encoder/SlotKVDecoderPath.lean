import Mathlib

/-!
# DEV §2.2.133：slot 专用 K/V 与 decoder 独立通路的有限代数核心

K1/K2：固定注意力权重时，逐 slot 的共享线性 V 映射可移出池化求和，因此
      零加权和差模仍然不可见；V 专用化本身不是源选择。
K3：逐 slot K 映射存在改变源打分的非平凡 witness。
D1：没有 slot→main 计算图边时，slot 参数不影响主损失（零导数的函数论模型）。
D2：零门控切断 slot 支路；单位门存在非零导数 witness。
D3：相同 reader 消息经任意确定性 decoder 后仍相同。
D4：SSM 的下一步依赖上一状态，attention mask 不能消除递归历史。

不证明：训练后注意力会分工、rank/检索/CE 改善、优化可达性、真实 autograd
每个参数非零、GPU/小 batch 收敛或任何语义/instance 结论。
-/

namespace SlotKVDecoderPath

open BigOperators

variable {N d : ℕ}

/-- K1：线性 V 映射与固定权重池化可交换。 -/
theorem valuePool_linear (w : Fin N → ℝ) (s : Fin N → Fin d → ℝ)
    (T : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ)) :
    (∑ j, w j • T (s j)) = T (∑ j, w j • s j) := by
  rw [map_sum]
  apply Finset.sum_congr rfl
  intro j _
  rw [map_smul]

/-- K2：若源差的加权和为零，任意线性 T 都无法使池化后的消息产生差异。 -/
theorem zeroWeightedDifference_invisible (w : Fin N → ℝ)
    (s δ : Fin N → Fin d → ℝ) (T : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ))
    (hδ : ∑ j, w j • δ j = 0) :
    (∑ j, w j • T (s j + δ j)) = ∑ j, w j • T (s j) := by
  classical
  calc
    (∑ j, w j • T (s j + δ j))
        = (∑ j, w j • T (s j)) + ∑ j, w j • T (δ j) := by
          simp only [map_add, smul_add]
          rw [Finset.sum_add_distrib]
    _ = (∑ j, w j • T (s j)) + T (∑ j, w j • δ j) := by
          rw [← valuePool_linear w δ T]
    _ = ∑ j, w j • T (s j) := by rw [hδ, map_zero, add_zero]

/-- K3 的两点源：+1 与 -1。 -/
def plusMinusSource (j : Fin 2) : ℝ := if j = 0 then 1 else -1

/-- 共享零 K 映射下两个源的 q·k 分数都为 0。 -/
theorem sharedK_scores_equal_zero (q : ℝ) :
    q * (0 : ℝ → ℝ) (plusMinusSource 0) = 0 ∧
    q * (0 : ℝ → ℝ) (plusMinusSource 1) = 0 := by
  simp

/-- K3：slot 专用恒等 K 给正、负两个源不同分数。
    这是存在性 witness，不是训练后注意力分工保证。 -/
theorem slotK_changesScore_witness :
    (1 : ℝ) * plusMinusSource 0 = 1 ∧
    (1 : ℝ) * plusMinusSource 1 = -1 := by
  simp [plusMinusSource]

/-- Q 替代构造的 query：(1,0)。 -/
def qWitness : Fin 2 → ℝ := ![1, 0]

/-- 两个 source key：(1,1) 与 (1,-1)。 -/
def kPlusWitness : Fin 2 → ℝ := ![1, 1]
def kMinusWitness : Fin 2 → ℝ := ![1, -1]

/-- 交换两个坐标的 slot Q 映射。 -/
def qSwapWitness (x : Fin 2 → ℝ) : Fin 2 → ℝ := ![x 1, x 0]

/-- Q 专用化的二维 witness：原 query 对两个 key 的分数同为 1；
    交换坐标后分数分别为正一和负一。Q 只需改写 r 个 query，不必展开 source K。 -/
theorem slotQ_changesScore_witness :
    qWitness ⬝ᵥ kPlusWitness = qWitness ⬝ᵥ kMinusWitness ∧
    qSwapWitness qWitness ⬝ᵥ kPlusWitness = 1 ∧
    qSwapWitness qWitness ⬝ᵥ kMinusWitness = -1 := by
  norm_num [qWitness, kPlusWitness, kMinusWitness, qSwapWitness,
    dotProduct, Fin.sum_univ_two]

/-- D1：主损失不读取 slot 支路时，改变 slot 参数不改变损失。
    `Lmain` 是主 decoder 输出的任意确定性函数。 -/
theorem noSlotEdge_loss_constant (Lmain : ℝ → ℝ) (h0 _θs _θs' : ℝ) :
    Lmain h0 = Lmain h0 := rfl

/-- D1 的导数形式：常数 slot 参数映射的差商为零。 -/
theorem noSlotEdge_zeroDeriv (Lmain : ℝ → ℝ) (h0 : ℝ) :
    HasDerivAt (fun _θs : ℝ => Lmain h0) 0 (0 : ℝ) := by
  simpa using (hasDerivAt_const (0 : ℝ) (Lmain h0))

/-- D2：门控为零时，主表示不依赖 slot 输出。 -/
def gatedSlot (h0 hs γ : ℝ) : ℝ := h0 + γ * hs

theorem zeroGate_cutsSlot (h0 hs : ℝ) : gatedSlot h0 hs 0 = h0 := by
  simp [gatedSlot]

/-- D2：门控为零时，slot 参数映射的导数为零。 -/
theorem zeroGate_zeroDeriv (h0 : ℝ) :
    HasDerivAt (fun hs : ℝ => gatedSlot h0 hs 0) 0 (0 : ℝ) := by
  simpa [gatedSlot] using (hasDerivAt_const (0 : ℝ) h0)

/-- D2：γ=1 的非零门控下，主表示对 slot 输出的导数为 1。 -/
theorem unitGate_deriv_witness (h0 : ℝ) :
    HasDerivAt (fun hs : ℝ => gatedSlot h0 hs 1) 1 (0 : ℝ) := by
  have h := (hasDerivAt_id (0 : ℝ)).add_const h0
  simpa [gatedSlot, add_comm] using h

/-- D2：receiver 输出权重 `w=0` 时，其输入侧首步导数为 `w=0`。
    注意这不表示对权重 `w` 自身的梯度也为零。 -/
theorem zeroOutputWeight_zeroInputDeriv (hs : ℝ) :
    HasDerivAt (fun x : ℝ => 0 * x) 0 hs := by
  simpa using (hasDerivAt_id hs).const_mul 0

/-- D3：相同 reader 消息经任意确定性 decoder 后仍相同。 -/
theorem decoder_equalMessages_sameOutput
    (D : (Fin N → Fin d → ℝ) → ℝ) {z z' : Fin N → Fin d → ℝ}
    (h : z = z') : D z = D z' := by
  rw [h]

/-- D4：一维 SSM 状态更新；`a` 保留上一状态，`b` 注入当前输入。 -/
def ssmStep (a hPrev b : ℝ) : ℝ := a * hPrev + b

/-- D4：只要 `a ≠ 0` 且两个历史状态不同，下一步状态就不同。
    因而只屏蔽当前 token 的 attention 边不能消除递归历史依赖。 -/
theorem ssmHistory_witness (b : ℝ) {a h h' : ℝ}
    (ha : a ≠ 0) (hh : h ≠ h') : ssmStep a h b ≠ ssmStep a h' b := by
  intro heq
  apply hh
  have : a * h = a * h' := by
    simpa [ssmStep] using heq
  exact mul_left_cancel₀ ha this

end SlotKVDecoderPath
