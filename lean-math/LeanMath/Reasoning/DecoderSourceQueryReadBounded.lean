import Mathlib
import LeanMath.Reasoning.DecoderSourceQueryRead

/-!
# Decoder source cross-attention 有界去范数残差 logits（QCSR-BD，DEV §2.2.338）

A822 只读诊断显示 E077 的 raw-dot 通道（§2.2.337）因 `q_norm≈134`、`k_norm≈47.5`
产生 `rawdot_std≈443`（`cos_std≈0.41` 的 1168×），α=1 时 softmax 近乎 one-hot；
同时 argmax 偏向高范数 key（选择 key 范数约 2× 均值）。本文件形式化 A822 选出的
有界、去范数、query 条件化残差打分（`tanh_rms_debias`）：

  debias_j = (q · k_j) / (‖k_j‖ · √h),
  rho_qh   = RMS_{valid j}(debias_j),
  r_j      = tanh(debias_j / rho_qh),
  ℓ_j(α)   = cos(q̂, k̂_j) + α · r_j,   α ≥ 0

其中 `c_j = cos(q̂, k̂_j)`。α=0 逐位恢复 cosine logits；残差有界
`|r_j| < 1`，logits 满足 `|ℓ_j(α)| ≤ 1 + α`，因而任意两 token odds 比上界
`exp(2(1+α))`，不随 q/k 原始范数增长而爆炸；`debias_j` 对 key 范数缩放不变
（dot 与 ‖k_j‖ 同比例缩放），`r_j` 对 query 整体缩放不变（debias 与 rho 同比例
缩放），从而去除 E077 的尺度爆炸与 key-norm 偏置主因。

本文件证明有限代数边界：
1. `BD_alpha_zero`：α=0 恢复 cosine logits；
2. `BD_residual_abs_lt_one` / `BD_residual_scaled_abs_le` / `BD_logit_abs_le`：
   残差与 logits 的严格/显式界，抑制尺度爆炸；
3. `BD_prob_ratio_le`：任意两 token 概率比 ≤ `exp(2(1+α))`（与原始 q/k 范数无关）；
4. `BD_debias_scale_invariant` / `BD_residual_scale_invariant`：
   key 范数去偏置与 query 缩放不变性；
5. `BD_prob_pos` / `BD_prob_sum_one` / `BD_tie_invariant` / `BD_add_const_invariant` /
   `BD_prob_ratio_eq` / `BD_pair_order_iff` / `BD_message_between`：
   复用 QCSR softmax 凸组合、tie/平移不变、排序与消息凸包界。

不证明：真实 0.3B 训练收益、A822 前置门未全过（argmax_change≈基线）、
梯度范数/收敛、bf16/FP32 数值误差、mask/all-invalid 行实现细节、跨 seed 泛化；
这些由 CPU 测试、新数学/预注册与后续实验检验。
-/

namespace DecoderSourceQueryReadBounded

open Finset BigOperators
open DecoderSourceQueryRead
open InstanceContentBinding

noncomputable section

/-- 有界去范数残差 `r_j = tanh(debias_j / rho)`（值域 `(-1, 1)`）。 -/
noncomputable def bdResidual {ι : Type*} (debias : ι → ℝ) (rho : ℝ)
    (i : ι) : ℝ :=
  Real.tanh (debias i / rho)

/-- QCSR-BD logit：cosine 通道 `c` + `α` 乘有界残差 `r_j`。 -/
noncomputable def bdLogit {ι : Type*} (c debias : ι → ℝ) (rho α : ℝ)
    (i : ι) : ℝ :=
  qcsrLogit c (bdResidual debias rho) α i

/-- QCSR-BD softmax 权重（复用仓库已有 softmax 定义）。 -/
noncomputable def bdWeight {ι : Type*} [Fintype ι]
    (c debias : ι → ℝ) (rho α : ℝ) (i : ι) : ℝ :=
  qcsrWeight c (bdResidual debias rho) α i

/-- 1. α=0 恢复旧 cosine logits（逐位旧路径）。 -/
theorem BD_alpha_zero {ι : Type*} (c debias : ι → ℝ) (rho : ℝ) :
    bdLogit c debias rho 0 = c := by
  unfold bdLogit
  exact QCSR_alpha_zero c (bdResidual debias rho)

/-- 2a. 残差严格有界：`|tanh x| < 1`。 -/
theorem BD_residual_abs_lt_one {ι : Type*} (debias : ι → ℝ) (rho : ℝ)
    (i : ι) : |bdResidual debias rho i| < 1 := by
  unfold bdResidual
  exact Real.abs_tanh_lt_one (debias i / rho)

/-- 2b. 非负 α 缩放的残差绝对值不超过 α。 -/
theorem BD_residual_scaled_abs_le {ι : Type*} (debias : ι → ℝ)
    (rho α : ℝ) (i : ι) (hα : 0 ≤ α) :
    |α * bdResidual debias rho i| ≤ α := by
  rcases eq_or_lt_of_le hα with rfl | hpos
  · simp
  · rw [abs_mul, abs_of_nonneg hα]
    have h := mul_lt_mul_of_pos_left
      (BD_residual_abs_lt_one debias rho i) hpos
    simpa using le_of_lt h

/-- 2c. 若 cosine 通道 `|c_i|≤1`、`α≥0`，则 QCSR-BD logit 有界
`|ℓ_i(α)| ≤ 1 + α`（与 q/k 原始范数无关）。 -/
theorem BD_logit_abs_le {ι : Type*} (c debias : ι → ℝ) (rho α : ℝ)
    (hα : 0 ≤ α) (i : ι) (hc : |c i| ≤ 1) :
    |bdLogit c debias rho α i| ≤ 1 + α := by
  unfold bdLogit qcsrLogit
  calc |c i + α * bdResidual debias rho i|
      ≤ |c i| + |α * bdResidual debias rho i| := abs_add_le _ _
    _ ≤ 1 + α := by
        have hres := BD_residual_scaled_abs_le debias rho α i hα
        linarith

/-- 3. 概率比由 logit 差决定（分母正可约）。 -/
theorem BD_prob_ratio_eq {ι : Type*} [Fintype ι] [Nonempty ι]
    (c debias : ι → ℝ) (rho α : ℝ) (i j : ι) :
    bdWeight c debias rho α i / bdWeight c debias rho α j
      = Real.exp (bdLogit c debias rho α i
          - bdLogit c debias rho α j) := by
  unfold bdWeight bdLogit
  exact QCSR_prob_ratio_eq c (bdResidual debias rho) α i j

/-- 3′. 任意两 token 的概率比上界 `exp(2(1+α))`，不随 q/k 原始范数增长；
这是尺度爆炸抑制的 softmax 概率层结论。 -/
theorem BD_prob_ratio_le {ι : Type*} [Fintype ι] [Nonempty ι]
    (c debias : ι → ℝ) (rho α : ℝ) (hα : 0 ≤ α)
    (hc : ∀ i, |c i| ≤ 1) (i j : ι) :
    bdWeight c debias rho α i / bdWeight c debias rho α j
      ≤ Real.exp (2 * (1 + α)) := by
  rw [BD_prob_ratio_eq]
  apply Real.exp_le_exp.mpr
  have hi := BD_logit_abs_le c debias rho α hα i (hc i)
  have hj := BD_logit_abs_le c debias rho α hα j (hc j)
  have h1 := (abs_le.mp hi).2
  have h2 := (abs_le.mp hj).1
  linarith

/-- 4a. key 范数去偏置：dot 与 `‖k‖` 同乘非零标量 s 时 `debias` 不变
（key 范数整体放大不再放大打分）。 -/
theorem BD_debias_scale_invariant (dot knorm s : ℝ) (hs : s ≠ 0) :
    (s * dot) / (s * knorm) = dot / knorm := by
  by_cases hk : knorm = 0
  · simp [hk]
  · field_simp [hs, hk]

/-- 4b. query 整体缩放不变性：debias 与 rho 同乘非零 s 时残差自变量不变。 -/
theorem BD_ratio_scale_invariant (d rho s : ℝ) (hs : s ≠ 0) :
    (s * d) / (s * rho) = d / rho :=
  BD_debias_scale_invariant d rho s hs

/-- 4c. 因此残差 `r_j = tanh(debias_j / rho)` 对 debias 与 rho 的共同非零缩放不变。 -/
theorem BD_residual_scale_invariant (d rho s : ℝ) (hs : s ≠ 0) :
    Real.tanh ((s * d) / (s * rho)) = Real.tanh (d / rho) := by
  rw [BD_ratio_scale_invariant d rho s hs]

/-- 5a. softmax 权重严格为正（合法连续凸组合，不量化）。 -/
theorem BD_prob_pos {ι : Type*} [Fintype ι] [Nonempty ι]
    (c debias : ι → ℝ) (rho α : ℝ) (i : ι) :
    0 < bdWeight c debias rho α i := by
  unfold bdWeight
  exact QCSR_prob_pos c (bdResidual debias rho) α i

/-- 5b. softmax 权重和为 1。 -/
theorem BD_prob_sum_one {ι : Type*} [Fintype ι] [Nonempty ι]
    (c debias : ι → ℝ) (rho α : ℝ) :
    (∑ i : ι, bdWeight c debias rho α i) = 1 := by
  unfold bdWeight
  exact QCSR_prob_sum_one c (bdResidual debias rho) α

/-- 5c. 两 token 的 cosine 与残差同时相等时，对任意 α 概率相等。 -/
theorem BD_tie_invariant {ι : Type*} [Fintype ι] [Nonempty ι]
    (c debias : ι → ℝ) (rho α : ℝ) {i j : ι}
    (hc : c i = c j) (hr : bdResidual debias rho i = bdResidual debias rho j) :
    bdWeight c debias rho α i = bdWeight c debias rho α j := by
  unfold bdWeight
  exact QCSR_tie_invariant c (bdResidual debias rho) α hc hr

/-- 5d. 给全部 logits 加同一常量不改变 softmax 分布。 -/
theorem BD_add_const_invariant {ι : Type*} [Fintype ι] [Nonempty ι]
    (c debias : ι → ℝ) (rho α δ : ℝ) (i : ι) :
    softmaxAttnWeight (fun j => bdLogit c debias rho α j + δ) i
      = bdWeight c debias rho α i := by
  unfold bdWeight bdLogit
  exact QCSR_add_const_invariant c (bdResidual debias rho) α δ i

/-- 5e. 两 token 概率排序与 logit 差同号。 -/
theorem BD_pair_order_iff {ι : Type*} [Fintype ι] [Nonempty ι]
    (c debias : ι → ℝ) (rho α : ℝ) (i j : ι) :
    bdWeight c debias rho α i > bdWeight c debias rho α j
      ↔ bdLogit c debias rho α i > bdLogit c debias rho α j := by
  unfold bdWeight bdLogit
  exact QCSR_pair_order_iff c (bdResidual debias rho) α i j

/-- 5f. 消息 `Σ p_j v_j` 始终落在 V 的标量上下界内（凸包界不被 logit 破坏）。 -/
theorem BD_message_between {ι : Type*} [Fintype ι] [Nonempty ι]
    (c debias v : ι → ℝ) (rho α lo hi : ℝ)
    (hlo : ∀ j, lo ≤ v j) (hhi : ∀ j, v j ≤ hi) :
    lo ≤ (∑ j : ι, bdWeight c debias rho α j * v j)
      ∧ (∑ j : ι, bdWeight c debias rho α j * v j) ≤ hi := by
  unfold bdWeight
  exact QCSR_message_between c (bdResidual debias rho) v α lo hi hlo hhi

/-- 5g. 若残差 `r_i > r_j`，则 α 增大使 i 相对 j 的 odds 严格增大；
残差仍保留 query 条件化的相对优势通道（但被 tanh 饱和到有界范围）。 -/
theorem BD_odds_ratio_mono (ci cj ri rj α β : ℝ)
    (hr : rj < ri) (hαβ : α < β) :
    Real.exp ((ci + α * ri) - (cj + α * rj))
      < Real.exp ((ci + β * ri) - (cj + β * rj)) :=
  QCSR_odds_ratio_mono ci cj ri rj α β hr hαβ

end

end DecoderSourceQueryReadBounded
