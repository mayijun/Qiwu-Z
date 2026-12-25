import Mathlib
import LeanMath.Encoder.SourceNecessity

/-! # 训练-评测查询协议错位：条件风险分解（DEV §2.2.305）

本文件只证明有限离散分布上的条件风险/互信息代数事实：

1. `protocol_gap_eq`：联合分布 `P(q,z,y)>0` 下，把「只看源 `z` 的最优预测器」
   （训练期为全 mask query 时能拟合的条件分布 `p(y|z)`）提升到评测输入后，
   与「同时看可见上下文 `q` 与源 `z` 的最优预测器」`p(y|q,z)` 的评测风险差恰好等于
   `∑_{q,z,y} P(q,z,y) log (P(q,z,y) p_Z(z) / (p_{QZ}(q,z) p_{ZY}(z,y)))`
   即条件互信息 `I(Y; Q | Z)`。
2. `protocol_gap_nonneg`：该风险差非负（逐 `z` 复用 `SourceNecessity.mutualInfo_nonneg`），
   因此全 mask query 训练在评测上下文可见时存在不可约的协议错位风险
   `I(Y; Q | Z) >= 0`。
3. `protocol_gap_zero_of_cond_indep`：若在给定源 `z` 下 `Y` 与 `Q` 条件独立，
   则协议差为 0（协议只有在上下文对目标有额外信息时才产生错位）。
4. `witness_gap_eq_log_two`：一个 2×2×2 显式见证（源含两个属性，查询选择报哪一个）
   中协议差恰为 `log 2`，说明该差在真实情形可以严格为正且不可忽略。

不证明：真实数据集上 `Q` 与 `Z` 的分布估计、模型有限步可达、优化动力学、泛化、
语义正确性或训练收益；也不声称所有 source token 都应依赖上下文。
-/

namespace ProtocolConditionalGap

open Finset
open scoped BigOperators

noncomputable section

variable {Q Z Y : Type*} [Fintype Q] [Fintype Z] [Fintype Y]
  [Nonempty Q] [Nonempty Z] [Nonempty Y]

/-- 源边际 `p_Z(z) = ∑_q ∑_y P(q,z,y)`。 -/
def pZ (P : Q → Z → Y → ℝ) (z : Z) : ℝ :=
  ∑ q, ∑ y, P q z y

/-- 查询-源边际 `p_{QZ}(q,z) = ∑_y P(q,z,y)`。 -/
def pQZ (P : Q → Z → Y → ℝ) (q : Q) (z : Z) : ℝ :=
  ∑ y, P q z y

/-- 源-目标边际 `p_{ZY}(z,y) = ∑_q P(q,z,y)`。 -/
def pZY (P : Q → Z → Y → ℝ) (z : Z) (y : Y) : ℝ :=
  ∑ q, P q z y

/-- 全条件预测器 `p(y|q,z)`（评测协议下可见上下文 query `Q` + 源 `Z`）。 -/
def condQZ (P : Q → Z → Y → ℝ) (q : Q) (z : Z) (y : Y) : ℝ :=
  P q z y / pQZ P q z

/-- 仅源条件预测器 `p(y|z)`（全 mask query 训练协议下可见的输入只有源 `Z`）。 -/
def condZ (P : Q → Z → Y → ℝ) (z : Z) (y : Y) : ℝ :=
  pZY P z y / pZ P z

/-- 预测器 `f` 在评测联合分布 `P` 下的负对数似然风险。 -/
def riskEval (P : Q → Z → Y → ℝ) (f : Q → Z → Y → ℝ) : ℝ :=
  -∑ q, ∑ z, ∑ y, P q z y * Real.log (f q z y)

/-- **P1（协议错位风险差恒等式）**：在全支撑正分布下，
`risk(condZ) − risk(condQZ)` 等于逐点对数比之和（即 `I(Y;Q|Z)`）。 -/
theorem protocol_gap_eq (P : Q → Z → Y → ℝ)
    (hP : ∀ q z y, 0 < P q z y) :
    riskEval P (fun q z y => condZ P z y) - riskEval P (condQZ P)
      = ∑ q, ∑ z, ∑ y, P q z y *
          Real.log (P q z y * pZ P z / (pQZ P q z * pZY P z y)) := by
  have hPz : ∀ z, 0 < pZ P z := fun z =>
    Finset.sum_pos (fun q _ =>
      Finset.sum_pos (fun y _ => hP q z y) Finset.univ_nonempty) Finset.univ_nonempty
  have hPqz : ∀ q z, 0 < pQZ P q z := fun q z =>
    Finset.sum_pos (fun y _ => hP q z y) Finset.univ_nonempty
  have hPzy : ∀ z y, 0 < pZY P z y := fun z y =>
    Finset.sum_pos (fun q _ => hP q z y) Finset.univ_nonempty
  have hterm : ∀ q z y,
      P q z y * Real.log (condQZ P q z y) - P q z y * Real.log (condZ P z y)
      = P q z y * Real.log (P q z y * pZ P z / (pQZ P q z * pZY P z y)) := by
    intro q z y
    have hlog : Real.log (condQZ P q z y) - Real.log (condZ P z y)
        = Real.log (P q z y * pZ P z / (pQZ P q z * pZY P z y)) := by
      have h1 : P q z y ≠ 0 := ne_of_gt (hP q z y)
      have h2 : pQZ P q z ≠ 0 := ne_of_gt (hPqz q z)
      have h3 : pZ P z ≠ 0 := ne_of_gt (hPz z)
      have h4 : pZY P z y ≠ 0 := ne_of_gt (hPzy z y)
      have hn : P q z y * pZ P z ≠ 0 := ne_of_gt (mul_pos (hP q z y) (hPz z))
      have hd : pQZ P q z * pZY P z y ≠ 0 := ne_of_gt (mul_pos (hPqz q z) (hPzy z y))
      unfold condQZ condZ
      rw [Real.log_div h1 h2, Real.log_div h4 h3,
          Real.log_div hn hd, Real.log_mul h1 h3, Real.log_mul h2 h4]
      ring
    calc
      P q z y * Real.log (condQZ P q z y) - P q z y * Real.log (condZ P z y)
          = P q z y * (Real.log (condQZ P q z y) - Real.log (condZ P z y)) := by ring
      _ = P q z y * Real.log (P q z y * pZ P z / (pQZ P q z * pZY P z y)) := by rw [hlog]
  unfold riskEval
  have hdiff : -(∑ q, ∑ z, ∑ y, P q z y * Real.log (condZ P z y))
      - -(∑ q, ∑ z, ∑ y, P q z y * Real.log (condQZ P q z y))
      = (∑ q, ∑ z, ∑ y, P q z y * Real.log (condQZ P q z y))
        - (∑ q, ∑ z, ∑ y, P q z y * Real.log (condZ P z y)) := by ring
  rw [hdiff]
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro q _
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro z _
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro y _
  exact hterm q z y

/-- **P2（协议错位风险非负）**：`I(Y;Q|Z) >= 0`，按 `z` 分解后逐项复用
`SourceNecessity.mutualInfo_nonneg`。 -/
theorem protocol_gap_nonneg (P : Q → Z → Y → ℝ)
    (hP : ∀ q z y, 0 < P q z y) :
    0 ≤ riskEval P (fun q z y => condZ P z y) - riskEval P (condQZ P) := by
  rw [protocol_gap_eq P hP]
  have hPz : ∀ z, 0 < pZ P z := fun z =>
    Finset.sum_pos (fun q _ =>
      Finset.sum_pos (fun y _ => hP q z y) Finset.univ_nonempty) Finset.univ_nonempty
  -- 固定 z 的归一化条件分布 `A_z(q,y) = P(q,z,y)/pZ(z)`。
  let Az : Z → Q → Y → ℝ := fun z q y => P q z y / pZ P z
  have hAz_pos : ∀ z q y, 0 < Az z q y := fun z q y =>
    div_pos (hP q z y) (hPz z)
  have hAz_sum : ∀ z, ∑ q, ∑ y, Az z q y = 1 := by
    intro z
    have hz : pZ P z ≠ 0 := ne_of_gt (hPz z)
    simp only [Az, ← Finset.sum_div]
    rw [show (∑ q, ∑ y, P q z y) = pZ P z from rfl, div_self hz]
  have hS : ∀ z q, SourceNecessity.pS (Az z) q = pQZ P q z / pZ P z := by
    intro z q
    unfold SourceNecessity.pS Az pQZ
    rw [← Finset.sum_div]
  have hT : ∀ z y, SourceNecessity.pT (Az z) y = pZY P z y / pZ P z := by
    intro z y
    unfold SourceNecessity.pT Az pZY
    rw [← Finset.sum_div]
  have hlogarg : ∀ z q y,
      Az z q y / (SourceNecessity.pS (Az z) q * SourceNecessity.pT (Az z) y)
        = P q z y * pZ P z / (pQZ P q z * pZY P z y) := by
    intro z q y
    rw [hS, hT]
    unfold Az
    have hz : pZ P z ≠ 0 := ne_of_gt (hPz z)
    have hqz : pQZ P q z ≠ 0 := by
      have := Finset.sum_pos (fun y' _ => hP q z y') Finset.univ_nonempty
      simpa [pQZ] using ne_of_gt this
    have hzy : pZY P z y ≠ 0 := by
      have := Finset.sum_pos (fun q' _ => hP q' z y) Finset.univ_nonempty
      simpa [pZY] using ne_of_gt this
    field_simp
  have hmi_nonneg : ∀ z, 0 ≤
      ∑ q, ∑ y, Az z q y *
        Real.log (Az z q y / (SourceNecessity.pS (Az z) q * SourceNecessity.pT (Az z) y)) := by
    intro z
    exact SourceNecessity.mutualInfo_nonneg (Az z) (hAz_pos z) (hAz_sum z)
  have hweighted : (0 : ℝ) ≤ ∑ z, pZ P z *
      (∑ q, ∑ y, Az z q y *
        Real.log (Az z q y / (SourceNecessity.pS (Az z) q * SourceNecessity.pT (Az z) y))) :=
    Finset.sum_nonneg (fun z _ =>
      mul_nonneg (le_of_lt (hPz z)) (hmi_nonneg z))
  refine le_trans hweighted ?_
  -- 把加权条件 MI 改写成目标三重和。
  have hrewrite : ∑ z, pZ P z *
      (∑ q, ∑ y, Az z q y *
        Real.log (Az z q y / (SourceNecessity.pS (Az z) q * SourceNecessity.pT (Az z) y)))
      = ∑ q, ∑ z, ∑ y, P q z y *
          Real.log (P q z y * pZ P z / (pQZ P q z * pZY P z y)) := by
    have h1 : ∀ z, pZ P z *
        (∑ q, ∑ y, Az z q y *
          Real.log (Az z q y /
            (SourceNecessity.pS (Az z) q * SourceNecessity.pT (Az z) y)))
        = ∑ q, ∑ y, P q z y *
          Real.log (P q z y * pZ P z / (pQZ P q z * pZY P z y)) := by
      intro z
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro q _
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro y _
      rw [hlogarg z q y]
      unfold Az
      have hz : pZ P z ≠ 0 := ne_of_gt (hPz z)
      field_simp
    rw [show ∑ z, pZ P z *
        (∑ q, ∑ y, Az z q y *
          Real.log (Az z q y /
            (SourceNecessity.pS (Az z) q * SourceNecessity.pT (Az z) y)))
        = ∑ z, ∑ q, ∑ y, P q z y *
          Real.log (P q z y * pZ P z / (pQZ P q z * pZY P z y)) from
      Finset.sum_congr rfl (fun z _ => h1 z)]
    rw [Finset.sum_comm]
  rw [hrewrite]

/-- **P3（条件独立时协议差为零）**：若 `P(q,z,y) p_Z(z) = p_{QZ}(q,z) p_{ZY}(z,y)`
   对所有 `q,z,y` 成立（`Y` 与 `Q` 在给定 `Z` 下条件独立），则协议差为 0。 -/
theorem protocol_gap_zero_of_cond_indep (P : Q → Z → Y → ℝ)
    (hP : ∀ q z y, 0 < P q z y)
    (hind : ∀ q z y, P q z y * pZ P z = pQZ P q z * pZY P z y) :
    riskEval P (fun q z y => condZ P z y) - riskEval P (condQZ P) = 0 := by
  rw [protocol_gap_eq P hP]
  apply Finset.sum_eq_zero
  intro q _
  apply Finset.sum_eq_zero
  intro z _
  apply Finset.sum_eq_zero
  intro y _
  have hPz : 0 < pZ P z :=
    Finset.sum_pos (fun q' _ =>
      Finset.sum_pos (fun y' _ => hP q' z y') Finset.univ_nonempty) Finset.univ_nonempty
  have hPqz : 0 < pQZ P q z :=
    Finset.sum_pos (fun y' _ => hP q z y') Finset.univ_nonempty
  have hPzy : 0 < pZY P z y :=
    Finset.sum_pos (fun q' _ => hP q' z y) Finset.univ_nonempty
  have hratio : P q z y * pZ P z / (pQZ P q z * pZY P z y) = 1 := by
    rw [hind q z y]
    have hd : pQZ P q z * pZY P z y ≠ 0 := ne_of_gt (mul_pos hPqz hPzy)
    exact div_self hd
  rw [hratio, Real.log_one, mul_zero]

/-- 显式 2×2×2 见证分布：`(q,z)` 均匀（各 1/4），`y = (q == z)`（确定）。
    - 给定 `z`，`q ↦ (q == z)` 是双射，故 `Y | Z` 为均匀 1/2；
    - 给定 `(q,z)`，`Y` 确定，故全条件预测风险为 0；
    - 仅源预测器（不知 `q`）在两个 `y` 上各 1/2，风险 `log 2`。 -/
def witnessP : Bool → Bool → Bool → ℝ :=
  fun q z y => if y = (q == z) then (1 / 4 : ℝ) else 0

/-- **P4（严格正协议差见证）**：见证分布下协议差恰为 `log 2`。 -/
theorem witness_gap_eq_log_two :
    riskEval witnessP (fun q z y => condZ witnessP z y)
      - riskEval witnessP (condQZ witnessP) = Real.log 2 := by
  have hPqz : ∀ q z, pQZ witnessP q z = 1 / 4 := by
    intro q z
    unfold pQZ witnessP
    cases q <;> cases z <;> simp
  have hPz : ∀ z, pZ witnessP z = 1 / 2 := by
    intro z
    unfold pZ
    rw [Fintype.sum_bool]
    change pQZ witnessP true z + pQZ witnessP false z = 1 / 2
    rw [hPqz, hPqz]
    norm_num
  have hPzy : ∀ z y, pZY witnessP z y = 1 / 4 := by
    intro z y
    unfold pZY witnessP
    cases z <;> cases y <;> simp
  have hcondZ : ∀ z y, condZ witnessP z y = 1 / 2 := by
    intro z y
    unfold condZ
    rw [hPzy, hPz]
    norm_num
  have hsumP : (∑ q, ∑ z, ∑ y, witnessP q z y) = 1 := by
    simp [witnessP]
    norm_num
  have hfactor : ∀ c : ℝ, (∑ q, ∑ z, ∑ y, witnessP q z y * c) = c := by
    intro c
    calc ∑ q, ∑ z, ∑ y, witnessP q z y * c
        = ∑ q, ∑ z, (∑ y, witnessP q z y) * c := by
          simp only [Finset.sum_mul]
      _ = ∑ q, (∑ z, ∑ y, witnessP q z y) * c := by
          simp only [Finset.sum_mul]
      _ = (∑ q, ∑ z, ∑ y, witnessP q z y) * c := by
          simp only [Finset.sum_mul]
      _ = 1 * c := by rw [hsumP]
      _ = c := one_mul c
  have hriskZ : riskEval witnessP (fun q z y => condZ witnessP z y)
      = -Real.log (1 / 2) := by
    unfold riskEval
    simp only [hcondZ]
    rw [hfactor]
  have hriskQZ : riskEval witnessP (condQZ witnessP) = 0 := by
    unfold riskEval
    have hzero : ∀ q z y, witnessP q z y * Real.log (condQZ witnessP q z y) = 0 := by
      intro q z y
      by_cases hy : y = (q == z)
      · have hw : witnessP q z y = 1 / 4 := by
          unfold witnessP
          simp [hy]
        have hc : condQZ witnessP q z y = 1 := by
          unfold condQZ
          rw [hPqz, hw]
          norm_num
        rw [hw, hc, Real.log_one, mul_zero]
      · have hw : witnessP q z y = 0 := by
          unfold witnessP
          simp [hy]
        rw [hw, zero_mul]
    simp [hzero]
  rw [hriskZ, hriskQZ]
  have hlog : Real.log (1 / 2 : ℝ) = -Real.log 2 := by
    rw [Real.log_div (by norm_num) (by norm_num : (2 : ℝ) ≠ 0), Real.log_one]
    ring
  rw [hlog]
  ring

end

end ProtocolConditionalGap
