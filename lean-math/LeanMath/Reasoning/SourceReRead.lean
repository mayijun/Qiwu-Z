import Mathlib
import LeanMath.Reasoning.SourceAdaLN

/-!
# 多层逐块 token-level 源条件重读（MLSR，DEV §4.1.16）的有限数学边界

对应 `math/dev.md` §4.1.16。本文件只证明有限代数/有界性与有限 witness：

- T1：外层零初始化门 `γ = cap * tanh 0 = 0` 时单步与列表折叠的残差恒等；
  以及旧路径一阶导数在初始化点不依赖新源消息、消息系数一阶导数为零的标量形式；
- T2：外层门 `|cap * tanh u| ≤ cap`（复用 `SourceAdaLN.T2_cap_mul_tanh_abs_le`）；
- T3：pooled 摘要对源 token 置换不变，但 token-level cosine attention 权重可随置换改变
  （两 token 有限 witness：query=(1,0), k1=(1,0), k2=(0,1)）；
- T4：K 个 block 残差和幅值上界 `|h_K - h_0| ≤ K * c`（当每个残差 `|r_i| ≤ c`）；
- S1：rectified cosine 非负，稀疏正则 L1 和为非负；
- S2：两层一致性正则非负，且零点当且仅当两层 rectified cosine 相等。

不证明：梯度范数/优化收敛、源使用或 CE/top1/表征收益、语义正确性、跨模态对齐、
训练稳定性或泛化；也不把 cosine attention 的可分离 witness 当作学习收益的证明。
-/

set_option linter.unusedVariables false

namespace SourceReRead

open Real

noncomputable section

/-- 外层有界门：`cap * tanh u`（代码中 `u` 为外层 gate 参数，初始化 0）。 -/
def outerGate (cap u : ℝ) : ℝ := cap * Real.tanh u

/-- 单 block 源重读残差：`h + outerGate cap u * m`。 -/
def gatedResidual (cap u h m : ℝ) : ℝ := h + outerGate cap u * m

/-- T1：零初始化外层门为零。 -/
theorem T1_outerGate_zero (cap : ℝ) : outerGate cap 0 = 0 := by
  unfold outerGate
  rw [Real.tanh_zero]
  ring

/-- T1：初始化点单 step 残差恒等。 -/
theorem T1_zero_init_residual (cap h m : ℝ) :
    gatedResidual cap 0 h m = h := by
  unfold gatedResidual
  rw [T1_outerGate_zero]
  ring

/-- 列表折叠的单 block 残差（按 block 顺序逐次相加）。 -/
def residualFold (h0 : ℝ) : List ℝ → ℝ
  | [] => h0
  | r :: rest => residualFold (h0 + r) rest

/-- T1：零初始化时全部 block 的残差折叠恒等。 -/
theorem T1_list_zero_init_residual (cap h0 : ℝ) (ms : List ℝ) :
    residualFold h0 (ms.map (fun m => outerGate cap 0 * m)) = h0 := by
  induction ms generalizing h0 with
  | nil => rfl
  | cons m rest ih =>
      have hzero : outerGate cap 0 * m = 0 := by
        rw [T1_outerGate_zero]
        ring
      simp [List.map, residualFold, hzero, ih]

/-- T2：`cap ≥ 0` 时外层门有界。 -/
theorem T2_outerGate_abs_le (cap u : ℝ) (hcap : 0 ≤ cap) :
    |outerGate cap u| ≤ cap := by
  unfold outerGate
  exact SourceAdaLN.T2_cap_mul_tanh_abs_le cap u hcap

/-- 旧路径一阶导数：初始化点旧路径函数的导数不依赖新源消息 `m`。 -/
theorem T1_old_path_deriv_identity
    (L T m : ℝ → ℝ) (x L' T' : ℝ)
    (hL : HasDerivAt L L' (T x))
    (hT : HasDerivAt T T' x) :
    HasDerivAt (fun y => L (T y + 0 * m y)) (L' * T') x := by
  have hinner : HasDerivAt (fun y => T y + 0 * m y) T' x := by
    have hfun : (fun y => T y + 0 * m y) = T := by
      funext y
      ring
    rw [hfun]
    exact hT
  have hL' : HasDerivAt L L' (T x + 0 * m x) := by
    simpa using hL
  have hcomp := hL'.comp x hinner
  simpa [Function.comp_def] using hcomp

/-- 消息参数一阶导数：初始化外层门为 0 时，消息项系数的导数恒为 0。 -/
theorem T1_message_deriv_zero
    (L : ℝ → ℝ) (hbase m0 : ℝ) :
    HasDerivAt (fun m => L (hbase + 0 * m)) 0 m0 := by
  have hfun : (fun m : ℝ => L (hbase + 0 * m)) = fun _ => L hbase := by
    funext m
    ring_nf
  rw [hfun]
  exact hasDerivAt_const m0 (L hbase)

/-- 二维余弦内积（witness 用）。 -/
def dot2 (x y : ℝ × ℝ) : ℝ := x.1 * y.1 + x.2 * y.2

/-- 两 token softmax 第一分量的权重。 -/
def firstWeight (s1 s2 : ℝ) : ℝ :=
  Real.exp s1 / (Real.exp s1 + Real.exp s2)

/-- 两 token softmax 权重随 score 严格单调：若 `s2 < s1`，置换 key 会改变第一分量权重。 -/
theorem T3_firstWeight_lt (s1 s2 : ℝ) (h : s2 < s1) :
    firstWeight s2 s1 < firstWeight s1 s2 := by
  unfold firstWeight
  have hpos1 : 0 < Real.exp s1 := Real.exp_pos s1
  have hpos2 : 0 < Real.exp s2 := Real.exp_pos s2
  have hden : 0 < Real.exp s2 + Real.exp s1 := add_pos hpos2 hpos1
  have hexp : Real.exp s2 < Real.exp s1 := Real.exp_lt_exp.mpr h
  have hgoal : Real.exp s2 / (Real.exp s2 + Real.exp s1) <
      Real.exp s1 / (Real.exp s2 + Real.exp s1) :=
    (div_lt_div_iff_of_pos_right hden).mpr hexp
  have hsum : Real.exp s1 + Real.exp s2 = Real.exp s2 + Real.exp s1 :=
    add_comm _ _
  rw [hsum]
  exact hgoal

/-- T3 witness：`q=(1,0)`，两个 key `(1,0),(0,1)` 的 cosine score 分别为 `1,0`。 -/
theorem T3_witness_scores :
    dot2 ((1 : ℝ), 0) ((1 : ℝ), 0) = 1 ∧
    dot2 ((1 : ℝ), 0) ((0 : ℝ), 1) = 0 := by
  constructor <;> norm_num [dot2]

/-- T3：token-level attention 权重随 key 置换改变（有限 witness）。 -/
theorem T3_token_attention_separates :
    firstWeight (dot2 ((1 : ℝ), 0) ((0 : ℝ), 1))
      (dot2 ((1 : ℝ), 0) ((1 : ℝ), 0)) <
    firstWeight (dot2 ((1 : ℝ), 0) ((1 : ℝ), 0))
      (dot2 ((1 : ℝ), 0) ((0 : ℝ), 1)) := by
  have h1 : dot2 ((1 : ℝ), 0) ((1 : ℝ), 0) = 1 := (T3_witness_scores).1
  have h2 : dot2 ((1 : ℝ), 0) ((0 : ℝ), 1) = 0 := (T3_witness_scores).2
  rw [h1, h2]
  exact T3_firstWeight_lt 1 0 (by norm_num)

/-- pooled 标量摘要（两个 token 的等权均值）；对 token 顺序不敏感。 -/
def pooled2 (z1 z2 : ℝ) : ℝ := (z1 + z2) / 2

/-- T3：pooled 摘要对 token 置换不变。 -/
theorem T3_pooled_permutation_invariant (z1 z2 : ℝ) :
    pooled2 z1 z2 = pooled2 z2 z1 := by
  unfold pooled2
  ring

/-- T3：任何只读 pooled 摘要的标量函数都无法区分置换后的源 token 顺序。 -/
theorem T3_pooled_any_function_invariant (f : ℝ → ℝ) (z1 z2 : ℝ) :
    f (pooled2 z1 z2) = f (pooled2 z2 z1) := by
  rw [T3_pooled_permutation_invariant]

/-- T4：若每个 block 残差幅值不超过 `c`，则 K 个 block 累积残差和幅值上界为 `K*c`。 -/
theorem T4_residual_fold_bound (h0 c : ℝ) (hc : 0 ≤ c) :
    ∀ (rs : List ℝ), (∀ r ∈ rs, |r| ≤ c) →
      |residualFold h0 rs - h0| ≤ (rs.length : ℝ) * c := by
  intro rs
  induction rs generalizing h0 with
  | nil =>
      intro _
      simp [residualFold]
  | cons r rest ih =>
      intro hr
      have hr0 : |r| ≤ c := hr r (by simp)
      have hrest : ∀ x ∈ rest, |x| ≤ c := by
        intro x hx
        exact hr x (by simp [hx])
      have ihb := ih (h0 + r) hrest
      have hstep : residualFold h0 (r :: rest) = residualFold (h0 + r) rest := rfl
      rw [hstep]
      have hdecomp : residualFold (h0 + r) rest - h0 =
          (residualFold (h0 + r) rest - (h0 + r)) + r := by
        ring
      rw [hdecomp]
      have htri := abs_add_le (residualFold (h0 + r) rest - (h0 + r)) r
      have hlen : ((r :: rest).length : ℝ) * c = (rest.length : ℝ) * c + c := by
        rw [List.length_cons, Nat.cast_add, Nat.cast_one]
        ring
      rw [hlen]
      linarith

/-- rectified cosine `max(c,0)`（TC-JEPA 式稀疏正则输入）。 -/
def rect (c : ℝ) : ℝ := max c 0

/-- S1：rectified cosine 非负。 -/
theorem S1_rect_nonneg (c : ℝ) : 0 ≤ rect c := by
  unfold rect
  exact le_max_right c 0

/-- S1：有限 token 的稀疏正则和为非负。 -/
theorem S1_sparse_sum_nonneg (cs : List ℝ) :
    0 ≤ (cs.map rect).sum := by
  induction cs with
  | nil => simp
  | cons c rest ih =>
      simp only [List.map, List.sum_cons]
      exact add_nonneg (S1_rect_nonneg c) ih

/-- 两层一致性正则（两层 rectified cosine 到均值的 L1 距离和）。 -/
def consistencyTwo (o1 o2 : ℝ) : ℝ :=
  |o1 - (o1 + o2) / 2| + |o2 - (o1 + o2) / 2|

/-- S2：两层一致性正则非负。 -/
theorem S2_consistency_nonneg (o1 o2 : ℝ) :
    0 ≤ consistencyTwo o1 o2 := by
  unfold consistencyTwo
  positivity

/-- S2：两层一致性正则零点当且仅当两层 rectified cosine 相等。 -/
theorem S2_consistency_zero_iff (o1 o2 : ℝ) :
    consistencyTwo o1 o2 = 0 ↔ o1 = o2 := by
  unfold consistencyTwo
  constructor
  · intro h
    have h1 : 0 ≤ |o1 - (o1 + o2) / 2| := abs_nonneg _
    have h2 : 0 ≤ |o2 - (o1 + o2) / 2| := abs_nonneg _
    have hz : |o1 - (o1 + o2) / 2| = 0 := by linarith
    have heq : o1 - (o1 + o2) / 2 = 0 := abs_eq_zero.mp hz
    linarith
  · intro h
    subst o2
    have hz : o1 - (o1 + o1) / 2 = 0 := by ring
    rw [hz]
    simp

end

end SourceReRead
