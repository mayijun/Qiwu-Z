import Mathlib
import LeanMath.Encoder.TokenClozeReadout

/-! # 集合值文本锚 MIL：logsumexp 界、重复激励与覆盖证书（DEV §2.2.114）

对应 C315/C338 的下一步机制：文本锚 `W`（166 个视觉词，冻结）给出逐词语义轴；
图像 Z 是 token 集合 `z_1..z_S`。逐词分数 `a_{j,c} = cos(W_c, z_j)/τ`，集合值
损失对每个词取 token 上的 logsumexp：

`L_mil = -(1/|C|) Σ_{c∈C} log Σ_j exp(a_{j,c})`。

本文件只证有限代数核心：

1. M1（存在性下界）：任一 token 的分数 ≤ 该词的 logsumexp；
2. M2（一致性上界）：所有分数 ≤ M ⇒ logsumexp ≤ M + log S；
3. M3（梯度支撑）：token softmax 权重严格为正且和为 1（复用 `TokenClozeReadout`）；
4. M4（置换不变）：token 重排不改变损失；
5. M5（重复激励）：两个 token 的 logsumexp 不超过“把最大 token 复制一份”的值；
   并给出 max 代理下“同一逐词最大值、不同 token 使用”的见证；
6. M6（覆盖 hinge 零集）：`max(γ-u,0)=0 ↔ u ≥ γ`；
7. M8（可辨识性反例）：若存在与图像无关的固定 token 集合覆盖所有锚词（每词有
   token 分数 ≥ κ），则任意 caption 的 MIL 损失都 ≤ -κ——固定覆盖解与 caption
   无关地近最优，presence-only 目标不强迫图像条件化。

不验证：真实数据上 `I(z;y)>0`、cosine 可达性、锚相干性对塌缩的定量影响、
优化收敛、instance 对齐、decoder/生成收益。M5 的见证是**抽象分数矩阵**见证，
不是 cosine 锚的几何可实现性证明；后者在 §2.2.114 以锚相干界 prose 给出。
M8 的覆盖数（166 词在 κ=.70 下需 61 个固定方向）是 DEV §2.2.114 的数值见证。
-/

namespace SetValuedMIL

set_option linter.unusedSectionVars false

open scoped BigOperators

variable {ι κ : Type*} [Fintype ι] [Nonempty ι] [Fintype κ]

/-- 未归一化逐词 MIL 分数：`milScore a c = log Σ_j exp (a j c)`。 -/
noncomputable def milScore (a : ι → κ → ℝ) (c : κ) : ℝ :=
  Real.log (∑ j, Real.exp (a j c))

/-- M1：任一 token 的分数不超过该词的 logsumexp（存在性下界）。 -/
theorem le_milScore (a : ι → κ → ℝ) (c : κ) (j : ι) :
    a j c ≤ milScore a c := by
  unfold milScore
  rw [← Real.log_exp (a j c)]
  apply Real.log_le_log (Real.exp_pos _)
  exact Finset.single_le_sum
    (fun i _ => (Real.exp_pos (a i c)).le) (Finset.mem_univ j)

/-- M2：若所有 token 分数 ≤ M，则 `milScore ≤ M + log |ι|`。 -/
theorem milScore_le_add_log (a : ι → κ → ℝ) (c : κ) (M : ℝ)
    (h : ∀ j, a j c ≤ M) :
    milScore a c ≤ M + Real.log (Fintype.card ι) := by
  unfold milScore
  have hsum : (∑ j, Real.exp (a j c)) ≤ ∑ _j : ι, Real.exp M :=
    Finset.sum_le_sum (fun j _ => Real.exp_le_exp.mpr (h j))
  have hcard : (∑ _j : ι, Real.exp M) = (Fintype.card ι : ℝ) * Real.exp M := by
    simp [Finset.sum_const, nsmul_eq_mul]
  have hpos : 0 < (∑ j, Real.exp (a j c)) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  have hcardpos : 0 < (Fintype.card ι : ℝ) := by
    exact_mod_cast Fintype.card_pos_iff.mpr inferInstance
  have hlog : Real.log (∑ j, Real.exp (a j c)) ≤
      Real.log ((Fintype.card ι : ℝ) * Real.exp M) := by
    apply Real.log_le_log hpos
    exact hsum.trans_eq hcard
  calc
    Real.log (∑ j, Real.exp (a j c))
        ≤ Real.log ((Fintype.card ι : ℝ) * Real.exp M) := hlog
    _ = Real.log (Fintype.card ι) + M := by
      rw [Real.log_mul (ne_of_gt hcardpos) (ne_of_gt (Real.exp_pos M)),
        Real.log_exp]
    _ = M + Real.log (Fintype.card ι) := by ring

/-- M4：token 置换不改变逐词 MIL 分数。 -/
theorem milScore_perm (a : ι → κ → ℝ) (e : ι ≃ ι) (c : κ) :
    milScore (fun j => a (e j)) c = milScore a c := by
  unfold milScore
  congr 1
  simpa using Equiv.sum_comp e (fun j => Real.exp (a j c))

/-- M5a：两个 token 的 logsumexp 不超过“把最大 token 复制一份”的值。
即未归一化 MIL 对复制当前最优 token 有严格或非严格的正激励。 -/
theorem lse_two_le_duplicate {a b : ℝ} (h : b ≤ a) :
    Real.log (Real.exp b + Real.exp a) ≤ Real.log 2 + a := by
  have h2 : Real.exp b + Real.exp a ≤ 2 * Real.exp a := by
    have : Real.exp b ≤ Real.exp a := Real.exp_le_exp.mpr h
    linarith
  have hpos : 0 < Real.exp b + Real.exp a := by positivity
  calc
    Real.log (Real.exp b + Real.exp a) ≤ Real.log (2 * Real.exp a) :=
      Real.log_le_log hpos h2
    _ = Real.log 2 + a := by
      rw [Real.log_mul (by norm_num) (ne_of_gt (Real.exp_pos a)), Real.log_exp]

/-- 两个 token 上的逐词最大值。 -/
def wordMax2 (a : Fin 2 → ℝ) : ℝ := max (a 0) (a 1)

/-- 见证 A：token 0 只服务词 0，token 1 只服务词 1。 -/
def witnessA (j c : Fin 2) : ℝ := if j = c then 1 else 0

/-- 见证 B：两个 token 对两个词都取最大值（复制最优 token）。 -/
def witnessB (_j _c : Fin 2) : ℝ := 1

/-- M5b：A 与 B 的逐词最大值相同，但 A 的两个词由不同 token 承担，B 的两个
token 都复制了最优值。因此 max 代理（以及任何只看逐词最大值的损失）不能区分
“集合覆盖”与“单 token 复制”；需要覆盖/秩守卫。 -/
theorem max_surrogate_duplication_witness :
    wordMax2 (fun j => witnessA j 0) = wordMax2 (fun j => witnessB j 0) ∧
    wordMax2 (fun j => witnessA j 1) = wordMax2 (fun j => witnessB j 1) ∧
    witnessA 0 0 = 1 ∧ witnessA 1 0 = 0 ∧
    witnessB 0 0 = 1 ∧ witnessB 1 0 = 1 := by
  norm_num [wordMax2, witnessA, witnessB]

/-- M6：覆盖 hinge 的零集就是 `u ≥ γ`。 -/
theorem coverage_hinge_zero_iff (γ u : ℝ) :
    max (γ - u) 0 = 0 ↔ γ ≤ u := by
  constructor
  · intro h
    by_contra hlt
    have hlt' : u < γ := lt_of_not_ge hlt
    have hpos : 0 < γ - u := by linarith
    rw [max_eq_left (le_of_lt hpos)] at h
    linarith
  · intro h
    rw [max_eq_right (by linarith)]

/-- M6b：覆盖 hinge 非负。 -/
theorem coverage_hinge_nonneg (γ u : ℝ) : 0 ≤ max (γ - u) 0 :=
  le_max_right _ _

/-- M8：若存在一个**与图像无关**的固定 token 集合，使得每个词 `c` 都有某个 token
的分数 `≥ κ`（锚锥覆盖），则每个词的 logsumexp 都 `≥ κ`，因此对任意 caption 的
MIL 损失都 `≤ -κ`。这给出 presence-only 集合 MIL 的**可辨识性反例**：固定覆盖解
对所有 caption 同时近最优，损失不含图像/caption 条件信息。 -/
theorem le_milScore_of_cover (a : ι → κ → ℝ) (kap : ℝ)
    (h : ∀ c, ∃ j, kap ≤ a j c) : ∀ c, kap ≤ milScore a c := by
  intro c
  obtain ⟨j, hj⟩ := h c
  exact hj.trans (le_milScore a c j)

/-- M8b：覆盖条件下的 caption 平均损失上界。对任意非空 caption 词集 `C`，
`-(1/|C|) Σ_{c∈C} milScore c ≤ -κ`；即该上界与 `C` 的具体内容无关。 -/
theorem milLoss_le_neg_kappa_of_cover (a : ι → κ → ℝ) (kap : ℝ)
    (h : ∀ c, ∃ j, kap ≤ a j c) (C : Finset κ) (hC : C.Nonempty) :
    -(1 / (C.card : ℝ)) * ∑ c ∈ C, milScore a c ≤ -kap := by
  have hcard : (0 : ℝ) < (C.card : ℝ) := by
    exact_mod_cast Finset.card_pos.mpr hC
  have hb : ∀ c ∈ C, kap ≤ milScore a c :=
    fun c _ => le_milScore_of_cover a kap h c
  have hsum : (C.card : ℝ) * kap ≤ ∑ c ∈ C, milScore a c := by
    calc (C.card : ℝ) * kap = ∑ _c ∈ C, kap := by
          simp [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ c ∈ C, milScore a c := Finset.sum_le_sum hb
  have hmean : kap ≤ (∑ c ∈ C, milScore a c) / (C.card : ℝ) := by
    rw [le_div_iff₀ hcard]
    calc kap * (C.card : ℝ) = (C.card : ℝ) * kap := by ring
      _ ≤ ∑ c ∈ C, milScore a c := hsum
  have hrewrite : -(1 / (C.card : ℝ)) * ∑ c ∈ C, milScore a c
      = -((∑ c ∈ C, milScore a c) / (C.card : ℝ)) := by
    ring
  rw [hrewrite]
  linarith

section Center

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- 每图 token 去均值（有限 token 集合上的均值）。 -/
noncomputable def centerBy (z : ι → E) : ι → E :=
  fun j => z j - (Fintype.card ι : ℝ)⁻¹ • ∑ i, z i

/-- M7：去均值对共同平移不变。因此“把所有 token 压到同一个共模向量”不能
改变 MIL 分数；共模塌缩解被构造性排除（M5 的重复激励只对**非共模**的最优
token 有效）。 -/
theorem centerBy_add_const (z : ι → E) (v : E) :
    centerBy (fun j => z j + v) = centerBy z := by
  funext j
  have hcard : ((Fintype.card ι : ℝ)) ≠ 0 := by
    exact_mod_cast (Fintype.card_ne_zero (α := ι))
  simp only [centerBy]
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    ← Nat.cast_smul_eq_nsmul (R := ℝ) (Fintype.card ι) v,
    smul_add, smul_smul, inv_mul_cancel₀ hcard, one_smul]
  abel

end Center

end SetValuedMIL
