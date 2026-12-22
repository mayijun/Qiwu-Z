import Mathlib
import LeanMath.Encoder.SymmetricAnchorFrame
import LeanMath.InfoTheory.FiberConditionalLikelihood

/-!
# CG-MCE-M 同 caption 嵌套掩码上下文条件 token 软分布蒸馏的有限代数（DEV §2.2.266）

对应 `math/dev.md` §2.2.266。C817 Stage A 审计判定当前在线基线只有 CG-MCE 同 caption
掩码分支在 `B=1/g=1` 单样本可表达；本文件形式化该候选（CG-MCE-M）在有限词表上的核心
代数命题：

- `maskedCE` / `teacherEntropy` / `tempStudent`：词表软目标交叉熵、教师熵、带温度的
  softmax 学生分布；
- `maskedCE_eq_kl_add_entropy` / `maskedCE_nonneg` / `maskedCE_ge_entropy` /
  `maskedCE_at_match_eq_entropy`（M1）：`CE(p_T,p_Z)=KL(p_T‖p_Z)+H(p_T)≥H(p_T)≥0`，
  学生与教师分布逐坐标匹配时达到该下界；
- `tempStudent_pos` / `tempStudent_sum_one` / `tempStudent_shift_invariant`（M3）：
  学生分布严格正、归一、对 logits 共同平移不变（公共模不可辨识沿用既有守卫）；
- `maskedCE_tempStudent_eq` / `maskedCE_tempStudent_hasDerivAt` /
  `maskedCE_stationary_iff_match` / `maskedCE_grad_nonzero_iff`（M2）：
  `∂ CE(p_T, softmax(ℓ/τ))/∂ ℓ_k = (1/τ)(p_Z(k)-p_T(k))`；全坐标驻点 iff
  `p_Z = p_T`，不匹配时有非零坐标梯度；
- `maskedCE_oneHot_eq_hardCE` / `maskedCE_soft_hard_grad_sub` /
  `maskedCE_soft_eq_hard_iff_oneHot`（M5）：软教师与真实 token one-hot 硬标签的
  logit 梯度差为 `(1/τ)(e_y - p_T)`；教师退化为 one-hot 时软损失与硬标签 CE 一致，
  对应 C817 G-C5 非增量退化判据；
- `hardGrad_expect_eq_softGrad` / `hardGrad_sq_expect_decomp` /
  `hardGrad_norm_sq_expect_ge_soft`（M9）：若教师 `p_T` 是真实条件分布且
  `Y ~ p_T`，硬标签梯度关于 `Y` 的条件期望等于软教师梯度（无偏），且硬梯度平方
  期望 = 软梯度平方 + 非负项 `∑_j p_T(j)(1-p_T(j))`（Rao-Blackwell 方差缩减）；
  不保证学习到的教师校准；
- `maskedCE_finset_nonneg` / `maskedCE_finset_empty_zero`（M7）：目标位置等权聚合非负，
  空目标集损失为 0；编辑/common 分解另见 `ContextConditionalFiber.token_weighted_delta`。

- `nested_context_entropy_le`（M6 有限正分布形式）：真实/正联合分布下边际熵不小于
  上下文条件熵的 `q_c`-加权平均 `H(p_S) ≥ ∑_c q_c H(p_C(·|c))`；
- `anchoredTeacher` / `maskedCE_anchoredTeacher_eq` / `anchoredTeacher_grad_convex`
  （M10，opt-in 默认 α=0 关闭）：混合教师 `(1-α)t + α e_y` 的 CE/梯度分解为软目标与
  硬标签的凸组合；`α=0` 退化为纯软教师，`α=1` 退化为硬标签（G-C5 重复），`0<α<1`
  的硬锚定可缓解随机初始化/大词表下 `p_Z-p_T` 过小的梯度信号问题，但需独立预注册与
  硬 CE 匹配对照验证；

**不形式化**：教师 EMA 参数更新与 stop-grad 的计算图行为、嵌套掩码视图下学习模型
是否必然产生 `p_T ≠ p_Z`、学习到的教师网络是否校准/满足条件熵不等式（M6 仅对正
联合分布形式化，非学习模型保证）、训练收敛/泛化、GPU 吞吐与端到端语义收益。这些
由实现冒烟与未来预注册门验证，不由本文件声称。
-/

namespace MaskedTokenConditionalCE

open scoped BigOperators

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- 词表软目标交叉熵 `CE(t,p) = ∑_j t_j (-log p_j)`（`t` 为教师分布，`p` 为学生分布）。 -/
noncomputable def maskedCE (t p : ι → ℝ) : ℝ :=
  ∑ j : ι, t j * (-Real.log (p j))

/-- 教师分布熵 `H(t) = -∑_j t_j log t_j`。 -/
noncomputable def teacherEntropy (t : ι → ℝ) : ℝ :=
  -∑ j : ι, t j * Real.log (t j)

/-- 带温度的学生分布 `softmax(z/τ)`。 -/
noncomputable def tempStudent (z : ι → ℝ) (τ : ℝ) : ι → ℝ :=
  fun j => SymmetricAnchorFrame.softmax (fun i => z i / τ) j

/-! ## M1：软目标 CE 的 KL/熵分解、非负与匹配点 -/

/-- `CE(t,p) = KL(t‖p) + H(t)`（教师与学生逐坐标严格正，保证 log 除法合法）。
对学生参数而言教师熵是常数项，故最小化软 CE 等价于最小化 KL。 -/
theorem maskedCE_eq_kl_add_entropy (t p : ι → ℝ)
    (ht : ∀ j, 0 < t j) (hp : ∀ j, 0 < p j) :
    maskedCE t p =
      PredictabilityFiberConditionalLikelihood.fiberKL t p + teacherEntropy t := by
  unfold maskedCE teacherEntropy PredictabilityFiberConditionalLikelihood.fiberKL
  rw [← Finset.sum_neg_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  rw [Real.log_div (ne_of_gt (ht j)) (ne_of_gt (hp j))]
  ring

/-- 正教师分布下，对归一化正学生分布的软目标交叉熵非负。 -/
theorem maskedCE_nonneg (t p : ι → ℝ)
    (ht : ∀ j, 0 < t j) (hp : ∀ j, 0 < p j)
    (hpsum : ∑ j, p j = 1) :
    0 ≤ maskedCE t p := by
  unfold maskedCE
  apply Finset.sum_nonneg
  intro j _
  have hp1 : p j ≤ 1 := by
    rw [← hpsum]
    exact Finset.single_le_sum (fun i _ => (hp i).le) (Finset.mem_univ j)
  have hlog : Real.log (p j) ≤ 0 := Real.log_nonpos (hp j).le hp1
  exact mul_nonneg (ht j).le (by linarith)

/-- 归一化正教师分布的熵非负。 -/
theorem teacherEntropy_nonneg (t : ι → ℝ)
    (ht : ∀ j, 0 < t j) (htsum : ∑ j, t j = 1) :
    0 ≤ teacherEntropy t := by
  unfold teacherEntropy
  rw [← Finset.sum_neg_distrib]
  apply Finset.sum_nonneg
  intro j _
  have ht1 : t j ≤ 1 := by
    rw [← htsum]
    exact Finset.single_le_sum (fun i _ => (ht i).le) (Finset.mem_univ j)
  have hlog : Real.log (t j) ≤ 0 := Real.log_nonpos (ht j).le ht1
  have hneg : -(t j * Real.log (t j)) = t j * (-Real.log (t j)) := by ring
  rw [hneg]
  exact mul_nonneg (ht j).le (by linarith)

/-- 软目标 CE 不低于教师熵：`H(p_T) ≤ CE(p_T,p_Z)`。 -/
theorem maskedCE_ge_entropy (t p : ι → ℝ)
    (ht : ∀ j, 0 < t j) (hp : ∀ j, 0 < p j)
    (htsum : ∑ j, t j = 1) (hpsum : ∑ j, p j = 1) :
    teacherEntropy t ≤ maskedCE t p := by
  have hkl :=
    PredictabilityFiberConditionalLikelihood.fiberKL_nonneg t p ht hp htsum hpsum
  have hdecomp := maskedCE_eq_kl_add_entropy t p ht hp
  linarith

/-- 学生分布逐坐标等于教师分布时，软 CE 恰等于教师熵（达到 KL=0 下界）。 -/
theorem maskedCE_at_match_eq_entropy (t : ι → ℝ) :
    maskedCE t t = teacherEntropy t := by
  unfold maskedCE teacherEntropy
  rw [← Finset.sum_neg_distrib]
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- **M1 等号条件**：归一化正分布下，软 CE 等于教师熵（即 KL=0）当且仅当学生分布
逐坐标等于教师分布 `p = t`。 -/
theorem maskedCE_eq_entropy_iff_match (t p : ι → ℝ)
    (ht : ∀ j, 0 < t j) (hp : ∀ j, 0 < p j)
    (htsum : ∑ j, t j = 1) (hpsum : ∑ j, p j = 1) :
    maskedCE t p = teacherEntropy t ↔ p = t := by
  have hlog_inv : ∀ j : ι, Real.log (t j / p j) = -Real.log (p j / t j) := by
    intro j
    have hinv : t j / p j = (p j / t j)⁻¹ := by
      field_simp [ne_of_gt (ht j), ne_of_gt (hp j)]
    rw [hinv, Real.log_inv]
  constructor
  · intro h
    have hkl := maskedCE_eq_kl_add_entropy t p ht hp
    have hkl0 : PredictabilityFiberConditionalLikelihood.fiberKL t p = 0 := by
      linarith
    have hkl_unfold :
        PredictabilityFiberConditionalLikelihood.fiberKL t p =
          ∑ j : ι, t j * Real.log (t j / p j) := rfl
    have hterm : ∀ j : ι, t j - p j ≤ t j * Real.log (t j / p j) := by
      intro j
      have hx : 0 < p j / t j := div_pos (hp j) (ht j)
      have hlog : Real.log (p j / t j) ≤ p j / t j - 1 :=
        Real.log_le_sub_one_of_pos hx
      have hmul := mul_le_mul_of_nonneg_left hlog (ht j).le
      have heq : t j * (p j / t j - 1) = p j - t j := by
        field_simp [ne_of_gt (ht j)]
      have h2 : t j * Real.log (t j / p j) = -(t j * Real.log (p j / t j)) := by
        rw [hlog_inv j]
        ring
      have h3 : t j * Real.log (p j / t j) ≤ p j - t j := by
        nlinarith [hmul, heq]
      linarith
    have hsum_left : ∑ j : ι, (t j - p j) = 0 := by
      rw [Finset.sum_sub_distrib, htsum, hpsum]
      ring
    have hd_nonneg : ∀ j : ι, 0 ≤ t j * Real.log (t j / p j) - (t j - p j) := by
      intro j
      linarith [hterm j]
    have hsum_kl : ∑ j : ι, t j * Real.log (t j / p j) = 0 := by
      rw [← hkl_unfold]
      exact hkl0
    have hd_sum : ∑ j : ι, (t j * Real.log (t j / p j) - (t j - p j)) = 0 := by
      rw [Finset.sum_sub_distrib, hsum_kl, hsum_left]
      ring
    have hd_eq : ∀ j : ι, t j * Real.log (t j / p j) - (t j - p j) = 0 := by
      intro j
      have hzero := (Finset.sum_eq_zero_iff_of_nonneg
        (fun i _ => hd_nonneg i)).mp hd_sum j (Finset.mem_univ j)
      exact hzero
    have hp_eq_t : ∀ j : ι, p j = t j := by
      intro j
      by_contra hne
      have hx : 0 < p j / t j := div_pos (hp j) (ht j)
      have hxne : p j / t j ≠ 1 := by
        intro h1
        apply hne
        have := (div_eq_one_iff_eq (ne_of_gt (ht j))).mp h1
        exact this
      have hlog_lt : Real.log (p j / t j) < p j / t j - 1 :=
        Real.log_lt_sub_one_of_pos hx hxne
      have hmul := mul_lt_mul_of_pos_left hlog_lt (ht j)
      have heq : t j * (p j / t j - 1) = p j - t j := by
        field_simp [ne_of_gt (ht j)]
      have h2 : t j * Real.log (t j / p j) = -(t j * Real.log (p j / t j)) := by
        rw [hlog_inv j]
        ring
      have hterm_j := hd_eq j
      linarith
    funext j
    exact hp_eq_t j
  · intro h
    rw [h]
    exact maskedCE_at_match_eq_entropy t

/-! ## M6：嵌套上下文的条件熵单调性（有限正联合分布动机） -/

/-- **M6 嵌套上下文熵不等式**：对有限正联合分布 `P(j,c) > 0`（`∑_{j,c} P(j,c)=1`），
以 `c` 为教师额外可见的同 caption 上下文、`j` 为待预测 token，则边际分布的熵不小于
上下文条件熵的 `q_c`-加权平均：
`H(p_S) ≥ ∑_c q_c H(p_C(·|c))`。这是 `H(Y|C) ≤ H(Y)`（条件熵不超过边际熵）的有限
正支撑形式；证明用每个上下文的 `CE = KL + H` 分解与 KL 非负。注意：该命题针对真实
条件分布，不保证学习到的教师网络校准或上下文敏感性。 -/
theorem nested_context_entropy_le {κ : Type*} [Fintype κ] [Nonempty κ]
    (P : ι → κ → ℝ) (hP : ∀ j c, 0 < P j c)
    (hsum : ∑ j : ι, ∑ c : κ, P j c = 1) :
    (∑ c : κ, (∑ j : ι, P j c) *
        teacherEntropy (fun j => P j c / ∑ j' : ι, P j' c))
      ≤ teacherEntropy (fun j => ∑ c : κ, P j c) := by
  let q : κ → ℝ := fun c => ∑ j : ι, P j c
  let pS : ι → ℝ := fun j => ∑ c : κ, P j c
  let pC : κ → ι → ℝ := fun c j => P j c / q c
  have hq_pos : ∀ c : κ, 0 < q c := by
    intro c
    exact Finset.sum_pos (fun j _ => hP j c)
      ⟨Classical.arbitrary ι, Finset.mem_univ _⟩
  have hpS_pos : ∀ j : ι, 0 < pS j := by
    intro j
    exact Finset.sum_pos (fun c _ => hP j c)
      ⟨Classical.arbitrary κ, Finset.mem_univ _⟩
  have hpS_sum : ∑ j : ι, pS j = 1 := by
    calc
      ∑ j : ι, pS j = ∑ j : ι, ∑ c : κ, P j c := rfl
      _ = ∑ c : κ, ∑ j : ι, P j c := Finset.sum_comm
      _ = 1 := by
            rw [← Finset.sum_comm]
            exact hsum
  have hpC_pos : ∀ c j, 0 < pC c j := by
    intro c j
    exact div_pos (hP j c) (hq_pos c)
  have hpC_sum : ∀ c, ∑ j : ι, pC c j = 1 := by
    intro c
    simp only [pC, ← Finset.sum_div]
    exact div_self (ne_of_gt (hq_pos c))
  -- 对每个上下文应用 M1：`CE(p_C, p_S) = KL(p_C‖p_S) + H(p_C)`。
  have hdecomp : ∀ c : κ,
      maskedCE (pC c) pS =
        PredictabilityFiberConditionalLikelihood.fiberKL (pC c) pS +
          teacherEntropy (pC c) := by
    intro c
    exact maskedCE_eq_kl_add_entropy (pC c) pS (hpC_pos c) hpS_pos
  -- 加权 CE 和恰好等于边际熵 `H(p_S)`（词表求和对 token、上下文求和交换）。
  have hsum_ce : ∑ c : κ, q c * maskedCE (pC c) pS = teacherEntropy pS := by
    have hmasked : maskedCE pS pS = teacherEntropy pS :=
      maskedCE_at_match_eq_entropy pS
    rw [← hmasked]
    unfold maskedCE
    calc
      ∑ c : κ, q c * ∑ j : ι, pC c j * (-Real.log (pS j))
          = ∑ c : κ, ∑ j : ι, q c * (pC c j * (-Real.log (pS j))) := by
            apply Finset.sum_congr rfl
            intro c _
            rw [Finset.mul_sum]
      _ = ∑ j : ι, ∑ c : κ, q c * (pC c j * (-Real.log (pS j))) := by
            rw [Finset.sum_comm]
      _ = ∑ j : ι, ∑ c : κ, P j c * (-Real.log (pS j)) := by
            apply Finset.sum_congr rfl
            intro j _
            apply Finset.sum_congr rfl
            intro c _
            have hqne : q c ≠ 0 := ne_of_gt (hq_pos c)
            unfold pC
            field_simp [hqne]
      _ = ∑ j : ι, pS j * (-Real.log (pS j)) := by
            apply Finset.sum_congr rfl
            intro j _
            rw [← Finset.sum_mul]
  have hlower : ∑ c : κ, q c * teacherEntropy (pC c)
      ≤ ∑ c : κ, q c * maskedCE (pC c) pS := by
    apply Finset.sum_le_sum
    intro c _
    have hkl := PredictabilityFiberConditionalLikelihood.fiberKL_nonneg
      (pC c) pS (hpC_pos c) hpS_pos (hpC_sum c) hpS_sum
    have hqnonneg : 0 ≤ q c := (hq_pos c).le
    have hH : teacherEntropy (pC c) ≤ maskedCE (pC c) pS := by
      rw [hdecomp c]
      exact le_add_of_nonneg_left hkl
    exact mul_le_mul_of_nonneg_left hH hqnonneg
  have hfinal : ∑ c : κ, q c * teacherEntropy (pC c) ≤ teacherEntropy pS := by
    simpa [hsum_ce] using hlower
  simpa [q, pC, pS] using hfinal

/-! ## M3：学生分布的正性、归一与公共模平移不变性 -/

/-- 带温度 softmax 每个坐标严格正。 -/
theorem tempStudent_pos (z : ι → ℝ) (τ : ℝ) (j : ι) :
    0 < tempStudent z τ j := by
  unfold tempStudent
  exact PredictabilityFiberConditionalLikelihood.softmax_pos (fun i => z i / τ) j

/-- 带温度 softmax 归一。 -/
theorem tempStudent_sum_one (z : ι → ℝ) (τ : ℝ) :
    ∑ j : ι, tempStudent z τ j = 1 := by
  unfold tempStudent SymmetricAnchorFrame.softmax
  have hden : 0 < ∑ j : ι, Real.exp (z j / τ) :=
    Finset.sum_pos (fun i _ => Real.exp_pos (z i / τ))
      ⟨Classical.arbitrary ι, Finset.mem_univ _⟩
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt hden)

/-- **M3 公共模不变性**：给 student logits 全体加常数 `c`，softmax 分布不变。 -/
theorem tempStudent_shift_invariant (z : ι → ℝ) (τ c : ℝ) :
    tempStudent (fun j => z j + c) τ = tempStudent z τ := by
  unfold tempStudent
  have hfun : (fun j : ι => (z j + c) / τ) = fun j : ι => z j / τ + c / τ := by
    funext j
    ring
  rw [hfun]
  exact SymmetricAnchorFrame.softmax_shift (fun j => z j / τ) (c / τ)

/-! ## M2：logit 梯度、驻点与不匹配时的非零梯度 -/

/-- 带温度 softmax 软目标 CE 的闭式：
`CE(t, softmax(z/τ)) = -∑ t_j (z_j/τ) + log ∑ exp(z_j/τ)`。 -/
theorem maskedCE_tempStudent_eq (t z : ι → ℝ) (τ : ℝ)
    (htsum : ∑ j : ι, t j = 1) :
    maskedCE t (tempStudent z τ) =
      -(∑ j : ι, t j * (z j / τ)) +
        Real.log (∑ j : ι, Real.exp (z j / τ)) := by
  have hden_pos : 0 < ∑ j : ι, Real.exp (z j / τ) :=
    Finset.sum_pos (fun i _ => Real.exp_pos (z i / τ))
      ⟨Classical.arbitrary ι, Finset.mem_univ _⟩
  have hS : (∑ j : ι, Real.exp (z j / τ)) ≠ 0 := ne_of_gt hden_pos
  have hlog : ∀ j : ι, Real.log (tempStudent z τ j)
      = z j / τ - Real.log (∑ i : ι, Real.exp (z i / τ)) := by
    intro j
    unfold tempStudent SymmetricAnchorFrame.softmax
    rw [Real.log_div (Real.exp_ne_zero (z j / τ)) hS, Real.log_exp]
  unfold maskedCE
  calc
    ∑ j : ι, t j * (-Real.log (tempStudent z τ j))
        = ∑ j : ι, t j *
            (-(z j / τ - Real.log (∑ i : ι, Real.exp (z i / τ)))) := by
          apply Finset.sum_congr rfl
          intro j _
          rw [hlog j]
    _ = ∑ j : ι,
          (-(t j * (z j / τ)) +
            t j * Real.log (∑ i : ι, Real.exp (z i / τ))) := by
          apply Finset.sum_congr rfl
          intro j _
          ring
    _ = -(∑ j : ι, t j * (z j / τ)) +
          (∑ j : ι, t j) * Real.log (∑ i : ι, Real.exp (z i / τ)) := by
          rw [Finset.sum_add_distrib, ← Finset.sum_neg_distrib, Finset.sum_mul]
    _ = -(∑ j : ι, t j * (z j / τ)) +
          Real.log (∑ i : ι, Real.exp (z i / τ)) := by
          rw [htsum, one_mul]

/-- 对满足 `∑ t = 1` 的教师分布，`s ↦ CE(t, softmax(update z k s / τ))` 在 `z k`
处的导数为 `(1/τ)(p_Z(k)-t_k)`；教师熵作为 stop-grad 常数项不进入学生梯度。 -/
theorem maskedCE_tempStudent_hasDerivAt [DecidableEq ι] (t z : ι → ℝ) (τ : ℝ) (k : ι)
    (htsum : ∑ j : ι, t j = 1) (hτ : τ ≠ 0) :
    HasDerivAt
      (fun s => maskedCE t (tempStudent (Function.update z k s) τ))
      ((1 / τ) * (tempStudent z τ k - t k)) (z k) := by
  -- 先写的闭式：把目标函数改写为“线性项 + logsumexp”关于 s 的函数。
  have hclosed : (fun s =>
      maskedCE t (tempStudent (Function.update z k s) τ)) =
      fun s => -(∑ j : ι, t j * (Function.update z k s j / τ)) +
        Real.log (∑ j : ι, Real.exp (Function.update z k s j / τ)) := by
    funext s
    exact maskedCE_tempStudent_eq t (Function.update z k s) τ htsum
  rw [hclosed]
  -- 线性项导数：只有 j=k 依赖 s，导数为 t k / τ。
  have hlin_term : ∀ j ∈ (Finset.univ : Finset ι),
      HasDerivAt (fun s => t j * (Function.update z k s j / τ))
        (if j = k then t j * (1 / τ) else 0) (z k) := by
    intro j _
    by_cases hjk : j = k
    · subst j
      have hfun : (fun s : ℝ => Function.update z k s k / τ) =
          fun s : ℝ => s / τ := by
        funext s
        simp
      have hdiv : HasDerivAt (fun s : ℝ => Function.update z k s k / τ)
          (1 / τ) (z k) := by
        rw [hfun]
        simpa [div_eq_mul_inv] using
          (hasDerivAt_id (z k)).mul_const (1 / τ : ℝ)
      have hmul := hdiv.const_mul (t k)
      simpa using hmul
    · have hconst : (fun s : ℝ => t j * (Function.update z k s j / τ)) =
          fun _ => t j * (z j / τ) := by
        funext s
        simp [Function.update_of_ne hjk]
      rw [hconst]
      simp [hjk]
      exact hasDerivAt_const (z k) _
  have hlin0 := HasDerivAt.sum (u := (Finset.univ : Finset ι)) hlin_term
  have hlin : HasDerivAt
      (fun s => ∑ j : ι, t j * (Function.update z k s j / τ))
      (t k / τ) (z k) := by
    convert hlin0 using 1
    · funext s
      simp only [Finset.sum_apply]
    · simp [Finset.sum_ite_eq', Finset.mem_univ, div_eq_mul_inv]
  -- 指数和导数：只有 j=k 依赖 s，导数为 exp(z k/τ) / τ。
  have hexp_term : ∀ j ∈ (Finset.univ : Finset ι),
      HasDerivAt (fun s => Real.exp (Function.update z k s j / τ))
        (if j = k then Real.exp (z k / τ) * (1 / τ) else 0) (z k) := by
    intro j _
    by_cases hjk : j = k
    · subst j
      have hfun : (fun s : ℝ => Real.exp (Function.update z k s k / τ)) =
          fun s : ℝ => Real.exp (s / τ) := by
        funext s
        simp
      have hdiv : HasDerivAt (fun s : ℝ => s / τ) (1 / τ) (z k) := by
        simpa [div_eq_mul_inv] using
          (hasDerivAt_id (z k)).mul_const (1 / τ : ℝ)
      have hcomp := (Real.hasDerivAt_exp (z k / τ)).comp (z k) hdiv
      have hcomp' : HasDerivAt (fun s : ℝ => Real.exp (s / τ))
          (Real.exp (z k / τ) * (1 / τ)) (z k) := by
        simpa [Function.comp_def] using hcomp
      rw [hfun]
      simpa using hcomp'
    · have hconst : (fun s : ℝ => Real.exp (Function.update z k s j / τ)) =
          fun _ => Real.exp (z j / τ) := by
        funext s
        simp [Function.update_of_ne hjk]
      rw [hconst]
      simp [hjk]
      exact hasDerivAt_const (z k) _
  have hexp0 := HasDerivAt.sum (u := (Finset.univ : Finset ι)) hexp_term
  have hexp : HasDerivAt
      (fun s => ∑ j : ι, Real.exp (Function.update z k s j / τ))
      (Real.exp (z k / τ) * (1 / τ)) (z k) := by
    convert hexp0 using 1
    · funext s
      simp only [Finset.sum_apply]
    · simp [Finset.sum_ite_eq', Finset.mem_univ]
  have hden_pos : 0 < ∑ j : ι, Real.exp (Function.update z k (z k) j / τ) := by
    have hupd : Function.update z k (z k) = z := Function.update_eq_self k z
    rw [hupd]
    exact Finset.sum_pos (fun i _ => Real.exp_pos (z i / τ))
      ⟨Classical.arbitrary ι, Finset.mem_univ _⟩
  have hlog := (Real.hasDerivAt_log (ne_of_gt hden_pos)).comp (z k) hexp
  have hlog' : HasDerivAt
      (fun s => Real.log (∑ j : ι, Real.exp (Function.update z k s j / τ)))
      ((Real.exp (z k / τ) * (1 / τ)) /
        (∑ j : ι, Real.exp (z j / τ))) (z k) := by
    convert hlog using 1
    · funext s
      rfl
    · have hupd : Function.update z k (z k) = z := Function.update_eq_self k z
      rw [hupd]
      ring
  have hneg : HasDerivAt
      (fun s => -(∑ j : ι, t j * (Function.update z k s j / τ)))
      (-(t k / τ)) (z k) := hlin.neg
  have hsum := hneg.add hlog'
  have hS : (∑ j : ι, Real.exp (z j / τ)) ≠ 0 :=
    ne_of_gt (Finset.sum_pos (fun i _ => Real.exp_pos (z i / τ))
      ⟨Classical.arbitrary ι, Finset.mem_univ _⟩)
  convert hsum using 1
  unfold tempStudent SymmetricAnchorFrame.softmax
  field_simp [hτ, hS]
  ring

/-- **M2 驻点判据**：带温度学生分布的所有 logit 坐标方向导数同时为零，当且仅当
学生分布逐坐标等于教师分布 `p_Z = p_T`。 -/
theorem maskedCE_stationary_iff_match [DecidableEq ι]
    (t z : ι → ℝ) (τ : ℝ)
    (htsum : ∑ j : ι, t j = 1) (hτ : τ ≠ 0) :
    (∀ k : ι,
      HasDerivAt
        (fun s => maskedCE t (tempStudent (Function.update z k s) τ)) 0 (z k))
      ↔ tempStudent z τ = t := by
  constructor
  · intro h
    funext k
    have hk := maskedCE_tempStudent_hasDerivAt t z τ k htsum hτ
    have hzero : (1 / τ) * (tempStudent z τ k - t k) = 0 :=
      hk.unique (h k)
    have hinv : (1 / τ) ≠ 0 := one_div_ne_zero hτ
    have hsub : tempStudent z τ k - t k = 0 :=
      (mul_eq_zero.mp hzero).resolve_left hinv
    linarith
  · intro h k
    have hk := maskedCE_tempStudent_hasDerivAt t z τ k htsum hτ
    have hzero : (1 / τ) * (tempStudent z τ k - t k) = 0 := by
      rw [h, sub_self, mul_zero]
    rw [hzero] at hk
    exact hk

/-- **M2 非零梯度判据**：存在非零坐标梯度（不含 `1/τ` 的乘法前后等价）当且仅当
学生分布不等于教师分布；单个位置、单样本即可判定，无需跨样本统计。 -/
theorem maskedCE_grad_nonzero_iff (t z : ι → ℝ) (τ : ℝ) (hτ : τ ≠ 0) :
    (∃ k : ι, (1 / τ) * (tempStudent z τ k - t k) ≠ 0) ↔
      tempStudent z τ ≠ t := by
  constructor
  · rintro ⟨k, hk⟩ hpeq
    rw [hpeq, sub_self, mul_zero] at hk
    exact hk rfl
  · intro hne
    by_contra h
    apply hne
    funext k
    have hk0 : (1 / τ) * (tempStudent z τ k - t k) = 0 := by
      by_contra hk
      exact h ⟨k, hk⟩
    have hinv : (1 / τ) ≠ 0 := one_div_ne_zero hτ
    have hsub : tempStudent z τ k - t k = 0 :=
      (mul_eq_zero.mp hk0).resolve_left hinv
    linarith

/-! ## M5：软教师与硬标签的梯度差及 G-C5 退化判据 -/

/-- 真实 token 的 one-hot 教师分布。 -/
noncomputable def oneHot [DecidableEq ι] (y : ι) : ι → ℝ :=
  fun j => if j = y then 1 else 0

/-- 硬标签交叉熵 `-log p y`。 -/
noncomputable def hardCE (y : ι) (p : ι → ℝ) : ℝ :=
  -Real.log (p y)

/-- 硬标签 CE 等于以真实 token one-hot 为教师的软 CE。 -/
theorem maskedCE_oneHot_eq_hardCE [DecidableEq ι] (y : ι) (p : ι → ℝ) :
    maskedCE (oneHot y) p = hardCE y p := by
  unfold maskedCE oneHot hardCE
  rw [Finset.sum_eq_single y]
  · simp
  · intro j _ hjy
    simp [hjy]
  · intro hy
    exact absurd (Finset.mem_univ y) hy

/-- **M5 软/硬梯度差**：在任一坐标 `k` 上，软教师与学生分布的 logit 梯度减去
硬标签 `oneHot y` 的 logit 梯度等于 `(1/τ)(oneHot y k - t k)`。 -/
theorem maskedCE_soft_hard_grad_sub [DecidableEq ι] (t z : ι → ℝ) (τ : ℝ) (y k : ι) :
    ((1 / τ) * (tempStudent z τ k - t k)) -
        ((1 / τ) * (tempStudent z τ k - oneHot y k)) =
      (1 / τ) * (oneHot y k - t k) := by
  ring

/-- **M5 退化判据**：软教师梯度处处等于硬标签梯度，当且仅当教师分布就是真实
token 的 one-hot（此时软 CE 退化为既有硬标签 CE，触发 G-C5 非增量条款）。 -/
theorem maskedCE_soft_eq_hard_iff_oneHot [DecidableEq ι]
    (t z : ι → ℝ) (τ : ℝ) (y : ι)
    (hτ : τ ≠ 0) :
    (∀ k : ι,
      (1 / τ) * (tempStudent z τ k - t k) =
        (1 / τ) * (tempStudent z τ k - oneHot y k))
      ↔ t = oneHot y := by
  constructor
  · intro h
    funext k
    have hk := h k
    have h2 : tempStudent z τ k - t k =
        tempStudent z τ k - oneHot y k :=
      mul_left_cancel₀ (one_div_ne_zero hτ) hk
    linarith
  · intro h k
    rw [h]

/-! ## M9：教师为真实条件分布时的软/硬梯度 Rao-Blackwell 方差缩减 -/

/-- **M9 无偏性**：若真实 token `Y ~ p_T` 且教师 `p_T` 是真实条件分布，则硬标签梯度
`p_Z - e_Y` 关于 `Y` 的条件期望等于软教师梯度 `p_Z - p_T`（逐词表坐标）。 -/
theorem hardGrad_expect_eq_softGrad [DecidableEq ι] (pZ pT : ι → ℝ) (j : ι)
    (htsum : ∑ y : ι, pT y = 1) :
    (∑ y : ι, pT y * (pZ j - oneHot y j)) = pZ j - pT j := by
  have hsum_one : (∑ y : ι, pT y * oneHot y j) = pT j := by
    unfold oneHot
    rw [Finset.sum_eq_single j]
    · simp
    · intro y _ hyj
      have hjy : j ≠ y := Ne.symm hyj
      simp [hjy]
    · intro hj
      exact absurd (Finset.mem_univ j) hj
  calc
    ∑ y : ι, pT y * (pZ j - oneHot y j)
        = ∑ y : ι, (pT y * pZ j - pT y * oneHot y j) := by
          apply Finset.sum_congr rfl
          intro y _
          ring
    _ = (∑ y : ι, pT y) * pZ j - ∑ y : ι, pT y * oneHot y j := by
          rw [Finset.sum_sub_distrib, Finset.sum_mul]
    _ = pZ j - pT j := by
          rw [htsum, one_mul, hsum_one]

/-- **M9 方差分解**：在教师是真实条件分布 `Y ~ p_T` 的假设下，硬标签梯度平方的
条件期望等于软教师梯度平方加上隐上下文标签噪声项 `p_T(j)(1-p_T(j))`（逐坐标）。 -/
theorem hardGrad_sq_expect_decomp [DecidableEq ι] (pZ pT : ι → ℝ) (j : ι)
    (htsum : ∑ y : ι, pT y = 1) :
    (∑ y : ι, pT y * (pZ j - oneHot y j) ^ 2) =
      (pZ j - pT j) ^ 2 + pT j * (1 - pT j) := by
  have hterm : ∀ y : ι,
      (pZ j - oneHot y j) ^ 2 =
        (pZ j) ^ 2 - 2 * pZ j * oneHot y j + oneHot y j := by
    intro y
    unfold oneHot
    by_cases hy : j = y
    · simp [hy]
      ring
    · simp [hy]
  have hsum_one : (∑ y : ι, pT y * oneHot y j) = pT j := by
    unfold oneHot
    rw [Finset.sum_eq_single j]
    · simp
    · intro y _ hyj
      have hjy : j ≠ y := Ne.symm hyj
      simp [hjy]
    · intro hj
      exact absurd (Finset.mem_univ j) hj
  calc
    ∑ y : ι, pT y * (pZ j - oneHot y j) ^ 2
        = ∑ y : ι, (pT y * (pZ j) ^ 2
            - 2 * pZ j * (pT y * oneHot y j)
            + pT y * oneHot y j) := by
          apply Finset.sum_congr rfl
          intro y _
          rw [hterm y]
          ring
    _ = (∑ y : ι, pT y) * (pZ j) ^ 2
          - 2 * pZ j * (∑ y : ι, pT y * oneHot y j)
          + ∑ y : ι, pT y * oneHot y j := by
          rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_mul,
              Finset.mul_sum]
    _ = (pZ j - pT j) ^ 2 + pT j * (1 - pT j) := by
          rw [htsum, hsum_one]
          ring

/-- **M9 总平方范数方差缩减**：归一化正教师 `p_T` 下，硬标签梯度的期望平方范数
等于软教师梯度平方范数加上非负的标签噪声项 `∑_j p_T(j)(1-p_T(j))`，故软教师梯度
是真实条件期望意义下的 Rao-Blackwell 化（只减方差、不改期望），这正是小 batch
`B=1/g=1` 下软目标的潜在统计收益来源；但该结论要求 `p_T` 是**真实/校准条件分布**，
学习到的教师不校准时不成立。 -/
theorem hardGrad_norm_sq_expect_decomp [DecidableEq ι] (pZ pT : ι → ℝ)
    (htsum : ∑ y : ι, pT y = 1) :
    (∑ y : ι, pT y * (∑ j : ι, (pZ j - oneHot y j) ^ 2)) =
      (∑ j : ι, (pZ j - pT j) ^ 2) +
        ∑ j : ι, pT j * (1 - pT j) := by
  calc
    ∑ y : ι, pT y * (∑ j : ι, (pZ j - oneHot y j) ^ 2)
        = ∑ y : ι, ∑ j : ι, pT y * (pZ j - oneHot y j) ^ 2 := by
          apply Finset.sum_congr rfl
          intro y _
          rw [Finset.mul_sum]
    _ = ∑ j : ι, ∑ y : ι, pT y * (pZ j - oneHot y j) ^ 2 :=
          Finset.sum_comm
    _ = ∑ j : ι, ((pZ j - pT j) ^ 2 + pT j * (1 - pT j)) := by
          apply Finset.sum_congr rfl
          intro j _
          exact hardGrad_sq_expect_decomp pZ pT j htsum
    _ = (∑ j : ι, (pZ j - pT j) ^ 2) +
          ∑ j : ι, pT j * (1 - pT j) := by
          rw [Finset.sum_add_distrib]

/-- **M9 推论**：归一化正教师下软教师梯度平方范数不超过硬标签梯度的期望平方范数。 -/
theorem hardGrad_norm_sq_expect_ge_soft [DecidableEq ι] (pZ pT : ι → ℝ)
    (ht : ∀ j, 0 < pT j) (htsum : ∑ y : ι, pT y = 1) :
    (∑ j : ι, (pZ j - pT j) ^ 2)
      ≤ ∑ y : ι, pT y * (∑ j : ι, (pZ j - oneHot y j) ^ 2) := by
  rw [hardGrad_norm_sq_expect_decomp pZ pT htsum]
  apply le_add_of_nonneg_right
  apply Finset.sum_nonneg
  intro j _
  have hp1 : pT j ≤ 1 := by
    rw [← htsum]
    exact Finset.single_le_sum (fun i _ => (ht i).le) (Finset.mem_univ j)
  exact mul_nonneg (ht j).le (by linarith)

/-! ## M7：目标位置等权聚合的非负性与空集旁路 -/

/-- 非负权重下目标位置聚合的软损失非负。 -/
theorem maskedCE_finset_nonneg {κ : Type*} (E : Finset κ) (w : κ → ℝ)
    (T P : κ → ι → ℝ)
    (hw : ∀ e ∈ E, 0 ≤ w e)
    (ht : ∀ e ∈ E, ∀ j, 0 < T e j)
    (hp : ∀ e ∈ E, ∀ j, 0 < P e j)
    (hpsum : ∀ e ∈ E, ∑ j : ι, P e j = 1) :
    0 ≤ ∑ e ∈ E, w e * maskedCE (T e) (P e) := by
  apply Finset.sum_nonneg
  intro e he
  exact mul_nonneg (hw e he)
    (maskedCE_nonneg (T e) (P e) (ht e he) (hp e he) (hpsum e he))

/-- 空目标位置集时聚合损失严格为 0（对应实现中的空集旁路）。 -/
theorem maskedCE_finset_empty_zero {κ : Type*} (T P : κ → ι → ℝ) :
    (∑ e ∈ (∅ : Finset κ), maskedCE (T e) (P e)) = 0 := by
  simp

/-! ## M10：硬锚定混合教师 `(1-α) p_T + α e_y`（opt-in 默认 α=0 关闭） -/

/-- 真实 token 的 one-hot 分布之和为 1。 -/
theorem oneHot_sum_one [DecidableEq ι] (y : ι) :
    (∑ j : ι, oneHot y j) = 1 := by
  unfold oneHot
  rw [Finset.sum_eq_single y]
  · simp
  · intro j _ hjy
    simp [hjy]
  · intro hy
    exact absurd (Finset.mem_univ y) hy

/-- 硬锚定混合教师：`q_α(j) = (1-α) p_T(j) + α 1[j=y]`。 -/
noncomputable def anchoredTeacher [DecidableEq ι]
    (α : ℝ) (t : ι → ℝ) (y : ι) : ι → ℝ :=
  fun j => (1 - α) * t j + α * oneHot y j

/-- 混合教师仍是归一分布（当 `t` 归一、`α` 任意）。 -/
theorem anchoredTeacher_sum_one [DecidableEq ι]
    (α : ℝ) (t : ι → ℝ) (y : ι) (htsum : ∑ j : ι, t j = 1) :
    (∑ j : ι, anchoredTeacher α t y j) = 1 := by
  unfold anchoredTeacher
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
    htsum, oneHot_sum_one]
  ring

/-- `0 ≤ α ≤ 1` 且 `t` 非负时，混合教师逐坐标非负。 -/
theorem anchoredTeacher_nonneg [DecidableEq ι]
    (α : ℝ) (t : ι → ℝ) (y : ι)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (ht : ∀ j, 0 ≤ t j) :
    ∀ j, 0 ≤ anchoredTeacher α t y j := by
  intro j
  unfold anchoredTeacher oneHot
  have h1 : 0 ≤ 1 - α := by linarith
  by_cases h : j = y
  · subst h
    have hm := mul_nonneg h1 (ht j)
    simp
    nlinarith [hm, hα0]
  · simp [h]
    exact mul_nonneg h1 (ht j)

/-- **M10 线性分解**：硬锚定混合教师的软 CE 等于 `(1-α)` 软 CE 加 `α` 硬 CE。 -/
theorem maskedCE_anchoredTeacher_eq [DecidableEq ι]
    (α : ℝ) (t p : ι → ℝ) (y : ι) :
    maskedCE (anchoredTeacher α t y) p =
      (1 - α) * maskedCE t p + α * hardCE y p := by
  have hlin : maskedCE (anchoredTeacher α t y) p =
      (1 - α) * maskedCE t p + α * maskedCE (oneHot y) p := by
    unfold maskedCE anchoredTeacher
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [hlin, maskedCE_oneHot_eq_hardCE]

/-- **M10 梯度分解**：混合教师的 logit 梯度是软教师梯度与硬标签梯度的凸组合。 -/
theorem anchoredTeacher_grad_convex [DecidableEq ι]
    (α : ℝ) (t z : ι → ℝ) (τ : ℝ) (y k : ι) :
    (1 / τ) * (tempStudent z τ k - anchoredTeacher α t y k) =
      (1 - α) * ((1 / τ) * (tempStudent z τ k - t k)) +
        α * ((1 / τ) * (tempStudent z τ k - oneHot y k)) := by
  unfold anchoredTeacher
  ring

/-- **M10 相对硬标签的梯度差**：混合教师相对硬标签的梯度差为
`(1-α)` 倍纯软/硬梯度差；`α=1` 时差为 0（退回硬 CE 重复）。 -/
theorem anchoredTeacher_grad_sub_hard [DecidableEq ι]
    (α : ℝ) (t z : ι → ℝ) (τ : ℝ) (y k : ι) :
    (1 / τ) * (tempStudent z τ k - anchoredTeacher α t y k) -
        ((1 / τ) * (tempStudent z τ k - oneHot y k)) =
      (1 - α) * ((1 / τ) * (oneHot y k - t k)) := by
  unfold anchoredTeacher
  ring

/-- `α=0` 时混合教师退化为纯软教师。 -/
theorem anchoredTeacher_zero [DecidableEq ι] (t : ι → ℝ) (y : ι) :
    anchoredTeacher 0 t y = t := by
  funext j
  simp [anchoredTeacher]

/-- `α=1` 时混合教师退化为真实 token one-hot（对应硬 CE 重复/G-C5 退化）。 -/
theorem anchoredTeacher_one [DecidableEq ι] (t : ι → ℝ) (y : ι) :
    anchoredTeacher 1 t y = oneHot y := by
  funext j
  simp [anchoredTeacher]

end MaskedTokenConditionalCE
