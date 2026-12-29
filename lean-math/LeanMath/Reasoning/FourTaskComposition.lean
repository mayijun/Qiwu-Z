import Mathlib

/-!
# 四能力任务组成、显式任务上下文与部分对齐（DEV §2.2.316）

对应 `math/dev.md` §2.2.316。只证有限维/逐坐标的标量代数命题：

- L-E（多任务加权二次风险）：
  - 共享步 `u` 的加权风险 `Σ_i w_i (u - d_i)^2` 分解为
    `W (u - d̄)^2 + Σ_i w_i (d_i - d̄)^2`，最优共享步 `u* = d̄`；
  - 门控（任务上下文可区分，每任务各自步 `u_i`）在 `u_i = d_i` 处达到 0；
  - 门控增益 = 加权方差 `Σ_i w_i (d_i - d̄)^2 ≥ 0`；
    若存在两个正权重任务位移不同，则方差严格为正，上下文分离严格更优。
- L-F（部分对齐 mask 与不可预测坐标）：
  - `fullRisk = maskedRisk + unmaskedRisk`；
  - masked 损失与未 mask 坐标无关（这些坐标可留给 decoder 先验/条件均值）；
  - full point MSE 唯一钉死全部坐标（`u = z`）；
  - 两点对称噪声下：条件均值最优风险 `σ²`；逐样本 point matching 对新样本
    的期望风险为 `2σ² > σ²`（`σ ≠ 0`）。
- L-G（SPT 步长 sigmoid 饱和）：负饱和区 `r ≤ 0` 时斜率
  `σ(r)(1-σ(r)) ≤ e^r`，即 `raw_step` 越负梯度越小。

边界：仅证前向二次风险代数、两点分布期望与 sigmoid 代数界；不证 SGD 可学、
不证真实数据分布满足混合/噪声模型、不证生成质量/语义、不证 source usage 改善。
逐坐标成立 ⇒ 对 `Fin d → ℝ` 的平方范数按坐标求和同样成立。
-/

set_option linter.unusedVariables false
open BigOperators

namespace FourTaskComposition

section MultiTask

variable {ι : Type*} [Fintype ι]

/-- 共享步 `u` 下的加权二次风险：`Σ_i w_i (u - d_i)^2`。 -/
def sharedRisk (w d : ι → ℝ) (u : ℝ) : ℝ :=
  ∑ i, w i * (u - d i) ^ 2

/-- 任务上下文可区分时的门控风险：每任务各自步 `u_i`。 -/
def gatedRisk (w d u : ι → ℝ) : ℝ :=
  ∑ i, w i * (u i - d i) ^ 2

/-- 总权重 `W = Σ_i w_i`。 -/
def totalW (w : ι → ℝ) : ℝ := ∑ i, w i

/-- 加权平均位移 `d̄ = (Σ_i w_i d_i) / W`。 -/
noncomputable def meanD (w d : ι → ℝ) : ℝ := (∑ i, w i * d i) / totalW w

/-- 加权方差 `Σ_i w_i (d_i - d̄)^2`。 -/
noncomputable def wVar (w d : ι → ℝ) : ℝ := ∑ i, w i * (d i - meanD w d) ^ 2

lemma sum_w_mul_mean_sub (w d : ι → ℝ) (hW : totalW w ≠ 0) :
    ∑ i, w i * (meanD w d - d i) = 0 := by
  have h1 : ∑ i, w i * (meanD w d - d i)
      = ∑ i, (meanD w d * w i - w i * d i) := by
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [h1, Finset.sum_sub_distrib, ← Finset.mul_sum]
  unfold totalW at hW
  unfold meanD totalW
  rw [div_mul_cancel₀ _ hW]
  ring

/-- L-E1：共享步加权风险的加权方差分解。 -/
theorem L_E1_shared_decomp (w d : ι → ℝ) (u : ℝ) (hW : totalW w ≠ 0) :
    sharedRisk w d u = totalW w * (u - meanD w d) ^ 2 + wVar w d := by
  have hmain : sharedRisk w d u
      = totalW w * (u - meanD w d) ^ 2 + ∑ i, w i * (d i - meanD w d) ^ 2 := by
    unfold sharedRisk
    have hcross := sum_w_mul_mean_sub w d hW
    have hterm : ∀ i,
        w i * (u - d i) ^ 2
          = w i * (u - meanD w d) ^ 2
            + 2 * (u - meanD w d) * (w i * (meanD w d - d i))
            + w i * (meanD w d - d i) ^ 2 := by
      intro i
      ring
    have hsum1 : ∑ i, w i * (u - meanD w d) ^ 2
        = totalW w * (u - meanD w d) ^ 2 := by
      rw [← Finset.sum_mul]
      rfl
    have hsum2 : ∑ i, 2 * (u - meanD w d) * (w i * (meanD w d - d i)) = 0 := by
      rw [← Finset.mul_sum, hcross]
      ring
    have hsum3 : ∑ i, w i * (meanD w d - d i) ^ 2
        = ∑ i, w i * (d i - meanD w d) ^ 2 := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    calc
      ∑ i, w i * (u - d i) ^ 2
          = ∑ i, (w i * (u - meanD w d) ^ 2
              + 2 * (u - meanD w d) * (w i * (meanD w d - d i))
              + w i * (meanD w d - d i) ^ 2) := by
            apply Finset.sum_congr rfl
            intro i _
            exact hterm i
      _ = (∑ i, w i * (u - meanD w d) ^ 2)
            + (∑ i, 2 * (u - meanD w d) * (w i * (meanD w d - d i)))
            + (∑ i, w i * (meanD w d - d i) ^ 2) := by
            rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
      _ = totalW w * (u - meanD w d) ^ 2 + ∑ i, w i * (d i - meanD w d) ^ 2 := by
            rw [hsum1, hsum2, hsum3]
            ring
  rw [hmain, wVar]

/-- L-E2：共享步最优 `u* = d̄`，最小风险为加权方差；任意步与最优步之差为
`W (u - d̄)^2`。 -/
theorem L_E2_shared_opt (w d : ι → ℝ) (u : ℝ) (hW : totalW w ≠ 0) :
    sharedRisk w d (meanD w d) = wVar w d ∧
    sharedRisk w d u - sharedRisk w d (meanD w d) = totalW w * (u - meanD w d) ^ 2 := by
  constructor
  · rw [L_E1_shared_decomp w d (meanD w d) hW]
    ring
  · rw [L_E1_shared_decomp w d u hW, L_E1_shared_decomp w d (meanD w d) hW]
    ring

/-- L-E3：门控风险非负，`u_i = d_i` 达到 0；权重非负时 0 风险 ⇒ 所有正权重任务
`u_i = d_i`。 -/
theorem L_E3_gated_opt (w d u : ι → ℝ) (hw : ∀ i, 0 ≤ w i) :
    gatedRisk w d d = 0 ∧ 0 ≤ gatedRisk w d u ∧
    (gatedRisk w d u = 0 → ∀ i, 0 < w i → u i = d i) := by
  unfold gatedRisk
  refine ⟨by simp, ?_, ?_⟩
  · exact Finset.sum_nonneg (fun i _ => mul_nonneg (hw i) (sq_nonneg (u i - d i)))
  · intro hzero i hwi
    have hterm : w i * (u i - d i) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun k => w k * (u k - d k) ^ 2)
        (fun k _ => mul_nonneg (hw k) (sq_nonneg (u k - d k)))).mp hzero i (Finset.mem_univ i)
    have hsq : (u i - d i) ^ 2 = 0 := by
      rcases mul_eq_zero.mp hterm with h | h
      · exact absurd h (ne_of_gt hwi)
      · exact h
    nlinarith [sq_nonneg (u i - d i)]

/-- L-E4：门控增益 = 加权方差，非负；存在两个正权重任务位移不同时严格为正。 -/
theorem L_E4_gating_gain (w d : ι → ℝ) (hW : totalW w ≠ 0) (hw : ∀ i, 0 ≤ w i) :
    0 ≤ wVar w d ∧
    ((∃ i j, 0 < w i ∧ 0 < w j ∧ d i ≠ d j) → 0 < wVar w d) := by
  have hnonneg : 0 ≤ wVar w d := by
    unfold wVar
    exact Finset.sum_nonneg (fun k _ => mul_nonneg (hw k) (sq_nonneg (d k - meanD w d)))
  refine ⟨hnonneg, ?_⟩
  intro hex
  rcases hex with ⟨i, j, hwi, hwj, hdij⟩
  rcases lt_or_eq_of_le hnonneg with hlt | heq
  · exact hlt
  · exfalso
    have hzero : wVar w d = 0 := heq.symm
    unfold wVar at hzero
    have hterm_i : w i * (d i - meanD w d) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun k => w k * (d k - meanD w d) ^ 2)
        (fun k _ => mul_nonneg (hw k) (sq_nonneg (d k - meanD w d)))).mp hzero i (Finset.mem_univ i)
    have hterm_j : w j * (d j - meanD w d) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun k => w k * (d k - meanD w d) ^ 2)
        (fun k _ => mul_nonneg (hw k) (sq_nonneg (d k - meanD w d)))).mp hzero j (Finset.mem_univ j)
    have hdi : d i = meanD w d := by
      have hsq : (d i - meanD w d) ^ 2 = 0 := by
        rcases mul_eq_zero.mp hterm_i with h | h
        · exact absurd h (ne_of_gt hwi)
        · exact h
      nlinarith [sq_nonneg (d i - meanD w d)]
    have hdj : d j = meanD w d := by
      have hsq : (d j - meanD w d) ^ 2 = 0 := by
        rcases mul_eq_zero.mp hterm_j with h | h
        · exact absurd h (ne_of_gt hwj)
        · exact h
      nlinarith [sq_nonneg (d j - meanD w d)]
    exact hdij (hdi.trans hdj.symm)

/-- L-E5：若两个正权重任务位移不同，则共享步最小风险严格为正，而门控风险为 0
（任务上下文分离严格更优）。 -/
theorem L_E5_context_gain_strict (w d : ι → ℝ) (hW : totalW w ≠ 0) (hw : ∀ i, 0 ≤ w i)
    (i j : ι) (hwi : 0 < w i) (hwj : 0 < w j) (hdij : d i ≠ d j) :
    0 < sharedRisk w d (meanD w d) ∧ gatedRisk w d d = 0 := by
  constructor
  · rw [(L_E2_shared_opt w d (meanD w d) hW).1]
    exact (L_E4_gating_gain w d hW hw).2 ⟨i, j, hwi, hwj, hdij⟩
  · exact (L_E3_gated_opt w d d hw).1

end MultiTask

section PartialAlignment

variable {κ : Type*} [Fintype κ]

/-- 全部坐标平方风险。 -/
def fullRisk (z u : κ → ℝ) : ℝ := ∑ i, (u i - z i) ^ 2

/-- 仅在 mask 位计平方风险。 -/
def maskedRisk (m : κ → Bool) (z u : κ → ℝ) : ℝ :=
  ∑ i, if m i then (u i - z i) ^ 2 else 0

/-- 仅在未 mask 位计平方风险。 -/
def unmaskedRisk (m : κ → Bool) (z u : κ → ℝ) : ℝ :=
  ∑ i, if m i then 0 else (u i - z i) ^ 2

/-- L-F1：全坐标风险 = masked 风险 + 未 mask 风险。 -/
theorem L_F1_full_decomp (m : κ → Bool) (z u : κ → ℝ) :
    fullRisk z u = maskedRisk m z u + unmaskedRisk m z u := by
  unfold fullRisk maskedRisk unmaskedRisk
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  cases h : m i <;> simp

/-- L-F2：masked 风险只依赖 mask 位上的预测（未 mask 坐标自由）。 -/
theorem L_F2_masked_independent (m : κ → Bool) (z u v : κ → ℝ)
    (h : ∀ i, m i = true → u i = v i) :
    maskedRisk m z u = maskedRisk m z v := by
  unfold maskedRisk
  apply Finset.sum_congr rfl
  intro i _
  cases hm : m i
  · simp
  · simp [h i hm]

/-- L-F3：full point MSE 为 0 当且仅当所有坐标 `u = z`。 -/
theorem L_F3_full_zero_iff (z u : κ → ℝ) :
    fullRisk z u = 0 ↔ ∀ i, u i = z i := by
  unfold fullRisk
  constructor
  · intro h i
    have hterm : (u i - z i) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun k => (u k - z k) ^ 2)
        (fun k _ => sq_nonneg (u k - z k))).mp h i (Finset.mem_univ i)
    nlinarith [sq_nonneg (u i - z i)]
  · intro h
    apply Finset.sum_eq_zero
    intro i _
    rw [h i]
    ring

/-- 两点对称噪声目标：`ω=0 → μ+σ`，否则 `μ-σ`。 -/
noncomputable def noisyTarget (μ σ : ℝ) (ω : Fin 2) : ℝ :=
  if ω = 0 then μ + σ else μ - σ

/-- 两点均匀平均。 -/
noncomputable def avg2 (f : Fin 2 → ℝ) : ℝ := (f 0 + f 1) / 2

/-- L-F4：对称两点噪声下，任意预测 `u` 的期望平方风险为 `(u-μ)^2 + σ^2`。 -/
theorem L_F4_mean_opt (μ σ u : ℝ) :
    avg2 (fun ω => (u - noisyTarget μ σ ω) ^ 2) = (u - μ) ^ 2 + σ ^ 2 := by
  unfold avg2 noisyTarget
  norm_num
  ring

/-- L-F5：条件均值 `u = μ` 是唯一最小风险预测，最小风险为 `σ^2`。 -/
theorem L_F5_mean_min_unique (μ σ u : ℝ) :
    avg2 (fun ω => (u - noisyTarget μ σ ω) ^ 2) = (u - μ) ^ 2 + σ ^ 2 ∧
    σ ^ 2 ≤ avg2 (fun ω => (u - noisyTarget μ σ ω) ^ 2) ∧
    (avg2 (fun ω => (u - noisyTarget μ σ ω) ^ 2) = σ ^ 2 ↔ u = μ) := by
  rw [L_F4_mean_opt]
  refine ⟨rfl, ?_, ?_⟩
  · nlinarith [sq_nonneg (u - μ)]
  · constructor
    · intro h
      nlinarith [sq_nonneg (u - μ)]
    · intro h
      subst h
      ring

/-- L-F6：逐样本 point matching（`u` 取该样本噪声目标 `z_ω`）对新独立样本的
期望平方风险为 `2σ^2`。 -/
theorem L_F6_point_match_risk (μ σ : ℝ) :
    avg2 (fun ω => avg2 (fun ω' => (noisyTarget μ σ ω - noisyTarget μ σ ω') ^ 2))
      = 2 * σ ^ 2 := by
  unfold avg2 noisyTarget
  norm_num
  ring

/-- L-F7：`σ ≠ 0` 时，条件均值预测的风险严格小于逐样本 point matching 的风险。 -/
theorem L_F7_point_match_worse (μ σ : ℝ) (hσ : σ ≠ 0) :
    avg2 (fun ω => (μ - noisyTarget μ σ ω) ^ 2) <
    avg2 (fun ω => avg2 (fun ω' => (noisyTarget μ σ ω - noisyTarget μ σ ω') ^ 2)) := by
  rw [L_F4_mean_opt, L_F6_point_match_risk]
  have h2 : 0 < σ ^ 2 := sq_pos_of_ne_zero hσ
  nlinarith

end PartialAlignment

section Saturation

/-- sigmoid 函数。 -/
noncomputable def sigmoid (r : ℝ) : ℝ := 1 / (1 + Real.exp (-r))

lemma sigmoid_eq_exp_div (r : ℝ) : sigmoid r = Real.exp r / (1 + Real.exp r) := by
  unfold sigmoid
  rw [Real.exp_neg]
  have hx : Real.exp r ≠ 0 := (Real.exp_pos r).ne'
  field_simp [hx]
  ring

/-- L-G1：负饱和区 `r ≤ 0` 时 `σ(r)(1-σ(r)) ≤ e^r`（步长对 `raw_step` 的斜率
指数衰减）。 -/
theorem L_G1_sigmoid_slope_bound (r : ℝ) (hr : r ≤ 0) :
    sigmoid r * (1 - sigmoid r) ≤ Real.exp r := by
  rw [sigmoid_eq_exp_div r]
  set x := Real.exp r with hxdef
  have hx : 0 < x := Real.exp_pos r
  have hxle : x ≤ 1 := Real.exp_le_one_iff.mpr hr
  have hden : 0 < 1 + x := by linarith
  have hfrac : x / (1 + x) ≤ x := by
    rw [div_le_iff₀ hden]
    nlinarith [mul_nonneg (le_of_lt hx) (le_of_lt hx)]
  have hnonneg : 0 ≤ 1 - x / (1 + x) := by
    rw [sub_nonneg]
    rw [div_le_one hden]
    linarith
  have hle1 : 1 - x / (1 + x) ≤ 1 := by
    linarith [div_nonneg (le_of_lt hx) (le_of_lt hden)]
  have hstep : x / (1 + x) * (1 - x / (1 + x)) ≤ x / (1 + x) * 1 := by
    exact mul_le_mul_of_nonneg_left hle1
      (div_nonneg (le_of_lt hx) (le_of_lt hden))
  calc
    x / (1 + x) * (1 - x / (1 + x)) ≤ x / (1 + x) := by simpa using hstep
    _ ≤ x := hfrac

end Saturation

section SptStepParam

/-- 线性步长参数化：`delta = raw_step`（斜率恒为 1，无 sigmoid 饱和）。 -/
noncomputable def deltaLin (r : ℝ) : ℝ := r

/-- 盒约束软惩罚：`smin ≤ delta ≤ smax` 内为 0，外部二次惩罚。 -/
noncomputable def boxPenalty (smin smax r : ℝ) : ℝ :=
  (max 0 (smin - r)) ^ 2 + (max 0 (r - smax)) ^ 2

/-- L-G2a：线性步长对 `raw_step` 的响应恒为 1（对照 L-G1 的 sigmoid 饱和界）。 -/
theorem L_G2_linear_step_unit (r : ℝ) :
    deltaLin (r + 1) - deltaLin r = 1 := by
  unfold deltaLin
  ring

/-- L-G2b：盒内惩罚为 0（线性参数在 [smin, smax] 内无失真）。 -/
theorem L_G2_linear_inside_box_zero (smin smax r : ℝ)
    (hlo : smin ≤ r) (hhi : r ≤ smax) :
    boxPenalty smin smax r = 0 := by
  unfold boxPenalty
  have h1 : max 0 (smin - r) = 0 := max_eq_left (by linarith)
  have h2 : max 0 (r - smax) = 0 := max_eq_left (by linarith)
  rw [h1, h2]
  norm_num

/-- L-G2c：盒外 `r < smin` 时，向盒内移动 `ε = (smin - r)/2` 严格降低惩罚
（盒惩罚在盒外梯度不消失，线性参数化无饱和锁死）。 -/
theorem L_G2_box_penalty_descent (smin smax r : ℝ)
    (hmin : smin ≤ smax) (hr : r < smin) :
    boxPenalty smin smax (r + (smin - r) / 2) < boxPenalty smin smax r := by
  unfold boxPenalty
  set e := (smin - r) / 2 with he
  have hpos : 0 < smin - r := by linarith
  have hepos : 0 < e := by rw [he]; linarith
  have h1 : max 0 (smin - (r + e)) = smin - (r + e) :=
    max_eq_right (by linarith)
  have h1' : max 0 (smin - r) = smin - r :=
    max_eq_right (by linarith)
  have h2 : max 0 (r + e - smax) = 0 :=
    max_eq_left (by linarith)
  have h2' : max 0 (r - smax) = 0 :=
    max_eq_left (by linarith)
  rw [h1, h1', h2, h2']
  have heq : smin - (r + e) = e := by linarith
  rw [heq]
  have hsq : e ^ 2 < (smin - r) ^ 2 := by
    rw [he]
    nlinarith [hpos]
  linarith

end SptStepParam

section T2ISpt

/-- T2I SPT 标量端点风险：`r0 + (u - d)^2`（`u` 为路径总位移，`d` 为目标位移）。 -/
noncomputable def t2iRisk (r0 d u : ℝ) : ℝ := r0 + (u - d) ^ 2

/-- L-T2I-1：T2I 共享 SPT 路径的标量端点风险在 `u = d` 取最小值
（与 §2.2.316 L-E2 同构；步长参数化由 §2.2.319 L-G2 保证非饱和）。 -/
theorem L_T2I_shared_step_opt (r0 d u : ℝ) :
    t2iRisk r0 d d ≤ t2iRisk r0 d u := by
  unfold t2iRisk
  nlinarith [sq_nonneg (u - d)]

end T2ISpt

section T2TRewrite

/-- T2T caption rewrite 标量端点风险：`r0 + (u - d)^2`（源 caption A → 目标 caption B）。 -/
noncomputable def t2tRisk (r0 d u : ℝ) : ℝ := r0 + (u - d) ^ 2

/-- L-T2T-1：T2T caption rewrite 端点风险在总位移 `u = d` 取最小值
（与 §2.2.316 L-E2 / §2.2.320 L-T2I-1 同构；边界掩码由分隔 token 后的目标 token 定义）。 -/
theorem L_T2T_rewrite_opt (r0 d u : ℝ) :
    t2tRisk r0 d d ≤ t2tRisk r0 d u := by
  unfold t2tRisk
  nlinarith [sq_nonneg (u - d)]

end T2TRewrite

section SptPathCost

/-- 带符号线性路径代价 + 盒软惩罚的标量目标：`w * δ + λ * P_box(δ)`。 -/
noncomputable def signedPathObj (w lam smin smax d : ℝ) : ℝ :=
  w * d + lam * boxPenalty smin smax d

/-- L-G3：当路径代价对步长取带符号线性 `w δ`（`w>0`）且盒约束为软惩罚 `λ>0` 时，
标量目标的最小值在 `d* = smin - w/(2λ) < smin` 取得（可能为负），而不是盒内；
故带符号线性路径代价与软盒惩罚不能保证非负/盒内步长（E044 步长塌缩到 ~0/负的标量解释）。 -/
theorem L_G3_signed_cost_soft_box_min (w lam smin smax : ℝ)
    (hw : 0 < w) (hlam : 0 < lam) (hmin : smin ≤ smax) :
    ∀ d : ℝ, signedPathObj w lam smin smax (smin - w / (2 * lam)) ≤
      signedPathObj w lam smin smax d := by
  intro d
  unfold signedPathObj boxPenalty
  set dstar := smin - w / (2 * lam) with hdstar
  have hstep : 0 < w / (2 * lam) := by positivity
  have hdstar_lt : dstar < smin := by rw [hdstar]; linarith
  have hmax_dstar1 : max 0 (smin - dstar) = w / (2 * lam) := by
    have hval : smin - dstar = w / (2 * lam) := by rw [hdstar]; ring
    rw [hval]
    exact max_eq_right (le_of_lt hstep)
  have hmax_dstar2 : max 0 (dstar - smax) = 0 :=
    max_eq_left (by linarith [hmin])
  rw [hmax_dstar1, hmax_dstar2]
  have hminval : w * dstar + lam * (w / (2 * lam)) ^ 2 ≤ w * smin := by
    rw [hdstar]
    field_simp [hlam.ne']
    nlinarith [sq_nonneg w]
  by_cases hd : d < smin
  · have hmax1 : max 0 (smin - d) = smin - d := max_eq_right (by linarith)
    have hmax2 : max 0 (d - smax) = 0 := max_eq_left (by linarith [hmin])
    rw [hmax1, hmax2]
    have hsq : 0 ≤ lam * (d - dstar) ^ 2 := by positivity
    have hid : w * dstar + lam * (w / (2 * lam)) ^ 2
        + lam * (d - dstar) ^ 2 = w * d + lam * (smin - d) ^ 2 := by
      rw [hdstar]
      field_simp [hlam.ne']
      ring
    nlinarith
  · have hd_ge : smin ≤ d := le_of_not_gt hd
    by_cases hd2 : d ≤ smax
    · have hmax1 : max 0 (smin - d) = 0 := max_eq_left (by linarith)
      have hmax2 : max 0 (d - smax) = 0 := max_eq_left (by linarith)
      rw [hmax1, hmax2]
      nlinarith
    · have hd_smax : smax ≤ d := le_of_lt (not_le.mp hd2)
      have hmax1 : max 0 (smin - d) = 0 := max_eq_left (by linarith)
      have hmax2 : max 0 (d - smax) = d - smax := max_eq_right (by linarith)
      rw [hmax1, hmax2]
      have hwle : w * smin ≤ w * d := by nlinarith
      nlinarith [sq_nonneg (d - smax)]

end SptPathCost

section CrossWeight

/-- 两任务加权共享步最优解（L-E2 的显式两任务形式）。 -/
noncomputable def twoTaskOpt (w1 w2 d1 d2 : ℝ) : ℝ :=
  (w1 * d1 + w2 * d2) / (w1 + w2)

/-- L-E6：两任务权重均为正且目标位移 `d1 < d2` 时，提高任务 2（T2I）权重
严格把共享最优步从任务 1 拉向任务 2；用于 §2.2.322 的 T2I cross-MSE 权重推导。 -/
theorem L_E6_t2i_weight_shift (w1 w2 d1 d2 : ℝ)
    (hw1 : 0 < w1) (hw2 : 0 < w2) (h : d1 < d2) :
    twoTaskOpt w1 w2 d1 d2 < twoTaskOpt w1 (w2 + 1) d1 d2 := by
  unfold twoTaskOpt
  have h1 : 0 < w1 + w2 := by linarith
  have h2 : 0 < w1 + (w2 + 1) := by linarith
  rw [div_lt_div_iff₀ h1 h2]
  nlinarith [h, hw1]

end CrossWeight

section ImageComp

/-- I1：self-recon（位移 0，权重 `ws`）+ 图像 masked-region 补全（位移 `d`，权重
`wc`，不可约细节方差 `rmin`）的加权风险分解；最优步 `u* = wc d / (ws + wc)`，
最小风险 `rmin wc + ws wc / (ws + wc) d²`。 -/
theorem I1_image_comp_opt (ws wc d rmin u : ℝ) (hW : ws + wc ≠ 0) :
    ws * (u - 0) ^ 2 + wc * (rmin + (u - d) ^ 2)
      = (ws + wc) * (u - wc * d / (ws + wc)) ^ 2
        + rmin * wc + ws * wc / (ws + wc) * d ^ 2 := by
  field_simp [hW]
  ring

/-- I1b：`ws, wc, rmin ≥ 0` 时最小风险非负。 -/
theorem I1_image_comp_min_nonneg (ws wc d rmin : ℝ) (hws : 0 ≤ ws) (hwc : 0 ≤ wc)
    (hr : 0 ≤ rmin) (hW : ws + wc ≠ 0) :
    0 ≤ rmin * wc + ws * wc / (ws + wc) * d ^ 2 := by
  have h1 : 0 ≤ rmin * wc := mul_nonneg hr hwc
  have h2 : 0 ≤ ws * wc / (ws + wc) * d ^ 2 := by
    have hnum : 0 ≤ ws * wc := mul_nonneg hws hwc
    have hden : 0 < ws + wc := by
      rcases lt_or_eq_of_le (add_nonneg hws hwc) with hlt | heq
      · exact hlt
      · exfalso
        exact hW heq.symm
    have hq : 0 ≤ ws * wc / (ws + wc) := div_nonneg hnum (le_of_lt hden)
    exact mul_nonneg hq (sq_nonneg d)
  nlinarith

end ImageComp

section PromptMix

/-- H1：提示词上下文混合（prompt 保留权重 `1-w`、prompt 丢弃权重 `w`）的
共享步加权风险分解；最优步 `u* = (1-w)a + w b`，最小风险 `w(1-w)(a-b)^2`。 -/
theorem H1_prompt_mix_opt (a b w u : ℝ) :
    (1 - w) * (u - a) ^ 2 + w * (u - b) ^ 2
      = (u - ((1 - w) * a + w * b)) ^ 2 + w * (1 - w) * (a - b) ^ 2 := by
  ring

/-- H1b：混合最优步下，prompt 上下文风险 `w^2 (a-b)^2`、drop 上下文风险
`(1-w)^2 (a-b)^2`（对称交换）。 -/
theorem H1_prompt_mix_risks (a b w : ℝ) :
    (1 - w) * (((1 - w) * a + w * b) - a) ^ 2 = w ^ 2 * (1 - w) * (a - b) ^ 2 ∧
    w * (((1 - w) * a + w * b) - b) ^ 2 = (1 - w) ^ 2 * w * (a - b) ^ 2 := by
  constructor <;> ring

/-- H1c：`w ∈ [0,1]` 时混合最小总风险 `w(1-w)(a-b)^2 ≤ (a-b)^2`（相对纯
prompt 上下文在 drop 任务上的风险不增）。 -/
theorem H1_prompt_mix_total_le (a b w : ℝ) (hw0 : 0 ≤ w) (hw1 : w ≤ 1) :
    w * (1 - w) * (a - b) ^ 2 ≤ (a - b) ^ 2 := by
  have hsq : 0 ≤ (a - b) ^ 2 := sq_nonneg _
  have hcoef : w * (1 - w) ≤ 1 := by nlinarith
  simpa using mul_le_mul_of_nonneg_right hcoef hsq

/-- H1d：`w ∈ [0,1]` 时混合最优步在 drop 上下文的风险 `(1-w)^2 (a-b)^2`
不超过 `w=0` 时的 `(a-b)^2`。 -/
theorem H1_prompt_drop_risk_le (a b w : ℝ) (hw0 : 0 ≤ w) (hw1 : w ≤ 1) :
    (1 - w) ^ 2 * (a - b) ^ 2 ≤ (a - b) ^ 2 := by
  have hsq : 0 ≤ (a - b) ^ 2 := sq_nonneg _
  have h2 : w ≤ 2 := by linarith
  have hprod : 0 ≤ w * (2 - w) := mul_nonneg hw0 (by linarith)
  have h1 : (1 - w) ^ 2 ≤ 1 := by nlinarith
  simpa using mul_le_mul_of_nonneg_right h1 hsq

end PromptMix

section T2TMixed

/-- L-T2T-2：单 caption（位移 `ds`，权重 `1-w`）与双 caption rewrite（位移 `dd`，
权重 `w`）混合任务的共享步风险分解；最优步 `u* = (1-w)ds + w dd`，最小风险
`w(1-w)(ds-dd)^2`（§2.2.324）。 -/
theorem L_T2T_mixed_opt (ds dd w u : ℝ) :
    (1 - w) * (u - ds) ^ 2 + w * (u - dd) ^ 2
      = (u - ((1 - w) * ds + w * dd)) ^ 2 + w * (1 - w) * (ds - dd) ^ 2 := by
  ring

/-- L-T2T-3：`w ∈ [0,1]` 时混合最优总风险不超过两任务目标差平方。 -/
theorem L_T2T_mixed_total_le (ds dd w : ℝ) (hw0 : 0 ≤ w) (hw1 : w ≤ 1) :
    w * (1 - w) * (ds - dd) ^ 2 ≤ (ds - dd) ^ 2 := by
  have hsq : 0 ≤ (ds - dd) ^ 2 := sq_nonneg _
  have hcoef : w * (1 - w) ≤ 1 := by nlinarith
  simpa using mul_le_mul_of_nonneg_right hcoef hsq

/-- L-T2T-4：split token 缺省回退 ratio mask 时，只要可见前缀数 `k < n`（语义 token
数），suffix 数 `n - k` 严格为正，不会出现空 CE（§2.2.324 fallback）。 -/
theorem L_T2T_fallback_suffix_pos (n k : ℕ) (hk : k < n) :
    0 < n - k := by
  omega

end T2TMixed

section T2TTwoView

/-- L-T2T-5：双视图分解的集合层面恒等式——若标准主视图目标集 `A` 与改写目标集
`B` 不相交，则并集逐位置风险之和等于两者之和（§2.2.325）。 -/
theorem L_T2T_two_view_sum_disjoint {α : Type*} [DecidableEq α] (A B : Finset α)
    (r : α → ℝ) (hdisj : Disjoint A B) :
    ∑ i ∈ A ∪ B, r i = (∑ i ∈ A, r i) + (∑ i ∈ B, r i) := by
  exact Finset.sum_union hdisj

/-- L-T2T-6：标准主视图风险（位移 `ds`，权重 1）与改写风险（位移 `dr`，权重 `λ`）
的加权分解；最优共享步 `u* = (ds + λ dr)/(1+λ)`，最小风险
`λ/(1+λ) (ds-dr)^2`（§2.2.325）。 -/
theorem L_T2T_two_view_opt (ds dr lam u : ℝ) (hlam : 1 + lam ≠ 0) :
    (u - ds) ^ 2 + lam * (u - dr) ^ 2
      = (1 + lam) * (u - (ds + lam * dr) / (1 + lam)) ^ 2
        + lam / (1 + lam) * (ds - dr) ^ 2 := by
  field_simp [hlam]
  ring

/-- L-T2T-7：`λ ≥ 0` 时双视图最小风险非负。 -/
theorem L_T2T_two_view_min_nonneg (ds dr lam : ℝ) (hlam : 0 ≤ lam)
    (hden : 1 + lam ≠ 0) :
    0 ≤ lam / (1 + lam) * (ds - dr) ^ 2 := by
  have hden_pos : 0 < 1 + lam := by linarith
  have hq : 0 ≤ lam / (1 + lam) := div_nonneg hlam (le_of_lt hden_pos)
  exact mul_nonneg hq (sq_nonneg (ds - dr))

end T2TTwoView

section T2TDecoderFreeze

/-- L-T2T-8：rewrite 分支对 decoder 参数 `θ` 做 stop-grad 时，标量风险
`(u - y)^2`（`u` 为 encoder 输出）对 `θ` 的偏导恒为 0（§2.2.326）。 -/
theorem L_T2T_decoder_freeze_theta (u y θ : ℝ) :
    HasDerivAt (fun _ : ℝ => (u - y) ^ 2) 0 θ := by
  simpa using hasDerivAt_const θ ((u - y) ^ 2)

/-- L-T2T-9：同一 stop-grad 边界不阻断 encoder 输出 `u` 的梯度：
`d/du (u-y)^2 = 2(u-y)`（§2.2.326）。 -/
theorem L_T2T_decoder_freeze_u (u y : ℝ) :
    HasDerivAt (fun x : ℝ => (x - y) ^ 2) (2 * (u - y)) u := by
  have h1 : HasDerivAt (fun x : ℝ => x - y) 1 u := by
    simpa using (hasDerivAt_id u).sub_const y
  have h2 : HasDerivAt (fun x : ℝ => (x - y) ^ 2)
      (2 * (u - y) ^ (2 - 1) * 1) u := h1.pow 2
  simpa [pow_one] using h2

/-- L-T2T-10：`u = y` 时 encoder 梯度为 0（不动点）；`u ≠ y` 时梯度非零。 -/
theorem L_T2T_decoder_freeze_u_zero_iff (u y : ℝ) :
    2 * (u - y) = 0 ↔ u = y := by
  constructor
  · intro h; linarith
  · intro h; simp [h]

end T2TDecoderFreeze

section T2TAdapter

/-- L-T2T-11：零初始化残差适配器 `z' = z + w*z` 在 `w=0` 时为恒等（§2.2.327）。 -/
theorem L_T2T_adapter_zero_init (z : ℝ) : z + 0 * z = z := by ring

/-- L-T2T-12：适配器参数 `w` 的 rewrite 风险梯度为 `2(z+wz-y)z`；`w=0` 时
`2(z-y)z`，一般非零，故适配器可学（§2.2.327）。 -/
theorem L_T2T_adapter_w_grad (z y w : ℝ) :
    HasDerivAt ((fun w' : ℝ => z + w' * z - y) ^ 2)
      (2 * (z + w * z - y) * z) w := by
  have h1 : HasDerivAt (fun w' : ℝ => z + w' * z - y) z w := by
    have h := (hasDerivAt_id w).mul_const z
    simpa using (h.const_add z).sub_const y
  have h2 := h1.pow 2
  simpa [pow_one] using h2

/-- L-T2T-13：标准单 caption 损失不经过适配器，对适配器参数 `w` 的导数为 0
（无干扰，§2.2.327）。 -/
theorem L_T2T_adapter_std_independent (s w : ℝ) :
    HasDerivAt (fun _ : ℝ => s) 0 w := by
  simpa using hasDerivAt_const w s

end T2TAdapter

section T2TDualTextComp

/-- L-T2T-14：双 caption 样本同时保留主视图 ratio text_comp 时，标准主视图梯度
`d/dz ((z-ds)^2 + c) = 2(z-ds)` 不受附加 rewrite 常数 `c` 影响（§2.2.328）。 -/
theorem L_T2T_dual_primary_grad (z ds c : ℝ) :
    HasDerivAt (fun x : ℝ => (x - ds) ^ 2 + c) (2 * (z - ds)) z := by
  have h1 : HasDerivAt (fun x : ℝ => x - ds) 1 z := by
    simpa using (hasDerivAt_id z).sub_const ds
  have h2 : HasDerivAt (fun x : ℝ => (x - ds) ^ 2) (2 * (z - ds) ^ (2 - 1) * 1) z :=
    h1.pow 2
  have h3 := h2.add_const c
  simpa [pow_one] using h3

/-- L-T2T-15：标准主视图损失对 rewrite adapter 参数 `w` 的导数为 0（辅助
rewrite 不污染标准路径，§2.2.328）。 -/
theorem L_T2T_dual_rewrite_std_independent (s w : ℝ) :
    HasDerivAt (fun _ : ℝ => s) 0 w := by
  simpa using hasDerivAt_const w s

end T2TDualTextComp

section I2TNoPrompt

/-- L-I2T-NP-1：无提示词辅助损失权重 `lam=0` 时，总目标导数逐位退化为原
cross-text 目标 `2(x-a)`（§2.2.330 默认关闭不变）。 -/
theorem L_I2T_no_prompt_aux_zero_weight (x a b : ℝ) :
    HasDerivAt (fun y : ℝ => (y - a) ^ 2 + 0 * (y - b) ^ 2) (2 * (x - a)) x := by
  have h1 : HasDerivAt (fun y : ℝ => y - a) 1 x := by
    simpa using (hasDerivAt_id x).sub_const a
  have h2 : HasDerivAt (fun y : ℝ => (y - a) ^ 2) (2 * (x - a) ^ (2 - 1) * 1) x :=
    h1.pow 2
  simpa [pow_one] using h2

/-- L-I2T-NP-2：非负权重 `lam ≥ 0` 下无提示词辅助二次代理非负。 -/
theorem L_I2T_no_prompt_aux_nonneg (x b lam : ℝ) (hlam : 0 ≤ lam) :
    0 ≤ (x - b) ^ 2 * lam := mul_nonneg (sq_nonneg _) hlam

/-- L-I2T-NP-3：总风险 `(x-a)^2 + lam (x-b)^2` 的导数。 -/
theorem L_I2T_no_prompt_aux_grad (x a b lam : ℝ) :
    HasDerivAt (fun y : ℝ => (y - a) ^ 2 + lam * (y - b) ^ 2)
      (2 * (x - a) + 2 * lam * (x - b)) x := by
  have h1 : HasDerivAt (fun y : ℝ => y - a) 1 x := by
    simpa using (hasDerivAt_id x).sub_const a
  have h2 : HasDerivAt (fun y : ℝ => (y - a) ^ 2) (2 * (x - a) ^ (2 - 1) * 1) x :=
    h1.pow 2
  have h3 : HasDerivAt (fun y : ℝ => y - b) 1 x := by
    simpa using (hasDerivAt_id x).sub_const b
  have h4 : HasDerivAt (fun y : ℝ => (y - b) ^ 2) (2 * (x - b) ^ (2 - 1) * 1) x :=
    h3.pow 2
  have h5 : HasDerivAt (fun y : ℝ => lam * (y - b) ^ 2) (lam * (2 * (x - b))) x := by
    simpa [pow_one] using h4.const_mul lam
  have h6 := h2.add h5
  have hfun : ((fun y : ℝ => (y - a) ^ 2) + fun y => lam * (y - b) ^ 2)
      = (fun y : ℝ => (y - a) ^ 2 + lam * (y - b) ^ 2) := by
    ext y; rfl
  rw [hfun] at h6
  simpa [pow_one, mul_comm, mul_left_comm, mul_assoc] using h6

/-- L-I2T-NP-4：最优解 `x*=(a+lam*b)/(1+lam)` 处总风险一阶导为 0。 -/
theorem L_I2T_no_prompt_aux_opt_zero (a b lam : ℝ) (h : 1 + lam ≠ 0) :
    2 * (((a + lam * b) / (1 + lam)) - a)
      + 2 * lam * (((a + lam * b) / (1 + lam)) - b) = 0 := by
  field_simp [h]
  ring

end I2TNoPrompt

end FourTaskComposition
