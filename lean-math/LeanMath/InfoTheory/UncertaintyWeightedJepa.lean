import Mathlib

/-!
# 逐 token 置信度加权 JEPA 目标（active §2.2.294）

由 C870 单掩码文本探针结论：单掩码 teacher token hidden 的方差中约一半
不可由位置均值 + masked-view 自洽拷贝 + 线性 ridge 解释，残余是分散、
高秩、集中在稀有 content token 上的变化。原等权单点余弦目标被迫同时拟合
高频/位置/上下文共享分量与不可约残差。这里定义 opt-in 的逐 token 学习
置信度目标：

对归一化预测与目标，令 `e = 1 - cos ∈ [0, 2]`，预测器额外输出每 token
置信度 `w ∈ [w_min, 1]`（由 predictor hidden 的标量 logit 经 logistic
型映射得到）。损失为

  `tokenLoss lam e w = w * e - lam * log w`.

`w` 是可学习有效权重：高误差 token 可以降低权重以表达残余不确定性，
但 `-lam * log w` 惩罚无条件低置信度；`w ≥ w_min > 0` 保证点误差梯度
始终有下界，避免“把难 token 权重降到 0”的自证忽略。

本文件证明核心命题：
- `tokenLoss_nonneg`：在 `lam ≥ 0, e ≥ 0, 0 < w ≤ 1` 上损失非负；
- `tokenLoss_eq_zero_iff`：损失为零 iff 误差为零且 `w = 1`；
- `tokenLoss_strictMono_error`：固定权重时对误差严格递增；
- `tokenLoss_weight_one`：`w = 1` 时精确退化为余弦误差 `e`；
- `tokenLoss_min_at_one_of_le`：若 `e ≤ lam`，最优权重是上界 `w = 1`，
  损失等于 `e`；
- `tokenLoss_ge_unconstrained_optimum`：若 `e > 0`，任意正权重 `w`
  满足 `tokenLoss lam e (lam/e) ≤ tokenLoss lam e w`；
- `tokenLoss_mono_of_weight_threshold`：若 `lam ≤ e * w1`，则在
  `w ≥ w1` 上损失关于 `w` 非减，因此下界 `w_min` 处达到最优；
- `logistic_pos` / `logistic_lt_one` / `confidenceWeight_bounds`：
  实现中的 logistic 参数化把任意 logit 映射到 `[w_min, 1]`（`0 < w_min ≤ 1`）；
- `tokenLoss_min_at_wmin_of_threshold`：若 `lam ≤ e * w_min`，则下界
  `w_min` 在可行域 `[w_min, 1]` 上全局最优；
- `tokenLoss_min_at_interior`：若 `e > lam > e * w_min`，则内点
  `w* = lam/e ∈ (w_min, 1)` 在可行域上全局最优；
- `tokenLoss_min_at_clip`：统一给出 `w* = clip(lam/e, w_min, 1)` 在可行域
  `[w_min, 1]` 上全局最优（`e > 0`）；
- `tokenLoss_at_optimum`：内点最优值闭式 `lam * (1 + log(e/lam))`；
- `confidenceWeight_strict_bounds` / `confidenceWeight_pos` /
  `wmin_exp_bounds`：实现参数化的严格正性、开区间界与 `w_min = exp(-s_max)`
  在 `s_max > 0` 时落在 `(0, 1)`；
- `tokenLoss_error_lipschitz` / `tokenLoss_error_lower_lipschitz`：固定权重时
  误差改变的损失变化被 `[w_min, 1]` 夹住，给出点误差梯度的上下界；
- `tokenLoss_hasDerivAt_error` / `tokenLoss_hasDerivAt_weight`：给出对误差和
  对权重的导数闭式（误差导数 `= w`；权重导数 `= e - lam / w`）；
- `feedbackWeight` / `feedbackLoss`：逐 token 闭式负反馈版本
  `w*(e)=clip(lam/e,wmin,1)`（`e=0` 取 1），不依赖预测头或手设置信度；
  `feedbackWeight_bounds` / `feedbackWeight_antitone_error` /
  `feedbackLoss_eq_opt` / `feedbackLoss_nonneg` / `feedbackLoss_eq_zero_iff` /
  `feedbackLoss_minimizes` / `feedbackLoss_le_error` 证明：
  `w*` 在 `(0,1]` 内、对误差单调不增（负反馈），代回损失恰为约束最优值，
  非负、仅在 `e=0` 为零、对任意可行权重最小、且不超过原 cosine 误差。

不形式化：logistic 门控参数化在有限学习率下的优化误差、预测器表示
容量、实际 token 是否按预期学到置信度、跨 step 反馈动力学/EMA 状态、
自证塌缩边界、GPU 性能、seed 稳健性或端到端语义/反塌缩收益。
-/

namespace UncertaintyWeightedJepa

noncomputable section

/-- 逐 token 置信度加权余弦目标（`e = 1 - cos`）。 -/
def tokenLoss (lam e w : ℝ) : ℝ := w * e - lam * Real.log w

theorem tokenLoss_nonneg {lam e w : ℝ} (hlam : 0 ≤ lam) (he : 0 ≤ e)
    (hw0 : 0 < w) (hw1 : w ≤ 1) :
    0 ≤ tokenLoss lam e w := by
  unfold tokenLoss
  have h1 : 0 ≤ w * e := mul_nonneg (le_of_lt hw0) he
  have hlog : Real.log w ≤ 0 := Real.log_nonpos (le_of_lt hw0) hw1
  have h2 : 0 ≤ (-lam) * Real.log w := by
    rw [show (-lam) * Real.log w = lam * (-Real.log w) by ring]
    exact mul_nonneg hlam (neg_nonneg.mpr hlog)
  linarith

theorem tokenLoss_eq_zero_iff {lam e w : ℝ} (hlam : 0 < lam) (he : 0 ≤ e)
    (hw0 : 0 < w) (hw1 : w ≤ 1) :
    tokenLoss lam e w = 0 ↔ e = 0 ∧ w = 1 := by
  constructor
  · intro hzero
    unfold tokenLoss at hzero
    have h1 : 0 ≤ w * e := mul_nonneg (le_of_lt hw0) he
    have hlog : Real.log w ≤ 0 := Real.log_nonpos (le_of_lt hw0) hw1
    have h2 : 0 ≤ (-lam) * Real.log w := by
      rw [show (-lam) * Real.log w = lam * (-Real.log w) by ring]
      exact mul_nonneg (le_of_lt hlam) (neg_nonneg.mpr hlog)
    have hwe : w * e = 0 := by linarith
    have hneglog : (-lam) * Real.log w = 0 := by linarith
    have hlog0 : Real.log w = 0 := by
      have : lam * (-Real.log w) = 0 := by linarith
      have hneg : -Real.log w = 0 := by
        exact (mul_eq_zero.mp this).resolve_left (ne_of_gt hlam)
      linarith
    have hwEq : w = 1 := by
      rcases Real.log_eq_zero.mp hlog0 with hw0' | hw1' | hwneg
      · linarith
      · exact hw1'
      · linarith
    have heEq : e = 0 := by
      have : e = 0 := by
        rcases mul_eq_zero.mp hwe with hw | he'
        · linarith
        · exact he'
      exact this
    exact ⟨heEq, hwEq⟩
  · rintro ⟨rfl, rfl⟩
    unfold tokenLoss
    simp

theorem tokenLoss_strictMono_error {lam e1 e2 w : ℝ}
    (he : e1 < e2) (hw0 : 0 < w) :
    tokenLoss lam e1 w < tokenLoss lam e2 w := by
  unfold tokenLoss
  nlinarith [mul_pos hw0 (sub_pos.mpr he)]

theorem tokenLoss_weight_one (lam e : ℝ) :
    tokenLoss lam e 1 = e := by
  unfold tokenLoss
  simp

theorem tokenLoss_min_at_one_of_le {lam e w : ℝ} (_hlam : 0 ≤ lam) (he : 0 ≤ e)
    (hw0 : 0 < w) (hw1 : w ≤ 1) (hle : e ≤ lam) :
    tokenLoss lam e 1 ≤ tokenLoss lam e w := by
  rw [tokenLoss_weight_one]
  unfold tokenLoss
  have hlog : Real.log w ≤ w - 1 := Real.log_le_sub_one_of_pos hw0
  have hneg : 1 - w ≤ -Real.log w := by linarith
  have h1w : 0 ≤ 1 - w := by linarith
  have hml : 0 ≤ -Real.log w := by linarith
  have ha : e * (1 - w) ≤ e * (-Real.log w) :=
    mul_le_mul_of_nonneg_left hneg he
  have hb : e * (-Real.log w) ≤ lam * (-Real.log w) :=
    mul_le_mul_of_nonneg_right hle hml
  have hsum : e * (1 - w) ≤ lam * (-Real.log w) := le_trans ha hb
  nlinarith

theorem tokenLoss_ge_unconstrained_optimum {lam e w : ℝ} (hlam : 0 < lam)
    (he : 0 < e) (hw : 0 < w) :
    tokenLoss lam e (lam / e) ≤ tokenLoss lam e w := by
  have hwopt : 0 < lam / e := div_pos hlam he
  have ht : 0 < e * w / lam := by positivity
  have hlog_le : Real.log (e * w / lam) ≤ e * w / lam - 1 :=
    Real.log_le_sub_one_of_pos ht
  have hlog_div : Real.log (e * w / lam) = Real.log w - Real.log (lam / e) := by
    have hrat : e * w / lam = w / (lam / e) := by
      field_simp [ne_of_gt hlam, ne_of_gt he]
    rw [hrat]
    exact Real.log_div (ne_of_gt hw) (ne_of_gt hwopt)
  have hlog_le' : Real.log w - Real.log (lam / e) ≤ e * w / lam - 1 := by
    simpa [hlog_div] using hlog_le
  unfold tokenLoss
  have hmul : lam * (e * w / lam - 1) = e * w - lam := by
    field_simp [ne_of_gt hlam]
  have hstep : lam * (Real.log w - Real.log (lam / e)) ≤ e * w - lam := by
    have h := mul_le_mul_of_nonneg_left hlog_le' (le_of_lt hlam)
    nlinarith
  have htarg : (lam / e) * e = lam := by
    field_simp [ne_of_gt he]
  rw [htarg]
  have hstep' : lam * Real.log w - lam * Real.log (lam / e) ≤ e * w - lam := by
    nlinarith [hstep]
  linarith [hstep']

theorem tokenLoss_mono_of_weight_threshold {lam e w1 w2 : ℝ}
    (hlam : 0 ≤ lam) (_he : 0 ≤ e) (hw1 : 0 < w1) (hw12 : w1 ≤ w2)
    (hthr : lam ≤ e * w1) :
    tokenLoss lam e w1 ≤ tokenLoss lam e w2 := by
  by_cases hw2 : w2 ≤ 0
  · exfalso; linarith
  have ht : 0 < w2 / w1 := div_pos (lt_of_lt_of_le hw1 (by linarith)) hw1
  have hlog_t : Real.log (w2 / w1) ≤ w2 / w1 - 1 :=
    Real.log_le_sub_one_of_pos ht
  have hlog_div : Real.log (w2 / w1) = Real.log w2 - Real.log w1 :=
    Real.log_div (ne_of_gt (by linarith)) (ne_of_gt hw1)
  have hlog_le' : Real.log w2 - Real.log w1 ≤ w2 / w1 - 1 := by
    simpa [hlog_div] using hlog_t
  have hmul : lam * (w2 / w1 - 1) ≤ e * w1 * (w2 / w1 - 1) := by
    apply mul_le_mul_of_nonneg_right hthr
    have : 0 ≤ w2 / w1 - 1 := by
      have : 1 ≤ w2 / w1 := by
        exact (one_le_div hw1).mpr hw12
      linarith
    exact this
  have hstep : lam * (Real.log w2 - Real.log w1) ≤ e * w1 * (w2 / w1 - 1) :=
    le_trans (mul_le_mul_of_nonneg_left hlog_le' hlam) hmul
  have hright : e * w1 * (w2 / w1 - 1) = e * w2 - e * w1 := by
    field_simp [ne_of_gt hw1]
  unfold tokenLoss
  nlinarith [hstep, hright]

/-- logistic 映射，对应实现中 `torch.sigmoid(logit)`。 -/
def logistic (x : ℝ) : ℝ := 1 / (1 + Real.exp (-x))

theorem logistic_pos (x : ℝ) : 0 < logistic x := by
  unfold logistic
  have hden : 0 < 1 + Real.exp (-x) := by
    have := Real.exp_pos (-x)
    linarith
  exact div_pos zero_lt_one hden

theorem logistic_lt_one (x : ℝ) : logistic x < 1 := by
  unfold logistic
  have hden : 0 < 1 + Real.exp (-x) := by
    have := Real.exp_pos (-x)
    linarith
  rw [div_lt_one hden]
  have := Real.exp_pos (-x)
  linarith

/-- 实现中的置信度映射 `w = w_min + (1 - w_min) * sigmoid(logit)`。 -/
def confidenceWeight (wmin x : ℝ) : ℝ :=
  wmin + (1 - wmin) * logistic x

theorem confidenceWeight_bounds {wmin x : ℝ} (_hw0 : 0 < wmin) (hw1 : wmin ≤ 1) :
    wmin ≤ confidenceWeight wmin x ∧ confidenceWeight wmin x ≤ 1 := by
  constructor
  · unfold confidenceWeight
    have hlp := logistic_pos x
    have hnonneg : 0 ≤ 1 - wmin := by linarith
    have hmul : 0 ≤ (1 - wmin) * logistic x := mul_nonneg hnonneg (le_of_lt hlp)
    linarith
  · unfold confidenceWeight
    have hlt := logistic_lt_one x
    have hnonneg : 0 ≤ 1 - wmin := by linarith
    have hmul : (1 - wmin) * logistic x ≤ (1 - wmin) * 1 :=
      mul_le_mul_of_nonneg_left (le_of_lt hlt) hnonneg
    linarith

theorem tokenLoss_min_at_wmin_of_threshold {lam e wmin w : ℝ}
    (hlam : 0 ≤ lam) (he : 0 ≤ e) (hwmin0 : 0 < wmin) (_hwmin1 : wmin ≤ 1)
    (hle : wmin ≤ w) (_hw1 : w ≤ 1) (hthr : lam ≤ e * wmin) :
    tokenLoss lam e wmin ≤ tokenLoss lam e w := by
  exact tokenLoss_mono_of_weight_threshold hlam he hwmin0 hle hthr

theorem tokenLoss_min_at_interior {lam e wmin w : ℝ}
    (hlam : 0 < lam) (he : 0 < e) (hwmin0 : 0 < wmin) (_hwmin1 : wmin < 1)
    (_he_gt : lam < e) (_he_thr : e * wmin < lam)
    (hw : wmin ≤ w ∧ w ≤ 1) :
    tokenLoss lam e (lam / e) ≤ tokenLoss lam e w := by
  have hwpos : 0 < w := by linarith [hw.1]
  exact tokenLoss_ge_unconstrained_optimum hlam he hwpos

/-- 约束最优权重：`clip(lam/e, w_min, 1)`（用于 `e > 0`）。 -/
def clipWeight (lam e wmin : ℝ) : ℝ := max wmin (min 1 (lam / e))

theorem tokenLoss_min_at_clip {lam e wmin w : ℝ}
    (hlam : 0 < lam) (he : 0 < e) (hwmin0 : 0 < wmin) (hwmin1 : wmin ≤ 1)
    (hwminw : wmin ≤ w) (hw : w ≤ 1) :
    tokenLoss lam e (clipWeight lam e wmin) ≤ tokenLoss lam e w := by
  unfold clipWeight
  by_cases hle : e ≤ lam
  · have hdiv : 1 ≤ lam / e := by
      rw [one_le_div he]
      exact hle
    have hmin : min 1 (lam / e) = 1 := min_eq_left hdiv
    rw [hmin, max_eq_right hwmin1]
    exact tokenLoss_min_at_one_of_le (le_of_lt hlam) (le_of_lt he)
      (lt_of_lt_of_le hwmin0 hwminw) hw hle
  · have hlt : lam < e := lt_of_not_ge hle
    have hdiv1 : lam / e < 1 := by
      rw [div_lt_one he]
      linarith
    have hmin : min 1 (lam / e) = lam / e := min_eq_right (le_of_lt hdiv1)
    rw [hmin]
    by_cases hbelow : lam / e ≤ wmin
    · have hmax : max wmin (lam / e) = wmin := max_eq_left hbelow
      rw [hmax]
      apply tokenLoss_min_at_wmin_of_threshold (le_of_lt hlam) (le_of_lt he)
        hwmin0 hwmin1 hwminw hw
      have h := (div_le_iff₀ he).mp hbelow
      nlinarith
    · have hbelow' : wmin < lam / e := lt_of_not_ge hbelow
      have hmax : max wmin (lam / e) = lam / e := max_eq_right (le_of_lt hbelow')
      rw [hmax]
      have hwmin_lt : wmin < 1 := by linarith
      have hthr : e * wmin < lam := by
        have h := (lt_div_iff₀ he).mp hbelow'
        nlinarith
      exact tokenLoss_min_at_interior hlam he hwmin0 hwmin_lt hlt hthr
        ⟨hwminw, hw⟩

theorem tokenLoss_at_optimum {lam e : ℝ} (hlam : 0 < lam) (he : 0 < e) :
    tokenLoss lam e (lam / e) = lam * (1 + Real.log (e / lam)) := by
  unfold tokenLoss
  have hmul : (lam / e) * e = lam := by field_simp [ne_of_gt he]
  rw [hmul]
  have hlog : Real.log (lam / e) = -Real.log (e / lam) := by
    rw [Real.log_div (ne_of_gt hlam) (ne_of_gt he),
      Real.log_div (ne_of_gt he) (ne_of_gt hlam)]
    ring
  rw [hlog]
  ring

theorem confidenceWeight_strict_bounds {wmin x : ℝ} (_hw0 : 0 < wmin)
    (hw1 : wmin < 1) :
    wmin < confidenceWeight wmin x ∧ confidenceWeight wmin x < 1 := by
  constructor
  · unfold confidenceWeight
    have hpos : 0 < (1 - wmin) * logistic x :=
      mul_pos (sub_pos.mpr hw1) (logistic_pos x)
    linarith
  · unfold confidenceWeight
    have hlt : (1 - wmin) * logistic x < (1 - wmin) * 1 :=
      mul_lt_mul_of_pos_left (logistic_lt_one x) (sub_pos.mpr hw1)
    linarith

theorem confidenceWeight_pos {wmin x : ℝ} (hw0 : 0 < wmin) (hw1 : wmin ≤ 1) :
    0 < confidenceWeight wmin x :=
  lt_of_lt_of_le hw0 (confidenceWeight_bounds hw0 hw1).1

theorem wmin_exp_bounds {s : ℝ} (hs : 0 < s) :
    0 < Real.exp (-s) ∧ Real.exp (-s) < 1 := by
  constructor
  · exact Real.exp_pos _
  · have h : Real.exp (-s) < Real.exp 0 := Real.exp_lt_exp.mpr (by linarith)
    simpa using h

theorem tokenLoss_error_lipschitz {lam e1 e2 w : ℝ} (hw0 : 0 < w)
    (hw1 : w ≤ 1) :
    |tokenLoss lam e2 w - tokenLoss lam e1 w| ≤ |e2 - e1| := by
  unfold tokenLoss
  have h : (w * e2 - lam * Real.log w) - (w * e1 - lam * Real.log w)
      = w * (e2 - e1) := by ring
  rw [h, abs_mul, abs_of_pos hw0]
  exact mul_le_of_le_one_left (abs_nonneg (e2 - e1)) hw1

theorem tokenLoss_error_lower_lipschitz {lam e1 e2 w wmin : ℝ}
    (hwmin0 : 0 < wmin) (hwlow : wmin ≤ w) :
    wmin * |e2 - e1| ≤ |tokenLoss lam e2 w - tokenLoss lam e1 w| := by
  unfold tokenLoss
  have h : (w * e2 - lam * Real.log w) - (w * e1 - lam * Real.log w)
      = w * (e2 - e1) := by ring
  rw [h, abs_mul, abs_of_pos (lt_of_lt_of_le hwmin0 hwlow)]
  exact mul_le_mul_of_nonneg_right hwlow (abs_nonneg (e2 - e1))

theorem tokenLoss_hasDerivAt_error (lam e w : ℝ) :
    HasDerivAt (fun x : ℝ => tokenLoss lam x w) w e := by
  have h1 : HasDerivAt (fun x : ℝ => w * x) w e := by
    simpa using (hasDerivAt_id e).const_mul w
  have h2 : HasDerivAt (fun _ : ℝ => -(lam * Real.log w)) (0 : ℝ) e :=
    hasDerivAt_const e (-(lam * Real.log w))
  have h := h1.add h2
  have hfn : (fun x : ℝ => tokenLoss lam x w) =
      (fun x : ℝ => w * x) + (fun _ : ℝ => -(lam * Real.log w)) := by
    funext x; unfold tokenLoss; simp only [Pi.add_apply]; ring
  rw [hfn]
  simpa using h

theorem tokenLoss_hasDerivAt_weight {lam e w : ℝ} (hw : 0 < w) :
    HasDerivAt (fun x : ℝ => tokenLoss lam e x) (e - lam / w) w := by
  have h1 : HasDerivAt (fun x : ℝ => x * e) e w := by
    simpa using (hasDerivAt_id w).mul_const e
  have hlog : HasDerivAt (fun x : ℝ => Real.log x) w⁻¹ w :=
    Real.hasDerivAt_log (ne_of_gt hw)
  have h2 : HasDerivAt (fun x : ℝ => lam * Real.log x) (lam * w⁻¹) w :=
    hlog.const_mul lam
  have h := h1.sub h2
  have hfn : (fun x : ℝ => tokenLoss lam e x) =
      (fun x : ℝ => x * e) - (fun x : ℝ => lam * Real.log x) := by
    funext x; unfold tokenLoss; rfl
  rw [hfn]
  convert h using 1
  rw [div_eq_mul_inv]

/-- 逐 token 闭式负反馈权重：`e>0` 时 `clip(lam/e, w_min, 1)`；`e=0` 时取 1。 -/
def feedbackWeight (lam e wmin : ℝ) : ℝ :=
  if e ≤ 0 then 1 else max wmin (min 1 (lam / e))

/-- 把闭式负反馈权重代回 `tokenLoss` 得到的闭环损失。 -/
def feedbackLoss (lam e wmin : ℝ) : ℝ :=
  tokenLoss lam e (feedbackWeight lam e wmin)

theorem feedbackWeight_bounds {lam e wmin : ℝ} (_hlam : 0 ≤ lam)
    (he : 0 ≤ e) (_hwmin0 : 0 < wmin) (hwmin1 : wmin ≤ 1) :
    wmin ≤ feedbackWeight lam e wmin ∧ feedbackWeight lam e wmin ≤ 1 := by
  by_cases he0 : e ≤ 0
  · have heq : e = 0 := le_antisymm he0 he
    subst heq
    unfold feedbackWeight
    simp [hwmin1]
  · have hepos : 0 < e := lt_of_not_ge he0
    unfold feedbackWeight
    rw [if_neg he0]
    constructor
    · exact le_max_left wmin (min 1 (lam / e))
    · exact max_le hwmin1 (min_le_left 1 (lam / e))

theorem feedbackWeight_eq_clip {lam e wmin : ℝ} (he : 0 < e) :
    feedbackWeight lam e wmin = clipWeight lam e wmin := by
  unfold feedbackWeight clipWeight
  simp [not_le.mpr he]

theorem feedbackWeight_antitone_error {lam e1 e2 wmin : ℝ}
    (hlam : 0 < lam) (he1 : 0 < e1) (he12 : e1 ≤ e2) :
    feedbackWeight lam e2 wmin ≤ feedbackWeight lam e1 wmin := by
  have he2 : 0 < e2 := lt_of_lt_of_le he1 he12
  have hdiv : lam / e2 ≤ lam / e1 := by
    have hmul : (lam / e2) * (e1 * e2) = lam * e1 := by
      field_simp [ne_of_gt he1, ne_of_gt he2]
    have hmul2 : (lam / e1) * (e1 * e2) = lam * e2 := by
      field_simp [ne_of_gt he1, ne_of_gt he2]
    by_contra hnot
    have hlt : lam / e1 < lam / e2 := lt_of_not_ge hnot
    have hpos : 0 < e1 * e2 := mul_pos he1 he2
    have hlt' := mul_lt_mul_of_pos_right hlt hpos
    rw [hmul2, hmul] at hlt'
    nlinarith
  have hmin : min 1 (lam / e2) ≤ min 1 (lam / e1) :=
    min_le_min (le_refl 1) hdiv
  have hmax : max wmin (min 1 (lam / e2)) ≤ max wmin (min 1 (lam / e1)) :=
    max_le_max (le_refl wmin) hmin
  unfold feedbackWeight
  rw [if_neg (not_le.mpr he2), if_neg (not_le.mpr he1)]
  exact hmax

theorem feedbackLoss_eq_opt {lam e wmin : ℝ} (he : 0 < e) :
    feedbackLoss lam e wmin = tokenLoss lam e (clipWeight lam e wmin) := by
  unfold feedbackLoss
  rw [feedbackWeight_eq_clip he]

theorem feedbackLoss_nonneg {lam e wmin : ℝ} (hlam : 0 ≤ lam) (he : 0 ≤ e)
    (hwmin0 : 0 < wmin) (hwmin1 : wmin ≤ 1) :
    0 ≤ feedbackLoss lam e wmin := by
  unfold feedbackLoss
  have hb := feedbackWeight_bounds hlam he hwmin0 hwmin1
  have hwpos : 0 < feedbackWeight lam e wmin := lt_of_lt_of_le hwmin0 hb.1
  exact tokenLoss_nonneg hlam he hwpos hb.2

theorem feedbackLoss_eq_zero_iff {lam e wmin : ℝ} (hlam : 0 < lam)
    (he : 0 ≤ e) (hwmin0 : 0 < wmin) (hwmin1 : wmin ≤ 1) :
    feedbackLoss lam e wmin = 0 ↔ e = 0 := by
  constructor
  · intro hz
    unfold feedbackLoss at hz
    have hb := feedbackWeight_bounds (le_of_lt hlam) he hwmin0 hwmin1
    have hwpos : 0 < feedbackWeight lam e wmin := lt_of_lt_of_le hwmin0 hb.1
    exact (tokenLoss_eq_zero_iff hlam he hwpos hb.2).mp hz |>.1
  · intro he0
    subst he0
    unfold feedbackLoss feedbackWeight tokenLoss
    simp

theorem feedbackLoss_minimizes {lam e wmin w : ℝ}
    (hlam : 0 < lam) (he : 0 < e) (hwmin0 : 0 < wmin) (hwmin1 : wmin ≤ 1)
    (hwminw : wmin ≤ w) (hw : w ≤ 1) :
    feedbackLoss lam e wmin ≤ tokenLoss lam e w := by
  rw [feedbackLoss_eq_opt he]
  exact tokenLoss_min_at_clip hlam he hwmin0 hwmin1 hwminw hw

theorem feedbackLoss_le_error {lam e wmin : ℝ} (hlam : 0 < lam) (he : 0 ≤ e)
    (hwmin0 : 0 < wmin) (hwmin1 : wmin ≤ 1) :
    feedbackLoss lam e wmin ≤ e := by
  by_cases he0 : e = 0
  · subst he0
    unfold feedbackLoss feedbackWeight tokenLoss
    simp
  · have hepos : 0 < e := lt_of_le_of_ne he (Ne.symm he0)
    have h := tokenLoss_min_at_clip (lam := lam) (e := e) (wmin := wmin) (w := 1)
      hlam hepos hwmin0 hwmin1 hwmin1 (le_refl (1 : ℝ))
    rw [← feedbackLoss_eq_opt hepos, tokenLoss_weight_one] at h
    exact h

end

end UncertaintyWeightedJepa
