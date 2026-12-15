import Mathlib

/-! # 目标侧最小编辑反事实：gap 与损失下界证书

对应 `math/dev.md` §2.2.128。C325/C327/C328/C332/C337 的 source-side 反事实
（目标不变、换源）已实测阴性：源对 decoder 几乎无影响，压平源是最便宜的下降方向。
本节形式化它的对偶——**源不变、只把一个被 mask 的内容词换成同类候选词**——的
两条一阶事实：

1. 同一 logits 分布对**同一标签**的 CE 相等；但源不敏感只给出与源无关的分布，
   同一分布对两个不同标签 `w`、`w'` 的 CE 一般不同，因此**不能**推出 `g = 0`。
   零 gap 时损失为 `softplus m`，且 `m > 0` 时严格大于 `log 2`；
2. `softplus (m - g) < log 2 ↔ g > m`，因此"损失跌破 `log 2`"是逐样本总 gap
   超过 margin 的充要证书；批量平均跌破 `log 2` 则**存在**至少一个样本 `g > m`。

这些都只是实数恒等式、`Real.softplus` 的单调性与反证。它们**不**证明优化可达、
不证明 100 步能到 `g > m` 或 `δ > 0`、也不证明 other-image 特异性、视觉真实性、
语义对齐或 instance 检索收益；也不排除"多数样本 gap 很小、少数样本 gap 很大"
的混合解。`δ` 只相对选定参考源；own 与 donor 的差才消去共同参考先验。
-/

namespace MinimalPairGap

noncomputable section

/-- `softplus x = log (1 + exp x)`，与损失里的写法一致。 -/
def softplus (x : ℝ) : ℝ := Real.log (1 + Real.exp x)

/-- 交叉熵：logits 经 softmax 后对标签 `y` 的负对数似然。 -/
def ce {n : ℕ} (logits : Fin n → ℝ) (y : Fin n) : ℝ :=
  -Real.log (Real.exp (logits y) / ∑ i, Real.exp (logits i))

/-- 两个候选 logits 相同 ⇒ 交叉熵相同。 -/
theorem ce_eq_of_logits_eq {n : ℕ} {l l' : Fin n → ℝ} (h : l = l') (y : Fin n) :
    ce l y = ce l' y := by
  rw [h]

/-- 两条 CE 相等是本式为零的充分条件（但**不是**源不变时的结论：源不变只说明
分布与源无关，同一个分布对两个不同标签的 CE 一般不相等）。 -/
theorem gap_eq_zero_of_ce_eq {a b : ℝ} (h : a = b) : a - b = 0 := by
  linarith

/-- 分解恒等式（对应 §2.2.128 M1'）：总 gap = 参考源上的先验 gap + 差分层 `δ`。
源不敏感当且仅当 `δ = 0`，因此图像证据只由 `δ` 承载。 -/
theorem gap_eq_prior_add_delta {n : ℕ} {S : Type*} (L : S → Fin n → ℝ) (s s0 : S)
    (w w' : Fin n) :
    (ce (L s) w' - ce (L s) w)
      = (ce (L s0) w' - ce (L s0) w)
        + ((ce (L s) w' - ce (L s0) w') - (ce (L s) w - ce (L s0) w)) := by
  ring

/-- own 与 donor 的差分（对应 §2.2.128 式 128.6）：两者相对同一参考源的
`δ` 相减时，共同的 `g_prior(s0)` 精确抵消。这只是代数恒等式；它不证明
donor 是语义负例，也不证明该差值代表视觉真实性或语义对齐。 -/
theorem delta_sub_delta_eq_gap_sub_gap {n : ℕ} {S : Type*}
    (L : S → Fin n → ℝ) (s s0 sd : S) (w w' : Fin n) :
    ((ce (L s) w' - ce (L s0) w') - (ce (L s) w - ce (L s0) w))
      - ((ce (L sd) w' - ce (L s0) w') - (ce (L sd) w - ce (L s0) w))
      = (ce (L s) w' - ce (L s) w) - (ce (L sd) w' - ce (L sd) w) := by
  ring

/-- `softplus 0 = log 2`。 -/
theorem softplus_zero : softplus 0 = Real.log 2 := by
  unfold softplus
  rw [Real.exp_zero]
  norm_num

/-- `softplus` 严格单调。 -/
theorem softplus_strictMono : StrictMono softplus := by
  intro a b hab
  have hexp : Real.exp a < Real.exp b := Real.exp_lt_exp.mpr hab
  have hpos : (0 : ℝ) < 1 + Real.exp a := by
    have := Real.exp_pos a
    linarith
  exact Real.log_lt_log hpos (by linarith)

/-- `m > 0` 时 `softplus m > log 2`：源不敏感解把损失停在严格高于 `log 2` 处。 -/
theorem log_two_lt_softplus (m : ℝ) (hm : 0 < m) : Real.log 2 < softplus m := by
  rw [← softplus_zero]
  exact softplus_strictMono hm

/-- 单样本证书：损失低于 `log 2` 当且仅当 gap 超过 margin。 -/
theorem loss_lt_log_two_iff (m g : ℝ) :
    softplus (m - g) < Real.log 2 ↔ m < g := by
  rw [← softplus_zero, softplus_strictMono.lt_iff_lt]
  constructor <;> intro h <;> linarith

/-- 全部样本 `g ≤ m` ⇒ 平均损失不低于 `log 2`。 -/
theorem mean_ge_log_two_of_all_le {ι : Type*} (s : Finset ι) (hs : s.Nonempty)
    (g : ι → ℝ) (m : ℝ) (h : ∀ i ∈ s, g i ≤ m) :
    Real.log 2 ≤ (∑ i ∈ s, softplus (m - g i)) / (s.card : ℝ) := by
  have hterm : ∀ i ∈ s, Real.log 2 ≤ softplus (m - g i) := by
    intro i hi
    rw [← softplus_zero]
    exact softplus_strictMono.monotone (by linarith [h i hi])
  have hsum : (s.card : ℝ) * Real.log 2 ≤ ∑ i ∈ s, softplus (m - g i) := by
    calc (s.card : ℝ) * Real.log 2
        = ∑ _i ∈ s, Real.log 2 := by
          rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ i ∈ s, softplus (m - g i) := Finset.sum_le_sum hterm
  have hcard : (0 : ℝ) < (s.card : ℝ) := by
    exact_mod_cast Finset.card_pos.mpr hs
  rw [le_div_iff₀ hcard]
  calc Real.log 2 * (s.card : ℝ) = (s.card : ℝ) * Real.log 2 := by ring
    _ ≤ _ := hsum

/-- 平均损失低于 `log 2` ⇒ 存在一个样本的 `gap` 超过 margin。 -/
theorem exists_gt_of_mean_lt_log_two {ι : Type*} (s : Finset ι) (hs : s.Nonempty)
    (g : ι → ℝ) (m : ℝ)
    (h : (∑ i ∈ s, softplus (m - g i)) / (s.card : ℝ) < Real.log 2) :
    ∃ i ∈ s, m < g i := by
  by_contra hc
  push Not at hc
  exact absurd h (not_lt.mpr (mean_ge_log_two_of_all_le s hs g m hc))

end

end MinimalPairGap
