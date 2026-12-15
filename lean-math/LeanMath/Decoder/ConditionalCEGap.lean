import LeanMath.Encoder.OwnDonorContrast

/-! # 单差 CE 间隔的先验敏感性（DEV §2.2.139）

§2.2.129 的 own−donor **双差** $\Delta$ 让 LSE 精确相消，因此对源无关先验不变。
本文件补上另一半：**单差** $\Delta_s=\mathrm{CE}(z_d,y)-\mathrm{CE}(z_o,y)$ 不具这一性质。

1. `singleGap_eq_lse_diff`：单差显式含有两个不同条件各自的归一化项
   $\mathrm{LSE}(z_d)-\mathrm{LSE}(z_o)$，它们一般不相消；
2. `singleGap_zero_of_eq`：两条件 logits 相同 ⇒ 单差为 0（门在「条件被忽略」时读 0）；
3. `twoClassGap` / `singleGap_two_class`：二分类、目标类 0、$z_o=(0,0)$、$z_d=(0,c)$、
   先验 $p=(k,0)$ 时单差恰为 $\log\big(1+\frac{e^{c}-1}{e^{k}+1}\big)$；
4. `twoClassGap_antitone`：$c>0$ 时该式关于先验强度 $k$ 单调不增；
5. `twoClassGap_zero_pos`：$k=0$ 且 $c>0$ 时严格为正。

由此得到门的边界：**强先验会把同一内容差压向 0**，所以单差的空结果不能单独证明
「Z 没有实例内容」；要做先验不变的读数，必须用 §2.2.129 的双差或显式控制词。

不覆盖：真实词表、优化可达、语义、检索或训练收益；也不证明双差在真实 decoder 上非零。
-/

namespace ConditionalCEGap

noncomputable section

open scoped BigOperators

/-- 单差：`CE(zd, y) − CE(zo, y)`，直接复用 §2.2.129 的 `ce`。 -/
def singleGap {n : ℕ} (zo zd : Fin n → ℝ) (y : Fin n) : ℝ :=
  OwnDonorContrast.ce zd y - OwnDonorContrast.ce zo y

/-- S1：单差里两个 LSE 来自不同条件，一般不相消。 -/
theorem singleGap_eq_lse_diff {n : ℕ} (zo zd : Fin n → ℝ) (y : Fin n) :
    singleGap zo zd y = (Real.log (∑ i, Real.exp (zd i)) - Real.log (∑ i, Real.exp (zo i)))
      - (zd y - zo y) := by
  unfold singleGap OwnDonorContrast.ce
  ring

/-- S2：两条件 logits 相同 ⇒ 单差为 0。 -/
theorem singleGap_zero_of_eq {n : ℕ} (zo : Fin n → ℝ) (y : Fin n) :
    singleGap zo zo y = 0 := by
  unfold singleGap OwnDonorContrast.ce
  ring

/-- 二分类单差的闭式：目标类 0，`zo = (k,0)`、`zd = (k,c)`（先验 `(k,0)` 已并入）。 -/
def twoClassGap (c k : ℝ) : ℝ :=
  Real.log (Real.exp k + Real.exp c) - Real.log (Real.exp k + 1)

/-- S3：`twoClassGap c k = log (1 + (e^c − 1)/(e^k + 1))`。 -/
theorem singleGap_two_class (c k : ℝ) :
    twoClassGap c k = Real.log (1 + (Real.exp c - 1) / (Real.exp k + 1)) := by
  unfold twoClassGap
  have hk : (0:ℝ) < Real.exp k + 1 := by positivity
  have hfac : (1:ℝ) + (Real.exp c - 1) / (Real.exp k + 1)
      = (Real.exp k + Real.exp c) / (Real.exp k + 1) := by
    field_simp
    ring
  have h2 : (0:ℝ) < 1 + (Real.exp c - 1) / (Real.exp k + 1) := by
    rw [hfac]
    positivity
  have h1 : Real.exp k + Real.exp c
      = (Real.exp k + 1) * (1 + (Real.exp c - 1) / (Real.exp k + 1)) := by
    rw [hfac]
    field_simp
  rw [h1, Real.log_mul (ne_of_gt hk) (ne_of_gt h2)]
  ring

/-- S4：`c>0` 时单差关于先验强度 `k` 单调不增（先验越强，同一内容差被压得越小）。 -/
theorem twoClassGap_antitone (c : ℝ) (hc : 0 < c) :
    Antitone (fun k => twoClassGap c k) := by
  intro k1 k2 hk
  change twoClassGap c k2 ≤ twoClassGap c k1
  rw [singleGap_two_class, singleGap_two_class]
  have hpos : (0:ℝ) < Real.exp c - 1 := by
    have := Real.one_lt_exp_iff.mpr hc
    linarith
  have hd1 : (0:ℝ) < Real.exp k1 + 1 := by positivity
  have hd2 : Real.exp k1 + 1 ≤ Real.exp k2 + 1 := by
    have := Real.exp_le_exp.mpr hk
    linarith
  have hfrac : (Real.exp c - 1) / (Real.exp k2 + 1) ≤ (Real.exp c - 1) / (Real.exp k1 + 1) :=
    div_le_div_of_nonneg_left (le_of_lt hpos) hd1 hd2
  have h1 : (0:ℝ) < 1 + (Real.exp c - 1) / (Real.exp k1 + 1) := by
    have : (0:ℝ) < (Real.exp c - 1) / (Real.exp k1 + 1) := div_pos hpos hd1
    linarith
  have h2 : (0:ℝ) < 1 + (Real.exp c - 1) / (Real.exp k2 + 1) := by
    have : (0:ℝ) < (Real.exp c - 1) / (Real.exp k2 + 1) := div_pos hpos (by positivity)
    linarith
  exact Real.log_le_log h2 (by linarith)

/-- S5：无先验（`k=0`）且 `c>0` 时单差严格为正。 -/
theorem twoClassGap_zero_pos (c : ℝ) (hc : 0 < c) : 0 < twoClassGap c 0 := by
  rw [singleGap_two_class]
  have hpos : (0:ℝ) < Real.exp c - 1 := by
    have := Real.one_lt_exp_iff.mpr hc
    linarith
  have hden : (0:ℝ) < Real.exp 0 + 1 := by positivity
  have hfrac : (0:ℝ) < (Real.exp c - 1) / (Real.exp 0 + 1) := div_pos hpos hden
  exact Real.log_pos (by linarith)

/-- 真词 logit 的 own−donor 差（先验无关的线性统计）。 -/
def logitGap {n : ℕ} (zo zd : Fin n → ℝ) (y : Fin n) : ℝ := zo y - zd y

/-- S6：加性词先验 `p`（两条件共用）不改变 `logitGap`。 -/
theorem logitGap_add_prior {n : ℕ} (co cd p : Fin n → ℝ) (y : Fin n) :
    logitGap (fun i => co i + p i) (fun i => cd i + p i) y = logitGap co cd y := by
  unfold logitGap
  ring

/-- S7：CE 单差 = `logitGap` + 两个 LSE 之差 ⇒ 单差的先验敏感性全部来自 LSE 项。 -/
theorem singleGap_eq_logitGap_add_lse {n : ℕ} (zo zd : Fin n → ℝ) (y : Fin n) :
    singleGap zo zd y
      = logitGap zo zd y
        + (Real.log (∑ i, Real.exp (zd i)) - Real.log (∑ i, Real.exp (zo i))) := by
  unfold singleGap logitGap OwnDonorContrast.ce
  ring


end

end ConditionalCEGap
