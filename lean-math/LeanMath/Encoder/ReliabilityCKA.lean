import Mathlib

set_option maxHeartbeats 800000

/-! # 重复观测下线性 CKA 的可靠性分解（DEV §2.2.130）

**问题来源。** C403 在 p0h / Flickr30k（每图 5 条 caption）上按 arXiv:2611.37526 §3
口径重测图文对齐：单条 caption 的线性 CKA 只有 0.054/0.018，5 条均值升到
0.169/0.062，外推到“无观测噪声”的 `CKA*` 为 0.322/0.161。这说明**单观测测量值
被观测噪声系统性压低**，而不说明配对信息变强。

**本文件的命题（只证代数/几何恒等式，不证收益）。**

* `R1`（精确分解）：`CKA_obs = CKA* · ρx · ρy`，`ρm = ‖B‖/‖V‖`。范数比值恒等式，
  不是近似；同时说明 `CKA*/CKA_obs = 1/(ρx ρy)` 只是 `W>0` 的重述，
  **不能**当作“对齐变好”的证据。
* `R2`（均值曲线）：`r` 个独立观测下 `V(r) = B + W/r`，故
  `‖V(r)‖² = ‖B‖² + 2⟨B,W⟩/r + ‖W‖²/r²`。内积展开，不含统计假设。
* `R3`（因子形式）：令 `T(r) = b r² + 2cr + w`，则 `A(r)² = b r² / T(r)`；
  写成 `r²` 标度是为了让单调性可在多项式交叉相乘里证，避开除法。
* `R4`（单调与上界）：`⟨B,W⟩ ≥ 0`、`‖W‖² ≥ 0`、`‖B‖ > 0` ⇒ `A(r)` 在 `r ≥ 1`
  单调不减且 `≤ 1`。**前提 `⟨B,W⟩ ≥ 0` 不可省**：若噪声与场景反相关，
  `A(r)` 会先降后升，“多观测一定更好”不成立。
* `R5`（Spearman–Brown 恰等）：若 `W = λB`（噪声与场景同向），则
  `A(r) = 1/(1+λ/r) = r/(r+λ)`，恰等于相关尺度的 Spearman–Brown。这解释了
  经典公式**只在比例噪声下精确**；一般 `(c,w)` 下 `A(r) ≥ SB(r)` 只做过数值
  扫描（C403 的 `scripts/`，20 万点无违反），本文件不形式化该不等式。

**边界（必须与结论一起读）。**
- 命题只作用于**线性核 CKA**，不迁移到 cosine 检索 top-1、ridge `R²`、decoder CE。
  C403 的 3× CKA 抬升与 C233“五句均值未改善 dual prediction”可以同时成立，
  故不得用本分解替检索结论背书。
- `B`、`W` 必须由**同 scene 重复观测**估计；`R` 有限时 `CKA*` 是模型外推量。
  原始 caption 顺序若不可交换（C403 实测 `V₀=29.5` vs `V₄=7.5`），必须先逐图
  随机化，否则 `b`、`c` 都被顺序污染。
- 不证：`A(r) ≥ SB(r)` 的一般不等式、`CKA*` 的有限样本偏差、去共模（C215）后
  残差几何的绝对水平、任何训练或检索收益。
-/

namespace ReliabilityCKA

open Real

/-- `r` 个独立观测下 `‖V(r)‖²` 的 `r²` 标度：`T(r) = b r² + 2cr + w = r²‖V(r)‖²`，
其中 `b = ‖B‖²`、`c = ⟨B,W⟩`、`w = ‖W‖²`。 -/
noncomputable def Tq (b c w r : ℝ) : ℝ := b * r ^ 2 + 2 * c * r + w

/-- 可靠性因子，写成 `r²` 标度形式：`A(r)² = b r² / T(r)`。 -/
noncomputable def A (b c w r : ℝ) : ℝ := sqrt (b * r ^ 2 / Tq b c w r)

/-- 单观测可靠性 `ρ = A(1)`。 -/
noncomputable def rho (b c w : ℝ) : ℝ := sqrt (b / (b + 2 * c + w))

/-- 线性 CKA：分子为跨模态场景协方差的范数平方，分母为两侧自协方差范数之积。 -/
noncomputable def cka (cross cx cy : ℝ) : ℝ := cross / (cx * cy)

/-- 相关尺度的 Spearman–Brown 预测：`SB(r) = r ρ / (1 + (r-1) ρ)`。 -/
noncomputable def spearmanBrown (r0 r : ℝ) : ℝ := r * r0 / (1 + (r - 1) * r0)

/-! ### R1：精确分解 -/

/-- `CKA_obs = CKA* · ρx · ρy`。两侧分母非零即成立，无统计假设。 -/
theorem cka_factorization (cross bx cy vx vy : ℝ) (hbx : bx ≠ 0) (hby : cy ≠ 0)
    (hvx : vx ≠ 0) (hvy : vy ≠ 0) :
    cka cross vx vy = cka cross bx cy * (bx / vx) * (cy / vy) := by
  unfold cka
  field_simp

/-- 分解的推论：校正倍率恒等于 `1/(ρx ρy)`，与跨模态协方差 `cross` 无关。 -/
theorem star_over_obs (cross bx cy vx vy : ℝ) (hc : cross ≠ 0) (hbx : bx ≠ 0)
    (hby : cy ≠ 0) (hvx : vx ≠ 0) (hvy : vy ≠ 0) :
    cka cross bx cy / cka cross vx vy = (vx / bx) * (vy / cy) := by
  unfold cka
  field_simp

/-! ### R2：均值协方差的范数展开 -/

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- `‖V(r)‖² = ‖B‖² + 2⟨B,W⟩/r + ‖W‖²/r²`，其中 `V(r) = B + W/r`。 -/
theorem norm_sq_mean (B W : E) (r : ℝ) (hr : 0 < r) :
    ‖B + r⁻¹ • W‖ ^ 2 = ‖B‖ ^ 2 + 2 * r⁻¹ * inner ℝ B W + (r ^ 2)⁻¹ * ‖W‖ ^ 2 := by
  have hpos : (0 : ℝ) < r⁻¹ := inv_pos.2 hr
  rw [norm_add_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
    abs_of_pos hpos]
  field_simp

/-! ### R3：因子形式与单观测极限 -/

/-- `T(r) = r² (b + 2c/r + w/r²)`。 -/
theorem Tq_eq_scaled (b c w r : ℝ) (hr : r ≠ 0) :
    Tq b c w r = r ^ 2 * (b + 2 * c / r + w / r ^ 2) := by
  unfold Tq
  field_simp

/-- `A(1) = ρ`：一个观测时“校正”是恒等，不存在凭空增益。 -/
theorem A_one (b c w : ℝ) : A b c w 1 = rho b c w := by
  unfold A rho Tq
  norm_num

/-! ### R4：单调性与上界 -/

/-- `T(r) > 0`（`b > 0`、`c, w, r ≥ 0`）。 -/
theorem Tq_pos (b c w r : ℝ) (hb : 0 < b) (hc : 0 ≤ c) (hw : 0 ≤ w) (hr : 0 < r) :
    0 < Tq b c w r := by
  unfold Tq
  have h1 : 0 < b * r ^ 2 := mul_pos hb (pow_pos hr 2)
  nlinarith [mul_nonneg hc hr.le, hw]

/-- `A(r)` 单调不减（`r ≥ 1`，`⟨B,W⟩ ≥ 0`）。 -/
theorem A_monotone (b c w r r' : ℝ) (hb : 0 < b) (hc : 0 ≤ c) (hw : 0 ≤ w)
    (hr1 : 1 ≤ r) (hrr : r ≤ r') :
    A b c w r ≤ A b c w r' := by
  have hr0 : (0 : ℝ) < r := lt_of_lt_of_le zero_lt_one hr1
  have hr'0 : (0 : ℝ) < r' := lt_of_lt_of_le hr0 hrr
  have hT : 0 < Tq b c w r := Tq_pos b c w r hb hc hw hr0
  have hT' : 0 < Tq b c w r' := Tq_pos b c w r' hb hc hw hr'0
  -- 交叉相乘的关键恒等式：`r'² T(r) - r² T(r') = (r'-r)(2c r r' + w(r'+r))`。
  have hprod : 0 ≤ (r' - r) * (2 * c * r * r' + w * (r' + r)) := by
    refine mul_nonneg (sub_nonneg.2 hrr) ?_
    nlinarith [mul_nonneg hc (mul_nonneg hr0.le hr'0.le),
      mul_nonneg hw (add_nonneg hr0.le hr'0.le)]
  have hkey : r ^ 2 * Tq b c w r' ≤ r' ^ 2 * Tq b c w r := by
    have hid : r' ^ 2 * Tq b c w r - r ^ 2 * Tq b c w r'
        = (r' - r) * (2 * c * r * r' + w * (r' + r)) := by
      unfold Tq
      ring
    linarith [hprod, hid]
  -- `b r²/T(r) ≤ b r'²/T(r')`：两边同乘正分母后即 `hkey`。
  have hdiff : b * r ^ 2 / Tq b c w r - b * r' ^ 2 / Tq b c w r'
      = -(b * (r' ^ 2 * Tq b c w r - r ^ 2 * Tq b c w r'))
        / (Tq b c w r * Tq b c w r') := by
    field_simp
    ring
  have hnum : 0 ≤ b * (r' ^ 2 * Tq b c w r - r ^ 2 * Tq b c w r') :=
    mul_nonneg hb.le (by linarith [hkey])
  have hden : (0 : ℝ) < Tq b c w r * Tq b c w r' := mul_pos hT hT'
  have hsub : 0 ≤ b * r' ^ 2 / Tq b c w r' - b * r ^ 2 / Tq b c w r := by
    have : b * r' ^ 2 / Tq b c w r' - b * r ^ 2 / Tq b c w r
        = (b * (r' ^ 2 * Tq b c w r - r ^ 2 * Tq b c w r'))
          / (Tq b c w r * Tq b c w r') := by
      field_simp
    rw [this]
    exact div_nonneg hnum hden.le
  unfold A
  exact sqrt_le_sqrt (sub_nonneg.1 hsub)

/-- `A(r) ≤ 1`：可靠性是范数比值，不会超过 1（`⟨B,W⟩ ≥ 0`、`‖W‖² ≥ 0`）。 -/
theorem A_le_one (b c w r : ℝ) (hb : 0 < b) (hc : 0 ≤ c) (hw : 0 ≤ w)
    (hr : 0 < r) :
    A b c w r ≤ 1 := by
  have hT : 0 < Tq b c w r := Tq_pos b c w r hb hc hw hr
  have hle : b * r ^ 2 ≤ Tq b c w r := by
    unfold Tq
    nlinarith [mul_nonneg hc hr.le, hw]
  unfold A
  rw [Real.sqrt_le_one]
  rw [div_le_one hT]
  exact hle

/-! ### R5：比例噪声下 Spearman–Brown 恰等 -/

/-- `W = λB` 时 `T(r) = b (r+λ)²`，故 `A(r) = r/(r+λ)`。 -/
theorem A_proportional (b lam r : ℝ) (hb : 0 < b) (hlam : 0 ≤ lam) (hr : 0 < r) :
    A b (lam * b) (lam ^ 2 * b) r = r / (r + lam) := by
  have hsum : (0 : ℝ) < r + lam := by linarith
  have hden : Tq b (lam * b) (lam ^ 2 * b) r = b * (r + lam) ^ 2 := by
    unfold Tq
    ring
  have hq : b * r ^ 2 / Tq b (lam * b) (lam ^ 2 * b) r = (r / (r + lam)) ^ 2 := by
    rw [hden]
    field_simp
  unfold A
  rw [hq]
  exact Real.sqrt_sq (by positivity : (0 : ℝ) ≤ r / (r + lam))

/-- 同一情形下 `A(r)` 恰等于以 `ρ = 1/(1+λ)` 代入的相关尺度 Spearman–Brown。 -/
theorem A_proportional_eq_sb (b lam r : ℝ) (hb : 0 < b) (hlam : 0 ≤ lam)
    (hr : 0 < r) :
    A b (lam * b) (lam ^ 2 * b) r = spearmanBrown (1 / (1 + lam)) r := by
  rw [A_proportional b lam r hb hlam hr]
  unfold spearmanBrown
  have hpos : (0 : ℝ) < 1 + lam := by linarith
  have hsum : (0 : ℝ) < r + lam := by linarith
  have hne : r + lam ≠ 0 := ne_of_gt hsum
  have hne1 : (1 : ℝ) + lam ≠ 0 := ne_of_gt hpos
  field_simp
  rw [show (1 : ℝ) + lam + (r - 1) = r + lam by ring, div_self hne]

end ReliabilityCKA
