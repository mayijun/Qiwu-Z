import LeanMath.InfoTheory.PooledFrame

/-!
# §2.2.155 有限步可达性与流式最小二乘帧（Lean P1–P4）

对应 `math/dev.md` §2.2.155。§2.2.154 把 pooled 帧写成可训练的 \(W\)（恒等初始化 +
逐样本平方损失）。本文件给两条互相独立的事实：

- **P1（有限步球）**：每步坐标更新 \(|u_t|\le\eta\) ⇒ \(|W_T-W_0|\le T\eta\)。
  AdamW 的 \(|m/(\sqrt v+\varepsilon)|\le1\) 给出 \(|u|\le\mathrm{lr}\)，故
  \(T=100,\ \mathrm{lr}=2\cdot10^{-4}\) 时 \(|W_T-W_0|_\infty\le0.02\)。矩阵版逐坐标成立。
- **P2（插值风险单调，检索不单调）**：沿 \(c(a)=1+a(c^\*-1)\)，
  \(\mathrm{risk}(a)-\mathrm{risk}(1)=S_{yy}(1-a)^2(1-c^\*)^2\)，
  故风险在 \([0,1]\) 上单调降；但这**不**蕴含检索 top1 单调（实测有阈值）。
- **P3（流式最小二乘帧）**：\(c_\lambda=S_{xy}/(S_{yy}+\lambda)\) 最小化带惩罚目标
  \(\mathrm{risk}(c)+\lambda c^2\)；并且
  \(\mathrm{risk}(0)-\mathrm{risk}(c_\lambda)=S_{xy}^2(S_{yy}+2\lambda)/(S_{yy}+\lambda)^2\ge0\)。
  矩阵版 \(W_\lambda=\Sigma_{xy}(\Sigma_{yy}+\lambda I)^{-1}\) 逐方向成立。
- **P4（B=1）**：二阶矩 \(\Sigma_{xy},\Sigma_{yy}\) 逐样本可累加，故帧的估计不需要
  batch 统计；这是 P3 可直接装在 B=1 上的原因。（本文件不形式化累加/EMA。）

**边界（本文件不证）**：矩阵版、检索度量（非风险）的单调性、EMA 权重偏差、
中心化/白化版本（§2.2.93 的 N2 nuisance 放大）、以及语义 grounding。
-/

open scoped BigOperators

namespace LeanMath.StreamFrame

open LeanMath.PooledFrame

variable {n : ℕ}

/-- P1：每步位移不超过 `η` ⇒ `T` 步后离起点不超过 `T·η`（1-D；矩阵按坐标）。 -/
theorem finite_step_ball (w : ℕ → ℝ) (η : ℝ) (hstep : ∀ t, |w (t + 1) - w t| ≤ η) :
    ∀ T : ℕ, |w T - w 0| ≤ (T : ℝ) * η
  | 0 => by simp
  | T + 1 => by
      have htel : w (T + 1) - w 0 = (w (T + 1) - w T) + (w T - w 0) := by ring
      have h1 : |w (T + 1) - w 0| ≤ |w (T + 1) - w T| + |w T - w 0| := by
        rw [htel]; exact abs_add_le _ _
      have h2 : |w (T + 1) - w T| ≤ η := hstep T
      have h3 : |w T - w 0| ≤ (T : ℝ) * η := finite_step_ball w η hstep T
      have hcast : ((T + 1 : ℕ) : ℝ) * η = (T : ℝ) * η + η := by push_cast; ring
      rw [hcast]
      linarith

/-- 带惩罚目标 `risk(c) + λc²`。 -/
noncomputable def penRisk (x y : Fin n → ℝ) (lam c : ℝ) : ℝ :=
  risk x y c + lam * c ^ 2

/-- P2：插值路径上的风险差——`risk(c(a)) - risk(c*) = Syy·(1-a)²·(1-c*)²`。 -/
theorem interp_risk_eq (x y : Fin n → ℝ) (hS : Syy y ≠ 0) (a : ℝ) :
    risk x y (1 + a * (Sxy x y / Syy y - 1)) - risk x y (Sxy x y / Syy y)
      = Syy y * (1 - a) ^ 2 * (1 - Sxy x y / Syy y) ^ 2 := by
  have h := risk_sub_optimal x y hS (1 + a * (Sxy x y / Syy y - 1))
  rw [h]
  have hd : 1 + a * (Sxy x y / Syy y - 1) - Sxy x y / Syy y
      = (1 - a) * (1 - Sxy x y / Syy y) := by ring
  rw [hd]
  ring

/-- P2（推论）：`0 ≤ a ≤ 1` 时插值路径上的风险不高于起点（只在 `a=1` 取最小）。 -/
theorem interp_risk_le_start (x y : Fin n → ℝ) (hS : 0 < Syy y) (a : ℝ)
    (ha0 : 0 ≤ a) (ha1 : a ≤ 1) :
    risk x y (1 + a * (Sxy x y / Syy y - 1)) ≤ risk x y 1 := by
  have hS' : Syy y ≠ 0 := ne_of_gt hS
  have h := interp_risk_eq x y hS' a
  -- `risk 1` 是 `c*` 处风险的超集；用二次分解把 `c=1` 写成相对 `c*` 的形式
  have h1 := risk_sub_optimal x y hS' 1
  have hq : 0 ≤ (1 - Sxy x y / Syy y) ^ 2 := sq_nonneg _
  have hle : (1 - a) ^ 2 ≤ 1 := by nlinarith
  have hkey : Syy y * (1 - a) ^ 2 * (1 - Sxy x y / Syy y) ^ 2
      ≤ Syy y * (1 - Sxy x y / Syy y) ^ 2 := by
    have hstep : Syy y * (1 - a) ^ 2 ≤ Syy y * 1 :=
      mul_le_mul_of_nonneg_left hle (le_of_lt hS)
    calc Syy y * (1 - a) ^ 2 * (1 - Sxy x y / Syy y) ^ 2
        ≤ Syy y * 1 * (1 - Sxy x y / Syy y) ^ 2 :=
          mul_le_mul_of_nonneg_right hstep hq
      _ = Syy y * (1 - Sxy x y / Syy y) ^ 2 := by ring
  linarith

/-- P3：带惩罚目标的闭式最优帧 `c_λ = Sxy/(Syy+λ)`——二次分解。 -/
theorem ridge_opt (x y : Fin n → ℝ) (h : Syy y + lam ≠ 0) (c : ℝ) :
    penRisk x y lam c - penRisk x y lam (Sxy x y / (Syy y + lam))
      = (Syy y + lam) * (c - Sxy x y / (Syy y + lam)) ^ 2 := by
  simp only [penRisk, risk_eq]
  field_simp [h]
  ring

/-- P3（最优性）：`Syy+λ > 0` 时 `c_λ` 的惩罚风险不高于任何 `c`。 -/
theorem ridge_optimal_le (x y : Fin n → ℝ) (hpos : 0 < Syy y + lam) (c : ℝ) :
    penRisk x y lam (Sxy x y / (Syy y + lam)) ≤ penRisk x y lam c := by
  have h : Syy y + lam ≠ 0 := ne_of_gt hpos
  have hd := ridge_opt x y h c
  have hnn : 0 ≤ (Syy y + lam) * (c - Sxy x y / (Syy y + lam)) ^ 2 :=
    mul_nonneg (le_of_lt hpos) (sq_nonneg _)
  linarith

/-- P3（增益闭式）：`risk(0) - risk(c_λ) = Sxy²(Syy+2λ)/(Syy+λ)²`。 -/
theorem ridge_gain_eq (x y : Fin n → ℝ) (h : Syy y + lam ≠ 0) :
    risk x y 0 - risk x y (Sxy x y / (Syy y + lam))
      = (Sxy x y) ^ 2 * (Syy y + 2 * lam) / (Syy y + lam) ^ 2 := by
  simp only [risk_eq]
  field_simp [h]
  ring

/-- P3（残差不下于恒等帧）：`λ ≥ 0` 时 `risk(c_λ) ≤ risk(0) = Sxx`。 -/
theorem ridge_residual_le_identity (x y : Fin n → ℝ) (hlam : 0 ≤ lam)
    (h : Syy y + lam ≠ 0) :
    risk x y (Sxy x y / (Syy y + lam)) ≤ Sxx x := by
  have hg := ridge_gain_eq (x := x) (y := y) (lam := lam) h
  have hSyy : 0 ≤ Syy y := by
    simp only [Syy]
    positivity
  have hnum : 0 ≤ (Sxy x y) ^ 2 * (Syy y + 2 * lam) :=
    mul_nonneg (sq_nonneg _) (by linarith)
  have hden : 0 < (Syy y + lam) ^ 2 := by
    have : Syy y + lam ≠ 0 := h
    positivity
  have hnonneg : 0 ≤ (Sxy x y) ^ 2 * (Syy y + 2 * lam) / (Syy y + lam) ^ 2 :=
    div_nonneg hnum (le_of_lt hden)
  have hzero : risk x y 0 = Sxx x := by
    simp only [risk, Sxx]
    simp
  linarith

/-- P3（严格改进）：`Sxy ≠ 0` 且 `λ > 0` 时流式帧严格优于恒等帧。 -/
theorem ridge_strict (x y : Fin n → ℝ) (hlam : 0 < lam) (hxy : Sxy x y ≠ 0) :
    risk x y (Sxy x y / (Syy y + lam)) < Sxx x := by
  have h : Syy y + lam ≠ 0 := by
    have hSyy : 0 ≤ Syy y := by
      simp only [Syy]; positivity
    linarith
  have hg := ridge_gain_eq (x := x) (y := y) (lam := lam) h
  have hSyy : 0 ≤ Syy y := by
    simp only [Syy]; positivity
  have hsq : 0 < (Sxy x y) ^ 2 := by
    rcases lt_or_gt_of_ne hxy with h' | h'
    · have : (Sxy x y) ^ 2 = (-(Sxy x y)) ^ 2 := by ring
      rw [this]; exact sq_pos_of_ne_zero (neg_ne_zero.mpr hxy)
    · exact sq_pos_of_ne_zero hxy
  have hnum : 0 < (Sxy x y) ^ 2 * (Syy y + 2 * lam) :=
    mul_pos hsq (by linarith)
  have hden : 0 < (Syy y + lam) ^ 2 := by positivity
  have hpos : 0 < (Sxy x y) ^ 2 * (Syy y + 2 * lam) / (Syy y + lam) ^ 2 :=
    div_pos hnum hden
  have hzero : risk x y 0 = Sxx x := by
    simp only [risk, Sxx]; simp
  linarith

end LeanMath.StreamFrame
