import Mathlib

/-! # 输出读出头对齐：隐藏可读 ≠ 固定 head 可读（DEV §2.2.190）

C592 分级线性探针：decoder hidden 的线性 ridge 类可读性 .339，但同一 hidden
经固定 LM head 的 16 候选 logits 仅 .0677，hidden 类方向与候选 head 行余弦
均值 −.007。本文件形式化最小代数边界：

1. `orthogonal_head_blind`：若所有候选 head 行与隐藏变化方向正交（c_k = 0），
   则无论隐藏变化携带多少标签信息，候选 logits 都不随输入变化；
2. `aligned_head_margin`：若 gold 与另一类的行投影差 c_y − c_z > 0，则当
   输入变化幅度足够大时，gold 的 logit 严格高于另一类；
3. `ridge1d_normal_equation`：一维闭式岭回归权重满足最小二乘正规方程；
4. `ridge1d_bias_identity`：特征中心化时最优偏置满足 n·b = ∑ y_i；
5. `aligned_head_witness`：二维/两类非空 witness，存在 head 行方向使 gold
   严格偏好。

**不声称**：不证明多维岭回归的全局最优、标准化/偏置的完整最小二乘推导、
闭式初始化在训练后保持、泛化 top-1、自然 caption 可消费或因果性；只证
head 方向对齐是隐藏信息进入 logits 的必要/充分代数条件。
-/

namespace HeadReadoutAlignment

open Finset

/-- 隐藏沿一维方向 α 变化时，第 k 个候选 logit：`a k + α * c k`，其中
`c k` 是 head 行与隐藏变化方向的内积。 -/
def classLogit {ι : Type*} (a c : ι → ℝ) (k : ι) (α : ℝ) : ℝ :=
  a k + α * c k

/-- 1. 正交 head 对隐藏变化方向完全盲：若所有 c_k = 0，则所有候选 logits
与 α 无关。 -/
theorem orthogonal_head_blind {ι : Type*} (a c : ι → ℝ)
    (hc : ∀ k, c k = 0) (α : ℝ) (k : ι) :
    classLogit a c k α = classLogit a c k 0 := by
  simp [classLogit, hc k]

/-- 2. 对齐 head 的充分 margin：若 c_y − c_z > 0，则存在 α₀ 使所有 α > α₀
时 gold 类 y 的 logit 严格高于类 z。 -/
theorem aligned_head_margin {ι : Type*} (a c : ι → ℝ) (y z : ι)
    (hgap : c y - c z > 0) :
    ∃ α0 : ℝ, ∀ α : ℝ, α0 < α →
      0 < classLogit a c y α - classLogit a c z α := by
  have hd : 0 < c y - c z := hgap
  refine ⟨max 0 ((|a y - a z| + 1) / (c y - c z)), ?_⟩
  intro α hα
  have hα_ge : 0 ≤ α := le_of_lt (lt_of_le_of_lt (le_max_left _ _) hα)
  have hα_gt : (|a y - a z| + 1) / (c y - c z) < α :=
    lt_of_le_of_lt (le_max_right _ _) hα
  have hmul : |a y - a z| + 1 < α * (c y - c z) := by
    exact (div_lt_iff₀ hd).mp hα_gt
  have hneg : -(a y - a z) ≤ |a y - a z| := by
    have h := le_abs_self (a z - a y)
    have habs : |a z - a y| = |a y - a z| := abs_sub_comm _ _
    linarith
  have hpos : 0 < (a y - a z) + α * (c y - c z) := by
    nlinarith
  have hdiff : classLogit a c y α - classLogit a c z α
      = (a y - a z) + α * (c y - c z) := by
    simp [classLogit]
    ring
  linarith

/-- 一维岭回归权重 `w = (∑ x_i y_i) / (∑ x_i² + λ)`。 -/
noncomputable def ridge1dW {n : ℕ} (x y : Fin n → ℝ) (lam : ℝ) : ℝ :=
  (∑ i, x i * y i) / (∑ i, x i * x i + lam)

/-- 3. 一维闭式岭回归满足正规方程 `(∑ x² + λ) w = ∑ x y`。 -/
theorem ridge1d_normal_equation {n : ℕ} (x y : Fin n → ℝ) (lam : ℝ)
    (hden : (∑ i, x i * x i) + lam ≠ 0) :
    ((∑ i, x i * x i) + lam) * ridge1dW x y lam = ∑ i, x i * y i := by
  unfold ridge1dW
  rw [← mul_div_assoc, mul_div_cancel_left₀ _ hden]

/-- 一维最优偏置（中心化特征时）`b = (∑ y_i) / n`。 -/
noncomputable def ridge1dBias {n : ℕ} (y : Fin n → ℝ) : ℝ :=
  (∑ i, y i) / (n : ℝ)

/-- 4. 偏置的正规方程：`n · b = ∑ y_i`（需 n ≠ 0）。 -/
theorem ridge1d_bias_identity {n : ℕ} (hn : (n : ℝ) ≠ 0) (y : Fin n → ℝ) :
    (n : ℝ) * ridge1dBias y = ∑ i, y i := by
  unfold ridge1dBias
  field_simp [hn]

/-- 5. 非空 witness：两类上 `c 0 = 1`、`c 1 = 0` 且 `a = 0` 时，α = 1
使 gold 类 0 严格高于类 1。 -/
theorem aligned_head_witness :
    ∃ (a c : Fin 2 → ℝ), c 0 - c 1 > 0 ∧
      0 < classLogit a c 0 1 - classLogit a c 1 1 := by
  refine ⟨fun _ => 0, fun i => if i = 0 then 1 else 0, ?_, ?_⟩
  · norm_num
  · norm_num [classLogit]

/-- 正温度缩放保持 logit 排序：`z_k < z_y` 且 `τ > 0` ⇒ `τ z_k < τ z_y`。 -/
theorem scale_preserves_order {z_k z_y τ : ℝ} (hτ : 0 < τ) (h : z_k < z_y) :
    τ * z_k < τ * z_y := by
  exact mul_lt_mul_of_pos_left h hτ

/-- 正温度缩放不改变 argmax：若 `y` 在 `z` 上取最大值，则 `τz` 上仍取最大值。 -/
theorem scale_preserves_argmax {ι : Type*} (z : ι → ℝ) (y : ι) (τ : ℝ)
    (hτ : 0 < τ) (hmax : ∀ k, z k ≤ z y) :
    ∀ k, τ * z k ≤ τ * z y := by
  intro k
  exact mul_le_mul_of_nonneg_left (hmax k) (le_of_lt hτ)

/-- 一维岭权重随 λ 增大而绝对值不增（分子 `T = ∑ x_i y_i ≥ 0` 时）：
增大岭正则 ⇒ |w| 收缩 ⇒ 标准化空间换回原空间的 logit 幅度上界下降。 -/
theorem ridge1dW_abs_antitone {n : ℕ} (x y : Fin n → ℝ)
    (hT : 0 ≤ ∑ i, x i * y i) {lam1 lam2 : ℝ} (hlam : lam1 ≤ lam2)
    (hden1 : 0 < (∑ i, x i * x i) + lam1) :
    |ridge1dW x y lam2| ≤ |ridge1dW x y lam1| := by
  unfold ridge1dW
  have hden2 : 0 < (∑ i, x i * x i) + lam2 := by linarith
  rw [abs_of_nonneg (div_nonneg hT (le_of_lt hden2)),
      abs_of_nonneg (div_nonneg hT (le_of_lt hden1))]
  have hle : (∑ i, x i * x i) + lam1 ≤ (∑ i, x i * x i) + lam2 := by linarith
  exact div_le_div_of_nonneg_left hT hden1 hle

/-- 两类 CE 作为温度 `τ` 的函数：`log(1 + exp(-τ d))`，其中 `d = z_y - z_other`。 -/
noncomputable def ce2 (d τ : ℝ) : ℝ :=
  Real.log (1 + Real.exp (-τ * d))

/-- 正确类 margin `d > 0` 时，两类 CE 随正温度 `τ` 严格下降（置信度不足时增大 τ）。 -/
theorem ce2_decreases_of_pos {d τ1 τ2 : ℝ} (hd : 0 < d) (hτ1 : 0 < τ1)
    (hτ2 : τ1 < τ2) : ce2 d τ2 < ce2 d τ1 := by
  unfold ce2
  have hpos1 : 0 < (1 : ℝ) + Real.exp (-τ1 * d) := by positivity
  have hpos2 : 0 < (1 : ℝ) + Real.exp (-τ2 * d) := by positivity
  have harg : -τ2 * d < -τ1 * d := by nlinarith
  have hexp : Real.exp (-τ2 * d) < Real.exp (-τ1 * d) := Real.exp_lt_exp.mpr harg
  have hlt : (1 : ℝ) + Real.exp (-τ2 * d) < (1 : ℝ) + Real.exp (-τ1 * d) := by
    linarith
  exact Real.log_lt_log hpos2 hlt

/-- 错误类 margin `d < 0` 时，两类 CE 随正温度 `τ` 严格上升（过度自信时减小 τ）。 -/
theorem ce2_increases_of_neg {d τ1 τ2 : ℝ} (hd : d < 0) (hτ1 : 0 < τ1)
    (hτ2 : τ1 < τ2) : ce2 d τ1 < ce2 d τ2 := by
  unfold ce2
  have hpos1 : 0 < (1 : ℝ) + Real.exp (-τ1 * d) := by positivity
  have hpos2 : 0 < (1 : ℝ) + Real.exp (-τ2 * d) := by positivity
  have harg : -τ1 * d < -τ2 * d := by nlinarith
  have hexp : Real.exp (-τ1 * d) < Real.exp (-τ2 * d) := Real.exp_lt_exp.mpr harg
  have hlt : (1 : ℝ) + Real.exp (-τ1 * d) < (1 : ℝ) + Real.exp (-τ2 * d) := by
    linarith
  exact Real.log_lt_log hpos1 hlt

end HeadReadoutAlignment
