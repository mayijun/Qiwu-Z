import Mathlib

/-! # 配对交叉矩 FIFO、帧校准与 Z-only 判别头的代数边界（DEV §2.2.140）

本文件形式化三组核心事实。它们共同支撑两件事：**把配对交叉矩做成一个可逐 ckpt
重估的非训练缓冲**，以及**用一个在 B=1 下有定义、且不能靠常数解满足的判别目标**
替代已经失败的 margin/余弦族。

## A. 交叉矩 FIFO 的估计器代数（Chan 两块合并）

- `chanScatterPair`：两块数据合并后的中心化平方和等于两块各自平方和加块间项
  `n₁n₂/(n₁+n₂)·(m₁−m₂)²`。⇒ 从 FIFO 行**重新精确计算**与用 Chan 增量累积得到
  同一个量；这也是「FIFO 行给出最新鲜估计」的代数依据（C361：在线累积矩陈旧，
  同一 ckpt 在线 R 只有 1.80× 机会，新鲜重估 4.66×）。
- `chanScatterMono`：新块的块内平方和非负时，合并后的平方和不会下降。
  ⇒ 只追加不驱逐的矩记忆是方差的单调下界；**驱逐（环形覆盖）不在此列**，
  所以 FIFO 容量与 `min_rows` 的关系必须显式校验。

## B. 单侧正交帧校准

- `procrustesSign_min` / `procrustesSign_noWorse`：标量情形最优 `r` 是 `sign(c)`，
  且校准后的样本内残差不超过不校准。⇒ 单侧校准在样本内永不更差（但仍可能只是
  拟合噪声，样本外必须用独立行验收）。
- `oneSidedCalibration_changes_crossGram`：2×2 显式见证——单侧正交校准会改变跨模态
  Gram，因此它是真实干预，而不是像「共同旋转」那样恒等
  （`FrameGauge.crossGram_mul_common_orthogonal` 已证后者不变）。
- `canonicalQuotient_scale`：CCA 的标量 quotient `|c|/√(xx·yy)` 在两侧分别乘
  `a,b≠0` 时不变 ⇒ canonical correlation 是尺度盲的内容读数，这正是它比 raw
  cosine 更适合当「内容是否增加」的判据的原因。

## C. Z-only 判别头（ITM）的非退化性

- `crossEntropy_ge_self`：加权交叉熵不低于标签分布自身的熵。⇒ 常数预测器**无法**
  把平衡 BCE 压到 0；该下界不含任何 Z 变量，所以任何损失低于下界都必然来自
  样本特异信息。这正是不用余弦/回归族的理由（后者的常数解可以任意好）。
- `balancedFloor_pos`：二分类平衡情形的下界严格为正（`ln 2`）。
- `negLogistic_zero` / `negLogistic_strictAnti`：正样本的 logistic 损失在 `logit=0`
  处等于 `ln 2` 且严格单调下降 ⇒ 一阶梯度非零。
- `twoSidedSoftplus_even`：对称 margin 的 gap 响应是偶函数 ⇒ `gap=0` 处一阶导为零。
  这就是 C325/C332 族「最速下降方向是压平源」的代数来源，也是改用逐对 BCE 的理由。

## 边界

只做有限维实代数。**不**形式化：SVD/Procrustes 的矩阵最优性、`ρ ≤ 1` 的核范数
证书、CCA 的统计收敛、有限样本噪声、优化动力学、任何训练收益。也不声称帧校准能
创造跨模态信息（正交映射不改变线性读出集合），或 ITM 一定能学到对应。
-/

namespace PairedCrossMoment

noncomputable section

open Matrix

/-! ### A. Chan 两块合并 -/

/-- A1：Chan 两块的标量核心。`q₁,q₂` 为两块原始平方和，`s₁,s₂` 为原始和。

左端是「块内散度之和 + 块间项」，右端是「合并后的中心化平方和」，两者恒等：
因此 FIFO 行重算与 Chan 增量累积是同一个估计量。 -/
theorem chanScatterPair (n1 n2 s1 s2 q1 q2 : ℝ)
    (h1 : n1 ≠ 0) (h2 : n2 ≠ 0) (h12 : n1 + n2 ≠ 0) :
    (q1 - s1 ^ 2 / n1) + (q2 - s2 ^ 2 / n2)
        + (n1 * n2 / (n1 + n2)) * (s1 / n1 - s2 / n2) ^ 2
      = (q1 + q2) - (s1 + s2) ^ 2 / (n1 + n2) := by
  field_simp
  ring

/-- A2：块内散度非负时，合并后的散度不下降（矩记忆的方差单调下界）。

注意这只覆盖 **追加**；FIFO 环形覆盖会驱逐旧行，因此不保证单调。 -/
theorem chanScatterMono (n1 n2 s1 s2 q1 q2 : ℝ)
    (h1 : 0 < n1) (h2 : 0 < n2) (hq2 : 0 ≤ q2 - s2 ^ 2 / n2) :
    q1 - s1 ^ 2 / n1 ≤ (q1 + q2) - (s1 + s2) ^ 2 / (n1 + n2) := by
  have h1' : n1 ≠ 0 := ne_of_gt h1
  have h2' : n2 ≠ 0 := ne_of_gt h2
  have h12 : n1 + n2 ≠ 0 := ne_of_gt (add_pos h1 h2)
  have hid := chanScatterPair n1 n2 s1 s2 q1 q2 h1' h2' h12
  have hcoef : 0 < n1 * n2 / (n1 + n2) := by positivity
  have hsq : 0 ≤ (n1 * n2 / (n1 + n2)) * (s1 / n1 - s2 / n2) ^ 2 := by
    have := sq_nonneg (s1 / n1 - s2 / n2)
    nlinarith
  nlinarith [hid, hq2, hsq]

/-! ### B. 单侧正交帧校准 -/

/-- 标量 Procrustes 残差：`a = Σx²`、`b = Σy²`、`c = Σxy`、`r ∈ {±1}`。 -/
def resid (a b c r : ℝ) : ℝ := a + b - 2 * r * c

/-- B1：标量最优正交校准是 `sign(c)`，最小残差为 `a + b − 2|c|`。 -/
theorem procrustesSign_min (a b c : ℝ) :
    resid a b c (if 0 ≤ c then 1 else -1) = a + b - 2 * |c| := by
  unfold resid
  by_cases h : 0 ≤ c
  · simp [h, abs_of_nonneg h]
  · have h' : c < 0 := lt_of_not_ge h
    simp [h, abs_of_neg h']

/-- B1 推论：校准后的样本内残差不超过不校准（`r = 1`）。 -/
theorem procrustesSign_noWorse (a b c : ℝ) :
    resid a b c (if 0 ≤ c then 1 else -1) ≤ resid a b c 1 := by
  rw [procrustesSign_min]
  unfold resid
  by_cases h : 0 ≤ c
  · rw [abs_of_nonneg h]
    linarith
  · rw [abs_of_neg (lt_of_not_ge h)]
    linarith

/-- B2：单侧正交校准会改变跨模态 Gram。

`X = [[1,0]]`、`Y = [[0,1]]`、`R = [[0,-1],[1,0]]`（正交）：
未校准时 `X Yᵀ = 0`（完全不正相关），校准后 `(X R) Yᵀ = -1`。
⇒ 单侧帧校准是**真实干预**；共同旋转才是恒等（`FrameGauge`）。 -/
theorem oneSidedCalibration_changes_crossGram :
    ∃ (X Y : Matrix (Fin 1) (Fin 2) ℝ) (R : Matrix (Fin 2) (Fin 2) ℝ),
      R * Rᵀ = 1 ∧ (X * Yᵀ) 0 0 = 0 ∧ ((X * R) * Yᵀ) 0 0 = -1 := by
  refine ⟨!![1, 0], !![0, 1], !![0, -1; 1, 0], ?_, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two]
  · simp [Matrix.mul_apply, Fin.sum_univ_two]
  · simp [Matrix.mul_apply, Fin.sum_univ_two]

/-- CCA 的标量 quotient：`|c| / √(xx·yy)`。多方向的 canonical correlation 是它在
白化坐标下的奇异值，本文件只形式化标量核以固定归一化口径。 -/
def canonicalQuotient (c xx yy : ℝ) : ℝ := |c| / Real.sqrt (xx * yy)

/-- B3：canonical quotient 对两侧的非零尺度变换不变。

`x ↦ a x`、`y ↦ b y` 使 `c ↦ ab c`、`xx ↦ a²xx`、`yy ↦ b²yy`，quotient 不变。
⇒ 规范相关是**尺度盲**的：它不能由单侧缩放/白化伪造，因此适合当内容判据；
代价是它对纯旋转也部分不敏感，需要与 raw 读出同时报告。 -/
theorem canonicalQuotient_scale (c a b xx yy : ℝ) (ha : a ≠ 0) (hb : b ≠ 0) :
    canonicalQuotient (a * b * c) (a ^ 2 * xx) (b ^ 2 * yy)
      = canonicalQuotient c xx yy := by
  unfold canonicalQuotient
  have hsq : 0 ≤ (a * b) ^ 2 := sq_nonneg _
  have hden : Real.sqrt ((a ^ 2 * xx) * (b ^ 2 * yy))
      = |a * b| * Real.sqrt (xx * yy) := by
    have h : (a ^ 2 * xx) * (b ^ 2 * yy) = (a * b) ^ 2 * (xx * yy) := by ring
    rw [h, Real.sqrt_mul hsq, Real.sqrt_sq_eq_abs]
  have hnum : |a * b * c| = |a * b| * |c| := by
    rw [abs_mul, abs_mul]
  have hab0 : |a * b| ≠ 0 := by
    simp [abs_eq_zero, ha, hb]
  rw [hden, hnum]
  field_simp

/-! ### C. Z-only 判别头（ITM）的非退化性 -/

/-- C1：加权交叉熵不低于标签分布自身的熵（两点 Gibbs 不等式）。

两端都不含任何表示变量。⇒ 常数预测器（与样本无关的 logit）无法把平衡 BCE 压到 0；
**任何低于该下界的损失都必然使用了样本特异信息**。这是 ITM 能当内容门的代数依据。 -/
theorem crossEntropy_ge_self {w1 w2 p1 p2 : ℝ}
    (hw1 : 0 < w1) (hw2 : 0 < w2) (hp1 : 0 < p1) (hp2 : 0 < p2)
    (hw : w1 + w2 = 1) (hp : p1 + p2 = 1) :
    -(w1 * Real.log w1 + w2 * Real.log w2)
      ≤ -(w1 * Real.log p1 + w2 * Real.log p2) := by
  have h1 : Real.log (p1 / w1) ≤ p1 / w1 - 1 :=
    Real.log_le_sub_one_of_pos (div_pos hp1 hw1)
  have h2 : Real.log (p2 / w2) ≤ p2 / w2 - 1 :=
    Real.log_le_sub_one_of_pos (div_pos hp2 hw2)
  have hl1 : Real.log (p1 / w1) = Real.log p1 - Real.log w1 :=
    Real.log_div (ne_of_gt hp1) (ne_of_gt hw1)
  have hl2 : Real.log (p2 / w2) = Real.log p2 - Real.log w2 :=
    Real.log_div (ne_of_gt hp2) (ne_of_gt hw2)
  have e1 : w1 * (p1 / w1 - 1) = p1 - w1 := by
    field_simp
  have e2 : w2 * (p2 / w2 - 1) = p2 - w2 := by
    field_simp
  have hu1 := mul_le_mul_of_nonneg_left h1 (le_of_lt hw1)
  have hu2 := mul_le_mul_of_nonneg_left h2 (le_of_lt hw2)
  rw [hl1] at hu1
  rw [hl2] at hu2
  rw [e1] at hu1
  rw [e2] at hu2
  nlinarith [hu1, hu2, hw, hp]

/-- C1 推论：二分类平衡（`w₁ = w₂ = 1/2`）的下界严格为正（`ln 2`）。 -/
theorem balancedFloor_pos :
    0 < -((1 / 2 : ℝ) * Real.log (1 / 2) + (1 / 2) * Real.log (1 / 2)) := by
  have hsum : (1 / 2 : ℝ) * Real.log (1 / 2) + (1 / 2) * Real.log (1 / 2)
      = Real.log (1 / 2) := by ring
  rw [hsum]
  have hneg : Real.log (1 / 2 : ℝ) < 0 := Real.log_neg (by norm_num) (by norm_num)
  linarith

/-- 正样本的负对数似然（logit 形式）：`log(1 + e^{-s})`。 -/
def negLogistic (s : ℝ) : ℝ := Real.log (1 + Real.exp (-s))

/-- C2：`logit = 0` 处损失为 `ln 2`。 -/
theorem negLogistic_zero : negLogistic 0 = Real.log 2 := by
  unfold negLogistic
  norm_num

/-- C2 推论：logistic 损失关于 logit **严格单调下降**。

⇒ 在 `logit = 0` 处一阶下降方向非零，模型无法用「把源压平」满足该目标。
这与对称 margin 相反（见 `twoSidedSoftplus_even`）。 -/
theorem negLogistic_strictAnti : StrictAnti negLogistic := by
  intro s t hst
  unfold negLogistic
  have hexp : Real.exp (-t) < Real.exp (-s) := Real.exp_lt_exp.mpr (by linarith)
  have hpos : (0 : ℝ) < 1 + Real.exp (-t) := by positivity
  have hlt : 1 + Real.exp (-t) < 1 + Real.exp (-s) := by linarith
  exact Real.log_lt_log hpos hlt

/-- 对称 margin 的两支 softplus 之和（`g` 为 own−donor 间隔）。 -/
def twoSidedSoftplus (m g : ℝ) : ℝ :=
  Real.log (1 + Real.exp (m + g)) + Real.log (1 + Real.exp (m - g))

/-- C3：对称 margin 的 gap 响应是偶函数 ⇒ `g = 0` 处一阶信号为零。

这就是 §2.2.86/C325 族「gap≈0 时最速下降方向是把源压成常量」的代数来源，
也是改用逐对 BCE（两支各自有 `∓1/2` 斜率）的理由。 -/
theorem twoSidedSoftplus_even (m g : ℝ) :
    twoSidedSoftplus m (-g) = twoSidedSoftplus m g := by
  unfold twoSidedSoftplus
  have h1 : m + -g = m - g := by ring
  have h2 : m - -g = m + g := by ring
  rw [h1, h2]
  ring

end

end PairedCrossMoment
