import LeanMath.InfoTheory.InfoTheory

/-! # 重建信息下界与其熵方向张力（DEV，`math/dev.md` §3.20.8 的 E3 / E5）

本文件把 §3.20.8 中两条 prose 命题降到有限字母表可检验形式：

1. **E3（条件 Fano 下界的空洞性）**。跨模态重建误差 `ε` 给出的条件 Fano 下界是
   `FanoBound H(x|q) ε |X| = H(x|q) - h_b(ε) - ε log(|X|-1)`。
   当 query 与目标同源、`H(x|q) = 0` 时该下界 `≤ 0`，任何 `I ≥ FanoBound` 的界都只剩
   重言式 `I ≥ 0`。**本文件不证明 Fano 本身**（完整有限 Fano 需要条件熵链式法则与
   `h_b` 的凹性，尚未形式化），只证明「同源 query 使下界失去约束力」这一结论，并给出
   零误差端的精确退化 `FanoBound H 0 n = H`。

2. **E5（反塌缩只看 z 边缘，看不到对齐）**。构造两个 `Bool × Bool` 联合分布：
   独立均匀 `indepBool` 与确定耦合 `diagBool`。两者 `z` 边缘完全相同（都是均匀），
   但互信息分别为 `0` 与 `log 2`。因此任何只依赖 `z` 边缘的反塌缩项（谱势族、
   GSP、核谱势作用在 `Cov(z)` 或 `p(z)` 上）在这两个解上取值相同，不能区分
   「不对齐」与「完全对齐」；提高 `H(z)` 与提高 `I(z;y)` 是两个独立坐标。

3. **E5 的二维 witness（本文件第二段）**：`Bool × Bool` 只证「`z` 边缘相同」。
   JEPA 的反塌缩项实际作用在 `Cov(z)` 的谱上，因此需要更强的见证：两个联合分布
   在 `z` 上共享**零均值与单位协方差**（于是任何只依赖 `Cov(z)` 的谱势 / GSP /
   核谱势取同一数值、在 `Cov = I` 处取零），但跨模态交叉矩与互信息不同。
   本文件用 `Z = Fin 4` 的四个 `(±1, ±1)` 方向与 `Y = Fin 2` 构造 `pAlign`（`y`
   由 `z` 确定）与 `pMis`（`y` 独立），显式算出两者 `Cov(z) = I₂`、`I = log 2` 与 `0`。

**不覆盖**：完整 Fano 不等式、连续分布、真实 `d=512` 谱与编码器、优化动力学、
训练收益。E5 的 `Bool × Bool` 是边缘层最小见证，二维 witness 是二阶矩层最小见证；
两者都不排除更大字母表或更高阶矩上的其他构造。
-/

namespace ReconInformationGap

open Shannon

/-! ## E3：条件 Fano 下界的空洞性 -/

/-- 二元熵 `h_b(ε) = -ε log ε - (1-ε) log(1-ε)`。 -/
noncomputable def binaryEntropy (ε : ℝ) : ℝ :=
  Real.negMulLog ε + Real.negMulLog (1 - ε)

/-- 条件 Fano 下界 `H(x|q) - h_b(ε) - ε log(|X|-1)`。 -/
noncomputable def FanoBound (Hxq ε n : ℝ) : ℝ :=
  Hxq - binaryEntropy ε - ε * Real.log (n - 1)

/-- 二元熵在 `ε ∈ [0,1]` 上非负。 -/
lemma binaryEntropy_nonneg {ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε ≤ 1) :
    0 ≤ binaryEntropy ε := by
  unfold binaryEntropy
  exact add_nonneg (Real.negMulLog_nonneg h0 h1)
    (Real.negMulLog_nonneg (by linarith) (by linarith))

/-- **E3 的算术核心**：`H(x|q) = 0` 且 `ε ∈ [0,1]`、`|X| ≥ 2` 时 Fano 下界 `≤ 0`。
于是 `I ≥ FanoBound` 不能给出任何正的信息下界。 -/
lemma fanoBound_nonpos {Hxq ε n : ℝ} (hH : Hxq = 0) (h0 : 0 ≤ ε) (h1 : ε ≤ 1)
    (hn : 2 ≤ n) : FanoBound Hxq ε n ≤ 0 := by
  unfold FanoBound
  have hb : 0 ≤ binaryEntropy ε := binaryEntropy_nonneg h0 h1
  have hm : 0 ≤ ε * Real.log (n - 1) :=
    mul_nonneg h0 (Real.log_nonneg (by linarith))
  rw [hH]
  linarith

/-- `|X| = 1` 的平凡端点：`log(|X|-1) = log 0 = 0`，故 `FanoBound H ε 1 = H - h_b(ε)`。 -/
lemma fanoBound_one (Hxq ε : ℝ) : FanoBound Hxq ε 1 = Hxq - binaryEntropy ε := by
  unfold FanoBound
  rw [show (1 : ℝ) - 1 = 0 by norm_num, Real.log_zero, mul_zero, sub_zero]

/-- `|X| = 1` 且 `H(x|q) = 0` 时下界同样 `≤ 0`。与 `fanoBound_nonpos` 合起来覆盖
全部整数 `|X| ≥ 1`（`n = 1` 与 `n ≥ 2` 两个分支）。 -/
lemma fanoBound_one_nonpos {Hxq ε : ℝ} (hH : Hxq = 0) (h0 : 0 ≤ ε) (h1 : ε ≤ 1) :
    FanoBound Hxq ε 1 ≤ 0 := by
  rw [fanoBound_one, hH]
  have hb := binaryEntropy_nonneg h0 h1
  linarith

/-- 零误差端的精确退化：`FanoBound H 0 n = H`，即只有 `ε = 0` 时下界才等于
`H(x|q)` 本身；任何 `ε > 0` 都会把它进一步压低。 -/
lemma fanoBound_zero_error (Hxq n : ℝ) : FanoBound Hxq 0 n = Hxq := by
  unfold FanoBound binaryEntropy
  simp [Real.negMulLog]

/-- **E3**：同源 query（`H(x|q) = 0`）时条件 Fano 下界 `≤ 0`；由于互信息恒非负，
该界被重言式 `I ≥ 0` 支配，不能给出任何正的信息下界。

本定理只证「在该假设下、同源 query 时下界空洞」；不声称已证明 Fano 不等式本身。 -/
theorem fano_bound_dominated_by_trivial
    {I Hxq ε n : ℝ} (hH : Hxq = 0) (h0 : 0 ≤ ε) (h1 : ε ≤ 1) (hn : 2 ≤ n)
    (hI : 0 ≤ I) : FanoBound Hxq ε n ≤ I := by
  have hb : FanoBound Hxq ε n ≤ 0 := fanoBound_nonpos hH h0 h1 hn
  linarith

/-! ## E5：反塌缩只看 z 边缘，看不到对齐 -/

/-- 独立均匀的 `Bool × Bool` 联合分布：`p(a,b) = 1/4`。 -/
noncomputable def indepBool : Bool × Bool → ℝ := fun _ => 1 / 4

/-- 确定耦合 `(z, z)` 的 `Bool × Bool` 联合分布，`z` 均匀。 -/
noncomputable def diagBool : Bool × Bool → ℝ := diag id (fun _ : Bool => 1 / 2)

/-- `map id` 不改变分布。 -/
lemma map_id_eq {α : Type*} [Fintype α] [DecidableEq α] (p : α → ℝ) :
    map id p = p := by
  funext b
  simp only [map, id_eq]
  rw [Finset.sum_eq_single b]
  · simp
  · intro a _ ha
    simp [ha]
  · intro hb
    simp at hb

/-- 均匀二点分布的熵为 `log 2`。 -/
lemma entropy_half_bool : entropy (fun _ : Bool => (1 / 2 : ℝ)) = Real.log 2 := by
  rw [entropy, Finset.sum_const, Finset.card_univ, Fintype.card_bool]
  simp only [Real.negMulLog, nsmul_eq_mul]
  rw [show (1 / 2 : ℝ) = 2⁻¹ by norm_num, Real.log_inv]
  ring

/-- 四原子均匀分布的熵为 `log 4 = 2 log 2`。 -/
lemma entropy_uniform_prod : entropy (fun _ : Bool × Bool => (1 / 4 : ℝ)) = Real.log 4 := by
  rw [entropy, Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_bool]
  simp only [Real.negMulLog, nsmul_eq_mul]
  rw [show (1 / 4 : ℝ) = 4⁻¹ by norm_num, Real.log_inv]
  ring

/-- `indepBool` 的 `z` 边缘是均匀分布。 -/
lemma marginalX_indepBool : marginalX indepBool = fun _ : Bool => (1 / 2 : ℝ) := by
  funext a
  simp only [marginalX, indepBool, Finset.sum_const, Finset.card_univ, Fintype.card_bool]
  norm_num

/-- `indepBool` 的 `y` 边缘同样是均匀分布。 -/
lemma marginalY_indepBool : marginalY indepBool = fun _ : Bool => (1 / 2 : ℝ) := by
  funext b
  simp only [marginalY, indepBool, Finset.sum_const, Finset.card_univ, Fintype.card_bool]
  norm_num

/-- `diagBool` 的 `z` 边缘与 `indepBool` 相同。 -/
lemma marginalX_diagBool : marginalX diagBool = fun _ : Bool => (1 / 2 : ℝ) := by
  unfold diagBool
  exact marginalX_diag id (fun _ : Bool => 1 / 2)

/-- 独立分布的互信息为零。 -/
lemma mutualInformation_indepBool : mutualInformation indepBool = 0 := by
  unfold mutualInformation
  rw [marginalX_indepBool, marginalY_indepBool]
  unfold indepBool
  rw [entropy_half_bool, entropy_uniform_prod]
  have h4 : Real.log 4 = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
    push_cast
    ring
  rw [h4]
  ring

/-- 确定耦合的互信息为 `log 2`。 -/
lemma mutualInformation_diagBool : mutualInformation diagBool = Real.log 2 := by
  unfold diagBool
  rw [mutualInformation_eq_entropy_of_deterministic id (fun _ : Bool => 1 / 2)]
  rw [map_id_eq, entropy_half_bool]

/-- **E5**：两个联合分布共享同一个 `z` 边缘，但互信息分别为 `0` 与 `log 2`。
因此任何只依赖 `z` 边缘的反塌缩项在这两个解上取值相同，无法区分不对齐与完全对齐。 -/
theorem anticollapse_cannot_see_alignment :
    marginalX indepBool = marginalX diagBool ∧
    mutualInformation indepBool = 0 ∧
    mutualInformation diagBool = Real.log 2 := by
  refine ⟨?_, mutualInformation_indepBool, mutualInformation_diagBool⟩
  rw [marginalX_indepBool, marginalX_diagBool]

/-- **E5 的抽象形式**：只依赖 `z` 边缘的损失 `L` 对同一边缘下的所有联合分布取相同值。
这解释了为什么加大边缘型反塌缩权重不能把解推向 `I(z;y) > 0`。 -/
theorem marginal_loss_blind {Z Y : Type*} [Fintype Z] [Fintype Y]
    (L : (Z → ℝ) → ℝ) (p q : Z × Y → ℝ)
    (h : marginalX p = marginalX q) :
    L (marginalX p) = L (marginalX q) := by
  rw [h]

/-! ## E5 witness：二维 Z 上的显式构造（协方差相同，对齐不同） -/

section E5Witness

/-- E5 witness 的潜变量取值：四个 `(±1, ±1)` 方向。均匀取值时
`E[z] = 0`、`E[z zᵀ] = I₂`。 -/
def quad : Fin 4 → Fin 2 → ℝ := ![![1, 1], ![1, -1], ![-1, 1], ![-1, -1]]

/-- 均匀四点 `z` 边缘。 -/
noncomputable def pz : Fin 4 → ℝ := fun _ => 1 / 4

/-- 1-bit 读出：前两个方向读 `0`，后两个读 `1`。 -/
def bit : Fin 4 → Fin 2 := ![0, 0, 1, 1]

/-- `y` 的符号编码：`0 ↦ +1`、`1 ↦ -1`。 -/
def sgn : Fin 2 → ℝ := ![1, -1]

/-- 对齐联合分布：`y` 由 `z` 确定（`y = bit z`）。 -/
noncomputable def pAlign : Fin 4 × Fin 2 → ℝ := diag bit pz

/-- 错配联合分布：`y` 独立于 `z`，且 `y` 边缘均匀。 -/
noncomputable def pMis : Fin 4 × Fin 2 → ℝ := fun x => pz x.1 * (1 / 2)

/-- `pAlign` 的 `z` 边缘就是 `pz`。 -/
lemma marginalX_pAlign : marginalX pAlign = pz := marginalX_diag bit pz

/-- `pMis` 的 `z` 边缘同样是 `pz`。 -/
lemma marginalX_pMis : marginalX pMis = pz := by
  funext a
  simp only [marginalX, pMis, pz]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  simp only [nsmul_eq_mul]
  norm_num

/-- `pMis` 的 `y` 边缘均匀。 -/
lemma marginalY_pMis : marginalY pMis = fun _ : Fin 2 => (1 / 2 : ℝ) := by
  funext b
  simp only [marginalY, pMis, pz]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  simp only [nsmul_eq_mul]
  norm_num

/-- 确定性读出的推前：`map bit pz` 在两个 `y` 值上各得 `1/2`。 -/
lemma map_bit_pz : map bit pz = fun _ : Fin 2 => (1 / 2 : ℝ) := by
  funext b
  fin_cases b <;>
    simp [map, pz, bit, Fin.sum_univ_four]
  all_goals norm_num

/-- `pAlign` 的 `y` 边缘也是均匀。 -/
lemma marginalY_pAlign : marginalY pAlign = fun _ : Fin 2 => (1 / 2 : ℝ) := by
  unfold pAlign
  rw [marginalY_diag, map_bit_pz]

/-- 有限 `Fin 4` 上均匀分布的熵为 `log 4`。 -/
lemma entropy_uniform_fin4 : entropy (fun _ : Fin 4 => (1 / 4 : ℝ)) = Real.log 4 := by
  rw [entropy, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  simp only [Real.negMulLog, nsmul_eq_mul]
  rw [show (1 / 4 : ℝ) = 4⁻¹ by norm_num, Real.log_inv]
  ring

/-- 有限 `Fin 2` 上均匀分布的熵为 `log 2`。 -/
lemma entropy_half_fin2 : entropy (fun _ : Fin 2 => (1 / 2 : ℝ)) = Real.log 2 := by
  rw [entropy, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  simp only [Real.negMulLog, nsmul_eq_mul]
  rw [show (1 / 2 : ℝ) = 2⁻¹ by norm_num, Real.log_inv]
  ring

/-- `pz` 的熵。 -/
lemma entropy_pz : entropy pz = Real.log 4 := by
  unfold pz
  exact entropy_uniform_fin4

/-- `pMis` 是 `8` 原子均匀分布。 -/
lemma pMis_eq_uniform : pMis = fun _ : Fin 4 × Fin 2 => (1 / 8 : ℝ) := by
  funext x
  unfold pMis pz
  norm_num

/-- `8` 原子均匀分布的熵为 `log 8`。 -/
lemma entropy_uniform_eight :
    entropy (fun _ : Fin 4 × Fin 2 => (1 / 8 : ℝ)) = Real.log 8 := by
  rw [entropy, Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin,
    Fintype.card_fin]
  simp only [Real.negMulLog, nsmul_eq_mul]
  rw [show (1 / 8 : ℝ) = 8⁻¹ by norm_num, Real.log_inv]
  ring

/-- **错配的互信息为零**：`pMis` 是两个边缘的乘积。 -/
lemma mutualInformation_pMis : mutualInformation pMis = 0 := by
  unfold mutualInformation
  rw [marginalX_pMis, marginalY_pMis, pMis_eq_uniform, entropy_pz, entropy_half_fin2,
    entropy_uniform_eight]
  have h4 : Real.log 4 = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
    push_cast
    ring
  have h8 : Real.log 8 = 3 * Real.log 2 := by
    rw [show (8 : ℝ) = 2 ^ 3 by norm_num, Real.log_pow]
    push_cast
    ring
  rw [h4, h8]
  ring

/-- **对齐的互信息为 `log 2`**：`y` 是 `z` 的确定性函数。 -/
lemma mutualInformation_pAlign : mutualInformation pAlign = Real.log 2 := by
  unfold pAlign
  rw [mutualInformation_eq_entropy_of_deterministic bit pz, map_bit_pz, entropy_half_fin2]

/-- 联合分布下 `z` 的一阶矩 `E[zᵢ]`。 -/
noncomputable def zFirstMoment (p : Fin 4 × Fin 2 → ℝ) (i : Fin 2) : ℝ :=
  ∑ x, p x * quad x.1 i

/-- 联合分布下 `z` 的二阶矩 `E[zᵢ zⱼ]`；均值为零时即协方差。 -/
noncomputable def zSecondMoment (p : Fin 4 × Fin 2 → ℝ) (i j : Fin 2) : ℝ :=
  ∑ x, p x * quad x.1 i * quad x.1 j

/-- 跨模态交叉矩 `E[zᵢ · sgn(y)]`，这是对齐信号的直接载体。 -/
noncomputable def zyMoment (p : Fin 4 × Fin 2 → ℝ) (i : Fin 2) : ℝ :=
  ∑ x, p x * quad x.1 i * sgn x.2

/-- 对齐解的 `z` 均值为零。 -/
lemma zFirstMoment_pAlign (i : Fin 2) : zFirstMoment pAlign i = 0 := by
  fin_cases i <;>
    simp [zFirstMoment, pAlign, diag, pz, bit, quad, Fintype.sum_prod_type,
      Fin.sum_univ_four]

/-- 错配解的 `z` 均值同样为零。 -/
lemma zFirstMoment_pMis (i : Fin 2) : zFirstMoment pMis i = 0 := by
  fin_cases i <;>
    simp [zFirstMoment, pMis, pz, quad, Fintype.sum_prod_type, Fin.sum_univ_four]

/-- 对齐解的 `z` 二阶矩为单位阵。 -/
lemma zSecondMoment_pAlign (i j : Fin 2) :
    zSecondMoment pAlign i j = if i = j then 1 else 0 := by
  fin_cases i <;> fin_cases j <;>
    simp [zSecondMoment, pAlign, diag, pz, bit, quad, Fintype.sum_prod_type,
      Fin.sum_univ_four]
  all_goals norm_num

/-- 错配解的 `z` 二阶矩与对齐解逐元素相同，都是单位阵。 -/
lemma zSecondMoment_pMis (i j : Fin 2) :
    zSecondMoment pMis i j = if i = j then 1 else 0 := by
  fin_cases i <;> fin_cases j <;>
    simp [zSecondMoment, pMis, pz, quad, Fintype.sum_prod_type, Fin.sum_univ_four]
  all_goals norm_num

/-- 对齐解的交叉矩非零（`E[z₀ · sgn y] = 1`）。 -/
lemma zyMoment_pAlign : zyMoment pAlign 0 = 1 := by
  simp [zyMoment, pAlign, diag, pz, bit, quad, sgn, Fintype.sum_prod_type,
    Fin.sum_univ_four, Fin.sum_univ_two]
  all_goals norm_num

/-- 错配解的交叉矩为零（`y` 与 `z` 独立）。 -/
lemma zyMoment_pMis : zyMoment pMis 0 = 0 := by
  simp [zyMoment, pMis, pz, quad, sgn, Fintype.sum_prod_type, Fin.sum_univ_two]

/-- **E5 的二维 witness**：两个联合分布共享同一个 `z` 边缘与同一个单位协方差，
但交叉矩与互信息完全不同。因此只作用在 `Cov(z)` 上的反塌缩能量
（谱势族 / GSP / 核谱势在 `Cov = I` 处为零）对二者取同值，无法区分
「完全不对齐」与「完全对齐」。 -/
theorem sameCov_differentAlignment :
    marginalX pAlign = marginalX pMis ∧
    (∀ i j : Fin 2, zSecondMoment pAlign i j = zSecondMoment pMis i j) ∧
    zyMoment pAlign 0 ≠ zyMoment pMis 0 ∧
    mutualInformation pAlign = Real.log 2 ∧
    mutualInformation pMis = 0 := by
  refine ⟨?_, ?_, ?_, mutualInformation_pAlign, mutualInformation_pMis⟩
  · rw [marginalX_pAlign, marginalX_pMis]
  · intro i j
    rw [zSecondMoment_pAlign, zSecondMoment_pMis]
  · rw [zyMoment_pAlign, zyMoment_pMis]
    norm_num

/-- 二阶矩均为单位阵的显式矩阵形式：任何以 `Cov = I` 为健康点的反塌缩项
在这两个解上都取零。 -/
theorem cov_is_identity :
    (fun i j : Fin 2 => zSecondMoment pAlign i j) = (1 : Matrix (Fin 2) (Fin 2) ℝ) ∧
    (fun i j : Fin 2 => zSecondMoment pMis i j) = (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
  have h : ∀ p : Fin 4 × Fin 2 → ℝ,
      (∀ i j, zSecondMoment p i j = if i = j then 1 else 0) →
      (fun i j => zSecondMoment p i j) = (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
    intro p hp
    funext i j
    rw [hp i j, Matrix.one_apply]
  exact ⟨h pAlign zSecondMoment_pAlign, h pMis zSecondMoment_pMis⟩

/-- **E5 witness 的损失盲性**：只依赖二阶矩（即只依赖 `Cov(z)`）的损失
在「完全对齐」与「完全不对齐」两个解上取相同值。 -/
theorem secondMoment_loss_blind
    (L : (Fin 2 → Fin 2 → ℝ) → ℝ) :
    L (fun i j => zSecondMoment pAlign i j) = L (fun i j => zSecondMoment pMis i j) := by
  congr 1
  funext i j
  rw [zSecondMoment_pAlign, zSecondMoment_pMis]

end E5Witness

/-! ## E5 立方体 witness：`d = 3`，对齐只在三阶交叉矩中可见

二维 witness 的对齐信号出现在一阶交叉矩 `E[z₀ · sgn y]` 中，仍属「二阶可测」。
这里把维度提到 `d = 3`，让读出 `y` 是三个坐标的**三阶交互**：
`y` 由 `z₀ z₁ z₂` 的符号确定。于是

* 两个联合分布共享同一 `z` 边缘、同一 `Cov(z) = I₃`；
* 交叉二阶矩 `E[zᵢ · sgn y]` 对全部 `i` 都为零——**跨模态协方差也看不到对齐**；
* 只有三阶交叉矩 `E[z₀ z₁ z₂ · sgn y]` 不同（`1` vs `0`）。

因此任何到二阶为止的对齐度量（单模态协方差、跨模态交叉协方差、线性 CCA、
线性 CKA）都无法区分这两个解；这正是「非协方差对齐」的含义。互信息仍是
`log 2` vs `0`。一般 `d ≥ 3` 可用同一奇偶构造在前三维上张成、其余维独立，
本文件只形式化 `d = 3` 的最小实例。 -/

section E5CubeWitness

/-- 三维潜变量：前两维取 `quad`，第三维取 `sgn`，共 8 个 `(±1,±1,±1)` 顶点。 -/
def cube (x : Fin 4 × Fin 2) : Fin 3 → ℝ :=
  ![quad x.1 0, quad x.1 1, sgn x.2]

/-- 8 点均匀 `z` 边缘。 -/
noncomputable def pzCube : Fin 4 × Fin 2 → ℝ := fun _ => 1 / 8

/-- 三阶奇偶读出：`z₀ z₁ z₂ = +1` 时 `y = 0`，否则 `y = 1`。 -/
noncomputable def bitCube (x : Fin 4 × Fin 2) : Fin 2 :=
  if cube x 0 * cube x 1 * cube x 2 = 1 then 0 else 1

/-- 对齐联合分布：`y` 由三阶交互确定。 -/
noncomputable def pAlignCube : (Fin 4 × Fin 2) × Fin 2 → ℝ := diag bitCube pzCube

/-- 错配联合分布：`y` 独立于 `z`，边缘均匀。 -/
noncomputable def pMisCube : (Fin 4 × Fin 2) × Fin 2 → ℝ := fun x => pzCube x.1 * (1 / 2)

/-- 三阶符号与读出符号一致：`sgn (bit z) = z₀ z₁ z₂`。 -/
lemma sgn_bitCube (x : Fin 4 × Fin 2) :
    sgn (bitCube x) = cube x 0 * cube x 1 * cube x 2 := by
  obtain ⟨k, b⟩ := x
  fin_cases k <;> fin_cases b <;>
    simp [bitCube, sgn, cube, quad] <;>
    norm_num

/-- `pAlignCube` 的 `z` 边缘就是 `pzCube`。 -/
lemma marginalX_pAlignCube : marginalX pAlignCube = pzCube := marginalX_diag bitCube pzCube

/-- `pMisCube` 的 `z` 边缘同样是 `pzCube`。 -/
lemma marginalX_pMisCube : marginalX pMisCube = pzCube := by
  funext a
  simp only [marginalX, pMisCube, pzCube]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  simp only [nsmul_eq_mul]
  norm_num

/-- `pMisCube` 的 `y` 边缘均匀。 -/
lemma marginalY_pMisCube : marginalY pMisCube = fun _ : Fin 2 => (1 / 2 : ℝ) := by
  funext b
  simp only [marginalY, pMisCube, pzCube]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin,
    Fintype.card_fin]
  simp only [nsmul_eq_mul]
  norm_num

/-- 三阶奇偶读出把 8 个顶点二等分，推前为均匀分布。 -/
lemma map_bitCube_pzCube : map bitCube pzCube = fun _ : Fin 2 => (1 / 2 : ℝ) := by
  funext b
  fin_cases b <;>
    simp [map, pzCube, bitCube, cube, quad, sgn, Fintype.sum_prod_type,
      Fin.sum_univ_four, Fin.sum_univ_two]
  all_goals norm_num

/-- `pAlignCube` 的 `y` 边缘也是均匀。 -/
lemma marginalY_pAlignCube : marginalY pAlignCube = fun _ : Fin 2 => (1 / 2 : ℝ) := by
  unfold pAlignCube
  rw [marginalY_diag, map_bitCube_pzCube]

/-- `pzCube` 的熵为 `log 8`。 -/
lemma entropy_pzCube : entropy pzCube = Real.log 8 := by
  unfold pzCube
  exact entropy_uniform_eight

/-- `pMisCube` 是 `16` 原子均匀分布。 -/
lemma pMisCube_eq_uniform :
    pMisCube = fun _ : (Fin 4 × Fin 2) × Fin 2 => (1 / 16 : ℝ) := by
  funext x
  unfold pMisCube pzCube
  norm_num

/-- `16` 原子均匀分布的熵为 `log 16`。 -/
lemma entropy_uniform_sixteen :
    entropy (fun _ : (Fin 4 × Fin 2) × Fin 2 => (1 / 16 : ℝ)) = Real.log 16 := by
  rw [entropy, Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_prod]
  simp only [Fintype.card_fin, Real.negMulLog, nsmul_eq_mul]
  rw [show (1 / 16 : ℝ) = 16⁻¹ by norm_num, Real.log_inv]
  ring

/-- 错配解的互信息为零。 -/
lemma mutualInformation_pMisCube : mutualInformation pMisCube = 0 := by
  unfold mutualInformation
  rw [marginalX_pMisCube, marginalY_pMisCube, pMisCube_eq_uniform, entropy_pzCube,
    entropy_half_fin2, entropy_uniform_sixteen]
  have h8 : Real.log 8 = 3 * Real.log 2 := by
    rw [show (8 : ℝ) = 2 ^ 3 by norm_num, Real.log_pow]
    push_cast
    ring
  have h16 : Real.log 16 = 4 * Real.log 2 := by
    rw [show (16 : ℝ) = 2 ^ 4 by norm_num, Real.log_pow]
    push_cast
    ring
  rw [h8, h16]
  ring

/-- 对齐解的互信息为 `log 2`。 -/
lemma mutualInformation_pAlignCube : mutualInformation pAlignCube = Real.log 2 := by
  unfold pAlignCube
  rw [mutualInformation_eq_entropy_of_deterministic bitCube pzCube, map_bitCube_pzCube,
    entropy_half_fin2]

/-- 联合分布下 `z` 的一阶矩。 -/
noncomputable def zFirstMoment3 (p : (Fin 4 × Fin 2) × Fin 2 → ℝ) (i : Fin 3) : ℝ :=
  ∑ x, p x * cube x.1 i

/-- 联合分布下 `z` 的二阶矩。 -/
noncomputable def zSecondMoment3 (p : (Fin 4 × Fin 2) × Fin 2 → ℝ) (i j : Fin 3) : ℝ :=
  ∑ x, p x * cube x.1 i * cube x.1 j

/-- 跨模态交叉二阶矩 `E[zᵢ · sgn y]`。 -/
noncomputable def zyMoment3 (p : (Fin 4 × Fin 2) × Fin 2 → ℝ) (i : Fin 3) : ℝ :=
  ∑ x, p x * cube x.1 i * sgn x.2

/-- 三阶交叉矩 `E[z₀ z₁ z₂ · sgn y]`，这是本 witness 中唯一能区分对齐的量。 -/
noncomputable def zyThirdMoment (p : (Fin 4 × Fin 2) × Fin 2 → ℝ) : ℝ :=
  ∑ x, p x * (cube x.1 0 * cube x.1 1 * cube x.1 2) * sgn x.2

/-- 对齐解的一阶矩为零。 -/
lemma zFirstMoment3_pAlignCube (i : Fin 3) : zFirstMoment3 pAlignCube i = 0 := by
  fin_cases i <;>
    simp [zFirstMoment3, pAlignCube, diag, pzCube, Fintype.sum_prod_type,
      Fin.sum_univ_four, Fin.sum_univ_two, cube, quad, sgn]

/-- 错配解的一阶矩为零。 -/
lemma zFirstMoment3_pMisCube (i : Fin 3) : zFirstMoment3 pMisCube i = 0 := by
  fin_cases i <;>
    simp [zFirstMoment3, pMisCube, pzCube, Fintype.sum_prod_type, Fin.sum_univ_four,
      Fin.sum_univ_two, cube, quad, sgn]

/-- 对齐解的二阶矩为单位阵。 -/
lemma zSecondMoment3_pAlignCube (i j : Fin 3) :
    zSecondMoment3 pAlignCube i j = if i = j then 1 else 0 := by
  fin_cases i <;> fin_cases j <;>
    simp [zSecondMoment3, pAlignCube, diag, pzCube, Fintype.sum_prod_type,
      Fin.sum_univ_four, Fin.sum_univ_two, cube, quad, sgn]
  all_goals norm_num

/-- 错配解的二阶矩与对齐解逐元素相同，都是单位阵。 -/
lemma zSecondMoment3_pMisCube (i j : Fin 3) :
    zSecondMoment3 pMisCube i j = if i = j then 1 else 0 := by
  fin_cases i <;> fin_cases j <;>
    simp [zSecondMoment3, pMisCube, pzCube, Fintype.sum_prod_type, Fin.sum_univ_four,
      Fin.sum_univ_two, cube, quad, sgn]
  all_goals norm_num

/-- **交叉二阶矩为零**：对齐解中 `E[zᵢ · sgn y] = 0` 对三个坐标都成立。
这是「非协方差对齐」的关键——跨模态协方差看不到三阶交互。 -/
lemma zyMoment3_pAlignCube (i : Fin 3) : zyMoment3 pAlignCube i = 0 := by
  fin_cases i <;>
    simp [zyMoment3, pAlignCube, diag, pzCube, bitCube, Fintype.sum_prod_type,
      Fin.sum_univ_four, Fin.sum_univ_two, cube, quad, sgn]
  all_goals norm_num

/-- 错配解的交叉二阶矩同样为零。 -/
lemma zyMoment3_pMisCube (i : Fin 3) : zyMoment3 pMisCube i = 0 := by
  fin_cases i <;>
    simp [zyMoment3, pMisCube, pzCube, Fintype.sum_prod_type, Fin.sum_univ_two,
      cube, quad, sgn]

/-- 对齐解的三阶交叉矩为 `1`：`E[(z₀z₁z₂)²] = 1`。 -/
lemma zyThirdMoment_pAlignCube : zyThirdMoment pAlignCube = 1 := by
  simp [zyThirdMoment, pAlignCube, diag, pzCube, bitCube, Fintype.sum_prod_type,
    Fin.sum_univ_four, Fin.sum_univ_two, cube, quad, sgn]
  norm_num

/-- 错配解的三阶交叉矩为零。 -/
lemma zyThirdMoment_pMisCube : zyThirdMoment pMisCube = 0 := by
  simp [zyThirdMoment, pMisCube, pzCube, Fintype.sum_prod_type, Fin.sum_univ_two,
    cube, quad, sgn]

/-- **E5 的非协方差对齐 witness（`d = 3`）**：两个联合分布共享 `z` 边缘、零均值、
`Cov(z) = I₃`，并且**全部交叉二阶矩都为零**；只有三阶交叉矩与互信息不同。
因此任何到二阶为止的对齐度量都无法区分「完全不对齐」与「完全对齐」。 -/
theorem nonCovarianceAlignmentWitness :
    marginalX pAlignCube = marginalX pMisCube ∧
    (∀ i : Fin 3, zFirstMoment3 pAlignCube i = 0 ∧ zFirstMoment3 pMisCube i = 0) ∧
    (∀ i j : Fin 3, zSecondMoment3 pAlignCube i j = zSecondMoment3 pMisCube i j) ∧
    (∀ i : Fin 3, zyMoment3 pAlignCube i = 0 ∧ zyMoment3 pMisCube i = 0) ∧
    zyThirdMoment pAlignCube = 1 ∧
    zyThirdMoment pMisCube = 0 ∧
    mutualInformation pAlignCube = Real.log 2 ∧
    mutualInformation pMisCube = 0 := by
  refine ⟨?_, ?_, ?_, ?_, zyThirdMoment_pAlignCube, zyThirdMoment_pMisCube,
    mutualInformation_pAlignCube, mutualInformation_pMisCube⟩
  · rw [marginalX_pAlignCube, marginalX_pMisCube]
  · intro i
    exact ⟨zFirstMoment3_pAlignCube i, zFirstMoment3_pMisCube i⟩
  · intro i j
    rw [zSecondMoment3_pAlignCube, zSecondMoment3_pMisCube]
  · intro i
    exact ⟨zyMoment3_pAlignCube i, zyMoment3_pMisCube i⟩

/-- 二阶（含交叉）完全不可见：两个解的 `Cov(z)` 都是 `I₃`，交叉二阶矩都是零，
但互信息分别为 `log 2` 与 `0`。 -/
theorem cube_second_order_blind :
    (∀ i j : Fin 3, zSecondMoment3 pAlignCube i j = if i = j then 1 else 0) ∧
    (∀ i j : Fin 3, zSecondMoment3 pMisCube i j = if i = j then 1 else 0) ∧
    (∀ i : Fin 3, zyMoment3 pAlignCube i = 0) ∧
    (∀ i : Fin 3, zyMoment3 pMisCube i = 0) :=
  ⟨zSecondMoment3_pAlignCube, zSecondMoment3_pMisCube, zyMoment3_pAlignCube,
    zyMoment3_pMisCube⟩

end E5CubeWitness

/-! ## E5 一般维度 witness：`d = 3 + k` 的乘积扩展

三阶构造只用到前三维；其余 `k` 维取独立均匀符号，既不改变任何二阶矩，
也不改变互信息（独立乘积的熵可加）。因此同一结论对任意 `d = 3 + k ≥ 3`
成立。本段把 `Fin d → Fin 2` 写成 `(Fin 4 × Fin 2) × (Fin k → Fin 2)`，
避免 `Fin d` 的索引分裂，同时保留「一般 `d`」的语义。 -/

section E5GeneralWitness

/-- 一般 `d = 3 + k` 的潜变量：前三坐标用 8 点立方体，其余 `k` 维独立符号。 -/
abbrev ZGen (k : ℕ) := (Fin 4 × Fin 2) × (Fin k → Fin 2)

/-- 均匀边缘 `2^-(3+k)`。 -/
noncomputable def pzGenK (k : ℕ) : ZGen k → ℝ := fun _ => (1 / 2 : ℝ) ^ (3 + k)

/-- 读出只看前三坐标，因此沿用 `bitCube`。 -/
noncomputable def bitGenK {k : ℕ} (z : ZGen k) : Fin 2 := bitCube z.1

/-- 对齐联合分布：`y` 由前三坐标的三阶交互确定，其余维独立。 -/
noncomputable def pAlignGenK {k : ℕ} : ZGen k × Fin 2 → ℝ := diag bitGenK (pzGenK k)

/-- 错配联合分布：`y` 与全部 `z` 独立。 -/
noncomputable def pMisGenK {k : ℕ} : ZGen k × Fin 2 → ℝ :=
  fun x => pzGenK k x.1 * (1 / 2)

/-! ### 通用求和工具 -/

/-- 有限乘积空间上的求和可分解为逐坐标求和的乘积。 -/
lemma sum_pi_prod {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι]
    (g : ι → κ → ℝ) :
    (∑ z : ι → κ, ∏ i, g i (z i)) = ∏ i, ∑ b : κ, g i b := by
  rw [← Fintype.piFinset_univ]
  exact Finset.sum_prod_piFinset Finset.univ g

/-- 符号和为零。 -/
lemma sum_sgn : (∑ b : Fin 2, sgn b) = 0 := by
  simp [sgn, Fin.sum_univ_two]

/-- 符号幂和：偶数次为 `2`，奇数次为 `0`。 -/
lemma sum_sgn_pow (m : ℕ) :
    (∑ b : Fin 2, sgn b ^ m) = if Even m then 2 else 0 := by
  rw [Fin.sum_univ_two]
  simp only [sgn, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
  by_cases h : Even m
  · rw [if_pos h, Even.neg_one_pow h]
    norm_num
  · rw [if_neg h]
    have ho : Odd m := Nat.not_even_iff_odd.mp h
    rw [Odd.neg_one_pow ho]
    norm_num

/-- 常数乘两个因子的乘积和可分解。 -/
lemma sum_prod_mul {α β : Type*} [Fintype α] [Fintype β]
    (c : ℝ) (f : α → ℝ) (g : β → ℝ) :
    (∑ x : α × β, c * f x.1 * g x.2) = c * (∑ a, f a) * (∑ b, g b) := by
  rw [Fintype.sum_prod_type]
  simp_rw [← Finset.mul_sum]
  rw [← Finset.sum_mul, ← Finset.mul_sum]

/-- 前三坐标指数向量 `m` 对应的 8 点矩。 -/
noncomputable def headMoment (m : Fin 3 → ℕ) : ℝ :=
  ∑ a : Fin 4 × Fin 2, ∏ i : Fin 3, cube a i ^ m i

/-- 一般维度的 `z` 矩：前三坐标指数 `m`、其余坐标指数 `n`。 -/
noncomputable def zMomK {k : ℕ} (m : Fin 3 → ℕ) (n : Fin k → ℕ) : ℝ :=
  ∑ x : ZGen k, pzGenK k x * (∏ i : Fin 3, cube x.1 i ^ m i)
    * (∏ j : Fin k, sgn (x.2 j) ^ n j)

/-- `zMomK` 分解为「前三坐标 8 点求和」×「其余坐标逐维求和」。 -/
lemma zMomK_eq {k : ℕ} (m : Fin 3 → ℕ) (n : Fin k → ℕ) :
    zMomK m n
      = (1 / 2 : ℝ) ^ (3 + k) * headMoment m
          * (∏ j : Fin k, ∑ b : Fin 2, sgn b ^ n j) := by
  unfold zMomK pzGenK headMoment
  rw [sum_prod_mul (α := Fin 4 × Fin 2) (β := Fin k → Fin 2)
    ((1 / 2 : ℝ) ^ (3 + k))
    (fun a => ∏ i, cube a i ^ m i)
    (fun b => ∏ j, sgn (b j) ^ n j)]
  rw [sum_pi_prod (g := fun j (b : Fin 2) => sgn b ^ n j)]

/-- 其余坐标的矩乘积；出现奇数指数时为零。 -/
lemma tailProd_zero {k : ℕ} (n : Fin k → ℕ) (h : ∃ j, Odd (n j)) :
    (∏ j : Fin k, ∑ b : Fin 2, sgn b ^ n j) = 0 := by
  obtain ⟨j, hj⟩ := h
  refine Finset.prod_eq_zero (Finset.mem_univ j) ?_
  rw [sum_sgn_pow, if_neg]
  exact Nat.not_even_iff_odd.mpr hj

/-- 其余坐标全偶时，矩乘积为 `2^k`。 -/
lemma tailProd_two {k : ℕ} (n : Fin k → ℕ) (h : ∀ j, Even (n j)) :
    (∏ j : Fin k, ∑ b : Fin 2, sgn b ^ n j) = (2 : ℝ) ^ k := by
  have h2 : ∀ j : Fin k, (∑ b : Fin 2, sgn b ^ n j) = 2 := by
    intro j
    rw [sum_sgn_pow, if_pos (h j)]
  rw [Finset.prod_congr rfl (fun j _ => h2 j)]
  simp [Finset.prod_const, Finset.card_univ, Fintype.card_fin]

/-- 三阶交互的指数向量：前三维各一次。 -/
def triVec : Fin 3 → ℕ := fun _ => 1

lemma headMoment_zero : headMoment (0 : Fin 3 → ℕ) = 8 := by
  unfold headMoment
  simp [Fintype.sum_prod_type, Fin.sum_univ_four, Fin.sum_univ_two]

lemma headMoment_single (i : Fin 3) : headMoment (Pi.single i 1) = 0 := by
  unfold headMoment
  fin_cases i <;>
    simp [Fintype.sum_prod_type, Fin.sum_univ_four, Fin.sum_univ_two, Fin.prod_univ_three,
      cube, quad, sgn, Pi.single_eq_same, Pi.single_eq_of_ne]
  all_goals norm_num

lemma headMoment_second (i j : Fin 3) :
    headMoment (Pi.single i 1 + Pi.single j 1) = if i = j then 8 else 0 := by
  unfold headMoment
  fin_cases i <;> fin_cases j <;>
    simp [Fintype.sum_prod_type, Fin.sum_univ_four, Fin.sum_univ_two, Fin.prod_univ_three,
      cube, quad, sgn, Pi.single_eq_same, Pi.single_eq_of_ne]
  all_goals norm_num

lemma headMoment_cross (i : Fin 3) : headMoment (Pi.single i 1 + triVec) = 0 := by
  unfold headMoment triVec
  fin_cases i <;>
    simp [Fintype.sum_prod_type, Fin.sum_univ_four, Fin.sum_univ_two, Fin.prod_univ_three,
      cube, quad, sgn, Pi.single_eq_same, Pi.single_eq_of_ne]
  all_goals norm_num

lemma headMoment_tri : headMoment (fun _ : Fin 3 => 2) = 8 := by
  unfold headMoment
  simp [Fintype.sum_prod_type, Fin.sum_univ_four, Fin.sum_univ_two, Fin.prod_univ_three,
    cube, quad, sgn]
  norm_num

/-- 归一化恒等式 `(1/2)^(3+k) · 2^3 · 2^k = 1`。 -/
lemma normalize_pow (k : ℕ) :
    (1 / 2 : ℝ) ^ (3 + k) * 8 * (2 : ℝ) ^ k = 1 := by
  rw [div_pow, one_pow, pow_add]
  norm_num
  field_simp

/-! ### `zMomK` 的具体值 -/

lemma zMomK_zero_zero {k : ℕ} :
    zMomK (0 : Fin 3 → ℕ) (0 : Fin k → ℕ) = 1 := by
  rw [zMomK_eq, headMoment_zero, tailProd_two (0 : Fin k → ℕ) (fun _ => (⟨0, rfl⟩ : Even 0))]
  exact normalize_pow k

lemma zMomK_singleZ {k : ℕ} (i : Fin 3) :
    zMomK (Pi.single i 1) (0 : Fin k → ℕ) = 0 := by
  rw [zMomK_eq, headMoment_single i]
  ring

lemma zMomK_secondZ {k : ℕ} (i j : Fin 3) :
    zMomK (Pi.single i 1 + Pi.single j 1) (0 : Fin k → ℕ)
      = if i = j then 1 else 0 := by
  rw [zMomK_eq, headMoment_second i j, tailProd_two (0 : Fin k → ℕ) (fun _ => (⟨0, rfl⟩ : Even 0))]
  by_cases h : i = j
  · rw [if_pos h, if_pos h]
    exact normalize_pow k
  · rw [if_neg h, if_neg h]
    ring

lemma zMomK_singleT {k : ℕ} (j : Fin k) :
    zMomK (0 : Fin 3 → ℕ) (Pi.single j (1 : ℕ)) = 0 := by
  rw [zMomK_eq, headMoment_zero]
  have h0 : (∏ j' : Fin k, ∑ b : Fin 2, sgn b ^ (Pi.single j (1 : ℕ) : Fin k → ℕ) j') = 0 := by
    refine tailProd_zero _ ⟨j, ?_⟩
    rw [Pi.single_eq_same]
    exact ⟨0, rfl⟩
  rw [h0]
  ring

lemma zMomK_secondT {k : ℕ} (j : Fin k) :
    zMomK (0 : Fin 3 → ℕ) (Pi.single j (2 : ℕ)) = 1 := by
  rw [zMomK_eq, headMoment_zero]
  have hE : ∀ j' : Fin k, Even ((Pi.single j (2 : ℕ) : Fin k → ℕ) j') := by
    intro j'
    by_cases h : j' = j
    · subst h
      rw [Pi.single_eq_same]
      exact ⟨1, rfl⟩
    · simp [Pi.single, Function.update, h]
  rw [tailProd_two _ hE]
  exact normalize_pow k

/-- 其余坐标的二阶矩：`i = j` 时为单位值，否则为零。 -/
lemma zMomK_secondT' {k : ℕ} (i j : Fin k) :
    zMomK (0 : Fin 3 → ℕ) (Pi.single i 1 + Pi.single j 1)
      = if i = j then 1 else 0 := by
  by_cases h : i = j
  · subst h
    have hn : (Pi.single i 1 + Pi.single i 1 : Fin k → ℕ) = Pi.single i 2 := by
      funext t
      simp only [Pi.add_apply, Pi.single, Function.update]
      by_cases ht : t = i <;> simp [ht]
    rw [hn, if_pos rfl]
    exact zMomK_secondT i
  · rw [if_neg h, zMomK_eq, headMoment_zero]
    have h0 : (∏ j' : Fin k,
        ∑ b : Fin 2, sgn b ^ ((Pi.single i 1 + Pi.single j 1 : Fin k → ℕ) j')) = 0 := by
      refine tailProd_zero _ ⟨i, ?_⟩
      have hi : (Pi.single i 1 + Pi.single j 1 : Fin k → ℕ) i = 1 := by
        simp [Pi.single_eq_same, Pi.single_eq_of_ne, h]
      rw [hi]
      exact ⟨0, rfl⟩
    rw [h0]
    ring

lemma zMomK_cross {k : ℕ} (i : Fin 3) (j : Fin k) :
    zMomK (Pi.single i 1) (Pi.single j 1) = 0 := by
  rw [zMomK_eq, headMoment_single i]
  ring

lemma zMomK_crossZy {k : ℕ} (i : Fin 3) :
    zMomK (Pi.single i 1 + triVec) (0 : Fin k → ℕ) = 0 := by
  rw [zMomK_eq, headMoment_cross i, tailProd_two (0 : Fin k → ℕ) (fun _ => (⟨0, rfl⟩ : Even 0))]
  ring

lemma zMomK_tri {k : ℕ} :
    zMomK (fun _ : Fin 3 => 2) (0 : Fin k → ℕ) = 1 := by
  rw [zMomK_eq, headMoment_tri, tailProd_two (0 : Fin k → ℕ) (fun _ => (⟨0, rfl⟩ : Even 0))]
  exact normalize_pow k

/-- **一般维度 `d = 3 + k ≥ 3` 的矩盲性**：一阶全零、二阶为单位阵、所有交叉二阶
（前三 × 其余、前三 × 读出）为零；只有三阶交叉矩为 `1`。因此任何到二阶为止的
对齐统计量都无法区分「完全不对齐」与「完全对齐」。 -/
theorem generalMomentBlind {k : ℕ} :
    zMomK (0 : Fin 3 → ℕ) (0 : Fin k → ℕ) = 1 ∧
    (∀ i : Fin 3, zMomK (Pi.single i 1) (0 : Fin k → ℕ) = 0) ∧
    (∀ j : Fin k, zMomK (0 : Fin 3 → ℕ) (Pi.single j 1) = 0) ∧
    (∀ i j : Fin 3, zMomK (Pi.single i 1 + Pi.single j 1) (0 : Fin k → ℕ)
      = if i = j then 1 else 0) ∧
    (∀ i j : Fin k, zMomK (0 : Fin 3 → ℕ) (Pi.single i 1 + Pi.single j 1)
      = if i = j then 1 else 0) ∧
    (∀ i : Fin 3, ∀ j : Fin k, zMomK (Pi.single i 1) (Pi.single j 1) = 0) ∧
    (∀ i : Fin 3, zMomK (Pi.single i 1 + triVec) (0 : Fin k → ℕ) = 0) ∧
    zMomK (fun _ : Fin 3 => 2) (0 : Fin k → ℕ) = 1 :=
  ⟨zMomK_zero_zero, zMomK_singleZ, zMomK_singleT, zMomK_secondZ, zMomK_secondT',
    zMomK_cross, zMomK_crossZy, zMomK_tri⟩

end E5GeneralWitness

/-! ## E3 witness：同源 query 把条件互信息抹平

E3 的 Fano 下界条件在 `q` 上。若 `q` 与目标 `x` 同源（`q = x`），则
`H(x|q) = 0`，下界 `≤ 0`。本段给出两个具体的有限联合分布作为见证：
两者都满足 `q = x`，因此 `H(x|q) = 0`、Fano 下界在 `ε = 0` 时等于 `0`；
但一个完全对齐（`z = x`）、一个完全不对齐（`z` 独立），
其**条件互信息 `I(z;x|q)` 都是 `0`**，而边缘互信息分别为 `log 2` 与 `0`。
因此同源 query 使「重建误差 / 条件互信息」无法区分对齐与不对齐。 -/

section E3Witness

/-- `(Z,Q)` 边缘。 -/
noncomputable def margZQ (p : (Fin 2 × Fin 2) × Fin 2 → ℝ) : Fin 2 × Fin 2 → ℝ :=
  fun zq => ∑ x, p ((zq.1, x), zq.2)

/-- `(X,Q)` 边缘。 -/
noncomputable def margXQ (p : (Fin 2 × Fin 2) × Fin 2 → ℝ) : Fin 2 × Fin 2 → ℝ :=
  fun xq => ∑ z, p ((z, xq.1), xq.2)

/-- `Q` 边缘。 -/
noncomputable def margQ (p : (Fin 2 × Fin 2) × Fin 2 → ℝ) : Fin 2 → ℝ :=
  fun q => ∑ z, ∑ x, p ((z, x), q)

/-- `(Z,X)` 边缘。 -/
noncomputable def margZX (p : (Fin 2 × Fin 2) × Fin 2 → ℝ) : Fin 2 × Fin 2 → ℝ :=
  fun zx => ∑ q, p (zx, q)

/-- 条件熵 `H(X|Q) = H(X,Q) − H(Q)`。 -/
noncomputable def condEntropyXQ (p : (Fin 2 × Fin 2) × Fin 2 → ℝ) : ℝ :=
  entropy (margXQ p) - entropy (margQ p)

/-- 条件互信息 `I(Z;X|Q) = H(Z,Q) + H(X,Q) − H(Q) − H(Z,X,Q)`。 -/
noncomputable def condMI (p : (Fin 2 × Fin 2) × Fin 2 → ℝ) : ℝ :=
  entropy (margZQ p) + entropy (margXQ p) - entropy (margQ p) - entropy p

/-- 同源 query + 完全对齐：`q = x`、`z = x`、`x` 均匀。 -/
noncomputable def pLeakAlign : (Fin 2 × Fin 2) × Fin 2 → ℝ :=
  fun p => if p.1.1 = p.1.2 ∧ p.1.2 = p.2 then 1 / 2 else 0

/-- 同源 query + 完全不对齐：`q = x`、`x` 均匀、`z` 独立均匀。 -/
noncomputable def pLeakIndep : (Fin 2 × Fin 2) × Fin 2 → ℝ :=
  fun p => if p.1.2 = p.2 then 1 / 4 else 0

lemma margQ_pLeakAlign : margQ pLeakAlign = fun _ : Fin 2 => (1 / 2 : ℝ) := by
  funext q
  fin_cases q <;>
    simp [margQ, pLeakAlign, Fintype.sum_prod_type, Fin.sum_univ_two]
  all_goals norm_num

lemma margQ_pLeakIndep : margQ pLeakIndep = fun _ : Fin 2 => (1 / 2 : ℝ) := by
  funext q
  fin_cases q <;>
    simp [margQ, pLeakIndep, Fintype.sum_prod_type, Fin.sum_univ_two]
  all_goals norm_num

lemma margXQ_pLeakAlign :
    margXQ pLeakAlign = fun p : Fin 2 × Fin 2 => if p.1 = p.2 then (1 / 2 : ℝ) else 0 := by
  funext p
  obtain ⟨x, q⟩ := p
  fin_cases x <;> fin_cases q <;>
    simp [margXQ, pLeakAlign, Fintype.sum_prod_type, Fin.sum_univ_two]
  all_goals norm_num

lemma margXQ_pLeakIndep :
    margXQ pLeakIndep = fun p : Fin 2 × Fin 2 => if p.1 = p.2 then (1 / 2 : ℝ) else 0 := by
  funext p
  obtain ⟨x, q⟩ := p
  fin_cases x <;> fin_cases q <;>
    simp [margXQ, pLeakIndep, Fintype.sum_prod_type, Fin.sum_univ_two]
  all_goals norm_num

lemma margZQ_pLeakAlign :
    margZQ pLeakAlign = fun p : Fin 2 × Fin 2 => if p.1 = p.2 then (1 / 2 : ℝ) else 0 := by
  funext p
  obtain ⟨z, q⟩ := p
  fin_cases z <;> fin_cases q <;>
    simp [margZQ, pLeakAlign, Fintype.sum_prod_type, Fin.sum_univ_two]
  all_goals norm_num

lemma margZQ_pLeakIndep :
    margZQ pLeakIndep = fun _ : Fin 2 × Fin 2 => (1 / 4 : ℝ) := by
  funext p
  simp [margZQ, pLeakIndep, Fintype.sum_prod_type, Fin.sum_univ_two]

lemma margZX_pLeakAlign :
    margZX pLeakAlign = fun p : Fin 2 × Fin 2 => if p.1 = p.2 then (1 / 2 : ℝ) else 0 := by
  funext p
  obtain ⟨z, x⟩ := p
  fin_cases z <;> fin_cases x <;>
    simp [margZX, pLeakAlign, Fintype.sum_prod_type, Fin.sum_univ_two]
  all_goals norm_num

lemma margZX_pLeakIndep :
    margZX pLeakIndep = fun _ : Fin 2 × Fin 2 => (1 / 4 : ℝ) := by
  funext p
  simp [margZX, pLeakIndep, Fintype.sum_prod_type, Fin.sum_univ_two]

/-- 对角 `Fin 2 × Fin 2` 分布的熵为 `log 2`。 -/
lemma entropy_diagFin2 :
    entropy (fun p : Fin 2 × Fin 2 => if p.1 = p.2 then (1 / 2 : ℝ) else 0) = Real.log 2 := by
  rw [entropy, Fintype.sum_prod_type]
  simp only [Fin.sum_univ_two]
  norm_num [Real.negMulLog]
  rw [show (1 / 2 : ℝ) = 2⁻¹ by norm_num, Real.log_inv]
  ring

/-- `Fin 2 × Fin 2` 上均匀分布的熵为 `log 4`。 -/
lemma entropy_uniform_fin2 :
    entropy (fun _ : Fin 2 × Fin 2 => (1 / 4 : ℝ)) = Real.log 4 := by
  rw [entropy, Finset.sum_const, Finset.card_univ, Fintype.card_prod]
  simp only [Real.negMulLog, nsmul_eq_mul]
  norm_num
  rw [show (1 / 4 : ℝ) = 4⁻¹ by norm_num, Real.log_inv]
  ring

/-- `Fin 2 × Fin 2` 均匀边缘为均匀 `1/2`。 -/
lemma marginalX_uniform_fin2 :
    marginalX (fun _ : Fin 2 × Fin 2 => (1 / 4 : ℝ)) = fun _ : Fin 2 => 1 / 2 := by
  funext a
  simp only [marginalX, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  simp only [nsmul_eq_mul]
  norm_num

lemma marginalY_uniform_fin2 :
    marginalY (fun _ : Fin 2 × Fin 2 => (1 / 4 : ℝ)) = fun _ : Fin 2 => 1 / 2 := by
  funext b
  simp only [marginalY, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  simp only [nsmul_eq_mul]
  norm_num

lemma entropy_pLeakAlign : entropy pLeakAlign = Real.log 2 := by
  rw [entropy, Fintype.sum_prod_type, Fintype.sum_prod_type]
  simp only [pLeakAlign, Fin.sum_univ_two]
  norm_num [Real.negMulLog]
  rw [show (1 / 2 : ℝ) = 2⁻¹ by norm_num, Real.log_inv]
  ring

lemma entropy_pLeakIndep : entropy pLeakIndep = Real.log 4 := by
  rw [entropy, Fintype.sum_prod_type, Fintype.sum_prod_type]
  simp only [pLeakIndep, Fin.sum_univ_two]
  norm_num [Real.negMulLog]
  rw [show (1 / 4 : ℝ) = 4⁻¹ by norm_num, Real.log_inv]
  ring

/-- **E3 的 witness**：同源 query 下，对齐与不对齐两个分布都满足
`H(X|Q) = 0`、`I(Z;X|Q) = 0`，且 `ε = 0` 时 Fano 下界也等于 `0`；
但两者的边缘互信息分别为 `log 2` 与 `0`。因此条件化在 query 上之后，
重建误差与条件互信息都无法区分对齐与不对齐。 -/
theorem queryLeak_witness :
    condEntropyXQ pLeakAlign = 0 ∧
    condEntropyXQ pLeakIndep = 0 ∧
    condMI pLeakAlign = 0 ∧
    condMI pLeakIndep = 0 ∧
    mutualInformation (margZX pLeakAlign) = Real.log 2 ∧
    mutualInformation (margZX pLeakIndep) = 0 ∧
    FanoBound (condEntropyXQ pLeakAlign) 0 2 = 0 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold condEntropyXQ
    rw [margXQ_pLeakAlign, margQ_pLeakAlign, entropy_diagFin2, entropy_half_fin2]
    ring
  · unfold condEntropyXQ
    rw [margXQ_pLeakIndep, margQ_pLeakIndep, entropy_diagFin2, entropy_half_fin2]
    ring
  · unfold condMI
    rw [margZQ_pLeakAlign, margXQ_pLeakAlign, margQ_pLeakAlign, entropy_pLeakAlign,
      entropy_diagFin2, entropy_half_fin2]
    ring
  · unfold condMI
    rw [margZQ_pLeakIndep, margXQ_pLeakIndep, margQ_pLeakIndep, entropy_pLeakIndep,
      entropy_uniform_fin2, entropy_diagFin2, entropy_half_fin2]
    ring
  · have h : margZX pLeakAlign = diag id (fun _ : Fin 2 => (1 / 2 : ℝ)) := by
      funext p
      simp [margZX_pLeakAlign, diag]
    rw [h, mutualInformation_eq_entropy_of_deterministic]
    rw [map_id_eq, entropy_half_fin2]
  · have h : margZX pLeakIndep = fun _ : Fin 2 × Fin 2 => (1 / 4 : ℝ) :=
      margZX_pLeakIndep
    rw [h]
    unfold mutualInformation
    rw [marginalX_uniform_fin2, marginalY_uniform_fin2, entropy_half_fin2,
      entropy_uniform_fin2]
    have h4 : Real.log 4 = 2 * Real.log 2 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
      push_cast
      ring
    rw [h4]
    ring
  · rw [show condEntropyXQ pLeakAlign = 0 from by
      unfold condEntropyXQ
      rw [margXQ_pLeakAlign, margQ_pLeakAlign, entropy_diagFin2, entropy_half_fin2]
      ring]
    exact fanoBound_zero_error 0 2

end E3Witness

end ReconInformationGap
