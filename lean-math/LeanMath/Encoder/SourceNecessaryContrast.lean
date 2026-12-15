import Mathlib

/-! # 源必要内容对比（SNC）：把 C529 的测量协议写成损失

对应 `math/dev.md` §2.2.149。C529 的只读读数：计数信息在 reader 输出处线性可读性
1.000，但 decoder 侧 own 与「不同答案 donor」的候选词 margin 差只有 `4e-4` nat，
而同位置文本先验间距为 `2.01` nat。因此缺的不是信息，是 decoder 把内容变成
候选 logits 的**增益**。

本节把 C529 的双差协议写成训练项，并形式化它的一阶性质：

* `contentContrast`：同一 query、同一候选对 `(w, w')`、两个源的 margin 差
  `Δ = M_own − M_donor`；
* `sncLoss τ ε Δ Δ_ctl`：`relu(τ − Δ) + deadzone ε Δ_ctl`，第二项是「同答案
  donor」的控制项，用来惩罚与答案无关的图像身份/新颖度响应；
* S1：源无关加性偏置（文本先验）精确相消；S2：共模（存在性）位移给出 `Δ = 0`；
  S3：完全源无关 ⇒ 损失恒为 `τ`；S4：只用「own 与其它图不同」这类身份信号时，
  总损失的最小值仍是 `τ − ε`；S5：`L = 0` 当且仅当 `Δ ≥ τ` 且控制项在 deadzone 内；
  S6：换源并交换候选词 ⇒ `Δ` 反号；S7：`Δ ≥ τ` ⇔ own 的 odds 至少是 donor 的
  `e^τ` 倍；S8：若增益 `γ` 与内容位移 `X` 的乘积小于 `τ`，则该目标不可达；
  S9：`Δ` 随 logits 尺度线性缩放，故 `τ` 必须绑定部署温度。

这些是实数恒等式、`max` 的零点刻画与指数单调性。它们**不**证明优化可达、
不证明 100 步能把 `Δ` 抬到 `τ`、也不证明泛化或语义 grounding。
-/

namespace SourceNecessaryContrast

noncomputable section

/-- 二候选 margin：`M_s = z_s w − z_s w'`（同一源、同一位置、两个候选词）。 -/
def margin {n : ℕ} (z : Fin n → ℝ) (w w' : Fin n) : ℝ := z w - z w'

/-- 源间内容对比：own 与 donor 的 margin 差。等于两个词坐标上的源效应之差。 -/
def contentContrast {n : ℕ} (zo zd : Fin n → ℝ) (w w' : Fin n) : ℝ :=
  margin zo w w' - margin zd w w'

/-- 双侧 hinge（deadzone）：`|x| ≤ ε` 时为 0，否则是超出量。 -/
def deadzone (ε x : ℝ) : ℝ := max 0 (x - ε) + max 0 (-x - ε)

/-- SNC 损失：`x = Δ`（内容对比），`y = Δ_ctl`（同答案 donor 的控制差）。 -/
def sncLoss (τ ε x y : ℝ) : ℝ := max 0 (τ - x) + deadzone ε y

/-- S1：源无关加性偏置（词频先验、模板偏置）精确相消。 -/
theorem contentContrast_add_bias {n : ℕ} (zo zd b : Fin n → ℝ) (w w' : Fin n) :
    contentContrast (fun i => zo i + b i) (fun i => zd i + b i) w w'
      = contentContrast zo zd w w' := by
  unfold contentContrast margin
  ring

/-- S2：若两个源在两个候选坐标上的效应相同（共模、只有「存在性」），则 `Δ = 0`。 -/
theorem contentContrast_zero_of_common_mode {n : ℕ} (zo zd : Fin n → ℝ) (w w' : Fin n)
    (h : zd w - zo w = zd w' - zo w') : contentContrast zo zd w w' = 0 := by
  unfold contentContrast margin
  linarith

/-- 两个源的 margin 相同时 `Δ = 0`。 -/
theorem contentContrast_self {n : ℕ} (z : Fin n → ℝ) (w w' : Fin n) :
    contentContrast z z w w' = 0 := by
  unfold contentContrast
  ring

/-- deadzone 非负。 -/
theorem deadzone_nonneg (ε x : ℝ) : 0 ≤ deadzone ε x := by
  unfold deadzone
  have h1 : (0 : ℝ) ≤ max 0 (x - ε) := le_max_left _ _
  have h2 : (0 : ℝ) ≤ max 0 (-x - ε) := le_max_left _ _
  linarith

/-- deadzone 的零点集：`|x| ≤ ε`。 -/
theorem deadzone_eq_zero_iff (ε x : ℝ) : deadzone ε x = 0 ↔ |x| ≤ ε := by
  constructor
  · intro h
    have hpos1 : (0 : ℝ) ≤ max 0 (x - ε) := le_max_left _ _
    have hpos2 : (0 : ℝ) ≤ max 0 (-x - ε) := le_max_left _ _
    have h1 : max 0 (x - ε) = 0 := by
      unfold deadzone at h
      linarith
    have h2 : max 0 (-x - ε) = 0 := by
      unfold deadzone at h
      linarith
    rw [abs_le]
    constructor
    · by_contra hc
      push Not at hc
      have hlt : (0 : ℝ) < -x - ε := by linarith
      rw [max_eq_right (le_of_lt hlt)] at h2
      linarith
    · by_contra hc
      push Not at hc
      have hlt : (0 : ℝ) < x - ε := by linarith
      rw [max_eq_right (le_of_lt hlt)] at h1
      linarith
  · intro h
    have hx : x - ε ≤ 0 := by
      have := (abs_le.mp h).2
      linarith
    have hy : -x - ε ≤ 0 := by
      have := (abs_le.mp h).1
      linarith
    unfold deadzone
    rw [max_eq_left hx, max_eq_left hy]
    ring

/-- S2（损失层）：纯共模源效应 ⇒ 内容项停在 `τ`、控制项为 0。 -/
theorem common_mode_loss_floor (τ ε Δ_ctl : ℝ) (_hε : 0 ≤ ε) (hτ : 0 ≤ τ)
    (hctl : |Δ_ctl| ≤ ε) : sncLoss τ ε 0 Δ_ctl = τ := by
  have hdz : deadzone ε Δ_ctl = 0 := (deadzone_eq_zero_iff ε Δ_ctl).mpr hctl
  unfold sncLoss
  rw [hdz, max_eq_right (by linarith : (0 : ℝ) ≤ τ - 0)]
  ring

/-- S3：decoder 完全忽略源 ⇒ 损失恒为 `τ`（源必要条件不是软偏好）。 -/
theorem source_independent_loss (τ ε : ℝ) (hτ : 0 < τ) (hε : 0 ≤ ε) :
    sncLoss τ ε 0 0 = τ := by
  have h0 : deadzone ε (0 : ℝ) = 0 := (deadzone_eq_zero_iff ε 0).mpr (by simp [hε])
  unfold sncLoss
  rw [h0, max_eq_right (by linarith : (0 : ℝ) ≤ τ - 0)]
  ring

/-- S3（推论）：源无关解的损失严格为正。 -/
theorem source_independent_loss_pos (τ ε : ℝ) (hτ : 0 < τ) (hε : 0 ≤ ε) :
    0 < sncLoss τ ε 0 0 := by
  rw [source_independent_loss τ ε hτ hε]
  exact hτ

/-- 损失非负。 -/
theorem sncLoss_nonneg (τ ε x y : ℝ) : 0 ≤ sncLoss τ ε x y := by
  unfold sncLoss
  have h1 : (0 : ℝ) ≤ max 0 (τ - x) := le_max_left _ _
  have h2 : 0 ≤ deadzone ε y := deadzone_nonneg ε y
  linarith

/-- S5：`L = 0` 当且仅当 `Δ ≥ τ` 且控制差落在 deadzone 内。 -/
theorem sncLoss_eq_zero_iff (τ ε x y : ℝ) :
    sncLoss τ ε x y = 0 ↔ (τ ≤ x ∧ |y| ≤ ε) := by
  constructor
  · intro h
    have hpos1 : (0 : ℝ) ≤ max 0 (τ - x) := le_max_left _ _
    have hpos2 : 0 ≤ deadzone ε y := deadzone_nonneg ε y
    have h1 : max 0 (τ - x) ≤ 0 := by
      unfold sncLoss at h
      linarith
    have h2 : deadzone ε y ≤ 0 := by
      unfold sncLoss at h
      linarith
    have hdz : deadzone ε y = 0 := le_antisymm h2 (deadzone_nonneg ε y)
    constructor
    · by_contra hc
      push Not at hc
      have hlt : (0 : ℝ) < τ - x := by linarith
      rw [max_eq_right (le_of_lt hlt)] at h1
      linarith
    · exact (deadzone_eq_zero_iff ε y).mp hdz
  · intro h
    have hx : τ - x ≤ 0 := by linarith
    have hdz : deadzone ε y = 0 := (deadzone_eq_zero_iff ε y).mpr h.2
    unfold sncLoss
    rw [max_eq_left hx, hdz]
    ring

/-- S4：只靠「own 与其它图不同」的身份信号（`κ`，两个控制源都没有）时，
总损失的最小值仍是 `τ − ε`：身份捷径买不到零点。 -/
theorem identity_shortcut_floor (τ ε κ : ℝ) (_hτ : 0 < τ) (hε : 0 ≤ ε) (hετ : ε ≤ τ) :
    τ - ε ≤ sncLoss τ ε κ κ := by
  unfold sncLoss deadzone
  rcases lt_or_ge κ ε with h | h
  · have h1 : max 0 (κ - ε) = 0 := max_eq_left (by linarith)
    rcases lt_or_ge κ (-ε) with h2 | h2
    · have h3 : max 0 (-κ - ε) = -κ - ε := max_eq_right (by linarith)
      have h4 : max 0 (τ - κ) = τ - κ := max_eq_right (by linarith)
      rw [h1, h3, h4]
      linarith
    · have h3 : max 0 (-κ - ε) = 0 := max_eq_left (by linarith)
      have h4 : max 0 (τ - κ) = τ - κ := max_eq_right (by linarith)
      rw [h1, h3, h4]
      linarith
  · have h1 : max 0 (κ - ε) = κ - ε := max_eq_right (by linarith)
    have h3 : max 0 (-κ - ε) = 0 := max_eq_left (by linarith)
    rcases lt_or_ge κ τ with h2 | h2
    · have h4 : max 0 (τ - κ) = τ - κ := max_eq_right (by linarith)
      rw [h1, h3, h4]
      linarith
    · have h4 : max 0 (τ - κ) = 0 := max_eq_left (by linarith)
      rw [h1, h3, h4]
      linarith

/-- S6a：只换源（own ↔ donor、候选词不变）⇒ `Δ` 反号；协议的两个方向不能同时被
同一个常数解满足。 -/
theorem contentContrast_antisymm {n : ℕ} (zo zd : Fin n → ℝ) (w w' : Fin n) :
    contentContrast zd zo w w' = -contentContrast zo zd w w' := by
  unfold contentContrast margin
  ring

/-- S6b：只交换两个候选词（`w ↔ w'`）⇒ `Δ` 反号。 -/
theorem contentContrast_swap_words {n : ℕ} (zo zd : Fin n → ℝ) (w w' : Fin n) :
    contentContrast zo zd w' w = -contentContrast zo zd w w' := by
  unfold contentContrast margin
  ring

/-- S6c：同时换源并交换候选词 ⇒ `Δ` 不变（它只是「源 × 词」交叉差分）。 -/
theorem contentContrast_double_swap {n : ℕ} (zo zd : Fin n → ℝ) (w w' : Fin n) :
    contentContrast zd zo w' w = contentContrast zo zd w w' := by
  unfold contentContrast margin
  ring

/-- S7：`Δ ≥ τ` ⇔ own 的 odds 至少是 donor 的 `e^τ` 倍（温度 1 的二候选 softmax）。 -/
theorem odds_ratio_of_contrast {n : ℕ} (zo zd : Fin n → ℝ) (w w' : Fin n) {τ : ℝ}
    (h : τ ≤ contentContrast zo zd w w') :
    Real.exp (margin zd w w') * Real.exp τ ≤ Real.exp (margin zo w w') := by
  have hle : margin zd w w' + τ ≤ margin zo w w' := by
    unfold contentContrast at h
    linarith
  calc Real.exp (margin zd w w') * Real.exp τ
      = Real.exp (margin zd w w' + τ) := by rw [Real.exp_add]
    _ ≤ Real.exp (margin zo w w') := Real.exp_le_exp.mpr hle

/-- S8：若内容位移乘以增益都不足 `τ`，该目标不可达（`X` 为内容位移，`γ` 为增益）。 -/
theorem unreachable_of_gain_small (τ γ X : ℝ) (h : γ * X < τ) :
    ¬ (τ ≤ γ * X) := by
  linarith

/-- S8（下界形式）：`Δ ≥ τ` 且 `Δ ≤ γ·X` ⇒ `γ·X ≥ τ`，故 `γ ≥ τ/X`（`X > 0`）。 -/
theorem gain_lower_bound (τ γ X : ℝ) (hX : 0 < X) (hΔ : τ ≤ γ * X) :
    τ / X ≤ γ := by
  rw [div_le_iff₀ hX]
  linarith

/-- S9：`Δ` 随 logits 尺度线性缩放 ⇒ `τ` 必须绑定部署温度。 -/
theorem contentContrast_scale {n : ℕ} (zo zd : Fin n → ℝ) (w w' : Fin n) (c : ℝ) :
    contentContrast (fun i => c * zo i) (fun i => c * zd i) w w'
      = c * contentContrast zo zd w w' := by
  unfold contentContrast margin
  ring

end

end SourceNecessaryContrast
