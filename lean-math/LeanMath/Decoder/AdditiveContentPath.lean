import Mathlib

/-!
DEV §2.2.144：加性内容路径的幅度上界与门槛。

具体对象是仓库已有的 `model/source_word_readout.py`（DEV §2.2.95，opt-in 默认 0）：

    u_k = τ · logsumexp_{j∈有效源} cos(P s_j, w_k) / τ
    logits'_k = logits_k + β · u_k

其中 P 恒等初始化、w_k 为文本 head 的候选行、cos 已归一化。

A1 `additiveFlip_iff`：给候选 logit 加 β·r 后，翻转 ⇔ β(r_a−r_b) > ℓ_b−ℓ_a。
A2 `additive_constant_no_flip`：r 在两候选上相同 ⇒ 加性项是共模，排序不变
   （即 softmax 前加常数不改变任何概率）。
A3 `additive_required_beta`：所需增益 β > (ℓ_b−ℓ_a)/(r_a−r_b)。
A4 `readout_term_bound`：|r| ≤ 1 ⇒ |β r| ≤ |β|。
A5 `differential_bound`：两候选的加性差分 ≤ 2|β| ⇒ **β 单独就给出可达上限**，
   与该读出的温度 τ 无关（τ 只改锐度，不改值域）。
A6 `beta_floor`：要跨过间隔 g，必须 2|β| > g，即 |β| > g/2。

边界：只刻画加性项的实数幅度与排序条件，不含 τ 下的 logsumexp 平滑推导、不含
MLP head、不含 softmax 的 CE 幅度与梯度消失（后者只在 §2.2.144 正文说明，未形式化），
也不证明训练会学到满足门槛的 β 或 P。
-/

namespace AdditiveContentPath

/-- A1：加性项的翻转条件。 -/
theorem additiveFlip_iff (l_a l_b r_a r_b β : ℝ) :
    l_a + β * r_a > l_b + β * r_b ↔ β * (r_a - r_b) > l_b - l_a := by
  constructor <;> intro h <;> linarith

/-- A2：两候选的读出一致时，加性项是共模，排序不变。 -/
theorem additive_constant_no_flip (l_a l_b β c : ℝ) :
    (l_a + β * c > l_b + β * c) ↔ (l_a > l_b) := by
  constructor <;> intro h <;> linarith

/-- A3：所需增益由「先验间隔 / 读出差分」给出。 -/
theorem additive_required_beta (l_a l_b r_a r_b β : ℝ) (hΔ : 0 < r_a - r_b) :
    l_a + β * (r_a - r_b) > l_b ↔ β > (l_b - l_a) / (r_a - r_b) := by
  constructor
  · intro h
    have h1 : l_b - l_a < β * (r_a - r_b) := by linarith
    exact (div_lt_iff₀ hΔ).mpr h1
  · intro h
    have h1 : l_b - l_a < β * (r_a - r_b) := (div_lt_iff₀ hΔ).mp h
    linarith

/-- A4：读出项的值域由 cos 归一化给出：|r| ≤ 1 ⇒ |β r| ≤ |β|。 -/
theorem readout_term_bound (β r : ℝ) (hr : |r| ≤ 1) : |β * r| ≤ |β| := by
  rw [abs_mul]
  simpa using mul_le_mul_of_nonneg_left hr (abs_nonneg β)

/-- A5：两候选的加性差分上界为 2|β|（与 τ 无关）。 -/
theorem differential_bound (β r_a r_b : ℝ) (ha : |r_a| ≤ 1) (hb : |r_b| ≤ 1) :
    |β * r_a - β * r_b| ≤ 2 * |β| := by
  have h : β * r_a - β * r_b = β * (r_a - r_b) := by ring
  rw [h, abs_mul]
  have hd : |r_a - r_b| ≤ 2 := by
    rw [abs_sub_le_iff]
    constructor <;> linarith [le_of_abs_le ha, neg_le_of_abs_le ha,
                              le_of_abs_le hb, neg_le_of_abs_le hb]
  nlinarith [abs_nonneg β]

/-- A6：间隔为 g 时，若 2|β| ≤ g，则加性路径不可能翻转排序。 -/
theorem cannot_flip_below_two_beta (l_a l_b r_a r_b β g : ℝ)
    (hgap : l_b - l_a = g) (ha : |r_a| ≤ 1) (hb : |r_b| ≤ 1) (hβ : 2 * |β| ≤ g) :
    ¬ (l_a + β * r_a > l_b + β * r_b) := by
  intro h
  have hdiff : |β * r_a - β * r_b| ≤ 2 * |β| := differential_bound β r_a r_b ha hb
  have hx : β * r_a - β * r_b > g := by linarith
  have hle : β * r_a - β * r_b ≤ |β * r_a - β * r_b| := le_abs_self _
  linarith

end AdditiveContentPath
