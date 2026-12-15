import Mathlib

set_option maxHeartbeats 400000

/-! # 单边余弦 margin 池化项：为什么它不会奖励「所有码塌成一点」

**机制定位。** C404 §52 的实测把缺口定位到**绝对跨模态一致度**：同一份 Z 上
学生两侧的匹配余弦只有 **.087**，而同一 W 子空间内教师两侧是 **.318**（投影只损失 3%）。
原因是现有池化项 `nce(τ=.1, K=256)` 只约束**排序**，对绝对余弦没有任何要求，
所以「排序一路上升、绝对一致度停住」可以同时成立。

补一个**绝对项**的直接风险是重演 C403：纯余弦/回归池化项会把文本前端磨平（§4.1 实测
`pre_pr_t_valid` .42×/.19×）。本文件要证的是：**单边 margin 形式**（只在低于 margin 时
发力）与「无界拉向目标」不同，它不会奖励全局塌缩，且每个样本的最优码就是它自己的目标。

**定义。** 对 margin `m`、码 `z`、目标 `t`（调用方保证 `‖z‖=‖t‖=1`）：
`marginLoss m z t = max 0 (m - ⟪z,t⟫) ^ 2`。

**命题。**
* A1 `marginLoss_nonneg`：损失非负。
* A2 `marginLoss_eq_zero_iff`：`marginLoss m z t = 0 ↔ m ≤ ⟪z,t⟫` —— **单边**：达到 margin 后
  梯度为零，不会像 `1-cos` 那样继续把码往目标方向推，也就没有「为了移动均值去磨平
  token 方差」的那条最省力路径（C403 的塌缩机制）。
* A3 `marginLoss_self`：`‖t‖=1` 且 `m ≤ 1` 时 `marginLoss m t t = 0`，即**每个样本的最优码
  是它自己的目标**，而不是某个公共码。
* A4 `eq_of_inner_ge_one` / `no_shared_code`：`m = 1` 时，一个单位码不可能同时满足两个
  不同的单位目标（`⟪z,t₁⟫ ≥ 1 ∧ ⟪z,t₂⟫ ≥ 1 ⇒ t₁ = t₂`）。因此**只要目标方向不重合，
  「所有码塌成一点」就不可能让该项取到 0** —— 这是「加绝对项不会引入塌缩最优」的形式化版本。

**严格边界（不得越读）。**
- A2/A4 只在**单位向量**上成立；非单位时 `m - ⟪z,t⟫` 可以被放大 norm 抬高（`z ↦ 2z` 就让内积翻倍），
  所以实现里必须显式归一化，否则该项会退化成 norm 竞赛。本文件不证实现是否会归一化。
- A4 只在 `m = 1` 时给出「不可能」；`m < 1` 时公共码集合非空（例如两目标夹角 θ 时，
  平分线方向的码可以同时满足 `m ≤ cos(θ/2)`）。也就是说 **margin 越小、允许的塌缩半径越大**，
  这是一条真实的边界，不能宣称「任何 m 下都不会塌缩」。
- 本文件不证：encoder 可达、SGD 收敛、与 NCE 相加后的驻点结构、PR/秩不下降、
  任何检索或语义收益；也不证实现中目标是否取自教师、以及教师目标是否真的方向分散。
-/

namespace AbsoluteMarginPool

open scoped InnerProductSpace

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- 单边余弦 margin 损失（调用方保证 `‖z‖ = ‖t‖ = 1`）。 -/
noncomputable def marginLoss (m : ℝ) (z t : V) : ℝ := max 0 (m - ⟪z, t⟫_ℝ) ^ 2

/-- A1：损失非负。 -/
theorem marginLoss_nonneg (m : ℝ) (z t : V) : 0 ≤ marginLoss m z t := by
  unfold marginLoss
  positivity

/-- A2：损失为零当且仅当内积已达到 margin（**单边性**）。 -/
theorem marginLoss_eq_zero_iff (m : ℝ) (z t : V) :
    marginLoss m z t = 0 ↔ m ≤ ⟪z, t⟫_ℝ := by
  unfold marginLoss
  constructor
  · intro h
    have hzero : max 0 (m - ⟪z, t⟫_ℝ) = 0 := sq_eq_zero_iff.mp h
    have hle : m - ⟪z, t⟫_ℝ ≤ 0 := by
      by_contra hc
      simp only [not_le] at hc
      have hpos : 0 < max 0 (m - ⟪z, t⟫_ℝ) := lt_max_of_lt_right hc
      linarith
    linarith
  · intro h
    have hz : max 0 (m - ⟪z, t⟫_ℝ) = 0 := max_eq_left (by linarith)
    rw [hz]
    norm_num

/-- A3：单位目标自己是全局最优码（值 0）。 -/
theorem marginLoss_self (m : ℝ) (t : V) (ht : ‖t‖ = 1) (hm : m ≤ 1) :
    marginLoss m t t = 0 := by
  rw [marginLoss_eq_zero_iff]
  have hinner : ⟪t, t⟫_ℝ = ‖t‖ ^ 2 := real_inner_self_eq_norm_sq t
  rw [hinner, ht]
  norm_num
  exact hm

/-- A4 辅助：单位向量上内积 ≥ 1 迫使相等。 -/
theorem eq_of_inner_ge_one (z t : V) (hz : ‖z‖ = 1) (ht : ‖t‖ = 1)
    (h : 1 ≤ ⟪z, t⟫_ℝ) : t = z := by
  have hle : ⟪z, t⟫_ℝ ≤ ‖z‖ * ‖t‖ := real_inner_le_norm z t
  rw [hz, ht] at hle
  norm_num at hle
  have hone : ⟪z, t⟫_ℝ = 1 := le_antisymm hle h
  have hsq : ‖t - z‖ ^ 2 = 0 := by
    rw [norm_sub_sq_real, hz, ht, real_inner_comm z t, hone]
    norm_num
  have hnorm : ‖t - z‖ = 0 := sq_eq_zero_iff.mp (by simpa using hsq)
  exact sub_eq_zero.mp (norm_eq_zero.mp hnorm)

/-- A4：`m = 1` 时一个单位码不可能同时满足两个不同的单位目标。 -/
theorem no_shared_code {z t₁ t₂ : V} (hz : ‖z‖ = 1) (h1 : ‖t₁‖ = 1) (h2 : ‖t₂‖ = 1)
    (hg1 : 1 ≤ ⟪z, t₁⟫_ℝ) (hg2 : 1 ≤ ⟪z, t₂⟫_ℝ) : t₁ = t₂ := by
  rw [eq_of_inner_ge_one z t₁ hz h1 hg1, eq_of_inner_ge_one z t₂ hz h2 hg2]

end AbsoluteMarginPool
