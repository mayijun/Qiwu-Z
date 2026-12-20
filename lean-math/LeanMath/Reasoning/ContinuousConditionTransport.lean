import Mathlib

/-!
# 连续条件参数 Z 变换：恒等、平滑、插值–外推不可辨识与条件使用判据（DEV §2.2.241）

对应 math/dev.md §2.2.241 的有限代数核心：

1. 平滑光度变换在零参数处为恒等：`logGain 0 = 1`、`warmthR 0 = 1`、`warmthB 0 = 1`；
   log gain 严格单调，warmth 在 `|w| ≤ 1` 时保持正值且有界。
2. 训练盒内插值不蕴含盒外外推：零模型与 `ramp a x = max 0 (x - a)` 在任意有限训练集
   `S ⊆ (-∞, a]` 上完全一致，但在 `a + 1` 处不同（连续分段线性 witness）。
3. 条件交换 MSE 差恒等式：`sqErr p' t - sqErr p t = (p'-p)^2 + 2(p'-p)(p-t)`；
   非零差值只证明条件改变了输出，不证明条件预测更接近目标。
4. 端点改进判据：`sqErr p t ≤ sqErr z1 t ↔ (p-z1)^2 ≤ 2(p-z1)(t-z1)`。
5. 可见 + masked 加权 `L_λ = L_vis + λ L_mask` 的线性、凸组合与单调性。
6. B=1 小批量边界：单样本均值等于自身、批内中心化为零；梯度累积是 microbatch 平均。

边界：只证明标量/有限样本的代数与一个 1D 外推 witness；不证明高维 MLP 的泛化界、
真实编码器 Z 的几何、连续条件在真实数据上的外推误差、PSCO/Flow 的收敛、条件语义
接地、训练收益或默认配置。
-/

namespace ContinuousConditionTransport

/-! ## 1. 平滑光度变换与零参数恒等 -/

/-- log brightness gain：`exp c0`。 -/
noncomputable def logGain (c0 : ℝ) : ℝ := Real.exp c0

/-- warmth 对红通道的线性增益 `1 + 0.6 w`。 -/
def warmthR (c1 : ℝ) : ℝ := 1 + 0.6 * c1

/-- warmth 对蓝通道的线性增益 `1 - 0.6 w`。 -/
def warmthB (c1 : ℝ) : ℝ := 1 - 0.6 * c1

/-- 标量通道的平滑光度变换（实现中按通道分别乘 gain 与 warmth）。 -/
noncomputable def photometricScalar (c0 c1 x : ℝ) : ℝ := x * logGain c0 * warmthR c1

theorem logGain_zero : logGain 0 = 1 := by
  simp [logGain]

theorem warmthR_zero : warmthR 0 = 1 := by
  unfold warmthR
  norm_num

theorem warmthB_zero : warmthB 0 = 1 := by
  unfold warmthB
  norm_num

/-- 条件参数 `c = (0, 0)` 时变换为恒等。 -/
theorem photometricScalar_zero (x : ℝ) : photometricScalar 0 0 x = x := by
  simp [photometricScalar, logGain_zero, warmthR_zero]

theorem logGain_strictMono : StrictMono logGain :=
  fun _ _ h => Real.exp_lt_exp.mpr h

theorem logGain_monotone : Monotone logGain :=
  fun _ _ h => Real.exp_le_exp.mpr h

theorem warmthR_monotone : Monotone warmthR := by
  intro a b h
  unfold warmthR
  linarith

theorem warmthB_antitone : Antitone warmthB := by
  intro a b h
  unfold warmthB
  linarith

/-- `|w| ≤ 1` 时红通道增益保持为正。 -/
theorem warmthR_pos_of_abs_le {c1 : ℝ} (h : |c1| ≤ 1) : 0 < warmthR c1 := by
  have h1 : -1 ≤ c1 := (abs_le.mp h).1
  unfold warmthR
  linarith

/-- `|w| ≤ 1` 时蓝通道增益保持为正。 -/
theorem warmthB_pos_of_abs_le {c1 : ℝ} (h : |c1| ≤ 1) : 0 < warmthB c1 := by
  have h2 : c1 ≤ 1 := (abs_le.mp h).2
  unfold warmthB
  linarith

/-- `|w| ≤ 1` 时 warmth 增益落在 `[0.4, 1.6]`（系数 0.6 的实现边界）。 -/
theorem warmthR_range_of_abs_le {c1 : ℝ} (h : |c1| ≤ 1) :
    (0.4 : ℝ) ≤ warmthR c1 ∧ warmthR c1 ≤ 1.6 := by
  rcases abs_le.mp h with ⟨h1, h2⟩
  unfold warmthR
  constructor <;> linarith

/-! ## 2. 训练盒内插值 vs 盒外外推 -/

/-- 在训练盒 `(-∞, a]` 内为零、盒外线性抬升的连续模型。 -/
def ramp (a x : ℝ) : ℝ := max 0 (x - a)

/-- 恒为零的对照模型。 -/
def zeroModel (_ : ℝ) : ℝ := 0

theorem ramp_eq_zero_of_le (a x : ℝ) (hx : x ≤ a) : ramp a x = 0 := by
  unfold ramp
  rw [max_eq_left_iff.mpr (by linarith : x - a ≤ 0)]

theorem ramp_at_a_add_one (a : ℝ) : ramp a (a + 1) = 1 := by
  unfold ramp
  rw [max_eq_right_iff.mpr (by linarith : (0 : ℝ) ≤ a + 1 - a)]
  norm_num

theorem ramp_continuous (a : ℝ) : Continuous (ramp a) := by
  unfold ramp
  exact continuous_const.max (continuous_id.sub continuous_const)

/-- 任意有限训练集 `S ⊆ (-∞, a]` 上两个模型完全一致，但在盒外 `a + 1` 处不同：
    训练盒内插值误差不能决定盒外外推行为。 -/
theorem finite_training_set_underdetermines_extrapolation (a : ℝ) (S : Finset ℝ)
    (hS : ∀ x ∈ S, x ≤ a) :
    (∀ x ∈ S, zeroModel x = ramp a x) ∧ zeroModel (a + 1) ≠ ramp a (a + 1) := by
  constructor
  · intro x hx
    unfold zeroModel
    rw [ramp_eq_zero_of_le a x (hS x hx)]
  · unfold zeroModel
    rw [ramp_at_a_add_one a]
    norm_num

/-! ## 3. 条件交换差与端点改进 -/

/-- 标量平方端点误差。 -/
def sqErr (pred target : ℝ) : ℝ := (pred - target) ^ 2

theorem sqErr_nonneg (p t : ℝ) : 0 ≤ sqErr p t := sq_nonneg _

theorem sqErr_eq_zero_iff (p t : ℝ) : sqErr p t = 0 ↔ p = t := by
  unfold sqErr
  constructor
  · intro h
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp h)
  · intro h
    simp [h]

/-- 条件交换 MSE 差的恒等式（标量版；高维为逐坐标求和）。 -/
theorem condSwapDelta_identity (p p' t : ℝ) :
    sqErr p' t - sqErr p t = (p' - p) ^ 2 + 2 * (p' - p) * (p - t) := by
  unfold sqErr
  ring

theorem condSwapDelta_eq_zero_of_same_prediction (p t : ℝ) :
    sqErr p t - sqErr p t = 0 := sub_self _

/-- 条件交换差非零 ⇒ 条件确实改变了输出；反之不成立（可能关于目标对称）。 -/
theorem condSwapDelta_ne_zero_imp_pred_ne (p p' t : ℝ)
    (h : sqErr p' t - sqErr p t ≠ 0) : p' ≠ p := by
  intro hpq
  exact h (by rw [hpq]; exact sub_self _)

/-- 端点优于恒等基线 `z1` 的等价判据。 -/
theorem endpoint_improves_iff (p z1 z2 : ℝ) :
    sqErr p z2 ≤ sqErr z1 z2 ↔ (p - z1) ^ 2 ≤ 2 * (p - z1) * (z2 - z1) := by
  have hdiff : sqErr p z2 - sqErr z1 z2 =
      (p - z1) ^ 2 - 2 * (p - z1) * (z2 - z1) := by
    unfold sqErr
    ring
  constructor
  · intro h
    linarith
  · intro h
    linarith

/-- 正的条件交换差只说明条件被使用，不保证正确条件的预测更接近目标：
    取 `t = 0, p = 2`（正确条件也错）、`p' = 3`（交换条件更错）。 -/
theorem condSwap_positive_does_not_imply_endpoint_improvement :
    ∃ p p' t : ℝ,
      0 < sqErr p' t - sqErr p t ∧ ¬ sqErr p t ≤ sqErr t t := by
  refine ⟨2, 3, 0, ?_, ?_⟩
  · unfold sqErr
    norm_num
  · unfold sqErr
    norm_num

/-! ## 4. 可见 + masked 的 λ 加权 -/

/-- 两个子集（可见 / masked）的加权损失 `L_λ = L_vis + λ L_mask`。 -/
def weightedLoss (vis masked lam : ℝ) : ℝ := vis + lam * masked

theorem weightedLoss_zero (vis masked : ℝ) : weightedLoss vis masked 0 = vis := by
  unfold weightedLoss
  ring

theorem weightedLoss_one (vis masked : ℝ) : weightedLoss vis masked 1 = vis + masked := by
  unfold weightedLoss
  ring

theorem weightedLoss_monotone {vis masked lam1 lam2 : ℝ} (hm : 0 ≤ masked)
    (h : lam1 ≤ lam2) : weightedLoss vis masked lam1 ≤ weightedLoss vis masked lam2 := by
  unfold weightedLoss
  nlinarith

/-- 对 `λ ≥ 0`，`L_λ` 是可见项与 masked 项的相对权重凸组合（总权重 `1+λ`）。 -/
theorem weightedLoss_convex (vis masked lam : ℝ) (hlam : 0 ≤ lam) :
    weightedLoss vis masked lam =
      (1 + lam) * ((1 / (1 + lam)) * vis + (lam / (1 + lam)) * masked) := by
  unfold weightedLoss
  have hpos : (1 : ℝ) + lam ≠ 0 := by linarith
  field_simp [hpos]

/-- 无 masked token 时 `λ` 不影响损失。 -/
theorem weightedLoss_no_masked (vis lam : ℝ) : weightedLoss vis 0 lam = vis := by
  unfold weightedLoss
  ring

/-! ## 5. B=1 小批量与梯度累积 -/

/-- 列表均值（用于表示 batch / microbatch 平均）。 -/
noncomputable def listMean (xs : List ℝ) : ℝ := xs.sum / xs.length

theorem listMean_singleton (x : ℝ) : listMean [x] = x := by
  simp [listMean]

/-- B=1 批内中心化退化为零：单样本减去批均值恒为 0。 -/
theorem centered_singleton_zero (x : ℝ) : x - listMean [x] = 0 := by
  simp [listMean]

theorem listMean_pair (x y : ℝ) : listMean [x, y] = (x + y) / 2 := by
  simp [listMean]

/-- `g` 个相同 microbatch 梯度的累积平均仍为该梯度。 -/
theorem listMean_replicate (n : ℕ) (hn : 0 < n) (g : ℝ) :
    listMean (List.replicate n g) = g := by
  unfold listMean
  simp [hn.ne']

end ContinuousConditionTransport
