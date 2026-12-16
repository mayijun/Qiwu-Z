import Mathlib

/-!
# §2.2.166 Gram 记忆的陈旧偏差：损失误差被行漂移线性控制（Lean M1–M3）

对应 `math/dev.md` §2.2.166，服务于 `model/relational_metric.py` 的 FIFO 队列
（§2.2.159 / §2.2.164）。

**问题。** 队列里存的是**观察时刻**的 detach 行 \(\tilde z_i\)，而教师行 \(t_i\) 固定。
如果权重在队列存活期间漂移，\(\tilde z_i\) 与"当前权重会重算出来的" \(z_i\) 就不再一致，
于是 Gram 匹配的目标其实是"当前行 vs 一批旧空间的行"。本节给出一个**粗糙但可证**的
控制：损失偏差被行漂移线性界住。

**结论。**
- **M1** `inner_drift_bound`：对单位范数行，两个内积之差被两侧行漂移之和界住：
  \(|\langle\tilde x,\tilde y\rangle-\langle x,y\rangle|\le\|\tilde x-x\|+\|\tilde y-y\|\)。
- **M2** `sq_drift_bound`：若 \(|g|,|\tilde g|,|t|\le1\)，则
  \(|(\tilde g-t)^2-(g-t)^2|\le4|\tilde g-g|\)。
- **M3** `compose_drift_bound`：合起来，单条 Gram 项的损失偏差
  \(\le 8\max(\|\tilde x-x\|,\|\tilde y-y\|)\)。
  对"均值型"总损失，因 \(|\mathrm{mean}\,f|\le\max|f|\)，同一界对总体损失成立
  （本文件不形式化有限均值的这一步，见边界 (a)）。

**边界（本文件不证）。**
(a) 均值/求和的严格传递只做口头说明：`|∑ c_k f_k| ≤ ∑ |c_k| max|f|`，本文件只证逐项界；
(b) 常数 8 是**未优化的粗界**（单位范数 + 三角不等式），真实偏差通常更小；
(c) 不证"漂移 = 多少"：漂移由训练动力学决定（实测 final tap 跨 100 步 −93%，§3.24），
    本节只说"漂移如何进入损失"；
(d) 不证 momentum 队列一定更好：EMA 只把漂移换成滞后偏差 \(O(1/(1-m))\) 步的漂移，
    这是设计选择的经验问题。
-/

namespace LeanMath.GramMemoryStaleness

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **M1**：单位范数行的内积漂移被两侧行漂移之和界住。

证明：\(\langle\tilde x,\tilde y\rangle-\langle x,y\rangle
=\langle\tilde x,\tilde y-y\rangle+\langle\tilde x-x,y\rangle\)，
再用 Cauchy–Schwarz 与 \(\|\tilde x\|=\|y\|=1\)。 -/
theorem inner_drift_bound (x xt y yt : E)
    (hx : ‖xt‖ = 1) (hy : ‖y‖ = 1) :
    |⟪xt, yt⟫_ℝ - ⟪x, y⟫_ℝ| ≤ ‖xt - x‖ + ‖yt - y‖ := by
  have hsplit : ⟪xt, yt⟫_ℝ - ⟪x, y⟫_ℝ = ⟪xt, yt - y⟫_ℝ + ⟪xt - x, y⟫_ℝ := by
    rw [inner_sub_right, inner_sub_left]; ring
  rw [hsplit]
  have h1 : |⟪xt, yt - y⟫_ℝ| ≤ ‖yt - y‖ := by
    have := abs_real_inner_le_norm xt (yt - y)
    rwa [hx, one_mul] at this
  have h2 : |⟪xt - x, y⟫_ℝ| ≤ ‖xt - x‖ := by
    have := abs_real_inner_le_norm (xt - x) y
    rwa [hy, mul_one] at this
  calc |⟪xt, yt - y⟫_ℝ + ⟪xt - x, y⟫_ℝ|
      ≤ |⟪xt, yt - y⟫_ℝ| + |⟪xt - x, y⟫_ℝ| := abs_add_le _ _
    _ ≤ ‖yt - y‖ + ‖xt - x‖ := by linarith
    _ = ‖xt - x‖ + ‖yt - y‖ := by ring

/-- **M2**：两项都在 `[-1,1]` 内时，平方差被一次差界住（常数 4）。 -/
theorem sq_drift_bound (g gt t : ℝ)
    (hg : |g| ≤ 1) (hgt : |gt| ≤ 1) (ht : |t| ≤ 1) :
    |(gt - t) ^ 2 - (g - t) ^ 2| ≤ 4 * |gt - g| := by
  have hfac : (gt - t) ^ 2 - (g - t) ^ 2 = (gt - g) * (gt + g - 2 * t) := by ring
  rw [hfac, abs_mul]
  have hbound : |gt + g - 2 * t| ≤ 4 := by
    have h3 : gt + g - 2 * t = (gt + g) + (-(2 * t)) := by ring
    rw [h3]
    calc |(gt + g) + (-(2 * t))| ≤ |gt + g| + |-(2 * t)| := abs_add_le _ _
      _ = |gt + g| + |2 * t| := by rw [abs_neg]
      _ ≤ (|gt| + |g|) + 2 * |t| := by
            have h4 : |gt + g| ≤ |gt| + |g| := abs_add_le _ _
            have h5 : |(2 : ℝ) * t| = 2 * |t| := by rw [abs_mul]; norm_num
            linarith
      _ ≤ 4 := by linarith
  calc |gt - g| * |gt + g - 2 * t| ≤ |gt - g| * 4 := by
        exact mul_le_mul_of_nonneg_left hbound (abs_nonneg _)
    _ = 4 * |gt - g| := by ring

/-- **M3**：合成界——单条 Gram 项的损失偏差 ≤ 8 × 两侧行漂移的较大者。 -/
theorem compose_drift_bound (x xt y yt : E) (t : ℝ)
    (hx : ‖xt‖ = 1) (hy : ‖y‖ = 1)
    (hgt : |⟪xt, yt⟫_ℝ| ≤ 1) (hg : |⟪x, y⟫_ℝ| ≤ 1) (ht : |t| ≤ 1) :
    |(⟪xt, yt⟫_ℝ - t) ^ 2 - (⟪x, y⟫_ℝ - t) ^ 2|
      ≤ 8 * max ‖xt - x‖ ‖yt - y‖ := by
  set d := max ‖xt - x‖ ‖yt - y‖ with hd
  have hdx : ‖xt - x‖ ≤ d := le_max_left _ _
  have hdy : ‖yt - y‖ ≤ d := le_max_right _ _
  have hgdiff : |⟪xt, yt⟫_ℝ - ⟪x, y⟫_ℝ| ≤ 2 * d := by
    have := inner_drift_bound x xt y yt hx hy
    linarith
  have h2 := sq_drift_bound ⟪x, y⟫_ℝ ⟪xt, yt⟫_ℝ t hg hgt ht
  have h2' : |(⟪xt, yt⟫_ℝ - t) ^ 2 - (⟪x, y⟫_ℝ - t) ^ 2|
      ≤ 4 * |⟪xt, yt⟫_ℝ - ⟪x, y⟫_ℝ| := h2
  linarith

end LeanMath.GramMemoryStaleness
