import Mathlib

/-! # 白化跨模态谱目标：证书、零集与塌缩退化

对应 `math/dev.md` §2.2.93（C341 候选）。本文件在**已白化坐标**下形式化
代数核心，不形式化 \(\Sigma^{-1/2}\) 的存在性与谱上界（见边界）。

设配对特征已白化：\(\Sigma_{xx}=I\)、\(\Sigma_{yy}=I\)，跨协方差
\(T=\Sigma_{xy}\)（\(n\times n\) 实矩阵）。三个量：

* 白化后残差（"证书"）：\(R=I-T^{\top}T\)；
* 目标：\(J(T)=\operatorname{tr}(T^{\top}T)=\|T\|_F^2\)；
* 塌缩点：\(T=0\)。

结论：

1. **W1 残差为零 ⟺ 谱为一**：`1 - TᵀT = 0 ↔ TᵀT = 1`。
   即"所有线性文本坐标都可被图像侧无残差预测"与"白化跨协方差是等距"同一件事。
2. **W2 等距时目标取满值**：若 `TᵀT = 1`，则 `tr(TᵀT) = card n`，即
   \(J(T)=n\)。因此 \(J\) 把"完美线性可预测"和"塌缩"分开。
3. **W3 塌缩是目标的最差点**：标量（单典范方向）情形下，\(|t|\le 1\) 时
   \(t^2\le 1\)，且 \(J(t)=t^2\) 在 \(t=0\) 取最小、在 \(|t|=1\) 取最大，
   残差 \(1-t^2\) 在 \(|t|=1\) 为 0、在 \(t=0\) 为 1。
   这正是 C323/C324 的残差/重构目标所缺的反塌缩性质：那类目标在 \(t=0\)
   处同样"残差最小"（两边一起塌缩），而 \(J\) 在 \(t=0\) 处最差。

边界：本文件只做已白化坐标下的矩阵恒等与标量单调性。
**不形式化**：\(\Sigma_{xx}\succ0\) 的白化矩阵 \( \Sigma_{xx}^{-1/2}\) 的存在性、
联合协方差半正定所给出的谱上界 \(\sigma_i(T)\le1\)（W3 里作为假设 \(|t|\le1\) 出现）、
以及"最大化 \(J\) 的梯度下降会让证书变好"这类优化命题。
-/

namespace WhitenedCrossSpectrum

open Matrix

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- W1：白化后残差为零，等价于白化跨协方差是等距（`TᵀT = 1`）。 -/
theorem residual_eq_zero_iff (T : Matrix n n ℝ) :
    (1 - Tᵀ * T = 0) ↔ Tᵀ * T = 1 := by
  constructor
  · intro h
    have := sub_eq_zero.mp h
    exact this.symm
  · intro h
    exact sub_eq_zero.mpr h.symm

/-- W2：等距时 `tr(TᵀT)` 取满值 `card n`，即目标 `J(T) = n`。 -/
theorem trace_cross_energy_of_orthogonal (T : Matrix n n ℝ) (h : Tᵀ * T = 1) :
    (Tᵀ * T).trace = (Fintype.card n : ℝ) := by
  rw [h]
  simp [Matrix.trace_one]

/-- W3（标量/单典范方向）：`|t| ≤ 1` 时目标 `t²` 的最大值在 `|t| = 1`、
最小值在 `t = 0`；残差 `1 - t²` 与之相反。 -/
theorem scalar_objective_and_residual (t : ℝ) (h : |t| ≤ 1) :
    t ^ 2 ≤ 1 ∧ 0 ≤ 1 - t ^ 2 ∧ (1 - t ^ 2 = 0 ↔ |t| = 1) := by
  have habs2 : |t| ^ 2 ≤ (1 : ℝ) ^ 2 :=
    pow_le_pow_left₀ (abs_nonneg t) h 2
  have hsq : t ^ 2 ≤ 1 := by simpa [sq_abs] using habs2
  refine ⟨hsq, by linarith, ?_⟩
  constructor
  · intro h0
    have h1 : t ^ 2 = 1 := by linarith
    have h2 : |t| ^ 2 = (1 : ℝ) ^ 2 := by simpa [sq_abs] using h1
    have h3 : (|t| - 1) * (|t| + 1) = 0 := by nlinarith
    have h4 : (|t| + 1) ≠ 0 := by
      intro hzero
      nlinarith [abs_nonneg t]
    have h5 : |t| - 1 = 0 := by
      rcases mul_eq_zero.mp h3 with h6 | h6
      · exact h6
      · exact absurd h6 h4
    linarith
  · intro h1
    have h2 : |t| ^ 2 = (1 : ℝ) ^ 2 := by rw [h1]
    have h3 : t ^ 2 = 1 := by simpa [sq_abs] using h2
    linarith

/-- W3 补充：`t = 0`（塌缩）处目标 `t²` 最小、残差取最大值 1。 -/
theorem scalar_collapse_is_worst (t : ℝ) :
    (0 : ℝ) ^ 2 ≤ t ^ 2 ∧ (1 : ℝ) - 0 ^ 2 = 1 := by
  refine ⟨by nlinarith [sq_nonneg t], by norm_num⟩

/-- N1：两模态同时压成同一非零向量时，余弦对齐度取满值 1。

这是"对齐损失可被塌缩满足"的核心：目标 \(1-\cos(\phi(z_I),\psi(z_T))\) 在
\(\phi(z_I)=\psi(z_T)=c\) 处达到全局最小 0，与样本无关。 -/
theorem collapse_achieves_unit_alignment {n : ℕ} (c : EuclideanSpace ℝ (Fin n))
    (hc : c ≠ 0) :
    inner ℝ c c / (‖c‖ * ‖c‖) = 1 := by
  have hnorm : ‖c‖ ≠ 0 := norm_ne_zero_iff.mpr hc
  rw [real_inner_self_eq_norm_sq c]
  field_simp

/-- N2（1-D 形式）：共享方差 \(v_s\)、私有 nuisance 方差 \(v_u\) 时，最优线性
系数 \(v_s/(v_s+v_u)<1\)，即信号被 nuisance 按方差比例压缩。 -/
theorem shared_coefficient_lt_one {vs vu : ℝ} (hvs : 0 < vs) (hvu : 0 < vu) :
    vs / (vs + vu) < 1 := by
  rw [div_lt_one (by linarith)]
  linarith

/-- N2（1-D 形式）：nuisance 方差越大，共享方向的系数越小（单调不增）。 -/
theorem shared_coefficient_antitone {vs vu1 vu2 : ℝ} (hvs : 0 < vs)
    (h1 : 0 < vu1) (hle : vu1 ≤ vu2) :
    vs / (vs + vu2) ≤ vs / (vs + vu1) := by
  have h2 : 0 < vs + vu1 := by linarith
  have h3 : 0 < vs + vu2 := by linarith
  field_simp
  nlinarith

end WhitenedCrossSpectrum
