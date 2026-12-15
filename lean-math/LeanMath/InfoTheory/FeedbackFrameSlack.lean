import Mathlib

/-!
DEV §2.2.124.3 / v95：闭环门在"帧有误差"时的收缩裕度。

v27 的门判据 `η·b < (1-c)·E` 里，`c` 是闭环收缩因子。若实际使用的帧是
$\hat R$、真实帧是 $R$，真实收缩因子满足
$$\lVert (1-\eta)I+\eta R\rVert \le \lVert (1-\eta)I+\eta\hat R\rVert+\eta\lVert R-\hat R\rVert,$$
即**证书给出的帧误差上界 $\varepsilon$ 会直接消耗收缩裕度**：
$c_{\rm true}\le c_{\rm hat}+\eta\varepsilon\|A\|$（把 $A$ 吸收进算子范数即 $a=1$）。

本文件证三条标准不等式，供 `feedback_gate` 的 `frame_error_bound` 使用：

* `norm_sub_le`：$\big|\lVert x\rVert-\lVert y\rVert\big|\le\lVert x-y\rVert$；
* `perturb_le`：$\lVert M+\eta\Delta\rVert\le\lVert M\rVert+\eta\lVert\Delta\rVert$（$\eta\ge0$）；
* `contraction_bound`：$\lVert M\rVert\le c$ 且 $\lVert\Delta\rVert\le\eta\varepsilon a$ ⇒
  $\lVert M+\Delta\rVert\le c+\eta\varepsilon a$。

边界：只给范数界，不证 $c$ 的估计、$\varepsilon$ 的统计置信或门控的最优性。
-/

namespace FeedbackFrameSlack

variable {E : Type*} [NormedAddCommGroup E]

/-- 范数差的绝对值不超过差的范数。 -/
theorem norm_sub_le (x y : E) : |‖x‖ - ‖y‖| ≤ ‖x - y‖ :=
  abs_norm_sub_norm_le x y

/-- 收缩裕度被帧误差消耗：$\lVert M+\Delta\rVert\le c+\eta\varepsilon a$。 -/
theorem contraction_bound (M Δ : E) {η ε a c : ℝ} (_hη : 0 ≤ η)
    (hΔ : ‖Δ‖ ≤ η * ε * a) (hM : ‖M‖ ≤ c) :
    ‖M + Δ‖ ≤ c + η * ε * a := by
  calc ‖M + Δ‖ ≤ ‖M‖ + ‖Δ‖ := norm_add_le _ _
    _ ≤ c + η * ε * a := add_le_add hM hΔ

section
variable [NormedSpace ℝ E]

/-- 加扰动后的范数界：$\lVert M+\eta\Delta\rVert\le\lVert M\rVert+\eta\lVert\Delta\rVert$。 -/
theorem perturb_le (M Δ : E) {η : ℝ} (hη : 0 ≤ η) :
    ‖M + η • Δ‖ ≤ ‖M‖ + η * ‖Δ‖ := by
  calc ‖M + η • Δ‖ ≤ ‖M‖ + ‖η • Δ‖ := norm_add_le _ _
    _ = ‖M‖ + η * ‖Δ‖ := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hη]

end
end FeedbackFrameSlack
