import Mathlib

/-!
DEV §2.2.119.4(10m)：锚余弦的「稀释」分解——正交补投影为什么保不住锚读数。

设 $x=x_A+x_\perp$，其中 $x_A$ 是 $x$ 在冻结锚行空间上的分量、$x_\perp$ 与之正交
（故对锚行 $a$ 有 $\langle x_\perp,a\rangle=0$）。则

$$\cos(x,a)=\frac{\langle x_A,a\rangle}{\|x\|\,\|a\|}
=\cos(x_A,a)\cdot\frac{\|x_A\|}{\|x\|}.$$

即锚余弦**精确等于**（锚内分量自身的余弦）×（锚能量占比的平方根）。因此：

- 只要正交补分量范数增大，即使 $x_A$ 逐位不变，$\cos(x,a)$ 也严格下降；
- 「梯度与锚行正交」只保证 $\langle \dot x,a\rangle=0$，**不**保证 $\cos(x,a)$ 不变，
  因为分母 $\|x\|$ 由补空间范数决定。

这正是 `AnchorComplementCone.anchor_complement_stationary` 的**表述边界**：那条命题
只对单独一项、单步、且补空间范数不变的更新成立；多损失训练里补空间范数并不受控。
-/

namespace AnchorCosineDilution

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 分解式：$\cos(x,a)=\cos(x_A,a)\cdot\|x_A\|/\|x\|$（$x=x_A+x_\perp$、$x_\perp\perp a$、$x_\perp\perp x_A$）。 -/
theorem cos_eq_cos_anchor_mul_share
    {x xA xP a : E} (hdec : x = xA + xP)
    (hPa : inner ℝ xP a = 0) (_hPA : inner ℝ xP xA = 0)
    (hxA : xA ≠ 0) (hx : x ≠ 0) (ha : a ≠ 0) :
    inner ℝ x a / (‖x‖ * ‖a‖)
      = (inner ℝ xA a / (‖xA‖ * ‖a‖)) * (‖xA‖ / ‖x‖) := by
  have hinner : inner ℝ x a = inner ℝ xA a := by
    rw [hdec, inner_add_left, hPa, add_zero]
  rw [hinner]
  field_simp [norm_ne_zero_iff.mpr hxA, norm_ne_zero_iff.mpr hx, norm_ne_zero_iff.mpr ha]

/-- 同一锚内分量、补空间范数更大 ⇒ 锚余弦更小（正读数的严格单调性）。 -/
theorem cos_lt_of_norm_lt
    {x1 x2 xA a : E} (h1 : x1 = xA + (x1 - xA)) (h2 : x2 = xA + (x2 - xA))
    (hpa1 : inner ℝ (x1 - xA) a = 0) (hpa2 : inner ℝ (x2 - xA) a = 0)
    (hpos : 0 < inner ℝ xA a) (hn1 : 0 < ‖x1‖) (hn2 : 0 < ‖x2‖)
    (ha : 0 < ‖a‖) (hlt : ‖x1‖ < ‖x2‖) :
    inner ℝ x2 a / (‖x2‖ * ‖a‖) < inner ℝ x1 a / (‖x1‖ * ‖a‖) := by
  have hi1 : inner ℝ x1 a = inner ℝ xA a := by
    rw [h1, inner_add_left, hpa1, add_zero]
  have hi2 : inner ℝ x2 a = inner ℝ xA a := by
    rw [h2, inner_add_left, hpa2, add_zero]
  rw [hi1, hi2]
  have hden1 : 0 < ‖x1‖ * ‖a‖ := mul_pos hn1 ha
  have hden2 : 0 < ‖x2‖ * ‖a‖ := mul_pos hn2 ha
  have hden_lt : ‖x1‖ * ‖a‖ < ‖x2‖ * ‖a‖ := by nlinarith [hlt, ha]
  have hinv : (‖x2‖ * ‖a‖)⁻¹ < (‖x1‖ * ‖a‖)⁻¹ :=
    (inv_lt_inv₀ hden2 hden1).mpr hden_lt
  have hmul := mul_lt_mul_of_pos_left hinv hpos
  simpa [div_eq_mul_inv] using hmul

end AnchorCosineDilution
