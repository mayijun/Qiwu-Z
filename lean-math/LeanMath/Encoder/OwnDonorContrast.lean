import Mathlib

/-! # own−donor 对比：先验与归一化项的精确抵消

对应 `math/dev.md` §2.2.129。同一前缀、同一被 mask 位置，在 own 源与 donor 源下得到
logits `z_o`、`z_d`；`w` 为真词，`w'` 为同类负词。定义

  `Δ = [CE(w'|o) − CE(w'|d)] − [CE(w|o) − CE(w|d)]`

三条一阶事实：

1. O1：`Δ = (z_d w' − z_o w') − (z_d w − z_o w)`——每个 CE 展开为 `LSE − z_w`，
   两个源的 `LSE` 各自在 `w` 与 `w'` 的差里相消，**文本先验与 softmax 归一化项被精确消掉**，
   不是数值扣除，也不需要 zero-attention 基线；
2. O2：给所有词加与源无关的偏置 `b`，`Δ` 不变；
3. O3/O4：两源相同 ⇒ `Δ = 0`；logits 整体乘 `c > 0` ⇒ `Δ` 乘 `c`（符号与温度无关）。

这些是实数恒等式与消去律，**不**证明优化可达：p0h 实测 `own−donor ≈ −2e-5`（CI 跨 0）
说明初始坐标差本身为零，能否训出来仍要看梯度路径与数据。
-/

namespace OwnDonorContrast

noncomputable section

/-- 交叉熵：`log (∑ exp z_i) − z_y`。 -/
def ce {n : ℕ} (z : Fin n → ℝ) (y : Fin n) : ℝ :=
  Real.log (∑ i, Real.exp (z i)) - z y

/-- own−donor 的差分对比：`[CE(w'|o) − CE(w'|d)] − [CE(w|o) − CE(w|d)]`。 -/
def delta {n : ℕ} (zo zd : Fin n → ℝ) (w w' : Fin n) : ℝ :=
  (ce zo w' - ce zd w') - (ce zo w - ce zd w)

/-- O1：`Δ` 只等于两个词坐标上的源效应之差。 -/
theorem contrast_eq_logit_diff {n : ℕ} (zo zd : Fin n → ℝ) (w w' : Fin n) :
    delta zo zd w w' = (zd w' - zo w') - (zd w - zo w) := by
  unfold delta ce
  ring

/-- O2：源无关的加性先验 `b` 不改变 `Δ`。 -/
theorem contrast_add_prior {n : ℕ} (zo zd b : Fin n → ℝ) (w w' : Fin n) :
    delta (fun i => zo i + b i) (fun i => zd i + b i) w w' = delta zo zd w w' := by
  rw [contrast_eq_logit_diff, contrast_eq_logit_diff]
  ring

/-- O3：两源 logits 相同 ⇒ 差分为零。 -/
theorem contrast_zero_of_eq {n : ℕ} (zo : Fin n → ℝ) (w w' : Fin n) :
    delta zo zo w w' = 0 := by
  rw [contrast_eq_logit_diff]
  ring

/-- O4：logits 整体缩放 `c` ⇒ `Δ` 缩放 `c`（温度只改幅度、不改符号）。 -/
theorem contrast_scale {n : ℕ} (zo zd : Fin n → ℝ) (w w' : Fin n) (c : ℝ) :
    delta (fun i => c * zo i) (fun i => c * zd i) w w' = c * delta zo zd w w' := by
  rw [contrast_eq_logit_diff, contrast_eq_logit_diff]
  ring

/-- O5：`Δ` 等于两个 zero-attention 差分之差（§2.2.129 式 129.3）。
`δ_s = CE(w'|s) − CE(w|s) − g_prior`，其中 `g_prior` 是参考源 `s0` 的 gap。
直接展开 `ce` 即可：`LSE` 项在 gap 内相消，无需引用另一模块的定义。 -/
theorem delta_eq_delta_sub {n : ℕ} (zo zd z0 : Fin n → ℝ) (w w' : Fin n) :
    delta zo zd w w'
      = (ce zo w' - ce zo w - (ce z0 w' - ce z0 w))
        - (ce zd w' - ce zd w - (ce z0 w' - ce z0 w)) := by
  unfold delta ce
  ring

/-- O6（正/负控制的充分条件）：若 donor 在真词坐标上相对 own 的抬升大于负词坐标，
则 `Δ < 0`；反过来若负词坐标的源效应更大则 `Δ > 0`。 -/
theorem contrast_pos_of_neg_effect_lt {n : ℕ} (zo zd : Fin n → ℝ) (w w' : Fin n)
    (h : zd w' - zo w' > zd w - zo w) : 0 < delta zo zd w w' := by
  rw [contrast_eq_logit_diff]
  linarith

/-- O7（共模对词比不可见）：两个候选坐标同时抬升 `c`，`p(w')/p(w)` 不变。
因此任何只要求"源让该位置更好解码"的目标都可以被共模满足，却无法区分 w 与 w'；
只有依赖 `z_w' − z_w` 的项才承载词汇特异性。 -/
theorem ratio_indep_of_common {n : ℕ} (z : Fin n → ℝ) (w v : Fin n) (c : ℝ) :
    (Real.exp (z v + c) / Real.exp (z w + c)) = (Real.exp (z v) / Real.exp (z w)) := by
  rw [Real.exp_add, Real.exp_add]
  field_simp

/-- O8（共模/差分分解）：记 `c=(e_w+e_w')/2`、`d=(e_w'−e_w)/2`，
则 `g = e_w' − e_w = 2d`，与共模 `c` 无关。 -/
theorem gap_eq_two_mul_diff (ew ev : ℝ) :
    ev - ew = 2 * ((ev - ew) / 2) := by
  ring

end

end OwnDonorContrast
