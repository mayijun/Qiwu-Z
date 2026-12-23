import Mathlib
import LeanMath.Encoder.DecoderSourceKeyMix

/-!
# §2.2.293 CAG-SM：余弦对齐门控的源消息幅度残差

`SourceCrossAttention` 的基线残差为 `h' = h + γ • m`，其中 `γ` 为固定 gate，
`m` 为 unit-Frobenius 投影后的源注意力消息。CAG-SM 在消息与固定 gate 之间增加
逐 token 余弦对齐门 `g(a,b,c) = 2 * sigmoid(a*c+b)`：

`h' = h + γ • (g(a,b,c) • m)`。

本文件只形式化有限标量/范数边界：

1. `a=b=0` 时 `g=1`，精确退化为基线残差（identity lift）；
2. 对任意 `a,b,c`，`0 < g < 2`；标量门为正，不翻转消息方向；
3. 固定 `a,b` 时，`a>0` 使门随对齐余弦严格递增，`a<0` 严格递减，`a=0` 恒定；
4. `g'(z)=2σ(z)(1-σ(z))`，最大导数为 `1/2`，且 `|g(z)-1|≤|z|/2`；
   由 `|c|≤1` 得到参数幅度对门漂移的显式界；
5. 标量缩放的消息范数满足 `‖g•m‖=g‖m‖≤2‖m‖`；零消息仍为零；
6. 初始化时对 `a,b` 的端到端标量导数存在且给出系数 `1/2`。

不证明：训练收益、own CE/source/fixed 指标、门不塌缩、Adam 动力学、优化收敛、
bf16/eps、零向量余弦实现、B>1 或长程稳定性。
-/

namespace DecoderSourceCosGate

open scoped InnerProductSpace BigOperators

noncomputable section

/-- 逐 token 余弦对齐门 `g(a,b,c) = 2 * sigmoid(a*c+b)`。 -/
def gate (a b c : ℝ) : ℝ := 2 * Real.sigmoid (a * c + b)

/-- 有效源消息 `γ * g(a,b,c) • m`。 -/
def effectiveMessage {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (γ a b c : ℝ) (m : E) : E := (γ * gate a b c) • m

/-- 基线恒等提升：`a=b=0` 时门恰为 1，消息精确退化为 `γ • m`。 -/
theorem gate_zero_weights_eq_one (c : ℝ) : gate 0 0 c = 1 := by
  simp [gate, Real.sigmoid_zero]

theorem effective_message_at_identity {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (γ c : ℝ) (m : E) :
    effectiveMessage γ 0 0 c m = γ • m := by
  unfold effectiveMessage
  rw [gate_zero_weights_eq_one, mul_one]

/-- 门对任意实数输入严格位于 `(0,2)`。 -/
theorem gate_pos (a b c : ℝ) : 0 < gate a b c := by
  unfold gate
  have h := Real.sigmoid_pos (a * c + b)
  nlinarith

theorem gate_lt_two (a b c : ℝ) : gate a b c < 2 := by
  unfold gate
  have h := Real.sigmoid_lt_one (a * c + b)
  nlinarith

/-- 门为正时，标量缩放不翻转非零消息方向。 -/
theorem gate_smul_ne_zero {E : Type*} [NormedAddCommGroup E] [Module ℝ E]
    (a b c : ℝ) (m : E) (hm : m ≠ 0) : gate a b c • m ≠ 0 := by
  exact smul_ne_zero (ne_of_gt (gate_pos a b c)) hm

/-- 固定 `a>0` 时，门随对齐余弦严格递增。 -/
theorem gate_cos_strictMono {a b c₁ c₂ : ℝ} (ha : 0 < a) (hc : c₁ < c₂) :
    gate a b c₁ < gate a b c₂ := by
  unfold gate
  have h : a * c₁ + b < a * c₂ + b := by
    have h' : a * c₁ < a * c₂ := mul_lt_mul_of_pos_left hc ha
    linarith
  have hs := Real.sigmoid_lt h
  nlinarith

/-- 固定 `a<0` 时，门随对齐余弦严格递减。 -/
theorem gate_cos_strictAnti {a b c₁ c₂ : ℝ} (ha : a < 0) (hc : c₁ < c₂) :
    gate a b c₂ < gate a b c₁ := by
  unfold gate
  have h : a * c₂ + b < a * c₁ + b := by
    have h' : a * c₂ < a * c₁ := mul_lt_mul_of_neg_left hc ha
    linarith
  have hs := Real.sigmoid_lt h
  nlinarith

/-- `a=0` 时门与余弦无关。 -/
theorem gate_cos_const (b c₁ c₂ : ℝ) : gate 0 b c₁ = gate 0 b c₂ := by
  unfold gate
  rw [zero_mul, zero_add, zero_mul, zero_add]

/-- 以 `z=a*c+b` 为自变量的门导数：
`d/dz [2σ(z)] = 2σ(z)(1-σ(z)) = g(z)(1-g(z)/2)`。 -/
theorem gate_deriv_formula (z : ℝ) :
    HasDerivAt (fun x : ℝ => 2 * Real.sigmoid x)
      (2 * (Real.sigmoid z * (1 - Real.sigmoid z))) z := by
  have hs := Real.hasDerivAt_sigmoid z
  simpa using hs.const_mul (2 : ℝ)

theorem gate_deriv_eq_self (z : ℝ) :
    2 * (Real.sigmoid z * (1 - Real.sigmoid z)) =
      (2 * Real.sigmoid z) * (1 - (2 * Real.sigmoid z) / 2) := by
  ring

theorem gate_deriv_at_zero : 2 * (Real.sigmoid 0 * (1 - Real.sigmoid 0)) = (1 / 2 : ℝ) := by
  rw [Real.sigmoid_zero]
  norm_num

theorem gate_deriv_pos (z : ℝ) :
    0 < 2 * (Real.sigmoid z * (1 - Real.sigmoid z)) := by
  have h0 := Real.sigmoid_pos z
  have h1 := Real.sigmoid_lt_one z
  nlinarith

theorem gate_deriv_le_half (z : ℝ) :
    2 * (Real.sigmoid z * (1 - Real.sigmoid z)) ≤ (1 / 2 : ℝ) := by
  have h0 := Real.sigmoid_pos z
  have h1 := Real.sigmoid_lt_one z
  nlinarith [sq_nonneg (Real.sigmoid z - (1 / 2 : ℝ))]

/-- `gateVal z = 2σ(z) - 1` 在 `0` 处值为 0。 -/
theorem gateVal_zero : 2 * Real.sigmoid (0 : ℝ) - 1 = 0 := by
  rw [Real.sigmoid_zero]
  norm_num

/-- `gateVal` 是奇函数（由 `sigmoid(-z)=1-sigmoid(z)`）。 -/
theorem gateVal_neg (z : ℝ) :
    2 * Real.sigmoid (-z) - 1 = -(2 * Real.sigmoid z - 1) := by
  rw [Real.sigmoid_neg]
  ring

/-- `gateVal` 的导数就是 `2σ(z)(1-σ(z))`。 -/
theorem gateVal_deriv (z : ℝ) :
    deriv (fun x : ℝ => 2 * Real.sigmoid x - 1) z =
      2 * (Real.sigmoid z * (1 - Real.sigmoid z)) := by
  have h := (gate_deriv_formula z).sub_const (1 : ℝ)
  simpa using h.deriv

/-- `gateVal` 的值域在 `[-1,1]`：`|2σ(z)-1| ≤ 1`。 -/
theorem gateVal_abs_le_one (z : ℝ) : |2 * Real.sigmoid z - 1| ≤ 1 := by
  have h0 := Real.sigmoid_pos z
  have h1 := Real.sigmoid_lt_one z
  rw [abs_le]
  constructor <;> nlinarith

/-- 关键 Lipschitz 界：`|2σ(z)-1| ≤ |z| / 2`。 -/
theorem gate_abs_sub_one_le_half_abs (z : ℝ) :
    |2 * Real.sigmoid z - 1| ≤ |z| / 2 := by
  have hdiff : Differentiable ℝ (fun x : ℝ => 2 * Real.sigmoid x - 1) := by
    fun_prop
  have hderiv : ∀ x : ℝ,
      deriv (fun y : ℝ => 2 * Real.sigmoid y - 1) x ≤ (1 / 2 : ℝ) := by
    intro x
    rw [gateVal_deriv]
    exact gate_deriv_le_half x
  have hnonneg_abs : 0 ≤ |z| := abs_nonneg z
  rcases le_total 0 z with hz | hz
  · have hslope := image_sub_le_mul_sub_of_deriv_le hdiff hderiv (x := (0 : ℝ)) (y := z) hz
    have h0 : 2 * Real.sigmoid (0 : ℝ) - 1 = 0 := gateVal_zero
    have hsig : (1 / 2 : ℝ) ≤ Real.sigmoid z := by
      have := Real.sigmoid_monotone hz
      simpa [Real.sigmoid_zero] using this
    have hval_nonneg : 0 ≤ 2 * Real.sigmoid z - 1 := by nlinarith
    rw [abs_of_nonneg hval_nonneg, abs_of_nonneg hz]
    nlinarith
  · have hslope := image_sub_le_mul_sub_of_deriv_le hdiff hderiv (x := z) (y := (0 : ℝ)) hz
    have h0 : 2 * Real.sigmoid (0 : ℝ) - 1 = 0 := gateVal_zero
    have hsig : Real.sigmoid z ≤ (1 / 2 : ℝ) := by
      have := Real.sigmoid_monotone hz
      simpa [Real.sigmoid_zero] using this
    have hval_nonpos : 2 * Real.sigmoid z - 1 ≤ 0 := by nlinarith
    rw [abs_of_nonpos hval_nonpos, abs_of_nonpos hz]
    nlinarith

/-- 门对其输入 `z` 的偏差界：`|g(z)-1| ≤ |z|/2`。 -/
theorem gate_abs_sub_one_le_half_abs_arg (a b c : ℝ) :
    |gate a b c - 1| ≤ |a * c + b| / 2 := by
  simpa [gate] using gate_abs_sub_one_le_half_abs (a * c + b)

/-- 若 `|c|≤1`，则 `|z|≤|a|+|b|`，从而门相对 1 的漂移有显式界。 -/
theorem gate_abs_sub_one_le_half_abs_weights (a b c : ℝ) (hc : |c| ≤ 1) :
    |gate a b c - 1| ≤ (|a| + |b|) / 2 := by
  have harg := gate_abs_sub_one_le_half_abs_arg a b c
  have hz : |a * c + b| ≤ |a| + |b| := by
    calc
      |a * c + b| ≤ |a * c| + |b| := abs_add_le _ _
      _ = |a| * |c| + |b| := by rw [abs_mul]
      _ ≤ |a| * 1 + |b| := by
          gcongr
      _ = |a| + |b| := by ring
  have hz2 : |a * c + b| / 2 ≤ (|a| + |b|) / 2 := by
    gcongr
  exact le_trans harg hz2

/-- 由 `|z|≤|a|+|b|` 得门在 `2σ(±(|a|+|b|))` 之间。 -/
theorem gate_bounds_of_abs_weights (a b c : ℝ) (hc : |c| ≤ 1) :
    2 * Real.sigmoid (-(|a| + |b|)) ≤ gate a b c ∧
      gate a b c ≤ 2 * Real.sigmoid (|a| + |b|) := by
  have hz : |a * c + b| ≤ |a| + |b| := by
    calc
      |a * c + b| ≤ |a * c| + |b| := abs_add_le _ _
      _ = |a| * |c| + |b| := by rw [abs_mul]
      _ ≤ |a| * 1 + |b| := by
          gcongr
      _ = |a| + |b| := by ring
  have hlow_arg : -(|a| + |b|) ≤ a * c + b := by
    have h := neg_abs_le (a * c + b)
    linarith
  have hhigh_arg : a * c + b ≤ |a| + |b| := le_trans (le_abs_self _) hz
  have hlow := Real.sigmoid_monotone hlow_arg
  have hhigh := Real.sigmoid_monotone hhigh_arg
  unfold gate
  constructor <;> nlinarith

/-- 标量门缩放消息的范数：`‖g • m‖ = g‖m‖`（对 `g>0`）。 -/
theorem gate_scaled_message_norm_eq {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (a b c : ℝ) (m : E) :
    ‖gate a b c • m‖ = gate a b c * ‖m‖ := by
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (gate_pos a b c)]

/-- 有效消息 `γ g • m` 的范数形式（`γ≥0`）。 -/
theorem effective_message_norm_eq {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (γ a b c : ℝ) (hγ : 0 ≤ γ) (m : E) :
    ‖effectiveMessage γ a b c m‖ = γ * gate a b c * ‖m‖ := by
  unfold effectiveMessage
  have hnonneg : 0 ≤ γ * gate a b c := mul_nonneg hγ (le_of_lt (gate_pos a b c))
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hnonneg]

/-- 源消息范数安全界：若 `‖m‖≤M`，则 `‖g•m‖≤2M`。 -/
theorem gate_scaled_message_norm_le {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (a b c : ℝ) {M : ℝ} (m : E) (hm : ‖m‖ ≤ M) :
    ‖gate a b c • m‖ ≤ 2 * M := by
  rw [gate_scaled_message_norm_eq]
  have hM : 0 ≤ M := le_trans (norm_nonneg m) hm
  have hgpos : 0 ≤ gate a b c := le_of_lt (gate_pos a b c)
  exact mul_le_mul (le_of_lt (gate_lt_two a b c)) hm (norm_nonneg m) (by linarith)

/-- 有效消息的显式上界：`γ≥0` 且 `‖m‖≤M` 时 `‖γ g • m‖ ≤ 2γM`。 -/
theorem effective_message_norm_le {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (γ a b c : ℝ) (hγ : 0 ≤ γ) {M : ℝ}
    (m : E) (hm : ‖m‖ ≤ M) :
    ‖effectiveMessage γ a b c m‖ ≤ 2 * γ * M := by
  rw [effective_message_norm_eq γ a b c hγ m]
  have hM : 0 ≤ M := le_trans (norm_nonneg m) hm
  have hg : gate a b c ≤ 2 := le_of_lt (gate_lt_two a b c)
  have hgm : gate a b c * ‖m‖ ≤ 2 * M :=
    mul_le_mul hg hm (norm_nonneg m) (by norm_num)
  have hγM : 0 ≤ γ := hγ
  nlinarith [show 0 ≤ γ * (2 * M - gate a b c * ‖m‖) from
    mul_nonneg hγ (by nlinarith [hgm])]

/-- 零消息在任意门参数下仍是零消息。 -/
theorem gate_scaled_zero_message {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (a b c : ℝ) : gate a b c • (0 : E) = 0 := by
  exact smul_zero _

/-- 对 `a` 的偏导（在 `b=0` 处）：`HasDerivAt (fun a => gate a 0 c) ((1/2)c) 0`。 -/
theorem gate_hasDerivAt_a_at_zero (c : ℝ) :
    HasDerivAt (fun a : ℝ => gate a 0 c) ((1 / 2 : ℝ) * c) 0 := by
  have hlin : HasDerivAt (fun a : ℝ => a * c) c 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).mul_const c
  have hsig : HasDerivAt (Real.sigmoid ∘ fun a : ℝ => a * c)
      ((Real.sigmoid (0 * c) * (1 - Real.sigmoid (0 * c))) * c) 0 :=
    HasDerivAt.comp (𝕜 := ℝ) (𝕜' := ℝ) (x := 0)
      (h₂ := Real.sigmoid) (h := fun a : ℝ => a * c)
      (h₂' := Real.sigmoid (0 * c) * (1 - Real.sigmoid (0 * c)))
      (h' := c) (Real.hasDerivAt_sigmoid (0 * c)) hlin
  have hgate := hsig.const_mul (2 : ℝ)
  have hfn : (fun a : ℝ => 2 * (Real.sigmoid ∘ fun a : ℝ => a * c) a) =
      (fun a : ℝ => gate a 0 c) := by
    funext a
    simp [gate]
  rw [hfn] at hgate
  convert hgate using 1
  simp only [zero_mul, Real.sigmoid_zero]
  ring

/-- 对 `b` 的偏导（在 `a=0` 处）：`HasDerivAt (fun b => gate 0 b c) (1/2) 0`。 -/
theorem gate_hasDerivAt_b_at_zero (c : ℝ) :
    HasDerivAt (fun b : ℝ => gate 0 b c) (1 / 2 : ℝ) 0 := by
  have hsig := (Real.hasDerivAt_sigmoid (0 : ℝ)).const_mul (2 : ℝ)
  have hfn : (fun b : ℝ => 2 * Real.sigmoid b) = (fun b : ℝ => gate 0 b c) := by
    funext b
    simp [gate]
  rw [hfn] at hsig
  convert hsig using 1
  rw [Real.sigmoid_zero]
  norm_num

/-- 初始化反向梯度标量项（固定逐 token `v = γ⟨∂L/∂h',m⟩`）：
`d/da [gate a 0 c * v]|_{a=0} = (1/2) c v`。 -/
theorem gate_loss_grad_a_init (c v : ℝ) :
    HasDerivAt (fun a : ℝ => gate a 0 c * v) ((1 / 2 : ℝ) * c * v) 0 := by
  have h := (gate_hasDerivAt_a_at_zero c).mul_const v
  simpa [mul_assoc] using h

/-- 初始化反向梯度标量项：`d/db [gate 0 b c * v]|_{b=0} = (1/2) v`。 -/
theorem gate_loss_grad_b_init (c v : ℝ) :
    HasDerivAt (fun b : ℝ => gate 0 b c * v) ((1 / 2 : ℝ) * v) 0 := by
  have h := (gate_hasDerivAt_b_at_zero c).mul_const v
  simpa using h

end

end DecoderSourceCosGate
