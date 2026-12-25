import Mathlib.Analysis.Complex.Trigonometric

/-!
# 源条件 AdaLN（DEV §4.1.15）的有限数学边界

对应 `math/dev.md` §4.1.15。本文件只证明逐坐标标量层面的代数与有界性命题：
- T1：零调制恒等（末层零初始化时逐位恢复 baseline）；
- T2：`cap * tanh x` 的有界性；
- T3：单步源条件仿射调制的标量上界；
- T4：K 步复合的显式界 `(1+cap)^K * (|h0|+1) - 1`。

边界：T4 的界在 cap=0.5、K=24 时极松（~1.5^24），只说明有限步不产生不可界发散，
不是训练稳定性的充分条件，也不证明源使用/表征收益；实际稳定性依赖零初始化恒等 +
cap 约束 + 训练 health/audit 门控。代码中的 `SourceAdaLN` 在每个坐标上满足 T1–T3；
T4 只是把逐层残余上界复合起来的定性说明。
-/

set_option linter.unusedVariables false

set_option linter.unusedVariables false

namespace SourceAdaLN

/-- 单坐标 AdaLN：先归一化特征 `h`，再施加 `(1+scale)⊙h + shift`。 -/
def adalnCoord (h scale shift : ℝ) : ℝ := h * (1 + scale) + shift

/-- T1：零调制（零初始化）逐坐标恒等。 -/
theorem T1_zero_modulation_identity (h : ℝ) :
    adalnCoord h 0 0 = h := by
  unfold adalnCoord
  ring

/-- T1'：`scale = cap * tanh 0`、`shift = cap * tanh 0` 的零初始化恒等。 -/
theorem T1_zero_init_tanh_identity (h cap : ℝ) :
    adalnCoord h (cap * Real.tanh 0) (cap * Real.tanh 0) = h := by
  unfold adalnCoord
  rw [Real.tanh_zero]
  ring

/-- T2：`cap ≥ 0` 时 `cap * tanh x` 的绝对值不超过 `cap`。 -/
theorem T2_cap_mul_tanh_abs_le (cap x : ℝ) (hcap : 0 ≤ cap) :
    |cap * Real.tanh x| ≤ cap := by
  rcases eq_or_lt_of_le hcap with rfl | hpos
  · simp
  · rw [abs_mul, abs_of_nonneg hcap]
    have h := mul_lt_mul_of_pos_left (Real.abs_tanh_lt_one x) hpos
    simpa using le_of_lt h

/-- T3：若单坐标调制量 `|scale| ≤ cap`、`|shift| ≤ cap`，则单步输出的绝对值
被 `(1+cap)·|h| + cap` 控制。 -/
theorem T3_single_step_bound (h scale shift cap : ℝ)
    (hcap : 0 ≤ cap) (hs : |scale| ≤ cap) (hb : |shift| ≤ cap) :
    |adalnCoord h scale shift| ≤ |h| * (1 + cap) + cap := by
  unfold adalnCoord
  have hs' : |1 + scale| ≤ 1 + cap := by
    have h1 : -cap ≤ scale := (abs_le.mp hs).1
    have h2 : scale ≤ cap := (abs_le.mp hs).2
    rw [abs_le]
    constructor <;> linarith
  calc |h * (1 + scale) + shift|
      ≤ |h * (1 + scale)| + |shift| := abs_add_le _ _
    _ = |h| * |1 + scale| + |shift| := by rw [abs_mul]
    _ ≤ |h| * (1 + cap) + cap := by
        have hmul : |h| * |1 + scale| ≤ |h| * (1 + cap) :=
          mul_le_mul_of_nonneg_left hs' (abs_nonneg h)
        linarith

/-- T4：若每步满足 `|h_{k+1}| ≤ (1+cap)|h_k| + cap`（`cap ≥ 0`），则 K 步后
`|h_K| ≤ (1+cap)^K * (|h_0| + 1) - 1`。 -/
theorem T4_iterated_bound (cap : ℝ) (h : ℕ → ℝ)
    (hcap : 0 ≤ cap)
    (hstep : ∀ k, |h (k + 1)| ≤ (1 + cap) * |h k| + cap) :
    ∀ K : ℕ, |h K| ≤ (1 + cap) ^ K * (|h 0| + 1) - 1 := by
  have hfac : 0 ≤ 1 + cap := by linarith
  have hpow : ∀ K : ℕ, |h K| + 1 ≤ (1 + cap) ^ K * (|h 0| + 1) := by
    intro K
    induction K with
    | zero => simp
    | succ k ih =>
        have h1 : |h (k + 1)| + 1 ≤ (1 + cap) * (|h k| + 1) := by
          have := hstep k
          linarith
        have h2 : (1 + cap) * (|h k| + 1) ≤
            (1 + cap) * ((1 + cap) ^ k * (|h 0| + 1)) :=
          mul_le_mul_of_nonneg_left ih hfac
        calc |h (k + 1)| + 1
            ≤ (1 + cap) * ((1 + cap) ^ k * (|h 0| + 1)) := le_trans h1 h2
          _ = (1 + cap) ^ (k + 1) * (|h 0| + 1) := by
              rw [pow_succ]
              ring
  intro K
  have := hpow K
  linarith

/-- T4'：把 T2+T3 代入得到 tanh 形式的单步界。 -/
theorem T3_tanh_single_step (h xs xb cap : ℝ) (hcap : 0 ≤ cap) :
    |adalnCoord h (cap * Real.tanh xs) (cap * Real.tanh xb)|
      ≤ |h| * (1 + cap) + cap := by
  exact T3_single_step_bound h (cap * Real.tanh xs) (cap * Real.tanh xb) cap hcap
    (T2_cap_mul_tanh_abs_le cap xs hcap)
    (T2_cap_mul_tanh_abs_le cap xb hcap)

end SourceAdaLN
