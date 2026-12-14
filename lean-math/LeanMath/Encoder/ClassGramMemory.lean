import Mathlib

/-! # 类均值 Gram 记忆：EMA 偏差收缩界与"低秩捷径"不可能性

对应 `math/dev.md` §2.2.109。两条命题都是**实现门禁**，不是收敛或收益声明：

- C1（`ema_bias_iterate`）：`B=1` 下逐类 EMA 记忆在"每次观测偏差有界"时的偏差
  几何收缩上界 \(\|M_t-\mu\|\le(1-\eta)^t\|M_0-\mu\|+B\)。这是"单样本可估"的
  定量依据，也是陈旧记忆代价的上界。
- C2（`no_low_rank_gram_shortcut`）：若类均值由 `r` 维因子生成
  （`M = Z * P`，`Z : C×r`），且其 centered cosine Gram 非奇异，则必须 `C ≤ r`。
  这是 §2.2.19 TGA 失败的机制的**负向证书**：`G=4` 的窗口目标 Gram 秩≤3，
  所以低维子空间就能拟合；类级目标秩为类数，低秩捷径不存在。

不验证：优化可达性、cosine 归一化的实现细节、类均值噪声、目标 Gram 的数值秩、
训练收益、跨模态语义或生成质量。
-/

namespace ClassGramMemory

open Matrix
open scoped BigOperators

section EMABias

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- C1a：一步 EMA 的偏差不增：`‖(1-η)(m-μ)+η(x-μ)‖ ≤ (1-η)‖m-μ‖ + ηB`。 -/
theorem ema_bias_step (η B : ℝ) (hη0 : 0 ≤ η) (hη1 : η ≤ 1)
    (μ m x : E) (hx : ‖x - μ‖ ≤ B) :
    ‖(1 - η) • (m - μ) + η • (x - μ)‖ ≤ (1 - η) * ‖m - μ‖ + η * B := by
  have h1 : ‖(1 - η) • (m - μ) + η • (x - μ)‖
      ≤ ‖(1 - η) • (m - μ)‖ + ‖η • (x - μ)‖ := norm_add_le _ _
  have h2 : ‖(1 - η) • (m - μ)‖ = (1 - η) * ‖m - μ‖ := by
    rw [norm_smul, Real.norm_of_nonneg (by linarith)]
  have h3 : ‖η • (x - μ)‖ = η * ‖x - μ‖ := by
    rw [norm_smul, Real.norm_of_nonneg hη0]
  have h4 : η * ‖x - μ‖ ≤ η * B := by
    exact mul_le_mul_of_nonneg_left hx hη0
  linarith

/-- C1b：`t` 步后的几何收缩上界。`hrec` 是记忆更新式（`M (t+1) - μ` 的偏差递推），
`hB` 是每次观测的偏差界。结论对初值偏差按 `(1-η)^t` 衰减、常数项不超过 `B`。 -/
theorem ema_bias_iterate (η B : ℝ) (hη0 : 0 ≤ η) (hη1 : η ≤ 1)
    (μ : E) (M x : ℕ → E)
    (hrec : ∀ t, M (t + 1) - μ = (1 - η) • (M t - μ) + η • (x t - μ))
    (hB : ∀ t, ‖x t - μ‖ ≤ B) :
    ∀ t, ‖M t - μ‖ ≤ (1 - η) ^ t * ‖M 0 - μ‖ + B := by
  intro t
  induction t with
  | zero =>
    have hB0 : 0 ≤ B := le_trans (norm_nonneg (x 0 - μ)) (hB 0)
    have hz := le_add_of_nonneg_right (a := ‖M 0 - μ‖) hB0
    simpa using hz
  | succ n ih =>
    have hstep : ‖M (n + 1) - μ‖
        ≤ (1 - η) * ‖M n - μ‖ + η * B := by
      have := ema_bias_step η B hη0 hη1 μ (M n) (x n) (hB n)
      simpa [hrec n] using this
    have hcoef : (0 : ℝ) ≤ 1 - η := by linarith
    have hmul : (1 - η) * ‖M n - μ‖
        ≤ (1 - η) * ((1 - η) ^ n * ‖M 0 - μ‖ + B) := by
      exact mul_le_mul_of_nonneg_left ih hcoef
    have harith :
        (1 - η) * ((1 - η) ^ n * ‖M 0 - μ‖ + B) + η * B
          = (1 - η) ^ (n + 1) * ‖M 0 - μ‖ + B := by
      ring
    calc ‖M (n + 1) - μ‖
        ≤ (1 - η) * ‖M n - μ‖ + η * B := hstep
      _ ≤ (1 - η) * ((1 - η) ^ n * ‖M 0 - μ‖ + B) + η * B := by linarith
      _ = (1 - η) ^ (n + 1) * ‖M 0 - μ‖ + B := harith

end EMABias

section Shortcut

/-- C2：低秩捷径不可能。若类均值矩阵 `M = Z * P`（`Z` 只有 `r` 列）的
centered cosine Gram `M * Mᵀ` 非奇异，则类数 `C ≤ r`：目标 Gram 非奇异要求类均值
张满整个 `C` 维空间，任何 `r < C` 的因子化都无法精确拟合。 -/
theorem no_low_rank_gram_shortcut {C r d : ℕ} (Z : Matrix (Fin C) (Fin r) ℝ)
    (P : Matrix (Fin r) (Fin d) ℝ)
    (h : ((Z * P) * (Z * P)ᵀ).det ≠ 0) : C ≤ r := by
  have hrank : ((Z * P) * (Z * P)ᵀ).rank = C := by
    have := Matrix.rank_of_det_ne_zero h
    simpa using this
  have h1 : ((Z * P) * (Z * P)ᵀ).rank ≤ (Z * P).rank :=
    Matrix.rank_mul_le_left _ _
  have h2 : (Z * P).rank ≤ Z.rank := Matrix.rank_mul_le_left _ _
  have h3 : Z.rank ≤ r := Matrix.rank_le_width Z
  omega

/-- C2′：等价形式——若 `C > r`，则 `M = Z * P` 的 Gram 必奇异。 -/
theorem gram_det_eq_zero_of_low_rank {C r d : ℕ} (hcr : r < C)
    (Z : Matrix (Fin C) (Fin r) ℝ) (P : Matrix (Fin r) (Fin d) ℝ) :
    ((Z * P) * (Z * P)ᵀ).det = 0 := by
  by_contra h
  have := no_low_rank_gram_shortcut Z P h
  omega

end Shortcut


section Gauge

open scoped InnerProductSpace

/-- C3a（Gram 对正交右乘不变，矩阵形式）：`(W Rᵀ)(W Rᵀ)ᵀ = W Wᵀ`。
把类均值矩阵 `W` 的每一行做**同一个**正交变换，中心化前的 Gram 逐项不变
（中心化后同理，因为行均值也同步旋转）。 -/
theorem gram_mul_orthogonal {C d : ℕ} (W : Matrix (Fin C) (Fin d) ℝ)
    (R : Matrix (Fin d) (Fin d) ℝ) (hR : Rᵀ * R = 1) :
    (W * Rᵀ) * (W * Rᵀ)ᵀ = W * Wᵀ := by
  have h : W * Rᵀ * R = W := by
    calc W * Rᵀ * R = W * (Rᵀ * R) := Matrix.mul_assoc W Rᵀ R
      _ = W := by rw [hR, Matrix.mul_one]
  rw [Matrix.transpose_mul, Matrix.transpose_transpose,
    ← Matrix.mul_assoc (W * Rᵀ) R Wᵀ, h]

/-- C3b（Gram 匹配决定不了首阶读出）：取正交锚 `a = e₀`、`b = e₁`，图像行 `x = b`。
配置 `{a,b}` 的 Gram 与 `{b,a}` 完全相同（正交归一 ⇒ 单位阵），但 `x` 与 `a` 的内积
为 `0`、与 `b` 的内积为 `1` ⇒ 最近锚行是 `b` 而不是 `a`。

这就是 §2.2.109 C3 的规范自由度：二阶 Gram 对正交群不变，而固定锚下的首阶读出不是；
所以"类均值 Gram 匹配"**不能**替代读出对齐，G1（读出）与 G3（RSA）必须分开看。 -/
theorem readout_not_gram_determined :
    ∃ a b x : EuclideanSpace ℝ (Fin 2),
      ⟪a, b⟫_ℝ = 0 ∧ ⟪a, a⟫_ℝ = 1 ∧ ⟪b, b⟫_ℝ = 1 ∧ x = b ∧
        ⟪x, a⟫_ℝ < ⟪x, b⟫_ℝ := by
  refine ⟨EuclideanSpace.single 0 1, EuclideanSpace.single 1 1,
    EuclideanSpace.single 1 1, ?_, ?_, ?_, rfl, ?_⟩
  · simp [EuclideanSpace.inner_single_left]
  · simp [EuclideanSpace.inner_single_left]
  · simp [EuclideanSpace.inner_single_left]
  · simp [EuclideanSpace.inner_single_left]

end Gauge


end ClassGramMemory
