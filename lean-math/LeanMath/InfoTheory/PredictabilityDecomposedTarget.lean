import Mathlib

/-!
# 可预测性分级三分量条件期望目标（PGCT）的有限代数脊柱（DEV §2.2.267）

对应 `math/dev.md` §2.2.267。本文件形式化“跨模态共享可预测 / 同模态可预测私有增量 /
跨模态与同模态都不可预测残差”三分量正交分解与分级加权的有限维代数核心：

设 `P` 为共享可预测条件（跨模态条件期望）的正交投影，`Q` 为联合可预测条件
（跨模态 + 同模态上下文条件期望）的正交投影，且共享条件嵌套于联合条件（`P Q = P`）。
对教师目标 `x` 定义
- 共享分量 `s = P x`；
- 私有可预测增量 `p = Q x - P x`；
- 不可预测残差 `r = x - Q x`。

核心结论：
- `inner_shared_private` / `inner_shared_residual` / `inner_private_residual`：
  三分量两两正交；
- `norm_sq_decomp_three`：`‖x‖² = ‖P x‖² + ‖Q x - P x‖² + ‖x - Q x‖²`（嵌套条件方差分解）；
- `context_increment_energy_eq` / `context_increment_energy_nonneg`：
  同模态上下文带来的可预测增量能量 `‖Q x‖² - ‖P x‖² = ‖Q x - P x‖² ≥ 0`；
- `nested_residual_monotone` / `nonlinear_extra_component_strict`：
  更丰富的可预测类（如非线性核条件期望相对线性 CCA 子空间）残差能量不增，
  且存在额外可预测分量时严格下降；
- `shared_target_invariant_residual` / `private_target_invariant_residual`：
  残差方向扰动（`P δ = Q δ = 0`）不改变共享目标与私有增量目标；
- `gradedLoss_nonneg` / `gradedLoss_update_diff` / `gradedLoss_zero_weight_invariant`
  / `gradedLoss_soft_leak_bound`：连续可预测性权重 `(w_sh, w_pr) ≥ 0` 的分级平方损失
  非负、单坐标有限差分闭式、权重全零坐标的精确残差中立与软权重泄漏上界；
- 退化边界 `private_zero_of_no_context`、`full_context_residual_zero`：
  无额外同模态上下文时私有增量为零（退回 shared-only）；联合条件饱和时残差为零。

**不形式化**：条件期望算子的存在性/估计一致性（RBF-KRR/RFF/学习头）、留出 R² 的
有限样本排序、核带宽/正则化、优化收敛、泛化、端到端语义/检索/decoder 可消费性、
GPU 性能与三档缩放；这些仍属 `math/dev.md` §2.2.267 的待证/待预注册流程。
-/

namespace PredictabilityDecomposedTarget

open scoped InnerProductSpace BigOperators

noncomputable section

variable {E : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 正交投影 `P` 的像与核正交：`P x ⟂ (x - P x)`。 -/
theorem proj_orthogonal (P : E →L[ℝ] E)
    (hidem : ∀ x, P (P x) = P x)
    (hsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ) (x : E) :
    ⟪P x, x - P x⟫_ℝ = 0 := by
  have hfix : ⟪P x, P x⟫_ℝ = ⟪x, P x⟫_ℝ := by
    calc
      ⟪P x, P x⟫_ℝ = ⟪x, P (P x)⟫_ℝ := by rw [hsym x (P x)]
      _ = ⟪x, P x⟫_ℝ := by rw [hidem x]
  have hxx : ⟪P x, x⟫_ℝ = ⟪P x, P x⟫_ℝ := by
    calc
      ⟪P x, x⟫_ℝ = ⟪x, P x⟫_ℝ := real_inner_comm x (P x)
      _ = ⟪P x, P x⟫_ℝ := hfix.symm
  rw [inner_sub_right, hxx, sub_self]

/-- 正交向量的勾股恒等式（`^2` 形式）。 -/
theorem norm_add_sq_of_orthogonal {x y : E} (h : ⟪x, y⟫_ℝ = 0) :
    ‖x + y‖ ^ 2 = ‖x‖ ^ 2 + ‖y‖ ^ 2 := by
  simpa [sq] using norm_add_sq_eq_norm_sq_add_norm_sq_real h

/-- 共享投影与联合投影嵌套时的共享—私有正交性：
`⟪P x, Q x - P x⟫ = 0`。 -/
theorem inner_shared_private (P Q : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ)
    (hPidem : ∀ x, P (P x) = P x)
    (hPQ : ∀ x, P (Q x) = P x) (x : E) :
    ⟪P x, Q x - P x⟫_ℝ = 0 := by
  have hQ : ⟪P x, Q x⟫_ℝ = ⟪P x, P x⟫_ℝ := by
    calc
      ⟪P x, Q x⟫_ℝ = ⟪x, P (Q x)⟫_ℝ := by rw [hPsym x (Q x)]
      _ = ⟪x, P x⟫_ℝ := by rw [hPQ x]
      _ = ⟪P x, P x⟫_ℝ := by
        rw [hPsym x (P x), hPidem x]
  rw [inner_sub_right, hQ, sub_self]

/-- 共享分量与不可预测残差正交：`⟪P x, x - Q x⟫ = 0`。 -/
theorem inner_shared_residual (P Q : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ)
    (hPidem : ∀ x, P (P x) = P x)
    (hPQ : ∀ x, P (Q x) = P x) (x : E) :
    ⟪P x, x - Q x⟫_ℝ = 0 := by
  have hsplit : x - Q x = (x - P x) - (Q x - P x) := by abel
  rw [hsplit, inner_sub_right, proj_orthogonal P hPidem hPsym x,
    inner_shared_private P Q hPsym hPidem hPQ x]
  simp

/-- 私有可预测增量与不可预测残差正交：`⟪Q x - P x, x - Q x⟫ = 0`。 -/
theorem inner_private_residual (P Q : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ)
    (hPidem : ∀ x, P (P x) = P x)
    (hQsym : ∀ x y, ⟪Q x, y⟫_ℝ = ⟪x, Q y⟫_ℝ)
    (hQidem : ∀ x, Q (Q x) = Q x)
    (hPQ : ∀ x, P (Q x) = P x) (x : E) :
    ⟪Q x - P x, x - Q x⟫_ℝ = 0 := by
  have hQ : ⟪Q x, x - Q x⟫_ℝ = 0 := proj_orthogonal Q hQidem hQsym x
  have hP : ⟪P x, x - Q x⟫_ℝ = 0 :=
    inner_shared_residual P Q hPsym hPidem hPQ x
  rw [inner_sub_left, hQ, hP, sub_self]

/-- 嵌套条件方差分解（三分量 Pythagoras）：
`‖x‖² = ‖P x‖² + ‖Q x - P x‖² + ‖x - Q x‖²`。 -/
theorem norm_sq_decomp_three (P Q : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ)
    (hPidem : ∀ x, P (P x) = P x)
    (hQsym : ∀ x y, ⟪Q x, y⟫_ℝ = ⟪x, Q y⟫_ℝ)
    (hQidem : ∀ x, Q (Q x) = Q x)
    (hPQ : ∀ x, P (Q x) = P x) (x : E) :
    ‖x‖ ^ 2 = ‖P x‖ ^ 2 + ‖Q x - P x‖ ^ 2 + ‖x - Q x‖ ^ 2 := by
  have hsp : ⟪P x, Q x - P x⟫_ℝ = 0 :=
    inner_shared_private P Q hPsym hPidem hPQ x
  have hsr : ⟪P x, x - Q x⟫_ℝ = 0 :=
    inner_shared_residual P Q hPsym hPidem hPQ x
  have hpr : ⟪Q x - P x, x - Q x⟫_ℝ = 0 :=
    inner_private_residual P Q hPsym hPidem hQsym hQidem hPQ x
  have hsum_sp : ‖P x + (Q x - P x)‖ ^ 2 = ‖P x‖ ^ 2 + ‖Q x - P x‖ ^ 2 :=
    norm_add_sq_of_orthogonal hsp
  have hsum_all : ‖(P x + (Q x - P x)) + (x - Q x)‖ ^ 2
      = ‖P x + (Q x - P x)‖ ^ 2 + ‖x - Q x‖ ^ 2 := by
    apply norm_add_sq_of_orthogonal
    rw [inner_add_left, hsr, hpr, add_zero]
  have hx : (P x + (Q x - P x)) + (x - Q x) = x := by abel
  conv_lhs => rw [← hx]
  rw [hsum_all, hsum_sp]

/-- 线性共享—非线性共享增量—残差三分量的正交分解（§2.2.273 的有限维代数脊柱；
把 §2.2.267 的嵌套正交投影 `P` 实例化为最佳线性共享预测 `L`，`Q` 为包含非线性
函数的更大共享可预测投影，且 `L Q = L`）。 -/
theorem linear_nonlinear_residual_orthogonal
    (L Q : E →L[ℝ] E)
    (hLsym : ∀ x y, ⟪L x, y⟫_ℝ = ⟪x, L y⟫_ℝ)
    (hLidem : ∀ x, L (L x) = L x)
    (hQsym : ∀ x y, ⟪Q x, y⟫_ℝ = ⟪x, Q y⟫_ℝ)
    (hQidem : ∀ x, Q (Q x) = Q x)
    (hLQ : ∀ x, L (Q x) = L x) (x : E) :
    ⟪L x, Q x - L x⟫_ℝ = 0 ∧
    ⟪L x, x - Q x⟫_ℝ = 0 ∧
    ⟪Q x - L x, x - Q x⟫_ℝ = 0 ∧
    ‖x‖ ^ 2 = ‖L x‖ ^ 2 + ‖Q x - L x‖ ^ 2 + ‖x - Q x‖ ^ 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact inner_shared_private L Q hLsym hLidem hLQ x
  · exact inner_shared_residual L Q hLsym hLidem hLQ x
  · exact inner_private_residual L Q hLsym hLidem hQsym hQidem hLQ x
  · exact norm_sq_decomp_three L Q hLsym hLidem hQsym hQidem hLQ x

/-- 在已拟合最佳线性共享预测后，对线性残差 `x - L x` 作用更大共享投影 `Q`
等价于直接取非线性共享增量 `Q x - L x`（嵌套投影 `Q ∘ L = L`）。
这是 §2.2.273 把非线性增量探针定义为“线性基线残差化后预测”的代数依据：
若 `Q` 是包含线性共享的共享投影，则 `Q (x - L x) = Q x - L x`。 -/
theorem nonlinear_increment_on_linear_residual
    (L Q : E →L[ℝ] E) (hQL : ∀ x, Q (L x) = L x) (x : E) :
    Q (x - L x) = Q x - L x := by
  rw [map_sub, hQL x]

/-- 同模态上下文带来的可预测增量能量恒等式：
`‖Q x‖² = ‖P x‖² + ‖Q x - P x‖²`。 -/
theorem context_increment_energy_eq (P Q : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ)
    (hPidem : ∀ x, P (P x) = P x)
    (hPQ : ∀ x, P (Q x) = P x) (x : E) :
    ‖Q x‖ ^ 2 = ‖P x‖ ^ 2 + ‖Q x - P x‖ ^ 2 := by
  have hsp : ⟪P x, Q x - P x⟫_ℝ = 0 :=
    inner_shared_private P Q hPsym hPidem hPQ x
  have hQ : Q x = P x + (Q x - P x) := by abel
  have h := norm_add_sq_of_orthogonal hsp (x := P x) (y := Q x - P x)
  rw [← hQ] at h
  exact h

/-- 线性共享—非线性共享增量—同模态私有增量—残差四分量 Pythagoras 恒等式
（§2.2.273：三层嵌套投影 `V_lin ≤ W_shared ≤ W_joint`）。 -/
theorem linear_nonlinear_private_residual_pythagoras
    (L Q R : E →L[ℝ] E)
    (hLsym : ∀ x y, ⟪L x, y⟫_ℝ = ⟪x, L y⟫_ℝ)
    (hLidem : ∀ x, L (L x) = L x)
    (hQsym : ∀ x y, ⟪Q x, y⟫_ℝ = ⟪x, Q y⟫_ℝ)
    (hQidem : ∀ x, Q (Q x) = Q x)
    (hRsym : ∀ x y, ⟪R x, y⟫_ℝ = ⟪x, R y⟫_ℝ)
    (hRidem : ∀ x, R (R x) = R x)
    (hLQ : ∀ x, L (Q x) = L x)
    (hQR : ∀ x, Q (R x) = Q x) (x : E) :
    ‖x‖ ^ 2 = ‖L x‖ ^ 2 + ‖Q x - L x‖ ^ 2
      + ‖R x - Q x‖ ^ 2 + ‖x - R x‖ ^ 2 := by
  have h1 := norm_sq_decomp_three L Q hLsym hLidem hQsym hQidem hLQ x
  have h2 := norm_sq_decomp_three Q R hQsym hQidem hRsym hRidem hQR x
  have h3 := context_increment_energy_eq L Q hLsym hLidem hLQ x
  linarith

/-- §2.2.274 有限样本增量增益恒等式：在任意基预测 `a` 上加分量 `b` 的
平方损失下降等于 `2⟪y-a,b⟫ - ‖b‖²`。它表明有限样本增益同时包含真实可预测
相关项与残差泄漏/过拟合项；不能把正增益直接等同于纯总体可预测分量。 -/
theorem incremental_gain_identity (y a b : E) :
    ‖y - a‖ ^ 2 - ‖y - (a + b)‖ ^ 2 = 2 * ⟪y - a, b⟫_ℝ - ‖b‖ ^ 2 := by
  have hsplit : y - (a + b) = (y - a) - b := by abel
  have hneg : (y - a) - b = (y - a) + (-b) := by abel
  rw [hsplit, hneg]
  have h := norm_add_sq_real (x := y - a) (y := -b)
  rw [h]
  simp [inner_neg_right, norm_neg]
  ring

/-- 私有可预测增量能量非负：`‖Q x‖² ≥ ‖P x‖²`。 -/
theorem context_increment_energy_nonneg (P Q : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ)
    (hPidem : ∀ x, P (P x) = P x)
    (hPQ : ∀ x, P (Q x) = P x) (x : E) :
    ‖P x‖ ^ 2 ≤ ‖Q x‖ ^ 2 := by
  have heq := context_increment_energy_eq P Q hPsym hPidem hPQ x
  have hnn : 0 ≤ ‖Q x - P x‖ ^ 2 := sq_nonneg _
  linarith

/-- 更丰富的可预测类（更大条件信息）的残差能量不增：
`‖x - Q x‖² ≤ ‖x - P x‖²`。 -/
theorem nested_residual_monotone (P Q : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ)
    (hPidem : ∀ x, P (P x) = P x)
    (hQsym : ∀ x y, ⟪Q x, y⟫_ℝ = ⟪x, Q y⟫_ℝ)
    (hQidem : ∀ x, Q (Q x) = Q x)
    (hPQ : ∀ x, P (Q x) = P x) (x : E) :
    ‖x - Q x‖ ^ 2 ≤ ‖x - P x‖ ^ 2 := by
  have hpr : ⟪Q x - P x, x - Q x⟫_ℝ = 0 :=
    inner_private_residual P Q hPsym hPidem hQsym hQidem hPQ x
  have hsplit : x - P x = (Q x - P x) + (x - Q x) := by abel
  have hdecomp : ‖x - P x‖ ^ 2 = ‖Q x - P x‖ ^ 2 + ‖x - Q x‖ ^ 2 := by
    calc
      ‖x - P x‖ ^ 2 = ‖(Q x - P x) + (x - Q x)‖ ^ 2 := by rw [hsplit]
      _ = ‖Q x - P x‖ ^ 2 + ‖x - Q x‖ ^ 2 :=
        norm_add_sq_of_orthogonal hpr
  have hnn : 0 ≤ ‖Q x - P x‖ ^ 2 := sq_nonneg _
  linarith

/-- 当更丰富可预测类相对旧类捕获到额外非零可预测分量时，残差能量严格下降
（非线性可预测 rest>64 相对线性 CCA 子空间的抽象形式）。 -/
theorem nonlinear_extra_component_strict (P Q : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ)
    (hPidem : ∀ x, P (P x) = P x)
    (hQsym : ∀ x y, ⟪Q x, y⟫_ℝ = ⟪x, Q y⟫_ℝ)
    (hQidem : ∀ x, Q (Q x) = Q x)
    (hPQ : ∀ x, P (Q x) = P x) (x : E) (hne : Q x - P x ≠ 0) :
    ‖x - Q x‖ ^ 2 < ‖x - P x‖ ^ 2 := by
  have hpr : ⟪Q x - P x, x - Q x⟫_ℝ = 0 :=
    inner_private_residual P Q hPsym hPidem hQsym hQidem hPQ x
  have hsplit : x - P x = (Q x - P x) + (x - Q x) := by abel
  have hdecomp : ‖x - P x‖ ^ 2 = ‖Q x - P x‖ ^ 2 + ‖x - Q x‖ ^ 2 := by
    calc
      ‖x - P x‖ ^ 2 = ‖(Q x - P x) + (x - Q x)‖ ^ 2 := by rw [hsplit]
      _ = ‖Q x - P x‖ ^ 2 + ‖x - Q x‖ ^ 2 :=
        norm_add_sq_of_orthogonal hpr
  have hpos : 0 < ‖Q x - P x‖ ^ 2 := by
    have hnz : ‖Q x - P x‖ ≠ 0 := norm_ne_zero_iff.mpr hne
    positivity
  linarith

/-- 不可预测残差方向扰动（`P δ = Q δ = 0`）不改变共享目标 `P x`。 -/
theorem shared_target_invariant_residual (P Q : E →L[ℝ] E) (x δ : E)
    (hPδ : P δ = 0) (_hQδ : Q δ = 0) :
    P (x + δ) = P x := by
  rw [map_add, hPδ, add_zero]

/-- 不可预测残差方向扰动不改变联合目标 `Q x`。 -/
theorem joint_target_invariant_residual (Q : E →L[ℝ] E) (x δ : E)
    (hQδ : Q δ = 0) :
    Q (x + δ) = Q x := by
  rw [map_add, hQδ, add_zero]

/-- 不可预测残差方向扰动不改变私有可预测增量目标 `Q x - P x`。 -/
theorem private_target_invariant_residual (P Q : E →L[ℝ] E) (x δ : E)
    (hPδ : P δ = 0) (hQδ : Q δ = 0) :
    Q (x + δ) - P (x + δ) = Q x - P x := by
  rw [shared_target_invariant_residual P Q x δ hPδ hQδ,
    joint_target_invariant_residual Q x δ hQδ]

/-- 无额外同模态上下文时（联合条件等于跨模态条件），私有可预测增量为零。 -/
theorem private_zero_of_no_context (P Q : E →L[ℝ] E) (hQeqP : ∀ x, Q x = P x)
    (x : E) :
    Q x - P x = 0 := by
  rw [hQeqP x, sub_self]

/-- 联合条件饱和（同模态上下文 + 跨模态给出全部教师信息）时，不可预测残差为零，
且私有分量退化为去掉共享后的全部剩余 `x - P x`。 -/
theorem full_context_residual_zero (Q : E →L[ℝ] E) (hQid : ∀ x, Q x = x)
    (x : E) :
    x - Q x = 0 := by
  rw [hQid x, sub_self]

theorem full_context_private_eq_residual (P Q : E →L[ℝ] E)
    (hQid : ∀ x, Q x = x) (x : E) :
    Q x - P x = x - P x := by
  rw [hQid x]

/-! ## 单典型模可靠性衰减的有限维线性投影示意 -/

/-- 单位范数 `y` 上的线性最小二乘投影系数 `⟨x,y⟩` 对应的残差与原方向正交。 -/
theorem canonical_projection_residual_orthogonal (x y : E) (hy : ‖y‖ = 1) :
    ⟪x - (⟪x, y⟫_ℝ) • y, y⟫_ℝ = 0 := by
  have hyy : ⟪y, y⟫_ℝ = (1 : ℝ) := by
    have h : ⟪y, y⟫_ℝ = ‖y‖ ^ 2 := real_inner_self_eq_norm_sq y
    rw [h, hy]
    norm_num
  rw [inner_sub_left, inner_smul_left, hyy, mul_one]
  simp

/-- 单典型模的线性投影回代缩减（reliability attenuation）：
先把 `x` 投影到单位方向 `y` 上（系数 `ρ = ⟨x,y⟩`），再把该预测投影回 `x` 的单位方向，
系数变为 `ρ² = ⟨x,y⟩²`。这是 §2.2.267 P6 中 `E[μ^sh|X]=ρ² X` 的有限维代数示意，
不声称 Gaussian 条件期望本身已在 Lean 形式化。 -/
theorem canonical_reliability_attenuation (x y : E) :
    ⟪(⟪x, y⟫_ℝ) • y, x⟫_ℝ = (⟪x, y⟫_ℝ) ^ 2 := by
  rw [inner_smul_left, real_inner_comm y x]
  simp [sq]

/-! ## 连续可预测性分级权重与平方损失 -/

variable {n : ℕ}

/-- 可预测性分级平方损失：
`∑_j [w_sh,j (z_j - μ_sh,j)² + w_pr,j (z_j - μ_pr,j)²]`。
权重 `w_sh, w_pr ≥ 0` 是连续可预测性份额（来自 `R²` / 条件方差占比），
不做硬二值分区。 -/
def gradedLoss (wsh wpr msh mpr z : Fin n → ℝ) : ℝ :=
  ∑ j : Fin n, (wsh j * (z j - msh j) ^ 2 + wpr j * (z j - mpr j) ^ 2)

/-- 权重非负时分级损失非负。 -/
theorem gradedLoss_nonneg (wsh wpr msh mpr z : Fin n → ℝ)
    (hws : ∀ j, 0 ≤ wsh j) (hwp : ∀ j, 0 ≤ wpr j) :
    0 ≤ gradedLoss wsh wpr msh mpr z := by
  unfold gradedLoss
  apply Finset.sum_nonneg
  intro j _
  have h1 : 0 ≤ wsh j * (z j - msh j) ^ 2 :=
    mul_nonneg (hws j) (sq_nonneg _)
  have h2 : 0 ≤ wpr j * (z j - mpr j) ^ 2 :=
    mul_nonneg (hwp j) (sq_nonneg _)
  linarith

/-- 单坐标 `k` 更新 `z_k → z_k + h` 的精确有限差分：一阶项系数即
`2 (w_sh,k (z_k - μ_sh,k) + w_pr,k (z_k - μ_pr,k))`，二次项为
`(w_sh,k + w_pr,k) h²`。 -/
theorem gradedLoss_update_diff (wsh wpr msh mpr z : Fin n → ℝ) (k : Fin n) (h : ℝ) :
    gradedLoss wsh wpr msh mpr (Function.update z k (z k + h))
      - gradedLoss wsh wpr msh mpr z
      = wsh k * (2 * (z k - msh k) * h + h ^ 2)
        + wpr k * (2 * (z k - mpr k) * h + h ^ 2) := by
  unfold gradedLoss
  rw [← Finset.sum_sub_distrib]
  rw [Finset.sum_eq_single k]
  · simp [Function.update_self]
    ring
  · intro j _ hj
    simp [Function.update_of_ne hj]
  · intro hk
    exact absurd (Finset.mem_univ k) hk

/-- **残差中立强形式**：某坐标两个可预测性权重均为零时，把该坐标改成任意值，
分级损失严格不变（目标不向残差方向施压）。 -/
theorem gradedLoss_zero_weight_invariant (wsh wpr msh mpr z : Fin n → ℝ)
    (k : Fin n) (v : ℝ) (hws : wsh k = 0) (hwp : wpr k = 0) :
    gradedLoss wsh wpr msh mpr (Function.update z k v)
      = gradedLoss wsh wpr msh mpr z := by
  have hupd : Function.update z k v
      = Function.update z k (z k + (v - z k)) := by
    simp
  rw [hupd]
  have h := gradedLoss_update_diff wsh wpr msh mpr z k (v - z k)
  rw [hws, hwp] at h
  exact sub_eq_zero.mp (by simpa using h)

/-- **软权重泄漏上界**：若坐标 `k` 的共享/私有权重均在 `[0, ε]`，则坐标更新 `h`
带来的损失变化满足
`|ΔL| ≤ ε (2 (|z_k - μ_sh,k| + |z_k - μ_pr,k|) |h| + 2 h²)`；
`ε = 0` 时回到精确中立。 -/
theorem gradedLoss_soft_leak_bound (wsh wpr msh mpr z : Fin n → ℝ)
    (k : Fin n) (h ε : ℝ) (hε : 0 ≤ ε)
    (hws0 : 0 ≤ wsh k) (hws : wsh k ≤ ε)
    (hwp0 : 0 ≤ wpr k) (hwp : wpr k ≤ ε) :
    |gradedLoss wsh wpr msh mpr (Function.update z k (z k + h))
        - gradedLoss wsh wpr msh mpr z|
      ≤ ε * (2 * (|z k - msh k| + |z k - mpr k|) * |h| + 2 * h ^ 2) := by
  rw [gradedLoss_update_diff wsh wpr msh mpr z k h]
  set a : ℝ := z k - msh k
  set b : ℝ := z k - mpr k
  have ha : |2 * a * h + h ^ 2| ≤ 2 * |a| * |h| + h ^ 2 := by
    calc
      |2 * a * h + h ^ 2| ≤ |2 * a * h| + |h ^ 2| := abs_add_le _ _
      _ = 2 * |a| * |h| + |h| ^ 2 := by
        rw [abs_mul, abs_mul, abs_two, abs_pow]
      _ = 2 * |a| * |h| + h ^ 2 := by
        rw [sq_abs]
  have hb : |2 * b * h + h ^ 2| ≤ 2 * |b| * |h| + h ^ 2 := by
    calc
      |2 * b * h + h ^ 2| ≤ |2 * b * h| + |h ^ 2| := abs_add_le _ _
      _ = 2 * |b| * |h| + |h| ^ 2 := by
        rw [abs_mul, abs_mul, abs_two, abs_pow]
      _ = 2 * |b| * |h| + h ^ 2 := by
        rw [sq_abs]
  have h1 : |wsh k * (2 * a * h + h ^ 2)|
      ≤ ε * (2 * |a| * |h| + h ^ 2) := by
    rw [abs_mul]
    have hwabs : |wsh k| = wsh k := abs_of_nonneg hws0
    rw [hwabs]
    exact mul_le_mul hws ha (abs_nonneg _) hε
  have h2 : |wpr k * (2 * b * h + h ^ 2)|
      ≤ ε * (2 * |b| * |h| + h ^ 2) := by
    rw [abs_mul]
    have hwabs : |wpr k| = wpr k := abs_of_nonneg hwp0
    rw [hwabs]
    exact mul_le_mul hwp hb (abs_nonneg _) hε
  calc
    |wsh k * (2 * a * h + h ^ 2) + wpr k * (2 * b * h + h ^ 2)|
        ≤ |wsh k * (2 * a * h + h ^ 2)|
          + |wpr k * (2 * b * h + h ^ 2)| := abs_add_le _ _
    _ ≤ ε * (2 * |a| * |h| + h ^ 2) + ε * (2 * |b| * |h| + h ^ 2) :=
      add_le_add h1 h2
    _ = ε * (2 * (|a| + |b|) * |h| + 2 * h ^ 2) := by ring

/-- 当私有权重全零时，分级损失退化为 shared-only 损失。 -/
theorem gradedLoss_private_zero (wsh msh mpr z : Fin n → ℝ) :
    gradedLoss wsh (fun _ => 0) msh mpr z
      = ∑ j : Fin n, wsh j * (z j - msh j) ^ 2 := by
  unfold gradedLoss
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- 当共享权重全零时，分级损失退化为 private-only 损失。 -/
theorem gradedLoss_shared_zero (wpr msh mpr z : Fin n → ℝ) :
    gradedLoss (fun _ => 0) wpr msh mpr z
      = ∑ j : Fin n, wpr j * (z j - mpr j) ^ 2 := by
  unfold gradedLoss
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- **留出预测误差分解**：对任意目标 `y`、估计 `mhat` 与总体最优条件均值 `mstar`，
`‖y - mhat‖² = ‖y - mstar‖² + ‖mhat - mstar‖² - 2⟪y - mstar, mhat - mstar⟫`。
第一项是不可约残差，第二项是估计误差，第三项是有限样本交叉项；只有交叉项期望为 0
（如独立校准 + 无偏）时才可把后两项解释为纯泛化误差。 -/
theorem heldout_error_decomp (y mhat mstar : E) :
    ‖y - mhat‖ ^ 2
      = ‖y - mstar‖ ^ 2 + ‖mhat - mstar‖ ^ 2
        - 2 * ⟪y - mstar, mhat - mstar⟫_ℝ := by
  have h : y - mhat = (y - mstar) - (mhat - mstar) := by abel
  rw [h, norm_sub_sq_real]
  ring

/-- **岭回归法方程残差恒等式**（有限维/一般内积空间抽象形式）：若线性算子 `B`
与权重 `w` 在标定目标 `y` 上满足一阶法方程
`∀ h, ⟪B h, B w - y⟫ + λ⟪h, w⟫ = 0`，则对任意方向 `h`，标定残差与特征预测的内积
精确等于 `-λ⟪h, w⟫`；λ=0 时退化为精确正交，λ>0 时正交偏离由正则项显式给出。 -/
theorem ridge_normal_residual_identity {F : Type*}
    [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (B : F →L[ℝ] E) (w : F) (y : E) (lam : ℝ)
    (hnormal : ∀ h : F, ⟪B h, B w - y⟫_ℝ + lam * ⟪h, w⟫_ℝ = 0)
    (h : F) :
    ⟪B h, B w - y⟫_ℝ = -lam * ⟪h, w⟫_ℝ := by
  have := hnormal h
  linarith

/-- **岭回归残差正交偏离界**：在上述法方程条件下，
`|⟪B h, B w - y⟫| ≤ λ ‖h‖ ‖w‖`（Cauchy–Schwarz）。这把“有限样本岭正则使共享/私有
残差化不再字面正交”的偏差显式量化为 `O(λ)`，但不提供留出泛化/估计一致性证明。 -/
theorem ridge_normal_residual_bound {F : Type*}
    [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (B : F →L[ℝ] E) (w : F) (y : E) (lam : ℝ) (hlam : 0 ≤ lam)
    (hnormal : ∀ h : F, ⟪B h, B w - y⟫_ℝ + lam * ⟪h, w⟫_ℝ = 0)
    (h : F) :
    |⟪B h, B w - y⟫_ℝ| ≤ lam * ‖h‖ * ‖w‖ := by
  rw [ridge_normal_residual_identity B w y lam hnormal h, abs_mul, abs_neg,
    abs_of_nonneg hlam]
  have hcs : |⟪h, w⟫_ℝ| ≤ ‖h‖ * ‖w‖ := abs_real_inner_le_norm h w
  calc
    lam * |⟪h, w⟫_ℝ| ≤ lam * (‖h‖ * ‖w‖) :=
      mul_le_mul_of_nonneg_left hcs hlam
    _ = lam * ‖h‖ * ‖w‖ := by ring

/-- **双目标加权平方分解（单坐标）**：对同一标量 `z` 同时拟合两个不同目标 `ms`、`mp`，
`ws (z-ms)² + wp (z-mp)²` 等于以 `(ws ms + wp mp)/(ws+wp)` 为最优点的加权平方
加上不可消除的常数偏差 `ws wp/(ws+wp) (ms-mp)²`。这说明当 `ms ≠ mp` 且两权重
同时为正时，同一个 `z` 不可能同时达到两个目标（原 §2.2.267 P2 双目标式的数学问题）。 -/
theorem two_target_weighted_decomp (ws wp ms mp z : ℝ) (h : ws + wp ≠ 0) :
    ws * (z - ms) ^ 2 + wp * (z - mp) ^ 2
      = (ws + wp) * (z - (ws * ms + wp * mp) / (ws + wp)) ^ 2
        + ws * wp / (ws + wp) * (ms - mp) ^ 2 := by
  field_simp [h]
  ring

/-- 双目标冲突的严格版本：若 `ws>0, wp>0` 且 `ms≠mp`，则任意 `z` 的双目标加权损失
严格大于 0，无法被任何单一表示同时满足。 -/
theorem two_target_conflict (ws wp ms mp z : ℝ)
    (hws : 0 < ws) (hwp : 0 < wp) (hne : ms ≠ mp) :
    0 < ws * (z - ms) ^ 2 + wp * (z - mp) ^ 2 := by
  have hsum : 0 < ws + wp := add_pos hws hwp
  rw [two_target_weighted_decomp ws wp ms mp z (ne_of_gt hsum)]
  have hconst : 0 < ws * wp / (ws + wp) * (ms - mp) ^ 2 := by
    have h1 : 0 < ws * wp := mul_pos hws hwp
    have h2 : 0 < (ms - mp) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
    exact mul_pos (div_pos h1 hsum) h2
  have hsq : 0 ≤ (ws + wp) * (z - (ws * ms + wp * mp) / (ws + wp)) ^ 2 :=
    mul_nonneg (le_of_lt hsum) (sq_nonneg _)
  linarith

/-- **单目标有效权重软泄漏界**：修正 PGCT 单目标坐标损失 `w (z-μ)²` 更新 `z→z+h`
时，若 `0≤w≤ε`，则 `|w((z+h-μ)²-(z-μ)²)| ≤ ε(2|z-μ||h|+h²)`；
`ε→0` 回到精确残差中立。 -/
theorem single_target_soft_leak_bound (z m w h ε : ℝ)
    (hw0 : 0 ≤ w) (hw : w ≤ ε) :
    |w * ((z + h - m) ^ 2 - (z - m) ^ 2)|
      ≤ ε * (2 * |z - m| * |h| + h ^ 2) := by
  have hdiff : (z + h - m) ^ 2 - (z - m) ^ 2
      = 2 * (z - m) * h + h ^ 2 := by ring
  rw [hdiff]
  have h1 : |2 * (z - m) * h + h ^ 2|
      ≤ 2 * |z - m| * |h| + h ^ 2 := by
    calc
      |2 * (z - m) * h + h ^ 2|
          ≤ |2 * (z - m) * h| + |h ^ 2| := abs_add_le _ _
      _ = 2 * |z - m| * |h| + |h| ^ 2 := by
        rw [abs_mul, abs_mul, abs_two, abs_pow]
      _ = 2 * |z - m| * |h| + h ^ 2 := by rw [sq_abs]
  have hnn : 0 ≤ 2 * |z - m| * |h| + h ^ 2 := by positivity
  have habs : |w * (2 * (z - m) * h + h ^ 2)|
      ≤ w * (2 * |z - m| * |h| + h ^ 2) := by
    rw [abs_mul, abs_of_nonneg hw0]
    exact mul_le_mul_of_nonneg_left h1 hw0
  exact le_trans habs (mul_le_mul_of_nonneg_right hw hnn)

/-! ## PGCT 度量迹归一化（§2.2.276） -/

/-- 按总迹（对角坐标权重和）归一化后的坐标权重：
`w̃_j = n * w_j / (∑_k w_k)`，使 `∑_j w̃_j = n`（平均坐标权重为 1）。
`S = ∑ w_k = 0` 时 Lean 的实数除法给出 0；调用处需显式假设 `S > 0`。 -/
def traceNormWeight (n : ℕ) (w : Fin n → ℝ) (j : Fin n) : ℝ :=
  (n : ℝ) * w j / (∑ k : Fin n, w k)

/-- 非负权重经迹归一化后仍非负（`S=0` 时退化为 0）。 -/
theorem traceNormWeight_nonneg (n : ℕ) (w : Fin n → ℝ) (hw : ∀ j, 0 ≤ w j)
    (j : Fin n) : 0 ≤ traceNormWeight n w j := by
  unfold traceNormWeight
  have hn : 0 ≤ (n : ℝ) := Nat.cast_nonneg n
  have hnum : 0 ≤ (n : ℝ) * w j := mul_nonneg hn (hw j)
  have hden : 0 ≤ ∑ k : Fin n, w k := Finset.sum_nonneg (fun k _ => hw k)
  exact div_nonneg hnum hden

/-- 非零维度、正总迹时，归一化权重的总和恰好为 `n`（平均权重为 1）。 -/
theorem traceNormWeight_sum (n : ℕ) (w : Fin n → ℝ) (hn : 0 < n)
    (hS : 0 < ∑ k : Fin n, w k) :
    ∑ j : Fin n, traceNormWeight n w j = (n : ℝ) := by
  unfold traceNormWeight
  set S : ℝ := ∑ k : Fin n, w k with hSdef
  have hSR : S ≠ 0 := by
    have : 0 < S := by rwa [hSdef]
    exact ne_of_gt this
  calc
    ∑ j : Fin n, (n : ℝ) * w j / S
        = ((n : ℝ) * ∑ j : Fin n, w j) / S := by
            rw [← Finset.sum_div, ← Finset.mul_sum]
    _ = ((n : ℝ) * S) / S := by rw [hSdef]
    _ = (n : ℝ) := by field_simp [hSR]

/-- 正总迹下，归一化权重为零当且仅当原权重为零（零权重/残差方向精确不变）。 -/
theorem traceNormWeight_eq_zero_iff (n : ℕ) (w : Fin n → ℝ) (hn : 0 < n)
    (hS : 0 < ∑ k : Fin n, w k) (j : Fin n) :
    traceNormWeight n w j = 0 ↔ w j = 0 := by
  unfold traceNormWeight
  have hnR : (n : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hn)
  have hSR : (∑ k : Fin n, w k) ≠ 0 := ne_of_gt hS
  constructor
  · intro h
    rw [div_eq_zero_iff] at h
    rcases h with h1 | h2
    · exact (mul_eq_zero.mp h1).resolve_left hnR
    · exact absurd h2 hSR
  · intro h
    rw [h, mul_zero, zero_div]

/-- 原权重正时归一化权重也严格正；原权重负（非 PSD 情形）时为负。 -/
theorem traceNormWeight_pos_of_pos (n : ℕ) (w : Fin n → ℝ) (hn : 0 < n)
    (hS : 0 < ∑ k : Fin n, w k) {j : Fin n} (hj : 0 < w j) :
    0 < traceNormWeight n w j := by
  unfold traceNormWeight
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  exact div_pos (mul_pos hnR hj) hS

/-- 迹归一化等于乘公共标量 `n / S`：`w̃_j = (n/S) w_j`。 -/
theorem traceNormWeight_eq_scale (n : ℕ) (w : Fin n → ℝ) (j : Fin n) :
    traceNormWeight n w j = ((n : ℝ) / (∑ k : Fin n, w k)) * w j := by
  unfold traceNormWeight
  ring

/-- 迹归一化损失的显式缩放关系：对任意坐标向量 `m,z` 与权重平方残差
`∑_j w_j (z_j-m_j)^2`，归一化损失 `∑_j w̃_j (z_j-m_j)^2` 等于原损失乘 `n/S`。
这把“有效权重”与可预测份额/算子迹解耦；`S>0` 时 argmin 不变。 -/
theorem traceNormLoss_eq_scale_mul (n : ℕ) (w m z : Fin n → ℝ) :
    (∑ j : Fin n, traceNormWeight n w j * (z j - m j) ^ 2)
      = ((n : ℝ) / (∑ k : Fin n, w k))
          * (∑ j : Fin n, w j * (z j - m j) ^ 2) := by
  have hterm : ∀ j : Fin n,
      traceNormWeight n w j * (z j - m j) ^ 2
        = ((n : ℝ) / (∑ k : Fin n, w k)) * (w j * (z j - m j) ^ 2) := by
    intro j
    rw [traceNormWeight_eq_scale n w]
    ring
  simp_rw [hterm]
  rw [Finset.mul_sum]

/-- 各向同性权重 `w_j = c > 0` 经迹归一化后恒为 1（精确退化为单位欧氏 MSE）。 -/
theorem traceNormWeight_isotropic (n : ℕ) (hn : 0 < n) {c : ℝ} (hc : 0 < c)
    (j : Fin n) :
    traceNormWeight n (fun _ : Fin n => c) j = 1 := by
  unfold traceNormWeight
  have hsum : (∑ k : Fin n, (fun _ : Fin n => c) k) = (n : ℝ) * c := by
    simp
  rw [hsum]
  have hnR : (n : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hn)
  have hcR : c ≠ 0 := ne_of_gt hc
  field_simp [hnR, hcR]

/-- 各向同性 `W=cI`（对角坐标 `w_j=c>0`）时，归一化损失恰好等于未加权平方误差
`∑_j (z_j-m_j)^2`，与标量 `c` 无关。 -/
theorem traceNormLoss_isotropic (n : ℕ) (hn : 0 < n) {c : ℝ} (hc : 0 < c)
    (m z : Fin n → ℝ) :
    (∑ j : Fin n, traceNormWeight n (fun _ : Fin n => c) j * (z j - m j) ^ 2)
      = ∑ j : Fin n, (z j - m j) ^ 2 := by
  simp_rw [traceNormWeight_isotropic n hn hc]
  simp

/-- 正权重坐标的归一化平方损失为零当且仅当该坐标精确对齐 `z_j=m_j`。 -/
theorem traceNormWeighted_sq_eq_zero_iff (n : ℕ) (w m z : Fin n → ℝ)
    (hn : 0 < n) (hS : 0 < ∑ k : Fin n, w k) {j : Fin n} (hj : w j ≠ 0) :
    traceNormWeight n w j * (z j - m j) ^ 2 = 0 ↔ z j = m j := by
  have hw : traceNormWeight n w j ≠ 0 := by
    intro h0
    exact hj ((traceNormWeight_eq_zero_iff n w hn hS j).mp h0)
  constructor
  · intro h
    have hsq : (z j - m j) ^ 2 = 0 := by
      rcases mul_eq_zero.mp h with h1 | h2
      · exact absurd h1 hw
      · exact h2
    have hsub : z j - m j = 0 := pow_eq_zero_iff (n := 2) (by norm_num) |>.mp hsq
    exact sub_eq_zero.mp hsub
  · intro h
    rw [h]
    simp

/-- 原权重为零的坐标经迹归一化后权重仍为零，残差中立保持（`w_j=0 → w̃_j=0`）。 -/
theorem traceNormWeight_zero_of_zero (n : ℕ) (w : Fin n → ℝ) (hn : 0 < n)
    (hS : 0 < ∑ k : Fin n, w k) {j : Fin n} (hj : w j = 0) :
    traceNormWeight n w j = 0 :=
  (traceNormWeight_eq_zero_iff n w hn hS j).mpr hj

/-! ## 自身可观投影与共享/私有双通道可解耦性（§2.2.277） -/

/-- 学生自身模态条件期望对应的正交投影算子形式 `B`（抽象为任意正交投影，
不形式化条件期望存在性）。自身可观隐目标 `B (Q x)` 对联合条件残差 `x - Q x`
精确不变：`Q (x - Q x) = 0`，故 `B (Q (x - Q x)) = 0`。 -/
theorem own_target_kills_residual (B Q : E →L[ℝ] E)
    (hidemQ : ∀ x, Q (Q x) = Q x) (x : E) :
    B (Q (x - Q x)) = 0 := by
  have hQ : Q (x - Q x) = 0 := by
    rw [map_sub, hidemQ x, sub_self]
  rw [hQ, map_zero]

/-- 加入纯残差扰动 `δ`（`Q δ = 0`）不改变自身可观隐目标：
`B (Q (x + δ)) = B (Q x)`。这形式化“目标只经 `μ_tot = Q x` 依赖教师，
不经 `r = x - Q x` 依赖”的算子代数边界。 -/
theorem own_target_invariant_residual (B Q : E →L[ℝ] E) (x δ : E)
    (hQδ : Q δ = 0) :
    B (Q (x + δ)) = B (Q x) := by
  rw [map_add, hQδ, add_zero]

/-- 自身可观投影下的共享/私有目标相加恒等于总可预测目标：
`B (P x) + B (Q x - P x) = B (Q x)`。两项目标在同一通道会冲突（`two_target_conflict`），
拆成独立通道后则为恒等分解，不产生额外不可达误差。 -/
theorem own_shared_private_split (B P Q : E →L[ℝ] E) (x : E) :
    B (P x) + B (Q x - P x) = B (Q x) := by
  have h : P x + (Q x - P x) = Q x := by abel
  rw [← map_add, h]

/-- 自身可观投影下纯残差扰动不改变共享与私有双目标（嵌套条件 `P Q = P`）：
若 `Q δ = 0`，则 `P δ = P (Q δ) = 0`，从而 `P (x+δ)=P x`、`Q (x+δ)=Q x`。 -/
theorem own_dual_channel_residual_neutral (B P Q : E →L[ℝ] E)
    (hPQ : ∀ x, P (Q x) = P x) (x δ : E) (hQδ : Q δ = 0) :
    B (P (x + δ)) = B (P x) ∧
    B (Q (x + δ) - P (x + δ)) = B (Q x - P x) := by
  have hPδ : P δ = 0 := by
    have h : P δ = P (Q δ) := (hPQ δ).symm
    rw [h, hQδ, map_zero]
  have hPx : P (x + δ) = P x := by
    rw [map_add, hPδ, add_zero]
  have hQx : Q (x + δ) = Q x := by
    rw [map_add, hQδ, add_zero]
  constructor
  · rw [hPx]
  · rw [hPx, hQx]

/-- 正交投影 `Q` 是压缩：`‖Q x‖ ≤ ‖x‖`（自身可观投影目标能量不超过教师全能量）。 -/
theorem norm_proj_le (Q : E →L[ℝ] E)
    (hidem : ∀ x, Q (Q x) = Q x)
    (hsym : ∀ x y, ⟪Q x, y⟫_ℝ = ⟪x, Q y⟫_ℝ) (x : E) :
    ‖Q x‖ ≤ ‖x‖ := by
  have hx : ‖x‖ ^ 2 = ‖Q x‖ ^ 2 + ‖x - Q x‖ ^ 2 := by
    have h := norm_add_sq_of_orthogonal (proj_orthogonal Q hidem hsym x)
    calc
      ‖x‖ ^ 2 = ‖Q x + (x - Q x)‖ ^ 2 := by rw [add_sub_cancel]
      _ = ‖Q x‖ ^ 2 + ‖x - Q x‖ ^ 2 := h
  have hle_sq : ‖Q x‖ ^ 2 ≤ ‖x‖ ^ 2 := by
    have hnn : 0 ≤ ‖x - Q x‖ ^ 2 := sq_nonneg _
    linarith
  have h1 : 0 ≤ ‖Q x‖ := norm_nonneg _
  have h2 : 0 ≤ ‖x‖ := norm_nonneg _
  nlinarith [sq_nonneg (‖x‖ - ‖Q x‖)]

/-- 双通道独立变量同时精确满足共享与私有目标（单通道 `two_target_conflict`
的消解）：在两个独立通道变量上分别取目标值，总损失可达零。 -/
theorem dual_channel_exact_solution (ws wp ms mp : ℝ) :
    ∃ zs zp : ℝ, ws * (zs - ms) ^ 2 + wp * (zp - mp) ^ 2 = 0 := by
  refine ⟨ms, mp, ?_⟩
  ring

/-- 若两模态共享可预测目标按同一标量因子 `c > 0` 衰减（canonical 权重/白化
gauge 的共同缩放），则由内积定义的余弦方向不变：
`⟨c u, c v⟩ / (‖c u‖‖c v‖) = ⟨u, v⟩ / (‖u‖‖v‖)`。这给出“同尺度衰减保持共享方向
对齐、只改变幅度”的有限维代数命题；不证明跨模态样本检索顺序。 -/
theorem common_scale_preserves_cos (u v : E) {c : ℝ} (hc : 0 < c)
    (hu : ‖u‖ ≠ 0) (hv : ‖v‖ ≠ 0) :
    ⟪c • u, c • v⟫_ℝ / (‖c • u‖ * ‖c • v‖)
      = ⟪u, v⟫_ℝ / (‖u‖ * ‖v‖) := by
  have hc0 : c ≠ 0 := ne_of_gt hc
  simp only [real_inner_smul_left, real_inner_smul_right, norm_smul,
    Real.norm_of_nonneg (le_of_lt hc)]
  field_simp [hc0, hu, hv]

/-! ### §2.2.278 BL-TCA：有界残差泄漏的教师对齐公共子空间锚 -/

/-- 正交投影下共享锚的能量三分解：
`‖P(μ+r)‖² = ‖Pμ‖² + ‖Pr‖² + 2⟪Pμ, Pr⟫`（信号/残差/交叉项分解恒等式）。 -/
theorem proj_energy_decomp (P : E →L[ℝ] E) (μ r : E) :
    ‖P (μ + r)‖ ^ 2 = ‖P μ‖ ^ 2 + ‖P r‖ ^ 2 + 2 * ⟪P μ, P r⟫_ℝ := by
  rw [map_add]
  have h := norm_add_sq_real (x := P μ) (y := P r)
  linarith

/-- 残差泄漏能量非负：`‖P r‖² ≥ 0`。 -/
theorem proj_resid_leak_nonneg (P : E →L[ℝ] E) (r : E) :
    0 ≤ ‖P r‖ ^ 2 := sq_nonneg _

/-- 正交投影下残差泄漏比例不超过 1：`‖P r‖² ≤ ‖r‖²`。 -/
theorem proj_resid_energy_le (P : E →L[ℝ] E)
    (hidem : ∀ x, P (P x) = P x)
    (hsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ) (r : E) :
    ‖P r‖ ^ 2 ≤ ‖r‖ ^ 2 := by
  have hx : ‖r‖ ^ 2 = ‖P r‖ ^ 2 + ‖r - P r‖ ^ 2 := by
    have h := norm_add_sq_of_orthogonal (proj_orthogonal P hidem hsym r)
    calc
      ‖r‖ ^ 2 = ‖P r + (r - P r)‖ ^ 2 := by rw [add_sub_cancel]
      _ = ‖P r‖ ^ 2 + ‖r - P r‖ ^ 2 := h
  have hnn : 0 ≤ ‖r - P r‖ ^ 2 := sq_nonneg _
  linarith

/-- 核外残差严格中立：若 `P δ = 0`，则共享锚目标不变 `P(g+δ)=Pg`。 -/
theorem proj_kernel_neutral (P : E →L[ℝ] E) (g δ : E)
    (hδ : P δ = 0) :
    P (g + δ) = P g := by
  rw [map_add, hδ, add_zero]

/-- 正交投影能量收缩与 Pythagoras 分解：
`‖Pg‖² ≤ ‖g‖²` 且 `‖g‖² = ‖Pg‖² + ‖(I-P)g‖²`。 -/
theorem proj_energy_contraction (P : E →L[ℝ] E)
    (hidem : ∀ x, P (P x) = P x)
    (hsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ) (g : E) :
    ‖P g‖ ^ 2 ≤ ‖g‖ ^ 2 ∧ ‖g‖ ^ 2 = ‖P g‖ ^ 2 + ‖g - P g‖ ^ 2 := by
  have hx : ‖g‖ ^ 2 = ‖P g‖ ^ 2 + ‖g - P g‖ ^ 2 := by
    have h := norm_add_sq_of_orthogonal (proj_orthogonal P hidem hsym g)
    calc
      ‖g‖ ^ 2 = ‖P g + (g - P g)‖ ^ 2 := by rw [add_sub_cancel]
      _ = ‖P g‖ ^ 2 + ‖g - P g‖ ^ 2 := h
  have hnn : 0 ≤ ‖g - P g‖ ^ 2 := sq_nonneg _
  exact ⟨by linarith, hx⟩

/-- 正交投影自伴与公共坐标内积一致：
`⟪Px, y⟫ = ⟪x, Py⟫` 且 `⟪Px, Py⟫ = ⟪Px, y⟫`。 -/
theorem proj_self_adjoint_inner (P : E →L[ℝ] E)
    (hidem : ∀ x, P (P x) = P x)
    (hsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ) (x y : E) :
    ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ ∧ ⟪P x, P y⟫_ℝ = ⟪P x, y⟫_ℝ := by
  constructor
  · exact hsym x y
  · rw [← hsym (P x) y, hidem x]

/-- 公共投影的跨模态误差传递（不声称 top-1）：
若两模态投影误差分别 ≤ εᵢ、εₜ，则投影后跨模态距离误差 ≤ εᵢ+εₜ。 -/
theorem proj_cross_modal_bound (P : E →L[ℝ] E) (x y zi zt : E) (εi εt : ℝ)
    (hi : ‖P (zi - x)‖ ≤ εi) (ht : ‖P (zt - y)‖ ≤ εt) :
    ‖P zi - P zt‖ ≤ ‖P x - P y‖ + εi + εt := by
  have hsplit : P zi - P zt = (P x - P y) + (P (zi - x) - P (zt - y)) := by
    rw [map_sub, map_sub]
    abel
  have htri : ‖P (zi - x) - P (zt - y)‖ ≤ ‖P (zi - x)‖ + ‖P (zt - y)‖ :=
    norm_sub_le _ _
  calc
    ‖P zi - P zt‖ = ‖(P x - P y) + (P (zi - x) - P (zt - y))‖ := by rw [hsplit]
    _ ≤ ‖P x - P y‖ + ‖P (zi - x) - P (zt - y)‖ := norm_add_le _ _
    _ ≤ ‖P x - P y‖ + (‖P (zi - x)‖ + ‖P (zt - y)‖) := by linarith
    _ ≤ ‖P x - P y‖ + (εi + εt) := by linarith
    _ = ‖P x - P y‖ + εi + εt := by ring

/-- TGC 目标中心化与线性投影可交换：`P(g-μ) = Pg - Pμ`。 -/
theorem proj_centering_commute (P : E →L[ℝ] E) (g μ : E) :
    P (g - μ) = P g - P μ := by
  rw [map_sub]

/-- 非零目标下投影能量占比落在 `[0,1]`。 -/
theorem proj_energy_ratio_le_one (P : E →L[ℝ] E)
    (hidem : ∀ x, P (P x) = P x)
    (hsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ) (g : E) (hg : ‖g‖ ≠ 0) :
    0 ≤ ‖P g‖ ^ 2 / ‖g‖ ^ 2 ∧ ‖P g‖ ^ 2 / ‖g‖ ^ 2 ≤ 1 := by
  have hgpos : 0 < ‖g‖ := lt_of_le_of_ne (norm_nonneg g) (Ne.symm hg)
  have hg2 : 0 < ‖g‖ ^ 2 := sq_pos_of_pos hgpos
  constructor
  · exact div_nonneg (sq_nonneg _) (le_of_lt hg2)
  · exact (div_le_one hg2).mpr (proj_resid_energy_le P hidem hsym g)

/-- BL-TCA 双通道归一化损失非负，且正权重下零当且仅当两通道均精确匹配。 -/
theorem bltca_loss_nonneg_zero_iff (a b zs zp ms mp : ℝ)
    (ha : 0 < a) (hb : 0 < b) :
    0 ≤ a * (zs - ms) ^ 2 + b * (zp - mp) ^ 2 ∧
    (a * (zs - ms) ^ 2 + b * (zp - mp) ^ 2 = 0 ↔ zs = ms ∧ zp = mp) := by
  have h1 : 0 ≤ a * (zs - ms) ^ 2 := mul_nonneg (le_of_lt ha) (sq_nonneg _)
  have h2 : 0 ≤ b * (zp - mp) ^ 2 := mul_nonneg (le_of_lt hb) (sq_nonneg _)
  refine ⟨add_nonneg h1 h2, ?_⟩
  constructor
  · intro hz
    have ha0 : a * (zs - ms) ^ 2 = 0 := by nlinarith
    have hb0 : b * (zp - mp) ^ 2 = 0 := by nlinarith
    have hsq1 : (zs - ms) ^ 2 = 0 := (mul_eq_zero.mp ha0).resolve_left (ne_of_gt ha)
    have hsq2 : (zp - mp) ^ 2 = 0 := (mul_eq_zero.mp hb0).resolve_left (ne_of_gt hb)
    have hz1 : zs - ms = 0 := sq_eq_zero_iff.mp hsq1
    have hz2 : zp - mp = 0 := sq_eq_zero_iff.mp hsq2
    exact ⟨sub_eq_zero.mp hz1, sub_eq_zero.mp hz2⟩
  · intro h
    rcases h with ⟨rfl, rfl⟩
    simp

/-- 双通道可分离：精确匹配对 `(ms,mp)` 是联合损失的全局最小值点，
且通道间相互无关（消解同一变量 P2 双目标冲突）。 -/
theorem bltca_dual_channel_separable (ws wp ms mp : ℝ)
    (hws : 0 ≤ ws) (hwp : 0 ≤ wp) :
    (∀ zs zp : ℝ, 0 ≤ ws * (zs - ms) ^ 2 + wp * (zp - mp) ^ 2) ∧
    (∀ zs zp : ℝ,
      ws * (ms - ms) ^ 2 + wp * (mp - mp) ^ 2
        ≤ ws * (zs - ms) ^ 2 + wp * (zp - mp) ^ 2) := by
  have hnn : ∀ zs zp : ℝ, 0 ≤ ws * (zs - ms) ^ 2 + wp * (zp - mp) ^ 2 := by
    intro zs zp
    exact add_nonneg (mul_nonneg hws (sq_nonneg _)) (mul_nonneg hwp (sq_nonneg _))
  refine ⟨hnn, ?_⟩
  intro zs zp
  have h := hnn zs zp
  norm_num
  exact h

/-- 单位迹尺度归一化对目标全局缩放不变：
`(c·e)²/(c²·α) = e²/α`（吸收 §2.2.276 迹与目标能量比例歧义）。 -/
theorem bltca_trace_metric_scale_invariance (e α c : ℝ) (hc : c ≠ 0) (hα : α ≠ 0) :
    (c * e) ^ 2 / (c ^ 2 * α) = e ^ 2 / α := by
  have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 hc
  field_simp [hc2, hα]

/-! ### §2.2.279 固定正交坐标分块双通道（OBDC）的有限代数脊柱

本组定理对应 `math/dev.md` §2.2.279。设 `Ps`、`Pp` 为互补正交投影
（`Ps` 自伴幂等、`Ps ∘ Pp = 0`、`Ps + Pp = I`），把共享池化向量空间分解为
两个固定正交坐标块。共享目标与私有目标分别落在 `range Ps`、`range Pp`；
两通道对 `z` 的二次损失梯度彼此正交，联合目标在全空间存在唯一精确解
`z* = Ps g + μ_pr` 的投影分块形式 `Ps g + Pp μ_pr`，且未覆盖的教师残差精确等于
`Pp (g - μ_pr)`。最后一条定理给出边界：`z` 空间梯度正交**不**自动推出
编码器参数梯度正交；仅当编码器 Jacobian 的转置像保持块分解时参数梯度才正交，
而任意非块保持 Jacobian 存在显式反例。 -/

/-- 互补正交投影的边界恒等式：`Pp Ps = 0`、`Ps Pp = 0`、`Ps + Pp = I`
且不同块内积为零。 -/
theorem obdc_orthogonal_complement_projections
    (Ps Pp : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪Ps x, y⟫_ℝ = ⟪x, Ps y⟫_ℝ)
    (hPidem : ∀ x, Ps (Ps x) = Ps x)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (hsum : ∀ x, Ps x + Pp x = x) :
    (∀ x, Pp (Ps x) = 0) ∧ (∀ x, Ps (Pp x) = 0) ∧
    (∀ x, Ps x + Pp x = x) ∧ (∀ x y, ⟪Ps x, Pp y⟫_ℝ = 0) := by
  have hPps : ∀ x, Pp (Ps x) = 0 := by
    intro x
    have h := hsum (Ps x)
    rw [hPidem x] at h
    have h0 : Ps x + 0 = Ps x := add_zero _
    exact add_left_cancel (h.trans h0.symm)
  refine ⟨hPps, hPcomp, hsum, ?_⟩
  intro x y
  rw [hPsym x (Pp y), hPcomp y, inner_zero_right]

/-- 全 `d` 坐标无剩余补空间：`‖x‖² = ‖Ps x‖² + ‖Pp x‖²`（互补正交分块）。 -/
theorem obdc_norm_split
    (Ps Pp : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪Ps x, y⟫_ℝ = ⟪x, Ps y⟫_ℝ)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (hsum : ∀ x, Ps x + Pp x = x) (x : E) :
    ‖x‖ ^ 2 = ‖Ps x‖ ^ 2 + ‖Pp x‖ ^ 2 := by
  have horth : ⟪Ps x, Pp x⟫_ℝ = 0 := by
    rw [hPsym x (Pp x), hPcomp x, inner_zero_right]
  have hx : Ps x + Pp x = x := hsum x
  conv_lhs => rw [← hx]
  exact norm_add_sq_of_orthogonal horth

/-- 双通道对 `z` 的梯度正交：任意权重与任意 `z, s, p` 下
`⟪a • Ps(Ps z - s), b • Pp(Pp z - p)⟫ = 0`（固定正交坐标分块消去 Z 空间交叉项）。 -/
theorem obdc_channel_gradients_orthogonal
    (Ps Pp : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪Ps x, y⟫_ℝ = ⟪x, Ps y⟫_ℝ)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (a b : ℝ) (z s p : E) :
    ⟪a • Ps (Ps z - s), b • Pp (Pp z - p)⟫_ℝ = 0 := by
  rw [inner_smul_left, inner_smul_right]
  have h0 : ⟪Ps (Ps z - s), Pp (Pp z - p)⟫_ℝ = 0 := by
    rw [hPsym (Ps z - s) (Pp (Pp z - p)), hPcomp (Pp z - p), inner_zero_right]
  rw [h0, mul_zero, mul_zero]

/-- 块内完全平方：目标 `s ∈ range Ps`、`p ∈ range Pp` 时，两通道损失在
`z = s + p` 处同时为零，且可写成 `a‖Ps(z-s-p)‖² + b‖Pp(z-s-p)‖²`。 -/
theorem obdc_complete_square
    (Ps Pp : E →L[ℝ] E)
    (hPidem : ∀ x, Ps (Ps x) = Ps x)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (hsum : ∀ x, Ps x + Pp x = x)
    (a b : ℝ) (z s p : E)
    (hs : Ps s = s) (hp : Pp p = p) :
    a * ‖Ps z - s‖ ^ 2 + b * ‖Pp z - p‖ ^ 2 =
      a * ‖Ps (z - (s + p))‖ ^ 2 + b * ‖Pp (z - (s + p))‖ ^ 2 := by
  have hPps : ∀ x, Pp (Ps x) = 0 := by
    intro x
    have h := hsum (Ps x)
    rw [hPidem x] at h
    have h0 : Ps x + 0 = Ps x := add_zero _
    exact add_left_cancel (h.trans h0.symm)
  have hPs_zero_p : Ps p = 0 := by
    simpa [hp] using hPcomp p
  have hPp_zero_s : Pp s = 0 := by
    have h := hPps s
    rw [hs] at h
    exact h
  have h1 : Ps z - s = Ps (z - (s + p)) := by
    rw [map_sub, map_add, hs, hPs_zero_p, add_zero]
  have h2 : Pp z - p = Pp (z - (s + p)) := by
    rw [map_sub, map_add, hPp_zero_s, hp, zero_add]
  rw [h1, h2]

/-- 正权重下联合目标在全空间有唯一全局最小值 `z* = s + p`（非负、零值点、唯一性）。 -/
theorem obdc_exact_solution_unique
    (Ps Pp : E →L[ℝ] E)
    (hPidem : ∀ x, Ps (Ps x) = Ps x)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (hsum : ∀ x, Ps x + Pp x = x)
    (a b : ℝ) (ha : 0 < a) (hb : 0 < b) (s p : E)
    (hs : Ps s = s) (hp : Pp p = p) :
    (∀ z : E, 0 ≤ a * ‖Ps z - s‖ ^ 2 + b * ‖Pp z - p‖ ^ 2) ∧
    (a * ‖Ps (s + p) - s‖ ^ 2 + b * ‖Pp (s + p) - p‖ ^ 2 = 0) ∧
    (∀ z : E, a * ‖Ps z - s‖ ^ 2 + b * ‖Pp z - p‖ ^ 2 = 0 → z = s + p) := by
  have hsq : ∀ z : E,
      a * ‖Ps z - s‖ ^ 2 + b * ‖Pp z - p‖ ^ 2 =
        a * ‖Ps (z - (s + p))‖ ^ 2 + b * ‖Pp (z - (s + p))‖ ^ 2 := by
    intro z
    exact obdc_complete_square Ps Pp hPidem hPcomp hsum a b z s p hs hp
  refine ⟨?_, ?_, ?_⟩
  · intro z
    rw [hsq z]
    exact add_nonneg (mul_nonneg (le_of_lt ha) (sq_nonneg _))
      (mul_nonneg (le_of_lt hb) (sq_nonneg _))
  · rw [hsq (s + p)]
    simp
  · intro z hz
    rw [hsq z] at hz
    have hp1 : 0 ≤ ‖Ps (z - (s + p))‖ ^ 2 := sq_nonneg _
    have hp2 : 0 ≤ ‖Pp (z - (s + p))‖ ^ 2 := sq_nonneg _
    have h1 : ‖Ps (z - (s + p))‖ ^ 2 = 0 := by nlinarith
    have h2 : ‖Pp (z - (s + p))‖ ^ 2 = 0 := by nlinarith
    have h1' : Ps (z - (s + p)) = 0 := by
      exact (norm_eq_zero).mp (sq_eq_zero_iff.mp h1)
    have h2' : Pp (z - (s + p)) = 0 := by
      exact (norm_eq_zero).mp (sq_eq_zero_iff.mp h2)
    have hsumd := hsum (z - (s + p))
    rw [h1', h2', add_zero] at hsumd
    exact sub_eq_zero.mp hsumd.symm

/-- OBDC 的搜索目标解：共享块拟合 `Ps g`、私有块拟合 `Pp μ`，唯一最小点为
`Ps g + Pp μ`（其中 `g` 为 stop-grad 教师坐标、`μ` 为同模态私有可预测目标）。 -/
theorem obdc_teacher_private_unique_min
    (Ps Pp : E →L[ℝ] E)
    (hPidem : ∀ x, Ps (Ps x) = Ps x)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (hsum : ∀ x, Ps x + Pp x = x)
    (a b : ℝ) (ha : 0 < a) (hb : 0 < b) (g μ : E) :
    (∀ z : E, 0 ≤ a * ‖Ps z - Ps g‖ ^ 2 + b * ‖Pp z - Pp μ‖ ^ 2) ∧
    (a * ‖Ps (Ps g + Pp μ) - Ps g‖ ^ 2 +
      b * ‖Pp (Ps g + Pp μ) - Pp μ‖ ^ 2 = 0) ∧
    (∀ z : E,
      a * ‖Ps z - Ps g‖ ^ 2 + b * ‖Pp z - Pp μ‖ ^ 2 = 0 →
        z = Ps g + Pp μ) := by
  have hPp_idem : ∀ x, Pp (Pp x) = Pp x := by
    intro x
    have h := hsum (Pp x)
    rw [hPcomp x, zero_add] at h
    exact h
  exact obdc_exact_solution_unique Ps Pp hPidem hPcomp hsum a b ha hb
    (Ps g) (Pp μ) (hPidem g) (hPp_idem μ)

/-- 被省略的不可预测残差精确等于 `Pp(g - μ)`：
`g - (Ps g + Pp μ) = Pp (g - μ)`。 -/
theorem obdc_residual_omission
    (Ps Pp : E →L[ℝ] E)
    (hsum : ∀ x, Ps x + Pp x = x)
    (g μ : E) :
    g - (Ps g + Pp μ) = Pp (g - μ) := by
  calc
    g - (Ps g + Pp μ) = (Ps g + Pp g) - (Ps g + Pp μ) := by rw [hsum g]
    _ = Pp g - Pp μ := by abel
    _ = Pp (g - μ) := by rw [map_sub]

/-- 参数级边界的充分条件：若 Jacobian 的转置像保持块分解
（`Ps (J J^* gp) = 0`）且共享梯度在 `range Ps`，则参数空间梯度正交。
一般情况见下一条反例。 -/
theorem obdc_param_grad_orthogonal_of_block_jacobian
    (Ps : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪Ps x, y⟫_ℝ = ⟪x, Ps y⟫_ℝ)
    {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]
    [CompleteSpace E]
    (J : F →L[ℝ] E) (gs gp : E)
    (hgs : Ps gs = gs)
    (hblock : Ps (J ((ContinuousLinearMap.adjoint J) gp)) = 0) :
    ⟪(ContinuousLinearMap.adjoint J) gs, (ContinuousLinearMap.adjoint J) gp⟫_ℝ = 0 := by
  rw [ContinuousLinearMap.adjoint_inner_left]
  have h1 : ⟪gs, J ((ContinuousLinearMap.adjoint J) gp)⟫_ℝ =
      ⟪Ps gs, J ((ContinuousLinearMap.adjoint J) gp)⟫_ℝ := by rw [hgs]
  rw [h1, hPsym gs (J ((ContinuousLinearMap.adjoint J) gp)), hblock, inner_zero_right]

/-- 参数级耦合反例：`E = ℝ²` 中正交向量 `e₀ ⟂ e₁` 经非块保持 Jacobian 的
转置拉回后内积为 `1 ≠ 0`。故 Z 空间梯度正交本身不足以声称端到端无参数耦合。 -/
abbrev obdcV2 := EuclideanSpace ℝ (Fin 2)
private def obdcE0 : obdcV2 := EuclideanSpace.single 0 1
private def obdcE1 : obdcV2 := EuclideanSpace.single 1 1
private def obdcShear : obdcV2 →L[ℝ] obdcV2 :=
  (EuclideanSpace.proj (0 : Fin 2)).smulRight (obdcE0 + obdcE1) +
  (EuclideanSpace.proj (1 : Fin 2)).smulRight obdcE1

theorem obdc_pullback_nonorthogonal_witness :
    ∃ J : obdcV2 →L[ℝ] obdcV2,
      ⟪obdcE0, obdcE1⟫_ℝ = 0 ∧
      ⟪(ContinuousLinearMap.adjoint J) obdcE0,
        (ContinuousLinearMap.adjoint J) obdcE1⟫_ℝ ≠ 0 := by
  refine ⟨ContinuousLinearMap.adjoint obdcShear, ?_, ?_⟩
  · simp [obdcE0, obdcE1, EuclideanSpace.inner_eq_star_dotProduct]
  · rw [ContinuousLinearMap.adjoint_adjoint]
    have h0 : obdcShear obdcE0 = obdcE0 + obdcE1 := by
      simp [obdcShear, obdcE0, obdcE1, EuclideanSpace.single]
    have h1 : obdcShear obdcE1 = obdcE1 := by
      simp [obdcShear, obdcE0, obdcE1, EuclideanSpace.single]
    rw [h0, h1]
    have hinner : ⟪obdcE0 + obdcE1, obdcE1⟫_ℝ = 1 := by
      simp [obdcE0, obdcE1, inner_add_left, EuclideanSpace.inner_eq_star_dotProduct]
    rw [hinner]
    norm_num

/-! ### §2.2.280 等权欧氏 OBDC 目标（E-OBDC）的有限代数脊柱

C852 诊断显示 §2.2.279 的单位迹归一化在 `α_pr ≪ α_sh` 时把私有块每单位欧氏
误差权重放大：`w_pr/w_sh = λ k α_sh /((d-k) α_pr) ≫ 1`。本组定理只形式化
E-OBDC 与迹归一化的精确代数关系、共享块锚定和目标残差恒等式；不形式化
优化收敛、泛化、语义/检索收益或参数级解耦（这些仍属实验/待证边界）。 -/

/-- 等权欧氏 OBDC 的全 d 目标距离等于两个正交坐标块距离平方和。 -/
theorem eobdc_euclidean_equals_blocks
    (Ps Pp : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪Ps x, y⟫_ℝ = ⟪x, Ps y⟫_ℝ)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (hsum : ∀ x, Ps x + Pp x = x) (z zstar : E) :
    ‖z - zstar‖ ^ 2 = ‖Ps (z - zstar)‖ ^ 2 + ‖Pp (z - zstar)‖ ^ 2 := by
  exact obdc_norm_split Ps Pp hPsym hPcomp hsum (z - zstar)

/-- E-OBDC 目标 `z* = Ps g + Pp μ` 的共享块精确锚定教师共享投影 `Ps g`。 -/
theorem eobdc_shared_block_exact
    (Ps Pp : E →L[ℝ] E)
    (hPidem : ∀ x, Ps (Ps x) = Ps x)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (g μ : E) :
    Ps (Ps g + Pp μ) = Ps g := by
  rw [map_add, hPidem g, hPcomp μ, add_zero]

/-- E-OBDC 目标相对全 d 教师锚的偏差只在私有补块：`z* - g = Pp(μ - g)`。 -/
theorem eobdc_anchor_residual_identity
    (Ps Pp : E →L[ℝ] E)
    (hsum : ∀ x, Ps x + Pp x = x)
    (g μ : E) :
    (Ps g + Pp μ) - g = Pp (μ - g) := by
  calc
    (Ps g + Pp μ) - g = (Ps g + Pp μ) - (Ps g + Pp g) := by rw [hsum g]
    _ = Pp μ - Pp g := by abel
    _ = Pp (μ - g) := by rw [map_sub]

/-- E-OBDC 目标偏差范数等于私有补块上的偏差范数。 -/
theorem eobdc_anchor_residual_norm_eq
    (Ps Pp : E →L[ℝ] E)
    (hsum : ∀ x, Ps x + Pp x = x)
    (g μ : E) :
    ‖(Ps g + Pp μ) - g‖ = ‖Pp (μ - g)‖ := by
  rw [eobdc_anchor_residual_identity Ps Pp hsum g μ]

/-- 两个坐标块取相同权重时，迹式损失退化为全 d 欧氏平方距离的同一常数倍。 -/
theorem eobdc_equal_block_weights_equiv_euclidean
    (Ps Pp : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪Ps x, y⟫_ℝ = ⟪x, Ps y⟫_ℝ)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (hsum : ∀ x, Ps x + Pp x = x) (c : ℝ) (z zstar : E) :
    c * ‖Ps (z - zstar)‖ ^ 2 + c * ‖Pp (z - zstar)‖ ^ 2 =
      c * ‖z - zstar‖ ^ 2 := by
  rw [eobdc_euclidean_equals_blocks Ps Pp hPsym hPcomp hsum z zstar]
  ring

/-- 迹归一化中私有块/共享块单位欧氏误差权重比：
`w_pr/w_sh = λ k α_sh /((d-k) α_pr)`；在正分母下 `w_pr > w_sh` 当且仅当
`λ k α_sh > (d-k) α_pr`。C852 的两模态实际权重比均约为 14.5（见 §2.2.280）。 -/
theorem eobdc_trace_weight_ratio
    (k dp ash apr lam : ℝ)
    (hk : 0 < k) (hdp : 0 < dp) (hash : 0 < ash) (hapr : 0 < apr) :
    (lam / (dp * apr)) / (1 / (k * ash)) = lam * k * ash / (dp * apr) ∧
    (1 / (k * ash) < lam / (dp * apr) ↔ dp * apr < lam * k * ash) := by
  have hdpapr : 0 < dp * apr := mul_pos hdp hapr
  have hkash : 0 < k * ash := mul_pos hk hash
  constructor
  · field_simp [ne_of_gt hdpapr, ne_of_gt hkash]
  · rw [div_lt_div_iff₀ hkash hdpapr]
    ring_nf

/-! ### §2.2.282 分块双查询语义池化（BSP-SAP）的有限代数脊柱

本组定理对应 `math/dev.md` §2.2.282。设固定正交投影 `Ps`、`Pp` 把 Z 分为
共享/私有互补块；共享分支与私有分支分别使用参数不相交的池化查询/线性头，
输出分别落在 `range Ps`、`range Pp`，合并为 `z = y_s + y_p`。范围严格限定为：

- 块内输出合并后的坐标读出精确等于分支坐标（无泄漏）；
- 两块误差平方满足 Pythagoras 分解（全目标欧氏损失等于两分支损失之和）；
- 块保持分支 Jacobian 的伴随会把另一块的输出梯度严格拉回为零；
- 两分支参数梯度分别只等于本块目标梯度（参数级解耦的充分构造）；
- 总头参数数 `k*D + (d-k)*D = d*D`（双查询只增加一个查询向量）。

不形式化：特征塔/注意力池化的表示能力、泛化、优化收敛、私有目标可学性、
语义/检索/source 收益、反坍缩、GPU/CPU 实测性能。 -/

/-- 块保持分支的伴随湮灭另一块梯度：若 `J` 的像全在 `range Pself`，
`g` 全在 `range Pother` 且 `Pself Pother = 0`，则 `J^* g = 0`。 -/
theorem bsp_branch_grad_kills_other_block
    (Pself Pother : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪Pself x, y⟫_ℝ = ⟪x, Pself y⟫_ℝ)
    (hPcomp : ∀ x, Pself (Pother x) = 0)
    {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]
    [CompleteSpace E]
    (J : F →L[ℝ] E)
    (hJ : ∀ x, Pself (J x) = J x) (g : E) (hg : Pother g = g) :
    (ContinuousLinearMap.adjoint J) g = 0 := by
  have hPself_zero : Pself g = 0 := by
    have h := hPcomp g
    rwa [hg] at h
  have horth : ∀ x : F, ⟪(ContinuousLinearMap.adjoint J) g, x⟫_ℝ = 0 := by
    intro x
    rw [ContinuousLinearMap.adjoint_inner_left]
    have h1 : ⟪J x, g⟫_ℝ = 0 := by
      have h := hPsym (J x) g
      rw [hJ, hPself_zero, inner_zero_right] at h
      exact h
    rw [real_inner_comm]
    exact h1
  have hself : ⟪(ContinuousLinearMap.adjoint J) g,
      (ContinuousLinearMap.adjoint J) g⟫_ℝ = 0 :=
    horth ((ContinuousLinearMap.adjoint J) g)
  exact inner_self_eq_zero.mp hself

/-- BSP 固定块读出：共享分支输出 `ys∈range Ps`、私有分支输出 `yp∈range Pp` 时，
合并 `z = ys + yp` 的两个块读出精确等于分支坐标（无跨块泄漏）。 -/
theorem bsp_block_combine_readout
    (Ps Pp : E →L[ℝ] E)
    (hPidem : ∀ x, Ps (Ps x) = Ps x)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (hsum : ∀ x, Ps x + Pp x = x)
    (ys yp : E) (hys : Ps ys = ys) (hyp : Pp yp = yp) :
    Ps (ys + yp) = ys ∧ Pp (ys + yp) = yp := by
  have hPp_idem : ∀ x, Pp (Pp x) = Pp x := by
    intro x
    have h := hsum (Pp x)
    rw [hPcomp x, zero_add] at h
    exact h
  have hPps : ∀ x, Pp (Ps x) = 0 := by
    intro x
    have h := hsum (Ps x)
    rw [hPidem x] at h
    have h0 : Ps x + 0 = Ps x := add_zero _
    exact add_left_cancel (h.trans h0.symm)
  have hPp_zero_ys : Pp ys = 0 := by
    have h := hPps ys
    rwa [hys] at h
  have hPs_zero_yp : Ps yp = 0 := by
    have h := hPcomp yp
    rwa [hyp] at h
  constructor
  · rw [map_add, hys, hPs_zero_yp, add_zero]
  · rw [map_add, hPp_zero_ys, hyp, zero_add]

/-- 分块误差 Pythagoras：当 `ys,s` 在共享块、`yp,p` 在私有块时，
`‖(ys+yp)-(s+p)‖² = ‖ys-s‖² + ‖yp-p‖²`（全目标欧氏损失可精确拆为分支损失）。 -/
theorem bsp_block_error_split
    (Ps Pp : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪Ps x, y⟫_ℝ = ⟪x, Ps y⟫_ℝ)
    (_hPidem : ∀ x, Ps (Ps x) = Ps x)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (_hsum : ∀ x, Ps x + Pp x = x)
    (ys yp s p : E)
    (hys : Ps ys = ys) (hss : Ps s = s)
    (hyp : Pp yp = yp) (hpp : Pp p = p) :
    ‖(ys + yp) - (s + p)‖ ^ 2 = ‖ys - s‖ ^ 2 + ‖yp - p‖ ^ 2 := by
  have hPs_res : Ps (ys - s) = ys - s := by
    rw [map_sub, hys, hss]
  have hPp_res : Pp (yp - p) = yp - p := by
    rw [map_sub, hyp, hpp]
  have hPs_zero_priv : Ps (yp - p) = 0 := by
    have h := hPcomp (yp - p)
    rwa [hPp_res] at h
  have horth : ⟪ys - s, yp - p⟫_ℝ = 0 := by
    have h1 : ⟪Ps (ys - s), yp - p⟫_ℝ =
        ⟪ys - s, Ps (yp - p)⟫_ℝ := hPsym (ys - s) (yp - p)
    rw [hPs_res, hPs_zero_priv, inner_zero_right] at h1
    exact h1
  have hdecomp : (ys + yp) - (s + p) = (ys - s) + (yp - p) := by
    abel
  rw [hdecomp]
  exact norm_add_sq_of_orthogonal horth

/-- 分块欧氏损失等于分支损失之和（读出精确消去跨块项）。 -/
theorem bsp_block_loss_eq_branch_loss
    (Ps Pp : E →L[ℝ] E)
    (hPidem : ∀ x, Ps (Ps x) = Ps x)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (hsum : ∀ x, Ps x + Pp x = x)
    (a b : ℝ) (ys yp s p : E)
    (hys : Ps ys = ys) (hyp : Pp yp = yp) :
    a * ‖Ps (ys + yp) - s‖ ^ 2 + b * ‖Pp (ys + yp) - p‖ ^ 2 =
      a * ‖ys - s‖ ^ 2 + b * ‖yp - p‖ ^ 2 := by
  obtain ⟨h1, h2⟩ :=
    bsp_block_combine_readout Ps Pp hPidem hPcomp hsum ys yp hys hyp
  rw [h1, h2]

/-- 参数级解耦的充分构造：共享/私有分支 Jacobian 的像分别保持在 `range Ps`/`range Pp` 时，
共享分支对私有块梯度的伴随拉回严格为零，私有分支对共享块梯度也严格为零。 -/
theorem bsp_block_param_grad_decoupled
    (Ps Pp : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪Ps x, y⟫_ℝ = ⟪x, Ps y⟫_ℝ)
    (hPidem : ∀ x, Ps (Ps x) = Ps x)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (hsum : ∀ x, Ps x + Pp x = x)
    {Fs Fp : Type*}
    [NormedAddCommGroup Fs] [InnerProductSpace ℝ Fs] [CompleteSpace Fs]
    [NormedAddCommGroup Fp] [InnerProductSpace ℝ Fp] [CompleteSpace Fp]
    [CompleteSpace E]
    (Js : Fs →L[ℝ] E) (Jp : Fp →L[ℝ] E)
    (hJs : ∀ x, Ps (Js x) = Js x) (hJp : ∀ x, Pp (Jp x) = Jp x)
    (gs gp : E) (hgs : Ps gs = gs) (hgp : Pp gp = gp) :
    (ContinuousLinearMap.adjoint Js) gp = 0 ∧
    (ContinuousLinearMap.adjoint Jp) gs = 0 := by
  have hPps : ∀ x, Pp (Ps x) = 0 := by
    intro x
    have h := hsum (Ps x)
    rw [hPidem x] at h
    have h0 : Ps x + 0 = Ps x := add_zero _
    exact add_left_cancel (h.trans h0.symm)
  have hPp_sym : ∀ x y, ⟪Pp x, y⟫_ℝ = ⟪x, Pp y⟫_ℝ := by
    intro x y
    have hx : Pp x = x - Ps x := by
      calc
        Pp x = (Ps x + Pp x) - Ps x := by abel
        _ = x - Ps x := by rw [hsum x]
    have hy : Pp y = y - Ps y := by
      calc
        Pp y = (Ps y + Pp y) - Ps y := by abel
        _ = y - Ps y := by rw [hsum y]
    calc
      ⟪Pp x, y⟫_ℝ = ⟪x - Ps x, y⟫_ℝ := by rw [hx]
      _ = ⟪x, y⟫_ℝ - ⟪Ps x, y⟫_ℝ := by rw [inner_sub_left]
      _ = ⟪x, y⟫_ℝ - ⟪x, Ps y⟫_ℝ := by rw [hPsym x y]
      _ = ⟪x, y - Ps y⟫_ℝ := by rw [inner_sub_right]
      _ = ⟪x, Pp y⟫_ℝ := by rw [hy]
  constructor
  · exact bsp_branch_grad_kills_other_block Ps Pp hPsym hPcomp Js hJs gp hgp
  · exact bsp_branch_grad_kills_other_block Pp Ps hPp_sym hPps Jp hJp gs hgs

/-- 合成输出梯度 `g = gs + gp`（`gs∈range Ps`、`gp∈range Pp`）下，两分支参数梯度
分别精确等于本块输出梯度经伴随拉回的结果。 -/
theorem bsp_param_grad_only_own_block
    (Ps Pp : E →L[ℝ] E)
    (hPsym : ∀ x y, ⟪Ps x, y⟫_ℝ = ⟪x, Ps y⟫_ℝ)
    (hPidem : ∀ x, Ps (Ps x) = Ps x)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (hsum : ∀ x, Ps x + Pp x = x)
    {Fs Fp : Type*}
    [NormedAddCommGroup Fs] [InnerProductSpace ℝ Fs] [CompleteSpace Fs]
    [NormedAddCommGroup Fp] [InnerProductSpace ℝ Fp] [CompleteSpace Fp]
    [CompleteSpace E]
    (Js : Fs →L[ℝ] E) (Jp : Fp →L[ℝ] E)
    (hJs : ∀ x, Ps (Js x) = Js x) (hJp : ∀ x, Pp (Jp x) = Jp x)
    (g gs gp : E) (hgs : Ps gs = gs) (hgp : Pp gp = gp) (hg : g = gs + gp) :
    (ContinuousLinearMap.adjoint Js) g = (ContinuousLinearMap.adjoint Js) gs ∧
    (ContinuousLinearMap.adjoint Jp) g = (ContinuousLinearMap.adjoint Jp) gp := by
  obtain ⟨h1, h2⟩ := bsp_block_param_grad_decoupled Ps Pp hPsym hPidem
    hPcomp hsum Js Jp hJs hJp gs gp hgs hgp
  constructor
  · rw [hg, map_add, h1, add_zero]
  · rw [hg, map_add, h2, zero_add]

/-- 双分支线性头总参数数等于单头：`k*D + (d-k)*D = d*D`；
分块查询只额外增加一个长度为 `D` 的查询向量。 -/
theorem bsp_param_count_identity (k d D : ℕ) (hk : k ≤ d) :
    k * D + (d - k) * D = d * D := by
  rw [← add_mul, Nat.add_sub_of_le hk]

/-! ### §2.2.283 私有分支最小二乘幅度校准（CAS-BSP）的标量最优性脊柱

本组定理对应 `math/dev.md` §2.2.283。范围严格限定为：给定原始私有预测 `y`
与固定目标 `p` 的标量汇总量 `P=‖y‖²`、`C=<y,p>`、`T=‖p‖²`，标量收缩
`y_s=s·y` 的残差 `R(s)=s²P-2sC+T` 的配方、最优收缩因子 `s*=C/P`、
相对零输出比、未校准失败条件与相对改善恒等式；以及任意私有标量缩放不改变
共享块读出的块保持恒等式。不形式化：统计量由有限训练样本/EMA 估计的误差、
在线因果校准的收敛、优化动力学、语义检索/泛化/反坍缩/source 收益。 -/

/-- 标量收缩下私有块残差 `R(s)=s²P-2sC+T`（`P=‖y‖², C=<y,p>, T=‖p‖²`）。 -/
noncomputable def casResidual (s P C T : ℝ) : ℝ :=
  s ^ 2 * P - 2 * s * C + T

/-- 零输出基线残差 `R(0)=T`。 -/
theorem cas_residual_zero (P C T : ℝ) :
    casResidual 0 P C T = T := by
  simp [casResidual]

/-- 配方恒等式：`R(s)=P(s-C/P)²+T-C²/P`（`P≠0`）。 -/
theorem cas_complete_square (s P C T : ℝ) (hP : P ≠ 0) :
    casResidual s P C T = P * (s - C / P) ^ 2 + (T - C ^ 2 / P) := by
  unfold casResidual
  field_simp [hP]
  ring

/-- 最优收缩因子 `s*=C/P` 的最小残差为 `T-C²/P`，且任意 `s` 的残差差为
`P(s-C/P)²`（`P>0`）。 -/
theorem cas_optimal_scale (s P C T : ℝ) (hP : P > 0) :
    casResidual s P C T - (T - C ^ 2 / P) = P * (s - C / P) ^ 2 := by
  have h := cas_complete_square s P C T (ne_of_gt hP)
  linarith

/-- 最优收缩不差于零输出：`T-C²/P≤T`，且等号当且仅当 `C=0`（`P>0`）。 -/
theorem cas_optimal_le_zero (P C T : ℝ) (hP : P > 0) :
    T - C ^ 2 / P ≤ T ∧ (T - C ^ 2 / P = T ↔ C = 0) := by
  have hq : 0 ≤ C ^ 2 / P := div_nonneg (sq_nonneg C) (le_of_lt hP)
  constructor
  · linarith
  · constructor
    · intro h
      have hc2 : C ^ 2 / P = 0 := by linarith
      have hc2' : C ^ 2 = 0 := by
        rcases div_eq_zero_iff.mp hc2 with h | h
        · exact h
        · exact absurd h (ne_of_gt hP)
      exact sq_eq_zero_iff.mp hc2'
    · intro h
      simp [h]

/-- 相对零输出比：在最优 `s=C/P` 时 `R(s)/T=1-C²/(PT)`（`P,T>0`）。 -/
theorem cas_relative_zero_optimal (P C T : ℝ) (hP : P > 0) (hT : T > 0) :
    casResidual (C / P) P C T / T = 1 - C ^ 2 / (P * T) := by
  unfold casResidual
  field_simp [ne_of_gt hP, ne_of_gt hT]
  ring

/-- 未校准 `s=1` 相对零输出失败（`R(1)>T`）当且仅当 `P>2C`。 -/
theorem cas_unshrunk_worse_than_zero_iff (P C T : ℝ) :
    casResidual 1 P C T > T ↔ P > 2 * C := by
  unfold casResidual
  constructor <;> intro h <;> linarith

/-- 收缩相对未校准的残差改善：`R(1)-R(C/P)=(P-C)²/P≥0`（`P>0`），等号
当且仅当 `P=C`。 -/
theorem cas_shrink_improves_unshrunk (P C T : ℝ) (hP : P > 0) :
    casResidual 1 P C T - casResidual (C / P) P C T = (P - C) ^ 2 / P ∧
    0 ≤ (P - C) ^ 2 / P := by
  constructor
  · unfold casResidual
    field_simp [ne_of_gt hP]
    ring
  · exact div_nonneg (sq_nonneg (P - C)) (le_of_lt hP)

/-- 收缩因子位于 `(0,1]`（当 `0<C≤P`）。 -/
theorem cas_scale_range (P C : ℝ) (hP : 0 < P) (hC0 : 0 < C) (hCP : C ≤ P) :
    0 < C / P ∧ C / P ≤ 1 := by
  constructor
  · exact div_pos hC0 hP
  · rw [div_le_one hP]
    exact hCP

/-- 任意私有标量缩放 `s` 不改变共享块读出、私有块仅按 `s` 等比缩放。 -/
theorem cas_shared_readout_invariant_under_private_scale
    (Ps Pp : E →L[ℝ] E)
    (hPidem : ∀ x, Ps (Ps x) = Ps x)
    (hPcomp : ∀ x, Ps (Pp x) = 0)
    (hsum : ∀ x, Ps x + Pp x = x)
    (ys yp : E) (s : ℝ) (hys : Ps ys = ys) (hyp : Pp yp = yp) :
    Ps (ys + s • yp) = ys ∧ Pp (ys + s • yp) = s • yp := by
  have hsp : Pp (s • yp) = s • yp := by
    rw [map_smul, hyp]
  exact bsp_block_combine_readout Ps Pp hPidem hPcomp hsum ys (s • yp) hys hsp

/-! ### §2.2.284 解耦校准私有分支（DC-BSP）的有限代数脊柱

本组定理对应 `math/dev.md` §2.2.284（C860 CAS 失败只读诊断后的候选）：
把私有分支的**输出幅度校准**（detach 标量 `s` 仅作用于前向 `z`）与
**表征学习目标**（原始私有坐标上的平方损失）分离。范围严格限定为欧氏空间
中的有限代数与一阶方向导数：

- 原始私有损失 `½‖y-p‖²=0 ↔ y=p`，且沿 y 的径向梯度为 `2(‖y‖²-<y,p>)`，
  在 `‖y‖²=<y,p>` 时为零（尺度被损失唯一确定）；
- 校准后残差 `‖s y-p‖²` 在 OLS `s=<y,p>/‖y‖²` 时等于 `‖p‖²-<y,p>²/‖y‖²`
  （≤零基线，等号 iff `<y,p>=0`；残差只依赖方向相关）；
- 校准后方向导数 `2s<s y-p,δ>` 含因子 `s`，`s=0` 时为零，且在 OLS 标量处
  径向导数 `<s y-p,y>=0`（径向学习信号消失）；原始损失方向导数
  `2<y-p,δ>` 不含 `s`；
- OLS 校准输出 `s*(θ y)·(θ y)` 对任意 `θ≠0` 与 `s*(y)·y` 相同（标量 OLS
  只识别方向、不识别原始幅度，故需 raw-space 损失确定尺度）。

不形式化：有限样本/EMA 统计误差、Adam/全局梯度裁剪下的优化动力学、泛化、
语义/来源/反坍缩/GPU 收益，也不把 DN 输出与网络参数链式法则的细节当作
已证明结论。 -/

/-- §2.2.284：原始私有空间平方损失 `½‖y-p‖²`（省略统一维度因子）。 -/
noncomputable def decRawLoss (y p : E) : ℝ :=
  (1 / 2 : ℝ) * ‖y - p‖ ^ 2

/-- 原始私有损失关于预测 `y` 沿方向 `δ` 的一阶方向导数系数
`d/dt ½‖(y+tδ)-p‖²|₀ = 2<y-p,δ>`。 -/
noncomputable def decRawDirDeriv (y p δ : E) : ℝ :=
  2 * ⟪y - p, δ⟫_ℝ

/-- 校准后私有损失 `½‖s y-p‖²` 关于预测 `y` 沿方向 `δ` 的方向导数
`2s<s y-p,δ>`（`s` 为 detached 标量快照时它仍经预测乘子出现）。 -/
noncomputable def decCalibratedDirDeriv (s : ℝ) (y p δ : E) : ℝ :=
  2 * s * ⟪s • y - p, δ⟫_ℝ

/-- 原始损失非负且零点恰为 `y=p`。 -/
theorem dec_raw_loss_zero_iff (y p : E) :
    decRawLoss y p = 0 ↔ y = p := by
  unfold decRawLoss
  constructor
  · intro h
    have hsq : ‖y - p‖ ^ 2 = 0 := by linarith
    have hn : ‖y - p‖ = 0 := sq_eq_zero_iff.mp hsq
    exact sub_eq_zero.mp (norm_eq_zero.mp hn)
  · intro h
    simp [h]

/-- 原始私有损失沿预测本身的径向方向导数：
`d/dt ½‖(y+t y)-p‖²|₀ = 2(‖y‖²-<y,p>)`。 -/
theorem dec_raw_radial_grad_eq (y p : E) :
    decRawDirDeriv y p y = 2 * (‖y‖ ^ 2 - ⟪y, p⟫_ℝ) := by
  unfold decRawDirDeriv
  rw [inner_sub_left, real_inner_self_eq_norm_sq, real_inner_comm p y]

/-- 原始损失径向梯度为零当且仅当 `‖y‖²=<y,p>`（幅度与目标对齐）。 -/
theorem dec_raw_radial_grad_zero_iff (y p : E) :
    decRawDirDeriv y p y = 0 ↔ ⟪y, p⟫_ℝ = ‖y‖ ^ 2 := by
  rw [dec_raw_radial_grad_eq]
  constructor <;> intro h <;> linarith

/-- 校准后私有损失方向导数的因子分解：
`2s<s y-p,δ> = 2s²<y,δ> - 2s<p,δ>`；梯度显含因子 `s`。 -/
theorem dec_calibrated_dirderiv_factor (s : ℝ) (y p δ : E) :
    decCalibratedDirDeriv s y p δ =
      2 * s ^ 2 * ⟪y, δ⟫_ℝ - 2 * s * ⟪p, δ⟫_ℝ := by
  unfold decCalibratedDirDeriv
  rw [inner_sub_left, real_inner_smul_left]
  ring

/-- `s=0` 时校准后损失方向导数为零（输出缩放会压掉学习信号）。 -/
theorem dec_calibrated_dirderiv_zero_of_s_zero (y p δ : E) :
    decCalibratedDirDeriv 0 y p δ = 0 := by
  simp [decCalibratedDirDeriv]

/-- 在校准 OLS 标量 `s=<y,p>/‖y‖²` 处，校准后损失沿预测 y 的径向
方向导数为零（径向学习信号消失；包络定理的有限代数形式）。 -/
theorem dec_calibrated_radial_grad_ols_zero
    (y p : E) (hP : ‖y‖ ^ 2 ≠ 0) :
    decCalibratedDirDeriv (⟪y, p⟫_ℝ / ‖y‖ ^ 2) y p y = 0 := by
  rw [dec_calibrated_dirderiv_factor]
  rw [real_inner_self_eq_norm_sq, real_inner_comm p y]
  field_simp [hP]
  ring

/-- 校准输出在 OLS 标量处的残差：
`‖(C/P) y-p‖² = ‖p‖² - C²/P = T - C²/P`（`P=‖y‖²,C=<y,p>`）。 -/
theorem dec_calibrated_residual_ols_eq
    (y p : E) (hP : ‖y‖ ^ 2 ≠ 0) :
    ‖(⟪y, p⟫_ℝ / ‖y‖ ^ 2) • y - p‖ ^ 2 =
      ‖p‖ ^ 2 - (⟪y, p⟫_ℝ) ^ 2 / ‖y‖ ^ 2 := by
  rw [← real_inner_self_eq_norm_sq]
  simp only [inner_sub_left, inner_sub_right, real_inner_smul_left,
    real_inner_smul_right]
  rw [real_inner_self_eq_norm_sq y, real_inner_self_eq_norm_sq p,
      real_inner_comm p y]
  field_simp [hP]
  ring

/-- OLS 校准输出对原始预测的整体缩放 `θ≠0` 不变：`(C_θ/P_θ)·(θ y)
= (C/P)·y`（`C_θ=<θ y,p>`, `P_θ=‖θ y‖²`）。即校准标量只识别方向、
不识别原始幅度；需要 raw-space 损失确定尺度。 -/
theorem dec_ols_calibrated_output_scale_invariant
    (y p : E) (θ : ℝ) (hθ : θ ≠ 0) (hP : ‖y‖ ^ 2 ≠ 0) :
    (⟪θ • y, p⟫_ℝ / ‖θ • y‖ ^ 2) • (θ • y) =
      (⟪y, p⟫_ℝ / ‖y‖ ^ 2) • y := by
  have hnormθ : ‖θ • y‖ ^ 2 = θ ^ 2 * ‖y‖ ^ 2 := by
    rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  have hinnerθ : ⟪θ • y, p⟫_ℝ = θ * ⟪y, p⟫_ℝ := by
    rw [real_inner_smul_left]
  rw [hnormθ, hinnerθ, smul_smul]
  have hscalar :
      (θ * ⟪y, p⟫_ℝ / (θ ^ 2 * ‖y‖ ^ 2)) * θ =
        ⟪y, p⟫_ℝ / ‖y‖ ^ 2 := by
    field_simp [hθ, hP]
  rw [hscalar]

/-! ### §2.2.281 条件 dropout 嵌套残差分解（CD-NRD）的有限代数脊柱

本段把 §2.2.281 的 DEV 命题清单形式化。范围严格限定为：
- 抽象内积空间上的正交投影代数（嵌套、增量投影、Pythagoras、两条链式分解、交互项、连续谱界）；
- 二维欧氏空间显式投影给出的交互项正/负符号见证与非嵌套单调性反例；
- 抖动/自证不动点的离散玩具反例；
- 有限混合无偏性的纯求和恒等式。

不形式化：条件期望投影的存在/构造、估计量一致性、mask 方差、高维有限样本率、优化收敛、反坍缩、decoder 语义收益与 GPU 性能。
-/

/-- 正交投影的代数公理（自伴 + 幂等；不对应条件期望估计的存在性/一致性）。 -/
def IsOrthProj (P : E →L[ℝ] E) : Prop :=
  (∀ x, P (P x) = P x) ∧ (∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ)

/-- 条件 `P` 下的残差能量 `r_P(x)=‖x-P x‖²`。 -/
noncomputable def residualEnergy (P : E →L[ℝ] E) (x : E) : ℝ :=
  ‖x - P x‖ ^ 2

/-- 嵌套投影 `P ≤ Q` 的增量可预测能量 `g_{Q|P}(x)=‖Q x-P x‖²`。 -/
noncomputable def incrementEnergy (P Q : E →L[ℝ] E) (x : E) : ℝ :=
  ‖Q x - P x‖ ^ 2

/-- 嵌套残差能量差（可预测增量）`r_P(x)-r_Q(x)`。 -/
noncomputable def predictabilityGain (P Q : E →L[ℝ] E) (x : E) : ℝ :=
  residualEnergy P x - residualEnergy Q x

/-- 归一化分辨率可预测性曲线值 `ρ_P(x)=‖P x‖²/‖x‖²`（`x=0` 时按 Lean 除法取 0）。 -/
noncomputable def predictabilityRatio (P : E →L[ℝ] E) (x : E) : ℝ :=
  ‖P x‖ ^ 2 / ‖x‖ ^ 2

/-- 残差 `x-Px` 与投影范围正交（投影残差性质）。 -/
lemma proj_residual_orthogonal (P : E →L[ℝ] E) (hP : IsOrthProj P) (x y : E) :
    ⟪x - P x, P y⟫_ℝ = 0 := by
  rw [inner_sub_left]
  have h2 : ⟪P x, P y⟫_ℝ = ⟪x, P y⟫_ℝ := by
    calc
      ⟪P x, P y⟫_ℝ = ⟪x, P (P y)⟫_ℝ := by rw [hP.2 x (P y)]
      _ = ⟪x, P y⟫_ℝ := by rw [hP.1 y]
  rw [h2, sub_self]

/-- §9 命题 1：若 `P_A ≤ P_B`（`P_A P_B=P_A`），则对称地也有 `P_B P_A=P_A`。 -/
theorem cond_exp_projection_nested (PA PB : E →L[ℝ] E)
    (hPA : IsOrthProj PA) (hPB : IsOrthProj PB)
    (hPAPB : ∀ x, PA (PB x) = PA x) :
    (∀ x, PB (PA x) = PA x) ∧ (∀ x, PA (PB x) = PA x) := by
  refine ⟨?_, hPAPB⟩
  intro x
  have hinner : ∀ y, ⟪PB (PA x), y⟫_ℝ = ⟪PA x, y⟫_ℝ := by
    intro y
    calc
      ⟪PB (PA x), y⟫_ℝ = ⟪PA x, PB y⟫_ℝ := hPB.2 (PA x) y
      _ = ⟪x, PA (PB y)⟫_ℝ := hPA.2 x (PB y)
      _ = ⟪x, PA y⟫_ℝ := by rw [hPAPB y]
      _ = ⟪PA x, y⟫_ℝ := (hPA.2 x y).symm
  have hzero : ⟪PB (PA x) - PA x, PB (PA x) - PA x⟫_ℝ = 0 := by
    rw [inner_sub_left, hinner (PB (PA x) - PA x), sub_self]
  exact sub_eq_zero.mp (inner_self_eq_zero.mp hzero)

/-- §9 命题 2：嵌套下增量投影 `P_B-P_A` 是正交投影（幂等且自伴）。 -/
theorem increment_projection_idempotent (PA PB : E →L[ℝ] E)
    (hPA : IsOrthProj PA) (hPB : IsOrthProj PB)
    (hPAPB : ∀ x, PA (PB x) = PA x) :
    IsOrthProj (PB - PA) := by
  have hPBPA : ∀ x, PB (PA x) = PA x :=
    (cond_exp_projection_nested PA PB hPA hPB hPAPB).1
  constructor
  · intro x
    have hx : (PB - PA) x = PB x - PA x := by simp only [sub_apply]
    calc
      (PB - PA) ((PB - PA) x)
          = (PB - PA) (PB x - PA x) := by rw [hx]
      _ = PB (PB x - PA x) - PA (PB x - PA x) := by simp only [sub_apply]
      _ = (PB (PB x) - PB (PA x)) - (PA (PB x) - PA (PA x)) := by
        rw [map_sub, map_sub]
      _ = PB x - PA x := by
        rw [hPB.1 x, hPBPA x, hPAPB x, hPA.1 x]
        abel
      _ = (PB - PA) x := by simp only [sub_apply]
  · intro x y
    simp only [sub_apply]
    rw [inner_sub_left, inner_sub_right, hPB.2 x y, hPA.2 x y]

/-- §9 命题 3：嵌套残差 Pythagoras 恒等式与增量非负。 -/
theorem nested_residual_pythagoras (PA PB : E →L[ℝ] E)
    (hPA : IsOrthProj PA) (hPB : IsOrthProj PB)
    (hPAPB : ∀ x, PA (PB x) = PA x) (x : E) :
    residualEnergy PA x = residualEnergy PB x + incrementEnergy PA PB x := by
  have hPBPA : ∀ x, PB (PA x) = PA x :=
    (cond_exp_projection_nested PA PB hPA hPB hPAPB).1
  have hv : PB (x - PA x) = PB x - PA x := by
    rw [map_sub, hPBPA x]
  have hinner : ⟪x - PB x, PB x - PA x⟫_ℝ = 0 := by
    rw [← hv]
    exact proj_residual_orthogonal PB hPB x (x - PA x)
  have hsum : x - PA x = (x - PB x) + (PB x - PA x) := by abel
  unfold residualEnergy incrementEnergy
  rw [hsum]
  exact norm_add_sq_of_orthogonal hinner

theorem incrementEnergy_nonneg (P Q : E →L[ℝ] E) (x : E) :
    0 ≤ incrementEnergy P Q x := by
  unfold incrementEnergy
  exact sq_nonneg _

/-- §9 命题 6：单点增量能量为零当且仅当两条件投影在该点相等（不声称“无信息”）。 -/
theorem incrementEnergy_eq_zero_iff (P Q : E →L[ℝ] E) (x : E) :
    incrementEnergy P Q x = 0 ↔ Q x = P x := by
  unfold incrementEnergy
  rw [sq_eq_zero_iff, norm_eq_zero, sub_eq_zero]

theorem predictabilityGain_nonneg (PA PB : E →L[ℝ] E)
    (hPA : IsOrthProj PA) (hPB : IsOrthProj PB)
    (hPAPB : ∀ x, PA (PB x) = PA x) (x : E) :
    0 ≤ predictabilityGain PA PB x := by
  unfold predictabilityGain
  have h := nested_residual_pythagoras PA PB hPA hPB hPAPB x
  have hnn : 0 ≤ incrementEnergy PA PB x := incrementEnergy_nonneg PA PB x
  linarith

/-- §9 命题 4：两条链式分解恒等（总可预测/残差与加入顺序无关）。 -/
theorem two_chain_identity (P0 Pm Po Pj : E →L[ℝ] E) (x : E) :
    predictabilityGain P0 Po x + predictabilityGain Po Pj x =
      predictabilityGain P0 Pm x + predictabilityGain Pm Pj x := by
  unfold predictabilityGain
  ring

/-- §9 命题 10：总可预测能量等于任一链式的两段增量之和。 -/
theorem pythagoras_order_invariance (P0 Pm Po Pj : E →L[ℝ] E) (x : E) :
    (residualEnergy P0 x - residualEnergy Pj x =
      predictabilityGain P0 Pm x + predictabilityGain Pm Pj x) ∧
    (residualEnergy P0 x - residualEnergy Pj x =
      predictabilityGain P0 Po x + predictabilityGain Po Pj x) := by
  constructor <;> { unfold predictabilityGain; ring }

/-- 交互/协同项 `ι = g_{o|m} - g_o`。 -/
noncomputable def interactionTerm (P0 Pm Po Pj : E →L[ℝ] E) (x : E) : ℝ :=
  predictabilityGain Pm Pj x - predictabilityGain P0 Po x

/-- §9 命题 5（代数部分）：`ι = g_{o|m}-g_o = g_{m|o}-g_m`。 -/
theorem interaction_identity (P0 Pm Po Pj : E →L[ℝ] E) (x : E) :
    interactionTerm P0 Pm Po Pj x =
      predictabilityGain Po Pj x - predictabilityGain P0 Pm x := by
  unfold interactionTerm predictabilityGain
  ring

/-- §9 命题 7（嵌套不等式）：嵌套条件下可预测性谱 `ρ` 落在 `[0,1]` 且单调。 -/
theorem resolution_profile_bounds (PA PB : E →L[ℝ] E)
    (hPA : IsOrthProj PA) (hPB : IsOrthProj PB)
    (hPAPB : ∀ x, PA (PB x) = PA x) {x : E} (hx : x ≠ 0) :
    0 ≤ predictabilityRatio PA x ∧
    predictabilityRatio PA x ≤ predictabilityRatio PB x ∧
    predictabilityRatio PB x ≤ 1 := by
  have hnorm : 0 < ‖x‖ := norm_pos_iff.mpr hx
  have hsq : 0 < ‖x‖ ^ 2 := sq_pos_of_pos hnorm
  have h1 : ‖PA x‖ ^ 2 ≤ ‖PB x‖ ^ 2 := by
    have h := context_increment_energy_eq PA PB hPA.2 hPA.1 hPAPB x
    have hnn : 0 ≤ ‖PB x - PA x‖ ^ 2 := sq_nonneg _
    linarith
  have h2 : ‖PB x‖ ^ 2 ≤ ‖x‖ ^ 2 := by
    have hle := norm_proj_le PB hPB.1 hPB.2 x
    exact pow_le_pow_left₀ (norm_nonneg _) hle 2
  unfold predictabilityRatio
  refine ⟨div_nonneg (sq_nonneg _) hsq.le, ?_, ?_⟩
  · exact div_le_div_of_nonneg_right h1 hsq.le
  · calc
      ‖PB x‖ ^ 2 / ‖x‖ ^ 2 ≤ ‖x‖ ^ 2 / ‖x‖ ^ 2 :=
        div_le_div_of_nonneg_right h2 hsq.le
      _ = 1 := div_self (ne_of_gt hsq)

/-! #### 有限维显式见证（交互项正/负号与非嵌套分辨率反例） -/

abbrev cdV2 := EuclideanSpace ℝ (Fin 2)
private def cdE0 : cdV2 := EuclideanSpace.single 0 1
private def cdE1 : cdV2 := EuclideanSpace.single 1 1

/-- 沿单位向量 `(u0,u1)` 的秩一投影 `x ↦ ((u0 x₀+u1 x₁)) • u`。 -/
private def cdLineProj (u0 u1 : ℝ) : cdV2 →L[ℝ] cdV2 :=
  u0 • ((EuclideanSpace.proj (0 : Fin 2)).smulRight (u0 • cdE0 + u1 • cdE1)) +
  u1 • ((EuclideanSpace.proj (1 : Fin 2)).smulRight (u0 • cdE0 + u1 • cdE1))

private lemma cdLineProj_apply_zero (u0 u1 : ℝ) (x : cdV2) :
    (cdLineProj u0 u1 x).ofLp (0 : Fin 2) =
      (u0 * x.ofLp 0 + u1 * x.ofLp 1) * u0 := by
  simp [cdLineProj, cdE0, cdE1, EuclideanSpace.single,
    ContinuousLinearMap.smulRight_apply]
  ring

private lemma cdLineProj_apply_one (u0 u1 : ℝ) (x : cdV2) :
    (cdLineProj u0 u1 x).ofLp (1 : Fin 2) =
      (u0 * x.ofLp 0 + u1 * x.ofLp 1) * u1 := by
  simp [cdLineProj, cdE0, cdE1, EuclideanSpace.single,
    ContinuousLinearMap.smulRight_apply]
  ring

private lemma cdLineProj_idem (u0 u1 : ℝ) (hu : u0 ^ 2 + u1 ^ 2 = 1) :
    ∀ x, cdLineProj u0 u1 (cdLineProj u0 u1 x) = cdLineProj u0 u1 x := by
  intro x
  ext i
  fin_cases i
  · change (cdLineProj u0 u1 (cdLineProj u0 u1 x)).ofLp (0 : Fin 2) =
      (cdLineProj u0 u1 x).ofLp (0 : Fin 2)
    simp only [cdLineProj_apply_zero, cdLineProj_apply_one]
    calc
      (u0 * ((u0 * x.ofLp 0 + u1 * x.ofLp 1) * u0) +
          u1 * ((u0 * x.ofLp 0 + u1 * x.ofLp 1) * u1)) * u0
          = (u0 * x.ofLp 0 + u1 * x.ofLp 1) * (u0 ^ 2 + u1 ^ 2) * u0 := by ring
      _ = (u0 * x.ofLp 0 + u1 * x.ofLp 1) * u0 := by rw [hu]; ring
  · change (cdLineProj u0 u1 (cdLineProj u0 u1 x)).ofLp (1 : Fin 2) =
      (cdLineProj u0 u1 x).ofLp (1 : Fin 2)
    simp only [cdLineProj_apply_zero, cdLineProj_apply_one]
    calc
      (u0 * ((u0 * x.ofLp 0 + u1 * x.ofLp 1) * u0) +
          u1 * ((u0 * x.ofLp 0 + u1 * x.ofLp 1) * u1)) * u1
          = (u0 * x.ofLp 0 + u1 * x.ofLp 1) * (u0 ^ 2 + u1 ^ 2) * u1 := by ring
      _ = (u0 * x.ofLp 0 + u1 * x.ofLp 1) * u1 := by rw [hu]; ring

private lemma inner_cd (x y : cdV2) :
    ⟪x, y⟫_ℝ = x.ofLp 0 * y.ofLp 0 + x.ofLp 1 * y.ofLp 1 := by
  rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, Fin.sum_univ_two]
  simp [mul_comm]

private lemma cdLineProj_symm (u0 u1 : ℝ) :
    ∀ x y, ⟪cdLineProj u0 u1 x, y⟫_ℝ = ⟪x, cdLineProj u0 u1 y⟫_ℝ := by
  intro x y
  rw [inner_cd, inner_cd]
  simp [cdLineProj_apply_zero, cdLineProj_apply_one]
  ring

private lemma cdIsOrth {u0 u1 : ℝ} (hu : u0 ^ 2 + u1 ^ 2 = 1) :
    IsOrthProj (cdLineProj u0 u1) :=
  ⟨cdLineProj_idem u0 u1 hu, cdLineProj_symm u0 u1⟩

private lemma norm_sq_cd (x : cdV2) :
    ‖x‖ ^ 2 = x.ofLp 0 ^ 2 + x.ofLp 1 ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_two]
  simp

private def cdPm : cdV2 →L[ℝ] cdV2 := cdLineProj 1 0
private def cdPo : cdV2 →L[ℝ] cdV2 := cdLineProj (-3 / 5) (4 / 5)
private def cdPe1 : cdV2 →L[ℝ] cdV2 := cdLineProj 0 1

private lemma cdPm_isOrth : IsOrthProj cdPm :=
  cdIsOrth (by norm_num : (1 : ℝ) ^ 2 + (0 : ℝ) ^ 2 = 1)
private lemma cdPo_isOrth : IsOrthProj cdPo :=
  cdIsOrth (by norm_num : ((-3 / 5 : ℝ)) ^ 2 + ((4 / 5 : ℝ)) ^ 2 = 1)
private lemma cdPe1_isOrth : IsOrthProj cdPe1 :=
  cdIsOrth (by norm_num : (0 : ℝ) ^ 2 + (1 : ℝ) ^ 2 = 1)

/-- §9 命题 5（正交互见证）：`e0` 与 `(-3/5,4/5)` 两条非正交单位方向给出 `ι = 24/25 > 0`。 -/
theorem interaction_positive_witness :
    ∃ (P0 Pm Po Pj : cdV2 →L[ℝ] cdV2) (x : cdV2),
      IsOrthProj Pm ∧ IsOrthProj Po ∧
      (∀ z, Pm (Pj z) = Pm z) ∧ (∀ z, Po (Pj z) = Po z) ∧
      0 < interactionTerm P0 Pm Po Pj x := by
  refine ⟨0, cdPm, cdPo, ContinuousLinearMap.id ℝ cdV2, cdE0 + cdE1,
    cdPm_isOrth, cdPo_isOrth, ?_, ?_, ?_⟩
  · intro z; rfl
  · intro z; rfl
  · unfold interactionTerm predictabilityGain residualEnergy
    simp only [ContinuousLinearMap.id_apply, zero_apply, sub_zero]
    simp only [norm_sq_cd]
    simp [cdPm, cdPo, cdLineProj_apply_zero, cdLineProj_apply_one,
      cdE0, cdE1, EuclideanSpace.single]
    norm_num

/-- §9 命题 5（负交互见证/冗余）：`Pm=Po` 共享同一方向，给出 `ι = -1 < 0`。 -/
theorem interaction_negative_witness :
    ∃ (P0 Pm Po Pj : cdV2 →L[ℝ] cdV2) (x : cdV2),
      IsOrthProj Pm ∧ IsOrthProj Po ∧
      (∀ z, Pm (Pj z) = Pm z) ∧ (∀ z, Po (Pj z) = Po z) ∧
      interactionTerm P0 Pm Po Pj x < 0 := by
  refine ⟨0, cdPm, cdPm, ContinuousLinearMap.id ℝ cdV2, cdE0,
    cdPm_isOrth, cdPm_isOrth, ?_, ?_, ?_⟩
  · intro z; rfl
  · intro z; rfl
  · unfold interactionTerm predictabilityGain residualEnergy
    simp only [ContinuousLinearMap.id_apply, zero_apply, sub_zero]
    simp only [norm_sq_cd]
    simp [cdPm, cdLineProj_apply_zero, cdLineProj_apply_one,
      cdE0, EuclideanSpace.single]

/-- §9 命题 7（非嵌套反例）：`e0` 与 `e1` 坐标投影非嵌套，且 `ρ_{e1}(e0)=0<1=ρ_{e0}(e0)`。 -/
theorem resolution_profile_nonnested_witness :
    ∃ (PA PB : cdV2 →L[ℝ] cdV2) (x : cdV2),
      IsOrthProj PA ∧ IsOrthProj PB ∧
      ¬ (∀ z, PA (PB z) = PA z) ∧ ¬ (∀ z, PB (PA z) = PB z) ∧
      predictabilityRatio PB x < predictabilityRatio PA x := by
  refine ⟨cdPm, cdPe1, cdE0, cdPm_isOrth, cdPe1_isOrth, ?_, ?_, ?_⟩
  · intro h
    have h0 := congrArg (fun v : cdV2 => v.ofLp (0 : Fin 2)) (h cdE0)
    simp [cdPm, cdPe1, cdLineProj_apply_zero, cdLineProj_apply_one,
      cdE0, EuclideanSpace.single] at h0
  · intro h
    have h1 := congrArg (fun v : cdV2 => v.ofLp (1 : Fin 2)) (h cdE1)
    simp [cdPm, cdPe1, cdLineProj_apply_zero, cdLineProj_apply_one,
      cdE1, EuclideanSpace.single] at h1
  · unfold predictabilityRatio
    simp only [norm_sq_cd]
    simp [cdPm, cdPe1, cdLineProj_apply_zero, cdLineProj_apply_one,
      cdE0, EuclideanSpace.single]

/-! #### 自证塌缩玩具反例与条件 dropout 有限混合恒等式 -/

/-- 一维可学玩具的残差 `e(b)=(b-1)²`（对应 `E[x²]=1, E[xy]=1` 的平方误差）。 -/
private noncomputable def cdToyResidual (b : ℝ) : ℝ := (b - 1) ^ 2

/-- 固定学习率 `1/10`、stop-grad 权重 `w(e(b))` 下的参数更新步。 -/
private noncomputable def cdToyGradStep (w : ℝ → ℝ) (b : ℝ) : ℝ :=
  b - (1 / 10) * (w (cdToyResidual b) * (2 * (b - 1)))

/-- §9 命题 8：无正下界权重的自证塌缩反例：`b=0`（残差 1 处权重 0）与 `b=1`（目标）都是更新不动点。 -/
theorem self_fulfilling_weight_fixedpoint_witness :
    ∃ w : ℝ → ℝ, w 1 = 0 ∧ w 0 = 1 ∧
      cdToyGradStep w 0 = 0 ∧ cdToyGradStep w 1 = 1 := by
  refine ⟨fun e => if e = 1 then 0 else 1, ?_, ?_, ?_, ?_⟩
  · norm_num
  · norm_num
  · simp [cdToyGradStep, cdToyResidual]
  · simp [cdToyGradStep, cdToyResidual]

/-- §9 命题 9：条件 dropout 有限混合的期望风险 = 基准风险 − 加权平均可预测增益。 -/
theorem dropout_mixture_risk_unbiased {ι : Type*} [Fintype ι]
    (p gain : ι → ℝ) (L0 : ℝ) (hp : ∑ s, p s = 1) :
    ∑ s, p s * (L0 - gain s) = L0 - ∑ s, p s * gain s := by
  have h1 : ∑ s, p s * L0 = L0 := by
    rw [← Finset.sum_mul, hp, one_mul]
  have h2 : ∑ s, p s * (L0 - gain s) =
      ∑ s, p s * L0 - ∑ s, p s * gain s := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro s _
    ring
  rw [h2, h1]

/-- §2.2.281 §11 A1：有界 stop-grad 软权重下条件风险混合的上下界。
对有限条件集 `ι`，若采样概率 `p s ≥ 0`、条件损失 `L s ≥ 0` 且
`wmin ≤ w s ≤ wmax`，则
`wmin * (∑ s, p s * L s) ≤ ∑ s, p s * w s * L s ≤ wmax * (∑ s, p s * L s)`。
该有限和不等式不使用 `∑ p = 1` 或 `0 < wmin`，故其代数形式比清单条件更一般；
不涉及概率测度、采样路径覆盖或高维估计。 -/
theorem weighted_cond_risk_bounds {ι : Type*} [Fintype ι]
    (p w L : ι → ℝ) (wmin wmax : ℝ)
    (hp : ∀ s, 0 ≤ p s) (hwmin : ∀ s, wmin ≤ w s)
    (hwmax : ∀ s, w s ≤ wmax) (hL : ∀ s, 0 ≤ L s) :
    wmin * (∑ s, p s * L s) ≤ ∑ s, p s * w s * L s ∧
      ∑ s, p s * w s * L s ≤ wmax * (∑ s, p s * L s) := by
  constructor
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum ?_
    intro s _
    have hp0 := hp s
    have hL0 := hL s
    have h1 : wmin * p s ≤ w s * p s :=
      mul_le_mul_of_nonneg_right (hwmin s) hp0
    have h2 : wmin * p s * L s ≤ w s * p s * L s :=
      mul_le_mul_of_nonneg_right h1 hL0
    calc
      wmin * (p s * L s) = wmin * p s * L s := by ring
      _ ≤ w s * p s * L s := h2
      _ = p s * w s * L s := by ring
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum ?_
    intro s _
    have hp0 := hp s
    have hL0 := hL s
    have h1 : p s * w s ≤ p s * wmax :=
      mul_le_mul_of_nonneg_left (hwmax s) hp0
    have h2 : p s * w s * L s ≤ p s * wmax * L s :=
      mul_le_mul_of_nonneg_right h1 hL0
    calc
      p s * w s * L s ≤ p s * wmax * L s := h2
      _ = wmax * (p s * L s) := by ring

/-- §2.2.281 §11 A2：有界正权重下条件超额风险的非负性与下界。
对有限条件集 `ι`，若 `p s ≥ 0`、`0 < wmin ≤ w s` 且 `r s ≤ L s`，则
`wmin * (∑ s, p s * (L s - r s)) ≤ ∑ s, p s * w s * (L s - r s)`，
且未加权/加权超额风险均非负；若存在 `s` 满足 `p s > 0` 且 `r s < L s`，
则加权超额风险严格正（探索下限防止非零超额损失被权重乘零）。
本有限和形式不使用 `r s ≥ 0` 或 `∑ p = 1`；不声称共享预测器独立最优或
条件风险下界 `r s` 的可估性/贝叶斯最优性。 -/
theorem weighted_excess_risk_floor {ι : Type*} [Fintype ι]
    (p w L r : ι → ℝ) (wmin : ℝ)
    (hp : ∀ s, 0 ≤ p s) (hwmin_pos : 0 < wmin)
    (hwmin : ∀ s, wmin ≤ w s) (hLr : ∀ s, r s ≤ L s) :
    wmin * (∑ s, p s * (L s - r s)) ≤
        ∑ s, p s * w s * (L s - r s) ∧
      0 ≤ ∑ s, p s * (L s - r s) ∧
      0 ≤ ∑ s, p s * w s * (L s - r s) ∧
      ((∃ s, 0 < p s ∧ r s < L s) →
        0 < ∑ s, p s * w s * (L s - r s)) := by
  have hd : ∀ s, 0 ≤ L s - r s := fun s => sub_nonneg.mpr (hLr s)
  have hwpos : ∀ s, 0 ≤ w s := fun s =>
    le_trans (le_of_lt hwmin_pos) (hwmin s)
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum ?_
    intro s _
    have h1 : wmin * p s ≤ w s * p s :=
      mul_le_mul_of_nonneg_right (hwmin s) (hp s)
    have h2 : wmin * p s * (L s - r s) ≤
        w s * p s * (L s - r s) :=
      mul_le_mul_of_nonneg_right h1 (hd s)
    calc
      wmin * (p s * (L s - r s)) = wmin * p s * (L s - r s) := by ring
      _ ≤ w s * p s * (L s - r s) := h2
      _ = p s * w s * (L s - r s) := by ring
  · exact Finset.sum_nonneg fun s _ => mul_nonneg (hp s) (hd s)
  · exact Finset.sum_nonneg fun s _ =>
      mul_nonneg (mul_nonneg (hp s) (hwpos s)) (hd s)
  · rintro ⟨s0, hp0, hlt0⟩
    have hterm : 0 < p s0 * w s0 * (L s0 - r s0) := by
      exact mul_pos (mul_pos hp0 (lt_of_lt_of_le hwmin_pos (hwmin s0)))
        (sub_pos.mpr hlt0)
    exact Finset.sum_pos'
      (fun s _ => mul_nonneg (mul_nonneg (hp s) (hwpos s)) (hd s))
      ⟨s0, Finset.mem_univ s0, hterm⟩

/-- §2.2.281 §11 A3：stop-grad 常数权重的加权有限混合导数恒等式。
若 `p s`、`w s` 在求导点视为常数且每个条件损失 `L s` 在 `t0` 处有导数
`L' s`，则有限混合 `t ↦ ∑ s, p s * w s * L s t` 的导数等于
`∑ s, p s * w s * L' s`，右侧不含权重导数项 `Dw`。
边界：仅标量参数 `ℝ → ℝ` 的逐项导数代数，不形式化 autograd/多元方向导数；
权重被写成不含参数 `t` 的常量是 stop-grad 语义的抽象。 -/
theorem stopgrad_weighted_derivative_identity {ι : Type*} [Fintype ι]
    (p w : ι → ℝ) (L : ι → ℝ → ℝ) (L' : ι → ℝ) (t0 : ℝ)
    (hL : ∀ s, HasDerivAt (L s) (L' s) t0) :
    HasDerivAt (fun t => ∑ s, p s * w s * L s t)
      (∑ s, p s * w s * L' s) t0 := by
  refine HasDerivAt.fun_sum ?_
  intro s _
  exact (hL s).const_mul (p s * w s)

/-- §2.2.281 §11 A4：活权重导数额外项显式见证。
取 `L(x)=x^2`、`w(x)=1+x`，在 `x=1` 有 `L'(1)=2`、`w'(1)=1`：
stop-grad 加权导数 `w(1)L'(1)=(1+1)*2=4`，而活权重乘积导数
`(wL)'(1)=w'(1)L(1)+w(1)L'(1)=1*1^2+(1+1)*2=5≠4`。
即权重若随参数求导会产生额外 `L·w'` 项；本命题只作标量反例见证，
不声称所有动态加权必然失败或高维/非凸情形同样不可用。 -/
theorem live_weight_derivative_extra_term_witness :
    HasDerivAt (fun x : ℝ => x ^ 2) 2 1 ∧
    HasDerivAt (fun x : ℝ => 1 + x) 1 1 ∧
    HasDerivAt (fun x : ℝ => (1 + x) * x ^ 2) 5 1 ∧
    (1 + (1 : ℝ)) * 2 = 4 ∧
    (1 + (1 : ℝ)) * 2 + 1 * (1 ^ 2) = 5 ∧
    (4 : ℝ) ≠ 5 := by
  have hL : HasDerivAt (fun x : ℝ => x ^ 2) 2 1 := by
    simpa using (hasDerivAt_pow 2 (1 : ℝ))
  have hW : HasDerivAt (fun x : ℝ => 1 + x) 1 1 := by
    simpa using (hasDerivAt_id (1 : ℝ)).const_add (1 : ℝ)
  have hLive : HasDerivAt (fun x : ℝ => (1 + x) * x ^ 2) 5 1 := by
    have hm := hW.mul hL
    convert hm using 1
    norm_num
  refine ⟨hL, hW, hLive, ?_, ?_, ?_⟩ <;> norm_num

/-- §2.2.281 §11 A5/A6 一维玩具：残差 `e(b)=(b-1)^2` 与带任意步长/权重函数的
梯度步 `T(b)=b-η·w(e(b))·e'(b)`，其中 `e'(b)=2(b-1)`。 -/
noncomputable def cdSoftWeightStep (η : ℝ) (w : ℝ → ℝ) (b : ℝ) : ℝ :=
  b - (η * w ((b - 1) ^ 2) * 2) * (b - 1)

/-- §2.2.281 §11 A5：正权重下界排除一维玩具的自证塌缩不动点。
对任意 `η > 0` 与 `∀ e, wmin ≤ w e`（`wmin > 0`），
`cdSoftWeightStep η w b = b ↔ b = 1`：唯一不动点是目标 `b=1`；
`b=0` 等非目标点不再是不动点（与阶段 0 无正下界见证成对）。
边界：仅一维玩具；不声称高维/共享参数/非凸优化收敛。 -/
theorem soft_weight_floor_unique_fixedpoint
    (η wmin : ℝ) (w : ℝ → ℝ)
    (hη : 0 < η) (hwmin_pos : 0 < wmin)
    (hwmin : ∀ e, wmin ≤ w e) :
    ∀ b : ℝ, cdSoftWeightStep η w b = b ↔ b = 1 := by
  intro b
  constructor
  · intro h
    have hwpos : 0 < w ((b - 1) ^ 2) :=
      lt_of_lt_of_le hwmin_pos (hwmin ((b - 1) ^ 2))
    have hcoefpos : 0 < η * w ((b - 1) ^ 2) * 2 := by
      have h1 : 0 < η * w ((b - 1) ^ 2) := mul_pos hη hwpos
      exact mul_pos h1 (by norm_num)
    have hterm : (η * w ((b - 1) ^ 2) * 2) * (b - 1) = 0 := by
      unfold cdSoftWeightStep at h
      linarith
    have hb1 : b - 1 = 0 :=
      (mul_eq_zero.mp hterm).resolve_left (ne_of_gt hcoefpos)
    linarith
  · intro hb
    subst hb
    norm_num [cdSoftWeightStep]

/-- §2.2.281 §11 A6：一维玩具的定量逃逸下界、方向性与小步长单步收缩。
在 `η>0` 且 `∀ e, wmin ≤ w e`（`wmin>0`）下：
- `T(0)=2*η*w(1) ≥ 2*η*wmin > 0`；
- `b<1 → b<T(b)`，`1<b → T(b)<b`；
- 若 `b≠1` 且 `0 < η*w((b-1)^2) < 1`，则 `|T(b)-1|<|b-1|`。
边界：仅一维玩具；`b=1` 时 `|T(b)-1|=|b-1|=0` 非严格收缩（已为固定点），故收缩结论显式排除 `b=1`；不声称高维/共享参数/非凸优化收敛，
且 `η*w ≥ 1` 时允许越界/振荡。 -/
theorem soft_weight_floor_escape_and_contraction
    (η wmin : ℝ) (w : ℝ → ℝ)
    (hη : 0 < η) (hwmin_pos : 0 < wmin)
    (hwmin : ∀ e, wmin ≤ w e) :
    cdSoftWeightStep η w 0 = 2 * η * w 1 ∧
    2 * η * wmin ≤ cdSoftWeightStep η w 0 ∧
    0 < cdSoftWeightStep η w 0 ∧
    (∀ b : ℝ, b < 1 → b < cdSoftWeightStep η w b) ∧
    (∀ b : ℝ, 1 < b → cdSoftWeightStep η w b < b) ∧
    (∀ b : ℝ, b ≠ 1 →
      0 < η * w ((b - 1) ^ 2) → η * w ((b - 1) ^ 2) < 1 →
      |cdSoftWeightStep η w b - 1| < |b - 1|) := by
  have hT0 : cdSoftWeightStep η w 0 = 2 * η * w 1 := by
    unfold cdSoftWeightStep
    norm_num
    ring
  have hw1 : wmin ≤ w 1 := hwmin 1
  have h2η0 : 0 ≤ 2 * η := by positivity
  have hlow : 2 * η * wmin ≤ cdSoftWeightStep η w 0 := by
    rw [hT0]
    exact mul_le_mul_of_nonneg_left hw1 h2η0
  have hlowpos : 0 < 2 * η * wmin := by positivity
  have hTpos : 0 < cdSoftWeightStep η w 0 :=
    lt_of_lt_of_le hlowpos hlow
  have hcoef_pos : ∀ b : ℝ, 0 < η * w ((b - 1) ^ 2) * 2 := fun b => by
    have hwpos : 0 < w ((b - 1) ^ 2) :=
      lt_of_lt_of_le hwmin_pos (hwmin ((b - 1) ^ 2))
    exact mul_pos (mul_pos hη hwpos) (by norm_num)
  have hdiff : ∀ b : ℝ, cdSoftWeightStep η w b - b =
      (η * w ((b - 1) ^ 2) * 2) * (1 - b) := fun b => by
    unfold cdSoftWeightStep
    ring
  refine ⟨hT0, hlow, hTpos, ?_, ?_, ?_⟩
  · intro b hb
    have hpos : 0 < cdSoftWeightStep η w b - b := by
      rw [hdiff b]
      exact mul_pos (hcoef_pos b) (by linarith)
    linarith
  · intro b hb
    have hneg : cdSoftWeightStep η w b - b < 0 := by
      rw [hdiff b]
      exact mul_neg_of_pos_of_neg (hcoef_pos b) (by linarith)
    linarith
  · intro b hbne hrpos hrlt
    have hrewrite : cdSoftWeightStep η w b - 1 =
        (b - 1) * (1 - 2 * (η * w ((b - 1) ^ 2))) := by
      unfold cdSoftWeightStep
      ring
    have hfac : |1 - 2 * (η * w ((b - 1) ^ 2))| < 1 := by
      rw [abs_lt]
      constructor <;> linarith
    have hb1ne : b - 1 ≠ 0 := by
      intro h
      apply hbne
      linarith
    have hbpos : 0 < |b - 1| := abs_pos.mpr hb1ne
    have hmul : |b - 1| * |1 - 2 * (η * w ((b - 1) ^ 2))| <
        |b - 1| * 1 :=
      mul_lt_mul_of_pos_left hfac hbpos
    calc
      |cdSoftWeightStep η w b - 1| =
          |(b - 1) * (1 - 2 * (η * w ((b - 1) ^ 2)))| := by rw [hrewrite]
      _ = |b - 1| * |1 - 2 * (η * w ((b - 1) ^ 2))| := abs_mul _ _
      _ < |b - 1| * 1 := hmul
      _ = |b - 1| := by ring

/-- §2.2.281 §11 A7：有限维条件梯度常数加权混合的逐坐标有限和恒等与正系数。
对 `g : ι → Fin d → ℝ`，stop-grad 常数权重下
`∑ s, (p s * w s) • g s` 的第 `i` 个坐标等于 `∑ s, (p s * w s) * g s i`；
若 `p s > 0`、`0 < wmin ≤ w s`，则该项系数 `p s * w s` 严格正。
边界：只保证逐项系数严格正；不保证不同条件梯度方向在共享参数上不抵消（见 A8），
也不声称自动微分实现或概率期望。 -/
theorem weighted_gradient_sum_identity {ι : Type*} [Fintype ι] {d : ℕ}
    (p w : ι → ℝ) (g : ι → Fin d → ℝ) :
    (∑ s, (p s * w s) • g s) =
        (fun i : Fin d => ∑ s, (p s * w s) * g s i) ∧
      (∀ s : ι, 0 < p s → ∀ wmin : ℝ, 0 < wmin → wmin ≤ w s →
        0 < p s * w s) := by
  constructor
  · funext i
    simp [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  · intro s hp wmin hwmin_pos hwmin
    exact mul_pos hp (lt_of_lt_of_le hwmin_pos hwmin)

/-- §2.2.281 §11 A8：正权重与正采样概率下条件梯度仍可抵消的显式见证。
取两条件 `s=0,1`，`p=(1/2,1/2)>0`、`w=(1,1)>0`、`g=(1,-1)`：
两者梯度均非零，但加权混合和 `∑ s, p s*w s*g s = 0`。
边界：这是标量一维显式反例，只说明探索/权重正下界不能保证共享参数上的
聚合梯度非零；不声称真实模型中必然抵消，也不给出高维抵消概率。 -/
theorem weighted_gradient_cancellation_witness :
    ∃ (p w g : Fin 2 → ℝ),
      (∀ s, 0 < p s) ∧
      (∀ s, 0 < w s) ∧
      (∀ s, g s ≠ 0) ∧
      (∑ s, p s * w s * g s) = 0 := by
  refine ⟨fun _ => 1 / 2, fun _ => 1,
    fun i => if i = 0 then 1 else -1, ?_, ?_, ?_, ?_⟩
  · intro s
    norm_num
  · intro s
    norm_num
  · intro s
    fin_cases s <;> norm_num
  · simp [Fin.sum_univ_two]

/-- §2.2.281 §11 A9：EMA 递推的凸组合区间保持与增量公式。
对 `β∈[0,1]` 与序列 `E, ℓ : ℕ → ℝ`，若 `E 0` 与全部历史输入 `ℓ k`
都落在 `[a,b]`，且 `E (t+1) = (1-β)*E t + β*ℓ t`，则对所有 `t`：
`a ≤ E t ≤ b`，且 `E (t+1) - E t = β * (ℓ t - E t)`。
证明：自然数归纳；下界/上界分别用 `(1-β)*(E t - a)≥0` 与 `β*(ℓ t - a)≥0`
（上界同理）加和，增量公式由 `ring`。边界：仅有限步递推代数，
不声称 EMA 收敛、无偏估计、分布漂移检测或预测校准。 -/
theorem ema_convex_bounds
    (β a b : ℝ) (E ℓ : ℕ → ℝ)
    (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1)
    (hE0_lo : a ≤ E 0) (hE0_hi : E 0 ≤ b)
    (hℓ_lo : ∀ k, a ≤ ℓ k) (hℓ_hi : ∀ k, ℓ k ≤ b)
    (hrec : ∀ t, E (t + 1) = (1 - β) * E t + β * ℓ t) :
    (∀ t, a ≤ E t ∧ E t ≤ b) ∧
      (∀ t, E (t + 1) - E t = β * (ℓ t - E t)) := by
  constructor
  · intro t
    induction t with
    | zero => exact ⟨hE0_lo, hE0_hi⟩
    | succ t ih =>
      rw [hrec t]
      have h1β : 0 ≤ 1 - β := by linarith
      constructor
      · have h1 : (1 - β) * a ≤ (1 - β) * E t :=
          mul_le_mul_of_nonneg_left ih.1 h1β
        have h2 : β * a ≤ β * ℓ t :=
          mul_le_mul_of_nonneg_left (hℓ_lo t) hβ0
        have ha : a = (1 - β) * a + β * a := by ring
        linarith
      · have h1 : (1 - β) * E t ≤ (1 - β) * b :=
          mul_le_mul_of_nonneg_left ih.2 h1β
        have h2 : β * ℓ t ≤ β * b :=
          mul_le_mul_of_nonneg_left (hℓ_hi t) hβ0
        have hb : b = (1 - β) * b + β * b := by ring
        linarith
  · intro t
    rw [hrec t]
    ring

/-- §2.2.281 §11 A10：正概率不保证有限步路径覆盖四条件的显式见证。
在四条件 `Fin 4`（索引 `3` 对应条件 `j`）上取均匀正概率 `p s = 1/4` 与
长度 4 的路径 `seq t = 0`（全为空条件）：四项概率均正且概率和为 1，
但 `seq` 始终不等于 `3`，该路径的乘积概率 `(1/4)^4 > 0`。
边界：仅有限离散概率乘积见证，说明 `p_S>0` 只保证期望覆盖、不保证
有限步每条路径四条件均出现；不声称大数定律/概率测度。 -/
theorem dropout_pathwise_coverage_non_guarantee :
    ∃ (p : Fin 4 → ℝ) (seq : Fin 4 → Fin 4),
      (∀ s, 0 < p s) ∧
      (∑ s, p s = 1) ∧
      (∀ t, seq t ≠ 3) ∧
      0 < ∏ t : Fin 4, p (seq t) := by
  refine ⟨fun _ => (1 : ℝ) / 4, fun _ => 0, ?_, ?_, ?_, ?_⟩
  · intro s
    norm_num
  · rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    norm_num
  · intro t
    change (0 : Fin 4) ≠ 3
    decide
  · exact Finset.prod_pos (fun t _ => by norm_num)

/-- §2.2.281 §11 B1/B4：学习进度软权重函数族。
`w_S(m,f) = (wmin+wmax)/2 + ((wmax-wmin)/2) * ((m-f)/(m+f+eps))`，
其中 `m` 为慢 EMA、`f` 为快 EMA 的干净条件风险状态（非负）；
快 EMA 低于慢 EMA（近期风险下降/学习进度为正）时提高权重，反之下调但不低于 `wmin`。 -/
noncomputable def cdnrdSoftWeight (wmin wmax eps m f : ℝ) : ℝ :=
  (wmin + wmax) / 2 + (wmax - wmin) / 2 * ((m - f) / (m + f + eps))

/-- §2.2.281 §11 B1：软权重函数族对任意非负风险状态严格有界。
若 `0 < wmin ≤ wmax`、`eps > 0`、`m ≥ 0, f ≥ 0`，则
`wmin ≤ cdnrdSoftWeight ... ≤ wmax` 且严格 `> 0`。
证明：比值 `r=(m-f)/(m+f+eps)` 满足 `-1<r<1`（分母正，
`D-(m-f)=2f+eps>0`，`D+(m-f)=2m+eps>0`），再对线性插值用乘法单调性。
边界：仅代数有界性，不依赖 batch 统计；不声称学习进度估计无偏或预测校准。 -/
theorem cdnrd_soft_weight_bounds
    (wmin wmax eps m f : ℝ)
    (hwmin_pos : 0 < wmin) (hw_le : wmin ≤ wmax)
    (heps : 0 < eps) (hm : 0 ≤ m) (hf : 0 ≤ f) :
    wmin ≤ cdnrdSoftWeight wmin wmax eps m f ∧
      cdnrdSoftWeight wmin wmax eps m f ≤ wmax ∧
      0 < cdnrdSoftWeight wmin wmax eps m f := by
  let r := (m - f) / (m + f + eps)
  have hD : 0 < m + f + eps := by linarith
  have hr_gt : -1 < r := by
    dsimp [r]
    rw [lt_div_iff₀ hD]
    nlinarith
  have hr_lt : r < 1 := by
    dsimp [r]
    rw [div_lt_iff₀ hD]
    nlinarith
  have hhalf : 0 ≤ (wmax - wmin) / 2 := by linarith
  have hlow_mul : ((wmax - wmin) / 2) * (-1) ≤
      ((wmax - wmin) / 2) * r :=
    mul_le_mul_of_nonneg_left (le_of_lt hr_gt) hhalf
  have hupr_mul : ((wmax - wmin) / 2) * r ≤
      ((wmax - wmin) / 2) * 1 :=
    mul_le_mul_of_nonneg_left (le_of_lt hr_lt) hhalf
  have hw : cdnrdSoftWeight wmin wmax eps m f =
      (wmin + wmax) / 2 + ((wmax - wmin) / 2) * r := rfl
  have hlo : wmin ≤ cdnrdSoftWeight wmin wmax eps m f := by
    rw [hw]
    nlinarith
  have hhi : cdnrdSoftWeight wmin wmax eps m f ≤ wmax := by
    rw [hw]
    nlinarith
  exact ⟨hlo, hhi, lt_of_lt_of_le hwmin_pos hlo⟩

/-- §2.2.281 §11 B2：学习进度软权重作为历史状态常量的 stop-grad 导数恒等。
对历史给定（不随当前求导参数 `t` 变化）的 `m s, f s`，权重
`w s = cdnrdSoftWeight wmin wmax eps (m s) (f s)` 在求导中视为常数；
直接实例化 A3 `stopgrad_weighted_derivative_identity`，右侧无 `Dw` 项。
边界：因果/延迟/stop-grad 作为协议结构在此由“权重只取历史状态参数”表示；
不形式化 autograd 或随机采样分布。 -/
theorem cdnrd_soft_weight_stopgrad
    {ι : Type*} [Fintype ι]
    (wmin wmax eps : ℝ) (m f : ι → ℝ)
    (p : ι → ℝ) (L : ι → ℝ → ℝ) (L' : ι → ℝ) (t0 : ℝ)
    (hL : ∀ s, HasDerivAt (L s) (L' s) t0) :
    HasDerivAt
      (fun t => ∑ s, p s * cdnrdSoftWeight wmin wmax eps (m s) (f s) * L s t)
      (∑ s, p s * cdnrdSoftWeight wmin wmax eps (m s) (f s) * L' s) t0 := by
  exact stopgrad_weighted_derivative_identity p
    (fun s => cdnrdSoftWeight wmin wmax eps (m s) (f s)) L L' t0 hL

/-- 将慢/快 EMA 风险状态映射为软权重的函数族包装。 -/
noncomputable def cdnrdSoftWeightFamily (wmin wmax eps : ℝ)
    (mslow mfast : ℝ → ℝ) (e : ℝ) : ℝ :=
  cdnrdSoftWeight wmin wmax eps (mslow e) (mfast e)

/-- §2.2.281 §11 B3：软权重函数族的一维玩具实例化。
若慢/快 EMA 风险状态处处非负，则权重处处满足 `w(e) ≥ wmin > 0`；
直接实例化 A5 唯一不动点、A6 逃逸下界/方向性与条件单步收缩。
边界：仅一维玩具；不声称真实训练/高维/非凸收敛。 -/
theorem cdnrd_soft_weight_no_self_fulfilling
    (η wmin wmax eps : ℝ) (mslow mfast : ℝ → ℝ)
    (hη : 0 < η) (hwmin_pos : 0 < wmin)
    (hw_le : wmin ≤ wmax) (heps : 0 < eps)
    (hms : ∀ e, 0 ≤ mslow e) (hmf : ∀ e, 0 ≤ mfast e) :
    (∀ b : ℝ,
      cdSoftWeightStep η (cdnrdSoftWeightFamily wmin wmax eps mslow mfast) b = b
        ↔ b = 1) ∧
      2 * η * wmin ≤
        cdSoftWeightStep η (cdnrdSoftWeightFamily wmin wmax eps mslow mfast) 0 ∧
      (∀ b : ℝ, b < 1 →
        b < cdSoftWeightStep η (cdnrdSoftWeightFamily wmin wmax eps mslow mfast) b) ∧
      (∀ b : ℝ, 1 < b →
        cdSoftWeightStep η (cdnrdSoftWeightFamily wmin wmax eps mslow mfast) b < b) ∧
      (∀ b : ℝ, b ≠ 1 →
        0 < η * cdnrdSoftWeightFamily wmin wmax eps mslow mfast ((b - 1) ^ 2) →
        η * cdnrdSoftWeightFamily wmin wmax eps mslow mfast ((b - 1) ^ 2) < 1 →
        |cdSoftWeightStep η (cdnrdSoftWeightFamily wmin wmax eps mslow mfast) b - 1|
          < |b - 1|) := by
  have hfloor : ∀ e, wmin ≤
      cdnrdSoftWeightFamily wmin wmax eps mslow mfast e := fun e =>
    (cdnrd_soft_weight_bounds wmin wmax eps (mslow e) (mfast e)
      hwmin_pos hw_le heps (hms e) (hmf e)).1
  have h5 := soft_weight_floor_unique_fixedpoint η wmin
    (cdnrdSoftWeightFamily wmin wmax eps mslow mfast) hη hwmin_pos hfloor
  have h6 := soft_weight_floor_escape_and_contraction η wmin
    (cdnrdSoftWeightFamily wmin wmax eps mslow mfast) hη hwmin_pos hfloor
  exact ⟨h5, h6.2.1, h6.2.2.2.1, h6.2.2.2.2.1, h6.2.2.2.2.2⟩

/-- §2.2.281 §11 B4：测量分离下的慢/快 EMA 软权重有界性。
若干净风险测量 `r` 落在 `[0,b]`，慢/快 EMA 初值也落在 `[0,b]`，则 A9
保证所有时刻 `m t,f t ∈ [0,b]`，进而 B1 保证每个时刻
`wmin ≤ cdnrdSoftWeight ... ≤ wmax`。此处 `m,f` 是历史状态，权重不依赖
当前参数梯度/当前 loss；只给有界性，不声称延迟/噪声下无偏或跨拟合一致性。 -/
theorem cdnrd_soft_weight_ema_bounds
    (wmin wmax eps βm βf b : ℝ) (m f r : ℕ → ℝ)
    (hwmin_pos : 0 < wmin) (hw_le : wmin ≤ wmax)
    (heps : 0 < eps)
    (hβm0 : 0 ≤ βm) (hβm1 : βm ≤ 1)
    (hβf0 : 0 ≤ βf) (hβf1 : βf ≤ 1)
    (hr_lo : ∀ k, 0 ≤ r k) (hr_hi : ∀ k, r k ≤ b)
    (hm0_lo : 0 ≤ m 0) (hm0_hi : m 0 ≤ b)
    (hf0_lo : 0 ≤ f 0) (hf0_hi : f 0 ≤ b)
    (hmrec : ∀ t, m (t + 1) = (1 - βm) * m t + βm * r t)
    (hfrec : ∀ t, f (t + 1) = (1 - βf) * f t + βf * r t) :
    ∀ t : ℕ, 0 ≤ m t ∧ m t ≤ b ∧ 0 ≤ f t ∧ f t ≤ b ∧
      wmin ≤ cdnrdSoftWeight wmin wmax eps (m t) (f t) ∧
      cdnrdSoftWeight wmin wmax eps (m t) (f t) ≤ wmax := by
  intro t
  have hm := (ema_convex_bounds βm 0 b m r hβm0 hβm1
    hm0_lo hm0_hi hr_lo hr_hi hmrec).1 t
  have hf := (ema_convex_bounds βf 0 b f r hβf0 hβf1
    hf0_lo hf0_hi hr_lo hr_hi hfrec).1 t
  have hw := cdnrd_soft_weight_bounds wmin wmax eps (m t) (f t)
    hwmin_pos hw_le heps hm.1 hf.1
  exact ⟨hm.1, hm.2, hf.1, hf.2, hw.1, hw.2.1⟩


/-! ### §2.2.285 输出因果均值规范固定（OGC/ZOC）与 DC-BSP 组合候选的有限代数脊柱

对应 `math/dev.md` §2.2.285（C863 DC-BSP 100 步 G2 raw 语义非劣差 0.07pp 失败后的候选：
对输出读取做 detached 因果 running-mean 去均值，固定 additive gauge）。

本段只形式化抽象实内积空间/有限样本上的代数恒等式：
- 质心平移等变、中心化样本和为零、方差分解（Pythagoras）；
- 目标平移误差分解、最优平移增益 `n*‖μ*‖²` 与估计误差二次惩罚 `n*‖e‖²`；
- 质心与线性映射交换（固定基块读取与全空间去均值可交换）；
- 中心化交叉内积分解 `∑⟪x_i,t_i⟫ = ∑⟪x_i-μx,t_i-μt⟫ + n⟪μx,μt⟫`；
- 因果 running-mean 递推的任意线性投影凸包界；
- detached 平移的二次展开（μ 为常数快照，不产生 ∂μ 项）；
- 平移等距（保持成对差，不引入量化/不损失中心化几何）。

不形式化：网络参数化与反向传播链式法则、随机过程期望/有限窗集中率、
优化动力学、Adam/global clip、语义 top1 排序单调性、source/反坍缩/泛化、GPU 性能。
这些仍属 `math/dev.md` §2.2.285 的待证/待预注册边界。
-/

/-- §2.2.285：有限样本质心 `μ = (1/n) Σ x_i`。 -/
noncomputable def ogcCentroid {n : ℕ} (x : Fin n → E) : E :=
  ((n : ℝ)⁻¹) • ∑ i : Fin n, x i

/-- §2.2.285：平移等变性——所有样本加同一常量 `a` 时质心也加 `a`。 -/
theorem ogc_centroid_translation {n : ℕ} (hn : 0 < n) (x : Fin n → E) (a : E) :
    ogcCentroid (fun i => x i + a) = ogcCentroid x + a := by
  unfold ogcCentroid
  have hnR : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hconst : (∑ _i : Fin n, a) = (n : ℝ) • a := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    exact (Nat.cast_smul_eq_nsmul (R := ℝ) n a).symm
  rw [Finset.sum_add_distrib, hconst, smul_add, smul_smul,
    inv_mul_cancel₀ hnR, one_smul]

/-- §2.2.285：样本和与质心的恒等式 `Σ x_i = n • centroid(x)`。 -/
theorem ogc_sum_eq_n_smul_centroid {n : ℕ} (hn : 0 < n) (x : Fin n → E) :
    (∑ i : Fin n, x i) = (n : ℝ) • ogcCentroid x := by
  unfold ogcCentroid
  rw [smul_smul, mul_inv_cancel₀ (by exact_mod_cast hn.ne'), one_smul]

/-- §2.2.285：去均值后样本和为零。 -/
theorem ogc_centroid_centered_sum_zero {n : ℕ} (hn : 0 < n) (x : Fin n → E) :
    (∑ i : Fin n, (x i - ogcCentroid x)) = 0 := by
  rw [Finset.sum_sub_distrib]
  have hconst : (∑ _i : Fin n, ogcCentroid x) = (n : ℝ) • ogcCentroid x := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    exact (Nat.cast_smul_eq_nsmul (R := ℝ) n (ogcCentroid x)).symm
  rw [hconst, ogc_sum_eq_n_smul_centroid hn x, sub_self]

/-- §2.2.285：中心化方差分解（Pythagoras）
`Σ‖x_i‖² = Σ‖x_i-μ‖² + n‖μ‖²`。 -/
theorem ogc_centered_norm_decomposition {n : ℕ} (hn : 0 < n) (x : Fin n → E) :
    (∑ i : Fin n, ‖x i‖ ^ 2) =
      (∑ i : Fin n, ‖x i - ogcCentroid x‖ ^ 2)
        + (n : ℝ) * ‖ogcCentroid x‖ ^ 2 := by
  set μ : E := ogcCentroid x
  have hsum0 : (∑ i : Fin n, (x i - μ)) = 0 :=
    ogc_centroid_centered_sum_zero hn x
  have hpoint : ∀ i : Fin n, ‖x i‖ ^ 2 =
      ‖x i - μ‖ ^ 2 + 2 * ⟪x i - μ, μ⟫_ℝ + ‖μ‖ ^ 2 := by
    intro i
    have h := norm_add_sq_real (x i - μ) μ
    have hx : (x i - μ) + μ = x i := sub_add_cancel _ _
    rw [hx] at h
    exact h
  have hcross : (∑ i : Fin n, ⟪x i - μ, μ⟫_ℝ) = 0 := by
    have hsu : (∑ i : Fin n, ⟪x i - μ, μ⟫_ℝ) = ⟪∑ i : Fin n, (x i - μ), μ⟫_ℝ := by
      simpa using (sum_inner Finset.univ (fun i : Fin n => x i - μ) μ).symm
    rw [hsu, hsum0, inner_zero_left]
  have hconst : (∑ _i : Fin n, ‖μ‖ ^ 2) = (n : ℝ) * ‖μ‖ ^ 2 := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    exact nsmul_eq_mul n (‖μ‖ ^ 2)
  calc
    (∑ i : Fin n, ‖x i‖ ^ 2)
        = ∑ i : Fin n, (‖x i - μ‖ ^ 2 + 2 * ⟪x i - μ, μ⟫_ℝ + ‖μ‖ ^ 2) :=
            Finset.sum_congr rfl (fun i _ => hpoint i)
    _ = (∑ i : Fin n, ‖x i - μ‖ ^ 2)
          + 2 * (∑ i : Fin n, ⟪x i - μ, μ⟫_ℝ)
          + (∑ _i : Fin n, ‖μ‖ ^ 2) := by
            rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    _ = (∑ i : Fin n, ‖x i - μ‖ ^ 2) + (n : ℝ) * ‖μ‖ ^ 2 := by
            rw [hcross, hconst]
            ring

/-- §2.2.285：质心与连续线性映射交换 `centroid(L x_i) = L(centroid x)`。
用于固定正交基 `Qs/Qp` 块读取：全空间去均值与块坐标去均值可交换。 -/
theorem ogc_centroid_linear_map {n : ℕ} (hn : 0 < n) (L : E →L[ℝ] E) (x : Fin n → E) :
    ogcCentroid (fun i => L (x i)) = L (ogcCentroid x) := by
  unfold ogcCentroid
  rw [map_smul, map_sum]

/-- §2.2.285：中心化交叉内积分解
`Σ⟪x_i,t_i⟫ = Σ⟪x_i-μx,t_i-μt⟫ + n⟪μx,μt⟫`。 -/
theorem ogc_centered_inner_decomposition {n : ℕ} (hn : 0 < n) (x t : Fin n → E) :
    (∑ i : Fin n, ⟪x i, t i⟫_ℝ) =
      (∑ i : Fin n, ⟪x i - ogcCentroid x, t i - ogcCentroid t⟫_ℝ)
        + (n : ℝ) * ⟪ogcCentroid x, ogcCentroid t⟫_ℝ := by
  set μx : E := ogcCentroid x
  set μt : E := ogcCentroid t
  have hconstx : (∑ _i : Fin n, μx) = (n : ℝ) • μx := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    exact (Nat.cast_smul_eq_nsmul (R := ℝ) n μx).symm
  have hconstt : (∑ _i : Fin n, μt) = (n : ℝ) • μt := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    exact (Nat.cast_smul_eq_nsmul (R := ℝ) n μt).symm
  have hterm : ∀ i : Fin n, ⟪x i - μx, t i - μt⟫_ℝ =
      ⟪x i, t i⟫_ℝ - ⟪μx, t i⟫_ℝ - ⟪x i, μt⟫_ℝ + ⟪μx, μt⟫_ℝ := by
    intro i
    simp only [inner_sub_left, inner_sub_right]
    ring
  have hsum_cent : (∑ i : Fin n, ⟪x i - μx, t i - μt⟫_ℝ) =
      (∑ i : Fin n, ⟪x i, t i⟫_ℝ)
        - (∑ i : Fin n, ⟪μx, t i⟫_ℝ)
        - (∑ i : Fin n, ⟪x i, μt⟫_ℝ)
        + (∑ _i : Fin n, ⟪μx, μt⟫_ℝ) := by
    calc
      (∑ i : Fin n, ⟪x i - μx, t i - μt⟫_ℝ)
          = ∑ i : Fin n, (⟪x i, t i⟫_ℝ - ⟪μx, t i⟫_ℝ
              - ⟪x i, μt⟫_ℝ + ⟪μx, μt⟫_ℝ) :=
                Finset.sum_congr rfl (fun i _ => hterm i)
      _ = (∑ i : Fin n, ⟪x i, t i⟫_ℝ)
            - (∑ i : Fin n, ⟪μx, t i⟫_ℝ)
            - (∑ i : Fin n, ⟪x i, μt⟫_ℝ)
            + (∑ _i : Fin n, ⟪μx, μt⟫_ℝ) := by
              simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]
  have hsum_mt : (∑ i : Fin n, ⟪μx, t i⟫_ℝ) = (n : ℝ) * ⟪μx, μt⟫_ℝ := by
    have : (∑ i : Fin n, ⟪μx, t i⟫_ℝ) = ⟪μx, ∑ i : Fin n, t i⟫_ℝ := by
      simpa using (inner_sum Finset.univ (fun i : Fin n => t i) μx).symm
    rw [this, ogc_sum_eq_n_smul_centroid hn t, real_inner_smul_right]
  have hsum_mx : (∑ i : Fin n, ⟪x i, μt⟫_ℝ) = (n : ℝ) * ⟪μx, μt⟫_ℝ := by
    have : (∑ i : Fin n, ⟪x i, μt⟫_ℝ) = ⟪∑ i : Fin n, x i, μt⟫_ℝ := by
      simpa using (sum_inner Finset.univ (fun i : Fin n => x i) μt).symm
    rw [this, ogc_sum_eq_n_smul_centroid hn x, real_inner_smul_left]
  have hsum_mu : (∑ _i : Fin n, ⟪μx, μt⟫_ℝ) = (n : ℝ) * ⟪μx, μt⟫_ℝ := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    exact nsmul_eq_mul n ⟪μx, μt⟫_ℝ
  rw [hsum_cent, hsum_mt, hsum_mx, hsum_mu]
  ring

/-- §2.2.285：平移后的平方误差 `Σ‖(x_i-μ)-t_i‖²` 定义。 -/
noncomputable def ogcShiftedMSE {n : ℕ} (x t : Fin n → E) (μ : E) : ℝ :=
  ∑ i : Fin n, ‖(x i - μ) - t i‖ ^ 2

/-- §2.2.285：任意平移 `μ` 下目标误差分解
`Σ‖x_i-t_i‖² = ogcShiftedMSE(μ) + 2⟪Σ(x_i-t_i),μ⟫ - n‖μ‖²`。 -/
theorem ogc_shift_mse_decomp {n : ℕ} (hn : 0 < n) (x t : Fin n → E) (μ : E) :
    (∑ i : Fin n, ‖x i - t i‖ ^ 2) =
      ogcShiftedMSE x t μ
        + 2 * ⟪(∑ i : Fin n, (x i - t i)), μ⟫_ℝ
        - (n : ℝ) * ‖μ‖ ^ 2 := by
  unfold ogcShiftedMSE
  have hpoint : ∀ i : Fin n, ‖x i - t i‖ ^ 2 =
      ‖(x i - μ) - t i‖ ^ 2 + 2 * ⟪(x i - μ) - t i, μ⟫_ℝ + ‖μ‖ ^ 2 := by
    intro i
    have h := norm_add_sq_real ((x i - μ) - t i) μ
    have hx : ((x i - μ) - t i) + μ = x i - t i := by abel
    rw [hx] at h
    exact h
  have hsum_u : (∑ i : Fin n, ((x i - μ) - t i)) =
      (∑ i : Fin n, (x i - t i)) - (n : ℝ) • μ := by
    have h1 : ∀ i : Fin n, ((x i - μ) - t i) = (x i - t i) - μ := by
      intro i; abel
    calc
      (∑ i : Fin n, ((x i - μ) - t i))
          = ∑ i : Fin n, ((x i - t i) - μ) :=
              Finset.sum_congr rfl (fun i _ => h1 i)
      _ = (∑ i : Fin n, (x i - t i)) - (∑ i : Fin n, μ) := by
              rw [Finset.sum_sub_distrib]
      _ = (∑ i : Fin n, (x i - t i)) - (n : ℝ) • μ := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
              rw [Nat.cast_smul_eq_nsmul]
  have hinner : (∑ i : Fin n, ⟪(x i - μ) - t i, μ⟫_ℝ) =
      ⟪(∑ i : Fin n, (x i - t i)), μ⟫_ℝ - (n : ℝ) * ‖μ‖ ^ 2 := by
    have hsu : (∑ i : Fin n, ⟪(x i - μ) - t i, μ⟫_ℝ) =
        ⟪∑ i : Fin n, ((x i - μ) - t i), μ⟫_ℝ := by
      simpa using (sum_inner Finset.univ (fun i : Fin n => (x i - μ) - t i) μ).symm
    rw [hsu, hsum_u, inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
  have hconst : (∑ _i : Fin n, ‖μ‖ ^ 2) = (n : ℝ) * ‖μ‖ ^ 2 := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    exact nsmul_eq_mul n (‖μ‖ ^ 2)
  calc
    (∑ i : Fin n, ‖x i - t i‖ ^ 2)
        = ∑ i : Fin n, (‖(x i - μ) - t i‖ ^ 2
            + 2 * ⟪(x i - μ) - t i, μ⟫_ℝ + ‖μ‖ ^ 2) :=
              Finset.sum_congr rfl (fun i _ => hpoint i)
    _ = (∑ i : Fin n, ‖(x i - μ) - t i‖ ^ 2)
          + 2 * (∑ i : Fin n, ⟪(x i - μ) - t i, μ⟫_ℝ)
          + (∑ _i : Fin n, ‖μ‖ ^ 2) := by
            rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    _ = (∑ i : Fin n, ‖(x i - μ) - t i‖ ^ 2)
          + 2 * ⟪(∑ i : Fin n, (x i - t i)), μ⟫_ℝ
          - (n : ℝ) * ‖μ‖ ^ 2 := by
            rw [hinner, hconst]
            ring

/-- §2.2.285：最优平移 `μ* = centroid(x) - centroid(t)` 的精确增益
`Σ‖x_i-t_i‖² = ogcShiftedMSE(μ*) + n‖μ*‖²`。 -/
theorem ogc_optimal_shift_gain {n : ℕ} (hn : 0 < n) (x t : Fin n → E) :
    (∑ i : Fin n, ‖x i - t i‖ ^ 2) =
      ogcShiftedMSE x t (ogcCentroid x - ogcCentroid t)
        + (n : ℝ) * ‖ogcCentroid x - ogcCentroid t‖ ^ 2 := by
  set μ0 : E := ogcCentroid x - ogcCentroid t
  have hS : (∑ i : Fin n, (x i - t i)) = (n : ℝ) • μ0 := by
    rw [Finset.sum_sub_distrib, ogc_sum_eq_n_smul_centroid hn x,
      ogc_sum_eq_n_smul_centroid hn t, ← smul_sub]
  have hinner : ⟪(∑ i : Fin n, (x i - t i)), μ0⟫_ℝ = (n : ℝ) * ‖μ0‖ ^ 2 := by
    rw [hS, real_inner_smul_left, real_inner_self_eq_norm_sq]
  have h := ogc_shift_mse_decomp hn x t μ0
  rw [hinner] at h
  linarith

/-- §2.2.285：有限窗/估计误差惩罚——若平移估计偏离最优 `μ*` 为 `e`，
则中心化平方误差恰增加 `n‖e‖²`。 -/
theorem ogc_shift_error_penalty {n : ℕ} (hn : 0 < n) (x t : Fin n → E) (e : E) :
    ogcShiftedMSE x t (ogcCentroid x - ogcCentroid t + e) =
      ogcShiftedMSE x t (ogcCentroid x - ogcCentroid t) + (n : ℝ) * ‖e‖ ^ 2 := by
  set μ0 : E := ogcCentroid x - ogcCentroid t
  have hS : (∑ i : Fin n, (x i - t i)) = (n : ℝ) • μ0 := by
    rw [Finset.sum_sub_distrib, ogc_sum_eq_n_smul_centroid hn x,
      ogc_sum_eq_n_smul_centroid hn t, ← smul_sub]
  have h0 := ogc_shift_mse_decomp hn x t μ0
  have h1 := ogc_shift_mse_decomp hn x t (μ0 + e)
  have hinner0 : ⟪(∑ i : Fin n, (x i - t i)), μ0⟫_ℝ = (n : ℝ) * ‖μ0‖ ^ 2 := by
    rw [hS, real_inner_smul_left, real_inner_self_eq_norm_sq]
  have hinner1 : ⟪(∑ i : Fin n, (x i - t i)), μ0 + e⟫_ℝ =
      (n : ℝ) * ‖μ0‖ ^ 2 + (n : ℝ) * ⟪μ0, e⟫_ℝ := by
    rw [hS, inner_add_right, real_inner_smul_left, real_inner_smul_left,
      real_inner_self_eq_norm_sq]
  have hnorm : ‖μ0 + e‖ ^ 2 = ‖μ0‖ ^ 2 + 2 * ⟪μ0, e⟫_ℝ + ‖e‖ ^ 2 :=
    norm_add_sq_real μ0 e
  rw [hinner0] at h0
  rw [hinner1, hnorm] at h1
  linarith

/-- §2.2.285：因果 running-mean 递推
`μ_{k+1} = (1-β_{k+1}) μ_k + β_{k+1} m_{k+1}`，`μ_0 = m_0`。 -/
noncomputable def ogcRunMean (β : ℕ → ℝ) (m : ℕ → E) : ℕ → E
  | 0 => m 0
  | k + 1 => (1 - β (k + 1)) • ogcRunMean β m k + β (k + 1) • m (k + 1)

/-- §2.2.285：running-mean 的任意线性投影始终落在样本投影的凸包 `[a,b]` 内
（对一切 `u`；不假设分布/独立性）。 -/
theorem ogc_runmean_projection_bounds (β : ℕ → ℝ) (m : ℕ → E) (u : E) (a b : ℝ)
    (hβ0 : ∀ k : ℕ, 1 ≤ k → 0 ≤ β k)
    (hβ1 : ∀ k : ℕ, 1 ≤ k → β k ≤ 1)
    (ha : ∀ k : ℕ, a ≤ ⟪m k, u⟫_ℝ)
    (hb : ∀ k : ℕ, ⟪m k, u⟫_ℝ ≤ b) :
    ∀ n : ℕ, a ≤ ⟪ogcRunMean β m n, u⟫_ℝ ∧ ⟪ogcRunMean β m n, u⟫_ℝ ≤ b := by
  intro n
  induction n with
  | zero =>
      simp [ogcRunMean]
      exact ⟨ha 0, hb 0⟩
  | succ k ih =>
      have hβk0 : 0 ≤ β (k + 1) := hβ0 (k + 1) (Nat.succ_le_succ (Nat.zero_le k))
      have hβk1 : β (k + 1) ≤ 1 := hβ1 (k + 1) (Nat.succ_le_succ (Nat.zero_le k))
      have hstep : ⟪ogcRunMean β m (k + 1), u⟫_ℝ =
          (1 - β (k + 1)) * ⟪ogcRunMean β m k, u⟫_ℝ
            + β (k + 1) * ⟪m (k + 1), u⟫_ℝ := by
        rw [ogcRunMean, inner_add_left, real_inner_smul_left, real_inner_smul_left]
      rw [hstep]
      constructor
      · nlinarith [mul_nonneg (sub_nonneg.mpr hβk1) (sub_nonneg.mpr ih.1),
          mul_nonneg hβk0 (sub_nonneg.mpr (ha (k + 1)))]
      · nlinarith [mul_nonneg (sub_nonneg.mpr hβk1) (sub_nonneg.mpr ih.2),
          mul_nonneg hβk0 (sub_nonneg.mpr (hb (k + 1)))]

/-- §2.2.285：detached 平移的二次展开
`‖((y+εδ)-μ)-t‖² = ‖(y-μ)-t‖² + 2ε⟪(y-μ)-t,δ⟫ + ε²‖δ‖²`。
`μ` 是常数快照，展开式中不存在 `∂μ` 项；梯度只经 `(y-μ)-t`。 -/
theorem ogc_detached_shift_quadratic (y t μ δ : E) (ε : ℝ) :
    ‖((y + ε • δ) - μ) - t‖ ^ 2 =
      ‖(y - μ) - t‖ ^ 2
        + 2 * ε * ⟪(y - μ) - t, δ⟫_ℝ
        + ε ^ 2 * ‖δ‖ ^ 2 := by
  have hrewrite : ((y + ε • δ) - μ) - t = ((y - μ) - t) + ε • δ := by abel
  rw [hrewrite, norm_add_sq_real, real_inner_smul_right,
    norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  ring

/-- §2.2.285：平移去均值是等距映射——保持任意两点差（不引入量化、不压缩差异）；
所有成对差与语义连续几何在中心化后保持。 -/
theorem ogc_translation_distance_invariant (μ x y : E) :
    ‖(x - μ) - (y - μ)‖ = ‖x - y‖ := by
  have h : (x - μ) - (y - μ) = x - y := by abel
  rw [h]

/-! ### §2.2.286 TGC-RTA 锚定与自保持分层条件 dropout（RTA-SP-CDNRD）的有限代数脊柱

对应 `math/dev.md` §2.2.286。范围严格限定为：
- 变体 A 的 stop-grad 隔离与主锚点系数恒为 1 的有限和导数恒等式；
- 初始化点旧 CD-NRD 的条件 self 指标期望 `(p_m+p_j)` 与零-self 路径；
- `empty/o` 条件不含在线 z 路径时的零 encoder 方向导数（结构形式）；
- 固定循环 `C=(m,o,j,∅)` 的模 4 覆盖与 self 计数；
- 软权重 stop-grad 且不乘主锚点；
- 全局 grad-norm clip 的范数单调性与共享 clip 的间接缩放边界；
- 干净四条件风险步平均与权重 stop-grad 分离；
- 变体 B 初始化瞬时系数 `1+λw_S≥1` 的边界记录（不声称演化后不抵消）。

不形式化：自动微分实现、随机 donor/swap 分布、优化收敛、Adam 动力学、有限样本泛化、
语义/反坍缩/decoder 收益或 GPU 性能。 -/

/-- §2.2.286：条件标签（沿用 §2.2.281 索引顺序 `[∅,m,o,j]`）下的 self 指示函数。 -/
noncomputable def rtaSpSelfIndicator : Fin 4 → ℝ := ![0, 1, 0, 1]

/-- §2.2.286 P4：固定循环 `C=(m,o,j,∅)` 在全局微批序号 `q` 处的条件位置
`q mod 4`；位置 0=m、1=o、2=j、3=∅，self 位置恰为偶数位置（0/2）。 -/
def rtaSpCyclePos (q : ℕ) : Fin 4 :=
  ⟨q % 4, Nat.mod_lt q (by norm_num)⟩

/-- §2.2.286 P1：变体 A（`tilde z = sg(z)`）下，辅助项对 encoder 参数方向导数为 0，
总损失沿 encoder 参数的导数恰等于 RTA 主锚点导数（每微批系数恒为 1，不乘概率或权重）。
这里将 encoder 参数路径抽象为一维参数 `t`，`Laux r` 导数为 0 表示 stop-grad 切断；
不形式化 autograd 图。 -/
theorem rta_sp_anchor_gradient_coeff {ι : Type*} [Fintype ι]
    (Lrta Laux : ι → ℝ → ℝ) (r' aux' : ι → ℝ)
    (lam : ℝ) (w : ι → ℝ) (t0 : ℝ)
    (hR : ∀ r, HasDerivAt (Lrta r) (r' r) t0)
    (hA : ∀ r, HasDerivAt (Laux r) (aux' r) t0)
    (hA0 : ∀ r, aux' r = 0) :
    HasDerivAt
        (fun t => ∑ r, (Lrta r t + lam * w r * Laux r t))
        (∑ r, r' r) t0 ∧
      (∑ r, (r' r + lam * w r * aux' r)) = ∑ r, r' r := by
  constructor
  · refine HasDerivAt.fun_sum ?_
    intro r _
    have h := (hR r).add ((hA r).const_mul (lam * w r))
    have hz : r' r + (lam * w r) * aux' r = r' r := by
      rw [hA0 r]
      ring
    rwa [hz] at h
  · apply Finset.sum_congr rfl
    intro r _
    rw [hA0 r]
    ring

/-- §2.2.286 P2：初始化点 `W_m=I,W_o=0,b=0` 处，旧 CD-NRD 条件梯度的 self 系数
期望为 `p_m+p_j`（均匀 `p=1/4` 时为 `1/2`），且零-self 路径（`p_m=p_j=0`）为 0。
`base` 表示基准 RTA 残差梯度 `(z_m-g_m)/d`。 -/
theorem rta_sp_old_dilution_init (p : Fin 4 → ℝ) (base : ℝ) :
    (∑ s : Fin 4, p s * rtaSpSelfIndicator s * base) =
        (p 1 + p 3) * base ∧
      ((p 1 = 0 ∧ p 3 = 0) →
        (∑ s : Fin 4, p s * rtaSpSelfIndicator s * base) = 0) := by
  have hsum : (∑ s : Fin 4, p s * rtaSpSelfIndicator s * base) =
      (p 1 + p 3) * base := by
    simp [Fin.sum_univ_four, rtaSpSelfIndicator]
    ring
  refine ⟨hsum, ?_⟩
  intro h
  rw [hsum, h.1, h.2]
  ring

/-- §2.2.286：单条件线性预测器 `b + a_m W_m z_m + a_o W_o o_m`。 -/
noncomputable def rtaSpPred (a_m a_o : ℝ) (b : E) (Wm Wo : E →L[ℝ] E)
    (z o : E) : E :=
  b + a_m • Wm z + a_o • Wo o

/-- §2.2.286 P3：`a_m(S)=0`（`S∈{∅,o}`）时预测器不含在线 `z_m`，沿 encoder 参数
方向 `z + ε•δ` 的平方损失恒为常数，故方向导数为 0。 -/
theorem rta_sp_empty_cross_zero_encoder_grad
    (a_o : ℝ) (b : E) (Wm Wo : E →L[ℝ] E) (z δ g o : E) :
    HasDerivAt
      (fun ε : ℝ => ‖rtaSpPred 0 a_o b Wm Wo (z + ε • δ) o - g‖ ^ 2) 0 0 := by
  have hconst : (fun ε : ℝ =>
      ‖rtaSpPred 0 a_o b Wm Wo (z + ε • δ) o - g‖ ^ 2) =
      fun _ => ‖rtaSpPred 0 a_o b Wm Wo z o - g‖ ^ 2 := by
    funext ε
    simp [rtaSpPred]
  rw [hconst]
  exact hasDerivAt_const (0 : ℝ) (‖rtaSpPred 0 a_o b Wm Wo z o - g‖ ^ 2)

/-- §2.2.286 P4 辅助：任意连续 4 个全局位置的模 4 标签各出现一次。 -/
lemma rta_sp_label_window4 (q : ℕ) (k : Fin 4) :
    ((Finset.range 4).filter (fun r => (q + r) % 4 = k.val)).card = 1 := by
  have hcases : q % 4 = 0 ∨ q % 4 = 1 ∨ q % 4 = 2 ∨ q % 4 = 3 := by
    have := Nat.mod_lt q (by norm_num : 0 < 4)
    omega
  have hpred : ∀ r : ℕ, (q + r) % 4 = ((q % 4) + r) % 4 := by
    intro r
    omega
  simp only [hpred]
  rcases hcases with h | h | h | h <;> rw [h] <;> fin_cases k <;> decide

/-- §2.2.286：长度 `g`、从 `t*g` 开始的窗口内 self 标签数。 -/
def rtaSpSelfCount (g t : ℕ) : ℕ :=
  ((Finset.range g).filter (fun r => (t * g + r) % 2 = 0)).card

/-- §2.2.286：长度 `g`、从 `t*g` 开始的窗口内标签 `k` 出现次数。 -/
def rtaSpLabelCount (g t : ℕ) (k : Fin 4) : ℕ :=
  ((Finset.range g).filter (fun r => (t * g + r) % 4 = k.val)).card

lemma rta_sp_self_count_one (t : ℕ) :
    rtaSpSelfCount 1 t = if t % 2 = 0 then 1 else 0 := by
  unfold rtaSpSelfCount
  have ht : t % 2 = 0 ∨ t % 2 = 1 := by
    have := Nat.mod_lt t (by norm_num : 0 < 2)
    omega
  rcases ht with h | h
  · rw [Finset.range_one, Finset.filter_singleton]
    simp [h]
  · rw [Finset.range_one, Finset.filter_singleton]
    simp [h]

lemma rta_sp_self_count_four (t : ℕ) : rtaSpSelfCount 4 t = 2 := by
  unfold rtaSpSelfCount
  have hpred : ∀ r : ℕ, (t * 4 + r) % 2 = r % 2 := by
    intro r
    omega
  simp only [hpred]
  decide

/-- §2.2.286 P4：循环分层调度覆盖计数引理：
(i) 任意连续 4 个全局位置中 `m,o,j,∅` 各一次；
(ii) `g=4` 每步每标签恰一次、self 恰 2 次；
(iii) 任意 `g≥2` 每步至少 1 个 self；
(iv) `g=1` 任意连续 4 步恰有 2 次 self。 -/
theorem rta_sp_stratified_counts :
    (∀ q : ℕ, ∀ k : Fin 4,
      ((Finset.range 4).filter (fun r => (q + r) % 4 = k.val)).card = 1) ∧
    (∀ t : ℕ,
      rtaSpLabelCount 4 t 0 = 1 ∧ rtaSpLabelCount 4 t 1 = 1 ∧
      rtaSpLabelCount 4 t 2 = 1 ∧ rtaSpLabelCount 4 t 3 = 1) ∧
    (∀ t : ℕ, rtaSpSelfCount 4 t = 2) ∧
    (∀ g t : ℕ, 2 ≤ g → 1 ≤ rtaSpSelfCount g t) ∧
    (∀ t : ℕ, rtaSpSelfCount 1 t + rtaSpSelfCount 1 (t + 1) +
      rtaSpSelfCount 1 (t + 2) + rtaSpSelfCount 1 (t + 3) = 2) := by
  refine ⟨rta_sp_label_window4, ?_, rta_sp_self_count_four, ?_, ?_⟩
  · intro t
    unfold rtaSpLabelCount
    exact ⟨rta_sp_label_window4 (t * 4) 0,
      rta_sp_label_window4 (t * 4) 1,
      rta_sp_label_window4 (t * 4) 2,
      rta_sp_label_window4 (t * 4) 3⟩
  · intro g t hg
    unfold rtaSpSelfCount
    apply Nat.succ_le_of_lt
    apply Finset.card_pos.mpr
    have hpar : (t * g) % 2 = 0 ∨ (t * g) % 2 = 1 := by
      have := Nat.mod_lt (t * g) (by norm_num : 0 < 2)
      omega
    rcases hpar with h | h
    · refine ⟨0, ?_⟩
      exact Finset.mem_filter.mpr
        ⟨Finset.mem_range.mpr (by omega), by omega⟩
    · refine ⟨1, ?_⟩
      exact Finset.mem_filter.mpr
        ⟨Finset.mem_range.mpr (by omega), by omega⟩
  · intro t
    have hcases : t % 2 = 0 ∨ t % 2 = 1 := by
      have := Nat.mod_lt t (by norm_num : 0 < 2)
      omega
    rcases hcases with h | h
    · have h1 : (t + 1) % 2 = 1 := by omega
      have h2 : (t + 2) % 2 = 0 := by omega
      have h3 : (t + 3) % 2 = 1 := by omega
      simp [rta_sp_self_count_one, h, h1, h2, h3]
    · have h1 : (t + 1) % 2 = 0 := by omega
      have h2 : (t + 2) % 2 = 1 := by omega
      have h3 : (t + 3) % 2 = 0 := by omega
      simp [rta_sp_self_count_one, h, h1, h2, h3]

/-- §2.2.286 P5/P9：软权重作为历史风险状态常量时 stop-grad，且主锚点 `Lrta`
系数恒为 1、不被 `w_S` 或 `lam` 缩放；辅助项导数为显式加权和。 -/
theorem rta_sp_soft_weight_stopgrad {ι : Type*} [Fintype ι]
    (wmin wmax eps : ℝ) (m f : ι → ℝ)
    (Lrta : ℝ → ℝ) (r' : ℝ)
    (Laux : ι → ℝ → ℝ) (Laux' : ι → ℝ)
    (lam : ℝ) (t0 : ℝ)
    (hR : HasDerivAt Lrta r' t0)
    (hA : ∀ s, HasDerivAt (Laux s) (Laux' s) t0) :
    HasDerivAt
        (fun t => Lrta t +
          lam * ∑ s, cdnrdSoftWeight wmin wmax eps (m s) (f s) * Laux s t)
        (r' + lam * ∑ s,
          cdnrdSoftWeight wmin wmax eps (m s) (f s) * Laux' s) t0 := by
  have hsum := cdnrd_soft_weight_stopgrad wmin wmax eps m f
    (fun _ => (1 : ℝ)) Laux Laux' t0 hA
  have hsum' : HasDerivAt
      (fun t => ∑ s, cdnrdSoftWeight wmin wmax eps (m s) (f s) * Laux s t)
      (∑ s, cdnrdSoftWeight wmin wmax eps (m s) (f s) * Laux' s) t0 := by
    simpa using hsum
  exact hR.add (hsum'.const_mul lam)

/-- §2.2.286 P8：全局 grad-norm clip 的范数单调性。
`N = sqrt(‖g_enc‖²+‖g_h‖²) ≥ N0 = ‖g_enc‖`，故 `c(N)=min(1,M/(N+eps))`
满足 `c(N)≤c(N0)`，裁剪后的 encoder 梯度范数不增。边界：这里只证明范数单调性；
若共享 global clip，predictor 梯度会使 `c(N)` 下降并可能缩小 encoder 更新，
因此实现须将 predictor 排除在 global clip 之外或把裁剪中性作为显式审计边界。 -/
theorem rta_sp_global_clip_norm_order
    (g_enc g_h : E) (M eps : ℝ) (hM : 0 < M) (heps : 0 < eps) :
    let N := Real.sqrt (‖g_enc‖ ^ 2 + ‖g_h‖ ^ 2)
    let N0 := ‖g_enc‖
    N0 ≤ N ∧
      min 1 (M / (N + eps)) ≤ min 1 (M / (N0 + eps)) ∧
      ‖min 1 (M / (N + eps)) • g_enc‖ ≤
        ‖min 1 (M / (N0 + eps)) • g_enc‖ := by
  intro N N0
  have hsq : ‖g_enc‖ ^ 2 ≤ ‖g_enc‖ ^ 2 + ‖g_h‖ ^ 2 := by
    nlinarith [sq_nonneg ‖g_h‖]
  have hN0le : N0 ≤ N := by
    calc
      N0 = Real.sqrt (‖g_enc‖ ^ 2) := by
        rw [Real.sqrt_sq (norm_nonneg g_enc)]
      _ ≤ Real.sqrt (‖g_enc‖ ^ 2 + ‖g_h‖ ^ 2) := Real.sqrt_le_sqrt hsq
  have hden0 : 0 < N0 + eps := by
    have : 0 ≤ N0 := norm_nonneg g_enc
    linarith
  have hden : 0 < N + eps := by
    have : 0 ≤ N := Real.sqrt_nonneg _
    linarith
  have hfrac : M / (N + eps) ≤ M / (N0 + eps) :=
    div_le_div_of_nonneg_left (le_of_lt hM) hden0 (by linarith)
  have hclip : min 1 (M / (N + eps)) ≤ min 1 (M / (N0 + eps)) :=
    min_le_min (le_refl 1) hfrac
  have hcA_nonneg : 0 ≤ min 1 (M / (N + eps)) :=
    le_min zero_le_one (div_nonneg (le_of_lt hM) (le_of_lt hden))
  have hcB_nonneg : 0 ≤ min 1 (M / (N0 + eps)) :=
    le_min zero_le_one (div_nonneg (le_of_lt hM) (le_of_lt hden0))
  have hnorm_le : ‖min 1 (M / (N + eps)) • g_enc‖ ≤
      ‖min 1 (M / (N0 + eps)) • g_enc‖ := by
    rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      abs_of_nonneg hcA_nonneg, abs_of_nonneg hcB_nonneg]
    exact mul_le_mul_of_nonneg_right hclip (norm_nonneg g_enc)
  exact ⟨hN0le, hclip, hnorm_le⟩

/-- §2.2.286 P9：干净四条件风险按 optimizer step 全部条件求平均
`r_S^{(t)} = (1/n) Σ_r L_{r,S}`（不按调度只取单一条件），且权重只由历史常数
状态 `m_S,f_S` 计算；对任意参数 `t`，加权辅助项导数不含 `Dw` 项。
边界：仅有限和交换与 stop-grad 导数恒等式；不形式化 no-grad 实现、EMA 无偏性、
有限样本风险估计一致性或收益。 -/
theorem rta_sp_clean_risk_stopgrad_separation {ι : Type*} [Fintype ι]
    (n : ℕ) (_hn : 0 < n)
    (wmin wmax eps : ℝ) (m f : ι → ℝ)
    (Lstep : Fin n → ι → ℝ)
    (L : ι → ℝ → ℝ) (L' : ι → ℝ) (t0 : ℝ)
    (hL : ∀ s, HasDerivAt (L s) (L' s) t0) :
    HasDerivAt
        (fun t => ∑ s, cdnrdSoftWeight wmin wmax eps (m s) (f s) * L s t)
        (∑ s, cdnrdSoftWeight wmin wmax eps (m s) (f s) * L' s) t0 ∧
    (∑ s, cdnrdSoftWeight wmin wmax eps (m s) (f s) *
        ((1 / (n : ℝ)) * ∑ r : Fin n, Lstep r s))
      = (1 / (n : ℝ)) *
        ∑ r : Fin n, ∑ s,
          cdnrdSoftWeight wmin wmax eps (m s) (f s) * Lstep r s := by
  constructor
  · simpa using stopgrad_weighted_derivative_identity (fun _ => (1 : ℝ))
      (fun s => cdnrdSoftWeight wmin wmax eps (m s) (f s)) L L' t0 hL
  · let w : ι → ℝ := fun s => cdnrdSoftWeight wmin wmax eps (m s) (f s)
    change (∑ s, w s * ((1 / (n : ℝ)) * ∑ r : Fin n, Lstep r s)) =
      (1 / (n : ℝ)) * ∑ r : Fin n, ∑ s, w s * Lstep r s
    calc
      (∑ s, w s * ((1 / (n : ℝ)) * ∑ r : Fin n, Lstep r s))
          = ∑ s, ∑ r : Fin n, (1 / (n : ℝ)) * (w s * Lstep r s) := by
              apply Finset.sum_congr rfl
              intro s _
              calc
                w s * ((1 / (n : ℝ)) * ∑ r : Fin n, Lstep r s)
                    = (1 / (n : ℝ)) * (w s * ∑ r : Fin n, Lstep r s) := by ring
                _ = (1 / (n : ℝ)) * ∑ r : Fin n, w s * Lstep r s := by
                      rw [Finset.mul_sum]
                _ = ∑ r : Fin n, (1 / (n : ℝ)) * (w s * Lstep r s) := by
                      rw [Finset.mul_sum]
      _ = ∑ r : Fin n, ∑ s, (1 / (n : ℝ)) * (w s * Lstep r s) := by
              rw [Finset.sum_comm]
      _ = ∑ r : Fin n, (1 / (n : ℝ)) * ∑ s, w s * Lstep r s := by
              apply Finset.sum_congr rfl
              intro r _
              rw [Finset.mul_sum]
      _ = (1 / (n : ℝ)) * ∑ r : Fin n, ∑ s, w s * Lstep r s := by
              rw [Finset.mul_sum]

/-- §2.2.286：变体 B 仅在初始化瞬时（`W_m=I,W_o=0,b=0`）的 self 微批 encoder
系数为 `1+lam*w≥1`、非 self 为 1；不声称 `W_m` 演化后辅助项不与主锚点抵消。
此处记录初始化瞬时标量边界。 -/
theorem rta_sp_joint_init_scale (lam w : ℝ) (hlam : 0 ≤ lam) (hw : 0 ≤ w) :
    1 ≤ 1 + lam * w ∧
      (1 : ℝ) ≤ (if (true : Bool) then 1 + lam * w else 1) := by
  have hmul : 0 ≤ lam * w := mul_nonneg hlam hw
  constructor <;> simp [hmul]

end

end PredictabilityDecomposedTarget
