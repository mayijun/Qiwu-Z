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

end

end PredictabilityDecomposedTarget
