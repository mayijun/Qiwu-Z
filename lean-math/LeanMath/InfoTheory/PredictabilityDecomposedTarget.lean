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

end

end PredictabilityDecomposedTarget
