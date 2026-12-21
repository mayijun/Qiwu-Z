import Mathlib
import LeanMath.InfoTheory.FiberConditionalLikelihood

/-!
# 上下文条件化 fiber 几何的有限代数脊柱（DEV §2.2.265，候选无关 P1/P2/P3/P4/P5/P6）

对应 `math/dev.md` §2.2.265（C813 全负后 Q5 第一路线：把无条件 fiber 分布
`p(t | i)` 改为上下文条件化 `p(t | i, c)`）。本文件只证明候选无关的有限维/有限和
代数事实，作为后续 CG-RC / CG-FCL-C / CG-MCE 候选专属推导的脊柱：

- `added_orthogonal_component_residual_le`（P1）：若旧残差可分解为“新增可解释分量
  `d` + 新残差 `rC`”且 `d ⟂ rC`，则 `‖rC‖² ≤ ‖d + rC‖²`。这是总体最小二乘加入
  条件变量后残差方差嵌套、总体 `R²` 单调的正交投影步骤；不声称交叉拟合/留出 `R²`
  逐折单调（有限样本可能反转，见 §2.2.265 Stage-0 估计量敏感性）。
- `sum_sq_around_decomp`（P2）：任意中心 `c` 与给定均值 `μ` 之间的平方和分解
  `∑(y-c)² = ∑(y-μ)² + n(μ-c)²`（要求 `∑(y-μ)=0`），是有限总体
  within/between（law of total variance）分解的代数构件。
- `conditional_mi_nonneg_of_joint_product`（P3）：有限原子上，只要条件互信息被写成
  联合分布对“条件乘积分布”的 KL，其非负性就是已验证的
  `PredictabilityFiberConditionalLikelihood.fiberKL_nonneg`（Gibbs 不等式）。
  随机变量/条件分布到该有限原子的映射不在本文件内形式化。
- `projected_score_residual_invariant` / `residual_coordinate_loss_invariant`（P4）：
  若条件分数只依赖线性投影 `P z` 且 `P r = 0`（`r` 为不可预测残差方向），则沿 `r`
  扰动不改变分数与任意标量损失——CG-RC 残差中立强形式的线性原型。
- `erase_context_card` / `context_role_changes_candidate_set` /
  `conditional_candidate_set_singleton_zero`（P5）：上下文候选集大小为 `K-1`；
  交换 context/target 角色（`a≠b`）一般得到不同候选集（非置换对称）；`K=2` 时
  排除上下文后候选集只有一个成员，其软目标 CE 恒为 0（复用 §2.2.264 定理），
  故在线 K=2 不得使用成员分布臂，必须走 token 条件分支。
- `token_weighted_delta` / `donor_own_sign`（P6）：编辑位/common 位加权 CE 恒等式
  与 `donor-own = -(own-donor)` 符号换算（对应 `dev/common/edited_token_ce.py`）。

**不形式化**：条件期望算子的存在性与估计一致性、交叉拟合 R² 的有限样本排序、
教师 `q_IC`/核参数构造与 H-PG1 语义有效性、任何训练收敛/泛化/端到端 decoder
可消费性/GPU 收益。这些仍属 `math/dev.md` §2.2.265 的待证流程，需要新的全折
冻结探针与训练前预注册。
-/

namespace ContextConditionalFiber

open scoped BigOperators

/-! ## P1：加入正交可解释分量后残差能量不增 -/

section Projection

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 若旧残差 `d + rC` 中新增分量 `d` 与新残差 `rC` 正交，则新残差平方范数不大于
旧残差平方范数。对应 nested projection 的 Pythagorean 步骤。 -/
theorem added_orthogonal_component_residual_le (d rC : E)
    (h : inner ℝ d rC = 0) :
    ‖rC‖ ^ 2 ≤ ‖d + rC‖ ^ 2 := by
  rw [norm_add_sq_real, h]
  simp only [mul_zero, add_zero]
  exact le_add_of_nonneg_left (sq_nonneg ‖d‖)

/-- 条件分数 `inner q (P z)` 只依赖投影坐标：沿满足 `P r = 0` 的残差方向 `r`
扰动，分数不变。 -/
theorem projected_score_residual_invariant
    (P : E →ₗ[ℝ] E) (q z r : E) (hPr : P r = 0) :
    inner ℝ q (P (z + r)) = inner ℝ q (P z) := by
  rw [map_add, hPr, add_zero]

/-- 任意标量损失 `ℓ` 复合上述投影分数后，对同一残差方向同样不变（CG-RC
残差中立强形式的线性原型）。 -/
theorem residual_coordinate_loss_invariant (ℓ : ℝ → ℝ)
    (P : E →ₗ[ℝ] E) (q z r : E) (hPr : P r = 0) :
    ℓ (inner ℝ q (P (z + r))) = ℓ (inner ℝ q (P z)) := by
  rw [projected_score_residual_invariant P q z r hPr]

end Projection

/-! ## P2：有限平方和围绕任意中心的分解 -/

/-- 给定 `μ` 满足 `∑ (y i - μ) = 0`（即 `μ` 为有限总体均值），围绕任意中心 `c`
的平方和等于围绕 `μ` 的平方和加上 `n(μ-c)²`。这是有限总体方差 within/between
（law of total variance）分解的核心代数恒等式。 -/
theorem sum_sq_around_decomp {ι : Type*} [Fintype ι]
    (y : ι → ℝ) (μ c : ℝ) (hμ : ∑ i : ι, (y i - μ) = 0) :
    ∑ i : ι, (y i - c) ^ 2 =
      ∑ i : ι, (y i - μ) ^ 2 + (Fintype.card ι : ℝ) * (μ - c) ^ 2 := by
  have hpoint : ∀ i : ι,
      (y i - c) ^ 2 =
        (y i - μ) ^ 2 + 2 * (y i - μ) * (μ - c) + (μ - c) ^ 2 :=
    fun i => by ring
  calc
    ∑ i : ι, (y i - c) ^ 2
        = ∑ i : ι,
            ((y i - μ) ^ 2 + 2 * (y i - μ) * (μ - c) + (μ - c) ^ 2) :=
          Finset.sum_congr rfl (fun i _ => hpoint i)
    _ = ∑ i : ι, (y i - μ) ^ 2
          + (∑ i : ι, 2 * (y i - μ)) * (μ - c)
          + ∑ _i : ι, (μ - c) ^ 2 := by
          rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_mul]
    _ = ∑ i : ι, (y i - μ) ^ 2 + (Fintype.card ι : ℝ) * (μ - c) ^ 2 := by
          have hcross : (∑ i : ι, 2 * (y i - μ)) = 0 := by
            rw [← Finset.mul_sum, hμ, mul_zero]
          have hconst : (∑ _i : ι, (μ - c) ^ 2)
              = (Fintype.card ι : ℝ) * (μ - c) ^ 2 := by
            rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
          rw [hcross, zero_mul, add_zero, hconst]

/-! ## P3：条件互信息非负归约为已验证的有限 KL 非负 -/

/-- 在有限原子类型 `κ` 上，若条件互信息被表示为联合分布 `joint` 对条件乘积分布
`prod` 的 KL，且二者严格为正、各自归一化，则该 KL 非负。直接复用
`FiberConditionalLikelihood.fiberKL_nonneg`（Gibbs 不等式），不另证。 -/
theorem conditional_mi_nonneg_of_joint_product {κ : Type*} [Fintype κ]
    (joint prod : κ → ℝ)
    (hj : ∀ k, 0 < joint k) (hp : ∀ k, 0 < prod k)
    (hjs : ∑ k, joint k = 1) (hps : ∑ k, prod k = 1) :
    0 ≤ PredictabilityFiberConditionalLikelihood.fiberKL joint prod :=
  PredictabilityFiberConditionalLikelihood.fiberKL_nonneg
    joint prod hj hp hjs hps

/-! ## P5：上下文角色非对称与 K=2 成员分布平凡 -/

section FiberRoles

variable {α : Type*} [DecidableEq α]

/-- 排除上下文成员后的条件候选集大小为 `K-1`。 -/
theorem erase_context_card (s : Finset α) (a : α) (ha : a ∈ s) :
    (s.erase a).card = s.card - 1 :=
  Finset.card_erase_of_mem ha

/-- 交换上下文/目标角色（`a ≠ b`）会改变候选集：`b` 在 `s.erase a` 中却不在
`s.erase b` 中，故上下文条件分布不是无序 fiber 上的置换对称分布。 -/
theorem context_role_changes_candidate_set (s : Finset α) {a b : α}
    (hb : b ∈ s) (hne : a ≠ b) :
    s.erase a ≠ s.erase b := by
  intro h
  have hba : b ∈ s.erase a := Finset.mem_erase.mpr ⟨hne.symm, hb⟩
  rw [h] at hba
  exact Finset.notMem_erase b s hba

/-- `K=2` 且排除上下文后只剩一个候选成员，其软目标 CE 恒为 0（复用 §2.2.264
`fiberCE_fin_one_zero`）。因此成员分布臂在在线 K=2 通道无梯度，必须旁路到
token 级条件分支。 -/
theorem conditional_candidate_set_singleton_zero
    (t p : Fin 1 → ℝ) (ht : t 0 = 1) (hp : p 0 = 1) :
    PredictabilityFiberConditionalLikelihood.fiberCE t p = 0 :=
  PredictabilityFiberConditionalLikelihood.fiberCE_fin_one_zero t p ht hp

end FiberRoles

/-! ## P6：token 位加权恒等式与 donor/own 符号换算 -/

/-- 行均 CE 的全量均值等于编辑位与共享位按位数加权的平均
`(nE·dE + nC·dC)/(nE+nC)`；分母非零时与权重形式等价。 -/
theorem token_weighted_delta (nE nC dE dC : ℝ) (hsum : nE + nC ≠ 0) :
    (nE * dE + nC * dC) / (nE + nC) =
      (nE / (nE + nC)) * dE + (nC / (nE + nC)) * dC := by
  field_simp [hsum]

/-- 探针 JSON 的 `ce_delta = ce_own - ce_donor` 与验收模板的 `donor-own` 列
符号相反：`donor - own = -(own - donor)`。 -/
theorem donor_own_sign (own donor : ℝ) :
    donor - own = -(own - donor) := by
  ring

end ContextConditionalFiber
