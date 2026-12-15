import Mathlib

/-! # 码空间 InfoNCE 的两个代数核心：塌缩驻点与等 logit 损失

对应 `math/dev.md` §3.19.8.17 的 S22a–S22c。目标是 C404 §30 的实测结论：
教师模仿只解释两侧直接余弦的 19%，残差共享分量占 81%，所以把对齐直接写在码空间
（同一对的 \(c_i,c_t\) 互相最近，负键是 FIFO 历史码）比继续逼近教师更符合证据。

本文件形式化三件事（都**不**涉及优化动力学）：

* **T1（残差定义）**：切向梯度只经由残差 \(r=\sum_j p_j\hat k_j-\hat k_+\) 进入；
  `residual` 就是这个量。
* **T2（塌缩驻点）**：若所有键相同 \(k_j=c\)、正键 \(k_+=c\)，且权重和 \(\sum_j p_j=1\)，
  则残差为零 ⇒ 归一化切向梯度为零。即**全塌缩是 query 子问题的驻点**。
  Lean：`residual_zero_of_const_keys`。
* **T3（等 logit 损失）**：等 logit 时 softmax 交叉熵等于 \(\log K\)（K 为候选数），
  所以塌缩点的损失是等 logit 配置下的最大值，而不是极小。
  Lean：`equal_logit_ce_eq_log_card`。
* **T4（径向 ⇒ 切向梯度为零）**：若残差与 `z` 共线，则它与所有垂直于 `z` 的方向正交，
  于是归一化切向梯度为零；与 `PatchColorStationarity.residual_radial_of_tangent_orthogonal`
  （反向）合起来就是「切向梯度为零 ⇔ 残差径向」。
  Lean：`residual_orthogonal_of_parallel`。

边界（必须一起读）：
- T2/T3 只说明塌缩点是驻点且损失为 \(\log K\)，**不**说明优化会停在它那里，也不说明
  FIFO 滞后能保证离开它；后者需要 S22c 的键非退化性假设。
- T4 只处理切向投影；它不覆盖 `softmax` 对 `q` 的显式依赖（真实梯度里 \(p\) 也随 \(q\) 变），
  因此这里刻画的是「固定 p 的方向导数」，不是完整 \(\nabla_q\mathcal L\)。
- 全部为有限维代数，不涉及温度量级、FIFO 长度、滞后偏差或收敛速率。
-/

namespace ZeroSpaceInfoNCE

open Finset

open scoped BigOperators InnerProductSpace

section residual

variable {ι : Type*} [Fintype ι]
variable {V : Type*} [AddCommGroup V] [Module ℝ V]

/-- 切向梯度里出现的残差：\(\sum_j p_j k_j - k_+\)。 -/
noncomputable def residual (p : ι → ℝ) (k : ι → V) (kp : V) : V :=
  (∑ j, p j • k j) - kp

/-- T2：所有键相同且权重和为 1 时残差为零（全塌缩是驻点）。 -/
theorem residual_zero_of_const_keys (p : ι → ℝ) (c : V) (hp : (∑ j, p j) = 1) :
    residual p (fun _ => c) c = 0 := by
  have hsum : (∑ j, p j • c) = c := by
    rw [← Finset.sum_smul, hp, one_smul]
  simp [residual, hsum]

/-- T2（改写）：塌缩点上残差为零的等价形式，便于与 §3.19.8.17 的式 (8.17-S22b) 对齐。 -/
theorem const_keys_residual_eq (p : ι → ℝ) (c : V) (hp : (∑ j, p j) = 1) :
    (∑ j, p j • (fun _ => c) j) = c := by
  rw [← Finset.sum_smul, hp, one_smul]

end residual

section logit

variable {ι : Type*} [Fintype ι]

/-- T3：等 logit 时 softmax 交叉熵等于 \(\log K\)。 -/
theorem equal_logit_ce_eq_log_card (z : ℝ) (hcard : (0 : ℝ) < (Fintype.card ι : ℝ)) :
    Real.log (∑ _j : ι, Real.exp z) - z = Real.log (Fintype.card ι : ℝ) := by
  have hsum : (∑ _j : ι, Real.exp z) = (Fintype.card ι : ℝ) * Real.exp z := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [hsum, Real.log_mul (ne_of_gt hcard) (Real.exp_ne_zero z), Real.log_exp]
  ring

/-- T3（补充）：等 logit 的损失严格大于 0（K ≥ 2 时），因此塌缩点不是零损失。 -/
theorem equal_logit_ce_pos (z : ℝ) (hcard : (1 : ℝ) < (Fintype.card ι : ℝ)) :
    0 < Real.log (∑ _j : ι, Real.exp z) - z := by
  have hcard_pos : (0 : ℝ) < (Fintype.card ι : ℝ) := lt_trans zero_lt_one hcard
  rw [equal_logit_ce_eq_log_card z hcard_pos]
  exact Real.log_pos hcard

end logit

section tangent

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- T4：残差与 `z` 共线 ⇒ 它与所有垂直于 `z` 的方向正交（切向梯度为零）。 -/
theorem residual_orthogonal_of_parallel (z r v : V) (lam : ℝ) (hr : r = lam • z)
    (hv : ⟪v, z⟫_ℝ = 0) : ⟪r, v⟫_ℝ = 0 := by
  rw [hr, real_inner_smul_left]
  have hzv : ⟪z, v⟫_ℝ = 0 := by
    rw [real_inner_comm]
    exact hv
  rw [hzv, mul_zero]

end tangent

end ZeroSpaceInfoNCE
