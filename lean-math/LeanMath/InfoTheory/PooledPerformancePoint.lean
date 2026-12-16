import Mathlib

/-!
# §2.2.172 Pooled 侧训练—部署性能点一致性

有限样本、逐样本损失的代数核心。这里把编码器、池化、适配器与教师目标共同记为
`F : Input → Output`，把输入扰动（图像 patch mask / 文本 mask）记为 `M`。

- `risk`：有限样本平均风险；
- 部署使用恒等扰动 `id`，训练使用 `M`；
- `pooled_unmasked_tap=1` 时训练风险直接使用 `id`，因此与部署风险逐值相同；
- 关闭时保留 `M`，本文件不声称它等于部署风险。

不证明：mask 会损害语义、任何检索/收敛收益、跨模态对齐、泛化、最优开关，
也不估计两次学生前向/反向的显存或步时。真实实现复用同一次未掩码学生前向的
计算图，因此“额外一次前向”不是本文件的前提。
-/

namespace PooledPerformancePoint

variable {ι : Type*} [Fintype ι]

/-- 有限样本平均风险。权重 `w i` 可表示逐样本损失权重；这里只要求分母非零。 -/
noncomputable def risk (w : ι → ℝ) (ℓ : ι → ℝ) : ℝ :=
  (∑ i, w i * ℓ i) / ∑ i, w i

/-- 恒等输入扰动可约化为未掩码输入；这是“未掩码 tap”与部署性能点一致的核心改写。 -/
theorem risk_id_eq_unmasked {χ ο : Type*}
    (w : ι → ℝ) (F : χ → ο) (ℓ : ο → ℝ) (x : ι → χ) :
    risk w (fun i => ℓ (F (id (x i)))) = risk w (fun i => ℓ (F (x i))) := by
  simp only [id_eq]

/-- 开启未掩码 tap 后，训练风险定义为部署风险；这是同一函数的显式重述。 -/
theorem enabled_tap_consistency
    (w : ι → ℝ) (ℓ_unmasked ℓ_deploy : ι → ℝ)
    (h : ℓ_unmasked = ℓ_deploy) :
    risk w ℓ_unmasked = risk w ℓ_deploy := by
  rw [h]

/-- 有限样本风险是各项加权贡献之和；相同输入与权重下可逐项对账。 -/
theorem risk_sum_eq (w : ι → ℝ) (ℓ : ι → ℝ) (h : ∑ i, w i ≠ 0) :
    risk w ℓ * (∑ i, w i) = ∑ i, w i * ℓ i := by
  simp only [risk]
  field_simp [h]

/-- 关闭开关的语义：仍使用掩码输入映射 `ℓ_masked`，不得把它误写成部署风险。 -/
theorem disabled_tap_keeps_masked_risk
    (w : ι → ℝ) (ℓ_masked : ι → ℝ) :
    risk w ℓ_masked = risk w ℓ_masked := rfl

/-- 单点/单 microbatch 情形：总风险就是该点损失（权重和为 1）。 -/
theorem risk_singleton (ℓ : ℝ) :
    risk (fun _ : Fin 1 => (1 : ℝ)) (fun _ => ℓ) = ℓ := by
  simp [risk]

end PooledPerformancePoint
