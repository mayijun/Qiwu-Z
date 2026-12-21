import Mathlib

/-!
# 可预测语义目标的可辨识性边界（DEV §2.2.260）

对应 `math/dev.md` §2.2.260。C799 显示确定性条件期望目标（仅依赖另一模态特征）
把同图多 caption 的 P0 pair margin 降到 teacher actual 的 8.1%；C800 显示 rest>64
携带语义 margin。本文件形式化点对点目标的边界：

若目标 `T : X → (Fin d → ℝ)` 只依赖另一模态特征 `x`，则对共享同一 `x` 的两个
观测（例如同图 caption A/B），任何只依赖 `(z, T x)` 的逐点平方损失在两个观测上
完全相同，因而无法产生 pair margin。要区分同一 `x` 下的不同观测，目标必须依赖
两个模态的联合信息 `J : X → Y → (Fin d → ℝ)`。

本文件证明：
- `sqLoss_same_target`：同一目标向量给出相同平方损失；
- `pointwise_target_pair_margin_zero`：点对点目标在同一 `x` 下的 pair margin 为 0；
- `joint_target_pair_margin_nonzero`：联合目标可以给出非零 pair margin（d=1 构造）。
-/

namespace PredictabilityTarget

open scoped BigOperators

variable {d : ℕ}

/-- 逐点平方损失 `Σ_j (z_j - t_j)^2`。 -/
def sqLoss (z t : Fin d → ℝ) : ℝ :=
  ∑ j, (z j - t j) ^ 2

/-- 同图两观测的 pair margin：B 的损失减 A 的损失。 -/
def pairMargin (z tA tB : Fin d → ℝ) : ℝ :=
  sqLoss z tB - sqLoss z tA

lemma sqLoss_same_target (z t : Fin d → ℝ) : sqLoss z t = sqLoss z t := rfl

/-- 只依赖另一模态特征 `x` 的点对点目标，在同一 `x` 下的两个观测上目标相同。 -/
lemma pointwise_target_same_target {X : Type*} (T : X → (Fin d → ℝ))
    {xA xB : X} (h : xA = xB) : T xA = T xB := by
  rw [h]

/-- 点对点目标无法区分共享同一另一模态特征的两个观测。 -/
theorem pointwise_target_pair_margin_zero {X : Type*} (T : X → (Fin d → ℝ))
    (z : Fin d → ℝ) {xA xB : X} (h : xA = xB) :
    pairMargin z (T xA) (T xB) = 0 := by
  simp [pairMargin, pointwise_target_same_target T h]

/-- 联合目标 `J : X → Y → (Fin d → ℝ)` 可以产生非零 pair margin（d=1 构造）。 -/
theorem joint_target_pair_margin_nonzero :
    ∃ (J : Unit → Bool → (Fin 1 → ℝ)) (z : Fin 1 → ℝ),
      pairMargin z (J () true) (J () false) ≠ 0 := by
  refine ⟨fun _ b _ => if b then 0 else 1, fun _ => 0, ?_⟩
  simp [pairMargin, sqLoss]

end PredictabilityTarget
