import Mathlib

/-! # 源条件 logit 残差：加性守恒与打破常数塌缩（DEV §2.2.188）

C589 显示：即使 Z 有强保护语义读出，固定词表 source-necessary cloze 在 100 步 CE 下
仍把源 logit 效应压到 0.009 nat 并塌到常数先验。候选修复是在 decoder logits 上加入
**只读 Z** 的闭式源读出残差 `R(z)`：
  logits_total = logits_decoder(z) + R(z).

本文件形式化最小代数边界：
1. `margin_add`: 加性 logit 的 gold-vs-other margin 严格可分解；
2. `combined_prefers_gold`: 若残差提供正向 margin 且 decoder 的负 margin 不足以抵消，
   合成 logit 必偏好 gold；
3. `constant_base_residual_breaks_tie`: 常数 decoder logit + 非平凡残差立即打破并列；
4. `zero_residual_recovers_decoder`: 残差为零时逐位恢复原 decoder logit；
5. `residual_not_constant_witness`: 有限 witness 表明残差可以给出非恒定排序。

**不声称**：不证明闭式分类器泛化、reader/decoder 会吸收或使用残差、训练收敛、
语义正确或任意 K/分布上的 top-1 概率。只证明 logit 层的加性分解与打破塌缩的
充分条件。
-/

namespace SourceLogitResidual

open Finset

/-- 1. 加性 logit 的 margin 分解：`margin (a+b) y z = margin a y z + margin b y z`。 -/
theorem margin_add {ι : Type*} (a b : ι → ℝ) (y z : ι) :
    ((a y + b y) - (a z + b z)) = (a y - a z) + (b y - b z) := by
  ring

/-- 2. 合成偏好充分条件：残差 margin 为 `δ>0`，decoder 的负 margin 不超过 `m<δ`，
则 `a+b` 严格偏好 `y` 而非 `z`。 -/
theorem combined_prefers_gold {ι : Type*} (a b : ι → ℝ) (y z : ι)
    (_hyz : b y - b z ≥ 0) (hbase : a y - a z > -(b y - b z)) :
    (a y + b y) - (a z + b z) > 0 := by
  have h := margin_add a b y z
  linarith

/-- 3. 常数 decoder logit 被非平凡残差打破：若 `a` 为常数而 `b y > b z`，则
`a+b` 严格偏好 `y`。 -/
theorem constant_base_residual_breaks_tie {ι : Type*} (a b : ι → ℝ) (y z : ι)
    (hc : a y = a z) (hb : b y > b z) :
    (a y + b y) - (a z + b z) > 0 := by
  have h := margin_add a b y z
  linarith

/-- 4. 零残差逐位恢复 decoder：`a + 0 = a`。 -/
theorem zero_residual_recovers_decoder {ι : Type*} (a : ι → ℝ) :
    (fun i => a i + 0) = a := by
  funext i
  simp

/-- 5. 非恒定残差 witness：在两类上，残差 `[0,1]` 对两类给出不同分数；常数 base 下
合成 top-1 为类 1（对类 1 的 one-hot 分类正确）。 -/
theorem residual_not_constant_witness :
    ∃ (a b : Fin 2 → ℝ), a 0 = a 1 ∧ b 0 ≠ b 1 ∧
      ((a 0 + b 0) < (a 1 + b 1)) := by
  refine ⟨fun _ => 0, fun i => if i = 0 then 0 else 1, rfl, ?_, ?_⟩
  · norm_num
  · norm_num

end SourceLogitResidual
