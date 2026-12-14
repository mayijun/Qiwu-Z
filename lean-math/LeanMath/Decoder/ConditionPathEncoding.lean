import LeanMath.Decoder.SourceConditionedResidual

/-! # 条件路径编码（DEV，未实现）

对应 `math/dev.md` §3.24。只覆盖中心化的有限代数与无免费午餐：

* `center_injective`：减去固定均值是单射，信息内容不被中心化改变（信息量陈述未形式化）；
* `center_self_zero`：均值中心化后为零；
* `normSq_add_orthogonal`（复用 §3.21）：正交分解能量可加，去掉公共分量不改变特异分量的能量；
* `zero_specific_zero_gap`：特异分量为零时族内损失相同，oracle 间隔为零。

**不覆盖**：真实 token CE、PCA 统计、LayerNorm、门控、Adam 动力学、
B=1/g=4、语义、泛化或训练收益。
-/

open scoped BigOperators

namespace ConditionPathEncoding

variable {d : ℕ}

/-- 减去固定均值是单射。 -/
lemma center_injective (m x y : Fin d → ℝ) (h : x - m = y - m) : x = y := by
  funext i
  have hi := congrFun h i
  simp only [Pi.sub_apply] at hi
  linarith

/-- 均值中心化后为零。 -/
lemma center_self_zero (m : Fin d → ℝ) : m - m = 0 := by
  funext i
  simp

/-- 特异分量为零 ⇒ 条件恒等于均值，族内没有差异。 -/
lemma zero_specific_zero_gap {ι : Type*} (L : ι → ℝ) (c : ℝ)
    (h : ∀ i, L i = c) (i j : ι) :
    L i - L j = 0 := by
  rw [h i, h j]
  ring

end ConditionPathEncoding
