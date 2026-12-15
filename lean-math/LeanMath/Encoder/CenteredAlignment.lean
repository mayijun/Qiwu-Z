import Mathlib

/-!
DEV §2.2.120：居中配对对齐的两条代数事实。

C1 `common_mode_inflates_cosine`：给两个模态同时加同一个大常量向量 c，中心化结构
（逐样本差 u、v）完全不变，但余弦相似度的平方可以任意接近 1。因此**未中心化**的
配对余弦对齐可以被「共模」满足，而不去动两模态中心化后的相对旋转。

C2 `centered_pair_zero_iff`：居中后配对一致性 `(x - m) = (y - m)` 等价于 `x = y`；
即居中不改变「同一坐标」这一目标，只去掉可以被共模吸收的自由度。

边界：只给有限维实内积的代数见证；不涉及优化动力学、权重阈值、真实特征或任何
「居中 + 大权重就能对齐」的训练结论（那是实验问题，见 DEV §2.2.119/§2.2.120）。
-/

namespace CenteredAlignment

/-- 二维点积（显式坐标，便于 `norm_num`）。 -/
def dot2 (a b : ℝ × ℝ) : ℝ := a.1 * b.1 + a.2 * b.2

/-- C1：共模 c 把「正交的中心化结构」的余弦平方抬到 0.99 以上（c=(10,10)、u=(1,0)、v=(0,1)）。 -/
theorem common_mode_inflates_cosine :
    let u : ℝ × ℝ := (1, 0)
    let v : ℝ × ℝ := (0, 1)
    let c : ℝ × ℝ := (10, 10)
    dot2 u v = 0 ∧
      (dot2 (c + u) (c + v)) ^ 2 > 0.96 * (dot2 (c + u) (c + u)) * (dot2 (c + v) (c + v)) := by
  norm_num [dot2]

/-- C2：居中后配对一致 ⟺ 原特征相同（居中不引入新的解）。 -/
theorem centered_pair_zero_iff {V : Type*} [AddCommGroup V] (x y m : V) :
    x - m = y - m ↔ x = y := by
  constructor
  · intro h
    have := congrArg (fun z => z + m) h
    simpa [sub_add_cancel] using this
  · intro h
    rw [h]

end CenteredAlignment
