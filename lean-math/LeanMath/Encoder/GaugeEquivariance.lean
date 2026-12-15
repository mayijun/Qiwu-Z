import Mathlib

/-!
DEV §2.2.119.4(10p)：坐标对齐（一致换基）的不可观测性。

设 `R` 是正交的线性等距（`LinearIsometryEquiv`）。两条事实：

1. **换基恒等式**：把输入换成 `R z`、同时把消费者权重换成 `W ∘ R`，输出逐点不变
   （`gauge_subst`）；因此「一致换基」不改变模型的任何函数值，只改变共享坐标。
2. **余弦在共同旋转下不变**：`cos (R x) (R y) = cos x y`（`cos_map_map`）。所以
   若特征与冻结锚行**同步**旋转，锚 AP 不变；反之只转特征就会改变锚读数——这正是
   `AnchorCosineDilution` 描述的稀释效应。

边界：只覆盖正交/线性等距与线性消费者；不含非线性模块、优化器状态、统计缓冲
（M̄/FIFO）在换基下的重标定，也不含 `R` 由有限样本估计带来的误差。
-/

namespace GaugeEquivariance

open scoped InnerProductSpace

variable {E F : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- 一致换基：`W (R z) = (W ∘ R) z`（消费者权重同步左乘 `R` 时输出不变）。 -/
theorem gauge_subst (W : E →ₗ[ℝ] F) (R : E →ₗ[ℝ] E) (z : E) :
    W (R z) = (W.comp R) z := rfl

/-- 正交等距下余弦不变：`cos (R x) (R y) = cos x y`。 -/
theorem cos_map_map (R : E ≃ₗᵢ[ℝ] E) (x y : E) :
    inner ℝ (R x) (R y) / (‖R x‖ * ‖R y‖) = inner ℝ x y / (‖x‖ * ‖y‖) := by
  rw [R.inner_map_map, R.norm_map, R.norm_map]

/-- 特征与锚行同步旋转时锚余弦不变（锚 AP 的逐词分数因此不变）。 -/
theorem anchor_cos_invariant (R : E ≃ₗᵢ[ℝ] E) (x a : E) :
    inner ℝ (R x) (R a) / (‖R x‖ * ‖R a‖) = inner ℝ x a / (‖x‖ * ‖a‖) :=
  cos_map_map R x a

/-- 正交换基不改变任意一组向量的 Gram 矩阵；PR/协方差谱/锚内积都是 Gram 的函数，
故它们在一致（特征与锚同步）换基下不变。 -/
theorem gram_invariant {ι : Type*} (R : E ≃ₗᵢ[ℝ] E) (z : ι → E) (i j : ι) :
    inner ℝ (R (z i)) (R (z j)) = inner ℝ (z i) (z j) :=
  R.inner_map_map _ _

end GaugeEquivariance
