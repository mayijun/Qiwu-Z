import Mathlib

/-! # 池化侧坐标分配：加性旁路是 gauge，只有降秩投影是约束（§2.2.163 / README §3.36）

实验背景（`experiments/2026-12-16_frame-calibration-cost` README §3.28–§3.36）：
core 的 6 个块把 pooled 读数从 precore 的 .276/.328 压到 final 的 .194/.243
（fit1024、2×512、chance .00195），而逐 token 归一化 + 池化只花 2–4%（§3.29），
去掉 6 个块后 final ≈ precore（A_core0，§3.35）。要把 precore 的读数带回 final，
只有改 **core 的输出通道** 这一条路。候选有两族：

* 加性旁路 $z=A\,\bar h+B\,\bar c$（标量门、对角缩放、零初始化线性旁路都属此族）；
* 坐标分配 $z=P\,\bar h+(I-P)\,\bar c$（$P$ 为秩 $k$ 正交投影）。

本文件形式化两族的**本质差别**（不涉及优化动力学）：

1. `postmap_surjective`：**任何可逆后映射都是 gauge**。给定可逆 $L$，对任意目标
   $g$ 都存在 $g'$ 使 $L\circ g'=g$ ⇒ 若 core 的末层可训练，$A,B$ 可逆的加性旁路
   与"直接让 core 输出"的可达函数类相同，只改优化初值，不构成持久约束。
2. `split_readout_exact`：**保护维上的读出逐位精确**。$f\circ P=f$（只读保护维的线性
   泛函）⇒ $f(Px+(I-P)y)=f(x)$：坐标分配不付任何污染代价。
3. `split_protected_coords`：**保护维不被改写**。$P^2=P$ ⇒ $P(Px+(I-P)y)=Px$：
   core 的输出无法进入保护维（这是"持久"的代数形态）。
4. `ols_risk_monotone` / `ols_risk_sum_gt` / `mix_no_interior_max`：**加性混合必衰减**。
   在标量高斯模型 $x=t+\varepsilon$、$z=x+c$（噪声独立、方差 $b,c$）下，从 $z$ 读 $t$ 的
   最优线性风险 $a(b+c)/(a+b+c)$ 严格大于从 $x$ 读的 $ab/(a+b)$，差为 $a^2c/((a+b)(a+b+c))>0$；
   且对任意混合权重 $\alpha>0$ 风险严格上升 ⇒ "凸混合没有内部极大"（§3.31 实测）的机制，
   最优权重在噪声支路为 0。

**边界（本文件不证）**：不证 SGD 会保留/放弃某条通道；不证 JEPA 损失不退化；不证 top-1
检索的定量变化（§3.36 的曲线是实测）；$P$ 的选取（保护哪个子空间）是标定量，不是定理；
标量高斯模型是"加性必衰减"的最小模型，不是对实际分布的断言。
-/

namespace PooledSubspaceSplit

section Linear

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- S1：可逆后映射不缩小可达函数类 —— 对任意目标线性映射 `g`，都存在 `g'` 使
`L ∘ g' = g`。⇒ 标量门 / 对角缩放 / 可逆线性旁路都是 gauge，不是结构约束。 -/
theorem postmap_surjective (L : E ≃ₗ[ℝ] E) (g : E →ₗ[ℝ] E) :
    ∃ g' : E →ₗ[ℝ] E, ∀ z, L (g' z) = g z :=
  ⟨L.symm.toLinearMap.comp g, fun z => by simp⟩

/-- S2：只读保护维的线性泛函（`f ∘ P = f`）在坐标分配后逐位复现原读数。 -/
theorem split_readout_exact (P : E →ₗ[ℝ] E) (f : E →ₗ[ℝ] ℝ)
    (hf : ∀ z, f (P z) = f z) (x y : E) :
    f (P x + (y - P y)) = f x := by
  simp [map_add, map_sub, hf]

/-- S3：幂等投影下保护维等于 `P x`，core 支路无法改写它。 -/
theorem split_protected_coords (P : E →ₗ[ℝ] E) (hP : ∀ z, P (P z) = P z) (x y : E) :
    P (P x + (y - P y)) = P x := by
  simp [map_add, map_sub, hP]

/-- S5（池化交换）：任意逐 token 权重 `w i` 下，先逐 token 分配再求和，等于先对
两路 token 加权求和再分配。除以有效 token 数即 masked mean，因此该恒等式说明
post-pool 读出与 token-level 分配对**池化向量**相同，但不涉及 decoder/其他 token 消费者。 -/
theorem split_weighted_sum_commute {ι : Type*} (s : Finset ι) (w : ι → ℝ)
    (P : E →ₗ[ℝ] E) (x y : ι → E) :
    ∑ i ∈ s, w i • (P (x i) + (y i - P (y i))) =
      P (∑ i ∈ s, w i • x i) +
        ((∑ i ∈ s, w i • y i) - P (∑ i ∈ s, w i • y i)) := by
  simp only [map_sum, map_smul, smul_add, smul_sub]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]

end Linear

section Oblique

variable {d k : ℕ}

/-- S3a：显式斜投影 $P=X(Y^TX)^{-1}Y^T$ 幂等，只需交叉矩阵可逆。
`X : Matrix (Fin d) (Fin k) ℝ` 是被保护泛函的列，`Y` 给出补空间尺度。
`head`/`core` 两种实现分别取 $(X,Y)=(U_x,U_y)$ 或交换二者，均适用。 -/
theorem oblique_projection_idempotent
    (X Y : Matrix (Fin d) (Fin k) ℝ)
    (hM : IsUnit (Y.transpose * X).det) :
    (X * (Y.transpose * X)⁻¹ * Y.transpose) *
        (X * (Y.transpose * X)⁻¹ * Y.transpose)
      = X * (Y.transpose * X)⁻¹ * Y.transpose := by
  calc
    (X * (Y.transpose * X)⁻¹ * Y.transpose) *
        (X * (Y.transpose * X)⁻¹ * Y.transpose)
        = X * ((Y.transpose * X)⁻¹ * (Y.transpose * X) *
            (Y.transpose * X)⁻¹) * Y.transpose := by
          simp only [Matrix.mul_assoc]
    _ = X * (Y.transpose * X)⁻¹ * Y.transpose := by
          rw [Matrix.nonsing_inv_mul _ hM, Matrix.one_mul]

/-- S3b：斜投影精确保护 $X$ 的列空间：$PX=X$。 -/
theorem oblique_projection_fixes_left
    (X Y : Matrix (Fin d) (Fin k) ℝ)
    (hM : IsUnit (Y.transpose * X).det) :
    (X * (Y.transpose * X)⁻¹ * Y.transpose) * X = X := by
  calc
    (X * (Y.transpose * X)⁻¹ * Y.transpose) * X
        = X * ((Y.transpose * X)⁻¹ * (Y.transpose * X)) := by
          simp only [Matrix.mul_assoc]
    _ = X := by rw [Matrix.nonsing_inv_mul _ hM, Matrix.mul_one]

end Oblique

/-- S4a：最优线性风险随附加独立噪声方差单调不减（$a>0$ 为信号方差、$b\le b'$ 为噪声）。 -/
theorem ols_risk_monotone {a b b' : ℝ} (ha : 0 < a) (hb : 0 ≤ b) (hbb : b ≤ b') :
    a * b / (a + b) ≤ a * b' / (a + b') := by
  have h1 : (0 : ℝ) < a + b := by linarith
  have h2 : (0 : ℝ) < a + b' := by linarith
  have hid : a * b' / (a + b') - a * b / (a + b)
      = a * a * (b' - b) / ((a + b') * (a + b)) := by
    field_simp
    ring
  rw [← sub_nonneg, hid]
  exact div_nonneg (mul_nonneg (mul_nonneg ha.le ha.le) (sub_nonneg.mpr hbb))
    (mul_pos h2 h1).le

/-- S4b：加性噪声使最优线性风险**严格**变大，差额为 $a^2c/((a+b)(a+b+c))$。 -/
theorem ols_risk_sum_gt {a b c : ℝ} (ha : 0 < a) (hb : 0 ≤ b) (hc : 0 < c) :
    a * b / (a + b) < a * (b + c) / (a + b + c) := by
  have h1 : (0 : ℝ) < a + b := by linarith
  have h2 : (0 : ℝ) < a + b + c := by linarith
  have hid : a * (b + c) / (a + b + c) - a * b / (a + b)
      = a * a * c / ((a + b + c) * (a + b)) := by
    field_simp
    ring
  rw [← sub_pos, hid]
  exact div_pos (mul_pos (mul_pos ha ha) hc) (mul_pos h2 h1)

/-- S4c：任意正混合权重都让风险严格上升 ⇒ 噪声支路上的最优权重为 0
（"凸混合没有内部极大"的机制，§3.31）。 -/
theorem mix_no_interior_max {a b c α : ℝ} (ha : 0 < a) (hb : 0 ≤ b) (hc : 0 < c)
    (hα : 0 < α) :
    a * b / (a + b) < a * (b + α ^ 2 * c) / (a + b + α ^ 2 * c) := by
  have hc' : 0 < α ^ 2 * c := mul_pos (pow_pos hα 2) hc
  have := ols_risk_sum_gt ha hb hc'
  simpa [add_assoc] using this

end PooledSubspaceSplit
