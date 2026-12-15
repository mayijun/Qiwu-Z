import Mathlib

/-! # 组值语义的质心性质：为什么「文本映射到一组 Z 坐标」的最优点落在质心

对应 `math/dev.md` §3.19.8.19 的 S24a。用户命题：文本是**有损压缩**，一个词（例如“红色”）
在图像上对应**一组** RGB 值，因此共享 Z 坐标系时，文本词应对应**一组 Z 坐标**而不是单点。

把这条写成可算的目标，最自然的形式是「图像码到文本组的平方距离」：
\[
L(c)=\sum_{k=1}^{n}\|c-x_k\|^2 ,
\]
其中 \(\{x_k\}\) 是同一图像的多个 caption 码（或同一语义词覆盖的一组区域码）。本文件证明：

* **S24a-1（质心恒等式）**：\(\sum_k (m-x_k)=0\)，其中 \(m=\frac1n\sum_k x_k\)。
* **S24a-2（正交分解）**：\(L(c)=L(m)+n\|c-m\|^2\)。
* **S24a-3（唯一最小点）**：\(n>0\) 时 \(m\) 是 \(L\) 的唯一最小点。

即：**在这种 L2 形式下，「对齐到一组坐标」严格等价于「对齐到该组的质心」**，且最小损失是
该组的总离散度 \(\sum_k\|x_k-m\|^2\)（组越分散，可达损失越高）。这给了
「文本'红色'对应一组 Z 坐标」一个精确、可检验的含义，同时给出它的**边界**：

- 只有 **L2/内积** 形式有这个性质；余弦/InfoNCE 形式**没有**（极小点依赖温度与负例分布，
  不是简单质心），所以不能把本条直接套到 `cos`/`nce`/`znc` 目标上。
- 质心会**平均掉属性**：若一组 caption 里只有一个提到“red”，质心方向会被其余 caption 稀释。
  因此「组值目标」有利于共性（实例/语义），但**不利于稀疏属性定位**——这与 C404 §35/§37
  的三层诊断一致（词义层强、属性层弱）。
- 本条只刻画**给定组的最优读出点**，不涉及 encoder 是否可达、不涉及组如何构造，也不涉及泛化。
-/

namespace SetCentroid

open Finset

open scoped BigOperators InnerProductSpace

variable {ι V : Type*} [Fintype ι] [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- 组的质心 \(m=\frac1n\sum_k x_k\)（`n` 为组大小）。 -/
noncomputable def centroid (x : ι → V) : V :=
  ((Fintype.card ι : ℝ))⁻¹ • ∑ i, x i

/-- S24a-1：质心相对各点的偏差之和为零。 -/
theorem sum_centroid_sub (x : ι → V) (hcard : (Fintype.card ι : ℝ) ≠ 0) :
    (∑ i, (centroid x - x i)) = 0 := by
  have hsum : (∑ _i : ι, centroid x) = (Fintype.card ι : ℝ) • centroid x := by
    rw [Finset.sum_const, Finset.card_univ, ← Nat.cast_smul_eq_nsmul ℝ]
  rw [Finset.sum_sub_distrib, hsum]
  unfold centroid
  rw [smul_smul, mul_inv_cancel₀ hcard, one_smul]
  exact sub_self _

/-- S24a-2：平方距离的正交分解 \(L(c)=L(m)+n\|c-m\|^2\)。 -/
theorem sum_sq_eq_centroid_add (x : ι → V) (c : V) (hcard : (Fintype.card ι : ℝ) ≠ 0) :
    (∑ i, ‖c - x i‖ ^ 2)
      = (∑ i, ‖centroid x - x i‖ ^ 2)
        + (Fintype.card ι : ℝ) * ‖c - centroid x‖ ^ 2 := by
  -- 逐项展开成「(c−m) + (m−x_i)」的平方
  have hterm : ∀ i, ‖c - x i‖ ^ 2
      = ‖c - centroid x‖ ^ 2 + 2 * ⟪c - centroid x, centroid x - x i⟫_ℝ
        + ‖centroid x - x i‖ ^ 2 := by
    intro i
    have h1 : c - x i = (c - centroid x) + (centroid x - x i) := by abel
    rw [h1, norm_add_sq_real]
  rw [Finset.sum_congr rfl (fun i _ => hterm i)]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
  have hconst : (∑ _i : ι, ‖c - centroid x‖ ^ 2)
      = (Fintype.card ι : ℝ) * ‖c - centroid x‖ ^ 2 := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have hcross : (∑ i, 2 * ⟪c - centroid x, centroid x - x i⟫_ℝ) = 0 := by
    rw [← Finset.mul_sum]
    have hinner : (∑ i, ⟪c - centroid x, centroid x - x i⟫_ℝ)
        = ⟪c - centroid x, ∑ i, (centroid x - x i)⟫_ℝ := by
      rw [inner_sum]
    rw [hinner, sum_centroid_sub x hcard, inner_zero_right, mul_zero]
  rw [hconst, hcross, add_zero]
  ring

/-- S24a-3（下界）：质心处的损失是所有点上最小的。 -/
theorem centroid_is_min (x : ι → V) (hc : 0 < (Fintype.card ι : ℝ)) (c : V) :
    (∑ i, ‖centroid x - x i‖ ^ 2) ≤ (∑ i, ‖c - x i‖ ^ 2) := by
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := ne_of_gt hc
  rw [sum_sq_eq_centroid_add x c hcard]
  have hnn : 0 ≤ (Fintype.card ι : ℝ) * ‖c - centroid x‖ ^ 2 := by positivity
  linarith

/-- S24a-3（唯一性）：达到最小值的点只能是质心。 -/
theorem centroid_unique_min (x : ι → V) (hc : 0 < (Fintype.card ι : ℝ)) (c : V)
    (h : (∑ i, ‖c - x i‖ ^ 2) = ∑ i, ‖centroid x - x i‖ ^ 2) :
    c = centroid x := by
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := ne_of_gt hc
  rw [sum_sq_eq_centroid_add x c hcard] at h
  have hzero : (Fintype.card ι : ℝ) * ‖c - centroid x‖ ^ 2 = 0 := by linarith
  have hnorm : ‖c - centroid x‖ = 0 := by
    rcases mul_eq_zero.mp hzero with h' | h'
    · exact absurd h' hcard
    · have hnonneg : 0 ≤ ‖c - centroid x‖ := norm_nonneg _
      nlinarith
  exact sub_eq_zero.mp (norm_eq_zero.mp hnorm)

end SetCentroid
