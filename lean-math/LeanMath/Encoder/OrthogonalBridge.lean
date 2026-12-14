import Mathlib

/-! # 无标签正交跨模态桥：等距、Procrustes 上界与"不增加信息"

对应 `math/dev.md` §2.2.101（C351 候选）。对象是**正交**跨模态映射
\(R\)（\(R^{\top}R=1\)），命题只覆盖它的代数性质；**不**形式化
\(\operatorname{SVD}\) 的存在性、样本估计误差或优化可达性（见边界）。

记号：\(R\in\mathbb{R}^{n\times n}\)，\(\Sigma\) 为对角、对角元非负的实矩阵
（交叉协方差在奇异向量基下的谱）。

结论：

* **O1 对角界**：正交矩阵对角元满足 \(|R_{ii}|\le 1\)
  （`abs_diag_le_one`）。它来自 \(1=\sum_k R_{ki}^2\)。
* **O2 迹上界（von Neumann 的弱形式）**：\(\operatorname{tr}(R\Sigma)\le
  \sum_i\Sigma_{ii}\)（`trace_mul_diag_le`）。这是 Procrustes 最优值的上界；
  单位阵取到（`identity_attains_trace`）。
* **O3 等距**：\((Rx)^{\top}(Rx)=x^{\top}x\)（`dot_self_mulVec`），即桥不改变
  逐样本范数；配合 O2 说明"桥不能塌缩或放大表示"。
* **O4 读出集合不变**：对任意线性泛函 \(w\)，存在 \(w'\) 使
  \(w'^{\top}(Rx)=w^{\top}x\)（`readout_equiv`）。因此桥**不增加**任何
  "线性可读出"的信息：拟合读出上限不变，只有固定锚的零样本读数会变。
* **O5 标量情形**：一维正交映射只能是 \(\pm1\)（`scalar_rotation`），
  所以标量桥只能整体反号，不能改变可分性。

边界：不证明 SVD 分解与 \(R^\star=UV^{\top}\) 的最优性构造；O2 只给出上界与
单位阵取等，**不**声称任意 \(\Sigma\) 都能被某个正交 \(R\) 精确对齐。不涉及
有限样本误差、EMA 记忆偏差、\(d\gg n\) 时的秩亏，也不涉及优化动力学。
-/

namespace OrthogonalBridge

open Matrix

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- O1：正交矩阵的对角元绝对值不超过 1。 -/
theorem abs_diag_le_one (R : Matrix n n ℝ) (hR : Rᵀ * R = 1) (i : n) :
    |R i i| ≤ 1 := by
  -- `(Rᵀ * R) i i = Σ k, R k i * R k i = 1`
  have h1 : ∑ k, R k i * R k i = 1 := by
    have h := congrFun (congrFun hR i) i
    simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using h
  have hnonneg : ∀ k, 0 ≤ R k i * R k i := fun k => mul_self_nonneg _
  have hle : R i i * R i i ≤ ∑ k, R k i * R k i :=
    Finset.single_le_sum (fun k _ => hnonneg k) (Finset.mem_univ i)
  have hsq : R i i ^ 2 ≤ 1 := by
    rw [h1] at hle
    simpa [pow_two] using hle
  nlinarith [abs_nonneg (R i i), sq_abs (R i i), hsq]

/-- O2：正交 \(R\) 与对角非负 \(\Sigma\) 的迹不超过 \(\Sigma\) 的迹。 -/
theorem trace_mul_diag_le (R S : Matrix n n ℝ) (hR : Rᵀ * R = 1)
    (hoff : ∀ i j, i ≠ j → S i j = 0) (hpos : ∀ i, 0 ≤ S i i) :
    (R * S).trace ≤ ∑ i, S i i := by
  rw [Matrix.trace]
  have hdiag : ∀ i, (R * S).diag i = R i i * S i i := by
    intro i
    rw [Matrix.diag_apply, Matrix.mul_apply]
    refine Finset.sum_eq_single i ?_ ?_
    · intro j _ hj
      rw [hoff j i hj, mul_zero]
    · intro hi
      exact absurd (Finset.mem_univ i) hi
  calc ∑ i, (R * S).diag i = ∑ i, R i i * S i i := by
        exact Finset.sum_congr rfl (fun i _ => hdiag i)
    _ ≤ ∑ i, S i i := by
        refine Finset.sum_le_sum ?_
        intro i _
        have hb := abs_diag_le_one R hR i
        have hle : R i i ≤ 1 := (abs_le.mp hb).2
        calc R i i * S i i ≤ 1 * S i i :=
              mul_le_mul_of_nonneg_right hle (hpos i)
          _ = S i i := one_mul _

/-- O2′：单位阵达到上界（对角交叉协方差的最优解）。 -/
theorem identity_attains_trace (S : Matrix n n ℝ) :
    ((1 : Matrix n n ℝ) * S).trace = ∑ i, S i i := by
  simp [Matrix.trace]

/-- O3：正交映射保持内积，特别地保持逐样本平方范数。 -/
theorem dot_self_mulVec (R : Matrix n n ℝ) (hR : Rᵀ * R = 1) (x : n → ℝ) :
    (R.mulVec x) ⬝ᵥ (R.mulVec x) = x ⬝ᵥ x := by
  rw [Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec, hR, Matrix.vecMul_one]

/-- O4：正交变换不改变"线性可读出"的量：对任意 \(w\) 有对应的 \(w'\)。 -/
theorem readout_equiv (R : Matrix n n ℝ) (hR : Rᵀ * R = 1) (w x : n → ℝ) :
    ∃ w' : n → ℝ, w' ⬝ᵥ (R.mulVec x) = w ⬝ᵥ x := by
  refine ⟨R.mulVec w, ?_⟩
  rw [Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec, hR, Matrix.vecMul_one]

/-- O5：一维正交映射只能是 \(\pm1\)。 -/
theorem scalar_rotation (r : ℝ) (h : r * r = 1) : r = 1 ∨ r = -1 := by
  have hsq : r ^ 2 = 1 := by simpa [pow_two] using h
  exact sq_eq_one_iff.mp hsq

/-- O3′：O3 的求和形式（代码里的 `PR/d` 与范数都由它决定）。 -/
theorem sum_sq_mulVec (R : Matrix n n ℝ) (hR : Rᵀ * R = 1) (x : n → ℝ) :
    ∑ i, (R.mulVec x i) ^ 2 = ∑ i, (x i) ^ 2 := by
  have h := dot_self_mulVec R hR x
  simpa [dotProduct, pow_two] using h

/-- O6：正交映射保持**双线性**内积 `⟨Rx, Ry⟩ = ⟨x, y⟩`（O3 是 y=x 的特例）。

这是"二阶结构对接口免疫"的代数基础：类均值两两内积、余弦相似度矩阵、以及由它们
定义的 RSA（秩相关）在 `R` 正交时逐项不变。注意方向：`x ↦ Rx` 是**行向量左乘**
的转置约定，与 `model/cross_modal_bridge.py` 的 `(x − μ) @ Rᵀ` 一致。 -/
theorem dot_mulVec_mulVec (R : Matrix n n ℝ) (hR : Rᵀ * R = 1)
    (x y : n → ℝ) :
    (R.mulVec x) ⬝ᵥ (R.mulVec y) = x ⬝ᵥ y := by
  rw [Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec, hR, Matrix.vecMul_one]

/-- O7：正交映射保持**余弦相似度**（在两侧范数非零时）。

`cos(Rx, Ry) = cos(x, y)`：任何只由跨样本余弦结构定义的读数（例如类均值 Gram
矩阵上的 Spearman/RSA）都不可能被旋转、中心化后的正交桥改变 ⇒ 若某语义缺口是
"坐标错位"，它在一阶读出上可见、在二阶 RSA 上**不可见**；反过来，二阶读数低
就不能靠换接口修复，只能改训练信号。 -/
theorem cosine_mulVec (R : Matrix n n ℝ) (hR : Rᵀ * R = 1) (x y : n → ℝ) :
    ((R.mulVec x) ⬝ᵥ (R.mulVec y)) / (Real.sqrt ((R.mulVec x) ⬝ᵥ (R.mulVec x)) *
        Real.sqrt ((R.mulVec y) ⬝ᵥ (R.mulVec y))) =
      (x ⬝ᵥ y) / (Real.sqrt (x ⬝ᵥ x) * Real.sqrt (y ⬝ᵥ y)) := by
  rw [dot_mulVec_mulVec R hR, dot_self_mulVec R hR x, dot_self_mulVec R hR y]

end OrthogonalBridge
