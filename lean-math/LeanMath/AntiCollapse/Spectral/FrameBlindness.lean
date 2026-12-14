/-
# 谱泛函的标架盲区（Frame Blindness）—— 对应 math/active.md §2.2.115

## 背景（为什么要这个文件）

本仓库的模型把图像与文本 token 都写进同一个 ℝ^d（共同 Z）。反塌缩损失族
（谱势 gauss / bures / logdet / logsq、GSP 广义谱势、核谱势）全部只依赖各模态
协方差 Σ_m 的谱，即只依赖特征多项式（特征值重数）这一等价类。

因此这些损失对「两个模态云之间的相对正交变换 Q」完全不敏感：
Q 只对 Σ 做正交共轭 Σ ↦ Qᵀ Σ Q，谱（因而损失值、乃至损失是否为零）全不变；
但跨模态配对 / 检索分数 z ⬝ᵥ w 会变。二者合在一起就是 geometric blind spot：
**反塌缩损失对「标架对齐」没有任何约束力**，它管不到跨模态相对朝向。

## 本文件证明的结论清单

1. `SpectralFunctional L`：把「只依赖特征多项式的泛函」定义为
   `∀ A B, A.charpoly = B.charpoly → L A = L B`。
2. `charpoly_orthogonal_conj`：Qᵀ Q = 1 ⟹ (Qᵀ Σ Q).charpoly = Σ.charpoly
   （正交共轭不改变特征多项式）。
3. `spectralFunctional_invariant`（主定理）：任何谱泛函在正交共轭下取值不变，
   L (Qᵀ Σ Q) = L Σ。这就是「反塌缩损失看不见 Q」的代数核心。
4. `spectral_zero_iff_rotated`（零集推论）：谱泛函的零集（「健康判定」）在 O(d)
   作用下不变——旋转后的协方差被判为健康，当且仅当原协方差被判为健康。
5. `trace_orthogonal_conj`：具体实例（迹）同样在正交共轭下不变。
6. `isotropic_conj`：各向同性情形更强——Σ = 1 时协方差逐元素不变
   （不只是谱相同），所以「已经各向同性」的模态云对 Q 是真正零信息量的。
7. `pairing_changes_under_frame`：二维显式见证（z = w = ![1,0]，
   Q = 90° 旋转），z ⬝ᵥ w = 1 但 z ⬝ᵥ (Q *ᵥ w) = 0。
   —— 说明配对分数确实随标架改变，从而上面 3、4 的「不变性」不是平凡结论，
   而是精确指出「损失保持不变的同时配对几何已经改变」。

## 诚实边界（本文件明确不证什么）

- **不证梯度**：只证损失值的不变性，没有对 Q 求导、没有证 ∇_Q L = 0 或
  「损失对 Q 的梯度在切空间上恒为零」。值不变 ⟹ 方向导数在 O(d) 上是 0，
  但本文件没有形式化任何微分结构。
- **不证训练动力学**：不涉及优化器是否会在 Q 方向上漂移、EMA 记忆、课程等。
- **不证 Q 在共享 core 下的可达性**：模型的实际参数化能否真正产生跨模态相对
  旋转 Q（编码器共享 core 时的可达集）不在本文件范围内。这里只把 Q 当作
  任意的抽象正交矩阵。
- **不覆盖 Frobenius 形式的 gauss 的显式证明**：若 gauss 项写作
  ‖Σ − 1‖_F² = tr((Σ−1)²)，它是 Σ 的对称多项式（因而确实是特征多项式的
  函数），按 1 的定义天然属于同一类谱泛函；本文件只在 prose 里指出这一点，
  没有把 ‖·‖_F² 显式展开成 charpoly 的函数再代入 1。
  同理 bures / logdet / logsq / GSP / 核谱势也只在 prose 层面归入该类。
- 这里用的是**逐元素协方差矩阵的代数谱**；经验协方差在 n=1 时退化等小 batch
  估计问题不在此文件讨论。
-/

import Mathlib

namespace FrameBlindness

open Matrix

variable {d : Type*} [Fintype d] [DecidableEq d]

/-! ## 1. 谱泛函：只依赖特征多项式 -/

/-- 谱泛函：取值只依赖矩阵的特征多项式（等价地，只依赖特征值及其重数）。
    反塌缩损失族（谱势 gauss / bures / logdet / logsq、GSP、核谱势）都满足它。 -/
def SpectralFunctional (L : Matrix d d ℝ → ℝ) : Prop :=
  ∀ A B : Matrix d d ℝ, A.charpoly = B.charpoly → L A = L B

/-! ## 2. 正交共轭保持特征多项式 -/

/-- Qᵀ Q = 1 ⟹ Q Qᵀ = 1（有限维方阵是可 Dedekind 有限的幺半群）。 -/
theorem mul_transpose_eq_one (Q : Matrix d d ℝ) (hQ : Qᵀ * Q = 1) : Q * Qᵀ = 1 :=
  mul_eq_one_comm.mp hQ

/-- 核心引理：正交共轭不改变特征多项式。
    (Qᵀ Σ Q).charpoly = ((Σ Q) Qᵀ).charpoly = (Σ · 1).charpoly = Σ.charpoly。
    （代码里用 `S` 作绑定名，因为 `Σ` 在 Lean 里是大运算符记号。） -/
theorem charpoly_orthogonal_conj (S Q : Matrix d d ℝ) (hQ : Qᵀ * Q = 1) :
    (Qᵀ * S * Q).charpoly = S.charpoly := by
  have hQQ : Q * Qᵀ = 1 := mul_transpose_eq_one Q hQ
  calc (Qᵀ * S * Q).charpoly
      = (Qᵀ * (S * Q)).charpoly := by rw [Matrix.mul_assoc]
    _ = ((S * Q) * Qᵀ).charpoly := Matrix.charpoly_mul_comm _ _
    _ = (S * (Q * Qᵀ)).charpoly := by rw [Matrix.mul_assoc]
    _ = S.charpoly := by rw [hQQ, Matrix.mul_one]

/-! ## 3. 主定理：谱泛函在正交共轭下不变 -/

/-- 主定理：任何谱泛函在正交共轭下取值不变。
    这就是「反塌缩损失族对跨模态相对正交变换 Q 完全不敏感」的代数核心。 -/
theorem spectralFunctional_invariant (L : Matrix d d ℝ → ℝ) (hL : SpectralFunctional L)
    (S Q : Matrix d d ℝ) (hQ : Qᵀ * Q = 1) :
    L (Qᵀ * S * Q) = L S :=
  hL _ _ (charpoly_orthogonal_conj S Q hQ)

/-- 零集推论：谱泛函的「健康判定」（= 损失为 0）在 O(d) 下不变。
    旋转前的协方差被判健康，当且仅当旋转后的协方差被判健康。 -/
theorem spectral_zero_iff_rotated (L : Matrix d d ℝ → ℝ) (hL : SpectralFunctional L)
    (S Q : Matrix d d ℝ) (hQ : Qᵀ * Q = 1) :
    L (Qᵀ * S * Q) = 0 ↔ L S = 0 := by
  rw [spectralFunctional_invariant L hL S Q hQ]

/-! ## 4. 具体实例：迹 -/

/-- 迹作为谱泛函的具体实例：正交共轭下不变。 -/
theorem trace_orthogonal_conj (S Q : Matrix d d ℝ) (hQ : Qᵀ * Q = 1) :
    (Qᵀ * S * Q).trace = S.trace := by
  have hQQ : Q * Qᵀ = 1 := mul_transpose_eq_one Q hQ
  rw [Matrix.trace_mul_cycle, hQQ, Matrix.one_mul]

/-! ## 5. 各向同性情形：逐元素不变（比「谱相同」更强） -/

/-- Σ = 1 时，正交共轭逐元素不变（不只是谱相同）。
    所以已经各向同性的模态云对 Q 是真正零信息量的：Q 在它上面完全不可见。 -/
theorem isotropic_conj (Q : Matrix d d ℝ) (hQ : Qᵀ * Q = 1) :
    Qᵀ * (1 : Matrix d d ℝ) * Q = 1 := by
  rw [Matrix.mul_assoc, Matrix.one_mul, hQ]

/-! ## 6. 对照：配对分数在换标架下确实会变 -/

/-- 二维显式见证：z = w = ![1,0]，Q 为 90° 旋转。
    z ⬝ᵥ w = 1，而 Q *ᵥ w = ![0,1]，故 z ⬝ᵥ (Q *ᵥ w) = 0。
    这说明 §3、§4 的不变性不是平凡结论：损失不变的同时配对几何确实改变了。 -/
theorem pairing_changes_under_frame :
    ∃ (z w : Fin 2 → ℝ) (Q : Matrix (Fin 2) (Fin 2) ℝ),
      Qᵀ * Q = 1 ∧ z ⬝ᵥ w ≠ z ⬝ᵥ (Q *ᵥ w) := by
  refine ⟨![1, 0], ![1, 0], !![0, -1; 1, 0], ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two]
  · norm_num [dotProduct, Matrix.mulVec, Fin.sum_univ_two]

end FrameBlindness
