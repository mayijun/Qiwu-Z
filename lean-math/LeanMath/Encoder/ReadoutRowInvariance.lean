import Mathlib

/-! # 候选行满秩时的读出等价性（DEV §2.2.87 边界）

token 读出 \(u_k=\tau\log\sum_j\exp(\langle P s_j,w_k\rangle/\tau)\) 的逐 token
分数矩阵是 \(S = W P S_{\rm tok}\)（\(W\) 为候选行、\(P\) 为共享投影）。本文件
固定一个纯线性代数边界：

若候选行矩阵 \(W'\) **行满秩**（存在右逆 \(R\)，\(W'R=I\)），则对任意目标分数
矩阵 \(M\)，取 \(P'=R M\) 就有 \(W'P'=M\)。因此“自由 \(P\) 的 token 读出”对候选
行内容**不变**：任何用文本行能达到的分数矩阵，用同形状满秩随机行也能达到。

直接推论：该读出只能检验“词身份是否线性可分”，**不能**作为文本语义对齐的证据；
C328/C335/C338 的 55–63% 不能被读作文本嵌入内容在对齐中被使用。要检验文本几何，
读出必须约束 \(P\)（如恒等/冻结/范数约束），或使用不经过自由线性映射的文本侧目标。

不验证：优化可达性、正则化/初始化对实际收敛的影响、候选行条件数与数值稳定性、
rank-deficient 候选集（K>d 或行相关）的情形。
-/

namespace ReadoutRowInvariance

set_option linter.unusedSectionVars false

open Matrix

variable {K d : Type*} [Fintype K] [DecidableEq K] [Fintype d] [DecidableEq d]

/-- 行满秩（有右逆）时 `P ↦ W * P` 满射：任意分数矩阵都可由某个 `P` 实现。 -/
theorem exists_proj_of_right_inverse (W : Matrix K d ℝ) (R : Matrix d K ℝ)
    (hR : W * R = 1) (M : Matrix K d ℝ) :
    ∃ P : Matrix d d ℝ, W * P = M := by
  refine ⟨R * M, ?_⟩
  rw [← Matrix.mul_assoc, hR, Matrix.one_mul]

/-- 两个满秩候选行集的可达分数矩阵集合相同：文本行能实现的，随机满秩行也能实现。 -/
theorem achievable_scores_transfer (W W' : Matrix K d ℝ) (R : Matrix d K ℝ)
    (hR : W' * R = 1) (M : Matrix K d ℝ) (hM : ∃ P : Matrix d d ℝ, W * P = M) :
    ∃ P' : Matrix d d ℝ, W' * P' = M := by
  obtain ⟨P, hP⟩ := hM
  exact exists_proj_of_right_inverse W' R hR M

/-- 同一结论的“方向无关”形式：满秩候选行集之间可达集互相包含。 -/
theorem achievable_scores_iff (W W' : Matrix K d ℝ) (R R' : Matrix d K ℝ)
    (hR : W' * R = 1) (hR' : W * R' = 1) (M : Matrix K d ℝ) :
    (∃ P : Matrix d d ℝ, W * P = M) ↔ (∃ P' : Matrix d d ℝ, W' * P' = M) := by
  constructor
  · exact achievable_scores_transfer W W' R hR M
  · intro h
    exact achievable_scores_transfer W' W R' hR' M h

end ReadoutRowInvariance
