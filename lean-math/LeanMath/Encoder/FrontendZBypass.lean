import Mathlib

/-! # frontend→Z 零初始化残差旁路（DEV §3.19.10，C431）

C429 的 4096→512 分层 ridge 显示 p0h 的 text embed/frontend  pooled 特征比
head/final 更能回归教师 pooled。候选改动不是绕过 Z 给 decoder 另开隐藏状态，
而是在 encoder 内部加入同维、逐 token 的可学习残差：

  z = core(head(h)) + B h.

本文件只证明四条有限事实：
1. B=0 时与原路径逐值相同（初始化/旧 ckpt 等价）；
2. B 的损失梯度是上游梯度与 h 的矩阵乘积，h=0 时为 0；
3. 旁路矩阵 H Bᵀ 的秩不超过 B 的行数/中间维，不能凭空增加秩；
4. 任意低秩旁路都不能恢复 h 本身没有的逐样本信息（这里只给秩上界，
   不构造具体信息丢失反例）。

不证明：旁路会提高教师回归/检索/语义、encoder 不塌缩、B=1 训练稳定、
收敛或 decoder 使用 Z。h 的维度、core 的非线性与真实 autograd 不在定理中。
-/

open Matrix

namespace FrontendZBypass

variable {L H d : ℕ}

/-- 单样本、单 token 的残差定义；`z₀` 是原 core/head 输出。 -/
noncomputable def bypassToken (z₀ : Fin d → ℝ) (B : Matrix (Fin d) (Fin H) ℝ)
    (h : Fin H → ℝ) : Fin d → ℝ :=
  fun j => z₀ j + ∑ k, B j k * h k

/-- B=0 时严格退化为 z₀。 -/
theorem bypass_zero (z₀ : Fin d → ℝ) (h : Fin H → ℝ) :
    bypassToken z₀ 0 h = z₀ := by
  funext j
  simp [bypassToken]

/-- 旁路对权重矩阵是线性的：B+D 的输出增量恰为 D h。
链式法则给出 ∂L/∂B_{jk} = (∂L/∂z_j) h_k；这里只证线性增量，
不展开真实损失的 autograd。 -/
theorem bypass_add_matrix (z₀ : Fin d → ℝ)
    (B D : Matrix (Fin d) (Fin H) ℝ) (h : Fin H → ℝ) :
    bypassToken z₀ (B + D) h =
      fun j => bypassToken z₀ B h j + ∑ k, D j k * h k := by
  funext j
  simp only [bypassToken, Matrix.add_apply]
  rw [add_assoc]
  congr 1
  simp_rw [add_mul]
  rw [Finset.sum_add_distrib]

/-- h=0 时旁路对任意 B 都是零，因此不存在由该路径产生的 B 梯度。 -/
theorem bypass_of_h_zero (z₀ : Fin d → ℝ) (B : Matrix (Fin d) (Fin H) ℝ) :
    bypassToken z₀ B 0 = z₀ := by
  funext j
  simp [bypassToken]

/-- 多样本/token 矩阵形式：H 为 n×H，B 为 d×H，旁路为 H Bᵀ（n×d）。 -/
noncomputable def bypassMatrix (X : Matrix (Fin L) (Fin d) ℝ)
    (Hmat : Matrix (Fin L) (Fin H) ℝ) (B : Matrix (Fin d) (Fin H) ℝ) :
    Matrix (Fin L) (Fin d) ℝ := X + Hmat * Bᵀ

/-- 旁路的秩不超过 B 的秩，也不超过中间维 H；它不是无限容量通道。 -/
theorem bypass_rank_le (Hmat : Matrix (Fin L) (Fin H) ℝ)
    (B : Matrix (Fin d) (Fin H) ℝ) :
    (Hmat * Bᵀ).rank ≤ B.rank := by
  have h := Matrix.rank_mul_le_right Hmat Bᵀ
  rw [Matrix.rank_transpose] at h
  exact h

theorem bypass_rank_le_middle (Hmat : Matrix (Fin L) (Fin H) ℝ)
    (B : Matrix (Fin d) (Fin H) ℝ) :
    (Hmat * Bᵀ).rank ≤ Fintype.card (Fin H) := by
  calc
    (Hmat * Bᵀ).rank ≤ (Bᵀ).rank := Matrix.rank_mul_le_right _ _
    _ ≤ Fintype.card (Fin H) := Matrix.rank_le_card_height _

end FrontendZBypass
