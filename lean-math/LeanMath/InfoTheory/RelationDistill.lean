import Mathlib

/-!
# §2.2.159 关系度量蒸馏：Gram 匹配让"塌缩解"严格次优（Lean R1–R3）

对应 `math/dev.md` §2.2.159。

**动机。** pooled \(Z\) 的跨模态检索在 raw 余弦上是 chance，而教师（SigLIP2）
用同一个余弦是 .83；两者内容差不了那么多（§2.2.158：final 保住教师 pooler 的 51%）。
差别在于**教师有一个被对比目标塑造出来的度量**。要给我们自己的 \(Z\) 装上度量，最直接
的做法是匹配**相对几何**而不是匹配坐标：

\[
L_{\rm rel}(z)=\frac{1}{Q^{2}}\sum_{i,j}\bigl(\hat g^{z}_{ij}-\hat g^{t}_{ij}\bigr)^{2},
\qquad \hat g^{z}_{ij}=\bigl\langle \tfrac{z_i}{\|z_i\|},\tfrac{z_j}{\|z_j\|}\bigr\rangle ,
\]

其中 \(t_i\) 是同批（或队列里）冻结教师的 pooled 行。行归一化后 \(\hat g^z_{ii}=1\)。

本文件只证**这个损失的核心代数性质**（不证它一定改善检索）：

- **R1**：对任意 \(g_z,g_t\)，损失非负，且唯一零点在 \(g_z=g_t\)；
- **R2**：固定教师 Gram，损失在 \(g_z=g_t\) 取到严格最小；
- **R3**：若教师 Gram 的非对角元 \(g_t\ne 1\)（即教师行不全同），则**塌缩解**
  （所有 \(z_i\) 相同 \(\Rightarrow g_z\equiv 1\)）的损失**严格为正**，
  而 \(g_z=g_t\) 的损失为零 \(\Rightarrow\) **塌缩永远不是最优解**。
- **R4**：\(n\ge 3\) 时关系数 \(n(n-1)\) 不小于配对数 \(2n\)（每对样本摊到 \(\ge 1\) 条关系约束）。

**边界（本文件不证）**：向量层面的"行归一化 Gram 可达性"（给定任意 PSD 单位对角矩阵，
是否存在一组向量实现它——这是经典结论，但不在本文件）；软标签/温度版本；队列行与当前
样本不同分布时的偏差；\(L_{\rm rel}\) 与 top-1 检索的定量关系；教师度量本身是否是我们
想要的语义度量。
-/

namespace LeanMath.RelationDistill

/-- 两点 Gram 匹配损失：对角项恒为 0，两个非对角项各占 `1/4`，故为 `(g_z-g_t)²/2`。 -/
noncomputable def loss2 (gz gt : ℝ) : ℝ := (gz - gt) ^ 2 / 2

/-- R1（非负）。 -/
theorem loss2_nonneg (gz gt : ℝ) : 0 ≤ loss2 gz gt := by
  unfold loss2
  positivity

/-- R1（唯一零点）：损失为零当且仅当被匹配的 Gram 元相等。 -/
theorem loss2_eq_zero_iff (gz gt : ℝ) : loss2 gz gt = 0 ↔ gz = gt := by
  unfold loss2
  constructor
  · intro h
    have hsq : (gz - gt) ^ 2 = 0 := by linarith
    have hzero : gz - gt = 0 := by
      by_contra hne
      have hpos : 0 < (gz - gt) ^ 2 := by positivity
      linarith
    linarith
  · intro h
    rw [h]
    ring

/-- R2：固定教师 Gram 元 `gt`，损失在 `gz = gt` 处取到最小。 -/
theorem loss2_min_at_teacher (gz gt : ℝ) : loss2 gt gt ≤ loss2 gz gt := by
  unfold loss2
  have h : 0 ≤ (gz - gt) ^ 2 := sq_nonneg _
  simp only [sub_self]
  linarith

/-- R3（塌缩解的损失）：所有 pooled 行相同时 Gram 非对角元为 1。 -/
theorem loss2_collapse (gt : ℝ) : loss2 1 gt = (1 - gt) ^ 2 / 2 := rfl

/-- R3（严格性）：只要教师 Gram 的非对角元 `gt ≠ 1`，塌缩解的损失**严格为正**。 -/
theorem collapse_loss_pos (gt : ℝ) (h : gt ≠ 1) : 0 < loss2 1 gt := by
  rw [loss2_collapse]
  have hne : (1 : ℝ) - gt ≠ 0 := sub_ne_zero.mpr (Ne.symm h)
  have hsq : 0 < (1 - gt) ^ 2 := by positivity
  linarith

/-- R3（核心结论）：教师行不全同 \(\Rightarrow\) 塌缩解**不是**最优；
损失为零的解（`gz = gt`）严格优于它。 -/
theorem collapse_not_optimal (gt : ℝ) (h : gt ≠ 1) :
    ∃ gz, loss2 gz gt = 0 ∧ loss2 gz gt < loss2 1 gt := by
  refine ⟨gt, ?_, ?_⟩
  · rw [loss2_eq_zero_iff]
  · have h0 : loss2 gt gt = 0 := by simp [loss2]
    have hp : 0 < loss2 1 gt := collapse_loss_pos gt h
    linarith

/-- R4：`n ≥ 3` 时关系数 `n(n-1)` 不少于配对数 `2n`（每条配对至少摊到一条关系约束）。 -/
theorem relations_dominate_pairs (n : ℕ) (h : 3 ≤ n) : 2 * n ≤ n * (n - 1) := by
  have h2 : 2 ≤ n - 1 := by omega
  calc 2 * n = n * 2 := by ring
    _ ≤ n * (n - 1) := Nat.mul_le_mul_left n h2

end LeanMath.RelationDistill
