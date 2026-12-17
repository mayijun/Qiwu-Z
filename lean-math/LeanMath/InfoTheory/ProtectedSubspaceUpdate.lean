import Mathlib

/-! # 保护读出子空间的更新解耦（DEV §2.2.207）

C623 冻结 `U = [e_1,...,e_k]` 时的前 k 个输出行。一般保护泛函 `Ux` 是
潜空间中的任意满列秩矩阵；令 `Q` 的 k 个行向量构成 `span(Ux)` 的标准正交基，
则需要保持的是 `Q W`（k×H）与 `Q b`，而不是某几个物理行。

本文件把 `W` 的每个输入列以及 `b` 都看成 `Fin d → ℝ`，证明：

1. 梯度投影 `G ↦ G - Qᵀ(QG)` 消去全部受保护方向，且幂等；
2. 优化器任意更新后，仿射回缩 `W ← W + Qᵀ(QW₀ - QW)` 恢复 `QW₀`；
3. 回缩只改变保护分量，不改变正交补分量；
4. 任意多步后受保护坐标仍等于初值。

不覆盖 Adam 的逐元素二阶矩、weight decay、bf16 舍入、DDP 或优化收敛；
这些由实现中的“梯度投影 + step 后回缩”共同处理。也不证明语义、检索、
源消费或生成收益。
-/

namespace ProtectedSubspaceUpdate

open Finset BigOperators

/-- 有限维实向量。 -/
abbrev Vec (d : ℕ) := Fin d → ℝ

/-- 欧氏内积。 -/
def dot {d : ℕ} (x y : Vec d) : ℝ := ∑ a, x a * y a

/-- `Q` 的第 i 个行向量在 x 上的投影系数 `(Qx)_i`。 -/
def coord {d k : ℕ} (q : Fin k → Vec d) (i : Fin k) (x : Vec d) : ℝ :=
  dot (q i) x

/-- 行向量的线性组合 `Qᵀc = ∑ᵢ cᵢ qᵢ`。 -/
def comb {d k : ℕ} (q : Fin k → Vec d) (c : Fin k → ℝ) : Vec d :=
  fun a => ∑ i, q i a * c i

/-- 正交投影 `QᵀQx`。 -/
def proj {d k : ℕ} (q : Fin k → Vec d) (x : Vec d) : Vec d :=
  comb q (fun i => coord q i x)

/-- 梯度/更新量在保护子空间正交补上的投影 `(I-QᵀQ)x`。 -/
def projectComplement {d k : ℕ} (q : Fin k → Vec d) (x : Vec d) : Vec d :=
  x - proj q x

/-- 给定初始保护系数 `c₀ = Qw₀` 的仿射回缩。 -/
def retract {d k : ℕ} (q : Fin k → Vec d) (c0 : Fin k → ℝ) (x : Vec d) : Vec d :=
  x + comb q (fun i => c0 i - coord q i x)

/-- `Q` 的行标准正交：`qᵢ·qⱼ = δᵢⱼ`。 -/
def OrthonormalRows {d k : ℕ} (q : Fin k → Vec d) : Prop :=
  ∀ i j, dot (q i) (q j) = if i = j then 1 else 0

variable {d k : ℕ}

theorem coord_add (q : Fin k → Vec d) (x y : Vec d) (j : Fin k) :
    coord q j (x + y) = coord q j x + coord q j y := by
  simp [coord, dot, Pi.add_apply, mul_add, Finset.sum_add_distrib]

theorem coord_sub (q : Fin k → Vec d) (x y : Vec d) (j : Fin k) :
    coord q j (x - y) = coord q j x - coord q j y := by
  simp [coord, dot, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]

theorem coord_neg (q : Fin k → Vec d) (x : Vec d) (j : Fin k) :
    coord q j (-x) = -coord q j x := by
  simp [coord, dot, Pi.neg_apply, mul_neg, Finset.sum_neg_distrib]

/-- `Q(Qᵀc)=c`：标准正交行下，线性组合的坐标就是组合系数。 -/
theorem coord_comb (hq : OrthonormalRows q) (c : Fin k → ℝ) (j : Fin k) :
    coord q j (comb q c) = c j := by
  simp only [coord, dot, comb]
  calc
    (∑ a, q j a * ∑ i, q i a * c i) =
        ∑ a, ∑ i, q j a * (q i a * c i) := by
      apply Finset.sum_congr rfl
      intro a _
      rw [Finset.mul_sum]
    _ = ∑ i, ∑ a, q j a * (q i a * c i) := by
      rw [Finset.sum_comm]
    _ = ∑ i, (∑ a, q j a * q i a) * c i := by
      apply Finset.sum_congr rfl
      intro i _
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro a _
      ring
    _ = ∑ i, dot (q j) (q i) * c i := by
      apply Finset.sum_congr rfl
      intro i _
      simp [dot]
    _ = ∑ i, (if j = i then 1 else 0) * c i := by
      apply Finset.sum_congr rfl
      intro i _
      rw [hq j i]
    _ = c j := by simp

theorem proj_add (q : Fin k → Vec d) (x y : Vec d) :
    proj q (x + y) = proj q x + proj q y := by
  funext a
  simp only [proj, comb, coord_add, Pi.add_apply, mul_add,
    Finset.sum_add_distrib]

theorem coord_proj (hq : OrthonormalRows q) (j : Fin k) (x : Vec d) :
    coord q j (proj q x) = coord q j x :=
  coord_comb hq (fun i => coord q i x) j

theorem proj_neg (q : Fin k → Vec d) (x : Vec d) :
    proj q (-x) = -proj q x := by
  funext a
  simp only [proj, comb, coord_neg, Pi.neg_apply, mul_neg,
    Finset.sum_neg_distrib]

theorem proj_idempotent (hq : OrthonormalRows q) (x : Vec d) :
    proj q (proj q x) = proj q x := by
  funext a
  simp only [proj]
  apply Finset.sum_congr rfl
  intro i _
  exact congrArg (fun c => q i a * c) (coord_proj hq i x)

theorem coord_projectComplement (hq : OrthonormalRows q) (j : Fin k) (x : Vec d) :
    coord q j (projectComplement q x) = 0 := by
  rw [projectComplement, coord_sub, coord_proj hq]
  exact sub_self _

theorem proj_comb (hq : OrthonormalRows q) (c : Fin k → ℝ) :
    proj q (comb q c) = comb q c := by
  funext a
  simp only [proj, coord_comb hq c]

theorem projectComplement_idempotent (hq : OrthonormalRows q) (x : Vec d) :
    projectComplement q (projectComplement q x) = projectComplement q x := by
  rw [projectComplement, projectComplement]
  have hp : proj q (x - proj q x) = 0 := by
    rw [show x - proj q x = x + (-proj q x) by abel, proj_add]
    rw [proj_neg, proj_idempotent hq]
    abel
  rw [hp]
  simp

/-- 回缩后 `Qx` 精确等于标定值 `c0`。 -/
theorem coord_retract (hq : OrthonormalRows q) (c0 : Fin k → ℝ)
    (j : Fin k) (x : Vec d) :
    coord q j (retract q c0 x) = c0 j := by
  rw [retract, coord_add, coord_comb hq]
  simp

/-- 回缩不改变正交补分量；它只修复受保护坐标。 -/
theorem projectComplement_retract (hq : OrthonormalRows q)
    (c0 : Fin k → ℝ) (x : Vec d) :
    projectComplement q (retract q c0 x) = projectComplement q x := by
  rw [retract, projectComplement, projectComplement, proj_add, proj_comb hq]
  funext a
  simp only [Pi.sub_apply, Pi.add_apply]
  ring

/-- 任意优化器更新序列后再逐步回缩，保护坐标仍等于 `c0`。 -/
def runRetract (q : Fin k → Vec d) (c0 : Fin k → ℝ)
    (x0 : Vec d) (δ : ℕ → Vec d) : ℕ → Vec d
  | 0 => x0
  | t + 1 => retract q c0 (runRetract q c0 x0 δ t + δ t)

theorem runRetract_coord (hq : OrthonormalRows q) (c0 : Fin k → ℝ)
    (x0 : Vec d) (h0 : ∀ j, coord q j x0 = c0 j)
    (δ : ℕ → Vec d) (T : ℕ) (j : Fin k) :
    coord q j (runRetract q c0 x0 δ T) = c0 j := by
  induction T with
  | zero => exact h0 j
  | succ T ih =>
      rw [runRetract, coord_retract hq]

/-- 标准坐标行 `q i = e_i` 时，第 i 个坐标就是被冻结的物理输出行。 -/
def stdRows (d k : ℕ) (h : k ≤ d) : Fin k → Vec d :=
  fun i a => if a = Fin.castLE h i then 1 else 0

theorem coord_stdRows (h : k ≤ d) (i : Fin k) (x : Vec d) :
    coord (stdRows d k h) i x = x (Fin.castLE h i) := by
  simp [coord, dot, stdRows, Finset.sum_ite_eq']

end ProtectedSubspaceUpdate
