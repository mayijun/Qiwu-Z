import Mathlib
import LeanMath.Encoder.HeadRowSpace

/-! # head 初始化基的数学义务（§6.4 / §3.26 / §3.29 的 Lean 最小形式）

对应 `math/dev.md` §2.2.157（head 基初始化）与 `experiments/2026-12-16_frame-calibration-cost`
README §3.26/§3.29/§6.4。要落地的改动只有一条：**把 256 维线性 head 的初值设成
"教师残差最优/顶能"的正交基**（`weight = basisᵀ`、`bias = 0`），不改结构、不加参数。
它需要两件不同性质的事实：

## P1（换基不变，已在 `HeadRowSpace` 中）

`rowSpace_mul_of_isUnit_det`：可逆左因子不改变行空间。线性 head 的可达函数类
$\\{v^\\top W^\\top h\\}$ 只依赖 $W$ 的行空间 ⇒ "用哪组基"不是变量
（对应 §3.29 的实测：随机正交、条件数 $10^3$ 的可逆线性像都**不掉**读数）。

## P2（能量上界 — Eckart–Young 的能量内容，本文件）

设 $\\lambda_0\\ge\\cdots\\ge\\lambda_{n-1}\\ge0$ 是目标二阶矩 $C$ 在某一正交基下的特征值，
$p_i=P_{ii}$ 是秩-$k$ 正交投影在该基下的对角元。则

$$\\sum_i p_i\\,\\lambda_i\\;\\le\\;\\sum_{i<k}\\lambda_i .$$

证明只用两个事实：$0\\le p_i\\le1$（正交投影的对角元）与 $\\sum_i p_i=k$（迹 = 秩）。
取枢轴 $\\lambda_{k-1}$，把 $\\lambda_i-\\lambda_{k-1}$ 按符号分开即可（见 `energy_le_top`）。

**边界（本文件不证）**：完整 Eckart–Young（需 SVD 与 min–max）、秩 = 迹、投影矩阵的
$P_{ii}\\in[0,1]$ 本身、以及任何 top1 检索结论（README §3.26 的 +4% 是实测，不是定理）。
-/

namespace HeadBasisEnergy

open scoped BigOperators

variable {n : ℕ}

/-- `{i : Fin n // i < k} ≃ Fin k`（由 `k ≤ n`）。 -/
def finSubtypeEquiv (k : ℕ) (hk : k ≤ n) : {i : Fin n // (i : ℕ) < k} ≃ Fin k where
  toFun x := ⟨x.1.1, x.2⟩
  invFun j := ⟨⟨j.1, lt_of_lt_of_le j.2 hk⟩, j.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

/-- `Fin n` 中前 `k` 个位置（`k ≤ n`）的指示函数求和等于 `k`。 -/
theorem sum_indicator_lt (k : ℕ) (hk : k ≤ n) :
    ∑ i : Fin n, (if (i : ℕ) < k then (1 : ℝ) else 0) = (k : ℝ) := by
  have hcard : (Finset.univ.filter (fun i : Fin n => (i : ℕ) < k)).card = k := by
    rw [← Fintype.card_subtype (fun i : Fin n => (i : ℕ) < k)]
    exact (Fintype.card_congr (finSubtypeEquiv k hk)).trans (Fintype.card_fin k)
  rw [Finset.sum_boole (fun i : Fin n => (i : ℕ) < k) Finset.univ, hcard]

/-- **能量上界**：秩-$k$ 正交投影捕获的能量不超过前 $k$ 个特征值之和。

`hmono`：特征值单调不增（证明不需要非负性，非负只是能量解释的前提）；`hp0/hp1`：投影对角元在 `[0,1]`；
`hsum`：对角元和等于秩 `k`。 -/
theorem energy_le_top (lam p : Fin n → ℝ) (k : ℕ) (hk : k ≤ n)
    (hmono : ∀ i j : Fin n, i ≤ j → lam j ≤ lam i)
    (hp0 : ∀ i, 0 ≤ p i) (hp1 : ∀ i, p i ≤ 1)
    (hsum : ∑ i, p i = (k : ℝ)) :
    ∑ i, p i * lam i ≤ ∑ i : Fin n, (if (i : ℕ) < k then lam i else 0) := by
  rcases Nat.eq_zero_or_pos k with hk0 | hkpos
  · subst hk0
    have hzero : ∀ i, p i = 0 := by
      intro i
      have hle : p i ≤ ∑ j : Fin n, p j :=
        Finset.single_le_sum (f := p) (fun j _ => hp0 j) (Finset.mem_univ i)
      have hsum0 : (∑ j : Fin n, p j) = 0 := by simpa using hsum
      exact le_antisymm (by simpa [hsum0] using hle) (hp0 i)
    simp [hzero]
  · -- 枢轴 λ_{k-1}，把 λ_i - λ_{k-1} 按符号分开
    have hk'lt : k - 1 < n := by omega
    set j0 : Fin n := ⟨k - 1, hk'lt⟩ with hj0
    have hj0val : (j0 : ℕ) = k - 1 := rfl
    set d : Fin n → ℝ := fun i => lam i - lam j0 with hd
    have hd_nonneg : ∀ i : Fin n, (i : ℕ) < k → 0 ≤ d i := by
      intro i hi
      have hji : i ≤ j0 := by
        have h : (i : ℕ) ≤ (j0 : ℕ) := by rw [hj0val]; omega
        exact h
      have hle : lam j0 ≤ lam i := hmono i j0 hji
      simp only [hd]
      linarith
    have hd_nonpos : ∀ i : Fin n, ¬ ((i : ℕ) < k) → d i ≤ 0 := by
      intro i hi
      have hji : j0 ≤ i := by
        have h : (j0 : ℕ) ≤ (i : ℕ) := by rw [hj0val]; omega
        exact h
      have hle : lam i ≤ lam j0 := hmono j0 i hji
      simp only [hd]
      linarith
    have hkey : ∑ i : Fin n, p i * d i ≤ ∑ i : Fin n, (if (i : ℕ) < k then d i else 0) := by
      refine Finset.sum_le_sum ?_
      intro i _
      by_cases hi : (i : ℕ) < k
      · simp only [hi, ite_true]
        calc p i * d i ≤ 1 * d i := mul_le_mul_of_nonneg_right (hp1 i) (hd_nonneg i hi)
          _ = d i := one_mul _
      · simp only [hi, ite_false]
        exact mul_nonpos_of_nonneg_of_nonpos (hp0 i) (hd_nonpos i hi)
    have hleft : ∑ i : Fin n, p i * lam i
        = ∑ i : Fin n, p i * d i + (k : ℝ) * lam j0 := by
      have hp : ∀ i : Fin n, p i * lam i = p i * d i + p i * lam j0 := by
        intro i; simp only [hd]; ring
      rw [Finset.sum_congr rfl (fun i _ => hp i), Finset.sum_add_distrib, ← Finset.sum_mul,
        hsum]
    have hright : ∑ i : Fin n, (if (i : ℕ) < k then lam i else 0)
        = ∑ i : Fin n, (if (i : ℕ) < k then d i else 0) + (k : ℝ) * lam j0 := by
      have hind : ∀ i : Fin n, (if (i : ℕ) < k then lam i else 0)
          = (if (i : ℕ) < k then d i else 0) + (if (i : ℕ) < k then lam j0 else 0) := by
        intro i
        by_cases hi : (i : ℕ) < k <;> simp [hi, hd]
      rw [Finset.sum_congr rfl (fun i _ => hind i), Finset.sum_add_distrib]
      have hconst : ∑ i : Fin n, (if (i : ℕ) < k then lam j0 else 0) = (k : ℝ) * lam j0 := by
        have hone : ∀ i : Fin n, (if (i : ℕ) < k then lam j0 else 0)
            = (if (i : ℕ) < k then (1 : ℝ) else 0) * lam j0 := by
          intro i
          by_cases hi : (i : ℕ) < k <;> simp [hi]
        rw [Finset.sum_congr rfl (fun i _ => hone i), ← Finset.sum_mul,
          sum_indicator_lt (n := n) k hk]
      rw [hconst]
    rw [hleft, hright]
    linarith [hkey]

end HeadBasisEnergy
