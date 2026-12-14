/-
§4.1.10 P2 容量守恒的代数与计数核心。

对应 math.md §4.1.10（DEV）的 P2.3 与 P2.6：

    C = Σ log L_i                                          （P2.3 容量预算）
    每步增熵 ≤ r log L_i  ⇒  总增熵 ≤ r·C                    （P2.3 多步守恒）
    把 N 步合成 1 步：容量守恒，代价是 log L₁ = C            （P2.3「捷径不免费」）
    H(output) ≤ T log |𝒱|（AR 的离散计量）                   （P2.6）
    常速度分段 Euler 精确复现全部中间态与终点（AR_T ⊆ Flow_T）（P2.6）
    diagMap / stretch_cancels：陡度可抵消，Σ log L_i 只是上界     （P2.8′ 反例）

本文件只证这些代数与计数结论。**不证**：
- P2.2 的 `|det J_F| ≤ L^r`：需要奇异值 / 体积论证；当前 Mathlib（v4.36.0）没有 SVD 或
  奇异值 API，`Matrix.det_le` 只给出带 `r!` 常数的 Hadamard 型界，会弱化 P2.2 的精确常数，
  故不采用；
- 微分熵的变量替换 `h(z₁) = h(z₀) + E log|det J_F|`（需要测度论与「可微 + 可逆」前提）；
- P2.5 的覆盖数 / ε-分离基数下界；
- P2.4 的 Gronwall 因子单调性与多模态 Lipschitz 量级论证。
-/

import Mathlib
import LeanMath.InfoTheory.Entropy

open scoped BigOperators

namespace CapacityBudget

/-! ## 1. 容量预算 `C = Σ log L_i`（P2.3） -/

/-- 串行容量预算：`N` 个串行步的对数 Lipschitz 之和。 -/
noncomputable def capacity {N : ℕ} (L : Fin N → ℝ) : ℝ := ∑ i, Real.log (L i)

/-- 多步熵增受容量控制：若每步增熵 `inc i ≤ r · log L_i`，则总增熵 `≤ r · C`。 -/
theorem sum_inc_le_capacity {N : ℕ} (L inc : Fin N → ℝ) (r : ℝ)
    (hstep : ∀ i, inc i ≤ r * Real.log (L i)) :
    ∑ i, inc i ≤ r * capacity L := by
  rw [capacity, Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => hstep i

/-- 「捷径不免费」：任意步数下达到同一总增熵，其对数 Lipschitz 总量至少是 `总增熵 / r`。
把 `N` 步合成 1 步不会降低这个下界，只会把它全部压到单步的 `log L₁` 上。 -/
theorem one_step_logL_lower_bound {N : ℕ} (L inc : Fin N → ℝ) (r : ℝ) (hr : 0 < r)
    (hstep : ∀ i, inc i ≤ r * Real.log (L i)) :
    (∑ i, inc i) / r ≤ capacity L := by
  have h := sum_inc_le_capacity L inc r hstep
  rw [div_le_iff₀ hr]
  linarith

/-- 把 `N` 步合成 1 步：容量守恒，代价是单步 Lipschitz 取 `exp C`。 -/
theorem capacity_single_step {N : ℕ} (L : Fin N → ℝ) :
    capacity (fun _ : Fin 1 => Real.exp (capacity L)) = capacity L := by
  simp [capacity, Real.log_exp]

/-! ## 2. AR 的离散计量（P2.6） -/

/-- 长度 `T`、字母表 `α` 的序列，其熵不超过 `T · log |α|`：
AR 每步最多买 `log |α|` nats，且不能买「半个 token」。 -/
theorem entropy_sequence_le {α : Type*} [Fintype α] [Nonempty α] (T : ℕ)
    (p : (Fin T → α) → ℝ) (hp₀ : ∀ x, 0 ≤ p x) (hsum : ∑ x, p x = 1) :
    Shannon.entropy p ≤ (T : ℝ) * Real.log (Fintype.card α) := by
  have hcard : Fintype.card (Fin T → α) = Fintype.card α ^ T := by
    simp [Fintype.card_fun]
  have h := Shannon.entropy_le_log_card p hp₀ hsum
  rw [hcard, Nat.cast_pow, Real.log_pow] at h
  exact h

/-! ## 3. 常速度分段 Euler 精确复现路径（P2.6 的 `AR_T ⊆ Flow_T`） -/

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- 一段常速度 Euler 步：以速度 `Δ⁻¹ • (z' - z)` 前进时间 `Δ`。 -/
noncomputable def eulerSegment (Δ : ℝ) (z z' : E) : E := z + Δ • (Δ⁻¹ • (z' - z))

/-- 常速度段用 Euler 一步精确落到目标点（无离散化误差）。 -/
theorem eulerSegment_eq {Δ : ℝ} (hΔ : Δ ≠ 0) (z z' : E) :
    eulerSegment Δ z z' = z' := by
  have h : Δ • (Δ⁻¹ • (z' - z)) = z' - z := by
    rw [smul_smul, mul_inv_cancel₀ hΔ, one_smul]
  rw [eulerSegment, h]
  abel

/-- `T` 段串联：从 `path 0` 出发，第 `k` 段后落在 `path k`。 -/
noncomputable def eulerFold (Δ : ℝ) (path : ℕ → E) : ℕ → E
  | 0 => path 0
  | k + 1 => eulerSegment Δ (eulerFold Δ path k) (path (k + 1))

/-- 逐段常速度 Euler 精确复现整条路径：中间态与终点都对，
故任何 AR 轨迹都可用等步数 Flow 复现（`AR_T ⊆ Flow_T` 的构造性一半）。 -/
theorem eulerFold_eq (Δ : ℝ) (hΔ : Δ ≠ 0) (path : ℕ → E) :
    ∀ k, eulerFold Δ path k = path k
  | 0 => rfl
  | k + 1 => by
      simp only [eulerFold, eulerFold_eq Δ hΔ path k]
      exact eulerSegment_eq hΔ _ _

/-! ## 4. 陡度可抵消：`Σ log L_i` 不是学生必须承担的预算（P2.8′ 反例）

P2.3 的 `C = Σ log L_i` 只是**上界**：次乘性 `Lip(g∘f) ≤ Lip(g)·Lip(f)` 单方向成立，
反向不成立——两个各自沿某方向放大 2 倍的映射，复合后沿另一方向可以完全不放大。
因此「1 步蒸馏至少要承担 `Σ log L_i`」不能成立，只能要求学生复现教师的实际陡度。

这里形式化的是**方向版本**（无需算子范数计算）：`
A = diag(2, 1/2)` 沿第一个坐标放大 2 倍，`B = diag(1/2, 2)` 沿第二个坐标放大 2 倍，
而 `A ∘ B` 在 `(1,1)` 上完全不动。 -/

/-- 对角线性映射。 -/
def diagMap (a b : ℝ) (x : ℝ × ℝ) : ℝ × ℝ := (a * x.1, b * x.2)

theorem diagMap_comp (a b c d : ℝ) (x : ℝ × ℝ) :
    diagMap a b (diagMap c d x) = diagMap (a * c) (b * d) x := by
  simp [diagMap, mul_assoc]

/-- 两个映射各自沿互补方向放大 2 倍，复合后沿 `(1,1)` 的放大率退化为 1。 -/
theorem stretch_cancels :
    diagMap 2 (1 / 2) (1, 0) = (2, 0) ∧
      diagMap (1 / 2) 2 (0, 1) = (0, 2) ∧
      diagMap 2 (1 / 2) (diagMap (1 / 2) 2 (1, 1)) = (1, 1) := by
  refine ⟨?_, ?_, ?_⟩ <;> simp [diagMap]

/-! ## 5. 退火不创造容量：总量与日程无关（§4.1.11 P3.13）

容差退火把"所需精度"从 `τ₀` 降到 `τ_T`。按 P3.13 的推导，每一档的容量需求是
`r·log(τ_t/τ_{t+1})`，逐项相消后总量只取决于两端：**退火只改变需求的时序分布，
不减少总容量**。这正是 P2.3 容量守恒在容差维度上的对应形式。 -/

/-- 相邻档对数比望远镜相消：`Σ log(τ_t/τ_{t+1}) = log(τ₀/τ_n)`。 -/
theorem log_ratio_telescopes (τ : ℕ → ℝ) (hpos : ∀ i, 0 < τ i) (n : ℕ) :
    (Finset.range n).sum (fun i => Real.log (τ i / τ (i + 1))) = Real.log (τ 0 / τ n) := by
  induction n with
  | zero => simp [ne_of_gt (hpos 0)]
  | succ k ih =>
    rw [Finset.sum_range_succ, ih, ← Real.log_mul]
    · congr 1
      have h0 : τ 0 ≠ 0 := ne_of_gt (hpos 0)
      have hk : τ k ≠ 0 := ne_of_gt (hpos k)
      have hk1 : τ (k + 1) ≠ 0 := ne_of_gt (hpos (k + 1))
      field_simp
    · exact div_ne_zero (ne_of_gt (hpos 0)) (ne_of_gt (hpos k))
    · exact div_ne_zero (ne_of_gt (hpos k)) (ne_of_gt (hpos (k + 1)))

/-- 加上每步维数 `r`：`Σ r·log(τ_t/τ_{t+1}) = r·log(τ₀/τ_n)`，仍然只依赖两端。 -/
theorem annealing_capacity_independent_of_schedule (τ : ℕ → ℝ) (hpos : ∀ i, 0 < τ i)
    (r : ℝ) (n : ℕ) :
    (Finset.range n).sum (fun i => r * Real.log (τ i / τ (i + 1)))
      = r * Real.log (τ 0 / τ n) := by
  rw [← Finset.mul_sum, log_ratio_telescopes τ hpos n]

end CapacityBudget
