import Mathlib

/-! # 残差 VICReg：方差非负、铰链零条件、常量行见证、置换不变与协方差对称

对应 `math/dev.md` §2.2.85（C324 候选）。本文件只验证有限代数核心：

1. **方差非负**：平方偏差和 `ss ≥ 0`，`var = ss/(n-1)` 在 `n≥2` 时非负。
2. **二次齐次**：`ss(c•x) = c²·ss(x)`，`var(c•x) = c²·var(x)`；因此方差铰链
   `max 0 (γ - std)` 是**绝对尺度**目标，不具尺度不变性。
3. **铰链零条件**：`max 0 (γ - s) = 0 ↔ s ≥ γ`。
4. **常量行见证**：所有残差相同的向量 `ss=0`、`var=0`，铰链取满值 `γ`；
   这是“残差常数塌缩”的损失值见证，不是逃逸证明（`std=0` 处 ε 平滑梯度为零）。
5. **队列置换不变**：平方偏差和只依赖多重集，不依赖入队顺序。
6. **协方差对称与对角**：`cov x y = cov y x`，`cov x x = var x`。

不验证：矩阵谱、非塌缩逃逸、收敛、梯度方差、真实数据上的检索收益。
-/

namespace ResidualVICReg

open Finset

variable {n : ℕ}

/-- 均值 `(Σ x_i)/n`。 -/
noncomputable def mean (x : Fin n → ℝ) : ℝ := (∑ i, x i) / n

/-- 未归一化的平方偏差和。 -/
noncomputable def ss (x : Fin n → ℝ) : ℝ := ∑ i, (x i - mean x) ^ 2

/-- 按 `n-1` 归一化的方差。 -/
noncomputable def var (x : Fin n → ℝ) : ℝ := ss x / (n - 1)

/-- 协方差（未中心化前已减均值，按 `n-1` 归一化）。 -/
noncomputable def cov (x y : Fin n → ℝ) : ℝ :=
  (∑ i, (x i - mean x) * (y i - mean y)) / (n - 1)

theorem ss_nonneg (x : Fin n → ℝ) : 0 ≤ ss x := by
  unfold ss
  exact sum_nonneg fun i _ => sq_nonneg _

theorem var_nonneg (x : Fin n → ℝ) (hn : 2 ≤ n) : 0 ≤ var x := by
  unfold var
  have : (0 : ℝ) ≤ (n : ℝ) - 1 := by
    have hn' : (2 : ℝ) ≤ n := by exact_mod_cast hn
    linarith
  exact div_nonneg (ss_nonneg x) this

theorem mean_const (c : ℝ) (hn : n ≠ 0) : mean (fun _ : Fin n => c) = c := by
  unfold mean
  rw [sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  field_simp [hn']

theorem ss_const (c : ℝ) (hn : n ≠ 0) : ss (fun _ : Fin n => c) = 0 := by
  unfold ss
  rw [mean_const c hn]
  simp

theorem var_const (c : ℝ) (hn : n ≠ 0) : var (fun _ : Fin n => c) = 0 := by
  unfold var
  rw [ss_const c hn]
  simp

theorem hinge_zero_iff {γ s : ℝ} : max 0 (γ - s) = 0 ↔ s ≥ γ := by
  constructor
  · intro h
    by_contra hlt
    have hpos : 0 < max 0 (γ - s) := lt_max_of_lt_right (by linarith)
    linarith
  · intro h
    exact max_eq_left (by linarith)

theorem mean_smul (c : ℝ) (x : Fin n → ℝ) :
    mean (fun i => c * x i) = c * mean x := by
  unfold mean
  rw [← mul_sum]
  ring

theorem ss_smul (c : ℝ) (x : Fin n → ℝ) :
    ss (fun i => c * x i) = c ^ 2 * ss x := by
  unfold ss
  rw [mean_smul]
  have h : (∑ i, (c * x i - c * mean x) ^ 2)
      = ∑ i, c ^ 2 * (x i - mean x) ^ 2 := by
    refine sum_congr rfl ?_
    intro i _
    ring
  rw [h, mul_sum]

theorem var_smul (c : ℝ) (x : Fin n → ℝ) :
    var (fun i => c * x i) = c ^ 2 * var x := by
  unfold var
  rw [ss_smul]
  ring

/-- 列表形式：平方偏差和只依赖多重集（入队顺序无关）。 -/
theorem ss_list_perm (l l' : List ℝ) (h : l.Perm l') :
    (l.map (fun v => (v - l.sum / l.length) ^ 2)).sum
      = (l'.map (fun v => (v - l'.sum / l'.length) ^ 2)).sum := by
  have hsum : l.sum = l'.sum := h.sum_eq
  have hlen : l.length = l'.length := h.length_eq
  rw [hsum, hlen]
  exact (h.map _).sum_eq

theorem cov_comm (x y : Fin n → ℝ) : cov x y = cov y x := by
  unfold cov
  congr 1
  exact sum_congr rfl fun i _ => mul_comm _ _

theorem cov_self (x : Fin n → ℝ) : cov x x = var x := by
  unfold cov var ss
  congr 1
  exact sum_congr rfl fun i _ => by ring

end ResidualVICReg
