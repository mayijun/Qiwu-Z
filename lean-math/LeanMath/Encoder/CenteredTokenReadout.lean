import Mathlib

/-! # 去共模 token 读出：精确分解、共模不变性与两类盲区

对应 `math/dev.md` §2.2.100。C328/C338 的 token cloze 读数是

`u_k = tau * log sum_j exp ((P s_j) · w_k / tau)`

（`model/token_cloze.py` 逐字如此：点积而非余弦）。本文件只固定五条代数边界：

1. **精确分解**：把 token 写成 `s_j = m + c_j`（`m` 为图像级均值）后，
   `u_k(m + c) = (P m) · w_k + u_k(c)`。所以该读出天然含一个**池化线性项**
   `(P m) · w_k`；"读 token"的候选准确率可以先由图像均值项提供，不需要任何
   逐 token 结构。
2. **共模不变**：中心化读出 `u_k(c)` 对 `s_j ↦ s_j + m`（同图所有 token 加同一
   向量）逐位不变，因此以它为训练目标时损失对共模方向没有梯度：不能被"抬高
   共模"降低。这是结构性反塌缩，不是惩罚项。
3. **盲区 I（常数场）**：所有 token 相同时中心化场为零、所有候选得分相等
   （`tau * log |ι|`），读出退化为 1/K。
4. **盲区 II（rank-1 场）**：`s_{j,i} = a_j * u_i` 时中心化场仍是同一个 `u` 的
   倍数，得分只经 `u · w_k`；两个候选行若 `u · w = u · w'` 则完全不可分。
5. **Jensen 间隙（D5）**：`Σ_j c_j = 0` ⇒ 逐 token 得分 `x_j = ⟨c_j,w⟩` 之和为零，
   故 `tau log |ι| ≤ score ≤ tau log |ι| + M`（`M ≥ max_j x_j`）。中心化读出只能
   使用 token 间**离散度**，不能使用均值；离散度趋零时（高 `tau`、方向杂乱、
   rank-1）它就退化成与图像无关的常数/先验。

不验证：真实数据上的 top1/CE、`P` 的可学性、held-out 泛化、语义 grounding、
开放词表；也不证明去共模一定优于含共模读出——它必然丢弃 `(P m) · w_k` 这一项。
-/

namespace CenteredTokenReadout

open scoped BigOperators

variable {ι : Type*} [Fintype ι] [Nonempty ι]
variable {d : ℕ}

/-- `ℝ^d` 上的点积（与 `TokenClozeHead` 的 `einsum` 一致）。 -/
noncomputable def dot (x y : Fin d → ℝ) : ℝ := ∑ i, x i * y i

/-- 逐 token 共模位移：同一图像的所有 token 加同一个向量。 -/
def shift (m : Fin d → ℝ) (s : ι → Fin d → ℝ) : ι → Fin d → ℝ := fun j => s j + m

/-- 图像级 token 均值。 -/
noncomputable def meanOf (s : ι → Fin d → ℝ) : Fin d → ℝ :=
  fun i => (∑ j, s j i) / (Fintype.card ι : ℝ)

/-- 按给定均值中心化。 -/
noncomputable def centerAt (m : Fin d → ℝ) (s : ι → Fin d → ℝ) : ι → Fin d → ℝ :=
  fun j i => s j i - m i

/-- 读出得分 `tau * log sum_j exp (⟨s_j, w⟩ / tau)`。 -/
noncomputable def score (w : Fin d → ℝ) (s : ι → Fin d → ℝ) (τ : ℝ) : ℝ :=
  τ * Real.log (∑ j, Real.exp (dot (s j) w / τ))

theorem dot_add_left (x y z : Fin d → ℝ) : dot (x + y) z = dot x z + dot y z := by
  simp [dot, add_mul, Finset.sum_add_distrib]

theorem dot_zero_left (y : Fin d → ℝ) : dot 0 y = 0 := by
  simp [dot]

theorem dot_smul_left (c : ℝ) (x y : Fin d → ℝ) : dot (fun i => c * x i) y = c * dot x y := by
  simp [dot, Finset.mul_sum, mul_assoc]

theorem card_ne_zero_real : (Fintype.card ι : ℝ) ≠ 0 := by
  exact_mod_cast Fintype.card_ne_zero

theorem meanOf_shift (m : Fin d → ℝ) (s : ι → Fin d → ℝ) :
    meanOf (shift m s) = meanOf s + m := by
  funext i
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := card_ne_zero_real
  simp only [meanOf, shift, Pi.add_apply, Finset.sum_add_distrib]
  rw [Finset.sum_const, nsmul_eq_mul, Finset.card_univ]
  field_simp

theorem centerAt_meanOf_shift (m : Fin d → ℝ) (s : ι → Fin d → ℝ) :
    centerAt (meanOf (shift m s)) (shift m s) = centerAt (meanOf s) s := by
  funext j i
  simp [centerAt, meanOf_shift, shift]

/-- 中心化场的逐坐标和为 0：均值被精确移除。 -/
theorem sum_centerAt_zero (s : ι → Fin d → ℝ) (i : Fin d) :
    ∑ j, centerAt (meanOf s) s j i = 0 := by
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := card_ne_zero_real
  simp only [centerAt, Finset.sum_sub_distrib]
  rw [Finset.sum_const, nsmul_eq_mul, Finset.card_univ]
  simp only [meanOf]
  field_simp
  ring

/-- **精确分解**：`u_k(m + c) = ⟨m, w⟩ + u_k(c)`。 -/
theorem score_shift_eq (w : Fin d → ℝ) (m : Fin d → ℝ) (s : ι → Fin d → ℝ) {τ : ℝ}
    (hτ : τ ≠ 0) :
    score w (shift m s) τ = dot m w + score w s τ := by
  have hterm : ∀ j, Real.exp (dot (shift m s j) w / τ)
      = Real.exp (dot m w / τ) * Real.exp (dot (s j) w / τ) := by
    intro j
    rw [← Real.exp_add]
    congr 1
    simp only [shift]
    rw [dot_add_left, add_div]
    ring
  have hsum_pos : 0 < ∑ j, Real.exp (dot (s j) w / τ) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  unfold score
  simp only [hterm]
  rw [← Finset.mul_sum, Real.log_mul (by positivity) (ne_of_gt hsum_pos), Real.log_exp]
  field_simp

/-- **共模不变**：中心化读出对 `s_j ↦ s_j + m` 逐位相同。 -/
theorem score_centered_shift_eq (w : Fin d → ℝ) (m : Fin d → ℝ) (s : ι → Fin d → ℝ)
    (τ : ℝ) :
    score w (centerAt (meanOf (shift m s)) (shift m s)) τ
      = score w (centerAt (meanOf s) s) τ := by
  rw [centerAt_meanOf_shift]

/-- 常数 token 场的中心化结果是零场。 -/
theorem centerAt_const_eq_zero (v : Fin d → ℝ) :
    centerAt (meanOf (fun _ : ι => v)) (fun _ : ι => v) = fun _ => (0 : Fin d → ℝ) := by
  funext j i
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := card_ne_zero_real
  simp only [centerAt, meanOf, Finset.sum_const, nsmul_eq_mul, Finset.card_univ]
  field_simp
  simp

/-- **盲区 I**：常数场下所有候选得分相同，读出退化为 `1/K`。 -/
theorem score_centerAt_const (w : Fin d → ℝ) (v : Fin d → ℝ) {τ : ℝ} (_hτ : τ ≠ 0) :
    score w (centerAt (meanOf (fun _ : ι => v)) (fun _ : ι => v)) τ
      = τ * Real.log (Fintype.card ι) := by
  rw [centerAt_const_eq_zero]
  unfold score
  simp only [dot_zero_left, zero_div, Real.exp_zero, Finset.sum_const, nsmul_eq_mul,
    mul_one, Finset.card_univ]

theorem score_centerAt_const_eq (w₁ w₂ : Fin d → ℝ) (v : Fin d → ℝ) {τ : ℝ} (hτ : τ ≠ 0) :
    score w₁ (centerAt (meanOf (fun _ : ι => v)) (fun _ : ι => v)) τ
      = score w₂ (centerAt (meanOf (fun _ : ι => v)) (fun _ : ι => v)) τ := by
  rw [score_centerAt_const w₁ v hτ, score_centerAt_const w₂ v hτ]

omit [Nonempty ι] in
/-- 得分只依赖逐 token 点积：点积逐位相同则得分相同。 -/
theorem score_congr (w₁ w₂ : Fin d → ℝ) (s : ι → Fin d → ℝ) (τ : ℝ)
    (h : ∀ j, dot (s j) w₁ = dot (s j) w₂) : score w₁ s τ = score w₂ s τ := by
  unfold score
  simp only [h]

theorem meanOf_rank_one (a : ι → ℝ) (u : Fin d → ℝ) :
    meanOf (fun j => fun i => a j * u i)
      = fun i => ((∑ j, a j) / (Fintype.card ι : ℝ)) * u i := by
  funext i
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := card_ne_zero_real
  simp only [meanOf]
  field_simp
  rw [mul_comm (u i), Finset.sum_mul]

theorem centerAt_rank_one (a : ι → ℝ) (u : Fin d → ℝ) (j : ι) :
    centerAt (meanOf (fun j => fun i => a j * u i)) (fun j => fun i => a j * u i) j
      = fun i => (a j - (∑ j', a j') / (Fintype.card ι : ℝ)) * u i := by
  funext i
  simp only [centerAt, meanOf_rank_one]
  ring

/-- **盲区 II**：rank-1 场上中心化得分只经 `⟨u, w⟩`；该点积相同的候选不可分。 -/
theorem score_rank_one_eq_of_dot_eq (a : ι → ℝ) (u w₁ w₂ : Fin d → ℝ) {τ : ℝ}
    (h : dot u w₁ = dot u w₂) :
    score w₁ (centerAt (meanOf (fun j => fun i => a j * u i))
        (fun j => fun i => a j * u i)) τ
      = score w₂ (centerAt (meanOf (fun j => fun i => a j * u i))
        (fun j => fun i => a j * u i)) τ := by
  apply score_congr
  intro j
  rw [centerAt_rank_one, dot_smul_left, dot_smul_left, h]

/-- 中心化 token 的候选点积和为零：读出的线性（均值）项被精确移除。 -/
theorem sum_dot_centerAt (w : Fin d → ℝ) (s : ι → Fin d → ℝ) :
    ∑ j, dot (centerAt (meanOf s) s j) w = 0 := by
  calc ∑ j, dot (centerAt (meanOf s) s j) w
      = ∑ j, ∑ i, centerAt (meanOf s) s j i * w i := rfl
    _ = ∑ i, ∑ j, centerAt (meanOf s) s j i * w i := Finset.sum_comm
    _ = ∑ i, (∑ j, centerAt (meanOf s) s j i) * w i := by
          refine Finset.sum_congr rfl ?_
          intro i _
          rw [Finset.sum_mul]
    _ = ∑ i, (0 : ℝ) * w i := by
          refine Finset.sum_congr rfl ?_
          intro i _
          rw [sum_centerAt_zero]
    _ = 0 := by simp

/-- **D5（Jensen 间隙下界）**：中心化读出的候选得分不小于 `τ log |ι|`。
因为 `Σ_j ⟨c_j,w⟩ = 0`，逐 token 得分均值为零，而 `e^y ≥ 1 + y` 给出
`Σ_j e^{x_j/τ} ≥ |ι|`。即读出只能使用 token 间**离散度**，不能使用均值。 -/
theorem score_centered_ge_log_card (w : Fin d → ℝ) (s : ι → Fin d → ℝ) {τ : ℝ}
    (hτ : 0 < τ) :
    τ * Real.log (Fintype.card ι) ≤ score w (centerAt (meanOf s) s) τ := by
  unfold score
  have hsum : ∑ j, dot (centerAt (meanOf s) s j) w = 0 := sum_dot_centerAt w s
  have hcard : (0 : ℝ) < (Fintype.card ι : ℝ) := by
    exact_mod_cast Fintype.card_pos
  have hge : (Fintype.card ι : ℝ)
      ≤ ∑ j, Real.exp (dot (centerAt (meanOf s) s j) w / τ) := by
    have hlin : ∑ j, (1 + dot (centerAt (meanOf s) s j) w / τ)
        = (Fintype.card ι : ℝ) := by
      rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, mul_one,
        ← Finset.sum_div, hsum, zero_div, add_zero, Finset.card_univ]
    calc (Fintype.card ι : ℝ)
        = ∑ j, (1 + dot (centerAt (meanOf s) s j) w / τ) := hlin.symm
      _ ≤ ∑ j, Real.exp (dot (centerAt (meanOf s) s j) w / τ) :=
          Finset.sum_le_sum (fun j _ => by
            have := Real.add_one_le_exp (dot (centerAt (meanOf s) s j) w / τ)
            linarith)
  have hlog := Real.log_le_log hcard hge
  have := mul_le_mul_of_nonneg_left hlog (le_of_lt hτ)
  simpa [mul_comm] using this

/-- **D5（Jensen 间隙上界）**：若逐 token 得分都 `≤ M`，则中心化读出
`≤ τ log |ι| + M`；`M` 越小（token 越难区分候选），读出越接近常数。 -/
theorem score_centered_le_log_card_add (w : Fin d → ℝ) (s : ι → Fin d → ℝ) {τ : ℝ}
    (hτ : 0 < τ) {M : ℝ} (hM : ∀ j, dot (centerAt (meanOf s) s j) w ≤ M) :
    score w (centerAt (meanOf s) s) τ ≤ τ * Real.log (Fintype.card ι) + M := by
  unfold score
  have hcard : (0 : ℝ) < (Fintype.card ι : ℝ) := by
    exact_mod_cast Fintype.card_pos
  have hsum_pos : 0 < ∑ j, Real.exp (dot (centerAt (meanOf s) s j) w / τ) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  have hle : ∑ j, Real.exp (dot (centerAt (meanOf s) s j) w / τ)
      ≤ (Fintype.card ι : ℝ) * Real.exp (M / τ) := by
    calc ∑ j, Real.exp (dot (centerAt (meanOf s) s j) w / τ)
        ≤ ∑ _j : ι, Real.exp (M / τ) :=
          Finset.sum_le_sum (fun j _ =>
            Real.exp_le_exp.mpr (div_le_div_of_nonneg_right (hM j) (le_of_lt hτ)))
      _ = (Fintype.card ι : ℝ) * Real.exp (M / τ) := by
          rw [Finset.sum_const, nsmul_eq_mul, Finset.card_univ]
  have hlog := Real.log_le_log hsum_pos hle
  rw [Real.log_mul (ne_of_gt hcard) (ne_of_gt (Real.exp_pos _)), Real.log_exp] at hlog
  have := mul_le_mul_of_nonneg_left hlog (le_of_lt hτ)
  have hcancel : τ * (Real.log (Fintype.card ι) + M / τ) = τ * Real.log (Fintype.card ι) + M := by
    field_simp
  linarith [this, hcancel]

/-- **D6（均匀 reader 是 bag 通道）**：均匀注意力（权重 `1/|ι|`）下，线性读出的
token 平均恰等于读出的图像均值；源消息只经 `m`，与逐 token 变化 `c` 无关。 -/
theorem sum_dot_eq_sum (a : Fin d → ℝ) (s : ι → Fin d → ℝ) :
    ∑ j, dot (s j) a = ∑ i, (∑ j, s j i) * a i := by
  simp only [dot]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl ?_
  intro i _
  rw [Finset.sum_mul]

theorem dot_mean_eq (a : Fin d → ℝ) (s : ι → Fin d → ℝ) :
    dot (meanOf s) a = (∑ i, (∑ j, s j i) * a i) / (Fintype.card ι : ℝ) := by
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := card_ne_zero_real
  simp only [dot, meanOf]
  rw [eq_div_iff hcard]
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl ?_
  intro i _
  field_simp

/-- **D6（均匀 reader 是 bag 通道）**：均匀注意力（权重 `1/|ι|`）下，线性读出的
token 平均恰等于读出的图像均值；源消息只经 `m`，与逐 token 变化 `c` 无关。 -/
theorem uniform_message_eq_mean (a : Fin d → ℝ) (s : ι → Fin d → ℝ) :
    (∑ j, dot (s j) a) / (Fintype.card ι : ℝ) = dot (meanOf s) a := by
  rw [sum_dot_eq_sum, dot_mean_eq]

/-- D6 的推论：中心化分量在均匀 reader 下被精确消去（消息为零）。 -/
theorem uniform_message_centerAt_zero (a : Fin d → ℝ) (s : ι → Fin d → ℝ) :
    (∑ j, dot (centerAt (meanOf s) s j) a) / (Fintype.card ι : ℝ) = 0 := by
  rw [sum_dot_centerAt, zero_div]

end CenteredTokenReadout
