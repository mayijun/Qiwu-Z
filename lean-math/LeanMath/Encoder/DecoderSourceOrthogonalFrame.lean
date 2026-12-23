import Mathlib

/-!
# §2.2.296 上下文条件化正交源读出帧（CCOSF）的代数边界

`TextDecoder` 的基线源消息残差为 `h' = h + γ • m`（`γ` 固定 gate，`m` 为
unit-Frobenius 投影后的源注意力消息）。CCOSF 不改变 K/V/注意力/固定 `γ`，
只在消息 `m` 与固定 `γ` 之间插入一个**逐 token、上下文条件化的正交旋转**：

`θ_{t,k} = w_kᵀ h_t`（新参数 `W ∈ ℝ^{r×d}`，零初始化），
`h'_t = h_t + γ • R(θ_t) m_t`，

其中 `R(θ_t)` 是在固定通道配对 `(i_k, j_k)` 上角度为 `θ_{t,k}` 的分块对角
旋转（每对 2×2 Givens 旋转）。

本文件形式化该参数化的核心有限维代数事实（与 §2.2.296 的 T1–T7 对应）：

1. `pairRot_sqNorm` / `frame_sqNorm`：每对通道旋转保持平方和；整向量消息范数
   `‖R(θ)m‖² = ‖m‖²` 对任意参数 `θ` 精确成立（A4 强不变量）。
2. `frame_zero`：`θ=0` 时 `R=I`，逐项退化为基线（A1 恒等初值）。
3. `pairRot_neg_comp` / `frame_neg_comp`：`R(-θ)` 是 `R(θ)` 的逆，旋转可逆；
   非零消息不会变成零（无消息塌缩）。
4. `frame_orthogonal_scalar_impossible`：对任意正交旋转与任意非零消息 `m`，
   若 `R(θ)m = s • m`，则 `s² = 1`；因此 CAG 学到的 ~8% 全局收缩
   （`s≈0.92`）落在 CCOSF 的整个可达集合之外。
5. `pairGen_orthogonal`：零角度处生成元斜对称、与消息正交（一阶无径向分量）；
   `frame_inner_change_identity`：等距变换满足
   `2⟨m, Rm-m⟩ = -‖Rm-m‖²`；消息位移与 `m` 的内积是二阶量，径向一阶分量为 0。
6. `applyFrame_disabled` / `applyFrame_enabled_zero`：opt-in 关闭时逐字旧路径；
   开启且参数为零时前向精确等于默认残差（A2/A1）。
7. `guardStep_feasible` / `guardStep_rollback` / `runGuard_feasible`：
   固定校准损失 `L` 下的接受/回退状态机在任意候选序列上保持 `L ≤ L₀`，
   且拒绝时精确回到上一可行状态（A4/A5 的显式约束分支）。

边界：只做有限维实代数。不证明优化收敛、训练收益、own CE/新评测门改善、
`W` 学到有语义方向、bf16 数值、B>1/长程稳定性；也不声称校准批上的不增
能推出 held-out CE 不增（`guard` 定理只针对固定的 `L`）。
-/

namespace DecoderSourceOrthogonalFrame

open scoped BigOperators

noncomputable section

/-- 配对通道向量空间：`r` 对通道，每对 `2` 个坐标。 -/
abbrev V (r : ℕ) := Fin r → Fin 2 → ℝ

/-- 平方欧氏范数（按配对展开）。 -/
def sqNorm {r : ℕ} (v : V r) : ℝ :=
  ∑ k : Fin r, ((v k 0) ^ 2 + (v k 1) ^ 2)

/-- 两个配对向量的内积。 -/
def dotFrame {r : ℕ} (v w : V r) : ℝ :=
  ∑ k : Fin r, (∑ i : Fin 2, v k i * w k i)

/-- 单对通道旋转在 `θ=0` 处的一阶生成元（斜对称矩阵的作用）。 -/
def pairGen (v : Fin 2 → ℝ) : Fin 2 → ℝ :=
  fun i => if i = 0 then -v 1 else v 0

/-- 生成元与消息正交：`⟨v, E v⟩ = 0`，即参数一阶方向没有径向分量。 -/
theorem pairGen_orthogonal (v : Fin 2 → ℝ) :
    v 0 * pairGen v 0 + v 1 * pairGen v 1 = 0 := by
  simp [pairGen]
  ring

/-- 单对通道的 2×2 旋转矩阵。 -/
def rot2M (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![Real.cos θ, -Real.sin θ; Real.sin θ, Real.cos θ]

/-- 单对通道的旋转作用。 -/
def pairRot (θ : ℝ) (v : Fin 2 → ℝ) : Fin 2 → ℝ :=
  (rot2M θ).mulVec v

lemma pairRot_apply0 (θ : ℝ) (v : Fin 2 → ℝ) :
    pairRot θ v 0 = Real.cos θ * v 0 - Real.sin θ * v 1 := by
  simp [pairRot, rot2M, Matrix.mulVec, dotProduct, Fin.sum_univ_two, sub_eq_add_neg]

lemma pairRot_apply1 (θ : ℝ) (v : Fin 2 → ℝ) :
    pairRot θ v 1 = Real.sin θ * v 0 + Real.cos θ * v 1 := by
  simp [pairRot, rot2M, Matrix.mulVec, dotProduct, Fin.sum_univ_two]

/-- T1：单对通道旋转保持平方和。 -/
theorem pairRot_sqNorm (θ : ℝ) (v : Fin 2 → ℝ) :
    (pairRot θ v 0) ^ 2 + (pairRot θ v 1) ^ 2 =
      (v 0) ^ 2 + (v 1) ^ 2 := by
  rw [pairRot_apply0, pairRot_apply1]
  nlinarith [Real.cos_sq_add_sin_sq θ]

/-- 整向量的分块对角正交帧：每对通道按 `θ k` 独立旋转。 -/
def frame {r : ℕ} (θ : Fin r → ℝ) (v : V r) : V r :=
  fun k => pairRot (θ k) (v k)

/-- T1（全向量）：`‖R(θ)m‖² = ‖m‖²` 对任意参数 `θ` 成立。 -/
theorem frame_sqNorm {r : ℕ} (θ : Fin r → ℝ) (m : V r) :
    sqNorm (frame θ m) = sqNorm m := by
  unfold sqNorm frame
  refine Finset.sum_congr rfl ?_
  intro k _
  exact pairRot_sqNorm (θ k) (m k)

/-- T2：零参数时每对旋转为单位矩阵，逐项退化为恒等。 -/
theorem pairRot_zero (v : Fin 2 → ℝ) : pairRot 0 v = v := by
  funext i
  fin_cases i
  · simp [pairRot, rot2M, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  · simp [pairRot, rot2M, Matrix.mulVec, dotProduct, Fin.sum_univ_two]

theorem frame_zero {r : ℕ} (m : V r) : frame (0 : Fin r → ℝ) m = m := by
  funext k
  exact pairRot_zero (m k)

/-- T3：负角度旋转是逆旋转（逐对）。 -/
theorem pairRot_neg_comp (θ : ℝ) (v : Fin 2 → ℝ) :
    pairRot (-θ) (pairRot θ v) = v := by
  funext i
  fin_cases i
  · simp [pairRot, rot2M, Matrix.mulVec, dotProduct, Fin.sum_univ_two,
      Real.cos_neg, Real.sin_neg]
    linear_combination (v 0) * Real.cos_sq_add_sin_sq θ
  · simp [pairRot, rot2M, Matrix.mulVec, dotProduct, Fin.sum_univ_two,
      Real.cos_neg, Real.sin_neg]
    linear_combination (v 1) * Real.cos_sq_add_sin_sq θ

theorem frame_neg_comp {r : ℕ} (θ : Fin r → ℝ) (m : V r) :
    frame (fun k => -θ k) (frame θ m) = m := by
  funext k
  exact pairRot_neg_comp (θ k) (m k)

/-- 旋转不改变零向量：线性帧的零保持。 -/
theorem frame_zero_vec {r : ℕ} (θ : Fin r → ℝ) :
    frame θ (0 : V r) = 0 := by
  funext k i
  fin_cases i <;> simp [frame, pairRot, rot2M, Matrix.mulVec, dotProduct]

/-- 非零消息在任意旋转后仍非零（可逆性推论）。 -/
theorem frame_ne_zero {r : ℕ} (θ : Fin r → ℝ) (m : V r) (hm : m ≠ 0) :
    frame θ m ≠ 0 := by
  intro h
  apply hm
  have h' : frame (fun k => -θ k) (frame θ m) = frame (fun k => -θ k) 0 := by
    rw [h]
  rw [frame_neg_comp] at h'
  simpa [frame_zero_vec] using h'

/-- 平方范数的非负性。 -/
theorem sqNorm_nonneg {r : ℕ} (v : V r) : 0 ≤ sqNorm v := by
  unfold sqNorm
  refine Finset.sum_nonneg ?_
  intro k _
  nlinarith [sq_nonneg (v k 0), sq_nonneg (v k 1)]

/-- 平方范数为零当且仅当向量为零。 -/
theorem sqNorm_eq_zero_iff {r : ℕ} (v : V r) : sqNorm v = 0 ↔ v = 0 := by
  constructor
  · intro h
    unfold sqNorm at h
    have hnonneg : ∀ k ∈ (Finset.univ : Finset (Fin r)),
        0 ≤ (v k 0) ^ 2 + (v k 1) ^ 2 := by
      intro k _
      nlinarith [sq_nonneg (v k 0), sq_nonneg (v k 1)]
    have hkall := (Finset.sum_eq_zero_iff_of_nonneg
      (f := fun k : Fin r => (v k 0) ^ 2 + (v k 1) ^ 2)
      (s := Finset.univ) hnonneg).mp h
    funext k i
    have hk := hkall k (Finset.mem_univ k)
    have h0 : v k 0 = 0 := by nlinarith [sq_nonneg (v k 0), sq_nonneg (v k 1)]
    have h1 : v k 1 = 0 := by nlinarith [sq_nonneg (v k 0), sq_nonneg (v k 1)]
    fin_cases i
    · simpa using h0
    · simpa using h1
  · intro h
    subst h
    simp [sqNorm]

/-- T4：正交旋转不可能把非零消息全局收缩为 `s • m`（`s ≠ ±1`）。
即 CAG 学到的 `s≈0.92` 收缩在整个 CCOSF 参数域上不可达。 -/
theorem frame_orthogonal_scalar_impossible {r : ℕ} (θ : Fin r → ℝ) (m : V r)
    (hm : m ≠ 0) (s : ℝ) (h : frame θ m = fun k i => s * m k i) :
    s ^ 2 = 1 := by
  have hnorm := frame_sqNorm θ m
  have hpos : 0 < sqNorm m := by
    have hne : sqNorm m ≠ 0 := by
      intro hzero
      exact hm ((sqNorm_eq_zero_iff m).mp hzero)
    exact lt_of_le_of_ne (sqNorm_nonneg m) (Ne.symm hne)
  have hscale : sqNorm (frame θ m) = s ^ 2 * sqNorm m := by
    unfold sqNorm
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro k _
    rw [h]
    ring
  rw [hscale] at hnorm
  have : (s ^ 2 - 1) * sqNorm m = 0 := by linarith
  have hs : s ^ 2 - 1 = 0 := by
    exact (mul_eq_zero.mp this).resolve_right (ne_of_gt hpos)
  linarith

/-- 内积展开：`sqNorm(v - w) = sqNorm v + sqNorm w - 2 * dotFrame v w`。 -/
theorem sqNorm_sub {r : ℕ} (v w : V r) :
    sqNorm (v - w) = sqNorm v + sqNorm w - 2 * dotFrame v w := by
  unfold sqNorm dotFrame
  simp only [Fin.sum_univ_two]
  calc
    (∑ k : Fin r, ((v - w) k 0 ^ 2 + (v - w) k 1 ^ 2))
      = ∑ k : Fin r, (((v k 0 ^ 2 + v k 1 ^ 2) + (w k 0 ^ 2 + w k 1 ^ 2))
          - 2 * (v k 0 * w k 0 + v k 1 * w k 1)) := by
        refine Finset.sum_congr rfl ?_
        intro k _
        simp only [Pi.sub_apply]
        ring
    _ = (∑ k : Fin r, (v k 0 ^ 2 + v k 1 ^ 2))
          + (∑ k : Fin r, (w k 0 ^ 2 + w k 1 ^ 2))
          - 2 * (∑ k : Fin r, (v k 0 * w k 0 + v k 1 * w k 1)) := by
        rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.mul_sum]

/-- T5：等距变换下 `2⟨m, Rm-m⟩ = -‖Rm-m‖²`；径向一阶分量为零。 -/
theorem frame_inner_change_identity {r : ℕ} (θ : Fin r → ℝ) (m : V r) :
    2 * dotFrame m (frame θ m - m) = - sqNorm (frame θ m - m) := by
  have hsub := sqNorm_sub (frame θ m) m
  have hnorm := frame_sqNorm θ m
  rw [hnorm] at hsub
  have hdot : dotFrame m (frame θ m - m) =
      dotFrame (frame θ m) m - dotFrame m m := by
    unfold dotFrame
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl ?_
    intro k _
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl ?_
    intro i _
    simp only [Pi.sub_apply]
    ring
  have hself : dotFrame m m = sqNorm m := by
    unfold dotFrame sqNorm
    refine Finset.sum_congr rfl ?_
    intro k _
    rw [Fin.sum_univ_two]
    ring
  rw [hdot, hself]
  linarith

/-- T6：opt-in 关闭时严格保持旧路径。 -/
def applyFrame {r : ℕ} (enabled : Bool) (θ : Fin r → ℝ) (m : V r) : V r :=
  if enabled then frame θ m else m

theorem applyFrame_disabled {r : ℕ} (θ : Fin r → ℝ) (m : V r) :
    applyFrame false θ m = m := rfl

theorem applyFrame_enabled_zero {r : ℕ} (m : V r) :
    applyFrame true (0 : Fin r → ℝ) m = m := by
  simp [applyFrame, frame_zero]

/-! ## 校准可行性接受/回退状态机（T7） -/

section Guard

variable {P : Type*} (L : P → ℝ)

/-- 一歩接受/回退：候选不增时接受，否则回到上一可行状态。 -/
def guardStep (s cand : P) : P :=
  if L cand ≤ L s then cand else s

theorem guardStep_feasible {s cand : P} {c0 : ℝ} (hs : L s ≤ c0) :
    L (guardStep L s cand) ≤ c0 := by
  unfold guardStep
  split_ifs with h
  · exact le_trans h hs
  · exact hs

theorem guardStep_rollback {s cand : P} (h : L s < L cand) :
    guardStep L s cand = s := by
  unfold guardStep
  simp [not_le.mpr h]

/-- 对任意候选参数序列，逐次接受/回退保持最后的可行损失不超过初值。 -/
def runGuard (s : P) (ls : List P) : P :=
  ls.foldl (fun acc cand => guardStep L acc cand) s

theorem runGuard_feasible {s : P} {c0 : ℝ} (hs : L s ≤ c0) (ls : List P) :
    L (runGuard L s ls) ≤ c0 := by
  induction ls generalizing s with
  | nil => simpa [runGuard] using hs
  | cons a rest ih =>
      simp only [runGuard, List.foldl_cons]
      exact ih (s := guardStep L s a) (guardStep_feasible L hs)

end Guard

end

end DecoderSourceOrthogonalFrame
