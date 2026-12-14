import Mathlib

/-!
# DEV §2.2.120：memory-bank 距离矩阵匹配（C394）的有限代数核心

本文件只形式化 R1–R7 的有限维代数骨架，不涉及训练动力学、优化可达性、真实特征
或任何实验收益。损失在观测到的距离矩阵上定义为

  `relLoss D E = ∑ p : K × K, if p.1 = p.2 then 0 else (D p.1 p.2 - E p.1 p.2)^2`

即未归一化的 off-diagonal 平方差。实际实现用 stop-grad 的正分母归一化；分母是
正标量，不改变零集、单调方向与下面的有限界（归一化后的界按同一正标量缩放）。

R1 非负；R2 零损失 ⇔ 观测到的 off-diagonal 距离逐项相等；R3 共享正交/等距变换
不改变余弦距离矩阵，因此不改变损失（所以它不可能修复等距后处理留下的二阶缺口）；
R4 两模态距离矩阵**同为常数**时损失为零（常数距离塌缩 witness，损失单独不是反塌缩项）；

R5 只改一个 off-diagonal 距离项的离散更新公式与严格下降 witness（B=1 梯度核心）；
R6 对 bank 索引做同一置换不改变损失（关系目标，不是绝对坐标目标）；
R7 历史距离矩阵逐项漂移 `ε`、原始失配界 `M` 时，损失的绝对变化不超过
`card(K)^2 * 4ε(M+ε)`（有限步/有界漂移界，不宣称无偏或全局收敛）。

边界：R5 的形式化对象是距离矩阵的一个条目，不是编码器参数；从条目到 `z` 的链式
法则、余弦距离在非零向量处的非退化性、以及 softmax/注意力 Jacobian 不在本文件中。
R7 只给 loss 的 Lipschitz 型界，不构造 bank 的随机过程，也不证明漂移本身有界。
-/

namespace RelationalMatch

open Finset

variable {K : Type*} [Fintype K] [DecidableEq K]

/-- 未归一化的关系损失：两模态距离矩阵在 off-diagonal 上的平方差之和。 -/
noncomputable def relLoss (D E : K → K → ℝ) : ℝ :=
  ∑ p : K × K, if p.1 = p.2 then 0 else (D p.1 p.2 - E p.1 p.2) ^ 2

/-! ## R1：非负 -/

theorem relLoss_nonneg (D E : K → K → ℝ) : 0 ≤ relLoss D E := by
  unfold relLoss
  refine Finset.sum_nonneg ?_
  intro p _
  split
  · norm_num
  · positivity

/-! ## R2：零损失 ⇔ 观测到的 off-diagonal 距离逐项相等 -/

theorem relLoss_eq_zero_iff (D E : K → K → ℝ) :
    relLoss D E = 0 ↔ ∀ i j : K, i ≠ j → D i j = E i j := by
  constructor
  · intro h i j hij
    have hnonneg : ∀ p ∈ (Finset.univ : Finset (K × K)),
        0 ≤ (if p.1 = p.2 then 0 else (D p.1 p.2 - E p.1 p.2) ^ 2) := by
      intro p _
      split
      · norm_num
      · positivity
    have hle : (if i = j then 0 else (D i j - E i j) ^ 2) ≤ relLoss D E := by
      unfold relLoss
      exact Finset.single_le_sum hnonneg (Finset.mem_univ (i, j))
    rw [h] at hle
    have hterm : (if i = j then 0 else (D i j - E i j) ^ 2) = (D i j - E i j) ^ 2 := by
      simp [hij]
    rw [hterm] at hle
    have hzero : (D i j - E i j) ^ 2 = 0 := by
      exact le_antisymm (by simpa using hle) (sq_nonneg _)
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp hzero)
  · intro h
    unfold relLoss
    refine Finset.sum_eq_zero ?_
    intro p _
    by_cases hdiag : p.1 = p.2
    · simp [hdiag]
    · have hp : D p.1 p.2 = E p.1 p.2 := h p.1 p.2 hdiag
      simp [hdiag, hp]

/-! ## R3：共享等距变换不改变余弦距离矩阵 -/

section Cosine

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 余弦距离 `1 - cos(x,y)`；不处理零向量（调用方保证 `x,y ≠ 0`）。 -/
noncomputable def cosDist (x y : E) : ℝ :=
  1 - inner ℝ x y / (‖x‖ * ‖y‖)

/-- 等距线性等价保持内积与范数，因此保持余弦距离。 -/
theorem cosDist_isometry (f : E ≃ₗᵢ[ℝ] E) (x y : E) :
    cosDist (f x) (f y) = cosDist x y := by
  unfold cosDist
  rw [f.inner_map_map, f.norm_map, f.norm_map]

/-- R3：对同一模态做共享等距变换，不改变该模态的距离矩阵，也不改变关系损失。 -/
theorem relLoss_image_isometry (f : E ≃ₗᵢ[ℝ] E) (X : K → E) (D : K → K → ℝ) :
    relLoss (fun i j => cosDist (f (X i)) (f (X j))) D =
      relLoss (fun i j => cosDist (X i) (X j)) D := by
  simp [cosDist_isometry f]

end Cosine

/-! ## R4：常数距离塌缩 witness -/

/-- 塌缩 witness：两模态距离矩阵**同为**常数 `c` 时损失为零，与内容无关。 -/
theorem relLoss_const_same (c : ℝ) :
    relLoss (fun (_ : K) (_ : K) => c) (fun (_ : K) (_ : K) => c) = 0 := by
  unfold relLoss
  simp

/-! ## R5：单条目离散更新与严格下降 witness -/

/-- 只把距离矩阵 `D` 的 `(i,j)` 项增加 `δ`。 -/
def bump (D : K → K → ℝ) (i j : K) (δ : ℝ) : K → K → ℝ :=
  fun a b => if a = i ∧ b = j then D a b + δ else D a b

/-- R5 的核心恒等式：只改一个 off-diagonal 条目时，损失的变化是
`2δ(D_ij - E_ij) + δ²`。它给出 B=1 关系梯度的符号与幅度核心。 -/
theorem relLoss_bump (D E : K → K → ℝ) (i j : K) (hij : i ≠ j) (δ : ℝ) :
    relLoss (bump D i j δ) E =
      relLoss D E + 2 * δ * (D i j - E i j) + δ ^ 2 := by
  have hmain : relLoss (bump D i j δ) E =
      relLoss D E + ((D i j + δ - E i j) ^ 2 - (D i j - E i j) ^ 2) := by
    unfold relLoss bump
    set f : K × K → ℝ := fun p =>
      (if p.1 = p.2 then 0 else
        ((if p.1 = i ∧ p.2 = j then D p.1 p.2 + δ else D p.1 p.2) - E p.1 p.2) ^ 2)
    set g : K × K → ℝ := fun p =>
      (if p.1 = p.2 then 0 else (D p.1 p.2 - E p.1 p.2) ^ 2)
    have hdiff : (∑ p : K × K, f p) - (∑ p : K × K, g p) = f (i, j) - g (i, j) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_eq_single (i, j) ?_ ?_
      · intro p _ hp
        have hne : ¬ (p.1 = i ∧ p.2 = j) := by
          intro h
          apply hp
          exact Prod.ext h.1 h.2
        simp [f, g, hne]
      · intro h
        simp at h
    have hfij : f (i, j) = (D i j + δ - E i j) ^ 2 := by
      simp [f, hij]
    have hgij : g (i, j) = (D i j - E i j) ^ 2 := by
      simp [g, hij]
    change (∑ p : K × K, f p) = (∑ p : K × K, g p) +
      ((D i j + δ - E i j) ^ 2 - (D i j - E i j) ^ 2)
    have hsub := hdiff
    rw [hfij, hgij] at hsub
    linarith
  rw [hmain]
  ring

/-- R5 的严格下降 witness：若当前条目失配 `D_ij ≠ E_ij`，则存在一个方向
使损失严格下降（取 `δ = -(D_ij - E_ij)`）。 -/
theorem relLoss_bump_lt (D E : K → K → ℝ) (i j : K) (hij : i ≠ j)
    (hne : D i j ≠ E i j) :
    ∃ δ : ℝ, relLoss (bump D i j δ) E < relLoss D E := by
  refine ⟨-(D i j - E i j), ?_⟩
  rw [relLoss_bump D E i j hij]
  have hsq : 0 < (D i j - E i j) ^ 2 := by
    exact sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  nlinarith

/-! ## R6：对 bank 索引做同一置换不改变损失 -/

/-- 同时置换两个模态的 bank 索引，损失不变。 -/
theorem relLoss_perm (π : Equiv.Perm K) (D E : K → K → ℝ) :
    relLoss (fun i j => D (π i) (π j)) (fun i j => E (π i) (π j)) =
      relLoss D E := by
  unfold relLoss
  refine Fintype.sum_equiv (Equiv.prodCongr π π) _ _ ?_
  intro p
  have hiff : (π p.1 = π p.2) ↔ (p.1 = p.2) := π.injective.eq_iff
  simp [hiff]

/-! ## R7：有界漂移界 -/

/-- 单个 off-diagonal 项的扰动界：两侧各漂移至多 `ε`、原失配至多 `M` 时，
平方差的变化不超过 `4ε(M+ε)`。 -/
theorem sq_diff_perturb (a b a' b' M ε : ℝ)
    (ha : |a' - a| ≤ ε) (hb : |b' - b| ≤ ε) (hM : |a - b| ≤ M)
    (hε : 0 ≤ ε) :
    |(a' - b') ^ 2 - (a - b) ^ 2| ≤ 4 * ε * (M + ε) := by
  have hd : |(a' - a) - (b' - b)| ≤ 2 * ε := by
    have h : (a' - a) - (b' - b) = (a' - a) + (-(b' - b)) := by ring
    rw [h]
    have hle := abs_add_le (a' - a) (-(b' - b))
    rw [abs_neg] at hle
    linarith
  have h1 : |a' - b'| ≤ M + 2 * ε := by
    have hsplit : a' - b' = (a - b) + ((a' - a) - (b' - b)) := by ring
    rw [hsplit]
    have := abs_add_le (a - b) ((a' - a) - (b' - b))
    linarith
  have hs : |(a' - b') + (a - b)| ≤ 2 * M + 2 * ε := by
    have := abs_add_le (a' - b') (a - b)
    linarith
  have hsq : (a' - b') ^ 2 - (a - b) ^ 2 =
      ((a' - b') - (a - b)) * ((a' - b') + (a - b)) := by ring
  rw [hsq, abs_mul]
  have hd' : |(a' - b') - (a - b)| ≤ 2 * ε := by
    have h : (a' - b') - (a - b) = (a' - a) - (b' - b) := by ring
    rwa [h]
  have hprod :
      |(a' - b') - (a - b)| * |(a' - b') + (a - b)| ≤
        (2 * ε) * (2 * M + 2 * ε) := by
    exact mul_le_mul hd' hs (abs_nonneg _) (by positivity)
  nlinarith [hprod]

/-- R7：历史距离矩阵逐项漂移 `ε`、原失配逐项不超过 `M` 时，整个损失的
绝对变化不超过 `card(K)^2 * 4ε(M+ε)`。 -/
theorem relLoss_perturb_bound (D E D' E' : K → K → ℝ) (M ε : ℝ)
    (hD : ∀ i j : K, |D' i j - D i j| ≤ ε)
    (hE : ∀ i j : K, |E' i j - E i j| ≤ ε)
    (hM : ∀ i j : K, |D i j - E i j| ≤ M)
    (hε : 0 ≤ ε) (hM0 : 0 ≤ M) :
    |relLoss D' E' - relLoss D E| ≤
      ((Fintype.card K : ℝ) * (Fintype.card K : ℝ)) * (4 * ε * (M + ε)) := by
  unfold relLoss
  have hsub : (∑ p : K × K, (if p.1 = p.2 then 0 else
        (D' p.1 p.2 - E' p.1 p.2) ^ 2)) -
      (∑ p : K × K, (if p.1 = p.2 then 0 else
        (D p.1 p.2 - E p.1 p.2) ^ 2)) =
      ∑ p : K × K, ((if p.1 = p.2 then 0 else
        (D' p.1 p.2 - E' p.1 p.2) ^ 2) -
        (if p.1 = p.2 then 0 else (D p.1 p.2 - E p.1 p.2) ^ 2)) := by
    rw [Finset.sum_sub_distrib]
  rw [hsub]
  have hbound : ∀ p : K × K,
      |(if p.1 = p.2 then 0 else (D' p.1 p.2 - E' p.1 p.2) ^ 2) -
        (if p.1 = p.2 then 0 else (D p.1 p.2 - E p.1 p.2) ^ 2)| ≤
        4 * ε * (M + ε) := by
    intro p
    by_cases hdiag : p.1 = p.2
    · simp [hdiag]
      nlinarith [hε, hM0]
    · simp only [hdiag, ite_false]
      exact sq_diff_perturb (D p.1 p.2) (E p.1 p.2) (D' p.1 p.2) (E' p.1 p.2)
        M ε (hD p.1 p.2) (hE p.1 p.2) (hM p.1 p.2) hε
  have hle : |∑ p : K × K, ((if p.1 = p.2 then 0 else
        (D' p.1 p.2 - E' p.1 p.2) ^ 2) -
        (if p.1 = p.2 then 0 else (D p.1 p.2 - E p.1 p.2) ^ 2))| ≤
      ∑ p : K × K, |((if p.1 = p.2 then 0 else
        (D' p.1 p.2 - E' p.1 p.2) ^ 2) -
        (if p.1 = p.2 then 0 else (D p.1 p.2 - E p.1 p.2) ^ 2))| :=
    Finset.abs_sum_le_sum_abs _ _
  have hsum : (∑ p : K × K, |((if p.1 = p.2 then 0 else
        (D' p.1 p.2 - E' p.1 p.2) ^ 2) -
        (if p.1 = p.2 then 0 else (D p.1 p.2 - E p.1 p.2) ^ 2))|) ≤
      ∑ _p : K × K, (4 * ε * (M + ε)) := by
    exact Finset.sum_le_sum (fun p _ => hbound p)
  have hconst : (∑ _p : K × K, (4 * ε * (M + ε))) =
      ((Fintype.card K : ℝ) * (Fintype.card K : ℝ)) * (4 * ε * (M + ε)) := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_prod]
    simp [nsmul_eq_mul, Nat.cast_mul, mul_assoc]
  linarith [hle, hsum, hconst]

end RelationalMatch
