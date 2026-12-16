import Mathlib
import LeanMath.Encoder.CenteredAnchorEnergyGate

/-! # C8.4：逐序列比值均值提案与共模方向零导数

对应 `math/dev.md` §2.2.16 C8.1/C8.2 与 2026-12-16 均值梯度审计。

提案：把 C8.1 的全局能量加权比值

```
globalRatio = (Σ_g R^L_g) / (Σ_g R^A_g)
```

改成合格序列比值的算术平均

```
meanSeqRatio = (1/|Q|) Σ_g R^L_g / R^A_g .
```

本文件证明：

* 两者非负、零集相同、常数在线序列为 1；
* `Q={g}`（尤其 B=1 只有一条合格序列）时两者逐位相等；
* 全局比值可写成 anchor 能量加权的逐序列比值；
* **两者对“给同一序列所有 token 加同一个向量 c”都不变**，因此沿 pooled/共模
  方向的导数恒为 0。该方向零导数是序列居中的设计结果，不是 detach、gate 或
  `raw_a` 尺度问题；逐序列均值不会让 `token_center_anchor` 产生共模回复力。

未证明：token 级梯度的实际数值、编码器参数 Jacobian、Adam 更新、训练收益，
以及任何全局 batch 均值目标。后者是另一个机制，不能由本定理推出。
-/

namespace CenteredAnchorSequenceNorm

open Finset BigOperators
open CenteredFrozenAnchor (rawLoss rawEnergy center delta sum_center)
open CenteredAnchorEnergyGate (totalRawLoss totalAnchorRawEnergy normalizedLoss)

noncomputable section

variable {G n d : ℕ} (Q : Finset (Fin G))
  (members : Fin G → Finset (Fin n))
  (z a : Fin G → Fin n → Fin d → ℝ)

/-- 第 g 条合格序列的居中残差/锚能量比值。 -/
def seqRatio (g : Fin G) : ℝ :=
  rawLoss (members g) (z g) (a g) / rawEnergy (members g) (a g)

/-- 提案：逐序列比值的算术平均。 -/
def meanSeqRatio : ℝ :=
  (∑ g ∈ Q, seqRatio members z a g) / (Q.card : ℝ)

/-- 现式：C8.1 的全局 anchor 能量加权比值。 -/
def globalRatio : ℝ :=
  normalizedLoss Q members z a

theorem seqRatio_nonneg (g : Fin G)
    (hA : 0 < rawEnergy (members g) (a g)) :
    0 ≤ seqRatio members z a g := by
  unfold seqRatio
  exact div_nonneg
    (Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => sq_nonneg _)))
    (le_of_lt hA)

theorem meanSeqRatio_nonneg
    (hA : ∀ g ∈ Q, 0 < rawEnergy (members g) (a g)) :
    0 ≤ meanSeqRatio Q members z a := by
  unfold meanSeqRatio
  apply div_nonneg
  · exact Finset.sum_nonneg (fun g hg => seqRatio_nonneg members z a g (hA g hg))
  · exact Nat.cast_nonneg _

theorem meanSeqRatio_eq_zero_iff (hQ : Q.Nonempty)
    (hA : ∀ g ∈ Q, 0 < rawEnergy (members g) (a g)) :
    meanSeqRatio Q members z a = 0 ↔
      ∀ g ∈ Q, rawLoss (members g) (z g) (a g) = 0 := by
  have hcard : (Q.card : ℝ) ≠ 0 := by
    exact_mod_cast Finset.card_ne_zero.mpr hQ
  have hnonneg : ∀ g ∈ Q, 0 ≤ seqRatio members z a g :=
    fun g hg => seqRatio_nonneg members z a g (hA g hg)
  unfold meanSeqRatio
  rw [div_eq_zero_iff]
  constructor
  · rintro (hsum | hc)
    · have hz := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hsum
      intro g hg
      have hr := hz g hg
      unfold seqRatio at hr
      exact (div_eq_zero_iff.mp hr).resolve_right (ne_of_gt (hA g hg))
    · exact False.elim (hcard hc)
  · intro h
    left
    apply Finset.sum_eq_zero
    intro g hg
    unfold seqRatio
    rw [h g hg]
    simp

theorem meanSeqRatio_constant_online_eq_one (hQ : Q.Nonempty)
    (hA : ∀ g ∈ Q, 0 < rawEnergy (members g) (a g))
    (hc : ∀ g ∈ Q, ∀ i j, center (members g) (z g) i j = 0) :
    meanSeqRatio Q members z a = 1 := by
  have hcard : (Q.card : ℝ) ≠ 0 := by
    exact_mod_cast Finset.card_ne_zero.mpr hQ
  have hr : ∀ g ∈ Q, seqRatio members z a g = 1 := by
    intro g hg
    have hnum : rawLoss (members g) (z g) (a g)
        = rawEnergy (members g) (a g) := by
      unfold rawLoss rawEnergy delta
      apply Finset.sum_congr rfl
      intro i hi
      apply Finset.sum_congr rfl
      intro j hj
      rw [hc g hg i j]
      ring
    unfold seqRatio
    rw [hnum, div_self (ne_of_gt (hA g hg))]
  calc
    meanSeqRatio Q members z a
        = (∑ g ∈ Q, 1 : ℝ) / (Q.card : ℝ) := by
          unfold meanSeqRatio
          congr 1
          apply Finset.sum_congr rfl
          intro g hg
          exact hr g hg
    _ = 1 := by simp [hcard]

/-- B=1 / 只有一条合格序列时，提案与现式完全相同。 -/
theorem meanSeqRatio_singleton (g : Fin G) :
    meanSeqRatio ({g} : Finset (Fin G)) members z a = seqRatio members z a g := by
  simp [meanSeqRatio]

theorem globalRatio_singleton (g : Fin G) :
    globalRatio ({g} : Finset (Fin G)) members z a = seqRatio members z a g := by
  unfold globalRatio normalizedLoss totalRawLoss totalAnchorRawEnergy seqRatio
  simp

theorem globalRatio_eq_seqRatio_of_singleton (g : Fin G) :
    globalRatio ({g} : Finset (Fin G)) members z a
      = meanSeqRatio ({g} : Finset (Fin G)) members z a := by
  rw [globalRatio_singleton, meanSeqRatio_singleton]

/-- 现式 = anchor 能量加权的逐序列比值。 -/
theorem globalRatio_eq_energy_weighted
    (hA : ∀ g ∈ Q, 0 < rawEnergy (members g) (a g)) :
    globalRatio Q members z a =
      (∑ g ∈ Q, rawEnergy (members g) (a g) * seqRatio members z a g)
        / (∑ g ∈ Q, rawEnergy (members g) (a g)) := by
  have hsum : totalRawLoss Q members z a
      = ∑ g ∈ Q, rawEnergy (members g) (a g) * seqRatio members z a g := by
    unfold totalRawLoss
    apply Finset.sum_congr rfl
    intro g hg
    have hne : rawEnergy (members g) (a g) ≠ 0 := ne_of_gt (hA g hg)
    unfold seqRatio
    field_simp [hne]
  unfold globalRatio normalizedLoss totalAnchorRawEnergy
  rw [hsum]

/-- 居中后的 delta 在 token 集合上逐坐标求和为零。 -/
theorem sum_delta_eq_zero {n : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) (j : Fin d) (hs : s.Nonempty) :
    ∑ i ∈ s, delta s z a i j = 0 := by
  unfold delta
  rw [Finset.sum_sub_distrib, sum_center s z j hs, sum_center s a j hs]
  ring

/-- 给同一序列所有 token 加同一个向量，rawLoss 不变。 -/
theorem rawLoss_add_const {n : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) (c : Fin d → ℝ)
    (hs : s.Nonempty) (t : ℝ) :
    rawLoss s (fun i j => z i j + t * c j) a = rawLoss s z a := by
  unfold rawLoss delta
  apply Finset.sum_congr rfl
  intro i hi
  apply Finset.sum_congr rfl
  intro j hj
  have hz : center s (fun k l => z k l + t * c l) i j = center s z i j :=
    CenteredFrozenAnchor.center_translation s z (fun l => t * c l) i j hs
  rw [hz]

theorem globalRatio_add_const
    (hm : ∀ g ∈ Q, (members g).Nonempty)
    (c : Fin d → ℝ) (t : ℝ) :
    globalRatio Q members
        (fun g i j => z g i j + t * c j) a
      = globalRatio Q members z a := by
  unfold globalRatio normalizedLoss totalRawLoss
  congr 1
  apply Finset.sum_congr rfl
  intro g hg
  exact rawLoss_add_const (members g) (z g) (a g) c (hm g hg) t

theorem meanSeqRatio_add_const
    (hm : ∀ g ∈ Q, (members g).Nonempty)
    (c : Fin d → ℝ) (t : ℝ) :
    meanSeqRatio Q members
        (fun g i j => z g i j + t * c j) a
      = meanSeqRatio Q members z a := by
  unfold meanSeqRatio seqRatio
  congr 1
  apply Finset.sum_congr rfl
  intro g hg
  rw [rawLoss_add_const (members g) (z g) (a g) c (hm g hg) t]

/-- 现式沿 pooled/共模方向的导数为 0。 -/
theorem globalRatio_commonOffset_hasDerivAt
    (hm : ∀ g ∈ Q, (members g).Nonempty) (c : Fin d → ℝ) :
    HasDerivAt
      (fun t : ℝ => globalRatio Q members
        (fun g i j => z g i j + t * c j) a) 0 0 := by
  have hfun : (fun t : ℝ => globalRatio Q members
        (fun g i j => z g i j + t * c j) a)
      = fun _ : ℝ => globalRatio Q members z a := by
    funext t
    exact globalRatio_add_const Q members z a hm c t
  rw [hfun]
  exact hasDerivAt_const 0 _

/-- 提案沿 pooled/共模方向的导数同样为 0：改平均方式不能产生共模回复力。 -/
theorem meanSeqRatio_commonOffset_hasDerivAt
    (hm : ∀ g ∈ Q, (members g).Nonempty) (c : Fin d → ℝ) :
    HasDerivAt
      (fun t : ℝ => meanSeqRatio Q members
        (fun g i j => z g i j + t * c j) a) 0 0 := by
  have hfun : (fun t : ℝ => meanSeqRatio Q members
        (fun g i j => z g i j + t * c j) a)
      = fun _ : ℝ => meanSeqRatio Q members z a := by
    funext t
    exact meanSeqRatio_add_const Q members z a hm c t
  rw [hfun]
  exact hasDerivAt_const 0 _

end

end CenteredAnchorSequenceNorm
