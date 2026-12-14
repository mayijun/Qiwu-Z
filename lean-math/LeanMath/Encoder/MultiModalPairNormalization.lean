import Mathlib

/-!
# K 模态逐位置预测对的分层归一化

对应 `math/dev.md` §2.2.71。每个有向对 `(q, s)` 的标量损失 `loss q s` 已由
`MaskedJepaLoss.maskedMean` 在该目标模态的有效位置上归一化。本文件继续证明：

* source 集合为空或权重和为零时显式旁路；
* 只有一个可用 source 时，正权重平均退化为该边自身；
* 全部边损失为同一常数且权重和非零时，source 平均保持该常数；
* target 平均的分母是 active target 数，不包含 PAC/课程系数；
* K=3 全激活时，六个有向边在 source-mean + target-mean 下各得 `1/6`，
  最外层尺度为 2 时各得 `1/3`；
* K=2 target-sum 退化为两条有向边的门控和；
* 逐实例等权与按目标 token 数加权只在计数相等时一致。

这些定理只描述有限实数代数。它们不证明真实 autograd、DDP 通信、checkpoint
恢复、梯度非零、训练稳定、环闭合、跨模态语义或任何实验收益。
-/

namespace MultiModalPairNormalization

open Finset

variable {Q S : Type*} [Fintype Q] [DecidableEq Q]
  [Fintype S] [DecidableEq S]

/-- 目标 q 当前可用的 source：路由允许、样本存在且 source 有效。 -/
def edgeSet (allowed present : Q → S → Bool) (q : Q) : Finset S :=
  univ.filter (fun s => allowed q s && present q s)

/-- 可用 source 的权重和。默认权重全为 1；零权重不应被当成有效任务。 -/
def edgeWeightSum (allowed present : Q → S → Bool)
    (weight : Q → S → ℝ) (q : Q) : ℝ :=
  ∑ s ∈ edgeSet allowed present q, weight q s

/-- 可用 source 的加权损失和。 -/
def edgeLossSum (allowed present : Q → S → Bool)
    (weight loss : Q → S → ℝ) (q : Q) : ℝ :=
  ∑ s ∈ edgeSet allowed present q, weight q s * loss q s

/-- 同一目标 q 的多 source 平均；权重和为零时是 INACTIVE 零，不是完美预测。 -/
noncomputable def sourceMean (allowed present : Q → S → Bool)
    (weight loss : Q → S → ℝ) (q : Q) : ℝ :=
  let wsum := edgeWeightSum allowed present weight q
  if wsum = 0 then 0
  else edgeLossSum allowed present weight loss q / wsum

theorem sourceMean_of_weightSum_ne_zero
    (allowed present : Q → S → Bool) (weight loss : Q → S → ℝ)
    (q : Q) (h : edgeWeightSum allowed present weight q ≠ 0) :
    sourceMean allowed present weight loss q =
      edgeLossSum allowed present weight loss q /
        edgeWeightSum allowed present weight q := by
  simp [sourceMean, h]

theorem sourceMean_empty
    (allowed present : Q → S → Bool) (weight loss : Q → S → ℝ)
    (q : Q) (h : edgeSet allowed present q = ∅) :
    sourceMean allowed present weight loss q = 0 := by
  simp [sourceMean, edgeWeightSum, edgeLossSum, h]

/-- 只有一个可用 source 且其权重非零时，source mean 不额外缩小该边。 -/
theorem sourceMean_singleton
    (allowed present : Q → S → Bool) (weight loss : Q → S → ℝ)
    (q : Q) (s : S) (hset : edgeSet allowed present q = {s})
    (hw : weight q s ≠ 0) :
    sourceMean allowed present weight loss q = loss q s := by
  have hws : edgeWeightSum allowed present weight q = weight q s := by
    simp [edgeWeightSum, hset]
  have hls : edgeLossSum allowed present weight loss q =
      weight q s * loss q s := by
    simp [edgeLossSum, hset]
  have hne : edgeWeightSum allowed present weight q ≠ 0 := by
    rw [hws]
    exact hw
  rw [sourceMean_of_weightSum_ne_zero allowed present weight loss q hne,
    hws, hls]
  field_simp [hw]

/-- 所有可用边同为 c 时，其加权平均仍为 c；只要求权重和非零，
不要求每个权重都为正，但负权重组合的“凸平均”解释需要另加非负前提。 -/
theorem sourceMean_const_of_loss_const
    (allowed present : Q → S → Bool) (weight loss : Q → S → ℝ)
    (q : Q) (c : ℝ)
    (hloss : ∀ s ∈ edgeSet allowed present q, loss q s = c)
    (hws : edgeWeightSum allowed present weight q ≠ 0) :
    sourceMean allowed present weight loss q = c := by
  have hls : edgeLossSum allowed present weight loss q =
      edgeWeightSum allowed present weight q * c := by
    calc
      edgeLossSum allowed present weight loss q =
          ∑ s ∈ edgeSet allowed present q, weight q s * c := by
        apply Finset.sum_congr rfl
        intro s hs
        rw [hloss s hs]
      _ = edgeWeightSum allowed present weight q * c := by
        rw [← Finset.sum_mul]
        rfl
  rw [sourceMean_of_weightSum_ne_zero allowed present weight loss q hws, hls]
  field_simp [hws]

/-- 实际有有效目标的模态集合。PAC/课程系数不进入这个集合。 -/
def targetSet (targetActive : Q → Bool) : Finset Q :=
  univ.filter (fun q => targetActive q)

/-- target mean：只除以 active target 数；`coeff q = λ_q * g_q` 可以为零。 -/
noncomputable def weightedTargetMean (targetActive : Q → Bool)
    (coeff loss : Q → ℝ) : ℝ :=
  let A := targetSet targetActive
  if A.card = 0 then 0
  else (∑ q ∈ A, coeff q * loss q) / (A.card : ℝ)

/-- target sum：不除以 target 数，用于兼容 K=2 图文相加口径。 -/
def weightedTargetSum (targetActive : Q → Bool)
    (coeff loss : Q → ℝ) : ℝ :=
  ∑ q ∈ targetSet targetActive, coeff q * loss q

theorem weightedTargetMean_const_of_unit_coeff
    (targetActive : Q → Bool) (coeff loss : Q → ℝ) (c : ℝ)
    (hcard : (targetSet targetActive).card ≠ 0)
    (hcoeff : ∀ q ∈ targetSet targetActive, coeff q = 1)
    (hloss : ∀ q ∈ targetSet targetActive, loss q = c) :
    weightedTargetMean targetActive coeff loss = c := by
  have hcardR : ((targetSet targetActive).card : ℝ) ≠ 0 := by
    exact_mod_cast hcard
  have hsum : ∑ q ∈ targetSet targetActive, coeff q * loss q =
      ((targetSet targetActive).card : ℝ) * c := by
    calc
      ∑ q ∈ targetSet targetActive, coeff q * loss q =
          ∑ q ∈ targetSet targetActive, c := by
        apply Finset.sum_congr rfl
        intro q hq
        rw [hcoeff q hq, hloss q hq]
        exact one_mul c
      _ = ((targetSet targetActive).card : ℝ) * c := by
        simp [nsmul_eq_mul]
  unfold weightedTargetMean
  simp only [ite_eq_right hcard]
  rw [hsum]
  field_simp [hcardR]

/-- K=3 每个目标有两个 source 时的 source mean。 -/
noncomputable def sourceMean2 (a b : ℝ) : ℝ := (a + b) / 2

/-- 三个目标模态等权的 target mean。 -/
noncomputable def targetMean3 (l0 l1 l2 : ℝ) : ℝ := (l0 + l1 + l2) / 3

/-- K=3 全激活、默认单位权重时，六条有向边在两层平均后各占 1/6。
对角线 q=q 不属于有向跨模态对，也不出现在表达式中。 -/
theorem k3_six_edge_average_eq_sum_div_six
    (l01 l02 l10 l12 l20 l21 : ℝ) :
    targetMean3 (sourceMean2 l01 l02) (sourceMean2 l10 l12)
        (sourceMean2 l20 l21) =
      (l01 + l02 + l10 + l12 + l20 + l21) / 6 := by
  unfold targetMean3 sourceMean2
  ring

/-- 最外层 `pair_loss_scale=2` 只做一次尺度对齐；六条边此时各占 1/3。 -/
theorem k3_six_edge_scale_two_eq_sum_div_three
    (l01 l02 l10 l12 l20 l21 : ℝ) :
    2 * targetMean3 (sourceMean2 l01 l02) (sourceMean2 l10 l12)
        (sourceMean2 l20 l21) =
      (l01 + l02 + l10 + l12 + l20 + l21) / 3 := by
  unfold targetMean3 sourceMean2
  ring

/-- K=2、两个目标均 active 时，target-sum 精确归约为两条有向边的
`coeff_0*l01 + coeff_1*l10`。source 侧由 `sourceMean_singleton` 保持原边值。 -/
theorem k2_weightedTargetSum_eq_two_edges
    (coeff : Fin 2 → ℝ) (l01 l10 : ℝ) :
    weightedTargetSum (fun _ => true) coeff
        (fun q => if q = 0 then l01 else l10) =
      coeff 0 * l01 + coeff 1 * l10 := by
  unfold weightedTargetSum targetSet
  change ∑ q : Fin 2, coeff q * (if q = 0 then l01 else l10) = _
  rw [Fin.sum_univ_two]
  simp

/-! ### B>1：逐实例等权与 token 数加权 -/

variable {B : Type*} [Fintype B] [DecidableEq B]

/-- 所有 B 行都参与时的逐实例等权平均。 -/
noncomputable def instanceRowMean (loss : B → ℝ) : ℝ :=
  (∑ b, loss b) / (Fintype.card B : ℝ)

/-- 以每行有效目标 token 数为权重的行平均；总计数为零时显式为零。 -/
noncomputable def tokenWeightedRowMean (count loss : B → ℝ) : ℝ :=
  let total := ∑ b, count b
  if total = 0 then 0 else (∑ b, count b * loss b) / total

theorem tokenWeightedRowMean_eq_instanceRowMean_of_constant_counts
    (n : ℝ) (hn : n ≠ 0) (hcard : 0 < Fintype.card B) (loss : B → ℝ) :
    tokenWeightedRowMean (fun _ => n) loss = instanceRowMean loss := by
  have hcardR : (Fintype.card B : ℝ) ≠ 0 := by
    exact_mod_cast (ne_of_gt hcard)
  have htotal : ∑ _b : B, n = (Fintype.card B : ℝ) * n := by
    simp [Finset.sum_const, nsmul_eq_mul]
  have hne : (∑ _b : B, n) ≠ 0 := by
    rw [htotal]
    exact mul_ne_zero hcardR hn
  unfold tokenWeightedRowMean
  rw [if_neg hne]
  rw [htotal]
  have hnum : ∑ b : B, n * loss b = n * ∑ b : B, loss b := by
    rw [Finset.mul_sum]
  rw [hnum]
  unfold instanceRowMean
  field_simp [hn, hcardR]

/-- 两行计数为 1 和 100、行均值为 0 和 1 时，逐实例平均为 1/2，
token 加权为 100/101；两种口径一般不等价。 -/
theorem unequal_row_counts_change_weighting :
    tokenWeightedRowMean (![1, 100]) (![0, 1]) = 100 / 101 ∧
      instanceRowMean (![0, 1] : Fin 2 → ℝ) = 1 / 2 := by
  constructor <;> norm_num [tokenWeightedRowMean, instanceRowMean,
    Fin.sum_univ_two]

end MultiModalPairNormalization
