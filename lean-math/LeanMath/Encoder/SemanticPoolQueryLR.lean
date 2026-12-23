import Mathlib
import LeanMath.Encoder.InstanceContentBinding

/-!
# SAP 查询—头学习率解耦（QLR-SAP，DEV §2.2.288）

语义注意力池化 `SemanticAttentionPool` 的 logit 为
`s_j = dot q (x_j) / sqrt D`，注意力权重为 `softmaxAttnWeight s`。
本文件只证明与“查询初始 logit 近似均匀、需要更快进入选择性温度区”相关的
有限代数边界：

1. `softmaxAttnWeight_eq_inv_sum_shift`：softmax 权重的平移不变写法；
2. `softmaxAttnWeight_scale_max_mono`：把全部 logit 乘以 `β ≥ 1`，最大者的
   注意力权重不下降（温度升高单调集中）；
3. `softmaxAttnWeight_max_le_of_spread`：若最大 logit 与其余 logit 的差不超过
   `δ ≥ 0`，则最大注意力权重上界为 `1 / (1 + (n-1)e^{-δ})`；
4. `softmaxAttnWeight_eq_inv_card_of_const`：全体 logit 相等时注意力均匀；
5. `logit_drift_bound_of_coord_step`：若每坐标 query 漂移不超过 `Tη`，则与
   每坐标绝对值不超过 `M` 的 token 内积/logit（未除 `√D`）漂移不超过
   `D·T·η·M`。

边界：不形式化真实 Adam/AdamW 更新是否保持 `|Δq_i| ≤ lr_q`、梯度范数、
`q` 的随机初始化分布或 token 经验分布；不证明 logit 尺度与泛化误差/检索
指标的单调关系，也不证明 GPU 实验中 5× 查询学习率的收益、seed 稳健性或
训练稳定性。仅提供“温度—集中”与“学习率—可达漂移”的 deterministic 上界。
-/

namespace SemanticPoolQueryLR

open scoped BigOperators
open InstanceContentBinding

noncomputable section

/-- softmax 权重的平移不变写法：`w_i = 1 / Σ_j exp(s_j - s_i)`。 -/
theorem softmaxAttnWeight_eq_inv_sum_shift {ι : Type*} [Fintype ι] [Nonempty ι]
    (s : ι → ℝ) (i : ι) :
    softmaxAttnWeight s i = 1 / (∑ j, Real.exp (s j - s i)) := by
  have hsum :
      (∑ j, Real.exp (s j - s i)) = (∑ j, Real.exp (s j)) / Real.exp (s i) := by
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro j _
    rw [Real.exp_sub]
  rw [hsum]
  unfold softmaxAttnWeight
  have hne : Real.exp (s i) ≠ 0 := ne_of_gt (Real.exp_pos (s i))
  field_simp [hne]

/-- 温度升高（logit 全体乘 `β ≥ 1`）不降低最大者的 softmax 权重。 -/
theorem softmaxAttnWeight_scale_max_mono {ι : Type*} [Fintype ι] [Nonempty ι]
    (s : ι → ℝ) (m : ι) (hmax : ∀ j, s j ≤ s m) {β : ℝ} (hβ : 1 ≤ β) :
    softmaxAttnWeight s m ≤ softmaxAttnWeight (fun j => β * s j) m := by
  rw [softmaxAttnWeight_eq_inv_sum_shift s m,
    softmaxAttnWeight_eq_inv_sum_shift (fun j => β * s j) m]
  have hpos1 : 0 < ∑ j, Real.exp (s j - s m) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  have hpos2 : 0 < ∑ j, Real.exp (β * s j - β * s m) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  have hle : (∑ j, Real.exp (β * s j - β * s m))
      ≤ (∑ j, Real.exp (s j - s m)) := by
    apply Finset.sum_le_sum
    intro j _
    have hd : s j - s m ≤ 0 := by linarith [hmax j]
    have hrew : β * s j - β * s m = β * (s j - s m) := by ring
    rw [hrew]
    have harg : β * (s j - s m) ≤ s j - s m := by
      have hsub : 0 ≤ β - 1 := by linarith
      nlinarith [mul_nonpos_of_nonneg_of_nonpos hsub hd]
    exact Real.exp_le_exp.mpr harg
  exact one_div_le_one_div_of_le hpos2 hle

/-- logit 展宽上界：最大 logit 与其余 logit 差不超过 `δ` 时，最大注意力权重
不超过 `1 / (1 + (n-1)e^{-δ})`。 -/
theorem softmaxAttnWeight_max_le_of_spread {ι : Type*} [Fintype ι] [Nonempty ι]
    [DecidableEq ι] (s : ι → ℝ) (m : ι) {δ : ℝ} (_hδ : 0 ≤ δ)
    (hspread : ∀ j, s m - s j ≤ δ) :
    softmaxAttnWeight s m
      ≤ 1 / (1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-δ)) := by
  rw [softmaxAttnWeight_eq_inv_sum_shift s m]
  set f : ι → ℝ := fun j => Real.exp (s j - s m) with hf
  have hsplit : (∑ j, f j) = f m + ∑ j ∈ Finset.univ.erase m, f j := by
    rw [Finset.add_sum_erase _ _ (Finset.mem_univ m)]
  have hfm : f m = 1 := by
    simp [hf]
  have hcard_nonempty : 0 < Fintype.card ι := Fintype.card_pos
  have hn_ge_one : (1 : ℝ) ≤ (Fintype.card ι : ℝ) := by
    exact_mod_cast hcard_nonempty
  have htail :
      ((Fintype.card ι : ℝ) - 1) * Real.exp (-δ)
        ≤ ∑ j ∈ Finset.univ.erase m, f j := by
    have hcard_erase : (Finset.univ.erase m).card = Fintype.card ι - 1 := by
      rw [Finset.card_erase_of_mem (Finset.mem_univ m), Finset.card_univ]
    have hcard_cast : ((Finset.univ.erase m).card : ℝ)
        = (Fintype.card ι : ℝ) - 1 := by
      rw [hcard_erase]
      exact Nat.cast_sub hcard_nonempty
    have hterm : ∀ j ∈ Finset.univ.erase m, Real.exp (-δ) ≤ f j := by
      intro j _
      have hsj : s j - s m ≥ -δ := by linarith [hspread j]
      exact Real.exp_le_exp.mpr hsj
    have hsum : ((Finset.univ.erase m).card : ℝ) * Real.exp (-δ)
        ≤ ∑ j ∈ Finset.univ.erase m, f j := by
      simpa using Finset.sum_le_sum hterm
    rwa [hcard_cast] at hsum
  have hden_ge :
      1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-δ) ≤ ∑ j, f j := by
    rw [hsplit, hfm]
    linarith
  have hden_pos :
      0 < 1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-δ) := by
    have : 0 ≤ ((Fintype.card ι : ℝ) - 1) * Real.exp (-δ) := by
      exact mul_nonneg (by linarith) (le_of_lt (Real.exp_pos _))
    linarith
  exact one_div_le_one_div_of_le hden_pos hden_ge

/-- 常数 logit 的 softmax 权重为均匀 `1/n`。 -/
theorem softmaxAttnWeight_eq_inv_card_of_const {ι : Type*} [Fintype ι]
    [Nonempty ι] (c : ℝ) (i : ι) :
    softmaxAttnWeight (fun _ => c) i = 1 / (Fintype.card ι : ℝ) := by
  unfold softmaxAttnWeight
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := by
    exact_mod_cast ne_of_gt (Fintype.card_pos (α := ι))
  have hexp : Real.exp c ≠ 0 := ne_of_gt (Real.exp_pos c)
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp [hexp, hcard]

/-- 每坐标 query 总漂移不超过 `Tη` 时，与有界 token 的未缩放内积漂移上界为
`D·T·η·M`。 -/
theorem logit_drift_bound_of_coord_step {D : ℕ} (q0 qT x : Fin D → ℝ)
    {η M T : ℝ} (hη : 0 ≤ η) (hT : 0 ≤ T)
    (hstep : ∀ i, |qT i - q0 i| ≤ T * η)
    (hx : ∀ i, |x i| ≤ M) :
    |dot (fun i => qT i - q0 i) x| ≤ (D : ℝ) * T * η * M := by
  have hηT : 0 ≤ T * η := mul_nonneg hT hη
  unfold dot
  calc
    |∑ i, (qT i - q0 i) * x i|
        ≤ ∑ i, |(qT i - q0 i) * x i| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i, |qT i - q0 i| * |x i| := by
      apply Finset.sum_congr rfl
      intro i _
      rw [abs_mul]
    _ ≤ ∑ _i : Fin D, (T * η) * M := by
      apply Finset.sum_le_sum
      intro i _
      calc
        |qT i - q0 i| * |x i| ≤ (T * η) * |x i| :=
          mul_le_mul_of_nonneg_right (hstep i) (abs_nonneg _)
        _ ≤ (T * η) * M :=
          mul_le_mul_of_nonneg_left (hx i) hηT
    _ = (D : ℝ) * T * η * M := by
      simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      ring

end

end SemanticPoolQueryLR
