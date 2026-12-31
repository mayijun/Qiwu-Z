import Mathlib
import LeanMath.Encoder.InstanceContentBinding
import LeanMath.Encoder.ReaderSourceResidual

/-!
# Decoder source cross-attention 查询条件化残差 logits（QCSR，DEV §2.2.337）

现有 `SourceCrossAttention` 在 `qk_norm='cosine'` 下 logits 被限制在 [-1,1]，
A820 观测到 final SCA 近均匀平均。QCSR 在 cosine logits 上叠加**预归一化
query-key 内积残差通道**：

  ℓ_j(α) = cos(q̂, k̂_j) + α · (q · k_j) / √h,   α ≥ 0

其中 q, k_j 是归一化前的投影向量。`α=0` 逐位恢复旧 cosine 路径；`α>0` 恢复
query/key 幅度信息，使注意力分布对 query 内容更敏感，但仍是 softmax 凸组合、
连续不量化、无新参数。与 C925 的标量温度 β·cos（只整体缩放同一 logit）不同，
本文件显式证明残差通道可以改变 token 排序（`QCSR_not_scalar_temperature`）。

本文件只证明有限代数与概率边界：
1. `QCSR_alpha_zero`：α=0 恢复 cosine logits；
2. `QCSR_prob_pos` / `QCSR_prob_sum_one`：softmax 权重是非负和为一的凸组合；
3. `QCSR_prob_eq_of_logit_eq` / `QCSR_tie_invariant`：相等 logits/tie 不因 α 改变；
4. `QCSR_common_shift_invariant`：给所有 logits 加同一常量（含 dot 通道的
   query·key-bias 公共项）不改变注意力分布；
5. `QCSR_prob_ratio_eq` / `QCSR_pair_order_iff`：概率比由 logit 差决定，排序与
   logit 差同号；
6. `QCSR_odds_ratio_mono`：当 d_i > d_j 时 α 增大使 i 相对 j 的 odds 严格增大；
7. `QCSR_message_between`：无论 logits 多大，消息仍是 V 的凸组合，落在 V 的
   标量上下界内（输出幅度不会被 logit 放大破坏）；
8. `QCSR_not_scalar_temperature`：存在显式 token 例，cosine 排序与 dot 排序相反，
   故 QCSR 不是任何标量温度重标定（与 C925 的 β·cos 不同）。

不证明：真实 0.3B 训练收益、梯度范数/收敛、bf16/SDPA 数值、与 A820 分布的
定量变化、mask/valid 行实现细节或长程泛化。这些由后续 CPU 回归与预注册 screen 检验。
-/

namespace DecoderSourceQueryRead

open Finset BigOperators

/-- QCSR logit：cosine 通道 `c` + 标量 α 乘 raw-dot 通道 `d`。 -/
noncomputable def qcsrLogit {ι : Type*} (c d : ι → ℝ) (α : ℝ) (i : ι) : ℝ :=
  c i + α * d i

/-- QCSR softmax 权重（复用仓库已有 softmax 定义）。 -/
noncomputable def qcsrWeight {ι : Type*} [Fintype ι]
    (c d : ι → ℝ) (α : ℝ) (i : ι) : ℝ :=
  InstanceContentBinding.softmaxAttnWeight (qcsrLogit c d α) i

/-- 1. α=0 恢复旧 cosine logits。 -/
theorem QCSR_alpha_zero {ι : Type*} (c d : ι → ℝ) :
    qcsrLogit c d 0 = c := by
  funext i
  simp [qcsrLogit]

/-- 2a. softmax 权重严格为正。 -/
theorem QCSR_prob_pos {ι : Type*} [Fintype ι] [Nonempty ι]
    (c d : ι → ℝ) (α : ℝ) (i : ι) :
    0 < qcsrWeight c d α i := by
  unfold qcsrWeight InstanceContentBinding.softmaxAttnWeight
  unfold qcsrLogit
  have hden : 0 < ∑ j : ι, Real.exp (c j + α * d j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  exact div_pos (Real.exp_pos _) hden

/-- 2b. softmax 权重和为 1（合法凸组合）。 -/
theorem QCSR_prob_sum_one {ι : Type*} [Fintype ι] [Nonempty ι]
    (c d : ι → ℝ) (α : ℝ) :
    (∑ i : ι, qcsrWeight c d α i) = 1 := by
  unfold qcsrWeight qcsrLogit
  exact InstanceContentBinding.softmaxAttnWeight_sum_one (fun i => c i + α * d i)

/-- 3a. 两个 token 的 logits 相等时 softmax 概率相等。 -/
theorem QCSR_prob_eq_of_logit_eq {ι : Type*} [Fintype ι] [Nonempty ι]
    (c d : ι → ℝ) (α : ℝ) {i j : ι}
    (h : qcsrLogit c d α i = qcsrLogit c d α j) :
    qcsrWeight c d α i = qcsrWeight c d α j := by
  unfold qcsrWeight InstanceContentBinding.softmaxAttnWeight
  rw [h]

/-- 3b. 两个 token 的 cosine 与 dot 同时相等时，对任意 α 概率相等。 -/
theorem QCSR_tie_invariant {ι : Type*} [Fintype ι] [Nonempty ι]
    (c d : ι → ℝ) (α : ℝ) {i j : ι}
    (hc : c i = c j) (hd : d i = d j) :
    qcsrWeight c d α i = qcsrWeight c d α j := by
  exact QCSR_prob_eq_of_logit_eq c d α (by simp [qcsrLogit, hc, hd])

/-- 4. 给全部 logits 加同一常量不改变 softmax 分布。 -/
theorem QCSR_add_const_invariant {ι : Type*} [Fintype ι] [Nonempty ι]
    (c d : ι → ℝ) (α δ : ℝ) (i : ι) :
    InstanceContentBinding.softmaxAttnWeight
        (fun j => qcsrLogit c d α j + δ) i
      = qcsrWeight c d α i := by
  have hfun : (fun j : ι => qcsrLogit c d α j + δ)
      = fun j : ι => qcsrLogit c d α j + δ := rfl
  rw [hfun]
  exact ReaderSourceResidual.softmaxAttnWeight_add_const
    (qcsrLogit c d α) δ i

/-- 4′. 若 dot 通道对所有 token 增加同一常数（例如 key 的公共平移在 q 上投影），
则 α·d 只产生公共 logit 平移，softmax 分布不变。 -/
theorem QCSR_dot_common_shift_invariant {ι : Type*} [Fintype ι] [Nonempty ι]
    (c d : ι → ℝ) (α δ : ℝ) (i : ι) :
    qcsrWeight c (fun j => d j + δ) α i = qcsrWeight c d α i := by
  unfold qcsrWeight
  have hshift : qcsrLogit c (fun j => d j + δ) α
      = fun j => qcsrLogit c d α j + α * δ := by
    funext j
    unfold qcsrLogit
    ring
  rw [hshift]
  exact ReaderSourceResidual.softmaxAttnWeight_add_const
    (qcsrLogit c d α) (α * δ) i

/-- 5a. 概率比等于 logit 差的指数（分母正，可约）。 -/
theorem QCSR_prob_ratio_eq {ι : Type*} [Fintype ι] [Nonempty ι]
    (c d : ι → ℝ) (α : ℝ) (i j : ι) :
    qcsrWeight c d α i / qcsrWeight c d α j
      = Real.exp (qcsrLogit c d α i - qcsrLogit c d α j) := by
  unfold qcsrWeight InstanceContentBinding.softmaxAttnWeight
  have hZpos : 0 < ∑ k : ι, Real.exp (qcsrLogit c d α k) :=
    Finset.sum_pos (fun k _ => Real.exp_pos _) Finset.univ_nonempty
  have hEi : Real.exp (qcsrLogit c d α i) ≠ 0 :=
    ne_of_gt (Real.exp_pos _)
  have hEj : Real.exp (qcsrLogit c d α j) ≠ 0 :=
    ne_of_gt (Real.exp_pos _)
  rw [Real.exp_sub]
  field_simp [ne_of_gt hZpos, hEi, hEj]

/-- 5b. 两个 token 的概率排序与 logit 差同号：p_i > p_j ↔ ℓ_i > ℓ_j。 -/
theorem QCSR_pair_order_iff {ι : Type*} [Fintype ι] [Nonempty ι]
    (c d : ι → ℝ) (α : ℝ) (i j : ι) :
    qcsrWeight c d α i > qcsrWeight c d α j
      ↔ qcsrLogit c d α i > qcsrLogit c d α j := by
  unfold qcsrWeight InstanceContentBinding.softmaxAttnWeight
  have hZ : 0 < ∑ k : ι, Real.exp (qcsrLogit c d α k) :=
    Finset.sum_pos (fun k _ => Real.exp_pos _) Finset.univ_nonempty
  constructor
  · intro h
    by_contra hnot
    push Not at hnot
    have hexp : Real.exp (qcsrLogit c d α i) ≤ Real.exp (qcsrLogit c d α j) :=
      Real.exp_le_exp.mpr hnot
    have hdiv : Real.exp (qcsrLogit c d α i) / (∑ k : ι, Real.exp (qcsrLogit c d α k))
        ≤ Real.exp (qcsrLogit c d α j) / (∑ k : ι, Real.exp (qcsrLogit c d α k)) :=
      div_le_div_of_nonneg_right hexp (le_of_lt hZ)
    linarith
  · intro h
    have hexp : Real.exp (qcsrLogit c d α j) < Real.exp (qcsrLogit c d α i) :=
      Real.exp_lt_exp.mpr h
    have hdiv : Real.exp (qcsrLogit c d α j) / (∑ k : ι, Real.exp (qcsrLogit c d α k))
        < Real.exp (qcsrLogit c d α i) / (∑ k : ι, Real.exp (qcsrLogit c d α k)) :=
      div_lt_div_of_pos_right hexp hZ
    exact hdiv

/-- 6. 若 dot 通道 d_i > d_j，则 α 增大使 i 相对 j 的 odds 严格增大。 -/
theorem QCSR_odds_ratio_mono (ci cj di dj α β : ℝ)
    (hd : dj < di) (hαβ : α < β) :
    Real.exp ((ci + α * di) - (cj + α * dj))
      < Real.exp ((ci + β * di) - (cj + β * dj)) := by
  apply Real.exp_lt_exp.mpr
  have hpos : 0 < di - dj := by linarith
  have hdiff : 0 < (β - α) * (di - dj) := mul_pos (by linarith) hpos
  nlinarith

/-- 7. 无论 QCSR logits 多大，消息 `Σ p_j v_j` 仍落在 V 的标量上下界内。 -/
theorem QCSR_message_between {ι : Type*} [Fintype ι] [Nonempty ι]
    (c d v : ι → ℝ) (α lo hi : ℝ)
    (hlo : ∀ j, lo ≤ v j) (hhi : ∀ j, v j ≤ hi) :
    lo ≤ (∑ j : ι, qcsrWeight c d α j * v j)
      ∧ (∑ j : ι, qcsrWeight c d α j * v j) ≤ hi := by
  have hsum := QCSR_prob_sum_one c d α
  constructor
  · calc
      lo = lo * (∑ j : ι, qcsrWeight c d α j) := by rw [hsum, mul_one]
      _ = ∑ j : ι, lo * qcsrWeight c d α j := by rw [Finset.mul_sum]
      _ = ∑ j : ι, qcsrWeight c d α j * lo := by
          apply Finset.sum_congr rfl
          intro j _
          ring
      _ ≤ ∑ j : ι, qcsrWeight c d α j * v j := by
          apply Finset.sum_le_sum
          intro j _
          exact mul_le_mul_of_nonneg_left (hlo j)
            (le_of_lt (QCSR_prob_pos c d α j))
  · calc
      (∑ j : ι, qcsrWeight c d α j * v j)
          ≤ ∑ j : ι, qcsrWeight c d α j * hi := by
            apply Finset.sum_le_sum
            intro j _
            exact mul_le_mul_of_nonneg_left (hhi j)
              (le_of_lt (QCSR_prob_pos c d α j))
      _ = (∑ j : ι, qcsrWeight c d α j) * hi := by rw [Finset.sum_mul]
      _ = hi := by rw [hsum, one_mul]

/-- 8. QCSR 不是标量温度重标定（C925）：存在两个 token，其 cosine 通道与 dot
通道排序相反；取 α=1 时 raw-dot 残差改变两者 logit 排序。
显式数值：token a 的 `(c_a, d_a)=(1, 1)`，token b 的 `(c_b, d_b)=(3/5, 3)`；
cosine 排序 a>b，但 dot 排序 b>a，且 α=1 时 ℓ_a=2 < ℓ_b=18/5。 -/
theorem QCSR_not_scalar_temperature :
    ∃ (ca cb da db : ℝ),
      cb < ca ∧ da < db
        ∧ (ca + (0 : ℝ) * da) > (cb + (0 : ℝ) * db)
        ∧ (ca + (1 : ℝ) * da) < (cb + (1 : ℝ) * db) := by
  refine ⟨1, 3 / 5, 1, 3, ?_, ?_, ?_, ?_⟩ <;> norm_num

end DecoderSourceQueryRead
