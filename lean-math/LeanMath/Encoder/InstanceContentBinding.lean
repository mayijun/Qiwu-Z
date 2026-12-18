import Mathlib
import LeanMath.Encoder.PairedContrastive

/-! # 实例内容对照绑定（ICB）的有限代数性质（DEV §2.2.215）

候选目标：对一条实例的跨模态 token 集合，用**无参数**的 soft token matching
分数比较 own / 内容匹配 donor / 随机 donor 三个候选，再做候选 softmax CE。
本文件只证明有限维内积、log-sum-exp 与候选 softmax 的代数边界：

1. `setScore_orthogonal`：两模态 token 同时施加保持内积的线性变换 R 时，
   集合分数不变（坐标规范自由，不需要固定 `W_raw` 帧）；
2. `rowLoss_shift` / `candidateLoss_prior_cancel`：候选无关的加性项（query
   先验、源存在性项、文本先验偏置）在候选 softmax CE 中精确相消；
3. `uniform_candidate_loss` / `collapsed_candidate_floor`：所有候选 logit 相等
   时 CE 恰为 `log K`；常数/塌缩解没有免费下降方向；
4. `matchRow_const_sim` / `setScore_const_sim`：所有 token 对相似度都等于 c
   时，减去 `log n` 的集合分数等于 `c / τ`，与源 token 数 n 无关；
5. `matchRow_perm` / `setScore_perm_source` / `setScore_perm_query`：分数对
   源/query token 顺序置换不变；
6. `candidateLoss_two_eq_softplus`：K=2 时退化为既有 `pairLoss`，等分时
   `log 2`，由 own/donor 间隔控制；
7. §7 donor provenance 反例：`setScore_single`、`stale_donor_margin_counterexample`、
   `stale_donor_false_ce_decrease`——存在 token 配置使当代 donor 间隔=0 而陈旧
   donor 间隔>0，且当代分数全相等 CE=log3 时陈旧 donor 分数可让 CE<log3；
8. §8 global-mean 主导与 CE 塌缩捷径（C662）：`dot_center_expand` /
   `dot_center_translation`（中心化对共同平移严格不变）、
   `mean_dominance_suppresses_cosine`（共享均值幅值 M 使原始 unit cosine 对比
   被 O(1/M²) 压缩，而中心化恢复单位对比）、
   `collapse_lowers_loss_without_positive_margin`（K=3 时 own 劣于 donor 的
   初始分数 CE>log3，拉平候选分数到 margin=0 即可把 CE 降到 log3；因此 CE
   从初始 >log3 降到 log3 不需要正 margin/内容对齐）；
9. §9 Z 输出端结构性因果 running-mean 去共模（C664/B1）：`zShift_self_zero`、
   `zShift_translation`、`zShift_bijective`（按 token 减去 running mean 是
   ℝ^d 上的仿射双射，不引入量化瓶颈）、`dot_zShift_of_decomp`（共同偏移被精确
   移除、残差内积恢复）、`dot_zShift_self`（中心化能量展开）、
   `sum_zShift_tokenMean_zero`（μ 为当前 token 集均值时中心化后集合和为 0）、
   `emaStep_translation` / `zShift_running_mean_cancel`（共同平移下因果 EMA
   running mean 与下一 token 中心化共同偏移精确抵消）、
   `centered_noise_zero_margin_counterexample`（去共模后本身不保证有内容对比，
   仍需 ICB/语义门）；
10. §10 全局均值能量势垒（B2）：`hingeBarrier_nonneg/eq_zero_of_le/pos_of_gt`、
   `twoTokenRatio_scale`（尺度不变）、`twoTokenRatio_constant`、
   `constant_collapse_barrier_positive`（常值塌缩不能零损失）、
   `barrier_noise_zero_margin_counterexample`（零均值噪声满足势垒但 margin=0）；
11. §11 正目标 margin 平方铰链 ICB 目标（D）：`hinge2_nonneg`、`hinge2_eq_zero_iff`、
   `directionHingeLoss_eq_zero_iff`、`directionHingeLoss_tie_positive`、
   `directionHingeLoss_strict_decrease_pos_margin`、
   `directionHingeLoss_zero_requires_positive_margin`；
12. §12 显式子空间/全局 token 拆分（B3 负结果）：
   `explicit_subspace_split_counterexample`（固定拆分可让共同方向完全落在内容子空间，
   内容子空间 ρ=1，故固定拆分不保证去共模，按门禁不实施）。

**不证明**：实例内容的可辨识性、matched donor 构造质量、优化可达/收敛、
decoder 源消费/生成收益、token 几何不塌缩、非空/零范数/bf16/eps 数值实现，
以及跨参数步 donor 一致性本身（§7 只证 stale donor 可制造假信号的代数可能性；
代码必须保证 donor 与 own 由同一 optimizer step θ_t 编码，由实现/协议与实验检查）。
§8 只给固定 token 代数反例，不证明中心化后训练必收敛或必学内容。
-/

namespace InstanceContentBinding

open Finset BigOperators

noncomputable section

/-- `ℝ^d` 上的欧氏内积。 -/
def dot {d : ℕ} (x y : Fin d → ℝ) : ℝ := ∑ i, x i * y i

/-- 归一化 token 的余弦相似度；实现先对 token 做 ℓ2 归一化，故等于内积。 -/
def cosUnit {d : ℕ} (x y : Fin d → ℝ) : ℝ := dot x y

/-- 固定温度 `τ` 下，单 query token 对有限源 token 集合的 log-sum-exp 软匹配。 -/
def matchRow (τ : ℝ) {d n : ℕ} (q : Fin d → ℝ) (ks : Fin n → Fin d → ℝ) : ℝ :=
  Real.log (∑ b : Fin n, Real.exp (cosUnit q (ks b) / τ))

/-- token 集合级内容分数：
`(1/m) Σ_a log Σ_b exp(cos(z_a^q,z_b^s)/τ) − log n`。
其中 `m,n` 为 query/source 有效 token 数，定理均在 `0<m, 0<n` 下使用。 -/
def setScore (τ : ℝ) {d m n : ℕ}
    (qs : Fin m → Fin d → ℝ) (ks : Fin n → Fin d → ℝ) : ℝ :=
  (∑ a : Fin m, matchRow τ (qs a) ks) / (m : ℝ) - Real.log (n : ℝ)

/-- 保持内积的线性变换；正交变换是其特例。 -/
def InnerProductPreserving {d : ℕ} (R : (Fin d → ℝ) → (Fin d → ℝ)) : Prop :=
  ∀ x y, dot (R x) (R y) = dot x y

/-- 候选 logits `s` 的交叉熵，目标为 own 候选（由 `i` 指定）。 -/
def candidateLoss {K : ℕ} (s : Fin K → ℝ) (i : Fin K) : ℝ :=
  PairedContrastive.rowLoss s i

/-! ## 1. 共享正交规范不变性 -/

/-- 单位 token 范数在保内积变换下保持。 -/
theorem dot_self_preserved {d : ℕ} {R : (Fin d → ℝ) → (Fin d → ℝ)}
    (hR : InnerProductPreserving R) (x : Fin d → ℝ) :
    dot (R x) (R x) = dot x x :=
  hR x x

/-- `matchRow` 对两模态同时施加保内积变换不变。 -/
theorem matchRow_orthogonal {d n : ℕ} {R : (Fin d → ℝ) → (Fin d → ℝ)}
    (hR : InnerProductPreserving R) (τ : ℝ)
    (q : Fin d → ℝ) (ks : Fin n → Fin d → ℝ) :
    matchRow τ (R q) (fun b => R (ks b)) = matchRow τ q ks := by
  unfold matchRow cosUnit dot at *
  have hterm : ∀ b : Fin n,
      (∑ i, R q i * R (ks b) i) = ∑ i, q i * ks b i := by
    intro b
    exact hR q (ks b)
  simp only [hterm]

/-- `setScore` 对两模态同时施加保内积变换不变：损失不依赖任何固定外部帧。 -/
theorem setScore_orthogonal {d m n : ℕ} {R : (Fin d → ℝ) → (Fin d → ℝ)}
    (hR : InnerProductPreserving R) (τ : ℝ)
    (qs : Fin m → Fin d → ℝ) (ks : Fin n → Fin d → ℝ) :
    setScore τ (fun a => R (qs a)) (fun b => R (ks b)) = setScore τ qs ks := by
  unfold setScore
  have hrow : ∀ a : Fin m,
      matchRow τ (R (qs a)) (fun b => R (ks b)) = matchRow τ (qs a) ks :=
    fun a => matchRow_orthogonal hR τ (qs a) ks
  simp only [hrow]

/-! ## 2. 候选无关加性项精确相消 -/

/-- 给所有候选 logit 加同一常数 `c`，候选 softmax CE 不变。 -/
theorem rowLoss_shift {K : ℕ} (s : Fin K → ℝ) (i : Fin K) (c : ℝ) :
    PairedContrastive.rowLoss (fun j => s j + c) i
      = PairedContrastive.rowLoss s i := by
  unfold PairedContrastive.rowLoss
  have hsum : (∑ j : Fin K, Real.exp (s j + c))
      = Real.exp c * ∑ j : Fin K, Real.exp (s j) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    rw [Real.exp_add, mul_comm]
  have hpos : 0 < ∑ j : Fin K, Real.exp (s j) :=
    PairedContrastive.denominator_pos s i
  rw [hsum, Real.log_mul (ne_of_gt (Real.exp_pos c)) (ne_of_gt hpos), Real.log_exp]
  ring

/-- 候选无关的 query 侧先验/源存在性项（统一加到所有候选）不改变损失。 -/
theorem candidateLoss_prior_cancel {K : ℕ} (s : Fin K → ℝ) (i : Fin K) (b : ℝ) :
    candidateLoss (fun j => s j + b) i = candidateLoss s i :=
  rowLoss_shift s i b

/-- 若候选 logits 可分解为 `b + content_j`，CE 只看 `content` 部分。 -/
theorem candidateLoss_decompose_common {K : ℕ} (s : Fin K → ℝ) (i : Fin K) (b : ℝ) :
    candidateLoss (fun j => b + s j) i = candidateLoss s i := by
  have h := rowLoss_shift s i b
  simpa [candidateLoss, add_comm] using h

/-! ## 3. 均匀/塌缩 logits 的下界 -/

/-- 所有候选 logit 相等时，候选 CE 恰为 `log K`（常数解没有免费下降）。 -/
theorem uniform_candidate_loss {K : ℕ} (hK : 0 < K) (c : ℝ) (i : Fin K) :
    candidateLoss (fun _ : Fin K => c) i = Real.log (K : ℝ) :=
  PairedContrastive.rowLoss_constant hK c i

/-- 若所有候选分数都等于同一值 `v`，候选 CE 仍为 `log K`。 -/
theorem collapsed_candidate_floor {K : ℕ} (hK : 0 < K) (v : ℝ)
    (s : Fin K → ℝ) (hs : ∀ j, s j = v) (i : Fin K) :
    candidateLoss s i = Real.log (K : ℝ) := by
  have hfun : s = fun _ : Fin K => v := funext hs
  rw [hfun]
  exact uniform_candidate_loss hK v i

/-! ## 4. 常数相似度与长度归一化 -/

/-- 若单 query 对所有源 token 的余弦都为 `c`，则 log-sum-exp 为
`log n + c / τ`；减去 `log n` 后长度项精确消失。 -/
theorem matchRow_const_sim {d n : ℕ} (hn : 0 < n) (τ c : ℝ)
    (q : Fin d → ℝ) (ks : Fin n → Fin d → ℝ)
    (h : ∀ b, cosUnit q (ks b) = c) :
    matchRow τ q ks = Real.log (n : ℝ) + c / τ := by
  unfold matchRow
  have hsum : (∑ b : Fin n, Real.exp (cosUnit q (ks b) / τ))
      = (n : ℝ) * Real.exp (c / τ) := by
    have hre : (∑ b : Fin n, Real.exp (cosUnit q (ks b) / τ))
        = ∑ _b : Fin n, Real.exp (c / τ) := by
      apply Finset.sum_congr rfl
      intro b _
      rw [h b]
    rw [hre, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hnR : (n : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hn)
  rw [hsum, Real.log_mul hnR (ne_of_gt (Real.exp_pos (c / τ))), Real.log_exp]

/-- 所有 query×source token 对余弦都为 `c` 时，集合分数为 `c / τ`，
与 query/source 的有效 token 数 `m,n` 无关（长度归一化抵消长度偏差）。 -/
theorem setScore_const_sim {d m n : ℕ} (hm : 0 < m) (hn : 0 < n)
    (τ c : ℝ) (qs : Fin m → Fin d → ℝ) (ks : Fin n → Fin d → ℝ)
    (h : ∀ a b, cosUnit (qs a) (ks b) = c) :
    setScore τ qs ks = c / τ := by
  unfold setScore
  have hrow : ∀ a : Fin m, matchRow τ (qs a) ks = Real.log (n : ℝ) + c / τ :=
    fun a => matchRow_const_sim hn τ c (qs a) ks (h a)
  have hsum : (∑ a : Fin m, matchRow τ (qs a) ks)
      = (m : ℝ) * (Real.log (n : ℝ) + c / τ) := by
    have hre : (∑ a : Fin m, matchRow τ (qs a) ks)
        = ∑ _a : Fin m, (Real.log (n : ℝ) + c / τ) := by
      apply Finset.sum_congr rfl
      intro a _
      rw [hrow a]
    rw [hre, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hmR : (m : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hm)
  rw [hsum]
  field_simp [hmR]
  ring

/-! ## 5. 源 token 置换不变性 -/

/-- `matchRow` 对源 token 顺序置换不变。 -/
theorem matchRow_perm {d n : ℕ} (τ : ℝ)
    (q : Fin d → ℝ) (ks : Fin n → Fin d → ℝ) (σ : Equiv.Perm (Fin n)) :
    matchRow τ q (fun b => ks (σ b)) = matchRow τ q ks := by
  unfold matchRow
  congr 1
  rw [Equiv.sum_comp σ (fun b => Real.exp (cosUnit q (ks b) / τ))]

/-- `setScore` 对源 token 顺序置换不变。 -/
theorem setScore_perm_source {d m n : ℕ} (τ : ℝ)
    (qs : Fin m → Fin d → ℝ) (ks : Fin n → Fin d → ℝ)
    (σ : Equiv.Perm (Fin n)) :
    setScore τ qs (fun b => ks (σ b)) = setScore τ qs ks := by
  unfold setScore
  have hrow : ∀ a : Fin m,
      matchRow τ (qs a) (fun b => ks (σ b)) = matchRow τ (qs a) ks :=
    fun a => matchRow_perm τ (qs a) ks σ
  simp only [hrow]

/-- `setScore` 对 query token 顺序置换不变。 -/
theorem setScore_perm_query {d m n : ℕ} (τ : ℝ)
    (qs : Fin m → Fin d → ℝ) (ks : Fin n → Fin d → ℝ)
    (σ : Equiv.Perm (Fin m)) :
    setScore τ (fun a => qs (σ a)) ks = setScore τ qs ks := by
  unfold setScore
  have hsum : (∑ a : Fin m, matchRow τ (qs (σ a)) ks)
      = ∑ a : Fin m, matchRow τ (qs a) ks := by
    rw [Equiv.sum_comp σ (fun a => matchRow τ (qs a) ks)]
  rw [hsum]

/-! ## 6. 二候选退化与均匀下界 -/

/-- K=2 时候选 CE 等价于既有 `pairLoss`：own/donor logit 间隔决定损失。 -/
theorem candidateLoss_two_eq_softplus (own donor : ℝ) :
    candidateLoss (fun j : Fin 2 => if j = 0 then own else donor) 0
      = PairedContrastive.pairLoss own donor :=
  PairedContrastive.pairLoss_eq_rowLoss own donor

/-- K=2 相等 logit 时损失为 `log 2`。 -/
theorem candidateLoss_two_equal (c : ℝ) :
    candidateLoss (fun _ : Fin 2 => c) 0 = Real.log (2 : ℝ) :=
  uniform_candidate_loss (by norm_num : 0 < 2) c 0

/-! ## 7. donor provenance 反例（C660/C661）

既有定理全部把 query/source/donor 当作固定张量；它们**不**约束 donor 来自哪个
参数时刻。下面给出有限反例：当代（同一参数时刻）donor 与 own 间隔为 0、候选 CE
等于均匀下界 `log 3` 时，一个陈旧参数时刻留下的 donor token 仍可给出严格正间隔
并让候选 CE 低于 `log 3`。因此“训练日志 ICB loss 小于 `log 3`/margin 为正”
不能在没有当代 donor provenance 的前提下当作对齐证据。

该反例只证明“陈旧 donor 可制造虚假下降”这一代数可能性；它不建模参数更新、
优化轨迹或泛化，也不证明修复后的协议必然学到内容。代码边界要求：donor token
必须与当前 optimizer step 的 own 由同一组参数编码（见 `math/dev.md §2.2.215`）。
-/

/-- 单 token 集合、源也为单 token 时，集合分数就是归一化内积除以温度。 -/
theorem setScore_single {d : ℕ} (τ : ℝ) (q s : Fin d → ℝ) :
    setScore τ (fun _ : Fin 1 => q) (fun _ : Fin 1 => s) = dot q s / τ := by
  unfold setScore matchRow cosUnit
  simp

/-- 二维单位向量 `(1, 0)` 与 `(-1, 0)`，用于构造 stale donor 反例。 -/
def unitE : Fin 2 → ℝ := fun i => if i = 0 then 1 else 0

def negUnitE : Fin 2 → ℝ := fun i => if i = 0 then -1 else 0

/-- **陈旧 donor 假信号反例**：存在 token 配置使当代 donor margin 为 0，
而陈旧 donor margin 为正。 -/
theorem stale_donor_margin_counterexample :
    ∃ (q own fresh stale : Fin 2 → ℝ) (τ : ℝ),
      0 < τ ∧
      setScore τ (fun _ : Fin 1 => q) (fun _ : Fin 1 => own)
        - setScore τ (fun _ : Fin 1 => q) (fun _ : Fin 1 => fresh) = 0 ∧
      0 < setScore τ (fun _ : Fin 1 => q) (fun _ : Fin 1 => own)
        - setScore τ (fun _ : Fin 1 => q) (fun _ : Fin 1 => stale) := by
  refine ⟨unitE, unitE, unitE, negUnitE, 1, by norm_num, ?_, ?_⟩
  · simp [setScore_single, dot, unitE]
  · simp [setScore_single, dot, unitE, negUnitE]

/-- **陈旧 donor 候选 CE 下界违背**：K=3 时当代分数全相等给出 `log 3`，
陈旧 donor 严格更低（复用 `rowLoss_lt_log_card_of_correct_max`）。 -/
theorem stale_donor_false_ce_decrease :
    ∃ (own fresh stale : ℝ),
      fresh = own ∧
      stale < own ∧
      candidateLoss (fun _ : Fin 3 => own) 0 = Real.log (3 : ℝ) ∧
      candidateLoss (fun j : Fin 3 => if j = 0 then own else stale) 0
        < Real.log (3 : ℝ) := by
  refine ⟨1, 1, -1, rfl, by norm_num, ?_, ?_⟩
  · exact uniform_candidate_loss (by norm_num : 0 < 3) 1 0
  · apply PairedContrastive.rowLoss_lt_log_card_of_correct_max
    · norm_num
    · intro j hj
      fin_cases j <;> simp_all

/-! ## 8. global-mean 主导与塌缩捷径（C662）

C662 诊断：训练后 token 的全局均值向量 `μ` 占 98–99% 能量（`||μ||≈15`，
中心化 per-coordinate RMS≈0.09），unit 归一化后所有 token 余弦 ≈0.99，
ICB 源 token softmax 熵≈log n（完全均匀）；同时 CE 在 initial 1.15 > log3
时，只需把候选分数拉平（近似塌缩到共同方向）就能把 CE 降到 log3，而无需
正 margin。本节给出这两个机制的有限代数命题；它们只证明几何/目标存在
捷径，不证明优化轨迹、不证明中心化后必收敛。
-/

/-- 中心化内积展开：`dot (x−μ) (y−μ) = dot x y − dot x μ − dot y μ + dot μ μ`。 -/
theorem dot_center_expand {d : ℕ} (μ x y : Fin d → ℝ) :
    dot (fun i => x i - μ i) (fun i => y i - μ i)
      = dot x y - dot x μ - dot y μ + dot μ μ := by
  unfold dot
  have hterm : ∀ i, (x i - μ i) * (y i - μ i)
      = x i * y i - x i * μ i - y i * μ i + μ i * μ i := fun i => by ring
  simp only [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib]

/-- 中心化对共同平移严格不变：所有 token 与均值同时加 `c`，中心化内积不变。 -/
theorem dot_center_translation {d : ℕ} (μ c x y : Fin d → ℝ) :
    dot (fun i => (x i + c i) - (μ i + c i))
        (fun i => (y i + c i) - (μ i + c i))
      = dot (fun i => x i - μ i) (fun i => y i - μ i) := by
  unfold dot
  have hterm : ∀ i,
      ((x i + c i) - (μ i + c i)) * ((y i + c i) - (μ i + c i))
        = (x i - μ i) * (y i - μ i) := fun i => by ring
  simp only [hterm]

/-- 欧氏余弦相似度（对任意非零向量归一化后的内积）。 -/
def unitCos {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  dot x y / (Real.sqrt (dot x x) * Real.sqrt (dot y y))

/-- 二维向量：第一维是共享均值 M，第二维是切向残差 a。 -/
def vMean (M a : ℝ) : Fin 2 → ℝ := fun i => if i = 0 then M else a

/-- **global-mean 主导压缩余弦对比**：在 ℝ² 中取共享均值 `M` 与相反残差
`±1`。`M≥2` 时原始 unit cosine 为 `(M²−1)/(M²+1)`，与 1 的差仅为
`2/(M²+1) ≤ 2/5`；减去均值 `μ=(M,0)` 后两个残差 `(0,1)` 与 `(0,−1)` 的
unit cosine 为 `−1`（对比从 ~0.4 恢复到 2）。 -/
theorem mean_dominance_suppresses_cosine {M : ℝ} (hM : 2 ≤ M) :
    unitCos (vMean M 1) (vMean M (-1)) = (M * M - 1) / (M * M + 1) ∧
    unitCos (vMean 0 1) (vMean 0 (-1)) = -1 ∧
    1 - unitCos (vMean M 1) (vMean M (-1)) ≤ 2 / 5 := by
  have hMpos : (0 : ℝ) < M := by linarith
  have hden : 0 < M * M + 1 := by nlinarith [sq_nonneg M]
  have hdot_self : ∀ a : ℝ,
      dot (vMean M a) (vMean M a) = M * M + a * a := by
    intro a
    unfold dot vMean
    simp [Fin.sum_univ_two]
  have hdot_pair : ∀ a b : ℝ,
      dot (vMean M a) (vMean M b) = M * M + a * b := by
    intro a b
    unfold dot vMean
    simp [Fin.sum_univ_two]
  have hraw : unitCos (vMean M 1) (vMean M (-1))
      = (M * M - 1) / (M * M + 1) := by
    unfold unitCos
    rw [hdot_pair 1 (-1), hdot_self 1, hdot_self (-1)]
    have hs : Real.sqrt (M * M + 1 * 1) * Real.sqrt (M * M + (-1) * (-1))
        = M * M + 1 := by
      have h1 : Real.sqrt (M * M + 1 * 1) = Real.sqrt (M * M + 1) := by ring_nf
      have h2 : Real.sqrt (M * M + (-1) * (-1)) = Real.sqrt (M * M + 1) := by ring_nf
      rw [h1, h2]
      exact Real.mul_self_sqrt (le_of_lt hden)
    have hnum : M * M + 1 * (-1) = M * M - 1 := by ring
    rw [hnum, hs]
  have hcent : unitCos (vMean 0 1) (vMean 0 (-1)) = -1 := by
    unfold unitCos
    have h0 : dot (vMean 0 1) (vMean 0 (-1)) = -1 := by
      unfold dot vMean
      norm_num [Fin.sum_univ_two]
    have h1 : dot (vMean 0 1) (vMean 0 1) = 1 := by
      unfold dot vMean
      norm_num [Fin.sum_univ_two]
    have h2 : dot (vMean 0 (-1)) (vMean 0 (-1)) = 1 := by
      unfold dot vMean
      norm_num [Fin.sum_univ_two]
    rw [h0, h1, h2]
    norm_num
  refine ⟨hraw, hcent, ?_⟩
  rw [hraw]
  have hdiff : 1 - (M * M - 1) / (M * M + 1) = 2 / (M * M + 1) := by
    field_simp [ne_of_gt hden]
    ring
  rw [hdiff]
  apply div_le_div_of_nonneg_left (by norm_num) (by norm_num)
  nlinarith [sq_nonneg M]

/-- **CE 塌缩捷径**：K=3 时存在初始分数 own=0、两个 donor=1（own 严格劣于
donor），其候选 CE 为 `log(1+2e) > log 3`；把所有候选分数拉平到 margin=0
（塌缩解）可把 CE 严格降到 `log 3`，而不产生任何正 margin/内容对齐。 -/
theorem collapse_lowers_loss_without_positive_margin :
    ∃ s : Fin 3 → ℝ,
      0 < s 1 - s 0 ∧
      Real.log 3 < candidateLoss s 0 ∧
      candidateLoss (fun _ : Fin 3 => (0 : ℝ)) 0 = Real.log 3 := by
  refine ⟨fun j : Fin 3 => if j = 0 then (0 : ℝ) else 1, ?_, ?_, ?_⟩
  · norm_num
  · have hloss : candidateLoss (fun j : Fin 3 => if j = 0 then (0 : ℝ) else 1) 0
        = Real.log (1 + 2 * Real.exp 1) := by
      unfold candidateLoss PairedContrastive.rowLoss
      have hsum : (∑ j : Fin 3, Real.exp (if j = 0 then (0 : ℝ) else 1))
          = 1 + 2 * Real.exp 1 := by
        simp [Fin.sum_univ_three, Real.exp_zero]
        ring
      rw [hsum]
      simp
    rw [hloss]
    apply Real.log_lt_log (by norm_num)
    have he : (2 : ℝ) < Real.exp 1 := Real.exp_one_gt_two
    linarith
  · exact uniform_candidate_loss (by norm_num : 0 < 3) 0 0

/-! ## 9. Z 输出端结构性因果 running-mean 去共模（C664 / B1）

C664 只读诊断：C663 icb 臂的 raw Z token 全局均值占能量 99.67%/98.92%，且
每样本 token 均值与全局均值方向余弦 0.9996/0.9976（几乎是同一常数偏移）；
head/core 映射把冻结前端 h 的固定均值放大为全局共模，ICB 训练又把两模态均值
方向拉近（初始 0.29、ctrl 0.21、icb 0.65）。候选 B1 在编码器 Z 输出端按模态做
**因果 running-mean 减法** `z ← z − μ_prior`，μ 由先前样本的 token 均值按
EMA（窗口 W）更新，并随 checkpoint 保存/在 online/EMA target/anchor 之间对齐。

本节证明这个结构层的有限代数边界（固定 token / 固定 μ；不证明优化轨迹、内容
学习、几何不塌缩、decoder 消费或 seed 稳健）：
- 减去固定/共享向量是仿射双射（`zShift_bijective`），**不引入低秩/语义量化
  瓶颈**，也不改变任何 token 对差分（`zShift_translation`）；
- 对分解 `x = μ + a, y = μ + b`，中心化内积精确等于残差内积
  （`dot_zShift_of_decomp`）：共享共模不是被压缩而是被移除；
- μ 取当前 token 集均值时，中心化后集合和为 0（`sum_zShift_tokenMean_zero`）；
- 因果 EMA 更新在共同平移 c 下与 token 一起平移 c，因此下一 token 的中心化
  输出对该共同 c 精确不变（`zShift_running_mean_cancel`）；
- 但去共模**只移除共模通道，不创造内容**：构造零均值 token 集合使
  matched 与 random 分数都为 0、margin=0（`centered_noise_zero_margin_counterexample`），
  故仍必须由 ICB/语义门与实验裁决。
-/

/-- Z 输出端中心化：按 token 减去共享偏移 `μ`（`z ← z − μ`）。 -/
def zShift {d : ℕ} (μ x : Fin d → ℝ) : Fin d → ℝ := fun i => x i - μ i

/-- 减去自身：常值/完全塌缩 token 在中心化后精确变为零向量。 -/
theorem zShift_self_zero {d : ℕ} (μ : Fin d → ℝ) : zShift μ μ = 0 := by
  funext i
  simp [zShift]

/-- 共同平移 c 同时加到 token 与偏移 μ 时，中心化输出精确不变。 -/
theorem zShift_translation {d : ℕ} (μ c x : Fin d → ℝ) :
    zShift (fun i => μ i + c i) (fun i => x i + c i) = zShift μ x := by
  funext i
  unfold zShift
  ring

/-- 减去固定偏移 μ 是单射：不同 token 不会因中心化而合并。 -/
theorem zShift_injective {d : ℕ} (μ : Fin d → ℝ) :
    Function.Injective (zShift μ) := by
  intro x y h
  funext i
  have hi := congrFun h i
  unfold zShift at hi
  linarith

/-- 显式逆映射：中心化输出加回 μ 得到原 token。 -/
theorem zShift_add_inverse {d : ℕ} (μ y : Fin d → ℝ) :
    zShift μ (fun i => y i + μ i) = y := by
  funext i
  unfold zShift
  ring

/-- **无双射/量化瓶颈边界**：减去固定/共享向量是 ℝ^d 上的仿射双射，
因而 Z 的连续性与信息容量不被该结构层降低。 -/
theorem zShift_bijective {d : ℕ} (μ : Fin d → ℝ) :
    Function.Bijective (zShift μ) :=
  ⟨zShift_injective μ, fun y => ⟨fun i => y i + μ i, zShift_add_inverse μ y⟩⟩

/-- 中心化内积对分解 `x = μ + a, y = μ + b` 精确恢复残差内积 `⟨a, b⟩`。 -/
theorem dot_zShift_of_decomp {d : ℕ} (μ a b : Fin d → ℝ) :
    dot (zShift μ (fun i => μ i + a i)) (zShift μ (fun i => μ i + b i))
      = dot a b := by
  unfold zShift dot
  have hterm : ∀ i, ((μ i + a i) - μ i) * ((μ i + b i) - μ i) = a i * b i :=
    fun i => by ring
  simp only [hterm]

/-- 中心化后的能量展开：`‖x−μ‖² = ‖x‖² − 2⟨x,μ⟩ + ‖μ‖²`。 -/
theorem dot_zShift_self {d : ℕ} (μ x : Fin d → ℝ) :
    dot (zShift μ x) (zShift μ x)
      = dot x x - 2 * dot x μ + dot μ μ := by
  unfold zShift
  have h := dot_center_expand μ x x
  rw [h]
  ring

/-- 单步 EMA 更新：`μ' = (1−β)μ + β m`。 -/
def emaStep {d : ℕ} (β : ℝ) (μ m : Fin d → ℝ) : Fin d → ℝ :=
  fun i => (1 - β) * μ i + β * m i

/-- 共同平移 c 下，EMA 更新也精确平移 c。 -/
theorem emaStep_translation {d : ℕ} (β : ℝ) (μ m c : Fin d → ℝ) :
    emaStep β (fun i => μ i + c i) (fun i => m i + c i)
      = fun i => emaStep β μ m i + c i := by
  funext i
  unfold emaStep
  ring

/-- **因果 running-mean 的共同偏移抵消**：若历史 μ、当前样本均值 m 与本样本
raw token x 都含同一共同偏移 c，则先 EMA 更新得到的 μ' 也含 c，下一 token 的
中心化输出 `x+c − μ'` 对该共同偏移严格不变（等价于无 c 时的中心化输出）。 -/
theorem zShift_running_mean_cancel {d : ℕ} (β : ℝ) (μ m c x : Fin d → ℝ) :
    zShift (emaStep β (fun i => μ i + c i) (fun i => m i + c i))
      (fun i => x i + c i)
      = zShift (emaStep β μ m) x := by
  funext i
  unfold zShift emaStep
  ring

/-- token 集均值向量：`μ_i = (1/n) Σ_s x_{s,i}`。 -/
def tokenMean {n d : ℕ} (xs : Fin n → Fin d → ℝ) : Fin d → ℝ :=
  fun i => (∑ s : Fin n, xs s i) / (n : ℝ)

/-- **中心化后集合均值为零**：当偏移 μ 等于当前 token 集均值时，逐坐标
`Σ_s (x_s − μ) = 0`（oracle 中心化版本的精确一阶矩消除）。 -/
theorem sum_zShift_tokenMean_zero {n d : ℕ} (hn : (0 : ℝ) < n)
    (xs : Fin n → Fin d → ℝ) (i : Fin d) :
    (∑ s : Fin n, zShift (tokenMean xs) (xs s) i) = 0 := by
  unfold zShift tokenMean
  rw [Finset.sum_sub_distrib]
  have hconst : (∑ _s : Fin n, (∑ t : Fin n, xs t i) / (n : ℝ))
      = (n : ℝ) * ((∑ t : Fin n, xs t i) / (n : ℝ)) := by
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [hconst]
  field_simp [ne_of_gt hn]
  ring

/-- **去共模不创造内容的反例**：存在两个彼此正交（零内积）的二维 token，
其集合均值分别为自身（单 token 集），中心化后都为零向量；等价地取两个
中心化残差 `(0,1)` 与 `(1,0)`，它们一阶矩为零但内积为 0，matched margin
仍为 0。因此结构中心化只移除共模通道，必须由 ICB 与语义/绑定门验收。 -/
theorem centered_noise_zero_margin_counterexample :
    ∃ (q own matched : Fin 2 → ℝ),
      dot (zShift (fun _ : Fin 2 => (0 : ℝ)) own)
          (zShift (fun _ : Fin 2 => (0 : ℝ)) q) = 0 ∧
      dot (zShift (fun _ : Fin 2 => (0 : ℝ)) matched)
          (zShift (fun _ : Fin 2 => (0 : ℝ)) q) = 0 := by
  refine ⟨fun i => if i = 0 then 1 else 0,
          fun i => if i = 0 then 0 else 1,
          fun i => if i = 0 then 0 else 1, ?_, ?_⟩ <;> simp [dot, zShift]

/-! ## 10. 全局均值能量势垒（B2；`math/dev.md §2.2.218`）

B2 候选在总损失中加入 `λ · relu(ρ − τ)²`，其中 `ρ = ‖mean(tokens)‖² / mean(‖token‖²)`
是全局均值能量占比（按模态，detached 统计仅用于观测，barrier 对 token 可微）。
本节只证有限代数边界：
- `hingeBarrier_nonneg` / `hingeBarrier_eq_zero_of_le` / `hingeBarrier_pos_of_gt`：
  barrier 非负，ρ≤τ 时为零，ρ>τ 时严格正；
- `twoTokenRatio_scale`：ρ 对 token 整体非零缩放严格不变（barrier 不能靠缩
  尺度规避，也不能靠缩尺度降低）；
- `twoTokenRatio_constant` / `constant_collapse_barrier_positive`：常值完全塌缩
  token 的 ρ=1，τ<1 时 barrier 严格正，故常值塌缩不能作为零损失解；
- `barrier_noise_zero_margin_counterexample`：零均值成对正交 token 的 ρ=0、
  barrier=0，但对正交 query 的 matched/random 内积都为 0、margin=0 ⇒ 去共模
  势垒会被“无内容零均值噪声”满足，必须与 ICB/语义门联用，不能单独宣称内容。
-/

/-- 向量按标量缩放的内积：`⟨αx, αy⟩ = α²⟨x, y⟩`。 -/
theorem dot_scale {d : ℕ} (α : ℝ) (x y : Fin d → ℝ) :
    dot (fun i => α * x i) (fun i => α * y i) = α ^ 2 * dot x y := by
  unfold dot
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- 两个 token 的均值向量。 -/
def twoTokenMean {d : ℕ} (x y : Fin d → ℝ) : Fin d → ℝ :=
  fun i => (x i + y i) / 2

/-- 两个 token 的全局均值能量占比 `ρ = ‖mean‖² / (mean ‖x‖²)`。 -/
def twoTokenRatio {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  dot (twoTokenMean x y) (twoTokenMean x y) / ((dot x x + dot y y) / 2)

/-- 平方铰链势垒 `relu(ρ − τ)²`。 -/
def hingeBarrier (τ ρ : ℝ) : ℝ := (max 0 (ρ - τ)) ^ 2

theorem hingeBarrier_nonneg (τ ρ : ℝ) : 0 ≤ hingeBarrier τ ρ := by
  unfold hingeBarrier
  exact sq_nonneg _

theorem hingeBarrier_eq_zero_of_le {τ ρ : ℝ} (h : ρ ≤ τ) : hingeBarrier τ ρ = 0 := by
  unfold hingeBarrier
  rw [max_eq_left (sub_nonpos.mpr h)]
  ring

theorem hingeBarrier_pos_of_gt {τ ρ : ℝ} (h : τ < ρ) : 0 < hingeBarrier τ ρ := by
  unfold hingeBarrier
  have hpos : 0 < ρ - τ := sub_pos.mpr h
  rw [max_eq_right hpos.le]
  exact sq_pos_of_pos hpos

theorem twoTokenMean_scale {d : ℕ} (α : ℝ) (x y : Fin d → ℝ) :
    twoTokenMean (fun i => α * x i) (fun i => α * y i)
      = fun i => α * twoTokenMean x y i := by
  funext i
  unfold twoTokenMean
  ring

/-- **尺度不变**：token 整体乘 α≠0 时 ρ 不变（barrier 无法通过缩放规避）。 -/
theorem twoTokenRatio_scale {d : ℕ} (α : ℝ) (hα : α ≠ 0)
    (x y : Fin d → ℝ) (hden : dot x x + dot y y ≠ 0) :
    twoTokenRatio (fun i => α * x i) (fun i => α * y i) = twoTokenRatio x y := by
  unfold twoTokenRatio
  rw [twoTokenMean_scale, dot_scale, dot_scale, dot_scale]
  have hden2 : (dot x x + dot y y) / 2 ≠ 0 := div_ne_zero hden (by norm_num)
  have hden2α : ((α ^ 2 * dot x x + α ^ 2 * dot y y) / 2) ≠ 0 := by
    have hmul : α ^ 2 * (dot x x + dot y y) ≠ 0 :=
      mul_ne_zero (pow_ne_zero 2 hα) hden
    intro h
    apply hmul
    have h2 : α ^ 2 * dot x x + α ^ 2 * dot y y = 0 := by
      have := congrArg (fun z => z * 2) h
      linarith
    linarith
  field_simp [hden2α, hden2]

/-- 常值塌缩 `x=y=v` 时 ρ=1（只要 v≠0）。 -/
theorem twoTokenRatio_constant {d : ℕ} (v : Fin d → ℝ) (hv : dot v v ≠ 0) :
    twoTokenRatio v v = 1 := by
  unfold twoTokenRatio
  have hmean : twoTokenMean v v = v := by
    funext i
    unfold twoTokenMean
    ring
  rw [hmean]
  have hhalf : (dot v v + dot v v) / 2 = dot v v := by ring
  rw [hhalf]
  field_simp [hv]

/-- **常值塌缩不能零损失**：τ<1 且 v≠0 时，ρ=1 的 barrier 严格正。 -/
theorem constant_collapse_barrier_positive {d : ℕ} (v : Fin d → ℝ)
    (hv : dot v v ≠ 0) {τ : ℝ} (hτ : τ < 1) :
    0 < hingeBarrier τ (twoTokenRatio v v) := by
  rw [twoTokenRatio_constant v hv]
  exact hingeBarrier_pos_of_gt hτ

/-- **无内容反例**：零均值成对 token `(1,0),(-1,0)` 的 ρ=0、barrier(τ=1/2)=0，
但对正交 query `(0,1)` 的内积都为 0（matched margin=0），故势垒本身不保证内容。 -/
theorem barrier_noise_zero_margin_counterexample :
    ∃ (q x y : Fin 2 → ℝ),
      hingeBarrier (1 / 2) (twoTokenRatio x y) = 0 ∧
      dot x q = 0 ∧ dot y q = 0 := by
  refine ⟨fun i => if i = 0 then 0 else 1,
          fun i => if i = 0 then 1 else 0,
          fun i => if i = 0 then -1 else 0, ?_, ?_, ?_⟩ <;>
    simp [hingeBarrier, twoTokenRatio, twoTokenMean, dot, Fin.sum_univ_two]

/-! ## 11. 带正目标 margin 的平方铰链 ICB 目标（D；`math/dev.md §2.2.219`）

CELean §8 证明：三候选 CE 在候选分数拉平到 margin=0 时可从 >log3 降到 log3，
不需要正 margin。D 候选把方向损失换成对 matched/random 两个 margin 的正目标
平方铰链：
`L = ½ [relu(m − (own−matched))² + relu(m − (own−random))²]`，m=0.5>0 固定。
本节证：
- `hinge2_nonneg` / `hinge2_eq_zero_iff`：单边 hinge² 非负且为零 ⇔ 目标 margin 达标；
- `directionHingeLoss_eq_zero_iff`：两方向零损失 ⇔ matched/random 两个 margin
  都 ≥ m（因此零损失必须正 margin，且 tie/负 margin 都不是零损失点）；
- `directionHingeLoss_tie_positive`：tie（两 margin=0）时损失 = m² > 0；
- `directionHingeLoss_strict_decrease_pos_margin`：tie 或任一 margin 未达标时，
  增大 own 分数（同时增大两 margin）使损失严格下降 ⇒ tie 不是驻点/极小点；
- `directionHingeLoss_zero_requires_positive_margin`：若 L=0 且 m>0，则两个
  margin 都严格 >0。
不证明：优化可达、token 余弦分数在共模主导下的参数梯度压缩（C662）、内容可辨识性、
donor 质量或长训稳定；不保证 hinge² 不被共模压缩，只用正 margin 目标消除
“margin=0 附近已接近最低损失”的 CE 塌缩信号。
-/

/-- 单边正目标 margin 平方铰链 `relu(m − Δ)²`。 -/
def hinge2 (m Δ : ℝ) : ℝ := (max 0 (m - Δ)) ^ 2

theorem hinge2_nonneg (m Δ : ℝ) : 0 ≤ hinge2 m Δ := by
  unfold hinge2
  exact sq_nonneg _

theorem hinge2_eq_zero_iff {m Δ : ℝ} : hinge2 m Δ = 0 ↔ m ≤ Δ := by
  constructor
  · intro h
    unfold hinge2 at h
    have hmax : max 0 (m - Δ) = 0 := by
      have hsq : (max 0 (m - Δ)) * (max 0 (m - Δ)) = 0 := by
        simpa [pow_two] using h
      rcases mul_eq_zero.mp hsq with h0 | h0
      · exact h0
      · exact h0
    have hle : m - Δ ≤ max 0 (m - Δ) := le_max_right _ _
    linarith
  · intro h
    unfold hinge2
    have hle : max 0 (m - Δ) = 0 := max_eq_left (by linarith)
    rw [hle]
    ring

/-- 方向损失：matched/random 两个 margin 的正目标平方铰链均值。 -/
def directionHingeLoss (m dmat drnd : ℝ) : ℝ :=
  0.5 * (hinge2 m dmat + hinge2 m drnd)

theorem directionHingeLoss_nonneg (m dmat drnd : ℝ) :
    0 ≤ directionHingeLoss m dmat drnd := by
  unfold directionHingeLoss
  have h1 := hinge2_nonneg m dmat
  have h2 := hinge2_nonneg m drnd
  linarith

/-- **零损失必须正 margin**：L=0 ⇔ matched/random 两个 margin 都 ≥ m。 -/
theorem directionHingeLoss_eq_zero_iff {m dmat drnd : ℝ} :
    directionHingeLoss m dmat drnd = 0 ↔ (m ≤ dmat ∧ m ≤ drnd) := by
  constructor
  · intro h
    unfold directionHingeLoss at h
    have h1 := hinge2_nonneg m dmat
    have h2 := hinge2_nonneg m drnd
    have hz1 : hinge2 m dmat = 0 := by linarith
    have hz2 : hinge2 m drnd = 0 := by linarith
    exact ⟨hinge2_eq_zero_iff.mp hz1, hinge2_eq_zero_iff.mp hz2⟩
  · intro ⟨h1, h2⟩
    unfold directionHingeLoss
    rw [hinge2_eq_zero_iff.mpr h1, hinge2_eq_zero_iff.mpr h2]
    ring

/-- tie（两个 margin=0）时平方铰链损失 = m²（m>0 时严格正）。 -/
theorem directionHingeLoss_tie_positive {m : ℝ} (hm : 0 < m) :
    directionHingeLoss m 0 0 = m ^ 2 := by
  unfold directionHingeLoss hinge2
  have h1 : max 0 (m - 0) = m := by
    rw [sub_zero]
    exact max_eq_right (le_of_lt hm)
  rw [h1]
  ring

/-- **tie 不是极小点**：m>0 时若两个 margin 均未达标且各增加 ε>0（不越过 m），
方向损失严格下降（对应增大 own 分数）。 -/
theorem directionHingeLoss_strict_decrease_pos_margin {m dmat drnd ε : ℝ}
    (h1 : 0 < m - dmat) (h2 : 0 < m - drnd)
    (hε : 0 < ε) (hε1 : ε ≤ m - dmat) (hε2 : ε ≤ m - drnd) :
    directionHingeLoss m (dmat + ε) (drnd + ε) < directionHingeLoss m dmat drnd := by
  unfold directionHingeLoss hinge2
  have h1m : max 0 (m - dmat) = m - dmat := max_eq_right (le_of_lt h1)
  have h2m : max 0 (m - drnd) = m - drnd := max_eq_right (le_of_lt h2)
  have h3m : max 0 (m - (dmat + ε)) = m - dmat - ε := by
    rw [show m - (dmat + ε) = m - dmat - ε by ring]
    exact max_eq_right (by linarith)
  have h4m : max 0 (m - (drnd + ε)) = m - drnd - ε := by
    rw [show m - (drnd + ε) = m - drnd - ε by ring]
    exact max_eq_right (by linarith)
  rw [h1m, h2m, h3m, h4m]
  have e1 : (m - dmat - ε) ^ 2 < (m - dmat) ^ 2 := by
    have h2a : 0 < 2 * (m - dmat) - ε := by linarith
    have hmul : 0 < ε * (2 * (m - dmat) - ε) := mul_pos hε h2a
    nlinarith
  have e2 : (m - drnd - ε) ^ 2 < (m - drnd) ^ 2 := by
    have h2a : 0 < 2 * (m - drnd) - ε := by linarith
    have hmul : 0 < ε * (2 * (m - drnd) - ε) := mul_pos hε h2a
    nlinarith
  linarith

theorem directionHingeLoss_zero_requires_positive_margin {m dmat drnd : ℝ}
    (hm : 0 < m) (h : directionHingeLoss m dmat drnd = 0) :
    0 < dmat ∧ 0 < drnd := by
  have hle := directionHingeLoss_eq_zero_iff.mp h
  exact ⟨lt_of_lt_of_le hm hle.1, lt_of_lt_of_le hm hle.2⟩

/-! ## 12. 显式子空间 / 全局 token 拆分（B3；负结果）

把 Z 的维度显式拆成“全局槽/全局子空间”与“内容子空间”（例如保留前 r 维给全局
token/共模，只用剩余 d−r 维给内容）不能保证去共模：任意固定拆分只移除被选中的
子空间；完全落在内容子空间内的共同方向仍是 100% 均值能量主导。下面在 Fin 2
上给出反例：dim0 为全局槽、dim1 为内容子空间，两 token 全等且只在 dim1 非零，
全局槽为零（拆分/投影删不掉任何东西），但内容子空间 ρ=1。
因此 B3 的“固定拆分/登记正交投影自动去共模”命题被 Lean 否定，按 AGENTS 门禁
3 不实施训练臂；若让拆分方向由数据/注意力动态学习，则等价于 B1/B2 一类的
running 统计层，仍需单独证明其追踪与游戏边界。
-/

theorem explicit_subspace_split_counterexample :
    ∃ v : Fin 2 → ℝ,
      v 0 = 0 ∧ (∃ i, v i ≠ 0) ∧ twoTokenRatio v v = 1 := by
  refine ⟨fun i => if i = 0 then 0 else 1, by simp, ?_, ?_⟩
  · exact ⟨1, by simp⟩
  · apply twoTokenRatio_constant
    simp [dot, Fin.sum_univ_two]


/-! ## 13. Decoder message 源内容线（C 方向；max-pool 内容线与凸组合预算）

C652–C655 的 decoder cross-attn message 是余弦注意力对 RMSNorm 源 token 的凸平均：
均匀覆盖下均值会稀释单个 token 的内容差，且 bounded linear 的 RMS 预算要求 message
RMS≤1。源内容线把源 token 特征逐维 max-pool（置换不变、不被 N 倍平均稀释）经
Frobenius 归一化投影后，与 attention message 做固定凸组合 (1−α)msg+α·cmsg；两路
RMS≤1 时凸组合仍≤1（RMS 是范数，标量界由 blend_le_max 见证）。

本段只证：max-pool 的置换不变性、相对均值对共享 baseline 上单 token bump 的
N 倍保留（N=2 显式例）、以及凸组合不越过两路界。不证真实 token 分布、max-pool
特征语义/可学性、decoder CE 下降、几何/反塌缩或长训/seed 稳健。
-/

/-- 两 token 均值（均匀注意力平均的最简情形）。 -/
def mean2 (a b : ℝ) : ℝ := (a + b) / 2

/-- 两 token 逐维 max-pool。 -/
def maxPool2 (a b : ℝ) : ℝ := max a b

theorem maxPool_perm (a b : ℝ) : maxPool2 a b = maxPool2 b a := by
  simp [maxPool2, max_comm]

/-- 共享 baseline `c` 上单个 token 加 `d>0`：max-pool 保留 d，均值只保留 d/2。 -/
theorem maxPool_bump_vs_mean2 {c d : ℝ} (hd : 0 ≤ d) :
    maxPool2 (c + d) c - maxPool2 c c = d ∧
    mean2 (c + d) c - mean2 c c = d / 2 := by
  constructor
  · simp [maxPool2, max_eq_left (by linarith : c ≤ c + d), max_self]
  · simp [mean2]
    ring

/-- 凸组合不越过两路标量上界（RMS 预算的标量见证）。 -/
theorem blend_le_max {a x y : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1) :
    a * x + (1 - a) * y ≤ max x y := by
  have h1 : a * x ≤ a * max x y :=
    mul_le_mul_of_nonneg_left (le_max_left x y) ha0
  have h2 : (1 - a) * y ≤ (1 - a) * max x y :=
    mul_le_mul_of_nonneg_left (le_max_right x y) (by linarith)
  have h3 : a * max x y + (1 - a) * max x y = max x y := by ring
  linarith

theorem blend_nonneg {a x y : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1)
    (hx : 0 ≤ x) (hy : 0 ≤ y) :
    0 ≤ a * x + (1 - a) * y := by
  have h1 : 0 ≤ a * x := mul_nonneg ha0 hx
  have h2 : 0 ≤ (1 - a) * y := mul_nonneg (by linarith) hy
  linarith

end

end InstanceContentBinding
