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

/-! ## 14. 因果 running-mean 的滞后界（B1-fast μ 窗口选择依据）

C665（W=200）与 C664 W 扫描显示：因果中心化不包含当前样本，μ_s 由历史 EMA
更新，当前 token 均值相对 μ_s 的滞后会留下共模残差。一步 EMA 更新
`μ_{s+1} = (1−β)μ_s + β m_s`（β=1/W）下，标量滞后 e_s = m_s − μ_s 满足
`|e_{s+1}| ≤ (1−β)|e_s| + |m_{s+1}−m_s|`。若样本均值每步漂移 ≤δ，则
W 步后稳态滞后 ≤ W·δ（β=1/W 时几何和 ≤ 1/β = W），因此把 W 从 200 降到 50
可将由权重漂移造成的 μ 滞后上界压缩 4 倍。本节只证该确定性递推界：
- `ema_step_lag`：单步滞后分解；
- `geom_succ`：几何和递推恒等式；
- `ema_lag_bound`：t 步滞后 ≤ (1−β)^t B + δ·Σ_{i<t}(1−β)^i。
不证样本均值随机漂移的分布/独立性、多模态耦合、非零初值之外的真实优化轨迹，
也不证 G0–G4 实验门。
-/

/-- 标量 EMA 更新 `μ' = (1−β)μ + βm`。 -/
def emaStepScalar (β μ m : ℝ) : ℝ := (1 - β) * μ + β * m

/-- **单步滞后分解**：先更新后的滞后不超过旧滞后按 (1−β) 收缩加一步漂移。 -/
theorem ema_step_lag {β m_prev m_next μ_prev : ℝ} (hβ1 : β ≤ 1) :
    |m_next - emaStepScalar β μ_prev m_prev|
      ≤ (1 - β) * |m_prev - μ_prev| + |m_next - m_prev| := by
  have hrewrite : m_next - emaStepScalar β μ_prev m_prev
      = (1 - β) * (m_prev - μ_prev) + (m_next - m_prev) := by
    unfold emaStepScalar
    ring
  rw [hrewrite]
  calc |(1 - β) * (m_prev - μ_prev) + (m_next - m_prev)|
      ≤ |(1 - β) * (m_prev - μ_prev)| + |m_next - m_prev| := abs_add_le _ _
    _ = (1 - β) * |m_prev - μ_prev| + |m_next - m_prev| := by
        rw [abs_mul, abs_of_nonneg (by linarith : (0 : ℝ) ≤ 1 - β)]

/-- 几何和递推：`r · Σ_{i<s} r^i + 1 = Σ_{i<s+1} r^i`。 -/
lemma geom_succ (r : ℝ) (s : ℕ) :
    r * (∑ i ∈ Finset.range s, r ^ i) + 1
      = ∑ i ∈ Finset.range (s + 1), r ^ i := by
  induction s with
  | zero => simp
  | succ s ih =>
      have hs : (∑ i ∈ Finset.range (s + 1), r ^ i)
          = (∑ i ∈ Finset.range s, r ^ i) + r ^ s :=
        Finset.sum_range_succ (fun i => r ^ i) s
      calc r * (∑ i ∈ Finset.range (s + 1), r ^ i) + 1
          = r * ((∑ i ∈ Finset.range s, r ^ i) + r ^ s) + 1 := by rw [hs]
        _ = (r * (∑ i ∈ Finset.range s, r ^ i) + 1) + r ^ (s + 1) := by
              rw [pow_succ]
              ring
        _ = (∑ i ∈ Finset.range (s + 1), r ^ i) + r ^ (s + 1) := by rw [ih]
        _ = ∑ i ∈ Finset.range (s + 1 + 1), r ^ i := by
              rw [Finset.sum_range_succ (fun i => r ^ i) (s + 1)]

/-- **因果 EMA 滞后界**：若 `μ` 按 `emaStepScalar` 更新且样本均值每步漂移
≤δ，则 `t` 步后滞后 ≤ `(1−β)^t B + δ·Σ_{i<t}(1−β)^i`（稳态 ≤δ/β = Wδ）。 -/
theorem ema_lag_bound {β δ B : ℝ} (hβ1 : β ≤ 1)
    (m μ : ℕ → ℝ) (h0 : |m 0 - μ 0| ≤ B)
    (hμ : ∀ s, μ (s + 1) = emaStepScalar β (μ s) (m s))
    (hm : ∀ s, |m (s + 1) - m s| ≤ δ) :
    ∀ t : ℕ,
      |m t - μ t|
        ≤ (1 - β) ^ t * B + δ * (∑ i ∈ Finset.range t, (1 - β) ^ i) := by
  intro t
  induction t with
  | zero => simp [h0]
  | succ s ih =>
      have hstep : |m (s + 1) - μ (s + 1)|
          ≤ (1 - β) * |m s - μ s| + δ := by
        rw [hμ s]
        have h1 := ema_step_lag (β := β) (m_prev := m s) (m_next := m (s + 1))
          (μ_prev := μ s) hβ1
        have h2 := hm s
        linarith
      have h1 : (1 - β) * |m s - μ s| + δ
          ≤ (1 - β) * ((1 - β) ^ s * B
              + δ * (∑ i ∈ Finset.range s, (1 - β) ^ i)) + δ := by
        have hcoef : 0 ≤ 1 - β := by linarith
        gcongr
      have hsum := geom_succ (1 - β) s
      calc |m (s + 1) - μ (s + 1)|
          ≤ (1 - β) * |m s - μ s| + δ := hstep
        _ ≤ (1 - β) * ((1 - β) ^ s * B
              + δ * (∑ i ∈ Finset.range s, (1 - β) ^ i)) + δ := h1
        _ = (1 - β) ^ (s + 1) * B
              + δ * (∑ i ∈ Finset.range (s + 1), (1 - β) ^ i) := by
            rw [pow_succ]
            have hsum' := congrArg (fun x => δ * x) hsum
            nlinarith [hsum']

/-! ## 15. token 级样本特异信息诊断（草案；`math/dev.md §2.2.223`）

诊断目标：在冻结前端 h / core / Z 输出各层，对每个模态的 token 集合做
样本级与 token 级能量正交分解，区分
- 全局共模 `μ`；
- 样本均值偏移 `δ_s = m_s − μ`（样本级常数，per-set 中心化会移除）；
- 样本内 token 残差 `r_{s,i} = z_{s,i} − m_s`（token 级离散）。

本节只形式化等长 token 情形的有限代数恒等式：一方向能量分解、线性读出只看
样本均值（pooled 盲区）、per-set 中心化归零样本均值，以及 token 离散但
pooled 读出不可见 witness；变量长加权版本与图像位置的二方向 ANOVA 推导写在
`math/dev.md §2.2.223`，尚未在 Lean 展开。不证明语义/优化/泛化/诊断收益。
-/

/-- 向量欧氏平方范数 `‖x‖²`。 -/
def sqNorm {d : ℕ} (x : Fin d → ℝ) : ℝ := dot x x

/-- 任意有限 token 族的等权均值。 -/
def avg {ι : Type*} [Fintype ι] {d : ℕ} (xs : ι → Fin d → ℝ) : Fin d → ℝ :=
  fun k => (∑ t, xs t k) / (Fintype.card ι : ℝ)

/-- 一维（逐坐标）中心平方和分解。 -/
private lemma scalar_center_decomp {ι : Type*} [Fintype ι]
    (hcard : (0 : ℝ) < (Fintype.card ι : ℝ)) (a : ι → ℝ) (μ : ℝ) :
    ∑ i, (a i - μ) ^ 2
      = (Fintype.card ι : ℝ) * ((∑ i, a i) / (Fintype.card ι : ℝ) - μ) ^ 2
        + ∑ i, (a i - (∑ i, a i) / (Fintype.card ι : ℝ)) ^ 2 := by
  let m : ℝ := (∑ i, a i) / (Fintype.card ι : ℝ)
  have hne : (Fintype.card ι : ℝ) ≠ 0 := ne_of_gt hcard
  have hsum : ∑ i, (a i - m) = 0 := by
    have hconst : (∑ _i : ι, m) = (Fintype.card ι : ℝ) * m := by
      simp [Finset.sum_const, nsmul_eq_mul]
    rw [Finset.sum_sub_distrib, hconst]
    dsimp [m]
    field_simp [hne]
    ring
  have hpoint : ∀ i, (a i - μ) ^ 2
      = (a i - m) ^ 2 + 2 * (m - μ) * (a i - m) + (m - μ) ^ 2 := by
    intro i
    ring
  calc
    ∑ i, (a i - μ) ^ 2
        = ∑ i, ((a i - m) ^ 2 + 2 * (m - μ) * (a i - m) + (m - μ) ^ 2) := by
          apply Finset.sum_congr rfl
          intro i _
          exact hpoint i
    _ = (∑ i, (a i - m) ^ 2)
          + (∑ i, 2 * (m - μ) * (a i - m))
          + (∑ i, (m - μ) ^ 2) := by
          rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
    _ = (Fintype.card ι : ℝ) * (m - μ) ^ 2
          + ∑ i, (a i - m) ^ 2 := by
          have hcross : (∑ i, 2 * (m - μ) * (a i - m)) = 0 := by
            have hmul : (∑ i, 2 * (m - μ) * (a i - m))
                = (2 * (m - μ)) * (∑ i, (a i - m)) := by
              rw [Finset.mul_sum]
            rw [hmul, hsum, mul_zero]
          have hconst : (∑ _i : ι, (m - μ) ^ 2)
              = (Fintype.card ι : ℝ) * (m - μ) ^ 2 := by
            simp [Finset.sum_const, nsmul_eq_mul]
          rw [hcross, hconst]
          ring
    _ = (Fintype.card ι : ℝ) * ((∑ i, a i) / (Fintype.card ι : ℝ) - μ) ^ 2
          + ∑ i, (a i - (∑ i, a i) / (Fintype.card ι : ℝ)) ^ 2 := by
          simp [m]

/-- **向量中心平方和分解**：对有限 token 族 `z` 与任意参考向量 `μ`，
`Σ_t ‖z_t − μ‖² = |ι|·‖avg z − μ‖² + Σ_t ‖z_t − avg z‖²`。 -/
theorem sumSq_center_decomp {ι : Type*} [Fintype ι] {d : ℕ}
    (hcard : (0 : ℝ) < (Fintype.card ι : ℝ))
    (z : ι → Fin d → ℝ) (μ : Fin d → ℝ) :
    ∑ t, sqNorm (fun k => z t k - μ k)
      = (Fintype.card ι : ℝ) * sqNorm (fun k => avg z k - μ k)
        + ∑ t, sqNorm (fun k => z t k - avg z k) := by
  calc
    ∑ t, sqNorm (fun k => z t k - μ k)
        = ∑ t, ∑ k, (z t k - μ k) ^ 2 := by
          simp [sqNorm, dot, pow_two]
    _ = ∑ k, ∑ t, (z t k - μ k) ^ 2 := Finset.sum_comm
    _ = ∑ k, ((Fintype.card ι : ℝ) * (avg z k - μ k) ^ 2
            + ∑ t, (z t k - avg z k) ^ 2) := by
          apply Finset.sum_congr rfl
          intro k _
          exact scalar_center_decomp hcard (fun t => z t k) (μ k)
    _ = (Fintype.card ι : ℝ) * (∑ k, (avg z k - μ k) ^ 2)
            + ∑ k, ∑ t, (z t k - avg z k) ^ 2 := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum]
    _ = (Fintype.card ι : ℝ) * sqNorm (fun k => avg z k - μ k)
            + ∑ t, sqNorm (fun k => z t k - avg z k) := by
          rw [Finset.sum_comm]
          simp [sqNorm, dot, pow_two]

/-- 等长样本数组的全局 token 均值。 -/
def globalMean {S n d : ℕ} (z : Fin S → Fin n → Fin d → ℝ) : Fin d → ℝ :=
  avg (fun p : Fin S × Fin n => z p.1 p.2)

/-- **样本×token 能量正交分解**：总能量精确等于全局共模项、样本均值偏移项、
样本内 token 残差项之和（全部为未归一化能量和，除以 `S·n` 即得归一化占比）。 -/
theorem energy_partition_balanced {S n d : ℕ}
    (hS : (0 : ℝ) < (S : ℝ)) (hn : (0 : ℝ) < (n : ℝ))
    (z : Fin S → Fin n → Fin d → ℝ) :
    (∑ s, ∑ i, sqNorm (z s i))
      = ((S : ℝ) * (n : ℝ)) * sqNorm (globalMean z)
        + ∑ s, (n : ℝ) * sqNorm (fun k => avg (z s) k - globalMean z k)
        + ∑ s, ∑ i, sqNorm (fun k => z s i k - avg (z s) k) := by
  let flat : (Fin S × Fin n) → Fin d → ℝ := fun p => z p.1 p.2
  let μ : Fin d → ℝ := globalMean z
  let m : Fin S → Fin d → ℝ := fun s => avg (z s)
  have hcardProd : (Fintype.card (Fin S × Fin n) : ℝ) = (S : ℝ) * (n : ℝ) := by
    simp [Fintype.card_prod]
  have hcardFlat : (0 : ℝ) < (Fintype.card (Fin S × Fin n) : ℝ) := by
    rw [hcardProd]
    exact mul_pos hS hn
  have htotal : ∑ p : Fin S × Fin n, sqNorm (flat p)
      = ((S : ℝ) * (n : ℝ)) * sqNorm μ
        + ∑ p : Fin S × Fin n, sqNorm (fun k => flat p k - μ k) := by
    have h := sumSq_center_decomp (ι := Fin S × Fin n) hcardFlat flat
      (fun _ : Fin d => (0 : ℝ))
    simpa [sqNorm, dot, globalMean, μ, flat, hcardProd, sub_zero] using h
  have hsample : ∀ s : Fin S,
      ∑ i : Fin n, sqNorm (fun k => flat (s, i) k - μ k)
        = (n : ℝ) * sqNorm (fun k => m s k - μ k)
          + ∑ i : Fin n, sqNorm (fun k => z s i k - m s k) := by
    intro s
    have h := sumSq_center_decomp (ι := Fin n) (by simpa using hn)
      (fun i => z s i) μ
    simpa [flat, m] using h
  calc
    ∑ s, ∑ i, sqNorm (z s i)
        = ∑ p : Fin S × Fin n, sqNorm (flat p) := by
          simp [flat, Fintype.sum_prod_type]
    _ = ((S : ℝ) * (n : ℝ)) * sqNorm μ
          + ∑ p : Fin S × Fin n, sqNorm (fun k => flat p k - μ k) := htotal
    _ = ((S : ℝ) * (n : ℝ)) * sqNorm μ
          + (∑ s, (n : ℝ) * sqNorm (fun k => m s k - μ k)
            + ∑ s, ∑ i, sqNorm (fun k => z s i k - m s k)) := by
          congr 1
          rw [Fintype.sum_prod_type]
          calc
            ∑ s, ∑ i, sqNorm (fun k => flat (s, i) k - μ k)
                = ∑ s, ((n : ℝ) * sqNorm (fun k => m s k - μ k)
                    + ∑ i, sqNorm (fun k => z s i k - m s k)) := by
                  apply Finset.sum_congr rfl
                  intro s _
                  exact hsample s
            _ = (∑ s, (n : ℝ) * sqNorm (fun k => m s k - μ k))
                  + ∑ s, ∑ i, sqNorm (fun k => z s i k - m s k) := by
                  rw [Finset.sum_add_distrib]
    _ = ((S : ℝ) * (n : ℝ)) * sqNorm (globalMean z)
          + ∑ s, (n : ℝ) * sqNorm (fun k => avg (z s) k - globalMean z k)
          + ∑ s, ∑ i, sqNorm (fun k => z s i k - avg (z s) k) := by
          simp [μ, m]
          ring

/-- `dot` 对右侧有限和可交换：`⟨w, Σ_i x_i⟩ = Σ_i ⟨w, x_i⟩`。 -/
private lemma dot_finset_sum_right {d : ℕ} {ι : Type*} [Fintype ι]
    (w : Fin d → ℝ) (xs : ι → Fin d → ℝ) :
    dot w (fun k => ∑ i, xs i k) = ∑ i, dot w (xs i) := by
  calc
    dot w (fun k => ∑ i, xs i k)
        = ∑ k, w k * (∑ i, xs i k) := rfl
    _ = ∑ k, ∑ i, w k * xs i k := by
          apply Finset.sum_congr rfl
          intro k _
          rw [Finset.mul_sum]
    _ = ∑ i, ∑ k, w k * xs i k := Finset.sum_comm
    _ = ∑ i, dot w (xs i) := rfl

/-- **线性读出的 pooled 盲区**：任意线性读出 `w` 的 token 平均只依赖样本均值
`tokenMean xs`；对 per-set 中心化后的 token 平均读出恒为 0。 -/
theorem mean_linear_readout_eq {n d : ℕ} (hn : (0 : ℝ) < n)
    (xs : Fin n → Fin d → ℝ) (w : Fin d → ℝ) :
    (∑ i, dot w (xs i)) = (n : ℝ) * dot w (tokenMean xs) := by
  have htok : dot w (tokenMean xs) = (∑ i, dot w (xs i)) / (n : ℝ) := by
    calc
      dot w (tokenMean xs)
          = (dot w (fun k => ∑ i, xs i k)) / (n : ℝ) := by
              unfold tokenMean dot
              rw [Finset.sum_div]
              apply Finset.sum_congr rfl
              intro k _
              ring
      _ = (∑ i, dot w (xs i)) / (n : ℝ) := by
              rw [dot_finset_sum_right]
  rw [htok]
  have hne : (n : ℝ) ≠ 0 := ne_of_gt hn
  field_simp [hne]

/-- **per-set 中心化归零样本均值**：减去自身 token 均值后，token 族均值向量为零；
因此所有依赖样本均值/pooled 读出的样本级信息被完全移除。 -/
theorem tokenMean_zShift_tokenMean_zero {n d : ℕ} (hn : (0 : ℝ) < n)
    (xs : Fin n → Fin d → ℝ) :
    tokenMean (fun i => zShift (tokenMean xs) (xs i)) = 0 := by
  funext k
  have hsum := sum_zShift_tokenMean_zero hn xs k
  calc
    tokenMean (fun i => zShift (tokenMean xs) (xs i)) k
        = (∑ i, zShift (tokenMean xs) (xs i) k) / (n : ℝ) := rfl
    _ = (0 : ℝ) / (n : ℝ) := by rw [hsum]
    _ = 0 := by simp

/-- **per-set 中心化后的线性读出归零**：`Σ_i ⟨w, x_i − m⟩ = 0`。 -/
theorem mean_linear_readout_centered_zero {n d : ℕ} (hn : (0 : ℝ) < n)
    (xs : Fin n → Fin d → ℝ) (w : Fin d → ℝ) :
    (∑ i, dot w (zShift (tokenMean xs) (xs i))) = 0 := by
  calc
    ∑ i, dot w (zShift (tokenMean xs) (xs i))
        = ∑ i, ∑ k, w k * zShift (tokenMean xs) (xs i) k := rfl
    _ = ∑ k, ∑ i, w k * zShift (tokenMean xs) (xs i) k := Finset.sum_comm
    _ = ∑ k, w k * (∑ i, zShift (tokenMean xs) (xs i) k) := by
          apply Finset.sum_congr rfl
          intro k _
          rw [Finset.mul_sum]
    _ = 0 := by
          apply Finset.sum_eq_zero
          intro k _
          rw [sum_zShift_tokenMean_zero hn xs k, mul_zero]

/-- **token 离散对 pooled 线性读出不可见 witness**：构造两组 token，其均值相同
（均为 0）、对所有线性读出 `q=(1,0)` 的 token 平均相同（均为 0），但第一组存在
非零 token 响应 `⟨q, token⟩=1`，第二组全为 0。 -/
theorem token_dispersion_pooled_blind_witness :
    ∃ (A B : Fin 2 → Fin 2 → ℝ) (q : Fin 2 → ℝ),
      tokenMean A = tokenMean B ∧
      (∑ i : Fin 2, dot q (A i)) = (∑ i : Fin 2, dot q (B i)) ∧
      (∃ i : Fin 2, dot q (A i) ≠ 0) ∧
      (∀ i : Fin 2, dot q (B i) = 0) := by
  let e : Fin 2 → ℝ := fun k => if k = 0 then (1 : ℝ) else 0
  let ne : Fin 2 → ℝ := fun k => if k = 0 then (-1 : ℝ) else 0
  let zero : Fin 2 → ℝ := fun _ => 0
  refine ⟨fun i => if i = 0 then e else ne,
          fun _ => zero, e, ?_, ?_, ?_, ?_⟩
  · funext k
    fin_cases k <;> simp [tokenMean, e, ne, zero, Fin.sum_univ_two]
  · simp [dot, e, ne, zero, Fin.sum_univ_two]
  · refine ⟨0, ?_⟩
    simp [dot, e]
  · intro i
    simp [dot, zero]

/-- 欧氏平方范数的标量伸缩：`‖αx‖² = α²‖x‖²`。 -/
theorem sqNorm_scale {d : ℕ} (α : ℝ) (x : Fin d → ℝ) :
    sqNorm (fun k => α * x k) = α ^ 2 * sqNorm x := by
  unfold sqNorm dot
  have hterm : ∀ k, (α * x k) * (α * x k) = α ^ 2 * (x k * x k) := by
    intro k
    ring
  simp only [hterm]
  rw [← Finset.mul_sum]

/-- 能量占比 `part / total`。 -/
def energyShare (part total : ℝ) : ℝ := part / total

/-- **能量占比的尺度不变性**：全体 token 同乘非零标量 `α` 时，任何能量占比
`E_part / E_tot` 不变（`α²` 精确约去），诊断门不能靠缩尺度规避。 -/
theorem energyShare_scale_invariant (part total α : ℝ) (hα : α ≠ 0) :
    energyShare (α ^ 2 * part) (α ^ 2 * total) = energyShare part total := by
  unfold energyShare
  rw [mul_div_mul_left _ _ (pow_ne_zero 2 hα)]

/-! ## 16. 样本间内容绑定（ICB）的均值—残差双通道草案（`math/dev.md §2.2.224`）

在原 §2.2.215 的 token 集合软匹配（残差通道）之上，增加显式的全局中心化
样本均值通道 `δ_{m,s} = m_{m,s} − μ_m`，使：
- 任意逐模态共同平移 `c`（共同模式）对均值通道与残差通道都严格不可见；
- 样本级偏移 `δ_s` 被均值通道直接保留，不被 per-set 中心化抹掉；
- 样本内残差 `r_{s,i} = z_{s,i} − m_s` 只进入残差通道；
- 常数塌缩时两通道均为零、候选分数相同（不奖励共模幅度）。

本节只证明有限代数边界（固定全局均值 `μ` 与固定 token），不证明估计 μ 的误差/
滞后、优化可达、内容可辨识性、样本级正 margin 学习、decoder 消费或训练收敛。
-/

/-- 样本均值在 token 共同平移 `x ↦ x + c` 下的协变：
`tokenMean(x + c) = tokenMean(x) + c`。 -/
theorem tokenMean_shift {n d : ℕ} (hn : (0 : ℝ) < n)
    (xs : Fin n → Fin d → ℝ) (c : Fin d → ℝ) :
    tokenMean (fun i k => xs i k + c k) = fun k => tokenMean xs k + c k := by
  funext k
  unfold tokenMean
  rw [Finset.sum_add_distrib]
  have hconst : (∑ _i : Fin n, c k) = (n : ℝ) * c k := by
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [hconst]
  field_simp [ne_of_gt hn]

/-- 常值 token 族的均值为该常向量。 -/
theorem tokenMean_const {n d : ℕ} (hn : (0 : ℝ) < n) (v : Fin d → ℝ) :
    tokenMean (fun _ : Fin n => v) = v := by
  funext k
  unfold tokenMean
  simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp [ne_of_gt hn]

/-- 均值通道向量：全局中心化后的样本均值 `δ_s = m_s − μ`。 -/
def meanChannel {n d : ℕ} (μ : Fin d → ℝ) (xs : Fin n → Fin d → ℝ) : Fin d → ℝ :=
  zShift μ (tokenMean xs)

/-- 残差通道 token 集：per-set 中心化残差 `r_{s,i} = z_{s,i} − m_s`。 -/
def residualChannel {n d : ℕ} (xs : Fin n → Fin d → ℝ) : Fin n → Fin d → ℝ :=
  fun i => zShift (tokenMean xs) (xs i)

/-- **均值通道对逐模态共同平移严格不变**：token 与全局均值同时加 `c`，
`meanChannel` 输出逐位不变。 -/
theorem meanChannel_shift {n d : ℕ} (hn : (0 : ℝ) < n)
    (μ c : Fin d → ℝ) (xs : Fin n → Fin d → ℝ) :
    meanChannel (fun k => μ k + c k) (fun i k => xs i k + c k) = meanChannel μ xs := by
  unfold meanChannel
  rw [tokenMean_shift hn]
  exact zShift_translation μ c (tokenMean xs)

/-- **残差通道对逐模态共同平移严格不变**。 -/
theorem residualChannel_shift {n d : ℕ} (hn : (0 : ℝ) < n)
    (c : Fin d → ℝ) (xs : Fin n → Fin d → ℝ) :
    residualChannel (fun i k => xs i k + c k) = residualChannel xs := by
  funext i k
  unfold residualChannel zShift
  rw [tokenMean_shift hn]
  ring

/-- **全局中心化 token 的均值—残差精确重构**：
`z_{s,i} − μ = δ_s + r_{s,i}`，其中 `δ_s = meanChannel μ xs`、`r_{s,i} = residualChannel xs i`。 -/
theorem zShift_decomp_channels {n d : ℕ} (μ : Fin d → ℝ)
    (xs : Fin n → Fin d → ℝ) (i : Fin n) :
    zShift μ (xs i) = fun k => meanChannel μ xs k + residualChannel xs i k := by
  funext k
  unfold meanChannel residualChannel zShift
  ring

/-- 残差通道的 token 集合均值恒为零（per-set 中心化精确消除一阶矩）。 -/
theorem residualChannel_tokenMean_zero {n d : ℕ} (hn : (0 : ℝ) < n)
    (xs : Fin n → Fin d → ℝ) :
    tokenMean (residualChannel xs) = 0 := by
  change tokenMean (fun i => zShift (tokenMean xs) (xs i)) = 0
  exact tokenMean_zShift_tokenMean_zero hn xs

/-- 常值 token 族的残差通道全零。 -/
theorem residualChannel_const_token {n d : ℕ} (hn : (0 : ℝ) < n)
    (v : Fin d → ℝ) :
    residualChannel (fun _ : Fin n => v) = fun _ => 0 := by
  funext i k
  unfold residualChannel zShift
  rw [tokenMean_const hn v]
  simp

/-- 常值 token 族的均值通道为 `v − μ`。 -/
theorem meanChannel_const_token {n d : ℕ} (hn : (0 : ℝ) < n)
    (μ v : Fin d → ℝ) :
    meanChannel μ (fun _ : Fin n => v) = zShift μ v := by
  unfold meanChannel
  rw [tokenMean_const hn v]

/-- **共模完全塌缩时两通道均归零**：所有 token 都等于共同向量 `v` 时均值通道为 0、
残差通道全 0，均值/残差通道逻辑对该共同幅度无任何奖励。 -/
theorem common_collapse_channels_zero {n d : ℕ} (hn : (0 : ℝ) < n) (v : Fin d → ℝ) :
    meanChannel v (fun _ : Fin n => v) = 0 ∧
    residualChannel (fun _ : Fin n => v) = fun _ => 0 := by
  constructor
  · unfold meanChannel
    rw [tokenMean_const hn v]
    exact zShift_self_zero v
  · exact residualChannel_const_token hn v

/-- **两样本均值偏移 witness（M≥2）**：取两个样本的 token 集分别恒为
`vMean M 1` 与 `vMean M (-1)`（样本内残差 r=0），定义 `μ = vMean M 0`。
- 均值通道精确给出 `vMean 0 1` 与 `vMean 0 (-1)`，匹配余弦 1、错配 -1；
- per-set 中心化残差通道全零，无法分辨样本；
- raw unit cosine 的错配 margin 被共模 `M` 压缩到 `2/(M²+1) ≤ 2/5`
  （复用 `mean_dominance_suppresses_cosine`）。
因此样本级内容在均值通道中可辨识且对共模不敏感，而仅靠 per-set 残差或 raw
unit cosine 会丢失/压缩该样本级内容。 -/
theorem dual_channel_sample_offset_witness {M : ℝ} (hM : 2 ≤ M) :
    let μ : Fin 2 → ℝ := vMean M 0
    let q0 : Fin 2 → Fin 2 → ℝ := fun _ => vMean M 1
    let q1 : Fin 2 → Fin 2 → ℝ := fun _ => vMean M (-1)
    meanChannel μ q0 = vMean 0 1 ∧
    meanChannel μ q1 = vMean 0 (-1) ∧
    (residualChannel q0 = fun _ : Fin 2 => (0 : Fin 2 → ℝ)) ∧
    (residualChannel q1 = fun _ : Fin 2 => (0 : Fin 2 → ℝ)) ∧
    unitCos (meanChannel μ q0) (meanChannel μ q0) = 1 ∧
    unitCos (meanChannel μ q0) (meanChannel μ q1) = -1 ∧
    1 - unitCos (q0 0) (q1 0) ≤ 2 / 5 := by
  intro μ q0 q1
  have hmean0 : meanChannel μ q0 = vMean 0 1 := by
    funext k
    fin_cases k <;>
      simp [meanChannel, zShift, tokenMean, μ, q0, vMean]
  have hmean1 : meanChannel μ q1 = vMean 0 (-1) := by
    funext k
    fin_cases k <;>
      simp [meanChannel, zShift, tokenMean, μ, q1, vMean]
  have hres0 : residualChannel q0 = fun _ => (0 : Fin 2 → ℝ) := by
    have : q0 = fun _ : Fin 2 => vMean M 1 := rfl
    rw [this]
    exact residualChannel_const_token (by norm_num : (0 : ℝ) < 2) (vMean M 1)
  have hres1 : residualChannel q1 = fun _ => (0 : Fin 2 → ℝ) := by
    have : q1 = fun _ : Fin 2 => vMean M (-1) := rfl
    rw [this]
    exact residualChannel_const_token (by norm_num : (0 : ℝ) < 2) (vMean M (-1))
  have hself : unitCos (meanChannel μ q0) (meanChannel μ q0) = 1 := by
    rw [hmean0]
    unfold unitCos
    have hdot : dot (vMean 0 1) (vMean 0 1) = 1 := by
      unfold dot vMean
      norm_num [Fin.sum_univ_two]
    rw [hdot]
    norm_num
  have hcross : unitCos (meanChannel μ q0) (meanChannel μ q1) = -1 := by
    rw [hmean0, hmean1]
    exact (mean_dominance_suppresses_cosine hM).2.1
  have hraw : 1 - unitCos (q0 0) (q1 0) ≤ 2 / 5 := by
    exact (mean_dominance_suppresses_cosine hM).2.2
  exact ⟨hmean0, hmean1, hres0, hres1, hself, hcross, hraw⟩

/-- 保内积变换保持余弦（单位模长下即内积）不变：均值/残差通道不依赖外部坐标帧。 -/
theorem unitCos_orthogonal {d : ℕ} {R : (Fin d → ℝ) → (Fin d → ℝ)}
    (hR : InnerProductPreserving R) (x y : Fin d → ℝ) :
    unitCos (R x) (R y) = unitCos x y := by
  unfold unitCos
  rw [hR x y, hR x x, hR y y]

/-- **CE<log3 不保证双正 margin**：K=3 时取 logits
`(0, log(7/5), log(1/2))`，候选 CE = log(29/10) < log 3（own 优于 random），
但 own 劣于 matched（`log(7/5)>0`），两侧正 margin 不成立。故不能以
`loss < log3` 作为样本间内容绑定或正 margin 的证据。 -/
theorem ce_below_log3_not_both_margins_witness :
    ∃ s : Fin 3 → ℝ,
      candidateLoss s 0 < Real.log 3 ∧ ¬ (s 0 > s 1 ∧ s 0 > s 2) := by
  let s : Fin 3 → ℝ := fun j =>
    if j = 0 then 0 else if j = 1 then Real.log (7 / 5) else Real.log (1 / 2)
  refine ⟨s, ?_, ?_⟩
  · have hsum : (∑ j : Fin 3, Real.exp (s j)) = (29 / 10 : ℝ) := by
      have h0 : s 0 = 0 := by simp [s]
      have h1 : s 1 = Real.log (7 / 5) := by simp [s]
      have h2 : s 2 = Real.log (1 / 2) := by simp [s]
      calc
        ∑ j : Fin 3, Real.exp (s j)
            = Real.exp (s 0) + Real.exp (s 1) + Real.exp (s 2) := by
                rw [Fin.sum_univ_three]
        _ = 1 + 7 / 5 + 1 / 2 := by
              rw [h0, h1, h2, Real.exp_zero,
                Real.exp_log (by norm_num : (0 : ℝ) < 7 / 5),
                Real.exp_log (by norm_num : (0 : ℝ) < 1 / 2)]
        _ = 29 / 10 := by norm_num
    unfold candidateLoss PairedContrastive.rowLoss
    rw [hsum]
    have hs0 : s 0 = 0 := by simp [s]
    rw [hs0]
    have hlog : Real.log (29 / 10 : ℝ) < Real.log 3 := by
      apply Real.log_lt_log (by norm_num) (by norm_num)
    simpa using hlog
  · intro h
    have hs0 : s 0 = 0 := by simp [s]
    have hs1 : s 1 = Real.log (7 / 5) := by simp [s]
    have hpos : 0 < Real.log (7 / 5) := Real.log_pos (by norm_num : (1 : ℝ) < 7 / 5)
    rw [hs0, hs1] at h
    linarith [h.1, hpos]

/-! ## 17. Head/core 输出接口的均值—残差因子化与配对内容门禁草案
（`math/dev.md §2.2.225`）

结构接口：把 head/core 的原始 token `u_{s,i}` 分解为一个样本均值 token
`m_s = tokenMean xs` 与 `n` 个零和残差 token `r_{s,i} = u_{s,i} − m_s`
（`token_eq_mean_add_residual`），准确保持逐 token 差
`u_i − u_j = r_i − r_j`，并将样本内能量精确拆为
`‖m_s‖²` 与 `Σ‖r_i‖²`（`sample_energy_factorization`）。

门禁：任何配对内容统计都用 matched − shuffled 差
`pairedDelta score T matchPair shuffPair`；若所有样本 token 集完全相同
（共享模板/纯噪声），该差值对任意评分函数都为 0（`pairedDelta_zero_of_constant_sets`），
因此“低共模 + 高 token 方差”不能替代样本特异内容证据。不证明门禁阈值、
噪声分布下的统计显著性（真实性）、优化可达或训练收益。
-/

/-- 均值—残差因子化重构：`u_{s,i} = m_s + r_{s,i}`。 -/
theorem token_eq_mean_add_residual {n d : ℕ}
    (xs : Fin n → Fin d → ℝ) (i : Fin n) :
    xs i = fun k => tokenMean xs k + residualChannel xs i k := by
  funext k
  unfold residualChannel zShift
  ring

/-- **逐 token 差由残差通道精确保持**：`r_i − r_j = u_i − u_j`。 -/
theorem residual_diff_eq_token_diff {n d : ℕ}
    (xs : Fin n → Fin d → ℝ) (i j : Fin n) :
    (fun k => residualChannel xs i k - residualChannel xs j k)
      = fun k => xs i k - xs j k := by
  funext k
  unfold residualChannel zShift
  ring

/-- **样本内能量精确因子化**：
`Σ_i ‖u_i‖² = n‖m‖² + Σ_i ‖r_i‖²`（两边除以 `n` 即样本内 token 平均能量）。 -/
theorem sample_energy_factorization {n d : ℕ} (hn : (0 : ℝ) < n)
    (xs : Fin n → Fin d → ℝ) :
    (∑ i, sqNorm (xs i))
      = (n : ℝ) * sqNorm (tokenMean xs)
        + ∑ i, sqNorm (residualChannel xs i) := by
  have hcard : (0 : ℝ) < (Fintype.card (Fin n) : ℝ) := by simpa using hn
  have h := sumSq_center_decomp (ι := Fin n) hcard xs (fun _ : Fin d => (0 : ℝ))
  simpa [sqNorm, dot, residualChannel, zShift, avg, tokenMean, Fintype.card_fin, sub_zero] using h

/-- 配对内容门禁的原始差值：匹配对评分均值 − 置换/donor 对评分均值
（未除以 null 标准差；实现中另除以预注册置换 null 标准差并取置信区间下界）。 -/
def pairedDelta {S n d : ℕ}
    (score : (Fin n → Fin d → ℝ) → (Fin n → Fin d → ℝ) → ℝ)
    (T : Fin S → Fin n → Fin d → ℝ)
    (matchPair shuffPair : Fin S → Fin S) : ℝ :=
  (∑ s, score (T s) (T (matchPair s))
    - ∑ s, score (T s) (T (shuffPair s))) / (S : ℝ)

/-- **共享模板/纯噪声不可通过任何配对门**：若所有样本的 token 集完全相同，
则对任意评分函数 `score`、任意匹配/置换配对，`pairedDelta = 0`。 -/
theorem pairedDelta_zero_of_constant_sets {S n d : ℕ} (hS : 0 < S)
    (score : (Fin n → Fin d → ℝ) → (Fin n → Fin d → ℝ) → ℝ)
    (T : Fin S → Fin n → Fin d → ℝ)
    (hconst : ∀ s : Fin S, T s = T ⟨0, hS⟩)
    (matchPair shuffPair : Fin S → Fin S) :
    pairedDelta score T matchPair shuffPair = 0 := by
  let s0 : Fin S := ⟨0, hS⟩
  have hmatch : ∀ s : Fin S, score (T s) (T (matchPair s)) = score (T s0) (T s0) := by
    intro s
    rw [hconst s, hconst (matchPair s)]
  have hshuff : ∀ s : Fin S, score (T s) (T (shuffPair s)) = score (T s0) (T s0) := by
    intro s
    rw [hconst s, hconst (shuffPair s)]
  have hsum1 : (∑ s, score (T s) (T (matchPair s)))
      = (S : ℝ) * score (T s0) (T s0) := by
    calc
      (∑ s, score (T s) (T (matchPair s)))
          = ∑ _s : Fin S, score (T s0) (T s0) := by
              apply Finset.sum_congr rfl
              intro s _
              exact hmatch s
      _ = (S : ℝ) * score (T s0) (T s0) := by
              simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have hsum2 : (∑ s, score (T s) (T (shuffPair s)))
      = (S : ℝ) * score (T s0) (T s0) := by
    calc
      (∑ s, score (T s) (T (shuffPair s)))
          = ∑ _s : Fin S, score (T s0) (T s0) := by
              apply Finset.sum_congr rfl
              intro s _
              exact hshuff s
      _ = (S : ℝ) * score (T s0) (T s0) := by
              simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  unfold pairedDelta
  rw [hsum1, hsum2]
  simp

/-- 配对门差值非零必然要求样本 token 集不全相同（噪声反例的逆否）。 -/
theorem pairedDelta_ne_zero_implies_not_constant_sets {S n d : ℕ} (hS : 0 < S)
    (score : (Fin n → Fin d → ℝ) → (Fin n → Fin d → ℝ) → ℝ)
    (T : Fin S → Fin n → Fin d → ℝ)
    (matchPair shuffPair : Fin S → Fin S)
    (hΔ : pairedDelta score T matchPair shuffPair ≠ 0) :
    ¬ ∀ s : Fin S, T s = T ⟨0, hS⟩ := by
  intro hconst
  exact hΔ (pairedDelta_zero_of_constant_sets hS score T hconst matchPair shuffPair)

/-! ## 18. Raw token-mean teacher-anchor regression（RTA；`math/dev.md §2.2.226`）

C670 候选目标：对每种模态的 raw 有效 token 均值
`z̄_s = (1/n) Σ_i z_{s,i}`，用冻结教师固定 JL-LN 目标
`g_s = LN_d(R t_s)`（逐样本特征零均值、RMS=1）做直接 MSE 回归；
无 trainable adapter、无 running-mean 校正、无外部保护帧。

本文件只证明三条有限代数性质：
1. `pair_mean_mse_constant_lower_bound`：两样本标量目标不同时，任何与样本无关
   的常数解都有严格正平均 MSE，排除常数/共模塌缩成为零损失最优；
2. `dot_error_decomposition`：raw 双模态内积与教师目标内积之差精确分解为
   `⟨e_I, g_T⟩ + ⟨z_I, e_T⟩`（有限维双线性恒等式）；
3. `dot_error_zero_of_aligned`：若两模态 raw 均值逐坐标等于各自教师目标，
   则内积差为 0，raw 语义内积精确继承教师目标几何。

边界：不证明 RTA 在 B=1/小 batch 优化的收敛性、不证明 JL 投影的统计畸变界、
不证明目标教师语义对任意样本可靠、不证明 G1/G2/G3/G4 门达标或 token 级
排列/残差几何；向量形式与逐坐标标量下界一致，但实现仍须用几何门与实验裁决。
-/

/-- **常数塌缩有严格正代价（两样本标量下界）**：对任意 `a b c`，
平均平方误差不小于两目标差平方的四分之一；当 `a≠b` 时任何常数 `c`
都不能使损失降到 0。 -/
theorem pair_mean_mse_constant_lower_bound (a b c : ℝ) :
    (a - b) ^ 2 / 4 ≤ ((a - c) ^ 2 + (b - c) ^ 2) / 2 := by
  nlinarith [sq_nonneg (2 * c - a - b)]

/-- **内积误差精确分解**：令 `e_I = z_I - g_I`、`e_T = z_T - g_T`，则
`⟨z_I,z_T⟩ − ⟨g_I,g_T⟩ = ⟨e_I,g_T⟩ + ⟨z_I,e_T⟩`（有限维逐坐标展开）。 -/
theorem dot_error_decomposition {d : ℕ} (zI zT gI gT : Fin d → ℝ) :
    dot zI zT - dot gI gT
      = dot (fun k => zI k - gI k) gT
        + dot zI (fun k => zT k - gT k) := by
  have h1 : dot (fun k => zI k - gI k) gT
      = dot zI gT - dot gI gT := by
    simp [dot, sub_mul, Finset.sum_sub_distrib]
  have h2 : dot zI (fun k => zT k - gT k)
      = dot zI zT - dot zI gT := by
    simp [dot, mul_sub, Finset.sum_sub_distrib]
  rw [h1, h2]
  ring

/-- **精确对齐继承教师内积**：若两模态 raw 均值逐坐标等于教师目标
（`zI = gI` 且 `zT = gT`），则 raw 内积与教师目标内积之差为 0。 -/
theorem dot_error_zero_of_aligned {d : ℕ} {zI zT gI gT : Fin d → ℝ}
    (hI : ∀ k, zI k = gI k) (hT : ∀ k, zT k = gT k) :
    dot zI zT - dot gI gT = 0 := by
  have hzI : zI = gI := funext hI
  have hzT : zT = gT := funext hT
  rw [hzI, hzT, sub_self]

/-! ## 19. Trainable attention-pooled semantic mean channel + mean–residual factorization
（SAP；`math/dev.md §2.2.227`）

结构接口：冻结塔原始 token 序列 `xs` 经可学习注意力池化得到语义池化 token `m`
（`softmaxAttnWeight` 权重非负且和为 1；`convexPool` 对常值输入不制造样本差异，
只做凸组合与共同平移等变）；随后把旧样本均值通道替换为 `m`，保留零和残差：
`factorizeWithSemantic m xs i = m + residualChannel xs i`。

本节只证明有限代数边界：
1. `softmaxAttnWeight_pos` / `softmaxAttnWeight_sum_one`：softmax 权重是合法凸组合；
2. `convexPool_const` / `convexPool_shift`：常值输入池化后仍为常值（池化本身不
   创造样本特异信息），共同平移下只协变平移；
3. `factorized_mean_eq_semantic`：因子化后 token 集均值恰等于语义池化 token `m`；
4. `factorized_diff_eq_old_diff`：逐 token 差由旧残差通道精确保持；
5. `factorized_energy_decomp`：样本内能量精确分解为 `n‖m‖² + Σ‖r_i‖²`；
6. `mean_pool_grad_split`：等权均值损失对每个 token 的梯度是总梯度 `e/n`
   （说明广播均值通道的梯度按 token 数摊薄；独立语义 token 不再被 `1/n` 摊薄）。

边界：不证明注意力池化在 400 样本/100 步下泛化到评测集、不证明 RTA 优化可达、
不证明 G1–G4 门达标或 seed 稳健性、不证明 value projection / softmax 数值稳定、
不证明变长 valid mask 或 text padding 的加权实现（等长证明与实现按 valid 计数
一一对应，但实现须另行检查 mask/NaN 边界）。
-/

noncomputable def softmaxAttnWeight {ι : Type*} [Fintype ι]
    (s : ι → ℝ) (i : ι) : ℝ :=
  Real.exp (s i) / (∑ j, Real.exp (s j))

theorem softmaxAttnWeight_pos {ι : Type*} [Fintype ι] [Nonempty ι]
    (s : ι → ℝ) (i : ι) : 0 < softmaxAttnWeight s i := by
  unfold softmaxAttnWeight
  have hden : 0 < ∑ j, Real.exp (s j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos (s j)) Finset.univ_nonempty
  exact div_pos (Real.exp_pos (s i)) hden

theorem softmaxAttnWeight_sum_one {ι : Type*} [Fintype ι] [Nonempty ι]
    (s : ι → ℝ) : (∑ i, softmaxAttnWeight s i) = 1 := by
  unfold softmaxAttnWeight
  have hden : 0 < ∑ j, Real.exp (s j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos (s j)) Finset.univ_nonempty
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt hden)

/-- 有限 token 族的加权池化（任意权重，不先假设非负/归一化）。 -/
def convexPool {ι : Type*} [Fintype ι] {d : ℕ}
    (w : ι → ℝ) (xs : ι → Fin d → ℝ) : Fin d → ℝ :=
  fun k => ∑ i, w i * xs i k

/-- **常值输入池化后仍为常值**：权重和为 1 时，池化不能给常值 token 集
制造任何样本间差异。 -/
theorem convexPool_const {ι : Type*} [Fintype ι] {d : ℕ}
    (w : ι → ℝ) (hw : (∑ i, w i) = 1) (v : Fin d → ℝ) :
    convexPool w (fun _ => v) = v := by
  funext k
  unfold convexPool
  calc
    (∑ i, w i * v k) = (∑ i, w i) * v k := by
      rw [Finset.sum_mul]
    _ = v k := by rw [hw, one_mul]

/-- **共同平移等变**：token 族整体加 `c` 时，池化输出同步平移 `c`；
池化不会把共同平移变成样本特异差异。 -/
theorem convexPool_shift {ι : Type*} [Fintype ι] {d : ℕ}
    (w : ι → ℝ) (hw : (∑ i, w i) = 1)
    (xs : ι → Fin d → ℝ) (c : Fin d → ℝ) :
    convexPool w (fun i k => xs i k + c k)
      = fun k => convexPool w xs k + c k := by
  funext k
  unfold convexPool
  calc
    (∑ i, w i * (xs i k + c k))
        = (∑ i, w i * xs i k) + ∑ i, w i * c k := by
          rw [← Finset.sum_add_distrib]
          apply Finset.sum_congr rfl
          intro i _
          ring
    _ = (∑ i, w i * xs i k) + (∑ i, w i) * c k := by
          rw [Finset.sum_mul]
    _ = (∑ i, w i * xs i k) + c k := by rw [hw, one_mul]

/-- 语义池化均值通道因子化：`z_i = m + (x_i − x̄)`。 -/
def factorizeWithSemantic {n d : ℕ} (m : Fin d → ℝ)
    (xs : Fin n → Fin d → ℝ) : Fin n → Fin d → ℝ :=
  fun i k => m k + residualChannel xs i k

/-- **因子化后的 token 集均值恰为语义池化 token**。 -/
theorem factorized_mean_eq_semantic {n d : ℕ} (hn : (0 : ℝ) < n)
    (m : Fin d → ℝ) (xs : Fin n → Fin d → ℝ) :
    tokenMean (factorizeWithSemantic m xs) = m := by
  funext k
  have hres_sum : (∑ i : Fin n, residualChannel xs i k) = 0 := by
    have ht := congrFun (residualChannel_tokenMean_zero hn xs) k
    unfold tokenMean at ht
    have hnR : (n : ℝ) ≠ 0 := ne_of_gt hn
    exact (div_eq_zero_iff.mp ht).resolve_right hnR
  unfold tokenMean factorizeWithSemantic
  rw [Finset.sum_add_distrib]
  have hconst : (∑ _i : Fin n, m k) = (n : ℝ) * m k := by
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [hconst, hres_sum, add_zero]
  field_simp [ne_of_gt hn]

/-- **逐 token 差由旧残差通道精确保持**：因子化加语义均值通道不改变 token 间差异。 -/
theorem factorized_diff_eq_old_diff {n d : ℕ}
    (m : Fin d → ℝ) (xs : Fin n → Fin d → ℝ) (i j : Fin n) :
    (fun k => factorizeWithSemantic m xs i k - factorizeWithSemantic m xs j k)
      = fun k => xs i k - xs j k := by
  funext k
  have h := congrFun (residual_diff_eq_token_diff xs i j) k
  unfold factorizeWithSemantic
  calc
    (m k + residualChannel xs i k) - (m k + residualChannel xs j k)
        = residualChannel xs i k - residualChannel xs j k := by ring
    _ = xs i k - xs j k := h

/-- **样本内能量精确分解**：`Σ_i ‖z_i‖² = n‖m‖² + Σ_i ‖r_i‖²`
（零和残差与均值通道正交，因子化不产生交叉能量）。 -/
theorem factorized_energy_decomp {n d : ℕ} (hn : (0 : ℝ) < n)
    (m : Fin d → ℝ) (xs : Fin n → Fin d → ℝ) :
    (∑ i, sqNorm (factorizeWithSemantic m xs i))
      = (n : ℝ) * sqNorm m
        + ∑ i, sqNorm (residualChannel xs i) := by
  have hcard : (0 : ℝ) < (Fintype.card (Fin n) : ℝ) := by simpa using hn
  have h := sumSq_center_decomp (ι := Fin n) hcard xs
    (fun k => tokenMean xs k - m k)
  have hshift : ∀ i : Fin n,
      (fun k => xs i k - (tokenMean xs k - m k))
        = factorizeWithSemantic m xs i := by
    intro i
    funext k
    unfold factorizeWithSemantic residualChannel zShift
    ring
  have hres : ∀ i : Fin n,
      (fun k => xs i k - avg xs k) = residualChannel xs i := by
    intro i
    funext k
    unfold residualChannel zShift avg
    simp [tokenMean, Fintype.card_fin]
  have havg : (fun k => avg xs k - (tokenMean xs k - m k)) = m := by
    funext k
    unfold avg tokenMean
    simp [Fintype.card_fin]
  -- 将 sumSq_center_decomp 的三部分改写为因子化/残差/语义通道。
  have hleft : (∑ t, sqNorm (fun k => xs t k - (tokenMean xs k - m k)))
      = ∑ t, sqNorm (factorizeWithSemantic m xs t) := by
    apply Finset.sum_congr rfl
    intro t _
    rw [hshift t]
  have hright : (∑ t, sqNorm (fun k => xs t k - avg xs k))
      = ∑ t, sqNorm (residualChannel xs t) := by
    apply Finset.sum_congr rfl
    intro t _
    rw [hres t]
  rw [hleft, hright] at h
  simpa [havg, Fintype.card_fin] using h

/-- **等权均值损失的逐 token 梯度分摊**：总梯度 `e` 对每个 token 的贡献是
`e/n`，和为 `e`；说明广播均值通道的梯度按 token 数摊薄。 -/
theorem mean_pool_grad_split {n : ℕ} (hn : (0 : ℝ) < n) (e : ℝ) :
    (∑ _i : Fin n, e / (n : ℝ)) = e := by
  have hnR : (n : ℝ) ≠ 0 := ne_of_gt hn
  simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp [hnR]

/-! ## 20. 当前损失的对称性与不可辨识性（`math/dev.md §2.2.228`）

把 §2.2.119 的帧规范自由度、§2.2.223/§2.2.224 的共模/均值—残差分解，以及
RTA/SAP 的输出端修补合并成三条有限代数边界：

1. 共同平移下 token 差、per-set 残差、全局中心化后的样本偏移不变；
   per-set 中心化精确移除样本级偏移，全局中心化保留它；
2. RTA raw MSE 精确分解为“全局均值差项 + 样本中心化残差项”；
   常数学生可以在零 centered 内容下拟合教师共享均值并拿到高 raw cos；
3. 几何指标（cos、能量占比、PR）对全局缩放/共同平移/正交变换不变，
   因此修 mean-dominance/几何指标不等于产生样本特异语义。

边界：不证明优化收敛、泛化、G1–G4 或语义正确性；只给有限代数恒等式与
显式 witness。帧正交规范自由度见 `GaugeFreedom.lean`；共同平移不变性见 §9/§16。
-/

/-- raw cosine（非单位向量）；分母为零时无定义，本文件只用于正范数 witness。 -/
def rawCos {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  dot x y / (Real.sqrt (dot x x) * Real.sqrt (dot y y))

/-- **正缩放不改变 raw cosine**：`rawCos (αx) (αy) = rawCos x y`（α>0）。
几何读数的尺度不变性说明它不能区分样本特异内容与共模幅度。 -/
theorem rawCos_scale_invariant {d : ℕ} (α : ℝ) (hα : 0 < α) (x y : Fin d → ℝ) :
    rawCos (fun k => α * x k) (fun k => α * y k) = rawCos x y := by
  unfold rawCos
  have hdot : ∀ u v : Fin d → ℝ,
      dot (fun k => α * u k) (fun k => α * v k) = α ^ 2 * dot u v := by
    intro u v
    unfold dot
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    ring
  rw [hdot x y, hdot x x, hdot y y]
  have hsqrtx : Real.sqrt (α ^ 2 * dot x x) = α * Real.sqrt (dot x x) := by
    rw [Real.sqrt_mul (sq_nonneg α), Real.sqrt_sq (le_of_lt hα)]
  have hsqrty : Real.sqrt (α ^ 2 * dot y y) = α * Real.sqrt (dot y y) := by
    rw [Real.sqrt_mul (sq_nonneg α), Real.sqrt_sq (le_of_lt hα)]
  rw [hsqrtx, hsqrty]
  field_simp [ne_of_gt hα]

/-- 样本均值的线性性：`avg (x − y) = avg x − avg y`。 -/
theorem avg_sub {ι : Type*} [Fintype ι] {d : ℕ}
    (x y : ι → Fin d → ℝ) :
    avg (fun t => fun k => x t k - y t k) = fun k => avg x k - avg y k := by
  funext k
  unfold avg
  rw [Finset.sum_sub_distrib, sub_div]

/-- **RTA raw MSE 的均值—中心化精确分解**：
`(1/S)Σ_s ‖z_s − g_s‖² = ‖avg z − avg g‖²
  + (1/S)Σ_s ‖(z_s − avg z) − (g_s − avg g)‖²`。
故 raw MSE 可被“匹配教师共享均值”单独降低；centered 残差项与均值项正交。 -/
theorem rta_mean_mse_decomp {S d : ℕ} (hS : (0 : ℝ) < (S : ℝ))
    (z g : Fin S → Fin d → ℝ) :
    (1 / (S : ℝ)) * ∑ s : Fin S, sqNorm (fun k => z s k - g s k)
      = sqNorm (fun k => avg z k - avg g k)
        + (1 / (S : ℝ)) * ∑ s : Fin S,
            sqNorm (fun k => (z s k - avg z k) - (g s k - avg g k)) := by
  let w : Fin S → Fin d → ℝ := fun s k => z s k - g s k
  have hcard : (0 : ℝ) < (Fintype.card (Fin S) : ℝ) := by simpa using hS
  have h := sumSq_center_decomp (ι := Fin S) hcard w (fun _ : Fin d => (0 : ℝ))
  have havgw : avg w = fun k => avg z k - avg g k := by
    unfold w
    exact avg_sub z g
  have hleft : (∑ s : Fin S, sqNorm (fun k => w s k - (0 : ℝ)))
      = ∑ s : Fin S, sqNorm (fun k => z s k - g s k) := by
    apply Finset.sum_congr rfl
    intro s _
    simp [w]
  have hright1 : sqNorm (fun k => avg w k - (0 : ℝ))
      = sqNorm (fun k => avg z k - avg g k) := by
    rw [havgw]
    simp
  have hright2 : (∑ s : Fin S, sqNorm (fun k => w s k - avg w k))
      = ∑ s : Fin S,
          sqNorm (fun k => (z s k - avg z k) - (g s k - avg g k)) := by
    apply Finset.sum_congr rfl
    intro s _
    congr 1
    funext k
    simp only [w, havgw]
    ring
  rw [hleft, hright1, hright2] at h
  have hcardS : ((Fintype.card (Fin S) : ℕ) : ℝ) = (S : ℝ) := by simp
  rw [hcardS] at h
  -- h : ∑ sqNorm(z-g) = S * A + B
  rw [h]
  field_simp [ne_of_gt hS]

/-- 中心化向量逐坐标和为零（用于 raw 内积的均值—中心化分解）。 -/
lemma sum_sub_avg_zero {ι : Type*} [Fintype ι] {d : ℕ}
    (hcard : (Fintype.card ι : ℝ) ≠ 0) (xs : ι → Fin d → ℝ) (k : Fin d) :
    ∑ t, (xs t k - avg xs k) = 0 := by
  unfold avg
  rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
  change (∑ t, xs t k) - (Fintype.card ι : ℝ) *
      ((∑ t, xs t k) / (Fintype.card ι : ℝ)) = 0
  have hmul : (Fintype.card ι : ℝ) *
      ((∑ t, xs t k) / (Fintype.card ι : ℝ)) = ∑ t, xs t k := by
    field_simp [hcard]
  rw [hmul, sub_self]

/-- **raw 内积的均值—中心化精确分解**：
`∑_s dot z_s g_s = S * dot (avg z) (avg g)
  + ∑_s dot (z_s − avg z) (g_s − avg g)`。
因此 raw cosine 的分子可分解为共享均值项与 centered 项；当 centered 方差相对
均值范数偏小时，raw 检索主要由均值对齐驱动，不能仅凭 raw cos 判断样本特异语义。 -/
theorem sum_dot_center_decomp {ι : Type*} [Fintype ι] {d : ℕ}
    (hcard : (Fintype.card ι : ℝ) ≠ 0) (z g : ι → Fin d → ℝ) :
    ∑ s, dot (z s) (g s)
      = (Fintype.card ι : ℝ) * dot (avg z) (avg g)
        + ∑ s, dot (fun k => z s k - avg z k)
                    (fun k => g s k - avg g k) := by
  have hz : ∀ k : Fin d, ∑ s, (z s k - avg z k) = 0 :=
    fun k => sum_sub_avg_zero hcard z k
  have hg : ∀ k : Fin d, ∑ s, (g s k - avg g k) = 0 :=
    fun k => sum_sub_avg_zero hcard g k
  have hcross1 : ∑ s, dot (fun k => z s k - avg z k) (avg g) = 0 := by
    unfold dot
    rw [Finset.sum_comm]
    apply Finset.sum_eq_zero
    intro k _
    have hmul : ∑ s, (z s k - avg z k) * avg g k
        = (avg g k) * ∑ s, (z s k - avg z k) := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro s _
      ring
    rw [hmul, hz k, mul_zero]
  have hcross2 : ∑ s, dot (avg z) (fun k => g s k - avg g k) = 0 := by
    unfold dot
    rw [Finset.sum_comm]
    apply Finset.sum_eq_zero
    intro k _
    have hmul : ∑ s, avg z k * (g s k - avg g k)
        = (avg z k) * ∑ s, (g s k - avg g k) := by
      rw [Finset.mul_sum]
    rw [hmul, hg k, mul_zero]
  have hexp : ∀ s, dot (z s) (g s)
      = dot (avg z) (avg g)
        + dot (avg z) (fun k => g s k - avg g k)
        + dot (fun k => z s k - avg z k) (avg g)
        + dot (fun k => z s k - avg z k) (fun k => g s k - avg g k) := by
    intro s
    unfold dot
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro k _
    have hz' : z s k = avg z k + (z s k - avg z k) := by ring
    have hg' : g s k = avg g k + (g s k - avg g k) := by ring
    rw [hz', hg']
    ring
  calc
    ∑ s, dot (z s) (g s)
        = ∑ s, (dot (avg z) (avg g)
          + dot (avg z) (fun k => g s k - avg g k)
          + dot (fun k => z s k - avg z k) (avg g)
          + dot (fun k => z s k - avg z k) (fun k => g s k - avg g k)) := by
            apply Finset.sum_congr rfl
            intro s _
            exact hexp s
    _ = (∑ s, dot (avg z) (avg g))
          + (∑ s, dot (avg z) (fun k => g s k - avg g k))
          + (∑ s, dot (fun k => z s k - avg z k) (avg g))
          + (∑ s, dot (fun k => z s k - avg z k) (fun k => g s k - avg g k)) := by
            simp only [Finset.sum_add_distrib]
            ring_nf
    _ = (Fintype.card ι : ℝ) * dot (avg z) (avg g)
          + ∑ s, dot (fun k => z s k - avg z k)
                      (fun k => g s k - avg g k) := by
            rw [Finset.sum_const, nsmul_eq_mul, hcross1, hcross2]
            simp [Finset.card_univ]

/-- 两样本均值—中心化 witness 所需的点积恒等式。 -/
lemma dot_vMean_vMean (x1 x2 y1 y2 : ℝ) :
    dot (vMean x1 x2) (vMean y1 y2) = x1 * y1 + x2 * y2 := by
  unfold dot vMean
  rw [Fin.sum_univ_two]
  norm_num

/-- **raw cos 高但 centered 内容为零的显式 witness**：
两样本学生恒为 `(M,0)`（样本间无差异、centered 内容为 0），教师为
`(M,±a)`（centered 内容 `±a` 非零）。两样本 raw cos 都等于
`M / √(M²+a²)`，M≫a 时接近 1；但学生的 centered 向量恒为 0。
故 raw cos / RTA 高 cos 不能作为样本特异语义证据。 -/
theorem raw_cos_constant_student_witness {M a : ℝ} (hM : 0 < M) (ha : 0 < a) :
    let z : Fin 2 → Fin 2 → ℝ := fun _ => vMean M 0
    let g : Fin 2 → Fin 2 → ℝ := fun s => if s = 0 then vMean M a else vMean M (-a)
    rawCos (z 0) (g 0) = M / Real.sqrt (M ^ 2 + a ^ 2) ∧
    rawCos (z 1) (g 1) = M / Real.sqrt (M ^ 2 + a ^ 2) ∧
    (fun k => z 0 k - avg z k) = fun _ => 0 := by
  intro z g
  have hdotz : dot (vMean M 0) (vMean M 0) = M ^ 2 := by
    rw [dot_vMean_vMean]
    ring
  have hdotg : dot (vMean M a) (vMean M a) = M ^ 2 + a ^ 2 := by
    rw [dot_vMean_vMean]
    ring
  have hdotgneg : dot (vMean M (-a)) (vMean M (-a)) = M ^ 2 + a ^ 2 := by
    rw [dot_vMean_vMean]
    ring
  have hdotzg : dot (vMean M 0) (vMean M a) = M ^ 2 := by
    rw [dot_vMean_vMean]
    ring
  have hdotzgneg : dot (vMean M 0) (vMean M (-a)) = M ^ 2 := by
    rw [dot_vMean_vMean]
    ring
  have hsqrtM : Real.sqrt (M ^ 2) = M := Real.sqrt_sq (le_of_lt hM)
  have hcos : ∀ (y : Fin 2 → ℝ), dot (vMean M 0) y = M ^ 2 →
      dot y y = M ^ 2 + a ^ 2 →
      rawCos (vMean M 0) y = M / Real.sqrt (M ^ 2 + a ^ 2) := by
    intro y hdy hdd
    unfold rawCos
    rw [hdy, hdotz, hdd, hsqrtM]
    field_simp [ne_of_gt hM]
  have h1 : rawCos (z 0) (g 0) = M / Real.sqrt (M ^ 2 + a ^ 2) := by
    change rawCos (vMean M 0) (vMean M a) = _
    exact hcos (vMean M a) hdotzg hdotg
  have h2 : rawCos (z 1) (g 1) = M / Real.sqrt (M ^ 2 + a ^ 2) := by
    change rawCos (vMean M 0) (vMean M (-a)) = _
    exact hcos (vMean M (-a)) hdotzgneg hdotgneg
  have havg : avg z = vMean M 0 := by
    funext k
    unfold avg z
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have h3 : (fun k => z 0 k - avg z k) = fun _ => 0 := by
    funext k
    rw [havg]
    simp [z]
  exact ⟨h1, h2, h3⟩

/-! ## 21. SAP 单查询池化的可辨识性边界（`math/dev.md §2.2.229`） -/

/-- **线性 head 与池化可交换**：`W(Σ_j a_j x_j) = Σ_j a_j (W x_j)`。
因此 `head` 在池化后施加线性映射，等价于在池化前施加共享 value projection；
“无 value projection”不是 SAP 的限制，限制在单查询/单头注意力权重与缺少
非线性（MLP/LayerNorm）。 -/
theorem head_convexPool_eq_weighted_head {ι : Type*} [Fintype ι] {d D : ℕ}
    (W : Matrix (Fin d) (Fin D) ℝ) (w : ι → ℝ) (xs : ι → Fin D → ℝ) :
    Matrix.mulVec W (convexPool w xs) =
      fun k => ∑ i, w i * Matrix.mulVec W (xs i) k := by
  funext k
  simp only [convexPool, Matrix.mulVec, dotProduct, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- **SAP 输出秩上界**：`m = P W`（P 为 S×D 池化特征，W 为 D×d 线性 head）
的样本矩阵秩不超过池化特征矩阵 P 的秩。教师目标的 centered 样本秩若更高，
任何线性 head 都不能精确匹配。 -/
theorem sap_output_rank_le_pool_rank {S D d : ℕ}
    (P : Matrix (Fin S) (Fin D) ℝ) (W : Matrix (Fin D) (Fin d) ℝ) :
    (P * W).rank ≤ P.rank := Matrix.rank_mul_le_left P W

/-- **SAP 输出秩也不超过 head 秩**（另一侧上界）。 -/
theorem sap_output_rank_le_head_rank {S D d : ℕ}
    (P : Matrix (Fin S) (Fin D) ℝ) (W : Matrix (Fin D) (Fin d) ℝ) :
    (P * W).rank ≤ W.rank := Matrix.rank_mul_le_right P W

/-- **秩亏池化不能匹配高秩目标（2×2 显式 witness）**：
池化特征 P 的两行相同（秩 1）时，`P * W` 的两行必相同，不能等于单位阵
（秩 2）。这是 SAP 输出秩上界的直接见证。 -/
theorem rank_one_pool_cannot_match_rank_two_target :
    ¬ ∃ W : Matrix (Fin 2) (Fin 2) ℝ,
      (Matrix.of ![![1, 0], ![1, 0]] : Matrix (Fin 2) (Fin 2) ℝ) * W =
        Matrix.of ![![1, 0], ![0, 1]] := by
  rintro ⟨W, h⟩
  have h00 := congrFun (congrFun h 0) 0
  have h10 := congrFun (congrFun h 1) 0
  simp [Matrix.mul_apply, Fin.sum_univ_two] at h00 h10
  rw [h00] at h10
  norm_num at h10

/-- **仿射 head 不能匹配二次教师目标（标量 witness）**：
在 p=0,1,2 上，教师目标 `g(p)=p²`（0,1,4）不在任何仿射函数 `w p + b` 的
像中。对应教师 pooler 的 MLP/LayerNorm 非线性边界。 -/
theorem linear_head_cannot_match_quadratic_target :
    ¬ ∃ w b : ℝ, ∀ p : Fin 3, w * (p.val : ℝ) + b = (p.val : ℝ) ^ 2 := by
  rintro ⟨w, b, h⟩
  have h0 := h 0
  have h1 := h 1
  have h2 := h 2
  norm_num at h0 h1 h2
  nlinarith

/-- **单查询只能通过 token 张成空间识别**：若两个 query 在所有 token 上的
内积相同，则 softmax 注意力权重完全相同；query 在 token 张成空间正交补中的
分量不可辨识。 -/
theorem sap_attention_identifies_query_only_on_token_span {n D : ℕ}
    (q q' : Fin D → ℝ) (xs : Fin n → Fin D → ℝ)
    (h : ∀ j, dot q (xs j) = dot q' (xs j)) :
    (∀ j, softmaxAttnWeight (fun j => dot q (xs j) / Real.sqrt (D : ℝ)) j =
          softmaxAttnWeight (fun j => dot q' (xs j) / Real.sqrt (D : ℝ)) j) := by
  intro j
  unfold softmaxAttnWeight
  simp [h]

/-- **query 与 token 张成空间正交时注意力退化为均匀**：此时 SAP 只是 token
等权均值 + 线性 head，完全失去注意力选择能力。 -/
theorem sap_attention_uniform_if_query_orthogonal {n D : ℕ} (_hn : 0 < n)
    (q : Fin D → ℝ) (xs : Fin n → Fin D → ℝ)
    (h : ∀ j, dot q (xs j) = 0) :
    ∀ j, softmaxAttnWeight (fun j => dot q (xs j) / Real.sqrt (D : ℝ)) j = 1 / (n : ℝ) := by
  intro j
  have hzero : (fun j => dot q (xs j) / Real.sqrt (D : ℝ)) = fun _ => 0 := by
    funext j
    rw [h j]
    simp
  unfold softmaxAttnWeight
  rw [hzero]
  simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

/-! ## 22. 语义通道的梯度稀释与污染（`math/dev.md §2.2.230`）

模型 `z_i = m + r_i`（m 语义均值通道，r_i 零和残差）下：
- 均值损失 L_pool(m) 的梯度 g 直接作用于 m（独立 token 不被 1/n 稀释）；
  若旧均值 m=(1/n)Σu_i，则每个 token 只分到 g/n（向量版 `mean_pool_grad_vector_split`）；
- 每 token 损失 L_tok=(1/n)Σℓ_i(z_i) 对 m 的贡献是逐 token 梯度的平均
  `ē = (1/n)Σe_i`（`token_loss_common_and_residual_grads`）；
- 若 L_tok 对共同平移不变，则 `ē=0`（`token_mean_grad_zero_of_shift_invariant`），
  否则 per-token 损失会向语义通道注入共同模梯度 `ē`，可与 L_pool 的 g 竞争/主导。

因此“语义通道获得非稀释且不被污染梯度”的条件是：
1. m 有独立参数路径（不是共享 token 的均值），避免 1/n 稀释；
2. per-token 损失对共同平移不变，或在 per-token 路径对 m 做 stop-grad，
   使 `ē` 不进入 m。

边界：只给梯度向量的有限代数分解；不证明真实 autograd/Adam/全局裁剪、
优化收敛、梯度范数大小或实验收益。
-/

/-- 每 token 梯度的共同模分量 `ē = (1/n)Σ_i e_i`。 -/
def tokenMeanGrad {n d : ℕ} (e : Fin n → Fin d → ℝ) : Fin d → ℝ :=
  fun k => (∑ i : Fin n, e i k) / (n : ℝ)

/-- **旧均值通道的向量版 `1/n` 稀释**：均值损失梯度 `g` 分到每个 token 是
`g/n`，n 个 token 求和才回到 `g`。 -/
theorem mean_pool_grad_vector_split {n d : ℕ} (hn : (0 : ℝ) < n) (g : Fin d → ℝ) :
    (fun k => ∑ _i : Fin n, (1 / (n : ℝ)) * g k) = g := by
  funext k
  simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp [ne_of_gt hn]

/-- **每 token 损失对均值通道/残差通道的梯度分解**：
`(1/n)Σ_i e_i = ē`（共同模分量），`Σ_i (1/n)(e_i − ē) = 0`（零和残差分量）。 -/
theorem token_loss_common_and_residual_grads {n d : ℕ} (hn : (0 : ℝ) < n)
    (e : Fin n → Fin d → ℝ) :
    (fun k => ∑ i : Fin n, (1 / (n : ℝ)) * e i k) = tokenMeanGrad e ∧
    (fun k => ∑ i : Fin n, (1 / (n : ℝ)) * (e i k - tokenMeanGrad e k)) = 0 := by
  constructor
  · funext k
    unfold tokenMeanGrad
    rw [← Finset.mul_sum]
    ring_nf
  · funext k
    have hnR : (n : ℝ) ≠ 0 := ne_of_gt hn
    have hsum : (∑ i : Fin n, (e i k - tokenMeanGrad e k))
        = (∑ i, e i k) - (n : ℝ) * tokenMeanGrad e k := by
      rw [Finset.sum_sub_distrib]
      simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    have hmean : tokenMeanGrad e k = (∑ i, e i k) / (n : ℝ) := rfl
    have hcancel : (∑ i, e i k) - (n : ℝ) * ((∑ i, e i k) / (n : ℝ)) = 0 := by
      field_simp [hnR]
      ring
    rw [← Finset.mul_sum, hsum, hmean, hcancel]
    simp

/-- **共同平移不变的 per-token 损失，其共同模梯度为零**：若聚合损失满足
`∀ c, Σ_i ⟨e_i, c⟩ = 0`（沿共同平移方向的方向导数为 0），则 `Σ_i e_i = 0`。 -/
theorem common_grad_zero_of_shift_invariant {n d : ℕ} (e : Fin n → Fin d → ℝ)
    (h : ∀ c : Fin d → ℝ, (∑ i : Fin n, dot (e i) c) = 0) :
    (fun k => ∑ i : Fin n, e i k) = 0 := by
  funext k
  have hk := h (Pi.single k (1 : ℝ))
  have hdot : ∀ i : Fin n, dot (e i) (Pi.single k (1 : ℝ)) = e i k := by
    intro i
    unfold dot
    rw [Finset.sum_eq_single k]
    · simp
    · intro b _ hb
      simp [hb]
    · intro hk'
      simp at hk'
  simpa [hdot] using hk

/-- 推论：共同平移不变 ⇒ 语义均值通道的 per-token 共同模梯度 `ē = 0`。 -/
theorem token_mean_grad_zero_of_shift_invariant {n d : ℕ} (_hn : (0 : ℝ) < n)
    (e : Fin n → Fin d → ℝ)
    (h : ∀ c : Fin d → ℝ, (∑ i : Fin n, dot (e i) c) = 0) :
    tokenMeanGrad e = 0 := by
  have hsum := common_grad_zero_of_shift_invariant e h
  funext k
  unfold tokenMeanGrad
  rw [congrFun hsum k]
  simp

/-! ## 23. C679/C680 后的数学补充（`math/dev.md §2.2.231`）

- 两 seed 效应分解：单 seed 观测 `τ1 = τ̄ - δ` 混入 seed×treatment 交互 δ；
- 残差化 `residualChannel` 是幂等投影（`P²=P`，常向量映到 0），不是可逆变换。

边界：只给有限代数恒等式；不估计方差/显著性，不证明下游 LN/attention/VQ 轨迹。
-/

/-- **两 seed 效应分解**：`τ1 = τ̄ - δ`，`τ2 = τ̄ + δ`，其中
`τ̄=(τ1+τ2)/2`、`δ=(τ2-τ1)/2`。单 seed 效应不能与 seed×treatment 交互分离。 -/
theorem two_seed_effect_decomp (b1 b2 t1 t2 : ℝ) :
    let τ1 := t1 - b1
    let τ2 := t2 - b2
    let τbar := (τ1 + τ2) / 2
    let δ := (τ2 - τ1) / 2
    τ1 = τbar - δ ∧ τ2 = τbar + δ := by
  intro τ1 τ2 τbar δ
  constructor <;> ring

/-- **残差化是幂等投影**：`residualChannel (residualChannel xs) = residualChannel xs`
（残差均值为零，再次去均值不再改变）。 -/
theorem residualChannel_idempotent {n d : ℕ} (hn : (0 : ℝ) < n)
    (xs : Fin n → Fin d → ℝ) :
    residualChannel (residualChannel xs) = residualChannel xs := by
  funext i k
  unfold residualChannel zShift
  have hmean : tokenMean (fun i => fun k => xs i k - tokenMean xs k) k = 0 := by
    have h := congrFun (residualChannel_tokenMean_zero hn xs) k
    unfold residualChannel zShift at h
    exact h
  rw [hmean, sub_zero]

/-! ## 24. C679/C680 step-level 重分析：延迟相变与短 gate 右删失（`math/dev.md §2.2.232`）

边界：只给阶跃相变 + 固定预算端点的有限代数模型；不估计真实相变时间分布、
不证明 policy 增益或泛化；C679/C680 的 coverage 仍是地板噪声。
-/

/-- 阶跃相变在固定预算 `B` 的观测效应：`T ≤ B` 时看到 `Δ`，否则看到 `0`。 -/
noncomputable def censoredEffect (Δ T B : ℝ) : ℝ :=
  if T ≤ B then Δ else 0

/-- **两 seed 右删失分解**：一个 seed 已过相变（`T1 ≤ B`）、另一个未过
（`B < T2`）时，观测平均效应只有 `Δ/2`，seed×treatment 交互为 `-Δ/2`；
固定短 gate 会低估真实 post-transition 效应并放大 seed 离散。 -/
theorem two_seed_censored_transition (Δ T1 T2 B : ℝ)
    (h1 : T1 ≤ B) (h2 : B < T2) :
    censoredEffect Δ T1 B = Δ ∧
    censoredEffect Δ T2 B = 0 ∧
    (censoredEffect Δ T1 B + censoredEffect Δ T2 B) / 2 = Δ / 2 ∧
    (censoredEffect Δ T2 B - censoredEffect Δ T1 B) / 2 = -Δ / 2 := by
  have h2' : ¬ T2 ≤ B := not_le.mpr h2
  unfold censoredEffect
  rw [if_pos h1, if_neg h2']
  refine ⟨rfl, rfl, ?_, ?_⟩ <;> ring

/-- 阶跃相变在固定预算 `B`、末端窗口 `W` 内的平均观测效应：相变早于窗口
起点 `B-W` 时看到完整 `Δ`；落在窗口内只看到按 `(B-T)/W` 缩放的部分；
晚于预算 `B` 时看到 `0`。 -/
noncomputable def windowDrop (Δ T B W : ℝ) : ℝ :=
  if T ≤ B - W then Δ else if T ≤ B then Δ * (B - T) / W else 0

/-- 相变早于窗口起点：窗口平均看到完整效应。 -/
theorem windowDrop_full (Δ T B W : ℝ) (h : T ≤ B - W) :
    windowDrop Δ T B W = Δ := by
  unfold windowDrop
  rw [if_pos h]

/-- 相变晚于预算：窗口平均看不到效应。 -/
theorem windowDrop_zero (Δ T B W : ℝ) (hW : 0 < W) (h : B < T) :
    windowDrop Δ T B W = 0 := by
  have h1 : ¬ T ≤ B - W := by
    apply not_le.mpr
    linarith
  have h2 : ¬ T ≤ B := not_le.mpr h
  unfold windowDrop
  rw [if_neg h1, if_neg h2]

/-- 相变落在末端窗口内：窗口平均只看到按剩余时间比例缩放的部分效应。 -/
theorem windowDrop_partial (Δ T B W : ℝ) (hlo : B - W < T) (hhi : T ≤ B) :
    windowDrop Δ T B W = Δ * (B - T) / W := by
  have h1 : ¬ T ≤ B - W := not_le.mpr hlo
  unfold windowDrop
  rw [if_neg h1, if_pos hhi]

/-! ## 25. semantic-pool 输出端因果去共模（C746, `math/dev.md §2.2.243`）

C745 诊断：semantic pool 因子化 `z_i = m + r_i` 的均值通道 `m` 有内容
（`centered_pure ≈ .14`），但模态均值向量近正交且占能量 53–67%，raw 余弦被
共模稀释。C746 候选：只对 online semantic-pool 输出做因果 running-mean
`z'_i = z_i − μ`（target/anchor 保持 C696 行为，不随 online μ 偏移），RTA 仍
从 raw `m` 取梯度。本节只给有限代数性质：

1. 全局平移不改变 residual 通道与 token 间差；
2. 平移后的 token 集均值恰为 `m − c`；
3. 若中心化后残余均值能量占比 ≤ η²，则其能量占比 ≤ η²/(1+η²)
   （均值估计误差的直接读数）；
4. 不证明优化收敛、语义增益、decoder source 健康或 G1–G5 门。 -/

/-- `sqNorm` 非负。 -/
theorem sqNorm_nonneg {d : ℕ} (x : Fin d → ℝ) : 0 ≤ sqNorm x := by
  unfold sqNorm dot
  exact Finset.sum_nonneg (fun i _ => mul_self_nonneg (x i))

/-- 全局平移后的 token 集均值 = 原均值 − c。 -/
theorem tokenMean_sub_const {n d : ℕ} (hn : (0 : ℝ) < n)
    (xs : Fin n → Fin d → ℝ) (c : Fin d → ℝ) :
    tokenMean (fun i k => xs i k - c k) = fun k => tokenMean xs k - c k := by
  funext k
  unfold tokenMean
  rw [Finset.sum_sub_distrib]
  have hconst : (∑ _i : Fin n, c k) = (n : ℝ) * c k := by
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [hconst]
  have hnR : (n : ℝ) ≠ 0 := ne_of_gt hn
  field_simp [hnR]

/-- 全局平移不改变 residual 通道（逐 token 差/样本内几何不变）。 -/
theorem residualChannel_sub_const {n d : ℕ} (hn : (0 : ℝ) < n)
    (xs : Fin n → Fin d → ℝ) (c : Fin d → ℝ) :
    residualChannel (fun i k => xs i k - c k) = residualChannel xs := by
  funext i k
  unfold residualChannel zShift
  rw [congrFun (tokenMean_sub_const hn xs c) k]
  ring

/-- semantic-pool 因子化后做全局平移：token 集均值恰为 `m − c`。 -/
theorem factorized_tokenMean_sub_const {n d : ℕ} (hn : (0 : ℝ) < n)
    (m : Fin d → ℝ) (xs : Fin n → Fin d → ℝ) (c : Fin d → ℝ) :
    tokenMean (fun i k => factorizeWithSemantic m xs i k - c k)
      = fun k => m k - c k := by
  funext k
  have h := congrFun (tokenMean_sub_const hn (factorizeWithSemantic m xs) c) k
  rw [h, congrFun (factorized_mean_eq_semantic hn m xs) k]

/-- **均值能量占比上界**：若均值能量 `n‖mean‖²` 不超过中心化能量的 `η²` 倍，
则均值能量占总能量比例 ≤ `η²/(1+η²)`。对应 C745 的 mean energy fraction /
mean-dominance ratio 读数（`η` 为残余均值 RMS 与中心化 RMS 之比）。 -/
theorem mean_energy_share_le_of_centered_bound {n d : ℕ} (hn : (0 : ℝ) < n)
    (z : Fin n → Fin d → ℝ) {η : ℝ}
    (h : (n : ℝ) * sqNorm (tokenMean z)
        ≤ η ^ 2 * ∑ i, sqNorm (fun k => z i k - tokenMean z k)) :
    ((n : ℝ) * sqNorm (tokenMean z)) / (∑ i, sqNorm (z i))
      ≤ η ^ 2 / (1 + η ^ 2) := by
  have hcard : (0 : ℝ) < (Fintype.card (Fin n) : ℝ) := by simpa using hn
  have havg : avg z = tokenMean z := by
    funext k
    unfold avg tokenMean
    simp [Fintype.card_fin]
  have hdecomp := sumSq_center_decomp (ι := Fin n) hcard z (0 : Fin d → ℝ)
  have hT : (∑ i, sqNorm (z i))
      = (n : ℝ) * sqNorm (tokenMean z)
        + ∑ i, sqNorm (fun k => z i k - tokenMean z k) := by
    simpa [havg, Fintype.card_fin, Pi.zero_apply, sub_zero] using hdecomp
  set M : ℝ := (n : ℝ) * sqNorm (tokenMean z)
  set C : ℝ := ∑ i, sqNorm (fun k => z i k - tokenMean z k)
  have hM_nonneg : 0 ≤ M := mul_nonneg (le_of_lt hn) (sqNorm_nonneg _)
  have hC_nonneg : 0 ≤ C := Finset.sum_nonneg (fun i _ => sqNorm_nonneg _)
  have h1η : (0 : ℝ) < 1 + η ^ 2 := by nlinarith [sq_nonneg η]
  have hT_nonneg : 0 ≤ ∑ i, sqNorm (z i) := by rw [hT]; linarith
  by_cases hTzero : (∑ i, sqNorm (z i)) = 0
  · have hM0 : M = 0 := by
      rw [hTzero] at hT
      linarith [hM_nonneg, hC_nonneg]
    rw [hM0, hTzero]
    simpa using div_nonneg (sq_nonneg η) (le_of_lt h1η)
  · have hTpos : (0 : ℝ) < ∑ i, sqNorm (z i) :=
      lt_of_le_of_ne hT_nonneg (Ne.symm hTzero)
    rw [div_le_div_iff₀ hTpos h1η]
    rw [hT]
    nlinarith [h, hM_nonneg, hC_nonneg, sq_nonneg η]

end

end InstanceContentBinding
