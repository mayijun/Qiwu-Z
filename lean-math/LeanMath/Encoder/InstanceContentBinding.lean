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
   从初始 >log3 降到 log3 不需要正 margin/内容对齐）。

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

end

end InstanceContentBinding
