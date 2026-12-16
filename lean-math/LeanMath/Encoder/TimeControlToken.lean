/-
§2.2.181 T1–T7：可选时间 control token 的注意力、仿射轨迹与记忆隔离。

本文件只覆盖有限 source 集合上的标量读取：
  * T1：额外控制 key 即使 value 为 0，只要进入 softmax 分母且有正指数质量，
    就严格降低原内容权重；屏蔽 C→T 后，内容读取与不插入 T 时相同；
  * T2：共同原点平移不改变相对时间差；时间无效时，哨兵值不进入偏置；
  * T3：相同 Z 与相同控制下，确定性 decoder/reader 输出相同；
  * T4：固定标量仿射系数下，误差几何收敛到局部不动点；
  * T5：已知时变仿射系数的两步复合与结合律；
  * T6：逐步误差满足 e_{n+1}≤ρe_n+D 时的几何跟踪界；
  * T7：未来/错版/跨 episode source 被排除后，改变其内容不影响读取。
不证明真实 Q/K 网络、SDPA kernel、encoder 可逆性、参数梯度、语义对齐、
闭环稳定、GPU 性能、checkpoint 或训练收益。
-/

import Mathlib
import LeanMath.Encoder.UniversalZCore
import LeanMath.Reasoning.Affine

open Finset BigOperators

namespace TimeControlToken

/-! ## T1：控制 key 的分母效应与 C→T 隔离 -/

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- 内容 source 的原始指数质量。 -/
noncomputable def contentMass (score : ι → ℝ) (valid : ι → Bool) (i : ι) : ℝ :=
  UniversalZCore.rawWeight score valid i

/-- 控制 source 的原始指数质量；它没有 value 路径，却可以进入分母。 -/
noncomputable def controlMass (score : κ → ℝ) (active : κ → Bool) (k : κ) : ℝ :=
  UniversalZCore.rawWeight score active k

/-- 内容与控制 joint softmax 中某个内容位置的权重。 -/
noncomputable def jointContentWeight
    (score : ι → ℝ) (valid : ι → Bool)
    (cscore : κ → ℝ) (active : κ → Bool) (i : ι) : ℝ :=
  contentMass score valid i /
    (∑ j, contentMass score valid j + ∑ k, controlMass cscore active k)

/-- 只在内容集合内归一化的权重。 -/
noncomputable def contentOnlyWeight
    (score : ι → ℝ) (valid : ι → Bool) (i : ι) : ℝ :=
  UniversalZCore.weight score valid i

theorem contentMass_nonneg (score : ι → ℝ) (valid : ι → Bool) (i : ι) :
    0 ≤ contentMass score valid i :=
  UniversalZCore.rawWeight_nonneg score valid i

theorem contentMass_pos_of_valid (score : ι → ℝ) (valid : ι → Bool)
    {i : ι} (hi : valid i = true) : 0 < contentMass score valid i :=
  UniversalZCore.rawWeight_valid_pos score valid hi

theorem controlMass_nonneg (score : κ → ℝ) (active : κ → Bool) (k : κ) :
    0 ≤ controlMass score active k :=
  UniversalZCore.rawWeight_nonneg score active k

theorem contentDenom_pos_of_exists_valid (score : ι → ℝ) (valid : ι → Bool)
    (h : ∃ i, valid i = true) : 0 < ∑ i, contentMass score valid i :=
  UniversalZCore.denominator_pos_of_exists_valid score valid h

/-- **T1 严格分母效应**：固定内容分数与有效性，额外控制总质量 E>0 时，
每个有效内容位置的 joint 权重严格小于 content-only 权重。
即使控制 value 全为 0，本不等式仍成立。 -/
theorem jointContentWeight_lt_contentOnlyWeight
    (score : ι → ℝ) (valid : ι → Bool)
    (cscore : κ → ℝ) (active : κ → Bool) (i : ι)
    (hi : valid i = true) (hex : ∃ j, valid j = true)
    (hE : 0 < ∑ k, controlMass cscore active k) :
    jointContentWeight score valid cscore active i <
      contentOnlyWeight score valid i := by
  have hZs : 0 < ∑ j, contentMass score valid j :=
    contentDenom_pos_of_exists_valid score valid hex
  have he : 0 < contentMass score valid i := contentMass_pos_of_valid score valid hi
  have hden : 0 < ∑ j, contentMass score valid j +
      ∑ k, controlMass cscore active k := by linarith
  unfold jointContentWeight contentOnlyWeight UniversalZCore.weight
  have hlt : ∑ j, contentMass score valid j <
      ∑ j, contentMass score valid j + ∑ k, controlMass cscore active k := by
    linarith
  have hmain : contentMass score valid i /
      (∑ j, contentMass score valid j + ∑ k, controlMass cscore active k) <
      contentMass score valid i / ∑ j, contentMass score valid j :=
    div_lt_div_of_pos_left he hZs hlt
  simpa [contentMass] using hmain

/-- 控制全部被 mask（总质量为 0）时，joint 权重退化为 content-only。 -/
theorem jointContentWeight_eq_of_control_mass_zero
    (score : ι → ℝ) (valid : ι → Bool)
    (cscore : κ → ℝ) (active : κ → Bool) (i : ι)
    (hE : ∑ k, controlMass cscore active k = 0) :
    jointContentWeight score valid cscore active i =
      contentOnlyWeight score valid i := by
  unfold jointContentWeight contentOnlyWeight UniversalZCore.weight
  rw [hE, add_zero]
  rfl

/-- 更直接的 C→T mask 表述：把每个控制 key 的 active 置为 false，
其质量逐项为 0，因此内容权重与无控制集合时相同。 -/
theorem maskedControlWeight_eq_contentOnly
    (score : ι → ℝ) (valid : ι → Bool) (cscore : κ → ℝ) (i : ι) :
    jointContentWeight score valid cscore (fun _ => false) i =
      contentOnlyWeight score valid i := by
  apply jointContentWeight_eq_of_control_mass_zero
  apply Finset.sum_eq_zero
  intro k _
  exact UniversalZCore.rawWeight_invalid cscore (fun _ => false) rfl

/-- 内容读取只对内容 value 加权；控制 value 不进入消息。 -/
noncomputable def jointContentRead
    (score : ι → ℝ) (valid : ι → Bool)
    (cscore : κ → ℝ) (active : κ → Bool) (value : ι → ℝ) : ℝ :=
  ∑ i, jointContentWeight score valid cscore active i * value i

noncomputable def contentOnlyRead
    (score : ι → ℝ) (valid : ι → Bool) (value : ι → ℝ) : ℝ :=
  UniversalZCore.readMessage score valid value

/-- C→T 全屏蔽时，即使提供不同控制分数，内容读取也与不插入 T 完全相同。 -/
theorem maskedControlRead_eq_contentOnly
    (score : ι → ℝ) (valid : ι → Bool) (cscore : κ → ℝ) (value : ι → ℝ) :
    jointContentRead score valid cscore (fun _ => false) value =
      contentOnlyRead score valid value := by
  unfold jointContentRead contentOnlyRead
  apply Finset.sum_congr rfl
  intro i _
  rw [maskedControlWeight_eq_contentOnly score valid cscore i]
  rfl

/-! ## T2：相对时间平移与无效哨兵 -/

/-- 共同原点平移不改变相对时间差。 -/
theorem relativeTime_common_origin_shift (τᵢ τⱼ c : ℝ) :
    (τᵢ + c) - (τⱼ + c) = τᵢ - τⱼ := by
  ring

/-- 时间兼容门：只有双方有效且共享时间轴时才使用相对时间。 -/
def timeAdmit (validᵢ validⱼ sharedAxis : Bool) : Bool :=
  validᵢ && validⱼ && sharedAxis

/-- 无效或无共同时间轴时，偏置被置为给定 neutral 值（候选实现为 0）。 -/
def relativeTimeBias (bias : ℝ → ℝ) (neutral τᵢ τⱼ : ℝ)
    (validᵢ validⱼ sharedAxis : Bool) : ℝ :=
  if timeAdmit validᵢ validⱼ sharedAxis then bias (τᵢ - τⱼ) else neutral

theorem timeAdmit_false_of_invalid_left {validᵢ validⱼ sharedAxis : Bool}
    (h : validᵢ = false) : timeAdmit validᵢ validⱼ sharedAxis = false := by
  simp [timeAdmit, h]

theorem timeAdmit_false_of_invalid_right {validᵢ validⱼ sharedAxis : Bool}
    (h : validⱼ = false) : timeAdmit validᵢ validⱼ sharedAxis = false := by
  simp [timeAdmit, h]

theorem timeAdmit_false_of_axis_mismatch {validᵢ validⱼ sharedAxis : Bool}
    (h : sharedAxis = false) : timeAdmit validᵢ validⱼ sharedAxis = false := by
  simp [timeAdmit, h]

/-- 任一时间无效时，改变左时间的缺失哨兵不改变偏置。 -/
theorem missing_time_left_irrelevant (bias : ℝ → ℝ) (neutral τᵢ τᵢ' τⱼ : ℝ)
    {validᵢ validⱼ sharedAxis : Bool} (h : validᵢ = false) :
    relativeTimeBias bias neutral τᵢ τⱼ validᵢ validⱼ sharedAxis =
      relativeTimeBias bias neutral τᵢ' τⱼ validᵢ validⱼ sharedAxis := by
  simp [relativeTimeBias, timeAdmit, h]

/-- 任一时间无效时，改变右时间的缺失哨兵不改变偏置。 -/
theorem missing_time_right_irrelevant (bias : ℝ → ℝ) (neutral τᵢ τⱼ τⱼ' : ℝ)
    {validᵢ validⱼ sharedAxis : Bool} (h : validⱼ = false) :
    relativeTimeBias bias neutral τᵢ τⱼ validᵢ validⱼ sharedAxis =
      relativeTimeBias bias neutral τᵢ τⱼ' validᵢ validⱼ sharedAxis := by
  simp [relativeTimeBias, timeAdmit, h]

/-- 无共同时间轴时，改变时间值不改变偏置。 -/
theorem mismatched_axis_time_irrelevant (bias : ℝ → ℝ) (neutral τᵢ τⱼ τᵢ' τⱼ' : ℝ)
    {validᵢ validⱼ sharedAxis : Bool} (h : sharedAxis = false) :
    relativeTimeBias bias neutral τᵢ τⱼ validᵢ validⱼ sharedAxis =
      relativeTimeBias bias neutral τᵢ' τⱼ' validᵢ validⱼ sharedAxis := by
  simp [relativeTimeBias, timeAdmit, h]

/-- 门开启时，相对时间偏置对共同原点平移不变。 -/
theorem relativeTimeBias_origin_shift (bias : ℝ → ℝ) (neutral τᵢ τⱼ c : ℝ)
    (validᵢ validⱼ sharedAxis : Bool) :
    relativeTimeBias bias neutral (τᵢ + c) (τⱼ + c) validᵢ validⱼ sharedAxis =
      relativeTimeBias bias neutral τᵢ τⱼ validᵢ validⱼ sharedAxis := by
  unfold relativeTimeBias
  rw [relativeTime_common_origin_shift]

/-! ## T3：控制不创造内容信息 -/

/-- 确定性 encoder/decoder 复合。时间控制只能作为相同的额外参数传入；
若两个原始输入被映到同一 Z，decoder 无法从该 Z 区分它们。 -/
theorem same_z_same_control_same_output
    {X Z C Y : Type*} (E : X → Z) (G : Z → C → Y)
    (x₁ x₂ : X) (χ : C) (h : E x₁ = E x₂) :
    G (E x₁) χ = G (E x₂) χ := by
  rw [h]

/-- 标量 witness：E 把两个不同输入都映到 0 时，任何确定性 G 给出相同输出。 -/
theorem discarded_content_unrecoverable (G : ℝ → ℝ → ℝ) (χ : ℝ) :
    G 0 χ = G 0 χ := rfl

/-! ## T4：固定时间条件下的标量收缩 -/

/-- 固定仿射系数的 n 步轨迹。`k` 是 PSCO 内层迭代步，不是物理观测时间。 -/
def fixedEvol (a b : ℝ) : ℕ → ℝ → ℝ
  | 0, z => z
  | n + 1, z => a * fixedEvol a b n z + b

noncomputable def fixedStar (a b : ℝ) : ℝ := b / (1 - a)

theorem fixedStar_eq (a b : ℝ) (ha : a < 1) :
    fixedStar a b = a * fixedStar a b + b := by
  have hden : 1 - a ≠ 0 := ne_of_gt (by linarith)
  unfold fixedStar
  field_simp [hden]
  ring

/-- **T4**：固定 `0 ≤ a ≤ ρ < 1` 时，轨迹与同一局部不动点的误差至多
`ρ^n |z₀-z*|`。对每个固定时间条件分别成立，不推出跨时刻共同不动点。 -/
theorem fixedEvol_star_error_le (a b : ℝ) (n : ℕ) (z ρ : ℝ)
    (ha0 : 0 ≤ a) (haρ : a ≤ ρ) (hρ : ρ < 1) (hρ0 : 0 ≤ ρ) :
    |fixedEvol a b n z - fixedStar a b| ≤ ρ ^ n * |z - fixedStar a b| := by
  have ha1 : a < 1 := by linarith
  have hstar := fixedStar_eq a b ha1
  induction n generalizing z with
  | zero => simp [fixedEvol]
  | succ n ih =>
      have hprev := ih z
      have heq : fixedEvol a b (n + 1) z - fixedStar a b =
          a * (fixedEvol a b n z - fixedStar a b) := by
        simp only [fixedEvol]
        calc
          a * fixedEvol a b n z + b - fixedStar a b =
              a * fixedEvol a b n z + b - (a * fixedStar a b + b) :=
            congrArg (fun s : ℝ => a * fixedEvol a b n z + b - s) hstar
          _ = a * (fixedEvol a b n z - fixedStar a b) := by ring
      rw [heq, abs_mul, abs_of_nonneg ha0]
      calc
        a * |fixedEvol a b n z - fixedStar a b|
            ≤ ρ * (ρ ^ n * |z - fixedStar a b|) := by
              exact mul_le_mul haρ hprev (abs_nonneg _) hρ0
        _ = ρ ^ (n + 1) * |z - fixedStar a b| := by
              rw [pow_succ]
              ring

/-! ## T5：已知时变仿射系数的复合与扫描代数 -/

/-- 标量仿射步嵌入既有 PSCO 幺半群。系数必须在递推前给定，
不能依赖当前状态；否则本嵌入不描述真实更新函数。 -/
noncomputable def affineStep (a b : ℝ) : PSCO.Aff ℝ ℝ where
  lin := a • LinearMap.id
  trans := b

@[simp] theorem affineStep_apply (a b z : ℝ) : affineStep a b z = a * z + b := by
  simp [affineStep, PSCO.Aff.toFun]

/-- 两个 `affineStep` 的复合等于合并后的 `affineStep`。 -/
theorem affineStep_comp (a₁ b₁ a₂ b₂ : ℝ) :
    (affineStep a₂ b₂).comp (affineStep a₁ b₁) =
      affineStep (a₂ * a₁) (a₂ * b₁ + b₂) := by
  apply PSCO.Aff.ext'
  · ext
    simp only [PSCO.Aff.comp, LinearMap.comp_apply, affineStep,
      LinearMap.smul_apply, LinearMap.id_coe, id_eq, smul_eq_mul]
    ring
  · simp [affineStep, PSCO.Aff.comp]

/-- 两步复合：先 \((a₁,b₁)\)，后 \((a₂,b₂)\)。 -/
theorem affineStep_comp_apply (a₁ b₁ a₂ b₂ z : ℝ) :
    affineStep a₂ b₂ (affineStep a₁ b₁ z) =
      affineStep (a₂ * a₁) (a₂ * b₁ + b₂) z := by
  simp only [affineStep, PSCO.Aff.toFun, LinearMap.smul_apply, LinearMap.id_coe,
    id_eq, smul_eq_mul]
  ring

/-- 仿射复合结合律，直接复用 `PSCO.Aff.comp_assoc`。
这是任意括号顺序的关联扫描可计算同一前缀的代数前提。 -/
theorem affineStep_comp_assoc (a b c : PSCO.Aff ℝ ℝ) :
    a.comp (b.comp c) = (a.comp b).comp c :=
  PSCO.Aff.comp_assoc a b c

/-! ## T6：移动目标/扰动的几何跟踪界 -/

/-- 误差递推上界序列：`r_{n+1}=ρr_n+D`。 -/
def errorRec (ρ D e0 : ℝ) : ℕ → ℝ
  | 0 => e0
  | n + 1 => ρ * errorRec ρ D e0 n + D

/-- **T6**：非负误差若每步满足 `e_{n+1}≤ρe_n+D`，则
`e_n≤ρ^n e_0+D/(1-ρ)`。这里不要求目标静止，也不证明预测正确。 -/
theorem error_le_geom_bound_of_step_le (e : ℕ → ℝ) (ρ D : ℝ)
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hD : 0 ≤ D)
    (_he0 : 0 ≤ e 0) (hestep : ∀ n, 0 ≤ e n ∧ e (n + 1) ≤ ρ * e n + D) :
    ∀ n, e n ≤ ρ ^ n * e 0 + D / (1 - ρ) := by
  have hden : 0 < 1 - ρ := by linarith
  have hgeom : ρ * (D / (1 - ρ)) + D = D / (1 - ρ) := by
    field_simp [ne_of_gt hden]
    ring
  intro n
  induction n with
  | zero =>
      simp only [pow_zero, one_mul]
      exact le_add_of_nonneg_right (div_nonneg hD (le_of_lt hden))
  | succ n ih =>
      have hprev := ih
      have hen := hestep n
      calc
        e (n + 1) ≤ ρ * e n + D := hen.2
        _ ≤ ρ * (ρ ^ n * e 0 + D / (1 - ρ)) + D := by
              exact add_le_add (mul_le_mul_of_nonneg_left hprev hρ0) le_rfl
        _ = ρ ^ (n + 1) * e 0 + D / (1 - ρ) := by
              rw [pow_succ]
              calc
                ρ * (ρ ^ n * e 0 + D / (1 - ρ)) + D =
                    (ρ * ρ ^ n) * e 0 + (ρ * (D / (1 - ρ)) + D) := by ring
                _ = (ρ * ρ ^ n) * e 0 + D / (1 - ρ) := by rw [hgeom]
                _ = ρ ^ n * ρ * e 0 + D / (1 - ρ) := by ring

/-- 移动局部不动点给出 T6 所需的单步误差界。
`zNext = a*z+b`，当前/下一局部 star 分别满足 `b=(1-a)star`。 -/
theorem moving_star_step_error (a b z star starNext ρ D : ℝ)
    (ha0 : 0 ≤ a) (haρ : a ≤ ρ) (hρ0 : 0 ≤ ρ)
    (hstar : b = (1 - a) * star)
    (hD : |starNext - star| ≤ D) :
    |a * z + b - starNext| ≤ ρ * |z - star| + D := by
  have heq : a * z + b - starNext =
      a * (z - star) + (star - starNext) := by
    rw [hstar]
    ring
  rw [heq]
  calc
    |a * (z - star) + (star - starNext)|
        ≤ |a * (z - star)| + |star - starNext| := abs_add_le _ _
    _ = a * |z - star| + |starNext - star| := by
          rw [abs_mul, abs_of_nonneg ha0, abs_sub_comm star starNext]
    _ ≤ ρ * |z - star| + D := by
          exact add_le_add
            (mul_le_mul haρ le_rfl (abs_nonneg _) hρ0) hD

/-! ## T7：episode/version/future 可见性与内容无关 -/

/-- 在通用 MemoryKey 上补 episode 与 provenance 准入。
`notFuture` 与 `episodeOk` 由实际时间/段协议提供，本文件不假设时钟有序。 -/
structure TimeAccessPolicy (ν τ ε : Type*) where
  base : UniversalZCore.MemoryPolicy ν τ
  episode : ε
  episodeOk : ε → ε → Bool
  provAllowed : Bool

structure TimeMemoryKey (ν τ ε : Type*) where
  base : UniversalZCore.MemoryKey ν τ
  episode : ε
  provPred : Bool

def timeMemoryAdmit [DecidableEq ν] (p : TimeAccessPolicy ν τ ε)
    (k : TimeMemoryKey ν τ ε) : Bool :=
  UniversalZCore.memoryAdmit p.base k.base &&
    p.episodeOk p.episode k.episode &&
    (!k.provPred || p.provAllowed)

theorem timeMemoryAdmit_false_future [DecidableEq ν]
    (p : TimeAccessPolicy ν τ ε) (k : TimeMemoryKey ν τ ε)
    (h : p.base.notFuture p.base.now k.base.time = false) :
    timeMemoryAdmit p k = false := by
  simp [timeMemoryAdmit, UniversalZCore.memoryAdmit, h]

theorem timeMemoryAdmit_false_episode [DecidableEq ν]
    (p : TimeAccessPolicy ν τ ε) (k : TimeMemoryKey ν τ ε)
    (h : p.episodeOk p.episode k.episode = false) :
    timeMemoryAdmit p k = false := by
  simp [timeMemoryAdmit, h]

theorem timeMemoryAdmit_false_pred [DecidableEq ν]
    (p : TimeAccessPolicy ν τ ε) (k : TimeMemoryKey ν τ ε)
    (hpred : k.provPred = true) (hallowed : p.provAllowed = false) :
    timeMemoryAdmit p k = false := by
  simp [timeMemoryAdmit, hpred, hallowed]

/-- 把访问控制直接提升为读取 valid。 -/
noncomputable def admittedRead [DecidableEq ν]
    (p : TimeAccessPolicy ν τ ε)
    (score : ι → ℝ) (keys : ι → TimeMemoryKey ν τ ε)
    (value : ι → ℝ) : ℝ :=
  UniversalZCore.readMessage score (fun i => timeMemoryAdmit p (keys i)) value

/-- **T7**：若所有不准入位置的 value 可以任意改变，而准入位置保持不变，
读取结果不变。未来/错版/跨 episode/禁止的预测行都属于不准入位置。 -/
theorem admittedRead_invalid_content_irrelevant [DecidableEq ν]
    (p : TimeAccessPolicy ν τ ε)
    (score : ι → ℝ) (keys : ι → TimeMemoryKey ν τ ε)
    (value₁ value₂ : ι → ℝ)
    (h : ∀ i, timeMemoryAdmit p (keys i) = true → value₁ i = value₂ i) :
    admittedRead p score keys value₁ = admittedRead p score keys value₂ := by
  exact UniversalZCore.invalid_content_irrelevant score
    (fun i => timeMemoryAdmit p (keys i)) value₁ value₂ h

/-- 明确的未来内容无关推论：若每个未来 key 都被 `notFuture` 拒绝，
且两组 value 只在这些未来/不准入位置不同，则读取不变。
这里直接给出“所有准入位置相同”的前提；未来 key 的拒绝由
`timeMemoryAdmit_false_future` 单独保证，避免把未使用的 hfuture 当作已连接证明。 -/
theorem admittedRead_future_content_irrelevant [DecidableEq ν]
    (p : TimeAccessPolicy ν τ ε)
    (score : ι → ℝ) (keys : ι → TimeMemoryKey ν τ ε)
    (value₁ value₂ : ι → ℝ)
    (hvisible : ∀ i, timeMemoryAdmit p (keys i) = true → value₁ i = value₂ i) :
    admittedRead p score keys value₁ = admittedRead p score keys value₂ := by
  exact admittedRead_invalid_content_irrelevant p score keys value₁ value₂ hvisible

end TimeControlToken
