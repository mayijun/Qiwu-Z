/-
§3.16.11 观测时间条件化的时变 PSCO：有限段轨迹、初值遗忘、扰动跟踪与不动点边界。

对象是单个坐标上的仿射骨架（或整维 Z 的同一标量系数）：

    z_{n+1} = a_{s+n} z_n + b_{s+n}.

`n` 是**段内状态转移步数**，不是观测时间戳，也不是 Flow 的噪声时间。
所有系数必须在本段状态更新前给定；若 b_n 或 a_n 依赖当前状态，则本文件的
闭式、扫描复合和扰动界均不能直接套用。

本文件证明：
1. 两步仿射复合与段拼接；段映射满足同一递推，因此可由既有 PSCO.Aff 结合律扫描；
2. 有限段闭式 z_n = P_n z_0 + C_n；
3. a_k ≠ 0 时有限段映射单射；若 0 ≤ a_k ≤ ρ < 1，则 |P_n| ≤ ρ^n；
4. 相同系数下初值差按 ρ^n 遗忘；
5. 有界输入下轨迹一致有界；相同 a、偏移差 ≤ ε 时，两轨迹差至多
   ρ^n|z_0-w_0| + ε/(1-ρ)；
6. 时变 a 或 b 都可以使全序列不存在单一共同不动点（显式反例）。

不证明：无限时变轨迹收敛到唯一不动点、状态依赖系数可并行扫描、非线性残差
收缩、真实时间戳/segment 协议正确、decoder/self-feedback 稳定、语义对齐或训练收益。
-/

import Mathlib
import LeanMath.Reasoning.Affine
import LeanMath.Reasoning.Contractive

open scoped BigOperators

namespace TimeVaryingPSCO

/-- 单步仿射更新 `z ↦ a*z+b`。 -/
def step (a b z : ℝ) : ℝ := a * z + b

/-- 从段起点 `s` 开始的 `n` 步轨迹；最后一步使用 `a(s+n-1)`。 -/
def evolN (a b : ℕ → ℝ) (s : ℕ) : ℕ → ℝ → ℝ
  | 0, z => z
  | n + 1, z => step (a (s + n)) (b (s + n)) (evolN a b s n z)

/-- 段内有序乘积 `P_n = ∏_{k<n} a(s+k)`；实数乘法可交换，但扫描语义仍是有序复合。 -/
def prodN (a : ℕ → ℝ) (s : ℕ) : ℕ → ℝ
  | 0 => 1
  | n + 1 => prodN a s n * a (s + n)

/-- 零初值强迫响应的递推形式：`C_{n+1}=a(s+n) C_n+b(s+n)`。 -/
def convN (a b : ℕ → ℝ) (s : ℕ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => a (s + n) * convN a b s n + b (s + n)

/-- 标量仿射步可嵌入既有 `PSCO.Aff ℝ ℝ`。已知 `(a_n,b_n)` 序列的前缀扫描
    直接复用 `PSCO.Aff.comp_assoc` 与表示同态，不需要另建一套扫描代数。 -/
noncomputable def affStep (a b : ℝ) : PSCO.Aff ℝ ℝ where
  lin := a • LinearMap.id
  trans := b

@[simp] theorem affStep_apply (a b z : ℝ) : affStep a b z = step a b z := by
  simp [affStep, PSCO.Aff.toFun, step]

/-- 两步复合仍是仿射映射，且线部/平移部分别为 `a₂a₁`、`a₂b₁+b₂`。
    这与 `PSCO.Aff.comp` 相同；一般线性算子的结合律已由 `PSCO.Aff.comp_assoc` 证明。 -/
theorem step_affine_comp (a₁ b₁ a₂ b₂ z : ℝ) :
    step a₂ b₂ (step a₁ b₁ z) = step (a₂ * a₁) (a₂ * b₁ + b₂) z := by
  simp [step]
  ring

/-- 两个 `affStep` 的复合等于合并后的 `affStep`。 -/
theorem affStep_comp (a₁ b₁ a₂ b₂ : ℝ) :
    (affStep a₂ b₂).comp (affStep a₁ b₁) =
      affStep (a₂ * a₁) (a₂ * b₁ + b₂) := by
  apply PSCO.Aff.ext'
  · ext
    simp [affStep, PSCO.Aff.comp]
  · simp [affStep, PSCO.Aff.comp]

/-- 段拼接：先从 `s` 走 `m` 步，再从 `s+m` 走 `n` 步，等于走 `m+n` 步。
    这是分段前缀扫描与轨迹缓存的正确性核心。 -/
theorem evolN_add (a b : ℕ → ℝ) (s m n : ℕ) (z : ℝ) :
    evolN a b s (m + n) z = evolN a b (s + m) n (evolN a b s m z) := by
  induction n generalizing z with
  | zero => simp [evolN]
  | succ n ih =>
      have hmn : m + (n + 1) = (m + n) + 1 := by omega
      rw [hmn]
      simp only [evolN]
      rw [ih]
      have hs : s + (m + n) = (s + m) + n := by omega
      rw [hs]

/-- 有限段闭式：`z_n = P_n z_0 + C_n`。 -/
theorem evolN_eq_prod_add_conv (a b : ℕ → ℝ) (s n : ℕ) (z : ℝ) :
    evolN a b s n z = prodN a s n * z + convN a b s n := by
  induction n generalizing z with
  | zero => simp [evolN, prodN, convN]
  | succ n ih =>
      simp only [evolN, prodN, convN, step]
      rw [ih]
      ring

/-- 若段内每步 `a(s+k) ≠ 0`，则固定偏移序列的有限段映射单射。
    这是“非零下界防止一步/整段把不同初值压成同一点”的有限版本，
    不是跨样本语义反塌缩或轨迹多样性的充分条件。 -/
theorem evolN_injective_of_ne_zero (a b : ℕ → ℝ) (s n : ℕ)
    (ha : ∀ k, a (s + k) ≠ 0) : Function.Injective (evolN a b s n) := by
  induction n with
  | zero => intro z w h; exact h
  | succ n ih =>
      intro z w h
      simp only [evolN, step] at h
      have hinner : evolN a b s n z = evolN a b s n w := by
        apply mul_left_cancel₀ (ha n)
        linarith
      exact ih hinner

/-- 一致正下界 `0 < δ ≤ a(s+k)` 推出有限段映射单射。
    注意 `δ>0` 只排除一步/整段精确碰撞，不排除不同轨迹逐渐靠近。 -/
theorem evolN_injective_of_lower_bound (a b : ℕ → ℝ) (s n : ℕ) (δ : ℝ)
    (hδ : 0 < δ) (ha : ∀ k, δ ≤ a (s + k)) :
    Function.Injective (evolN a b s n) := by
  apply evolN_injective_of_ne_zero
  intro k
  have hpos : 0 < a (s + k) := lt_of_lt_of_le hδ (ha k)
  exact ne_of_gt hpos

/-- 一致收缩上界：`0 ≤ a(s+k) ≤ ρ` 且 `0 ≤ ρ` 时，
    `0 ≤ P_n ≤ ρ^n`。不需要 `a` 恒定。 -/
theorem prodN_le_pow (a : ℕ → ℝ) (s n : ℕ) (ρ : ℝ)
    (hρ : 0 ≤ ρ) (ha : ∀ k, 0 ≤ a (s + k) ∧ a (s + k) ≤ ρ) :
    0 ≤ prodN a s n ∧ prodN a s n ≤ ρ ^ n := by
  induction n with
  | zero => simp [prodN]
  | succ n ih =>
      have han := ha n
      simp only [prodN, pow_succ]
      constructor
      · exact mul_nonneg ih.1 han.1
      · exact mul_le_mul ih.2 han.2 han.1 (pow_nonneg hρ n)

/-- 两个初值在相同 `a,b` 下的精确差：`z_n(z₀)-z_n(w₀)=P_n(z₀-w₀)`。 -/
theorem evolN_initial_diff (a b : ℕ → ℝ) (s n : ℕ) (z w : ℝ) :
    evolN a b s n z - evolN a b s n w = prodN a s n * (z - w) := by
  rw [evolN_eq_prod_add_conv, evolN_eq_prod_add_conv]
  ring

/-- 初值遗忘的有限步几何界：`|z_n-w_n| ≤ ρ^n |z₀-w₀|`。 -/
theorem evolN_initial_diff_le (a b : ℕ → ℝ) (s n : ℕ) (z w ρ : ℝ)
    (hρ : 0 ≤ ρ) (ha : ∀ k, 0 ≤ a (s + k) ∧ a (s + k) ≤ ρ) :
    |evolN a b s n z - evolN a b s n w| ≤ ρ ^ n * |z - w| := by
  have hprod := prodN_le_pow a s n ρ hρ ha
  rw [evolN_initial_diff, abs_mul, abs_of_nonneg hprod.1]
  exact mul_le_mul_of_nonneg_right hprod.2 (abs_nonneg (z - w))

/-- 无限延伸同一段时，初值误差趋于 0；不表示偏移驱动的轨迹本身收敛，
    也不表示存在共同不动点。 -/
theorem evolN_initial_error_tendsto_zero (a b : ℕ → ℝ) (s : ℕ) (z w ρ : ℝ)
    (hρ₀ : 0 ≤ ρ) (hρ₁ : ρ < 1)
    (ha : ∀ k, 0 ≤ a (s + k) ∧ a (s + k) ≤ ρ) :
    Filter.Tendsto
      (fun n : ℕ => |evolN a b s n z - evolN a b s n w|)
      Filter.atTop (nhds 0) := by
  have hpow : Filter.Tendsto (fun n : ℕ => ρ ^ n) Filter.atTop (nhds 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one hρ₀ hρ₁
  have hg : Filter.Tendsto (fun n : ℕ => ρ ^ n * |z - w|)
      Filter.atTop (nhds 0) := by
    simpa [mul_zero] using hpow.mul_const |z - w|
  exact squeeze_zero (fun n => abs_nonneg _)
    (fun n => evolN_initial_diff_le a b s n z w ρ hρ₀ ha) hg

/-- 通用稳定递推的有限几何界：若 `e_{n+1} ≤ ρ e_n+W`、`e_0≤E0`，
    则 `e_n≤ρ^n E0+W/(1-ρ)`。不要求 `e_n` 非负；`ρ≥0` 用于保持乘法方向。 -/
theorem recurrence_bound (e : ℕ → ℝ) (ρ W E0 : ℝ)
    (hρ₀ : 0 ≤ ρ) (hρ₁ : ρ < 1) (hW : 0 ≤ W)
    (h0 : e 0 ≤ E0) (hstep : ∀ n, e (n + 1) ≤ ρ * e n + W) :
    ∀ n, e n ≤ ρ ^ n * E0 + W / (1 - ρ) := by
  have hden : 0 < 1 - ρ := by linarith
  have hgeom : ρ * (W / (1 - ρ)) + W = W / (1 - ρ) := by
    field_simp [ne_of_gt hden]
    ring
  intro n
  induction n with
  | zero =>
      simp only [pow_zero, one_mul]
      exact h0.trans (le_add_of_nonneg_right (div_nonneg hW (le_of_lt hden)))
  | succ n ih =>
      have hprev := ih
      calc
        e (n + 1) ≤ ρ * e n + W := hstep n
        _ ≤ ρ * (ρ ^ n * E0 + W / (1 - ρ)) + W :=
              add_le_add (mul_le_mul_of_nonneg_left hprev hρ₀) le_rfl
        _ = ρ ^ (n + 1) * E0 + W / (1 - ρ) := by
              rw [pow_succ]
              calc
                ρ * (ρ ^ n * E0 + W / (1 - ρ)) + W
                    = (ρ * ρ ^ n) * E0 + (ρ * (W / (1 - ρ)) + W) := by ring
                _ = (ρ * ρ ^ n) * E0 + W / (1 - ρ) := by rw [hgeom]
                _ = ρ ^ n * ρ * E0 + W / (1 - ρ) := by ring

/-- 有界偏移下的一致轨迹界：`|z_n| ≤ |z₀| + B/(1-ρ)`。
    `b` 可以是输入、动作或外部观测经仿射变换后的加性项，但本定理把它视为给定序列。 -/
theorem evolN_bounded (a b : ℕ → ℝ) (s n : ℕ) (z B ρ : ℝ)
    (hρ₀ : 0 ≤ ρ) (hρ₁ : ρ < 1)
    (ha : ∀ k, 0 ≤ a (s + k) ∧ a (s + k) ≤ ρ)
    (hB : 0 ≤ B) (hb : ∀ k, |b (s + k)| ≤ B) :
    |evolN a b s n z| ≤ |z| + B / (1 - ρ) := by
  have hden : 0 < 1 - ρ := by linarith
  have hgeom : ρ * (B / (1 - ρ)) + B = B / (1 - ρ) := by
    field_simp [ne_of_gt hden]
    ring
  have hρ_le_one : ρ ≤ 1 := by linarith
  induction n with
  | zero =>
      simp only [evolN]
      exact le_add_of_nonneg_right (div_nonneg hB (le_of_lt hden))
  | succ n ih =>
      have han := ha n
      have hstep : |a (s + n) * evolN a b s n z + b (s + n)|
          ≤ ρ * |evolN a b s n z| + B := by
        calc
          |a (s + n) * evolN a b s n z + b (s + n)|
              ≤ |a (s + n) * evolN a b s n z| + |b (s + n)| := abs_add_le _ _
          _ = a (s + n) * |evolN a b s n z| + |b (s + n)| := by
                rw [abs_mul, abs_of_nonneg han.1]
          _ ≤ ρ * |evolN a b s n z| + B := by
                exact add_le_add
                  (mul_le_mul_of_nonneg_right han.2
                    (abs_nonneg (evolN a b s n z)))
                  (hb n)
      simp only [evolN, step]
      calc
        |a (s + n) * evolN a b s n z + b (s + n)|
            ≤ ρ * |evolN a b s n z| + B := hstep
        _ ≤ ρ * (|z| + B / (1 - ρ)) + B :=
              add_le_add (mul_le_mul_of_nonneg_left ih hρ₀) le_rfl
        _ = ρ * |z| + (ρ * (B / (1 - ρ)) + B) := by ring
        _ = ρ * |z| + B / (1 - ρ) := by rw [hgeom]
        _ ≤ |z| + B / (1 - ρ) := by
              exact add_le_add
                (mul_le_of_le_one_left (abs_nonneg z) hρ_le_one) le_rfl

/-- 同 `a`、不同偏移序列的轨迹差界。若 `|b_k-b'_k| ≤ ε`，则
    `|z_n-w_n| ≤ ρ^n|z₀-w₀| + ε/(1-ρ)`。
    外部预测/观测扰动只能作为这种**给定加性扰动**解释；若 b' 由当前状态生成，
    必须另证整个反馈复合的 Lipschitz 收缩，不能直接套用。 -/
theorem evolN_perturbation_bound (a b b' : ℕ → ℝ) (s n : ℕ) (z w ε ρ : ℝ)
    (hρ₀ : 0 ≤ ρ) (hρ₁ : ρ < 1)
    (ha : ∀ k, 0 ≤ a (s + k) ∧ a (s + k) ≤ ρ)
    (hε : 0 ≤ ε) (hbb : ∀ k, |b (s + k) - b' (s + k)| ≤ ε) :
    |evolN a b s n z - evolN a b' s n w|
      ≤ ρ ^ n * |z - w| + ε / (1 - ρ) := by
  have hden : 0 < 1 - ρ := by linarith
  have hgeom : ρ * (ε / (1 - ρ)) + ε = ε / (1 - ρ) := by
    field_simp [ne_of_gt hden]
    ring
  induction n generalizing z w with
  | zero =>
      simp only [evolN, pow_zero, one_mul]
      exact le_add_of_nonneg_right (div_nonneg hε (le_of_lt hden))
  | succ n ih =>
      have han := ha n
      have hprev := ih z w
      simp only [evolN, step]
      have halg :
          a (s + n) * evolN a b s n z + b (s + n) -
              (a (s + n) * evolN a b' s n w + b' (s + n))
            = a (s + n) * (evolN a b s n z - evolN a b' s n w) +
                (b (s + n) - b' (s + n)) := by ring
      calc
        |a (s + n) * evolN a b s n z + b (s + n) -
            (a (s + n) * evolN a b' s n w + b' (s + n))|
            = |a (s + n) * (evolN a b s n z - evolN a b' s n w) +
                (b (s + n) - b' (s + n))| := by rw [halg]
        _ ≤ |a (s + n) * (evolN a b s n z - evolN a b' s n w)| +
              |b (s + n) - b' (s + n)| := abs_add_le _ _
        _ = a (s + n) * |evolN a b s n z - evolN a b' s n w| +
              |b (s + n) - b' (s + n)| := by
              rw [abs_mul, abs_of_nonneg han.1]
        _ ≤ ρ * |evolN a b s n z - evolN a b' s n w| + ε := by
              exact add_le_add
                (mul_le_mul_of_nonneg_right han.2
                  (abs_nonneg (evolN a b s n z - evolN a b' s n w)))
                (hbb n)
        _ ≤ ρ * (ρ ^ n * |z - w| + ε / (1 - ρ)) + ε := by
              exact add_le_add (mul_le_mul_of_nonneg_left hprev hρ₀) le_rfl
        _ = ρ ^ (n + 1) * |z - w| + ε / (1 - ρ) := by
              rw [pow_succ]
              calc
                ρ * (ρ ^ n * |z - w| + ε / (1 - ρ)) + ε
                    = (ρ * ρ ^ n) * |z - w| +
                        (ρ * (ε / (1 - ρ)) + ε) := by ring
                _ = (ρ * ρ ^ n) * |z - w| + ε / (1 - ρ) := by rw [hgeom]
                _ = ρ ^ n * ρ * |z - w| + ε / (1 - ρ) := by ring

/-- 每个时刻自己的局部不动点；`a≠1` 时满足 `z*=a z*+b`。 -/
noncomputable def localStar (a b : ℝ) : ℝ := b / (1 - a)

theorem localStar_fixed (a b : ℝ) (ha : a < 1) :
    localStar a b = a * localStar a b + b := by
  have hden : 1 - a ≠ 0 := ne_of_gt (by linarith)
  unfold localStar
  field_simp [hden]
  ring

/-- 相对移动局部不动点的误差递推：
    `e_{n+1}=a_n e_n+(star_n-star_{n+1})`。
    `star` 只需满足每步不动点方程；不要求所有时刻相同。 -/
theorem evolN_moving_star_error (a b : ℕ → ℝ) (star : ℕ → ℝ)
    (s n : ℕ) (z : ℝ) (hstar : ∀ t, b t = (1 - a t) * star t) :
    evolN a b s (n + 1) z - star (s + n + 1) =
      a (s + n) * (evolN a b s n z - star (s + n)) +
        (star (s + n) - star (s + n + 1)) := by
  simp only [evolN, step]
  rw [hstar (s + n)]
  ring

/-- 移动局部不动点的跟踪界：若每步 `|star_{k+1}-star_k|≤D`，则
    `|z_n-star_{s+n}| ≤ ρ^n|z_0-star_s| + D/(1-ρ)`。
    这不是收敛到共同不动点；D 是显式给定的局部目标变化率上界。 -/
theorem evolN_moving_star_bound (a b : ℕ → ℝ) (star : ℕ → ℝ)
    (s n : ℕ) (z D ρ : ℝ)
    (hρ₀ : 0 ≤ ρ) (hρ₁ : ρ < 1)
    (ha : ∀ k, 0 ≤ a (s + k) ∧ a (s + k) ≤ ρ)
    (hstar : ∀ t, b t = (1 - a t) * star t)
    (hD : 0 ≤ D) (hd : ∀ k, |star (s + k + 1) - star (s + k)| ≤ D) :
    |evolN a b s n z - star (s + n)|
      ≤ ρ ^ n * |z - star s| + D / (1 - ρ) := by
  have hden : 0 < 1 - ρ := by linarith
  have hgeom : ρ * (D / (1 - ρ)) + D = D / (1 - ρ) := by
    field_simp [ne_of_gt hden]
    ring
  induction n generalizing z with
  | zero =>
      simp only [evolN, pow_zero, one_mul]
      exact le_add_of_nonneg_right (div_nonneg hD (le_of_lt hden))
  | succ n ih =>
      have han := ha n
      have hprev := ih z
      have hs : s + (n + 1) = s + n + 1 := by omega
      rw [hs, evolN_moving_star_error a b star s n z hstar]
      calc
        |a (s + n) * (evolN a b s n z - star (s + n)) +
            (star (s + n) - star (s + n + 1))|
            ≤ |a (s + n) * (evolN a b s n z - star (s + n))| +
                |star (s + n) - star (s + n + 1)| := abs_add_le _ _
        _ = a (s + n) * |evolN a b s n z - star (s + n)| +
              |star (s + n + 1) - star (s + n)| := by
              have habs : |star (s + n) - star (s + n + 1)| =
                  |star (s + n + 1) - star (s + n)| := abs_sub_comm _ _
              rw [abs_mul, abs_of_nonneg han.1, habs]
        _ ≤ ρ * |evolN a b s n z - star (s + n)| + D := by
              exact add_le_add
                (mul_le_mul_of_nonneg_right han.2
                  (abs_nonneg (evolN a b s n z - star (s + n))))
                (hd n)
        _ ≤ ρ * (ρ ^ n * |z - star s| + D / (1 - ρ)) + D := by
              exact add_le_add (mul_le_mul_of_nonneg_left hprev hρ₀) le_rfl
        _ = ρ ^ (n + 1) * |z - star s| + D / (1 - ρ) := by
              rw [pow_succ]
              calc
                ρ * (ρ ^ n * |z - star s| + D / (1 - ρ)) + D
                    = (ρ * ρ ^ n) * |z - star s| +
                        (ρ * (D / (1 - ρ)) + D) := by ring
                _ = (ρ * ρ ^ n) * |z - star s| + D / (1 - ρ) := by rw [hgeom]
                _ = ρ ^ n * ρ * |z - star s| + D / (1 - ρ) := by ring

/-- 指数离散 `a(Δt)=exp(-Δt/τ)` 的区间单调性：
    `Δmin ≤ Δt ≤ Δmax` 时，`exp(-Δmax/τ) ≤ a(Δt) ≤ exp(-Δmin/τ)`。
    因而正的最小间隔给出统一 `ρ<1`，有限最大间隔给出统一 `δ>0`。 -/
theorem exp_dt_factor_bounds (dt τ Δmin Δmax : ℝ)
    (hτ : 0 < τ) (hdt₁ : Δmin ≤ dt) (hdt₂ : dt ≤ Δmax) :
    0 < Real.exp (-(dt / τ)) ∧
      Real.exp (-(Δmax / τ)) ≤ Real.exp (-(dt / τ)) ∧
      Real.exp (-(dt / τ)) ≤ Real.exp (-(Δmin / τ)) := by
  refine ⟨Real.exp_pos _, ?_, ?_⟩
  · apply Real.exp_le_exp.mpr
    have hdiv : dt / τ ≤ Δmax / τ :=
      div_le_div_of_nonneg_right hdt₂ (le_of_lt hτ)
    linarith
  · apply Real.exp_le_exp.mpr
    have hdiv : Δmin / τ ≤ dt / τ :=
      div_le_div_of_nonneg_right hdt₁ (le_of_lt hτ)
    linarith

/-- 时变偏移的显式反例：a 恒为 1/2，b₀=0、之后 b=2，
    不存在同时满足所有时刻不动点方程的 z*。 -/
theorem no_common_fixed_point_varying_b :
    ¬ ∃ z : ℝ, ∀ t : ℕ,
      z = (1 / 2 : ℝ) * z + (if t = 0 then 0 else 2) := by
  rintro ⟨z, h⟩
  have h0 := h 0
  have h1 := h 1
  norm_num at h0 h1
  linarith

/-- 时变收缩系数的显式反例：b 恒为 1，a₀=1/2、之后 a=1/4，
    同样不存在共同不动点。因此“a_t 变化但 b 固定”也不能套用单一 z* 结论。 -/
theorem no_common_fixed_point_varying_a :
    ¬ ∃ z : ℝ, ∀ t : ℕ,
      z = (if t = 0 then (1 / 2 : ℝ) else 1 / 4) * z + 1 := by
  rintro ⟨z, h⟩
  have h0 := h 0
  have h1 := h 1
  norm_num at h0 h1
  linarith

/-- 稳定递推的衰减 forcing 定理：`e_{n+1}≤ρe_n+w_n`，其中 `e_n,w_n≥0`、
    `w_n→0`，则 `e_n→0`。先取充分晚的 N 使 `w_n≤(1-ρ)ε/2`，
    再用几何项消化 `ρ^k e_N`；不需要 `w_n` 可求和。 -/
theorem stable_forcing_tendsto_zero (e w : ℕ → ℝ) (ρ : ℝ)
    (hρ₀ : 0 ≤ ρ) (hρ₁ : ρ < 1)
    (he : ∀ n, 0 ≤ e n) (hw₀ : ∀ n, 0 ≤ w n)
    (hstep : ∀ n, e (n + 1) ≤ ρ * e n + w n)
    (hw : Filter.Tendsto w Filter.atTop (nhds 0)) :
    Filter.Tendsto e Filter.atTop (nhds 0) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  have hε' : (0 : ℝ) < ε := hε
  have hε2 : (0 : ℝ) < ε / 2 := div_pos hε' (by norm_num)
  have h1mr : (0 : ℝ) < 1 - ρ := by linarith
  have hδ : (0 : ℝ) < (1 - ρ) * ε / 2 :=
    div_pos (mul_pos h1mr hε') (by norm_num)
  rcases Metric.tendsto_atTop.mp hw ((1 - ρ) * ε / 2) hδ with ⟨N, hN⟩
  have hwlt : ∀ n ≥ N, w n < (1 - ρ) * ε / 2 := by
    intro n hn
    have h := hN n hn
    rw [Real.dist_eq, sub_zero, abs_of_nonneg (hw₀ n)] at h
    exact h
  have hpow : Filter.Tendsto (fun k : ℕ => ρ ^ k * e N)
      Filter.atTop (nhds 0) := by
    have h0 := tendsto_pow_atTop_nhds_zero_of_lt_one hρ₀ hρ₁
    simpa [mul_zero] using h0.mul_const (e N)
  rcases Metric.tendsto_atTop.mp hpow (ε / 2) hε2 with ⟨K, hK⟩
  refine ⟨N + K, fun n hn => ?_⟩
  have hnN : N ≤ n := by omega
  have hk : K ≤ n - N := by omega
  have hn_eq : N + (n - N) = n := Nat.add_sub_of_le hnN
  have hstep' : ∀ k : ℕ, e (N + (k + 1)) ≤
      ρ * e (N + k) + (1 - ρ) * ε / 2 := by
    intro k
    have hwalk : N ≤ N + k := by omega
    have hwk := hwlt (N + k) hwalk
    have hk_succ : N + (k + 1) = (N + k) + 1 := by omega
    rw [hk_succ]
    calc
      e ((N + k) + 1) ≤ ρ * e (N + k) + w (N + k) := hstep (N + k)
      _ ≤ ρ * e (N + k) + (1 - ρ) * ε / 2 := by linarith
  have hbound := recurrence_bound (fun k => e (N + k)) ρ
    ((1 - ρ) * ε / 2) (e N) hρ₀ hρ₁ hδ.le le_rfl hstep' (n - N)
  have hKlt : ρ ^ (n - N) * e N < ε / 2 := by
    have h := hK (n - N) hk
    rw [Real.dist_eq, sub_zero] at h
    have hnonneg : 0 ≤ ρ ^ (n - N) * e N :=
      mul_nonneg (pow_nonneg hρ₀ _) (he N)
    rwa [abs_of_nonneg hnonneg] at h
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (he n), ← hn_eq]
  calc
    e (N + (n - N))
        ≤ ρ ^ (n - N) * e N + ((1 - ρ) * ε / 2) / (1 - ρ) := hbound
    _ = ρ ^ (n - N) * e N + ε / 2 := by
          have hden : 1 - ρ ≠ 0 := ne_of_gt (by linarith)
          field_simp [hden]
    _ < ε := by linarith

/-- 标量系数与偏移分别收敛到 `a∞,b∞`，且 `z*=a∞z*+b∞` 时，
    轨迹收敛到该极限不动点。`a_n` 只需一致满足 `0≤a_n≤ρ<1`，无需单调；
    `a∞` 与 `z*` 的关系由不动点方程显式给出。 -/
theorem evolN_tendsto_of_coefficients_limit (a b : ℕ → ℝ) (z₀ aInf bInf zStar ρ : ℝ)
    (hρ₀ : 0 ≤ ρ) (hρ₁ : ρ < 1)
    (ha0 : ∀ n, 0 ≤ a n) (haρ : ∀ n, a n ≤ ρ)
    (hstar : zStar = aInf * zStar + bInf)
    (ha : Filter.Tendsto a Filter.atTop (nhds aInf))
    (hb : Filter.Tendsto b Filter.atTop (nhds bInf)) :
    Filter.Tendsto (fun n => evolN a b 0 n z₀) Filter.atTop (nhds zStar) := by
  let z : ℕ → ℝ := fun n => evolN a b 0 n z₀
  let e : ℕ → ℝ := fun n => |z n - zStar|
  let w : ℕ → ℝ := fun n => |a n - aInf| * |zStar| + |b n - bInf|
  have hzsucc : ∀ n, z (n + 1) = a n * z n + b n := by
    intro n
    simp [z, evolN, step]
  have he0 : ∀ n, 0 ≤ e n := fun _ => abs_nonneg _
  have hw0 : ∀ n, 0 ≤ w n := fun _ =>
    add_nonneg (mul_nonneg (abs_nonneg _) (abs_nonneg _)) (abs_nonneg _)
  have hstep : ∀ n, e (n + 1) ≤ ρ * e n + w n := by
    intro n
    have halg : z (n + 1) - zStar =
        a n * (z n - zStar) + (a n - aInf) * zStar + (b n - bInf) := by
      rw [hzsucc n]
      linarith [hstar]
    calc
      e (n + 1) = |z (n + 1) - zStar| := rfl
      _ = |a n * (z n - zStar) + ((a n - aInf) * zStar + (b n - bInf))| := by
            rw [halg]
            ring_nf
      _ ≤ |a n * (z n - zStar)| + |(a n - aInf) * zStar + (b n - bInf)| :=
            abs_add_le _ _
      _ ≤ a n * e n + (|(a n - aInf) * zStar| + |b n - bInf|) := by
            rw [abs_mul, abs_of_nonneg (ha0 n)]
            exact add_le_add le_rfl (abs_add_le _ _)
      _ = a n * e n + w n := by
            simp only [w, abs_mul]
      _ ≤ ρ * e n + w n := by
            exact add_le_add
              (mul_le_mul_of_nonneg_right (haρ n) (he0 n)) le_rfl
  have hwa : Filter.Tendsto (fun n => |a n - aInf|) Filter.atTop (nhds 0) := by
    have h := ha.sub (tendsto_const_nhds : Filter.Tendsto (fun _ : ℕ => aInf) Filter.atTop (nhds aInf))
    have hn := h.norm
    simpa [Real.norm_eq_abs] using hn
  have hwb : Filter.Tendsto (fun n => |b n - bInf|) Filter.atTop (nhds 0) := by
    have h := hb.sub (tendsto_const_nhds : Filter.Tendsto (fun _ : ℕ => bInf) Filter.atTop (nhds bInf))
    have hn := h.norm
    simpa [Real.norm_eq_abs] using hn
  have hw : Filter.Tendsto w Filter.atTop (nhds 0) := by
    have hmul := hwa.mul_const |zStar|
    have hsum := hmul.add hwb
    simpa [w] using hsum
  have he : Filter.Tendsto e Filter.atTop (nhds 0) :=
    stable_forcing_tendsto_zero e w ρ hρ₀ hρ₁ he0 hw0 hstep hw
  have hdiff : Filter.Tendsto (fun n => z n - zStar) Filter.atTop (nhds 0) :=
    (tendsto_zero_iff_abs_tendsto_zero
      (f := fun n => z n - zStar) (l := Filter.atTop)).mpr he
  have hadd := hdiff.add_const zStar
  simpa [z, sub_add_cancel, zero_add] using hadd

/-- 一致收缩 + 有界输入仍不保证轨迹收敛：a=1/2，b_n=0/2 交替。
    偶数步满足 x_{k+1}=x_k/4+2 → 8/3，奇数步满足 y_{k+1}=y_k/4+1 → 4/3；
    若整条轨迹收敛，两个子列必须有相同极限，矛盾。 -/
theorem bounded_switching_input_not_convergent :
    ∃ (a b : ℕ → ℝ) (z₀ : ℝ),
      (∀ n, a n = 1 / 2) ∧ (∀ n, |b n| ≤ 2) ∧
      ∀ zStar, ¬ Filter.Tendsto (fun n => evolN a b 0 n z₀)
        Filter.atTop (nhds zStar) := by
  let b : ℕ → ℝ := fun n => if n % 2 = 0 then 0 else 2
  have heven : ∀ k, b (2 * k) = 0 := by
    intro k
    simp [b, Nat.mul_mod]
  have hodd : ∀ k, b (2 * k + 1) = 2 := by
    intro k
    have hmod : (2 * k + 1) % 2 = 1 := by omega
    simp [b, hmod]
  have hstep : ∀ n z, evolN (fun _ => (1 / 2 : ℝ)) b 0 (n + 1) z =
      (1 / 2 : ℝ) * evolN (fun _ => (1 / 2 : ℝ)) b 0 n z + b n := by
    intro n z
    simp only [evolN, step, zero_add]
  refine ⟨fun _ => 1 / 2, b, 0, fun _ => rfl, ?_, ?_⟩
  · intro n
    unfold b
    split_ifs <;> norm_num
  · intro zStar htend
    let x : ℕ → ℝ := fun k => evolN (fun _ => (1 / 2 : ℝ)) b 0 (2 * k) 0
    let y : ℕ → ℝ := fun k => evolN (fun _ => (1 / 2 : ℝ)) b 0 (2 * k + 1) 0
    have hx0 : x 0 = 0 := by simp [x, evolN]
    have hy0 : y 0 = 0 := by
      simp [y, evolN, step, heven]
    have hxstep : ∀ k, x (k + 1) = (1 / 4 : ℝ) * x k + 2 := by
      intro k
      have h2k : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
      simp only [x, h2k]
      rw [hstep, hstep, heven, hodd]
      ring
    have hystep : ∀ k, y (k + 1) = (1 / 4 : ℝ) * y k + 1 := by
      intro k
      have h2k : 2 * (k + 1) + 1 = (2 * k + 1) + 2 := by omega
      have h2k1 : 2 * k + 2 = (2 * k + 1) + 1 := by omega
      simp only [y]
      have he : evolN (fun _ => (1 / 2 : ℝ)) b 0 (2 * k + 3) 0 =
          (1 / 2 : ℝ) * evolN (fun _ => (1 / 2 : ℝ)) b 0 (2 * k + 2) 0 +
            b (2 * k + 2) := by exact hstep (2 * k + 2) _
      rw [show 2 * (k + 1) + 1 = 2 * k + 3 by omega, hstep, hstep, hodd]
      rw [show 2 * k + 2 = 2 * (k + 1) by omega, heven]
      ring
    have hx_eq : ∀ k, x k = evolN (fun _ => (1 / 4 : ℝ)) (fun _ => 2) 0 k 0 := by
      intro k
      induction k with
      | zero => simp [hx0, evolN]
      | succ k ih =>
          rw [hxstep, ih]
          simp [evolN, step]
    have hy_eq : ∀ k, y k = evolN (fun _ => (1 / 4 : ℝ)) (fun _ => 1) 0 k 0 := by
      intro k
      induction k with
      | zero => simp [hy0, evolN]
      | succ k ih =>
          rw [hystep, ih]
          simp [evolN, step]
    have hxlim := evolN_tendsto_of_coefficients_limit
      (fun _ => (1 / 4 : ℝ)) (fun _ => 2) 0 (1 / 4) 2 (8 / 3) (1 / 4)
      (by norm_num) (by norm_num) (fun _ => by norm_num) (fun _ => by norm_num)
      (by norm_num) tendsto_const_nhds tendsto_const_nhds
    have hylim := evolN_tendsto_of_coefficients_limit
      (fun _ => (1 / 4 : ℝ)) (fun _ => 1) 0 (1 / 4) 1 (4 / 3) (1 / 4)
      (by norm_num) (by norm_num) (fun _ => by norm_num) (fun _ => by norm_num)
      (by norm_num) tendsto_const_nhds tendsto_const_nhds
    have hxsub : Filter.Tendsto (fun k => 2 * k) Filter.atTop Filter.atTop :=
      Filter.tendsto_atTop_atTop.mpr (fun n => ⟨n, fun m hm => by omega⟩)
    have hysub : Filter.Tendsto (fun k => 2 * k + 1) Filter.atTop Filter.atTop :=
      Filter.tendsto_atTop_atTop.mpr (fun n => ⟨n, fun m hm => by omega⟩)
    have hxfull : Filter.Tendsto x Filter.atTop (nhds zStar) := by
      have h := htend.comp hxsub
      exact h
    have hyfull : Filter.Tendsto y Filter.atTop (nhds zStar) := by
      have h := htend.comp hysub
      exact h
    have hx43 : Filter.Tendsto x Filter.atTop (nhds (8 / 3 : ℝ)) := by
      rw [show x = (fun k => evolN (fun _ => (1 / 4 : ℝ)) (fun _ => 2) 0 k 0)
        from funext hx_eq]
      exact hxlim
    have hy83 : Filter.Tendsto y Filter.atTop (nhds (4 / 3 : ℝ)) := by
      rw [show y = (fun k => evolN (fun _ => (1 / 4 : ℝ)) (fun _ => 1) 0 k 0)
        from funext hy_eq]
      exact hylim
    have hxeq := tendsto_nhds_unique hxfull hx43
    have hyeq := tendsto_nhds_unique hyfull hy83
    linarith

/-! ## 7. 一般实赋范向量 / 连续线性算子 -/

section VectorMatrix

variable {Z : Type*} [NormedAddCommGroup Z] [NormedSpace ℝ Z]

/-- 一般线性算子时变轨迹：`z_{n+1}=A_n z_n+b_n`。
    `A n` 是连续线性映射，因此同时覆盖对角、矩阵和共享 backbone 的线性化骨架；
    非线性残差必须另给 Lipschitz 扰动。 -/
def vecEvol (A : ℕ → Z →L[ℝ] Z) (b : ℕ → Z) : ℕ → Z → Z
  | 0, z => z
  | n + 1, z => A n (vecEvol A b n z) + b n

/-- 一般线性算子的有序前缀积：`P_{n+1}=A_n∘P_n`，最新算子在左。 -/
def vecProd (A : ℕ → Z →L[ℝ] Z) : ℕ → (Z →L[ℝ] Z)
  | 0 => ContinuousLinearMap.id ℝ Z
  | n + 1 => (A n).comp (vecProd A n)

/-- 零初值强迫响应：`C_{n+1}=A_n C_n+b_n`。 -/
def vecConv (A : ℕ → Z →L[ℝ] Z) (b : ℕ → Z) : ℕ → Z
  | 0 => 0
  | n + 1 => A n (vecConv A b n) + b n

/-- 一般线性时变递推的有限闭式 `z_n=P_n z_0+C_n`。
    与标量不同，`P_n` 必须保持顺序，不能把 `A_i` 任意交换。 -/
theorem vecEvol_eq_prod_add_conv (A : ℕ → Z →L[ℝ] Z) (b : ℕ → Z)
    (n : ℕ) (z : Z) :
    vecEvol A b n z = vecProd A n z + vecConv A b n := by
  induction n generalizing z with
  | zero => simp [vecEvol, vecProd, vecConv]
  | succ n ih =>
      simp only [vecEvol, vecProd, vecConv]
      rw [ih, map_add]
      simp only [ContinuousLinearMap.comp_apply]
      abel

/-- 一致算子范数上界给出 `‖P_n‖≤ρ^n`。不需要矩阵可交换、对称或同时对角化。 -/
theorem vecProd_opNorm_le (A : ℕ → Z →L[ℝ] Z) (ρ : ℝ)
    (hρ₀ : 0 ≤ ρ) (ha : ∀ n, ‖A n‖ ≤ ρ) :
    ∀ n, ‖vecProd A n‖ ≤ ρ ^ n := by
  intro n
  induction n with
  | zero =>
      simp only [vecProd, pow_zero]
      exact ContinuousLinearMap.norm_id_le.trans (by simpa using hρ₀)
  | succ n ih =>
      simp only [vecProd, pow_succ]
      calc
        ‖(A n).comp (vecProd A n)‖ ≤ ‖A n‖ * ‖vecProd A n‖ :=
          ContinuousLinearMap.opNorm_comp_le _ _
        _ ≤ ρ * ρ ^ n := by
              exact mul_le_mul (ha n) ih (norm_nonneg _) hρ₀
        _ = ρ ^ n * ρ := by ring

/-- 相同 `A,b` 下初值差的精确表达：`z_n-w_n=P_n(z_0-w_0)`。 -/
theorem vecEvol_initial_diff (A : ℕ → Z →L[ℝ] Z) (b : ℕ → Z)
    (n : ℕ) (z w : Z) :
    vecEvol A b n z - vecEvol A b n w = vecProd A n (z - w) := by
  rw [vecEvol_eq_prod_add_conv, vecEvol_eq_prod_add_conv]
  have hlin : vecProd A n (z - w) = vecProd A n z - vecProd A n w :=
    map_sub (vecProd A n) z w
  rw [hlin]
  abel

/-- 一般向量初值误差的有限几何界。 -/
theorem vecEvol_initial_diff_le (A : ℕ → Z →L[ℝ] Z) (b : ℕ → Z)
    (ρ : ℝ) (ha : ∀ n, ‖A n‖ ≤ ρ) (n : ℕ) (z w : Z) :
    ‖vecEvol A b n z - vecEvol A b n w‖ ≤ ρ ^ n * ‖z - w‖ := by
  rw [vecEvol_initial_diff]
  exact (vecProd A n).le_opNorm (z - w) |>.trans
    (mul_le_mul_of_nonneg_right (vecProd_opNorm_le A ρ (by
      by_cases h : 0 ≤ ρ
      · exact h
      · have h0 := ha 0
        have hn : 0 ≤ ‖A 0‖ := norm_nonneg _
        linarith) ha n) (norm_nonneg _))

/-- 若每个 `A_n` 都有连续线性逆且逆范数有界，则每个有限前缀积可逆。
    这里只给可逆性，不给出逆的统一范数界，也不保证轨迹不收缩。 -/
theorem vecProd_injective_of_invertible (A : ℕ → Z →L[ℝ] Z)
    (hinv : ∀ n, ∃ B : Z →L[ℝ] Z, (A n).comp B = ContinuousLinearMap.id ℝ Z ∧
      B.comp (A n) = ContinuousLinearMap.id ℝ Z) :
    ∀ n, Function.Injective (vecProd A n) := by
  intro n
  induction n with
  | zero =>
      intro z w h
      exact h
  | succ n ih =>
      have hcomp : Function.Injective (A n) := by
        rcases hinv n with ⟨B, _, hBA⟩
        intro z w h
        have h' := congrArg B h
        have hBA' : ∀ x, B (A n x) = x := by
          intro x
          exact congrArg (fun T : Z →L[ℝ] Z => T x) hBA
        simpa only [ContinuousLinearMap.comp_apply, hBA'] using h'
      exact hcomp.comp ih

/-- 向量/矩阵系数收敛时的轨迹收敛。`A_n→A∞` 是算子范数拓扑；
    `z*` 必须满足极限方程。无需 `A_n` 可交换、对称或同时对角化。 -/
theorem vecEvol_tendsto_of_coefficients_limit
    (A : ℕ → Z →L[ℝ] Z) (b : ℕ → Z) (z₀ : Z)
    (AInf : Z →L[ℝ] Z) (bInf zStar : Z) (ρ : ℝ)
    (hρ₀ : 0 ≤ ρ) (hρ₁ : ρ < 1)
    (haρ : ∀ n, ‖A n‖ ≤ ρ)
    (hstar : zStar = AInf zStar + bInf)
    (hA : Filter.Tendsto A Filter.atTop (nhds AInf))
    (hb : Filter.Tendsto b Filter.atTop (nhds bInf)) :
    Filter.Tendsto (fun n => vecEvol A b n z₀) Filter.atTop (nhds zStar) := by
  let z : ℕ → Z := fun n => vecEvol A b n z₀
  let e : ℕ → ℝ := fun n => ‖z n - zStar‖
  let w : ℕ → ℝ := fun n => ‖A n - AInf‖ * ‖zStar‖ + ‖b n - bInf‖
  have hzsucc : ∀ n, z (n + 1) = A n (z n) + b n := by
    intro n
    simp [z, vecEvol]
  have he0 : ∀ n, 0 ≤ e n := fun _ => norm_nonneg _
  have hw0 : ∀ n, 0 ≤ w n := fun _ =>
    add_nonneg (mul_nonneg (norm_nonneg _) (norm_nonneg _)) (norm_nonneg _)
  have hstep : ∀ n, e (n + 1) ≤ ρ * e n + w n := by
    intro n
    have hcoef : (A n - AInf) zStar = A n zStar - AInf zStar := by simp
    have hrem : A n zStar + b n - zStar =
        (A n - AInf) zStar + (b n - bInf) := by
      have hneg : -zStar = -(AInf zStar + bInf) := congrArg Neg.neg hstar
      calc
        A n zStar + b n - zStar = -zStar + (A n zStar + b n) := by abel
        _ = -(AInf zStar + bInf) + (A n zStar + b n) := by rw [hneg]
        _ = (A n - AInf) zStar + (b n - bInf) := by rw [hcoef]; abel
    have halg : z (n + 1) - zStar =
        A n (z n - zStar) + (A n - AInf) zStar + (b n - bInf) := by
      rw [hzsucc n]
      have hlin : A n (z n - zStar) = A n (z n) - A n zStar := map_sub _ _ _
      calc
        A n (z n) + b n - zStar =
            A n (z n - zStar) + (A n zStar + b n - zStar) := by rw [hlin]; abel
        _ = A n (z n - zStar) + (A n - AInf) zStar + (b n - bInf) := by
              rw [hrem]
              abel
    calc
      e (n + 1) = ‖z (n + 1) - zStar‖ := rfl
      _ = ‖A n (z n - zStar) + ((A n - AInf) zStar + (b n - bInf))‖ := by
            rw [halg]
            abel_nf
      _ ≤ ‖A n (z n - zStar)‖ + ‖(A n - AInf) zStar + (b n - bInf)‖ :=
            norm_add_le _ _
      _ ≤ ‖A n‖ * e n + (‖(A n - AInf) zStar‖ + ‖b n - bInf‖) := by
            exact add_le_add ((A n).le_opNorm (z n - zStar)) (norm_add_le _ _)
      _ ≤ ρ * e n + (‖A n - AInf‖ * ‖zStar‖ + ‖b n - bInf‖) := by
            have hAstar : ‖(A n - AInf) zStar‖ ≤ ‖A n - AInf‖ * ‖zStar‖ :=
              (A n - AInf).le_opNorm zStar
            have hmul : ‖A n‖ * e n ≤ ρ * e n :=
              mul_le_mul_of_nonneg_right (haρ n) (he0 n)
            linarith
      _ = ρ * e n + w n := by simp [w]
  have hAnorm : Filter.Tendsto (fun n => ‖A n - AInf‖) Filter.atTop (nhds 0) := by
    have hconst : Filter.Tendsto (fun _ : ℕ => AInf) Filter.atTop (nhds AInf) :=
      tendsto_const_nhds
    have h := hA.sub hconst
    have hn := h.norm
    simpa using hn
  have hbnorm : Filter.Tendsto (fun n => ‖b n - bInf‖) Filter.atTop (nhds 0) := by
    have hconst : Filter.Tendsto (fun _ : ℕ => bInf) Filter.atTop (nhds bInf) :=
      tendsto_const_nhds
    have h := hb.sub hconst
    have hn := h.norm
    simpa using hn
  have hw : Filter.Tendsto w Filter.atTop (nhds 0) := by
    have hmul := hAnorm.mul_const ‖zStar‖
    have hsum := hmul.add hbnorm
    simpa [w] using hsum
  have he : Filter.Tendsto e Filter.atTop (nhds 0) :=
    stable_forcing_tendsto_zero e w ρ hρ₀ hρ₁ he0 hw0 hstep hw
  have hdiff : Filter.Tendsto (fun n => z n - zStar) Filter.atTop (nhds 0) := by
    rw [tendsto_zero_iff_norm_tendsto_zero]
    exact he
  have hadd := hdiff.add_const zStar
  simpa [z, sub_add_cancel, zero_add] using hadd

/-- 共同 S 度量下的前缀积衰减：只要求每步在 `‖S·‖` 中收缩，
    不要求 `S A_n S⁻¹` 的矩阵范数表达式或 `S` 可逆。 -/
theorem commonMetric_vecProd_le (A : ℕ → Z →L[ℝ] Z) (S : Z →L[ℝ] Z)
    (ρ : ℝ) (hρ₀ : 0 ≤ ρ)
    (hstep : ∀ n z, ‖S (A n z)‖ ≤ ρ * ‖S z‖) :
    ∀ n z, ‖S (vecProd A n z)‖ ≤ ρ ^ n * ‖S z‖ := by
  intro n
  induction n with
  | zero =>
      intro z
      simp [vecProd]
  | succ n ih =>
      intro z
      have hcomp : vecProd A (n + 1) z = A n (vecProd A n z) := by
        simp [vecProd]
      rw [hcomp]
      calc
        ‖S (A n (vecProd A n z))‖ ≤ ρ * ‖S (vecProd A n z)‖ :=
          hstep n (vecProd A n z)
        _ ≤ ρ * (ρ ^ n * ‖S z‖) :=
              mul_le_mul_of_nonneg_left (ih z) hρ₀
        _ = ρ ^ (n + 1) * ‖S z‖ := by ring

/-- 若 `c‖z‖≤‖Sz‖≤C‖z‖` 且 c>0，则 S 度量收缩可转回原范数：
    `‖P_n z‖≤(C/c)ρ^n‖z‖`。C/c 是有限的度量等价常数，不是新增收缩率。 -/
theorem commonMetric_vecProd_norm_le (A : ℕ → Z →L[ℝ] Z) (S : Z →L[ℝ] Z)
    (ρ c C : ℝ) (hρ₀ : 0 ≤ ρ) (hc : 0 < c)
    (hstep : ∀ n z, ‖S (A n z)‖ ≤ ρ * ‖S z‖)
    (hlower : ∀ z, c * ‖z‖ ≤ ‖S z‖)
    (hupper : ∀ z, ‖S z‖ ≤ C * ‖z‖) :
    ∀ n z, ‖vecProd A n z‖ ≤ (C / c) * ρ ^ n * ‖z‖ := by
  intro n z
  have hdec := commonMetric_vecProd_le A S ρ hρ₀ hstep n z
  have hlow := hlower (vecProd A n z)
  have hup := hupper z
  have hmain : c * ‖vecProd A n z‖ ≤ ρ ^ n * (C * ‖z‖) := by
    calc
      c * ‖vecProd A n z‖ ≤ ‖S (vecProd A n z)‖ := hlow
      _ ≤ ρ ^ n * ‖S z‖ := hdec
      _ ≤ ρ ^ n * (C * ‖z‖) :=
            mul_le_mul_of_nonneg_left hup (pow_nonneg hρ₀ n)
  have hmain' : ‖vecProd A n z‖ * c ≤ ρ ^ n * (C * ‖z‖) := by
    simpa [mul_comm] using hmain
  have hdiv : ‖vecProd A n z‖ ≤ (ρ ^ n * (C * ‖z‖)) / c :=
    (le_div_iff₀ hc).mpr hmain'
  calc
    ‖vecProd A n z‖ ≤ (ρ ^ n * (C * ‖z‖)) / c := hdiv
    _ = (C / c) * ρ ^ n * ‖z‖ := by ring

/-- 有限切换词的有序积。列表头部是最新施加的算子。 -/
def wordProd {ι : Type*} (A : ι → Z →L[ℝ] Z) : List ι → (Z →L[ℝ] Z)
  | [] => ContinuousLinearMap.id ℝ Z
  | i :: w => (A i).comp (wordProd A w)

/-- 切换族的统一乘积增长界：所有长度 n 的词满足 `‖wordProd w‖≤Cρ^n`。
    这就是 JSR 常用的有限指数增长刻画；此处不定义 JSR 的下确界本身。 -/
def ProductGrowthBound {ι : Type*} (A : ι → Z →L[ℝ] Z)
    (ρ C : ℝ) : Prop :=
  ∀ w : List ι, ‖wordProd A w‖ ≤ C * ρ ^ w.length

/-- 共同算子范数 `‖A_i‖≤ρ` 给出 C=1 的乘积增长界，与切换顺序无关。 -/
theorem commonNorm_productGrowthBound {ι : Type*}
    (A : ι → Z →L[ℝ] Z) (ρ : ℝ) (hρ₀ : 0 ≤ ρ)
    (ha : ∀ i, ‖A i‖ ≤ ρ) : ProductGrowthBound A ρ 1 := by
  intro w
  induction w with
  | nil =>
      simp only [wordProd, List.length_nil, pow_zero, mul_one]
      exact ContinuousLinearMap.norm_id_le
  | cons i w ih =>
      simp only [wordProd, List.length_cons, pow_succ]
      calc
        ‖(A i).comp (wordProd A w)‖ ≤ ‖A i‖ * ‖wordProd A w‖ :=
          ContinuousLinearMap.opNorm_comp_le _ _
        _ ≤ ρ * (1 * ρ ^ w.length) :=
              mul_le_mul (ha i) ih (norm_nonneg _) hρ₀
        _ = 1 * (ρ ^ w.length * ρ) := by ring

/-- 乘积增长界给出对任意输入的有限步误差放大上界。 -/
theorem productGrowthBound_apply {ι : Type*}
    (A : ι → Z →L[ℝ] Z) (ρ C : ℝ) (h : ProductGrowthBound A ρ C)
    (w : List ι) (z : Z) :
    ‖wordProd A w z‖ ≤ C * ρ ^ w.length * ‖z‖ := by
  exact (wordProd A w).le_opNorm z |>.trans
    (mul_le_mul_of_nonneg_right (h w) (norm_nonneg z))

/-- 一般向量移动局部目标的精确误差递推：
    `e_{n+1}=A_n e_n+(star_n-star_{n+1})`。 -/
theorem vecEvol_moving_star_error (A : ℕ → Z →L[ℝ] Z) (b : ℕ → Z)
    (star : ℕ → Z) (z₀ : Z)
    (hstar : ∀ n, b n = star n - A n (star n)) (n : ℕ) :
    vecEvol A b (n + 1) z₀ - star (n + 1) =
      A n (vecEvol A b n z₀ - star n) + (star n - star (n + 1)) := by
  have hz : vecEvol A b (n + 1) z₀ = A n (vecEvol A b n z₀) + b n := by
    simp [vecEvol]
  rw [hz, hstar n]
  have hlin : A n (vecEvol A b n z₀ - star n) =
      A n (vecEvol A b n z₀) - A n (star n) := map_sub _ _ _
  rw [hlin]
  abel

/-- 一般向量移动目标的有限时域跟踪界；D 是相邻局部目标差的一致上界。 -/
theorem vecEvol_moving_star_bound (A : ℕ → Z →L[ℝ] Z) (b : ℕ → Z)
    (star : ℕ → Z) (z₀ : Z) (ρ D : ℝ)
    (hρ₀ : 0 ≤ ρ) (hρ₁ : ρ < 1) (ha : ∀ n, ‖A n‖ ≤ ρ)
    (hstar : ∀ n, b n = star n - A n (star n))
    (hD : 0 ≤ D) (hd : ∀ n, ‖star n - star (n + 1)‖ ≤ D) :
    ∀ n, ‖vecEvol A b n z₀ - star n‖
      ≤ ρ ^ n * ‖z₀ - star 0‖ + D / (1 - ρ) := by
  let e : ℕ → ℝ := fun n => ‖vecEvol A b n z₀ - star n‖
  have hstep : ∀ n, e (n + 1) ≤ ρ * e n + D := by
    intro n
    rw [show e (n + 1) = ‖vecEvol A b (n + 1) z₀ - star (n + 1)‖ from rfl,
      vecEvol_moving_star_error A b star z₀ hstar n]
    calc
      ‖A n (vecEvol A b n z₀ - star n) + (star n - star (n + 1))‖
          ≤ ‖A n (vecEvol A b n z₀ - star n)‖ + ‖star n - star (n + 1)‖ :=
            norm_add_le _ _
      _ ≤ ‖A n‖ * e n + D := add_le_add ((A n).le_opNorm _) (hd n)
      _ ≤ ρ * e n + D :=
            add_le_add (mul_le_mul_of_nonneg_right (ha n) (norm_nonneg _)) le_rfl
  exact recurrence_bound e ρ D ‖z₀ - star 0‖ hρ₀ hρ₁ hD le_rfl hstep

/-- 若相邻局部目标差趋于 0，则一般向量跟踪误差趋于 0；
    不表示 star n 或 z_n 本身收敛。 -/
theorem vecEvol_moving_star_tendsto_zero (A : ℕ → Z →L[ℝ] Z) (b : ℕ → Z)
    (star : ℕ → Z) (z₀ : Z) (ρ : ℝ)
    (hρ₀ : 0 ≤ ρ) (hρ₁ : ρ < 1) (ha : ∀ n, ‖A n‖ ≤ ρ)
    (hstar : ∀ n, b n = star n - A n (star n))
    (hd : Filter.Tendsto (fun n => star n - star (n + 1)) Filter.atTop (nhds 0)) :
    Filter.Tendsto (fun n => vecEvol A b n z₀ - star n) Filter.atTop (nhds 0) := by
  let e : ℕ → ℝ := fun n => ‖vecEvol A b n z₀ - star n‖
  let w : ℕ → ℝ := fun n => ‖star n - star (n + 1)‖
  have he0 : ∀ n, 0 ≤ e n := fun _ => norm_nonneg _
  have hw0 : ∀ n, 0 ≤ w n := fun _ => norm_nonneg _
  have hstep : ∀ n, e (n + 1) ≤ ρ * e n + w n := by
    intro n
    rw [show e (n + 1) = ‖vecEvol A b (n + 1) z₀ - star (n + 1)‖ from rfl,
      vecEvol_moving_star_error A b star z₀ hstar n]
    calc
      ‖A n (vecEvol A b n z₀ - star n) + (star n - star (n + 1))‖
          ≤ ‖A n (vecEvol A b n z₀ - star n)‖ + ‖star n - star (n + 1)‖ :=
            norm_add_le _ _
      _ ≤ ‖A n‖ * e n + w n := add_le_add ((A n).le_opNorm _) le_rfl
      _ ≤ ρ * e n + w n :=
            add_le_add (mul_le_mul_of_nonneg_right (ha n) (norm_nonneg _)) le_rfl
  have hw : Filter.Tendsto w Filter.atTop (nhds 0) := by
    simpa [w] using hd.norm
  have he : Filter.Tendsto e Filter.atTop (nhds 0) :=
    stable_forcing_tendsto_zero e w ρ hρ₀ hρ₁ he0 hw0 hstep hw
  rw [tendsto_zero_iff_norm_tendsto_zero]
  exact he

end VectorMatrix

/-! ## 8. decoder–encoder 内部闭环的初步小增益框架 -/

section Feedback

variable {Z : Type*} [NormedAddCommGroup Z] [NormedSpace ℝ Z]

/-- 一步内部闭环：先经过任务/转移算子 `F`，再由 decoder–encoder 周期给出
    `E(D(F z))`，以增益 κ 做软校正；`r_n` 汇总未建模现实误差、观测扰动等外生项。
    `r_n` 不是“现实真值”，定理只处理它相对给定参考轨迹的范数。 -/
def closedLoopStep (F E D : Z → Z) (κ : ℝ) (r : Z) (z : Z) : Z :=
  F z + κ • (E (D (F z)) - F z) + r

/-- 把周期映射写成 `H=I+κ(P-I)`。若 `F` 与 `P=E∘D` 均为 Lipschitz，
    则 `H∘F` 的 Lipschitz 常数至多 `|1-κ|L_F+|κ|L_P L_F`。
    这只是乘积范数上界；`κ∈[0,1]` 时可写成 `((1-κ)+κ L_P)L_F`。 -/
theorem closedLoop_lipschitz_bound {F P : Z → Z} {LF LP : NNReal}
    (hF : LipschitzWith LF F) (hP : LipschitzWith LP P) (κ : ℝ)
    (hκ₀ : 0 ≤ κ) (hκ₁ : κ ≤ 1) :
    ∃ L : NNReal, (L : ℝ) ≤ ((1 - κ) + κ * (LP : ℝ)) * (LF : ℝ) ∧
      LipschitzWith L (fun z => F z + κ • (P (F z) - F z)) := by
  have hHcoef : 0 ≤ (1 - κ) + κ * (LP : ℝ) := by positivity
  let H : Z → Z := fun x => x + κ • (P x - x)
  have hH : LipschitzWith ⟨(1 - κ) + κ * (LP : ℝ), hHcoef⟩ H := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    have hPxy : ‖P x - P y‖ ≤ (LP : ℝ) * ‖x - y‖ := by
      simpa [dist_eq_norm] using hP.dist_le_mul x y
    have hκ' : 0 ≤ κ := hκ₀
    have hdiff : H x - H y =
        (1 - κ) • (x - y) + κ • (P x - P y) := by
      simp only [H]
      module
    calc
      dist (H x) (H y) = ‖H x - H y‖ := dist_eq_norm _ _
      _ = ‖(1 - κ) • (x - y) + κ • (P x - P y)‖ := by rw [hdiff]
      _ ≤ ‖(1 - κ) • (x - y)‖ + ‖κ • (P x - P y)‖ := norm_add_le _ _
      _ = (1 - κ) * ‖x - y‖ + κ * ‖P x - P y‖ := by
            rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
              abs_of_nonneg (by linarith), abs_of_nonneg hκ']
      _ ≤ ((1 - κ) + κ * (LP : ℝ)) * ‖x - y‖ := by
            nlinarith [mul_le_mul_of_nonneg_left hPxy hκ']
      _ = ((1 - κ) + κ * (LP : ℝ)) * dist x y := by rw [dist_eq_norm]
  have hLcoef : 0 ≤ ((1 - κ) + κ * (LP : ℝ)) * (LF : ℝ) := by positivity
  let L : NNReal := ⟨((1 - κ) + κ * (LP : ℝ)) * (LF : ℝ), hLcoef⟩
  refine ⟨L, le_rfl, ?_⟩
  exact hH.comp hF

/-- 小增益充分条件：若 `((1-κ)+κ LP)LF<1`，则存在 `q<1` 使无扰动闭环映射
    为 `LipschitzWith q`。`q<1` 是充分的共同度量条件，不是稳定性的必要条件。 -/
theorem closedLoop_small_gain {F P : Z → Z} {LF LP : NNReal}
    (hF : LipschitzWith LF F) (hP : LipschitzWith LP P) (κ : ℝ)
    (hκ₀ : 0 ≤ κ) (hκ₁ : κ ≤ 1)
    (hgain : ((1 - κ) + κ * (LP : ℝ)) * (LF : ℝ) < 1) :
    ∃ q : NNReal, (q : ℝ) < 1 ∧
      LipschitzWith q (fun z => F z + κ • (P (F z) - F z)) := by
  rcases closedLoop_lipschitz_bound hF hP κ hκ₀ hκ₁ with ⟨L, hLle, hL⟩
  exact ⟨L, lt_of_le_of_lt hLle hgain, hL⟩

/-- 直接以 encoder/decoder 为参数的小增益版本：
    `L_P=L_E L_D`，阈值为 `[(1-κ)+κ L_E L_D]L_F<1`。 -/
theorem decoderEncoder_small_gain {F E D : Z → Z}
    {LF LE LD : NNReal} (hF : LipschitzWith LF F)
    (hE : LipschitzWith LE E) (hD : LipschitzWith LD D) (κ : ℝ)
    (hκ₀ : 0 ≤ κ) (hκ₁ : κ ≤ 1)
    (hgain : ((1 - κ) + κ * (LE : ℝ) * (LD : ℝ)) * (LF : ℝ) < 1) :
    ∃ q : NNReal, (q : ℝ) < 1 ∧
      LipschitzWith q (fun z => F z + κ • (E (D (F z)) - F z)) := by
  have hP : LipschitzWith (LE * LD) (E ∘ D) := hE.comp hD
  have hgain' : ((1 - κ) + κ * ((LE * LD : NNReal) : ℝ)) * (LF : ℝ) < 1 := by
    simpa [mul_assoc] using hgain
  exact closedLoop_small_gain hF hP κ hκ₀ hκ₁ hgain'

/-- 带外生加性扰动的闭环轨迹。`r_n` 汇总现实偏差、观测噪声、延迟误差等；
    若它依赖当前/历史状态，就不再是外生项，本定理不能直接套用。 -/
def feedbackTraj (G : Z → Z) (r : ℕ → Z) (z₀ : Z) : ℕ → Z
  | 0 => z₀
  | n + 1 => G (feedbackTraj G r z₀ n) + r n

/-- 闭环参考不动点存在且映射 q-收缩时，扰动轨迹满足
    `‖z_n-z*‖≤q^n‖z₀-z*‖+R/(1-q)`，其中 `‖r_k‖≤R`。 -/
theorem feedbackTraj_bound (G : Z → Z) (r : ℕ → Z) (zStar z₀ : Z)
    {q : NNReal} (hG : LipschitzWith q G) (hq1 : (q : ℝ) < 1)
    (hstar : G zStar = zStar) (R : ℝ) (hR : 0 ≤ R)
    (hr : ∀ n, ‖r n‖ ≤ R) :
    ∀ n, ‖feedbackTraj G r z₀ n - zStar‖
      ≤ (q : ℝ) ^ n * ‖z₀ - zStar‖ + R / (1 - (q : ℝ)) := by
  let e : ℕ → ℝ := fun n => ‖feedbackTraj G r z₀ n - zStar‖
  have hq0 : 0 ≤ (q : ℝ) := NNReal.coe_nonneg q
  have hden : 0 < 1 - (q : ℝ) := by linarith
  have hstep : ∀ n, e (n + 1) ≤ (q : ℝ) * e n + R := by
    intro n
    have hdist : ‖G (feedbackTraj G r z₀ n) - G zStar‖
        ≤ (q : ℝ) * ‖feedbackTraj G r z₀ n - zStar‖ := by
      simpa [dist_eq_norm] using hG.dist_le_mul
        (feedbackTraj G r z₀ n) zStar
    simp only [e, feedbackTraj]
    calc
      ‖G (feedbackTraj G r z₀ n) + r n - zStar‖
          = ‖(G (feedbackTraj G r z₀ n) - G zStar) + r n‖ := by rw [hstar]; abel
      _ ≤ ‖G (feedbackTraj G r z₀ n) - G zStar‖ + ‖r n‖ := norm_add_le _ _
      _ ≤ (q : ℝ) * ‖feedbackTraj G r z₀ n - zStar‖ + R := by
            exact add_le_add hdist (hr n)
  have hbase : e 0 ≤ ‖z₀ - zStar‖ := le_rfl
  exact recurrence_bound e (q : ℝ) R ‖z₀ - zStar‖ hq0 hq1 hR hbase hstep

/-- 若外生扰动 `r_n→0`，且 `G` 有收缩不动点，则闭环误差趋于 0。
    这只说明相对该参考轨迹的误差消失，不证明参考本身符合现实。 -/
theorem feedbackTraj_error_tendsto_zero (G : Z → Z) (r : ℕ → Z)
    (zStar z₀ : Z) {q : NNReal}
    (hG : LipschitzWith q G) (hq1 : (q : ℝ) < 1)
    (hstar : G zStar = zStar)
    (hr : Filter.Tendsto r Filter.atTop (nhds 0)) :
    Filter.Tendsto (fun n => feedbackTraj G r z₀ n - zStar)
      Filter.atTop (nhds 0) := by
  let e : ℕ → ℝ := fun n => ‖feedbackTraj G r z₀ n - zStar‖
  let w : ℕ → ℝ := fun n => ‖r n‖
  have hq0 : 0 ≤ (q : ℝ) := NNReal.coe_nonneg q
  have he0 : ∀ n, 0 ≤ e n := fun _ => norm_nonneg _
  have hw0 : ∀ n, 0 ≤ w n := fun _ => norm_nonneg _
  have hstep : ∀ n, e (n + 1) ≤ (q : ℝ) * e n + w n := by
    intro n
    have hdist : ‖G (feedbackTraj G r z₀ n) - G zStar‖
        ≤ (q : ℝ) * ‖feedbackTraj G r z₀ n - zStar‖ := by
      simpa [dist_eq_norm] using hG.dist_le_mul
        (feedbackTraj G r z₀ n) zStar
    simp only [e, w, feedbackTraj]
    calc
      ‖G (feedbackTraj G r z₀ n) + r n - zStar‖
          = ‖(G (feedbackTraj G r z₀ n) - G zStar) + r n‖ := by rw [hstar]; abel
      _ ≤ ‖G (feedbackTraj G r z₀ n) - G zStar‖ + ‖r n‖ := norm_add_le _ _
      _ ≤ (q : ℝ) * ‖feedbackTraj G r z₀ n - zStar‖ + ‖r n‖ :=
            add_le_add hdist le_rfl
  have hw : Filter.Tendsto w Filter.atTop (nhds 0) := by
    simpa [w] using hr.norm
  have he : Filter.Tendsto e Filter.atTop (nhds 0) :=
    stable_forcing_tendsto_zero e w (q : ℝ) hq0 hq1 he0 hw0 hstep hw
  rw [tendsto_zero_iff_norm_tendsto_zero]
  exact he

/-! ## 9. 随机仿射闭环的条件二阶矩骨架 -/

/-- 标量随机误差的条件矩递推前提。`m n` 可解释为 `E[e_n^2|F_n]` 的一个
    上界，`v n` 为噪声条件二阶矩上界；关键交叉项必须消失或已被吸收。
    本定义不依赖测度论，也不证明真实网络噪声满足这些条件。 -/
theorem conditional_second_moment_bound
    (m v : ℕ → ℝ) (ρ M0 : ℝ)
    (hρ₀ : 0 ≤ ρ) (hρ₁ : ρ < 1) (hv : ∀ n, 0 ≤ v n)
    (hm0 : m 0 ≤ M0)
    (hstep : ∀ n, m (n + 1) ≤ ρ * m n + v n) :
    ∀ n, m n ≤ ρ ^ n * M0 + (∑ j ∈ Finset.range n, ρ ^ (n - 1 - j) * v j) := by
  intro n
  induction n with
  | zero => simpa using hm0
  | succ n ih =>
      have hconv : ρ * (∑ j ∈ Finset.range n, ρ ^ (n - 1 - j) * v j) + v n =
          ∑ j ∈ Finset.range (n + 1), ρ ^ (n - j) * v j := by
        rw [Finset.sum_range_succ]
        simp only [Nat.sub_self, pow_zero, one_mul]
        congr 1
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro j hj
        have hj' : j < n := Finset.mem_range.mp hj
        have hexp : n - j = (n - 1 - j) + 1 := by omega
        rw [hexp, pow_succ]
        ring
      calc
        m (n + 1) ≤ ρ * m n + v n := hstep n
        _ ≤ ρ * (ρ ^ n * M0 +
              (∑ j ∈ Finset.range n, ρ ^ (n - 1 - j) * v j)) + v n := by
              exact add_le_add (mul_le_mul_of_nonneg_left ih hρ₀) le_rfl
        _ = ρ ^ (n + 1) * M0 +
              (ρ * (∑ j ∈ Finset.range n, ρ ^ (n - 1 - j) * v j) + v n) := by
              rw [pow_succ]; ring
        _ = ρ ^ (n + 1) * M0 +
              (∑ j ∈ Finset.range (n + 1), ρ ^ (n - j) * v j) := by rw [hconv]

/-- 若所有条件二阶矩一致有界 `v_n≤V`，则
    `m_n≤ρ^nM0+V/(1-ρ)`。这里 ρ 是**二阶矩**衰减系数，
    若来自均方收缩 `‖G(z)-G(z*)‖²≤q‖z-z*‖²`，应取 ρ=q²，而不是 q。 -/
theorem conditional_second_moment_uniform_bound
    (m v : ℕ → ℝ) (ρ M0 V : ℝ)
    (hρ₀ : 0 ≤ ρ) (hρ₁ : ρ < 1) (hV : 0 ≤ V)
    (hm0 : m 0 ≤ M0)
    (hstep : ∀ n, m (n + 1) ≤ ρ * m n + v n)
    (hv0 : ∀ n, 0 ≤ v n) (hv : ∀ n, v n ≤ V) :
    ∀ n, m n ≤ ρ ^ n * M0 + V / (1 - ρ) := by
  intro n
  have hden : 0 < 1 - ρ := by linarith
  have hsum : (∑ j ∈ Finset.range n, ρ ^ (n - 1 - j) * v j)
      ≤ V * (∑ j ∈ Finset.range n, ρ ^ j) := by
    have hreindex : (∑ j ∈ Finset.range n, ρ ^ (n - 1 - j) * v j)
        = ∑ j ∈ Finset.range n, ρ ^ j * v (n - 1 - j) := by
      rw [← Finset.sum_range_reflect]
      apply Finset.sum_congr rfl
      intro j hj
      have hj' : j < n := Finset.mem_range.mp hj
      have hsub : n - 1 - (n - 1 - j) = j := by omega
      rw [hsub]
    rw [hreindex]
    calc
      (∑ j ∈ Finset.range n, ρ ^ j * v (n - 1 - j))
          ≤ ∑ j ∈ Finset.range n, ρ ^ j * V := by
            apply Finset.sum_le_sum
            intro j _
            exact mul_le_mul_of_nonneg_left (hv _) (pow_nonneg hρ₀ j)
      _ = V * (∑ j ∈ Finset.range n, ρ ^ j) := by
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl
            intro j _
            ring
  have hgeom : (1 - ρ) * (∑ j ∈ Finset.range n, ρ ^ j) = 1 - ρ ^ n :=
    Contractive.geom_sum_one_sub ρ n
  have hgeom_le : (∑ j ∈ Finset.range n, ρ ^ j) ≤ 1 / (1 - ρ) := by
    have hnonneg : 0 ≤ ∑ j ∈ Finset.range n, ρ ^ j := by
      apply Finset.sum_nonneg
      intro j _
      exact pow_nonneg hρ₀ j
    have h1 : (1 - ρ) * (∑ j ∈ Finset.range n, ρ ^ j) ≤ 1 := by
      rw [hgeom]
      have hpow : 0 ≤ ρ ^ n := pow_nonneg hρ₀ n
      linarith
    exact (le_div_iff₀ hden).mpr (by simpa [mul_comm] using h1)
  have hmain := conditional_second_moment_bound m v ρ M0 hρ₀ hρ₁ hv0 hm0 hstep n
  calc
    m n ≤ ρ ^ n * M0 + (∑ j ∈ Finset.range n, ρ ^ (n - 1 - j) * v j) := hmain
    _ ≤ ρ ^ n * M0 + V * (∑ j ∈ Finset.range n, ρ ^ j) := by
          exact add_le_add le_rfl hsum
    _ ≤ ρ ^ n * M0 + V * (1 / (1 - ρ)) := by
          exact add_le_add le_rfl (mul_le_mul_of_nonneg_left hgeom_le hV)
    _ = ρ ^ n * M0 + V / (1 - ρ) := by ring

/-- 时滞误差递推的一致不变界：`e_{n+1}≤q e_n+η e_{k_n}+R`，`k_n≤n`。
    若 q,η≥0 且 q+η<1，取 M≥max(M0,R/(1-q-η))，则所有 e_n≤M。
    这是 delay-independent 的充分小增益；不给出最优延迟裕度或收敛速度。 -/
theorem delayed_recurrence_bounded (e : ℕ → ℝ) (k : ℕ → ℕ)
    (q η R M0 : ℝ) (hq : 0 ≤ q) (hη : 0 ≤ η) (hsum : q + η < 1)
    (hR : 0 ≤ R) (hk : ∀ n, k n ≤ n) (he0 : e 0 ≤ M0)
    (hstep : ∀ n, e (n + 1) ≤ q * e n + η * e (k n) + R) :
    ∀ M, M0 ≤ M → R / (1 - q - η) ≤ M → ∀ n, e n ≤ M := by
  intro M hM0 hRM n
  have hden : 0 < 1 - q - η := by linarith
  have hQM : (q + η) * M + R ≤ M := by
    have hmul : R ≤ (1 - q - η) * M := by
      have := (div_le_iff₀ hden).mp hRM
      simpa [mul_comm] using this
    nlinarith
  induction n using Nat.strong_induction_on with
  | ind n ih =>
      cases n with
      | zero => exact he0.trans hM0
      | succ n =>
          have hprev : e n ≤ M := ih n (by omega)
          have hkn : k n ≤ n := hk n
          have hdelayed : e (k n) ≤ M := ih (k n) (lt_of_le_of_lt hkn (Nat.lt_succ_self n))
          calc
            e (n + 1) ≤ q * e n + η * e (k n) + R := hstep n
            _ ≤ q * M + η * M + R := by
                  exact add_le_add
                    (add_le_add (mul_le_mul_of_nonneg_left hprev hq)
                      (mul_le_mul_of_nonneg_left hdelayed hη)) le_rfl
            _ = (q + η) * M + R := by ring
            _ ≤ M := hQM

/-- 现实误差的三项分解：内部跟踪误差 + 模型/现实参考缺口 + 观测误差。 -/
theorem reality_error_three_way (z zStar y yStar : Z) :
    ‖z - y‖ ≤ ‖z - zStar‖ + ‖zStar - yStar‖ + ‖yStar - y‖ := by
  calc
    ‖z - y‖ = ‖(z - zStar) + (zStar - yStar) + (yStar - y)‖ := by abel_nf
    _ ≤ ‖(z - zStar) + (zStar - yStar)‖ + ‖yStar - y‖ := norm_add_le _ _
    _ ≤ ‖z - zStar‖ + ‖zStar - yStar‖ + ‖yStar - y‖ := by
          exact add_le_add (norm_add_le _ _) le_rfl

end Feedback

end TimeVaryingPSCO
