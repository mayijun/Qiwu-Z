import Mathlib
import LeanMath.Reasoning.SptDetailResidual

/-!
# Source usage、encoder 半可逆与 base/fiber 几何（L-SI-*）

本文件形式化 §9（source usage 的几何/半可逆推导）中可直接形式化的核心命题：

- `SourceSemiInverse`（L-SI-*）：
  - L-SI-1：严格右逆（半可逆）⇒ `T := E∘D` 在 base 上恒等，并且是 base 等距；
  - L-SI-2：近似半可逆的误差夹逼
    `|d(T(b_s,r),T(b_{s'},r)) - d(b_s,b_{s'})| ≤ 2ε`；只使用度量空间的三角不等式，
    因此对任意弯曲 base（黎曼测地距离是度量）同样成立；
  - L-SI-3：base 无位移 `d(b_s,b_{s'}) = 0` ⇒ `T` 的源差 ≤ 2ε（decoder 不可制造源差异）；
  - L-SI-4：可检测性阈值 `2ε < d(b_s,b_{s'})` ⇒ `T` 的源差严格为正；
  - L-SI-5：理想半可逆下，同一 base 的不同 fiber 细节不改变语义读出（fiber 不泄漏进 base）；
  - L-SI-6：理想半可逆下语义读出等价于 base 相等（`T(b,r)=T(b',r') ↔ b=b'`）；
  - L-SI-7：垂直注入（只改 fiber 坐标）不改变 base 投影与到语义纤维距离（product 模型）；
  - L-SI-8：源使用 SNR 阈值等价式 `√(ε_sem²+σ_det²) < D ↔ 1 < SNR`；
  - `Threshold`（L-SI-10..15）：§9.5 合成阈值推导的 Lean 版本：
    充分可检测（L-SI-10）、不可检测（L-SI-11）、SNR margin 等价（L-SI-12）、
    SNR 形式充分/必要条件（L-SI-13/14）、零误差极限等距（L-SI-15），
    并定义 `threshold` / `sourceSNR`；
  - `Expected`（L-SI-16）：§9.5 的期望版（Bochner 积分）夹逼，
    只需 `ε` 控制两个往返误差的积分均值即可得到期望语义源差的同型上下界。

边界：信息等式 `I(S;Y)=I(S;Z)` 依赖有限/测度论的条件独立与互信息链式法则
（参见 `LeanMath.InfoTheory.DataProcessing` 的有限 DPI 能力边界与
`ConditionalDPI.lean`），本文件未形式化；这里只覆盖半可逆的度量/可检测性/几何核心。
-/

namespace SourceSemiInverse

section SemiInverse

variable {B M F : Type*} [PseudoMetricSpace B]

/-- `T := E ∘ D`：decoder 生成后再由 encoder 读出的语义 base 往返映射。 -/
def roundtrip (E : M → B) (D : B → F → M) (b : B) (r : F) : B :=
  E (D b r)

/-- L-SI-1：严格右逆（理想半可逆）`E (D b r) = b` 给出 `T` 在 base 上恒等，
且 `T` 在 base 上是等距：`d(T(b,r), T(b',r')) = d(b,b')`。 -/
theorem L_SI_1_exact_right_inverse (E : M → B) (D : B → F → M)
    (h : ∀ b r, E (D b r) = b) (b b' : B) (r r' : F) :
    roundtrip E D b r = b ∧
      dist (roundtrip E D b r) (roundtrip E D b' r') = dist b b' := by
  constructor
  · exact h b r
  · simp [roundtrip, h b r, h b' r']

/-- L-SI-2（近似半可逆误差夹逼）：若 `T` 往返误差不超过 `ε`（逐点或逐样本），
则对同一 fiber 噪声 `r` 下的 own/donor base `b, b'`，
`d(b,b') - 2ε ≤ d(T(b,r),T(b',r)) ≤ d(b,b') + 2ε`。
证明只用度量空间三角不等式，对弯曲 base 的测地距离同样成立。 -/
theorem L_SI_2_squeeze (E : M → B) (D : B → F → M) (ε : ℝ)
    (h : ∀ b r, dist (E (D b r)) b ≤ ε)
    (b b' : B) (r : F) :
    dist b b' - 2 * ε ≤ dist (roundtrip E D b r) (roundtrip E D b' r) ∧
      dist (roundtrip E D b r) (roundtrip E D b' r) ≤ dist b b' + 2 * ε := by
  constructor
  · have h1 : dist b (E (D b r)) ≤ ε := by
      rw [dist_comm]
      exact h b r
    have h2 : dist (E (D b' r)) b' ≤ ε := h b' r
    have ht1 : dist b b' ≤ dist b (E (D b r)) + dist (E (D b r)) b' :=
      dist_triangle _ _ _
    have ht2 : dist (E (D b r)) b' ≤
        dist (E (D b r)) (E (D b' r)) + dist (E (D b' r)) b' :=
      dist_triangle _ _ _
    dsimp [roundtrip]
    linarith
  · have h1 : dist (E (D b r)) b ≤ ε := h b r
    have h2 : dist b' (E (D b' r)) ≤ ε := by
      rw [dist_comm]
      exact h b' r
    have ht1 : dist (E (D b r)) (E (D b' r)) ≤
        dist (E (D b r)) b + dist b (E (D b' r)) :=
      dist_triangle _ _ _
    have ht2 : dist b (E (D b' r)) ≤ dist b b' + dist b' (E (D b' r)) :=
      dist_triangle _ _ _
    dsimp [roundtrip]
    linarith

/-- L-SI-3（不可制造源差异）：若 own/donor 的 base 差为零（`d(b,b')=0`），
则 `T` 输出端源差至多 `2ε`，decoder 不能凭空制造 source usage。 -/
theorem L_SI_3_no_materialize (E : M → B) (D : B → F → M) (ε : ℝ)
    (h : ∀ b r, dist (E (D b r)) b ≤ ε)
    (b b' : B) (r : F) (hzero : dist b b' = 0) :
    dist (roundtrip E D b r) (roundtrip E D b' r) ≤ 2 * ε := by
  have hs := (L_SI_2_squeeze E D ε h b b' r).2
  rw [hzero] at hs
  linarith

/-- L-SI-4（可检测性阈值）：若 base 位移超过两倍往返误差 `2ε < d(b,b')`，
则 `T` 输出端源差严格为正（source usage 可被读出）。 -/
theorem L_SI_4_detectable (E : M → B) (D : B → F → M) (ε : ℝ)
    (h : ∀ b r, dist (E (D b r)) b ≤ ε)
    (b b' : B) (r : F) (hbig : 2 * ε < dist b b') :
    0 < dist (roundtrip E D b r) (roundtrip E D b' r) := by
  have hs := (L_SI_2_squeeze E D ε h b b' r).1
  linarith

/-- L-SI-5（fiber 不泄漏进 base）：理想半可逆下，同一 base 的任意两细节
`r, r'` 的语义读出相同、读出距离为 0。 -/
theorem L_SI_5_fiber_no_leak (E : M → B) (D : B → F → M)
    (h : ∀ b r, E (D b r) = b) (b : B) (r r' : F) :
    roundtrip E D b r = roundtrip E D b r' ∧
      dist (roundtrip E D b r) (roundtrip E D b r') = 0 := by
  constructor
  · simp [roundtrip, h]
  · simp [roundtrip, h]

omit [PseudoMetricSpace B] in
/-- L-SI-6（读出等价于 base 相等）：理想半可逆下，
`T(b,r) = T(b',r') ↔ b = b'`：fiber 细节/不同噪声不改变语义读出。 -/
theorem L_SI_6_indistinguishability_iff (E : M → B) (D : B → F → M)
    (h : ∀ b r, E (D b r) = b) (b b' : B) (r r' : F) :
    roundtrip E D b r = roundtrip E D b' r' ↔ b = b' := by
  simp [roundtrip, h]

/-- L-SI-9（近似半可逆下 fiber 变化的读出界）：若两样本 base 相同
（`d(b,b')=0`）而 fiber 可以不同，则语义读出差 ≤ `2ε`，即细节泄漏进 base
至多为往返误差两倍。 -/
theorem L_SI_9_fiber_variation_bound (E : M → B) (D : B → F → M) (ε : ℝ)
    (h : ∀ b r, dist (E (D b r)) b ≤ ε)
    (b b' : B) (r r' : F) (hzero : dist b b' = 0) :
    dist (roundtrip E D b r) (roundtrip E D b' r') ≤ 2 * ε := by
  have h1 : dist (E (D b r)) b ≤ ε := h b r
  have h3 : dist b' (E (D b' r')) ≤ ε := by
    rw [dist_comm]
    exact h b' r'
  have ht1 : dist (E (D b r)) (E (D b' r')) ≤
      dist (E (D b r)) b + dist b (E (D b' r')) := dist_triangle _ _ _
  have ht2 : dist b (E (D b' r')) ≤ dist b b' + dist b' (E (D b' r')) :=
    dist_triangle _ _ _
  dsimp [roundtrip]
  linarith

end SemiInverse

section VerticalInjection

/-- L-SI-7（垂直注入保持 base）：在 product 模型 `(b, r) ∈ ℝ × ℝ` 中，
只在 fiber 坐标上加 `v` 不改变到语义纤维 `{(zstar,s)}` 的平方距离（仍只由
base 投影 `b` 决定）；即 `z_dec = z + (0, v)` 不移动语义 base。 -/
theorem L_SI_7_vertical_injection_preserves_fiber_distance (b r v zstar : ℝ) :
    SptDetailResidual.sqDistToFiber (b, r + v) zstar =
        SptDetailResidual.sqDistToFiber (b, r) zstar ∧
      SptDetailResidual.sqDistToFiber (b, r + v) zstar = (b - zstar) ^ 2 := by
  constructor
  · rw [SptDetailResidual.L_DR_sqDistToFiber_eq_base b (r + v) zstar,
      SptDetailResidual.L_DR_sqDistToFiber_eq_base b r zstar]
  · exact SptDetailResidual.L_DR_sqDistToFiber_eq_base b (r + v) zstar

end VerticalInjection

section SNR

/-- L-SI-8（源使用 SNR 阈值）：当 `ε_sem² + σ_det² > 0` 时，
`√(ε_sem² + σ_det²) < D` 等价于 `1 < D / √(ε_sem² + σ_det²)`；
即源可检测的几何信噪比条件。 -/
theorem L_SI_8_snr_threshold (D ε σ : ℝ)
    (hden : 0 < ε ^ 2 + σ ^ 2) :
    Real.sqrt (ε ^ 2 + σ ^ 2) < D ↔
      1 < D / Real.sqrt (ε ^ 2 + σ ^ 2) := by
  have hpos : 0 < Real.sqrt (ε ^ 2 + σ ^ 2) := Real.sqrt_pos.mpr hden
  rw [lt_div_iff₀ hpos]
  simp

end SNR

section Threshold

variable {B M F : Type*} [PseudoMetricSpace B]

/-- 源使用检测门限 `s := √(ε_sem² + σ_det²)`。 -/
noncomputable def threshold (εsem σdet : ℝ) : ℝ :=
  Real.sqrt (εsem ^ 2 + σdet ^ 2)

/-- 源使用几何信噪比 `SNR_s := D_s / s`。 -/
noncomputable def sourceSNR (D_s s : ℝ) : ℝ := D_s / s

/-- L-SI-10（充分可检测，base 形式）：若 `D_s > s + 2ε`，
则输出语义读出源差 `M > s`。 -/
theorem L_SI_10_sufficient_detect (E : M → B) (D : B → F → M) (ε : ℝ)
    (h : ∀ b r, dist (E (D b r)) b ≤ ε)
    (s : ℝ) (b b' : B) (r : F) (hbig : s + 2 * ε < dist b b') :
    s < dist (roundtrip E D b r) (roundtrip E D b' r) := by
  have hsl := (L_SI_2_squeeze E D ε h b b' r).1
  linarith

/-- L-SI-11（不可检测，base 形式）：若 `D_s ≤ s - 2ε`，
则输出语义读出源差 `M ≤ s`，decoder 无法制造可检测源差。 -/
theorem L_SI_11_non_detectable (E : M → B) (D : B → F → M) (ε : ℝ)
    (h : ∀ b r, dist (E (D b r)) b ≤ ε)
    (s : ℝ) (b b' : B) (r : F) (hsmall : dist b b' ≤ s - 2 * ε) :
    dist (roundtrip E D b r) (roundtrip E D b' r) ≤ s := by
  have hsu := (L_SI_2_squeeze E D ε h b b' r).2
  linarith

/-- L-SI-12（SNR 阈值等价）：对 `s > 0`，
`D_s > s + 2ε ↔ 1 + 2ε/s < D_s/s`。 -/
theorem L_SI_12_snr_margin_iff (D_s ε s : ℝ) (hs : 0 < s) :
    s + 2 * ε < D_s ↔ 1 + 2 * ε / s < D_s / s := by
  have hsne : s ≠ 0 := ne_of_gt hs
  have h1 : 1 + 2 * ε / s = (s + 2 * ε) / s := by
    field_simp [hsne]
  rw [h1]
  exact (div_lt_div_iff_of_pos_right hs).symm

/-- L-SI-13（充分条件，SNR 形式）：`1 + 2ε/s < D_s/s` ⇒ `M > s`。 -/
theorem L_SI_13_snr_sufficient_detect (E : M → B) (D : B → F → M) (ε s : ℝ)
    (hs : 0 < s) (h : ∀ b r, dist (E (D b r)) b ≤ ε)
    (b b' : B) (r : F) (hbig : 1 + 2 * ε / s < dist b b' / s) :
    s < dist (roundtrip E D b r) (roundtrip E D b' r) := by
  have hbase : s + 2 * ε < dist b b' :=
    (L_SI_12_snr_margin_iff (dist b b') ε s hs).mpr hbig
  exact L_SI_10_sufficient_detect E D ε h s b b' r hbase

/-- L-SI-14（必要条件，SNR 形式）：若可检测 `M > s`，则
`D_s > s - 2ε` 且 `1 - 2ε/s < D_s/s`。 -/
theorem L_SI_14_snr_necessary_detect (E : M → B) (D : B → F → M) (ε s : ℝ)
    (hs : 0 < s) (h : ∀ b r, dist (E (D b r)) b ≤ ε)
    (b b' : B) (r : F)
    (hdet : s < dist (roundtrip E D b r) (roundtrip E D b' r)) :
    s - 2 * ε < dist b b' ∧ 1 - 2 * ε / s < dist b b' / s := by
  have hup := (L_SI_2_squeeze E D ε h b b' r).2
  have hD : s - 2 * ε < dist b b' := by
    linarith
  constructor
  · exact hD
  · have hsne : s ≠ 0 := ne_of_gt hs
    have h1 : 1 - 2 * ε / s = (s - 2 * ε) / s := by
      field_simp [hsne]
    rw [h1]
    exact (div_lt_div_iff_of_pos_right hs).mpr hD

/-- L-SI-15（零误差极限）：若往返误差为 0（`ε = 0` 精确半可逆），
则 `M = D_s`，源差无损传递到输出语义读出。 -/
theorem L_SI_15_zero_error_isometry (E : M → B) (D : B → F → M)
    (h : ∀ b r, dist (E (D b r)) b ≤ 0)
    (b b' : B) (r : F) :
    dist (roundtrip E D b r) (roundtrip E D b' r) = dist b b' := by
  have hl := (L_SI_2_squeeze E D 0 h b b' r).1
  have hu := (L_SI_2_squeeze E D 0 h b b' r).2
  linarith

end Threshold

section Expected

open MeasureTheory

variable {B M F : Type*} [PseudoMetricSpace B] [MeasurableSpace F]

/-- L-SI-16（期望版夹逼）：在概率空间上的 fiber 噪声 `μ` 下，若两分支的
逐点往返误差各自可积且积分均值不超过 `ε`，则可积的输出语义源差 `M` 满足
`D_s - 2ε ≤ ∫ M dμ ≤ D_s + 2ε`。这是把 §9.5 的 L-SI-2 从点态推广到
期望（Bochner 积分）的版本；`L²` 误差界经 Jensen 给出 `L¹` 误差界后可套用。 -/
theorem L_SI_16_expected_squeeze
    (E : M → B) (D : B → F → M) (μ : Measure F) [IsProbabilityMeasure μ]
    (ε : ℝ) (b b' : B)
    (h1 : Integrable (fun r => dist (E (D b r)) b) μ)
    (h2 : Integrable (fun r => dist (E (D b' r)) b') μ)
    (hM : Integrable (fun r => dist (E (D b r)) (E (D b' r))) μ)
    (h1_le : ∫ r, dist (E (D b r)) b ∂μ ≤ ε)
    (h2_le : ∫ r, dist (E (D b' r)) b' ∂μ ≤ ε) :
    dist b b' - 2 * ε ≤ ∫ r, dist (E (D b r)) (E (D b' r)) ∂μ ∧
      ∫ r, dist (E (D b r)) (E (D b' r)) ∂μ ≤ dist b b' + 2 * ε := by
  have h1' : Integrable (fun r => dist b (E (D b r))) μ :=
    h1.congr (Filter.Eventually.of_forall fun r => dist_comm _ _)
  have h2' : Integrable (fun r => dist b' (E (D b' r))) μ :=
    h2.congr (Filter.Eventually.of_forall fun r => dist_comm _ _)
  have h1int : ∫ r, dist b (E (D b r)) ∂μ = ∫ r, dist (E (D b r)) b ∂μ := by
    apply integral_congr_ae
    filter_upwards with r
    exact dist_comm _ _
  have h2int : ∫ r, dist b' (E (D b' r)) ∂μ = ∫ r, dist (E (D b' r)) b' ∂μ := by
    apply integral_congr_ae
    filter_upwards with r
    exact dist_comm _ _
  have hM' : Integrable (fun r => dist (E (D b' r)) (E (D b r))) μ :=
    hM.congr (Filter.Eventually.of_forall fun r => dist_comm _ _)
  have hMint : ∫ r, dist (E (D b' r)) (E (D b r)) ∂μ =
      ∫ r, dist (E (D b r)) (E (D b' r)) ∂μ := by
    apply integral_congr_ae
    filter_upwards with r
    exact dist_comm _ _
  constructor
  · -- 下界：对每点用 b → E(D b r) → E(D b' r) → b' 的三角不等式链再积分
    have hmono : (fun _ : F => dist b b') ≤
        fun r => dist b (E (D b r)) +
          (dist (E (D b' r)) (E (D b r)) + dist (E (D b' r)) b') := by
      intro r
      have ht1 : dist b b' ≤ dist b (E (D b r)) + dist (E (D b r)) b' :=
        dist_triangle _ _ _
      have ht2 : dist (E (D b r)) b' ≤
          dist (E (D b r)) (E (D b' r)) + dist (E (D b' r)) b' :=
        dist_triangle _ _ _
      have ht3 : dist (E (D b r)) (E (D b' r)) =
          dist (E (D b' r)) (E (D b r)) := dist_comm _ _
      linarith
    have hg : Integrable (fun r => dist b (E (D b r)) +
        (dist (E (D b' r)) (E (D b r)) + dist (E (D b' r)) b')) μ :=
      h1'.add (hM'.add h2)
    have hint := integral_mono (integrable_const (dist b b')) hg hmono
    have hconst : ∫ _ : F, dist b b' ∂μ = dist b b' := by
      rw [integral_const]
      simp [Measure.real, IsProbabilityMeasure.measure_univ]
    rw [hconst] at hint
    have h2sum : Integrable (fun r : F =>
        dist (E (D b' r)) (E (D b r)) + dist (E (D b' r)) b') μ :=
      hM'.add h2
    have hsplit : ∫ r, (dist b (E (D b r)) +
        (dist (E (D b' r)) (E (D b r)) + dist (E (D b' r)) b')) ∂μ =
        ∫ r, dist b (E (D b r)) ∂μ +
          (∫ r, dist (E (D b' r)) (E (D b r)) ∂μ +
            ∫ r, dist (E (D b' r)) b' ∂μ) := by
      rw [integral_add h1' h2sum, integral_add hM' h2]
    rw [hsplit] at hint
    rw [h1int, hMint, ← h2int] at hint
    linarith
  · -- 上界：对每点用 E(D b r) → b → b' → E(D b' r) 的三角不等式链再积分
    have hmono : (fun r => dist (E (D b r)) (E (D b' r))) ≤
        fun r => (dist (E (D b r)) b + dist b b') + dist b' (E (D b' r)) := by
      intro r
      have ht1 : dist (E (D b r)) (E (D b' r)) ≤
          dist (E (D b r)) b + dist b (E (D b' r)) := dist_triangle _ _ _
      have ht2 : dist b (E (D b' r)) ≤ dist b b' + dist b' (E (D b' r)) :=
        dist_triangle _ _ _
      linarith
    have hg : Integrable (fun r => (dist (E (D b r)) b + dist b b') +
        dist b' (E (D b' r))) μ :=
      (h1.add (integrable_const (dist b b'))).add h2'
    have hint := integral_mono hM hg hmono
    have hconst : ∫ _ : F, dist b b' ∂μ = dist b b' := by
      rw [integral_const]
      simp [Measure.real, IsProbabilityMeasure.measure_univ]
    have h1c : Integrable (fun r : F =>
        dist (E (D b r)) b + dist b b') μ :=
      h1.add (integrable_const (dist b b'))
    have hsplit : ∫ r, (dist (E (D b r)) b + dist b b') +
        dist b' (E (D b' r)) ∂μ =
        (∫ r, dist (E (D b r)) b ∂μ + dist b b') +
          ∫ r, dist b' (E (D b' r)) ∂μ := by
      rw [integral_add h1c h2', integral_add h1 (integrable_const (dist b b')), hconst]
    rw [hsplit, h2int] at hint
    linarith

end Expected

end SourceSemiInverse
