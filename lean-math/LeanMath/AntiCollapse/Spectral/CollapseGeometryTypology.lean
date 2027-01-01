import Mathlib

/-!
# 参与率塌缩的类型学：几何塌缩 vs 信息塌缩（DEV §2.2.346）

对应 `math/dev.md` §2.2.346。本文件只形式化有限实数代数与显式有限样本见证，用来区分：

* **几何塌缩（好）**：表示低秩/低 PR，但保留潜变量信息（标量情形线性解码
  `R² = 1`，表示是潜变量的非零标量倍）；
* **信息塌缩（坏）**：常值表示（能量为 0、无解码增益；Lean 全定义除法下 PR
  读数记作 0，但数学上 PR 为 0/0 未定义，必须用正能量守卫）或各向同性噪声
  （PR 取最大值、任意线性读数对潜变量 `R² = 0`）。

核心定义：
* 谱参与率 `pr lam = (∑ λ_i)² / ∑ λ_i²`；
* 样本内积 `inner s z = ∑ s_i z_i`、能量 `energy z = ∑ z_i²`；
* 标量线性解码 `R²`：中心化样本上 `decodeR2 s z = (inner s z)² / (energy s · energy z)`，
  由 `ols_minimizer_identity` 证明它等于 `1 - min_a energy (s - a z) / energy s`；
* 标量表示谱 `spec1 E : Fin 1 → ℝ`（标量码在正能量时 PR 恒为 1）。

形式化定理（对应推导 §3）：
1. `pr_ge_one`、`pr_le_card`、`pr_le_support`、`pr_eq_one_of_single_positive`、
   `pr_scalar`、`pr_two_isotropic`：非负谱且迹正时 `1 ≤ PR ≤ 支撑大小 ≤ d`；
   单正坐标/标量码 `PR = 1`；两等坐标 `PR = 2`。
2. `pr_scale_invariant`、`amplitude_invisible`、`pr_zero_value`：PR 对正尺度不变，
   存在使总方差任意小而 PR 不变的路径（幅度塌缩不可见）；零谱在 Lean 全定义
   除法下读数 0，故必须显式要求迹/能量为正。
3. `ols_residual_expand`、`ols_minimizer_identity`、`ols_min_residual_le`、
   `ols_at_minimizer`、`decodeR2_eq_one_sub_resid`、`decodeR2_bounds`：
   标量 OLS 残差恒等式、最小残差与 `0 ≤ R² ≤ 1`。
4. `decodeR2_eq_one_iff`、`decodeR2_self`、`decodeR2_eq_zero_of_inner_zero`、
   `decodeR2_symm`：`R² = 1` 当且仅当表示码是潜变量的非零标量倍（低秩+完全
   可解码 ⟺ 潜几何）；与潜变量正交时 `R² = 0`。
5. `good_satisfies_certificate`、`constant_not_certificate`、
   `orthogonal_noise_not_certificate`：联合证书 `GeometryCollapseCert`
   （能量正 + `R² = 1` + 标量谱 `PR = 1`）接受几何塌缩、拒绝常值与噪声塌缩。
6. `witness_same_pr_same_energy_diff_decode`、`pr_only_cannot_separate`：
   四样本见证中好/坏表示具有相同 PR 与相同能量，却 `R²` 分别为 1 与 0；
   任何只依赖 PR 的判别函数都不能把两者分开。
7. `constant_no_decoder_gain`、`constant_looks_low_pr`：常值表示无任何线性解码
   增益，且无能量守卫时 PR 读数会误判为“极低秩”。
8. `isotropic_noise_gram_diag`、`isotropic_noise_all_linear_readouts_fail`：
   二维各向同性噪声 Gram 为 `diag(4,4)`（协方差 `diag(1,1)`，抽象谱 PR = 2），
   但任意线性读数对潜变量正交、`R² = 0`（高 PR 不等于有信息）。

**不形式化**：矩阵特征值到谱向量的对角化一般理论（见证里的 Gram 为对角阵，
谱由直接计算给出）、有限样本估计器/置信区间、NC1/margin、留出组合 OOD 泛化、
优化收敛、反塌缩损失及任何训练/GPU 收益。多模态/多分区对齐只覆盖标量码情形
（`decodeR2` 也等于两个秩一方向夹角的余弦平方）。
-/

namespace CollapseGeometryTypology

open Finset BigOperators

noncomputable section

/-- 谱参与率 `PR = (∑ λ_i)² / ∑ λ_i²`。 -/
def pr {d : ℕ} (lam : Fin d → ℝ) : ℝ :=
  (∑ i, lam i) ^ 2 / ∑ i, (lam i) ^ 2

/-- 标量表示的谱向量 `spec1 E`（单特征值 `E`）。 -/
def spec1 (E : ℝ) : Fin 1 → ℝ := fun _ => E

/-- 样本内积 `⟨s, z⟩ = ∑ s_i z_i`。 -/
def inner {n : ℕ} (s z : Fin n → ℝ) : ℝ := ∑ i, s i * z i

/-- 样本能量 `‖z‖² = ∑ z_i²`。 -/
def energy {n : ℕ} (z : Fin n → ℝ) : ℝ := ∑ i, (z i) ^ 2

/-- 标量线性解码 `R²`（中心化样本上的 OLS `R²`，等于余弦平方）。 -/
def decodeR2 {n : ℕ} (s z : Fin n → ℝ) : ℝ :=
  (inner s z) ^ 2 / (energy s * energy z)

/-- 联合“几何塌缩”证书（标量码）：能量正 + 完美线性可解码 + 标量谱 PR = 1。 -/
def GeometryCollapseCert {n : ℕ} (s z : Fin n → ℝ) : Prop :=
  0 < energy s ∧ 0 < energy z ∧ decodeR2 s z = 1 ∧ pr (spec1 (energy z)) = 1

/-! ## 1. 参与率的基本谱界与尺度性质 -/

lemma sumSq_pos_of_sum_pos {d : ℕ} (lam : Fin d → ℝ)
    (hT : 0 < ∑ i, lam i) : 0 < ∑ i, (lam i) ^ 2 := by
  by_contra h
  have hS : ∑ i, (lam i) ^ 2 ≤ 0 := le_of_not_gt h
  have hnn : 0 ≤ ∑ i, (lam i) ^ 2 :=
    Finset.sum_nonneg (fun i _ => sq_nonneg (lam i))
  have h0 : ∑ i, (lam i) ^ 2 = 0 := le_antisymm hS hnn
  have hall : ∀ i, lam i = 0 := by
    intro i
    have hi := (Finset.sum_eq_zero_iff_of_nonneg
      (fun j _ => sq_nonneg (lam j))).mp h0 i (Finset.mem_univ i)
    exact sq_eq_zero_iff.mp hi
  have hT0 : ∑ i, lam i = 0 := by
    simp [hall]
  linarith

/-- 非负谱且迹正：`PR ≥ 1`。 -/
theorem pr_ge_one {d : ℕ} (lam : Fin d → ℝ) (hnonneg : ∀ i, 0 ≤ lam i)
    (hT : 0 < ∑ i, lam i) : 1 ≤ pr lam := by
  have hS : 0 < ∑ i, (lam i) ^ 2 := sumSq_pos_of_sum_pos lam hT
  unfold pr
  rw [le_div_iff₀ hS]
  have h := Finset.sum_sq_le_sq_sum_of_nonneg
    (s := Finset.univ) (f := lam) (fun i _ => hnonneg i)
  nlinarith

/-- 迹正时 `PR ≤ d`（任意实数谱，Cauchy–Schwarz 上界）。 -/
theorem pr_le_card {d : ℕ} (_hd : 0 < d) (lam : Fin d → ℝ)
    (hT : 0 < ∑ i, lam i) : pr lam ≤ (d : ℝ) := by
  have hS : 0 < ∑ i, (lam i) ^ 2 := sumSq_pos_of_sum_pos lam hT
  unfold pr
  rw [div_le_iff₀ hS]
  have h := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := lam)
  simpa using h

/-- 非负谱：`PR` 不超过正谱坐标数（有效支撑秩上界）。 -/
theorem pr_le_support {d : ℕ} (lam : Fin d → ℝ) (hnonneg : ∀ i, 0 ≤ lam i)
    (hT : 0 < ∑ i, lam i) :
    pr lam ≤ ((Finset.univ.filter (fun i => 0 < lam i)).card : ℝ) := by
  set P := Finset.univ.filter (fun i => 0 < lam i) with hP
  have hsum_eq : ∑ i, lam i = ∑ i ∈ P, lam i := by
    symm
    apply Finset.sum_subset
    · intro i _; simp
    · intro i _ hnot
      simp only [hP, Finset.mem_filter, Finset.mem_univ, true_and, not_lt] at hnot
      exact le_antisymm hnot (hnonneg i)
  have hsq_eq : ∑ i, (lam i) ^ 2 = ∑ i ∈ P, (lam i) ^ 2 := by
    symm
    apply Finset.sum_subset
    · intro i _; simp
    · intro i _ hnot
      simp only [hP, Finset.mem_filter, Finset.mem_univ, true_and, not_lt] at hnot
      have hzero : lam i = 0 := le_antisymm hnot (hnonneg i)
      rw [hzero]
      ring
  have hS : 0 < ∑ i, (lam i) ^ 2 := sumSq_pos_of_sum_pos lam hT
  have hPpos : 0 < P.card := by
    by_contra hcard
    have hcard0 : P.card = 0 := Nat.eq_zero_of_not_pos hcard
    have hPempty : P = ∅ := Finset.card_eq_zero.mp hcard0
    have hsum0 : ∑ i ∈ P, lam i = 0 := by simp [hPempty]
    rw [hsum_eq, hsum0] at hT
    exact lt_irrefl _ hT
  have hS' : 0 < ∑ i ∈ P, (lam i) ^ 2 := by
    rwa [← hsq_eq]
  unfold pr
  rw [hsum_eq, hsq_eq, div_le_iff₀ hS']
  have hcs := sq_sum_le_card_mul_sum_sq (s := P) (f := lam)
  simpa using hcs

/-- 非负谱有唯一正坐标时 `PR = 1`（秩一塌缩）。 -/
theorem pr_eq_one_of_single_positive {d : ℕ} (lam : Fin d → ℝ)
    (_hnonneg : ∀ i, 0 ≤ lam i) (hT : 0 < ∑ i, lam i)
    (i0 : Fin d) (hzero : ∀ i, i ≠ i0 → lam i = 0) : pr lam = 1 := by
  have hsum : ∑ i, lam i = lam i0 := by
    rw [Finset.sum_eq_single i0]
    · intro i _ hi; exact hzero i hi
    · intro h; exact (h (Finset.mem_univ i0)).elim
  have hsq : ∑ i, (lam i) ^ 2 = (lam i0) ^ 2 := by
    rw [Finset.sum_eq_single i0]
    · intro i _ hi; rw [hzero i hi]; ring
    · intro h; exact (h (Finset.mem_univ i0)).elim
  have hpos : 0 < lam i0 := by
    rw [hsum] at hT; exact hT
  unfold pr
  rw [hsum, hsq]
  exact div_self (pow_ne_zero 2 (ne_of_gt hpos))

/-- 标量码正谱的 `PR` 恒为 1。 -/
theorem pr_scalar (E : ℝ) (hE : 0 < E) : pr (spec1 E) = 1 := by
  have h := pr_eq_one_of_single_positive (d := 1) (spec1 E)
    (fun i => by
      fin_cases i
      exact hE.le)
    (by simpa [spec1] using hE)
    (0 : Fin 1)
    (fun i hi => absurd (Subsingleton.elim i 0) hi)
  simpa using h

/-- 两等权重谱（各向同性二维）`PR = 2`。 -/
theorem pr_two_isotropic : pr (fun _ : Fin 2 => (1 : ℝ)) = 2 := by
  unfold pr
  norm_num [Fin.sum_univ_two]

/-- `PR` 对正尺度不变：沿正比例缩放谱，读数不变。 -/
theorem pr_scale_invariant {d : ℕ} (lam : Fin d → ℝ) {c : ℝ} (hc : c ≠ 0) :
    pr (fun i => c * lam i) = pr lam := by
  have hsum : ∑ i, c * lam i = c * ∑ i, lam i := by
    exact (Finset.mul_sum Finset.univ lam c).symm
  have hsq : ∑ i, (c * lam i) ^ 2 = c ^ 2 * ∑ i, (lam i) ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  unfold pr
  rw [hsum, hsq]
  by_cases hQ : ∑ i, (lam i) ^ 2 = 0
  · have hall : ∀ i, lam i = 0 := by
      intro i
      have hi := (Finset.sum_eq_zero_iff_of_nonneg
        (fun j _ => sq_nonneg (lam j))).mp hQ i (Finset.mem_univ i)
      exact sq_eq_zero_iff.mp hi
    have hT : ∑ i, lam i = 0 := by simp [hall]
    simp [hQ, hT]
  · have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 hc
    have hQ' : c ^ 2 * ∑ i, (lam i) ^ 2 ≠ 0 := mul_ne_zero hc2 hQ
    field_simp [hQ, hQ']

/-- 零谱在 Lean 全定义除法下读数 0（数学上为 0/0 未定义，必须加迹正守卫）。 -/
theorem pr_zero_value {d : ℕ} : pr (fun _ : Fin d => (0 : ℝ)) = 0 := by
  unfold pr
  simp

/-- 幅度塌缩对 PR 不可见：存在正尺度 `t` 使总迹任意小但 PR 不变。 -/
theorem amplitude_invisible {d : ℕ} (lam : Fin d → ℝ)
    (hT : 0 < ∑ i, lam i) (ε : ℝ) (hε : 0 < ε) :
    ∃ t : ℝ, 0 < t ∧ pr (fun i => t * lam i) = pr lam ∧
      t * (∑ i, lam i) < ε := by
  set T := ∑ i, lam i with hTdef
  have hTne : T ≠ 0 := ne_of_gt hT
  refine ⟨ε / (2 * T), ?_, ?_, ?_⟩
  · positivity
  · apply pr_scale_invariant
    positivity
  · have hval : ε / (2 * T) * T = ε / 2 := by
      field_simp [hTne]
    rw [hval]
    linarith

/-! ## 2. 标量线性解码 `R²` 与 OLS 残差恒等式 -/

lemma energy_nonneg {n : ℕ} (z : Fin n → ℝ) : 0 ≤ energy z :=
  Finset.sum_nonneg (fun i _ => sq_nonneg (z i))

lemma energy_eq_zero_iff {n : ℕ} (z : Fin n → ℝ) :
    energy z = 0 ↔ ∀ i, z i = 0 := by
  unfold energy
  constructor
  · intro h i
    have hi := (Finset.sum_eq_zero_iff_of_nonneg
      (fun j _ => sq_nonneg (z j))).mp h i (Finset.mem_univ i)
    exact sq_eq_zero_iff.mp hi
  · intro h
    apply Finset.sum_eq_zero
    intro i _
    rw [h i]
    ring

/-- 残差能量展开：`‖s - a z‖² = ‖s‖² - 2a⟨s,z⟩ + a²‖z‖²`。 -/
lemma ols_residual_expand {n : ℕ} (s z : Fin n → ℝ) (a : ℝ) :
    energy (fun i => s i - a * z i)
      = energy s - 2 * a * inner s z + a ^ 2 * energy z := by
  unfold energy inner
  have hterm : ∀ i : Fin n, (s i - a * z i) ^ 2
      = s i ^ 2 - 2 * a * (s i * z i) + a ^ 2 * (z i) ^ 2 := by
    intro i; ring
  rw [Finset.sum_congr rfl (fun i _ => hterm i)]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
  have h1 : ∑ i, 2 * a * (s i * z i) = 2 * a * ∑ i, s i * z i := by
    rw [Finset.mul_sum]
  have h2 : ∑ i, a ^ 2 * (z i) ^ 2 = a ^ 2 * ∑ i, (z i) ^ 2 := by
    rw [Finset.mul_sum]
  rw [h1, h2]

/-- `a* = ⟨s,z⟩/‖z‖²` 处残差平方分解：最小残差 + 非负平方项。 -/
lemma ols_minimizer_identity {n : ℕ} (s z : Fin n → ℝ) (a : ℝ)
    (hE : energy z ≠ 0) :
    energy (fun i => s i - a * z i)
      = (energy s - (inner s z) ^ 2 / energy z)
        + energy z * (a - inner s z / energy z) ^ 2 := by
  rw [ols_residual_expand]
  field_simp [hE]
  ring

/-- OLS 最小残差下界：任意斜率 `a` 的残差都不小于 `‖s‖² - ⟨s,z⟩²/‖z‖²`。 -/
lemma ols_min_residual_le {n : ℕ} (s z : Fin n → ℝ) (hE : 0 < energy z)
    (a : ℝ) :
    energy s - (inner s z) ^ 2 / energy z ≤ energy (fun i => s i - a * z i) := by
  have hid := ols_minimizer_identity s z a (ne_of_gt hE)
  have hnn : 0 ≤ energy z * (a - inner s z / energy z) ^ 2 :=
    mul_nonneg hE.le (sq_nonneg _)
  linarith

/-- 最小残差在 `a* = ⟨s,z⟩/‖z‖²` 处取到。 -/
lemma ols_at_minimizer {n : ℕ} (s z : Fin n → ℝ) (hE : 0 < energy z) :
    energy (fun i => s i - (inner s z / energy z) * z i)
      = energy s - (inner s z) ^ 2 / energy z := by
  have hid := ols_minimizer_identity s z (inner s z / energy z) (ne_of_gt hE)
  simpa using hid

/-- 中心化标量 `R² = 1 - minResid / ‖s‖²`。 -/
lemma decodeR2_eq_one_sub_resid {n : ℕ} (s z : Fin n → ℝ)
    (hs : 0 < energy s) (hz : 0 < energy z) :
    decodeR2 s z
      = 1 - (energy s - (inner s z) ^ 2 / energy z) / energy s := by
  unfold decodeR2
  field_simp [ne_of_gt hs, ne_of_gt hz]
  ring

/-- 标量解码 `0 ≤ R² ≤ 1`。 -/
theorem decodeR2_bounds {n : ℕ} (s z : Fin n → ℝ)
    (hs : 0 < energy s) (hz : 0 < energy z) :
    0 ≤ decodeR2 s z ∧ decodeR2 s z ≤ 1 := by
  have hmin_nn : 0 ≤ energy s - (inner s z) ^ 2 / energy z := by
    have hres := energy_nonneg
      (fun i => s i - (inner s z / energy z) * z i)
    rw [ols_at_minimizer s z hz] at hres
    exact hres
  have hI2 : (inner s z) ^ 2 / energy z ≤ energy s := by linarith
  have hI2' : (inner s z) ^ 2 ≤ energy s * energy z := by
    rw [div_le_iff₀ hz] at hI2
    exact hI2
  constructor
  · unfold decodeR2
    exact div_nonneg (sq_nonneg _) (le_of_lt (mul_pos hs hz))
  · unfold decodeR2
    rw [div_le_one (mul_pos hs hz)]
    exact hI2'

/-- `R² = 1` 当且仅当表示码是潜变量的非零标量倍（低秩满解码 = 潜几何）。 -/
theorem decodeR2_eq_one_iff {n : ℕ} (s z : Fin n → ℝ)
    (hs : 0 < energy s) (hz : 0 < energy z) :
    decodeR2 s z = 1 ↔ ∃ c : ℝ, c ≠ 0 ∧ ∀ i, z i = c * s i := by
  constructor
  · intro h
    have hI2 : (inner s z) ^ 2 = energy s * energy z := by
      unfold decodeR2 at h
      have hden : energy s * energy z ≠ 0 := ne_of_gt (mul_pos hs hz)
      field_simp [hden] at h
      linarith
    have hres : energy (fun i => s i - (inner s z / energy z) * z i) = 0 := by
      rw [ols_at_minimizer s z hz]
      have hdiv : (inner s z) ^ 2 / energy z = energy s := by
        rw [hI2]
        field_simp [ne_of_gt hz]
      linarith
    have hall := (energy_eq_zero_iff _).mp hres
    have ha_ne : inner s z / energy z ≠ 0 := by
      intro ha
      have hs0 : ∀ i, s i = 0 := by
        intro i
        have hi := hall i
        rw [ha, zero_mul, sub_zero] at hi
        exact hi
      have : energy s = 0 := by
        unfold energy
        apply Finset.sum_eq_zero
        intro i _
        rw [hs0 i]
        ring
      linarith
    refine ⟨(inner s z / energy z)⁻¹, inv_ne_zero ha_ne, ?_⟩
    intro i
    have hi : s i - (inner s z / energy z) * z i = 0 := hall i
    have hsi : s i = (inner s z / energy z) * z i := by linarith
    show z i = (inner s z / energy z)⁻¹ * s i
    rw [hsi, ← mul_assoc, inv_mul_cancel₀ ha_ne, one_mul]
  · intro h
    obtain ⟨c, hc, hz_eq⟩ := h
    unfold decodeR2 inner energy
    have hinner : ∑ i, s i * z i = c * ∑ i, s i ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun i _ => by rw [hz_eq i]; ring)
    have henergy : ∑ i, (z i) ^ 2 = c ^ 2 * ∑ i, (s i) ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun i _ => by rw [hz_eq i]; ring)
    rw [hinner, henergy]
    have hEs : ∑ i, (s i) ^ 2 ≠ 0 := ne_of_gt hs
    field_simp [hEs, hc]

/-- 表示码等于潜变量时 `R² = 1`。 -/
lemma decodeR2_self {n : ℕ} (s : Fin n → ℝ) (hs : 0 < energy s) :
    decodeR2 s s = 1 := by
  unfold decodeR2 inner
  have h : ∑ i, s i * s i = energy s := by
    unfold energy
    exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [h, sq]
  exact div_self (mul_ne_zero (ne_of_gt hs) (ne_of_gt hs))

/-- 与潜变量内积为零的表示码对潜变量 `R² = 0`。 -/
lemma decodeR2_eq_zero_of_inner_zero {n : ℕ} (s z : Fin n → ℝ)
    (hinner : inner s z = 0) (_hs : 0 < energy s) (_hz : 0 < energy z) :
    decodeR2 s z = 0 := by
  unfold decodeR2
  rw [hinner]
  simp

/-- 标量解码 `R²` 对称（也可读作两个秩一方向夹角余弦平方）。 -/
lemma decodeR2_symm {n : ℕ} (s z : Fin n → ℝ) :
    decodeR2 s z = decodeR2 z s := by
  unfold decodeR2 inner
  have h : ∑ i, s i * z i = ∑ i, z i * s i := by
    exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [h]
  ring

/-! ## 3. 显式见证：相同 PR/能量，好/坏解码相反 -/

/-- 中心化潜变量（4 样本）。 -/
def latent4 : Fin 4 → ℝ := ![1, 1, -1, -1]

/-- 几何塌缩码：潜变量的恒等拷贝（秩一、完全可解码）。 -/
def codeGood : Fin 4 → ℝ := ![1, 1, -1, -1]

/-- 正交噪声码：与潜变量同能量但内积为 0。 -/
def codeNoise : Fin 4 → ℝ := ![1, -1, 1, -1]

lemma latent4_energy : energy latent4 = 4 := by
  norm_num [latent4, energy, Fin.sum_univ_four]

lemma good_code_energy : energy codeGood = 4 := by
  norm_num [codeGood, energy, Fin.sum_univ_four]

lemma noise_code_energy : energy codeNoise = 4 := by
  norm_num [codeNoise, energy, Fin.sum_univ_four]

lemma good_inner : inner latent4 codeGood = 4 := by
  norm_num [latent4, codeGood, inner, Fin.sum_univ_four]

lemma noise_inner : inner latent4 codeNoise = 0 := by
  norm_num [latent4, codeNoise, inner, Fin.sum_univ_four]

/-- 好码（潜变量拷贝）：`R² = 1`。 -/
theorem good_decodeR2 : decodeR2 latent4 codeGood = 1 := by
  have h : codeGood = latent4 := rfl
  rw [h]
  exact decodeR2_self latent4 (by rw [latent4_energy]; norm_num)

/-- 噪声码：`R² = 0`。 -/
theorem bad_orthogonal_decodeR2 : decodeR2 latent4 codeNoise = 0 := by
  apply decodeR2_eq_zero_of_inner_zero
  · exact noise_inner
  · rw [latent4_energy]; norm_num
  · rw [noise_code_energy]; norm_num

/-- 好/坏码：能量相同（4=4）、标量谱 PR 相同（1=1），但 `R²` 分别为 1 与 0。 -/
theorem witness_same_pr_same_energy_diff_decode :
    energy codeGood = energy codeNoise ∧
    pr (spec1 (energy codeGood)) = pr (spec1 (energy codeNoise)) ∧
    decodeR2 latent4 codeGood = 1 ∧
    decodeR2 latent4 codeNoise = 0 := by
  have hG : pr (spec1 (energy codeGood)) = 1 := by
    apply pr_scalar
    rw [good_code_energy]; norm_num
  have hB : pr (spec1 (energy codeNoise)) = 1 := by
    apply pr_scalar
    rw [noise_code_energy]; norm_num
  refine ⟨?_, ?_, good_decodeR2, bad_orthogonal_decodeR2⟩
  · rw [good_code_energy, noise_code_energy]
  · rw [hG, hB]

/-- 任何仅依赖 `PR` 的判别函数都不能把好码与坏码分开。 -/
theorem pr_only_cannot_separate (f : ℝ → Bool)
    (hgood : f (pr (spec1 (energy codeGood))) = true)
    (hbad : f (pr (spec1 (energy codeNoise))) = false) : False := by
  have hG : pr (spec1 (energy codeGood)) = 1 := by
    apply pr_scalar
    rw [good_code_energy]; norm_num
  have hB : pr (spec1 (energy codeNoise)) = 1 := by
    apply pr_scalar
    rw [noise_code_energy]; norm_num
  rw [hG] at hgood
  rw [hB] at hbad
  rw [hgood] at hbad
  exact Bool.noConfusion hbad

/-! ## 4. 常值塌缩与联合证书 -/

/-- 零能量表示（常值码）对任何线性解码都没有增益：`‖s - a·0‖² = ‖s‖²`。 -/
theorem constant_no_decoder_gain {n : ℕ} (s z : Fin n → ℝ)
    (hz : energy z = 0) (a : ℝ) :
    energy (fun i => s i - a * z i) = energy s := by
  have hall := (energy_eq_zero_iff z).mp hz
  have hfun : (fun i => s i - a * z i) = s := by
    funext i
    rw [hall i, mul_zero, sub_zero]
  rw [hfun]

/-- 常值码在无守卫的 Lean 全定义除法下 PR 读数退化为 0（数学上 0/0 未定义）。 -/
theorem constant_looks_low_pr :
    pr (spec1 (energy (fun _ : Fin 4 => (0 : ℝ)))) = 0 := by
  have hz : energy (fun _ : Fin 4 => (0 : ℝ)) = 0 := by
    simp [energy]
  rw [hz]
  exact pr_zero_value

/-- 联合证书接受几何塌缩见证。 -/
theorem good_satisfies_certificate :
    GeometryCollapseCert latent4 codeGood := by
  refine ⟨?_, ?_, good_decodeR2, ?_⟩
  · rw [latent4_energy]; norm_num
  · rw [good_code_energy]; norm_num
  · apply pr_scalar
    rw [good_code_energy]; norm_num

/-- 联合证书拒绝常值塌缩（能量为零）。 -/
theorem constant_not_certificate :
    ¬ GeometryCollapseCert latent4 (fun _ : Fin 4 => (0 : ℝ)) := by
  intro h
  have hpos : 0 < energy (fun _ : Fin 4 => (0 : ℝ)) := h.2.1
  have hz : energy (fun _ : Fin 4 => (0 : ℝ)) = 0 := by simp [energy]
  linarith

/-- 联合证书拒绝正交噪声塌缩（`R² = 0 ≠ 1`）。 -/
theorem orthogonal_noise_not_certificate :
    ¬ GeometryCollapseCert latent4 codeNoise := by
  intro h
  have hR := h.2.2.1
  rw [bad_orthogonal_decodeR2] at hR
  norm_num at hR

/-! ## 5. 高 PR 但零信息的各向同性噪声见证 -/

/-- 第一噪声列（与 `latent4` 正交，能量 4）。 -/
def noiseU : Fin 4 → ℝ := ![1, -1, 1, -1]

/-- 第二噪声列（与 `latent4` 及 `noiseU` 均正交，能量 4）。 -/
def noiseV : Fin 4 → ℝ := ![1, -1, -1, 1]

/-- 二维噪声码的第 `j` 个坐标。 -/
def noiseCoord (i : Fin 4) (j : Fin 2) : ℝ :=
  if j = 0 then noiseU i else noiseV i

/-- 任意线性读数 `w0·U + w1·V`。 -/
def readout (w0 w1 : ℝ) : Fin 4 → ℝ :=
  fun i => w0 * noiseU i + w1 * noiseV i

/-- 二维噪声码 Gram 为 `diag(4, 4)`（协方差 `diag(1,1)`，抽象谱 PR = 2）。 -/
theorem isotropic_noise_gram_diag (j k : Fin 2) :
    ∑ i : Fin 4, noiseCoord i j * noiseCoord i k
      = if j = k then 4 else 0 := by
  fin_cases j <;> fin_cases k <;>
    norm_num [noiseCoord, noiseU, noiseV, Fin.sum_univ_four]

/-- 任意线性读数都与潜变量正交，故非零读数对潜变量的 `R² = 0`。 -/
theorem isotropic_noise_all_linear_readouts_fail (w0 w1 : ℝ)
    (hE : energy (readout w0 w1) ≠ 0) :
    decodeR2 latent4 (readout w0 w1) = 0 := by
  have hinner : inner latent4 (readout w0 w1) = 0 := by
    simp [inner, latent4, readout, noiseU, noiseV, Fin.sum_univ_four]
    ring_nf
  have hpos : 0 < energy (readout w0 w1) :=
    lt_of_le_of_ne (energy_nonneg (readout w0 w1)) (Ne.symm hE)
  exact decodeR2_eq_zero_of_inner_zero (s := latent4) (z := readout w0 w1)
    hinner (by rw [latent4_energy]; norm_num) hpos

end

end CollapseGeometryTypology
