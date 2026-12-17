import Mathlib
import LeanMath.InfoTheory.HeadBasisEnergy

/-!
# 加权消费者删除风险：谱优化、累计下尾与极限

对应 `Z` 空间降秩讨论的式 (9)--(11) 及累计下尾恒等式。本文件只形式化有限维二次风险的
谱内容与测度极限，不证明语义冗余、检索 top-1 保持、非线性 decoder 的全局误差界或实际可压缩性。

* `min_risk_eq_bottom_sum`：给定降序谱和投影对角元约束，最小删除风险是最小的 `q` 个特征值之和。
* `risk_ratio_*`：风险比例、边际风险、`ρ(q) ≤ q/d` 与秩亏时的零风险尾部。
* `spectralQuantile`：升序谱在 `(j/d, (j+1)/d]` 上的分位函数。
* `setIntegral_spectralQuantile_Ioc`：网格区间上的积分等于相应谱质量除以 `d`。
* `risk_ratio_tendsto_of_ae_tendsto`：截断函数固定端点、a.e. 收敛且一致可积、极限总均值为正时，
  风险比例收敛。

任意非网格端点 `α` 的积分还含当前 bin 的分数部分，不等于完整前 `q` 项之和。
一般 `α_n` 必须额外控制末端分数 bin；弱收敛本身不够。
-/

namespace ConsumerRiskSpectrum

open scoped BigOperators Matrix Topology NNReal ENNReal
open Finset MeasureTheory Set Filter

variable {d : ℕ}

/-! ## 1. 给定谱与投影对角约束的最优值 -/

section FiniteSpectrum

/-- 前 `k` 个降序特征方向的指示权重。 -/
def topIndicator (k : ℕ) (i : Fin d) : ℝ := if (i : ℕ) < k then 1 else 0

/-- 后 `q` 个降序特征方向的指示权重，从位置 `k = d-q` 开始。 -/
def bottomIndicator (k : ℕ) (i : Fin d) : ℝ := if k ≤ (i : ℕ) then 1 else 0

/-- 前 `k` 项之和；`k ≤ d` 时不会越界。 -/
def topSum (lam : Fin d → ℝ) (k : ℕ) : ℝ :=
  ∑ i : Fin d, if (i : ℕ) < k then lam i else 0

/-- 从位置 `k` 到末尾的和。 -/
def bottomSum (lam : Fin d → ℝ) (k : ℕ) : ℝ :=
  ∑ i : Fin d, if k ≤ (i : ℕ) then lam i else 0

theorem topSum_eq_filter (lam : Fin d → ℝ) (k : ℕ) :
    topSum lam k = ∑ i ∈ Finset.univ.filter (fun i : Fin d => (i : ℕ) < k), lam i := by
  exact (Finset.sum_filter (fun i : Fin d => (i : ℕ) < k) lam).symm

theorem bottomSum_eq_filter (lam : Fin d → ℝ) (k : ℕ) :
    bottomSum lam k = ∑ i ∈ Finset.univ.filter (fun i : Fin d => k ≤ (i : ℕ)), lam i := by
  exact (Finset.sum_filter (fun i : Fin d => k ≤ (i : ℕ)) lam).symm

theorem sum_topIndicator (k : ℕ) (hk : k ≤ d) :
    ∑ i : Fin d, topIndicator k i = (k : ℝ) := by
  simpa [topIndicator] using HeadBasisEnergy.sum_indicator_lt (n := d) k hk

theorem topSum_add_bottomSum (lam : Fin d → ℝ) (k : ℕ) (hk : k ≤ d) :
    topSum lam k + bottomSum lam k = ∑ i, lam i := by
  unfold topSum bottomSum
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  by_cases hi : (i : ℕ) < k
  · simp [hi, not_le_of_gt hi]
  · have hki : k ≤ (i : ℕ) := le_of_not_gt hi
    simp [hi, hki]

/-- `p_i = 1-r_i` 且 `∑p_i=q` 时，`∑r_i=d-q=k`。 -/
theorem sum_one_sub_eq (p : Fin d → ℝ) (q k : ℕ)
    (hsum : ∑ i, p i = (q : ℝ)) (hkd : k + q = d) :
    ∑ i, (1 - p i) = (k : ℝ) := by
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one, hsum]
  have hkdR : (k : ℝ) + (q : ℝ) = d := by exact_mod_cast hkd
  linarith

/-- **最大保留质量**：任意 `0≤r_i≤1`、`∑r_i=k` 所捕获的降序谱能量不超过前 `k` 项。 -/
theorem retained_le_topSum (lam r : Fin d → ℝ) (k : ℕ) (hk : k ≤ d)
    (hmono : ∀ i j : Fin d, i ≤ j → lam j ≤ lam i)
    (hr0 : ∀ i, 0 ≤ r i) (hr1 : ∀ i, r i ≤ 1)
    (hsum : ∑ i, r i = (k : ℝ)) :
    ∑ i, r i * lam i ≤ topSum lam k := by
  have h := HeadBasisEnergy.energy_le_top lam r k hk hmono hr0 hr1 hsum
  simpa [topSum] using h

/-- **最小删除风险**：`p_i=1-r_i`、`∑p_i=q`、`k+q=d` 时，`∑p_iλ_i` 至少为后 `q` 项。 -/
theorem risk_ge_bottomSum (lam p : Fin d → ℝ) (q k : ℕ)
    (hkd : k + q = d) (hk : k ≤ d)
    (hmono : ∀ i j : Fin d, i ≤ j → lam j ≤ lam i)
    (hp0 : ∀ i, 0 ≤ p i) (hp1 : ∀ i, p i ≤ 1)
    (hsum : ∑ i, p i = (q : ℝ)) :
    bottomSum lam k ≤ ∑ i, p i * lam i := by
  let r : Fin d → ℝ := fun i => 1 - p i
  have hr0 : ∀ i, 0 ≤ r i := fun i => sub_nonneg.mpr (hp1 i)
  have hr1 : ∀ i, r i ≤ 1 := fun i => sub_le_self 1 (hp0 i)
  have hrsum : ∑ i, r i = (k : ℝ) := sum_one_sub_eq p q k hsum hkd
  have hret := retained_le_topSum lam r k hk hmono hr0 hr1 hrsum
  have htotal : ∑ i, r i * lam i + ∑ i, p i * lam i = ∑ i, lam i := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    dsimp [r]
    ring
  have hsplit := topSum_add_bottomSum lam k hk
  have htotalR : ∑ i, r i * lam i = ∑ i, lam i - ∑ i, p i * lam i := by linarith
  have hret' : ∑ i, lam i - ∑ i, p i * lam i ≤ topSum lam k := by
    rw [← htotalR]
    exact hret
  linarith [hsplit]

/-- 后 `q` 个位置的指示权重满足投影对角元的全部约束。 -/
theorem bottomIndicator_constraints (q k : ℕ) (hkd : k + q = d) (hk : k ≤ d) :
    (∀ i : Fin d, 0 ≤ bottomIndicator k i) ∧
    (∀ i : Fin d, bottomIndicator k i ≤ 1) ∧
    (∑ i : Fin d, bottomIndicator k i = (q : ℝ)) := by
  have hq : q = d - k := by omega
  have hcard : (Finset.univ.filter (fun i : Fin d => k ≤ (i : ℕ))).card = q := by
    -- 与前 k 个位置互补。
    have htop := HeadBasisEnergy.sum_indicator_lt (n := d) k hk
    have hcardtop : (Finset.univ.filter (fun i : Fin d => (i : ℕ) < k)).card = k := by
      have hcast : ((Finset.univ.filter (fun i : Fin d => (i : ℕ) < k)).card : ℝ) = k := by
        simpa only [Finset.sum_boole] using htop
      exact_mod_cast hcast
    have hcompl : Finset.univ.filter (fun i : Fin d => k ≤ (i : ℕ)) =
        (Finset.univ.filter (fun i : Fin d => (i : ℕ) < k))ᶜ := by
      ext i
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_compl, not_lt]
    rw [hcompl, Finset.card_compl]
    simp only [Finset.card_univ, Fintype.card_fin]
    omega
  refine ⟨fun i => by unfold bottomIndicator; split_ifs <;> norm_num,
    fun i => by unfold bottomIndicator; split_ifs <;> norm_num, ?_⟩
  have hcast : ((Finset.univ.filter (fun i : Fin d => k ≤ (i : ℕ))).card : ℝ) = q := by
    exact_mod_cast hcard
  simpa only [bottomIndicator, Finset.sum_boole] using hcast

/-- 指示权重的风险恰好是 `bottomSum`，给出最小值的可达见证。 -/
theorem risk_bottomIndicator (lam : Fin d → ℝ) (k : ℕ) :
    ∑ i, bottomIndicator k i * lam i = bottomSum lam k := by
  unfold bottomIndicator bottomSum
  apply Finset.sum_congr rfl
  intro i _
  split_ifs <;> simp

/-- **式 (10) 的谱内容**：最小风险等于后 `q` 个降序特征值之和。 -/
theorem min_risk_eq_bottom_sum (lam p : Fin d → ℝ) (q k : ℕ)
    (hkd : k + q = d) (hk : k ≤ d)
    (hmono : ∀ i j : Fin d, i ≤ j → lam j ≤ lam i)
    (hp0 : ∀ i, 0 ≤ p i) (hp1 : ∀ i, p i ≤ 1)
    (hsum : ∑ i, p i = (q : ℝ)) :
    bottomSum lam k ≤ ∑ i, p i * lam i ∧
      (∃ p₀ : Fin d → ℝ,
        (∀ i, 0 ≤ p₀ i) ∧ (∀ i, p₀ i ≤ 1) ∧
        (∑ i, p₀ i = (q : ℝ)) ∧ ∑ i, p₀ i * lam i = bottomSum lam k) := by
  refine ⟨risk_ge_bottomSum lam p q k hkd hk hmono hp0 hp1 hsum, ?_⟩
  obtain ⟨h0, h1, hs⟩ := bottomIndicator_constraints q k hkd hk
  exact ⟨bottomIndicator k, h0, h1, hs, risk_bottomIndicator lam k⟩

/-- 总谱质量 `tr Ht`。 -/
def spectrumMass (lam : Fin d → ℝ) : ℝ := ∑ i, lam i

/-- 风险比例 `C_q/S`，`S=0` 时定义为 0，仅为使函数全定义；有意义时要求 `S>0`。 -/
noncomputable def riskRatio (lam : Fin d → ℝ) (k : ℕ) : ℝ :=
  if spectrumMass lam = 0 then 0 else bottomSum lam k / spectrumMass lam

theorem riskRatio_eq_bottom_fraction (lam : Fin d → ℝ) (k : ℕ)
    (hS : spectrumMass lam ≠ 0) :
    riskRatio lam k = bottomSum lam k / spectrumMass lam := by
  simp [riskRatio, hS]

/-- 式 (3)--(4)：多删除一个位置的风险增量是第 `k` 个（0-based）特征值。 -/
theorem bottomSum_succ (lam : Fin d → ℝ) (k : ℕ) (hk : k < d) :
    bottomSum lam k = lam ⟨k, hk⟩ + bottomSum lam (k + 1) := by
  classical
  let j : Fin d := ⟨k, hk⟩
  let S : Finset (Fin d) := Finset.univ.filter (fun i => k ≤ (i : ℕ))
  let T : Finset (Fin d) := Finset.univ.filter (fun i => k + 1 ≤ (i : ℕ))
  have hjS : j ∈ S := by simp [S, j]
  have hT : T = S.erase j := by
    ext i
    simp only [T, S, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_erase]
    constructor
    · intro hi
      have hki : k < (i : ℕ) := by omega
      exact ⟨fun hij => by subst i; simp [j] at hi, by omega⟩
    · rintro ⟨hne, hi⟩
      have hneval : (i : ℕ) ≠ k := by
        intro heq
        exact hne (Fin.ext heq)
      omega
  have hbottom : bottomSum lam k = ∑ i ∈ S, lam i := bottomSum_eq_filter lam k
  have hnext : bottomSum lam (k + 1) = ∑ i ∈ T, lam i := bottomSum_eq_filter lam (k + 1)
  rw [hbottom, hnext, hT, ← Finset.add_sum_erase S lam hjS]

/-- 式 (5)--(6)：删除比例为 `q/d` 乘以底部均值与全谱均值之比，因而不超过 `q/d`。 -/
theorem risk_ratio_le_delete_fraction (lam : Fin d → ℝ) (q k : ℕ)
    (hkd : k + q = d) (hk : k ≤ d)
    (hmono : ∀ i j : Fin d, i ≤ j → lam j ≤ lam i)
    (hnonneg : ∀ i, 0 ≤ lam i) (hS : 0 < spectrumMass lam) :
    bottomSum lam k / spectrumMass lam ≤ (q : ℝ) / d := by
  classical
  -- 把每个顶部项与每个底部项交叉比较，得到 q * topSum ≥ k * bottomSum。
  have hcross : ∀ i j : Fin d, (i : ℕ) < k → k ≤ (j : ℕ) → lam j ≤ lam i := by
    intro i j hi hj
    apply hmono i j
    exact_mod_cast (le_trans (le_of_lt hi) hj)
  have htop_nonneg : 0 ≤ topSum lam k := by
    unfold topSum
    apply Finset.sum_nonneg
    intro i _
    split_ifs
    · exact hnonneg i
    · exact le_rfl
  have hbottom_nonneg : 0 ≤ bottomSum lam k := by
    unfold bottomSum
    apply Finset.sum_nonneg
    intro i _
    split_ifs
    · exact hnonneg i
    · exact le_rfl
  have hcardtop : (Finset.univ.filter (fun i : Fin d => (i : ℕ) < k)).card = k := by
    have hcast : ((Finset.univ.filter (fun i : Fin d => (i : ℕ) < k)).card : ℝ) = k := by
      simpa only [Finset.sum_boole] using HeadBasisEnergy.sum_indicator_lt (n := d) k hk
    exact_mod_cast hcast
  have hcardbottom : (Finset.univ.filter (fun i : Fin d => k ≤ (i : ℕ))).card = q := by
    have h := bottomIndicator_constraints q k hkd hk
    have hcast : (∑ i : Fin d, bottomIndicator k i) = (q : ℝ) := h.2.2
    have hbool : (∑ i : Fin d, bottomIndicator k i) =
        ((Finset.univ.filter (fun i : Fin d => k ≤ (i : ℕ))).card : ℝ) := by
      simp only [bottomIndicator, Finset.sum_boole]
    rw [hbool] at hcast
    exact_mod_cast hcast
  have htop_sum := topSum_eq_filter lam k
  have hbottom_sum := bottomSum_eq_filter lam k
  have hmean : (q : ℝ) * topSum lam k ≥ (k : ℝ) * bottomSum lam k := by
    rw [htop_sum, hbottom_sum]
    -- q 份顶部和至少为 k 份底部和的交叉总和。
    calc
      (q : ℝ) * ∑ i ∈ Finset.univ.filter (fun i : Fin d => (i : ℕ) < k), lam i
          = ∑ i ∈ Finset.univ.filter (fun i : Fin d => (i : ℕ) < k), (q : ℝ) * lam i := by
            rw [Finset.mul_sum]
      _ = ∑ i ∈ Finset.univ.filter (fun i : Fin d => (i : ℕ) < k),
            ∑ j ∈ Finset.univ.filter (fun j : Fin d => k ≤ (j : ℕ)), lam i := by
            apply Finset.sum_congr rfl
            intro i hi
            rw [Finset.sum_const, hcardbottom, nsmul_eq_mul]
      _ ≥ ∑ i ∈ Finset.univ.filter (fun i : Fin d => (i : ℕ) < k),
            ∑ j ∈ Finset.univ.filter (fun j : Fin d => k ≤ (j : ℕ)), lam j := by
            apply Finset.sum_le_sum
            intro i hi
            apply Finset.sum_le_sum
            intro j hj
            exact hcross i j (Finset.mem_filter.mp hi).2 (Finset.mem_filter.mp hj).2
      _ = ∑ j ∈ Finset.univ.filter (fun j : Fin d => k ≤ (j : ℕ)),
            ∑ i ∈ Finset.univ.filter (fun i : Fin d => (i : ℕ) < k), lam j := by
            rw [Finset.sum_comm]
      _ = ∑ j ∈ Finset.univ.filter (fun j : Fin d => k ≤ (j : ℕ)), (k : ℝ) * lam j := by
            apply Finset.sum_congr rfl
            intro j hj
            rw [Finset.sum_const, hcardtop, nsmul_eq_mul]
      _ = (k : ℝ) * ∑ j ∈ Finset.univ.filter (fun j : Fin d => k ≤ (j : ℕ)), lam j := by
            rw [Finset.mul_sum]
  have hsplit := topSum_add_bottomSum lam k hk
  have hkdR : (k : ℝ) + (q : ℝ) = d := by exact_mod_cast hkd
  have hdpos : (0 : ℝ) < d := by
    have hdne : d ≠ 0 := by
      intro hd0
      have hq0 : q = 0 := by omega
      have hk0 : k = 0 := by omega
      have hempty : IsEmpty (Fin d) := by
        rw [hd0]
        infer_instance
      simp [spectrumMass] at hS
    exact_mod_cast Nat.pos_of_ne_zero hdne
  have htarget : bottomSum lam k * (d : ℝ) ≤ (q : ℝ) * spectrumMass lam := by
    calc
      bottomSum lam k * (d : ℝ)
          = bottomSum lam k * ((k : ℝ) + (q : ℝ)) := by rw [hkdR]
      _ = (k : ℝ) * bottomSum lam k + (q : ℝ) * bottomSum lam k := by ring
      _ ≤ (q : ℝ) * topSum lam k + (q : ℝ) * bottomSum lam k := by
          exact add_le_add hmean le_rfl
      _ = (q : ℝ) * (topSum lam k + bottomSum lam k) := by ring
      _ = (q : ℝ) * spectrumMass lam := by simpa only [spectrumMass] using congrArg (fun s : ℝ => (q : ℝ) * s) hsplit
  calc
    bottomSum lam k / spectrumMass lam ≤ (q : ℝ) / d := by
      rw [div_le_div_iff₀ hS hdpos]
      nlinarith
    _ = (q : ℝ) / d := rfl

/-- 若升序谱前 `q` 项全为 0，则此前缀谱质量为 0。 -/
theorem prefixSum_eq_zero_of_prefix_zero (θ : Fin d → ℝ) (q : ℕ)
    (hzero : ∀ j : Fin d, (j : ℕ) < q → θ j = 0) :
    topSum θ q = 0 := by
  unfold topSum
  apply Finset.sum_eq_zero
  intro j hj
  by_cases hjq : (j : ℕ) < q
  · simp [hjq, hzero j hjq]
  · simp [hjq]

/-- 若 `d-h` 个最小特征值为 0，则任意 `q≤d-h` 的零风险前缀质量为 0。 -/
theorem riskRatio_zero_of_zero_prefix (θ : Fin d → ℝ) (q h : ℕ)
    (hprefix : ∀ j : Fin d, (j : ℕ) < d - h → θ j = 0)
    (hq : q ≤ d - h) :
    topSum θ q = 0 := by
  apply prefixSum_eq_zero_of_prefix_zero θ q
  intro j hj
  exact hprefix j (lt_of_lt_of_le hj hq)

end FiniteSpectrum

/-! ## 2. 矩阵风险、白化与谱迹 -/

section MatrixRisk

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- 线性消费者风险 `tr(H Q S Qᵀ)`。 -/
def consumerRisk (H Q S : Matrix ι ι ℝ) : ℝ :=
  Matrix.trace (H * Q * S * Qᵀ)

/-- 对称幂等矩阵满足 `Qᵀ=Q`、`Q²=Q` 时，`QQᵀ=Q`。 -/
theorem orthogonal_mul_transpose_eq_self (Q : Matrix ι ι ℝ)
    (hQsymm : Q.IsSymm) (hQidem : Q * Q = Q) : Q * Qᵀ = Q := by
  rw [hQsymm.eq, hQidem]

/-- 若 `S'=TSTᵀ`、`H'=T⁻ᵀHT⁻¹`、`Q'=TQT⁻¹`，则风险不变。
这里 `hTinv` 只要求 `Tinv*T=1` 与 `T*Tinv=1`。 -/
theorem consumerRisk_conj (H Q S T Tinv : Matrix ι ι ℝ)
    (hTTinv : T * Tinv = 1) (hTinvT : Tinv * T = 1) :
    consumerRisk H Q S =
      consumerRisk (Tinvᵀ * H * Tinv) (T * Q * Tinv) (T * S * Tᵀ) := by
  classical
  let ut : (Matrix ι ι ℝ)ˣ := ⟨Tᵀ, Tinvᵀ, by
    rw [← Matrix.transpose_mul, hTinvT, Matrix.transpose_one], by
    rw [← Matrix.transpose_mul, hTTinv, Matrix.transpose_one]⟩
  have hut : (ut⁻¹ : Matrix ι ι ℝ) = Tinvᵀ := by
    exact Matrix.inv_eq_left_inv (by
      rw [← Matrix.transpose_mul, hTTinv, Matrix.transpose_one])
  have htrace : Matrix.trace (Tinvᵀ * (H * Q * S * Qᵀ) * Tᵀ) =
      Matrix.trace (H * Q * S * Qᵀ) := by
    simpa [ut, hut] using Matrix.trace_units_conj' ut (H * Q * S * Qᵀ)
  have hTtTi : Tᵀ * Tinvᵀ = 1 := by
    rw [← Matrix.transpose_mul, hTinvT, Matrix.transpose_one]
  have cTiT (A B : Matrix ι ι ℝ) : A * Tinv * T * B = A * B := by
    rw [Matrix.mul_assoc A Tinv T, hTinvT, Matrix.mul_one]
  have cTtTi (A B : Matrix ι ι ℝ) : A * Tᵀ * Tinvᵀ * B = A * B := by
    rw [Matrix.mul_assoc A Tᵀ Tinvᵀ, hTtTi, Matrix.mul_one]
  unfold consumerRisk
  simp only [Matrix.transpose_mul, ← Matrix.mul_assoc]
  rw [cTiT, cTiT, cTtTi]
  convert htrace.symm using 2 <;> simp only [Matrix.mul_assoc]

/-- 白化并令 `S'=1` 后，`R=tr(Ht Q' Q'ᵀ)`。 -/
theorem consumerRisk_whitened (H Q S T Tinv Qt : Matrix ι ι ℝ)
    (hTTinv : T * Tinv = 1) (hTinvT : Tinv * T = 1)
    (hS : T * S * Tᵀ = 1) (hQt : Qt = T * Q * Tinv) :
    consumerRisk H Q S = Matrix.trace ((Tinvᵀ * H * Tinv) * Qt * Qtᵀ) := by
  subst Qt
  rw [consumerRisk_conj H Q S T Tinv hTTinv hTinvT]
  unfold consumerRisk
  rw [hS]
  simp

/-- 对称幂等矩阵的二次型对角元 `e_iᵀQe_i` 位于 `[0,1]`。 -/
theorem orthogonal_diagonal_bounds (Q : Matrix (Fin d) (Fin d) ℝ)
    (hQsymm : Q.IsSymm) (hQidem : Q * Q = Q) (i : Fin d) :
    0 ≤ Q i i ∧ Q i i ≤ 1 := by
  have hsq : (Q * Q) i i = Q i i := by rw [hQidem]
  have hsum : ∑ j, Q i j ^ 2 = Q i i := by
    calc
      ∑ j, Q i j ^ 2 = (Q * Q) i i := by
        simp only [Matrix.mul_apply]
        apply Finset.sum_congr rfl
        intro j _
        have hji : Q j i = Q i j := by
          have h := congrFun (congrFun hQsymm.eq i) j
          simpa [Matrix.transpose_apply] using h
        rw [hji]
        ring
      _ = Q i i := hsq
  have hnonneg : 0 ≤ Q i i := by
    rw [← hsum]
    exact Finset.sum_nonneg (fun j _ => sq_nonneg _)
  have hterm : Q i i ^ 2 ≤ ∑ j, Q i j ^ 2 := by
    have h := Finset.single_le_sum (fun j _ => sq_nonneg (Q i j)) (Finset.mem_univ i)
    simpa using h
  rw [hsum] at hterm
  constructor
  · exact hnonneg
  · nlinarith [sq_nonneg (Q i i - 1)]

/-- 幂等矩阵的 trace 等于其值域维数（有限维实空间）。 -/
theorem idempotent_trace_eq_finrank_range (Q : Matrix (Fin d) (Fin d) ℝ)
    (hQidem : Q * Q = Q) :
    Q.trace = (Module.finrank ℝ Q.mulVecLin.range : ℝ) := by
  have hidem : IsIdempotentElem Q.toLin' := by
    rw [IsIdempotentElem]
    show Q.toLin' * Q.toLin' = Q.toLin'
    change Q.toLin'.comp Q.toLin' = Q.toLin'
    rw [← Matrix.toLin'_mul, hQidem]
  have hproj := LinearMap.IsIdempotentElem.isProj_range Q.toLin' hidem
  have htr := LinearMap.IsProj.trace hproj
  rw [Matrix.trace_toLin'_eq] at htr
  exact htr

/-- 若另给 `Matrix.rank Q=q`，则对称幂等矩阵的 trace 为 `q`。 -/
theorem orthogonal_trace_eq_rank (Q : Matrix (Fin d) (Fin d) ℝ)
    (hQsymm : Q.IsSymm) (hQidem : Q * Q = Q) (q : ℕ) (hrank : Q.rank = q) :
    Q.trace = (q : ℝ) := by
  rw [idempotent_trace_eq_finrank_range Q hQidem]
  exact_mod_cast hrank

/-- 对称幂等删除投影在白化坐标中满足 `Q'Q'ᵀ=Q'`，风险为 `tr(HtQ')`。 -/
theorem consumerRisk_orthogonal (Ht Qt : Matrix ι ι ℝ)
    (hQsymm : Qt.IsSymm) (hQidem : Qt * Qt = Qt) :
    Matrix.trace (Ht * Qt * Qtᵀ) = Matrix.trace (Ht * Qt) := by
  rw [show Ht * Qt * Qtᵀ = Ht * (Qt * Qtᵀ) by rw [Matrix.mul_assoc]]
  rw [orthogonal_mul_transpose_eq_self Qt hQsymm hQidem]

/-- 白化坐标特征方向回到原空间后的广义特征方程。
`s=Tinv u`、`Ht=Tinvᵀ H Tinv`，且 `Σ⁻¹=TᵀT`。 -/
theorem generalized_eigen_direction
    (H S T Tinv : Matrix (Fin d) (Fin d) ℝ) (η : ℝ) (u : Fin d → ℝ)
    (hTTinv : T * Tinv = 1) (hTinvT : Tinv * T = 1)
    (hSinv : S⁻¹ = Tᵀ * T)
    (hu : (Tinvᵀ * H * Tinv).mulVec u = η • u) :
    H.mulVec (Tinv.mulVec u) = η • S⁻¹.mulVec (Tinv.mulVec u) := by
  have hTtTi : Tᵀ * Tinvᵀ = 1 := by
    rw [← Matrix.transpose_mul, hTinvT, Matrix.transpose_one]
  have hmat : Tᵀ * (Tinvᵀ * H * Tinv) = H * Tinv := by
    calc
      Tᵀ * (Tinvᵀ * H * Tinv) = (Tᵀ * Tinvᵀ) * (H * Tinv) := by noncomm_ring
      _ = H * Tinv := by rw [hTtTi, Matrix.one_mul]
  have h := congrArg (fun v => Tᵀ.mulVec v) hu
  simp only [Matrix.mulVec_mulVec, Matrix.mulVec_smul, hmat] at h
  have h' : H.mulVec (Tinv.mulVec u) = η • Tᵀ.mulVec u :=
    (Matrix.mulVec_mulVec u H Tinv).trans h
  have hST : S⁻¹.mulVec (Tinv.mulVec u) = Tᵀ.mulVec u := by
    calc
      S⁻¹.mulVec (Tinv.mulVec u) = (S⁻¹ * Tinv).mulVec u :=
        Matrix.mulVec_mulVec u S⁻¹ Tinv
      _ = ((Tᵀ * T) * Tinv).mulVec u := by rw [hSinv]
      _ = (Tᵀ * (T * Tinv)).mulVec u := by rw [Matrix.mul_assoc]
      _ = Tᵀ.mulVec u := by rw [hTTinv, Matrix.mul_one]
  rw [hST]
  exact h'

/-- 在特征基 `Ht=U diag(η) Uᵀ`、`P=UᵀQ'U` 下，
`tr(HtQ')=∑_i η_i P_{ii}`。 -/
theorem trace_spectral_prod (η : Fin d → ℝ) (U Qt P : Matrix (Fin d) (Fin d) ℝ)
    (hP : P = Uᵀ * Qt * U) :
    Matrix.trace (U * Matrix.diagonal η * Uᵀ * Qt) = ∑ i, η i * P i i := by
  subst P
  classical
  -- tr(U D Uᵀ Q') = tr(D (Uᵀ Q' U))。
  rw [show U * Matrix.diagonal η * Uᵀ * Qt =
      U * Matrix.diagonal η * (Uᵀ * Qt) by rw [Matrix.mul_assoc]]
  rw [Matrix.trace_mul_cycle U (Matrix.diagonal η) (Uᵀ * Qt)]
  rw [show (Uᵀ * Qt) * U * Matrix.diagonal η =
      ((Uᵀ * Qt) * U) * Matrix.diagonal η by rw [Matrix.mul_assoc]]
  rw [Matrix.trace_mul_comm ((Uᵀ * Qt) * U) (Matrix.diagonal η)]
  simp only [Matrix.trace, Matrix.diag, Matrix.diagonal_mul]

end MatrixRisk

/-! ## 3. 离散分位函数与区间积分 -/

section Quantile

/-- 升序谱 `θ : Fin d → ℝ` 的经验分位函数；第 `j` 个区间是 `(j/d,(j+1)/d]`。 -/
noncomputable def spectralQuantile (θ : Fin d → ℝ) (x : ℝ) : ℝ :=
  if h : 0 < d ∧ 0 < x ∧ x ≤ 1 then
    let j := Nat.ceil ((d : ℝ) * x) - 1
    θ ⟨j, by
      have hd : 0 < d := h.1
      have hx : 0 < x := h.2.1
      have hx1 : x ≤ 1 := h.2.2
      have hceil : Nat.ceil ((d : ℝ) * x) ≤ d := by
        apply Nat.ceil_le.mpr
        exact_mod_cast (mul_le_of_le_one_right (by positivity) hx1)
      have hpos : 1 ≤ Nat.ceil ((d : ℝ) * x) := by
        rw [Nat.one_le_ceil_iff]
        exact_mod_cast (mul_pos (by positivity) hx)
      omega⟩
  else 0

/-- 第 `j` 个 bin 的左端点。 -/
noncomputable def binLeft (d j : ℕ) : ℝ := (j : ℝ) / d

/-- 第 `j` 个 bin 的右端点。 -/
noncomputable def binRight (d j : ℕ) : ℝ := ((j + 1 : ℕ) : ℝ) / d

theorem spectralQuantile_eq_on_bin (θ : Fin d → ℝ) (j : Fin d)
    (x : ℝ) (hx : x ∈ Set.Ioc (binLeft d j) (binRight d j)) :
    spectralQuantile θ x = θ j := by
  have hd : 0 < d := Fin.pos j
  have hx0 : 0 < x := by
    have hj : (0 : ℝ) ≤ (j : ℝ) := by positivity
    exact lt_of_le_of_lt (by simpa [binLeft] using div_nonneg hj (by positivity)) hx.1
  have hx1 : x ≤ 1 := by
    exact hx.2.trans (by
      simp only [binRight]
      apply div_le_one_of_le₀ _ (by positivity)
      exact_mod_cast Nat.succ_le_of_lt j.isLt)
  unfold spectralQuantile
  rw [dif_pos ⟨hd, hx0, hx1⟩]
  have hceil : Nat.ceil ((d : ℝ) * x) = (j : ℕ) + 1 := by
    apply Nat.ceil_eq_iff (by omega) |>.mpr
    constructor
    · have hleft : (j : ℝ) / d < x := hx.1
      have hdR : (0 : ℝ) < d := by exact_mod_cast hd
      have : (j : ℝ) < (d : ℝ) * x := by
        calc (j : ℝ) = (d : ℝ) * ((j : ℝ) / d) := by field_simp
          _ < (d : ℝ) * x := mul_lt_mul_of_pos_left hleft hdR
      have hlower : (((j + 1 - 1) : ℕ) : ℝ) < (d : ℝ) * x := by
        simpa using this
      exact hlower
    · have hright : x ≤ ((j + 1 : ℕ) : ℝ) / d := hx.2
      have hdR : (0 : ℝ) < d := by exact_mod_cast hd
      have : (d : ℝ) * x ≤ ((j + 1 : ℕ) : ℝ) := by
        calc (d : ℝ) * x ≤ (d : ℝ) * (((j + 1 : ℕ) : ℝ) / d) :=
            mul_le_mul_of_nonneg_left hright (by positivity)
          _ = ((j + 1 : ℕ) : ℝ) := by field_simp
      exact_mod_cast this
  simp only [hceil, Nat.add_sub_cancel]

/-- 单个 bin 的 Lebesgue 测度为 `1/d`。 -/
theorem volume_Ioc_bin (j : Fin d) :
    volume (Set.Ioc (binLeft d j) (binRight d j)) = ENNReal.ofReal (1 / d) := by
  have hd : (0 : ℝ) < d := by exact_mod_cast Fin.pos j
  rw [Real.volume_Ioc]
  congr 1
  simp only [binLeft, binRight]
  rw [show ((j + 1 : ℕ) : ℝ) = (j : ℝ) + 1 by norm_num]
  field_simp
  ring

/-- 式 (8) 的逐 bin 形式：`∫_(j/d)^((j+1)/d) Q_d = θ_j/d`。 -/
theorem setIntegral_spectralQuantile_Ioc (θ : Fin d → ℝ) (j : Fin d) :
    ∫ x in Set.Ioc (binLeft d j) (binRight d j), spectralQuantile θ x = θ j / d := by
  have hd : (0 : ℝ) < d := by exact_mod_cast Fin.pos j
  have hmeas : MeasurableSet (Set.Ioc (binLeft d j) (binRight d j)) := measurableSet_Ioc
  calc
    ∫ x in Set.Ioc (binLeft d j) (binRight d j), spectralQuantile θ x
        = ∫ _ in Set.Ioc (binLeft d j) (binRight d j), θ j := by
          apply setIntegral_congr_fun hmeas
          intro x hx
          exact spectralQuantile_eq_on_bin θ j x hx
    _ = MeasureTheory.volume.real (Set.Ioc (binLeft d j) (binRight d j)) • θ j :=
          setIntegral_const _
    _ = θ j / d := by
          rw [MeasureTheory.measureReal_def, volume_Ioc_bin, ENNReal.toReal_ofReal (by positivity)]
          simp only [smul_eq_mul]
          ring

/-- 前 `q` 个 bin 的索引集合（`q≤d`）。 -/
def firstBins (d q : ℕ) : Finset (Fin d) :=
  Finset.univ.filter (fun j => (j : ℕ) < q)

/-- 前 `q` 个 bin 的积分和等于前 `q` 个升序谱质量除以 `d`。
这是精确落在网格 `α=q/d` 上的式 (8)。 -/
theorem sum_integral_firstBins (θ : Fin d → ℝ) (q : ℕ) (hq : q ≤ d) :
    ∑ j ∈ firstBins d q,
      ∫ x in Set.Ioc (binLeft d j) (binRight d j), spectralQuantile θ x =
      (∑ j ∈ firstBins d q, θ j) / d := by
  classical
  rw [Finset.sum_congr rfl (fun j hj => setIntegral_spectralQuantile_Ioc θ j)]
  rw [Finset.sum_div]

/-- 前 `q` 个 bin 两两不交。 -/
theorem firstBins_pairwiseDisjoint (d q : ℕ) :
    (firstBins d q : Set (Fin d)).Pairwise (Function.onFun Disjoint
      (fun j => Set.Ioc (binLeft d j) (binRight d j))) := by
  intro i hi j hj hij
  simp only [firstBins, Finset.coe_filter, Set.mem_setOf_eq, Finset.mem_univ, true_and] at hi hj
  have hvalne : (i : ℕ) ≠ (j : ℕ) := fun h => hij (Fin.ext h)
  have hd : (0 : ℝ) < d := by exact_mod_cast Fin.pos i
  rcases lt_or_gt_of_ne hvalne with hlt | hlt
  · have hright_left : binRight d i ≤ binLeft d j := by
      simp only [binRight, binLeft]
      apply div_le_div_of_nonneg_right _ (by positivity)
      exact_mod_cast (Nat.succ_le_of_lt hlt)
    exact Set.disjoint_left.mpr (fun x hxi hxj =>
      (not_lt_of_ge (hxi.2.trans hright_left)) hxj.1)
  · have hright_left : binRight d j ≤ binLeft d i := by
      simp only [binRight, binLeft]
      apply div_le_div_of_nonneg_right _ (by positivity)
      exact_mod_cast (Nat.succ_le_of_lt hlt)
    exact Set.disjoint_left.mpr (fun x hxi hxj =>
      (not_lt_of_ge (hxj.2.trans hright_left)) hxi.1)

/-- 前 `q` 个 bin 的并集是 `(0,q/d]`（`0<q≤d`）。 -/
theorem ioc_biUnion_firstBins (d q : ℕ) (hq0 : 0 < q) (hq : q ≤ d) :
    ⋃ j ∈ firstBins d q, Set.Ioc (binLeft d j) (binRight d j) =
      Set.Ioc (0 : ℝ) ((q : ℝ) / d) := by
  classical
  ext x
  simp only [Set.mem_iUnion, Set.mem_Ioc, firstBins, Finset.mem_filter,
    Finset.mem_univ, true_and]
  constructor
  · rintro ⟨j, hjq, hleft, hright⟩
    have hd : (0 : ℝ) < d := by exact_mod_cast (lt_of_lt_of_le hq0 hq)
    constructor
    · exact lt_of_le_of_lt (by simp [binLeft]; positivity) hleft
    · calc
        x ≤ binRight d j := hright
        _ ≤ (q : ℝ) / d := by
          simp only [binRight]
          apply div_le_div_of_nonneg_right _ (by positivity)
          exact_mod_cast (Nat.succ_le_of_lt hjq)
  · rintro ⟨hx0, hxq⟩
    have hd : (0 : ℝ) < d := by exact_mod_cast (lt_of_lt_of_le hq0 hq)
    let r : ℝ := (d : ℝ) * x
    have hr0 : 0 < r := mul_pos (by positivity) hx0
    have hrq : r ≤ q := by
      calc
        (d : ℝ) * x ≤ (d : ℝ) * ((q : ℝ) / d) :=
          mul_le_mul_of_nonneg_left hxq (by positivity)
        _ = q := by field_simp
    let j : ℕ := Nat.ceil r - 1
    have hceil1 : 1 ≤ Nat.ceil r := Nat.one_le_ceil_iff.mpr hr0
    have hceilq : Nat.ceil r ≤ q := Nat.ceil_le.mpr hrq
    have hjd : j < d := by omega
    have hjq : j < q := by omega
    refine ⟨⟨j, hjd⟩, hjq, ?_, ?_⟩
    · have hjr : (j : ℝ) < r := by
        have hceil_gt : ((Nat.ceil r - 1 : ℕ) : ℝ) < r := by
          have := Nat.ceil_lt_add_one (le_of_lt hr0)
          have h1 : ((Nat.ceil r : ℕ) : ℝ) < r + 1 := by exact_mod_cast this
          have h2 : (((Nat.ceil r - 1 : ℕ) : ℝ)) = (Nat.ceil r : ℝ) - 1 := by
            rw [Nat.cast_sub hceil1]
            norm_num
          linarith
        exact hceil_gt
      have hleft : (j : ℝ) / d < x := by
        rw [div_lt_iff₀ hd]
        simpa [r, mul_comm] using hjr
      exact hleft
    · have hright : x ≤ ((j + 1 : ℕ) : ℝ) / d := by
        rw [le_div_iff₀ hd]
        have hceil_le : r ≤ Nat.ceil r := Nat.le_ceil r
        have hj1 : j + 1 = Nat.ceil r := by omega
        simpa [r, hj1, mul_comm] using hceil_le
      exact hright

/-- 网格端点的完整累计积分恒等式（`0<q≤d`）。 -/
theorem setIntegral_spectralQuantile_Ioc_zero_q
    (θ : Fin d → ℝ) (q : ℕ) (hq0 : 0 < q) (hq : q ≤ d) :
    ∫ x in Set.Ioc (0 : ℝ) ((q : ℝ) / d), spectralQuantile θ x =
      (∑ j ∈ firstBins d q, θ j) / d := by
  classical
  rw [← ioc_biUnion_firstBins d q hq0 hq]
  rw [MeasureTheory.integral_biUnion_finset (firstBins d q)
    (fun j hj => measurableSet_Ioc) (firstBins_pairwiseDisjoint d q)]
  · exact sum_integral_firstBins θ q hq
  · intro j hj
    -- 每个 bin 上的常值函数可积。
    have hvol : volume (Set.Ioc (binLeft d j) (binRight d j)) ≠ ⊤ := by
      rw [volume_Ioc_bin j]
      exact ENNReal.ofReal_ne_top
    exact IntegrableOn.congr_fun
      (integrableOn_const (μ := volume) (s := Set.Ioc (binLeft d j) (binRight d j))
        (C := θ j) hvol)
      (fun x hx => (spectralQuantile_eq_on_bin θ j x hx).symm) measurableSet_Ioc

end Quantile

/-! ## 3. 固定端点的积分极限与风险比例 -/

section Limit

variable {α : Type*} [MeasurableSpace α] (μ : Measure α) [IsFiniteMeasure μ]

/-- 一致可积 + 几乎处处收敛给出 L¹ 收敛；这里单独封装 Mathlib 的 Vitali 路径。 -/
theorem eLpNorm_one_tendsto_zero_of_ui_ae
    {F : ℕ → α → ℝ} {Flim : α → ℝ}
    (hFui : UniformIntegrable F 1 μ)
    (hFlim : MemLp Flim 1 μ)
    (hFae : ∀ᵐ x ∂μ, Tendsto (fun n => F n x) atTop (𝓝 (Flim x))) :
    Tendsto (fun n => eLpNorm (F n - Flim) 1 μ) atTop (𝓝 0) := by
  exact MeasureTheory.tendsto_Lp_finite_of_tendsto_ae
    (p := 1) (by norm_num : 1 ≤ (1 : ENNReal)) ENNReal.one_ne_top
      hFui.aestronglyMeasurable hFlim hFui.unifIntegrable hFae

/-- 由 L¹ 收敛得到积分收敛。 -/
theorem integral_tendsto_of_eLpNorm_one
    {F : ℕ → α → ℝ} {Flim : α → ℝ}
    (hFint : ∀ n, Integrable (F n) μ)
    (hL1 : Tendsto (fun n => eLpNorm (F n - Flim) 1 μ) atTop (𝓝 0)) :
    Tendsto (fun n => ∫ x, F n x ∂μ) atTop (𝓝 (∫ x, Flim x ∂μ)) := by
  apply MeasureTheory.tendsto_integral_of_L1' Flim (Eventually.of_forall hFint)
  exact hL1

/-- **式 (11) 的严格充分条件版本**：在有限谱测度空间（通常取 `(0,1]` 上的 Lebesgue 测度）
上，截断谱 `F n` 与总谱 `G n` 均一致可积且 a.e. 收敛；若极限总积分 `M>0`，比例收敛到
`∫F∞/∫G∞`。

这里不假设弱收敛足够：UI 提供一阶质量不逃逸，`M>0` 防止分母消失。 -/
theorem risk_ratio_tendsto_of_ui_ae
    {F G : ℕ → α → ℝ} {Flim Glim : α → ℝ}
    (hFui : UniformIntegrable F 1 μ) (hGui : UniformIntegrable G 1 μ)
    (hFlim_mem : MemLp Flim 1 μ) (hGlim_mem : MemLp Glim 1 μ)
    (hFae : ∀ᵐ x ∂μ, Tendsto (fun n => F n x) atTop (𝓝 (Flim x)))
    (hGae : ∀ᵐ x ∂μ, Tendsto (fun n => G n x) atTop (𝓝 (Glim x)))
    (hM : 0 < ∫ x, Glim x ∂μ) :
    Tendsto (fun n => (∫ x, F n x ∂μ) / (∫ x, G n x ∂μ))
      atTop (𝓝 ((∫ x, Flim x ∂μ) / (∫ x, Glim x ∂μ))) := by
  have hFint : ∀ n, Integrable (F n) μ := fun n =>
    memLp_one_iff_integrable.mp (hFui.memLp n)
  have hGint : ∀ n, Integrable (G n) μ := fun n =>
    memLp_one_iff_integrable.mp (hGui.memLp n)
  have hFL1 := eLpNorm_one_tendsto_zero_of_ui_ae μ hFui hFlim_mem hFae
  have hGL1 := eLpNorm_one_tendsto_zero_of_ui_ae μ hGui hGlim_mem hGae
  have hFi := integral_tendsto_of_eLpNorm_one μ hFint hFL1
  have hGi := integral_tendsto_of_eLpNorm_one μ hGint hGL1
  exact hFi.div hGi (ne_of_gt hM)

/-- 端点移动时，区间指示函数在 `x≠α` 处收敛；单点 `x=α` 由 Lebesgue 测度忽略。 -/
theorem ioc_indicator_tendsto_of_endpoint_tendsto
    (a : ℕ → ℝ) (α : ℝ) (ha : Tendsto a atTop (𝓝 α)) (x : ℝ) (hxα : x ≠ α) :
    Tendsto (fun n => (Set.Ioc (0 : ℝ) (a n)).indicator (fun _ => (1 : ℝ)) x)
      atTop (𝓝 ((Set.Ioc (0 : ℝ) α).indicator (fun _ => (1 : ℝ)) x)) := by
  rcases lt_or_gt_of_ne hxα with hx | hx
  · by_cases hx0 : 0 < x
    · -- 0 < x < α：最终始终在区间内。
      have hev : ∀ᶠ n in atTop, x < a n := (tendsto_order.1 ha).1 x hx
      have htarget : x ∈ Set.Ioc (0 : ℝ) α := ⟨hx0, hx.le⟩
      refine tendsto_nhds_of_eventually_eq ?_
      filter_upwards [hev] with n hn
      have hnmem : x ∈ Set.Ioc (0 : ℝ) (a n) := ⟨hx0, hn.le⟩
      rw [Set.indicator_of_mem hnmem, Set.indicator_of_mem htarget]
    · -- x ≤ 0：始终在左开区间之外。
      have hxnonpos : x ≤ 0 := le_of_not_gt hx0
      have htarget : x ∉ Set.Ioc (0 : ℝ) α := fun h => (not_lt_of_ge hxnonpos) h.1
      refine tendsto_nhds_of_eventually_eq ?_
      filter_upwards with n
      have hnmem : x ∉ Set.Ioc (0 : ℝ) (a n) := fun h => (not_lt_of_ge hxnonpos) h.1
      rw [Set.indicator_of_notMem hnmem, Set.indicator_of_notMem htarget]
  · -- α < x：最终始终在区间外。
    have hev : ∀ᶠ n in atTop, a n < x := (tendsto_order.1 ha).2 x hx
    have htarget : x ∉ Set.Ioc (0 : ℝ) α := fun h => (not_le_of_gt hx) h.2
    refine tendsto_nhds_of_eventually_eq ?_
    filter_upwards [hev] with n hn
    have hnmem : x ∉ Set.Ioc (0 : ℝ) (a n) := fun h => (not_le_of_gt hn) h.2
    rw [Set.indicator_of_notMem hnmem, Set.indicator_of_notMem htarget]

/-- 由同一可积控制函数 `g` 支配的变端点谱截断，其 set integral 收敛。
`F n x = 1_(0,a_n](x) · f_n x`，`F∞ x = 1_(0,α](x) · f x`。
这里使用 DCT，因此比“仅有 UI”更强；它直接覆盖有统一可积谱包络的有限谱族。 -/
theorem setIntegral_truncated_tendsto_of_dominated
    {f : ℕ → ℝ → ℝ} {flim g : ℝ → ℝ} {a : ℕ → ℝ} {α : ℝ}
    (hfmeas : ∀ n, AEStronglyMeasurable (f n) volume)
    (hflimmeas : AEStronglyMeasurable flim volume)
    (hg : Integrable g volume)
    (hbound : ∀ n, ∀ᵐ x ∂volume, ‖f n x‖ ≤ g x)
    (hlim : ∀ᵐ x ∂volume, Tendsto (fun n => f n x) atTop (𝓝 (flim x)))
    (ha : Tendsto a atTop (𝓝 α)) :
    Tendsto (fun n => ∫ x in Set.Ioc (0 : ℝ) (a n), f n x) atTop
      (𝓝 (∫ x in Set.Ioc (0 : ℝ) α, flim x)) := by
  let cutF : ℕ → ℝ → ℝ := fun n x => (Set.Ioc (0 : ℝ) (a n)).indicator (f n) x
  let cutG : ℝ → ℝ := (Set.Ioc (0 : ℝ) α).indicator flim
  have hFmeas : ∀ n, AEStronglyMeasurable (cutF n) volume := fun n =>
    (hfmeas n).indicator measurableSet_Ioc
  have hgnn : ∀ᵐ x ∂volume, 0 ≤ g x := by
    filter_upwards [hbound 0] with x hx
    exact le_trans (norm_nonneg _) hx
  have hFbound : ∀ n, ∀ᵐ x ∂volume, ‖cutF n x‖ ≤ g x := by
    intro n
    filter_upwards [hbound n, hgnn] with x hx hg0
    by_cases h : x ∈ Set.Ioc (0 : ℝ) (a n)
    · simpa [cutF, Set.indicator_of_mem h] using hx
    · simp [cutF, Set.indicator_of_notMem h, hg0]
  have haeα : ∀ᵐ x ∂volume, x ≠ α := by
    rw [ae_iff]
    simpa using volume_singleton (a := α)
  have hFlim : ∀ᵐ x ∂volume, Tendsto (fun n => cutF n x) atTop (𝓝 (cutG x)) := by
    filter_upwards [hlim, haeα] with x hxlim hx
    have hind := ioc_indicator_tendsto_of_endpoint_tendsto a α ha x hx
    have hmul := hind.mul hxlim
    simpa [cutF, cutG, Set.indicator_apply] using hmul
  have hDCT := MeasureTheory.tendsto_integral_of_dominated_convergence g hFmeas hg hFbound hFlim
  simpa [cutF, cutG, MeasureTheory.integral_indicator measurableSet_Ioc] using hDCT

/-- **式 (11) 的最终比例形式**：分子端点 `a_n→α`，分母为总谱积分；
两者均由可积控制函数支配并几乎处处收敛，且极限总质量 `M>0`。 -/
theorem spectral_risk_ratio_tendsto_of_dominated
    {F G : ℕ → ℝ → ℝ} {Flim Glim g h : ℝ → ℝ} {a : ℕ → ℝ} {α : ℝ}
    (hFmeas : ∀ n, AEStronglyMeasurable (F n) volume)
    (hFlimmeas : AEStronglyMeasurable Flim volume)
    (hg : Integrable g volume)
    (hFbound : ∀ n, ∀ᵐ x ∂volume, ‖F n x‖ ≤ g x)
    (hFae : ∀ᵐ x ∂volume, Tendsto (fun n => F n x) atTop (𝓝 (Flim x)))
    (hGmeas : ∀ n, AEStronglyMeasurable (G n) volume)
    (hGlimmeas : AEStronglyMeasurable Glim volume)
    (hh : Integrable h volume)
    (hGbound : ∀ n, ∀ᵐ x ∂volume, ‖G n x‖ ≤ h x)
    (hGae : ∀ᵐ x ∂volume, Tendsto (fun n => G n x) atTop (𝓝 (Glim x)))
    (ha : Tendsto a atTop (𝓝 α))
    (hM : 0 < ∫ x, Glim x ∂volume) :
    Tendsto (fun n => (∫ x in Set.Ioc (0 : ℝ) (a n), F n x) / (∫ x, G n x ∂volume))
      atTop (𝓝 ((∫ x in Set.Ioc (0 : ℝ) α, Flim x) / (∫ x, Glim x ∂volume))) := by
  have hnum := setIntegral_truncated_tendsto_of_dominated
    hFmeas hFlimmeas hg hFbound hFae ha
  have hden := MeasureTheory.tendsto_integral_of_dominated_convergence
    h hGmeas hh hGbound hGae
  exact hnum.div hden (ne_of_gt hM)

/-- 已知分子、分母积分分别收敛时的极限除法版本。 -/
theorem risk_ratio_tendsto_of_integral_tendsto
    {F G : ℕ → α → ℝ} {A M : ℝ}
    (hFlim : Tendsto (fun n => ∫ x, F n x ∂μ) atTop (𝓝 A))
    (hGlim : Tendsto (fun n => ∫ x, G n x ∂μ) atTop (𝓝 M))
    (hM : 0 < M) :
    Tendsto (fun n => (∫ x, F n x ∂μ) / (∫ x, G n x ∂μ)) atTop (𝓝 (A / M)) := by
  exact hFlim.div hGlim (ne_of_gt hM)

/-- 仅弱收敛不够的反例：质量为 `d`、集中在 `1/d` 宽度 bin 上的尖峰。
其积分恒为 1，但函数本身在 `x>0` 处最终为 0，在 `x=0` 处发散，故 a.e. 极限为 0。
这说明若不假设一致可积/矩收敛，下尾积分或总均值极限不能由逐点/弱收敛推出。 -/
theorem escaping_spike_pointwise_zero :
    ∀ x : ℝ, x ≠ 0 → ∃ N : ℕ, ∀ n ≥ N,
      (if 0 < x ∧ x ≤ 1 / (n + 1 : ℝ) then (n + 1 : ℝ) else 0) = 0 := by
  intro x hx
  by_cases hxpos : 0 < x
  · obtain ⟨N, hN⟩ := exists_nat_gt (1 / x)
    refine ⟨N, fun n hn => ?_⟩
    have hn' : (N : ℝ) ≤ n := by exact_mod_cast hn
    have hx0 : 0 < x := hxpos
    have hn0 : 0 < (n + 1 : ℝ) := by positivity
    have hrecip : 1 / x < (n + 1 : ℝ) := by
      have hNx : 1 / x < (N : ℝ) := hN
      have hNn : (N : ℝ) ≤ n := hn'
      linarith
    have hprod : 1 < (n + 1 : ℝ) * x := by
      rw [div_lt_iff₀ hx0] at hrecip
      exact hrecip
    refine if_neg ?_
    intro hcond
    have hxle : x ≤ 1 / (n + 1 : ℝ) := hcond.2
    have hbound : (n + 1 : ℝ) * x ≤ 1 := by
      calc
        (n + 1 : ℝ) * x ≤ (n + 1 : ℝ) * (1 / (n + 1 : ℝ)) :=
          mul_le_mul_of_nonneg_left hxle (by positivity)
        _ = 1 := by field_simp
    linarith
  · simp [hxpos]

end Limit

/-! ## 4. 风险预算下最大可删除维数的极限 -/

section BudgetRank

open Filter

/-- `q` 是 `[0,d]` 中满足 `F(q/d)≤ε` 的最大网格点。
`Nat.findGreatest` 在空谓词时返回 0；因此另需 `h feasible 0` 才有意义。 -/
noncomputable def maxFeasibleRank (d : ℕ) (F : ℝ → ℝ) (ε : ℝ) : ℕ :=
  Nat.findGreatest (fun q => F ((q : ℝ) / d) ≤ ε) d

theorem maxFeasibleRank_le (d : ℕ) (F : ℝ → ℝ) (ε : ℝ) :
    maxFeasibleRank d F ε ≤ d :=
  Nat.findGreatest_le d

theorem maxFeasibleRank_feasible (d : ℕ) (F : ℝ → ℝ) (ε : ℝ)
    (h0 : F 0 ≤ ε) : F ((maxFeasibleRank d F ε : ℝ) / d) ≤ ε := by
  apply Nat.findGreatest_spec (m := 0) (P := fun q => F ((q : ℝ) / d) ≤ ε) (Nat.zero_le d)
  simpa using h0

theorem maxFeasibleRank_next_infeasible (d q : ℕ) (F : ℝ → ℝ) (ε : ℝ)
    (hq : q = maxFeasibleRank d F ε) (hqd : q < d) :
    ε < F (((q + 1 : ℕ) : ℝ) / d) := by
  subst q
  unfold maxFeasibleRank at hqd ⊢
  by_contra h
  have hle : F (((Nat.findGreatest (fun q => F ((q : ℝ) / d) ≤ ε) d + 1 : ℕ) : ℝ) / d) ≤ ε :=
    le_of_not_gt h
  have hleD : Nat.findGreatest (fun q => F ((q : ℝ) / d) ≤ ε) d + 1 ≤ d := by omega
  have hmax := Nat.le_findGreatest (P := fun q => F ((q : ℝ) / d) ≤ ε) hleD hle
  omega

/-- **最大可行秩的右侧拒绝**：若 `F β>ε` 且 `β≤q/d`，则 `q` 不可行。 -/
theorem infeasible_of_budget_below_at_right (d q : ℕ) (F : ℝ → ℝ) (ε β : ℝ)
    (hmono : Monotone F) (hqβ : β ≤ (q : ℝ) / d) (hβ : ε < F β) :
    ¬ F ((q : ℝ) / d) ≤ ε := by
  intro hq
  exact (not_le_of_gt hβ) ((hmono hqβ).trans hq)

/-- 维度趋于无穷时，`1/d→0`。 -/
theorem one_div_d_tendsto_zero (d : ℕ → ℕ) (hd : Tendsto d atTop atTop) :
    Tendsto (fun n => 1 / (d n : ℝ)) atTop (𝓝 0) := by
  have hcast : Tendsto (fun n => (d n : ℝ)) atTop atTop :=
    tendsto_natCast_atTop_atTop.comp hd
  have h := tendsto_inv_atTop_zero.comp hcast
  convert h using 1
  funext n
  simp [one_div]

/-- **左侧可行点给出最大秩下界**：`q_max/d > β-1/d`。 -/
theorem maxRank_ratio_gt_of_feasible_left
    (d q : ℕ) (F : ℝ → ℝ) (ε β : ℝ)
    (hmono : Monotone F) (hβ : F β ≤ ε) (hβ0 : 0 ≤ β)
    (hqmax : q = maxFeasibleRank d F ε) (hdpos : 0 < d) (hβ1 : β ≤ 1) :
    β - 1 / (d : ℝ) < (q : ℝ) / d := by
  classical
  let r := Nat.floor ((d : ℝ) * β)
  have hdR0 : 0 ≤ (d : ℝ) := by positivity
  have hdβ0 : 0 ≤ (d : ℝ) * β := mul_nonneg hdR0 hβ0
  have hrβ : (r : ℝ) ≤ (d : ℝ) * β := Nat.floor_le hdβ0
  have hβlt : (d : ℝ) * β < (r : ℝ) + 1 := by
    have := Nat.lt_floor_add_one ((d : ℝ) * β)
    exact_mod_cast this
  have hrd : β - 1 / (d : ℝ) < (r : ℝ) / d := by
    have hdR : (0 : ℝ) < d := by exact_mod_cast hdpos
    have hmul : (d : ℝ) * β < (r : ℝ) + 1 := hβlt
    have hdiv : β < ((r : ℝ) + 1) / (d : ℝ) := by
      rw [lt_div_iff₀ hdR]
      simpa [mul_comm] using hmul
    have hsplit : ((r : ℝ) + 1) / (d : ℝ) = (r : ℝ) / d + 1 / (d : ℝ) := by
      rw [add_div]
    linarith
  have hrdβ : (r : ℝ) / d ≤ β := by
    have hdR : (0 : ℝ) < d := by exact_mod_cast hdpos
    rw [div_le_iff₀ hdR]
    simpa [mul_comm] using hrβ
  have hrle : r ≤ d := by
    have hdR : (0 : ℝ) < d := by exact_mod_cast hdpos
    have hdr : (r : ℝ) ≤ (d : ℝ) := by
      calc
        (r : ℝ) ≤ (d : ℝ) * β := hrβ
        _ ≤ (d : ℝ) * 1 := mul_le_mul_of_nonneg_left hβ1 hdR.le
        _ = (d : ℝ) := mul_one _
    exact_mod_cast hdr
  have hfeas : F ((r : ℝ) / d) ≤ ε := (hmono hrdβ).trans hβ
  have hqr : r ≤ q := by
    rw [hqmax]
    exact Nat.le_findGreatest hrle hfeas
  have hdR : (0 : ℝ) < d := by exact_mod_cast hdpos
  have hqR : (r : ℝ) ≤ (q : ℝ) := by exact_mod_cast hqr
  calc
    β - 1 / (d : ℝ) < (r : ℝ) / d := hrd
    _ ≤ (q : ℝ) / d := div_le_div_of_nonneg_right hqR hdR.le

/-- 升序谱前 `d` 项之和就是总谱质量。 -/
theorem topSum_all (θ : Fin d → ℝ) : topSum θ d = spectrumMass θ := by
  unfold topSum spectrumMass
  apply Finset.sum_congr rfl
  intro i _
  simp [i.isLt]

/-- **有限谱的网格风险比例恒等式**：`0<q≤d` 时，归一化累计分位积分
正好是式 (11) 的前 `q` 个升序特征值质量除以总质量。 -/
theorem spectralRiskRatio_at_grid (θ : Fin d → ℝ) (q : ℕ)
    (hq0 : 0 < q) (hq : q ≤ d) (hS : spectrumMass θ ≠ 0) :
    (∫ x in Set.Ioc (0 : ℝ) ((q : ℝ) / d), spectralQuantile θ x) /
        (∫ x in Set.Ioc (0 : ℝ) 1, spectralQuantile θ x) =
      topSum θ q / spectrumMass θ := by
  have hd0 : 0 < d := lt_of_lt_of_le hq0 hq
  have hdR : (d : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hd0)
  have hqint := setIntegral_spectralQuantile_Ioc_zero_q θ q hq0 hq
  have hfull := setIntegral_spectralQuantile_Ioc_zero_q θ d hd0 le_rfl
  have hfirst : (∑ j ∈ firstBins d q, θ j) = topSum θ q := by
    rw [topSum_eq_filter]
    rfl
  have hall : (∑ j ∈ firstBins d d, θ j) = spectrumMass θ := by
    calc
      (∑ j ∈ firstBins d d, θ j) = topSum θ d := by
        rw [topSum_eq_filter]
        rfl
      _ = spectrumMass θ := topSum_all θ
  have hd1 : (d : ℝ) / d = 1 := div_self hdR
  rw [hqint]
  conv_lhs => rw [← hd1]
  rw [hfull, hfirst, hall]
  field_simp [hdR, hS]

/-- **右侧超预算点给出最大秩上界**：若 `F γ>ε` 且 `γ≤q/d`，矛盾。 -/
theorem maxRank_ratio_lt_of_infeasible_right
    (d q : ℕ) (F : ℝ → ℝ) (ε γ : ℝ)
    (hmono : Monotone F) (hγ : ε < F γ)
    (hqmax : q = maxFeasibleRank d F ε) (h0 : F 0 ≤ ε) :
    (q : ℝ) / d < γ := by
  by_contra h
  have hγq : γ ≤ (q : ℝ) / d := le_of_not_gt h
  have hfeas : F ((q : ℝ) / d) ≤ ε := by
    rw [hqmax]
    exact maxFeasibleRank_feasible d F ε h0
  exact infeasible_of_budget_below_at_right d q F ε γ hmono hγq hγ hfeas

/-- 固定可行左端点与超预算右端点时的双侧网格夹逼。 -/
theorem maxRank_ratio_bracket
    (d q : ℕ) (F : ℝ → ℝ) (ε β γ : ℝ)
    (hmono : Monotone F) (hβ : F β ≤ ε) (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1)
    (hγ : ε < F γ) (hqmax : q = maxFeasibleRank d F ε)
    (h0 : F 0 ≤ ε) (hdpos : 0 < d) :
    β - 1 / (d : ℝ) < (q : ℝ) / d ∧ (q : ℝ) / d < γ := by
  exact ⟨maxRank_ratio_gt_of_feasible_left d q F ε β hmono hβ hβ0 hqmax hdpos hβ1,
    maxRank_ratio_lt_of_infeasible_right d q F ε γ hmono hγ hqmax h0⟩

/-- 固定最终可行左、右端点时，对所有充分大的 `n` 成立双侧网格夹逼。 -/
theorem maxRank_ratio_eventually_bracket
    (d q : ℕ → ℕ) (F : ℕ → ℝ → ℝ) (ε β γ : ℝ)
    (hmono : ∀ n, Monotone (F n))
    (hβ : ∀ᶠ n in atTop, F n β ≤ ε) (hγ : ∀ᶠ n in atTop, ε < F n γ)
    (hqmax : ∀ n, q n = maxFeasibleRank (d n) (F n) ε)
    (h0 : ∀ n, F n 0 ≤ ε) (hdpos : ∀ n, 0 < d n)
    (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1) :
    ∀ᶠ n in atTop,
      β - 1 / (d n : ℝ) < (q n : ℝ) / d n ∧ (q n : ℝ) / d n < γ := by
  filter_upwards [hβ, hγ] with n hnβ hnγ
  exact maxRank_ratio_bracket (d n) (q n) (F n) ε β γ
    (hmono n) hnβ hβ0 hβ1 hnγ (hqmax n) (h0 n) (hdpos n)

/-- **式 (12) 的聚点夹逼**：若 `r` 是删除比例沿任意子列的极限，
则它不小于任一最终严格可行左端点 `β`，也不大于任一最终超预算右端点 `γ`。
对 `β↑a_ε`、`γ↓b_ε` 即得 `a_ε≤r≤b_ε`。 -/
theorem maxRank_ratio_cluster_bounds
    (d q : ℕ → ℕ) (F : ℕ → ℝ → ℝ) (ε β γ r : ℝ)
    (hd : Tendsto d atTop atTop)
    (φ : ℕ → ℕ) (hφ : Tendsto φ atTop atTop)
    (hr : Tendsto (fun n => (q (φ n) : ℝ) / d (φ n)) atTop (𝓝 r))
    (hmono : ∀ n, Monotone (F n))
    (hβ : ∀ᶠ n in atTop, F n β ≤ ε) (hγ : ∀ᶠ n in atTop, ε < F n γ)
    (hqmax : ∀ n, q n = maxFeasibleRank (d n) (F n) ε)
    (h0 : ∀ n, F n 0 ≤ ε) (hdpos : ∀ n, 0 < d n)
    (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1) :
    β ≤ r ∧ r ≤ γ := by
  have hB := maxRank_ratio_eventually_bracket d q F ε β γ hmono hβ hγ
    hqmax h0 hdpos hβ0 hβ1
  have hBφ : ∀ᶠ n in atTop,
      β - 1 / (d (φ n) : ℝ) ≤ (q (φ n) : ℝ) / d (φ n) ∧
        (q (φ n) : ℝ) / d (φ n) ≤ γ := by
    filter_upwards [hφ.eventually hB] with n hn
    exact ⟨hn.1.le, hn.2.le⟩
  have hdφ : Tendsto (fun n => d (φ n)) atTop atTop := hd.comp hφ
  have hinv0 : Tendsto (fun n => 1 / (d (φ n) : ℝ)) atTop (𝓝 0) :=
    one_div_d_tendsto_zero (fun n => d (φ n)) hdφ
  have hlower : Tendsto (fun n => β - 1 / (d (φ n) : ℝ)) atTop (𝓝 β) := by
    convert tendsto_const_nhds.sub hinv0 using 1
    simp
  have hLowLE : (fun n => β - 1 / (d (φ n) : ℝ)) ≤ᶠ[atTop]
      (fun n => (q (φ n) : ℝ) / d (φ n)) :=
    hBφ.mono fun _ hn => hn.1
  have hUp : ∀ᶠ n in atTop, (q (φ n) : ℝ) / d (φ n) ≤ γ :=
    hBφ.mono fun _ hn => hn.2
  exact ⟨tendsto_le_of_eventuallyLE hlower hr hLowLE, le_of_tendsto hr hUp⟩

/-- **式 (12) 的唯一穿越点极限**：若 `α` 的任意小邻域内都能找到左端点 `β`，
使 `F_n β≤ε` 最终成立，以及右端点 `γ`，使 `ε<F_n γ` 最终成立，
且 `d_n→∞`，则 `q_{ε,n}/d_n→α`。

这里不要求 `F_n` 一致收敛，也不要求极限函数连续；只使用每个 `F_n` 的
单调性、固定测试点处的预算最终符号和最大可行网格点定义。 -/
theorem maxRank_ratio_tendsto_of_eventual_two_sided_crossing
    (d q : ℕ → ℕ) (F : ℕ → ℝ → ℝ) (ε α : ℝ)
    (hmono : ∀ n, Monotone (F n)) (hd : Tendsto d atTop atTop)
    (hqmax : ∀ n, q n = maxFeasibleRank (d n) (F n) ε)
    (h0 : ∀ n, F n 0 ≤ ε) (hdpos : ∀ n, 0 < d n)
    (hleft : ∀ δ : ℝ, 0 < δ → ∃ β : ℝ,
      0 ≤ β ∧ β ≤ 1 ∧ α - δ < β ∧ β ≤ α ∧ ∀ᶠ n in atTop, F n β ≤ ε)
    (hright : ∀ δ : ℝ, 0 < δ → ∃ γ : ℝ,
      0 ≤ γ ∧ γ ≤ 1 ∧ α ≤ γ ∧ γ < α + δ ∧ ∀ᶠ n in atTop, ε < F n γ) :
    Tendsto (fun n => (q n : ℝ) / d n) atTop (𝓝 α) := by
  rw [Metric.tendsto_atTop]
  intro η hη
  obtain ⟨β, hβ0, hβ1, hβclos, hβα, hβfeas⟩ := hleft (η / 3) (by positivity)
  obtain ⟨γ, hγ0, hγ1, hαγ, hγclos, hγbad⟩ := hright (η / 3) (by positivity)
  have hinv : Tendsto (fun n => 1 / (d n : ℝ)) atTop (𝓝 0) :=
    one_div_d_tendsto_zero d hd
  have hev : ∀ᶠ n in atTop, 1 / (d n : ℝ) < η / 3 := by
    have := hinv.eventually (Iio_mem_nhds (by positivity : (0 : ℝ) < η / 3))
    filter_upwards [this] with n hn
    simpa using hn
  have hevAll : ∀ᶠ n in atTop,
      1 / (d n : ℝ) < η / 3 ∧ F n β ≤ ε ∧ ε < F n γ := by
    filter_upwards [hev, hβfeas, hγbad] with n hinv hβ hγ
    exact ⟨hinv, hβ, hγ⟩
  obtain ⟨N, hN⟩ := Filter.eventually_atTop.mp hevAll
  refine ⟨N, fun n hn => ?_⟩
  obtain ⟨hninv, hnβ, hnγ⟩ := hN n hn
  have hbracket := maxRank_ratio_bracket (d n) (q n) (F n) ε β γ
    (hmono n) hnβ hβ0 hβ1 hnγ (hqmax n) (h0 n) (hdpos n)
  rw [Real.dist_eq, abs_lt]
  constructor <;> linarith

/-- 固定测试点处的极限严格预算符号给出最终符号。 -/
theorem eventually_budget_of_tendsto_lt
    {f : ℕ → ℝ} {a ε : ℝ} (hf : Tendsto f atTop (𝓝 a)) (ha : a < ε) :
    ∀ᶠ n in atTop, f n ≤ ε := by
  have hev := hf.eventually (Iio_mem_nhds ha)
  filter_upwards [hev] with n hn
  exact hn.le

theorem eventually_budget_of_tendsto_gt
    {f : ℕ → ℝ} {a ε : ℝ} (hf : Tendsto f atTop (𝓝 a)) (ha : ε < a) :
    ∀ᶠ n in atTop, ε < f n := by
  exact hf.eventually (Ioi_mem_nhds ha)

/-- **式 (12) 的极限函数版本**：每个 `F_n` 单调；在任意接近 `α` 的左、右
测试点上，`F_n β→F β<ε`、`F_n γ→F γ>ε`。则最大可行删除比例收敛到 `α`。 -/
theorem maxRank_ratio_tendsto_of_limit_two_sided_crossing
    (d q : ℕ → ℕ) (F : ℕ → ℝ → ℝ) (Flim : ℝ → ℝ) (ε α : ℝ)
    (hmono : ∀ n, Monotone (F n)) (hd : Tendsto d atTop atTop)
    (hqmax : ∀ n, q n = maxFeasibleRank (d n) (F n) ε)
    (h0 : ∀ n, F n 0 ≤ ε) (hdpos : ∀ n, 0 < d n)
    (hF : ∀ x, Tendsto (fun n => F n x) atTop (𝓝 (Flim x)))
    (hleft : ∀ δ : ℝ, 0 < δ → ∃ β : ℝ,
      0 ≤ β ∧ β ≤ 1 ∧ α - δ < β ∧ β ≤ α ∧ Flim β < ε)
    (hright : ∀ δ : ℝ, 0 < δ → ∃ γ : ℝ,
      0 ≤ γ ∧ γ ≤ 1 ∧ α ≤ γ ∧ γ < α + δ ∧ ε < Flim γ) :
    Tendsto (fun n => (q n : ℝ) / d n) atTop (𝓝 α) := by
  apply maxRank_ratio_tendsto_of_eventual_two_sided_crossing
    d q F ε α hmono hd hqmax h0 hdpos
  · intro δ hδ
    obtain ⟨β, hβ0, hβ1, hβclose, hβα, hβ⟩ := hleft δ hδ
    exact ⟨β, hβ0, hβ1, hβclose, hβα,
      eventually_budget_of_tendsto_lt (hF β) hβ⟩
  · intro δ hδ
    obtain ⟨γ, hγ0, hγ1, hαγ, hγclose, hγ⟩ := hright δ hδ
    exact ⟨γ, hγ0, hγ1, hαγ, hγclose,
      eventually_budget_of_tendsto_gt (hF γ) hγ⟩

end BudgetRank

/-! ## 5. 式 (13)：最小保留秩与 rank99 -/

section RetainedRank

open Filter

variable {d : ℕ}

/-- 删除 `q=d-k` 个最小方向后，保留的 `k` 个最大方向的谱质量。
在升序谱中它就是尾部和 `bottomSum θ q`。 -/
def retainedEnergy (θ : Fin d → ℝ) (k : ℕ) : ℝ :=
  bottomSum θ (d - k)

/-- 式 (13) 的直接离散定义：在 `[0,d]` 中寻找最大的可行删除秩。
最小保留秩随后定义为 `d-q`，并在下面证明其最小性。 -/
noncomputable def maxRiskDeleteRank (θ : Fin d → ℝ) (ε : ℝ) : ℕ :=
  Nat.findGreatest (fun q => topSum θ q ≤ ε * spectrumMass θ) d

/-- 式 (13) 的最小保留秩候选；`minRetainedRank_is_minimal` 证明最小性。 -/
noncomputable def minRetainedRank (θ : Fin d → ℝ) (ε : ℝ) : ℕ :=
  d - maxRiskDeleteRank θ ε

theorem maxRiskDeleteRank_le (θ : Fin d → ℝ) (ε : ℝ) :
    maxRiskDeleteRank θ ε ≤ d :=
  Nat.findGreatest_le d

theorem maxRiskDeleteRank_feasible (θ : Fin d → ℝ) (ε : ℝ)
    (hε : 0 ≤ ε) (hS : 0 ≤ spectrumMass θ) :
    topSum θ (maxRiskDeleteRank θ ε) ≤ ε * spectrumMass θ := by
  apply Nat.findGreatest_spec (m := 0)
    (P := fun q => topSum θ q ≤ ε * spectrumMass θ) (Nat.zero_le d)
  have hzero : topSum θ 0 = 0 := by
    unfold topSum
    apply Finset.sum_eq_zero
    intro i hi
    simp
  rw [hzero]
  exact mul_nonneg hε hS

theorem maxRiskDeleteRank_maximal (θ : Fin d → ℝ) (ε : ℝ) {q : ℕ}
    (hqd : q ≤ d)
    (hq : topSum θ q ≤ ε * spectrumMass θ) :
    q ≤ maxRiskDeleteRank θ ε := by
  exact Nat.le_findGreatest
    (P := fun q => topSum θ q ≤ ε * spectrumMass θ) hqd hq

/-- **删除风险预算与保留能量预算完全等价**：若 `q+k=d`，则
`C_q≤εS ↔ (1-ε)S≤E_k`。此恒等式不需要排序，但 `topSum/bottomSum`
分别表示前 `q` 项与后 `k` 项。 -/
theorem retention_budget_iff (θ : Fin d → ℝ) (ε : ℝ) {q k : ℕ}
    (hqk : q + k = d) :
    topSum θ q ≤ ε * spectrumMass θ ↔
      (1 - ε) * spectrumMass θ ≤ retainedEnergy θ k := by
  have hqle : q ≤ d := by omega
  have hsplit := topSum_add_bottomSum θ q hqle
  have hsplit' : topSum θ q + bottomSum θ q = spectrumMass θ := by
    simpa only [spectrumMass] using hsplit
  have hdq : d - k = q := by omega
  unfold retainedEnergy
  rw [hdq]
  constructor <;> intro h <;> nlinarith

/-- **式 (13) 的可行性**：`k_ε=d-q_ε` 满足保留能量至少为 `(1-ε)S`。 -/
theorem minRetainedRank_feasible (θ : Fin d → ℝ) (ε : ℝ)
    (hε : 0 ≤ ε) (hS : 0 ≤ spectrumMass θ) :
    (1 - ε) * spectrumMass θ ≤ retainedEnergy θ (minRetainedRank θ ε) := by
  have hqle := maxRiskDeleteRank_le θ ε
  have hqk : maxRiskDeleteRank θ ε + minRetainedRank θ ε = d := by
    unfold minRetainedRank
    omega
  exact (retention_budget_iff θ ε hqk).mp
    (maxRiskDeleteRank_feasible θ ε hε hS)

/-- **式 (13) 的最小性**：任何 `m<k_ε` 都不能达到保留能量预算。 -/
theorem minRetainedRank_is_minimal (θ : Fin d → ℝ) (ε : ℝ) {m : ℕ}
    (hm : m < minRetainedRank θ ε) :
    retainedEnergy θ m < (1 - ε) * spectrumMass θ := by
  have hqle := maxRiskDeleteRank_le θ ε
  have hkdef : minRetainedRank θ ε = d - maxRiskDeleteRank θ ε := rfl
  have hkle : minRetainedRank θ ε ≤ d := Nat.sub_le _ _
  have hmd : m ≤ d := by omega
  have hq' : d - m ≤ d := Nat.sub_le _ _
  have hq'm : d - m + m = d := by omega
  by_contra h
  have hbudget : (1 - ε) * spectrumMass θ ≤ retainedEnergy θ m := le_of_not_gt h
  have hdel : topSum θ (d - m) ≤ ε * spectrumMass θ :=
    (retention_budget_iff θ ε hq'm).mpr hbudget
  have hmax := maxRiskDeleteRank_maximal θ ε hq' hdel
  omega

/-- 若 `q+k=d`，则归一化保留比例满足 `k/d=1-q/d`。 -/
theorem retainedRatio_eq_one_minus_deleted (d q k : ℕ)
    (hqk : q + k = d) (hd : 0 < d) :
    (k : ℝ) / d = 1 - (q : ℝ) / d := by
  have hdR : (d : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hd)
  have hcast : (k : ℝ) = (d : ℝ) - (q : ℝ) := by
    have hsum : (q : ℝ) + (k : ℝ) = (d : ℝ) := by exact_mod_cast hqk
    linarith
  rw [hcast, sub_div]
  field_simp [hdR]

/-- **补秩比例的极限**：删除比例 `q_n/d_n→α` 且 `k_n=d_n-q_n`，
则最小保留比例 `k_n/d_n→1-α`。 -/
theorem retainedRatio_tendsto_of_deletedRatio
    (d q : ℕ → ℕ) {α : ℝ}
    (hqd : ∀ n, q n ≤ d n) (hdpos : ∀ n, 0 < d n)
    (hq : Tendsto (fun n => (q n : ℝ) / d n) atTop (𝓝 α)) :
    Tendsto (fun n => ((d n - q n : ℕ) : ℝ) / d n) atTop (𝓝 (1 - α)) := by
  have heq : (fun n => ((d n - q n : ℕ) : ℝ) / d n) =
      fun n => 1 - (q n : ℝ) / d n := by
    funext n
    exact retainedRatio_eq_one_minus_deleted (d n) (q n) (d n - q n)
      (by have := hqd n; omega) (hdpos n)
  rw [heq]
  exact tendsto_const_nhds.sub hq

/-- **式 (13) 的最终极限定理**：在式 (12) 的左右穿越条件下，
最小保留秩比例收敛到 `1-α`。 -/
theorem minRetainedRankRatio_tendsto_of_limit_two_sided_crossing
    (d q : ℕ → ℕ) (F : ℕ → ℝ → ℝ) (Flim : ℝ → ℝ) (ε α : ℝ)
    (hmono : ∀ n, Monotone (F n)) (hd : Tendsto d atTop atTop)
    (hqmax : ∀ n, q n = maxFeasibleRank (d n) (F n) ε)
    (h0 : ∀ n, F n 0 ≤ ε) (hdpos : ∀ n, 0 < d n)
    (hF : ∀ x, Tendsto (fun n => F n x) atTop (𝓝 (Flim x)))
    (hleft : ∀ δ : ℝ, 0 < δ → ∃ β : ℝ,
      0 ≤ β ∧ β ≤ 1 ∧ α - δ < β ∧ β ≤ α ∧ Flim β < ε)
    (hright : ∀ δ : ℝ, 0 < δ → ∃ γ : ℝ,
      0 ≤ γ ∧ γ ≤ 1 ∧ α ≤ γ ∧ γ < α + δ ∧ ε < Flim γ) :
    Tendsto (fun n => ((d n - q n : ℕ) : ℝ) / d n) atTop (𝓝 (1 - α)) := by
  have hqlim := maxRank_ratio_tendsto_of_limit_two_sided_crossing
    d q F Flim ε α hmono hd hqmax h0 hdpos hF hleft hright
  exact retainedRatio_tendsto_of_deletedRatio d q
    (fun n => by
      have hle := maxFeasibleRank_le (d n) (F n) ε
      rw [hqmax n]
      exact hle)
    hdpos hqlim

/-- **式 (13) 的直接序列形式**：若式 (12) 的最大风险删除秩比例趋于 `α`，
则由 `k_ε=d-q_ε` 定义的最小保留秩比例趋于 `1-α`。 -/
theorem minRetainedRankRatio_tendsto_of_deletedRatio
    (d : ℕ → ℕ) (θ : ∀ n, Fin (d n) → ℝ) (ε : ℝ) {α : ℝ}
    (hdpos : ∀ n, 0 < d n)
    (hq : Tendsto (fun n => (maxRiskDeleteRank (θ n) ε : ℝ) / d n)
      atTop (𝓝 α)) :
    Tendsto (fun n => (minRetainedRank (θ n) ε : ℝ) / d n)
      atTop (𝓝 (1 - α)) := by
  exact retainedRatio_tendsto_of_deletedRatio d
    (fun n => maxRiskDeleteRank (θ n) ε)
    (fun n => maxRiskDeleteRank_le (θ n) ε) hdpos hq

end RetainedRank

end ConsumerRiskSpectrum
