import Mathlib

/-!
DEV §2.2.119.4：语义锥（hinge）约束的三条代数事实。

背景：§2.2.119 证明只有「共用单射端 / 冻结锚 / 配对 identity」三类资源对**相对正交帧**
有信号；§2.2.119.3 又证明共用教师端在 pooled 级不可达。剩下的候选是把「文本是有损压缩
⇒ 文本对应 Z 的一个区域」写成**锥**约束而不是等式：

  L_cone = relu(τ - cos(ẑ_i, sg ẑ_t)) + λ_t relu(τ - cos(ẑ_t, sg ẑ_i))，  τ ∈ (0,1)。

C1 `hinge_zero_iff`：hinge 恰在锥内为零、锥外为正，故它是「只在锥外施力」的约束。
C2 `cone_bounds_displacement`：单位向量满足 ⟨R a, a⟩ ≥ τ 时，位移满足
  ‖R a - a‖² ≤ 2 (1 - τ)；τ → 1 时位移 → 0。
C3 `cone_tight_fixes_frame`：若对所有单位 a 都有 ⟨R a, a⟩ = 1，则 R a = a；即 τ = 1
  退化为 §2.2.119 的 G2 identity 定帧。
C4 `cone_relative_budget`：锥是**相对**预算——`‖a_⊥‖² ≤ (1/τ²-1)‖a_∥‖² ⟺ cos ≥ τ`。
  故 τ=.5 允许正交分量达平行分量的 √3 倍；锥被满足后再压细节无收益，而整体放大
  平行分量同样满足它（这是「共享分量膨胀可以伪装对齐」的代数根源）。
C5a/C5b：集合口径（一个词对应多条 caption 的方向均值）的集中度 `‖u‖ ≤ 1` 与放大
  恒等式 `⟪z,u⟫ = (1/n)Σ_j⟪z,e_j⟫`。该放大因子是**每词常数**，只改变分数的绝对
  尺度（从而改变共享阈值 τ 对各词的严格度），**不改变**词内排序或 AP。
C6/C7：中心化口径的代数约束——**同空间**均值把共模逐位消掉（`(x+c)-(m+c)=x-m`），
  而**错中心**把共模留在中心化向量里（`(x+c)-m=(x-m)+c`），与 C1 合起来正是
  「错中心 ⇒ 余弦被共模抬高、hinge 被廉价满足」的实现级陷阱。

边界：只形式化有限维实内积空间的代数不等式。不涉及余弦的 eps 归一化实现、优化动力学、
权重/温度、真实特征，也不证明「锥约束在训练中可达」或「τ 多少能对齐」——后者是
DEV §2.2.119.4(1) 的只读精度曲线给出的经验问题。C2 给的是**上界**：满足锥约束仍允许
残余旋转，故锥**不是**完全定帧。
-/

namespace ConeAlignment

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- C1：hinge `relu(τ - c)` 为零当且仅当 `c ≥ τ`（锥内不施力）。 -/
theorem hinge_zero_iff (τ c : ℝ) : max 0 (τ - c) = 0 ↔ τ ≤ c := by
  constructor
  · intro h
    have hle : τ - c ≤ 0 := by
      have h1 : τ - c ≤ max 0 (τ - c) := le_max_right _ _
      linarith
    linarith
  · intro h
    exact max_eq_left (by linarith)

/-- C2：锥约束把帧位移压到 `‖R a - a‖² ≤ 2 (1 - τ)`（单位向量口径）。 -/
theorem cone_bounds_displacement (R : E →ₗᵢ[ℝ] E) (a : E) (τ : ℝ)
    (ha : ‖a‖ = 1) (htau : τ ≤ ⟪R a, a⟫_ℝ) :
    ‖R a - a‖ ^ 2 ≤ 2 * (1 - τ) := by
  have hR : ‖R a‖ = 1 := by rw [R.norm_map, ha]
  have hsq : ‖R a - a‖ ^ 2 = ‖R a‖ ^ 2 - 2 * ⟪R a, a⟫_ℝ + ‖a‖ ^ 2 := by
    rw [norm_sub_sq_real]
  rw [hsq, hR, ha]
  linarith

/-- C3：若锥完全收紧（所有单位向量的内积都等于 1），则 `R` 在单位球上不动。 -/
theorem cone_tight_fixes_frame (R : E →ₗᵢ[ℝ] E) (a : E) (ha : ‖a‖ = 1)
    (h : ⟪R a, a⟫_ℝ = 1) : R a = a := by
  have hR : ‖R a‖ = 1 := by rw [R.norm_map, ha]
  have hsq : ‖R a - a‖ ^ 2 = ‖R a‖ ^ 2 - 2 * ⟪R a, a⟫_ℝ + ‖a‖ ^ 2 := by
    rw [norm_sub_sq_real]
  have hzero : ‖R a - a‖ ^ 2 = 0 := by rw [hsq, hR, ha, h]; norm_num
  exact sub_eq_zero.mp (norm_eq_zero.mp (pow_eq_zero_iff (n := 2) (by norm_num) |>.mp hzero))

/-- C4：锥是**相对预算**，不是绝对预算。

单位向量 `a` 相对单位轴 `w` 分解为 `a = c • w + (a - c • w)`（`c = ⟪a,w⟫`），则

  `‖a - c • w‖² ≤ (1/τ² - 1) · c²  ⟺  τ ≤ c`,

即「余弦 ≥ τ」与「正交分量相对平行分量的平方比 ≤ `1/τ² - 1`」**精确等价**。所以
`τ = .5` 允许正交分量达到平行分量的 `√3` 倍——锥在相对意义上很松，但它一旦被满足，
再压缩私有细节**不再**带来收益，而把平行分量整体放大**同样**满足它。这条等式是
「锥只罚角度、私有细节免费」的可证版本，也是「共享分量膨胀可以伪装对齐」的代数根源。 -/
theorem cone_relative_budget (a w : E) (τ c : ℝ)
    (ha : ‖a‖ = 1) (hw : ‖w‖ = 1) (hc : ⟪a, w⟫_ℝ = c)
    (hτ0 : 0 < τ) (hc0 : 0 ≤ c) :
    ‖a - c • w‖ ^ 2 ≤ (1 / τ ^ 2 - 1) * c ^ 2 ↔ τ ≤ c := by
  have hperp : ‖a - c • w‖ ^ 2 = 1 - c ^ 2 := by
    have hsq : ‖a - c • w‖ ^ 2 = ‖a‖ ^ 2 - 2 * ⟪a, c • w⟫_ℝ + ‖c • w‖ ^ 2 := by
      rw [norm_sub_sq_real]
    have h2 : ⟪a, c • w⟫_ℝ = c * c := by
      rw [inner_smul_right, hc]
    have h3 : ‖c • w‖ ^ 2 = c ^ 2 := by
      rw [norm_smul, hw, mul_one, Real.norm_eq_abs, sq_abs]
    rw [hsq, ha, h2, h3]; ring
  have hτ2 : (0 : ℝ) < τ ^ 2 := by positivity
  have hkey : (1 / τ ^ 2 - 1) * c ^ 2 = c ^ 2 / τ ^ 2 - c ^ 2 := by
    field_simp
  rw [hperp, hkey]
  constructor
  · intro h
    have h1 : 1 ≤ c ^ 2 / τ ^ 2 := by linarith
    have h2 : τ ^ 2 ≤ c ^ 2 := by
      have := (le_div_iff₀ hτ2).mp h1
      simpa using this
    have h3 : (c - τ) * (c + τ) ≥ 0 := by nlinarith
    have h4 : 0 < c + τ := by linarith
    nlinarith
  · intro h
    have h2 : τ ^ 2 ≤ c ^ 2 := by nlinarith [mul_self_le_mul_self (le_of_lt hτ0) h]
    have : 1 ≤ c ^ 2 / τ ^ 2 := by
      rw [le_div_iff₀ hτ2]; simpa using h2
    linarith

/-- C5a：集合口径的**集中度**。若每个配对方向都是单位向量，则它们的等权均值
（再归一化前）范数不超过 1；`1/‖u‖ ≥ 1` 就是「集合口径相对配对口径」的放大倍数。 -/
theorem proto_unit_norm_le {ι : Type*} (S : Finset ι) (e : ι → E)
    (hS : S.Nonempty) (h1 : ∀ i ∈ S, ‖e i‖ = 1) :
    ‖(S.card : ℝ)⁻¹ • ∑ i ∈ S, e i‖ ≤ 1 := by
  have hc : (0 : ℝ) < (S.card : ℝ) := by
    have : 0 < S.card := Finset.card_pos.mpr hS
    exact_mod_cast this
  have hsum : ‖∑ i ∈ S, e i‖ ≤ (S.card : ℝ) := by
    have hle : ‖∑ i ∈ S, e i‖ ≤ ∑ i ∈ S, ‖e i‖ := norm_sum_le _ _
    have hone : ∑ i ∈ S, ‖e i‖ = (S.card : ℝ) := by
      rw [Finset.sum_congr rfl h1]
      simp
    linarith
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hc)]
  have : (S.card : ℝ)⁻¹ * ‖∑ i ∈ S, e i‖ ≤ (S.card : ℝ)⁻¹ * (S.card : ℝ) := by
    exact mul_le_mul_of_nonneg_left hsum (le_of_lt (inv_pos.mpr hc))
  simpa [inv_mul_cancel₀ (ne_of_gt hc)] using this

/-- C5b：集合口径的放大恒等式（逐项线性）。`u` 为含该词各 caption 配对方向的
等权均值时，`⟪z,u⟫ = (1/n) Σ_j ⟪z,e_j⟫`；除以**每词常数** `‖z‖‖u‖` 后，
`cos(z,û) = mean_j cos(z,e_j) / ‖u‖`。注意该因子与 `z` 无关，故它只改变分数的
**绝对尺度**（从而改变共享阈值 τ 的严格度），**不改变**任何词内排序或 AP。 -/
theorem proto_inner_amplification {ι : Type*} (z : E) (S : Finset ι) (e : ι → E)
    (u : E) (hu : u = (S.card : ℝ)⁻¹ • ∑ i ∈ S, e i) :
    ⟪z, u⟫_ℝ = (S.card : ℝ)⁻¹ * ∑ i ∈ S, ⟪z, e i⟫_ℝ := by
  rw [hu, inner_smul_right, inner_sum, Finset.mul_sum]

omit [InnerProductSpace ℝ E] in
/-- C6：**同步同量**均值的共模消除。若原始向量与均值同时被同一个共同偏移 `c`
平移，中心化向量逐位不变：`(x + c) - (m + c) = x - m`。这不是“使用同名读出的
任意 EMA 中心都正确”的定理：若历史中心滞后于当前表示，实际关系是 C7 的
`(x + c) - m`，仍保留非零偏移。 -/
theorem center_cancels_common_mode (x m c : E) :
    (x + c) - (m + c) = x - m := by
  abel

omit [InnerProductSpace ℝ E] in
/-- C7：**错中心**保留共模。若均值来自另一个空间（没有随之平移 `c`），中心化后
偏移仍在：`(x + c) - m = (x - m) + c`。结合 C1（共模抬高余弦），这就是「用
`sample_pooled` 均值去中心化 masked-mean 向量 ⇒ 余弦与样本无关地饱和、hinge 被
廉价满足」的代数说明；它同时给出实现约束：均值缓冲必须与受约束向量同空间。 -/
theorem wrong_center_keeps_common_mode (x m c : E) :
    (x + c) - m = (x - m) + c := by
  abel

end ConeAlignment
