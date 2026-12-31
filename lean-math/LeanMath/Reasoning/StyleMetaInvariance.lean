import Mathlib

/-!
# 共享语义读出上的 style/meta 反事实不变性（L-SMI-*）

背景：DEV §2.2.332 提出一个 opt-in 候选项：在共享语义读出
`q_θ(c) = SemPool(Z_T(c))` 上，对同一训练图像生成的 base caption `c0` 与
style/meta 改写 caption `c'` 施加余弦反事实不变性

`L_sm = λ_sm · Σ_{c'∈{style,meta}} (1 - cos(q_θ(c'), sg(q_anchor(c0))))`,

其中 anchor 走 stop-grad（在线 base 读出或 EMA target 读出），detail 配对不进入
不变性项；λ_sm 默认 0，不改动既有 JEPA / recon / 跨模态损失。

本文件只形式化以下有限维实内积代数核心：
1. 零权重无操作、余弦损失非负/有界 [0,2]、单位向量上零损失 iff 同向；
2. 正尺度不变性（余弦损失不压缩读出范数）；
3. 相对单位 anchor 的正交分解 `x = α u + w`：Pythagorean 能量分解、
   `cos = α / √(α²+‖w‖²)`、零损失 iff 正交残差 `w=0` 且径向分量 `α>0`；
4. 梯度方向与切空间性质：梯度与 `x` 正交（只改方向不改范数），
   `-1<cos<1` 时梯度非零，同向时损失与梯度都为 0；
5. stop-grad anchor 对在线参数导数为 0（以常值函数建模）；
6. detail 掩码权重为 0 时该配对项对损失贡献为 0；
7. 单样本/单配对损失不依赖 batch 统计（B=1 可估）；
8. 修复方案（§2.2.332 (f)）：参考锚点损失非负/零损失 iff x=r、正性排除塌缩；
   跨图像分离 hinge 非负/零损失判据/单位塌缩时为正；联合几何惩罚排除常数方向
   塌缩；SAP 参数信任域非负且零损失 iff 参数未偏离参考。

边界：本文件不证明真实训练收敛、反塌缩、语义正确性、detail/四能力保持、
跨样本泛化、EMA 动力学或 GPU 性能；共享参数下 style/meta 梯度仍可能间接影响
detail 与其它能力，必须由预注册实验的守卫与多 seed 评估验证。零范数/数值
稳定化、池化器实现与配置接线也不在本文件范围内。修复项的证明只覆盖有限维
代数与单负例 hinge，不证明队列分布、SAP 线性化误差或优化收敛。
-/

open scoped InnerProductSpace BigOperators

namespace StyleMetaInvariance

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 一般余弦相似度（零向量时 Lean 的 `a/0` 取 0；实现中对零范数使用 mask/eps 保护）。 -/
noncomputable def cosine (x y : E) : ℝ :=
  ⟪x, y⟫_ℝ / (‖x‖ * ‖y‖)

/-- style/meta 反事实不变性单配对损失 `1 - cos(x, anchor)`。 -/
noncomputable def smLoss (x y : E) : ℝ := 1 - cosine x y

/-- 关于 variant 读出 `x` 的余弦损失梯度方向（假定 anchor `u` 为单位向量）：
`∇_x (1 - cos(x,u)) = (cos(x,u) · x̂ - u) / ‖x‖`，写成无除法形式。 -/
noncomputable def gradLoss (x u : E) : E :=
  (‖x‖)⁻¹ • (cosine x u • ((‖x‖)⁻¹ • x) - u)

/-- L-SMI-1：不变性权重 `λ_sm = 0` 时总损失逐位退化为既有基础损失。 -/
theorem L_SMI_zero_weight_noop (base invariantLoss : ℝ) :
    base + (0 : ℝ) * invariantLoss = base := by
  ring

/-- 余弦取值范围恒在 `[-1, 1]`（Cauchy–Schwarz）。 -/
lemma cosine_bounds (x y : E) : -1 ≤ cosine x y ∧ cosine x y ≤ 1 := by
  unfold cosine
  exact abs_le.mp (abs_real_inner_div_norm_mul_norm_le_one x y)

/-- L-SMI-2：余弦损失非负。 -/
theorem L_SMI_loss_nonneg (x y : E) : 0 ≤ smLoss x y := by
  unfold smLoss
  have h := (cosine_bounds x y).2
  linarith

/-- L-SMI-3：非零向量（或任意向量在 `[-1,1]` 余弦下）损失不超过 2。 -/
theorem L_SMI_loss_le_two (x y : E) : smLoss x y ≤ 2 := by
  unfold smLoss
  have h := (cosine_bounds x y).1
  linarith

/-- L-SMI-4：单位向量上，余弦损失为 0 当且仅当两者完全同向（相等）。 -/
theorem L_SMI_loss_eq_zero_iff_unit_eq (x y : E)
    (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) :
    smLoss x y = 0 ↔ x = y := by
  unfold smLoss cosine
  simp only [hx, hy]
  norm_num
  constructor
  · intro h
    have hinner : ⟪x, y⟫_ℝ = 1 := by linarith
    have hnorm_sq : ‖x - y‖ ^ 2 = 0 := by
      rw [norm_sub_sq_real, hx, hy, hinner]
      norm_num
    have hnorm : ‖x - y‖ = 0 := sq_eq_zero_iff.mp hnorm_sq
    exact sub_eq_zero.mp (norm_eq_zero.mp hnorm)
  · intro h
    subst h
    rw [real_inner_self_eq_norm_sq, hx]
    norm_num

/-- L-SMI-5：正尺度不变性：`cos(c·x, y) = cos(x, y)`（`c>0`），因此余弦损失
不会通过缩小或放大读出范数来降低，不产生范数收缩/爆炸通道。 -/
theorem L_SMI_positive_scale_invariance (x y : E) {c : ℝ} (hc : 0 < c) :
    smLoss (c • x) y = smLoss x y := by
  unfold smLoss cosine
  rw [real_inner_smul_left, norm_smul, Real.norm_eq_abs, abs_of_pos hc]
  have hcne : c ≠ 0 := ne_of_gt hc
  have hden : (c * ‖x‖) * ‖y‖ = c * (‖x‖ * ‖y‖) := by ring
  rw [hden]
  rw [mul_div_mul_left _ _ hcne]

/-- 正交分解辅助：对单位 anchor `u`，`x = α•u + w` 且 `w ⟂ u` 时，
`‖x‖² = α² + ‖w‖²`。 -/
lemma L_SMI_decomp_norm_sq (x u : E) (α : ℝ) (w : E)
    (hu : ‖u‖ = 1) (hx : x = α • u + w) (hperp : ⟪w, u⟫_ℝ = 0) :
    ‖x‖ ^ 2 = α ^ 2 + ‖w‖ ^ 2 := by
  subst hx
  rw [norm_add_sq_real]
  have hinner_au_w : ⟪α • u, w⟫_ℝ = 0 := by
    rw [real_inner_smul_left]
    have huw : ⟪u, w⟫_ℝ = 0 := by
      rw [real_inner_comm]
      exact hperp
    rw [huw, mul_zero]
  rw [hinner_au_w, mul_zero, add_zero]
  have hnorm_au : ‖α • u‖ ^ 2 = α ^ 2 := by
    rw [norm_smul, Real.norm_eq_abs, hu, mul_one, sq_abs]
  rw [hnorm_au]

/-- 正交分解辅助：`x = α•u + w`、`w ⟂ u`、`‖u‖=1` 时，`⟪x,u⟫ = α`。 -/
lemma L_SMI_decomp_inner (x u : E) (α : ℝ) (w : E)
    (hu : ‖u‖ = 1) (hx : x = α • u + w) (hperp : ⟪w, u⟫_ℝ = 0) :
    ⟪x, u⟫_ℝ = α := by
  subst hx
  rw [inner_add_left, real_inner_smul_left, hperp, add_zero, real_inner_self_eq_norm_sq, hu]
  ring

/-- L-SMI-6：相对单位 anchor 的正交分解形式：
`cos(x,u) = α / √(α²+‖w‖²)`，故损失只取决于正交残差 `w` 与径向分量 `α` 的比值。 -/
theorem L_SMI_decomp_loss_formula (x u : E) (α : ℝ) (w : E)
    (hu : ‖u‖ = 1) (hx : x = α • u + w) (hperp : ⟪w, u⟫_ℝ = 0)
    (_hxne : x ≠ 0) :
    smLoss x u = 1 - α / Real.sqrt (α ^ 2 + ‖w‖ ^ 2) := by
  have hinner : ⟪x, u⟫_ℝ = α :=
    L_SMI_decomp_inner x u α w hu hx hperp
  have hnorm_sq : ‖x‖ ^ 2 = α ^ 2 + ‖w‖ ^ 2 :=
    L_SMI_decomp_norm_sq x u α w hu hx hperp
  have hnorm : ‖x‖ = Real.sqrt (α ^ 2 + ‖w‖ ^ 2) := by
    rw [← hnorm_sq]
    exact (Real.sqrt_sq (norm_nonneg x)).symm
  unfold smLoss cosine
  rw [hinner, hu, mul_one, hnorm]

/-- L-SMI-7：在径向分量非负时，余弦损失为 0 当且仅当正交残差 `w=0` 且
径向分量 `α>0`（variant 与 anchor 正同向）；只惩罚正交方向扰动，不惩罚正径向尺度。 -/
theorem L_SMI_decomp_loss_zero_iff (x u : E) (α : ℝ) (w : E)
    (hu : ‖u‖ = 1) (hx : x = α • u + w) (hperp : ⟪w, u⟫_ℝ = 0)
    (hxne : x ≠ 0) (hα : 0 ≤ α) :
    smLoss x u = 0 ↔ w = 0 ∧ 0 < α := by
  rw [L_SMI_decomp_loss_formula x u α w hu hx hperp hxne]
  have hnorm_sq : ‖x‖ ^ 2 = α ^ 2 + ‖w‖ ^ 2 :=
    L_SMI_decomp_norm_sq x u α w hu hx hperp
  have hrad_pos : 0 < α ^ 2 + ‖w‖ ^ 2 := by
    rw [← hnorm_sq]
    exact sq_pos_of_pos (norm_pos_iff.mpr hxne)
  have hs_pos : 0 < Real.sqrt (α ^ 2 + ‖w‖ ^ 2) := Real.sqrt_pos.mpr hrad_pos
  constructor
  · intro h
    have hαeq : α = Real.sqrt (α ^ 2 + ‖w‖ ^ 2) := by
      have h1 : α / Real.sqrt (α ^ 2 + ‖w‖ ^ 2) = 1 := by linarith
      exact (div_eq_one_iff_eq (ne_of_gt hs_pos)).mp h1
    have hsq : Real.sqrt (α ^ 2 + ‖w‖ ^ 2) ^ 2 = α ^ 2 + ‖w‖ ^ 2 :=
      Real.sq_sqrt (le_of_lt hrad_pos)
    have hw_sq : ‖w‖ ^ 2 = 0 := by
      have : α ^ 2 = Real.sqrt (α ^ 2 + ‖w‖ ^ 2) ^ 2 :=
        congrArg (fun t : ℝ => t ^ 2) hαeq
      linarith
    have hw : w = 0 := norm_eq_zero.mp (sq_eq_zero_iff.mp hw_sq)
    refine ⟨hw, ?_⟩
    have hxα : x = α • u := by
      rw [hx, hw, add_zero]
    have hαne : α ≠ 0 := by
      intro hα0
      apply hxne
      rw [hxα, hα0, zero_smul]
    exact lt_of_le_of_ne hα (Ne.symm hαne)
  · rintro ⟨hw, hαpos⟩
    rw [hw, norm_zero]
    have hsq : (0 : ℝ) ^ 2 = 0 := by norm_num
    rw [hsq, add_zero, Real.sqrt_sq (le_of_lt hαpos), div_self (ne_of_gt hαpos)]
    norm_num

/-- L-SMI-8a：余弦损失关于 variant 读出的梯度与 `x` 正交，即只沿球面切向
改变方向、不改变 `x` 的范数（与正尺度不变性一致）。 -/
theorem L_SMI_gradient_tangent (x u : E) (hx : x ≠ 0) (hu : ‖u‖ = 1) :
    ⟪gradLoss x u, x⟫_ℝ = 0 := by
  have hn : ‖x‖ ≠ 0 := norm_ne_zero_iff.mpr hx
  have hxx : ⟪x, x⟫_ℝ = ‖x‖ ^ 2 := real_inner_self_eq_norm_sq x
  unfold gradLoss cosine
  rw [hu, mul_one]
  simp only [real_inner_smul_left, inner_sub_left, real_inner_smul_left,
    real_inner_comm x u, hxx]
  field_simp [hn]
  ring

/-- L-SMI-8b：若余弦严格位于 `(-1,1)`（既非同向也非反向共线），variant 梯度非零，
故不变性项确实对未对齐的 style/meta 方向产生更新信号。 -/
theorem L_SMI_gradient_ne_zero_of_cos_between (x u : E)
    (hx : x ≠ 0) (hu : ‖u‖ = 1)
    (hlo : -1 < cosine x u) (hhi : cosine x u < 1) :
    gradLoss x u ≠ 0 := by
  intro hg
  have hn : ‖x‖ ≠ 0 := norm_ne_zero_iff.mpr hx
  have hv : cosine x u • ((‖x‖)⁻¹ • x) - u = 0 := by
    have hmul := congrArg (fun z : E => ‖x‖ • z) hg
    dsimp [gradLoss] at hmul
    rw [smul_smul, mul_inv_cancel₀ hn, one_smul, smul_zero] at hmul
    exact hmul
  have hceq : cosine x u • ((‖x‖)⁻¹ • x) = u := sub_eq_zero.mp hv
  have hceq_norm : |cosine x u| = 1 := by
    have h1 : ‖cosine x u • ((‖x‖)⁻¹ • x)‖ = ‖u‖ := by rw [hceq]
    rw [norm_smul, norm_smul, Real.norm_eq_abs, hu] at h1
    have hpos : 0 < ‖x‖ := norm_pos_iff.mpr hx
    have hinv : ‖(‖x‖)⁻¹‖ = (‖x‖)⁻¹ := by
      rw [Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hpos)]
    rw [hinv] at h1
    rw [inv_mul_cancel₀ (ne_of_gt hpos), mul_one] at h1
    exact h1
  have hcsq : cosine x u ^ 2 = 1 := by
    rw [← sq_abs, hceq_norm]
    norm_num
  have hprod : (cosine x u - 1) * (cosine x u + 1) = 0 := by
    nlinarith
  rcases mul_eq_zero.mp hprod with hcase | hcase
  · linarith
  · linarith

/-- L-SMI-8c：variant 与单位 anchor 正同向时损失为 0 且梯度为 0。 -/
theorem L_SMI_aligned_loss_grad_zero (u : E) (hu : ‖u‖ = 1)
    {r : ℝ} (hr : 0 < r) :
    smLoss (r • u) u = 0 ∧ gradLoss (r • u) u = 0 := by
  have hrne : r ≠ 0 := ne_of_gt hr
  have hnorm : ‖r • u‖ = r := by
    rw [norm_smul, Real.norm_eq_abs, hu, mul_one, abs_of_pos hr]
  have hcos : cosine (r • u) u = 1 := by
    unfold cosine
    rw [hnorm, hu, mul_one, real_inner_smul_left, real_inner_self_eq_norm_sq, hu]
    field_simp [hrne]
  constructor
  · unfold smLoss
    rw [hcos]
    norm_num
  · simp [gradLoss, hnorm, hcos, smul_smul, inv_mul_cancel₀ hrne]

/-- L-SMI-9：stop-grad anchor（无论在线 base 读出 detach 还是 EMA target 读出）
对当前在线参数路径不提供梯度：把 anchor 视为 detached 常数，损失关于该参数是
常值函数，导数为 0。variant 分支仍保留梯度。 -/
theorem L_SMI_stopgrad_anchor_zero (x a : E) (θ : ℝ) :
    HasDerivAt (fun _ : ℝ => smLoss x a) 0 θ := by
  simpa using hasDerivAt_const θ (smLoss x a)

/-- L-SMI-10a：detail 配对不进入不变性项（权重 0）时，该项对损失的贡献为 0。 -/
theorem L_SMI_detail_pair_excluded (l_s l_m l_d : ℝ) :
    (1 : ℝ) * l_s + (1 : ℝ) * l_m + (0 : ℝ) * l_d = l_s + l_m := by
  ring

/-- L-SMI-10b：一般有限配对集合中，掩码权重为 0 的配对（如 detail）对求和贡献为 0。 -/
theorem L_SMI_zero_mask_pairs_sum_zero {ι : Type*} (P : Finset ι)
    (l w : ι → ℝ) (hzero : ∀ j ∈ P, w j = 0) :
    ∑ j ∈ P, w j * l j = 0 := by
  refine Finset.sum_eq_zero ?_
  intro j hj
  rw [hzero j hj, zero_mul]

/-- L-SMI-11：单个 microbatch / 单配对（B=1）时损失就是该配对损失本身，
不依赖 batch 内其他样本统计量或负样本集合；因此 B=1 与梯度累积可估。 -/
theorem L_SMI_single_pair_batch_loss (l : ℝ) :
    (1 : ℝ)⁻¹ * (Finset.univ.sum fun _ : Fin 1 => l) = l := by
  simp

/-! ### 修复方案（DEV §2.2.332 (f)）：参考锚点、分离 hinge 与 SAP 信任域

E063 观测到共享语义读出 q 发生全局方向塌缩。以下只形式化修复项的代数核心：
参考锚点保持 base 读出的方向与范数，跨图像分离 hinge 排除常数方向塌缩，
SAP 参数信任域约束共享参数漂移；不证明真实训练收敛、队列泛化或性能收益。
-/

/-- 非零向量与自身的余弦为 1。 -/
lemma L_SMI_cosine_self_of_ne_zero (x : E) (hx : x ≠ 0) :
    cosine x x = 1 := by
  unfold cosine
  rw [real_inner_self_eq_norm_sq]
  have hxnorm : ‖x‖ ≠ 0 := norm_ne_zero_iff.mpr hx
  field_simp [hxnorm]

/-- 修复方案 A：base 读出对冻结/EMA 参考读出的锚点损失
`1 - cos(x, r) + β ‖x - r‖²`；余弦保持方向，MSE 项保持范数/尺度，防止余弦
尺度不敏感导致的范数方差塌缩。 -/
noncomputable def anchorLoss (x r : E) (β : ℝ) : ℝ :=
  (1 - cosine x r) + β * ‖x - r‖ ^ 2

/-- L-SMI-12a：参考锚点损失非负（β ≥ 0）。 -/
theorem L_SMI_anchor_loss_nonneg (x r : E) (β : ℝ) (hβ : 0 ≤ β) :
    0 ≤ anchorLoss x r β := by
  unfold anchorLoss
  have hcos : cosine x r ≤ 1 := (cosine_bounds x r).2
  have h1 : 0 ≤ 1 - cosine x r := by linarith
  have h2 : 0 ≤ β * ‖x - r‖ ^ 2 := mul_nonneg hβ (sq_nonneg _)
  linarith

/-- L-SMI-12b：β > 0 且 x ≠ 0 时，参考锚点损失为 0 当且仅当 x = r。 -/
theorem L_SMI_anchor_loss_eq_zero_iff (x r : E) (β : ℝ)
    (hx : x ≠ 0) (hβ : 0 < β) :
    anchorLoss x r β = 0 ↔ x = r := by
  constructor
  · intro h
    unfold anchorLoss at h
    have hcos : cosine x r ≤ 1 := (cosine_bounds x r).2
    have h1 : 0 ≤ 1 - cosine x r := by linarith
    have h2 : 0 ≤ β * ‖x - r‖ ^ 2 := mul_nonneg (le_of_lt hβ) (sq_nonneg _)
    have h2zero : β * ‖x - r‖ ^ 2 = 0 := by linarith
    have hsq : ‖x - r‖ ^ 2 = 0 :=
      (mul_eq_zero.mp h2zero).resolve_left (ne_of_gt hβ)
    have hnorm : ‖x - r‖ = 0 := sq_eq_zero_iff.mp hsq
    exact sub_eq_zero.mp (norm_eq_zero.mp hnorm)
  · intro h
    subst r
    unfold anchorLoss
    rw [L_SMI_cosine_self_of_ne_zero x hx]
    norm_num

/-- L-SMI-12c：若 base 读出偏离参考（x ≠ r 且 x ≠ 0），锚点损失严格为正，
因此常数方向/全局塌缩解不再是零损失解。 -/
theorem L_SMI_anchor_loss_pos_of_ne (x r : E) (β : ℝ)
    (hx : x ≠ 0) (hβ : 0 < β) (hne : x ≠ r) :
    0 < anchorLoss x r β := by
  have hnn := L_SMI_anchor_loss_nonneg x r β (le_of_lt hβ)
  have hnz : anchorLoss x r β ≠ 0 := by
    intro h
    exact hne ((L_SMI_anchor_loss_eq_zero_iff x r β hx hβ).mp h)
  exact lt_of_le_of_ne hnn (Ne.symm hnz)

/-- 修复方案 B：跨图像分离 hinge。`x` 为当前 variant 读出，`bpos` 为同图 base
锚点，`bneg` 为队列中其它图像 base 锚点（detach），要求正对比负至少高 margin `m`。 -/
noncomputable def sepHinge (x bpos bneg : E) (m : ℝ) : ℝ :=
  max 0 (cosine x bneg - cosine x bpos + m)

/-- L-SMI-13a：分离 hinge 非负。 -/
theorem L_SMI_sep_hinge_nonneg (x bpos bneg : E) (m : ℝ) :
    0 ≤ sepHinge x bpos bneg m := by
  unfold sepHinge
  exact le_max_left _ _

/-- L-SMI-13b：分离 hinge 为 0 当且仅当正对比负的余弦差至少为 `m`。 -/
theorem L_SMI_sep_hinge_eq_zero_iff (x bpos bneg : E) (m : ℝ) :
    sepHinge x bpos bneg m = 0 ↔ cosine x bneg - cosine x bpos + m ≤ 0 := by
  unfold sepHinge
  constructor
  · intro h
    have hle : cosine x bneg - cosine x bpos + m ≤ 0 := by
      rw [← h]
      exact le_max_right _ _
    exact hle
  · intro h
    exact max_eq_left h

/-- L-SMI-13c：若所有图像读出塌缩到同一单位方向 u（x = bpos = bneg = u），
则对任意 m > 0 有 `sepHinge u u u m = m > 0`，故常数方向塌缩不能使分离损失为 0。 -/
theorem L_SMI_sep_hinge_collapse_pos (u : E) (hu : ‖u‖ = 1) {m : ℝ} (hm : 0 < m) :
    sepHinge u u u m = m ∧ 0 < sepHinge u u u m := by
  have hcos : cosine u u = 1 := by
    unfold cosine
    rw [real_inner_self_eq_norm_sq, hu]
    norm_num
  have hval : sepHinge u u u m = m := by
    unfold sepHinge
    rw [hcos]
    have hmarg : (1 - 1 + m) = m := by ring
    rw [hmarg]
    exact max_eq_right (le_of_lt hm)
  exact ⟨hval, by rw [hval]; exact hm⟩

/-- L-SMI-14：参考锚点 + 分离 hinge 的联合几何惩罚在塌缩/偏离参考时严格为正：
若 u 为单位塌缩方向、u ≠ r、β>0、λ_ref>0、λ_sep>0、m>0，则
`λ_ref * anchorLoss u r β + λ_sep * sepHinge u u u m > 0`。 -/
theorem L_SMI_geom_repair_excludes_collapse (u r : E) (hu : ‖u‖ = 1)
    (β lref lsep m : ℝ) (hβ : 0 < β) (hlref : 0 < lref)
    (hlsep : 0 < lsep) (hm : 0 < m) (hne : u ≠ r) :
    0 < lref * anchorLoss u r β + lsep * sepHinge u u u m := by
  have hu_ne : u ≠ 0 := by
    intro h
    rw [h] at hu
    norm_num at hu
  have hanchor : 0 < anchorLoss u r β :=
    L_SMI_anchor_loss_pos_of_ne u r β hu_ne hβ hne
  have hsep : 0 < sepHinge u u u m :=
    (L_SMI_sep_hinge_collapse_pos u hu hm).2
  have h1 : 0 < lref * anchorLoss u r β := mul_pos hlref hanchor
  have h2 : 0 < lsep * sepHinge u u u m := mul_pos hlsep hsep
  linarith

/-- 修复方案 C：SAP 参数信任域项 `λ_tr ‖θ - θ0‖²`（约束共享 SAP 不因 SMI
梯度与 10× lr scale 快速漂移）。 -/
noncomputable def trustRegionLoss (θ θ0 : E) (ltr : ℝ) : ℝ :=
  ltr * ‖θ - θ0‖ ^ 2

omit [InnerProductSpace ℝ E] in
/-- L-SMI-15a：信任域项非负（λ_tr ≥ 0）。 -/
theorem L_SMI_trust_region_nonneg (θ θ0 : E) (ltr : ℝ) (hl : 0 ≤ ltr) :
    0 ≤ trustRegionLoss θ θ0 ltr := by
  unfold trustRegionLoss
  exact mul_nonneg hl (sq_nonneg _)

omit [InnerProductSpace ℝ E] in
/-- L-SMI-15b：λ_tr > 0 时，信任域项为 0 当且仅当参数未偏离参考 `θ = θ0`。 -/
theorem L_SMI_trust_region_eq_zero_iff (θ θ0 : E) (ltr : ℝ) (hl : 0 < ltr) :
    trustRegionLoss θ θ0 ltr = 0 ↔ θ = θ0 := by
  constructor
  · intro h
    unfold trustRegionLoss at h
    have hsq : ‖θ - θ0‖ ^ 2 = 0 :=
      (mul_eq_zero.mp h).resolve_left (ne_of_gt hl)
    have hnorm : ‖θ - θ0‖ = 0 := sq_eq_zero_iff.mp hsq
    exact sub_eq_zero.mp (norm_eq_zero.mp hnorm)
  · intro h
    rw [h]
    simp [trustRegionLoss]

end

end StyleMetaInvariance
