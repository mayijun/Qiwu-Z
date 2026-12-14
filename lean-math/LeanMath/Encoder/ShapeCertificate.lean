import Mathlib
import LeanMath.Encoder.OrthogonalBridge
import LeanMath.Encoder.SpectralBand

set_option maxHeartbeats 800000

/-! # 形状证书：词宽度 κ 的坐标不变性与谱带推论（DEV §2.2.113）

**问题来源。** C366 在 p0h 冻结 pooled Z 上测到：逐词协方差/宽度作为**读出**
不改善词识别（G1–G3 失败），但宽度本身是稳定、语义有别的量（颜色 κ≈38 vs
物体 κ≈66，词级 CI 排除 0）。同时 §2.2.107（C359）证明语义 CE 的谱收缩很大
程度是**权重份额**造成的（weight .1→.03 时 PR/d 回到 0.825×、centered 4.77×），
所以形状约束不应再被当作“救塌缩”的主修复，而应作为**解耦语义权重与概念形状**
的证书。

**本文件的命题（只证证书本身的代数/几何性质，不证收益）。**

* **T1（平移协变）**：`rbarAt (o+v) (z+v) = rbarAt o z`。宽度统计必须在
  “随数据一起搬运的原点”下测量；它没有绝对原点，因此**不可能钉住类均值**。
* **T2（正交不变）**：`rbarAt (R o) (R z) = rbarAt o z`（`RᵀR=I`）。宽度证书
  对正交桥/旋转接口免疫，不能靠换接口满足。
* **T3（各向同性缩放不变）**：`rbarAt (c•o) (c•z) = rbarAt o z`（`c>0`）。
  因此证书对整体尺度重标定免疫；反过来，**各向异性**重标定会改变它（边界，
  本文件不形式化反例，数值见证见 DEV §2.2.113）。
* **T4（κ 单调）**：`κ(r,R)=(r-1)/(1-R)` 在 `R<1` 上严格递增 ⇒ “κ 上界”
  等价于“集中度 `R` 上界”（T7），即“宽度不许被压窄”是一个单侧约束。
* **T5（hinge 零集）**：`max (κ-(1+ε)κ₀) 0 = 0 ↔ κ ≤ (1+ε)κ₀`。这是可实现
  的惩罚项零集；它为 0 时没有任何梯度。
* **T6（谱带 ⇒ PR 下界）**：谱落在 `[1, cond]` ⇒ `PR/d ≥ (1/cond)²`
  （复用 §2.2.106 `SpectralBand.pr_ge_ratio_sq`）。**只作证书**：其全局
  干预形式（池化谱带）已被 C364 实测否决（读出 5.61×→2.56×），不得默认启用。
* **T7（κ 上界 ⇔ R 上界）**：`κ(r,R) ≤ K ↔ R ≤ 1 - (r-1)/K`。把宽度上限
  写成可实现的集中度上限；这是“宽度不许压窄”的 operational form。

**边界（必须与结论一起读）。**
- `rbarAt` 依赖原点：只对“原点随数据搬运”的变换不变；若固定原点而平移数据，
  证书会变。因此实现时必须把原点（训练流均值/阶段锚）也存进记忆并随阶段刷新。
- 只证代数性质：不证 κ 可由 B=1 流稳定估计（C361 的陈旧性是真风险），
  不证约束不伤语义增益（必须 A/B 证伪），不证各向异性重标定下的行为。
- 证书作用于 **pooled Z 的每词角度集中度**，不是 token 级、不是逐词协方差；
  C366 已否定后者作为读出。
-/

namespace ShapeCertificate

open Matrix Finset

variable {ι n : Type*} [Fintype ι] [Nonempty ι] [Fintype n] [DecidableEq n]

/-- 余弦相似度（坐标形式，与 `OrthogonalBridge.cosine_mulVec` 同口径）。 -/
noncomputable def cos (x y : n → ℝ) : ℝ :=
  (x ⬝ᵥ y) / (Real.sqrt (x ⬝ᵥ x) * Real.sqrt (y ⬝ᵥ y))

/-- 有限族的坐标均值（Pi 空间的线性平均）。 -/
noncomputable def centroid (z : ι → n → ℝ) : n → ℝ :=
  (Fintype.card ι : ℝ)⁻¹ • ∑ i, z i

/-- 相对原点 `o` 的宽度统计：`c_i = z_i - o`，`m = mean c`，
`Rbar = mean_i cos(c_i, m)`。`m` 是类均值方向，`Rbar` 是平均投影。 -/
noncomputable def rbarAt (o : n → ℝ) (z : ι → n → ℝ) : ℝ :=
  (Fintype.card ι : ℝ)⁻¹ *
    ∑ i, cos (z i - o) (centroid (fun i => z i - o))

/-- vMF 宽度参数（`r` 为测量子空间维数）。 -/
noncomputable def kappa (r R : ℝ) : ℝ := (r - 1) / (1 - R)

/-- 形状惩罚的 hinge 形式（`x` 为当前 κ，`y` 为允许上界）。 -/
def hinge (x y : ℝ) : ℝ := max (x - y) 0

lemma card_ne_zero : (Fintype.card ι : ℝ) ≠ 0 := by
  exact_mod_cast Fintype.card_ne_zero

@[simp] lemma centroid_const (o : n → ℝ) : centroid (fun _ : ι => o) = o := by
  ext j
  simp only [centroid, Pi.smul_apply, Pi.mul_apply, Pi.natCast_apply, smul_eq_mul,
    Finset.sum_apply, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have hc : (Fintype.card ι : ℝ) ≠ 0 := card_ne_zero
  field_simp

lemma centroid_sub (z : ι → n → ℝ) (o : n → ℝ) :
    centroid (fun i => z i - o) = centroid z - o := by
  ext j
  simp only [centroid, Pi.sub_apply, Pi.smul_apply, Pi.mul_apply, Pi.natCast_apply,
    smul_eq_mul, Finset.sum_apply, Finset.sum_sub_distrib, Finset.sum_const,
    Finset.card_univ, nsmul_eq_mul]
  have hc : (Fintype.card ι : ℝ) ≠ 0 := card_ne_zero
  field_simp

lemma centroid_smul (z : ι → n → ℝ) (c : ℝ) :
    centroid (fun i => c • z i) = c • centroid z := by
  ext j
  simp only [centroid, Pi.smul_apply, Pi.mul_apply, smul_eq_mul, Finset.sum_apply]
  rw [← Finset.mul_sum]
  ring

lemma centroid_mulVec (R : Matrix n n ℝ) (z : ι → n → ℝ) :
    centroid (fun i => R *ᵥ (z i)) = R *ᵥ centroid z := by
  unfold centroid
  rw [← Matrix.mulVec_sum]
  rw [Matrix.mulVec_smul]

/-- 余弦对各向同性正缩放不变。 -/
lemma cos_smul (x y : n → ℝ) {c : ℝ} (hc : 0 < c) :
    cos (c • x) (c • y) = cos x y := by
  unfold cos
  have hxx : (c • x) ⬝ᵥ (c • x) = c ^ 2 * (x ⬝ᵥ x) := by
    simp only [Pi.smul_apply, smul_eq_mul, dotProduct]
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  have hyy : (c • y) ⬝ᵥ (c • y) = c ^ 2 * (y ⬝ᵥ y) := by
    simp only [Pi.smul_apply, smul_eq_mul, dotProduct]
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  have hxy : (c • x) ⬝ᵥ (c • y) = c ^ 2 * (x ⬝ᵥ y) := by
    simp only [Pi.smul_apply, smul_eq_mul, dotProduct]
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [hxx, hyy, hxy]
  have hx : Real.sqrt (c ^ 2 * (x ⬝ᵥ x)) = c * Real.sqrt (x ⬝ᵥ x) := by
    rw [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq (le_of_lt hc)]
  have hy : Real.sqrt (c ^ 2 * (y ⬝ᵥ y)) = c * Real.sqrt (y ⬝ᵥ y) := by
    rw [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq (le_of_lt hc)]
  rw [hx, hy]
  have hcne : c ≠ 0 := ne_of_gt hc
  field_simp

/-- T1：原点随数据一起平移时，宽度统计不变（因此证书没有绝对原点）。 -/
theorem rbarAt_translate (o v : n → ℝ) (z : ι → n → ℝ) :
    rbarAt (o + v) (fun i => z i + v) = rbarAt o z := by
  unfold rbarAt
  have h : ∀ i, (z i + v) - (o + v) = z i - o := by
    intro i
    ext j
    simp only [Pi.add_apply, Pi.sub_apply]
    ring
  simp only [h]

/-- T3：各向同性正缩放下宽度统计不变。 -/
theorem rbarAt_smul (o : n → ℝ) (z : ι → n → ℝ) {c : ℝ} (hc : 0 < c) :
    rbarAt (c • o) (fun i => c • z i) = rbarAt o z := by
  unfold rbarAt
  have h : ∀ i, (c • z i) - (c • o) = c • (z i - o) := by
    intro i
    ext j
    simp only [Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
    ring
  simp only [h]
  have hcent : centroid (fun i => c • (z i - o)) =
      c • centroid (fun i => z i - o) := centroid_smul _ _
  simp only [hcent]
  congr 1
  exact Finset.sum_congr rfl (fun i _ => cos_smul _ _ hc)

/-- T2：正交映射（`RᵀR=I`）下宽度统计不变。 -/
theorem rbarAt_orthogonal (R : Matrix n n ℝ) (hR : Rᵀ * R = 1)
    (o : n → ℝ) (z : ι → n → ℝ) :
    rbarAt (R *ᵥ o) (fun i => R *ᵥ (z i)) = rbarAt o z := by
  unfold rbarAt
  have h : ∀ i, R *ᵥ (z i) - R *ᵥ o = R *ᵥ (z i - o) := fun i => by
    rw [Matrix.mulVec_sub]
  simp only [h]
  have hcent : centroid (fun i => R *ᵥ (z i - o)) =
      R *ᵥ centroid (fun i => z i - o) := centroid_mulVec R _
  simp only [hcent]
  congr 1
  exact Finset.sum_congr rfl (fun i _ =>
    OrthogonalBridge.cosine_mulVec (n := n) R hR (z i - o)
      (centroid (fun k => z k - o)))

/-- T4：`κ(r,R)=(r-1)/(1-R)` 在 `R<1` 上严格递增 ⇒ κ 上界等价于集中度下界。 -/
lemma kappa_strictMonoOn {r : ℝ} (hr : 1 < r) :
    StrictMonoOn (fun R => kappa r R) (Set.Iio 1) := by
  intro R1 h1 R2 h2 hlt
  unfold kappa
  have h1lt : R1 < 1 := h1
  have h2lt : R2 < 1 := h2
  have h1' : 0 < 1 - R1 := by linarith
  have h2' : 0 < 1 - R2 := by linarith
  have hden : 1 - R2 < 1 - R1 := by linarith
  have hr' : 0 < r - 1 := by linarith
  exact div_lt_div_of_pos_left hr' h2' hden

/-- T5：hinge 惩罚的零集恰是“允许带”：`max (κ-κ₀) 0 = 0 ↔ κ ≤ κ₀`。 -/
lemma hinge_eq_zero_iff (x y : ℝ) : hinge x y = 0 ↔ x ≤ y := by
  unfold hinge
  constructor
  · intro h
    have hle : max (x - y) 0 ≤ 0 := le_of_eq h
    have hx : x - y ≤ 0 := (max_le_iff.mp hle).1
    linarith
  · intro h
    exact max_eq_right (by linarith)

/-- T6：谱落在 `[1, cond]` ⇒ `PR/d ≥ (1/cond)²`（§2.2.106 的直接推论）。 -/
theorem pr_ge_inv_cond_sq {κ : Type*} [Fintype κ] [Nonempty κ]
    (lam : κ → ℝ) {cond : ℝ} (hcond : 1 ≤ cond)
    (hlo : ∀ i, 1 ≤ lam i) (hhi : ∀ i, lam i ≤ cond) :
    (1 / cond) ^ 2 ≤
      (∑ i, lam i) ^ 2 / ((Fintype.card κ : ℝ) * ∑ i, lam i ^ 2) := by
  have hpos : 0 < cond := lt_of_lt_of_le zero_lt_one hcond
  simpa [one_div] using
    SpectralBand.pr_ge_ratio_sq (ι := κ) lam 1 cond zero_lt_one hpos hcond hlo hhi

/-- T7：κ 上界 ⇔ 集中度 `R` 上界（“宽度不许压窄”= 不允许 `R` 越过阈值）。 -/
lemma kappa_le_iff_rbar_le {r R K : ℝ} (hR : R < 1) (hK : 0 < K) :
    kappa r R ≤ K ↔ R ≤ 1 - (r - 1) / K := by
  unfold kappa
  have h1R : 0 < 1 - R := by linarith
  have hiff : (r - 1) / (1 - R) ≤ K ↔ r - 1 ≤ K * (1 - R) := by
    rw [div_le_iff₀ h1R]
  rw [hiff]
  constructor
  · intro h
    have h' : (r - 1) / K ≤ 1 - R := by
      rw [div_le_iff₀ hK]
      have hc : K * (1 - R) = (1 - R) * K := mul_comm _ _
      linarith
    linarith
  · intro h
    have h' : (r - 1) / K ≤ 1 - R := by linarith
    have h'' : r - 1 ≤ (1 - R) * K := by
      rwa [div_le_iff₀ hK] at h'
    have hc : (1 - R) * K = K * (1 - R) := mul_comm _ _
    linarith

end ShapeCertificate
