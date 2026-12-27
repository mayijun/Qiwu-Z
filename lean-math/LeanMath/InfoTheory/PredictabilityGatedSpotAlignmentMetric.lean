import LeanMath.InfoTheory.PredictabilityGatedSpotAlignment

/-!
# PGSA-NRS IV：逐分辨率度量 G_r 的矩阵命题（DEV §2.2.310）

对应 `math/dev.md` §2.2.310 的 D1–D10。本文件补齐度量层的有限维矩阵代数证明：

- **D1**：ND_α 的谱代数（正性、迹均值、条件数随 α 递减、尺度不变、α→0 极限）；
- **D2**：G-正交投影 `P_U^G = U (Uᵀ G U)⁻¹ Uᵀ G` 的幂等、值域、核、G-自伴、
  Pythagoras、G=I 退化与白化共轭；
- **D3**：G-正交归一化、去偏与噪声基正交；
- **D4**：行/协方差迹噪声份额界与 G=I 恢复；
- **D5**：G-软收缩范数恒等式、非扩张、λ<1 单射、迭代与 G=I 恢复；
- **D6**：门控白化的正交/尺度不变性、界与 fail-closed；
- **D7**：G-cosine 的界、对称、尺度不变、G=I 恢复、对齐损失界与梯度范数；
- **D8**：重叠指标与投影移除比例界、尺度/白化不变、G=I 恢复；
- **D9**：谱度量结构零重叠；
- **D10**：decoder 拉回 PSD、秩上界、线性头特例与平均/组合 PSD。

**不形式化**：数值浮点有限差分误差、EMA 估计一致性、条件数实际数值、SVD/特征分解
算法的数值稳定性、训练收益或下游指标。矩阵命题中的“逆存在”以显式逆矩阵假设
`GramInv`/`L` 给出；SPD ⇒ 逆存在由有限维谱定理保证，不在此重复证明。
-/

open scoped BigOperators Matrix InnerProductSpace

namespace PredictabilityGatedSpotAlignmentMetric

noncomputable section

/-! ## D1：ND_α 的谱代数 -/

section D1

/-- `ND_α` 在特征值上的作用：`μ ↦ μ/s + α`。 -/
def ndEigen (μ s α : ℝ) : ℝ := μ / s + α

lemma ndEigen_pos {μ s α : ℝ} (hμ : 0 ≤ μ) (hs : 0 < s) (hα : 0 < α) :
    0 < ndEigen μ s α := by
  unfold ndEigen
  have hdiv : 0 ≤ μ / s := div_nonneg hμ (le_of_lt hs)
  linarith

lemma ndEigen_zero (s α : ℝ) : ndEigen 0 s α = α := by
  simp [ndEigen]

lemma ndEigen_scale_invariant {c μ s α : ℝ} (hc : 0 < c) :
    ndEigen (c * μ) (c * s) α = ndEigen μ s α := by
  unfold ndEigen
  have hc0 : c ≠ 0 := ne_of_gt hc
  field_simp [hc0]

lemma ndEigen_limit_zero (μ s : ℝ) : ndEigen μ s 0 = μ / s := by
  simp [ndEigen]

lemma ndEigen_sum_div {d : ℕ} (hd : 0 < d) (μ : Fin d → ℝ) (α : ℝ)
    (hsum : 0 < ∑ i, μ i) :
    (∑ i, ndEigen (μ i) ((∑ j, μ j) / d) α) / d = 1 + α := by
  set s : ℝ := (∑ j, μ j) / d with hsdef
  have hdR : (d : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hd)
  have hs0 : s ≠ 0 := by
    have hs_pos : 0 < s := by
      rw [hsdef]
      exact div_pos hsum (by positivity)
    exact ne_of_gt hs_pos
  have hsum_eq : ∑ i, μ i = s * d := by
    rw [hsdef]
    field_simp [hdR]
  unfold ndEigen
  rw [Finset.sum_add_distrib, ← Finset.sum_div, hsum_eq]
  have hcard : (∑ _i : Fin d, α) = (d : ℝ) * α := by simp
  rw [hcard]
  field_simp [hs0, hdR]

/-- 条件数 `(a+α)/(b+α)` 对 `α` 严格递减（`a>b≥0`）。 -/
lemma condAt_antitone {a b α1 α2 : ℝ} (hb : 0 ≤ b) (hba : b < a)
    (hα1 : 0 < α1) (h12 : α1 < α2) :
    (a + α2) / (b + α2) < (a + α1) / (b + α1) := by
  have hb1 : 0 < b + α1 := by linarith
  have hb2 : 0 < b + α2 := by linarith
  have hmul : 0 < (a - b) * (α2 - α1) :=
    mul_pos (sub_pos.mpr hba) (sub_pos.mpr h12)
  field_simp [ne_of_gt hb1, ne_of_gt hb2]
  nlinarith

end D1

/-! ## D2：G-正交投影矩阵恒等式 -/

section D2

variable {d k : ℕ}

/-- 矩阵二次型 `q_G(x) = xᵀ G x`。 -/
def qForm (G : Matrix (Fin d) (Fin d) ℝ) (x : Fin d → ℝ) : ℝ :=
  x ⬝ᵥ (G *ᵥ x)

lemma dotProduct_add_left (a b c : Fin d → ℝ) :
    (a + b) ⬝ᵥ c = a ⬝ᵥ c + b ⬝ᵥ c := by
  simp [dotProduct, Finset.sum_add_distrib, add_mul]

lemma dotProduct_add_right (a b c : Fin d → ℝ) :
    a ⬝ᵥ (b + c) = a ⬝ᵥ b + a ⬝ᵥ c := by
  simp only [dotProduct, Pi.add_apply, mul_add, Finset.sum_add_distrib]

/-- G-正交投影 `P_U^G = U (Uᵀ G U)⁻¹ Uᵀ G`；`GramInv` 是显式逆。 -/
def gProj (G : Matrix (Fin d) (Fin d) ℝ) (U : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  U * GramInv * Uᵀ * G

variable {G : Matrix (Fin d) (Fin d) ℝ} {U : Matrix (Fin d) (Fin k) ℝ}
  {GramInv : Matrix (Fin k) (Fin k) ℝ}

lemma gProj_mul_U
    (hInv : GramInv * (Uᵀ * G * U) = 1) :
    gProj G U GramInv * U = U := by
  unfold gProj
  have h : U * GramInv * Uᵀ * G * U = U * (GramInv * (Uᵀ * G * U)) := by
    simp only [Matrix.mul_assoc]
  rw [h, hInv, Matrix.mul_one]

lemma gProj_idem
    (hInv : GramInv * (Uᵀ * G * U) = 1) :
    gProj G U GramInv * gProj G U GramInv = gProj G U GramInv := by
  unfold gProj
  have h : U * GramInv * Uᵀ * G * (U * GramInv * Uᵀ * G)
      = U * (GramInv * (Uᵀ * G * U)) * GramInv * Uᵀ * G := by
    simp only [Matrix.mul_assoc]
  rw [h, hInv]
  simp only [Matrix.mul_one]

lemma gProj_range (x : Fin d → ℝ) :
    ∃ y : Fin k → ℝ, gProj G U GramInv *ᵥ x = U *ᵥ y := by
  refine ⟨GramInv *ᵥ ((Uᵀ * G) *ᵥ x), ?_⟩
  unfold gProj
  have hmat : U * GramInv * Uᵀ * G = U * (GramInv * (Uᵀ * G)) := by
    simp only [Matrix.mul_assoc]
  rw [hmat]
  have h1 : GramInv *ᵥ ((Uᵀ * G) *ᵥ x) = (GramInv * (Uᵀ * G)) *ᵥ x := by
    rw [Matrix.mulVec_mulVec]
  rw [h1, Matrix.mulVec_mulVec]

lemma gProj_kernel
    (hInv : (Uᵀ * G * U) * GramInv = 1) (x : Fin d → ℝ) :
    gProj G U GramInv *ᵥ x = 0 ↔ (Uᵀ * G) *ᵥ x = 0 := by
  constructor
  · intro h
    have hleft : (Uᵀ * G) * gProj G U GramInv = Uᵀ * G := by
      unfold gProj
      have hmat : (Uᵀ * G) * (U * GramInv * Uᵀ * G)
          = (Uᵀ * G * U) * GramInv * Uᵀ * G := by
        simp only [Matrix.mul_assoc]
      rw [hmat, hInv, Matrix.one_mul]
    have h' := congrArg (fun v => (Uᵀ * G) *ᵥ v) h
    simp only [Matrix.mulVec_zero] at h'
    rwa [Matrix.mulVec_mulVec, hleft] at h'
  · intro h
    unfold gProj
    have hmat : U * GramInv * Uᵀ * G = U * (GramInv * (Uᵀ * G)) := by
      simp only [Matrix.mul_assoc]
    rw [hmat]
    rw [← Matrix.mulVec_mulVec (M := U) (N := GramInv * (Uᵀ * G)) (v := x)]
    have h1 : GramInv *ᵥ ((Uᵀ * G) *ᵥ x) = (GramInv * (Uᵀ * G)) *ᵥ x := by
      rw [Matrix.mulVec_mulVec]
    rw [← h1, h]
    simp

lemma gProj_selfAdjoint
    (hGsym : Gᵀ = G) (hGramsym : GramInvᵀ = GramInv) :
    (gProj G U GramInv)ᵀ * G = G * gProj G U GramInv := by
  unfold gProj
  simp only [Matrix.transpose_mul, Matrix.transpose_transpose, hGsym, hGramsym,
    Matrix.mul_assoc]

lemma gProj_pythagoras
    (hGsym : Gᵀ = G) (hGramsym : GramInvᵀ = GramInv)
    (hInvL : GramInv * (Uᵀ * G * U) = 1)
    (x : Fin d → ℝ) :
    qForm G x = qForm G (gProj G U GramInv *ᵥ x) +
      qForm G ((1 - gProj G U GramInv) *ᵥ x) := by
  let P : Matrix (Fin d) (Fin d) ℝ := gProj G U GramInv
  have hPidem : P * P = P := gProj_idem (G := G) (U := U) (GramInv := GramInv) hInvL
  have hPadj : Pᵀ * G = G * P :=
    gProj_selfAdjoint (G := G) (U := U) (GramInv := GramInv) hGsym hGramsym
  let Px : Fin d → ℝ := P *ᵥ x
  let Qx : Fin d → ℝ := (1 - P) *ᵥ x
  have hx : Px + Qx = x := by
    dsimp [Px, Qx]
    rw [← Matrix.add_mulVec]
    have hsum : P + (1 - P) = 1 := by simp
    rw [hsum, Matrix.one_mulVec]
  have hcrossMat : Pᵀ * G * (1 - P) = 0 := by
    rw [hPadj]
    rw [Matrix.mul_sub, Matrix.mul_one, Matrix.mul_assoc, hPidem]
    simp
  have hcrossMat2 : (1 - P)ᵀ * G * P = 0 := by
    have htrans : (1 - P)ᵀ = 1 - Pᵀ := by simp
    rw [htrans, Matrix.sub_mul, Matrix.one_mul, Matrix.sub_mul, hPadj,
      Matrix.mul_assoc, hPidem]
    simp
  have hcross1 : Px ⬝ᵥ (G *ᵥ Qx) = 0 := by
    calc
      Px ⬝ᵥ (G *ᵥ Qx) = Matrix.vecMul Px G ⬝ᵥ Qx := by
        rw [Matrix.dotProduct_mulVec]
      _ = Matrix.vecMul x (Pᵀ * G) ⬝ᵥ Qx := by
        dsimp [Px]
        rw [Matrix.vecMul_mulVec]
      _ = x ⬝ᵥ ((Pᵀ * G) *ᵥ Qx) := by
        rw [← Matrix.dotProduct_mulVec]
      _ = x ⬝ᵥ (((Pᵀ * G) * (1 - P)) *ᵥ x) := by
        dsimp [Qx]
        rw [Matrix.mulVec_mulVec]
      _ = 0 := by rw [hcrossMat]; simp
  have hcross2 : Qx ⬝ᵥ (G *ᵥ Px) = 0 := by
    calc
      Qx ⬝ᵥ (G *ᵥ Px) = Matrix.vecMul Qx G ⬝ᵥ Px := by
        rw [Matrix.dotProduct_mulVec]
      _ = Matrix.vecMul x ((1 - P)ᵀ * G) ⬝ᵥ Px := by
        dsimp [Qx]
        rw [Matrix.vecMul_mulVec]
      _ = x ⬝ᵥ (((1 - P)ᵀ * G) *ᵥ Px) := by
        rw [← Matrix.dotProduct_mulVec]
      _ = x ⬝ᵥ ((((1 - P)ᵀ * G) * P) *ᵥ x) := by
        dsimp [Px]
        rw [Matrix.mulVec_mulVec]
      _ = 0 := by rw [hcrossMat2]; simp
  have hGx : G *ᵥ x = G *ᵥ Px + G *ᵥ Qx := by
    rw [← hx, Matrix.mulVec_add]
  calc
    qForm G x = x ⬝ᵥ (G *ᵥ x) := rfl
    _ = x ⬝ᵥ (G *ᵥ Px + G *ᵥ Qx) := by rw [hGx]
    _ = (Px + Qx) ⬝ᵥ (G *ᵥ Px + G *ᵥ Qx) := by rw [← hx]
    _ = (Px + Qx) ⬝ᵥ (G *ᵥ Px) + (Px + Qx) ⬝ᵥ (G *ᵥ Qx) := by
          rw [dotProduct_add_right]
    _ = (Px ⬝ᵥ (G *ᵥ Px) + Qx ⬝ᵥ (G *ᵥ Px)) +
        (Px ⬝ᵥ (G *ᵥ Qx) + Qx ⬝ᵥ (G *ᵥ Qx)) := by
          rw [dotProduct_add_left, dotProduct_add_left]
    _ = qForm G Px + qForm G Qx := by
          unfold qForm
          rw [hcross1, hcross2]
          ring

lemma gProj_eq_euclid_of_identity :
    gProj (1 : Matrix (Fin d) (Fin d) ℝ) U GramInv =
      U * GramInv * Uᵀ := by
  unfold gProj
  simp

lemma gProj_conjugate
    (L : Matrix (Fin d) (Fin d) ℝ)
    (hL : Lᵀ * L = G) (x : Fin d → ℝ) :
    ((L * U) * GramInv * (L * U)ᵀ) *ᵥ (L *ᵥ x) =
      L *ᵥ (gProj G U GramInv *ᵥ x) := by
  unfold gProj
  calc
    ((L * U) * GramInv * (L * U)ᵀ) *ᵥ (L *ᵥ x)
        = (((L * U) * GramInv * (L * U)ᵀ) * L) *ᵥ x := by
          rw [Matrix.mulVec_mulVec]
    _ = (L * (U * GramInv * Uᵀ * G)) *ᵥ x := by
          congr 1
          simp only [Matrix.transpose_mul, Matrix.mul_assoc]
          rw [hL]
    _ = L *ᵥ ((U * GramInv * Uᵀ * G) *ᵥ x) := by
          rw [← Matrix.mulVec_mulVec]

end D2

/-! ## D3：G-正交化与去偏 -/

section D3

variable {d k : ℕ}

/-- `G`-内积 `⟨x,y⟩_G = xᵀ G y`。 -/
def gInner (G : Matrix (Fin d) (Fin d) ℝ) (x y : Fin d → ℝ) : ℝ :=
  x ⬝ᵥ (G *ᵥ y)

/-- `G` 半正定（按二次型定义）。 -/
def isPSD (G : Matrix (Fin d) (Fin d) ℝ) : Prop :=
  ∀ x : Fin d → ℝ, 0 ≤ qForm G x

/-- `G` 正定（按二次型定义）。 -/
def isPD (G : Matrix (Fin d) (Fin d) ℝ) : Prop :=
  ∀ x : Fin d → ℝ, x ≠ 0 → 0 < qForm G x

lemma qForm_eq_gInner (G : Matrix (Fin d) (Fin d) ℝ) (x : Fin d → ℝ) :
    qForm G x = gInner G x x := rfl

/-- `B_G` 的 `G`-正交归一条件。 -/
def gOrthonormal (G : Matrix (Fin d) (Fin d) ℝ) (B : Matrix (Fin d) (Fin k) ℝ) : Prop :=
  Bᵀ * G * B = 1

/-- `B_G = B S`（`S` 对应 `(Bᵀ G B)^{-1/2}`）的 Gram 恒等式。 -/
lemma gOrthonormal_gram
    (G : Matrix (Fin d) (Fin d) ℝ) (B : Matrix (Fin d) (Fin k) ℝ)
    (S : Matrix (Fin k) (Fin k) ℝ)
    (hGram : Sᵀ * (Bᵀ * G * B) * S = 1) :
    (B * S)ᵀ * G * (B * S) = 1 := by
  rw [Matrix.transpose_mul]
  simpa [Matrix.mul_assoc] using hGram

/-- 右乘可逆矩阵不改变列空间；故 `span(B_G) = span(B)`。 -/
lemma gOrthonormal_span
    (B : Matrix (Fin d) (Fin k) ℝ) (S Sinv : Matrix (Fin k) (Fin k) ℝ)
    (hSSinv : S * Sinv = 1) :
    LinearMap.range (B * S).mulVecLin = LinearMap.range B.mulVecLin := by
  apply le_antisymm
  · rintro _ ⟨x, rfl⟩
    refine ⟨S *ᵥ x, ?_⟩
    rw [Matrix.mulVecLin_apply, Matrix.mulVecLin_apply, Matrix.mulVec_mulVec]
  · rintro _ ⟨x, rfl⟩
    refine ⟨Sinv *ᵥ x, ?_⟩
    rw [Matrix.mulVecLin_apply, Matrix.mulVecLin_apply]
    rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, hSSinv, Matrix.mul_one]

lemma gLeft_mul_gProj
    (G : Matrix (Fin d) (Fin d) ℝ) (Q : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ)
    (hInvR : (Qᵀ * G * Q) * GramInv = 1) :
    Qᵀ * G * gProj G Q GramInv = Qᵀ * G := by
  unfold gProj
  have hmat : Qᵀ * G * (Q * GramInv * Qᵀ * G)
      = (Qᵀ * G * Q) * GramInv * Qᵀ * G := by
    simp only [Matrix.mul_assoc]
  rw [hmat, hInvR, Matrix.one_mul]

/-- `G`-去偏：`Qᵀ G (I - P_Q^G) T_raw = 0`。 -/
lemma gDeflate_orthogonal
    (G : Matrix (Fin d) (Fin d) ℝ) (Q : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ) (Traw : Matrix (Fin d) (Fin k) ℝ)
    (hInvR : (Qᵀ * G * Q) * GramInv = 1) :
    Qᵀ * G * ((1 - gProj G Q GramInv) * Traw) = 0 := by
  have hleft := gLeft_mul_gProj G Q GramInv hInvR
  calc
    Qᵀ * G * ((1 - gProj G Q GramInv) * Traw)
        = (Qᵀ * G * (1 - gProj G Q GramInv)) * Traw := by
          simp only [Matrix.mul_assoc]
    _ = (Qᵀ * G - Qᵀ * G * gProj G Q GramInv) * Traw := by
          rw [Matrix.mul_sub, Matrix.mul_one]
    _ = 0 := by
          rw [hleft, sub_self, Matrix.zero_mul]

/-- 去偏后的噪声基 `T_G` 同时满足与 `Q` 正交且自身 `G`-正交归一。 -/
lemma gNoiseBasis_orthogonal
    (G : Matrix (Fin d) (Fin d) ℝ) (Q : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ)
    (Traw : Matrix (Fin d) (Fin k) ℝ)
    (S : Matrix (Fin k) (Fin k) ℝ)
    (hInvR : (Qᵀ * G * Q) * GramInv = 1)
    (hGram : Sᵀ * (((1 - gProj G Q GramInv) * Traw)ᵀ * G *
      ((1 - gProj G Q GramInv) * Traw)) * S = 1) :
    let TG : Matrix (Fin d) (Fin k) ℝ := ((1 - gProj G Q GramInv) * Traw) * S
    Qᵀ * G * TG = 0 ∧ TGᵀ * G * TG = 1 := by
  intro TG
  constructor
  · dsimp [TG]
    rw [← Matrix.mul_assoc]
    have hdef := gDeflate_orthogonal G Q GramInv Traw hInvR
    rw [hdef, Matrix.zero_mul]
  · dsimp [TG]
    exact gOrthonormal_gram G (((1 - gProj G Q GramInv) * Traw)) S hGram

/-- `G = I` 时去偏算子逐项恢复欧氏去偏 `T - Q (Qᵀ Q)⁻¹ Qᵀ T`。 -/
lemma gNoiseBasis_recovers_euclid
    (Q : Matrix (Fin d) (Fin k) ℝ) (GramInv : Matrix (Fin k) (Fin k) ℝ)
    (Traw : Matrix (Fin d) (Fin k) ℝ) :
    (1 - gProj (1 : Matrix (Fin d) (Fin d) ℝ) Q GramInv) * Traw =
      Traw - Q * (GramInv * (Qᵀ * Traw)) := by
  unfold gProj
  simp only [Matrix.mul_one]
  rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc, Matrix.mul_assoc]

end D3

/-! ## D4：噪声份额界与 G=I 恢复 -/

section D4

variable {d k n : ℕ}

lemma dotProduct_self_nonneg {k : ℕ} (v : Fin k → ℝ) :
    0 ≤ v ⬝ᵥ v := by
  rw [dotProduct]
  exact Finset.sum_nonneg (fun i _ => by nlinarith [sq_nonneg (v i)])

lemma qForm_gOrthonormal_mulVec
    (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (hGram : Tᵀ * G * T = 1) (v : Fin k → ℝ) :
    qForm G (T *ᵥ v) = v ⬝ᵥ v := by
  unfold qForm
  rw [Matrix.mulVec_mulVec]
  rw [Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec]
  have hmat : Tᵀ * (G * T) = 1 := by
    simpa [Matrix.mul_assoc] using hGram
  rw [hmat]
  simp

lemma qForm_gProj_orthonormal
    (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (hGram : Tᵀ * G * T = 1) (x : Fin d → ℝ) :
    qForm G (gProj G T 1 *ᵥ x) =
      (Tᵀ *ᵥ (G *ᵥ x)) ⬝ᵥ (Tᵀ *ᵥ (G *ᵥ x)) := by
  have hvec : gProj G T 1 *ᵥ x = T *ᵥ (Tᵀ *ᵥ (G *ᵥ x)) := by
    unfold gProj
    simp only [Matrix.mul_one]
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]
  rw [hvec]
  exact qForm_gOrthonormal_mulVec G T hGram (Tᵀ *ᵥ (G *ᵥ x))

/-- 行噪声份额 `ρ_G(r) = ||T_Gᵀ G r||₂² / (rᵀ G r + ε)`。 -/
def rowNoiseShare (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (r : Fin d → ℝ) (eps : ℝ) : ℝ :=
  let v := Tᵀ *ᵥ (G *ᵥ r)
  (v ⬝ᵥ v) / (qForm G r + eps)

lemma gProjectionEnergy_le
    (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (hGsym : Gᵀ = G) (hPSD : isPSD G) (hGram : Tᵀ * G * T = 1)
    (x : Fin d → ℝ) :
    (Tᵀ *ᵥ (G *ᵥ x)) ⬝ᵥ (Tᵀ *ᵥ (G *ᵥ x)) ≤ qForm G x := by
  have hInvL : (1 : Matrix (Fin k) (Fin k) ℝ) * (Tᵀ * G * T) = 1 := by
    simp [hGram]
  have hGramSym : (1 : Matrix (Fin k) (Fin k) ℝ)ᵀ = 1 := by simp
  have hPyth := gProj_pythagoras (G := G) (U := T) (GramInv := 1)
    hGsym hGramSym hInvL x
  have hqP := qForm_gProj_orthonormal G T hGram x
  have hres : 0 ≤ qForm G ((1 - gProj G T 1) *ᵥ x) := hPSD _
  rw [hqP] at hPyth
  linarith

lemma gNoiseShare_bounds
    (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (r : Fin d → ℝ) (eps : ℝ)
    (hGsym : Gᵀ = G) (hPSD : isPSD G) (hGram : Tᵀ * G * T = 1)
    (heps : 0 ≤ eps) (hden : 0 < qForm G r + eps) :
    0 ≤ rowNoiseShare G T r eps ∧ rowNoiseShare G T r eps ≤ 1 := by
  unfold rowNoiseShare
  set v : Fin k → ℝ := Tᵀ *ᵥ (G *ᵥ r) with hv
  have hnum_nonneg : 0 ≤ v ⬝ᵥ v := dotProduct_self_nonneg v
  have hnum_le : v ⬝ᵥ v ≤ qForm G r := by
    rw [hv]
    exact gProjectionEnergy_le G T hGsym hPSD hGram r
  constructor
  · exact div_nonneg hnum_nonneg (le_of_lt hden)
  · rw [div_le_one hden]
    linarith

lemma gNoiseShareEps_bounds
    (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (r : Fin d → ℝ) (eps : ℝ)
    (hGsym : Gᵀ = G) (hPSD : isPSD G) (hGram : Tᵀ * G * T = 1)
    (heps : 0 < eps) :
    0 ≤ rowNoiseShare G T r eps ∧ rowNoiseShare G T r eps ≤ 1 := by
  have hqr : 0 ≤ qForm G r := hPSD r
  exact gNoiseShare_bounds G T r eps hGsym hPSD hGram (le_of_lt heps)
    (by linarith)

lemma gNoiseShare_recovers_euclid
    (T : Matrix (Fin d) (Fin k) ℝ) (r : Fin d → ℝ) (eps : ℝ) :
    rowNoiseShare (1 : Matrix (Fin d) (Fin d) ℝ) T r eps =
      ((Tᵀ *ᵥ r) ⬝ᵥ (Tᵀ *ᵥ r)) / (r ⬝ᵥ r + eps) := by
  simp [rowNoiseShare, qForm]

lemma gNoiseShare_zero_basis
    (G : Matrix (Fin d) (Fin d) ℝ) (r : Fin d → ℝ) (eps : ℝ) :
    rowNoiseShare G (0 : Matrix (Fin d) (Fin k) ℝ) r eps = 0 := by
  simp [rowNoiseShare]

/-- 协方差迹噪声份额 `ρ_G^cov = tr(T_Gᵀ G C G T_G) / tr(G C)`。 -/
def covNoiseShare (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (C : Matrix (Fin d) (Fin d) ℝ) : ℝ :=
  Matrix.trace (Tᵀ * G * C * G * T) / Matrix.trace (G * C)

lemma trace_mul_transpose_self_nonneg
    {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    0 ≤ Matrix.trace (A * Aᵀ) := by
  rw [Matrix.trace]
  simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  exact Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => by
    nlinarith [sq_nonneg (A i j)]))

lemma trace_mul_transpose_self_eq_sum
    {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    Matrix.trace (A * Aᵀ) =
      ∑ j : Fin n, (A *ᵥ (Pi.single j 1)) ⬝ᵥ (A *ᵥ (Pi.single j 1)) := by
  rw [Matrix.trace]
  simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  -- 重排为列平方和
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  rw [dotProduct]
  simp [Matrix.mulVec]

lemma mulVec_single_eq_col {m n : ℕ} (V : Matrix (Fin m) (Fin n) ℝ) (j : Fin n) :
    V *ᵥ (Pi.single j 1) = fun i => V i j := by
  funext i
  simp [Matrix.mulVec]

lemma trace_mul_eq_sum_qForm
    (G : Matrix (Fin d) (Fin d) ℝ) (V : Matrix (Fin d) (Fin n) ℝ) :
    Matrix.trace (G * (V * Vᵀ)) =
      ∑ j : Fin n, qForm G (V *ᵥ (Pi.single j 1)) := by
  have hcyc : Matrix.trace (G * (V * Vᵀ)) = Matrix.trace (Vᵀ * G * V) := by
    rw [Matrix.trace_mul_comm]
    rw [Matrix.mul_assoc]
    rw [Matrix.trace_mul_comm]
  rw [hcyc, Matrix.trace]
  apply Finset.sum_congr rfl
  intro j _
  rw [Matrix.diag_apply]
  unfold qForm
  rw [mulVec_single_eq_col]
  simp only [dotProduct, Matrix.mul_apply, Matrix.mulVec, Matrix.transpose_apply,
    Finset.mul_sum, mul_comm, mul_left_comm]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro a _
  apply Finset.sum_congr rfl
  intro b _
  ring

lemma column_mulVec_eq
    (A : Matrix (Fin k) (Fin d) ℝ) (B : Matrix (Fin d) (Fin d) ℝ)
    (V : Matrix (Fin d) (Fin n) ℝ) (j : Fin n) :
    (A * B * V) *ᵥ (Pi.single j 1) =
      A *ᵥ (B *ᵥ (V *ᵥ (Pi.single j 1))) := by
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]

lemma gNoiseShareCov_bounds
    (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (V : Matrix (Fin d) (Fin n) ℝ)
    (hGsym : Gᵀ = G) (hPSD : isPSD G) (hGram : Tᵀ * G * T = 1)
    (hden : 0 < Matrix.trace (G * (V * Vᵀ))) :
    0 ≤ covNoiseShare G T (V * Vᵀ) ∧ covNoiseShare G T (V * Vᵀ) ≤ 1 := by
  let A : Matrix (Fin k) (Fin n) ℝ := Tᵀ * G * V
  have hmat : Tᵀ * G * (V * Vᵀ) * G * T = A * Aᵀ := by
    dsimp [A]
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
    rw [hGsym]
    simp only [Matrix.mul_assoc]
  have hnum_eq : Matrix.trace (Tᵀ * G * (V * Vᵀ) * G * T) =
      Matrix.trace (A * Aᵀ) := by rw [hmat]
  have hcol : ∀ j : Fin n, A *ᵥ (Pi.single j 1) =
      Tᵀ *ᵥ (G *ᵥ (V *ᵥ (Pi.single j 1))) := by
    intro j
    dsimp [A]
    exact column_mulVec_eq Tᵀ G V j
  have hnum_nonneg : 0 ≤ Matrix.trace (Tᵀ * G * (V * Vᵀ) * G * T) := by
    rw [hnum_eq]
    exact trace_mul_transpose_self_nonneg A
  have hnum_le : Matrix.trace (Tᵀ * G * (V * Vᵀ) * G * T) ≤
      Matrix.trace (G * (V * Vᵀ)) := by
    rw [hnum_eq, trace_mul_transpose_self_eq_sum A]
    calc
      ∑ j : Fin n, (A *ᵥ (Pi.single j 1)) ⬝ᵥ (A *ᵥ (Pi.single j 1))
          ≤ ∑ j : Fin n, qForm G (V *ᵥ (Pi.single j 1)) := by
            apply Finset.sum_le_sum
            intro j _
            rw [hcol j]
            exact gProjectionEnergy_le G T hGsym hPSD hGram (V *ᵥ (Pi.single j 1))
      _ = Matrix.trace (G * (V * Vᵀ)) :=
            (trace_mul_eq_sum_qForm G V).symm
  unfold covNoiseShare
  constructor
  · exact div_nonneg hnum_nonneg (le_of_lt hden)
  · rw [div_le_one hden]
    exact hnum_le

lemma gNoiseShareCov_recovers_euclid
    (T : Matrix (Fin d) (Fin k) ℝ) (C : Matrix (Fin d) (Fin d) ℝ) :
    covNoiseShare (1 : Matrix (Fin d) (Fin d) ℝ) T C =
      Matrix.trace (Tᵀ * C * T) / Matrix.trace C := by
  simp [covNoiseShare]

end D4

/-! ## D5：G-软收缩 -/

section D5

variable {d k : ℕ}

lemma dotProduct_sub_left (a b c : Fin d → ℝ) :
    (a - b) ⬝ᵥ c = a ⬝ᵥ c - b ⬝ᵥ c := by
  rw [dotProduct_comm (a - b) c, dotProduct_sub c a b,
    dotProduct_comm c a, dotProduct_comm c b]

lemma dotProduct_smul_left (c : ℝ) (a b : Fin d → ℝ) :
    (c • a) ⬝ᵥ b = c * (a ⬝ᵥ b) := by
  rw [dotProduct_comm (c • a) b, dotProduct_smul, dotProduct_comm b a]
  rfl

lemma gInner_symm
    (G : Matrix (Fin d) (Fin d) ℝ) (hGsym : Gᵀ = G) (x y : Fin d → ℝ) :
    gInner G x y = gInner G y x := by
  unfold gInner
  rw [Matrix.dotProduct_mulVec]
  rw [← Matrix.mulVec_transpose, hGsym]
  rw [dotProduct_comm]

lemma qForm_smul (G : Matrix (Fin d) (Fin d) ℝ) (c : ℝ) (x : Fin d → ℝ) :
    qForm G (c • x) = c ^ 2 * qForm G x := by
  unfold qForm
  rw [Matrix.mulVec_smul, dotProduct_smul, dotProduct_smul_left]
  ring

lemma qForm_sub
    (G : Matrix (Fin d) (Fin d) ℝ) (hGsym : Gᵀ = G) (x y : Fin d → ℝ) :
    qForm G (x - y) = qForm G x - 2 * gInner G x y + qForm G y := by
  unfold qForm gInner
  rw [Matrix.mulVec_sub, dotProduct_sub]
  rw [dotProduct_sub_left, dotProduct_sub_left]
  have hxy : y ⬝ᵥ (G *ᵥ x) = x ⬝ᵥ (G *ᵥ y) :=
    (gInner_symm G hGsym x y).symm
  rw [hxy]
  ring

lemma dotProduct_mulVec_left
    (A : Matrix (Fin d) (Fin d) ℝ) (x y : Fin d → ℝ) :
    (A *ᵥ x) ⬝ᵥ y = x ⬝ᵥ (Aᵀ *ᵥ y) := by
  rw [dotProduct_comm, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, dotProduct_comm]

lemma gInner_self_gProj
    (G : Matrix (Fin d) (Fin d) ℝ) (U : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ)
    (hPidem : gProj G U GramInv * gProj G U GramInv = gProj G U GramInv)
    (hPadj : (gProj G U GramInv)ᵀ * G = G * gProj G U GramInv)
    (x : Fin d → ℝ) :
    gInner G x (gProj G U GramInv *ᵥ x) =
      qForm G (gProj G U GramInv *ᵥ x) := by
  let P := gProj G U GramInv
  have hvec : Pᵀ *ᵥ (G *ᵥ (P *ᵥ x)) = G *ᵥ (P *ᵥ x) := by
    calc
      Pᵀ *ᵥ (G *ᵥ (P *ᵥ x))
          = (Pᵀ * G) *ᵥ (P *ᵥ x) := by
            rw [Matrix.mulVec_mulVec]
      _ = (G * P) *ᵥ (P *ᵥ x) := by rw [hPadj]
      _ = G *ᵥ (P *ᵥ (P *ᵥ x)) := by
            rw [← Matrix.mulVec_mulVec (M := G) (N := P) (v := P *ᵥ x)]
      _ = G *ᵥ ((P * P) *ᵥ x) := by
            congr 1
            rw [Matrix.mulVec_mulVec]
      _ = G *ᵥ (P *ᵥ x) := by rw [hPidem]
  unfold qForm gInner
  rw [dotProduct_mulVec_left]
  rw [hvec]

/-- 软收缩矩阵 `S_{G,λ} = I - λ P_T^G`。 -/
def gSoftShrinkMat (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ) (lam : ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  1 - lam • gProj G T GramInv

/-- 软收缩映射 `S_{G,λ} x`。 -/
def gSoftShrink (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ) (lam : ℝ) (x : Fin d → ℝ) : Fin d → ℝ :=
  gSoftShrinkMat G T GramInv lam *ᵥ x

lemma gSoftShrink_apply
    (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ) (lam : ℝ) (x : Fin d → ℝ) :
    gSoftShrink G T GramInv lam x =
      x - lam • (gProj G T GramInv *ᵥ x) := by
  unfold gSoftShrink gSoftShrinkMat
  rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec]

lemma gSoftShrink_norm_identity
    (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ) (lam : ℝ) (x : Fin d → ℝ)
    (hGsym : Gᵀ = G) (hGramsym : GramInvᵀ = GramInv)
    (hInvL : GramInv * (Tᵀ * G * T) = 1) :
    qForm G (gSoftShrink G T GramInv lam x) =
      qForm G x - (2 * lam - lam ^ 2) *
        qForm G (gProj G T GramInv *ᵥ x) := by
  have hPidem : gProj G T GramInv * gProj G T GramInv = gProj G T GramInv :=
    gProj_idem (G := G) (U := T) (GramInv := GramInv) hInvL
  have hPadj : (gProj G T GramInv)ᵀ * G = G * gProj G T GramInv :=
    gProj_selfAdjoint (G := G) (U := T) (GramInv := GramInv) hGsym hGramsym
  have hcross : x ⬝ᵥ (G *ᵥ (gProj G T GramInv *ᵥ x)) =
      qForm G (gProj G T GramInv *ᵥ x) := by
    simpa [gInner] using gInner_self_gProj G T GramInv hPidem hPadj x
  rw [gSoftShrink_apply]
  rw [qForm_sub G hGsym x (lam • (gProj G T GramInv *ᵥ x))]
  rw [qForm_smul]
  unfold gInner
  rw [Matrix.mulVec_smul, dotProduct_smul, smul_eq_mul]
  rw [hcross]
  ring

lemma gSoftShrink_contraction
    (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ) (lam : ℝ) (x : Fin d → ℝ)
    (hGsym : Gᵀ = G) (hGramsym : GramInvᵀ = GramInv)
    (hInvL : GramInv * (Tᵀ * G * T) = 1) (hPSD : isPSD G)
    (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1) :
    qForm G (gSoftShrink G T GramInv lam x) ≤ qForm G x := by
  rw [gSoftShrink_norm_identity G T GramInv lam x hGsym hGramsym hInvL]
  have hqP : 0 ≤ qForm G (gProj G T GramInv *ᵥ x) := hPSD _
  have hcoef : 0 ≤ 2 * lam - lam ^ 2 := by
    have hsq : 0 ≤ (1 - lam) ^ 2 := sq_nonneg (1 - lam)
    nlinarith
  have hmul : 0 ≤ (2 * lam - lam ^ 2) * qForm G (gProj G T GramInv *ᵥ x) :=
    mul_nonneg hcoef hqP
  linarith

lemma gSoftShrink_injective_of_lt_one
    (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ) (lam : ℝ)
    (hInvL : GramInv * (Tᵀ * G * T) = 1) (hlam : lam < 1) :
    Function.Injective (gSoftShrink G T GramInv lam) := by
  intro x y hxy
  let P := gProj G T GramInv
  have hPidem : P * P = P := gProj_idem (G := G) (U := T) (GramInv := GramInv) hInvL
  have hxy' : x - lam • (P *ᵥ x) = y - lam • (P *ᵥ y) := by
    simpa [gSoftShrink_apply, P] using hxy
  have hdiff : x - y = lam • (P *ᵥ (x - y)) := by
    have hdiff0 : x - y = lam • (P *ᵥ x) - lam • (P *ᵥ y) := by
      calc
        x - y = (x - lam • (P *ᵥ x)) - (y - lam • (P *ᵥ y)) +
            (lam • (P *ᵥ x) - lam • (P *ᵥ y)) := by abel
        _ = lam • (P *ᵥ x) - lam • (P *ᵥ y) := by
              rw [hxy', sub_self, zero_add]
    rw [Matrix.mulVec_sub, smul_sub, hdiff0]
  have hPdiff : P *ᵥ (x - y) = lam • (P *ᵥ (x - y)) := by
    have hstep : P *ᵥ (x - y) = P *ᵥ (lam • (P *ᵥ (x - y))) :=
      congrArg (fun v => P *ᵥ v) hdiff
    calc
      P *ᵥ (x - y) = P *ᵥ (lam • (P *ᵥ (x - y))) := hstep
      _ = lam • (P *ᵥ (P *ᵥ (x - y))) := by rw [Matrix.mulVec_smul]
      _ = lam • ((P * P) *ᵥ (x - y)) := by
            congr 1
            rw [Matrix.mulVec_mulVec]
      _ = lam • (P *ᵥ (x - y)) := by rw [hPidem]
  have hzero : (1 - lam) • (P *ᵥ (x - y)) = 0 := by
    rw [sub_smul, one_smul, ← hPdiff, sub_self]
  have h1ml : 1 - lam ≠ 0 := by linarith
  have hPzero : P *ᵥ (x - y) = 0 := by
    have := congrArg (fun v : Fin d → ℝ => (1 - lam)⁻¹ • v) hzero
    simpa [smul_smul, inv_mul_cancel₀ h1ml] using this
  have hxy0 : x - y = 0 := by
    rw [hdiff, hPzero, smul_zero]
  exact sub_eq_zero.mp hxy0

lemma gSoftShrink_iterate
    (G : Matrix (Fin d) (Fin d) ℝ) (T : Matrix (Fin d) (Fin k) ℝ)
    (GramInv : Matrix (Fin k) (Fin k) ℝ) (lam : ℝ)
    (hInvL : GramInv * (Tᵀ * G * T) = 1) (x : Fin d → ℝ) (n : ℕ) :
    (gSoftShrinkMat G T GramInv lam ^ n) *ᵥ x =
      (1 - lam) ^ n • (gProj G T GramInv *ᵥ x) +
        (1 - gProj G T GramInv) *ᵥ x := by
  let P := gProj G T GramInv
  have hPidem : P * P = P := gProj_idem (G := G) (U := T) (GramInv := GramInv) hInvL
  have hSP : gSoftShrinkMat G T GramInv lam * P = (1 - lam) • P := by
    unfold gSoftShrinkMat
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.smul_mul, hPidem]
    rw [sub_smul, one_smul]
  have hSQ : gSoftShrinkMat G T GramInv lam * (1 - P) = 1 - P := by
    unfold gSoftShrinkMat
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.smul_mul]
    -- (1-P) - lam • (P * (1-P)) = 1-P
    have hPQ : P * (1 - P) = 0 := by
      rw [Matrix.mul_sub, Matrix.mul_one, hPidem, sub_self]
    rw [hPQ, smul_zero, sub_zero]
  have hSdecomp : gSoftShrinkMat G T GramInv lam =
      (1 - lam) • P + (1 - P) := by
    unfold gSoftShrinkMat
    change 1 - lam • P = (1 - lam) • P + (1 - P)
    rw [sub_smul, one_smul]
    abel
  induction n with
  | zero =>
      simp only [pow_zero, Matrix.one_mulVec, one_smul]
      have hsum : P + (1 - P) = 1 := by abel
      rw [← Matrix.add_mulVec, hsum, Matrix.one_mulVec]
  | succ n ih =>
      rw [pow_succ', ← Matrix.mulVec_mulVec, ih]
      calc
        gSoftShrinkMat G T GramInv lam *ᵥ
            ((1 - lam) ^ n • (P *ᵥ x) + (1 - P) *ᵥ x)
            = (1 - lam) ^ n • (gSoftShrinkMat G T GramInv lam *ᵥ (P *ᵥ x)) +
                gSoftShrinkMat G T GramInv lam *ᵥ ((1 - P) *ᵥ x) := by
              rw [Matrix.mulVec_add, Matrix.mulVec_smul]
        _ = (1 - lam) ^ n • (((1 - lam) • P) *ᵥ x) +
              ((1 - P) *ᵥ x) := by
              rw [Matrix.mulVec_mulVec, hSP, Matrix.mulVec_mulVec, hSQ]
        _ = (1 - lam) ^ (n + 1) • (P *ᵥ x) + (1 - P) *ᵥ x := by
              rw [Matrix.smul_mulVec, smul_smul, ← pow_succ]

lemma gSoftShrink_recovers_euclid
    (T : Matrix (Fin d) (Fin k) ℝ) (GramInv : Matrix (Fin k) (Fin k) ℝ) (lam : ℝ) :
    gSoftShrinkMat (1 : Matrix (Fin d) (Fin d) ℝ) T GramInv lam =
      1 - lam • (T * GramInv * Tᵀ) := by
  unfold gSoftShrinkMat gProj
  simp only [Matrix.mul_one]

end D5

/-! ## D6：门控白化不变性与界 -/

section D6

variable {d : ℕ}

/-- 白化坐标协方差 `L C Lᵀ`。 -/
def whiten (L C : Matrix (Fin d) (Fin d) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  L * C * Lᵀ

/-- 正交共轭 `O C Oᵀ`。 -/
def orthConj (O C : Matrix (Fin d) (Fin d) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  O * C * Oᵀ

lemma whiten_comp_orth
    (O L C : Matrix (Fin d) (Fin d) ℝ) :
    whiten (O * L) C = orthConj O (whiten L C) := by
  unfold whiten orthConj
  rw [Matrix.transpose_mul]
  simp only [Matrix.mul_assoc]

lemma trace_orthConj
    (O C : Matrix (Fin d) (Fin d) ℝ) (hO : Oᵀ * O = 1) :
    Matrix.trace (orthConj O C) = Matrix.trace C := by
  unfold orthConj
  rw [Matrix.trace_mul_comm]
  rw [← Matrix.mul_assoc, hO, Matrix.one_mul]

lemma orthConj_transpose
    (O C : Matrix (Fin d) (Fin d) ℝ) :
    (orthConj O C)ᵀ = orthConj O Cᵀ := by
  unfold orthConj
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
  simp only [Matrix.mul_assoc]

lemma orthConj_mul
    (O A B : Matrix (Fin d) (Fin d) ℝ) (hO : Oᵀ * O = 1) :
    orthConj O (A * B) = orthConj O A * orthConj O B := by
  unfold orthConj
  simp only [Matrix.mul_assoc]
  rw [← Matrix.mul_assoc (Oᵀ) O (B * Oᵀ), hO, Matrix.one_mul]

/-- 门控岭参数 `λ_g = γ tr(C̃_ii)/n_eff`。 -/
def gateLambda (γ n_eff trCii : ℝ) : ℝ :=
  γ * trCii / n_eff

/-- 特征值口径的自由度 `df = ∑ e_j/(e_j+λ_g)`。 -/
def gateDfEig {m : ℕ} (e : Fin m → ℝ) (lam : ℝ) : ℝ :=
  ∑ j, e j / (e j + lam)

/-- 矩阵口径的自由度 `tr(C R)`（`R` 为 `(C+λI)⁻¹`）。 -/
def gateDfMat (C R : Matrix (Fin d) (Fin d) ℝ) : ℝ :=
  Matrix.trace (C * R)

/-- 门控 `R²_in = tr(C_itᵀ (C_ii+λI)⁻¹ C_it)/tr(C_tt)`。 -/
def gateR2In (Cit Ctt R : Matrix (Fin d) (Fin d) ℝ) : ℝ :=
  Matrix.trace (Citᵀ * R * Cit) / Matrix.trace Ctt

/-- 裁剪到 `[0,1]`。 -/
def clip01 (x : ℝ) : ℝ :=
  min 1 (max 0 x)

lemma clip01_bounds (x : ℝ) : 0 ≤ clip01 x ∧ clip01 x ≤ 1 := by
  unfold clip01
  constructor
  · exact le_min (by norm_num) (le_max_left 0 x)
  · exact min_le_left 1 (max 0 x)

lemma clip01_eq_of_mem {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : clip01 x = x := by
  unfold clip01
  rw [max_eq_right h0, min_eq_right h1]

lemma clip01_le_of_le {x y : ℝ} (hy0 : 0 ≤ y) (hxy : x ≤ y) :
    clip01 x ≤ y := by
  unfold clip01
  have hmax : max 0 x ≤ y := max_le hy0 hxy
  exact le_trans (min_le_right 1 (max 0 x)) hmax

lemma clip01_mono {x y : ℝ} (hxy : x ≤ y) : clip01 x ≤ clip01 y := by
  unfold clip01
  exact min_le_min (le_refl 1) (max_le_max (le_refl 0) hxy)

/-- `R²_adj = clip_{[0,1]}(1 - (1-R²_in)(n_eff-1)/(n_eff-df-1))`。 -/
def gateR2Adj (r2in neff df : ℝ) : ℝ :=
  clip01 (1 - (1 - r2in) * ((neff - 1) / (neff - df - 1)))

/-- fail-closed 版本：`n_eff ≤ 1` 或分母 `≤ 0` 时置 0。 -/
def gateR2AdjSafe (r2in neff df : ℝ) : ℝ :=
  if neff ≤ 1 ∨ neff - df - 1 ≤ 0 then 0 else gateR2Adj r2in neff df

/-- 门控 `g = clip(R²_adj/c_g, 0, 1)`。 -/
def gateG (r2adj cg : ℝ) : ℝ :=
  clip01 (r2adj / cg)

lemma gateLambda_orthConj
    (O C : Matrix (Fin d) (Fin d) ℝ) (hO : Oᵀ * O = 1)
    (γ n_eff : ℝ) :
    gateLambda γ n_eff (Matrix.trace (orthConj O C)) =
      gateLambda γ n_eff (Matrix.trace C) := by
  rw [trace_orthConj O C hO]

lemma gateDfMat_orthConj
    (O C R : Matrix (Fin d) (Fin d) ℝ) (hO : Oᵀ * O = 1) :
    gateDfMat (orthConj O C) (orthConj O R) = gateDfMat C R := by
  unfold gateDfMat
  calc
    Matrix.trace (orthConj O C * orthConj O R)
        = Matrix.trace (orthConj O (C * R)) := by
          rw [orthConj_mul O C R hO]
    _ = Matrix.trace (C * R) := trace_orthConj O (C * R) hO

lemma gateR2In_orthConj
    (O Cit Ctt R : Matrix (Fin d) (Fin d) ℝ) (hO : Oᵀ * O = 1) :
    gateR2In (orthConj O Cit) (orthConj O Ctt) (orthConj O R) =
      gateR2In Cit Ctt R := by
  unfold gateR2In
  have hnum :
      Matrix.trace ((orthConj O Cit)ᵀ * orthConj O R * orthConj O Cit) =
        Matrix.trace (Citᵀ * R * Cit) := by
    rw [orthConj_transpose]
    rw [← orthConj_mul O Citᵀ R hO, ← orthConj_mul O (Citᵀ * R) Cit hO]
    exact trace_orthConj O (Citᵀ * R * Cit) hO
  have hden : Matrix.trace (orthConj O Ctt) = Matrix.trace Ctt :=
    trace_orthConj O Ctt hO
  rw [hnum, hden]

lemma gGate_orthogonal_invariant
    (O Cii Cit Ctt R : Matrix (Fin d) (Fin d) ℝ)
    (hO : Oᵀ * O = 1) (γ n_eff cg : ℝ) :
    gateLambda γ n_eff (Matrix.trace (orthConj O Cii)) =
        gateLambda γ n_eff (Matrix.trace Cii) ∧
    gateDfMat (orthConj O Cii) (orthConj O R) = gateDfMat Cii R ∧
    gateR2In (orthConj O Cit) (orthConj O Ctt) (orthConj O R) =
        gateR2In Cit Ctt R ∧
    gateR2Adj (gateR2In (orthConj O Cit) (orthConj O Ctt) (orthConj O R)) n_eff
        (gateDfMat (orthConj O Cii) (orthConj O R)) =
      gateR2Adj (gateR2In Cit Ctt R) n_eff (gateDfMat Cii R) ∧
    gateG (gateR2Adj (gateR2In (orthConj O Cit) (orthConj O Ctt) (orthConj O R))
        n_eff (gateDfMat (orthConj O Cii) (orthConj O R))) cg =
      gateG (gateR2Adj (gateR2In Cit Ctt R) n_eff (gateDfMat Cii R)) cg := by
  have hL := gateLambda_orthConj O Cii hO γ n_eff
  have hD := gateDfMat_orthConj O Cii R hO
  have hR := gateR2In_orthConj O Cit Ctt R hO
  refine ⟨hL, hD, hR, ?_, ?_⟩
  · rw [hD, hR]
  · rw [hD, hR]

lemma trace_sandwich_smul
    (c : ℝ) (hc : c ≠ 0) (A R : Matrix (Fin d) (Fin d) ℝ) :
    Matrix.trace ((c • A)ᵀ * (c⁻¹ • R) * (c • A)) =
      c * Matrix.trace (Aᵀ * R * A) := by
  rw [Matrix.transpose_smul]
  have h1 : (c • Aᵀ) * (c⁻¹ • R) = Aᵀ * R := by
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hc, one_smul]
  rw [h1, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul]

lemma trace_smul_left
    (c : ℝ) (A : Matrix (Fin d) (Fin d) ℝ) :
    Matrix.trace (c • A) = c * Matrix.trace A := by
  rw [Matrix.trace_smul, smul_eq_mul]

lemma gateLambda_scale
    (c : ℝ) (C : Matrix (Fin d) (Fin d) ℝ) (γ n_eff : ℝ) :
    gateLambda γ n_eff (Matrix.trace (c • C)) =
      c * gateLambda γ n_eff (Matrix.trace C) := by
  unfold gateLambda
  rw [trace_smul_left]
  ring

lemma gateDfMat_scale
    (c : ℝ) (hc : c ≠ 0) (C R : Matrix (Fin d) (Fin d) ℝ) :
    gateDfMat (c • C) (c⁻¹ • R) = gateDfMat C R := by
  unfold gateDfMat
  rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hc, one_smul]

lemma gGate_scale_invariant
    (c : ℝ) (hc : c ≠ 0) (Cii Cit Ctt R : Matrix (Fin d) (Fin d) ℝ)
    (γ n_eff cg : ℝ) :
    gateLambda γ n_eff (Matrix.trace (c • Cii)) =
        c * gateLambda γ n_eff (Matrix.trace Cii) ∧
    gateDfMat (c • Cii) (c⁻¹ • R) = gateDfMat Cii R ∧
    gateR2In (c • Cit) (c • Ctt) (c⁻¹ • R) = gateR2In Cit Ctt R ∧
    gateR2Adj (gateR2In (c • Cit) (c • Ctt) (c⁻¹ • R)) n_eff
        (gateDfMat (c • Cii) (c⁻¹ • R)) =
      gateR2Adj (gateR2In Cit Ctt R) n_eff (gateDfMat Cii R) ∧
    gateG (gateR2Adj (gateR2In (c • Cit) (c • Ctt) (c⁻¹ • R)) n_eff
        (gateDfMat (c • Cii) (c⁻¹ • R))) cg =
      gateG (gateR2Adj (gateR2In Cit Ctt R) n_eff (gateDfMat Cii R)) cg := by
  have hL := gateLambda_scale c Cii γ n_eff
  have hD := gateDfMat_scale c hc Cii R
  have hR : gateR2In (c • Cit) (c • Ctt) (c⁻¹ • R) = gateR2In Cit Ctt R := by
    unfold gateR2In
    have hnum := trace_sandwich_smul c hc Cit R
    have hden := trace_smul_left c Ctt
    rw [hnum, hden]
    have htr : Matrix.trace Ctt = 0 ∨ Matrix.trace Ctt ≠ 0 := by
      by_cases h : Matrix.trace Ctt = 0
      · exact Or.inl h
      · exact Or.inr h
    rcases htr with h0 | hne
    · simp [h0]
    · field_simp [hne]
  refine ⟨hL, hD, hR, ?_, ?_⟩
  · rw [hD, hR]
  · rw [hD, hR]

lemma gGate_df_bounds {m : ℕ} (e : Fin m → ℝ) (lam : ℝ)
    (he : ∀ j, 0 ≤ e j) (hlam : 0 < lam) :
    0 ≤ gateDfEig e lam ∧ gateDfEig e lam ≤ (m : ℝ) := by
  unfold gateDfEig
  constructor
  · exact Finset.sum_nonneg (fun j _ => div_nonneg (he j) (by linarith [he j]))
  · calc
      ∑ j, e j / (e j + lam) ≤ ∑ _j : Fin m, (1 : ℝ) := by
        apply Finset.sum_le_sum
        intro j _
        rw [div_le_one (by linarith [he j])]
        linarith [he j]
      _ = (m : ℝ) := by simp

lemma sandwich_eq_transpose_mul
    (A U : Matrix (Fin d) (Fin d) ℝ) :
    Aᵀ * (U * Uᵀ) * A = (Uᵀ * A)ᵀ * (Uᵀ * A) := by
  rw [Matrix.transpose_mul, Matrix.transpose_transpose]
  simp only [Matrix.mul_assoc]

lemma trace_sandwich_psd
    (A U : Matrix (Fin d) (Fin d) ℝ) :
    0 ≤ Matrix.trace (Aᵀ * (U * Uᵀ) * A) := by
  rw [sandwich_eq_transpose_mul, Matrix.trace_mul_comm]
  exact trace_mul_transpose_self_nonneg (Uᵀ * A)

lemma gGate_r2_bounds
    (Cit Ctt R R0 U V W : Matrix (Fin d) (Fin d) ℝ)
    (hR : R = U * Uᵀ)
    (hRdiff : R0 = R + V * Vᵀ)
    (hSchur : Ctt = Citᵀ * R0 * Cit + W * Wᵀ)
    (hden : 0 < Matrix.trace Ctt) :
    0 ≤ gateR2In Cit Ctt R ∧ gateR2In Cit Ctt R ≤ 1 := by
  unfold gateR2In
  have hnum_nonneg : 0 ≤ Matrix.trace (Citᵀ * R * Cit) := by
    rw [hR]
    exact trace_sandwich_psd Cit U
  have hden_le : Matrix.trace (Citᵀ * R * Cit) ≤ Matrix.trace Ctt := by
    have hsplit : Matrix.trace (Citᵀ * R0 * Cit) =
        Matrix.trace (Citᵀ * R * Cit) +
          Matrix.trace (Citᵀ * (V * Vᵀ) * Cit) := by
      rw [hRdiff]
      simp only [Matrix.mul_add, Matrix.add_mul, Matrix.trace_add]
    have hextra : 0 ≤ Matrix.trace (Citᵀ * (V * Vᵀ) * Cit) :=
      trace_sandwich_psd Cit V
    have hCtt : Matrix.trace Ctt =
        Matrix.trace (Citᵀ * R0 * Cit) + Matrix.trace (W * Wᵀ) := by
      rw [hSchur, Matrix.trace_add]
    have hW : 0 ≤ Matrix.trace (W * Wᵀ) := trace_mul_transpose_self_nonneg W
    linarith
  constructor
  · exact div_nonneg hnum_nonneg (le_of_lt hden)
  · rw [div_le_one hden]
    exact hden_le

lemma gateR2Adj_mono
    (r2in1 r2in2 neff df : ℝ) (h : r2in1 ≤ r2in2)
    (hratio : 0 ≤ (neff - 1) / (neff - df - 1)) :
    gateR2Adj r2in1 neff df ≤ gateR2Adj r2in2 neff df := by
  unfold gateR2Adj
  apply clip01_mono
  have hmul : (1 - r2in2) * ((neff - 1) / (neff - df - 1)) ≤
      (1 - r2in1) * ((neff - 1) / (neff - df - 1)) := by
    apply mul_le_mul_of_nonneg_right _ hratio
    linarith
  linarith

lemma gGate_adj_le_in
    (r2in neff df : ℝ) (hr0 : 0 ≤ r2in) (hr1 : r2in ≤ 1)
    (hdf0 : 0 ≤ df) (hden : 0 < neff - df - 1) :
    gateR2Adj r2in neff df ≤ r2in := by
  unfold gateR2Adj
  apply clip01_le_of_le hr0
  have hratio : 1 ≤ (neff - 1) / (neff - df - 1) := by
    rw [le_div_iff₀ hden]
    linarith
  have h1mr : 0 ≤ 1 - r2in := by linarith
  have hmul : (1 - r2in) * 1 ≤ (1 - r2in) * ((neff - 1) / (neff - df - 1)) :=
    mul_le_mul_of_nonneg_left hratio h1mr
  linarith

lemma gGate_bounds
    (r2adj cg : ℝ) :
    0 ≤ gateG r2adj cg ∧ gateG r2adj cg ≤ 1 := by
  unfold gateG
  exact clip01_bounds _

lemma gGate_mono
    (r2adj1 r2adj2 cg : ℝ) (hcg : 0 < cg) (h : r2adj1 ≤ r2adj2) :
    gateG r2adj1 cg ≤ gateG r2adj2 cg := by
  unfold gateG
  apply clip01_mono
  exact div_le_div_of_nonneg_right h (le_of_lt hcg)

lemma gGate_fail_closed
    (r2in neff df cg : ℝ)
    (hbad : neff ≤ 1 ∨ neff - df - 1 ≤ 0) :
    gateR2AdjSafe r2in neff df = 0 ∧
      gateG (gateR2AdjSafe r2in neff df) cg = 0 := by
  have h1 : gateR2AdjSafe r2in neff df = 0 := by
    unfold gateR2AdjSafe
    rw [ite_eq_left hbad]
  constructor
  · exact h1
  · unfold gateG
    rw [h1]
    simp [clip01]

lemma gGate_recovers_euclid
    (Cii Cit Ctt R : Matrix (Fin d) (Fin d) ℝ) (γ n_eff : ℝ) :
    gateLambda γ n_eff (Matrix.trace (whiten 1 Cii)) =
        gateLambda γ n_eff (Matrix.trace Cii) ∧
    gateDfMat (whiten 1 Cii) R = gateDfMat Cii R ∧
    gateR2In (whiten 1 Cit) (whiten 1 Ctt) R = gateR2In Cit Ctt R := by
  simp [whiten]

end D6

/-! ## D7：G-对齐余弦 -/

section D7

variable {d : ℕ}

/-- `G`-范数 `‖x‖_G = sqrt(xᵀ G x)`。 -/
def gNorm (G : Matrix (Fin d) (Fin d) ℝ) (x : Fin d → ℝ) : ℝ :=
  Real.sqrt (qForm G x)

/-- `G`-对齐余弦。 -/
def gCosine (G : Matrix (Fin d) (Fin d) ℝ) (a b : Fin d → ℝ) : ℝ :=
  gInner G a b / (gNorm G a * gNorm G b)

lemma inner_toLp_eq_dotProduct (x y : Fin d → ℝ) :
    (inner ℝ (WithLp.toLp 2 x : EuclideanSpace ℝ (Fin d))
      (WithLp.toLp 2 y)) = x ⬝ᵥ y := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp only [star_trivial]
  rw [dotProduct_comm]

lemma dotProduct_cauchy_schwarz (x y : Fin d → ℝ) :
    (x ⬝ᵥ y) ^ 2 ≤ (x ⬝ᵥ x) * (y ⬝ᵥ y) := by
  let X : EuclideanSpace ℝ (Fin d) := WithLp.toLp 2 x
  let Y : EuclideanSpace ℝ (Fin d) := WithLp.toLp 2 y
  have h := abs_real_inner_le_norm X Y
  have hXY : inner ℝ X Y = x ⬝ᵥ y := inner_toLp_eq_dotProduct x y
  have hXX : inner ℝ X X = x ⬝ᵥ x := inner_toLp_eq_dotProduct x x
  have hYY : inner ℝ Y Y = y ⬝ᵥ y := inner_toLp_eq_dotProduct y y
  rw [hXY] at h
  have hXnorm : ‖X‖ ^ 2 = x ⬝ᵥ x := by
    rw [norm_eq_sqrt_real_inner, hXX, Real.sq_sqrt (dotProduct_self_nonneg x)]
  have hYnorm : ‖Y‖ ^ 2 = y ⬝ᵥ y := by
    rw [norm_eq_sqrt_real_inner, hYY, Real.sq_sqrt (dotProduct_self_nonneg y)]
  have hsq : |x ⬝ᵥ y| ^ 2 ≤ (‖X‖ * ‖Y‖) ^ 2 :=
    pow_le_pow_left₀ (abs_nonneg _) h 2
  rw [sq_abs, mul_pow, hXnorm, hYnorm] at hsq
  exact hsq

lemma qForm_matrix_smul
    (G : Matrix (Fin d) (Fin d) ℝ) (c : ℝ) (x : Fin d → ℝ) :
    qForm (c • G) x = c * qForm G x := by
  unfold qForm
  rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]

lemma gInner_matrix_smul
    (G : Matrix (Fin d) (Fin d) ℝ) (c : ℝ) (x y : Fin d → ℝ) :
    gInner (c • G) x y = c * gInner G x y := by
  unfold gInner
  rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]

lemma gNorm_matrix_smul
    (G : Matrix (Fin d) (Fin d) ℝ) (c : ℝ) (x : Fin d → ℝ) (hc : 0 ≤ c) :
    gNorm (c • G) x = Real.sqrt c * gNorm G x := by
  unfold gNorm
  rw [qForm_matrix_smul, Real.sqrt_mul hc]

lemma gInner_eq_whitened
    (G L : Matrix (Fin d) (Fin d) ℝ) (hL : Lᵀ * L = G) (x y : Fin d → ℝ) :
    gInner G x y = (L *ᵥ x) ⬝ᵥ (L *ᵥ y) := by
  unfold gInner
  have hvec : Lᵀ *ᵥ (L *ᵥ y) = G *ᵥ y := by
    rw [Matrix.mulVec_mulVec, hL]
  rw [dotProduct_mulVec_left L x (L *ᵥ y), hvec]

lemma qForm_eq_whitened
    (G L : Matrix (Fin d) (Fin d) ℝ) (hL : Lᵀ * L = G) (x : Fin d → ℝ) :
    qForm G x = (L *ᵥ x) ⬝ᵥ (L *ᵥ x) := by
  rw [qForm_eq_gInner]
  exact gInner_eq_whitened G L hL x x

lemma gCosine_bounds
    (G L : Matrix (Fin d) (Fin d) ℝ) (hL : Lᵀ * L = G)
    (a b : Fin d → ℝ) :
    -1 ≤ gCosine G a b ∧ gCosine G a b ≤ 1 := by
  let X : EuclideanSpace ℝ (Fin d) := WithLp.toLp 2 (L *ᵥ a)
  let Y : EuclideanSpace ℝ (Fin d) := WithLp.toLp 2 (L *ᵥ b)
  have hXY : inner ℝ X Y = gInner G a b := by
    rw [inner_toLp_eq_dotProduct]
    exact (gInner_eq_whitened G L hL a b).symm
  have hXX : inner ℝ X X = gInner G a a := by
    rw [inner_toLp_eq_dotProduct]
    exact (gInner_eq_whitened G L hL a a).symm
  have hYY : inner ℝ Y Y = gInner G b b := by
    rw [inner_toLp_eq_dotProduct]
    exact (gInner_eq_whitened G L hL b b).symm
  have hnormX : ‖X‖ = gNorm G a := by
    rw [norm_eq_sqrt_real_inner, hXX]
    rfl
  have hnormY : ‖Y‖ = gNorm G b := by
    rw [norm_eq_sqrt_real_inner, hYY]
    rfl
  have hcos : gCosine G a b = inner ℝ X Y / (‖X‖ * ‖Y‖) := by
    unfold gCosine
    rw [hXY, hnormX, hnormY]
  rw [hcos]
  exact abs_le.mp (abs_real_inner_div_norm_mul_norm_le_one X Y)

lemma gCos_bounds
    (G L : Matrix (Fin d) (Fin d) ℝ) (hL : Lᵀ * L = G)
    (a b : Fin d → ℝ) :
    -1 ≤ gCosine G a b ∧ gCosine G a b ≤ 1 :=
  gCosine_bounds G L hL a b

lemma gCos_symm
    (G : Matrix (Fin d) (Fin d) ℝ) (hGsym : Gᵀ = G) (a b : Fin d → ℝ) :
    gCosine G a b = gCosine G b a := by
  unfold gCosine gNorm
  rw [gInner_symm G hGsym a b, mul_comm (Real.sqrt (qForm G b))]

lemma gCos_scale_invariant
    (G : Matrix (Fin d) (Fin d) ℝ) (c : ℝ) (hc : 0 < c)
    (a b : Fin d → ℝ) :
    gCosine (c • G) a b = gCosine G a b := by
  unfold gCosine
  rw [gInner_matrix_smul, gNorm_matrix_smul G c a (le_of_lt hc),
    gNorm_matrix_smul G c b (le_of_lt hc)]
  have hsc : Real.sqrt c * Real.sqrt c = c := Real.mul_self_sqrt (le_of_lt hc)
  have hcne : c ≠ 0 := ne_of_gt hc
  have hden : (Real.sqrt c * gNorm G a) * (Real.sqrt c * gNorm G b) =
      c * (gNorm G a * gNorm G b) := by
    calc
      (Real.sqrt c * gNorm G a) * (Real.sqrt c * gNorm G b)
          = (Real.sqrt c * Real.sqrt c) * (gNorm G a * gNorm G b) := by ring
      _ = c * (gNorm G a * gNorm G b) := by rw [hsc]
  rw [hden, mul_div_mul_left _ _ hcne]

lemma gCos_recovers_euclid
    (a b : Fin d → ℝ) :
    gCosine (1 : Matrix (Fin d) (Fin d) ℝ) a b =
      (a ⬝ᵥ b) / (Real.sqrt (a ⬝ᵥ a) * Real.sqrt (b ⬝ᵥ b)) := by
  simp [gCosine, gNorm, gInner, qForm]

/-- 对齐损失 `ℓ_align = g (1 - cos_G)`。 -/
def gAlignLoss (g cosv : ℝ) : ℝ :=
  g * (1 - cosv)

lemma gAlignLoss_bounds
    (g cosv : ℝ) (hg : 0 ≤ g) (hcos : -1 ≤ cosv ∧ cosv ≤ 1) :
    0 ≤ gAlignLoss g cosv ∧ gAlignLoss g cosv ≤ 2 * g := by
  unfold gAlignLoss
  constructor
  · exact mul_nonneg hg (by linarith [hcos.2])
  · calc
      g * (1 - cosv) ≤ g * 2 := by
        apply mul_le_mul_of_nonneg_left _ hg
        linarith [hcos.1]
      _ = 2 * g := by ring

lemma dotProduct_smul_right (c : ℝ) (a b : Fin d → ℝ) :
    a ⬝ᵥ (c • b) = c * (a ⬝ᵥ b) := by
  rw [dotProduct_smul, smul_eq_mul]

lemma dotProduct_self_smul (c : ℝ) (x : Fin d → ℝ) :
    (c • x) ⬝ᵥ (c • x) = c ^ 2 * (x ⬝ᵥ x) := by
  rw [dotProduct_smul_left, dotProduct_smul_right]
  ring

lemma dotProduct_sub_self (x y : Fin d → ℝ) :
    (x - y) ⬝ᵥ (x - y) = x ⬝ᵥ x - 2 * (x ⬝ᵥ y) + y ⬝ᵥ y := by
  rw [dotProduct_sub_left, dotProduct_sub, dotProduct_sub]
  have hyx : y ⬝ᵥ x = x ⬝ᵥ y := dotProduct_comm y x
  rw [hyx]
  ring

/-- 白化坐标中的余弦梯度向量
`(1/‖u‖) (v/‖v‖ - cos(u,v) u/‖u‖)`。 -/
def whitenedCosGrad (u v : Fin d → ℝ) : Fin d → ℝ :=
  let na := Real.sqrt (u ⬝ᵥ u)
  let nb := Real.sqrt (v ⬝ᵥ v)
  let c := (u ⬝ᵥ v) / (na * nb)
  (1 / na) • ((1 / nb) • v - (c / na) • u)

/-- 原始坐标中的 `G`-余弦梯度 `Lᵀ ∇_{La} cos`。 -/
def gCosGrad (L : Matrix (Fin d) (Fin d) ℝ) (a b : Fin d → ℝ) : Fin d → ℝ :=
  Lᵀ *ᵥ whitenedCosGrad (L *ᵥ a) (L *ᵥ b)

lemma whitenedCosGrad_norm_sq
    (u v : Fin d → ℝ) (hu : 0 < u ⬝ᵥ u) (hv : 0 < v ⬝ᵥ v) :
    whitenedCosGrad u v ⬝ᵥ whitenedCosGrad u v =
      (1 - ((u ⬝ᵥ v) /
        (Real.sqrt (u ⬝ᵥ u) * Real.sqrt (v ⬝ᵥ v))) ^ 2) / (u ⬝ᵥ u) := by
  unfold whitenedCosGrad
  set na : ℝ := Real.sqrt (u ⬝ᵥ u) with hna_def
  set nb : ℝ := Real.sqrt (v ⬝ᵥ v) with hnb_def
  set c : ℝ := (u ⬝ᵥ v) / (na * nb) with hc_def
  have hna_pos : 0 < na := Real.sqrt_pos.mpr hu
  have hnb_pos : 0 < nb := Real.sqrt_pos.mpr hv
  have hna2 : na ^ 2 = u ⬝ᵥ u := by
    rw [hna_def]
    exact Real.sq_sqrt (le_of_lt hu)
  have hnb2 : nb ^ 2 = v ⬝ᵥ v := by
    rw [hnb_def]
    exact Real.sq_sqrt (le_of_lt hv)
  have hc_eq : u ⬝ᵥ v = c * (na * nb) := by
    rw [hc_def]
    field_simp [ne_of_gt hna_pos, ne_of_gt hnb_pos]
  have hinner :
      ((1 / na) • ((1 / nb) • v - (c / na) • u)) ⬝ᵥ
        ((1 / na) • ((1 / nb) • v - (c / na) • u)) =
      (1 / na) ^ 2 * (
        ((1 / nb) • v - (c / na) • u) ⬝ᵥ
          ((1 / nb) • v - (c / na) • u)) := by
    rw [dotProduct_self_smul]
  rw [hinner]
  rw [dotProduct_sub_self]
  rw [dotProduct_self_smul, dotProduct_self_smul]
  rw [dotProduct_smul_left, dotProduct_smul_right]
  have hvu : v ⬝ᵥ u = u ⬝ᵥ v := dotProduct_comm v u
  rw [hvu]
  rw [hc_eq, ← hna2, ← hnb2]
  have hna_ne : na ≠ 0 := ne_of_gt hna_pos
  have hnb_ne : nb ≠ 0 := ne_of_gt hnb_pos
  field_simp [hna_ne, hnb_ne]
  ring

lemma gCosGrad_whitened
    (L Linv : Matrix (Fin d) (Fin d) ℝ) (a b : Fin d → ℝ)
    (hLLinv : L * Linv = 1) :
    Linvᵀ *ᵥ gCosGrad L a b =
      whitenedCosGrad (L *ᵥ a) (L *ᵥ b) := by
  unfold gCosGrad
  rw [Matrix.mulVec_mulVec]
  have h : Linvᵀ * Lᵀ = 1 := by
    rw [← Matrix.transpose_mul, hLLinv, Matrix.transpose_one]
  rw [h, Matrix.one_mulVec]

lemma gCos_grad_norm
    (G L Linv Ginv : Matrix (Fin d) (Fin d) ℝ) (a b : Fin d → ℝ)
    (hL : Lᵀ * L = G) (hLLinv : L * Linv = 1)
    (hGinv : Linv * Linvᵀ = Ginv)
    (hLa : 0 < qForm G a) (hLb : 0 < qForm G b) :
    qForm Ginv (gCosGrad L a b) =
      (1 - (gCosine G a b) ^ 2) / qForm G a ∧
    qForm Ginv (gCosGrad L a b) ≤ 1 / qForm G a := by
  have hLa' : 0 < (L *ᵥ a) ⬝ᵥ (L *ᵥ a) := by
    rw [← qForm_eq_whitened G L hL a]
    exact hLa
  have hLb' : 0 < (L *ᵥ b) ⬝ᵥ (L *ᵥ b) := by
    rw [← qForm_eq_whitened G L hL b]
    exact hLb
  have hGinv' : (Linvᵀ)ᵀ * Linvᵀ = Ginv := by
    rw [Matrix.transpose_transpose]
    exact hGinv
  have hq : qForm Ginv (gCosGrad L a b) =
      whitenedCosGrad (L *ᵥ a) (L *ᵥ b) ⬝ᵥ
        whitenedCosGrad (L *ᵥ a) (L *ᵥ b) := by
    rw [qForm_eq_whitened Ginv (Linvᵀ) hGinv' (gCosGrad L a b)]
    rw [gCosGrad_whitened L Linv a b hLLinv]
  have hcos : gCosine G a b =
      ((L *ᵥ a) ⬝ᵥ (L *ᵥ b)) /
        (Real.sqrt ((L *ᵥ a) ⬝ᵥ (L *ᵥ a)) *
          Real.sqrt ((L *ᵥ b) ⬝ᵥ (L *ᵥ b))) := by
    unfold gCosine gNorm
    rw [gInner_eq_whitened G L hL a b, qForm_eq_whitened G L hL a,
      qForm_eq_whitened G L hL b]
  have hq_eq : qForm Ginv (gCosGrad L a b) =
      (1 - (gCosine G a b) ^ 2) / qForm G a := by
    rw [hq, whitenedCosGrad_norm_sq (L *ᵥ a) (L *ᵥ b) hLa' hLb']
    rw [hcos, qForm_eq_whitened G L hL a]
  constructor
  · exact hq_eq
  · rw [hq_eq]
    have hnum : 1 - (gCosine G a b) ^ 2 ≤ 1 := by
      nlinarith [sq_nonneg (gCosine G a b)]
    exact div_le_div_of_nonneg_right hnum (le_of_lt hLa)

end D7

/-! ## D8：重叠指标与结构零重叠 -/

section D8

variable {d k : ℕ}

lemma qForm_mulVec
    (G A : Matrix (Fin d) (Fin d) ℝ) (x : Fin d → ℝ) :
    qForm G (A *ᵥ x) = x ⬝ᵥ ((Aᵀ * G * A) *ᵥ x) := by
  unfold qForm
  rw [dotProduct_mulVec_left A x (G *ᵥ (A *ᵥ x))]
  congr 1
  rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]

lemma qForm_subspace_orthonormal
    (G Q : Matrix (Fin d) (Fin d) ℝ) (BQ : Matrix (Fin d) (Fin d) ℝ)
    (hBQ : BQᵀ * (Qᵀ * G * Q) * BQ = 1) (x : Fin d → ℝ) :
    qForm G (Q *ᵥ (BQ *ᵥ x)) = x ⬝ᵥ x := by
  rw [Matrix.mulVec_mulVec]
  rw [qForm_mulVec G (Q * BQ) x]
  have hmat : (Q * BQ)ᵀ * G * (Q * BQ) =
      BQᵀ * (Qᵀ * G * Q) * BQ := by
    rw [Matrix.transpose_mul]
    simp only [Matrix.mul_assoc]
  rw [hmat, hBQ, Matrix.one_mulVec]

lemma gInner_subspace
    (G Q T BQ BT : Matrix (Fin d) (Fin d) ℝ)
    (x y : Fin d → ℝ) :
    gInner G (Q *ᵥ (BQ *ᵥ x)) (T *ᵥ (BT *ᵥ y)) =
      x ⬝ᵥ ((BQᵀ * (Qᵀ * G * T) * BT) *ᵥ y) := by
  unfold gInner
  rw [dotProduct_mulVec_left Q (BQ *ᵥ x) (G *ᵥ (T *ᵥ (BT *ᵥ y)))]
  rw [dotProduct_mulVec_left BQ x (Qᵀ *ᵥ (G *ᵥ (T *ᵥ (BT *ᵥ y))))]
  congr 1
  -- 将向量矩阵乘积整理为 `(BQᵀ * (Qᵀ * G * T) * BT) *ᵥ y`
  simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]

/-- 归一化重叠矩阵 `M = BQᵀ (Qᵀ G T) BT`，对应 `G_QQ^{-1/2} G_QT G_TT^{-1/2}`。 -/
def overlapM (G Q T BQ BT : Matrix (Fin d) (Fin d) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  BQᵀ * (Qᵀ * G * T) * BT

lemma overlap_bilinear_bound
    (G L Q T BQ BT : Matrix (Fin d) (Fin d) ℝ)
    (hL : Lᵀ * L = G)
    (hBQ : BQᵀ * (Qᵀ * G * Q) * BQ = 1)
    (hBT : BTᵀ * (Tᵀ * G * T) * BT = 1)
    (x y : Fin d → ℝ) :
    (x ⬝ᵥ (overlapM G Q T BQ BT *ᵥ y)) ^ 2 ≤
      (x ⬝ᵥ x) * (y ⬝ᵥ y) := by
  let u : Fin d → ℝ := Q *ᵥ (BQ *ᵥ x)
  let v : Fin d → ℝ := T *ᵥ (BT *ᵥ y)
  have hcross : x ⬝ᵥ (overlapM G Q T BQ BT *ᵥ y) = gInner G u v := by
    dsimp [u, v, overlapM]
    exact (gInner_subspace G Q T BQ BT x y).symm
  have hqu : qForm G u = x ⬝ᵥ x := qForm_subspace_orthonormal G Q BQ hBQ x
  have hqv : qForm G v = y ⬝ᵥ y := qForm_subspace_orthonormal G T BT hBT y
  have hinner : gInner G u v = (L *ᵥ u) ⬝ᵥ (L *ᵥ v) :=
    gInner_eq_whitened G L hL u v
  have hqu' : qForm G u = (L *ᵥ u) ⬝ᵥ (L *ᵥ u) :=
    qForm_eq_whitened G L hL u
  have hqv' : qForm G v = (L *ᵥ v) ⬝ᵥ (L *ᵥ v) :=
    qForm_eq_whitened G L hL v
  rw [hcross, hinner]
  have hcs := dotProduct_cauchy_schwarz (L *ᵥ u) (L *ᵥ v)
  rwa [← hqu', ← hqv', hqu, hqv] at hcs

lemma dotProduct_transpose_mulVec
    (M : Matrix (Fin d) (Fin d) ℝ) (x y : Fin d → ℝ) :
    x ⬝ᵥ (Mᵀ *ᵥ y) = y ⬝ᵥ (M *ᵥ x) := by
  rw [dotProduct_comm, dotProduct_mulVec_left, Matrix.transpose_transpose]

lemma norm_bound_of_bilinear_bound
    (N : Matrix (Fin d) (Fin d) ℝ)
    (h : ∀ x y : Fin d → ℝ,
      (x ⬝ᵥ (N *ᵥ y)) ^ 2 ≤ (x ⬝ᵥ x) * (y ⬝ᵥ y)) :
    ∀ x : Fin d → ℝ, (Nᵀ *ᵥ x) ⬝ᵥ (Nᵀ *ᵥ x) ≤ x ⬝ᵥ x := by
  intro x
  let z : Fin d → ℝ := Nᵀ *ᵥ x
  let s : ℝ := z ⬝ᵥ z
  have hval : x ⬝ᵥ (N *ᵥ z) = s := by
    dsimp [z, s]
    rw [dotProduct_comm, dotProduct_mulVec_left]
  have h0 := h x z
  have h0' : s ^ 2 ≤ (x ⬝ᵥ x) * s := by
    simpa [hval] using h0
  have hs_nonneg : 0 ≤ s := dotProduct_self_nonneg z
  by_cases hs : s = 0
  · have : z ⬝ᵥ z = 0 := hs
    rw [this]
    exact dotProduct_self_nonneg x
  · have hs_pos : 0 < s := lt_of_le_of_ne hs_nonneg (Ne.symm hs)
    have hle : s * s ≤ (x ⬝ᵥ x) * s := by simpa [pow_two] using h0'
    have hres : s ≤ x ⬝ᵥ x := le_of_mul_le_mul_right hle hs_pos
    exact hres

lemma operator_norm_le_of_bilinear_bound
    (M : Matrix (Fin d) (Fin d) ℝ)
    (h : ∀ x y : Fin d → ℝ,
      (x ⬝ᵥ (M *ᵥ y)) ^ 2 ≤ (x ⬝ᵥ x) * (y ⬝ᵥ y)) :
    ∀ x : Fin d → ℝ, (M *ᵥ x) ⬝ᵥ (M *ᵥ x) ≤ x ⬝ᵥ x := by
  have hMT : ∀ a b : Fin d → ℝ,
      (a ⬝ᵥ (Mᵀ *ᵥ b)) ^ 2 ≤ (a ⬝ᵥ a) * (b ⬝ᵥ b) := by
    intro a b
    rw [dotProduct_transpose_mulVec]
    rw [mul_comm (a ⬝ᵥ a) (b ⬝ᵥ b)]
    exact h b a
  have hbound := norm_bound_of_bilinear_bound Mᵀ hMT
  intro x
  have hx := hbound x
  simpa [Matrix.transpose_transpose] using hx

/-- 重叠指标 `η_Q(T) = tr(G_QTᵀ G_QQ^{-1} G_QT)/tr(G_TT)`。 -/
def overlapEta (GQT GQQInv GTT : Matrix (Fin d) (Fin d) ℝ) : ℝ :=
  Matrix.trace (GQTᵀ * GQQInv * GQT) / Matrix.trace GTT

/-- Q 投影移除比例 `ρ_Q(T) = 1 - η_Q(T)`。 -/
def overlapRho (GQT GQQInv GTT : Matrix (Fin d) (Fin d) ℝ) : ℝ :=
  1 - overlapEta GQT GQQInv GTT

lemma trace_transpose_mul_self_nonneg
    (A : Matrix (Fin d) (Fin d) ℝ) :
    0 ≤ Matrix.trace (Aᵀ * A) := by
  rw [Matrix.trace_mul_comm]
  exact trace_mul_transpose_self_nonneg A

lemma qForm_one_sub_transpose_mul
    (M : Matrix (Fin d) (Fin d) ℝ) (x : Fin d → ℝ) :
    qForm (1 - Mᵀ * M) x = (x ⬝ᵥ x) - (M *ᵥ x) ⬝ᵥ (M *ᵥ x) := by
  unfold qForm
  rw [Matrix.sub_mulVec, Matrix.one_mulVec]
  rw [dotProduct_sub]
  congr 1
  rw [← Matrix.mulVec_mulVec (M := Mᵀ) (N := M) (v := x)]
  rw [dotProduct_mulVec_left M x (M *ᵥ x)]

lemma trace_transpose_mul_psd_nonneg
    (P A : Matrix (Fin d) (Fin d) ℝ)
    (hP : ∀ x : Fin d → ℝ, 0 ≤ qForm P x) :
    0 ≤ Matrix.trace (Aᵀ * P * A) := by
  rw [Matrix.trace]
  apply Finset.sum_nonneg
  intro j _
  rw [Matrix.diag_apply]
  have hcol : (Aᵀ * P * A) j j = qForm P (A *ᵥ (Pi.single j 1)) := by
    unfold qForm
    rw [mulVec_single_eq_col]
    simp only [dotProduct, Matrix.mul_apply, Matrix.mulVec, Matrix.transpose_apply,
      Finset.mul_sum, mul_comm, mul_left_comm]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro a _
    apply Finset.sum_congr rfl
    intro b _
    ring
  rw [hcol]
  exact hP _

lemma overlap_numerator_eq
    (BQ BQinv M BTinv : Matrix (Fin d) (Fin d) ℝ)
    (hBQ : BQinv * BQ = 1) :
    (BQinvᵀ * M * BTinv)ᵀ * (BQ * BQᵀ) * (BQinvᵀ * M * BTinv) =
      BTinvᵀ * (Mᵀ * M) * BTinv := by
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
  have hBQt : BQᵀ * BQinvᵀ = 1 := by
    rw [← Matrix.transpose_mul, hBQ, Matrix.transpose_one]
  calc
    BTinvᵀ * (Mᵀ * BQinv) * (BQ * BQᵀ) * (BQinvᵀ * M * BTinv)
        = BTinvᵀ * Mᵀ * (BQinv * BQ) * (BQᵀ * BQinvᵀ) * M * BTinv := by
          simp only [Matrix.mul_assoc]
    _ = BTinvᵀ * Mᵀ * M * BTinv := by
          rw [hBQ, hBQt]
          simp only [Matrix.mul_one]
    _ = BTinvᵀ * (Mᵀ * M) * BTinv := by
          simp only [Matrix.mul_assoc]

lemma overlap_trace_removed_bounds
    (BQ BQinv BTinv M : Matrix (Fin d) (Fin d) ℝ)
    (hBQ : BQinv * BQ = 1)
    (hM : ∀ x : Fin d → ℝ, (M *ᵥ x) ⬝ᵥ (M *ᵥ x) ≤ x ⬝ᵥ x)
    (hden : 0 < Matrix.trace (BTinvᵀ * BTinv)) :
    let GQQInv : Matrix (Fin d) (Fin d) ℝ := BQ * BQᵀ
    let GQT : Matrix (Fin d) (Fin d) ℝ := BQinvᵀ * M * BTinv
    let GTT : Matrix (Fin d) (Fin d) ℝ := BTinvᵀ * BTinv
    0 ≤ overlapEta GQT GQQInv GTT ∧ overlapEta GQT GQQInv GTT ≤ 1 ∧
      0 ≤ overlapRho GQT GQQInv GTT ∧ overlapRho GQT GQQInv GTT ≤ 1 := by
  intro GQQInv GQT GTT
  have hnum_eq : Matrix.trace (GQTᵀ * GQQInv * GQT) =
      Matrix.trace (BTinvᵀ * (Mᵀ * M) * BTinv) := by
    dsimp [GQT, GQQInv]
    rw [overlap_numerator_eq BQ BQinv M BTinv hBQ]
  have hnum_nonneg : 0 ≤ Matrix.trace (GQTᵀ * GQQInv * GQT) := by
    rw [hnum_eq]
    have hfac : BTinvᵀ * (Mᵀ * M) * BTinv =
        (M * BTinv)ᵀ * (M * BTinv) := by
      rw [Matrix.transpose_mul]
      simp only [Matrix.mul_assoc]
    rw [hfac]
    exact trace_transpose_mul_self_nonneg (M * BTinv)
  have hnum_le : Matrix.trace (GQTᵀ * GQQInv * GQT) ≤
      Matrix.trace GTT := by
    rw [hnum_eq]
    dsimp [GTT]
    have hP : ∀ x : Fin d → ℝ, 0 ≤ qForm (1 - Mᵀ * M) x := by
      intro x
      rw [qForm_one_sub_transpose_mul]
      have := hM x
      linarith
    have hnonneg := trace_transpose_mul_psd_nonneg (1 - Mᵀ * M) BTinv hP
    have hsplit : BTinvᵀ * (1 - Mᵀ * M) * BTinv =
        BTinvᵀ * BTinv - BTinvᵀ * (Mᵀ * M) * BTinv := by
      rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one]
    rw [hsplit, Matrix.trace_sub] at hnonneg
    linarith
  have heta0 : 0 ≤ overlapEta GQT GQQInv GTT := by
    unfold overlapEta
    exact div_nonneg hnum_nonneg (le_of_lt hden)
  have heta1 : overlapEta GQT GQQInv GTT ≤ 1 := by
    unfold overlapEta
    rw [div_le_one hden]
    exact hnum_le
  have hrho0 : 0 ≤ overlapRho GQT GQQInv GTT := by
    unfold overlapRho
    linarith
  have hrho1 : overlapRho GQT GQQInv GTT ≤ 1 := by
    unfold overlapRho
    linarith
  exact ⟨heta0, heta1, hrho0, hrho1⟩

lemma overlap_whitening_invariant
    (G L Q T BQ BT : Matrix (Fin d) (Fin d) ℝ)
    (hL : Lᵀ * L = G) :
    overlapM G Q T BQ BT = (L * Q * BQ)ᵀ * (L * T * BT) := by
  unfold overlapM
  rw [← hL]
  simp only [Matrix.transpose_mul, Matrix.mul_assoc]

lemma overlap_scale_invariant
    (G Q T BQ BT : Matrix (Fin d) (Fin d) ℝ) (c : ℝ) (hc : 0 < c)
    (BQ' BT' : Matrix (Fin d) (Fin d) ℝ)
    (hBQ' : BQ' = (1 / Real.sqrt c) • BQ)
    (hBT' : BT' = (1 / Real.sqrt c) • BT) :
    overlapM (c • G) Q T BQ' BT' = overlapM G Q T BQ BT := by
  have hsqrt_ne : Real.sqrt c ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hc)
  have hsqrt2 : Real.sqrt c * Real.sqrt c = c := Real.mul_self_sqrt (le_of_lt hc)
  unfold overlapM
  rw [hBQ', hBT', Matrix.transpose_smul]
  simp only [Matrix.smul_mul, Matrix.mul_smul, smul_smul]
  have hcoef : (1 / Real.sqrt c) * (c * (1 / Real.sqrt c)) = 1 := by
    field_simp [hsqrt_ne]
    linarith [hsqrt2]
  rw [hcoef, one_smul]

lemma overlap_euclid_recovery
    (Q T BQ BT : Matrix (Fin d) (Fin d) ℝ) :
    overlapM (1 : Matrix (Fin d) (Fin d) ℝ) Q T BQ BT =
      BQᵀ * (Qᵀ * T) * BT := by
  simp [overlapM]

lemma overlap_cos_bounds
    (G L Q T BQ BT : Matrix (Fin d) (Fin d) ℝ)
    (hL : Lᵀ * L = G)
    (hBQ : BQᵀ * (Qᵀ * G * Q) * BQ = 1)
    (hBT : BTᵀ * (Tᵀ * G * T) * BT = 1) :
    (∀ x y : Fin d → ℝ,
      (x ⬝ᵥ (overlapM G Q T BQ BT *ᵥ y)) ^ 2 ≤
        (x ⬝ᵥ x) * (y ⬝ᵥ y)) ∧
    (∀ x : Fin d → ℝ,
      (overlapM G Q T BQ BT *ᵥ x) ⬝ᵥ (overlapM G Q T BQ BT *ᵥ x) ≤
        x ⬝ᵥ x) := by
  have hb := overlap_bilinear_bound G L Q T BQ BT hL hBQ hBT
  exact ⟨hb, operator_norm_le_of_bilinear_bound _ hb⟩

end D8

/-! ## D9：结构零重叠 -/

section D9

variable {d : ℕ}

lemma spectralMetric_structural_zero_overlap
    (G Q T W GQQInv GTT : Matrix (Fin d) (Fin d) ℝ)
    (hGsym : Gᵀ = G) (hInv : G * Q = Q * W) (hOrth : Qᵀ * T = 0) :
    Qᵀ * G * T = 0 ∧
      overlapEta (Qᵀ * G * T) GQQInv GTT = 0 ∧
      overlapRho (Qᵀ * G * T) GQQInv GTT = 1 := by
  have hzero : Qᵀ * G * T = 0 := by
    calc
      Qᵀ * G * T = (G * Q)ᵀ * T := by
        rw [Matrix.transpose_mul, hGsym]
      _ = (Q * W)ᵀ * T := by rw [hInv]
      _ = Wᵀ * (Qᵀ * T) := by
        rw [Matrix.transpose_mul]
        simp only [Matrix.mul_assoc]
      _ = 0 := by rw [hOrth, Matrix.mul_zero]
  refine ⟨hzero, ?_, ?_⟩
  · simp [overlapEta, hzero]
  · simp [overlapRho, overlapEta, hzero]

end D9

/-! ## D10：decoder Jacobian 拉回 -/

section D10

variable {d dh V : ℕ}

/-- 每个 token 共享 `G_head` 的块对角矩阵 `I_L ⊗ G_head`。 -/
def headBlock (L : ℕ) (Ghead : Matrix (Fin dh) (Fin dh) ℝ) :
    Matrix (Fin dh × Fin L) (Fin dh × Fin L) ℝ :=
  Matrix.blockDiagonal (fun _ : Fin L => Ghead)

/-- decoder 拉回度量 `Jᵀ (I_L ⊗ G_head) J`。 -/
def decPullback (L : ℕ)
    (J : Matrix (Fin dh × Fin L) (Fin d × Fin L) ℝ)
    (Ghead : Matrix (Fin dh) (Fin dh) ℝ) :
    Matrix (Fin d × Fin L) (Fin d × Fin L) ℝ :=
  Jᵀ * headBlock L Ghead * J

/-- 任意有限索引上的二次型。 -/
def qFormAny {ι : Type*} [Fintype ι] (G : Matrix ι ι ℝ) (x : ι → ℝ) : ℝ :=
  x ⬝ᵥ (G *ᵥ x)

lemma dotProduct_self_nonneg_any {ι : Type*} [Fintype ι] (x : ι → ℝ) :
    0 ≤ x ⬝ᵥ x := by
  rw [dotProduct]
  exact Finset.sum_nonneg (fun i _ => by nlinarith [sq_nonneg (x i)])

lemma dotProduct_self_pos_any {ι : Type*} [Fintype ι] {x : ι → ℝ} (hx : x ≠ 0) :
    0 < x ⬝ᵥ x := by
  rw [dotProduct]
  have hex : ∃ i, x i ≠ 0 := by
    by_contra h
    apply hx
    funext i
    by_contra hi
    exact h ⟨i, hi⟩
  rcases hex with ⟨i, hi⟩
  have hle : x i * x i ≤ ∑ j, x j * x j :=
    Finset.single_le_sum (fun j _ => mul_self_nonneg (x j)) (Finset.mem_univ i)
  exact lt_of_lt_of_le (mul_self_pos.mpr hi) hle

lemma blockDiagonal_mulVec_apply {m n L : ℕ}
    (M : Fin L → Matrix (Fin m) (Fin n) ℝ)
    (x : Fin n × Fin L → ℝ) (i : Fin m) (p : Fin L) :
    ((Matrix.blockDiagonal M) *ᵥ x) (i, p) =
      (M p *ᵥ (fun j => x (j, p))) i := by
  unfold Matrix.mulVec dotProduct
  simp only [Matrix.blockDiagonal_apply]
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro j _
  simp

lemma blockDiagonal_injective {dh L V : ℕ}
    (W : Matrix (Fin V) (Fin dh) ℝ)
    (hW : Function.Injective (fun x => W *ᵥ x)) :
    Function.Injective
      (fun x : Fin dh × Fin L → ℝ =>
        (Matrix.blockDiagonal (fun _ : Fin L => W)) *ᵥ x) := by
  intro x y hxy
  dsimp only at hxy
  funext iq
  rcases iq with ⟨i, p⟩
  have hblock : (fun j => x (j, p)) = fun j => y (j, p) := by
    apply hW
    funext r
    have hcomp := congrFun hxy (r, p)
    rw [blockDiagonal_mulVec_apply, blockDiagonal_mulVec_apply] at hcomp
    exact hcomp
  exact congrFun hblock i

lemma dotProduct_mulVec_left_any {ι κ : Type*} [Fintype ι] [Fintype κ]
    (A : Matrix κ ι ℝ) (x : ι → ℝ) (y : κ → ℝ) :
    (A *ᵥ x) ⬝ᵥ y = x ⬝ᵥ (Aᵀ *ᵥ y) := by
  rw [dotProduct_comm, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, dotProduct_comm]

lemma qFormAny_conj {ι κ : Type*} [Fintype ι] [Fintype κ]
    (A : Matrix κ ι ℝ) (B : Matrix κ κ ℝ) (x : ι → ℝ) :
    qFormAny (Aᵀ * B * A) x = qFormAny B (A *ᵥ x) := by
  unfold qFormAny
  rw [dotProduct_mulVec_left_any A x (B *ᵥ (A *ᵥ x))]
  congr 1
  rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]

lemma headBlock_gram (L : ℕ) (W : Matrix (Fin V) (Fin dh) ℝ) :
    headBlock L (Wᵀ * W) =
      (Matrix.blockDiagonal (fun _ : Fin L => W))ᵀ *
        Matrix.blockDiagonal (fun _ : Fin L => W) := by
  unfold headBlock
  rw [Matrix.blockDiagonal_transpose, ← Matrix.blockDiagonal_mul]

lemma qFormAny_transpose_mul_self
    {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq κ]
    (A : Matrix κ ι ℝ) (x : ι → ℝ) :
    qFormAny (Aᵀ * A) x = (A *ᵥ x) ⬝ᵥ (A *ᵥ x) := by
  have h := qFormAny_conj A (1 : Matrix κ κ ℝ) x
  simpa [qFormAny] using h

lemma decPullback_psd (L : ℕ)
    (J : Matrix (Fin dh × Fin L) (Fin d × Fin L) ℝ)
    (W : Matrix (Fin V) (Fin dh) ℝ) (u : Fin d × Fin L → ℝ) :
    0 ≤ qFormAny (decPullback L J (Wᵀ * W)) u := by
  unfold decPullback
  rw [qFormAny_conj J (headBlock L (Wᵀ * W)) u]
  rw [headBlock_gram L W]
  rw [qFormAny_transpose_mul_self]
  exact dotProduct_self_nonneg_any _

lemma decPullback_pd (L : ℕ)
    (J : Matrix (Fin dh × Fin L) (Fin d × Fin L) ℝ)
    (W : Matrix (Fin V) (Fin dh) ℝ)
    (hJ : Function.Injective (fun u => J *ᵥ u))
    (hW : Function.Injective (fun x => W *ᵥ x))
    (u : Fin d × Fin L → ℝ) (hu : u ≠ 0) :
    0 < qFormAny (decPullback L J (Wᵀ * W)) u := by
  let Wblk : Matrix (Fin V × Fin L) (Fin dh × Fin L) ℝ :=
    Matrix.blockDiagonal (fun _ : Fin L => W)
  have hJu : J *ᵥ u ≠ 0 := by
    intro h0
    apply hu
    apply hJ
    simpa using h0
  have hWblk_inj : Function.Injective (fun x => Wblk *ᵥ x) :=
    blockDiagonal_injective (L := L) W hW
  have hWJu : Wblk *ᵥ (J *ᵥ u) ≠ 0 := by
    intro h0
    apply hJu
    apply hWblk_inj
    simpa using h0
  have hq : qFormAny (decPullback L J (Wᵀ * W)) u =
      (Wblk *ᵥ (J *ᵥ u)) ⬝ᵥ (Wblk *ᵥ (J *ᵥ u)) := by
    unfold decPullback
    rw [qFormAny_conj J (headBlock L (Wᵀ * W)) u]
    have hgram : headBlock L (Wᵀ * W) = Wblkᵀ * Wblk := by
      dsimp [Wblk]
      exact headBlock_gram L W
    rw [hgram, qFormAny_transpose_mul_self]
  rw [hq]
  exact dotProduct_self_pos_any hWJu

lemma decPullback_linear_head_special_case (L : ℕ)
    (W : Matrix (Fin V) (Fin dh) ℝ) :
    decPullback L (1 : Matrix (Fin dh × Fin L) (Fin dh × Fin L) ℝ) (Wᵀ * W) =
      headBlock L (Wᵀ * W) := by
  unfold decPullback
  simp

lemma rank_headBlock_le (L : ℕ) (Ghead : Matrix (Fin dh) (Fin dh) ℝ) :
    Matrix.rank (headBlock L Ghead) ≤ L * Matrix.rank Ghead := by
  classical
  let r : ℕ := Matrix.rank Ghead
  let S : Submodule ℝ (Fin dh → ℝ) := LinearMap.range Ghead.mulVecLin
  have hfin : Module.finrank ℝ S = r := rfl
  let b : Module.Basis (Fin r) ℝ S := Module.finBasis ℝ S
  let e : Fin L × Fin r → (Fin dh × Fin L → ℝ) :=
    fun pj iq => if iq.2 = pj.1 then ((b pj.2 : S) : Fin dh → ℝ) iq.1 else 0
  have hcol_mem : ∀ (i : Fin dh) (p : Fin L),
      (headBlock L Ghead).col (i, p) ∈ Submodule.span ℝ (Set.range e) := by
    intro i p
    have hmemS : (fun j => Ghead j i) ∈ S := by
      refine ⟨Pi.single i 1, ?_⟩
      rw [Matrix.mulVecLin_apply]
      funext j
      simp [Matrix.mulVec]
    let s_elem : S := ⟨fun j => Ghead j i, hmemS⟩
    have hrepr := b.sum_repr s_elem
    have hrepr_vec : ∑ j : Fin r, b.repr s_elem j • ((b j : S) : Fin dh → ℝ) =
        (fun j => Ghead j i) := by
      have h := congrArg (fun x : S => (x : Fin dh → ℝ)) hrepr
      simp only [Submodule.coe_sum, Submodule.coe_smul] at h
      simpa using h
    have hcol_eq : (headBlock L Ghead).col (i, p) =
        ∑ j : Fin r, b.repr s_elem j • e (p, j) := by
      funext iq
      rcases iq with ⟨a, q⟩
      by_cases hq : q = p
      · subst hq
        have hrepr_a := congrFun hrepr_vec a
        simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul] at hrepr_a
        simp only [Matrix.col_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, e, ite_true]
        unfold headBlock
        rw [Matrix.blockDiagonal_apply]
        simp only [ite_true]
        exact hrepr_a.symm
      · simp [Matrix.col_apply, headBlock, Matrix.blockDiagonal_apply, e, hq]
    rw [hcol_eq]
    apply Submodule.sum_mem
    intro j _
    apply Submodule.smul_mem
    exact Submodule.subset_span ⟨(p, j), rfl⟩
  have hspan_le : Submodule.span ℝ (Set.range (headBlock L Ghead).col) ≤
      Submodule.span ℝ (Set.range e) := by
    rw [Submodule.span_le]
    rintro _ ⟨⟨i, p⟩, rfl⟩
    exact hcol_mem i p
  rw [Matrix.rank_eq_finrank_span_cols]
  calc
    Module.finrank ℝ (Submodule.span ℝ (Set.range (headBlock L Ghead).col))
        ≤ Module.finrank ℝ (Submodule.span ℝ (Set.range e)) :=
          Submodule.finrank_mono hspan_le
    _ ≤ (Finset.univ.image e).card := by
          have hspan_range : Submodule.span ℝ (Set.range e) =
              Submodule.span ℝ
                ((Finset.univ.image e : Finset (Fin dh × Fin L → ℝ)) : Set _) := by
            congr 1
            ext y
            simp
          rw [hspan_range]
          exact finrank_span_finset_le_card _
    _ ≤ (Finset.univ : Finset (Fin L × Fin r)).card := Finset.card_image_le
    _ = L * r := by simp [Fintype.card_prod]
    _ = L * Matrix.rank Ghead := rfl

lemma decPullback_rank_bound (L : ℕ)
    (J : Matrix (Fin dh × Fin L) (Fin d × Fin L) ℝ)
    (Ghead : Matrix (Fin dh) (Fin dh) ℝ) :
    Matrix.rank (decPullback L J Ghead) ≤
      min (L * d) (L * Matrix.rank Ghead) := by
  apply le_min
  · calc
      Matrix.rank (decPullback L J Ghead)
          ≤ Fintype.card (Fin d × Fin L) := Matrix.rank_le_card_width _
      _ = L * d := by simp [Fintype.card_prod, Nat.mul_comm]
  · calc
      Matrix.rank (decPullback L J Ghead)
          ≤ Matrix.rank (headBlock L Ghead) := by
            unfold decPullback
            calc
              Matrix.rank (Jᵀ * headBlock L Ghead * J)
                  ≤ Matrix.rank (Jᵀ * headBlock L Ghead) :=
                    Matrix.rank_mul_le_left _ _
              _ ≤ Matrix.rank (headBlock L Ghead) :=
                    Matrix.rank_mul_le_right _ _
      _ ≤ L * Matrix.rank Ghead := rank_headBlock_le L Ghead

lemma qFormAny_add_matrix
    {ι : Type*} [Fintype ι] (A B : Matrix ι ι ℝ) (x : ι → ℝ) :
    qFormAny (A + B) x = qFormAny A x + qFormAny B x := by
  unfold qFormAny
  rw [Matrix.add_mulVec, dotProduct_add]

lemma qFormAny_sum_smul
    {κ ι : Type*} [Fintype κ] [Fintype ι] (w : κ → ℝ)
    (A : κ → Matrix ι ι ℝ) (x : ι → ℝ) :
    qFormAny (∑ s, w s • A s) x = ∑ s, w s * qFormAny (A s) x := by
  unfold qFormAny
  rw [Matrix.sum_mulVec, dotProduct_sum]
  apply Finset.sum_congr rfl
  intro s _
  rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]

lemma qFormAny_matrix_smul
    {ι : Type*} [Fintype ι] (c : ℝ) (G : Matrix ι ι ℝ) (x : ι → ℝ) :
    qFormAny (c • G) x = c * qFormAny G x := by
  unfold qFormAny
  rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]

lemma weightedAvgMat_psd
    {κ ι : Type*} [Fintype κ] [Fintype ι] (w : κ → ℝ)
    (A : κ → Matrix ι ι ℝ)
    (hw : ∀ s, 0 ≤ w s) (hA : ∀ s, ∀ x : ι → ℝ, 0 ≤ qFormAny (A s) x)
    (x : ι → ℝ) :
    0 ≤ qFormAny (∑ s, w s • A s) x := by
  rw [qFormAny_sum_smul]
  exact Finset.sum_nonneg (fun s _ => mul_nonneg (hw s) (hA s x))

/-- 样本加权平均的 decoder 拉回。 -/
def decPullbackAvg {κ : Type*} [Fintype κ] (L : ℕ) (w : κ → ℝ)
    (J : κ → Matrix (Fin dh × Fin L) (Fin d × Fin L) ℝ)
    (Ghead : Matrix (Fin dh) (Fin dh) ℝ) :
    Matrix (Fin d × Fin L) (Fin d × Fin L) ℝ :=
  ∑ s, w s • decPullback L (J s) Ghead

lemma decPullbackAvg_psd
    {κ : Type*} [Fintype κ] (L : ℕ) (w : κ → ℝ)
    (J : κ → Matrix (Fin dh × Fin L) (Fin d × Fin L) ℝ)
    (W : Matrix (Fin V) (Fin dh) ℝ)
    (hw : ∀ s, 0 ≤ w s) (u : Fin d × Fin L → ℝ) :
    0 ≤ qFormAny (decPullbackAvg L w J (Wᵀ * W)) u := by
  unfold decPullbackAvg
  exact weightedAvgMat_psd w (fun s => decPullback L (J s) (Wᵀ * W))
    hw (fun s => decPullback_psd L (J s) W) u

/-- anchor 扰动平均拉回的 PSD。 -/
lemma decPullback_anchor_psd
    {κ : Type*} [Fintype κ] (L : ℕ) (w : κ → ℝ)
    (Janchor : κ → Matrix (Fin dh × Fin L) (Fin d × Fin L) ℝ)
    (W : Matrix (Fin V) (Fin dh) ℝ)
    (hw : ∀ s, 0 ≤ w s) (u : Fin d × Fin L → ℝ) :
    0 ≤ qFormAny (decPullbackAvg L w Janchor (Wᵀ * W)) u :=
  decPullbackAvg_psd L w Janchor W hw u

/-- residual 扰动平均拉回的 PSD。 -/
lemma decPullback_residual_psd
    {κ : Type*} [Fintype κ] (L : ℕ) (w : κ → ℝ)
    (Jres : κ → Matrix (Fin dh × Fin L) (Fin d × Fin L) ℝ)
    (W : Matrix (Fin V) (Fin dh) ℝ)
    (hw : ∀ s, 0 ≤ w s) (u : Fin d × Fin L → ℝ) :
    0 ≤ qFormAny (decPullbackAvg L w Jres (Wᵀ * W)) u :=
  decPullbackAvg_psd L w Jres W hw u

/-- 按 trace/d 归一化。 -/
def traceNormalize {ι : Type*} [Fintype ι]
    (G : Matrix ι ι ℝ) : Matrix ι ι ℝ :=
  ((Fintype.card ι : ℝ) / Matrix.trace G) • G

lemma traceNormalize_psd
    {ι : Type*} [Fintype ι] (G : Matrix ι ι ℝ)
    (hPSD : ∀ x : ι → ℝ, 0 ≤ qFormAny G x)
    (htrace : 0 ≤ Matrix.trace G) :
    ∀ x : ι → ℝ, 0 ≤ qFormAny (traceNormalize G) x := by
  intro x
  unfold traceNormalize
  rw [qFormAny_matrix_smul]
  exact mul_nonneg (div_nonneg (Nat.cast_nonneg _) htrace) (hPSD x)

/-- 两模态 trace 归一化后的等权组合 `G_comb = 1/2 (G_text + G_image)`。 -/
def combMetric {ι : Type*} [Fintype ι]
    (G1 G2 : Matrix ι ι ℝ) : Matrix ι ι ℝ :=
  (1 / 2 : ℝ) • (traceNormalize G1 + traceNormalize G2)

lemma decPullback_comb_psd
    {ι : Type*} [Fintype ι]
    (Gtext Gimage : Matrix ι ι ℝ)
    (htext : ∀ x : ι → ℝ, 0 ≤ qFormAny Gtext x)
    (himage : ∀ x : ι → ℝ, 0 ≤ qFormAny Gimage x)
    (htraceText : 0 ≤ Matrix.trace Gtext)
    (htraceImage : 0 ≤ Matrix.trace Gimage)
    (u : ι → ℝ) :
    0 ≤ qFormAny (combMetric Gtext Gimage) u := by
  unfold combMetric
  rw [qFormAny_matrix_smul]
  apply mul_nonneg (by norm_num)
  rw [qFormAny_add_matrix]
  exact add_nonneg (traceNormalize_psd Gtext htext htraceText u)
    (traceNormalize_psd Gimage himage htraceImage u)

end D10

end

end PredictabilityGatedSpotAlignmentMetric
