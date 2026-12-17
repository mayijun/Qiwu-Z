import Mathlib
import LeanMath.InfoTheory.MultimodalRidge
import LeanMath.InfoTheory.MultiViewCCA

/-!
# 带投影范数 Ridge 的 GCCA：正规方程、收缩矩阵消元与共同表示目标

对应 `math/dev.md` §2.2.208。样本矩阵 `X : ℝ^{n×d}`，共同表示
`G : ℝ^{n×k}`，投影 `W : ℝ^{d×k}`，`λ>0`。

目标：
```
Jλ(X,G,W) = ||XW-G||_F² + λ||W||_F².
```

复用 `MultimodalRidge` 的唯一解、正规方程和全局最优定理，新增：

1. `ridgeHat`：`Kλ = X (XᵀX+λI)⁻¹ Xᵀ`；
2. `ridgeFit_eq_hat_mul_G`：最优拟合 `XW* = KλG`；
3. `ridgeObjective_min_eq_norm_sub_hat`：
   `min_W Jλ = ||G||² - tr(GᵀKλG)`；
4. `ridgeGCCA_sum_min_eq_card_norm_sub_trace`：多视图求和后为
   `Mk - tr(Gᵀ(ΣKₐ)G)`（在 `GᵀG=1` 下）。

不证明：`Kλ` 的对称/半正定/`Kλ≺I` 的完整谱定理、前 k 特征向量的
Ky Fan 最优性、交替优化收敛、λ 的选择、样本外泛化或语义收益。
也不要把这里的 W 范数惩罚与“只在白化协方差上加 λI”混为一谈。
-/

namespace RidgeGCCA

open Matrix
open MultimodalRidge
open MultiViewCCA

variable {n d k : ℕ}

/-- 单个视图的 ridge GCCA 目标。 -/
noncomputable def objective (X : Matrix (Fin n) (Fin d) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) (lam : ℝ)
    (W : Matrix (Fin d) (Fin k) ℝ) : ℝ :=
  ridgeObjective X G lam W

/-- 最优投影 `W*=(XᵀX+λI)⁻¹XᵀG`。 -/
noncomputable def project (X : Matrix (Fin n) (Fin d) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) (lam : ℝ) :
    Matrix (Fin d) (Fin k) ℝ :=
  ridgeSolution X G lam

/-- Ridge 帽子/收缩矩阵 `Kλ`。 -/
noncomputable def ridgeHat (X : Matrix (Fin n) (Fin d) ℝ) (lam : ℝ) :
    Matrix (Fin n) (Fin n) ℝ :=
  X * (ridgeGram X lam)⁻¹ * Xᵀ

/-- `XW*=KλG`。 -/
theorem ridgeFit_eq_hat_mul_G (X : Matrix (Fin n) (Fin d) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) {lam : ℝ} (_hlam : 0 < lam) :
    X * project X G lam = ridgeHat X lam * G := by
  unfold project ridgeSolution ridgeHat ridgeRhs
  simp only [Matrix.mul_assoc]

/-- 正规方程的另一种形式：`Xᵀ(XW-G)+λW=0`。 -/
theorem ridge_normal_gradient (X : Matrix (Fin n) (Fin d) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) {lam : ℝ} (hlam : 0 < lam) :
    Xᵀ * (X * project X G lam - G) + lam • project X G lam = 0 := by
  have hn := ridgeSolution_normal X G hlam
  have hcross : Xᵀ * (X * project X G lam - G)
      = (Xᵀ * X) * project X G lam - Xᵀ * G := by
    rw [Matrix.mul_sub, ← Matrix.mul_assoc]
  have hg : (Xᵀ * X) * project X G lam
      + lam • project X G lam = Xᵀ * G := by
    have hg0 : Xᵀ * X * ridgeSolution X G lam
        + (lam • (1 : Matrix (Fin d) (Fin d) ℝ)) * ridgeSolution X G lam
        = Xᵀ * G := by
      simpa only [ridgeGram, ridgeRhs, Matrix.add_mul] using hn
    simpa only [project, Matrix.smul_mul, Matrix.one_mul] using hg0
  rw [hcross, ← hg]
  abel

/-- 在最优 W 处，交叉项满足 `tr(W*ᵀXᵀ(XW*-G))=-λ||W*||²`。 -/
theorem ridge_normal_trace (X : Matrix (Fin n) (Fin d) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) {lam : ℝ} (hlam : 0 < lam) :
    ((project X G lam)ᵀ * (Xᵀ * (X * project X G lam - G))).trace
      + lam * ((project X G lam)ᵀ * project X G lam).trace = 0 := by
  have hgrad := ridge_normal_gradient X G hlam
  have h := congrArg (fun M : Matrix (Fin d) (Fin k) ℝ =>
    ((project X G lam)ᵀ * M).trace) hgrad
  simp only [Matrix.mul_add, Matrix.mul_smul, Matrix.trace_add,
    Matrix.trace_smul, smul_eq_mul, Matrix.mul_zero, Matrix.trace_zero] at h
  simpa using h

/-- 在最优 W 处，目标等于 `||G||²-||XW*||²-λ||W*||²`。 -/
theorem ridgeObjective_min_expand (X : Matrix (Fin n) (Fin d) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) {lam : ℝ} (hlam : 0 < lam) :
    objective X G lam (project X G lam)
      = frobSq G - frobSq (X * project X G lam)
        - lam * ((project X G lam)ᵀ * project X G lam).trace := by
  let W₀ := project X G lam
  change objective X G lam W₀ = frobSq G - frobSq (X * W₀)
    - lam * (W₀ᵀ * W₀).trace
  have hnormal : ridgeGram X lam * W₀ = ridgeRhs X G :=
    ridgeSolution_normal X G hlam
  have hexpand := ridgeObjective_expand_about X G lam W₀ W₀
  -- 用全局最优展开的等价形式：比较 `W=0` 与完成平方。
  have hzero := ridgeObjective_expand_about X G lam W₀ 0
  have hgrad : Xᵀ * (X * W₀ - G) + lam • W₀ = 0 :=
    ridge_normal_gradient X G hlam
  have hlinear : 2 * ((0 - W₀)ᵀ *
      (Xᵀ * (X * W₀ - G) + lam • W₀)).trace = 0 := by
    rw [hgrad, Matrix.mul_zero, Matrix.trace_zero, mul_zero]
  rw [hlinear] at hzero
  change ridgeObjective X G lam 0 = _ at hzero
  -- `ridgeObjective` 在零点就是 `||G||²`。
  have hobj0 : ridgeObjective X G lam 0 = frobSq G := by
    unfold ridgeObjective frobSq
    simp
  have hD0 : (0 - W₀)ᵀ * (0 - W₀) = W₀ᵀ * W₀ := by simp
  have hXD0 : X * (0 - W₀) = -(X * W₀) := by simp
  have hfitSq : ((-(X * W₀))ᵀ * -(X * W₀)).trace
      = frobSq (X * W₀) := by
    simp [frobSq]
  rw [hobj0, hD0, hXD0, hfitSq] at hzero
  change frobSq G = objective X G lam W₀
    + (frobSq (X * W₀) + lam * (W₀ᵀ * W₀).trace) + 0 at hzero
  linarith

/-- `tr(GᵀKλG)=||XW*||²+λ||W*||²`。 -/
theorem ridgeHat_trace_eq_fit_plus_penalty
    (X : Matrix (Fin n) (Fin d) ℝ) (G : Matrix (Fin n) (Fin k) ℝ)
    {lam : ℝ} (hlam : 0 < lam) :
    (Gᵀ * ridgeHat X lam * G).trace
      = frobSq (X * project X G lam)
        + lam * ((project X G lam)ᵀ * project X G lam).trace := by
  let W := project X G lam
  have hfit := ridgeFit_eq_hat_mul_G X G hlam
  have hunit := ridgeGram_det_isUnit X hlam
  -- G = XW + λ(XᵀX+λI)⁻¹? 用正规方程的对偶恒等式更直接：
  -- KλG = XW，且 GᵀXW = ||XW||² + λ||W||²（由 Xᵀ(G-XW)=λW）。
  have hnormal : Xᵀ * (G - X * W) = lam • W := by
    have hg := ridge_normal_gradient X G hlam
    -- hg : Xᵀ(XW-G)+λW=0
    have hneg : Xᵀ * (G - X * W) = -(Xᵀ * (X * W - G)) := by
      rw [Matrix.mul_sub, Matrix.mul_sub]
      abel
    rw [hneg]
    have hg' : Xᵀ * (X * W - G) = -(lam • W) := by
      exact eq_neg_of_add_eq_zero_left hg
    rw [hg']
    simp
  have htrace : (Gᵀ * (X * W)).trace
      = frobSq (X * W) + lam * (Wᵀ * W).trace := by
    have hcx : (Gᵀ * (X * W)).trace = (Wᵀ * (Xᵀ * G)).trace := by
      have hsplit : Gᵀ * (X * W) = (Gᵀ * X) * W := by
        rw [Matrix.mul_assoc]
      rw [hsplit]
      rw [← Matrix.trace_transpose (Gᵀ * X * W)]
      simp only [Matrix.transpose_mul, Matrix.transpose_transpose]
    have hxw : frobSq (X * W)
        = (Wᵀ * (Xᵀ * (X * W))).trace := by
      unfold frobSq
      rw [Matrix.transpose_mul]
      simp only [Matrix.mul_assoc]
    rw [hcx, hxw]
    have hsplit : (Wᵀ * (Xᵀ * G)).trace
        = (Wᵀ * (Xᵀ * (X * W))).trace
          + (Wᵀ * (Xᵀ * (G - X * W))).trace := by
      have hG : Xᵀ * G = Xᵀ * (X * W) + Xᵀ * (G - X * W) := by
        rw [← Matrix.mul_add]
        congr 1
        abel
      rw [hG, Matrix.mul_add, Matrix.trace_add]
    rw [hsplit, hnormal]
    simp only [Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul]
  calc
    (Gᵀ * ridgeHat X lam * G).trace
        = (Gᵀ * (X * W)).trace := by
          rw [show Gᵀ * ridgeHat X lam * G = Gᵀ * (ridgeHat X lam * G)
            from Matrix.mul_assoc _ _ _,
            show ridgeHat X lam * G = X * W from hfit.symm]
    _ = frobSq (X * W) + lam * (Wᵀ * W).trace := htrace

/-- `project` 是全局唯一 ridge 最小二乘解；任意 `W` 的目标都不小于它。 -/
theorem project_global_min (X : Matrix (Fin n) (Fin d) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) {lam : ℝ} (hlam : 0 < lam)
    (W : Matrix (Fin d) (Fin k) ℝ) :
    objective X G lam (project X G lam) ≤ objective X G lam W := by
  exact ridgeObjective_min_of_normal X G hlam (project X G lam)
    (ridgeSolution_normal X G hlam) W

/-- Ridge GCCA 单视图消元：`min_W Jλ=||G||²-tr(GᵀKλG)`。 -/
theorem ridgeObjective_min_eq_norm_sub_hat
    (X : Matrix (Fin n) (Fin d) ℝ) (G : Matrix (Fin n) (Fin k) ℝ)
    {lam : ℝ} (hlam : 0 < lam) :
    objective X G lam (project X G lam)
      = frobSq G - (Gᵀ * ridgeHat X lam * G).trace := by
  rw [ridgeObjective_min_expand X G hlam,
    ridgeHat_trace_eq_fit_plus_penalty X G hlam]
  ring

variable {μ : Type*} [Fintype μ]

/-- 多视图 ridge GCCA 总目标。 -/
noncomputable def totalObjective (d : μ → ℕ)
    (X : ∀ a, Matrix (Fin n) (Fin (d a)) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) (lam : μ → ℝ)
    (W : ∀ a, Matrix (Fin (d a)) (Fin k) ℝ) : ℝ :=
  ∑ a, objective (X a) G (lam a) (W a)

/-- 各视图分别取 ridge 最优解后的总目标。 -/
noncomputable def totalProject (d : μ → ℕ)
    (X : ∀ a, Matrix (Fin n) (Fin (d a)) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) (lam : μ → ℝ) :
    ∀ a, Matrix (Fin (d a)) (Fin k) ℝ :=
  fun a => project (X a) G (lam a)

/-- 多视图消元：`Σ min = M||G||²-tr(Gᵀ(ΣKₐ)G)`。 -/
theorem totalObjective_min_eq_card_norm_sub_sum_hat
    (d : μ → ℕ) (X : ∀ a, Matrix (Fin n) (Fin (d a)) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) (lam : μ → ℝ)
    (hlam : ∀ a, 0 < lam a) :
    totalObjective d X G lam (totalProject d X G lam)
      = (Fintype.card μ : ℝ) * frobSq G
        - (Gᵀ * ∑ a, ridgeHat (X a) (lam a) * G).trace := by
  unfold totalObjective
  calc
    ∑ a, objective (X a) G (lam a) (totalProject d X G lam a)
        = ∑ a, (frobSq G - (Gᵀ * ridgeHat (X a) (lam a) * G).trace) := by
      apply Finset.sum_congr rfl
      intro a _
      exact ridgeObjective_min_eq_norm_sub_hat (X a) G (hlam a)
    _ = (∑ _a : μ, frobSq G)
        - ∑ a, (Gᵀ * ridgeHat (X a) (lam a) * G).trace := by
      rw [Finset.sum_sub_distrib]
    _ = (Fintype.card μ : ℝ) * frobSq G
        - (Gᵀ * ∑ a, ridgeHat (X a) (lam a) * G).trace := by
      simp only [Finset.sum_const, Finset.card_univ, Matrix.mul_sum,
        Matrix.trace_sum, nsmul_eq_mul]
      congr 1
      apply Finset.sum_congr rfl
      intro a _
      rw [Matrix.mul_assoc]

/-- 在 `GᵀG=1` 下，`frobSq G=k`，总目标常数项为 `Mk`。 -/
theorem totalObjective_min_eq_card_k_sub_trace
    (d : μ → ℕ) (X : ∀ a, Matrix (Fin n) (Fin (d a)) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) (lam : μ → ℝ)
    (hlam : ∀ a, 0 < lam a) (hG : Gᵀ * G = 1) :
    totalObjective d X G lam (totalProject d X G lam)
      = (Fintype.card μ : ℝ) * k
        - (Gᵀ * ∑ a, ridgeHat (X a) (lam a) * G).trace := by
  rw [totalObjective_min_eq_card_norm_sub_sum_hat d X G lam hlam,
    frobSq_of_orthonormal_columns G hG]

end RidgeGCCA
