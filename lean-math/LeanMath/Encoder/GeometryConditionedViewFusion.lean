import LeanMath.Encoder.GeometryAgnosticViewAlignment

/-!
# 几何条件跨视角交互与共享 Z 预测器：GGA Phase 0 代数核心

对应 `math/dev.md#sec-2.2.300` 与 `docs/z-trajectory-robotics.md` §7。
本文件在 §2.2.299 的几何无关 good-view 对齐之上，形式化机器人多相机接入的
Phase 0 代数命题：

1. `relativeTime_shift_invariant`：全局时钟平移不改变相对时间差。
2. `relativeRotation_frame_invariant` / `relativeTranslation_frame_invariant`：
   世界坐标系做刚体变换 `(A,b)`（`AᵀA=1`）时，相机相对旋转与相机系下相对
   平移不变；几何特征不必依赖世界绝对坐标或离散相机 ID。
3. `viewAggregate_perm`：共享权重、按相对几何加权的视角聚合对视角置换等变，
   不依赖相机编号/数量；支持变长观测集合。
4. `linearPredictor_identity_unique` / `linearPredictor_minimizer_unique`：
   白化 frame 下，同世界状态跨视角的共享 Z 嵌入相同时，线性预测器的最小二乘
   唯一极小元是恒等映射；不能靠相对位姿在共享 Z 上“学额外几何”。
5. `linearPredictor_orbit_exact` / `linearPredictor_orbit_unique`：若两通道
   Z 仅差规范旋转 `Q1,Q2`，则同状态预测的精确线性解唯一为 `Q2 Q1ᵀ`，
   与几何、时间、样本无关。

边界：只证有限维实代数与集合置换等变；不证学习到的非线性 predictor 泛化、
连续几何场、跨视角融合网络收敛、异步/延迟处理、视差提取能力、decoder 渲染、
谱隙唯一极小元或训练收益；共享 Z 上要求同状态精确一致，噪声/遮挡/无重叠
视野归约到 §2.2.299 的 kernel mismatch 边界。
-/

namespace GeometryConditionedViewFusion

open Matrix
open GeometryAgnosticViewAlignment

/-- 全局时钟平移不改变相对时间差（异步/绝对时钟原点无关）。 -/
lemma relativeTime_shift_invariant (ti tj τ : ℝ) :
    (ti + τ) - (tj + τ) = ti - tj := by
  ring

/-- 世界坐标系刚体变换下，两相机相对旋转 `Rᵢᵀ Rⱼ` 不变。 -/
lemma relativeRotation_frame_invariant
    (A Ri Rj : Matrix (Fin 3) (Fin 3) ℝ) (hA : Aᵀ * A = 1) :
    (A * Ri)ᵀ * (A * Rj) = Riᵀ * Rj := by
  rw [Matrix.transpose_mul]
  calc Riᵀ * Aᵀ * (A * Rj) = Riᵀ * (Aᵀ * (A * Rj)) := by rw [Matrix.mul_assoc]
    _ = Riᵀ * ((Aᵀ * A) * Rj) := by rw [← Matrix.mul_assoc Aᵀ A Rj]
    _ = Riᵀ * (1 * Rj) := by rw [hA]
    _ = Riᵀ * Rj := by rw [Matrix.one_mul]

/-- 世界坐标系刚体变换 `t ↦ A t + b` 下，相机 i 系表达的相对平移不变。 -/
lemma relativeTranslation_frame_invariant
    (A Ri : Matrix (Fin 3) (Fin 3) ℝ) (ti tj b : Fin 3 → ℝ)
    (hA : Aᵀ * A = 1) :
    (A * Ri)ᵀ *ᵥ ((A *ᵥ tj + b) - (A *ᵥ ti + b))
      = Riᵀ *ᵥ (tj - ti) := by
  have hcancel : (A *ᵥ tj + b) - (A *ᵥ ti + b) = A *ᵥ (tj - ti) := by
    rw [Matrix.mulVec_sub A tj ti]
    ext r
    simp [Pi.add_apply, Pi.sub_apply]
  have hmat : (A * Ri)ᵀ * A = Riᵀ := by
    rw [Matrix.transpose_mul]
    calc Riᵀ * Aᵀ * A = Riᵀ * (Aᵀ * A) := by rw [Matrix.mul_assoc]
      _ = Riᵀ * 1 := by rw [hA]
      _ = Riᵀ := by rw [Matrix.mul_one]
  rw [hcancel]
  rw [Matrix.mulVec_mulVec (tj - ti) (A * Ri)ᵀ A, hmat]

/-- 共享权重、按相对几何加权的视角聚合（变长集合）。 -/
def viewAggregate {ι : Type*} [Fintype ι] {k : ℕ}
    (w : ι → ι → ℝ) (z : ι → Fin k → ℝ) (i : ι) : Fin k → ℝ :=
  fun r => ∑ j, w i j * z j r

/-- 视角置换等变：重标号相机/观测不改变共享权重聚合的语义。 -/
lemma viewAggregate_perm {ι : Type*} [Fintype ι] {k : ℕ}
    (σ : ι ≃ ι) (w : ι → ι → ℝ) (z : ι → Fin k → ℝ) (i : ι) :
    viewAggregate (fun a b => w (σ.symm a) (σ.symm b))
      (fun a => z (σ.symm a)) (σ i) = viewAggregate w z i := by
  funext r
  unfold viewAggregate
  simp only [Equiv.symm_apply_apply]
  exact Equiv.sum_comp σ.symm (fun j => w i j * z j r)

/-- 共享 Z 上线性预测器的配对平方残差。 -/
def linearPredictorLoss {W : Type*} [Fintype W] {k : ℕ}
    (H : Matrix W (Fin k) ℝ) (A : Matrix (Fin k) (Fin k) ℝ) : ℝ :=
  ∑ z, ∑ r, ((A *ᵥ (H z)) r - H z r) ^ 2

lemma linearPredictorLoss_nonneg {W : Type*} [Fintype W] {k : ℕ}
    (H : Matrix W (Fin k) ℝ) (A : Matrix (Fin k) (Fin k) ℝ) :
    0 ≤ linearPredictorLoss H A := by
  unfold linearPredictorLoss
  exact Finset.sum_nonneg
    (fun z _ => Finset.sum_nonneg (fun r _ => sq_nonneg _))

lemma linearPredictorLoss_identity {W : Type*} [Fintype W] {k : ℕ}
    (H : Matrix W (Fin k) ℝ) :
    linearPredictorLoss H 1 = 0 := by
  unfold linearPredictorLoss
  apply Finset.sum_eq_zero
  intro z _
  apply Finset.sum_eq_zero
  intro r _
  simp [Matrix.one_mulVec]

lemma linearPredictorLoss_eq_zero_iff {W : Type*} [Fintype W] {k : ℕ}
    (H : Matrix W (Fin k) ℝ) (A : Matrix (Fin k) (Fin k) ℝ) :
    linearPredictorLoss H A = 0 ↔ ∀ z, A *ᵥ (H z) = H z := by
  constructor
  · intro h z
    unfold linearPredictorLoss at h
    have hz_nonneg : ∀ z ∈ (Finset.univ : Finset W),
        0 ≤ ∑ r, ((A *ᵥ (H z)) r - H z r) ^ 2 := by
      intro z _
      exact Finset.sum_nonneg (fun r _ => sq_nonneg _)
    have hz : ∑ r, ((A *ᵥ (H z)) r - H z r) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg hz_nonneg).mp h z (Finset.mem_univ z)
    have hr_nonneg : ∀ r ∈ (Finset.univ : Finset (Fin k)),
        0 ≤ ((A *ᵥ (H z)) r - H z r) ^ 2 := by
      intro r _
      exact sq_nonneg _
    funext r
    have hr : ((A *ᵥ (H z)) r - H z r) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg hr_nonneg).mp hz r (Finset.mem_univ r)
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp hr)
  · intro h
    unfold linearPredictorLoss
    apply Finset.sum_eq_zero
    intro z _
    apply Finset.sum_eq_zero
    intro r _
    rw [h z]
    ring

/-- 白化 frame 下，若线性映射在所有世界嵌入上等于恒等，则映射就是恒等矩阵。 -/
lemma matrix_eq_one_of_mulVec_eq {W : Type*} [Fintype W] {k : ℕ}
    (H : Matrix W (Fin k) ℝ) (hH : Hᵀ * H = 1)
    (A : Matrix (Fin k) (Fin k) ℝ)
    (hAgree : ∀ z, A *ᵥ (H z) = H z) :
    A = 1 := by
  have hmat : A * Hᵀ = Hᵀ := by
    ext r z
    calc (A * Hᵀ) r z = (A *ᵥ (H z)) r := by
          simp [Matrix.mul_apply, Matrix.mulVec, dotProduct]
      _ = H z r := by rw [hAgree z]
  calc A = A * 1 := by rw [Matrix.mul_one]
    _ = A * (Hᵀ * H) := by rw [hH]
    _ = (A * Hᵀ) * H := by rw [Matrix.mul_assoc]
    _ = Hᵀ * H := by rw [hmat]
    _ = 1 := hH

/-- 白化 frame 下，零残差线性预测器唯一是恒等；即共享 Z 上同状态跨视角
    预测不携带可学习的几何自由度。 -/
theorem linearPredictor_identity_unique {W : Type*} [Fintype W] {k : ℕ}
    (H : Matrix W (Fin k) ℝ) (hH : Hᵀ * H = 1)
    (A : Matrix (Fin k) (Fin k) ℝ)
    (hzero : linearPredictorLoss H A = 0) :
    A = 1 := by
  exact matrix_eq_one_of_mulVec_eq H hH A
    ((linearPredictorLoss_eq_zero_iff H A).mp hzero)

/-- 线性预测器最小二乘唯一极小元：`I` 达零残差且损失非负，故任意极小元就是 `I`。 -/
theorem linearPredictor_minimizer_unique {W : Type*} [Fintype W] {k : ℕ}
    (H : Matrix W (Fin k) ℝ) (hH : Hᵀ * H = 1)
    (A : Matrix (Fin k) (Fin k) ℝ)
    (hmin : ∀ B, linearPredictorLoss H A ≤ linearPredictorLoss H B) :
    A = 1 := by
  have hle : linearPredictorLoss H A ≤ 0 := by
    simpa [linearPredictorLoss_identity] using hmin 1
  have hzero : linearPredictorLoss H A = 0 :=
    le_antisymm hle (linearPredictorLoss_nonneg H A)
  exact linearPredictor_identity_unique H hH A hzero

/-- 两通道仅差规范旋转 `Q1,Q2` 时，`Q2 Q1ᵀ` 精确实现同状态跨视角预测。 -/
theorem linearPredictor_orbit_exact {W : Type*} [Fintype W] {k : ℕ}
    (H : Matrix W (Fin k) ℝ)
    (Q1 Q2 : Matrix (Fin k) (Fin k) ℝ) (hQ1 : IsOrth Q1) :
    ∀ z, (Q2 * Q1ᵀ) *ᵥ (Q1 *ᵥ (H z)) = Q2 *ᵥ (H z) := by
  intro z
  rw [Matrix.mulVec_mulVec (H z) (Q2 * Q1ᵀ) Q1]
  have hmat : (Q2 * Q1ᵀ) * Q1 = Q2 := by
    rw [Matrix.mul_assoc, hQ1.1, Matrix.mul_one]
  rw [hmat]

/-- 规范旋转情形下精确预测器唯一为 `Q2 Q1ᵀ`，同样与几何/时间/样本无关。 -/
theorem linearPredictor_orbit_unique {W : Type*} [Fintype W] {k : ℕ}
    (H : Matrix W (Fin k) ℝ) (hH : Hᵀ * H = 1)
    (Q1 Q2 : Matrix (Fin k) (Fin k) ℝ) (hQ1 : IsOrth Q1)
    (A : Matrix (Fin k) (Fin k) ℝ)
    (hA : ∀ z, A *ᵥ (Q1 *ᵥ (H z)) = Q2 *ᵥ (H z)) :
    A = Q2 * Q1ᵀ := by
  have hB : (A * Q1 - Q2) * Hᵀ = 0 := by
    ext r z
    have hrow : ((A * Q1 - Q2) *ᵥ (H z)) r = 0 := by
      have h1 : (A * Q1) *ᵥ (H z) = Q2 *ᵥ (H z) := by
        calc (A * Q1) *ᵥ (H z) = A *ᵥ (Q1 *ᵥ (H z)) :=
              (Matrix.mulVec_mulVec (H z) A Q1).symm
          _ = Q2 *ᵥ (H z) := hA z
      have h2 : (A * Q1 - Q2) *ᵥ (H z) = 0 := by
        rw [Matrix.sub_mulVec, h1, sub_self]
      exact congrFun h2 r
    calc ((A * Q1 - Q2) * Hᵀ) r z = ((A * Q1 - Q2) *ᵥ (H z)) r := by
          simp [Matrix.mul_apply, Matrix.mulVec, dotProduct]
      _ = 0 := hrow
  have hBzero : A * Q1 - Q2 = 0 := by
    calc A * Q1 - Q2 = (A * Q1 - Q2) * 1 := by rw [Matrix.mul_one]
      _ = (A * Q1 - Q2) * (Hᵀ * H) := by rw [hH]
      _ = ((A * Q1 - Q2) * Hᵀ) * H := by rw [Matrix.mul_assoc]
      _ = (0 : Matrix (Fin k) W ℝ) * H := by rw [hB]
      _ = 0 := by rw [Matrix.zero_mul]
  have hAQ : A * Q1 = Q2 := sub_eq_zero.mp hBzero
  calc A = A * 1 := by rw [Matrix.mul_one]
    _ = A * (Q1 * Q1ᵀ) := by rw [hQ1.2]
    _ = (A * Q1) * Q1ᵀ := by rw [Matrix.mul_assoc]
    _ = Q2 * Q1ᵀ := by rw [hAQ]

end GeometryConditionedViewFusion
