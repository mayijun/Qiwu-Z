import Mathlib
import LeanMath.Encoder.CrossCovarianceFrame
import LeanMath.InfoTheory.MultiViewCCA

/-!
# 时间分量进入 CCA 的代数边界（DEV §2.2.206）

样本约定：`n` 个配对实例，原特征 `X : ℝ^{n×d}`，每个样本有一个标量时间
`t : Fin n → ℝ`。时间列放在增广矩阵的第 0 列，原特征依次放在 `Fin.succ`。

证明：

1. `augmentTime_cross_time_time/feature_time/time_feature/feature_feature`
   给出增广交叉协方差的四个块；
2. `centerRows_const_time`：常数时间列中心化后为零；
3. `timeDot_residualTime`：最小二乘时间残差与时间列正交；
   `residualTime_eq_of_time_orthogonal`：本来与时间正交的特征不变；
4. `time_pairing_witness`：同一时间向量的点积为 4，而错位配对可为 0；
5. `threeViewSumcor_adds_time`：时间作为独立视图时，原两视图得分不变，
   SUMCOR 只增加时间自项和时间—原视图交叉项。

不证明：典型相关排序或 top-k 谱一定单调、时间滞后估计正确、时间方向有语义、
时间序列独立性、非线性时间编码、在线协方差估计或检索/控制收益。
-/

namespace TimeCCA

open Matrix
open CrossCovarianceFrame
open MultiViewCCA

variable {n d e : ℕ}

/-- 未归一化交叉协方差（除以 `n` 或 `n-1` 只会整体缩放）。 -/
noncomputable def crossCov (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin e) ℝ) : Matrix (Fin d) (Fin e) ℝ :=
  Xᵀ * Y

/-- 第 0 列为时间，其余列为原特征。 -/
def augmentTime (X : Matrix (Fin n) (Fin d) ℝ) (t : Fin n → ℝ) :
    Matrix (Fin n) (Fin (d + 1)) ℝ :=
  fun i j => Fin.cases (t i) (fun a => X i a) j

@[simp] theorem augmentTime_zero (X : Matrix (Fin n) (Fin d) ℝ)
    (t : Fin n → ℝ) (i : Fin n) : augmentTime X t i 0 = t i := rfl

@[simp] theorem augmentTime_succ (X : Matrix (Fin n) (Fin d) ℝ)
    (t : Fin n → ℝ) (i : Fin n) (a : Fin d) :
    augmentTime X t i a.succ = X i a := rfl

/-- 原投影保持不变、新增时间行取 0 的填充投影。 -/
def padTimeProjection (W : Matrix (Fin d) (Fin k) ℝ) :
    Matrix (Fin (d + 1)) (Fin k) ℝ :=
  fun a j => Fin.cases 0 (fun b => W b j) a

@[simp] theorem padTimeProjection_zero (W : Matrix (Fin d) (Fin k) ℝ)
    (j : Fin k) : padTimeProjection W 0 j = 0 := rfl

@[simp] theorem padTimeProjection_succ (W : Matrix (Fin d) (Fin k) ℝ)
    (a : Fin d) (j : Fin k) : padTimeProjection W a.succ j = W a j := rfl

/-- 旧投影在时间行填 0 后，增广特征的得分逐位不变。 -/
theorem augmentTime_mul_padTimeProjection
    (X : Matrix (Fin n) (Fin d) ℝ) (t : Fin n → ℝ)
    (W : Matrix (Fin d) (Fin k) ℝ) :
    augmentTime X t * padTimeProjection W = X * W := by
  ext i j
  simp only [Matrix.mul_apply]
  rw [Fin.sum_univ_succ]
  simp

/-- 旧白化约束在时间行填零后仍保持：增广得分与原得分相同。 -/
theorem padTimeProjection_gram
    (X : Matrix (Fin n) (Fin d) ℝ) (t : Fin n → ℝ)
    (W : Matrix (Fin d) (Fin k) ℝ) :
    (augmentTime X t * padTimeProjection W)ᵀ *
        (augmentTime X t * padTimeProjection W)
      = (X * W)ᵀ * (X * W) := by
  rw [augmentTime_mul_padTimeProjection]

/-- 旧交叉目标在增广后仍可实现：时间行填零不改变两侧得分。 -/
theorem padTimeProjection_pairScore
    (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    (t s : Fin n → ℝ) (Wx : Matrix (Fin d) (Fin k) ℝ)
    (Wy : Matrix (Fin e) (Fin k) ℝ) :
    pairScore (augmentTime X t * padTimeProjection Wx)
        (augmentTime Y s * padTimeProjection Wy)
      = pairScore (X * Wx) (Y * Wy) := by
  unfold pairScore
  rw [augmentTime_mul_padTimeProjection, augmentTime_mul_padTimeProjection]

/-- 增广交叉协方差的时间—时间块。 -/
theorem augmentTime_cross_time_time
    (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    (t s : Fin n → ℝ) :
    crossCov (augmentTime X t) (augmentTime Y s) 0 0
      = ∑ i, t i * s i := by
  simp [crossCov, Matrix.mul_apply]

/-- 增广交叉协方差的原特征—原特征块保持原样。 -/
theorem augmentTime_cross_feature_feature
    (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    (t s : Fin n → ℝ) (a : Fin d) (b : Fin e) :
    crossCov (augmentTime X t) (augmentTime Y s) a.succ b.succ
      = crossCov X Y a b := by
  simp [crossCov, Matrix.mul_apply]

/-- 时间—原文本/另一视图特征的新增交叉块。 -/
theorem augmentTime_cross_time_feature
    (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    (t s : Fin n → ℝ) (b : Fin e) :
    crossCov (augmentTime X t) (augmentTime Y s) 0 b.succ
      = ∑ i, t i * Y i b := by
  simp [crossCov, Matrix.mul_apply]

/-- 原图像/视图特征—另一时间列的新增交叉块。 -/
theorem augmentTime_cross_feature_time
    (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    (t s : Fin n → ℝ) (a : Fin d) :
    crossCov (augmentTime X t) (augmentTime Y s) a.succ 0
      = ∑ i, X i a * s i := by
  simp [crossCov, Matrix.mul_apply]

/-- 常数时间列在样本均值中心化后精确为零。 -/
theorem centerRows_const_time (hn : 0 < n) (c : ℝ) :
    centerRows (fun (_i : Fin n) (_j : Fin 1) => c) = 0 := by
  exact centerRows_of_const hn (fun _ : Fin 1 => c)

/-- 标量时间的平方和。 -/
noncomputable def timeNormSq (t : Fin n → ℝ) : ℝ :=
  ∑ i, t i ^ 2

/-- 时间列与第 `a` 个特征的点积。 -/
noncomputable def timeDotFeature (t : Fin n → ℝ)
    (X : Matrix (Fin n) (Fin d) ℝ) (a : Fin d) : ℝ :=
  ∑ i, t i * X i a

/-- 每个特征对单时间列的最小二乘系数（无截距；通常先各自中心化）。 -/
noncomputable def timeCoef (t : Fin n → ℝ)
    (X : Matrix (Fin n) (Fin d) ℝ) (a : Fin d) : ℝ :=
  timeDotFeature t X a / timeNormSq t

/-- 减去样本在时间列上的一维线性拟合。 -/
noncomputable def residualTime (t : Fin n → ℝ)
    (X : Matrix (Fin n) (Fin d) ℝ) : Matrix (Fin n) (Fin d) ℝ :=
  fun i a => X i a - t i * timeCoef t X a

/-- 正规方程：时间残差与时间列正交；要求 `timeNormSq t ≠ 0`。 -/
theorem timeDot_residualTime (t : Fin n → ℝ)
    (X : Matrix (Fin n) (Fin d) ℝ) (ht : timeNormSq t ≠ 0) (a : Fin d) :
    ∑ i, t i * residualTime t X i a = 0 := by
  have hmul : ∀ i, t i * residualTime t X i a
      = t i * X i a - t i * (t i * timeCoef t X a) := by
    intro i
    simp only [residualTime]
    ring
  calc
    ∑ i, t i * residualTime t X i a
        = ∑ i, (t i * X i a - t i * (t i * timeCoef t X a)) := by
          apply Finset.sum_congr rfl
          intro i _
          exact hmul i
    _ = (∑ i, t i * X i a)
        - ∑ i, t i * (t i * timeCoef t X a) := by
          rw [Finset.sum_sub_distrib]
    _ = (∑ i, t i * X i a) - timeNormSq t * timeCoef t X a := by
          have hsum : ∑ i, t i * (t i * timeCoef t X a)
              = (∑ i, t i ^ 2) * timeCoef t X a := by
            rw [Finset.sum_mul]
            apply Finset.sum_congr rfl
            intro i _
            ring
          rw [hsum]
          rfl
    _ = 0 := by
          unfold timeCoef timeDotFeature
          field_simp [ht]
          ring

/-- 同一标量时间同时从两侧回归后，未缩放交叉协方差只减去一个秩一项
`(Xᵀt)(tᵀY)/(tᵀt)`。这不是完整白化 CCA 的谱不变定理。 -/
theorem residualTime_cross_eq (t : Fin n → ℝ)
    (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    (ht : timeNormSq t ≠ 0) (a : Fin d) (b : Fin e) :
    crossCov (residualTime t X) (residualTime t Y) a b =
      crossCov X Y a b -
        timeDotFeature t X a * timeDotFeature t Y b / timeNormSq t := by
  let α := timeCoef t X a
  let β := timeCoef t Y b
  let q := timeNormSq t
  have hq : q ≠ 0 := ht
  have hA : timeDotFeature t X a = q * α := by
    dsimp [α, timeCoef, q]
    field_simp [hq]
  have hB : timeDotFeature t Y b = q * β := by
    dsimp [β, timeCoef, q]
    field_simp [hq]
  have hsum : ∑ i, (X i a - t i * α) * (Y i b - t i * β)
      = (∑ i, X i a * Y i b)
        - β * (∑ i, X i a * t i)
        - α * (∑ i, t i * Y i b)
        + α * β * q := by
    have h1 : ∑ i, (X i a - t i * α) * (Y i b - t i * β)
        = ∑ i, (X i a * Y i b - X i a * (t i * β)
            - (t i * α) * Y i b + (t i * α) * (t i * β)) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [h1]
    simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]
    have h2 : ∑ i, X i a * (t i * β) = β * ∑ i, X i a * t i := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring
    have h3 : ∑ i, (t i * α) * Y i b = α * ∑ i, t i * Y i b := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring
    have h4 : ∑ i, (t i * α) * (t i * β) = α * β * q := by
      calc
        ∑ i, (t i * α) * (t i * β)
            = (∑ i, t i ^ 2) * (α * β) := by
          rw [Finset.sum_mul]
          apply Finset.sum_congr rfl
          intro i _
          ring
        _ = α * β * q := by
          dsimp [q, timeNormSq]
          ring
    rw [h2, h3, h4]
  change ∑ i, residualTime t X i a * residualTime t Y i b = _
  have hres : ∀ i, residualTime t X i a = X i a - t i * α := fun _ => rfl
  have hresY : ∀ i, residualTime t Y i b = Y i b - t i * β := fun _ => rfl
  simp only [hres, hresY]
  rw [hsum]
  have hXt : ∑ i, X i a * t i = timeDotFeature t X a := by
    unfold timeDotFeature
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hYt : ∑ i, t i * Y i b = timeDotFeature t Y b := rfl
  rw [hXt, hYt, hA, hB]
  unfold crossCov
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  dsimp [q]
  field_simp [hq]
  ring

/-- 若特征本来就与时间正交，则时间回归不改变该特征。 -/
theorem residualTime_eq_of_time_orthogonal (t : Fin n → ℝ)
    (X : Matrix (Fin n) (Fin d) ℝ)
    (h : ∀ a, timeDotFeature t X a = 0) : residualTime t X = X := by
  ext i a
  have hc : timeCoef t X a = 0 := by
    unfold timeCoef
    rw [h a]
    simp
  unfold residualTime
  rw [hc]
  ring

/-- 两样本中心化时间 `(-1,1)` 的平方和为 2。 -/
theorem centered_time_norm_witness :
    timeNormSq (n := 2) ![-1, 1] = 2 := by
  norm_num [timeNormSq, Fin.sum_univ_two]

/-- 同一时间配对与错位时间配对的显式四维 witness。 -/
def timeA4 : Fin 4 → ℝ := ![-1, -1, 1, 1]
def timeB4 : Fin 4 → ℝ := ![-1, 1, -1, 1]

theorem time_pairing_witness :
    (∑ i, timeA4 i * timeA4 i = 4) ∧
    (∑ i, timeA4 i * timeB4 i = 0) := by
  constructor <;> norm_num [timeA4, timeB4, Fin.sum_univ_four]

/-- 四个样本上的内容特征：与 `timeA4` 正交，但自身有非零交叉协方差。 -/
def contentI4 : Fin 4 → ℝ := ![-1, 1, 1, -1]
def contentT4 : Fin 4 → ℝ := ![-1, -1, 1, 1]

/-- 内容本身与时间正交。 -/
theorem content_time_orthogonal_witness :
    (∑ i, timeA4 i * contentI4 i = 0) ∧
    (∑ i, timeB4 i * contentT4 i = 0) := by
  constructor <;> norm_num [timeA4, timeB4, contentI4, contentT4,
    Fin.sum_univ_four]

/-- 原内容交叉协方差为 0。 -/
theorem content_cross_zero_witness :
    ∑ i, contentI4 i * contentT4 i = 0 := by
  norm_num [contentI4, contentT4, Fin.sum_univ_four]

/-- 同一 `timeA4` 同时加入两侧后，时间—时间交叉为 4。 -/
theorem shared_time_adds_cross_witness :
    ∑ i, timeA4 i * timeA4 i = 4 := by
  norm_num [timeA4, Fin.sum_univ_four]

/-- 时间作为独立第三视图时，SUMCOR 只增加时间项；原 `U,V` 不变。 -/
theorem threeViewSumcor_adds_time
    (U V T : Matrix (Fin n) (Fin k) ℝ) :
    frobSq (U + V + T) = frobSq (U + V) + frobSq T
      + 2 * pairScore T (U + V) := by
  have h := frobSq_add (U + V) T
  -- `frobSq_add` 的交叉项是 `tr(Tᵀ(U+V))`。
  simpa [pairScore] using h

end TimeCCA
