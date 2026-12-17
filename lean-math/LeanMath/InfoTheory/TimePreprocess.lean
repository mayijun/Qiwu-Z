import Mathlib
import LeanMath.InfoTheory.TimeCCA
import LeanMath.InfoTheory.TimeWeightedRidge

/-!
# 时间轴预处理的可证代数：仿射校正、加权去时间与单时间投影

对应 DEV §2.2.206 的预处理补证与 §2.2.208 的 ridge 对照。这里只证明预处理的线性代数，不估计时钟漂移，
也不证明未知滞后、episode 对齐或去时间后的语义收益。

1. `affineClock_correct`：`τ=a+b*t̃` 在 `b≠0` 时可精确逆变换；
2. `weightedResidual_normal`：任意时间基 `T`、样本权重 `R`、最小二乘
   系数 `B` 满足正规方程时，`TᵀR(X-TB)=0`；
3. `ridgeResidual_normal`：`(TᵀRT+λI)B=TᵀRX` 时，
   `TᵀR(X-TB)=λB`（所以 ridge 去时间不是精确正交）；
4. `rankOneTimeProjector`：`Hτ=ττᵀ/(τᵀτ)` 的对称、幂等与
   `tr(GᵀHτG)=||τᵀG||²/(τᵀτ)`；
5. `sumProjectors_trace_add`：`tr(Gᵀ(H_I+H_T+Hτ)G)` 的三项分解。
-/

namespace TimePreprocess

open Matrix
open TimeWeightedRidge
open TimeCCA
open MultiViewCCA

variable {n d q k : ℕ}

/-- 仿射时钟校正的正向模型。 -/
def affineClock (a b t : ℝ) : ℝ := a + b * t

/-- 仿射时钟逆校正；`b≠0` 时恢复原时间读数。 -/
theorem affineClock_correct (a b t : ℝ) (hb : b ≠ 0) :
    (affineClock a b t - a) / b = t := by
  unfold affineClock
  field_simp [hb]
  ring

/-- 逆向再正向也恢复。 -/
theorem affineClock_roundtrip (a b τ : ℝ) (hb : b ≠ 0) :
    affineClock a b ((τ - a) / b) = τ := by
  unfold affineClock
  field_simp [hb]
  ring

/-- 一般时间基回归系数。 -/
noncomputable def timeDesignFit
    (T : Matrix (Fin n) (Fin q) ℝ) (R : Matrix (Fin n) (Fin n) ℝ)
    (X : Matrix (Fin n) (Fin d) ℝ) (B : Matrix (Fin q) (Fin d) ℝ) :
    Prop :=
  Tᵀ * R * T * B = Tᵀ * R * X

/-- 最小二乘去时间后的残差。 -/
def timeResidual (T : Matrix (Fin n) (Fin q) ℝ)
    (X : Matrix (Fin n) (Fin d) ℝ) (B : Matrix (Fin q) (Fin d) ℝ) :
    Matrix (Fin n) (Fin d) ℝ :=
  X - T * B

/-- 普通/加权最小二乘的正规方程等价于时间基与残差正交。 -/
theorem weightedResidual_normal
    (T : Matrix (Fin n) (Fin q) ℝ) (R : Matrix (Fin n) (Fin n) ℝ)
    (X : Matrix (Fin n) (Fin d) ℝ) (B : Matrix (Fin q) (Fin d) ℝ)
    (h : timeDesignFit T R X B) :
    Tᵀ * R * timeResidual T X B = 0 := by
  unfold timeResidual
  rw [Matrix.mul_sub]
  have hassoc : Tᵀ * R * (T * B) = Tᵀ * R * T * B := by
    simp only [Matrix.mul_assoc]
  rw [hassoc, h, sub_self]

/-- Ridge 时间回归的正规方程。 -/
noncomputable def ridgeTimeDesignFit
    (T : Matrix (Fin n) (Fin q) ℝ) (R : Matrix (Fin n) (Fin n) ℝ)
    (X : Matrix (Fin n) (Fin d) ℝ) (lam : ℝ)
    (B : Matrix (Fin q) (Fin d) ℝ) : Prop :=
  (Tᵀ * R * T + lam • (1 : Matrix (Fin q) (Fin q) ℝ)) * B = Tᵀ * R * X

/-- Ridge 只留下 `λB` 的正交残差，不能宣称时间被完全去除。 -/
theorem ridgeResidual_normal
    (T : Matrix (Fin n) (Fin q) ℝ) (R : Matrix (Fin n) (Fin n) ℝ)
    (X : Matrix (Fin n) (Fin d) ℝ) (lam : ℝ)
    (B : Matrix (Fin q) (Fin d) ℝ) (h : ridgeTimeDesignFit T R X lam B) :
    Tᵀ * R * timeResidual T X B = lam • B := by
  have hexpansion : Tᵀ * R * T * B + lam • B = Tᵀ * R * X := by
    have h0 : (Tᵀ * R * T + lam • (1 : Matrix (Fin q) (Fin q) ℝ)) * B
        = Tᵀ * R * X := h
    simpa only [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul] using h0
  unfold timeResidual
  rw [Matrix.mul_sub]
  have hassoc : Tᵀ * R * (T * B) = Tᵀ * R * T * B := by
    simp only [Matrix.mul_assoc]
  rw [hassoc]
  have hC : Tᵀ * R * X = Tᵀ * R * T * B + lam • B := hexpansion.symm
  rw [hC]
  abel

/-- 把标量时间向量看成 `n×1` 矩阵。 -/
def timeColumn (τ : Fin n → ℝ) : Matrix (Fin n) (Fin 1) ℝ :=
  fun i _ => τ i

/-- 单时间列的正交投影矩阵 `Hτ=ττᵀ/(τᵀτ)`。 -/
noncomputable def rankOneTimeHat (τ : Fin n → ℝ) :
    Matrix (Fin n) (Fin n) ℝ :=
  (timeNormSq τ)⁻¹ • (timeColumn τ * (timeColumn τ)ᵀ)

theorem timeColumn_gram (τ : Fin n → ℝ) :
    (timeColumn τ)ᵀ * timeColumn τ
      = timeNormSq τ • (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
  ext i j
  fin_cases i
  fin_cases j
  simp [timeColumn, timeNormSq, Matrix.mul_apply, pow_two]

/-- `Hτᵀ=Hτ`。 -/
theorem rankOneTimeHat_transpose (τ : Fin n → ℝ) :
    (rankOneTimeHat τ)ᵀ = rankOneTimeHat τ := by
  unfold rankOneTimeHat
  simp only [Matrix.transpose_smul, Matrix.transpose_mul,
    Matrix.transpose_transpose]

/-- `Hτ²=Hτ`，要求时间向量非零。 -/
theorem rankOneTimeHat_idempotent (τ : Fin n → ℝ)
    (hτ : timeNormSq τ ≠ 0) :
    rankOneTimeHat τ * rankOneTimeHat τ = rankOneTimeHat τ := by
  let t := timeColumn τ
  have hgram := timeColumn_gram τ
  have hq : timeNormSq τ ≠ 0 := hτ
  unfold rankOneTimeHat
  change (timeNormSq τ)⁻¹ • (t * tᵀ) * ((timeNormSq τ)⁻¹ • (t * tᵀ)) = _
  rw [Matrix.smul_mul, Matrix.mul_smul]
  simp only [smul_smul]
  have hassoc : (t * tᵀ) * (t * tᵀ) = t * ((tᵀ * t) * tᵀ) := by
    simp only [Matrix.mul_assoc]
  rw [hassoc, hgram]
  simp only [Matrix.smul_mul, Matrix.one_mul, Matrix.mul_smul]
  have hcoef : (timeNormSq τ)⁻¹ * (timeNormSq τ)⁻¹ * timeNormSq τ
      = (timeNormSq τ)⁻¹ := by
    field_simp [hq]
  have hscalar : ((timeNormSq τ)⁻¹ * (timeNormSq τ)⁻¹) • timeNormSq τ
      = (timeNormSq τ)⁻¹ := by
    rw [smul_eq_mul]
    exact hcoef
  calc
    ((timeNormSq τ)⁻¹ * (timeNormSq τ)⁻¹) • timeNormSq τ • (t * tᵀ)
        = ((timeNormSq τ)⁻¹ * (timeNormSq τ)⁻¹ * timeNormSq τ)
            • (t * tᵀ) := by rw [smul_smul]
    _ = (timeNormSq τ)⁻¹ • (t * tᵀ) := by rw [hcoef]
    _ = (timeNormSq τ)⁻¹ • (timeColumn τ * (timeColumn τ)ᵀ) := rfl

/-- `tr(GᵀHτG)=||τᵀG||_F²/(τᵀτ)`。 -/
theorem rankOneTimeHat_trace (τ : Fin n → ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) :
    (Gᵀ * rankOneTimeHat τ * G).trace
      = (timeNormSq τ)⁻¹
        * (((timeColumn τ)ᵀ * G)ᵀ * ((timeColumn τ)ᵀ * G)).trace := by
  let t := timeColumn τ
  unfold rankOneTimeHat
  have hassoc : Gᵀ * ((timeNormSq τ)⁻¹ • (t * tᵀ)) * G
      = (timeNormSq τ)⁻¹ • ((Gᵀ * t) * (tᵀ * G)) := by
    simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_assoc]
  rw [hassoc, Matrix.trace_smul]
  congr 1
  rw [show ((timeColumn τ)ᵀ * G)ᵀ = Gᵀ * t by
    simp [t, Matrix.transpose_mul]]

/-- 列正交基 `QᵀQ=I` 给出正交投影 `H=QQᵀ`；适用于多列时间基。 -/
theorem orthonormalBasisHat_idempotent {r : ℕ}
    (Q : Matrix (Fin n) (Fin r) ℝ) (hQ : Qᵀ * Q = 1) :
    (Q * Qᵀ) * (Q * Qᵀ) = Q * Qᵀ := by
  calc
    (Q * Qᵀ) * (Q * Qᵀ) = Q * (Qᵀ * Q) * Qᵀ := by
      simp only [Matrix.mul_assoc]
    _ = Q * Qᵀ := by rw [hQ, Matrix.mul_one]

/-- 列正交投影保持拟合范数：`||QQᵀG||²=||QᵀG||²`。 -/
theorem orthonormalBasisHat_fit_norm {r : ℕ}
    (Q : Matrix (Fin n) (Fin r) ℝ) (hQ : Qᵀ * Q = 1)
    (G : Matrix (Fin n) (Fin k) ℝ) :
    frobSq ((Q * Qᵀ) * G) = frobSq (Qᵀ * G) := by
  unfold frobSq
  have hmat : ((Q * Qᵀ) * G)ᵀ * ((Q * Qᵀ) * G)
      = (Qᵀ * G)ᵀ * (Qᵀ * G) := by
    simp only [Matrix.transpose_mul, Matrix.transpose_transpose]
    calc
      Gᵀ * (Q * Qᵀ) * (Q * Qᵀ * G)
          = Gᵀ * Q * (Qᵀ * Q) * Qᵀ * G := by
            simp only [Matrix.mul_assoc]
      _ = Gᵀ * Q * Qᵀ * G := by rw [hQ]; simp only [Matrix.mul_one]
      _ = Gᵀ * Q * (Qᵀ * G) := by simp only [Matrix.mul_assoc]
  rw [hmat]

/-- `tr(GᵀQQᵀG)=||QᵀG||²`。 -/
theorem orthonormalBasisHat_trace {r : ℕ}
    (Q : Matrix (Fin n) (Fin r) ℝ) (_hQ : Qᵀ * Q = 1)
    (G : Matrix (Fin n) (Fin k) ℝ) :
    (Gᵀ * (Q * Qᵀ) * G).trace = frobSq (Qᵀ * G) := by
  calc
    (Gᵀ * (Q * Qᵀ) * G).trace
        = ((Gᵀ * Q) * (Qᵀ * G)).trace := by
          congr 1
          simp only [Matrix.mul_assoc]
    _ = frobSq (Qᵀ * G) := by
          unfold frobSq
          rw [Matrix.transpose_mul, Matrix.transpose_transpose]

/-- 三个视图的投影迹可直接相加；`HI,HT` 可以是任意已验证的投影基。 -/
theorem sumProjectors_trace_add
    (HI HT Hτ : Matrix (Fin n) (Fin n) ℝ)
    (G : Matrix (Fin n) (Fin k) ℝ) :
    (Gᵀ * (HI + HT + Hτ) * G).trace
      = (Gᵀ * HI * G).trace + (Gᵀ * HT * G).trace
        + (Gᵀ * Hτ * G).trace := by
  simp only [Matrix.add_mul, Matrix.mul_add, Matrix.trace_add]

end TimePreprocess
