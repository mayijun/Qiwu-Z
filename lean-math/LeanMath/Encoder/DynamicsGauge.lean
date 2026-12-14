import Mathlib

/-!
DEV §2.2.123：动力学定帧的有限代数核心。

`reachable A B` 是由 `{A^k B v}` 张成的可达子空间。

T1 `eq_one_of_commute_of_reachable_top`：若可达子空间为全空间，且
`R A = A R`、`R B = B`，则 `R = 1`。这是“共享冻结动力学可以定帧”的
必要条件刻画：与整族动力学交换的帧变换只能是恒等。

T2 `reachable_zero_action`：`B = 0` 时可达子空间为 `⊥`，所以没有动作
时 T1 的前提不成立；规范不可辨识。

边界：只形式化有限维实矩阵代数与线性离散动力学。不涉及非线性
bracket-generating 条件、优化可达性、数据激励（persistent excitation）、
残余对称群、部分观测、动作编码是否共享或训练收益。
-/

namespace DynamicsGauge

open Matrix

variable {d m : Type*} [Fintype d] [DecidableEq d] [Fintype m]

/-- 可达子空间：`{A^k B v}` 的实张成。 -/
noncomputable def reachable (A : Matrix d d ℝ) (B : Matrix d m ℝ) : Submodule ℝ (d → ℝ) :=
  Submodule.span ℝ {x | ∃ k : ℕ, ∃ v : m → ℝ, x = (A ^ k) *ᵥ (B *ᵥ v)}

/-- 没有动作时可达子空间为零。 -/
theorem reachable_zero_action (A : Matrix d d ℝ) :
    reachable A (0 : Matrix d m ℝ) = ⊥ := by
  simp [reachable]

/-- `R` 与 `A` 交换时，`R` 与 `A^k` 交换。 -/
theorem commute_pow (A R : Matrix d d ℝ) (h : R * A = A * R) (k : ℕ) :
    R * A ^ k = A ^ k * R := by
  induction k with
  | zero => simp
  | succ k ih =>
      calc
        R * A ^ (k + 1) = R * (A ^ k * A) := by rw [pow_succ]
        _ = (R * A ^ k) * A := (Matrix.mul_assoc _ _ _).symm
        _ = (A ^ k * R) * A := by rw [ih]
        _ = A ^ k * (R * A) := Matrix.mul_assoc _ _ _
        _ = A ^ k * (A * R) := by rw [h]
        _ = (A ^ k * A) * R := (Matrix.mul_assoc _ _ _).symm
        _ = A ^ (k + 1) * R := by rw [pow_succ]

/-- T1：可达 + 与 `(A,B)` 交换 ⇒ `R = 1`。 -/
theorem eq_one_of_commute_of_reachable_top
    (A : Matrix d d ℝ) (B : Matrix d m ℝ) (R : Matrix d d ℝ)
    (hreach : reachable A B = ⊤)
    (hA : R * A = A * R) (hB : R * B = B) : R = 1 := by
  have hRA : ∀ k : ℕ, R * A ^ k = A ^ k * R :=
    fun k => commute_pow A R hA k
  -- 每个生成元 `A^k B v` 被 `R` 固定。
  have hgen : ∀ (k : ℕ) (v : m → ℝ),
      R *ᵥ ((A ^ k) *ᵥ (B *ᵥ v)) = (A ^ k) *ᵥ (B *ᵥ v) := by
    intro k v
    have hBv : R *ᵥ (B *ᵥ v) = B *ᵥ v := by
      have h := congrArg (fun M : Matrix d m ℝ => M *ᵥ v) hB
      simpa [Matrix.mulVec_mulVec] using h
    calc
      R *ᵥ ((A ^ k) *ᵥ (B *ᵥ v)) = (R * A ^ k) *ᵥ (B *ᵥ v) :=
        Matrix.mulVec_mulVec (v := B *ᵥ v) (M := R) (N := A ^ k)
      _ = (A ^ k * R) *ᵥ (B *ᵥ v) := by rw [hRA k]
      _ = (A ^ k) *ᵥ (R *ᵥ (B *ᵥ v)) :=
        (Matrix.mulVec_mulVec (v := B *ᵥ v) (M := A ^ k) (N := R)).symm
      _ = (A ^ k) *ᵥ (B *ᵥ v) := by rw [hBv]
  -- 固定点集合是子模，包含整个可达子空间。
  let S : Submodule ℝ (d → ℝ) :=
    LinearMap.ker (Matrix.mulVecLin R - (1 : (d → ℝ) →ₗ[ℝ] (d → ℝ)))
  have hle : reachable A B ≤ S := by
    rw [reachable, Submodule.span_le]
    rintro x ⟨k, v, rfl⟩
    dsimp only [S]
    exact LinearMap.mem_ker.mpr (by
      rw [LinearMap.sub_apply, Matrix.mulVecLin_apply, sub_eq_zero]
      simpa using hgen k v)
  have htop : S = ⊤ := top_le_iff.mp (hreach ▸ hle)
  have hzero :
      Matrix.mulVecLin R - (1 : (d → ℝ) →ₗ[ℝ] (d → ℝ)) = 0 := by
    have hS : LinearMap.ker
        (Matrix.mulVecLin R - (1 : (d → ℝ) →ₗ[ℝ] (d → ℝ))) = ⊤ := by
      simpa only [S] using htop
    exact LinearMap.ker_eq_top.mp hS
  have hR : Matrix.mulVecLin R = (1 : (d → ℝ) →ₗ[ℝ] (d → ℝ)) :=
    sub_eq_zero.mp hzero
  ext i j
  have h := congrFun (LinearMap.congr_fun hR (Pi.single j 1)) i
  simpa [Matrix.mulVecLin_apply, Matrix.mulVec, Matrix.one_apply, Pi.single_apply] using h

end DynamicsGauge
