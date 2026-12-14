import Mathlib

/-! # 源条件残差生成（SCRG，DEV，未实现）

对应 `math/dev.md` §3.21。只覆盖有限维内积代数：

* `gap_decomp`：基座差与残差差的精确加性分解（恒等式，不做线性化）；
* `linear_gap_decomp`：线性验证器下配对差 = 基座项 + 残差项；
* `linear_gap_of_constant_base`：基座与源无关时基座项精确抵消；
* `cauchy_schwarz_sq`：残差证书的平方预算 `⟨w,r⟩² ≤ ‖w‖²‖r‖²`；
* `aligned_residual_attains`：沿 `w` 的残差达到预算上界；
* `orthogonal_residual_no_gain`：与敏感子空间正交的残差分量不产生证书；
* `normSq_add_orthogonal`：正交分量只增加能量、不改变证书；
* `constant_residual_zero_gap`：常数残差对证书零贡献。

**不覆盖**：真实 token CE 的非线性、decoder/reader 参数、梯度估计噪声、
优化器更新、B=1/g=4、DDP/resume、源信息是否存在、语义、泛化或训练收益。
-/

open scoped BigOperators

namespace SourceConditionedResidual

variable {d r : ℕ}

/-- 有限维欧氏内积（显式求和，避免依赖 `EuclideanSpace` 的坐标展开）。 -/
def dot (x y : Fin d → ℝ) : ℝ := ∑ i, x i * y i

/-- 平方范数。 -/
def normSq (x : Fin d → ℝ) : ℝ := dot x x

/-- 由正交规范族张成的线性组合。 -/
def comb (u : Fin r → Fin d → ℝ) (c : Fin r → ℝ) : Fin d → ℝ :=
  fun k => ∑ i, c i * u i k

/-- 正交规范性。 -/
def Orthonormal (u : Fin r → Fin d → ℝ) : Prop :=
  ∀ i j, dot (u i) (u j) = if i = j then (1 : ℝ) else 0

/-- 位移在敏感方向上的系数。 -/
def coeff (u : Fin r → Fin d → ℝ) (x : Fin d → ℝ) : Fin r → ℝ :=
  fun i => dot (u i) x

/-! ## 内积基本运算 -/

lemma dot_comm (x y : Fin d → ℝ) : dot x y = dot y x := by
  unfold dot
  exact Finset.sum_congr rfl (fun i _ => mul_comm _ _)

lemma dot_add_left (x y z : Fin d → ℝ) : dot (x + y) z = dot x z + dot y z := by
  unfold dot
  simp [add_mul, Finset.sum_add_distrib]

lemma dot_add_right (x y z : Fin d → ℝ) : dot x (y + z) = dot x y + dot x z := by
  unfold dot
  simp [mul_add, Finset.sum_add_distrib]

lemma dot_sub_right (x y z : Fin d → ℝ) : dot x (y - z) = dot x y - dot x z := by
  unfold dot
  simp [mul_sub, Finset.sum_sub_distrib]

lemma dot_smul_right (x y : Fin d → ℝ) (a : ℝ) : dot x (a • y) = a * dot x y := by
  unfold dot
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

lemma dot_smul_self (w : Fin d → ℝ) (a : ℝ) : dot w (a • w) = a * normSq w := by
  unfold normSq
  rw [dot_smul_right]

/-! ## 正交规范族上的投影 -/

lemma dot_comb_comb (u : Fin r → Fin d → ℝ) (hu : Orthonormal u)
    (c e : Fin r → ℝ) :
    dot (comb u c) (comb u e) = ∑ i, c i * e i := by
  classical
  unfold dot comb
  have h : ∀ k, (∑ i, c i * u i k) * (∑ j, e j * u j k)
      = ∑ i, ∑ j, (c i * e j) * (u i k * u j k) := by
    intro k
    rw [Finset.sum_mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    ring
  simp only [h]
  calc ∑ k, ∑ i, ∑ j, (c i * e j) * (u i k * u j k)
      = ∑ i, ∑ j, ∑ k, (c i * e j) * (u i k * u j k) := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl (fun i _ => Finset.sum_comm)
    _ = ∑ i, ∑ j, (c i * e j) * dot (u i) (u j) := by
        apply Finset.sum_congr rfl
        intro i _
        apply Finset.sum_congr rfl
        intro j _
        unfold dot
        exact (Finset.mul_sum ..).symm
    _ = ∑ i, c i * e i := by
        apply Finset.sum_congr rfl
        intro i _
        rw [Finset.sum_eq_single i]
        · simp [hu i i]
        · intro j _ hji
          have hij : i ≠ j := Ne.symm hji
          simp [hu i j, hij]
        · intro hi
          exact absurd (Finset.mem_univ i) hi

lemma dot_comb_eq_sum_coeff (u : Fin r → Fin d → ℝ) (c : Fin r → ℝ)
    (x : Fin d → ℝ) :
    dot (comb u c) x = ∑ i, c i * dot (u i) x := by
  unfold dot comb
  simp only [Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k _
  ring

lemma dot_comb_eq_zero_of_orthogonal (u : Fin r → Fin d → ℝ) (c : Fin r → ℝ)
    (x : Fin d → ℝ) (hx : ∀ i, dot (u i) x = 0) :
    dot (comb u c) x = 0 := by
  rw [dot_comb_eq_sum_coeff]
  simp [hx]

/-! ## 预算与对齐 -/

lemma cauchy_schwarz_sq (x y : Fin d → ℝ) :
    dot x y ^ 2 ≤ dot x x * dot y y := by
  unfold dot
  simpa [pow_two] using
    Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin d)) x y

lemma aligned_residual_attains (w : Fin d → ℝ) (delta : ℝ)
    (hw : normSq w ≠ 0) :
    dot w (fun k => (delta / normSq w) * w k) = delta := by
  have h : (fun k => (delta / normSq w) * w k) = (delta / normSq w) • w := by
    funext k
    simp [Pi.smul_apply]
  rw [h, dot_smul_self]
  field_simp

/-! ## 配对证书的分解与退化 -/

lemma gap_decomp (C : (Fin d → ℝ) → ℝ) (b1 b2 r1 r2 : Fin d → ℝ) :
    C (b1 + r1) - C (b2 + r2)
      = (C b1 - C b2)
        + ((C (b1 + r1) - C b1) - (C (b2 + r2) - C b2)) := by
  ring

lemma linear_gap_decomp (w b1 b2 r1 r2 : Fin d → ℝ) :
    (-dot w (b1 + r1)) - (-dot w (b2 + r2))
      = dot w (b2 - b1) + dot w (r2 - r1) := by
  rw [dot_add_right, dot_add_right, dot_sub_right, dot_sub_right]
  ring

lemma linear_gap_of_constant_base (w b0 r1 r2 : Fin d → ℝ) :
    (-dot w (b0 + r1)) - (-dot w (b0 + r2)) = dot w (r2 - r1) := by
  rw [dot_add_right, dot_add_right, dot_sub_right]
  ring

lemma constant_residual_zero_gap (w b1 b2 r0 : Fin d → ℝ) :
    (-dot w (b1 + r0)) - (-dot w (b2 + r0)) = dot w (b2 - b1) := by
  rw [dot_add_right, dot_add_right, dot_sub_right]
  ring

/-! ## 正交残差只花预算 -/

lemma orthogonal_residual_no_gain (u : Fin r → Fin d → ℝ) (c : Fin r → ℝ)
    (rPerp : Fin d → ℝ) (hr : ∀ i, dot (u i) rPerp = 0) :
    dot (comb u c) rPerp = 0 :=
  dot_comb_eq_zero_of_orthogonal u c rPerp hr

lemma normSq_add_orthogonal (u : Fin r → Fin d → ℝ) (c : Fin r → ℝ)
    (w : Fin d → ℝ) (hw : ∀ i, dot (u i) w = 0) :
    normSq (comb u c + w) = normSq (comb u c) + normSq w := by
  have hxw : dot (comb u c) w = 0 := orthogonal_residual_no_gain u c w hw
  have hwx : dot w (comb u c) = 0 := by rw [dot_comm, hxw]
  unfold normSq
  rw [dot_add_left, dot_add_right, dot_add_right, hxw, hwx]
  ring

end SourceConditionedResidual
