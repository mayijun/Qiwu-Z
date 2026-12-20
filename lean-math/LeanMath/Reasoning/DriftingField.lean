import Mathlib

/-!
# 条件 Z 漂移场：反对称平衡、stop-grad 损失、有限样本零场与可辨识边界（DEV §2.2.240）

对应 math/dev.md §2.2.240 的有限数学核心：

1. **反对称场平衡**：若 `V p q x = - V q p x`，则 `p = q` 时 `V p p x = 0`。
   这是论文 Proposition 3.1 的抽象形式；不证明逆命题 `V = 0 ⇒ p = q`。
2. **stop-grad 损失值恒等**：`‖x - (x + v)‖² = ‖v‖²`；带 stop-gradient 的
   定点回归损失在数值上等于漂移场范数平方，但梯度只经过预测 `x`。
3. **有限样本漂移场**：`meanShift` / `driftField` 的核加权均值偏移定义；
   - 正负样本为同一多重集（同一索引与同一取值）时场严格为零；
   - 反对称交换正负样本只改变符号；
   - 负样本塌缩到查询点时 `meanShift = 0`。
4. **两点塌缩反例**：`p = (δ₀ + δ₁)/2`、`q = δ₀`、正核
   `k(x,y) = (1 + (x-y)²)⁻¹` 时 `V(0) = 1/3 ≠ 0`；说明单侧塌缩时漂移场
   在该点非零。它不证明高维/学习动力学/队列估计下必然恢复覆盖。
5. **可辨识边界**：
   - 核密度侧：若核矩阵 `K` 满秩（`det ≠ 0`）且支撑点上的 KDE 值相等
     `K a = K b`，则权重 `a = b`；
   - 漂移场侧：对未归一化场矩阵 `M i j = k(x_i,y_j)(y_j-x_i)`，若
     `M.mulVec` 单射（方阵时 `det ≠ 0`）且所有测试点场值为零，则权重差 `σ = 0`。
   这两条都是**充分条件**，且第二条针对未归一化场；归一化均值偏移与
   score 相等并不自动等于密度相等。

边界：不证明核特征性/正定性、高维 KDE 方差、学习到的特征几何、条件场
泛化、队列 staleness 偏差、优化收敛、覆盖/多样性或训练收益；也不证明
`p=q=δ_c` 时由可训练 Z 产生的漂移场能检测或修复塌缩（相反，若两侧都
塌缩到同一点，场与损失可以同时为零）。`finite_sample_drift_zero_of_same_samples`
只覆盖有限样本同一多重集；`two_point_collapse_drift_ne_zero` 只覆盖标量两点。
-/

namespace DriftingField

open scoped BigOperators

/-! ## 1. 反对称场与 stop-grad 损失 -/

/-- 反对称漂移场在 `p = q` 时对任意查询点为零。 -/
theorem antisymmetric_field_zero_of_equal
    {P X : Type*} [AddCommGroup X] [Module ℝ X]
    (V : P → P → X → X) (hanti : ∀ p q x, V p q x = - V q p x)
    (p : P) (x : X) : V p p x = 0 := by
  have h : V p p x = - V p p x := hanti p p x
  have hsum : V p p x + V p p x = 0 := by
    nth_rewrite 1 [h]
    exact neg_add_cancel _
  have h2 : (2 : ℝ) • V p p x = 0 := by
    rwa [two_smul]
  have h3 := congrArg (fun z : X => (1 / 2 : ℝ) • z) h2
  simpa [smul_smul] using h3

/-- stop-grad 定点回归损失的值等于漂移场范数平方。 -/
theorem stopgrad_loss_eq_norm_sq {F : Type*} [NormedAddCommGroup F] (x v : F) :
    ‖x - (x + v)‖ ^ 2 = ‖v‖ ^ 2 := by
  have h : x - (x + v) = -v := by abel
  rw [h, norm_neg]

/-! ## 2. 有限样本漂移场 -/

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- 有限样本的核加权均值偏移（归一化形式）。 -/
noncomputable def meanShift {ι : Type*} [Fintype ι]
    (k : E → E → ℝ) (y : ι → E) (x : E) : E :=
  ((∑ i, k x (y i))⁻¹) • (∑ i, k x (y i) • (y i - x))

/-- 正样本吸引项减去负样本排斥项。 -/
noncomputable def driftField {ι κ : Type*} [Fintype ι] [Fintype κ]
    (k : E → E → ℝ) (yp : ι → E) (ym : κ → E) (x : E) : E :=
  meanShift k yp x - meanShift k ym x

/-- 正负样本为同一多重集时漂移场严格为零。 -/
theorem finite_sample_drift_zero_of_same_samples {ι : Type*} [Fintype ι]
    (k : E → E → ℝ) (y : ι → E) (x : E) :
    driftField k y y x = 0 := by
  simp [driftField]

/-- 交换正负样本使漂移场变号（反对称性）。 -/
theorem driftField_antisymmetric {ι κ : Type*} [Fintype ι] [Fintype κ]
    (k : E → E → ℝ) (yp : ι → E) (ym : κ → E) (x : E) :
    driftField k ym yp x = - driftField k yp ym x := by
  unfold driftField
  abel

/-- 负样本全部塌缩到查询点时，排斥项为零。 -/
theorem meanShift_collapsed {ι : Type*} [Fintype ι]
    (k : E → E → ℝ) (y : ι → E) (x : E) (hy : ∀ i, y i = x) :
    meanShift k y x = 0 := by
  unfold meanShift
  have hsum : (∑ i, k x (y i) • (y i - x)) = 0 := by
    apply Finset.sum_eq_zero
    intro i _
    rw [hy i, sub_self, smul_zero]
  rw [hsum, smul_zero]

/-- `p = q = δ_c`（同一多重集）时任意查询点场为零：漂移场自身不能区分
“分布已匹配”和“两侧共同塌缩”。 -/
theorem collapsed_drift_zero (k : E → E → ℝ) (c : E) (x : E) :
    driftField k (fun _ : Fin 1 => c) (fun _ : Fin 1 => c) x = 0 :=
  finite_sample_drift_zero_of_same_samples k (fun _ : Fin 1 => c) x

/-! ## 3. 两点塌缩反例 -/

/-- 正样本支撑 `{0, 1}`。 -/
def twoPointPos : Fin 2 → ℝ := fun i => if i = 0 then 0 else 1

/-- 负样本全部塌缩到 `0`。 -/
def collapsedZero : Fin 1 → ℝ := fun _ => 0

/-- 正核 `k(x,y) = 1 / (1 + (x-y)²)`。 -/
noncomputable def cauchyKernel (x y : ℝ) : ℝ := (1 + (x - y) ^ 2)⁻¹

/-- 两点塌缩反例：`p = (δ₀ + δ₁)/2`、`q = δ₀` 时 `V(0) = 1/3 ≠ 0`。 -/
theorem two_point_collapse_drift_eq :
    driftField cauchyKernel twoPointPos collapsedZero (0 : ℝ) = (1 / 3 : ℝ) := by
  unfold driftField meanShift cauchyKernel twoPointPos collapsedZero
  simp [Fin.sum_univ_two]
  norm_num

theorem two_point_collapse_drift_ne_zero :
    driftField cauchyKernel twoPointPos collapsedZero (0 : ℝ) ≠ 0 := by
  rw [two_point_collapse_drift_eq]
  norm_num

/-! ## 4. 有限样本可辨识充分条件 -/

/-- 支撑点上的核矩阵 `K i j = k(y_i, y_j)`。 -/
noncomputable def kernelMatrix {n : Type*} [Fintype n]
    (k : ℝ → ℝ → ℝ) (y : n → ℝ) : Matrix n n ℝ :=
  fun i j => k (y i) (y j)

/-- 核密度侧充分条件：`K` 满秩且支撑点上的 KDE 值相等 `K a = K b`，
则权重 `a = b`。注意这是密度相等，不是均值偏移/score 相等。 -/
theorem finite_sample_kde_identifiability
    {n : Type*} [Fintype n] [DecidableEq n]
    (k : ℝ → ℝ → ℝ) (y : n → ℝ) (a b : n → ℝ)
    (hdet : (kernelMatrix k y).det ≠ 0)
    (hmatch : (kernelMatrix k y).mulVec a = (kernelMatrix k y).mulVec b) : a = b := by
  have hzero : (kernelMatrix k y).mulVec (a - b) = 0 := by
    rw [Matrix.mulVec_sub, hmatch, sub_self]
  have hsub : a - b = 0 := Matrix.eq_zero_of_mulVec_eq_zero hdet hzero
  exact sub_eq_zero.mp hsub

/-- 测试点 `x`、支撑点 `y` 上的未归一化场矩阵：
`M i j = k(x_i, y_j) * (y_j - x_i)`。 -/
noncomputable def fieldMatrix {m n : Type*} [Fintype n]
    (k : ℝ → ℝ → ℝ) (x : m → ℝ) (y : n → ℝ) : Matrix m n ℝ :=
  fun i j => k (x i) (y j) * (y j - x i)

/-- 权重差 `σ` 的未归一化线性场 `F_i(σ) = Σ_j M i j * σ_j`。 -/
noncomputable def unnormalizedField {m n : Type*} [Fintype m] [Fintype n]
    (k : ℝ → ℝ → ℝ) (x : m → ℝ) (y : n → ℝ) (σ : n → ℝ) (i : m) : ℝ :=
  ∑ j, (k (x i) (y j) * (y j - x i)) * σ j

theorem unnormalizedField_eq_mulVec {m n : Type*} [Fintype m] [Fintype n]
    (k : ℝ → ℝ → ℝ) (x : m → ℝ) (y : n → ℝ) (σ : n → ℝ) :
    unnormalizedField k x y σ = (fieldMatrix k x y).mulVec σ := by
  ext i
  simp [unnormalizedField, fieldMatrix, Matrix.mulVec, dotProduct]

/-- 漂移场侧充分条件（一般测试点数）：若场矩阵的 `mulVec` 单射，则所有
测试点场值为零推出权重差 `σ = 0`。这对应核截面线性独立/场矩阵满列秩。 -/
theorem finite_sample_field_identifiability
    {m n : Type*} [Fintype m] [Fintype n]
    (k : ℝ → ℝ → ℝ) (x : m → ℝ) (y : n → ℝ)
    (hinj : Function.Injective (fieldMatrix k x y).mulVec)
    (σ : n → ℝ) (hzero : ∀ i, unnormalizedField k x y σ i = 0) : σ = 0 := by
  have hmul : (fieldMatrix k x y).mulVec σ = 0 := by
    rw [← unnormalizedField_eq_mulVec]
    ext i
    exact hzero i
  have hzero0 : (fieldMatrix k x y).mulVec 0 = 0 := by simp
  have : (fieldMatrix k x y).mulVec σ = (fieldMatrix k x y).mulVec 0 := by
    simpa [hzero0] using hmul
  exact hinj this

/-- 漂移场侧充分条件（方阵）：场矩阵 `det ≠ 0` 且所有测试点场值为零，
则权重差 `σ = 0`。 -/
theorem finite_sample_field_identifiability_of_det_ne_zero
    {n : Type*} [Fintype n] [DecidableEq n]
    (k : ℝ → ℝ → ℝ) (x y : n → ℝ)
    (hdet : (fieldMatrix k x y).det ≠ 0)
    (σ : n → ℝ) (hzero : ∀ i, unnormalizedField k x y σ i = 0) : σ = 0 := by
  have hmul : (fieldMatrix k x y).mulVec σ = 0 := by
    rw [← unnormalizedField_eq_mulVec]
    ext i
    exact hzero i
  exact Matrix.eq_zero_of_mulVec_eq_zero hdet hmul

end DriftingField
