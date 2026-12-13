import Mathlib

/-!
# Good-view：多 caption / 图像 crop 的有限契约

对应 `math/dev.md#sec-3.18`。这里把“同一世界状态的两次观测”抽象成

  view = (z, ν)，  z 是共享状态，ν 是该次观测的 nuisance（措辞、裁剪、构图）。

给定嵌入 `f : Z → Nu → D → ℝ`，good-view 不变性损失定义为所有同状态、
不同 nuisance 对的平方距离之和：

  goodSum f = Σ_{z,ν,ν'} Σ_d (f z ν d - f z ν' d)^2。

本文件验证：
- 非负性与零集：`goodSum f = 0` 当且仅当 `f` 对每个 `z` 的 nuisance 完全不变；
- 同视图（ν'=ν）的损失恒为 0，因此同 caption / 同 crop 的 mask 视图
  不能约束 nuisance；
- 若 `f` 只依赖共享状态 `z`，则 `goodSum f = 0`；
- 正权重采样（每次只抽一对 caption/crop）与全枚举有相同零集；
- 存在 nuisance 依赖时 `goodSum > 0`。

不验证：EMA 目标编码器、学习到的 predictor、真实 caption/crop 生成过程、
nuisance 独立性、token 级 Z、反塌缩谱势的零集（后者由
`LeanMath.AntiCollapse.Spectral.SpectralAntiCollapse` 负责）、训练收益。
这些是实现边界，不能由本文件的代数结论推出。
-/

namespace GoodView

variable {Z Nu D : Type*}
variable [Fintype Z] [Fintype Nu] [Fintype D]

/-- 两个 nuisance 视图在同一状态、同一坐标上的平方差。 -/
noncomputable def sqDist (f : Z → Nu → D → ℝ) (z : Z) (ν ν' : Nu) : ℝ :=
  ∑ d : D, (f z ν d - f z ν' d) ^ 2

/-- 所有 good-view 对的平方距离和。 -/
noncomputable def goodSum (f : Z → Nu → D → ℝ) : ℝ :=
  ∑ p : Z × Nu × Nu, sqDist f p.1 p.2.1 p.2.2

/-- 同视图（ν'=ν）的平方距离和；对任意 f 恒为 0。 -/
noncomputable def sameViewSum (f : Z → Nu → D → ℝ) : ℝ :=
  ∑ p : Z × Nu, sqDist f p.1 p.2 p.2

/-- 正权重采样版的 good-view 损失；每次抽一对 (ν,ν')。 -/
noncomputable def weightedSum (f : Z → Nu → D → ℝ) (w : Nu → Nu → ℝ) : ℝ :=
  ∑ p : Z × Nu × Nu, w p.2.1 p.2.2 * sqDist f p.1 p.2.1 p.2.2

omit [Fintype Z] [Fintype Nu] in
theorem sqDist_nonneg (f : Z → Nu → D → ℝ) (z : Z) (ν ν' : Nu) :
    0 ≤ sqDist f z ν ν' := by
  unfold sqDist
  exact Finset.sum_nonneg (fun d _ => sq_nonneg _)

theorem goodSum_nonneg (f : Z → Nu → D → ℝ) : 0 ≤ goodSum f := by
  unfold goodSum
  exact Finset.sum_nonneg (fun p _ => sqDist_nonneg f p.1 p.2.1 p.2.2)

omit [Fintype Z] [Fintype Nu] in
theorem sqDist_eq_zero_iff (f : Z → Nu → D → ℝ) (z : Z) (ν ν' : Nu) :
    sqDist f z ν ν' = 0 ↔ ∀ d : D, f z ν d = f z ν' d := by
  unfold sqDist
  rw [Finset.sum_eq_zero_iff_of_nonneg
    (fun d _ => sq_nonneg (f z ν d - f z ν' d))]
  constructor
  · intro h d
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp (h d (Finset.mem_univ d)))
  · intro h d _
    rw [h d]
    ring

/-- 核心零集：good-view 损失为 0 当且仅当嵌入对 nuisance 完全不变。 -/
theorem goodSum_eq_zero_iff (f : Z → Nu → D → ℝ) :
    goodSum f = 0 ↔ ∀ z ν ν' d, f z ν d = f z ν' d := by
  unfold goodSum
  rw [Finset.sum_eq_zero_iff_of_nonneg
    (fun p _ => sqDist_nonneg f p.1 p.2.1 p.2.2)]
  constructor
  · intro h z ν ν' d
    exact (sqDist_eq_zero_iff f z ν ν').mp (h (z, ν, ν') (Finset.mem_univ _)) d
  · intro h p _
    exact (sqDist_eq_zero_iff f p.1 p.2.1 p.2.2).mpr
      (fun d => h p.1 p.2.1 p.2.2 d)

/-- 只依赖共享状态的嵌入，good-view 损失为 0。 -/
theorem goodSum_of_shared (f : Z → Nu → D → ℝ) (g : Z → D → ℝ)
    (h : ∀ z ν d, f z ν d = g z d) : goodSum f = 0 := by
  rw [goodSum_eq_zero_iff]
  intro z ν ν' d
  rw [h z ν d, h z ν' d]

/-- 同视图损失恒为 0：同 caption / 同 crop 的 mask 对不约束 nuisance。 -/
theorem sameViewSum_eq_zero (f : Z → Nu → D → ℝ) : sameViewSum f = 0 := by
  unfold sameViewSum sqDist
  simp

/-- 正权重采样版：零集与全枚举 goodSum 相同。 -/
theorem weightedSum_eq_zero_iff_goodSum
    (f : Z → Nu → D → ℝ) (w : Nu → Nu → ℝ)
    (hw : ∀ ν ν', 0 < w ν ν') :
    weightedSum f w = 0 ↔ goodSum f = 0 := by
  constructor
  · intro h
    rw [goodSum_eq_zero_iff]
    have hterm : ∀ p : Z × Nu × Nu,
        w p.2.1 p.2.2 * sqDist f p.1 p.2.1 p.2.2 = 0 := by
      unfold weightedSum at h
      rw [Finset.sum_eq_zero_iff_of_nonneg
        (fun p _ => mul_nonneg (le_of_lt (hw p.2.1 p.2.2))
          (sqDist_nonneg f p.1 p.2.1 p.2.2))] at h
      intro p
      exact h p (Finset.mem_univ p)
    intro z ν ν' d
    have hp := hterm (z, ν, ν')
    have hwpos : w ν ν' ≠ 0 := ne_of_gt (hw ν ν')
    have hzero : sqDist f z ν ν' = 0 := by
      exact (mul_eq_zero.mp hp).resolve_left hwpos
    exact (sqDist_eq_zero_iff f z ν ν').mp hzero d
  · intro h
    unfold weightedSum
    rw [goodSum_eq_zero_iff] at h
    apply Finset.sum_eq_zero
    intro p _
    have hzero : sqDist f p.1 p.2.1 p.2.2 = 0 :=
      (sqDist_eq_zero_iff f p.1 p.2.1 p.2.2).mpr
        (fun d => h p.1 p.2.1 p.2.2 d)
    rw [hzero, mul_zero]

/-- 若存在 nuisance 依赖坐标，good-view 损失严格为正。 -/
theorem goodSum_pos_of_coord_ne (f : Z → Nu → D → ℝ)
    (h : ∃ z ν ν' d, f z ν d ≠ f z ν' d) : 0 < goodSum f := by
  have hne : goodSum f ≠ 0 := by
    intro hz
    obtain ⟨z, ν, ν', d, hd⟩ := h
    exact hd ((goodSum_eq_zero_iff f).mp hz z ν ν' d)
  exact lt_of_le_of_ne (goodSum_nonneg f) (Ne.symm hne)

end GoodView
