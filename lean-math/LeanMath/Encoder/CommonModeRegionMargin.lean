import Mathlib

/-! # 去共模 region margin：可识别性边界与 K=2 顺序码捷径

对应 `math/dev.md` §2.2.56（C253b）。C253 的原始同图 margin 在 p0h 上
positive≈negative cosine，pair gap≈0；只读分解进一步显示，减去全局均值
或每图均值后 gap 反而更负。本文件只验证两条与机制设计有关的有限代数事实：

1. 任意加性区域共模 `c` 在分数差 `s·(r-r')` 中精确抵消；因此“显式去
   区域均值”不是加性共模的必要条件。
2. K=2 的每图中心化使两个 region/phrase 残差互为相反数，分数矩阵成为
   `[[a,-a],[-a,a]]`；其 margin 损失为 `2[m-2a]_+`。纯组序码
   `s1=r1=u, s2=r2=-u` 给出 `a=1`，对 `m≤2` 零损失，与内容无关。
   这形式化了“顺序码捷径”，说明该机制在 K=2 不可识别。

不验证：真实编码器/优化、全局中心 vs 每图中心、C253b 的数值分解、语义
grounding、decoder 使用或任何训练收益；这些是 §2.2.56 的 prose 边界。
-/

namespace CommonModeRegionMargin

set_option linter.unusedSectionVars false

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 区域加性共模 `c` 在分数差中抵消。 -/
theorem scoreDiff_additive_invariant (s r r' c : E) :
    ⟪s, (r + c) - (r' + c)⟫_ℝ = ⟪s, r - r'⟫_ℝ := by
  congr 1
  abel

/-- K=2 每图中心化后的分数对称性：若 `s2=-s1`、`r2=-r1`，则
`S11=S22=a`、`S12=S21=-a`。 -/
theorem twoGroup_centered_scores (s r : E) :
    ⟪s, r⟫_ℝ = ⟪(-s), (-r)⟫_ℝ ∧
    ⟪s, (-r)⟫_ℝ = ⟪(-s), r⟫_ℝ ∧
    ⟪s, (-r)⟫_ℝ = -⟪s, r⟫_ℝ := by
  constructor
  · simp
  constructor
  · simp
  · simp

/-- 二组 margin 损失（两个有序对，等权前）。 -/
noncomputable def twoGroupMargin (a m : ℝ) : ℝ :=
  max 0 (-a - a + m) + max 0 (-a - a + m)

/-- 二组 margin 损失化为 `2[m-2a]_+`。 -/
theorem twoGroupMargin_eq (a m : ℝ) :
    twoGroupMargin a m = 2 * max 0 (m - 2 * a) := by
  unfold twoGroupMargin
  have h : -a - a + m = m - 2 * a := by ring
  rw [h]
  ring

/-- 二组 margin 为零当且仅当 `2a ≥ m`。 -/
theorem twoGroupMargin_eq_zero_iff (a m : ℝ) :
    twoGroupMargin a m = 0 ↔ m ≤ 2 * a := by
  rw [twoGroupMargin_eq]
  constructor
  · intro h
    rcases mul_eq_zero.mp h with h2 | h2
    · norm_num at h2
    · have := le_max_right (0 : ℝ) (m - 2 * a)
      linarith
  · intro h
    have hle : m - 2 * a ≤ 0 := by linarith
    rw [max_eq_left hle]
    ring

/-- 纯组序码 `a=1` 在 `m≤2` 时零 margin；与内容无关。 -/
theorem orderCode_zero_margin (m : ℝ) (hm : m ≤ 2) :
    twoGroupMargin 1 m = 0 := by
  rw [twoGroupMargin_eq_zero_iff]
  linarith

/-- 若正例分数不高于负例，hinge 至少为 `m`（正间隔条件不成立）。 -/
theorem noPositiveGap_hinge_ge_m (pos neg m : ℝ) (h : pos ≤ neg) (hm : 0 ≤ m) :
    m ≤ max 0 (neg - pos + m) := by
  have hterm : m ≤ neg - pos + m := by linarith
  exact le_trans hterm (le_max_right 0 (neg - pos + m))

end CommonModeRegionMargin
