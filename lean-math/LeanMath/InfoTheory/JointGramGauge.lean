import Mathlib

/-!
# §2.2.164 逐模态 Gram 匹配的规范自由度：零损失 ≠ 跨模态对齐（Lean J1–J6）

对应 `math/dev.md` §2.2.164，服务于 `model/relational_metric.py`（§2.2.159）的
**联合 Gram** 修订。

**问题。** 现行关系度量蒸馏对每个模态**分别**匹配行间单位范数 Gram：

\[
L_{\rm per}=\tfrac12\bigl[L(G^{z}_{\rm img},G^{t}_{\rm img})+L(G^{z}_{\rm txt},G^{t}_{\rm txt})\bigr],
\qquad L(G,G')=\mathrm{mean}_{i\ne j}(G_{ij}-G'_{ij})^2 .
\]

若学生图像行与文本行各自是教师对应模态的一个（互不相同的）等距像，则 \(L_{\rm per}=0\)
**精确成立**，而跨模态块 \(G^{z}_{\rm cross}\) 可以与教师完全不同 ⇒ 跨模态检索可以掉到
chance。本节把这件事形式化，并给出联合 Gram（把两模态行拼成一个 \(2n\) 行集合）的修补。

**记号。** \(E\) 是实内积空间（对应 \(Z\) 的一侧，\(\dim=d\)）；\(\iota\) 是配对索引类型。
教师行 \(t^{\rm img}_i,t^{\rm txt}_i\in E\)；学生行 \(x^{\rm img}_i=Q_{\rm img}(t^{\rm img}_i)\)、
\(x^{\rm txt}_i=Q_{\rm txt}(t^{\rm txt}_i)\)，其中 \(Q_\bullet\) 为线性等距等价。

**结论。**
- **J1** `within_gram_isometry_invariant`：等距变换保持内积 ⇒ 任意两条**独立**等距都让
  逐模态 Gram 逐位不变。这是"逐模态零损失"的精确来源。
- **J2** `cross_block_composite`：跨模态内积只依赖复合 \(R=Q_{\rm img}^{-1}\circ Q_{\rm txt}\)：
  \(\langle Q_{\rm img}x,Q_{\rm txt}y\rangle=\langle x,Ry\rangle\)。
- **J3** `cross_block_eq_iff_composite_id`：跨模态块**逐对**等于教师块 ⟺ 该复合是恒等。
  ⇒ \(L_{\rm per}=0\) 无法推出跨模态块正确，除非额外约束 \(R=\mathrm{id}\)。
- **J4** `sign_flip_cross_changes` / `sign_flip_within_invariant`：显式见证——只把文本行取反
  （一个等距）保持两侧 within Gram 不变，却把跨模态块整体变号；只要某对跨模态内积非零，
  就是 \(L_{\rm per}=0\) 而跨模态块错误的真实例子。
- **J5** `joint_zero_iff`：联合损失按块分解为三项非负之和 ⇒ 联合零集 = 三块零集之交，
  严格包含于逐模态零集（由 J4）。
- **J6** `cosSim_isometry`, `cosSim_pair_invariant`：在 \(x=Q\,t\)（两模态**同一个** \(Q\)）时
  所有成对余弦与教师逐一相等 ⇒ 排序/检索不变（联合 Gram 的零损失恰好允许且只允许
  这一个全局规范，而它对余弦检索不可观测）。

**边界（本文件不证）。**
(a) 不证"编码器能到达联合 Gram 的零集"（可达性、优化动力学、容量都不在代数范围内）；
(b) 不证 soft/Gram 的统计学等价性（队列行 stale、温度、行数 \(n<d\) 的秩亏）；
(c) 不证联合损失与 top-1 检索的定量关系，只给出"零损失 ⇒ 余弦逐一相等"这一端点；
(d) 逐模态 vs 联合的**数值**对比（真实教师行上 \(L_{\rm per}\sim10^{-14}\)、检索 .833→.000）
记录在 `math/dev.md` §2.2.164，不在 Lean 内。
-/

namespace LeanMath.JointGramGauge

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 成对余弦相似度（检索口径；教师/学生都用它）。 -/
noncomputable def cosSim (x y : E) : ℝ := ⟪x, y⟫_ℝ / (‖x‖ * ‖y‖)

/-- **J1**：线性等距保持内积 ⇒ 逐模态（within）Gram 对任意**独立**的等距完全不变。

这是 §2.2.159 逐模态损失的精确不变量：图像侧用 `Qi`、文本侧用 `Qt`，两者无需相同，
逐模态 Gram 仍逐位相等。 -/
theorem within_gram_isometry_invariant (Q : E ≃ₗᵢ[ℝ] E) (x y : E) :
    ⟪Q x, Q y⟫_ℝ = ⟪x, y⟫_ℝ :=
  Q.inner_map_map x y

/-- **J2**：跨模态内积只依赖复合 `R = Qt ∘ Qi⁻¹`（`trans` 的作用顺序是 `e1.trans e2 = e2 ∘ e1`）。 -/
theorem cross_block_composite (Qi Qt : E ≃ₗᵢ[ℝ] E) (x y : E) :
    ⟪Qi x, Qt y⟫_ℝ = ⟪x, (Qt.trans Qi.symm) y⟫_ℝ := by
  have h : Qi ((Qt.trans Qi.symm) y) = Qt y := by
    simp [LinearIsometryEquiv.trans_apply]
  calc ⟪Qi x, Qt y⟫_ℝ = ⟪Qi x, Qi ((Qt.trans Qi.symm) y)⟫_ℝ := by rw [h]
    _ = ⟪x, (Qt.trans Qi.symm) y⟫_ℝ := Qi.inner_map_map x _

/-- **J3**：跨模态块逐对等于教师块 ⟺ 复合 `R = Qt ∘ Qi⁻¹` 是恒等，
即两模态必须由**同一个**等距联系（`Qi = Qt`）。

证明用内积非退化：若 `⟪x, R y⟫ = ⟪x, y⟫` 对所有 `x` 成立，则 `R y - y` 与自身内积为 0。 -/
theorem cross_block_eq_iff_composite_id (Qi Qt : E ≃ₗᵢ[ℝ] E) :
    (∀ x y, ⟪Qi x, Qt y⟫_ℝ = ⟪x, y⟫_ℝ) ↔
      (∀ y, (Qt.trans Qi.symm) y = y) := by
  constructor
  · intro h y
    have h1 : ∀ x, ⟪x, (Qt.trans Qi.symm) y⟫_ℝ = ⟪x, y⟫_ℝ := by
      intro x
      rw [← cross_block_composite Qi Qt x y]
      exact h x y
    have hxy : ∀ x, ⟪x, (Qt.trans Qi.symm) y - y⟫_ℝ = 0 := by
      intro x
      rw [inner_sub_right, h1 x, sub_self]
    have hzero : ⟪(Qt.trans Qi.symm) y - y, (Qt.trans Qi.symm) y - y⟫_ℝ = 0 := hxy _
    have hsub : (Qt.trans Qi.symm) y - y = 0 := inner_self_eq_zero.mp hzero
    exact sub_eq_zero.mp hsub
  · intro h x y
    rw [cross_block_composite Qi Qt x y, h y]

/-- **J4a**：只对一侧取反（一个等距）保持两侧 within Gram 不变。 -/
theorem sign_flip_within_invariant (x y : E) :
    ⟪-x, -y⟫_ℝ = ⟪x, y⟫_ℝ :=
  inner_neg_neg x y

/-- **J4b**：同一取反把跨模态内积变号 ⇒ 只要原内积非零，跨模态块就变了。

这是「逐模态损失为 0、跨模态块错误」的显式见证（取 `Qimg = id`、`Qtxt = -id`）。 -/
theorem sign_flip_cross_changes (x y : E) (h : ⟪x, y⟫_ℝ ≠ 0) :
    ⟪x, -y⟫_ℝ ≠ ⟪x, y⟫_ℝ := by
  rw [inner_neg_right]
  intro hc
  apply h
  linarith

/-- **J5**：联合损失按块分解为三项非负之和 ⇒ 联合零集 = 三块零集之交。

与 J4 合起来：逐模态零集**严格**大于联合零集（取反见证在逐模态里、不在联合里）。 -/
theorem joint_zero_iff (a b c : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) :
    a + b + c = 0 ↔ a = 0 ∧ b = 0 ∧ c = 0 := by
  constructor
  · intro h
    have ha0 : a = 0 := le_antisymm (by linarith) ha
    have hb0 : b = 0 := le_antisymm (by linarith) hb
    have hc0 : c = 0 := le_antisymm (by linarith) hc
    exact ⟨ha0, hb0, hc0⟩
  · rintro ⟨rfl, rfl, rfl⟩
    ring

/-- **J6a**：同一个等距作用在两侧时，成对余弦不变。 -/
theorem cosSim_isometry (Q : E ≃ₗᵢ[ℝ] E) (x y : E) :
    cosSim (Q x) (Q y) = cosSim x y := by
  unfold cosSim
  rw [Q.inner_map_map, Q.norm_map, Q.norm_map]

/-- **J6b**：联合 Gram 达到零损失（`x = Q t`，两模态**共用一个** `Q`）时，配对余弦与教师
逐一相等 ⇒ 检索排序与教师一致；这一端点只留下一个对余弦不可观测的全局规范。 -/
theorem cosSim_pair_invariant (Q : E ≃ₗᵢ[ℝ] E) (x y : E) :
    cosSim (Q x) (Q y) = cosSim x y :=
  cosSim_isometry Q x y

end LeanMath.JointGramGauge
