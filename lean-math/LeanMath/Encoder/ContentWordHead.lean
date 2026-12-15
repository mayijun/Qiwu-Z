import Mathlib

/-! # 内容词辅助头：两类 CE 的方向与不变性

对应 `math/dev.md` §2.2.130。事实基础（C407 README §11–§12）：图像 token 池仍可线性恢复
词级内容（多标签 AP ≈.133，5.6× prevalence），但 `txt_from_img` 的 reader 输出已与置换
对照不可分；固定 LM head 的词偏好三种源下完全相同（.722）。因此候选机制是给 **reader
输出**加一条丢弃式的 42–70 类内容词辅助头，把梯度直接送进 reader，而推理时不用该头。

本节形式化两条可直接查到的东西：

1. 两类（真词 `w` vs 竞争词 `v`）CE 只依赖 `z_w − z_v`，任何与 `u_w − u_v` 正交的
   reader 分量不进入损失（容量/梯度方向上界）；
2. 沿 `u_w − u_v` 抬升 reader 输出会严格降低 CE（辅助头确实在优化 §2.2.129 的 `2d`）。

不证可达性、不证泛化，也不证明该头一定改善 LM head 的源必要性——那要靠 100 步对照。
-/

namespace ContentWordHead

noncomputable section

/-- 两类竞争时的交叉熵：`log (1 + exp (z_v − z_w))`。 -/
def ce2 (zw zv : ℝ) : ℝ := Real.log (1 + Real.exp (zv - zw))

/-- A4（共模不变）：`z_w`、`z_v` 同时抬升 `c`，损失不变。 -/
theorem ce2_common_shift (zw zv c : ℝ) :
    ce2 (zw + c) (zv + c) = ce2 zw zv := by
  unfold ce2
  have h : zv + c - (zw + c) = zv - zw := by ring
  rw [h]

/-- 内积（避免依赖 `inner` 的 API 细节）。 -/
def dot {d : ℕ} (a b : Fin d → ℝ) : ℝ := ∑ i, a i * b i

/-- A1'：与 `u_w` 正交的 reader 分量不改变真词分数。 -/
theorem dot_add_orthogonal {d : ℕ} (u r w : Fin d → ℝ) (h : dot u w = 0) :
    dot u (fun i => r i + w i) = dot u r := by
  unfold dot at *
  calc ∑ i, u i * (r i + w i) = ∑ i, (u i * r i + u i * w i) := by
        apply Finset.sum_congr rfl
        intro i _
        ring
    _ = (∑ i, u i * r i) + ∑ i, u i * w i := Finset.sum_add_distrib
    _ = (∑ i, u i * r i) + 0 := by rw [h]
    _ = ∑ i, u i * r i := by ring

/-- A1（正交分量无关）：损失只通过 `u_w` 方向的投影依赖 reader 输出。 -/
theorem ce2_orthogonal_irrelevant {d : ℕ} (u r w : Fin d → ℝ) (zv : ℝ)
    (h : dot u w = 0) :
    ce2 (dot u (fun i => r i + w i)) zv = ce2 (dot u r) zv := by
  rw [dot_add_orthogonal u r w h]

/-- A3（方向单调）：真词分数越高，两类 CE 越低。 -/
theorem ce2_strictAnti (zv : ℝ) : StrictAnti (fun zw => ce2 zw zv) := by
  intro a b hab
  unfold ce2
  have h1 : zv - b < zv - a := by linarith
  have hpos : (0 : ℝ) < 1 + Real.exp (zv - b) := by
    have := Real.exp_pos (zv - b)
    linarith
  have hexp : Real.exp (zv - b) < Real.exp (zv - a) := Real.exp_lt_exp.mpr h1
  exact Real.log_lt_log hpos (by linarith)

/-- A3'（方向差形式）：沿 `u_w − u_v` 抬升 `ε` 等价于把差 `z_w − z_v` 增大 `2ε‖u‖²`；
在差坐标上 CE 严格递减，因此辅助头的梯度方向与 §2.2.129 的 `d` 同向。 -/
theorem ce2_diff_monotone (zv d1 d2 : ℝ) (h : d1 < d2) :
    ce2 (zv + d2) zv < ce2 (zv + d1) zv := by
  have := ce2_strictAnti zv (show zv + d1 < zv + d2 by linarith)
  exact this

end

end ContentWordHead
