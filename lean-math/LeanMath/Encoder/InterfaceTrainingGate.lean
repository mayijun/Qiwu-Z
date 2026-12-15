import Mathlib

/-!
DEV §2.2.146：接口训练的增益门禁——先验平衡会放大 CE 指标，但不增加内容增益。

设答词位两候选 logit 的先验间隔 \(g=\ell_b-\ell_a>0\)，内容增益 \(\delta\)（只改候选 a）。
两分类 CE 对固定 \(\delta\) 的响应为 \(\delta/(1+e^{g})\)：间隔越大，同样的 \(\delta\) 引起的
CE 变化越小。所以“训练后 CE 双差变大”可以只由 \(g\) 变小造成，而不代表内容增益上升。

T1 `ceResponse_antitone`：\(\delta\ge0\) 时 \(m\mapsto\delta/(1+e^{m})\) 关于 \(m\) 单调不增。
T2 `ceResponse_zero`：\(m=0\) 时响应为 \(\delta/2\)。
T3 `ceResponse_le_half`：\(g\ge0\Rightarrow\delta/(1+e^{g})\le\delta/2\)。
T4 `alpha_ge_one_iff`：\(\alpha=\delta/g\ge1\iff\delta\ge g\)（\(g>0\)）。

⇒ 训练臂的主判据必须是 \(\delta\)（logit 差分），CE 双差只能作次要读数；否则“先验平衡”
会被误记成“内容增益”。边界：只给两分类 CE 的一阶响应形式与单调性，不含训练动力学、
不含 softmax 全词表、不证训练能抬高 \(\delta\)。
-/

namespace InterfaceTrainingGate

open Real

/-- T1：固定内容增益下，CE 响应随先验间隔单调不增。 -/
theorem ceResponse_antitone {δ : ℝ} (hδ : 0 ≤ δ) :
    Antitone (fun m : ℝ => δ / (1 + Real.exp m)) := by
  intro m1 m2 h
  have he : Real.exp m1 ≤ Real.exp m2 := Real.exp_le_exp.mpr h
  have h1 : 0 < 1 + Real.exp m1 := by positivity
  have h2 : 0 < 1 + Real.exp m2 := by positivity
  exact div_le_div_of_nonneg_left hδ h1 (by linarith)

/-- T2：间隔为零时 CE 响应恰为 δ/2。 -/
theorem ceResponse_zero (δ : ℝ) : δ / (1 + Real.exp 0) = δ / 2 := by
  norm_num

/-- T3：间隔非负时，CE 响应不超过间隔为零时的一半增益响应。 -/
theorem ceResponse_le_half {δ g : ℝ} (hδ : 0 ≤ δ) (hg : 0 ≤ g) :
    δ / (1 + Real.exp g) ≤ δ / 2 := by
  calc δ / (1 + Real.exp g) ≤ δ / (1 + Real.exp 0) := ceResponse_antitone hδ hg
    _ = δ / (1 + 1) := by norm_num
    _ = δ / 2 := by norm_num

/-- T4：内容增益比 α = δ/g 过 1 当且仅当 δ 超过先验间隔。 -/
theorem alpha_ge_one_iff {δ g : ℝ} (hg : 0 < g) : δ / g ≥ 1 ↔ δ ≥ g := by
  rw [ge_iff_le, le_div_iff₀ hg]
  constructor <;> intro h <;> linarith

/-- T5：源无关的查表式 logit 不产生内容差分（δ 恒为 0）。 -/
theorem lookup_has_no_delta {ι : Type*} (L : ι → ℝ) (i : ι) :
    (fun _ : Unit => L i) () - (fun _ : Unit => L i) () = 0 := by
  ring

end InterfaceTrainingGate
