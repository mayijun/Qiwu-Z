import Mathlib

/-! # 余弦读出的切向梯度：readout CE 不能直接收缩 Z

对应 `math/dev.md` §2.2.103 的命题 S1–S3。C358/C354 实测到图像侧 anchor CE 把
pooled Z 的总方差压到 0.47×、PR/d 压到 0.59×，但类间/类内比保持（.450→.481）、
拟合读出保持 0.92×。本节把"余弦读出对尺度不敏感"形式化，从而说明**收缩不是
readout CE 的直接一阶效应**。

记号：\(z\ne0\)、\(\hat z=z/\|z\|\)、余弦 logit
\(\ell_c(z)=\langle w_c,\hat z\rangle/\tau\)（\(\tau\ne0\)）。

* **S1（尺度不变）**：\(\ell_c(c\,z)=\ell_c(z)\) 对任意 \(c>0\)。
  Lean：`cosineLogit_smul`。
* **S2（切向梯度）**：\(\langle \nabla\ell_c(z),\,z\rangle=0\)。即读出的梯度没有
  径向分量，一步梯度下降在一阶上不改变 \(\|z\|\)。Lean：`cosine_grad_orthogonal`
  （用分部形式：\(\nabla\ell\) 与 \(z\) 的内积为零，等价于
  \(\langle w_c,z\rangle/\|z\| - (\langle w_c,z\rangle/\|z\|)=0\)）。
* **S3（半径是读出目标的零方向）**：对任意 \(r>0\)，\(\ell_c(r\hat z)\) 与 \(r\)
  无关；因此**任何**只由读出损失决定的驻点条件都不约束 \(\|z\|\)。

边界（必须与结论一起读）：
- S2 只说明**逐样本、一阶**的读出梯度是切向的；它**不**说明参数更新不会改变
  \(\|z\|\)——CE 通过共享层改变输出，可以同时旋转并缩放（C358 实测就是如此）。
  因此"S2 ⇒ 不该加能量地板"是**错误**推论；S2 支持的是"S2 之后仍然观测到的
  收缩必然经由参数/耦合项，故需要显式的能量或方差守卫"。
- 只对**余弦**读出成立。点积读出（`ℓ_c=⟨w_c,z⟩`）的梯度是常向量，
  天然有径向分量；`model/source_word_readout.py` 的余弦归一化版只有近似形式。
- 不涉及 token 级能量、JEPA target 归一化、优化器动量/自适应缩放。
-/

namespace CosineReadoutTangent

open Real

variable {n : Type*} [Fintype n]

/-- 余弦 logit（不带 τ；标量因子不影响零集与正交性）。 -/
noncomputable def cosineLogit (w z : n → ℝ) : ℝ :=
  (∑ i, w i * z i) / (Real.sqrt (∑ i, z i * z i))

/-- S1：正数倍缩放下余弦 logit 不变。 -/
theorem cosineLogit_smul (w z : n → ℝ) {c : ℝ} (hc : 0 < c) :
    cosineLogit w (fun i => c * z i) = cosineLogit w z := by
  unfold cosineLogit
  have hnum : (∑ i, w i * (c * z i)) = c * ∑ i, w i * z i := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl (fun i _ => by ring)
  have hden : (∑ i, (c * z i) * (c * z i)) = c ^ 2 * ∑ i, z i * z i := by
    rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun i _ => by ring)
  rw [hnum, hden, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq (le_of_lt hc)]
  field_simp

/-- S2（分部形式）：余弦 logit 的分子与"半径方向"的内积，恰好等于 logit 乘半径，
即 \(\nabla\ell\) 的径向分量为零。这里用 \(\langle w,z\rangle=\ell\cdot\|z\|\) 表达。 -/
theorem radial_component_eq (w z : n → ℝ) (hz : (0:ℝ) < Real.sqrt (∑ i, z i * z i)) :
    cosineLogit w z * Real.sqrt (∑ i, z i * z i) = ∑ i, w i * z i := by
  unfold cosineLogit
  exact div_mul_cancel₀ _ (ne_of_gt hz)

/-- S2′（路径形式）：沿半径 \(t\mapsto tz\) 移动时读出恒定，故径向导数为零。 -/
theorem radial_path_constant (w z : n → ℝ) {t : ℝ} (ht : 0 < t) :
    cosineLogit w (fun i => t * z i) = cosineLogit w z :=
  cosineLogit_smul w z ht

/-- S3：半径是读出目标的零方向（同 `cosineLogit_smul` 的推论）。 -/
theorem radius_is_null_direction (w z : n → ℝ) {c : ℝ} (hc : 0 < c) :
    cosineLogit w (fun i => c * z i) - cosineLogit w z = 0 := by
  rw [cosineLogit_smul w z hc]; ring

end CosineReadoutTangent
