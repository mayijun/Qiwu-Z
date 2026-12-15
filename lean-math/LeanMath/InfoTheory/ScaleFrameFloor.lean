import Mathlib

/-!
# 尺度不匹配强制出的正交帧残差下界（DEV §2.2.141.1 / v102）

v101 在真实特征上看到：同一个帧估计器在四个读出位置上都给"没有正交帧"，但其中
`precore` 的残差 .770 里有 .70 来自**两侧 RMS 尺度相差 3.36 倍**，而不是语义或旋转
问题。本文件把这件事写成命题，供 `model/frame_estimator.py` 的尺度诊断使用。

设 $A$ 是待对齐的关系算子、$R$ 是任何**单位范数**的帧（$\lVert R\rVert=1$），
相对残差是 $\lVert A-R\rVert/\lVert A\rVert$。记 $s=\lVert A\rVert$。

* `abs_floor`：反向三角不等式 ⇒ $\lVert A-R\rVert\ge|\lVert A\rVert-1|=|s-1|$；
* `rel_floor`：相对形式 $\lVert A-R\rVert/\lVert A\rVert\ge|s-1|/s$；
* `scaled_residual_eq`：$A=s\bullet R$ 时等号成立 ⇒ 下界**可达**，不是松界；
* `gate_blocked_by_scale`：若容差 $\tau<|s-1|/s$，则**任何**单位帧都过不了帧门——
  这类拒绝与旋转、语义、估计器都无关，只能靠尺度归一解决；
* `scaleFloor_mono`：$s$ 越接近 1，下界越小。

**边界（本文件不证）**：一般矩阵的情形是把矩阵看成 Frobenius 内积空间里的向量，
再补一条正交不变性 $\lVert XR\rVert_F=\lVert X\rVert_F$；本文件只证范数层代数核，
不涉及 SVD、谱分解或"最优正交帧"的存在性。$s$ 的可观测代理
（$\lVert Y\rVert_F/\lVert X\rVert_F$）也是诊断量，不是本文件的定理。
-/

namespace ScaleFrameFloor

/-- 纯尺度 $s$ 相对单位帧已经强制出的相对残差 $|s-1|/s$。 -/
noncomputable def scaleFloor (s : ℝ) : ℝ := |s - 1| / s

/-- 反向三角不等式：任何单位范数帧的绝对残差至少是 $|\lVert A\rVert-1|$。 -/
theorem abs_floor {E : Type*} [NormedAddCommGroup E] (A R : E) (hR : ‖R‖ = 1) :
    |‖A‖ - 1| ≤ ‖A - R‖ := by
  have h := abs_norm_sub_norm_le A R
  simpa [hR] using h

/-- 相对形式：$\lVert A-R\rVert/\lVert A\rVert\ge|s-1|/s$（$s=\lVert A\rVert>0$）。 -/
theorem rel_floor {E : Type*} [NormedAddCommGroup E] (A R : E) (hR : ‖R‖ = 1)
    (hA : 0 < ‖A‖) : scaleFloor ‖A‖ ≤ ‖A - R‖ / ‖A‖ := by
  unfold scaleFloor
  exact div_le_div_of_nonneg_right (abs_floor A R hR) (le_of_lt hA)

/-- 纯尺度关系 $A=s\bullet R$ 的相对残差恰等于下界（等号可达）。 -/
theorem scaled_residual_eq {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (R : E) (hR : ‖R‖ = 1) {s : ℝ} (hs : 0 < s) :
    ‖s • R - R‖ / ‖s • R‖ = scaleFloor s := by
  have hsub : s • R - R = (s - 1) • R := by rw [sub_smul, one_smul]
  have hnorm : ‖s • R‖ = s := by
    rw [norm_smul, hR, mul_one, Real.norm_of_nonneg (le_of_lt hs)]
  rw [hsub, hnorm, norm_smul, hR, mul_one, Real.norm_eq_abs]
  unfold scaleFloor
  rfl

/-- 尺度下界非负（$s>0$）。 -/
theorem scaleFloor_nonneg {s : ℝ} (hs : 0 < s) : 0 ≤ scaleFloor s := by
  unfold scaleFloor
  exact div_nonneg (abs_nonneg _) (le_of_lt hs)

/-- 下界为零 $\iff$ 尺度恰为 1：只有相似关系才可能被正交帧精确表示。 -/
theorem scaleFloor_eq_zero_iff {s : ℝ} (hs : 0 < s) : scaleFloor s = 0 ↔ s = 1 := by
  unfold scaleFloor
  rw [div_eq_zero_iff]
  constructor
  · rintro (h | h)
    · have : s - 1 = 0 := abs_eq_zero.mp h
      linarith
    · exact absurd h (ne_of_gt hs)
  · intro h
    left
    rw [h]
    simp

/-- **门限含义**：尺度下界超过容差时，任何单位帧都过不了帧门。 -/
theorem gate_blocked_by_scale {E : Type*} [NormedAddCommGroup E] (A R : E)
    (hR : ‖R‖ = 1) (hA : 0 < ‖A‖) {τ : ℝ} (hτ : τ < scaleFloor ‖A‖) :
    τ < ‖A - R‖ / ‖A‖ :=
  lt_of_lt_of_le hτ (rel_floor A R hR hA)

/-- 尺度在 $[1,\infty)$ 上越大，下界越大（$s\le s'$ ⇒ 下界不减）。 -/
theorem scaleFloor_mono {s s' : ℝ} (h1 : 1 ≤ s) (h2 : s ≤ s') :
    scaleFloor s ≤ scaleFloor s' := by
  have hs : 0 < s := lt_of_lt_of_le zero_lt_one h1
  have hs' : 0 < s' := lt_of_lt_of_le hs h2
  unfold scaleFloor
  rw [abs_of_nonneg (by linarith : (0 : ℝ) ≤ s - 1),
      abs_of_nonneg (by linarith : (0 : ℝ) ≤ s' - 1)]
  rw [div_le_div_iff₀ hs hs']
  nlinarith

end ScaleFrameFloor
