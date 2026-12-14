import Mathlib

/-! # 冻结文本锚 + 平衡候选：类先验逃逸的界与图像侧梯度非零

对应 `math/dev.md` §2.2.88（C329 候选）。验证三条有限代数事实：

1. **平衡二候选的 CE 下界**：同一组 logits 在 `gold=0/1` 上各出现一次时，
   平均 CE `= ½(log(1+e^{-Δ}) + log(1+e^{Δ})) ≥ log 2`，其中 `Δ = u₀ − u₁`。
   因此任何**与样本无关**的常数图像特征（只能利用类偏置）在平衡候选上
   不可能低于 `log K`（`K=2` 时 `log 2`）；这与 C317 的类均值漂移不同：
   漂移不再是降低损失的解。
2. **等 logits 取等**：`u₀ = u₁` 时平均 CE 恰为 `log 2`；此时梯度方向
   `(−½, +½)` 非零（见 3），所以均匀点不是驻点。
3. **线性无关锚行 ⇒ 图像侧梯度非零**：若候选锚行 `w_k` 线性无关、系数
   `c = p − e_y ≠ 0`，则 `Σ_k c_k • w_k ≠ 0`；`K=2`、均匀 `p`、`gold=0`
   给出见证 `−½ w₀ + ½ w₁ ≠ 0`。

不验证：真实图像特征可分、锚行在 166 类中线性无关、优化收敛、候选集平衡
的统计质量、reader/decoder 使用或跨类泛化。这些是数据门与训练门的职责。
-/

namespace FrozenAnchorCandidate

open scoped InnerProductSpace

/-- 平衡二候选（gold 各出现一次）的平均 CE 下界：`≥ log 2`。 -/
theorem balanced_two_ce_ge_log_two (u₀ u₁ : ℝ) :
    Real.log 2 ≤
      (Real.log (1 + Real.exp (u₁ - u₀)) + Real.log (1 + Real.exp (u₀ - u₁))) / 2 := by
  set d : ℝ := u₁ - u₀ with hd
  have hd₂ : u₀ - u₁ = -d := by rw [hd]; ring
  rw [hd₂]
  have hprod : (1 + Real.exp d) * (1 + Real.exp (-d))
      = 2 + (Real.exp d + (Real.exp d)⁻¹) := by
    have hneg : Real.exp (-d) = (Real.exp d)⁻¹ := Real.exp_neg d
    rw [hneg]
    field_simp
    ring
  have hge : 2 ≤ Real.exp d + (Real.exp d)⁻¹ := by
    have hid : Real.exp d + (Real.exp d)⁻¹ - 2 = (Real.exp d - 1) ^ 2 / Real.exp d := by
      field_simp
      ring
    have h0 : 0 ≤ Real.exp d + (Real.exp d)⁻¹ - 2 := by
      rw [hid]
      positivity
    linarith
  have h4 : 4 ≤ (1 + Real.exp d) * (1 + Real.exp (-d)) := by
    rw [hprod]
    linarith
  have hlog : Real.log 4 ≤ Real.log ((1 + Real.exp d) * (1 + Real.exp (-d))) :=
    Real.log_le_log (by norm_num) h4
  have hlog4 : Real.log 4 = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
    norm_num
  have hsum : Real.log (1 + Real.exp d) + Real.log (1 + Real.exp (-d))
      = Real.log ((1 + Real.exp d) * (1 + Real.exp (-d))) := by
    rw [Real.log_mul (ne_of_gt (by positivity : (0 : ℝ) < 1 + Real.exp d))
      (ne_of_gt (by positivity : (0 : ℝ) < 1 + Real.exp (-d)))]
  rw [hsum]
  linarith

/-- 等 logits 时平均 CE 恰为 `log 2`：平衡候选的等号点。 -/
theorem balanced_two_ce_eq_log_two (u : ℝ) :
    (Real.log (1 + Real.exp (u - u)) + Real.log (1 + Real.exp (u - u))) / 2
      = Real.log 2 := by
  have h : (1 : ℝ) + Real.exp (u - u) = 2 := by
    rw [show u - u = 0 by ring, Real.exp_zero]
    norm_num
  rw [h]
  ring

/-- 常数图像特征 `z` 的两个候选 logits `u_k = ⟪w_k, z⟫ / τ`：平衡 gold 下
平均 CE 仍 `≥ log 2`，与锚行和 `τ` 无关。这形式化了"类偏置逃逸被候选平衡堵死"。 -/
theorem constant_feature_balanced_ce_ge_log_two {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (w₀ w₁ z : E) (τ : ℝ) (_hτ : 0 < τ) :
    Real.log 2 ≤
      (Real.log (1 + Real.exp ((⟪w₁, z⟫_ℝ - ⟪w₀, z⟫_ℝ) / τ))
        + Real.log (1 + Real.exp ((⟪w₀, z⟫_ℝ - ⟪w₁, z⟫_ℝ) / τ))) / 2 := by
  have := balanced_two_ce_ge_log_two (⟪w₀, z⟫_ℝ / τ) (⟪w₁, z⟫_ℝ / τ)
  have e₀ : ⟪w₁, z⟫_ℝ / τ - ⟪w₀, z⟫_ℝ / τ = (⟪w₁, z⟫_ℝ - ⟪w₀, z⟫_ℝ) / τ := by ring
  have e₁ : ⟪w₀, z⟫_ℝ / τ - ⟪w₁, z⟫_ℝ / τ = (⟪w₀, z⟫_ℝ - ⟪w₁, z⟫_ℝ) / τ := by ring
  rwa [e₀, e₁] at this

/-- 线性无关族的非零线性组合：`c ≠ 0 ⇒ Σ c_k • w_k ≠ 0`。 -/
theorem row_combination_ne_zero {ι E : Type*} [Fintype ι]
    [AddCommGroup E] [Module ℝ E]
    (w : ι → E) (h : LinearIndependent ℝ w) (c : ι → ℝ) (hc : c ≠ 0) :
    (∑ k, c k • w k) ≠ 0 := by
  intro hzero
  apply hc
  funext k
  have hz : (∑ i, c i • w i) = ∑ i, (0 : ι → ℝ) i • w i := by simpa using hzero
  exact (Fintype.linearIndependent_iffₛ.mp h) c (fun _ => 0) hz k

/-- 二维见证：均匀 `p = (½,½)`、gold=0 的系数 `(−½, +½)` 非零，故图像侧
梯度方向 `−½ w₀ + ½ w₁` 在锚行线性无关时非零。 -/
theorem uniform_gradient_direction_ne_zero {E : Type*}
    [AddCommGroup E] [Module ℝ E] (w₀ w₁ : E)
    (h : LinearIndependent ℝ ![w₀, w₁]) :
    ((-1 / 2 : ℝ) • w₀ + (1 / 2 : ℝ) • w₁) ≠ 0 := by
  have hc : (![(-1 / 2 : ℝ), (1 / 2 : ℝ)] : Fin 2 → ℝ) ≠ 0 := by
    intro hc0
    have h0 := congrFun hc0 0
    norm_num at h0
  have hcomb := row_combination_ne_zero (![w₀, w₁]) h ![(-1 / 2 : ℝ), (1 / 2 : ℝ)] hc
  simpa [Fin.sum_univ_two] using hcomb

end FrozenAnchorCandidate
