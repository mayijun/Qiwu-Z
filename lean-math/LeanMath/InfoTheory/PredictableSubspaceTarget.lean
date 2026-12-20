import Mathlib

/-!
# 可预测子空间对齐目标（PSA）：只约束教师跨模态共享投影（DEV §2.2.256）

对应 `math/dev.md` §2.2.256。C784 的只读审计显示：当前 full-teacher RTA 目标
`g = LN(pool Rᵀ)` 中，top-k 教师 CCA 共享子空间只占 text 能量约 .37–.40，
private residual 占约 .60–.63；RTA 的 MSE 有 80–84% 落在 private residual，
而 private residual 的跨模态可预测性仅约 2–4%。因此把语义对齐目标限制到
固定的教师共享子空间：

`L_PSA = 1/2 * (‖P_i (z_i - g_i)‖² + ‖P_t (z_t - g_t)‖²)`，

其中 `P_m = Q_m Q_mᵀ` 是固定正交投影（`P_m² = P_m`、`P_mᵀ = P_m`）。

本文件形式化有限维内积空间中的核心代数命题：

- `proj_orthogonal`：`⟪P x, x - P x⟫ = 0`；
- `pythagoras_proj`：`‖x‖² = ‖P x‖² + ‖x - P x‖²`；
- `psaRes_zero_iff` / `psaLoss_eq_zero_iff`：零点集是共享投影匹配；
- `psa_invariant_private_z` / `psa_invariant_private_z_smul` / `psa_invariant_private_g`：
  private 方向上的平移不改变损失；
- `psa_grad_orthogonal_private`：梯度与 private 方向正交（private 方向 RTA 梯度为 0）；
- `psa_cross_modal_bound`：共享误差的跨模态三角界；
- `psaRes_le_full`：投影不会放大残差平方范数。

**边界（本文件不证）**：不证 CCA 子空间的统计最优性/样本量、不证 top-1 检索或
G5/G4/G1 指标、不证优化收敛或端到端训练收益；`P_m` 由离线教师标定给定，
`k` 的选择是标定量而非定理；PSA-proj 不主动把 Z 的 private 分量压零
（那是 PSA-remove 的另一目标）。
-/

namespace PredictableSubspaceTarget

open scoped InnerProductSpace

noncomputable section

variable {E : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 正交投影 `P` 的像与核分解：`P x` 与 `x - P x` 正交。 -/
theorem proj_orthogonal (P : E →L[ℝ] E)
    (hidem : ∀ x, P (P x) = P x)
    (hsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ) (x : E) :
    ⟪P x, x - P x⟫_ℝ = 0 := by
  have hfix : ⟪P x, P x⟫_ℝ = ⟪x, P x⟫_ℝ := by
    calc
      ⟪P x, P x⟫_ℝ = ⟪x, P (P x)⟫_ℝ := by rw [hsym x (P x)]
      _ = ⟪x, P x⟫_ℝ := by rw [hidem x]
  have hxx : ⟪P x, x⟫_ℝ = ⟪P x, P x⟫_ℝ := by
    calc
      ⟪P x, x⟫_ℝ = ⟪x, P x⟫_ℝ := real_inner_comm x (P x)
      _ = ⟪P x, P x⟫_ℝ := hfix.symm
  rw [inner_sub_right, hxx, sub_self]

/-- 正交投影的 Pythagoras 分解。 -/
theorem pythagoras_proj (P : E →L[ℝ] E)
    (hidem : ∀ x, P (P x) = P x)
    (hsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ) (x : E) :
    ‖x‖ ^ 2 = ‖P x‖ ^ 2 + ‖x - P x‖ ^ 2 := by
  have hsplit : x = P x + (x - P x) := by abel
  have horth : ⟪P x, x - P x⟫_ℝ = 0 := proj_orthogonal P hidem hsym x
  calc
    ‖x‖ ^ 2 = ‖P x + (x - P x)‖ ^ 2 := by
      conv_lhs => rw [hsplit]
    _ = ‖P x‖ ^ 2 + ‖x - P x‖ ^ 2 := by
      simpa [sq] using norm_add_sq_eq_norm_sq_add_norm_sq_real horth

/-- 正交投影不放大残差平方范数。 -/
theorem psaRes_le_full (P : E →L[ℝ] E)
    (hidem : ∀ x, P (P x) = P x)
    (hsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ) (x : E) :
    ‖P x‖ ^ 2 ≤ ‖x‖ ^ 2 := by
  have h := pythagoras_proj P hidem hsym x
  have hnn : 0 ≤ ‖x - P x‖ ^ 2 := sq_nonneg _
  linarith

/-- PSA 的逐模态共享残差。 -/
def psaRes (P : E →L[ℝ] E) (z g : E) : ℝ :=
  ‖P (z - g)‖ ^ 2

/-- 共享残差为零当且仅当共享投影匹配 `P z = P g`。 -/
theorem psaRes_zero_iff (P : E →L[ℝ] E) (z g : E) :
    psaRes P z g = 0 ↔ P z = P g := by
  unfold psaRes
  rw [sq_eq_zero_iff, norm_eq_zero, map_sub]
  constructor
  · intro h
    exact sub_eq_zero.mp h
  · intro h
    exact sub_eq_zero.mpr h

/-- private 残差 `δ`（`P δ = 0`）加到 Z 上不改变共享残差。 -/
theorem psa_invariant_private_z (P : E →L[ℝ] E) (z g δ : E)
    (hδ : P δ = 0) :
    P (z + δ - g) = P (z - g) := by
  calc
    P (z + δ - g) = P (z + δ) - P g := by rw [map_sub]
    _ = (P z + P δ) - P g := by rw [map_add]
    _ = (P z + 0) - P g := by rw [hδ]
    _ = P z - P g := by rw [add_zero]
    _ = P (z - g) := by rw [map_sub]

/-- 任意实数倍 private 扰动同样不改变共享残差（方向导数/梯度在 private 方向为 0）。 -/
theorem psa_invariant_private_z_smul (P : E →L[ℝ] E) (z g δ : E)
    (hδ : P δ = 0) (t : ℝ) :
    P (z + t • δ - g) = P (z - g) := by
  have ht : P (t • δ) = 0 := by
    rw [map_smul, hδ, smul_zero]
  calc
    P (z + t • δ - g) = P (z + t • δ) - P g := by rw [map_sub]
    _ = (P z + P (t • δ)) - P g := by rw [map_add]
    _ = (P z + 0) - P g := by rw [ht]
    _ = P z - P g := by rw [add_zero]
    _ = P (z - g) := by rw [map_sub]

/-- 教师 private 扰动 `δ`（`P δ = 0`）不改变目标。 -/
theorem psa_invariant_private_g (P : E →L[ℝ] E) (z g δ : E)
    (hδ : P δ = 0) :
    P (z - (g + δ)) = P (z - g) := by
  calc
    P (z - (g + δ)) = P z - P (g + δ) := by rw [map_sub]
    _ = P z - (P g + P δ) := by rw [map_add]
    _ = P z - (P g + 0) := by rw [hδ]
    _ = P z - P g := by rw [add_zero]
    _ = P (z - g) := by rw [map_sub]

/-- 梯度（`P (z - g)`）与任意 private 方向 `v` 正交。 -/
theorem psa_grad_orthogonal_private (P : E →L[ℝ] E)
    (hsym : ∀ x y, ⟪P x, y⟫_ℝ = ⟪x, P y⟫_ℝ) (z g v : E)
    (hv : P v = 0) :
    ⟪P (z - g), v⟫_ℝ = 0 := by
  rw [hsym (z - g) v, hv, inner_zero_right]

/-- 梯度的像仍在共享子空间内（幂等投影）。 -/
theorem psa_grad_in_shared (P : E →L[ℝ] E)
    (hidem : ∀ x, P (P x) = P x) (z g : E) :
    P (P (z - g)) = P (z - g) :=
  hidem (z - g)

/-- 两侧共享误差的跨模态三角界。 -/
theorem psa_cross_modal_bound (P₁ P₂ : E →L[ℝ] E)
    (z₁ g₁ z₂ g₂ : E) {ε₁ ε₂ : ℝ}
    (h₁ : ‖P₁ (z₁ - g₁)‖ ≤ ε₁)
    (h₂ : ‖P₂ (z₂ - g₂)‖ ≤ ε₂) :
    ‖P₁ z₁ - P₂ z₂‖ ≤ ‖P₁ g₁ - P₂ g₂‖ + ε₁ + ε₂ := by
  have hsplit : P₁ z₁ - P₂ z₂ =
      (P₁ z₁ - P₁ g₁) + (P₁ g₁ - P₂ g₂) + (P₂ g₂ - P₂ z₂) := by abel
  have hterm1 : P₁ z₁ - P₁ g₁ = P₁ (z₁ - g₁) := by rw [map_sub]
  have hterm3 : P₂ g₂ - P₂ z₂ = -(P₂ (z₂ - g₂)) := by
    rw [map_sub]
    abel
  have htri₁ := norm_add_le
    ((P₁ z₁ - P₁ g₁) + (P₁ g₁ - P₂ g₂)) (P₂ g₂ - P₂ z₂)
  have htri₂ := norm_add_le (P₁ z₁ - P₁ g₁) (P₁ g₁ - P₂ g₂)
  rw [hsplit]
  have h3 : ‖P₂ g₂ - P₂ z₂‖ = ‖P₂ (z₂ - g₂)‖ := by
    rw [hterm3, norm_neg]
  have h1 : ‖P₁ z₁ - P₁ g₁‖ = ‖P₁ (z₁ - g₁)‖ := by rw [hterm1]
  calc
    ‖(P₁ z₁ - P₁ g₁) + (P₁ g₁ - P₂ g₂) + (P₂ g₂ - P₂ z₂)‖
        ≤ ‖(P₁ z₁ - P₁ g₁) + (P₁ g₁ - P₂ g₂)‖ + ‖P₂ g₂ - P₂ z₂‖ := htri₁
    _ ≤ (‖P₁ z₁ - P₁ g₁‖ + ‖P₁ g₁ - P₂ g₂‖) + ‖P₂ g₂ - P₂ z₂‖ := by
      linarith [htri₂]
    _ = ‖P₁ (z₁ - g₁)‖ + ‖P₁ g₁ - P₂ g₂‖ + ‖P₂ (z₂ - g₂)‖ := by
      rw [h1, h3]
    _ ≤ ε₁ + ‖P₁ g₁ - P₂ g₂‖ + ε₂ := by linarith
    _ = ‖P₁ g₁ - P₂ g₂‖ + ε₁ + ε₂ := by ring

/-- 两模态 PSA 损失。 -/
def psaLoss (P₁ P₂ : E →L[ℝ] E) (z₁ g₁ z₂ g₂ : E) : ℝ :=
  (1 / 2 : ℝ) * (‖P₁ (z₁ - g₁)‖ ^ 2 + ‖P₂ (z₂ - g₂)‖ ^ 2)

theorem psaLoss_nonneg (P₁ P₂ : E →L[ℝ] E) (z₁ g₁ z₂ g₂ : E) :
    0 ≤ psaLoss P₁ P₂ z₁ g₁ z₂ g₂ := by
  unfold psaLoss
  have h1 : 0 ≤ ‖P₁ (z₁ - g₁)‖ ^ 2 := sq_nonneg _
  have h2 : 0 ≤ ‖P₂ (z₂ - g₂)‖ ^ 2 := sq_nonneg _
  exact mul_nonneg (by norm_num) (add_nonneg h1 h2)

/-- 两模态 PSA 损失为零当且仅当两侧共享投影都匹配。 -/
theorem psaLoss_eq_zero_iff (P₁ P₂ : E →L[ℝ] E) (z₁ g₁ z₂ g₂ : E) :
    psaLoss P₁ P₂ z₁ g₁ z₂ g₂ = 0 ↔
      P₁ z₁ = P₁ g₁ ∧ P₂ z₂ = P₂ g₂ := by
  unfold psaLoss
  have h1 : 0 ≤ ‖P₁ (z₁ - g₁)‖ ^ 2 := sq_nonneg _
  have h2 : 0 ≤ ‖P₂ (z₂ - g₂)‖ ^ 2 := sq_nonneg _
  constructor
  · intro h
    have hsum : ‖P₁ (z₁ - g₁)‖ ^ 2 + ‖P₂ (z₂ - g₂)‖ ^ 2 = 0 := by
      have hhalf : (1 / 2 : ℝ) ≠ 0 := by norm_num
      exact (mul_eq_zero.mp h).resolve_left hhalf
    have h1z : ‖P₁ (z₁ - g₁)‖ ^ 2 = 0 := by linarith
    have h2z : ‖P₂ (z₂ - g₂)‖ ^ 2 = 0 := by linarith
    exact ⟨(psaRes_zero_iff P₁ z₁ g₁).mp h1z,
      (psaRes_zero_iff P₂ z₂ g₂).mp h2z⟩
  · intro ⟨h1z, h2z⟩
    have h1' : ‖P₁ (z₁ - g₁)‖ ^ 2 = 0 :=
      (psaRes_zero_iff P₁ z₁ g₁).mpr h1z
    have h2' : ‖P₂ (z₂ - g₂)‖ ^ 2 = 0 :=
      (psaRes_zero_iff P₂ z₂ g₂).mpr h2z
    rw [h1', h2']
    ring

end

end PredictableSubspaceTarget
