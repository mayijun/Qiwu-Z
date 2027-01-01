import Mathlib
import LeanMath.Reasoning.DecoderSourceQueryReadValueResidualAlignment

/-!
# §2.2.342 Decoder 输入 Z token 残差归一化放大（QCSR-ZRA）

针对 E091 G2 失败的新诊断：D011 主内容端点 `sd_masked_z_donor_resid` 的
评测分支为 `z_donor_resid_src_no_src`（source_valid 全 false），在推理时
source cross-attention 恒等旁路；E091 的 source SCA 注意力无法直接作用于
该分支。本机制直接在 decoder 输入端对有效 token 中心化 Z 残差做死区门 +
L2 单位化后按 β 注入：`z_in = z + β δu(z)`，β=0 逐位旧路径；无新参数/键；
B=1 逐样本独立；不改 source 注意力公式、不改损失、无量化/RNG。
-/

namespace DecoderInputResidualAmplification

open Finset BigOperators
open DecoderSourceQueryReadValueResidualAlignment

noncomputable section

/-- 有效 token 的 Z 均值 `z̄`。 -/
def zMeanVec {d m : ℕ} (z : Fin m → Fin d → ℝ) (k : Fin d) : ℝ :=
  (∑ i : Fin m, z i k) / (m : ℝ)

/-- 中心化 Z token 残差 `δz_i = z_i - z̄`。 -/
def centeredZ {d m : ℕ} (z : Fin m → Fin d → ℝ) (i : Fin m)
    (k : Fin d) : ℝ :=
  z i k - zMeanVec z k

/-- decoder 输入残差注入后的 token 向量 `z_in = z + β δu(z)`。 -/
def zInjected {d m : ℕ} (z : Fin m → Fin d → ℝ) (eps β : ℝ) :
    Fin m → Fin d → ℝ :=
  fun i k => z i k + β * residualDir (centeredZ z i) eps k

/-! ### ZRA-1 中心化和与平移不变 -/

theorem centeredZ_sum_zero {d m : ℕ} (hm : 0 < m)
    (z : Fin m → Fin d → ℝ) (k : Fin d) :
    ∑ i : Fin m, centeredZ z i k = 0 := by
  have hmR : (m : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hm)
  unfold centeredZ zMeanVec
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  field_simp [hmR]
  ring

theorem zMeanVec_add_const {d m : ℕ} (hm : 0 < m)
    (z : Fin m → Fin d → ℝ) (c : Fin d → ℝ) (k : Fin d) :
    zMeanVec (fun i j => z i j + c j) k = zMeanVec z k + c k := by
  have hmR : (m : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hm)
  unfold zMeanVec
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  field_simp [hmR]

theorem centeredZ_add_const {d m : ℕ} (hm : 0 < m)
    (z : Fin m → Fin d → ℝ) (c : Fin d → ℝ) (i : Fin m) (k : Fin d) :
    centeredZ (fun a b => z a b + c b) i k = centeredZ z i k := by
  unfold centeredZ
  rw [zMeanVec_add_const hm z c k]
  ring

theorem z_residual_shift_invariant {d m : ℕ} (hm : 0 < m)
    (z : Fin m → Fin d → ℝ) (c : Fin d → ℝ) (i : Fin m) :
    centeredZ (fun a b => z a b + c b) i = centeredZ z i := by
  funext k
  exact centeredZ_add_const hm z c i k

theorem zInjected_shift_invariant {d m : ℕ} (hm : 0 < m)
    (z : Fin m → Fin d → ℝ) (c : Fin d → ℝ) (eps β : ℝ) (i : Fin m) :
    zInjected (fun a b => z a b + c b) eps β i
      = fun k => zInjected z eps β i k + c k := by
  funext k
  unfold zInjected
  rw [z_residual_shift_invariant hm z c i]
  ring

/-! ### ZRA-2 死区门与单位方向界 -/

theorem zResidualDir_norm_le_one {d : ℕ} (dz : Fin d → ℝ)
    (eps : ℝ) (heps : 0 < eps) :
    l2Sq (residualDir dz eps) ≤ 1 :=
  residualDir_norm_le_one dz eps heps

theorem constant_z_dir_zero {d : ℕ} {eps : ℝ} (heps : 0 < eps) :
    residualDir (fun _ : Fin d => (0 : ℝ)) eps = 0 :=
  constant_value_dir_zero heps

/-- 常量 Z（所有 token 相同）时中心化残差为 0，注入方向为 0，输入不变。 -/
theorem constant_z_noop {d m : ℕ} (hm : 0 < m)
    (z0 : Fin d → ℝ) (eps β : ℝ) (heps : 0 < eps) (i : Fin m) :
    zInjected (fun _ : Fin m => z0) eps β i = z0 := by
  funext k
  have hdz : centeredZ (fun _ : Fin m => z0) i
      = (fun _ : Fin d => (0 : ℝ)) := by
    funext j
    unfold centeredZ zMeanVec
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    have hmR : (m : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hm)
    field_simp [hmR]
    ring
  unfold zInjected
  rw [hdz, constant_z_dir_zero heps]
  simp

/-! ### ZRA-3 注入范数有界与 β=0 逐位回退 -/

theorem zInjected_sub_norm_le {d : ℕ} (z : Fin d → ℝ) (eps β : ℝ)
    (heps : 0 < eps) (hβ : 0 ≤ β) :
    l2Sq (fun k => zInjected (fun _ : Fin 1 => z) eps β 0 k - z k)
      ≤ β ^ 2 := by
  have hdir : l2Sq (residualDir (centeredZ (fun _ : Fin 1 => z) 0) eps)
      ≤ 1 := zResidualDir_norm_le_one _ eps heps
  -- 直接展开：zInjected - z = β · residualDir
  let u : Fin d → ℝ := residualDir (centeredZ (fun _ : Fin 1 => z) 0) eps
  have hfun : (fun k => zInjected (fun _ : Fin 1 => z) eps β 0 k - z k)
      = fun k => β * u k := by
    funext k
    unfold zInjected
    ring
  rw [hfun]
  have hsum : ∑ k : Fin d, (β * u k) ^ 2
      = β ^ 2 * l2Sq u := by
    unfold l2Sq
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    ring
  change ∑ k : Fin d, (β * u k) ^ 2 ≤ β ^ 2
  rw [hsum]
  simpa [u] using mul_le_mul_of_nonneg_left hdir (sq_nonneg β)

theorem zInjected_zero_gain {d m : ℕ} (z : Fin m → Fin d → ℝ)
    (eps : ℝ) (i : Fin m) :
    zInjected z eps 0 i = z i := by
  funext k
  unfold zInjected
  simp

theorem zInjected_zero_gain_pointwise {d m : ℕ} (z : Fin m → Fin d → ℝ)
    (eps : ℝ) (i : Fin m) (k : Fin d) :
    zInjected z eps 0 i k = z i k := by
  unfold zInjected
  simp

/-- 常量 Z 的注入方向为单位范数界内零向量：`l2Sq 0 = 0 ≤ 1`。 -/
theorem constant_z_injected_dir_nonpos {d : ℕ} (_z : Fin d → ℝ) (eps : ℝ)
    (heps : 0 < eps) :
    l2Sq (residualDir (fun _ : Fin d => (0 : ℝ)) eps) = 0 := by
  rw [constant_z_dir_zero heps]
  unfold l2Sq
  simp

end

end DecoderInputResidualAmplification
