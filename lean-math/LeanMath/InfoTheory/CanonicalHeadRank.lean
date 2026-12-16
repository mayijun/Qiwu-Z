import Mathlib

/-!
# 固定低维头对 z 的约束只有 k 维（DEV §2.2.179 边界 8 / C568）

动机（C568）。把规范坐标头 \(W:\mathbb R^{d}\to\mathbb R^{k}\)（\(d=256\)、\(k=96\)）**冻结**
后，损失 \(\mathcal L(z)=1-\cos(Wz,u)\) 只通过 \(Wz\) 依赖 \(z\)。于是：

1. `exists_nonzero_in_ker`：若 \(k<d\)，则 \(W\) 有非零核 —— 存在 \(z\neq0\) 使 \(Wz=0\)；
2. `loss_invariant_under_ker`：沿核方向平移 \(z\) 不改变损失 ⇒ **该方向无任何约束**
   （96 维被钉住、其余 160 维自由）。

**边界（不声称）**：这两条只说明"该损失不能防止核方向上的塌缩/漂移"，
不说明真实训练里这些方向一定塌缩（既有反塌缩项、JEPA 目标、解码器仍在约束它们），
也不说明 cos 能到多少。它排除的是"冻结头 + 余弦目标足以独立保证 z 的几何"这一种推理。
-/

namespace CanonicalHeadRank

open Module

/-- C1（非平凡核）：`k < d` 时，任何线性映射 `(Fin d → ℝ) →ₗ (Fin k → ℝ)` 都有非零核元。 -/
theorem exists_nonzero_in_ker {d k : ℕ} (h : k < d)
    (f : (Fin d → ℝ) →ₗ[ℝ] (Fin k → ℝ)) :
    ∃ z : Fin d → ℝ, z ≠ 0 ∧ f z = 0 := by
  by_contra hc
  push_neg at hc
  have hinj : Function.Injective f := by
    intro a b hab
    have hzero : f (a - b) = 0 := by simp [hab]
    by_contra hne
    exact hc (a - b) (sub_ne_zero.mpr hne) hzero
  have hle : finrank ℝ (Fin d → ℝ) ≤ finrank ℝ (Fin k → ℝ) :=
    LinearMap.finrank_le_finrank_of_injective hinj
  rw [Module.finrank_fin_fun, Module.finrank_fin_fun] at hle
  omega

/-- C2（核方向不改变损失）：`f z₁ = f z₂` 时任意只通过 `f` 依赖 `z` 的量都相同；
这里给出余弦目标所需的形式：`f (z + w) = f z` 当 `f w = 0`。 -/
theorem loss_invariant_under_ker {d k : ℕ}
    (f : (Fin d → ℝ) →ₗ[ℝ] (Fin k → ℝ)) {z w : Fin d → ℝ} (hw : f w = 0) :
    f (z + w) = f z := by
  simp [map_add, hw]

/-- C3（帧坐标在拼接码里恒定可读，DEV §2.2.180）：把 1024 维前端按
`f ↦ (g f, h f)` 压成 (k + m) 维时，**无论补块 `h` 取什么**（PCA / 随机 / 训练得到），
都存在一个线性读出 `r` 使 `r (g f, h f) = g f` 逐点成立。

⇒ "帧保持的 head 初始化"不会因为补块的选择而损失规范坐标；本命题**不**声称
补块能提供额外信息，也不涉及共享 core 之后的混合。 -/
theorem frame_coordinate_readable_whatever_complement {D k m : ℕ}
    (g : (Fin D → ℝ) →ₗ[ℝ] (Fin k → ℝ))
    (h : (Fin D → ℝ) →ₗ[ℝ] (Fin m → ℝ)) :
    ∃ r : ((Fin k → ℝ) × (Fin m → ℝ)) →ₗ[ℝ] (Fin k → ℝ),
      ∀ f : Fin D → ℝ, r (g f, h f) = g f :=
  ⟨LinearMap.fst ℝ _ _, fun _ => rfl⟩

end CanonicalHeadRank
