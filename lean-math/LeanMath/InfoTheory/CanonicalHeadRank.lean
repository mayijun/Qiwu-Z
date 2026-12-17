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

/-- C4（核逃逸 ⇒ 不可读，DEV §2.2.182）：若存在 `f` 使 `W f = 0` 而 `B f ≠ 0`，
则**不存在任何**线性读出 `r` 使 `r (W f) = B f` 逐点成立。

这就是"1024→256 的随机/JL 投影读不出 96 维规范坐标"的精确原因：目标方向逃出了 `W` 的核之外。
与 C3 合起来给出工程上可用的判据：`span(B) ⊆ row(W)` 时可读（C3 的构造），
存在核逃逸时必不可读（本条）；一般的完整充要（线性映射分解定理）本文件不形式化。 -/
theorem no_readout_when_kernel_escapes {D d k : ℕ}
    (W : (Fin D → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (B : (Fin D → ℝ) →ₗ[ℝ] (Fin k → ℝ))
    (h : ∃ f : Fin D → ℝ, W f = 0 ∧ B f ≠ 0) :
    ¬ ∃ r : (Fin d → ℝ) →ₗ[ℝ] (Fin k → ℝ), ∀ f : Fin D → ℝ, r (W f) = B f := by
  rintro ⟨r, hr⟩
  obtain ⟨f, hW, hB⟩ := h
  exact hB (by simpa [hW] using (hr f).symm)

/-- C5（完美预测恒等复现目标的读数，DEV §2.2.185）：若读出在**每一行**上都精确等于
目标 `u = T·M`，则任意配对打分函数 `s` 给出的分数向量与直接用 `u` 时完全相同，
因而 top-1 身份逐位相同。

**边界（重要，不能写成上界）**：本条只给出"精确复现 ⇒ 与目标同分"。它**不**声称
`u_self` 是任何预测器的普遍上界——预测可以降噪或重塑，实测 96 维 InfoNCE 帧在教师空间上
（.7686/.7852）就高于原始 768 维教师（.7529/.8018 的 i2t/t2i 之一侧）。
把 `u_self` 当"天花板"只在"预测不引入任何信息"的前提下成立。 -/
theorem identical_prediction_same_score {Z U ι : Type*}
    (s : U → U → ι → ℝ) (pred : Z → U) {z : Z} {u : U} (h : pred z = u) :
    (fun j => s (pred z) u j) = (fun j => s u u j) := by
  rw [h]

/-- C6（幂等拼接严格保号，DEV §2.2.185 的 `pooled_protect`）：设 `R` 幂等
（`R (R v) = R v`），拼接 `z = R x + (y - R y)` 满足 `R z = R x`。

即"被保护的那组泛函（R 的像）在拼接后**逐位不变**"，与补块 `y` 取什么无关。
数值实现对应 `_pooled_protect_split(z_head, z_core, a) = z_head @ a + z_core @ (I - a)`，
其中 `a` 是标定行上验过 `a @ a ≈ a` 的斜投影矩阵。

**边界（不声称）**：本条只保证被保护的 96 维泛函不变；其余 160 维（`I - R` 像）
完全由 `z_core` 决定，该子空间的几何与反塌缩不受保护，仍须由既有项承担
（与 C1/C2 的边界一致）。也不保证 protected 泛函**有信息**——若有信息，必须先由
`ridge(precore → u)` 之类的标定把它选出来。 -/
theorem splice_protected_component {V : Type*} [AddCommGroup V] [Module ℝ V]
    (R : V →ₗ[ℝ] V) (hR : ∀ v, R (R v) = R v) (x y : V) :
    R (R x + (y - R y)) = R x := by
  have hy : R (R y) = R y := hR y
  have hx : R (R x) = R x := hR x
  rw [map_add, hx, map_sub, hy, sub_self, add_zero]

/-!
## F1–F4：规范帧作为固定坐标接口（DEV §2.2.186）

“固定接口”限定为：给定**已经标定且不再改变**的线性目标 `B f`，存在固定线性读出
`r`，使实际 `Z` 的指定坐标（或斜投影泛函）在任意 core 支路内容下都能精确复现它。
不把 `B` 的语义正确性、跨模态对应、优化可达性或 decoder 消费当作结论。
-/

/-- F1（完整充要条件）：`B f` 能由 `W f` 经任意固定线性映射读出，
当且仅当 `ker W ≤ ker B`。等价于 `B=r∘W`，不要求 `W` 满秩、`B` 行正交或 `k≤d`；
容量上的必要条件是 `rank B ≤ rank W ≤ d`，而不是表面的 `k≤d`。 -/
theorem readable_iff_ker_le_ker {D d k : ℕ}
    (W : (Fin D → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (B : (Fin D → ℝ) →ₗ[ℝ] (Fin k → ℝ)) :
    (∃ r : (Fin d → ℝ) →ₗ[ℝ] (Fin k → ℝ), ∀ f, r (W f) = B f) ↔
      LinearMap.ker W ≤ LinearMap.ker B := by
  constructor
  · rintro ⟨r, hr⟩ f hf
    have hW : W f = 0 := LinearMap.mem_ker.mp hf
    rw [LinearMap.mem_ker, ← hr f, hW, map_zero]
  · intro hker
    let q : (Fin D → ℝ) ⧸ LinearMap.ker W →ₗ[ℝ] (Fin k → ℝ) :=
      (LinearMap.ker W).liftQ B hker
    let r0 : LinearMap.range W →ₗ[ℝ] (Fin k → ℝ) :=
      q.comp W.quotKerEquivRange.symm.toLinearMap
    obtain ⟨r, hr⟩ := r0.exists_extend
    refine ⟨r, fun f => ?_⟩
    have hf : W f ∈ LinearMap.range W := LinearMap.mem_range_self W f
    have hrf : r (W f) = r0 ⟨W f, hf⟩ := by
      simpa using DFunLike.congr_fun hr ⟨W f, hf⟩
    calc
      r (W f) = r0 ⟨W f, hf⟩ := hrf
      _ = q (W.quotKerEquivRange.symm ⟨W f, hf⟩) := rfl
      _ = q ((LinearMap.ker W).mkQ f) := by
        rw [W.quotKerEquivRange_symm_apply_image f hf]
      _ = B f := by simp [q]

/-- F2（任意 core 下逐样本精确保持）：`r(Qx)=r x` 时，无论 core 映射 `C` 是否线性、
如何混合，`z=Q(Wf)+(C(Wf)-Q(C(Wf)))` 都满足 `r z=B f`。
不要求 `Q²=Q`；幂等性只用于另证 `Qz=Qx`（见 C6）。未保护维和 decoder 输入不因此不变。 -/
theorem protected_readout_exact_for_any_core {D d k : ℕ}
    (W : (Fin D → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (B : (Fin D → ℝ) →ₗ[ℝ] (Fin k → ℝ))
    (r : (Fin d → ℝ) →ₗ[ℝ] (Fin k → ℝ)) (hr : ∀ f, r (W f) = B f)
    (Q : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (hQ : ∀ x, r (Q x) = r x)
    (C : (Fin d → ℝ) → (Fin d → ℝ)) (f : Fin D → ℝ) :
    r (Q (W f) + (C (W f) - Q (C (W f)))) = B f := by
  calc
    r (Q (W f) + (C (W f) - Q (C (W f))))
        = r (Q (W f)) + (r (C (W f)) - r (Q (C (W f)))) := by
          simp [map_add, map_sub]
    _ = r (W f) := by rw [hQ (W f), hQ (C (W f)), sub_self, add_zero]
    _ = B f := hr f

/-- F3（token→pool 交换）：任意有限 token 集 `s`、权重 `w`（含 masked mean 的
`1/count`）下，令 `xᵢ=W fᵢ`、`yᵢ` 为**任意** core 输出（可依赖整个序列、valid 与
其他 token），且 `zᵢ=Qxᵢ+(yᵢ-Qyᵢ)`，则池化后的固定读出等于 token 目标的加权和。
若损失读 cross-attn、评测读 masked mean 或 decoder 用另一组状态，本定理不覆盖。 -/
theorem protected_pool_readout_exact {D d k : ℕ} {ι : Type*} [Fintype ι]
    (s : Finset ι) (w : ι → ℝ)
    (W : (Fin D → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (B : (Fin D → ℝ) →ₗ[ℝ] (Fin k → ℝ))
    (r : (Fin d → ℝ) →ₗ[ℝ] (Fin k → ℝ)) (hr : ∀ f, r (W f) = B f)
    (Q : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (hQ : ∀ x, r (Q x) = r x)
    (f : ι → (Fin D → ℝ)) (y : ι → (Fin d → ℝ)) :
    r (∑ i ∈ s, w i • (Q (W (f i)) + (y i - Q (y i)))) =
      ∑ i ∈ s, w i • B (f i) := by
  simp only [map_sum, map_smul, map_add, map_sub, hQ, sub_self, add_zero, hr]

/-- F4（训练漂移的精确条件）：`H₀/H₁` 可以是包含 bias、LayerNorm、残差与低秩支路的
**整个实际 head**。若 `r(H₁f-H₀f)=0`，新 head 的帧读出与旧 head 相同。
初始化时 `row(W)⊇span(B)` 只给起点；训练中须冻结被保护输出或把更新投影到 `ker r`。
仅冻结矩阵若干行但保留可变 bias/归一化，不满足本前提。 -/
theorem head_drift_invisible {D d k : ℕ}
    (r : (Fin d → ℝ) →ₗ[ℝ] (Fin k → ℝ))
    (H₀ H₁ : (Fin D → ℝ) → (Fin d → ℝ))
    (h : ∀ f, r (H₁ f - H₀ f) = 0) (f : Fin D → ℝ) :
    r (H₁ f) = r (H₀ f) := by
  have hf := h f
  rw [map_sub] at hf
  exact sub_eq_zero.mp hf

/-- F5（前端漂移也必须计入）：若实际编码映射 `Eθ = Hθ ∘ Fθ`，即使 head 满足 F4，
只要 `F₁ f ≠ F₀ f`，目标 `B(F₀ f)` 与 `B(F₁ f)` 一般也不是同一个标定目标。
这里给出恒等式 `r(H₁(F₁ f)) = r(H₀(F₁ f))`；要等于旧目标 `B(F₀ f)`，还需
`r(H₀(F₁ f)-H₀(F₀ f))=0`（例如冻结前端与 `head_norm`，或证明其变化在 `ker B` 内）。 -/
theorem frontend_drift_separate {D E d k : ℕ}
    (r : (Fin d → ℝ) →ₗ[ℝ] (Fin k → ℝ))
    (H₀ H₁ : (Fin E → ℝ) → (Fin d → ℝ))
    (_F₀ F₁ : (Fin D → ℝ) → (Fin E → ℝ))
    (hH : ∀ e, r (H₁ e - H₀ e) = 0) (f : Fin D → ℝ) :
    r (H₁ (F₁ f)) = r (H₀ (F₁ f)) :=
  head_drift_invisible r H₀ H₁ hH (F₁ f)

/-- F6（旧标定目标跨更新仍精确）：若前端从 `F₀` 变为 `F₁`，且
`r(H₀(F₁ f)-H₀(F₀ f))=0`，同时 head 漂移满足 F4，则新网络对 `f` 的读出仍等于
`r(H₀(F₀ f))`。线性特例 `H₀=W`、`rW=B` 时，前端条件就是 `B(F₁ f-F₀ f)=0`。
这是逐点/逐序列前提，不能由“前端参数冻结”以外的任何全局秩条件自动推出。 -/
theorem calibrated_target_preserved_across_update {D E d k : ℕ}
    (r : (Fin d → ℝ) →ₗ[ℝ] (Fin k → ℝ))
    (H₀ H₁ : (Fin E → ℝ) → (Fin d → ℝ))
    (F₀ F₁ : (Fin D → ℝ) → (Fin E → ℝ))
    (hH : ∀ e, r (H₁ e - H₀ e) = 0)
    (hF : ∀ f, r (H₀ (F₁ f) - H₀ (F₀ f)) = 0) (f : Fin D → ℝ) :
    r (H₁ (F₁ f)) = r (H₀ (F₀ f)) := by
  rw [head_drift_invisible r H₀ H₁ hH (F₁ f)]
  have hFf := hF f
  rw [map_sub] at hFf
  exact sub_eq_zero.mp hFf

/-- F7（容量必要条件）：若 `B=r∘W`，则 `rank B ≤ rank W ≤ d`。
所以“k=96 的目标可由 256 维 Z 读出”不只是 `k≤d`，还要求 `rank B≤rank W`；
当 `W` 满秩且 `B` 行满秩时才退化为通常的 `k≤d`。本命题不保证数值条件数、
有限标定误差或跨样本泛化。 -/
theorem target_rank_le_head_rank {D d k : ℕ}
    (W : (Fin D → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (B : (Fin D → ℝ) →ₗ[ℝ] (Fin k → ℝ))
    (r : (Fin d → ℝ) →ₗ[ℝ] (Fin k → ℝ)) (hr : B = r.comp W) :
    Module.finrank ℝ (LinearMap.range B) ≤ Module.finrank ℝ (LinearMap.range W) ∧
      Module.finrank ℝ (LinearMap.range W) ≤ d := by
  constructor
  · rw [hr]
    exact finrank_le_finrank_of_rank_le_rank
      (LinearMap.lift_rank_comp_le_right W r) (Module.rank_lt_aleph0 ℝ _)
  · calc
      Module.finrank ℝ (LinearMap.range W) ≤ Module.finrank ℝ (Fin d → ℝ) :=
        Submodule.finrank_le (LinearMap.range W)
      _ = d := Module.finrank_fin_fun ℝ

end CanonicalHeadRank
