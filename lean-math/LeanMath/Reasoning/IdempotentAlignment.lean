import Mathlib
import LeanMath.Decoder.Retraction

/-! # 训练顺序与幂等对齐（DEV）

对应 `math/dev.md` §3.20。本文件只形式化**与优化动力学无关的有限代数**，把三件事变成
可检验命题：

1. **对齐 = 幂等投影，不是恒等**（§3.20.2）。往返算子 `R = Ψ_{T→I} ∘ Ψ_{I→T}` 若幂等，
   则其像集恰是不动点集 `{z | P z = z} = range P`；`P = id` 是退化端（不过滤 nuisance），
   `P = const` 是另一退化端（塌缩）。
2. **顺序是可辨识性要求，不是偏好**（§3.20.3）。若解码器 `D` 在支撑上非单射，则存在两个
   **语义完全不同**的算子 `Ψ₁ ≠ Ψ₂` 给出逐点相同的解码输出——只经 `D` 观测的生成损失无法
   区分它们；反之 `D` 单射时可直接辨识。
3. **同模态完美重建不产生任何对齐**（§3.20.4）。两侧各自 `D∘E = id` 且残差为零，仍可让
   两个代表性不共线；有限反例，故"同模态损失全为零"不蕴含共享语义。

同时给出 `P²=P` 的两个边界条件（§3.20.5）：`id` 与常值映射都是幂等算子 ⇒ 幂等残差
`‖P(P z) − P z‖` 在该两端同时为零，因此幂等残差**不能单独**作为对齐正则，必须配秩下界
（排除 `P→0`）与 `P ≠ id`（排除不过滤）。

**不覆盖**：优化动力学、学习率/梯度/EMA、真实解码器的单射性（无法证只能测）、`P` 的
存在性、秩下界与小 batch 可估计性、真实数据分布、跨模态语义、训练收益或收敛。
`RiemannianFM.IsProjection`（[Decoder/Retraction.lean](../Decoder/Retraction.lean)）是同一
性质，本文件只把它降到不依赖赋范空间的集合层面并补上像集刻画。
-/

namespace TrainingOrderAlignment

/-! ## 1. 幂等自映射：像集 = 不动点集 -/

/-- 幂等自映射（对齐候选的全部代数内容）。`P(P z) = P z`。 -/
def IsIdempotent {Z : Type*} (P : Z → Z) : Prop := ∀ z, P (P z) = P z

/-- 与 `Decoder/Retraction.lean` 的 `RiemannianFM.IsProjection` 是同一性质；
这里去掉赋范空间前提，只保留集合层面的幂等，便于在任意 `Z` 上陈述对齐命题。 -/
theorem isIdempotent_of_isProjection {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {π : E → E} (h : RiemannianFM.IsProjection π) : IsIdempotent π := h

/-- **命题 A1（像集 = 不动点集）**：幂等算子刚好固定自己的像。
这是"往返一次之后不再变化"的精确含义，也是 §3.20 把对齐目标写成 `P²=P` 而非 `P=id`
的代数依据。 -/
theorem fixpoint_eq_range {Z : Type*} {P : Z → Z} (hP : IsIdempotent P) :
    {z : Z | P z = z} = Set.range P := by
  ext z
  simp only [Set.mem_ofPred_eq, Set.mem_range]
  constructor
  · intro hz
    exact ⟨z, hz⟩
  · rintro ⟨w, rfl⟩
    exact hP w

/-- 推论：幂等算子在像集上是恒等（`P|_range P = id`）。 -/
theorem idempotent_fixes_range {Z : Type*} {P : Z → Z} (hP : IsIdempotent P) :
    ∀ z ∈ Set.range P, P z = z := by
  rintro z ⟨w, rfl⟩
  exact hP w

/-! ## 2. 投影的复合：交换性充分条件 + 非交换反例 -/

/-- **命题 A2（复合仍是投影的充分条件）**：两个幂等投影若**逐点交换**，其复合仍幂等。
这给出一个可检查的充分条件：`I→T` 与 `T→I` 两个跨模态算子的往返只有在"先后无关"时才
天然是一个对齐投影；一般情形不成立（见下一个反例）。 -/
theorem comp_idempotent_of_commute {Z : Type*} {P Q : Z → Z}
    (hP : IsIdempotent P) (hQ : IsIdempotent Q)
    (hcomm : ∀ z, P (Q z) = Q (P z)) :
    IsIdempotent (P ∘ Q) := by
  intro z
  simp only [Function.comp_apply]
  rw [← hcomm (Q z), hP (Q (Q z)), hQ z]

/-- 投影到第二坐标：`(x, y) ↦ (x, 0)`。 -/
def projSnd : ℝ × ℝ → ℝ × ℝ := fun p => (p.1, 0)

/-- 投影到对角线：`(x, y) ↦ ((x+y)/2, (x+y)/2)`。 -/
noncomputable def projDiag : ℝ × ℝ → ℝ × ℝ := fun p => ((p.1 + p.2) / 2, (p.1 + p.2) / 2)

theorem projSnd_idempotent : IsIdempotent projSnd := by
  intro p
  ext <;> simp [projSnd]

theorem projDiag_idempotent : IsIdempotent projDiag := by
  intro p
  ext <;> simp [projDiag]

/-- **命题 A2 的否定侧**：两个幂等投影不交换时，复合**不必**幂等。
在 `(4,0)` 上 `projDiag ∘ projSnd` 一步到 `(2,2)`、两步到 `(1,1)`，往返会持续漂移。
故"往返即对齐"不是自动结论，`P²=P` 必须被显式约束或显式测量。 -/
theorem comp_projDiag_projSnd_not_idempotent :
    ¬ IsIdempotent (projDiag ∘ projSnd) := by
  intro h
  have h4 := h (4, 0)
  simp [Function.comp_apply, projSnd, projDiag, Prod.mk.injEq] at h4
  norm_num at h4

/-! ## 3. 解码器单射性决定算子可辨识性 -/

section Identifiability

variable {Z W : Type*}

/-- **命题 B（否定侧）**：若解码器 `D` 把两个不同点映到同一输出，则存在两个**不同**的算子
（常值算子 `z ↦ z₁` 与 `z ↦ z₂`）在 `D` 下的输出逐点相同。于是任何只经 `D` 观测的生成损失
对它们给出完全相同的值——在 `D` 非单射的支撑上，"生成损失下降"不能证明算子语义正确。
这就是"先建立可信解码器、再训练非恒等算子"的严格理由。 -/
theorem unidentifiable_of_decoder_not_injective [Nonempty Z] {D : Z → W} {z₁ z₂ : Z}
    (hne : z₁ ≠ z₂) (heq : D z₁ = D z₂) :
    ∃ Ψ₁ Ψ₂ : Z → Z, Ψ₁ ≠ Ψ₂ ∧ ∀ z, D (Ψ₁ z) = D (Ψ₂ z) := by
  refine ⟨fun _ => z₁, fun _ => z₂, ?_, ?_⟩
  · intro h
    have h' := congrFun h (Classical.arbitrary Z)
    exact hne h'
  · intro z
    exact heq

/-- **命题 B（肯定侧）**：`D` 单射时，两个算子只要在 `D` 下输出逐点相同就完全相同。
因此可辨识性的充要条件是解码器在支撑上单射，而不是重建权重足够大。 -/
theorem identifiable_of_decoder_injective {D : Z → W} (hD : Function.Injective D)
    {Ψ₁ Ψ₂ : Z → Z} (h : ∀ z, D (Ψ₁ z) = D (Ψ₂ z)) : Ψ₁ = Ψ₂ := by
  funext z
  exact hD (h z)

end Identifiability

/-! ## 4. 幂等残差的两端退化解 -/

/-- 常值映射是幂等算子：像集塌成一点（`P → 0` 端的类比）。 -/
theorem constant_idempotent {Z : Type*} (z₀ : Z) : IsIdempotent (fun _ => z₀) := by
  intro z
  rfl

/-- 恒等映射是幂等算子：完全不过滤（`P → id` 端）。 -/
theorem identity_idempotent {Z : Type*} : IsIdempotent (fun z : Z => z) := by
  intro z
  rfl

/-- **命题 D**：幂等残差在两端同时为零——常值映射与恒等映射都满足 `P²=P`。
因此 `‖P(P z) − P z‖` 作为对齐正则有两个平凡极小点，必须额外加
`rank(P)` 下界（排除塌缩成常值）与 `P ≠ id`（排除不过滤 nuisance）。 -/
theorem both_degenerate_ends_idempotent {Z : Type*} (z₀ : Z) :
    IsIdempotent (fun _ => z₀) ∧ IsIdempotent (fun z : Z => z) :=
  ⟨constant_idempotent z₀, identity_idempotent⟩

/-! ## 5. 同模态完美重建不产生对齐 -/

section Intramodal

/-- 单模态重建残差：`res (D (E x)) x`。`res` 取 `(a − b)` 时对应 L2/逐元素差。 -/
def reconResidual {X R : Type*} (res : X → X → R) (D E : X → X) (x : X) : R :=
  res (D (E x)) x

/-- 只要 `res` 在对角线上为零，`D = E = id` 就让任意样本的重建残差为零。 -/
theorem perfect_self_reconstruction {X R : Type*} [Zero R]
    (res : X → X → R) (hzero : ∀ x, res x x = 0) (x : X) :
    reconResidual res id id x = 0 :=
  hzero x

/-- 图像侧的代表性。 -/
def zI : Fin 2 → ℝ := ![1, 0]

/-- 文本侧的代表性。 -/
def zT : Fin 2 → ℝ := ![0, 1]

/-- 两个代表性不共线：不存在标量把 `zI` 变成 `zT`。 -/
theorem no_shared_axis : ¬ ∃ c : ℝ, c • zI = zT := by
  rintro ⟨c, hc⟩
  have h1 := congrFun hc 1
  simp [zI, zT] at h1

/-- **命题 C**：两侧各自完美自重建（残差为零），但代表性不共线——共享语义子空间为零维。
所以"同模态重建损失降到 0"不蕴含任何对齐；对齐必须由跨模态项提供，不能被重建项替代。 -/
theorem intramodal_perfect_but_unaligned :
    reconResidual (fun a b : Fin 2 → ℝ => a - b) id id zI = 0 ∧
    reconResidual (fun a b : Fin 2 → ℝ => a - b) id id zT = 0 ∧
    ¬ ∃ c : ℝ, c • zI = zT :=
  ⟨perfect_self_reconstruction _ (fun x => sub_self x) zI,
   perfect_self_reconstruction _ (fun x => sub_self x) zT,
   no_shared_axis⟩

end Intramodal

end TrainingOrderAlignment
