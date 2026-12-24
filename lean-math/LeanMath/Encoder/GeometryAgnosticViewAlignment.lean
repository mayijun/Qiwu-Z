import Mathlib

/-!
# 几何无关的 good-view 通用对齐（DEV §2.2.299）

本文件形式化“不依赖离散 eye/camera embedding、可跨任意相机基线/位姿/数量”的
good-view 对齐代数核心。对象是有限世界状态集 `W`、正交帧 `Q ∈ O(k)` 与配对
平方距离目标 `pairMSE`；几何只通过单射渲染进入观测坐标，不进入世界配对 kernel。

主要结论：
1. `pairMSE_rotEmbed`：配对平方距离目标在嵌入旋转 `h ↦ Q *ᵥ h` 下不变。
2. `whitened_rotEmbed`：白化二阶 frame `Hᵀ * H = 1` 在正交旋转下不变。
3. `exists_encoder_of_injective` / `render_transport_encoder`：单射渲染只改变
   观测坐标；任意世界嵌入都可由观测侧 encoder 实现，几何/相机位置不改变世界问题。
4. `orbit_pair_alignment`：若两个观测通道的 world embedding 同属唯一极小元的
   正交轨道 `{Q h*}`，则二者只差一个与样本无关的正交旋转 `Q1 Q2ᵀ`。
5. `cross_view_gauge_unique`：白化 frame 下，跨视角同世界状态一致性
   `H * Qᵀ = H * Q'ᵀ` 强制定帧 `Q = Q'`；跨视角 good-view 配对可统一任意
   相机几何的全局规范。
6. `per_channel_gauge_witness`：无跨视角配对时，单通道目标无法定帧——`k=2`
   的恒等与 90° 旋转目标同值、frame 均为白化但 `Q1 ≠ Q2`。
7. `arbitrary_rig_pair_alignment`：对任意相机/观测条件索引类型（不要求有限、
   不含基线/位姿参数），任意两通道的 world embedding 只差一个正交旋转。

边界：只做有限维实代数。不重证论文的谱隙唯一极小元（以 `InOrbit` 假设接收），
不形式化白化矩阵存在性、有限样本噪声/统计收敛、优化动力学、连续几何空间、
学习到的跨视角 predictor 或训练收益；`IsWhitened` 采用未加权 `Hᵀ * H = 1`
（加权 `Hᵀ D H = 1` 的代数平行，未在 Lean 中重复）。
-/

namespace GeometryAgnosticViewAlignment

open Matrix

/-- 正交帧：同时显式要求左右逆，便于旋转复合与白化 frame 推导。 -/
def IsOrth {k : ℕ} (Q : Matrix (Fin k) (Fin k) ℝ) : Prop :=
  Qᵀ * Q = 1 ∧ Q * Qᵀ = 1

/-- 嵌入旋转：把每个样本的 `k` 维嵌入列向量左乘正交帧 `Q`。 -/
def rotEmbed {W : Type*} {k : ℕ} (Q : Matrix (Fin k) (Fin k) ℝ)
    (h : W → Fin k → ℝ) : W → Fin k → ℝ :=
  fun z => Q *ᵥ (h z)

/-- 行矩阵形式：`rotEmbed Q H = H * Qᵀ`。 -/
lemma rotEmbed_eq_mul_transpose {W : Type*} [Fintype W] {k : ℕ}
    (Q : Matrix (Fin k) (Fin k) ℝ) (H : Matrix W (Fin k) ℝ) :
    rotEmbed Q H = H * Qᵀ := by
  ext z r
  simp only [rotEmbed, Matrix.mul_apply, Matrix.mulVec, dotProduct,
    Matrix.transpose_apply]
  apply Finset.sum_congr rfl
  intro l _
  ring

/-- 正交映射保持内积 `⟨Qx, Qy⟩ = ⟨x, y⟩`。 -/
lemma dot_mulVec_mulVec {k : ℕ} (Q : Matrix (Fin k) (Fin k) ℝ) (hQ : IsOrth Q)
    (x y : Fin k → ℝ) :
    (Q *ᵥ x) ⬝ᵥ (Q *ᵥ y) = x ⬝ᵥ y := by
  rw [Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec, hQ.1, Matrix.vecMul_one]

/-- 旋转保持两个嵌入之间的平方距离和。 -/
lemma rotate_sub_sqnorm {k : ℕ} (Q : Matrix (Fin k) (Fin k) ℝ) (hQ : IsOrth Q)
    (v w : Fin k → ℝ) :
    ∑ r, ((Q *ᵥ v) r - (Q *ᵥ w) r) ^ 2 = ∑ r, (v r - w r) ^ 2 := by
  have hsub : Q *ᵥ v - Q *ᵥ w = Q *ᵥ (v - w) :=
    (Matrix.mulVec_sub Q v w).symm
  calc
    ∑ r, ((Q *ᵥ v) r - (Q *ᵥ w) r) ^ 2
        = (Q *ᵥ v - Q *ᵥ w) ⬝ᵥ (Q *ᵥ v - Q *ᵥ w) := by
            simp [dotProduct, pow_two, Pi.sub_apply]
    _ = (Q *ᵥ (v - w)) ⬝ᵥ (Q *ᵥ (v - w)) := by rw [hsub]
    _ = (v - w) ⬝ᵥ (v - w) := dot_mulVec_mulVec Q hQ (v - w) (v - w)
    _ = ∑ r, (v r - w r) ^ 2 := by
            simp [dotProduct, pow_two, Pi.sub_apply]

/-- 世界状态上的配对平方距离目标（good-view JEPA 的 identity-predictor 核心）。 -/
def pairMSE {W : Type*} [Fintype W] {k : ℕ}
    (π : Matrix W W ℝ) (h : W → Fin k → ℝ) : ℝ :=
  ∑ i, ∑ j, π i j * ∑ r, (h i r - h j r) ^ 2

/-- 配对平方距离目标对嵌入旋转不变。 -/
theorem pairMSE_rotEmbed {W : Type*} [Fintype W] {k : ℕ}
    (π : Matrix W W ℝ) (h : W → Fin k → ℝ)
    (Q : Matrix (Fin k) (Fin k) ℝ) (hQ : IsOrth Q) :
    pairMSE π (rotEmbed Q h) = pairMSE π h := by
  unfold pairMSE
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  dsimp only [rotEmbed]
  rw [rotate_sub_sqnorm Q hQ (h i) (h j)]

/-- 白化二阶 frame：样本嵌入矩阵的列正交 `Hᵀ * H = 1`（未加权形式）。 -/
def IsWhitened {W : Type*} [Fintype W] {k : ℕ}
    (H : Matrix W (Fin k) ℝ) : Prop :=
  Hᵀ * H = 1

/-- 正交旋转保持白化 frame。 -/
theorem whitened_rotate {W : Type*} [Fintype W] {k : ℕ}
    (H : Matrix W (Fin k) ℝ) (hH : IsWhitened H)
    (Q : Matrix (Fin k) (Fin k) ℝ) (hQ : IsOrth Q) :
    IsWhitened (H * Qᵀ) := by
  unfold IsWhitened at hH ⊢
  rw [Matrix.transpose_mul, Matrix.transpose_transpose]
  calc Q * Hᵀ * (H * Qᵀ) = Q * (Hᵀ * (H * Qᵀ)) := by rw [Matrix.mul_assoc]
    _ = Q * ((Hᵀ * H) * Qᵀ) := by rw [← Matrix.mul_assoc Hᵀ H Qᵀ]
    _ = Q * (1 * Qᵀ) := by rw [hH]
    _ = Q * Qᵀ := by rw [Matrix.one_mul]
    _ = 1 := hQ.2

/-- `whitened_rotate` 的函数形式（`rotEmbed` 约定）。 -/
theorem whitened_rotEmbed {W : Type*} [Fintype W] {k : ℕ}
    (H : Matrix W (Fin k) ℝ) (hH : IsWhitened H)
    (Q : Matrix (Fin k) (Fin k) ℝ) (hQ : IsOrth Q) :
    IsWhitened (rotEmbed Q H) := by
  rw [rotEmbed_eq_mul_transpose]
  exact whitened_rotate H hH Q hQ

/-- 两个旋转的乘积 `Q1 Q2ᵀ` 仍为正交。 -/
lemma isOrth_mul_transpose {k : ℕ}
    {Q1 Q2 : Matrix (Fin k) (Fin k) ℝ}
    (h1 : IsOrth Q1) (h2 : IsOrth Q2) :
    IsOrth (Q1 * Q2ᵀ) := by
  constructor
  · rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    calc Q2 * Q1ᵀ * (Q1 * Q2ᵀ) = Q2 * (Q1ᵀ * (Q1 * Q2ᵀ)) := by rw [Matrix.mul_assoc]
      _ = Q2 * ((Q1ᵀ * Q1) * Q2ᵀ) := by rw [← Matrix.mul_assoc Q1ᵀ Q1 Q2ᵀ]
      _ = Q2 * (1 * Q2ᵀ) := by rw [h1.1]
      _ = Q2 * Q2ᵀ := by rw [Matrix.one_mul]
      _ = 1 := h2.2
  · rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    calc Q1 * Q2ᵀ * (Q2 * Q1ᵀ) = Q1 * (Q2ᵀ * (Q2 * Q1ᵀ)) := by rw [Matrix.mul_assoc]
      _ = Q1 * ((Q2ᵀ * Q2) * Q1ᵀ) := by rw [← Matrix.mul_assoc Q2ᵀ Q2 Q1ᵀ]
      _ = Q1 * (1 * Q1ᵀ) := by rw [h2.1]
      _ = Q1 * Q1ᵀ := by rw [Matrix.one_mul]
      _ = 1 := h1.2

/-- 旋转依次作用可复合。 -/
lemma rotEmbed_comp {W : Type*} {k : ℕ}
    (A B : Matrix (Fin k) (Fin k) ℝ) (h : W → Fin k → ℝ) :
    rotEmbed (A * B) h = rotEmbed A (rotEmbed B h) := by
  funext z
  rw [rotEmbed, rotEmbed, rotEmbed]
  exact (Matrix.mulVec_mulVec (h z) A B).symm

/-- 正交旋转的逆是其转置。 -/
lemma rotEmbed_transpose_comp {W : Type*} {k : ℕ}
    (Q : Matrix (Fin k) (Fin k) ℝ) (hQ : IsOrth Q)
    (h : W → Fin k → ℝ) :
    rotEmbed Qᵀ (rotEmbed Q h) = h := by
  funext z
  rw [rotEmbed, rotEmbed]
  rw [Matrix.mulVec_mulVec (h z) Qᵀ Q, hQ.1, Matrix.one_mulVec]

/-- `h` 属于 `hstar` 的正交旋转轨道。 -/
def InOrbit {W : Type*} {k : ℕ} (hstar h : W → Fin k → ℝ) : Prop :=
  ∃ Q : Matrix (Fin k) (Fin k) ℝ, IsOrth Q ∧ h = rotEmbed Q hstar

/-- 同一轨道中的两个 world embedding 只差一个与样本无关的正交旋转。 -/
theorem orbit_pair_alignment {W : Type*} {k : ℕ}
    (hstar h1 h2 : W → Fin k → ℝ)
    (h1o : InOrbit hstar h1) (h2o : InOrbit hstar h2) :
    ∃ Q : Matrix (Fin k) (Fin k) ℝ, IsOrth Q ∧ h1 = rotEmbed Q h2 := by
  rcases h1o with ⟨Q1, hQ1, rfl⟩
  rcases h2o with ⟨Q2, hQ2, rfl⟩
  refine ⟨Q1 * Q2ᵀ, isOrth_mul_transpose hQ1 hQ2, ?_⟩
  calc
    rotEmbed Q1 hstar
        = rotEmbed Q1 (rotEmbed Q2ᵀ (rotEmbed Q2 hstar)) := by
            rw [rotEmbed_transpose_comp Q2 hQ2]
    _ = rotEmbed (Q1 * Q2ᵀ) (rotEmbed Q2 hstar) := by
            rw [rotEmbed_comp]

/-- 单射渲染只改变观测坐标：任意世界嵌入都可由观测侧 encoder 实现。 -/
theorem exists_encoder_of_injective {W X : Type*} {k : ℕ}
    (R : W → X) (hR : Function.Injective R) (H : W → Fin k → ℝ) :
    ∃ F : X → Fin k → ℝ, ∀ z : W, F (R z) = H z := by
  classical
  refine ⟨fun x => if h : ∃ z, R z = x then H (Classical.choose h) else fun _ => 0, ?_⟩
  intro z
  have h : ∃ z', R z' = R z := ⟨z, rfl⟩
  simp [h]
  have hz : Classical.choose h = z := hR (Classical.choose_spec h)
  rw [hz]

/-- 换一个单射渲染/几何，encoder 可在观测侧重新参数化而不改变世界嵌入。 -/
theorem render_transport_encoder {W X Y : Type*} {k : ℕ}
    (R : W → X) (S : W → Y) (hS : Function.Injective S)
    (F : X → Fin k → ℝ) :
    ∃ G : Y → Fin k → ℝ, ∀ z : W, G (S z) = F (R z) := by
  let H : W → Fin k → ℝ := fun z => F (R z)
  exact exists_encoder_of_injective S hS H

/-- 白化 frame 下，跨视角同世界状态一致性 `H * Qᵀ = H * Q'ᵀ` 强制 `Q = Q'`。 -/
theorem cross_view_gauge_unique {W : Type*} [Fintype W] {k : ℕ}
    (H : Matrix W (Fin k) ℝ) (hH : IsWhitened H)
    (Q Q' : Matrix (Fin k) (Fin k) ℝ)
    (hagree : H * Qᵀ = H * Q'ᵀ) :
    Q = Q' := by
  unfold IsWhitened at hH
  have hQeq : Qᵀ = Q'ᵀ := by
    calc
      Qᵀ = (1 : Matrix (Fin k) (Fin k) ℝ) * Qᵀ := by rw [Matrix.one_mul]
      _ = (Hᵀ * H) * Qᵀ := by rw [hH]
      _ = Hᵀ * (H * Qᵀ) := Matrix.mul_assoc Hᵀ H Qᵀ
      _ = Hᵀ * (H * Q'ᵀ) := by rw [hagree]
      _ = (Hᵀ * H) * Q'ᵀ := (Matrix.mul_assoc Hᵀ H Q'ᵀ).symm
      _ = (1 : Matrix (Fin k) (Fin k) ℝ) * Q'ᵀ := by rw [hH]
      _ = Q'ᵀ := by rw [Matrix.one_mul]
  have := congrArg Matrix.transpose hQeq
  simpa using this

/-- 任意观测条件/相机索引集合：两条通道的 world embedding 只差一个正交旋转；
    结论中不出现基线、位姿、相机数量或离散 eye ID 参数。 -/
theorem arbitrary_rig_pair_alignment {W : Type*} {k : ℕ} {C : Type*}
    (X : C → Type*) (R : ∀ c, W → X c)
    (F : ∀ c, X c → Fin k → ℝ)
    (hstar : W → Fin k → ℝ)
    (hmin : ∀ c, InOrbit hstar (fun z => F c (R c z)))
    (c1 c2 : C) :
    ∃ Q : Matrix (Fin k) (Fin k) ℝ, IsOrth Q ∧
      (fun z => F c1 (R c1 z)) = rotEmbed Q (fun z => F c2 (R c2 z)) := by
  exact orbit_pair_alignment hstar _ _ (hmin c1) (hmin c2)

namespace PerChannelWitness

/-- 2×2 的 90° 旋转矩阵。 -/
def rot90 : Matrix (Fin 2) (Fin 2) ℝ :=
  fun i j => if i = 0 ∧ j = 1 then -1 else if i = 1 ∧ j = 0 then 1 else 0

lemma rot90_isOrth : IsOrth rot90 := by
  constructor <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [rot90, Matrix.mul_apply, Matrix.transpose_apply]

lemma rot90_ne_one : rot90 ≠ 1 := by
  intro h
  have h01 := congrFun (congrFun h 0) 1
  simp [rot90] at h01

/-- 无跨视角配对时，单通道目标 + 白化 frame 仍有旋转自由度：
    恒等与 90° 旋转都保持目标值与白化 frame，但二者不同。 -/
theorem per_channel_gauge_witness :
    ∃ (π : Matrix (Fin 2) (Fin 2) ℝ) (H : Matrix (Fin 2) (Fin 2) ℝ)
      (Q1 Q2 : Matrix (Fin 2) (Fin 2) ℝ),
      IsOrth Q1 ∧ IsOrth Q2 ∧ Q1 ≠ Q2 ∧ IsWhitened H ∧
      pairMSE π (rotEmbed Q1 H) = pairMSE π H ∧
      pairMSE π (rotEmbed Q2 H) = pairMSE π H := by
  have hOne : IsOrth (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
    constructor <;> simp
  refine ⟨1, 1, 1, rot90, hOne, rot90_isOrth, Ne.symm rot90_ne_one, ?_, ?_, ?_⟩
  · simp [IsWhitened]
  · simpa using pairMSE_rotEmbed (W := Fin 2) (k := 2)
      (π := (1 : Matrix (Fin 2) (Fin 2) ℝ))
      (h := (1 : Matrix (Fin 2) (Fin 2) ℝ))
      (Q := (1 : Matrix (Fin 2) (Fin 2) ℝ)) hOne
  · simpa using pairMSE_rotEmbed (W := Fin 2) (k := 2)
      (π := (1 : Matrix (Fin 2) (Fin 2) ℝ))
      (h := (1 : Matrix (Fin 2) (Fin 2) ℝ))
      (Q := rot90) rot90_isOrth

end PerChannelWitness

end GeometryAgnosticViewAlignment
