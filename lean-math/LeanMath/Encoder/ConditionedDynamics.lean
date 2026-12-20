import Mathlib

/-!
DEV §2.2.252：条件化初始调制与逐步递归的最小代数核心。

P1 `rollout_zero_conditions_const`：零全局条件与零逐步条件下，rollout 恒为
初始状态（要求 `M z 0 = z`、`P z 0 = z`，是零值而非零权重）。

P2 `rollout_const_of_zero_steps` / `rollout_zero_global_start`：仅全局条件时
rollout 为常值；仅逐步条件时从原状态出发。

P3 `rollout_equivariant`：若 `M`、`P` 与 `R` 交换，则复合 rollout 与 `R`
交换；`scalar_gate_modulation_equivariant` 给出标量门 + 等变 `ψ` 的充分条件；
`vector_gate_not_equivariant` 给出一般旋转下向量门逐元素乘的反例。

P4 `rollout_collapse_of_equal_conditions`：条件映射相同 ⇒ 候选未来重合；
`affine_step_separates`：线性残差 `z + B c` 在 `B c₁ ≠ B c₂` 时给出可分 witness。

P5 `modulation_norm_le` / `rollout_displacement_le`：调制位移与 H 步累积位移
的三角不等式上界（非爆炸的充分条件，不证明收敛）。

P6 `affine_gate_zero_init_deriv` / `affine_gate_nonzero_init_deriv`：零初始化
`w = 0` 时条件一阶导数为 0；非零无偏置 `w` 时零条件恒等与一阶条件梯度非零
可共存（标量 witness）。

边界：只形式化有限/抽象代数、线性等变与标量导数 witness；不证明优化收敛、
梯度方差、MLP 非线性、真实 autograd、训练收益或未来正确性。
-/

namespace ConditionedDynamics

/-- 条件化 rollout：全局条件 `cg` 调制初始状态，逐步条件 `cs n` 驱动递归。 -/
def rollout {Z Cg Cs : Type*} (M : Z → Cg → Z) (P : Z → Cs → Z)
    (z : Z) (cg : Cg) (cs : ℕ → Cs) : ℕ → Z
  | 0 => M z cg
  | n + 1 => P (rollout M P z cg cs n) (cs n)

/-- P1：零条件恒等（要求零值 `M z 0 = z`、`P z 0 = z`）。 -/
theorem rollout_zero_conditions_const {Z Cg Cs : Type*} [Zero Cg] [Zero Cs]
    (M : Z → Cg → Z) (P : Z → Cs → Z) (z : Z)
    (hM : M z 0 = z) (hP : ∀ x, P x 0 = x) :
    ∀ n, rollout M P z 0 (fun _ => 0) n = z := by
  intro n
  induction n with
  | zero => simpa [rollout] using hM
  | succ n ih =>
      simp [rollout, hP, ih]

/-- P2a：逐步条件为零时，rollout 恒等于全局调制后的初始状态。 -/
theorem rollout_const_of_zero_steps {Z Cg Cs : Type*} [Zero Cs]
    (M : Z → Cg → Z) (P : Z → Cs → Z) (z : Z) (cg : Cg)
    (hP : ∀ x, P x 0 = x) :
    ∀ n, rollout M P z cg (fun _ => 0) n = M z cg := by
  intro n
  induction n with
  | zero => rfl
  | succ n ih =>
      simp [rollout, hP, ih]

/-- P2b：全局条件为零时，rollout 从原状态出发。 -/
theorem rollout_zero_global_start {Z Cg Cs : Type*} [Zero Cg]
    (M : Z → Cg → Z) (P : Z → Cs → Z) (z : Z) (cs : ℕ → Cs)
    (hM : M z 0 = z) :
    rollout M P z 0 cs 0 = z := by
  simpa [rollout] using hM

/-- P3a：若 `M`、`P` 与 `R` 交换，则复合 rollout 与 `R` 交换。 -/
theorem rollout_equivariant {Z Cg Cs : Type*}
    (M : Z → Cg → Z) (P : Z → Cs → Z) (R : Z → Z)
    (hM : ∀ z c, M (R z) c = R (M z c))
    (hP : ∀ z c, P (R z) c = R (P z c))
    (z : Z) (cg : Cg) (cs : ℕ → Cs) :
    ∀ n, rollout M P (R z) cg cs n = R (rollout M P z cg cs n) := by
  intro n
  induction n with
  | zero => simpa [rollout] using hM z cg
  | succ n ih =>
      simp [rollout, ih, hP]

/-- 标量门调制 `z + g(c) • ψ(z)`。 -/
def scalarModulation {Z Cg : Type*} [Add Z] [SMul ℝ Z] (g : Cg → ℝ) (ψ : Z → Z)
    (z : Z) (c : Cg) : Z :=
  z + g c • ψ z

/-- P3b：标量门 + 等变 `ψ` ⇒ 调制与线性 `R` 交换。 -/
theorem scalar_gate_modulation_equivariant {Z Cg : Type*}
    [AddCommGroup Z] [Module ℝ Z]
    (R : Z →ₗ[ℝ] Z) (g : Cg → ℝ) (ψ : Z → Z)
    (hψ : ∀ z, ψ (R z) = R (ψ z)) (z : Z) (c : Cg) :
    scalarModulation g ψ (R z) c = R (scalarModulation g ψ z c) := by
  simp only [scalarModulation, hψ]
  rw [map_add, map_smul]

/-- 二维 90° 旋转。 -/
def rot90 (v : Fin 2 → ℝ) : Fin 2 → ℝ :=
  fun i => if i = 0 then -v 1 else v 0

/-- 二维逐元素乘向量门 `z + γ ⊙ z`。 -/
def vectorModulation (γ : Fin 2 → ℝ) (z : Fin 2 → ℝ) : Fin 2 → ℝ :=
  fun i => z i + γ i * z i

/-- P3c：一般旋转下，向量门逐元素乘不自动等变（2D 反例）。 -/
theorem vector_gate_not_equivariant :
    ∃ (γ z : Fin 2 → ℝ),
      vectorModulation γ (rot90 z) ≠ rot90 (vectorModulation γ z) := by
  refine ⟨fun i => if i = 0 then 1 else 2,
    fun i => if i = 0 then 1 else 0, ?_⟩
  intro h
  have h1 := congrFun h 1
  norm_num [vectorModulation, rot90] at h1

/-- P4a：两个候选的条件映射逐点相同 ⇒ rollout 逐点相同（共享未来退化）。 -/
theorem rollout_collapse_of_equal_conditions {Z Cg Cs : Type*}
    (M : Z → Cg → Z) (P : Z → Cs → Z) (z : Z)
    (cg₁ cg₂ : Cg) (cs₁ cs₂ : ℕ → Cs)
    (hM : ∀ x, M x cg₁ = M x cg₂)
    (hP : ∀ x n, P x (cs₁ n) = P x (cs₂ n)) :
    ∀ n, rollout M P z cg₁ cs₁ n = rollout M P z cg₂ cs₂ n := by
  intro n
  induction n with
  | zero => simpa [rollout] using hM z
  | succ n ih =>
      simp [rollout, ih, hP]

/-- 仿射残差步 `z + B(c)`。 -/
def affineStep {Z Cs : Type*} [AddCommGroup Z] (B : Cs → Z) (z : Z) (c : Cs) : Z :=
  z + B c

/-- P4b：线性/仿射残差在 `B c₁ ≠ B c₂` 时产生不同状态（可分 witness）。 -/
theorem affine_step_separates {Z Cs : Type*} [AddCommGroup Z]
    (B : Cs → Z) (z : Z) {c₁ c₂ : Cs} (h : B c₁ ≠ B c₂) :
    affineStep B z c₁ ≠ affineStep B z c₂ := by
  intro heq
  apply h
  exact add_left_cancel heq

/-- P5a：调制位移的范数上界。 -/
theorem modulation_norm_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (z : E) (g : ℝ) (ψ : E → E) (ρ Lψ : ℝ)
    (hg : |g| ≤ ρ) (hρ : 0 ≤ ρ) (hψ : ‖ψ z‖ ≤ Lψ * ‖z‖) :
    ‖z + g • ψ z - z‖ ≤ ρ * Lψ * ‖z‖ := by
  have hz : z + g • ψ z - z = g • ψ z := by abel
  rw [hz, norm_smul, Real.norm_eq_abs]
  calc |g| * ‖ψ z‖ ≤ ρ * (Lψ * ‖z‖) :=
        mul_le_mul hg hψ (norm_nonneg _) hρ
    _ = ρ * Lψ * ‖z‖ := by ring

/-- P5b：调制后的状态范数上界。 -/
theorem modulation_state_norm_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (z : E) (g : ℝ) (ψ : E → E) (ρ Lψ : ℝ)
    (hg : |g| ≤ ρ) (hρ : 0 ≤ ρ) (hψ : ‖ψ z‖ ≤ Lψ * ‖z‖) :
    ‖z + g • ψ z‖ ≤ (1 + ρ * Lψ) * ‖z‖ := by
  calc ‖z + g • ψ z‖ ≤ ‖z‖ + ‖g • ψ z‖ := norm_add_le _ _
    _ = ‖z‖ + |g| * ‖ψ z‖ := by rw [norm_smul, Real.norm_eq_abs]
    _ ≤ ‖z‖ + ρ * (Lψ * ‖z‖) := by
        gcongr
    _ = (1 + ρ * Lψ) * ‖z‖ := by ring

/-- P5c：若每步位移不超过 `η`，则 H 步累积位移不超过 `H * η`。 -/
theorem rollout_displacement_le {E : Type*} [NormedAddCommGroup E]
    (z : ℕ → E) (η : ℝ)
    (hstep : ∀ n, ‖z (n + 1) - z n‖ ≤ η) :
    ∀ n, ‖z n - z 0‖ ≤ (n : ℝ) * η := by
  intro n
  induction n with
  | zero => simp
  | succ n ih =>
      have hsplit : z (n + 1) - z 0 = (z (n + 1) - z n) + (z n - z 0) := by abel
      rw [hsplit]
      calc ‖(z (n + 1) - z n) + (z n - z 0)‖
          ≤ ‖z (n + 1) - z n‖ + ‖z n - z 0‖ := norm_add_le _ _
        _ ≤ η + (n : ℝ) * η := add_le_add (hstep n) ih
        _ = ((n + 1 : ℕ) : ℝ) * η := by
            push_cast
            ring

/-- 标量仿射门 `z + w * c`（P6 的标量 witness）。 -/
def affineGate (w z c : ℝ) : ℝ := z + w * c

/-- P6a：零初始化 `w = 0` 时，条件一阶导数为 0。 -/
theorem affine_gate_zero_init_deriv (z c : ℝ) :
    HasDerivAt (fun x : ℝ => affineGate 0 z x) 0 c := by
  have h : (fun x : ℝ => affineGate 0 z x) = fun _ => z := by
    funext x
    simp [affineGate]
  rw [h]
  exact hasDerivAt_const (x := c) (c := z)

/-- P6b：非零无偏置 `w` 时，零条件恒等且一阶条件导数为 `w`。 -/
theorem affine_gate_nonzero_init_deriv (w z c : ℝ) :
    HasDerivAt (fun x : ℝ => affineGate w z x) w c := by
  have h : HasDerivAt (fun x : ℝ => z + w * x) (0 + w * 1) c :=
    (hasDerivAt_const (x := c) (c := z)).add ((hasDerivAt_id c).const_mul w)
  simpa [affineGate] using h

/-- P6c：非零无偏置 `w` 仍满足零条件恒等 `affineGate w z 0 = z`。 -/
theorem affine_gate_nonzero_init_zero_value (w z : ℝ) :
    affineGate w z 0 = z := by
  simp [affineGate]

end ConditionedDynamics
