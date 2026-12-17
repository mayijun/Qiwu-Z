import Mathlib
import LeanMath.InfoTheory.TimeWeightedRidge

/-!
# 时间耦合 Ridge：联合正规方程与两块显式解（DEV）

一般时长 `T` 的目标为

```
Σ_t (w_tᵀ G_t w_t - 2 h_tᵀ w_t + λ_t ‖w_t‖²)
+ β Σ_{t<T-1} ‖w_{t+1}-w_t‖² + const,
```

其内部时刻正规方程为
`G_t w_t - h_t + λ_t w_t + β(2w_t-w_{t-1}-w_{t+1})=0`，
端点只含一个邻居。本文件证明：

1. `jointEnergy_beta_zero` / `joint_beta_zero_uncoupled`：β=0 时退回逐时刻 Ridge；
2. `twoTimeQuad`：两块一般 Gram/右端的标量二次型，系数 `g0,g1≥0`；
3. `twoTime_normal_left/right`：显式解满足耦合方程；
4. `twoTime_det_pos`：`λ0,λ1>0`、`β≥0` 时 `A0*A1-β²>0`；
5. `twoTime_min_of_normal` / `twoTime_unique_of_normal`：正规方程解全局最小且唯一；
6. `twoTime_explicit_unique`：任意解都等于行列式显式公式；
7. `temporalQuad_expand` / `temporalQuad_min_of_variational` /
   `temporalQuad_unique_of_variational`：任意有限 `T` 的精确平方展开，以及任意
   变分驻点的全局最优性和同值唯一性；
8. `transitionPair_normal_forms` / `transition_a_one_reduces_to_smooth`：标量转移
   `w1-a*w0` 的系数与 `a=1` 退化；
9. `temporalMatrix_posDef` / `temporalVariational_exists` /
   `temporalQuad_exists_unique_min`：一般 `T` 的标量联合 Hessian 正定、正规方程
   可解，因而存在唯一全局最小状态；
10. `blockAop_surjective` / `blockTemporalQuad_shift` /
    `blockTemporalQuad_exists_unique_min` /
    `ridgeBlockTemporalQuad_exists_unique_min`：一般 `d` 维块状态的块算子可逆、
    沿驻点的精确能量差及唯一全局最小；`Q_t` 可直接取 `G_t+λ_tI`。

多输出 `k` 列分别应用同一个块定理；本文件没有另立矩阵 `W : Fin T → Matrix d k`
的整体定理。一般 `T` 的可执行三对角求解器、一般转移矩阵 `A_t`、Kalman 滤波、
稳定性、时间统计有效性、在线恢复和实际收益均未形式化。
-/

namespace TemporalJointRidge

open BigOperators Finset

noncomputable section

variable {T n : ℕ}

/-- 标量时间状态。 -/
abbrev State (T : ℕ) := Fin T → ℝ

/-- 第 `t` 个时刻的数据 Gram（标量状态）。 -/
def dataGram (X : Fin T → Matrix (Fin n) (Fin 1) ℝ) (t : Fin T) : ℝ :=
  (X t).transpose * (X t) |>.trace

/-- 第 `t` 个时刻的右端。 -/
def dataRhs (X : Fin T → Matrix (Fin n) (Fin 1) ℝ)
    (Y : Fin T → Matrix (Fin n) (Fin 1) ℝ) (t : Fin T) : ℝ :=
  ((X t).transpose * (Y t)) 0 0

/-- 差分的左端点。 -/
def diffLeft (t : Fin (T - 1)) : Fin T :=
  ⟨t.val, by have := t.isLt; omega⟩

/-- 差分的右端点。 -/
def diffRight (t : Fin (T - 1)) : Fin T :=
  ⟨t.val + 1, by have := t.isLt; omega⟩

/-- 相邻差分。 -/
def diffAt (w : State T) (t : Fin (T - 1)) : ℝ :=
  w (diffRight t) - w (diffLeft t)

/-- 逐时刻 Ridge 数据能量。 -/
def ridgeEnergy (X : Fin T → Matrix (Fin n) (Fin 1) ℝ)
    (Y : Fin T → Matrix (Fin n) (Fin 1) ℝ)
    (lam : Fin T → ℝ) (w : State T) : ℝ :=
  ∑ t : Fin T, ((∑ i : Fin n, (X t i 0 * w t - Y t i 0) ^ 2)
    + lam t * w t ^ 2)

/-- 相邻平滑能量。 -/
def smoothEnergy (β : ℝ) (w : State T) : ℝ :=
  ∑ t : Fin (T - 1), β * diffAt w t ^ 2

/-- 联合目标。 -/
def jointEnergy (X : Fin T → Matrix (Fin n) (Fin 1) ℝ)
    (Y : Fin T → Matrix (Fin n) (Fin 1) ℝ)
    (lam : Fin T → ℝ) (β : ℝ) (w : State T) : ℝ :=
  ridgeEnergy X Y lam w + smoothEnergy β w

theorem smoothEnergy_zero_beta (w : State T) : smoothEnergy 0 w = 0 := by
  simp [smoothEnergy]

theorem jointEnergy_beta_zero
    (X : Fin T → Matrix (Fin n) (Fin 1) ℝ)
    (Y : Fin T → Matrix (Fin n) (Fin 1) ℝ)
    (lam : Fin T → ℝ) (w : State T) :
    jointEnergy X Y lam 0 w = ridgeEnergy X Y lam w := by
  rw [jointEnergy, smoothEnergy_zero_beta, add_zero]

theorem joint_beta_zero_uncoupled
    (X : Fin T → Matrix (Fin n) (Fin 1) ℝ)
    (Y : Fin T → Matrix (Fin n) (Fin 1) ℝ)
    (lam : Fin T → ℝ) (wstar w : State T)
    (h : ∀ t (v : ℝ),
      (∑ i : Fin n, (X t i 0 * wstar t - Y t i 0) ^ 2) + lam t * wstar t ^ 2
      ≤ (∑ i : Fin n, (X t i 0 * v - Y t i 0) ^ 2) + lam t * v ^ 2) :
    jointEnergy X Y lam 0 wstar ≤ jointEnergy X Y lam 0 w := by
  rw [jointEnergy_beta_zero, jointEnergy_beta_zero, ridgeEnergy, ridgeEnergy]
  exact Finset.sum_le_sum (fun t _ => h t (w t))

/-! ## 两块联合系统 -/

/-- 省略与参数无关的 `YᵀY` 常数后，两块目标的二次型。 -/
def twoTimeQuad (g0 g1 h0 h1 l0 l1 β w0 w1 : ℝ) : ℝ :=
  g0 * w0 ^ 2 - 2 * h0 * w0 + l0 * w0 ^ 2
    + g1 * w1 ^ 2 - 2 * h1 * w1 + l1 * w1 ^ 2
    + β * (w1 - w0) ^ 2

/-- 块对角数据项加平滑后的两个对角系数。 -/
def a0 (g0 l0 β : ℝ) : ℝ := g0 + l0 + β
def a1 (g1 l1 β : ℝ) : ℝ := g1 + l1 + β
def det2 (g0 g1 l0 l1 β : ℝ) : ℝ := a0 g0 l0 β * a1 g1 l1 β - β ^ 2

/-- 第一块正规方程。 -/
def normal0 (g0 h0 l0 β w0 w1 : ℝ) : Prop :=
  a0 g0 l0 β * w0 - β * w1 = h0

/-- 第二块正规方程。 -/
def normal1 (g1 h1 l1 β w0 w1 : ℝ) : Prop :=
  -β * w0 + a1 g1 l1 β * w1 = h1

theorem twoTime_det_pos {g0 g1 l0 l1 β : ℝ}
    (hg0 : 0 ≤ g0) (hg1 : 0 ≤ g1) (hl0 : 0 < l0) (hl1 : 0 < l1)
    (hβ : 0 ≤ β) : 0 < det2 g0 g1 l0 l1 β := by
  have ha0 : β < a0 g0 l0 β := by dsimp [a0]; nlinarith
  have ha1 : β < a1 g1 l1 β := by dsimp [a1]; nlinarith
  have hp0 : 0 < a0 g0 l0 β := by nlinarith
  have hp1 : 0 < a1 g1 l1 β := by nlinarith
  have hprod : a0 g0 l0 β * a1 g1 l1 β > β * β := by
    calc
      a0 g0 l0 β * a1 g1 l1 β > β * a1 g1 l1 β :=
        mul_lt_mul_of_pos_right ha0 hp1
      _ ≥ β * β := mul_le_mul_of_nonneg_left ha1.le hβ
  have hβ2 : β * β = β ^ 2 := by ring
  dsimp [det2]
  nlinarith

/-- Schur 消元后的显式两块解。 -/
def twoTimeW0 (g0 g1 h0 h1 l0 l1 β : ℝ) : ℝ :=
  (a1 g1 l1 β * h0 + β * h1) / det2 g0 g1 l0 l1 β

def twoTimeW1 (g0 g1 h0 h1 l0 l1 β : ℝ) : ℝ :=
  (β * h0 + a0 g0 l0 β * h1) / det2 g0 g1 l0 l1 β

theorem twoTime_normal_left {g0 g1 h0 h1 l0 l1 β : ℝ}
    (hg0 : 0 ≤ g0) (hg1 : 0 ≤ g1) (hl0 : 0 < l0) (hl1 : 0 < l1)
    (hβ : 0 ≤ β) :
    normal0 g0 h0 l0 β (twoTimeW0 g0 g1 h0 h1 l0 l1 β)
      (twoTimeW1 g0 g1 h0 h1 l0 l1 β) := by
  have hD : det2 g0 g1 l0 l1 β ≠ 0 :=
    ne_of_gt (twoTime_det_pos hg0 hg1 hl0 hl1 hβ)
  have helim0 : det2 g0 g1 l0 l1 β * twoTimeW0 g0 g1 h0 h1 l0 l1 β
      = a1 g1 l1 β * h0 + β * h1 := by
    rw [twoTimeW0]
    field_simp [hD]
  have helim1 : det2 g0 g1 l0 l1 β * twoTimeW1 g0 g1 h0 h1 l0 l1 β
      = β * h0 + a0 g0 l0 β * h1 := by
    rw [twoTimeW1]
    field_simp [hD]
  have hDexp : det2 g0 g1 l0 l1 β
      = a0 g0 l0 β * a1 g1 l1 β - β ^ 2 := rfl
  rw [normal0]
  apply (mul_right_inj' hD).mp
  calc
    det2 g0 g1 l0 l1 β *
        (a0 g0 l0 β * twoTimeW0 g0 g1 h0 h1 l0 l1 β
          - β * twoTimeW1 g0 g1 h0 h1 l0 l1 β)
        = a0 g0 l0 β * (det2 g0 g1 l0 l1 β * twoTimeW0 g0 g1 h0 h1 l0 l1 β)
          - β * (det2 g0 g1 l0 l1 β * twoTimeW1 g0 g1 h0 h1 l0 l1 β) := by ring
    _ = a0 g0 l0 β * (a1 g1 l1 β * h0 + β * h1)
          - β * (β * h0 + a0 g0 l0 β * h1) := by rw [helim0, helim1]
    _ = det2 g0 g1 l0 l1 β * h0 := by rw [hDexp]; ring

theorem twoTime_normal_right {g0 g1 h0 h1 l0 l1 β : ℝ}
    (hg0 : 0 ≤ g0) (hg1 : 0 ≤ g1) (hl0 : 0 < l0) (hl1 : 0 < l1)
    (hβ : 0 ≤ β) :
    normal1 g1 h1 l1 β (twoTimeW0 g0 g1 h0 h1 l0 l1 β)
      (twoTimeW1 g0 g1 h0 h1 l0 l1 β) := by
  have hD : det2 g0 g1 l0 l1 β ≠ 0 :=
    ne_of_gt (twoTime_det_pos hg0 hg1 hl0 hl1 hβ)
  have helim0 : det2 g0 g1 l0 l1 β * twoTimeW0 g0 g1 h0 h1 l0 l1 β
      = a1 g1 l1 β * h0 + β * h1 := by
    rw [twoTimeW0]
    field_simp [hD]
  have helim1 : det2 g0 g1 l0 l1 β * twoTimeW1 g0 g1 h0 h1 l0 l1 β
      = β * h0 + a0 g0 l0 β * h1 := by
    rw [twoTimeW1]
    field_simp [hD]
  have hDexp : det2 g0 g1 l0 l1 β
      = a0 g0 l0 β * a1 g1 l1 β - β ^ 2 := rfl
  rw [normal1]
  apply (mul_right_inj' hD).mp
  calc
    det2 g0 g1 l0 l1 β *
        (-β * twoTimeW0 g0 g1 h0 h1 l0 l1 β
          + a1 g1 l1 β * twoTimeW1 g0 g1 h0 h1 l0 l1 β)
        = -β * (det2 g0 g1 l0 l1 β * twoTimeW0 g0 g1 h0 h1 l0 l1 β)
          + a1 g1 l1 β * (det2 g0 g1 l0 l1 β * twoTimeW1 g0 g1 h0 h1 l0 l1 β) := by ring
    _ = -β * (a1 g1 l1 β * h0 + β * h1)
          + a1 g1 l1 β * (β * h0 + a0 g0 l0 β * h1) := by rw [helim0, helim1]
    _ = det2 g0 g1 l0 l1 β * h1 := by rw [hDexp]; ring

/-- 以正规方程解 `(v0,v1)` 为基点的精确平方展开。 -/
theorem twoTime_expand (g0 g1 h0 h1 l0 l1 β v0 v1 w0 w1 : ℝ) :
    twoTimeQuad g0 g1 h0 h1 l0 l1 β w0 w1
      = twoTimeQuad g0 g1 h0 h1 l0 l1 β v0 v1
        + (g0 + l0) * (w0 - v0) ^ 2
        + (g1 + l1) * (w1 - v1) ^ 2
        + β * ((w1 - w0) - (v1 - v0)) ^ 2
        + 2 * (w0 - v0) * (a0 g0 l0 β * v0 - β * v1 - h0)
        + 2 * (w1 - v1) * (a1 g1 l1 β * v1 - β * v0 - h1) := by
  unfold twoTimeQuad a0 a1
  ring

theorem twoTime_min_of_normal {g0 g1 h0 h1 l0 l1 β v0 v1 : ℝ}
    (hg0 : 0 ≤ g0) (hg1 : 0 ≤ g1) (hl0 : 0 < l0) (hl1 : 0 < l1)
    (hβ : 0 ≤ β)
    (hn0 : normal0 g0 h0 l0 β v0 v1)
    (hn1 : normal1 g1 h1 l1 β v0 v1) (w0 w1 : ℝ) :
    twoTimeQuad g0 g1 h0 h1 l0 l1 β v0 v1
      ≤ twoTimeQuad g0 g1 h0 h1 l0 l1 β w0 w1 := by
  rw [twoTime_expand g0 g1 h0 h1 l0 l1 β v0 v1 w0 w1]
  have hz0 : a0 g0 l0 β * v0 - β * v1 - h0 = 0 := by
    exact sub_eq_zero.mpr hn0
  have hz1 : a1 g1 l1 β * v1 - β * v0 - h1 = 0 := by
    have : -β * v0 + a1 g1 l1 β * v1 = h1 := hn1
    linarith
  rw [hz0, hz1, mul_zero, mul_zero, add_zero, add_zero]
  have ha0 : 0 ≤ g0 + l0 := by linarith
  have ha1 : 0 ≤ g1 + l1 := by linarith
  nlinarith [mul_nonneg ha0 (sq_nonneg (w0-v0)),
    mul_nonneg ha1 (sq_nonneg (w1-v1)),
    mul_nonneg hβ (sq_nonneg ((w1-w0)-(v1-v0)))]

/-- 同一最优值 ⇒ 两状态都等于正规方程解；λ>0 排除零正则方向。 -/
theorem twoTime_unique_of_normal {g0 g1 h0 h1 l0 l1 β v0 v1 w0 w1 : ℝ}
    (hg0 : 0 ≤ g0) (hg1 : 0 ≤ g1) (hl0 : 0 < l0) (hl1 : 0 < l1)
    (hβ : 0 ≤ β)
    (hn0 : normal0 g0 h0 l0 β v0 v1)
    (hn1 : normal1 g1 h1 l1 β v0 v1)
    (heq : twoTimeQuad g0 g1 h0 h1 l0 l1 β w0 w1
      = twoTimeQuad g0 g1 h0 h1 l0 l1 β v0 v1) :
    w0 = v0 ∧ w1 = v1 := by
  rw [twoTime_expand g0 g1 h0 h1 l0 l1 β v0 v1 w0 w1] at heq
  have hz0 : a0 g0 l0 β * v0 - β * v1 - h0 = 0 := sub_eq_zero.mpr hn0
  have hz1 : a1 g1 l1 β * v1 - β * v0 - h1 = 0 := by
    have : -β * v0 + a1 g1 l1 β * v1 = h1 := hn1
    linarith
  rw [hz0, hz1, mul_zero, mul_zero, add_zero, add_zero] at heq
  have ha0 : 0 ≤ g0 + l0 := by linarith
  have ha1 : 0 ≤ g1 + l1 := by linarith
  have hq0 : 0 ≤ (g0+l0) * (w0-v0)^2 := mul_nonneg ha0 (sq_nonneg _)
  have hq1 : 0 ≤ (g1+l1) * (w1-v1)^2 := mul_nonneg ha1 (sq_nonneg _)
  have hqb : 0 ≤ β * ((w1-w0)-(v1-v0))^2 := mul_nonneg hβ (sq_nonneg _)
  have hd0 : (g0+l0) * (w0-v0)^2 = 0 := by nlinarith
  have hd1 : (g1+l1) * (w1-v1)^2 = 0 := by nlinarith
  have hp0 : 0 < g0 + l0 := by linarith
  have hp1 : 0 < g1 + l1 := by linarith
  exact ⟨sub_eq_zero.mp (sq_eq_zero_iff.mp
      ((mul_eq_zero.mp hd0).resolve_left (ne_of_gt hp0))),
    sub_eq_zero.mp (sq_eq_zero_iff.mp
      ((mul_eq_zero.mp hd1).resolve_left (ne_of_gt hp1)))⟩

/-- 任意满足正规方程的两块解都等于显式 Schur 公式。 -/
theorem twoTime_explicit_unique {g0 g1 h0 h1 l0 l1 β w0 w1 : ℝ}
    (hg0 : 0 ≤ g0) (hg1 : 0 ≤ g1) (hl0 : 0 < l0) (hl1 : 0 < l1)
    (hβ : 0 ≤ β)
    (hn0 : normal0 g0 h0 l0 β w0 w1)
    (hn1 : normal1 g1 h1 l1 β w0 w1) :
    w0 = twoTimeW0 g0 g1 h0 h1 l0 l1 β ∧
      w1 = twoTimeW1 g0 g1 h0 h1 l0 l1 β := by
  have hD : det2 g0 g1 l0 l1 β ≠ 0 :=
    ne_of_gt (twoTime_det_pos hg0 hg1 hl0 hl1 hβ)
  have h0eq : a0 g0 l0 β * w0 - β * w1 = h0 := hn0
  have h1eq : -β * w0 + a1 g1 l1 β * w1 = h1 := hn1
  have hw0 : w0 = twoTimeW0 g0 g1 h0 h1 l0 l1 β := by
    have helim : det2 g0 g1 l0 l1 β * w0
        = a1 g1 l1 β * h0 + β * h1 := by
      dsimp [det2]
      linear_combination (a1 g1 l1 β) * h0eq + β * h1eq
    rw [twoTimeW0]
    field_simp [hD]
    nlinarith
  have hw1 : w1 = twoTimeW1 g0 g1 h0 h1 l0 l1 β := by
    have helim : det2 g0 g1 l0 l1 β * w1
        = β * h0 + a0 g0 l0 β * h1 := by
      dsimp [det2]
      linear_combination β * h0eq + (a0 g0 l0 β) * h1eq
    rw [twoTimeW1]
    field_simp [hD]
    nlinarith
  exact ⟨hw0, hw1⟩

/-! ## 任意时长的变分正规方程 -/

/-- 去掉逐时刻 `YᵀY` 常数后的一般 `T` 二次目标。 -/
def temporalQuad (g h lam : Fin T → ℝ) (β : ℝ) (w : State T) : ℝ :=
  ∑ t : Fin T, (g t * w t ^ 2 - 2 * h t * w t + lam t * w t ^ 2)
    + β * ∑ t : Fin (T - 1), diffAt w t ^ 2

/-- 对任意扰动 `δ` 的一阶变分为零。坐标形式即每个时刻的块正规方程。 -/
def temporalVariational (g h lam : Fin T → ℝ) (β : ℝ) (v : State T) : Prop :=
  ∀ δ : State T,
    (∑ t : Fin T, δ t * ((g t + lam t) * v t - h t))
      + β * ∑ t : Fin (T - 1), diffAt δ t * diffAt v t = 0

theorem diffAt_sub (w v : State T) (t : Fin (T - 1)) :
    diffAt (w - v) t = diffAt w t - diffAt v t := by
  simp [diffAt]
  abel

/-- 一般 `T` 的精确能量展开：常数 + 非负二阶项 + 一阶变分。 -/
theorem temporalQuad_expand (g h lam : Fin T → ℝ) (β : ℝ)
    (v w : State T) :
    temporalQuad g h lam β w
      = temporalQuad g h lam β v
        + (∑ t : Fin T, (g t + lam t) * (w t - v t) ^ 2)
        + β * ∑ t : Fin (T - 1), (diffAt w t - diffAt v t) ^ 2
        + 2 * ((∑ t : Fin T, (w t - v t) * ((g t + lam t) * v t - h t))
          + β * ∑ t : Fin (T - 1),
            (diffAt w t - diffAt v t) * diffAt v t) := by
  set D0 := ∑ t : Fin T, (g t * v t ^ 2 - 2 * h t * v t + lam t * v t ^ 2)
  set Dq := ∑ t : Fin T, (g t + lam t) * (w t - v t) ^ 2
  set Dl := ∑ t : Fin T, (w t - v t) * ((g t + lam t) * v t - h t)
  set S0 := ∑ t : Fin (T - 1), diffAt v t ^ 2
  set Sq := ∑ t : Fin (T - 1), (diffAt w t - diffAt v t) ^ 2
  set Sl := ∑ t : Fin (T - 1), (diffAt w t - diffAt v t) * diffAt v t
  have hdataSum : D0 + Dq + 2 * Dl = ∑ t : Fin T,
      ((g t * v t ^ 2 - 2 * h t * v t + lam t * v t ^ 2)
        + (g t + lam t) * (w t - v t) ^ 2
        + 2 * (w t - v t) * ((g t + lam t) * v t - h t)) := by
    simp only [D0, Dq, Dl, Finset.sum_add_distrib, Finset.mul_sum]
    ring
  have hdata : ∑ t : Fin T,
        (g t * w t ^ 2 - 2 * h t * w t + lam t * w t ^ 2) = D0 + Dq + 2 * Dl := by
    rw [hdataSum]
    apply Finset.sum_congr rfl
    intro t _
    ring
  have hsmoothSum : S0 + Sq + 2 * Sl = ∑ t : Fin (T - 1),
      (diffAt v t ^ 2 + (diffAt w t - diffAt v t) ^ 2
        + 2 * (diffAt w t - diffAt v t) * diffAt v t) := by
    simp only [S0, Sq, Sl, Finset.sum_add_distrib, Finset.mul_sum]
    ring
  have hsmooth : ∑ t : Fin (T - 1), diffAt w t ^ 2 = S0 + Sq + 2 * Sl := by
    rw [hsmoothSum]
    apply Finset.sum_congr rfl
    intro t _
    ring
  change (∑ t : Fin T, (g t * w t ^ 2 - 2 * h t * w t + lam t * w t ^ 2))
      + β * ∑ t : Fin (T - 1), diffAt w t ^ 2
    = D0 + β * S0 + Dq + β * Sq + 2 * (Dl + β * Sl)
  rw [hdata, hsmooth]
  ring

theorem temporalQuad_min_of_variational (g h lam : Fin T → ℝ) (β : ℝ)
    (hg : ∀ t, 0 ≤ g t) (hlam : ∀ t, 0 < lam t) (hβ : 0 ≤ β)
    (v : State T) (hv : temporalVariational g h lam β v) (w : State T) :
    temporalQuad g h lam β v ≤ temporalQuad g h lam β w := by
  rw [temporalQuad_expand g h lam β v w]
  have hvar := hv (w - v)
  simp only [diffAt_sub] at hvar
  have hlin : 2 * ((∑ t : Fin T, (w t - v t) * ((g t + lam t) * v t - h t))
      + β * ∑ t : Fin (T - 1),
        (diffAt w t - diffAt v t) * diffAt v t) = 0 := by
    rw [show (∑ t : Fin T, (w t - v t) * ((g t + lam t) * v t - h t))
        + β * ∑ t : Fin (T - 1),
          (diffAt w t - diffAt v t) * diffAt v t = 0 from hvar]
    ring
  rw [hlin]
  have hdata : 0 ≤ ∑ t : Fin T, (g t + lam t) * (w t - v t) ^ 2 := by
    apply Finset.sum_nonneg
    intro t _
    exact mul_nonneg (by linarith [hg t, hlam t]) (sq_nonneg _)
  have hsmooth : 0 ≤ β * ∑ t : Fin (T - 1),
      (diffAt w t - diffAt v t) ^ 2 := by
    apply mul_nonneg hβ
    apply Finset.sum_nonneg
    intro t _
    exact sq_nonneg _
  linarith

theorem temporalQuad_unique_of_variational (g h lam : Fin T → ℝ) (β : ℝ)
    (hg : ∀ t, 0 ≤ g t) (hlam : ∀ t, 0 < lam t) (hβ : 0 ≤ β)
    (v : State T) (hv : temporalVariational g h lam β v) (w : State T)
    (heq : temporalQuad g h lam β w = temporalQuad g h lam β v) :
    w = v := by
  rw [temporalQuad_expand g h lam β v w] at heq
  have hvar := hv (w - v)
  simp only [diffAt_sub] at hvar
  have hlin : 2 * ((∑ t : Fin T, (w t - v t) * ((g t + lam t) * v t - h t))
      + β * ∑ t : Fin (T - 1),
        (diffAt w t - diffAt v t) * diffAt v t) = 0 := by
    rw [show (∑ t : Fin T, (w t - v t) * ((g t + lam t) * v t - h t))
        + β * ∑ t : Fin (T - 1),
          (diffAt w t - diffAt v t) * diffAt v t = 0 from hvar]
    ring
  rw [hlin, add_zero] at heq
  have hdata : 0 ≤ ∑ t : Fin T, (g t + lam t) * (w t - v t) ^ 2 := by
    apply Finset.sum_nonneg
    intro t _
    exact mul_nonneg (by linarith [hg t, hlam t]) (sq_nonneg _)
  have hsmooth : 0 ≤ β * ∑ t : Fin (T - 1),
      (diffAt w t - diffAt v t) ^ 2 := by
    apply mul_nonneg hβ
    apply Finset.sum_nonneg
    intro t _
    exact sq_nonneg _
  have hdata0 : ∑ t : Fin T, (g t + lam t) * (w t - v t) ^ 2 = 0 := by
    linarith
  have hterm : ∀ t : Fin T, (g t + lam t) * (w t - v t) ^ 2 = 0 := by
    intro t
    exact (Finset.sum_eq_zero_iff_of_nonneg (fun t _ =>
      mul_nonneg (by linarith [hg t, hlam t]) (sq_nonneg _))).mp hdata0 t
      (Finset.mem_univ t)
  funext t
  have hp : 0 < g t + lam t := by linarith [hg t, hlam t]
  exact sub_eq_zero.mp (sq_eq_zero_iff.mp
    ((mul_eq_zero.mp (hterm t)).resolve_left (ne_of_gt hp)))

/-! ## 任意 `T` 的联合矩阵正定与驻点存在性 -/

/-- 相邻差分矩阵：第 `e` 行在 `diffLeft e` 处为 `-1`、在 `diffRight e` 处为 `1`。 -/
def diffMatrix (T : ℕ) : Matrix (Fin (T - 1)) (Fin T) ℝ :=
  fun e t => if t = diffLeft e then -1 else if t = diffRight e then 1 else 0

theorem diffMatrix_mulVec (w : State T) (e : Fin (T - 1)) :
    (diffMatrix T).mulVec w e = diffAt w e := by
  have hlr : diffLeft e ≠ diffRight e := by
    intro h
    have hv := congrArg Fin.val h
    simp [diffLeft, diffRight] at hv
  have hrl : diffRight e ≠ diffLeft e := Ne.symm hlr
  classical
  change ∑ t : Fin T,
      (if t = diffLeft e then -1 else if t = diffRight e then 1 else 0) * w t
    = w (diffRight e) - w (diffLeft e)
  rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ (diffLeft e))]
  simp only [ite_eq_left rfl, neg_one_mul]
  rw [Finset.sum_eq_single (diffRight e)]
  · simp [hrl, sub_eq_add_neg, add_comm]
  · intro t ht htr
    have htl : t ≠ diffLeft e := (Finset.mem_erase.mp ht).1
    simp [htl, htr]
  · intro hright_not
    exact False.elim (hright_not
      (Finset.mem_erase.mpr ⟨hrl, Finset.mem_univ _⟩))

/-- 消去 `YᵀY` 常数后的联合 Hessian：`diag(q_t) + β DᵀD`。 -/
def temporalMatrix (g lam : Fin T → ℝ) (β : ℝ) : Matrix (Fin T) (Fin T) ℝ :=
  Matrix.diagonal (fun t => g t + lam t)
    + β • ((diffMatrix T).transpose * diffMatrix T)

theorem temporalMatrix_posDef (g lam : Fin T → ℝ) (β : ℝ)
    (hg : ∀ t, 0 ≤ g t) (hlam : ∀ t, 0 < lam t) (hβ : 0 ≤ β) :
    (temporalMatrix g lam β).PosDef := by
  have hq : (Matrix.diagonal (fun t => g t + lam t)).PosDef :=
    Matrix.PosDef.diagonal (fun t => by linarith [hg t, hlam t])
  have hd : ((diffMatrix T).transpose * diffMatrix T).PosSemidef := by
    simpa using Matrix.posSemidef_conjTranspose_mul_self (diffMatrix T)
  exact hq.add_posSemidef (hd.smul hβ)

theorem temporalMatrix_isUnit (g lam : Fin T → ℝ) (β : ℝ)
    (hg : ∀ t, 0 ≤ g t) (hlam : ∀ t, 0 < lam t) (hβ : 0 ≤ β) :
    IsUnit (temporalMatrix g lam β) :=
  (temporalMatrix_posDef g lam β hg hlam hβ).isUnit

/-- 差分双线性和等于联合 Hessian 中 `DᵀD` 块的双线性型。 -/
theorem diff_sum_eq_dotProduct (δ v : State T) :
    (∑ e : Fin (T - 1), diffAt δ e * diffAt v e)
      = dotProduct δ ((((diffMatrix T).transpose * diffMatrix T)).mulVec v) := by
  have h := Matrix.dotProduct_transpose_mulVec
    (A := diffMatrix T) (x := δ) (y := (diffMatrix T).mulVec v)
  rw [show ((diffMatrix T).transpose * diffMatrix T).mulVec v
      = (diffMatrix T).transpose.mulVec ((diffMatrix T).mulVec v) from
    (Matrix.mulVec_mulVec v (diffMatrix T).transpose (diffMatrix T)).symm]
  rw [h]
  simp [dotProduct, diffMatrix_mulVec, mul_comm]

/-- 若 `A v = h`，则任意扰动的一阶变分为零。 -/
theorem temporalVariational_of_mulVec (g h lam : Fin T → ℝ) (β : ℝ)
    (v : State T) (hv : (temporalMatrix g lam β).mulVec v = h) :
    temporalVariational g h lam β v := by
  intro δ
  have hq : (∑ t : Fin T, δ t * ((g t + lam t) * v t))
      = dotProduct δ ((Matrix.diagonal (fun t => g t + lam t)).mulVec v) := by
    simp [dotProduct, Matrix.mulVec_diagonal]
  have hlin :
      (∑ t : Fin T, δ t * ((g t + lam t) * v t - h t))
        + β * ∑ e : Fin (T - 1), diffAt δ e * diffAt v e
      = dotProduct δ ((temporalMatrix g lam β).mulVec v) - dotProduct δ h := by
    have hdata : (∑ t : Fin T, δ t * ((g t + lam t) * v t - h t))
        = (∑ t : Fin T, δ t * ((g t + lam t) * v t)) - ∑ t : Fin T, δ t * h t := by
      simp_rw [mul_sub]
      rw [Finset.sum_sub_distrib]
    rw [hdata, hq, diff_sum_eq_dotProduct]
    unfold temporalMatrix
    rw [Matrix.add_mulVec, Matrix.smul_mulVec]
    simp only [dotProduct, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    have hβsum : β * ∑ i : Fin T,
        δ i * ((diffMatrix T).transpose * diffMatrix T).mulVec v i
      = ∑ i : Fin T,
        δ i * (β * ((diffMatrix T).transpose * diffMatrix T).mulVec v i) := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [hβsum]
    simp_rw [mul_add]
    rw [Finset.sum_add_distrib]
    ring
  rw [hlin, hv]
  simp [dotProduct]

/-- 正定联合矩阵可逆，因此任意有限 `T` 的正规方程至少有一个解。 -/
theorem temporalVariational_exists (g h lam : Fin T → ℝ) (β : ℝ)
    (hg : ∀ t, 0 ≤ g t) (hlam : ∀ t, 0 < lam t) (hβ : 0 ≤ β) :
    ∃ v : State T, temporalVariational g h lam β v := by
  have hunit := temporalMatrix_isUnit g lam β hg hlam hβ
  have hsurj : Function.Surjective (temporalMatrix g lam β).mulVec :=
    Matrix.mulVec_surjective_iff_isUnit.mpr hunit
  obtain ⟨v, hv⟩ := hsurj h
  exact ⟨v, temporalVariational_of_mulVec g h lam β v hv⟩

/-- 任意有限 `T` 存在唯一全局最小状态；不提供可执行的三对角求解算法。 -/
theorem temporalQuad_exists_unique_min (g h lam : Fin T → ℝ) (β : ℝ)
    (hg : ∀ t, 0 ≤ g t) (hlam : ∀ t, 0 < lam t) (hβ : 0 ≤ β) :
    ∃! v : State T, ∀ w : State T, temporalQuad g h lam β v ≤ temporalQuad g h lam β w := by
  obtain ⟨v, hv⟩ := temporalVariational_exists g h lam β hg hlam hβ
  have hvmin := temporalQuad_min_of_variational g h lam β hg hlam hβ v hv
  refine ⟨v, hvmin, ?_⟩
  intro u hu
  have hvu : temporalQuad g h lam β v ≤ temporalQuad g h lam β u := hvmin u
  have huv : temporalQuad g h lam β u ≤ temporalQuad g h lam β v := hu v
  have heq : temporalQuad g h lam β u = temporalQuad g h lam β v :=
    le_antisymm huv hvu
  exact temporalQuad_unique_of_variational g h lam β hg hlam hβ v hv u heq

/-! ## 一般 `d` 维块状态：每时刻 `Q_t` 为正定矩阵 -/

/-- 一个输出列上的时间状态；`k` 个输出列分别应用同一定理。 -/
abbrev BlockState (T d : ℕ) := Fin T → Fin d → ℝ

/-- 块状态的欧氏内积。 -/
def blockDot (u v : BlockState T d) : ℝ :=
  ∑ t : Fin T, dotProduct (u t) (v t)

def blockDiff (v : BlockState T d) (e : Fin (T - 1)) (i : Fin d) : ℝ :=
  v (diffRight e) i - v (diffLeft e) i

def blockRight (v : BlockState T d) (t : Fin T) (i : Fin d) : ℝ :=
  ∑ e : Fin (T - 1), if t = diffRight e then blockDiff v e i else 0

def blockLeft (v : BlockState T d) (t : Fin T) (i : Fin d) : ℝ :=
  ∑ e : Fin (T - 1), if t = diffLeft e then blockDiff v e i else 0

/-- `DᵀD` 的块算子；端点自动只含一个邻居。 -/
def blockSmooth (v : BlockState T d) (t : Fin T) (i : Fin d) : ℝ :=
  blockRight v t i - blockLeft v t i

/-- 联合正规方程左端：`Q_t v_t + β (DᵀD v)_t`。 -/
def blockAop (Q : Fin T → Matrix (Fin d) (Fin d) ℝ) (β : ℝ)
    (v : BlockState T d) (t : Fin T) (i : Fin d) : ℝ :=
  (Q t).mulVec (v t) i + β * blockSmooth v t i

/-- 去掉 `YᵀY` 常数后的一个输出列的二次目标。 -/
def blockTemporalQuad (Q : Fin T → Matrix (Fin d) (Fin d) ℝ)
    (H : BlockState T d) (β : ℝ) (w : BlockState T d) : ℝ :=
  (∑ t : Fin T, dotProduct (w t) ((Q t).mulVec (w t))
    - 2 * ∑ t : Fin T, dotProduct (w t) (H t))
    + β * ∑ e : Fin (T - 1), ∑ i : Fin d, blockDiff w e i ^ 2

theorem blockDot_add_right (u v w : BlockState T d) :
    blockDot u (v + w) = blockDot u v + blockDot u w := by
  simp [blockDot, dotProduct_add, Finset.sum_add_distrib]

theorem blockDot_add_left (u v w : BlockState T d) :
    blockDot (u + v) w = blockDot u w + blockDot v w := by
  simp [blockDot, add_dotProduct, Finset.sum_add_distrib]

theorem blockDot_sub_right (u v w : BlockState T d) :
    blockDot u (v - w) = blockDot u v - blockDot u w := by
  simp [blockDot, dotProduct_sub, Finset.sum_sub_distrib]

theorem blockDot_sub_left (u v w : BlockState T d) :
    blockDot (u - v) w = blockDot u w - blockDot v w := by
  simp [blockDot, sub_dotProduct, Finset.sum_sub_distrib]

theorem blockDot_smooth_bilinear (u v : BlockState T d) :
    blockDot u (fun t => blockSmooth v t)
      = ∑ e : Fin (T - 1), ∑ i : Fin d, blockDiff u e i * blockDiff v e i := by
  classical
  have hright : ∑ t : Fin T, dotProduct (u t) (blockRight v t)
      = ∑ e : Fin (T - 1), ∑ i : Fin d,
        u (diffRight e) i * blockDiff v e i := by
    simp only [dotProduct, blockRight, Finset.mul_sum, mul_ite, mul_zero]
    calc
      (∑ t : Fin T, ∑ i : Fin d, ∑ e : Fin (T - 1),
          if t = diffRight e then u t i * blockDiff v e i else 0)
          = ∑ t : Fin T, ∑ e : Fin (T - 1), ∑ i : Fin d,
              if t = diffRight e then u t i * blockDiff v e i else 0 := by
            apply Finset.sum_congr rfl
            intro t _
            rw [Finset.sum_comm]
      _ = ∑ e : Fin (T - 1), ∑ t : Fin T, ∑ i : Fin d,
              if t = diffRight e then u t i * blockDiff v e i else 0 :=
            Finset.sum_comm
      _ = ∑ e : Fin (T - 1), ∑ i : Fin d, ∑ t : Fin T,
              if t = diffRight e then u t i * blockDiff v e i else 0 := by
            apply Finset.sum_congr rfl
            intro e _
            rw [Finset.sum_comm]
      _ = ∑ e : Fin (T - 1), ∑ i : Fin d,
            u (diffRight e) i * blockDiff v e i := by
            apply Finset.sum_congr rfl
            intro e _
            apply Finset.sum_congr rfl
            intro i _
            simp [Finset.sum_ite_eq']
  have hleft : ∑ t : Fin T, dotProduct (u t) (blockLeft v t)
      = ∑ e : Fin (T - 1), ∑ i : Fin d,
        u (diffLeft e) i * blockDiff v e i := by
    simp only [dotProduct, blockLeft, Finset.mul_sum, mul_ite, mul_zero]
    calc
      (∑ t : Fin T, ∑ i : Fin d, ∑ e : Fin (T - 1),
          if t = diffLeft e then u t i * blockDiff v e i else 0)
          = ∑ t : Fin T, ∑ e : Fin (T - 1), ∑ i : Fin d,
              if t = diffLeft e then u t i * blockDiff v e i else 0 := by
            apply Finset.sum_congr rfl
            intro t _
            rw [Finset.sum_comm]
      _ = ∑ e : Fin (T - 1), ∑ t : Fin T, ∑ i : Fin d,
              if t = diffLeft e then u t i * blockDiff v e i else 0 :=
            Finset.sum_comm
      _ = ∑ e : Fin (T - 1), ∑ i : Fin d, ∑ t : Fin T,
              if t = diffLeft e then u t i * blockDiff v e i else 0 := by
            apply Finset.sum_congr rfl
            intro e _
            rw [Finset.sum_comm]
      _ = ∑ e : Fin (T - 1), ∑ i : Fin d,
            u (diffLeft e) i * blockDiff v e i := by
            apply Finset.sum_congr rfl
            intro e _
            apply Finset.sum_congr rfl
            intro i _
            simp [Finset.sum_ite_eq']
  have hsplit : blockDot u (fun t => blockSmooth v t)
      = (∑ t : Fin T, dotProduct (u t) (blockRight v t))
        - ∑ t : Fin T, dotProduct (u t) (blockLeft v t) := by
    calc
      blockDot u (fun t => blockSmooth v t)
          = ∑ t : Fin T,
              (dotProduct (u t) (blockRight v t)
                - dotProduct (u t) (blockLeft v t)) := by
        unfold blockDot
        apply Finset.sum_congr rfl
        intro t _
        change dotProduct (u t) (blockRight v t - blockLeft v t) = _
        rw [dotProduct_sub]
      _ = (∑ t : Fin T, dotProduct (u t) (blockRight v t))
          - ∑ t : Fin T, dotProduct (u t) (blockLeft v t) := by
        exact Finset.sum_sub_distrib
          (fun t : Fin T => dotProduct (u t) (blockRight v t))
          (fun t : Fin T => dotProduct (u t) (blockLeft v t))
  rw [hsplit, hright, hleft]
  simp only [blockDiff]
  rw [← Finset.sum_sub_distrib]
  congr 1
  funext e
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem blockDot_A_bilinear (Q : Fin T → Matrix (Fin d) (Fin d) ℝ) (β : ℝ)
    (u v : BlockState T d) :
    blockDot u (blockAop Q β v)
      = (∑ t : Fin T, dotProduct (u t) ((Q t).mulVec (v t)))
        + β * ∑ e : Fin (T - 1), ∑ i : Fin d,
          blockDiff u e i * blockDiff v e i := by
  have hq : blockDot u (fun t i => (Q t).mulVec (v t) i)
      = ∑ t : Fin T, dotProduct (u t) ((Q t).mulVec (v t)) := rfl
  have hβ : blockDot u (fun t => β • blockSmooth v t)
      = β * blockDot u (fun t => blockSmooth v t) := by
    simp [blockDot, dotProduct_smul, Finset.mul_sum]
  have hsplit : blockDot u (blockAop Q β v)
      = blockDot u (fun t i => (Q t).mulVec (v t) i)
        + blockDot u (fun t => β • blockSmooth v t) := by
    unfold blockDot
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro t _
    rw [← dotProduct_add]
    congr 1
  rw [hsplit, hq, hβ, blockDot_smooth_bilinear]

theorem blockDot_A_symm (Q : Fin T → Matrix (Fin d) (Fin d) ℝ) (β : ℝ)
    (hQ : ∀ t, (Q t).PosDef) (u v : BlockState T d) :
    blockDot u (blockAop Q β v) = blockDot v (blockAop Q β u) := by
  rw [blockDot_A_bilinear, blockDot_A_bilinear]
  congr 1
  · apply Finset.sum_congr rfl
    intro t _
    exact (hQ t).isHermitian.isSymm.dotProduct_mulVec_comm
  · congr 1
    apply Finset.sum_congr rfl
    intro e _
    apply Finset.sum_congr rfl
    intro i _
    ring

theorem blockRight_add (u v : BlockState T d) (t : Fin T) (i : Fin d) :
    blockRight (u + v) t i = blockRight u t i + blockRight v t i := by
  simp only [blockRight, blockDiff, Pi.add_apply]
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro e _
  split_ifs <;> ring

theorem blockLeft_add (u v : BlockState T d) (t : Fin T) (i : Fin d) :
    blockLeft (u + v) t i = blockLeft u t i + blockLeft v t i := by
  simp only [blockLeft, blockDiff, Pi.add_apply]
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro e _
  split_ifs <;> ring

theorem blockSmooth_add (u v : BlockState T d) (t : Fin T) (i : Fin d) :
    blockSmooth (u + v) t i = blockSmooth u t i + blockSmooth v t i := by
  unfold blockSmooth
  rw [blockRight_add, blockLeft_add]
  abel

theorem blockSmooth_smul (c : ℝ) (v : BlockState T d) (t : Fin T) (i : Fin d) :
    blockSmooth (c • v) t i = c * blockSmooth v t i := by
  simp only [blockSmooth, blockRight, blockLeft, blockDiff, Pi.smul_apply,
    smul_eq_mul]
  have hr : (∑ e : Fin (T - 1),
      (if t = diffRight e then c * v (diffRight e) i - c * v (diffLeft e) i else 0))
      = c * ∑ e : Fin (T - 1),
        (if t = diffRight e then v (diffRight e) i - v (diffLeft e) i else 0) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro e _
    split_ifs <;> ring
  have hl : (∑ e : Fin (T - 1),
      (if t = diffLeft e then c * v (diffRight e) i - c * v (diffLeft e) i else 0))
      = c * ∑ e : Fin (T - 1),
        (if t = diffLeft e then v (diffRight e) i - v (diffLeft e) i else 0) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro e _
    split_ifs <;> ring
  rw [hr, hl]
  ring

theorem blockAop_add (Q : Fin T → Matrix (Fin d) (Fin d) ℝ) (β : ℝ)
    (u v : BlockState T d) :
    blockAop Q β (u + v) = blockAop Q β u + blockAop Q β v := by
  funext t i
  simp only [blockAop, Matrix.mulVec_add, Pi.add_apply, blockSmooth_add]
  ring

theorem blockAop_smul (Q : Fin T → Matrix (Fin d) (Fin d) ℝ) (β c : ℝ)
    (v : BlockState T d) :
    blockAop Q β (c • v) = c • blockAop Q β v := by
  funext t i
  simp only [blockAop, Matrix.mulVec_smul, Pi.smul_apply, smul_eq_mul,
    blockSmooth_smul]
  ring

/-- 联合正规方程算子的线性映射。 -/
def blockALin (Q : Fin T → Matrix (Fin d) (Fin d) ℝ) (β : ℝ) :
    BlockState T d →ₗ[ℝ] BlockState T d where
  toFun := blockAop Q β
  map_add' := blockAop_add Q β
  map_smul' := blockAop_smul Q β

theorem blockAop_zero_implies (Q : Fin T → Matrix (Fin d) (Fin d) ℝ) (β : ℝ)
    (hQ : ∀ t, (Q t).PosDef) (hβ : 0 ≤ β)
    (v : BlockState T d) (hv : blockAop Q β v = 0) : v = 0 := by
  have hdot : blockDot v (blockAop Q β v) = 0 := by
    rw [hv]
    simp [blockDot]
  rw [blockDot_A_bilinear] at hdot
  have hqnonneg : ∀ t, 0 ≤ dotProduct (v t) ((Q t).mulVec (v t)) :=
    fun t => (hQ t).posSemidef.dotProduct_mulVec_nonneg (v t)
  have hsnonneg : 0 ≤ ∑ e : Fin (T - 1), ∑ i : Fin d,
      blockDiff v e i * blockDiff v e i := by
    apply Finset.sum_nonneg
    intro e _
    apply Finset.sum_nonneg
    intro i _
    exact mul_self_nonneg _
  have hβsnonneg : 0 ≤ β * ∑ e : Fin (T - 1), ∑ i : Fin d,
      blockDiff v e i * blockDiff v e i :=
    mul_nonneg hβ hsnonneg
  have hqsum0 : ∑ t : Fin T, dotProduct (v t) ((Q t).mulVec (v t)) = 0 := by
    have hqsum_nonneg : 0 ≤ ∑ t : Fin T,
        dotProduct (v t) ((Q t).mulVec (v t)) :=
      Finset.sum_nonneg (fun t _ => hqnonneg t)
    linarith
  have hqt0 : ∀ t, dotProduct (v t) ((Q t).mulVec (v t)) = 0 := by
    intro t
    exact (Finset.sum_eq_zero_iff_of_nonneg
      (fun t _ => hqnonneg t)).mp hqsum0 t (Finset.mem_univ t)
  funext t i
  have hvt : v t = 0 := by
    by_contra hne
    have hpos : 0 < dotProduct (v t) ((Q t).mulVec (v t)) := by
      have hp := (hQ t).dotProduct_mulVec_pos hne
      simpa [TrivialStar.star_trivial] using hp
    linarith [hqt0 t]
  rw [hvt]
  rfl

theorem blockALin_injective (Q : Fin T → Matrix (Fin d) (Fin d) ℝ) (β : ℝ)
    (hQ : ∀ t, (Q t).PosDef) (hβ : 0 ≤ β) :
    Function.Injective (blockALin Q β) := by
  intro u v huv
  have hsub : blockALin Q β (u - v) = 0 := by
    rw [map_sub, huv, sub_self]
  have hzero : u - v = 0 :=
    blockAop_zero_implies Q β hQ hβ (u - v) hsub
  exact sub_eq_zero.mp hzero

/-- 正定块算子在有限维函数空间上为单射，因而正规方程对任意右端可解。 -/
theorem blockAop_surjective (Q : Fin T → Matrix (Fin d) (Fin d) ℝ) (β : ℝ)
    (hQ : ∀ t, (Q t).PosDef) (hβ : 0 ≤ β) :
    Function.Surjective (blockAop Q β) := by
  exact LinearMap.surjective_of_injective
    (f := blockALin Q β) (blockALin_injective Q β hQ hβ)

theorem blockTemporalQuad_eq_dot (Q : Fin T → Matrix (Fin d) (Fin d) ℝ)
    (H : BlockState T d) (β : ℝ) (w : BlockState T d) :
    blockTemporalQuad Q H β w
      = blockDot w (blockAop Q β w) - 2 * blockDot w H := by
  rw [blockDot_A_bilinear]
  unfold blockTemporalQuad blockDot
  ring

theorem blockTemporalQuad_shift (Q : Fin T → Matrix (Fin d) (Fin d) ℝ)
    (H : BlockState T d) (β : ℝ) (hQ : ∀ t, (Q t).PosDef)
    (v : BlockState T d) (hv : blockAop Q β v = H) (δ : BlockState T d) :
    blockTemporalQuad Q H β (v + δ)
      = blockTemporalQuad Q H β v + blockDot δ (blockAop Q β δ) := by
  have hcross : blockDot v (blockAop Q β δ) = blockDot δ H := by
    rw [blockDot_A_symm Q β hQ v δ, hv]
  have hcross' : blockDot δ (blockAop Q β v) = blockDot δ H := by
    rw [hv]
  have hlin : blockDot (v + δ) H = blockDot v H + blockDot δ H :=
    blockDot_add_left v δ H
  rw [blockTemporalQuad_eq_dot, blockTemporalQuad_eq_dot]
  rw [blockAop_add, blockDot_add_right, blockDot_add_left]
  rw [blockDot_add_left v δ (blockAop Q β δ)]
  rw [hcross, hcross', hlin]
  ring

/-- 一般 `d` 维块、任意有限 `T` 的联合 Ridge 存在唯一全局最小解。
`Q_t` 可以是 `G_t+λ_tI`；`H` 是相应右端，`k` 个输出列分别应用。 -/
theorem blockQuad_nonneg (Q : Fin T → Matrix (Fin d) (Fin d) ℝ) (β : ℝ)
    (hQ : ∀ t, (Q t).PosDef) (hβ : 0 ≤ β) (δ : BlockState T d) :
    0 ≤ blockDot δ (blockAop Q β δ) := by
  rw [blockDot_A_bilinear]
  have hq : 0 ≤ ∑ t : Fin T, dotProduct (δ t) ((Q t).mulVec (δ t)) := by
    apply Finset.sum_nonneg
    intro t _
    exact (hQ t).posSemidef.dotProduct_mulVec_nonneg (δ t)
  have hs : 0 ≤ ∑ e : Fin (T - 1), ∑ i : Fin d,
      blockDiff δ e i * blockDiff δ e i := by
    apply Finset.sum_nonneg
    intro e _
    apply Finset.sum_nonneg
    intro i _
    exact mul_self_nonneg _
  exact add_nonneg hq (mul_nonneg hβ hs)

theorem blockQuad_zero_implies (Q : Fin T → Matrix (Fin d) (Fin d) ℝ) (β : ℝ)
    (hQ : ∀ t, (Q t).PosDef) (hβ : 0 ≤ β) (δ : BlockState T d)
    (hzero : blockDot δ (blockAop Q β δ) = 0) : δ = 0 := by
  rw [blockDot_A_bilinear] at hzero
  have hqnonneg : ∀ t, 0 ≤ dotProduct (δ t) ((Q t).mulVec (δ t)) :=
    fun t => (hQ t).posSemidef.dotProduct_mulVec_nonneg (δ t)
  have hsnonneg : 0 ≤ ∑ e : Fin (T - 1), ∑ i : Fin d,
      blockDiff δ e i * blockDiff δ e i := by
    apply Finset.sum_nonneg
    intro e _
    apply Finset.sum_nonneg
    intro i _
    exact mul_self_nonneg _
  have hqsum0 : ∑ t : Fin T, dotProduct (δ t) ((Q t).mulVec (δ t)) = 0 := by
    have hqsum_nonneg : 0 ≤ ∑ t : Fin T,
        dotProduct (δ t) ((Q t).mulVec (δ t)) :=
      Finset.sum_nonneg (fun t _ => hqnonneg t)
    linarith [mul_nonneg hβ hsnonneg]
  have hqt0 : ∀ t, dotProduct (δ t) ((Q t).mulVec (δ t)) = 0 := by
    intro t
    exact (Finset.sum_eq_zero_iff_of_nonneg
      (fun t _ => hqnonneg t)).mp hqsum0 t (Finset.mem_univ t)
  funext t i
  have hδt : δ t = 0 := by
    by_contra hne
    have hpos : 0 < dotProduct (δ t) ((Q t).mulVec (δ t)) := by
      have hp := (hQ t).dotProduct_mulVec_pos hne
      simpa [TrivialStar.star_trivial] using hp
    linarith [hqt0 t]
  rw [hδt]
  rfl

theorem blockTemporalQuad_exists_unique_min
    (Q : Fin T → Matrix (Fin d) (Fin d) ℝ) (H : BlockState T d) (β : ℝ)
    (hQ : ∀ t, (Q t).PosDef) (hβ : 0 ≤ β) :
    ∃! v : BlockState T d, ∀ w : BlockState T d,
      blockTemporalQuad Q H β v ≤ blockTemporalQuad Q H β w := by
  obtain ⟨v, hv⟩ := blockAop_surjective Q β hQ hβ H
  have hmin : ∀ w : BlockState T d,
      blockTemporalQuad Q H β v ≤ blockTemporalQuad Q H β w := by
    intro w
    let δ := w - v
    have hw : w = v + δ := by funext t i; simp [δ]
    rw [hw, blockTemporalQuad_shift Q H β hQ v hv δ]
    exact le_add_of_nonneg_right (blockQuad_nonneg Q β hQ hβ δ)
  refine ⟨v, hmin, ?_⟩
  intro u hu
  have heq : blockTemporalQuad Q H β u = blockTemporalQuad Q H β v :=
    le_antisymm (hu v) (hmin u)
  let δ := u - v
  have hu_eq : u = v + δ := by funext t i; simp [δ]
  have hquad0 : blockDot δ (blockAop Q β δ) = 0 := by
    rw [hu_eq, blockTemporalQuad_shift Q H β hQ v hv δ] at heq
    exact add_eq_left.mp heq
  have hδ0 : δ = 0 := blockQuad_zero_implies Q β hQ hβ δ hquad0
  exact sub_eq_zero.mp hδ0

/-- 数据 Gram 半正定加正 Ridge 正则，是块定理最常见的前提。 -/
theorem ridgeBlockQ_posDef (G : Fin T → Matrix (Fin d) (Fin d) ℝ)
    (lam : Fin T → ℝ) (hG : ∀ t, (G t).PosSemidef) (hlam : ∀ t, 0 < lam t) :
    ∀ t, (G t + lam t • (1 : Matrix (Fin d) (Fin d) ℝ)).PosDef := by
  intro t
  have hLamI : (lam t • (1 : Matrix (Fin d) (Fin d) ℝ)).PosDef :=
    Matrix.PosDef.one.smul (hlam t)
  exact Matrix.PosDef.posSemidef_add (hG t) hLamI

/-- 直接以 `G_t` 半正定、`lam_t>0` 给出任意 `T,d` 的唯一全局最小。 -/
theorem ridgeBlockTemporalQuad_exists_unique_min
    (G : Fin T → Matrix (Fin d) (Fin d) ℝ) (H : BlockState T d)
    (lam : Fin T → ℝ) (β : ℝ)
    (hG : ∀ t, (G t).PosSemidef) (hlam : ∀ t, 0 < lam t) (hβ : 0 ≤ β) :
    ∃! v : BlockState T d, ∀ w : BlockState T d,
      blockTemporalQuad (fun t => G t + lam t • 1) H β v
        ≤ blockTemporalQuad (fun t => G t + lam t • 1) H β w :=
  blockTemporalQuad_exists_unique_min _ H β
    (ridgeBlockQ_posDef G lam hG hlam) hβ

#print axioms blockTemporalQuad_exists_unique_min
#print axioms blockAop_surjective
#print axioms blockTemporalQuad_shift
#print axioms ridgeBlockTemporalQuad_exists_unique_min

#print axioms joint_beta_zero_uncoupled
#print axioms temporalMatrix_posDef
#print axioms temporalVariational_exists
#print axioms temporalQuad_exists_unique_min
#print axioms temporalQuad_min_of_variational
#print axioms temporalQuad_unique_of_variational
#print axioms twoTime_normal_left
#print axioms twoTime_normal_right
#print axioms twoTime_det_pos
#print axioms twoTime_min_of_normal
#print axioms twoTime_unique_of_normal
#print axioms twoTime_explicit_unique

/-! ## 状态转移误差 `w_t-a_t w_{t-1}`：非对称耦合 -/

/-- 单个转移残差 `w1-a*w0` 的二次目标。 -/
def transitionPairQuad (g0 g1 h0 h1 l0 l1 β a w0 w1 : ℝ) : ℝ :=
  g0 * w0 ^ 2 - 2 * h0 * w0 + l0 * w0 ^ 2
    + g1 * w1 ^ 2 - 2 * h1 * w1 + l1 * w1 ^ 2
    + β * (w1 - a * w0) ^ 2

/-- 转移模型的第一块方程：`A0=q0+βa²`，耦合为 `-βa`。 -/
def transitionNormal0 (g0 h0 l0 β a w0 w1 : ℝ) : Prop :=
  (g0 + l0 + β * a ^ 2) * w0 - β * a * w1 = h0

/-- 转移模型的第二块方程：耦合为 `-βa`，对角为 `q1+β`。 -/
def transitionNormal1 (g1 h1 l1 β a w0 w1 : ℝ) : Prop :=
  -β * a * w0 + (g1 + l1 + β) * w1 = h1

/-- 展开后直接读出非对称但对称矩阵的耦合系数；`a=1` 时回到平滑。 -/
theorem transitionPair_normal_forms (g0 g1 h0 h1 l0 l1 β a w0 w1 : ℝ) :
    transitionPairQuad g0 g1 h0 h1 l0 l1 β a w0 w1
      = (g0+l0+β*a^2) * w0^2 + (g1+l1+β) * w1^2
        - 2 * (h0*w0 + h1*w1) - 2 * (β*a) * (w0*w1) := by
  unfold transitionPairQuad
  ring

theorem transition_a_one_reduces_to_smooth (g0 g1 h0 h1 l0 l1 β w0 w1 : ℝ) :
    transitionPairQuad g0 g1 h0 h1 l0 l1 β 1 w0 w1
      = twoTimeQuad g0 g1 h0 h1 l0 l1 β w0 w1 := by
  unfold transitionPairQuad twoTimeQuad
  ring

#print axioms transitionPair_normal_forms

end

end TemporalJointRidge
