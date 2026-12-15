import Mathlib

/-! # 共享属性帧与区域语义：“文本→一组 Z 坐标”的形式边界（DEV §3.19.8.9 / C404）

C404 的严格探针（配对分离 5 折 + 置换零分布）显示：学生文本码在颜色 4 类上 ≈ 机会
（.300/.257），教师 `p_t` 为 .514/.543；把 ridge 收缩降到 λ=.01（类方向保留率 .95、
方向余弦 .97）也不改变探针。本文件把用户提出的“文本‘红色’应落在图像红色区域里”
写成可证命题，并给出三条**边界**（不是收益）声明：

1. `region_stable_pair`（S7）：若 `z` 在属性区域 `R_c` 内且对竞争类 `c'` 的余量为 γ，
   则 l1 半径 ρ、上界 M（`∀j, |u_c j - u_c' j| ≤ M`）的扰动仍满足该判据，只要
   `M·ρ < γ`。→ “一组坐标”= `R_c ∩ B(μ_c, ε)`，半径由测量精度给出而非人为设定。
2. `attr_invariant_of_zero_sum` / `attr_dir_deriv_zero`（S8）：只通过类均值依赖样本的
   属性项对类内零和扰动**严格不变**，沿类内对比方向的整条直线为常值（方向导数 0）。
   → 属性项只移动类均值（DC），自身既不奖励也不惩罚类内塌缩。
3. `mean_dilutes`（S9）：只有单个 token 携带方向 a 时，行均值在该方向的系数是 a/n。
   → 行均值把单词证据按 1/n 衰减，是“mean 池化测不到颜色”的最坏情形下界。

**不覆盖**：区域是线性 Voronoi 判据（不含多属性合取、非线性边界）；S7 是**充分**条件
而非必要；S8 只排除“属性项自身携带类内收缩压力”，不保证 encoder 非线性下不塌缩、
不保证 B=1 方差、不涉及生成收益；S9 假设其余 token 与该方向正交（最坏情形）。
-/

open scoped BigOperators
open Finset

namespace SemanticRegion

variable {d K : ℕ}

/-- 共享线性评分 `s_c(z) = ⟨u_c, z⟩ + b_c`（两模态共用同一 `U, b`）。 -/
noncomputable def score (u : Fin K → Fin d → ℝ) (b : Fin K → ℝ) (z : Fin d → ℝ)
    (c : Fin K) : ℝ :=
  (∑ j, u c j * z j) + b c

/-- 属性 `c` 的区域 `R_c`：该类评分不低于任何其它类。 -/
def InRegion (u : Fin K → Fin d → ℝ) (b : Fin K → ℝ) (c : Fin K) (z : Fin d → ℝ) : Prop :=
  ∀ c' : Fin K, c' ≠ c → score u b z c' ≤ score u b z c

/-- 评分对输入的平移是仿射的：`s_c(z+δ) = s_c(z) + ∑_j u_cj δ_j`。 -/
lemma score_add (u : Fin K → Fin d → ℝ) (b : Fin K → ℝ) (z δ : Fin d → ℝ)
    (c : Fin K) :
    score u b (fun j => z j + δ j) c = score u b z c + ∑ j, u c j * δ j := by
  simp only [score, Finset.sum_add_distrib, mul_add]
  ring

/-- 扰动后两类评分差：`(s_c-s_c')(z+δ) = (s_c-s_c')(z) + ∑_j (u_c-u_c')_j δ_j`。 -/
lemma score_sub_add (u : Fin K → Fin d → ℝ) (b : Fin K → ℝ) (z δ : Fin d → ℝ)
    (c c' : Fin K) :
    score u b (fun j => z j + δ j) c - score u b (fun j => z j + δ j) c'
      = (score u b z c - score u b z c')
        + ∑ j, (u c j - u c' j) * δ j := by
  rw [score_add, score_add]
  simp only [Finset.sum_sub_distrib, sub_mul]
  ring_nf

/-- l1 形式的点积上界：`|∑_j a_j δ_j| ≤ M·∑_j |δ_j|`，只要 `∀j, |a_j| ≤ M`。 -/
lemma abs_dot_le_mul_l1 (a δ : Fin d → ℝ) (M : ℝ) (hM : ∀ j, |a j| ≤ M) :
    |∑ j, a j * δ j| ≤ M * ∑ j, |δ j| := by
  have h1 : |∑ j, a j * δ j| ≤ ∑ j, |a j * δ j| := Finset.abs_sum_le_sum_abs _ _
  have h2 : ∑ j, |a j * δ j| = ∑ j, |a j| * |δ j| := by
    simp [abs_mul]
  have h3 : ∑ j, |a j| * |δ j| ≤ ∑ j, M * |δ j| := by
    refine Finset.sum_le_sum ?_
    intro j _
    exact mul_le_mul_of_nonneg_right (hM j) (abs_nonneg _)
  have h4 : ∑ j, M * |δ j| = M * ∑ j, |δ j| := by
    rw [Finset.mul_sum]
  linarith

/-- 命题 S7（区域隶属的稳定性，单竞争类）：
若对 `c'` 有余量 `γ ≤ s_c(z)-s_c'(z)`，且扰动满足 `M·ρ < γ`
（`M` 是 `u_c-u_c'` 的逐坐标上界，`ρ` 是 δ 的 l1 半径），则 `z+δ` 仍满足对 `c'` 的判据。 -/
theorem region_stable_pair (u : Fin K → Fin d → ℝ) (b : Fin K → ℝ) (z δ : Fin d → ℝ)
    (c c' : Fin K) (γ M ρ : ℝ)
    (hmargin : γ ≤ score u b z c - score u b z c')
    (hM : ∀ j, |u c j - u c' j| ≤ M) (hMnn : 0 ≤ M)
    (hrho : (∑ j, |δ j|) ≤ ρ)
    (hsmall : M * ρ < γ) :
    score u b (fun j => z j + δ j) c' ≤ score u b (fun j => z j + δ j) c := by
  have hb : |∑ j, (u c j - u c' j) * δ j| ≤ M * ρ := by
    have h1 := abs_dot_le_mul_l1 (fun j => u c j - u c' j) δ M hM
    have h2 : M * ∑ j, |δ j| ≤ M * ρ := mul_le_mul_of_nonneg_left hrho hMnn
    exact le_trans h1 h2
  have hlow : -(M * ρ) ≤ ∑ j, (u c j - u c' j) * δ j := by
    refine le_trans (neg_le_neg hb) (neg_abs_le _)
  have hneg : -γ < ∑ j, (u c j - u c' j) * δ j := by
    have h2 : -γ < -(M * ρ) := neg_lt_neg hsmall
    exact lt_of_lt_of_le h2 hlow
  have hpos : 0 < (score u b z c - score u b z c')
      + ∑ j, (u c j - u c' j) * δ j := by linarith
  have hdiff := score_sub_add u b z δ c c'
  have hgt : 0 < score u b (fun j => z j + δ j) c
      - score u b (fun j => z j + δ j) c' := by
    rw [hdiff]
    exact hpos
  exact le_of_lt (sub_pos.mp hgt)

/-- 命题 S8 第 1 部分：类均值对类内零和扰动逐坐标不变。 -/
theorem class_mean_of_zero_sum {m : ℕ} (_hm : 0 < m) (z δ : Fin m → Fin d → ℝ)
    (hzero : ∀ j, ∑ k, δ k j = 0) (j : Fin d) :
    (m : ℝ)⁻¹ * ∑ k, (z k j + δ k j) = (m : ℝ)⁻¹ * ∑ k, z k j := by
  rw [Finset.sum_add_distrib, hzero j, add_zero]

/-- 命题 S8 第 1 部分（损失形式）：属性项只通过类均值依赖样本 ⇒ 类内零和扰动不改变它。 -/
theorem attr_invariant_of_zero_sum {m : ℕ} (hm : 0 < m)
    (z δ : Fin m → Fin d → ℝ) (hzero : ∀ j, ∑ k, δ k j = 0)
    (g : (Fin d → ℝ) → ℝ) :
    g (fun j => (m : ℝ)⁻¹ * ∑ k, (z k j + δ k j))
      = g (fun j => (m : ℝ)⁻¹ * ∑ k, z k j) := by
  have h : (fun j => (m : ℝ)⁻¹ * ∑ k, (z k j + δ k j))
      = (fun j => (m : ℝ)⁻¹ * ∑ k, z k j) := by
    funext j
    exact class_mean_of_zero_sum hm z δ hzero j
  rw [h]

/-- 命题 S8 第 2 部分：沿类内对比方向 `t·δ` 的整条直线为常值（方向导数恒 0）。 -/
theorem attr_dir_deriv_zero {m : ℕ} (hm : 0 < m)
    (z δ : Fin m → Fin d → ℝ) (hzero : ∀ j, ∑ k, δ k j = 0)
    (g : (Fin d → ℝ) → ℝ) (t : ℝ) :
    g (fun j => (m : ℝ)⁻¹ * ∑ k, (z k j + t * δ k j))
      = g (fun j => (m : ℝ)⁻¹ * ∑ k, z k j) := by
  refine attr_invariant_of_zero_sum hm z (fun k j => t * δ k j) ?_ g
  intro j
  rw [← Finset.mul_sum, hzero j, mul_zero]

/-- 命题 S9（稀释）：`n` 个 token 中只有第 0 个带系数 `a`、其余为 0，
则行均值在该方向的系数是 `a/n`。 -/
theorem mean_dilutes {N : ℕ} (hN : 0 < N) (a : ℝ) :
    (N : ℝ)⁻¹ * ∑ k : Fin N, (if k = ⟨0, hN⟩ then a else 0) = a / N := by
  have hmem : (⟨0, hN⟩ : Fin N) ∈ (Finset.univ : Finset (Fin N)) := Finset.mem_univ _
  rw [Finset.sum_eq_single (⟨0, hN⟩ : Fin N)]
  · simp [div_eq_mul_inv, mul_comm]
  · intro b _ hb
    simp [hb]
  · intro h
    exact absurd hmem h

/-- S10：B=1 跨 step 记忆的代理类均值。`m` 为 stop-grad 历史原型，
`z` 为当前样本；代码采用 β·m+(1−β)·z。 -/
noncomputable def emaProxy (β : ℝ) (m z : Fin d → ℝ) : Fin d → ℝ :=
  fun j => β * m j + (1 - β) * z j

/-- β=0 时代理恰为当前样本，因此失去 S8 的类内零和不变性前提。
这只证明代数退化，不证明训练必然塌缩。 -/
theorem emaProxy_beta_zero (m z : Fin d → ℝ) :
    emaProxy 0 m z = z := by
  funext j
  simp [emaProxy]

/-- β=1 时代理恰为冻结历史原型，当前 z 不进入代理；
这里不处理 g 不可微或 0·∇g 的 NaN 实现问题。 -/
theorem emaProxy_beta_one (m z : Fin d → ℝ) :
    emaProxy 1 m z = m := by
  funext j
  simp [emaProxy]

/-- 代理对当前样本的仿射微分系数是 1−β（这里以显式线性增量表示，
不形式化任意 g 的链式法则或 autograd）。 -/
theorem emaProxy_add_delta (β : ℝ) (m z δ : Fin d → ℝ) :
    emaProxy β m (z + δ) = fun j => emaProxy β m z j + (1 - β) * δ j := by
  funext j
  simp only [emaProxy, Pi.add_apply]
  ring

end SemanticRegion
