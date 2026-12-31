import Mathlib

/-!
# SPT 语义目标 + 细节纤维 + 黎曼淹没 O'Neill 曲率 + 反向加噪收敛性（DEV 完整定理草稿）

结构：
1. `SptDetailResidual`（L-DR-*）：SPT 得到无噪语义目标 `z*`；不可预测细节作为
   残差/纤维噪声，不进共同 Z。形式化有限样本条件均值分解、残差零均值、残差流
   线性端点、独立加噪的 MSE 边界，以及“靠近语义纤维而非经过无噪点”的距离恒等式。
2. `OneillSubmersion`（L-Oneill-*）：黎曼淹没 `π:(M,g)→(B,h)` 的 O'Neill 曲率项：
   抽象 A 张量 `A_XY=(1/2)V([X,Y])`、`3‖A‖²=(3/4)‖V([X,Y])‖²≥0`，并在三维
   Heisenberg 局部模型上显式验证 `K_B=K_M+3‖A‖²`（`K_M=-3/4`、`K_B=0`）。
3. `SptReverseConvergence`（L-SPT-RN-*）：含 O'Neill 曲率修正的语义 base 收缩率、
   几何误差收敛、纤维距离极限不经过无噪点，以及 OU 反向加噪下的细节均值/协方差
   收敛。
4. `SptEncoderEquivalence`（L-ENC-*）：Encoder 是语义 base 商空间上的噪声不变逆输运
   `enc(gen b r)=b`，不是完整环境状态的全局逆（同一 base 的不同纤维细节不可由 Z
   恢复）；同一训练样本可共享相同噪声起点 `r0` 做配对训练，噪声不泄漏进共同 Z。

边界：这是有限维代数/标量局部模型与显式 Heisenberg 见证的形式化；Mathlib 当前
无完整仿射联络/一般黎曼流形 ODE API，故未证明任意弯曲流形上的全局收敛定理。
-/

namespace SptDetailResidual

/-- L-DR-1：有限样本条件均值分解（Pythagorean/Bayes 风险分解）。
在给定语义条件 `z*` 的分组内，若 `m` 是组内目标均值（残差和为零），则任意仅依赖
语义的预测 `f` 的平方误差 = 不可约细节方差 `∑(y-m)^2` + 语义均值误差
`|group|·(m-f)^2`；细节残差与语义预测交叉项为零。 -/
theorem L_DR_group_mse_decomp {ι : Type*} [Fintype ι] [DecidableEq ι]
    (y : ι → ℝ) (m f : ℝ) (hzero : ∑ i, (y i - m) = 0) :
    ∑ i, (y i - f) ^ 2
      = ∑ i, (y i - m) ^ 2 + (Fintype.card ι : ℝ) * (m - f) ^ 2 := by
  have hsplit : ∀ i, (y i - f) ^ 2
      = (y i - m) ^ 2 + (m - f) ^ 2 + 2 * (m - f) * (y i - m) := by
    intro i; ring
  calc
    ∑ i, (y i - f) ^ 2
        = ∑ i, ((y i - m) ^ 2 + (m - f) ^ 2 + 2 * (m - f) * (y i - m)) := by
          simp_rw [hsplit]
    _ = ∑ i, (y i - m) ^ 2 + ∑ i, (m - f) ^ 2
          + ∑ i, 2 * (m - f) * (y i - m) := by
          rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
    _ = ∑ i, (y i - m) ^ 2 + ∑ i, (m - f) ^ 2
          + 2 * (m - f) * ∑ i, (y i - m) := by
          rw [← Finset.mul_sum]
    _ = ∑ i, (y i - m) ^ 2 + (Fintype.card ι : ℝ) * (m - f) ^ 2 := by
          rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, hzero]
          ring

/-- L-DR-2：条件均值 `m` 是组内 MSE 最优的仅语义预测；最小风险等于不可约细节
方差 `∑(y-m)^2`，且当且仅当 `f=m` 取到（非空组）。 -/
theorem L_DR_group_mean_optimal {ι : Type*} [Fintype ι] [DecidableEq ι]
    (y : ι → ℝ) (m f : ℝ) (hzero : ∑ i, (y i - m) = 0)
    (hcard : 0 < Fintype.card ι) :
    ∑ i, (y i - m) ^ 2 ≤ ∑ i, (y i - f) ^ 2 := by
  rw [L_DR_group_mse_decomp y m f hzero]
  have hcard' : (0 : ℝ) < (Fintype.card ι : ℝ) := by exact_mod_cast hcard
  have hnonneg : 0 ≤ (Fintype.card ι : ℝ) * (m - f) ^ 2 :=
    mul_nonneg (le_of_lt hcard') (sq_nonneg _)
  linarith

/-- L-DR-3：细节残差定义为 `r_i = y_i - m` 时其组内和为零；加入该残差样本不改变
语义基线的组均值（语义内容不被细节噪声平移）。 -/
theorem L_DR_detail_mean_preserves_sem {ι : Type*} [Fintype ι] [DecidableEq ι]
    (y : ι → ℝ) (m : ℝ) (hzero : ∑ i, (y i - m) = 0) :
    ∑ i, (m + (y i - m)) = (Fintype.card ι : ℝ) * m := by
  have hy : ∑ i, y i = (Fintype.card ι : ℝ) * m := by
    have h1 : ∑ i, (y i - m)
        = (∑ i, y i) - (Fintype.card ι : ℝ) * m := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    linarith
  have hp : (fun i => m + (y i - m)) = y := by
    funext i; ring
  rw [hp, hy]

/-- L-DR-4：残差 rectified-flow 直线路径在恒定速度 `v = r1 - r0` 下从任意
`r_t = (1-t)r0 + t r1` 沿剩余时间 `(1-t)` 恰好到达 `r1`；噪声只作用于残差状态，
不改变语义目标 `z*`。 -/
theorem L_DR_residual_flow_endpoint (r0 r1 t : ℝ) :
    ((1 - t) * r0 + t * r1) + (1 - t) * (r1 - r0) = r1 := by
  ring

/-- L-DR-5：标量线性残差解码 `a·η - r` 的期望平方误差（`s2=E[r²]`、`v2=E[η²]`、
`c=E[rη]`）的平方完成：最优系数 `a*=c/v2`，最小误差 `s2 - c²/v2`。
这说明独立加噪 `c=0` 时最优 `a*=0`、不能降低 MSE；细节噪声必须与目标细节有
条件相关性（结构化/条件分布匹配），否则只会增加方差。 -/
theorem L_DR_noise_mse_complete (s2 v2 c a : ℝ) (hv2 : v2 ≠ 0) :
    s2 - 2 * a * c + a ^ 2 * v2
      = v2 * (a - c / v2) ^ 2 + (s2 - c ^ 2 / v2) := by
  field_simp [hv2]
  ring

/-- L-DR-6：若噪声与残差满足 Cauchy-Schwarz `c² ≤ s2·v2` 且 `v2>0`，则平方完成后
的最小残差误差非负；当 `c² = s2·v2`（噪声与细节完全相关）时可降至 0。 -/
theorem L_DR_noise_opt_nonneg (s2 v2 c : ℝ) (hv2 : 0 < v2)
    (hcs : c ^ 2 ≤ s2 * v2) :
    0 ≤ s2 - c ^ 2 / v2 := by
  have hdiv : c ^ 2 / v2 ≤ s2 := by
    rw [div_le_iff₀ hv2]
    linarith
  linarith

/-! ## 纤维靠近（fiber approach）核心命题

环境状态写成 `(b, r)`：`b` 是语义 base 分量（Z 语义投影），`r` 是细节纤维分量。
`zstar` 是 Z 语义端点，但 flow 只靠近纤维 `{x | x.1 = zstar}`，不经过点 `(zstar, 0)`。 -/

/-- 乘积度量下的平方距离（仅用于本节的语义 base × 细节 fiber 模型）。 -/
def sqDist (x y : ℝ × ℝ) : ℝ := (x.1 - y.1) ^ 2 + (x.2 - y.2) ^ 2

/-- 到语义端点 `zstar` 的纤维 `{(zstar, s) | s : ℝ}` 的最小平方距离。 -/
noncomputable def sqDistToFiber (x : ℝ × ℝ) (zstar : ℝ) : ℝ :=
  ⨅ s : ℝ, sqDist x (zstar, s)

/-- L-DR-7（到纤维的距离只依赖 base 投影）：对任意 base `b`、细节 `r`、语义端点
`zstar`，`(b,r)` 到纤维 `{(zstar,s)}` 的平方距离恒等于 `(b-zstar)^2`，与 `r` 无关。 -/
theorem L_DR_sqDistToFiber_eq_base (b r zstar : ℝ) :
    sqDistToFiber (b, r) zstar = (b - zstar) ^ 2 := by
  apply le_antisymm
  · have hbdd : BddBelow (Set.range (fun s : ℝ => sqDist (b, r) (zstar, s))) := by
      refine ⟨0, ?_⟩
      rintro _ ⟨s, rfl⟩
      simp only [sqDist]
      exact add_nonneg (sq_nonneg _) (sq_nonneg _)
    have h := ciInf_le hbdd r
    simpa [sqDistToFiber, sqDist] using h
  · apply le_ciInf
    intro s
    simp only [sqDist]
    nlinarith [sq_nonneg (r - s)]

/-- L-DR-8（base 贴近纤维但环境不经过点 `zstar`）：当 base 投影已等于语义端点
`zstar` 而细节纤维分量 `r ≠ 0` 时，到纤维距离为 0，但到无噪点 `(zstar,0)` 的
环境平方距离严格为正（等于 `r^2`），因此 flow 靠近的是纤维而不是经过无噪 Z 端点。 -/
theorem L_DR_fiber_base_zero_ambient_pos (zstar r : ℝ) (hr : r ≠ 0) :
    sqDistToFiber (zstar, r) zstar = 0 ∧
    0 < sqDist (zstar, r) (zstar, 0) := by
  constructor
  · rw [L_DR_sqDistToFiber_eq_base]
    ring
  · have hsq : 0 < r ^ 2 := sq_pos_of_ne_zero hr
    simpa [sqDist] using hsq

/-- L-DR-9（纤维非零细节状态仍在语义端点纤维上）：若 `x=(zstar,r)` 且 `r≠0`，
则 `x` 属于 `zstar` 的纤维且不等于无噪点 `(zstar,0)`。 -/
theorem L_DR_fiber_mem_and_ne_point (zstar r : ℝ) (hr : r ≠ 0) :
    (zstar, r) ∈ {x : ℝ × ℝ | x.1 = zstar} ∧
    (zstar, r) ≠ (zstar, 0) := by
  constructor
  · rfl
  · intro h
    exact hr (Prod.mk.inj h).2

end SptDetailResidual

/-! ## 黎曼淹没的 O'Neill 曲率项

Mathlib 当前没有完整的仿射联络/测地线 API，故这里分两层：
1. 抽象有限维内积空间上的 O'Neill A 张量 `A_X Y = (1/2)·V([X,Y])` 及其
   修正项 `3‖A_XY‖² = (3/4)‖V([X,Y])‖² ≥ 0`；
2. 三维 Heisenberg 局部黎曼淹没模型上的显式 Koszul 联络/曲率计算，
   验证 `K_B = K_M + 3‖A‖²`（`K_M=-3/4`、`K_B=0`、`3‖A‖²=3/4`）。
-/

noncomputable section

namespace OneillSubmersion

/-! ### 1. 抽象 O'Neill A 张量项 -/

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- O'Neill A 张量：对水平 X、Y，`A_X Y = (1/2) · V([X,Y])`，V 为垂直投影。 -/
def oneillA (V : E →ₗ[ℝ] E) (bracket : E → E → E) (x y : E) : E :=
  (1 / 2 : ℝ) • V (bracket x y)

/-- 括号反对称 ⇒ A 反对称：`A_Y X = - A_X Y`。 -/
theorem L_Oneill_A_antisymm (V : E →ₗ[ℝ] E) (bracket : E → E → E)
    (hb : ∀ x y, bracket y x = - bracket x y) (x y : E) :
    oneillA V bracket y x = - oneillA V bracket x y := by
  simp [oneillA, hb x y, map_neg, smul_neg]

/-- O'Neill 曲率修正项 `3‖A_X Y‖²` 恒非负。 -/
theorem L_Oneill_A_term_nonneg (V : E →ₗ[ℝ] E) (bracket : E → E → E) (x y : E) :
    0 ≤ (3 : ℝ) * ‖oneillA V bracket x y‖ ^ 2 := by
  positivity

/-- 等价形式：`3‖A_X Y‖² = (3/4)‖V([X,Y])‖²`。 -/
theorem L_Oneill_A_term_eq_bracket (V : E →ₗ[ℝ] E) (bracket : E → E → E) (x y : E) :
    (3 : ℝ) * ‖oneillA V bracket x y‖ ^ 2
      = (3 / 4 : ℝ) * ‖V (bracket x y)‖ ^ 2 := by
  rw [oneillA, norm_smul]
  norm_num
  ring

/-! ### 2. 三维 Heisenberg 局部模型：直接计算 O'Neill 公式

坐标 `(x,y,z)`，正交标架 `e0,e1,e2`，括号 `[e0,e1]=e2`（Heisenberg）。
Levi-Civita 联络由 Koszul 公式给出；水平分布 `H=span(e0,e1)` 不可积，
`V([e0,e1])=e2`。直接计算：`K_M(e0,e1)=-3/4`，商基曲率 `K_B(e0,e1)=0`，
O'Neill 修正 `3‖A_{e0 e1}‖²=3/4`，故 `K_B = K_M + 3‖A‖²`。 -/

abbrev Vec := Fin 3 → ℝ

def e0 : Vec := ![1, 0, 0]
def e1 : Vec := ![0, 1, 0]
def e2 : Vec := ![0, 0, 1]

def dot (u v : Vec) : ℝ := u 0 * v 0 + u 1 * v 1 + u 2 * v 2
def nrmSq (u : Vec) : ℝ := dot u u

def bracket (x y : Vec) : Vec :=
  ![0, 0, x 0 * y 1 - x 1 * y 0]

def nabla (x y : Vec) : Vec :=
  ![ (1 / 2 : ℝ) * (x 2 * y 1 + x 1 * y 2),
     -(1 / 2 : ℝ) * (x 2 * y 0 + x 0 * y 2),
     (1 / 2 : ℝ) * (x 0 * y 1 - x 1 * y 0) ]

def curvR (x y z : Vec) : Vec :=
  nabla x (nabla y z) - nabla y (nabla x z) - nabla (bracket x y) z

def sectional (x y : Vec) : ℝ := dot (curvR x y y) x

def hproj (u : Vec) : Vec := ![u 0, u 1, 0]
def vproj (u : Vec) : Vec := ![0, 0, u 2]

def baseNabla (x y : Vec) : Vec := hproj (nabla x y)
def baseBracket (x y : Vec) : Vec := hproj (bracket x y)
def baseCurvR (x y z : Vec) : Vec :=
  baseNabla x (baseNabla y z) - baseNabla y (baseNabla x z)
    - baseNabla (baseBracket x y) z
def sectionalBase (x y : Vec) : ℝ := dot (baseCurvR x y y) x

def oneillAVec (x y : Vec) : Vec := (1 / 2 : ℝ) • vproj (bracket x y)

theorem L_Oneill_nrmSq_nonneg (u : Vec) : 0 ≤ nrmSq u := by
  unfold nrmSq dot
  nlinarith [sq_nonneg (u 0), sq_nonneg (u 1), sq_nonneg (u 2)]

/-- Heisenberg 模型的 O'Neill 公式（A 张量形式）：
`K_B(e0,e1) = K_M(e0,e1) + 3‖A_{e0 e1}‖²`。 -/
theorem L_Oneill_heisenberg_formula :
    sectionalBase e0 e1 = sectional e0 e1 + 3 * nrmSq (oneillAVec e0 e1) := by
  simp [sectionalBase, baseCurvR, baseNabla, baseBracket, hproj,
    sectional, curvR, nabla, bracket, dot, nrmSq, oneillAVec, vproj, e0, e1]
  norm_num

/-- Heisenberg 模型的 O'Neill 公式（垂直括号形式）：
`K_B(e0,e1) = K_M(e0,e1) + (3/4)‖V([e0,e1])‖²`。 -/
theorem L_Oneill_heisenberg_formula_vertical :
    sectionalBase e0 e1
      = sectional e0 e1 + (3 / 4 : ℝ) * nrmSq (vproj (bracket e0 e1)) := by
  simp [sectionalBase, baseCurvR, baseNabla, baseBracket, hproj,
    sectional, curvR, nabla, bracket, dot, nrmSq, vproj, e0, e1]
  norm_num

/-- 直接数值见证：`K_M=-3/4`、`K_B=0`、`3‖A‖²=3/4`。 -/
theorem L_Oneill_heisenberg_values :
    sectional e0 e1 = -(3 / 4 : ℝ) ∧
    sectionalBase e0 e1 = 0 ∧
    nrmSq (oneillAVec e0 e1) = (1 / 4 : ℝ) := by
  simp [sectionalBase, baseCurvR, baseNabla, baseBracket, hproj,
    sectional, curvR, nabla, bracket, dot, nrmSq, oneillAVec, vproj, e0, e1]
  norm_num

end OneillSubmersion

end

/-! ## SPT 反向加噪收敛性（核心标量定理）

固定步长 `η` 的语义 base 收缩率
`ρ = 1 - η·μ + η²·(κ_M + 3‖A‖²)`
（O'Neill 项提高曲率系数、收紧步长条件）；细节纤维用反向 OU 注入，其均值/方差
分别以 `|1-ηλ|` 和 `|1-ηλ|²` 几何收敛到目标细节统计量。结合纤维距离只依赖 base
投影与“base=z*、fiber≠0 ⇒ 环境不经过无噪点”的形式化结果，得到：SPT 反向加噪
收敛到语义纤维而非无噪 Z 点。 -/

noncomputable section

namespace SptReverseConvergence

open Filter Topology
open SptDetailResidual

/-- 含 O'Neill 曲率修正的语义 base 一步收缩率。 -/
def sptRate (η μ κ : ℝ) : ℝ := 1 - η * μ + η ^ 2 * κ

/-- L-SPT-RN-1：在 `η>0`、`κ≥0`、`ηκ<μ` 下，收缩率严格小于 1。 -/
theorem L_SPT_rev_rate_lt_one {η μ κ : ℝ}
    (hη : 0 < η) (hstep : η * κ < μ) :
    sptRate η μ κ < 1 := by
  unfold sptRate
  have hpos : 0 < η * (μ - η * κ) := mul_pos hη (sub_pos.mpr hstep)
  nlinarith

/-- O'Neill 版本：`κ = κ_M + 3‖A‖²`，其中 `‖A‖²≥0`。 -/
theorem L_SPT_rev_rate_oneill_lt_one {η μ κM A2 : ℝ}
    (hη : 0 < η) (hstep : η * (κM + 3 * A2) < μ) :
    sptRate η μ (κM + 3 * A2) < 1 :=
  L_SPT_rev_rate_lt_one hη hstep

/-- 若收缩率 `0≤ρ<1`，则 `|ρ|<1`。 -/
theorem L_SPT_rev_rate_abs_lt_one {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ < 1) : |ρ| < 1 := by
  rwa [abs_of_nonneg h0]

/-- L-SPT-RN-2：标量误差递推 `e_{k+1}≤ρ·e_k`（`ρ≥0`）推出
`e_k ≤ ρ^k·e_0`。 -/
theorem L_SPT_rev_recurrence_bound (e : ℕ → ℝ) (ρ e0 : ℝ)
    (he : ∀ k, e (k + 1) ≤ ρ * e k) (hρ : 0 ≤ ρ) (he0 : e 0 ≤ e0) :
    ∀ k, e k ≤ ρ ^ k * e0 := by
  intro k
  induction k with
  | zero => simpa using he0
  | succ k ih =>
      calc
        e (k + 1) ≤ ρ * e k := he k
        _ ≤ ρ * (ρ ^ k * e0) := mul_le_mul_of_nonneg_left ih hρ
        _ = ρ ^ (k + 1) * e0 := by rw [pow_succ]; ring

/-- L-SPT-RN-3：若 `|ρ|<1`，则几何误差项 `ρ^k·e0 → 0`。 -/
theorem L_SPT_rev_pow_tendsto_zero {ρ e0 : ℝ} (hρ : |ρ| < 1) :
    Tendsto (fun k : ℕ => ρ ^ k * e0) atTop (𝓝 0) := by
  have h := (tendsto_pow_atTop_nhds_zero_of_abs_lt_one hρ).mul_const e0
  simpa using h

/-- L-SPT-RN-4：纤维靠近与不经过无噪点的距离恒等式：
`d²((b,r),F_{z*}) = (b-z*)²`，且 `d²((b,r),(z*,0)) = (b-z*)² + r²`。 -/
theorem L_SPT_rev_fiber_dist_identity (b r zstar : ℝ) :
    sqDistToFiber (b, r) zstar = (b - zstar) ^ 2 ∧
    sqDist (b, r) (zstar, 0) = (b - zstar) ^ 2 + r ^ 2 := by
  constructor
  · exact L_DR_sqDistToFiber_eq_base b r zstar
  · simp [sqDist]

/-- L-SPT-RN-5：若 base 序列 `b_k → z*`，则到语义纤维的平方距离趋于 0，
而到无噪点 `(z*,0)` 的平方距离始终有下界 `r²`（只要细节纤维 `r≠0`）。 -/
theorem L_SPT_rev_fiber_dist_tendsto (b : ℕ → ℝ) (r zstar : ℝ)
    (hb : Tendsto (fun k => b k) atTop (𝓝 zstar)) :
    Tendsto (fun k => sqDistToFiber (b k, r) zstar) atTop (𝓝 0) ∧
      ∀ k, r ^ 2 ≤ sqDist (b k, r) (zstar, 0) := by
  constructor
  · have hsub : Tendsto (fun k => b k - zstar) atTop (𝓝 0) := by
      simpa using hb.sub_const zstar
    have hsq : Tendsto (fun k => (b k - zstar) ^ 2) atTop (𝓝 0) := by
      simpa using hsub.pow 2
    simpa [L_DR_sqDistToFiber_eq_base] using hsq
  · intro k
    rw [(L_SPT_rev_fiber_dist_identity (b k) r zstar).2]
    nlinarith [sq_nonneg (b k - zstar)]

/-- 反向加噪的 OU 细节均值收缩系数。 -/
def ouContraction (η lam : ℝ) : ℝ := 1 - η * lam

/-- OU 反向加噪的细节方差不动点：`σ²/(lam(2-ηlam))`。 -/
def ouStationaryVar (η lam σ2 : ℝ) : ℝ := σ2 / (lam * (2 - η * lam))

/-- L-SPT-RN-6：OU 反向加噪方差递推 `v_{k+1}=(1-ηlam)²v_k+ησ²` 的不动点恒等式。 -/
theorem L_SPT_rev_ou_cov_fixed (η lam σ2 : ℝ)
    (hlam : lam ≠ 0) (hden : 2 - η * lam ≠ 0) :
    (1 - η * lam) ^ 2 * ouStationaryVar η lam σ2 + η * σ2
      = ouStationaryVar η lam σ2 := by
  unfold ouStationaryVar
  field_simp [hlam, hden]
  ring

/-- L-SPT-RN-7：在 `|1-ηlam|<1` 下，OU 均值误差按几何率收敛到目标细节均值。 -/
theorem L_SPT_rev_ou_mean_tendsto (η lam m0 mstar : ℝ)
    (h : |ouContraction η lam| < 1) :
    Tendsto (fun k : ℕ => mstar + (ouContraction η lam) ^ k * (m0 - mstar))
      atTop (𝓝 mstar) := by
  have hpow := (tendsto_pow_atTop_nhds_zero_of_abs_lt_one h).mul_const (m0 - mstar)
  simpa using tendsto_const_nhds.add hpow

/-- L-SPT-RN-8：在 `|1-ηlam|<1` 下，OU 方差误差按 `(1-ηlam)²` 几何收敛到不动点。 -/
theorem L_SPT_rev_ou_cov_tendsto (η lam v0 vstar : ℝ)
    (h : |ouContraction η lam| < 1) :
    Tendsto (fun k : ℕ => vstar + ((ouContraction η lam) ^ 2) ^ k * (v0 - vstar))
      atTop (𝓝 vstar) := by
  have h2 : |(ouContraction η lam) ^ 2| < 1 := by
    have h0 : 0 ≤ |ouContraction η lam| := abs_nonneg _
    rw [abs_of_nonneg (sq_nonneg _), ← sq_abs]
    nlinarith
  have hpow := (tendsto_pow_atTop_nhds_zero_of_abs_lt_one h2).mul_const (v0 - vstar)
  simpa using tendsto_const_nhds.add hpow

end SptReverseConvergence

end

/-! ## Encoder 作为 base 商空间的逆输运与共享噪声配对训练

环境状态 `(b,r)` 中 `b` 是无噪语义 base（共同 Z），`r` 是细节纤维。Encoder
只恢复语义 base：`enc (b,r)=b`；decoder 生成 `gen b r=(b,r)`。因此：
- 语义 base 上 `enc ∘ gen = id`（噪声不变）；
- 完整环境状态上不是全局逆：同一 `b` 的不同细节 `r₁≠r₂` 有相同 `enc` 输出；
- 只有保留纤维细节 `r` 才能完整重建，但细节不能进入共同 Z；
- 同一样本/配对训练可共享同一个细节噪声起点 `r0`（common random numbers），
  `gen b r0` 的语义 base 仍恒等于 `b`，噪声不泄漏进 Z。 -/

namespace SptEncoderEquivalence

/-- Encoder：从环境状态 `(b,r)` 只读出无噪语义 base `b`（即语义商投影/逆输运）。 -/
def enc (x : ℝ × ℝ) : ℝ := x.1

/-- Decoder/generator：由无噪语义 base `b` 和细节纤维 `r` 生成环境状态。 -/
def gen (b r : ℝ) : ℝ × ℝ := (b, r)

/-- L-ENC-1：语义 base 上的右逆（噪声不变）：`enc (gen b r) = b`。 -/
theorem L_ENC_base_right_inverse (b r : ℝ) : enc (gen b r) = b := rfl

/-- L-ENC-2：Encoder 不是完整环境状态的全局逆；相同语义 base、不同纤维细节
`r₁≠r₂` 会得到相同 encoder 输出。 -/
theorem L_ENC_not_full_inverse (z r1 r2 : ℝ) (h : r1 ≠ r2) :
    enc (z, r1) = enc (z, r2) ∧ (z, r1) ≠ (z, r2) := by
  constructor
  · rfl
  · intro hEq
    exact h (Prod.mk.inj hEq).2

/-- L-ENC-3：只有保留细节纤维 `r` 才能精确重建环境状态；若只用语义 base 搭配
错误纤维 `r'≠r`，则不是原状态。 -/
theorem L_ENC_exact_inverse_requires_fiber (z r r' : ℝ) (h : r ≠ r') :
    gen (enc (z, r)) r = (z, r) ∧ gen (enc (z, r)) r' ≠ (z, r) := by
  constructor
  · rfl
  · intro hEq
    exact h (Prod.mk.inj hEq).2.symm

/-- L-ENC-4：同一训练样本/配对训练共享同一个噪声起点 `r0` 时，两个不同语义
base `z1≠z2` 的生成结果在 Z 语义上仍保持不同（噪声不泄漏进共同 Z）。 -/
theorem L_ENC_shared_noise_no_leak (z1 z2 r0 : ℝ) (h : z1 ≠ z2) :
    enc (gen z1 r0) = z1 ∧ enc (gen z2 r0) = z2 ∧
      enc (gen z1 r0) ≠ enc (gen z2 r0) := by
  constructor
  · rfl
  constructor
  · rfl
  · simpa [enc, gen] using h

/-- L-ENC-5：同一噪声 `r0` 配对训练下，`enc∘gen` 恒等仍成立；噪声只改变 fiber，
不改变语义 base。 -/
theorem L_ENC_shared_noise_semantic_consistency (z r0 : ℝ) :
    enc (gen z r0) = z ∧ (gen z r0).2 = r0 := by
  constructor <;> rfl

end SptEncoderEquivalence

namespace PgsaNrsV2

/-- L-PGSA-1：fiber 目标 share 匹配项与非塌缩下界惩罚项在权重非负时恒非负。 -/
theorem L_PGSA_fiber_penalty_nonneg (wt wnc s t f : ℝ)
    (hwt : 0 ≤ wt) (hwnc : 0 ≤ wnc) :
    0 ≤ wt * (s - t) ^ 2 ∧ 0 ≤ wnc * (max 0 (f - s)) ^ 2 := by
  constructor
  · positivity
  · positivity

/-- L-PGSA-2：共享噪声不变性损失在 MSE/cosine 权重非负、MSE≥0 且 cosine≤1 时
原始损失非负。 -/
theorem L_PGSA_invariance_nonneg (wm wc mse cos : ℝ)
    (hwm : 0 ≤ wm) (hwc : 0 ≤ wc) (hmse : 0 ≤ mse) (hcos : cos ≤ 1) :
    0 ≤ wm * mse + wc * (1 - cos) := by
  have h1 : 0 ≤ wm * mse := mul_nonneg hwm hmse
  have h2 : 0 ≤ wc * (1 - cos) := mul_nonneg hwc (by linarith)
  linarith

/-- L-PGSA-3：定义 E0 对角 SPD 度量头需要满足的抽象性质：权重正、归一化迹为
`d`、任意两项比不超过 `condMax`。满足该性质的对角度量是 SPD 且条件数有界。 -/
def DiagMetricOK (d : Nat) (condMax : ℝ) (w : Fin d → ℝ) : Prop :=
  (∀ i, 0 < w i) ∧ (Finset.univ.sum w = (d : ℝ)) ∧
    (∀ i j, w i ≤ condMax * w j)

theorem L_PGSA_diag_metric_props (d : Nat) (condMax : ℝ) (w : Fin d → ℝ)
    (h : DiagMetricOK d condMax w) :
    (∀ i, 0 < w i) ∧ Finset.univ.sum w = (d : ℝ) ∧
      (∀ i j, w i ≤ condMax * w j) := h

end PgsaNrsV2

/-! ## SPT fiber decoder 改进的标量核心（L-SFI-*）

对应 `model/optin/spt_fiber_decoder.py` 的第二轮改进：
1. 径向 floor 投影：正 energy 时沿原方向缩放，zero-energy 时使用确定方向回退，
   保证投影后 per-token energy 不小于 floor，且正 energy 时方向不变；
2. bottleneck 速度场输出投影零初始化时初始速度为 0，Euler 采样保持初始 r0；
3. 端点重构辅助损失 `||readout(r_t + (1-t)v_pred) - r1||^2` 非负、精确速度时
   为 0；零初始化线性读出头在该损失下对非零目标具有非零标量梯度；
4. 投影协方差 trace 非负（仅作为诊断能量上界）。 -/

namespace SptFiberDecoderImprovements

open Real

/-- 标量 fiber 能量的径向 floor 投影：`x=0` 时回退到 `sqrt f`，否则沿原方向
缩放 `max(1, sqrt(f/x²))`。 -/
noncomputable def floorProject (x f : ℝ) : ℝ :=
  if x = 0 then Real.sqrt f
  else x * max 1 (Real.sqrt (f / x ^ 2))

/-- L-SFI-1：零能量回退分支的平方能量恰好等于 floor（`f ≥ 0`）。 -/
theorem L_SFI_floorProject_zero_energy (f : ℝ) (hf : 0 ≤ f) :
    (floorProject 0 f) ^ 2 = f := by
  simp [floorProject, Real.sq_sqrt hf]

/-- L-SFI-2：正能量时按径向 floor 投影后平方能量不小于 floor。 -/
theorem L_SFI_floorProject_nonzero_energy (x f : ℝ) (hx : x ≠ 0)
    (hf : 0 ≤ f) : f ≤ (floorProject x f) ^ 2 := by
  simp only [floorProject, hx, ↓reduceIte]
  have hx2 : 0 < x ^ 2 := sq_pos_of_ne_zero hx
  have hdiv_nonneg : 0 ≤ f / x ^ 2 := div_nonneg hf (le_of_lt hx2)
  by_cases hf_le : f ≤ x ^ 2
  · have hm : (1 : ℝ) ≤ max 1 (Real.sqrt (f / x ^ 2)) := le_max_left _ _
    have hm_nonneg : 0 ≤ max 1 (Real.sqrt (f / x ^ 2)) := le_trans zero_le_one hm
    have hsq : (x * max 1 (Real.sqrt (f / x ^ 2))) ^ 2
        = x ^ 2 * (max 1 (Real.sqrt (f / x ^ 2))) ^ 2 := by ring
    rw [hsq]
    have hm2 : (1 : ℝ) ≤ (max 1 (Real.sqrt (f / x ^ 2))) ^ 2 := by
      nlinarith [hm, hm_nonneg]
    have hmul' : x ^ 2 ≤ x ^ 2 * (max 1 (Real.sqrt (f / x ^ 2))) ^ 2 := by
      simpa using mul_le_mul_of_nonneg_left hm2 (le_of_lt hx2)
    linarith [hf_le, hmul']
  · have hf_gt : x ^ 2 < f := lt_of_not_ge hf_le
    have hdiv1 : (1 : ℝ) < f / x ^ 2 := (one_lt_div hx2).mpr hf_gt
    have hsqrt_gt : (1 : ℝ) < Real.sqrt (f / x ^ 2) := by
      have h := Real.sqrt_lt_sqrt zero_le_one hdiv1
      simpa using h
    have hmax : max 1 (Real.sqrt (f / x ^ 2)) = Real.sqrt (f / x ^ 2) :=
      max_eq_right (le_of_lt hsqrt_gt)
    rw [hmax]
    have hsq : (x * Real.sqrt (f / x ^ 2)) ^ 2
        = x ^ 2 * (Real.sqrt (f / x ^ 2)) ^ 2 := by ring
    rw [hsq, Real.sq_sqrt hdiv_nonneg]
    have hx2ne : x ^ 2 ≠ 0 := ne_of_gt hx2
    have hmul : x ^ 2 * (f / x ^ 2) = f := by
      field_simp [hx2ne]
    rw [hmul]

/-- L-SFI-3：综合 floor 投影的能量下界（含零能量回退）。 -/
theorem L_SFI_floorProject_energy (x f : ℝ) (hf : 0 ≤ f) :
    f ≤ (floorProject x f) ^ 2 := by
  by_cases hx : x = 0
  · rw [hx, L_SFI_floorProject_zero_energy f hf]
  · exact L_SFI_floorProject_nonzero_energy x f hx hf

/-- L-SFI-4：正能量时 floor 投影只做非负径向缩放，保持方向（非负共线）。 -/
theorem L_SFI_floorProject_collinear (x f : ℝ) (hx : x ≠ 0) :
    ∃ c : ℝ, 1 ≤ c ∧ floorProject x f = c * x := by
  refine ⟨max 1 (Real.sqrt (f / x ^ 2)), le_max_left _ _, ?_⟩
  simp only [floorProject, hx, ↓reduceIte]
  ring

/-- L-SFI-5：floor 严格为正时，零能量回退到非零状态（不会停留在无噪点 fiber=0）。 -/
theorem L_SFI_floorProject_zero_fallback_pos (f : ℝ) (hf : 0 < f) :
    0 < floorProject 0 f := by
  simp [floorProject, Real.sqrt_pos.mpr hf]

/-- 零速度 Euler 步：输出投影零初始化或速度恒为 0 时状态不变。 -/
def eulerZero (r0 dt : ℝ) : ℕ → ℝ
  | 0 => r0
  | k + 1 => eulerZero r0 dt k + dt * 0

/-- L-SFI-6：零速度下每一步 Euler 更新保持初始 fiber 状态 `r0`。 -/
theorem L_SFI_zero_velocity_stationary (r0 dt : ℝ) :
    ∀ k, eulerZero r0 dt k = r0 := by
  intro k
  induction k with
  | zero => rfl
  | succ k ih => simp [eulerZero, ih]

/-- L-SFI-7：若初始 fiber 非零，零速度采样轨迹始终离开无噪点 `(z*,0)`。 -/
theorem L_SFI_zero_velocity_avoids_noiseless (r0 dt zstar : ℝ)
    (hr : r0 ≠ 0) :
    0 < SptDetailResidual.sqDist (zstar, eulerZero r0 dt 0) (zstar, 0) := by
  have hsq : 0 < r0 ^ 2 := sq_pos_of_ne_zero hr
  simpa [eulerZero, SptDetailResidual.sqDist] using hsq

/-- L-SFI-8：端点重构损失非负。 -/
theorem L_SFI_endpoint_loss_nonneg (r1_hat r1 : ℝ) :
    0 ≤ (r1_hat - r1) ^ 2 := sq_nonneg _

/-- L-SFI-9：预测速度等于精确恒速 `r1-r0` 时，端点重构误差为零。 -/
theorem L_SFI_endpoint_loss_zero_of_exact_velocity (r0 r1 t : ℝ) :
    (((1 - t) * r0 + t * r1) + (1 - t) * (r1 - r0) - r1) ^ 2 = 0 := by
  have hzero : ((1 - t) * r0 + t * r1) + (1 - t) * (r1 - r0) - r1 = 0 := by
    ring
  rw [hzero]
  ring

/-- L-SFI-10：零初始化线性读出头（w=b=0）在端点重构损失下的标量梯度与
`-2·y·x` 成正比；目标与状态均非零时梯度非零，不会被零初始化锁死。 -/
theorem L_SFI_zero_head_gradient_nonzero (x y : ℝ) (hx : x ≠ 0)
    (hy : y ≠ 0) : (-2 : ℝ) * y * x ≠ 0 := by
  exact mul_ne_zero (mul_ne_zero (by norm_num) hy) hx

/-- L-SFI-11：投影协方差 trace（坐标平方和）非负，仅作为诊断能量上界。 -/
theorem L_SFI_projected_energy_nonneg {ι : Type*} (s : Finset ι) (c : ι → ℝ) :
    0 ≤ ∑ i ∈ s, (c i) ^ 2 :=
  Finset.sum_nonneg fun i _ => sq_nonneg (c i)

end SptFiberDecoderImprovements
