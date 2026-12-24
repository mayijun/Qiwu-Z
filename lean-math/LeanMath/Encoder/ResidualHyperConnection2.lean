import Mathlib

/-!
# n=2 mHC 双随机残差混合的最小代数（DEV §2.2.303）

对应 mHC（Manifold-Constrained Hyper-Connections）把残差连接矩阵限制在
2×2 双随机（Birkhoff）多面体上的特例。对 n=2，任意非负行/列和为 1 的矩阵
只有参数 `a ∈ [0,1]`：

  `B(a) = [[a, 1-a], [1-a, a]]`

本文件只证明有限维线性代数事实：
1. `mix2_mean`：残差混合保持两条 stream 的和/均值（列和为 1）。
2. `mix2_one` / `mix2_zero`：`a=1` 为恒等，`a=0` 为交换。
3. `mix2_comp`：双随机矩阵乘积封闭，仍为 `B(a*b+(1-a)*(1-b))`。
4. `mix2_half_kills_difference`：`a=1/2` 把反对称流 `(x,-x)` 压成 0，
   说明“非扩张”不等于“保多样性”，平均数矩阵会造成 stream 共识塌缩。
5. `mix2_norm_le`：`0≤a≤1` 时对 max-范数非扩张（不放大信号）。

边界：只覆盖 n=2、对称同参数双随机矩阵的代数性质；不包含可学习
`H_pre/H_post`、分支注入 `F` 的 Lipschitz 性、优化动力学、训练收益或
跨 token 秩；不证明 mHC 优于普通残差，也不构成实现授权。
-/

namespace ResidualHyperConnection2

section Algebra

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- 2 条残差流的对称双随机混合 `B(a)`；`a=1` 恒等，`a=0` 交换。 -/
def mix2 (a : ℝ) (p : E × E) : E × E :=
  (a • p.1 + (1 - a) • p.2, (1 - a) • p.1 + a • p.2)

/-- 双随机残差混合保持两条 stream 的和（因而保持均值）。 -/
theorem mix2_mean (a : ℝ) (p : E × E) :
    (mix2 a p).1 + (mix2 a p).2 = p.1 + p.2 := by
  simp only [mix2]
  module

/-- `a=1` 退化为恒等映射（identity mapping property）。 -/
theorem mix2_one (p : E × E) : mix2 1 p = p := by
  simp [mix2]

/-- `a=0` 退化为两条 stream 交换。 -/
theorem mix2_zero (p : E × E) : mix2 0 p = (p.2, p.1) := by
  simp [mix2]

/-- 双随机矩阵对乘法封闭：两次混合等价于参数为 `a*b+(1-a)*(1-b)` 的单次混合。 -/
theorem mix2_comp (a b : ℝ) (p : E × E) :
    mix2 a (mix2 b p) = mix2 (a * b + (1 - a) * (1 - b)) p := by
  ext <;> simp only [mix2] <;> module

/-- `a=1/2`（均匀平均）把反对称流 `(x,-x)` 压成零：非扩张不保证 stream 多样性。 -/
theorem mix2_half_kills_difference (x : E) :
    mix2 (1 / 2) (x, -x) = (0, 0) := by
  ext <;> simp only [mix2] <;> module

end Algebra

section Normed

variable {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- `0≤a≤1` 时 `mix2` 对两条 stream 的 max-范数非扩张（不放大信号）。 -/
theorem mix2_norm_le (a : ℝ) (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (p : F × F) :
    max ‖(mix2 a p).1‖ ‖(mix2 a p).2‖ ≤ max ‖p.1‖ ‖p.2‖ := by
  set M := max ‖p.1‖ ‖p.2‖
  have hM1 : ‖p.1‖ ≤ M := le_max_left _ _
  have hM2 : ‖p.2‖ ≤ M := le_max_right _ _
  have h1a : 0 ≤ 1 - a := by linarith
  have hbound : ∀ (u v : F), ‖u‖ ≤ M → ‖v‖ ≤ M →
      ‖a • u + (1 - a) • v‖ ≤ M := by
    intro u v hu hv
    have hnorm : ‖a • u + (1 - a) • v‖ ≤ a * ‖u‖ + (1 - a) * ‖v‖ := by
      calc
        ‖a • u + (1 - a) • v‖
            ≤ ‖a • u‖ + ‖(1 - a) • v‖ := norm_add_le _ _
        _ = a * ‖u‖ + (1 - a) * ‖v‖ := by
              rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
                abs_of_nonneg ha0, abs_of_nonneg h1a]
    have h1 : a * ‖u‖ ≤ a * M := mul_le_mul_of_nonneg_left hu ha0
    have h2 : (1 - a) * ‖v‖ ≤ (1 - a) * M := mul_le_mul_of_nonneg_left hv h1a
    have hsum : a * M + (1 - a) * M = M := by ring
    linarith
  have hcomp1 : ‖(mix2 a p).1‖ ≤ M := by
    change ‖a • p.1 + (1 - a) • p.2‖ ≤ M
    exact hbound p.1 p.2 hM1 hM2
  have hcomp2 : ‖(mix2 a p).2‖ ≤ M := by
    change ‖(1 - a) • p.1 + a • p.2‖ ≤ M
    have h := hbound p.2 p.1 hM2 hM1
    simpa [add_comm] using h
  exact max_le hcomp1 hcomp2

end Normed

end ResidualHyperConnection2
