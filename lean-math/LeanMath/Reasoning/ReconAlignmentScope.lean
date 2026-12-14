import Mathlib

/-! # 重建与反塌缩不能构成对齐约束（DEV，`math/dev.md` §3.20.8）

本文件只形式化两条与优化动力学无关的有限代数命题，用来关闭
「用跨模态生成/重建 + 反塌缩逼迫对齐」这一方向：

1. **E1a（重建对联合分布零约束）**：若允许编码器读取对方模态的输入，则对任意
   联合样本集 `(xᵢ k, xₜ k)`，都存在编码器/解码器使两条重建误差同时为零。
   见证是 `zᵢ := xₜ`、`zₜ := xᵢ`、两个解码器取恒等。因此**只含重建项的损失，
   其零集对联合分布没有任何筛选作用**；约束只能来自编码器局部性（E1b）、
   解码器容量或码率，而不是「重建」这个目标形状本身。
   对照命题 `not_zeroRecon_of_local_encoder` 给出反面：编码器只读本模态时，
   常数模态 + 非平凡模态的组合不可零重建——约束来自数据，不来自损失。

2. **E2（反塌缩零集与零对齐交集非空）**：构造 16 点等概率联合分布
   `p = (i, j) ↦ (dir i, dir j)`，使两个边缘二阶矩都等于单位阵 `I`，
   而交叉二阶矩为零。于是任何以 `I` 为健康点（`L 1 = 0`）的反塌缩损失在该
   见证上取零，同时两个模态在二阶意义上完全正交。**谱势族 / GSP / 核谱势的
   定义域是单个对称矩阵，交叉块不在其中**，所以加大反塌缩权重既不能排除
   这个解，也不能把解推向 `Σᵢₜ ≠ 0`。

**不覆盖**：真实 `d = 512` 谱分布、真实编码器与优化动力学、DDP、`B = 1`
可估计性、条件 Fano 的测度论版本（§3.20.8 的 E3 为 prose）、训练收益或收敛。
E2 的 `d = 2`、16 点是可枚举见证；协方差为 `I` 不排除高阶矩退化
（与 `GeneralizedSpectralAntiCollapse` 的高阶矩 witness 相容）。
-/

namespace ReconAlignmentScope

/-! ## 1. E1a：允许跨模态读取时，重建对联合分布零约束 -/

section ZeroRecon

variable {ι α : Type*}

/-- **E1a**：对任意索引集 `ι`（代表任意有限联合分布的支撑）与任意样本对
`(xᵢ, xₜ)`，存在编码器/解码器使两条跨模态重建误差同时为零。

见证：`Eᵢ := id`（直接读 `xₜ`）、`Eₜ := id`（直接读 `xᵢ`）、`Dᵢ := id`、`Dₜ := id`。
故零重建集合包含**全部**联合分布，重建目标本身不提供对齐约束。 -/
theorem zeroRecon_allJoint (xi xt : ι → α) :
    ∃ (Ei Et : α → α) (Di Dt : α → α),
      (∀ k, Dt (Ei (xt k)) = xt k) ∧ (∀ k, Di (Et (xi k)) = xi k) :=
  ⟨id, id, id, id, fun _ => rfl, fun _ => rfl⟩

/-- E1a 的推论：重建损失的全局零解与 `xi`、`xt` 的具体取值无关。
权重只影响求和，不影响逐点为零的见证，故用 `∀ k` 形式陈述即可。 -/
theorem reconZeroSet_unconstrained (xi xt : ι → α) :
    ∃ (Ei Et : α → α) (Di Dt : α → α),
      (∀ k, Dt (Ei (xt k)) = xt k) ∧ (∀ k, Di (Et (xi k)) = xi k) :=
  zeroRecon_allJoint xi xt

/-- **E1b 的对照（反面）**：编码器只读本模态时，零重建并非对所有联合分布可达。
取 `ι = Bool`、`xᵢ ≡ ()`（常数模态）、`xₜ = id`：任何只读 `()` 的编码器输出
与样本无关，故解码器不可能同时对 `false` 与 `true` 输出精确。
这条说明约束来自**数据**（`xᵢ` 是否携带 `xₜ` 的信息），不来自重建损失的形状。 -/
theorem not_zeroRecon_of_local_encoder :
    ¬ ∃ (Z : Type) (Ei : Unit → Z) (Dt : Z → Bool),
        ∀ b : Bool, Dt (Ei ()) = b := by
  rintro ⟨Z, Ei, Dt, h⟩
  exact Bool.false_ne_true ((h false).symm.trans (h true))

end ZeroRecon

/-! ## 2. E2：16 点见证——边缘各向同性、交叉块为零 -/

/-- 四个二维方向 `(±1, ±1)`。均匀取值时协方差恰为 `I`：
`(1/4)((1,1)(1,1)ᵀ + (1,-1)(1,-1)ᵀ + (-1,1)(-1,1)ᵀ + (-1,-1)(-1,-1)ᵀ) = I`。
取整数方向避免 `√2` 的化简，同时保留「协方差 = I」这一反塌缩健康条件。 -/
def dir : Fin 4 → Fin 2 → ℝ := ![![1, 1], ![1, -1], ![-1, 1], ![-1, -1]]

/-- 外积 `u vᵀ`。 -/
def outer (u v : Fin 2 → ℝ) : Matrix (Fin 2) (Fin 2) ℝ := fun i j => u i * v j

/-- 每个坐标上的四个方向之和为零。 -/
theorem dir_sum_coord (i : Fin 2) : (∑ k : Fin 4, dir k i) = 0 := by
  fin_cases i <;> simp [dir, Fin.sum_univ_four]

/-- 四个方向的外积和为 `4 • 1`：对角元 `1+1+1+1 = 4`，非对角 `1-1-1+1 = 0`。 -/
theorem dir_outer_sum :
    (∑ k : Fin 4, outer (dir k) (dir k))
      = (4 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [outer, dir, Fin.sum_univ_four]
  all_goals norm_num

/-- `p.1` 边缘在 16 点等概率下的二阶矩之和为 `16 • 1`
（每个 `i` 对 4 个 `j` 重复一次，共 `4 • (4 • 1)`）。 -/
theorem joint_marginal_sum_fst :
    (∑ p : Fin 4 × Fin 4, outer (dir p.1) (dir p.1))
      = (16 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Fintype.sum_prod_type, Fin.sum_univ_four, outer, dir]
  all_goals norm_num

/-- `p.2` 边缘：与 `p.1` 同分布，故同样为 `16 • 1`。 -/
theorem joint_marginal_sum_snd :
    (∑ p : Fin 4 × Fin 4, outer (dir p.2) (dir p.2))
      = (16 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Fintype.sum_prod_type, Fin.sum_univ_four, outer, dir]
  all_goals norm_num

/-- 交叉块为零：`Σ_{i,j} dir i dir jᵀ = (Σ_i dir i)(Σ_j dir j)ᵀ = 0`。 -/
theorem joint_cross_cov_zero :
    (∑ p : Fin 4 × Fin 4, outer (dir p.1) (dir p.2)) = 0 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Fintype.sum_prod_type, Fin.sum_univ_four, outer, dir]

/-- 归一化：`(1/16) • (16 • M) = M`。 -/
theorem normalize_sixteen (M : Matrix (Fin 2) (Fin 2) ℝ) :
    (1 / 16 : ℝ) • ((16 : ℝ) • M) = M := by
  rw [smul_smul, show (1 / 16 : ℝ) * 16 = 1 by norm_num, one_smul]

/-- **E2 主定理**：存在 16 点等概率联合分布，使两个边缘二阶矩都等于单位阵、
交叉二阶矩为零。即「反塌缩满分」与「二阶完全不对齐」可以同时成立。 -/
theorem isotropicMarginals_zeroCrossCov :
    (∑ p : Fin 4 × Fin 4, (1 / 16 : ℝ) • outer (dir p.1) (dir p.1)
        = (1 : Matrix (Fin 2) (Fin 2) ℝ)) ∧
    (∑ p : Fin 4 × Fin 4, (1 / 16 : ℝ) • outer (dir p.2) (dir p.2)
        = (1 : Matrix (Fin 2) (Fin 2) ℝ)) ∧
    (∑ p : Fin 4 × Fin 4, (1 / 16 : ℝ) • outer (dir p.1) (dir p.2)) = 0 := by
  refine ⟨?_, ?_, ?_⟩
  · rw [← Finset.smul_sum, joint_marginal_sum_fst, normalize_sixteen]
  · rw [← Finset.smul_sum, joint_marginal_sum_snd, normalize_sixteen]
  · rw [← Finset.smul_sum, joint_cross_cov_zero, smul_zero]

/-- **E2 的谱侧弱形式**：任何以单位阵为健康点（`L 1 = 0`）的反塌缩损失，
在该见证的两个边缘上取值为零。

谱势 `L_ρ(C) = Σᵢ ρ(λᵢ(C))` 在 `C = I` 时取零，依赖 §2.2.10 已证的
`spectralPenalty_zero_iff_isotropic`（谱全 1 ⟺ 零损失）；本文件不复述谱定理，
只把「`C = I`」这一代数事实暴露给任何满足 `L 1 = 0` 的损失。 -/
theorem anticollapse_zero_on_witness
    (L : Matrix (Fin 2) (Fin 2) ℝ → ℝ) (hL : L 1 = 0) :
    L (∑ p : Fin 4 × Fin 4, (1 / 16 : ℝ) • outer (dir p.1) (dir p.1)) = 0 := by
  rw [isotropicMarginals_zeroCrossCov.1, hL]

/-- 两个边缘分布**完全相同**（都取四个 `dir` 值、等概率），但联合分布是乘积，
交叉块为零。故「边缘分布匹配」不能推出「联合对齐」；对齐必须由联合量约束。 -/
theorem sameMarginals_not_aligned :
    (∑ p : Fin 4 × Fin 4, (1 / 16 : ℝ) • outer (dir p.1) (dir p.1)
        = (1 : Matrix (Fin 2) (Fin 2) ℝ)) ∧
    (∑ p : Fin 4 × Fin 4, (1 / 16 : ℝ) • outer (dir p.2) (dir p.2)
        = (1 : Matrix (Fin 2) (Fin 2) ℝ)) ∧
    (∑ p : Fin 4 × Fin 4, (1 / 16 : ℝ) • outer (dir p.1) (dir p.2)) = 0 :=
  isotropicMarginals_zeroCrossCov

end ReconAlignmentScope
