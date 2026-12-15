import Mathlib

/-! # 行均值读出 vs 集合读出：两条可证边界（DEV §3.19.8.12 / C404 严格颜色探针）

2026-12-15 的严格颜色探针（配对分离 5 折 × 3 折种子 + 收缩质心，n=55）给出：
学生文本码在 4 类颜色上 **.276–.333 ≈ 机会 .25**，同一批行的教师 `p_t` 是 **.865**；
把行均值换成 max / 末位池化仍是 .277 / .288；图像侧学生码与教师码在像素标签上
**完全相同（.426 = .426）**。也就是说缺口在**文本侧、head 之前**，且不是池化形式
能救的。本文件为此提供两条形式边界（不是收益声明）：

1. `ratio_transformed` / `fisher_ratio_range_invariant`（S17）：Fisher 判别比
   `⟪v,Δ⟫² / (vᵀSv)` 在**任意可逆线性坐标变换**下取到的比值集合完全不变。
   → 白化、旋转、ridge/λ 收缩这类**事后线性读出**都无法提高最优线性判据的
   可分辨性；只有改变池化（非线性）、改变 encoder 或换非线性读出才可能。
   这解释了 §15.3 / §16.4 / §16.7 三条事后路线为何全部否证。
2. `mean_cannot_separate`（S18）：存在两组 token，其**行均值相同**但最大值不同。
   → 任何只依赖行均值的读出（对均值的任意函数）给这两组相同读数；集合读出
   （max / top-k / Chamfer）可以分开。这是“把池化从均值换成集合匹配”的必要性，
   也是 S9 的 \(1/n\) 稀释在**集合层面**的对应命题。

**边界（必须一起读）。**
- S17 只约束**线性**判据：非线性读出（核方法、MLP）在同一向量上可能取到更高判别比；
  本文的实测（.276–.333）也是线性（余弦质心）探针，因此它证明的是“线性事后读出无效”，
  不是“池化码里绝对没有颜色信息”。
- S17 要求映射**可逆**：低秩投影 / 去掉子空间是**不可逆**的，只可能降低判别比，
  不在“不变”结论内（方向是单侧的）。
- S18 只说明均值读出**丢失区分能力**，不说明集合读出一定可学、不说明 Chamfer 目标的
  优化性质；Chamfer 自身的退化解（两侧都塌成一点时损失为 0）必须由反塌缩项排除，
  该条件不在本文件证明范围内。
- 两条命题都不涉及生成收益、不涉及 B=1 方差、不声称语义区域 \(R_c\) 已成立。
-/

open scoped BigOperators Matrix
open Finset Matrix

namespace SetVsMeanReadout

variable {d : ℕ}

/-- Fisher 判别比：两类均值差 `Δ`、共同协方差 `S`，线性读出方向 `v`。
`ratio S Δ v = ⟪v,Δ⟫² / (vᵀ S v)`（分母可取 0，Lean 上按全函数处理）。 -/
noncomputable def ratio (S : Matrix (Fin d) (Fin d) ℝ) (Δ v : Fin d → ℝ) : ℝ :=
  (v ⬝ᵥ Δ) ^ 2 / (v ⬝ᵥ (S *ᵥ v))

/-- 点积与矩阵乘的转置恒等式：`x ⬝ᵥ (A *ᵥ y) = (Aᵀ *ᵥ x) ⬝ᵥ y`。 -/
theorem dot_mulVec (A : Matrix (Fin d) (Fin d) ℝ) (x y : Fin d → ℝ) :
    x ⬝ᵥ (A *ᵥ y) = (Aᵀ *ᵥ x) ⬝ᵥ y := by
  rw [← Matrix.transpose_transpose A,
    Matrix.dotProduct_transpose_mulVec (A := Aᵀ) (x := x) (y := y)]
  exact dotProduct_comm _ _

/-- **S17 核心恒等式**：前置任意线性映射 `M` 后，在像方向 `Mᵀ *ᵥ v` 上取到的比值
与原问题完全相同。（`M` 无需可逆；可逆性只在下面的“集合相等”里用到。） -/
theorem ratio_transformed (M S : Matrix (Fin d) (Fin d) ℝ) (Δ v : Fin d → ℝ) :
    ratio ((M * S) * Mᵀ) (M *ᵥ Δ) v = ratio S Δ (Mᵀ *ᵥ v) := by
  unfold ratio
  rw [dot_mulVec M v Δ]
  congr 1
  rw [← Matrix.mulVec_mulVec (v := v) (M := M * S) (N := Mᵀ),
    ← Matrix.mulVec_mulVec (v := Mᵀ *ᵥ v) (M := M) (N := S)]
  rw [dot_mulVec M v (S *ᵥ (Mᵀ *ᵥ v))]

/-- 可达 Fisher 比集合。 -/
noncomputable def ratioSet (S : Matrix (Fin d) (Fin d) ℝ) (Δ : Fin d → ℝ) : Set ℝ :=
  {r | ∃ v, r = ratio S Δ v}

/-- **S17（可逆线性不变性）**：`M` 可逆时，前置 `M` 不改变可达 Fisher 比集合。
即白化 / 旋转 / ridge 收缩等**事后线性读出**既不能提高也不能降低最优线性判别比。 -/
theorem fisher_ratio_range_invariant (M S : Matrix (Fin d) (Fin d) ℝ) (Δ : Fin d → ℝ)
    (hM : IsUnit M) :
    ratioSet ((M * S) * Mᵀ) (M *ᵥ Δ) = ratioSet S Δ := by
  ext r
  constructor
  · rintro ⟨v, rfl⟩
    exact ⟨Mᵀ *ᵥ v, ratio_transformed M S Δ v⟩
  · rintro ⟨u, rfl⟩
    have hMT : IsUnit Mᵀ := (Matrix.isUnit_transpose (A := M)).2 hM
    obtain ⟨v, hv⟩ := (Matrix.mulVec_surjective_iff_isUnit (A := Mᵀ)).2 hMT u
    exact ⟨v, by rw [ratio_transformed, hv]⟩

/-- **S18（均值读出无法区分同均值的不同集合）**：存在两组 token，行均值相同但最大值不同。
第一组 `![1, -1]`（有一个 token 携带单位属性），第二组 `![0, 0]`（没有任何 token 携带）。 -/
theorem mean_cannot_separate :
    ∃ A B : Fin 2 → ℝ, (∑ k, A k) = (∑ k, B k) ∧ max (A 0) (A 1) ≠ max (B 0) (B 1) := by
  refine ⟨![1, -1], ![0, 0], ?_, ?_⟩
  · simp
  · simp

/-- S18 的推论：**任何**只依赖行均值的读出（对均值的任意函数 `f`）在这两组上读数相同。 -/
theorem mean_readout_blind (f : ℝ → ℝ) :
    ∃ A B : Fin 2 → ℝ, f (∑ k, A k) = f (∑ k, B k) ∧
      max (A 0) (A 1) ≠ max (B 0) (B 1) := by
  obtain ⟨A, B, hsum, hmax⟩ := mean_cannot_separate
  exact ⟨A, B, by rw [hsum], hmax⟩

end SetVsMeanReadout
