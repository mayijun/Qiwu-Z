import Mathlib

/-!
DEV §2.2.124.5 / v82：重定帧的两个核。

v81 的 toy 说"更新共享主干后旧模态几何不变、旧读出全坏"，这依赖两条数学事实：

1. **右乘正交换基保 Gram**：$Y\mapsto YQ$（$Q^\top Q=I$）不改变
   $(YQ)(YQ)^\top=YY^\top$，所以 Procrustes 距离为 0——旧模态的**相对几何**
   没变，变的只是坐标基（`gram_invariant`）。
2. **零 Procrustes 距离不保证旧读出可用**：一维见证 $y_0=1$、$y_1=-1$，
   距离 $\min_R\lVert y_1R-y_0\rVert=0$（$R=-1$），但拿旧 $w=1$ 直接读
   $s=1$ 的误差是 $|{-1}-1|/1=2$（`stale_readout_witness`）。所以"几何不变"
   不能替代重认证。
3. **一维适配器存在**：帧符号 $p_b,p_c\in\{\pm1\}$ 时 $r=p_cp_b$ 满足
   $r^2=1$ 且 $p_cr=p_b$（`adapter_exists_1d`）——新模态用适配器对齐到冻结
   主干在代数上是可实现的。

边界：只覆盖正交换基与一维符号见证；不证适配器的可学习性、容量、真实特征的
非正交性（v55），也不构成任何生产默认或训练收益依据。
-/

namespace TrunkRegauge

open Matrix

/-- 右乘正交矩阵不改变 Gram 矩阵：换基不改变相对几何。 -/
theorem gram_invariant {n d : Type*} [Fintype n] [Fintype d] [DecidableEq d]
    (Y : Matrix n d ℝ) (Q : Matrix d d ℝ) (hQ : Q * Qᵀ = (1 : Matrix d d ℝ)) :
    (Y * Q) * (Y * Q)ᵀ = Y * Yᵀ := by
  rw [Matrix.transpose_mul]
  calc (Y * Q) * (Qᵀ * Yᵀ) = Y * (Q * (Qᵀ * Yᵀ)) := by
        rw [Matrix.mul_assoc]
    _ = Y * (Q * Qᵀ * Yᵀ) := by rw [← Matrix.mul_assoc Q Qᵀ Yᵀ]
    _ = Y * ((1 : Matrix d d ℝ) * Yᵀ) := by rw [hQ]
    _ = Y * Yᵀ := by rw [Matrix.one_mul]

/-- 旧读出误差 $|y_1w-s|/|s|$。 -/
noncomputable def staleError (y1 w s : ℝ) : ℝ := |y1 * w - s| / |s|

/-- 一维见证：Procrustes 距离为 0，旧读出误差仍可以是 2（最大值）。 -/
theorem stale_readout_witness :
    min |(-1 : ℝ) - 1| |(-1 : ℝ) * (-1) - 1| = 0 ∧
      staleError (-1) 1 1 = 2 := by
  constructor
  · norm_num
  · norm_num [staleError]

/-- 一维适配器存在：$r=p_cp_b$ 把 $p_c$ 对齐到 $p_b$，且 $r$ 仍是正交（$r^2=1$）。 -/
theorem adapter_exists_1d {pb pc : ℝ} (hb : pb ^ 2 = 1) (hc : pc ^ 2 = 1) :
    ∃ r : ℝ, r ^ 2 = 1 ∧ pc * r = pb := by
  refine ⟨pc * pb, ?_, ?_⟩
  · nlinarith [hb, hc]
  · linear_combination pb * hc

end TrunkRegauge
