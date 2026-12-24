import Mathlib

/-!
# §2.2.297 零均值 Token 低秩连接器适配器（MT-LRA）的代数边界

冻结图像连接器输出 `p_t` 之前，对冻结 SigLIP token 特征 `u_t` 做逐样本中心化
`ũ_t = u_t - \bar u`，再用零初始化低秩残差修正连接器输出：

`Δp_t = A (B ũ_t),   p'_t = p_t + Δp_t`

其中 `A : H×r`、`B : r×D`（`B` 零初始化，`A` 初始正交、可训练）。
本文件形式化：

1. `sum_centered_eq_zero` / `residual_sum_zero`：逐 token 中心化使残差 token 和恒为 0，
   因而 `mean_preserved`：连接器输出 token 均值对任意 B 精确不变。
2. `residual_zero_B` / `out_zero_B`：B=0 时残差和输出逐项等于冻结连接器基线（恒等初值）。
3. `residual_decompose`：任意 token 残差落在固定 r 个 `A` 列向量的张成中（结构低秩 ≤ r）。
4. `residual_sqNorm_eq`：若 `A` 列正交，残差平方范数等于 r 维系数平方和；
   `residual_sqNorm_le` 给出由输入中心化范数与 B 系数界控制的范数上界。
5. `out_mean_preserved`：适配器输出 token 均值精确保持；仅陈述连接器输出层，
   不声称下游冻结前端/核心/最终 Z 的均值不变（非线性混合后的边界在文档中注明）。

不证明优化收敛、训练收益、源 token 准确率、反塌缩或抗语义泄漏；不证明 A 在训练后
保持正交；不覆盖 bf16 数值、B>1 或多卡差异。
-/

namespace ConnectorTokenAdapter

open scoped BigOperators

noncomputable section

/-- 平方欧氏范数。 -/
def sqNorm {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, (x i) ^ 2

/-- 每样本 token 均值。 -/
def tokenMean {L D : ℕ} (_hL : (L : ℝ) ≠ 0) (U : Fin L → Fin D → ℝ) : Fin D → ℝ :=
  fun d => (∑ t : Fin L, U t d) / (L : ℝ)

/-- 逐 token 中心化特征。 -/
def centered {L D : ℕ} (hL : (L : ℝ) ≠ 0) (U : Fin L → Fin D → ℝ)
    (t : Fin L) : Fin D → ℝ :=
  fun d => U t d - tokenMean hL U d

/-- 中心化后每个 token 维度上的和为零。 -/
theorem sum_centered_eq_zero {L D : ℕ} (hL : (L : ℝ) ≠ 0)
    (U : Fin L → Fin D → ℝ) (d : Fin D) :
    ∑ t : Fin L, centered hL U t d = 0 := by
  unfold centered tokenMean
  rw [Finset.sum_sub_distrib]
  have hconst : ∑ t : Fin L, (∑ s : Fin L, U s d) / (L : ℝ) =
      (L : ℝ) * ((∑ s : Fin L, U s d) / (L : ℝ)) := by
    simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  rw [hconst]
  field_simp [hL]
  ring

/-- 低秩残差：`res_t = A (B ũ_t)`。 -/
def residual {L D H r : ℕ} (A : Fin H → Fin r → ℝ) (B : Fin r → Fin D → ℝ)
    (Uc : Fin L → Fin D → ℝ) (t : Fin L) : Fin H → ℝ :=
  fun h => ∑ k : Fin r, A h k * (∑ d : Fin D, B k d * Uc t d)

/-- 残差在连接器输出 token 上的和为零（逐输出维）。 -/
theorem residual_sum_zero {L D H r : ℕ} (A : Fin H → Fin r → ℝ)
    (B : Fin r → Fin D → ℝ) (Uc : Fin L → Fin D → ℝ)
    (hUc : ∀ d : Fin D, ∑ t : Fin L, Uc t d = 0) (h : Fin H) :
    ∑ t : Fin L, residual A B Uc t h = 0 := by
  unfold residual
  rw [Finset.sum_comm]
  have hinner : ∀ k : Fin r,
      ∑ t : Fin L, A h k * (∑ d : Fin D, B k d * Uc t d) = 0 := by
    intro k
    have hswap : ∑ t : Fin L, (∑ d : Fin D, B k d * Uc t d) =
        ∑ d : Fin D, B k d * (∑ t : Fin L, Uc t d) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl ?_
      intro d _
      rw [Finset.mul_sum]
    rw [← Finset.mul_sum, hswap]
    simp [hUc]
  refine Finset.sum_eq_zero ?_
  intro k _
  exact hinner k

/-- 零初始化 B：残差逐项为零。 -/
theorem residual_zero_B {L D H r : ℕ} (A : Fin H → Fin r → ℝ)
    (Uc : Fin L → Fin D → ℝ) :
    residual A (0 : Fin r → Fin D → ℝ) Uc = 0 := by
  funext t h
  simp [residual]

/-- 适配器输出（冻结基连接器输出 `P` + 残差）。 -/
def adapterOut {L D H r : ℕ} (A : Fin H → Fin r → ℝ) (B : Fin r → Fin D → ℝ)
    (P : Fin L → Fin H → ℝ) (Uc : Fin L → Fin D → ℝ) (t : Fin L) : Fin H → ℝ :=
  fun h => P t h + residual A B Uc t h

/-- B=0 时适配器输出逐项等于冻结连接器基线。 -/
theorem out_zero_B {L D H r : ℕ} (A : Fin H → Fin r → ℝ) (P : Fin L → Fin H → ℝ)
    (Uc : Fin L → Fin D → ℝ) :
    adapterOut A (0 : Fin r → Fin D → ℝ) P Uc = P := by
  funext t h
  simp [adapterOut, residual_zero_B]

/-- 连接器输出 token 均值精确保持（仅在适配器输出层）。 -/
theorem mean_preserved {L D H r : ℕ} (A : Fin H → Fin r → ℝ)
    (B : Fin r → Fin D → ℝ) (P : Fin L → Fin H → ℝ) (Uc : Fin L → Fin D → ℝ)
    (hUc : ∀ d : Fin D, ∑ t : Fin L, Uc t d = 0) (h : Fin H) :
    ∑ t : Fin L, adapterOut A B P Uc t h = ∑ t : Fin L, P t h := by
  unfold adapterOut
  simp [Finset.sum_add_distrib]
  rw [residual_sum_zero A B Uc hUc h]

/-- 残差的 r 列分解：每个 token 残差是固定 r 个 A 列向量的线性组合。 -/
def colA {H r : ℕ} (A : Fin H → Fin r → ℝ) (k : Fin r) : Fin H → ℝ :=
  fun h => A h k

def coeff {L D r : ℕ} (B : Fin r → Fin D → ℝ)
    (Uc : Fin L → Fin D → ℝ) (t : Fin L) (k : Fin r) : ℝ :=
  ∑ d : Fin D, B k d * Uc t d

theorem residual_decompose {L D H r : ℕ} (A : Fin H → Fin r → ℝ)
    (B : Fin r → Fin D → ℝ) (Uc : Fin L → Fin D → ℝ) (t : Fin L) :
    residual A B Uc t = fun h =>
      ∑ k : Fin r, coeff B Uc t k * colA A k h := by
  funext h
  simp [residual, coeff, colA, mul_comm]

/-- `A` 的列正交（初始正交帧假设；训练后是否保持不在本文件证明）。 -/
def OrthonormalCols {H r : ℕ} (A : Fin H → Fin r → ℝ) : Prop :=
  ∀ k k' : Fin r, ∑ h : Fin H, A h k * A h k' = if k = k' then 1 else 0

/-- 列正交时，残差平方范数等于 r 维系数平方和。 -/
theorem residual_sqNorm_eq {L D H r : ℕ} (A : Fin H → Fin r → ℝ)
    (hA : OrthonormalCols A) (B : Fin r → Fin D → ℝ)
    (Uc : Fin L → Fin D → ℝ) (t : Fin L) :
    sqNorm (residual A B Uc t) = ∑ k : Fin r, (coeff B Uc t k) ^ 2 := by
  unfold sqNorm
  calc
    ∑ h : Fin H, (residual A B Uc t h) ^ 2
        = ∑ h : Fin H, ∑ k : Fin r, ∑ k' : Fin r,
            A h k * A h k' * (coeff B Uc t k * coeff B Uc t k') := by
          refine Finset.sum_congr rfl ?_
          intro h _
          rw [residual_decompose]
          simp only [sq]
          rw [Finset.sum_mul_sum]
          refine Finset.sum_congr rfl ?_
          intro k _
          refine Finset.sum_congr rfl ?_
          intro k' _
          simp [colA]
          ring
    _ = ∑ k : Fin r, ∑ k' : Fin r,
          (∑ h : Fin H, A h k * A h k') *
            (coeff B Uc t k * coeff B Uc t k') := by
          rw [Finset.sum_comm]
          simp only [Finset.sum_mul, mul_assoc]
          refine Finset.sum_congr rfl ?_
          intro k _
          rw [Finset.sum_comm]
    _ = ∑ k : Fin r, (coeff B Uc t k) ^ 2 := by
          refine Finset.sum_congr rfl ?_
          intro k _
          rw [Finset.sum_eq_single k]
          · rw [hA k k]
            simp [sq]
          · intro k' _ hk'
            have hne : k' ≠ k := hk'
            rw [hA k k']
            rw [if_neg (Ne.symm hne)]
            ring
          · intro hk
            exact (hk (Finset.mem_univ k)).elim

/-- 任意 B 下，若每个 token 的系数平方和受 C 控制，则残差范数受 `r*C` 控制。 -/
theorem residual_sqNorm_le {L D H r : ℕ} (A : Fin H → Fin r → ℝ)
    (hA : OrthonormalCols A) (B : Fin r → Fin D → ℝ)
    (Uc : Fin L → Fin D → ℝ) (t : Fin L) {C : ℝ}
    (hC : ∀ k : Fin r, (coeff B Uc t k) ^ 2 ≤ C) :
    sqNorm (residual A B Uc t) ≤ (r : ℝ) * C := by
  rw [residual_sqNorm_eq A hA B Uc t]
  have hsum : ∑ k : Fin r, (coeff B Uc t k) ^ 2 ≤ ∑ k : Fin r, C := by
    exact Finset.sum_le_sum (fun k _ => hC k)
  simpa [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] using hsum


/-- 固定下游梯度 `g` 对适配器残差输出的线性化一阶项（有限和形式）。 -/
def gradInner {L H : ℕ} (g : Fin L → Fin H → ℝ) (X : Fin L → Fin H → ℝ) : ℝ :=
  ∑ t : Fin L, ∑ h : Fin H, g t h * X t h

/-- T5：`B` 的线性化梯度系数恒等式（有限和展开；非自动微分/优化收敛证明）。 -/
theorem gradInner_residual_eq {L D H r : ℕ}
    (A : Fin H → Fin r → ℝ) (B : Fin r → Fin D → ℝ)
    (Uc : Fin L → Fin D → ℝ) (g : Fin L → Fin H → ℝ) :
    gradInner g (residual A B Uc) =
      ∑ t : Fin L, ∑ h : Fin H, ∑ k : Fin r, ∑ d : Fin D,
        (g t h * A h k * Uc t d) * B k d := by
  unfold gradInner residual
  refine Finset.sum_congr rfl ?_
  intro t _
  refine Finset.sum_congr rfl ?_
  intro h _
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl ?_
  intro k _
  rw [Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl ?_
  intro d _
  ring

/-- 可加性/边界：残差只依赖当前样本中心化后的 token；不引入跨样本统计。 -/
theorem adapterOut_depends_on_sample {L D H r : ℕ} (A : Fin H → Fin r → ℝ)
    (B : Fin r → Fin D → ℝ) (P : Fin L → Fin H → ℝ) (Uc : Fin L → Fin D → ℝ) :
    adapterOut A B P Uc = fun t h => P t h + residual A B Uc t h := rfl

end
end ConnectorTokenAdapter
