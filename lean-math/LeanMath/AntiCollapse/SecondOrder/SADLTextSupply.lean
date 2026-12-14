import Mathlib

/-! # 文本 head excitation-only SADL 的有限代数边界（math/dev.md §2.2.77）

本文件对应 SADL-TX1 候选的最小 Lean 门禁，只验证有限批代数与不变量，
不验证收敛、优化逃逸、语义保持或跨模态泛化。

已验证内容：
1. 行均值与居中 Gram 在行置换下不变（`rowMean_perm` / `centeredGram_perm`）；
2. 只依赖行自身矩的需求泛函 `Q` 对行置换不变（`demand_perm_invariant`），
   因此改变图文行配对（只置换 Z 行）不改变 SADL 损失（`pairing_perm_invariant`）；
3. 门控零点：`S = 0 ↔ q ≤ k`（`supplyLoss_eq_zero_iff`）；
4. 尺度不增：`x ↦ a·x`（a≠0）使居中 Gram 与能量同乘 a²，
   故归一化 Gram 不变（`normGram_smul`），不存在靠统一放大范数提高 F_exc 的方向；
5. 常数行处居中 Gram 恒为零（`centeredGram_const`）；
6. 单行扰动的居中 Gram 为 δ 的二次型（`centeredGram_perturb`），
   即 δ=0 处一阶导数为零——不能声称从精确常数批独立逃逸。

未验证：Cholesky/logdet 的自动微分、Adam/裁剪后的真实更新、DDP 全局窗口、
训练收益或任何对齐指标。这些必须由数值审计与预注册 A/B 单独覆盖。
-/

namespace SADLTextSupply

open scoped BigOperators

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {d : ℕ}

/-- 行均值 `μ_j = (1/n) Σ_i x_ij`。 -/
noncomputable def rowMean (x : ι → Fin d → ℝ) (j : Fin d) : ℝ :=
  (∑ i, x i j) / (Fintype.card ι : ℝ)

/-- 居中行 `x_ij - μ_j`。 -/
noncomputable def centered (x : ι → Fin d → ℝ) (i : ι) (j : Fin d) : ℝ :=
  x i j - rowMean x j

/-- 居中 Gram（求和形式，未除以 n）：`Σ_i (x_ij-μ_j)(x_ik-μ_k)`。 -/
noncomputable def centeredGram (x : ι → Fin d → ℝ) (j k : Fin d) : ℝ :=
  ∑ i, centered x i j * centered x i k

/-- 未居中平均能量 `e = ‖x‖_F² / (n·d)`（不含数值下限）。 -/
noncomputable def rawEnergy (x : ι → Fin d → ℝ) : ℝ :=
  (∑ i, ∑ j, (x i j) ^ 2) / ((Fintype.card ι : ℝ) * (d : ℝ))

/-- `F_exc` 的唯一谱输入：归一化居中 Gram（等于 `Σ/e` 的坐标形式）。 -/
noncomputable def normGram (x : ι → Fin d → ℝ) (j k : Fin d) : ℝ :=
  centeredGram x j k / rawEnergy x

/-! ## 1. 行置换不变性 -/

/-- 行均值在行置换下不变。 -/
theorem rowMean_perm (x : ι → Fin d → ℝ) (σ : ι ≃ ι) :
    rowMean (fun i => x (σ i)) = rowMean x := by
  funext j
  unfold rowMean
  congr 1
  exact Equiv.sum_comp σ (fun i => x i j)

/-- 居中 Gram 在行置换下不变。 -/
theorem centeredGram_perm (x : ι → Fin d → ℝ) (σ : ι ≃ ι) (j k : Fin d) :
    centeredGram (fun i => x (σ i)) j k = centeredGram x j k := by
  unfold centeredGram centered
  rw [rowMean_perm]
  exact Equiv.sum_comp σ (fun i => (x i j - rowMean x j) * (x i k - rowMean x k))

/-! ## 2. 尺度：居中 Gram 与能量同乘 a² -/

theorem rowMean_smul (a : ℝ) (x : ι → Fin d → ℝ) :
    rowMean (fun i j => a * x i j) = fun j => a * rowMean x j := by
  funext j
  unfold rowMean
  rw [← Finset.mul_sum]
  ring

theorem centeredGram_smul (a : ℝ) (x : ι → Fin d → ℝ) (j k : Fin d) :
    centeredGram (fun i j => a * x i j) j k = a ^ 2 * centeredGram x j k := by
  unfold centeredGram centered
  simp only [rowMean_smul]
  have h : ∀ i, (a * x i j - a * rowMean x j) * (a * x i k - a * rowMean x k)
      = a ^ 2 * ((x i j - rowMean x j) * (x i k - rowMean x k)) := by
    intro i
    ring
  simp_rw [h]
  rw [← Finset.mul_sum]

theorem rawEnergy_smul (a : ℝ) (x : ι → Fin d → ℝ) :
    rawEnergy (fun i j => a * x i j) = a ^ 2 * rawEnergy x := by
  unfold rawEnergy
  have h : ∀ i, (∑ j, (a * x i j) ^ 2) = a ^ 2 * (∑ j, (x i j) ^ 2) := by
    intro i
    simp_rw [mul_pow]
    rw [← Finset.mul_sum]
  simp_rw [h]
  rw [← Finset.mul_sum]
  ring

/-- 尺度不增：`a ≠ 0` 时归一化 Gram 不变，故 F_exc 与门控损失不变。
这是“不能通过统一放大范数提高 F_exc”的代数依据；不覆盖数值下限激活的情形。 -/
theorem normGram_smul (a : ℝ) (ha : a ≠ 0) (x : ι → Fin d → ℝ)
    (he : rawEnergy x ≠ 0) (j k : Fin d) :
    normGram (fun i j => a * x i j) j k = normGram x j k := by
  unfold normGram
  rw [centeredGram_smul, rawEnergy_smul]
  have h2 : a ^ 2 ≠ 0 := pow_ne_zero 2 ha
  field_simp [h2, he]

/-! ## 3. 常数行：居中 Gram 为零 -/

theorem rowMean_const (hN : (Fintype.card ι : ℝ) ≠ 0) (c : Fin d → ℝ) :
    rowMean (fun (_ : ι) (j : Fin d) => c j) = c := by
  funext j
  unfold rowMean
  rw [Finset.sum_const, Finset.card_univ]
  simp only [nsmul_eq_mul]
  field_simp

theorem centeredGram_const (hN : (Fintype.card ι : ℝ) ≠ 0) (c : Fin d → ℝ)
    (j k : Fin d) :
    centeredGram (fun (_ : ι) (j : Fin d) => c j) j k = 0 := by
  unfold centeredGram centered
  rw [rowMean_const hN]
  simp

/-! ## 4. 单行扰动：居中 Gram 是 δ 的二次型 -/

/-- 把第 `i0` 行改为 `base + δ`，其余行保持 `base`。 -/
def perturb (base δ : Fin d → ℝ) (i0 : ι) : ι → Fin d → ℝ :=
  fun i j => if i = i0 then base j + δ j else base j

theorem rowMean_perturb (hN : (Fintype.card ι : ℝ) ≠ 0)
    (base δ : Fin d → ℝ) (i0 : ι) :
    rowMean (perturb base δ i0) =
      fun j => base j + δ j / (Fintype.card ι : ℝ) := by
  funext j
  unfold rowMean perturb
  have hsplit : ∀ i, (if i = i0 then base j + δ j else base j)
      = base j + (if i = i0 then δ j else 0) := by
    intro i
    by_cases hi : i = i0 <;> simp [hi]
  simp_rw [hsplit]
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    Finset.sum_ite_eq', if_pos (Finset.mem_univ i0)]
  simp only [nsmul_eq_mul, Finset.mem_univ, if_true]
  field_simp

/-- 单行扰动下居中 Gram 的显式形式：`(1 - 1/n) δ_j δ_k`。
特殊到 n=2 即 `δ_j δ_k / 2`，对 δ 是二次型；故 δ=0 处一阶导数为零。 -/
theorem centeredGram_perturb (hN : (Fintype.card ι : ℝ) ≠ 0)
    (base δ : Fin d → ℝ) (i0 : ι) (j k : Fin d) :
    centeredGram (perturb base δ i0) j k
      = (1 - 1 / (Fintype.card ι : ℝ)) * (δ j * δ k) := by
  unfold centeredGram centered
  rw [rowMean_perturb hN]
  -- 第 i0 行与其余行的居中值分别是 δ（1-1/n）与 -δ/n。
  have hsplit : ∀ i,
      (perturb base δ i0 i j - (base j + δ j / (Fintype.card ι : ℝ))) *
      (perturb base δ i0 i k - (base k + δ k / (Fintype.card ι : ℝ)))
      = (δ j / (Fintype.card ι : ℝ)) * (δ k / (Fintype.card ι : ℝ))
        + (if i = i0 then
            (δ j - δ j / (Fintype.card ι : ℝ)) * (δ k - δ k / (Fintype.card ι : ℝ))
            - (δ j / (Fintype.card ι : ℝ)) * (δ k / (Fintype.card ι : ℝ))
          else 0) := by
    intro i
    unfold perturb
    by_cases hi : i = i0
    · simp only [hi, if_true]
      ring
    · simp only [hi, if_false]
      ring
  simp_rw [hsplit]
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    Finset.sum_ite_eq', if_pos (Finset.mem_univ i0)]
  simp only [nsmul_eq_mul, Finset.mem_univ, if_true]
  field_simp
  ring

/-! ## 5. 门控零点 -/

/-- SADL 供给损失（单边、对数平方）：`[log((q+ε)/(k+ε))]₊²`。 -/
noncomputable def supplyLoss (q k ε : ℝ) : ℝ :=
  (max (Real.log ((q + ε) / (k + ε))) 0) ^ 2

theorem supplyLoss_nonneg (q k ε : ℝ) : 0 ≤ supplyLoss q k ε := by
  unfold supplyLoss
  exact sq_nonneg _

/-- 门控零点：`S = 0 ↔ q ≤ k`（ε>0，q,k≥0）。 -/
theorem supplyLoss_eq_zero_iff {q k ε : ℝ} (hq : 0 ≤ q) (hk : 0 ≤ k) (hε : 0 < ε) :
    supplyLoss q k ε = 0 ↔ q ≤ k := by
  have hqε : 0 < q + ε := by linarith
  have hkε : 0 < k + ε := by linarith
  have hpos : 0 ≤ (q + ε) / (k + ε) := le_of_lt (div_pos hqε hkε)
  unfold supplyLoss
  have hmax : max (Real.log ((q + ε) / (k + ε))) 0 = 0
      ↔ Real.log ((q + ε) / (k + ε)) ≤ 0 :=
    ⟨fun h => by rw [← h]; exact le_max_left _ _,
     fun h => max_eq_right h⟩
  rw [sq_eq_zero_iff, hmax, Real.log_nonpos_iff hpos, div_le_one hkε]
  constructor <;> intro h <;> linarith

/-! ## 6. 只依赖行自身矩的需求泛函：配对置换不变 -/

/-- gauss/escape/F_exc 所需的行自身矩（不含任何跨模态项）。 -/
structure RowMoments (d : ℕ) where
  /-- 有效行数。 -/
  n : ℕ
  /-- 行均值的平方范数。 -/
  meanNormSq : ℝ
  /-- 居中 Gram。 -/
  gram : Fin d → Fin d → ℝ

noncomputable def rowMoments (x : ι → Fin d → ℝ) : RowMoments d where
  n := Fintype.card ι
  meanNormSq := ∑ j, rowMean x j ^ 2
  gram := centeredGram x

theorem rowMoments_perm (x : ι → Fin d → ℝ) (σ : ι ≃ ι) :
    rowMoments (fun i => x (σ i)) = rowMoments x := by
  have hg : centeredGram (fun i => x (σ i)) = centeredGram x := by
    funext j k
    exact centeredGram_perm x σ j k
  simp [rowMoments, hg, rowMean_perm]

/-- 任意只依赖行自身矩的需求泛函（gauss D、escape D、F_exc 都在此列）
对行置换不变。 -/
theorem demand_perm_invariant (Q : RowMoments d → ℝ) (x : ι → Fin d → ℝ)
    (σ : ι ≃ ι) :
    Q (rowMoments (fun i => x (σ i))) = Q (rowMoments x) := by
  rw [rowMoments_perm]

/-- **配对置换不变性（对齐否定命题）**：只置换 Z 的行（即改变图文配对），
H 的供给 k 固定，则任意矩型需求泛函下的 SADL 损失完全不变。
故 TX1 不包含直接跨模态对应信号。 -/
theorem pairing_perm_invariant (H Z : ι → Fin d → ℝ) (σ : ι ≃ ι)
    (Q : RowMoments d → ℝ) (k ε : ℝ) :
    supplyLoss (Q (rowMoments (fun i => Z (σ i)))) k ε
      = supplyLoss (Q (rowMoments Z)) k ε := by
  exact congrArg (fun t => supplyLoss t k ε) (demand_perm_invariant Q Z σ)

/-- 同时置换 H 与 Z 的行时，供给泛函与需求泛函都不变。 -/
theorem joint_perm_invariant (H Z : ι → Fin d → ℝ) (σ : ι ≃ ι)
    (Q K : RowMoments d → ℝ) (ε : ℝ) :
    supplyLoss (Q (rowMoments (fun i => Z (σ i))))
        (K (rowMoments (fun i => H (σ i)))) ε
      = supplyLoss (Q (rowMoments Z)) (K (rowMoments H)) ε := by
  rw [demand_perm_invariant Q Z σ, demand_perm_invariant K H σ]

end SADLTextSupply
