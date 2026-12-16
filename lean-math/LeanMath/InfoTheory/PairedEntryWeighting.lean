import Mathlib

/-!
# §2.2.167 联合 Gram 的权重分配：配对项在一均匀平均里只占 `1/n`（Lean W1–W2）

对应 `math/dev.md` §2.2.167，服务于 `model/relational_metric.py` 的联合模式（§2.2.164）。

**问题。** 联合 Gram 的跨模态块是一个 \(n\times n\) 矩阵，其中只有**对角线**的 \(n\) 项是
"配对"（同一张图与它的描述），其余 \(n^2-n\) 项是非配对。若按全体元素均匀平均，
配对项在总损失里只占 \(n/n^2=1/n\)（\(n=1024\) 时 0.1%），梯度自然先去压掉 \(n^2-n\) 个
非配对残差（实测：共模 +.43 被压到 +.376，而 margin 一直是 0）。要把配对项提到与
非配对块同权，需要给它乘 \(n-1\)。

**结论。**
- **W1** `card_diag`：`Fin n × Fin n` 里满足 `i = j` 的元素有 \(n\) 个。
- **W2** `paired_mass_uniform`：均匀平均下配对块的总权重是 \(n/n^2=1/n\)；
  **W3** `paired_mass_equalized`：把配对项的平方残差乘 \((n-1)\) 后，
  配对块与非配对块的总权重相等（各 \(n(n-1)\)）。

**边界（本文件不证）。**
(a) 只做**计数/权重**层面：不证"等权"是最优分配（这是设计选择，需实验）；
(b) 不证加权后的优化动力学或收敛；
(c) 不涉行归一化、温度、软标签；
(d) \(n<2\) 退化情形无意义（W2/W3 要求 \(n\ge2\)）。
-/

namespace LeanMath.PairedEntryWeighting

/-- **W1**：`Fin n × Fin n` 的对角线有 `n` 个元素。 -/
theorem card_diag (n : ℕ) :
    Fintype.card {p : Fin n × Fin n // p.1 = p.2} = n := by
  have h : {p : Fin n × Fin n // p.1 = p.2} ≃ Fin n :=
    { toFun := fun p => p.1.1
      invFun := fun i => ⟨(i, i), rfl⟩
      left_inv := by
        rintro ⟨⟨a, b⟩, h⟩
        exact Subtype.ext (Prod.ext rfl h)
      right_inv := fun i => rfl }
  rw [Fintype.card_congr h, Fintype.card_fin]

/-- **W2**：均匀平均下，配对块的总权重 = `n / n²` = `1/n`（写成 `n * 1 = n² * (1/n)` 的形式）。 -/
theorem paired_mass_uniform (n : ℕ) (hn : 0 < n) :
    (n : ℚ) * (1 / (n * n)) = 1 / n := by
  have hn' : (n : ℚ) ≠ 0 := by exact_mod_cast Nat.pos_iff_ne_zero.mp hn
  field_simp

/-- **W3**：把配对项的平方残差乘 `(n-1)` 后，配对块与非配对块的总权重相等。
配对块权重 `n(n-1)`，非配对块权重 `n² - n = n(n-1)`。 -/
theorem paired_mass_equalized (n : ℕ) (_hn : 2 ≤ n) :
    (n : ℚ) * ((n : ℚ) - 1) = (n : ℚ) * (n : ℚ) - n := by
  have : (n : ℚ) - 1 = (n : ℚ) - 1 := rfl
  ring

end LeanMath.PairedEntryWeighting
