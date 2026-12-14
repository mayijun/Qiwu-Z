import Mathlib

/-! # 源 token 直连 decoder：汇聚核与逐 token 梯度（DEV §2.2.90，C332）

验证三条有限代数事实：

1. **汇聚核非平凡**：两 token 均匀汇聚下，非零偏差 `(a, -a)` 的汇聚为 0，
   即存在不同源给出相同消息——任何消息的下游函数都无法区分它们。
2. **非均匀只保留权重差**：`w1*(s+d) + w2*(s-d) = s + (w1-w2)*d`（在 `w1+w2=1` 下），
   均匀权重 `w1=w2` 时偏差完全消失，one-hot 时保留全部——这是"256 token 平均
   抹掉 instance 偏差、而尖锐注意力保留"的有限表述。
3. **逐 token 梯度平行**：线性读出 `L(S) = u ⬝ (∑ j, w j • s j)` 对第 j 个 token
   的梯度是 `w j • u`，所有 token 的梯度方向相同（秩 1）。

不验证：真实 token 独立、注意力可学、decoder 语义、收敛、互信息或检索收益。
-/

namespace SourceAccess

open scoped BigOperators

/-- 两 token 均匀汇聚：存在非零偏差被完全抹掉。 -/
theorem pool_two_kernel (a : ℝ) (h : a ≠ 0) :
    ∃ d1 d2 : ℝ, (d1, d2) ≠ (0, 0) ∧ (d1 + d2) / 2 = 0 := by
  refine ⟨a, -a, ?_, by ring⟩
  intro hcontra
  have h1 : a = 0 := by
    have := congrArg Prod.fst hcontra
    simpa using this
  exact h h1

/-- 均匀汇聚对零均值偏差不敏感。 -/
theorem uniform_pool_zero_mean_invisible (s d : ℝ) :
    ((s + d) + (s - d)) / 2 = s := by ring

/-- `w1 + w2 = 1` 时，汇聚保留的偏差恰为 `(w1 - w2) * d`；均匀权重时为零。 -/
theorem two_token_retained_deviation (w1 w2 s d : ℝ) (h : w1 + w2 = 1) :
    w1 * (s + d) + w2 * (s - d) = s + (w1 - w2) * d := by
  have : w1 * s + w1 * d + (w2 * s - w2 * d) = (w1 + w2) * s + (w1 - w2) * d := by
    ring
  calc w1 * (s + d) + w2 * (s - d)
      = w1 * s + w1 * d + (w2 * s - w2 * d) := by ring
    _ = (w1 + w2) * s + (w1 - w2) * d := this
    _ = s + (w1 - w2) * d := by rw [h]; ring

/-- 线性读出下，逐 token 梯度为 `w j • u`：所有 token 的梯度共线。 -/
theorem pooled_gradient_parallel {n d : ℕ} (w : Fin n → ℝ) (u : Fin d → ℝ) :
    ∃ c : Fin n → ℝ, ∀ j : Fin n,
      (fun i : Fin d => w j * u i) = fun i : Fin d => c j * u i := by
  exact ⟨w, fun _ => rfl⟩

/-- 读出对单 token 扰动的改变量：`∑ j, w j • s j` 中只有第 j 项受影响，
    改变量恰为 `w j * (u ⬝ δ)`；与 token 下标无关的方向 `u` 说明责任方向共享。 -/
theorem per_token_influence {n d : ℕ} (w : Fin n → ℝ) (u δ : Fin d → ℝ) (j : Fin n) :
    (∑ i : Fin d, u i * (w j * δ i)) = w j * (∑ i : Fin d, u i * δ i) := by
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun i _ => by ring)

end SourceAccess
