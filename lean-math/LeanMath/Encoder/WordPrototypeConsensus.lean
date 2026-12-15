import Mathlib

/-!
WPA 词原型 bank 的**锁步对称**更新：为什么 momentum 接近 1 时对称臂只会「交换几何」。

模型（标量、两个词方向各一个坐标）：两模态 bank 值 `a b`，每个采样步
`a ← m a + (1-m) b`，`b ← m b + (1-m) a`。这是把真实实现的
`proto ← m**n · proto + (1-m**n) · block` 在「同词每步恰好被两侧各观测一次、
块值取对方当前值」这一最有利于会合的假设下压成的标量版本。

结论：和 `a+b` 守恒，差按 `(2m-1)` 逐步收缩。所以
- `m=99/100`（当前默认）时 7 次观测后差仍保留 `(98/100)^7 > 4/5`；
- `m=9/10` 时 7 次观测后差只剩 `(4/5)^7 < 1/4`。

边界（必须与命题一起引用）：标量、两个方向、无查询、无梯度、无学习率、两侧观测数相等、
块值恰好等于对方当前 bank 值。真实 bank 每词观测数不等（100 步/166 词约 7 次）、块值是
**查询特征**而不是对方 bank 值、且查询本身在被优化。因此本文件只证明「冻结/慢速目标下
对称更新收缩的是 bank 之间的差」这一必要条件，不证明训练一定不会对齐，也不证明会塌缩。
-/

namespace WordPrototypeConsensus

/- 模态 I 的 bank 标量（同词）与对侧 `bSeq`，锁步对称更新。 -/
mutual
def aSeq (m a0 b0 : ℝ) : ℕ → ℝ
  | 0 => a0
  | n + 1 => m * aSeq m a0 b0 n + (1 - m) * bSeq m a0 b0 n

def bSeq (m a0 b0 : ℝ) : ℕ → ℝ
  | 0 => b0
  | n + 1 => m * bSeq m a0 b0 n + (1 - m) * aSeq m a0 b0 n
end

/-- 对称更新守恒 `a + b`：它既不产生也不消灭「总质量」。 -/
theorem sum_conserved (m a0 b0 : ℝ) (n : ℕ) :
    aSeq m a0 b0 n + bSeq m a0 b0 n = a0 + b0 := by
  induction n with
  | zero => simp [aSeq, bSeq]
  | succ n ih =>
      simp only [aSeq, bSeq]
      linarith

/-- 差按 `(2m-1)` 逐次收缩的闭式：`a_n - b_n = (2m-1)^n (a_0 - b_0)`。 -/
theorem diff_closed_form (m a0 b0 : ℝ) (n : ℕ) :
    aSeq m a0 b0 n - bSeq m a0 b0 n = (2 * m - 1) ^ n * (a0 - b0) := by
  induction n with
  | zero => simp [aSeq, bSeq]
  | succ n ih =>
      have hstep : aSeq m a0 b0 (n + 1) - bSeq m a0 b0 (n + 1)
          = (2 * m - 1) * (aSeq m a0 b0 n - bSeq m a0 b0 n) := by
        simp only [aSeq, bSeq]
        ring
      rw [hstep, ih]
      ring

/-- 起点差为零则永远为零：两侧初始几何相同是对称更新的不动点。 -/
theorem diff_zero_of_eq (m a0 b0 : ℝ) (h : a0 = b0) (n : ℕ) :
    aSeq m a0 b0 n = bSeq m a0 b0 n := by
  have hd := diff_closed_form m a0 b0 n
  have : a0 - b0 = 0 := by linarith
  rw [this, mul_zero] at hd
  linarith

/-- 默认 `m = 99/100`：7 次观测后差仍大于初值的 4/5（收缩极慢）。 -/
theorem slow_contraction_default (a0 b0 : ℝ) :
    (2 * (99 / 100 : ℝ) - 1) ^ 7 * (a0 - b0) = (49 / 50 : ℝ) ^ 7 * (a0 - b0) := by
  norm_num

/-- `m = 9/10`：7 次观测后差小于初值的 1/4（收缩到可观测范围）。 -/
theorem fast_contraction_09 (a0 b0 : ℝ) :
    |(2 * (9 / 10 : ℝ) - 1) ^ 7 * (a0 - b0)| ≤ (1 / 4 : ℝ) * |a0 - b0| := by
  have hcoef : |(2 * (9 / 10 : ℝ) - 1) ^ 7| = (4 / 5 : ℝ) ^ 7 := by
    norm_num
  calc |(2 * (9 / 10 : ℝ) - 1) ^ 7 * (a0 - b0)|
      = |(2 * (9 / 10 : ℝ) - 1) ^ 7| * |a0 - b0| := abs_mul _ _
    _ = (4 / 5 : ℝ) ^ 7 * |a0 - b0| := by rw [hcoef]
    _ ≤ (1 / 4 : ℝ) * |a0 - b0| := by
        have h45 : (4 / 5 : ℝ) ^ 7 ≤ 1 / 4 := by norm_num
        have hab : 0 ≤ |a0 - b0| := abs_nonneg _
        nlinarith

end WordPrototypeConsensus
