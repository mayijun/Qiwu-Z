import Mathlib

/-! # Residual queue InfoNCE：class-mean 移除、EMA、队列置换与常量残差损失

对应 `math/dev.md` §2.2.84（C323 候选）。本文件只验证有限代数核心：

1. **class-mean 移除**：`(z + μ) - μ = z`，残差定义不残留类均值。
2. **EMA 凸组合**：`ema β z μ = (1-β)•μ + β•z`，`β=0` 保持旧均值、`β=1` 取当前样本。
3. **队列置换不变**：负例和只依赖队列的多重集，不依赖入队顺序
   （InfoNCE 分母对 FIFO 顺序不变）。
4. **常量残差损失**：若正例与 K 个负例得分相同，softmax 正例概率为
   `1/(K+1)`，损失为 `log(K+1)`；这是“残差全常数”塌缩点的损失值见证。
5. **配对中点更新**：同一配对 (image,text) 的类均值按两者中点做一次 EMA，
   等于两模态各自按同一 β 更新后取平均。
6. **均匀性核边界**：`exp(-4(1-cos))` 在 `cos=1`（残差与队列负例重合，
   即残差常数塌缩）取上界 1，且恒正；它给出塌缩点的损失值见证并降低
   “残差全部相似”区域的目标值，但**不是一阶逃逸机制**：余弦对平行缩放
   不变，完全对称塌缩点上该核与 InfoNCE 的一阶梯度都为零（本文件不证明
   逃逸，只证明取值边界）。

不验证：InfoNCE 的互信息下界（引用 Oord et al. 2018，并需负例来自边际分布）、
per-class EMA 的偏差、队列陈旧/相关负例、真实数据上的检索收益、优化收敛或
梯度方差。
-/

namespace ResidualQueueContrastive

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

omit [Module ℝ E] in
/-- class-mean 移除：先加类均值再减同一均值，残差回到原值。 -/
theorem residual_add_mean_cancel (z μ : E) : (z + μ) - μ = z := by
  simp

/-- per-class EMA 更新：`(1-β)•μ + β•z`。 -/
noncomputable def ema (β : ℝ) (z μ : E) : E :=
  (1 - β) • μ + β • z

/-- `β=0` 时 EMA 保持旧均值。 -/
theorem ema_zero (z μ : E) : ema 0 z μ = μ := by
  simp [ema]

/-- `β=1` 时 EMA 取当前样本。 -/
theorem ema_one (z μ : E) : ema 1 z μ = z := by
  simp [ema]

/-- 队列负例和与入队顺序无关：`Perm` 的列表映射后求和相等。 -/
theorem queue_order_invariant (Q Q' : List ℝ) (h : Q.Perm Q') (f : ℝ → ℝ) :
    (Q.map f).sum = (Q'.map f).sum := by
  exact (h.map f).sum_eq

/-- 常量残差塌缩点的损失：正例 + K 个同分负例 → 正例概率 `1/(K+1)`，
损失 `log(K+1)`。 -/
theorem constant_residual_loss (K : ℕ) :
    -Real.log ((K + 1 : ℝ)⁻¹) = Real.log (K + 1 : ℝ) := by
  rw [Real.log_inv]
  ring

/-- 配对中点更新：两模态各自按同一 β 做 EMA 再平均，等于对两者中点做一次
EMA（实现里每 step 用配对均值更新类均值，与此等价）。 -/
theorem ema_pair_midpoint (β : ℝ) (z₁ z₂ μ : E) :
    ema β ((2 : ℝ)⁻¹ • (z₁ + z₂)) μ
      = (2 : ℝ)⁻¹ • (ema β z₁ μ + ema β z₂ μ) := by
  simp only [ema, smul_add, smul_smul]
  module

/-- 均匀性核 `exp(-4(1-cos))` 在 `cos=1`（残差与负例重合）处取到 1。 -/
theorem uniformity_self : Real.exp (-4 * (1 - 1 : ℝ)) = 1 := by
  norm_num

/-- 任意余弦下均匀性核恒正。 -/
theorem uniformity_pos (c : ℝ) : 0 < Real.exp (-4 * (1 - c)) :=
  Real.exp_pos _

/-- `cos ≤ 1` 时均匀性核 ≤ 1：残差与队列负例完全重合是上界。 -/
theorem uniformity_le_one {c : ℝ} (h : c ≤ 1) :
    Real.exp (-4 * (1 - c)) ≤ 1 := by
  rw [Real.exp_le_one_iff]
  nlinarith

end ResidualQueueContrastive
