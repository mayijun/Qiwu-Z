import Mathlib

/-! # Dense patch readout / policy-epoch accounting (DEV §2.2.233)

C685 只读诊断后的两个候选的有限代数边界：

1. 训练方法 T1（prefit-VQ + policy epochs）：
   - 官方 2-epoch 流程 epoch0 的 loss 被乘 `0`，因此 policy 梯度为 `0`；
     AdamW 的 decoupled weight decay 仍作用于参数（零梯度时仅余该项）。
   - VQ 拟合只依赖 train split 的唯一动作窗口集合，不依赖 policy 参数；
     在该集合相同的前提下，prefit-VQ 与 epoch0 末拟合的 VQ 目标函数相同
     （不证明随机初始化/洗牌/DataLoader RNG 状态等价）。
   - 官方有效 policy 梯度 epoch 数为 `E - 1`，prefit-VQ 为 `E`；`E = 2` 时 1 → 2。

2. 结构 S1（dense patch pooled skip-readout）：
   - `u' = u + φ(mean_p x_p)`；`φ = 0` 时严格退化为官方 last-token 读出。
   - mean-pool 对 patch 置换不变。
   - 线性读出下，mean-pool 使每个 patch token 获得相同直接梯度系数
     `(1/p) * (Wᵀ g)_k`；last-token 读出只对 `p0` 有直接梯度，其他 patch 系数为 0。

**不证明**：收敛、泛化、coverage/闭环收益、VQ 拟合随机性等价、AdamW 动量/二阶矩
演化与 bias correction、bf16/eps 数值实现，以及 skip 分支是否损害长程注意力学习。
-/

namespace DensePatchReadout

open Finset BigOperators

noncomputable section

/-- 对有限 patch 集 `Fin p` 求 token 均值（坐标 `Fin d`）。 -/
def poolMean {p d : ℕ} (x : Fin p → Fin d → ℝ) : Fin d → ℝ :=
  fun j => (∑ i : Fin p, x i j) / (p : ℝ)

/-- patch 置换作用。 -/
def permute {p d : ℕ} (σ : Equiv.Perm (Fin p)) (x : Fin p → Fin d → ℝ) :
    Fin p → Fin d → ℝ :=
  fun i => x (σ i)

/-- mean-pool 对 patch 置换不变。 -/
theorem poolMean_perm {p d : ℕ} (σ : Equiv.Perm (Fin p))
    (x : Fin p → Fin d → ℝ) :
    poolMean (permute σ x) = poolMean x := by
  funext j
  unfold poolMean permute
  congr 1
  exact Equiv.sum_comp σ (fun i => x i j)

/-- 逐 patch 去均值后的 residual token（对应 `our_jepa_residual` 的 `r_t = z_t - mu`）。 -/
def residualToken {p d : ℕ} (x : Fin p → Fin d → ℝ) : Fin p → Fin d → ℝ :=
  fun i j => x i j - poolMean x j

/-- residual_only 的 patch 均值为 0：`poolMean (residualToken x) = 0`。
因此 pooled skip-readout `φ(poolMean x)` 在 residual_only 上退化为常数 `φ(0)`，
不携带任何 obs 信息；S1 必须在非零均值的 raw dense / mean 通路上检验。 -/
theorem poolMean_residual {p d : ℕ} (hp : (p : ℝ) ≠ 0)
    (x : Fin p → Fin d → ℝ) :
    poolMean (residualToken x) = 0 := by
  funext j
  simp only [poolMean, residualToken]
  have hsum :
      (∑ i : Fin p, (x i j - (∑ i' : Fin p, x i' j) / (p : ℝ)))
        = (∑ i : Fin p, x i j) - (p : ℝ) * ((∑ i' : Fin p, x i' j) / (p : ℝ)) := by
    rw [Finset.sum_sub_distrib]
    congr 1
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    simp
  rw [hsum]
  field_simp [hp]
  simp

/-- pooled skip-readout：GPT 输出 `u` 加池化 token 的浅层读出 `φ(poolMean x)`。 -/
def skipReadout {p d m : ℕ} (u : Fin m → ℝ)
    (φ : (Fin d → ℝ) → Fin m → ℝ) (x : Fin p → Fin d → ℝ) : Fin m → ℝ :=
  fun j => u j + φ (poolMean x) j

/-- skip 分支恒为 0 时严格退化为官方 last-token 读出 `u`。 -/
theorem skipReadout_zero {p d m : ℕ} (u : Fin m → ℝ) (x : Fin p → Fin d → ℝ) :
    skipReadout u (fun _ => 0) x = u := by
  funext j
  simp [skipReadout]

/-- 线性读出矩阵作用在池化 token 上：`y_j = Σ_k W_{k,j} * poolMean x k`。 -/
def meanLinear {p d m : ℕ} (W : Fin d → Fin m → ℝ)
    (x : Fin p → Fin d → ℝ) : Fin m → ℝ :=
  fun j => ∑ k : Fin d, W k j * poolMean x k

/-- 线性读出矩阵只作用在末 patch `p0` 上（官方 last-token 读出的线性模型）。 -/
def lastLinear {p d m : ℕ} (W : Fin d → Fin m → ℝ) (p0 : Fin p)
    (x : Fin p → Fin d → ℝ) : Fin m → ℝ :=
  fun j => ∑ k : Fin d, W k j * x p0 k

/-- 线性读出配对 `L(y) = Σ_j g_j y_j` 的 token 系数 `(Wᵀ g)_k`。 -/
def tokenCoef {d m : ℕ} (W : Fin d → Fin m → ℝ) (g : Fin m → ℝ) : Fin d → ℝ :=
  fun k => ∑ j : Fin m, g j * W k j

/-- mean-pool 线性读出的配对展开：每个 patch token 的系数都是 `(1/p) * tokenCoef`。 -/
theorem meanLinear_pair {p d m : ℕ} (W : Fin d → Fin m → ℝ) (g : Fin m → ℝ)
    (x : Fin p → Fin d → ℝ) :
    (∑ j : Fin m, g j * meanLinear W x j) =
      (1 / (p : ℝ)) * ∑ i : Fin p, ∑ k : Fin d, tokenCoef W g k * x i k := by
  unfold meanLinear poolMean tokenCoef
  calc
    (∑ j : Fin m, g j * ∑ k : Fin d, W k j * ((∑ i : Fin p, x i k) / (p : ℝ)))
        = ∑ j : Fin m, ∑ k : Fin d,
            g j * (W k j * ((∑ i : Fin p, x i k) / (p : ℝ))) := by
          apply Finset.sum_congr rfl
          intro j _
          rw [Finset.mul_sum]
    _ = ∑ k : Fin d, ∑ j : Fin m,
            g j * (W k j * ((∑ i : Fin p, x i k) / (p : ℝ))) := by
          rw [Finset.sum_comm]
    _ = ∑ k : Fin d,
            (∑ j : Fin m, g j * W k j) * ((∑ i : Fin p, x i k) / (p : ℝ)) := by
          apply Finset.sum_congr rfl
          intro k _
          rw [Finset.sum_mul]
          apply Finset.sum_congr rfl
          intro j _
          ring
    _ = ∑ k : Fin d,
            ((∑ j : Fin m, g j * W k j) * (∑ i : Fin p, x i k)) / (p : ℝ) := by
          apply Finset.sum_congr rfl
          intro k _
          ring
    _ = (∑ k : Fin d, (∑ j : Fin m, g j * W k j) * (∑ i : Fin p, x i k)) / (p : ℝ) := by
          rw [Finset.sum_div]
    _ = (1 / (p : ℝ)) *
          ∑ k : Fin d, (∑ j : Fin m, g j * W k j) * (∑ i : Fin p, x i k) := by
          rw [div_eq_mul_inv, one_div, mul_comm]
    _ = (1 / (p : ℝ)) *
          ∑ i : Fin p, ∑ k : Fin d, (∑ j : Fin m, g j * W k j) * x i k := by
          congr 1
          simp_rw [Finset.mul_sum]
          rw [Finset.sum_comm]

/-- last-token 线性读出的配对展开：只有末 patch `p0` 的 token 出现在表达式中。 -/
theorem lastLinear_pair {p d m : ℕ} (W : Fin d → Fin m → ℝ) (g : Fin m → ℝ)
    (p0 : Fin p) (x : Fin p → Fin d → ℝ) :
    (∑ j : Fin m, g j * lastLinear W p0 x j) =
      ∑ k : Fin d, tokenCoef W g k * x p0 k := by
  unfold lastLinear tokenCoef
  calc
    (∑ j : Fin m, g j * ∑ k : Fin d, W k j * x p0 k)
        = ∑ j : Fin m, ∑ k : Fin d, g j * (W k j * x p0 k) := by
          apply Finset.sum_congr rfl
          intro j _
          rw [Finset.mul_sum]
    _ = ∑ k : Fin d, ∑ j : Fin m, g j * (W k j * x p0 k) := by
          rw [Finset.sum_comm]
    _ = ∑ k : Fin d, (∑ j : Fin m, g j * W k j) * x p0 k := by
          apply Finset.sum_congr rfl
          intro k _
          rw [Finset.sum_mul]
          apply Finset.sum_congr rfl
          intro j _
          ring

/-- 若末 patch token 为 0，则 last-token 读出的配对值为 0（其他 patch 不进入直接项）。 -/
theorem lastLinear_pair_eq_zero_of_last_zero {p d m : ℕ}
    (W : Fin d → Fin m → ℝ) (g : Fin m → ℝ) (p0 : Fin p)
    (x : Fin p → Fin d → ℝ) (h : x p0 = 0) :
    (∑ j : Fin m, g j * lastLinear W p0 x j) = 0 := by
  rw [lastLinear_pair]
  simp [h]

/-- mean-pool 线性读出对 patch 置换不变。 -/
theorem meanLinear_perm {p d m : ℕ} (σ : Equiv.Perm (Fin p))
    (W : Fin d → Fin m → ℝ) (x : Fin p → Fin d → ℝ) :
    meanLinear W (permute σ x) = meanLinear W x := by
  funext j
  unfold meanLinear
  apply Finset.sum_congr rfl
  intro k _
  rw [poolMean_perm]

/-- 官方 epoch0 的零损失乘子：`loss * 0 = 0`。 -/
def zeroLoss (L : ℝ) : ℝ := L * 0

theorem zeroLoss_eq_zero (L : ℝ) : zeroLoss L = 0 := by
  simp [zeroLoss]

/-- 若 loss 被乘 0，则关于任意标量参数的导数为 0。 -/
theorem hasDerivAt_zeroLoss (f : ℝ → ℝ) (θ : ℝ) :
    HasDerivAt (fun θ => zeroLoss (f θ)) 0 θ := by
  have h : (fun θ => zeroLoss (f θ)) = fun _ => (0 : ℝ) := by
    funext θ
    simp [zeroLoss]
  rw [h]
  exact hasDerivAt_const θ (0 : ℝ)

/-- 零梯度下 AdamW 的简化一步：只剩 decoupled weight decay 项。 -/
def adamwZeroGradStep (lr wd θ : ℝ) : ℝ :=
  θ - lr * wd * θ

theorem adamwZeroGradStep_eq (lr wd θ : ℝ) :
    adamwZeroGradStep lr wd θ = (1 - lr * wd) * θ := by
  unfold adamwZeroGradStep
  ring

/-- 官方流程（epoch0 loss 乘 0）有效 policy 梯度 epoch 数。 -/
def officialPolicyEpochs (E : ℕ) : ℕ := E - 1

/-- prefit-VQ 流程有效 policy 梯度 epoch 数。 -/
def prefitPolicyEpochs (E : ℕ) : ℕ := E

theorem officialPolicyEpochs_two : officialPolicyEpochs 2 = 1 := rfl

theorem prefitPolicyEpochs_two : prefitPolicyEpochs 2 = 2 := rfl

theorem prefitPolicyEpochs_ge (E : ℕ) :
    officialPolicyEpochs E ≤ prefitPolicyEpochs E :=
  Nat.sub_le E 1

theorem prefitPolicyEpochs_two_double :
    prefitPolicyEpochs 2 = 2 * officialPolicyEpochs 2 := by
  decide

/-- VQ 拟合目标：只对唯一动作窗口集合 `S` 求和，输入不含 policy 参数。 -/
def vqFitObjective {α θ : Type} [DecidableEq α] (S : Finset α)
    (loss : θ → α → ℝ) (θp : θ) : ℝ :=
  ∑ a ∈ S, loss θp a

/-- 同一唯一动作窗口集合下，prefit-VQ 与 epoch0 末拟合的目标函数相同。 -/
theorem vqFitObjective_congr {α θ : Type} [DecidableEq α]
    (S T : Finset α) (h : S = T) (loss : θ → α → ℝ) (θp : θ) :
    vqFitObjective S loss θp = vqFitObjective T loss θp := by
  rw [h]

end

end DensePatchReadout
