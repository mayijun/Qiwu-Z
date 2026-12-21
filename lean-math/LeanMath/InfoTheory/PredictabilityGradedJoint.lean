import Mathlib

/-!
# 可预测性权重 q 的加权联合几何脊柱（DEV §2.2.263，承接 §2.2.260/§2.2.262）

对应 `math/dev.md` §2.2.263。§2.2.260 证明纯点对点目标 `T(x_other)` 对同一 fiber
（同图多 caption）的 pair margin 恒为零；§2.2.262 提出按连续可预测性权重 `q` 分级的
联合/分布目标族。本文件只形式化三条候选（PG-JS / PG-FCL / PG-DO）共用的**有限代数
脊柱**，不证明 `q` 等于语义重要性（H-PG1 只能由独立集分层审计检验），也不证明任何
优化收敛、泛化或端到端语义收益。

设联合坐标 `z : Fin n → ℝ`（学生侧固定联合特征；候选 A 中为 `ψ_Z` 的坐标），
逐坐标可预测性权重 `q : Fin n → ℝ`，加权联合分数

  `score q z = ∑_j q_j * z_j`

与平方分数损失 `sqLoss q z t = (score q z - t)^2`。

核心结论：
- `score_linear_q`：分数对权重 `q` 线性（P2 加权线性）；
- `score_diff_single` / `score_update`：仅坐标 `k` 改变时分数的精确增量；
- `score_invariant_of_q_zero` / `loss_invariant_of_weight_zero`：
  `q_k = 0` 时分数与平方损失对坐标 `k` 的**任意**改变严格不变
  （比“一阶梯度为零”更强的全局残差中立，P3 理想正交分解 `q_res=0`）；
- `first_order_leak_bound`：软权重 `|q_k| ≤ ε` 时一阶敏感项的泄漏上界（P3 软泄漏）；
- `fiberMargin_eq_sum` / `weighted_fiber_margin_nonzero`：
  fiber 内加权联合 margin 分解为成员特征差的 q 加权和，且可非零（P1，承接 §2.2.260）。

本文件不形式化：交叉拟合 RBF-KRR 的无偏性/泛化、`q` 估计误差的统计一致性、
真实特征中 pred/res 子空间的近似正交、Adam/裁剪后的更新、GPU kernel。
-/

namespace PredictabilityGradedJoint

open scoped BigOperators

variable {n : ℕ}

/-- q 加权联合分数 `∑_j q_j * z_j`。 -/
def score (q z : Fin n → ℝ) : ℝ :=
  ∑ j : Fin n, q j * z j

/-- 加权联合分数的平方匹配损失。 -/
def sqLoss (q z : Fin n → ℝ) (t : ℝ) : ℝ :=
  (score q z - t) ^ 2

/-- 分数对权重 `q` 线性：`(a q + b q')·z = a (q·z) + b (q'·z)`（P2）。 -/
theorem score_linear_q (q q' z : Fin n → ℝ) (a b : ℝ) :
    score (fun j => a * q j + b * q' j) z = a * score q z + b * score q' z := by
  unfold score
  calc
    ∑ j : Fin n, (a * q j + b * q' j) * z j
        = ∑ j : Fin n, (a * (q j * z j) + b * (q' j * z j)) := by
          apply Finset.sum_congr rfl
          intro j _
          ring
    _ = (∑ j : Fin n, a * (q j * z j)) + ∑ j : Fin n, b * (q' j * z j) :=
          Finset.sum_add_distrib
    _ = a * (∑ j : Fin n, q j * z j) + b * (∑ j : Fin n, q' j * z j) := by
          rw [Finset.mul_sum, Finset.mul_sum]

/-- 两个联合坐标向量之差的分数差，等于逐坐标 `q_j (z'_j - z_j)` 之和。 -/
theorem score_sub (q z z' : Fin n → ℝ) :
    score q z' - score q z = ∑ j : Fin n, q j * (z' j - z j) := by
  unfold score
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- 若 `z'` 与 `z` 只在坐标 `k` 上可能不同，则分数差只由该坐标贡献（P2 局部敏感）。 -/
theorem score_diff_single (q z z' : Fin n → ℝ) (k : Fin n)
    (h : ∀ j, j ≠ k → z' j = z j) :
    score q z' - score q z = q k * (z' k - z k) := by
  rw [score_sub]
  apply Finset.sum_eq_single k
  · intro j _ hj
    rw [h j hj]
    ring
  · intro hk
    exact absurd (Finset.mem_univ k) hk

/-- 把坐标 `k` 更新为 `z_k + h` 后，分数恰好增加 `q_k * h`。 -/
theorem score_update (q z : Fin n → ℝ) (k : Fin n) (h : ℝ) :
    score q (Function.update z k (z k + h)) = score q z + q k * h := by
  have hd := score_diff_single q z (Function.update z k (z k + h)) k
    (fun j hj => Function.update_of_ne hj (z k + h) z)
  simp only [Function.update_self] at hd
  have hr : q k * (z k + h - z k) = q k * h := by ring
  rw [hr] at hd
  linarith

/-- **P3 理想残差中立（强形式）**：当 `q_k = 0` 时，把坐标 `k` 改成任意值 `v`，
加权联合分数严格不变。这对应理想正交分解中残差方向权重为零：目标完全不向该方向施压。 -/
theorem score_invariant_of_q_zero (q z : Fin n → ℝ) (k : Fin n) (v : ℝ)
    (hq : q k = 0) :
    score q (Function.update z k v) = score q z := by
  have hd := score_diff_single q z (Function.update z k v) k
    (fun j hj => Function.update_of_ne hj v z)
  simp only [Function.update_self, hq] at hd
  linarith

/-- **P3 损失残差中立**：`q_k = 0` 时平方分数损失对坐标 `k` 的任意改变严格不变。 -/
theorem loss_invariant_of_weight_zero (q z : Fin n → ℝ) (t : ℝ) (k : Fin n) (v : ℝ)
    (hq : q k = 0) :
    sqLoss q (Function.update z k v) t = sqLoss q z t := by
  unfold sqLoss
  rw [score_invariant_of_q_zero q z k v hq]

/-- 平方损失沿坐标 `k` 扰动 `h` 的精确有限差分：一阶项 `2 (s-t) q_k h` 加二次项 `(q_k h)^2`。
该项的线性系数即形式梯度坐标 `2 (score q z - t) q_k`。 -/
theorem sqLoss_update_diff (q z : Fin n → ℝ) (t : ℝ) (k : Fin n) (h : ℝ) :
    sqLoss q (Function.update z k (z k + h)) t - sqLoss q z t
      = 2 * (score q z - t) * q k * h + (q k * h) ^ 2 := by
  unfold sqLoss
  rw [score_update q z k h]
  ring

/-- **P3 软泄漏上界**：若残差方向权重只有软上界 `|q_k| ≤ ε`（估计误差/非理想正交），
则一阶敏感项的绝对值不超过 `2 |s-t| ε |h|`；`ε → 0` 时回到精确中立。 -/
theorem first_order_leak_bound (q z : Fin n → ℝ) (t : ℝ) (k : Fin n) (ε h : ℝ)
    (hq : |q k| ≤ ε) (_hε : 0 ≤ ε) :
    |2 * (score q z - t) * q k * h| ≤ 2 * |score q z - t| * ε * |h| := by
  have habs : |2 * (score q z - t) * q k * h|
      = 2 * |score q z - t| * |q k| * |h| := by
    simp only [abs_mul]
    norm_num
  rw [habs]
  have hA : 0 ≤ 2 * |score q z - t| * |h| := by positivity
  calc
    2 * |score q z - t| * |q k| * |h|
        = (2 * |score q z - t| * |h|) * |q k| := by ring
    _ ≤ (2 * |score q z - t| * |h|) * ε := mul_le_mul_of_nonneg_left hq hA
    _ = 2 * |score q z - t| * ε * |h| := by ring

/-- fiber 内加权联合 margin（成员 A 减成员 B）定义为两成员加权分数之差。 -/
def fiberMargin (q ψA ψB : Fin n → ℝ) : ℝ :=
  score q ψA - score q ψB

/-- **P1 margin 分解**：加权联合 margin 等于成员特征差 `ψ_A,j - ψ_B,j` 的 q 加权和；
因此它显式依赖实际 caption 成员，不是 §2.2.260 的同纤维恒零点态目标。 -/
theorem fiberMargin_eq_sum (q ψA ψB : Fin n → ℝ) :
    fiberMargin q ψA ψB = ∑ j : Fin n, q j * (ψA j - ψB j) := by
  unfold fiberMargin
  exact score_sub q ψB ψA

/-- **P1 非退化构造**：存在权重与两成员联合坐标使加权 fiber margin 非零（d=1 见证）。
这只证明联合目标*可以*携带成员差异，不证明该差异跨模态可预测或语义正确。 -/
theorem weighted_fiber_margin_nonzero :
    ∃ (q ψA ψB : Fin 1 → ℝ), fiberMargin q ψA ψB ≠ 0 := by
  refine ⟨fun _ => 1, fun _ => 1, fun _ => 0, ?_⟩
  have h1 : fiberMargin (fun _ : Fin 1 => (1 : ℝ)) (fun _ => (1 : ℝ)) (fun _ => (0 : ℝ)) = 1 := by
    simp [fiberMargin, score]
  rw [h1]
  norm_num

end PredictabilityGradedJoint
