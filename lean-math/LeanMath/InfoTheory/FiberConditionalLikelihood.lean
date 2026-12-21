import Mathlib
import LeanMath.Encoder.SymmetricAnchorFrame
import LeanMath.Reasoning.CaptionBagObjective

/-!
# PG-FCL fiber 条件蒸馏的有限代数（DEV §2.2.264，候选 B；P1/P5/P6/P7 有限部分）

对应 `math/dev.md` §2.2.262 候选 B 与 §2.2.264。同一图像 fiber `C_i` 的多条 caption
成员上构造教师/学生分布，用 KL（或等价交叉熵）匹配教师的**软**条件分布，而不是把同图
caption 当跨图负例推开。本文件只证明有限维分布代数与 `K=2` 闭式梯度/退化几何：

- `fiberCE` / `fiberKL` / `fiberEntropy` 定义；
- `fiberKL_eq_ce_sub_entropy`：KL = 交叉熵 − 教师熵，故学生侧最小化 KL 等价于最小化 CE；
- `fiberKL_nonneg`：正分布、各自归一化时 KL ≥ 0（有限和 Gibbs 不等式）；
- `fcl_common_mode_invariant`：温度缩放后的全体 logits 共同平移不改变 softmax
  （复用 `SymmetricAnchorFrame.softmax_shift`），共同模方向不可辨识（P5/P7）；
- `softmax_pos` / `softmax_le_one`：有限 softmax 严格正且 ≤ 1；
- `softmax_fin_one` / `fiberCE_fin_one_zero`：`K=1` 单成员 fiber 分布恒为 1、CE 为 0，
  即 B=1 下“一个 fiber 只有一条 caption”时该目标无成员对比信息，必须旁路（P6）；
- `binaryTeacher` / `binaryStudent` / `binaryCE`：`K=2` 时教师 `(q,1-q)`、学生
  `(sigmoid x, 1-sigmoid x)`（`x=(u0-u1)/τ`）的软目标交叉熵闭式
  `log(1+e^{-x})+(1-q)x`；
- `fiberCE_binary_eq`：闭式与一般 `fiberCE` 在 `Fin 2` 上逐位相等；
- `hasDerivAt_binaryCE`：对相对 logit `x` 的导数恰为 `sigmoid x - q`（标准二分类残差）；
- `binaryCE_match_grad_zero` / `uniform_binary_stationary_at_zero`：匹配点与均匀教师、
  等 logit 点的驻点；
- `uniform_deriv_pos_of_pos` / `uniform_deriv_neg_of_neg`：均匀教师下梯度符号 = `x` 符号，
  故等 logit 是其唯一最小——**教师均匀时本目标正确地不制造成员分离**，反塌缩须另有守卫；
- `binaryCE_grad_interior_bounds`：内点软目标 `0<q<1` 时梯度被严格夹在 `(-q,1-q)`，
  有限 `x` 处不出现 one-hot 饱和的零梯度（饱和零梯度只在 `q=1` 极限出现）。

**不形式化**：真实教师分布的标定/温度选择、`q` 可预测性分级与 H-PG1 语义有效性、
估计误差、Adam/裁剪/梯度累积后的更新、fiber 采样与 resume、泛化与端到端语义收益。
-/

namespace PredictabilityFiberConditionalLikelihood

open scoped BigOperators

variable {ι : Type*} [Fintype ι]

/-- 交叉熵 `H(t,p) = ∑_j t_j (-log p_j)`（教师 `t` 与学生 `p`）。 -/
noncomputable def fiberCE (t p : ι → ℝ) : ℝ :=
  ∑ j : ι, t j * (-Real.log (p j))

/-- KL 散度 `KL(t‖p) = ∑_j t_j log(t_j/p_j)`。 -/
noncomputable def fiberKL (t p : ι → ℝ) : ℝ :=
  ∑ j : ι, t j * Real.log (t j / p j)

/-- 分布熵 `H(t) = -∑_j t_j log t_j`。 -/
noncomputable def fiberEntropy (t : ι → ℝ) : ℝ :=
  -∑ j : ι, t j * Real.log (t j)

/-- KL = 交叉熵 − 教师熵（教师/学生逐坐标严格正，保证 log 除法合法）。
因此对学生 `p` 而言，最小化 `KL(t‖p)` 与最小化 `fiberCE t p` 有相同最优解。 -/
theorem fiberKL_eq_ce_sub_entropy (t p : ι → ℝ)
    (ht : ∀ j, 0 < t j) (hp : ∀ j, 0 < p j) :
    fiberKL t p = fiberCE t p - fiberEntropy t := by
  unfold fiberKL fiberCE fiberEntropy
  rw [sub_neg_eq_add, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  rw [Real.log_div (ne_of_gt (ht j)) (ne_of_gt (hp j))]
  ring

/-- 有限和 Gibbs 不等式：正概率分布 `t,p` 各自归一化时 `KL(t‖p) ≥ 0`。 -/
theorem fiberKL_nonneg (t p : ι → ℝ)
    (ht : ∀ j, 0 < t j) (hp : ∀ j, 0 < p j)
    (htsum : ∑ j, t j = 1) (hpsum : ∑ j, p j = 1) :
    0 ≤ fiberKL t p := by
  -- 逐坐标 log 上界：log y ≤ y - 1，取 y = p_j / t_j。
  have hterm : ∀ j, t j * Real.log (p j / t j) ≤ p j - t j := by
    intro j
    have hlog : Real.log (p j / t j) ≤ p j / t j - 1 :=
      Real.log_le_sub_one_of_pos (div_pos (hp j) (ht j))
    have hmul : t j * Real.log (p j / t j) ≤ t j * (p j / t j - 1) :=
      mul_le_mul_of_nonneg_left hlog (ht j).le
    have heq : t j * (p j / t j - 1) = p j - t j := by
      field_simp [ne_of_gt (ht j)]
    rwa [heq] at hmul
  have hsum_le : ∑ j, t j * Real.log (p j / t j) ≤ ∑ j, (p j - t j) :=
    Finset.sum_le_sum (fun j _ => hterm j)
  have hzero : ∑ j, (p j - t j) = 0 := by
    rw [Finset.sum_sub_distrib, hpsum, htsum]
    ring
  have hkl_neg : fiberKL t p = -∑ j, t j * Real.log (p j / t j) := by
    unfold fiberKL
    rw [← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro j _
    have hinv : Real.log (t j / p j) = -Real.log (p j / t j) := by
      have h := Real.log_inv (x := t j / p j)
      rw [inv_div] at h
      linarith
    rw [hinv]
    ring
  rw [hkl_neg]
  linarith

/-- 有限 softmax 每个坐标严格正（分母含该坐标的正指数项且所有项为正）。 -/
theorem softmax_pos (x : ι → ℝ) (j : ι) :
    0 < SymmetricAnchorFrame.softmax x j := by
  unfold SymmetricAnchorFrame.softmax
  apply div_pos (Real.exp_pos _)
  exact Finset.sum_pos (fun i _ => Real.exp_pos _) ⟨j, Finset.mem_univ j⟩

/-- 有限 softmax 每个坐标不超过 1（该坐标的指数项 ≤ 整个正分母）。 -/
theorem softmax_le_one (x : ι → ℝ) (j : ι) :
    SymmetricAnchorFrame.softmax x j ≤ 1 := by
  unfold SymmetricAnchorFrame.softmax
  have hden : 0 < ∑ i : ι, Real.exp (x i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) ⟨j, Finset.mem_univ j⟩
  rw [div_le_one hden]
  exact Finset.single_le_sum (fun i _ => (Real.exp_pos (x i)).le) (Finset.mem_univ j)

/-- **P5/P7 共同模不可辨识**：温度缩放后的全体 logits 再共同平移常数 `c`
（对应未归一化分数整体加 `c`，在温度 `τ≠0` 下变为 `c/τ`），softmax 分布不变。
故 fiber 条件分布只约束成员间相对差，共同模方向必须依赖既有谱/迹守卫。 -/
theorem fcl_common_mode_invariant (u : ι → ℝ) (τ c : ℝ) (_hτ : τ ≠ 0) :
    SymmetricAnchorFrame.softmax (fun j => (u j + c) / τ)
      = SymmetricAnchorFrame.softmax (fun j => u j / τ) := by
  have hfun : (fun j : ι => (u j + c) / τ) = fun j : ι => u j / τ + c / τ := by
    funext j; ring
  rw [hfun]
  exact SymmetricAnchorFrame.softmax_shift (fun j => u j / τ) (c / τ)

/-- **P6 K=1 平凡**：单成员 fiber 上 softmax 概率恒为 1。 -/
theorem softmax_fin_one (x : Fin 1 → ℝ) :
    SymmetricAnchorFrame.softmax x 0 = 1 := by
  unfold SymmetricAnchorFrame.softmax
  rw [Fin.sum_univ_one]
  exact div_self (Real.exp_ne_zero (x 0))

/-- **P6 K=1 旁路**：单成员 fiber 上教师/学生都为退化分布（值 1）时交叉熵为 0，
不提供任何成员对比信号；实现必须在 `K<2` 时跳过本项而非制造伪梯度。 -/
theorem fiberCE_fin_one_zero (t p : Fin 1 → ℝ) (ht0 : t 0 = 1) (hp0 : p 0 = 1) :
    fiberCE t p = 0 := by
  unfold fiberCE
  rw [Fin.sum_univ_one, ht0, hp0]
  simp [Real.log_one]

/-- `K=2` 教师分布：成员 0 概率 `q`，成员 1 概率 `1-q`（软标签，`q∈[0,1]`）。 -/
noncomputable def binaryTeacher (q : ℝ) : Fin 2 → ℝ :=
  fun j => if j = 0 then q else 1 - q

/-- `K=2` 学生分布：成员 0 概率 `sigmoid x`，成员 1 为 `1-sigmoid x`，
其中 `x=(u0-u1)/τ` 是两成员的温度缩放相对 logit。 -/
noncomputable def binaryStudent (x : ℝ) : Fin 2 → ℝ :=
  fun j => if j = 0 then Real.sigmoid x else 1 - Real.sigmoid x

/-- `K=2` 软目标交叉熵的闭式：`log(1+e^{-x}) + (1-q)x`。 -/
noncomputable def binaryCE (q x : ℝ) : ℝ :=
  Real.log (1 + Real.exp (-x)) + (1 - q) * x

/-- 二元学生分布就是相对 logit 为 `x`、另一 logit 为 0 的二项 softmax。 -/
theorem binaryStudent_eq_softmax (x : ℝ) :
    binaryStudent x
      = SymmetricAnchorFrame.softmax (fun j : Fin 2 => if j = 0 then x else 0) := by
  let u : Fin 2 → ℝ := fun j => if j = 0 then x else 0
  have hden : (∑ i : Fin 2, Real.exp (u i)) = Real.exp x + 1 := by
    simp [u, Fin.sum_univ_two]
  have hsig : Real.sigmoid x = Real.exp x / (1 + Real.exp x) := by
    rw [Real.sigmoid, Real.exp_neg]
    field_simp [Real.exp_ne_zero x]
    ring
  have hs0 : SymmetricAnchorFrame.softmax u 0 = Real.sigmoid x := by
    unfold SymmetricAnchorFrame.softmax
    rw [hden]
    simp [u]
    rw [hsig]
    ring
  have hs1 : SymmetricAnchorFrame.softmax u 1 = 1 - Real.sigmoid x := by
    unfold SymmetricAnchorFrame.softmax
    rw [hden]
    simp [u]
    have h1 : 1 - Real.sigmoid x = 1 / (1 + Real.exp x) := by
      rw [hsig]
      field_simp [Real.exp_ne_zero x]
      ring
    rw [h1]
    ring
  funext j
  fin_cases j
  · exact hs0.symm
  · exact hs1.symm

/-- 两个对数恒等式：`-log σ(x) = log(1+e^{-x})`，
`-log(1-σ(x)) = x + log(1+e^{-x})`。 -/
theorem neg_log_sigmoid_identities (x : ℝ) :
    -Real.log (Real.sigmoid x) = Real.log (1 + Real.exp (-x)) ∧
    -Real.log (1 - Real.sigmoid x) = x + Real.log (1 + Real.exp (-x)) := by
  have h1pos : 0 < 1 + Real.exp (-x) := by positivity
  constructor
  · rw [Real.sigmoid]
    rw [Real.log_inv]
    ring
  · have h1 : 1 - Real.sigmoid x = Real.exp (-x) / (1 + Real.exp (-x)) := by
      rw [Real.sigmoid]
      field_simp [Real.exp_ne_zero x, Real.exp_ne_zero (-x)]
      ring
    rw [h1, Real.log_div (Real.exp_ne_zero (-x)) (ne_of_gt h1pos), Real.log_exp]
    ring

/-- 闭式 `binaryCE` 与一般 `fiberCE` 在 `Fin 2` 教师/学生分布上逐位相等。 -/
theorem fiberCE_binary_eq (q x : ℝ) :
    fiberCE (binaryTeacher q) (binaryStudent x) = binaryCE q x := by
  obtain ⟨h0, h1⟩ := neg_log_sigmoid_identities x
  have ht0 : binaryTeacher q 0 = q := by simp [binaryTeacher]
  have ht1 : binaryTeacher q 1 = 1 - q := by simp [binaryTeacher]
  have hp0 : binaryStudent x 0 = Real.sigmoid x := by simp [binaryStudent]
  have hp1 : binaryStudent x 1 = 1 - Real.sigmoid x := by simp [binaryStudent]
  unfold fiberCE binaryCE
  rw [Fin.sum_univ_two, ht0, ht1, hp0, hp1, h0, h1]
  ring

/-- **P5 K=2 一阶梯度**：闭式二元软目标 CE 对相对 logit `x` 的导数恰为
学生概率减教师概率 `sigmoid x - q`。匹配点之外梯度非零，且方向正确
（学生概率偏高时为正，增大 `x` 反而增大损失，梯度下降把 `x` 拉回匹配）。 -/
theorem hasDerivAt_binaryCE (q x : ℝ) :
    HasDerivAt (binaryCE q) (Real.sigmoid x - q) x := by
  -- f(x) = softplus(-x) = log(1+e^{-x})，导数 = -sigmoid(-x) = -(1-sigmoid x)。
  have hsp := JEPA.CaptionBagObjective.hasDerivAt_softplus (-x)
  have hneg : HasDerivAt (fun y : ℝ => -y) (-1) x := (hasDerivAt_id x).neg
  have hcomp0 := hsp.comp x hneg
  have hfun : (JEPA.CaptionBagObjective.softplus ∘ fun y : ℝ => -y)
      = fun y : ℝ => Real.log (1 + Real.exp (-y)) := by
    funext y
    simp [JEPA.CaptionBagObjective.softplus]
  have hcomp : HasDerivAt (fun y : ℝ => Real.log (1 + Real.exp (-y)))
      (-(1 - Real.sigmoid x)) x := by
    rw [← hfun]
    convert hcomp0 using 1
    rw [Real.sigmoid_neg]
    ring
  have hlin : HasDerivAt (fun y : ℝ => (1 - q) * y) (1 - q) x := by
    simpa using (hasDerivAt_id x).const_mul (1 - q)
  have hsum := hcomp.add hlin
  have hb : binaryCE q
      = (fun y : ℝ => Real.log (1 + Real.exp (-y))) + fun y : ℝ => (1 - q) * y := by
    funext y
    unfold binaryCE
    simp [Pi.add_apply]
  rw [hb]
  convert hsum using 1
  ring

/-- 匹配点（学生概率等于教师软概率）处梯度为零。 -/
theorem binaryCE_match_grad_zero (q x : ℝ) (h : Real.sigmoid x = q) :
    HasDerivAt (binaryCE q) 0 x := by
  have hd := hasDerivAt_binaryCE q x
  rw [h] at hd
  simpa using hd

/-- **P5 均匀教师退化点**：教师为 `(1/2,1/2)` 且两成员 logit 相等（`x=0`）时，
CE 恰为 `log 2` 且梯度为 0。这是 softmax 不可辨识/均匀退化的驻点；
它是均匀教师的正确最优，不是本目标能逃逸的塌缩。 -/
theorem uniform_binary_stationary_at_zero :
    binaryCE (1 / 2) 0 = Real.log 2 ∧
    HasDerivAt (binaryCE (1 / 2)) 0 0 := by
  constructor
  · unfold binaryCE
    simp [Real.exp_zero]
    norm_num
  · have hd := hasDerivAt_binaryCE (1 / 2) 0
    rw [Real.sigmoid_zero] at hd
    simpa using hd

/-- 均匀教师下 `x>0` 时梯度严格为正（`sigmoid` 严格单调，`σ(0)=1/2`）。 -/
theorem uniform_deriv_pos_of_pos {x : ℝ} (hx : 0 < x) :
    0 < Real.sigmoid x - 1 / 2 := by
  have hm : Real.sigmoid 0 < Real.sigmoid x := Real.sigmoid_strictMono hx
  rw [Real.sigmoid_zero] at hm
  linarith

/-- 均匀教师下 `x<0` 时梯度严格为负。 -/
theorem uniform_deriv_neg_of_neg {x : ℝ} (hx : x < 0) :
    Real.sigmoid x - 1 / 2 < 0 := by
  have hm : Real.sigmoid x < Real.sigmoid 0 := Real.sigmoid_strictMono hx
  rw [Real.sigmoid_zero] at hm
  linarith

/-- **P5 内点软目标无饱和零梯度**：教师概率严格在 `(0,1)` 时，任意有限 `x` 的梯度
严格夹在 `(-q, 1-q)` 内，不会像 one-hot `q=1` 饱和极限那样在 `σ(x)→1` 时梯度消失。
这为“软分布蒸馏比硬正确配对更不易饱和”提供有限代数依据，但不证明训练稳定或收益。 -/
theorem binaryCE_grad_interior_bounds {q x : ℝ} (hq0 : 0 < q) (hq1 : q < 1) :
    -q < Real.sigmoid x - q ∧ Real.sigmoid x - q < 1 - q := by
  constructor
  · linarith [Real.sigmoid_pos x]
  · linarith [Real.sigmoid_lt_one x]

end PredictabilityFiberConditionalLikelihood
