import Mathlib

/-!
# §2.2.170 队列 InfoNCE 的对齐力：逐样本 softmax 的单调性与正损失（Lean C1–C3）

对应 `math/dev.md` §2.2.170：把"回归到教师行"换成"在记忆队列的软最大里认出自己的教师行"。

数值上等价、代数上更好证的 log-sum-exp 形式：

\[
\mathcal{L}(z_p, z_n)=\log\Bigl(1+\sum_{j}\exp(z_{n,j}-z_p)\Bigr),
\]

`zp` 是**配对**相似度（当前样本与它自己的教师行），`zn j` 是队列里**非配对**的相似度。

**结论。**
- **C1** `nce_strictAnti_zp`：配对相似度升高 ⇒ 损失**严格下降**。
- **C2** `nce_strictMono_shift`：把某个竞争者整体抬高 ⇒ 损失**严格上升**。
- **C3** `nce_pos`：任何有限 logits 下损失**严格为正** ⇒ 永不饱和。

**边界（本文件不证）。**
(a) 只证单调性/正性，不证收敛、不证与 top-1 的定量关系；
(b) 不含温度 `τ`（等价于 logits 除以 `τ`，单调性不变）；
(c) 不证"共享适配器下最优解要求配对成为唯一最大"（需引入内积与非退化条件）；
(d) 队列陈旧/采样偏差不在本节（见 §2.2.166）。
-/

namespace LeanMath.QueueContrastive

/-- 队列 InfoNCE（log-sum-exp 形式）。 -/
noncomputable def nce {ι : Type*} [Fintype ι] (zp : ℝ) (zn : ι → ℝ) : ℝ :=
  Real.log (1 + ∑ j, Real.exp (zn j - zp))

/-- **C3**：损失严格为正。 -/
theorem nce_pos {ι : Type*} [Fintype ι] [Nonempty ι] (zp : ℝ) (zn : ι → ℝ) :
    0 < nce zp zn := by
  have hexp : 0 < ∑ j, Real.exp (zn j - zp) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  have h1 : (1 : ℝ) < 1 + ∑ j, Real.exp (zn j - zp) := by linarith
  have := Real.log_lt_log (by norm_num : (0 : ℝ) < 1) h1
  simpa [nce, Real.log_one] using this

/-- **C1**：配对相似度升高 ⇒ 损失严格下降。 -/
theorem nce_strictAnti_zp {ι : Type*} [Fintype ι] [Nonempty ι] (zn : ι → ℝ) :
    StrictAnti fun zp => nce zp zn := by
  intro a b hab
  have hterm : ∀ j, Real.exp (zn j - b) < Real.exp (zn j - a) := fun j =>
    Real.exp_lt_exp.mpr (by linarith)
  have hsum : ∑ j, Real.exp (zn j - b) < ∑ j, Real.exp (zn j - a) :=
    Finset.sum_lt_sum (fun j _ => le_of_lt (hterm j))
      ⟨Classical.arbitrary ι, Finset.mem_univ _, hterm _⟩
  have h1 : (1 : ℝ) + ∑ j, Real.exp (zn j - b) < 1 + ∑ j, Real.exp (zn j - a) := by
    linarith
  unfold nce
  exact Real.log_lt_log (by positivity) h1

/-- **C2**：若每个竞争者的相似度都只升不降、且至少一个严格上升，则损失严格上升。 -/
theorem nce_strictMono_zn {ι : Type*} [Fintype ι]
    (zp : ℝ) {zn zn' : ι → ℝ} (hle : ∀ j, zn j ≤ zn' j)
    (hlt : ∃ j, zn j < zn' j) : nce zp zn < nce zp zn' := by
  have hterm : ∀ j, Real.exp (zn j - zp) ≤ Real.exp (zn' j - zp) := fun j =>
    Real.exp_le_exp.mpr (by linarith [hle j])
  obtain ⟨j₀, hj₀⟩ := hlt
  have hsum : ∑ j, Real.exp (zn j - zp) < ∑ j, Real.exp (zn' j - zp) :=
    Finset.sum_lt_sum (fun j _ => hterm j)
      ⟨j₀, Finset.mem_univ _, Real.exp_lt_exp.mpr (by linarith)⟩
  unfold nce
  exact Real.log_lt_log (by positivity) (by linarith)

end LeanMath.QueueContrastive
