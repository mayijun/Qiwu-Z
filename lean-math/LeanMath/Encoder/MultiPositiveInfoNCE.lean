import Mathlib

set_option maxHeartbeats 800000

/-! # 多正例集合 InfoNCE：共模不可降、常数解非零、梯度系数符号（DEV §2.2.134）

**机制定位。** C391 的普通 caption 均值回归与 C396 的固定参考配对均值（§2.2.112 S8）
在 400 步上均未形成可检索配对；§3.18 的双 caption good-view 回归在 C234/C252 上
混合偏负。本文件只处理尚未被这些实验覆盖的变体：**同一 scene 的多条 caption 作为
一个正例集合的对比/排序损失**，而不是把均值回归或单 caption 目标换个权重。

**定义（集合式，不是逐正例 CE 平均）。** 候选集 `N`，正例集 `P ⊆ N`，logits
`l : Fin G → ℝ`（实现中为 cosine/τ）：

`setCE l P N = -log ( Σ_{p∈P} exp(l p) / Σ_{j∈N} exp(l j) ).`

若改成“对每个 p∈P 的单正例 CE 取平均”，logits 全相等时仍是 `log |N|`，不会随
`|P|` 下降；集合式在均匀 logits 下为 `log(|N|/|P|)`，这是两者的实质差别。

**命题。**
* M1 `setCE_shift_invariant`：所有 logits 加同一常数，损失不变。故与 MSE 不同，
  沿“预测整体共模/数据集均值”方向不能降低损失。
* M2 `setCE_uniform_zero`：全零 logits 下 `setCE = log(|N|/|P|)`；
  `setCE_pos_of_negative`：只要存在 `j∈N\P` 且 `P≠∅`，损失严格为正；
  `setCE_eq_zero_of_P_eq_N`：`P=N` 时损失为 0。
  **B=1 硬边界**：若一个 microbatch/窗口里只有同一图像的 J 条 caption，
  `N=P`，损失与梯度恒为零；必须有其他 scene 的候选或历史 queue 负例。
* M3 `softmax_mass_sum_one`/`positive_mass_sum_one`/`grad_coeff_sum_zero`：
  logit 梯度系数 `q_k - q⁺_k`（`q_k=e^{l_k}/Z_N`，
  `q⁺_k=e^{l_k}/Z_P`（k∈P），否则 0）在全部候选上的和为 0，
  即共模方向的总梯度为零。
* M4 `grad_coeff_uniform_pos`/`grad_coeff_uniform_neg`：均匀 logits 下，
  正例系数 `1/|N|-1/|P|<0`（抬高正例 logit），负例系数 `1/|N|>0`（压低负例）。
  若 `j` 实际与 `i` 同 scene 却未被放进 `P`（重复行/漏标），它会被当作负例下压：
  这就是**假负例**的代数形式。

**严格边界。**
- 本文件只证有限实数 logits 上的代数与符号；`gradCoeff` 被定义为 softmax 反向的
  梯度系数，**没有**用 `HasDerivAt` 形式化“它等于 `∂L/∂l_k`”这一微积分事实。
- 不证编码器 Jacobian 非零、SGD 可达、收敛、泛化、语义正确或任何检索收益。
- 不证明“多正例能写入实例级配对身份”；它反而**放松**了同 scene 内的唯一性。
  不同 scene 但语义相近的样本仍是负例，语义假负例不在 M4 的可识别范围内。
- 不覆盖 queue 陈旧、历史行 detach、DDP、bf16、温度学习、显存或真实数据重复率。
-/

namespace MultiPositiveInfoNCE

open Real

variable {G : ℕ}

/-- 候选集 `S` 上的指数和。 -/
noncomputable def expSum (l : Fin G → ℝ) (S : Finset (Fin G)) : ℝ :=
  ∑ k ∈ S, exp (l k)

/-- 集合式多正例 InfoNCE：`-log(Σ_P e^l / Σ_N e^l)`。 -/
noncomputable def setCE (l : Fin G → ℝ) (P N : Finset (Fin G)) : ℝ :=
  - Real.log (expSum l P / expSum l N)

/-- 非空集合的指数和严格为正。 -/
theorem expSum_pos (l : Fin G → ℝ) {S : Finset (Fin G)} (hS : S.Nonempty) :
    0 < expSum l S := by
  unfold expSum
  exact Finset.sum_pos (fun k _ => Real.exp_pos (l k)) hS

theorem card_pos_of_nonempty {S : Finset (Fin G)} (hS : S.Nonempty) :
    (0 : ℝ) < S.card := by
  exact_mod_cast Finset.card_pos.mpr hS

/-! ### M1：共同 logit 平移不变 -/

/-- `Σ_S e^{c+l_k} = e^c Σ_S e^{l_k}`。 -/
theorem expSum_add_const (l : Fin G → ℝ) (c : ℝ) (S : Finset (Fin G)) :
    expSum (fun k => c + l k) S = exp c * expSum l S := by
  unfold expSum
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k _
  rw [Real.exp_add]

/-- 所有 logits 加同一常数不改变集合 CE。 -/
theorem setCE_shift_invariant (l : Fin G → ℝ) (c : ℝ)
    (P N : Finset (Fin G)) (hP : P.Nonempty) (hN : N.Nonempty) :
    setCE (fun k => c + l k) P N = setCE l P N := by
  unfold setCE
  rw [expSum_add_const, expSum_add_const]
  have hc : exp c ≠ 0 := ne_of_gt (Real.exp_pos c)
  have hp : expSum l P ≠ 0 := ne_of_gt (expSum_pos l hP)
  have hn : expSum l N ≠ 0 := ne_of_gt (expSum_pos l hN)
  congr 1
  congr 1
  field_simp

/-! ### M2：均匀 logits、负例存在与 P=N -/

/-- 全零 logits 下指数和只等于集合基数。 -/
theorem expSum_zero (S : Finset (Fin G)) : expSum (fun _ => 0) S = S.card := by
  simp [expSum]

/-- 全零 logits：`setCE = log(|N|/|P|)`。 -/
theorem setCE_uniform_zero (P N : Finset (Fin G)) (hP : P.Nonempty)
    (hPN : P ⊆ N) :
    setCE (fun _ => 0) P N = Real.log (N.card / P.card) := by
  have hN : N.Nonempty := hP.mono hPN
  unfold setCE
  rw [expSum_zero, expSum_zero]
  have hp : (0 : ℝ) < P.card := card_pos_of_nonempty hP
  have hn : (0 : ℝ) < N.card := card_pos_of_nonempty hN
  rw [← Real.log_inv, inv_div]

/-- `P=N` 时损失为 0：没有负例就没有排序信号。 -/
theorem setCE_eq_zero_of_P_eq_N (l : Fin G → ℝ) (P : Finset (Fin G))
    (hP : P.Nonempty) : setCE l P P = 0 := by
  unfold setCE
  have h : expSum l P ≠ 0 := ne_of_gt (expSum_pos l hP)
  rw [div_self h, Real.log_one, neg_zero]

/-- 存在未被列入正例的候选时，`setCE > 0`。 -/
theorem setCE_pos_of_negative (l : Fin G → ℝ) (P N : Finset (Fin G))
    (hP : P.Nonempty) (hPN : P ⊆ N)
    (hneg : ∃ j ∈ N, j ∉ P) : 0 < setCE l P N := by
  have hN : N.Nonempty := hP.mono hPN
  have hp : 0 < expSum l P := expSum_pos l hP
  have hn : 0 < expSum l N := expSum_pos l hN
  have hsdiff : (N \ P).Nonempty := by
    obtain ⟨j, hjN, hjP⟩ := hneg
    exact ⟨j, Finset.mem_sdiff.mpr ⟨hjN, hjP⟩⟩
  have hdisj : Disjoint P (N \ P) := by
    rw [Finset.disjoint_left]
    intro a haP haDiff
    exact (Finset.mem_sdiff.mp haDiff).2 haP
  have hunion : P ∪ (N \ P) = N := by
    rw [Finset.union_sdiff_of_subset hPN]
  have hsplit : expSum l N = expSum l P + expSum l (N \ P) := by
    have hNsplit : N = P ∪ (N \ P) := hunion.symm
    calc
      expSum l N = expSum l (P ∪ (N \ P)) := congrArg (expSum l) hNsplit
      _ = expSum l P + expSum l (N \ P) := by
        unfold expSum
        rw [Finset.sum_union hdisj]
  have hextra : 0 < expSum l (N \ P) := expSum_pos l hsdiff
  have hlt : expSum l P < expSum l N := by linarith
  unfold setCE
  have hlog : Real.log (expSum l P) < Real.log (expSum l N) :=
    Real.log_lt_log hp hlt
  rw [Real.log_div hp.ne' hn.ne']
  linarith

/-! ### M3：softmax 质量与共模梯度系数 -/

/-- 候选集上的 softmax 系数 `e^{l_k}/Z_N`。 -/
noncomputable def qNeg (l : Fin G → ℝ) (N : Finset (Fin G)) (k : Fin G) : ℝ :=
  exp (l k) / expSum l N

/-- 正例集上的归一化系数；非正例为 0。 -/
noncomputable def qPos (l : Fin G → ℝ) (P : Finset (Fin G)) (k : Fin G) : ℝ :=
  if k ∈ P then exp (l k) / expSum l P else 0

/-- logit 梯度系数：负例 softmax 质量减去正例集合质量。 -/
noncomputable def gradCoeff (l : Fin G → ℝ) (P N : Finset (Fin G)) (k : Fin G) : ℝ :=
  qNeg l N k - qPos l P k

/-- 候选集 softmax 质量和为 1。 -/
theorem softmax_mass_sum_one (l : Fin G → ℝ) {N : Finset (Fin G)}
    (hN : N.Nonempty) : ∑ k ∈ N, qNeg l N k = 1 := by
  have hne : expSum l N ≠ 0 := ne_of_gt (expSum_pos l hN)
  unfold qNeg
  simp_rw [div_eq_mul_inv]
  rw [← Finset.sum_mul]
  exact mul_inv_cancel₀ hne

/-- 正例集合质量在候选集上的和为 1（`P ⊆ N`，非正例项为 0）。 -/
theorem positive_mass_sum_one (l : Fin G → ℝ) {P N : Finset (Fin G)}
    (hP : P.Nonempty) (hPN : P ⊆ N) : ∑ k ∈ N, qPos l P k = 1 := by
  have hN : N.Nonempty := hP.mono hPN
  rw [← Finset.sum_subset hPN]
  · unfold qPos
    have hsum : ∑ k ∈ P, (if k ∈ P then exp (l k) / expSum l P else 0)
        = ∑ k ∈ P, exp (l k) / expSum l P := by
      apply Finset.sum_congr rfl
      intro k hk
      rw [if_pos hk]
    rw [hsum]
    have hne : expSum l P ≠ 0 := ne_of_gt (expSum_pos l hP)
    simp_rw [div_eq_mul_inv]
    rw [← Finset.sum_mul]
    exact mul_inv_cancel₀ hne
  · intro k _ hkP
    rw [qPos, if_neg hkP]

/-- 梯度系数总和为 0：沿全 1（共模）方向的总梯度为零。 -/
theorem grad_coeff_sum_zero (l : Fin G → ℝ) {P N : Finset (Fin G)}
    (hP : P.Nonempty) (hPN : P ⊆ N) :
    ∑ k ∈ N, gradCoeff l P N k = 0 := by
  have hN : N.Nonempty := hP.mono hPN
  unfold gradCoeff
  rw [Finset.sum_sub_distrib, softmax_mass_sum_one l hN,
    positive_mass_sum_one l hP hPN, sub_self]

/-! ### M4：均匀 logits 下的正负方向 -/

/-- 均匀 logits 下负例系数为 `1/|N| > 0`。 -/
theorem grad_coeff_uniform_neg (P N : Finset (Fin G)) (hN : N.Nonempty)
    {k : Fin G} (hk : k ∈ N) (hkP : k ∉ P) :
    0 < gradCoeff (fun _ => 0) P N k := by
  have hn : (0 : ℝ) < N.card := card_pos_of_nonempty hN
  unfold gradCoeff qNeg qPos expSum
  simp only [Real.exp_zero, if_neg hkP]
  have hsum : (∑ _ ∈ N, (1 : ℝ)) = N.card := by simp
  rw [hsum]
  simp only [sub_zero]
  exact one_div_pos.mpr hn

/-- 均匀 logits 下正例系数为 `1/|N| - 1/|P| < 0`（要求 `P` 是 `N` 的真子集）。 -/
theorem grad_coeff_uniform_pos (P N : Finset (Fin G)) (hP : P.Nonempty)
    (hPN : P ⊆ N) (hproper : P ≠ N) {k : Fin G} (hk : k ∈ P) :
    gradCoeff (fun _ => 0) P N k < 0 := by
  have hN : N.Nonempty := hP.mono hPN
  have hp : (0 : ℝ) < P.card := card_pos_of_nonempty hP
  have hltcard : P.card < N.card := by
    exact Finset.card_lt_card ((Finset.ssubset_iff_subset_ne).mpr ⟨hPN, hproper⟩)
  have hn : (P.card : ℝ) < (N.card : ℝ) := by exact_mod_cast hltcard
  have hnpos : (0 : ℝ) < N.card := lt_trans hp hn
  unfold gradCoeff qNeg qPos expSum
  simp only [Real.exp_zero, if_pos hk]
  have hNsum : (∑ _ ∈ N, (1 : ℝ)) = N.card := by simp
  have hPsum : (∑ _ ∈ P, (1 : ℝ)) = P.card := by simp
  rw [hNsum, hPsum]
  have hinv : (N.card : ℝ)⁻¹ < (P.card : ℝ)⁻¹ :=
    inv_lt_inv₀ hnpos hp |>.mpr hn
  simpa [one_div] using hinv

/-! ### M5：任意 logits 下的正负梯度方向 -/

/-- `P ⊆ N` 时 `expSum P ≤ expSum N`：指数项非负，子集和不超过全集和。 -/
theorem expSum_mono (l : Fin G → ℝ) {P N : Finset (Fin G)} (hPN : P ⊆ N) :
    expSum l P ≤ expSum l N := by
  unfold expSum
  exact Finset.sum_le_sum_of_subset_of_nonneg hPN
    (fun k _ _ => (Real.exp_pos (l k)).le)

/-- 任意 logits 下，正例的梯度系数 `q_N - q_P ≤ 0`：集合 CE 总是抬高正例 logit。
注意这是“系数符号”，实际参数梯度还乘 encoder Jacobian 与温度。 -/
theorem grad_coeff_pos_nonpos (l : Fin G → ℝ) {P N : Finset (Fin G)}
    (hP : P.Nonempty) (hPN : P ⊆ N) {k : Fin G} (hk : k ∈ P) :
    gradCoeff l P N k ≤ 0 := by
  have hN : N.Nonempty := hP.mono hPN
  have hp : 0 < expSum l P := expSum_pos l hP
  have hn : 0 < expSum l N := expSum_pos l hN
  have hsum : expSum l P ≤ expSum l N := expSum_mono l hPN
  have hq : qNeg l N k ≤ qPos l P k := by
    unfold qNeg qPos
    rw [if_pos hk]
    exact div_le_div_of_nonneg_left (Real.exp_pos (l k)).le hp hsum
  unfold gradCoeff
  linarith

/-- 任意 logits 下，未入正例集的候选梯度系数严格为正：若它实际同 scene，
这就是假负例被下压的方向；与它当前相似度高低无关。 -/
theorem grad_coeff_neg_pos (l : Fin G → ℝ) {P N : Finset (Fin G)}
    (hN : N.Nonempty) {k : Fin G} (hkN : k ∈ N) (hkP : k ∉ P) :
    0 < gradCoeff l P N k := by
  have hn : 0 < expSum l N := expSum_pos l hN
  unfold gradCoeff qNeg qPos
  rw [if_neg hkP, sub_zero]
  exact div_pos (Real.exp_pos (l k)) hn

/-! ### M6：正例/负例系数总和与“加权质心”解释 -/

/-- 正例集合上的 qNeg 质量等于 `ZP/ZN`。 -/
theorem qNeg_sum_over_P (l : Fin G → ℝ) {P N : Finset (Fin G)}
    (hP : P.Nonempty) (hPN : P ⊆ N) :
    ∑ k ∈ P, qNeg l N k = expSum l P / expSum l N := by
  have hn : expSum l N ≠ 0 := ne_of_gt (expSum_pos l (hP.mono hPN))
  unfold qNeg expSum
  rw [Finset.sum_div]

/-- 正例项系数总和为 `ZP/ZN - 1`；均匀 logits 时即 `|P|/|N|-1`。
当 `ZP/ZN` 很小时约为 -1，而不是“每个正例各 -1”。 -/
theorem grad_coeff_positive_sum (l : Fin G → ℝ) {P N : Finset (Fin G)}
    (hP : P.Nonempty) (hPN : P ⊆ N) :
    ∑ k ∈ P, gradCoeff l P N k = expSum l P / expSum l N - 1 := by
  unfold gradCoeff
  rw [Finset.sum_sub_distrib, qNeg_sum_over_P l hP hPN,
    positive_mass_sum_one l hP (Finset.Subset.refl P)]

/-- N\P 上的系数总和为 `1-ZP/ZN`，与正例总和大小相等、符号相反。 -/
theorem grad_coeff_negative_sum (l : Fin G → ℝ) {P N : Finset (Fin G)}
    (hP : P.Nonempty) (hPN : P ⊆ N) :
    ∑ k ∈ N \ P, gradCoeff l P N k = 1 - expSum l P / expSum l N := by
  have hsdiff := Finset.sum_sdiff_eq_sub hPN
    (f := fun k => gradCoeff l P N k)
  have htotal := grad_coeff_sum_zero l hP hPN
  have hpos := grad_coeff_positive_sum l hP hPN
  rw [hsdiff, htotal, hpos]
  ring

/-! ### M7：与 SupCon“逐正例 CE 平均”的比较

标准 SupCon 对每个正例 p 各算一次单正例 CE，再对 p 取平均。其 logit 系数为
`q_k - 1[k∈P]/|P|`，而不是集合 logsumexp 版的 `q_k - q⁺_k`。两者只在均匀
logits 下逐元素相同；训练后集合版按 `e^{l_k}/ZP` 加权，倾向最容易的正例，
SupCon 则给每个正例相同的正项权重。 -/

noncomputable def supGradCoeff (l : Fin G → ℝ) (P N : Finset (Fin G))
    (k : Fin G) : ℝ :=
  qNeg l N k - if k ∈ P then (P.card : ℝ)⁻¹ else 0

/-- 均匀 logits 下集合版与 SupCon 版的系数完全一致。 -/
theorem grad_coeff_eq_sup_uniform (P N : Finset (Fin G))
    (hP : P.Nonempty) (hPN : P ⊆ N) (k : Fin G) :
    gradCoeff (fun _ => 0) P N k =
      supGradCoeff (fun _ => 0) P N k := by
  have hN0 := expSum_zero N
  have hP0 := expSum_zero P
  unfold gradCoeff supGradCoeff qNeg qPos
  rw [hN0, hP0]
  by_cases hk : k ∈ P
  · rw [if_pos hk, if_pos hk]
    simp [Real.exp_zero]
  · rw [if_neg hk, if_neg hk]

/-- SupCon 系数总和同样为 0。 -/
theorem sup_grad_coeff_sum_zero (l : Fin G → ℝ) {P N : Finset (Fin G)}
    (hP : P.Nonempty) (hPN : P ⊆ N) :
    ∑ k ∈ N, supGradCoeff l P N k = 0 := by
  have hN : N.Nonempty := hP.mono hPN
  unfold supGradCoeff
  rw [Finset.sum_sub_distrib, softmax_mass_sum_one l hN]
  have hsum : ∑ k ∈ N, (if k ∈ P then (P.card : ℝ)⁻¹ else 0) = 1 := by
    rw [← Finset.sum_subset hPN]
    · rw [Finset.sum_congr rfl (fun k hk => if_pos hk),
        Finset.sum_const, nsmul_eq_mul]
      have hp : (P.card : ℝ) ≠ 0 := by
        exact_mod_cast (ne_of_gt (card_pos_of_nonempty hP))
      exact mul_inv_cancel₀ hp
    · intro k _ hkP
      rw [if_neg hkP]
  rw [hsum, sub_self]

end MultiPositiveInfoNCE
