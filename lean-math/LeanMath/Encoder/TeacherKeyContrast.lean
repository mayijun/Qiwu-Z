import Mathlib

/-! # 教师键控的样本级对比：中心化偏置、margin 保持与 softplus 正性

对应 `math/active.md` §2.2.36。教师 key 固定，学生 query 由内容池化经投影头得到；
本文件只验证三条有限维代数/分析事实：

1. 对固定 query，key 减均值只改变逐 query 的常数偏置；
2. 若教师 key 的单位化内积 margin 为 `m`，学生 query 与真实 query 的距离不超过
   `ε`，则 `2ε < m` 时正 key 的内积仍严格大于负 key（条件性排序保持）；
3. pairwise sigmoid 的 softplus 在任意有限 logit 上严格为正，故有限参数不存在
   零损失平凡解。

不验证：教师 g 的身份可分性、优化可达性、队列无偏性、B=1 稳定性、训练收益或
语义对齐。Q 与 K 的归一化、温度与 bias 的具体取值也不在本文件的形式化范围内。
-/

namespace TeacherKeyContrast

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- key 中心化是逐 query 的常数偏置：`⟪q, k - μ⟫ = ⟪q, k⟫ - ⟪q, μ⟫`。 -/
theorem centered_inner (q k μ : E) :
    ⟪q, k - μ⟫_ℝ = ⟪q, k⟫_ℝ - ⟪q, μ⟫_ℝ := by
  rw [inner_sub_right]

/-- 单侧内积扰动界：`v` 单位（或范数不超过 1）时，query 误差直接界住内积误差。 -/
theorem inner_error_le_norm (p u v : E) (hv : ‖v‖ ≤ 1) :
    |⟪p, v⟫_ℝ - ⟪u, v⟫_ℝ| ≤ ‖p - u‖ := by
  have h : ⟪p, v⟫_ℝ - ⟪u, v⟫_ℝ = ⟪p - u, v⟫_ℝ := by
    rw [inner_sub_left]
  rw [h]
  calc |⟪p - u, v⟫_ℝ| ≤ ‖p - u‖ * ‖v‖ := abs_real_inner_le_norm _ _
    _ ≤ ‖p - u‖ * 1 := by
      exact mul_le_mul_of_nonneg_left hv (norm_nonneg _)
    _ = ‖p - u‖ := by ring

/-- margin 保持（条件性）：教师 key 的单位化内积 margin 为 `m`，学生 query 误差为
`ε`，则 `2ε < m` 时排序不变。这里只证明“若真实 query 已分离，则小误差 query 仍分离”，
不证明学生能找到该 query。 -/
theorem margin_preserved (p u v w : E) (ε m : ℝ)
    (hv : ‖v‖ ≤ 1) (hw : ‖w‖ ≤ 1)
    (hp : ‖p - u‖ ≤ ε)
    (hm : m ≤ ⟪u, v⟫_ℝ - ⟪u, w⟫_ℝ)
    (hε : 2 * ε < m) :
    ⟪p, w⟫_ℝ < ⟪p, v⟫_ℝ := by
  have h1 : ⟪u, v⟫_ℝ - ε ≤ ⟪p, v⟫_ℝ := by
    have := (abs_le.mp (inner_error_le_norm p u v hv)).1
    linarith
  have h2 : ⟪p, w⟫_ℝ ≤ ⟪u, w⟫_ℝ + ε := by
    have := (abs_le.mp (inner_error_le_norm p u w hw)).2
    linarith
  linarith

/-- softplus 严格正：任意有限 logit 下 pairwise sigmoid 损失没有零解。 -/
theorem softplus_pos (x : ℝ) : 0 < Real.log (1 + Real.exp x) := by
  apply Real.log_pos
  have hx : 0 < Real.exp x := Real.exp_pos x
  linarith

/-- 对称双向损失按半权重分解：`(a+b)/2 = a/2 + b/2`。 -/
theorem both_eq_halves (a b : ℝ) : (a + b) / 2 = a / 2 + b / 2 := by ring

/-- 两个非负分支的对称损失为零，当且仅当两分支同时为零。 -/
theorem both_zero_iff (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    (a + b) / 2 = 0 ↔ a = 0 ∧ b = 0 := by
  constructor
  · intro h
    have h2 : a + b = 0 := by linarith
    constructor <;> linarith
  · rintro ⟨rfl, rfl⟩
    ring

/-- 丢掉 t2i 分支后保留的是 i2t 的半权重项，而不是把 i2t 权重翻倍。
这是 C237 单变量实现选择的代数依据：`L_both = 0.5*L_i2t + 0.5*L_t2i`，
`direction=i2t` 返回 `0.5*L_i2t`。 -/
theorem drop_t2i_leaves_i2t_half (a b : ℝ) :
    (a + b) / 2 - b / 2 = a / 2 := by ring

/-- 非对称目标不是对称目标的等价改写：i2t 为零时，剩余的 t2i 分支仍可严格正，
故 `L_i2t=0` 不能推出 `L_both=0`。 -/
theorem i2t_zero_not_both_zero (b : ℝ) (hb : 0 < b) :
    (0 + b) / 2 ≠ 0 := by
  have h : (0 + b) / 2 = b / 2 := by ring
  rw [h]
  exact ne_of_gt (by linarith)

/-- 半权重和仍非负：去掉一个非负分支不会引入负损失。 -/
theorem both_nonneg (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    0 ≤ (a + b) / 2 := by linarith

/-- 子集负例损失不超过全集：对同一正键，负键集合 `H` 的负质量和 `h` 不超过
全集 `S` 的 `s` 时，去掉负键只会增大正键概率、降低损失。因此硬负例子集
优化的是全 softmax 损失的**下界**，不是上界。 -/
theorem subset_negative_loss_le_full (a h s : ℝ) (ha : 0 < a)
    (hh : 0 ≤ h) (h_le : h ≤ s) :
    -Real.log (a / (a + h)) ≤ -Real.log (a / (a + s)) := by
  have hah : 0 < a + h := by linarith
  have has : 0 < a + s := by linarith
  have hone : 1 / (a + s) ≤ 1 / (a + h) := by
    exact one_div_le_one_div_of_le hah (by linarith)
  have hfrac : a / (a + s) ≤ a / (a + h) := by
    calc
      a / (a + s) = a * (1 / (a + s)) := by ring
      _ ≤ a * (1 / (a + h)) := by
        exact mul_le_mul_of_nonneg_left hone ha.le
      _ = a / (a + h) := by ring
  have hlog := Real.log_le_log (div_pos ha has) hfrac
  linarith

/-- 同一大小的负例子集里，硬负例（负分数更大）给出更大的损失；
两键情形直接由 `subset_negative_loss_le_full` 得到。 -/
theorem harder_negative_loss_ge (a b_easy b_hard : ℝ) (ha : 0 < a)
    (hb_easy : 0 ≤ b_easy) (h_le : b_easy ≤ b_hard) :
    -Real.log (a / (a + b_easy)) ≤ -Real.log (a / (a + b_hard)) := by
  exact subset_negative_loss_le_full a b_easy b_hard ha hb_easy h_le

/-- 硬负例与易负例的损失可以显著不同：`a=1, b_hard=10, b_easy=0.01` 时，
硬负例损失 `-log(1/11)` 严格大于易负例损失 `-log(100/101)`。这只是目标函数
差异的 witness，不证明硬负例训练一定带来语义对齐。 -/
theorem hard_vs_easy_negative_witness :
    -Real.log (1 / 11) > -Real.log (100 / 101) := by
  have hpos1 : (0 : ℝ) < 1 / 11 := by norm_num
  have hpos2 : (0 : ℝ) < 100 / 101 := by norm_num
  have hlt : (1 / 11 : ℝ) < 100 / 101 := by norm_num
  have hlog := Real.log_lt_log hpos1 hlt
  linarith

end TeacherKeyContrast
