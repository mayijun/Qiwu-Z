import Mathlib

/-!
# SPT 自动 z0 凸组合门控（DEV §4.1.17）的有限数学边界

对应 `math/dev.md` §4.1.17。证明逐坐标标量层面的代数与有界性命题：
- T1：标准 sigmoid 值严格落在 (0,1)；
- T2：凸组合端点 α=0 → query Z，α=1 → reader Z；
- T3：两端相等时凸组合恒等（idempotent）；
- T4：α∈[0,1] 时凸组合绝对值不超过两端最大绝对值（凸包界）；
- T5：相对 query 端的位移界 `|z0 - zq| = α·|zr - zq|`；
- T6：α=sigmoid(x) 时 T4 成立；
- T7：α=sigmoid(x)、两端相等时恒等。

边界：仅证前向代数/凸包/有界性与无目标依赖的坐标级性质，不证明 α 学成
最优、不证明 source usage/CE/top1 改善或训练收敛；α 初始化 0.5 只是对称起点，
效果必须经预注册 screen 检验。
-/

set_option linter.unusedVariables false

namespace SptAutoZ0

/-- 标准 logistic sigmoid：`σ(x)=1/(1+exp(-x))`。 -/
noncomputable def sigmoid (x : ℝ) : ℝ := 1 / (1 + Real.exp (-x))

/-- 单坐标凸组合 z0=(1-α)·zq+α·zr。 -/
def blend (zq zr a : ℝ) : ℝ := (1 - a) * zq + a * zr

/-- T1：sigmoid 严格落在 (0,1)。 -/
theorem T1_sigmoid_mem_Ioo (x : ℝ) :
    0 < sigmoid x ∧ sigmoid x < 1 := by
  unfold sigmoid
  have hpos : 0 < Real.exp (-x) := Real.exp_pos _
  have hden : 0 < 1 + Real.exp (-x) := by positivity
  constructor
  · positivity
  · rw [div_lt_one hden]
    linarith

/-- T2a：α=0 退化为 query 端。 -/
theorem T2_zero_query_endpoint (zq zr : ℝ) : blend zq zr 0 = zq := by
  unfold blend
  ring

/-- T2b：α=1 退化为 reader 端。 -/
theorem T2_one_reader_endpoint (zq zr : ℝ) : blend zq zr 1 = zr := by
  unfold blend
  ring

/-- T3：两端相等时凸组合恒等。 -/
theorem T3_idempotent (z : ℝ) (a : ℝ) : blend z z a = z := by
  unfold blend
  ring

/-- T4：α∈[0,1] 凸组合绝对值 ≤ 两端最大绝对值（凸包界）。 -/
theorem T4_abs_blend_le_max (zq zr a : ℝ)
    (ha0 : 0 ≤ a) (ha1 : a ≤ 1) :
    |blend zq zr a| ≤ max |zq| |zr| := by
  unfold blend
  calc
    |(1 - a) * zq + a * zr|
        ≤ |(1 - a) * zq| + |a * zr| := abs_add_le _ _
    _ = (1 - a) * |zq| + a * |zr| := by
      rw [abs_mul, abs_mul]
      rw [abs_of_nonneg (by linarith : 0 ≤ 1 - a), abs_of_nonneg ha0]
    _ ≤ (1 - a) * max |zq| |zr| + a * max |zq| |zr| := by
      have hq : |zq| ≤ max |zq| |zr| := le_max_left _ _
      have hr : |zr| ≤ max |zq| |zr| := le_max_right _ _
      nlinarith
    _ = max |zq| |zr| := by ring

/-- T5：相对 query 端的位移界。 -/
theorem T5_abs_blend_sub_query (zq zr a : ℝ) (ha0 : 0 ≤ a) :
    |blend zq zr a - zq| = a * |zr - zq| := by
  unfold blend
  have h : (1 - a) * zq + a * zr - zq = a * (zr - zq) := by ring
  rw [h, abs_mul, abs_of_nonneg ha0]

/-- T6：sigmoid 门控下凸包界成立。 -/
theorem T6_sigmoid_blend_abs_le_max (zq zr x : ℝ) :
    |blend zq zr (sigmoid x)| ≤ max |zq| |zr| := by
  have h := T1_sigmoid_mem_Ioo x
  exact T4_abs_blend_le_max zq zr (sigmoid x) (le_of_lt h.1) (le_of_lt h.2)

/-- T7：sigmoid 门控下两端相等时恒等。 -/
theorem T7_sigmoid_idempotent (z x : ℝ) :
    blend z z (sigmoid x) = z := by
  exact T3_idempotent z (sigmoid x)

/-- T8：sigmoid 门控是严格凸组合（α∈(0,1)），不会在初始化退化为端点。 -/
theorem T8_sigmoid_strict_convex (zq zr x : ℝ) :
    0 < sigmoid x ∧ sigmoid x < 1 ∧
      blend zq zr (sigmoid x) = (1 - sigmoid x) * zq + sigmoid x * zr := by
  have h := T1_sigmoid_mem_Ioo x
  exact ⟨h.1, h.2, rfl⟩

end SptAutoZ0
