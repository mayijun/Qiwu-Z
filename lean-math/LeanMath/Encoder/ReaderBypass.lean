import Mathlib

set_option maxHeartbeats 400000

/-! # reader 尾部旁路：把 attention 消息直接接到 decoder 输入（DEV §2.2.165）

**证据起点（C407 §13，只读五段拆解）。** 在 `CrossModalReader` 的前向里逐段做词身份
多分类（同 fit/val/eval 划分、42 类、三种头）：`src_mean` $.124$、`attn_h`（`out` 前）
$.118$、`out_h`（尾部前）$.114$、`reader` 完整输出 $.068$（低于多数类 top-1 $.066$）、
`meanpath`（池化直接过尾部）$.149$。即：**身份活到 `out_h`，在 q 残差 + `norm1` +
`mlp` 这一段之后对线性读出不可见**；尾部本身不是固定的破坏映射，是位置特定的消息
与 q 的交互。

**候选机制（本节只推导，不实现）。** 给 reader 尾部加一条逐位置旁路

`y_j = x_j + β • h_j`，

其中 `x_j` 是现 reader 输出、`h_j` 是 `out` 之后（尾部之前）的消息、`β` 是标量
（零初始化；一般化为低秩 `β • (U Vᵀ h_j)` 时下面的命题逐条仍成立，只是把
`β • h` 换成 `B h`）。

**本文件的命题（全部只做内积/范数代数，不含概率假设）。**
* `bypass_readout`（P1）：任一读出方向 `u` 上，`⟨u,y⟩ = ⟨u,x⟩ + β⟨u,h⟩`。
  即旁路把消息项以**固定系数 β** 接进输出，尾部无法再把它收缩掉。
* `bypass_no_gain_orthogonal`（P2，方向上界）：若 `⟨u,h⟩ = 0`，则 `⟨u,y⟩ = ⟨u,x⟩`，
  旁路在该方向**一点信息也不加**。所以旁路的能力上限就是 `h` 自身的可读子空间，
  与内容词辅助头 A1（只教 `V_c−1` 个方向）是同一种上界。
* `bypass_injective`（P3）：`β ≠ 0` 时 `h ↦ x + β • h` 是单射——信息在该层不被合并。
* `exists_bypass_margin_pos`（P4）：身份方向上的 margin 为 `βγ + c`（`γ` 为消息侧
  间隔、`c` 为尾部污染）；只要 `γ ≠ 0`，总存在 `β` 使 margin 为正。
* `bypass_margin_monotone`（P5）：`γ > 0` 时 margin 关于 `β` 单调不减。
* `bypass_energy`（P6，代价等式）与 `bypass_energy_le`（P7，代价上界）：
  `‖y‖² = ‖x‖² + 2β⟨x,h⟩ + β²‖h‖² ≤ ‖x‖² + 2|β|‖x‖‖h‖ + β²‖h‖²`。
* `bypass_zero`（P8）：`β = 0` 时 `y = x` 逐位相等（零初始化严格等价旧路径）。

**边界（必须与结论一起读）。**
- P1/P2 是**线性读出**的代数事实，不保证训练过的 decoder 一定用上旁路；
  §2.2.150 的教训（connector 前旁路被 head/core 吸收）说明"有通道"不等于"有信号"。
- P4 只说"存在 `β` 使符号转正"，不给出 `β` 的可达性、不给出泛化、
  也不证明主 CE 不退化。
- P6/P7 是逐 token 能量界，不含 PR/d 与 rms 的期望口径；
  期望口径还需样本分布假设，本文件不主张。
- 本节不训练、不改默认、不涉及 `Z` 的目标，也不引入任何量化/离散瓶颈。
-/

namespace ReaderBypass

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ### P1：读出分解 -/

/-- 旁路后的读出等于"原读出 + β 倍消息读出"；消息项系数不随尾部变化。 -/
theorem bypass_readout (u x h : E) (β : ℝ) :
    inner ℝ u (x + β • h) = inner ℝ u x + β * inner ℝ u h := by
  rw [inner_add_right, inner_smul_right]

/-! ### P2：方向上界（旁路只在消息已有的方向上起作用） -/

/-- 若读出方向与消息正交，则旁路对该方向没有任何贡献。 -/
theorem bypass_no_gain_orthogonal (u x h : E) (β : ℝ) (hu : inner ℝ u h = 0) :
    inner ℝ u (x + β • h) = inner ℝ u x := by
  rw [bypass_readout, hu, mul_zero, add_zero]

/-! ### P3：旁路不合并信息 -/

/-- `β ≠ 0` 时 `h ↦ x + β • h` 是单射：尾部无法再把消息的不同取值映到同一点。 -/
theorem bypass_injective (x : E) {β : ℝ} (hβ : β ≠ 0) :
    Function.Injective (fun h : E => x + β • h) := by
  intro h₁ h₂ heq
  have hsub : β • h₁ = β • h₂ := add_left_cancel heq
  have hcancel : β⁻¹ • (β • h₁) = β⁻¹ • (β • h₂) := by rw [hsub]
  simpa [smul_smul, inv_mul_cancel₀ hβ] using hcancel

/-! ### P4/P5：margin 的符号与单调性 -/

/-- 身份方向上的 margin 为 `βγ + c`；只要消息侧间隔 `γ ≠ 0`，就存在把它推到正的 `β`。 -/
theorem exists_bypass_margin_pos (γ c : ℝ) (hγ : γ ≠ 0) :
    ∃ β : ℝ, 0 < β * γ + c := by
  refine ⟨(|c| + 1) / γ, ?_⟩
  have hmul : (|c| + 1) / γ * γ = |c| + 1 := div_mul_cancel₀ _ hγ
  rw [hmul]
  have hlow : -( |c|) ≤ c := neg_abs_le c
  linarith

/-- `γ > 0` 时 margin 关于旁路系数 `β` 单调不减：加大旁路不会削弱身份间隔。 -/
theorem bypass_margin_monotone (γ c : ℝ) (hγ : 0 < γ) :
    Monotone (fun β : ℝ => β * γ + c) := by
  intro a b hab
  have h : a * γ ≤ b * γ := mul_le_mul_of_nonneg_right hab (le_of_lt hγ)
  linarith

/-! ### P6/P7：代价 -/

/-- 代价等式：`‖y‖² = ‖x‖² + 2β⟨x,h⟩ + β²‖h‖²`。 -/
theorem bypass_energy (x h : E) (β : ℝ) :
    ‖x + β • h‖ ^ 2 = ‖x‖ ^ 2 + 2 * β * inner ℝ x h + β ^ 2 * ‖h‖ ^ 2 := by
  rw [norm_add_sq_real, inner_smul_right, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  ring

/-- 代价上界（Cauchy–Schwarz）：能量的增加不超过 `2|β|‖x‖‖h‖ + β²‖h‖²`。 -/
theorem bypass_energy_le (x h : E) (β : ℝ) :
    ‖x + β • h‖ ^ 2 ≤ ‖x‖ ^ 2 + 2 * |β| * ‖x‖ * ‖h‖ + β ^ 2 * ‖h‖ ^ 2 := by
  rw [bypass_energy]
  have h1 : β * inner ℝ x h ≤ |β * inner ℝ x h| := le_abs_self _
  have h2 : |β * inner ℝ x h| = |β| * |inner ℝ x h| := abs_mul _ _
  have h3 : |inner ℝ x h| ≤ ‖x‖ * ‖h‖ := abs_real_inner_le_norm x h
  have h4 : |β| * |inner ℝ x h| ≤ |β| * (‖x‖ * ‖h‖) :=
    mul_le_mul_of_nonneg_left h3 (abs_nonneg β)
  have h5 : β * inner ℝ x h ≤ |β| * (‖x‖ * ‖h‖) := by
    rw [h2] at h1
    linarith
  nlinarith [h5]

/-! ### P8：零初始化严格等价 -/

/-- `β = 0` 时旁路输出与旧 reader 输出逐位相等。 -/
theorem bypass_zero (x h : E) : x + (0 : ℝ) • h = x := by
  simp

end ReaderBypass
