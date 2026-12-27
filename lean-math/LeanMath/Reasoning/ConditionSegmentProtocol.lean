import Mathlib.Analysis.Complex.Trigonometric

/-!
# 编码器条件段与 Z token 槽协议（DEV §4.1.19）的有限边界

对应 `math/dev.md` §4.1.19。把渲染后的 chat 序列抽象为带 kind 的 token 槽列表，
kind ∈ {control, condition, content, other}：
- `condition`：语义 prompt / format instruction / tool schema 等条件段，进入 Z 的
  token 级槽位，供 decoder 读取，但不是 CE 目标；
- `content`：assistant 响应目标 token，是响应掩码 CE 的唯一目标；
- `control`：固定模板控制符（chat role / 分隔符），不进入语义/条件槽位。

本文件证明：
- T1：在任意位置插入/删除 control 槽不改变 condition+content 语义槽序列（模板不变性）。
- T2：条件保持的 query 掩码只改写非 condition 槽，condition 子序列逐位不变。
- T3：响应掩码 CE 对零权重（非 content）槽的取值不敏感；全 content 时退化为普通均值。
- T4：按预算截断 content 尾部时，非 content 槽序列逐位不变（条件永不被截断），
  且保留的 content 子序列是原 content 子序列的前缀。
- T5：condition 掩码与 content 掩码逐位互斥。
- T6：任何只读 Z 的 decoder 在同 Z 下输出相同；输出不同蕴含 Z 不同（无旁路契约）。
- T7：条件槽取值不同时，条件保持掩码后的输入仍不同（有限 witness）。

边界：这些命题只刻画前向数据协议与掩码代数，不证明条件敏感度会被训练出来、
不证明格式泛化、收敛或语义收益；收益仍需预注册实验验证。
-/

namespace ConditionSegmentProtocol

/-- token 槽的抽象类别。 -/
inductive SlotKind
  | control
  | condition
  | content
  | other
  deriving DecidableEq, Repr

/-- 一个 token 槽：(类别, 标量值)。 -/
structure Slot where
  kind : SlotKind
  value : ℝ

def isCondition : Slot → Bool
  | ⟨SlotKind.condition, _⟩ => true
  | _ => false

def isContent : Slot → Bool
  | ⟨SlotKind.content, _⟩ => true
  | _ => false

def isSemantic : Slot → Bool
  | ⟨SlotKind.condition, _⟩ => true
  | ⟨SlotKind.content, _⟩ => true
  | _ => false

def isNonContent : Slot → Bool
  | ⟨SlotKind.content, _⟩ => false
  | _ => true

/-- condition + content 槽的子序列（语义/条件 Z 槽）。 -/
def semanticSlots (xs : List Slot) : List Slot := xs.filter isSemantic

/-- 固定模板控制槽序列。 -/
def controlSlots (n : Nat) (v : ℝ) : List Slot :=
  List.replicate n ⟨SlotKind.control, v⟩

theorem T1_control_filter (n : Nat) (v : ℝ) :
    (controlSlots n v).filter isSemantic = [] := by
  simp [controlSlots, isSemantic]

/-- T1：任意位置插入 control 槽不改变语义/条件槽序列。 -/
theorem T1_template_invariant (xs ys : List Slot) (n : Nat) (v : ℝ) :
    semanticSlots (xs ++ controlSlots n v ++ ys) = semanticSlots (xs ++ ys) := by
  simp [semanticSlots, List.filter_append, T1_control_filter]

/-- 条件保持掩码：condition 槽保持原值，其余槽改写（如替换为 mask token 的代理值）。 -/
def maskContent (s : Slot) : Slot :=
  match isCondition s with
  | true => s
  | false => ⟨s.kind, 0⟩

theorem T2_condition_slot_fixed (s : Slot) (h : isCondition s = true) :
    maskContent s = s := by
  simp [maskContent, h]

/-- T2：条件保持掩码后，condition 子序列逐位不变。 -/
theorem T2_condition_subseq_preserved (xs : List Slot) :
    (xs.map maskContent).filter isCondition = xs.filter isCondition := by
  induction xs with
  | nil => simp
  | cons s rest ih =>
      rcases s with ⟨k, v⟩
      cases k <;> simp [maskContent, isCondition, List.filter_cons, ih]

/-- 响应掩码 CE 的抽象：(权重, CE 值) 对的加权均值，空权重时旁路为 0 分母下限 1。 -/
noncomputable def maskedCE (pairs : List (ℝ × ℝ)) : ℝ :=
  (pairs.map (fun p => p.1 * p.2)).sum /
    max ((pairs.map (fun p => p.1)).sum) 1

/-- T3a：零权重槽（condition/control）的 CE 取值不改变响应掩码 CE。 -/
theorem T3_zero_weight_slot_invariant (ps₁ ps₂ : List (ℝ × ℝ)) (v c : ℝ) :
    maskedCE (ps₁ ++ ((0 : ℝ), v) :: ps₂) =
      maskedCE (ps₁ ++ ((0 : ℝ), c) :: ps₂) := by
  simp [maskedCE]

/-- T3b：全 content 权重为 1 时，响应掩码 CE 退化为普通均值口径。 -/
theorem T3_all_content_reduction (ces : List ℝ) :
    maskedCE (ces.map (fun c => ((1 : ℝ), c))) =
      ces.sum / max (ces.length : ℝ) 1 := by
  simp [maskedCE, List.map_map, Function.comp_def]

/-- 按预算截断 content 尾部：非 content 槽全部保留，content 槽最多保留前 budget 个。 -/
def truncateAux : Nat → List Slot → List Slot
  | _, [] => []
  | 0, s :: rest =>
      match isContent s with
      | true => truncateAux 0 rest
      | false => s :: truncateAux 0 rest
  | k + 1, s :: rest =>
      match isContent s with
      | true => s :: truncateAux k rest
      | false => s :: truncateAux (k + 1) rest

def truncateContent (budget : Nat) (xs : List Slot) : List Slot :=
  truncateAux budget xs

/-- T4a：截断后非 content 槽（condition/control/other）序列逐位不变。 -/
theorem T4_truncate_noncontent_preserved (k : Nat) (xs : List Slot) :
    (truncateAux k xs).filter isNonContent = xs.filter isNonContent := by
  induction xs generalizing k with
  | nil => simp [truncateAux]
  | cons s rest ih =>
      rcases s with ⟨kind, v⟩
      cases kind <;> cases k <;> simp [truncateAux, isContent, isNonContent, List.filter_cons, ih]

/-- T4b：截断后保留的 content 子序列是原 content 子序列的前缀（take budget）。 -/
theorem T4_truncate_content_prefix (k : Nat) (xs : List Slot) :
    (truncateAux k xs).filter isContent = (xs.filter isContent).take k := by
  induction xs generalizing k with
  | nil => simp [truncateAux]
  | cons s rest ih =>
      rcases s with ⟨kind, v⟩
      cases kind <;> cases k <;> simp [truncateAux, isContent, List.filter_cons, ih]

def contentMask (xs : List Slot) : List Bool := xs.map isContent

def conditionMask (xs : List Slot) : List Bool := xs.map isCondition

theorem T5_and_false (s : Slot) :
    (isCondition s && isContent s) = false := by
  rcases s with ⟨kind, v⟩
  cases kind <;> rfl

theorem T5_map_and_false (xs : List Slot) :
    xs.map (fun s => isCondition s && isContent s) =
      List.replicate xs.length false := by
  induction xs with
  | nil => simp
  | cons s rest ih =>
      rw [List.map_cons, T5_and_false, ih, List.length_cons, List.replicate_succ]

theorem T5_zip_eq_map (xs : List Slot) :
    (conditionMask xs).zipWith (fun a b => a && b) (contentMask xs) =
      xs.map (fun s => isCondition s && isContent s) := by
  induction xs with
  | nil => simp [conditionMask, contentMask]
  | cons s rest ih =>
      simp [conditionMask, contentMask]

/-- T5：condition 掩码与 content 掩码逐位互斥（不存在同时为 condition 和 content 的槽）。 -/
theorem T5_masks_disjoint (xs : List Slot) :
    (conditionMask xs).zipWith (fun a b => a && b) (contentMask xs) =
      List.replicate xs.length false := by
  rw [T5_zip_eq_map, T5_map_and_false]

/-- T6a：只读 Z 的 decoder 在同 Z 下输出相同。 -/
theorem T6_same_z_same_output {α β : Type} (g : α → β) {z₁ z₂ : α}
    (h : z₁ = z₂) : g z₁ = g z₂ := by
  rw [h]

/-- T6b：decoder 输出不同 ⇒ 输入 Z 不同（无 encoder 旁路的必要条件）。 -/
theorem T6_output_diff_implies_z_diff {α β : Type} (g : α → β) {z₁ z₂ : α}
    (h : g z₁ ≠ g z₂) : z₁ ≠ z₂ :=
  fun hz => h (T6_same_z_same_output g hz)

/-- T7：条件槽取值不同时，条件保持掩码后的输入序列仍不同。 -/
theorem T7_condition_swap_changes_masked_input (c₁ c₂ : ℝ) (h : c₁ ≠ c₂) :
    ([⟨SlotKind.condition, c₁⟩].map maskContent) ≠
      ([⟨SlotKind.condition, c₂⟩].map maskContent) := by
  intro heq
  have hv := congrArg (fun l => l.map Slot.value) heq
  simp [maskContent, isCondition] at hv
  exact h hv

end ConditionSegmentProtocol
