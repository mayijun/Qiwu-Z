import Mathlib.Analysis.Complex.Trigonometric

/-!
# Content-masked 文本目标（DEV §4.1.16）的有限边界

对应 `math/dev.md` §4.1.16。把 token 抽象为 `(is_content, value)`；控制 token 的
`is_content = false`。本文件证明：
- T1：content 掩码下的均值/CE 分母只由 content token 决定，追加任意 control token
  不改变 mean/CE 的统计口径；全 content 时退化为旧口径。
- T2：masked attention 只对 content token 归一化，追加 control token 不改变输出。
- T3：masked second moment / 协方差类统计只依赖 content token，control token 不进谱统计。
- T4：caption-only 教师输入的 gather 只取 content token，追加 control 不改变教师目标。

边界：这些命题只保证“模板控制 token 不稀释/污染语义损失与目标几何”，并不证明
source usage 或泛化收益；收益仍需预注册实验验证。空 content 集合时必须由调用方旁路
或回退到 valid mask，避免 0/0。
-/

namespace ContentMasked

/-- 一个 token 的抽象：(是否语义内容, 标量值)。 -/
abbrev MaskedToken := Bool × ℝ

/-- 只保留 content token 的值，control token 被丢弃。 -/
def contentValues (xs : List MaskedToken) : List ℝ :=
  xs.filterMap (fun p => if p.1 then some p.2 else none)

/-- 全部 token 视为 content（旧协议无 chat 模板控制 token 的退化情形）。 -/
def allContent (xs : List ℝ) : List MaskedToken :=
  xs.map (fun x => (true, x))

/-- content-masked 均值：分母只计 content token。 -/
noncomputable def maskedMean (xs : List MaskedToken) : ℝ :=
  (contentValues xs).sum / ((contentValues xs).length : ℝ)

/-- 对 content token 做任意聚合的 readout（如 masked CE 总损失、softmax 加权读出）。 -/
def contentReadout (f : List ℝ → ℝ) (xs : List MaskedToken) : ℝ :=
  f (contentValues xs)

/-- T1a：追加 control token 不改变 contentValues。 -/
theorem T1_append_control_contentValues (xs : List MaskedToken) (c : ℝ) :
    contentValues (xs ++ [(false, c)]) = contentValues xs := by
  simp [contentValues]

/-- T1b：全 content 时 contentValues 严格退化为原序列。 -/
theorem T1_allContent_values (xs : List ℝ) :
    contentValues (allContent xs) = xs := by
  simp [contentValues, allContent]

/-- T1c：对任意 content-only 聚合，追加 control token 都不改变结果。 -/
theorem T1_contentReadout_invariant (f : List ℝ → ℝ) (xs : List MaskedToken) (c : ℝ) :
    contentReadout f (xs ++ [(false, c)]) = contentReadout f xs := by
  simp [contentReadout, contentValues]

/-- T1d：maskedMean 是 content-only 聚合的特例，因此对 control token 不变。 -/
theorem T1_maskedMean_invariant (xs : List MaskedToken) (c : ℝ) :
    maskedMean (xs ++ [(false, c)]) = maskedMean xs := by
  unfold maskedMean
  rw [T1_append_control_contentValues]

/-- masked attention 的加权读出：logits 只在 content token 上归一化。 -/
noncomputable def maskedAttentionReadout (score : ℝ → ℝ) (xs : List MaskedToken) : ℝ :=
  let vals := contentValues xs
  let ws := vals.map score
  let denom := ws.sum
  if denom = 0 then 0 else ((List.zipWith (fun w x => w * x) ws vals).sum) / denom

/-- T2：追加 control token 不改变 masked attention 的归一化加权输出。 -/
theorem T2_maskedAttention_invariant (score : ℝ → ℝ) (xs : List MaskedToken) (c : ℝ) :
    maskedAttentionReadout score (xs ++ [(false, c)]) =
      maskedAttentionReadout score xs := by
  unfold maskedAttentionReadout
  rw [T1_append_control_contentValues]

/-- masked second moment：只累加 content token 的平方。 -/
def maskedSecondMoment (xs : List MaskedToken) : ℝ :=
  ((contentValues xs).map (fun x => x * x)).sum

/-- T3a：control token 不进入 masked second moment。 -/
theorem T3_maskedSecondMoment_invariant (xs : List MaskedToken) (c : ℝ) :
    maskedSecondMoment (xs ++ [(false, c)]) = maskedSecondMoment xs := by
  unfold maskedSecondMoment
  rw [T1_append_control_contentValues]

/-- 任意依赖 masked moments 的谱统计（如 gauss 谱势）通过 contentValues 只读取 content。 -/
def maskedSpectralStat (spec : List ℝ → ℝ) (xs : List MaskedToken) : ℝ :=
  spec (contentValues xs)

/-- T3b：control token 不进入谱统计。 -/
theorem T3_maskedSpectralStat_invariant (spec : List ℝ → ℝ) (xs : List MaskedToken) (c : ℝ) :
    maskedSpectralStat spec (xs ++ [(false, c)]) = maskedSpectralStat spec xs := by
  unfold maskedSpectralStat
  rw [T1_append_control_contentValues]

/-- caption-only 教师输入：只 gather content token 后 pad。 -/
def gatherCaption (xs : List MaskedToken) : List ℝ :=
  contentValues xs

/-- T4：追加 control token 不改变 caption-only 教师输入。 -/
theorem T4_teacherGather_invariant (xs : List MaskedToken) (c : ℝ) :
    gatherCaption (xs ++ [(false, c)]) = gatherCaption xs := by
  simp [gatherCaption, contentValues]

end ContentMasked
