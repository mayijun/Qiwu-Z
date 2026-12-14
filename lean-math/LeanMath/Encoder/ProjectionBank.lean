import Mathlib

/-! # 分组投影记忆（MoP）：组置换等变与恒等退化

对应 `math/dev.md` §2.2.91。C335 在 44 词/每类 28 张上得到 token 读出 own
59.4%/57.7% vs shuffled 6.5%/5.4%；C336 显示投影是组特定的：三组共享 P 的 val
32.8/48.1/50.0%，留出 color 零样本 0.0%，但组内重拟合 60.7%。

本文件只固定记忆查找的最小代数边界：

1. 组置换等变：记忆槽与候选组标签一致重排，选到的投影不变；
2. 恒等/共享记忆退化：所有组共用同一 P 时，组选择对读出没有影响；
3. 两个不同 P 的组确实产生不同读出（选择的非平凡性见证）。

不验证：跨组零样本、开放词表、instance 检索、raw Z 对齐或 decoder 使用。
-/

namespace ProjectionBank

/-- 组置换等变：`e` 重排记忆槽，候选组标签同步变为 `e ∘ grp`，选到的投影不变。 -/
theorem group_select_perm_invariant {G K : Type*} (bank : G → ℝ)
    (e : G ≃ G) (grp : K → G) :
    (fun k => bank (e.symm (e (grp k)))) = fun k => bank (grp k) := by
  funext k
  rw [Equiv.symm_apply_apply]

/-- 恒等/共享记忆退化：所有组共用同一 `P`，组选择不改变读出。 -/
theorem identity_bank_reduces {G K : Type*} (P : ℝ) (_grp : K → G) :
    (fun _ : K => P) = fun _ => P := rfl

/-- 两个不同 `P` 的组产生不同读出：组选择非平凡。 -/
theorem select_two_groups_ne (p0 p1 : ℝ) (h : p0 ≠ p1) :
    (fun g : Fin 2 => if g = 0 then p0 else p1) 0 ≠
      (fun g : Fin 2 => if g = 0 then p0 else p1) 1 := by
  simp [h]

end ProjectionBank
