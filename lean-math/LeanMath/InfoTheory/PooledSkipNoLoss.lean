import Mathlib

/-!
# 池化全宽 skip 的 no-loss 界（DEV §2.2.176）

动机（C565 实测）：池化码 `z ∈ ℝ^256` 的跨模态锚定读出只有 .444–.507，而冻结前端池化
`f ∈ ℝ^1024` 是 .5996，且**同一 init 训练 100 步后 z 的读数不动**。`z` 在"线性压缩冻结
前端"这一函数类里已到随机投影水平（随机 256 投影 .502），所以缺口是压缩本身，不是训练。

本文件只把两件**结构性事实**写成命题，避免过度声明：

1. `readout_family_contains_frontend`：拼接码 `(z, f)` 的线性读出类**包含**前端单独读出类
   ⇒ 换成 `[z; f]` 不会让任何"前端可读"的量变得不可读（no-loss）；
2. `frontend_block_injective`：`f ↦ (0, f)` 是单射 ⇒ 拼接不丢前端的任何方向。

**边界**：两条都是同义反复级的事实，**不**说明拼接能创造新信息、**不**提高任何上界、
**不**证明训练收益或检索提升；它只排除"换成 `[z;f]` 会损失前端已有读数"这一种风险。
真正的收益必须由预注册实验给出（收益上界 = 回到前端水平），代价是池化码宽度
`d → d + D` 与下游 reader/decoder/记忆的宽度。
-/

namespace PooledSkipNoLoss

variable {d D m : ℕ}

/-- P1（no-loss）：任意前端线性读出 `g` 都可实现为拼接码的某个线性读出。 -/
theorem readout_family_contains_frontend
    (g : (Fin D → ℝ) →ₗ[ℝ] (Fin m → ℝ)) :
    ∃ r : ((Fin d → ℝ) × (Fin D → ℝ)) →ₗ[ℝ] (Fin m → ℝ),
      ∀ (z : Fin d → ℝ) (f : Fin D → ℝ), r (z, f) = g f :=
  ⟨g.comp (LinearMap.snd ℝ _ _), fun _ _ => rfl⟩

/-- P2（不丢方向）：`f ↦ (0, f)` 单射 ⇒ 拼接码保留前端坐标的全部信息。 -/
theorem frontend_block_injective :
    Function.Injective
      (LinearMap.inr ℝ (Fin d → ℝ) (Fin D → ℝ) :
        (Fin D → ℝ) →ₗ[ℝ] ((Fin d → ℝ) × (Fin D → ℝ))) := by
  intro a b h
  simpa using congrArg Prod.snd h

/-- P3（无新信息）：把任意拼接读出限制到 `z = 0`，得到的就是某个前端读出。 -/
theorem concat_readout_restricts_to_frontend
    (r : ((Fin d → ℝ) × (Fin D → ℝ)) →ₗ[ℝ] (Fin m → ℝ)) :
    ∃ g : (Fin D → ℝ) →ₗ[ℝ] (Fin m → ℝ), ∀ f, r (0, f) = g f :=
  ⟨r.comp (LinearMap.inr ℝ (Fin d → ℝ) (Fin D → ℝ)), fun _ => rfl⟩

end PooledSkipNoLoss
