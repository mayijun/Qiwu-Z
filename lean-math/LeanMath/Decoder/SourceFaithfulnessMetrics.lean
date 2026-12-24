import Mathlib
import LeanMath.Encoder.OwnDonorContrast

/-! # 源忠实性评测契约（source-faithfulness/v1）的代数核心

对应 C918 报告与 `math/dev.md` §2.2.298。评测定义（详见报告）：
- 在每个 controlled span position 上，`support_log_odds = log p(allowed) - log p(contradiction)`；
- 对 source_decidable / query_context 角色分别取位置均值，并与 donor/shuffle/zero/query_only 分支做配对差；
- 对 matched red/blue swap 配对，own−swap margin 是 2×2（query × source）交互对比。

本文件形式化四条不依赖 softmax 非线性的核心恒等式/边界：

1. `supportContrast_eq_ownDonorDelta` / `supportContrast_add_prior`：
   同一 query/source 的 allowed-vs-contradiction logit gap 在 own−donor 上的双差
   等于 §2.2.129 的 `OwnDonorContrast.delta`，且对源无关的共享先验不变；
2. `ownSwapMargin_eq_pairInteraction`：两 query × 两 source 的 own−swap margin
   恰是交互对比；`ownSwapMargin_add_bias`：任意 query-only / source-only 加性偏置
   都不改变它；`ownSwapMargin_additive_eq_zero`：无交互加性模型恒为 0；
3. `ownDonor_decomp`：own−random donor 分解为「matched swap 项 + swap−donor 项」，
   所以 own−donor 大不能单独归因为 query-specific source binding；
4. `support_log_odds_common_shift`：全部 logits 同加常数时 log-odds 不变。

不覆盖：softmax/logsumexp 多 token 集合的数值计算、有限样本偏差/方差、cluster
bootstrap 覆盖率、优化可达、训练收益或语义正确性；也不证明真实模型一定满足加性 null。
-/

namespace SourceFaithfulnessMetrics

noncomputable section

open OwnDonorContrast

/-- 同一条件下 allowed 与 contradiction 的代表 logit gap。 -/
def logitGap {n : ℕ} (z : Fin n → ℝ) (w c : Fin n) : ℝ :=
  z w - z c

/-- own−donor 的支持双差（与 §2.2.129 的 `delta` 同一对象）。 -/
def supportContrast {n : ℕ} (zo zd : Fin n → ℝ) (w c : Fin n) : ℝ :=
  logitGap zo w c - logitGap zd w c

/-- S1：支持双差等于已有 `OwnDonorContrast.delta`（LSE 在双差中相消）。 -/
theorem supportContrast_eq_ownDonorDelta {n : ℕ}
    (zo zd : Fin n → ℝ) (w c : Fin n) :
    supportContrast zo zd w c = OwnDonorContrast.delta zo zd w c := by
  unfold supportContrast logitGap OwnDonorContrast.delta OwnDonorContrast.ce
  ring

/-- S2：源无关的逐 token 加性先验不改变支持双差。 -/
theorem supportContrast_add_prior {n : ℕ}
    (zo zd b : Fin n → ℝ) (w c : Fin n) :
    supportContrast (fun i => zo i + b i) (fun i => zd i + b i) w c
      = supportContrast zo zd w c := by
  unfold supportContrast logitGap
  ring

/-- 两个 query × 两个 source 的 own−swap 配对 margin（定义）。 -/
def ownSwapMargin (sAA sAB sBA sBB : ℝ) : ℝ :=
  ((sAA - sAB) + (sBB - sBA)) / 2

/-- 2×2 交互对比。 -/
def pairInteraction (sAA sAB sBA sBB : ℝ) : ℝ :=
  (sAA + sBB - sAB - sBA) / 2

/-- S3：own−swap 配对 margin 恰为交互对比。 -/
theorem ownSwapMargin_eq_pairInteraction (sAA sAB sBA sBB : ℝ) :
    ownSwapMargin sAA sAB sBA sBB = pairInteraction sAA sAB sBA sBB := by
  unfold ownSwapMargin pairInteraction
  ring

/-- S4：任意 query-only 偏置 `u` 与 source-only 偏置 `v` 都不改变 own−swap margin。 -/
theorem ownSwapMargin_add_bias
    (sAA sAB sBA sBB uA uB vA vB : ℝ) :
    ownSwapMargin (sAA + uA + vA) (sAB + uA + vB)
      (sBA + uB + vA) (sBB + uB + vB)
      = ownSwapMargin sAA sAB sBA sBB := by
  unfold ownSwapMargin
  ring

/-- S5：加性模型（无 query×source 交互）下 own−swap margin 恒为 0。 -/
theorem ownSwapMargin_additive_eq_zero (αA αB βA βB : ℝ) :
    ownSwapMargin (αA + βA) (αA + βB) (αB + βA) (αB + βB) = 0 := by
  unfold ownSwapMargin
  ring

/-- 单 query 的 own−random donor 差。 -/
def ownDonorMargin (sOwn sDonor : ℝ) : ℝ :=
  sOwn - sDonor

/-- S6：own−random donor 分解为 matched-swap 项 + swap−donor 项。 -/
theorem ownDonor_decomp (sOwn sSwap sDonor : ℝ) :
    ownDonorMargin sOwn sDonor
      = ownDonorMargin sOwn sSwap + ownDonorMargin sSwap sDonor := by
  unfold ownDonorMargin
  ring

/-- S7：allowed-vs-contradiction log-odds 对全部 logits 的共同加性平移不变。 -/
theorem support_log_odds_common_shift (zA zC c : ℝ) :
    (zA + c) - (zC + c) = zA - zC := by
  ring

end

end SourceFaithfulnessMetrics
