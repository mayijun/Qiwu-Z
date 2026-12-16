import Mathlib

/-!
# §2.2.169 共享适配器定住 gauge：外部教师目标下"一个 W"迫使两模态同一帧（Lean Q1–Q2）

对应 `math/dev.md` §2.2.169，服务于 `native_pool_shared_adapter`（§2.2.29(b)）。

**问题。** 逐点蒸馏用线性适配器把 pooled \(Z\) 映到教师空间再回归教师行：
\(\min_{W_i}\sum_i\|W_i z_i-t_i\|^2\)。**每模态各一个** \(W\) 时，若 \(z_i=R_i t_i\)、\(z_t=R_t t_t\)
（两条**独立**等距），取 \(W_i=R_i^{-1},W_t=R_t^{-1}\) 就让损失为零 ⇒ 参数侧对两模态云的
相对姿态**没有任何约束**（这正是 §2.2.118 G1 的"逐模态端可吸收"）。**共用一个** \(W\) 时，
两式同时为零要求 \(W R_i=I\) 与 \(W R_t=I\) ⇒ \(R_i=R_t\)。

**结论。**
- **Q1** `left_inverse_cancels`：若 \(W\) 有左逆 \(S\)（\(SW=1\)），则 \(WR_i=WR_t\Rightarrow R_i=R_t\)。
- **Q2** `shared_adapter_zero_forces_same_frame`：把 Q1 用在 \(WR_i=I,WR_t=I\) 上，
  得到 \(R_i=R_t\) ⇒ 共同适配器把两模态的相对帧压成恒等。

**边界（本文件不证）。**
(a) 只证"**零损失**（精确解）下的唯一性"：有限样本、\(W\) 有左逆、行张成整个空间；
(b) 不证最小二乘解的唯一性（那要正定性/秩条件，属标准结论但不在此）；
(c) 不证优化可达性或收敛；
(d) 不涉非线性适配器、温度、软标签；
(e) 目标必须是**外部教师**（\(t\) 不经过 \(W\)）。若目标也经过 \(W\)（自一致性读数），
    §2.2.118 G2′ 的"可训练共用端沿 R 平坦"仍然成立，两者不矛盾。
-/

namespace LeanMath.SharedAdapterGauge

open Matrix

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- **Q1**：有左逆的线性端可以**约去**——`W * Ri = W * Rt → Ri = Rt`。 -/
theorem left_inverse_cancels (W S Ri Rt : Matrix n n ℝ) (hSW : S * W = 1)
    (h : W * Ri = W * Rt) : Ri = Rt := by
  calc Ri = 1 * Ri := by rw [one_mul]
    _ = (S * W) * Ri := by rw [hSW]
    _ = S * (W * Ri) := by rw [mul_assoc]
    _ = S * (W * Rt) := by rw [h]
    _ = (S * W) * Rt := by rw [mul_assoc]
    _ = 1 * Rt := by rw [hSW]
    _ = Rt := by rw [one_mul]

/-- **Q2**：共用一个适配器时，"两模态都被完美拟合"迫使两模态的帧相同。

`W Ri = 1`（图像侧零残差）与 `W Rt = 1`（文本侧零残差）⇒ `Ri = Rt`。 -/
theorem shared_adapter_zero_forces_same_frame (W S Ri Rt : Matrix n n ℝ)
    (hSW : S * W = 1) (hi : W * Ri = 1) (ht : W * Rt = 1) : Ri = Rt := by
  have h : W * Ri = W * Rt := by rw [hi, ht]
  exact left_inverse_cancels W S Ri Rt hSW h

end LeanMath.SharedAdapterGauge
