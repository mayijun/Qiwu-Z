import Mathlib

/-! # 共享槽对齐的常数解边界

对应 `math/dev.md` §2.2.52。C249 显示当前内容表示几乎没有跨模态共享身份；
共享槽读出让图像/文本使用同一组 K 个可训练 query，对各自 token 做 masked
attention，得到 `[B,K,d]` 槽，再用槽级 InfoNCE（FIFO 负例）对齐。本文件只
验证两条与常数解有关的事实：

1. 常数槽的 InfoNCE：N 个等 logit 的 softmax 每项为 1/N，损失为 `log N`，
   不是零损失解；N≥2 时为正。
2. 方差下限在常数槽（方差 0）处为正：`(1-0)^2=1`。

不验证：softmax attention 的实现、槽级对齐的可达性、共享 query 是否真的
创造共享信息、K 的容量、优化收敛、raw Z 对齐或语义/decoder 收益。这些都在
§2.2.52 的边界中明确排除。
-/

namespace SharedSlotAlignment

/-- 常数槽的 InfoNCE：N 个等 logit 的 softmax 每项为 `1/N`，损失为 `log N`。 -/
theorem constant_infonce_eq_log (N : ℕ) :
    -Real.log ((N : ℝ)⁻¹) = Real.log (N : ℝ) := by
  rw [Real.log_inv]
  ring

/-- N≥2 时常数槽的 InfoNCE 损失为正，即常数槽不是零损失解。 -/
theorem constant_infonce_pos (N : ℕ) (hN : 2 ≤ N) :
    0 < -Real.log ((N : ℝ)⁻¹) := by
  rw [constant_infonce_eq_log N]
  exact Real.log_pos (by exact_mod_cast hN)

/-- 方差下限在常数槽（方差 0）处为正：`(1-0)^2=1`。 -/
theorem variance_hinge_constant :
    max 0 ((1 : ℝ) - 0) ^ 2 = 1 := by
  norm_num

/-- 若队列均值恰好等于常数槽，中心化后槽为零；零向量的余弦/InfoNCE 不能
被当作“已对齐”的证据。这里只验证逐坐标减同一常数得零。 -/
theorem center_constant_zero {ι : Type*} [Fintype ι] [Nonempty ι] (c : ℝ) :
    (fun _ : ι => c - c) = fun _ => (0 : ℝ) := by
  funext i
  simp

end SharedSlotAlignment
