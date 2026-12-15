import Mathlib

/-!
# 冻结文本连接器的低秩旁路适配（TCA，DEV §2.2.142）

§8.10 的分层读数把文本分支的 ceiling 定位到冻结的随机连接器 `P`：文本塔原始
hidden 对教师共享坐标的 cos/top1 是 `.923/.488`，经过 `P`（1024→4096→1024
GELU MLP，`freeze_frontend_txt=1` 一并冻结）后掉到 `.578/.107`。候选机制是给
每个 token 加一条低秩线性旁路：

  h' = P h + B (A h),   A : r×d, B : D×r, B 初始化为 0。

本文件形式化四个核心事实：

1. `zero_init_identity`：B = 0 时 `h' = P h` 逐点成立。⇒ 适配器零初始化不改变
   现有模型行为，训练从原模型精确出发。
2. `bypass_rank_le`：`B A` 的秩 ≤ r。⇒ 旁路只增加 r 个线性方向。
3. `bypass_mem_range`：旁路的线性贡献落在 `B` 的列空间（维数 ≤ r）内。
4. `exists_low_rank_recovery`：若共享分量落在 k 维子空间 `range E`（`EᵀE = I`），
   则存在秩 ≤ k 的线性旁路 `M` 精确恢复该子空间的坐标：`M (E c) = c`。
   ⇒ 教师共享目标秩为 k 时，r ≥ k 的旁路有足够容量把全部 k 个共享方向直接接到
   池化读出，绕过冻结的非线性 `P`。

边界：只做有限维实矩阵代数。`exists_low_rank_recovery` 是**容量/存在性**命题，
不证明优化器能找到该 `M`、不证明 held-out 可读性提升、不证明下游任务收益；也不
形式化「P 是随机初始化的」这一经验事实。适配器不创造新信息（`h'` 仍是 `h` 的
确定性函数，数据加工不等式），它只改变线性可读的几何。
-/

namespace TextConnectorAdapter

open Matrix

variable {d D r k : ℕ}

/-- T1：`B = 0` 时低秩旁路逐点消失，适配后与冻结连接器 `P` 完全一致。 -/
theorem zero_init_identity (P : (Fin d → ℝ) → (Fin D → ℝ))
    (A : Matrix (Fin r) (Fin d) ℝ) (h : Fin d → ℝ) :
    P h + (0 : Matrix (Fin D) (Fin r) ℝ) *ᵥ (A *ᵥ h) = P h := by
  simp [Matrix.zero_mulVec]

/-- T2：旁路矩阵 `B A` 的秩不超过旁路秩 `r`。 -/
theorem bypass_rank_le (A : Matrix (Fin r) (Fin d) ℝ)
    (B : Matrix (Fin D) (Fin r) ℝ) : (B * A).rank ≤ r := by
  calc (B * A).rank ≤ B.rank := Matrix.rank_mul_le_left _ _
    _ ≤ r := Matrix.rank_le_width B

/-- T3：旁路的线性贡献落在 `B` 的列空间（维数 ≤ r）内。 -/
theorem bypass_mem_range (A : Matrix (Fin r) (Fin d) ℝ)
    (B : Matrix (Fin D) (Fin r) ℝ) (h : Fin d → ℝ) :
    ∃ y : Fin r → ℝ, (B * A) *ᵥ h = B *ᵥ y :=
  ⟨A *ᵥ h, by rw [Matrix.mulVec_mulVec]⟩

/-- T3（容量）：共享分量在 k 维子空间 `range E`（`EᵀE = I`）时，存在秩 ≤ k 的
线性旁路 `M` 精确恢复该子空间的坐标。⇒ `r ≥ k` 的适配器有足够容量把教师共享
目标的全部 k 个方向直接接到池化读出。 -/
theorem exists_low_rank_recovery (E : Matrix (Fin d) (Fin k) ℝ)
    (hE : Eᵀ * E = 1) :
    ∃ M : Matrix (Fin k) (Fin d) ℝ, M.rank ≤ k ∧
      ∀ c : Fin k → ℝ, M *ᵥ (E *ᵥ c) = c := by
  refine ⟨Eᵀ, ?_, ?_⟩
  · calc (Eᵀ).rank ≤ Fintype.card (Fin k) := Matrix.rank_le_card_height Eᵀ
      _ = k := Fintype.card_fin k
  · intro c
    rw [Matrix.mulVec_mulVec, hE, Matrix.one_mulVec]

end TextConnectorAdapter
