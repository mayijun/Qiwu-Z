import Mathlib
import LeanMath.Reasoning.GroundedRegionAttention

/-!
# Decoder Grounded Region Readout（DGRA，DEV §2.2.347）

A836 在 E099 B ckpt（GRA reader 区域注意力监督后）上显示：reader 注意力已不再宽池化
（`all_tgt_own_eff .748 vs base .877`），residual supply 很大，但 decoder 最终 SCA 仍
近均匀/略更宽（`sd_own_eff_count_ratio .9268 vs .8987`），输出被稀释。DGRA 在同一 GPT-P
`region_meta` 上监督 **standard cross-text 路径 decoder `SourceCrossAttention` 对原始图像
patch 的区域质量**：

  P_p = Σ_{j∈R_p} a_{p,j},  ℓ_p = -log P_p,
  L_total = L_base + λ_dec · mean_p ℓ_p ,

其中 `R_p` 来自训练期 grounded 区域标签；推理期不使用标签、不新增参数/键、无 batch 统计、
B=1 可估、连续可微（无离散选择/量化瓶颈）。λ_dec=0 时不挂 hook。

本文件只证明有限代数/支持集性质：
1. `DGRA-1`：convexPool 区域支持恒等式：若权重在 R 外全为 0，则池化只依赖 R 上的值；
   两个在 R 上相同的 value 表产生完全相同的 decoder message（对 R 外 source 变化不变）；
2. `DGRA-2`：区域支持 + 组合：reader 每个 source token 的值若是区域 R 上的凸组合，
   decoder 再对 source 做任意凸池化，最终 message 仍是区域 R 上同一组 image value 的
   凸组合（封闭性/链式区域支持）；
3. `DGRA-3`：总损失零权重 no-op、非负项非负、单 target 聚合守卫（复用 GRA 定理）。

不证明：真实训练收益、D011/区域级端点通过、梯度动力学/收敛、bf16/SDPA 数值、跨 seed
泛化、四能力不退化或默认化；这些由 CPU 回归与冻结预注册 screen 检验。
-/

namespace DecoderRegionReadout

open Finset BigOperators

/-- DGRA-1a：若权重在区域 R 外为 0，则 convexPool 等于 R 内加权和。 -/
theorem convexPool_region_support {ι : Type*} [Fintype ι] [DecidableEq ι]
    {d : ℕ} (R : Finset ι) (w : ι → ℝ)
    (hw_out : ∀ j, j ∉ R → w j = 0) (v : ι → Fin d → ℝ) :
    InstanceContentBinding.convexPool w v
      = fun k => ∑ j ∈ R, w j * v j k := by
  funext k
  unfold InstanceContentBinding.convexPool
  symm
  apply Finset.sum_subset (Finset.subset_univ R)
  intro j _ hjR
  rw [hw_out j hjR, zero_mul]

/-- DGRA-1b：若权重 supported on R，则 R 外 value 任意变化都不改变 decoder message。 -/
theorem convexPool_support_invariance {ι : Type*} [Fintype ι] [DecidableEq ι]
    {d : ℕ} (R : Finset ι) (w : ι → ℝ)
    (hw_out : ∀ j, j ∉ R → w j = 0)
    (v v' : ι → Fin d → ℝ) (hagree : ∀ j ∈ R, v j = v' j) :
    InstanceContentBinding.convexPool w v
      = InstanceContentBinding.convexPool w v' := by
  rw [convexPool_region_support R w hw_out v,
      convexPool_region_support R w hw_out v']
  funext k
  apply Finset.sum_congr rfl
  intro j hj
  rw [congrFun (hagree j hj) k]

/-- DGRA-1c：两套 supported-on-R 权重若有相同区域质量（此处直接相等）则 message 相同；
    等价形式：任何 R 外 token 的有效值都不会进入最终读出。 -/
theorem convexPool_support_same_if_region_values_same
    {ι : Type*} [Fintype ι] [DecidableEq ι] {d : ℕ}
    (R : Finset ι) (w : ι → ℝ) (hw_out : ∀ j, j ∉ R → w j = 0)
    (v v' : ι → Fin d → ℝ)
    (hagree : ∀ j ∈ R, v j = v' j) :
    InstanceContentBinding.convexPool w v
      = InstanceContentBinding.convexPool w v' :=
  convexPool_support_invariance R w hw_out v v' hagree

/-- DGRA-2a：凸池化的结合律（先 per-source reader 池化，再 decoder 池化）。 -/
theorem convexPool_compose {S R : Type*} [Fintype S] [Fintype R] {d : ℕ}
    (w : S → ℝ) (α : S → R → ℝ)
    (x : R → Fin d → ℝ) :
    InstanceContentBinding.convexPool w
        (fun j => InstanceContentBinding.convexPool (α j) x)
      = InstanceContentBinding.convexPool
          (fun i => ∑ j, w j * α j i) x := by
  funext k
  unfold InstanceContentBinding.convexPool
  calc
    (∑ j, w j * ∑ i, α j i * x i k)
        = ∑ j, ∑ i, w j * (α j i * x i k) := by
          apply Finset.sum_congr rfl
          intro j _
          rw [Finset.mul_sum]
    _ = ∑ j, ∑ i, (w j * α j i) * x i k := by
          apply Finset.sum_congr rfl
          intro j _
          apply Finset.sum_congr rfl
          intro i _
          ring
    _ = ∑ i, ∑ j, (w j * α j i) * x i k := Finset.sum_comm
    _ = ∑ i, (∑ j, w j * α j i) * x i k := by
          apply Finset.sum_congr rfl
          intro i _
          rw [Finset.sum_mul]

/-- DGRA-2b：链式区域支持：若每个 source token 的 reader 值都只在区域 R 上取
    凸组合（R 外 α=0），则再经任意 decoder source 凸池化后，最终 message 仍只依赖
    R 上的 image value（且等于 R 上组合权重的加权和）。 -/
theorem convexPool_compose_region_support
    {S ι : Type*} [Fintype S] [Fintype ι] [DecidableEq ι] {d : ℕ}
    (R : Finset ι) (w : S → ℝ) (α : S → ι → ℝ)
    (hα_out : ∀ j i, i ∉ R → α j i = 0)
    (x : ι → Fin d → ℝ) :
    InstanceContentBinding.convexPool w
        (fun j => InstanceContentBinding.convexPool (α j) x)
      = fun k => ∑ i ∈ R, (∑ j, w j * α j i) * x i k := by
  rw [convexPool_compose]
  apply convexPool_region_support
  intro i hi
  apply Finset.sum_eq_zero
  intro j _
  rw [hα_out j i hi, mul_zero]

/-- DGRA-3a：DGRA 项非负（λ≥0 且 region loss≥0）。 -/
theorem dgra_term_nonneg (lam lreg : ℝ) (hl : 0 ≤ lam) (hlr : 0 ≤ lreg) :
    0 ≤ lam * lreg := mul_nonneg hl hlr

/-- DGRA-3b：λ_dec=0 时逐位恢复旧总损失（无 hook/无额外项）。 -/
def dgraTotal (Lbase lam lreg : ℝ) : ℝ := Lbase + lam * lreg

theorem dgra_lambda_zero (Lbase lreg : ℝ) :
    dgraTotal Lbase 0 lreg = Lbase := by
  simp [dgraTotal]

/-- DGRA-3c：单 target 守卫（复用 GRA 的 meanOverTargets 行为）。 -/
theorem dgra_meanOverTargets_fin_one
    (l : Fin 1 → ℝ) :
    GroundedRegionAttention.meanOverTargets l = l 0 :=
  GroundedRegionAttention.meanOverTargets_fin_one l

end DecoderRegionReadout
