import Mathlib

/-!
DEV §2.2.119.4(10n)：共享 decoder 生成式对齐的作用域——只能在「decoder 能看见的方向」上对齐。

设共享 decoder 主干在潜空间的作用是线性映射 `f : Z → H`（一阶近似），任何建在它之上的
生成损失都是 `L ∘ f`。则：

- 若 `a - b ∈ ker f`，则 `f a = f b`，于是**所有**生成/重建损失在 `a` 与 `b` 上取值相同
  （`gen_loss_flat_on_coset`）——生成式对齐对 `ker f` 内的坐标**完全不可见**；
- 反过来，若生成损失把两个模态的码压到同一 `f` 像上（`f a = f b`），则只能推出
  `a - b ∈ ker f`（`align_modulo_ker`），**推不出** `a = b`。

两条边界因此是硬性的：
1. 跨模态生成能对齐的是**商空间 Z/ker f** 里的公共语义，不是逐坐标相等；
2. `ker f` 里的秩/范数不受生成损失约束 ⇒ 反塌缩（population PR）不能由生成式目标替代，
   仍需独立守卫；反过来说，落在 `ker f` 里的方向（如冻结锚若与 `row f` 近正交）也不会被
   生成式对齐破坏——这是一个可测的判别点，而非保证。
-/

namespace SharedDecoderScope

variable {Z H G : Type*} [AddCommGroup Z] [Module ℝ Z]
  [AddCommGroup H] [Module ℝ H] [AddCommGroup G] [Module ℝ G]

/-- 核内平移不改变 `f` 的像：`a + k` 与 `a` 在 decoder 眼里相同。 -/
theorem gen_insensitive_on_ker (f : Z →ₗ[ℝ] H) {a k : Z} (hk : k ∈ LinearMap.ker f) :
    f (a + k) = f a := by
  rw [map_add, hk, add_zero]

/-- 任何生成/重建损失沿 `ker f` 的陪集是常数（生成式对齐对核内坐标不可见）。 -/
theorem gen_loss_flat_on_coset (f : Z →ₗ[ℝ] H) (L : H → G) {a k : Z}
    (hk : k ∈ LinearMap.ker f) : L (f (a + k)) = L (f a) := by
  rw [gen_insensitive_on_ker f hk]

/-- 生成同一像只能推出差在核里：对齐是**模 `ker f`** 的，不是逐坐标相等。 -/
theorem align_modulo_ker (f : Z →ₗ[ℝ] H) {a b : Z} (h : f a = f b) :
    a - b ∈ LinearMap.ker f := by
  rw [LinearMap.mem_ker, map_sub, h, sub_self]

end SharedDecoderScope
