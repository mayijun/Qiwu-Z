"""§2.2.155 流式最小二乘 pooled 帧：配对二阶矩记忆 + 闭式读出。

为什么是"记忆 + 闭式读出"而不是"可训练权重"：§2.2.155 P1 给出每步坐标位移上界 η=lr，
100 步只能把 W 移到 ‖W−I‖_∞ ≤ 0.02，而离线插值显示帧要起作用需要 RMS(ΔW) ≳ 0.05
（a≤0.3 时 top1 仍是 chance）。因此把帧交给优化器在短程内不可达；改为把**配对二阶矩**
当记忆累加，再解一次 d×d 岭回归得到帧：

    Σ_yy ← ρΣ_yy + (1−ρ) y yᵀ,  Σ_xy ← ρΣ_xy + (1−ρ) x yᵀ,
    W = Σ_xy (Σ_yy + λ·tr(Σ_yy)/d · I)^{-1}.

性质（math/dev.md §2.2.155）：
- P3：W 的残差风险不高于恒等帧（Lean `ridge_residual_le_identity`），λ 提供收缩；
- P4：二阶矩逐样本可累加 ⇒ B=1 精确、不依赖 batch 统计；显存 O(d²)，refresh O(d³)；
- 帧是 **buffer 而非参数**：不产生梯度、不进优化器、不改变主干训练动力学。

边界：只读标定，不改变 raw Z 的几何；未中心化二阶矩会被均值/高方差方向主导；
ρ<1 的 EMA 对漂移分布有偏（偏置未证）；行数不足 `min_rows` 时保持恒等帧。
"""

from __future__ import annotations

import torch
from torch import nn


class StreamingPooledFrame(nn.Module):
    """把文本 pooled 映射到图像坐标的流式岭回归帧（§2.2.155）。"""

    def __init__(self, dim: int, lam: float = 1e-3, decay: float = 1.0,
                 refresh_every: int = 10, min_rows: int = 64) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError("dim 必须为正")
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay 必须在 (0,1]：1=精确和，<1=EMA")
        self.dim = int(dim)
        self.lam = float(lam)
        self.decay = float(decay)
        self.refresh_every = max(1, int(refresh_every))
        self.min_rows = max(1, int(min_rows))
        self.register_buffer("s_yy", torch.zeros(self.dim, self.dim))
        self.register_buffer("s_xy", torch.zeros(self.dim, self.dim))
        self.register_buffer("rows", torch.zeros((), dtype=torch.long))
        self.register_buffer("weight", torch.eye(self.dim))
        self._pending = 0      # 自上次 refresh 以来的 observe 次数（非 buffer，不影响 ckpt）
        self._dirty = False    # 矩已更新但 weight 未重算

    @torch.no_grad()
    def observe(self, y: torch.Tensor, x: torch.Tensor) -> None:
        """累加配对二阶矩；`y`=文本 pooled，`x`=图像 pooled（逐样本，可 B=1）。"""
        if y.dim() != 2 or x.shape != y.shape or y.shape[1] != self.dim:
            raise ValueError(f"observe 形状不匹配: y={tuple(y.shape)} x={tuple(x.shape)}")
        yf = y.detach().float()
        xf = x.detach().float()
        if self.decay >= 1.0:
            self.s_yy += yf.t() @ yf
            self.s_xy += xf.t() @ yf
        else:
            keep = self.decay
            self.s_yy.mul_(keep).add_(yf.t() @ yf, alpha=1.0 - keep)
            self.s_xy.mul_(keep).add_(xf.t() @ yf, alpha=1.0 - keep)
        self.rows.add_(yf.size(0))
        self._pending += 1
        self._dirty = True
        if self._pending >= self.refresh_every:
            self.refresh()

    @torch.no_grad()
    def refresh(self) -> bool:
        """用当前矩重解一次岭回归；行数不足时保持旧帧（初始为恒等）。"""
        self._pending = 0
        if int(self.rows.item()) < self.min_rows:
            return False
        a = self.s_yy
        scale = float(torch.diagonal(a).mean().item())
        if not scale > 0.0:
            return False
        lam_abs = max(self.lam * scale, 1e-8)
        eye = torch.eye(self.dim, device=a.device, dtype=a.dtype)
        sol = torch.linalg.solve(a + lam_abs * eye, self.s_xy.t())
        if not torch.isfinite(sol).all():
            return False
        self.weight.copy_(sol.t())
        self._dirty = False
        return True

    def refresh_if_dirty(self) -> None:
        """推理/保存前保证帧与矩一致（导出与 ckpt 都读 `weight`）。"""
        if self._dirty:
            self.refresh()

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, lam={self.lam}, decay={self.decay}, "
                f"refresh_every={self.refresh_every}, rows={int(self.rows.item())}")
