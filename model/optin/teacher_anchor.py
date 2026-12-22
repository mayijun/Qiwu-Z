"""§2.2.156 教师锚定流式帧：配对矩记忆 + 闭式映射到冻结教师空间。

离线诊断（§6u/§6v）显示：把两侧 pooled Z 各用一个 ridge 线性映射投到**冻结教师
pooler 空间**，再做跨模态检索，留出 top1 从 .002 抬到 .23–.39（占教师上限 28–52%）；
而同样的配对统计在 Z 空间内做 CCA 只有 .004–.016。本模块把这两个映射做成**在线
buffer**：逐样本累加二阶矩，周期 refresh 解一次闭式 ridge，不产生梯度、不进优化器。

估计器与 §2.2.155 的流式最小二乘帧同型，只把目标 `y` 从另一模态 Z 换成教师 pooler：

    Σ_zz ← ρΣ_zz + (1−ρ) z zᵀ,   Σ_zt ← ρΣ_zt + (1−ρ) z tᵀ,
    W = Σ_zc,tc (Σ_zc,zc + λ·tr(Σ_zc,zc)/d·I)^{-1},

其中 z 按累计均值/标准差标准化、t 减累计均值。decay=1 时与批量 `fit_teacher_anchor`
逐位一致（§6w 模拟：顺序与 refresh 间隔无关）。

边界：
- 帧是 **buffer 而非参数**：无梯度、不改 Z、不改训练动力学；
- teacher 目标必须与部署读出同协议（`native_text_no_mask` +
  `native_pool_text_last_nomask`）；masked 文本分支映到 no-mask 教师只有 .019；
- 行数不足 `min_rows` 时 `fitted=False`，`apply` 返回 None（调用方回退）；
- rank-local：DDP 下各 rank 的教师/行不同，帧会分叉；默认 `broadcast_buffers=True`
  会把 rank 0 的矩广播到其他 rank，故多卡需显式关闭广播或改为跨 rank 归约（本模块不处理）；
- 不证明语义 grounding、下游 reader/decoder 可用性或跨域迁移。
"""

from __future__ import annotations

import torch
from torch import nn


class StreamingTeacherAnchor(nn.Module):
    """把两侧 pooled Z 在线映到冻结教师空间的成对 ridge 帧（§2.2.156）。"""

    def __init__(self, dim_z: int, dim_t: int, *, lam: float = 0.01,
                 decay: float = 1.0, refresh_every: int = 10,
                 min_rows: int = 64) -> None:
        super().__init__()
        if dim_z <= 0 or dim_t <= 0:
            raise ValueError("dim_z/dim_t 必须为正")
        if not 0.0 < float(decay) <= 1.0:
            raise ValueError("decay 必须在 (0,1]：1=精确和，<1=EMA")
        self.dim_z, self.dim_t = int(dim_z), int(dim_t)
        self.lam = float(lam)
        self.decay = float(decay)
        self.refresh_every = max(1, int(refresh_every))
        self.min_rows = max(1, int(min_rows))
        self.register_buffer("rows", torch.zeros((), dtype=torch.long))
        self.register_buffer("sum_z_i", torch.zeros(self.dim_z))
        self.register_buffer("sum_z_t", torch.zeros(self.dim_z))
        self.register_buffer("sum_t_i", torch.zeros(self.dim_t))
        self.register_buffer("sum_t_t", torch.zeros(self.dim_t))
        self.register_buffer("s_zz_i", torch.zeros(self.dim_z, self.dim_z))
        self.register_buffer("s_zz_t", torch.zeros(self.dim_z, self.dim_z))
        self.register_buffer("s_zt_i", torch.zeros(self.dim_z, self.dim_t))
        self.register_buffer("s_zt_t", torch.zeros(self.dim_z, self.dim_t))
        self.register_buffer("mz_i", torch.zeros(self.dim_z))
        self.register_buffer("mz_t", torch.zeros(self.dim_z))
        self.register_buffer("sz_i", torch.ones(self.dim_z))
        self.register_buffer("sz_t", torch.ones(self.dim_z))
        self.register_buffer("w_i", torch.zeros(self.dim_z, self.dim_t))
        self.register_buffer("w_t", torch.zeros(self.dim_z, self.dim_t))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))
        self._pending = 0      # 非 buffer：不影响 ckpt 契约
        self._dirty = False

    @property
    def ready(self) -> bool:
        return bool(self.fitted.item())

    def _acc(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if self.decay >= 1.0:
            return s + x
        return s.mul(self.decay).add(x, alpha=1.0 - self.decay)

    @torch.no_grad()
    def observe(self, z_image, z_text, t_image, t_text) -> None:
        """累加一个 microbatch（B 可为 1）；学生/教师均 detach。"""
        zi = z_image.detach().float().to(self.s_zz_i.device)
        zt = z_text.detach().float().to(self.s_zz_t.device)
        ti = t_image.detach().float().to(self.s_zt_i.device)
        tt = t_text.detach().float().to(self.s_zt_t.device)
        if zi.shape != zt.shape or ti.shape != tt.shape:
            raise ValueError("两侧行数/形状必须一致")
        if zi.shape[0] != ti.shape[0] or zi.shape[1] != self.dim_z:
            raise ValueError(f"observe 形状不匹配: z={tuple(zi.shape)} t={tuple(ti.shape)}")
        self.sum_z_i = self._acc(self.sum_z_i, zi.sum(0))
        self.sum_z_t = self._acc(self.sum_z_t, zt.sum(0))
        self.sum_t_i = self._acc(self.sum_t_i, ti.sum(0))
        self.sum_t_t = self._acc(self.sum_t_t, tt.sum(0))
        self.s_zz_i = self._acc(self.s_zz_i, zi.t() @ zi)
        self.s_zz_t = self._acc(self.s_zz_t, zt.t() @ zt)
        self.s_zt_i = self._acc(self.s_zt_i, zi.t() @ ti)
        self.s_zt_t = self._acc(self.s_zt_t, zt.t() @ tt)
        self.rows.add_(zi.shape[0])
        self._pending += 1
        self._dirty = True
        if self._pending >= self.refresh_every:
            self.refresh()

    @torch.no_grad()
    def refresh(self) -> bool:
        """用当前矩重解两侧 ridge；行数不足或非有限解时保持上一版（初始未拟合）。"""
        self._pending = 0
        n = int(self.rows.item())
        if n < self.min_rows:
            return False
        # decay=1：mass=n（精确和）；decay<1：S 估计 (1-ρⁿ)μ，故 mass=1-ρⁿ（去偏）。
        mass = float(n) if self.decay >= 1.0 else 1.0 - self.decay ** n
        if not mass > 0.0:
            return False
        mz_i, mz_t = self.sum_z_i.double() / mass, self.sum_z_t.double() / mass
        mt_i, mt_t = self.sum_t_i.double() / mass, self.sum_t_t.double() / mass
        sz_i = (self.s_zz_i.double() / mass
                - torch.outer(mz_i, mz_i)).diagonal().clamp_min(1e-12).sqrt()
        sz_t = (self.s_zz_t.double() / mass
                - torch.outer(mz_t, mz_t)).diagonal().clamp_min(1e-12).sqrt()
        czz_i = self.s_zz_i.double() - mass * torch.outer(mz_i, mz_i)
        czz_t = self.s_zz_t.double() - mass * torch.outer(mz_t, mz_t)
        czt_i = self.s_zt_i.double() - mass * torch.outer(mz_i, mt_i)
        czt_t = self.s_zt_t.double() - mass * torch.outer(mz_t, mt_t)

        def solve(czz, czt, sz):
            g = czz * (1.0 / sz).unsqueeze(1) * (1.0 / sz).unsqueeze(0)
            reg = self.lam * float(torch.diagonal(g).mean().clamp_min(1e-12))
            w = torch.linalg.solve(g + reg * torch.eye(g.size(0), device=g.device,
                                                      dtype=g.dtype),
                                   czt * (1.0 / sz).unsqueeze(1))
            return w if torch.isfinite(w).all() else None

        w_i = solve(czz_i, czt_i, sz_i)
        w_t = solve(czz_t, czt_t, sz_t)
        if w_i is None or w_t is None:
            return False
        self.mz_i.copy_(mz_i.float())
        self.mz_t.copy_(mz_t.float())
        self.sz_i.copy_(sz_i.float())
        self.sz_t.copy_(sz_t.float())
        self.w_i.copy_(w_i.float())
        self.w_t.copy_(w_t.float())
        self.fitted.fill_(True)
        self._dirty = False
        return True

    def refresh_if_dirty(self) -> None:
        if self._dirty:
            self.refresh()

    def apply(self, z_image, z_text):
        """把两侧 Z 投到教师空间；未拟合时返回 ``None``（调用方回退 raw 读出）。"""
        self.refresh_if_dirty()
        if not self.ready:
            return None
        dev = self.w_i.device
        zi = z_image.float().to(dev)
        zt = z_text.float().to(dev)
        return (((zi - self.mz_i) / self.sz_i) @ self.w_i,
                ((zt - self.mz_t) / self.sz_t) @ self.w_t)

    def extra_repr(self) -> str:
        return (f"dim_z={self.dim_z}, dim_t={self.dim_t}, lam={self.lam}, "
                f"decay={self.decay}, rows={int(self.rows.item())}, "
                f"fitted={bool(self.fitted.item())}")
