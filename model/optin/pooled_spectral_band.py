r"""池化谱带：迹保持收缩的闭式 PR（DEV §2.2.111）。

**问题（C363）。** 逐图 token 协方差的特征值地板触发 98.8%、位移超过 token 范数，
把谱压成近似平的（PR/d .085→.955），代价是岭读出 0.76×；而塌缩实际发生在
**池化（跨图均值）谱**上。本模块把 §2.2.111 的闭式收缩作用在池化协方差上。

**数学（Lean `PooledSpectralBand.pr_shrink_formula`，build 通过）。**
给定谱 \(\lambda_i\)、\(S=\sum\lambda\)、\(\bar\lambda=S/d\)、\(V=\sum(\lambda_i-\bar\lambda)^2\)，
迹保持收缩 \(a_i(t)=\bar\lambda+(1-t)(\lambda_i-\bar\lambda)\) 满足**精确**
\[
\frac{\mathrm{PR}}{d}(t)=\frac{S^2}{S^2+d(1-t)^2V},
\]
因此对目标 \(p\) 反解 \(t(p)=1-\sqrt{S^2(1-p)/(p\,d\,V)}\)。
实现取 \(M=[(1-t)I+t\bar\lambda\hat C^{-1}]^{1/2}\)，\(z'=(z-\mu)M+\mu\)。

**实现约定。**
* 记忆只存 \((n,\mu,\hat C)\)（原始二阶矩，detach、fp32），B=1 可估；`beta=0` 为纯累积平均。
* 必须岭化：\(\lambda_i\to0\) 时 \(g_i\to\infty\)；`ridge_rel` 取相对 \(\mathrm{tr}\hat C/d\) 的比例。
* `target_pr<=0` 或未达 `min_rows` 时 `apply` 原样返回（逐位关闭）。
* \(M\) 在本轮视为常量（`detach`），梯度只经 \(z\) 回传——这是每 N 步刷新的可行性映射，
  不是可微谱层。
* 只保证**经验**谱；泛化误差由 §2.2.111 P1 的 \(\eta\) 控制，本模块只记录 \(\eta\) 的代用量
  （`ridge_rel` 与 `n/d`），不声称泛化证书。
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


def _pr_over_d_from_spectrum(lam: torch.Tensor) -> float:
    s = float(lam.sum())
    if s <= 0:
        return 0.0
    return float(s * s / (lam.pow(2).sum() * lam.numel()))


class PooledSpectralBand(nn.Module):
    """池化协方差的迹保持收缩（默认关闭；`target_pr<=0` 时恒等）。"""

    def __init__(self, dim: int, target_pr: float = 0.0, ridge_rel: float = 0.05,
                 beta: float = 0.0, min_rows: int = 512, solve_every: int = 25):
        super().__init__()
        if int(dim) <= 0:
            raise ValueError("pooled_spectral_band dim 必须为正")
        if not (0.0 <= float(beta) <= 1.0) or not math.isfinite(float(beta)):
            raise ValueError("pooled_spectral_band beta 必须在 [0,1] 内")
        if float(ridge_rel) < 0.0 or not math.isfinite(float(ridge_rel)):
            raise ValueError("pooled_spectral_band ridge_rel 必须是非负有限数")
        if int(min_rows) < 2:
            raise ValueError("pooled_spectral_band min_rows 必须 >=2")
        if int(solve_every) < 1:
            raise ValueError("pooled_spectral_band solve_every 必须 >=1")
        d = int(dim)
        self.dim = d
        self.target_pr = float(target_pr)
        self.ridge_rel = float(ridge_rel)
        self.beta = float(beta)
        self.min_rows = int(min_rows)
        self.solve_every = int(solve_every)
        self.register_buffer("n", torch.zeros((), dtype=torch.long), persistent=True)
        self.register_buffer("mu", torch.zeros(d), persistent=True)
        self.register_buffer("m_xx", torch.zeros(d, d), persistent=True)
        self.register_buffer("map", torch.eye(d), persistent=True)
        self.register_buffer("ready", torch.zeros((), dtype=torch.bool), persistent=True)
        self.register_buffer("shrink_t", torch.zeros(()), persistent=True)
        self.register_buffer("pr_before", torch.zeros(()), persistent=True)
        self.register_buffer("pr_after", torch.zeros(()), persistent=True)
        self.register_buffer("ridge", torch.zeros(()), persistent=True)
        self.register_buffer("solves", torch.zeros((), dtype=torch.long), persistent=True)

    @property
    def enabled(self) -> bool:
        return self.target_pr > 0.0

    def _warmup_beta(self) -> float:
        return max(self.beta, 1.0 / float(int(self.n.item()) + 1.0))

    @torch.no_grad()
    def observe(self, z: torch.Tensor, valid: Optional[torch.Tensor] = None) -> int:
        """把本 microbatch 的池化行写进矩记忆；返回写入行数。"""
        if z.ndim != 2 or z.size(1) != self.dim:
            raise ValueError("pooled_spectral_band 需要 [B,d] 的池化行")
        if valid is not None:
            mask = valid.to(device=z.device, dtype=torch.bool)
            if mask.shape != z.shape[:1]:
                raise ValueError("pooled_spectral_band valid 必须是 [B]")
            z = z[mask]
        n = int(z.size(0))
        if n == 0:
            return 0
        x = z.detach().to(device=self.mu.device, dtype=torch.float32)
        beta = self._warmup_beta()
        keep = 1.0 - beta
        self.mu.mul_(keep).add_(x.mean(0), alpha=beta)
        self.m_xx.mul_(keep).add_((x.t() @ x) / n, alpha=beta)
        self.n.add_(n)
        return n

    def should_solve(self, optim_step: int) -> bool:
        if not self.enabled:
            return False
        if int(self.n.item()) < self.min_rows:
            return False
        return int(optim_step) % self.solve_every == 0

    @torch.no_grad()
    def solve(self, target_pr: Optional[float] = None) -> dict:
        """用当前矩刷新收缩映射；返回诊断。未达 min_rows 时不变。"""
        p = float(self.target_pr if target_pr is None else target_pr)
        if not self.enabled or int(self.n.item()) < self.min_rows or p <= 0.0:
            return {"ready": False, "rows": int(self.n.item())}
        d = self.dim
        c = self.m_xx - torch.outer(self.mu, self.mu)
        c = 0.5 * (c + c.t())
        mean_eig = max(float(torch.diagonal(c).clamp_min(0.0).sum()) / d, 0.0)
        eps = max(float(self.ridge_rel) * mean_eig, 1e-12)
        c = c + eps * torch.eye(d, device=c.device, dtype=c.dtype)
        lam, vec = torch.linalg.eigh(c.double())
        lam = lam.clamp_min(1e-12)
        s = float(lam.sum())
        lam_bar = s / d
        v = float(((lam - lam_bar) ** 2).sum())
        pr0 = float(s * s / ((lam ** 2).sum() * d))
        pr0_clamped = min(max(pr0, 0.0), 1.0)
        if pr0_clamped >= p or v <= 0.0:
            t = 0.0
        else:
            ratio = (s * s * (1.0 - p)) / (p * d * v)
            t = 1.0 - math.sqrt(max(min(ratio, 1.0), 0.0))
        t = min(max(t, 0.0), 1.0)
        gains = ((1.0 - t) + t * lam_bar / lam).sqrt()
        map_m = ((vec * gains.unsqueeze(0)) @ vec.t()).to(dtype=self.map.dtype)
        self.map.copy_(map_m)
        pr_after = float(s * s / (s * s + d * (1.0 - t) ** 2 * v))
        self.shrink_t.fill_(t)
        self.pr_before.fill_(pr0_clamped)
        self.pr_after.fill_(min(pr_after, 1.0))
        self.ridge.fill_(eps)
        self.solves.add_(1)
        self.ready.fill_(True)
        return {"ready": True, "rows": int(self.n.item()), "solves": int(self.solves.item()),
                "t": t, "pr_before": pr0_clamped, "pr_after": min(pr_after, 1.0),
                "ridge": eps, "mean_eig": mean_eig,
                "cond_after": (1.0 / max(1.0 - t, 1e-12)) if t > 0 else 1.0}

    def apply(self, z: torch.Tensor) -> torch.Tensor:
        r"""返回 \((z-\mu)M+\mu\)；未就绪/未启用时原样返回。"""
        if not self.enabled or not bool(self.ready.item()):
            return z
        zf = z.to(dtype=self.map.dtype)
        out = (zf - self.mu) @ self.map + self.mu
        return out.to(dtype=z.dtype)
