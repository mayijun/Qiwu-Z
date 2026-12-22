r"""DEV §2.2.93：白化跨模态谱目标 + 跨 step 协方差记忆（默认关闭的实验项）。

设计边界（与 `math/dev.md` §2.2.93 一一对应）：

- 目标 \(J=\operatorname{tr}(T^\top T)/d\)，\(T=\Sigma_{xx}^{-1/2}\Sigma_{xy}\Sigma_{yy}^{-1/2}\)，
  返回的损失是 \(1-J\)：完美对齐（\(T\) 等距）时 0，秩 1 塌缩时 \(1-1/d\)（命题 S2）。
  **总体**下 \(J\in[0,1]\)；有限样本 + 相对谱下限的白化会让 \(J\) 略超 1、
  损失变负，这是正则化伪影，必须原样记录而不是截断。
- \(\Sigma\) 是**跨样本**二阶量，B=1 单样本无定义；因此以 EMA 记忆维护
  三个 \(d\times d\) 矩阵，逐 microbatch 提交，语义与 optimizer step 对齐。
- 白化矩阵与 \(\Sigma_{xx},\Sigma_{yy}\) 全部 **detach**：梯度只经当前 microbatch
  的交叉项 \(\frac1B\sum_i\hat x_i\hat y_i^\top\) 回传，因此不会出现"放大特征范数
  换 J"的退化方向。**特征先按 EMA 均值 \(\mu_x,\mu_y\) 中心化**（数学 §2.2.93
  的 x,y 即中心化后），不做每样本 L2 归一化，以保持 S3 的线性重参数不变性；
  尺度由白化的相对谱下限处理。
- 有限样本/EMA 偏差可让 \(T\) 的谱超过 1（math 的 \(\sigma_i\le1\) 是总体假设）；
  实现对 \(T\) 做谱范数截断（尺度 detach），保持 \(J\in[0,1]\)、损失有界。
  截断是**数值边界**，不是 Lean 命题的一部分；诊断记录截断前的 `tnorm`。
- 白化用相对谱下限 \(\lambda_i\leftarrow\max(\lambda_i,\ \epsilon_{\rm rel}\lambda_{\max})\)，
  即隐式秩截断（CCA 正则）；这是有限样本下 \(\Sigma^{-1/2}\) 的必需替代，
  放大倍数上界 \(1/\epsilon_{\rm rel}\)。
- 无新增可训练参数、无随机数消耗；\(B=1\) 精确可算，无跨 rank 归并。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _inv_sqrt_psd(sigma: torch.Tensor, eps_rel: float) -> tuple[torch.Tensor, dict]:
    r"""对称 PSD 矩阵的相对谱下限逆平方根 \(\Sigma^{-1/2}\)。

    返回 `(inv_sqrt, info)`；`info` 记录谱下限与条件数，供反塌缩健康门使用。
    """
    sym = 0.5 * (sigma + sigma.transpose(-1, -2))
    vals, vecs = torch.linalg.eigh(sym.double())
    lam_max = vals[-1].clamp_min(0.0)
    floor = (float(eps_rel) * lam_max).clamp_min(1e-12)
    safe = vals.clamp_min(floor)
    inv_sqrt = (vecs * safe.rsqrt().unsqueeze(0)) @ vecs.transpose(-1, -2)
    info = {
        "lam_max": float(lam_max),
        "lam_min": float(vals[0]),
        "cond": float(lam_max / floor) if float(floor) > 0 else float("inf"),
        "rank_frac": float((vals > floor).float().mean()),
    }
    return inv_sqrt.to(dtype=sigma.dtype), info


class CrossSpectrumMemory(nn.Module):
    """跨 step EMA 协方差 + 白化跨模态谱目标。"""

    def __init__(self, dim: int, beta: float = 0.05, eps_rel: float = 1e-2,
                 min_rows: int = 4):
        super().__init__()
        if dim <= 0:
            raise ValueError("cross_spectrum dim 必须为正")
        if not 0.0 < float(beta) <= 1.0 or not math.isfinite(float(beta)):
            raise ValueError("cross_spectrum beta 必须在 (0,1] 内")
        if not 0.0 < float(eps_rel) < 1.0 or not math.isfinite(float(eps_rel)):
            raise ValueError("cross_spectrum eps_rel 必须在 (0,1) 内")
        if int(min_rows) < 1:
            raise ValueError("cross_spectrum min_rows 必须 >=1")
        self.dim = int(dim)
        self.beta = float(beta)
        self.eps_rel = float(eps_rel)
        self.min_rows = int(min_rows)
        # 数学 §2.2.93 的 x,y 是**中心化后**的 pooled Z；μ 也进入跨 step 记忆。
        self.register_buffer("mu_x", torch.zeros(dim), persistent=True)
        self.register_buffer("mu_y", torch.zeros(dim), persistent=True)
        self.register_buffer("sigma_xx", torch.zeros(dim, dim), persistent=True)
        self.register_buffer("sigma_xy", torch.zeros(dim, dim), persistent=True)
        self.register_buffer("sigma_yy", torch.zeros(dim, dim), persistent=True)
        self.register_buffer("seen", torch.zeros((), dtype=torch.long), persistent=True)
        self._cache_seen = -1
        self._cache = None

    def _apply(self, fn, recurse=True):
        """设备/精度迁移后丢弃白化缓存，避免用到旧 device 的矩阵。"""
        self._cache = None
        self._cache_seen = -1
        return super()._apply(fn, recurse)

    # ---- 统计 ----
    def _ready(self) -> bool:
        return int(self.seen.item()) >= self.min_rows

    def _beta_eff(self) -> float:
        r"""带 warmup 的 EMA 速率：\(\beta_t=\max(\beta, 1/(t+1))\)。

        前几次提交时退化为**等权滑动平均**（无偏、不需要从 0 爬升），
        之后按 \(\beta\) 几何追踪；损失侧与提交侧必须用同一个 \(\beta_t\)。
        """
        return max(self.beta, 1.0 / float(int(self.seen.item()) + 1))

    def _whitening(self):
        """缓存 detach 的白化矩阵（同一 seen 计数内复用）。"""
        key = int(self.seen.item())
        if self._cache is not None and self._cache_seen == key:
            return self._cache
        ax, info_x = _inv_sqrt_psd(self.sigma_xx, self.eps_rel)
        ay, info_y = _inv_sqrt_psd(self.sigma_yy, self.eps_rel)
        self._cache_seen = key
        self._cache = (ax, ay, info_x, info_y)
        return self._cache

    def loss(self, pool_i: torch.Tensor, pool_t: torch.Tensor,
             valid: torch.Tensor | None = None, diagnostics: bool = True):
        r"""返回 ``(loss, info)``；``loss = 1 - J``（``J = tr(T^T T)/d``），未就绪时返回 0（无梯度）。

        ``pool_i``/``pool_t`` 为 ``[B,d]`` 的 pooled Z。当前 microbatch 的交叉项
        是唯一可微通路；白化与两个自协方差来自 detach 的记忆。
        """
        if pool_i.ndim != 2 or pool_t.shape != pool_i.shape:
            raise ValueError("cross_spectrum 需要同形状 [B,d] 的 pooled 特征")
        info = {"ready": False, "rows": int(pool_i.size(0)), "J": 0.0,
                "loss": 0.0, "seen": int(self.seen.item())}
        if valid is not None:
            if valid.shape != pool_i.shape[:1]:
                raise ValueError("cross_spectrum valid 必须是 [B]")
            pool_i = pool_i[valid]
            pool_t = pool_t[valid]
            info["rows"] = int(pool_i.size(0))
        if pool_i.size(0) == 0 or not self._ready():
            zero = pool_i.sum() * 0.0
            return zero, info
        # 中心化（μ 来自 detach 记忆）；不做每样本 L2，保持 S3 线性重参数不变性。
        x = pool_i.float() - self.mu_x.float()
        y = pool_t.float() - self.mu_y.float()
        ax, ay, info_x, info_y = self._whitening()
        beta = self._beta_eff()
        # 只用当前 batch 的交叉项做可微通路；自协方差保留旧记忆（detach）。
        cross = (x.transpose(0, 1) @ y) / float(x.size(0))
        sigma_xy = (1.0 - beta) * self.sigma_xy.float() + beta * cross
        T = ax @ sigma_xy @ ay
        # 有限样本/EMA 偏差可让 T 的谱超过 1（math §2.2.93 的 σ_i≤1 是总体假设）；
        # 对当前估计做谱范数截断，保持 J∈[0,1]、损失有界。截断尺度 detach。
        tnorm = torch.linalg.matrix_norm(T.detach(), ord=2)
        T = T / torch.clamp(tnorm, min=1.0)
        J = (T * T).sum() / float(self.dim)
        loss = 1.0 - J
        info.update({"ready": True, "J": float(J.detach()), "loss": float(loss.detach())})
        if diagnostics:
            info.update({
                "tnorm": float(tnorm),
                "cond_xx": info_x["cond"], "cond_yy": info_y["cond"],
                "rank_frac_xx": info_x["rank_frac"],
                "rank_frac_yy": info_y["rank_frac"],
                "lam_max_xx": info_x["lam_max"], "lam_max_yy": info_y["lam_max"],
            })
        return loss, info

    @torch.no_grad()
    def commit(self, pool_i: torch.Tensor, pool_t: torch.Tensor,
               valid: torch.Tensor | None = None) -> int:
        """用 ``optimizer.step()`` 之后的本步特征更新 EMA；返回提交行数。"""
        if pool_i.ndim != 2 or pool_t.shape != pool_i.shape:
            raise ValueError("cross_spectrum commit 需要同形状 [B,d] 特征")
        if valid is not None:
            pool_i = pool_i[valid]
            pool_t = pool_t[valid]
        if pool_i.size(0) == 0:
            return 0
        raw_x = pool_i.detach().float()
        raw_y = pool_t.detach().float()
        n = float(raw_x.size(0))
        beta = self._beta_eff()
        # 先更新 EMA 均值，再用更新后的 μ 中心化当前 batch。
        self.mu_x.mul_(1.0 - beta).add_(beta * raw_x.mean(0))
        self.mu_y.mul_(1.0 - beta).add_(beta * raw_y.mean(0))
        x = raw_x - self.mu_x
        y = raw_y - self.mu_y
        self.sigma_xx.mul_(1.0 - beta).add_(
            beta * (x.transpose(0, 1) @ x) / n)
        self.sigma_yy.mul_(1.0 - beta).add_(
            beta * (y.transpose(0, 1) @ y) / n)
        self.sigma_xy.mul_(1.0 - beta).add_(
            beta * (x.transpose(0, 1) @ y) / n)
        self.seen += 1
        self._cache = None
        return int(pool_i.size(0))

    def spectrum(self) -> dict:
        """当前白化跨协方差的谱（只读诊断）。"""
        if not self._ready():
            return {"ready": False}
        ax, ay, info_x, info_y = self._whitening()
        T = ax @ self.sigma_xy.float() @ ay
        s = torch.linalg.svdvals(T.double()).clamp_max(1.0)
        return {"ready": True,
                "sv_max": float(s[0]), "sv_mean": float(s.mean()),
                "sv_min": float(s[-1]), "J": float((s ** 2).mean()),
                "cond_xx": info_x["cond"], "cond_yy": info_y["cond"]}
