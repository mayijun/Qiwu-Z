r"""谱带投影：token 协方差的特征值地板（DEV §2.2.106）。

**数学依据（Lean `SpectralBand.pr_ge_ratio_sq`，`lake build` 通过）。**
若去中心 token 协方差 \(C=S^\top S/J\) 的谱落在 \([\mu,\nu]\)，则

    PR/d = (Σλ)² / (d Σλ²) ≥ (μ/ν)².

本模块把低于 \(\mu=\rho\lambda_{\max}\) 的特征值抬到 \(\mu\)：

    S' = S V diag(sqrt(max(λ_i, μ) / λ_i)) Vᵀ ,

于是 S' 的谱落在 \([\rho\nu,\nu]\)，由命题 S 得 PR/d ≥ ρ²（构造性）。

**实现约定（必须与数学边界一致）。**
* 投影只作用在**去中心**后的 token 上；逐图均值保持不变。
* 投影映射 \(M=V\mathrm{diag}(g)V^\top\) 在本次前向里**视为常量**（detach）：
  ``S' = S @ M.detach()``。因此梯度只经 \(S\) 回传，不经过特征分解——这是
  “每步可行性投影”，不是可微谱层；避免 eigh 反传的不稳定与额外开销。
* `rel=0` 时直接返回输入（逐位不变，默认关闭）。
* 位移上界 \( \|S'-S\| \le (\sqrt{\nu/\mu}-1)\|S\| \) 只保证谱，**不保证读出不变**
  （§2.2.106 边界 2）；调用方必须自己记录读出指标。
"""

from __future__ import annotations

import math
from typing import Optional

import torch


def _pr_over_d(lam: torch.Tensor) -> float:
    s = float(lam.sum())
    if s <= 0:
        return 0.0
    return float(s * s / (lam.pow(2).sum() * lam.numel()))


def spectral_floor(
    x: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    rel: float = 0.0,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, dict]:
    """对 `x` 的逐样本去中心 token 协方差做特征值地板。

    参数
    ----
    x : ``[B, J, d]`` 或 ``[J, d]``，图像 token（在线路径输出）。
    valid : 与 ``x`` 前两维一致的 bool 掩码；缺省全部有效。
    rel : 地板相对值 ρ；0 表示关闭（逐位返回输入）。
    eps : 特征值下溢保护。

    返回 ``(x', info)``；``info`` 只含标量/小列表，可直接写日志。
    """
    if rel < 0.0 or not math.isfinite(rel):
        raise ValueError("spectral_floor rel 必须为非负有限数")
    squeeze = x.dim() == 2
    xb = x.unsqueeze(0) if squeeze else x
    if xb.dim() != 3:
        raise ValueError("spectral_floor 需要 [B,J,d] 或 [J,d]")
    if rel == 0.0:
        return x, {"enabled": False, "rel": 0.0}

    b, j, d = xb.shape
    if valid is None:
        vb = torch.ones(b, j, dtype=torch.bool, device=xb.device)
    else:
        vb = valid.unsqueeze(0) if valid.dim() == 1 else valid
        if vb.shape != (b, j):
            raise ValueError("valid 形状必须与 x 的前两维一致")

    work_dtype = torch.float32
    # 行中心化与投影都在 float64 里做：float32 的“行和≈0”只有 1e-7 量级，
    # 而地板放大因子可达 sqrt(nu/mu)~1e5，会把这点舍入放大成 1e-2 的均值漂移。
    xf = xb.double()
    out = xb.clone()
    frac_floored, disp_sum, pr_before, pr_after, kappa = [], [], [], [], []
    for i in range(b):
        m = vb[i]
        n = int(m.sum())
        if n < 3:
            continue
        s = xf[i][m]                      # [n,d] float64
        mu_row = s.mean(0, keepdim=True)
        c = s - mu_row
        cov = (c.t() @ c) / float(n)
        lam, vec = torch.linalg.eigh(cov.double())
        lam = lam.clamp_min(0.0)
        lam_max = float(lam[-1].detach())
        if lam_max <= eps:
            continue
        mu = float(rel) * lam_max
        g = (torch.clamp(lam, min=mu) / lam.clamp_min(eps)).sqrt()
        # 映射视为常量：只让梯度经过 S，不经过 eigh
        map_m = (vec * g.unsqueeze(0)) @ vec.t()
        c2 = c @ map_m
        s2 = (c2 + mu_row).to(work_dtype)
        out[i][m] = s2
        lam2 = (torch.linalg.eigvalsh((c2.t() @ c2) / float(n)).clamp_min(0.0))
        frac_floored.append(float((lam < mu).double().mean().detach()))
        disp_sum.append(float((s2.double() - s).norm(dim=1).mean().detach()))
        pr_before.append(_pr_over_d(lam.detach()))
        pr_after.append(_pr_over_d(lam2.detach()))
        kappa.append(float((lam[-1] / mu).detach()))

    info = {
        "enabled": True,
        "rel": float(rel),
        "rows": len(frac_floored),
        "frac_floored": _mean(frac_floored),
        "disp_mean": _mean(disp_sum),
        "pr_before": _mean(pr_before),
        "pr_after": _mean(pr_after),
        "pr_floor_theory": float(rel) ** 2,
        "kappa_after": _mean(kappa),
    }
    return (out.squeeze(0) if squeeze else out), info


def _mean(xs) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0
