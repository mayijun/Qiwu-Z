"""SPT/PGSA-NRS 两模态接口与 G_r=I 退化路径的共享几何工具。

约定：
- ``metric=None`` 或显式单位阵 ``G_r=I`` 一律走欧氏退化路径，公式与旧实现一致；
- 非单位 SPD 度量 ``G_r`` 形状为 ``[d,d]`` 或 ``[B,d,d]``，调用方负责 stop-grad；
- ``GateBundle`` 是 PGSA-NRS 导出给 SPT 的 detached 两模态接口：
  shared/private/free 门、token 分数、基、可选度量与退火因子。

本模块不引入参数、不改变默认路径；只提供纯函数与数据容器。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class GateBundle:
    """PGSA-NRS → SPT 的旧两模态可预测性/噪声/度量接口（仅 opt-in 消融基线）。"""

    g_shared: object = 0.0
    g_private: object = 0.0
    noise_share: object = 0.0
    token_shared: torch.Tensor | None = None
    token_private: torch.Tensor | None = None
    token_free: torch.Tensor | None = None
    semantic_basis: torch.Tensor | None = None
    noise_basis: torch.Tensor | None = None
    metric: torch.Tensor | None = None
    eta: float = 1.0
    valid: bool = False

    def detached(self) -> "GateBundle":
        """返回所有 tensor 字段 detach 后的副本。"""
        def _d(v):
            return v.detach() if torch.is_tensor(v) else v

        return GateBundle(
            g_shared=_d(self.g_shared),
            g_private=_d(self.g_private),
            noise_share=_d(self.noise_share),
            token_shared=_d(self.token_shared),
            token_private=_d(self.token_private),
            token_free=_d(self.token_free),
            semantic_basis=_d(self.semantic_basis),
            noise_basis=_d(self.noise_basis),
            metric=_d(self.metric),
            eta=float(self.eta),
            valid=bool(self.valid),
        )


@dataclass
class OnlineStats:
    """PGSA-NRS → SPT 目标在线统计接口（全部 detached，不预分角色）。

    - ``residual``：非负 token 残差/不确定性代理；
    - ``predictability``：``[0,1]`` 连续可预测性后验（不是角色标签）；
    - ``metric``：可选 SPD 精度算子 ``G_theta``；
    - ``anneal``：``[0,1]`` 相对退火/置信系数；
    - ``n_eff``：有限非负有效样本量；
    - ``valid``：统计有效标志；无效时 SPT fail-closed 为 ``G=I``、``m=1``。
    """

    residual: torch.Tensor | None = None
    predictability: torch.Tensor | None = None
    metric: torch.Tensor | None = None
    anneal: float = 0.0
    n_eff: float = 0.0
    valid: bool = False

    def detached(self) -> "OnlineStats":
        """返回所有 tensor 字段 detach 后的副本。"""
        def _d(v):
            return v.detach() if torch.is_tensor(v) else v

        return OnlineStats(
            residual=_d(self.residual),
            predictability=_d(self.predictability),
            metric=_d(self.metric),
            anneal=float(self.anneal),
            n_eff=float(self.n_eff),
            valid=bool(self.valid),
        )


def is_spd_metric(metric, dim=None) -> bool:
    """判断度量是否为可消费的有限 SPD：None/空视为单位度量合法。"""
    if metric is None:
        return True
    if not torch.is_tensor(metric):
        metric = torch.as_tensor(metric)
    if metric.numel() == 0:
        return True
    if metric.ndim not in (2, 3):
        return False
    if metric.shape[-1] != metric.shape[-2]:
        return False
    if dim is not None and int(metric.shape[-1]) != int(dim):
        return False
    with torch.no_grad():
        m = metric.detach().float()
        if not bool(torch.isfinite(m).all()):
            return False
        try:
            mats = m.unsqueeze(0) if m.ndim == 2 else m
            sym = 0.5 * (mats + mats.transpose(-1, -2))
            ev = torch.linalg.eigvalsh(sym)
        except RuntimeError:
            return False
        return bool((ev > 0.0).all())


def _as_metric(metric, dim):
    if metric is None:
        return None
    if not torch.is_tensor(metric):
        metric = torch.as_tensor(metric)
    if metric.numel() == 0:
        return None
    if metric.ndim not in (2, 3):
        raise ValueError(f"metric 形状必须为 [d,d] 或 [B,d,d]，收到 {tuple(metric.shape)}")
    if metric.shape[-1] != int(dim) or metric.shape[-2] != int(dim):
        raise ValueError(
            f"metric 最后两维必须为 {int(dim)}，收到 {tuple(metric.shape)}")
    return metric


def is_identity_metric(metric, dim=None, atol=1e-6):
    """判断 metric 是否为 None / 单位阵（G_r=I 退化路径）。

    可微的度量张量（requires_grad=True，如内生 `G_theta` 头输出）即使数值接近
    单位阵也不走退化 shortcut，避免切断对度量参数的梯度；单位阵的数学等价性
    由通用分支自然给出。
    """
    if metric is None:
        return True
    if not torch.is_tensor(metric):
        metric = torch.as_tensor(metric)
    if metric.numel() == 0:
        return True
    if bool(metric.requires_grad):
        return False
    if metric.ndim < 2 or metric.shape[-1] != metric.shape[-2]:
        return False
    if dim is not None and int(metric.shape[-1]) != int(dim):
        return False
    eye = torch.eye(metric.shape[-1], device=metric.device, dtype=metric.dtype)
    return bool(torch.allclose(metric, eye.expand_as(metric), atol=float(atol), rtol=0.0))


def _metric_promote(x, g):
    """统一 x 与可微 metric 的计算 dtype（如 bf16 token × float32 G_theta）。"""
    if g is not None and torch.is_tensor(g) and g.dtype != x.dtype:
        dtype = torch.promote_types(x.dtype, g.dtype)
        return x.to(dtype=dtype), g.to(dtype=dtype)
    return x, g


def apply_metric(x, metric=None):
    """沿最后一维应用度量矩阵：返回 ``x @ G``（单位阵时返回 x 本身）。"""
    g = _as_metric(metric, x.shape[-1])
    if g is None or is_identity_metric(g, x.shape[-1]):
        return x
    x, g = _metric_promote(x, g)
    if g.ndim == 2:
        return torch.matmul(x, g)
    # [B,d,d] 与 [B,L,d]（或 [B,1,d,d]）
    if g.shape[0] == 1 and x.shape[0] != 1:
        g = g.expand(x.shape[0], -1, -1)
    if g.shape[0] != x.shape[0]:
        raise ValueError(
            f"metric batch {g.shape[0]} 与 x batch {x.shape[0]} 不一致")
    return torch.einsum("...d,bdk->...k", x, g)


def metric_quad(x, metric=None):
    """逐位置二次型 ``x^T G x``，返回最后一维之外同形状。"""
    if is_identity_metric(metric, x.shape[-1]):
        return x.pow(2).sum(dim=-1)
    gx = apply_metric(x, metric)
    if gx.dtype != x.dtype:
        x = x.to(dtype=gx.dtype)
    return (x * gx).sum(dim=-1).clamp_min(0.0)


def metric_norm(x, metric=None, eps=1e-12):
    """逐位置 G-范数；单位阵退化为 L2 范数。"""
    if is_identity_metric(metric, x.shape[-1]):
        return torch.sqrt(x.pow(2).sum(dim=-1).clamp_min(0.0))
    return torch.sqrt(metric_quad(x, metric).clamp_min(0.0))


def normalize_metric(x, metric=None, eps=1e-6):
    """按 G-范数逐 token 单位化；零向量保持零。"""
    if is_identity_metric(metric, x.shape[-1]):
        return F.normalize(x, p=2, dim=-1, eps=eps)
    norm = torch.sqrt(metric_quad(x, metric).clamp_min(0.0)).clamp_min(float(eps))
    return x / norm.unsqueeze(-1)


def metric_cosine(a, b, metric=None, eps=1e-12):
    """G-cosine；单位阵退化为标准 cosine_similarity。"""
    if is_identity_metric(metric, a.shape[-1]):
        return F.cosine_similarity(a, b, dim=-1, eps=eps)
    inner = (a * apply_metric(b, metric)).sum(dim=-1)
    denom = torch.sqrt(
        metric_quad(a, metric).clamp_min(0.0)
        * metric_quad(b, metric).clamp_min(0.0)
    ).clamp_min(float(eps))
    return inner / denom


def metric_residual_sq(z, target=None, box_low=None, box_high=None, metric=None):
    """点/箱式区域残差的逐 token G-平方距离，返回 [B,L]（单位阵退化为欧氏）。"""
    if box_low is not None or box_high is not None:
        if box_low is None or box_high is None:
            raise ValueError("metric_residual_sq box_low/box_high 必须同时提供")
        low = torch.as_tensor(box_low, device=z.device, dtype=z.dtype)
        high = torch.as_tensor(box_high, device=z.device, dtype=z.dtype)
        violation = F.relu(low - z) + F.relu(z - high)
    elif target is not None:
        t = target if torch.is_tensor(target) else torch.as_tensor(target)
        t = t.to(device=z.device, dtype=z.dtype)
        violation = z - t
    else:
        raise ValueError("metric_residual_sq 需要 target 或 box_low/box_high")
    return metric_quad(violation, metric)


def metric_orthogonalize(basis, target, metric=None, eps=1e-8):
    """把 target 的列投影到 basis 的 G-正交补；单位阵退化为 ``t - B B^T t``。"""
    if basis is None or basis.numel() == 0:
        return target
    if is_identity_metric(metric, basis.shape[0]):
        return target - basis @ (basis.t() @ target)
    g = _as_metric(metric, basis.shape[0])
    if g.ndim == 3:
        if g.shape[0] != 1:
            raise ValueError("metric_orthogonalize 仅支持 [d,d] 或 [1,d,d] 度量")
        g = g[0]
    g = 0.5 * (g + g.t())
    gram = basis.t() @ (g @ basis)
    rhs = basis.t() @ (g @ target)
    eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    try:
        coeff = torch.linalg.solve(gram + float(eps) * eye, rhs)
    except RuntimeError:
        coeff = torch.linalg.pinv(gram) @ rhs
    return target - basis @ coeff


def metric_gram_schmidt(matrix, metric=None, tol=1e-8):
    """对列做 G-Gram-Schmidt，返回同形状 G-正交归一的列（零列保留）。"""
    if matrix is None or matrix.numel() == 0:
        return matrix
    if is_identity_metric(metric, matrix.shape[0]):
        # 单位阵路径由调用方沿用既有 SVD/eigh 结果，此处仅作安全回退。
        q, _ = torch.linalg.qr(matrix)
        return q
    out_cols = []
    for j in range(matrix.shape[1]):
        v = matrix[:, j].clone()
        for q in out_cols:
            v = v - q * ((apply_metric(q.unsqueeze(0), metric) * v).sum())
        n = torch.sqrt(metric_quad(v, metric).clamp_min(0.0))
        if float(n.detach()) > float(tol):
            out_cols.append(v / n)
        else:
            out_cols.append(torch.zeros_like(v))
    return torch.stack(out_cols, dim=1)


def metric_soft_shrink(x, basis, lam, metric=None):
    """沿 G-正交基的软收缩；单位阵退化为 ``x - λ (x B) B^T``。"""
    if basis is None or basis.numel() == 0:
        return x
    if is_identity_metric(metric, x.shape[-1]):
        proj = (x @ basis) @ basis.t()
        return x - float(lam) * proj
    coeff = apply_metric(x, metric) @ basis
    return x - float(lam) * (coeff @ basis.t())
