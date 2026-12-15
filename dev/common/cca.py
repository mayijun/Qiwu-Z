"""只读 CCA / 正交 Procrustes 原语（dev 探针复用）。

这里只做有限样本线性代数：ridge 正则白化、canonical correlation 谱、正交
Procrustes 旋转、谱摘要。它不证明语义对齐、旋转唯一性或因果使用。

行级接口用于 "每个样本一个向量" 的池化读出；算子级接口用于 token 集合：
把每个样本的 token 云累计成 ``Cxx/Cyy/Cxy`` 后做同一套 CCA/Procrustes，
其中 ``Cxy`` 是所有样本内 token 对的外积均值，等价于对样本内全部 token 对
做加权最小二乘的充分统计量。
"""

from __future__ import annotations

import math

import torch

_TINY = 1e-12


def whiten_cov(cov, ridge):
    """ridge 正则白化：C + ridge*mean_var*I，返回 W 与正则化后特征值。"""
    cov = 0.5 * (cov + cov.t())
    d = int(cov.size(0))
    scale = float(cov.diagonal().mean().clamp_min(_TINY))
    reg = cov + float(ridge) * scale * torch.eye(d, dtype=cov.dtype)
    evals, evecs = torch.linalg.eigh(reg)
    evals = evals.clamp_min(torch.finfo(reg.dtype).tiny)
    w = (evecs * evals.rsqrt().unsqueeze(0)) @ evecs.t()
    return w, evals


def fit_cca_from_cov(cxx, cyy, cxy, ridge, *, n=None):
    """从协方差/交叉协方差直接拟合 ridge-CCA。"""
    cxx = 0.5 * (cxx + cxx.t())
    cyy = 0.5 * (cyy + cyy.t())
    wx, ex = whiten_cov(cxx, ridge)
    wy, ey = whiten_cov(cyy, ridge)
    # 行级 CCA 的 K = (X Wx)^T (Y Wy)/n = Wx^T Cxy Wy。
    k = wx.t() @ cxy @ wy
    u, s, vh = torch.linalg.svd(k, full_matrices=False)
    return {
        "wx": wx, "wy": wy, "u": u, "s": s, "vh": vh,
        "ex": ex, "ey": ey, "cxx": cxx, "cyy": cyy, "cxy": cxy,
        "n": n, "ridge": float(ridge),
    }


def fit_cca_rows(x, y, ridge):
    """行级 CCA：x/y 为 [n,d]，返回与 fit_cca_from_cov 相同的结构。"""
    n = int(x.size(0))
    return fit_cca_from_cov(
        x.t() @ x / n, y.t() @ y / n, x.t() @ y / n, ridge, n=n)


def projections(model, modes):
    """返回原空间的前 modes 个 canonical 方向 [d,modes]。"""
    px = model["wx"] @ model["u"][:, :modes]
    py = model["wy"] @ model["vh"][:modes].t()
    return px, py


def row_canonical_corr(x, y, px, py):
    """行级 held-out canonical correlation（逐方向 Pearson）。"""
    a = (x @ px).double()
    b = (y @ py).double()
    a = a - a.mean(dim=0)
    b = b - b.mean(dim=0)
    num = (a * b).sum(dim=0)
    den = a.square().sum(dim=0).sqrt() * b.square().sum(dim=0).sqrt()
    return (num / den.clamp_min(torch.finfo(den.dtype).tiny)).clamp(-1.0, 1.0)


def operator_canonical_corr(cxx, cyy, cxy, px, py):
    """算子级 held-out canonical correlation：只读每个 canonical 方向的对角。

    ``Cxy`` 是样本内 token 对的外积均值；``Cxx/Cyy`` 是对应的二阶算子。
    该量衡量固定方向在 held-out 样本 token 云上的协方差对齐，而不是逐行配对
    相关。token 数不等长时仍良定义。
    """
    a = px.double().t() @ cxy.double() @ py.double()
    xx = px.double().t() @ cxx.double() @ px.double()
    yy = py.double().t() @ cyy.double() @ py.double()
    num = torch.diagonal(a)
    den = (torch.diagonal(xx) * torch.diagonal(yy)).sqrt()
    return (num / den.clamp_min(torch.finfo(den.dtype).tiny)).clamp(-1.0, 1.0)


def orthogonal_procrustes(cxy, rank):
    """正交 Procrustes：Cxy=U S V^T，W=U_r V_r^T。"""
    u, s, vh = torch.linalg.svd(cxy.double(), full_matrices=False)
    r = max(1, min(int(rank), int(u.size(1))))
    w = u[:, :r] @ vh[:r]
    return w, r, s


def operator_alignment(cxx, cyy, cxy, w):
    """算子级 Procrustes 指标。

    ``tr(W^T Cxy)`` 是所有样本内 token 对 ``<x W, y>`` 的均值；
    ``tr(Cxx)+tr(Cyy)-2tr(W^T Cxy)`` 是同一批 token 对的归一化平方残差。
    返回 alignment（越大越好）与 residual_ratio（越小越好）。
    """
    cxx = cxx.double()
    cyy = cyy.double()
    cxy = cxy.double()
    num = float(torch.trace(w.double().t() @ cxy.double()))
    tr_x = float(torch.diagonal(cxx).sum())
    tr_y = float(torch.diagonal(cyy).sum())
    den = math.sqrt(max(tr_x, _TINY) * max(tr_y, _TINY))
    total = tr_x + tr_y
    return {
        "alignment": num / max(den, _TINY),
        "residual_ratio": (total - 2.0 * num) / max(total, _TINY),
        "trace_x": tr_x,
        "trace_y": tr_y,
        "cross_trace": num,
    }


def rotation_defect(w):
    """W^T W 与 I 的 Frobenius 偏差 / sqrt(d)；满秩正交旋转为 0。"""
    w = w.double()
    d = int(w.size(1))
    eye = torch.eye(d, dtype=w.dtype, device=w.device)
    return float((w.t() @ w - eye).norm() / math.sqrt(d))


def spectrum_summary(values, ranks):
    """谱摘要：top32、PR、rank99、指定 rank 处的 gap。"""
    v = values.double().clamp_min(0.0)
    sq = v.square()
    total = float(sq.sum())
    out = {
        "top": [float(t) for t in v[:32]],
        "participation_ratio": (
            float(sq.sum().square() / sq.square().sum().clamp_min(_TINY))
            if total > _TINY else None
        ),
        "rank99": (
            int((sq.cumsum(0) < 0.99 * total).sum().item() + 1)
            if total > _TINY else None
        ),
        "total_sq": total,
        "gaps": {},
    }
    for k in ranks:
        if 1 <= k < int(v.numel()) and float(v[k - 1]) > _TINY:
            out["gaps"][str(k)] = {
                "ratio": float(v[k - 1] / v[k]),
                "abs": float(v[k - 1] - v[k]),
                "rel": float((v[k - 1] - v[k]) / v[0].clamp_min(_TINY)),
            }
    return out


def _paired_rows(x, y, name="cross_spectrum"):
    a = torch.as_tensor(x).detach().double()
    b = torch.as_tensor(y).detach().double()
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0]:
        raise ValueError(
            f"{name} 需要同一 N 的 [N,d] 两模态行，得到 {tuple(a.shape)} / {tuple(b.shape)}")
    if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        raise ValueError(f"{name} 输入含非有限值")
    return a, b


def cross_spectrum(x, y, *, k=8):
    """跨模态互相关谱：中心化 + 逐列单位化后 ``X^T Y`` 的奇异值。

    逐列单位化让每个特征维权重相同，因此谱反映**配对特异**的跨模态方向，
    而不是某一侧的尺度。零方差列被丢弃（不参与谱）。返回值降序截断到 ``k``。
    """
    a, b = _paired_rows(x, y)
    a = a - a.mean(dim=0, keepdim=True)
    b = b - b.mean(dim=0, keepdim=True)
    na = a.norm(dim=0, keepdim=True)
    nb = b.norm(dim=0, keepdim=True)
    a = a[:, na[0] > _TINY] / na[:, na[0] > _TINY].clamp_min(_TINY)
    b = b[:, nb[0] > _TINY] / nb[:, nb[0] > _TINY].clamp_min(_TINY)
    if a.shape[1] == 0 or b.shape[1] == 0:
        raise ValueError("cross_spectrum: 两模态都有零方差列，无法计算")
    s = torch.linalg.svdvals(a.t() @ b)
    return s[:min(int(k), int(s.numel()))]


def cross_spectrum_null(x, y, *, k=8, permutations=200, seed=0, quantile=0.95,
                        alpha=0.05, effect_ratio=2.0):
    """行置换零分布：保持各自边缘分布、只破坏配对。

    同时报告两类判据，二者不可互相替代：

    * ``shared_rank``：逐方向置换 p 值 + Bonferroni（``alpha/k``）。在 n≫1、
      d 中等时置换 null 很窄，任何微弱配对结构都会显著，因此它回答“是否相关”，
      **不回答“效应量是否够用”**。
    * ``effect_rank``：``s_k / null_quantile_k >= effect_ratio`` 的方向数。
      它回答“有多少方向的共享强度值得据此定帧/检索”。

    只看 ``shared_rank`` 会把 1.1× 的噪声级方向也算成共享维；只看 ratio 会丢掉
    “哪些方向确实非零”。报告必须两者并列，并附 split-half 迁移。

    **阈值边界（实测）**：``effect_ratio=2`` 是经验值，对“弱第二维”会漏检——
    合成数据（n=2000、d=768、真值 2 维共享、噪声 0.6）给出 ratio ≈ [2.12, 1.94, 0.93]，
    即真值 2 维却被判为 ``effect_rank=1``。因此**判定“某一组是否比另一组多一个维度”
    必须用同 n 对照的相对差**（含打乱分组对照），不能只依赖绝对阈值。
    """
    a, b = _paired_rows(x, y, "cross_spectrum_null")
    n = int(a.shape[0])
    obs = cross_spectrum(a, b, k=k)
    kk = int(obs.numel())
    if int(permutations) + 1 < math.ceil(kk / float(alpha)):
        raise ValueError(
            f"permutations={permutations} 太小：Bonferroni 阈值 {alpha}/{kk} 需要 "
            f"至少 {math.ceil(kk / float(alpha)) - 1} 次置换才能达到最小 p 值")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    draws = []
    for _ in range(int(permutations)):
        perm = torch.randperm(n, generator=gen)
        draws.append(cross_spectrum(a, b[perm], k=k))
    stacked = torch.stack(draws)
    null_mean = stacked.mean(dim=0)
    null_q = stacked.quantile(float(quantile), dim=0)
    ratio = obs / null_q.clamp_min(_TINY)
    pvals = []
    for idx in range(kk):
        ge = int((stacked[:, idx] >= obs[idx]).sum().item())
        pvals.append((1.0 + ge) / (1.0 + int(permutations)))
    thresh = float(alpha) / kk
    return {
        "spectrum": [float(v) for v in obs],
        "null_mean": [float(v) for v in null_mean],
        "null_quantile": [float(v) for v in null_q],
        "ratio": [float(v) for v in ratio],
        "p_values": pvals,
        "alpha": float(alpha),
        "bonferroni_threshold": thresh,
        "shared_rank": int(sum(1 for p in pvals if p <= thresh)),
        "effect_ratio_threshold": float(effect_ratio),
        "effect_rank": int((ratio >= float(effect_ratio)).sum().item()),
        "count_above_null_quantile": int((obs > null_q).sum().item()),
        "permutations": int(permutations),
        "quantile": float(quantile),
        "n": n,
    }


def split_half_transfer(x, y, *, repeats=8, seed=0, ridge=1e-6):
    """半行拟合正交 Procrustes 帧、另半行测配对 top-1（真实 vs 换配）。

    帧只能在一个半行上估计，另一半完全留出，因此不受 in-sample 过拟合污染。
    ``shuffled`` 用同一帧但打乱留出行的文本顺序，作为换配零分布。
    返回 ``real``/``shuffled`` 的均值与 ``ratio = real / chance``。
    """
    from dev.common.memguard import guard_matrix

    a, b = _paired_rows(x, y, "split_half_transfer")
    n = int(a.shape[0])
    half = n // 2
    if half < 2:
        raise ValueError("split_half_transfer 需要 N>=4")
    guard_matrix(half, half, 8, "split_half_transfer 每折的 [half,half] 相似度")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    real, shuf = [], []
    for _ in range(int(repeats)):
        perm = torch.randperm(n, generator=gen)
        ia, ib = perm[:half], perm[half: half * 2]
        xa, ya = a[ia], b[ia]
        xb, yb = a[ib], b[ib]
        mxa, mya = xa.mean(0), ya.mean(0)
        cxy = (xa - mxa).t() @ (ya - mya) / float(half)
        w, _r, _s = orthogonal_procrustes(cxy, min(xa.shape[1], ya.shape[1]))
        xb_c = xb - mxa
        yb_c = yb - mya
        sim = (xb_c @ w) @ yb_c.t()
        truth = torch.arange(ib.numel())
        real.append(float((sim.argmax(1) == truth).double().mean()))
        sp = torch.randperm(ib.numel(), generator=gen)
        shuf.append(float((sim.argmax(1) == sp).double().mean()))
    chance = 1.0 / float(half)
    mr = sum(real) / len(real)
    ms = sum(shuf) / len(shuf)
    return {
        "real_top1": mr,
        "shuffled_top1": ms,
        "chance": chance,
        "ratio": mr / chance,
        "excess_over_shuffled": mr - ms,
        "repeats": int(repeats),
        "half": int(half),
    }

