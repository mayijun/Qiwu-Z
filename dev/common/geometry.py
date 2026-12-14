"""只读几何审计原语：谱/PR 口径、shrinkage、流形三量与跨模态关系。

这些函数只做有限样本描述统计，不把统计零集解释成训练收敛或语义对齐证明。
所有入口接受任意 ``[N, d]`` 特征；调用方负责说明行是样本、token 还是 pooled。
"""

from __future__ import annotations

import math
import re
from collections import Counter

import torch
import torch.nn.functional as F

from dev.common.memguard import guard_matrix

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "can", "will",
    "just", "should", "now", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "this", "that",
    "these", "those", "i", "you", "he", "she", "it", "we", "they", "them",
    "his", "her", "its", "our", "their", "what", "which", "who", "whom",
    "as", "also", "one", "two", "three", "several", "many", "much", "new",
}


def _float64(x: torch.Tensor) -> torch.Tensor:
    return x.detach().to(dtype=torch.float64, device="cpu")


def _safe_div(a: float, b: float, eps: float = 1e-12) -> float:
    return float(a / max(b, eps))


def spectrum_report(
    x: torch.Tensor,
    *,
    center: bool = True,
    n_eff: float | None = None,
    shrink: float = 0.0,
    topk: tuple[int, ...] = (1, 5, 10, 32),
    eps: float = 1e-12,
) -> dict:
    """对 ``[N, d]`` 行做协方差谱审计。

    ``center=True`` 使用中心化协方差；``False`` 使用未中心化二阶矩（含均值）。
    与训练日志的 ``C/n`` 口径一致，``n`` 是实际行数，不是独立样本数。
    ``shrink`` 把协方差向 ``trace/d * I`` 收缩，用于检查小样本尾部稳定性；
    它改变谱，不能据此声称反塌缩有效。
    """
    z = _float64(x)
    if z.ndim != 2:
        raise ValueError(f"spectrum_report 需要 [N,d]，得到 {tuple(z.shape)}")
    n, d = z.shape
    if n < 2 or d < 1:
        return {"valid": False, "n": n, "d": d, "reason": "N_LT_2_OR_EMPTY"}
    if not bool(torch.isfinite(z).all()):
        return {"valid": False, "n": n, "d": d, "reason": "NON_FINITE"}
    if center:
        z = z - z.mean(dim=0, keepdim=True)
    # d > n 时用 Gram 矩阵取同一组非零特征值，避免构造 d×d 协方差（可为数十 GB）。
    if d > n:
        gram = z @ z.t() / float(n)
        gram = 0.5 * (gram + gram.t())
        trace = float(gram.trace())
        if trace <= eps:
            return {"valid": False, "n": n, "d": d, "reason": "ZERO_TRACE"}
        lam = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    else:
        cov = z.t() @ z / float(n)
        cov = 0.5 * (cov + cov.t())
        trace = float(cov.trace())
        if trace <= eps:
            return {"valid": False, "n": n, "d": d, "reason": "ZERO_TRACE"}
        lam = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    if shrink > 0.0:
        # 向 trace/d * I 收缩：在谱上等价于对每个特征值做同一凸组合。
        lam = (1.0 - float(shrink)) * lam + float(shrink) * (trace / d)
    total = float(lam.sum())
    frob = float(lam.square().sum())
    pr = total * total / max(frob, eps)
    rank_cap = min(n - 1, d) if center else min(n, d)
    top = lam.flip(0)
    rank99 = int((top.cumsum(0) < 0.99 * total).sum().item() + 1)
    out = {
        "valid": True,
        "n": n,
        "d": d,
        "n_eff": None if n_eff is None else float(n_eff),
        "center": bool(center),
        "shrink": float(shrink),
        # d>n 时只拿到 Gram 的非零谱，shrink 作用于这些非零特征值；
        # 不是完整 d×d 协方差的 shrinkage，报告时必须带上该口径。
        "spectrum_scope": "gram_nonzero" if d > n else "full",
        "rank_cap": int(rank_cap),
        "trace": total,
        "trace_per_dim": total / d,
        "participation_ratio": pr,
        "pr_over_d": pr / d,
        "pr_over_rank_cap": pr / max(rank_cap, 1),
        "top1_energy": float(top[0] / total),
        "rank99": min(rank99, d),
        "min_eigenvalue": float(lam[0]),
        "condition_number": float(lam[-1] / lam[0].clamp_min(eps)),
    }
    for k in topk:
        if 0 < int(k) <= min(d, top.numel()):
            out[f"top{int(k)}_energy"] = float(top[:int(k)].sum() / total)
    if top.numel() > 32:
        out["tail_after32_over_trace"] = float(top[32:].sum() / total)
    return out


def geometry_audit(
    x: torch.Tensor,
    *,
    n_eff: float | None = None,
    shrink_grid: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.4),
) -> dict:
    """同一批行的三种口径 + shrinkage 敏感性。

    三种口径分别是：未中心化二阶矩、中心化协方差、逐行 L2 归一化后的中心化协方差。
    若行本身已在球面上，第三种才是与余弦读出匹配的几何。
    """
    z = _float64(x)
    if z.ndim != 2:
        raise ValueError(f"geometry_audit 需要 [N,d]，得到 {tuple(z.shape)}")
    mean = z.mean(dim=0, keepdim=True)
    centered = z - mean
    norm = z.norm(dim=1)
    energy = float(z.square().sum(dim=1).mean())
    unit = F.normalize(z, dim=-1, eps=1e-12)
    out = {
        "n": int(z.shape[0]),
        "d": int(z.shape[1]),
        "mean_norm": float(mean.norm()),
        "rms": float(z.square().mean().sqrt()),
        "mean_energy_fraction": _safe_div(float(mean.square().sum()), energy),
        "row_norm_mean": float(norm.mean()),
        "row_norm_std": float(norm.std(unbiased=False)),
        "views": {
            "raw_second_moment": spectrum_report(z, center=False, n_eff=n_eff),
            "centered_covariance": spectrum_report(z, center=True, n_eff=n_eff),
            "l2_normalized_centered": spectrum_report(unit, center=True, n_eff=n_eff),
        },
        "shrinkage": [
            spectrum_report(z, center=True, n_eff=n_eff, shrink=float(s))
            for s in shrink_grid
        ],
    }
    # 中心化行与单位球面行的秩能力不同：球面上 PR 受行数/维数约束更紧。
    out["centered_trace"] = out["views"]["centered_covariance"].get("trace")
    out["normalized_trace"] = out["views"]["l2_normalized_centered"].get("trace")
    return out


def pairwise_cosine(x: torch.Tensor, y: torch.Tensor | None = None,
                    *, center: bool = False) -> torch.Tensor:
    """返回 ``[N, M]`` 余弦矩阵；``center=True`` 先减各自均值。"""
    a = _float64(x)
    b = a if y is None else _float64(y)
    if center:
        a = a - a.mean(dim=0, keepdim=True)
        b = b - b.mean(dim=0, keepdim=True)
    a = F.normalize(a, dim=-1, eps=1e-12)
    b = F.normalize(b, dim=-1, eps=1e-12)
    guard_matrix(a.size(0), b.size(0), 8, "pairwise_cosine 的 [N,M] float64 余弦矩阵")
    return a @ b.t()


def _rankdata(v: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(v)
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(v.numel(), dtype=torch.float64)
    return ranks


def rsa(x: torch.Tensor, y: torch.Tensor, *, center: bool = False) -> dict:
    """两组配对行的二阶关系一致性（RSA）。

    对 ``i<j`` 的成对余弦做 Pearson / Spearman；对角线不参与。
    它衡量“关系几何”是否保留，不衡量语义或信息量。
    """
    c1 = pairwise_cosine(x, center=center)
    c2 = pairwise_cosine(y, center=center)
    n = c1.size(0)
    if n < 3:
        return {"valid": False, "n": n}
    guard_matrix(n, n, 16, "rsa 的上三角索引与两组成对取值")
    idx = torch.triu_indices(n, n, offset=1)
    a = c1[idx[0], idx[1]]
    b = c2[idx[0], idx[1]]
    a = a - a.mean()
    b = b - b.mean()
    pearson = float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12))
    ra, rb = _rankdata(a), _rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    spearman = float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp_min(1e-12))
    return {"valid": True, "n": n, "pairs": int(idx.size(1)),
            "pearson": pearson, "spearman": spearman}


def retrieval_top1(x: torch.Tensor, y: torch.Tensor, *,
                   center: bool = False, exclude_diagonal: bool = True) -> dict:
    """配对检索：第 i 个 x 是否检索到第 i 个 y。

    ``exclude_diagonal=True`` 时只在非对角候选中排序（机会 = 1/(N-1)）；
    否则允许自匹配（机会 = 1/N）。两种都报告，避免把自匹配当能力。
    """
    c = pairwise_cosine(x, y, center=center)
    n = c.size(0)
    if n < 2:
        return {"valid": False, "n": n}
    out = {"valid": True, "n": n}
    for name, matrix in (("with_self", c), ("without_self", c.clone())):
        if name == "without_self":
            matrix.fill_diagonal_(float("-inf"))
        top = matrix.argmax(dim=1)
        hit = float((top == torch.arange(n)).float().mean())
        ranks = (matrix > matrix.gather(1, torch.arange(n).unsqueeze(1))).sum(1) + 1
        mrr = float((1.0 / ranks.double()).mean())
        out[name] = {"top1": hit, "mrr": mrr,
                     "chance": 1.0 / (n - 1 if name == "without_self" else n)}
    return out


def caption_word_labels(captions: list[str], *, min_df: int = 12,
                        max_df: float = 0.5, top_words: int = 40) -> tuple[list[str], torch.Tensor]:
    """从 caption 词频构造弱类标签（仅用于只读几何审计）。

    这不是金标类：它只说明“该词是否出现在 caption 中”。返回 ``[N, K]`` bool。
    """
    docs = []
    for text in captions:
        words = [w for w in re.findall(r"[a-z]{3,}", str(text).lower())
                 if w not in STOPWORDS]
        docs.append(words)
    n = len(docs)
    df = Counter()
    for words in docs:
        df.update(set(words))
    upper = max(1, int(max_df * n))
    keep = [w for w, c in df.items() if min_df <= c <= upper]
    keep.sort(key=lambda w: (-df[w], w))
    names = keep[:top_words]
    membership = torch.zeros(n, len(names), dtype=torch.bool)
    for i, words in enumerate(docs):
        s = set(words)
        for k, w in enumerate(names):
            membership[i, k] = w in s
    return names, membership


def _auc(scores: torch.Tensor, positive: torch.Tensor) -> float | None:
    pos = scores[positive]
    neg = scores[~positive]
    if pos.numel() == 0 or neg.numel() == 0:
        return None
    ranks = _rankdata(torch.cat([pos, neg]))
    n_pos, n_neg = pos.numel(), neg.numel()
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def manifold_audit(x: torch.Tensor, membership: torch.Tensor, names: list[str],
                   *, min_samples: int = 12, folds: int = 4, ridge: float = 1e-2,
                   seed: int = 0) -> dict:
    """流形容量的可测三量 + 线性可分性代理。

    对每个弱类（word presence）计算类内流形的 PR 维数、半径（相对全局 rms），
    再汇总类均值之间的相关。``ridge_macro_auc`` 是 one-vs-rest 线性读出在
    held-out 折上的宏平均 AUC，只作可分性代理，不是 Chung–Cohen 的容量解。
    """
    z = _float64(x)
    m = membership
    if m.dtype != torch.bool:
        m = m.bool()
    n, d = z.shape
    if n < 2 * folds:
        return {"valid": False, "reason": "N_LT_2_FOLDS", "n": n}
    global_mean = z.mean(dim=0, keepdim=True)
    # 用整行范数的 rms 作尺度，避免把逐分量 rms 当成半径基准（差 sqrt(d)）。
    global_rms = float(z.square().sum(dim=1).mean().sqrt().clamp_min(1e-12))
    classes = []
    means = []
    kept_names = []
    for k, name in enumerate(names):
        idx = m[:, k]
        n_c = int(idx.sum())
        if n_c < min_samples:
            continue
        xc = z[idx]
        mu = xc.mean(dim=0, keepdim=True)
        xx = xc - mu
        cov = xx.t() @ xx / max(n_c, 1)
        lam = torch.linalg.eigvalsh(0.5 * (cov + cov.t())).clamp_min(0.0)
        total = float(lam.sum())
        frob = float(lam.square().sum())
        pr = total * total / max(frob, 1e-12)
        top = lam.flip(0)
        rank99 = int((top.cumsum(0) < 0.99 * total).sum().item() + 1) if total > 0 else 0
        radius = float((xc - mu).square().sum(dim=1).mean().sqrt())
        classes.append({
            "name": name,
            "n": n_c,
            "dim_pr": pr,
            "dim_rank99": min(rank99, d),
            "radius": radius,
            "radius_over_global_rms": radius / global_rms,
            "mean_norm_over_global_rms": float(mu.norm()) / global_rms,
        })
        means.append((mu - global_mean).squeeze(0))
        kept_names.append(name)
    if len(classes) >= 2:
        M = torch.stack(means)
        Mn = F.normalize(M, dim=-1, eps=1e-12)
        corr = Mn @ Mn.t()
        off = corr[~torch.eye(corr.size(0), dtype=torch.bool)]
        inter_corr = float(off.mean())
        inter_abs = float(off.abs().mean())
    else:
        inter_corr = inter_abs = None

    # one-vs-rest ridge 的 held-out AUC（线性可分性代理）。
    g = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(n, generator=g)
    fold_ids = torch.empty(n, dtype=torch.long)
    fold_ids[perm] = torch.arange(n) % int(folds)
    aucs = []
    for f in range(int(folds)):
        te = fold_ids == f
        tr = ~te
        if int(tr.sum()) < 2 or int(te.sum()) < 2:
            continue
        mu = z[tr].mean(dim=0, keepdim=True)
        xtr = z[tr] - mu
        xte = z[te] - mu
        ytr = m[tr].double()
        gram = xtr.t() @ xtr + float(ridge) * torch.eye(d, dtype=z.dtype)
        w = torch.linalg.solve(gram, xtr.t() @ ytr)
        scores = xte @ w
        for k in range(m.size(1)):
            a = _auc(scores[:, k], m[te, k])
            if a is not None:
                aucs.append(a)
    return {
        "valid": True,
        "n": n,
        "d": d,
        "classes": classes,
        "n_classes": len(classes),
        "mean_dim_pr": float(sum(c["dim_pr"] for c in classes) / max(len(classes), 1)),
        "mean_dim_rank99": float(sum(c["dim_rank99"] for c in classes) / max(len(classes), 1)),
        "mean_radius_over_global_rms": float(
            sum(c["radius_over_global_rms"] for c in classes) / max(len(classes), 1)),
        "inter_class_corr_signed": inter_corr,
        "inter_class_corr_abs": inter_abs,
        "ridge_macro_auc": float(sum(aucs) / len(aucs)) if aucs else None,
        "ridge_auc_folds": len(aucs),
        "scope": "word-presence weak labels; dimension/radius/correlation are inputs to manifold capacity, not the solved capacity",
    }
