'只读几何审计原语：谱/PR 口径、shrinkage、联合塌缩类型学、流形三量与跨模态关系。\n\n这些函数只做有限样本描述统计，不把统计零集解释成训练收敛或语义对齐证明。\nPR/rank99 是尺度不变的谱形状读数：低 PR 既不单独证明“好塌缩”，高 PR 也不\n证明信息保留；需要与正能量/迹守卫、held-out 线性可解码 R² 等联合判读。\n所有入口接受任意 ``[N, d]`` 特征；调用方负责说明行是样本、token 还是 pooled。\n'
from __future__ import annotations

import math
import re
from collections import Counter

import torch
import torch.nn.functional as F

from dev.common.memguard import guard_matrix

STOPWORDS = {'a', 'an', 'the', 'and', 'or', 'but', 'if', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 'can', 'will', 'just', 'should', 'now', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'them', 'his', 'her', 'its', 'our', 'their', 'what', 'which', 'who', 'whom', 'as', 'also', 'one', 'two', 'three', 'several', 'many', 'much', 'new'}

COLLAPSE_TYPOLOGY_CODES = (
    'GOOD_GEOMETRY_COLLAPSE',
    'BAD_CONSTANT_COLLAPSE',
    'BAD_NOISE_HIGH_PR',
    'UNRESOLVED',
    'INVALID_LOW_N',
    'INVALID_ZERO_TRACE',
    'DEGENERATE',
)


def _float64(x: torch.Tensor) -> torch.Tensor:
    return x.detach().to(dtype=torch.float64, device='cpu')


def _safe_div(a: float, b: float, eps: float = 1e-12) -> float:
    return float(a / max(b, eps))


def _degeneracy_markers(n: int, d: int, rank_cap: int, n_eff: float | None) -> dict:
    n_eff_val = None if n_eff is None else float(n_eff)
    return {
        'n_lt_2': bool(n < 2),
        'n_le_2': bool(n <= 2),
        'n_lt_d': bool(n < d),
        'rank_cap_lt_d': bool(rank_cap < d),
        'n_eff_lt_2': None if n_eff_val is None else bool(n_eff_val < 2.0),
        'n_eff_lt_n': None if n_eff_val is None else bool(n_eff_val < float(n)),
        'n_eff_le_rank_cap': None if n_eff_val is None else bool(n_eff_val <= float(rank_cap)),
    }


def _summarize_eigs(
    lam_raw: torch.Tensor,
    lam_used: torch.Tensor,
    *,
    d: int,
    trace_raw: float,
    psd_rtol: float,
    eps: float,
    rank_cap: int | None = None,
) -> dict:
    """由原始特征值（可能含数值负值）与用于统计的特征值（clamp/shrink 后）生成谱字段。"""
    lam_raw = lam_raw.detach().double().reshape(-1)
    lam_used = lam_used.detach().double().reshape(-1)
    total = float(lam_used.sum())
    frob = float(lam_used.square().sum())
    frob_raw = float(lam_raw.square().sum())
    if not math.isfinite(total) or not math.isfinite(frob) or total <= eps or frob <= eps:
        return {'valid': False, 'd': int(d), 'reason': 'ZERO_TRACE', 'trace_raw': float(trace_raw), 'frobenius_sq': frob_raw}
    pr = total * total / max(frob, eps)
    top = lam_used.flip(0)
    rank99 = min(int((top.cumsum(0) < 0.99 * total).sum().item() + 1), int(d))
    spec_scale = max(float(lam_raw.abs().max()) if lam_raw.numel() else eps, eps)
    psd_tol = float(psd_rtol) * spec_scale
    neg_count = int((lam_raw < 0.0).sum().item())
    neg_mass = float((-lam_raw.clamp_max(0.0)).sum())
    abs_mass = float(lam_raw.abs().sum())
    out = {
        'valid': True,
        'd': int(d),
        'trace': total,
        'trace_raw': float(trace_raw),
        'trace_per_dim': total / max(int(d), 1),
        'frobenius_sq': frob,
        'frobenius_sq_raw': frob_raw,
        'participation_ratio': float(pr),
        'pr_over_d': float(pr / max(int(d), 1)),
        'top1_energy': float(top[0] / total),
        'rank99': rank99,
        'min_eigenvalue': float(lam_raw[0]),
        'min_eigenvalue_raw': float(lam_raw[0]),
        'min_eigenvalue_clamped': float(lam_raw.clamp_min(0.0)[0]),
        'min_eigenvalue_over_spectral_scale': float(lam_raw[0] / spec_scale),
        'condition_number': float(lam_raw.clamp_min(0.0)[-1] / lam_raw.clamp_min(0.0)[0].clamp_min(eps)),
        'negative_eigenvalues': neg_count,
        'negative_mass': neg_mass,
        'negative_mass_over_abs_spectral_mass': float(neg_mass / max(abs_mass, eps)),
        'psd_tolerance': float(psd_tol),
        'psd_negative_count': neg_count,
        'psd_negative_count_above_tolerance': int((lam_raw < -psd_tol).sum().item()),
    }
    if rank_cap is not None:
        out['rank_cap'] = int(rank_cap)
        out['pr_over_rank_cap'] = float(pr / max(int(rank_cap), 1))
    return out


def spectrum_report(
    x: torch.Tensor,
    *,
    center: bool = True,
    n_eff: float | None = None,
    shrink: float = 0.0,
    topk: tuple[int, ...] = (1, 5, 10, 32),
    eps: float = 1e-12,
    trace_rtol: float = 1e-12,
    psd_rtol: float = 1e-6,
) -> dict:
    """中心化/未中心化协方差的谱摘要，显式报告原始最小特征值与负质量。

    ``trace_rtol`` 是相对守卫：中心化迹低于 ``trace_rtol * raw_energy`` 时视为
    数值退化（``TRACE_BELOW_RELATIVE_TOL``），不把相对舍入噪声当作有效谱形状。
    统计分母固定为 ``n``（与 §2.2.346 说明一致）；``min_eigenvalue`` 为原始值，
    clamp 后的值见 ``min_eigenvalue_clamped``。
    """
    z = _float64(x)
    if z.ndim != 2:
        raise ValueError(f'spectrum_report 需要 [N,d]，得到 {tuple(z.shape)}')
    n, d = int(z.shape[0]), int(z.shape[1])
    if n < 2 or d < 1:
        return {'valid': False, 'n': n, 'd': d, 'reason': 'N_LT_2_OR_EMPTY'}
    if not bool(torch.isfinite(z).all()):
        return {'valid': False, 'n': n, 'd': d, 'reason': 'NON_FINITE'}
    raw_energy = float(z.square().sum(dim=1).mean())
    if center:
        z = z - z.mean(dim=0, keepdim=True)
    if d > n:
        matrix = z @ z.t() / float(n)
        spectrum_scope = 'gram_nonzero'
    else:
        matrix = z.t() @ z / float(n)
        spectrum_scope = 'full'
    matrix = 0.5 * (matrix + matrix.t())
    trace_raw = float(matrix.diagonal().sum())
    if trace_raw <= eps:
        return {
            'valid': False, 'n': n, 'd': d, 'reason': 'ZERO_TRACE',
            'trace_raw': trace_raw, 'raw_energy': raw_energy, 'center': bool(center), 'shrink': float(shrink),
        }
    if center and float(trace_rtol) > 0.0 and raw_energy > eps and trace_raw <= float(trace_rtol) * raw_energy:
        return {
            'valid': False, 'n': n, 'd': d, 'reason': 'TRACE_BELOW_RELATIVE_TOL',
            'trace_raw': trace_raw, 'raw_energy': raw_energy,
            'trace_over_raw_energy': float(trace_raw / max(raw_energy, eps)),
            'center': bool(center), 'shrink': float(shrink),
        }
    lam_raw = torch.linalg.eigvalsh(matrix)
    lam_clamped = lam_raw.clamp_min(0.0)
    if float(shrink) > 0.0:
        lam_used = (1.0 - float(shrink)) * lam_clamped + float(shrink) * (trace_raw / float(d))
    else:
        lam_used = lam_clamped
    rank_cap = min(n - 1, d) if center else min(n, d)
    out = _summarize_eigs(
        lam_raw, lam_used, d=d, trace_raw=trace_raw,
        psd_rtol=psd_rtol, eps=eps, rank_cap=rank_cap,
    )
    if not out.get('valid'):
        out.update({'n': n, 'd': d, 'center': bool(center), 'shrink': float(shrink)})
        return out
    n_eff_val = None if n_eff is None else float(n_eff)
    out.update({
        'n': n,
        'n_eff': n_eff_val,
        'n_eff_over_n': None if n_eff_val is None else float(n_eff_val / max(float(n), 1.0)),
        'center': bool(center),
        'shrink': float(shrink),
        'spectrum_scope': spectrum_scope,
        'raw_energy': raw_energy,
        'trace_over_raw_energy': float(trace_raw / max(raw_energy, eps)) if raw_energy > eps else None,
        'degeneracy': _degeneracy_markers(n, d, rank_cap, n_eff_val),
    })
    top = lam_used.flip(0)
    total = float(out['trace'])
    for k in topk:
        if 0 < int(k) <= min(d, top.numel()):
            out[f'top{int(k)}_energy'] = float(top[:int(k)].sum() / total)
    if top.numel() > 32:
        out['tail_after32_over_trace'] = float(top[32:].sum() / total)
    return out


def spectrum_from_covariance(cov: torch.Tensor, *, psd_rtol: float = 1e-6, eps: float = 1e-12) -> dict:
    """直接对对称协方差矩阵做谱摘要（dev.common.stats 的统一入口）。"""
    b = _float64(cov)
    if b.ndim != 2 or b.shape[0] != b.shape[1]:
        raise ValueError(f'spectrum_from_covariance 需要方阵，得到 {tuple(b.shape)}')
    d = int(b.shape[0])
    if d < 1:
        return {'valid': False, 'd': d, 'reason': 'EMPTY'}
    if not bool(torch.isfinite(b).all()):
        return {'valid': False, 'd': d, 'reason': 'NON_FINITE', 'trace_raw': float('nan'), 'frobenius_sq': float('nan')}
    b = 0.5 * (b + b.t())
    trace_raw = float(b.diagonal().sum())
    frob_raw = float(b.square().sum())
    if trace_raw <= eps or frob_raw <= eps:
        return {
            'valid': False, 'd': d, 'reason': 'ZERO_TRACE',
            'trace_raw': trace_raw, 'frobenius_sq': frob_raw,
            'pr_over_d': None, 'top1_energy': None, 'rank99': None,
            'min_eigenvalue': None, 'negative_eigenvalues': None,
            'psd_negative_count': None,
        }
    lam_raw = torch.linalg.eigvalsh(b)
    ok = bool(torch.isfinite(lam_raw).all())
    if not ok:
        return {'valid': False, 'd': d, 'reason': 'NON_FINITE', 'trace_raw': trace_raw, 'frobenius_sq': frob_raw}
    return _summarize_eigs(lam_raw, lam_raw.clamp_min(0.0), d=d, trace_raw=trace_raw, psd_rtol=psd_rtol, eps=eps, rank_cap=d)


def held_out_linear_r2(
    x: torch.Tensor,
    target: torch.Tensor,
    *,
    train_frac: float = 0.5,
    ridge: float = 1e-2,
    seed: int = 0,
    min_n: int = 4,
    eps: float = 1e-12,
) -> dict:
    """held-out ridge 线性解码 R²（与 predictability_r2 的 ridge 语义一致）。

    只用训练 split 拟合 x→target 的 ridge 线性映射，在留出 split 上按
    ``1 - SSE / SStest`` 计算 R²；不是 KRR/非线性读出，也不证明因果或语义。
    ``target`` 支持 ``[N]`` 或 ``[N,k]``，多输出按总残差/总中心化平方和聚合。
    """
    z = _float64(x)
    t = _float64(target)
    if z.ndim != 2:
        raise ValueError(f'held_out_linear_r2 的 x 需要 [N,d]，得到 {tuple(z.shape)}')
    if t.ndim == 1:
        t = t.reshape(-1, 1)
    if t.ndim != 2:
        raise ValueError(f'held_out_linear_r2 的 target 需要 [N] 或 [N,k]，得到 {tuple(t.shape)}')
    n, d = int(z.shape[0]), int(z.shape[1])
    k = int(t.shape[1])
    base = {
        'valid': False, 'reason': None, 'n': n, 'd': d, 'd_target': k,
        'train_frac': float(train_frac), 'ridge': float(ridge), 'seed': int(seed),
        'r2': None,
        'scope': 'held_out_linear_ridge_r2; not KRR/nonlinear; test-split target variance',
    }
    if t.shape[0] != n:
        raise ValueError(f'held_out_linear_r2 行数不一致：x={n}, target={t.shape[0]}')
    if n < int(min_n) or n < 2 or d < 1 or k < 1:
        base.update({'reason': 'N_LT_MIN_N_OR_EMPTY', 'n_train': 0, 'n_test': 0})
        return base
    if not bool(torch.isfinite(z).all()) or not bool(torch.isfinite(t).all()):
        base.update({'reason': 'NON_FINITE', 'n_train': 0, 'n_test': 0})
        return base
    frac = float(train_frac)
    if not (0.0 < frac < 1.0):
        raise ValueError(f'train_frac 必须在 (0,1)，得到 {train_frac!r}')
    h = max(1, min(n - 1, int(math.floor(n * frac))))
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(int(seed)))
    tr = perm[:h].sort().values
    te = perm[h:].sort().values
    base.update({'n_train': int(h), 'n_test': int(n - h)})
    yte = t[te]
    yte_centered = yte - yte.mean(dim=0, keepdim=True)
    denom = float(yte_centered.square().sum())
    if denom <= eps:
        base.update({'reason': 'ZERO_TEST_TARGET_VARIANCE'})
        return base
    if float(ridge) > 0.0:
        from dev.common import predictability_r2 as _pr2
        model = _pr2.ridge_fit(z[tr], t[tr], lam=float(ridge))
        r2 = float(_pr2.ridge_r2(model, z[te], t[te]))
    else:
        xtr = z[tr]
        xm = xtr.mean(dim=0, keepdim=True)
        xc = xtr - xm
        ytr = t[tr]
        ym = ytr.mean(dim=0, keepdim=True)
        yc = ytr - ym
        w = torch.linalg.lstsq(xc, yc).solution
        pred = (z[te] - xm) @ w + ym
        resid = yte - pred
        r2 = float(1.0 - float(resid.square().sum()) / max(denom, eps))
    if not math.isfinite(r2):
        base.update({'reason': 'NON_FINITE_R2'})
        return base
    base.update({'valid': True, 'reason': None, 'r2': r2})
    return base


def _top_pc_scores(x: torch.Tensor) -> torch.Tensor | None:
    z = _float64(x)
    if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 1 or not bool(torch.isfinite(z).all()):
        return None
    z = z - z.mean(dim=0, keepdim=True)
    try:
        u, s, _vh = torch.linalg.svd(z, full_matrices=False)
    except Exception:
        return None
    if s.numel() == 0 or float(s[0]) <= 1e-12:
        return None
    scores = u[:, 0] * s[0]
    std = scores.std(unbiased=False)
    if float(std) > 1e-12:
        scores = scores / std
    return scores


def collapse_typology(
    x: torch.Tensor,
    target: torch.Tensor | None = None,
    *,
    n_eff: float | None = None,
    min_n: int = 2,
    sufficient_n: int | None = None,
    trace_eps: float = 1e-12,
    trace_rtol: float = 1e-12,
    psd_rtol: float = 1e-6,
    pr_low: float | None = None,
    r2_high: float | None = None,
    target_rank: int | None = None,
    ridge: float = 1e-2,
    train_frac: float = 0.5,
    seed: int = 0,
) -> dict:
    """联合塌缩类型学（DEV §2.2.346 的只读判据接口）。

    不做任何隐式门槛：PR/R² 阈值、最小样本数都必须由调用方显式传入；缺阈值
    时仍输出 trace/PR/held-out linear R²/order 等读数，但类型记为 ``UNRESOLVED``。
    低 PR 与低 R² 同时出现不会被判成几何塌缩；常值塌缩由绝对零迹守卫单独识别。
    """
    z = _float64(x)
    if z.ndim != 2:
        raise ValueError(f'collapse_typology 需要 [N,d]，得到 {tuple(z.shape)}')
    n, d = int(z.shape[0]), int(z.shape[1])
    spec = spectrum_report(
        z, center=True, n_eff=n_eff, topk=(),
        eps=trace_eps, trace_rtol=trace_rtol, psd_rtol=psd_rtol,
    )
    t: torch.Tensor | None = None
    target_error: str | None = None
    if target is not None:
        try:
            t = _float64(target)
            if t.ndim == 1:
                t = t.reshape(-1, 1)
            if t.ndim != 2 or int(t.shape[0]) != n:
                raise ValueError(f'target 行数需与 x 对齐：x={n}, target={tuple(t.shape)}')
        except Exception as exc:  # noqa: BLE001
            target_error = f'{type(exc).__name__}: {exc}'
            t = None
    reasons: list[str] = []
    typology: str | None = None
    if n < 2 or n < int(min_n):
        typology = 'INVALID_LOW_N'
        reasons.append('INVALID_LOW_N')
    elif not bool(torch.isfinite(z).all()):
        typology = 'DEGENERATE'
        reasons.append('NON_FINITE')
    elif not spec.get('valid') and spec.get('reason') == 'ZERO_TRACE':
        typology = 'BAD_CONSTANT_COLLAPSE'
        reasons.extend(['INVALID_ZERO_TRACE', 'BAD_CONSTANT_COLLAPSE'])
    elif not spec.get('valid') and spec.get('reason') == 'TRACE_BELOW_RELATIVE_TOL':
        typology = 'DEGENERATE'
        reasons.extend(['DEGENERATE', 'TRACE_BELOW_RELATIVE_TOL'])
    elif not spec.get('valid'):
        typology = 'DEGENERATE'
        reasons.extend(['DEGENERATE', str(spec.get('reason') or 'INVALID_SPECTRUM')])
    linear_detail: dict | None = None
    order_detail: dict | None = None
    linear_r2: float | None = None
    order: float | None = None
    if t is not None and bool(torch.isfinite(z).all()) and n >= 2:
        linear_detail = held_out_linear_r2(
            z, t, train_frac=train_frac, ridge=ridge, seed=seed,
            min_n=min(int(min_n), 2),
        )
        linear_r2 = float(linear_detail['r2']) if linear_detail.get('valid') and linear_detail.get('r2') is not None else None
        if spec.get('valid'):
            scores = _top_pc_scores(z)
            if scores is not None:
                order_detail = held_out_linear_r2(
                    scores.reshape(-1, 1), t, train_frac=train_frac, ridge=ridge, seed=seed,
                    min_n=min(int(min_n), 2),
                )
                order = float(order_detail['r2']) if order_detail.get('valid') and order_detail.get('r2') is not None else None
    if typology is None and spec.get('degeneracy', {}).get('n_eff_lt_2'):
        typology = 'DEGENERATE'
        reasons.append('N_EFF_LT_2')
    if typology is None and n_eff is not None and float(n_eff) < 2.0:
        typology = 'DEGENERATE'
        reasons.append('N_EFF_LT_2')
    if typology is None:
        if spec.get('psd_negative_count_above_tolerance', 0) > 0:
            reasons.append('NEGATIVE_EIGENVALUE_MASS')
        if target_error is not None:
            typology = 'UNRESOLVED'
            reasons.append('TARGET_ERROR')
        elif t is None:
            typology = 'UNRESOLVED'
            reasons.append('NO_TARGET')
        elif linear_detail is None or not linear_detail.get('valid'):
            typology = 'UNRESOLVED'
            reasons.append('INVALID_LINEAR_R2')
            if linear_detail is not None:
                reasons.append(str(linear_detail.get('reason') or 'LINEAR_R2_INVALID'))
        elif sufficient_n is None:
            typology = 'UNRESOLVED'
            reasons.append('MISSING_SUFFICIENT_N')
        elif n < int(sufficient_n):
            typology = 'INVALID_LOW_N'
            reasons.append('INSUFFICIENT_N')
        else:
            pr_threshold = pr_low if pr_low is not None else (float(target_rank) if target_rank is not None else None)
            if pr_threshold is None:
                typology = 'UNRESOLVED'
                reasons.append('MISSING_PR_THRESHOLD')
            elif r2_high is None:
                typology = 'UNRESOLVED'
                reasons.append('MISSING_R2_THRESHOLD')
            else:
                pr_val = float(spec['participation_ratio'])
                r2_val = float(linear_r2)  # type: ignore[arg-type]
                low_pr = pr_val <= float(pr_threshold)
                high_r2 = r2_val >= float(r2_high)
                if low_pr and high_r2:
                    typology = 'GOOD_GEOMETRY_COLLAPSE'
                    reasons.append('LOW_PR_HIGH_R2')
                elif (not low_pr) and (not high_r2):
                    typology = 'BAD_NOISE_HIGH_PR'
                    reasons.append('HIGH_PR_LOW_R2')
                else:
                    typology = 'UNRESOLVED'
                    reasons.append('UNCLASSIFIED')
    pr_threshold_used = pr_low if pr_low is not None else (float(target_rank) if target_rank is not None else None)
    reason_codes = list(dict.fromkeys(reasons))
    return {
        'valid': bool(spec.get('valid')),
        'n': n,
        'd': d,
        'n_eff': None if n_eff is None else float(n_eff),
        'typology': typology or 'UNRESOLVED',
        'reason_codes': reason_codes,
        'trace': spec.get('trace'),
        'trace_raw': spec.get('trace_raw'),
        'participation_ratio': spec.get('participation_ratio'),
        'pr_over_d': spec.get('pr_over_d'),
        'pr_threshold_used': pr_threshold_used,
        'target_rank': None if target_rank is None else int(target_rank),
        'linear_r2': linear_r2,
        'order': order,
        'linear_r2_detail': linear_detail,
        'order_detail': order_detail,
        'target_error': target_error,
        'constant_collapse': bool(typology == 'BAD_CONSTANT_COLLAPSE'),
        'spectrum': spec,
        'thresholds': {
            'min_n': int(min_n),
            'sufficient_n': None if sufficient_n is None else int(sufficient_n),
            'pr_low': None if pr_low is None else float(pr_low),
            'r2_high': None if r2_high is None else float(r2_high),
            'target_rank': None if target_rank is None else int(target_rank),
            'trace_eps': float(trace_eps),
            'trace_rtol': float(trace_rtol),
            'psd_rtol': float(psd_rtol),
            'ridge': float(ridge),
            'train_frac': float(train_frac),
            'seed': int(seed),
        },
        'boundary': 'finite-sample descriptive typology; PR/rank shape alone never proves health or information; held-out linear ridge R2 is not KRR/nonlinear; thresholds must be pre-registered',
    }


def geometry_audit(
    x: torch.Tensor,
    *,
    n_eff: float | None = None,
    shrink_grid: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.4),
    target: torch.Tensor | None = None,
    min_n: int = 2,
    sufficient_n: int | None = None,
    trace_eps: float = 1e-12,
    trace_rtol: float = 1e-12,
    psd_rtol: float = 1e-6,
    pr_low: float | None = None,
    r2_high: float | None = None,
    target_rank: int | None = None,
    ridge: float = 1e-2,
    train_frac: float = 0.5,
    seed: int = 0,
) -> dict:
    z = _float64(x)
    if z.ndim != 2:
        raise ValueError(f'geometry_audit 需要 [N,d]，得到 {tuple(z.shape)}')
    mean = z.mean(dim=0, keepdim=True)
    norm = z.norm(dim=1)
    energy = float(z.square().sum(dim=1).mean()) if z.numel() > 0 else 0.0
    unit = F.normalize(z, dim=-1, eps=1e-12)
    spec_kwargs = {'n_eff': n_eff, 'eps': trace_eps, 'trace_rtol': trace_rtol, 'psd_rtol': psd_rtol}
    out = {
        'n': int(z.shape[0]),
        'd': int(z.shape[1]),
        'mean_norm': float(mean.norm()) if z.numel() > 0 else None,
        'rms': float(z.square().mean().sqrt()) if z.numel() > 0 else None,
        'mean_energy_fraction': _safe_div(float(mean.square().sum()), energy),
        'row_norm_mean': float(norm.mean()) if norm.numel() > 0 else None,
        'row_norm_std': float(norm.std(unbiased=False)) if norm.numel() > 0 else None,
        'views': {
            'raw_second_moment': spectrum_report(z, center=False, **spec_kwargs),
            'centered_covariance': spectrum_report(z, center=True, **spec_kwargs),
            'l2_normalized_centered': spectrum_report(unit, center=True, **spec_kwargs),
        },
        'shrinkage': [
            spectrum_report(z, center=True, shrink=float(s), **spec_kwargs)
            for s in shrink_grid
        ],
    }
    out['centered_trace'] = out['views']['centered_covariance'].get('trace')
    out['normalized_trace'] = out['views']['l2_normalized_centered'].get('trace')
    typology = collapse_typology(
        z, target, n_eff=n_eff, min_n=min_n, sufficient_n=sufficient_n,
        trace_eps=trace_eps, trace_rtol=trace_rtol, psd_rtol=psd_rtol,
        pr_low=pr_low, r2_high=r2_high, target_rank=target_rank,
        ridge=ridge, train_frac=train_frac, seed=seed,
    )
    out['collapse_typology'] = typology
    out['trace'] = out['centered_trace']
    out['linear_r2'] = typology.get('linear_r2')
    out['order'] = typology.get('order')
    out['typology'] = typology.get('typology')
    return out


def pairwise_cosine(x: torch.Tensor, y: torch.Tensor | None = None, *, center: bool = False) -> torch.Tensor:
    a = _float64(x)
    b = a if y is None else _float64(y)
    if center:
        a = a - a.mean(dim=0, keepdim=True)
        b = b - b.mean(dim=0, keepdim=True)
    a = F.normalize(a, dim=-1, eps=1e-12)
    b = F.normalize(b, dim=-1, eps=1e-12)
    guard_matrix(a.size(0), b.size(0), 8, 'pairwise_cosine 的 [N,M] float64 余弦矩阵')
    return a @ b.t()


def _rankdata(v: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(v)
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(v.numel(), dtype=torch.float64)
    return ranks


def rsa(x: torch.Tensor, y: torch.Tensor, *, center: bool = False) -> dict:
    c1 = pairwise_cosine(x, center=center)
    c2 = pairwise_cosine(y, center=center)
    n = c1.size(0)
    if n < 3:
        return {'valid': False, 'n': n}
    guard_matrix(n, n, 16, 'rsa 的上三角索引与两组成对取值')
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
    return {'valid': True, 'n': n, 'pairs': int(idx.size(1)), 'pearson': pearson, 'spearman': spearman}


def retrieval_top1(x: torch.Tensor, y: torch.Tensor, *, center: bool = False, exclude_diagonal: bool = True) -> dict:
    c = pairwise_cosine(x, y, center=center)
    n = c.size(0)
    if n < 2:
        return {'valid': False, 'n': n}
    out = {'valid': True, 'n': n}
    for name, matrix in (('with_self', c), ('without_self', c.clone())):
        if name == 'without_self':
            matrix.fill_diagonal_(float('-inf'))
        top = matrix.argmax(dim=1)
        hit = float((top == torch.arange(n)).float().mean())
        ranks = (matrix > matrix.gather(1, torch.arange(n).unsqueeze(1))).sum(1) + 1
        mrr = float((1.0 / ranks.double()).mean())
        out[name] = {
            'top1': hit,
            'mrr': mrr,
            'chance': 1.0 / (n - 1 if name == 'without_self' else n),
        }
    return out


def caption_word_labels(captions: list[str], *, min_df: int = 12, max_df: float = 0.5, top_words: int = 40) -> tuple[list[str], torch.Tensor]:
    docs = []
    for text in captions:
        words = [w for w in re.findall('[a-z]{3,}', str(text).lower()) if w not in STOPWORDS]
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


def manifold_audit(
    x: torch.Tensor,
    membership: torch.Tensor,
    names: list[str],
    *,
    min_samples: int = 12,
    folds: int = 4,
    ridge: float = 0.01,
    seed: int = 0,
    candidate_pr_low: float | None = None,
    candidate_auc_high: float | None = None,
    candidate_min_n: int | None = None,
) -> dict:
    z = _float64(x)
    m = membership
    if m.dtype != torch.bool:
        m = m.bool()
    n, d = z.shape
    if n < 2 * folds:
        return {'valid': False, 'reason': 'N_LT_2_FOLDS', 'n': n}
    global_mean = z.mean(dim=0, keepdim=True)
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
        spec = spectrum_report(xc, center=True, topk=())
        if spec.get('valid'):
            dim_pr = float(spec['participation_ratio'])
            dim_rank99 = int(spec['rank99'])
        else:
            dim_pr = 0.0
            dim_rank99 = 0
        radius = float((xc - mu).square().sum(dim=1).mean().sqrt())
        classes.append({
            'name': name,
            'n': n_c,
            'dim_pr': dim_pr,
            'dim_rank99': min(dim_rank99, d),
            'radius': radius,
            'radius_over_global_rms': radius / global_rms,
            'mean_norm_over_global_rms': float(mu.norm()) / global_rms,
            'centered_trace': spec.get('trace'),
            'min_eigenvalue_raw': spec.get('min_eigenvalue_raw'),
            'negative_mass': spec.get('negative_mass'),
        })
        means.append((mu - global_mean).squeeze(0))
        kept_names.append(name)
    if len(classes) >= 2:
        mat_m = torch.stack(means)
        mn = F.normalize(mat_m, dim=-1, eps=1e-12)
        corr = mn @ mn.t()
        off = corr[~torch.eye(corr.size(0), dtype=torch.bool)]
        inter_corr = float(off.mean())
        inter_abs = float(off.abs().mean())
    else:
        inter_corr = inter_abs = None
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
    mean_dim_pr = float(sum((c['dim_pr'] for c in classes)) / max(len(classes), 1))
    mean_dim_rank99 = float(sum((c['dim_rank99'] for c in classes)) / max(len(classes), 1))
    mean_radius = float(sum((c['radius_over_global_rms'] for c in classes)) / max(len(classes), 1))
    macro_auc = float(sum(aucs) / len(aucs)) if aucs else None
    candidate = {
        'evaluated': False,
        'flag': None,
        'thresholds': {
            'pr_low': None if candidate_pr_low is None else float(candidate_pr_low),
            'auc_high': None if candidate_auc_high is None else float(candidate_auc_high),
            'min_n': None if candidate_min_n is None else int(candidate_min_n),
        },
        'scope': 'weak-label word-presence held-out linear ridge AUC; NOT NC1; candidate flag is descriptive, not a gate',
    }
    if candidate_pr_low is not None and candidate_auc_high is not None and candidate_min_n is not None:
        reasons = []
        if not classes:
            reasons.append('NO_CLASSES')
        if macro_auc is None:
            reasons.append('NO_AUC')
        if n < int(candidate_min_n):
            reasons.append('LOW_N')
        low_pr = bool(classes) and mean_dim_pr <= float(candidate_pr_low)
        high_auc = macro_auc is not None and macro_auc >= float(candidate_auc_high)
        flag = bool(classes and macro_auc is not None and n >= int(candidate_min_n) and low_pr and high_auc)
        if not low_pr:
            reasons.append('PR_NOT_LOW')
        if not high_auc:
            reasons.append('AUC_NOT_HIGH')
        candidate.update({
            'evaluated': True,
            'flag': flag,
            'low_pr': low_pr,
            'high_auc': high_auc,
            'reasons': reasons,
            'observed': {'mean_dim_pr': mean_dim_pr, 'ridge_macro_auc': macro_auc, 'n': int(n)},
        })
    return {
        'valid': True,
        'n': n,
        'd': d,
        'classes': classes,
        'n_classes': len(classes),
        'mean_dim_pr': mean_dim_pr,
        'mean_dim_rank99': mean_dim_rank99,
        'mean_radius_over_global_rms': mean_radius,
        'inter_class_corr_signed': inter_corr,
        'inter_class_corr_abs': inter_abs,
        'ridge_macro_auc': macro_auc,
        'ridge_auc_folds': len(aucs),
        'candidate_readout': candidate,
        'scope': 'word-presence weak labels; dimension/radius/correlation are inputs to manifold capacity, not the solved capacity',
    }


def _feature_subspace(
    x: torch.Tensor,
    *,
    center: bool,
    rank: int | None,
    energy_threshold: float,
    eps: float,
) -> tuple[dict, torch.Tensor | None]:
    z = _float64(x)
    if z.ndim != 2:
        raise ValueError(f'主子空间输入需要 [N,d]，得到 {tuple(z.shape)}')
    n, d = z.shape
    if n < 2 or d < 1:
        return {'valid': False, 'reason': 'N_LT_2_OR_EMPTY', 'n': int(n), 'd': int(d)}, None
    if not bool(torch.isfinite(z).all()):
        return {'valid': False, 'reason': 'NON_FINITE', 'n': int(n), 'd': int(d)}, None
    if center:
        z = z - z.mean(dim=0, keepdim=True)
    trace_raw = float(z.square().sum(dim=1).mean())
    if trace_raw <= eps:
        return {'valid': False, 'reason': 'ZERO_TRACE', 'n': int(n), 'd': int(d), 'trace': trace_raw}, None
    u, s, vh = torch.linalg.svd(z, full_matrices=False)
    eigvals = s.square() / float(n)
    total = float(eigvals.sum())
    if total <= eps or eigvals.numel() == 0:
        return {'valid': False, 'reason': 'ZERO_TRACE', 'n': int(n), 'd': int(d), 'trace': total}, None
    positive = int((eigvals > max(eps, 1e-12 * float(eigvals[0]))).sum().item())
    if rank is not None:
        req = int(rank)
        if req < 1:
            raise ValueError(f'rank 必须 >=1，得到 {rank!r}')
        support = min(req, positive, int(vh.shape[0]))
    else:
        if not (0.0 < float(energy_threshold) <= 1.0):
            raise ValueError(f'energy_threshold 必须在 (0,1]，得到 {energy_threshold!r}')
        cum = torch.cumsum(eigvals, dim=0) / total
        idx = torch.searchsorted(cum, torch.tensor(float(energy_threshold), dtype=cum.dtype, device=cum.device))
        support = min(int(idx.item()) + 1, positive, int(vh.shape[0]))
    if support < 1:
        return {'valid': False, 'reason': 'ZERO_SUPPORT', 'n': int(n), 'd': int(d), 'trace': total}, None
    basis = vh[:support].t().contiguous()
    support_energy = float(eigvals[:support].sum() / total)
    info = {
        'valid': True,
        'n': int(n),
        'd': int(d),
        'requested_rank': None if rank is None else int(rank),
        'rank': int(support),
        'positive_rank_cap': int(positive),
        'support_energy_fraction': support_energy,
        'residual_energy_fraction': float(max(0.0, 1.0 - support_energy)),
        'total_trace': total,
        'eigenvalues_top': [float(v) for v in eigvals[:min(support, 8)].tolist()],
        'energy_threshold': None if rank is not None else float(energy_threshold),
    }
    return info, basis


def principal_angle_alignment(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    subspace: str = 'feature',
    rank: int | None = None,
    energy_threshold: float = 0.99,
    center: bool = True,
    eps: float = 1e-12,
) -> dict:
    """两分区主子空间主角度对齐（只读描述），显式报告两边秩与支撑能量。

    ``subspace='feature'``：x/y 为同一特征空间的两组行分区（维度 d 必须相同），
    比较各自中心化协方差 top 子空间；``subspace='sample'``：x/y 为同 N 配对的
    两组特征（维度可不同），比较中心化后 row-space 的 top 子空间。rank 给定则
    用固定秩，否则按累计能量阈值选支撑秩；两者都会报告实际秩和支撑能量比例。
    """
    if subspace not in ('feature', 'sample'):
        raise ValueError(f'subspace 必须是 feature|sample，得到 {subspace!r}')
    a = _float64(x)
    b = _float64(y)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f'principal_angle_alignment 需要 [N,d] 两矩阵，得到 {tuple(a.shape)} / {tuple(b.shape)}')
    if subspace == 'feature' and a.shape[1] != b.shape[1]:
        raise ValueError(f'feature 模式需要相同特征维度，得到 {a.shape[1]} / {b.shape[1]}')
    if subspace == 'sample' and a.shape[0] != b.shape[0]:
        raise ValueError(f'sample 模式需要相同行数 N，得到 {a.shape[0]} / {b.shape[0]}')
    if subspace == 'feature':
        ix, bx = _feature_subspace(a, center=center, rank=rank, energy_threshold=energy_threshold, eps=eps)
        iy, by = _feature_subspace(b, center=center, rank=rank, energy_threshold=energy_threshold, eps=eps)
        basis_x = bx
        basis_y = by
    else:
        # row-space 主子空间：对中心化矩阵做 SVD，取左奇异向量
        def _row_basis(rows):
            z = _float64(rows)
            n, d = z.shape
            if n < 2 or d < 1:
                return {'valid': False, 'reason': 'N_LT_2_OR_EMPTY', 'n': int(n), 'd': int(d)}, None
            if not bool(torch.isfinite(z).all()):
                return {'valid': False, 'reason': 'NON_FINITE', 'n': int(n), 'd': int(d)}, None
            if center:
                z = z - z.mean(dim=0, keepdim=True)
            trace_raw = float(z.square().sum(dim=1).mean())
            if trace_raw <= eps:
                return {'valid': False, 'reason': 'ZERO_TRACE', 'n': int(n), 'd': int(d)}, None
            u, s, _vh = torch.linalg.svd(z, full_matrices=False)
            eigvals = s.square() / float(n)
            total = float(eigvals.sum())
            if total <= eps:
                return {'valid': False, 'reason': 'ZERO_TRACE', 'n': int(n), 'd': int(d)}, None
            positive = int((eigvals > max(eps, 1e-12 * float(eigvals[0]))).sum().item())
            if rank is not None:
                req = int(rank)
                if req < 1:
                    raise ValueError(f'rank 必须 >=1，得到 {rank!r}')
                support = min(req, positive, int(u.shape[1]))
            else:
                if not (0.0 < float(energy_threshold) <= 1.0):
                    raise ValueError(f'energy_threshold 必须在 (0,1]，得到 {energy_threshold!r}')
                cum = torch.cumsum(eigvals, dim=0) / total
                idx = torch.searchsorted(cum, torch.tensor(float(energy_threshold), dtype=cum.dtype, device=cum.device))
                support = min(int(idx.item()) + 1, positive, int(u.shape[1]))
            if support < 1:
                return {'valid': False, 'reason': 'ZERO_SUPPORT', 'n': int(n), 'd': int(d)}, None
            basis = u[:, :support].contiguous()
            support_energy = float(eigvals[:support].sum() / total)
            return {
                'valid': True, 'n': int(n), 'd': int(d),
                'requested_rank': None if rank is None else int(rank),
                'rank': int(support), 'positive_rank_cap': int(positive),
                'support_energy_fraction': support_energy,
                'residual_energy_fraction': float(max(0.0, 1.0 - support_energy)),
                'total_trace': total,
                'eigenvalues_top': [float(v) for v in eigvals[:min(support, 8)].tolist()],
                'energy_threshold': None if rank is not None else float(energy_threshold),
            }, u[:, :support].contiguous()
        ix, basis_x = _row_basis(a)
        iy, basis_y = _row_basis(b)
    if not (ix.get('valid') and iy.get('valid')) or basis_x is None or basis_y is None:
        return {
            'valid': False,
            'reason': ix.get('reason') if not ix.get('valid') else iy.get('reason'),
            'subspace': subspace,
            'x': ix,
            'y': iy,
        }
    cosines = torch.linalg.svdvals(basis_x.t() @ basis_y).clamp(-1.0, 1.0).double()
    angles = torch.acos(cosines) * 180.0 / math.pi
    return {
        'valid': True,
        'subspace': subspace,
        'x': ix,
        'y': iy,
        'x_rank': int(ix['rank']),
        'y_rank': int(iy['rank']),
        'x_support_energy_fraction': float(ix['support_energy_fraction']),
        'y_support_energy_fraction': float(iy['support_energy_fraction']),
        'principal_cosines': [float(v) for v in cosines.tolist()],
        'principal_angles_deg': [float(v) for v in angles.tolist()],
        'mean_principal_cosine': float(cosines.mean()),
        'min_principal_cosine': float(cosines.min()),
        'max_angle_deg': float(angles.max()),
        'mean_angle_deg': float(angles.mean()),
        'boundary': 'principal angles between finite-sample top covariance subspaces; explicit x/y rank and support energy reported; descriptive only, not semantic alignment or a gate',
    }
