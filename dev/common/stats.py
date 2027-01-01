'共享统计/几何原语（dev 只读诊断复用）。\n\n``covariance_spectrum`` 与 ``representation_geometry`` 的 PR/rank99/负特征值口径\n统一委托 ``dev.common.geometry``（固定统计分母、显式报告原始最小特征值与负质量）。\nPR/rank99 只是尺度不变的谱形状读数，不单独当作反塌缩健康判据。纯 torch 依赖，\n不 import model/training，便于在任何 dev 脚本中引用。新增 excitation/transmission\n函数只做有限样本描述统计，不把统计零集解释成训练收敛保证。\n'
from __future__ import annotations

import math

import torch

from dev.common import geometry


def covariance_spectrum(C, n, *, psd_rtol=1e-6):
    b = C.detach().double() / max(float(n), 1.0)
    d = int(b.size(0))
    r = geometry.spectrum_from_covariance(b, psd_rtol=psd_rtol)
    if not r.get('valid'):
        return {
            'valid': False,
            'd': d,
            'pr_over_d': None,
            'top1_energy': None,
            'rank99': None,
            'min_eigenvalue': None,
            'negative_eigenvalues': None,
            'psd_negative_count': None,
            'total_trace': r.get('trace_raw'),
            'frobenius_sq': r.get('frobenius_sq'),
        }
    return {
        'valid': True,
        'd': int(r['d']),
        'pr_over_d': r['pr_over_d'],
        'top1_energy': r['top1_energy'],
        'rank99': r['rank99'],
        'min_eigenvalue': r['min_eigenvalue'],
        'min_eigenvalue_raw': r['min_eigenvalue_raw'],
        'min_eigenvalue_over_spectral_scale': r['min_eigenvalue_over_spectral_scale'],
        'negative_eigenvalues': r['negative_eigenvalues'],
        'psd_negative_count': r['psd_negative_count'],
        'psd_negative_count_above_tolerance': r['psd_negative_count_above_tolerance'],
        'negative_mass': r['negative_mass'],
        'negative_mass_over_abs_spectral_mass': r['negative_mass_over_abs_spectral_mass'],
        'psd_tolerance': r['psd_tolerance'],
        'total_trace': r.get('trace_raw', r.get('trace')),
        'frobenius_sq': r.get('frobenius_sq_raw', r.get('frobenius_sq')),
    }


def excitation_score(rows, *, gamma=9.0, energy_floor=1e-12):
    x = rows.detach().double()
    n, d = x.shape
    if n <= 1 or d < 1:
        return {'valid': False, 'reason': 'N_LE_1_OR_EMPTY', 'n': n, 'd': d}
    if not bool(torch.isfinite(x).all()):
        return {'valid': False, 'reason': 'NON_FINITE', 'n': n, 'd': d}
    C = x.mean(dim=0)
    D = x - C
    B = D.t() @ D / n
    A = max(float(x.square().mean()), float(energy_floor))
    m = min(d, n - 1)
    if m < 1 or A <= energy_floor:
        return {'valid': False, 'reason': 'ZERO_ENERGY', 'n': n, 'd': d}
    F = torch.linalg.eigvalsh(0.5 * (B + B.t())).clamp_min(0.0)
    G = float(torch.log1p(gamma * F / A).sum())
    H = m * math.log1p(gamma * d / m)
    E = float(B.trace())
    return {
        'valid': True,
        'n': n,
        'd': d,
        'rank_cap': m,
        'score': G / H,
        'sample_energy_fraction': E / (d * A),
        'mean_norm_sq_over_energy': float(C.square().mean()) / A,
        'centered_trace_per_dim': E / d,
        'uncentered_energy_per_dim': A,
        'gamma': gamma,
    }


def representation_geometry(rows, *, gamma=9.0):
    x = rows.detach().double()
    b = excitation_score(x, gamma=gamma)
    n, d = x.shape
    if n <= 1 or not b.get('valid'):
        return b
    a = geometry.spectrum_report(x, center=True, topk=())
    pr_over_d = a.get('pr_over_d') if a.get('valid') else None
    out = dict(b)
    out.update({
        'participation_ratio': pr_over_d * d if pr_over_d is not None else None,
        'pr_over_rank_cap': pr_over_d * d / b['rank_cap'] if pr_over_d is not None else None,
        'pr_over_d': pr_over_d,
        'top1_energy': a.get('top1_energy') if a.get('valid') else None,
        'rank99': a.get('rank99') if a.get('valid') else None,
        'min_eigenvalue': a.get('min_eigenvalue_raw') if a.get('valid') else None,
        'min_eigenvalue_raw': a.get('min_eigenvalue_raw') if a.get('valid') else None,
        'negative_eigenvalues': a.get('negative_eigenvalues') if a.get('valid') else None,
        'negative_mass': a.get('negative_mass') if a.get('valid') else None,
        'negative_mass_over_abs_spectral_mass': a.get('negative_mass_over_abs_spectral_mass') if a.get('valid') else None,
        'psd_negative_count_above_tolerance': a.get('psd_negative_count_above_tolerance') if a.get('valid') else None,
    })
    return out


def _fit_whitening(x, ridge, ridge_eps):
    C = x.mean(dim=0)
    A = x - C
    F, d = x.shape
    D = float(A.square().mean())
    if D <= 0.0:
        return None
    G = A.t() @ A / F
    a = G + ridge * max(D / d, ridge_eps) * torch.eye(d, dtype=x.dtype, device=x.device)
    B, E = torch.linalg.eigh(0.5 * (a + a.t()))
    B = B.clamp_min(torch.finfo(B.dtype).tiny)
    w = E * B.rsqrt().unsqueeze(0) @ E.t()
    return (C, A @ w, w)


def crossfit_transmission(h, z, *, folds=4, seed=1729, ridge=0.01, ridge_eps=1e-12, gamma=9.0, modes=8, permutations=2):
    h = h.detach().double()
    z = z.detach().double()
    if h.shape[0] != z.shape[0] or h.ndim != 2 or z.ndim != 2:
        raise ValueError('transmission requires aligned [N,dH] and [N,dZ]')
    n = int(h.shape[0])
    G = {'folds': folds, 'seed': seed, 'ridge': ridge, 'gamma': gamma, 'modes_requested': modes, 'n': n, 'd_h': int(h.shape[1]), 'd_z': int(z.shape[1])}
    if n < 2 * folds:
        return {**G, 'valid': False, 'reason': 'N_LT_2_FOLDS'}
    L = torch.Generator(device='cpu').manual_seed(seed)
    V = torch.randperm(n, generator=L)
    M = torch.empty(n, dtype=torch.long)
    M[V] = torch.arange(n, dtype=torch.long) % folds
    B = []
    C = []
    D = []
    for N in range(folds):
        E = M == N
        H = ~E
        I = int(E.sum())
        O = _fit_whitening(h[H], ridge, ridge_eps)
        P = _fit_whitening(z[H], ridge, ridge_eps)
        if O is None or P is None:
            continue
        W, J, X = O
        Y, Z, a = P
        b = J.t() @ Z / J.shape[0]
        u, i, c = torch.linalg.svd(b, full_matrices=False)
        v = c.t()
        m = min(int(modes), u.shape[1], v.shape[1], J.shape[0] - 1, I - 1)
        if m < 1:
            continue
        d = X @ u[:, :m]
        e = a @ v[:, :m]
        K = (h[E] - W) @ d
        Q = (z[E] - Y) @ e

        def R(z_projected):
            A = K - K.mean(dim=0)
            B = z_projected - z_projected.mean(dim=0)
            C = (A * B).sum(dim=0)
            D = (A.square().sum(dim=0) * B.square().sum(dim=0)).sqrt()
            E = C / D.clamp_min(torch.finfo(K.dtype).tiny)
            return E.clamp(-1.0, 1.0)

        F = R(Q)

        def S(r_values):
            return float(torch.log1p(gamma * r_values.square()).mean() / math.log1p(gamma))

        value = S(F)
        A = []
        f = []
        for j in range(int(permutations)):
            g = torch.randperm(I, generator=L)
            T = R(Q[g])
            A.append(S(T))
            f.append(T)
        U = sum(A) / len(A) if A else None
        B.append({'fold': N, 'n_train': int(H.sum()), 'n_test': I, 'modes': m, 'score': value, 'r_squared_mean': float(F.square().mean()), 'r': [float(v) for v in F], 'permuted_score_mean': U, 'permuted_score_max': max(A) if A else None})
        C.extend(float(v) for v in F)
        if A:
            D.append(U)
    if not B:
        return {**G, 'valid': False, 'reason': 'NO_VALID_FOLDS'}
    return {'valid': True, **G, 'score': sum((row['score'] for row in B)) / len(B), 'r_squared_mean': sum((A * A for A in C)) / len(C), 'r_mean_abs': sum((abs(A) for A in C)) / len(C), 'permuted_score_mean': sum(D) / len(D) if D else None, 'folds_detail': B, 'scope': 'held-out fixed-direction linear canonical correlation; not full Jacobian/nonlinear information'}


def paired_effect_summary(values, rows, *, bootstrap=500, seed=0, margin=0.1):
    x = torch.tensor(values, dtype=torch.float64)
    if x.ndim != 1 or x.numel() == 0:
        raise ValueError('values must be a nonempty 1D sequence')
    if len(rows) != x.numel():
        raise ValueError('rows must align with values')
    out = {
        'n': int(x.numel()),
        'mean': float(x.mean()),
        'median': float(x.median()),
        'q10': float(torch.quantile(x, 0.1)),
        'q90': float(torch.quantile(x, 0.9)),
        'positive': int((x > 0).sum()),
        f'frac_gt_{margin:g}': float((x > margin).double().mean()),
    }
    unique_rows = sorted(set(rows))
    row_index = {r: i for i, r in enumerate(unique_rows)}
    sums = torch.zeros(len(unique_rows), dtype=torch.float64)
    counts = torch.zeros(len(unique_rows), dtype=torch.float64)
    for value, row in zip(values, rows):
        i = row_index[row]
        sums[i] += float(value)
        counts[i] += 1
    out['n_rows'] = len(unique_rows)
    if bootstrap > 0:
        gen = torch.Generator().manual_seed(seed)
        idx = torch.randint(0, x.numel(), (bootstrap, x.numel()), generator=gen)
        means = x[idx].mean(1)
        out['mean_ci95_position_bootstrap'] = [float(means.quantile(0.025)), float(means.quantile(0.975))]
        pick = torch.randint(0, len(unique_rows), (bootstrap, len(unique_rows)), generator=gen)
        cluster_means = sums[pick].sum(1) / counts[pick].sum(1).clamp_min(1)
        out['mean_ci95_row_cluster_bootstrap'] = [float(cluster_means.quantile(0.025)), float(cluster_means.quantile(0.975))]
    return out
