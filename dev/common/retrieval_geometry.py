"Read-only retrieval geometry primitives for pooled representations.\n\nTransforms are fitted on the caller's training rows only.  Retrieval metrics\noperate on a square query/gallery score matrix whose diagonal is the paired\ncandidate.  CSLS is reported separately because its neighborhood statistics\nare computed on the evaluation queries/gallery (transductive, label-free).\n\nThese utilities describe finite-sample retrieval geometry.  They do not prove\nthat a representation contains semantic identity, and whitening/PC removal can\ndiscard useful directions as well as common-mode noise.\n"
from __future__ import annotations
import torch; import torch.nn.functional as F; from dev.common.memguard import guard_matrix
def deterministic_split(n, seed=123, train_frac=0.6, val_frac=0.2):
    n = int(n)
    if n < 5: raise ValueError(f'need at least 5 rows, got {n}')
    gen = torch.Generator(device='cpu').manual_seed(int(seed)); perm = torch.randperm(n, generator=gen); n_train = max(1, int(round(float(train_frac) * n))); n_val = max(1, int(round(float(val_frac) * n)))
    if n_train + n_val >= n: n_train = max(1, n - 2); n_val = 1
    train = perm[:n_train]; val = perm[n_train:n_train + n_val]; test = perm[n_train + n_val:]; return (train, val, test)
def normalize_rows(x): return F.normalize(x.double(), dim=1)
def cosine_scores(image_rows, text_rows): guard_matrix(image_rows.size(0), text_rows.size(0), 8, 'cosine_scores 的 [N,M] float64 余弦矩阵'); return normalize_rows(image_rows) @ normalize_rows(text_rows).t()
def _wilson95(k, n, z=1.959963984540054):
    if n <= 0: return None
    p = k / n; denom = 1.0 + z * z / n; center = (p + z * z / (2 * n)) / denom; half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / denom; return [max(0.0, center - half), min(1.0, center + half)]
def retrieval_metrics(scores, *, include_ranks=False):
    s = scores.double(); n = int(s.size(0))
    if s.ndim != 2 or s.size(1) != n: raise ValueError(f'scores must be square, got {tuple(s.shape)}')
    own = s.diag(); i2t_rank = (s >= own[:, None]).sum(dim=1); t2i_rank = (s.t() >= own[:, None]).sum(dim=1); other = (s.sum(dim=1) - own) / max(n - 1, 1); col_other = (s.sum(dim=0) - own) / max(n - 1, 1)
    def one_side(rank):
        rank_f = rank.double(); top1_count = int((rank == 1).sum()); out = {'top1': top1_count / n, 'top1_count': top1_count, 'top1_wilson95': _wilson95(top1_count, n), 'top5': float((rank <= 5).double().mean()) if n >= 5 else None, 'mrr': float((1.0 / rank_f).mean()), 'mean_rank': float(rank_f.mean()), 'median_rank': float(rank_f.median())}
        if include_ranks: out['ranks'] = [int(v) for v in rank.tolist()]
        return out
    i2t = one_side(i2t_rank); t2i = one_side(t2i_rank); return {'n': n, 'chance_top1': 1.0 / n, 'i2t': i2t, 't2i': t2i, 'mean_top1': 0.5 * (i2t['top1'] + t2i['top1']), 'mean_mrr': 0.5 * (i2t['mrr'] + t2i['mrr']), 'i2t_own_minus_other': float((own - other).mean()), 't2i_own_minus_other': float((own - col_other).mean())}
def csls_scores(scores, k=10):
    s = scores.float(); n = int(s.size(0)); k = min(int(k), n)
    if k < 1: raise ValueError('csls k must be positive')
    r_query = s.topk(k, dim=1).values.mean(dim=1); r_gallery = s.topk(k, dim=0).values.mean(dim=0); guard_matrix(n, n, 4, 'csls_scores 校正后的 [N,N] float32 矩阵'); corrected = 2.0 * s - r_query[:, None] - r_gallery[None, :]; return (corrected, {'k': k, 'transductive': True})
def _covariance(x): n = int(x.size(0)); xc = x - x.mean(dim=0, keepdim=True); return (xc.t() @ xc / max(n, 1), xc)
def fit_transform(train_rows, spec, *, ridge=0.001):
    x = train_rows.detach().double().cpu()
    if x.ndim != 2: raise ValueError(f'rows must be [N,d], got {tuple(x.shape)}')
    kind = str(spec['kind']); params = {'spec': dict(spec), 'train_n': int(x.size(0)), 'd': int(x.size(1))}
    if kind == 'raw': return params
    mean = x.mean(dim=0); xc = x - mean; params['mean'] = mean
    if kind == 'center': return params
    cov, xc = _covariance(x); mean_var = float(torch.diagonal(cov).mean().clamp_min(1e-12))
    if kind == 'pc':
        k = int(spec['k'])
        if not 1 <= k < int(x.size(1)): raise ValueError(f'invalid pc k={k} for d={x.size(1)}')
        eigvals, eigvecs = torch.linalg.eigh(0.5 * (cov + cov.t())); k = min(k, int(x.size(0)) - 1)
        if k < 1: raise ValueError('pc k exceeds train rank cap')
        params['components'] = eigvecs[:, -k:]; params['removed_eigenvalues'] = [float(v) for v in eigvals[-k:].flip(0)]; return params
    if kind == 'diag': var = xc.square().mean(dim=0); floor = max(mean_var * 1e-06, 1e-12); params['scale'] = var.clamp_min(floor).sqrt(); return params
    if kind == 'shrink':
        gamma = float(spec['gamma'])
        if not 0.0 <= gamma <= 1.0: raise ValueError('shrink gamma must be in [0,1]')
        d = int(x.size(1)); target = torch.eye(d, dtype=x.dtype) * mean_var; c = (1.0 - gamma) * cov + gamma * target; c = c + float(ridge) * mean_var * torch.eye(d, dtype=x.dtype); eigvals, eigvecs = torch.linalg.eigh(0.5 * (c + c.t())); floor = max(float(eigvals.max()) * 1e-12, 1e-12); inv_sqrt = eigvals.clamp_min(floor).rsqrt(); params['whitening'] = eigvecs * inv_sqrt.unsqueeze(0) @ eigvecs.t(); params['eigenvalue_min'] = float(eigvals.min()); params['eigenvalue_max'] = float(eigvals.max()); params['ridge'] = float(ridge); params['mean_variance'] = mean_var; return params
    raise ValueError(f'unknown transform kind: {kind}')
def apply_transform(rows, params):
    x = rows.detach().double().cpu(); kind = str(params['spec']['kind'])
    if kind == 'raw': return x.float()
    x = x - params['mean']
    if kind == 'center': return x.float()
    if kind == 'pc': u = params['components']; return (x - x @ u @ u.t()).float()
    if kind == 'diag': return (x / params['scale']).float()
    if kind == 'shrink': return (x @ params['whitening']).float()
    raise ValueError(f'unknown transform kind: {kind}')
def energy_diagnostics(rows):
    from dev.common import geometry
    x = rows.detach().double().cpu()
    if x.ndim != 2:
        raise ValueError(f'energy_diagnostics 需要 [N,d]，得到 {tuple(x.shape)}')
    n, d = int(x.shape[0]), int(x.shape[1])
    if n < 2:
        return {'valid': False, 'reason': 'N_LT_2'}
    empty = {
        'valid': False, 'n': n, 'd': d,
        'mean_vector_sq_per_dim': None, 'total_sq_per_dim': None,
        'common_mean_energy_fraction': None, 'mean_offdiag_cosine': None,
        'centered_top1_energy': None, 'centered_pr': None,
        'centered_pr_over_d': None, 'centered_rank99': None, 'centered_rank_cap': None,
    }
    if not bool(torch.isfinite(x).all()):
        empty['reason'] = 'NON_FINITE'
        return empty
    mean = x.mean(dim=0)
    total_energy = float(x.square().mean().clamp_min(1e-12))
    mean_energy = float(mean.square().mean())
    spec = geometry.spectrum_report(x, center=True, topk=())
    if not spec.get('valid'):
        empty['reason'] = str(spec.get('reason') or 'INVALID_SPECTRUM')
        return empty
    xn = F.normalize(x.float(), dim=1)
    guard_matrix(n, n, 4, 'energy_diagnostics 的 [N,N] float32 余弦矩阵')
    sim = xn @ xn.t()
    offdiag = (sim.sum() - sim.diag().sum()) / max(n * (n - 1), 1)
    return {
        'valid': True,
        'n': n,
        'd': d,
        'mean_vector_sq_per_dim': mean_energy,
        'total_sq_per_dim': total_energy,
        'common_mean_energy_fraction': mean_energy / total_energy,
        'mean_offdiag_cosine': float(offdiag),
        'centered_top1_energy': float(spec['top1_energy']),
        'centered_pr': float(spec['participation_ratio']),
        'centered_pr_over_d': float(spec['pr_over_d']),
        'centered_rank99': int(spec['rank99']),
        'centered_rank_cap': int(spec['rank_cap']),
    }
def pairing_permutation_null(scores, *, permutations=200, seed=123):
    s = scores.float().cpu(); n = int(s.size(0)); guard_matrix(n, n, 4, 'pairing_permutation_null 每次置换的 [N,N] 拷贝'); gen = torch.Generator(device='cpu').manual_seed(int(seed)); top1, mrr = ([], [])
    for _ in range(int(permutations)): p = torch.randperm(n, generator=gen); rows = torch.arange(n); own = s[rows, p]; i2t_rank = (s >= own[:, None]).sum(dim=1); column_scores = s.t(); t2t = column_scores[p]; t2i_rank = (t2t >= own[:, None]).sum(dim=1); ranks = torch.cat([i2t_rank, t2i_rank]).float(); top1.append(float((ranks == 1).float().mean())); mrr.append(float((1.0 / ranks).mean()))
    top1_t = torch.tensor(top1); mrr_t = torch.tensor(mrr); return {'permutations': int(permutations), 'seed': int(seed), 'top1_mean': float(top1_t.mean()), 'top1_p95': float(torch.quantile(top1_t, 0.95)), 'mrr_mean': float(mrr_t.mean()), 'top1_values': top1, 'mrr_values': mrr}
def permutation_p_value(null_values, observed): values = torch.tensor(null_values, dtype=torch.float64); return float((1 + int((values >= float(observed)).sum())) / (len(values) + 1))
