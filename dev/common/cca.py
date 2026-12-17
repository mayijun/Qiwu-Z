'只读 CCA / 正交 Procrustes 原语（dev 探针复用）。\n\n这里只做有限样本线性代数：ridge 正则白化、canonical correlation 谱、正交\nProcrustes 旋转、谱摘要。它不证明语义对齐、旋转唯一性或因果使用。\n\n行级接口用于 "每个样本一个向量" 的池化读出；算子级接口用于 token 集合：\n把每个样本的 token 云累计成 ``Cxx/Cyy/Cxy`` 后做同一套 CCA/Procrustes，\n其中 ``Cxy`` 是所有样本内 token 对的外积均值，等价于对样本内全部 token 对\n做加权最小二乘的充分统计量。\n'
from __future__ import annotations
import math; import torch; _TINY = 1e-12
def whiten_cov(cov, ridge): cov = 0.5 * (cov + cov.t()); d = int(cov.size(0)); scale = float(cov.diagonal().mean().clamp_min(_TINY)); reg = cov + float(ridge) * scale * torch.eye(d, dtype=cov.dtype); evals, evecs = torch.linalg.eigh(reg); evals = evals.clamp_min(torch.finfo(reg.dtype).tiny); w = evecs * evals.rsqrt().unsqueeze(0) @ evecs.t(); return (w, evals)
def fit_cca_from_cov(cxx, cyy, cxy, ridge, *, n=None): cxx = 0.5 * (cxx + cxx.t()); cyy = 0.5 * (cyy + cyy.t()); wx, ex = whiten_cov(cxx, ridge); wy, ey = whiten_cov(cyy, ridge); k = wx.t() @ cxy @ wy; u, s, vh = torch.linalg.svd(k, full_matrices=False); return {'wx': wx, 'wy': wy, 'u': u, 's': s, 'vh': vh, 'ex': ex, 'ey': ey, 'cxx': cxx, 'cyy': cyy, 'cxy': cxy, 'n': n, 'ridge': float(ridge)}
def fit_cca_rows(x, y, ridge): n = int(x.size(0)); return fit_cca_from_cov(x.t() @ x / n, y.t() @ y / n, x.t() @ y / n, ridge, n=n)
def projections(model, modes): px = model['wx'] @ model['u'][:, :modes]; py = model['wy'] @ model['vh'][:modes].t(); return (px, py)
def row_canonical_corr(x, y, px, py): a = (x @ px).double(); b = (y @ py).double(); a = a - a.mean(dim=0); b = b - b.mean(dim=0); num = (a * b).sum(dim=0); den = a.square().sum(dim=0).sqrt() * b.square().sum(dim=0).sqrt(); return (num / den.clamp_min(torch.finfo(den.dtype).tiny)).clamp(-1.0, 1.0)
def operator_canonical_corr(cxx, cyy, cxy, px, py): a = px.double().t() @ cxy.double() @ py.double(); xx = px.double().t() @ cxx.double() @ px.double(); yy = py.double().t() @ cyy.double() @ py.double(); num = torch.diagonal(a); den = (torch.diagonal(xx) * torch.diagonal(yy)).sqrt(); return (num / den.clamp_min(torch.finfo(den.dtype).tiny)).clamp(-1.0, 1.0)
def orthogonal_procrustes(cxy, rank): u, s, vh = torch.linalg.svd(cxy.double(), full_matrices=False); r = max(1, min(int(rank), int(u.size(1)))); w = u[:, :r] @ vh[:r]; return (w, r, s)
def operator_alignment(cxx, cyy, cxy, w): cxx = cxx.double(); cyy = cyy.double(); cxy = cxy.double(); num = float(torch.trace(w.double().t() @ cxy.double())); tr_x = float(torch.diagonal(cxx).sum()); tr_y = float(torch.diagonal(cyy).sum()); den = math.sqrt(max(tr_x, _TINY) * max(tr_y, _TINY)); total = tr_x + tr_y; return {'alignment': num / max(den, _TINY), 'residual_ratio': (total - 2.0 * num) / max(total, _TINY), 'trace_x': tr_x, 'trace_y': tr_y, 'cross_trace': num}
def rotation_defect(w): w = w.double(); d = int(w.size(1)); eye = torch.eye(d, dtype=w.dtype, device=w.device); return float((w.t() @ w - eye).norm() / math.sqrt(d))
def spectrum_summary(values, ranks):
    v = values.double().clamp_min(0.0); sq = v.square(); total = float(sq.sum()); out = {'top': [float(t) for t in v[:32]], 'participation_ratio': float(sq.sum().square() / sq.square().sum().clamp_min(_TINY)) if total > _TINY else None, 'rank99': int((sq.cumsum(0) < 0.99 * total).sum().item() + 1) if total > _TINY else None, 'total_sq': total, 'gaps': {}}
    for k in ranks:
        if 1 <= k < int(v.numel()) and float(v[k - 1]) > _TINY: out['gaps'][str(k)] = {'ratio': float(v[k - 1] / v[k]), 'abs': float(v[k - 1] - v[k]), 'rel': float((v[k - 1] - v[k]) / v[0].clamp_min(_TINY))}
    return out
def _paired_rows(x, y, name='cross_spectrum'):
    a = torch.as_tensor(x).detach().double(); b = torch.as_tensor(y).detach().double()
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0]: raise ValueError(f'{name} 需要同一 N 的 [N,d] 两模态行，得到 {tuple(a.shape)} / {tuple(b.shape)}')
    if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()): raise ValueError(f'{name} 输入含非有限值')
    return (a, b)
def cross_spectrum(x, y, *, k=8):
    a, b = _paired_rows(x, y); a = a - a.mean(dim=0, keepdim=True); b = b - b.mean(dim=0, keepdim=True); na = a.norm(dim=0, keepdim=True); nb = b.norm(dim=0, keepdim=True); a = a[:, na[0] > _TINY] / na[:, na[0] > _TINY].clamp_min(_TINY); b = b[:, nb[0] > _TINY] / nb[:, nb[0] > _TINY].clamp_min(_TINY)
    if a.shape[1] == 0 or b.shape[1] == 0: raise ValueError('cross_spectrum: 两模态都有零方差列，无法计算')
    s = torch.linalg.svdvals(a.t() @ b); return s[:min(int(k), int(s.numel()))]
def cross_spectrum_null(x, y, *, k=8, permutations=200, seed=0, quantile=0.95, alpha=0.05, effect_ratio=2.0):
    a, b = _paired_rows(x, y, 'cross_spectrum_null'); n = int(a.shape[0]); obs = cross_spectrum(a, b, k=k); kk = int(obs.numel())
    if int(permutations) + 1 < math.ceil(kk / float(alpha)): raise ValueError(f'permutations={permutations} 太小：Bonferroni 阈值 {alpha}/{kk} 需要 至少 {math.ceil(kk / float(alpha)) - 1} 次置换才能达到最小 p 值')
    gen = torch.Generator(device='cpu').manual_seed(int(seed)); draws = []
    for _ in range(int(permutations)): perm = torch.randperm(n, generator=gen); draws.append(cross_spectrum(a, b[perm], k=k))
    stacked = torch.stack(draws); null_mean = stacked.mean(dim=0); null_q = stacked.quantile(float(quantile), dim=0); ratio = obs / null_q.clamp_min(_TINY); pvals = []
    for idx in range(kk): ge = int((stacked[:, idx] >= obs[idx]).sum().item()); pvals.append((1.0 + ge) / (1.0 + int(permutations)))
    thresh = float(alpha) / kk; return {'spectrum': [float(v) for v in obs], 'null_mean': [float(v) for v in null_mean], 'null_quantile': [float(v) for v in null_q], 'ratio': [float(v) for v in ratio], 'p_values': pvals, 'alpha': float(alpha), 'bonferroni_threshold': thresh, 'shared_rank': int(sum((1 for p in pvals if p <= thresh))), 'effect_ratio_threshold': float(effect_ratio), 'effect_rank': int((ratio >= float(effect_ratio)).sum().item()), 'count_above_null_quantile': int((obs > null_q).sum().item()), 'permutations': int(permutations), 'quantile': float(quantile), 'n': n}
def split_half_transfer(x, y, *, repeats=8, seed=0, ridge=1e-06):
    from dev.common.memguard import guard_matrix; a, b = _paired_rows(x, y, 'split_half_transfer'); n = int(a.shape[0]); half = n // 2
    if half < 2: raise ValueError('split_half_transfer 需要 N>=4')
    guard_matrix(half, half, 8, 'split_half_transfer 每折的 [half,half] 相似度'); gen = torch.Generator(device='cpu').manual_seed(int(seed)); real, shuf = ([], [])
    for _ in range(int(repeats)): perm = torch.randperm(n, generator=gen); ia, ib = (perm[:half], perm[half:half * 2]); xa, ya = (a[ia], b[ia]); xb, yb = (a[ib], b[ib]); mxa, mya = (xa.mean(0), ya.mean(0)); cxy = (xa - mxa).t() @ (ya - mya) / float(half); w, _r, _s = orthogonal_procrustes(cxy, min(xa.shape[1], ya.shape[1])); xb_c = xb - mxa; yb_c = yb - mya; sim = xb_c @ w @ yb_c.t(); truth = torch.arange(ib.numel()); real.append(float((sim.argmax(1) == truth).double().mean())); sp = torch.randperm(ib.numel(), generator=gen); shuf.append(float((sim.argmax(1) == sp).double().mean()))
    chance = 1.0 / float(half); mr = sum(real) / len(real); ms = sum(shuf) / len(shuf); return {'real_top1': mr, 'shuffled_top1': ms, 'chance': chance, 'ratio': mr / chance, 'excess_over_shuffled': mr - ms, 'repeats': int(repeats), 'half': int(half)}
