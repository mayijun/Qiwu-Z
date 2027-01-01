"""多 track frozen-Z bench：对任意导出特征做固定口径的只读审计。

设计目标（对应 `dev/` 通用化约束）：同一份代码对不同 ckpt / 不同特征导出
复用，输入、切片、对比、bootstrap 与输出全部参数化，不绑定某个 run、维度、
数据集或实验编号。

默认 track（均由 frozen pooled Z 特征直接计算）：

* ``semantic_alignment``：跨模态实例检索（raw / centered / CSLS）、可选教师
  上限、可选 caption 词重叠弱代理；
* ``geometry_anticollapse``：逐模态 excitation / PR / top1 能量 / rank99 /
  dead dims / 共模能量，以及可选文本 token 级几何（track 名保留兼容；
  PR/rank99/谱形状 delta 标为 spectrum-shape change，不解释为塌缩健康改善）；
* ``length_boundary``：按 ``text_length`` 分位切片，报各切片检索与几何，
  并给最长-最短切片的行 bootstrap 对比；
* ``metadata_slices``：按外部 ``--slices-json`` 的任意元数据标签（如
  condition / split / domain）切片，报切片内检索、几何、spread 与
  ``--contrast KEY:A,B`` 对比；
* ``frame_calibration``：固定行切分上的 post-hoc 线性帧阶梯（center /
  whiten / Procrustes / CCA / ridge），用于把“原生 Z 读数”与“后验帧读数”
  分开；
* ``external_evidence``：可挂接模型级探针（source consumption / decoder
  consumption 等）的 JSON 证据；bench 本身不重算这些模型前向。

边界：所有读数都是有限样本、固定 eval 行上的描述统计；切片对比是独立组
行 bootstrap，不是独立 seed / 总体泛化证据；caption 词重叠只是弱语义代理；
post-hoc 帧只是读出，不证明原生 Z 对齐；PR/d、rank99 等是谱形状读数，
不能单独当反塌缩门禁或塌缩健康改善的证据（delta 仅表示 spectrum-shape change）；
本 bench 不连接模型、不改权重、不训练、不证明因果。
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
from pathlib import Path

import torch

from dev.common.frame_calibration import ladder as frame_ladder
from dev.common.geometry import caption_word_labels, geometry_audit
from dev.common.retrieval_geometry import cosine_scores, csls_scores, retrieval_metrics
from dev.common.stats import representation_geometry

SCHEMA = 'frozen-z-bench/v1'
BOUNDARY = (
    'descriptive finite-sample readouts on fixed eval rows; slice contrasts use '
    'independent-group row bootstrap (not independent seeds or population '
    'generalization); caption-word overlap is a weak semantic proxy; post-hoc '
    'frames are readouts, not native Z alignment; PR/d, rank99 and other geometry '
    'deltas are spectrum-shape changes, not collapse-health improvements and not a '
    'standalone anti-collapse gate; model-level source/decoder consumption must be attached '
    'as external evidence and is not recomputed here'
)


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _clean(value):
    """递归转成 JSON 安全对象；非有限浮点转 None。"""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, torch.Tensor):
        return _clean(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'tolist'):
        try:
            return _clean(value.tolist())
        except Exception:
            pass
    return str(value)


def _tensor(value) -> torch.Tensor:
    if torch.is_tensor(value):
        t = value.detach().cpu()
    else:
        t = torch.as_tensor(value)
    return t.float()


def _parse_named_specs(specs: list[str], what: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for spec in specs or []:
        sep = '=' if '=' in spec else ':' if ':' in spec else ''
        if not sep:
            raise ValueError(f'{what} 需要 name=path 或 name:path，收到 {spec!r}')
        name, path = spec.split(sep, 1)
        name, path = name.strip(), path.strip()
        if not name or not path:
            raise ValueError(f'{what} 的 name/path 不能为空：{spec!r}')
        if name in out:
            raise ValueError(f'{what} 出现重复名称 {name!r}')
        out[name] = path
    return out


def _load_feature_blob(path: str | Path) -> dict:
    from dev.common.ckpt import feature_meta, load_any_blob
    blob = load_any_blob(str(path))
    if not isinstance(blob, dict):
        raise ValueError(f'{path} 不是特征字典（得到 {type(blob).__name__}）')
    meta = feature_meta(blob)
    return {'blob': blob, 'meta': meta if isinstance(meta, dict) else {}}


def _select_rows(blob: dict, index: torch.Tensor | None) -> dict:
    """把行对齐张量按 index 取子集；非张量/meta 原样保留。"""
    if index is None:
        return dict(blob)
    n = int(index.numel())
    out = {}
    for key, value in blob.items():
        if key == 'meta':
            out[key] = value
            continue
        if torch.is_tensor(value) and value.ndim >= 1 and int(value.shape[0]) >= n:
            out[key] = value[index]
        elif hasattr(value, 'shape') and getattr(value, 'ndim', 0) >= 1 and int(value.shape[0]) >= n:
            try:
                out[key] = value[index.numpy()]
            except Exception:
                out[key] = value
        else:
            out[key] = value
    return out


def _rank_rows(scores: torch.Tensor) -> dict:
    n = int(scores.size(0))
    own = scores.diag()
    i2t_rank = (scores >= own[:, None]).sum(dim=1).float()
    t2i_rank = (scores.t() >= own[:, None]).sum(dim=1).float()
    return {
        'i2t_rank': i2t_rank,
        't2i_rank': t2i_rank,
        'i2t_hit': (i2t_rank == 1).float(),
        't2i_hit': (t2i_rank == 1).float(),
        'i2t_rr': 1.0 / i2t_rank.clamp_min(1.0),
        't2i_rr': 1.0 / t2i_rank.clamp_min(1.0),
        'n': n,
    }


def _row_metric(rows: dict, metric: str) -> torch.Tensor:
    if metric == 'i2t_top1':
        return rows['i2t_hit']
    if metric == 't2i_top1':
        return rows['t2i_hit']
    if metric == 'mean_top1':
        return 0.5 * (rows['i2t_hit'] + rows['t2i_hit'])
    if metric == 'i2t_mrr':
        return rows['i2t_rr']
    if metric == 't2i_mrr':
        return rows['t2i_rr']
    if metric == 'mean_mrr':
        return 0.5 * (rows['i2t_rr'] + rows['t2i_rr'])
    raise ValueError(f'未知行级指标 {metric!r}')


ROW_METRICS = ('i2t_top1', 't2i_top1', 'mean_top1', 'i2t_mrr', 't2i_mrr', 'mean_mrr')


def _rows_summary(rows: dict, index: torch.Tensor | None = None) -> dict:
    out = {'n': int(index.numel()) if index is not None else int(rows['n'])}
    for metric in ROW_METRICS:
        values = _row_metric(rows, metric)
        if index is not None:
            values = values[index]
        out[metric] = float(values.mean()) if values.numel() else None
    for side in ('i2t', 't2i'):
        ranks = rows[f'{side}_rank']
        if index is not None:
            ranks = ranks[index]
        out[f'{side}_median_rank'] = float(ranks.median()) if ranks.numel() else None
    return out


def _row_tables(zi: torch.Tensor, zt: torch.Tensor, csls_k: int) -> dict:
    out: dict[str, dict] = {}
    scores_raw = cosine_scores(zi, zt)
    out['raw'] = {'metrics': retrieval_metrics(scores_raw, include_ranks=False), 'rows': _rank_rows(scores_raw)}
    if int(csls_k) > 0:
        corr, meta = csls_scores(scores_raw, k=int(csls_k))
        out['csls'] = {'metrics': retrieval_metrics(corr, include_ranks=False), 'rows': _rank_rows(corr), 'csls': meta}
    zi_c = zi - zi.mean(dim=0, keepdim=True)
    zt_c = zt - zt.mean(dim=0, keepdim=True)
    scores_c = cosine_scores(zi_c, zt_c)
    out['centered'] = {'metrics': retrieval_metrics(scores_c, include_ranks=False), 'rows': _rank_rows(scores_c)}
    return out


def _scores_variant(zi: torch.Tensor, zt: torch.Tensor, variant: str, csls_k: int) -> torch.Tensor:
    if variant == 'raw':
        return cosine_scores(zi, zt)
    if variant == 'centered':
        return cosine_scores(zi - zi.mean(0, keepdim=True), zt - zt.mean(0, keepdim=True))
    if variant == 'csls':
        raw = cosine_scores(zi, zt)
        k = min(int(csls_k), int(raw.size(0)))
        corr, _ = csls_scores(raw, k=max(1, k))
        return corr
    raise ValueError(f'未知 variant {variant!r}')


def _geometry_side(x: torch.Tensor, *, full_audit: bool = True) -> dict:
    t = _tensor(x)
    if t.ndim != 2 or int(t.size(0)) < 2 or int(t.size(1)) < 1:
        return {'valid': False, 'reason': 'N_LT_2_OR_BAD_SHAPE', 'shape': list(t.shape)}
    if not bool(torch.isfinite(t).all()):
        return {'valid': False, 'reason': 'NON_FINITE', 'shape': list(t.shape)}
    g = representation_geometry(t)
    std = t.std(dim=0, unbiased=False)
    out = {
        'valid': True,
        'n': int(t.size(0)),
        'd': int(t.size(1)),
        'excitation': g.get('score'),
        'pr_over_d': g.get('pr_over_d'),
        'pr_over_rank_cap': g.get('pr_over_rank_cap'),
        'top1_energy': g.get('top1_energy'),
        'rank99': g.get('rank99'),
        'mean_norm_sq_over_energy': g.get('mean_norm_sq_over_energy'),
        'sample_energy_fraction': g.get('sample_energy_fraction'),
        'dead_dims': int((std < 1e-10).sum()),
        'min_dim_std': float(std.min()),
        'min_eigenvalue': g.get('min_eigenvalue'),
        'min_eigenvalue_raw': g.get('min_eigenvalue_raw'),
        'negative_mass': g.get('negative_mass'),
        'negative_mass_over_abs_spectral_mass': g.get('negative_mass_over_abs_spectral_mass'),
        'psd_negative_count_above_tolerance': g.get('psd_negative_count_above_tolerance'),
    }
    if full_audit:
        a = geometry_audit(t)
        out['mean_energy_fraction'] = a.get('mean_energy_fraction')
        out['rms'] = a.get('rms')
        out['mean_norm'] = a.get('mean_norm')
        views = {}
        for name, view in (a.get('views') or {}).items():
            if not isinstance(view, dict):
                continue
            views[name] = {
                'valid': view.get('valid'),
                'pr_over_d': view.get('pr_over_d'),
                'top1_energy': view.get('top1_energy'),
                'rank99': view.get('rank99'),
                'trace': view.get('trace'),
                'min_eigenvalue_raw': view.get('min_eigenvalue_raw'),
                'negative_mass': view.get('negative_mass'),
            }
        out['views'] = views
    out['boundary'] = 'descriptive finite-sample spectrum shape; PR/d and rank99 are not collapse-health improvements or standalone anti-collapse gates'
    return out


def _token_geometry(blob: dict, args) -> dict:
    tkey, vkey = str(args.text_tokens_key), str(args.text_valid_key)
    if tkey not in blob or vkey not in blob:
        return {'status': 'unavailable', 'reason': f'missing keys {tkey}/{vkey}'}
    tz = _tensor(blob[tkey])
    tv = torch.as_tensor(blob[vkey]).bool().cpu()
    if tz.ndim != 3 or tv.ndim != 2 or tuple(tv.shape) != tuple(tz.shape[:2]):
        return {'status': 'unavailable', 'reason': f'shape mismatch text_z={tuple(tz.shape)} text_valid={tuple(tv.shape)}'}
    valid = tz[tv]
    total = int(valid.size(0))
    if total < 2:
        return {'status': 'unavailable', 'reason': 'LESS_THAN_2_VALID_TOKENS', 'n_valid_tokens': total}
    cap = int(getattr(args, 'max_token_rows', 0) or 0)
    used = total
    if cap > 0 and total > cap:
        g = torch.Generator().manual_seed(int(getattr(args, 'seed', 0)))
        idx = torch.randperm(total, generator=g)[:cap]
        valid = valid[idx]
        used = cap
    geom = _geometry_side(valid, full_audit=False)
    return {
        'status': 'ok' if geom.get('valid') else 'unavailable',
        'n_samples': int(tz.size(0)),
        'tokens_per_sample_mean': float(tv.sum(dim=1).float().mean()),
        'n_valid_tokens_total': total,
        'n_valid_tokens_used': used,
        'geometry': geom,
    }


def _caption_overlap(zi: torch.Tensor, zt: torch.Tensor, captions: list[str], args) -> dict:
    n = int(zi.size(0))
    if captions is None or len(captions) != n:
        return {'valid': False, 'reason': f'captions length mismatch: need {n}'}
    names, membership = caption_word_labels(
        captions,
        min_df=int(args.caption_min_df),
        max_df=float(args.caption_max_df),
        top_words=int(args.caption_top_words),
    )
    if membership.size(1) == 0:
        return {'valid': False, 'reason': 'no frequent caption words after df filter', 'n': n}
    scores = cosine_scores(zi, zt)
    i2t_idx = scores.argmax(dim=1)
    t2i_idx = scores.argmax(dim=0)
    mem = membership.float()
    inter = mem @ mem.t()
    counts = mem.sum(dim=1)
    union = counts[:, None] + counts[None, :] - inter
    jacc = torch.where(union > 0, inter / union.clamp_min(1.0), torch.zeros_like(inter))
    rows = torch.arange(n)
    i2t_self = i2t_idx == rows
    i2t_inter = inter[rows, i2t_idx]
    i2t_union = union[rows, i2t_idx]
    i2t_share = ((i2t_inter > 0) & (~i2t_self)).float()
    i2t_jac = torch.where(i2t_union > 0, i2t_inter / i2t_union.clamp_min(1.0), torch.zeros_like(i2t_inter)) * (~i2t_self).float()
    t2i_self = t2i_idx == rows
    t2i_inter = inter[t2i_idx, rows]
    t2i_union = union[t2i_idx, rows]
    t2i_share = ((t2i_inter > 0) & (~t2i_self)).float()
    t2i_jac = torch.where(t2i_union > 0, t2i_inter / t2i_union.clamp_min(1.0), torch.zeros_like(t2i_inter)) * (~t2i_self).float()
    denom = max(n - 1, 1)
    off_pairs = max(n * (n - 1), 1)
    inter_off = inter.sum() - inter.diag().sum()
    share_off = ((inter > 0).sum() - (inter.diag() > 0).sum()).float() / off_pairs
    jac_off = (jacc.sum() - jacc.diag().sum()) / off_pairs
    return {
        'valid': True,
        'n': n,
        'n_words': int(len(names)),
        'top_words': names[:12],
        'i2t_semantic_share_top1': float(i2t_share.sum() / denom),
        'i2t_semantic_jaccard_top1': float(i2t_jac.sum() / denom),
        't2i_semantic_share_top1': float(t2i_share.sum() / denom),
        't2i_semantic_jaccard_top1': float(t2i_jac.sum() / denom),
        'random_semantic_share': float(share_off),
        'random_semantic_jaccard': float(jac_off),
        'boundary': 'caption-word overlap is a weak semantic proxy; random baseline is the same statistic over non-self pairs',
    }


def _bootstrap_mean_ci(values: torch.Tensor, *, replicates: int, seed: int) -> dict:
    x = values.double().flatten()
    if x.numel() == 0:
        return {'value': None, 'ci95': None, 'se': None, 'ci_width': None, 'n': 0, 'replicates': 0}
    value = float(x.mean())
    if int(replicates) <= 0:
        return {'value': value, 'ci95': None, 'se': None, 'ci_width': None, 'n': int(x.numel()), 'replicates': 0}
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    idx = torch.randint(0, int(x.numel()), (int(replicates), int(x.numel())), generator=g)
    boot = x[idx].mean(dim=1)
    lo, hi = torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=boot.dtype))
    return {
        'value': value,
        'ci95': [float(lo), float(hi)],
        'se': float(boot.std(unbiased=True)) if boot.numel() > 1 else None,
        'ci_width': float(hi - lo),
        'n': int(x.numel()),
        'replicates': int(replicates),
    }


def _semantic_track(blob: dict, row_tables: dict, args, captions: list[str] | None) -> dict:
    zi = _tensor(blob[args.image_key])
    zt = _tensor(blob[args.text_key])
    variants = {}
    for name, data in row_tables.items():
        uncertainty = {}
        for mi, metric in enumerate(ROW_METRICS):
            uncertainty[metric] = _bootstrap_mean_ci(
                _row_metric(data['rows'], metric),
                replicates=int(getattr(args, 'bootstrap', 0) or 0),
                seed=int(getattr(args, 'seed', 0) or 0) + mi,
            )
        variants[name] = {
            'retrieval': data['metrics'],
            'uncertainty': uncertainty,
            **({'csls': data['csls']} if 'csls' in data else {}),
        }
    out = {
        'status': 'ok',
        'n': int(zi.size(0)),
        'chance_top1': float(1.0 / int(zi.size(0))),
        'variants': variants,
        'uncertainty_method': {
            'method': 'row_bootstrap',
            'ci_level': 0.95,
            'bootstrap_reps': int(getattr(args, 'bootstrap', 0) or 0),
            'note': '独立行 bootstrap；不是按图像聚类，也不替代独立 seed/总体泛化证据。',
        },
    }
    ti_key, tt_key = str(args.teacher_image_key), str(args.teacher_text_key)
    if ti_key in blob and tt_key in blob:
        ti = _tensor(blob[ti_key])
        tt = _tensor(blob[tt_key])
        if ti.ndim == 2 and tt.ndim == 2 and ti.size(0) == zi.size(0) and tt.size(0) == zi.size(0) and ti.size(1) == tt.size(1):
            tm = retrieval_metrics(cosine_scores(ti, tt), include_ranks=False)
            raw_mean = float(row_tables['raw']['metrics']['mean_top1'])
            ceiling = float(tm['mean_top1'])
            out['teacher_ceiling'] = {
                'valid': True,
                'image_key': ti_key,
                'text_key': tt_key,
                'retrieval': tm,
                'share_of_teacher_ceiling_raw_mean_top1': raw_mean / ceiling if ceiling > 0 else None,
            }
        else:
            out['teacher_ceiling'] = {'valid': False, 'reason': 'teacher pool shape mismatch or non-2D'}
    else:
        out['teacher_ceiling'] = {'valid': False, 'reason': f'missing teacher keys {ti_key}/{tt_key}'}
    if captions is not None:
        out['caption_overlap'] = _caption_overlap(zi, zt, captions, args)
    else:
        out['caption_overlap'] = {'valid': False, 'reason': 'no --eval-pt captions'}
    return out


def _bootstrap_diff(a_values: torch.Tensor, b_values: torch.Tensor, *, replicates: int, seed: int) -> dict | None:
    a = a_values.double().flatten()
    b = b_values.double().flatten()
    if a.numel() == 0 or b.numel() == 0:
        return None
    delta = float(b.mean() - a.mean())
    out = {'delta': delta, 'n_a': int(a.numel()), 'n_b': int(b.numel())}
    if int(replicates) <= 0:
        out['ci95'] = None
        out['replicates'] = 0
        return out
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    idx_a = torch.randint(0, int(a.numel()), (int(replicates), int(a.numel())), generator=g)
    idx_b = torch.randint(0, int(b.numel()), (int(replicates), int(b.numel())), generator=g)
    boot = b[idx_b].mean(dim=1) - a[idx_a].mean(dim=1)
    lo, hi = torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=boot.dtype))
    out['ci95'] = [float(lo), float(hi)]
    out['replicates'] = int(replicates)
    out['seed'] = int(seed)
    out['ci_excludes_zero'] = bool(lo > 0 or hi < 0)
    return out


def _slice_report(zi: torch.Tensor, zt: torch.Tensor, row_tables: dict, index: torch.Tensor, args) -> dict:
    n_total = int(zi.size(0))
    n = int(index.numel())
    full = {name: _rows_summary(data['rows'], index) for name, data in row_tables.items()}
    within = None
    geometry = None
    if n >= int(args.slice_min_n) and n >= 2:
        within = {}
        for name in row_tables:
            if name == 'csls' and n <= int(args.csls_k):
                within[name] = None
                continue
            sub_i = zi[index]
            sub_t = zt[index]
            try:
                scores = _scores_variant(sub_i, sub_t, name, int(args.csls_k))
                within[name] = retrieval_metrics(scores, include_ranks=False)
            except Exception as exc:  # noqa: BLE001 - 记录切片失败原因而不是中断整个 bench
                within[name] = {'valid': False, 'reason': str(exc)}
        geometry = {
            'image': _geometry_side(zi[index], full_audit=False),
            'text': _geometry_side(zt[index], full_audit=False),
        }
    return {
        'n': n,
        'fraction': n / max(n_total, 1),
        'full_gallery': full,
        'within_slice': within,
        'geometry': geometry,
        'geometry_skipped_reason': None if geometry is not None else f'n < slice_min_n={int(args.slice_min_n)}',
    }


def _geometry_delta(geom_a: dict | None, geom_b: dict | None) -> dict:
    out = {}
    for side in ('image', 'text'):
        a = (geom_a or {}).get(side) or {}
        b = (geom_b or {}).get(side) or {}
        if not (a.get('valid') and b.get('valid')):
            out[side] = None
            continue
        cell = {}
        for key in ('pr_over_d', 'excitation', 'top1_energy', 'mean_norm_sq_over_energy'):
            if a.get(key) is not None and b.get(key) is not None:
                cell[key] = float(b[key] - a[key])
        out[side] = cell
    out['interpretation'] = 'spectrum_shape_change_not_collapse_improvement'
    return out


def _length_track(zi: torch.Tensor, zt: torch.Tensor, blob: dict, row_tables: dict, args) -> dict:
    key = str(args.text_length_key)
    bins = int(args.length_bins)
    if bins < 2:
        return {'status': 'unavailable', 'reason': f'length_bins={bins} < 2'}
    if key not in blob:
        return {'status': 'unavailable', 'reason': f'missing key {key}'}
    lens = torch.as_tensor(blob[key]).detach().cpu().double().flatten()
    n = int(zi.size(0))
    if lens.numel() != n:
        return {'status': 'unavailable', 'reason': f'{key} length {lens.numel()} != rows {n}'}
    if not bool(torch.isfinite(lens).all()):
        return {'status': 'unavailable', 'reason': 'non-finite text_length'}
    edges = torch.quantile(lens, torch.linspace(0.0, 1.0, bins + 1, dtype=lens.dtype))
    inner = edges[1:-1]
    ids = torch.zeros_like(lens, dtype=torch.long)
    for edge in inner.tolist():
        ids += (lens > float(edge)).long()
    names = ['short', 'medium', 'long'] if bins == 3 else [f'bin{i}' for i in range(bins)]
    groups = []
    for b in range(bins):
        idx = (ids == b).nonzero(as_tuple=False).flatten()
        if idx.numel() == 0:
            continue
        name = names[b] if b < len(names) else f'bin{b}'
        report = _slice_report(zi, zt, row_tables, idx, args)
        report.update({
            'name': name,
            'bin_index': b,
            'length_min': int(lens[idx].min().item()),
            'length_max': int(lens[idx].max().item()),
            'length_mean': float(lens[idx].mean().item()),
        })
        groups.append(report)
    if len(groups) < 2:
        return {'status': 'unavailable', 'reason': 'fewer than 2 non-empty length bins', 'bins': groups}
    first, last = groups[0], groups[-1]
    idx_first = (ids == first['bin_index']).nonzero(as_tuple=False).flatten()
    idx_last = (ids == last['bin_index']).nonzero(as_tuple=False).flatten()
    contrasts = {}
    for variant in row_tables:
        rows = row_tables[variant]['rows']
        cell = {}
        for metric in ROW_METRICS:
            cell[metric] = _bootstrap_diff(
                _row_metric(rows, metric)[idx_first],
                _row_metric(rows, metric)[idx_last],
                replicates=int(args.bootstrap),
                seed=int(args.seed),
            )
        contrasts[variant] = cell
    return {
        'status': 'ok',
        'n_bins': len(groups),
        'bins': groups,
        'contrast': {
            'name': f'{last["name"]}_minus_{first["name"]}',
            'row_metrics': contrasts,
            'geometry': _geometry_delta(first.get('geometry'), last.get('geometry')),
        },
        'boundary': 'length bins are fixed quantile slices of text_length; contrast is independent-group row bootstrap, not a causal length effect',
    }


def _group_labels(labels: list) -> dict[str, torch.Tensor]:
    buckets: dict[str, list[int]] = {}
    for i, value in enumerate(labels):
        key = '<null>' if value is None else str(value)
        buckets.setdefault(key, []).append(i)
    def sort_key(k: str):
        try:
            return (0, float(k), k)
        except ValueError:
            return (1, 0.0, k)
    out = {}
    for key in sorted(buckets, key=sort_key):
        out[key] = torch.tensor(buckets[key], dtype=torch.long)
    return out


def _load_slices(path: str | None) -> dict | None:
    if not path:
        return None
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(payload, dict) and 'row_slices' in payload:
        raw = payload['row_slices']
    elif isinstance(payload, dict):
        raw = payload
    else:
        raise ValueError('--slices-json 需要 {"row_slices": {key: [...]}} 或直接 {key: [...]}')
    if not isinstance(raw, dict) or not raw:
        raise ValueError('--slices-json 的 row_slices 必须是非空字典')
    out = {}
    for key, values in raw.items():
        if not isinstance(values, list):
            raise ValueError(f'slices key {key!r} 的值必须是列表')
        out[str(key)] = values
    return out


def _slice_spread(values: dict[str, dict]) -> dict:
    out = {}
    if not values:
        return out
    variants = sorted({v for cell in values.values() for v in (cell.get('full_gallery') or {})})
    for variant in variants:
        for metric in ('i2t_top1', 't2i_top1', 'mean_top1', 'mean_mrr'):
            pairs = []
            for label, cell in values.items():
                val = ((cell.get('full_gallery') or {}).get(variant) or {}).get(metric)
                if val is not None:
                    pairs.append((label, float(val)))
            if len(pairs) >= 2:
                lo = min(pairs, key=lambda kv: kv[1])
                hi = max(pairs, key=lambda kv: kv[1])
                out[f'{variant}.{metric}'] = {
                    'min': lo[1], 'max': hi[1], 'range': hi[1] - lo[1],
                    'min_label': lo[0], 'max_label': hi[0],
                }
    for side in ('image', 'text'):
        for metric in ('pr_over_d', 'excitation'):
            pairs = []
            for label, cell in values.items():
                val = (((cell.get('geometry') or {}).get(side) or {}).get(metric))
                if val is not None:
                    pairs.append((label, float(val)))
            if len(pairs) >= 2:
                lo = min(pairs, key=lambda kv: kv[1])
                hi = max(pairs, key=lambda kv: kv[1])
                out[f'{side}.{metric}'] = {
                    'min': lo[1], 'max': hi[1], 'range': hi[1] - lo[1],
                    'min_label': lo[0], 'max_label': hi[0],
                }
    return out


def _parse_contrasts(specs: list[str] | None) -> list[tuple[str, str, str]]:
    out = []
    for spec in specs or []:
        if ':' not in spec:
            raise ValueError(f'--contrast 需要 KEY:A,B，收到 {spec!r}')
        key, rest = spec.split(':', 1)
        if ',' not in rest:
            raise ValueError(f'--contrast 需要 KEY:A,B，收到 {spec!r}')
        a, b = rest.split(',', 1)
        key, a, b = key.strip(), a.strip(), b.strip()
        if not key or not a or not b:
            raise ValueError(f'--contrast 的 KEY/A/B 不能为空：{spec!r}')
        out.append((key, a, b))
    return out


def _metadata_slices_track(zi: torch.Tensor, zt: torch.Tensor, row_tables: dict, slices: dict | None, args) -> dict:
    if slices is None:
        return {'status': 'unavailable', 'reason': 'no --slices-json'}
    n = int(zi.size(0))
    keys_out = {}
    for key, labels in slices.items():
        if len(labels) != n:
            keys_out[key] = {'status': 'unavailable', 'reason': f'labels length {len(labels)} != rows {n}'}
            continue
        groups = _group_labels(labels)
        values = {}
        for label, idx in groups.items():
            values[label] = _slice_report(zi, zt, row_tables, idx, args)
        keys_out[key] = {
            'status': 'ok',
            'values': values,
            'spread': _slice_spread(values),
        }
    contrasts = {}
    for key, a, b in _parse_contrasts(args.contrast):
        if key not in slices:
            contrasts[f'{key}:{a},{b}'] = {'status': 'unavailable', 'reason': f'key {key!r} not in slices'}
            continue
        if key in keys_out and keys_out[key].get('status') != 'ok':
            contrasts[f'{key}:{a},{b}'] = {'status': 'unavailable', 'reason': keys_out[key].get('reason')}
            continue
        groups = _group_labels(slices[key])
        if a not in groups or b not in groups:
            contrasts[f'{key}:{a},{b}'] = {'status': 'unavailable', 'reason': f'missing labels a={a!r} b={b!r}', 'available': sorted(groups)}
            continue
        idx_a, idx_b = groups[a], groups[b]
        cell = {'status': 'ok', 'n_a': int(idx_a.numel()), 'n_b': int(idx_b.numel()), 'delta_b_minus_a': {}}
        for variant in row_tables:
            rows = row_tables[variant]['rows']
            variant_cell = {}
            for metric in ROW_METRICS:
                variant_cell[metric] = _bootstrap_diff(
                    _row_metric(rows, metric)[idx_a],
                    _row_metric(rows, metric)[idx_b],
                    replicates=int(args.bootstrap),
                    seed=int(args.seed),
                )
            cell['delta_b_minus_a'][variant] = variant_cell
        if int(idx_a.numel()) >= int(args.slice_min_n) and int(idx_b.numel()) >= int(args.slice_min_n):
            geom_a = {'image': _geometry_side(zi[idx_a], full_audit=False), 'text': _geometry_side(zt[idx_a], full_audit=False)}
            geom_b = {'image': _geometry_side(zi[idx_b], full_audit=False), 'text': _geometry_side(zt[idx_b], full_audit=False)}
            cell['geometry_delta_b_minus_a'] = _geometry_delta(geom_a, geom_b)
        else:
            cell['geometry_delta_b_minus_a'] = None
        contrasts[f'{key}:{a},{b}'] = cell
    return {'status': 'ok', 'keys': keys_out, 'contrasts': contrasts}


def _frame_track(blob: dict, args) -> dict:
    ks_raw = str(args.frame_ks or '').strip()
    if not ks_raw:
        return {'status': 'skipped', 'reason': 'frame_ks empty'}
    ks = tuple(int(x) for x in ks_raw.split(',') if x.strip())
    if not ks:
        return {'status': 'skipped', 'reason': 'frame_ks empty'}
    zi = _tensor(blob[args.image_key])
    zt = _tensor(blob[args.text_key])
    n = int(zi.size(0))
    cap = int(args.frame_max_rows or 0)
    used = n
    if cap > 0 and n > cap:
        g = torch.Generator(device='cpu').manual_seed(int(args.seed))
        idx = torch.randperm(n, generator=g)[:cap]
        zi, zt = zi[idx], zt[idx]
        used = cap
    min_eval = 16
    n_fit = max(16, int(round(used * float(args.frame_fit_frac))))
    if used - n_fit < min_eval or n_fit < 16:
        return {'status': 'unavailable', 'reason': f'rows_used={used} too small for fit/eval split', 'rows_used': used}
    fi, ft = zi[:n_fit], zt[:n_fit]
    ei, et = zi[n_fit:], zt[n_fit:]
    try:
        result = frame_ladder(fi, ft, ei, et, ks=ks, ridge=float(args.frame_ridge))
    except Exception as exc:  # noqa: BLE001
        return {'status': 'unavailable', 'reason': f'frame_ladder failed: {exc}', 'rows_used': used}
    return {
        'status': 'ok',
        'rows_used': used,
        'n_fit': int(n_fit),
        'n_eval': int(used - n_fit),
        'fit_frac': float(args.frame_fit_frac),
        'ks': list(ks),
        'ridge': float(args.frame_ridge),
        'seed': int(args.seed),
        'ladder': result,
        'boundary': 'post-hoc linear frames are fitted on fit rows only and evaluated on held-out eval rows; frame readout is not native Z alignment',
    }


def _external_track(specs: list[str], track_status: dict) -> dict:
    evidence = {}
    for name, path in _parse_named_specs(specs, '--external-json').items():
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        track = payload.get('track') if isinstance(payload, dict) else None
        track = str(track) if track else name
        status = payload.get('status') if isinstance(payload, dict) else None
        evidence[name] = {
            'path': str(path),
            'sha256': _sha256(path),
            'track': track,
            'status': status or 'external',
            'metrics': payload.get('metrics') if isinstance(payload, dict) else None,
            'boundary': payload.get('boundary') if isinstance(payload, dict) else None,
            'data': payload,
        }
        track_status[track] = str(status or 'external')
    return {
        'status': 'ok' if evidence else 'unavailable',
        'reason': None if evidence else 'no --external-json',
        'evidence': evidence,
    }


def _summary_arm(semantic: dict, geometry: dict, length: dict, slices: dict, frame: dict) -> dict:
    raw = (semantic.get('variants') or {}).get('raw', {}).get('retrieval') or {}
    centered = (semantic.get('variants') or {}).get('centered', {}).get('retrieval') or {}
    csls = (semantic.get('variants') or {}).get('csls', {}).get('retrieval') or {}
    ceiling = semantic.get('teacher_ceiling') or {}
    caption = semantic.get('caption_overlap') or {}
    g_img = (geometry.get('image') or {}) if isinstance(geometry.get('image'), dict) else {}
    g_txt = (geometry.get('text') or {}) if isinstance(geometry.get('text'), dict) else {}
    g_tok = ((geometry.get('text_tokens') or {}).get('geometry') or {}) if isinstance(geometry.get('text_tokens'), dict) else {}
    headline = {
        'i2t_top1_raw': raw.get('i2t', {}).get('top1'),
        't2i_top1_raw': raw.get('t2i', {}).get('top1'),
        'mean_top1_raw': raw.get('mean_top1'),
        'mean_mrr_raw': raw.get('mean_mrr'),
        'mean_top1_centered': centered.get('mean_top1'),
        'mean_mrr_centered': centered.get('mean_mrr'),
        'mean_top1_csls': csls.get('mean_top1') if csls else None,
        'mean_mrr_csls': csls.get('mean_mrr') if csls else None,
        'teacher_ceiling_mean_top1': ((ceiling.get('retrieval') or {}).get('mean_top1') if isinstance(ceiling, dict) else None),
        'share_of_teacher_ceiling_raw_mean_top1': ceiling.get('share_of_teacher_ceiling_raw_mean_top1') if isinstance(ceiling, dict) else None,
        'caption_i2t_share_top1': caption.get('i2t_semantic_share_top1') if isinstance(caption, dict) else None,
        'caption_random_share': caption.get('random_semantic_share') if isinstance(caption, dict) else None,
        'image_pr_over_d': g_img.get('pr_over_d'),
        'text_pr_over_d': g_txt.get('pr_over_d'),
        'image_excitation': g_img.get('excitation'),
        'text_excitation': g_txt.get('excitation'),
        'image_dead_dims': g_img.get('dead_dims'),
        'text_dead_dims': g_txt.get('dead_dims'),
        'text_token_pr_over_d': g_tok.get('pr_over_d'),
        'text_token_excitation': g_tok.get('excitation'),
    }
    if length.get('status') == 'ok':
        headline['length_contrast_name'] = length.get('contrast', {}).get('name')
        contrast_raw = ((length.get('contrast') or {}).get('row_metrics') or {}).get('raw') or {}
        headline['length_contrast_mean_top1_delta'] = (contrast_raw.get('mean_top1') or {}).get('delta')
        headline['length_contrast_mean_top1_ci95'] = (contrast_raw.get('mean_top1') or {}).get('ci95')
    if slices.get('status') == 'ok':
        headline['slice_keys'] = sorted((slices.get('keys') or {}).keys())
        headline['slice_contrasts'] = sorted((slices.get('contrasts') or {}).keys())
    if frame.get('status') == 'ok':
        lad = frame.get('ladder') or {}
        headline['frame_raw_mean_top1'] = ((lad.get('raw') or {}).get('i2t', {}).get('top1'))
        for key in sorted(lad):
            if key.startswith('cca_k'):
                headline[f'frame_{key}_i2t_top1'] = ((lad.get(key) or {}).get('i2t', {}).get('top1'))
    return {k: _clean(v) for k, v in headline.items()}


def run_bench(args) -> dict:
    feature_specs = _parse_named_specs(args.features, '--features')
    if not feature_specs:
        raise ValueError('--features 至少需要一个 name=path')
    slices = _load_slices(getattr(args, 'slices_json', '') or None)
    captions_all = None
    if getattr(args, 'eval_pt', ''):
        ev = torch.load(args.eval_pt, map_location='cpu', weights_only=False)
        captions_all = list(ev.get('captions') or [])
    warnings: list[str] = []
    provenance_arms = {}
    tracks_sem, tracks_geom, tracks_len, tracks_slice, tracks_frame = {}, {}, {}, {}, {}
    summary_arms = {}
    track_status = {
        'semantic_alignment': 'ok',
        'geometry_anticollapse': 'ok',
        'length_boundary': 'ok',
        'metadata_slices': 'ok' if slices is not None else 'unavailable',
        'frame_calibration': 'ok',
        'source_consumption': 'unavailable',
        'decoder_consumption': 'unavailable',
    }
    for arm_name, path in feature_specs.items():
        loaded = _load_feature_blob(path)
        blob_full, meta = loaded['blob'], loaded['meta']
        for key in (args.image_key, args.text_key):
            if key not in blob_full:
                raise ValueError(f'{arm_name}: 缺少键 {key}；现有键={sorted(map(str, blob_full.keys()))[:20]}')
        zi_full = _tensor(blob_full[args.image_key])
        zt_full = _tensor(blob_full[args.text_key])
        if zi_full.ndim != 2 or zt_full.ndim != 2 or zi_full.size(0) != zt_full.size(0):
            raise ValueError(f'{arm_name}: 需要同 N 的 [N,d] 图像/文本行，得到 {tuple(zi_full.shape)} / {tuple(zt_full.shape)}')
        n_full = int(zi_full.size(0))
        if n_full < 2:
            raise ValueError(f'{arm_name}: 至少需要 2 行，得到 {n_full}')
        if not bool(torch.isfinite(zi_full).all()) or not bool(torch.isfinite(zt_full).all()):
            raise ValueError(f'{arm_name}: 特征含非有限值')
        max_rows = int(getattr(args, 'max_rows', 0) or 0)
        row_index = None
        if max_rows > 0 and n_full > max_rows:
            g = torch.Generator(device='cpu').manual_seed(int(args.seed))
            row_index = torch.randperm(n_full, generator=g)[:max_rows].sort().values
        blob = _select_rows(blob_full, row_index)
        zi = _tensor(blob[args.image_key])
        zt = _tensor(blob[args.text_key])
        n = int(zi.size(0))
        row_tables = _row_tables(zi, zt, int(args.csls_k))
        captions = None
        if captions_all is not None:
            if len(captions_all) == n_full:
                captions = [captions_all[int(i)] for i in (row_index if row_index is not None else torch.arange(n_full))]
            else:
                warnings.append(f'{arm_name}: eval_pt captions 行数 {len(captions_all)} != 特征行数 {n_full}，跳过 caption_overlap')
        semantic = _semantic_track(blob, row_tables, args, captions)
        geometry = {
            'status': 'ok',
            'image': _geometry_side(zi, full_audit=True),
            'text': _geometry_side(zt, full_audit=True),
            'text_tokens': _token_geometry(blob, args),
        }
        length = _length_track(zi, zt, blob, row_tables, args)
        slices_arm = None
        if slices is not None:
            slices_for_arm = {}
            for key, labels in slices.items():
                if len(labels) != n_full:
                    slices_for_arm[key] = labels  # 交给 track 报长度不匹配
                    warnings.append(f'{arm_name}: slices key {key!r} 长度 {len(labels)} != 特征行数 {n_full}')
                elif row_index is not None:
                    slices_for_arm[key] = [labels[int(i)] for i in row_index]
                else:
                    slices_for_arm[key] = labels
            slices_arm = _metadata_slices_track(zi, zt, row_tables, slices_for_arm, args)
        else:
            slices_arm = _metadata_slices_track(zi, zt, row_tables, None, args)
        frame = _frame_track(blob, args)
        tracks_sem[arm_name] = semantic
        tracks_geom[arm_name] = geometry
        tracks_len[arm_name] = length
        tracks_slice[arm_name] = slices_arm
        tracks_frame[arm_name] = frame
        summary_arms[arm_name] = _summary_arm(semantic, geometry, length, slices_arm, frame)
        provenance_arms[arm_name] = {
            'path': str(path),
            'sha256': _sha256(path),
            'n_rows_full': n_full,
            'n_rows_used': n,
            'keys': sorted(map(str, blob_full.keys())),
            'meta': meta,
            'row_index_saved': row_index is not None,
        }
    def _agg_status(values: list[str]) -> str:
        if not values:
            return 'unavailable'
        if all(v == 'ok' for v in values):
            return 'ok'
        if any(v == 'ok' for v in values):
            return 'partial'
        return values[0]

    track_status['length_boundary'] = _agg_status([str(v.get('status')) for v in tracks_len.values()])
    track_status['frame_calibration'] = _agg_status([str(v.get('status')) for v in tracks_frame.values()])
    if slices is not None:
        track_status['metadata_slices'] = _agg_status([str(v.get('status')) for v in tracks_slice.values()])
    external = _external_track(getattr(args, 'external_json', []) or [], track_status)
    baseline = getattr(args, 'baseline', '') or next(iter(feature_specs))
    if baseline not in summary_arms:
        raise ValueError(f'--baseline {baseline!r} 不在 arms {sorted(summary_arms)} 中')
    deltas = {}
    base_prov = provenance_arms[baseline]
    for arm_name, summary in summary_arms.items():
        if arm_name == baseline:
            continue
        prov = provenance_arms[arm_name]
        same_n = prov['n_rows_used'] == base_prov['n_rows_used']
        same_eval = None
        if isinstance(prov.get('meta'), dict) and isinstance(base_prov.get('meta'), dict):
            a, b = prov['meta'].get('eval_sha256'), base_prov['meta'].get('eval_sha256')
            if a and b:
                same_eval = a == b
        if not same_n:
            warnings.append(f'{arm_name}: rows_used {prov["n_rows_used"]} != baseline {base_prov["n_rows_used"]}，跳过数值 delta')
            deltas[arm_name] = {'skipped': True, 'reason': 'rows_used mismatch'}
            continue
        if same_eval is False:
            warnings.append(f'{arm_name}: eval_sha256 与 baseline 不一致，delta 仅作参考')
        cell = {}
        for key, value in summary.items():
            base_value = summary_arms[baseline].get(key)
            if isinstance(value, numbers.Real) and isinstance(base_value, numbers.Real):
                cell[key] = float(value) - float(base_value)
        deltas[arm_name] = {
            'baseline': baseline, 'same_n': same_n, 'same_eval_sha256': same_eval,
            'delta': _clean(cell),
            'interpretation': 'delta values are descriptive; PR/rank/spectrum deltas are spectrum-shape changes, not collapse-health improvements',
        }
    report = {
        'schema': SCHEMA,
        'args': _clean(vars(args)),
        'provenance': {
            'arms': _clean(provenance_arms),
            'baseline': baseline,
            'protocol': {
                'image_key': args.image_key,
                'text_key': args.text_key,
                'teacher_keys': [args.teacher_image_key, args.teacher_text_key],
                'text_length_key': args.text_length_key,
                'csls_k': int(args.csls_k),
                'slice_min_n': int(args.slice_min_n),
                'bootstrap': int(args.bootstrap),
                'seed': int(args.seed),
                'length_bins': int(args.length_bins),
                'frame_ks': str(args.frame_ks),
                'frame_fit_frac': float(args.frame_fit_frac),
                'frame_max_rows': int(args.frame_max_rows),
            },
        },
        'track_status': track_status,
        'tracks': {
            'semantic_alignment': {'arms': tracks_sem},
            'geometry_anticollapse': {
                'arms': tracks_geom,
                'interpretation': 'PR/rank99/excitation/spectrum deltas are spectrum-shape changes, not collapse-health improvements',
            },
            'length_boundary': {'arms': tracks_len},
            'metadata_slices': {'arms': tracks_slice},
            'frame_calibration': {'arms': tracks_frame},
            'external_evidence': external,
        },
        'summary': {
            'arms': summary_arms,
            'baseline': baseline,
            'delta_vs_baseline': deltas,
        },
        'warnings': warnings,
        'boundary': BOUNDARY,
    }
    return _clean(report)


def self_test(seed: int = 0) -> dict:
    """合成特征上的端到端自检；不依赖外部文件。"""
    import tempfile
    from argparse import Namespace
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    n, d, r = 128, 32, 4
    s = torch.randn(n, r, generator=g)
    ai = torch.randn(d, r, generator=g)
    at = ai + 0.05 * torch.randn(d, r, generator=g)
    zi = s @ ai.t() + 0.08 * torch.randn(n, d, generator=g) + 1.0 * torch.randn(d, generator=g)
    zt = s @ at.t() + 0.08 * torch.randn(n, d, generator=g) + 1.0 * torch.randn(d, generator=g)
    bi = torch.randn(48, r, generator=g)
    bt = bi + 0.05 * torch.randn(48, r, generator=g)
    ti = s @ bi.t() + 0.05 * torch.randn(n, 48, generator=g)
    tt = s @ bt.t() + 0.05 * torch.randn(n, 48, generator=g)
    lens = torch.randint(3, 24, (n,), generator=g)
    text_z = torch.randn(n, 5, 16, generator=g)
    text_valid = torch.zeros(n, 5, dtype=torch.bool)
    text_valid[:, :3] = True
    colors = ['red', 'blue', 'green', 'black', 'white', 'brown', 'pink', 'gray']
    cluster = s.argmax(dim=1)
    captions = [f'{colors[int(c) % len(colors)]} common alpha beta' for c in cluster]
    slices = {
        'row_slices': {
            'condition': ['a' if i % 2 == 0 else 'b' for i in range(n)],
            'split': ['seen' if i % 3 else 'heldout' for i in range(n)],
        }
    }
    external = {'track': 'source_consumption', 'status': 'ok', 'metrics': {'delta_ce': 0.12}, 'boundary': 'synthetic external evidence'}
    args = Namespace(
        features=[], baseline='a', image_key='image_final_mean', text_key='text_final_mean',
        teacher_image_key='image_pool', teacher_text_key='text_pool', text_length_key='text_length',
        text_tokens_key='text_z', text_valid_key='text_valid', eval_pt='', slices_json='', contrast=['split:seen,heldout'],
        csls_k=10, length_bins=3, frame_ks='8,16', frame_fit_frac=0.5, frame_max_rows=128, frame_ridge=0.001,
        slice_min_n=8, bootstrap=200, seed=int(seed), max_rows=0, max_token_rows=10000,
        caption_min_df=4, caption_max_df=0.8, caption_top_words=20, external_json=[], output='',
    )
    with tempfile.TemporaryDirectory(prefix='frozen_z_bench_') as td:
        td_path = Path(td)
        blob_a = {
            'image_final_mean': zi, 'text_final_mean': zt,
            'image_pool': ti, 'text_pool': tt,
            'text_length': lens, 'text_z': text_z, 'text_valid': text_valid,
            'meta': {'eval_sha256': 'synthetic', 'ckpt': 'synthetic-a'},
        }
        perm = torch.randperm(n, generator=g)
        blob_b = dict(blob_a)
        blob_b['text_final_mean'] = zt[perm]
        blob_b['text_pool'] = tt[perm]
        blob_b['text_length'] = lens[perm]
        blob_b['text_z'] = text_z[perm]
        blob_b['text_valid'] = text_valid[perm]
        blob_b['meta'] = {'eval_sha256': 'synthetic', 'ckpt': 'synthetic-b-shuffled'}
        path_a, path_b = td_path / 'a.pt', td_path / 'b.pt'
        torch.save(blob_a, path_a)
        torch.save(blob_b, path_b)
        slices_path = td_path / 'slices.json'
        slices_path.write_text(json.dumps(slices), encoding='utf-8')
        external_path = td_path / 'external.json'
        external_path.write_text(json.dumps(external), encoding='utf-8')
        eval_path = td_path / 'eval.pt'
        torch.save({'captions': captions}, eval_path)
        args.features = [f'a={path_a}', f'b={path_b}']
        args.slices_json = str(slices_path)
        args.external_json = [f'source_consumption={external_path}']
        args.eval_pt = str(eval_path)
        args.output = str(td_path / 'report.json')
        report = run_bench(args)
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False), encoding='utf-8')
        saved = json.loads(Path(args.output).read_text(encoding='utf-8'))
        sem = report['tracks']['semantic_alignment']['arms']['a']
        raw = sem['variants']['raw']['retrieval']
        cen = sem['variants']['centered']['retrieval']
        geom = report['tracks']['geometry_anticollapse']['arms']['a']
        length = report['tracks']['length_boundary']['arms']['a']
        sl = report['tracks']['metadata_slices']['arms']['a']
        frame = report['tracks']['frame_calibration']['arms']['a']
        ext = report['tracks']['external_evidence']
        delta = report['summary']['delta_vs_baseline'].get('b', {}).get('delta', {})
        checks = {
            'schema': report['schema'] == SCHEMA,
            'saved_matches': saved['schema'] == SCHEMA,
            'raw_above_chance': raw['mean_top1'] > raw['chance_top1'] * 2,
            'centered_above_chance': cen['mean_top1'] > cen['chance_top1'] * 2,
            'teacher_ceiling_present': (sem.get('teacher_ceiling') or {}).get('valid', True) is not False,
            'caption_overlap_valid': (sem.get('caption_overlap') or {}).get('valid') is True,
            'geometry_valid': bool((geom.get('image') or {}).get('valid')) and bool((geom.get('text') or {}).get('valid')),
            'token_geometry_ok': (geom.get('text_tokens') or {}).get('status') == 'ok',
            'length_ok': length.get('status') == 'ok' and len(length.get('bins', [])) >= 2,
            'slices_ok': sl.get('status') == 'ok' and 'split:seen,heldout' in (sl.get('contrasts') or {}),
            'frame_ok': frame.get('status') == 'ok',
            'external_ok': ext.get('status') == 'ok' and report['track_status'].get('source_consumption') == 'ok',
            'shuffled_arm_lower': delta.get('mean_top1_raw') is not None and delta['mean_top1_raw'] < 0,
        }
        return {
            'ok': all(checks.values()),
            'seed': int(seed),
            'checks': checks,
            'headline_a': report['summary']['arms']['a'],
            'delta_b_minus_a': delta,
        }
