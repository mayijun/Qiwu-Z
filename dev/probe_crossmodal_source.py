'配对测量图像 source 对文本条件 CE 的边际影响（通用只读诊断）。\n\n用法：\n  python dev/probe_crossmodal_source.py CKPT MANIFEST --samples 16 --output out.json\n\n对同一文本上下文与确定性 mask，比较 own / other / zero-attention：\n- other：另一条样本的图像 source；\n- zero-attention：仅把 reader 的 _attend 输出置零，保留 query 残差与 MLP。\nCE 用 fp32 logits 计算，避免 bf16 把微小差异量化为 0。\n\n边界：这不是检索、配对准确率或语义对齐证明；只覆盖指定 checkpoint、\n数据采样、mask 和样本数。不修改权重，不保存梯度或优化器状态。\n';import argparse,hashlib,json,statistics,sys;from pathlib import Path;from unittest import mock;import torch,torch.nn.functional as F;sys.path.insert(0,str(Path(__file__).resolve().parents[1]));from data_prepare.hf_datasets import mixture_iterator;from inference.run import load_checkpoint;from training.losses import text_reconstruction_loss;from dev.common.ckpt import text_content_mask;from dev.common.reader import scale_reader_query_residual;from model.source_word_readout import SourceWordReadout,source_word_scores


def apply_query_mask(ids, content_mask, pad_id, mask_id, mode, loss_mask=None):
    """Apply the requested query protocol without changing target positions."""
    if mode not in ('content', 'all_valid', 'none'):
        raise ValueError(f'unknown query mask: {mode}')
    masked = ids.clone()
    if loss_mask is not None:
        masked[loss_mask] = mask_id
    if mode == 'content':
        masked[content_mask] = mask_id
    elif mode == 'all_valid':
        masked[ids != pad_id] = mask_id
    return masked


def fixed_eval_row(skip, index):
    """Fixed-eval rows advance by one per requested sample, not two."""
    if skip < 0 or index < 0:
        raise ValueError('skip and index must be non-negative')
    return int(skip + index)


def teacher_global_projection(cfg, teacher_dim, device):
    """Reconstruct §2.2.30's fixed JL map with the exact float64 QR recipe."""
    dim = int(cfg.dim)
    if dim > int(teacher_dim):
        raise ValueError('teacher g requires dim <= teacher_dim')
    seed = int(getattr(cfg, 'teacher_global_token_seed', 20261211))
    gen = torch.Generator(device='cpu').manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(
        int(teacher_dim), dim, generator=gen, dtype=torch.float64))
    w = q.float().t() * (float(teacher_dim) / dim) ** 0.5
    return w.to(device=device)


def teacher_global_token(pooler, projection, dim, dtype):
    """LN(R t) as one [B,1,d] source token; no training or queue update."""
    g = F.layer_norm(pooler.detach().float() @ projection.t(), (int(dim),))
    return g.to(dtype=dtype).unsqueeze(1)


def paired_bootstrap(rows, own_key, other_key, *, bootstrap=2000,
                     seed=20261213):
    """Paired sequence-level other-minus-own CE difference and CI."""
    own = [float(r[own_key]) for r in rows]
    other = [float(r[other_key]) for r in rows]
    deltas = [b - a for a, b in zip(own, other)]
    n = len(deltas)
    if n == 0:
        return {'n': 0, 'valid': False}
    out = {
        'n': n, 'valid': True, 'own_key': own_key, 'other_key': other_key,
        'own_ce_mean': sum(own) / n, 'other_ce_mean': sum(other) / n,
        'other_minus_own_mean': sum(deltas) / n,
        'other_worse_count': sum(x > 0 for x in deltas),
        'own_better_count': sum(x < 0 for x in deltas),
        'delta_sum': sum(deltas),
    }
    if n < 2 or int(bootstrap) <= 0:
        out['paired_bootstrap95'] = None
        return out
    import numpy as np
    values = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(int(bootstrap), dtype=np.float64)
    for i in range(int(bootstrap)):
        means[i] = values[rng.integers(0, n, n)].mean()
    out['paired_bootstrap95'] = [float(x) for x in np.quantile(
        means, [0.025, 0.975])]
    return out


def finalize_image_z_prior(*, n, pooled_sum, position_sum, position_count,
                           dim, max_positions):
    """Finalize train-only marginal image-Z sources in fp32.

    ``pooled_sum`` is the sum of per-image masked means; ``position_sum`` and
    ``position_count`` accumulate each grid position independently.  Thus the
    global prior gives every image equal weight, while the positional prior is
    the mean image-Z layout at each valid position (not a source position code).
    """
    if int(n) <= 0:
        raise ValueError("image prior requires at least one training row")
    if int(dim) <= 0 or int(max_positions) <= 0:
        raise ValueError("dim and max_positions must be positive")
    if pooled_sum.shape != (int(dim),):
        raise ValueError("pooled_sum has the wrong shape")
    if position_sum.shape != (int(max_positions), int(dim)):
        raise ValueError("position_sum has the wrong shape")
    if position_count.shape != (int(max_positions),):
        raise ValueError("position_count has the wrong shape")
    if not torch.isfinite(pooled_sum).all() or not torch.isfinite(position_sum).all():
        raise ValueError("non-finite image prior accumulator")
    if (position_count < 0).any():
        raise ValueError("negative position count")
    global_mean = pooled_sum / float(n)
    valid = position_count > 0
    safe_count = position_count.clamp_min(1).unsqueeze(-1)
    position_mean = position_sum / safe_count
    position_mean = position_mean * valid.unsqueeze(-1).to(position_mean.dtype)
    return {
        "global": global_mean.reshape(1, 1, int(dim)),
        "position": position_mean.reshape(1, int(max_positions), int(dim)),
        "position_valid": valid.reshape(1, int(max_positions)),
        "n": int(n),
        "position_count": position_count,
    }


def categorical_nll_from_counts(counts, targets, smoothing=0.1):
    """Average NLL/top1 for a smoothed categorical count vector."""
    counts = counts.float()
    total = counts.sum()
    if total <= 0:
        raise ValueError("categorical prior needs positive counts")
    probs = (counts + float(smoothing)) / (
        total + float(smoothing) * counts.numel())
    targets = targets.long().flatten().to(probs.device)
    nll = -probs[targets].log().mean()
    prediction = int(probs.argmax())
    return {
        "ce": float(nll),
        "top1": float((targets == prediction).float().mean()),
        "prediction_token_id": prediction,
        "n_targets": int(targets.numel()),
    }


def sparse_top1(logits, target_ids):
    """Top-1 accuracy over the sparse CE rows returned by the decoder."""
    if target_ids.numel() == 0:
        return None
    if logits.ndim != 2 or logits.size(0) != target_ids.numel():
        raise ValueError("sparse logits and targets must have matching row counts")
    return float((logits.argmax(dim=-1) == target_ids).float().mean())


def donor_target_cells(own_ids, donor_ids, donor_content, target_mask):
    """Same-position donor token indices for each valid own target cell.

    Returns ``positions`` [K,L], ``token_ids`` [K,L] (-1 invalid), and
    ``valid`` [K,L].  Batch size is currently one for the source probe.
    """
    if own_ids.shape != donor_ids.shape or own_ids.shape != target_mask.shape:
        raise ValueError('own/donor ids and target mask must have the same shape')
    if own_ids.ndim != 2:
        raise ValueError('expected [B,L] token ids')
    valid = target_mask.clone()
    valid &= donor_content
    valid &= donor_ids >= 0
    token_ids = donor_ids.masked_fill(~valid, -1)
    positions = torch.arange(own_ids.size(1)).view(1, -1).expand_as(own_ids)
    return positions, token_ids, valid


def sparse_target_positions(target_mask, ce_mask):
    """Map sparse CE rows to absolute positions; batch size one only."""
    if target_mask.shape != ce_mask.shape or target_mask.size(0) != 1:
        raise ValueError('sparse target mapping expects equal [1,L] masks')
    positions = torch.nonzero(ce_mask[0], as_tuple=False).flatten()
    if not torch.equal(positions, torch.nonzero(target_mask[0], as_tuple=False).flatten()):
        raise ValueError('CE rows and target positions differ')
    return positions


def position_reader_logit_records(*, index, positions, content_positions,
                                 token_ids, content_mask, valid_length,
                                 ce_own, ce_other, ce_zero,
                                 reader_own, reader_other, reader_zero,
                                 logits_own, logits_other, logits_zero,
                                 sparse_mask, ids):
    """Build optional per-position records from already computed tensors."""
    rows = []
    reader_delta = (reader_other.float() - reader_own.float()).abs().mean(-1)[0]
    reader_zero_delta = (reader_zero.float() - reader_own.float()).abs().mean(-1)[0]
    own_target = logits_own.float().gather(-1, ids[sparse_mask].unsqueeze(-1)).squeeze(-1)
    other_target = logits_other.float().gather(-1, ids[sparse_mask].unsqueeze(-1)).squeeze(-1)
    zero_target = logits_zero.float().gather(-1, ids[sparse_mask].unsqueeze(-1)).squeeze(-1)
    for row, pos in enumerate(positions.tolist()):
        rows.append({
            'index': int(index), 'position': int(pos),
            'content_position': int(content_positions[0, pos]),
            'token_id': int(token_ids[0, pos]),
            'is_content': bool(content_mask[0, pos]),
            'valid_length': int(valid_length),
            'own_ce': float(ce_own[0, pos]),
            'other_ce': float(ce_other[0, pos]),
            'zero_attention_ce': float(ce_zero[0, pos]),
            'reader_z_absdiff_other_vs_own': float(reader_delta[pos]),
            'reader_z_absdiff_zeroattn_vs_own': float(reader_zero_delta[pos]),
            'target_logit_own': float(own_target[row]),
            'target_logit_other_minus_own': float(other_target[row] - own_target[row]),
            'target_logit_zero_minus_own': float(zero_target[row] - own_target[row]),
        })
    return rows


def position_dose_summary(records, *, bootstrap=2000, seed=20261213):
    """Sequence-clustered descriptive dose statistics for token records.

    Tokens are nested in query sequences; bootstrap resamples sequence means,
    never treats token rows as independent queries.  These associations do not
    establish source selection, donor decoding or causality.
    """
    import numpy as np
    if not records:
        return {'valid': False, 'reason': 'NO_TOKEN_RECORDS'}
    indices = sorted({int(r['index']) for r in records})
    index_set = {idx: np.array([r['index'] == idx for r in records]) for idx in indices}

    def rank(x):
        x = np.asarray(x, dtype=np.float64)
        order = np.argsort(x, kind='mergesort')
        sx = x[order]
        out = np.empty(x.size, dtype=np.float64)
        i = 0
        while i < x.size:
            j = i + 1
            while j < x.size and sx[j] == sx[i]:
                j += 1
            out[order[i:j]] = (i + j - 1) / 2.0 + 1.0
            i = j
        return out

    def pearson(x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        x, y = x - x.mean(), y - y.mean()
        den = float(np.linalg.norm(x) * np.linalg.norm(y))
        return float(x @ y / den) if den > 0 else None

    def spearman(x, y):
        return pearson(rank(x), rank(y))

    def number(value):
        return np.nan if value is None else value

    def values(getter):
        return np.array([number(getter(r)) for r in records], dtype=np.float64)

    def sequence_means(x):
        means = []
        for idx in indices:
            v = x[index_set[idx]]
            v = v[np.isfinite(v)]
            means.append(float(v.mean()) if v.size else np.nan)
        return np.asarray(means)

    def within_centered(x):
        out = np.full_like(x, np.nan, dtype=np.float64)
        for idx in indices:
            mask = index_set[idx]
            v = x[mask]
            finite = np.isfinite(v)
            if finite.any():
                out[mask] = v - np.nanmean(v)
        return out

    def pair(xget, yget, *, absolute_y=False):
        x = values(xget)
        y = values(yget)
        if absolute_y:
            y = np.abs(y)
        finite = np.isfinite(x) & np.isfinite(y)
        sx, sy = sequence_means(x), sequence_means(y)
        ok = np.isfinite(sx) & np.isfinite(sy)
        sx, sy = sx[ok], sy[ok]
        if sx.size < 3:
            return {'n_sequences': int(sx.size), 'valid': False}
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(int(bootstrap)):
            take = rng.integers(0, sx.size, sx.size)
            boots.append(spearman(sx[take], sy[take]))
        boots = np.asarray(
            [np.nan if value is None else value for value in boots], dtype=np.float64)
        if np.isfinite(boots).sum() < 10:
            return {'n_sequences': int(sx.size), 'valid': False,
                    'reason': 'TOO_FEW_FINITE_BOOTSTRAP_DRAWS'}
        lo, hi = np.nanquantile(boots, [0.025, 0.975])
        xc, yc = within_centered(x), within_centered(y)
        within_ok = np.isfinite(xc) & np.isfinite(yc)
        return {
            'valid': True, 'n_sequences': int(sx.size),
            'n_tokens': int(finite.sum()),
            'token_spearman_pooled': spearman(x[finite], y[finite]),
            'sequence_mean_spearman': spearman(sx, sy),
            'sequence_mean_pearson': pearson(sx, sy),
            'sequence_bootstrap95_spearman': [float(lo), float(hi)],
            'within_sequence_centered_pearson': pearson(xc[within_ok], yc[within_ok]),
            'sequence_mean_median_x': float(np.nanmedian(sx)),
            'sequence_mean_median_y': float(np.nanmedian(sy)),
            'bootstrap_samples': int(bootstrap), 'bootstrap_unit': 'query sequence',
        }

    other_reader = lambda r: r.get('reader_z_absdiff_other_vs_own', np.nan)
    zero_reader = lambda r: r.get('reader_z_absdiff_zeroattn_vs_own', np.nan)
    summary = {
        'valid': True, 'n_sequences': len(indices), 'n_tokens': len(records),
        'pairs': {
            'other_reader_vs_abs_target_logit': pair(
                other_reader,
                lambda r: r.get('target_logit_other_minus_own', np.nan), absolute_y=True),
            'other_reader_vs_abs_ce': pair(
                other_reader,
                lambda r: number(r.get('other_ce')) - number(r.get('own_ce')), absolute_y=True),
            'other_reader_vs_signed_ce': pair(
                other_reader,
                lambda r: number(r.get('other_ce')) - number(r.get('own_ce'))),
            'zero_reader_vs_abs_target_logit': pair(
                zero_reader,
                lambda r: r.get('target_logit_zero_minus_own', np.nan), absolute_y=True),
            'zero_reader_vs_abs_ce': pair(
                zero_reader,
                lambda r: number(r.get('zero_attention_ce')) - number(r.get('own_ce')),
                absolute_y=True),
        },
        'boundary': 'Descriptive association; sequence means and within-sequence '
                    'centering answer different questions. No causal source-selection '
                    'or decoder-ignore conclusion. Donor shift is lexical, not full CE.',
    }
    donor = [r for r in records if 'donor_logit_other_minus_own' in r
             and not r.get('donor_token_same_as_own', True)]
    if donor:
        x = values(other_reader)[np.array([
            'donor_logit_other_minus_own' in r and not r.get('donor_token_same_as_own', True)
            for r in records])]
        signed = values(lambda r: r.get('donor_logit_other_minus_own', np.nan))[np.array([
            'donor_logit_other_minus_own' in r and not r.get('donor_token_same_as_own', True)
            for r in records])]
        own_shift = values(lambda r: r.get('own_token_logit_other_minus_own', np.nan))[np.array([
            'donor_logit_other_minus_own' in r and not r.get('donor_token_same_as_own', True)
            for r in records])]
        summary['donor'] = {
            'n_different_cells': len(donor),
            'mean_signed_logit_other_minus_own': float(np.nanmean(signed)),
            'positive_count': int((signed > 0).sum()),
            'mean_abs_logit_shift': float(np.nanmean(np.abs(signed))),
            'reader_vs_signed_spearman': spearman(x, signed),
            'reader_vs_abs_spearman': spearman(x, np.abs(signed)),
            'reader_vs_own_token_signed_spearman': spearman(x, own_shift),
        }
    return summary


SOURCE_VIEW = 'full'
SOURCE_VIEW_METADATA = {}


def apply_source_view(tokens, valid, view, *, seed=123, row_index=0):
	"""§2.2.110 只读反事实：full/mean/centered/shuffle_within 源视图。

	``shuffle_within`` 只置换每个样本自己的有效最终 Z token；保持 token 多重集合、
	均值和范数，破坏的是最终序列顺序/局部邻接，不是原始 patch 位置编码。
	"""
	if view == 'full' or tokens is None:
		return tokens, valid
	v = valid.unsqueeze(-1).to(tokens.dtype)
	n = valid.sum(dim=1, keepdim=True).clamp_min(1).to(tokens.dtype)
	mean = (tokens * v).sum(dim=1, keepdim=True) / n.unsqueeze(-1)
	if view == 'mean':
		return mean.expand_as(tokens) * v, valid
	if view == 'centered':
		return (tokens - mean) * v, valid
	if view == 'shuffle_within':
		out = tokens.clone()
		for b in range(tokens.size(0)):
			pos = valid[b].nonzero(as_tuple=False).flatten()
			if pos.numel() > 1:
				gen = torch.Generator(device=tokens.device).manual_seed(
					int(seed) + 1000003 * (int(row_index) + 1) + b)
				perm = pos[torch.randperm(pos.numel(), generator=gen, device=tokens.device)]
				out[b, pos] = tokens[b, perm]
		return out, valid
	raise ValueError(f'unknown source view: {view}')


def main(argv=None):
	p=argparse.ArgumentParser(description=__doc__);p.add_argument('ckpt');p.add_argument('manifest',nargs='?');p.add_argument('--eval-pt',default=None,help='可选 dev/export_eval_set.py 固定评测集；此时 skip/samples 按全局行号索引，other 取当前顺序下一条');p.add_argument('--samples',type=int,default=16);p.add_argument('--all-mask-query',action='store_true',help='等价于 --query-mask all_valid（保留旧调用）');p.add_argument('--query-mask',choices=('content','all_valid','none'),default=None,help='content=只遮蔽非特殊内容 token（C224 协议）；all_valid=遮蔽所有非 pad；none=不额外遮蔽。默认由 --all-mask-query 推导');p.add_argument('--all-valid-targets',action='store_true',help='CE 评估全部有效文本位置，而非固定奇数内容位置');p.add_argument('--token-breakdown',action='store_true',help='额外按非特殊内容词/特殊token汇总逐位置CE；只影响诊断输出');p.add_argument('--token-records',action='store_true',help='保存每个目标位置的own/other/zero CE、位置、token id与内容标记；需同时--token-breakdown');p.add_argument('--donor-token-contrast',action='store_true',help='在相同 own 目标位置额外聚集 other caption token logit，用于 donor lexical shift；只适用于 image source + content/all_valid query');p.add_argument('--attention-gains',type=float,nargs='+',default=[],help='只读缩放 _attend 原始输出；会被后续 LayerNorm 基本抵消，用于验证尺度不变性');p.add_argument('--residual-gains',type=float,nargs='+',default=[],help='只读缩放 norm1(_attend) 后的残差分支；1=原始，作用在 q+gain*norm1(h)');p.add_argument('--query-residual-scale',type=float,default=1.,help='诊断缩放 reader 残差 q：g 时 x=g*q+norm1(h)；0 不移除注意力 Q，只移除残差 q');p.add_argument('--direct-text-baseline',action='store_true',help='额外把干净 online 文本 Z 直接送入 text_decoder（绕过 reader/query）');p.add_argument('--decoder-z-baselines',action='store_true',help='C260：额外将 zero/mean/constant 同形 Z 直接送入 text_decoder，检验其对 Z 的敏感性；需配合 --direct-text-baseline');p.add_argument('--train-text-unigram-samples',type=int,default=0,help='C260：从 train 流前 N 条 caption 估计 unigram/内容位置 unigram，并在相同 CE 目标上评分；0=关闭');p.add_argument('--decoder-valid',action='store_true',help='C47：own/other/zero 文本 decoder 接收目标 valid；默认保持历史 no-valid 训练路径');p.add_argument('--decoder-fp32',action='store_true',help='仅将text_decoder权重/输入转fp32；编码器/reader仍bf16，用于评分精度审计');p.add_argument('--source-kind',choices=['image','text'],default='image',help='image=正常图像源；text=干净文本 Z 的 oracle 通路上限，不是可训练跨模态方案');p.add_argument('--teacher-g-source',action='store_true',help='额外用冻结图像教师 pooler 的固定 JL g 做 g-only/content+g/other-g 反事实；只适用于 image source');p.add_argument('--train-image-prior-samples',type=int,default=0,help='C260：仅用 train 流前 N 张图的在线 image Z 估计全局/逐位置边际源，并对 eval 反事实评分；0=关闭');p.add_argument('--bootstrap',type=int,default=2000,help='逐序列配对 bootstrap 次数；0=只算描述统计');p.add_argument('--seed',type=int,default=123);p.add_argument('--skip',type=int,default=0,help='按固定数据流顺序先跳过的样本数；用于不同 eval 窗口');p.add_argument('--shuffle-buffer',type=int,default=0);p.add_argument('--split',choices=['eval','train'],default='eval',help='eval=manifest eval（默认）；train=manifest train（训练分布探针，不等于已记忆样本）');p.add_argument('--output',required=True);p.add_argument('--device',choices=('cuda','cpu'),default=None,help='cuda（默认，bf16）或 cpu（fp32 只读；用于 GPU 被占用时的离线预检）');p.add_argument('--source-word-readout-weight',type=float,default=0.,help='C344 预检：加性源词读出权重（0=关闭；正=用恒等 P 的 logsumexp 读出加到文本 CE logits）');p.add_argument('--source-word-readout-tau',type=float,default=1.);p.add_argument('--source-word-readout-chunk',type=int,default=64);p.add_argument('--source-word-readout-init',default=None,help='caption-bag 预热的 P 文件（dev/fit_source_word_readout.py 产物；空=恒等）');p.add_argument('--source-view',choices=('full','mean','centered','shuffle_within'),default='full',help='§2.2.110 源 token 视图：full 原始；mean 只留每图均值；centered 去每图均值；shuffle_within 仅置换每个样本自己的有效最终 Z token，保持多重集合/均值/范数并破坏最终序列顺序（不是原始 patch 位置消融；只读反事实，同时作用于 own/other）');p.add_argument('--semantic-oracle-anchor',default=None,help='C380: optional frozen [K,d] word-anchor .pt; add caption-positive, count-matched random and all-word source diagnostics. Oracle contains answer words and is not trainable evidence.');args=p.parse_args(argv)
	global SOURCE_VIEW;SOURCE_VIEW=args.source_view
	SOURCE_VIEW_METADATA.update({
		'view':args.source_view,
		'seed':int(args.seed),
		'row_index_semantics':'zero-based successful-loop sample index i; generator also includes batch row b; own/other/prior calls for the same i use the same permutation',
		'shuffle_within_boundary':'per-sample permutation of valid final online Z tokens only; token multiset, mean and Frobenius norm are preserved up to permutation; this is not an original patch-position, embedding-row or encoder-ablation test',
	})
	if args.token_records and not args.token_breakdown:p.error('--token-records requires --token-breakdown')
	if args.query_mask is None:args.query_mask='all_valid' if args.all_mask_query else 'none'
	if args.all_mask_query and args.query_mask!='all_valid':p.error('--all-mask-query conflicts with --query-mask '+args.query_mask)
	if args.donor_token_contrast and (args.source_kind!='image' or args.query_mask=='none'):
		p.error('--donor-token-contrast requires image source and an explicit masked query')
	if args.teacher_g_source and args.source_kind!='image':
		p.error('--teacher-g-source currently supports image source only')
	if args.train_image_prior_samples < 0:
		p.error('--train-image-prior-samples must be non-negative')
	if args.train_image_prior_samples and args.source_kind!='image':
		p.error('--train-image-prior-samples supports image source only')
	if args.train_image_prior_samples and not args.manifest:
		p.error('--train-image-prior-samples requires a manifest with a train split')
	if args.decoder_z_baselines and not args.direct_text_baseline:
		p.error('--decoder-z-baselines requires --direct-text-baseline')
	if args.train_text_unigram_samples < 0:
		p.error('--train-text-unigram-samples must be non-negative')
	if args.train_text_unigram_samples and not args.manifest:
		p.error('--train-text-unigram-samples requires a manifest with a train split')
	_dev=args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
	if _dev=='cuda' and not torch.cuda.is_available():raise SystemExit('--device cuda 但当前无 CUDA')
	device=torch.device(_dev);model,cfg,tokenizer=load_checkpoint(args.ckpt,device);model.eval()
	swr_proj=None
	if args.source_word_readout_weight>0:
		swr_proj=SourceWordReadout(int(cfg.dim)).to(device)
		if args.source_word_readout_init:
			_w=torch.load(args.source_word_readout_init,map_location='cpu',weights_only=False)
			_w=_w['weight'] if isinstance(_w,dict) else _w
			if tuple(_w.shape)!=(int(cfg.dim),int(cfg.dim)):raise SystemExit(f'source_word_readout_init 形状 {tuple(_w.shape)} != {(int(cfg.dim),int(cfg.dim))}')
			with torch.no_grad():swr_proj.proj.weight.copy_(_w.to(dtype=swr_proj.proj.weight.dtype))
			swr_proj.eval()
	if args.decoder_fp32 or args.donor_token_contrast:model.text_decoder.float()
	pad_id,k=tokenizer.pad_id,tokenizer.mask_id
	eval_meta=None;eval_sha=None
	if args.eval_pt:
		if args.shuffle_buffer not in (0,None):p.error('--eval-pt 不支持 shuffle_buffer')
		from dev.common.eval_set import load_fixed_eval
		images,text_ids,captions,eval_meta=load_fixed_eval(args.eval_pt)
		eval_sha=hashlib.sha256(Path(args.eval_pt).read_bytes()).hexdigest()
		def fixed_at(index):
			if index>=images.size(0):raise IndexError(f'固定 eval 行号 {index} 超出 {images.size(0)}')
			return images[index].float().div(255.),text_ids[index].clone(),'__fixed_eval__'
		if args.train_image_prior_samples and not args.manifest:
			p.error('--eval-pt metadata does not provide a train manifest; pass MANIFEST explicitly with --eval-pt')
		args.manifest=str(args.manifest or eval_meta.get('manifest') or '')
	else:
		if not args.manifest:p.error('需要 MANIFEST 或 --eval-pt')
		manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
		if args.split not in manifest or not manifest[args.split]:raise SystemExit(f"manifest 缺少非空 split={args.split!r}")
		a=mixture_iterator(manifest[args.split],tokenizer,pad_id,cfg.text_len,cfg.image_size,seed=args.seed,shuffle_buffer=args.shuffle_buffer,include_source=True,augment=False)
		for K in range(args.skip):next(a)
	unigram_prior=None
	if args.train_text_unigram_samples:
		train_manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
		if 'train' not in train_manifest or not train_manifest['train']:
			raise SystemExit('manifest 缺少非空 train split，无法估计 text prior')
		train_it=mixture_iterator(train_manifest['train'],tokenizer,pad_id,cfg.text_len,
			cfg.image_size,seed=args.seed,shuffle_buffer=0,include_source=False,augment=False)
		vocab_size=int(model.text_decoder.head.out_features)
		global_counts=torch.zeros(vocab_size,dtype=torch.float64)
		position_counts=torch.zeros(cfg.text_len,vocab_size,dtype=torch.float64)
		for _ in range(int(args.train_text_unigram_samples)):
			train_ids=torch.as_tensor(next(train_it)[1],dtype=torch.long)
			valid=train_ids!=pad_id
			content=text_content_mask(train_ids.unsqueeze(0),tokenizer,pad_id)[0]
			global_counts += torch.bincount(train_ids[valid],minlength=vocab_size)
			positions=content.cumsum(0)-1
			for pos in torch.nonzero(content,as_tuple=False).flatten().tolist():
				position_counts[int(positions[pos]),int(train_ids[pos])] += 1.
		unigram_prior={
			'global_counts':global_counts,'position_counts':position_counts,
			'n':int(args.train_text_unigram_samples),'smoothing':0.1,
			'manifest':str(args.manifest),'seed':int(args.seed),'augment':False,
			'boundary':'train-only token frequency prior; position index counts non-special content tokens, not physical pads; not a neural/generative upper bound',
		}
	image_prior=None
	if args.train_image_prior_samples:
		train_manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
		if 'train' not in train_manifest or not train_manifest['train']:
			raise SystemExit('manifest 缺少非空 train split，无法估计 image prior')
		train_it=mixture_iterator(train_manifest['train'],tokenizer,pad_id,cfg.text_len,
			cfg.image_size,seed=args.seed,shuffle_buffer=0,include_source=False,augment=False)
		param_dtype=next(model.image_online.parameters()).dtype
		pooled_sum=torch.zeros(int(cfg.dim),device=device,dtype=torch.float32)
		# The actual token count is learned from the first image; all later
		# samples must match the fixed image grid used by this checkpoint.
		position_sum=None; position_count=None; prior_n=0
		with torch.no_grad():
			for _ in range(int(args.train_image_prior_samples)):
				train_image=next(train_it)[0].unsqueeze(0).to(device=device,dtype=param_dtype)
				train_z,train_valid=model.image_online(train_image)
				train_valid=train_valid.to(dtype=torch.bool)
				if position_sum is None:
					n_pos=int(train_z.size(1))
					position_sum=torch.zeros(n_pos,int(cfg.dim),device=device,dtype=torch.float32)
					position_count=torch.zeros(n_pos,device=device,dtype=torch.float32)
				if train_z.size(1)!=position_sum.size(0):
					raise ValueError('train image Z token count changed; positional prior requires a fixed grid')
				zv=train_z.float()
				weights=train_valid.unsqueeze(-1).to(zv.dtype)
				per_image=(zv*weights).sum(1)/weights.sum(1).clamp_min(1.)
				has=train_valid.any(1)
				pooled_sum += (per_image*has.unsqueeze(-1).to(per_image.dtype))[0]
				position_sum += (zv*weights)[0]
				position_count += train_valid[0].to(torch.float32)
				prior_n += 1
		image_prior=finalize_image_z_prior(n=prior_n,pooled_sum=pooled_sum,
			position_sum=position_sum,position_count=position_count,
			dim=int(cfg.dim),max_positions=position_sum.size(0))
		image_prior['global']=image_prior['global'].to(dtype=param_dtype)
		image_prior['position']=image_prior['position'].to(dtype=param_dtype)
		image_prior['position_valid']=image_prior['position_valid'].to(device=device)
		image_prior.update({
			'source':'online image_online Z; per-image valid-token mean for global; per-position valid count for layout',
			'manifest':str(args.manifest),'seed':int(args.seed),'shuffle_buffer':0,
			'augment':False,'first_n_train_rows':prior_n,
			'boundary':'marginal train-source prior, not a generative baseline, MI estimate or semantic negative; no eval image enters the mean',
		})
		prior_cache=Path(args.output).with_suffix('.prior.pt')
		torch.save({
			'global':image_prior['global'].detach().cpu(),
			'position':image_prior['position'].detach().cpu(),
			'position_valid':image_prior['position_valid'].detach().cpu(),
			'position_count':image_prior['position_count'].detach().cpu(),
			'n':prior_n,'dim':int(cfg.dim),'seed':int(args.seed),
			'manifest':str(args.manifest),'ckpt':str(args.ckpt),
			'shuffle_buffer':0,'augment':False,
		},prior_cache)
		image_prior['cache']=str(prior_cache)
		image_prior['cache_sha256']=hashlib.sha256(prior_cache.read_bytes()).hexdigest()
	l=next(model.image_online.parameters()).dtype;C=[];E=[];m={'content':[],'special':[]};o=[];L={f"attend:{g}":[]for g in args.attention_gains};L.update({f"residual:{g}":[]for g in args.residual_gains});r=0
	prior_rows=[]
	g_proj=None; g_dim=int(cfg.dim); g_rows=[]; teacher_pool={}; teacher_handle=None
	if args.teacher_g_source:
		teacher_dim=int(model.image_online.patch_embed.vision.config.hidden_size)
		g_proj=teacher_global_projection(cfg,teacher_dim,device)
		def capture_image_pooler(_module,_inputs,output):
			teacher_pool['image']=output.pooler_output.detach()
		teacher_handle=model.image_online.patch_embed.vision.register_forward_hook(
			capture_image_pooler)
	semantic_anchor=None; semantic_ids=None; semantic_rows=[]
	if args.semantic_oracle_anchor:
		from model.shared_concept import concept_labels
		_blob=torch.load(args.semantic_oracle_anchor,map_location='cpu',weights_only=False)
		semantic_anchor=(_blob['weight'] if isinstance(_blob,dict) else _blob).to(device=device,dtype=l)
		_sids=_blob.get('ids',[]) if isinstance(_blob,dict) else []
		if not _sids:raise SystemExit('semantic oracle anchor needs ids')
		semantic_ids=torch.tensor([int(x) for x in _sids],dtype=torch.long,device=device)
		if semantic_anchor.shape!=(len(_sids),int(cfg.dim)):raise SystemExit('semantic anchor shape mismatch')
	with torch.no_grad():
		for i in range(args.samples):
			own_stream_index=(fixed_eval_row(args.skip,i) if args.eval_pt
			                  else args.skip+2*i)
			other_stream_index=own_stream_index+1
			if args.eval_pt:R,ids,M=fixed_at(own_stream_index);S,T,s=fixed_at(other_stream_index)
			else:R,ids,M,*_=next(a);S,T,s,*_=next(a)  # 忽略 source 后的 image_path/good_view 可选元数据
			R=R.unsqueeze(0).to(device=device,dtype=l);S=S.unsqueeze(0).to(device=device,dtype=l);ids=torch.as_tensor(ids,dtype=torch.long).unsqueeze(0).to(device);T=torch.as_tensor(T,dtype=torch.long).unsqueeze(0).to(device);D=ids!=pad_id;AM=T!=pad_id;H=text_content_mask(ids,tokenizer,pad_id);donor_content=text_content_mask(T,tokenizer,pad_id);q=H.to(torch.long).cumsum(dim=1)-1;B=D if args.all_valid_targets else H&(q[0]%2==1)&(H.sum()>=4)
			if int(B.sum())==0:r+=1;continue
			b=apply_query_mask(ids,H,pad_id,k,args.query_mask,loss_mask=B)
			t,A8=model.image_online(R);I,N=t,A8
			# Capture BEFORE the donor forward triggers the same teacher hook.
			own_pooler=teacher_pool.get('image')
			O,U=model.image_online(S)
			# The donor forward has replaced the hook entry; save it before
			# any subsequent own forward.  g-only uses no donor content Z.
			other_pooler=teacher_pool.get('image') if args.teacher_g_source else None
			if args.source_kind=='text':I,N=model.text_online(ids,pad_id=pad_id);O,U=model.text_online(T,pad_id=pad_id)
			V,K=model.text_online(b,pad_id=pad_id)
			def P(image_z,image_valid,zero_attention=False,gain=None,residual_gain=None):
				image_z,image_valid=apply_source_view(image_z,image_valid,SOURCE_VIEW,seed=args.seed,row_index=i)
				with scale_reader_query_residual(model.txt_from_img,args.query_residual_scale):
					if zero_attention:
						with mock.patch.object(model.txt_from_img,'_attend',return_value=t.new_zeros(1,D.size(1),cfg.dim)):z=model.txt_from_img(V,image_z,q_valid=D,source_valid=image_valid)
					elif gain is not None and gain!=1.:
						C=model.txt_from_img._attend
						def E(*attend_args,**attend_kwargs):return C(*attend_args,**attend_kwargs)*gain
						with mock.patch.object(model.txt_from_img,'_attend',side_effect=E):z=model.txt_from_img(V,image_z,q_valid=D,source_valid=image_valid)
					elif residual_gain is not None and residual_gain!=1.:
						def G(_module,_inputs,output):return output*residual_gain
						H=model.txt_from_img.norm1.register_forward_hook(G)
						try:z=model.txt_from_img(V,image_z,q_valid=D,source_valid=image_valid)
						finally:H.remove()
					else:z=model.txt_from_img(V,image_z,q_valid=D,source_valid=image_valid)
				extra=({'source_tokens':image_z,'source_mask':image_valid} if ((getattr(cfg,'cross_text_source_access','off')=='append' or bool(getattr(cfg,'decoder_source_cross_attn',False))) and args.source_kind=='image') else {});extra=({**extra,'readout':source_word_scores(swr_proj,image_z,image_valid,model.text_decoder.head.weight.detach(),tau=args.source_word_readout_tau,chunk=args.source_word_readout_chunk),'readout_weight':args.source_word_readout_weight} if (swr_proj is not None and args.source_kind=='image') else extra);J,logits,A=text_reconstruction_loss(model.text_decoder,z,ids,pad_id,source_is_text=False,valid=D if args.decoder_valid else None,loss_valid=B,decoder_input_float=args.decoder_fp32,**extra);I=F.cross_entropy(logits.float(),ids[A]);return I,z,logits,int(A.sum())
			Q,u,J,A9=P(I,N);W,AA,c,K=P(O,U);X,AB,d,K=P(I,N,zero_attention=True)
			if semantic_anchor is not None:
				present,gold,active=concept_labels(ids,D,semantic_ids)
				pos=present[0].nonzero(as_tuple=False).flatten()
				if pos.numel():
					# Match source norm scale to the current image-token mean norm;
					# otherwise a positive-vs-random difference could be pure scale.
					scale=I.float().mean(dim=1).norm().clamp_min(1e-6)
					w=semantic_anchor.float()
					w=w/(w.norm(dim=1,keepdim=True).clamp_min(1e-6))*scale
					gen=torch.Generator(device=device).manual_seed(int(args.seed)+1000+i)
					rand=torch.randperm(w.size(0),generator=gen,device=device)[:pos.numel()]
					conditions={
						'positive':w[pos].to(dtype=l).unsqueeze(0),
						'random_count_matched':w[rand].to(dtype=l).unsqueeze(0),
						'all_words':w.to(dtype=l).unsqueeze(0),
					}
					sr={'index':i,'n_words':int(pos.numel()),'own':float(Q),'zero':float(X)}
					for name,source in conditions.items():
						valid=torch.ones(1,source.size(1),dtype=torch.bool,device=device)
						ce,reader,logits,n=P(source,valid)
						sr[name]=float(ce)
						sr[f'{name}_minus_own']=float(ce-Q)
						sr[f'{name}_minus_zero']=float(ce-X)
						if name in ('positive','random_count_matched'):
							sr[f'{name}_top1']=sparse_top1(logits.float(),ids[B])
					sr['positive_minus_random']=sr['positive']-sr['random_count_matched']
					semantic_rows.append(sr)
			if args.teacher_g_source:
				if own_pooler is None or other_pooler is None:
					raise RuntimeError('teacher g pooler was not captured')
				g_own=teacher_global_token(own_pooler,g_proj,g_dim,l)
				g_other=teacher_global_token(other_pooler,g_proj,g_dim,l)
				gv=torch.ones(1,1,dtype=torch.bool,device=device)
				def PG(source, valid):
					return P(source,valid)[0]
				g_own_ce=PG(g_own,gv)
				g_other_ce=PG(g_other,gv)
				both_own_ce=PG(torch.cat([I,g_own],dim=1),
				                torch.cat([N,gv],dim=1))
				both_other_ce=PG(torch.cat([I,g_other],dim=1),
				                  torch.cat([N,gv],dim=1))
				g_rows.append({
					'index':i,'source_index':own_stream_index,
					'other_source_index':other_stream_index,
					'n_ce':A9,'content_own':float(Q),
					'g_own':float(g_own_ce),'g_other':float(g_other_ce),
					'content_g_own':float(both_own_ce),
					'content_g_other':float(both_other_ce),
				})
			if args.direct_text_baseline:
				clean_text_z,_=model.text_online(ids,pad_id=pad_id)
				direct_target_ids=ids[B]
				def direct_score(z):
					ce,logits,ce_mask=text_reconstruction_loss(
						model.text_decoder,z,ids,pad_id,source_is_text=True,
						valid=D,loss_valid=B,decoder_input_float=args.decoder_fp32)
					return ce,logits,ce_mask
				AC,AD,AE=direct_score(clean_text_z)
				direct_rec={'index':i,'ce':float(AC),'n_ce':int(AE.sum()),
					'top1':sparse_top1(AD.float(),direct_target_ids),
					'target_logit_mean':float(AD.float().gather(-1,direct_target_ids.unsqueeze(-1)).mean())}
				if args.decoder_z_baselines:
					weights=D.unsqueeze(-1).to(clean_text_z.float().dtype)
					text_mean=(clean_text_z.float()*weights).sum(1)/weights.sum(1).clamp_min(1.)
					valid_positions=torch.nonzero(D[0],as_tuple=False).flatten()
					rolled_z=clean_text_z.clone()
					if valid_positions.numel()>1:
						rolled_values=clean_text_z[0,valid_positions].roll(1,dims=0)
						rolled_z[0,valid_positions]=rolled_values
					z_conditions={
						'zero':torch.zeros_like(clean_text_z),
						'sequence_mean':text_mean.to(clean_text_z.dtype).unsqueeze(1).expand_as(clean_text_z),
						'valid_token_roll1':rolled_z,
					}
					direct_rec['z_conditions']={}
					for condition,z_value in z_conditions.items():
						cc,ll,mm=direct_score(z_value)
						direct_rec[f'ce_{condition}']=float(cc)
						direct_rec[f'top1_{condition}']=sparse_top1(ll.float(),direct_target_ids)
						direct_rec['z_conditions'][condition]={'ce':float(cc),
							'top1':direct_rec[f'top1_{condition}'],'n_ce':int(mm.sum())}
				E.append(direct_rec)
			if args.token_breakdown:
				with torch.no_grad():
					def e(logits):
						ce_per_token=F.cross_entropy(logits.float(),ids[B],reduction='none')
						out=torch.zeros(ids.shape,device=ids.device,dtype=ce_per_token.dtype)
						out[B]=ce_per_token
						return out
					v=e(J);w=e(c);x=e(d);AF={'content':B&H,'special':B&~H}
					if args.token_records:
						ce_mask = D & B
						AG=sparse_target_positions(B,ce_mask)
						o.extend(position_reader_logit_records(
							index=i,positions=AG,content_positions=q,token_ids=ids,
							content_mask=H,valid_length=int(D.sum()),
							ce_own=v,ce_other=w,ce_zero=x,
							reader_own=u,reader_other=AA,reader_zero=AB,
							logits_own=J,logits_other=c,logits_zero=d,
							sparse_mask=ce_mask,ids=ids))
					for(f,Y)in AF.items():
						count=int(Y.sum())
						if count:m[f].append({'own_sum':float(v[Y].sum()),'other_sum':float(w[Y].sum()),'zero_sum':float(x[Y].sum()),'count':count})
			Q,W,X=map(lambda x:float(x),(Q,W,X))
			if args.source_kind=='image':y=float((O-I).abs().mean())
			else:
				def z(z,valid):A=valid.to(z.dtype).unsqueeze(-1);return(z*A).sum(dim=1)/A.sum(dim=1).clamp_min(1.)
				y=float((z(O,U)-z(I,N)).abs().mean())
			for A0 in L:AH,value=A0.split(':',1);gain=float(value);kwargs={'gain':gain}if AH=='attend'else{'residual_gain':gain};g_own,AI,A1,K=P(I,N,**kwargs);g_other,AJ,A2,K=P(O,U,**kwargs);L[A0].append({'index':i,'own':float(g_own),'other':float(g_other),'delta_other_minus_own':float(g_other-g_own),'reader_z_absdiff_other_vs_own':float((AJ-AI).abs().mean()),'logits_other_absdiff':float((A2.float()-A1.float()).abs().mean()),'target_logit_other_minus_own':float((A2.float()-A1.float()).gather(-1,ids[B].unsqueeze(-1)).mean())})
			target_logits_own=J.float().gather(-1,ids[B].unsqueeze(-1)).mean()
			target_logits_other=c.float().gather(-1,ids[B].unsqueeze(-1)).mean()
			target_logits_zero=d.float().gather(-1,ids[B].unsqueeze(-1)).mean()
			donor_row=None
			if args.donor_token_contrast:
				_pos,donor_ids,donor_valid=donor_target_cells(
					ids,T,donor_content,B)
				with torch.no_grad():
					def full_logits(reader_z):
						# J/c/d are sparse [K,V] logits at CE positions, not
						# [B,L,V].  Reuse the same decoder protocol for the
						# additional same-position donor vocabulary lookups.
						return model.text_decoder(
							reader_z,
							valid=D if args.decoder_valid else None).float()
					def donor_values(logits):
						values=logits.gather(-1,donor_ids.clamp_min(0).unsqueeze(-1)).squeeze(-1)
						own_values=logits.gather(-1,ids.unsqueeze(-1)).squeeze(-1)
						pred=logits.argmax(dim=-1)
						return values,own_values,pred
					dv_own,ov_own,pred_own=donor_values(full_logits(u))
					dv_other,ov_other,pred_other=donor_values(full_logits(AA))
					dv_zero,ov_zero,pred_zero=donor_values(full_logits(AB))
					cells=[]
					for pos in torch.nonzero(donor_valid[0],as_tuple=False).flatten().tolist():
						donor_token=int(T[0,pos]); own_token=int(ids[0,pos])
						cells.append({
							'position':int(pos),'own_token':own_token,'donor_token':donor_token,
							'same_token':own_token==donor_token,
							'own_token_logit_own_source':float(ov_own[0,pos]),
							'own_token_logit_other_source':float(ov_other[0,pos]),
							'donor_token_logit_own_source':float(dv_own[0,pos]),
							'donor_token_logit_other_source':float(dv_other[0,pos]),
							'donor_token_logit_zero_source':float(dv_zero[0,pos]),
							'donor_minus_own_logit_own_source':float(dv_own[0,pos]-ov_own[0,pos]),
							'donor_minus_own_logit_other_source':float(dv_other[0,pos]-ov_other[0,pos]),
							'argmax_own_source':int(pred_own[0,pos]),
							'argmax_other_source':int(pred_other[0,pos]),
							'other_argmax_is_donor':bool(pred_other[0,pos]==donor_token),
							'own_argmax_is_donor':bool(pred_own[0,pos]==donor_token),
						})
					if args.token_records:
						record_by_position={row['position']:row for row in o if row['index']==i}
						for pos in torch.nonzero(donor_valid[0],as_tuple=False).flatten().tolist():
							if pos not in record_by_position:
								continue
							row=record_by_position[pos]
							row.update({
								'donor_token':int(T[0,pos]),
								'donor_token_same_as_own':bool(T[0,pos]==ids[0,pos]),
								'donor_logit_own_source':float(dv_own[0,pos]),
								'donor_logit_other_minus_own':float(dv_other[0,pos]-dv_own[0,pos]),
								'donor_logit_zero_minus_own':float(dv_zero[0,pos]-dv_own[0,pos]),
								'own_token_logit_other_minus_own':float(ov_other[0,pos]-ov_own[0,pos]),
							})
					donor_row={
						'n_valid_cells':len(cells),
						'n_same_token':sum(x['same_token'] for x in cells),
						'n_different_token':sum(not x['same_token'] for x in cells),
						'n_own_target_positions':int(B.sum()),
						'cells':cells,
						'boundary':'same absolute position only; not full donor CE, paraphrase equivalence, source selection accuracy, or semantic alignment',
					}
			C.append({'index':i,'source_index':own_stream_index,'other_source_index':other_stream_index,'source':M,'other_source':s,'same_source_type':M==s,'source_kind':args.source_kind,'n_ce':A9,'n_text':int(D.sum()),'target_logit_own':float(target_logits_own),'target_logit_other':float(target_logits_other),'target_logit_zero':float(target_logits_zero),'donor_token_contrast':donor_row,'image_input_absdiff_other_vs_own':float((S-R).abs().mean())if args.source_kind=='image'else None,'source_z_absdiff_other_vs_own':y,'reader_z_absdiff_other_vs_own':float((AA-u).abs().mean()),'reader_z_absdiff_zeroattn_vs_own':float((AB-u).abs().mean()),'logits_other_absdiff':float((c.float()-J.float()).abs().mean()),'logits_zeroattn_absdiff':float((d.float()-J.float()).abs().mean()),'logits_own_rms':float(J.float().square().mean().sqrt()),'target_logit_other_minus_own':float((c.float()-J.float()).gather(-1,ids[B].unsqueeze(-1)).mean()),'target_logit_zeroattn_minus_own':float((d.float()-J.float()).gather(-1,ids[B].unsqueeze(-1)).mean()),'own':Q,'other':W,'zero_attention':X,'delta_other_minus_own':W-Q,'delta_zeroattn_minus_own':X-Q})
			target_ids=ids[B]
			if unigram_prior is not None:
				target_positions=q[B]
				global_result=categorical_nll_from_counts(
					unigram_prior['global_counts'],target_ids,
					unigram_prior['smoothing'])
				ce_sum=0.; correct=0; fallback=0
				for token_id,position in zip(target_ids.tolist(),target_positions.tolist()):
					counts=unigram_prior['position_counts'][int(position)]
					if counts.sum()<=0:
						counts=unigram_prior['global_counts']; fallback+=1
					result=categorical_nll_from_counts(
						counts,torch.tensor([token_id]),unigram_prior['smoothing'])
					ce_sum += result['ce']; correct += int(
						token_id==result['prediction_token_id'])
				unigram_row={
					'index':i,'n_targets':int(target_ids.numel()),
					'global_ce':global_result['ce'],'global_top1':global_result['top1'],
					'position_ce':ce_sum/max(1,len(target_ids)),
					'position_top1':correct/max(1,len(target_ids)),
					'position_fallback_targets':fallback,
				}
				unigram_rows=unigram_prior.setdefault('rows',[])
				unigram_rows.append(unigram_row)
			C[-1].update({
				'top1_own':sparse_top1(J.float(),target_ids),
				'top1_other':sparse_top1(c.float(),target_ids),
				'top1_zero_attention':sparse_top1(d.float(),target_ids),
			})
			if image_prior is not None:
				prior_record={
					'index':i,'source_index':own_stream_index,'n_ce':A9,
					'own':float(Q),'other':float(W),'zero_attention':float(X),
					'top1_own':C[-1]['top1_own'],
					'top1_other':C[-1]['top1_other'],
					'top1_zero_attention':C[-1]['top1_zero_attention'],
				}
				for prior_name in ('global','position'):
					prior_z=image_prior[prior_name]
					prior_valid=(torch.ones(1,1,dtype=torch.bool,device=device)
						if prior_name=='global' else image_prior['position_valid'])
					prior_ce,prior_reader,prior_logits,prior_n=P(prior_z,prior_valid)
					prior_record[prior_name]=float(prior_ce)
					prior_record[f'top1_{prior_name}']=sparse_top1(
						prior_logits.float(),target_ids)
					prior_record[f'reader_z_absdiff_{prior_name}_vs_own']=float(
						(prior_reader-u).abs().mean())
				prior_record.update({
					'position_minus_own':prior_record['position']-prior_record['own'],
					'global_minus_own':prior_record['global']-prior_record['own'],
					'position_minus_zero':prior_record['position']-prior_record['zero_attention'],
					'global_minus_zero':prior_record['global']-prior_record['zero_attention'],
					'position_top1_minus_own':prior_record['top1_position']-prior_record['top1_own'],
					'global_top1_minus_own':prior_record['top1_global']-prior_record['top1_own'],
				})
				prior_rows.append(prior_record)
	if teacher_handle is not None:
		teacher_handle.remove()
	n=max(len(C),1)
	def A(key):A=[A[key]for A in C if A.get(key)is not None];return sum(A)/len(A)if A else None
	AK=['n_ce','own','other','zero_attention','delta_other_minus_own','delta_zeroattn_minus_own','image_input_absdiff_other_vs_own','source_z_absdiff_other_vs_own','reader_z_absdiff_other_vs_own','reader_z_absdiff_zeroattn_vs_own','logits_other_absdiff','logits_zeroattn_absdiff','logits_own_rms','target_logit_other_minus_own','target_logit_zeroattn_minus_own']
	def g(rows):
		if not rows:return{'n':0}
		return{'n':len(rows),**{f"mean_{k}":sum(A[k]for A in rows if A.get(k)is not None)/max(sum(A.get(k)is not None for A in rows),1)if any(A.get(k)is not None for A in rows)else None for k in AK},'other_worse_count':sum(A['delta_other_minus_own']>0 for A in rows),'zeroattn_worse_count':sum(A['delta_zeroattn_minus_own']>0 for A in rows),'target_logit_other_higher_count':sum(A['target_logit_other_minus_own']>0 for A in rows)}
	Z={}
	for M in sorted({A['source']for A in C}):Z[M]=g([A for A in C if A['source']==M])
	Z['__same_source_type__']=g([A for A in C if A['same_source_type']]);Z['__cross_source_type__']=g([A for A in C if not A['same_source_type']]);A3={}
	for(AL,rows)in L.items():
		if rows:h=[A['delta_other_minus_own']for A in rows];A3[AL]={'n':len(rows),'mean_own_ce':sum(A['own']for A in rows)/len(rows),'mean_other_ce':sum(A['other']for A in rows)/len(rows),'mean_delta_other_minus_own':sum(h)/len(rows),'median_delta_other_minus_own':statistics.median(h),'other_worse_count':sum(x>0 for x in h),'mean_reader_z_absdiff_other_vs_own':sum(A['reader_z_absdiff_other_vs_own']for A in rows)/len(rows),'mean_logits_other_absdiff':sum(A['logits_other_absdiff']for A in rows)/len(rows),'mean_target_logit_other_minus_own':sum(A['target_logit_other_minus_own']for A in rows)/len(rows)}
	A4={}
	for(f,rows)in m.items():
		count=sum(A['count']for A in rows)
		if count:j=sum(A['own_sum']for A in rows);A5=sum(A['other_sum']for A in rows);A6=sum(A['zero_sum']for A in rows);A4[f]={'n_tokens':count,'n_sequences':len(rows),'own_ce':j/count,'other_ce':A5/count,'zero_attention_ce':A6/count,'other_minus_own':(A5-j)/count,'zeroattn_minus_own':(A6-j)/count}
	g_summary=None
	if args.teacher_g_source:
		g_summary={
			'enabled':True,'kind':'frozen_image_teacher_pooler_fixed_JL_LN',
			'n':len(g_rows),'dim':g_dim,'seed':int(getattr(cfg,'teacher_global_token_seed',20261211)),
			'primary_other_g_minus_own_g':paired_bootstrap(
				g_rows,'content_g_own','content_g_other',bootstrap=args.bootstrap,seed=args.seed),
			'added_own_g_minus_content':paired_bootstrap(
				g_rows,'content_own','content_g_own',bootstrap=args.bootstrap,seed=args.seed+1),
			'g_only_other_minus_own':paired_bootstrap(
				g_rows,'g_own','g_other',bootstrap=args.bootstrap,seed=args.seed+2),
			'g_only_vs_content':paired_bootstrap(
				g_rows,'content_own','g_own',bootstrap=args.bootstrap,seed=args.seed+3),
			'records':g_rows,
			'boundary':'other-g is the next eval-row donor, not an audited semantic negative; paired sequence CE differences are descriptive, not source-selection accuracy, MI, raw Z alignment, or a training-benefit guarantee. g is a teacher-derived interface token and does not modify content Z.',
		}
	unigram_summary=None
	if unigram_prior is not None:
		rows=unigram_prior['rows']
		n_tokens=sum(r['n_targets'] for r in rows)
		unigram_summary={k:v for k,v in unigram_prior.items()
			if k not in ('global_counts','position_counts','rows')}
		unigram_summary.update({
			'n_sequences':len(rows),'n_targets':n_tokens,
			'global_ce_token_weighted':sum(r['global_ce']*r['n_targets'] for r in rows)/n_tokens,
			'global_top1_token_weighted':sum(r['global_top1']*r['n_targets'] for r in rows)/n_tokens,
			'position_ce_token_weighted':sum(r['position_ce']*r['n_targets'] for r in rows)/n_tokens,
			'position_top1_token_weighted':sum(r['position_top1']*r['n_targets'] for r in rows)/n_tokens,
			'global_ce_sequence_macro':sum(r['global_ce'] for r in rows)/len(rows),
			'position_ce_sequence_macro':sum(r['position_ce'] for r in rows)/len(rows),
			'position_fallback_targets':sum(r['position_fallback_targets'] for r in rows),
			'rows':rows,
		})
	prior_summary=None
	if image_prior is not None:
		comparisons={}
		for name,own_key,other_key in (
			('position_minus_own','own','position'),
			('global_minus_own','own','global'),
			('zero_minus_own','own','zero_attention'),
			('other_minus_own','own','other'),
			('position_minus_zero','zero_attention','position'),
			('global_minus_zero','zero_attention','global'),
		):
			stat=paired_bootstrap(prior_rows,own_key,other_key,
				bootstrap=args.bootstrap,seed=args.seed+100+len(comparisons))
			top1_delta=[r[f'top1_{other_key}']-r[f'top1_{own_key}']
				for r in prior_rows]
			stat['top1_own_macro']=sum(r[f'top1_{own_key}'] for r in prior_rows)/len(prior_rows)
			stat[f'top1_{other_key}_macro']=sum(r[f'top1_{other_key}'] for r in prior_rows)/len(prior_rows)
			stat['top1_other_minus_own_macro']=sum(top1_delta)/len(top1_delta)
			stat['top1_improved_sequences']=sum(x>0 for x in top1_delta)
			stat['top1_worse_sequences']=sum(x<0 for x in top1_delta)
			comparisons[name]=stat
		prior_summary={k:v for k,v in image_prior.items()
			if k not in ('global','position','position_valid','position_count')}
		prior_summary['position_count']=[int(x) for x in image_prior['position_count'].tolist()]
		prior_summary.update({'comparisons':comparisons,'records':prior_rows})
	semantic_summary=None
	if semantic_rows:
		semantic_summary={'enabled':True,'n':len(semantic_rows),'records':semantic_rows,
			'boundary':'ORACLE: positive rows are the caption words being predicted, so this contains answer-leakage and is only a pathway diagnostic. Random rows are count- and norm-matched; all-words is a bag-of-every-concept control. No trainable alignment or generation claim.',
			'comparisons':{}}
		for own_key,other_key in [('random_count_matched','positive'),('zero','positive'),('own','positive'),('zero','random_count_matched'),('own','all_words'),('zero','all_words')]:
			semantic_summary['comparisons'][f'{other_key}_minus_{own_key}']=paired_bootstrap(semantic_rows,own_key,other_key,bootstrap=args.bootstrap,seed=args.seed+300+len(semantic_summary['comparisons']))
	A7={'semantic_oracle':semantic_summary,'teacher_g_source':g_summary,'train_image_prior':prior_summary,'train_text_unigram':unigram_summary,'ckpt':args.ckpt,'eval_pt':str(args.eval_pt) if args.eval_pt else None,'eval_pt_sha256':eval_sha,'eval_meta':eval_meta,'source_index_semantics':('fixed eval global row = skip + record.index; other = source_index + 1 (last requested row may read skip+samples); ' if args.eval_pt else 'manifest stream source index = skip + 2*record.index; other = source_index + 1; ')+'zero-based global rows','samples_requested':args.samples,'samples_used':len(C),'skipped_no_replaced_tokens':r,'all_mask_query':args.query_mask=='all_valid','query_mask':args.query_mask,'query_residual_scale':float(args.query_residual_scale),'cross_text_source_access':str(getattr(cfg,'cross_text_source_access','off')),'query_residual_semantics':'x=g*q+norm1(_attend); Q/K/V attention unchanged; g=0 does not zero attention Q','all_valid_targets':bool(args.all_valid_targets),'decoder_valid':bool(args.decoder_valid),'decoder_fp32_only':bool(args.decoder_fp32),'source_kind':args.source_kind,'source_view':dict(SOURCE_VIEW_METADATA),'seed':args.seed,'skip':args.skip,'shuffle_buffer':args.shuffle_buffer,'target_rule':'all_valid'if args.all_valid_targets else'non_special_content_odd_index','split':args.split,'split_boundary':'训练分布流；shuffle_buffer=0 且不保证是本 run 实际见过/记住的样本'if args.split=='train'else'未参与本报告训练的 eval 流','mean_n_ce':A('n_ce'),'mean_own_ce':A('own'),'mean_other_ce':A('other'),'mean_zero_attention_ce':A('zero_attention'),'mean_delta_other_minus_own':A('delta_other_minus_own'),'mean_delta_zeroattn_minus_own':A('delta_zeroattn_minus_own'),'other_worse_count':sum(A['delta_other_minus_own']>0 for A in C),'zeroattn_worse_count':sum(A['delta_zeroattn_minus_own']>0 for A in C),'mean_image_input_absdiff_other_vs_own':A('image_input_absdiff_other_vs_own'),'mean_source_z_absdiff_other_vs_own':A('source_z_absdiff_other_vs_own'),'mean_reader_z_absdiff_other_vs_own':A('reader_z_absdiff_other_vs_own'),'mean_reader_z_absdiff_zeroattn_vs_own':A('reader_z_absdiff_zeroattn_vs_own'),'mean_logits_other_absdiff':A('logits_other_absdiff'),'mean_logits_zeroattn_absdiff':A('logits_zeroattn_absdiff'),'mean_logits_own_rms':A('logits_own_rms'),'mean_target_logit_other_minus_own':A('target_logit_other_minus_own'),'mean_target_logit_zeroattn_minus_own':A('target_logit_zeroattn_minus_own'),'target_logit_other_higher_count':sum(A['target_logit_other_minus_own']>0 for A in C),'direct_text_decoder_baseline':{'n':len(E),'mean_ce':sum(A['ce']for A in E)/max(1,len(E)),'mean_top1':sum(A['top1']for A in E)/max(1,len(E)) if E and E[0].get('top1') is not None else None,'mean_target_logit':sum(A['target_logit_mean']for A in E)/max(1,len(E)),'z_condition_summary':{name:{'mean_ce':sum(r['z_conditions'][name]['ce'] for r in E)/len(E),'mean_top1':sum(r['z_conditions'][name]['top1'] for r in E)/len(E)} for name in ('zero','sequence_mean','valid_token_roll1') if E and 'z_conditions' in E[0]},'records':E,'boundary':'干净文本Z直接进入text_decoder，绕过reader和masked query；含答案，仅诊断自重建可读性，不是跨模态检索或严格上界。zero/mean/roll1 是同形诊断输入，不是训练分布或生成基线。'},'by_source':Z,'token_breakdown':A4,'token_records':o,'position_dose':position_dose_summary(o) if args.token_records else None,'attention_gain_summary':A3,'attention_gain_records':L,'boundary':('ORACLE clean-text source, including answer tokens; only an upper-bound pathway diagnostic, never a trainable image alignment result. 'if args.source_kind=='text'else'')+'Only source sensitivity at this checkpoint/sample/mask; not retrieval, pairing accuracy, semantic alignment or convergence.','records':C};Path(args.output).write_text(json.dumps(A7,indent=2),encoding='utf-8');print(json.dumps({k:v for(k,v)in A7.items()if k!='records'},indent=2));return 0
if __name__=='__main__':raise SystemExit(main())