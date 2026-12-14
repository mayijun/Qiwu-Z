#!/usr/bin/env python3
"""CEC Gate 0‴ 只读探针（math/dev.md §3.24.4）。

用法：
  python dev/probe_crossmodal_centered_residual.py CKPT --eval-pt EVAL.pt \
      --manifest MANIFEST --train-samples 256 --samples 32 --rank 8 \
      --common-rank 8 --output gate0ppp.json [--skip 0]

只读测量：
1. 公共模态占比 f_c = ||P_c Z~||² / ||Z~||²，Z~=(Z-m)/s，U_c 为 train 源 token
   的前 k 个主方向；
2. 中心化残差：s(c)=mean(valid 的 Z~_perp)，ridge 到 rank-r 目标子空间，
   held-out Δ 的逐序列配对 bootstrap CI 与 η=Δ/δ；
3. 原始（未中心化）线性残差作对照。

边界：无梯度、无 optimizer、不写参数 .grad/checkpoint/EMA/队列。统计量
m/s/U_c 与 ridge 都在 train 上冻结。通过条件：f_c 中位≥0.5、Δ CI 下界>0、
η≥0.25。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob, text_content_mask  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.probe_crossmodal_residual_gate import (  # noqa: E402
    ce_of as _ce_of, fit_ridge, pooled_source, top_basis)
from dev.probe_crossmodal_source import paired_bootstrap  # noqa: E402


def ce_of(*args, **kwargs):
    """Gate 探针的 ce_of 返回 (ce, logits, mask)；这里只取标量 CE。"""
    return float(_ce_of(*args, **kwargs)[0].detach())


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bootstrap_mean(rows, key, samples, seed):
    values = [float(row[key]) for row in rows if math.isfinite(float(row[key]))]
    n = len(values)
    if n == 0:
        return {'n': 0, 'mean': None, 'median': None, 'ci95': None}
    values.sort()
    mean = sum(values) / n
    median = values[len(values) // 2]
    if samples <= 0 or n < 2:
        return {'n': n, 'mean': mean, 'median': median, 'ci95': None}
    import numpy as np
    data = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = np.empty(int(samples), dtype=np.float64)
    for i in range(int(samples)):
        draws[i] = data[rng.integers(0, n, n)].mean()
    return {'n': n, 'mean': mean, 'median': median,
            'ci95': [float(x) for x in np.quantile(draws, [0.025, 0.975])]}


def centered_tokens(tokens, mean, scale, basis):
    z = (tokens - mean) / scale
    return z - (z @ basis) @ basis.t()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ckpt')
    parser.add_argument('--eval-pt', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--train-samples', type=int, required=True)
    parser.add_argument('--samples', type=int, required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--common-rank', type=int, required=True)
    parser.add_argument('--ridge', type=float, default=1e-2)
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--query-mask', choices=('content', 'all_valid'),
                        default='content')
    parser.add_argument('--all-valid-targets', action='store_true')
    parser.add_argument('--base-node', choices=('reader', 'predictor'),
                        default='reader')
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)

    if args.train_samples <= 0 or args.samples <= 0:
        parser.error('train-samples / samples 必须为正')
    if args.rank <= 0 or args.common_rank <= 0:
        parser.error('rank / common-rank 必须为正')
    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        raise SystemExit('该探针需要 CUDA；CPU 只用于语法检查')

    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tokenizer, model = build_model(blob, device)
    if tokenizer is None:
        raise SystemExit('checkpoint 没有可恢复的 tokenizer')
    del blob
    pad_id, mask_id = int(tokenizer.pad_id), int(tokenizer.mask_id)
    if args.rank > int(cfg.dim) or args.common_rank > int(cfg.dim):
        raise SystemExit('rank/common-rank 超过 dim')

    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    if not manifest.get('train'):
        raise SystemExit('manifest 缺少非空 train split')
    images, text_ids, _captions, eval_meta = load_fixed_eval(args.eval_pt)
    if args.skip < 0 or args.skip + args.samples + 1 > int(images.size(0)):
        raise SystemExit('skip+samples+1 越界')

    def target_mask_of(ids, content, valid):
        if args.all_valid_targets:
            return valid.clone()
        content_ord = content.long().cumsum(dim=1) - 1
        return content & (content_ord % 2 == 1) & (content.sum() >= 4)

    def base_of(image, ids):
        valid = ids != pad_id
        content = text_content_mask(ids, tokenizer, pad_id)
        query = ids.clone()
        if args.query_mask == 'content':
            query[content] = mask_id
        else:
            query[valid] = mask_id
        with torch.no_grad():
            query_z, _ = model.text_online(query, pad_id=pad_id)
            img_z, img_valid = model.image_online(image)
            b = model.txt_from_img(
                query_z, img_z, q_valid=valid, source_valid=img_valid)
            if args.base_node == 'predictor':
                b = model.predictor(b)
        return b, img_z, img_valid, content, valid

    # —— train：源 token 统计、目标子空间、ridge ——
    from data_prepare.hf_datasets import mixture_iterator
    stream = mixture_iterator(
        manifest['train'], tokenizer, pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=0, include_source=False, augment=False)
    stored = []
    source_tokens = []
    target_tokens = []
    for _ in range(args.train_samples):
        sample = next(stream)
        image = torch.as_tensor(sample[0]).float().unsqueeze(0).to(device)
        ids = torch.as_tensor(sample[1]).long().unsqueeze(0).to(device)
        with torch.no_grad():
            b, img_z, img_valid, content, valid = base_of(image, ids)
            mask = target_mask_of(ids, content, valid)
            if int(mask.sum()) == 0:
                continue
            target_z, _ = model.text_target(ids, pad_id=pad_id)
            src = img_z.float().cpu()[0][img_valid.cpu()[0]]
            source_tokens.append(src)
            target_tokens.append(target_z.float().cpu()[0][content.cpu()[0]])
            stored.append({
                'b': b.float().cpu()[0],
                'z': target_z.float().cpu()[0],
                'mask': mask.cpu()[0],
                'source_raw': pooled_source(img_z, img_valid).float().cpu(),
                'src': src,
            })
    if not stored:
        raise SystemExit('train 流没有产生有效目标位置')

    all_source = torch.cat(source_tokens, dim=0)
    mean = all_source.mean(0)
    scale = all_source.std(0).clamp_min(1e-3)
    standardized = (all_source - mean) / scale
    cov = standardized.t() @ standardized / max(1, standardized.size(0))
    values, vectors = torch.linalg.eigh(cov)
    order = torch.argsort(values, descending=True)
    common = vectors[:, order[:args.common_rank]]

    target_stack = torch.cat(target_tokens, dim=0)
    _t_mean, target_basis, _spectrum = top_basis(target_stack, args.rank)

    centered_source = []
    for row in stored:
        z = (row['src'] - mean) / scale
        z_perp = z - (z @ common) @ common.t()
        centered_source.append(z_perp.mean(0))
    centered_matrix = torch.stack(centered_source, dim=1)
    raw_matrix = torch.stack([row['source_raw'] for row in stored], dim=1)
    target_rows = []
    for row in stored:
        diff = row['z'][row['mask']] - row['b'][row['mask']]
        target_rows.append(((diff @ target_basis) @ target_basis.t()).mean(0))
    target_matrix = torch.stack(target_rows, dim=1)
    a_centered, sc_mean, t_mean, r2_centered = fit_ridge(
        centered_matrix, target_matrix, args.ridge)
    a_raw, sr_mean, t_raw_mean, r2_raw = fit_ridge(
        raw_matrix, target_matrix, args.ridge)

    # —— held-out 评测 ——
    rows = []
    for i in range(args.samples):
        own_row = args.skip + i
        donor_row = own_row + 1
        image = images[own_row].float().div(255.).unsqueeze(0).to(device)
        donor_image = images[donor_row].float().div(255.).unsqueeze(0).to(device)
        ids = text_ids[own_row].long().unsqueeze(0).to(device)
        donor_ids = text_ids[donor_row].long().unsqueeze(0).to(device)
        with torch.no_grad():
            b_own, z_own, v_own, content, valid = base_of(image, ids)
            b_shuf, z_shuf, v_shuf, _c2, _v2 = base_of(donor_image, ids)
            mask = target_mask_of(ids, content, valid)
            if int(mask.sum()) == 0:
                continue
            base_own_ce = float(ce_of(model.text_decoder, b_own, ids, pad_id, mask))
            base_shuf_ce = float(ce_of(model.text_decoder, b_shuf, ids, pad_id, mask))
            clean_own, _ = model.text_online(ids, pad_id=pad_id)
            clean_donor, _ = model.text_online(donor_ids, pad_id=pad_id)
            delta_row = float(ce_of(
                model.text_decoder, clean_donor, ids, pad_id, mask,
                source_is_text=True, valid=valid)) - float(ce_of(
                model.text_decoder, clean_own, ids, pad_id, mask,
                source_is_text=True, valid=valid))

            # f_c
            own_tokens = z_own.float().cpu()[0][v_own.cpu()[0]]
            zt = (own_tokens - mean) / scale
            num = ((zt @ common) @ common.t()).pow(2).sum()
            den = zt.pow(2).sum().clamp_min(1e-12)
            fc = float(num / den)

            # 中心化特征
            z_own_perp = centered_tokens(
                z_own.float().cpu()[0], mean, scale, common)
            z_shuf_perp = centered_tokens(
                z_shuf.float().cpu()[0], mean, scale, common)
            m_own = v_own.float().cpu()[0]
            m_shuf = v_shuf.float().cpu()[0]
            s_c_own = (z_own_perp * m_own.unsqueeze(-1)).sum(0) / m_own.sum().clamp_min(1)
            s_c_shuf = (z_shuf_perp * m_shuf.unsqueeze(-1)).sum(0) / m_shuf.sum().clamp_min(1)
            r_c_own = (a_centered @ (s_c_own - sc_mean)).to(
                device=device, dtype=b_own.dtype) + t_mean.to(
                    device=device, dtype=b_own.dtype)
            r_c_shuf = (a_centered @ (s_c_shuf - sc_mean)).to(
                device=device, dtype=b_own.dtype) + t_mean.to(
                    device=device, dtype=b_own.dtype)
            c_own_ce = float(ce_of(
                model.text_decoder, b_own + r_c_own.reshape(1, 1, -1),
                ids, pad_id, mask))
            c_shuf_ce = float(ce_of(
                model.text_decoder, b_shuf + r_c_shuf.reshape(1, 1, -1),
                ids, pad_id, mask))

            # 原始对照
            s_r_own = pooled_source(z_own, v_own).float().cpu()
            s_r_shuf = pooled_source(z_shuf, v_shuf).float().cpu()
            r_r_own = (a_raw @ (s_r_own - sr_mean)).to(
                device=device, dtype=b_own.dtype) + t_raw_mean.to(
                    device=device, dtype=b_own.dtype)
            r_r_shuf = (a_raw @ (s_r_shuf - sr_mean)).to(
                device=device, dtype=b_own.dtype) + t_raw_mean.to(
                    device=device, dtype=b_own.dtype)
            raw_own_ce = float(ce_of(
                model.text_decoder, b_own + r_r_own.reshape(1, 1, -1),
                ids, pad_id, mask))
            raw_shuf_ce = float(ce_of(
                model.text_decoder, b_shuf + r_r_shuf.reshape(1, 1, -1),
                ids, pad_id, mask))

            rows.append({
                'index': i, 'source_index': own_row, 'donor_index': donor_row,
                'n_ce': int(mask.sum()),
                'positive_control_delta': delta_row,
                'base_own_ce': base_own_ce, 'base_shuf_ce': base_shuf_ce,
                'fc': fc,
                'c_own_ce': c_own_ce, 'c_shuf_ce': c_shuf_ce,
                'c_delta': c_shuf_ce - c_own_ce,
                'raw_own_ce': raw_own_ce, 'raw_shuf_ce': raw_shuf_ce,
                'raw_delta': raw_shuf_ce - raw_own_ce,
                'c_norm': float(r_c_own.norm()), 'raw_norm': float(r_r_own.norm()),
            })

    if not rows:
        raise SystemExit('没有任何评测行产生有效目标位置')

    def mean(key):
        values = [float(row[key]) for row in rows if math.isfinite(float(row[key]))]
        return sum(values) / len(values) if values else float('nan')

    def median(key):
        values = sorted(float(row[key]) for row in rows)
        return values[len(values) // 2]

    delta_mean = mean('positive_control_delta')
    c_summary = paired_bootstrap(
        rows, 'c_own_ce', 'c_shuf_ce', bootstrap=args.bootstrap, seed=args.seed)
    raw_summary = paired_bootstrap(
        rows, 'raw_own_ce', 'raw_shuf_ce', bootstrap=args.bootstrap, seed=args.seed)
    fc_summary = bootstrap_mean(rows, 'fc', args.bootstrap, args.seed)
    c_ci = c_summary.get('paired_bootstrap95')
    raw_ci = raw_summary.get('paired_bootstrap95')
    c_delta_mean = c_summary.get('other_minus_own_mean')
    raw_delta_mean = raw_summary.get('other_minus_own_mean')
    eta_c = c_delta_mean / delta_mean if delta_mean else None
    eta_raw = raw_delta_mean / delta_mean if delta_mean else None
    fc_ok = bool(fc_summary['median'] is not None and fc_summary['median'] >= 0.5)
    delta_ok = bool(c_ci and c_ci[0] > 0)
    eta_ok = bool(eta_c is not None and eta_c >= 0.25)

    payload = {
        'schema': 'crossmodal-centered-residual/v1',
        'ckpt': str(args.ckpt),
        'ckpt_sha256': sha256_file(args.ckpt),
        'eval_pt': str(args.eval_pt),
        'eval_pt_sha256': sha256_file(args.eval_pt),
        'manifest': str(args.manifest),
        'manifest_sha256': sha256_file(args.manifest),
        'eval_meta': eval_meta,
        'protocol': {
            'train_samples': args.train_samples, 'samples': args.samples,
            'skip': args.skip, 'rank': args.rank,
            'common_rank': args.common_rank, 'ridge': args.ridge,
            'query_mask': args.query_mask,
            'targets': 'all_valid' if args.all_valid_targets
                       else 'odd_content_with_ge4_content',
            'base_node': args.base_node,
            'features': 'centered+projected source token mean vs raw source mean',
            'bootstrap': args.bootstrap, 'seed': args.seed,
        },
        'train_fit': {
            'rows': len(stored), 'ridge_r2_centered': r2_centered,
            'ridge_r2_raw': r2_raw,
            'source_tokens': int(all_source.size(0)),
            'common_eigenvalues': [float(x) for x in values[order[:args.common_rank]]],
        },
        'summary': {
            'positive_control_delta_mean': delta_mean,
            'base_delta_mean': mean('base_shuf_ce') - mean('base_own_ce'),
            'c_delta_mean': c_delta_mean, 'c_delta_ci95': c_ci,
            'c_eta': eta_c,
            'raw_delta_mean': raw_delta_mean, 'raw_delta_ci95': raw_ci,
            'raw_eta': eta_raw,
            'c_norm_mean': mean('c_norm'), 'raw_norm_mean': mean('raw_norm'),
            'fc_mean': fc_summary['mean'], 'fc_median': fc_summary['median'],
            'fc_ci95': fc_summary['ci95'],
        },
        'gate0_tripleprime': {
            'fc_ok': fc_ok, 'delta_ok': delta_ok, 'eta_ok': eta_ok,
            'pass': bool(fc_ok and delta_ok and eta_ok),
            'rules': {
                'fc': 'median f_c ≥ 0.5',
                'delta': 'centered Δ CI95 下界 > 0',
                'eta': 'η = Δ/δ ≥ 0.25',
            },
        },
        'rows': rows,
        'boundary': (
            '只读、无梯度、不写 checkpoint；m/s/U_c 与 ridge 在 train 上冻结。'
            '中心化是固定线性变换，不创造信息；f_c 高而 Δ 不显著说明特异分量是噪声。'
            '单 ckpt、固定评测集、有限 train 行；donor 是随机不同图，不是语义负例；'
            'δ 是 oracle 潜变量的 decoder 敏感性，不是 I(c;y)。'),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'[cec-gate] rows={len(rows)} pass={payload["gate0_tripleprime"]["pass"]}')
    eta_text = 'nan' if eta_c is None else f'{eta_c:.3f}'
    print(f'[cec-gate] fc median={fc_summary["median"]:.3f} '
          f'centered_delta={c_delta_mean:.5f} ci={c_ci} eta={eta_text}')
    print(f'[cec-gate] raw_delta={raw_delta_mean:.5f} ci={raw_ci} '
          f'r2={r2_centered:.3f}/{r2_raw:.3f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
