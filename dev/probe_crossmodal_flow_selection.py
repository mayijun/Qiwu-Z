#!/usr/bin/env python3
"""FRSD Gate 0″ 只读探针（math/dev.md §3.23.4）。

用法：
  python dev/probe_crossmodal_flow_selection.py CKPT --eval-pt EVAL.pt \
      --samples 32 --k 8 --flow-steps 8 --output gate0pp.json [--skip 0]

对每条 query、每个臂（own 图像源 / donor 图像源）从条件流采样 K 个文本潜变量，
用冻结 token decoder 在 own 目标上评分，报告：

- spread：每行候选 CE 的极差（W2 的前提；局部残差族此处≈0）；
- best_own / best_shuf：两臂各自 min_k CE；
- best_gap = best_shuf − best_own，逐序列配对 bootstrap CI；
- own_best_gain = C(b(c)) − min_k C(z_k(c); y)；
- 选择噪声零模型：用 donor caption 在 own 候选上选择，再在 own 目标上评估。

只读：无梯度、无 optimizer、不写参数 .grad/checkpoint/EMA/队列；只调用
euler_sample 与 decoder 前向。选择使用 y，只作上界，不是可部署结果。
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
from dev.probe_crossmodal_generation import conditional_samples  # noqa: E402
from dev.probe_crossmodal_source import paired_bootstrap  # noqa: E402
from model.flow import cached_projection  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ce_of(decoder, z, ids, pad_id, target_mask):
    ce, _, _ = text_reconstruction_loss(
        decoder, z, ids, pad_id, source_is_text=False, valid=None,
        loss_valid=target_mask)
    return float(ce.detach())


def ce_text(decoder, z, ids, pad_id, target_mask, valid):
    """正对照协议：干净文本 Z 走 source_is_text=True + valid。"""
    ce, _, _ = text_reconstruction_loss(
        decoder, z, ids, pad_id, source_is_text=True, valid=valid,
        loss_valid=target_mask)
    return float(ce.detach())


def bootstrap_mean(rows, key, samples, seed):
    values = [float(row[key]) for row in rows if math.isfinite(float(row[key]))]
    n = len(values)
    if n == 0:
        return {'n': 0, 'mean': None, 'ci95': None}
    mean = sum(values) / n
    if samples <= 0 or n < 2:
        return {'n': n, 'mean': mean, 'ci95': None}
    import numpy as np
    data = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = np.empty(int(samples), dtype=np.float64)
    for i in range(int(samples)):
        draws[i] = data[rng.integers(0, n, n)].mean()
    return {'n': n, 'mean': mean,
            'ci95': [float(x) for x in np.quantile(draws, [0.025, 0.975])]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ckpt')
    parser.add_argument('--eval-pt', required=True)
    parser.add_argument('--samples', type=int, required=True)
    parser.add_argument('--k', type=int, required=True)
    parser.add_argument('--flow-steps', type=int, required=True)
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

    if args.samples <= 0 or args.k <= 0 or args.flow_steps <= 0:
        parser.error('samples / k / flow-steps 必须为正')
    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        raise SystemExit('该探针需要 CUDA；CPU 只用于语法检查')

    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tokenizer, model = build_model(blob, device)
    if tokenizer is None:
        raise SystemExit('checkpoint 没有可恢复的 tokenizer')
    if model.velocity is None:
        raise SystemExit('checkpoint 未启用 flow（model.velocity 为空）')
    del blob
    pad_id, mask_id = int(tokenizer.pad_id), int(tokenizer.mask_id)
    images, text_ids, _captions, eval_meta = load_fixed_eval(args.eval_pt)
    if args.skip < 0 or args.skip + args.samples + 1 > int(images.size(0)):
        raise SystemExit('skip+samples+1 越界')

    cache = getattr(model, '_flow_projection_cache', None)
    if cache is None:
        cache = {}
        model._flow_projection_cache = cache
    projection = cached_projection(cache, 'text', model.text_decoder.head.weight)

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
        return b, img_z, img_valid

    def target_mask_of(ids, content, valid):
        if args.all_valid_targets:
            return valid.clone()
        content_ord = content.long().cumsum(dim=1) - 1
        return content & (content_ord % 2 == 1) & (content.sum() >= 4)

    def score_samples(samples, ids, mask):
        return [ce_of(model.text_decoder, samples[k], ids, pad_id, mask)
                for k in range(samples.size(0))]

    rows = []
    for i in range(args.samples):
        own_row = args.skip + i
        donor_row = own_row + 1
        image = images[own_row].float().div(255.).unsqueeze(0).to(device)
        donor_image = images[donor_row].float().div(255.).unsqueeze(0).to(device)
        ids = text_ids[own_row].long().unsqueeze(0).to(device)
        donor_ids = text_ids[donor_row].long().unsqueeze(0).to(device)
        with torch.no_grad():
            b_own, img_z, img_valid = base_of(image, ids)
            _b_shuf, donor_z, donor_valid = base_of(donor_image, ids)
            valid = ids != pad_id
            donor_valid_ids = donor_ids != pad_id
            content = text_content_mask(ids, tokenizer, pad_id)
            donor_content = text_content_mask(donor_ids, tokenizer, pad_id)
            target_mask = target_mask_of(ids, content, valid)
            donor_mask = target_mask_of(donor_ids, donor_content, donor_valid_ids)
            if int(target_mask.sum()) == 0 or int(donor_mask.sum()) == 0:
                continue
            base_own_ce = ce_of(model.text_decoder, b_own, ids, pad_id, target_mask)
            clean_own, _ = model.text_online(ids, pad_id=pad_id)
            clean_donor, _ = model.text_online(donor_ids, pad_id=pad_id)
            delta_row = ce_text(
                model.text_decoder, clean_donor, ids, pad_id, target_mask,
                valid) - ce_text(
                model.text_decoder, clean_own, ids, pad_id, target_mask, valid)

        target_len = int(ids.size(1))
        seed_base = args.seed * 100003 + i * 101
        own_samples = conditional_samples(
            model, img_z, img_valid, target_len, args.k, args.flow_steps,
            seed_base, projection)
        shuf_samples = conditional_samples(
            model, donor_z, donor_valid, target_len, args.k, args.flow_steps,
            seed_base, projection)
        with torch.no_grad():
            own_scores = score_samples(own_samples, ids, target_mask)
            shuf_scores = score_samples(shuf_samples, ids, target_mask)
            # 选择噪声零模型：用 donor caption 选，再在 own 目标上评估
            own_null_sel = score_samples(own_samples, donor_ids, donor_mask)
            shuf_null_sel = score_samples(shuf_samples, donor_ids, donor_mask)
            own_null_idx = min(range(args.k), key=lambda k: own_null_sel[k])
            shuf_null_idx = min(range(args.k), key=lambda k: shuf_null_sel[k])
            null_own = ce_of(model.text_decoder, own_samples[own_null_idx],
                             ids, pad_id, target_mask)
            null_shuf = ce_of(model.text_decoder, shuf_samples[shuf_null_idx],
                              ids, pad_id, target_mask)
            best_own = min(own_scores)
            best_shuf = min(shuf_scores)
            rows.append({
                'index': i, 'source_index': own_row, 'donor_index': donor_row,
                'n_ce': int(target_mask.sum()),
                'positive_control_delta': delta_row,
                'base_own_ce': base_own_ce,
                'own_mean_ce': sum(own_scores) / args.k,
                'shuf_mean_ce': sum(shuf_scores) / args.k,
                'best_own_ce': best_own, 'best_shuf_ce': best_shuf,
                'best_gap': best_shuf - best_own,
                'own_best_gain': base_own_ce - best_own,
                'selection_gain_own': sum(own_scores) / args.k - best_own,
                'selection_gain_shuf': sum(shuf_scores) / args.k - best_shuf,
                'null_own_ce': null_own, 'null_shuf_ce': null_shuf,
                'null_gap': null_shuf - null_own,
                'spread_own': max(own_scores) - min(own_scores),
                'spread_shuf': max(shuf_scores) - min(shuf_scores),
            })

    if not rows:
        raise SystemExit('没有任何评测行产生有效目标位置')

    def mean(key):
        values = [float(row[key]) for row in rows if math.isfinite(float(row[key]))]
        return sum(values) / len(values) if values else float('nan')

    gap_summary = paired_bootstrap(
        rows, 'best_own_ce', 'best_shuf_ce',
        bootstrap=args.bootstrap, seed=args.seed)
    null_summary = paired_bootstrap(
        rows, 'null_own_ce', 'null_shuf_ce',
        bootstrap=args.bootstrap, seed=args.seed)
    gain_summary = paired_bootstrap(
        rows, 'base_own_ce', 'best_own_ce',
        bootstrap=args.bootstrap, seed=args.seed)
    spread_summary = bootstrap_mean(rows, 'spread_own', args.bootstrap, args.seed)

    delta_mean = mean('positive_control_delta')
    best_gap_mean = gap_summary.get('other_minus_own_mean')
    gain_mean = mean('own_best_gain')
    null_gap_mean = mean('null_gap')
    spread_mean = spread_summary['mean']
    gap_ci = gap_summary.get('paired_bootstrap95')
    null_ci = null_summary.get('paired_bootstrap95')
    spread_ci = spread_summary['ci95']
    gain_ci = gain_summary.get('paired_bootstrap95')

    gap_ok = bool(gap_ci and gap_ci[0] > 0)
    selection_gain_mean = mean('selection_gain_own')
    gain_ok = bool(delta_mean > 0 and selection_gain_mean >= 0.25 * delta_mean)
    null_ok = bool(delta_mean > 0 and null_gap_mean <= 0.1 * delta_mean)
    spread_ok = bool(spread_ci and spread_ci[0] > 0.01)

    payload = {
        'schema': 'crossmodal-flow-selection/v1',
        'ckpt': str(args.ckpt),
        'ckpt_sha256': sha256_file(args.ckpt),
        'eval_pt': str(args.eval_pt),
        'eval_pt_sha256': sha256_file(args.eval_pt),
        'eval_meta': eval_meta,
        'protocol': {
            'samples': args.samples, 'skip': args.skip, 'k': args.k,
            'flow_steps': args.flow_steps,
            'query_mask': args.query_mask,
            'targets': 'all_valid' if args.all_valid_targets
                       else 'odd_content_with_ge4_content',
            'base_node': args.base_node,
            'candidates': 'euler_sample(velocity, c=image Z, projection=text head)',
            'bootstrap': args.bootstrap, 'seed': args.seed,
        },
        'summary': {
            'positive_control_delta_mean': delta_mean,
            'base_own_ce_mean': mean('base_own_ce'),
            'own_mean_ce_mean': mean('own_mean_ce'),
            'shuf_mean_ce_mean': mean('shuf_mean_ce'),
            'best_own_ce_mean': mean('best_own_ce'),
            'best_shuf_ce_mean': mean('best_shuf_ce'),
            'best_gap_mean': best_gap_mean,
            'best_gap_ci95': gap_ci,
            'own_best_gain_mean': gain_mean,
            'own_best_gain_ci95_negated': (
                [-x for x in reversed(gain_ci)] if gain_ci else None),
            'selection_gain_own_mean': selection_gain_mean,
            'selection_gain_shuf_mean': mean('selection_gain_shuf'),
            'null_gap_mean': null_gap_mean,
            'null_gap_ci95': null_ci,
            'spread_own_mean': spread_mean,
            'spread_own_ci95': spread_ci,
            'spread_shuf_mean': mean('spread_shuf'),
        },
        'gate0_doubleprime': {
            'best_gap_ok': gap_ok,
            'selection_gain_ok': gain_ok,
            'null_ok': null_ok,
            'spread_ok': spread_ok,
            'pass': bool(gap_ok and gain_ok and null_ok and spread_ok),
            'rules': {
                'best_gap': 'best_gap CI95 下界 > 0',
                'selection_gain': 'selection_gain_own_mean ≥ 0.25·δ',
                'null': 'null_gap_mean ≤ 0.1·δ',
                'spread': 'spread_own mean CI95 下界 > 0.01',
            },
        },
        'rows': rows,
        'boundary': (
            '只读、无梯度、不写 checkpoint；选择使用 y，只作上界，不是可部署结果。'
            '候选来自 8 步 Euler 采样，离散化与采样噪声进入 CE；K 个候选同源同 query，'
            '是样本内统计。best_gap 用逐臂 min，null 用 donor caption 选择后再在 own '
            '目标上评估；不证明选择偏差理论、语义 grounding 或训练收益。'),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'[flow-gate] rows={len(rows)} pass={payload["gate0_doubleprime"]["pass"]}')
    print(f'[flow-gate] delta={delta_mean:.5f} best_gap={best_gap_mean:.5f} '
          f'ci={gap_ci} sel_gain={selection_gain_mean:.5f} '
          f'base_gain={gain_mean:.5f}')
    print(f'[flow-gate] spread={spread_mean:.4f} ci={spread_ci} '
          f'null_gap={null_gap_mean:.5f} ci={null_ci}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
