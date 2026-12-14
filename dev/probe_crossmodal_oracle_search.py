#!/usr/bin/env python3
"""VSCG Gate 0′ 只读 oracle 搜索（math/dev.md §3.22.4）。

用法：
  python dev/probe_crossmodal_oracle_search.py CKPT --eval-pt EVAL.pt \
      --manifest MANIFEST --train-samples 256 --samples 32 --rank 8 \
      --steps 20 --output oracle.json [--skip 0] [--lr 0.05] [--max-norm 2.0]

对每条 query、每个臂，在 rank-r 敏感子空间里直接优化残差 a∈R^r
（z = b(c) + U a），用 token decoder 的 own-target CE 作为搜索目标：

- oracle_own / oracle_shuf：两臂各自最小化 own 目标 CE；
- oracle_gap = oracle_shuf − oracle_own（逐臂最优的配对间隔）；
- ceiling_gap = max_a C(b_shuf+Ua) − min_a C(b_own+Ua)（§3.22 命题 V3 的严格上界）；
- null：用 donor caption 作为搜索目标、再在 own 目标上评估，度量选择噪声。

只读边界：a 是唯一的可训练张量；用 `autograd.grad(ce, a)` 手动 Adam，不写任何
模型参数的 .grad，不建 optimizer、不写 checkpoint、不更新 EMA/队列。
oracle 使用 y，只作上界，不是可部署结果。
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
from dev.probe_crossmodal_residual_gate import pooled_source, top_basis  # noqa: E402
from dev.probe_crossmodal_source import paired_bootstrap  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ce_scalar(decoder, z, ids, pad_id, target_mask, source_is_text=False, valid=None):
    ce, _, _ = text_reconstruction_loss(
        decoder, z, ids, pad_id, source_is_text=source_is_text,
        valid=valid if source_is_text else None, loss_valid=target_mask)
    return ce


def optimize_residual(decoder, base, basis, search_ids, pad_id, search_mask,
                      eval_ids, eval_mask, steps, lr, max_norm, ascent):
    """手动 Adam 只更新 a；返回 (搜索最优 CE, eval CE, a, ‖a‖, clamp 次数)。"""
    a = torch.zeros(basis.size(1), device=basis.device)
    moment = torch.zeros_like(a)
    velocity = torch.zeros_like(a)
    best_value = float('-inf') if ascent else float('inf')
    best_a = a.clone()
    clamp_hits = 0
    for step in range(1, int(steps) + 1):
        a = a.detach().requires_grad_(True)
        z = base + (a @ basis.t()).reshape(1, 1, -1)
        ce = ce_scalar(decoder, z, search_ids, pad_id, search_mask)
        value = float(ce.detach())
        if (ascent and value > best_value) or ((not ascent) and value < best_value):
            best_value = value
            best_a = a.detach().clone()
        grad, = torch.autograd.grad(ce, a)
        if ascent:
            grad = -grad
        moment = 0.9 * moment + 0.1 * grad
        velocity = 0.999 * velocity + 0.001 * grad * grad
        m_hat = moment / (1.0 - 0.9 ** step)
        v_hat = velocity / (1.0 - 0.999 ** step)
        a = a.detach() - lr * m_hat / (v_hat.sqrt() + 1e-8)
        if max_norm > 0:
            norm = float(a.norm())
            if norm > max_norm:
                a = a * (max_norm / norm)
                clamp_hits += 1
    with torch.no_grad():
        z = base + (best_a @ basis.t()).reshape(1, 1, -1)
        eval_ce = float(ce_scalar(decoder, z, eval_ids, pad_id, eval_mask))
    return best_value, eval_ce, best_a, float(best_a.norm()), clamp_hits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ckpt')
    parser.add_argument('--eval-pt', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--train-samples', type=int, required=True,
                        help='拟合 U 的 train 目标 token 行数')
    parser.add_argument('--samples', type=int, required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--steps', type=int, required=True,
                        help='每个搜索的 Adam 步数')
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--max-norm', type=float, default=2.0,
                        help='‖a‖ 上界（U 正交，故等于潜空间残差范数）；0=不限制')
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

    if args.train_samples <= 0 or args.samples <= 0 or args.rank <= 0:
        parser.error('train-samples / samples / rank 必须为正')
    if args.steps <= 0:
        parser.error('steps 必须为正')
    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        raise SystemExit('该探针需要 CUDA；CPU 只用于语法检查')

    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tokenizer, model = build_model(blob, device)
    if tokenizer is None:
        raise SystemExit('checkpoint 没有可恢复的 tokenizer')
    del blob
    pad_id, mask_id = int(tokenizer.pad_id), int(tokenizer.mask_id)
    if args.rank > int(cfg.dim):
        raise SystemExit(f'rank={args.rank} 超过 dim={cfg.dim}')

    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    if not manifest.get('train'):
        raise SystemExit('manifest 缺少非空 train split')
    images, text_ids, captions, eval_meta = load_fixed_eval(args.eval_pt)
    if args.skip < 0 or args.skip + args.samples + 1 > int(images.size(0)):
        raise SystemExit('skip+samples+1 越界')

    def base_of(image, ids, need_grad=False):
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
        context = torch.enable_grad() if need_grad else torch.no_grad()
        with context:
            b = model.txt_from_img(
                query_z, img_z, q_valid=valid, source_valid=img_valid)
            if args.base_node == 'predictor':
                b = model.predictor(b)
        return b

    def target_mask_of(ids, content, valid):
        if args.all_valid_targets:
            return valid.clone()
        content_ord = content.long().cumsum(dim=1) - 1
        return content & (content_ord % 2 == 1) & (content.sum() >= 4)

    # —— train 目标 token 主方向 U ——
    from data_prepare.hf_datasets import mixture_iterator
    stream = mixture_iterator(
        manifest['train'], tokenizer, pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=0, include_source=False, augment=False)
    pca_tokens = []
    for _ in range(args.train_samples):
        sample = next(stream)
        image = torch.as_tensor(sample[0]).float().unsqueeze(0).to(device)
        ids = torch.as_tensor(sample[1]).long().unsqueeze(0).to(device)
        with torch.no_grad():
            content = text_content_mask(ids, tokenizer, pad_id)
            target_z, _ = model.text_target(ids, pad_id=pad_id)
            pca_tokens.append(target_z.float().cpu()[0][content.cpu()[0]])
    if not pca_tokens:
        raise SystemExit('train 流没有产生内容 token')
    tokens = torch.cat(pca_tokens, dim=0)
    _mean, basis, _spectrum = top_basis(tokens, args.rank)
    basis = basis.to(device=device)

    rows = []
    for i in range(args.samples):
        own_row = args.skip + i
        donor_row = own_row + 1
        image = images[own_row].float().div(255.).unsqueeze(0).to(device)
        donor_image = images[donor_row].float().div(255.).unsqueeze(0).to(device)
        ids = text_ids[own_row].long().unsqueeze(0).to(device)
        donor_ids = text_ids[donor_row].long().unsqueeze(0).to(device)
        with torch.no_grad():
            b_own = base_of(image, ids)
            b_shuf = base_of(donor_image, ids)
            valid = ids != pad_id
            donor_valid = donor_ids != pad_id
            content = text_content_mask(ids, tokenizer, pad_id)
            donor_content = text_content_mask(donor_ids, tokenizer, pad_id)
            target_mask = target_mask_of(ids, content, valid)
            donor_mask = target_mask_of(donor_ids, donor_content, donor_valid)
            if int(target_mask.sum()) == 0 or int(donor_mask.sum()) == 0:
                continue
            base_own_ce = float(ce_scalar(
                model.text_decoder, b_own, ids, pad_id, target_mask))
            base_shuf_ce = float(ce_scalar(
                model.text_decoder, b_shuf, ids, pad_id, target_mask))
            clean_own, _ = model.text_online(ids, pad_id=pad_id)
            clean_donor, _ = model.text_online(donor_ids, pad_id=pad_id)
            delta_row = float(ce_scalar(
                model.text_decoder, clean_donor, ids, pad_id, target_mask,
                source_is_text=True, valid=valid)) - float(ce_scalar(
                model.text_decoder, clean_own, ids, pad_id, target_mask,
                source_is_text=True, valid=valid))

        oracle_own_search, oracle_own_ce, a_own, a_own_norm, c1 = optimize_residual(
            model.text_decoder, b_own, basis, ids, pad_id, target_mask,
            ids, target_mask, args.steps, args.lr, args.max_norm, False)
        oracle_shuf_search, oracle_shuf_ce, a_shuf, a_shuf_norm, c2 = optimize_residual(
            model.text_decoder, b_shuf, basis, ids, pad_id, target_mask,
            ids, target_mask, args.steps, args.lr, args.max_norm, False)
        ceiling_search, ceiling_shuf_ce, a_ceil, a_ceil_norm, c3 = optimize_residual(
            model.text_decoder, b_shuf, basis, ids, pad_id, target_mask,
            ids, target_mask, args.steps, args.lr, args.max_norm, True)
        null_own_search, null_own_ce, a_null_own, a_null_own_norm, c4 = optimize_residual(
            model.text_decoder, b_own, basis, donor_ids, pad_id, donor_mask,
            ids, target_mask, args.steps, args.lr, args.max_norm, False)
        null_shuf_search, null_shuf_ce, a_null_shuf, a_null_shuf_norm, c5 = optimize_residual(
            model.text_decoder, b_shuf, basis, donor_ids, pad_id, donor_mask,
            ids, target_mask, args.steps, args.lr, args.max_norm, False)

        rows.append({
            'index': i, 'source_index': own_row, 'donor_index': donor_row,
            'n_ce': int(target_mask.sum()),
            'base_own_ce': base_own_ce, 'base_shuf_ce': base_shuf_ce,
            'base_gap': base_shuf_ce - base_own_ce,
            'positive_control_delta': delta_row,
            'oracle_own_search': oracle_own_search,
            'oracle_own_ce': oracle_own_ce,
            'oracle_shuf_search': oracle_shuf_search,
            'oracle_shuf_ce': oracle_shuf_ce,
            'oracle_own_gain': base_own_ce - oracle_own_ce,
            'oracle_shuf_gain': base_shuf_ce - oracle_shuf_ce,
            'oracle_gap': oracle_shuf_ce - oracle_own_ce,
            'ceiling_shuf_ce': ceiling_shuf_ce,
            'ceiling_gap': ceiling_shuf_ce - oracle_own_ce,
            'null_own_search': null_own_search,
            'null_own_ce': null_own_ce,
            'null_shuf_ce': null_shuf_ce,
            'null_own_gain': base_own_ce - null_own_ce,
            'null_gap': null_shuf_ce - null_own_ce,
            'a_own_norm': a_own_norm, 'a_shuf_norm': a_shuf_norm,
            'a_ceiling_norm': a_ceil_norm,
            'a_null_own_norm': a_null_own_norm,
            'a_null_shuf_norm': a_null_shuf_norm,
            'clamp_hits': c1 + c2 + c3 + c4 + c5,
        })

    if not rows:
        raise SystemExit('没有任何评测行产生有效目标位置')

    def mean(key):
        values = [float(row[key]) for row in rows if math.isfinite(float(row[key]))]
        return sum(values) / len(values) if values else float('nan')

    gap_summary = paired_bootstrap(
        rows, 'oracle_own_ce', 'oracle_shuf_ce',
        bootstrap=args.bootstrap, seed=args.seed)
    gain_summary = paired_bootstrap(
        rows, 'base_own_ce', 'oracle_own_ce',
        bootstrap=args.bootstrap, seed=args.seed)
    null_summary = paired_bootstrap(
        rows, 'null_own_ce', 'null_shuf_ce',
        bootstrap=args.bootstrap, seed=args.seed)
    ceiling_summary = paired_bootstrap(
        rows, 'oracle_own_ce', 'ceiling_shuf_ce',
        bootstrap=args.bootstrap, seed=args.seed)

    delta_mean = mean('positive_control_delta')
    gain_mean = mean('oracle_own_gain')
    null_gap_mean = mean('null_gap')
    gap_ci = gap_summary.get('paired_bootstrap95')
    null_ci = null_summary.get('paired_bootstrap95')
    ceiling_ci = ceiling_summary.get('paired_bootstrap95')
    oracle_ok = bool(gap_ci and gap_ci[0] > 0)
    gain_ok = bool(delta_mean > 0 and gain_mean >= 0.25 * delta_mean)
    null_ok = bool(delta_mean > 0 and null_gap_mean <= 0.1 * delta_mean)

    payload = {
        'schema': 'crossmodal-oracle-search/v1',
        'ckpt': str(args.ckpt),
        'ckpt_sha256': sha256_file(args.ckpt),
        'eval_pt': str(args.eval_pt),
        'eval_pt_sha256': sha256_file(args.eval_pt),
        'manifest': str(args.manifest),
        'manifest_sha256': sha256_file(args.manifest),
        'eval_meta': eval_meta,
        'protocol': {
            'train_samples': args.train_samples, 'samples': args.samples,
            'skip': args.skip, 'rank': args.rank, 'steps': args.steps,
            'lr': args.lr, 'max_norm': args.max_norm,
            'query_mask': args.query_mask,
            'targets': 'all_valid' if args.all_valid_targets
                       else 'odd_content_with_ge4_content',
            'base_node': args.base_node,
            'solver': 'manual Adam on a only; autograd.grad(ce, a); no param .grad',
            'bootstrap': args.bootstrap, 'seed': args.seed,
        },
        'summary': {
            'positive_control_delta_mean': delta_mean,
            'base_gap_mean': mean('base_gap'),
            'oracle_own_ce_mean': mean('oracle_own_ce'),
            'oracle_shuf_ce_mean': mean('oracle_shuf_ce'),
            'oracle_own_gain_mean': gain_mean,
            'oracle_shuf_gain_mean': mean('oracle_shuf_gain'),
            'oracle_gap_mean': gap_summary.get('other_minus_own_mean'),
            'oracle_gap_ci95': gap_ci,
            'oracle_gain_ci95_negated': (
                [-x for x in reversed(gain_summary['paired_bootstrap95'])]
                if gain_summary.get('paired_bootstrap95') else None),
            'ceiling_gap_mean': ceiling_summary.get('other_minus_own_mean'),
            'ceiling_gap_ci95': ceiling_ci,
            'null_gap_mean': null_gap_mean,
            'null_gap_ci95': null_ci,
            'null_own_gain_mean': mean('null_own_gain'),
            'a_norm_mean': mean('a_own_norm'),
            'clamp_hits_mean': mean('clamp_hits'),
        },
        'gate0_prime': {
            'oracle_gap_ok': oracle_ok,
            'own_gain_ok': gain_ok,
            'null_ok': null_ok,
            'pass': bool(oracle_ok and gain_ok and null_ok),
            'rules': {
                'oracle': 'oracle_gap CI95 下界 > 0',
                'gain': 'oracle_own_gain_mean ≥ 0.25·δ',
                'null': 'null_gap_mean ≤ 0.1·δ',
            },
        },
        'rows': rows,
        'boundary': (
            '只读：唯一被优化的是 a，不写模型参数 .grad/checkpoint/EMA/队列。'
            'oracle 使用 y，只作上界，不是可部署结果；搜索可能利用非语义 CE 方向。'
            'ceiling_gap 用 max_a 构造，是严格但偏松的上界；max-norm 会截断搜索。'
            'U 由有限 train 行拟合；donor 是随机不同图，不是语义负例；'
            'δ 是 oracle 潜变量的 decoder 敏感性，不是 I(c;y)。'),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'[oracle] rows={len(rows)} pass={payload["gate0_prime"]["pass"]}')
    print(f'[oracle] delta={delta_mean:.5f} gain={gain_mean:.5f} '
          f'gap={payload["summary"]["oracle_gap_mean"]:.5f} ci={gap_ci}')
    print(f'[oracle] ceiling={payload["summary"]["ceiling_gap_mean"]:.5f} '
          f'null_gap={null_gap_mean:.5f} ci={null_ci} '
          f'clamp={payload["summary"]["clamp_hits_mean"]:.1f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
