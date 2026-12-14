#!/usr/bin/env python3
"""SCRG Gate 0 只读探针（math/dev.md §3.21.4）。

用法：
  python dev/probe_crossmodal_residual_gate.py CKPT --eval-pt EVAL.pt \
      --manifest MANIFEST --train-samples 256 --samples 32 --rank 8 \
      --output gate0.json [--rank-grid 1,2,4,8] [--skip 0] [--ridge 1e-2]

三项只读测量（不改训练、不改 checkpoint、不写权重）：

1. 梯度尺度（诊断量，不参与 pass）：在基座输出 b(c) 处算 ∇_b C
   （一次 decoder 反传，`autograd.grad` 只取对 b 的梯度，不写入参数 .grad），
   报告逐位置 ‖g‖、聚合 ‖G‖、ρ* = δ/‖G‖ 与 ‖b‖ 的比值。基座接近驻点时
   ‖G‖ 很小、ρ* 必然很大，因此该量只用于解释线性化是否可信，不作 go/no-go。
2. 线性残差可达性（主判据之一）：在 train 上用 ridge 拟合 r(c)=A(s(c)-mean)
   （目标是 P_r(z_y-b) 的逐位置均值），在 held-out 固定评测集上测 Δ 与
   η=Δ/δ 的逐序列配对 bootstrap CI。线性都做不到就停止。
3. 秩覆盖（主判据之二）：用 train 目标 token 的主方向，报告 rank-r 投影对
   ‖b-z_y‖² 的覆盖率，以及投影后正对照保留的 δ_r/δ。

**pass 判据（v2）**：线性残差 Δ 的 95% CI 下界 > 0 且 δ_r/δ ≥ 0.5。
ρ* 只作诊断；v1 曾把它当门，因近驻点基座必然失败而在 C309 后降级。

边界：单 ckpt、固定评测集、有限 train 行；s(c) 是源 Z 的 masked mean；
线性残差是逐位置共享的向量（不是逐位置 λ_ℓ 的完整参数化）；ridge 目标
P_r(z_y-b) 只是 §3.21 投影回归的一个可实现近似，不是最优残差。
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
from dev.probe_crossmodal_source import paired_bootstrap  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pooled_source(tokens, valid):
    """[1,L,d] 源 Z 的有效 token 均值 → [d]。"""
    weight = valid.float().unsqueeze(-1)
    return (tokens.float() * weight).sum(1)[0] / weight.sum().clamp_min(1.0)


def ce_of(decoder, z, ids, pad_id, target_mask, source_is_text=False, valid=None):
    """文本 CE；正对照（干净文本 Z）必须走 source_is_text=True + valid 协议。"""
    ce, logits, ce_mask = text_reconstruction_loss(
        decoder, z, ids, pad_id, source_is_text=source_is_text,
        valid=valid if source_is_text else None, loss_valid=target_mask)
    return ce, logits, ce_mask


def top_basis(tokens, rank):
    """train 目标 token 的中心化主方向；返回 mean [d]、U [d,r]、谱。"""
    mean = tokens.mean(0)
    centered = tokens - mean
    cov = centered.t() @ centered / max(1, centered.size(0))
    values, vectors = torch.linalg.eigh(cov)
    order = torch.argsort(values, descending=True)
    return mean, vectors[:, order[:rank]], values[order]


def project_sub(x, basis):
    """到子空间的投影（不含均值），x 最后一维为 d。"""
    return (x @ basis) @ basis.t()


def reconstruct(z, mean, basis):
    """m + P_r(z - m)。"""
    return mean + project_sub(z - mean, basis)


def fit_ridge(source, target, ridge):
    """拟合 A：target ≈ A (source - source_mean) + target_mean；返回 A 与 R²。"""
    dim = source.size(0)
    s_mean = source.mean(1, keepdim=True)
    t_mean = target.mean(1, keepdim=True)
    sc = source - s_mean
    tc = target - t_mean
    gram = sc @ sc.t()
    scale = float(torch.diagonal(gram).mean())
    lam = float(ridge) * max(scale, 1e-12)
    solved = torch.linalg.solve(
        gram + lam * torch.eye(dim, device=source.device), sc @ tc.t())
    matrix = solved.t()
    pred = matrix @ sc
    r2 = 1.0 - float((pred - tc).pow(2).sum() / tc.pow(2).sum().clamp_min(1e-12))
    return matrix, s_mean[:, 0], t_mean[:, 0], r2


def parse_rank_grid(text):
    values = sorted({int(part) for part in str(text).split(',') if part.strip()})
    if not values or values[0] <= 0:
        raise argparse.ArgumentTypeError('rank-grid 必须是正整数列表')
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ckpt')
    parser.add_argument('--eval-pt', required=True)
    parser.add_argument('--manifest', required=True,
                        help='含 train split 的 manifest，用于拟合主方向与线性残差')
    parser.add_argument('--train-samples', type=int, required=True)
    parser.add_argument('--samples', type=int, required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--rank-grid', type=parse_rank_grid, default=parse_rank_grid('1,2,4,8'))
    parser.add_argument('--ridge', type=float, default=1e-2)
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--query-mask', choices=('content', 'all_valid'),
                        default='content')
    parser.add_argument('--all-valid-targets', action='store_true')
    parser.add_argument('--base-node', choices=('reader', 'predictor'),
                        default='reader',
                        help='decoder 输入节点；reader 与当前 cross_text_gen_point=reader 一致')
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)

    if args.train_samples <= 0 or args.samples <= 0 or args.rank <= 0:
        parser.error('train-samples / samples / rank 必须为正')
    if max(args.rank_grid) < args.rank:
        args.rank_grid = sorted(set(args.rank_grid + [args.rank]))
    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        raise SystemExit('该探针需要 CUDA；CPU 只用于语法检查')

    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tokenizer, model = build_model(blob, device)
    if tokenizer is None:
        raise SystemExit('checkpoint 没有可恢复的 tokenizer')
    del blob
    pad_id, mask_id = int(tokenizer.pad_id), int(tokenizer.mask_id)
    dim = int(cfg.dim)
    if args.rank > dim:
        raise SystemExit(f'rank={args.rank} 超过 dim={dim}')

    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    if not manifest.get('train'):
        raise SystemExit('manifest 缺少非空 train split')
    images, text_ids, captions, eval_meta = load_fixed_eval(args.eval_pt)
    n_rows = int(images.size(0))
    if args.skip < 0 or args.skip + args.samples + 1 > n_rows:
        raise SystemExit(f'评测集只有 {n_rows} 行，skip+samples+1 越界')

    def base_and_source(image, ids, need_grad=False):
        """返回 (b, s, img_z, img_valid, content, valid)。"""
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
        return b, pooled_source(img_z, img_valid), img_z, img_valid, content, valid

    def target_mask_of(ids, content, valid):
        if args.all_valid_targets:
            return valid.clone()
        content_ord = content.long().cumsum(dim=1) - 1
        return content & (content_ord % 2 == 1) & (content.sum() >= 4)

    # —— train 行：目标 token 主方向、s(c) 与 P_r(z_y-b) ——
    from data_prepare.hf_datasets import mixture_iterator
    stream = mixture_iterator(
        manifest['train'], tokenizer, pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=0, include_source=False, augment=False)
    stored = []
    pca_tokens = []
    for _ in range(args.train_samples):
        sample = next(stream)
        image = torch.as_tensor(sample[0]).float().unsqueeze(0).to(device)
        ids = torch.as_tensor(sample[1]).long().unsqueeze(0).to(device)
        with torch.no_grad():
            b, source, _img_z, _img_valid, content, valid = base_and_source(image, ids)
            target_mask = target_mask_of(ids, content, valid)
            if int(target_mask.sum()) == 0:
                continue
            target_z, _ = model.text_target(ids, pad_id=pad_id)
            stored.append({
                'b': b.detach().float().cpu()[0],
                'z': target_z.detach().float().cpu()[0],
                'source': source.detach().float().cpu(),
                'mask': target_mask.cpu()[0],
                'content': content.cpu()[0],
            })
            pca_tokens.append(
                target_z.detach().float().cpu()[0][content.cpu()[0]])
    if not stored:
        raise SystemExit('train 流没有产生有效目标位置')
    tokens = torch.cat(pca_tokens, dim=0)
    mean, basis, spectrum = top_basis(tokens, max(args.rank_grid))
    basis_r = basis[:, :args.rank]
    basis_dev = basis.to(device=device)
    mean_dev = mean.to(device=device)

    source_matrix = torch.stack([row['source'] for row in stored], dim=1)
    target_rows = []
    for row in stored:
        mask = row['mask']
        diff = row['z'][mask] - row['b'][mask]
        projected = project_sub(diff, basis_r)
        target_rows.append(projected.mean(0))
    target_matrix = torch.stack(target_rows, dim=1)
    matrix, source_mean, target_mean, train_r2 = fit_ridge(
        source_matrix, target_matrix, args.ridge)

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
            b_own, s_own, _z, _v, content, valid = base_and_source(image, ids)
            b_shuf, s_shuf, _z2, _v2, _c2, _v2b = base_and_source(donor_image, ids)
            target_mask = target_mask_of(ids, content, valid)
            if int(target_mask.sum()) == 0:
                continue
            base_own_ce, _, _ = ce_of(
                model.text_decoder, b_own, ids, pad_id, target_mask)
            base_shuf_ce, _, _ = ce_of(
                model.text_decoder, b_shuf, ids, pad_id, target_mask)

            clean_own, _ = model.text_online(ids, pad_id=pad_id)
            clean_donor, _ = model.text_online(donor_ids, pad_id=pad_id)
            ctrl_own, _, _ = ce_of(
                model.text_decoder, clean_own, ids, pad_id, target_mask,
                source_is_text=True, valid=valid)
            ctrl_donor, _, _ = ce_of(
                model.text_decoder, clean_donor, ids, pad_id, target_mask,
                source_is_text=True, valid=valid)
            delta_row = float(ctrl_donor) - float(ctrl_own)

            # 线性残差：r(c)=A(s(c)-mean)，逐位置共享
            r_own = (matrix @ (s_own.cpu() - source_mean)).to(
                device=device, dtype=b_own.dtype) + target_mean.to(
                    device=device, dtype=b_own.dtype)
            r_shuf = (matrix @ (s_shuf.cpu() - source_mean)).to(
                device=device, dtype=b_own.dtype) + target_mean.to(
                    device=device, dtype=b_own.dtype)
            lr_own_ce, _, _ = ce_of(
                model.text_decoder, b_own + r_own.reshape(1, 1, -1),
                ids, pad_id, target_mask)
            lr_shuf_ce, _, _ = ce_of(
                model.text_decoder, b_shuf + r_shuf.reshape(1, 1, -1),
                ids, pad_id, target_mask)

            # 秩覆盖与 δ_r
            delta_r, coverage = {}, {}
            target_z, _ = model.text_target(ids, pad_id=pad_id)
            diff = (b_own[0][target_mask[0]] - target_z[0][target_mask[0]]).detach()
            for r in args.rank_grid:
                sub = basis_dev[:, :r]
                num = project_sub(diff, sub).pow(2).sum(-1)
                den = diff.pow(2).sum(-1).clamp_min(1e-12)
                coverage[r] = float((num / den).mean())
                zr_own = reconstruct(clean_own, mean_dev, sub)
                zr_donor = reconstruct(clean_donor, mean_dev, sub)
                c_own, _, _ = ce_of(
                    model.text_decoder, zr_own, ids, pad_id, target_mask,
                    source_is_text=True, valid=valid)
                c_donor, _, _ = ce_of(
                    model.text_decoder, zr_donor, ids, pad_id, target_mask,
                    source_is_text=True, valid=valid)
                delta_r[r] = float(c_donor) - float(c_own)

            # 梯度尺度：只取对 b 的梯度，不写参数 .grad
            with torch.enable_grad():
                b_grad, _s, _z3, _v3, _c3, _v3b = base_and_source(
                    image, ids, need_grad=True)
                ce_g, _, _ = ce_of(
                    model.text_decoder, b_grad, ids, pad_id, target_mask)
                grad, = torch.autograd.grad(ce_g, b_grad)
            grad_mean = grad[0][target_mask[0]].mean(0)
            grad_norm = float(grad_mean.norm())
            per_position = grad[0][target_mask[0]].norm(dim=-1)
            b_norm = float(b_own[0][target_mask[0]].norm(dim=-1).mean())
            rho_star = (abs(delta_row) / grad_norm) if grad_norm > 0 else float('inf')

            rows.append({
                'index': i, 'source_index': own_row, 'donor_index': donor_row,
                'n_ce': int(target_mask.sum()),
                'base_own_ce': float(base_own_ce),
                'base_shuf_ce': float(base_shuf_ce),
                'base_delta': float(base_shuf_ce) - float(base_own_ce),
                'control_own_ce': float(ctrl_own),
                'control_donor_ce': float(ctrl_donor),
                'positive_control_delta': delta_row,
                'lr_own_ce': float(lr_own_ce),
                'lr_shuf_ce': float(lr_shuf_ce),
                'lr_delta': float(lr_shuf_ce) - float(lr_own_ce),
                'lr_residual_only': (
                    float(lr_own_ce) - float(base_own_ce))
                    - (float(lr_shuf_ce) - float(base_shuf_ce)),
                'lr_residual_norm': float(r_own.norm()),
                'grad_norm_mean': grad_norm,
                'grad_norm_per_position_mean': float(per_position.mean()),
                'grad_norm_per_position_median': float(per_position.median()),
                'b_norm_mean': b_norm,
                'rho_star': float(rho_star),
                'rho_star_over_b': float(rho_star / max(b_norm, 1e-12)),
                'delta_r': {str(r): delta_r[r] for r in args.rank_grid},
                'delta_r_ratio': {
                    str(r): (delta_r[r] / delta_row if delta_row != 0 else None)
                    for r in args.rank_grid},
                'coverage': {str(r): coverage[r] for r in args.rank_grid},
            })

    if not rows:
        raise SystemExit('没有任何评测行产生有效目标位置')

    def mean(key):
        values = [float(row[key]) for row in rows
                  if math.isfinite(float(row[key]))]
        return sum(values) / len(values) if values else float('nan')

    def median(key):
        values = sorted(float(row[key]) for row in rows
                        if math.isfinite(float(row[key])))
        return values[len(values) // 2] if values else float('nan')

    base_summary = paired_bootstrap(
        rows, 'base_own_ce', 'base_shuf_ce',
        bootstrap=args.bootstrap, seed=args.seed)
    lr_summary = paired_bootstrap(
        rows, 'lr_own_ce', 'lr_shuf_ce',
        bootstrap=args.bootstrap, seed=args.seed)
    delta_mean = mean('positive_control_delta')
    lr_delta_mean = mean('lr_delta')
    lr_eta = lr_delta_mean / delta_mean if delta_mean != 0 else None
    rank_key = str(args.rank)
    rank_ratios = [row['delta_r_ratio'][rank_key] for row in rows
                   if row['delta_r_ratio'][rank_key] is not None]
    delta_r_ratio = sum(rank_ratios) / len(rank_ratios) if rank_ratios else None
    coverage_mean = sum(
        row['coverage'][rank_key] for row in rows) / len(rows)

    delta_r_curve = {}
    coverage_curve = {}
    for r in args.rank_grid:
        key = str(r)
        delta_r_curve[key] = sum(
            row['delta_r'][key] for row in rows) / len(rows)
        coverage_curve[key] = sum(
            row['coverage'][key] for row in rows) / len(rows)

    gradient_ok = median('rho_star_over_b') <= 0.2
    lr_ci = lr_summary.get('paired_bootstrap95')
    linear_ok = bool(lr_ci and lr_ci[0] > 0)
    rank_ok = bool(delta_r_ratio is not None and delta_r_ratio >= 0.5)
    payload = {
        'schema': 'crossmodal-residual-gate/v1',
        'ckpt': str(args.ckpt),
        'ckpt_sha256': sha256_file(args.ckpt),
        'eval_pt': str(args.eval_pt),
        'eval_pt_sha256': sha256_file(args.eval_pt),
        'manifest': str(args.manifest),
        'manifest_sha256': sha256_file(args.manifest),
        'eval_meta': eval_meta,
        'protocol': {
            'train_samples': args.train_samples, 'samples': args.samples,
            'skip': args.skip, 'rank': args.rank, 'rank_grid': args.rank_grid,
            'ridge': args.ridge, 'query_mask': args.query_mask,
            'targets': 'all_valid' if args.all_valid_targets
                       else 'odd_content_with_ge4_content',
            'base_node': args.base_node,
            'bootstrap': args.bootstrap, 'seed': args.seed,
            'cfg': {k: getattr(cfg, k, None) for k in (
                'dim', 'depth', 'image_size', 'text_len', 'cross_mask',
                'cross_text_weight', 'cross_pred_loss')},
        },
        'train_fit': {
            'rows_used': len(stored), 'dim': dim, 'rank': args.rank,
            'ridge_r2': train_r2,
            'target': 'mean_ℓ P_r(z_y - b)',
            'eigenvalues_top': [float(x) for x in spectrum[:max(args.rank_grid)]],
        },
        'summary': {
            'positive_control_delta_mean': delta_mean,
            'positive_control_delta_median': median('positive_control_delta'),
            'base_delta_mean': base_summary.get('other_minus_own_mean'),
            'base_delta_ci95': base_summary.get('paired_bootstrap95'),
            'lr_delta_mean': lr_delta_mean,
            'lr_delta_ci95': lr_ci,
            'lr_eta': lr_eta,
            'lr_residual_only_mean': mean('lr_residual_only'),
            'lr_residual_norm_mean': mean('lr_residual_norm'),
            'rho_star_mean': mean('rho_star'),
            'rho_star_over_b_mean': mean('rho_star_over_b'),
            'rho_star_over_b_median': median('rho_star_over_b'),
            'grad_norm_mean': mean('grad_norm_mean'),
            'b_norm_mean': mean('b_norm_mean'),
            'delta_r_curve': delta_r_curve,
            'delta_r_ratio_at_rank': delta_r_ratio,
            'coverage_curve': coverage_curve,
            'coverage_at_rank': coverage_mean,
        },
        'gate0': {
            'criterion': 'v2',
            'linear_residual_ok': linear_ok,
            'rank_coverage_ok': rank_ok,
            'pass': bool(linear_ok and rank_ok),
            'diagnostics': {
                'rho_star_over_b_median': median('rho_star_over_b'),
                'rho_star_over_b_mean': mean('rho_star_over_b'),
                'gradient_rule': 'ρ*/‖b‖ ≤ 0.2 仅用于解释一阶预算；不参与 pass',
                'gradient_budget_ok_v1': gradient_ok,
            },
            'rules': {
                'linear': 'lr_delta CI95 下界 > 0',
                'rank': 'δ_r/δ ≥ 0.5 at r=rank',
                'rho_star': 'diagnostic only',
            },
        },
        'rows': rows,
        'boundary': (
            '只读、无梯度写入、不写 checkpoint；单 ckpt、固定评测集、有限 train 行。'
            's(c) 是源 Z 的 masked mean；线性残差逐位置共享，不是完整 λ_ℓ 参数化；'
            'ridge 目标 P_r(z_y-b) 只是投影回归的近似，不排除非线性或逐位置残差；'
            'δ 是 oracle 潜变量的 decoder 敏感性，不是 I(c;y)。'),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'[gate0] rows={len(rows)} pass={payload["gate0"]["pass"]}')
    print(f"[gate0] delta={delta_mean:.5f} rho*/b median={median('rho_star_over_b'):.4f} "
          f"lr_delta={lr_delta_mean:.5f} ci={lr_ci} eta={lr_eta}")
    print(f'[gate0] delta_r/δ@{args.rank}='
          f'{"nan" if delta_r_ratio is None else f"{delta_r_ratio:.3f}"} '
          f'coverage@{args.rank}={coverage_mean:.3f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
