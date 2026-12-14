#!/usr/bin/env python3
"""只读探针：往返幂等残差与跨模态 own−other margin（math/dev.md §3.20.7 第 3 步）。

算子定义（共享 Z，B=1，无梯度；E_I/E_T 为在线编码器，D_I/D_T 为共享解码器）：

- 自往返（同模态）：``R_I^self = E_I ∘ D_I``、``R_T^self = E_T ∘ D_T``
- 跨模态（图像起步）：``R_I^cross = E_I ∘ D_I ∘ E_T ∘ D_T``
  （图像 Z → 文本 token → 文本 Z → 图像 → 图像 Z）
- 跨模态（文本起步）：``R_T^cross = E_T ∘ D_T ∘ E_I ∘ D_I``
  （文本 Z → 图像 → 图像 Z → 文本 token → 文本 Z）

对每个算子记 ``z1 = R z``、``z2 = R z1``，报告（§3.20.6 第 1 条）：

- ``hop1 = ‖z1 − z‖``：**不是**对齐读数；``P ≠ id`` 时必然非零，只作对照。
- ``hop2 = ‖R(Rz) − Rz‖ = ‖z2 − z1‖``：幂等残差，命题 A1 的正确读数。
- ``hop2_over_hop1``：<1 收缩、=0 幂等、>1 漂移。

两个残差都按 token 平均 L2、并用起点 ``z`` 的 RMS 归一化，故尺度无关。
文本中间量是 argmax 离散 token，``R_T^self`` 天然接近严格幂等（离散投影），
只能当对照，不能当对齐证据（命题 C：同模态零残差不产生共享语义）。

own−other margin（仅图像起步的跨模态往返，第一批）：
``margin = d(往返结果, donor) − d(往返结果, own)``，正值表示实例身份在往返后
仍更接近 own。同时报告自重建 / 跨模态重建 MSE 与文本 CE 水平——命题 B 的前提是
解码器可信；解码欠拟合时 margin 与生成损失都不能读成对齐。

用法：
  python dev/roundtrip_idempotence_probe.py CKPT --eval-pt EVAL.pt \\
      --samples 32 --output out.json [--device cuda] [--skip 0] [--bootstrap 2000]

``CKPT`` / ``--eval-pt`` / ``--samples`` / ``--output`` 全部必填，没有默认 run。
``EVAL.pt`` 由 ``dev/export_eval_set.py`` 导出，保证每次探针看到同一批图像与 id。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.probe_crossmodal_source import paired_bootstrap  # noqa: E402

DIRECTIONS = ('self_image', 'self_text', 'cross_i2t2i', 'cross_t2i2t')


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def token_mean_l2(a, b, valid):
    """[1,L,d] 两个 Z 的逐 token L2 距离按有效位取均值。"""
    diff = (a.float() - b.float()).pow(2).sum(-1)
    return masked_mean(diff, valid).sqrt().mean().item()


def token_rms(z, valid):
    """[1,L,d] Z 在有效位上的全局 RMS（每 token 平方和先按位平均）。"""
    return masked_mean(z.float().pow(2).sum(-1), valid).sqrt().item()


def masked_mean(values, valid):
    w = valid.float()
    return (values * w).sum() / w.sum().clamp_min(1.0)


def hop_pair(z0, z1, z2, valid):
    """两次应用同一算子的残差对；hop1 与 hop2 共用 z0 的 RMS 作归一化。"""
    ref = token_rms(z0, valid)
    hop1 = token_mean_l2(z1, z0, valid) / max(ref, 1e-12)
    hop2 = token_mean_l2(z2, z1, valid) / max(ref, 1e-12)
    return {'hop1': hop1, 'hop2': hop2,
            'hop2_over_hop1': hop2 / hop1 if hop1 > 1e-12 else None,
            'scale_rms': ref}


def image_mse(pred, target):
    return float((pred.float() - target.float()).pow(2).mean())


def safe_valid(valid):
    """全 pad（早期解码可能全输出 pad）时退化为全有效，避免 attention key 全被屏蔽。"""
    return valid if bool(valid.any()) else torch.ones_like(valid)


def decode_diversity(ids):
    """argmax 解码的离散度：唯一 token 占比与最高频 token 占比（0≈常数序列）。"""
    flat = ids.flatten()
    top = torch.bincount(flat).max().item()
    return {'unique_frac': float(flat.unique().numel()) / float(flat.numel()),
            'top_token_frac': float(top) / float(flat.numel())}


def content_mask(logits, target_ids, positions):
    """在给定位置上对目标 id 取逐位 CE 均值。"""
    rows = logits[0].index_select(0, positions).float()
    ids = target_ids[0].index_select(0, positions)
    return float(F.cross_entropy(rows, ids, reduction='mean'))


def summarize(values):
    kept = [float(v) for v in values if v is not None]
    if not kept:
        return {'n': 0, 'valid': False}
    t = torch.tensor(kept, dtype=torch.float64)
    return {
        'n': len(kept), 'valid': True,
        'mean': float(t.mean()), 'p50': float(t.quantile(0.5)),
        'p90': float(t.quantile(0.9)),
        'min': float(t.min()), 'max': float(t.max()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ckpt')
    parser.add_argument('--eval-pt', required=True,
                        help='dev/export_eval_set.py 导出的固定评测集')
    parser.add_argument('--samples', type=int, required=True,
                        help='样本数（每条样本用一个 donor = 下一条）')
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)

    if args.samples <= 0:
        parser.error('--samples 必须为正')
    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        raise SystemExit('该探针需要 CUDA；CPU 只用于语法/单测检查')

    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tokenizer, model = build_model(blob, device)
    if tokenizer is None:
        raise SystemExit('checkpoint 没有可恢复的 tokenizer')
    step = blob.get('step') or blob.get('global_step')
    del blob
    pad_id = int(tokenizer.pad_id)
    model.eval()

    images, text_ids, captions, eval_meta = load_fixed_eval(args.eval_pt)
    n_rows = int(images.size(0))
    if args.skip < 0 or args.skip + args.samples + 1 > n_rows:
        raise SystemExit(f'评测集只有 {n_rows} 行，skip+samples+1 越界')

    n_patches = int(cfg.n_patches)
    text_len = int(cfg.text_len)
    # 跨模态往返要求中间长度对两个解码器都合法（pos_embed 上限）。
    enabled = {
        'self_image': True,
        'self_text': True,
        'cross_i2t2i': n_patches <= text_len,
        'cross_t2i2t': text_len <= n_patches,
    }

    rows = []
    for i in range(args.samples):
        own_row = args.skip + i
        donor_row = own_row + 1
        x = images[own_row].float().div(255.0).unsqueeze(0).to(device)
        x_don = images[donor_row].float().div(255.0).unsqueeze(0).to(device)
        ids = text_ids[own_row].long().unsqueeze(0).to(device)
        ids_don = text_ids[donor_row].long().unsqueeze(0).to(device)
        valid_t = ids != pad_id
        record = {
            'index': i, 'source_index': own_row, 'donor_index': donor_row,
            'n_content': int(valid_t.sum()),
            'caption': str(captions[own_row])[:200] if captions else '',
        }

        with torch.no_grad():
            z_i, valid_i = model.image_online(x)
            z_t, _ = model.text_online(ids, pad_id=pad_id)

            # —— 自往返：图像 ——
            if enabled['self_image']:
                img1 = model.image_decoder(z_i, valid=valid_i)
                z1, valid1 = model.image_online(img1)
                img2 = model.image_decoder(z1, valid=valid1)
                z2, _ = model.image_online(img2)
                record['self_image'] = hop_pair(z_i, z1, z2, valid_i)
                record['self_image']['recon_mse'] = image_mse(img1, x)
                record['self_image']['recon_mse_hop2'] = image_mse(img2, x)

            # —— 自往返：文本（离散，对照） ——
            if enabled['self_text']:
                ids1 = model.text_decoder(z_t, valid=valid_t).argmax(-1)
                z1t, valid1t = model.text_online(ids1, pad_id=pad_id)
                ids2 = model.text_decoder(z1t, valid=valid1t).argmax(-1)
                z2t, _ = model.text_online(ids2, pad_id=pad_id)
                record['self_text'] = hop_pair(z_t, z1t, z2t, valid_t)
                record['self_text']['token_match_12'] = float(
                    (ids1[valid_t] == ids2[valid_t]).float().mean())

            # —— 跨模态：图像起步（图像 Z → 文本 token → 文本 Z → 图像 → 图像 Z）——
            if enabled['cross_i2t2i']:
                logits_i = model.text_decoder(z_i, valid=valid_i)
                ids_h = logits_i.argmax(-1)
                zt_h, valid_th = model.text_online(ids_h, pad_id=pad_id)
                img_h = model.image_decoder(zt_h, valid=safe_valid(valid_th))
                z_i1, valid_i1 = model.image_online(img_h)

                logits_i1 = model.text_decoder(z_i1, valid=valid_i1)
                ids_h2 = logits_i1.argmax(-1)
                zt_h2, valid_th2 = model.text_online(ids_h2, pad_id=pad_id)
                img_h2 = model.image_decoder(zt_h2, valid=safe_valid(valid_th2))
                z_i2, _ = model.image_online(img_h2)

                record['cross_i2t2i'] = hop_pair(z_i, z_i1, z_i2, valid_i)
                record['cross_i2t2i'].update({
                    'recon_mse_hop1': image_mse(img_h, x),
                    'recon_mse_hop2': image_mse(img_h2, x),
                    'decoded_text_valid_frac': float(valid_th.float().mean()),
                    'decoded_text_hop1': decode_diversity(ids_h),
                    'decoded_text_hop2': decode_diversity(ids_h2),
                })

                # own−other margin：第一跳的文本 Z 与解码图像分别对齐 own / donor
                z_t_don, _ = model.text_online(ids_don, pad_id=pad_id)
                d_txt_own = token_mean_l2(zt_h, z_t, valid_t)
                d_txt_don = token_mean_l2(zt_h, z_t_don, valid_t)
                mse_own = image_mse(img_h, x)
                mse_don = image_mse(img_h, x_don)
                shared = valid_t & (ids_don != pad_id)
                positions = shared[0].nonzero(as_tuple=False).flatten()
                if positions.numel() > 0:
                    ce_own = content_mask(logits_i, ids, positions)
                    ce_don = content_mask(logits_i, ids_don, positions)
                else:
                    ce_own = ce_don = None
                record.update({
                    'text_own_dist': d_txt_own, 'text_donor_dist': d_txt_don,
                    'text_margin': d_txt_don - d_txt_own,
                    'image_own_mse': mse_own, 'image_donor_mse': mse_don,
                    'image_margin': mse_don - mse_own,
                    'text_ce_own': ce_own, 'text_ce_donor': ce_don,
                    'text_ce_margin': (ce_don - ce_own
                                       if ce_own is not None else None),
                })
                del logits_i, logits_i1

            # —— 跨模态：文本起步（文本 Z → 图像 → 图像 Z → 文本 token → 文本 Z）——
            if enabled['cross_t2i2t']:
                img_t = model.image_decoder(z_t, valid=valid_t)
                z_i_t, valid_i_t = model.image_online(img_t)
                ids_t = model.text_decoder(z_i_t, valid=valid_i_t).argmax(-1)
                z_t1, valid_t1 = model.text_online(ids_t, pad_id=pad_id)

                img_t2 = model.image_decoder(z_t1, valid=safe_valid(valid_t1))
                z_i_t2, valid_i_t2 = model.image_online(img_t2)
                ids_t2 = model.text_decoder(z_i_t2, valid=valid_i_t2).argmax(-1)
                z_t2, valid_t2 = model.text_online(ids_t2, pad_id=pad_id)

                record['cross_t2i2t'] = hop_pair(z_t, z_t1, z_t2, valid_t)
                record['cross_t2i2t'].update({
                    'recon_mse_hop1': image_mse(img_t, x),
                    'recon_mse_hop2': image_mse(img_t2, x),
                    'decoded_text_valid_frac_hop1': float(valid_t1.float().mean()),
                    'decoded_text_valid_frac_hop2': float(valid_t2.float().mean()),
                    'decoded_text_hop1': decode_diversity(ids_t),
                    'decoded_text_hop2': decode_diversity(ids_t2),
                })

        rows.append(record)

    summary = {}
    for name in DIRECTIONS:
        if not enabled[name]:
            summary[name] = {'valid': False, 'reason': 'length_mismatch'}
            continue
        entry = {
            'hop1': summarize([(r.get(name) or {}).get('hop1') for r in rows]),
            'hop2': summarize([(r.get(name) or {}).get('hop2') for r in rows]),
            'hop2_over_hop1': summarize(
                [(r.get(name) or {}).get('hop2_over_hop1') for r in rows]),
            'recon_mse_hop1': summarize(
                [(r.get(name) or {}).get('recon_mse') for r in rows]),
            'recon_mse_hop2': summarize(
                [(r.get(name) or {}).get('recon_mse_hop2') for r in rows]),
        }
        if name in ('cross_i2t2i', 'cross_t2i2t'):
            entry['decoded_unique_frac_hop1'] = summarize([
                ((r.get(name) or {}).get('decoded_text_hop1') or {}).get('unique_frac')
                for r in rows])
            entry['decoded_top_token_frac_hop1'] = summarize([
                ((r.get(name) or {}).get('decoded_text_hop1') or {}).get('top_token_frac')
                for r in rows])
        summary[name] = entry
    for key in ('text_margin', 'image_margin', 'text_ce_margin'):
        summary[key] = paired_bootstrap(
            [r for r in rows if r.get(key) is not None],
            'text_own_dist' if key == 'text_margin' else (
                'image_own_mse' if key == 'image_margin' else 'text_ce_own'),
            'text_donor_dist' if key == 'text_margin' else (
                'image_donor_mse' if key == 'image_margin' else 'text_ce_donor'),
            bootstrap=args.bootstrap, seed=args.seed,
        ) if rows else {'valid': False}
    summary['text_ce_level'] = summarize(
        [r.get('text_ce_own') for r in rows])

    payload = {
        'schema': 'roundtrip-idempotence/v1',
        'ckpt': str(args.ckpt),
        'ckpt_sha256': sha256_file(args.ckpt),
        'ckpt_step': step,
        'eval_pt': str(args.eval_pt),
        'eval_pt_sha256': sha256_file(args.eval_pt),
        'eval_meta': eval_meta,
        'protocol': {
            'samples': args.samples, 'skip': args.skip,
            'device': str(device), 'seed': args.seed,
            'bootstrap': args.bootstrap,
            'n_patches': n_patches, 'text_len': text_len,
            'enabled': enabled,
            'residual': 'token-mean L2 normalized by RMS of the starting Z',
            'text_hop': 'argmax discrete token (R_T^self is idempotent by construction)',
            'cfg': {k: getattr(cfg, k, None) for k in (
                'dim', 'depth', 'backbone', 'image_size', 'text_len',
                'cross_mask', 'flow_enabled', 'flow_cond_enabled')},
        },
        'rows': rows,
        'summary': summary,
        'definitions': {
            'self_image': 'R = E_I ∘ D_I',
            'self_text': 'R = E_T ∘ D_T (argmax decode; discrete control)',
            'cross_i2t2i': 'R = E_I ∘ D_I ∘ E_T ∘ D_T',
            'cross_t2i2t': 'R = E_T ∘ D_T ∘ E_I ∘ D_I',
            'hop1': '||Rz - z||  (not the alignment reading)',
            'hop2': '||R(Rz) - Rz||  (idempotence residual, math/dev.md 3.20.6)',
            'margin': 'd(result, donor) - d(result, own); positive = closer to own',
        },
        'boundary': (
            '只读、无梯度、不改权重；单 ckpt、固定评测集、有限样本、B=1。'
            'hop2≈0 只说明该算子在本样本上近似幂等，不证明对齐；'
            '解码器欠拟合时（recon_mse 高、text CE 接近 ln V）margin 与生成损失不能读成对齐证据'
            '（命题 B 的否定侧）。跨模态判断需要在阶段推进后的第二个 ckpt 上重复本探针。'),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')

    print(f'[probe] ckpt={args.ckpt} step={step} rows={len(rows)} output={args.output}')
    for name in DIRECTIONS:
        entry = summary[name]
        if not entry.get('valid', True) or 'hop2' not in entry:
            print(f'[probe] {name}: skipped ({entry.get("reason")})')
            continue
        print(f"[probe] {name}: hop1={entry['hop1']['mean']:.4f} "
              f"hop2={entry['hop2']['mean']:.4f} "
              f"ratio={(entry['hop2_over_hop1']['mean'] if entry['hop2_over_hop1']['valid'] else float('nan')):.3f}")
    for key in ('text_margin', 'image_margin', 'text_ce_margin'):
        entry = summary[key]
        if entry.get('valid'):
            print(f"[probe] {key}: {entry['other_minus_own_mean']:.5f} "
                  f"ci={entry.get('paired_bootstrap95')}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
