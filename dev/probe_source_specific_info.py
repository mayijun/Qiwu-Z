#!/usr/bin/env python3
"""源 Z 可分特异信息审计（只读，math/dev.md §3.24 后续）。

用法：
  python dev/probe_source_specific_info.py CKPT --eval-pt EVAL.pt \
      --manifest MANIFEST --train-samples 256 --samples 32 \
      --output ssi.json [--skip 0] [--top-words 32]

三个只读问题：
1. 源 token 的方差有多少是"图像间"（特异）而不是"图像内"（nuisance）？
2. 从 pooled 源 Z 能否在 held-out 上把正确 caption 从 N 个里排前面？
   （ridge 到 caption 的文本 Z 均值；MRR/top-1 vs 源置换零模型）
3. 从 pooled 源 Z 能否预测 caption 里出现哪些词？
   （ridge 到 top-K 词的 presence；mean AUC vs 源置换零模型）

只读：无梯度、无 optimizer、不写参数 .grad/checkpoint/EMA/队列。ridge 是
闭式解；源置换零模型用固定排列重复 10 次。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob, text_content_mask  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.probe_crossmodal_residual_gate import fit_ridge, pooled_source  # noqa: E402


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ckpt')
    parser.add_argument('--eval-pt', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--train-samples', type=int, required=True)
    parser.add_argument('--samples', type=int, required=True)
    parser.add_argument('--top-words', type=int, default=32)
    parser.add_argument('--min-word-count', type=int, default=10)
    parser.add_argument('--ridge', type=float, default=1e-2)
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--query-mask', choices=('content', 'all_valid'),
                        default='content')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)

    if args.train_samples <= 0 or args.samples <= 1:
        parser.error('train-samples 必须为正，samples 至少为 2')
    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        raise SystemExit('该探针需要 CUDA；CPU 只用于语法检查')

    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tokenizer, model = build_model(blob, device)
    if tokenizer is None:
        raise SystemExit('checkpoint 没有可恢复的 tokenizer')
    del blob
    pad_id, mask_id = int(tokenizer.pad_id), int(tokenizer.mask_id)
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    if not manifest.get('train'):
        raise SystemExit('manifest 缺少非空 train split')
    images, text_ids, _captions, eval_meta = load_fixed_eval(args.eval_pt)
    if args.skip < 0 or args.skip + args.samples > int(images.size(0)):
        raise SystemExit('skip+samples 越界')

    def source_of(image):
        with torch.no_grad():
            img_z, img_valid = model.image_online(image)
        return img_z, img_valid

    # —— train：pooled 源、caption 文本 Z 均值、词标签、图像内方差 ——
    from data_prepare.hf_datasets import mixture_iterator
    stream = mixture_iterator(
        manifest['train'], tokenizer, pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=0, include_source=False, augment=False)
    pooled, text_means, word_rows = [], [], []
    within_sum = None
    within_count = 0
    image_means = []
    for _ in range(args.train_samples):
        sample = next(stream)
        image = torch.as_tensor(sample[0]).float().unsqueeze(0).to(device)
        ids = torch.as_tensor(sample[1]).long().unsqueeze(0).to(device)
        with torch.no_grad():
            img_z, img_valid = source_of(image)
            target_z, _ = model.text_target(ids, pad_id=pad_id)
            content = text_content_mask(ids, tokenizer, pad_id)
            tokens = img_z.float()[0][img_valid[0]]
            if tokens.numel() == 0:
                continue
            pooled.append(tokens.mean(0).cpu())
            text_means.append(target_z.float()[0][content[0]].mean(0).cpu())
            ids_cpu = ids[0][content[0]].tolist()
            word_rows.append(set(int(x) for x in ids_cpu))
            mean = tokens.mean(0)
            image_means.append(mean.cpu())
            var = (tokens - mean).pow(2).sum(0)
            within_sum = var.cpu() if within_sum is None else within_sum + var.cpu()
            within_count += max(1, tokens.size(0) - 1)
    if len(pooled) < 8:
        raise SystemExit('train 行不足')

    stacked_means = torch.stack(image_means, 0)
    between = stacked_means.var(0, unbiased=False)
    within = within_sum / max(1, within_count)
    share = float(between.sum() / (between.sum() + within.sum()).clamp_min(1e-12))
    # 参与率：between 协方差的有效秩
    bm = stacked_means - stacked_means.mean(0)
    evals = torch.linalg.eigvalsh(bm.t() @ bm / max(1, bm.size(0)))
    evals = evals.clamp_min(0)
    participation = float(evals.sum().pow(2) / evals.pow(2).sum().clamp_min(1e-12))

    # —— 词表与标签 ——
    counts = Counter()
    for row in word_rows:
        counts.update(row)
    vocab = [w for w, c in counts.most_common() if c >= args.min_word_count][:args.top_words]
    vocab_index = {w: i for i, w in enumerate(vocab)}

    def word_vector(row):
        vec = torch.zeros(len(vocab))
        for w in row:
            if w in vocab_index:
                vec[vocab_index[w]] = 1.0
        return vec

    X = torch.stack(pooled, 0)
    Y = torch.stack(text_means, 0)
    W = torch.stack([word_vector(row) for row in word_rows], 0)
    x_mean, x_std = X.mean(0), X.std(0).clamp_min(1e-6)
    Xn = (X - x_mean) / x_std
    A, sx, ty, _r2 = fit_ridge(Xn.t(), Y.t(), args.ridge)
    Aw, swx, swy, _r2w = fit_ridge(Xn.t(), W.t(), args.ridge)

    # —— held-out：caption 匹配 + 词 presence ——
    eval_X, eval_Y, eval_W = [], [], []
    for i in range(args.samples):
        row = args.skip + i
        image = images[row].float().div(255.).unsqueeze(0).to(device)
        ids = text_ids[row].long().unsqueeze(0).to(device)
        with torch.no_grad():
            img_z, img_valid = source_of(image)
            target_z, _ = model.text_target(ids, pad_id=pad_id)
            content = text_content_mask(ids, tokenizer, pad_id)
            eval_X.append(pooled_source(img_z, img_valid).float().cpu())
            eval_Y.append(target_z.float()[0][content[0]].mean(0).cpu())
            eval_W.append(word_vector(set(int(x) for x in ids[0][content[0]].tolist())))
    eX, eY, eW = torch.stack(eval_X), torch.stack(eval_Y), torch.stack(eval_W)
    eXn = (eX - x_mean) / x_std

    def ranks(pred, target):
        pred = F.normalize(pred.float(), dim=-1)
        target = F.normalize(target.float(), dim=-1)
        sim = pred @ target.t()
        order = torch.argsort(sim, dim=1, descending=True)
        out = []
        for i in range(sim.size(0)):
            out.append(int((order[i] == i).nonzero()[0].item()) + 1)
        return out

    pred = (A @ (eXn - sx).t()).t() + ty
    real_ranks = ranks(pred, eY)
    # 源置换零模型：固定排列 10 次
    null_ranks, null_aucs, null_mrrs = [], [], []
    n = eX.size(0)
    gen = torch.Generator().manual_seed(args.seed)
    for _ in range(10):
        perm = torch.randperm(n, generator=gen)
        pred_n = (A @ (eXn[perm] - sx).t()).t() + ty
        nr = ranks(pred_n, eY)
        null_ranks.extend(nr)
        null_mrrs.append(sum(1.0 / r for r in nr) / len(nr))
        scores_n = (Aw @ (eXn[perm] - swx).t()).t() + swy
        aucs_n = []
        for k in range(len(vocab)):
            a = auc(scores_n[:, k].tolist(), eW[:, k].tolist())
            if a is not None:
                aucs_n.append(a)
        null_aucs.append(sum(aucs_n) / len(aucs_n) if aucs_n else 0.5)

    scores = (Aw @ (eXn - swx).t()).t() + swy
    aucs = []
    for k in range(len(vocab)):
        a = auc(scores[:, k].tolist(), eW[:, k].tolist())
        if a is not None:
            aucs.append(a)
    mean_auc = sum(aucs) / len(aucs) if aucs else None
    null_auc = sum(null_aucs) / len(null_aucs) if null_aucs else None
    real_top1 = sum(1 for r in real_ranks if r == 1) / len(real_ranks)
    null_top1 = sum(1 for r in null_ranks if r == 1) / len(null_ranks)
    real_mrr = sum(1.0 / r for r in real_ranks) / len(real_ranks)
    null_mrr = sum(1.0 / r for r in null_ranks) / len(null_ranks)

    payload = {
        'schema': 'source-specific-info/v1',
        'ckpt': str(args.ckpt),
        'ckpt_sha256': sha256_file(args.ckpt),
        'eval_pt': str(args.eval_pt),
        'eval_pt_sha256': sha256_file(args.eval_pt),
        'manifest': str(args.manifest),
        'manifest_sha256': sha256_file(args.manifest),
        'eval_meta': eval_meta,
        'protocol': {
            'train_samples': len(pooled), 'samples': n, 'skip': args.skip,
            'top_words': args.top_words, 'min_word_count': args.min_word_count,
            'ridge': args.ridge, 'seed': args.seed,
            'null': '10 fixed source permutations',
        },
        'variance': {
            'between_image_share': share,
            'between_participation_ratio': participation,
        },
        'caption_matching': {
            'top1': real_top1, 'null_top1': null_top1,
            'mrr': real_mrr, 'null_mrr': null_mrr,
            'mean_rank': sum(real_ranks) / len(real_ranks),
            'null_mean_rank': sum(null_ranks) / len(null_ranks),
            'null_mrr_min': min(null_mrrs), 'null_mrr_max': max(null_mrrs),
            'chance_top1': 1.0 / n,
        },
        'word_presence': {
            'vocab': vocab, 'n_words_scored': len(aucs),
            'mean_auc': mean_auc, 'null_mean_auc': null_auc,
            'null_auc_min': min(null_aucs) if null_aucs else None,
            'null_auc_max': max(null_aucs) if null_aucs else None,
        },
        'verdict': {
            'matching_ok': bool(real_mrr > null_mrr + 0.1),
            'word_ok': bool(mean_auc is not None and mean_auc > 0.55),
            'separable_info_detected': bool(
                (real_mrr > null_mrr + 0.1)
                or (mean_auc is not None and mean_auc > 0.55)),
        },
        'boundary': (
            '只读；ridge 是线性/闭式探针，失败只能说明"线性可分的 caption 特异信息未检出"，'
            '不等于源 Z 完全不含信息；成功则说明存在可分信号。'
            'caption 匹配的候选是同一评测集的 N 条 caption；词 presence 只在 top-K 高频词上评估。'
            '单 ckpt、有限 train 行；不证明因果、语义或可训练性。'),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'[ssi] between_share={share:.4f} participation={participation:.1f}')
    print(f'[ssi] top1={real_top1:.3f} (null {null_top1:.3f}) '
          f'mrr={real_mrr:.3f} (null {null_mrr:.3f}) '
          f'mean_rank={sum(real_ranks)/len(real_ranks):.1f}')
    print(f'[ssi] words={len(aucs)} mean_auc={mean_auc} null={null_auc} '
          f'verdict={payload["verdict"]["separable_info_detected"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
