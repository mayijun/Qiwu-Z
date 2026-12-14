#!/usr/bin/env python3
"""TSMR Gate 0⁗ 只读探针（math/dev.md §3.26.3）。

用法：
  python dev/probe_token_slot_readout.py CKPT --eval-pt EVAL.pt \
      --manifest M --train-samples 256 --samples 32 --top-words 32 \
      --top-k 4 --output gate0pppp.json [--skip 0]

只读：闭式 ridge 逐 token 词头与 token→文本 Z 映射，无梯度/optimizer/
checkpoint 写入。报告：

- 逐 token 词 presence AUC（max / top-3 聚合），与 10 次源置换零模型比较；
- 按词头分数 top-k 选 token 后，caption 匹配 top-1/MRR；
- 选中 token 的相对位置与有效 token 数。

通过（单窗）：词 AUC 均值 > 零模型最大值 + 0.02，且 top-1 ≥ 2/N。
两窗复现由实验记录判定。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob, text_content_mask  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.probe_source_specific_info import auc  # noqa: E402


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ranks(pred, target):
    pred = F.normalize(pred.float(), dim=-1)
    target = F.normalize(target.float(), dim=-1)
    sim = pred @ target.t()
    order = torch.argsort(sim, dim=1, descending=True)
    out = []
    for i in range(sim.size(0)):
        out.append(int((order[i] == i).nonzero()[0].item()) + 1)
    return out


def word_aucs(scores, labels):
    vals = []
    for k in range(scores.size(1)):
        a = auc(scores[:, k].tolist(), labels[:, k].tolist())
        if a is not None:
            vals.append(a)
    return sum(vals) / len(vals) if vals else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ckpt')
    parser.add_argument('--eval-pt', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--train-samples', type=int, required=True)
    parser.add_argument('--samples', type=int, required=True)
    parser.add_argument('--top-words', type=int, default=32)
    parser.add_argument('--min-word-count', type=int, default=10)
    parser.add_argument('--top-k', type=int, default=4)
    parser.add_argument('--ridge', type=float, default=1e-2)
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)

    if args.train_samples < 16 or args.samples < 2:
        parser.error('train-samples 至少 16，samples 至少 2')
    if args.top_k <= 0:
        parser.error('top-k 必须为正')
    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        raise SystemExit('该探针需要 CUDA；CPU 只用于语法检查')

    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tokenizer, model = build_model(blob, device)
    if tokenizer is None:
        raise SystemExit('checkpoint 没有可恢复的 tokenizer')
    del blob
    pad_id = int(tokenizer.pad_id)
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    images, text_ids, _captions, eval_meta = load_fixed_eval(args.eval_pt)
    if args.skip < 0 or args.skip + args.samples > int(images.size(0)):
        raise SystemExit('skip+samples 越界')

    def encode(image, ids):
        with torch.no_grad():
            img_z, img_valid = model.image_online(image)
            target_z, _ = model.text_target(ids, pad_id=pad_id)
            content = text_content_mask(ids, tokenizer, pad_id)
        tokens = img_z.float()[0][img_valid[0]]
        target = target_z.float()[0][content[0]].mean(0)
        words = set(int(x) for x in ids[0][content[0]].tolist())
        return tokens, target, words

    from data_prepare.hf_datasets import mixture_iterator
    stream = mixture_iterator(
        manifest['train'], tokenizer, pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=0, include_source=False, augment=False)
    train_tokens, train_targets, train_words = [], [], []
    for _ in range(args.train_samples):
        sample = next(stream)
        image = torch.as_tensor(sample[0]).float().unsqueeze(0).to(device)
        ids = torch.as_tensor(sample[1]).long().unsqueeze(0).to(device)
        tok, target, words = encode(image, ids)
        if tok.numel() == 0:
            continue
        train_tokens.append(tok)
        train_targets.append(target)
        train_words.append(words)
    if len(train_tokens) < 16:
        raise SystemExit('train 行不足')

    counts = Counter()
    for row in train_words:
        counts.update(row)
    vocab = [w for w, c in counts.most_common() if c >= args.min_word_count][:args.top_words]
    vocab_index = {w: i for i, w in enumerate(vocab)}
    if not vocab:
        raise SystemExit('词表为空，请降低 --min-word-count')

    def word_vector(row):
        vec = torch.zeros(len(vocab))
        for w in row:
            if w in vocab_index:
                vec[vocab_index[w]] = 1.0
        return vec

    X = torch.cat(train_tokens, dim=0).to(device)
    Yw = torch.cat([word_vector(r).repeat(t.size(0), 1)
                    for t, r in zip(train_tokens, train_words)], dim=0).to(device)
    Yz = torch.cat([target.repeat(t.size(0), 1)
                    for t, target in zip(train_tokens, train_targets)], dim=0).to(device)
    mu = X.mean(0)
    sd = X.std(0).clamp_min(1e-6)
    Xn = (X - mu) / sd
    gram = Xn.t() @ Xn + args.ridge * torch.eye(X.size(1), device=device)
    Ww = torch.linalg.solve(gram, Xn.t() @ Yw)
    Wz = torch.linalg.solve(gram, Xn.t() @ Yz)

    def eval_rows(rows):
        feats, targets, labels = [], [], []
        for row in rows:
            image = images[row].float().div(255.).unsqueeze(0).to(device)
            ids = text_ids[row].long().unsqueeze(0).to(device)
            tok, target, words = encode(image, ids)
            if tok.numel() == 0:
                continue
            feats.append(tok)
            targets.append(target)
            labels.append(word_vector(words))
        return feats, torch.stack(targets), torch.stack(labels)

    rows = list(range(args.skip, args.skip + args.samples))
    feats, e_y, e_w = eval_rows(rows)

    def metrics(order):
        scores = [(feats[i] - mu) / sd @ Ww for i in order]
        agg = torch.stack([s.max(0).values for s in scores])
        top3 = torch.stack([
            s.topk(min(3, s.size(0)), dim=0).values.mean(0) for s in scores])
        preds, positions = [], []
        for k, i in enumerate(order):
            row_scores = scores[k].max(1).values
            sel = row_scores.topk(min(args.top_k, row_scores.numel())).indices
            z = ((feats[i][sel] - mu) / sd @ Wz).mean(0)
            preds.append(z)
            positions.extend((sel.float() / max(1, scores[k].size(0) - 1)).tolist())
        preds = torch.stack(preds)
        r = ranks(preds, e_y)
        return {
            'auc_max': word_aucs(agg, e_w),
            'auc_top3': word_aucs(top3, e_w),
            'top1': sum(1 for x in r if x == 1) / len(r),
            'mrr': sum(1.0 / x for x in r) / len(r),
            'mean_rank': sum(r) / len(r),
            'mean_pos': sum(positions) / len(positions),
        }

    real = metrics(list(range(len(feats))))
    nulls = []
    gen = torch.Generator().manual_seed(args.seed)
    for _ in range(10):
        perm = torch.randperm(len(feats), generator=gen).tolist()
        nulls.append(metrics(perm))
    null_auc = max(x['auc_max'] for x in nulls)
    null_mrr = max(x['mrr'] for x in nulls)
    null_top1 = max(x['top1'] for x in nulls)
    chance = 1.0 / len(feats)
    word_ok = bool(real['auc_max'] is not None and real['auc_max'] > null_auc + 0.02)
    top1_ok = bool(real['top1'] >= 2 * chance)

    payload = {
        'schema': 'token-slot-readout/v1',
        'ckpt': str(args.ckpt),
        'ckpt_sha256': sha256_file(args.ckpt),
        'eval_pt': str(args.eval_pt),
        'eval_pt_sha256': sha256_file(args.eval_pt),
        'manifest': str(args.manifest),
        'manifest_sha256': sha256_file(args.manifest),
        'eval_meta': eval_meta,
        'protocol': {
            'train_samples': len(train_tokens), 'samples': len(feats),
            'skip': args.skip, 'top_words': len(vocab), 'top_k': args.top_k,
            'ridge': args.ridge, 'seed': args.seed,
            'null': '10 fixed row permutations of eval token sets',
        },
        'result': real,
        'null': {'auc_max': null_auc, 'mrr': null_mrr, 'top1': null_top1},
        'chance_top1': chance,
        'gate0_quadruple': {
            'word_ok': word_ok, 'top1_ok': top1_ok,
            'pass_single_window': bool(word_ok and top1_ok),
            'rules': {
                'word': 'mean token-word AUC > null max + 0.02',
                'top1': 'top-1 ≥ 2/N',
                'replication': '两窗都需通过，由实验记录判定',
            },
        },
        'boundary': (
            '只读闭式 ridge，无梯度/optimizer/checkpoint 写入；逐 token 词头用图像级词标签'
            '训练（同一行的 token 共享标签），max/top-k 聚合。失败只界定该线性逐 token 读出，'
            '不证明信息不存在。词 AUC 只覆盖 top-K 高频词；选中位置是相对索引，源 token 全是'
            '图像 patch，无 pad/特殊 token。单 ckpt、有限 train 行。'),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
    auc_text = 'nan' if real['auc_max'] is None else f"{real['auc_max']:.4f}"
    auc3_text = 'nan' if real['auc_top3'] is None else f"{real['auc_top3']:.4f}"
    print(f'[tsmr] auc_max={auc_text} (null max {null_auc:.4f}) '
          f'auc_top3={auc3_text}')
    print(f'[tsmr] top1={real["top1"]:.3f} (null max {null_top1:.3f}, '
          f'chance {chance:.3f}) mrr={real["mrr"]:.3f} pos={real["mean_pos"]:.3f}')
    print(f'[tsmr] pass={payload["gate0_quadruple"]["pass_single_window"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
