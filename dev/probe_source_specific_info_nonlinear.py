#!/usr/bin/env python3
"""源 Z 的非线性 / 注意力探针（只读，math/dev.md §3.26 前置验证）。

用法：
  python dev/probe_source_specific_info_nonlinear.py CKPT --eval-pt EVAL.pt \
      --manifest M --train-samples 256 --samples 32 --probe attention \
      --output probe.json [--skip 0]

在冻结的源 Z 上训练一个小探针（不改模型、不写 checkpoint）：

- mlp：pooled Z → 2 层 MLP → caption 文本 Z 均值；
- attention：Q 个可学 query 对源 token 做 masked attention → concat → caption 文本 Z；
- 两种探针共享一个词 presence 头（top-K 高频词 BCE）。

评估：caption 匹配 top-1/MRR/平均名次、词 presence AUC，均与 10 次源置换
零模型对比。探针训练使用 Adam，仅更新探针参数；模型参数全程 no_grad。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob, text_content_mask  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.probe_crossmodal_residual_gate import pooled_source  # noqa: E402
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


class MlpProbe(nn.Module):
    def __init__(self, dim, words):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.words = nn.Linear(dim, words)

    def forward(self, pooled, tokens, mask):
        feat = self.body(pooled)
        return feat, self.words(feat)


class AttentionProbe(nn.Module):
    def __init__(self, dim, words, queries=4):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(queries, dim) / dim ** 0.5)
        self.key = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(queries * dim, dim)
        self.words = nn.Linear(queries * dim, words)

    def forward(self, pooled, tokens, mask):
        keys = self.key(tokens)
        scores = torch.einsum('bld,qd->bql', keys, self.queries) / keys.size(-1) ** 0.5
        scores = scores.masked_fill(~mask.unsqueeze(1), float('-inf'))
        weights = torch.softmax(scores, dim=-1)
        pooled_q = torch.einsum('bql,bld->bqd', weights, tokens).flatten(1)
        feat = self.out(pooled_q)
        return feat, self.words(pooled_q)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ckpt')
    parser.add_argument('--eval-pt', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--train-samples', type=int, required=True)
    parser.add_argument('--samples', type=int, required=True)
    parser.add_argument('--probe', choices=('mlp', 'attention'), required=True)
    parser.add_argument('--queries', type=int, default=4)
    parser.add_argument('--top-words', type=int, default=32)
    parser.add_argument('--min-word-count', type=int, default=10)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)

    if args.train_samples < 16 or args.samples < 2:
        parser.error('train-samples 至少 16，samples 至少 2')
    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        raise SystemExit('该探针需要 CUDA；CPU 只用于语法检查')

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tokenizer, model = build_model(blob, device)
    if tokenizer is None:
        raise SystemExit('checkpoint 没有可恢复的 tokenizer')
    del blob
    pad_id, mask_id = int(tokenizer.pad_id), int(tokenizer.mask_id)
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    images, text_ids, _captions, eval_meta = load_fixed_eval(args.eval_pt)
    if args.skip < 0 or args.skip + args.samples > int(images.size(0)):
        raise SystemExit('skip+samples 越界')
    dim = int(cfg.dim)
    max_len = int(cfg.text_len)

    def encode(image, ids):
        with torch.no_grad():
            img_z, img_valid = model.image_online(image)
            target_z, _ = model.text_target(ids, pad_id=pad_id)
            content = text_content_mask(ids, tokenizer, pad_id)
        tokens = torch.zeros(max_len, dim)
        mask = torch.zeros(max_len, dtype=torch.bool)
        z = img_z.float()[0]
        v = img_valid[0]
        n = min(int(v.sum()), max_len)
        tokens[:n] = z[v][:n]
        mask[:n] = True
        pooled = tokens[mask].mean(0) if n else torch.zeros(dim)
        target = target_z.float()[0][content[0]].mean(0)
        return tokens, mask, pooled, target, set(int(x) for x in ids[0][content[0]].tolist())

    from data_prepare.hf_datasets import mixture_iterator
    stream = mixture_iterator(
        manifest['train'], tokenizer, pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=0, include_source=False, augment=False)
    train_tokens, train_mask, train_pooled, train_y, train_words = [], [], [], [], []
    for _ in range(args.train_samples):
        sample = next(stream)
        image = torch.as_tensor(sample[0]).float().unsqueeze(0).to(device)
        ids = torch.as_tensor(sample[1]).long().unsqueeze(0).to(device)
        tok, msk, pooled, target, words = encode(image, ids)
        train_tokens.append(tok)
        train_mask.append(msk)
        train_pooled.append(pooled)
        train_y.append(target)
        train_words.append(words)
    if len(train_pooled) < 16:
        raise SystemExit('train 行不足')

    counts = Counter()
    for row in train_words:
        counts.update(row)
    vocab = [w for w, c in counts.most_common() if c >= args.min_word_count][:args.top_words]
    vocab_index = {w: i for i, w in enumerate(vocab)}

    def word_vector(row):
        vec = torch.zeros(len(vocab))
        for w in row:
            if w in vocab_index:
                vec[vocab_index[w]] = 1.0
        return vec

    X_tok = torch.stack(train_tokens).to(device)
    X_msk = torch.stack(train_mask).to(device)
    X_pool = torch.stack(train_pooled).to(device)
    Y = torch.stack(train_y).to(device)
    W = torch.stack([word_vector(r) for r in train_words]).to(device)

    probe = (MlpProbe(dim, len(vocab)) if args.probe == 'mlp'
             else AttentionProbe(dim, len(vocab), args.queries)).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    n = X_pool.size(0)
    for step in range(args.steps):
        idx = torch.randint(0, n, (min(args.batch, n),), device=device)
        feat, word_logits = probe(X_pool[idx], X_tok[idx], X_msk[idx])
        loss = F.mse_loss(feat, Y[idx]) + 0.1 * F.binary_cross_entropy_with_logits(
            word_logits, W[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    eval_tok, eval_msk, eval_pool, eval_y, eval_w = [], [], [], [], []
    for i in range(args.samples):
        row = args.skip + i
        image = images[row].float().div(255.).unsqueeze(0).to(device)
        ids = text_ids[row].long().unsqueeze(0).to(device)
        tok, msk, pooled, target, words = encode(image, ids)
        eval_tok.append(tok)
        eval_msk.append(msk)
        eval_pool.append(pooled)
        eval_y.append(target)
        eval_w.append(word_vector(words))
    e_tok = torch.stack(eval_tok).to(device)
    e_msk = torch.stack(eval_msk).to(device)
    e_pool = torch.stack(eval_pool).to(device)
    e_y = torch.stack(eval_y).to(device)
    e_w = torch.stack(eval_w).to(device)

    with torch.no_grad():
        feat, word_logits = probe(e_pool, e_tok, e_msk)
        real_ranks = ranks(feat, e_y)
        real_aucs = []
        for k in range(len(vocab)):
            a = auc(word_logits[:, k].tolist(), e_w[:, k].tolist())
            if a is not None:
                real_aucs.append(a)
        real_mrr = sum(1.0 / r for r in real_ranks) / len(real_ranks)
        real_top1 = sum(1 for r in real_ranks if r == 1) / len(real_ranks)

        null_ranks, null_aucs, null_mrrs = [], [], []
        gen = torch.Generator().manual_seed(args.seed)
        for _ in range(10):
            perm = torch.randperm(e_pool.size(0), generator=gen)
            feat_n, logits_n = probe(e_pool[perm], e_tok[perm], e_msk[perm])
            nr = ranks(feat_n, e_y)
            null_ranks.extend(nr)
            null_mrrs.append(sum(1.0 / r for r in nr) / len(nr))
            aucs_n = []
            for k in range(len(vocab)):
                a = auc(logits_n[:, k].tolist(), e_w[:, k].tolist())
                if a is not None:
                    aucs_n.append(a)
            null_aucs.append(sum(aucs_n) / len(aucs_n) if aucs_n else 0.5)

    mean_auc = sum(real_aucs) / len(real_aucs) if real_aucs else None
    null_auc = sum(null_aucs) / len(null_aucs)
    payload = {
        'schema': 'source-info-nonlinear/v1',
        'ckpt': str(args.ckpt),
        'ckpt_sha256': sha256_file(args.ckpt),
        'eval_pt': str(args.eval_pt),
        'eval_pt_sha256': sha256_file(args.eval_pt),
        'manifest': str(args.manifest),
        'manifest_sha256': sha256_file(args.manifest),
        'protocol': {
            'train_samples': len(train_pooled), 'samples': len(eval_pool),
            'skip': args.skip, 'probe': args.probe,
            'queries': args.queries if args.probe == 'attention' else None,
            'steps': args.steps, 'batch': args.batch, 'lr': args.lr,
            'weight_decay': args.weight_decay,
            'vocab_size': len(vocab), 'seed': args.seed,
            'null': '10 fixed source permutations',
        },
        'matching': {
            'top1': real_top1, 'null_top1': sum(1 for r in null_ranks if r == 1) / len(null_ranks),
            'mrr': real_mrr, 'null_mrr': sum(null_mrrs) / len(null_mrrs),
            'null_mrr_min': min(null_mrrs), 'null_mrr_max': max(null_mrrs),
            'mean_rank': sum(real_ranks) / len(real_ranks),
            'null_mean_rank': sum(null_ranks) / len(null_ranks),
            'chance_top1': 1.0 / len(eval_pool),
        },
        'word_presence': {
            'mean_auc': mean_auc, 'null_mean_auc': null_auc,
            'null_auc_min': min(null_aucs), 'null_auc_max': max(null_aucs),
            'n_words_scored': len(real_aucs),
        },
        'verdict': {
            'matching_ok': bool(real_mrr > max(null_mrrs) + 0.05),
            'word_ok': bool(mean_auc is not None and mean_auc > max(null_aucs) + 0.02),
            'beats_linear': 'compare with C314 (mrr 0.184/0.177, auc 0.607/0.600)',
        },
        'boundary': (
            '探针只读：模型全程 no_grad，仅训练探针参数，不写 checkpoint。'
            '256 train 行、300 步；非线性容量有限，失败不等于信息不存在。'
            '词 AUC 只覆盖 top-K 高频词；候选集为同一窗口的 N 条 caption。'),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'[probe] {args.probe} rows={len(eval_pool)} '
          f'top1={real_top1:.3f} mrr={real_mrr:.3f} '
          f'(null max {max(null_mrrs):.3f})')
    print(f'[probe] auc={mean_auc} (null max {max(null_aucs):.3f}) '
          f'words={len(real_aucs)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
