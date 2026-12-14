#!/usr/bin/env python
"""Caption-bag 自监督预热源词读出投影 P（DEV §2.2.95，只读诊断产物）。

目标：在不使用任何外部标签、只用**图文配对里的 caption 文本**的前提下，把
`SourceWordReadout` 的 P 预训练到"图像 token 的 logsumexp 读出能命中 caption
里的词行"，从而给 C344 的加性 readout 一个非平凡初值（恒等 P 在 C328 G0.5 只有
2.1% 候选 top1，弱于 chance）。

协议：每个样本取 caption0 的内容 token 作为多正例，另采 `--negatives` 个随机词表行
作负例；`u_k = tau * logsumexp_j cos(P s_j, w_k) / tau`；损失
`logsumexp_all(u) - logsumexp_pos(u)`。图像编码器与文本 head 全部冻结，只训练 P。

按 dev/ 规则：分析对象全部由参数给出，没有默认 run/ckpt/数据路径；不写 checkpoint、
不改生产默认。产物是一个 `{"weight", "meta"}` 的 P 文件，供
`--source-word-readout-init` 使用。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve()
for _p in [_HERE.parent, *_HERE.parents]:
    if (_p / "model" / "__init__.py").exists():
        sys.path.insert(0, str(_p))
        break

from data_prepare.hf_datasets import image_transform  # noqa: E402
from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.cloze import load_images  # noqa: E402
from model.source_word_readout import SourceWordReadout  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--parquet", default=None)
    p.add_argument("--eval-pt", default=None,
                   help="替代 --parquet：dev/export_eval_set.py 产出的固定评测 blob（含 images/captions）")
    p.add_argument("--row-start", type=int, default=0,
                   help="--eval-pt 模式下的起始行（与预检 --skip 配合做 row 分离）")
    p.add_argument("--captions-jsonl", default=None,
                   help="每行一个 caption list；取第 --caption-index 个（--parquet 模式必需）")
    p.add_argument("--output", required=True)
    p.add_argument("--caption-index", type=int, default=0)
    p.add_argument("--max-rows", type=int, default=1024)
    p.add_argument("--val-rows", type=int, default=128)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--negatives", type=int, default=64)
    p.add_argument("--inbatch-negatives", action="store_true",
                   help="把同 batch 其他 caption 的正例词也加入负例（更难、更接近真实竞争词）")
    p.add_argument("--max-positives", type=int, default=12)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def special_ids(tokenizer, pad_id, mask_id):
    ids = set(getattr(getattr(tokenizer, "tok", None), "all_special_ids", []) or [])
    ids.add(int(pad_id))
    ids.add(int(mask_id))
    return ids


def encode_caption(tokenizer, caption, length, banned):
    ids = tokenizer.encode(caption, length)
    out = []
    for i in ids:
        i = int(i)
        if i in banned or i in out:
            continue
        out.append(i)
    return out


def bag_ce(cos: torch.Tensor, valid: torch.Tensor, n_pos: int,
           tau: float) -> tuple[torch.Tensor, torch.Tensor]:
    """`cos` [S,K]；前 `n_pos` 列为正例。返回 (multi-positive CE, 读出 u[K])。"""
    cos = cos.masked_fill(~valid.unsqueeze(-1), float("-inf"))
    u = float(tau) * torch.logsumexp(cos / float(tau), dim=0)
    pos_mask = torch.zeros(cos.size(1), dtype=torch.bool, device=cos.device)
    pos_mask[:n_pos] = True
    pos_u = u.masked_fill(~pos_mask, float("-inf"))
    return torch.logsumexp(u, 0) - torch.logsumexp(pos_u, 0), u


def sample_candidates(pos, vocab, rng, negatives, extra_negatives=()):
    banned = set(pos)
    neg = []
    for k in extra_negatives:
        if k not in banned and k not in neg:
            neg.append(k)
    while len(neg) < negatives:
        k = rng.randrange(vocab)
        if k not in banned and k not in neg:
            neg.append(k)
    return pos + neg, len(pos)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device)
    model.eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    head = model.text_decoder.head.weight.detach().float()
    vocab, dim = head.shape
    banned = special_ids(tok, tok.pad_id, tok.mask_id)

    if args.eval_pt:
        from dev.common.eval_set import load_fixed_eval
        images_t, _text_ids, caps_all, _meta = load_fixed_eval(args.eval_pt)
        n_total = int(images_t.size(0))
        rows = list(range(args.row_start,
                          min(n_total, args.row_start + args.max_rows)))
        captions = [str(caps_all[r]) if r < len(caps_all) else "" for r in rows]
        images = {r: images_t[r] for r in rows}
    else:
        if not args.parquet or not args.captions_jsonl:
            raise SystemExit("需要 --eval-pt，或 --parquet 与 --captions-jsonl 同时给出")
        raw_caps = [json.loads(line) for line in open(args.captions_jsonl, encoding="utf-8")]
        n = min(args.max_rows, len(raw_caps))
        rows = list(range(n))
        captions = []
        for r in rows:
            c = raw_caps[r]
            captions.append(str(c[args.caption_index] if isinstance(c, list) else c))
        images = load_images(args.parquet, set(rows))
        missing = [r for r in rows if r not in images]
        if missing:
            raise SystemExit(f"parquet 缺 {len(missing)} 张图（示例 {missing[:3]}）")
    n = len(rows)

    rng = random.Random(args.seed)
    perm = rows[:]
    rng.shuffle(perm)
    val_rows = perm[: args.val_rows]
    train_rows = perm[args.val_rows:]
    index = {r: i for i, r in enumerate(rows)}
    image_size = int(cfg.image_size)

    def to_tensor(img):
        if torch.is_tensor(img):
            x = img.float()
            if float(x.max()) > 1.5:
                x = x.div(255.0)
            if int(x.shape[-1]) != image_size:
                x = torch.nn.functional.interpolate(
                    x.unsqueeze(0), size=(image_size, image_size),
                    mode="bilinear", align_corners=False)[0]
            return x
        return image_transform(img, image_size, train=False)

    def encode_batch(batch_rows):
        imgs = torch.stack([to_tensor(images[r]) for r in batch_rows])
        with torch.no_grad():
            src, valid = model.image_online(imgs.to(device))
        return src.float(), valid

    proj = SourceWordReadout(dim).to(device)
    opt = torch.optim.AdamW(proj.parameters(), lr=args.lr)

    def step_loss(batch_rows):
        src, valid = encode_batch(batch_rows)
        xp = F.normalize(proj(src).float(), dim=-1, eps=1e-6)  # [B,S,d]
        losses, hits, counts = [], [], []
        batch_pos = [encode_caption(tok, captions[index[r]], int(cfg.text_len), banned)[
            : args.max_positives] for r in batch_rows]
        for bi, r in enumerate(batch_rows):
            pos = batch_pos[bi]
            if not pos:
                continue
            extra = []
            if args.inbatch_negatives:
                for bj, other in enumerate(batch_pos):
                    if bj != bi:
                        extra.extend(other)
            cand, n_pos = sample_candidates(pos, vocab, rng, args.negatives,
                                            extra_negatives=extra)
            rows_w = F.normalize(head[cand].to(device), dim=-1, eps=1e-6)  # [K,d]
            cos = torch.einsum("sd,kd->sk", xp[bi], rows_w)  # [S,K]
            loss, u = bag_ce(cos, valid[bi], n_pos, args.tau)
            losses.append(loss)
            hits.append(int(u.argmax() < n_pos))
            counts.append(1)
        if not losses:
            return None, 0, 0
        return torch.stack(losses).mean(), sum(hits), len(counts)

    def evaluate(val):
        proj.eval()
        hit = tot = 0
        with torch.no_grad():
            for start in range(0, len(val), args.batch_size):
                batch = val[start:start + args.batch_size]
                _, h, c = step_loss(batch)
                hit += h
                tot += c
        return hit / max(tot, 1)

    for epoch in range(args.epochs):
        proj.train()
        rng.shuffle(train_rows)
        run_loss = 0.0
        steps = 0
        for start in range(0, len(train_rows), args.batch_size):
            batch = train_rows[start:start + args.batch_size]
            loss, _, count = step_loss(batch)
            if loss is None:
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += float(loss.detach())
            steps += 1
        val_top1 = evaluate(val_rows) if val_rows else float("nan")
        print(json.dumps({"epoch": epoch, "train_loss": round(run_loss / max(steps, 1), 4),
                          "val_top1": round(val_top1, 4), "chance": 1.0 / (1 + args.negatives)}),
              flush=True)

    out = {
        "weight": proj.proj.weight.detach().cpu(),
        "meta": {
            "schema": "source-word-readout-fit/v1",
            "ckpt": str(args.ckpt),
            "captions": str(args.captions_jsonl),
            "caption_index": args.caption_index,
            "rows": n,
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "negatives": args.negatives,
            "tau": args.tau,
            "epochs": args.epochs,
            "val_top1": evaluate(val_rows) if val_rows else None,
            "boundary": ("caption-bag self-supervision only; P is fitted on paired "
                         "captions, no external labels; not a semantic alignment or "
                         "open-vocabulary certificate."),
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output)
    print(json.dumps(out["meta"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
