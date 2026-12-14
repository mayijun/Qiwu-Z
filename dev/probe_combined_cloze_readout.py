#!/usr/bin/env python3
"""只读组合读出：reader 的 source 位移 r-q + token-level 投影头。

对每个 sample 缓存 q/r/img_tokens，在 train split 上分别拟合：
- reader 候选头：linear head on r-q（train-only 中心化，val 选 epoch）；
- token 候选头：P + 冻结文本 head 候选行 + masked logsumexp。
在 test split 上比较 reader、token、以及标准化后的组合 u_r + λ u_t（λ=1 固定）。

只读：不训练编码器、不写 optimizer/M̄/ckpt；不改默认。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.cloze import encode_caption, load_images, load_samples  # noqa: E402
from dev.eval_cloze_reader_probe import CandidateScorer, split_of  # noqa: E402
from dev.probe_cloze_readout import pil_to_tensor  # noqa: E402
from model.token_cloze import TokenClozeHead  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--samples-jsonl", required=True)
    p.add_argument("--parquet", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--head-epochs", type=int, default=200)
    p.add_argument("--head-lr", type=float, default=1e-2)
    p.add_argument("--head-batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args(argv)


def build_items(args, cfg, tok):
    samples = load_samples(args.samples_jsonl, args.limit, args.seed)
    wanted = {int(s["row"]) for s in samples}
    images = load_images(args.parquet, wanted)
    pad_id = int(tok.pad_id)
    items, skipped = [], 0
    for s in samples:
        row = int(s["row"])
        ids = encode_caption(tok, s["caption"], int(cfg.text_len))
        pos = int(s["token_position"])
        gold = int(s["target_id"])
        cands = [int(c) for c in s["candidate_ids"]]
        if row not in images or pos >= len(ids) or int(ids[pos]) != gold or gold not in cands:
            skipped += 1
            continue
        items.append({"row": row, "ids": ids, "pos": pos, "gold": gold,
                      "cands": cands, "split": split_of(row),
                      "gold_idx": cands.index(gold)})
    return items, images, skipped, pad_id


def cache_features(args, cfg, model, items, images, device, pad_id, mask_id):
    d = model.text_decoder.head.weight.shape[1]
    rq, toks, vals = [], [], []
    with torch.no_grad():
        for start in range(0, len(items), args.batch_size):
            batch = items[start:start + args.batch_size]
            imgs = torch.stack([pil_to_tensor(images[it["row"]], int(cfg.image_size))
                                for it in batch]).to(device)
            ids = torch.tensor([it["ids"] for it in batch], dtype=torch.long, device=device)
            valid = ids != pad_id
            qids = ids.clone()
            ar = torch.arange(len(batch), device=device)
            pos = torch.tensor([it["pos"] for it in batch], device=device)
            qids[ar, pos] = mask_id
            img_z, img_valid = model.image_online(imgs)
            q_z, q_valid = model.text_online(qids, pad_id=pad_id, valid=valid)
            r = model.txt_from_img(q_z, img_z, q_valid=q_valid, source_valid=img_valid)
            rq.append((r[ar, pos] - q_z[ar, pos]).float().cpu())
            toks.append(img_z.half().cpu())
            vals.append(img_valid.cpu())
    return torch.cat(rq, 0), torch.cat(toks, 0), torch.cat(vals, 0)


def fit_reader(rq, items, train_idx, val_idx, device, args):
    vocab = sorted({c for it in items for c in it["cands"]})
    vindex = {c: i for i, c in enumerate(vocab)}
    x = rq.to(device)
    mu = x[train_idx].mean(0, keepdim=True)
    xn = F.normalize(x - mu, dim=-1)
    gold = torch.tensor([items[i]["gold_idx"] for i in range(len(items))], device=device)
    cand = torch.tensor([[vindex[c] for c in it["cands"]] for it in items],
                        dtype=torch.long, device=device)
    head = CandidateScorer(len(vocab), x.shape[1], 0).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.head_lr, weight_decay=1e-4)
    best = {"val": -1.0, "state": None}
    tr = torch.tensor(train_idx, device=device)
    va = torch.tensor(val_idx, device=device)
    for epoch in range(args.head_epochs):
        head.train()
        perm = tr[torch.randperm(len(tr), device=device)]
        for b in range(0, len(perm), args.head_batch):
            idx = perm[b:b + args.head_batch]
            sel = head(xn[idx]).gather(1, cand[idx])
            loss = F.cross_entropy(sel, gold[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            sel = head(xn[va]).gather(1, cand[va])
            acc = (sel.argmax(-1) == gold[va]).float().mean().item()
        if acc > best["val"]:
            best = {"val": acc, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in head.state_dict().items()}}
    if best["state"] is not None:
        head.load_state_dict(best["state"])
    head.eval()
    with torch.no_grad():
        logits = head(xn)
        r_logits = logits.gather(1, cand)
    return head, mu, vindex, best, r_logits, gold, cand


def fit_token(tokens, valids, items, train_idx, val_idx, head_weight, device, args):
    head = TokenClozeHead(head_weight.shape[1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.head_lr)
    best = {"val": -1.0, "epoch": -1, "state": None}
    tr = list(train_idx)
    va = list(val_idx)
    for epoch in range(args.head_epochs):
        head.train()
        random.Random(args.seed + epoch).shuffle(tr)
        for b in range(0, len(tr), args.head_batch):
            sel = tr[b:b + args.head_batch]
            src = tokens[sel].float().to(device)
            val = valids[sel].to(device)
            rows = head_weight[torch.tensor([items[i]["cands"] for i in sel],
                                            dtype=torch.long, device=device)].float()
            gold = torch.tensor([items[i]["gold_idx"] for i in sel], device=device)
            scores = torch.einsum("bsd,bkd->bsk", head.proj(src), rows)
            scores = scores.masked_fill(~val.unsqueeze(-1), float("-inf"))
            logits = torch.logsumexp(scores, dim=1)
            loss = F.cross_entropy(logits, gold)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            src = tokens[va].float().to(device)
            val = valids[va].to(device)
            rows = head_weight[torch.tensor([items[i]["cands"] for i in va],
                                            dtype=torch.long, device=device)].float()
            gold = torch.tensor([items[i]["gold_idx"] for i in va], device=device)
            scores = torch.einsum("bsd,bkd->bsk", head.proj(src), rows)
            scores = scores.masked_fill(~val.unsqueeze(-1), float("-inf"))
            acc = torch.logsumexp(scores, dim=1).argmax(-1).eq(gold).float().mean().item()
        if acc > best["val"]:
            best = {"val": acc, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in head.state_dict().items()}}
    if best["state"] is not None:
        head.load_state_dict(best["state"])
    head.eval()
    with torch.no_grad():
        src = tokens.float().to(device)
        val = valids.to(device)
        rows = head_weight[torch.tensor([[c for c in it["cands"]] for it in items],
                                        dtype=torch.long, device=device)].float()
        scores = torch.einsum("bsd,bkd->bsk", head.proj(src), rows)
        scores = scores.masked_fill(~val.unsqueeze(-1), float("-inf"))
        t_logits = torch.logsumexp(scores, dim=1)
    return head, best, t_logits


def top1(logits, gold_idx, idxs):
    pred = logits[idxs].argmax(-1)
    gold = gold_idx[idxs]
    return float(pred.eq(gold).float().mean().item())


def main(argv=None):
    args = parse_args(argv)
    if args.smoke:
        args.limit = min(args.limit or 200, 200)
        args.head_epochs = min(args.head_epochs, 5)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device)
    model.eval()
    pad_id, mask_id = int(tok.pad_id), int(tok.mask_id)
    items, images, skipped, pad_id = build_items(args, cfg, tok)
    train_idx = [i for i, it in enumerate(items) if it["split"] == "train"]
    val_idx = [i for i, it in enumerate(items) if it["split"] == "val"]
    test_idx = [i for i, it in enumerate(items) if it["split"] == "test"]
    if not train_idx or not val_idx or not test_idx:
        raise SystemExit(f"empty split {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")
    rq, tokens, valids = cache_features(args, cfg, model, items, images, device,
                                        pad_id, mask_id)
    head_weight = model.text_decoder.head.weight.detach()
    _, mu, _, rbest, r_logits, gold_idx, _ = fit_reader(
        rq, items, train_idx, val_idx, device, args)
    _, tbest, t_logits = fit_token(tokens, valids, items, train_idx, val_idx,
                                   head_weight, device, args)
    # 逐样本标准化后组合；λ=1 固定，另报 0.5/2 只作诊断。
    def zscore(x):
        return (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)
    rz, tz = zscore(r_logits.float()), zscore(t_logits.float())
    combined = rz + tz
    out = {
        "reader": {m: top1(r_logits, gold_idx, idxs) for m, idxs in
                   (("train", train_idx), ("val", val_idx), ("test", test_idx))},
        "token": {m: top1(t_logits, gold_idx, idxs) for m, idxs in
                  (("train", train_idx), ("val", val_idx), ("test", test_idx))},
        "combined_l1": {m: top1(combined, gold_idx, idxs) for m, idxs in
                        (("train", train_idx), ("val", val_idx), ("test", test_idx))},
        "combined_l05": {m: top1(rz + 0.5 * tz, gold_idx, idxs) for m, idxs in
                         (("train", train_idx), ("val", val_idx), ("test", test_idx))},
        "combined_l2": {m: top1(rz + 2.0 * tz, gold_idx, idxs) for m, idxs in
                        (("train", train_idx), ("val", val_idx), ("test", test_idx))},
        "raw_sum": {m: top1(r_logits + t_logits, gold_idx, idxs) for m, idxs in
                    (("train", train_idx), ("val", val_idx), ("test", test_idx))},
        "reader_fit_val": rbest["val"], "reader_fit_epoch": rbest.get("epoch"),
        "token_fit_val": tbest["val"], "token_fit_epoch": tbest.get("epoch"),
        "n": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "skipped": skipped,
        "chance": 1.0 / max(2, len(items[0]["cands"]) if items else 16),
        "boundary": (
            "Read-only combined readout on frozen p0h. Reader head fit on r-q, "
            "token head fit on frozen image tokens; test top1 is candidate-restricted. "
            "Not a training result, not instance retrieval, MI or semantic grounding."
        ),
    }
    # 组合-reader 的 test 配对 bootstrap。
    rng = random.Random(args.seed)
    r_hit = (r_logits[test_idx].argmax(-1) == gold_idx[test_idx]).float()
    c_hit = (combined[test_idx].argmax(-1) == gold_idx[test_idx]).float()
    diffs = []
    for _ in range(args.bootstrap):
        pick = [rng.randrange(len(test_idx)) for _ in range(len(test_idx))]
        diffs.append(float((c_hit[pick] - r_hit[pick]).sum()))
    diffs.sort()
    out["combined_minus_reader_test"] = float(c_hit.mean() - r_hit.mean())
    out["combined_minus_reader_bootstrap95"] = [diffs[int(0.025 * len(diffs))],
                                                diffs[int(0.975 * len(diffs))]]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
