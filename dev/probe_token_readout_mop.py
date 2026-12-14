#!/usr/bin/env python3
"""MoP vs 单共享 P 的 token 读出对照（只读，DEV §2.2.91）。

数据要求每行含 row/caption/token_position/target_id/target_str/candidate_ids/
candidate_strs/group（C335/C336 固定组词表）。流程：
1. 冻结 p0h 图像 token 缓存；
2. 单共享 P：混合候选 CE；
3. MoP：每组 P_g 在该组自己的完整词表上拟合，混合候选上按候选组选择 P_g；
4. val/test 对照，报 train fit 与 top1。
不训练 encoder、不写 optimizer/M̄/ckpt、不改默认。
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
from dev.probe_cloze_readout import pil_to_tensor  # noqa: E402
from model.token_cloze import ProjectionBank, TokenClozeHead, token_cloze_loss  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--samples-jsonl", required=True)
    p.add_argument("--parquet", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--val-per-class", type=int, default=8)
    p.add_argument("--test-per-class", type=int, default=8)
    p.add_argument("--fit-epochs", type=int, default=200)
    p.add_argument("--fit-lr", type=float, default=1e-2)
    p.add_argument("--fit-batch", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args(argv)


def build_items(args, cfg, tok, samples):
    word_group, word_id = {}, {}
    for s in samples:
        word_group[s["target_str"]] = s["group"]
        word_id[s["target_str"]] = int(s["target_id"])
    groups = sorted({s["group"] for s in samples})
    gidx = {g: i for i, g in enumerate(groups)}
    group_words = {g: sorted(w for w, gg in word_group.items() if gg == g) for g in groups}
    group_ids = {g: [word_id[w] for w in ws] for g, ws in group_words.items()}
    items, skipped = [], 0
    for s in samples:
        ids = encode_caption(tok, s["caption"], int(cfg.text_len))
        pos, gold = int(s["token_position"]), int(s["target_id"])
        cands = [int(c) for c in s["candidate_ids"]]
        cstrs = list(s["candidate_strs"])
        if pos >= len(ids) or int(ids[pos]) != gold or gold not in cands:
            skipped += 1
            continue
        cgroups = [gidx[word_group.get(cs, s["group"])] for cs in cstrs]
        items.append({"row": int(s["row"]), "gold": gold, "cands": cands,
                      "cgroups": cgroups, "gold_idx": cands.index(gold),
                      "group": s["group"], "gid": gidx[s["group"]]})
    return items, groups, gidx, group_ids, skipped


def split_items(items, val_per_class, test_per_class, seed):
    by_class = {}
    for it in items:
        by_class.setdefault(it["gold"], []).append(it)
    rng = random.Random(seed)
    tr, va, te = [], [], []
    for rows in by_class.values():
        rng.shuffle(rows)
        te.extend(rows[:test_per_class])
        va.extend(rows[test_per_class:test_per_class + val_per_class])
        tr.extend(rows[test_per_class + val_per_class:])
    return tr, va, te


def cache_tokens(model, items, images, image_size, device, model_dtype, batch_size):
    toks, vals = [], []
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            imgs = torch.stack([pil_to_tensor(images[it["row"]], image_size)
                                for it in batch]).to(device=device, dtype=model_dtype)
            src, valid = model.image_online(imgs)
            toks.append(src.float().cpu())
            vals.append(valid.cpu())
    return torch.cat(toks, 0), torch.cat(vals, 0)


def top1(logits, items, idxs):
    """logits 的行顺序与 idxs 一致；idxs 是 items 的全局下标。"""
    pred = logits.argmax(-1)
    gold = torch.tensor([items[i]["gold_idx"] for i in idxs], device=logits.device)
    return float(pred.eq(gold).float().mean().item())


def eval_single(head, tokens, valids, items, idxs, head_weight, device):
    src = tokens[idxs].float().to(device)
    valid = valids[idxs].to(device)
    rows = head_weight[torch.tensor([items[i]["cands"] for i in idxs],
                                    dtype=torch.long, device=device)].float()
    with torch.no_grad():
        logits = head(src, valid, rows)
    return logits, top1(logits, items, idxs)


def eval_mop(bank, tokens, valids, items, idxs, head_weight, device):
    src = tokens[idxs].float().to(device)
    valid = valids[idxs].to(device)
    rows = head_weight[torch.tensor([items[i]["cands"] for i in idxs],
                                    dtype=torch.long, device=device)].float()
    cg = torch.tensor([items[i]["cgroups"] for i in idxs], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = bank(src, valid, rows, cg)
    return logits, top1(logits, items, idxs)


def main(argv=None):
    args = parse_args(argv)
    if args.smoke:
        args.val_per_class = min(args.val_per_class, 2)
        args.test_per_class = min(args.test_per_class, 2)
        args.fit_epochs = min(args.fit_epochs, 5)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device)
    model.eval()
    model_dtype = next(model.parameters()).dtype
    head_weight = model.text_decoder.head.weight.detach()
    dim = head_weight.shape[1]
    samples = load_samples(args.samples_jsonl)
    items, groups, gidx, group_ids, skipped = build_items(args, cfg, tok, samples)
    images = load_images(args.parquet, {it["row"] for it in items})
    items = [it for it in items if it["row"] in images]
    tr, va, te = split_items(items, args.val_per_class, args.test_per_class, args.seed)
    if not tr or not va or not te:
        raise SystemExit("empty split")
    tokens, valids = cache_tokens(model, items, images, int(cfg.image_size),
                                  device, model_dtype, args.batch_size)
    tr_idx = [items.index(it) for it in tr]
    va_idx = [items.index(it) for it in va]
    te_idx = [items.index(it) for it in te]

    def fit_single():
        head = TokenClozeHead(dim).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=args.fit_lr)
        best = {"val": -1.0, "state": None}
        for epoch in range(args.fit_epochs):
            head.train()
            order = list(tr_idx)
            random.Random(args.seed + epoch).shuffle(order)
            for b in range(0, len(order), args.fit_batch):
                sel = order[b:b + args.fit_batch]
                src = tokens[sel].float().to(device)
                valid = valids[sel].to(device)
                rows = head_weight[torch.tensor([items[i]["cands"] for i in sel],
                                                dtype=torch.long, device=device)].float()
                gold = torch.tensor([items[i]["gold_idx"] for i in sel], device=device)
                loss = token_cloze_loss(head, src, valid, rows, gold)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            _, acc = eval_single(head, tokens, valids, items, va_idx, head_weight, device)
            if acc > best["val"]:
                best = {"val": acc, "state": {k: v.detach().clone() for k, v in
                                              head.state_dict().items()}}
        head.load_state_dict(best["state"])
        return head, best["val"]

    def fit_mop():
        bank = ProjectionBank(dim, len(groups)).to(device)
        opt = torch.optim.AdamW(bank.parameters(), lr=args.fit_lr)
        best = {"val": -1.0, "state": None}
        for epoch in range(args.fit_epochs):
            bank.train()
            for g, gname in enumerate(groups):
                rows = [i for i in tr_idx if items[i]["gid"] == g]
                if not rows:
                    continue
                gids = group_ids[gname]
                gig = [gids.index(items[i]["gold"]) for i in rows]
                order = list(range(len(rows)))
                random.Random(args.seed + epoch + g).shuffle(order)
                for b in range(0, len(order), args.fit_batch):
                    sel = [rows[j] for j in order[b:b + args.fit_batch]]
                    src = tokens[sel].float().to(device)
                    valid = valids[sel].to(device)
                    cr = head_weight[torch.tensor([gids] * len(sel), dtype=torch.long,
                                                  device=device)].float()
                    cg = torch.full((len(sel), len(gids)), g, dtype=torch.long, device=device)
                    gold = torch.tensor([gig[j] for j in order[b:b + args.fit_batch]],
                                        device=device)
                    loss = token_cloze_loss(bank, src, valid, cr, gold, cand_groups=cg)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            _, acc = eval_mop(bank, tokens, valids, items, va_idx, head_weight, device)
            if acc > best["val"]:
                best = {"val": acc, "state": {k: v.detach().clone() for k, v in
                                              bank.state_dict().items()}}
        bank.load_state_dict(best["state"])
        return bank, best["val"]

    head, s_val = fit_single()
    bank, m_val = fit_mop()
    _, s_te = eval_single(head, tokens, valids, items, te_idx, head_weight, device)
    _, m_te = eval_mop(bank, tokens, valids, items, te_idx, head_weight, device)
    _, s_tr = eval_single(head, tokens, valids, items, tr_idx, head_weight, device)
    _, m_tr = eval_mop(bank, tokens, valids, items, tr_idx, head_weight, device)
    out = {
        "schema": "token-readout-mop/v1",
        "ckpt": args.ckpt, "n": {"train": len(tr), "val": len(va), "test": len(te)},
        "skipped": skipped, "groups": groups,
        "single": {"train": s_tr, "val": s_val, "test": s_te},
        "mop": {"train": m_tr, "val": m_val, "test": m_te},
        "mop_minus_single_test": m_te - s_te,
        "chance": 1.0 / max(2, len(items[0]["cands"]) if items else 16),
        "boundary": ("Read-only frozen-token P/P_g fits; candidate-restricted top1. "
                     "Not instance retrieval, MI, semantic grounding or decoder use."),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
