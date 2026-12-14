#!/usr/bin/env python3
"""冻结图像 token 上的 cloze 候选头拟合（只读模型，不训练编码器）。

问题：C312 探针显示 reader 与直接 token 读出都在 chance 附近。本脚本只训练一个
共享投影 P 与 token 级候选打分，检验“身份是否只是没有被当前文本 head 空间对齐”。

score_k = logsumexp_j ( (P s_j) · w_k ),  w_k 为冻结文本 head 的候选行。
P 在 train split 上拟合，val split 只评测；不写模型参数/优化器/ckpt。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model  # noqa: E402
from dev.common.cloze import (  # noqa: E402
    candidate_matrix,
    encode_caption,
    load_images,
    load_samples,
    split_by_row,
)
from dev.probe_cloze_readout import pil_to_tensor  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--samples", required=True)
    p.add_argument("--parquet", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--split-seed", type=int, default=312)
    p.add_argument("--train-limit", type=int, default=2000)
    p.add_argument("--val-limit", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--fit-batch", type=int, default=64)
    p.add_argument("--fit-steps", type=int, default=800)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=312)
    p.add_argument("--image-masked", action="store_true",
                   help="用训练同款 block mask 生成图像 token（否则 clean）")
    p.add_argument("--position-free", action="store_true",
                   help="固定 query/常数 query 任务：target 不在 caption 位置 token_position 上，"
                        "直接使用样本自带的 candidate_ids/target_id，不做 caption 位置对齐过滤")
    p.add_argument("--mask-ratio", type=float, default=0.5)
    return p.parse_args(argv)


def encode_split(model, tok, samples, images, image_size, model_dtype, device,
                 batch_size, text_len, pad_id, image_masked=False, mask_ratio=0.5,
                 seed=312, cfg=None):
    feats, golds, cands = [], [], []
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            imgs = torch.stack([
                pil_to_tensor(images[int(s["row"])], image_size) for s in batch
            ]).to(device=device, dtype=model_dtype)
            if image_masked:
                from training.losses import block_mask_patches, mask_patches
                torch.manual_seed(seed + start // batch_size)
                if bool(getattr(cfg, "block_mask", False)):
                    mask = block_mask_patches(
                        imgs.shape[0], int(cfg.n_patches), mask_ratio, device,
                        int(getattr(cfg, "block_mask_num", 4)))
                else:
                    mask = mask_patches(imgs.shape[0], int(cfg.n_patches),
                                        mask_ratio, device)
                src, _ = model.image_online(imgs, mask=mask)
            else:
                src, _ = model.image_online(imgs)
            feats.append(src.float().cpu())
            for s in batch:
                golds.append(int(s["target_id"]))
                cands.append([int(x) for x in s["candidate_ids"]])
    if not feats:
        raise SystemExit("empty split")
    return torch.cat(feats, 0), torch.tensor(golds), torch.tensor(cands)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg, tok, model = build_model(blob, device, strict=False, eval_mode=True)
    model_dtype = next(model.image_online.parameters()).dtype
    pad_id = int(tok.pad_id)
    text_len = int(cfg.text_len)
    image_size = int(cfg.image_size)

    all_samples = load_samples(args.samples)
    train, val = split_by_row(all_samples, args.val_frac, args.split_seed)
    # 只保留 tokenizer 位置对齐的样本（--position-free 时跳过；固定 query 任务的
    # target 在 query position 0，而不是 caption 的同一位置）。
    def usable(rows):
        if args.position_free:
            return list(rows)
        out = []
        for s in rows:
            ids = encode_caption(tok, s["caption"], text_len)
            pos = int(s["token_position"])
            if pos < len(ids) and int(ids[pos]) == int(s["target_id"]):
                out.append(s)
        return out
    train, val = usable(train), usable(val)
    train = train[:args.train_limit] if args.train_limit else train
    val = val[:args.val_limit] if args.val_limit else val
    rows = {int(s["row"]) for s in train + val}
    images = load_images(args.parquet, rows)
    missing = rows - set(images)
    if missing:
        raise SystemExit(f"parquet 缺失 {len(missing)} 张图")

    x_tr, g_tr, c_tr = encode_split(
        model, tok, train, images, image_size, model_dtype, device,
        args.batch_size, text_len, pad_id, args.image_masked, args.mask_ratio,
        args.seed, cfg)
    x_va, g_va, c_va = encode_split(
        model, tok, val, images, image_size, model_dtype, device,
        args.batch_size, text_len, pad_id, args.image_masked, args.mask_ratio,
        args.seed + 1, cfg)
    d = x_tr.shape[-1]
    head_w = model.text_decoder.head.weight.detach().float().cpu()
    w_tr = head_w[c_tr]  # [N,K,d]
    w_va = head_w[c_va]
    gold_idx_tr = (c_tr == g_tr.unsqueeze(1)).float().argmax(1)
    gold_idx_va = (c_va == g_va.unsqueeze(1)).float().argmax(1)

    x_tr_d, w_tr_d = x_tr.to(device), w_tr.to(device)
    x_va_d, w_va_d = x_va.to(device), w_va.to(device)
    g_tr_d, g_va_d = gold_idx_tr.to(device), gold_idx_va.to(device)
    eye = torch.eye(d, device=device)
    n = x_tr.shape[0]

    def fit_head(target_idx, seed=0):
        torch.manual_seed(args.seed + seed)
        proj = torch.nn.Linear(d, d, bias=False).to(device)
        torch.nn.init.eye_(proj.weight)
        opt = torch.optim.AdamW(proj.parameters(), lr=args.lr,
                                weight_decay=args.weight_decay)

        def logits(x, w):
            return torch.einsum("nsd,nkd->nsk", proj(x), w).logsumexp(dim=1)

        for step in range(args.fit_steps):
            idx = torch.randint(0, n, (min(args.fit_batch, n),), device=device)
            loss = F.cross_entropy(logits(x_tr_d[idx], w_tr_d[idx]),
                                   target_idx[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (step + 1) % 200 == 0:
                print(f"step {step + 1} loss {loss.item():.4f}", flush=True)
        with torch.no_grad():
            tr_acc = (logits(x_tr_d, w_tr_d).argmax(1) == g_tr_d).float().mean().item()
            va_acc = (logits(x_va_d, w_va_d).argmax(1) == g_va_d).float().mean().item()
        return proj, tr_acc, va_acc

    proj, tr_acc, va_acc = fit_head(g_tr_d, seed=0)
    # label-shuffled control：同一 token/候选，只把 train gold 打乱；val 用真 gold。
    perm = torch.randperm(n, device=device)
    _, ctrl_tr, ctrl_va = fit_head(g_tr_d[perm], seed=1)

    with torch.no_grad():
        tr_eye_acc = (torch.einsum("nsd,nkd->nsk", x_tr_d.float(), w_tr_d)
                      .logsumexp(1).argmax(1) == g_tr_d).float().mean().item()
        va_eye_acc = (torch.einsum("nsd,nkd->nsk", x_va_d.float(), w_va_d)
                      .logsumexp(1).argmax(1) == g_va_d).float().mean().item()

    summary = {
        "schema": "cloze-token-head/v1",
        "ckpt": args.ckpt,
        "ckpt_step": blob.get("step"),
        "n_train": int(x_tr.shape[0]),
        "n_val": int(x_va.shape[0]),
        "n_tokens": int(x_tr.shape[1]),
        "dim": int(d),
        "chance": 1.0 / max(2, c_tr.shape[1]),
        "fit": {"steps": args.fit_steps, "lr": args.lr, "weight_decay": args.weight_decay},
        "identity_projection": {"train_acc": tr_eye_acc, "val_acc": va_eye_acc},
        "learned_projection": {"train_acc": tr_acc, "val_acc": va_acc},
        "shuffled_gold_control": {"train_acc": ctrl_tr, "val_acc": ctrl_va},
        "proj_delta_norm": float((proj.weight - eye).norm().item()),
        "boundary": (
            "Frozen image tokens + small learned projection only; this tests whether "
            "a linear map into the text head row space can recover the gold word. "
            "It does not train the encoder, prove MI, or establish retrieval."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
