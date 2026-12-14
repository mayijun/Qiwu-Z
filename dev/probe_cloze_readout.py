#!/usr/bin/env python3
"""判别性 cloze 的只读读出探针。

在固定 checkpoint 上，对挖掘出的 (image, visible-context, gold, candidates)
样本直接测量受限候选准确率：own image vs zero source vs within-batch shuffled
source；query 支持 visible-context（只 mask 目标位）与 all-mask（p0h 训练口径）。

只读：不训练、不写 optimizer/EMA/queue/M̄、不写 checkpoint。它测量的是当前
reader/decoder 在 cloze 任务上的起点，不是 cloze 损失训练后的效果。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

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
from training.losses import mask_patches, text_reconstruction_loss  # noqa: E402


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pil_to_tensor(pil, size: int) -> torch.Tensor:
    im = pil.resize((size, size))
    arr = torch.from_numpy(np.asarray(im, dtype="float32") / 255.0)
    return arr.permute(2, 0, 1)


def bootstrap_ci(values: list[float], seed: int, n_boot: int = 2000):
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    boots = []
    for _ in range(n_boot):
        boots.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    boots.sort()
    return [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--samples", required=True)
    p.add_argument("--parquet", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--split-seed", type=int, default=312)
    p.add_argument("--limit", type=int, default=512,
                   help="最多评测多少个 val 样本（0=全部）")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--image-modes", default="clean,masked")
    p.add_argument("--query-modes", default="visible,allmask")
    p.add_argument("--readouts", default="reader",
                   help="reader 或 token_max/token_softmax/token_cos_max/token_cos_softmax")
    p.add_argument("--mask-ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=312)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--save-records", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg, tok, model = build_model(blob, device, strict=False, eval_mode=True)
    pad_id = int(tok.pad_id)
    mask_id = int(tok.mask_id)
    model_dtype = next(model.image_online.parameters()).dtype
    text_len = int(cfg.text_len)
    image_size = int(cfg.image_size)

    all_samples = load_samples(args.samples)
    train_split, val_full = split_by_row(all_samples, args.val_frac, args.split_seed)
    val = val_full[: args.limit] if args.limit else list(val_full)
    if not val:
        raise SystemExit("val split 为空")

    # 只在 tokenizer 位置确实对齐的样本上评测，避免悄悄换目标。
    usable = []
    for s in val:
        ids = encode_caption(tok, s["caption"], text_len)
        pos = int(s["token_position"])
        if pos >= len(ids) or int(ids[pos]) != int(s["target_id"]):
            continue
        usable.append(s)
    val = usable
    if not val:
        raise SystemExit("没有 tokenizer 位置对齐的样本")
    rows = {int(s["row"]) for s in val}
    images = load_images(args.parquet, rows)
    missing = rows - set(images)
    if missing:
        raise SystemExit(f"parquet 缺失 {len(missing)} 张图")

    gold_all, cand_all = candidate_matrix(val, k=len(val[0]["candidate_ids"]))

    image_modes = [x for x in args.image_modes.split(",") if x]
    query_modes = [x for x in args.query_modes.split(",") if x]
    readouts = [x for x in args.readouts.split(",") if x]
    head = model.text_decoder.head
    head_w = head.weight.detach().float()
    head_b = head.bias.detach().float() if head.bias is not None else None
    results = []
    records = []
    correct_store = {}
    ce_store = {}

    def run_batch(batch_idx, batch, image_mode, query_mode, source_mode, readout):
        imgs = torch.stack([
            pil_to_tensor(images[int(s["row"])], image_size) for s in batch
        ]).to(device=device, dtype=model_dtype)
        ids = torch.tensor(
            [encode_caption(tok, s["caption"], text_len) for s in batch],
            dtype=torch.long, device=device)
        valid = ids != pad_id
        positions = torch.tensor(
            [int(s["token_position"]) for s in batch], dtype=torch.long, device=device)
        target = torch.zeros_like(ids, dtype=torch.bool)
        target.scatter_(1, positions.unsqueeze(1), True)
        start = batch_idx * args.batch_size
        gold = gold_all[start:start + len(batch)].to(device)
        cands = cand_all[start:start + len(batch)].to(device)

        if image_mode == "clean":
            src, src_valid = model.image_online(imgs)
        elif image_mode == "masked":
            torch.manual_seed(args.seed + batch_idx)
            if bool(getattr(cfg, "block_mask", False)):
                from training.losses import block_mask_patches  # noqa: E402
                mask = block_mask_patches(
                    imgs.shape[0], int(cfg.n_patches), args.mask_ratio, device,
                    int(getattr(cfg, "block_mask_num", 4)))
            else:
                mask = mask_patches(
                    imgs.shape[0], int(cfg.n_patches), args.mask_ratio, device)
            src, src_valid = model.image_online(imgs, mask=mask)
        else:
            raise SystemExit(f"未知 image mode {image_mode}")

        if source_mode == "own":
            use_src, use_valid = src, src_valid
        elif source_mode == "zero":
            use_src, use_valid = torch.zeros_like(src), src_valid
        elif source_mode == "shuffled":
            if len(batch) < 2:
                return None
            use_src, use_valid = src.roll(-1, 0), src_valid.roll(-1, 0)
        else:
            raise SystemExit(f"未知 source mode {source_mode}")

        if readout.startswith("token"):
            # 绕开 reader：直接用图像 token 与文本 head 行做候选打分。
            w = head_w[cands]  # [B,K,d]
            b = head_b[cands].unsqueeze(1) if head_b is not None else 0.0
            if "cos" in readout:
                s_n = torch.nn.functional.normalize(use_src.float(), dim=-1)
                w_n = torch.nn.functional.normalize(w, dim=-1)
                scores = torch.einsum("bsd,bkd->bsk", s_n, w_n) + b
            else:
                scores = torch.einsum("bsd,bkd->bsk", use_src.float(), w) + b
            if "max" in readout:
                cand_logits = scores.max(dim=1).values
            elif "softmax" in readout:
                cand_logits = torch.logsumexp(scores, dim=1)
            else:
                raise SystemExit(f"未知 token readout {readout}")
        else:
            q = ids.clone()
            if query_mode == "visible":
                q[target] = mask_id
            elif query_mode == "allmask":
                q[valid] = mask_id
            else:
                raise SystemExit(f"未知 query mode {query_mode}")
            qz, _ = model.text_online(q, pad_id=pad_id)
            z = model.txt_from_img(qz, use_src, q_valid=valid, source_valid=use_valid)
            _, logits, _ = text_reconstruction_loss(
                model.text_decoder, z, ids, pad_id, loss_valid=target)
            cand_logits = logits.float().gather(1, cands)
        gold_idx = (cands == gold.unsqueeze(1)).float().argmax(1)
        nll = torch.nn.functional.cross_entropy(cand_logits, gold_idx, reduction="none")
        pred = cand_logits.argmax(1)
        return pred.eq(gold_idx), nll, pred

    with torch.no_grad():
        for image_mode in image_modes:
            for readout in readouts:
                qms = query_modes if readout == "reader" else ["none"]
                for query_mode in qms:
                    for source_mode in ("own", "zero", "shuffled"):
                        key = f"{image_mode}|{query_mode}|{source_mode}|{readout}"
                        correct_store[key] = []
                        ce_store[key] = []
                        for start in range(0, len(val), args.batch_size):
                            batch = val[start:start + args.batch_size]
                            out = run_batch(start // args.batch_size, batch, image_mode,
                                            query_mode, source_mode, readout)
                            if out is None:
                                continue
                            correct, nll, pred = out
                            correct_store[key].extend(correct.tolist())
                            ce_store[key].extend(nll.tolist())
                            if args.save_records:
                                for i, s in enumerate(batch):
                                    records.append({
                                        "image_mode": image_mode,
                                        "query_mode": query_mode,
                                        "source": source_mode,
                                        "readout": readout,
                                        "row": int(s["row"]),
                                        "target": int(s["target_id"]),
                                        "correct": bool(correct[i]),
                                        "nll": float(nll[i]),
                                        "pred": int(pred[i]),
                                    })
                        acc = float(np.mean(correct_store[key])) if correct_store[key] else None
                        results.append({
                            "image_mode": image_mode,
                            "query_mode": query_mode,
                            "source": source_mode,
                            "readout": readout,
                            "n": len(correct_store[key]),
                            "accuracy": acc,
                            "ce_mean": float(np.mean(ce_store[key])) if ce_store[key] else None,
                        })
                        print(f"{key} n={len(correct_store[key])} acc={acc}", flush=True)

    # 配对差：own - zero / own - shuffled（同一批样本）。
    paired = []
    for image_mode in image_modes:
        for readout in readouts:
            qms = query_modes if readout == "reader" else ["none"]
            for query_mode in qms:
                own = correct_store[f"{image_mode}|{query_mode}|own|{readout}"]
                for other in ("zero", "shuffled"):
                    oth = correct_store[f"{image_mode}|{query_mode}|{other}|{readout}"]
                    if not own or not oth or len(own) != len(oth):
                        continue
                    diffs = [float(a) - float(b) for a, b in zip(own, oth)]
                    paired.append({
                        "image_mode": image_mode,
                        "query_mode": query_mode,
                        "readout": readout,
                        "compare": f"own-{other}",
                        "mean": float(np.mean(diffs)),
                        "ci95": bootstrap_ci(diffs, args.seed, args.bootstrap),
                    })

    context_acc = float(np.mean([bool(s.get("context_argmax_correct"))
                                 for s in val])) if val else None
    summary = {
        "schema": "cloze-readout-probe/v1",
        "ckpt": args.ckpt,
        "ckpt_sha256": sha256_file(args.ckpt),
        "ckpt_step": blob.get("step"),
        "samples": args.samples,
        "samples_sha256": sha256_file(args.samples),
        "parquet": args.parquet,
        "n_samples": len(all_samples),
        "n_val": len(val),
        "n_val_full": len(val_full),
        "n_train_split": len(train_split),
        "context_baseline": context_acc,
        "chance": 1.0 / max(2, len(val[0]["candidate_ids"]) if val else 16),
        "protocol": {
            "val_frac": args.val_frac,
            "split_seed": args.split_seed,
            "limit": args.limit,
            "batch_size": args.batch_size,
            "image_modes": image_modes,
            "query_modes": query_modes,
            "readouts": readouts,
            "mask_ratio": args.mask_ratio,
            "shuffled": "within-batch roll by one",
            "decoder": "shared text decoder head + candidate-restricted gather",
        },
        "results": results,
        "paired": paired,
        "records": records,
        "boundary": (
            "Read-only probe on a fixed checkpoint. Own-image accuracy is not an "
            "end-to-end retrieval/MI claim; p0h pretraining saw these Flickr train "
            "images, so this is not an unseen-image generalization test."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
