#!/usr/bin/env python3
"""Export masked-query, raw-attention and reader vectors at C285 target positions.

Generic over checkpoint/manifest/eval archive.  Only own-image source is used.
No optimizer, queue/M-bar update or checkpoint write.  This is a feature exporter,
not a token readout result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, text_content_mask  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--eval-pt", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--train-rows", type=int, default=1024)
    ap.add_argument("--fit-rows", type=int, default=768)
    ap.add_argument("--eval-skips", default="0,128")
    ap.add_argument("--eval-samples", type=int, default=64)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    if args.fit_rows < 1 or args.fit_rows >= args.train_rows:
        raise SystemExit("require 1 <= fit-rows < train-rows")
    device = torch.device(args.device)
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg, tokenizer, model = build_model(blob, device, strict=False, eval_mode=True)
    model.eval()
    reader = model.txt_from_img
    pad_id = int(tokenizer.pad_id)
    mask_id = int(tokenizer.mask_id)
    model_dtype = next(model.image_online.parameters()).dtype

    manifest = json.loads(Path(args.manifest).read_text())
    stream = mixture_iterator(
        manifest["train"], tokenizer, pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=0, include_source=False, augment=False)
    train_pairs = []
    for _ in range(args.train_rows):
        try:
            item = next(stream)
        except StopIteration as exc:
            raise SystemExit(f"train stream ended before {args.train_rows}") from exc
        image = torch.as_tensor(item[0])
        ids = torch.as_tensor(item[1], dtype=torch.long).reshape(-1)
        if image.ndim != 3:
            raise SystemExit(f"expected one train image [C,H,W], got {tuple(image.shape)}")
        # Real manifest images are float RGB in [0,1].  Accept uint8 archives
        # explicitly, but never invent a zero or cross-row source image.
        if image.dtype == torch.uint8:
            image = image.float().div(255.0)
        elif image.is_floating_point():
            if not torch.isfinite(image).all():
                raise SystemExit("nonfinite train image")
            if float(image.min()) < -0.01 or float(image.max()) > 1.01:
                raise SystemExit(
                    f"unexpected train image range [{float(image.min())},{float(image.max())}]")
        else:
            raise SystemExit(f"unsupported train image dtype {image.dtype}")
        train_pairs.append((image, ids))
    images, eval_ids, captions, eval_meta = load_fixed_eval(args.eval_pt)

    records = []

    def process(ids, image, split, stream_index, source_index, caption):
        ids = ids.reshape(1, -1).to(device)
        valid = ids != pad_id
        content = text_content_mask(ids, tokenizer, pad_id)
        ordinal = content.long().cumsum(1) - 1
        target_mask = content & (ordinal % 2 == 1) & (content.sum(1) >= 4)
        n_target = int(target_mask.sum())
        if n_target == 0:
            return False
        query_ids = ids.clone()
        query_ids[target_mask] = mask_id
        query_ids[content] = mask_id
        if image.dtype == torch.uint8:
            image = image.float().div(255.0)
        image = image.unsqueeze(0).to(device=device, dtype=model_dtype)
        captured = {}
        original_attend = reader._attend

        def attend(*a, **kw):
            h = original_attend(*a, **kw)
            captured["h"] = h.detach()
            return h

        with torch.no_grad(), mock.patch.object(reader, "_attend", side_effect=attend):
            source_z, source_valid = model.image_online(image)
            query_z, _ = model.text_online(query_ids, pad_id=pad_id)
            z = reader(query_z, source_z, q_valid=valid, source_valid=source_valid)
        positions = target_mask[0].nonzero().flatten()
        records.append({
            "split": split,
            "stream_index": int(stream_index),
            "source_index": int(source_index),
            "caption": str(caption or ""),
            "positions": positions.cpu(),
            "content_positions": ordinal[0, positions].cpu(),
            "token_ids": ids[0, positions].cpu(),
            "query_z": query_z[0, positions].detach().float().cpu(),
            "h_own": captured["h"][0, positions].detach().float().cpu(),
            "z_own": z[0, positions].detach().float().cpu(),
        })
        return True

    skipped = {"train_fit": 0, "train_val": 0}
    for i, (image, ids) in enumerate(train_pairs):
        split = "train_fit" if i < args.fit_rows else "train_val"
        if not process(ids, image, split, i, i, ""):
            skipped[split] += 1
        if (i + 1) % 64 == 0:
            print(f"train {i + 1}/{args.train_rows} records={len(records)}", flush=True)

    for skip in [int(x) for x in args.eval_skips.split(",") if x]:
        for offset in range(args.eval_samples):
            row = skip + offset
            if row >= len(eval_ids):
                raise SystemExit(f"eval row {row} outside archive")
            process(eval_ids[row], images[row], f"eval{skip}", offset, row,
                    captions[row] if row < len(captions) else "")
        print(f"eval{skip} done records={len(records)}", flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "c302-masked-query-reader-features/v1",
        "ckpt": args.ckpt,
        "ckpt_step": blob.get("step"),
        "ckpt_sha256": sha256_file(args.ckpt),
        "eval_pt": args.eval_pt,
        "eval_pt_sha256": sha256_file(args.eval_pt),
        "manifest_sha256": sha256_file(args.manifest),
        "protocol": {
            "mask": "all content positions masked; target_mask odd ordinal and >=4 content tokens",
            "source": "own image; h raw attention before residual+MLP; z full reader output",
            "train_rows": args.train_rows, "fit_rows": args.fit_rows,
            "eval_skips": args.eval_skips, "eval_samples": args.eval_samples,
            "seed": args.seed, "shuffle_buffer": 0, "augment": False,
        },
        "skipped_no_target": skipped,
        "records": records,
        "boundary": "Masked-query token readout features only; not clean-text identity, MI, source selection or decoder use.",
    }
    tmp = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(output)
    print(f"wrote {output} sequences={len(records)}")


if __name__ == "__main__":
    main()
