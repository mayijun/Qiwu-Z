#!/usr/bin/env python
"""Encode all captions associated with fixed eval images for multi-positive retrieval.

Read-only GPU feature extraction.  The input JSON is the row-aligned caption
manifest produced by the C207 audit: ``rows[i]["captions"]`` is a list and may
be null for rows that only occur as a duplicate; callers should propagate those
duplicate groups before invoking this tool.

The output NPZ contains one row per ``(image_row, caption_index)`` with clean
online embed/frontend/head/final masked means and frozen teacher text pooler
features.  It does not train or modify weights and does not infer image identity
from captions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import encode_text  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402
from model.encoder import masked_token_mean  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("captions_json")
    p.add_argument("--output", required=True)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA")
    device = torch.device("cuda")
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    model.eval()
    pad_id = int(tokenizer.pad_id)
    data = json.loads(Path(args.captions_json).read_text(encoding="utf-8"))
    items = []
    for row in data["rows"]:
        if not row:
            continue
        for caption_index, caption in enumerate(row["captions"]):
            items.append((int(row["row"]), int(caption_index), str(caption)))
    if not items:
        raise SystemExit("没有可用 caption")

    captured = {}

    def teacher_hook(_module, _inputs, output):
        captured["teacher"] = output.pooler_output.detach()

    def layer_hook(name):
        def hook(_module, _inputs, output):
            if not torch.is_tensor(output):
                raise RuntimeError(f"{name} output is not a tensor")
            captured[name] = output.detach()
        return hook

    encoder = model.text_online
    handles = [encoder.patch_embed.text.register_forward_hook(teacher_hook)]
    handles.extend([
        encoder.patch_embed.register_forward_hook(layer_hook("embed")),
        encoder.frontend.register_forward_hook(layer_hook("frontend")),
        encoder.head.register_forward_hook(layer_hook("head")),
    ])
    row_ids, caption_ids, captions, teachers = [], [], [], []
    layer_rows = {name: [] for name in ("embed", "frontend", "head", "final")}
    try:
        for start in range(0, len(items), int(args.batch_size)):
            batch = items[start:start + int(args.batch_size)]
            ids = torch.tensor(np.stack([
                encode_text(tokenizer, caption, cfg.text_len, pad_id)
                for _, _, caption in batch
            ]), dtype=torch.long, device=device)
            captured.clear()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                z, valid = encoder(ids, pad_id=pad_id)
            if "teacher" not in captured:
                raise RuntimeError("未捕获文本 teacher pooler")
            for name, tensor in (("final", z), *((k, captured[k]) for k in ("embed", "frontend", "head"))):
                layer_rows[name].append(masked_token_mean(tensor.float(), valid).cpu())
            teachers.append(captured["teacher"].float().cpu())
            row_ids.extend(row for row, _, _ in batch)
            caption_ids.extend(index for _, index, _ in batch)
            captions.extend(caption for _, _, caption in batch)
    finally:
        for handle in handles:
            handle.remove()

    payload = {
        "image_row": np.asarray(row_ids, dtype=np.int64),
        "caption_index": np.asarray(caption_ids, dtype=np.int64),
        "caption": np.asarray(captions),
        **{f"text_{name}_mean": torch.cat(rows).numpy()
           for name, rows in layer_rows.items()},
        "teacher_text": torch.cat(teachers).numpy(),
        "ckpt": np.asarray(args.ckpt),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    print(json.dumps({"output": str(out), "captions": len(items),
                      "image_rows": len(set(row_ids)),
                      "text_dims": {name: payload[f"text_{name}_mean"].shape[1]
                                    for name in layer_rows},
                      "teacher_dim": payload["teacher_text"].shape[1]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
