"""GPT-P grounded phrase-edit 训练流（opt-in；消费冻结的 D013 manifest）。

每个样本 = D013 ``grounded-phrase-task/v1`` train manifest 的一条 phrase occurrence 记录：
- 文本直接使用记录中的 ``tokens``（``content_layout`` + 训练同款 chat template）；
- ``query_tokens`` 的 masked target 语义由训练 loss 侧用 ``target_positions`` 与
  当前 ``mask_id`` 重建（与记录一致）；
- 附加 metadata：``groups``（``token_positions`` = ``target_positions``，
  ``patch_indices`` = ``region_patch_indices``，水平翻转时同步翻转 patch 下标）；
- 附加 ``text_alignment``（与 parquet chat-template 流同协议）。

字段冻结：``manifest`` 由 D013 CLI 在远端离线构造后写入 E assets 并校验 SHA；
只读官方 train split 记录；推理前向不接收区域标签。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from PIL import Image

from data_prepare.flickr_entities import flip_patch_indices
from data_prepare.hf_datasets import (
    DEFAULT_CHAT_TEMPLATE,
    caption_chat_messages,
    image_transform,
    render_chat_template,
)


def grounded_phrase_stream(spec, tokenizer, pad_id, text_len, image_size,
                           seed=42, augment=True, include_source=False,
                           include_region=True):
    """Infinite GPT-P stream over a frozen D013 JSONL manifest."""
    manifest = Path(spec["manifest"])
    records = []
    with manifest.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"empty grounded_phrase manifest: {manifest}")
    images_root = spec.get("images_root")
    patch = int(spec.get("patch_grid") or 16)
    grid = int(image_size) // patch
    chat_template = spec.get("chat_template") or DEFAULT_CHAT_TEMPLATE
    rng = random.Random(seed)

    def gen():
        while True:
            order = list(range(len(records)))
            rng.shuffle(order)
            for idx in order:
                rec = records[idx]
                image_id = str(rec.get("image_id"))
                candidates = []
                if images_root:
                    candidates.append(Path(images_root) / f"{image_id}.jpg")
                    candidates.append(Path(images_root) / image_id)
                if rec.get("image_path"):
                    candidates.append(Path(str(rec["image_path"])))
                path = next((p for p in candidates if p.exists()), None)
                if path is None:
                    continue
                caption = str(rec.get("caption", ""))
                tokens = [int(x) for x in rec.get("tokens") or []]
                tgt = sorted({int(p) for p in (rec.get("target_positions") or [])})
                patches = sorted({int(j) for j in (
                    rec.get("region_patch_indices") or [])})
                if not tokens or not tgt or not patches:
                    continue
                if any(p < 0 or p >= len(tokens) for p in tgt):
                    continue
                if any(j < 0 or j >= grid * grid for j in patches):
                    continue
                try:
                    rendered = render_chat_template(
                        tokenizer, caption_chat_messages(caption, chat_template),
                        text_len, pad_id, chat_template=chat_template)
                    if [int(x) for x in rendered["ids"]] != tokens:
                        raise ValueError(
                            "grounded_phrase manifest tokens mismatch rendered")
                    with Image.open(path) as pil:
                        image = image_transform(pil, image_size, train=False)
                except (OSError, ValueError, IndexError):
                    continue
                do_flip = bool(augment and rng.random() < 0.5)
                if do_flip:
                    image = torch.flip(image, dims=[2])
                    patches = flip_patch_indices(patches, grid)
                meta = {
                    "image_id": image_id,
                    "groups": [{
                        "occurrence_index": int(rec.get("occurrence_index", 0)),
                        "chain_id": str(rec.get("chain_id", "")),
                        "token_positions": tgt,
                        "patch_indices": patches,
                        "phrase": str(rec.get("phrase", "")),
                    }],
                    "skipped": {},
                }
                align = {
                    "text_alignment": {
                        "mask": list(rendered["alignment_mask"]),
                        "condition_mask": list(rendered["condition_mask"]),
                        "segment_kind_ids": list(rendered["segment_kind_ids"]),
                        "spt_active": rendered.get("spt_active"),
                        "output_modality": rendered.get("output_modality",
                                                       "text"),
                    }
                }
                extras = []
                if include_region:
                    extras.append(meta)
                extras.append(align)
                yield (image, tokens, *extras)

    return gen()
