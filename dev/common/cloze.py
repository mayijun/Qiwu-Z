"""判别性 cloze 的通用数据原语（只读诊断/评测复用）。

只做三类事情：读取挖掘出的样本 jsonl、按图像行做确定性切分、从
Flickr/COCO parquet 按行取图并 tokenize。这里不构造模型、不写训练状态。
"""
from __future__ import annotations

import io
import json
import random
from pathlib import Path


def load_samples(path: str | Path, limit: int = 0, seed: int = 312) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if limit and len(rows) > limit:
        rng = random.Random(seed)
        idx = sorted(rng.sample(range(len(rows)), limit))
        rows = [rows[i] for i in idx]
    return rows


def split_by_row(samples: list[dict], val_frac: float = 0.2,
                 seed: int = 312) -> tuple[list[dict], list[dict]]:
    """按图像行切分；同一 row 只落在一侧，保证无图级泄漏。"""
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac 必须在 (0,1)，收到 {val_frac}")
    rows = sorted({int(s["row"]) for s in samples})
    rng = random.Random(seed)
    rng.shuffle(rows)
    n_val = max(1, int(round(len(rows) * val_frac)))
    val_rows = set(rows[:n_val])
    train = [s for s in samples if int(s["row"]) not in val_rows]
    val = [s for s in samples if int(s["row"]) in val_rows]
    return train, val


def load_images(parquet: str | Path, wanted_rows: set[int],
                image_key: str = "image") -> dict[int, "object"]:
    """返回 {row_index: RGB PIL image}；支持 parquet 内存 bytes 与 path 两种存法。"""
    import pyarrow.parquet as pq
    from PIL import Image

    out = {}
    pf = pq.ParquetFile(str(parquet))
    seen = 0
    for batch in pf.iter_batches(columns=[image_key], batch_size=64):
        for payload in batch.column(0).to_pylist():
            if seen in wanted_rows:
                raw = payload.get("bytes") if isinstance(payload, dict) else payload
                path = payload.get("path") if isinstance(payload, dict) else None
                if raw:
                    with Image.open(io.BytesIO(raw)) as im:
                        out[seen] = im.convert("RGB")
                elif path:
                    with Image.open(path) as im:
                        out[seen] = im.convert("RGB")
            seen += 1
            if len(out) == len(wanted_rows):
                return out
    return out


def encode_caption(tokenizer, text: str, length: int) -> list[int]:
    """与训练侧 SigLIPTokenizer.encode 逐字一致（含 special tokens 与右 pad）。"""
    return tokenizer.encode(text, length)


def candidate_matrix(samples: list[dict], k: int = 16):
    """返回 (gold_ids, candidate_ids)；要求每行恰好 k 个候选且 gold 在候选内。"""
    import torch

    gold, cands = [], []
    for s in samples:
        c = [int(x) for x in s["candidate_ids"]]
        g = int(s["target_id"])
        if len(c) != k:
            raise ValueError(f"row {s.get('row')} 候选数 {len(c)} != {k}")
        if g not in c:
            raise ValueError(f"row {s.get('row')} gold 不在候选集中")
        gold.append(g)
        cands.append(c)
    return torch.tensor(gold, dtype=torch.long), torch.tensor(cands, dtype=torch.long)
