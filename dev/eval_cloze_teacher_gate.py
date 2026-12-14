#!/usr/bin/env python
"""G0c teacher-solvability probe for the discriminative-cloze data audit.

Input is the JSONL produced by ``dev/mine_discriminative_cloze.py`` plus the
source parquet.  For each mined row we compare the frozen native SigLIP tower
on

  original caption  vs  the same caption with the gold token replaced by a
  frequency-matched distractor token,

and we also rank the own image among a fixed-size candidate batch for the
original caption.  This is an operational proxy for "the data contains a
source-side signal"; it does not load a JEPA checkpoint, train anything, or
prove that the student content Z can learn the signal.

The tool is fully parameterized (no run names or fixed data paths).  The
native no-mask protocol follows C228: fixed-length text, no attention mask.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples-jsonl", required=True,
                   help="output of dev/mine_discriminative_cloze.py")
    p.add_argument("--parquet", required=True,
                   help="parquet with an image struct and caption column")
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="google/siglip2-base-patch16-224")
    p.add_argument("--limit", type=int, default=200,
                   help="number of mined samples to score (0 = all)")
    p.add_argument("--candidate-images", type=int, default=16,
                   help="candidate batch size for own-image ranking")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--text-length", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=312)
    p.add_argument("--bootstrap", type=int, default=5000)
    return p.parse_args(argv)


def load_samples(path: str, limit: int, seed: int):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if limit and len(rows) > limit:
        rng = random.Random(seed)
        # Keep row order stable after sampling so candidate batches are
        # reproducible; sampling is over distinct image rows.
        idx = sorted(rng.sample(range(len(rows)), limit))
        rows = [rows[i] for i in idx]
    return rows


def load_images(parquet: str, wanted_rows: set[int], image_key: str = "image"):
    """Return {row_index: RGB PIL image} for the requested row indices."""
    import pyarrow.parquet as pq
    from PIL import Image

    out = {}
    pf = pq.ParquetFile(parquet)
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


def encode_text(tokenizer, text: str, length: int):
    ids = tokenizer.encode(text, add_special_tokens=True)[:length]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    return ids + [pad] * (length - len(ids))


def main(argv=None):
    args = parse_args(argv)
    from transformers import AutoModel, AutoTokenizer

    samples = load_samples(args.samples_jsonl, args.limit, args.seed)
    if not samples:
        raise SystemExit("no samples")
    wanted = {int(s["row"]) for s in samples}
    images = load_images(args.parquet, wanted)
    missing = wanted - set(images)
    if missing:
        raise SystemExit(f"missing {len(missing)} images from parquet")

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    model = AutoModel.from_pretrained(args.model).to(device).eval()

    def image_tensor(pils):
        import torch.nn.functional as F
        import numpy as np
        arr = []
        for im in pils:
            im = im.resize((args.image_size, args.image_size), resample=3)
            x = torch.from_numpy(np.asarray(im, dtype="float32") / 255.0)
            arr.append(x.permute(2, 0, 1))
        pixels = torch.stack(arr).to(device)
        pixels = (pixels - 0.5) / 0.5
        return pixels

    def text_features(ids_list):
        ids = torch.tensor(ids_list, dtype=torch.long, device=device)
        with torch.no_grad():
            return model.text_model(input_ids=ids, attention_mask=None).pooler_output.float()

    def image_features(pils):
        with torch.no_grad():
            out = model.vision_model(
                pixel_values=image_tensor(pils),
                interpolate_pos_encoding=args.image_size != 224,
            ).pooler_output.float()
        return out

    records = []
    own_pref = []
    top1 = []
    ranks = []
    for start in range(0, len(samples), args.batch_size):
        batch = samples[start:start + args.batch_size]
        pils = [images[int(s["row"])] for s in batch]
        img_f = torch.nn.functional.normalize(image_features(pils), dim=-1)

        orig_ids, dist_ids, valid_records = [], [], []
        for s in batch:
            ids = encode_text(tokenizer, s["caption"], args.text_length)
            pos = int(s["token_position"])
            gold = int(s["target_id"])
            if pos >= len(ids) or ids[pos] != gold:
                # Tokenizer/position mismatch: mark the row invalid instead of
                # silently scoring a different token.
                records.append({
                    "row": s["row"], "valid": False,
                    "reason": "token position mismatch",
                    "caption": s["caption"], "target": s["target_str"],
                })
                continue
            cands = [int(c) for c in s["candidate_ids"] if int(c) != gold]
            if not cands:
                continue
            donor = cands[0]
            mod = list(ids)
            mod[pos] = donor
            orig_ids.append(ids)
            dist_ids.append(mod)
            donor_str = None
            if s.get("candidate_strs"):
                donor_str = s["candidate_strs"][s["candidate_ids"].index(donor)]
            valid_records.append({
                "row": s["row"], "valid": True,
                "caption": s["caption"], "target": s["target_str"],
                "donor_id": donor, "donor_str": donor_str,
            })
        if not orig_ids:
            continue
        orig_f = torch.nn.functional.normalize(text_features(orig_ids), dim=-1)
        dist_f = torch.nn.functional.normalize(text_features(dist_ids), dim=-1)
        # Keep image rows aligned with the valid pairs only.
        valid_idx = [i for i, s in enumerate(batch)
                     if any(r["row"] == s["row"] for r in valid_records)]
        if len(valid_idx) != len(orig_ids):
            raise RuntimeError("valid image/text alignment mismatch")
        img_valid = img_f[valid_idx]
        sim_orig = (img_valid * orig_f).sum(-1)
        sim_dist = (img_valid * dist_f).sum(-1)
        delta = (sim_orig - sim_dist)
        own_pref.extend(delta.tolist())
        for i, rec in enumerate(valid_records):
            rec["cos_orig"] = float(sim_orig[i])
            rec["cos_dist"] = float(sim_dist[i])
            rec["delta"] = float(delta[i])
        records.extend(valid_records)

        # Own-image ranking for the original caption, within the valid subset.
        if len(valid_idx) >= 2:
            sim = orig_f @ img_valid.t()
            for i in range(sim.size(0)):
                order = torch.argsort(sim[i], descending=True).tolist()
                rank = order.index(i) + 1
                ranks.append(rank)
                top1.append(1.0 if rank == 1 else 0.0)
                valid_records[i]["own_image_rank"] = rank

    if not own_pref:
        raise SystemExit("no valid pairs scored")

    deltas = torch.tensor(own_pref, dtype=torch.float64)
    rng = random.Random(args.seed)
    boots = []
    for _ in range(args.bootstrap):
        idx = [rng.randrange(len(deltas)) for _ in range(len(deltas))]
        boots.append(float(deltas[idx].mean()))
    boots.sort()
    summary = {
        "schema": "cloze-teacher-gate/v1",
        "model": args.model,
        "n_scored": int(len(deltas)),
        "n_used": int(sum(1 for r in records if r.get("valid"))),
        "own_pref_mean": float(deltas.mean()),
        "own_pref_median": float(deltas.median()),
        "own_pref_positive_rate": float((deltas > 0).float().mean()),
        "own_pref_ci95": [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]],
        "own_image_top1": float(sum(top1) / len(top1)) if top1 else None,
        "own_image_mean_rank": float(sum(ranks) / len(ranks)) if ranks else None,
        "candidate_images": args.candidate_images,
        "chance_top1": 1.0 / max(2, args.candidate_images),
        "protocol": {
            "text_mask": "none (C228 native fixed-length)",
            "text_length": args.text_length,
            "image_size": args.image_size,
            "device": str(device),
        },
        "boundary": (
            "Teacher-side solvability only. No student Z, no training, no MI "
            "or generalization claim. The donor is a frequency-matched "
            "candidate, not a semantically audited hard negative."
        ),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
