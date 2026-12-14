#!/usr/bin/env python
"""C274: isolate native text attention-mask/pad-id/position effects.

Only text features are recomputed.  Downstream frontend/head/core and pooled
valid masks always use the ORIGINAL non-pad positions, so a pad-id replacement
cannot accidentally change sequence validity.  This is eval-only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402


CONDITIONS = ("valid", "nomask", "nomask_padpos0", "nomask_padpos_lastvalid",
              "nomask_padmaskid")


def make_native_inputs(ids, valid, pad_id, mask_id, condition):
    """Return native ids/mask/position ids and unchanged downstream valid."""
    if condition not in CONDITIONS:
        raise ValueError(condition)
    native_ids = ids
    attention_mask = valid.long() if condition == "valid" else None
    position_ids = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
    if condition == "nomask_padpos0":
        position_ids = position_ids.expand_as(ids).clone()
        position_ids = position_ids.masked_fill(~valid, 0)
    elif condition == "nomask_padpos_lastvalid":
        position_ids = position_ids.expand_as(ids).clone()
        last_valid = valid.long().cumsum(1).argmax(1, keepdim=True)
        last_positions = last_valid.expand_as(position_ids)
        position_ids = torch.where(valid, position_ids, last_positions)
    elif condition == "nomask_padmaskid":
        native_ids = ids.masked_fill(~valid, int(mask_id))
    return native_ids, attention_mask, position_ids, valid


def masked_mean(x, valid):
    w = valid.unsqueeze(-1).to(x.dtype)
    return (x * w).sum(1) / w.sum(1).clamp_min(1.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--output", required=True)
    ap.add_argument("--split", choices=["train", "eval"], default="train")
    ap.add_argument("--eval-pt")
    ap.add_argument("--samples", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--reuse-features", help="existing feature archive; merge missing conditions by index")
    args = ap.parse_args(argv)
    if args.batch_size != 1:
        raise ValueError("this counterfactual deliberately uses B=1")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    model.eval()
    pad_id = tokenizer.pad_id
    mask_id = tokenizer.mask_id
    enc = model.text_online
    native = enc.patch_embed.text
    proj = enc.patch_embed.proj
    conditions = args.conditions.split(",")
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        raise ValueError(f"unknown conditions: {sorted(unknown)}")

    rows = []
    reused = None
    if args.reuse_features:
        reused_list = torch.load(args.reuse_features, map_location="cpu", weights_only=False)["rows"]
        reused = {int(row["index"]): row for row in reused_list}
        if len(reused) != len(reused_list):
            raise ValueError("duplicate index in reuse archive")
    if args.eval_pt:
        from dev.common.eval_set import load_fixed_eval
        _images, ids_all, _captions, _meta = load_fixed_eval(args.eval_pt)
        iterator = None
    else:
        manifest = json.loads(Path(args.manifest).read_text())
        split = manifest[args.split]
        iterator = mixture_iterator(
            split, tokenizer, pad_id, cfg.text_len, cfg.image_size,
            seed=args.seed, shuffle_buffer=0, include_source=False, augment=False)
        ids_all = None

    for index in range(args.samples):
        if ids_all is None:
            _image, ids = next(iterator)
        else:
            if index >= ids_all.size(0):
                break
            ids = ids_all[index]
        ids = torch.as_tensor(ids, dtype=torch.long).reshape(1, -1).to(device)
        original_valid = ids != pad_id
        if not original_valid.any():
            continue
        record = {"index": index, "n_valid": int(original_valid.sum())}
        if reused is not None:
            old = reused.get(index)
            if old is None or old["index"] != index or old["n_valid"] != record["n_valid"]:
                raise RuntimeError("reuse archive index/n_valid mismatch")
            record.update({k: v for k, v in old.items() if k not in ("index", "n_valid")})
        for condition in conditions:
            if condition in record and isinstance(record[condition], dict):
                continue
            native_ids, attention_mask, position_ids, downstream_valid = make_native_inputs(
                ids, original_valid, pad_id, mask_id, condition)
            if not torch.equal(downstream_valid, original_valid):
                raise RuntimeError("downstream validity changed")
            with torch.no_grad():
                hidden = native(
                    input_ids=native_ids, attention_mask=attention_mask,
                    position_ids=position_ids).last_hidden_state
                h = proj(hidden)
                frontend = enc.frontend(h, valid=downstream_valid)
                head = enc.head(frontend)
                core_dtype = next(enc.core.parameters()).dtype
                final = enc.core(head.to(core_dtype), valid=downstream_valid)
            record[condition] = {
                "embed": masked_mean(h.float(), downstream_valid)[0].cpu(),
                "frontend": masked_mean(frontend.float(), downstream_valid)[0].cpu(),
                "head": masked_mean(head.float(), downstream_valid)[0].cpu(),
                "final": masked_mean(final.float(), downstream_valid)[0].cpu(),
            }
            for layer, value in record[condition].items():
                if not torch.isfinite(value).all():
                    raise RuntimeError(f"nonfinite {condition}/{layer} at {index}")
        rows.append(record)
        if (index + 1) % 128 == 0:
            print(f"processed {index + 1}/{args.samples}", flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "schema": "text-pad-counterfactual-features/v1",
        "ckpt": args.ckpt, "manifest": args.manifest, "split": args.split,
        "eval_pt": args.eval_pt, "seed": args.seed, "pad_id": pad_id,
        "mask_id": mask_id, "rows": rows,
        "boundary": "Only native text inputs vary. Downstream valid always uses original non-pad positions. Pooled means do not establish token/local information or semantics.",
    }, output)
    print(f"saved {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
