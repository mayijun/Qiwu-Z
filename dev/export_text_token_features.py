#!/usr/bin/env python3
"""Export frozen text-layer token vectors for reusable nonlinear readouts.

Generic over checkpoint/manifest/eval archive.  Only valid (non-pad) rows are
saved.  The resulting tensor archive is evidence, not a model checkpoint.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402

try:
    from dev import probe_text_token_identity as tok
except ImportError:
    _path = Path(__file__).with_name("probe_text_token_identity.py")
    _spec = importlib.util.spec_from_file_location("dev.probe_text_token_identity", _path)
    tok = importlib.util.module_from_spec(_spec)
    sys.modules["dev.probe_text_token_identity"] = tok
    _spec.loader.exec_module(tok)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--train-rows", type=int, default=1024)
    p.add_argument("--eval-skips", default="0,128")
    p.add_argument("--eval-rows", type=int, default=128)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for p0h export")
    device = torch.device("cuda")
    blob = load_blob(args.ckpt)
    cfg, tokenizer, model = build_model(blob, device, strict=False, eval_mode=True)
    model.eval()
    encoder = model.text_online
    pad_id = tokenizer.pad_id
    stream = mixture_iterator(
        json.loads(Path(args.manifest).read_text())["train"], tokenizer, pad_id,
        cfg.text_len, cfg.image_size, seed=args.seed, shuffle_buffer=0,
        include_source=False, augment=False)
    train_ids = tok.collect_train_ids(stream, args.train_rows)
    _images, eval_ids, _captions, _meta = load_fixed_eval(args.eval_pt)
    windows = {"train": train_ids}
    for skip in [int(x) for x in args.eval_skips.split(",") if x]:
        windows[f"eval{skip}"] = eval_ids[skip:skip + args.eval_rows]

    records = []
    with tok.text_layer_hooks(encoder) as captured:
        for split, ids in windows.items():
            for start in range(0, ids.size(0), args.batch_size):
                batch = ids[start:start + args.batch_size].to(device)
                outputs = tok.forward_text_layers(encoder, batch, pad_id, captured)
                layout = tok.target_layout(batch, tokenizer, pad_id)
                valid = layout["all_valid"]["mask"]
                content = layout["odd_content"]["mask"]
                content_pos = layout["odd_content"]["positions"]
                for local in range(batch.size(0)):
                    source_index = start + local
                    take = valid[local]
                    row = {
                        "split": split,
                        "source_index": source_index,
                        "ids": batch[local][take].cpu(),
                        "physical_position": layout["all_valid"]["positions"][local][take].cpu(),
                        "content_position": content_pos[local][take].cpu(),
                        "odd_content": content[local][take].cpu(),
                    }
                    for layer, value in outputs.items():
                        row[layer] = value[local][take].float().cpu()
                    records.append(row)
                if (start // args.batch_size) % 16 == 0:
                    print(f"[{split}] {start + batch.size(0)}/{ids.size(0)}", flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    torch.save({"schema": "c293-text-token-features/v1", "records": records,
                "layers": list(tok.LAYERS), "ckpt_step": blob.get("step"),
                "train_rows": args.train_rows, "eval_skips": args.eval_skips,
                "eval_rows": args.eval_rows}, tmp)
    tmp.replace(output)
    print(f"wrote {output} sequences={len(records)}")


if __name__ == "__main__":
    main()
