#!/usr/bin/env python3
"""Cross-decode C291 control/freeze upstream reader states with fixed decoders.

Generic paths are required.  For each query this computes own-source CE for
four combinations: control/freeze upstream reader x control/freeze decoder.
It is an attribution diagnostic, not a new primary alignment endpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inference.run import load_checkpoint  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control-ckpt", required=True)
    p.add_argument("--freeze-ckpt", required=True)
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--queries", type=int, default=64)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    device = torch.device(args.device)
    control, cfg, tokenizer = load_checkpoint(args.control_ckpt, device)
    freeze, _, _ = load_checkpoint(args.freeze_ckpt, device)
    control.eval(); freeze.eval()
    control.text_decoder.float(); freeze.text_decoder.float()
    pad_id, mask_id = tokenizer.pad_id, tokenizer.mask_id
    blob = torch.load(args.eval_pt, map_location="cpu", weights_only=False)
    images, text_ids = blob["images"], blob["text_ids"].long()
    rows = []
    with torch.no_grad():
        for q in range(args.start, args.start + args.queries):
            ids = text_ids[q:q + 1].to(device)
            valid = ids != pad_id
            masked = ids.clone(); masked[valid] = mask_id
            query_c, _ = control.text_online(masked, pad_id=pad_id)
            query_f, _ = freeze.text_online(masked, pad_id=pad_id)
            image = images[q:q + 1].float().div(255.0).to(device)
            image = image.to(dtype=next(control.image_online.parameters()).dtype)
            source_c, sv_c = control.image_online(image)
            source_f, sv_f = freeze.image_online(image)
            z_c = control.txt_from_img(query_c, source_c, q_valid=valid, source_valid=sv_c)
            z_f = freeze.txt_from_img(query_f, source_f, q_valid=valid, source_valid=sv_f)
            row = {"query": q}
            for up, z in (("control", z_c), ("freeze", z_f)):
                for dec, model in (("control", control), ("freeze", freeze)):
                    loss, _, _ = text_reconstruction_loss(
                        model.text_decoder, z, ids, pad_id, source_is_text=False,
                        valid=None, loss_valid=valid, decoder_input_float=True)
                    row[f"{up}_up_{dec}_dec"] = float(loss.detach().float().cpu())
            rows.append(row)
            if len(rows) % 8 == 0:
                print(f"{len(rows)}/{args.queries}", flush=True)
    summary = {}
    keys = [k for k in rows[0] if k != "query"]
    for key in keys:
        vals = torch.tensor([r[key] for r in rows], dtype=torch.float64)
        summary[key] = {"mean": float(vals.mean()), "n": len(vals)}
    for dec in ("control", "freeze"):
        d = torch.tensor([r[f"freeze_up_{dec}_dec"] - r[f"control_up_{dec}_dec"] for r in rows], dtype=torch.float64)
        summary[f"freeze_up_minus_control_up__{dec}_dec"] = {"mean": float(d.mean())}
    for up in ("control", "freeze"):
        d = torch.tensor([r[f"{up}_up_freeze_dec"] - r[f"{up}_up_control_dec"] for r in rows], dtype=torch.float64)
        summary[f"freeze_dec_minus_control_dec__{up}_up"] = {"mean": float(d.mean())}
    payload = {"schema": "c291-cross-decoder/v1", "start": args.start,
               "queries": args.queries, "rows": rows, "summary": summary,
               "boundary": "Own-source CE attribution only; no donor ranking or semantic/source-specific conclusion. Upstream includes text/image encoders and reader; decoder swap does not isolate reader alone."}
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
