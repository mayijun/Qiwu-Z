#!/usr/bin/env python3
"""Read-only T->I reconstruction source sensitivity on fixed unique-image rows.

For each target image, the all-mask image target query and reconstruction target
stay fixed.  Only the text source changes: own caption, next image's caption,
zero reader attention, and (optionally) clean text directly as a decoder baseline.

This is a source-dependence diagnostic for the deterministic image decoder, not
a generation-quality, instance-retrieval, MI, or semantic-alignment proof.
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

from dev.common.ckpt import build_model, load_blob, step_of  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.probe_crossmodal_source import paired_bootstrap  # noqa: E402
from model.image_recon import image_reconstruction_mse  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=382)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    images, ids, _caps, meta = load_fixed_eval(args.eval_pt)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, strict=False, eval_mode=True)
    if tok is None:
        raise SystemExit("tokenizer missing")
    dtype = next(model.image_online.parameters()).dtype
    rows = []
    with torch.no_grad():
        for i in range(args.samples):
            j = args.skip + i
            if j + 1 >= images.size(0):
                break
            img = images[j].float().div(255).unsqueeze(0).to(device=device, dtype=dtype)
            other_img = images[j + 1].float().div(255).unsqueeze(0).to(device=device, dtype=dtype)
            txt = ids[j].long().unsqueeze(0).to(device)
            other_txt = ids[j + 1].long().unsqueeze(0).to(device)
            valid_t = txt != int(tok.pad_id)
            other_valid_t = other_txt != int(tok.pad_id)
            if not bool(valid_t.any()) or not bool(other_valid_t.any()):
                continue
            all_mask = torch.ones(1, int(cfg.n_patches), dtype=torch.bool, device=device)
            q, valid_i = model.image_online(img, mask=all_mask)
            text_z, _ = model.text_online(txt, pad_id=int(tok.pad_id))
            other_text_z, _ = model.text_online(other_txt, pad_id=int(tok.pad_id))

            def score(source, source_valid, zero=False):
                if zero:
                    with mock.patch.object(model.img_from_txt, "_attend",
                                           return_value=q.new_zeros(q.shape)):
                        z = model.img_from_txt(q, source, q_valid=valid_i,
                                              source_valid=source_valid)
                else:
                    z = model.img_from_txt(q, source, q_valid=valid_i,
                                           source_valid=source_valid)
                pred = model.image_decoder(z, valid=valid_i)
                return float(image_reconstruction_mse(cfg, pred, img).detach())

            own = score(text_z, valid_t)
            other = score(other_text_z, other_valid_t)
            zero = score(text_z, valid_t, zero=True)
            rows.append({
                "index": i, "global_row": j, "other_global_row": j + 1,
                "own": own, "other": other, "zero_attention": zero,
                "delta_other_minus_own": other - own,
                "delta_zero_minus_own": zero - own,
                "delta_other_minus_zero": other - zero,
            })
    out = {
        "schema": "image-text-source/v1",
        "ckpt": str(args.ckpt), "step": step_of(blob),
        "eval_pt": str(args.eval_pt),
        "eval_sha256": hashlib.sha256(Path(args.eval_pt).read_bytes()).hexdigest(),
        "eval_meta": meta, "samples": len(rows),
        "protocol": "fixed all-mask image query/target; replace only text source; next row is a different unique image",
        "boundary": "deterministic reconstruction source sensitivity only; not image generation quality, semantics, MI or retrieval",
        "records": rows,
        "comparisons": {
            "other_minus_own": paired_bootstrap(rows, "own", "other", bootstrap=args.bootstrap, seed=args.seed),
            "zero_minus_own": paired_bootstrap(rows, "own", "zero_attention", bootstrap=args.bootstrap, seed=args.seed + 1),
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
