#!/usr/bin/env python3
"""C305-style source-oracle probe through the shared CrossModalReader.

Compares own/length-matched image Z, own/other clean-text Z and zero source for
the same all-masked text query.  A direct clean-text-to-decoder positive control
is included separately.  Read-only; every source is encoded from current weights
at evaluation time.  Text-source leakage is intentional and explicitly marked.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.eval_source_candidate_ranking import eligible_rows, image_digest  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402


def match_source_length(z, valid, n):
    """Deterministic rounded token subset; preserves order and no duplicates."""
    indices = valid[0].nonzero().flatten()
    length = int(indices.numel())
    if length == 0:
        raise ValueError("cannot length-match an empty source")
    if n >= length:
        return z, valid
    n = max(1, int(n))
    if n == 1:
        chosen = indices[:1]
    else:
        pos = torch.linspace(0, length - 1, n).round().long()
        pos = torch.unique(pos, sorted=True)
        if pos.numel() < n:
            present = set(pos.tolist())
            missing = [i for i in range(length) if i not in present]
            add = torch.tensor(missing[:n - pos.numel()], device=pos.device)
            pos = torch.sort(torch.cat([pos, add])).values
        chosen = indices[pos]
    new_z = z[:, chosen]
    new_valid = torch.ones((1, chosen.numel()), dtype=torch.bool, device=z.device)
    return new_z, new_valid


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("eval_pt")
    ap.add_argument("--output", required=True)
    ap.add_argument("--starts", default="0,128")
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, strict=False, eval_mode=True)
    model.eval()
    model.text_decoder.float()
    pad, mask = tok.pad_id, tok.mask_id
    images, text_ids, captions, _ = load_fixed_eval(args.eval_pt)
    text_ids = text_ids.long()
    digests = [image_digest(images[i]) for i in range(images.size(0))]
    dtype = next(model.image_online.parameters()).dtype

    def image_z(row):
        image = images[row].float().div(255.0).unsqueeze(0).to(device, dtype=dtype)
        z, valid = model.image_online(image)
        return z, valid

    def text_z(row):
        ids = text_ids[row:row + 1].to(device)
        valid = ids != pad
        z, _ = model.text_online(ids, pad_id=pad)
        return z, valid

    def decode(qz, ids, source_z, source_valid):
        valid = ids != pad
        read = model.txt_from_img(qz, source_z, q_valid=valid, source_valid=source_valid)
        loss, logits, ce_mask = text_reconstruction_loss(
            model.text_decoder, read, ids, pad, source_is_text=False,
            valid=None, loss_valid=valid, decoder_input_float=True)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite CE")
        return float(loss.detach().float().cpu()), read

    all_rows = []
    windows = {}
    for start in [int(x) for x in args.starts.split(",") if x]:
        name = f"w{start}"
        rows = []
        with torch.no_grad():
            window_rows = list(range(start, start + args.rows))
            for offset in range(args.rows):
                row = start + offset
                eligible = [j for j in eligible_rows(row, captions, digests)
                            if j in window_rows]
                if not eligible:
                    raise RuntimeError(f"no nonidentical other-text donor in window for row {row}")
                other = eligible[(offset * 7 + 3) % len(eligible)]
                ids = text_ids[row:row + 1].to(device)
                valid = ids != pad
                masked = ids.clone()
                masked[valid] = mask
                qz, _ = model.text_online(masked, pad_id=pad)
                img, iv = image_z(row)
                txt, tv = text_z(row)
                other_txt, other_tv = text_z(other)
                img_match, iv_match = match_source_length(img, iv, int(tv.sum()))
                zero = torch.zeros_like(img)
                conditions = {}
                sources = {
                    "image_own": (img, iv, False),
                    "image_length_matched": (img_match, iv_match, False),
                    "text_own_clean": (txt, tv, False),
                    "text_other": (other_txt, other_tv, False),
                    "zero": (zero, iv, False),
                }
                for cond, (sz, sv, _) in sources.items():
                    ce, read = decode(qz, ids, sz, sv)
                    conditions[cond] = {
                        "ce": ce, "source_tokens": int(sv.sum()),
                        "read_rms": float(read.float().square().mean().sqrt().cpu()),
                    }
                # C300 direct clean-text positive control. This is a different
                # decoder protocol (source_is_text=True) and is not compared as
                # an equal-path condition.
                direct, _, _ = text_reconstruction_loss(
                    model.text_decoder, txt, ids, pad, source_is_text=True,
                    valid=valid, loss_valid=valid, decoder_input_float=True)
                conditions["direct_clean_text"] = {
                    "ce": float(direct.detach().float().cpu()),
                    "source_tokens": int(tv.sum()), "read_rms": None,
                }
                rec = {"row": row, "other_row": other,
                       "n_targets": int(valid.sum()), "conditions": conditions}
                rows.append(rec)
                all_rows.append(rec)
                if (offset + 1) % 8 == 0:
                    print(f"{name} {offset + 1}/{args.rows}", flush=True)
        windows[name] = summarize(rows)
        print(name, json.dumps(windows[name], indent=2), flush=True)
    payload = {
        "schema": "c305-reader-text-source-oracle/v1",
        "ckpt": args.ckpt, "ckpt_step": blob.get("step"),
        "query": "all non-pad masked; CE all non-pad; fp32 decoder",
        "boundary": "Own clean text intentionally leaks target identity. Oracle pathway control only; not alignment, proposed inference input, MI or semantic proof. Length matching does not remove modality/position/distribution confounds.",
        "windows": windows, "records": all_rows,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", out)


def summarize(rows):
    names = list(rows[0]["conditions"])
    out = {"n": len(rows), "means": {}, "paired": {}}
    for name in names:
        vals = [r["conditions"][name]["ce"] for r in rows]
        out["means"][name] = sum(vals) / len(vals)
    for a, b in [("text_own_clean", "image_own"), ("text_own_clean", "text_other"),
                 ("image_length_matched", "image_own"), ("text_other", "image_own"),
                 ("zero", "image_own")]:
        delta = [r["conditions"][a]["ce"] - r["conditions"][b]["ce"] for r in rows]
        t = torch.tensor(delta, dtype=torch.float64)
        g = torch.Generator().manual_seed(305)
        draws = []
        for _ in range(5000):
            ix = torch.randint(0, len(t), (len(t),), generator=g)
            draws.append(float(t[ix].mean()))
        ci = torch.tensor(draws, dtype=torch.float64).quantile(
            torch.tensor([.025, .975], dtype=torch.float64)).tolist()
        out["paired"][f"{a}_minus_{b}"] = {
            "mean": float(t.mean()), "ci95": ci, "n": len(t),
            "positive_count": int((t > 0).sum()),
        }
    return out


if __name__ == "__main__":
    main()
