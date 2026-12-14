#!/usr/bin/env python
"""C290: scale actual reader-output donor delta and matched random directions.

Read-only.  The same query/target positions are decoded for own, other,
delta4/16 and norm-matched random4/16 messages.  No weights, optimizer state,
memory queues or checkpoint are modified.  This is an activation sensitivity
probe, not a semantic intervention or a proposed training loss.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from dev.probe_reader_source_message import (
        apply_query_mask,
        load_fixed_eval,
        queue_state,
        sha256_file,
        sparse_top1,
        text_content_mask,
    )
except ModuleNotFoundError:
    # Remote isolated probe directory may contain this helper beside the
    # script without a full dev/ package.  Prefer the repository package when
    # available, but do not require a full source-tree sync for read-only use.
    import importlib.util
    _helper_path = Path(__file__).with_name("probe_reader_source_message.py")
    _spec = importlib.util.spec_from_file_location("c290_reader_source_message", _helper_path)
    _helper = importlib.util.module_from_spec(_spec)
    assert _spec.loader is not None
    _spec.loader.exec_module(_helper)
    apply_query_mask = _helper.apply_query_mask
    load_fixed_eval = _helper.load_fixed_eval
    queue_state = _helper.queue_state
    sha256_file = _helper.sha256_file
    sparse_top1 = _helper.sparse_top1
    text_content_mask = _helper.text_content_mask
from inference.run import load_checkpoint as load_inference_checkpoint
from training.losses import text_reconstruction_loss


def matched_random_direction(delta: torch.Tensor, seed: int) -> torch.Tensor:
    """Gaussian direction with exactly the same total Frobenius norm as delta."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    eps = torch.randn(delta.shape, generator=gen, dtype=torch.float32)
    eps = eps.to(device=delta.device, dtype=delta.dtype)
    if float(delta.norm()) == 0.0:
        return torch.zeros_like(delta)
    return eps * (delta.norm() / eps.norm().clamp_min(1e-12))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--window-skips", default="0,128")
    p.add_argument("--samples-per-window", type=int, default=32)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=290)
    p.add_argument("--allow-gpu-memory-mib", type=int, default=12000)
    p.add_argument("--expected-ckpt-sha256", default=None)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    free, total = torch.cuda.mem_get_info()
    used = (total - free) / 2**20
    if used > args.allow_gpu_memory_mib:
        raise SystemExit(f"REFUSE_GPU_BUSY used_MiB={used:.0f}")
    ckpt_sha = sha256_file(args.ckpt)
    if args.expected_ckpt_sha256 and ckpt_sha != args.expected_ckpt_sha256:
        raise SystemExit("checkpoint SHA mismatch")
    device = torch.device("cuda")
    model, _cfg, tok = load_inference_checkpoint(args.ckpt, device)
    model.eval()
    model.text_decoder.float()
    model_dtype = next(model.image_online.parameters()).dtype
    images, ids_all, _captions, meta = load_fixed_eval(args.eval_pt)
    reader = model.txt_from_img
    result = {
        "schema": "c290-reader-delta-intervention/v1",
        "ckpt_sha256": ckpt_sha,
        "eval_pt_sha256": sha256_file(args.eval_pt),
        "eval_meta": meta,
        "protocol": vars(args),
        "conditions": ["own", "other", "delta4", "delta16", "random4", "random16"],
        "boundary": "Off-manifold activation sensitivity only; not source identity, "
                    "semantic causality, MI, raw-Z alignment or training benefit.",
        "windows": {},
    }

    for skip in [int(x) for x in args.window_skips.split(",") if x]:
        n = args.samples_per_window
        if skip < 0 or skip + n + 1 > images.size(0):
            raise SystemExit(f"window {skip}+{n}+donor outside eval archive")
        seq_rows, token_rows = [], []
        for offset in range(n):
            row = skip + offset
            other_row = row + 1
            image = images[row].float().div(255).unsqueeze(0).to(
                device=device, dtype=model_dtype)
            other_image = images[other_row].float().div(255).unsqueeze(0).to(
                device=device, dtype=model_dtype)
            ids = ids_all[row].long().unsqueeze(0).to(device)
            pad_id = tok.pad_id
            valid = ids != pad_id
            content = text_content_mask(ids, tok, pad_id)
            ordinal = content.long().cumsum(1) - 1
            target_mask = content & (ordinal % 2 == 1) & (content.sum(1) >= 4)
            if int(target_mask.sum()) == 0:
                continue
            query_ids = apply_query_mask(
                ids, content, pad_id, tok.mask_id, "content", loss_mask=target_mask)
            before = queue_state(model)
            with torch.no_grad():
                source_z, source_valid = model.image_online(image)
                other_z, other_valid = model.image_online(other_image)
                query_z, query_valid = model.text_online(query_ids, pad_id=pad_id)
                own = reader(query_z, source_z, q_valid=valid, source_valid=source_valid)
                other = reader(query_z, other_z, q_valid=valid, source_valid=other_valid)
                delta = other - own
                epsilon = matched_random_direction(
                    delta[0], args.seed + skip * 10000 + offset).unsqueeze(0)
                messages = {
                    "own": own,
                    "other": other,
                    "delta4": own + 4.0 * delta,
                    "delta16": own + 16.0 * delta,
                    "random4": own + 4.0 * epsilon,
                    "random16": own + 16.0 * epsilon,
                }
                base = None
                ce_mask = None
                positions = None
                target_ids = None
                for condition_name, message in messages.items():
                    ce, logits, mask = text_reconstruction_loss(
                        model.text_decoder, message, ids, pad_id,
                        source_is_text=False, valid=None,
                        loss_valid=target_mask, decoder_input_float=True)
                    if ce_mask is None:
                        ce_mask = mask
                        positions = ce_mask[0].nonzero().flatten()
                        target_ids = ids[0, positions]
                    elif not torch.equal(mask, ce_mask):
                        raise RuntimeError("target positions changed")
                    target_logits = logits.float().gather(
                        -1, target_ids.unsqueeze(-1)).squeeze(-1)
                    token_ce = F.cross_entropy(
                        logits.float(), target_ids, reduction="none")
                    condition_row = {
                        "name": condition_name,
                        "ce": float(ce),
                        "top1": sparse_top1(logits.float(), target_ids),
                        "target_logits": target_logits.cpu(),
                        "token_ce": token_ce.cpu(),
                    }
                    if condition_name == "own":
                        base = condition_row
                    target_logit_delta = (
                        target_logits - base["target_logits"].to(target_logits.device)
                        if base is not None else torch.zeros_like(target_logits))
                    seq_rows.append({
                        "window": f"skip{skip}", "index": offset, "row": row,
                        "condition": condition_name, "ce": condition_row["ce"],
                        "top1": condition_row["top1"],
                        "mean_target_logit_minus_own": float(target_logit_delta.mean()),
                        "mean_abs_target_logit_delta_own": float(target_logit_delta.abs().mean()),
                        "n_tokens": int(target_ids.numel()),
                        "delta_rms_from_own": 0.0 if condition_name == "own" else float(
                            (message - own).square().mean().sqrt()),
                    })
                    for j, pos in enumerate(positions.tolist()):
                        token_rows.append({
                            "window": f"skip{skip}", "index": offset,
                            "position": int(pos), "token_id": int(target_ids[j]),
                            "condition": condition_name,
                            "ce": float(condition_row["token_ce"][j]),
                            "target_logit": float(condition_row["target_logits"][j]),
                            "target_logit_minus_own": float(target_logit_delta[j]),
                        })
                # Store per-query paired condition vectors compactly after all
                # conditions have used the same target positions.
                for rec in seq_rows[-len(messages):]:
                    rec["own_ce"] = float(base["ce"])
                    rec["ce_minus_own"] = rec["ce"] - float(base["ce"])
            after = queue_state(model)
            if after.keys() != before.keys() or any(
                    not torch.equal(after[k], v) for k, v in before.items()):
                raise RuntimeError("persistent queue changed during intervention")
            if (offset + 1) % 8 == 0:
                print(f"[skip{skip}] {offset + 1}/{n}", flush=True)

        # Paired summaries use condition rows in blocks of six per query.
        conditions = result["conditions"]
        summaries = {}
        for name in conditions:
            rows = [r for r in seq_rows if r["condition"] == name]
            deltas = np.asarray([r["ce_minus_own"] for r in rows])
            top1 = np.asarray([r["top1"] for r in rows if r["top1"] is not None])
            summaries[name] = {
                "n": len(rows), "ce_mean": float(np.mean([r["ce"] for r in rows])),
                "ce_minus_own_mean": float(deltas.mean()),
                "ce_minus_own_abs_mean": float(np.abs(deltas).mean()),
                "target_logit_minus_own_mean": float(np.mean(
                    [r["mean_target_logit_minus_own"] for r in rows])),
                "target_logit_abs_delta_mean": float(np.mean(
                    [r["mean_abs_target_logit_delta_own"] for r in rows])),
                "top1_mean": float(top1.mean()) if top1.size else None,
                "message_delta_rms_mean": float(np.mean(
                    [r["delta_rms_from_own"] for r in rows])),
            }
            if name != "own" and len(deltas) >= 2:
                rng = np.random.default_rng(args.seed + skip + len(name))
                boots = np.asarray([
                    deltas[rng.integers(0, len(deltas), len(deltas))].mean()
                    for _ in range(args.bootstrap)])
                summaries[name]["ce_delta_ci95"] = np.quantile(
                    boots, [.025, .975]).tolist()
        result["windows"][f"skip{skip}"] = {
            "requested": n, "used_queries": len(seq_rows) // len(conditions),
            "summaries": summaries, "sequence_records": seq_rows,
            "token_records": token_rows,
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
