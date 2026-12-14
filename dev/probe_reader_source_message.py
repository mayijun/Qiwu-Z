#!/usr/bin/env python3
"""Read-only source/message/logit attribution for txt_from_img.

Keeps query IDs, target IDs and positions fixed while replacing only the image
source.  Saves sequence and target-position evidence plus raw attention and
final reader vectors for later source/token readout probes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import text_content_mask  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from inference.run import load_checkpoint as load_inference_checkpoint  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402


def paired_bootstrap(rows, own_key, other_key, *, bootstrap=2000, seed=285):
    """Whole-sequence paired bootstrap; tokens are not independent units."""
    import numpy as np
    own = [float(r[own_key]) for r in rows]
    other = [float(r[other_key]) for r in rows]
    deltas = [b - a for a, b in zip(own, other)]
    n = len(deltas)
    out = {"n": n, "own_ce_mean": sum(own) / n,
           "other_ce_mean": sum(other) / n,
           "other_minus_own_mean": sum(deltas) / n,
           "other_worse_count": sum(x > 0 for x in deltas)}
    if bootstrap and n >= 2:
        rng = np.random.default_rng(seed)
        values = np.asarray(deltas)
        means = np.empty(int(bootstrap))
        for i in range(int(bootstrap)):
            means[i] = values[rng.integers(0, n, n)].mean()
        out["paired_bootstrap95"] = np.quantile(means, [.025, .975]).tolist()
    return out


def apply_query_mask(ids, content_mask, pad_id, mask_id, mode, loss_mask=None):
    """C260 query masking; target IDs/positions are never modified."""
    if mode not in ("content", "all_valid", "none"):
        raise ValueError(f"unknown query mask: {mode}")
    masked = ids.clone()
    if loss_mask is not None:
        masked[loss_mask] = mask_id
    if mode == "content":
        masked[content_mask] = mask_id
    elif mode == "all_valid":
        masked[ids != pad_id] = mask_id
    return masked


def sparse_top1(logits, target_ids):
    if target_ids.numel() == 0:
        return None
    if logits.ndim != 2 or logits.size(0) != target_ids.numel():
        raise ValueError("sparse logits/target row mismatch")
    return float((logits.argmax(-1) == target_ids).float().mean())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def queue_state(model):
    return {name: b.detach().cpu().clone() for name, b in model.named_buffers()
            if "queue" in name and name.endswith((".rows", ".ptr", ".size"))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--message-output", default=None)
    p.add_argument("--prior-global", default=None)
    p.add_argument("--prior-position", default=None)
    p.add_argument("--prior-globals", default=None,
                   help="comma-separated train-only prior files, one per window")
    p.add_argument("--prior-positions", default=None,
                   help="comma-separated train-only prior files, one per window")
    p.add_argument("--window-skips", default="0,128")
    p.add_argument("--samples-per-window", type=int, default=64)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=285)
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
    # C260 inference loader: online model bf16 on CUDA, EMA branches removed.
    model, cfg, tok = load_inference_checkpoint(args.ckpt, device)
    model.eval()
    # Only decoder scoring is fp32, matching C260 --decoder-fp32.
    model.text_decoder.float()
    model_dtype = next(model.image_online.parameters()).dtype
    images, ids_all, captions, meta = load_fixed_eval(args.eval_pt)
    reader = model.txt_from_img
    prior_global = (torch.load(args.prior_global, map_location="cpu", weights_only=False)
                    if args.prior_global else None)
    prior_position = (torch.load(args.prior_position, map_location="cpu", weights_only=False)
                      if args.prior_position else None)
    # Optional comma-separated prior files follow --window-skips order.
    prior_global_by_window = None
    prior_position_by_window = None
    if args.prior_globals:
        paths = args.prior_globals.split(",")
        skips = args.window_skips.split(",")
        if len(paths) != len(skips):
            raise SystemExit("--prior-globals must have one file per window")
        prior_global_by_window = {
            int(skip): torch.load(path, map_location="cpu", weights_only=False)
            for skip, path in zip(skips, paths)}
    if args.prior_positions:
        paths = args.prior_positions.split(",")
        skips = args.window_skips.split(",")
        if len(paths) != len(skips):
            raise SystemExit("--prior-positions must have one file per window")
        prior_position_by_window = {
            int(skip): torch.load(path, map_location="cpu", weights_only=False)
            for skip, path in zip(skips, paths)}

    result = {
        "schema": "c285-reader-source-message/v1",
        "ckpt_sha256": ckpt_sha,
        "eval_pt_sha256": sha256_file(args.eval_pt),
        "eval_meta": meta,
        "protocol": vars(args),
        "decoder_valid": False,
        "query": "content-masked; B=odd non-special content positions and >=4 content tokens",
        "windows": {},
        "boundary": "Source exchange/message/logit associations are not source-selection accuracy, MI, semantic negatives, causal decoder attribution or retrieval benefit.",
    }
    message_records = []

    for skip in [int(x) for x in args.window_skips.split(",") if x]:
        n = args.samples_per_window
        if skip < 0 or skip + n >= images.size(0):
            raise SystemExit(f"window {skip}+{n} outside eval archive")
        seq_rows, token_rows = [], []
        for offset in range(n):
            row = skip + offset
            other_row = row + 1
            image = images[row].float().div(255).unsqueeze(0).to(
                device=device, dtype=model_dtype)
            other_image = images[other_row].float().div(255).unsqueeze(0).to(
                device=device, dtype=model_dtype)
            ids = ids_all[row].long().unsqueeze(0).to(device)
            other_ids = ids_all[other_row].long().unsqueeze(0).to(device)
            del other_ids  # Only the next-row image is the donor source.
            pad_id = tok.pad_id
            valid = ids != pad_id
            content = text_content_mask(ids, tok, pad_id)
            content_ordinal = content.long().cumsum(1) - 1
            target_mask = content & (content_ordinal % 2 == 1) & (content.sum(1) >= 4)
            if int(target_mask.sum()) == 0:
                continue
            query_ids = apply_query_mask(ids, content, pad_id, tok.mask_id,
                                         "content", loss_mask=target_mask)
            queues_before = queue_state(model)
            with torch.no_grad():
                source_z, source_valid = model.image_online(image)
                other_z, other_valid = model.image_online(other_image)
                query_z, query_valid = model.text_online(query_ids, pad_id=pad_id)
                source_pool = (source_z * source_valid.unsqueeze(-1)).sum(1) / \
                    source_valid.sum(1).clamp_min(1).unsqueeze(-1)

                def run_condition(name, z, sv, zero=False):
                    raw_attention = {}
                    original_attend = reader._attend

                    def attend(*a, **kw):
                        h = original_attend(*a, **kw)
                        raw_attention["h"] = h.detach()
                        return torch.zeros_like(h) if zero else h

                    with mock.patch.object(reader, "_attend", side_effect=attend):
                        message = reader(query_z, z, q_valid=valid, source_valid=sv)
                    ce, logits, ce_mask = text_reconstruction_loss(
                        model.text_decoder, message, ids, pad_id,
                        source_is_text=False, valid=None,
                        loss_valid=target_mask, decoder_input_float=True)
                    target_ids = ids[ce_mask]
                    target_logits = logits.float().gather(
                        -1, target_ids.unsqueeze(-1)).squeeze(-1)
                    token_ce = F.cross_entropy(
                        logits.float(), target_ids, reduction="none")
                    positions = ce_mask[0].nonzero().flatten()
                    top1 = sparse_top1(logits.float(), target_ids)
                    return {
                        "name": name, "ce": float(ce), "top1": top1,
                        "target_logits": target_logits.cpu(),
                        "token_ce": token_ce.cpu(),
                        "positions": positions.cpu(),
                        "message": message.detach(),
                        "attention": raw_attention["h"].cpu(),
                    }

                conditions = {
                    "own": run_condition("own", source_z, source_valid),
                    "other": run_condition("other", other_z, other_valid),
                    "zero": run_condition("zero", source_z, source_valid, zero=True),
                }
                window_global = (prior_global_by_window[skip]
                                 if prior_global_by_window is not None else prior_global)
                window_position = (prior_position_by_window[skip]
                                   if prior_position_by_window is not None else prior_position)
                if window_global is not None:
                    conditions["global"] = run_condition(
                        "global", window_global["global"].to(device),
                        torch.ones(1, 1, dtype=torch.bool, device=device))
                if window_position is not None:
                    conditions["position"] = run_condition(
                        "position", window_position["position"].to(device),
                        window_position["position_valid"].to(device))
                queues_after = queue_state(model)
                if queues_after.keys() != queues_before.keys() or any(
                        not torch.equal(queues_after[key], before)
                        for key, before in queues_before.items()):
                    raise RuntimeError("persistent queue changed during reader probe")

            own = conditions["own"]
            positions = own["positions"]
            target_ids = ids[0, positions].cpu()
            seq = {"index": offset, "source_index": row,
                   "other_source_index": other_row,
                   "n_ce": int(target_ids.numel()),
                   "n_text": int(valid.sum()), "own": own["ce"],
                   "top1_own": own["top1"], "caption": captions[row] if row < len(captions) else ""}
            for name, cond in conditions.items():
                if name == "own":
                    continue
                if not torch.equal(cond["positions"], positions):
                    raise RuntimeError(f"target positions changed for {name}")
                seq[name] = cond["ce"]
                seq[f"delta_{name}_minus_own"] = cond["ce"] - own["ce"]
                seq[f"top1_{name}"] = cond["top1"]
                seq[f"target_logit_{name}_minus_own"] = float(
                    (cond["target_logits"] - own["target_logits"]).mean())
                seq[f"reader_attention_absdiff_{name}_vs_own"] = float(
                    (cond["attention"] - own["attention"]).abs().mean())
                seq[f"reader_message_absdiff_{name}_vs_own"] = float(
                    (cond["message"].cpu() - own["message"].cpu()).abs().mean())
            seq_rows.append(seq)

            for j, pos in enumerate(positions.tolist()):
                tr = {"window": f"skip{skip}", "index": offset,
                      "source_index": row, "position": int(pos),
                      "content_position": int(content_ordinal[0, pos]),
                      "token_id": int(ids[0, pos])}
                for name, cond in conditions.items():
                    tr[f"ce_{name}"] = float(cond["token_ce"][j])
                    tr[f"target_logit_{name}"] = float(cond["target_logits"][j])
                    if name != "own":
                        tr[f"ce_{name}_minus_own"] = float(
                            cond["token_ce"][j] - own["token_ce"][j])
                        tr[f"target_logit_{name}_minus_own"] = float(
                            cond["target_logits"][j] - own["target_logits"][j])
                token_rows.append(tr)
            # Compact feature archive: raw attention h and final z at target
            # positions, plus one pooled source vector per sequence.
            message_records.append({
                "window": f"skip{skip}", "index": offset, "row": row,
                "positions": positions, "token_ids": target_ids,
                "source_pool": source_pool[0].float().cpu(),
                **{f"h_{name}": cond["attention"][0, positions].float()
                   for name, cond in conditions.items()},
                **{f"z_{name}": cond["message"][0, positions].float().cpu()
                   for name, cond in conditions.items()},
            })
            if (offset + 1) % 16 == 0:
                print(f"[skip{skip}] {offset + 1}/{n}", flush=True)

        comparisons = {}
        for name in ("other", "zero", "position", "global"):
            if all(name in r for r in seq_rows):
                comparisons[name] = paired_bootstrap(
                    seq_rows, "own", name, bootstrap=args.bootstrap,
                    seed=args.seed + skip + len(name))
        result["windows"][f"skip{skip}"] = {
            "requested": n, "used": len(seq_rows),
            "records": seq_rows, "token_records": token_rows,
            "comparisons": comparisons,
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(output)
    if args.message_output:
        torch.save({"schema": "c285-reader-message-tokens/v1",
                    "records": message_records}, args.message_output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
