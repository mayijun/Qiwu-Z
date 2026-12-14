#!/usr/bin/env python
"""C261: optimize/evaluate a text decoder on frozen clean text encoder Z.

This is a diagnostic, not the production trainer.  It deliberately excludes
images, cross-modal readers, JEPA targets, EMA, memory statistics and encoder
updates.  The input manifest/eval/checkpoint and output paths are arguments;
no run-specific path is a default.

Example:
  python dev/fit_text_decoder_clean_z.py CKPT MANIFEST --output OUT.json \
    --train-rows 512 --fit-rows 400 --eval-pt EVAL.pt --eval-rows 128 \
    --steps 100 --grad-accum 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import text_content_mask  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402


def validate_cache_stage(blob, train_head, head_only_path=False):
    """Reject accidental final-Z/head-input cache mixing; old caches are final."""
    expected = "head_input" if (train_head or head_only_path) else "final_z"
    actual = blob.get("cache_stage", "final_z")
    if actual != expected:
        raise ValueError(f"cache stage {actual!r} != requested {expected!r}")
    return expected


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def content_target_mask(ids, tokenizer, pad_id):
    """All non-pad targets plus C260's odd non-special content subset."""
    valid = ids != pad_id
    content = text_content_mask(ids, tokenizer, pad_id)
    positions = content.to(torch.long).cumsum(1) - 1
    odd_content = content & (positions % 2 == 1) & (content.sum(1) >= 4).unsqueeze(1)
    return valid, odd_content


def score_rows(decoder, rows, pad_id, *, target="all", device="cuda", forward_z=None):
    """Sequence-macro CE/top1 over cached rows; tokens never count as queries."""
    decoder.eval()
    forward_z = forward_z or (lambda z, valid: z)
    records = []
    with torch.no_grad():
        for row in rows:
            z = row["z"].unsqueeze(0).to(device=device, dtype=torch.float32)
            ids = row["ids"].unsqueeze(0).to(device)
            valid = row["valid"].unsqueeze(0).to(device)
            z = forward_z(z, valid)
            target_mask = valid if target == "all" else row["odd"].unsqueeze(0).to(device)
            ce, logits, used = text_reconstruction_loss(
                decoder, z, ids, pad_id, source_is_text=True,
                valid=valid, loss_valid=target_mask, decoder_input_float=True)
            if int(used.sum()) == 0:
                continue
            targets = ids[used]
            top1 = (logits.float().argmax(-1) == targets).float().mean()
            records.append({
                "index": int(row["index"]), "n_targets": int(used.sum()),
                "ce": float(ce), "top1": float(top1),
            })
    return summarize_records(records)


def summarize_records(records):
    n = len(records)
    if n == 0:
        return {"n_sequences": 0, "valid": False}
    ntok = sum(r["n_targets"] for r in records)
    return {
        "n_sequences": n, "n_targets": ntok, "valid": True,
        "ce_sequence_macro": sum(r["ce"] for r in records) / n,
        "top1_sequence_macro": sum(r["top1"] for r in records) / n,
        "ce_token_weighted": sum(r["ce"] * r["n_targets"] for r in records) / max(ntok, 1),
        "top1_token_weighted": sum(r["top1"] * r["n_targets"] for r in records) / max(ntok, 1),
        "records": records,
    }


def paired_delta(before, after, *, bootstrap=2000, seed=261):
    """Paired sequence-level after-before CE difference."""
    b = {r["index"]: r for r in before["records"]}
    a = {r["index"]: r for r in after["records"]}
    indices = sorted(set(b) & set(a))
    deltas = [a[i]["ce"] - b[i]["ce"] for i in indices]
    out = {"n": len(indices), "after_minus_before_mean": sum(deltas) / max(len(deltas), 1)}
    if len(deltas) >= 2 and bootstrap > 0:
        import numpy as np
        values = np.asarray(deltas, dtype=np.float64)
        rng = np.random.default_rng(seed)
        means = np.asarray([
            values[rng.integers(0, len(values), len(values))].mean()
            for _ in range(int(bootstrap))])
        out["paired_bootstrap95"] = [float(x) for x in np.quantile(means, [0.025, 0.975])]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--output", required=True)
    ap.add_argument("--cache", help="optional CPU .pt cache; default beside output")
    ap.add_argument("--train-rows", type=int, default=512)
    ap.add_argument("--fit-rows", type=int, default=400)
    ap.add_argument("--score-fit-rows", type=int, default=64)
    ap.add_argument("--eval-pt")
    ap.add_argument("--eval-rows", type=int, default=128)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-seed", type=int, default=123)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--reuse-cache", action="store_true")
    ap.add_argument("--train-text-head", action="store_true",
                    help="C266: cache frozen h_head and train text_online.head with decoder; "
                         "shared core remains frozen and is reapplied after head")
    ap.add_argument("--head-only-path", action="store_true",
                    help="C267: train/score head(h)->decoder without frozen core; requires --train-text-head")
    ap.add_argument("--export-transfer", default=None,
                    help="C269: optional .pt path for before/after eval pooled features and small head state")
    ap.add_argument("--transfer-rows", type=int, default=0,
                    help="C269: number of fixed-eval rows to export; 0 uses --eval-rows. May exceed scored eval rows only when a separate transfer cache is supplied")
    args = ap.parse_args(argv)
    if args.fit_rows <= 0 or args.fit_rows >= args.train_rows:
        raise ValueError("require 0 < fit_rows < train_rows")
    if args.grad_accum <= 0 or args.steps < 0:
        raise ValueError("grad_accum must positive and steps nonnegative")
    if args.head_only_path and not (args.train_text_head or args.reuse_cache):
        raise ValueError("--head-only-path requires --train-text-head to build the head_input cache, "
                         "or --reuse-cache with a head_input cache when head is frozen")
    if not torch.cuda.is_available():
        raise SystemExit("this diagnostic currently requires CUDA")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    cache_path = Path(args.cache or Path(args.output).with_suffix(".cache.pt"))
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    pad_id = tokenizer.pad_id
    model.text_decoder.float()
    prefixes = ("text_decoder.",)
    if args.train_text_head:
        # Keep the head in checkpoint/model dtype so the frozen bf16 core and
        # its LayerNorm receive the same dtype as in the production forward.
        prefixes += ("text_online.head.",)
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(prefixes))
    trainable = [p for name, p in model.named_parameters()
                 if p.requires_grad and name.startswith(prefixes)]
    if not trainable:
        raise RuntimeError("selected text decoder/head has no trainable parameters")
    core = model.text_online.core if args.train_text_head else None
    if core is not None:
        core.eval()
        for p in core.parameters():
            if p.requires_grad:
                raise RuntimeError("text core must be frozen in C266")

    def encode_ids(ids, index, source):
        ids = torch.as_tensor(ids, dtype=torch.long).reshape(1, -1).to(device)
        valid, odd = content_target_mask(ids, tokenizer, pad_id)
        with torch.no_grad():
            if args.train_text_head:
                enc = model.text_online
                if enc.frontend_name != "siglip2_text":
                    x = enc.embedding(ids)
                    if enc.embed_proj is not None:
                        x = enc.embed_proj(x)
                    position_ids = (valid.long().cumsum(1) - 1).clamp_min(0)
                    pos = torch.nn.functional.embedding(position_ids, enc.pos_embed[0])
                    x = x + pos
                else:
                    x = enc.patch_embed(ids, valid)
                h = enc.frontend(x, valid=valid)
                if enc.head_norm is not None:
                    h = enc.head_norm(h, valid=valid)
                cache_z = h
                encoded_valid = valid
            else:
                cache_z, encoded_valid = model.text_online(ids, pad_id=pad_id)
        if not torch.equal(valid, encoded_valid):
            raise RuntimeError("encoder valid mask differs from ids != pad_id")
        return {
            "index": int(index), "source": source,
            "z": cache_z[0].detach().float().cpu(), "ids": ids[0].cpu(),
            "valid": valid[0].cpu(), "odd": odd[0].cpu(),
        }

    if args.reuse_cache and cache_path.is_file():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        expected_stage = validate_cache_stage(
            blob, args.train_text_head, args.head_only_path)
        train_rows = blob["train_rows"]
        eval_rows = blob["eval_rows"]
        if len(train_rows) < args.train_rows:
            raise ValueError("cache has fewer train rows than requested")
        # Prefix slicing preserves the exact same first rows when a sanity run
        # requests a smaller train/holdout split from a larger existing cache.
        train_rows = train_rows[:args.train_rows]
        eval_rows = eval_rows[:args.eval_rows]
    else:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        stream = mixture_iterator(
            manifest["train"], tokenizer, pad_id, cfg.text_len, cfg.image_size,
            seed=args.data_seed, shuffle_buffer=0, include_source=False, augment=False)
        train_rows = []
        for index in range(args.train_rows):
            _image, ids = next(stream)
            train_rows.append(encode_ids(ids, index, "train_stream"))
        eval_rows = []
        if args.eval_pt:
            images, text_ids, _captions, _meta = load_fixed_eval(args.eval_pt)
            for index in range(min(args.eval_rows, text_ids.size(0))):
                eval_rows.append(encode_ids(text_ids[index], index, "fixed_eval"))
        torch.save({
            "schema": "text-decoder-clean-z-cache/v1",
            "cache_stage": "head_input" if args.train_text_head else "final_z",
            "ckpt": str(args.ckpt), "ckpt_sha256": sha256_file(args.ckpt),
            "manifest": str(args.manifest), "eval_pt": args.eval_pt,
            "data_seed": args.data_seed, "train_rows": train_rows,
            "eval_rows": eval_rows,
        }, cache_path)

    fit = train_rows[:args.fit_rows]
    holdout = train_rows[args.fit_rows:]
    score_fit = fit[:args.score_fit_rows]
    fit_label = f"fit{len(score_fit)}"
    splits = {fit_label: score_fit, "train_holdout": holdout, "eval": eval_rows}

    core_dtype = next(core.parameters()).dtype if core is not None else None

    def final_z(h, valid):
        if not args.train_text_head and not args.head_only_path:
            return h
        z = model.text_online.head(h)
        if args.head_only_path:
            return z.float()
        if core_dtype is not None:
            z = z.to(core_dtype)
        return core(z, valid=valid)

    before = {
        name: {target: score_rows(model.text_decoder, rows, pad_id, target=target,
                                  device=device, forward_z=final_z)
               for target in ("all", "odd")}
        for name, rows in splits.items() if rows
    }
    transfer = None
    if args.export_transfer:
        if not args.head_only_path:
            raise ValueError("--export-transfer currently requires --head-only-path")
        eval_path = args.eval_pt
        if not eval_path:
            raise ValueError("--export-transfer requires --eval-pt for image features")
        transfer_count = args.transfer_rows or len(eval_rows)
        images, transfer_ids, _captions, _meta = load_fixed_eval(eval_path)
        transfer_eval_rows = []
        for index in range(min(transfer_count, transfer_ids.size(0))):
            if index < len(eval_rows):
                transfer_eval_rows.append(eval_rows[index])
            else:
                transfer_eval_rows.append(encode_ids(
                    transfer_ids[index], index, "fixed_eval_transfer_only"))
        image_means = []
        model.image_online.eval()
        image_dtype = next(model.image_online.parameters()).dtype
        with torch.no_grad():
            for index in range(len(transfer_eval_rows)):
                image = (images[index].float().div(255.0).unsqueeze(0)
                         .to(device=device, dtype=image_dtype))
                z, valid = model.image_online(image)
                w = valid.unsqueeze(-1).float()
                image_means.append(((z.float() * w).sum(1) /
                                    w.sum(1).clamp_min(1.0))[0].cpu())
        transfer = {
            "schema": "head-sft-crossmodal-transfer/v1",
            "image_final_mean": torch.stack(image_means),
            "image_source": "p0h image_online final; same fixed eval rows; no image training",
            "head_before": {k: v.detach().cpu().clone()
                            for k, v in model.text_online.head.state_dict().items()},
            "index": [r["index"] for r in transfer_eval_rows],
        }

        def text_pooled():
            values = []
            with torch.no_grad():
                for row in transfer_eval_rows:
                    h = row["z"].unsqueeze(0).to(device)
                    valid = row["valid"].unsqueeze(0).to(device)
                    z = model.text_online.head(h).float()
                    w = valid.unsqueeze(-1).float()
                    values.append(((z * w).sum(1) / w.sum(1).clamp_min(1.0))[0].cpu())
            return torch.stack(values)

        transfer["text_head_before_mean"] = text_pooled()

    before_head_only = None
    if args.train_text_head and not args.head_only_path:
        before_head_only = {
            name: score_rows(model.text_decoder, rows, pad_id, target="all",
                             device=device,
                             forward_z=lambda h, _v: model.text_online.head(h))
            for name, rows in splits.items() if rows
        }
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    order = list(range(len(fit)))
    rng = torch.Generator().manual_seed(args.seed)
    cursor = 0
    updates = []
    model.text_decoder.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        grad_norm = None
        for _micro in range(args.grad_accum):
            if cursor >= len(order):
                perm = torch.randperm(len(order), generator=rng).tolist()
                order = [fit[i]["index"] for i in perm]
                cursor = 0
            row = fit[order[cursor]]
            cursor += 1
            z = row["z"].unsqueeze(0).to(device)
            ids = row["ids"].unsqueeze(0).to(device)
            valid = row["valid"].unsqueeze(0).to(device)
            z = final_z(z, valid)
            loss, _logits, used = text_reconstruction_loss(
                model.text_decoder, z, ids, pad_id, source_is_text=True,
                valid=valid, loss_valid=valid, decoder_input_float=True)
            (loss / args.grad_accum).backward()
            loss_sum += float(loss.detach())
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == args.steps:
            updates.append({"step": step, "train_microbatch_ce": loss_sum / args.grad_accum,
                            "grad_norm": float(grad_norm)})
    model.text_decoder.eval()
    after = {
        name: {target: score_rows(model.text_decoder, rows, pad_id, target=target,
                                  device=device, forward_z=final_z)
               for target in ("all", "odd")}
        for name, rows in splits.items() if rows
    }
    after_head_only = None
    if args.train_text_head and not args.head_only_path:
        after_head_only = {
            name: score_rows(model.text_decoder, rows, pad_id, target="all",
                             device=device,
                             forward_z=lambda h, _v: model.text_online.head(h))
            for name, rows in splits.items() if rows
        }
    if transfer is not None:
        transfer["text_head_after_mean"] = text_pooled()
        transfer["head_after"] = {k: v.detach().cpu().clone()
                                  for k, v in model.text_online.head.state_dict().items()}
        transfer["config"] = {
            "ckpt": str(args.ckpt), "seed": args.seed, "steps": args.steps,
            "lr": args.lr, "train_rows": args.train_rows, "fit_rows": args.fit_rows,
            "eval_rows": len(eval_rows), "transfer_rows": len(transfer_eval_rows),
            "cache_sha256": sha256_file(cache_path),
        }
        torch.save(transfer, args.export_transfer)

    changes = {}
    seed_index = 0
    for name in before:
        changes[name] = {}
        for target in ("all", "odd"):
            changes[name][target] = paired_delta(
                before[name][target], after[name][target],
                bootstrap=args.bootstrap, seed=args.seed + seed_index)
            seed_index += 1
    report = {
        "schema": "text-decoder-clean-z-fit/v1",
        "ckpt": str(args.ckpt), "ckpt_sha256": sha256_file(args.ckpt),
        "manifest_sha256": sha256_file(args.manifest),
        "eval_pt_sha256": sha256_file(args.eval_pt) if args.eval_pt else None,
        "cache_sha256": sha256_file(cache_path), "cache": str(cache_path),
        "config": {"train_rows": args.train_rows, "fit_rows": args.fit_rows,
                   "holdout_rows": len(holdout), "eval_rows": len(eval_rows),
                   "steps": args.steps, "grad_accum": args.grad_accum,
                   "lr": args.lr, "seed": args.seed, "data_seed": args.data_seed,
                   "trainable": ("text_online.head + text_decoder; core/frontend frozen"
                                 if args.train_text_head else "text_decoder only"),
                   "cache_stage": "head_input" if (args.train_text_head or args.head_only_path) else "final_z",
                   "path": "head_only" if args.head_only_path else "frozen_core",
                   "precision": "fp32 decoder/cache/logits; head/core model dtype"},
        "updates": updates, "before": before, "after": after, "paired_changes": changes,
        "head_only_direct_decoder": (
            {"before": before_head_only, "after": after_head_only,
             "boundary": "Read-only head output directly to decoder; bypasses frozen core and is not a production path."}
            if args.train_text_head else None),
        "boundary": "Clean text Z includes answer tokens. This tests decoder optimization and token-information use, not cross-modal grounding, semantic alignment or generation quality. Train rows are likely consumed by p0h but exact ordering/exposure is not proven.",
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    summary = {
        "updates": updates[-3:],
        "before": {k: {t: {"ce": v["ce_sequence_macro"], "top1": v["top1_sequence_macro"]}
                          for t, v in tv.items()} for k, tv in before.items()},
        "after": {k: {t: {"ce": v["ce_sequence_macro"], "top1": v["top1_sequence_macro"]}
                         for t, v in tv.items()} for k, tv in after.items()},
        "changes": changes,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
