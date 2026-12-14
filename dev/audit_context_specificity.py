#!/usr/bin/env python
"""Read-only matched text-context specificity and decoder-use audit.

Fixed query/target positions are shared by clean, repeated encoding, row order
permutation, leave-one-row-out unigram replacement and matched donor spans.
For every arm we measure:

1. online predictor vs no-grad EMA target Q-role cosine distance;
2. text-context encoder -> text decoder CE at the always-masked query slots;
3. fixed clean image source -> txt_from_img -> text decoder query CE and
   reader-output movement against the clean arm.

This is not a semantic-equivalence test, MI estimate, memory-write gate or
training-benefit evidence.  No production loss, memory bank or checkpoint is
modified.  B=1 and an explicit eval archive are required.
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

from dev.common.ckpt import build_model, load_blob, step_of  # noqa: E402
from dev.common.context_interventions import (  # noqa: E402
    MODES, apply_text_intervention, build_unigram_pool, content_valid,
    image_byte_digest, without_current_ids_unigram,
)
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.common.query_roles import paired_bootstrap_delta  # noqa: E402
from dev.diag_residual_surprise import ContextBuilder, make_query_masks  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402


SCHEMA = "jepa-context-specificity-audit/v1"
PROTOCOL_REVISION = "r2-optional-all-valid-bernoulli"


def bernoulli_text_query(ids, pad_id, ratio, generator):
    """Exact mask_text random-selection semantics, without changing IDs."""
    selected = torch.rand(ids.shape, device=ids.device, generator=generator) < ratio
    return selected & (ids != int(pad_id))


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not (value == value and abs(value) != float("inf")):
        return None
    return value


def _ce_at_query(model, z, ids, pad_id, query, *, source_is_text, source_valid):
    """CE only at fixed query positions; query IDs are always masked upstream."""
    if source_is_text and source_valid is None:
        raise ValueError("text self-reconstruction requires explicit source valid")
    loss_sum, logits, ce_valid = text_reconstruction_loss(
        model.text_decoder, z, ids, pad_id,
        source_is_text=source_is_text, valid=source_valid, loss_valid=query,
        decoder_input_float=True)
    # text_reconstruction_loss returns logits only for ce_valid.  Verify the
    # selection contract before using its scalar; mean over exactly query.
    n = int(ce_valid.sum())
    if n != int(query.sum()):
        raise RuntimeError("query CE selection changed target positions")
    # text_reconstruction_loss returns the mean CE over selected positions.
    return float(loss_sum.detach().float()) * n, n, logits, ce_valid


def _content_ce_from_query_logits(logits, ids, ce_valid, query_content):
    """Reuse one query forward for the content-subset CE; empty subset is NA."""
    if ce_valid.shape != ids.shape or query_content.shape != ids.shape:
        raise ValueError("CE validity/content-query masks must match ids [B,L]")
    selected_content = query_content[ce_valid]
    n = int(selected_content.sum())
    if n == 0:
        return None, 0
    import torch.nn.functional as F
    token_ce = F.cross_entropy(
        logits.float(), ids[ce_valid], reduction="none")
    total = float(token_ce[selected_content].sum().detach())
    return total / n, n


def _reader_delta(z_reader, z_reader_clean, query):
    q = query.unsqueeze(-1)
    denom = float(q.sum()) * z_reader.shape[-1]
    if denom == 0:
        return None
    return float(((z_reader.float() - z_reader_clean.float()).square() * q).sum()
                 / denom)


def _pair_summary(records, base, perturbed, metric):
    base_by_id = {
        r["sample_id"]: r["arms"].get(base, {}).get(metric) for r in records}
    other_by_id = {
        r["sample_id"]: r["arms"].get(perturbed, {}).get(metric) for r in records}
    common = sorted(set(base_by_id) & set(other_by_id))
    clean = [base_by_id[i] for i in common]
    other = [other_by_id[i] for i in common]
    result = paired_bootstrap_delta(
        clean, other, seed=29417, replicates=2000,
        comparison=f"{perturbed}_minus_{base}", metric=metric)
    if result.get("valid"):
        result["sample_ids"] = [
            i for i, c, p in zip(common, clean, other)
            if c is not None and p is not None]
        result["excluded_sample_ids"] = sorted(
            set(base_by_id) - set(result["sample_ids"]))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--skip-samples", type=int, required=True)
    p.add_argument("--max-samples", type=int, default=32)
    p.add_argument("--query-ratio", type=float, default=0.5)
    p.add_argument("--query-protocol", choices=("content-fixed-ratio", "all-valid-bernoulli"),
                   default="content-fixed-ratio")
    p.add_argument("--seed", type=int, default=294)
    p.add_argument("--intervention-seed", type=int, default=307)
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--strict-load", action="store_true")
    args = p.parse_args(argv)
    if args.max_samples <= 0:
        p.error("--max-samples must be positive")
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    if not modes or any(x not in MODES for x in modes) or len(set(modes)) != len(modes):
        p.error(f"--modes must be a unique nonempty subset of {MODES}")
    if "clean" not in modes:
        p.error("clean arm is required as the paired baseline")
    # The clean reader tensor is the baseline for every subsequent arm.
    modes = ["clean"] + [mode for mode in modes if mode != "clean"]

    device = torch.device(args.device)
    images, ids_all, captions, _meta = load_fixed_eval(args.eval_pt)
    total = int(images.shape[0])
    if not 0 <= args.skip_samples < total:
        p.error("skip-samples out of range")
    end = min(total, args.skip_samples + args.max_samples)
    indices = list(range(args.skip_samples, end))
    ids_all = ids_all.long()

    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, strict=args.strict_load, eval_mode=True)
    if tok is None:
        raise RuntimeError("tokenizer_meta required")
    pad_id, mask_id = int(tok.pad_id), int(tok.mask_id)
    special_ids = tuple(getattr(cfg, "text_special_token_ids", ()) or ())
    if not special_ids:
        hf_special = getattr(getattr(tok, "tok", None), "all_special_ids", None)
        if hf_special:
            special_ids = tuple(int(x) for x in hf_special)
    content_all = content_valid(ids_all, pad_id, mask_id, special_ids)
    unigram = build_unigram_pool(
        ids_all, pad_id=pad_id, mask_id=mask_id, special_ids=special_ids)
    digests = [image_byte_digest(x) for x in images]

    ckpt_sha256 = _sha256_file(args.ckpt)
    eval_sha256 = _sha256_file(args.eval_pt)

    # CE is explicitly fp32 for small paired effects.  Encoder/reader retain
    # their loaded dtype; decoder weights/promotion match existing source audit.
    if device.type == "cuda":
        model.text_decoder.float()
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    records = []
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for row_index in indices:
            img = images[row_index:row_index + 1].float().to(device) / 255.0
            if device.type == "cuda":
                img = img.to(dtype=next(model.image_online.parameters()).dtype)
            ids = ids_all[row_index:row_index + 1].to(device)
            valid_i = torch.ones(1, int(cfg.n_patches), dtype=torch.bool, device=device)
            content_t = content_all[row_index:row_index + 1].to(device)
            text_valid = ids != pad_id
            # Image target validity follows the actual image encoder; all patches
            # are valid for the fixed eval image.  The legacy content protocol
            # excludes special IDs.  all-valid-bernoulli mirrors mask_text() and
            # the p0h all-mask CE target set, including BOS/EOS where selected.
            generator = torch.Generator(device=device).manual_seed(
                args.seed + row_index)
            query_i, query_t = make_query_masks(
                valid_i, content_t, ids, mask_id, args.query_ratio, generator)
            if args.query_protocol == "all-valid-bernoulli":
                query_t = bernoulli_text_query(
                    ids, pad_id, args.query_ratio, generator)
            valid_t = text_valid if args.query_protocol == "all-valid-bernoulli" else content_t
            if not bool(query_t.any()):
                raise RuntimeError(f"row {row_index} has no text query")
            query_content = query_t & content_t
            builder = ContextBuilder(
                ids, valid_i, valid_t, query_i, query_t, mask_id, pad_id,
                generator, "visible-fraction", context_mode="clean")
            image_mask, _txt_clean, _oracle, visible = builder.build(1.0)
            visible_t = visible[1] & content_all[row_index:row_index + 1].to(device)
            # Query and all non-visible content positions must be masked in every
            # arm; only keep_t differs by replacement values, never its mask.
            base_ctx = ids.clone()
            hidden = content_t & ~visible_t
            # Non-query special IDs are not hidden content; preserve them in
            # every ordinary arm.  Query specials are masked with Q itself.
            base_ctx[hidden | query_t] = mask_id

            target_t, target_valid = model.text_target(ids, pad_id=pad_id)
            target_t = target_t.float()
            image_z, image_valid = model.image_online(img)

            protected = ~visible_t
            row = {
                "sample_id": row_index,
                "caption": captions[row_index] if row_index < len(captions) else "",
                "n_valid_content": int(content_t.sum()),
                "n_valid_text": int(text_valid.sum()),
                "n_query": int(query_t.sum()),
                "n_query_content": int(query_content.sum()),
                "query_content_positions": [int(x) for x in torch.nonzero(
                    query_content[0], as_tuple=False).flatten().cpu().tolist()],
                "n_visible": int(visible_t.sum()),
                "n_hidden": int((hidden & ~query_t).sum()),
                "query_positions": [int(x) for x in torch.nonzero(
                    query_t[0], as_tuple=False).flatten().cpu().tolist()],
                "arms": {},
            }
            clean_reader = None
            for mode in modes:
                intervention_gen = torch.Generator(device="cpu").manual_seed(
                    args.intervention_seed + 1000003 * row_index)
                if mode == "train-all-mask":
                    ctx = ids.clone()
                    ctx[text_valid] = mask_id
                    info = {
                        "mode": mode, "row": row_index,
                        "n_visible": int(visible_t.sum()),
                        "changed_tokens": int(text_valid.sum()),
                        "visible_positions": [],
                        "masked_valid_positions": [
                            int(x) for x in torch.nonzero(
                                text_valid[0], as_tuple=False).flatten().cpu().tolist()],
                    }
                else:
                    try:
                        row_pool = unigram
                        if mode == "unigram-replace":
                            row_pool = without_current_ids_unigram(
                                unigram, ids[0], content_t[0])
                        # All ordinary arms share the same protected query,
                        # hidden and non-content special positions.
                        ctx, info = apply_text_intervention(
                            base_ctx, ids, visible_t, mask_id=mask_id,
                            mode=mode, row_index=row_index,
                            archive_ids=ids_all, archive_content=content_all,
                            captions=captions, unigram=row_pool,
                            generator=intervention_gen, digests=digests)
                    except ValueError as exc:
                        row["arms"][mode] = {"valid": False, "reason": str(exc)}
                        continue

                if ctx.shape != ids.shape:
                    raise RuntimeError(f"{mode} changed input shape")
                if mode != "train-all-mask" and not torch.equal(
                        ctx[protected], base_ctx[protected]):
                    raise RuntimeError(
                        f"{mode} changed query/hidden/pad/special positions")
                if not torch.equal(ctx[query_t], torch.full_like(
                        ctx[query_t], mask_id)):
                    raise RuntimeError(f"{mode} leaked an unmasked query ID")
                if mode == "train-all-mask" and not bool(
                        (ctx[text_valid] == mask_id).all()):
                    raise RuntimeError("train-all-mask left a valid token visible")
                # Identity-repeat deliberately performs a fresh encoder forward;
                # it is not an artificial zero difference from a cached tensor.
                z_t, _ = model.text_online(ctx, pad_id=pad_id)
                pred_t = model.predictor(z_t.float())
                energy = 1.0 - torch.nn.functional.cosine_similarity(
                    pred_t.float(), target_t, dim=-1)
                q_energy = float((energy * query_t).sum() / query_t.sum())
                all_content_energy = float(
                    (energy * content_t).sum() / content_t.sum())
                ce_sum, n_ce, logits, ce_valid = _ce_at_query(
                    model, z_t, ids, pad_id, query_t,
                    source_is_text=True, source_valid=text_valid)
                content_ce, n_content_ce = _content_ce_from_query_logits(
                    logits, ids, ce_valid, query_content)

                # Fixed clean image source; only text query/context changes.
                reader_z = model.txt_from_img(
                    z_t, image_z, q_valid=valid_t, source_valid=image_valid)
                cross_decoder_valid = bool(getattr(
                    cfg, "cross_text_decoder_valid", False))
                cross_content_ce, n_cross_content = (None, 0)
                cross_sum, n_cross, cross_logits, cross_ce_valid = _ce_at_query(
                    model, reader_z, ids, pad_id, query_t,
                    source_is_text=False,
                    source_valid=valid_t if cross_decoder_valid else None)
                cross_content_ce, n_cross_content = _content_ce_from_query_logits(
                    cross_logits, ids, cross_ce_valid, query_content)
                if mode == "clean":
                    clean_reader = reader_z.detach().clone()
                reader_mse = (0.0 if mode == "clean" and clean_reader is not None
                              else _reader_delta(reader_z, clean_reader, query_t))
                row["arms"][mode] = {
                    "valid": True,
                    "jePa_q_cosine_distance": q_energy,
                    "jepa_all_content_cosine_distance": all_content_energy,
                    "decoder_query_ce_sum": ce_sum,
                    "decoder_query_ce": ce_sum / n_ce,
                    "decoder_query_content_ce": content_ce,
                    "decoder_query_content_n": n_content_ce,
                    "cross_reader_query_ce_sum": cross_sum,
                    "cross_reader_query_ce": cross_sum / n_cross,
                    "cross_reader_query_content_ce": cross_content_ce,
                    "cross_reader_query_content_n": n_cross_content,
                    "reader_q_mse_minus_clean": reader_mse,
                    "intervention": info,
                    "target_unchanged": True,
                    "query_mask_unchanged": True,
                }

            # Input-contract checks compare arm token IDs outside visible slots.
            clean_info = row["arms"]["clean"].get("intervention", {})
            if clean_info.get("n_visible") != int(visible_t.sum()):
                raise RuntimeError("visible-slot accounting mismatch")
            records.append(row)
            print(f"[context-audit] row={row_index} q={row['n_query']} "
                  f"v={row['n_visible']} "
                  + " ".join(
                      f"{m}:{row['arms'][m].get('decoder_query_ce', 'NA') if row['arms'][m].get('valid') else 'UNAVAIL'}"
                      for m in modes), flush=True)
            payload = {
                "schema": SCHEMA,
                "ckpt": str(args.ckpt),
                "ckpt_sha256": ckpt_sha256,
                "eval_pt": str(args.eval_pt),
                "eval_sha256": eval_sha256,
                "step": step_of(blob),
                "protocol": {
                    "revision": PROTOCOL_REVISION,
                    "text_self_decoder": "source_is_text=True; valid=(ids != pad_id)",
                    "cross_decoder_valid": cross_decoder_valid,
                    "skip_samples": args.skip_samples,
                    "requested_end": end,
                    "batch_size": 1,
                    "levels": [1.0],
                    "query_ratio": args.query_ratio,
                    "seed": args.seed,
                    "intervention_seed": args.intervention_seed,
                    "query_protocol": args.query_protocol,
                    "query_selection": (
                        "Bernoulli(ratio) over ids!=pad, matching mask_text(); Q_all includes special"
                        if args.query_protocol == "all-valid-bernoulli"
                        else "uniform among content-valid positions"),
                    "content_subset_metric": "Q_content=Q_all intersect content-valid; empty per row is NA",
                    "train_all_mask_arm": "separate arm masks every ids!=pad position; not an ordinary context intervention",
                    "context": "visible-fraction=1 among non-query content; hidden content masked; non-query special IDs preserved except train-all-mask",
                    "targets": "original IDs at fixed query positions; never transformed",
                    "content_valid": "non-pad, non-native-mask, non-special IDs",
                    "special_ids": list(special_ids),
                    "unigram": "archive content counts with ALL current-caption IDs removed from support; forced different IDs",
                    "donor": "other row, different normalized caption and exact image bytes; closest full content length then seeded tie; contiguous content span",
                    "decoder_precision": "fp32 decoder head/CE; encoder/reader loaded dtype",
                    "cross_path": "fixed clean image Z -> txt_from_img -> text decoder at text query",
                    "training_path_difference": (
                        "Q_all and train-all-mask mirror the p0h all-mask CE target; ordinary arms still expose non-query content for the controlled context comparison"
                        if args.query_protocol == "all-valid-bernoulli"
                        else "content-only fixed-size query differs from p0h all-mask Bernoulli target"),
                    "bootstrap": "2000 sequence-level paired replicates, seed 29417; descriptive only",
                },
                "unigram_pool": {k: v for k, v in unigram.items()
                                 if k not in ("ids", "counts", "id_to_index")},
                "records": records,
                "complete": len(records) == len(indices),
            }
            tmp = output.with_suffix(output.suffix + ".tmp")
            tmp.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2) + "\n")
            tmp.replace(output)

    comparisons = {}
    metrics = (
        "jePa_q_cosine_distance", "decoder_query_ce",
        "decoder_query_content_ce", "cross_reader_query_ce",
        "cross_reader_query_content_ce",
    )
    for perturbed in modes:
        if perturbed == "clean":
            continue
        comparisons[perturbed] = {
            metric: _pair_summary(records, "clean", perturbed, metric)
            for metric in metrics
        }
    identity = {
        metric: _pair_summary(records, "clean", "identity-repeat", metric)
        for metric in metrics
    } if "identity-repeat" in modes else {}
    payload["comparisons"] = comparisons
    payload["identity_repeat"] = identity
    payload["boundary"] = (
        "Descriptive paired evidence only. Order shuffle and donor replacement "
        "are structure/content interventions, not calibrated semantic negatives. "
        "JEPA distance, decoder CE and reader movement are different readouts; "
        "none alone proves correct grounding, usable information in Z, memory "
        "utility, or training benefit. Small windows are not population estimates.")
    output.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(_jsonable({
        "n": len(records), "step": payload["step"],
        "comparisons": comparisons, "identity_repeat": identity,
    }), ensure_ascii=False, indent=2))
    print(f"JSON: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
