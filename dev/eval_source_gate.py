#!/usr/bin/env python3
"""Read-only source-dependence gate for the URGC generation stage (DEV §2.2.75).

Fixed dev subset taken from an exported ``eval_fixed_*.pt``.  For every query row
the same masked query and the same target ids are decoded against three image
sources through the identical reader path:

- ``own``: the row's own image Z;
- ``zero``: an all-zero source Z of the same shape (source information removed);
- ``shuffled``: the image Z of a pre-registered shuffled donor row of the subset.

The task loss is the text reconstruction CE at every valid (non-pad) target
position, computed from fp32 logits.  The ranking test asks whether ``own`` is
the best candidate among ``own`` plus ``--candidates - 1`` other sources, and
calibrates top1 against a permutation null that randomly relabels which
candidate is "own" per query, so the null keeps each candidate's CE scale.

Gate (pre-registered, applied independently to two disjoint windows):
1. effect: mean(CE_zero - CE_own) and mean(CE_shuffled - CE_own) both reach
   ``--min-effect-nats`` (default 0.05 nats/token);
2. ranking: observed top1 exceeds the permutation-null ``NULL_ALPHA`` quantile
   and the 1/K chance level.
The gate opens only when both windows pass.  Paired bootstrap intervals are
reported but are not part of the pre-registered decision rule.

Scope of the decision: this evaluator only asks whether the cross-modal source
is task-relevant at this checkpoint, subset, mask and decoder protocol.  It does
not measure generation quality, semantic alignment, MI, retrieval, or training
benefit, and it must never be differentiated through: no gradients, no
optimizer/EMA update, no weight or RNG-state write.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.eval_source_candidate_ranking import (  # noqa: E402
    eligible_rows,
    image_digest,
)
from inference.run import load_checkpoint  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402

# Pre-registered before the B arm was launched; a different value must be
# reported as a protocol change, not silently substituted.
MIN_EFFECT_NATS = 0.05
NULL_ALPHA = 0.975


def is_own_top1(own_ce: float, other_ces) -> bool:
    """Strict top1: a donor with equal CE is not beaten.

    Equality is the null case (no source information), so counting it as a win
    would let a collapsed reader pass the gate.
    """
    other = [float(c) for c in other_ces]
    if not other:
        raise ValueError("ranking needs at least one non-own candidate")
    return all(float(own_ce) < c for c in other)


def competition_rank(own_ce: float, other_ces) -> int:
    """1-based rank; only strictly better donors are placed ahead."""
    return 1 + sum(float(c) < float(own_ce) for c in other_ces)


def permutation_null_top1(ce_matrix, permutations: int, seed: int) -> dict:
    """Top1 distribution when the "own" label is randomly reassigned per query.

    ``ce_matrix`` is ``[n_queries, K]`` with column 0 the real own source.  Each
    permutation keeps every query's candidate CE multiset unchanged and only
    changes which candidate is claimed to be its own source, so it is the
    correct null for "own is the best candidate" at fixed per-candidate scale.
    """
    matrix = np.asarray(ce_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] < 2:
        raise ValueError("ce_matrix must be [n>=1, K>=2]")
    if not np.isfinite(matrix).all():
        raise ValueError("non-finite CE in the ranking matrix")
    n, k = matrix.shape

    def top1_with_claim(claim: np.ndarray) -> float:
        """Fraction of queries whose claimed candidate beats all the others."""
        values = matrix[np.arange(n), claim]
        masked = matrix.copy()
        masked[np.arange(n), claim] = np.inf
        return float((values < masked.min(axis=1)).mean())

    observed = top1_with_claim(np.zeros(n, dtype=np.int64))
    rng = np.random.default_rng(seed)
    draws = np.empty(max(1, int(permutations)), dtype=np.float64)
    for i in range(draws.size):
        draws[i] = top1_with_claim(rng.integers(0, k, size=n))
    return {
        "observed_top1": observed,
        "null_mean_top1": float(draws.mean()),
        "null_q": float(np.quantile(draws, NULL_ALPHA)),
        "null_alpha": NULL_ALPHA,
        "permutations": int(draws.size),
        "seed": int(seed),
        "chance_top1": 1.0 / float(k),
    }


def paired_delta(values_a, values_b, bootstrap: int, seed: int) -> dict:
    """Mean of ``b - a`` with a percentile paired bootstrap interval."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("paired delta needs equal non-empty arrays")
    delta = b - a
    out = {
        "n": int(delta.size),
        "mean": float(delta.mean()),
        "median": float(np.median(delta)),
        "positive_count": int((delta > 0).sum()),
        "negative_count": int((delta < 0).sum()),
        "ci95": None,
    }
    if int(bootstrap) > 0 and delta.size > 1:
        rng = np.random.default_rng(seed)
        draws = np.empty(int(bootstrap), dtype=np.float64)
        for i in range(draws.size):
            draws[i] = delta[rng.integers(0, delta.size, delta.size)].mean()
        out["ci95"] = [float(np.quantile(draws, 0.025)),
                       float(np.quantile(draws, 0.975))]
        out["bootstrap_draws"] = int(draws.size)
        out["bootstrap_seed"] = int(seed)
        out["bootstrap_unit"] = "query row within this fixed window"
    return out


def window_gate(records, min_effect: float, bootstrap: int, seed: int) -> dict:
    """Per-window metrics, criteria, and the pre-registered pass flag."""
    if not records:
        raise ValueError("window has no records")
    own = [r["own_ce"] for r in records]
    zero = [r["zero_ce"] for r in records]
    shuffled = [r["shuffled_ce"] for r in records]
    ce_matrix = np.asarray(
        [[r["own_ce"]] + [d["ce"] for d in r["donors"]] for r in records],
        dtype=np.float64)
    ranking = permutation_null_top1(ce_matrix, permutations=1000, seed=seed)
    ranks = np.asarray(
        [competition_rank(r["own_ce"], [d["ce"] for d in r["donors"]])
         for r in records], dtype=np.float64)
    ranking["mean_rank_1based"] = float(ranks.mean())
    ranking["mrr"] = float((1.0 / ranks).mean())
    ranking["candidate_count"] = int(ce_matrix.shape[1])

    delta_zero = paired_delta(own, zero, bootstrap, seed + 1)
    delta_shuffled = paired_delta(own, shuffled, bootstrap, seed + 2)
    effect = (delta_zero["mean"] >= min_effect
              and delta_shuffled["mean"] >= min_effect)
    rank_pass = (ranking["observed_top1"] > ranking["null_q"]
                 and ranking["observed_top1"] > ranking["chance_top1"])
    return {
        "n": len(records),
        "own_ce_mean": float(np.mean(own)),
        "zero_ce_mean": float(np.mean(zero)),
        "shuffled_ce_mean": float(np.mean(shuffled)),
        "zero_minus_own": delta_zero,
        "shuffled_minus_own": delta_shuffled,
        "ranking": ranking,
        "criteria": {
            "min_effect_nats": float(min_effect),
            "effect_pass": bool(effect),
            "ranking_pass": bool(rank_pass),
            "direction_positive": bool(
                delta_zero["mean"] > 0.0 and delta_shuffled["mean"] > 0.0
                and ranking["observed_top1"] > ranking["chance_top1"]),
        },
        "passed": bool(effect and rank_pass),
    }


def decide_gate(windows: dict) -> dict:
    """Gate opens only when every pre-registered window passes."""
    if not windows:
        raise ValueError("gate needs at least one window")
    passed = all(bool(w["passed"]) for w in windows.values())
    return {
        "source_gate": passed,
        "windows_passed": {name: bool(w["passed"]) for name, w in windows.items()},
        "direction_consistent": all(
            bool(w["criteria"]["direction_positive"]) for w in windows.values()),
        "n_windows": len(windows),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("eval_pt")
    ap.add_argument("--output", required=True)
    ap.add_argument("--window-a-start", type=int, default=0)
    ap.add_argument("--window-b-start", type=int, default=128)
    ap.add_argument("--rows", type=int, default=32,
                    help="每窗口固定行数；两窗口必须不重叠")
    ap.add_argument("--candidates", type=int, default=6,
                    help="own + (candidates-1) 条非 own source（含 shuffled）")
    ap.add_argument("--min-effect-nats", type=float, default=MIN_EFFECT_NATS)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    if args.rows <= 0 or args.candidates < 3:
        raise SystemExit("require rows>0 and candidates>=3")
    if args.min_effect_nats <= 0:
        raise SystemExit("min effect must be positive")
    a_rows = list(range(args.window_a_start, args.window_a_start + args.rows))
    b_rows = list(range(args.window_b_start, args.window_b_start + args.rows))
    if set(a_rows) & set(b_rows):
        raise SystemExit("the two gate windows must be disjoint")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    if device.type == "cpu":
        model.float()
    model.eval()
    model.text_decoder.float()
    pad_id, mask_id = tokenizer.pad_id, tokenizer.mask_id
    images, text_ids, captions, meta = load_fixed_eval(args.eval_pt)
    text_ids = text_ids.long()
    n_archive = int(images.size(0))
    if len(captions) != n_archive:
        raise SystemExit("eval captions/images length mismatch")
    if max(a_rows + b_rows) >= n_archive:
        raise SystemExit(f"window rows exceed archive n={n_archive}")
    if text_ids.size(1) > cfg.text_len:
        raise SystemExit("text_ids longer than checkpoint cfg.text_len")
    if not captions:
        raise SystemExit("gate needs captions to exclude duplicate eval pairs")

    subset = a_rows + b_rows
    digests = [image_digest(images[i]) for i in range(n_archive)]
    param_dtype = next(model.image_online.parameters()).dtype

    def encode_image(row: int):
        image = images[row].float().div(255.0).unsqueeze(0).to(device)
        with torch.no_grad():
            z, valid = model.image_online(image.to(dtype=param_dtype))
        return z, valid

    source_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for row in subset:
        source_cache[row] = encode_image(row)

    def ce_for(query_ids, query_z, source_z, source_valid) -> float:
        z = model.txt_from_img(query_z, source_z, q_valid=query_ids != pad_id,
                               source_valid=source_valid)
        loss, _logits, _mask = text_reconstruction_loss(
            model.text_decoder, z, query_ids, pad_id, source_is_text=False,
            valid=None, loss_valid=query_ids != pad_id, decoder_input_float=True)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite gate CE")
        return float(loss.detach().float().cpu())

    def donor_rows(query: int) -> list[int]:
        eligible = [j for j in eligible_rows(query, captions, digests) if j in source_cache]
        k = args.candidates - 1
        if len(eligible) < k:
            raise SystemExit(
                f"row {query}: need {k} eligible donors, have {len(eligible)}; "
                "widen --rows or lower --candidates")
        return random.Random(args.seed + 1000003 * query).sample(eligible, k)

    records: dict[str, list[dict]] = {"window_a": [], "window_b": []}
    order = [("window_a", q) for q in a_rows] + [("window_b", q) for q in b_rows]
    with torch.no_grad():
        for index, (window, query) in enumerate(order):
            ids = text_ids[query:query + 1].to(device)
            valid = ids != pad_id
            if not bool(valid.any()):
                raise SystemExit(f"query row {query} has no valid target")
            masked = ids.clone()
            masked[valid] = mask_id
            query_z, _ = model.text_online(masked, pad_id=pad_id)
            own_z, own_valid = source_cache[query]
            zero_z = torch.zeros_like(own_z)
            donors = donor_rows(query)
            shuffled_z, shuffled_valid = source_cache[donors[0]]
            record = {
                "query": query,
                "n_target_tokens": int(valid.sum()),
                "own_ce": ce_for(ids, query_z, own_z, own_valid),
                "zero_ce": ce_for(ids, query_z, zero_z, own_valid),
                "shuffled_ce": ce_for(ids, query_z, shuffled_z, shuffled_valid),
                "shuffled_row": donors[0],
                "donors": [],
            }
            for donor in donors:
                donor_z, donor_valid = source_cache[donor]
                record["donors"].append(
                    {"row": donor, "ce": ce_for(ids, query_z, donor_z, donor_valid)})
            records[window].append(record)
            if (index + 1) % 8 == 0 or index + 1 == len(order):
                print(f"[source-gate] {index + 1}/{len(order)} row={query} "
                      f"own={record['own_ce']:.4f} zero={record['zero_ce']:.4f} "
                      f"shuffled={record['shuffled_ce']:.4f}", flush=True)

    windows = {
        name: window_gate(rows, args.min_effect_nats, args.bootstrap,
                          args.seed + 101 * (i + 1))
        for i, (name, rows) in enumerate(records.items())
    }
    decision = decide_gate(windows)
    payload = {
        "schema": "source-gate/v1",
        "ckpt": args.ckpt,
        "eval_pt": args.eval_pt,
        "eval_pt_sha256": hashlib.sha256(Path(args.eval_pt).read_bytes()).hexdigest(),
        "eval_meta": meta,
        "windows": {
            "window_a": {"start": args.window_a_start, "rows": args.rows},
            "window_b": {"start": args.window_b_start, "rows": args.rows},
        },
        "protocol": {
            "query": "all valid (non-pad) ids replaced by mask_id; CE over all non-pad targets",
            "decoder": "text_reconstruction_loss with valid=None (historical training path), fp32 logits",
            "source": "online image Z; zero=all-zero same-shape latent; shuffled=donor row image Z",
            "ranking": "strict own top1; permutation null relabels which candidate is own",
            "min_effect_nats": float(args.min_effect_nats),
            "null_alpha": NULL_ALPHA,
            "candidates": args.candidates,
            "seed": args.seed,
        },
        "decision": decision,
        "results": windows,
        "records": records,
        "boundary": (
            "Read-only source-dependence check at one checkpoint, one fixed eval "
            "subset, one mask and one decoder protocol. It does not measure "
            "generation quality, semantic alignment, MI, retrieval, decoder "
            "causality or training benefit, and the zero source is an "
            "off-manifold null rather than a trained baseline. Intervals are "
            "descriptive over these fixed rows; tokens are nested in sequences."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(output)
    print(json.dumps({"decision": decision,
                      "window_a": {k: v for k, v in windows["window_a"].items() if k != "ranking"},
                      "window_b": {k: v for k, v in windows["window_b"].items() if k != "ranking"}},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
