#!/usr/bin/env python3
"""Rank the correct image source among candidate sources by text-target CE.

For each query, every non-pad text token is replaced by mask.  The same query
activations and target ids are then paired with own and donor image sources.
Candidates are ranked by mean CE over all valid target positions.  This is a
read-only diagnostic of reader+decoder source selection, not raw pooled-Z
retrieval, a semantic-negative audit, MI, or a training intervention.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inference.run import load_checkpoint  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402

WORD_RE = re.compile(r"[A-Za-z]{3,}")
STOPWORDS = {
    "the", "and", "with", "this", "that", "from", "into", "over", "under",
    "after", "before", "while", "there", "their", "they", "them", "then",
    "than", "was", "were", "are", "is", "being", "been", "has", "have",
    "had", "his", "her", "hers", "its", "our", "your", "left", "right",
    "for", "on", "at",
    "in", "of", "to", "by", "as", "an", "or", "but", "not", "two", "three",
    "some", "more", "very", "next", "front", "back", "side",
}


def content_words(caption: str) -> set[str]:
    return {w.lower() for w in WORD_RE.findall(str(caption))
            if w.lower() not in STOPWORDS}


def normalized_caption(caption: str) -> str:
    return " ".join(str(caption).lower().split())


def image_digest(image: torch.Tensor) -> str:
    """Exact uint8 tensor bytes; this is not a near-duplicate image hash."""
    return hashlib.sha256(image.detach().cpu().to(torch.uint8).contiguous().numpy().tobytes()).hexdigest()


def eligible_rows(query: int, captions, digests) -> list[int]:
    caption = normalized_caption(captions[query])
    digest = digests[query]
    return [j for j in range(len(captions)) if j != query
            and digests[j] != digest
            and normalized_caption(captions[j]) != caption]


def choose_random(eligible: list[int], k: int, seed: int) -> list[int]:
    if k > len(eligible):
        raise ValueError(f"need {k} donors, only {len(eligible)} eligible")
    rng = random.Random(seed)
    return sorted(rng.sample(eligible, k))


def lexical_similarity(query_words: set[str], caption: str) -> tuple[float, int]:
    words = content_words(caption)
    if not query_words or not words:
        return 0.0, 0
    inter = len(query_words & words)
    union = len(query_words | words)
    # Jaccard is primary; overlap only resolves equal Jaccard values.
    return inter / union, inter


def choose_lexical(query: int, captions, eligible: list[int], k: int) -> list[int]:
    words = content_words(captions[query])
    ranked = sorted(eligible, key=lambda j: (
        -lexical_similarity(words, captions[j])[0],
        -lexical_similarity(words, captions[j])[1], j))
    return ranked[:k]


def own_rank(own_ce: float, donor_ces: list[float]) -> int:
    """Conservative 1-based rank: equal donor CE counts as ahead."""
    return 1 + sum(float(ce) <= own_ce for ce in donor_ces)


def strict_own_rank(own_ce: float, donor_ces: list[float]) -> int:
    """Competition rank: only strictly better donors are ahead."""
    return 1 + sum(float(ce) < own_ce for ce in donor_ces)


def tie_aware_scores(own_ce: float, donor_ces: list[float]) -> dict:
    """Expected scores under uniformly random ordering of exactly tied CE values.

    If k candidates share the best CE, own receives top1 credit 1/k.  MRR is
    averaged over the possible ranks within own's exact tie group.
    """
    better = sum(float(ce) < own_ce for ce in donor_ces)
    equal = sum(float(ce) == own_ce for ce in donor_ces)
    first = better + 1
    last = first + equal
    reciprocal = [1.0 / rank for rank in range(first, last + 1)]
    return {
        "tie_top1": (1.0 / (equal + 1)) if better == 0 else 0.0,
        "tie_mrr": float(sum(reciprocal) / len(reciprocal)),
        "tie_group_size_including_own": equal + 1,
    }


def summarize_records(records: list[dict], method: str, bootstrap: int, seed: int) -> dict:
    ranks = np.asarray([r["methods"][method]["rank"] for r in records], dtype=np.float64)
    own = np.asarray([r["own_ce"] for r in records], dtype=np.float64)
    best = np.asarray([r["methods"][method]["best_donor_ce"] for r in records], dtype=np.float64)
    mean_donor = np.asarray([
        np.mean([d["ce"] for d in r["methods"][method]["donors"]])
        for r in records], dtype=np.float64)
    delta = own - best  # includes winner's curse; not a test of own inferiority
    mean_delta = own - mean_donor
    rng = np.random.default_rng(seed)
    draws = []
    if bootstrap > 0 and len(records):
        for _ in range(int(bootstrap)):
            ix = rng.integers(0, len(records), len(records))
            draws.append((float((ranks[ix] == 1).mean()),
                          float((1.0 / ranks[ix]).mean()),
                          float(delta[ix].mean()),
                          float(mean_delta[ix].mean())))
    out = {
        "n": len(records),
        "top1": float((ranks == 1).mean()) if len(ranks) else None,
        "mrr": float((1.0 / ranks).mean()) if len(ranks) else None,
        "mean_rank_1based": float(ranks.mean()) if len(ranks) else None,
        "own_ce_mean": float(own.mean()) if len(records) else None,
        "best_donor_ce_mean": float(best.mean()) if len(records) else None,
        "own_minus_best_donor_ce_mean": float(delta.mean()) if len(records) else None,
        "mean_donor_ce_mean": float(mean_donor.mean()) if len(records) else None,
        "own_minus_mean_donor_ce_mean": float(mean_delta.mean()) if len(records) else None,
        "own_better_than_mean_donor_count": int((mean_delta < 0).sum()),
        "own_better_than_best_donor_count": int((delta < 0).sum()),
        "own_equal_best_donor_count": int((delta == 0).sum()),
        "strict_top1": float(np.asarray([
            r["methods"][method]["strict_rank"] == 1 for r in records]).mean()) if records else None,
        "strict_mrr": float(np.mean([
            1.0 / r["methods"][method]["strict_rank"] for r in records])) if records else None,
        "tie_aware_top1": float(np.mean([
            r["methods"][method]["tie_top1"] for r in records])) if records else None,
        "tie_aware_mrr": float(np.mean([
            r["methods"][method]["tie_mrr"] for r in records])) if records else None,
        "any_equal_donor_count": int(sum(
            r["methods"][method]["n_equal_donors"] > 0 for r in records)),
        "mean_equal_donors_when_any": float(np.mean([
            r["methods"][method]["n_equal_donors"] for r in records
            if r["methods"][method]["n_equal_donors"] > 0])) if any(
                r["methods"][method]["n_equal_donors"] > 0 for r in records) else 0.0,
    }
    if draws:
        a = np.asarray(draws)
        out["bootstrap95"] = {
            "top1": np.quantile(a[:, 0], [.025, .975]).tolist(),
            "mrr": np.quantile(a[:, 1], [.025, .975]).tolist(),
            "own_minus_best_donor_ce": np.quantile(a[:, 2], [.025, .975]).tolist(),
            "own_minus_mean_donor_ce": np.quantile(a[:, 3], [.025, .975]).tolist(),
            "draws": int(bootstrap),
            "seed": int(seed),
            "unit": "query row; not proof of independent image identity",
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("eval_pt")
    ap.add_argument("--output", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--queries", type=int, default=64)
    ap.add_argument("--candidates", type=int, default=16,
                    help="total sources including own")
    ap.add_argument("--methods", default="random,lexical")
    ap.add_argument("--seed", type=int, default=289)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--source-kind", choices=("image", "text_oracle", "clean_text_direct"),
                    default="image",
                    help="image=normal visual source; text_oracle=clean text Z through image reader; "
                         "clean_text_direct=clean caption Z straight to decoder positive control")
    ap.add_argument("--generation-point", choices=("reader", "predictor"), default="reader",
                    help="reader=legacy txt_from_img output; predictor=apply shared predictor "
                         "before decoder (C302 same-point generation); ignored by clean_text_direct")
    args = ap.parse_args(argv)
    if args.start < 0 or args.queries <= 0 or args.candidates < 2:
        raise SystemExit("require start>=0, queries>0, candidates>=2")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if any(m not in ("random", "lexical") for m in methods) or not methods:
        raise SystemExit("methods must be a nonempty subset of random,lexical")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    if device.type == "cpu":
        model.float()
    model.eval()
    # Score the large-vocabulary CE in fp32.  Encoder/reader stay in their
    # loaded CUDA dtype; only decoder weights and its input are promoted.
    model.text_decoder.float()
    pad_id, mask_id = tokenizer.pad_id, tokenizer.mask_id
    blob = torch.load(args.eval_pt, map_location="cpu", weights_only=False)
    images = blob["images"]
    text_ids = blob["text_ids"].long()
    captions = list(blob.get("captions") or [""] * len(images))
    n = len(images)
    if len(text_ids) != n or len(captions) != n:
        raise SystemExit("eval images/text_ids/captions length mismatch")
    if args.start + args.queries > n:
        raise SystemExit(f"query range exceeds archive n={n}")
    if text_ids.size(1) > cfg.text_len:
        raise SystemExit("text_ids longer than checkpoint cfg.text_len")

    digests = [image_digest(images[i]) for i in range(n)]
    donor_k = args.candidates - 1
    image_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def image_z(j: int):
        if j in image_cache:
            return image_cache[j]
        if args.source_kind in ("text_oracle", "clean_text_direct"):
            ids_j = text_ids[j:j + 1].to(device)
            with torch.no_grad():
                z, valid = model.text_online(ids_j, pad_id=pad_id)
        else:
            image = images[j:j + 1].float().div(255.0).to(device)
            if device.type == "cuda":
                image = image.to(dtype=next(model.image_online.parameters()).dtype)
            with torch.no_grad():
                z, valid = model.image_online(image)
        cached = (z, valid)
        # Candidate rows repeat across queries/methods.  Keeping one short
        # sequence per donor avoids repeated frozen-vision forwards; bound the
        # cache to the current 512-row archive to avoid unbounded growth.
        if len(image_cache) < max(args.candidates * 8, 512):
            image_cache[j] = cached
        return cached

    def ce_for(query_ids, query_z, source_j: int) -> float:
        source_z, source_valid = image_z(source_j)
        if args.source_kind == "clean_text_direct":
            z = source_z
        else:
            z = model.txt_from_img(query_z, source_z, q_valid=query_ids != pad_id,
                                   source_valid=source_valid)
            if args.generation_point == "predictor":
                z = model.predictor(z)
        loss, _, _ = text_reconstruction_loss(
            model.text_decoder, z, query_ids, pad_id, source_is_text=False,
            valid=None, loss_valid=query_ids != pad_id,
            decoder_input_float=True)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite CE for source row {source_j}")
        return float(loss.detach().float().cpu())

    records = []
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for q in range(args.start, args.start + args.queries):
            ids = text_ids[q:q + 1].to(device)
            valid = ids != pad_id
            if not bool(valid.any()):
                raise SystemExit(f"query row {q} has no valid target")
            masked = ids.clone()
            masked[valid] = mask_id
            query_z, _ = model.text_online(masked, pad_id=pad_id)
            own_ce = ce_for(ids, query_z, q)
            eligible = eligible_rows(q, captions, digests)
            row = {
                "query": q,
                "caption": captions[q],
                "n_target_tokens": int(valid.sum()),
                "own_ce": own_ce,
                "methods": {},
            }
            method_donors = {}
            for method in methods:
                if method == "random":
                    method_donors[method] = choose_random(
                        eligible, donor_k, args.seed + 1000003 * q)
                else:
                    method_donors[method] = choose_lexical(
                        q, captions, eligible, donor_k)
            all_donors = sorted({j for donors in method_donors.values() for j in donors})
            all_donor_ce = {j: ce_for(ids, query_z, j) for j in all_donors}
            for method, donors in method_donors.items():
                donor_ce = {j: all_donor_ce[j] for j in donors}
                values = list(donor_ce.values())
                rank = own_rank(own_ce, values)
                strict_rank = strict_own_rank(own_ce, values)
                tie_scores = tie_aware_scores(own_ce, values)
                best_j = min(donor_ce, key=donor_ce.get)
                row["methods"][method] = {
                    "donors": [{"row": j, "ce": donor_ce[j]} for j in donors],
                    "rank": rank,
                    "strict_rank": strict_rank,
                    "n_equal_donors": int(sum(ce == own_ce for ce in values)),
                    **tie_scores,
                    "mrr": 1.0 / rank,
                    "top1": rank == 1,
                    "best_donor_row": best_j,
                    "best_donor_ce": donor_ce[best_j],
                    "own_minus_best_donor_ce": own_ce - donor_ce[best_j],
                }
            records.append(row)
            if len(records) % 4 == 0 or q == args.start + args.queries - 1:
                print(f"[source-rank] {len(records)}/{args.queries} query={q} "
                      + " ".join(f"{m}_rank={row['methods'][m]['rank']}" for m in methods),
                      flush=True)
                payload = {
                    "schema": "source-candidate-ranking/v1",
                    "ckpt": args.ckpt, "eval_pt": args.eval_pt,
                    "start": args.start, "queries": args.queries,
                    "candidate_count": args.candidates, "seed": args.seed,
                    "generation_point": args.generation_point,
                    "target": "all valid ids != pad; all-nonpad query masked; decoder valid=None; "
                              f"generation_point={args.generation_point}",
                    "ranking": "ascending mean token CE; conservative ties count ahead of own",
                    "chance_top1": 1.0 / args.candidates,
                    "chance_mrr": sum(1.0 / r for r in range(1, args.candidates + 1)) / args.candidates,
                    "records": records,
                    "complete": len(records) == args.queries,
                }
                tmp = output.with_suffix(output.suffix + ".tmp")
                tmp.write_text(json.dumps(payload, indent=2) + "\n")
                tmp.replace(output)

    summary = {m: summarize_records(records, m, args.bootstrap,
                                    args.seed + 7919 + i)
               for i, m in enumerate(methods)}
    payload.update({
        "summary": summary,
        "boundary": "Correct-source CE ranking only; donors exclude exact duplicate images/captions but are not audited semantic negatives. Not raw Z retrieval, MI, causal word grounding, generation quality, or training benefit.",
    })
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
