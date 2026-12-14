#!/usr/bin/env python
"""Multi-positive caption-concept retrieval for pooled image/text features.

The main ranking excludes the query's own paired image row.  Relevance is a
weak lexical-overlap proxy after removing fit-only top-frequency words.  This
tool does not train anything and does not measure exact instance identity.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.analyze_identity_hardneg import _tokens  # noqa: E402
from dev.common.retrieval_geometry import deterministic_split  # noqa: E402


def relevance_matrices(captions, fit_rows, test_rows, *, top_frequent=25,
                       min_freq=2):
    docs = [set(_tokens(str(c))) for c in captions]
    counts = Counter(w for i in fit_rows for w in docs[int(i)])
    vocab = {w for w, n in counts.items() if n >= min_freq}
    frequent = {w for w, _ in counts.most_common(int(top_frequent))}
    keep = vocab - frequent
    filtered = [{w for w in docs[i] if w in keep} for i in test_rows]
    gallery = [{w for w in docs[i] if w in keep} for i in test_rows]
    n = len(test_rows)
    broad = torch.zeros(n, n, dtype=torch.bool)
    strict = torch.zeros(n, n, dtype=torch.bool)
    jaccard = torch.zeros(n, n, dtype=torch.float32)
    for i, a in enumerate(filtered):
        for j, b in enumerate(gallery):
            if not a or not b:
                continue
            inter = len(a & b)
            if not inter:
                continue
            union = len(a | b)
            jac = inter / max(union, 1)
            broad[i, j] = True
            strict[i, j] = jac >= 0.20
            jaccard[i, j] = jac
    return {
        "broad": broad, "strict": strict, "jaccard": jaccard,
        "vocab_size": len(vocab), "kept_vocab_size": len(keep),
        "fit_word_counts": dict(counts),
        "removed_frequent": sorted(frequent),
        "query_nonempty": [bool(x) for x in filtered],
        "gallery_nonempty": [bool(x) for x in gallery],
    }


def dcg_at_k(ranked_relevant, k=10):
    gains = ranked_relevant[:k].float()
    discounts = 1.0 / torch.log2(torch.arange(2, len(gains) + 2, dtype=torch.float32))
    return float((gains * discounts).sum())


def ranking_metrics(scores, relevant, *, exclude_self=True):
    """AP/Recall/nDCG; scores and relevance are square query x gallery."""
    n = scores.size(0)
    ranks = scores.argsort(dim=1, descending=True, stable=True)
    aps, recalls, ndcgs, top1_hits = [], [], [], []
    valid_queries = 0
    for i in range(n):
        rel = relevant[i].clone()
        if exclude_self:
            rel[i] = False
        npos = int(rel.sum())
        if npos == 0:
            continue
        valid_queries += 1
        order = ranks[i]
        if exclude_self:
            order = order[order != i]
        hits = rel[order]
        cumulative = hits.cumsum(0)
        precision = cumulative / torch.arange(1, hits.numel() + 1, dtype=torch.float32)
        aps.append(float((precision * hits).sum() / npos))
        recalls.append(float(hits[:10].sum() / npos))
        ideal = torch.ones(min(10, npos), dtype=torch.float32)
        idcg = dcg_at_k(ideal, 10)
        ndcgs.append(dcg_at_k(hits, 10) / max(idcg, 1e-12))
        top1_hits.append(bool(hits[0]))
    return {
        "n_queries_with_positive": valid_queries,
        "n_rows": n,
        "map_excluding_self": float(np.mean(aps)) if aps else None,
        "recall_at10_excluding_self": float(np.mean(recalls)) if recalls else None,
        "ndcg_at10_excluding_self": float(np.mean(ndcgs)) if ndcgs else None,
        "top1_relevant_excluding_self": float(np.mean(top1_hits)) if top1_hits else None,
        "exclude_self": bool(exclude_self),
    }


def centered_scores(a, b, fit_a, fit_b):
    a = a - fit_a.mean(0)
    b = b - fit_b.mean(0)
    a = torch.nn.functional.normalize(a.float(), dim=1)
    b = torch.nn.functional.normalize(b.float(), dim=1)
    return a @ b.t()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True, help="PT or NPZ with image_final_mean/text_final_mean and optional teachers")
    p.add_argument("--captions", required=True, help="JSON {'captions': [...]} or C207 gallery {'rows': [...]}")
    p.add_argument("--output", required=True)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--top-frequent", type=int, default=25)
    p.add_argument("--nulls", type=int, default=20)
    args = p.parse_args(argv)

    path = Path(args.features)
    if path.suffix == ".pt":
        data = torch.load(path, map_location="cpu", weights_only=False)
    else:
        with np.load(path, allow_pickle=True) as z:
            data = {k: torch.from_numpy(z[k]) for k in z.files if k != "metadata"}
    raw = json.loads(Path(args.captions).read_text())
    if isinstance(raw, dict) and "captions" in raw:
        captions = raw["captions"]
    else:
        captions = [r["captions"][0] if r else None for r in raw["rows"]]
    captions = [str(x) for x in captions[:args.n]]
    if len(captions) != args.n:
        raise ValueError("captions shorter than --n")
    fit, val, test = deterministic_split(args.n, seed=args.seed)
    fitval = torch.cat([fit, val])
    rel = relevance_matrices(captions, fitval.tolist(), test.tolist(),
                             top_frequent=args.top_frequent)

    representations = {}
    specs = [
        ("student_final", "image_final_mean", "text_final_mean"),
        ("teacher_pooler", "teacher_image", "teacher_text_nomask"),
    ]
    for name, ki, kt in specs:
        if ki not in data or kt not in data:
            continue
        image = data[ki].float()
        text = data[kt].float()
        for direction, a, b, fa, fb in (
                ("i2t", image[test], text[test], image[fitval], text[fitval]),
                ("t2i", text[test], image[test], text[fitval], image[fitval])):
            scores = centered_scores(a, b, fa, fb)
            entry = {
                "broad": ranking_metrics(scores, rel["broad"]),
                "strict": ranking_metrics(scores, rel["strict"]),
                "self_included_broad": ranking_metrics(
                    scores, rel["broad"], exclude_self=False),
            }
            nulls = []
            gen = torch.Generator().manual_seed(258)
            for seed in range(int(args.nulls)):
                perm = torch.randperm(scores.size(1), generator=gen)
                nulls.append({
                    "seed": seed,
                    "broad": ranking_metrics(scores[:, perm], rel["broad"]),
                    "strict": ranking_metrics(scores[:, perm], rel["strict"]),
                })
            entry["row_permutation_null"] = nulls
            representations[f"{name}_{direction}"] = entry

    report = {
        "schema": "multipositive-semantic-retrieval/v1",
        "n": args.n, "split": {"fit": fit.tolist(), "val": val.tolist(),
                               "holdout": test.tolist()},
        "top_frequent_removed": args.top_frequent,
        "vocab_size": rel["vocab_size"],
        "kept_vocab_size": rel["kept_vocab_size"],
        "removed_frequent": rel["removed_frequent"],
        "queries_nonempty_broad": sum(rel["query_nonempty"]),
        "gallery_nonempty_broad": sum(rel["gallery_nonempty"]),
        "positive_counts_excluding_self": {
            "broad": [int((rel["broad"][i] & ~torch.eye(len(test), dtype=torch.bool)[i]).sum())
                      for i in range(len(test))],
            "strict": [int((rel["strict"][i] & ~torch.eye(len(test), dtype=torch.bool)[i]).sum())
                       for i in range(len(test))],
        },
        "representations": representations,
        "boundary": "Lexical overlap is a weak semantic proxy; excluding self "
                    "tests other related captions/images, not human equivalence. "
                    "103 candidates and eval-internal centering are not full retrieval.",
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    for name, entry in representations.items():
        print(name, "broad", entry["broad"]["map_excluding_self"],
              entry["broad"]["recall_at10_excluding_self"],
              "strict", entry["strict"]["map_excluding_self"],
              entry["strict"]["recall_at10_excluding_self"])


if __name__ == "__main__":
    main()
