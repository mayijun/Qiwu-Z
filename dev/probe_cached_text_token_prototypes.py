#!/usr/bin/env python
"""Nearest-prototype token-id readout on cached clean text Z.

The cache schema is produced by dev/fit_text_decoder_clean_z.py.  This is a
finite, fixed-layer, linear-class-mean diagnostic; it does not estimate MI,
train an encoder or prove semantic alignment.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F


def select_rows(rows, target):
    out = []
    for row in rows:
        mask = row["valid"] if target == "all" else row["odd"]
        if int(mask.sum()) == 0:
            continue
        out.append((row["z"][mask].float(), row["ids"][mask].long(),
                    row["index"], mask))
    return out


def fit_prototypes(fit_rows, min_count):
    counts = Counter()
    for _z, ids, _index, _mask in fit_rows:
        counts.update(ids.tolist())
    eligible = {token for token, count in counts.items() if count >= min_count}
    sums = {token: torch.zeros(fit_rows[0][0].size(-1)) for token in eligible}
    for z, ids, _index, _mask in fit_rows:
        for row_index, token in enumerate(ids.tolist()):
            if token in eligible:
                sums[token].add_(z[row_index])
    prototypes = []
    labels = []
    for token in sorted(eligible):
        prototypes.append(sums[token] / counts[token])
        labels.append(token)
    if not prototypes:
        raise ValueError("no token meets min_count")
    return torch.stack(prototypes), torch.tensor(labels), counts


def evaluate(rows, prototypes, labels, fit_counts, position_counts=None):
    label_to_col = {int(t): i for i, t in enumerate(labels.tolist())}
    eligible = set(label_to_col)
    majority_token = fit_counts.most_common(1)[0][0]
    total = eligible_n = correct = majority_correct = 0
    class_correct = Counter()
    class_total = Counter()
    ranks = []
    for z, ids, _index, _mask in rows:
        z = F.normalize(z, dim=1)
        proto = F.normalize(prototypes, dim=1)
        scores = z @ proto.t()
        for row_index, token in enumerate(ids.tolist()):
            total += 1
            if token not in eligible:
                continue
            eligible_n += 1
            majority_correct += int(token == majority_token)
            target_col = label_to_col[token]
            rank = int((scores[row_index] >= scores[row_index, target_col]).sum())
            ranks.append(rank)
            hit = int(rank == 1)
            correct += hit
            class_correct[token] += hit
            class_total[token] += 1
    macro = sum(class_correct[t] / class_total[t] for t in class_total) / max(len(class_total), 1)
    return {
        "n_targets_total": total,
        "n_targets_eligible": eligible_n,
        "eligible_coverage": eligible_n / max(total, 1),
        "eligible_top1": correct / max(eligible_n, 1),
        "eligible_majority_top1": majority_correct / max(eligible_n, 1),
        "all_target_top1_if_rare_were_wrong": correct / max(total, 1),
        "eligible_macro_class_top1": macro,
        "eligible_mean_rank_1based": sum(ranks) / max(len(ranks), 1),
        "n_classes_observed": len(class_total),
    }


def majority_control(rows, majority_token):
    total = eligible = correct = 0
    for _z, ids, _i, _m in rows:
        for token in ids.tolist():
            total += 1
            if token == majority_token:
                eligible += 1
                correct += 1
    # Majority top1 over all targets; no rare-token exclusion.
    return {"top1_all_targets": correct / max(total, 1),
            "prediction_token_id": int(majority_token)}


def permutation_null(prototypes, seed):
    """Permute prototype row order, breaking token-id to Z correspondence."""
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(prototypes.size(0), generator=gen)
    return prototypes[perm]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--fit-rows", type=int, default=400)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--target", choices=["odd", "all"], default="odd")
    ap.add_argument("--seed", type=int, default=263)
    args = ap.parse_args(argv)
    blob = torch.load(args.cache, map_location="cpu", weights_only=False)
    train = blob["train_rows"]
    fit = select_rows(train[:args.fit_rows], args.target)
    holdout = select_rows(train[args.fit_rows:], args.target)
    eval_rows = select_rows(blob["eval_rows"], args.target)
    prototypes, labels, counts = fit_prototypes(fit, args.min_count)
    majority = torch.tensor([t for t, _c in counts.most_common(1)]).item()
    perm_proto = permutation_null(prototypes, args.seed)
    report = {
        "schema": "cached-text-token-prototypes/v1",
        "cache": str(args.cache), "target": args.target,
        "fit_rows": args.fit_rows, "min_count": args.min_count,
        "n_prototypes": int(labels.numel()),
        "fit_token_occurrences": int(sum(counts.values())),
        "majority": majority_control(holdout, majority),
        "splits": {},
    }
    for name, rows in (("fit", fit), ("train_holdout", holdout), ("eval", eval_rows)):
        result = evaluate(rows, prototypes, labels, counts)
        result["permutation_null"] = evaluate(
            rows, perm_proto, labels, counts)
        result["majority_all_targets"] = majority_control(rows, majority)
        report["splits"][name] = result
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
