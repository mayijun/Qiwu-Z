#!/usr/bin/env python
"""Evaluate an image->caption ridge against five captions per image.

By default the map is fitted only on caption0 of the train rows and selected
on val, matching C228.  ``mean`` optionally fits the per-image mean of all five
training captions as a secondary multi-positive target.  Holdout predictions
are scored against all gallery captions; no test caption is used for fitting.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.information_probe import LinearRidgeProbe
from dev.common.retrieval_geometry import deterministic_split, retrieval_metrics
from dev.probe_reader_source_information import (
    _paired_bootstrap,
    load_feature_archive,
)


def bootstrap_mean(values, *, statistic, samples=4000, seed=20261212):
    """Paired-row bootstrap CI for a query-level mean statistic."""
    result = _paired_bootstrap(
        values, statistic=statistic, samples=samples, seed=seed)
    return {
        "n": result["n"],
        "mean": result[f"mean_{statistic}"],
        "ci95": result["bootstrap95_mean_delta"],
        "samples": result["bootstrap_samples"],
        "seed": result["bootstrap_seed"],
    }


def evaluate_gallery(pred, teacher_caps, query_global_rows, image_rows,
                     caption_index, center, *, compute_per_caption=True,
                     compute_exact0=True):
    """Return caption-level and image-group metrics for arbitrary query rows."""
    pred = pred.double()
    caps = teacher_caps.double()
    # Retrieval uses train-centered coordinates; no holdout mean is estimated.
    p = pred - center
    t = caps - center
    scores = p @ t.t()
    return evaluate_score_matrix(
        scores, query_global_rows, image_rows, caption_index,
        compute_per_caption=compute_per_caption,
        compute_exact0=compute_exact0)


def random_five_partition(n_rows, holdout_cols, q, seed):
    """Partition 5q gallery rows into q distinct five-row pseudo-groups."""
    holdout_cols = torch.as_tensor(holdout_cols, dtype=torch.long)
    if holdout_cols.numel() != 5 * q:
        raise ValueError("random-five null expects five captions per query")
    gen = torch.Generator().manual_seed(seed)
    shuffled = holdout_cols[torch.randperm(5 * q, generator=gen)]
    labels = torch.full((n_rows,), -1, dtype=torch.long)
    for query in range(q):
        labels[shuffled[5 * query:5 * query + 5]] = query
    return labels


def evaluate_score_matrix(scores, query_global_rows, image_rows,
                          caption_index, *, compute_per_caption=True,
                          compute_exact0=True):
    """Rank an explicit q-by-C score matrix with deterministic tie handling."""
    scores = scores.double()
    q = scores.size(0)
    group_ids = torch.as_tensor(image_rows, dtype=torch.long)
    cap_ids = torch.as_tensor(caption_index, dtype=torch.long)
    query_global_rows = torch.as_tensor(query_global_rows, dtype=torch.long)
    unique_groups = torch.unique(group_ids, sorted=True)
    group_lookup = {int(row): i for i, row in enumerate(unique_groups)}
    if any(int(row) not in group_lookup for row in query_global_rows):
        raise ValueError("query row missing from gallery image groups")
    query_group = torch.tensor(
        [group_lookup[int(row)] for row in query_global_rows])
    local_group_ids = torch.tensor(
        [group_lookup[int(row)] for row in group_ids])
    own_mask = group_ids.unsqueeze(0) == query_global_rows.unsqueeze(1)
    own0 = own_mask & (cap_ids == 0).unsqueeze(0)

    # Exact first-caption rank among all 5N captions (worst ties).
    if compute_exact0:
        own0_score = (scores * own0).sum(1)
        exact_rank = (scores >= own0_score[:, None]).sum(1)
    # Any same-image caption: best score among the five positives.
    masked = scores.masked_fill(~own_mask, -torch.inf)
    best_own, best_pos = masked.max(1)
    any_rank = (scores >= best_own[:, None]).sum(1)
    # Image-group score = max over its five captions.
    n_images = int(unique_groups.numel())
    group_scores = torch.full((q, n_images), -torch.inf, dtype=scores.dtype)
    for image_id in range(n_images):
        cols = (local_group_ids == image_id).nonzero(as_tuple=True)[0]
        group_scores[:, image_id] = scores[:, cols].max(1).values
    own_group_score = group_scores.gather(
        1, query_group.view(-1, 1)).squeeze(1)
    group_rank = (group_scores >= own_group_score[:, None]).sum(1)

    def summarize(rank, prefix):
        rank = rank.double()
        return {
            f"{prefix}_top1": float((rank == 1).float().mean()),
            f"{prefix}_mrr": float((1.0 / rank).mean()),
            f"{prefix}_mean_rank": float(rank.mean()),
            f"{prefix}_top5": float((rank <= 5).float().mean()),
            "ranks": [int(x) for x in rank.tolist()],
        }

    per_caption = {}
    caption_ids = sorted(set(int(x) for x in cap_ids.tolist()))
    for c in (caption_ids if compute_per_caption else []):
        rows = (cap_ids == c)
        # For caption c, only that caption of each image is a candidate.
        sub_scores = scores[:, rows]
        sub_group_ids = local_group_ids[rows]
        group_to_col = torch.full((n_images,), -1, dtype=torch.long)
        group_to_col[sub_group_ids] = torch.arange(
            sub_group_ids.numel(), dtype=torch.long)
        own_col = group_to_col[query_group]
        if bool((own_col < 0).any()):
            raise ValueError(f"caption {c} missing for a query image group")
        own = sub_scores.gather(1, own_col.view(-1, 1)).squeeze(1)
        rank = (sub_scores >= own[:, None]).sum(1)
        per_caption[str(c)] = summarize(rank, f"caption{c}")

    return {
        "n_queries": q,
        "n_captions": scores.size(1),
        "n_images": n_images,
        "exact_caption0": (summarize(exact_rank, "exact0")
                           if compute_exact0 else None),
        "any_same_image": summarize(any_rank, "any"),
        "image_group": summarize(group_rank, "group"),
        "per_caption_gallery": per_caption,
        "own_minus_other_caption_score": [
            float(scores[i][own_mask[i]].mean() -
                  scores[i][~own_mask[i]].mean()) for i in range(q)],
        "best_positive_caption_index": [
            int(cap_ids[best_pos[i]]) for i in range(q)],
        "scores": scores,
        "query_global_rows": query_global_rows.tolist(),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student-npz", required=True)
    p.add_argument("--gallery-npz", required=True,
                   help="C207-style gallery with image_row/caption_index/caption")
    p.add_argument("--teacher-captions-npz", required=True,
                   help="row-aligned no-mask teacher_text for gallery rows")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--lambdas", default="0.01,0.1,1,10,100,1000")
    p.add_argument("--source", default="image_source")
    p.add_argument("--teacher-text-key", default="teacher_text_nomask")
    p.add_argument("--target-caption-mode", choices=("first", "mean", "index"),
                   default="first",
                   help="train/val target: caption0, five-caption mean, or --target-caption-index")
    p.add_argument("--target-caption-index", type=int, default=0,
                   help="caption index for --target-caption-mode index")
    p.add_argument("--row-offset", type=int, default=0,
                   help="global gallery image row corresponding to local row 0")
    p.add_argument("--skip-length-baseline", action="store_true",
                   help="skip image->caption0 character-length ridge and length prior")
    p.add_argument("--random-null-seeds", type=int, default=20,
                   help="random-five partition seeds; 0 skips this secondary null")
    args = p.parse_args(argv)

    arrays, meta = load_feature_archive(args.student_npz)
    gallery = np.load(args.gallery_npz, allow_pickle=True)
    teacher, tmeta = load_feature_archive(args.teacher_captions_npz)
    if args.teacher_text_key not in teacher:
        raise KeyError(f"missing {args.teacher_text_key}; have {sorted(teacher)}")
    caps = teacher[args.teacher_text_key]
    image_rows_all = gallery["image_row"]
    caption_index_all = gallery["caption_index"]
    if caps.size(0) != len(image_rows_all):
        raise ValueError("teacher captions and gallery rows differ")
    n = int(meta["n"])
    row_offset = int(args.row_offset)
    end_row = row_offset + n
    keep = (image_rows_all >= row_offset) & (image_rows_all < end_row)
    image_rows = image_rows_all[keep] - row_offset
    caption_index = caption_index_all[keep]
    caps = caps[torch.from_numpy(keep)]
    n_gallery_removed = int((~keep).sum())
    expected = np.arange(len(image_rows)) % 5
    if not np.array_equal(caption_index, expected):
        raise ValueError("expected gallery order image_row*5+caption_index")
    cap0 = caps[::5]
    if cap0.size(0) < n:
        raise ValueError("missing caption0 teacher rows")
    train, val, test = deterministic_split(n, seed=args.seed)
    if args.target_caption_mode == "mean":
        if caps.size(0) != 5 * n:
            raise ValueError("mean target requires exactly five captions per image")
        fit_caps = caps.reshape(n, 5, -1).mean(dim=1)
    elif args.target_caption_mode == "index":
        if not 0 <= args.target_caption_index < 5:
            raise ValueError("target caption index must be in [0,4]")
        fit_caps = caps.reshape(n, 5, -1)[:, args.target_caption_index]
    else:
        fit_caps = cap0
    probe = LinearRidgeProbe(arrays[args.source][train].double(),
                             fit_caps[train].double())
    best, grid = probe.fit_select(
        arrays[args.source][val].double(), fit_caps[val].double(),
        lambdas=[float(x) for x in args.lambdas.split(",")], gamma_factors=[])
    pred_std = probe.predict(arrays[args.source][test].double(), best)
    pred = pred_std * probe.y_stats["std"].cpu() + probe.y_stats["mean"].cpu()
    center = probe.y_stats["mean"].cpu()

    # C228 103-way sanity check against the first-caption teacher.
    sanity = retrieval_metrics((pred - center) @ (cap0[test] - center).t(),
                               include_ranks=True)
    holdout_set = set(test.tolist())
    holdout_cols = torch.tensor(
        [i for i, row in enumerate(image_rows) if int(row) in holdout_set],
        dtype=torch.long)
    result = evaluate_gallery(
        pred, caps[holdout_cols], test,
        image_rows[holdout_cols], caption_index[holdout_cols], center)
    full_result = evaluate_gallery(
        pred, caps, test, image_rows, caption_index, center)
    length_baseline = None
    if not args.skip_length_baseline:
        # Auxiliary shortcut audit: character length is computed only from
        # gallery strings.  The image map is fitted on train caption0 lengths;
        # the query-independent prior predicts the train mean for every row.
        lengths = torch.tensor(
            [len(str(x)) for x in gallery["caption"][keep]],
            dtype=torch.float64).view(-1, 1)
        len_probe = LinearRidgeProbe(
            arrays[args.source][train].double(), lengths[::5][train])
        len_best, _ = len_probe.fit_select(
            arrays[args.source][val].double(), lengths[::5][val],
            lambdas=[float(x) for x in args.lambdas.split(",")], gamma_factors=[])
        len_std = len_probe.predict(arrays[args.source][test].double(), len_best)
        len_pred = (len_std * len_probe.y_stats["std"].cpu()
                    + len_probe.y_stats["mean"].cpu())
        length_baseline = {
            "units": "Python len(str(caption)) characters",
            "selected": {k: v for k, v in len_best.items()
                          if k not in ("coef", "alpha", "score")},
            "image_to_caption0_test_mae": float(
                (len_pred - lengths[::5][test]).abs().mean()),
            "train_mean_caption0_length": float(lengths[::5][train].mean()),
        }
        for scope_name, cols in (
                ("holdout_only", holdout_cols), ("all_secondary", None)):
            use = torch.arange(len(image_rows)) if cols is None else cols
            query_rows = test
            for kind, query_length in (
                    ("image_length_ridge", len_pred),
                    ("train_mean_length_prior",
                     torch.full_like(len_pred, lengths[::5][train].mean()))):
                scores = -(query_length - lengths[use].t()).abs()
                scored = evaluate_score_matrix(
                    scores, query_rows, image_rows[use], caption_index[use],
                    compute_per_caption=False, compute_exact0=False)
                length_baseline[f"{kind}_{scope_name}"] = {
                    k: v for k, v in scored.items()
                    if k not in ("scores", "own_minus_other_caption_score",
                                 "best_positive_caption_index")}
    constant_prior = {}
    for scope_name, cols in (
            ("holdout_only", holdout_cols), ("all_secondary", None)):
        use = torch.arange(len(image_rows)) if cols is None else cols
        scored = evaluate_score_matrix(
            torch.zeros(len(test), len(use), dtype=torch.float64),
            test, image_rows[use], caption_index[use],
            compute_per_caption=False, compute_exact0=False)
        constant_prior[scope_name] = {
            k: v for k, v in scored.items()
            if k not in ("scores", "own_minus_other_caption_score",
                         "best_positive_caption_index")}
    for gallery_result in (result, full_result):
        for key, prefix in (
                ("exact_caption0", "exact0"),
                ("any_same_image", "any"),
                ("image_group", "group")):
            ranks = torch.tensor(gallery_result[key][f"ranks"], dtype=torch.float64)
            gallery_result[key][f"{prefix}_top1_bootstrap"] = bootstrap_mean(
                (ranks == 1).double().tolist(), statistic="top1",
                seed=20261212 + len(key))
            gallery_result[key][f"{prefix}_mrr_bootstrap"] = bootstrap_mean(
                (1.0 / ranks).tolist(), statistic="mrr",
                seed=20261312 + len(key))
        margins = gallery_result["own_minus_other_caption_score"]
        gallery_result["own_minus_other_bootstrap"] = bootstrap_mean(
            margins, statistic="own_minus_other", seed=20261412)
    # Group-label permutation null: preserve scores and five-caption blocks,
    # but assign the five-row groups to random image identities.
    generator = torch.Generator().manual_seed(20261212)
    null_groups = []
    for seed in range(5):
        perm = torch.randperm(n, generator=generator)
        perm_rows = perm[torch.as_tensor(image_rows)]
        null_result = evaluate_gallery(
            pred, caps, test, perm_rows, caption_index, center,
            compute_per_caption=False)
        null_groups.append({
            "seed": seed,
            "kind": "permuted_existing_groups",
            "any_top1": null_result["any_same_image"]["any_top1"],
            "group_top1": null_result["image_group"]["group_top1"],
            "group_mrr": null_result["image_group"]["group_mrr"],
        })
    # Random-five pseudo-groups preserve five positives per query but assign
    # unrelated caption rows.  This estimates the mechanical multi-positive
    # top1 inflation under the same score distribution.
    random_groups = []
    holdout_cols = torch.tensor(
        [i for i, row in enumerate(image_rows) if int(row) in set(test.tolist())],
        dtype=torch.long)
    q = len(test)
    if len(holdout_cols) != 5 * q:
        raise ValueError("random-five null expects five captions per holdout image")
    for seed in range(args.random_null_seeds):
        # Partition all 5q caption rows once: exactly five distinct rows per
        # pseudo-group, with no duplicate assignment or overwritten labels.
        pseudo_rows = random_five_partition(
            len(image_rows), holdout_cols, q, 31000 + seed)
        null_result = evaluate_gallery(
            pred, caps[holdout_cols], torch.arange(q), pseudo_rows[holdout_cols],
            caption_index[holdout_cols], center, compute_per_caption=False)
        random_groups.append({
            "seed": seed,
            "kind": "random_five_caption_partition",
            "captions_per_group": 5,
            "any_top1": null_result["any_same_image"]["any_top1"],
            "group_top1": null_result["image_group"]["group_top1"],
            "group_mrr": null_result["image_group"]["group_mrr"],
        })
    report = {
        "schema": "multicaption-image-ridge/v1",
        "source": args.source,
        "target_caption_mode": args.target_caption_mode,
        "target_caption_index": (args.target_caption_index
                                 if args.target_caption_mode == "index" else None),
        "selected": {k: v for k, v in best.items()
                      if k not in ("coef", "alpha", "score")},
        "split": {"train": train.tolist(), "val": val.tolist(),
                  "holdout": test.tolist()},
        "sanity_103way_caption0": sanity,
        "gallery_holdout_only": {
            k: v for k, v in result.items() if k != "scores"},
        "gallery_all_including_train_rows_secondary": {
            k: v for k, v in full_result.items() if k != "scores"},
        "group_label_permutation_null": null_groups,
        "random_five_caption_null": random_groups,
        "length_baseline": length_baseline,
        "constant_score_prior_tied_worst_case": constant_prior,
        "teacher_meta": tmeta,
        "student_meta": meta,
        "gallery_rows_removed_beyond_student_window": n_gallery_removed,
        "boundary": f"Ridge target={args.target_caption_mode} (train/val only); "
                    "any-caption and group metrics use five human captions as "
                    "same-image positives, not exhaustive paraphrases or direct "
                    "Z/decoder grounding. Mean targets need not be real captions.",
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "sanity_mean_top1": sanity["mean_top1"],
        "exact0": result["exact_caption0"]["exact0_top1"],
        "any": result["any_same_image"]["any_top1"],
        "group": result["image_group"]["group_top1"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
