#!/usr/bin/env python
"""Direct paired student-X -> student-Y affine ridge audit.

Unlike teacher-ridge probes, the target is the OTHER modality's student Z.
Training/validation rows come from one archive; an optional external archive is
scored with the fixed transform.  No training or checkpoint writes.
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

from dev.audit_prediction_readout import fit_affine, predict, r2  # noqa: E402
from dev.common.retrieval_geometry import deterministic_split  # noqa: E402


def load_features(path: str, x_key: str, y_key: str):
    if path.endswith(".pt"):
        data = torch.load(path, map_location="cpu", weights_only=False)
    else:
        with np.load(path, allow_pickle=True) as z:
            data = {k: z[k] for k in z.files}
    x = torch.as_tensor(data[x_key]).float()
    y = torch.as_tensor(data[y_key]).float()
    if x.size(0) != y.size(0):
        raise ValueError(f"{path}: X/Y row mismatch {x.shape} vs {y.shape}")
    return x, y


def retrieval(pred, true, center, *, permutations=20, seed=259):
    pc = pred.double() - center.double()
    tc = true.double() - center.double()
    pc = torch.nn.functional.normalize(pc, dim=1)
    tc = torch.nn.functional.normalize(tc, dim=1)
    scores = pc @ tc.t()

    def metrics(matrix):
        ranks = (matrix >= matrix.diag()[:, None]).sum(1).long()
        return {
            "top1": int((ranks == 1).sum()), "n": int(ranks.numel()),
            "mrr": float((1.0 / ranks.double()).mean()),
            "mean_rank_1based": float(ranks.double().mean()),
            "ranks": ranks.tolist(),
        }

    out = metrics(scores)
    null = []
    gen = torch.Generator().manual_seed(seed)
    for i in range(int(permutations)):
        perm = torch.randperm(scores.size(1), generator=gen)
        m = metrics(scores[:, perm])
        null.append({"seed": i, "top1": m["top1"], "mrr": m["mrr"]})
    out["row_permutation_null"] = null
    return out


def truncated_affine(affine, rank):
    """Truncate the fitted source->target matrix by its leading SVD directions.

    This is a sensitivity curve for an existing ridge map, not a reduced-rank
    regression fitted under a rank constraint.  The intercept is unchanged.
    """
    w, b = affine
    u, s, vh = torch.linalg.svd(w.float(), full_matrices=False)
    r = max(1, min(int(rank), int(s.numel())))
    wr = (u[:, :r] * s[:r]) @ vh[:r]
    return wr, b


def compact_retrieval(pred, true, center):
    out = retrieval(pred, true, center, permutations=0)
    out.pop("ranks", None)
    out.pop("row_permutation_null", None)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--external")
    p.add_argument("--x-key", default="text_final_mean")
    p.add_argument("--y-key", default="image_final_mean")
    p.add_argument("--external-x-key")
    p.add_argument("--external-y-key")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--lambdas", default="0.001,0.01,0.1,1,10,100,1000")
    p.add_argument("--nulls", type=int, default=20)
    p.add_argument("--rank-grid", default="", help="comma-separated SVD ranks; empty disables the truncation curve")
    args = p.parse_args(argv)

    x, y = load_features(args.train, args.x_key, args.y_key)
    n = x.size(0)
    train, val, test = deterministic_split(n, seed=args.seed)
    fitval = torch.cat([train, val])
    lambdas = [float(v) for v in args.lambdas.split(",") if v.strip()]
    choices = []
    for lam in lambdas:
        affine = fit_affine(x[train], y[train], lam)
        choices.append((r2(predict(x[val], affine), y[val]), lam))
    lam = max(choices)[1]
    affine = fit_affine(x[fitval], y[fitval], lam)
    center = y[fitval].mean(0)

    def row_stats(rows):
        pred = predict(x[rows], affine)
        true = y[rows]
        return {
            "n": int(rows.numel()),
            "r2_raw": float(1.0 - (pred - true).square().sum() /
                            true.square().sum().clamp_min(1e-12)),
            # r2() already centers by the current rows' target mean; do not
            # subtract that mean from predictions a second time.
            "r2_centered_about_rows": r2(pred, true),
        }

    report = {
        "schema": "direct-student-pair-ridge/v1",
        "x_key": args.x_key, "y_key": args.y_key,
        "n_train_archive": n, "lambda": lam,
        "val_choices": [{"lambda": l, "r2": s} for s, l in choices],
        "fit": row_stats(fitval),
        "train_original": row_stats(train),
        "val": row_stats(val),
        "internal_holdout": row_stats(test),
    }
    pred_test = predict(x[test], affine)
    report["internal_holdout_retrieval"] = retrieval(
        pred_test, y[test], center, permutations=args.nulls)
    if args.external:
        xk = args.external_x_key or args.x_key
        yk = args.external_y_key or args.y_key
        xe, ye = load_features(args.external, xk, yk)
        pred = predict(xe, affine)
        report["external"] = {
            "n": int(xe.size(0)),
            "r2_raw": float(1.0 - (pred - ye).square().sum() /
                            ye.square().sum().clamp_min(1e-12)),
            "r2_centered_about_rows": r2(pred, ye),
        }
        report["external_retrieval"] = retrieval(
            pred, ye, center, permutations=args.nulls)
    ranks = [int(v) for v in args.rank_grid.split(",") if v.strip()]
    if ranks:
        curve = []
        xe = ye = xk = yk = None
        if args.external:
            xk = args.external_x_key or args.x_key
            yk = args.external_y_key or args.y_key
            xe, ye = load_features(args.external, xk, yk)
        for rank in sorted(set(ranks)):
            ar = truncated_affine(affine, rank)
            pr_hold = predict(x[test], ar)
            item = {
                "rank": max(1, min(rank, int(affine[0].size(1)))),
                "requested_rank": rank,
                "internal_holdout": {
                    "r2_centered_about_rows": r2(pr_hold, y[test]),
                    **compact_retrieval(pr_hold, y[test], center),
                },
            }
            if xe is not None:
                pr_ext = predict(xe, ar)
                item["external"] = {
                    "r2_centered_about_rows": r2(pr_ext, ye),
                    **compact_retrieval(pr_ext, ye, center),
                }
            curve.append(item)
        report["svd_truncation_curve"] = {
            "boundary": "truncate the full fitted ridge W after SVD; not rank-constrained fitting and not an architecture change",
            "rows": curve,
        }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "lambda": lam, "fit": report["fit"],
        "holdout": report["internal_holdout"],
        "holdout_top1": report["internal_holdout_retrieval"]["top1"],
        "external": report.get("external"),
        "external_top1": report.get("external_retrieval", {}).get("top1"),
    }, indent=2))


if __name__ == "__main__":
    main()
