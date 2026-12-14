#!/usr/bin/env python
"""Read-only small-memory budget test for a paired affine bridge.

Fits separate standardized ridge maps from the first N train pairs and evaluates
fixed paired rows.  This is an offline feasibility gate, not an online FIFO
implementation or evidence that bridge gradients improve encoders.

Archive keys default to image/text_final_mean and image/text_embed_mean.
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

from dev.audit_prediction_readout import fit_affine, predict  # noqa: E402
from dev.eval_core_skip_raw_geometry import metrics  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_layer(path, layer):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    out = {}
    for modality in ("image", "text"):
        key = f"{modality}_{layer}_mean"
        value = blob[key].float()
        if value.ndim != 2 or not torch.isfinite(value).all():
            raise ValueError(f"invalid {key}: {tuple(value.shape)}")
        out[modality] = value
    if out["image"].size(0) != out["text"].size(0):
        raise ValueError("image/text row mismatch")
    return out


def standardize_fit(x, y):
    """Return the same population-std statistics used by ``fit_affine``."""
    xm, ym = x.mean(0), y.mean(0)
    xs = x.std(0).clamp_min(1e-6)
    ys = y.std(0).clamp_min(1e-6)
    return xm, xs, ym, ys


def evaluate_direction(train_x, train_y, test_x, test_y, lam, permutations, seed):
    xm, xs, ym, ys = standardize_fit(train_x, train_y)
    # fit_affine performs exactly one standardization and returns raw-space
    # affine weights.  Do not pre-standardize a second time.
    weights = fit_affine(train_x, train_y, lam)
    pred = predict(test_x, weights)
    true = test_y
    mse = (pred - true).square().mean()
    target_mse = (true - ym).square().mean()
    mean_pred = ym.expand_as(true)
    mean_mse = (mean_pred - true).square().mean()
    perm = []
    gen = torch.Generator().manual_seed(seed)
    for index in range(permutations):
        order = torch.randperm(true.size(0), generator=gen)
        perm_pred = pred[order]
        perm.append(float((perm_pred - true).square().mean() / target_mse))
    centered_pred = pred - ym
    centered_true = true - ym
    retrieval = metrics(centered_pred, centered_true)
    return {
        "n_memory": int(train_x.size(0)),
        "lambda_standardized": float(lam),
        "mse_std": float(mse / target_mse),
        "mean_only_mse_std": float(mean_mse / target_mse),
        "ratio_to_mean": float(mse / mean_mse.clamp_min(1e-12)),
        "perm_mse_mean": sum(perm) / max(len(perm), 1),
        "perm_mse_min": min(perm) if perm else None,
        "permutation_mse_std": perm,
        "top1": retrieval["top1"],
        "n": retrieval["n"],
        "mrr": retrieval["mrr"],
        "mean_rank_1based": retrieval["mean_rank_1based"],
        "r2_centered_about_target_rows": float(
            1.0 - (pred - true).square().sum() /
            (true - true.mean(0)).square().sum().clamp_min(1e-12)),
        "boundary": "offline first-N memory; no FIFO staleness, current-row exclusion issue at eval, encoder update or gradient evidence",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--source-layer", default="final")
    ap.add_argument("--target-layer", default="embed")
    ap.add_argument("--budgets", default="256,512,1024")
    ap.add_argument("--full-budget", action="store_true")
    ap.add_argument("--lambda", dest="lam", type=float, default=1000.0)
    ap.add_argument("--permutations", type=int, default=20)
    ap.add_argument("--seed", type=int, default=264)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    train_src = load_layer(args.train, args.source_layer)
    train_tgt = load_layer(args.train, args.target_layer)
    test_src = load_layer(args.test, args.source_layer)
    test_tgt = load_layer(args.test, args.target_layer)
    budgets = [int(x) for x in args.budgets.split(",")]
    if args.full_budget:
        budgets.append(train_src["image"].size(0))
    report = {
        "schema": "paired-memory-bridge-budget/v1",
        "train": args.train, "test": args.test,
        "train_sha256": sha256(args.train), "test_sha256": sha256(args.test),
        "source_layer": args.source_layer, "target_layer": args.target_layer,
        "protocol": "first N train pairs; per-coordinate train mean/std; standardized ridge; target-variance normalized MSE; fixed train target mean for retrieval",
        "rows": {},
    }
    modality_name = {"i": "image", "t": "text"}
    for direction in ("t2i", "i2t"):
        sx, sy = (modality_name[x] for x in direction.split("2"))
        report["rows"][direction] = {}
        for n in budgets:
            if n > train_src[sx].size(0):
                continue
            report["rows"][direction][str(n)] = evaluate_direction(
                train_src[sx][:n], train_tgt[sy][:n],
                test_src[sx], test_tgt[sy], args.lam,
                args.permutations, args.seed + n)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    for direction, rows in report["rows"].items():
        for n, row in rows.items():
            print(direction, n, "mse", round(row["mse_std"], 5),
                  "mean", round(row["mean_only_mse_std"], 5),
                  "ratio", round(row["ratio_to_mean"], 5),
                  "perm", round(row["perm_mse_mean"], 5),
                  "top1", row["top1"], "/", row["n"])


if __name__ == "__main__":
    main()
