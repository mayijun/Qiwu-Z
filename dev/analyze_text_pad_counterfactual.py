#!/usr/bin/env python
"""Analyze C274 text pad counterfactual features with fixed image targets."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.audit_prediction_readout import fit_affine, predict, r2  # noqa: E402
from dev.eval_core_skip_raw_geometry import metrics  # noqa: E402


LAYERS = ("embed", "frontend", "head", "final")
CONDITIONS = ("valid", "nomask", "nomask_padpos0", "nomask_padpos_lastvalid",
              "nomask_padmaskid")


def load_text(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    rows = blob["rows"]
    out = {}
    for condition in CONDITIONS:
        for layer in LAYERS:
            out[(condition, layer)] = torch.stack(
                [row[condition][layer].float() for row in rows])
    return blob, out


def load_image(path, target_layer="embed"):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return blob[f"image_{target_layer}_mean"].float()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-text", required=True)
    ap.add_argument("--test-text", required=True)
    ap.add_argument("--train-image", required=True)
    ap.add_argument("--test-image", required=True)
    ap.add_argument("--image-target-layer", default="embed")
    ap.add_argument("--lambda", dest="lam", type=float, default=1000.0)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    train_blob, train = load_text(args.train_text)
    test_blob, test = load_text(args.test_text)
    train_image = load_image(args.train_image, args.image_target_layer)
    test_image = load_image(args.test_image, args.image_target_layer)
    if train_image.size(0) != len(train_blob["rows"]):
        raise ValueError("train image/text row count mismatch")
    if test_image.size(0) != len(test_blob["rows"]):
        raise ValueError("test image/text row count mismatch")

    report = {
        "schema": "text-pad-counterfactual-analysis/v1",
        "train_text": args.train_text, "test_text": args.test_text,
        "train_image": args.train_image, "test_image": args.test_image,
        "train_text_sha256": sha256(args.train_text),
        "test_text_sha256": sha256(args.test_text),
        "image_target_layer": args.image_target_layer,
        "lambda": args.lam,
        "protocol": "fit first1024 text->image target; one standardization in fit_affine; fixed target train mean center for retrieval; no lambda selection",
        "results": {},
    }
    for condition in CONDITIONS:
        report["results"][condition] = {}
        for layer in LAYERS:
            x = train[(condition, layer)]
            y = train_image
            weights = fit_affine(x, y, args.lam)
            pred = predict(test[(condition, layer)], weights)
            center = y.mean(0)
            retrieval = metrics(pred - center, test_image - center)
            before = test[("valid", layer)]
            after = test[(condition, layer)]
            relative_delta = float(
                (after - before).square().mean() /
                before.square().mean().clamp_min(1e-12))
            report["results"][condition][layer] = {
                "top1": retrieval["top1"], "n": retrieval["n"],
                "mrr": retrieval["mrr"],
                "mean_rank_1based": retrieval["mean_rank_1based"],
                "own_cos_mean": retrieval["own_cos_mean"],
                "other_cos_mean": retrieval["other_cos_mean"],
                "r2_centered_about_target_rows": r2(pred, test_image),
                "relative_feature_mse_vs_valid": relative_delta,
                "prediction_sha256": hashlib.sha256(
                    pred.detach().float().numpy().tobytes()).hexdigest(),
            }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    for layer in LAYERS:
        print("\nLAYER", layer)
        for condition in CONDITIONS:
            r = report["results"][condition][layer]
            print(f"{condition:20s} top1 {r['top1']:3d}/512 "
                  f"MRR {r['mrr']:.4f} R2 {r['r2_centered_about_target_rows']:.4f} "
                  f"featΔ {r['relative_feature_mse_vs_valid']:.4f}")


if __name__ == "__main__":
    main()
