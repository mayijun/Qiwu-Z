#!/usr/bin/env python
"""Raw/fixed-center retrieval for Z_final + gamma H_head cached means.

This answers a narrower question than C259's per-gamma refitted ridge: does a
core-skip change the direct student geometry itself, before learning a new
linear map?  Inputs are .pt archives with image/text head_mean/final_mean.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.retrieval_geometry import deterministic_split  # noqa: E402


def metrics(query, key):
    q = F.normalize(query.float(), dim=1)
    k = F.normalize(key.float(), dim=1)
    scores = q @ k.t()
    ranks = (scores >= scores.diag()[:, None]).sum(1)
    return {
        "n": int(q.size(0)),
        "top1": int((ranks == 1).sum()),
        "top1_frac": float((ranks == 1).float().mean()),
        "mrr": float((1.0 / ranks.double()).mean()),
        "mean_rank_1based": float(ranks.double().mean()),
        "own_cos_mean": float(scores.diag().mean()),
        "other_cos_mean": float(((scores.sum(1) - scores.diag()) /
                                 max(scores.size(1) - 1, 1)).mean()),
    }


def residual(head, final, gamma):
    return final + float(gamma) * head


def load(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "image_head": blob["image_head_mean"].float(),
        "image_final": blob["image_final_mean"].float(),
        "text_head": blob["text_head_mean"].float(),
        "text_final": blob["text_final_mean"].float(),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", required=True)
    ap.add_argument("--windows", nargs="+", required=True,
                    help="NAME=PATH archives, e.g. test=.../test.pt")
    ap.add_argument("--output", required=True)
    ap.add_argument("--gammas", default="0,0.25,0.5,1,2,energy")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args(argv)
    train = load(args.train)
    windows = {}
    for spec in args.windows:
        name, path = spec.split("=", 1)
        windows[name] = load(path)
    gamma_values = []
    for item in args.gammas.split(","):
        item = item.strip()
        gamma_values.append("energy" if item == "energy" else float(item))

    energy_gamma = {}
    for modality in ("image", "text"):
        h = train[f"{modality}_head"]
        z = train[f"{modality}_final"]
        energy_gamma[modality] = float(
            (h.square().sum() / z.square().sum().clamp_min(1e-12)).sqrt())

    report = {
        "schema": "raw-core-skip-geometry/v1",
        "train": args.train,
        "windows": {spec.split("=", 1)[0]: spec.split("=", 1)[1]
                    for spec in args.windows},
        "energy_gamma": energy_gamma,
        "centers": {}, "results": {},
        "boundary": "No ridge fitting. Raw cosine and gamma-specific train4096 "
                    "mean-centered cosine only. Pooled means are not token/local "
                    "correspondence, decoder use or semantic alignment.",
    }
    for gamma_spec in gamma_values:
        gammas = {
            m: energy_gamma[m] if gamma_spec == "energy" else gamma_spec
            for m in ("image", "text")
        }
        centers = {
            m: residual(train[f"{m}_head"], train[f"{m}_final"], gammas[m]).mean(0)
            for m in ("image", "text")
        }
        for m in ("image", "text"):
            report["centers"][f"{gamma_spec}:{m}"] = centers[m].tolist()
        for window_name, data in windows.items():
            image = residual(data["image_head"], data["image_final"], gammas["image"])
            text = residual(data["text_head"], data["text_final"], gammas["text"])
            hold = deterministic_split(image.size(0), seed=args.seed)[2]
            for centered in (False, True):
                for subset, rows in (("full", torch.arange(image.size(0))),
                                     ("holdout103", hold)):
                    qi = image[rows] - (centers["image"] if centered else 0)
                    kt = text[rows] - (centers["text"] if centered else 0)
                    protocol = "centered" if centered else "raw"
                    pair_name = f"{gamma_spec}:{window_name}:{subset}:{protocol}"
                    report["results"][pair_name] = {
                        "gamma_image": gammas["image"],
                        "gamma_text": gammas["text"],
                        "i2t": metrics(qi, kt),
                        "t2i": metrics(kt, qi),
                    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    # Compact stdout for inspection without dumping full center vectors.
    for key, value in report["results"].items():
        if key.endswith(":full:raw") or key.endswith(":full:centered"):
            print(key, "i2t", value["i2t"]["top1"], "/", value["i2t"]["n"],
                  "t2i", value["t2i"]["top1"], "/", value["t2i"]["n"])


if __name__ == "__main__":
    main()
