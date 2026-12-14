#!/usr/bin/env python
"""Text->image audit across multiple captions of the same image.

The primary map is fitted on caption0 text Z -> image teacher features and is
then applied unchanged to every caption.  The main comparison is caption0
versus the mean of the five predicted teacher vectors.  This is deliberately
not an equal-cost single-caption benchmark for the ensemble arms.

All paths are CLI arguments.  Eval-internal fitting is a diagnostic only and
is not a train-manifest -> held-out generalization estimate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.audit_prediction_readout import fit_affine, predict, r2  # noqa: E402
from dev.common.retrieval_geometry import deterministic_split  # noqa: E402


def load_npz(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        return {k: data[k] for k in data.files}


def as_tensor(value) -> torch.Tensor:
    return torch.from_numpy(np.asarray(value)).float()


def paired_rr_bootstrap(cap0_ranks, ensemble_ranks, *, samples=4000,
                        seed=20261213):
    """Paired per-query reciprocal-rank improvement ensemble - cap0."""
    a = 1.0 / torch.as_tensor(cap0_ranks, dtype=torch.float64)
    b = 1.0 / torch.as_tensor(ensemble_ranks, dtype=torch.float64)
    delta = (b - a).numpy()
    n = len(delta)
    rng = np.random.default_rng(seed)
    means = np.empty(int(samples), dtype=np.float64)
    for i in range(int(samples)):
        means[i] = delta[rng.integers(0, n, n)].mean()
    return {
        "n": n,
        "mean_rr_cap0": float(a.mean()),
        "mean_rr_ensemble": float(b.mean()),
        "mean_rr_delta": float(delta.mean()),
        "paired_bootstrap95_delta": [float(x) for x in np.quantile(
            means, [0.025, 0.975])],
        "samples": int(samples),
        "seed": seed,
        "unit": "image query; paired holdout rows",
    }


def retrieval(pred, true, center, *, cosine=True):
    """Square paired retrieval; diagonal is the correct image."""
    pred = pred.double() - center.double()
    true = true.double() - center.double()
    if cosine:
        pred = F.normalize(pred, dim=1)
        true = F.normalize(true, dim=1)
    scores = pred @ true.t()
    labels = torch.arange(scores.size(0))
    ranks = (scores >= scores.diag()[:, None]).sum(1).long()
    diag = scores.diag()
    other = (scores.sum(1) - diag) / max(scores.size(1) - 1, 1)
    return {
        "n": int(scores.size(0)),
        "top1": int((ranks == 1).sum()),
        "mrr": float((1.0 / ranks.double()).mean()),
        "mean_rank_1based": float(ranks.double().mean()),
        "own_minus_other": float((diag - other).mean()),
        "ranks": ranks.tolist(),
        "scores": scores,
    }


def summarize(result, *, keep_scores=False):
    out = {k: v for k, v in result.items() if k not in ("ranks", "scores")}
    out["ranks"] = result["ranks"]
    if keep_scores:
        out["scores"] = result["scores"].tolist()
    return out


def fit_map(x, y, train, val, fitval, lambdas):
    choices = []
    for lam in lambdas:
        affine = fit_affine(x[train], y[train], lam)
        choices.append((r2(predict(x[val], affine), y[val]), lam))
    lam = max(choices)[1]
    affine = fit_affine(x[fitval], y[fitval], lam)
    return {
        "affine": affine, "lambda": lam,
        "val_choices": [{"lambda": l, "r2": s} for s, l in choices],
        "center_y": y[fitval].mean(0),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gallery", required=True)
    p.add_argument("--student", required=True)
    p.add_argument("--teachers", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--n-images", type=int, required=True)
    p.add_argument("--captions-per-image", type=int, default=5)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--lambdas", default="0.001,0.01,0.1,1,10,100,1000")
    p.add_argument("--bootstrap", type=int, default=4000)
    args = p.parse_args(argv)

    n = args.n_images
    cpi = args.captions_per_image
    gallery = load_npz(args.gallery)
    student = load_npz(args.student)
    teachers = load_npz(args.teachers)
    text_all = as_tensor(student["text_final_mean"])
    image_t = as_tensor(teachers["teacher_image"])[:n]
    expected_rows = np.repeat(np.arange(n), cpi)
    expected_idx = np.tile(np.arange(cpi), n)
    if not np.array_equal(gallery["image_row"][:n * cpi], expected_rows):
        raise ValueError("gallery image_row is not image-major contiguous")
    if not np.array_equal(gallery["caption_index"][:n * cpi], expected_idx):
        raise ValueError("gallery caption_index is not 0..C-1 per image")
    if text_all.size(0) < n * cpi or image_t.size(0) != n:
        raise ValueError("feature row counts do not match requested n-images")
    text = text_all[:n * cpi].reshape(n, cpi, -1)

    train, val, test = deterministic_split(n, seed=args.seed)
    fitval = torch.cat([train, val])
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    model = fit_map(text[:, 0], image_t, train, val, fitval, lambdas)
    affine = model["affine"]
    center = model["center_y"]

    preds = {c: predict(text[test, c], affine) for c in range(cpi)}
    true_test = image_t[test]
    per_caption = {
        str(c): summarize(retrieval(preds[c], true_test, center))
        for c in range(cpi)
    }
    mean_pred = torch.stack([preds[c] for c in range(cpi)]).mean(0)
    ensemble = retrieval(mean_pred, true_test, center)
    cap0 = retrieval(preds[0], true_test, center)
    rr = paired_rr_bootstrap(cap0["ranks"], ensemble["ranks"],
                             samples=args.bootstrap, seed=args.seed + 991)

    # Score-level ensembles use the same centered true gallery as the main
    # retrieval; no holdout-fitted weights or caption selection are used.
    score_mean = torch.stack([
        retrieval(preds[c], true_test, center)["scores"] for c in range(cpi)
    ]).mean(0)
    score_max = torch.stack([
        retrieval(preds[c], true_test, center)["scores"] for c in range(cpi)
    ]).max(0).values

    def scores_to_result(scores):
        labels = torch.arange(scores.size(0))
        ranks = (scores >= scores.diag()[:, None]).sum(1).long()
        return {"top1": int((ranks == 1).sum()),
                "mrr": float((1.0 / ranks.double()).mean()),
                "ranks": ranks.tolist()}

    mean_z = text.mean(1)
    mean_input_pred = predict(mean_z[test], affine)
    mean_input = retrieval(mean_input_pred, true_test, center)
    mean_model = fit_map(mean_z, image_t, train, val, fitval, lambdas)
    mean_model_pred = predict(mean_z[test], mean_model["affine"])
    mean_model_mean = retrieval(mean_model_pred, true_test, mean_model["center_y"])
    mean_model_cap0_pred = predict(text[test, 0], mean_model["affine"])
    mean_model_cap0 = retrieval(
        mean_model_cap0_pred, true_test, mean_model["center_y"])

    report = {
        "schema": "multicaption-text-image-audit/v1",
        "n_images": n,
        "captions_per_image": cpi,
        "split": {"fit": train.tolist(), "val": val.tolist(),
                  "fitval": fitval.tolist(), "holdout": test.tolist()},
        "primary_map": {
            "train_input": "caption0 text_final_mean",
            "target": "image teacher",
            "lambda": model["lambda"],
            "val_choices": model["val_choices"],
            "fit_rows": int(fitval.numel()),
            "center": "fit+val image teacher mean",
        },
        "primary": {
            "cap0": summarize(cap0),
            "mean_prediction": summarize(ensemble),
            "paired_rr": rr,
            "decision_thresholds": {
                "top1_gain_min": 5, "ensemble_top1_min": 10,
                "paired_mr_ci_lower_gt": 0.0,
            },
        },
        "per_caption_same_map": per_caption,
        "score_ensemble": {
            "mean": scores_to_result(score_mean),
            "max": scores_to_result(score_max),
        },
        "mean_input_through_cap0_map": summarize(mean_input),
        "mean_trained_map": {
            "lambda": mean_model["lambda"],
            "mean_input": summarize(mean_model_mean),
            "cap0_input": summarize(mean_model_cap0),
        },
        "boundary": (
            "Five-caption/mean arms use extra annotations and are not equal-cost "
            "single-caption inference. Eval-internal ridge fitting is not "
            "train-manifest generalization. Retrieval is an interface diagnostic, "
            "not raw Z alignment, semantic proof, MI or decoder use."),
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "lambda": model["lambda"],
        "cap0_top1": cap0["top1"],
        "mean_pred_top1": ensemble["top1"],
        "paired_rr": rr,
        "mean_input_top1": mean_input["top1"],
        "mean_trained_mean_top1": mean_model_mean["top1"],
    }, indent=2))


if __name__ == "__main__":
    main()
