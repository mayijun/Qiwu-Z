#!/usr/bin/env python
"""Caption0-fit text->image ridge transfer to captions1-4 by text layer.

The map is fitted on train4096 caption0 rows and applied unchanged to every
caption of the same 512 eval images.  The primary target is fixed early image
embed, avoiding a simultaneous change of the target gallery.  This is a
read-only linear readout audit, not raw-Z alignment or a training proposal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.audit_prediction_readout import fit_affine, predict, r2  # noqa: E402
from dev.common.retrieval_geometry import deterministic_split  # noqa: E402
from dev.eval_multicaption_text_image import retrieval, summarize  # noqa: E402

LAYERS = ("embed", "frontend", "head", "final")


def load_torch_or_npz(path: str) -> dict:
    if path.endswith(".pt"):
        return torch.load(path, map_location="cpu", weights_only=False)
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def as_float(value) -> torch.Tensor:
    return torch.as_tensor(np.asarray(value)).float()


def paired_caption_delta(cap0_ranks, other_ranks, *, samples=5000, seed=279):
    """Paired RR(other)-RR(cap0), with image-level bootstrap."""
    a = 1.0 / torch.as_tensor(cap0_ranks, dtype=torch.float64).numpy()
    b = 1.0 / torch.as_tensor(other_ranks, dtype=torch.float64).numpy()
    delta = b - a
    n = delta.size
    if n == 0:
        raise ValueError("empty rank vector")
    rng = np.random.default_rng(seed)
    means = np.empty(int(samples), dtype=np.float64)
    for i in range(int(samples)):
        means[i] = delta[rng.integers(0, n, n)].mean()
    return {
        "n": int(n),
        "rr_cap0": float(a.mean()),
        "rr_other": float(b.mean()),
        "delta_rr": float(delta.mean()),
        "ci95": [float(x) for x in np.quantile(means, [0.025, 0.975])],
        "top1_cap0": int((np.asarray(cap0_ranks) == 1).sum()),
        "top1_other": int((np.asarray(other_ranks) == 1).sum()),
        "top1_delta": int((np.asarray(other_ranks) == 1).sum()
                          - (np.asarray(cap0_ranks) == 1).sum()),
        "other_better_count": int((b > a).sum()),
        "cap0_better_count": int((a > b).sum()),
        "ties": int((a == b).sum()),
        "samples": int(samples),
        "seed": int(seed),
        "unit": "same image; paired caption queries",
    }


def validate_gallery(gallery: dict, n_images: int, captions_per_image: int):
    rows = np.asarray(gallery["image_row"])
    indices = np.asarray(gallery["caption_index"])
    expected_rows = np.repeat(np.arange(n_images), captions_per_image)
    expected_idx = np.tile(np.arange(captions_per_image), n_images)
    if rows.size < expected_rows.size or indices.size < expected_idx.size:
        raise ValueError("gallery shorter than requested image/caption grid")
    if not np.array_equal(rows[:expected_rows.size], expected_rows):
        raise ValueError("gallery first rows must be image-major 0..N-1")
    if not np.array_equal(indices[:expected_idx.size], expected_idx):
        raise ValueError("gallery caption_index must be 0..C-1 per image")


def feature_sha(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def spearman(x, y):
    """Spearman rho with average ranks for ties; no scipy dependency."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3:
        return None

    def ranks(values):
        order = np.argsort(values, kind="mergesort")
        sorted_values = values[order]
        out = np.empty(values.size, dtype=np.float64)
        i = 0
        while i < values.size:
            j = i + 1
            while j < values.size and sorted_values[j] == sorted_values[i]:
                j += 1
            out[order[i:j]] = (i + j - 1) / 2.0 + 1.0
            i = j
        return out

    rx, ry = ranks(x), ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(rx @ ry / den) if den > 1e-12 else None


def build_length_audit(report, captions, n_images, cpi, *, samples=2000):
    """Describe caption-order length confounding and matched-length subsets."""
    if "caption" not in captions:
        return {"available": False, "reason": "gallery has no caption strings"}
    text = np.asarray(captions["caption"])[:n_images * cpi].reshape(n_images, cpi)
    lengths = np.asarray([[len(str(x)) for x in row] for row in text], dtype=np.int64)
    words = np.asarray([[len(str(x).split()) for x in row] for row in text], dtype=np.int64)
    primary = report["targets"]["embed"]["embed"]
    cap0_ranks = np.asarray(primary["per_caption"]["0"]["ranks"])
    out = {
        "available": True,
        "chars_mean_by_caption": lengths.mean(0).tolist(),
        "chars_median_by_caption": np.median(lengths, axis=0).tolist(),
        "words_mean_by_caption": words.mean(0).tolist(),
        "within_image_nonincreasing_fraction": float(
            np.mean(np.all(np.diff(lengths, axis=1) <= 0, axis=1))),
        "boundary": "Post-hoc nuisance audit. Subsets retain the full 512-image "
                    "gallery and restrict only queries; they do not create a "
                    "length-matched training set or isolate semantic equivalence.",
        "primary_embed_to_image_embed": {},
    }
    for c in range(1, cpi):
        other_ranks = np.asarray(primary["per_caption"][str(c)]["ranks"])
        length_delta = np.abs(lengths[:, c] - lengths[:, 0])
        rr_delta = 1.0 / other_ranks - 1.0 / cap0_ranks
        entry = {
            "spearman_abs_length_delta_vs_rr_delta": spearman(length_delta, rr_delta),
            "subsets": {},
        }
        for tol in (10, 20):
            mask = length_delta <= tol
            idx = np.flatnonzero(mask)
            if idx.size < 2:
                entry["subsets"][str(tol)] = {"n": int(idx.size), "available": False}
                continue
            subset = paired_caption_delta(
                cap0_ranks[idx], other_ranks[idx], samples=samples,
                seed=279000 + 100 * c + tol)
            subset.update({
                "n": int(idx.size),
                "available": True,
                "cap0_top1_subset": int((cap0_ranks[idx] == 1).sum()),
                "other_top1_subset": int((other_ranks[idx] == 1).sum()),
                "cap0_mrr_subset": float((1.0 / cap0_ranks[idx]).mean()),
                "other_mrr_subset": float((1.0 / other_ranks[idx]).mean()),
            })
            entry["subsets"][str(tol)] = subset
        out["primary_embed_to_image_embed"][str(c)] = entry
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True, help="train4096 paired .pt")
    p.add_argument("--eval-images", required=True, help="eval image layers .pt")
    p.add_argument("--captions", required=True,
                   help="NPZ with image_row/caption_index/text_<layer>_mean")
    p.add_argument("--output", required=True)
    p.add_argument("--n-images", type=int, default=512)
    p.add_argument("--captions-per-image", type=int, default=5)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--lambdas", default="0.001,0.01,0.1,1,10,100,1000")
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--bootstrap-seed", type=int, default=279)
    p.add_argument("--skip-identity-check", action="store_true",
                   help="only after independently establishing row identity; default checks cap0/final")
    args = p.parse_args(argv)

    n = args.n_images
    cpi = args.captions_per_image
    train = load_torch_or_npz(args.train)
    images = load_torch_or_npz(args.eval_images)
    captions = load_torch_or_npz(args.captions)
    validate_gallery(captions, n, cpi)

    image_embed = as_float(images["image_embed_mean"])[:n]
    if image_embed.size(0) != n:
        raise ValueError("eval image archive has fewer than n images")
    cap0_final = as_float(captions["text_final_mean"]).reshape(n, cpi, -1)[:, 0]
    eval_final = as_float(images["text_final_mean"])[:n]
    identity = {"checked": bool(not args.skip_identity_check)}
    if not args.skip_identity_check:
        if cap0_final.shape != eval_final.shape:
            raise ValueError("cap0/final and eval text final dimensions differ")
        max_abs = float((cap0_final - eval_final).abs().max())
        mean_abs = float((cap0_final - eval_final).abs().mean())
        identity.update({"max_abs_diff": max_abs, "mean_abs_diff": mean_abs})
        # Separate GPU export batches can differ by bf16 rounding, but not by a
        # whole row.  Keep a conservative numerical guard plus exact row order.
        if max_abs > 0.08:
            raise ValueError(f"caption0/final row identity guard failed max_abs={max_abs}")

    fit, val, _test = deterministic_split(int(as_float(train["text_embed_mean"]).size(0)),
                                          seed=args.seed)
    fitval = torch.cat([fit, val])
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]

    report = {
        "schema": "crosscaption-layer-transfer/v1",
        "n_images": n,
        "captions_per_image": cpi,
        "fit": {"fit_rows": int(fit.numel()), "val_rows": int(val.numel()),
                "fitval_rows": int(fitval.numel()), "seed": args.seed,
                "note": "internal 819 holdout not used for external scoring"},
        "row_identity": identity,
        "input_sha256": {
            "train": feature_sha(args.train),
            "eval_images": feature_sha(args.eval_images),
            "captions": feature_sha(args.captions),
        },
        "targets": {},
        "boundary": "Caption0-only train4096 fit; same affine map applied to all "
                    "captions; full 512-image gallery. Linear ridge readout only; "
                    "not raw Z, MI, semantics proof, dual prediction or decoder use.",
    }

    for target in ("embed", "same_layer"):
        report["targets"][target] = {}
        for source_layer in LAYERS:
            x_train = as_float(train[f"text_{source_layer}_mean"])
            if target == "embed":
                y_train = as_float(train["image_embed_mean"])
                y_eval = image_embed
            else:
                y_train = as_float(train[f"image_{source_layer}_mean"])
                y_eval = as_float(images[f"image_{source_layer}_mean"])[:n]
            choices = []
            for lam in lambdas:
                affine = fit_affine(x_train[fit], y_train[fit], lam)
                choices.append((r2(predict(x_train[val], affine), y_train[val]), lam))
            lam = max(choices)[1]
            affine = fit_affine(x_train[fitval], y_train[fitval], lam)
            center = y_train[fitval].mean(0)
            text_all = as_float(captions[f"text_{source_layer}_mean"])[:n * cpi]
            text = text_all.reshape(n, cpi, -1)
            per_caption = {}
            for c in range(cpi):
                pred = predict(text[:, c], affine)
                per_caption[str(c)] = summarize(retrieval(pred, y_eval, center))
            cap0 = per_caption["0"]
            deltas = {}
            for c in range(1, cpi):
                deltas[str(c)] = paired_caption_delta(
                    cap0["ranks"], per_caption[str(c)]["ranks"],
                    samples=args.bootstrap,
                    seed=args.bootstrap_seed + 1000 * LAYERS.index(source_layer) + c)
            mean_ranks_other = np.mean(
                [np.asarray(per_caption[str(c)]["ranks"]) for c in range(1, cpi)], axis=0)
            # Mean RR, not mean rank, is the preregistered primary summary.
            mean_rr_other = np.mean(
                [1.0 / np.asarray(per_caption[str(c)]["ranks"], dtype=np.float64)
                 for c in range(1, cpi)], axis=0)
            cap0_rr = 1.0 / np.asarray(cap0["ranks"], dtype=np.float64)
            delta = mean_rr_other - cap0_rr
            rng = np.random.default_rng(args.bootstrap_seed + 9000 + LAYERS.index(source_layer))
            boots = np.empty(int(args.bootstrap), dtype=np.float64)
            for b in range(int(args.bootstrap)):
                idx = rng.integers(0, n, n)
                boots[b] = delta[idx].mean()
            mean_summary = {
                "delta_rr_mean_c1_minus_c0": float(delta.mean()),
                "ci95": [float(x) for x in np.quantile(boots, [0.025, 0.975])],
                "mean_rr_cap0": float(cap0_rr.mean()),
                "mean_rr_c1_c4": float(mean_rr_other.mean()),
                "mean_top1_c1_c4": float(np.mean([per_caption[str(c)]["top1"]
                                                  for c in range(1, cpi)])),
                "cap0_top1": int(cap0["top1"]),
                "samples": int(args.bootstrap),
                "seed": args.bootstrap_seed + 9000 + LAYERS.index(source_layer),
            }
            report["targets"][target][source_layer] = {
                "lambda": lam,
                "val_choices": [{"lambda": l, "r2": s} for s, l in choices],
                "fitval_r2_centered": float(r2(predict(x_train[fitval], affine), y_train[fitval])),
                "external_cap0_r2_centered": float(r2(predict(text[:, 0], affine), y_eval)),
                "per_caption": per_caption,
                "paired_vs_cap0": deltas,
                "mean_c1_c4": mean_summary,
            }
        print(f"done target={target}", flush=True)

    primary = report["targets"]["embed"]["embed"]["mean_c1_c4"]
    ci_lo, ci_hi = primary["ci95"]
    individual = report["targets"]["embed"]["embed"]["paired_vs_cap0"]
    if ci_lo > -0.01 and all(
            individual[str(c)]["top1_delta"] > -10 for c in range(1, cpi)):
        verdict = "preserved_under_preregistered_rr_noninferiority_and_top1_guard"
    elif ci_hi < 0 or (
            sum(individual[str(c)]["ci95"][1] < 0 for c in range(1, cpi)) >= 3
            and primary["cap0_top1"] - primary["mean_top1_c1_c4"] >= 10):
        verdict = "degraded_wording_dependence_supported"
    else:
        verdict = "inconclusive_or_mixed"
    report["primary_verdict"] = verdict
    report["primary_decision_numbers"] = primary
    report["length_nuisance_audit"] = build_length_audit(
        report, captions, n, cpi)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"verdict": verdict, "primary": primary,
                      "output": args.output}, indent=2))


if __name__ == "__main__":
    main()
