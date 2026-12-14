#!/usr/bin/env python3
"""Decompose train4096 linear readout across cached student layers.

This is a generic, parameterized diagnostic over paired feature archives.  It
fits affine ridge maps on a train split, selects lambda on validation, refits
on train+val, and scores fixed transforms on named external windows.

Two complementary questions are kept separate:

1. source-anchored: X_source_layer -> fixed other-modality embed target;
2. fixed-bridge target gallery: a single early-embed crossmodal bridge is held
   fixed while only the other-modality target gallery is reconstructed from
   each layer.

No model, checkpoint or optimizer state is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.audit_prediction_readout import fit_affine, predict, r2  # noqa: E402
from dev.common.retrieval_geometry import deterministic_split  # noqa: E402

LAYERS = ("embed", "frontend", "head", "final")
MODALITIES = ("image", "text")


def feature_key(modality: str, layer: str) -> str:
    return f"{modality}_{layer}_mean"


def load_archive(path: str, layers=LAYERS):
    if path.endswith(".npz"):
        import numpy as np
        with np.load(path, allow_pickle=False) as z:
            # Ignore string/object metadata arrays; only feature tensors are
            # consumed below and missing feature keys still fail explicitly.
            data = {}
            for modality in MODALITIES:
                for layer in layers:
                    key = feature_key(modality, layer)
                    if key in z.files:
                        data[key] = torch.from_numpy(z[key])
    else:
        data = torch.load(path, map_location="cpu", weights_only=False)
    out = {}
    n = None
    for modality in MODALITIES:
        for layer in layers:
            key = feature_key(modality, layer)
            if key not in data:
                raise ValueError(f"{path}: missing {key}")
            value = data[key].detach().float().cpu()
            if value.ndim != 2:
                raise ValueError(f"{key}: expected [n,d], got {tuple(value.shape)}")
            if n is None:
                n = value.size(0)
            if value.size(0) != n:
                raise ValueError(f"{path}: row mismatch for {key}")
            if not torch.isfinite(value).all():
                raise ValueError(f"{path}: non-finite values in {key}")
            out[(modality, layer)] = value
    return out


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def retrieval(pred, true, center, *, nulls=20, seed=270):
    """Centered cosine ranks and gallery permutation null.

    ``pred`` and ``true`` are corresponding rows.  The supplied training target
    mean ``center`` is fixed for both query and gallery; no eval-row centering
    is performed here.
    """
    pc = F.normalize(pred.double() - center.double(), dim=1)
    tc = F.normalize(true.double() - center.double(), dim=1)
    scores = pc @ tc.t()

    def metrics(matrix):
        # Ties use the same conservative convention as C259: all scores >= the
        # diagonal count toward rank, including tied other candidates.
        ranks = (matrix >= matrix.diag()[:, None]).sum(1).long()
        return {
            "top1": int((ranks == 1).sum()),
            "n": int(ranks.numel()),
            "mrr": float((1.0 / ranks.double()).mean()),
            "mean_rank_1based": float(ranks.double().mean()),
            "ranks": ranks.tolist(),
            "own_cos_mean": float(matrix.diag().mean()),
            "other_cos_mean": float(
                ((matrix.sum(1) - matrix.diag()) / max(matrix.size(1) - 1, 1)).mean()),
        }

    result = metrics(scores)
    null = []
    gen = torch.Generator().manual_seed(seed)
    for index in range(nulls):
        perm = torch.randperm(scores.size(1), generator=gen)
        item = metrics(scores[:, perm])
        null.append({"seed": index, "top1": item["top1"], "mrr": item["mrr"]})
    result["gallery_permutation_null"] = null
    return result


def tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().float().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def prediction_stats(pred, true):
    return {
        "n": int(true.size(0)),
        "r2_raw": float(1.0 - (pred - true).square().sum() /
                        true.square().sum().clamp_min(1e-12)),
        # This centers about the CURRENT rows' target mean.  It is descriptive
        # and intentionally distinct from fixed-center retrieval scoring.
        "r2_centered_about_rows": r2(pred, true),
    }


def fit_map(train_data, x_key, y_key, train_idx, val_idx, fitval_idx, lambdas):
    x, y = train_data[x_key], train_data[y_key]
    choices = []
    for lam in lambdas:
        affine = fit_affine(x[train_idx], y[train_idx], lam)
        score = r2(predict(x[val_idx], affine), y[val_idx])
        choices.append((score, lam))
    best_score, best_lambda = max(choices, key=lambda item: (item[0], item[1]))
    affine = fit_affine(x[fitval_idx], y[fitval_idx], best_lambda)
    center = y[fitval_idx].mean(0)
    return {
        "affine": affine,
        "center": center,
        "selected_lambda": float(best_lambda),
        "validation_r2": float(best_score),
        "validation_choices": [
            {"lambda": float(lam), "r2": float(score)} for score, lam in choices
        ],
        "fit_stats": prediction_stats(predict(x[fitval_idx], affine), y[fitval_idx]),
    }


def bootstrap_rank_gain(mean_ranks, flat_ranks, *, seed=270, samples=5000):
    """Paired reciprocal-rank gain: first layer minus second layer."""
    a = torch.as_tensor(mean_ranks, dtype=torch.float64)
    b = torch.as_tensor(flat_ranks, dtype=torch.float64)
    if a.shape != b.shape or a.numel() < 2:
        return None
    delta = 1.0 / a - 1.0 / b
    n = a.numel()
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, n, (samples, n), generator=gen)
    means = delta[idx].mean(1)
    lo, hi = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64))
    return {
        "n": n,
        "reciprocal_rank_gain_mean": float(delta.mean()),
        "first_better_count": int((delta > 0).sum()),
        "second_better_count": int((delta < 0).sum()),
        "ties": int((delta == 0).sum()),
        "bootstrap95": [float(lo), float(hi)],
    }


def classify_stage_changes(records, primary_windows=("w1", "test")):
    """Apply the preregistered paired-rank rule to grouped stage records."""
    groups = {}
    for item in records:
        if item["window"] not in primary_windows:
            continue
        key = (item["kind"], item["source"], item.get("gallery"), item["stage"])
        groups.setdefault(key, []).append(item)
    assessments = []
    for (kind, source, gallery, stage), items in sorted(groups.items()):
        by_window = {item["window"]: item for item in items}
        assessment = {
            "kind": kind, "source": source, "gallery": gallery, "stage": stage,
            "windows": sorted(by_window),
        }
        if any(w not in by_window for w in primary_windows):
            assessment["verdict"] = "insufficient_primary_windows"
        else:
            values = [by_window[w]["reciprocal_rank_gain_mean"] for w in primary_windows]
            intervals = [by_window[w]["bootstrap95"] for w in primary_windows]
            positive_sig = [lo > 0 for lo, hi in intervals]
            negative_sig = [hi < 0 for lo, hi in intervals]
            same_positive = all(v > 0 for v in values)
            same_negative = all(v < 0 for v in values)
            if any(positive_sig) and any(negative_sig):
                verdict = "opposite_significant_effects"
            elif same_positive and any(positive_sig):
                verdict = "reproducible_readout_loss"
            elif same_negative and any(negative_sig):
                verdict = "reproducible_readout_gain"
            else:
                verdict = "no_stable_rank_difference"
            assessment["verdict"] = verdict
        assessment["results"] = items
        assessments.append(assessment)
    return assessments


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--windows", nargs="+", required=True,
                   help="NAME=PATH external paired feature archives")
    p.add_argument("--output", required=True)
    p.add_argument("--lambdas", default="0.001,0.01,0.1,1,10,100,1000")
    p.add_argument("--nulls", type=int, default=20)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args(argv)

    lambdas = [float(v) for v in args.lambdas.split(",") if v.strip()]
    if not lambdas or any(v <= 0 for v in lambdas):
        raise SystemExit("--lambdas must contain positive values")
    train_data = load_archive(args.train)
    n = train_data[("image", "embed")].size(0)
    train_idx, val_idx, hold_idx = deterministic_split(n, seed=args.seed)
    fitval_idx = torch.cat([train_idx, val_idx])
    windows = {}
    window_paths = {}
    for spec in args.windows:
        name, path = spec.split("=", 1)
        if name in windows:
            raise SystemExit(f"duplicate window: {name}")
        windows[name] = load_archive(path)
        if windows[name][("image", "embed")].size(0) == 0:
            raise SystemExit(f"empty window: {name}")
        window_paths[name] = path

    report = {
        "schema": "layer-paired-information-decomposition/v1",
        "source": {
            "analyzer": {"path": str(Path(__file__).resolve()), "sha256": sha256(__file__)},
            "torch_version": torch.__version__,
            "train": {"path": args.train, "sha256": sha256(args.train)},
            "windows": {name: {"path": path, "sha256": sha256(path)}
                        for name, path in window_paths.items()},
            "layers": list(LAYERS),
        },
        "protocol": {
            "n": n, "seed": args.seed,
            "n_train": int(train_idx.numel()), "n_val": int(val_idx.numel()),
            "n_fitval": int(fitval_idx.numel()), "n_internal_holdout": int(hold_idx.numel()),
            "train_indices": train_idx.tolist(), "val_indices": val_idx.tolist(),
            "internal_holdout_indices": hold_idx.tolist(),
            "lambdas": lambdas, "nulls": args.nulls,
            "pooling": "cached masked/no-mask as exported by C259; this analyzer does not infer masks",
            "target_centering": "fixed train+val target mean for external retrieval",
        },
        "maps": {},
        "results": {"self_reconstruction": {}, "source_anchored": {}, "fixed_bridge": {}},
        "paired_stage_changes": [],
        "stage_assessments": [],
        "boundary": "Affine readable information only; no MI, causal attribution, "
                    "nonlinear upper bound, decoder use or training efficacy.",
    }

    def evaluate_map(map_obj, data, source_key, target_key, *, null_seed):
        pred = predict(data[source_key], map_obj["affine"])
        true = data[target_key]
        return {
            "prediction": prediction_stats(pred, true),
            "retrieval": retrieval(pred, true, map_obj["center"],
                                   nulls=args.nulls, seed=null_seed),
        }

    # 1. Same-modality reconstruction to early embed.
    reconstructors = {}
    for modality in MODALITIES:
        for layer in LAYERS:
            name = f"{modality}_{layer}_to_embed"
            map_obj = fit_map(
                train_data, (modality, layer), (modality, "embed"),
                train_idx, val_idx, fitval_idx, lambdas)
            reconstructors[(modality, layer)] = map_obj
            report["maps"][name] = {
                "kind": "self_reconstruction", "modality": modality, "layer": layer,
                "selected_lambda": map_obj["selected_lambda"],
                "validation_r2": map_obj["validation_r2"], "fit": map_obj["fit_stats"],
                "validation_choices": map_obj["validation_choices"],
            }
            for window_name, data in windows.items():
                report["results"]["self_reconstruction"].setdefault(name, {})[window_name] = \
                    evaluate_map(map_obj, data, (modality, layer), (modality, "embed"),
                                 null_seed=270)

    # 2. Source-anchored crossmodal maps; target is always other-modality embed.
    bridges = {}
    for source in MODALITIES:
        target = "text" if source == "image" else "image"
        for layer in LAYERS:
            name = f"{source}_{layer}_to_{target}_embed"
            map_obj = fit_map(
                train_data, (source, layer), (target, "embed"),
                train_idx, val_idx, fitval_idx, lambdas)
            if layer == "embed":
                bridges[source] = map_obj
            report["maps"][name] = {
                "kind": "source_anchored_crossmodal", "source": source,
                "target": target, "layer": layer,
                "selected_lambda": map_obj["selected_lambda"],
                "validation_r2": map_obj["validation_r2"], "fit": map_obj["fit_stats"],
                "validation_choices": map_obj["validation_choices"],
            }
            for window_name, data in windows.items():
                report["results"]["source_anchored"].setdefault(name, {})[window_name] = \
                    evaluate_map(map_obj, data, (source, layer), (target, "embed"),
                                 null_seed=270)

    # 3. Fixed early-embed bridge; replace only target gallery reconstruction.
    for query_source in MODALITIES:
        gallery_target = "text" if query_source == "image" else "image"
        bridge = bridges[query_source]
        for window_name, data in windows.items():
            query_pred = predict(data[(query_source, "embed")], bridge["affine"])
            query_hash = tensor_sha256(query_pred)
            true_embed = data[(gallery_target, "embed")]
            identity = retrieval(query_pred, true_embed, bridge["center"],
                                 nulls=args.nulls, seed=270)
            base_name = f"{query_source}_query_{gallery_target}_gallery_identity"
            report["results"]["fixed_bridge"].setdefault(base_name, {})[window_name] = {
                "prediction": prediction_stats(query_pred, true_embed),
                "retrieval": identity, "query_prediction_sha256": query_hash,
                "bridge_lambda": bridge["selected_lambda"],
            }
            for gallery_layer in LAYERS:
                reconstructor = reconstructors[(gallery_target, gallery_layer)]
                gallery = predict(data[(gallery_target, gallery_layer)],
                                  reconstructor["affine"])
                name = f"{query_source}_query_{gallery_target}_gallery_{gallery_layer}"
                report["results"]["fixed_bridge"].setdefault(name, {})[window_name] = {
                    "prediction": prediction_stats(gallery, true_embed),
                    "retrieval": retrieval(query_pred, gallery, bridge["center"],
                                           nulls=args.nulls, seed=270),
                    "query_prediction_sha256": query_hash,
                    "gallery_prediction_sha256": tensor_sha256(gallery),
                    "bridge_lambda": bridge["selected_lambda"],
                    "reconstruction_lambda": reconstructor["selected_lambda"],
                }

    # Paired stage changes use source-anchored ranks with the SAME fixed target
    # embed.  This isolates source-layer readout while holding target fixed.
    for window_name in windows:
        for source in MODALITIES:
            target = "text" if source == "image" else "image"
            for first, second, stage in (
                ("frontend", "head", "frontend_to_head"),
                ("head", "final", "head_to_final"),
            ):
                first_name = f"{source}_{first}_to_{target}_embed"
                second_name = f"{source}_{second}_to_{target}_embed"
                a = report["results"]["source_anchored"][first_name][window_name]["retrieval"]
                b = report["results"]["source_anchored"][second_name][window_name]["retrieval"]
                report["paired_stage_changes"].append({
                    "kind": "source_anchored",
                    "window": window_name, "source": source, "stage": stage,
                    "first": first, "second": second,
                    "first_top1": a["top1"], "second_top1": b["top1"],
                    **bootstrap_rank_gain(a["ranks"], b["ranks"]),
                })

    # Target-gallery stage changes hold the early-embed query predictions
    # fixed.  Here ``source`` denotes the query modality and ``gallery`` the
    # reconstructed target modality.
    for window_name in windows:
        for query_source in MODALITIES:
            gallery = "text" if query_source == "image" else "image"
            for first, second, stage in (
                ("frontend", "head", "frontend_to_head"),
                ("head", "final", "head_to_final"),
            ):
                first_name = f"{query_source}_query_{gallery}_gallery_{first}"
                second_name = f"{query_source}_query_{gallery}_gallery_{second}"
                a = report["results"]["fixed_bridge"][first_name][window_name]["retrieval"]
                b = report["results"]["fixed_bridge"][second_name][window_name]["retrieval"]
                qa = report["results"]["fixed_bridge"][first_name][window_name][
                    "query_prediction_sha256"]
                qb = report["results"]["fixed_bridge"][second_name][window_name][
                    "query_prediction_sha256"]
                if qa != qb:
                    raise RuntimeError("fixed-bridge query hash changed across galleries")
                report["paired_stage_changes"].append({
                    "kind": "fixed_target_gallery",
                    "window": window_name, "source": query_source,
                    "gallery": gallery, "stage": stage,
                    "first": first, "second": second,
                    "first_top1": a["top1"], "second_top1": b["top1"],
                    **bootstrap_rank_gain(a["ranks"], b["ranks"]),
                })

    report["stage_assessments"] = classify_stage_changes(report["paired_stage_changes"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"[done] {out} ({out.stat().st_size} bytes)")
    for name, by_window in report["results"]["source_anchored"].items():
        if not name.startswith("image_"):
            continue
        values = []
        for window_name in windows:
            item = by_window[window_name]["retrieval"]
            values.append(f"{window_name}={item['top1']}/{item['n']}")
        print(name, " ".join(values))


if __name__ == "__main__":
    main()
