#!/usr/bin/env python3
"""Length-stratified pair-assignment null for paired pooled features.

Fits ordinary affine ridge maps on one paired archive, then evaluates the same
full-gallery score matrix under global and within-length pair reassignment.
Singleton length strata remain in the gallery but are excluded from the primary
eligible queries for that null.  Optional quadratic length residualization is
fitted on training rows only.

This is a finite-sample nuisance audit, not a causal deconfounding or MI test.
"""
from __future__ import annotations

import argparse
import hashlib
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

LAYERS = ("embed", "frontend", "head", "final")
DIRECTIONS = {
    "i2t": ("image", "text"),
    "t2i": ("text", "image"),
}


def feature_key(modality: str, layer: str) -> str:
    return f"{modality}_{layer}_mean"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_archive(path: str, layers=LAYERS, length_key="text_length"):
    if path.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            data = {k: torch.from_numpy(z[k]) for k in z.files
                    if k != "metadata" and z[k].dtype.kind in "fiu"}
    else:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(blob, dict):
            raise ValueError(f"{path}: expected a feature dictionary")
        data = {k: v for k, v in blob.items() if torch.is_tensor(v)}
    if length_key not in data:
        raise ValueError(f"{path}: missing {length_key}")
    lengths = data[length_key].long().reshape(-1)
    out = {}
    n = int(lengths.numel())
    if n < 5:
        raise ValueError(f"{path}: need at least 5 rows, got {n}")
    for modality in ("image", "text"):
        for layer in layers:
            key = feature_key(modality, layer)
            if key not in data:
                raise ValueError(f"{path}: missing {key}")
            value = data[key].float().cpu()
            if value.ndim != 2 or value.size(0) != n:
                raise ValueError(f"{path}: bad shape for {key}: {tuple(value.shape)}, n={n}")
            if not torch.isfinite(value).all():
                raise ValueError(f"{path}: non-finite values in {key}")
            out[(modality, layer)] = value
    if torch.any(lengths < 0):
        raise ValueError(f"{path}: negative {length_key}")
    return out, lengths


def length_design(lengths: torch.Tensor) -> torch.Tensor:
    """Quadratic length nuisance; affine centering is handled by fit_affine."""
    x = lengths.float().reshape(-1, 1) / 64.0
    return torch.cat([x, x.square()], dim=1)


def residualize(x: torch.Tensor, nuisance: torch.Tensor, affine) -> torch.Tensor:
    return x - predict(nuisance, affine)


def select_lambda(x, y, train, val, lambdas):
    choices = []
    for lam in lambdas:
        affine = fit_affine(x[train], y[train], lam)
        score = r2(predict(x[val], affine), y[val])
        choices.append((float(score), float(lam)))
    best_score, best_lambda = max(choices, key=lambda item: (item[0], item[1]))
    return best_lambda, {
        "selected": best_lambda,
        "validation_r2": best_score,
        "choices": [{"lambda": lam, "r2": score} for score, lam in choices],
    }


def score_matrix(pred: torch.Tensor, true: torch.Tensor, center: torch.Tensor):
    pc = F.normalize(pred.double() - center.double(), dim=1)
    tc = F.normalize(true.double() - center.double(), dim=1)
    return pc @ tc.t()


def ranks_for_assignment(scores: torch.Tensor, assignment: torch.Tensor,
                         queries: torch.Tensor) -> torch.Tensor:
    own = scores[queries, assignment[queries]]
    # All gallery rows remain candidates, including singleton-length rows.
    return (scores[queries] >= own[:, None]).sum(dim=1).long()


def rank_summary(ranks: torch.Tensor) -> dict:
    r = ranks.double()
    return {
        "n": int(r.numel()),
        "top1": int((ranks == 1).sum()),
        "top5": int((ranks <= 5).sum()),
        "mrr": float((1.0 / r).mean()),
        "mean_rank_1based": float(r.mean()),
    }


def make_assignment(lengths: torch.Tensor, width: int, generator: torch.Generator):
    """Permute row identities inside floor(length/width) strata."""
    n = lengths.numel()
    assignment = torch.arange(n)
    strata = torch.unique(lengths // int(width))
    for stratum in strata.tolist():
        group = torch.nonzero(lengths // int(width) == stratum, as_tuple=False).flatten()
        if group.numel() > 1:
            perm = torch.randperm(group.numel(), generator=generator)
            assignment[group] = group[perm]
    return assignment


def null_distribution(scores: torch.Tensor, lengths: torch.Tensor, *,
                      width: int | None, permutations: int, seed: int,
                      include_values=False):
    n = lengths.numel()
    if width is None:
        eligible = torch.arange(n)
    else:
        _, counts = torch.unique(lengths // int(width), return_counts=True)
        multi = counts > 1
        groups = torch.unique(lengths // int(width))[multi]
        eligible = torch.cat([
            torch.nonzero(lengths // int(width) == g, as_tuple=False).flatten()
            for g in groups.tolist()
        ]) if groups.numel() else torch.empty(0, dtype=torch.long)
    if eligible.numel() == 0:
        return {"valid": False, "reason": "no length stratum with >=2 rows",
                "eligible_n": 0}
    identity = torch.arange(n)
    observed_ranks = ranks_for_assignment(scores, identity, eligible)
    observed = rank_summary(observed_ranks)
    gen = torch.Generator().manual_seed(int(seed))
    null = []
    for _ in range(int(permutations)):
        if width is None:
            assignment = torch.randperm(n, generator=gen)
        else:
            assignment = make_assignment(lengths, width, gen)
        ranks = ranks_for_assignment(scores, assignment, eligible)
        null.append(rank_summary(ranks))
    mrr = torch.tensor([row["mrr"] for row in null], dtype=torch.float64)
    top1 = torch.tensor([row["top1"] for row in null], dtype=torch.float64)
    p_mrr = float((1 + int((mrr >= observed["mrr"]).sum())) / (len(null) + 1))
    p_top1 = float((1 + int((top1 >= observed["top1"]).sum())) / (len(null) + 1))
    out = {
        "valid": True,
        "width": width,
        "eligible_n": int(eligible.numel()),
        "excluded_singleton_or_nonmulti_n": int(n - eligible.numel()),
        "observed": observed,
        "null": {
            "permutations": int(permutations),
            "seed": int(seed),
            "mrr_mean": float(mrr.mean()),
            "mrr_p95": float(torch.quantile(mrr, 0.95)),
            "top1_mean": float(top1.mean()),
            "top1_p95": float(torch.quantile(top1, 0.95)),
            "empirical_p_mrr": p_mrr,
            "empirical_p_top1": p_top1,
        },
    }
    if include_values:
        out["null"]["mrr_values"] = [row["mrr"] for row in null]
        out["null"]["top1_values"] = [row["top1"] for row in null]
        out["observed_ranks"] = observed_ranks.tolist()
    return out


def evaluate_scores(scores, lengths, args, include_values=False):
    return {
        "all_rows_identity": rank_summary(ranks_for_assignment(
            scores, torch.arange(lengths.numel()), torch.arange(lengths.numel()))),
        "global": null_distribution(
            scores, lengths, width=None, permutations=args.permutations,
            seed=args.seed, include_values=include_values),
        "exact": null_distribution(
            scores, lengths, width=1, permutations=args.permutations,
            seed=args.seed, include_values=include_values),
        "width2": null_distribution(
            scores, lengths, width=2, permutations=args.permutations,
            seed=args.seed, include_values=include_values),
    }


def evaluate_map(x, y, fitval, windows, lengths_fitval, args, lambdas,
                 *, residualize_length=False):
    train, val = args._train, args._val
    x_fit, y_fit = x, y
    nuisance_info = None
    if residualize_length:
        nx = length_design(args._lengths)
        # X and Y share the paired row-length label, but fit separate maps.
        ax = fit_affine(nx[train], x[train], args.nuisance_lambda)
        ay = fit_affine(nx[train], y[train], args.nuisance_lambda)
        x_select = x.clone()
        y_select = y.clone()
        x_select[train] = residualize(x[train], nx[train], ax)
        y_select[train] = residualize(y[train], nx[train], ay)
        x_select[val] = residualize(x[val], nx[val], ax)
        y_select[val] = residualize(y[val], nx[val], ay)
        lam, selection = select_lambda(
            x_select, y_select, train, val, lambdas)
        afx = fit_affine(nx[fitval], x[fitval], args.nuisance_lambda)
        afy = fit_affine(nx[fitval], y[fitval], args.nuisance_lambda)
        x_fit = residualize(x[fitval], nx[fitval], afx)
        y_fit = residualize(y[fitval], nx[fitval], afy)
        affine = fit_affine(x_fit, y_fit, lam)
        center = y_fit.mean(0)
        nuisance_info = {
            "degree": 2,
            "lambda": args.nuisance_lambda,
            "selection_fit_rows": "train only",
            "final_fit_rows": "fit+val",
        }
    else:
        lam, selection = select_lambda(x, y, train, val, lambdas)
        affine = fit_affine(x[fitval], y[fitval], lam)
        center = y[fitval].mean(0)

    result = {
        "lambda": lam,
        "selection": selection,
        "fit_n": int(fitval.numel()),
        "nuisance": nuisance_info,
        "windows": {},
    }
    for name, (xw, yw, lw) in windows.items():
        if residualize_length:
            nxw = length_design(lw)
            xw_use = residualize(xw, nxw, afx)
            yw_use = residualize(yw, nxw, afy)
        else:
            xw_use, yw_use = xw, yw
        pred = predict(xw_use, affine)
        scores = score_matrix(pred, yw_use, center)
        result["windows"][name] = {
            "n": int(xw.size(0)),
            "r2_centered_about_rows": r2(pred, yw_use),
            **evaluate_scores(scores, lw, args),
        }
    return result


def evaluate_length_only(y, lengths, fitval, windows, args, lambdas):
    train, val = args._train, args._val
    design_all = length_design(lengths)
    lam, selection = select_lambda(design_all, y, train, val, lambdas)
    affine = fit_affine(design_all[fitval], y[fitval], lam)
    center = y[fitval].mean(0)
    out = {"lambda": lam, "selection": selection, "windows": {}}
    for name, (_, yw, lw) in windows.items():
        # The x for a window is its own length; windows store x/y features, so
        # reconstruct the length design from lw and predict the target y.
        pred = predict(length_design(lw), affine)
        scores = score_matrix(pred, yw, center)
        out["windows"][name] = {
            "n": int(yw.size(0)),
            "r2_centered_about_rows": r2(pred, yw),
            "observed_only": rank_summary(ranks_for_assignment(
                scores, torch.arange(lw.numel()), torch.arange(lw.numel()))),
        }
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--window", action="append", required=True,
                   help="name=path; may be repeated; external only")
    p.add_argument("--output", required=True)
    p.add_argument("--layers", default=",".join(LAYERS))
    p.add_argument("--length-key", default="text_length")
    p.add_argument("--seed", type=int, default=275)
    p.add_argument("--split-seed", type=int, default=123)
    p.add_argument("--permutations", type=int, default=200)
    p.add_argument("--lambdas", default="0.001,0.01,0.1,1,10,100,1000")
    p.add_argument("--nuisance-lambda", type=float, default=1e-6)
    p.add_argument("--include-values", action="store_true")
    args = p.parse_args(argv)
    if args.permutations < 1:
        p.error("--permutations must be >=1")
    layers = tuple(x.strip() for x in args.layers.split(",") if x.strip())
    unknown = set(layers) - set(LAYERS)
    if unknown:
        p.error(f"unknown layers: {sorted(unknown)}")
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    train_data, train_lengths = load_archive(args.train, layers, args.length_key)
    train, val, internal = deterministic_split(train_lengths.numel(), seed=args.split_seed)
    fitval = torch.cat([train, val])
    args._train, args._val = train, val
    args._lengths = train_lengths

    windows = {}
    source_windows = {}
    for spec in args.window:
        if "=" not in spec:
            p.error("--window requires name=path")
        name, path = spec.split("=", 1)
        if name in windows:
            p.error(f"duplicate window {name}")
        data, lengths = load_archive(path, layers, args.length_key)
        windows[name] = (data, lengths, path)
        source_windows[name] = {
            "path": path, "sha256": sha256(path), "n": int(lengths.numel()),
            "length_min": int(lengths.min()), "length_max": int(lengths.max()),
        }

    report = {
        "schema": "paired-length-nuisance-null/v1",
        "source": {
            "train": {"path": args.train, "sha256": sha256(args.train),
                      "n": int(train_lengths.numel())},
            "windows": source_windows,
        },
        "protocol": {
            "layers": list(layers), "directions": list(DIRECTIONS),
            "split_seed": args.split_seed,
            "train_n": int(train.numel()), "val_n": int(val.numel()),
            "internal_holdout_n": int(internal.numel()),
            "fitval_n": int(fitval.numel()),
            "lambdas": lambdas, "permutations": args.permutations,
            "null_seed": args.seed, "length_key": args.length_key,
            "full_gallery": True,
            "boundary": "Length strata preserve the complete gallery and reassign only pair labels. Singleton/nonmulti rows remain candidates; observed/null primary queries exclude them. Not causal deconfounding, MI, prefix/row-order/semantic-duplication control or decoder-use evidence.",
        },
        "results": {},
    }

    for layer in layers:
        report["results"][layer] = {}
        for direction, (x_mod, y_mod) in DIRECTIONS.items():
            x, y = train_data[(x_mod, layer)], train_data[(y_mod, layer)]
            eval_map = {}
            for name, (data, lengths, _path) in windows.items():
                eval_map[name] = (data[(x_mod, layer)], data[(y_mod, layer)], lengths)
            raw = evaluate_map(
                x, y, fitval, eval_map, train_lengths[fitval], args, lambdas)
            residual = evaluate_map(
                x, y, fitval, eval_map, train_lengths[fitval], args, lambdas,
                residualize_length=True)
            length_only = evaluate_length_only(
                y, train_lengths, fitval, eval_map, args, lambdas)
            report["results"][layer][direction] = {
                "raw": raw,
                "length_residualized_quadratic": residual,
                "length_only_target": length_only,
            }
            print(f"done {layer} {direction} lambda={raw['lambda']} "
                  f"resid_lambda={residual['lambda']}", flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"saved {output}")


if __name__ == "__main__":
    main()
