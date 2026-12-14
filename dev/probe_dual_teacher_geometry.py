#!/usr/bin/env python
"""Compare independent student predictions in a shared native teacher space.

Unlike direct image-Z vs text-Z retrieval, each modality gets its own ridge map
to the SAME teacher target.  The maps are fitted independently on train, lambda
is selected on val, and all reported pairs use holdout rows only.

This is a finite linear probe.  It does not evaluate an existing model head,
prove mutual information, or show that the decoder uses either prediction.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.information_probe import LinearRidgeProbe
from dev.common.retrieval_geometry import (
    deterministic_split,
    retrieval_metrics,
)
from dev.probe_reader_source_information import load_feature_archive


def _scores(pred_i, pred_t, center, *, mode):
    if mode == "centered_dot":
        return (pred_i - center) @ (pred_t - center).t()
    if mode == "centered_cosine":
        return torch.nn.functional.normalize(pred_i - center, dim=-1) @ \
            torch.nn.functional.normalize(pred_t - center, dim=-1).t()
    if mode == "cosine":
        return torch.nn.functional.normalize(pred_i.double(), dim=-1) @ \
            torch.nn.functional.normalize(pred_t.double(), dim=-1).t()
    raise ValueError(mode)


def _pair_rows(pred_i, pred_t, center):
    """Per-row own/donor-independent paired cosine and centered margins."""
    pi = torch.nn.functional.normalize(pred_i.double(), dim=-1)
    pt = torch.nn.functional.normalize(pred_t.double(), dim=-1)
    cos = pi @ pt.t()
    own = cos.diag()
    other = (cos.sum(1) - own) / max(cos.size(0) - 1, 1)
    ci, ct = pred_i.double() - center, pred_t.double() - center
    raw = ci @ ct.t()
    cown = raw.diag()
    cother = (raw.sum(1) - cown) / max(raw.size(0) - 1, 1)
    return {
        "cosine_own_minus_other": [float(x) for x in own - other],
        "centered_own_minus_other": [float(x) for x in cown - cother],
        "cosine_own": [float(x) for x in own],
        "centered_own": [float(x) for x in cown],
    }


def mean_caption_teacher(captions, image_rows, caption_index, *,
                         row_offset, n):
    """Return exactly n row-ordered per-image means for a contiguous window.

    The gallery is ordered ``global_image_row * 5 + caption_index``.  Explicit
    validation prevents silently mixing windows when student features start at
    a nonzero global row.  This is an empirical five-caption mean, not a claim
    that the mean is an exhaustive semantic target.
    """
    caps = torch.as_tensor(captions).double()
    rows = torch.as_tensor(image_rows, dtype=torch.long)
    idx = torch.as_tensor(caption_index, dtype=torch.long)
    if caps.ndim != 2 or rows.ndim != 1 or idx.ndim != 1:
        raise ValueError("captions must be [rows,d] and row/index must be vectors")
    if caps.size(0) != rows.numel() or rows.numel() != idx.numel():
        raise ValueError("caption gallery arrays have inconsistent lengths")
    keep = (rows >= row_offset) & (rows < row_offset + n)
    caps, rows, idx = caps[keep], rows[keep], idx[keep]
    expected_rows = torch.arange(row_offset, row_offset + n).repeat_interleave(5)
    expected_idx = torch.arange(5).repeat(n)
    if rows.numel() != expected_rows.numel():
        raise ValueError(
            f"expected {5*n} gallery rows in [{row_offset},{row_offset+n}), "
            f"got {rows.numel()}")
    if not torch.equal(rows, expected_rows) or not torch.equal(idx, expected_idx):
        raise ValueError(
            "gallery must contain exactly five ordered captions for every "
            f"global image row [{row_offset},{row_offset+n})")
    return caps.reshape(n, 5, -1).mean(dim=1)


def fit_maps(arrays, train, val, test, target_name, sources, lambdas,
             *, refit_trainval=False, extra_evaluation=None):
    maps = {}
    y = arrays[target_name].double()
    fit_rows = torch.cat([train, val]) if refit_trainval else train
    for source in sources:
        x = arrays[source].double()
        probe = LinearRidgeProbe(x[train], y[train])
        best, grid = probe.fit_select(
            x[val], y[val], lambdas=lambdas, gamma_factors=[])
        selection = dict(best)
        if refit_trainval:
            # Keep the validation-selected scalar lambda, but refit both
            # standardization and coefficients on train+val.  Test rows remain
            # untouched; this is a secondary sample-efficiency sensitivity.
            lam = float(best["lambda"])
            probe = LinearRidgeProbe(x[fit_rows], y[fit_rows])
            best = {"lambda": lam, "dual": probe.d > probe.n}
            if best["dual"]:
                gram = probe.x @ probe.x.t()
                gram = 0.5 * (gram + gram.t())
                eigvals, eigvecs = torch.linalg.eigh(gram)
                uy = eigvecs.t() @ probe.y
                alpha = eigvecs @ (uy / (
                    eigvals.clamp_min(0) + lam).unsqueeze(1))
                best["alpha"] = alpha
            else:
                xtx = probe.x.t() @ probe.x
                xty = probe.x.t() @ probe.y
                best["coef"] = torch.linalg.solve(
                    xtx + lam * torch.eye(
                        xtx.size(0), dtype=xtx.dtype, device=probe.device), xty)
        pred_std = probe.predict(x[test], best)
        pred = (pred_std * probe.y_stats["std"].cpu()
                + probe.y_stats["mean"].cpu())
        true = y[test]
        center = probe.y_stats["mean"].cpu()
        self_metrics = retrieval_metrics(
            (pred - center) @ (true - center).t())
        def r2_for(rows):
            pred_rows = (probe.predict(x[rows], best)
                         * probe.y_stats["std"].cpu()
                         + probe.y_stats["mean"].cpu())
            true_rows = y[rows]
            return {
                "n": int(rows.numel()),
                "r2_raw": float(1.0 - (pred_rows - true_rows).square().sum() /
                                true_rows.square().sum().clamp_min(1e-12)),
                "r2_centered_about_rows": float(
                    1.0 - (pred_rows - true_rows).square().sum() /
                    (true_rows - true_rows.mean(0)).square().sum().clamp_min(1e-12)),
            }

        fit_stats = {
            "fit": r2_for(fit_rows),
            "train_original": r2_for(train),
            "val": r2_for(val),
            "internal_holdout": r2_for(test),
        }
        if extra_evaluation is not None:
            for label, (x_extra, y_extra) in extra_evaluation.items():
                # External arrays have their own rows but the SAME source and
                # target dimensions.  The probe/scaler/coefficients stay fixed.
                if source not in x_extra:
                    fit_stats[label] = {
                        "available": False,
                        "reason": f"external archive lacks {source}",
                    }
                    continue
                xe = x_extra[source].double()
                pred_extra = (probe.predict(xe, best)
                              * probe.y_stats["std"].cpu()
                              + probe.y_stats["mean"].cpu())
                true_extra = y_extra.double()
                center_extra = probe.y_stats["mean"].cpu()
                self_extra = retrieval_metrics(
                    (pred_extra - center_extra)
                    @ (true_extra - center_extra).t())
                fit_stats[label] = {
                    "n": int(xe.size(0)),
                    "r2_raw": float(1.0 - (pred_extra - true_extra).square().sum() /
                                    true_extra.square().sum().clamp_min(1e-12)),
                    "r2_centered_about_rows": float(
                        1.0 - (pred_extra - true_extra).square().sum() /
                        (true_extra - true_extra.mean(0)).square().sum().clamp_min(1e-12)),
                    "self_vs_true_centered_dot": {
                        "i2t_top1": self_extra["i2t"]["top1_count"],
                        "t2i_top1": self_extra["t2i"]["top1_count"],
                        "i2t_mrr": self_extra["i2t"]["mrr"],
                        "t2i_mrr": self_extra["t2i"]["mrr"],
                    },
                }
        maps[source] = {
            "pred": pred,
            "true": true,
            "center": center,
            "self_vs_true": self_metrics,
            "row_fit_stats": fit_stats,
            "selected": {k: v for k, v in best.items()
                         if k not in ("coef", "alpha", "score")},
            "lambda_selected_on_train_only": selection["lambda"],
            "fit_rows": int(fit_rows.numel()),
            "refit_trainval": bool(refit_trainval),
            "grid": grid,
            "r2_raw": float(1.0 - (pred - true).square().sum() /
                            true.square().sum().clamp_min(1e-12)),
            "r2_centered": float(
                1.0 - (pred - true).square().sum() /
                (true - true.mean(0)).square().sum().clamp_min(1e-12)),
        }
    return maps


def _agreement_stats(pi, pt, true, center):
    """Paired prediction agreement and shared-teacher residual diagnostics."""
    pc_i = pi.double() - center
    pc_t = pt.double() - center
    tc = true.double() - center
    ni = torch.nn.functional.normalize(pc_i, dim=-1)
    nt = torch.nn.functional.normalize(pc_t, dim=-1)
    nt_true = torch.nn.functional.normalize(tc, dim=-1)
    pred_cos = (ni * nt).sum(1)
    img_true_cos = (ni * nt_true).sum(1)
    txt_true_cos = (nt * nt_true).sum(1)
    # Per-row scalar projections onto the true teacher direction.  Comparing
    # these avoids interpreting 768-dimensional Euclidean error as agreement.
    return {
        "prediction_cosine_mean": float(pred_cos.mean()),
        "prediction_cosine_median": float(pred_cos.median()),
        "image_pred_true_cosine_mean": float(img_true_cos.mean()),
        "text_pred_true_cosine_mean": float(txt_true_cos.mean()),
        "prediction_cosine": [float(x) for x in pred_cos],
        "image_pred_true_cosine": [float(x) for x in img_true_cos],
        "text_pred_true_cosine": [float(x) for x in txt_true_cos],
    }


def evaluate_pair(image_map, text_map):
    pi, pt = image_map["pred"], text_map["pred"]
    # Each map has its own train target standardization, but both targets are
    # the same teacher rows, so their fitted centers should agree up to dtype.
    center = image_map["center"]
    out = {
        "center_max_abs_diff": float((center - text_map["center"]).abs().max()),
        "cosine": retrieval_metrics(_scores(pi, pt, center, mode="cosine"),
                                    include_ranks=True),
        "teacher_mean_centered": retrieval_metrics(
            _scores(pi, pt, center, mode="centered_dot"), include_ranks=True),
        "centered_cosine": retrieval_metrics(
            _scores(pi, pt, center, mode="centered_cosine")),
        "image_pred_vs_true_target": retrieval_metrics(
            _scores(pi, image_map["true"], center, mode="centered_dot")),
        "text_pred_vs_true_target": retrieval_metrics(
            _scores(pt, text_map["true"], center, mode="centered_dot")),
        "r2_raw_image_map": image_map["r2_raw"],
        "r2_raw_text_map": text_map["r2_raw"],
        "r2_centered_image_map": image_map["r2_centered"],
        "r2_centered_text_map": text_map["r2_centered"],
        "records": _pair_rows(pi, pt, center),
        "agreement": _agreement_stats(pi, pt, image_map["true"], center),
    }
    # A fixed row permutation tests whether the paired diagonal matters while
    # preserving each prediction's marginal geometry.
    gen = torch.Generator().manual_seed(20261212)
    null = []
    for seed in range(3):
        perm = torch.randperm(pi.size(0), generator=gen)
        null.append({
            "seed": seed,
            "cosine_mean_top1": float(
                (retrieval_metrics(_scores(pi[perm], pt, center, mode="cosine"))
                 ["mean_top1"])),
            "centered_mean_top1": float(
                (retrieval_metrics(_scores(pi[perm], pt, center,
                                           mode="centered_dot"))["mean_top1"])),
        })
    out["row_permutation_null"] = null
    return out


def decomposition_retrieval(scores):
    """Square retrieval metrics with row ranks for error stratification."""
    return retrieval_metrics(scores, include_ranks=True)


def prediction_error_decomposition(image_map, text_map, *, permutations=20):
    """Oracle substitutions and residual pairing for two teacher-space maps.

    Let pc=p-y and qc=q-y after applying the SAME teacher center.  Then
    pc qc^T = yy^T + y(q-y)^T + (p-y)y^T + (p-y)(q-y)^T exactly.
    The oracle y rows are holdout ground truth and are diagnostic only.
    """
    p = image_map["pred"].double()
    q = text_map["pred"].double()
    y = image_map["true"].double()
    if y.shape != q.shape or image_map["true"].shape != text_map["true"].shape:
        raise ValueError("error decomposition requires aligned image/text true targets")
    if not torch.allclose(y, text_map["true"].double(), atol=1e-6):
        raise ValueError("image/text true teacher rows are not aligned")
    center = image_map["center"].double()
    if not torch.allclose(center, text_map["center"].double(), atol=1e-6):
        raise ValueError("image/text map centers differ; decomposition needs one coordinate system")
    pc, qc, yc = p - center, q - center, y - center
    ei, et = pc - yc, qc - yc

    def remove_own_teacher_direction(residual):
        # Per-row projection onto that row's TRUE teacher direction.  This is
        # an oracle diagnostic: it removes the common shrinkage/anti-teacher
        # component before asking whether the remaining errors pair across
        # modalities.  It does not use other rows' labels or fit a transform.
        denom = (yc * yc).sum(1, keepdim=True).clamp_min(1e-12)
        alpha = (residual * yc).sum(1, keepdim=True) / denom
        return residual - alpha * yc, alpha.squeeze(1)

    ri, ai = remove_own_teacher_direction(ei)
    rt, at = remove_own_teacher_direction(et)
    matrices = {
        "full_pred_pred": pc @ qc.t(),
        "pred_true_text": pc @ yc.t(),
        "true_image_pred_text": yc @ qc.t(),
        "true_true": yc @ yc.t(),
        "residual_residual": ei @ et.t(),
        "orthogonal_residual_residual": ri @ rt.t(),
        "orthogonal_residual_cosine": (
            torch.nn.functional.normalize(ri, dim=-1)
            @ torch.nn.functional.normalize(rt, dim=-1).t()),
    }
    out = {name: decomposition_retrieval(scores)
           for name, scores in matrices.items()}

    own_terms = {
        "true_true_yy": (yc * yc).sum(1),
        "true_cross_y_et": (yc * et).sum(1),
        "error_cross_ei_y": (ei * yc).sum(1),
        "residual_ei_et": (ei * et).sum(1),
    }
    reconstructed = torch.stack(list(own_terms.values())).sum(0)
    exact_own = (pc * qc).sum(1)
    out["own_score_decomposition"] = {
        **{key: {"mean": float(value.mean()),
                 "mean_abs": float(value.abs().mean()),
                 "l2_total": float(value.norm())}
           for key, value in own_terms.items()},
        "full_own_mean": float(exact_own.mean()),
        "reconstruction_max_abs_error": float(
            (reconstructed - exact_own).abs().max()),
        "note": "Per-query diagonal terms sum exactly to full own score; "
                "matrix/Frobenius components need not be orthogonal.",
    }

    # Self ranks use each prediction as query against the TRUE text gallery.
    self_i = decomposition_retrieval(pc @ yc.t())
    self_t = decomposition_retrieval(qc @ yc.t())
    out["self_image_to_true"] = self_i
    out["self_text_to_true"] = self_t
    # For each direction, query-side correctness uses i2t ranks and
    # gallery-side correctness uses t2i ranks of the corresponding p-y/q-y
    # matrix.  For i2t: p query and q gallery; for t2i: q query and p gallery.
    for direction in ("i2t", "t2i"):
        dual_rank = torch.tensor(out["full_pred_pred"][direction]["ranks"])
        if direction == "i2t":
            ir = torch.tensor(self_i["i2t"]["ranks"])
            tr = torch.tensor(self_t["t2i"]["ranks"])
        else:
            ir = torch.tensor(self_i["t2i"]["ranks"])
            tr = torch.tensor(self_t["i2t"]["ranks"])
        groups = {}
        for label, mask in (
                ("both_top1", (ir == 1) & (tr == 1)),
                ("image_top1_only", (ir == 1) & (tr != 1)),
                ("text_top1_only", (ir != 1) & (tr == 1)),
                ("neither_top1", (ir != 1) & (tr != 1)),
                ("both_top5", (ir <= 5) & (tr <= 5))):
            count = int(mask.sum())
            ranks = dual_rank[mask].double()
            groups[label] = {
                "n": count,
                "dual_top1": float((ranks == 1).float().mean()) if count else None,
                "dual_mrr": float((1.0 / ranks).mean()) if count else None,
                "dual_mean_rank": float(ranks.mean()) if count else None,
                "self_image_top1": float((ir[mask] == 1).float().mean()) if count else None,
                "self_text_top1": float((tr[mask] == 1).float().mean()) if count else None,
            }
        out[f"conditional_{direction}"] = groups

    gen = torch.Generator().manual_seed(20261213)
    null = []
    for seed in range(permutations):
        perm = torch.randperm(p.size(0), generator=gen)
        scores = ei[perm] @ et.t()
        metrics = retrieval_metrics(scores)
        orth_scores = ri[perm] @ rt.t()
        orth_metrics = retrieval_metrics(orth_scores)
        null.append({
            "seed": seed,
            "mean_top1": float(metrics["mean_top1"]),
            "mean_mrr": float(metrics["mean_mrr"]),
            "i2t_own_minus_other": float(metrics["i2t_own_minus_other"]),
            "t2i_own_minus_other": float(metrics["t2i_own_minus_other"]),
            "orthogonal_mean_top1": float(orth_metrics["mean_top1"]),
            "orthogonal_mean_mrr": float(orth_metrics["mean_mrr"]),
            "orthogonal_i2t_own_minus_other": float(
                orth_metrics["i2t_own_minus_other"]),
            "orthogonal_t2i_own_minus_other": float(
                orth_metrics["t2i_own_minus_other"]),
        })
    out["residual_row_permutation_null"] = null
    out["orthogonal_residual_projection"] = {
        "alpha_image_mean": float(ai.mean()),
        "alpha_text_mean": float(at.mean()),
        "alpha_image_std": float(ai.std(unbiased=False)),
        "alpha_text_std": float(at.std(unbiased=False)),
        "note": "alpha is the per-row projection of e=p-y onto the true "
                "centered y; negative means shrinkage/anti-teacher residual. "
                "Orthogonal residual is an oracle diagnostic, not a trainable target.",
    }
    out["boundary"] = (
        "true-text substitution and self-correct strata are holdout-oracle "
        "diagnostics, not deployable methods; post-hoc strata may select easy rows.")
    return out


def direct_z_baseline(arrays, train, test, source_pairs=None):
    """No-learned-map retrieval on the same holdout; train means only."""
    out = {}
    if source_pairs is None:
        source_pairs = [
            ("image_source", "text_source"),
            ("image_prez", "text_prez"),
        ]
    for image_source, text_source in source_pairs:
        xi = arrays[image_source].double()
        xt = arrays[text_source].double()
        mi = xi[train].mean(0)
        mt = xt[train].mean(0)
        pi, pt = xi[test], xt[test]
        out[f"{image_source}__VS__{text_source}"] = {
            "raw_cosine": retrieval_metrics(
                _scores(pi, pt, torch.zeros_like(mi), mode="cosine")),
            "train_mean_centered_cosine": retrieval_metrics(
                _scores(pi - mi, pt - mt, torch.zeros_like(mi),
                        mode="cosine")),
        }
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student-npz", required=True)
    p.add_argument("--teacher-npz", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--lambdas", default="0.01,0.1,1,10,100,1000")
    p.add_argument("--label", default="")
    p.add_argument("--text-target", choices=("first", "caption_mean"),
                   default="first",
                   help="first=no-mask teacher_text; caption_mean=five-caption mean")
    p.add_argument("--gallery-npz",
                   help="C207 gallery required for --text-target caption_mean")
    p.add_argument("--gallery-caption-key", default="teacher_text_nomask",
                   help="caption teacher key in --teacher-npz")
    p.add_argument("--row-offset", type=int, default=None,
                   help="global gallery image row of student row 0; default: first student row index")
    p.add_argument("--targets", default="text,image",
                   help="comma-separated targets: text,image")
    p.add_argument("--image-sources", default="image_source,image_prez",
                   help="comma-separated image feature keys")
    p.add_argument("--text-sources", default="text_source,text_prez",
                   help="comma-separated text feature keys")
    p.add_argument("--error-decomposition", action="store_true",
                   help="add oracle substitutions, residual pairing and self-correct strata")
    p.add_argument("--refit-trainval", action="store_true",
                   help="secondary sensitivity: refit standardization/coef on train+val with original selected lambda")
    p.add_argument("--external-student",
                   help="optional second feature archive scored with the fixed train-fit maps; no selection/refit")
    p.add_argument("--external-teacher",
                   help="teacher archive for --external-student; rows must align with that student")
    p.add_argument("--skip-direct-z", action="store_true",
                   help="skip raw direct-Z pairs (needed when comparing different widths across modalities)")
    args = p.parse_args(argv)

    arrays, meta = load_feature_archive(args.student_npz)
    teachers, tmeta = load_feature_archive(args.teacher_npz)
    n = int(meta["n"])
    def row_indices(m):
        rows = m.get("row_indices")
        if rows is not None:
            return list(rows)
        start = int(m.get("skip", 0) or 0)
        return list(range(start, start + n))

    student_rows = row_indices(meta)
    if student_rows != list(range(student_rows[0], student_rows[0] + n)):
        raise ValueError("caption target requires contiguous student row_indices")
    row_offset = student_rows[0] if args.row_offset is None else args.row_offset
    if row_offset != student_rows[0]:
        raise ValueError("explicit row-offset disagrees with student row_indices")
    selected_targets = {x.strip() for x in args.targets.split(",") if x.strip()}
    if not selected_targets or not selected_targets <= {"text", "image"}:
        raise ValueError("--targets must be a subset of text,image")
    if args.text_target == "first" or "image" in selected_targets:
        if int(tmeta["n"]) != n:
            raise ValueError("student/teacher row count mismatch")
        teacher_rows = row_indices(tmeta)
        if student_rows != teacher_rows:
            raise ValueError(f"student/teacher row_indices mismatch: "
                             f"{student_rows[:3]} vs {teacher_rows[:3]}")
    if args.text_target == "caption_mean":
        if not args.gallery_npz:
            raise ValueError("--gallery-npz is required for caption_mean")
        import numpy as np
        gallery = np.load(args.gallery_npz, allow_pickle=True)
        arrays["teacher_text"] = mean_caption_teacher(
            teachers[args.gallery_caption_key], gallery["image_row"],
            gallery["caption_index"], row_offset=row_offset, n=n)
    else:
        arrays["teacher_text"] = teachers["teacher_text_nomask"]
    if "image" in args.targets.split(","):
        arrays["teacher_image"] = teachers["teacher_image"]
    external = None
    if args.external_student or args.external_teacher:
        if not (args.external_student and args.external_teacher):
            raise ValueError("--external-student and --external-teacher must be given together")
        external_arrays, external_meta = load_feature_archive(args.external_student)
        external_teachers, external_tmeta = load_feature_archive(args.external_teacher)
        if int(external_meta["n"]) != int(external_tmeta["n"]):
            raise ValueError("external student/teacher row count mismatch")
        external_arrays["teacher_text"] = external_teachers["teacher_text_nomask"]
        external_arrays["teacher_image"] = external_teachers["teacher_image"]
        external = {"fixed_eval512": external_arrays}
        report_external = {
            "student_meta": external_meta, "teacher_meta": external_tmeta,
            "selection": "none; fixed train4096 probe, scaler, lambda and coefficients",
        }
    else:
        report_external = None
    train, val, test = deterministic_split(n, seed=args.seed)
    lambdas = [float(x) for x in args.lambdas.split(",")]
    sources_i = [x.strip() for x in args.image_sources.split(",") if x.strip()]
    sources_t = [x.strip() for x in args.text_sources.split(",") if x.strip()]
    missing = [key for key in sources_i + sources_t if key not in arrays]
    if missing:
        raise KeyError(f"missing student source arrays: {sorted(set(missing))}")
    report = {
        "schema": "dual-teacher-prediction-geometry/v1",
        "label": args.label,
        "text_target": args.text_target,
        "refit_trainval": bool(args.refit_trainval),
        "row_offset": row_offset,
        "student_meta": meta,
        "teacher_meta": tmeta,
        "external_evaluation": report_external,
        "split": {"train": train.tolist(), "val": val.tolist(),
                  "holdout": test.tolist()},
        "targets": {},
        "direct_z_holdout": None if args.skip_direct_z else direct_z_baseline(
            arrays, train, test,
            source_pairs=[(si, st) for si in sources_i for st in sources_t]),
        "boundary": "Independent finite ridge predictions; not model heads, "
                    "direct Z retrieval, MI, decoder use or semantic proof.",
    }
    target_specs = []
    if "text" in selected_targets:
        target_specs.append(("teacher_text", sources_i, sources_t))
    if "image" in selected_targets:
        target_specs.append(("teacher_image", sources_i, sources_t))
    for target, ti, tt in target_specs:
        extra = None if external is None else {
            label: (archive, archive[target])
            for label, archive in external.items()
        }
        maps = fit_maps(arrays, train, val, test, target,
                        sorted(set(ti + tt)), lambdas,
                        refit_trainval=args.refit_trainval,
                        extra_evaluation=extra)
        target_out = {"maps": {}, "pairs": {}}
        for source, result in maps.items():
            target_out["maps"][source] = {
                k: v for k, v in result.items()
                if k not in ("pred", "true", "center", "grid")}
            target_out["maps"][source]["selected"] = result["selected"]
            target_out["maps"][source]["self_vs_true"] = result["self_vs_true"]
        for si in ti:
            for st in tt:
                key = f"{si}__VS__{st}"
                pair_result = evaluate_pair(maps[si], maps[st])
                if args.error_decomposition and target == "teacher_text":
                    pair_result["error_decomposition"] = \
                        prediction_error_decomposition(maps[si], maps[st])
                target_out["pairs"][key] = pair_result
                h = target_out["pairs"][key]["teacher_mean_centered"]
                c = target_out["pairs"][key]["cosine"]
                print(f"{target} {key}: cos={c['mean_top1']:.3f} "
                      f"centered={h['mean_top1']:.3f} "
                      f"MRR={h['mean_mrr']:.3f}", flush=True)
        report["targets"][target] = target_out
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
