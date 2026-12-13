#!/usr/bin/env python
"""Compare source and predictor pooled features with identical ridge readouts.

Generic CPU diagnostic: feature NPZs/PTs must provide aligned image/text rows.
The eval-internal split is only for comparing linear readability under one
protocol; it is NOT a clean train->eval generalization estimate.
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
from evaluation.teacher_bank import TeacherBank  # noqa: E402


def load_features(path: str) -> tuple[torch.Tensor, torch.Tensor]:
    if path.endswith(".npz"):
        d = np.load(path, allow_pickle=True)
        return (torch.from_numpy(d["image_source"]).float(),
                torch.from_numpy(d["text_source"]).float())
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d["image_final_mean"].float(), d["text_final_mean"].float()


def load_teachers(path: str):
    if path.endswith(".npz"):
        d = np.load(path, allow_pickle=True)
        return (torch.from_numpy(d["teacher_image"]).float(),
                torch.from_numpy(d["teacher_text_nomask"]).float())
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d["teacher_image"].float(), d["teacher_text_nomask"].float()


def split_rows(n=512, seed=123):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    return perm[:307], perm[307:409], perm[409:]


def fit_affine(x, y, lam):
    """Ridge on already selected fit rows; standardization uses those rows."""
    mx, sx = x.mean(0), x.std(0).clamp_min(1e-6)
    my, sy = y.mean(0), y.std(0).clamp_min(1e-6)
    xs = (x - mx) / sx
    ys = (y - my) / sy
    a = torch.linalg.solve(xs.t() @ xs + lam * torch.eye(xs.shape[1]),
                           xs.t() @ ys)
    w = (a * sy) / sx[:, None]
    b = my - mx @ w
    return w, b.squeeze(0)


def predict(x, affine):
    w, b = affine
    return x @ w + b


def r2(pred, true):
    sse = ((pred - true) ** 2).sum()
    base = ((true - true.mean(0)) ** 2).sum().clamp_min(1e-12)
    return float(1 - sse / base)


def retrieval(a, b, rows):
    """Paired retrieval with explicit a->b / b->a direction names.

    The caller decides what a/b mean (for example i2t query/text key or
    image-prediction/text-prediction).  Do not infer modality from these
    generic field names for the dual branch.
    """
    a, b = a[rows], b[rows]
    sim = F.normalize(a) @ F.normalize(b).t()
    lab = torch.arange(len(rows))
    n = len(rows)

    def one_direction(scores):
        correct = scores.argmax(1) == lab
        diag = scores.diag()
        other = (scores.sum(1) - diag) / max(n - 1, 1)
        return {
            "top1": int(correct.sum()),
            "n": n,
            "own_cos_mean": float(diag.mean()),
            "own_minus_other": float((diag - other).mean()),
        }

    ab = one_direction(sim)
    ba = one_direction(sim.t())
    return {
        "a_to_b": ab,
        "b_to_a": ba,
        # Convenience aliases for tables that only need top1 in both directions.
        "a_to_b_top1": ab["top1"],
        "b_to_a_top1": ba["top1"],
    }


def directional_rows(xi, xt, pi, pt):
    """Return i2t/t2i inputs; pred_i is image-target, pred_t text-target."""
    return {
        "source": {"i2t": xi, "t2i": xt, "dual_i": xi, "dual_t": xt},
        "pred": {"i2t": pt, "t2i": pi, "dual_i": pi, "dual_t": pt},
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--teachers", required=True)
    p.add_argument("--bank", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    xi, xt = load_features(args.source)
    pi, pt = load_features(args.pred)
    ti, tt = load_teachers(args.teachers)
    if not (len(xi) == len(xt) == len(pi) == len(pt) == len(ti) == len(tt)):
        raise ValueError("feature row counts differ")
    bank = TeacherBank.load(args.bank)
    r = bank.image_weight.float()
    d = r.shape[0]
    ki = F.layer_norm(ti @ r.t(), (d,))
    kt = F.layer_norm(tt @ r.t(), (d,))
    fit, val, ho = split_rows(len(xi))
    lams = [1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]
    report = {"protocol": "eval-internal 307/102/103; lambda val; refit fit+val",
              "n": len(xi), "rows": {"fit": fit.tolist(), "val": val.tolist(),
                                     "holdout": ho.tolist()}, "features": {}}
    # pred_i is the IMAGE-target prediction (text->image), while pred_t is
    # the TEXT-target prediction (image->text).  Source xi/xt instead denote
    # image/text encoder outputs, so their directional inputs differ.
    feature_rows = directional_rows(xi, xt, pi, pt)
    for name, rows_x in feature_rows.items():
        a, b = rows_x["i2t"], rows_x["t2i"]
        # Separate directional maps; lambda chosen by validation R2.
        maps = {}
        for direction, x, y in (("i2t", a, kt), ("t2i", b, ki)):
            choices = []
            for lam in lams:
                affine = fit_affine(x[fit], y[fit], lam)
                score = r2(predict(x[val], affine), y[val])
                choices.append((score, lam))
            lam = max(choices)[1]
            fitval = torch.cat([fit, val])
            affine = fit_affine(x[fitval], y[fitval], lam)
            pred_ho = predict(x[ho], affine)
            maps[direction] = (*affine, lam, r2(pred_ho, y[ho]))
            print(name, direction, "lam", lam, "R2ho", maps[direction][3])
        qi_all = predict(a, maps["i2t"][:2])
        qt_all = predict(b, maps["t2i"][:2])
        qi_fit_center = predict(a[fit], maps["i2t"][:2]).mean(0)
        qt_fit_center = predict(b[fit], maps["t2i"][:2]).mean(0)
        entry = {
            "i2t_lambda": maps["i2t"][2],
            "t2i_lambda": maps["t2i"][2],
            "i2t_r2_holdout": maps["i2t"][3],
            "t2i_r2_holdout": maps["t2i"][3],
            "teacher_key_i2t_none": retrieval(qi_all, kt, ho),
            "teacher_key_t2i_none": retrieval(qt_all, ki, ho),
            "teacher_key_i2t_query_center": retrieval(
                qi_all - qi_fit_center, kt, ho),
            "teacher_key_t2i_query_center": retrieval(
                qt_all - qt_fit_center, ki, ho),
            "teacher_key_i2t_query_and_key_center": retrieval(
                qi_all - qi_fit_center, kt - kt[fit].mean(0), ho),
            "teacher_key_t2i_query_and_key_center": retrieval(
                qt_all - qt_fit_center, ki - ki[fit].mean(0), ho),
            # qi predicts the TEXT key from image context, qt predicts the
            # IMAGE key from text context.  This is opposite-target agreement,
            # NOT C230's same-target dual (two maps to one shared teacher).
            "opposite_target_ridge_dual_none": retrieval(qi_all, qt_all, ho),
            "opposite_target_ridge_dual_query_center": retrieval(
                qi_all - qi_fit_center, qt_all - qt_fit_center, ho),
        }
        # Joint A uses pooled image+text rows and the same raw affine on both
        # sides.  This is distinct from the two directional maps above.
        joint = {}
        choices = []
        for lam in lams:
            affine = fit_affine(
                torch.cat([a[fit], b[fit]]), torch.cat([kt[fit], ki[fit]]), lam)
            score = 0.5 * (
                r2(predict(a[val], affine), kt[val])
                + r2(predict(b[val], affine), ki[val]))
            choices.append((score, lam))
        lam = max(choices)[1]
        fitval = torch.cat([fit, val])
        affine = fit_affine(
            torch.cat([a[fitval], b[fitval]]),
            torch.cat([kt[fitval], ki[fitval]]), lam)
        jqi = predict(a, affine)
        jqt = predict(b, affine)
        jci = jqi[fit].mean(0)
        jct = jqt[fit].mean(0)
        joint = {
            "lambda": lam,
            "i2t_r2_holdout": r2(jqi[ho], kt[ho]),
            "t2i_r2_holdout": r2(jqt[ho], ki[ho]),
            "teacher_key_i2t_query_and_key_center": retrieval(
                jqi - jci, kt - kt[fit].mean(0), ho),
            "teacher_key_t2i_query_and_key_center": retrieval(
                jqt - jct, ki - ki[fit].mean(0), ho),
            "dual_none": retrieval(jqi, jqt, ho),
            "dual_query_center": retrieval(jqi - jci, jqt - jct, ho),
        }
        entry["joint_shared"] = joint
        # Direct dual retrieval on unprojected same-space source/pred vectors.
        entry["raw_dual_none"] = retrieval(
            rows_x["dual_i"], rows_x["dual_t"], ho)
        report["features"][name] = entry
    # Paired common-mode diagnostics without fitting.
    for name, rows_x in feature_rows.items():
        a, b = rows_x["dual_i"], rows_x["dual_t"]
        ac, bc = a - a[fit].mean(0), b - b[fit].mean(0)
        report["features"][name]["centered_raw_dual"] = retrieval(ac, bc, ho)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                      for k, v in report["features"].items()}, indent=2))


if __name__ == "__main__":
    main()
