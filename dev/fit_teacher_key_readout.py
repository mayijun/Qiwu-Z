"""Fit a frozen shared linear readout from content Z to teacher keys.

Read-only analysis for the sample-level alignment route.  The readout maps
content pooled Z (d) to the teacher-key space (k) and is fitted on a training
feature dump only; the fixed eval holdout is never used for fitting.  This tool
does not train the encoder and does not modify any checkpoint.

Inputs
------
--train-features : .pt dump from `dev/probe_teacher_ridge.py --feature-dump`
                   (needs image_final_mean, text_final_mean, teacher_image,
                   teacher_text_nomask).
--eval-content   : .npz with image_source/text_source (p0h content Z rows).
--eval-teacher   : .npz with teacher_image/teacher_text_nomask rows.
--teacher-bank   : versioned TeacherBank artifact providing the frozen key map R.
--output         : JSON report.
--save-map       : optional .pt with raw A/b for the shared readout.

The fit target is the actual paired objective: z_i -> k_t and z_t -> k_i.
Ridge lambda is selected on a held-out slice of the *training* rows; the eval
holdout is reported only.  A high eval dual retrieval means the frozen readout
is a viable interface; it does not prove raw content-Z alignment.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.teacher_bank import TeacherBank


def _retrieval(q, k):
    q = F.normalize(q.float(), dim=1)
    k = F.normalize(k.float(), dim=1)
    a = q @ k.t()
    n = a.size(0)
    labels = torch.arange(n)
    ci = int((a.argmax(dim=1) == labels).sum())
    ct = int((a.argmax(dim=0) == labels).sum())
    diag = a.diag()
    other = (a.sum(dim=1) - diag) / max(n - 1, 1)
    return {
        "n": n,
        "i2t_correct": ci,
        "t2i_correct": ct,
        "i2t_top1": ci / n,
        "t2i_top1": ct / n,
        "own_minus_other": float((diag - other).mean()),
        "own_cos_mean": float(diag.mean()),
    }


def _stats(x, idx):
    return x[idx].mean(0, keepdim=True), x[idx].std(0, keepdim=True).clamp_min(1e-6)


def _prep(x, m, s):
    return (x - m) / s


def _ridge_fit(x, y, lam):
    return torch.linalg.solve(
        x.t() @ x + float(lam) * torch.eye(x.size(1), dtype=x.dtype), x.t() @ y)


def _top1(q, k):
    q = F.normalize(q, dim=1)
    k = F.normalize(k, dim=1)
    s = q @ k.t()
    return int((s.argmax(dim=1) == torch.arange(s.size(0))).sum())


def _fit_predict(x_fit, y_fit, x_eval, lam):
    mx, sx = _stats(x_fit, torch.arange(x_fit.size(0)))
    my, sy = _stats(y_fit, torch.arange(y_fit.size(0)))
    xf = _prep(x_fit, mx, sx)
    yf = _prep(y_fit, my, sy)
    a = _ridge_fit(xf, yf, lam)
    pred = _prep(x_eval, mx, sx) @ a * sy + my
    a_raw = (a * sy) / sx.t()
    b_raw = my - mx @ a_raw
    return pred, a_raw, b_raw.squeeze(0)


def _select_shared(xi, xt, yi, yt, tr, va, grid):
    best = (-1, None)
    for lam in grid:
        x = torch.cat([xi[tr], xt[tr]], 0)
        y = torch.cat([yt[tr], yi[tr]], 0)
        pred = torch.cat([
            _fit_predict(x, y, xi[va], lam)[0],
            _fit_predict(x, y, xt[va], lam)[0],
        ], 0)
        # dual retrieval on the validation slice: image prediction vs text prediction
        n = xi[va].size(0)
        score = _top1(pred[:n], pred[n:])
        if score > best[0]:
            best = (score, lam)
    return best[1], best[0]


def _select_separate(xi, xt, yi, yt, tr, va, grid):
    best = (-1, None)
    for lam in grid:
        pi = _fit_predict(xi[tr], yt[tr], xi[va], lam)[0]
        pt = _fit_predict(xt[tr], yi[tr], xt[va], lam)[0]
        score = _top1(pi, pt)
        if score > best[0]:
            best = (score, lam)
    return best[1], best[0]


def _eval(name, qi, qt, ki, kt, ho):
    return {
        "name": name,
        "self_i2t": _retrieval(qi[ho], kt[ho]),
        "self_t2i": _retrieval(qt[ho], ki[ho]),
        "dual": _retrieval(qi[ho], qt[ho]),
        "all_dual": _retrieval(qi, qt),
        "all_self_i2t": _retrieval(qi, kt),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-features", required=True)
    p.add_argument("--eval-content", required=True)
    p.add_argument("--eval-teacher", required=True)
    p.add_argument("--teacher-bank", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--save-map", default=None)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--lambdas", default="1e-4,1e-3,1e-2,1e-1,1,10,100,1000,10000")
    p.add_argument("--eval-sample-frac", type=float, default=0.6,
                   help="eval rows used as train/val for the seed split; rest is holdout")
    p.add_argument("--eval-val-frac", type=float, default=0.2)
    args = p.parse_args(argv)

    dump = torch.load(args.train_features, map_location="cpu", weights_only=True)
    xi = dump["image_final_mean"].float()
    xt = dump["text_final_mean"].float()
    ti = dump["teacher_image"].float()
    tn = dump["teacher_text_nomask"].float()
    n = int(xi.size(0))

    bank = TeacherBank.load(args.teacher_bank)
    shared = bool(bank.metadata.get("projection", {}).get("shared", True))
    r_i = bank.image_weight.float()
    r_t = bank.image_weight.float() if shared else bank.text_weight.float()
    dim = int(r_i.size(0))
    ki = F.layer_norm(ti @ r_i.t(), (dim,))
    kt = F.layer_norm(tn @ r_t.t(), (dim,))

    content = np.load(args.eval_content)
    ezi = torch.from_numpy(content["image_source"]).float()
    ezt = torch.from_numpy(content["text_source"]).float()
    teacher = np.load(args.eval_teacher)
    eti = torch.from_numpy(teacher["teacher_image"]).float()
    etn = torch.from_numpy(teacher["teacher_text_nomask"]).float()
    eki = F.layer_norm(eti @ r_i.t(), (dim,))
    ekt = F.layer_norm(etn @ r_t.t(), (dim,))
    ne = int(ezi.size(0))
    g = torch.Generator().manual_seed(int(args.seed))
    perm = torch.randperm(ne, generator=g)
    n_fit = int(round(float(args.eval_sample_frac) * ne))
    n_val = int(round(float(args.eval_val_frac) * ne))
    ev_fit = perm[:n_fit]
    ev_val = perm[n_fit:n_fit + n_val]
    ev_ho = perm[n_fit + n_val:]

    g2 = torch.Generator().manual_seed(int(args.seed) + 997)
    perm2 = torch.randperm(n, generator=g2)
    n_tr = int(round(float(args.train_frac) * n))
    tr = perm2[:n_tr]
    va = perm2[n_tr:]

    grid = [float(v) for v in str(args.lambdas).split(",") if v.strip()]
    lam_s, val_s = _select_shared(xi, xt, ki, kt, tr, va, grid)
    lam_p, val_p = _select_separate(xi, xt, ki, kt, tr, va, grid)

    fit_idx = torch.cat([tr, va], 0)
    # A single shared map must be fitted on the SAME pooled image+text rows
    # used by _select_shared.  Fitting Ai/At separately and saving Ai alone
    # silently changes the artifact loaded by both training modalities.
    x_shared = torch.cat([xi[fit_idx], xt[fit_idx]], 0)
    y_shared = torch.cat([kt[fit_idx], ki[fit_idx]], 0)
    _, ai, bi = _fit_predict(x_shared, y_shared, ezi[:1], lam_s)
    qi = ezi @ ai + bi
    qt = ezt @ ai + bi
    # separate maps: use the first modality's fit for image and a new fit for text
    pi = _fit_predict(xi[fit_idx], kt[fit_idx], ezi, lam_p)[0]
    pt = _fit_predict(xt[fit_idx], ki[fit_idx], ezt, lam_p)[0]

    direct = _retrieval(ezi[ev_ho] - ezi[ev_fit].mean(0, keepdim=True),
                        ezt[ev_ho] - ezt[ev_fit].mean(0, keepdim=True))
    key_pair = _retrieval(eki[ev_ho], ekt[ev_ho])
    result = {
        "n_train": n,
        "n_eval": ne,
        "split": {"train_fit": int(fit_idx.numel()), "eval_holdout": int(ev_ho.numel())},
        "lambda_shared": lam_s,
        "lambda_separate": lam_p,
        "val_dual_shared": val_s,
        "val_dual_separate": val_p,
        "shared": _eval("shared", qi, qt, eki, ekt, ev_ho),
        "separate": _eval("separate", pi, pt, eki, ekt, ev_ho),
        "true_key_pair": key_pair,
        "content_direct_centered": direct,
        "boundary": (
            "Readout fitted on training-manifest rows only; eval holdout never used for "
            "fitting or lambda. A high eval dual means the frozen readout is a viable "
            "interface, not that raw content Z is aligned. Keys are frozen teacher "
            "features; no semantic/decoder/generalization claim."),
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.save_map:
        torch.save({
            "format": "jepa.teacher_key_readout/v1",
            "weight": ai,
            "bias": bi,
            "lambda": lam_s,
            "dim": dim,
            "source": {
                "train_features": args.train_features,
                "eval_content": args.eval_content,
                "eval_teacher": args.eval_teacher,
                "teacher_bank": args.teacher_bank,
            },
            "boundary": result["boundary"],
        }, args.save_map)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
