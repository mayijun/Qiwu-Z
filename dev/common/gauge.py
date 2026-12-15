"""Per-ckpt gauge buffer for cross-modal readouts (read-only).

A gauge buffer is a closed-form linear object estimated from paired rows of a
single encoder checkpoint.  It is an *interface* object, not a training
mechanism: an orthogonal frame preserves norms/inner products, and a CCA
metric only reweights directions.  Neither injects information.

Protocol (DEV §2.2.119.6):
- n <= ~512 paired rows: orthogonal Procrustes;
- n >= ~2048 paired rows: ridge CCA (the whitening needs more rows);
- always report the support rank of ``Xc^T Yc``, split-half principal angles,
  a shuffled-pair null, the same-modality ceiling, and instance top-1/top-5/
  median rank.  Borrowing a frame across checkpoints is invalid.

The functions here do not train, do not write model state, and do not decide
that a representation is semantically aligned.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from dev.common.cca import fit_cca_rows, orthogonal_procrustes, projections
from dev.common.retrieval_geometry import cosine_scores, retrieval_metrics

_TINY = 1e-12


def _as_tensor(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().to(device="cpu", dtype=torch.float64)
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)


def center_rows(x: torch.Tensor) -> torch.Tensor:
    return x - x.mean(dim=0, keepdim=True)


def support_rank(s: torch.Tensor, rel: float = 1e-2) -> int:
    """Number of singular values >= rel * s[0] (1-based count)."""
    s = s.detach().double().flatten()
    if s.numel() == 0 or float(s[0]) <= _TINY:
        return 0
    return int((s >= float(rel) * float(s[0])).sum())


def principal_angles_deg(u1: torch.Tensor, u2: torch.Tensor) -> list[float]:
    """Principal angles (degrees) between the column spaces of u1 and u2."""
    q1, _ = torch.linalg.qr(u1.double())
    q2, _ = torch.linalg.qr(u2.double())
    s = torch.linalg.svdvals(q1.t() @ q2).clamp(-1.0, 1.0)
    return [float(v) for v in torch.rad2deg(torch.acos(s))]


def _frame_summary(R: torch.Tensor) -> dict:
    d = int(R.size(0))
    tr = float(torch.diagonal(R).sum())
    cos = max(-1.0, min(1.0, (tr - 1.0) / max(1, d - 1)))
    return {
        "frame_angle_deg": float(np.degrees(np.arccos(cos))),
        "frame_residual": float(
            torch.linalg.matrix_norm(R - torch.eye(d, dtype=R.dtype)).item()
            / (2.0 * d) ** 0.5
        ),
    }


def fit_procrustes(x, y) -> dict:
    """Full orthogonal Procrustes frame ``R = polar(Xc^T Yc)``.

    Returns float64 tensors plus singular values and fit residual.  The frame
    is orthogonal, so it preserves norms, inner products and spectra; it only
    changes the relative coordinate system.
    """
    x = _as_tensor(x)
    y = _as_tensor(y)
    if x.shape != y.shape:
        raise ValueError(f"paired rows must have the same shape, got {tuple(x.shape)} vs {tuple(y.shape)}")
    mu_x = x.mean(dim=0, keepdim=True)
    mu_y = y.mean(dim=0, keepdim=True)
    xc, yc = x - mu_x, y - mu_y
    n, d = int(xc.size(0)), int(xc.size(1))
    cxy = xc.t() @ yc / max(1, n)
    R, rank, s = orthogonal_procrustes(cxy, d)
    R = R.double()
    fit_resid = float((xc @ R - yc).norm() / yc.norm().clamp_min(_TINY))
    return {
        "R": R,
        "s": s.double(),
        "mu_x": mu_x,
        "mu_y": mu_y,
        "n": n,
        "d": d,
        "rank": int(rank),
        "support_rank_1e2": support_rank(s, 1e-2),
        "support_rank_1e3": support_rank(s, 1e-3),
        "fit_residual": fit_resid,
        **_frame_summary(R),
    }


def cca_transform(x_fit, y_fit, x_ev, y_ev, k: int, ridge: float = 0.1) -> dict:
    """Ridge-CCA canonical coordinates fitted on fit rows and applied to eval rows."""
    x_fit, y_fit = _as_tensor(x_fit), _as_tensor(y_fit)
    x_ev, y_ev = _as_tensor(x_ev), _as_tensor(y_ev)
    mu_x = x_fit.mean(dim=0, keepdim=True)
    mu_y = y_fit.mean(dim=0, keepdim=True)
    xf, yf = x_fit - mu_x, y_fit - mu_y
    xe, ye = x_ev - mu_x, y_ev - mu_y
    model = fit_cca_rows(xf, yf, float(ridge))
    px, py = projections(model, int(k))
    return {
        "Ci_fit": xf @ px,
        "Ct_fit": yf @ py,
        "Ci_ev": xe @ px,
        "Ct_ev": ye @ py,
        "px": px,
        "py": py,
        "k": int(k),
        "ridge": float(ridge),
        "canon_corr": [float(v) for v in model["s"][: int(k)]],
        "n_fit": int(xf.size(0)),
    }


def instance_metrics_from_coords(image_rows, text_rows) -> dict:
    """Paired instance retrieval from already-transformed rows.

    Scores are centered-cosine (the caller has already centered/whitened) with
    per-side L2 normalization; the diagonal is the paired candidate.
    """
    scores = cosine_scores(_as_tensor(image_rows), _as_tensor(text_rows))
    m = retrieval_metrics(scores, include_ranks=False)
    return {
        "n": m["n"],
        "chance_top1": m["chance_top1"],
        "i2t": m["i2t"],
        "t2i": m["t2i"],
        "mean_top1": m["mean_top1"],
        "mean_mrr": m["mean_mrr"],
    }


def instance_metrics(x_fit, y_fit, x_ev, y_ev, *, frame_R=None, cca_ks=(),
                     cca_ridge: float = 0.1) -> dict:
    """Instance retrieval under identity / Procrustes / CCA coordinates.

    ``identity`` and ``procrustes`` use paired centered cosine; ``cca_{k}``
    uses the canonical coordinates from ``cca_transform``.  The mean of each
    side is estimated on fit rows only.
    """
    x_fit, y_fit = _as_tensor(x_fit), _as_tensor(y_fit)
    x_ev, y_ev = _as_tensor(x_ev), _as_tensor(y_ev)
    mu_x = x_fit.mean(dim=0, keepdim=True)
    mu_y = y_fit.mean(dim=0, keepdim=True)
    xe, ye = x_ev - mu_x, y_ev - mu_y
    out = {"identity": instance_metrics_from_coords(xe, ye)}
    if frame_R is not None:
        R = _as_tensor(frame_R)
        out["procrustes"] = instance_metrics_from_coords(xe @ R, ye)
    for k in cca_ks:
        tr = cca_transform(x_fit, y_fit, x_ev, y_ev, int(k), cca_ridge)
        out[f"cca_{int(k)}"] = instance_metrics_from_coords(tr["Ci_ev"], tr["Ct_ev"])
    return out


def frame_diagnostics(x, y, ranks=(32, 64, 96, 128), seed: int = 2026) -> dict:
    """Support rank and split-half stability of the fitted frame.

    The full-frame average angle is dominated by the unconstrained tail; the
    informative numbers are the top-r principal angles and the support rank.
    """
    x, y = _as_tensor(x), _as_tensor(y)
    xc, yc = center_rows(x), center_rows(y)
    n, d = int(xc.size(0)), int(xc.size(1))
    cxy = xc.t() @ yc / max(1, n)
    u, s, vh = torch.linalg.svd(cxy)
    v = vh.t()
    r_full = u @ v.t()
    g = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(n, generator=g)
    h = n // 2
    halves = [(perm[:h], perm[h:]), (perm[h:], perm[:h])]
    split = []
    for a_idx, b_idx in halves:
        ca = xc[a_idx].t() @ yc[a_idx] / max(1, a_idx.numel())
        cb = xc[b_idx].t() @ yc[b_idx] / max(1, b_idx.numel())
        ua, sa, vha = torch.linalg.svd(ca)
        ub, sb, vhb = torch.linalg.svd(cb)
        ra = ua @ vha
        rb = ub @ vhb
        item = {
            "n_fit_a": int(a_idx.numel()),
            "n_fit_b": int(b_idx.numel()),
            "full_frame_chord": float((ra - rb).norm() / (2.0 * d) ** 0.5),
            "full_frame_dot": float((ra * rb).sum() / d),
            "subspace": {},
        }
        for r in ranks:
            rr = max(1, min(int(r), d))
            va = vha[:rr].t()
            vb = vhb[:rr].t()
            ua_r = ua[:, :rr]
            ub_r = ub[:, :rr]
            ang_v = sorted(principal_angles_deg(va, vb))
            ang_u = sorted(principal_angles_deg(ua_r, ub_r))
            item["subspace"][str(rr)] = {
                "right_median": float(np.median(ang_v)),
                "right_max": float(np.max(ang_v)),
                "left_median": float(np.median(ang_u)),
                "left_max": float(np.max(ang_u)),
            }
        split.append(item)
    return {
        "n": n,
        "d": d,
        "singular_top": [float(v) for v in s[:8]],
        "singular_ratio_1e2": support_rank(s, 1e-2),
        "singular_ratio_1e3": support_rank(s, 1e-3),
        "rank_s_gt_1e4": int((s > 1e-4).sum()),
        "full_frame": _frame_summary(r_full),
        "split_half": split,
    }


def save_frame(path, frame: dict, meta: dict) -> None:
    """Save the readout frame as a portable npz with metadata.

    The frame is bound to the encoder checkpoint that produced the fit rows;
    the metadata records the arm, row budget and support rank so a later
    reader can reject a borrowed frame.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    R = frame.get("R")
    if R is None:
        raise ValueError("frame must contain an orthogonal R")
    s = frame.get("s")
    np.savez_compressed(
        path,
        schema=np.array("jepa.gauge.frame/v1"),
        R=np.asarray(_as_tensor(R).numpy(), dtype=np.float32),
        s=(np.asarray(_as_tensor(s).numpy(), dtype=np.float64)
           if s is not None else np.zeros(0, dtype=np.float64)),
        mu_x=np.asarray(_as_tensor(frame["mu_x"]).numpy(), dtype=np.float32),
        mu_y=np.asarray(_as_tensor(frame["mu_y"]).numpy(), dtype=np.float32),
        meta=np.array(json.dumps(meta, ensure_ascii=False)),
    )


def load_frame(path) -> tuple[torch.Tensor, dict]:
    """Load a frame and its metadata; only ``R`` is reused across rows."""
    b = np.load(Path(path))
    R = torch.from_numpy(np.asarray(b["R"], dtype=np.float64))
    meta = json.loads(str(b["meta"].item()))
    return R, meta
