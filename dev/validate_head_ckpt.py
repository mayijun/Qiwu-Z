#!/usr/bin/env python3
"""Read-only audit of the text head in a checkpoint (C304 dense residual).

Usage:
  python dev/validate_head_ckpt.py --ckpt CKPT [--reference OLD] [--json-out OUT]

It reconstructs the effective head map ``W`` from the checkpoint state dict and
the config (JL seed), reports rank / analytic null / base and residual norms,
and with ``--reference`` checks that two checkpoints define the same map (the
``u,v -> delta`` and ``weight -> delta`` migrations are map preserving).
No training, optimizer step, checkpoint write or default change.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.ckpt import cfg_dict, load_blob  # noqa: E402
from model.head_geometry import jl_matrix  # noqa: E402

_PREFIXES = ("module.", "_orig_mod.")


def _strip(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in _PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
    return key


def _normalized_state(blob):
    state = blob.get("model") or blob.get("state_dict") or {}
    return {_strip(k): v for k, v in state.items()}


def head_weights(blob):
    """Return the effective text-head ``W`` and its decomposition.

    Supports the three shipped text heads without building the full model:
    dense residual (``delta``), low-rank JL (``u``/``v``) and plain linear
    (``weight``).  ``base`` is rebuilt from the recorded JL seed.
    """
    cfg = cfg_dict(blob) or {}
    dim = int(cfg.get("dim", 0))
    hidden = int(cfg.get("hidden_dim", dim) or dim)
    seed = int(cfg.get("text_head_jl_seed", 20261211))
    state = _normalized_state(blob)
    prefix = "text_online.head."
    keys = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not keys:
        raise ValueError("checkpoint 缺少 text_online.head.* 权重")
    if "delta" in keys:
        kind = "dense"
        base = jl_matrix(dim, hidden, seed).to(keys["delta"].dtype)
        delta = keys["delta"].to(torch.float64)
        weight = base.to(torch.float64) + delta
    elif "u" in keys and "v" in keys:
        kind = "lowrank"
        base = jl_matrix(dim, hidden, seed).to(keys["u"].dtype)
        delta = (keys["u"] @ keys["v"].t()).to(torch.float64)
        weight = base.to(torch.float64) + delta
    elif "weight" in keys:
        kind = "linear"
        base = None
        weight = keys["weight"].to(torch.float64)
        delta = None
    else:
        raise ValueError(f"无法识别的 text head 权重: {sorted(keys)}")
    return {
        "kind": kind, "cfg": cfg, "W": weight, "base": base,
        "delta": delta, "bias": keys.get("bias"),
        "cfg_dense": bool(cfg.get("text_head_dense_residual", False)),
        "migration_required": bool(cfg.get("text_head_dense_residual", False)) and kind != "dense",
    }


def head_report(blob):
    """JSON-able structural report for one checkpoint."""
    got = head_weights(blob)
    w = got["W"]
    base = got["base"]
    delta = got["delta"]
    s = torch.linalg.svdvals(w)
    smax = float(s[0]) if s.numel() else 0.0
    keep = s > 1e-8 * max(smax, 1e-30)
    rank = int(keep.sum())
    d_in = int(w.shape[1])
    fro_base = float(base.norm()) if base is not None else None
    fro_delta = float(delta.norm()) if delta is not None else None
    out = {
        "head_kind": got["kind"],
        "cfg_dense_residual": got["cfg_dense"],
        "migration_required": got["migration_required"],
        "shape": [int(w.shape[0]), d_in],
        "rank": rank,
        "analytic_null": rank / d_in if d_in else None,
        "sigma_max": smax,
        "sigma_min_kept": float(s[rank - 1]) if rank else None,
        "fro_W": float(w.norm()),
        "fro_base": fro_base,
        "fro_delta": fro_delta,
        "delta_over_base": (fro_delta / fro_base) if fro_base and fro_delta is not None else None,
        "bias_norm": float(got["bias"].double().norm()) if got["bias"] is not None else None,
        "finite": bool(torch.isfinite(w).all()),
    }
    if base is not None:
        gram = base.double() @ base.double().t()
        scale = float(gram.diagonal().mean())
        out["base_orthonormality_error"] = float(
            (gram - scale * torch.eye(gram.shape[0], dtype=torch.float64)).abs().max())
    return out


def same_map(a, b):
    """Max/relative difference between the effective maps of two checkpoints."""
    wa, wb = head_weights(a)["W"], head_weights(b)["W"]
    if wa.shape != wb.shape:
        return {"same_shape": False}
    diff = (wa - wb).abs()
    return {
        "same_shape": True,
        "max_abs_diff": float(diff.max()),
        "relative_max_diff": float(diff.max() / wb.abs().max().clamp_min(1e-30)),
        "same_map": bool(float(diff.max()) <= 1e-6 * max(1.0, float(wb.abs().max()))),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--reference", default="")
    p.add_argument("--json-out", default="")
    args = p.parse_args(argv)
    blob = load_blob(args.ckpt)
    report = {"ckpt": str(args.ckpt), **head_report(blob)}
    if args.reference:
        ref = load_blob(args.reference)
        report["reference"] = str(args.reference)
        report["map_match"] = same_map(blob, ref)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    bad = (not report["finite"]) or report["rank"] < report["shape"][0]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
