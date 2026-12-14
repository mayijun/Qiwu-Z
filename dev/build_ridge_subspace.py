#!/usr/bin/env python3
"""Build fixed source-coordinate bases from C273-style paired ridge maps.

Generic over paired feature archives.  This does not train an encoder or alter
a checkpoint.  It refits the already selected lambda on train+val and stores
the raw-space ridge matrix and its left singular basis for gradient projection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.audit_prediction_readout import fit_affine  # noqa: E402
from dev.common.retrieval_geometry import deterministic_split  # noqa: E402
from dev.eval_layer_information_decomposition import load_archive, tensor_sha256  # noqa: E402

MAPS = (
    ("text", "head", "image", "head"),
    ("image", "head", "text", "head"),
    ("text", "final", "image", "final"),
    ("image", "final", "text", "final"),
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def subspace_energy(vector: torch.Tensor, u: torch.Tensor, bands) -> dict:
    """Project row-vector gradient(s) onto source-output left singular bases.

    ``vector`` is [..., d] and ``u`` is [d, d].  Returns squared projections,
    not normalized readout scores.  Leading dimensions are summed only by the
    caller when a per-sample aggregate is desired.
    """
    if vector.shape[-1] != u.shape[0] or u.shape[0] != u.shape[1]:
        raise ValueError("vector/basis dimension mismatch")
    coefficients = vector.float() @ u
    out = {}
    for name, (start, end) in bands.items():
        c = coefficients[..., start:end]
        out[name] = {
            "energy": float(c.square().sum().item()),
            "rms": float(c.square().mean().sqrt().item()) if c.numel() else 0.0,
            "dimensions": end - start,
        }
    out["all"] = {
        "energy": float(coefficients.square().sum().item()),
        "rms": float(coefficients.square().mean().sqrt().item()),
        "dimensions": coefficients.shape[-1],
    }
    return out


def build(train_path: str, output: Path, metadata_output: Path, lam: float, seed: int):
    data = load_archive(train_path)
    n = data[("image", "head")].size(0)
    train_idx, val_idx, hold_idx = deterministic_split(n, seed=seed)
    fitval_idx = torch.cat([train_idx, val_idx])
    projections = {"schema": "paired-ridge-source-subspace/v1", "maps": {}}
    metadata = {
        "schema": "paired-ridge-source-subspace-metadata/v1",
        "train_path": train_path,
        "train_sha256": sha256_file(train_path),
        "n": n,
        "seed": seed,
        "n_train": int(train_idx.numel()),
        "n_val": int(val_idx.numel()),
        "n_fitval": int(fitval_idx.numel()),
        "n_internal_holdout": int(hold_idx.numel()),
        "lambda": lam,
        "convention": "y=xW+b; U are left singular vectors and span SOURCE output coordinates",
        "bands": {"top32": [0, 32], "mid96": [32, 128], "high128": [128, 256]},
        "maps": {},
    }
    for source_mod, source_layer, target_mod, target_layer in MAPS:
        x = data[(source_mod, source_layer)]
        y = data[(target_mod, target_layer)]
        if x.size(1) != 256 or y.size(1) != 256:
            raise ValueError("C277 preregistration requires 256-dimensional head/final features")
        w, b = fit_affine(x[fitval_idx], y[fitval_idx], lam)
        w = w.float()
        u, s, vt = torch.linalg.svd(w, full_matrices=False)
        name = f"{source_mod}_{source_layer}_to_{target_mod}_{target_layer}"
        projections["maps"][name] = {
            "U": u.contiguous(), "S": s, "Vt": vt,
            "W": w, "b": b.float(),
            "source_modality": source_mod, "source_layer": source_layer,
            "target_modality": target_mod, "target_layer": target_layer,
        }
        metadata["maps"][name] = {
            "shape": list(w.shape),
            "W_sha256": tensor_sha256(w),
            "U_sha256": tensor_sha256(u),
            "singular_values": [float(v) for v in s],
            "lambda": lam,
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(projections, output)
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--output", required=True, help="projections.pt")
    p.add_argument("--metadata-output", required=True)
    p.add_argument("--lambda", dest="lam", type=float, default=1000.0)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args(argv)
    if args.lam <= 0:
        p.error("--lambda must be positive")
    metadata = build(args.train, Path(args.output), Path(args.metadata_output),
                     args.lam, args.seed)
    print(json.dumps({"output": args.output, "maps": list(metadata["maps"])}))


if __name__ == "__main__":
    main()
