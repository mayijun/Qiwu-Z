#!/usr/bin/env python3
"""Deterministic paired statistics for C285 reader message/token evidence.

Reads the JSON and optional message archive produced by
probe_reader_source_message.py.  Sequence clustering resamples whole
sequences, not individual token rows.  Message ridge probes are exploratory
fit-first32/test-last32 diagnostics, not MI estimates.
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

from dev.common.token_ridge import (  # noqa: E402
    RidgeTokenPath, evaluate_token_model, majority_priors)
from dev.probe_crossmodal_source import paired_bootstrap  # noqa: E402


def cluster_bootstrap(token_rows, condition, n_bootstrap=2000, seed=285):
    by_seq = {}
    for row in token_rows:
        by_seq.setdefault(row["index"], []).append(row[f"ce_{condition}_minus_own"])
    means = [sum(values) / len(values) for values in by_seq.values()]
    if not means:
        return {"n_sequences": 0}
    g = torch.Generator().manual_seed(seed)
    values = torch.tensor(means, dtype=torch.float64)
    samples = []
    for _ in range(n_bootstrap):
        idx = torch.randint(0, len(values), (len(values),), generator=g)
        samples.append(float(values[idx].mean()))
    lo, hi = torch.tensor(samples).quantile(torch.tensor([.025, .975])).tolist()
    return {"n_sequences": len(means), "mean_token_ce_delta_macro_sequence": float(values.mean()),
            "bootstrap95_sequence_cluster": [lo, hi]}


def ridge_source_identity(records, condition, lam=1000.0, message_kind="z"):
    """Fit pooled attention/reader output -> own source pooled Z on half rows."""
    tensor_key = f"{message_kind}_{condition}"
    if not any(tensor_key in r for r in records):
        tensor_key = None
    rows = [r for r in records if tensor_key is not None
            and r.get(tensor_key) is not None and r[tensor_key].numel()]
    if len(rows) < 8:
        return {"available": False, "n": len(rows),
                "reason": "NO_MESSAGE_ROWS" if tensor_key is None else "TOO_FEW_ROWS"}
    x = torch.stack([r[tensor_key].mean(0) for r in rows]).float()
    y = torch.stack([r["source_pool"] for r in rows]).float()
    n = len(rows) // 2
    mx, sx = x[:n].mean(0), x[:n].std(0, unbiased=False).clamp_min(1e-6)
    my, sy = y[:n].mean(0), y[:n].std(0, unbiased=False).clamp_min(1e-6)
    xs = (x[:n] - mx) / sx
    ys = (y[:n] - my) / sy
    w = torch.linalg.solve(xs.t() @ xs + lam * torch.eye(xs.size(1)), xs.t() @ ys)
    w = (w * sy) / sx[:, None]
    b = my - mx @ w
    pred = x[n:] @ w + b
    true = y[n:]
    pred_n = torch.nn.functional.normalize(pred, dim=1)
    true_n = torch.nn.functional.normalize(true, dim=1)
    scores = pred_n @ true_n.t()
    ranks = (scores >= scores.diag()[:, None]).sum(1)
    perm = pred[torch.randperm(pred.size(0), generator=torch.Generator().manual_seed(285))]
    perm_scores = torch.nn.functional.normalize(perm, dim=1) @ true_n.t()
    perm_ranks = (perm_scores >= perm_scores.diag()[:, None]).sum(1)
    return {"available": True, "tensor_key": tensor_key,
            "n_fit": n, "n_test": len(rows) - n,
            "lambda": lam, "top1": int((ranks == 1).sum()),
            "n_candidates": len(ranks), "mrr": float((1 / ranks.double()).mean()),
            "mean_rank": float(ranks.double().mean()),
            "permutation_top1": int((perm_ranks == 1).sum()),
            "centered_r2": float(1 - (pred - true).square().sum() /
                                 (true - y[:n].mean(0)).square().sum().clamp_min(1e-12)),
            "boundary": "Pooled attention message to source Z ridge; source identity readout, not semantic selection or MI."}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sequence_energy(rows):
    """Split squared magnitude into sequence-mean and within-sequence energy.

    ``rows`` has P>=2 positions followed by arbitrary feature dimensions.
    For donor deltas, the mean term is the common shift; for an own message it
    is the mean activation about zero, not a centered global covariance.
    """
    x = rows.double()
    if x.ndim < 2 or x.shape[0] < 2:
        raise ValueError("sequence_energy requires [P>=2, d...]")
    p = int(x.shape[0])
    mean = x.mean(dim=0)
    total = float(x.square().sum())
    common = float(p * mean.square().sum())
    position = float((x - mean).square().sum())
    if abs(total - common - position) > 1e-8 * max(1.0, total):
        raise RuntimeError("sequence energy decomposition failed")
    return {"n_positions": p, "total_energy": total,
            "common_energy": common, "position_energy": position}


def energy_bootstrap(seq_rows, *, bootstrap, seed):
    """Whole-sequence bootstrap of pooled common/total energy ratio."""
    if not seq_rows or bootstrap <= 0:
        return None
    total = torch.tensor([r["total_energy"] for r in seq_rows], dtype=torch.float64)
    common = torch.tensor([r["common_energy"] for r in seq_rows], dtype=torch.float64)
    if float(total.sum()) <= 0:
        return None
    g = torch.Generator().manual_seed(seed)
    n = len(seq_rows)
    ratios = []
    for _ in range(int(bootstrap)):
        idx = torch.randint(0, n, (n,), generator=g)
        denom = float(total[idx].sum())
        if denom > 0:
            ratios.append(float(common[idx].sum() / denom))
    if not ratios:
        return None
    lo, hi = torch.tensor(ratios).quantile(torch.tensor([.025, .975])).tolist()
    return {"n_sequences": n, "bootstrap": len(ratios),
            "common_fraction95_sequence_cluster": [lo, hi]}


def vector_position_geometry(records, kind, condition, *, delta, bootstrap, seed):
    """Analyze h/z own activation or other-own donor delta per sequence."""
    if kind not in ("h", "z"):
        raise ValueError("kind must be h or z")
    if condition == "zero" and kind == "h":
        return {"available": False,
                "reason": "C285 h_zero stores pre-zero attention, not zeroed h"}
    key = f"{kind}_{condition}"
    seq_rows, excluded = [], 0
    for rec in records:
        if key not in rec or f"{kind}_own" not in rec:
            continue
        own = rec[f"{kind}_own"].float()
        value = rec[key].float()
        if own.shape != value.shape or own.ndim != 2:
            raise ValueError(f"message shape mismatch at {rec.get('window')}/{rec.get('index')}")
        if value.shape[0] < 2:
            excluded += 1
            continue
        x = value - own if delta else value
        energy = sequence_energy(x)
        energy.update({"window": rec.get("window"), "index": rec.get("index"),
                       "row": rec.get("row")})
        seq_rows.append(energy)
    if not seq_rows:
        return {"available": False, "reason": "NO_MULTI_POSITION_SEQUENCES",
                "n_excluded_single_position": excluded}
    total = sum(r["total_energy"] for r in seq_rows)
    common = sum(r["common_energy"] for r in seq_rows)
    position = sum(r["position_energy"] for r in seq_rows)
    out = {
        "available": True, "tensor_key": key, "delta_from_own": delta,
        "n_sequences_used": len(seq_rows),
        "n_positions": sum(r["n_positions"] for r in seq_rows),
        "n_excluded_single_position": excluded,
        "total_energy": total, "common_energy": common,
        "position_energy": position,
        "common_fraction": common / total if total > 0 else None,
        "position_fraction": position / total if total > 0 else None,
        "bootstrap": energy_bootstrap(seq_rows, bootstrap=bootstrap, seed=seed),
        "per_sequence": seq_rows,
        "boundary": ("common is P*||mean_p x_p||^2; for donor delta it is the "
                     "sequence-common shift. Energy fraction is not MI, target "
                     "identity information, decoder causal use or semantics."),
    }
    return out


def token_index(token_records):
    index = {}
    for row in token_records:
        key = (int(row["index"]), int(row["position"]))
        if key in index:
            raise ValueError(f"duplicate token key {key}")
        index[key] = row
    return index


def matched_token_deltas(message_records, by_index, condition):
    """Join message positions to C285 token rows and verify target IDs."""
    values = []
    for rec in message_records:
        positions = rec["positions"].tolist()
        token_ids = rec["token_ids"].tolist()
        if len(positions) != len(token_ids):
            raise ValueError(f"positions/token_ids length mismatch at {rec['index']}")
        ce, logit = [], []
        for pos, token_id in zip(positions, token_ids):
            row = by_index.get((int(rec["index"]), int(pos)))
            if row is None:
                raise ValueError(f"missing token row {rec['index']}/{pos}")
            if int(row["token_id"]) != int(token_id):
                raise ValueError(f"token ID mismatch {rec['index']}/{pos}")
            ce.append(float(row[f"ce_{condition}_minus_own"]))
            logit.append(float(row[f"target_logit_{condition}_minus_own"]))
        values.append({"index": rec["index"], "ce": ce, "logit": logit})
    return values


def scalar_position_geometry(matched, field, *, bootstrap, seed):
    seq_rows = []
    for rec in matched:
        vals = rec[field]
        if len(vals) < 2:
            continue
        energy = sequence_energy(torch.tensor(vals).reshape(-1, 1))
        energy["index"] = rec["index"]
        seq_rows.append(energy)
    if not seq_rows:
        return {"available": False, "reason": "NO_MULTI_POSITION_SEQUENCES"}
    total = sum(r["total_energy"] for r in seq_rows)
    common = sum(r["common_energy"] for r in seq_rows)
    out = {"n_sequences_used": len(seq_rows),
           "n_positions": sum(r["n_positions"] for r in seq_rows),
           "total_squared_signed_delta": total,
           "sequence_mean_squared_share": common / total if total > 0 else None,
           "within_sequence_squared_share": (total - common) / total if total > 0 else None,
           "bootstrap": energy_bootstrap(seq_rows, bootstrap=bootstrap, seed=seed),
           "boundary": ("Squared signed token CE/logit deltas, not variance, "
                        "decoder Jacobian rank, causal attribution or independent tokens.")}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--messages", default=None)
    p.add_argument("--output", required=True)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--expected-ckpt-sha256", default=None)
    p.add_argument("--expected-eval-sha256", default=None)
    args = p.parse_args(argv)
    data = json.loads(Path(args.input).read_text())
    if args.expected_ckpt_sha256 and data.get("ckpt_sha256") != args.expected_ckpt_sha256:
        raise SystemExit("checkpoint SHA mismatch")
    if args.expected_eval_sha256 and data.get("eval_pt_sha256") != args.expected_eval_sha256:
        raise SystemExit("eval SHA mismatch")
    out = {"schema": "c285-reader-summary/v1", "windows": {},
           "input_sha256": {"input": sha256_file(args.input)}}
    if args.messages:
        out["input_sha256"]["messages"] = sha256_file(args.messages)
    messages = torch.load(args.messages, map_location="cpu", weights_only=False)["records"] \
        if args.messages else []
    for window, w in data["windows"].items():
        rows = w["records"]
        item = {"n_sequences": len(rows), "sequence_comparisons": {}}
        for cond in ("other", "zero", "position", "global"):
            if all(cond in r for r in rows):
                item["sequence_comparisons"][cond] = paired_bootstrap(
                    rows, "own", cond, bootstrap=args.bootstrap, seed=285)
                item["sequence_comparisons"][cond]["token_cluster"] = cluster_bootstrap(
                    w["token_records"], cond, args.bootstrap)
                item["sequence_comparisons"][cond]["target_logit_delta_mean"] = sum(
                    r[f"target_logit_{cond}_minus_own"] for r in rows) / len(rows)
        window_messages = [r for r in messages if r["window"] == window]
        item["source_identity_ridge"] = {
            f"{message_kind}_{cond}": ridge_source_identity(
                window_messages, cond, message_kind=message_kind)
            for message_kind in ("h", "z")
            for cond in ("own", "other", "zero")}
        if window_messages:
            geometry = {"own": {}, "donor_delta": {}, "scalar": {}}
            for kind in ("h", "z"):
                geometry["own"][kind] = vector_position_geometry(
                    window_messages, kind, "own", delta=False,
                    bootstrap=args.bootstrap, seed=308)
                for cond in ("other", "zero", "global", "position"):
                    if any(f"{kind}_{cond}" in r for r in window_messages):
                        geometry["donor_delta"][f"{kind}_{cond}"] = vector_position_geometry(
                            window_messages, kind, cond, delta=True,
                            bootstrap=args.bootstrap, seed=308 + len(window))
            by_index = token_index(w["token_records"])
            for cond in ("other", "zero", "global", "position"):
                if all(f"ce_{cond}_minus_own" in r for r in w["token_records"]):
                    matched = matched_token_deltas(window_messages, by_index, cond)
                    for field in ("ce", "logit"):
                        geometry["scalar"][f"{cond}_{field}"] = scalar_position_geometry(
                            matched, field, bootstrap=args.bootstrap,
                            seed=308 + len(cond) + len(window))
            item["position_message_geometry"] = geometry
        out["windows"][window] = item
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2)[:12000])


if __name__ == "__main__":
    main()
