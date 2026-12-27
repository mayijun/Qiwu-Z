"""Generic paired bootstrap comparison for two eval_arm BC JSON files.

The two inputs must share the C919/source-faithfulness record schema
(``records[].C.support_by_branch`` and ``records[].strata``).  Records are
aligned by ``id``; metrics are derived only from the supplied files.  For each
metric this module reports the paired mean difference (A - B), an iid row
bootstrap CI, and cluster bootstrap CIs for requested strata keys
(default: variant_id and token_pair), plus the empirical design effect
(cluster variance / iid variance).  No model, run, dataset, or experiment id is
hard-coded; this is a descriptive fixed-manifest interval, not a population or
seed-generalization guarantee.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

SCHEMA = "eval-pair-bootstrap/v1"
# Normal-approximation MDE multiplier for two-sided alpha=0.05, power=0.8.
MDE80_MULTIPLIER = 2.8016
DEFAULT_METRICS = (
    "sd_ce", "own_lo", "don_lo", "q_lo", "primary",
    "own_minus_q", "own_top1", "qc_ce", "qc_top1",
)
DEFAULT_CLUSTER_KEYS = ("variant_id", "token_pair")


def _finite(value: Any) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def _role(rec: dict, branch: str, role_name: str, key: str) -> float | None:
    node = (((rec.get("C") or {}).get("support_by_branch") or {}).get(branch) or {})
    return _finite(((node.get("roles") or {}).get(role_name) or {}).get(key))


def record_metrics(rec: dict) -> dict[str, Any]:
    """Extract paired support-faithfulness metrics and strata from one record."""
    own_allow = _role(rec, "own", "source_decidable", "allowed_logprob")
    own_lo = _role(rec, "own", "source_decidable", "support_log_odds")
    don_lo = _role(rec, "donor", "source_decidable", "support_log_odds")
    q_lo = _role(rec, "query_only", "source_decidable", "support_log_odds")
    own_top1 = _role(rec, "own", "source_decidable", "exact_top1_supported_rate")
    qc_allow = _role(rec, "own", "query_context", "allowed_logprob")
    qc_top1 = _role(rec, "own", "query_context", "exact_top1_supported_rate")
    strata = rec.get("strata") or {}
    return {
        "id": rec.get("id"),
        "variant_id": strata.get("variant_id"),
        "token_pair": strata.get("token_pair"),
        "image_id": strata.get("image_id"),
        "subtype": strata.get("subtype"),
        "sd_ce": (-own_allow) if own_allow is not None else None,
        "own_lo": own_lo,
        "don_lo": don_lo,
        "q_lo": q_lo,
        "primary": (own_lo - don_lo) if own_lo is not None and don_lo is not None else None,
        "own_minus_q": (own_lo - q_lo) if own_lo is not None and q_lo is not None else None,
        "own_top1": own_top1,
        "qc_ce": (-qc_allow) if qc_allow is not None else None,
        "qc_top1": qc_top1,
    }


def _load_rows(path: Path) -> dict[Any, dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = {}
    for rec in data.get("records") or []:
        row = record_metrics(rec)
        if row["id"] is not None:
            rows[row["id"]] = row
    return rows


def _percentile(sorted_vals: list[float], q: float) -> float:
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def _two_sided_bootstrap_p(samples: list[float], reps: int) -> float:
    neg = sum(1 for v in samples if v <= 0.0)
    pos = sum(1 for v in samples if v >= 0.0)
    return min(1.0, 2.0 * min((neg + 1) / (reps + 1), (pos + 1) / (reps + 1)))


def _adjust_p_values(entries: dict[str, dict[str, Any]]) -> None:
    """Attach Holm and BH adjusted p-values across entries (each containing p_value) in place."""
    available = [(name, entry["p_value"]) for name, entry in entries.items() if "p_value" in entry]
    m = len(available)
    if not m:
        return
    ordered = sorted(available, key=lambda kv: kv[1])
    holm: dict[str, float] = {}
    running = 0.0
    for idx, (name, p) in enumerate(ordered):
        adj = min(1.0, max(running, (m - idx) * p))
        running = adj
        holm[name] = adj
    bh: dict[str, float] = {}
    running_bh = 1.0
    for idx in range(m - 1, -1, -1):
        name, p = ordered[idx]
        adj = min(running_bh, min(1.0, p * m / (idx + 1)))
        running_bh = adj
        bh[name] = adj
    for name, entry in entries.items():
        if name in holm:
            entry["p_holm"] = holm[name]
            entry["p_bh"] = bh[name]


def _iid_bootstrap(diffs: list[float], reps: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(diffs)
    point = sum(diffs) / n
    samples = []
    for _ in range(reps):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        samples.append(total / n)
    samples.sort()
    sd = math.sqrt(sum((v - point) ** 2 for v in samples) / max(1, reps - 1))
    return {
        "mean": point,
        "ci95": [_percentile(samples, 0.025), _percentile(samples, 0.975)],
        "sd": sd,
        "n": n,
        "p_value": _two_sided_bootstrap_p(samples, reps),
        "mde80": MDE80_MULTIPLIER * sd,
    }


def _cluster_bootstrap(groups: dict[Any, list[float]], reps: int, seed: int) -> dict[str, Any]:
    keys = sorted(groups, key=lambda k: str(k))
    sums = [sum(groups[k]) for k in keys]
    counts = [len(groups[k]) for k in keys]
    total = sum(sums)
    n = sum(counts)
    point = total / n
    rng = random.Random(seed)
    samples = []
    k = len(keys)
    for _ in range(reps):
        s = 0.0
        c = 0
        for _ in range(k):
            idx = rng.randrange(k)
            s += sums[idx]
            c += counts[idx]
        samples.append(s / c)
    samples.sort()
    sd = math.sqrt(sum((v - point) ** 2 for v in samples) / max(1, reps - 1))
    return {
        "mean": point,
        "ci95": [_percentile(samples, 0.025), _percentile(samples, 0.975)],
        "sd": sd,
        "clusters": k,
        "n_rows": n,
        "p_value": _two_sided_bootstrap_p(samples, reps),
        "mde80": MDE80_MULTIPLIER * sd,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_eval_pair(
    path_a: str | Path,
    path_b: str | Path,
    *,
    metrics: Iterable[str] | None = None,
    cluster_keys: Iterable[str] | None = None,
    reps: int = 2000,
    seed: int = 42,
    primary_metric: str | None = None,
) -> dict[str, Any]:
    """Compare eval_arm BC JSON ``path_a`` minus ``path_b`` with paired bootstraps."""
    path_a = Path(path_a)
    path_b = Path(path_b)
    rows_a = _load_rows(path_a)
    rows_b = _load_rows(path_b)
    common = sorted(set(rows_a) & set(rows_b), key=lambda x: str(x))
    metric_names = tuple(metrics) if metrics else DEFAULT_METRICS
    keys = tuple(cluster_keys) if cluster_keys else DEFAULT_CLUSTER_KEYS
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "inputs": {
            "a": str(path_a),
            "b": str(path_b),
            "a_sha256": _sha256_file(path_a),
            "b_sha256": _sha256_file(path_b),
        },
        "comparison": "a_minus_b",
        "primary_metric": primary_metric,
        "n_common_records": len(common),
        "n_a_records": len(rows_a),
        "n_b_records": len(rows_b),
        "reps": int(reps),
        "seed": int(seed),
        "cluster_keys": list(keys),
        "metrics": {},
        "scope": "fixed manifest; record-paired iid and cluster bootstrap CIs; p-values are two-sided percentile-bootstrap approximations; mde80 is normal-approximation descriptive; not population/seed generalization",
    }
    for metric in metric_names:
        pairs = []
        for rid in common:
            a = rows_a[rid].get(metric)
            b = rows_b[rid].get(metric)
            if a is not None and b is not None:
                pairs.append((rid, a, b))
        entry: dict[str, Any] = {"n_rows": len(pairs)}
        if primary_metric and metric == primary_metric:
            entry["is_primary"] = True
        if not pairs:
            entry["skipped"] = "no finite paired values"
            report["metrics"][metric] = entry
            continue
        diffs = [a - b for _, a, b in pairs]
        iid = _iid_bootstrap(diffs, reps, seed)
        entry["mean_delta"] = iid["mean"]
        entry["iid"] = iid
        entry["clusters"] = {}
        for ci, key in enumerate(keys):
            groups: dict[Any, list[float]] = defaultdict(list)
            for rid, a, b in pairs:
                cluster = rows_a[rid].get(key)
                if cluster is None:
                    cluster = rows_b[rid].get(key)
                if cluster is not None:
                    groups[cluster].append(a - b)
            if not groups:
                entry["clusters"][key] = {"skipped": "cluster key missing"}
                continue
            cb = _cluster_bootstrap(groups, reps, seed + 1009 * (ci + 1))
            cb["deff_vs_iid"] = (cb["sd"] / iid["sd"]) ** 2 if iid["sd"] > 0 else None
            entry["clusters"][key] = cb
        report["metrics"][metric] = entry
    iid_entries = {name: entry["iid"] for name, entry in report["metrics"].items() if "iid" in entry}
    _adjust_p_values(iid_entries)
    for key in keys:
        cluster_entries = {}
        for name, entry in report["metrics"].items():
            cb = (entry.get("clusters") or {}).get(key)
            if isinstance(cb, dict) and "p_value" in cb:
                cluster_entries[name] = cb
        _adjust_p_values(cluster_entries)
    return report
