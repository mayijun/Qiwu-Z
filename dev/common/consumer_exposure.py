"""Generic paired consumer-exposure statistics for counterfactual evaluations.

One *unit* is the independent resampling unit: a sequence, episode, scene, or
another explicitly supplied group.  One *row* is an evaluated loss/cell within
that unit.  For every comparison, both arms must have the same row keys; this
module never aligns rows by positional luck.

The bootstrap resamples whole units and recomputes an equal-row-weight mean
over all selected rows.  It is a finite-window descriptive interval, not a
population/seed confidence interval.  No model, run, metric name, or dataset is
hard-coded here, and only the Python standard library is required.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import random
from typing import Iterable, Mapping, Sequence


SCHEMA = "consumer-exposure/v1"


class ExposureInputError(ValueError):
    """Raised when row identity or comparison structure is invalid."""


@dataclass(frozen=True)
class ExposureRow:
    """One paired evaluation cell.

    ``key`` must uniquely identify the cell within ``unit`` (for example
    ``(episode, t, token_position)``).  ``unit`` is the bootstrap cluster.
    ``value`` is lower-is-better.  ``metadata`` is optional provenance only and
    is never used by the statistics.
    """

    unit: str
    key: str
    value: float
    metadata: Mapping[str, object] | None = None


def _canonical_key(value: object) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def rows_from_records(records: Iterable[Mapping[str, object]], *,
                      value_key: str = "value",
                      unit_key: str = "unit",
                      row_key: str = "key") -> list[ExposureRow]:
    """Build rows from JSON-like records and reject non-finite values.

    Keys may be strings, numbers, tuples, lists, dicts, or ``None``; canonical
    JSON preserves structured row identity.  Missing/duplicate keys fail
    closed rather than silently dropping data.
    """
    rows: list[ExposureRow] = []
    seen: set[tuple[str, str]] = set()
    for index, record in enumerate(records):
        missing = [k for k in (value_key, unit_key, row_key) if k not in record]
        if missing:
            raise ExposureInputError(f"record {index}: missing keys {missing}")
        value = float(record[value_key])
        if not math.isfinite(value):
            raise ExposureInputError(f"record {index}: non-finite value")
        unit = _canonical_key(record[unit_key])
        key = _canonical_key(record[row_key])
        identity = (unit, key)
        if identity in seen:
            raise ExposureInputError(f"duplicate row identity: unit={unit}, key={key}")
        seen.add(identity)
        rows.append(ExposureRow(unit=unit, key=key, value=value,
                                metadata=record.get("metadata")))
    if not rows:
        raise ExposureInputError("no exposure rows")
    return rows


def paired_differences(clean: Sequence[ExposureRow],
                       perturbed: Sequence[ExposureRow]) -> list[dict]:
    """Return ``perturbed - clean`` joined by ``(unit, key)``.

    The output order follows ``clean``.  Missing or extra rows are an error;
    empty evaluated sets are invalid and must be reported as NO_POWER by the
    caller before constructing rows.
    """
    base = {(r.unit, r.key): r for r in clean}
    other = {(r.unit, r.key): r for r in perturbed}
    if len(base) != len(clean) or len(other) != len(perturbed):
        raise ExposureInputError("duplicate (unit,key) identity")
    missing_other = sorted(set(base) - set(other))
    extra_other = sorted(set(other) - set(base))
    if missing_other or extra_other:
        raise ExposureInputError(
            f"row mismatch: missing in perturbed={missing_other[:3]}, "
            f"extra in perturbed={extra_other[:3]}")
    return [{"unit": r.unit, "key": r.key,
             "clean": r.value, "perturbed": other[(r.unit, r.key)].value,
             "difference": other[(r.unit, r.key)].value - r.value}
            for r in clean]


def _quantile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ExposureInputError("empty bootstrap distribution")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = probability * (len(sorted_values) - 1)
    lo = int(math.floor(position))
    hi = int(math.ceil(position))
    if lo == hi:
        return float(sorted_values[lo])
    fraction = position - lo
    return float(sorted_values[lo] * (1.0 - fraction)
                 + sorted_values[hi] * fraction)


def _sha256_rows(rows: Sequence[dict]) -> str:
    payload = [{k: row[k] for k in ("unit", "key", "clean", "perturbed",
                                    "difference")} for row in rows]
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compare_arms(clean: Sequence[ExposureRow],
                 perturbed: Sequence[ExposureRow], *,
                 replicates: int = 10000,
                 seed: int = 20261216,
                 bootstrap: str = "unit",
                 confidence: float = 0.95) -> dict:
    """Paired effect and whole-unit bootstrap interval.

    ``bootstrap="unit"`` resamples units with replacement and weights every
    selected row equally.  ``bootstrap="row"`` resamples individual rows and
    is appropriate only when rows are genuinely independent.  For clustered
    data, row bootstrap understates dependence and is reported separately.

    ``positive`` means perturbation increases the lower-is-better loss.
    ``p_boot_le_0`` is the fraction of bootstrap means <= 0, not a two-sided
    p-value and not evidence that a null hypothesis is true.
    """
    if replicates < 0:
        raise ExposureInputError("replicates must be >= 0")
    if not 0.0 < confidence < 1.0:
        raise ExposureInputError("confidence must be in (0,1)")
    if bootstrap not in ("unit", "row"):
        raise ExposureInputError("bootstrap must be 'unit' or 'row'")
    pairs = paired_differences(clean, perturbed)
    differences = [row["difference"] for row in pairs]
    clean_mean = sum(row["clean"] for row in pairs) / len(pairs)
    perturbed_mean = sum(row["perturbed"] for row in pairs) / len(pairs)
    mean_difference = sum(differences) / len(differences)
    units = sorted({row["unit"] for row in pairs})

    result = {
        "schema": SCHEMA,
        "valid": True,
        "bootstrap": bootstrap,
        "metric_direction": "lower_is_better",
        "comparison": "perturbed_minus_clean",
        "n_rows": len(pairs),
        "n_units": len(units),
        "clean_mean": clean_mean,
        "perturbed_mean": perturbed_mean,
        "mean_difference": mean_difference,
        "relative_difference_to_clean": (
            mean_difference / clean_mean if clean_mean != 0.0 else None),
        "worse_rows": sum(d > 0.0 for d in differences),
        "improved_rows": sum(d < 0.0 for d in differences),
        "unchanged_rows": sum(d == 0.0 for d in differences),
        "replicates": int(replicates),
        "seed": int(seed),
        "confidence": confidence,
        "row_sha256": _sha256_rows(pairs),
        "scope": ("fixed evaluated rows; unit-cluster bootstrap when requested; "
                  "not independent seeds, population generalization, mutual "
                  "information, or proof of semantic content"),
    }

    if replicates == 0 or (bootstrap == "unit" and len(units) < 2):
        result["ci"] = None
        result["ci95"] = None
        result["p_boot_le_0"] = None
        result["interval_excludes_zero"] = None
        result["perturbation_hurts"] = None
        if replicates > 0:
            result["ci_valid"] = False
            result["ci_invalid_reason"] = "LESS_THAN_2_UNITS"
        return result

    result["ci_valid"] = True
    rng = random.Random(seed)
    alpha = 1.0 - confidence
    boot_means: list[float] = []
    if bootstrap == "row":
        for _ in range(replicates):
            selected = [differences[rng.randrange(len(differences))]
                         for _ in differences]
            boot_means.append(math.fsum(selected) / len(selected))
    else:
        by_unit: dict[str, list[float]] = {unit: [] for unit in units}
        for row in pairs:
            by_unit[row["unit"]].append(row["difference"])
        unit_sums = [math.fsum(by_unit[u]) for u in units]
        unit_counts = [len(by_unit[u]) for u in units]
        for _ in range(replicates):
            total = 0.0
            count = 0
            for _unit in units:
                index = rng.randrange(len(units))
                total += unit_sums[index]
                count += unit_counts[index]
            if count == 0:
                raise ExposureInputError("bootstrap selected no rows")
            boot_means.append(total / count)
    boot_means.sort()
    result["ci"] = [
        _quantile(boot_means, alpha / 2.0),
        _quantile(boot_means, 1.0 - alpha / 2.0),
    ]
    # Backwards-compatible key for the common 95% case; generic consumers
    # should read ``ci`` and its nominal ``confidence``.
    if confidence == 0.95:
        result["ci95"] = result["ci"]
    result["p_boot_le_0"] = sum(x <= 0.0 for x in boot_means) / replicates
    result["interval_excludes_zero"] = bool(
        result["ci"][0] > 0.0 or result["ci"][1] < 0.0)
    result["perturbation_hurts"] = bool(result["ci"][0] > 0.0)
    return result


def load_arm_rows(path: str | Sequence[Mapping[str, object]], *,
                  value_key: str = "value", unit_key: str = "unit",
                  row_key: str = "key") -> list[ExposureRow]:
    """Load either an in-memory record list or a JSON file.

    A JSON file may be a list of records or an object with a ``rows`` list.
    Keeping this loader generic lets experiment-specific adapters flatten
    their own artifacts; no C-series run path belongs in this shared module.
    """
    if isinstance(path, (str, bytes)):
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = path
    if isinstance(payload, Mapping):
        if "rows" not in payload:
            raise ExposureInputError("object input must contain 'rows'")
        payload = payload["rows"]
    if not isinstance(payload, Sequence):
        raise ExposureInputError("rows payload must be a sequence")
    return rows_from_records(payload, value_key=value_key,
                             unit_key=unit_key, row_key=row_key)
