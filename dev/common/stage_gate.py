"""Reusable stage-gate template for noisy per-step training scalars.

Policy:
* Never use a single final ``B=1`` step as a stage regression gate.
* Compute last-window statistics (mean/median/sd/se/min/max) and fail closed
  when the window is too short, contains non-finite values, or a required
  baseline series is missing.
* Keep numeric thresholds and baseline policy explicit in a frozen spec;
  ``prev`` is the default, ``prev2_avg`` is an opt-in robustness mode.

CLI::

    python -m dev.common.stage_gate --print-template
    python -m dev.common.stage_gate --spec spec.json \
        --cur cur_scalars.csv --cur-tag train_s3500 \
        --prev prev_scalars.csv --prev-tag train_s3000 \
        --out result.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SPEC_SCHEMA = "jepa-stage-gate/v1"
RESULT_SCHEMA = "jepa-stage-gate-result/v1"
DEFAULT_WINDOW = 100
DEFAULT_MIN_WINDOW = 50
DEFAULT_BASELINE_MODE = "prev"
BASELINE_MODES = ("prev", "prev2_avg", "first_step")
OPS = ("le", "ge", "ge_abs", "le_abs", "ratio_le", "finite")
AGGREGATORS = ("mean", "median", "both")

TEMPLATE_SPEC: dict[str, Any] = {
    "_note": (
        "Copy into an experiment prereg/raw gate spec and freeze thresholds "
        "before training. Change baseline_mode to prev2_avg only when the "
        "experiment explicitly pre-registers that choice. Missing/short "
        "windows, non-finite values, or missing baselines fail closed."
    ),
    "schema": SPEC_SCHEMA,
    "experiment": "E###",
    "stage": "s###",
    "gate_version": "window100_v1",
    "window": DEFAULT_WINDOW,
    "min_window": DEFAULT_MIN_WINDOW,
    "baseline_mode": DEFAULT_BASELINE_MODE,
    "metrics": [
        {"name": "recon_txt", "op": "le", "aggregator": "both", "tol": 0.25, "required": True},
        {"name": "cross_txt", "op": "le", "aggregator": "both", "tol": 0.25, "required": True},
        {
            "name": "raw_teacher_mean_cos_image",
            "op": "ge",
            "aggregator": "mean",
            "tol": 0.05,
            "required": True,
        },
        {
            "name": "raw_teacher_mean_cos_text",
            "op": "ge",
            "aggregator": "mean",
            "tol": 0.08,
            "required": True,
        },
        {
            "name": "token_spectral",
            "op": "ge_abs",
            "aggregator": "mean",
            "threshold": 0.5,
            "required": True,
        },
        {"name": "escape_loss", "op": "finite", "aggregator": "mean", "required": True},
        {"name": "jepa", "op": "ratio_le", "aggregator": "mean", "ratio": 1.5, "required": True},
    ],
}


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _canonical_sha(spec: Mapping[str, Any]) -> str:
    payload = json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def window_stats(
    values: Iterable[Any],
    window: int = DEFAULT_WINDOW,
    min_window: int = DEFAULT_MIN_WINDOW,
) -> dict[str, Any]:
    """Return last-window statistics; never silently fall back to one step."""
    raw = list(values)[-int(window):]
    finite = [float(v) for v in raw if _is_finite_number(v)]
    n = len(finite)
    nonfinite = len(raw) - n
    out: dict[str, Any] = {
        "n": n,
        "window_requested": int(window),
        "min_window": int(min_window),
        "nonfinite": nonfinite,
        "sufficient": n >= int(min_window) and nonfinite == 0,
        "last": finite[-1] if finite else None,
        "mean": None,
        "median": None,
        "sd": None,
        "se": None,
        "min": None,
        "max": None,
    }
    if not finite:
        return out
    mean = float(sum(finite) / n)
    sd = float(statistics.pstdev(finite)) if n > 1 else 0.0
    out.update(
        {
            "mean": mean,
            "median": float(statistics.median(finite)),
            "sd": sd,
            "se": float(sd / math.sqrt(n)),
            "min": float(min(finite)),
            "max": float(max(finite)),
        }
    )
    return out


def _baseline_avg(
    prev_stats: Mapping[str, Any] | None,
    prev2_stats: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if prev_stats is None or prev2_stats is None:
        return None
    if not prev_stats.get("sufficient") or not prev2_stats.get("sufficient"):
        return None
    return {
        "n": int(prev_stats["n"]) + int(prev2_stats["n"]),
        "window_requested": int(prev_stats["window_requested"]),
        "min_window": int(prev_stats["min_window"]),
        "nonfinite": int(prev_stats.get("nonfinite", 0)) + int(prev2_stats.get("nonfinite", 0)),
        "sufficient": True,
        "n_stages": 2,
        "last": prev_stats.get("last"),
        "mean": float(prev_stats["mean"] + prev2_stats["mean"]) / 2.0,
        "median": float(prev_stats["median"] + prev2_stats["median"]) / 2.0,
        "sd": float(prev_stats["sd"] + prev2_stats["sd"]) / 2.0,
        "se": float(prev_stats["se"] + prev2_stats["se"]) / 2.0,
        "min": None,
        "max": None,
    }


def _first_step_baseline(values: Sequence[Any]) -> dict[str, Any] | None:
    if not values or not _is_finite_number(values[0]):
        return None
    first = float(values[0])
    return {
        "n": 1,
        "window_requested": 1,
        "min_window": 1,
        "nonfinite": 0,
        "sufficient": True,
        "n_stages": 0,
        "last": first,
        "mean": first,
        "median": first,
        "sd": 0.0,
        "se": 0.0,
        "min": first,
        "max": first,
    }


def validate_spec(spec: Any) -> list[str]:
    """Validate a stage-gate spec; return a list of error strings."""
    errors: list[str] = []
    if not isinstance(spec, Mapping):
        return ["spec must be a JSON object"]
    if spec.get("schema") != SPEC_SCHEMA:
        errors.append(f"schema must be {SPEC_SCHEMA!r}, got {spec.get('schema')!r}")
    for key in ("experiment", "stage"):
        value = spec.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{key} must be a non-empty string")
    window = spec.get("window", DEFAULT_WINDOW)
    min_window = spec.get("min_window", DEFAULT_MIN_WINDOW)
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        errors.append("window must be an integer >= 1")
    if not isinstance(min_window, int) or isinstance(min_window, bool) or min_window < 1:
        errors.append("min_window must be an integer >= 1")
    if isinstance(window, int) and isinstance(min_window, int) and min_window > window:
        errors.append("min_window must be <= window")
    baseline_mode = spec.get("baseline_mode", DEFAULT_BASELINE_MODE)
    if baseline_mode not in BASELINE_MODES:
        errors.append(f"baseline_mode must be one of {list(BASELINE_MODES)}, got {baseline_mode!r}")
    metrics = spec.get("metrics")
    if not isinstance(metrics, list) or not metrics:
        errors.append("metrics must be a non-empty list")
        return errors
    seen: set[str] = set()
    for index, metric in enumerate(metrics):
        label = f"metrics[{index}]"
        if not isinstance(metric, Mapping):
            errors.append(f"{label} must be an object")
            continue
        name = metric.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"{label}.name must be a non-empty string")
        elif name in seen:
            errors.append(f"metric name duplicate: {name!r}")
        else:
            seen.add(name)
            label = f"metric {name!r}"
        op = metric.get("op")
        if op not in OPS:
            errors.append(f"{label}.op must be one of {list(OPS)}, got {op!r}")
        agg = metric.get("aggregator", "mean")
        if agg not in AGGREGATORS:
            errors.append(f"{label}.aggregator must be one of {list(AGGREGATORS)}, got {agg!r}")
        if op in ("le", "ge"):
            tol = metric.get("tol", 0.0)
            if not _is_finite_number(tol):
                errors.append(f"{label}.tol must be a finite number for op={op!r}")
        elif op in ("ge_abs", "le_abs"):
            if not _is_finite_number(metric.get("threshold")):
                errors.append(f"{label}.threshold must be a finite number for op={op!r}")
        elif op == "ratio_le":
            ratio = metric.get("ratio")
            if not _is_finite_number(ratio) or float(ratio) <= 0.0:
                errors.append(f"{label}.ratio must be a finite number > 0 for op={op!r}")
        elif op == "finite":
            if metric.get("threshold") is not None or metric.get("tol") is not None:
                errors.append(f"{label} must not set threshold/tol for op='finite'")
        if "required" in metric and not isinstance(metric["required"], bool):
            errors.append(f"{label}.required must be a bool")
    return errors


def _metric_config(metric: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "name": str(metric["name"]),
        "op": str(metric["op"]),
        "aggregator": str(metric.get("aggregator", "mean")),
        "tol": float(metric.get("tol", 0.0)) if metric.get("op") in ("le", "ge") else None,
        "threshold": (
            float(metric["threshold"])
            if metric.get("op") in ("ge_abs", "le_abs")
            else None
        ),
        "ratio": (
            float(metric["ratio"]) if metric.get("op") == "ratio_le" else None
        ),
        "required": bool(metric.get("required", True)),
    }


def _aggregators(agg: str) -> list[str]:
    return ["mean", "median"] if agg == "both" else [agg]


def evaluate(
    spec: Mapping[str, Any],
    cur_series: Mapping[str, Sequence[Any]],
    prev_series: Mapping[str, Sequence[Any]] | None = None,
    prev2_series: Mapping[str, Sequence[Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a stage-gate spec; missing/short inputs fail closed."""
    spec_errors = validate_spec(spec)
    if spec_errors:
        return {
            "schema": RESULT_SCHEMA,
            "spec_sha256": _canonical_sha(spec) if isinstance(spec, Mapping) else None,
            "pass": False,
            "decision": "INCOMPLETE",
            "reasons": ["invalid spec"],
            "spec_errors": spec_errors,
            "metrics": {},
        }
    assert isinstance(spec, Mapping)
    window = int(spec.get("window", DEFAULT_WINDOW))
    min_window = int(spec.get("min_window", DEFAULT_MIN_WINDOW))
    baseline_mode = str(spec.get("baseline_mode", DEFAULT_BASELINE_MODE))
    prev_series = prev_series or {}
    prev2_series = prev2_series or {}
    report_metrics: dict[str, Any] = {}
    failed: list[str] = []
    incomplete: list[str] = []
    reasons: list[str] = []

    for metric in spec["metrics"]:
        cfg = _metric_config(metric)
        name = cfg["name"]
        cur_values = list(cur_series.get(name, []))
        cur = window_stats(cur_values, window, min_window)
        prev_values = list(prev_series.get(name, [])) if prev_series else []
        prev = (
            window_stats(prev_values, window, min_window)
            if prev_values or prev_series
            else None
        )
        prev2_values = list(prev2_series.get(name, [])) if prev2_series else []
        prev2 = (
            window_stats(prev2_values, window, min_window)
            if prev2_values or prev2_series
            else None
        )
        reasons_m: list[str] = []
        incomplete_m = False
        if not cur_values:
            incomplete_m = True
            reasons_m.append("missing current series")
        elif cur["n"] < min_window:
            incomplete_m = True
            reasons_m.append(f"insufficient current window: n={cur['n']} < min_window={min_window}")
        if cur["nonfinite"] > 0:
            incomplete_m = True
            reasons_m.append(f"non-finite values in current window: {cur['nonfinite']}")

        baseline: dict[str, Any] | None = None
        if cfg["op"] in ("le", "ge", "ratio_le"):
            if baseline_mode == "first_step":
                baseline = _first_step_baseline(cur_values)
                if baseline is None:
                    incomplete_m = True
                    reasons_m.append("missing/non-finite first step for first_step baseline")
            elif baseline_mode == "prev":
                if not prev_series or name not in prev_series:
                    incomplete_m = True
                    reasons_m.append("missing prev series")
                elif prev is None or prev["n"] < min_window:
                    incomplete_m = True
                    reasons_m.append(
                        f"insufficient prev window: n={0 if prev is None else prev['n']} < min_window={min_window}"
                    )
                elif prev["nonfinite"] > 0:
                    incomplete_m = True
                    reasons_m.append(f"non-finite values in prev window: {prev['nonfinite']}")
                else:
                    baseline = prev
            else:  # prev2_avg
                if not prev_series or name not in prev_series or not prev2_series or name not in prev2_series:
                    incomplete_m = True
                    reasons_m.append("missing prev or prev2 series")
                else:
                    baseline = _baseline_avg(prev, prev2)
                    if baseline is None:
                        incomplete_m = True
                        reasons_m.append("insufficient prev/prev2 window for prev2_avg baseline")

        checks: list[dict[str, Any]] = []
        for agg in _aggregators(cfg["aggregator"]):
            cur_value = cur.get(agg)
            base_value = baseline.get(agg) if baseline is not None else None
            check: dict[str, Any] = {
                "aggregator": agg,
                "op": cfg["op"],
                "value": cur_value,
                "baseline_value": base_value,
                "tol": cfg["tol"],
                "threshold": cfg["threshold"],
                "ratio": cfg["ratio"],
                "pass": None,
            }
            if cur_value is None:
                check["pass"] = False
                incomplete_m = True
                reasons_m.append(f"{agg}: current value missing")
            elif cfg["op"] == "finite":
                check["pass"] = True
            elif cfg["op"] in ("ge_abs", "le_abs"):
                check["pass"] = (
                    cur_value >= cfg["threshold"]
                    if cfg["op"] == "ge_abs"
                    else cur_value <= cfg["threshold"]
                )
            elif base_value is None:
                check["pass"] = False
                incomplete_m = True
                reasons_m.append(f"{agg}: baseline missing")
            elif cfg["op"] == "le":
                check["pass"] = cur_value <= base_value + cfg["tol"]
            elif cfg["op"] == "ge":
                check["pass"] = cur_value >= base_value - cfg["tol"]
            elif cfg["op"] == "ratio_le":
                check["pass"] = cur_value <= base_value * cfg["ratio"]
            checks.append(check)
            if check["pass"] is False and not incomplete_m:
                reasons_m.append(
                    f"{agg}: {cur_value:.6g} failed {cfg['op']} "
                    f"(baseline={base_value}, tol={cfg['tol']}, threshold={cfg['threshold']}, ratio={cfg['ratio']})"
                )

        if incomplete_m:
            status = "incomplete"
            incomplete.append(name)
        elif any(c["pass"] is False for c in checks):
            status = "fail"
            failed.append(name)
        else:
            status = "pass"
        report_metrics[name] = {
            "status": status,
            "required": cfg["required"],
            "checks": checks,
            "reasons": reasons_m,
            "cur": cur,
            "prev": prev,
            "prev2": prev2,
            "baseline": baseline,
        }
        if status != "pass":
            reasons.append(f"{name}: {status} ({'; '.join(reasons_m) or 'gate failed'})")

    required_failed = [n for n in failed if report_metrics[n]["required"]]
    required_incomplete = [n for n in incomplete if report_metrics[n]["required"]]
    passed = not required_failed and not required_incomplete
    if required_failed:
        decision = "FAIL"
    elif required_incomplete:
        decision = "INCOMPLETE"
    else:
        decision = "PASS"
    return {
        "schema": RESULT_SCHEMA,
        "spec_sha256": _canonical_sha(spec),
        "experiment": spec.get("experiment"),
        "stage": spec.get("stage"),
        "gate_version": spec.get("gate_version"),
        "window": window,
        "min_window": min_window,
        "baseline_mode": baseline_mode,
        "pass": passed,
        "decision": decision,
        "failed": failed,
        "incomplete": incomplete,
        "reasons": reasons,
        "metrics": report_metrics,
    }


def load_series_from_events_csv(
    path: str | Path,
    metrics: Iterable[str],
    tag_prefix: str = "",
) -> dict[str, list[float]]:
    """Load per-step values for requested metrics from a step/tag/value CSV."""
    wanted = set(metrics)
    out: dict[str, list[float]] = {m: [] for m in wanted}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            tag = str(row.get("tag", ""))
            if tag_prefix and tag.startswith(tag_prefix + "/"):
                tag = tag[len(tag_prefix) + 1:]
            key = tag.split("/")[-1]
            if key not in wanted:
                continue
            try:
                value = float(row.get("value", ""))
            except (TypeError, ValueError):
                value = float("nan")
            out[key].append(value)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--print-template", action="store_true")
    ap.add_argument("--spec")
    ap.add_argument("--cur")
    ap.add_argument("--cur-tag", default="")
    ap.add_argument("--prev")
    ap.add_argument("--prev-tag", default="")
    ap.add_argument("--prev2")
    ap.add_argument("--prev2-tag", default="")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.print_template:
        print(json.dumps(TEMPLATE_SPEC, indent=2, ensure_ascii=False))
        return 0
    if not a.spec or not a.cur:
        ap.error("--spec and --cur are required unless --print-template is used")
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    metrics = [m.get("name") for m in spec.get("metrics", []) if isinstance(m, Mapping)]
    cur = load_series_from_events_csv(a.cur, metrics, a.cur_tag)
    prev = (
        load_series_from_events_csv(a.prev, metrics, a.prev_tag)
        if a.prev
        else None
    )
    prev2 = (
        load_series_from_events_csv(a.prev2, metrics, a.prev2_tag)
        if a.prev2
        else None
    )
    result = evaluate(spec, cur, prev, prev2)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
