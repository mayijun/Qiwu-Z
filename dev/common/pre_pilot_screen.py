"""Pre-registered pre-pilot screen evaluator (``dev/probe.py screen`` logic).

A screen spec (``jepa-pre-pilot-screen/v1``) freezes, before any GPU run, the
numeric checks that a candidate mechanism must pass and the rollout semantics
of the 100-step single-seed pilot.  ``evaluate`` resolves already-measured
scalar diagnostics from arbitrary JSON artifacts and compares each value with
its frozen threshold; it never computes gradients, loads checkpoints, or edits
a model.

Boundary:

* a screen PASS is necessary but not sufficient for a GPU pilot and is never
  end-to-end benefit evidence; Lean, CPU invariants, GPU smoke and G0-G3 gates
  are still required;
* missing required diagnostics or an unfrozen/tampered spec are fail-closed
  (``incomplete``), never ``pass``;
* the tool only evaluates the numbers it is given; it does not prove that a
  diagnostic is sufficient for the mechanism hypothesis.

Spec schema (``jepa-pre-pilot-screen/v1``)::

    {
      "schema": "jepa-pre-pilot-screen/v1",
      "experiment": "C###",
      "stage": "pre_pilot_screen",
      "status": "frozen_before_gpu_run",
      "rollout_policy": {
        "pilot_role": "...",
        "mde_basis": "...",
        "gray_zone_rule": "...",
        "next_step_if_pass": "..."
      },
      "decision_rule": {"fail": "...", "incomplete": "...", "pass": "..."},
      "checks": [
        {"id": "...", "category": "gradient_dilution|non_degeneracy|static_bound|power_gate",
         "source": "diag", "path": "a.b", "op": ">=", "threshold": 0.9,
         "required": true, "description": "..."}
      ]
    }

``source`` names one ``--metrics NAME=PATH`` document; when omitted, the check
uses the sole metrics document.  ``path`` is a dotted lookup through dict keys
and list indices.  Allowed ops: ``>=``, ``>``, ``<=``, ``<``, ``==``, ``!=``,
``in_range`` (threshold ``[lo, hi]``), ``abs_le``, ``abs_ge``, ``finite``.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

SPEC_SCHEMA = "jepa-pre-pilot-screen/v1"
REPORT_SCHEMA = "pre-pilot-screen-report/v1"
SPEC_STATUS = "frozen_before_gpu_run"
CATEGORIES = ("gradient_dilution", "non_degeneracy", "static_bound", "power_gate")
OPS = (">=", ">", "<=", "<", "==", "!=", "in_range", "abs_le", "abs_ge", "finite")
ROLLOUT_KEYS = ("pilot_role", "mde_basis", "gray_zone_rule", "next_step_if_pass")
DEFAULT_DECISION_RULE = {
    "pass": "screen_pass_proceed_to_smoke_then_pilot",
    "fail": "screen_fail_stop_no_pilot",
    "incomplete": "screen_incomplete_stop_no_pilot",
}
BOUNDARY = (
    "screen PASS is necessary but not sufficient for a GPU pilot; "
    "not end-to-end benefit evidence; Lean/CPU invariants/GPU smoke/G0-G3 still required"
)
_MISSING = object()


class ScreenInputError(ValueError):
    pass


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_threshold(label: str, op: str, threshold: Any) -> list[str]:
    errors: list[str] = []
    if op == "finite":
        if threshold is not None:
            errors.append(f"{label}.threshold must be null/omitted for op='finite'")
        return errors
    if op == "in_range":
        if (
            not isinstance(threshold, (list, tuple))
            or len(threshold) != 2
            or not all(_is_finite_number(item) for item in threshold)
            or float(threshold[0]) > float(threshold[1])
        ):
            errors.append(f"{label}.threshold must be [lo, hi] finite numbers with lo <= hi")
        return errors
    if op in ("==", "!="):
        allowed = isinstance(threshold, (bool, int, float, str)) and (
            not isinstance(threshold, float) or math.isfinite(threshold)
        )
        if not allowed:
            errors.append(f"{label}.threshold must be a finite scalar for op={op!r}")
        return errors
    if not _is_finite_number(threshold):
        errors.append(f"{label}.threshold must be a finite number for op={op!r}")
        return errors
    if op in ("abs_le", "abs_ge") and float(threshold) < 0.0:
        errors.append(f"{label}.threshold must be >= 0 for op={op!r}")
    return errors


def validate_spec(spec: Any) -> list[str]:
    """Validate frozen spec structure; returns a list of error strings."""
    errors: list[str] = []
    if not isinstance(spec, Mapping):
        return ["spec must be a JSON object"]
    if spec.get("schema") != SPEC_SCHEMA:
        errors.append(f"schema must be {SPEC_SCHEMA!r}, got {spec.get('schema')!r}")
    if spec.get("status") != SPEC_STATUS:
        errors.append(
            f"status must be {SPEC_STATUS!r} (frozen before GPU run), "
            f"got {spec.get('status')!r}"
        )
    for key in ("experiment", "stage"):
        value = spec.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{key} must be a non-empty string")
    policy = spec.get("rollout_policy")
    if not isinstance(policy, Mapping):
        errors.append("rollout_policy must be an object declaring pilot semantics")
    else:
        for key in ROLLOUT_KEYS:
            value = policy.get(key)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"rollout_policy.{key} must be a non-empty string")
    rule = spec.get("decision_rule")
    if rule is not None:
        if not isinstance(rule, Mapping):
            errors.append("decision_rule must be an object when provided")
        else:
            for key in ("pass", "fail", "incomplete"):
                if key in rule:
                    value = rule[key]
                    if not isinstance(value, str) or not value.strip():
                        errors.append(f"decision_rule.{key} must be a non-empty string")
    checks = spec.get("checks")
    if not isinstance(checks, list) or not checks:
        errors.append("checks must be a non-empty list")
        return errors
    seen: set[str] = set()
    required_count = 0
    for index, check in enumerate(checks):
        label = f"checks[{index}]"
        if not isinstance(check, Mapping):
            errors.append(f"{label} must be an object")
            continue
        check_id = check.get("id")
        if not isinstance(check_id, str) or not check_id.strip():
            errors.append(f"{label}.id must be a non-empty string")
        elif check_id in seen:
            errors.append(f"{label}.id duplicate: {check_id!r}")
        else:
            seen.add(check_id)
            label = f"check {check_id!r}"
        category = check.get("category")
        if category not in CATEGORIES:
            errors.append(
                f"{label}.category must be one of {list(CATEGORIES)}, got {category!r}"
            )
        path = check.get("path")
        if not isinstance(path, str) or not path.strip():
            errors.append(f"{label}.path must be a non-empty dotted path")
        source = check.get("source", "")
        if not isinstance(source, str):
            errors.append(f"{label}.source must be a string when provided")
        required = check.get("required", True)
        if not isinstance(required, bool):
            errors.append(f"{label}.required must be a bool")
        elif required:
            required_count += 1
        op = check.get("op")
        if op not in OPS:
            errors.append(f"{label}.op must be one of {list(OPS)}, got {op!r}")
            continue
        errors.extend(_validate_threshold(label, op, check.get("threshold", None)))
    if not errors and required_count == 0:
        errors.append("checks must contain at least one required=true check")
    return errors


def resolve_path(doc: Any, path: str) -> Any:
    """Resolve dotted path through dict keys / list indices; returns _MISSING if absent."""
    current = doc
    for token in path.split("."):
        if isinstance(current, Mapping):
            if token in current:
                current = current[token]
                continue
            return _MISSING
        if isinstance(current, (list, tuple)):
            if token.isdigit():
                idx = int(token)
                if 0 <= idx < len(current):
                    current = current[idx]
                    continue
            return _MISSING
        return _MISSING
    return current


def _compare(value: Any, op: str, threshold: Any) -> tuple[bool, str]:
    if op == "finite":
        if _is_finite_number(value):
            return True, "finite"
        return False, f"value is not a finite number: {value!r}"
    if op in ("==", "!="):
        if not isinstance(value, (bool, int, float, str)):
            return False, f"value type unsupported for {op}: {type(value).__name__}"
        if isinstance(value, bool) != isinstance(threshold, bool):
            return False, f"bool/non-bool type mismatch: {value!r} {op} {threshold!r}"
        equal = value == threshold
        passed = equal if op == "==" else not equal
        return passed, f"{value!r} {op} {threshold!r}"
    if not _is_finite_number(value):
        return False, f"value is not a finite number: {value!r}"
    x = float(value)
    if op == "in_range":
        lo, hi = float(threshold[0]), float(threshold[1])
        return lo <= x <= hi, f"{x} in [{lo}, {hi}]"
    if op == "abs_le":
        bound = float(threshold)
        return abs(x) <= bound, f"|{x}| <= {bound}"
    if op == "abs_ge":
        bound = float(threshold)
        return abs(x) >= bound, f"|{x}| >= {bound}"
    bound = float(threshold)
    if op == ">=":
        passed = x >= bound
    elif op == ">":
        passed = x > bound
    elif op == "<=":
        passed = x <= bound
    else:
        passed = x < bound
    return passed, f"{x} {op} {bound}"


def _evaluate_check(check: Mapping[str, Any], metrics: Mapping[str, Any]) -> dict:
    record: dict[str, Any] = {
        "id": check.get("id"),
        "category": check.get("category"),
        "required": check.get("required", True),
        "description": check.get("description", ""),
        "source": check.get("source", ""),
        "path": check.get("path"),
        "op": check.get("op"),
        "threshold": check.get("threshold"),
    }
    source = str(check.get("source") or "")
    if source:
        if source not in metrics:
            record.update(
                status="missing",
                message=(
                    f"metrics source {source!r} not provided; "
                    f"available={sorted(map(str, metrics))}"
                ),
            )
            return record
        document = metrics[source]
    else:
        if len(metrics) == 1:
            document = next(iter(metrics.values()))
        else:
            record.update(
                status="missing",
                message=(
                    "check has no source and requires exactly one metrics document; "
                    f"provided={len(metrics)}"
                ),
            )
            return record
    value = resolve_path(document, str(check.get("path")))
    if value is _MISSING:
        record.update(status="missing", message=f"metric path not found: {check.get('path')}")
        return record
    record["value"] = value
    passed, message = _compare(value, str(check.get("op")), check.get("threshold"))
    record.update(status="pass" if passed else "fail", message=message)
    return record


def _sanitize(value: Any) -> Any:
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isnan(value):
            return "nan"
        return "inf" if value > 0 else "-inf"
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    return repr(value)


def evaluate(
    spec: Any,
    metrics: Mapping[str, Any],
    *,
    spec_path: str | Path | None = None,
    spec_sha256: str | None = None,
    prereg_path: str | Path | None = None,
    declared_sha256: str | None = None,
    metric_meta: Mapping[str, Any] | None = None,
    extra_spec_errors: list[str] | None = None,
) -> dict:
    """Evaluate a frozen spec against already-measured metrics; returns a report."""
    spec_errors = list(extra_spec_errors or [])
    spec_errors.extend(validate_spec(spec))
    meta = spec.get("experiment") if isinstance(spec, Mapping) else None
    stage = spec.get("stage") if isinstance(spec, Mapping) else None
    status_field = spec.get("status") if isinstance(spec, Mapping) else None
    rule = dict(DEFAULT_DECISION_RULE)
    if isinstance(spec, Mapping) and isinstance(spec.get("decision_rule"), Mapping):
        for key, value in spec["decision_rule"].items():
            if key in rule and isinstance(value, str) and value.strip():
                rule[key] = value
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "status": "incomplete",
        "pilot_decision": rule.get("incomplete", DEFAULT_DECISION_RULE["incomplete"]),
        "boundary": BOUNDARY,
        "spec": {
            "path": None if spec_path is None else str(spec_path),
            "sha256": spec_sha256,
            "declared_sha256": declared_sha256,
            "preregistration": None if prereg_path is None else str(prereg_path),
            "experiment": meta,
            "stage": stage,
            "status": status_field,
        },
        "rollout_policy": spec.get("rollout_policy") if isinstance(spec, Mapping) else None,
        "decision_rule": rule,
        "metrics": {
            "sources": sorted(map(str, metrics)),
            "files": dict(metric_meta or {}),
        },
        "checks": [],
        "summary": {
            "n_checks": 0,
            "n_required": 0,
            "passed": 0,
            "failed": 0,
            "missing": 0,
            "required_failed": [],
            "required_missing": [],
            "categories_present": [],
        },
        "spec_errors": spec_errors,
    }
    if spec_errors:
        report["error"] = "spec invalid or unfrozen; no checks evaluated (fail-closed)"
        return _sanitize(report)
    checks_spec = spec["checks"]
    records = [_evaluate_check(check, metrics) for check in checks_spec]
    required_failed = [
        record["id"] for record in records if record["required"] and record["status"] == "fail"
    ]
    required_missing = [
        record["id"] for record in records if record["required"] and record["status"] == "missing"
    ]
    if required_failed:
        status = "fail"
    elif required_missing:
        status = "incomplete"
    else:
        status = "pass"
    report["checks"] = records
    report["status"] = status
    report["pilot_decision"] = rule.get(status, DEFAULT_DECISION_RULE[status])
    report["summary"] = {
        "n_checks": len(records),
        "n_required": sum(1 for record in records if record["required"]),
        "passed": sum(1 for record in records if record["status"] == "pass"),
        "failed": sum(1 for record in records if record["status"] == "fail"),
        "missing": sum(1 for record in records if record["status"] == "missing"),
        "required_failed": required_failed,
        "required_missing": required_missing,
        "categories_present": sorted({str(record["category"]) for record in records}),
    }
    return _sanitize(report)


def parse_metric_spec(spec: str) -> tuple[str, str]:
    if "=" in spec:
        name, path = spec.split("=", 1)
    elif ":" in spec:
        name, path = spec.split(":", 1)
    else:
        name, path = Path(spec).stem, spec
    name, path = name.strip(), path.strip()
    if not name or not path:
        raise ScreenInputError(f"invalid --metrics spec: {spec!r}; expected NAME=PATH")
    return name, path


def load_metrics(specs: list[str] | tuple[str, ...]) -> tuple[dict[str, Any], dict[str, dict]]:
    docs: dict[str, Any] = {}
    meta: dict[str, dict] = {}
    for spec in specs:
        name, raw_path = parse_metric_spec(spec)
        if name in docs:
            raise ScreenInputError(f"duplicate --metrics name: {name!r}")
        path = Path(raw_path)
        if not path.is_file():
            raise ScreenInputError(f"metrics file not found: {raw_path}")
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ScreenInputError(f"failed to load metrics {raw_path}: {exc}") from exc
        docs[name] = document
        meta[name] = {"path": str(path), "sha256": sha256_file(path)}
    return docs, meta


def resolve_prereg_spec(
    prereg_path: str | Path, *, root: str | Path | None = None
) -> tuple[Path, str | None]:
    """Read pre_pilot_screen.path/sha256 from a preregistration JSON."""
    path = Path(prereg_path)
    if not path.is_file():
        raise ScreenInputError(f"preregistration not found: {prereg_path}")
    try:
        prereg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ScreenInputError(f"failed to load preregistration {prereg_path}: {exc}") from exc
    if not isinstance(prereg, Mapping):
        raise ScreenInputError("preregistration must be a JSON object")
    block = prereg.get("pre_pilot_screen")
    if block is None:
        raise ScreenInputError("preregistration missing pre_pilot_screen block")
    declared_sha: str | None = None
    if isinstance(block, str):
        path_text = block
    elif isinstance(block, Mapping):
        path_text = block.get("path") or block.get("spec")
        declared = block.get("sha256")
        declared_sha = None if declared is None else str(declared)
    else:
        raise ScreenInputError("pre_pilot_screen must be a path string or object")
    if not isinstance(path_text, str) or not path_text.strip():
        raise ScreenInputError("pre_pilot_screen.path must be a non-empty string")
    candidate = Path(path_text)
    if not candidate.is_absolute():
        if root is not None:
            root_candidate = Path(root) / path_text
            if root_candidate.is_file():
                candidate = root_candidate
        if not candidate.is_file():
            alt = path.parent / path_text
            if alt.is_file():
                candidate = alt
    if not candidate.is_file():
        raise ScreenInputError(f"pre_pilot_screen spec not found: {path_text}")
    return candidate, declared_sha


def run_cli(args: Any, *, root: str | Path | None = None) -> dict:
    """Entry point used by ``dev/probe.py screen``; returns a report dict."""
    spec_arg = str(getattr(args, "spec", "") or "")
    prereg_arg = str(getattr(args, "prereg", "") or "")
    if bool(spec_arg) == bool(prereg_arg):
        raise ScreenInputError("exactly one of --spec or --prereg is required")
    extra_errors: list[str] = []
    spec_path: Path
    declared_sha: str | None = None
    prereg_path: Path | None = None
    if prereg_arg:
        prereg_path = Path(prereg_arg)
        spec_path, declared_sha = resolve_prereg_spec(prereg_path, root=root)
        if not declared_sha:
            extra_errors.append(
                "pre_pilot_screen.sha256 missing in preregistration; freeze the spec hash"
            )
    else:
        spec_path = Path(spec_arg)
        if not spec_path.is_file():
            raise ScreenInputError(f"screen spec not found: {spec_arg}")
    actual_sha = sha256_file(spec_path)
    if declared_sha and declared_sha.strip().lower() != actual_sha:
        extra_errors.append(
            f"pre_pilot_screen sha256 mismatch: declared={declared_sha}, actual={actual_sha}"
        )
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ScreenInputError(f"failed to load screen spec {spec_path}: {exc}") from exc
    metrics, metric_meta = load_metrics(list(getattr(args, "metrics", []) or []))
    return evaluate(
        spec,
        metrics,
        spec_path=spec_path,
        spec_sha256=actual_sha,
        prereg_path=prereg_path,
        declared_sha256=declared_sha,
        metric_meta=metric_meta,
        extra_spec_errors=extra_errors,
    )


def summarize_report(report: Mapping[str, Any]) -> dict:
    summary = report.get("summary", {})
    return {
        "schema": report.get("schema"),
        "status": report.get("status"),
        "pilot_decision": report.get("pilot_decision"),
        "n_checks": summary.get("n_checks", 0),
        "passed": summary.get("passed", 0),
        "failed": summary.get("failed", 0),
        "missing": summary.get("missing", 0),
        "required_failed": summary.get("required_failed", []),
        "required_missing": summary.get("required_missing", []),
        "spec_errors": report.get("spec_errors", []),
    }


def self_test() -> dict:
    policy = {key: "synthetic" for key in ROLLOUT_KEYS}
    base_spec = {
        "schema": SPEC_SCHEMA,
        "experiment": "self-test",
        "stage": "pre_pilot_screen",
        "status": SPEC_STATUS,
        "rollout_policy": policy,
        "checks": [
            {
                "id": "grad_cos",
                "category": "gradient_dilution",
                "source": "diag",
                "path": "grad.cos",
                "op": ">=",
                "threshold": 0.9,
            },
            {
                "id": "risk_range",
                "category": "static_bound",
                "source": "diag",
                "path": "risk.rows.0.range",
                "op": "in_range",
                "threshold": [0.0, 1.0],
            },
            {
                "id": "optional_power",
                "category": "power_gate",
                "source": "diag",
                "path": "power.opt",
                "op": "<=",
                "threshold": 5.0,
                "required": False,
            },
        ],
    }
    passing = {"diag": {"grad": {"cos": 0.95}, "risk": {"rows": [{"range": 0.5}]}, "power": {"opt": 1.0}}}
    failing = {"diag": {"grad": {"cos": 0.5}, "risk": {"rows": [{"range": 0.5}]}, "power": {"opt": 1.0}}}
    missing = {"diag": {"grad": {"cos": 0.95}}}
    optional_missing = {"diag": {"grad": {"cos": 0.95}, "risk": {"rows": [{"range": 0.5}]}}}
    unfrozen = dict(base_spec, status="draft")
    cases = {
        "pass": evaluate(base_spec, passing)["status"],
        "fail": evaluate(base_spec, failing)["status"],
        "incomplete_missing": evaluate(base_spec, missing)["status"],
        "optional_missing_passes": evaluate(base_spec, optional_missing)["status"],
        "unfrozen_incomplete": evaluate(unfrozen, passing)["status"],
    }
    expected = {
        "pass": "pass",
        "fail": "fail",
        "incomplete_missing": "incomplete",
        "optional_missing_passes": "pass",
        "unfrozen_incomplete": "incomplete",
    }
    ok = cases == expected
    return {"ok": ok, "expected": expected, "cases": cases}
