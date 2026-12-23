"Standard-library tests for dev.common.pre_pilot_screen.\n\nRun: python3 -m unittest dev.common.test_pre_pilot_screen -v\nThese test generic JSON spec evaluation only; they are not architecture tests\nand do not belong in the repository's gated tests/ capability suite.\n"
from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from dev.common import pre_pilot_screen as pps
from dev.common.pre_pilot_screen import DEFAULT_DECISION_RULE


def _policy():
    return {key: "synthetic" for key in pps.ROLLOUT_KEYS}


def _spec(checks, **overrides):
    spec = {
        "schema": pps.SPEC_SCHEMA,
        "experiment": "selftest",
        "stage": "pre_pilot_screen",
        "status": pps.SPEC_STATUS,
        "rollout_policy": _policy(),
        "checks": checks,
    }
    spec.update(overrides)
    return spec


def _check(check_id="c1", **overrides):
    check = {
        "id": check_id,
        "category": "gradient_dilution",
        "source": "diag",
        "path": f"m.{check_id}",
        "op": ">=",
        "threshold": 0.5,
        "required": True,
    }
    check.update(overrides)
    return check


class PrePilotScreenTest(unittest.TestCase):
    def test_validate_spec_requires_frozen_fields_and_required_check(self):
        errors = pps.validate_spec(
            {
                "schema": "wrong",
                "status": "draft",
                "rollout_policy": {},
                "checks": [
                    _check("a", category="unknown", op="bogus"),
                    _check("a", required=False),
                ],
            }
        )
        joined = "\n".join(errors)
        self.assertIn("schema must be", joined)
        self.assertIn("status must be", joined)
        self.assertIn("rollout_policy.pilot_role", joined)
        self.assertIn("experiment must be", joined)
        self.assertIn("duplicate", joined)
        self.assertIn("category", joined)
        self.assertIn("op must be", joined)
        self.assertTrue(pps.validate_spec(_spec([_check(required=False)])))
        self.assertEqual(pps.validate_spec(_spec([_check()])), [])

    def test_in_range_and_abs_threshold_validation(self):
        self.assertTrue(pps.validate_spec(_spec([_check(op="in_range", threshold=[1, 0])])))
        self.assertTrue(pps.validate_spec(_spec([_check(op="in_range", threshold=[0])])))
        self.assertTrue(pps.validate_spec(_spec([_check(op="abs_le", threshold=-1)])))
        self.assertTrue(pps.validate_spec(_spec([_check(op="finite", threshold=1.0)])))
        self.assertEqual(pps.validate_spec(_spec([_check(op="finite", threshold=None)])), [])
        self.assertEqual(pps.validate_spec(_spec([_check(op="in_range", threshold=[0, 1])])), [])
        self.assertEqual(pps.validate_spec(_spec([_check(op="abs_le", threshold=0.0)])), [])

    def test_ops_pass_and_fail(self):
        metrics = {"diag": {"m": {"a": 0.7, "b": 0.5, "c": -0.2, "d": 3, "e": 1, "f": 2, "g": float("nan")}}}
        checks = [
            _check("a", op=">=", threshold=0.7),
            _check("b", op="in_range", threshold=[0.0, 0.5]),
            _check("c", op="abs_le", threshold=0.2),
            _check("d", op="abs_ge", threshold=3),
            _check("e", op="==", threshold=1),
            _check("f", op="!=", threshold=3),
            _check("g", op="finite", threshold=None),
        ]
        report = pps.evaluate(_spec(checks), metrics)
        self.assertEqual(report["status"], "fail")
        failed = [c["id"] for c in report["checks"] if c["status"] == "fail"]
        self.assertEqual(failed, ["g"])
        checks[6]["required"] = False
        report = pps.evaluate(_spec(checks), metrics)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["summary"]["failed"], 1)

    def test_missing_required_is_incomplete_and_fail_precedes_missing(self):
        spec = _spec([_check("a"), _check("b", path="m.absent")])
        report = pps.evaluate(spec, {"diag": {"m": {"a": 0.9}}})
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["summary"]["required_missing"], ["b"])
        self.assertEqual(report["pilot_decision"], DEFAULT_DECISION_RULE["incomplete"])
        spec_fail = _spec([_check("a", threshold=1.0), _check("b", path="m.absent")])
        report_fail = pps.evaluate(spec_fail, {"diag": {"m": {"a": 0.9}}})
        self.assertEqual(report_fail["status"], "fail")
        self.assertEqual(report_fail["summary"]["required_failed"], ["a"])
        self.assertEqual(report_fail["pilot_decision"], DEFAULT_DECISION_RULE["fail"])

    def test_source_resolution_and_optional_missing(self):
        spec = _spec([_check("a"), _check("b", source="", path="x", required=False)])
        report = pps.evaluate(spec, {"diag": {"m": {"a": 0.9}}})
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["checks"][1]["status"], "missing")
        report_named = pps.evaluate(spec, {"diag": {"m": {"a": 0.9}}, "other": {}})
        self.assertEqual(report_named["status"], "pass")
        two_required = _spec([_check("a"), _check("c", source="", path="x")])
        report_two = pps.evaluate(two_required, {"a": {"m": {"a": 0.9}}, "b": {"m": {"c": 0.9}}})
        self.assertEqual(report_two["status"], "incomplete")

    def test_duplicate_and_missing_sources(self):
        spec = _spec([_check("a", source="nope")])
        report = pps.evaluate(spec, {"diag": {"m": {"a": 0.9}}})
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["checks"][0]["status"], "missing")

    def test_nan_report_is_json_safe(self):
        spec = _spec([_check("a", op=">=", threshold=0.5)])
        report = pps.evaluate(spec, {"diag": {"m": {"a": math.nan}}})
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["checks"][0]["value"], "nan")
        json.dumps(report, allow_nan=False)

    def test_list_index_path(self):
        spec = _spec([_check("a", path="rows.1.v", op="<=", threshold=0.5)])
        report = pps.evaluate(spec, {"diag": {"rows": [{"v": 0.9}, {"v": 0.25}]}})
        self.assertEqual(report["status"], "pass")
        self.assertIs(pps.resolve_path({"rows": [{"v": 1}]}, "rows.1.v"), pps._MISSING)

    def test_run_cli_prereg_sha_and_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_path = root / "screen_spec.json"
            metrics_path = root / "diag.json"
            prereg_path = root / "preregistration.json"
            spec_path.write_text(json.dumps(_spec([_check("a")])), encoding="utf-8")
            metrics_path.write_text(json.dumps({"m": {"a": 0.9}}), encoding="utf-8")
            sha = pps.sha256_file(spec_path)
            prereg_path.write_text(
                json.dumps(
                    {
                        "experiment": "selftest",
                        "pre_pilot_screen": {
                            "path": "screen_spec.json",
                            "sha256": sha,
                            "rule": "screen PASS required",
                        },
                    }
                ),
                encoding="utf-8",
            )
            args = type(
                "Args",
                (),
                {
                    "spec": "",
                    "prereg": str(prereg_path),
                    "metrics": [f"diag={metrics_path}"],
                },
            )()
            report = pps.run_cli(args, root=root)
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["spec"]["declared_sha256"], sha)
            self.assertEqual(report["spec"]["sha256"], sha)
            self.assertEqual(report["metrics"]["files"]["diag"]["sha256"], pps.sha256_file(metrics_path))
            prereg_path.write_text(
                json.dumps(
                    {
                        "experiment": "selftest",
                        "pre_pilot_screen": {"path": "screen_spec.json", "sha256": "0" * 64},
                    }
                ),
                encoding="utf-8",
            )
            mismatch = pps.run_cli(args, root=root)
            self.assertEqual(mismatch["status"], "incomplete")
            self.assertTrue(any("sha256 mismatch" in e for e in mismatch["spec_errors"]))
            prereg_path.write_text(
                json.dumps(
                    {
                        "experiment": "selftest",
                        "pre_pilot_screen": {"path": "screen_spec.json"},
                    }
                ),
                encoding="utf-8",
            )
            missing_sha = pps.run_cli(args, root=root)
            self.assertEqual(missing_sha["status"], "incomplete")
            self.assertTrue(any("sha256 missing" in e for e in missing_sha["spec_errors"]))

    def test_run_cli_input_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "spec.json"
            spec_path.write_text(json.dumps(_spec([_check("a")])), encoding="utf-8")
            base = {"spec": str(spec_path), "prereg": "", "metrics": []}
            with self.assertRaises(pps.ScreenInputError):
                pps.run_cli(type("A", (), dict(base, spec="", prereg=""))())
            with self.assertRaises(pps.ScreenInputError):
                pps.run_cli(type("A", (), dict(base, prereg=str(spec_path)))())
            metrics_path = Path(tmp) / "m.json"
            metrics_path.write_text(json.dumps({"m": {"a": 0.9}}), encoding="utf-8")
            with self.assertRaises(pps.ScreenInputError):
                pps.run_cli(
                    type("A", (), dict(base, metrics=[f"dup={metrics_path}", f"dup={metrics_path}"]))()
                )
            with self.assertRaises(pps.ScreenInputError):
                pps.load_metrics(["missing=/nonexistent/file.json"])
            with self.assertRaises(pps.ScreenInputError):
                pps.parse_metric_spec("=onlypath")
            prereg_path = Path(tmp) / "prereg.json"
            prereg_path.write_text(json.dumps({"experiment": "x"}), encoding="utf-8")
            with self.assertRaises(pps.ScreenInputError):
                pps.resolve_prereg_spec(prereg_path)

    def test_self_test_and_cli_smoke(self):
        result = pps.self_test()
        self.assertTrue(result["ok"], result)
        from dev import probe

        with contextlib.redirect_stdout(io.StringIO()):
            code = probe.main(["screen", "--self-test"])
        self.assertEqual(code, 0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_path = root / "spec.json"
            metrics_path = root / "m.json"
            output_path = root / "report.json"
            spec_path.write_text(json.dumps(_spec([_check("a")])), encoding="utf-8")
            metrics_path.write_text(json.dumps({"m": {"a": 0.2}}), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code_fail = probe.main(
                    [
                        "screen",
                        "--spec",
                        str(spec_path),
                        "--metrics",
                        f"diag={metrics_path}",
                        "--output",
                        str(output_path),
                        "--strict-exit",
                    ]
                )
            self.assertEqual(code_fail, 1)
            saved = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "fail")
            with contextlib.redirect_stdout(io.StringIO()):
                code_pass = probe.main(
                    [
                        "screen",
                        "--spec",
                        str(spec_path),
                        "--metrics",
                        f"diag={metrics_path}",
                        "--strict-exit",
                    ]
                )
            self.assertEqual(code_pass, 1)
            self.assertEqual(json.loads(buf.getvalue())["status"], "fail")


if __name__ == "__main__":
    unittest.main()
