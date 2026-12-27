from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dev.common import stage_gate as sg


def _spec(metrics, **overrides):
    spec = {
        "schema": sg.SPEC_SCHEMA,
        "experiment": "selftest",
        "stage": "s500",
        "gate_version": "test",
        "window": 5,
        "min_window": 3,
        "baseline_mode": "prev",
        "metrics": metrics,
    }
    spec.update(overrides)
    return spec


def _metric(name="recon_txt", **overrides):
    metric = {
        "name": name,
        "op": "le",
        "aggregator": "both",
        "tol": 0.25,
        "required": True,
    }
    metric.update(overrides)
    return metric


class StageGateTest(unittest.TestCase):
    def test_window_stats_marks_short_and_nonfinite_fail_closed(self):
        short = sg.window_stats([1.0, 2.0], window=5, min_window=3)
        self.assertFalse(short["sufficient"])
        self.assertEqual(short["n"], 2)
        self.assertEqual(short["last"], 2.0)

        ok = sg.window_stats([1.0, 2.0, 3.0, 4.0], window=3, min_window=3)
        self.assertTrue(ok["sufficient"])
        self.assertEqual(ok["n"], 3)
        self.assertAlmostEqual(ok["mean"], 3.0)
        self.assertAlmostEqual(ok["median"], 3.0)

        bad = sg.window_stats([1.0, 2.0, float("nan"), 4.0], window=5, min_window=3)
        self.assertFalse(bad["sufficient"])
        self.assertEqual(bad["nonfinite"], 1)

    def test_prev_both_and_fail(self):
        spec = _spec([_metric()])
        cur = {"recon_txt": [5.0, 5.1, 5.2, 5.3, 5.4]}
        prev = {"recon_txt": [5.0, 5.1, 5.2, 5.3, 5.4]}
        report = sg.evaluate(spec, cur, prev)
        self.assertTrue(report["pass"])
        self.assertEqual(report["decision"], "PASS")
        self.assertEqual(len(report["metrics"]["recon_txt"]["checks"]), 2)

        bad = sg.evaluate(spec, {"recon_txt": [6.0, 6.1, 6.2, 6.3, 6.4]}, prev)
        self.assertFalse(bad["pass"])
        self.assertEqual(bad["decision"], "FAIL")
        self.assertIn("recon_txt", bad["failed"])

    def test_missing_or_short_baseline_is_incomplete(self):
        spec = _spec([_metric()])
        cur = {"recon_txt": [5.0, 5.1, 5.2, 5.3, 5.4]}
        missing = sg.evaluate(spec, cur, {})
        self.assertFalse(missing["pass"])
        self.assertEqual(missing["decision"], "INCOMPLETE")
        self.assertIn("recon_txt", missing["incomplete"])

        short = sg.evaluate(spec, cur, {"recon_txt": [5.0, 5.1]})
        self.assertEqual(short["decision"], "INCOMPLETE")

        short_cur = sg.evaluate(spec, {"recon_txt": [5.0, 5.1]}, cur)
        self.assertEqual(short_cur["decision"], "INCOMPLETE")

        nonfinite = sg.evaluate(spec, {"recon_txt": [5.0, float("nan"), 5.2]}, cur)
        self.assertEqual(nonfinite["decision"], "INCOMPLETE")

    def test_prev2_avg_is_opt_in_and_requires_both(self):
        spec = _spec([_metric()], baseline_mode="prev2_avg")
        cur = {"recon_txt": [5.2, 5.2, 5.2, 5.2, 5.2]}
        prev = {"recon_txt": [5.0, 5.0, 5.0, 5.0, 5.0]}
        prev2 = {"recon_txt": [5.0, 5.0, 5.0, 5.0, 5.0]}
        report = sg.evaluate(spec, cur, prev, prev2)
        self.assertTrue(report["pass"])
        self.assertEqual(report["baseline_mode"], "prev2_avg")
        self.assertEqual(report["metrics"]["recon_txt"]["baseline"]["n_stages"], 2)

        missing_prev2 = sg.evaluate(spec, cur, prev)
        self.assertEqual(missing_prev2["decision"], "INCOMPLETE")

    def test_first_step_and_other_ops(self):
        finite_metric = _metric(name="finite", op="finite", aggregator="mean")
        finite_metric.pop("tol")
        spec = _spec(
            [
                _metric(op="le", tol=-0.5),
                _metric(name="cos", op="ge", aggregator="mean", tol=0.05),
                _metric(name="spec", op="ge_abs", aggregator="mean", threshold=0.5),
                _metric(name="ratio", op="ratio_le", aggregator="mean", ratio=1.5),
                finite_metric,
            ],
            baseline_mode="first_step",
        )
        cur = {
            "recon_txt": [9.0, 5.0, 5.0, 5.0, 5.0],
            "cos": [0.5, 0.6, 0.6, 0.6, 0.6],
            "spec": [0.5, 0.6, 0.6, 0.6, 0.6],
            "ratio": [1.0, 1.0, 1.0, 1.0, 1.0],
            "finite": [1.0, 1.0, 1.0, 1.0, 1.0],
        }
        report = sg.evaluate(spec, cur)
        self.assertTrue(report["pass"])
        self.assertEqual(report["decision"], "PASS")

    def test_validate_spec_and_template(self):
        self.assertEqual(sg.validate_spec(sg.TEMPLATE_SPEC), [])
        template_path = Path(__file__).with_name("stage_gate_template.json")
        template = json.loads(template_path.read_text(encoding="utf-8"))
        self.assertEqual(sg.validate_spec(template), [])

        bad = _spec([_metric(op="bogus")], window=0, min_window=3)
        errors = "\n".join(sg.validate_spec(bad))
        self.assertIn("window", errors)
        self.assertIn("op must be", errors)
        self.assertTrue(sg.validate_spec(_spec([_metric()], min_window=6)))

    def test_load_events_csv_and_result_serializable(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "events.csv"
            p.write_text(
                "step,tag,value,wall_time\n"
                "1,train_s3500/train/recon_txt,5.0,1\n"
                "2,train_s3500/train/recon_txt,5.1,2\n"
                "3,train_s3500/train/recon_txt,5.2,3\n",
                encoding="utf-8",
            )
            series = sg.load_series_from_events_csv(p, ["recon_txt"], "train_s3500")
            self.assertEqual(series["recon_txt"], [5.0, 5.1, 5.2])
            report = sg.evaluate(_spec([_metric()]), series, {"recon_txt": [5.0, 5.0, 5.0]})
            self.assertTrue(report["pass"])
            json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
