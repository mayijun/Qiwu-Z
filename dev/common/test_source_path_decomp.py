"""D011: source-usage dual-endpoint gate + source_path_decomp tool tests."""
from __future__ import annotations

import unittest

from dev.common import source_path_decomp as spd
from dev.common import source_usage_gate as gate


class SourceUsageGateTest(unittest.TestCase):
    def test_decomp_and_gate_selftest(self):
        self.assertTrue(spd.synthetic_test()["ok"])
        self.assertTrue(gate.self_test()["ok"])

    def test_guard_split_classification(self):
        self.assertEqual(gate.classify_metric("sd_masked_z_donor_resid"),
                         "content_endpoint")
        self.assertEqual(gate.classify_metric("sd_masked_donor_z"),
                         "mean_endpoint")
        self.assertEqual(gate.classify_metric("sd_ce_own"), "guard")
        self.assertEqual(gate.classify_metric("sd_ce_delta_donor_full"),
                         "guard")
        for k in ("sd_ce_delta_zero_full", "sd_ce_delta_zero_src_only",
                  "sd_ce_delta_zero_z_only", "sd_ce_delta_no_src",
                  "sd_zero_interaction", "sd_D_base",
                  "sd_logit_rms_no_src"):
            self.assertEqual(gate.classify_metric(k), "path_diagnostic", k)
        self.assertTrue(gate.validate_prereg_guards(
            ["sd_ce_own", "sd_ce_delta_donor_full"]))
        with self.assertRaises(ValueError):
            gate.validate_prereg_guards(["sd_ce_own",
                                         "sd_ce_delta_zero_full"])
        with self.assertRaises(ValueError):
            gate.validate_prereg_guards(["sd_ce_delta_zero_src_only"])

    def test_derive_metrics_and_decomposition(self):
        raw = {
            "record_id": "x",
            "sd_ce_own": 5.0,
            "sd_ce_no_src": 5.2,
            "sd_ce_donor_z_no_src": 5.5,
            "sd_ce_zero_z_no_src": 6.0,
            "sd_ce_z_donor_mean_src_no_src": 5.6,
            "sd_ce_z_donor_resid_src_no_src": 5.21,
            "sd_ce_z_own_resid_shift_src_no_src": 5.52,
            "sd_ce_zero_full": 6.0,
            "sd_ce_zero_z_only": 5.4,
            "sd_ce_zero_src_only": 5.3,
            "sd_ce_donor_full": 6.07,
            "sd_ce_donor_z_only": 5.12,
            "sd_ce_donor_src_only": 5.51,
        }
        d = gate.derive_row_metrics(raw)
        self.assertAlmostEqual(d["sd_masked_donor_z"], 0.3)
        self.assertAlmostEqual(d["sd_masked_z_donor_mean"], 0.4)
        self.assertAlmostEqual(d["sd_masked_z_donor_resid"], 0.01)
        self.assertAlmostEqual(d["sd_masked_z_own_resid_shift"], 0.32)
        self.assertAlmostEqual(d["sd_zero_interaction"], 0.3)
        self.assertAlmostEqual(d["sd_donor_interaction"],
                               6.07 - 5.12 - 5.51 + 5.0)

    def test_assess_pair_dual_endpoint(self):
        rows_a, rows_b = {}, {}
        for i in range(6):
            rid = f"r{i}"
            base = {
                "record_id": rid,
                "sd_masked_z_donor_resid": 0.001 * i,
                "sd_z_own_donor_resid_effect": 0.001 * i,
                "sd_masked_donor_z": 0.30 + 0.001 * i,
                "sd_masked_z_donor_mean": 0.30 + 0.001 * i,
                "sd_src_mean_effect": 0.50,
                "sd_z_own_donor_mean_effect": 0.30,
                "sd_masked_z_own_resid_shift": 0.30,
                "sd_ce_own": 4.94 + 0.01 * i,
                "sd_ce_delta_donor_full": 1.07,
                "shared_ce_own": 4.5,
                "sd_ce_delta_zero_full": 1.05,
                "sd_ce_delta_zero_z_only": 0.56,
                "sd_ce_delta_zero_src_only": 0.29,
                "sd_zero_interaction": 0.20,
                "sd_ce_no_src": 5.22,
            }
            rows_a[rid] = base
            b = dict(base)
            b["sd_masked_z_donor_resid"] = base["sd_masked_z_donor_resid"] + 0.2
            b["sd_ce_own"] = base["sd_ce_own"] + 0.01
            rows_b[rid] = b
        res = gate.assess_pair(rows_a, rows_b, reps=200, seed=42)
        self.assertEqual(res["verdict"], "content_mechanism_pass_guards_pass")
        self.assertAlmostEqual(
            res["path_decomposition"]["identity_residual"], 0.0, places=9)
        # mean-only arm
        rows_c = {rid: dict(r) for rid, r in rows_a.items()}
        for rid, r in rows_c.items():
            r["sd_masked_donor_z"] = rows_a[rid]["sd_masked_donor_z"] + 0.2
            r["sd_masked_z_donor_mean"] = \
                rows_a[rid]["sd_masked_z_donor_mean"] + 0.2
        res2 = gate.assess_pair(rows_a, rows_c, reps=200, seed=42)
        self.assertEqual(res2["verdict"], "mean_shortcut_only")

    def test_paired_compare_files(self):
        import json
        import tempfile
        from pathlib import Path

        rows_a, rows_b = [], []
        for i in range(6):
            rid = f"r{i}"
            base = {
                "record_id": rid,
                "sd_masked_z_donor_resid": 0.001 * i,
                "sd_ce_own": 4.94 + 0.01 * i,
                "sd_ce_delta_donor_full": 1.07,
            }
            rows_a.append(base)
            b = dict(base)
            b["sd_masked_z_donor_resid"] += 0.2
            b["sd_ce_own"] += 0.01
            rows_b.append(b)
        with tempfile.TemporaryDirectory() as d:
            pa = Path(d) / "a.json"
            pb = Path(d) / "b.json"
            pa.write_text(json.dumps({"rows": rows_a}))
            pb.write_text(json.dumps({"rows": rows_b}))
            res = spd.paired_compare_files(pa, pb, reps=100, seed=42)
            self.assertEqual(res["schema"], "source-usage-paired/v1")
            self.assertEqual(
                res["assessment"]["verdict"],
                "content_mechanism_pass_guards_pass")


if __name__ == "__main__":
    unittest.main()
