"""工具单测：RICD-RS 绝对可预测能量分辨率选择（DEV §2.2.345 / census 选择步）。"""
import json
import math
import tempfile
import unittest
from pathlib import Path

from dev.common import resolution_selection as rs


def _cell(idx, res, cost, g, gci, delta, dci, *, role="cross_fine", nesting="yes",
          residual=None):
    d = {
        "modality_target": "text",
        "modality_condition": "image",
        "condition_role": role,
        "resolution": res,
        "resolution_index": idx,
        "cost": cost,
        "g_hat": g,
        "g_ci95": gci,
        "v_hat": 1.0,
        "rho_hat": g,
        "delta_g_hat": delta,
        "delta_g_ci95": dci,
        "nesting": nesting,
    }
    if residual is not None:
        d["residual_g_hat"] = residual
        d["residual_g_ci95"] = [-0.01, 0.01]
    return d


class ResolutionSelectionTest(unittest.TestCase):
    def test_nested_capacity_selects_finest_feasible(self):
        cells = [
            _cell(0, "tok", 100.0, 1.0, [0.9, 1.1], 0.2, [0.1, 0.3]),
            _cell(1, "word", 50.0, 0.8, [0.7, 0.9], 0.5, [0.4, 0.6]),
            _cell(2, "caption", 10.0, 0.3, [0.2, 0.4], None, None),
        ]
        out = rs.select_from_census({"schema": rs.SCHEMA_IN, "cells": cells}, 80.0)
        ch = out["chains"][0]
        self.assertEqual(ch["mode"], "nested_monotone_gated_chain")
        self.assertEqual(ch["selected_resolution"], "word")
        self.assertEqual(ch["selected_reason"], "supported_finest_feasible")
        self.assertEqual(out["verdict"], "fine_gain_supported")
        self.assertEqual(ch["finest_feasible_resolution"], "word")

    def test_capacity_blocks_finer(self):
        cells = [
            _cell(0, "tok", 100.0, 1.0, [0.9, 1.1], 0.2, [0.1, 0.3]),
            _cell(1, "caption", 10.0, 0.3, [0.2, 0.4], None, None),
        ]
        out = rs.select_from_census({"cells": cells}, 20.0)
        ch = out["chains"][0]
        self.assertEqual(ch["selected_resolution"], "caption")
        self.assertEqual(ch["feasible_resolutions"], ["caption"])

    def test_no_feasible_resolution(self):
        cells = [_cell(0, "tok", 100.0, 1.0, [0.9, 1.1], None, None)]
        out = rs.select_from_census({"cells": cells}, 10.0)
        ch = out["chains"][0]
        self.assertIsNone(ch["selected_resolution"])
        self.assertEqual(ch["selected_reason"], "no_feasible_resolution")

    def test_tie_break_coarsest_on_equal_g(self):
        cells = [
            _cell(0, "tok", 10.0, 0.5, [0.4, 0.6], 0.0, [-0.05, 0.05]),
            _cell(1, "caption", 10.0, 0.5, [0.4, 0.6], None, None),
        ]
        out = rs.select_from_census({"cells": cells}, 100.0)
        ch = out["chains"][0]
        # 同 cost 且 g 平局 → 取最大索引（最粗）
        self.assertEqual(ch["selected_resolution"], "caption")
        self.assertEqual(out["verdict"], "census_stop_no_fine_absolute_gain")

    def test_cheapest_tie_break_prefers_min_cost(self):
        cells = [
            _cell(0, "tok", 20.0, 0.5, [0.4, 0.6], 0.0, [-0.05, 0.05], nesting="no"),
            _cell(1, "caption", 10.0, 0.5, [0.4, 0.6], None, None, nesting="no"),
        ]
        out = rs.select_from_census({"cells": cells}, 100.0)
        ch = out["chains"][0]
        self.assertEqual(ch["mode"], "direct_argmax_g")
        self.assertEqual(ch["selected_resolution"], "caption")

    def test_coarse_condition_only_no_fine_cells(self):
        cells = [
            _cell(0, "tok", 100.0, 0.5, [0.4, 0.6], 0.0, [-0.05, 0.05],
                  role="cross_coarse", residual=0.0),
            _cell(1, "caption", 10.0, 0.5, [0.4, 0.6], None, None,
                  role="cross_coarse", residual=0.0),
        ]
        out = rs.select_from_census({"cells": cells}, 100.0)
        self.assertEqual(out["verdict"], "no_fine_condition_cells")
        self.assertEqual(out["counts"]["coarse_n1_consistent"], 1)
        self.assertEqual(out["chains"][0]["selected_resolution"], "caption")

    def test_coarse_contradiction_counted(self):
        cells = [
            _cell(0, "tok", 100.0, 0.7, [0.6, 0.8], 0.2, [0.1, 0.3],
                  role="cross_coarse"),
            _cell(1, "caption", 10.0, 0.5, [0.4, 0.6], None, None,
                  role="cross_coarse"),
        ]
        out = rs.select_from_census({"cells": cells}, 100.0)
        self.assertEqual(out["counts"]["coarse_n1_contradiction"], 1)
        self.assertEqual(out["verdict"], "no_fine_condition_cells")

    def test_nonnested_reversal_direct_argmax(self):
        cells = [
            _cell(0, "tok", 100.0, 0.04, [0.03, 0.05], -0.32, [-0.40, -0.24],
                  nesting="no"),
            _cell(1, "caption", 10.0, 0.36, [0.30, 0.42], None, None, nesting="no"),
        ]
        out = rs.select_from_census({"cells": cells}, 200.0)
        ch = out["chains"][0]
        self.assertEqual(ch["mode"], "direct_argmax_g")
        self.assertTrue(ch["nonnested_reversal_detected"])
        self.assertEqual(ch["selected_resolution"], "caption")
        self.assertEqual(out["counts"]["nonnested_reversal_chains"], 1)
        self.assertEqual(out["verdict"], "census_stop_no_fine_absolute_gain")

    def test_unknown_nesting_direct_argmax_without_reversal(self):
        cells = [
            _cell(0, "tok", 100.0, 1.0, [0.9, 1.1], 0.2, [0.1, 0.3], nesting="unknown"),
            _cell(1, "caption", 10.0, 0.5, [0.4, 0.6], None, None, nesting="unknown"),
        ]
        out = rs.select_from_census({"cells": cells}, 100.0)
        ch = out["chains"][0]
        self.assertEqual(ch["nesting"], "unknown")
        self.assertEqual(ch["mode"], "direct_argmax_g")
        self.assertFalse(ch["nonnested_reversal_detected"])
        self.assertEqual(ch["selected_resolution"], "tok")

    def test_same_role_counts_for_fine_verdict(self):
        cells = [
            _cell(0, "tok", 100.0, 1.0, [0.9, 1.1], 0.2, [0.1, 0.3], role="same"),
            _cell(1, "caption", 10.0, 0.8, [0.7, 0.9], None, None, role="same"),
        ]
        out = rs.select_from_census({"cells": cells}, 100.0)
        self.assertEqual(out["verdict"], "fine_gain_supported")
        self.assertEqual(out["counts"]["n_fine_steps"], 1)

    def test_missing_delta_ci_is_inconclusive(self):
        cells = [
            _cell(0, "tok", 100.0, 1.0, [0.9, 1.1], 0.2, None),
            _cell(1, "caption", 10.0, 0.5, [0.4, 0.6], None, None),
        ]
        out = rs.select_from_census({"cells": cells}, 100.0)
        self.assertEqual(out["chains"][0]["steps"][0]["delta_verdict"], "inconclusive")
        self.assertEqual(out["verdict"], "census_stop_no_fine_absolute_gain")
        self.assertEqual(out["chains"][0]["selected_resolution"], "caption")

    def test_missing_delta_derived_from_g(self):
        cells = [
            _cell(0, "tok", 100.0, 1.0, [0.9, 1.1], None, [0.1, 0.3]),
            _cell(1, "caption", 10.0, 0.5, [0.4, 0.6], None, None),
        ]
        out = rs.select_from_census({"cells": cells}, 100.0)
        step = out["chains"][0]["steps"][0]
        self.assertAlmostEqual(step["delta_g_hat"], 0.5)
        self.assertEqual(step["delta_source"], "derived_from_g")
        self.assertEqual(step["delta_verdict"], "fine_gain_supported")

    def test_tau_step_blocks_small_but_positive_gain(self):
        cells = [
            _cell(0, "tok", 100.0, 1.0, [0.9, 1.1], 0.02, [0.01, 0.03]),
            _cell(1, "caption", 10.0, 0.98, [0.9, 1.06], None, None),
        ]
        out = rs.select_from_census({"cells": cells}, 100.0, tau_step=0.05)
        self.assertEqual(out["chains"][0]["steps"][0]["delta_verdict"], "inconclusive")
        self.assertEqual(out["chains"][0]["selected_resolution"], "caption")

    def test_groups_separate_chains(self):
        cells = [
            _cell(0, "tok", 100.0, 1.0, [0.9, 1.1], 0.2, [0.1, 0.3]),
            _cell(1, "caption", 10.0, 0.5, [0.4, 0.6], None, None),
            {**_cell(0, "img_tok", 100.0, 0.9, [0.8, 1.0], 0.1, [-0.05, 0.25]),
             "modality_target": "image", "modality_condition": "text"},
            {**_cell(1, "img_caption", 10.0, 0.6, [0.5, 0.7], None, None),
             "modality_target": "image", "modality_condition": "text"},
        ]
        out = rs.select_from_census({"cells": cells}, 100.0)
        self.assertEqual(len(out["chains"]), 2)
        self.assertEqual(out["counts"]["n_fine_steps"], 2)

    def test_invalid_inputs_fail_closed(self):
        good = [_cell(0, "tok", 100.0, 1.0, [0.9, 1.1], None, None)]
        with self.assertRaises(ValueError):
            rs.select_from_census({"cells": []}, 10.0)
        with self.assertRaises(ValueError):
            rs.select_from_census({"cells": [{"resolution": "tok"}]}, 10.0)
        bad_nan = {**good[0], "g_hat": math.nan}
        with self.assertRaises(ValueError):
            rs.select_from_census({"cells": [bad_nan]}, 10.0)
        bad_ci = {**good[0], "g_ci95": [1.0, 0.5]}
        with self.assertRaises(ValueError):
            rs.select_from_census({"cells": [bad_ci]}, 10.0)
        with self.assertRaises(ValueError):
            rs.select_from_census({"cells": good}, math.inf)

    def test_run_selection_probe_roundtrip(self):
        cells = [
            _cell(0, "tok", 100.0, 1.0, [0.9, 1.1], 0.2, [0.1, 0.3]),
            _cell(1, "caption", 10.0, 0.5, [0.4, 0.6], None, None),
        ]
        doc = {"schema": rs.SCHEMA_IN, "cells": cells}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "census.json"
            p.write_text(json.dumps(doc), encoding="utf-8")
            out = rs.run_selection_probe(p, 100.0, tau_step=0.0, tie_tol=0.0)
            self.assertEqual(out["schema"], rs.SCHEMA_OUT)
            self.assertIn("sha256", out["input"])
            self.assertEqual(out["chains"][0]["selected_resolution"], "tok")
            bad = Path(td) / "bad.json"
            bad.write_text(json.dumps({"schema": "wrong", "cells": cells}), encoding="utf-8")
            with self.assertRaises(ValueError):
                rs.run_selection_probe(bad, 100.0)

    def test_self_test_ok(self):
        out = rs.self_test()
        self.assertTrue(out["ok"], out)

    def test_null_bias_correction_applied_to_g_and_delta(self):
        cells = [
            {**_cell(0, "tok", 100.0, 3.9642, [3.8433, 4.0771], 3.0725,
                     [2.9667, 3.1672]), "null_g_hat": 1.6071},
            {**_cell(1, "caption", 10.0, 0.8917, [0.8709, 0.9134], None, None),
             "null_g_hat": 0.4557},
        ]
        out = rs.select_from_census({"cells": cells}, 100.0)
        step = out["chains"][0]["steps"][0]
        self.assertTrue(step["bias_corrected"])
        self.assertAlmostEqual(step["delta_g_adj"], 3.0725 - (1.6071 - 0.4557), places=9)
        self.assertAlmostEqual(step["delta_g_adj_ci95"][0],
                               2.9667 - (1.6071 - 0.4557), places=9)
        self.assertEqual(step["delta_verdict"], "fine_gain_supported")
        sel = out["chains"][0]
        self.assertAlmostEqual(sel["selected_g_adj"], 3.9642 - 1.6071, places=9)
        self.assertEqual(out["counts"]["bias_corrected_steps"], 1)
        raw = rs.select_from_census({"cells": cells}, 100.0, bias_correct=False)
        self.assertEqual(raw["counts"]["bias_corrected_steps"], 0)
        self.assertAlmostEqual(raw["chains"][0]["selected_g_adj"], 3.9642, places=9)

    def test_tiny_n1_ci_separated_delta_is_practically_flat(self):
        cells = [
            _cell(0, "tok", 100.0, 0.3485, [0.3372, 0.3595], -0.000836,
                  [-0.00124, -0.000511], role="cross_coarse"),
            _cell(1, "caption", 10.0, 0.3493, [0.3379, 0.3605], None, None,
                  role="cross_coarse"),
        ]
        out = rs.select_from_census({"cells": cells}, 100.0)
        n1 = out["chains"][0]["coarse_n1"][0]
        self.assertFalse(n1["n1_ci_contains_zero"])
        self.assertTrue(n1["n1_practically_flat"])
        self.assertEqual(n1["n1_status"], "consistent")
        self.assertEqual(out["counts"]["coarse_n1_consistent"], 1)
        self.assertEqual(out["counts"]["coarse_n1_contradiction"], 0)

    def test_relative_floor_blocks_negligible_positive_gain(self):
        cells = [
            _cell(0, "tok", 100.0, 1.02, [0.99, 1.05], 0.02, [0.01, 0.03]),
            _cell(1, "caption", 10.0, 1.0, [0.97, 1.03], None, None),
        ]
        out = rs.select_from_census({"cells": cells}, 100.0, min_rel_gain=0.05)
        step = out["chains"][0]["steps"][0]
        self.assertAlmostEqual(step["effect_floor"], 0.05)
        self.assertEqual(step["delta_verdict"], "inconclusive")
        self.assertEqual(out["verdict"], "census_stop_no_fine_absolute_gain")

    def test_relative_tie_prefers_coarser_on_near_tie(self):
        cells = [
            _cell(0, "tok", 100.0, 1.0, [0.95, 1.05], 0.01, [-0.01, 0.03], nesting="no"),
            _cell(1, "caption", 10.0, 0.995, [0.94, 1.04], None, None, nesting="no"),
        ]
        out = rs.select_from_census({"cells": cells}, 100.0, tie_rel_tol=0.01)
        self.assertEqual(out["chains"][0]["selected_resolution"], "caption")


if __name__ == "__main__":
    unittest.main()
