"""Tests for smi_probe generic counterfactual probe."""
from __future__ import annotations

import unittest

import torch

from dev.common import smi_probe as sp


class SMIProbeTest(unittest.TestCase):
    def test_synthetic_self_test(self):
        out = sp.synthetic_test()
        self.assertTrue(out["ok"])

    def test_build_rows_rejects_out_of_range(self):
        rw = {
            "base_captions": ["a", "b"],
            "rows": [{"image_index": 2, "category": "style",
                      "subtype": "s", "variant_id": "v", "text": "x"}],
        }
        with self.assertRaises(ValueError):
            sp.build_rows(rw)

    def test_geometry_finite(self):
        torch.manual_seed(1)
        rows = [
            {"image_index": 0, "category": "base"},
            {"image_index": 1, "category": "base"},
            {"image_index": 0, "category": "style"},
            {"image_index": 1, "category": "detail"},
        ]
        q = torch.randn(4, 6)
        sims = torch.nn.functional.normalize(q, dim=-1) @ torch.nn.functional.normalize(
            q[:2], dim=-1).t()
        geo = sp.compute_q_geometry(q, rows, 2, sims)
        self.assertEqual(geo["base_q"]["n"], 2)
        self.assertIsNotNone(geo["own_minus_other"]["style"])
        self.assertIsNotNone(geo["own_minus_other"]["detail"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
