"""Tests for source_usage_geometry probe."""
from __future__ import annotations

import unittest

import torch

from dev.common import source_usage_geometry as sug


class SourceUsageGeometryTest(unittest.TestCase):
    def test_synthetic_self_test(self):
        out = sug.synthetic_test()
        self.assertTrue(out["ok"])

    def test_helpers(self):
        logits = torch.randn(1, 4, 8)
        tokens = torch.randint(0, 8, (1, 4))
        self.assertTrue(sug.ce_at(logits, tokens, [0, 1]) > 0)
        self.assertAlmostEqual(sug.pearson([1.0, 2.0, 3.0], [3.0, 6.0, 9.0]), 1.0)
        self.assertIsNone(sug.branch_geometry({}, {}, None, tokens, []))


if __name__ == "__main__":
    unittest.main(verbosity=2)
