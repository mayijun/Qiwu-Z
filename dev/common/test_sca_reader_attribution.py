"""Tests for sca_reader_attribution probe."""
from __future__ import annotations

import unittest

import torch

from dev.common import sca_reader_attribution as sra


class SCARreaderAttributionTest(unittest.TestCase):
    def test_synthetic_self_test(self):
        out = sra.synthetic_test()
        self.assertTrue(out["ok"])

    def test_helpers(self):
        logits = torch.randn(1, 4, 7)
        tokens = torch.randint(0, 7, (1, 4))
        ce = sra.ce_at(logits, tokens, [0, 1, 2])
        self.assertTrue(ce is not None and ce > 0)
        self.assertAlmostEqual(sra.logit_rms_at(logits, logits, [0, 1]), 0.0)
        self.assertAlmostEqual(sra.pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
